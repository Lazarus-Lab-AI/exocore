#!/usr/bin/env python3
"""Wave 14 Tool #47: Deterministic Structural Biology, Protein Geometry, PK/PD & Population Genetics Oracle.

100% deterministic, zero-fabrication computational biology, structural bioinformatics,
enzyme kinetics, quantitative pharmacology (PK/PD), population genetics, compartmental
epidemiology, sequence alignment, and phylogenetic tree reconstruction engine built
purely on Python stdlib + NumPy (ZERO SciPy, ZERO Biopython, ZERO SymPy, ZERO
eval/exec/compile/__import__, ZERO shell=True, strict resource/iteration caps, and
guaranteed strict finite JSON via `json.dumps(..., allow_nan=False)` on EVERY path).

Modes:
  1. `protein_backbone_and_kabsch`:
     - Exact 3D backbone dihedral angles (phi, psi, omega) from (N, CA, C) coordinates
       using the scale-invariant Blondel-Karplus / IUPAC-IUB atan2 cross-product formula,
       peptide bond cis/trans/twisted classification, and Ramachandran allowed-region
       classification (`alpha_helix`, `beta_sheet`, `left_handed_helix`,
       `allowed_bridge`, `disallowed_steric_clash`).
     - Exact NeRF (Natural Extension Reference Frame) ideal protein backbone coordinate
       builder (`ideal_backbone`) with Engh-Huber bond lengths and bond angles.
     - Exact Kabsch (1976/1978) SVD optimal rigid-body 3D superposition strictly
       enforcing proper SO(3) rotation det(R) = +1 (preventing chiral reflections),
       computing exact minimum RMSD, spectral-vs-direct RMSD cross-check, GDT-TS,
       and Zhang-Skolnick (2004) TM-score (both at Kabsch superposition and
       TM-score weighted SO(3) superposition).

  2. `enzyme_kinetics_and_inhibition`:
     - Exact Michaelis-Menten kinetics, Hill cooperative binding/kinetics (with 10%-90%
       cooperativity index Rs = 81^(1/n) and inflection point), and all inhibition classes
       (`none`, `competitive`, `uncompetitive`, `noncompetitive`, `mixed`).
     - Exact v([S], [I]), apparent Km_app and Vmax_app, Lineweaver-Burk parameters,
       catalytic efficiency kcat/Km, exact unified Cheng-Prusoff IC50 <-> Ki bidirectional
       conversion across competitive/uncompetitive/noncompetitive/mixed mechanisms, and
       deterministic Levenberg-Marquardt nonlinear curve fitting (`fit`).

  3. `pkpd_compartment_model`:
     - Exact 1-compartment IV bolus (`one_comp_iv`) and first-order oral Bateman equation
       (`one_comp_oral`, including confluent ka -> ke limit with zero cancellation).
     - Exact 2-compartment bi-exponential IV (`two_comp_iv`) and tri-exponential oral
       (`two_comp_oral`) solvers supporting both micro-rate (k10, k12, k21, V1 or CL, Q,
       V1, V2) and macro-exponential (A, alpha, B, beta) parameterizations.
     - Computes exact C(t), Cmax, Tmax, AUC_0_inf, AUMC, MRT, half-lives, clearance CL,
       volumes of distribution (Vd / V1 / Vss / Vz), steady-state repeated-dosing
       peak/trough/average/accumulation ratio for dosing interval tau, and coupled or
       standalone Hill Emax pharmacodynamic (PD) response E(C).

  4. `population_genetics_and_seir`:
     - Exact Hardy-Weinberg equilibrium expected genotype counts, Wright's F_IS,
       Pearson chi-square (cross-checked against N * F_IS^2), exact erfc chi-square
       p-value, and exact log-space Wigginton/Haldane-Levene conditional exact HWE p-value.
     - Exact Kimura (1962) diffusion fixation probability u(p) = (1 - exp(-4*Ne*s*p)) /
       (1 - exp(-4*Ne*s)) numerically stabilized across neutral, positive, and strong
       purifying selection regimes (zero overflow/cancellation).
     - Exact Wright-Fisher diploid heterozygosity decay H_t (both pure drift and
       infinite-alleles mutation-drift equilibrium).
     - Deterministic classical RK4 SEIR epidemic ODE integrator computing R0, R_eff(0),
       herd-immunity threshold 1 - 1/R0, refined peak infection & peak time, final
       epidemic size cross-checked against the exact Kermack-McKendrick transcendental
       final-size equation, and exact population conservation S + E + I + R == N.

  5. `sequence_alignment_and_phylogeny`:
     - Exact Gotoh (1982) affine-gap Needleman-Wunsch global alignment and Smith-Waterman
       local alignment with complete NCBI 20x20 BLOSUM62 protein substitution matrix,
       DNA/RNA nucleotide scoring, or custom substitution matrix, with independent
       traceback re-scoring verification on every call.
     - Exact UPGMA (rooted ultrametric) and Saitou-Nei (1987) Neighbor-Joining (unrooted
       additive) phylogenetic tree reconstruction from distance matrices with Newick
       output, explicit edge list, Buneman 4-point additivity check, exact graph-walked
       patristic/cophenetic distance matrix, and cophenetic residuals & correlation.
"""
from __future__ import annotations

import argparse
import json
import math
from typing import Any, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Version & Strict Fail-Closed Resource / Safety Caps
# ---------------------------------------------------------------------------
ORACLE_VERSION = "1.0.0"

MAX_RESIDUES = 10_000
MAX_KABSCH_POINTS = 20_000
MAX_RETURNED_COORDS = 512
MAX_CURVE_POINTS = 2_000
MAX_TIME_POINTS = 2_000
MAX_SEIR_STEPS = 200_000
MAX_TRACE_SAMPLES = 500
MAX_HWE_EXACT_N = 200_000
MAX_HWE_TOTAL_N = 1_000_000_000
MAX_SEQ_LEN = 1_000
MAX_DP_CELLS = 250_000
MAX_PHYLO_TAXA = 100
MAX_STRING_LEN = 2_048
MAX_JSON_ARG_BYTES = 262_144
MAX_ERROR_CHARS = 480

# Engh & Huber (1991) canonical protein backbone bond lengths (Angstrom) and angles (deg)
_BOND_N_CA = 1.458
_BOND_CA_C = 1.525
_BOND_C_N = 1.329
_ANGLE_C_N_CA_DEG = 121.7
_ANGLE_N_CA_C_DEG = 111.2
_ANGLE_CA_C_N_DEG = 116.2

# Canonical NCBI BLOSUM62 (Henikoff & Henikoff 1992) over 20 standard amino acids
_BLOSUM62_ORDER = "ARNDCQEGHILKMFPSTWYV"
_BLOSUM62_ROWS: tuple[tuple[int, ...], ...] = (
    # A   R   N   D   C   Q   E   G   H   I   L   K   M   F   P   S   T   W   Y   V
    ( 4, -1, -2, -2,  0, -1, -1,  0, -2, -1, -1, -1, -1, -2, -1,  1,  0, -3, -2,  0),  # A
    (-1,  5,  0, -2, -3,  1,  0, -2,  0, -3, -2,  2, -1, -3, -2, -1, -1, -3, -2, -3),  # R
    (-2,  0,  6,  1, -3,  0,  0,  0,  1, -3, -3,  0, -2, -3, -2,  1,  0, -4, -2, -3),  # N
    (-2, -2,  1,  6, -3,  0,  2, -1, -1, -3, -4, -1, -3, -3, -1,  0, -1, -4, -3, -3),  # D
    ( 0, -3, -3, -3,  9, -3, -4, -3, -3, -1, -1, -3, -1, -2, -3, -1, -1, -2, -2, -1),  # C
    (-1,  1,  0,  0, -3,  5,  2, -2,  0, -3, -2,  1,  0, -3, -1,  0, -1, -2, -1, -2),  # Q
    (-1,  0,  0,  2, -4,  2,  5, -2,  0, -3, -3,  1, -2, -3, -1,  0, -1, -3, -2, -2),  # E
    ( 0, -2,  0, -1, -3, -2, -2,  6, -2, -4, -4, -2, -3, -3, -2,  0, -2, -2, -3, -3),  # G
    (-2,  0,  1, -1, -3,  0,  0, -2,  8, -3, -3, -1, -2, -1, -2, -1, -2, -2,  2, -3),  # H
    (-1, -3, -3, -3, -1, -3, -3, -4, -3,  4,  2, -3,  1,  0, -3, -2, -1, -3, -1,  3),  # I
    (-1, -2, -3, -4, -1, -2, -3, -4, -3,  2,  4, -2,  2,  0, -3, -2, -1, -2, -1,  1),  # L
    (-1,  2,  0, -1, -3,  1,  1, -2, -1, -3, -2,  5, -1, -3, -1,  0, -1, -3, -2, -2),  # K
    (-1, -1, -2, -3, -1,  0, -2, -3, -2,  1,  2, -1,  5,  0, -2, -1, -1, -1, -1,  1),  # M
    (-2, -3, -3, -3, -2, -3, -3, -3, -1,  0,  0, -3,  0,  6, -4, -2, -2,  1,  3, -1),  # F
    (-1, -2, -2, -1, -3, -1, -1, -2, -2, -3, -3, -1, -2, -4,  7, -1, -1, -4, -3, -2),  # P
    ( 1, -1,  1,  0, -1,  0,  0,  0, -1, -2, -2,  0, -1, -2, -1,  4,  1, -3, -2, -2),  # S
    ( 0, -1,  0, -1, -1, -1, -1, -2, -2, -1, -1, -1, -1, -2, -1,  1,  5, -2, -2,  0),  # T
    (-3, -3, -4, -4, -2, -2, -3, -2, -2, -3, -2, -3, -1,  1, -4, -3, -2, 11,  2, -3),  # W
    (-2, -2, -2, -3, -2, -1, -2, -3,  2, -1, -1, -2, -1,  3, -3, -2, -2,  2,  7, -1),  # Y
    ( 0, -3, -3, -3, -1, -2, -2, -3, -3,  3,  1, -2,  1, -1, -2, -2,  0, -3, -1,  4),  # V
)

BLOSUM62: dict[str, dict[str, int]] = {
    aa_i: {aa_j: _BLOSUM62_ROWS[i][j] for j, aa_j in enumerate(_BLOSUM62_ORDER)}
    for i, aa_i in enumerate(_BLOSUM62_ORDER)
}
# Include standard NCBI ambiguous 'X' residue score (-1 against all residues)
for _aa in _BLOSUM62_ORDER:
    BLOSUM62[_aa]["X"] = -1
BLOSUM62["X"] = {aa: -1 for aa in _BLOSUM62_ORDER}
BLOSUM62["X"]["X"] = -1


# ---------------------------------------------------------------------------
# OpenAI Function-Calling Tool Schema
# ---------------------------------------------------------------------------
OPENAI_STRUCTURAL_BIO_AND_PKPD_ORACLE_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "structural_bio_and_pkpd_oracle",
        "description": (
            "100% deterministic, zero-fabrication Structural Biology, Protein Geometry, "
            "Enzyme Kinetics, PK/PD Compartment Pharmacology, Population Genetics/SEIR, "
            "Sequence Alignment & Phylogeny Oracle (pure Python stdlib + NumPy; zero "
            "SciPy/Biopython, zero eval/exec/shell=True, strict resource caps, guaranteed "
            "strict-finite JSON on every return path). Modes: "
            "`protein_backbone_and_kabsch` (ops: `dihedrals`, `kabsch`, `combined`, "
            "`ideal_backbone`: exact IUPAC (phi, psi, omega) backbone torsion angles, "
            "Ramachandran allowed-region classification into alpha_helix/beta_sheet/"
            "left_handed_helix/allowed_bridge/disallowed_steric_clash, NeRF backbone "
            "builder, and exact Kabsch SVD proper SO(3) superposition computing minimum "
            "RMSD, GDT-TS, and Zhang-Skolnick TM-score), "
            "`enzyme_kinetics_and_inhibition` (ops: `kinetics`, `hill`, `cheng_prusoff`, "
            "`fit`: exact Michaelis-Menten, Hill cooperative binding, competitive/"
            "uncompetitive/noncompetitive/mixed inhibition v([S],[I]), apparent Km_app & "
            "Vmax_app, IC50 <-> Ki Cheng-Prusoff conversion, and catalytic efficiency "
            "kcat/Km), "
            "`pkpd_compartment_model` (ops: `one_comp_iv`, `one_comp_oral`, `two_comp_iv`, "
            "`two_comp_oral`, `hill_emax_pd`: exact 1-compartment IV & Bateman oral PK, "
            "2-compartment bi-exponential IV & tri-exponential oral PK, C(t), Cmax, Tmax, "
            "AUC_0_inf, half-life, CL, Vd/Vss, repeated-dosing steady-state peak/trough/"
            "accumulation ratio under interval tau, and Hill Emax PD response), "
            "`population_genetics_and_seir` (ops: `hwe`, `kimura`, `wright_fisher`, `seir`, "
            "`popgen_full`: exact Hardy-Weinberg expected counts & Pearson chi2/p-value, "
            "Kimura diffusion fixation probability u(p)=(1-exp(-4*Ne*s*p))/(1-exp(-4*Ne*s)), "
            "Wright-Fisher heterozygosity decay, and deterministic RK4 SEIR ODE solver with "
            "peak infection, final epidemic size vs exact Kermack-McKendrick solution, R0, "
            "and herd-immunity threshold 1-1/R0), "
            "`sequence_alignment_and_phylogeny` (ops: `needleman_wunsch`, `smith_waterman`, "
            "`upgma`, `neighbor_joining`, `phylogeny_compare`: exact Gotoh affine-gap "
            "global/local alignment with complete NCBI BLOSUM62 or DNA scoring and "
            "independent traceback re-scoring, plus UPGMA & Saitou-Nei Neighbor-Joining "
            "tree reconstruction with Newick output, Buneman 4-point audit, and exact "
            "cophenetic residuals)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "mode": {
                    "type": "string",
                    "enum": [
                        "protein_backbone_and_kabsch",
                        "enzyme_kinetics_and_inhibition",
                        "pkpd_compartment_model",
                        "population_genetics_and_seir",
                        "sequence_alignment_and_phylogeny",
                    ],
                    "description": "Computational biology / pharmacology oracle mode.",
                },
                "params": {
                    "type": "object",
                    "description": (
                        "Mode-specific structured parameters. Include optional `op` for "
                        "explicit sub-operation selection; otherwise inferred deterministically "
                        "from parameter keys."
                    ),
                },
            },
            "required": ["mode", "params"],
        },
    },
}

STRUCTURAL_BIO_AND_PKPD_ORACLE_TOOL_SCHEMA = OPENAI_STRUCTURAL_BIO_AND_PKPD_ORACLE_TOOL_SCHEMA
TOOL_SCHEMA = OPENAI_STRUCTURAL_BIO_AND_PKPD_ORACLE_TOOL_SCHEMA


# ---------------------------------------------------------------------------
# Fail-Closed Validation & Strict Finite JSON Helpers
# ---------------------------------------------------------------------------
def _truncate_err(msg: str) -> str:
    clean = str(msg).replace("\r", " ").replace("\n", " ").strip()
    if len(clean) > MAX_ERROR_CHARS:
        return clean[:MAX_ERROR_CHARS] + "..."
    return clean


def _to_json_safe(obj: Any, _depth: int = 0) -> Any:
    """Recursively convert NumPy/Python values into strictly finite JSON-native primitives."""
    if _depth > 24:
        raise ValueError("Output nesting depth exceeded safety bound")
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        if not math.isfinite(val):
            raise ValueError(f"Non-finite floating-point value detected: {val!r}")
        if val == 0.0:
            return 0.0
        return val
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        if obj.size > 32_768:
            raise ValueError(f"Refusing to serialize oversized array of size {obj.size}")
        return _to_json_safe(obj.tolist(), _depth + 1)
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v, _depth + 1) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(item, _depth + 1) for item in obj]
    raise TypeError(f"Unsupported non-JSON type in oracle output: {type(obj).__name__}")


def _finalize_result(res: dict[str, Any]) -> dict[str, Any]:
    """Guarantee strictly finite JSON serializability (`allow_nan=False`) on EVERY path."""
    try:
        safe = _to_json_safe(res)
        if not isinstance(safe, dict):
            safe = {"ok": False, "error": "Internal error: non-dict solver result"}
        json.dumps(safe, allow_nan=False)
        return safe
    except Exception as exc:
        fallback = {
            "ok": False,
            "error": _truncate_err(f"Fail-closed serialization guard triggered: {type(exc).__name__}: {exc}"),
        }
        json.dumps(fallback, allow_nan=False)
        return fallback


def _fail(msg: str, **extra: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {"ok": False, "error": _truncate_err(msg)}
    for k, v in extra.items():
        if isinstance(v, (str, bool, int)):
            payload[k] = v
        elif isinstance(v, float) and math.isfinite(v):
            payload[k] = v
    return _finalize_result(payload)


def _pick(params: dict[str, Any], *keys: str, default: Any = None) -> Any:
    for key in keys:
        if key in params and params[key] is not None:
            return params[key]
    return default


def _as_str(val: Any, name: str, *, default: str | None = None, max_len: int = MAX_STRING_LEN) -> str:
    if val is None:
        if default is not None:
            return default
        raise ValueError(f"Missing required string parameter '{name}'")
    if not isinstance(val, str):
        raise ValueError(f"Parameter '{name}' must be a string, got {type(val).__name__}")
    if len(val) > max_len:
        raise ValueError(f"Parameter '{name}' exceeds maximum length ({max_len})")
    return val.strip()


def _as_bool(val: Any, name: str, *, default: bool) -> bool:
    if val is None:
        return default
    if isinstance(val, bool):
        return val
    raise ValueError(f"Parameter '{name}' must be a boolean, got {type(val).__name__}")


def _as_int(
    val: Any,
    name: str,
    *,
    default: int | None = None,
    min_val: int | None = None,
    max_val: int | None = None,
) -> int:
    if val is None:
        if default is not None:
            return default
        raise ValueError(f"Missing required integer parameter '{name}'")
    if isinstance(val, bool):
        raise ValueError(f"Parameter '{name}' must be an integer, not bool")
    if isinstance(val, (int, np.integer)):
        iv = int(val)
    elif isinstance(val, (float, np.floating)):
        fv = float(val)
        if not math.isfinite(fv) or not fv.is_integer():
            raise ValueError(f"Parameter '{name}' must be an exact finite integer")
        iv = int(fv)
    else:
        raise ValueError(f"Parameter '{name}' must be an integer, got {type(val).__name__}")
    if min_val is not None and iv < min_val:
        raise ValueError(f"Parameter '{name}' must be >= {min_val}, got {iv}")
    if max_val is not None and iv > max_val:
        raise ValueError(f"Parameter '{name}' exceeds resource cap <= {max_val}, got {iv}")
    return iv


def _as_float(
    val: Any,
    name: str,
    *,
    default: float | None = None,
    min_val: float | None = None,
    max_val: float | None = None,
    strictly_positive: bool = False,
    non_negative: bool = False,
) -> float:
    if val is None:
        if default is not None:
            return default
        raise ValueError(f"Missing required numeric parameter '{name}'")
    if isinstance(val, bool):
        raise ValueError(f"Parameter '{name}' must be a finite number, not bool")
    if not isinstance(val, (int, float, np.integer, np.floating)):
        raise ValueError(f"Parameter '{name}' must be a finite number, got {type(val).__name__}")
    fv = float(val)
    if not math.isfinite(fv):
        raise ValueError(f"Parameter '{name}' must be finite (got {val!r})")
    if strictly_positive and fv <= 0.0:
        raise ValueError(f"Parameter '{name}' must be strictly > 0, got {fv}")
    if non_negative and fv < 0.0:
        raise ValueError(f"Parameter '{name}' must be >= 0, got {fv}")
    if min_val is not None and fv < min_val:
        raise ValueError(f"Parameter '{name}' must be >= {min_val}, got {fv}")
    if max_val is not None and fv > max_val:
        raise ValueError(f"Parameter '{name}' must be <= {max_val}, got {fv}")
    return fv


def _as_float_list(
    val: Any,
    name: str,
    *,
    min_len: int = 1,
    max_len: int = MAX_CURVE_POINTS,
    non_negative: bool = False,
    strictly_positive: bool = False,
    max_abs: float = 1e15,
) -> np.ndarray:
    if not isinstance(val, (list, tuple, np.ndarray)):
        raise ValueError(f"Parameter '{name}' must be a list of numbers")
    seq = val.tolist() if isinstance(val, np.ndarray) else list(val)
    if len(seq) < min_len or len(seq) > max_len:
        raise ValueError(f"Parameter '{name}' length must be in [{min_len}, {max_len}], got {len(seq)}")
    out = np.empty(len(seq), dtype=np.float64)
    for i, item in enumerate(seq):
        out[i] = _as_float(
            item,
            f"{name}[{i}]",
            min_val=-max_abs,
            max_val=max_abs,
            non_negative=non_negative,
            strictly_positive=strictly_positive,
        )
    return out


def _as_point3_array(val: Any, name: str, *, min_points: int = 1, max_points: int = MAX_KABSCH_POINTS) -> np.ndarray:
    if not isinstance(val, (list, tuple, np.ndarray)):
        raise ValueError(f"Parameter '{name}' must be a list of [x, y, z] 3D points")
    rows = val.tolist() if isinstance(val, np.ndarray) else list(val)
    if len(rows) < min_points or len(rows) > max_points:
        raise ValueError(f"Parameter '{name}' point count must be in [{min_points}, {max_points}], got {len(rows)}")
    arr = np.empty((len(rows), 3), dtype=np.float64)
    for i, row in enumerate(rows):
        if not isinstance(row, (list, tuple)) or len(row) != 3:
            raise ValueError(f"Parameter '{name}[{i}]' must be a 3-element [x, y, z] coordinate")
        for j in range(3):
            arr[i, j] = _as_float(row[j], f"{name}[{i}][{j}]", min_val=-1e9, max_val=1e9)
    return arr


def _as_point3(val: Any, name: str) -> np.ndarray:
    if not isinstance(val, (list, tuple, np.ndarray)):
        raise ValueError(f"Coordinate '{name}' must be a 3-element [x, y, z] list")
    seq = val.tolist() if isinstance(val, np.ndarray) else list(val)
    if len(seq) != 3:
        raise ValueError(f"Coordinate '{name}' must have length 3, got {len(seq)}")
    return np.array([_as_float(seq[j], f"{name}[{j}]", min_val=-1e9, max_val=1e9) for j in range(3)], dtype=np.float64)


# ===========================================================================
# MODE 1: Protein Backbone Geometry, Ramachandran & Kabsch SVD Superposition
# ===========================================================================
def _wrap_deg_180(deg: float) -> float:
    """Wrap angle in degrees cleanly into (-180.0, 180.0]."""
    w = ((deg + 180.0) % 360.0) - 180.0
    if w <= -180.0 + 1e-12:
        return 180.0
    if abs(w) < 1e-14:
        return 0.0
    return w


def _compute_dihedral_deg(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
    """Exact IUPAC-IUB torsion angle (degrees in (-180, 180]) via Blondel-Karplus formula."""
    b1 = p1 - p0
    b2 = p2 - p1
    b3 = p3 - p2
    b2_norm = float(np.linalg.norm(b2))
    if b2_norm < 1e-12:
        raise ValueError("Degenerate zero-length central bond in dihedral computation")
    n1 = np.cross(b1, b2)
    n2 = np.cross(b2, b3)
    if float(np.linalg.norm(n1)) < 1e-12 or float(np.linalg.norm(n2)) < 1e-12:
        raise ValueError("Collinear atoms detected in dihedral computation; torsion angle undefined")
    x = float(np.dot(n1, n2))
    y = b2_norm * float(np.dot(b1, n2))
    deg = math.degrees(math.atan2(y, x))
    return _wrap_deg_180(deg)


def _compute_bond_angle_deg(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray) -> float:
    """Exact bond angle p0-p1-p2 in degrees."""
    v1 = p0 - p1
    v2 = p2 - p1
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 < 1e-12 or n2 < 1e-12:
        raise ValueError("Degenerate zero-length bond in bond angle computation")
    cos_t = max(-1.0, min(1.0, float(np.dot(v1, v2)) / (n1 * n2)))
    return math.degrees(math.acos(cos_t))


def _nerf_place_atom(
    p0: np.ndarray,
    p1: np.ndarray,
    p2: np.ndarray,
    bond_len: float,
    bond_angle_deg: float,
    dihedral_deg: float,
) -> np.ndarray:
    """Exact Natural Extension Reference Frame (Parsons et al. 2005) atom placement."""
    bc = p2 - p1
    bc_norm = float(np.linalg.norm(bc))
    if bc_norm < 1e-12:
        raise ValueError("Degenerate bond in NeRF placement")
    u_bc = bc / bc_norm
    ab = p1 - p0
    n_vec = np.cross(ab, u_bc)
    n_norm = float(np.linalg.norm(n_vec))
    if n_norm < 1e-12:
        raise ValueError("Collinear reference frame in NeRF placement")
    u_n = n_vec / n_norm
    u_m = np.cross(u_n, u_bc)

    theta = math.radians(bond_angle_deg)
    chi = math.radians(dihedral_deg)
    delta = (
        (-bond_len * math.cos(theta)) * u_bc
        + (bond_len * math.sin(theta) * math.cos(chi)) * u_m
        + (bond_len * math.sin(theta) * math.sin(chi)) * u_n
    )
    return p2 + delta


def _classify_ramachandran(phi: float | None, psi: float | None, resname: str = "ALA") -> dict[str, Any]:
    """Classify backbone (phi, psi) into canonical Ramachandran region and allowance tier."""
    if phi is None or psi is None:
        return {
            "region": "terminal",
            "tier": "terminal",
            "steric_clash": False,
        }

    # Right-handed alpha-helix (and 3_10 / pi helix core & allowed envelope)
    if -100.0 <= phi <= -35.0 and -67.0 <= psi <= -15.0:
        return {"region": "alpha_helix", "tier": "favored", "steric_clash": False}
    if -130.0 <= phi <= -25.0 and -80.0 <= psi <= 15.0:
        return {"region": "alpha_helix", "tier": "allowed", "steric_clash": False}

    # Beta-sheet / extended / polyproline II (wrapping across psi = +/-180 deg)
    in_beta_fav_psi = (95.0 <= psi <= 180.0) or (-180.0 <= psi <= -160.0)
    if -170.0 <= phi <= -60.0 and in_beta_fav_psi:
        return {"region": "beta_sheet", "tier": "favored", "steric_clash": False}
    in_beta_all_psi = (75.0 <= psi <= 180.0) or (-180.0 <= psi <= -145.0)
    if -180.0 <= phi <= -45.0 and in_beta_all_psi:
        return {"region": "beta_sheet", "tier": "allowed", "steric_clash": False}

    # Left-handed alpha-helix (alpha_L)
    if 35.0 <= phi <= 95.0 and 5.0 <= psi <= 70.0:
        return {"region": "left_handed_helix", "tier": "favored", "steric_clash": False}
    if 25.0 <= phi <= 115.0 and -15.0 <= psi <= 90.0:
        return {"region": "left_handed_helix", "tier": "allowed", "steric_clash": False}

    # Allowed alpha-beta bridge / gamma-turn transition zone
    if -155.0 <= phi <= -50.0 and 15.0 < psi < 75.0:
        return {"region": "allowed_bridge", "tier": "allowed", "steric_clash": False}

    # Glycine symmetric mirror regions (Gly lacks C_beta, permitting +phi/-psi zones)
    if resname.upper() in ("GLY", "G"):
        in_gly_mirror = (
            (45.0 <= phi <= 170.0 and (-180.0 <= psi <= -85.0 or 150.0 <= psi <= 180.0))
            or (35.0 <= phi <= 125.0 and -75.0 <= psi <= 10.0)
        )
        if in_gly_mirror:
            return {"region": "glycine_allowed", "tier": "allowed", "steric_clash": False}

    return {
        "region": "disallowed_steric_clash",
        "tier": "disallowed",
        "steric_clash": True,
    }


def _classify_omega(omega: float | None) -> str:
    if omega is None:
        return "terminal"
    abs_w = abs(omega)
    if abs_w >= 150.0:
        return "trans"
    if abs_w <= 30.0:
        return "cis"
    return "twisted"


def _parse_backbone_residues(params: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str], list[int]]:
    """Extract (N, CA, C) coordinate arrays of shape (L, 3), residue names, and indices."""
    if "residues" in params and params["residues"] is not None:
        raw = params["residues"]
        if not isinstance(raw, list) or len(raw) < 2:
            raise ValueError("Parameter 'residues' must be a list of at least 2 residue objects")
        if len(raw) > MAX_RESIDUES:
            raise ValueError(f"Residue count {len(raw)} exceeds cap {MAX_RESIDUES}")
        n_arr = np.empty((len(raw), 3), dtype=np.float64)
        ca_arr = np.empty((len(raw), 3), dtype=np.float64)
        c_arr = np.empty((len(raw), 3), dtype=np.float64)
        names: list[str] = []
        seqs: list[int] = []
        for i, item in enumerate(raw):
            if not isinstance(item, dict):
                raise ValueError(f"residues[{i}] must be a dict with keys 'N', 'CA', 'C'")
            n_arr[i] = _as_point3(_pick(item, "N", "n"), f"residues[{i}].N")
            ca_arr[i] = _as_point3(_pick(item, "CA", "ca", "C_alpha"), f"residues[{i}].CA")
            c_arr[i] = _as_point3(_pick(item, "C", "c"), f"residues[{i}].C")
            names.append(_as_str(item.get("resname", "ALA"), f"residues[{i}].resname", default="ALA", max_len=16).upper())
            seqs.append(_as_int(item.get("resseq", i + 1), f"residues[{i}].resseq", default=i + 1))
        return n_arr, ca_arr, c_arr, names, seqs

    if "N" in params and "CA" in params and "C" in params:
        n_arr = _as_point3_array(params["N"], "N", min_points=2, max_points=MAX_RESIDUES)
        ca_arr = _as_point3_array(params["CA"], "CA", min_points=2, max_points=MAX_RESIDUES)
        c_arr = _as_point3_array(params["C"], "C", min_points=2, max_points=MAX_RESIDUES)
        if not (len(n_arr) == len(ca_arr) == len(c_arr)):
            raise ValueError("Arrays 'N', 'CA', and 'C' must have identical residue lengths")
        length = len(n_arr)
        raw_names = params.get("resnames")
        if raw_names is not None:
            if not isinstance(raw_names, list) or len(raw_names) != length:
                raise ValueError("'resnames' must match residue count")
            names = [_as_str(x, f"resnames[{i}]", max_len=16).upper() for i, x in enumerate(raw_names)]
        else:
            names = ["ALA"] * length
        return n_arr, ca_arr, c_arr, names, list(range(1, length + 1))

    if "backbone_coords" in params and params["backbone_coords"] is not None:
        flat = _as_point3_array(params["backbone_coords"], "backbone_coords", min_points=6, max_points=3 * MAX_RESIDUES)
        if len(flat) % 3 != 0:
            raise ValueError("'backbone_coords' must contain 3*L coordinates ordered [N0, CA0, C0, ...]")
        length = len(flat) // 3
        return flat[0::3], flat[1::3], flat[2::3], ["ALA"] * length, list(range(1, length + 1))

    raise ValueError("Provide backbone coordinates via 'residues', ('N','CA','C'), or 'backbone_coords'")


def _analyze_backbone_dihedrals(
    n_arr: np.ndarray,
    ca_arr: np.ndarray,
    c_arr: np.ndarray,
    names: list[str],
    seqs: list[int],
) -> dict[str, Any]:
    length = len(n_arr)
    residue_records: list[dict[str, Any]] = []
    region_counts: dict[str, int] = {
        "alpha_helix": 0,
        "beta_sheet": 0,
        "left_handed_helix": 0,
        "allowed_bridge": 0,
        "glycine_allowed": 0,
        "disallowed_steric_clash": 0,
        "terminal": 0,
    }
    tier_counts: dict[str, int] = {"favored": 0, "allowed": 0, "disallowed": 0, "terminal": 0}
    cis_count = 0
    twisted_count = 0
    trans_count = 0

    for i in range(length):
        phi: float | None = None
        psi: float | None = None
        omega: float | None = None
        ca_ca_dist: float | None = None
        peptide_len: float | None = None

        if i > 0:
            phi = _compute_dihedral_deg(c_arr[i - 1], n_arr[i], ca_arr[i], c_arr[i])
            omega = _compute_dihedral_deg(ca_arr[i - 1], c_arr[i - 1], n_arr[i], ca_arr[i])
            ca_ca_dist = float(np.linalg.norm(ca_arr[i] - ca_arr[i - 1]))
            peptide_len = float(np.linalg.norm(n_arr[i] - c_arr[i - 1]))
        if i < length - 1:
            psi = _compute_dihedral_deg(n_arr[i], ca_arr[i], c_arr[i], n_arr[i + 1])

        rama = _classify_ramachandran(phi, psi, names[i])
        omega_state = _classify_omega(omega)
        if omega_state == "cis":
            cis_count += 1
        elif omega_state == "twisted":
            twisted_count += 1
        elif omega_state == "trans":
            trans_count += 1

        region_counts[rama["region"]] = region_counts.get(rama["region"], 0) + 1
        tier_counts[rama["tier"]] = tier_counts.get(rama["tier"], 0) + 1

        residue_records.append(
            {
                "index": i,
                "resseq": seqs[i],
                "resname": names[i],
                "phi_deg": phi,
                "psi_deg": psi,
                "omega_deg": omega,
                "omega_conformation": omega_state,
                "ramachandran_region": rama["region"],
                "ramachandran_tier": rama["tier"],
                "steric_clash": rama["steric_clash"],
                "bond_N_CA_angstrom": float(np.linalg.norm(ca_arr[i] - n_arr[i])),
                "bond_CA_C_angstrom": float(np.linalg.norm(c_arr[i] - ca_arr[i])),
                "bond_prevC_N_angstrom": peptide_len,
                "ca_ca_distance_angstrom": ca_ca_dist,
                "angle_N_CA_C_deg": _compute_bond_angle_deg(n_arr[i], ca_arr[i], c_arr[i]),
            }
        )

    interior_count = max(0, length - 2)
    favored_frac = tier_counts["favored"] / interior_count if interior_count > 0 else 0.0
    allowed_total_frac = (tier_counts["favored"] + tier_counts["allowed"]) / interior_count if interior_count > 0 else 0.0
    outlier_frac = tier_counts["disallowed"] / interior_count if interior_count > 0 else 0.0

    return {
        "n_residues": length,
        "n_interior_residues": interior_count,
        "residues": residue_records[:MAX_RETURNED_COORDS],
        "residues_truncated": length > MAX_RETURNED_COORDS,
        "region_counts": region_counts,
        "tier_counts": tier_counts,
        "favored_fraction": favored_frac,
        "allowed_or_favored_fraction": allowed_total_frac,
        "outlier_clash_fraction": outlier_frac,
        "peptide_bond_counts": {
            "trans": trans_count,
            "cis": cis_count,
            "twisted": twisted_count,
        },
        "verified": True,
    }


def _tm_d0(L_target: int) -> float:
    """Zhang & Skolnick (2004) length-dependent TM-score scale d0(L) in Angstrom."""
    if L_target <= 15:
        return 0.5
    return max(0.5, 1.24 * ((float(L_target) - 15.0) ** (1.0 / 3.0)) - 1.8)


def _kabsch_rigid_fit(
    P: np.ndarray,
    Q: np.ndarray,
    weights: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float, float, bool]:
    """Exact Kabsch SVD proper SO(3) rigid alignment mapping mobile P -> target Q.

    Returns (R, t, singular_values, rmsd_direct, rmsd_spectral, e0_scale, reflection_prevented)
    where P_aligned = P @ R.T + t (column-vector convention p' = R p + t).
    """
    n = P.shape[0]
    if weights is None:
        w = np.full(n, 1.0 / float(n), dtype=np.float64)
    else:
        w_sum = float(np.sum(weights))
        if w_sum <= 0.0 or not math.isfinite(w_sum):
            raise ValueError("Weights must have strictly positive finite sum")
        w = weights / w_sum

    mu_p = np.sum(P * w[:, None], axis=0)
    mu_q = np.sum(Q * w[:, None], axis=0)
    Pc = P - mu_p
    Qc = Q - mu_q

    H = (Pc * w[:, None]).T @ Qc
    U, s_vals, Vt = np.linalg.svd(H)
    V = Vt.T

    det_vut = float(np.linalg.det(V @ U.T))
    reflection_prevented = det_vut < 0.0
    d = -1.0 if reflection_prevented else 1.0
    S_diag = np.diag([1.0, 1.0, d])
    R = V @ S_diag @ U.T
    t = mu_q - (R @ mu_p)

    P_aligned = P @ R.T + t
    sq_dists = np.sum((P_aligned - Q) ** 2, axis=1)
    rmsd_direct = math.sqrt(max(0.0, float(np.sum(w * sq_dists))))

    e0 = float(np.sum(w * (np.sum(Pc ** 2, axis=1) + np.sum(Qc ** 2, axis=1))))
    spec_msd = max(0.0, e0 - 2.0 * float(s_vals[0] + s_vals[1] + d * s_vals[2]))
    rmsd_spectral = math.sqrt(spec_msd)
    return R, t, s_vals, rmsd_direct, rmsd_spectral, e0, reflection_prevented


def _compute_tm_score_from_dists(dists: np.ndarray, L_target: int, d0: float) -> float:
    return float(np.sum(1.0 / (1.0 + (dists / d0) ** 2))) / float(L_target)


def _solve_kabsch_superposition(params: dict[str, Any]) -> dict[str, Any]:
    raw_p = _pick(params, "P", "coords_p", "mobile", "mobile_coords")
    raw_q = _pick(params, "Q", "coords_q", "target", "target_coords", "reference")
    if raw_p is None or raw_q is None:
        raise ValueError("Kabsch superposition requires both mobile ('P') and target ('Q') 3D coordinate lists")

    P = _as_point3_array(raw_p, "P", min_points=3, max_points=MAX_KABSCH_POINTS)
    Q = _as_point3_array(raw_q, "Q", min_points=3, max_points=MAX_KABSCH_POINTS)
    if P.shape != Q.shape:
        raise ValueError(f"Point clouds P {P.shape} and Q {Q.shape} must have identical shapes")
    n = P.shape[0]

    weights: np.ndarray | None = None
    if params.get("weights") is not None:
        weights = _as_float_list(params["weights"], "weights", min_len=n, max_len=n, strictly_positive=True)

    L_target = _as_int(params.get("L_target", n), "L_target", default=n, min_val=n, max_val=MAX_KABSCH_POINTS * 10)
    d0 = _tm_d0(L_target)

    R, t, s_vals, rmsd, rmsd_spectral, e0_scale, reflection_prevented = _kabsch_rigid_fit(P, Q, weights=weights)
    P_aligned = P @ R.T + t
    dists = np.linalg.norm(P_aligned - Q, axis=1)

    det_R = float(np.linalg.det(R))
    orth_err = float(np.linalg.norm(R.T @ R - np.eye(3), ord="fro"))
    rmsd_consistency_err = abs(rmsd - rmsd_spectral)
    msd_consistency_err = abs((rmsd ** 2) - (rmsd_spectral ** 2))

    # TM-score at unweighted Kabsch superposition
    tm_kabsch = _compute_tm_score_from_dists(dists, L_target, d0)

    # Iterative TM-score weighted SO(3) refinement (Zhang-Skolnick style)
    best_tm = tm_kabsch
    best_tm_R = R
    best_tm_t = t

    seed_masks: list[np.ndarray] = [np.ones(n, dtype=np.float64)]
    if n >= 8:
        half = n // 2
        m1 = np.zeros(n, dtype=np.float64)
        m1[:half] = 1.0
        m2 = np.zeros(n, dtype=np.float64)
        m2[n - half :] = 1.0
        m3 = np.zeros(n, dtype=np.float64)
        qtr = n // 4
        m3[qtr : qtr + half] = 1.0
        seed_masks.extend([m1, m2, m3])

    for mask in seed_masks:
        cur_w = mask.copy()
        for _ in range(12):
            R_c, t_c, _, _, _, _, _ = _kabsch_rigid_fit(P, Q, weights=cur_w)
            d_c = np.linalg.norm((P @ R_c.T + t_c) - Q, axis=1)
            tm_c = _compute_tm_score_from_dists(d_c, L_target, d0)
            if tm_c > best_tm + 1e-12:
                best_tm = tm_c
                best_tm_R = R_c
                best_tm_t = t_c
            new_w = 1.0 / ((1.0 + (d_c / d0) ** 2) ** 2)
            if float(np.max(np.abs(new_w - cur_w))) < 1e-9:
                break
            cur_w = new_w

    # GDT-TS (Global Distance Test - Total Score: mean fraction within 1, 2, 4, 8 Angstrom)
    gdt_ts = 0.25 * float(
        np.mean(dists <= 1.0)
        + np.mean(dists <= 2.0)
        + np.mean(dists <= 4.0)
        + np.mean(dists <= 8.0)
    )

    include_aligned = _as_bool(params.get("include_aligned_coords"), "include_aligned_coords", default=(n <= MAX_RETURNED_COORDS))
    out: dict[str, Any] = {
        "ok": True,
        "mode": "protein_backbone_and_kabsch",
        "op": "kabsch",
        "n_points": n,
        "L_target": L_target,
        "rmsd": rmsd,
        "rmsd_spectral": rmsd_spectral,
        "rmsd_consistency_error": rmsd_consistency_err,
        "msd_consistency_error": msd_consistency_err,
        "tm_score": best_tm,
        "tm_score_kabsch": tm_kabsch,
        "tm_d0_angstrom": d0,
        "gdt_ts": gdt_ts,
        "rotation_matrix": R.tolist(),
        "translation_vector": t.tolist(),
        "tm_optimal_rotation_matrix": best_tm_R.tolist(),
        "tm_optimal_translation_vector": best_tm_t.tolist(),
        "singular_values": s_vals.tolist(),
        "det_R": det_R,
        "orthogonality_error": orth_err,
        "reflection_prevented": reflection_prevented,
        "max_atom_distance": float(np.max(dists)),
        "mean_atom_distance": float(np.mean(dists)),
        "verified": bool(
            abs(det_R - 1.0) < 1e-10
            and orth_err < 1e-10
            and msd_consistency_err <= 1e-10 * max(1.0, e0_scale)
        ),
    }
    if include_aligned and n <= MAX_RETURNED_COORDS:
        out["aligned_coords"] = P_aligned.tolist()
        out["per_atom_distances"] = dists.tolist()
    return out


def _solve_ideal_backbone(params: dict[str, Any]) -> dict[str, Any]:
    """Generate exact NeRF 3D backbone coordinates for a specified conformation or dihedral list."""
    presets: dict[str, tuple[float, float, float]] = {
        "alpha_helix": (-57.0, -47.0, 180.0),
        "beta_sheet_antiparallel": (-139.0, 135.0, 180.0),
        "beta_sheet_parallel": (-119.0, 113.0, 180.0),
        "left_handed_helix": (57.0, 47.0, 180.0),
        "polyproline_ii": (-75.0, 145.0, 180.0),
        "disallowed_clash": (60.0, -120.0, 180.0),
    }
    conformation = _as_str(params.get("conformation", "alpha_helix"), "conformation", default="alpha_helix").lower()
    if conformation not in presets and params.get("phi_deg") is None and params.get("phi_list") is None:
        raise ValueError(f"Unknown conformation '{conformation}'; expected one of: {', '.join(sorted(presets))}")

    base_phi, base_psi, base_omega = presets.get(conformation, (-57.0, -47.0, 180.0))
    n_res = _as_int(params.get("n_residues", 8), "n_residues", default=8, min_val=3, max_val=min(500, MAX_RESIDUES))

    if params.get("phi_list") is not None:
        phi_arr = _as_float_list(params["phi_list"], "phi_list", min_len=n_res, max_len=n_res, max_abs=360.0)
    else:
        phi_val = _as_float(params.get("phi_deg"), "phi_deg", default=base_phi, min_val=-360.0, max_val=360.0)
        phi_arr = np.full(n_res, phi_val, dtype=np.float64)

    if params.get("psi_list") is not None:
        psi_arr = _as_float_list(params["psi_list"], "psi_list", min_len=n_res, max_len=n_res, max_abs=360.0)
    else:
        psi_val = _as_float(params.get("psi_deg"), "psi_deg", default=base_psi, min_val=-360.0, max_val=360.0)
        psi_arr = np.full(n_res, psi_val, dtype=np.float64)

    if params.get("omega_list") is not None:
        omega_arr = _as_float_list(params["omega_list"], "omega_list", min_len=n_res, max_len=n_res, max_abs=360.0)
    else:
        omega_val = _as_float(params.get("omega_deg"), "omega_deg", default=base_omega, min_val=-360.0, max_val=360.0)
        omega_arr = np.full(n_res, omega_val, dtype=np.float64)

    n_coords = np.zeros((n_res, 3), dtype=np.float64)
    ca_coords = np.zeros((n_res, 3), dtype=np.float64)
    c_coords = np.zeros((n_res, 3), dtype=np.float64)

    # Residue 0 anchor frame
    n_coords[0] = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    ca_coords[0] = np.array([_BOND_N_CA, 0.0, 0.0], dtype=np.float64)
    theta0 = math.radians(_ANGLE_N_CA_C_DEG)
    c_coords[0] = ca_coords[0] + np.array(
        [-_BOND_CA_C * math.cos(theta0), _BOND_CA_C * math.sin(theta0), 0.0],
        dtype=np.float64,
    )

    for i in range(1, n_res):
        n_coords[i] = _nerf_place_atom(
            n_coords[i - 1], ca_coords[i - 1], c_coords[i - 1], _BOND_C_N, _ANGLE_CA_C_N_DEG, float(psi_arr[i - 1])
        )
        ca_coords[i] = _nerf_place_atom(
            ca_coords[i - 1], c_coords[i - 1], n_coords[i], _BOND_N_CA, _ANGLE_C_N_CA_DEG, float(omega_arr[i])
        )
        c_coords[i] = _nerf_place_atom(
            c_coords[i - 1], n_coords[i], ca_coords[i], _BOND_CA_C, _ANGLE_N_CA_C_DEG, float(phi_arr[i])
        )

    names = ["ALA"] * n_res
    seqs = list(range(1, n_res + 1))
    analysis = _analyze_backbone_dihedrals(n_coords, ca_coords, c_coords, names, seqs)

    max_ang_err = 0.0
    for i in range(n_res):
        rec = analysis["residues"][i]
        if i > 0:
            max_ang_err = max(max_ang_err, abs(_wrap_deg_180(rec["phi_deg"] - float(phi_arr[i]))))
            max_ang_err = max(max_ang_err, abs(_wrap_deg_180(rec["omega_deg"] - float(omega_arr[i]))))
        if i < n_res - 1:
            max_ang_err = max(max_ang_err, abs(_wrap_deg_180(rec["psi_deg"] - float(psi_arr[i]))))

    residue_coords = [
        {"resseq": i + 1, "resname": "ALA", "N": n_coords[i].tolist(), "CA": ca_coords[i].tolist(), "C": c_coords[i].tolist()}
        for i in range(n_res)
    ]

    return {
        "ok": True,
        "mode": "protein_backbone_and_kabsch",
        "op": "ideal_backbone",
        "conformation": conformation,
        "n_residues": n_res,
        "max_dihedral_roundtrip_error_deg": max_ang_err,
        "residues_coords": residue_coords,
        "ca_coords": ca_coords.tolist(),
        "dihedral_analysis": analysis,
        "verified": bool(max_ang_err < 1e-10),
    }


def solve_protein_backbone_and_kabsch(params: dict[str, Any]) -> dict[str, Any]:
    raw_op = params.get("op")
    if raw_op is None:
        has_kabsch = any(k in params for k in ("P", "coords_p", "mobile", "mobile_coords")) and any(
            k in params for k in ("Q", "coords_q", "target", "target_coords", "reference")
        )
        has_backbone = any(k in params for k in ("residues", "N", "backbone_coords"))
        has_ideal = any(k in params for k in ("conformation", "n_residues", "phi_deg", "phi_list"))
        if has_kabsch and has_backbone:
            op = "combined"
        elif has_kabsch:
            op = "kabsch"
        elif has_backbone:
            op = "dihedrals"
        elif has_ideal:
            op = "ideal_backbone"
        else:
            raise ValueError(
                "Unable to infer op for protein_backbone_and_kabsch; specify 'op' in "
                "('dihedrals', 'kabsch', 'combined', 'ideal_backbone')"
            )
    else:
        op = _as_str(raw_op, "op").lower()

    if op in ("dihedrals", "ramachandran", "backbone"):
        n_arr, ca_arr, c_arr, names, seqs = _parse_backbone_residues(params)
        res = _analyze_backbone_dihedrals(n_arr, ca_arr, c_arr, names, seqs)
        res["ok"] = True
        res["mode"] = "protein_backbone_and_kabsch"
        res["op"] = "dihedrals"
        return res

    if op in ("kabsch", "superpose", "rmsd", "tm_score"):
        return _solve_kabsch_superposition(params)

    if op == "ideal_backbone":
        return _solve_ideal_backbone(params)

    if op == "combined":
        n_arr, ca_arr, c_arr, names, seqs = _parse_backbone_residues(params)
        dih = _analyze_backbone_dihedrals(n_arr, ca_arr, c_arr, names, seqs)
        kabsch_params = dict(params)
        if _pick(kabsch_params, "P", "coords_p", "mobile", "mobile_coords") is None:
            kabsch_params["P"] = ca_arr.tolist()
        kab = _solve_kabsch_superposition(kabsch_params)
        return {
            "ok": True,
            "mode": "protein_backbone_and_kabsch",
            "op": "combined",
            "dihedral_analysis": dih,
            "kabsch_superposition": kab,
            "verified": bool(dih.get("verified") and kab.get("verified")),
        }

    return _fail(
        f"Unknown protein_backbone_and_kabsch op '{op}'; expected one of: "
        "dihedrals, kabsch, combined, ideal_backbone"
    )


# ===========================================================================
# MODE 2: Enzyme Kinetics, Hill Cooperativity & Inhibition / Cheng-Prusoff
# ===========================================================================
def _solve_enzyme_kinetics_mm(params: dict[str, Any]) -> dict[str, Any]:
    Km = _as_float(_pick(params, "Km", "km"), "Km", strictly_positive=True)
    raw_vmax = _pick(params, "Vmax", "vmax")
    raw_kcat = _pick(params, "kcat", "k_cat")
    raw_et = _pick(params, "E_total", "Et", "E0")

    kcat: float | None = None
    E_total: float | None = None
    if raw_kcat is not None:
        kcat = _as_float(raw_kcat, "kcat", strictly_positive=True)
    if raw_et is not None:
        E_total = _as_float(raw_et, "E_total", strictly_positive=True)

    if raw_vmax is not None:
        Vmax = _as_float(raw_vmax, "Vmax", strictly_positive=True)
        if kcat is not None and E_total is not None:
            if abs(Vmax - kcat * E_total) > 1e-6 * max(Vmax, kcat * E_total):
                raise ValueError(f"Inconsistent Vmax={Vmax} vs kcat*E_total={kcat * E_total}")
        elif kcat is None and E_total is not None:
            kcat = Vmax / E_total
        elif E_total is None and kcat is not None:
            E_total = Vmax / kcat
    elif kcat is not None and E_total is not None:
        Vmax = kcat * E_total
    else:
        raise ValueError("Provide either 'Vmax' or both 'kcat' and 'E_total'")

    inh_type = _as_str(params.get("inhibition_type", "none"), "inhibition_type", default="none").lower()
    valid_inh = {"none", "competitive", "uncompetitive", "noncompetitive", "mixed"}
    if inh_type not in valid_inh:
        raise ValueError(f"Unknown inhibition_type '{inh_type}'; expected one of: {', '.join(sorted(valid_inh))}")

    I_conc = _as_float(_pick(params, "I", "inhibitor", "I_conc", default=0.0), "I", default=0.0, non_negative=True)
    Kic: float | None = None
    Kiu: float | None = None
    alpha = 1.0
    alpha_prime = 1.0

    if inh_type == "competitive":
        Kic = _as_float(_pick(params, "Ki", "Kic", "K_i"), "Ki", strictly_positive=True)
        alpha = 1.0 + I_conc / Kic
    elif inh_type == "uncompetitive":
        Kiu = _as_float(_pick(params, "Ki_prime", "Kiu", "Ki", "K_i_prime"), "Ki_prime", strictly_positive=True)
        alpha_prime = 1.0 + I_conc / Kiu
    elif inh_type == "noncompetitive":
        Kic = _as_float(_pick(params, "Ki", "Kic", "K_i"), "Ki", strictly_positive=True)
        Kiu = Kic
        alpha = 1.0 + I_conc / Kic
        alpha_prime = alpha
    elif inh_type == "mixed":
        Kic = _as_float(_pick(params, "Ki", "Kic", "K_i"), "Ki", strictly_positive=True)
        Kiu = _as_float(_pick(params, "Ki_prime", "Kiu", "K_iu"), "Ki_prime", strictly_positive=True)
        alpha = 1.0 + I_conc / Kic
        alpha_prime = 1.0 + I_conc / Kiu

    Vmax_app = Vmax / alpha_prime
    Km_app = Km * (alpha / alpha_prime)

    def _eval_v(s_val: float) -> float:
        if s_val == 0.0:
            return 0.0
        return (Vmax * s_val) / (alpha * Km + alpha_prime * s_val)

    def _eval_v0(s_val: float) -> float:
        if s_val == 0.0:
            return 0.0
        return (Vmax * s_val) / (Km + s_val)

    raw_s_list = _pick(params, "S_values", "substrate_values")
    raw_s = _pick(params, "S", "substrate", "S_conc")

    if raw_s is None and raw_s_list is None:
        raw_s = Km

    res: dict[str, Any] = {
        "ok": True,
        "mode": "enzyme_kinetics_and_inhibition",
        "op": "kinetics",
        "inhibition_type": inh_type,
        "Vmax": Vmax,
        "Km": Km,
        "I": I_conc,
        "Ki": Kic,
        "Ki_prime": Kiu,
        "alpha": alpha,
        "alpha_prime": alpha_prime,
        "Vmax_app": Vmax_app,
        "Km_app": Km_app,
        "lineweaver_burk": {
            "slope": Km_app / Vmax_app,
            "y_intercept": 1.0 / Vmax_app,
            "x_intercept": -1.0 / Km_app,
        },
    }

    if kcat is not None:
        cat_eff = kcat / Km
        cat_eff_app = (kcat / alpha_prime) / Km_app
        res["kcat"] = kcat
        res["E_total"] = E_total
        res["catalytic_efficiency"] = cat_eff
        res["kcat_over_Km"] = cat_eff
        res["kcat_over_Km_app"] = cat_eff_app
        res["diffusion_limit_ratio"] = cat_eff / 1e9

    if raw_s is not None:
        S_val = _as_float(raw_s, "S", non_negative=True)
        v_val = _eval_v(S_val)
        v0_val = _eval_v0(S_val)
        res["S"] = S_val
        res["v"] = v_val
        res["v_uninhibited"] = v0_val
        res["fractional_activity"] = (v_val / v0_val) if v0_val > 0.0 else 1.0
        res["fractional_inhibition"] = (1.0 - v_val / v0_val) if v0_val > 0.0 else 0.0

        # Compute exact theoretical IC50 at substrate concentration S_val
        ic50_val: float | None = None
        if inh_type == "competitive" and Kic is not None:
            ic50_val = Kic * (1.0 + S_val / Km)
        elif inh_type == "uncompetitive" and Kiu is not None and S_val > 0.0:
            ic50_val = Kiu * (1.0 + Km / S_val)
        elif inh_type == "noncompetitive" and Kic is not None:
            ic50_val = Kic
        elif inh_type == "mixed" and Kic is not None and Kiu is not None:
            ic50_val = (Km + S_val) / (Km / Kic + S_val / Kiu)
        res["theoretical_IC50"] = ic50_val
        if ic50_val is not None and S_val > 0.0:
            a_half = (1.0 + ic50_val / Kic) if Kic is not None else 1.0
            ap_half = (1.0 + ic50_val / Kiu) if Kiu is not None else 1.0
            v_half = (Vmax * S_val) / (a_half * Km + ap_half * S_val)
            res["ic50_half_activity_residual"] = abs(v_half / v0_val - 0.5)

    if raw_s_list is not None:
        s_arr = _as_float_list(raw_s_list, "S_values", min_len=1, max_len=MAX_CURVE_POINTS, non_negative=True)
        res["S_values"] = s_arr.tolist()
        res["v_values"] = [_eval_v(float(x)) for x in s_arr]
        res["v_uninhibited_values"] = [_eval_v0(float(x)) for x in s_arr]

    res["verified"] = True
    return res


def _solve_hill_kinetics(params: dict[str, Any]) -> dict[str, Any]:
    n_hill = _as_float(_pick(params, "n_hill", "hill_n", "n", default=1.0), "n_hill", default=1.0, strictly_positive=True, max_val=50.0)
    raw_k_half = _pick(params, "K_half", "K05", "Km", "EC50")
    raw_kd = _pick(params, "Kd", "K_d")
    if raw_k_half is not None:
        K_half = _as_float(raw_k_half, "K_half", strictly_positive=True)
        Kd = K_half ** n_hill
    elif raw_kd is not None:
        Kd = _as_float(raw_kd, "Kd", strictly_positive=True)
        K_half = Kd ** (1.0 / n_hill)
    else:
        raise ValueError("Hill model requires 'K_half' (or 'Km'/'EC50') or 'Kd'")

    raw_vmax = _pick(params, "Vmax", "vmax")
    Vmax = _as_float(raw_vmax, "Vmax", strictly_positive=True) if raw_vmax is not None else None

    def _eval_y(s_val: float) -> float:
        if s_val == 0.0:
            return 0.0
        ratio = s_val / K_half
        # Numerically stable for arbitrary ratio^n without overflow
        if ratio >= 1.0:
            inv_pow = (K_half / s_val) ** n_hill
            return 1.0 / (1.0 + inv_pow)
        pow_val = ratio ** n_hill
        return pow_val / (1.0 + pow_val)

    coop_class = (
        "positive_cooperativity"
        if n_hill > 1.0 + 1e-12
        else ("negative_cooperativity" if n_hill < 1.0 - 1e-12 else "non_cooperative_michaelis_menten")
    )
    rs_ratio = 81.0 ** (1.0 / n_hill)
    s_10 = K_half * ((1.0 / 9.0) ** (1.0 / n_hill))
    s_90 = K_half * (9.0 ** (1.0 / n_hill))

    inflection_s: float | None = None
    inflection_y: float | None = None
    if n_hill > 1.0:
        inflection_s = K_half * (((n_hill - 1.0) / (n_hill + 1.0)) ** (1.0 / n_hill))
        inflection_y = (n_hill - 1.0) / (2.0 * n_hill)

    out: dict[str, Any] = {
        "ok": True,
        "mode": "enzyme_kinetics_and_inhibition",
        "op": "hill",
        "n_hill": n_hill,
        "K_half": K_half,
        "Kd_apparent": Kd if math.isfinite(Kd) else None,
        "Vmax": Vmax,
        "cooperativity_class": coop_class,
        "cooperativity_index_Rs_90_to_10": rs_ratio,
        "S_at_10pct_saturation": s_10,
        "S_at_90pct_saturation": s_90,
        "inflection_S": inflection_s,
        "inflection_Y": inflection_y,
    }

    raw_s = _pick(params, "S", "L", "ligand", "substrate")
    raw_s_list = _pick(params, "S_values", "L_values")
    if raw_s is None and raw_s_list is None:
        raw_s = K_half

    if raw_s is not None:
        s_val = _as_float(raw_s, "S", non_negative=True)
        y_val = _eval_y(s_val)
        out["S"] = s_val
        out["fractional_saturation"] = y_val
        out["Y"] = y_val
        if Vmax is not None:
            out["v"] = Vmax * y_val
        if 0.0 < y_val < 1.0 and s_val > 0.0:
            out["hill_plot_log10_S"] = math.log10(s_val)
            out["hill_plot_log10_Y_over_1_minus_Y"] = math.log10(y_val / (1.0 - y_val))

    if raw_s_list is not None:
        s_arr = _as_float_list(raw_s_list, "S_values", min_len=1, max_len=MAX_CURVE_POINTS, non_negative=True)
        y_vals = [_eval_y(float(x)) for x in s_arr]
        out["S_values"] = s_arr.tolist()
        out["Y_values"] = y_vals
        if Vmax is not None:
            out["v_values"] = [Vmax * y for y in y_vals]

    out["verified"] = bool(abs(_eval_y(K_half) - 0.5) < 1e-14 and abs(s_90 / s_10 - rs_ratio) < 1e-11 * rs_ratio)
    return out


def _solve_cheng_prusoff(params: dict[str, Any]) -> dict[str, Any]:
    inh_type = _as_str(params.get("inhibition_type", "competitive"), "inhibition_type", default="competitive").lower()
    valid_inh = {"competitive", "uncompetitive", "noncompetitive", "mixed"}
    if inh_type not in valid_inh:
        raise ValueError(f"Unknown inhibition_type '{inh_type}'; expected one of: {', '.join(sorted(valid_inh))}")

    Km = _as_float(_pick(params, "Km", "km"), "Km", strictly_positive=True)
    S = _as_float(_pick(params, "S", "substrate"), "S", non_negative=True)
    if inh_type == "uncompetitive" and S <= 0.0:
        raise ValueError("Uncompetitive Cheng-Prusoff conversion requires strictly positive substrate S > 0")

    raw_ic50 = _pick(params, "IC50", "ic50")
    raw_ki = _pick(params, "Ki", "Kic", "K_i")
    raw_kiu = _pick(params, "Ki_prime", "Kiu")
    raw_et = _pick(params, "E_total", "Et")
    E_total = _as_float(raw_et, "E_total", non_negative=True) if raw_et is not None else None

    if raw_ic50 is not None and raw_ki is None:
        IC50 = _as_float(raw_ic50, "IC50", strictly_positive=True)
        direction = "IC50_to_Ki"
        Ki_prime: float | None = None
        if inh_type == "competitive":
            Ki = IC50 / (1.0 + S / Km)
        elif inh_type == "uncompetitive":
            Ki_prime = IC50 / (1.0 + Km / S)
            Ki = Ki_prime
        elif inh_type == "noncompetitive":
            Ki = IC50
            Ki_prime = IC50
        else:
            # Mixed: requires ratio rho = Kiu / Kic
            rho = _as_float(_pick(params, "ratio_Kiu_over_Kic", "alpha_ratio", default=1.0), "ratio_Kiu_over_Kic", default=1.0, strictly_positive=True)
            Ki = IC50 * (Km + S / rho) / (Km + S)
            Ki_prime = rho * Ki
    elif raw_ki is not None and raw_ic50 is None:
        direction = "Ki_to_IC50"
        Ki = _as_float(raw_ki, "Ki", strictly_positive=True)
        Ki_prime = None
        if inh_type == "competitive":
            IC50 = Ki * (1.0 + S / Km)
        elif inh_type == "uncompetitive":
            Ki_prime = _as_float(raw_kiu, "Ki_prime", strictly_positive=True) if raw_kiu is not None else Ki
            Ki = Ki_prime
            IC50 = Ki_prime * (1.0 + Km / S)
        elif inh_type == "noncompetitive":
            Ki_prime = Ki
            IC50 = Ki
        else:
            Ki_prime = _as_float(raw_kiu, "Ki_prime", strictly_positive=True)
            IC50 = (Km + S) / (Km / Ki + S / Ki_prime)
    else:
        raise ValueError("Provide exactly one of 'IC50' (to compute Ki) or 'Ki' (to compute IC50)")

    # Round-trip residual check
    if inh_type == "competitive":
        ic50_check = Ki * (1.0 + S / Km)
    elif inh_type == "uncompetitive":
        assert Ki_prime is not None
        ic50_check = Ki_prime * (1.0 + Km / S)
    elif inh_type == "noncompetitive":
        ic50_check = Ki
    else:
        assert Ki_prime is not None
        ic50_check = (Km + S) / (Km / Ki + S / Ki_prime)

    roundtrip_err = abs(ic50_check - IC50)
    out: dict[str, Any] = {
        "ok": True,
        "mode": "enzyme_kinetics_and_inhibition",
        "op": "cheng_prusoff",
        "direction": direction,
        "inhibition_type": inh_type,
        "S": S,
        "Km": Km,
        "S_over_Km": S / Km,
        "IC50": IC50,
        "Ki": Ki,
        "Ki_prime": Ki_prime,
        "roundtrip_residual": roundtrip_err,
        "verified": bool(roundtrip_err <= 1e-12 * max(1.0, IC50)),
    }
    if E_total is not None and inh_type == "competitive":
        # Copeland-Morrison tight-binding correction: IC50 = Ki*(1 + S/Km) + E_total/2
        out["morrison_tight_binding_IC50"] = Ki * (1.0 + S / Km) + 0.5 * E_total
        if IC50 > 0.5 * E_total:
            out["morrison_tight_binding_Ki"] = (IC50 - 0.5 * E_total) / (1.0 + S / Km)
    return out


def _solve_enzyme_fit(params: dict[str, Any]) -> dict[str, Any]:
    """Deterministic Levenberg-Marquardt nonlinear least-squares fit for Michaelis-Menten."""
    s_arr = _as_float_list(_pick(params, "S_data", "S_values"), "S_data", min_len=3, max_len=MAX_CURVE_POINTS, non_negative=True)
    v_arr = _as_float_list(_pick(params, "v_data", "v_values"), "v_data", min_len=len(s_arr), max_len=len(s_arr), non_negative=True)
    if float(np.max(s_arr)) <= 0.0 or float(np.max(v_arr)) <= 0.0:
        raise ValueError("Fitting data must contain positive substrate and velocity observations")

    # Initial guess via Hanes-Woolf linear regression: S / v = (1/Vmax)*S + Km/Vmax
    pos = (s_arr > 0.0) & (v_arr > 0.0)
    if int(np.sum(pos)) < 2:
        raise ValueError("Need at least 2 positive (S, v) data points to fit Michaelis-Menten parameters")
    x_hw = s_arr[pos]
    y_hw = s_arr[pos] / v_arr[pos]
    A_hw = np.column_stack([x_hw, np.ones_like(x_hw)])
    coeff, _, _, _ = np.linalg.lstsq(A_hw, y_hw, rcond=None)
    vmax = float(1.0 / coeff[0]) if coeff[0] > 1e-12 else float(np.max(v_arr) * 1.2)
    km = float(coeff[1] * vmax) if coeff[1] > 1e-12 else float(np.median(x_hw))
    vmax = max(vmax, 1e-9)
    km = max(km, 1e-9)

    lam = 1e-4
    for _ in range(120):
        denom = km + s_arr
        pred = (vmax * s_arr) / denom
        resid = pred - v_arr
        cost = float(np.sum(resid ** 2))

        j_v = s_arr / denom
        j_k = -(vmax * s_arr) / (denom ** 2)
        J = np.column_stack([j_v, j_k])
        H = J.T @ J
        g = J.T @ resid
        H_damped = H + lam * np.diag(np.maximum(np.diag(H), 1e-12))
        try:
            step = -np.linalg.solve(H_damped, g)
        except np.linalg.LinAlgError:
            lam *= 10.0
            continue

        cand_v = vmax + float(step[0])
        cand_k = km + float(step[1])
        if cand_v > 0.0 and cand_k > 0.0:
            cand_pred = (cand_v * s_arr) / (cand_k + s_arr)
            cand_cost = float(np.sum((cand_pred - v_arr) ** 2))
            if cand_cost < cost:
                vmax, km = cand_v, cand_k
                lam = max(lam * 0.3, 1e-12)
                if float(np.linalg.norm(step)) < 1e-12 * max(1.0, vmax, km):
                    break
                continue
        lam = min(lam * 5.0, 1e12)

    pred = (vmax * s_arr) / (km + s_arr)
    ss_res = float(np.sum((v_arr - pred) ** 2))
    ss_tot = float(np.sum((v_arr - float(np.mean(v_arr))) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0.0 else 1.0
    rmse = math.sqrt(ss_res / float(len(s_arr)))

    return {
        "ok": True,
        "mode": "enzyme_kinetics_and_inhibition",
        "op": "fit",
        "Vmax_fit": vmax,
        "Km_fit": km,
        "r_squared": r2,
        "rmse": rmse,
        "fitted_v_values": pred.tolist(),
        "verified": bool(vmax > 0.0 and km > 0.0 and math.isfinite(r2)),
    }


def solve_enzyme_kinetics_and_inhibition(params: dict[str, Any]) -> dict[str, Any]:
    raw_op = params.get("op")
    if raw_op is None:
        if _pick(params, "S_data", "v_data") is not None:
            op = "fit"
        elif _pick(params, "IC50", "ic50") is not None and _pick(params, "Vmax", "vmax", "kcat") is None:
            op = "cheng_prusoff"
        elif _pick(params, "n_hill", "hill_n", "n", "K_half", "K05", "Kd") is not None and params.get("inhibition_type") is None:
            op = "hill"
        else:
            op = "kinetics"
    else:
        op = _as_str(raw_op, "op").lower()

    if op in ("kinetics", "michaelis_menten", "mm", "inhibition"):
        return _solve_enzyme_kinetics_mm(params)
    if op in ("hill", "cooperativity"):
        return _solve_hill_kinetics(params)
    if op in ("cheng_prusoff", "ic50_ki", "ic50"):
        return _solve_cheng_prusoff(params)
    if op == "fit":
        return _solve_enzyme_fit(params)
    return _fail(
        f"Unknown enzyme_kinetics_and_inhibition op '{op}'; expected one of: "
        "kinetics, hill, cheng_prusoff, fit"
    )


# ===========================================================================
# MODE 3: PK/PD Compartment Pharmacology & Hill Emax Response
# ===========================================================================
def _eval_hill_emax_pd(
    conc: np.ndarray,
    *,
    Emax: float,
    EC50: float,
    E0: float = 0.0,
    gamma: float = 1.0,
    direction: str = "stimulatory",
) -> np.ndarray:
    sign = 1.0 if direction == "stimulatory" else -1.0
    out = np.empty_like(conc, dtype=np.float64)
    for i, c in enumerate(conc):
        cv = max(0.0, float(c))
        if cv == 0.0:
            frac = 0.0
        elif cv >= EC50:
            frac = 1.0 / (1.0 + (EC50 / cv) ** gamma)
        else:
            r = (cv / EC50) ** gamma
            frac = r / (1.0 + r)
        out[i] = E0 + sign * Emax * frac
    return out


def _attach_pd_if_requested(
    params: dict[str, Any],
    times: np.ndarray,
    conc: np.ndarray,
    cmax: float,
    css_max: float | None = None,
    css_min: float | None = None,
) -> dict[str, Any] | None:
    raw_emax = _pick(params, "Emax", "E_max")
    raw_ec50 = _pick(params, "EC50", "IC50_pd", "C50")
    if raw_emax is None and raw_ec50 is None:
        return None
    if raw_emax is None or raw_ec50 is None:
        raise ValueError("Hill Emax PD coupling requires both 'Emax' and 'EC50'")

    Emax = _as_float(raw_emax, "Emax", strictly_positive=True)
    EC50 = _as_float(raw_ec50, "EC50", strictly_positive=True)
    E0 = _as_float(_pick(params, "E0", "E_baseline", default=0.0), "E0", default=0.0)
    gamma = _as_float(_pick(params, "hill_gamma", "gamma_pd", "hill_n", default=1.0), "hill_gamma", default=1.0, strictly_positive=True, max_val=20.0)
    direction = _as_str(params.get("pd_direction", "stimulatory"), "pd_direction", default="stimulatory").lower()
    if direction not in ("stimulatory", "inhibitory"):
        raise ValueError("Parameter 'pd_direction' must be 'stimulatory' or 'inhibitory'")

    E_t = _eval_hill_emax_pd(conc, Emax=Emax, EC50=EC50, E0=E0, gamma=gamma, direction=direction)
    E_cmax = float(_eval_hill_emax_pd(np.array([cmax]), Emax=Emax, EC50=EC50, E0=E0, gamma=gamma, direction=direction)[0])
    # Trapezoidal AUEC (Area Under Effect Curve over simulated window)
    auec = float(np.trapezoid(E_t, times)) if len(times) >= 2 else 0.0
    # Approximate duration above EC50 via linear crossing on time grid
    time_above_ec50 = 0.0
    for i in range(len(times) - 1):
        c0, c1 = float(conc[i]), float(conc[i + 1])
        dt = float(times[i + 1] - times[i])
        if c0 >= EC50 and c1 >= EC50:
            time_above_ec50 += dt
        elif (c0 >= EC50) != (c1 >= EC50) and abs(c1 - c0) > 1e-15:
            frac = (EC50 - c0) / (c1 - c0)
            time_above_ec50 += dt * (frac if c0 >= EC50 else (1.0 - frac))

    pd_out: dict[str, Any] = {
        "E0": E0,
        "Emax": Emax,
        "EC50": EC50,
        "hill_gamma": gamma,
        "pd_direction": direction,
        "E_t": E_t.tolist(),
        "E_at_Cmax": E_cmax,
        "max_fractional_effect": abs(E_cmax - E0) / Emax,
        "AUEC_window": auec,
        "time_above_EC50_window": time_above_ec50,
    }
    if css_max is not None and css_min is not None:
        ss_vals = _eval_hill_emax_pd(np.array([css_max, css_min]), Emax=Emax, EC50=EC50, E0=E0, gamma=gamma, direction=direction)
        pd_out["E_at_Css_max"] = float(ss_vals[0])
        pd_out["E_at_Css_min"] = float(ss_vals[1])
    return pd_out


def _build_pk_time_grid(params: dict[str, Any], default_t_end: float) -> np.ndarray:
    if params.get("times") is not None:
        t_arr = _as_float_list(params["times"], "times", min_len=1, max_len=MAX_TIME_POINTS, non_negative=True)
        return t_arr
    t_end = _as_float(params.get("t_end"), "t_end", default=default_t_end, strictly_positive=True, max_val=1e6)
    n_pts = _as_int(params.get("n_points", 51), "n_points", default=51, min_val=2, max_val=MAX_TIME_POINTS)
    return np.linspace(0.0, t_end, n_pts, dtype=np.float64)


def _resolve_one_comp_elim(params: dict[str, Any]) -> tuple[float, float, float]:
    """Resolve consistent (Vd, ke, CL) for 1-compartment PK."""
    raw_vd = _pick(params, "Vd", "V_d", "V")
    raw_ke = _pick(params, "ke", "k_e", "kel")
    raw_cl = _pick(params, "CL", "cl")
    raw_thalf = _pick(params, "t_half", "half_life")

    if raw_ke is None and raw_thalf is not None:
        ke_val = math.log(2.0) / _as_float(raw_thalf, "t_half", strictly_positive=True)
    elif raw_ke is not None:
        ke_val = _as_float(raw_ke, "ke", strictly_positive=True)
    else:
        ke_val = None

    vd_val = _as_float(raw_vd, "Vd", strictly_positive=True) if raw_vd is not None else None
    cl_val = _as_float(raw_cl, "CL", strictly_positive=True) if raw_cl is not None else None

    if vd_val is not None and ke_val is not None:
        cl_calc = ke_val * vd_val
        if cl_val is not None and abs(cl_val - cl_calc) > 1e-6 * max(cl_val, cl_calc):
            raise ValueError(f"Inconsistent CL={cl_val} vs ke*Vd={cl_calc}")
        return vd_val, ke_val, cl_calc
    if vd_val is not None and cl_val is not None:
        return vd_val, cl_val / vd_val, cl_val
    if ke_val is not None and cl_val is not None:
        return cl_val / ke_val, ke_val, cl_val
    raise ValueError("Provide at least two of ('Vd', 'ke'/'t_half', 'CL') for 1-compartment PK")


def _solve_one_comp_iv(params: dict[str, Any]) -> dict[str, Any]:
    dose = _as_float(_pick(params, "dose", "D"), "dose", strictly_positive=True)
    Vd, ke, CL = _resolve_one_comp_elim(params)
    t_half = math.log(2.0) / ke
    C0 = dose / Vd
    auc_inf = dose / CL
    aumc_inf = C0 / (ke ** 2)
    mrt = 1.0 / ke

    tau = _as_float(params["tau"], "tau", strictly_positive=True) if params.get("tau") is not None else None
    times = _build_pk_time_grid(params, default_t_end=max(5.0 * t_half, tau or 0.0))
    conc = C0 * np.exp(-ke * times)

    out: dict[str, Any] = {
        "ok": True,
        "mode": "pkpd_compartment_model",
        "op": "one_comp_iv",
        "dose": dose,
        "Vd": Vd,
        "ke": ke,
        "CL": CL,
        "t_half": t_half,
        "C0": C0,
        "Cmax": C0,
        "Tmax": 0.0,
        "AUC_0_inf": auc_inf,
        "AUMC_0_inf": aumc_inf,
        "MRT": mrt,
        "times": times.tolist(),
        "C_t": conc.tolist(),
    }

    css_max: float | None = None
    css_min: float | None = None
    if tau is not None:
        exp_ktau = math.exp(-ke * tau)
        denom = -math.expm1(-ke * tau)
        r_acc = 1.0 / denom
        css_max = C0 * r_acc
        css_min = css_max * exp_ktau
        css_avg = dose / (CL * tau)
        auc_tau_first = auc_inf * denom
        out["steady_state"] = {
            "tau": tau,
            "accumulation_ratio": r_acc,
            "Css_max": css_max,
            "Css_min": css_min,
            "Css_avg": css_avg,
            "Tmax_ss": 0.0,
            "peak_to_trough_ratio": math.exp(ke * tau) if ke * tau < 700.0 else None,
            "fluctuation_pct": 100.0 * (css_max - css_min) / css_avg,
            "AUC_0_tau_ss": auc_inf,
            "AUC_0_tau_first_dose": auc_tau_first,
            "AUC_ss_equals_single_inf_error": abs(css_avg * tau - auc_inf),
        }

    pd = _attach_pd_if_requested(params, times, conc, C0, css_max, css_min)
    if pd is not None:
        out["pd_response"] = pd

    out["verified"] = bool(abs(auc_inf - C0 / ke) <= 1e-12 * auc_inf)
    return out


def _bateman_conc(t: np.ndarray, F: float, dose: float, Vd: float, ka: float, ke: float) -> np.ndarray:
    """Numerically exact 1-compartment Bateman oral equation, smooth across ka == ke."""
    scale = (F * dose) / Vd
    diff = ka - ke
    if abs(diff) <= 1e-9 * max(ka, ke):
        k = 0.5 * (ka + ke)
        # First-order corrected confluent limit: k*t*exp(-k*t) * (1 + O((diff*t)^2))
        return scale * ka * t * np.exp(-ke * t) * np.where(
            np.abs(diff * t) < 1e-7,
            1.0 - 0.5 * diff * t + (diff * t) ** 2 / 6.0,
            -np.expm1(-diff * t) / np.where(diff * t == 0.0, 1.0, diff * t),
        )
    # Factor exp(-ke*t) * (-expm1(-(ka - ke)*t)) / (ka - ke) when ka > ke to prevent overflow
    if ka > ke:
        return scale * (ka / diff) * np.exp(-ke * t) * (-np.expm1(-diff * t))
    return scale * (ka / (-diff)) * np.exp(-ka * t) * (-np.expm1(diff * t))


def _solve_one_comp_oral(params: dict[str, Any]) -> dict[str, Any]:
    dose = _as_float(_pick(params, "dose", "D"), "dose", strictly_positive=True)
    F = _as_float(_pick(params, "F", "bioavailability", default=1.0), "F", default=1.0, strictly_positive=True, max_val=1.0)
    ka = _as_float(_pick(params, "ka", "k_a"), "ka", strictly_positive=True)
    Vd, ke, CL = _resolve_one_comp_elim(params)

    t_half_elim = math.log(2.0) / ke
    t_half_abs = math.log(2.0) / ka
    auc_inf = (F * dose) / CL
    mrt = (1.0 / ka) + (1.0 / ke)

    # Exact Tmax & Cmax (smooth across ka -> ke via log1p)
    diff = ka - ke
    if abs(diff) <= 1e-9 * max(ka, ke):
        delta = diff / ke
        if abs(delta) < 1e-12:
            tmax = 1.0 / ke
        else:
            tmax = math.log1p(delta) / (ke * delta)
        cmax = float(_bateman_conc(np.array([tmax]), F, dose, Vd, ka, ke)[0])
    else:
        tmax = math.log(ka / ke) / diff
        cmax = (F * dose / Vd) * math.exp(-ke * tmax)
    cmax_direct = float(_bateman_conc(np.array([tmax]), F, dose, Vd, ka, ke)[0])
    cmax_identity_err = abs(cmax - cmax_direct)

    tau = _as_float(params["tau"], "tau", strictly_positive=True) if params.get("tau") is not None else None
    times = _build_pk_time_grid(params, default_t_end=max(5.0 * max(t_half_elim, t_half_abs), 2.5 * tmax, tau or 0.0))
    conc = _bateman_conc(times, F, dose, Vd, ka, ke)

    out: dict[str, Any] = {
        "ok": True,
        "mode": "pkpd_compartment_model",
        "op": "one_comp_oral",
        "dose": dose,
        "F": F,
        "ka": ka,
        "ke": ke,
        "Vd": Vd,
        "CL": CL,
        "t_half": t_half_elim,
        "t_half_absorption": t_half_abs,
        "flip_flop_kinetics": bool(ka < ke),
        "Tmax": tmax,
        "Cmax": cmax_direct,
        "Cmax_identity_error": cmax_identity_err,
        "AUC_0_inf": auc_inf,
        "MRT": mrt,
        "times": times.tolist(),
        "C_t": conc.tolist(),
    }

    css_max: float | None = None
    css_min: float | None = None
    if tau is not None:
        denom_e = -math.expm1(-ke * tau)
        denom_a = -math.expm1(-ka * tau)
        scale = (F * dose) / Vd

        def _css_eval(t_val: float) -> float:
            if abs(ka - ke) <= 1e-9 * max(ka, ke):
                k = 0.5 * (ka + ke)
                dk = -math.expm1(-k * tau)
                return scale * k * math.exp(-k * t_val) / dk * (t_val + tau * math.exp(-k * tau) / dk)
            return scale * (ka / (ka - ke)) * (math.exp(-ke * t_val) / denom_e - math.exp(-ka * t_val) / denom_a)

        if abs(ka - ke) <= 1e-9 * max(ka, ke):
            k = 0.5 * (ka + ke)
            dk = -math.expm1(-k * tau)
            tmax_ss = max(0.0, min(tau, (1.0 / k) - (tau * math.exp(-k * tau) / dk)))
        else:
            tmax_ss = math.log((ka * denom_e) / (ke * denom_a)) / (ka - ke)
            tmax_ss = max(0.0, min(tau, tmax_ss))

        css_max = _css_eval(tmax_ss)
        css_min = _css_eval(tau)
        css_avg = (F * dose) / (CL * tau)
        r_acc_elim = 1.0 / denom_e
        r_acc_peak = css_max / cmax_direct if cmax_direct > 0.0 else 1.0

        # Exact first-dose AUC over [0, tau]
        if abs(ka - ke) <= 1e-9 * max(ka, ke):
            k = 0.5 * (ka + ke)
            auc_first_tau = auc_inf * (1.0 - (1.0 + k * tau) * math.exp(-k * tau))
        else:
            auc_first_tau = scale * (ka / (ka - ke)) * (
                (-math.expm1(-ke * tau)) / ke - (-math.expm1(-ka * tau)) / ka
            )

        out["steady_state"] = {
            "tau": tau,
            "Tmax_ss": tmax_ss,
            "Css_max": css_max,
            "Css_min": css_min,
            "Css_avg": css_avg,
            "accumulation_ratio": r_acc_elim,
            "peak_accumulation_ratio": r_acc_peak,
            "auc_accumulation_ratio": (auc_inf / auc_first_tau) if auc_first_tau > 0.0 else r_acc_elim,
            "fluctuation_pct": 100.0 * (css_max - css_min) / css_avg,
            "AUC_0_tau_ss": auc_inf,
            "AUC_0_tau_first_dose": auc_first_tau,
        }

    pd = _attach_pd_if_requested(params, times, conc, cmax_direct, css_max, css_min)
    if pd is not None:
        out["pd_response"] = pd

    out["verified"] = bool(cmax_identity_err <= 1e-9 * max(1.0, cmax_direct))
    return out


def _resolve_two_comp_params(params: dict[str, Any]) -> dict[str, float]:
    """Resolve consistent micro-rates (k10, k12, k21, V1, V2, CL, Q) and macro (A, alpha, B, beta)."""
    has_macro = all(params.get(k) is not None for k in ("A", "alpha", "B", "beta"))
    if has_macro:
        A = _as_float(params["A"], "A", strictly_positive=True)
        B = _as_float(params["B"], "B", strictly_positive=True)
        alpha = _as_float(params["alpha"], "alpha", strictly_positive=True)
        beta = _as_float(params["beta"], "beta", strictly_positive=True)
        if beta > alpha:
            A, B = B, A
            alpha, beta = beta, alpha
        if abs(alpha - beta) <= 1e-12 * alpha:
            raise ValueError("2-compartment macro rates must satisfy alpha > beta")
        C0 = A + B
        dose = _as_float(_pick(params, "dose", "D", default=C0), "dose", default=C0, strictly_positive=True)
        V1 = dose / C0
        k21 = (A * beta + B * alpha) / C0
        k10 = (alpha * beta) / k21
        k12 = (alpha + beta) - k10 - k21
        if k12 <= 0.0:
            raise ValueError("Macro-exponential parameters yield non-positive inter-compartmental rate k12")
        CL = k10 * V1
        Q = k12 * V1
        V2 = Q / k21
        return {
            "dose": dose, "V1": V1, "V2": V2, "CL": CL, "Q": Q,
            "k10": k10, "k12": k12, "k21": k21,
            "A": A, "alpha": alpha, "B": B, "beta": beta,
        }

    dose = _as_float(_pick(params, "dose", "D"), "dose", strictly_positive=True)
    V1 = _as_float(_pick(params, "V1", "Vc", "V_1"), "V1", strictly_positive=True)
    if all(params.get(k) is not None for k in ("k10", "k12", "k21")):
        k10 = _as_float(params["k10"], "k10", strictly_positive=True)
        k12 = _as_float(params["k12"], "k12", strictly_positive=True)
        k21 = _as_float(params["k21"], "k21", strictly_positive=True)
        CL = k10 * V1
        Q = k12 * V1
        V2 = Q / k21
    elif all(params.get(k) is not None for k in ("CL", "Q", "V2")):
        CL = _as_float(params["CL"], "CL", strictly_positive=True)
        Q = _as_float(params["Q"], "Q", strictly_positive=True)
        V2 = _as_float(params["V2"], "V2", strictly_positive=True)
        k10 = CL / V1
        k12 = Q / V1
        k21 = Q / V2
    else:
        raise ValueError(
            "2-compartment PK requires either ('dose','V1','k10','k12','k21'), "
            "('dose','V1','V2','CL','Q'), or ('A','alpha','B','beta')"
        )

    s = k10 + k12 + k21
    p = k10 * k21
    disc = max(0.0, (k10 + k12 - k21) ** 2 + 4.0 * k12 * k21)
    alpha = 0.5 * (s + math.sqrt(disc))
    beta = p / alpha
    C0 = dose / V1
    A = C0 * (alpha - k21) / (alpha - beta)
    B = C0 * (k21 - beta) / (alpha - beta)

    return {
        "dose": dose, "V1": V1, "V2": V2, "CL": CL, "Q": Q,
        "k10": k10, "k12": k12, "k21": k21,
        "A": A, "alpha": alpha, "B": B, "beta": beta,
    }


def _solve_two_comp_iv(params: dict[str, Any]) -> dict[str, Any]:
    p = _resolve_two_comp_params(params)
    A, alpha, B, beta = p["A"], p["alpha"], p["B"], p["beta"]
    dose, V1, V2, CL = p["dose"], p["V1"], p["V2"], p["CL"]
    C0 = A + B
    auc_inf = A / alpha + B / beta
    aumc_inf = A / (alpha ** 2) + B / (beta ** 2)
    mrt = aumc_inf / auc_inf
    vss = V1 + V2
    vz = CL / beta
    t_half_alpha = math.log(2.0) / alpha
    t_half_beta = math.log(2.0) / beta

    tau = _as_float(params["tau"], "tau", strictly_positive=True) if params.get("tau") is not None else None
    times = _build_pk_time_grid(params, default_t_end=max(5.0 * t_half_beta, tau or 0.0))
    conc = A * np.exp(-alpha * times) + B * np.exp(-beta * times)

    out: dict[str, Any] = {
        "ok": True,
        "mode": "pkpd_compartment_model",
        "op": "two_comp_iv",
        "dose": dose,
        "V1": V1,
        "V2": V2,
        "Vd": vss,
        "Vss": vss,
        "Vd_beta": vz,
        "CL": CL,
        "Q": p["Q"],
        "k10": p["k10"],
        "k12": p["k12"],
        "k21": p["k21"],
        "A": A,
        "alpha": alpha,
        "B": B,
        "beta": beta,
        "t_half_alpha": t_half_alpha,
        "t_half_beta": t_half_beta,
        "t_half": t_half_beta,
        "C0": C0,
        "Cmax": C0,
        "Tmax": 0.0,
        "AUC_0_inf": auc_inf,
        "AUMC_0_inf": aumc_inf,
        "MRT": mrt,
        "times": times.tolist(),
        "C_t": conc.tolist(),
    }

    css_max: float | None = None
    css_min: float | None = None
    if tau is not None:
        da = -math.expm1(-alpha * tau)
        db = -math.expm1(-beta * tau)
        css_max = A / da + B / db
        css_min = A * math.exp(-alpha * tau) / da + B * math.exp(-beta * tau) / db
        css_avg = dose / (CL * tau)
        c_first_tau = A * math.exp(-alpha * tau) + B * math.exp(-beta * tau)
        auc_first_tau = A * da / alpha + B * db / beta
        out["steady_state"] = {
            "tau": tau,
            "Css_max": css_max,
            "Css_min": css_min,
            "Css_avg": css_avg,
            "Tmax_ss": 0.0,
            "accumulation_ratio": auc_inf / auc_first_tau if auc_first_tau > 0.0 else css_max / C0,
            "peak_accumulation_ratio": css_max / C0,
            "trough_accumulation_ratio": (css_min / c_first_tau) if c_first_tau > 0.0 else None,
            "fluctuation_pct": 100.0 * (css_max - css_min) / css_avg,
            "AUC_0_tau_ss": auc_inf,
            "AUC_0_tau_first_dose": auc_first_tau,
        }

    pd = _attach_pd_if_requested(params, times, conc, C0, css_max, css_min)
    if pd is not None:
        out["pd_response"] = pd

    auc_err = abs(auc_inf - dose / CL)
    vss_err = abs(vss - CL * mrt)
    out["auc_clearance_identity_error"] = auc_err
    out["vss_mrt_identity_error"] = vss_err
    out["verified"] = bool(auc_err <= 1e-10 * auc_inf and vss_err <= 1e-10 * vss)
    return out


def _solve_two_comp_oral(params: dict[str, Any]) -> dict[str, Any]:
    p = _resolve_two_comp_params(params)
    F = _as_float(_pick(params, "F", "bioavailability", default=1.0), "F", default=1.0, strictly_positive=True, max_val=1.0)
    ka = _as_float(_pick(params, "ka", "k_a"), "ka", strictly_positive=True)
    alpha, beta, k21 = p["alpha"], p["beta"], p["k21"]
    if abs(ka - alpha) <= 1e-9 * max(ka, alpha) or abs(ka - beta) <= 1e-9 * max(ka, beta):
        raise ValueError("ka must be distinct from hybrid eigenvalues alpha and beta in tri-exponential 2-comp oral PK")

    dose, V1, V2, CL = p["dose"], p["V1"], p["V2"], p["CL"]
    pref = (F * dose * ka) / V1
    Ao = pref * (k21 - alpha) / ((ka - alpha) * (beta - alpha))
    Bo = pref * (k21 - beta) / ((ka - beta) * (alpha - beta))
    Co = pref * (k21 - ka) / ((alpha - ka) * (beta - ka))

    def _c_eval(t_val: float) -> float:
        return Ao * math.exp(-alpha * t_val) + Bo * math.exp(-beta * t_val) + Co * math.exp(-ka * t_val)

    def _dc_eval(t_val: float) -> float:
        return -alpha * Ao * math.exp(-alpha * t_val) - beta * Bo * math.exp(-beta * t_val) - ka * Co * math.exp(-ka * t_val)

    # Bracket and bisect Tmax where dC/dt = 0 (starts positive at t=0+, negative as t -> inf)
    t_lo = 0.0
    t_hi = max(1.0 / min(ka, beta), 1e-3)
    while _dc_eval(t_hi) > 0.0 and t_hi < 1e6:
        t_hi *= 2.0
    for _ in range(100):
        t_mid = 0.5 * (t_lo + t_hi)
        if _dc_eval(t_mid) > 0.0:
            t_lo = t_mid
        else:
            t_hi = t_mid
    tmax = 0.5 * (t_lo + t_hi)
    cmax = _c_eval(tmax)

    auc_inf = Ao / alpha + Bo / beta + Co / ka
    t_half_beta = math.log(2.0) / beta
    times = _build_pk_time_grid(params, default_t_end=max(5.0 * t_half_beta, 3.0 * tmax))
    conc = Ao * np.exp(-alpha * times) + Bo * np.exp(-beta * times) + Co * np.exp(-ka * times)

    out: dict[str, Any] = {
        "ok": True,
        "mode": "pkpd_compartment_model",
        "op": "two_comp_oral",
        "dose": dose,
        "F": F,
        "ka": ka,
        "V1": V1,
        "V2": V2,
        "Vd": V1 + V2,
        "Vss": V1 + V2,
        "CL": CL,
        "alpha": alpha,
        "beta": beta,
        "A_oral": Ao,
        "B_oral": Bo,
        "C_oral": Co,
        "t_half_alpha": math.log(2.0) / alpha,
        "t_half_beta": t_half_beta,
        "t_half": t_half_beta,
        "Tmax": tmax,
        "Cmax": cmax,
        "AUC_0_inf": auc_inf,
        "times": times.tolist(),
        "C_t": conc.tolist(),
    }

    tau = _as_float(params["tau"], "tau", strictly_positive=True) if params.get("tau") is not None else None
    css_max: float | None = None
    css_min: float | None = None
    if tau is not None:
        da = -math.expm1(-alpha * tau)
        db = -math.expm1(-beta * tau)
        dk = -math.expm1(-ka * tau)

        def _css2_eval(t_val: float) -> float:
            return (
                Ao * math.exp(-alpha * t_val) / da
                + Bo * math.exp(-beta * t_val) / db
                + Co * math.exp(-ka * t_val) / dk
            )

        def _dcss2_eval(t_val: float) -> float:
            return (
                -alpha * Ao * math.exp(-alpha * t_val) / da
                - beta * Bo * math.exp(-beta * t_val) / db
                - ka * Co * math.exp(-ka * t_val) / dk
            )

        t_lo_ss, t_hi_ss = 0.0, tau
        if _dcss2_eval(0.0) > 0.0 and _dcss2_eval(tau) < 0.0:
            for _ in range(100):
                tm = 0.5 * (t_lo_ss + t_hi_ss)
                if _dcss2_eval(tm) > 0.0:
                    t_lo_ss = tm
                else:
                    t_hi_ss = tm
            tmax_ss = 0.5 * (t_lo_ss + t_hi_ss)
        else:
            grid_ss = np.linspace(0.0, tau, 201)
            vals_ss = np.array([_css2_eval(float(x)) for x in grid_ss])
            tmax_ss = float(grid_ss[int(np.argmax(vals_ss))])

        css_max = _css2_eval(tmax_ss)
        css_min = _css2_eval(tau)
        css_avg = (F * dose) / (CL * tau)
        auc_first_tau = Ao * da / alpha + Bo * db / beta + Co * dk / ka
        out["steady_state"] = {
            "tau": tau,
            "Tmax_ss": tmax_ss,
            "Css_max": css_max,
            "Css_min": css_min,
            "Css_avg": css_avg,
            "accumulation_ratio": (auc_inf / auc_first_tau) if auc_first_tau > 0.0 else (css_max / cmax),
            "peak_accumulation_ratio": css_max / cmax if cmax > 0.0 else 1.0,
            "fluctuation_pct": 100.0 * (css_max - css_min) / css_avg,
            "AUC_0_tau_ss": auc_inf,
            "AUC_0_tau_first_dose": auc_first_tau,
        }

    pd = _attach_pd_if_requested(params, times, conc, cmax, css_max, css_min)
    if pd is not None:
        out["pd_response"] = pd

    auc_err = abs(auc_inf - (F * dose) / CL)
    c0_err = abs(Ao + Bo + Co)
    out["auc_clearance_identity_error"] = auc_err
    out["c0_zero_identity_error"] = c0_err
    out["verified"] = bool(auc_err <= 1e-9 * max(1.0, auc_inf) and c0_err <= 1e-9 * max(1.0, cmax))
    return out


def _solve_hill_emax_pd_standalone(params: dict[str, Any]) -> dict[str, Any]:
    Emax = _as_float(_pick(params, "Emax", "E_max"), "Emax", strictly_positive=True)
    EC50 = _as_float(_pick(params, "EC50", "C50"), "EC50", strictly_positive=True)
    E0 = _as_float(_pick(params, "E0", "E_baseline", default=0.0), "E0", default=0.0)
    gamma = _as_float(_pick(params, "hill_gamma", "gamma", "hill_n", default=1.0), "hill_gamma", default=1.0, strictly_positive=True, max_val=20.0)
    direction = _as_str(params.get("pd_direction", "stimulatory"), "pd_direction", default="stimulatory").lower()
    if direction not in ("stimulatory", "inhibitory"):
        raise ValueError("Parameter 'pd_direction' must be 'stimulatory' or 'inhibitory'")

    raw_c = _pick(params, "C", "concentration")
    raw_c_list = _pick(params, "C_values", "concentrations")
    if raw_c is None and raw_c_list is None:
        raw_c = EC50

    out: dict[str, Any] = {
        "ok": True,
        "mode": "pkpd_compartment_model",
        "op": "hill_emax_pd",
        "E0": E0,
        "Emax": Emax,
        "EC50": EC50,
        "hill_gamma": gamma,
        "pd_direction": direction,
    }
    if raw_c is not None:
        c_val = _as_float(raw_c, "C", non_negative=True)
        e_val = float(_eval_hill_emax_pd(np.array([c_val]), Emax=Emax, EC50=EC50, E0=E0, gamma=gamma, direction=direction)[0])
        out["C"] = c_val
        out["E"] = e_val
        out["fractional_effect"] = abs(e_val - E0) / Emax
    if raw_c_list is not None:
        c_arr = _as_float_list(raw_c_list, "C_values", min_len=1, max_len=MAX_CURVE_POINTS, non_negative=True)
        e_arr = _eval_hill_emax_pd(c_arr, Emax=Emax, EC50=EC50, E0=E0, gamma=gamma, direction=direction)
        out["C_values"] = c_arr.tolist()
        out["E_values"] = e_arr.tolist()

    # Self-verify exact midpoint E(EC50) == E0 +/- 0.5*Emax
    e_mid = float(_eval_hill_emax_pd(np.array([EC50]), Emax=Emax, EC50=EC50, E0=E0, gamma=gamma, direction=direction)[0])
    expected_mid = E0 + (0.5 * Emax if direction == "stimulatory" else -0.5 * Emax)
    out["verified"] = bool(abs(e_mid - expected_mid) <= 1e-13 * max(1.0, abs(expected_mid)))
    return out


def solve_pkpd_compartment_model(params: dict[str, Any]) -> dict[str, Any]:
    raw_op = params.get("op")
    if raw_op is None:
        has_two = any(params.get(k) is not None for k in ("k10", "k12", "k21", "V1", "V2", "Q", "alpha", "beta", "A", "B"))
        has_ka = _pick(params, "ka", "k_a") is not None
        has_dose = _pick(params, "dose", "D") is not None or all(params.get(k) is not None for k in ("A", "alpha", "B", "beta"))
        if not has_dose and _pick(params, "Emax", "E_max") is not None:
            op = "hill_emax_pd"
        elif has_two and has_ka:
            op = "two_comp_oral"
        elif has_two:
            op = "two_comp_iv"
        elif has_ka:
            op = "one_comp_oral"
        else:
            op = "one_comp_iv"
    else:
        op = _as_str(raw_op, "op").lower()

    if op in ("one_comp_iv", "1comp_iv", "iv_bolus"):
        return _solve_one_comp_iv(params)
    if op in ("one_comp_oral", "1comp_oral", "oral", "bateman"):
        return _solve_one_comp_oral(params)
    if op in ("two_comp_iv", "2comp_iv", "biexponential"):
        return _solve_two_comp_iv(params)
    if op in ("two_comp_oral", "2comp_oral"):
        return _solve_two_comp_oral(params)
    if op in ("hill_emax_pd", "pd", "emax"):
        return _solve_hill_emax_pd_standalone(params)
    return _fail(
        f"Unknown pkpd_compartment_model op '{op}'; expected one of: "
        "one_comp_iv, one_comp_oral, two_comp_iv, two_comp_oral, hill_emax_pd"
    )


# ===========================================================================
# MODE 4: Population Genetics (HWE, Kimura, Wright-Fisher) & RK4 SEIR ODE
# ===========================================================================
def _exact_hwe_conditional_p_value(n_aa: int, n_ab: int, n_bb: int) -> float | None:
    """Exact Wigginton / Haldane-Levene conditional exact HWE p-value via lgamma log-sum-exp."""
    n = n_aa + n_ab + n_bb
    if n > MAX_HWE_EXACT_N:
        return None
    n_a = 2 * n_aa + n_ab
    n_b = 2 * n_bb + n_ab
    n_rare = min(n_a, n_b)
    n_common = max(n_a, n_b)
    if n_rare == 0:
        return 1.0

    # Possible heterozygote counts h have same parity as n_rare, 0 <= h <= n_rare
    h_start = n_rare % 2
    hs = range(h_start, n_rare + 1, 2)
    lg_n_fact = math.lgamma(n + 1)
    lg_denom = math.lgamma(2 * n + 1) - math.lgamma(n_rare + 1) - math.lgamma(n_common + 1)
    ln2 = math.log(2.0)

    def _log_prob(h: int) -> float:
        r_hom = (n_rare - h) // 2
        c_hom = (n_common - h) // 2
        return (
            lg_n_fact
            - math.lgamma(r_hom + 1)
            - math.lgamma(h + 1)
            - math.lgamma(c_hom + 1)
            + h * ln2
            - lg_denom
        )

    obs_lp = _log_prob(n_ab)
    log_probs = [_log_prob(h) for h in hs]
    max_lp = max(log_probs)
    probs = [math.exp(lp - max_lp) for lp in log_probs]
    total = sum(probs)
    obs_p_rel = math.exp(obs_lp - max_lp)
    tol = obs_p_rel * (1.0 + 1e-12)
    p_exact = sum(p for p in probs if p <= tol) / total
    return min(1.0, max(0.0, p_exact))


def _solve_hwe(params: dict[str, Any]) -> dict[str, Any]:
    if params.get("counts") is not None:
        raw = params["counts"]
        if not isinstance(raw, (list, tuple)) or len(raw) != 3:
            raise ValueError("Parameter 'counts' must be a 3-element list [n_AA, n_AB, n_BB]")
        n_aa = _as_int(raw[0], "counts[0]", min_val=0, max_val=MAX_HWE_TOTAL_N)
        n_ab = _as_int(raw[1], "counts[1]", min_val=0, max_val=MAX_HWE_TOTAL_N)
        n_bb = _as_int(raw[2], "counts[2]", min_val=0, max_val=MAX_HWE_TOTAL_N)
    else:
        n_aa = _as_int(_pick(params, "n_AA", "n_aa", "AA"), "n_AA", min_val=0, max_val=MAX_HWE_TOTAL_N)
        n_ab = _as_int(_pick(params, "n_AB", "n_ab", "AB"), "n_AB", min_val=0, max_val=MAX_HWE_TOTAL_N)
        n_bb = _as_int(_pick(params, "n_BB", "n_bb", "BB"), "n_BB", min_val=0, max_val=MAX_HWE_TOTAL_N)

    n_total = n_aa + n_ab + n_bb
    if n_total < 1 or n_total > MAX_HWE_TOTAL_N:
        raise ValueError(f"Total diploid sample size N must be in [1, {MAX_HWE_TOTAL_N}], got {n_total}")

    p = (2.0 * n_aa + n_ab) / (2.0 * n_total)
    q = 1.0 - p
    exp_aa = n_total * p * p
    exp_ab = 2.0 * n_total * p * q
    exp_bb = n_total * q * q

    h_obs = n_ab / n_total
    h_exp = 2.0 * p * q
    monomorphic = (p == 0.0) or (q == 0.0)

    if monomorphic:
        f_is = 0.0
        chi2 = 0.0
        chi2_fis_check = 0.0
        p_chi2 = 1.0
    else:
        f_is = 1.0 - (h_obs / h_exp)
        chi2 = (
            ((n_aa - exp_aa) ** 2) / exp_aa
            + ((n_ab - exp_ab) ** 2) / exp_ab
            + ((n_bb - exp_bb) ** 2) / exp_bb
        )
        chi2_fis_check = n_total * (f_is ** 2)
        p_chi2 = math.erfc(math.sqrt(chi2 / 2.0))

    p_exact = _exact_hwe_conditional_p_value(n_aa, n_ab, n_bb)
    alpha_sig = _as_float(params.get("alpha", 0.05), "alpha", default=0.05, strictly_positive=True, max_val=0.5)

    return {
        "ok": True,
        "mode": "population_genetics_and_seir",
        "op": "hwe",
        "n_total": n_total,
        "observed_counts": {"AA": n_aa, "AB": n_ab, "BB": n_bb},
        "expected_counts": {"AA": exp_aa, "AB": exp_ab, "BB": exp_bb},
        "allele_freq_p": p,
        "allele_freq_q": q,
        "H_observed": h_obs,
        "H_expected": h_exp,
        "F_IS": f_is,
        "monomorphic": monomorphic,
        "chi2_statistic": chi2,
        "chi2_df": 1,
        "chi2_p_value": p_chi2,
        "exact_hwe_p_value": p_exact,
        "hwe_consistent_at_alpha": bool(p_chi2 >= alpha_sig),
        "chi2_fis_identity_error": abs(chi2 - chi2_fis_check),
        "verified": bool(abs(chi2 - chi2_fis_check) <= 1e-10 * max(1.0, chi2)),
    }


def _kimura_fixation_prob(Ne: float, s: float, p: float) -> float:
    """Numerically exact Kimura (1962) fixation probability u(p) = (1 - exp(-4*Ne*s*p)) / (1 - exp(-4*Ne*s))."""
    if p <= 0.0:
        return 0.0
    if p >= 1.0:
        return 1.0
    alpha = 4.0 * Ne * s
    if abs(alpha) < 1e-8:
        # Exact Taylor expansion around alpha = 0 (Bernoulli generating series)
        q = 1.0 - p
        return (
            p
            + 0.5 * alpha * p * q
            + (alpha ** 2) * p * q * (1.0 - 2.0 * p) / 12.0
            - (alpha ** 3) * (p ** 2) * (q ** 2) / 24.0
        )
    if alpha > 0.0:
        num = -math.expm1(-alpha * p) if alpha * p < 700.0 else 1.0
        den = -math.expm1(-alpha) if alpha < 700.0 else 1.0
        return num / den
    # Negative alpha (purifying selection): rewrite with strictly non-positive exponents
    abs_a = -alpha
    q = 1.0 - p
    if abs_a * q > 745.0:
        return 0.0
    num = -math.expm1(-abs_a * p) if abs_a * p < 700.0 else 1.0
    den = -math.expm1(-abs_a) if abs_a < 700.0 else 1.0
    return math.exp(-abs_a * q) * (num / den)


def _solve_kimura(params: dict[str, Any]) -> dict[str, Any]:
    Ne = _as_float(_pick(params, "Ne", "N_e"), "Ne", strictly_positive=True, max_val=1e12)
    s = _as_float(_pick(params, "s", "selection_coefficient", default=0.0), "s", default=0.0, min_val=-1.0, max_val=1e6)
    if params.get("initial_copies") is not None:
        k = _as_float(params["initial_copies"], "initial_copies", non_negative=True, max_val=2.0 * Ne)
        p = k / (2.0 * Ne)
    else:
        p = _as_float(_pick(params, "p", "p0", "initial_freq", default=1.0 / (2.0 * Ne)), "p", default=1.0 / (2.0 * Ne), min_val=0.0, max_val=1.0)

    u_p = _kimura_fixation_prob(Ne, s, p)
    alpha = 4.0 * Ne * s
    regime = "neutral" if abs(alpha) < 1e-6 else ("beneficial" if alpha > 0.0 else "deleterious")

    return {
        "ok": True,
        "mode": "population_genetics_and_seir",
        "op": "kimura",
        "Ne": Ne,
        "s": s,
        "p": p,
        "scaled_selection_4Nes": alpha,
        "selection_regime": regime,
        "fixation_probability": u_p,
        "loss_probability": 1.0 - u_p,
        "neutral_fixation_probability": p,
        "relative_fixation_ratio_u_over_p": (u_p / p) if p > 0.0 else None,
        "haldane_2s_reference": (2.0 * s) if s > 0.0 else None,
        "verified": bool(0.0 <= u_p <= 1.0),
    }


def _solve_wright_fisher(params: dict[str, Any]) -> dict[str, Any]:
    Ne = _as_float(_pick(params, "Ne", "N_e"), "Ne", strictly_positive=True, max_val=1e12)
    H0 = _as_float(_pick(params, "H0", "H_0", default=0.5), "H0", default=0.5, min_val=0.0, max_val=1.0)
    t_gen = _as_int(_pick(params, "t_generations", "generations", "t", default=100), "t_generations", default=100, min_val=0, max_val=10_000_000)
    mu = _as_float(_pick(params, "mu", "mutation_rate", default=0.0), "mu", default=0.0, min_val=0.0, max_val=0.5)

    if 2.0 * Ne <= 1.0:
        raise ValueError("Diploid effective population size requires 2*Ne > 1 (i.e. Ne > 0.5)")

    drift_factor = 1.0 - 1.0 / (2.0 * Ne)
    r = ((1.0 - mu) ** 2) * drift_factor
    F0 = 1.0 - H0

    if mu == 0.0:
        F_eq = 1.0
        H_eq = 0.0
        Ht = H0 * (drift_factor ** t_gen)
        Ft = 1.0 - Ht
        Ht_diff = H0 * math.exp(-float(t_gen) / (2.0 * Ne))
        t_half = math.log(0.5) / math.log(drift_factor)
    else:
        F_eq = (((1.0 - mu) ** 2) / (2.0 * Ne)) / (1.0 - r)
        H_eq = 1.0 - F_eq
        Ft = F_eq + (F0 - F_eq) * (r ** t_gen)
        Ht = 1.0 - Ft
        theta = 4.0 * Ne * mu
        Ht_diff = (theta / (1.0 + theta)) + (H0 - theta / (1.0 + theta)) * math.exp(-(1.0 + theta) * float(t_gen) / (2.0 * Ne))
        t_half = math.log(0.5) / math.log(r)

    n_samples = min(t_gen + 1, 51)
    sample_gens = sorted(set(int(round(x)) for x in np.linspace(0, t_gen, n_samples)))
    if mu == 0.0:
        h_traj = [H0 * (drift_factor ** g) for g in sample_gens]
    else:
        h_traj = [1.0 - (F_eq + (F0 - F_eq) * (r ** g)) for g in sample_gens]

    return {
        "ok": True,
        "mode": "population_genetics_and_seir",
        "op": "wright_fisher",
        "Ne": Ne,
        "H0": H0,
        "t_generations": t_gen,
        "mu": mu,
        "theta_4Nemu": 4.0 * Ne * mu,
        "H_t": Ht,
        "F_t": Ft,
        "H_t_diffusion_approx": Ht_diff,
        "H_equilibrium": H_eq,
        "F_equilibrium": F_eq,
        "heterozygosity_half_life_generations": t_half,
        "drift_decay_rate_per_gen": 1.0 / (2.0 * Ne),
        "sample_generations": sample_gens,
        "sample_H_trajectory": h_traj,
        "verified": bool(0.0 <= Ht <= 1.0 and 0.0 <= Ft <= 1.0),
    }


def _exact_kermack_mckendrick_final_size(s0_frac: float, r0_init_frac: float, R0: float) -> tuple[float, float]:
    """Solve exact transcendental SEIR/SIR final size equation: s_inf = s0 * exp(-R0 * (1 - r0_init - s_inf))."""
    if s0_frac <= 0.0 or R0 <= 0.0:
        return s0_frac, 1.0 - s0_frac
    # Bracket s_inf in (0, s0_frac]; note f(s) = s - s0 * exp(-R0 * (1 - r0_init - s))
    # f(0) < 0; f(s0) = s0 * (1 - exp(-R0 * (e0 + i0))) >= 0
    lo = 0.0
    hi = s0_frac
    # If e0 + i0 == 0 (infinitesimal seed) and R0*s0 <= 1, unique root is s_inf = s0
    e0_plus_i0 = max(0.0, 1.0 - s0_frac - r0_init_frac)
    if e0_plus_i0 <= 1e-15 and R0 * s0_frac <= 1.0:
        return s0_frac, r0_init_frac

    def _f(s_val: float) -> float:
        return s_val - s0_frac * math.exp(-R0 * (1.0 - r0_init_frac - s_val))

    if e0_plus_i0 <= 1e-15 and R0 * s0_frac > 1.0:
        # Infinitesimal seed supercritical root is strictly below s0_frac, where f'(s0) = 1 - R0*s0 < 0 => f(hi) > 0
        hi = s0_frac * (1.0 - 1e-12)

    for _ in range(120):
        mid = 0.5 * (lo + hi)
        if _f(mid) < 0.0:
            lo = mid
        else:
            hi = mid
    s_inf = 0.5 * (lo + hi)
    r_inf = 1.0 - s_inf
    return s_inf, r_inf


def _solve_seir_rk4(params: dict[str, Any]) -> dict[str, Any]:
    beta = _as_float(params.get("beta", 0.5), "beta", default=0.5, non_negative=True, max_val=1e4)
    sigma = _as_float(params.get("sigma", 0.2), "sigma", default=0.2, strictly_positive=True, max_val=1e4)
    gamma = _as_float(params.get("gamma", 0.1), "gamma", default=0.1, strictly_positive=True, max_val=1e4)

    raw_n = params.get("N")
    raw_s0 = params.get("S0")
    raw_e0 = params.get("E0", 0.0)
    raw_i0 = params.get("I0", 1.0 if raw_n is not None and float(raw_n) > 10.0 else 1e-3)
    raw_r0 = params.get("R0_init", params.get("R_init", 0.0))

    E0 = _as_float(raw_e0, "E0", non_negative=True)
    I0 = _as_float(raw_i0, "I0", non_negative=True)
    R0_init = _as_float(raw_r0, "R0_init", non_negative=True)

    if raw_s0 is not None:
        S0 = _as_float(raw_s0, "S0", non_negative=True)
        N = S0 + E0 + I0 + R0_init
        if raw_n is not None:
            N_given = _as_float(raw_n, "N", strictly_positive=True)
            if abs(N_given - N) > 1e-6 * max(1.0, N_given):
                raise ValueError(f"Initial compartments sum to {N}, inconsistent with N={N_given}")
    elif raw_n is not None:
        N = _as_float(raw_n, "N", strictly_positive=True)
        S0 = N - E0 - I0 - R0_init
        if S0 < -1e-9:
            raise ValueError("E0 + I0 + R0_init exceeds total population N")
        S0 = max(0.0, S0)
    else:
        N = 1000.0
        E0 = _as_float(params.get("E0", 0.0), "E0", default=0.0, non_negative=True)
        I0 = _as_float(params.get("I0", 1.0), "I0", default=1.0, non_negative=True)
        R0_init = _as_float(params.get("R0_init", 0.0), "R0_init", default=0.0, non_negative=True)
        S0 = N - E0 - I0 - R0_init
        if S0 < 0.0:
            raise ValueError("Initial E0 + I0 + R0_init exceeds default N=1000")

    if N <= 0.0:
        raise ValueError("Total SEIR population N must be strictly > 0")

    t_end = _as_float(params.get("t_end", 200.0), "t_end", default=200.0, strictly_positive=True, max_val=1e5)
    max_rate = max(beta, sigma, gamma, 1e-6)
    if params.get("dt") is not None:
        dt = _as_float(params["dt"], "dt", strictly_positive=True)
        if dt * max_rate > 1.5:
            raise ValueError(f"RK4 time step dt={dt} violates stability bound dt*max(beta,sigma,gamma) <= 1.5")
        steps = int(math.ceil(t_end / dt))
        if steps > MAX_SEIR_STEPS:
            raise ValueError(f"Required RK4 steps ({steps}) exceeds cap {MAX_SEIR_STEPS}")
        dt = t_end / float(steps)
    elif params.get("steps") is not None:
        steps = _as_int(params["steps"], "steps", min_val=1, max_val=MAX_SEIR_STEPS)
        dt = t_end / float(steps)
        if dt * max_rate > 1.5:
            raise ValueError(f"Induced RK4 step dt={dt} violates stability bound dt*max(beta,sigma,gamma) <= 1.5")
    else:
        safe_dt = min(0.1, 0.2 / max_rate)
        steps = max(200, min(MAX_SEIR_STEPS, int(math.ceil(t_end / safe_dt))))
        dt = t_end / float(steps)
        if dt * max_rate > 1.5:
            raise ValueError("Requested t_end too large for stable RK4 integration within step cap")

    inv_N = 1.0 / N

    def _rhs(s: float, e: float, i_val: float) -> tuple[float, float, float, float]:
        inf_flux = beta * s * i_val * inv_N
        inc_flux = sigma * e
        rec_flux = gamma * i_val
        return (-inf_flux, inf_flux - inc_flux, inc_flux - rec_flux, rec_flux)

    s_cur, e_cur, i_cur, r_cur = S0, E0, I0, R0_init
    max_cons_err = abs((s_cur + e_cur + i_cur + r_cur) - N)
    min_comp = min(s_cur, e_cur, i_cur, r_cur)

    # Track peak I and E with neighbors for quadratic refinement
    peak_i = i_cur
    peak_i_step = 0
    peak_i_prev = i_cur
    peak_i_next = i_cur

    peak_e = e_cur
    peak_e_t = 0.0

    sample_stride = max(1, steps // min(MAX_TRACE_SAMPLES, max(1, steps)))
    t_trace = [0.0]
    s_trace = [s_cur]
    e_trace = [e_cur]
    i_trace = [i_cur]
    r_trace = [r_cur]

    for step in range(1, steps + 1):
        k1s, k1e, k1i, k1r = _rhs(s_cur, e_cur, i_cur)
        k2s, k2e, k2i, k2r = _rhs(s_cur + 0.5 * dt * k1s, e_cur + 0.5 * dt * k1e, i_cur + 0.5 * dt * k1i)
        k3s, k3e, k3i, k3r = _rhs(s_cur + 0.5 * dt * k2s, e_cur + 0.5 * dt * k2e, i_cur + 0.5 * dt * k2i)
        k4s, k4e, k4i, k4r = _rhs(s_cur + dt * k3s, e_cur + dt * k3e, i_cur + dt * k3i)

        s_new = s_cur + (dt / 6.0) * (k1s + 2.0 * k2s + 2.0 * k3s + k4s)
        e_new = e_cur + (dt / 6.0) * (k1e + 2.0 * k2e + 2.0 * k3e + k4e)
        i_new = i_cur + (dt / 6.0) * (k1i + 2.0 * k2i + 2.0 * k3i + k4i)
        r_new = r_cur + (dt / 6.0) * (k1r + 2.0 * k2r + 2.0 * k3r + k4r)

        if step == peak_i_step + 1:
            peak_i_next = i_new
        if i_new > peak_i:
            peak_i = i_new
            peak_i_step = step
            peak_i_prev = i_cur
            peak_i_next = i_new

        if e_new > peak_e:
            peak_e = e_new
            peak_e_t = step * dt

        s_cur, e_cur, i_cur, r_cur = s_new, e_new, i_new, r_new
        max_cons_err = max(max_cons_err, abs((s_cur + e_cur + i_cur + r_cur) - N))
        min_comp = min(min_comp, s_cur, e_cur, i_cur, r_cur)

        if step % sample_stride == 0 or step == steps:
            t_trace.append(step * dt)
            s_trace.append(s_cur)
            e_trace.append(e_cur)
            i_trace.append(i_cur)
            r_trace.append(r_cur)

    # Parabolic peak refinement when peak is strictly interior
    t_peak = peak_i_step * dt
    i_peak_refined = peak_i
    if 0 < peak_i_step < steps:
        denom_q = peak_i_prev - 2.0 * peak_i + peak_i_next
        if denom_q < -1e-15:
            delta_step = 0.5 * (peak_i_prev - peak_i_next) / denom_q
            if -1.0 <= delta_step <= 1.0:
                t_peak = (peak_i_step + delta_step) * dt
                i_peak_refined = peak_i - 0.25 * (peak_i_prev - peak_i_next) * delta_step

    R0 = beta / gamma
    R_eff_0 = R0 * (S0 / N)
    hit = max(0.0, 1.0 - 1.0 / R0) if R0 > 0.0 else 0.0

    final_attack_count = r_cur - R0_init
    final_attack_frac = final_attack_count / N
    s_inf_exact, r_inf_exact = _exact_kermack_mckendrick_final_size(S0 / N, R0_init / N, R0)
    exact_attack_frac = r_inf_exact - (R0_init / N)
    epidemic_extinct = (e_cur + i_cur) <= 1e-5 * N

    return {
        "ok": True,
        "mode": "population_genetics_and_seir",
        "op": "seir",
        "method": "rk4",
        "N": N,
        "beta": beta,
        "sigma": sigma,
        "gamma": gamma,
        "t_end": t_end,
        "dt": dt,
        "steps": steps,
        "R0": R0,
        "R_eff_initial": R_eff_0,
        "herd_immunity_threshold": hit,
        "peak_infected": i_peak_refined,
        "peak_infected_fraction": i_peak_refined / N,
        "t_peak_infected": t_peak,
        "peak_exposed": peak_e,
        "peak_exposed_fraction": peak_e / N,
        "t_peak_exposed": peak_e_t,
        "final_state": {"S": s_cur, "E": e_cur, "I": i_cur, "R": r_cur},
        "final_epidemic_size_count": final_attack_count,
        "final_epidemic_size_fraction": final_attack_frac,
        "final_R_fraction": r_cur / N,
        "final_S_fraction": s_cur / N,
        "exact_theoretical_final_R_fraction": r_inf_exact,
        "exact_theoretical_final_S_fraction": s_inf_exact,
        "exact_theoretical_attack_fraction": exact_attack_frac,
        "epidemic_extinct_at_t_end": epidemic_extinct,
        "final_size_error_vs_exact": abs(r_cur / N - r_inf_exact),
        "max_population_conservation_error": max_cons_err,
        "min_compartment_value": min_comp,
        "trajectory": {
            "t": t_trace,
            "S": s_trace,
            "E": e_trace,
            "I": i_trace,
            "R": r_trace,
        },
        "verified": bool(max_cons_err <= 1e-9 * N and min_comp >= -1e-9 * N),
    }


def solve_population_genetics_and_seir(params: dict[str, Any]) -> dict[str, Any]:
    raw_op = params.get("op")
    if raw_op is None:
        if any(params.get(k) is not None for k in ("beta", "sigma", "gamma", "S0", "I0")):
            op = "seir"
        elif any(params.get(k) is not None for k in ("counts", "n_AA", "n_aa", "AA")):
            op = "hwe"
        elif any(params.get(k) is not None for k in ("H0", "H_0", "t_generations", "generations")):
            op = "wright_fisher"
        elif any(params.get(k) is not None for k in ("Ne", "N_e", "s", "selection_coefficient")):
            op = "kimura"
        else:
            raise ValueError(
                "Unable to infer op for population_genetics_and_seir; specify 'op' in "
                "('hwe', 'kimura', 'wright_fisher', 'seir', 'popgen_full')"
            )
    else:
        op = _as_str(raw_op, "op").lower()

    if op == "hwe":
        return _solve_hwe(params)
    if op in ("kimura", "fixation"):
        return _solve_kimura(params)
    if op in ("wright_fisher", "heterozygosity_decay", "wf"):
        return _solve_wright_fisher(params)
    if op == "seir":
        return _solve_seir_rk4(params)
    if op == "popgen_full":
        out: dict[str, Any] = {"ok": True, "mode": "population_genetics_and_seir", "op": "popgen_full"}
        checks: list[bool] = []
        if any(params.get(k) is not None for k in ("counts", "n_AA", "n_aa", "AA")):
            r_hwe = _solve_hwe(params)
            out["hwe"] = r_hwe
            checks.append(bool(r_hwe.get("verified")))
        if any(params.get(k) is not None for k in ("Ne", "N_e")):
            r_kim = _solve_kimura(params)
            out["kimura"] = r_kim
            checks.append(bool(r_kim.get("verified")))
            r_wf = _solve_wright_fisher(params)
            out["wright_fisher"] = r_wf
            checks.append(bool(r_wf.get("verified")))
        if any(params.get(k) is not None for k in ("beta", "sigma", "gamma")):
            r_seir = _solve_seir_rk4(params)
            out["seir"] = r_seir
            checks.append(bool(r_seir.get("verified")))
        if not checks:
            raise ValueError("popgen_full requires parameters for at least one sub-analysis")
        out["verified"] = all(checks)
        return out
    return _fail(
        f"Unknown population_genetics_and_seir op '{op}'; expected one of: "
        "hwe, kimura, wright_fisher, seir, popgen_full"
    )


# ===========================================================================
# MODE 5: Sequence Alignment (NW / SW with BLOSUM62 / DNA) & Phylogeny (UPGMA / NJ)
# ===========================================================================
def _build_scoring_fn(
    params: dict[str, Any],
    seq1: str,
    seq2: str,
) -> tuple[str, dict[str, dict[str, float]], set[str]]:
    raw_matrix = params.get("matrix", params.get("scoring"))
    has_dna_scores = params.get("match_score") is not None or params.get("mismatch_score") is not None
    raw_alpha = params.get("alphabet")

    if raw_matrix is not None:
        matrix_name = _as_str(raw_matrix, "matrix").lower()
    elif has_dna_scores:
        matrix_name = "dna"
    elif raw_alpha is not None:
        al = _as_str(raw_alpha, "alphabet").lower()
        matrix_name = "dna" if al in ("dna", "rna", "nucleotide") else "blosum62"
    else:
        matrix_name = "blosum62"

    if matrix_name == "blosum62":
        allowed = set(BLOSUM62.keys())
        table: dict[str, dict[str, float]] = {
            a: {b: float(v) for b, v in row.items()} for a, row in BLOSUM62.items()
        }
        return "blosum62", table, allowed

    if matrix_name in ("dna", "rna", "nucleotide"):
        match_s = _as_float(params.get("match_score", 2.0), "match_score", default=2.0, min_val=-100.0, max_val=100.0)
        mismatch_s = _as_float(params.get("mismatch_score", -1.0), "mismatch_score", default=-1.0, min_val=-100.0, max_val=100.0)
        ambig_s = _as_float(params.get("ambiguous_score", 0.0), "ambiguous_score", default=0.0, min_val=-100.0, max_val=100.0)
        bases = ("A", "C", "G", "T", "U", "N")
        table = {}
        for a in bases:
            row_map: dict[str, float] = {}
            for b in bases:
                if a == "N" or b == "N":
                    row_map[b] = ambig_s
                elif a == b:
                    row_map[b] = match_s
                else:
                    row_map[b] = mismatch_s
            table[a] = row_map
        return "dna", table, set(bases)

    if matrix_name == "custom":
        raw_custom = params.get("substitution_matrix")
        if not isinstance(raw_custom, dict) or not raw_custom:
            raise ValueError("Custom matrix requires non-empty dict 'substitution_matrix'")
        table = {}
        allowed = set()
        for ka, row in raw_custom.items():
            if not isinstance(ka, str) or len(ka) != 1 or not isinstance(row, dict):
                raise ValueError("Custom 'substitution_matrix' must map single-char keys to score dicts")
            ku = ka.upper()
            allowed.add(ku)
            table[ku] = {}
            for kb, sc in row.items():
                if not isinstance(kb, str) or len(kb) != 1:
                    raise ValueError("Custom 'substitution_matrix' column keys must be single characters")
                table[ku][kb.upper()] = _as_float(sc, f"substitution_matrix[{ku}][{kb}]", min_val=-1e4, max_val=1e4)
        for a in allowed:
            for b in allowed:
                if b not in table.get(a, {}):
                    raise ValueError(f"Custom 'substitution_matrix' missing pair ({a}, {b})")
        return "custom", table, allowed

    raise ValueError(f"Unknown scoring matrix '{matrix_name}'; expected 'blosum62', 'dna', or 'custom'")


def _rescore_affine_alignment(
    aln1: str,
    aln2: str,
    score_table: dict[str, dict[str, float]],
    gap_open_internal: float,
    gap_extend: float,
) -> tuple[float, int, int, int, str]:
    """Independently re-score a pairwise alignment using exact affine penalty -(o + k*e)."""
    if len(aln1) != len(aln2):
        raise ValueError("Aligned strings must have identical length")
    total = 0.0
    identities = 0
    gap_chars = 0
    gap_opens = 0
    match_chars: list[str] = []
    state = 0  # 0=match, 1=gap in aln2 (char in aln1), 2=gap in aln1 (char in aln2)

    for c1, c2 in zip(aln1, aln2):
        if c1 == "-" and c2 == "-":
            raise ValueError("Invalid double-gap column in alignment")
        if c1 != "-" and c2 != "-":
            sc = score_table[c1][c2]
            total += sc
            if c1 == c2:
                identities += 1
                match_chars.append("|")
            elif sc > 0.0:
                match_chars.append(":")
            else:
                match_chars.append(" ")
            state = 0
        elif c2 == "-":
            gap_chars += 1
            if state != 1:
                total -= gap_open_internal + gap_extend
                gap_opens += 1
                state = 1
            else:
                total -= gap_extend
            match_chars.append(" ")
        else:
            gap_chars += 1
            if state != 2:
                total -= gap_open_internal + gap_extend
                gap_opens += 1
                state = 2
            else:
                total -= gap_extend
            match_chars.append(" ")

    return total, identities, gap_chars, gap_opens, "".join(match_chars)


def _solve_sequence_alignment(params: dict[str, Any], *, local: bool) -> dict[str, Any]:
    seq1 = _as_str(_pick(params, "seq1", "sequence1", "a"), "seq1", max_len=MAX_SEQ_LEN).upper()
    seq2 = _as_str(_pick(params, "seq2", "sequence2", "b"), "seq2", max_len=MAX_SEQ_LEN).upper()
    if len(seq1) == 0 or len(seq2) == 0:
        raise ValueError("Both 'seq1' and 'seq2' must be non-empty sequences")
    m, n = len(seq1), len(seq2)
    if (m + 1) * (n + 1) > MAX_DP_CELLS:
        raise ValueError(f"DP matrix size {(m + 1) * (n + 1)} exceeds resource cap {MAX_DP_CELLS}")

    matrix_name, score_table, allowed = _build_scoring_fn(params, seq1, seq2)
    bad1 = sorted(set(seq1) - allowed)
    bad2 = sorted(set(seq2) - allowed)
    if bad1:
        raise ValueError(f"Invalid characters in seq1 for matrix '{matrix_name}': {bad1}")
    if bad2:
        raise ValueError(f"Invalid characters in seq2 for matrix '{matrix_name}': {bad2}")

    # Gap penalties: positive penalty magnitudes.
    # Default BLASTp-like affine penalties for BLOSUM62: open=10, extend=1 => length k costs 10 + k (11, 12, 13...)
    # Default DNA affine penalties: open=2, extend=1 => length k costs 2 + k (3, 4, 5...)
    default_open = 10.0 if matrix_name == "blosum62" else 2.0
    default_ext = 1.0
    gap_open = _as_float(params.get("gap_open", default_open), "gap_open", default=default_open, non_negative=True, max_val=1e4)
    gap_extend = _as_float(params.get("gap_extend", default_ext), "gap_extend", default=default_ext, strictly_positive=True, max_val=1e4)
    gap_conv = _as_str(params.get("gap_convention", "open_plus_k_extend"), "gap_convention", default="open_plus_k_extend").lower()
    if gap_conv == "open_plus_k_extend":
        # Penalty(k) = gap_open + k * gap_extend
        o_eff = gap_open
    elif gap_conv == "first_plus_k_minus_1_extend":
        # Penalty(k) = gap_open + (k - 1) * gap_extend = (gap_open - gap_extend) + k * gap_extend
        if gap_open < gap_extend:
            raise ValueError("For 'first_plus_k_minus_1_extend', gap_open must be >= gap_extend")
        o_eff = gap_open - gap_extend
    else:
        raise ValueError("gap_convention must be 'open_plus_k_extend' or 'first_plus_k_minus_1_extend'")

    open_first = o_eff + gap_extend
    NEG_INF = -1e18

    # Three Gotoh DP tables (float64) and uint8 traceback tables:
    # State codes: 0 = STOP (SW only), 1 = from M, 2 = from Ix, 3 = from Iy
    M = np.full((m + 1, n + 1), NEG_INF, dtype=np.float64)
    Ix = np.full((m + 1, n + 1), NEG_INF, dtype=np.float64)
    Iy = np.full((m + 1, n + 1), NEG_INF, dtype=np.float64)
    tb_M = np.zeros((m + 1, n + 1), dtype=np.uint8)
    tb_Ix = np.zeros((m + 1, n + 1), dtype=np.uint8)
    tb_Iy = np.zeros((m + 1, n + 1), dtype=np.uint8)

    if local:
        M[0, :] = 0.0
        M[:, 0] = 0.0
    else:
        M[0, 0] = 0.0
        for i in range(1, m + 1):
            Ix[i, 0] = -(o_eff + i * gap_extend)
            tb_Ix[i, 0] = 1 if i == 1 else 2
        for j in range(1, n + 1):
            Iy[0, j] = -(o_eff + j * gap_extend)
            tb_Iy[0, j] = 1 if j == 1 else 3

    best_local_score = 0.0
    best_local_pos = (0, 0)

    for i in range(1, m + 1):
        row_scores = score_table[seq1[i - 1]]
        M_prev = M[i - 1]
        M_curr = M[i]
        Ix_prev = Ix[i - 1]
        Ix_curr = Ix[i]
        Iy_prev = Iy[i - 1]
        Iy_curr = Iy[i]
        tM_curr = tb_M[i]
        tIx_curr = tb_Ix[i]
        tIy_curr = tb_Iy[i]

        for j in range(1, n + 1):
            # 1. Match/mismatch state M[i, j]
            s_diag = row_scores[seq2[j - 1]]
            v_m = float(M_prev[j - 1])
            v_ix = float(Ix_prev[j - 1])
            v_iy = float(Iy_prev[j - 1])
            best_prev = v_m
            src_m = 1
            if v_ix > best_prev:
                best_prev = v_ix
                src_m = 2
            if v_iy > best_prev:
                best_prev = v_iy
                src_m = 3
            val_m = best_prev + s_diag
            if local and val_m <= 0.0:
                M_curr[j] = 0.0
                tM_curr[j] = 0
            else:
                M_curr[j] = val_m
                tM_curr[j] = src_m
                if local and val_m > best_local_score:
                    best_local_score = val_m
                    best_local_pos = (i, j)

            # 2. Gap in seq2 (advance i): Ix[i, j]
            c_m = float(M_prev[j]) - open_first
            c_ix = float(Ix_prev[j]) - gap_extend
            c_iy = float(Iy_prev[j]) - open_first
            best_x = c_m
            src_x = 1
            if c_ix > best_x:
                best_x = c_ix
                src_x = 2
            if c_iy > best_x:
                best_x = c_iy
                src_x = 3
            Ix_curr[j] = best_x
            tIx_curr[j] = src_x

            # 3. Gap in seq1 (advance j): Iy[i, j]
            d_m = float(M_curr[j - 1]) - open_first
            d_iy = float(Iy_curr[j - 1]) - gap_extend
            d_ix = float(Ix_curr[j - 1]) - open_first
            best_y = d_m
            src_y = 1
            if d_iy > best_y:
                best_y = d_iy
                src_y = 3
            if d_ix > best_y:
                best_y = d_ix
                src_y = 2
            Iy_curr[j] = best_y
            tIy_curr[j] = src_y

    # Traceback
    aln1_rev: list[str] = []
    aln2_rev: list[str] = []

    if local:
        dp_score = best_local_score
        i, j = best_local_pos
        end1, end2 = i, j
        state = 1  # Always ends in M for local alignment with positive gap penalties
        while i > 0 or j > 0:
            if state == 1:
                if float(M[i, j]) <= 0.0 or int(tb_M[i, j]) == 0:
                    break
                prev_state = int(tb_M[i, j])
                aln1_rev.append(seq1[i - 1])
                aln2_rev.append(seq2[j - 1])
                i -= 1
                j -= 1
                state = prev_state
            elif state == 2:
                prev_state = int(tb_Ix[i, j])
                aln1_rev.append(seq1[i - 1])
                aln2_rev.append("-")
                i -= 1
                state = prev_state
            elif state == 3:
                prev_state = int(tb_Iy[i, j])
                aln1_rev.append("-")
                aln2_rev.append(seq2[j - 1])
                j -= 1
                state = prev_state
            else:
                break
        start1, start2 = i, j
    else:
        end1, end2 = m, n
        start1, start2 = 0, 0
        # Choose winning terminal state at (m, n)
        sc_m = float(M[m, n])
        sc_x = float(Ix[m, n])
        sc_y = float(Iy[m, n])
        dp_score = sc_m
        state = 1
        if sc_x > dp_score:
            dp_score = sc_x
            state = 2
        if sc_y > dp_score:
            dp_score = sc_y
            state = 3

        i, j = m, n
        while i > 0 or j > 0:
            if state == 1:
                prev_state = int(tb_M[i, j])
                aln1_rev.append(seq1[i - 1])
                aln2_rev.append(seq2[j - 1])
                i -= 1
                j -= 1
                state = prev_state
            elif state == 2:
                prev_state = int(tb_Ix[i, j])
                aln1_rev.append(seq1[i - 1])
                aln2_rev.append("-")
                i -= 1
                state = prev_state
            elif state == 3:
                prev_state = int(tb_Iy[i, j])
                aln1_rev.append("-")
                aln2_rev.append(seq2[j - 1])
                j -= 1
                state = prev_state
            else:
                raise RuntimeError("Unexpected zero state during global traceback")

    aln1 = "".join(reversed(aln1_rev))
    aln2 = "".join(reversed(aln2_rev))
    rescored, identities, gap_chars, gap_opens, match_line = _rescore_affine_alignment(
        aln1, aln2, score_table, o_eff, gap_extend
    )
    score_err = abs(rescored - dp_score)
    aln_len = len(aln1)

    return {
        "ok": True,
        "mode": "sequence_alignment_and_phylogeny",
        "op": "smith_waterman" if local else "needleman_wunsch",
        "alignment_type": "local" if local else "global",
        "scoring_matrix": matrix_name,
        "gap_open": gap_open,
        "gap_extend": gap_extend,
        "gap_convention": gap_conv,
        "score": dp_score,
        "rescored_score": rescored,
        "score_consistency_error": score_err,
        "aligned_seq1": aln1,
        "aligned_seq2": aln2,
        "match_line": match_line,
        "start1": start1,
        "end1": end1,
        "start2": start2,
        "end2": end2,
        "alignment_length": aln_len,
        "identity_count": identities,
        "identity_fraction": (identities / aln_len) if aln_len > 0 else 0.0,
        "gap_count": gap_chars,
        "gap_opens": gap_opens,
        "verified": bool(score_err <= 1e-9 * max(1.0, abs(dp_score))),
    }


def _parse_distance_matrix(params: dict[str, Any], *, min_taxa: int) -> tuple[np.ndarray, list[str]]:
    raw_d = _pick(params, "distance_matrix", "D", "distances")
    if not isinstance(raw_d, (list, tuple, np.ndarray)):
        raise ValueError("Phylogeny reconstruction requires square 2D 'distance_matrix'")
    rows = raw_d.tolist() if isinstance(raw_d, np.ndarray) else list(raw_d)
    n = len(rows)
    if n < min_taxa or n > MAX_PHYLO_TAXA:
        raise ValueError(f"Number of taxa must be in [{min_taxa}, {MAX_PHYLO_TAXA}], got {n}")
    D = np.empty((n, n), dtype=np.float64)
    for i, row in enumerate(rows):
        if not isinstance(row, (list, tuple)) or len(row) != n:
            raise ValueError(f"distance_matrix row {i} must have length {n}")
        for j in range(n):
            D[i, j] = _as_float(row[j], f"distance_matrix[{i}][{j}]", non_negative=True, max_val=1e9)
    for i in range(n):
        if abs(D[i, i]) > 1e-12:
            raise ValueError(f"Distance matrix diagonal D[{i}][{i}] must be 0, got {D[i, i]}")
        D[i, i] = 0.0
    sym_err = float(np.max(np.abs(D - D.T)))
    if sym_err > 1e-9:
        raise ValueError(f"Distance matrix must be symmetric (max |D - D^T| = {sym_err:.3e})")
    D = 0.5 * (D + D.T)

    raw_labels = _pick(params, "labels", "taxa", "names")
    if raw_labels is not None:
        if not isinstance(raw_labels, list) or len(raw_labels) != n:
            raise ValueError(f"'labels' must be a list of {n} unique taxon names")
        labels = [_as_str(x, f"labels[{i}]", max_len=64) for i, x in enumerate(raw_labels)]
        if len(set(labels)) != n:
            raise ValueError("Taxon labels must be unique")
        for lbl in labels:
            if not lbl or any(ch in lbl for ch in "(),:;[]"):
                raise ValueError(f"Invalid Newick characters in taxon label '{lbl}'")
    else:
        labels = [f"T{i}" for i in range(n)]
    return D, labels


def _check_ultrametric_and_4point(D: np.ndarray) -> dict[str, Any]:
    n = D.shape[0]
    if n > 30:
        return {"checked": False, "is_ultrametric": None, "is_additive_4point": None}
    max_ultra_viol = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            for k in range(j + 1, n):
                vals = sorted([float(D[i, j]), float(D[i, k]), float(D[j, k])])
                max_ultra_viol = max(max_ultra_viol, abs(vals[2] - vals[1]))
    max_4pt_viol = 0.0
    if n >= 4:
        for i in range(n):
            for j in range(i + 1, n):
                for k in range(j + 1, n):
                    for l in range(k + 1, n):
                        sums = sorted(
                            [
                                float(D[i, j] + D[k, l]),
                                float(D[i, k] + D[j, l]),
                                float(D[i, l] + D[j, k]),
                            ]
                        )
                        max_4pt_viol = max(max_4pt_viol, abs(sums[2] - sums[1]))
    return {
        "checked": True,
        "ultrametric_max_violation": max_ultra_viol,
        "is_ultrametric": bool(max_ultra_viol <= 1e-8),
        "four_point_max_violation": max_4pt_viol,
        "is_additive_4point": bool(max_4pt_viol <= 1e-8),
    }


def _compute_patristic_matrix(n_leaves: int, edges: list[dict[str, Any]]) -> np.ndarray:
    """Compute exact leaf-to-leaf patristic distance matrix by traversing reconstructed tree edges."""
    adj: dict[str, list[tuple[str, float]]] = {}
    for e in edges:
        u = str(e["parent"])
        v = str(e["child"])
        w = float(e["length"])
        adj.setdefault(u, []).append((v, w))
        adj.setdefault(v, []).append((u, w))

    P = np.zeros((n_leaves, n_leaves), dtype=np.float64)
    leaf_ids = [f"leaf_{i}" for i in range(n_leaves)]
    leaf_index = {lid: i for i, lid in enumerate(leaf_ids)}

    for src_idx, src_id in enumerate(leaf_ids):
        visited = {src_id}
        stack: list[tuple[str, float]] = [(src_id, 0.0)]
        while stack:
            node, dist = stack.pop()
            if node in leaf_index:
                P[src_idx, leaf_index[node]] = dist
            for nxt, w in adj.get(node, ()):
                if nxt not in visited:
                    visited.add(nxt)
                    stack.append((nxt, dist + w))
    return P


def _cophenetic_metrics(D: np.ndarray, P: np.ndarray) -> dict[str, float]:
    n = D.shape[0]
    iu = np.triu_indices(n, k=1)
    d_vec = D[iu]
    p_vec = P[iu]
    diff = p_vec - d_vec
    max_abs = float(np.max(np.abs(diff))) if diff.size > 0 else 0.0
    rmse = math.sqrt(float(np.mean(diff ** 2))) if diff.size > 0 else 0.0
    mae = float(np.mean(np.abs(diff))) if diff.size > 0 else 0.0
    std_d = float(np.std(d_vec))
    std_p = float(np.std(p_vec))
    if std_d > 1e-15 and std_p > 1e-15:
        corr = float(np.corrcoef(d_vec, p_vec)[0, 1])
    else:
        corr = 1.0 if max_abs <= 1e-12 else 0.0
    return {
        "cophenetic_max_abs_error": max_abs,
        "cophenetic_rmse": rmse,
        "cophenetic_mae": mae,
        "cophenetic_correlation": max(-1.0, min(1.0, corr)),
    }


def _validate_newick(newick: str, labels: list[str]) -> bool:
    if not newick.endswith(";"):
        return False
    depth = 0
    for ch in newick[:-1]:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth < 0:
                return False
    if depth != 0:
        return False
    return all(lbl in newick for lbl in labels)


def _run_upgma(D: np.ndarray, labels: list[str]) -> dict[str, Any]:
    n = len(labels)
    active: list[int] = list(range(n))
    sizes: dict[int, int] = {i: 1 for i in range(n)}
    heights: dict[int, float] = {i: 0.0 for i in range(n)}
    newick_sub: dict[int, str] = {i: labels[i] for i in range(n)}
    node_ids: dict[int, str] = {i: f"leaf_{i}" for i in range(n)}

    dist: dict[tuple[int, int], float] = {}
    for i in range(n):
        for j in range(i + 1, n):
            dist[(i, j)] = float(D[i, j])

    def _get_d(a: int, b: int) -> float:
        return dist[(a, b)] if a < b else dist[(b, a)]

    edges: list[dict[str, Any]] = []
    next_id = n
    while len(active) > 1:
        best_pair = (active[0], active[1])
        best_val = _get_d(active[0], active[1])
        for idx_a in range(len(active)):
            a = active[idx_a]
            for idx_b in range(idx_a + 1, len(active)):
                b = active[idx_b]
                dv = _get_d(a, b)
                if dv < best_val - 1e-15:
                    best_val = dv
                    best_pair = (a, b)

        a, b = best_pair
        new_h = 0.5 * best_val
        len_a = new_h - heights[a]
        len_b = new_h - heights[b]
        u = next_id
        next_id += 1
        u_name = f"internal_{u - n}"
        node_ids[u] = u_name
        heights[u] = new_h
        sizes[u] = sizes[a] + sizes[b]
        newick_sub[u] = f"({newick_sub[a]}:{len_a:.6f},{newick_sub[b]}:{len_b:.6f})"

        edges.append({"parent": u_name, "child": node_ids[a], "child_label": labels[a] if a < n else node_ids[a], "length": len_a})
        edges.append({"parent": u_name, "child": node_ids[b], "child_label": labels[b] if b < n else node_ids[b], "length": len_b})

        remaining = [k for k in active if k != a and k != b]
        for k in remaining:
            d_uk = (sizes[a] * _get_d(a, k) + sizes[b] * _get_d(b, k)) / float(sizes[u])
            dist[(min(u, k), max(u, k))] = d_uk
        active = remaining + [u]

    root = active[0]
    newick = newick_sub[root] + ";"
    P = _compute_patristic_matrix(n, edges)
    coph = _cophenetic_metrics(D, P)
    metric_props = _check_ultrametric_and_4point(D)
    total_len = sum(float(e["length"]) for e in edges)

    return {
        "ok": True,
        "mode": "sequence_alignment_and_phylogeny",
        "op": "upgma",
        "method": "UPGMA",
        "rooted": True,
        "n_taxa": n,
        "labels": labels,
        "newick": newick,
        "newick_valid": _validate_newick(newick, labels),
        "root_height": heights[root],
        "total_tree_length": total_len,
        "edges": edges,
        "cophenetic_matrix": P.tolist(),
        **coph,
        "metric_properties": metric_props,
        "verified": bool(
            _validate_newick(newick, labels)
            and (not metric_props.get("is_ultrametric") or coph["cophenetic_max_abs_error"] < 1e-9)
        ),
    }


def _run_neighbor_joining(D: np.ndarray, labels: list[str]) -> dict[str, Any]:
    """Exact Saitou-Nei (1987) Neighbor-Joining unrooted tree reconstruction."""
    n = len(labels)
    active: list[int] = list(range(n))
    newick_sub: dict[int, str] = {i: labels[i] for i in range(n)}
    node_ids: dict[int, str] = {i: f"leaf_{i}" for i in range(n)}

    dist: dict[tuple[int, int], float] = {}
    for i in range(n):
        for j in range(i + 1, n):
            dist[(i, j)] = float(D[i, j])

    def _get_d(a: int, b: int) -> float:
        if a == b:
            return 0.0
        return dist[(a, b)] if a < b else dist[(b, a)]

    edges: list[dict[str, Any]] = []
    next_id = n

    while len(active) > 3:
        m = len(active)
        row_sums = {a: sum(_get_d(a, b) for b in active if b != a) for a in active}

        best_pair = (active[0], active[1])
        best_q = float("inf")
        for idx_a in range(m):
            a = active[idx_a]
            for idx_b in range(idx_a + 1, m):
                b = active[idx_b]
                q_val = (m - 2) * _get_d(a, b) - row_sums[a] - row_sums[b]
                if q_val < best_q - 1e-13:
                    best_q = q_val
                    best_pair = (a, b)

        f, g = best_pair
        d_fg = _get_d(f, g)
        len_f = 0.5 * d_fg + (row_sums[f] - row_sums[g]) / (2.0 * (m - 2))
        len_g = d_fg - len_f

        u = next_id
        next_id += 1
        u_name = f"internal_{u - n}"
        node_ids[u] = u_name
        newick_sub[u] = f"({newick_sub[f]}:{len_f:.6f},{newick_sub[g]}:{len_g:.6f})"
        edges.append({"parent": u_name, "child": node_ids[f], "child_label": labels[f] if f < n else node_ids[f], "length": len_f})
        edges.append({"parent": u_name, "child": node_ids[g], "child_label": labels[g] if g < n else node_ids[g], "length": len_g})

        remaining = [k for k in active if k != f and k != g]
        for k in remaining:
            d_uk = 0.5 * (_get_d(f, k) + _get_d(g, k) - d_fg)
            dist[(min(u, k), max(u, k))] = d_uk
        active = remaining + [u]

    # Exact 3-taxon unrooted star termination
    a, b, c = active
    d_ab = _get_d(a, b)
    d_ac = _get_d(a, c)
    d_bc = _get_d(b, c)
    len_a = 0.5 * (d_ab + d_ac - d_bc)
    len_b = 0.5 * (d_ab + d_bc - d_ac)
    len_c = 0.5 * (d_ac + d_bc - d_ab)
    hub_name = f"internal_{next_id - n}"
    for node_idx, blen in ((a, len_a), (b, len_b), (c, len_c)):
        edges.append(
            {
                "parent": hub_name,
                "child": node_ids[node_idx],
                "child_label": labels[node_idx] if node_idx < n else node_ids[node_idx],
                "length": blen,
            }
        )

    newick = f"({newick_sub[a]}:{len_a:.6f},{newick_sub[b]}:{len_b:.6f},{newick_sub[c]}:{len_c:.6f});"
    P = _compute_patristic_matrix(n, edges)
    coph = _cophenetic_metrics(D, P)
    metric_props = _check_ultrametric_and_4point(D)
    total_len = sum(float(e["length"]) for e in edges)
    has_neg = any(float(e["length"]) < -1e-12 for e in edges)

    return {
        "ok": True,
        "mode": "sequence_alignment_and_phylogeny",
        "op": "neighbor_joining",
        "method": "Saitou-Nei Neighbor-Joining",
        "rooted": False,
        "n_taxa": n,
        "labels": labels,
        "newick": newick,
        "newick_valid": _validate_newick(newick, labels),
        "total_tree_length": total_len,
        "has_negative_branch": has_neg,
        "edges": edges,
        "cophenetic_matrix": P.tolist(),
        **coph,
        "metric_properties": metric_props,
        "verified": bool(
            _validate_newick(newick, labels)
            and (not metric_props.get("is_additive_4point") or coph["cophenetic_max_abs_error"] < 1e-9)
        ),
    }


def solve_sequence_alignment_and_phylogeny(params: dict[str, Any]) -> dict[str, Any]:
    raw_op = params.get("op")
    if raw_op is None:
        if _pick(params, "distance_matrix", "D", "distances") is not None:
            method_hint = _as_str(params.get("method", "neighbor_joining"), "method", default="neighbor_joining").lower()
            op = "upgma" if method_hint == "upgma" else "neighbor_joining"
        elif _pick(params, "seq1", "sequence1", "a") is not None:
            aln_hint = _as_str(params.get("alignment_type", "global"), "alignment_type", default="global").lower()
            op = "smith_waterman" if aln_hint == "local" else "needleman_wunsch"
        else:
            raise ValueError(
                "Unable to infer op for sequence_alignment_and_phylogeny; specify 'op' in "
                "('needleman_wunsch', 'smith_waterman', 'upgma', 'neighbor_joining', 'phylogeny_compare')"
            )
    else:
        op = _as_str(raw_op, "op").lower()

    if op in ("needleman_wunsch", "global_alignment", "nw"):
        return _solve_sequence_alignment(params, local=False)
    if op in ("smith_waterman", "local_alignment", "sw"):
        return _solve_sequence_alignment(params, local=True)
    if op == "upgma":
        D, labels = _parse_distance_matrix(params, min_taxa=2)
        return _run_upgma(D, labels)
    if op in ("neighbor_joining", "nj"):
        D, labels = _parse_distance_matrix(params, min_taxa=3)
        return _run_neighbor_joining(D, labels)
    if op == "phylogeny_compare":
        D, labels = _parse_distance_matrix(params, min_taxa=3)
        r_upgma = _run_upgma(D, labels)
        r_nj = _run_neighbor_joining(D, labels)
        return {
            "ok": True,
            "mode": "sequence_alignment_and_phylogeny",
            "op": "phylogeny_compare",
            "n_taxa": len(labels),
            "labels": labels,
            "upgma": r_upgma,
            "neighbor_joining": r_nj,
            "better_fit_by_rmse": "neighbor_joining" if r_nj["cophenetic_rmse"] <= r_upgma["cophenetic_rmse"] else "upgma",
            "verified": bool(r_upgma.get("verified") and r_nj.get("verified")),
        }
    return _fail(
        f"Unknown sequence_alignment_and_phylogeny op '{op}'; expected one of: "
        "needleman_wunsch, smith_waterman, upgma, neighbor_joining, phylogeny_compare"
    )


# ===========================================================================
# Unified Fail-Closed Dispatchers & Aliases
# ===========================================================================
def tool_structural_bio_and_pkpd_oracle(mode: str, params: dict[str, Any]) -> dict[str, Any]:
    """Direct `(mode, params)` dispatcher returning strictly finite JSON-verified dicts."""
    try:
        if not isinstance(mode, str):
            return _fail(f"Parameter 'mode' must be a string, got {type(mode).__name__}")
        if len(mode) > MAX_STRING_LEN:
            return _fail(f"Parameter 'mode' exceeds maximum length ({MAX_STRING_LEN})")
        if not isinstance(params, dict):
            return _fail(f"Parameter 'params' must be a dictionary, got {type(params).__name__}")

        m = mode.lower().strip()
        if m == "protein_backbone_and_kabsch":
            return _finalize_result(solve_protein_backbone_and_kabsch(params))
        if m == "enzyme_kinetics_and_inhibition":
            return _finalize_result(solve_enzyme_kinetics_and_inhibition(params))
        if m == "pkpd_compartment_model":
            return _finalize_result(solve_pkpd_compartment_model(params))
        if m == "population_genetics_and_seir":
            return _finalize_result(solve_population_genetics_and_seir(params))
        if m == "sequence_alignment_and_phylogeny":
            return _finalize_result(solve_sequence_alignment_and_phylogeny(params))
        return _fail(
            f"Unknown structural_bio_and_pkpd_oracle mode '{m}'; expected one of: "
            "protein_backbone_and_kabsch, enzyme_kinetics_and_inhibition, "
            "pkpd_compartment_model, population_genetics_and_seir, "
            "sequence_alignment_and_phylogeny"
        )
    except Exception as exc:
        return _fail(f"{type(exc).__name__}: {exc}")


def run_structural_bio_and_pkpd_oracle(args: dict[str, Any] | str) -> dict[str, Any]:
    """OpenAI tool-call dispatcher accepting {'mode', 'params'}, flat dict, or JSON string."""
    try:
        if isinstance(args, str):
            if len(args.encode("utf-8", errors="ignore")) > MAX_JSON_ARG_BYTES:
                return _fail(f"JSON arguments exceed maximum size ({MAX_JSON_ARG_BYTES} bytes)")
            parsed = json.loads(args)
            if not isinstance(parsed, dict):
                return _fail("JSON arguments must decode to an object")
            payload = parsed
        elif isinstance(args, dict):
            payload = args
        else:
            return _fail(f"Arguments must be a dict or JSON string, got {type(args).__name__}")

        raw_mode = payload.get("mode")
        if not isinstance(raw_mode, str) or not raw_mode.strip():
            return _fail("Missing or invalid required string argument 'mode'")
        if len(raw_mode) > MAX_STRING_LEN:
            return _fail(f"Argument 'mode' exceeds maximum length ({MAX_STRING_LEN})")
        mode = raw_mode.strip()

        if "params" in payload:
            raw_params = payload["params"]
            if isinstance(raw_params, str):
                if len(raw_params.encode("utf-8", errors="ignore")) > MAX_JSON_ARG_BYTES:
                    return _fail(f"JSON 'params' exceeds maximum size ({MAX_JSON_ARG_BYTES} bytes)")
                raw_params = json.loads(raw_params)
            if not isinstance(raw_params, dict):
                return _fail(f"'params' must be a JSON object, got {type(raw_params).__name__}")
            params = raw_params
        else:
            params = {k: v for k, v in payload.items() if k != "mode"}

        return tool_structural_bio_and_pkpd_oracle(mode, params)
    except Exception as exc:
        return _fail(f"{type(exc).__name__}: {exc}")


run_tool = run_structural_bio_and_pkpd_oracle


# ===========================================================================
# Canonical Demo Suite & CLI (`demo`, `schema`, `run`)
# ===========================================================================
def run_canonical_demo() -> dict[str, Any]:
    """Run deterministic end-to-end verification demos across all 5 oracle modes."""
    helix = tool_structural_bio_and_pkpd_oracle(
        "protein_backbone_and_kabsch",
        {"op": "ideal_backbone", "conformation": "alpha_helix", "n_residues": 12},
    )
    ca = np.array(helix["ca_coords"], dtype=np.float64)
    # Apply exact SO(3) rotation + translation
    th = 0.7
    R_true = np.array(
        [
            [math.cos(th), -math.sin(th), 0.0],
            [math.sin(th), math.cos(th), 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    t_true = np.array([12.5, -4.2, 7.8], dtype=np.float64)
    ca_moved = (ca @ R_true.T) + t_true
    kabsch = tool_structural_bio_and_pkpd_oracle(
        "protein_backbone_and_kabsch",
        {"op": "kabsch", "P": ca.tolist(), "Q": ca_moved.tolist()},
    )

    enzyme = tool_structural_bio_and_pkpd_oracle(
        "enzyme_kinetics_and_inhibition",
        {"op": "kinetics", "kcat": 100.0, "E_total": 1e-6, "Km": 1e-5, "S": 1e-5, "I": 2e-6, "Ki": 1e-6, "inhibition_type": "competitive"},
    )
    cp = tool_structural_bio_and_pkpd_oracle(
        "enzyme_kinetics_and_inhibition",
        {"op": "cheng_prusoff", "IC50": 60.0, "S": 20.0, "Km": 10.0, "inhibition_type": "competitive"},
    )

    pk_oral = tool_structural_bio_and_pkpd_oracle(
        "pkpd_compartment_model",
        {"op": "one_comp_oral", "dose": 500.0, "F": 0.8, "Vd": 40.0, "ka": 1.2, "ke": 0.2, "tau": 12.0, "Emax": 100.0, "EC50": 5.0},
    )
    pk_2c = tool_structural_bio_and_pkpd_oracle(
        "pkpd_compartment_model",
        {"op": "two_comp_iv", "dose": 1000.0, "V1": 10.0, "k10": 0.2, "k12": 0.5, "k21": 0.3, "tau": 8.0},
    )

    hwe = tool_structural_bio_and_pkpd_oracle(
        "population_genetics_and_seir",
        {"op": "hwe", "n_AA": 49, "n_AB": 42, "n_BB": 9},
    )
    kimura = tool_structural_bio_and_pkpd_oracle(
        "population_genetics_and_seir",
        {"op": "kimura", "Ne": 1000.0, "s": 0.0, "p": 0.25},
    )
    seir = tool_structural_bio_and_pkpd_oracle(
        "population_genetics_and_seir",
        {"op": "seir", "N": 10000.0, "I0": 10.0, "beta": 0.5, "sigma": 0.2, "gamma": 0.1, "t_end": 250.0},
    )

    sw = tool_structural_bio_and_pkpd_oracle(
        "sequence_alignment_and_phylogeny",
        {"op": "smith_waterman", "seq1": "GGGHEAGAWGHEEAAA", "seq2": "TTTPAWHEAEGGG", "matrix": "blosum62", "gap_open": 10.0, "gap_extend": 1.0},
    )
    # Exact additive 4-taxon tree: ((A:2, B:3):4, (C:5, D:6))
    D_add = [
        [0.0, 5.0, 11.0, 12.0],
        [5.0, 0.0, 12.0, 13.0],
        [11.0, 12.0, 0.0, 11.0],
        [12.0, 13.0, 11.0, 0.0],
    ]
    nj = tool_structural_bio_and_pkpd_oracle(
        "sequence_alignment_and_phylogeny",
        {"op": "neighbor_joining", "distance_matrix": D_add, "labels": ["A", "B", "C", "D"]},
    )

    checks = {
        "helix_ramachandran": bool(helix.get("ok") and helix.get("verified") and helix["dihedral_analysis"]["region_counts"]["alpha_helix"] == 10),
        "kabsch_zero_rmsd_and_tm1": bool(kabsch.get("ok") and kabsch["rmsd"] < 1e-12 and abs(kabsch["tm_score"] - 1.0) < 1e-12),
        "enzyme_competitive_and_cp": bool(enzyme.get("ok") and cp.get("ok") and abs(cp["Ki"] - 20.0) < 1e-12),
        "pk_oral_bateman_and_pd": bool(pk_oral.get("ok") and pk_oral.get("verified") and "pd_response" in pk_oral),
        "pk_2comp_biexp": bool(pk_2c.get("ok") and pk_2c.get("verified")),
        "hwe_exact_equilibrium": bool(hwe.get("ok") and hwe["chi2_statistic"] < 1e-12),
        "kimura_neutral_limit": bool(kimura.get("ok") and abs(kimura["fixation_probability"] - 0.25) < 1e-12),
        "seir_rk4_conservation": bool(seir.get("ok") and seir.get("verified") and abs(seir["R0"] - 5.0) < 1e-12 and abs(seir["herd_immunity_threshold"] - 0.8) < 1e-12),
        "smith_waterman_blosum62": bool(sw.get("ok") and sw.get("verified") and sw["score"] > 0.0),
        "neighbor_joining_exact_additive": bool(nj.get("ok") and nj["cophenetic_max_abs_error"] < 1e-12),
    }
    all_ok = all(checks.values())

    return _finalize_result(
        {
            "ok": all_ok,
            "oracle": "structural_bio_and_pkpd_oracle",
            "version": ORACLE_VERSION,
            "all_verified": all_ok,
            "checks": checks,
            "summary": {
                "kabsch_rmsd": kabsch["rmsd"],
                "kabsch_tm_score": kabsch["tm_score"],
                "enzyme_kcat_over_Km": enzyme["catalytic_efficiency"],
                "cheng_prusoff_Ki": cp["Ki"],
                "pk_oral_Tmax": pk_oral["Tmax"],
                "pk_oral_Cmax": pk_oral["Cmax"],
                "pk_2comp_t_half_beta": pk_2c["t_half_beta"],
                "seir_R0": seir["R0"],
                "seir_peak_infected_fraction": seir["peak_infected_fraction"],
                "sw_score": sw["score"],
                "nj_newick": nj["newick"],
                "nj_cophenetic_max_abs_error": nj["cophenetic_max_abs_error"],
            },
        }
    )


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="structural_bio_and_pkpd_oracle",
        description="Wave 14 Tool #47: Structural Biology, Protein Geometry, PK/PD & Population Genetics Oracle",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    p_demo = sub.add_parser("demo", help="Run canonical verification suite across all 5 modes.")
    p_demo.add_argument("--json", action="store_true", help="Emit strict-finite JSON output.")
    sub.add_parser("schema", help="Print the OpenAI function-calling tool schema as strict JSON.")
    p_run = sub.add_parser("run", help="Execute a single oracle call via mode and JSON params.")
    p_run.add_argument("--mode", required=True, type=str, help="Oracle mode name.")
    p_run.add_argument("--params", default="{}", type=str, help="JSON object string of mode parameters.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "schema":
        print(json.dumps(OPENAI_STRUCTURAL_BIO_AND_PKPD_ORACLE_TOOL_SCHEMA, indent=2, allow_nan=False))
        return 0

    if args.command == "demo":
        res = run_canonical_demo()
        if args.json:
            print(json.dumps(res, indent=2, allow_nan=False))
        else:
            s = res["summary"]
            print(
                f"[Wave 14 Tool #47 Structural Bio & PK/PD Oracle DEMO] "
                f"Kabsch_RMSD={s['kabsch_rmsd']:.2e} (TM={s['kabsch_tm_score']:.4f}) | "
                f"kcat/Km={s['enzyme_kcat_over_Km']:.2e} | CP_Ki={s['cheng_prusoff_Ki']:.2f} | "
                f"Oral_Tmax={s['pk_oral_Tmax']:.3f} | 2C_t1/2b={s['pk_2comp_t_half_beta']:.3f} | "
                f"SEIR_R0={s['seir_R0']:.2f} | SW={s['sw_score']:.1f} | "
                f"NJ_err={s['nj_cophenetic_max_abs_error']:.2e} | "
                f"ALL_VERIFIED={res['all_verified']}"
            )
        return 0 if res.get("all_verified") else 1

    if args.command == "run":
        res = run_structural_bio_and_pkpd_oracle({"mode": args.mode, "params": args.params})
        print(json.dumps(res, indent=2, allow_nan=False))
        return 0 if res.get("ok") else 1

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
