#!/usr/bin/env python3
"""Wave 21C Tool #67: Deterministic Persistent Homology, Computational Algebraic
Topology & Spectral Graph Theory Oracle.

100% deterministic, zero-fabrication computational algebraic topology & spectral
graph verification engine built purely on Python stdlib + NumPy (ZERO SciPy,
ZERO SymPy, ZERO NetworkX, ZERO eval/exec/compile/__import__, ZERO subprocess /
shell=True, ZERO network, strict resource/iteration caps, guaranteed strict
finite JSON via `json.dumps(..., allow_nan=False)` on EVERY return path).

Actions:
  1. `vietoris_rips_persistence`:
     Builds the filtered Vietoris-Rips simplicial complex from a point cloud
     (2D/3D/nD) or distance matrix up to `max_dim` (0, 1, or 2; building
     coboundary simplices up to `max_dim + 1` for exact deaths), executes exact
     GF(2) boundary-matrix column reduction with the Chen-Kerber clearing
     optimization, outputs exact persistence diagrams `(dim, birth, death)`,
     Betti curves, total persistence, and verifies exact Euler-Poincare
     identity `sum(-1)^k f_k == sum(-1)^k beta_k` at the filtration threshold.

  2. `simplicial_homology_betti`:
     Given an explicit simplicial complex (vertices, edges, triangles,
     tetrahedra / arbitrary simplices up to dim 3), builds exact integer
     boundary operators d_k, verifies `d_{k-1} o d_k == 0`, computes exact
     ranks over GF(2) AND over Q (exact `fractions.Fraction` RREF Gaussian
     elimination) plus exact integer Smith Normal Form (detecting torsion such
     as Z/2Z in RP^2 and Klein bottle, or odd torsion!), returning exact Betti
     numbers `(beta_0, beta_1, beta_2)`, Euler characteristic, connected
     components, and verified homology cycle basis generators.

  3. `persistence_distance`:
     Computes exact bottleneck distance via binary search over sorted pairwise
     L_inf + diagonal distances paired with Hopcroft-Karp bipartite matching
     (plus Mendelsohn-Dulmage witness matching verification!) and exact
     1-Wasserstein distance via O(N^3) Hungarian / Kuhn-Munkres assignment with
     explicit primal-dual strong-duality verification, plus optional triangle
     inequality and point-cloud Hausdorff / Gromov-Hausdorff persistence
     stability theorem verification.

  4. `spectral_graph_cheeger_kirchhoff`:
     Given an undirected weighted or unweighted graph, computes exact
     combinatorial and symmetric normalized Laplacian eigenvalues, generalized
     Fiedler vector `f = D^(-1/2) v_2`, optimal sweep cut achieving Cheeger
     conductance `h(G)` (plus exact exhaustive `h_exact(G)` for n <= 16),
     verifies Cheeger's inequality `lambda_2 / 2 <= h(G) <= sqrt(2 * lambda_2)`,
     computes exact Kirchhoff matrix-tree spanning-tree count via exact Bareiss
     integer / Fraction determinant, and computes the Moore-Penrose
     pseudoinverse `L^+` and effective-resistance matrix verifying Foster's
     first theorem `sum w_e R_eff(e) = n - c` and Kirchhoff index identity.

  5. `discrete_morse_and_mayer_vietoris`:
     Computes exact Mayer-Vietoris Euler characteristic identity
     `chi(A U B) == chi(A) + chi(B) - chi(A cap B)` and Mayer-Vietoris long
     exact sequence bounds for two subcomplexes (or a canonical closed cover),
     AND executes greedy discrete Morse coreduction/collapse acyclic gradient
     matching, verifying exact DAG acyclicity on the modified Hasse diagram,
     reporting critical simplices `(c_0, c_1, c_2, ...)`, and proving weak &
     strong Morse inequalities over both Q and GF(2).

  6. `topological_data_summary`:
     End-to-end topological fingerprint (point-cloud -> Vietoris-Rips
     filtration -> top persistent features, H0/H1/H2 Betti numbers, persistence
     entropy, persistence landscape peaks, and prominent Betti-1 loop &
     Betti-2 void detection on noisy circles, figure-8s, tori, and spheres).
"""
from __future__ import annotations

import argparse
import collections
import copy
import fractions
import json
import math
import sys
from typing import Any, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Constants & Strict Fail-Closed Resource Caps
# ---------------------------------------------------------------------------
ORACLE_VERSION = "1.0.0"

MAX_POINTS = 120
MAX_AMBIENT_DIM = 64
MAX_VR_DIM = 2
MAX_SIMPLICES = 40_000
MAX_CURVE_STEPS = 200

MAX_COMPLEX_VERTICES = 256
MAX_COMPLEX_SIMPLICES = 2_000
MAX_SNF_DIM = 120
MAX_SNF_ITERS = 60_000
MAX_SNF_ENTRY_BITS = 128

MAX_DIAGRAM_POINTS = 150
MAX_GRAPH_VERTICES = 120
MAX_EXACT_CHEEGER_N = 16

MAX_STRING_LEN = 256
MAX_JSON_ARG_BYTES = 262_144
MAX_ERROR_CHARS = 480
MAX_SERIALIZE_ARRAY = 32_768
MAX_SAFE_INT_BITS = 1024
MAX_STRING_INT_BITS = 12_000

VALID_ACTIONS: tuple[str, ...] = (
    "vietoris_rips_persistence",
    "simplicial_homology_betti",
    "persistence_distance",
    "spectral_graph_cheeger_kirchhoff",
    "discrete_morse_and_mayer_vietoris",
    "topological_data_summary",
)


# ---------------------------------------------------------------------------
# OpenAI Function-Calling Tool Schema
# ---------------------------------------------------------------------------
TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "persistent_homology_topology_oracle",
        "description": (
            "100% deterministic, zero-fabrication Wave 21C Tool #67: Persistent "
            "Homology, Computational Algebraic Topology & Spectral Graph Theory "
            "Oracle (pure Python stdlib + NumPy; zero SciPy/SymPy/eval/exec/"
            "shell=True; strict finite JSON on every return path). Actions: "
            "`vietoris_rips_persistence` (filtered Vietoris-Rips complex up to "
            "dim 2, exact GF(2) clearing boundary reduction, persistence diagram, "
            "Betti curves, total persistence & Euler characteristic identity); "
            "`simplicial_homology_betti` (explicit simplicial complex boundary "
            "matrices over GF(2), exact Fraction Q RREF, and integer Smith Normal "
            "Form torsion detection e.g. RP^2 / Klein bottle, exact Betti numbers "
            "(beta_0, beta_1, beta_2), Euler characteristic, components & cycle "
            "basis generators); "
            "`persistence_distance` (exact bottleneck distance via sorted L_inf "
            "binary search + Hopcroft-Karp matching with diagonal projections and "
            "exact 1-Wasserstein distance via Kuhn-Munkres Hungarian assignment "
            "with dual optimality proof, triangle inequality & Hausdorff / "
            "Gromov-Hausdorff stability verification); "
            "`spectral_graph_cheeger_kirchhoff` (normalized & combinatorial "
            "Laplacian spectra, Fiedler vector & optimal Cheeger sweep cut, "
            "Cheeger inequality lambda_2/2 <= h(G) <= sqrt(2*lambda_2), exact "
            "Kirchhoff matrix-tree spanning-tree count via Bareiss/Fraction "
            "determinant, and Moore-Penrose pseudoinverse effective-resistance "
            "matrix with Foster's theorem check); "
            "`discrete_morse_and_mayer_vietoris` (exact Mayer-Vietoris Euler "
            "characteristic chi(A U B) = chi(A) + chi(B) - chi(A cap B) & exact "
            "sequence bounds plus greedy discrete Morse acyclic gradient matching "
            "verifying Hasse DAG acyclicity and weak & strong Morse inequalities); "
            "`topological_data_summary` (end-to-end point-cloud topological "
            "fingerprint: Rips persistence, top features, H0/H1/H2 Betti numbers, "
            "persistence entropy, landscape peaks & Betti-1 loop detection)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": list(VALID_ACTIONS),
                    "description": "Computational algebraic topology / spectral graph action to execute.",
                },
                "params": {
                    "type": "object",
                    "description": (
                        "Optional nested dictionary of action-specific parameters "
                        "(parameters may also be provided flat at the top level): "
                        "`vietoris_rips_persistence` -> {points, distance_matrix, max_dim, max_radius, filtration_scale, num_curve_steps}; "
                        "`simplicial_homology_betti` -> {vertices, num_vertices, edges, triangles, tetrahedra, simplices, auto_close_faces, compute_snf}; "
                        "`persistence_distance` -> {diagram_1, diagram_2, diagram_3, points_1, points_2, dim, max_dim, max_radius, filtration_scale, internal_norm}; "
                        "`spectral_graph_cheeger_kirchhoff` -> {num_vertices, edges, adjacency_matrix, compute_exact_cheeger}; "
                        "`discrete_morse_and_mayer_vietoris` -> {complex, subcomplex_a, subcomplex_b, vertices, edges, triangles, tetrahedra, simplices, auto_close_faces}; "
                        "`topological_data_summary` -> {points, preset, n_points, noise_std, seed, max_dim, max_radius, filtration_scale, top_k, min_rel_persistence, persistence_ratio_threshold}."
                    ),
                },
            },
            "required": ["action"],
        },
    },
}

OPENAI_PERSISTENT_HOMOLOGY_TOPOLOGY_ORACLE_TOOL_SCHEMA = TOOL_SCHEMA
PERSISTENT_HOMOLOGY_TOPOLOGY_ORACLE_TOOL_SCHEMA = TOOL_SCHEMA
OPENAI_TOOL_SCHEMA = TOOL_SCHEMA


def get_openai_tool_schema() -> dict[str, Any]:
    """Return a deep copy of the OpenAI function-calling schema for Tool #67."""
    return copy.deepcopy(TOOL_SCHEMA)


# ---------------------------------------------------------------------------
# Strict Finite JSON Sanitization & Fail-Closed Validators
# ---------------------------------------------------------------------------
def _truncate_err(msg: str) -> str:
    s = str(msg).replace("\r", " ").replace("\n", " ").strip()
    if len(s) > MAX_ERROR_CHARS:
        return s[: MAX_ERROR_CHARS - 3] + "..."
    return s


def _to_json_safe(obj: Any, _depth: int = 0) -> Any:
    if _depth > 32:
        raise ValueError("Output nesting depth exceeded maximum (32)")
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, str):
        return obj
    if isinstance(obj, (int, np.integer)):
        iv = int(obj)
        bl = iv.bit_length()
        if bl > MAX_STRING_INT_BITS:
            raise ValueError(f"Integer bit-length ({bl}) exceeds safe serialization limit")
        if bl > MAX_SAFE_INT_BITS:
            return str(iv)
        return iv
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        if not math.isfinite(val):
            raise ValueError(f"Non-finite floating-point value detected: {val!r}")
        if val == 0.0:
            return 0.0
        return val
    if isinstance(obj, fractions.Fraction):
        num_bl = obj.numerator.bit_length()
        den_bl = obj.denominator.bit_length()
        if max(num_bl, den_bl) > MAX_STRING_INT_BITS:
            raise ValueError("Fraction component exceeds safe serialization limit")
        if obj.denominator == 1:
            return _to_json_safe(obj.numerator, _depth + 1)
        return f"{obj.numerator}/{obj.denominator}"
    if isinstance(obj, np.ndarray):
        if obj.size > MAX_SERIALIZE_ARRAY:
            raise ValueError(f"Refusing to serialize oversized array of size {obj.size}")
        return _to_json_safe(obj.tolist(), _depth + 1)
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v, _depth + 1) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(item, _depth + 1) for item in obj]
    raise TypeError(f"Unsupported non-JSON type in oracle output: {type(obj).__name__}")


def _finalize_result(res: dict[str, Any]) -> dict[str, Any]:
    """Guarantee strict finite JSON (`json.dumps(..., allow_nan=False)`) on EVERY return path."""
    try:
        safe = _to_json_safe(res)
        if not isinstance(safe, dict):
            safe = {"ok": False, "error": "Internal error: non-dict solver result"}
        json.dumps(safe, allow_nan=False)
        return safe
    except Exception as exc:
        fallback = {
            "ok": False,
            "error": _truncate_err(
                f"Fail-closed serialization guard triggered: {type(exc).__name__}: {exc}"
            ),
        }
        json.dumps(fallback, allow_nan=False)
        return fallback


def _fail(msg: str, **extra: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {"ok": False, "error": _truncate_err(msg)}
    for k, v in extra.items():
        if isinstance(v, (str, bool)):
            payload[k] = v
        elif isinstance(v, int) and v.bit_length() <= MAX_SAFE_INT_BITS:
            payload[k] = v
        elif isinstance(v, float) and math.isfinite(v):
            payload[k] = v
    return _finalize_result(payload)


def _as_str(
    val: Any,
    name: str,
    *,
    default: str | None = None,
    max_len: int = MAX_STRING_LEN,
) -> str:
    if val is None:
        if default is not None:
            return default
        raise ValueError(f"Missing required string parameter '{name}'")
    if not isinstance(val, str):
        raise ValueError(f"Parameter '{name}' must be a string, got {type(val).__name__}")
    if len(val) > max_len:
        raise ValueError(f"Parameter '{name}' exceeds maximum string length ({max_len})")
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
        if iv.bit_length() > MAX_SAFE_INT_BITS:
            raise ValueError(f"Parameter '{name}' exceeds safe integer bit-length ({MAX_SAFE_INT_BITS})")
    elif isinstance(val, (float, np.floating)):
        fv = float(val)
        if not math.isfinite(fv) or not fv.is_integer():
            raise ValueError(f"Parameter '{name}' must be an exact finite integer")
        if abs(fv) > 1e18:
            raise ValueError(f"Parameter '{name}' magnitude exceeds safe integer range")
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
    strict_min: bool = False,
    strict_max: bool = False,
) -> float:
    if val is None:
        if default is not None:
            return default
        raise ValueError(f"Missing required numeric parameter '{name}'")
    if isinstance(val, bool):
        raise ValueError(f"Parameter '{name}' must be a real number, not bool")
    if isinstance(val, (int, np.integer)):
        iv = int(val)
        if iv.bit_length() > 1000:
            raise ValueError(f"Parameter '{name}' overflows finite float64 range")
        fv = float(iv)
    elif isinstance(val, (float, np.floating)):
        fv = float(val)
    else:
        raise ValueError(f"Parameter '{name}' must be a real number, got {type(val).__name__}")
    if not math.isfinite(fv):
        raise ValueError(f"Parameter '{name}' must be finite, got {val!r}")
    if min_val is not None:
        if strict_min and fv <= min_val:
            raise ValueError(f"Parameter '{name}' must be > {min_val}, got {fv}")
        if not strict_min and fv < min_val:
            raise ValueError(f"Parameter '{name}' must be >= {min_val}, got {fv}")
    if max_val is not None:
        if strict_max and fv >= max_val:
            raise ValueError(f"Parameter '{name}' must be < {max_val}, got {fv}")
        if not strict_max and fv > max_val:
            raise ValueError(f"Parameter '{name}' must be <= {max_val}, got {fv}")
    return fv


def _parse_point_cloud(raw_points: Any, name: str = "points") -> np.ndarray:
    """Validate and convert a finite point cloud list into shape (N, d) float64 array."""
    if not isinstance(raw_points, (list, tuple)):
        raise ValueError(f"Parameter '{name}' must be a non-empty list of coordinate vectors")
    n = len(raw_points)
    if n == 0:
        raise ValueError(f"Parameter '{name}' must not be empty")
    if n > MAX_POINTS:
        raise ValueError(f"Parameter '{name}' has {n} points, exceeding cap {MAX_POINTS}")

    rows: list[list[float]] = []
    dim: int | None = None
    for idx, pt in enumerate(raw_points):
        if isinstance(pt, (int, float, np.integer, np.floating)) and not isinstance(pt, bool):
            # Allow 1D scalar list as N x 1 point cloud
            pt_list = [pt]
        elif isinstance(pt, (list, tuple)):
            pt_list = list(pt)
        else:
            raise ValueError(f"Point {idx} in '{name}' must be a coordinate list, got {type(pt).__name__}")
        if len(pt_list) == 0:
            raise ValueError(f"Point {idx} in '{name}' has zero coordinates")
        if len(pt_list) > MAX_AMBIENT_DIM:
            raise ValueError(
                f"Point {idx} in '{name}' has dimension {len(pt_list)} > cap {MAX_AMBIENT_DIM}"
            )
        if dim is None:
            dim = len(pt_list)
        elif len(pt_list) != dim:
            raise ValueError(
                f"Inconsistent point dimensions in '{name}': expected {dim}, got {len(pt_list)} at index {idx}"
            )
        row = [_as_float(c, f"{name}[{idx}][{j}]", min_val=-1e12, max_val=1e12) for j, c in enumerate(pt_list)]
        rows.append(row)

    arr = np.asarray(rows, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Non-finite coordinate detected in '{name}'")
    return arr


def _parse_distance_matrix(raw_dm: Any, name: str = "distance_matrix") -> np.ndarray:
    """Validate and convert a symmetric non-negative distance matrix."""
    if not isinstance(raw_dm, (list, tuple)) or len(raw_dm) == 0:
        raise ValueError(f"Parameter '{name}' must be a non-empty square matrix")
    n = len(raw_dm)
    if n > MAX_POINTS:
        raise ValueError(f"Parameter '{name}' size {n} exceeds cap {MAX_POINTS}")
    mat = np.zeros((n, n), dtype=np.float64)
    for i, row in enumerate(raw_dm):
        if not isinstance(row, (list, tuple)) or len(row) != n:
            raise ValueError(f"Row {i} of '{name}' must have length {n}")
        for j, val in enumerate(row):
            fv = _as_float(val, f"{name}[{i}][{j}]", min_val=0.0, max_val=1e12)
            mat[i, j] = fv
    if np.max(np.abs(np.diag(mat))) > 1e-12:
        raise ValueError(f"Diagonal of '{name}' must be zero")
    if np.max(np.abs(mat - mat.T)) > 1e-9:
        raise ValueError(f"Matrix '{name}' must be symmetric")
    mat = 0.5 * (mat + mat.T)
    np.fill_diagonal(mat, 0.0)
    return mat


def _pairwise_euclidean(points: np.ndarray) -> np.ndarray:
    """Compute exact symmetric Euclidean pairwise distance matrix."""
    diff = points[:, None, :] - points[None, :, :]
    sq = np.einsum("ijk,ijk->ij", diff, diff)
    sq = np.maximum(sq, 0.0)
    dm = np.sqrt(sq)
    dm = 0.5 * (dm + dm.T)
    np.fill_diagonal(dm, 0.0)
    return dm


def _exact_fraction(val: Any, name: str) -> fractions.Fraction:
    """Convert int/float/str numeric weight to an exact Fraction safely."""
    if isinstance(val, bool):
        raise ValueError(f"Weight '{name}' must be numeric, not bool")
    if isinstance(val, (int, np.integer)):
        iv = int(val)
        if iv.bit_length() > MAX_SAFE_INT_BITS:
            raise ValueError(f"Weight '{name}' integer exceeds safe bit-length")
        return fractions.Fraction(iv)
    if isinstance(val, str):
        s = val.strip()
        if not s or len(s) > 64:
            raise ValueError(f"Weight string '{name}' invalid or too long")
        try:
            frac = fractions.Fraction(s)
        except Exception as exc:
            raise ValueError(f"Invalid rational string for '{name}': {exc}") from exc
        if max(frac.numerator.bit_length(), frac.denominator.bit_length()) > 256:
            raise ValueError(f"Weight '{name}' rational exceeds precision cap")
        return frac
    if isinstance(val, (float, np.floating)):
        fv = float(val)
        if not math.isfinite(fv):
            raise ValueError(f"Weight '{name}' must be finite, got {val!r}")
        if abs(fv) > 1e12:
            raise ValueError(f"Weight '{name}' magnitude exceeds 1e12")
        return fractions.Fraction(fv).limit_denominator(10**9)
    raise ValueError(f"Weight '{name}' must be int, float, or rational string, got {type(val).__name__}")


# ===========================================================================
# Core Exact Linear Algebra Engines (GF(2), Exact Q Fraction, Bareiss, SNF)
# ===========================================================================
def _gf2_rank_and_nullspace(num_rows: int, col_masks: list[int]) -> tuple[int, list[int]]:
    """Exact GF(2) rank and nullspace basis of an m x n binary matrix given by column bitmasks.

    Returns (rank, nullspace_col_masks) where each nullspace vector is a bitmask over
    column indices 0..n-1 satisfying M * v == 0 (mod 2).
    """
    n_cols = len(col_masks)
    if n_cols == 0:
        return 0, []
    # Represent each row as a bitmask over columns 0..n_cols-1, perform RREF over GF(2)
    row_masks = [0] * num_rows
    for j, cm in enumerate(col_masks):
        m = cm
        bit_j = 1 << j
        while m:
            lsb = m & -m
            r = lsb.bit_length() - 1
            row_masks[r] |= bit_j
            m ^= lsb

    pivot_cols: list[int] = []
    pivot_row_for_col: dict[int, int] = {}
    r_idx = 0
    for c in range(n_cols):
        bit_c = 1 << c
        found = -1
        for i in range(r_idx, num_rows):
            if row_masks[i] & bit_c:
                found = i
                break
        if found == -1:
            continue
        if found != r_idx:
            row_masks[r_idx], row_masks[found] = row_masks[found], row_masks[r_idx]
        piv_mask = row_masks[r_idx]
        # Eliminate column c in ALL other rows for RREF
        for i in range(num_rows):
            if i != r_idx and (row_masks[i] & bit_c):
                row_masks[i] ^= piv_mask
        pivot_cols.append(c)
        pivot_row_for_col[c] = r_idx
        r_idx += 1
        if r_idx == num_rows:
            break

    rank = len(pivot_cols)
    pivot_set = set(pivot_cols)
    nullspace: list[int] = []
    for free_c in range(n_cols):
        if free_c in pivot_set:
            continue
        vec = 1 << free_c
        bit_free = 1 << free_c
        for pcol in pivot_cols:
            prow = pivot_row_for_col[pcol]
            if row_masks[prow] & bit_free:
                vec |= 1 << pcol
        nullspace.append(vec)
    return rank, nullspace


def _gf2_quotient_basis(
    cycle_masks: list[int],
    boundary_col_masks: list[int],
) -> list[int]:
    """Select maximal subset of cycle_masks linearly independent modulo span(boundary_col_masks) over GF(2)."""
    basis: dict[int, int] = {}

    def _insert(vec: int) -> bool:
        v = vec
        while v:
            piv = v.bit_length() - 1
            if piv in basis:
                v ^= basis[piv]
            else:
                basis[piv] = v
                return True
        return False

    for bcol in boundary_col_masks:
        if bcol:
            _insert(bcol)

    generators: list[int] = []
    for cyc in cycle_masks:
        if _insert(cyc):
            generators.append(cyc)
    return generators


def _fraction_rref_and_nullspace(
    num_rows: int,
    num_cols: int,
    entries: list[list[tuple[int, int]]],
) -> tuple[int, list[dict[int, fractions.Fraction]]]:
    """Exact rational RREF over Q using `fractions.Fraction` for a sparse integer matrix.

    `entries` is a column-list: `entries[j]` is a list of `(row_idx, int_val)`.
    Returns (rank, nullspace_basis) where each basis vector is `{col_idx: Fraction}`.
    """
    if num_cols == 0:
        return 0, []
    # Build sparse rows: dict[col, Fraction]
    rows: list[dict[int, fractions.Fraction]] = [{} for _ in range(num_rows)]
    for j, col in enumerate(entries):
        for r, val in col:
            if val != 0:
                rows[r][j] = rows[r].get(j, fractions.Fraction(0)) + fractions.Fraction(val)
                if rows[r][j] == 0:
                    del rows[r][j]

    pivot_cols: list[int] = []
    pivot_row_for_col: dict[int, int] = {}
    r_idx = 0
    for c in range(num_cols):
        # Choose sparsest row with nonzero entry in column c for minimal fill-in
        found = -1
        best_len = 10**9
        for i in range(r_idx, num_rows):
            if c in rows[i]:
                ln = len(rows[i])
                if ln < best_len:
                    best_len = ln
                    found = i
                    if ln == 1:
                        break
        if found == -1:
            continue
        if found != r_idx:
            rows[r_idx], rows[found] = rows[found], rows[r_idx]
        piv_val = rows[r_idx][c]
        if piv_val != 1:
            inv_piv = fractions.Fraction(1, 1) / piv_val
            rows[r_idx] = {k: v * inv_piv for k, v in rows[r_idx].items()}
        piv_row = rows[r_idx]
        # Eliminate column c from all other rows
        for i in range(num_rows):
            if i != r_idx and c in rows[i]:
                factor = rows[i].pop(c)
                target = rows[i]
                for k, pv in piv_row.items():
                    if k == c:
                        continue
                    nv = target.get(k, fractions.Fraction(0)) - factor * pv
                    if nv == 0:
                        target.pop(k, None)
                    else:
                        target[k] = nv
        pivot_cols.append(c)
        pivot_row_for_col[c] = r_idx
        r_idx += 1
        if r_idx == num_rows:
            break

    rank = len(pivot_cols)
    pivot_set = set(pivot_cols)
    nullspace: list[dict[int, fractions.Fraction]] = []
    for free_c in range(num_cols):
        if free_c in pivot_set:
            continue
        vec: dict[int, fractions.Fraction] = {free_c: fractions.Fraction(1)}
        for pcol in pivot_cols:
            prow = pivot_row_for_col[pcol]
            if free_c in rows[prow]:
                vec[pcol] = -rows[prow][free_c]
        nullspace.append(vec)
    return rank, nullspace


def _fraction_quotient_basis(
    cycle_vecs: list[dict[int, fractions.Fraction]],
    boundary_cols: list[list[tuple[int, int]]],
) -> list[dict[int, int]]:
    """Select maximal subset of Q-cycles linearly independent modulo im(d_{k+1}), scaled to coprime ints."""
    basis: dict[int, dict[int, fractions.Fraction]] = {}

    def _insert(vec: dict[int, fractions.Fraction]) -> bool:
        v = {k: val for k, val in vec.items() if val != 0}
        while v:
            piv = max(v.keys())
            if piv in basis:
                factor = v[piv]
                brow = basis[piv]
                for k, bv in brow.items():
                    nv = v.get(k, fractions.Fraction(0)) - factor * bv
                    if nv == 0:
                        v.pop(k, None)
                    else:
                        v[k] = nv
            else:
                inv = fractions.Fraction(1, 1) / v[piv]
                basis[piv] = {k: val * inv for k, val in v.items()}
                return True
        return False

    for bcol in boundary_cols:
        if bcol:
            _insert({r: fractions.Fraction(val) for r, val in bcol if val != 0})

    generators: list[dict[int, int]] = []
    for cyc in cycle_vecs:
        if _insert(cyc):
            # Scale rational vector to primitive coprime integer vector
            lcm_den = 1
            for val in cyc.values():
                lcm_den = math.lcm(lcm_den, val.denominator)
            int_vec = {k: int(val * lcm_den) for k, val in cyc.items() if val != 0}
            g = 0
            for iv in int_vec.values():
                g = math.gcd(g, abs(iv))
            if g > 1:
                int_vec = {k: iv // g for k, iv in int_vec.items()}
            # Canonical sign: make smallest index positive
            if int_vec:
                first_k = min(int_vec.keys())
                if int_vec[first_k] < 0:
                    int_vec = {k: -iv for k, iv in int_vec.items()}
            generators.append(int_vec)
    return generators


def _exact_smith_normal_form_invariants(
    num_rows: int,
    num_cols: int,
    entries: list[list[tuple[int, int]]],
) -> tuple[bool, list[int]]:
    """Compute exact integer Smith Normal Form diagonal invariant factors d_1 | ... | d_r > 0.

    Returns (computed_ok, invariant_factors). Fail-safe caps prevent blowup on huge dense matrices.
    """
    if num_rows == 0 or num_cols == 0:
        return True, []
    if num_rows > MAX_SNF_DIM or num_cols > MAX_SNF_DIM:
        return False, []

    mat = [[0] * num_cols for _ in range(num_rows)]
    for j, col in enumerate(entries):
        for r, val in col:
            mat[r][j] += val

    invariants: list[int] = []
    t = 0
    iters = 0
    limit = min(num_rows, num_cols)

    while t < limit:
        # Find nonzero entry with smallest absolute value in submatrix [t:, t:]
        best_abs = 0
        best_r = -1
        best_c = -1
        for i in range(t, num_rows):
            row_i = mat[i]
            for j in range(t, num_cols):
                v = row_i[j]
                if v != 0:
                    av = -v if v < 0 else v
                    if best_r == -1 or av < best_abs:
                        best_abs = av
                        best_r = i
                        best_c = j
                        if av == 1:
                            break
            if best_abs == 1:
                break
        if best_r == -1:
            break

        if best_r != t:
            mat[t], mat[best_r] = mat[best_r], mat[t]
        if best_c != t:
            for i in range(num_rows):
                mat[i][t], mat[i][best_c] = mat[i][best_c], mat[i][t]
        if mat[t][t] < 0:
            mat[t] = [-x for x in mat[t]]

        while True:
            iters += 1
            if iters > MAX_SNF_ITERS:
                return False, []
            piv = mat[t][t]
            if piv.bit_length() > MAX_SNF_ENTRY_BITS:
                return False, []

            # Eliminate column t below row t
            swapped = False
            for i in range(t + 1, num_rows):
                v = mat[i][t]
                if v != 0:
                    q = v // piv
                    row_t = mat[t]
                    row_i = mat[i]
                    for j in range(t, num_cols):
                        nv = row_i[j] - q * row_t[j]
                        if nv.bit_length() > MAX_SNF_ENTRY_BITS:
                            return False, []
                        row_i[j] = nv
                    if mat[i][t] != 0:
                        mat[t], mat[i] = mat[i], mat[t]
                        if mat[t][t] < 0:
                            mat[t] = [-x for x in mat[t]]
                        swapped = True
                        break
            if swapped:
                continue

            # Eliminate row t right of col t
            for j in range(t + 1, num_cols):
                v = mat[t][j]
                if v != 0:
                    q = v // piv
                    for i in range(t, num_rows):
                        nv = mat[i][j] - q * mat[i][t]
                        if nv.bit_length() > MAX_SNF_ENTRY_BITS:
                            return False, []
                        mat[i][j] = nv
                    if mat[t][j] != 0:
                        for i in range(num_rows):
                            mat[i][t], mat[i][j] = mat[i][j], mat[i][t]
                        if mat[t][t] < 0:
                            mat[t] = [-x for x in mat[t]]
                        swapped = True
                        break
            if swapped:
                continue

            # Check divisibility of submatrix [t+1:, t+1:] by piv
            bad_row = -1
            if piv > 1:
                for i in range(t + 1, num_rows):
                    row_i = mat[i]
                    for j in range(t + 1, num_cols):
                        if row_i[j] % piv != 0:
                            bad_row = i
                            break
                    if bad_row != -1:
                        break
            if bad_row != -1:
                row_t = mat[t]
                row_b = mat[bad_row]
                for j in range(t, num_cols):
                    row_t[j] += row_b[j]
                continue
            break

        invariants.append(int(mat[t][t]))
        t += 1

    return True, invariants


def _exact_bareiss_det_int(mat_int: list[list[int]]) -> int:
    """Exact fraction-free Bareiss integer determinant for an n x n integer matrix."""
    n = len(mat_int)
    if n == 0:
        return 1
    m = [row[:] for row in mat_int]
    sign = 1
    prev_piv = 1
    for k in range(n - 1):
        if m[k][k] == 0:
            swap_r = -1
            for r in range(k + 1, n):
                if m[r][k] != 0:
                    swap_r = r
                    break
            if swap_r == -1:
                return 0
            m[k], m[swap_r] = m[swap_r], m[k]
            sign = -sign
        piv = m[k][k]
        for i in range(k + 1, n):
            mik = m[i][k]
            for j in range(k + 1, n):
                m[i][j] = (m[i][j] * piv - mik * m[k][j]) // prev_piv
            m[i][k] = 0
        prev_piv = piv
    return sign * m[n - 1][n - 1]


def _exact_fraction_det(mat_frac: list[list[fractions.Fraction]]) -> fractions.Fraction:
    """Exact Gaussian elimination determinant over Q (`fractions.Fraction`)."""
    n = len(mat_frac)
    if n == 0:
        return fractions.Fraction(1)
    m = [row[:] for row in mat_frac]
    det = fractions.Fraction(1)
    for k in range(n):
        piv_row = -1
        for r in range(k, n):
            if m[r][k] != 0:
                piv_row = r
                break
        if piv_row == -1:
            return fractions.Fraction(0)
        if piv_row != k:
            m[k], m[piv_row] = m[piv_row], m[k]
            det = -det
        piv = m[k][k]
        det *= piv
        row_k = m[k]
        for i in range(k + 1, n):
            if m[i][k] != 0:
                factor = m[i][k] / piv
                row_i = m[i]
                for j in range(k + 1, n):
                    row_i[j] -= factor * row_k[j]
                row_i[k] = fractions.Fraction(0)
    return det


# ===========================================================================
# Action 1: Vietoris-Rips Filtered Complex & GF(2) Clearing Persistence
# ===========================================================================
def _build_vr_filtration(
    dm: np.ndarray,
    max_dim: int,
    max_radius: float,
    filtration_scale: str,
    simplex_cap: int = MAX_SIMPLICES,
) -> tuple[list[list[tuple[float, tuple[int, ...]]]], int]:
    """Enumerate all Vietoris-Rips simplices up to `build_dim = max_dim + 1` with filt <= max_radius.

    Returns (simplices_by_dim, total_simplices) where `simplices_by_dim[k]` is sorted by
    `(filt_value, simplex_tuple)`.
    """
    n = int(dm.shape[0])
    build_dim = max_dim + 1
    scale = 0.5 if filtration_scale == "radius" else 1.0
    # Scaled distance matrix
    sdm = dm * scale

    simplices_by_dim: list[list[tuple[float, tuple[int, ...]]]] = [[] for _ in range(build_dim + 1)]
    # 0-simplices (vertices)
    for i in range(n):
        simplices_by_dim[0].append((0.0, (i,)))
    total_count = n
    if total_count > simplex_cap:
        raise ValueError(f"Simplex count {total_count} exceeds cap {simplex_cap}")

    # Forward adjacency lists for clique expansion (strictly j > i)
    fwd_nbrs: list[list[int]] = [[] for _ in range(n)]
    fwd_sets: list[set[int]] = [set() for _ in range(n)]
    eps_tol = 1e-12
    for i in range(n):
        row = sdm[i]
        for j in range(i + 1, n):
            w = float(row[j])
            if w <= max_radius + eps_tol:
                fwd_nbrs[i].append(j)
                fwd_sets[i].add(j)

    def _expand_clique(clique: list[int], cur_filt: float, candidates: list[int]) -> None:
        nonlocal total_count
        dim = len(clique) - 1
        if dim >= 1:
            simplices_by_dim[dim].append((cur_filt, tuple(clique)))
            total_count += 1
            if total_count > simplex_cap:
                raise ValueError(
                    f"Vietoris-Rips complex exceeded maximum simplex cap ({simplex_cap}); "
                    f"reduce max_radius, max_dim, or number of points"
                )
        if dim == build_dim:
            return
        for idx_c, v in enumerate(candidates):
            # Compute max edge weight from v to existing clique members
            new_filt = cur_filt
            for u in clique:
                w = float(sdm[u, v])
                if w > max_radius:
                    w = max_radius
                if w > new_filt:
                    new_filt = w
            # Intersect remaining candidates with forward neighbors of v
            if dim + 1 < build_dim:
                v_nbrs = fwd_sets[v]
                next_cands = [u for u in candidates[idx_c + 1 :] if u in v_nbrs]
            else:
                next_cands = []
            clique.append(v)
            _expand_clique(clique, new_filt, next_cands)
            clique.pop()

    if build_dim >= 1:
        for i in range(n):
            _expand_clique([i], 0.0, fwd_nbrs[i])

    # Sort each dimension by exact filtration order: (filt_value, simplex_tuple)
    for k in range(build_dim + 1):
        simplices_by_dim[k].sort(key=lambda item: (item[0], item[1]))

    return simplices_by_dim, total_count


def _reduce_vr_gf2_clearing(
    simplices_by_dim: list[list[tuple[float, tuple[int, ...]]]],
) -> dict[str, Any]:
    """Exact GF(2) persistent homology column reduction with Chen-Kerber clearing optimization.

    Processes dimensions in descending order k = D_top .. 1 so every pivot in dim k
    immediately clears its paired column in dim k-1.
    """
    build_dim = len(simplices_by_dim) - 1
    # Map each simplex tuple in dim k to its local filtration index 0..f_k-1
    simplex_to_idx: list[dict[tuple[int, ...], int]] = []
    for k in range(build_dim + 1):
        simplex_to_idx.append({s: idx for idx, (_, s) in enumerate(simplices_by_dim[k])})

    finite_pairs: dict[int, list[tuple[float, float]]] = {k: [] for k in range(build_dim + 1)}
    essential_births: dict[int, list[float]] = {k: [] for k in range(build_dim + 1)}
    ranks_at_end: dict[int, int] = {k: 0 for k in range(build_dim + 2)}
    cleared_columns_skipped = 0
    total_xor_ops = 0

    cleared_curr_dim: set[int] = set()

    for k in range(build_dim, 0, -1):
        km1_map = simplex_to_idx[k - 1]
        km1_list = simplices_by_dim[k - 1]
        k_list = simplices_by_dim[k]
        pivot_to_col: dict[int, int] = {}
        cleared_prev_dim: set[int] = set()
        rank_k = 0

        for j, (death_val, sigma) in enumerate(k_list):
            if j in cleared_curr_dim:
                cleared_columns_skipped += 1
                continue

            # Build GF(2) boundary bitmask over local indices of (k-1)-simplices
            col = 0
            for drop_pos in range(k + 1):
                face = sigma[:drop_pos] + sigma[drop_pos + 1 :]
                col ^= 1 << km1_map[face]

            while col:
                piv = col.bit_length() - 1
                if piv in pivot_to_col:
                    col ^= pivot_to_col[piv]
                    total_xor_ops += 1
                else:
                    pivot_to_col[piv] = col
                    cleared_prev_dim.add(piv)
                    rank_k += 1
                    birth_val = km1_list[piv][0]
                    finite_pairs[k - 1].append((birth_val, death_val))
                    break
            else:
                # Column reduced to 0 and was NOT cleared by dim k+1 => essential k-class!
                essential_births[k].append(death_val)

        ranks_at_end[k] = rank_k
        cleared_curr_dim = cleared_prev_dim

    # Uncleared 0-simplices are essential H_0 classes (connected components at max_radius)
    for idx0, (birth0, _) in enumerate(simplices_by_dim[0]):
        if idx0 not in cleared_curr_dim:
            essential_births[0].append(birth0)

    return {
        "finite_pairs": finite_pairs,
        "essential_births": essential_births,
        "ranks_at_end": ranks_at_end,
        "cleared_columns_skipped": cleared_columns_skipped,
        "total_xor_ops": total_xor_ops,
    }


def _betti_at_radius(
    finite_pairs: dict[int, list[tuple[float, float]]],
    essential_births: dict[int, list[float]],
    max_dim_eval: int,
    radius: float,
) -> list[int]:
    """Exact Betti numbers beta_0..beta_{max_dim_eval} at filtration value `radius`."""
    bettis: list[int] = []
    for k in range(max_dim_eval + 1):
        cnt = 0
        for b, d in finite_pairs.get(k, []):
            if b <= radius < d:
                cnt += 1
        for b in essential_births.get(k, []):
            if b <= radius:
                cnt += 1
        bettis.append(cnt)
    return bettis


def solve_vietoris_rips_persistence(params: dict[str, Any]) -> dict[str, Any]:
    """Action 1: Filtered Vietoris-Rips persistence via exact GF(2) clearing reduction."""
    has_points = params.get("points") is not None
    has_dm = params.get("distance_matrix") is not None
    if not has_points and not has_dm:
        raise ValueError("Provide either 'points' or 'distance_matrix'")

    if has_points:
        pts = _parse_point_cloud(params["points"], "points")
        dm = _pairwise_euclidean(pts)
        ambient_dim: int | None = int(pts.shape[1])
    else:
        dm = _parse_distance_matrix(params["distance_matrix"], "distance_matrix")
        ambient_dim = None

    n_points = int(dm.shape[0])
    max_dim = _as_int(params.get("max_dim"), "max_dim", default=1, min_val=0, max_val=MAX_VR_DIM)
    filtration_scale = _as_str(params.get("filtration_scale"), "filtration_scale", default="diameter").lower()
    if filtration_scale not in ("diameter", "radius"):
        raise ValueError("Parameter 'filtration_scale' must be 'diameter' or 'radius'")

    scale = 0.5 if filtration_scale == "radius" else 1.0
    full_diam_scaled = float(np.max(dm) * scale) if n_points > 1 else 0.0
    raw_max_r = params.get("max_radius")
    if raw_max_r is None:
        max_radius = full_diam_scaled
    else:
        max_radius = _as_float(raw_max_r, "max_radius", min_val=0.0, max_val=1e12)

    num_curve_steps = _as_int(
        params.get("num_curve_steps"),
        "num_curve_steps",
        default=25,
        min_val=2,
        max_val=MAX_CURVE_STEPS,
    )

    simplices_by_dim, total_simplices = _build_vr_filtration(
        dm, max_dim=max_dim, max_radius=max_radius, filtration_scale=filtration_scale
    )
    red = _reduce_vr_gf2_clearing(simplices_by_dim)
    finite_pairs = red["finite_pairs"]
    essential_births = red["essential_births"]
    build_dim = max_dim + 1

    # Format persistence diagrams for requested dims 0..max_dim (excluding trivial zero-lifetime bars)
    persistence_diagram: list[dict[str, Any]] = []
    diagrams_by_dim: dict[str, list[dict[str, Any]]] = {}
    total_persistence_by_dim: dict[str, float] = {}
    total_persistence_l2_by_dim: dict[str, float] = {}
    essential_counts_by_dim: dict[str, int] = {}

    for k in range(max_dim + 1):
        dim_entries: list[dict[str, Any]] = []
        tot_p1 = 0.0
        tot_p2 = 0.0
        # Essential classes first
        for b in sorted(essential_births[k]):
            entry = {
                "dim": k,
                "birth": float(b),
                "death": None,
                "persistence": None,
                "is_essential": True,
            }
            dim_entries.append(entry)
            persistence_diagram.append(entry)
        # Non-trivial finite pairs (d > b)
        nontrivial_finite = [(b, d) for (b, d) in finite_pairs[k] if d - b > 1e-15]
        nontrivial_finite.sort(key=lambda pair: (-(pair[1] - pair[0]), pair[0], pair[1]))
        for b, d in nontrivial_finite:
            pers = float(d - b)
            tot_p1 += pers
            tot_p2 += pers * pers
            entry = {
                "dim": k,
                "birth": float(b),
                "death": float(d),
                "persistence": pers,
                "is_essential": False,
            }
            dim_entries.append(entry)
            persistence_diagram.append(entry)

        diagrams_by_dim[f"H{k}"] = dim_entries
        total_persistence_by_dim[f"H{k}"] = float(tot_p1)
        total_persistence_l2_by_dim[f"H{k}"] = float(math.sqrt(tot_p2))
        essential_counts_by_dim[f"H{k}"] = len(essential_births[k])

    # Betti curves across [0, max_radius]
    if max_radius > 0.0:
        grid = [float(max_radius * i / (num_curve_steps - 1)) for i in range(num_curve_steps)]
    else:
        grid = [0.0]
    betti_curves: dict[str, list[int]] = {f"beta_{k}": [] for k in range(max_dim + 1)}
    for r in grid:
        b_at_r = _betti_at_radius(finite_pairs, essential_births, max_dim, r)
        for k in range(max_dim + 1):
            betti_curves[f"beta_{k}"].append(b_at_r[k])

    # Exact f-vector & Betti numbers at max_radius (full built complex K up to dim = max_dim + 1)
    f_vector = [len(simplices_by_dim[k]) for k in range(build_dim + 1)]
    skeleton_betti_at_threshold = _betti_at_radius(finite_pairs, essential_births, build_dim, max_radius)
    betti_at_threshold = skeleton_betti_at_threshold[: max_dim + 1]

    # Exact Euler-Poincare identity on the built complex K at max_radius
    euler_from_f_vector = sum(((-1) ** k) * f_vector[k] for k in range(build_dim + 1))
    euler_from_betti = sum(((-1) ** k) * skeleton_betti_at_threshold[k] for k in range(build_dim + 1))
    euler_identity_verified = euler_from_f_vector == euler_from_betti

    # Also verify Euler-Poincare at midpoint threshold r_mid
    r_mid = 0.5 * max_radius
    f_mid = [sum(1 for val, _ in simplices_by_dim[k] if val <= r_mid) for k in range(build_dim + 1)]
    b_mid = _betti_at_radius(finite_pairs, essential_births, build_dim, r_mid)
    euler_mid_verified = (
        sum(((-1) ** k) * f_mid[k] for k in range(build_dim + 1))
        == sum(((-1) ** k) * b_mid[k] for k in range(build_dim + 1))
    )

    verified = bool(euler_identity_verified and euler_mid_verified)

    return {
        "ok": True,
        "action": "vietoris_rips_persistence",
        "num_points": n_points,
        "ambient_dim": ambient_dim,
        "max_dim": max_dim,
        "build_skeleton_dim": build_dim,
        "filtration_scale": filtration_scale,
        "max_radius": float(max_radius),
        "point_cloud_diameter": float(np.max(dm)) if n_points > 1 else 0.0,
        "total_simplices": total_simplices,
        "f_vector": f_vector,
        "betti_at_threshold": betti_at_threshold,
        "skeleton_betti_at_threshold": skeleton_betti_at_threshold,
        "persistence_diagram": persistence_diagram,
        "diagrams_by_dim": diagrams_by_dim,
        "total_persistence_by_dim": total_persistence_by_dim,
        "total_persistence_l2_by_dim": total_persistence_l2_by_dim,
        "total_persistence_all_dims": float(sum(total_persistence_by_dim.values())),
        "essential_counts_by_dim": essential_counts_by_dim,
        "betti_curve_radii": grid,
        "betti_curves": betti_curves,
        "euler_characteristic_f_vector": int(euler_from_f_vector),
        "euler_characteristic_betti": int(euler_from_betti),
        "euler_identity_verified": euler_identity_verified,
        "euler_midpoint_verified": euler_mid_verified,
        "clearing_stats": {
            "cleared_columns_skipped": int(red["cleared_columns_skipped"]),
            "total_xor_ops": int(red["total_xor_ops"]),
        },
        "verified": verified,
    }


# ===========================================================================
# Shared Simplicial Complex Parsing & Exact Homology Engine (Actions 2 & 5)
# ===========================================================================
def _canonical_vertex_key(v: Any) -> tuple[int, Any]:
    """Deterministic sort key supporting int or str vertex labels."""
    if isinstance(v, bool):
        raise ValueError("Vertex label must be int or str, not bool")
    if isinstance(v, (int, np.integer)):
        iv = int(v)
        if iv.bit_length() > MAX_SAFE_INT_BITS:
            raise ValueError("Vertex integer label exceeds safe bit-length")
        return (0, iv)
    if isinstance(v, str):
        if not v or len(v) > 64:
            raise ValueError("Vertex string label must be 1..64 characters")
        return (1, v)
    raise ValueError(f"Unsupported vertex label type: {type(v).__name__}")


def _parse_simplicial_complex(
    spec: dict[str, Any],
    *,
    auto_close_faces: bool = True,
    max_dim_allowed: int = 3,
    allow_empty: bool = True,
) -> dict[str, Any]:
    """Parse an explicit simplicial complex into canonical indexed simplices by dimension."""
    if not isinstance(spec, dict):
        raise ValueError(f"Simplicial complex specification must be a dict, got {type(spec).__name__}")

    raw_vertices: list[Any] = []
    if spec.get("num_vertices") is not None:
        nv = _as_int(spec["num_vertices"], "num_vertices", min_val=0, max_val=MAX_COMPLEX_VERTICES)
        raw_vertices.extend(range(nv))
    if spec.get("vertices") is not None:
        v_list = spec["vertices"]
        if not isinstance(v_list, (list, tuple)):
            raise ValueError("Parameter 'vertices' must be a list")
        if len(v_list) > MAX_COMPLEX_VERTICES:
            raise ValueError(f"Vertex count {len(v_list)} exceeds cap {MAX_COMPLEX_VERTICES}")
        for v in v_list:
            _canonical_vertex_key(v)
            raw_vertices.append(v)

    raw_simplices: list[tuple[Any, ...]] = []

    def _collect_group(key: str, expected_len: int | None) -> None:
        grp = spec.get(key)
        if grp is None:
            return
        if not isinstance(grp, (list, tuple)):
            raise ValueError(f"Parameter '{key}' must be a list of simplices")
        if len(grp) > MAX_COMPLEX_SIMPLICES:
            raise ValueError(f"Parameter '{key}' length {len(grp)} exceeds cap {MAX_COMPLEX_SIMPLICES}")
        for idx, s in enumerate(grp):
            if not isinstance(s, (list, tuple)):
                raise ValueError(f"Entry {idx} in '{key}' must be a list of vertices")
            if expected_len is not None and len(s) != expected_len:
                raise ValueError(
                    f"Entry {idx} in '{key}' must have exactly {expected_len} vertices, got {len(s)}"
                )
            if len(s) < 1 or len(s) > max_dim_allowed + 1:
                raise ValueError(
                    f"Simplex {idx} in '{key}' has size {len(s)}; supported dimension is 0..{max_dim_allowed}"
                )
            # Validate no duplicate vertices within simplex
            keys = [_canonical_vertex_key(v) for v in s]
            if len(set(keys)) != len(keys):
                raise ValueError(f"Degenerate simplex with repeated vertex at '{key}[{idx}]': {s!r}")
            raw_simplices.append(tuple(s))
            raw_vertices.extend(s)

    _collect_group("edges", 2)
    _collect_group("triangles", 3)
    _collect_group("faces", 3)
    _collect_group("tetrahedra", 4)
    _collect_group("tets", 4)
    _collect_group("simplices", None)

    # Deduplicate & sort vertex labels deterministically
    unique_v_map: dict[tuple[int, Any], Any] = {}
    for v in raw_vertices:
        unique_v_map[_canonical_vertex_key(v)] = v
    sorted_v_keys = sorted(unique_v_map.keys())
    if len(sorted_v_keys) > MAX_COMPLEX_VERTICES:
        raise ValueError(f"Total unique vertices {len(sorted_v_keys)} exceeds cap {MAX_COMPLEX_VERTICES}")
    vertex_labels = [unique_v_map[k] for k in sorted_v_keys]
    label_to_id = {k: idx for idx, k in enumerate(sorted_v_keys)}

    # Canonical integer-tuple simplices per dim
    explicit_sets: list[set[tuple[int, ...]]] = [set() for _ in range(max_dim_allowed + 1)]
    for vid in range(len(vertex_labels)):
        explicit_sets[0].add((vid,))
    for s in raw_simplices:
        ids = tuple(sorted(label_to_id[_canonical_vertex_key(v)] for v in s))
        dim = len(ids) - 1
        explicit_sets[dim].add(ids)

    faces_auto_added = 0
    if auto_close_faces:
        for k in range(max_dim_allowed, 0, -1):
            for sigma in list(explicit_sets[k]):
                for drop in range(k + 1):
                    face = sigma[:drop] + sigma[drop + 1 :]
                    if face not in explicit_sets[k - 1]:
                        explicit_sets[k - 1].add(face)
                        faces_auto_added += 1
    else:
        for k in range(max_dim_allowed, 0, -1):
            for sigma in explicit_sets[k]:
                for drop in range(k + 1):
                    face = sigma[:drop] + sigma[drop + 1 :]
                    if face not in explicit_sets[k - 1]:
                        raise ValueError(
                            f"Complex is not closed under taking faces: missing face "
                            f"{[vertex_labels[i] for i in face]} of {[vertex_labels[i] for i in sigma]}"
                        )

    total_simplices = sum(len(s) for s in explicit_sets)
    if not allow_empty and total_simplices == 0:
        raise ValueError("Simplicial complex must contain at least one vertex or simplex")
    if total_simplices > MAX_COMPLEX_SIMPLICES:
        raise ValueError(f"Total simplices {total_simplices} exceeds cap {MAX_COMPLEX_SIMPLICES}")

    simplices_by_dim = [sorted(s) for s in explicit_sets]
    max_dim_present = 0
    for k in range(max_dim_allowed, -1, -1):
        if simplices_by_dim[k]:
            max_dim_present = k
            break

    return {
        "vertex_labels": vertex_labels,
        "simplices_by_dim": simplices_by_dim,
        "max_dim": max_dim_present,
        "total_simplices": total_simplices,
        "faces_auto_added": faces_auto_added,
    }


def _compute_complex_homology(
    parsed: dict[str, Any],
    *,
    compute_snf: bool = True,
    compute_generators: bool = True,
) -> dict[str, Any]:
    """Compute exact GF(2), rational Q, and integer SNF homology for a parsed simplicial complex."""
    vertex_labels = parsed["vertex_labels"]
    sbd = parsed["simplices_by_dim"]
    max_dim = parsed["max_dim"]
    # Always report at least dims 0, 1, 2
    report_max_dim = max(2, max_dim)

    f_vector = [len(sbd[k]) for k in range(report_max_dim + 1)]
    index_maps = [{s: idx for idx, s in enumerate(sbd[k])} for k in range(len(sbd))]

    # Build exact boundary matrices d_k : C_k -> C_{k-1} for k = 1 .. max_dim
    boundary_cols_int: dict[int, list[list[tuple[int, int]]]] = {}
    boundary_cols_gf2: dict[int, list[int]] = {}
    for k in range(1, max_dim + 1):
        km1_map = index_maps[k - 1]
        cols_int: list[list[tuple[int, int]]] = []
        cols_gf2: list[int] = []
        for sigma in sbd[k]:
            col_entries: list[tuple[int, int]] = []
            mask = 0
            for i in range(k + 1):
                face = sigma[:i] + sigma[i + 1 :]
                r_idx = km1_map[face]
                sign = 1 if (i % 2 == 0) else -1
                col_entries.append((r_idx, sign))
                mask ^= 1 << r_idx
            cols_int.append(col_entries)
            cols_gf2.append(mask)
        boundary_cols_int[k] = cols_int
        boundary_cols_gf2[k] = cols_gf2

    # Explicitly verify chain complex property d_{k-1} o d_k == 0 over Z
    d_squared_zero = True
    for k in range(2, max_dim + 1):
        prev_cols = boundary_cols_int[k - 1]
        for col in boundary_cols_int[k]:
            acc: dict[int, int] = {}
            for r_mid, s1 in col:
                for r_low, s2 in prev_cols[r_mid]:
                    acc[r_low] = acc.get(r_low, 0) + s1 * s2
            if any(v != 0 for v in acc.values()):
                d_squared_zero = False
                break
        if not d_squared_zero:
            break

    # Compute exact ranks & nullspaces over GF(2) and Q
    rank_gf2: dict[int, int] = {k: 0 for k in range(report_max_dim + 2)}
    rank_q: dict[int, int] = {k: 0 for k in range(report_max_dim + 2)}
    null_gf2: dict[int, list[int]] = {}
    null_q: dict[int, list[dict[int, fractions.Fraction]]] = {}

    snf_computed_all = True
    torsion_by_dim: dict[str, list[int]] = {}
    snf_cross_check_ok = True

    for k in range(1, max_dim + 1):
        n_rows = len(sbd[k - 1])
        n_cols = len(sbd[k])
        rk2, ns2 = _gf2_rank_and_nullspace(n_rows, boundary_cols_gf2[k])
        rkq, nsq = _fraction_rref_and_nullspace(n_rows, n_cols, boundary_cols_int[k])
        rank_gf2[k] = rk2
        rank_q[k] = rkq
        null_gf2[k] = ns2
        null_q[k] = nsq

        if compute_snf:
            ok_snf, invs = _exact_smith_normal_form_invariants(n_rows, n_cols, boundary_cols_int[k])
            if ok_snf:
                torsion_factors = [d for d in invs if d > 1]
                if torsion_factors:
                    torsion_by_dim[f"H{k - 1}"] = torsion_factors
                # Ironclad algebraic cross-check:
                # #nonzero invariants == rank_Q, #odd invariants == rank_GF2
                if len(invs) != rkq or sum(1 for d in invs if d % 2 == 1) != rk2:
                    snf_cross_check_ok = False
            else:
                snf_computed_all = False

    # Betti numbers: beta_k = f_k - rank(d_k) - rank(d_{k+1})
    betti_gf2 = [
        f_vector[k] - rank_gf2[k] - rank_gf2[k + 1] for k in range(report_max_dim + 1)
    ]
    betti_q = [
        f_vector[k] - rank_q[k] - rank_q[k + 1] for k in range(report_max_dim + 1)
    ]

    # Exact Euler characteristic verification across all 3 definitions
    euler_f = sum(((-1) ** k) * f_vector[k] for k in range(report_max_dim + 1))
    euler_q = sum(((-1) ** k) * betti_q[k] for k in range(report_max_dim + 1))
    euler_gf2 = sum(((-1) ** k) * betti_gf2[k] for k in range(report_max_dim + 1))
    euler_verified = (euler_f == euler_q) and (euler_f == euler_gf2)

    # 2-torsion detection from Universal Coefficient Theorem (rank_Q - rank_GF2)
    two_torsion_ranks: dict[str, int] = {}
    for k in range(1, max_dim + 1):
        diff = rank_q[k] - rank_gf2[k]
        if diff > 0:
            two_torsion_ranks[f"H{k - 1}"] = diff
    has_2_torsion = len(two_torsion_ranks) > 0
    has_any_torsion = has_2_torsion or (len(torsion_by_dim) > 0)

    # Connected components via exact BFS on 1-skeleton
    n_v = len(vertex_labels)
    adj: list[list[int]] = [[] for _ in range(n_v)]
    for u, v in sbd[1]:
        adj[u].append(v)
        adj[v].append(u)
    visited = [False] * n_v
    components: list[list[Any]] = []
    for start in range(n_v):
        if visited[start]:
            continue
        comp_ids: list[int] = []
        q = collections.deque([start])
        visited[start] = True
        while q:
            u = q.popleft()
            comp_ids.append(u)
            for nb in adj[u]:
                if not visited[nb]:
                    visited[nb] = True
                    q.append(nb)
        comp_ids.sort()
        components.append([vertex_labels[i] for i in comp_ids])
    components_match_b0 = (len(components) == betti_q[0]) and (len(components) == betti_gf2[0])

    # Cycle basis generators for H_1, H_2 (and H_3 if present) over Q and GF(2)
    cycle_generators_q: dict[str, list[list[dict[str, Any]]]] = {}
    cycle_generators_gf2: dict[str, list[list[list[Any]]]] = {}
    generators_verified = True

    if compute_generators:
        for k in range(1, min(max_dim, 3) + 1):
            # Q homology generators
            next_b_int = boundary_cols_int.get(k + 1, [])
            gens_q = _fraction_quotient_basis(null_q.get(k, []), next_b_int)
            if len(gens_q) != betti_q[k]:
                generators_verified = False
            formatted_q: list[list[dict[str, Any]]] = []
            for g in gens_q:
                # Verify exact cycle property d_k(g) == 0 over Z!
                b_acc: dict[int, int] = {}
                for s_idx, coeff in g.items():
                    for r_low, sgn in boundary_cols_int[k][s_idx]:
                        b_acc[r_low] = b_acc.get(r_low, 0) + coeff * sgn
                if any(v != 0 for v in b_acc.values()):
                    generators_verified = False
                terms = [
                    {
                        "simplex": [vertex_labels[vi] for vi in sbd[k][s_idx]],
                        "coeff": int(coeff),
                    }
                    for s_idx, coeff in sorted(g.items())
                ]
                formatted_q.append(terms)
            cycle_generators_q[f"H{k}"] = formatted_q

            # GF(2) homology generators
            next_b_gf2 = boundary_cols_gf2.get(k + 1, [])
            gens_2 = _gf2_quotient_basis(null_gf2.get(k, []), next_b_gf2)
            if len(gens_2) != betti_gf2[k]:
                generators_verified = False
            formatted_2: list[list[list[Any]]] = []
            for mask in gens_2:
                # Verify d_k(mask) == 0 mod 2
                b_mask = 0
                m = mask
                simplices_in_cycle: list[list[Any]] = []
                while m:
                    lsb = m & -m
                    s_idx = lsb.bit_length() - 1
                    b_mask ^= boundary_cols_gf2[k][s_idx]
                    simplices_in_cycle.append([vertex_labels[vi] for vi in sbd[k][s_idx]])
                    m ^= lsb
                if b_mask != 0:
                    generators_verified = False
                formatted_2.append(simplices_in_cycle)
            cycle_generators_gf2[f"H{k}"] = formatted_2

    verified = bool(
        d_squared_zero
        and euler_verified
        and components_match_b0
        and generators_verified
        and snf_cross_check_ok
    )

    return {
        "num_vertices": n_v,
        "max_dim": max_dim,
        "total_simplices": parsed["total_simplices"],
        "faces_auto_added": parsed["faces_auto_added"],
        "f_vector": f_vector,
        "boundary_ranks_gf2": {f"d{k}": rank_gf2[k] for k in range(1, report_max_dim + 1)},
        "boundary_ranks_rational": {f"d{k}": rank_q[k] for k in range(1, report_max_dim + 1)},
        "betti_numbers_rational": betti_q[:3] if max_dim <= 2 else betti_q,
        "betti_numbers_gf2": betti_gf2[:3] if max_dim <= 2 else betti_gf2,
        "betti_0_1_2_rational": betti_q[:3],
        "betti_0_1_2_gf2": betti_gf2[:3],
        "euler_characteristic": int(euler_f),
        "euler_characteristic_verified": euler_verified,
        "chain_complex_d_squared_zero": d_squared_zero,
        "has_2_torsion": has_2_torsion,
        "has_any_torsion": has_any_torsion,
        "two_torsion_ranks": two_torsion_ranks,
        "snf_computed": bool(compute_snf and snf_computed_all),
        "snf_cross_check_ok": snf_cross_check_ok,
        "torsion_invariants": torsion_by_dim,
        "num_connected_components": len(components),
        "connected_components": components,
        "cycle_basis_generators_rational": cycle_generators_q,
        "cycle_basis_generators_gf2": cycle_generators_gf2,
        "generators_verified": generators_verified,
        "verified": verified,
    }


def solve_simplicial_homology_betti(params: dict[str, Any]) -> dict[str, Any]:
    """Action 2: Exact simplicial homology over GF(2), Q (Fraction RREF), and Z (SNF)."""
    auto_close = _as_bool(params.get("auto_close_faces"), "auto_close_faces", default=True)
    compute_snf = _as_bool(params.get("compute_snf"), "compute_snf", default=True)
    spec = params.get("complex") if isinstance(params.get("complex"), dict) else params
    parsed = _parse_simplicial_complex(spec, auto_close_faces=auto_close, allow_empty=False)
    res = _compute_complex_homology(parsed, compute_snf=compute_snf, compute_generators=True)
    return {"ok": True, "action": "simplicial_homology_betti", **res}


# ===========================================================================
# Action 3: Exact Bottleneck (Hopcroft-Karp) & 1-Wasserstein (Hungarian)
# ===========================================================================
def _parse_persistence_diagram(raw_dgm: Any, name: str) -> tuple[list[tuple[float, float]], list[float]]:
    """Parse a persistence diagram into (finite_points, essential_births).

    Accepts list of `[birth, death]` pairs OR dicts `{"birth": b, "death": d}`.
    Essential points have `death is None` or `death == "inf"`.
    """
    if not isinstance(raw_dgm, (list, tuple)):
        raise ValueError(f"Parameter '{name}' must be a list of (birth, death) pairs")
    if len(raw_dgm) > MAX_DIAGRAM_POINTS:
        raise ValueError(f"Diagram '{name}' has {len(raw_dgm)} points > cap {MAX_DIAGRAM_POINTS}")

    finite_pts: list[tuple[float, float]] = []
    essential_births: list[float] = []

    for idx, item in enumerate(raw_dgm):
        if isinstance(item, dict):
            raw_b = item.get("birth")
            raw_d = item.get("death")
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            raw_b, raw_d = item[0], item[1]
        else:
            raise ValueError(
                f"Entry {idx} in '{name}' must be [birth, death] or {{'birth', 'death'}}"
            )
        b = _as_float(raw_b, f"{name}[{idx}].birth", min_val=-1e12, max_val=1e12)
        if raw_d is None or (isinstance(raw_d, str) and raw_d.strip().lower() in ("inf", "+inf", "infinity")):
            essential_births.append(b)
            continue
        d = _as_float(raw_d, f"{name}[{idx}].death", min_val=-1e12, max_val=1e12)
        if d < b - 1e-12:
            raise ValueError(f"Entry {idx} in '{name}' has death ({d}) < birth ({b})")
        if d < b:
            d = b
        # Ignore trivial zero-persistence diagonal points (distance 0 to diagonal)
        if d - b > 1e-15:
            finite_pts.append((b, d))

    essential_births.sort()
    return finite_pts, essential_births


def _hopcroft_karp(
    n_u: int,
    n_v: int,
    adj: list[list[int]],
) -> tuple[int, list[int], list[int]]:
    """Exact Hopcroft-Karp maximum-cardinality bipartite matching in O(E * sqrt(V))."""
    pair_u = [-1] * n_u
    pair_v = [-1] * n_v
    inf_dist = n_u + 5
    dist = [0] * n_u

    def _bfs() -> bool:
        q: collections.deque[int] = collections.deque()
        found_free = False
        for u in range(n_u):
            if pair_u[u] == -1:
                dist[u] = 0
                q.append(u)
            else:
                dist[u] = inf_dist
        while q:
            u = q.popleft()
            du1 = dist[u] + 1
            for v in adj[u]:
                pu = pair_v[v]
                if pu == -1:
                    found_free = True
                elif dist[pu] == inf_dist:
                    dist[pu] = du1
                    q.append(pu)
        return found_free

    def _dfs(u: int) -> bool:
        du1 = dist[u] + 1
        for v in adj[u]:
            pu = pair_v[v]
            if pu == -1 or (dist[pu] == du1 and _dfs(pu)):
                pair_u[u] = v
                pair_v[v] = u
                return True
        dist[u] = inf_dist
        return False

    matching = 0
    while _bfs():
        for u in range(n_u):
            if pair_u[u] == -1 and _dfs(u):
                matching += 1
    return matching, pair_u, pair_v


def _exact_bottleneck_distance(
    pts1: list[tuple[float, float]],
    pts2: list[tuple[float, float]],
    ess1: list[float],
    ess2: list[float],
) -> dict[str, Any]:
    """Exact bottleneck distance via binary search + Hopcroft-Karp + Mendelsohn-Dulmage witness."""
    if len(ess1) != len(ess2):
        return {
            "is_infinite": True,
            "distance": None,
            "witness_verified": True,
            "tightness_verified": True,
            "reason": "Mismatched essential feature multiplicities",
        }

    ess_cost = max((abs(a - b) for a, b in zip(ess1, ess2)), default=0.0)
    m = len(pts1)
    n = len(pts2)
    if m == 0 and n == 0:
        return {
            "is_infinite": False,
            "distance": float(ess_cost),
            "finite_part_distance": 0.0,
            "essential_part_distance": float(ess_cost),
            "matched_pairs": [],
            "unmatched_d1_to_diag": [],
            "unmatched_d2_to_diag": [],
            "witness_verified": True,
            "tightness_verified": True,
        }

    # Precompute pairwise L_inf distances & diagonal distances
    pair_dist = [[0.0] * n for _ in range(m)]
    diag1 = [(d - b) * 0.5 for (b, d) in pts1]
    diag2 = [(d - b) * 0.5 for (b, d) in pts2]

    cand_set: set[float] = {0.0}
    for x in diag1:
        cand_set.add(x)
    for y in diag2:
        cand_set.add(y)
    for i, (b1, d1) in enumerate(pts1):
        for j, (b2, d2) in enumerate(pts2):
            dist_ij = max(abs(b1 - b2), abs(d1 - d2))
            pair_dist[i][j] = dist_ij
            cand_set.add(dist_ij)

    cands = sorted(cand_set)

    def _feasible(delta: float) -> tuple[bool, list[int], list[int], list[int], list[int]]:
        tol = 1e-15
        u_must = [i for i in range(m) if diag1[i] > delta + tol]
        v_must = [j for j in range(n) if diag2[j] > delta + tol]

        # HK #1: saturate u_must against all of V
        adj1: list[list[int]] = []
        for i in u_must:
            row = pair_dist[i]
            adj1.append([j for j in range(n) if row[j] <= delta + tol])
        sz1, pu1_sub, _ = _hopcroft_karp(len(u_must), n, adj1)
        if sz1 < len(u_must):
            return False, [], [], [], []

        # HK #2: saturate v_must against all of U (swap roles so v_must is left side)
        adj2: list[list[int]] = []
        for j in v_must:
            adj2.append([i for i in range(m) if pair_dist[i][j] <= delta + tol])
        sz2, pv2_sub, _ = _hopcroft_karp(len(v_must), m, adj2)
        if sz2 < len(v_must):
            return False, [], [], [], []

        return True, u_must, v_must, pu1_sub, pv2_sub

    lo = 0
    hi = len(cands) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        ok_mid, _, _, _, _ = _feasible(cands[mid])
        if ok_mid:
            hi = mid
        else:
            lo = mid + 1

    finite_dist = cands[lo]
    ok_star, u_must, v_must, pu1_sub, pv2_sub = _feasible(finite_dist)
    # Tightness check: strict predecessor candidate must be infeasible
    tightness_verified = True
    if lo > 0:
        ok_prev, _, _, _, _ = _feasible(cands[lo - 1])
        tightness_verified = not ok_prev

    # Reconstruct explicit witness matching M via Mendelsohn-Dulmage on M1 U M2
    m1_u = [-1] * m
    m1_v = [-1] * n
    for idx_u, i in enumerate(u_must):
        j = pu1_sub[idx_u]
        if j != -1:
            m1_u[i] = j
            m1_v[j] = i

    m2_u = [-1] * m
    m2_v = [-1] * n
    for idx_v, j in enumerate(v_must):
        i = pv2_sub[idx_v]
        if i != -1:
            m2_u[i] = j
            m2_v[j] = i

    v_must_set = set(v_must)
    vis_u = [False] * m
    vis_v = [False] * n
    final_u = [-1] * m
    final_v = [-1] * n

    def _trace_component(start_side: int, start_idx: int) -> None:
        comp_u: list[int] = []
        comp_v: list[int] = []
        stack: list[tuple[int, int]] = [(start_side, start_idx)]
        if start_side == 0:
            vis_u[start_idx] = True
        else:
            vis_v[start_idx] = True
        while stack:
            side, idx = stack.pop()
            if side == 0:
                comp_u.append(idx)
                for nb_v in (m1_u[idx], m2_u[idx]):
                    if nb_v != -1 and not vis_v[nb_v]:
                        vis_v[nb_v] = True
                        stack.append((1, nb_v))
            else:
                comp_v.append(idx)
                for nb_u in (m1_v[idx], m2_v[idx]):
                    if nb_u != -1 and not vis_u[nb_u]:
                        vis_u[nb_u] = True
                        stack.append((0, nb_u))
        use_m2 = any((v in v_must_set and m1_v[v] == -1) for v in comp_v)
        if use_m2:
            for u in comp_u:
                if m2_u[u] != -1:
                    final_u[u] = m2_u[u]
                    final_v[m2_u[u]] = u
        else:
            for u in comp_u:
                if m1_u[u] != -1:
                    final_u[u] = m1_u[u]
                    final_v[m1_u[u]] = u

    for u in range(m):
        if not vis_u[u] and (m1_u[u] != -1 or m2_u[u] != -1):
            _trace_component(0, u)
    for v in range(n):
        if not vis_v[v] and (m1_v[v] != -1 or m2_v[v] != -1):
            _trace_component(1, v)

    # Verify witness matching directly
    matched_pairs: list[list[int]] = []
    unmatched_u: list[int] = []
    unmatched_v: list[int] = []
    witness_max_cost = 0.0
    for i in range(m):
        j = final_u[i]
        if j != -1:
            matched_pairs.append([i, j])
            witness_max_cost = max(witness_max_cost, pair_dist[i][j])
        else:
            unmatched_u.append(i)
            witness_max_cost = max(witness_max_cost, diag1[i])
    for j in range(n):
        if final_v[j] == -1:
            unmatched_v.append(j)
            witness_max_cost = max(witness_max_cost, diag2[j])

    witness_verified = bool(
        ok_star
        and abs(witness_max_cost - finite_dist) <= 1e-12
        and len({j for _, j in matched_pairs}) == len(matched_pairs)
    )
    total_dist = max(finite_dist, ess_cost)

    return {
        "is_infinite": False,
        "distance": float(total_dist),
        "finite_part_distance": float(finite_dist),
        "essential_part_distance": float(ess_cost),
        "matched_pairs": matched_pairs,
        "unmatched_d1_to_diag": unmatched_u,
        "unmatched_d2_to_diag": unmatched_v,
        "witness_verified": witness_verified,
        "tightness_verified": tightness_verified,
    }


def _hungarian_min_cost(cost: np.ndarray) -> tuple[list[int], float, np.ndarray, np.ndarray]:
    """Exact O(N^3) Kuhn-Munkres / Hungarian algorithm for an N x N finite cost matrix."""
    n = int(cost.shape[0])
    if n == 0:
        return [], 0.0, np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)

    u = np.zeros(n + 1, dtype=np.float64)
    v = np.zeros(n + 1, dtype=np.float64)
    p = [0] * (n + 1)
    way = [0] * (n + 1)

    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = np.full(n + 1, math.inf, dtype=np.float64)
        used = [False] * (n + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = math.inf
            j1 = 0
            row_cost = cost[i0 - 1]
            u_i0 = float(u[i0])
            for j in range(1, n + 1):
                if not used[j]:
                    cur = float(row_cost[j - 1]) - u_i0 - float(v[j])
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = float(minv[j])
                        j1 = j
            for j in range(0, n + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    row_to_col = [0] * n
    for j in range(1, n + 1):
        row_to_col[p[j] - 1] = j - 1
    total_cost = sum(float(cost[i, row_to_col[i]]) for i in range(n))
    return row_to_col, float(total_cost), u[1:].copy(), v[1:].copy()


def _exact_wasserstein1_distance(
    pts1: list[tuple[float, float]],
    pts2: list[tuple[float, float]],
    ess1: list[float],
    ess2: list[float],
    internal_norm: str = "linf",
) -> dict[str, Any]:
    """Exact 1-Wasserstein distance via Hungarian assignment with strong-duality verification."""
    if len(ess1) != len(ess2):
        return {
            "is_infinite": True,
            "distance": None,
            "strong_duality_verified": True,
            "reason": "Mismatched essential feature multiplicities",
        }

    ess_cost = sum(abs(a - b) for a, b in zip(ess1, ess2))
    m = len(pts1)
    n = len(pts2)
    if m == 0 and n == 0:
        return {
            "is_infinite": False,
            "distance": float(ess_cost),
            "finite_part_distance": 0.0,
            "essential_part_distance": float(ess_cost),
            "dual_objective": 0.0,
            "duality_gap": 0.0,
            "strong_duality_verified": True,
            "matched_pairs": [],
            "unmatched_d1_to_diag": [],
            "unmatched_d2_to_diag": [],
        }

    def _pt_dist(p: tuple[float, float], q: tuple[float, float]) -> float:
        db = abs(p[0] - q[0])
        dd = abs(p[1] - q[1])
        if internal_norm == "linf":
            return max(db, dd)
        if internal_norm == "l2":
            return math.hypot(db, dd)
        return db + dd  # l1

    def _diag_dist(p: tuple[float, float]) -> float:
        pers = p[1] - p[0]
        if internal_norm == "linf":
            return 0.5 * pers
        if internal_norm == "l2":
            return pers / math.sqrt(2.0)
        return pers  # l1

    sz = m + n
    cost = np.zeros((sz, sz), dtype=np.float64)
    for i, p in enumerate(pts1):
        for j, q in enumerate(pts2):
            cost[i, j] = _pt_dist(p, q)
        dp = _diag_dist(p)
        cost[i, n:] = dp
    for j, q in enumerate(pts2):
        dq = _diag_dist(q)
        cost[m:, j] = dq
    # Bottom-right n x m block is 0.0 (diagonal-to-diagonal)

    row_to_col, primal_cost, u_dual, v_dual = _hungarian_min_cost(cost)
    dual_obj = float(np.sum(u_dual) + np.sum(v_dual))
    duality_gap = abs(primal_cost - dual_obj)
    # Check dual feasibility: u_i + v_j <= cost[i, j]
    dual_slack_min = float(np.min(cost - (u_dual[:, None] + v_dual[None, :])))
    scale_tol = 1e-10 * max(1.0, primal_cost)
    strong_duality_verified = bool(duality_gap <= scale_tol and dual_slack_min >= -scale_tol)

    matched_pairs: list[list[int]] = []
    unmatched_u: list[int] = []
    unmatched_v: list[int] = []
    matched_v_set: set[int] = set()
    for i in range(m):
        j = row_to_col[i]
        if j < n:
            matched_pairs.append([i, j])
            matched_v_set.add(j)
        else:
            unmatched_u.append(i)
    for j in range(n):
        if j not in matched_v_set:
            unmatched_v.append(j)

    total_cost = primal_cost + ess_cost
    return {
        "is_infinite": False,
        "distance": float(total_cost),
        "finite_part_distance": float(primal_cost),
        "essential_part_distance": float(ess_cost),
        "dual_objective": float(dual_obj),
        "duality_gap": float(duality_gap),
        "strong_duality_verified": strong_duality_verified,
        "matched_pairs": matched_pairs,
        "unmatched_d1_to_diag": unmatched_u,
        "unmatched_d2_to_diag": unmatched_v,
    }


def _hausdorff_distance(pts1: np.ndarray, pts2: np.ndarray) -> float:
    """Exact Hausdorff distance d_H(X, Y) in R^d."""
    diff = pts1[:, None, :] - pts2[None, :, :]
    dmat = np.sqrt(np.maximum(np.einsum("ijk,ijk->ij", diff, diff), 0.0))
    d_1_to_2 = float(np.max(np.min(dmat, axis=1)))
    d_2_to_1 = float(np.max(np.min(dmat, axis=0)))
    return max(d_1_to_2, d_2_to_1)


def solve_persistence_distance(params: dict[str, Any]) -> dict[str, Any]:
    """Action 3: Exact bottleneck & 1-Wasserstein distances + triangle & stability checks."""
    internal_norm = _as_str(params.get("internal_norm"), "internal_norm", default="linf").lower()
    if internal_norm not in ("linf", "l1", "l2"):
        raise ValueError("Parameter 'internal_norm' must be 'linf', 'l1', or 'l2'")

    has_diagrams = params.get("diagram_1") is not None and params.get("diagram_2") is not None
    has_clouds = params.get("points_1") is not None and params.get("points_2") is not None
    if not has_diagrams and not has_clouds:
        raise ValueError("Provide either ('diagram_1', 'diagram_2') or ('points_1', 'points_2')")

    stability_report: dict[str, Any] | None = None
    if has_clouds:
        pts1_arr = _parse_point_cloud(params["points_1"], "points_1")
        pts2_arr = _parse_point_cloud(params["points_2"], "points_2")
        if pts1_arr.shape[1] != pts2_arr.shape[1]:
            raise ValueError(
                f"Point clouds must have matching ambient dimension ({pts1_arr.shape[1]} != {pts2_arr.shape[1]})"
            )
        dim_sel = _as_int(params.get("dim"), "dim", default=1, min_val=0, max_val=MAX_VR_DIM)
        max_dim = _as_int(
            params.get("max_dim"), "max_dim", default=dim_sel, min_val=dim_sel, max_val=MAX_VR_DIM
        )
        filtration_scale = _as_str(params.get("filtration_scale"), "filtration_scale", default="diameter").lower()
        if filtration_scale not in ("diameter", "radius"):
            raise ValueError("Parameter 'filtration_scale' must be 'diameter' or 'radius'")

        dm1 = _pairwise_euclidean(pts1_arr)
        dm2 = _pairwise_euclidean(pts2_arr)
        scale = 0.5 if filtration_scale == "radius" else 1.0
        full_r = max(
            float(np.max(dm1) * scale) if dm1.shape[0] > 1 else 0.0,
            float(np.max(dm2) * scale) if dm2.shape[0] > 1 else 0.0,
        )
        max_r = (
            full_r
            if params.get("max_radius") is None
            else _as_float(params["max_radius"], "max_radius", min_val=0.0, max_val=1e12)
        )
        vr1 = solve_vietoris_rips_persistence(
            {
                "distance_matrix": dm1.tolist(),
                "max_dim": max_dim,
                "max_radius": max_r,
                "filtration_scale": filtration_scale,
                "num_curve_steps": 5,
            }
        )
        vr2 = solve_vietoris_rips_persistence(
            {
                "distance_matrix": dm2.tolist(),
                "max_dim": max_dim,
                "max_radius": max_r,
                "filtration_scale": filtration_scale,
                "num_curve_steps": 5,
            }
        )
        d1_raw = vr1["diagrams_by_dim"][f"H{dim_sel}"]
        d2_raw = vr2["diagrams_by_dim"][f"H{dim_sel}"]
        d1_pts, d1_ess = _parse_persistence_diagram(d1_raw, "vr_diagram_1")
        d2_pts, d2_ess = _parse_persistence_diagram(d2_raw, "vr_diagram_2")

        d_hausdorff = _hausdorff_distance(pts1_arr, pts2_arr)
        # Upper bound on Gromov-Hausdorff distance:
        # d_GH(X, Y) <= d_H(X, Y) always; and if |X| == |Y|, also <= 0.5 * max |d_X - d_Y|
        gh_upper = d_hausdorff
        correspondence_distortion: float | None = None
        if dm1.shape[0] == dm2.shape[0]:
            correspondence_distortion = float(0.5 * np.max(np.abs(dm1 - dm2)))
            gh_upper = min(gh_upper, correspondence_distortion)
        stability_factor = 2.0 if filtration_scale == "diameter" else 1.0
        stability_bound = stability_factor * gh_upper
        stability_hausdorff_bound = stability_factor * d_hausdorff
        is_full_filtration = max_r >= full_r - 1e-12
    else:
        d1_pts, d1_ess = _parse_persistence_diagram(params["diagram_1"], "diagram_1")
        d2_pts, d2_ess = _parse_persistence_diagram(params["diagram_2"], "diagram_2")
        d_hausdorff = 0.0
        gh_upper = 0.0
        correspondence_distortion = None
        stability_bound = 0.0
        stability_hausdorff_bound = 0.0
        is_full_filtration = False

    bn = _exact_bottleneck_distance(d1_pts, d2_pts, d1_ess, d2_ess)
    w1 = _exact_wasserstein1_distance(d1_pts, d2_pts, d1_ess, d2_ess, internal_norm=internal_norm)

    # Verify d_B <= W_1 when internal_norm == "linf" and finite
    bottleneck_le_w1 = True
    if not bn["is_infinite"] and not w1["is_infinite"] and internal_norm == "linf":
        bottleneck_le_w1 = bn["distance"] <= w1["distance"] + 1e-11

    if has_clouds:
        bn_val = bn["distance"]
        stability_verified = bool(
            (not bn["is_infinite"])
            and (bn_val is not None)
            and (
                (not is_full_filtration)
                or (bn_val <= stability_bound + 1e-10 and bn_val <= stability_hausdorff_bound + 1e-10)
            )
        )
        stability_report = {
            "dim": dim_sel,
            "filtration_scale": filtration_scale,
            "full_filtration": is_full_filtration,
            "hausdorff_distance": float(d_hausdorff),
            "correspondence_gh_upper_bound": correspondence_distortion,
            "gromov_hausdorff_upper_bound": float(gh_upper),
            "stability_bound_gh": float(stability_bound),
            "stability_bound_hausdorff": float(stability_hausdorff_bound),
            "bottleneck_distance": bn_val,
            "stability_bound_satisfied": stability_verified,
        }

    # Optional triangle inequality check with diagram_3
    triangle_report: dict[str, Any] | None = None
    triangle_verified = True
    if params.get("diagram_3") is not None:
        d3_pts, d3_ess = _parse_persistence_diagram(params["diagram_3"], "diagram_3")
        bn_23 = _exact_bottleneck_distance(d2_pts, d3_pts, d2_ess, d3_ess)
        bn_13 = _exact_bottleneck_distance(d1_pts, d3_pts, d1_ess, d3_ess)
        w1_23 = _exact_wasserstein1_distance(d2_pts, d3_pts, d2_ess, d3_ess, internal_norm=internal_norm)
        w1_13 = _exact_wasserstein1_distance(d1_pts, d3_pts, d1_ess, d3_ess, internal_norm=internal_norm)

        bn_tri = True
        if not (bn["is_infinite"] or bn_23["is_infinite"] or bn_13["is_infinite"]):
            d12, d23, d13 = bn["distance"], bn_23["distance"], bn_13["distance"]
            tol = 1e-11 * max(1.0, d12, d23, d13)
            bn_tri = (d13 <= d12 + d23 + tol) and (d12 <= d13 + d23 + tol) and (d23 <= d12 + d13 + tol)

        w1_tri = True
        if not (w1["is_infinite"] or w1_23["is_infinite"] or w1_13["is_infinite"]):
            w12, w23, w13 = w1["distance"], w1_23["distance"], w1_13["distance"]
            tol = 1e-10 * max(1.0, w12, w23, w13)
            w1_tri = (w13 <= w12 + w23 + tol) and (w12 <= w13 + w23 + tol) and (w23 <= w12 + w13 + tol)

        triangle_verified = bool(bn_tri and w1_tri)
        triangle_report = {
            "bottleneck_d12": bn["distance"],
            "bottleneck_d23": bn_23["distance"],
            "bottleneck_d13": bn_13["distance"],
            "bottleneck_triangle_verified": bn_tri,
            "wasserstein1_d12": w1["distance"],
            "wasserstein1_d23": w1_23["distance"],
            "wasserstein1_d13": w1_13["distance"],
            "wasserstein1_triangle_verified": w1_tri,
        }

    verified = bool(
        bn["witness_verified"]
        and bn["tightness_verified"]
        and w1["strong_duality_verified"]
        and bottleneck_le_w1
        and triangle_verified
        and (stability_report is None or stability_report["stability_bound_satisfied"])
    )

    return {
        "ok": True,
        "action": "persistence_distance",
        "internal_norm": internal_norm,
        "diagram_1_counts": {"finite": len(d1_pts), "essential": len(d1_ess)},
        "diagram_2_counts": {"finite": len(d2_pts), "essential": len(d2_ess)},
        "bottleneck_distance": bn["distance"],
        "bottleneck_is_infinite": bn["is_infinite"],
        "bottleneck_detail": bn,
        "wasserstein1_distance": w1["distance"],
        "wasserstein1_is_infinite": w1["is_infinite"],
        "wasserstein1_detail": w1,
        "bottleneck_le_wasserstein1": bottleneck_le_w1,
        "triangle_inequality": triangle_report,
        "stability_verification": stability_report,
        "verified": verified,
    }


# ===========================================================================
# Action 4: Spectral Graph Theory (Laplacians, Cheeger, Kirchhoff, R_eff)
# ===========================================================================
def _parse_undirected_graph(
    params: dict[str, Any],
) -> tuple[int, np.ndarray, list[list[fractions.Fraction]], bool, list[tuple[int, int, float]]]:
    """Parse undirected weighted/unweighted graph from adjacency_matrix or edges.

    Returns (n, A_float, A_frac, all_integer_weights, edge_list).
    """
    has_adj = params.get("adjacency_matrix") is not None
    has_edges = params.get("edges") is not None

    if not has_adj and not has_edges and params.get("num_vertices") is None:
        raise ValueError("Provide either 'adjacency_matrix' or ('edges' / 'num_vertices')")

    if has_adj:
        raw_adj = params["adjacency_matrix"]
        if not isinstance(raw_adj, (list, tuple)) or len(raw_adj) == 0:
            raise ValueError("Parameter 'adjacency_matrix' must be a non-empty square matrix")
        n = len(raw_adj)
        if n > MAX_GRAPH_VERTICES:
            raise ValueError(f"Graph vertex count {n} exceeds cap {MAX_GRAPH_VERTICES}")
        A = np.zeros((n, n), dtype=np.float64)
        A_frac = [[fractions.Fraction(0)] * n for _ in range(n)]
        for i, row in enumerate(raw_adj):
            if not isinstance(row, (list, tuple)) or len(row) != n:
                raise ValueError(f"Row {i} of 'adjacency_matrix' must have length {n}")
            for j, val in enumerate(row):
                frac = _exact_fraction(val, f"adjacency_matrix[{i}][{j}]")
                if frac < 0:
                    raise ValueError(f"Negative edge weight at [{i}][{j}] is not allowed")
                if i == j and frac != 0:
                    raise ValueError(f"Self-loop detected at vertex {i}; graph must be simple")
                A_frac[i][j] = frac
                A[i, j] = float(frac)
        for i in range(n):
            for j in range(i + 1, n):
                if abs(float(A_frac[i][j] - A_frac[j][i])) > 1e-12:
                    raise ValueError(f"Adjacency matrix must be symmetric at ({i}, {j})")
                A_frac[j][i] = A_frac[i][j]
                A[j, i] = A[i, j]
    else:
        raw_edges = params.get("edges", [])
        if not isinstance(raw_edges, (list, tuple)):
            raise ValueError("Parameter 'edges' must be a list")
        if len(raw_edges) > MAX_GRAPH_VERTICES * (MAX_GRAPH_VERTICES - 1) // 2:
            raise ValueError("Too many edges for vertex cap")

        inferred_max_v = -1
        parsed_edges: list[tuple[int, int, fractions.Fraction]] = []
        seen_pairs: set[tuple[int, int]] = set()
        for idx, e in enumerate(raw_edges):
            if not isinstance(e, (list, tuple)) or len(e) not in (2, 3):
                raise ValueError(f"Edge {idx} must be [u, v] or [u, v, weight]")
            u = _as_int(e[0], f"edges[{idx}][0]", min_val=0, max_val=MAX_GRAPH_VERTICES - 1)
            v = _as_int(e[1], f"edges[{idx}][1]", min_val=0, max_val=MAX_GRAPH_VERTICES - 1)
            if u == v:
                raise ValueError(f"Self-loop edge ({u}, {u}) is not allowed")
            w = fractions.Fraction(1) if len(e) == 2 else _exact_fraction(e[2], f"edges[{idx}][2]")
            if w <= 0:
                raise ValueError(f"Edge weight at edges[{idx}] must be strictly positive")
            pair = (u, v) if u < v else (v, u)
            if pair in seen_pairs:
                raise ValueError(f"Duplicate undirected edge {pair} detected")
            seen_pairs.add(pair)
            inferred_max_v = max(inferred_max_v, u, v)
            parsed_edges.append((pair[0], pair[1], w))

        if params.get("num_vertices") is not None:
            n = _as_int(params["num_vertices"], "num_vertices", min_val=1, max_val=MAX_GRAPH_VERTICES)
            if inferred_max_v >= n:
                raise ValueError(f"Edge references vertex {inferred_max_v} >= num_vertices ({n})")
        else:
            if inferred_max_v < 0:
                raise ValueError("Provide 'num_vertices' for an edgeless graph")
            n = inferred_max_v + 1

        A = np.zeros((n, n), dtype=np.float64)
        A_frac = [[fractions.Fraction(0)] * n for _ in range(n)]
        for u, v, w in parsed_edges:
            A_frac[u][v] = w
            A_frac[v][u] = w
            fw = float(w)
            A[u, v] = fw
            A[v, u] = fw

    all_int = all(A_frac[i][j].denominator == 1 for i in range(n) for j in range(i + 1, n))
    edge_list = [
        (i, j, float(A[i, j])) for i in range(n) for j in range(i + 1, n) if A[i, j] > 0.0
    ]
    return n, A, A_frac, all_int, edge_list


def _cut_conductance(A: np.ndarray, deg: np.ndarray, total_vol: float, subset: list[int]) -> float:
    """Compute conductance phi(S) = w(dS) / min(vol(S), vol(V \\ S))."""
    if len(subset) == 0 or len(subset) == A.shape[0]:
        return math.inf
    mask = np.zeros(A.shape[0], dtype=bool)
    mask[subset] = True
    vol_s = float(np.sum(deg[mask]))
    vol_c = total_vol - vol_s
    denom = min(vol_s, vol_c)
    if denom <= 0.0:
        return 0.0
    cut_w = float(np.sum(A[np.ix_(mask, ~mask)]))
    return cut_w / denom


def _sweep_cut_along_vector(
    A: np.ndarray,
    deg: np.ndarray,
    total_vol: float,
    vec: np.ndarray,
) -> tuple[float, list[int]]:
    """Evaluate all n-1 prefix sweep cuts sorted by `vec` (and reverse order for ties)."""
    n = int(A.shape[0])
    best_h = math.inf
    best_s: list[int] = [0]

    for sign in (1.0, -1.0):
        order = sorted(range(n), key=lambda idx: (float(sign * vec[idx]), idx))
        in_s = np.zeros(n, dtype=bool)
        vol_s = 0.0
        cut_w = 0.0
        for k in range(n - 1):
            u = order[k]
            # Moving u from V\S into S changes cut weight by deg[u] - 2 * w(u, S)
            w_to_s = float(np.sum(A[u, in_s]))
            cut_w += float(deg[u]) - 2.0 * w_to_s
            if cut_w < 0.0 and cut_w > -1e-12:
                cut_w = 0.0
            in_s[u] = True
            vol_s += float(deg[u])
            vol_c = total_vol - vol_s
            denom = min(vol_s, vol_c)
            if denom > 1e-15:
                phi = cut_w / denom
                if phi < best_h - 1e-15:
                    best_h = phi
                    best_s = sorted(order[: k + 1])
    return float(best_h), best_s


def _exact_cheeger_bruteforce(
    A: np.ndarray,
    deg: np.ndarray,
    total_vol: float,
) -> tuple[float, list[int]]:
    """Exact minimum conductance h(G) over all 2^(n-1)-1 cuts for small graphs (n <= 16)."""
    n = int(A.shape[0])
    best_h = math.inf
    best_s: list[int] = [0]
    # Fix vertex 0 in S to avoid redundant complements
    for mask in range(1, 1 << (n - 1)):
        # S contains 0 plus all bit positions i where bit i-1 is set
        s_nodes = [0]
        for b in range(n - 1):
            if (mask >> b) & 1:
                s_nodes.append(b + 1)
        if len(s_nodes) == n:
            continue
        phi = _cut_conductance(A, deg, total_vol, s_nodes)
        if phi < best_h - 1e-15:
            best_h = phi
            best_s = s_nodes
    # Also check singleton {0}
    phi0 = _cut_conductance(A, deg, total_vol, [0])
    if phi0 < best_h - 1e-15:
        best_h = phi0
        best_s = [0]
    return float(best_h), best_s


def solve_spectral_graph_cheeger_kirchhoff(params: dict[str, Any]) -> dict[str, Any]:
    """Action 4: Laplacians, Fiedler sweep cut, Cheeger check, Kirchhoff trees & R_eff."""
    n, A, A_frac, all_int, edge_list = _parse_undirected_graph(params)
    compute_exact_cheeger = _as_bool(
        params.get("compute_exact_cheeger"), "compute_exact_cheeger", default=(n <= MAX_EXACT_CHEEGER_N)
    )

    deg = np.sum(A, axis=1)
    total_vol = float(np.sum(deg))
    L = np.diag(deg) - A
    L = 0.5 * (L + L.T)

    # Connected components via exact BFS
    visited = [False] * n
    components: list[list[int]] = []
    comp_id = [-1] * n
    for start in range(n):
        if visited[start]:
            continue
        c_idx = len(components)
        nodes: list[int] = []
        q = collections.deque([start])
        visited[start] = True
        while q:
            u = q.popleft()
            comp_id[u] = c_idx
            nodes.append(u)
            for v in range(n):
                if A[u, v] > 0.0 and not visited[v]:
                    visited[v] = True
                    q.append(v)
        nodes.sort()
        components.append(nodes)
    num_components = len(components)
    is_connected = num_components == 1

    # Combinatorial Laplacian eigendecomposition
    comb_evals, comb_evecs = np.linalg.eigh(L)
    comb_evals = np.where(np.abs(comb_evals) < 1e-12, 0.0, comb_evals)
    comb_evals = np.maximum(comb_evals, 0.0)
    algebraic_connectivity = float(comb_evals[1]) if n >= 2 else 0.0

    # Symmetric Normalized Laplacian L_sym = D^(-1/2) L D^(-1/2)
    inv_sqrt_d = np.where(deg > 0.0, 1.0 / np.sqrt(np.maximum(deg, 1e-300)), 0.0)
    L_norm = (inv_sqrt_d[:, None] * L) * inv_sqrt_d[None, :]
    L_norm = 0.5 * (L_norm + L_norm.T)
    norm_evals, norm_evecs = np.linalg.eigh(L_norm)
    norm_evals = np.where(np.abs(norm_evals) < 1e-12, 0.0, norm_evals)
    norm_evals = np.clip(norm_evals, 0.0, 2.0)

    lambda_2_norm = float(norm_evals[1]) if n >= 2 else 0.0

    # Fiedler vector & Cheeger sweep cut
    exact_cheeger_val: float | None = None
    exact_cheeger_cut: list[int] | None = None
    if n == 1:
        fiedler_vec = [0.0]
        sweep_h = 0.0
        sweep_cut = [0]
        cheeger_lower = 0.0
        cheeger_upper = 0.0
        cheeger_verified = True
    elif not is_connected or total_vol == 0.0:
        # Disconnected graph: lambda_2 = 0, h(G) = 0 achieved by first component
        fiedler_vec = [float(x) for x in (inv_sqrt_d * norm_evecs[:, 1])]
        sweep_h = 0.0
        sweep_cut = components[0]
        if compute_exact_cheeger and n <= MAX_EXACT_CHEEGER_N:
            exact_cheeger_val = 0.0
            exact_cheeger_cut = components[0]
        cheeger_lower = 0.5 * lambda_2_norm
        cheeger_upper = math.sqrt(2.0 * lambda_2_norm)
        cheeger_verified = abs(lambda_2_norm) < 1e-10 and abs(sweep_h) < 1e-12
    else:
        # Sweep all eigenvectors in the lambda_2 eigenspace (handles spectral multiplicity!)
        best_h = math.inf
        best_cut = [0]
        best_f = inv_sqrt_d * norm_evecs[:, 1]
        for k in range(1, n):
            if norm_evals[k] <= lambda_2_norm + 1e-8:
                f_k = inv_sqrt_d * norm_evecs[:, k]
                h_k, cut_k = _sweep_cut_along_vector(A, deg, total_vol, f_k)
                if h_k < best_h - 1e-15:
                    best_h = h_k
                    best_cut = cut_k
                    best_f = f_k
        # Normalize Fiedler vector deterministically (first nonzero entry positive)
        f_norm = float(np.linalg.norm(best_f))
        if f_norm > 0.0:
            best_f = best_f / f_norm
            for x in best_f:
                if abs(x) > 1e-12:
                    if x < 0.0:
                        best_f = -best_f
                    break
        fiedler_vec = [float(x) for x in best_f]
        sweep_h = float(best_h)
        sweep_cut = best_cut

        if compute_exact_cheeger and n <= MAX_EXACT_CHEEGER_N:
            exact_cheeger_val, exact_cheeger_cut = _exact_cheeger_bruteforce(A, deg, total_vol)

        cheeger_lower = 0.5 * lambda_2_norm
        cheeger_upper = math.sqrt(2.0 * lambda_2_norm)
        tol = 1e-9
        h_for_check = exact_cheeger_val if exact_cheeger_val is not None else sweep_h
        cheeger_verified = bool(
            (cheeger_lower - tol <= h_for_check <= cheeger_upper + tol)
            and (cheeger_lower - tol <= sweep_h <= cheeger_upper + tol)
            and (exact_cheeger_val is None or exact_cheeger_val <= sweep_h + tol)
        )

    # Exact Kirchhoff Matrix-Tree spanning-tree count via exact Bareiss / Fraction determinant
    spanning_trees_float: float | None
    if n == 1:
        spanning_trees_exact: int | fractions.Fraction = 1
        spanning_trees_float = 1.0
        kirchhoff_spectral_check = True
    elif not is_connected:
        spanning_trees_exact = 0
        spanning_trees_float = 0.0
        kirchhoff_spectral_check = True
    else:
        # Build exact (n-1) x (n-1) cofactor L^(0,0)
        if all_int:
            L_cof_int = [[0] * (n - 1) for _ in range(n - 1)]
            for i in range(1, n):
                deg_i = sum(int(A_frac[i][j]) for j in range(n))
                for j in range(1, n):
                    if i == j:
                        L_cof_int[i - 1][j - 1] = deg_i
                    else:
                        L_cof_int[i - 1][j - 1] = -int(A_frac[i][j])
            spanning_trees_exact = _exact_bareiss_det_int(L_cof_int)
            spanning_trees_float = (
                float(spanning_trees_exact) if spanning_trees_exact.bit_length() <= 1000 else None
            )
        else:
            L_cof_frac = [[fractions.Fraction(0)] * (n - 1) for _ in range(n - 1)]
            for i in range(1, n):
                deg_i_f = sum(A_frac[i][j] for j in range(n))
                for j in range(1, n):
                    if i == j:
                        L_cof_frac[i - 1][j - 1] = deg_i_f
                    else:
                        L_cof_frac[i - 1][j - 1] = -A_frac[i][j]
            spanning_trees_exact = _exact_fraction_det(L_cof_frac)
            spanning_trees_float = float(spanning_trees_exact)

        # Cross-check against spectral product (1/n) * prod_{i=1}^{n-1} mu_i in log-space
        log_spec_trees = float(np.sum(np.log(comb_evals[1:])) - math.log(float(n)))
        if isinstance(spanning_trees_exact, int):
            log_exact = math.log(spanning_trees_exact) if spanning_trees_exact > 0 else -1e9
        else:
            log_exact = math.log(float(spanning_trees_exact)) if spanning_trees_exact > 0 else -1e9
        kirchhoff_spectral_check = abs(log_spec_trees - log_exact) <= 1e-7 * max(1.0, abs(log_exact))

    # Moore-Penrose pseudoinverse L^+ and Effective Resistance Matrix R_eff
    nz_tol = 1e-10 * max(1.0, float(comb_evals[-1]) if n > 0 else 1.0)
    inv_evals = np.where(comb_evals > nz_tol, 1.0 / np.where(comb_evals > nz_tol, comb_evals, 1.0), 0.0)
    L_pinv = (comb_evecs * inv_evals[None, :]) @ comb_evecs.T
    L_pinv = 0.5 * (L_pinv + L_pinv.T)

    # Verify Moore-Penrose axioms directly
    mp_res_1 = float(np.linalg.norm(L @ L_pinv @ L - L, ord="fro"))
    mp_res_2 = float(np.linalg.norm(L_pinv @ L @ L_pinv - L_pinv, ord="fro"))
    mp_scale = max(1.0, float(np.linalg.norm(L, ord="fro")), float(np.linalg.norm(L_pinv, ord="fro")))
    moore_penrose_verified = (mp_res_1 <= 1e-9 * mp_scale) and (mp_res_2 <= 1e-9 * mp_scale)

    # Effective resistance matrix: R_eff[i][j] = L^+_{ii} + L^+_{jj} - 2 L^+_{ij} within same component
    r_eff_mat: list[list[float | None]] = []
    for i in range(n):
        row_r: list[float | None] = []
        for j in range(n):
            if i == j:
                row_r.append(0.0)
            elif comp_id[i] != comp_id[j]:
                row_r.append(None)
            else:
                val = float(L_pinv[i, i] + L_pinv[j, j] - 2.0 * L_pinv[i, j])
                row_r.append(max(0.0, val))
        r_eff_mat.append(row_r)

    # Foster's First Theorem: sum_{(u,v) in E} w_{uv} R_eff(u, v) == n - num_components
    foster_sum = 0.0
    for u, v, w in edge_list:
        r_uv = r_eff_mat[u][v]
        if r_uv is not None:
            foster_sum += w * r_uv
    expected_foster = float(n - num_components)
    foster_verified = abs(foster_sum - expected_foster) <= 1e-8 * max(1.0, expected_foster)

    # Kirchhoff index (connected graphs): sum_{i<j} R_eff(i,j) == n * tr(L^+)
    kirchhoff_index: float | None = None
    kirchhoff_index_verified = True
    if is_connected:
        kf_pairs = sum(
            float(r_eff_mat[i][j])
            for i in range(n)
            for j in range(i + 1, n)
            if r_eff_mat[i][j] is not None
        )
        kf_trace = float(n * np.trace(L_pinv))
        kirchhoff_index = kf_pairs
        kirchhoff_index_verified = abs(kf_pairs - kf_trace) <= 1e-8 * max(1.0, kf_trace)

    # Spectral zero-multiplicity vs BFS component count
    zero_mult_comb = int(np.sum(comb_evals <= nz_tol))
    components_spectral_verified = zero_mult_comb == num_components

    verified = bool(
        cheeger_verified
        and kirchhoff_spectral_check
        and moore_penrose_verified
        and foster_verified
        and kirchhoff_index_verified
        and components_spectral_verified
    )

    spanning_trees_str = str(spanning_trees_exact)
    spanning_trees_json: Any = spanning_trees_exact
    if isinstance(spanning_trees_exact, int) and spanning_trees_exact.bit_length() > MAX_SAFE_INT_BITS:
        spanning_trees_json = spanning_trees_str

    return {
        "ok": True,
        "action": "spectral_graph_cheeger_kirchhoff",
        "num_vertices": n,
        "num_edges": len(edge_list),
        "num_connected_components": num_components,
        "is_connected": is_connected,
        "degrees": [float(d) for d in deg],
        "total_volume": float(total_vol),
        "combinatorial_eigenvalues": [float(x) for x in comb_evals],
        "normalized_eigenvalues": [float(x) for x in norm_evals],
        "algebraic_connectivity": float(algebraic_connectivity),
        "normalized_fiedler_lambda2": float(lambda_2_norm),
        "fiedler_vector": fiedler_vec,
        "cheeger_sweep_conductance": float(sweep_h),
        "cheeger_sweep_cut": sweep_cut,
        "cheeger_exact_conductance": exact_cheeger_val,
        "cheeger_exact_cut": exact_cheeger_cut,
        "cheeger_lower_bound": float(cheeger_lower),
        "cheeger_upper_bound": float(cheeger_upper),
        "cheeger_inequality_verified": cheeger_verified,
        "spanning_tree_count": spanning_trees_json,
        "spanning_tree_count_str": spanning_trees_str,
        "spanning_tree_count_float": spanning_trees_float,
        "kirchhoff_spectral_cross_check": kirchhoff_spectral_check,
        "laplacian_pseudoinverse": [[float(x) for x in row] for row in L_pinv],
        "moore_penrose_residuals": {"L_Lp_L": mp_res_1, "Lp_L_Lp": mp_res_2},
        "moore_penrose_verified": moore_penrose_verified,
        "effective_resistance_matrix": r_eff_mat,
        "foster_theorem_sum": float(foster_sum),
        "foster_theorem_expected": expected_foster,
        "foster_theorem_verified": foster_verified,
        "kirchhoff_index": kirchhoff_index,
        "kirchhoff_index_verified": kirchhoff_index_verified,
        "verified": verified,
    }


# ===========================================================================
# Action 5: Discrete Morse Acyclic Gradient Matching & Mayer-Vietoris
# ===========================================================================
def _greedy_discrete_morse_matching(parsed: dict[str, Any]) -> dict[str, Any]:
    """Build a provably acyclic discrete Morse gradient field via collapse + coreduction.

    1. Elementary free-face collapses peel simplices from top-down (forming ordered
       set R where all Hasse edges between R and remaining complex go R -> rem).
    2. Elementary free-coface coreductions peel simplices bottom-up (forming ordered
       set L where all Hasse edges between rem and L go rem -> L).
    3. When neither exists, pick the lowest-dimensional remaining simplex (with
       fewest cofaces) as a critical simplex and place it in L to trigger new
       coreductions!
    4. Explicitly verify DAG acyclicity on the ENTIRE modified Hasse diagram via
       Kahn's topological sort algorithm!
    """
    vertex_labels = parsed["vertex_labels"]
    sbd = parsed["simplices_by_dim"]
    max_dim = parsed["max_dim"]
    report_max_dim = max(2, max_dim)

    # Assign unique integer IDs 0..M-1 to every simplex across all dimensions
    all_simplices: list[tuple[int, ...]] = []
    simplex_dim: list[int] = []
    simplex_to_gid: dict[tuple[int, ...], int] = {}
    for k in range(max_dim + 1):
        for s in sbd[k]:
            gid = len(all_simplices)
            all_simplices.append(s)
            simplex_dim.append(k)
            simplex_to_gid[s] = gid

    m_total = len(all_simplices)
    faces_of: list[list[int]] = [[] for _ in range(m_total)]
    cofaces_of: list[list[int]] = [[] for _ in range(m_total)]
    for gid, sigma in enumerate(all_simplices):
        k = simplex_dim[gid]
        if k > 0:
            for drop in range(k + 1):
                face = sigma[:drop] + sigma[drop + 1 :]
                fgid = simplex_to_gid[face]
                faces_of[gid].append(fgid)
                cofaces_of[fgid].append(gid)

    rem = set(range(m_total))
    rem_face_cnt = [len(faces_of[i]) for i in range(m_total)]
    rem_coface_cnt = [len(cofaces_of[i]) for i in range(m_total)]

    pairs: list[tuple[int, int]] = []  # (alpha^(p), beta^(p+1))
    critical_gids: list[int] = []

    def _remove_gid(u: int) -> None:
        rem.remove(u)
        for f in faces_of[u]:
            if f in rem:
                rem_coface_cnt[f] -= 1
        for c in cofaces_of[u]:
            if c in rem:
                rem_face_cnt[c] -= 1

    # Priority queues / worklists for deterministic O(M) collapse & coreduction
    collapse_q: collections.deque[int] = collections.deque(
        i for i in range(m_total) if rem_coface_cnt[i] == 1
    )
    coreduct_q: collections.deque[int] = collections.deque(
        i for i in range(m_total) if rem_face_cnt[i] == 1
    )

    def _enqueue_neighbors(u: int) -> None:
        for f in faces_of[u]:
            if f in rem and rem_coface_cnt[f] == 1:
                collapse_q.append(f)
        for c in cofaces_of[u]:
            if c in rem and rem_face_cnt[c] == 1:
                coreduct_q.append(c)

    while rem:
        progressed = False

        # Step 1: Drain all free-coface coreductions (bottom-up into L)
        while coreduct_q:
            beta = coreduct_q.popleft()
            if beta not in rem or rem_face_cnt[beta] != 1:
                continue
            alpha = next(f for f in faces_of[beta] if f in rem)
            pairs.append((alpha, beta))
            _remove_gid(beta)
            _remove_gid(alpha)
            _enqueue_neighbors(beta)
            _enqueue_neighbors(alpha)
            progressed = True

        if progressed:
            continue

        # Step 2: Drain free-face collapses (top-down into R)
        while collapse_q:
            alpha = collapse_q.popleft()
            if alpha not in rem or rem_coface_cnt[alpha] != 1:
                continue
            beta = next(c for c in cofaces_of[alpha] if c in rem)
            pairs.append((alpha, beta))
            _remove_gid(alpha)
            _remove_gid(beta)
            _enqueue_neighbors(alpha)
            _enqueue_neighbors(beta)
            progressed = True
            # After a collapse, check if new coreductions opened
            if coreduct_q:
                break

        if progressed:
            continue

        # Step 3: No free pairs remain -> declare a deterministic lowest-dim simplex critical
        # Prefer smallest dimension, then smallest remaining face count, then smallest GID
        crit = min(rem, key=lambda g: (simplex_dim[g], rem_face_cnt[g], g))
        critical_gids.append(crit)
        _remove_gid(crit)
        _enqueue_neighbors(crit)

    # Explicit DAG acyclicity verification on the FULL modified Hasse diagram!
    # Unpaired relation (face f of coface c): directed edge c -> f
    # Paired relation (alpha, beta) in V: reversed directed edge alpha -> beta
    pair_map_alpha_to_beta = {a: b for a, b in pairs}
    pair_set = set(pairs)
    adj_hasse: list[list[int]] = [[] for _ in range(m_total)]
    in_deg = [0] * m_total

    for c in range(m_total):
        for f in faces_of[c]:
            if (f, c) in pair_set:
                adj_hasse[f].append(c)
                in_deg[c] += 1
            else:
                adj_hasse[c].append(f)
                in_deg[f] += 1

    # Kahn's topological sort checks acyclicity in O(V + E)
    q_topo = collections.deque(i for i in range(m_total) if in_deg[i] == 0)
    visited_cnt = 0
    while q_topo:
        u = q_topo.popleft()
        visited_cnt += 1
        for nb in adj_hasse[u]:
            in_deg[nb] -= 1
            if in_deg[nb] == 0:
                q_topo.append(nb)
    is_acyclic_verified = visited_cnt == m_total

    # Verify matching validity (every simplex appears in at most one pair, criticals disjoint)
    paired_nodes: set[int] = set()
    matching_valid = True
    for a, b in pairs:
        if a in paired_nodes or b in paired_nodes or simplex_dim[b] != simplex_dim[a] + 1:
            matching_valid = False
        if a not in faces_of[b]:
            matching_valid = False
        paired_nodes.add(a)
        paired_nodes.add(b)
    if len(paired_nodes) + len(critical_gids) != m_total or (paired_nodes & set(critical_gids)):
        matching_valid = False

    # Critical simplex counts c_0, c_1, c_2, ...
    crit_counts = [0] * (report_max_dim + 1)
    crit_by_dim: dict[str, list[list[Any]]] = {f"dim_{k}": [] for k in range(report_max_dim + 1)}
    for g in sorted(critical_gids):
        k = simplex_dim[g]
        crit_counts[k] += 1
        crit_by_dim[f"dim_{k}"].append([vertex_labels[vi] for vi in all_simplices[g]])

    # Exact homology for Morse inequalities verification (both Q and GF(2))
    hom = _compute_complex_homology(parsed, compute_snf=False, compute_generators=False)
    betti_q = hom["betti_numbers_rational"]
    betti_gf2 = hom["betti_numbers_gf2"]
    if len(betti_q) < len(crit_counts):
        betti_q = betti_q + [0] * (len(crit_counts) - len(betti_q))
    if len(betti_gf2) < len(crit_counts):
        betti_gf2 = betti_gf2 + [0] * (len(crit_counts) - len(betti_gf2))

    def _check_morse_inequalities(c_vec: list[int], b_vec: list[int]) -> dict[str, Any]:
        weak_ok = all(c_vec[k] >= b_vec[k] for k in range(len(c_vec)))
        strong_margins: list[int] = []
        for k in range(len(c_vec)):
            lhs = sum(((-1) ** (k - j)) * c_vec[j] for j in range(k + 1))
            rhs = sum(((-1) ** (k - j)) * b_vec[j] for j in range(k + 1))
            strong_margins.append(int(lhs - rhs))
        strong_ok = all(m >= 0 for m in strong_margins)
        chi_c = sum(((-1) ** k) * c_vec[k] for k in range(len(c_vec)))
        chi_b = sum(((-1) ** k) * b_vec[k] for k in range(len(b_vec)))
        euler_ok = chi_c == chi_b
        return {
            "weak_morse_verified": weak_ok,
            "strong_morse_verified": strong_ok,
            "strong_morse_margins": strong_margins,
            "euler_equality_verified": euler_ok,
            "is_perfect_morse": (c_vec == b_vec),
        }

    morse_q = _check_morse_inequalities(crit_counts, betti_q)
    morse_gf2 = _check_morse_inequalities(crit_counts, betti_gf2)

    formatted_pairs = [
        [
            [vertex_labels[vi] for vi in all_simplices[a]],
            [vertex_labels[vi] for vi in all_simplices[b]],
        ]
        for a, b in pairs[:256]
    ]

    return {
        "total_simplices": m_total,
        "num_gradient_pairs": len(pairs),
        "num_critical_simplices": len(critical_gids),
        "critical_counts": crit_counts[:3] if max_dim <= 2 else crit_counts,
        "critical_counts_0_1_2": crit_counts[:3],
        "critical_simplices_by_dim": crit_by_dim,
        "gradient_pairs_preview": formatted_pairs,
        "gradient_pairs_truncated": len(pairs) > 256,
        "matching_valid": matching_valid,
        "is_acyclic_verified": is_acyclic_verified,
        "betti_numbers_rational": betti_q[:3] if max_dim <= 2 else betti_q,
        "betti_numbers_gf2": betti_gf2[:3] if max_dim <= 2 else betti_gf2,
        "euler_characteristic": int(hom["euler_characteristic"]),
        "morse_inequalities_rational": morse_q,
        "morse_inequalities_gf2": morse_gf2,
        "weak_morse_verified": bool(morse_q["weak_morse_verified"] and morse_gf2["weak_morse_verified"]),
        "strong_morse_verified": bool(morse_q["strong_morse_verified"] and morse_gf2["strong_morse_verified"]),
        "morse_euler_verified": bool(morse_q["euler_equality_verified"] and morse_gf2["euler_equality_verified"]),
        "verified": bool(
            matching_valid
            and is_acyclic_verified
            and morse_q["weak_morse_verified"]
            and morse_q["strong_morse_verified"]
            and morse_q["euler_equality_verified"]
            and morse_gf2["weak_morse_verified"]
            and morse_gf2["strong_morse_verified"]
            and morse_gf2["euler_equality_verified"]
        ),
    }


def _parsed_to_labeled_simplex_set(parsed: dict[str, Any]) -> set[tuple[Any, ...]]:
    labels = parsed["vertex_labels"]
    out: set[tuple[Any, ...]] = set()
    for s_list in parsed["simplices_by_dim"]:
        for s in s_list:
            out.add(tuple(labels[i] for i in s))
    return out


def _simplex_set_to_spec(simplex_set: set[tuple[Any, ...]]) -> dict[str, Any]:
    verts = sorted({v for s in simplex_set for v in s}, key=_canonical_vertex_key)
    simps = [list(s) for s in sorted(simplex_set, key=lambda s: (len(s), tuple(_canonical_vertex_key(v) for v in s)))]
    return {"vertices": verts, "simplices": simps}


def _compute_mayer_vietoris(
    parsed_a: dict[str, Any],
    parsed_b: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compute exact Mayer-Vietoris Euler check & long exact sequence bounds for (A, B)."""
    set_a = _parsed_to_labeled_simplex_set(parsed_a)
    set_b = _parsed_to_labeled_simplex_set(parsed_b)
    set_union = set_a | set_b
    set_inter = set_a & set_b

    parsed_union = _parse_simplicial_complex(_simplex_set_to_spec(set_union), auto_close_faces=True)
    parsed_inter = _parse_simplicial_complex(_simplex_set_to_spec(set_inter), auto_close_faces=True)

    hom_a = _compute_complex_homology(parsed_a, compute_snf=False, compute_generators=False)
    hom_b = _compute_complex_homology(parsed_b, compute_snf=False, compute_generators=False)
    hom_u = _compute_complex_homology(parsed_union, compute_snf=False, compute_generators=False)
    hom_i = _compute_complex_homology(parsed_inter, compute_snf=False, compute_generators=False)

    chi_a = int(hom_a["euler_characteristic"])
    chi_b = int(hom_b["euler_characteristic"])
    chi_u = int(hom_u["euler_characteristic"])
    chi_i = int(hom_i["euler_characteristic"])
    euler_mv_ok = chi_u == (chi_a + chi_b - chi_i)

    # Verify exact sequence alternating dimension inequalities for Q and GF(2):
    # Exact sequence: ... -> H_k(A cap B) -> H_k(A)+H_k(B) -> H_k(A U B) -> H_{k-1}(A cap B) -> ... -> H_0(A U B) -> 0
    def _verify_mv_les(b_a: list[int], b_b: list[int], b_u: list[int], b_i: list[int]) -> bool:
        d_len = max(len(b_a), len(b_b), len(b_u), len(b_i))
        ba = b_a + [0] * (d_len - len(b_a))
        bb = b_b + [0] * (d_len - len(b_b))
        bu = b_u + [0] * (d_len - len(b_u))
        bi = b_i + [0] * (d_len - len(b_i))
        # Build sequence of vector space dimensions from right to left (index 0 is H_0(A U B))
        seq: list[int] = []
        for k in range(d_len):
            seq.append(bu[k])
            seq.append(ba[k] + bb[k])
            seq.append(bi[k])
        # For any exact sequence ... -> V_2 -> V_1 -> V_0 -> 0:
        # alternating sum sum_{r=0}^{m} (-1)^(m-r) dim(V_r) == dim(im(V_{m+1} -> V_m)) >= 0
        # Wait: let's check index parity:
        # m=0: dim(V_0) >= 0
        # m=1: dim(V_1) - dim(V_0) = dim(ker(V_1->V_0)) >= 0  (since V_1 -> V_0 is surjective!)
        # m=2: dim(V_2) - dim(V_1) + dim(V_0) >= 0
        alt = 0
        for dim_v in seq:
            alt = dim_v - alt
            if alt < 0:
                return False
        return alt == 0

    les_q_ok = _verify_mv_les(
        hom_a["betti_numbers_rational"],
        hom_b["betti_numbers_rational"],
        hom_u["betti_numbers_rational"],
        hom_i["betti_numbers_rational"],
    )
    les_gf2_ok = _verify_mv_les(
        hom_a["betti_numbers_gf2"],
        hom_b["betti_numbers_gf2"],
        hom_u["betti_numbers_gf2"],
        hom_i["betti_numbers_gf2"],
    )

    mv_report = {
        "chi_A": chi_a,
        "chi_B": chi_b,
        "chi_A_union_B": chi_u,
        "chi_A_inter_B": chi_i,
        "chi_A_plus_B_minus_inter": int(chi_a + chi_b - chi_i),
        "euler_identity_verified": euler_mv_ok,
        "betti_A_rational": hom_a["betti_numbers_rational"],
        "betti_B_rational": hom_b["betti_numbers_rational"],
        "betti_union_rational": hom_u["betti_numbers_rational"],
        "betti_inter_rational": hom_i["betti_numbers_rational"],
        "betti_union_gf2": hom_u["betti_numbers_gf2"],
        "f_vector_A": hom_a["f_vector"],
        "f_vector_B": hom_b["f_vector"],
        "f_vector_union": hom_u["f_vector"],
        "f_vector_inter": hom_i["f_vector"],
        "les_exactness_bounds_rational_verified": les_q_ok,
        "les_exactness_bounds_gf2_verified": les_gf2_ok,
        "verified": bool(euler_mv_ok and les_q_ok and les_gf2_ok),
    }
    return mv_report, parsed_union


def _canonical_closed_cover(parsed: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build a canonical non-trivial closed cover (A, B) with A U B = K from maximal simplices."""
    labels = parsed["vertex_labels"]
    sbd = parsed["simplices_by_dim"]
    all_s: set[tuple[int, ...]] = set()
    for s_list in sbd:
        all_s.update(s_list)
    # Find maximal simplices (no proper coface in K)
    non_max: set[tuple[int, ...]] = set()
    for s in all_s:
        if len(s) > 1:
            for drop in range(len(s)):
                non_max.add(s[:drop] + s[drop + 1 :])
    maximal = sorted(all_s - non_max, key=lambda s: (len(s), s))
    if len(maximal) <= 1:
        spec_full = _simplex_set_to_spec({tuple(labels[i] for i in s) for s in all_s})
        p_full = _parse_simplicial_complex(spec_full, auto_close_faces=True)
        return p_full, p_full
    mid = len(maximal) // 2
    max_a = [tuple(labels[i] for i in s) for s in maximal[:mid]]
    max_b = [tuple(labels[i] for i in s) for s in maximal[mid:]]
    p_a = _parse_simplicial_complex({"simplices": [list(s) for s in max_a]}, auto_close_faces=True)
    p_b = _parse_simplicial_complex({"simplices": [list(s) for s in max_b]}, auto_close_faces=True)
    return p_a, p_b


def solve_discrete_morse_and_mayer_vietoris(params: dict[str, Any]) -> dict[str, Any]:
    """Action 5: Exact Mayer-Vietoris Euler/LES check + greedy discrete Morse matching."""
    auto_close = _as_bool(params.get("auto_close_faces"), "auto_close_faces", default=True)
    has_sub_a = params.get("subcomplex_a") is not None
    has_sub_b = params.get("subcomplex_b") is not None
    if has_sub_a != has_sub_b:
        raise ValueError("Provide both 'subcomplex_a' and 'subcomplex_b' for Mayer-Vietoris")

    has_explicit_complex = (
        isinstance(params.get("complex"), dict)
        or any(params.get(k) is not None for k in ("vertices", "num_vertices", "edges", "triangles", "faces", "tetrahedra", "tets", "simplices"))
    )

    if not has_sub_a and not has_explicit_complex:
        raise ValueError("Provide either ('subcomplex_a', 'subcomplex_b') or a simplicial complex")

    if has_sub_a and has_sub_b:
        parsed_a = _parse_simplicial_complex(params["subcomplex_a"], auto_close_faces=auto_close)
        parsed_b = _parse_simplicial_complex(params["subcomplex_b"], auto_close_faces=auto_close)
        mv_report, parsed_union = _compute_mayer_vietoris(parsed_a, parsed_b)
        mv_source = "user_provided"
        if has_explicit_complex:
            spec = params["complex"] if isinstance(params.get("complex"), dict) else params
            parsed_morse = _parse_simplicial_complex(spec, auto_close_faces=auto_close)
        else:
            parsed_morse = parsed_union
    else:
        spec = params["complex"] if isinstance(params.get("complex"), dict) else params
        parsed_morse = _parse_simplicial_complex(spec, auto_close_faces=auto_close)
        parsed_a, parsed_b = _canonical_closed_cover(parsed_morse)
        mv_report, _ = _compute_mayer_vietoris(parsed_a, parsed_b)
        mv_source = "canonical_cover"

    morse_report = _greedy_discrete_morse_matching(parsed_morse)
    verified = bool(mv_report["verified"] and morse_report["verified"])

    return {
        "ok": True,
        "action": "discrete_morse_and_mayer_vietoris",
        "mayer_vietoris_source": mv_source,
        "mayer_vietoris": mv_report,
        "discrete_morse": morse_report,
        "verified": verified,
    }


# ===========================================================================
# Action 6: End-to-End Topological Data Summary & Feature Detection
# ===========================================================================
def _generate_preset_point_cloud(
    preset: str,
    n_points: int,
    noise_std: float,
    seed: int,
) -> np.ndarray:
    """Deterministic seeded canonical manifold point-cloud presets for TDA."""
    rng = np.random.default_rng(seed)
    p = preset.lower()

    if p == "circle":
        theta = np.linspace(0.0, 2.0 * math.pi, n_points, endpoint=False)
        pts = np.column_stack([np.cos(theta), np.sin(theta)])
    elif p == "figure8":
        n1 = n_points // 2
        n2 = n_points - n1
        # Two circles of radius 1 centered at (-1, 0) and (+1, 0) touching at (0, 0)
        t1 = np.linspace(0.0, 2.0 * math.pi, n1, endpoint=False)
        t2 = np.linspace(0.0, 2.0 * math.pi, n2, endpoint=False)
        c1 = np.column_stack([-1.0 + np.cos(t1), np.sin(t1)])
        c2 = np.column_stack([1.0 - np.cos(t2), np.sin(t2)])
        pts = np.vstack([c1, c2])
    elif p == "torus":
        # Uniform-density staggered sampling on an R^3 torus (R=1.6, r=0.8)
        R_maj, r_min = 1.6, 0.8
        # Choose latitude ring count nv so total points matches n_points closely
        nv = max(5, min(10, int(round(math.sqrt(n_points / 2.0)))))
        target_step = 2.0 * math.pi * r_min / nv
        rows = []
        for j in range(nv):
            v = 2.0 * math.pi * j / nv
            ring_r = R_maj + r_min * math.cos(v)
            nu_j = max(nv, int(round(2.0 * math.pi * ring_r / target_step)))
            shift = (math.pi / nu_j) if (j % 2 == 1) else 0.0
            for i in range(nu_j):
                u = 2.0 * math.pi * i / nu_j + shift
                rows.append([ring_r * math.cos(u), ring_r * math.sin(u), r_min * math.sin(v)])
        if len(rows) > MAX_POINTS:
            # Deterministically subsample evenly if nv produced > MAX_POINTS
            idx = np.linspace(0, len(rows) - 1, min(n_points, MAX_POINTS), dtype=int)
            rows = [rows[int(k)] for k in idx]
        pts = np.asarray(rows, dtype=np.float64)
    elif p == "clifford_torus":
        # Isometric flat Clifford torus S^1 x S^1 in R^4 with staggered triangular lattice
        side = max(4, min(10, int(round(math.sqrt(n_points)))))
        rows = []
        for j in range(side):
            v = 2.0 * math.pi * j / side
            shift = (math.pi / side) if (j % 2 == 1) else 0.0
            for i in range(side):
                u = 2.0 * math.pi * i / side + shift
                rows.append([math.cos(u), math.sin(u), math.cos(v), math.sin(v)])
        pts = np.asarray(rows, dtype=np.float64)
    elif p == "sphere":
        # Fibonacci sphere on S^2 in R^3
        idx = np.arange(n_points, dtype=np.float64)
        phi = math.pi * (3.0 - math.sqrt(5.0))
        y = 1.0 - (idx + 0.5) * (2.0 / n_points)
        rad = np.sqrt(np.maximum(0.0, 1.0 - y * y))
        theta = phi * idx
        pts = np.column_stack([np.cos(theta) * rad, y, np.sin(theta) * rad])
    elif p == "clusters":
        # 3 well-separated tight clusters in R^2
        centers = np.array([[0.0, 0.0], [4.0, 0.0], [2.0, 3.5]], dtype=np.float64)
        rows = []
        for i in range(n_points):
            c = centers[i % 3]
            jitter = rng.normal(0.0, 0.12, size=2)
            rows.append(c + jitter)
        pts = np.asarray(rows, dtype=np.float64)
    else:
        raise ValueError(
            f"Unknown preset '{preset}'; expected one of: circle, figure8, torus, clifford_torus, sphere, clusters"
        )

    if noise_std > 0.0:
        pts = pts + rng.normal(0.0, noise_std, size=pts.shape)
    return pts


def _count_vr_simplices_fast(
    dm: np.ndarray,
    max_dim: int,
    radius: float,
    filtration_scale: str,
    cap: int,
) -> int:
    """Count VR simplices up to dim max_dim + 1 within radius, returning cap+1 early if exceeded."""
    n = int(dm.shape[0])
    build_dim = max_dim + 1
    scale = 0.5 if filtration_scale == "radius" else 1.0
    sdm = dm * scale
    fwd_nbrs: list[list[int]] = [[] for _ in range(n)]
    fwd_sets: list[set[int]] = [set() for _ in range(n)]
    for i in range(n):
        row = sdm[i]
        for j in range(i + 1, n):
            if float(row[j]) <= radius + 1e-12:
                fwd_nbrs[i].append(j)
                fwd_sets[i].add(j)

    total = n
    if total > cap:
        return cap + 1

    def _dfs(dim: int, cands: list[int]) -> bool:
        nonlocal total
        if dim == build_dim:
            return True
        for idx_c, v in enumerate(cands):
            total += 1
            if total > cap:
                return False
            if dim + 1 < build_dim:
                vn = fwd_sets[v]
                nxt = [u for u in cands[idx_c + 1 :] if u in vn]
                if nxt and not _dfs(dim + 1, nxt):
                    return False
        return True

    for i in range(n):
        if not _dfs(0, fwd_nbrs[i]):
            return cap + 1
    return total


def _persistence_entropy(lifetimes: list[float]) -> tuple[float, float]:
    """Compute exact persistence entropy E = -sum p_i ln(p_i) and normalized entropy E / ln(m)."""
    pos = [x for x in lifetimes if x > 1e-15]
    m = len(pos)
    if m <= 1:
        return 0.0, 0.0
    total = sum(pos)
    ent = 0.0
    for x in pos:
        p = x / total
        ent -= p * math.log(p)
    ent = max(0.0, ent)
    norm_ent = ent / math.log(float(m))
    return float(ent), float(min(1.0, max(0.0, norm_ent)))


def solve_topological_data_summary(params: dict[str, Any]) -> dict[str, Any]:
    """Action 6: End-to-end topological fingerprint, entropy & prominent feature detection."""
    has_points = params.get("points") is not None
    has_preset = params.get("preset") is not None
    if not has_points and not has_preset:
        raise ValueError("Provide either 'points' or 'preset' ('circle', 'figure8', 'torus', 'sphere', 'clusters')")

    if has_points:
        pts = _parse_point_cloud(params["points"], "points")
        source_label = "user_point_cloud"
    else:
        preset = _as_str(params["preset"], "preset")
        n_pts = _as_int(params.get("n_points"), "n_points", default=24, min_val=4, max_val=MAX_POINTS)
        noise_std = _as_float(params.get("noise_std"), "noise_std", default=0.03, min_val=0.0, max_val=10.0)
        seed = _as_int(params.get("seed"), "seed", default=42, min_val=0, max_val=2**31 - 1)
        pts = _generate_preset_point_cloud(preset, n_pts, noise_std, seed)
        source_label = f"preset:{preset.lower()}"

    ambient_dim = int(pts.shape[1])
    default_max_dim = 2 if (ambient_dim >= 3 and pts.shape[0] <= 24) else 1
    max_dim = _as_int(params.get("max_dim"), "max_dim", default=default_max_dim, min_val=0, max_val=MAX_VR_DIM)
    filtration_scale = _as_str(params.get("filtration_scale"), "filtration_scale", default="diameter").lower()
    if filtration_scale not in ("diameter", "radius"):
        raise ValueError("Parameter 'filtration_scale' must be 'diameter' or 'radius'")

    top_k = _as_int(params.get("top_k"), "top_k", default=5, min_val=1, max_val=50)
    min_rel_pers = _as_float(
        params.get("min_rel_persistence"), "min_rel_persistence", default=0.08, min_val=0.0, max_val=1.0
    )
    pers_ratio_thresh = _as_float(
        params.get("persistence_ratio_threshold"),
        "persistence_ratio_threshold",
        default=0.42,
        min_val=0.0,
        max_val=1.0,
    )

    dm = _pairwise_euclidean(pts)
    diam = float(np.max(dm)) if pts.shape[0] > 1 else 0.0
    scale = 0.5 if filtration_scale == "radius" else 1.0
    full_r = diam * scale

    auto_radius_used = False
    if params.get("max_radius") is not None:
        max_radius = _as_float(params["max_radius"], "max_radius", min_val=0.0, max_val=1e12)
    else:
        auto_radius_used = True
        target_cap = 16_000
        if _count_vr_simplices_fast(dm, max_dim, full_r, filtration_scale, target_cap) <= target_cap:
            max_radius = full_r
        else:
            # Binary search unique pairwise distances for largest radius within simplex budget
            uniq = sorted(set(float(dm[i, j] * scale) for i in range(pts.shape[0]) for j in range(i + 1, pts.shape[0])))
            lo, hi = 0, len(uniq) - 1
            best_r = 0.0
            while lo <= hi:
                mid = (lo + hi) // 2
                cnt = _count_vr_simplices_fast(dm, max_dim, uniq[mid], filtration_scale, target_cap)
                if cnt <= target_cap:
                    best_r = uniq[mid]
                    lo = mid + 1
                else:
                    hi = mid - 1
            max_radius = best_r

    vr = solve_vietoris_rips_persistence(
        {
            "distance_matrix": dm.tolist(),
            "max_dim": max_dim,
            "max_radius": max_radius,
            "filtration_scale": filtration_scale,
            "num_curve_steps": 25,
        }
    )

    top_features_by_dim: dict[str, list[dict[str, Any]]] = {}
    entropy_by_dim: dict[str, float] = {}
    norm_entropy_by_dim: dict[str, float] = {}
    landscape_peaks_by_dim: dict[str, list[float]] = {}
    all_finite_lifetimes: list[float] = []

    significant_features_by_dim: dict[str, list[dict[str, Any]]] = {}
    inferred_betti: list[int] = []

    ref_scale = max(max_radius, 1e-12)

    for k in range(max_dim + 1):
        dgm_k = vr["diagrams_by_dim"][f"H{k}"]
        finite_bars = [e for e in dgm_k if not e["is_essential"] and e["persistence"] is not None]
        ess_bars = [e for e in dgm_k if e["is_essential"]]

        # Effective lifetime for ranking (essential bars use max_radius - birth)
        ranked: list[dict[str, Any]] = []
        for e in ess_bars:
            eff = max(0.0, max_radius - float(e["birth"]))
            ranked.append({**e, "effective_persistence": float(eff)})
        for e in finite_bars:
            ranked.append({**e, "effective_persistence": float(e["persistence"])})
        ranked.sort(key=lambda item: (-item["effective_persistence"], item["birth"]))
        top_features_by_dim[f"H{k}"] = ranked[:top_k]

        # Persistence entropy on finite bars
        lifetimes = [float(e["persistence"]) for e in finite_bars]
        all_finite_lifetimes.extend(lifetimes)
        ent_k, nent_k = _persistence_entropy(lifetimes)
        entropy_by_dim[f"H{k}"] = ent_k
        norm_entropy_by_dim[f"H{k}"] = nent_k

        # Top-3 persistence landscape peaks: for each bar (b, d), tent peak height is (d - b)/2
        tent_peaks = sorted((0.5 * x for x in lifetimes), reverse=True)
        landscape_peaks_by_dim[f"H{k}"] = [float(x) for x in tent_peaks[:3]]

        # Significant feature detection
        if k == 0:
            # Connected components at characteristic scale: essential H0 + long finite H0 gaps
            long_h0 = [
                e for e in ranked
                if e["is_essential"] or (e["effective_persistence"] >= max(0.25 * ref_scale, 1e-12))
            ]
            significant_features_by_dim["H0"] = long_h0
            inferred_betti.append(max(1, len(ess_bars)))
        else:
            max_eff = ranked[0]["effective_persistence"] if ranked else 0.0
            ratio_gate = 1.35 if k == 1 else 1.18
            sig_k: list[dict[str, Any]] = []
            if max_eff >= min_rel_pers * ref_scale:
                min_needed = max(min_rel_pers * ref_scale, pers_ratio_thresh * max_eff)
                for e in ranked:
                    eff = e["effective_persistence"]
                    if eff < min_needed:
                        continue
                    if e["is_essential"]:
                        # Essential loop/void surviving to max_radius
                        birth_v = float(e["birth"])
                        if birth_v <= 1e-12 or (max_radius / birth_v) >= ratio_gate:
                            sig_k.append(e)
                    else:
                        birth_v = float(e["birth"])
                        death_v = float(e["death"])
                        if birth_v <= 1e-12 or (death_v / birth_v) >= ratio_gate:
                            sig_k.append(e)
            significant_features_by_dim[f"H{k}"] = sig_k
            inferred_betti.append(len(sig_k))

    # Pad inferred_betti to length 3 (H0, H1, H2) for consistent fingerprint reporting
    inferred_betti_0_1_2 = inferred_betti + [0] * max(0, 3 - len(inferred_betti))
    inferred_betti_0_1_2 = inferred_betti_0_1_2[:3]

    # Combined persistence entropy & theoretical upper bound check
    comb_ent, comb_norm_ent = _persistence_entropy(all_finite_lifetimes)
    entropy_bounds_ok = all(
        0.0 <= entropy_by_dim[f"H{k}"] <= (math.log(max(1, len([e for e in vr["diagrams_by_dim"][f"H{k}"] if not e["is_essential"]]))) + 1e-12)
        for k in range(max_dim + 1)
    )

    # Optimal scale Betti evaluation: midpoint of overlap of detected H1 loops (if any)
    h1_sig = significant_features_by_dim.get("H1", [])
    optimal_scale_radius: float | None = None
    betti_at_optimal_scale: list[int] | None = None
    if h1_sig:
        max_b = max(float(e["birth"]) for e in h1_sig)
        min_d = min((float(e["death"]) if e["death"] is not None else max_radius) for e in h1_sig)
        if max_b < min_d:
            optimal_scale_radius = 0.5 * (max_b + min_d)
            # Re-evaluate Betti numbers directly from persistence diagrams at optimal_scale_radius
            b_opt: list[int] = []
            for k in range(max_dim + 1):
                cnt = 0
                for e in vr["diagrams_by_dim"][f"H{k}"]:
                    b_v = float(e["birth"])
                    if e["is_essential"]:
                        if b_v <= optimal_scale_radius:
                            cnt += 1
                    else:
                        if b_v <= optimal_scale_radius < float(e["death"]):
                            cnt += 1
                b_opt.append(cnt)
            betti_at_optimal_scale = b_opt

    detected_h1_loops = len(significant_features_by_dim.get("H1", []))
    detected_h2_voids = len(significant_features_by_dim.get("H2", []))
    verified = bool(vr["verified"] and entropy_bounds_ok)

    return {
        "ok": True,
        "action": "topological_data_summary",
        "source": source_label,
        "num_points": int(pts.shape[0]),
        "ambient_dim": ambient_dim,
        "max_dim": max_dim,
        "filtration_scale": filtration_scale,
        "max_radius": float(max_radius),
        "auto_radius_used": auto_radius_used,
        "point_cloud_diameter": float(diam),
        "total_simplices": vr["total_simplices"],
        "f_vector": vr["f_vector"],
        "betti_at_max_radius": vr["betti_at_threshold"],
        "inferred_betti_profile": inferred_betti,
        "inferred_betti_0_1_2": inferred_betti_0_1_2,
        "detected_h1_loops": detected_h1_loops,
        "detected_h2_voids": detected_h2_voids,
        "optimal_scale_radius": optimal_scale_radius,
        "betti_at_optimal_scale": betti_at_optimal_scale,
        "top_persistent_features": top_features_by_dim,
        "significant_features": significant_features_by_dim,
        "persistence_entropy_by_dim": entropy_by_dim,
        "normalized_persistence_entropy_by_dim": norm_entropy_by_dim,
        "combined_persistence_entropy": float(comb_ent),
        "combined_normalized_entropy": float(comb_norm_ent),
        "persistence_landscape_peaks_by_dim": landscape_peaks_by_dim,
        "total_persistence_by_dim": vr["total_persistence_by_dim"],
        "euler_identity_verified": vr["euler_identity_verified"],
        "entropy_bounds_verified": entropy_bounds_ok,
        "verified": verified,
    }


# ===========================================================================
# Unified Tool Dispatchers & Aliases
# ===========================================================================
def tool_persistent_homology_topology_oracle(
    action: str,
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Two-argument deterministic oracle dispatcher `(action, params)`."""
    try:
        act = _as_str(action, "action")
        if params is None:
            p: dict[str, Any] = {}
        elif isinstance(params, dict):
            p = params
        else:
            return _fail(f"Parameter 'params' must be a dict or None, got {type(params).__name__}")

        if act == "vietoris_rips_persistence":
            return _finalize_result(solve_vietoris_rips_persistence(p))
        if act == "simplicial_homology_betti":
            return _finalize_result(solve_simplicial_homology_betti(p))
        if act == "persistence_distance":
            return _finalize_result(solve_persistence_distance(p))
        if act == "spectral_graph_cheeger_kirchhoff":
            return _finalize_result(solve_spectral_graph_cheeger_kirchhoff(p))
        if act == "discrete_morse_and_mayer_vietoris":
            return _finalize_result(solve_discrete_morse_and_mayer_vietoris(p))
        if act == "topological_data_summary":
            return _finalize_result(solve_topological_data_summary(p))
        return _fail(
            f"Unknown persistent_homology_topology_oracle action '{act}'; "
            f"expected one of: {', '.join(VALID_ACTIONS)}"
        )
    except Exception as exc:
        return _fail(f"{type(exc).__name__}: {exc}")


def dispatch_persistent_homology_topology_oracle(
    arguments: dict[str, Any] | str,
) -> dict[str, Any]:
    """OpenAI tool-call dispatcher accepting `{'action', 'params'}`, flat dict, or JSON string."""
    try:
        if isinstance(arguments, str):
            if len(arguments.encode("utf-8", errors="ignore")) > MAX_JSON_ARG_BYTES:
                return _fail(f"JSON arguments exceed maximum size ({MAX_JSON_ARG_BYTES} bytes)")
            parsed = json.loads(arguments)
            if not isinstance(parsed, dict):
                return _fail("JSON arguments must decode to a JSON object")
            payload = parsed
        elif isinstance(arguments, dict):
            payload = arguments
        else:
            return _fail(f"Arguments must be a dict or JSON string, got {type(arguments).__name__}")

        raw_action = payload.get("action")
        if raw_action is None:
            raw_action = payload.get("mode")
        if not isinstance(raw_action, str) or not raw_action.strip():
            return _fail("Missing or invalid required string argument 'action'")
        if len(raw_action) > MAX_STRING_LEN:
            return _fail(f"Argument 'action' exceeds maximum length ({MAX_STRING_LEN})")
        action = raw_action.strip()

        if "params" in payload and payload["params"] is not None:
            raw_params = payload["params"]
            if isinstance(raw_params, str):
                if len(raw_params.encode("utf-8", errors="ignore")) > MAX_JSON_ARG_BYTES:
                    return _fail(f"JSON 'params' exceeds maximum size ({MAX_JSON_ARG_BYTES} bytes)")
                raw_params = json.loads(raw_params)
            if not isinstance(raw_params, dict):
                return _fail(f"'params' must be a JSON object, got {type(raw_params).__name__}")
            # Merge any flat top-level keys with explicit params (params wins)
            params = {k: v for k, v in payload.items() if k not in ("action", "mode", "params")}
            params.update(raw_params)
        else:
            params = {k: v for k, v in payload.items() if k not in ("action", "mode", "params")}

        return tool_persistent_homology_topology_oracle(action, params)
    except Exception as exc:
        return _fail(f"{type(exc).__name__}: {exc}")


def execute_tool(
    arguments: dict[str, Any] | str,
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Unified execute_tool entrypoint accepting `(arguments_dict_or_json)` or `(action, params)`."""
    if isinstance(arguments, str) and params is not None:
        return tool_persistent_homology_topology_oracle(arguments, params)
    if isinstance(arguments, str) and arguments.strip() in VALID_ACTIONS:
        return tool_persistent_homology_topology_oracle(arguments.strip(), {})
    return dispatch_persistent_homology_topology_oracle(arguments)


# Catalog & fuzzer compatibility aliases
run_persistent_homology_topology_oracle = dispatch_persistent_homology_topology_oracle
run_tool = dispatch_persistent_homology_topology_oracle


# ===========================================================================
# Canonical Verification Demo Suite & CLI (`demo`, `schema`, `run`)
# ===========================================================================
def _canonical_rp2_triangles() -> list[list[int]]:
    """Minimal 6-vertex triangulation of the real projective plane RP^2 (hemicosahedron)."""
    return [
        [0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 5], [0, 5, 1],
        [1, 2, 4], [2, 3, 5], [3, 4, 1], [4, 5, 2], [5, 1, 3],
    ]


def _canonical_torus_triangles() -> list[list[int]]:
    """Minimal 7-vertex Csaszár / Möbius triangulation of the 2-torus T^2 (Z_7 orbits of {0,1,3} & {0,2,3})."""
    tris: list[list[int]] = []
    for i in range(7):
        tris.append([i, (i + 1) % 7, (i + 3) % 7])
        tris.append([i, (i + 2) % 7, (i + 3) % 7])
    return tris


def run_canonical_demo() -> dict[str, Any]:
    """Execute end-to-end deterministic verification across all 6 topology oracle actions."""
    # 1. Vietoris-Rips on unit circle (16 pts)
    theta = np.linspace(0.0, 2.0 * math.pi, 16, endpoint=False)
    circle_pts = [[float(math.cos(t)), float(math.sin(t))] for t in theta]
    vr_circle = tool_persistent_homology_topology_oracle(
        "vietoris_rips_persistence",
        {"points": circle_pts, "max_dim": 1, "max_radius": 2.05},
    )

    # 2. Simplicial homology on RP^2 (detects Z/2Z torsion!) & Torus T^2
    hom_rp2 = tool_persistent_homology_topology_oracle(
        "simplicial_homology_betti",
        {"triangles": _canonical_rp2_triangles()},
    )
    hom_torus = tool_persistent_homology_topology_oracle(
        "simplicial_homology_betti",
        {"triangles": _canonical_torus_triangles()},
    )

    # 3. Persistence distance (bottleneck + 1-Wasserstein + stability on perturbed circle)
    circle_pert = [[p[0] + 0.03 * ((-1) ** i), p[1] - 0.02 * ((-1) ** i)] for i, p in enumerate(circle_pts)]
    dist_res = tool_persistent_homology_topology_oracle(
        "persistence_distance",
        {"points_1": circle_pts, "points_2": circle_pert, "dim": 1, "max_dim": 1},
    )

    # 4. Spectral graph Cheeger + Kirchhoff on K_6 (Cayley 6^4 = 1296 spanning trees!)
    k6_edges = [[i, j] for i in range(6) for j in range(i + 1, 6)]
    spec_k6 = tool_persistent_homology_topology_oracle(
        "spectral_graph_cheeger_kirchhoff",
        {"num_vertices": 6, "edges": k6_edges},
    )

    # 5. Discrete Morse & Mayer-Vietoris on hollow tetrahedron S^2 split into two caps
    dm_mv = tool_persistent_homology_topology_oracle(
        "discrete_morse_and_mayer_vietoris",
        {
            "subcomplex_a": {"triangles": [[0, 1, 2], [0, 1, 3]]},
            "subcomplex_b": {"triangles": [[0, 2, 3], [1, 2, 3]]},
        },
    )

    # 6. Topological data summary on noisy figure-8 (detects 2 H1 loops!)
    tda_fig8 = tool_persistent_homology_topology_oracle(
        "topological_data_summary",
        {"preset": "figure8", "n_points": 32, "noise_std": 0.03, "seed": 7, "max_dim": 1},
    )

    checks = {
        "vr_circle_h1_and_euler": bool(
            vr_circle.get("ok")
            and vr_circle.get("verified")
            and vr_circle.get("euler_identity_verified")
            and len(vr_circle.get("diagrams_by_dim", {}).get("H1", [])) == 1
        ),
        "rp2_torsion_q_100_gf2_111": bool(
            hom_rp2.get("ok")
            and hom_rp2.get("verified")
            and hom_rp2.get("betti_0_1_2_rational") == [1, 0, 0]
            and hom_rp2.get("betti_0_1_2_gf2") == [1, 1, 1]
            and hom_rp2.get("has_2_torsion") is True
            and hom_rp2.get("torsion_invariants", {}).get("H1") == [2]
        ),
        "torus_betti_121": bool(
            hom_torus.get("ok")
            and hom_torus.get("verified")
            and hom_torus.get("betti_0_1_2_rational") == [1, 2, 1]
            and hom_torus.get("betti_0_1_2_gf2") == [1, 2, 1]
            and hom_torus.get("has_any_torsion") is False
        ),
        "persistence_stability_verified": bool(
            dist_res.get("ok")
            and dist_res.get("verified")
            and dist_res.get("stability_verification", {}).get("stability_bound_satisfied") is True
        ),
        "k6_cayley_1296_and_cheeger": bool(
            spec_k6.get("ok")
            and spec_k6.get("verified")
            and spec_k6.get("spanning_tree_count") == 1296
            and spec_k6.get("cheeger_inequality_verified") is True
            and spec_k6.get("foster_theorem_verified") is True
        ),
        "s2_mayer_vietoris_and_perfect_morse": bool(
            dm_mv.get("ok")
            and dm_mv.get("verified")
            and dm_mv.get("mayer_vietoris", {}).get("chi_A_union_B") == 2
            and dm_mv.get("discrete_morse", {}).get("critical_counts_0_1_2") == [1, 0, 1]
        ),
        "figure8_two_loops_detected": bool(
            tda_fig8.get("ok")
            and tda_fig8.get("verified")
            and tda_fig8.get("detected_h1_loops") == 2
        ),
    }
    all_ok = all(checks.values())

    return _finalize_result(
        {
            "ok": all_ok,
            "oracle": "persistent_homology_topology_oracle",
            "version": ORACLE_VERSION,
            "all_verified": all_ok,
            "checks": checks,
            "summary": {
                "vr_circle_h1_top": vr_circle.get("diagrams_by_dim", {}).get("H1", [])[:1],
                "rp2_betti_q": hom_rp2.get("betti_0_1_2_rational"),
                "rp2_betti_gf2": hom_rp2.get("betti_0_1_2_gf2"),
                "torus_betti": hom_torus.get("betti_0_1_2_rational"),
                "circle_pert_bottleneck": dist_res.get("bottleneck_distance"),
                "circle_pert_wasserstein1": dist_res.get("wasserstein1_distance"),
                "k6_spanning_trees": spec_k6.get("spanning_tree_count"),
                "k6_cheeger_exact": spec_k6.get("cheeger_exact_conductance"),
                "s2_morse_criticals": dm_mv.get("discrete_morse", {}).get("critical_counts_0_1_2"),
                "figure8_detected_loops": tda_fig8.get("detected_h1_loops"),
            },
        }
    )


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="persistent_homology_topology_oracle",
        description=(
            "Wave 21C Tool #67: Deterministic Persistent Homology, Computational "
            "Algebraic Topology & Spectral Graph Theory Oracle"
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run canonical verification suite across all 6 actions.")
    p_demo.add_argument("--json", action="store_true", help="Emit strict-finite JSON output.")

    sub.add_parser("schema", help="Print the OpenAI function-calling tool schema as strict JSON.")

    p_run = sub.add_parser("run", help="Execute a single oracle call via action and JSON params.")
    p_run.add_argument("--action", "--mode", dest="action", required=True, type=str, help="Oracle action name.")
    p_run.add_argument("--params", default="{}", type=str, help="JSON object string of action parameters.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "schema":
        print(json.dumps(TOOL_SCHEMA, indent=2, allow_nan=False))
        return 0

    if args.command == "demo":
        res = run_canonical_demo()
        if args.json:
            print(json.dumps(res, indent=2, allow_nan=False))
        else:
            s = res["summary"]
            print(
                f"[Wave 21C Tool #67 Persistent Homology & Topology Oracle DEMO] "
                f"RP2(Q={s['rp2_betti_q']}, GF2={s['rp2_betti_gf2']}) | "
                f"T2={s['torus_betti']} | K6_trees={s['k6_spanning_trees']} | "
                f"S2_Morse={s['s2_morse_criticals']} | Fig8_loops={s['figure8_detected_loops']} | "
                f"ALL_VERIFIED={res['all_verified']}"
            )
        return 0 if res.get("all_verified") else 1

    if args.command == "run":
        res = dispatch_persistent_homology_topology_oracle({"action": args.action, "params": args.params})
        print(json.dumps(res, indent=2, allow_nan=False))
        return 0 if res.get("ok") else 1

    return 2


__all__ = [
    "ORACLE_VERSION",
    "VALID_ACTIONS",
    "TOOL_SCHEMA",
    "OPENAI_PERSISTENT_HOMOLOGY_TOPOLOGY_ORACLE_TOOL_SCHEMA",
    "PERSISTENT_HOMOLOGY_TOPOLOGY_ORACLE_TOOL_SCHEMA",
    "OPENAI_TOOL_SCHEMA",
    "get_openai_tool_schema",
    "solve_vietoris_rips_persistence",
    "solve_simplicial_homology_betti",
    "solve_persistence_distance",
    "solve_spectral_graph_cheeger_kirchhoff",
    "solve_discrete_morse_and_mayer_vietoris",
    "solve_topological_data_summary",
    "tool_persistent_homology_topology_oracle",
    "dispatch_persistent_homology_topology_oracle",
    "run_persistent_homology_topology_oracle",
    "execute_tool",
    "run_tool",
    "run_canonical_demo",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
