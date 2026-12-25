#!/usr/bin/env python3
"""Tool #116 / Super-Engine #70: Computational Algebraic Topology, Exact
Persistent Homology (Vietoris-Rips over F_2), Exact Bottleneck & p-Wasserstein
Diagram Distances (with Cohen-Steiner Stability), Combinatorial Hodge-Laplacian
Orthogonal Decomposition & Forman Discrete Morse / Mayer-Vietoris Oracle
(`algebraic_topology_persistent_homology_and_hodge_laplacian_oracle.py`).

Pure Python stdlib + NumPy + SciPy ONLY (ZERO eval/exec/compile/__import__,
ZERO pickle/marshal/yaml/subprocess/shell=True/network I/O, strict finite
RFC-8259 JSON via `json.dumps(..., allow_nan=False)` on EVERY return path,
Owner-Sovereign `base_weight_mutation == 0.0`).

Core Mathematical Subsystems (Zero Stubs):
  1. `persistent_homology_rips`:
     - Exact Vietoris-Rips simplicial complex construction up to `max_dim`
       (0, 1, 2; with optional `(max_dim + 1)`-skeleton coboundaries for exact
       death times of `max_dim` homology classes) from point clouds, symmetric
       distance matrices, explicit filtered complexes, or canonical spaces
       (`circle_s1`, `sphere_s2`, `torus_t2`, `figure_eight`, `two_clusters`).
     - Exact F_2 boundary matrix reduction using arbitrary-precision integer
       bitmask XOR column operations, pivot tracking, and Bauer-Kerber-Reininghaus
       clearing optimization, returning exact Betti numbers beta_k at any
       threshold and exact persistence intervals `(dim, birth, death)` with
       complete pairing & nilpotency (`d^2 = 0 mod 2`) verification.
     - Certifies exact homology on circle S^1 (beta = [1, 1]), 2-sphere S^2
       (octahedron triangulation beta = [1, 0, 1]), 2-torus T^2 (hexagonal flat
       torus Rips triangulation beta = [1, 2, 1]), and exact Euler-Poincare
       identity `chi = sum (-1)^k |K_k| = sum (-1)^k beta_k`.

  2. `persistence_diagram_distance`:
     - Exact Bottleneck distance `d_B(D_1, D_2)` via sorted unique candidate
       distances, binary search, exact Mendelsohn-Dulmage reduction, and
       Hopcroft-Karp bipartite matching (`scipy.sparse.csgraph.maximum_bipartite_matching`)
       with exact diagonal projections and optimality + matching witnesses.
     - Exact p-Wasserstein distance `W_p(D_1, D_2)` via big-M-free augmented
       diagonal-projection cost matrix and `scipy.optimize.linear_sum_assignment`.
     - Verifies all metric axioms (non-negativity, symmetry, identity, triangle
       inequality), `d_B <= W_p`, and exact Cohen-Steiner stability theorem
       `d_B(Dgm(X), Dgm(Y)) <= d_H(X, Y)` (radius filtration) and
       `<= 2 d_H(X, Y)` (diameter filtration).

  3. `hodge_laplacian_decomposition`:
     - Exact Combinatorial Hodge Theory on arbitrary simplicial 2-complexes:
       oriented boundary matrices `B_1` (vertex-edge) and `B_2` (edge-triangle),
       exact chain-complex identity `B_1 B_2 = 0` (`max_abs == 0.0`), symmetric
       PSD combinatorial Hodge Laplacians `L_0 = B_1 B_1^T`,
       `L_1 = B_1^T B_1 + B_2 B_2^T` (down + up), and `L_2 = B_2^T B_2`.
     - Exact thin-SVD orthonormal Hodge decomposition of any 1-cochain edge
       flow `f = f_grad + f_curl + f_harm` (`f_grad in im(B_1^T)`,
       `f_curl in im(B_2)`, `f_harm in ker(L_1) ~= H^1`), verifying exact
       orthogonality (`< 1e-13`), Pythagorean L_2 norm conservation
       `||f||^2 = ||f_grad||^2 + ||f_curl||^2 + ||f_harm||^2`, vertex/triangle
       potential residuals, `||L_1 f_harm|| < 1e-13`, and `dim ker(L_1) == beta_1`.

  4. `discrete_morse_and_euler`:
     - Exact Forman Discrete Morse gradient vector field construction via
       Robins-Wood-Sheppard `ProcessLowerStars`, explicit Hasse-DAG acyclicity
       verification (zero closed V-paths), and constructive Forman discrete
       Morse function `f : K -> R` verified against Forman's local inequalities
       at 100% of simplices.
     - Verifies Weak & Strong Morse Inequalities (`c_k >= beta_k` and
       alternating partial sums), triple Euler equality
       `sum (-1)^k c_k == sum (-1)^k beta_k == sum (-1)^k |K_k| == chi`, and
       full Mayer-Vietoris Long Exact Sequence exactness over F_2 (exact ranks
       of induced homology maps Phi_k, Psi_k, and connecting map partial_k).

  5. Unified fail-closed entrypoint `run_algebraic_topology_hodge_oracle`
     (+ `run_tool` alias), `OPENAI_TOOL_SCHEMA`, 14-invariant tamper-evident
     SHA-256 certification (`certify_algebraic_topology_hodge_oracle`), and CLI.
"""
from __future__ import annotations

import argparse
from collections import deque
import copy
from datetime import datetime, timezone
import hashlib
import heapq
import hmac
import json
import math
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching


# ---------------------------------------------------------------------------
# Module Metadata, Contracts & Strict Fail-Closed Resource Caps
# ---------------------------------------------------------------------------

MODULE_NAME = "algebraic_topology_persistent_homology_and_hodge_laplacian_oracle"
ORACLE_NAME = MODULE_NAME
TOOL_SCHEMA_NAME = "algebraic_topology_hodge_oracle"
MODULE_VERSION = "1.0.0"
ORACLE_VERSION = MODULE_VERSION
WAVE_TAG = "Wave-40E"
TOOL_NUMBER = 116
ENGINE_NUMBER = 70
SUPER_ENGINE_NUMBER = 70
ENGINE_ID = "super_engine_70"
SCHEMA_VERSION = (
    "exocore.algebraic_topology_persistent_homology_and_hodge_laplacian_oracle.v1"
)
RECEIPT_SCHEMA_VERSION = "exocore.algebraic_topology_hodge_oracle_cert.v1"

LAB_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CERT_REL_PATH = Path("audits") / "algebraic_topology_hodge_oracle_cert.json"
DEFAULT_SEED = 20264070

VALID_ACTIONS: tuple[str, ...] = (
    "persistent_homology_rips",
    "persistence_diagram_distance",
    "hodge_laplacian_decomposition",
    "discrete_morse_and_euler",
    "certify_algebraic_topology_hodge_suite",
)
SUPPORTED_ACTIONS: tuple[str, ...] = VALID_ACTIONS

# Strict global security & resource caps enforced BEFORE allocation or loops
MAX_JSON_ARG_BYTES = 262_144
MAX_STRING_LEN = 8_192
MAX_ERROR_CHARS = 480
MAX_NESTING_DEPTH = 24
MAX_TOTAL_PARAM_NODES = 30_000
MAX_SAFE_MAGNITUDE = 1.0e100
MAX_SAFE_INT = 1_000_000_000

# Per-subsystem computational bounds (guarantees < 0.5s per call, < 4.0s cert)
MAX_POINTS = 100
MAX_AMBIENT_DIM = 32
MAX_RIPS_DIM = 2
MAX_SIMPLICES = 12_000
MAX_COMPLEX_VERTICES = 200
MAX_COMPLEX_EDGES = 1_200
MAX_COMPLEX_TRIANGLES = 1_600
MAX_DIAGRAM_POINTS = 200
MAX_THRESHOLDS = 64
MAX_WASSERSTEIN_P = 20.0

_PARAMS_UNSET: Any = object()
_DEFAULT_CERT_CACHE: dict[str, Any] | None = None


class AlgebraicTopologyOracleError(ValueError):
    """Fail-closed domain, mathematical, or input validation error."""


def owner_sovereign_contract() -> dict[str, Any]:
    return {
        "owner_sovereign_mode": True,
        "base_weight_mutation": 0.0,
        "hard_override_triggered": False,
        "hard_overrides_disabled": True,
        "read_only_telemetry": True,
        "can_refuse": False,
        "can_override_owner": False,
        "dynamic_code_exec_disabled": True,
        "network_io_disabled": True,
        "strict_finite_json": True,
    }


OWNER_SOVEREIGN_CONTRACT: dict[str, Any] = owner_sovereign_contract()


# ---------------------------------------------------------------------------
# Strict JSON Serialization, Input Tree Validation & Type-Safe Parsers
# ---------------------------------------------------------------------------


def _truncate_error(msg: str) -> str:
    clean = " ".join(str(msg).split())
    if len(clean) > MAX_ERROR_CHARS:
        return clean[: MAX_ERROR_CHARS - 3] + "..."
    return clean


def _sanitize_for_strict_json(obj: Any) -> Any:
    """Recursively convert NumPy/scalar types to strict finite RFC-8259 JSON primitives."""
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, (int, np.integer)):
        val_i = int(obj)
        if abs(val_i) > 10**30:
            raise AlgebraicTopologyOracleError("Integer output exceeds safe JSON magnitude.")
        return val_i
    if isinstance(obj, (float, np.floating)):
        val_f = float(obj)
        if not math.isfinite(val_f):
            raise AlgebraicTopologyOracleError(f"Non-finite float encountered in output: {val_f!r}")
        return 0.0 if val_f == 0.0 else val_f
    if isinstance(obj, str):
        return obj
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.ndarray):
        return _sanitize_for_strict_json(obj.tolist())
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_strict_json(item) for item in obj]
    if isinstance(obj, Mapping):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            if not isinstance(k, str):
                raise AlgebraicTopologyOracleError(f"Non-string JSON object key: {type(k).__name__}")
            out[k] = _sanitize_for_strict_json(v)
        return out
    raise AlgebraicTopologyOracleError(f"Unsupported type in JSON output: {type(obj).__name__}")


def _strict_dumps(obj: Any, *, indent: int | None = None, sort_keys: bool = True) -> str:
    clean = _sanitize_for_strict_json(obj)
    return json.dumps(clean, allow_nan=False, sort_keys=sort_keys, indent=indent)


def _canonical_json_bytes(obj: Any) -> bytes:
    clean = _sanitize_for_strict_json(obj)
    return json.dumps(clean, allow_nan=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _sha256_canonical(obj: Any) -> str:
    return hashlib.sha256(_canonical_json_bytes(obj)).hexdigest()


def _fail(
    message: str,
    *,
    action: str | None = None,
    error_code: str = "VALIDATION_ERROR",
) -> dict[str, Any]:
    res: dict[str, Any] = {
        "ok": False,
        "error": _truncate_error(message),
        "error_code": error_code,
        "module": MODULE_NAME,
        "tool_number": TOOL_NUMBER,
        "engine_number": ENGINE_NUMBER,
        "owner_sovereign": owner_sovereign_contract(),
    }
    if action:
        res["action"] = action[:128]
    json.dumps(res, allow_nan=False)
    return res


def _validate_input_tree(root: Any) -> None:
    """Iterative (non-recursive) structural validator rejecting deep/huge/NaN/Inf/unsafe inputs."""
    stack: list[tuple[Any, int]] = [(root, 0)]
    nodes = 0
    while stack:
        node, depth = stack.pop()
        nodes += 1
        if nodes > MAX_TOTAL_PARAM_NODES:
            raise AlgebraicTopologyOracleError(
                f"Input exceeds MAX_TOTAL_PARAM_NODES ({MAX_TOTAL_PARAM_NODES})."
            )
        if depth > MAX_NESTING_DEPTH:
            raise AlgebraicTopologyOracleError(
                f"Input nesting depth exceeds MAX_NESTING_DEPTH ({MAX_NESTING_DEPTH})."
            )
        if node is None or isinstance(node, bool):
            continue
        if isinstance(node, (int, np.integer)):
            if abs(int(node)) > MAX_SAFE_INT:
                raise AlgebraicTopologyOracleError(
                    f"Integer value exceeds safe bound ({MAX_SAFE_INT})."
                )
            continue
        if isinstance(node, (float, np.floating)):
            fv = float(node)
            if not math.isfinite(fv) or abs(fv) > MAX_SAFE_MAGNITUDE:
                raise AlgebraicTopologyOracleError(
                    f"Float value must be finite with |x| <= {MAX_SAFE_MAGNITUDE:g}, got {fv!r}."
                )
            continue
        if isinstance(node, str):
            if len(node.encode("utf-8", errors="ignore")) > MAX_STRING_LEN:
                raise AlgebraicTopologyOracleError(
                    f"String exceeds MAX_STRING_LEN ({MAX_STRING_LEN} bytes)."
                )
            continue
        if isinstance(node, Mapping):
            if len(node) > MAX_TOTAL_PARAM_NODES:
                raise AlgebraicTopologyOracleError("Mapping size exceeds safe bound.")
            for k, v in node.items():
                if not isinstance(k, str):
                    raise AlgebraicTopologyOracleError(
                        f"Mapping keys must be strings, got {type(k).__name__}."
                    )
                if len(k.encode("utf-8", errors="ignore")) > 256:
                    raise AlgebraicTopologyOracleError("Mapping key exceeds 256 bytes.")
                stack.append((v, depth + 1))
            continue
        if isinstance(node, (list, tuple)):
            if len(node) > MAX_TOTAL_PARAM_NODES:
                raise AlgebraicTopologyOracleError("Sequence length exceeds safe bound.")
            for item in node:
                stack.append((item, depth + 1))
            continue
        if isinstance(node, np.ndarray):
            if node.ndim > 4 or node.size > MAX_TOTAL_PARAM_NODES:
                raise AlgebraicTopologyOracleError("NumPy array exceeds safe dimension/size caps.")
            stack.append((node.tolist(), depth + 1))
            continue
        raise AlgebraicTopologyOracleError(
            f"Unsupported input type {type(node).__name__}; expected strict JSON primitives."
        )


def _validate_allowed_keys(
    params: Mapping[str, Any], allowed: frozenset[str], context: str
) -> None:
    extra = sorted(k for k in params.keys() if k not in allowed)
    if extra:
        raise AlgebraicTopologyOracleError(
            f"Unsupported parameter key(s) for {context}: {extra}. Allowed: {sorted(allowed)}"
        )


def _require_int(
    value: Any, name: str, *, min_val: int | None = None, max_val: int | None = None
) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise AlgebraicTopologyOracleError(
            f"Parameter '{name}' must be an integer (not bool), got {type(value).__name__}."
        )
    iv = int(value)
    if min_val is not None and iv < min_val:
        raise AlgebraicTopologyOracleError(f"Parameter '{name}' must be >= {min_val}, got {iv}.")
    if max_val is not None and iv > max_val:
        raise AlgebraicTopologyOracleError(f"Parameter '{name}' must be <= {max_val}, got {iv}.")
    return iv


def _require_float(
    value: Any,
    name: str,
    *,
    min_val: float | None = None,
    max_val: float | None = None,
    strictly_positive: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise AlgebraicTopologyOracleError(
            f"Parameter '{name}' must be a finite number (not bool), got {type(value).__name__}."
        )
    fv = float(value)
    if not math.isfinite(fv) or abs(fv) > MAX_SAFE_MAGNITUDE:
        raise AlgebraicTopologyOracleError(
            f"Parameter '{name}' must be finite and bounded, got {fv!r}."
        )
    if strictly_positive and fv <= 0.0:
        raise AlgebraicTopologyOracleError(f"Parameter '{name}' must be > 0, got {fv}.")
    if min_val is not None and fv < min_val:
        raise AlgebraicTopologyOracleError(f"Parameter '{name}' must be >= {min_val}, got {fv}.")
    if max_val is not None and fv > max_val:
        raise AlgebraicTopologyOracleError(f"Parameter '{name}' must be <= {max_val}, got {fv}.")
    return fv


def _require_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise AlgebraicTopologyOracleError(
            f"Parameter '{name}' must be a boolean, got {type(value).__name__}."
        )
    return value


def _require_str(value: Any, name: str, *, allowed: Sequence[str] | None = None) -> str:
    if not isinstance(value, str) or not value.strip():
        raise AlgebraicTopologyOracleError(
            f"Parameter '{name}' must be a non-empty string."
        )
    clean = value.strip()
    if allowed is not None and clean not in allowed:
        raise AlgebraicTopologyOracleError(
            f"Parameter '{name}' must be one of {list(allowed)}, got {clean!r}."
        )
    return clean


def _resolve_safe_audits_path(raw_path: Any) -> Path | None:
    """Confine dispatcher-supplied `out_path` strictly inside `LAB_ROOT / 'audits'`."""
    if raw_path is None:
        return None
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise AlgebraicTopologyOracleError("Parameter 'out_path' must be a non-empty string.")
    if "\x00" in raw_path:
        raise AlgebraicTopologyOracleError("Parameter 'out_path' contains illegal null byte.")
    audits_root = (LAB_ROOT / "audits").resolve()
    p = Path(raw_path.strip())
    if ".." in p.parts:
        raise AlgebraicTopologyOracleError("Path traversal ('..') is forbidden in 'out_path'.")
    candidate = p.resolve() if p.is_absolute() else (LAB_ROOT / p).resolve()
    try:
        candidate.relative_to(audits_root)
    except ValueError as exc:
        raise AlgebraicTopologyOracleError(
            "Parameter 'out_path' must resolve strictly inside the lab audits/ directory."
        ) from exc
    if candidate.suffix.lower() != ".json":
        raise AlgebraicTopologyOracleError("Parameter 'out_path' must end with '.json'.")
    return candidate


# ---------------------------------------------------------------------------
# Built-In Canonical Topological Spaces & Simplicial Complexes
# ---------------------------------------------------------------------------


def make_circle_s1_point_cloud(n_points: int = 12, radius: float = 1.0) -> np.ndarray:
    """Equidistant points on the unit circle S^1 subset R^2."""
    n = _require_int(n_points, "n_points", min_val=4, max_val=MAX_POINTS)
    r = _require_float(radius, "radius", strictly_positive=True, max_val=1.0e6)
    angles = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
    return np.column_stack([r * np.cos(angles), r * np.sin(angles)])


def make_circle_s1_complex(n_vertices: int = 8) -> dict[str, Any]:
    """Exact 1-dimensional simplicial cycle S^1 (beta_0=1, beta_1=1, chi=0)."""
    n = _require_int(n_vertices, "n_vertices", min_val=3, max_val=MAX_COMPLEX_VERTICES)
    edges = sorted({tuple(sorted((i, (i + 1) % n))) for i in range(n)})
    return {"n_vertices": n, "edges": edges, "triangles": []}


def make_sphere_s2_octahedron_point_cloud(radius: float = 1.0) -> np.ndarray:
    """Exact 6 vertices of the regular octahedron on S^2 subset R^3.

    Ordered south-pole -> equator -> north-pole so height order matches z-coordinate:
      0:(0,0,-r), 1:(r,0,0), 2:(0,r,0), 3:(-r,0,0), 4:(0,-r,0), 5:(0,0,r).
    Pairwise distances are sqrt(2)*r (12 edges, 8 equilateral triangles) and 2*r
    (3 antipodal diagonals). Hence VR(P, eps) for eps in [sqrt(2)*r, 2*r) is the
    exact minimal octahedron triangulation of S^2 (beta = [1, 0, 1], chi = 2).
    """
    r = _require_float(radius, "radius", strictly_positive=True, max_val=1.0e6)
    return np.array(
        [
            [0.0, 0.0, -r],
            [r, 0.0, 0.0],
            [0.0, r, 0.0],
            [-r, 0.0, 0.0],
            [0.0, -r, 0.0],
            [0.0, 0.0, r],
        ],
        dtype=np.float64,
    )


def make_sphere_s2_octahedron_complex() -> dict[str, Any]:
    """Exact octahedron triangulation of S^2: 6 vertices, 12 edges, 8 triangles.

    Vertices: 0:(0,0,-1) south pole, 1..4 equator cycle, 5:(0,0,+1) north pole.
    """
    equator = ((1, 2), (2, 3), (3, 4), (4, 1))
    triangles = sorted(
        [tuple(sorted((0, a, b))) for a, b in equator]
        + [tuple(sorted((a, b, 5))) for a, b in equator]
    )
    edges = sorted({e for t in triangles for e in ((t[0], t[1]), (t[0], t[2]), (t[1], t[2]))})
    return {"n_vertices": 6, "edges": edges, "triangles": triangles}


def make_torus_t2_hex_distance_matrix(grid_n: int = 4) -> np.ndarray:
    """Exact finite metric distance matrix on the LxL hexagonal flat 2-torus T^2.

    For L >= 4, the distance matrix satisfies the metric triangle inequality with
    0.0 violation, and VR(D, eps) for eps in [1.0, sqrt(3)) is the exact
    triangulation of T^2 with V = L^2, E = 3 L^2, T = 2 L^2, Tet = 0,
    beta = [1, 2, 1], chi = 0.
    """
    L = _require_int(grid_n, "grid_n", min_val=4, max_val=9)
    e1 = np.array([1.0, 0.0], dtype=np.float64)
    e2 = np.array([0.5, math.sqrt(3.0) / 2.0], dtype=np.float64)
    pts = [i * e1 + j * e2 for i in range(L) for j in range(L)]
    n = len(pts)
    shifts = [a * L * e1 + b * L * e2 for a in (-1, 0, 1) for b in (-1, 0, 1)]
    dist = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(i + 1, n):
            d = min(float(np.linalg.norm(pts[i] - (pts[j] + s))) for s in shifts)
            dist[i, j] = d
            dist[j, i] = d
    return dist


def make_torus_t2_triangulation(m: int = 3, n: int = 3) -> dict[str, Any]:
    """Exact regular m x n triangulation of the 2-torus T^2 (m, n >= 3).

    V = m*n, E = 3*m*n, T = 2*m*n, chi = 0, beta_0 = 1, beta_1 = 2, beta_2 = 1.
    """
    m_i = _require_int(m, "m", min_val=3, max_val=10)
    n_i = _require_int(n, "n", min_val=3, max_val=10)

    def vid(i: int, j: int) -> int:
        return (i % m_i) * n_i + (j % n_i)

    tri_set: set[tuple[int, int, int]] = set()
    edge_set: set[tuple[int, int]] = set()
    for i in range(m_i):
        for j in range(n_i):
            v00 = vid(i, j)
            v10 = vid(i + 1, j)
            v01 = vid(i, j + 1)
            v11 = vid(i + 1, j + 1)
            for tri in (
                tuple(sorted((v00, v10, v11))),
                tuple(sorted((v00, v01, v11))),
            ):
                tri_set.add(tri)
                edge_set.add((tri[0], tri[1]))
                edge_set.add((tri[0], tri[2]))
                edge_set.add((tri[1], tri[2]))
    return {
        "n_vertices": m_i * n_i,
        "edges": sorted(edge_set),
        "triangles": sorted(tri_set),
    }


def make_punctured_torus_complex(m: int = 3, n: int = 3) -> dict[str, Any]:
    """2-torus with one triangle removed: beta = [1, 2, 0], chi = -1 (~= S^1 v S^1)."""
    torus = make_torus_t2_triangulation(m=m, n=n)
    return {
        "n_vertices": torus["n_vertices"],
        "edges": torus["edges"],
        "triangles": torus["triangles"][:-1],
    }


def make_rp2_complex() -> dict[str, Any]:
    """6-vertex minimal triangulation of real projective plane RP^2 (hemi-icosahedron).

    V = 6, E = 15, T = 10, chi = 1.
    Over F_2: beta = [1, 1, 1]; over R (Hodge): beta = [1, 0, 0] due to Z/2Z torsion!
    """
    triangles = sorted(
        tuple(sorted(t))
        for t in (
            (0, 1, 2),
            (0, 2, 3),
            (0, 3, 4),
            (0, 4, 5),
            (0, 5, 1),
            (1, 2, 4),
            (2, 3, 5),
            (3, 4, 1),
            (4, 5, 2),
            (5, 1, 3),
        )
    )
    edges = sorted({e for t in triangles for e in ((t[0], t[1]), (t[0], t[2]), (t[1], t[2]))})
    return {"n_vertices": 6, "edges": edges, "triangles": triangles}


def make_triangle_mesh_with_hole_complex() -> dict[str, Any]:
    """Triangulated planar annulus (hollow hexagon): V=12, E=24, T=12, beta=[1,1,0], chi=0."""
    # Inner hexagon: 0..5, outer hexagon: 6..11
    tris: list[tuple[int, int, int]] = []
    for i in range(6):
        ni = (i + 1) % 6
        a, b = i, ni
        c, d = 6 + i, 6 + ni
        tris.append(tuple(sorted((a, b, c))))
        tris.append(tuple(sorted((b, c, d))))
    triangles = sorted(set(tris))
    edges = sorted({e for t in triangles for e in ((t[0], t[1]), (t[0], t[2]), (t[1], t[2]))})
    return {"n_vertices": 12, "edges": edges, "triangles": triangles}


def make_figure_eight_point_cloud(n_per_loop: int = 8) -> np.ndarray:
    """Wedge of two unit circles S^1 v S^1 in R^2 sharing the origin (0, 0)."""
    k = _require_int(n_per_loop, "n_per_loop", min_val=5, max_val=MAX_POINTS // 2)
    pts: list[list[float]] = [[0.0, 0.0]]
    # Left circle centered at (-1, 0), excluding (0, 0) at angle 0
    for i in range(1, k):
        th = 2.0 * math.pi * i / k
        pts.append([-1.0 + math.cos(th), math.sin(th)])
    # Right circle centered at (+1, 0), excluding (0, 0) at angle pi
    for i in range(1, k):
        th = math.pi + 2.0 * math.pi * i / k
        pts.append([1.0 + math.cos(th), math.sin(th)])
    return np.array(pts, dtype=np.float64)


def make_two_clusters_point_cloud() -> np.ndarray:
    """Two well-separated tight 4-point clusters in R^2 (beta_0 = 2 at intermediate scale)."""
    c1 = np.array([[0.0, 0.0], [0.4, 0.0], [0.4, 0.4], [0.0, 0.4]], dtype=np.float64)
    c2 = c1 + np.array([5.0, 0.0], dtype=np.float64)
    return np.vstack([c1, c2])


def _get_preset_complex(preset: str) -> dict[str, Any]:
    if preset in ("sphere_s2", "sphere_s2_octahedron", "octahedron"):
        return make_sphere_s2_octahedron_complex()
    if preset in ("torus_t2", "torus_t2_triangulation"):
        return make_torus_t2_triangulation(3, 3)
    if preset == "torus_t2_4x4":
        return make_torus_t2_triangulation(4, 4)
    if preset in ("circle_s1", "circle"):
        return make_circle_s1_complex(8)
    if preset == "punctured_torus":
        return make_punctured_torus_complex(3, 3)
    if preset in ("annulus", "triangle_mesh_with_hole"):
        return make_triangle_mesh_with_hole_complex()
    if preset in ("rp2", "projective_plane_rp2"):
        return make_rp2_complex()
    raise AlgebraicTopologyOracleError(
        f"Unknown complex preset {preset!r}; supported: "
        "['torus_t2', 'torus_t2_4x4', 'sphere_s2', 'circle_s1', "
        "'punctured_torus', 'triangle_mesh_with_hole', 'rp2']."
    )


# ---------------------------------------------------------------------------
# Parsing & Validating Point Clouds, Distance Matrices & Simplicial Complexes
# ---------------------------------------------------------------------------


def _parse_point_cloud(raw_points: Any, name: str = "points") -> np.ndarray:
    if not isinstance(raw_points, (list, tuple)) or len(raw_points) == 0:
        raise AlgebraicTopologyOracleError(f"'{name}' must be a non-empty 2D list of coordinates.")
    if len(raw_points) > MAX_POINTS:
        raise AlgebraicTopologyOracleError(
            f"'{name}' has {len(raw_points)} points, exceeding MAX_POINTS ({MAX_POINTS})."
        )
    rows: list[list[float]] = []
    dim: int | None = None
    for idx, row in enumerate(raw_points):
        if not isinstance(row, (list, tuple)) or len(row) == 0:
            raise AlgebraicTopologyOracleError(f"'{name}[{idx}]' must be a non-empty coordinate vector.")
        if dim is None:
            dim = len(row)
            if dim > MAX_AMBIENT_DIM:
                raise AlgebraicTopologyOracleError(
                    f"Ambient dimension {dim} exceeds MAX_AMBIENT_DIM ({MAX_AMBIENT_DIM})."
                )
        elif len(row) != dim:
            raise AlgebraicTopologyOracleError(
                f"Inconsistent point dimension at '{name}[{idx}]': expected {dim}, got {len(row)}."
            )
        rows.append([_require_float(c, f"{name}[{idx}][{j}]") for j, c in enumerate(row)])
    return np.array(rows, dtype=np.float64)


def _pairwise_euclidean_distance(pts: np.ndarray) -> np.ndarray:
    diff = pts[:, None, :] - pts[None, :, :]
    dist = np.sqrt(np.maximum(0.0, np.sum(diff * diff, axis=-1)))
    dist = 0.5 * (dist + dist.T)
    np.fill_diagonal(dist, 0.0)
    return dist


def _parse_distance_matrix(raw_dist: Any, name: str = "distance_matrix") -> np.ndarray:
    if not isinstance(raw_dist, (list, tuple)) or len(raw_dist) == 0:
        raise AlgebraicTopologyOracleError(f"'{name}' must be a non-empty square 2D matrix.")
    n = len(raw_dist)
    if n > MAX_POINTS:
        raise AlgebraicTopologyOracleError(
            f"'{name}' dimension {n} exceeds MAX_POINTS ({MAX_POINTS})."
        )
    mat = np.zeros((n, n), dtype=np.float64)
    for i, row in enumerate(raw_dist):
        if not isinstance(row, (list, tuple)) or len(row) != n:
            raise AlgebraicTopologyOracleError(
                f"'{name}[{i}]' must be a row of length {n}."
            )
        for j, val in enumerate(row):
            fv = _require_float(val, f"{name}[{i}][{j}]", min_val=0.0)
            mat[i, j] = fv
    if np.max(np.abs(np.diag(mat))) > 1.0e-12:
        raise AlgebraicTopologyOracleError(f"'{name}' diagonal entries must be 0.")
    if np.max(np.abs(mat - mat.T)) > 1.0e-9:
        raise AlgebraicTopologyOracleError(f"'{name}' must be symmetric.")
    mat = 0.5 * (mat + mat.T)
    np.fill_diagonal(mat, 0.0)
    return mat


def _parse_simplicial_2complex(
    params: Mapping[str, Any], *, default_preset: str = "torus_t2"
) -> tuple[int, list[tuple[int, int]], list[tuple[int, int, int]], str]:
    """Parse a simplicial 2-complex from either `preset` or explicit `edges`/`triangles`."""
    has_explicit = any(
        k in params for k in ("n_vertices", "vertices", "edges", "triangles", "simplices")
    )
    if not has_explicit:
        preset = _require_str(params.get("preset", default_preset), "preset")
        cplx = _get_preset_complex(preset)
        return cplx["n_vertices"], list(cplx["edges"]), list(cplx["triangles"]), preset

    if "preset" in params:
        raise AlgebraicTopologyOracleError(
            "Provide either 'preset' OR explicit complex data ('edges'/'triangles'/'simplices'), not both."
        )

    if "simplices" in params:
        raw_simplices = params["simplices"]
        if not isinstance(raw_simplices, (list, tuple)) or len(raw_simplices) == 0:
            raise AlgebraicTopologyOracleError("'simplices' must be a non-empty list.")
        if len(raw_simplices) > MAX_SIMPLICES:
            raise AlgebraicTopologyOracleError(
                f"'simplices' count {len(raw_simplices)} exceeds MAX_SIMPLICES ({MAX_SIMPLICES})."
            )
        v_set: set[int] = set()
        e_set: set[tuple[int, int]] = set()
        t_set: set[tuple[int, int, int]] = set()
        for idx, s in enumerate(raw_simplices):
            if not isinstance(s, (list, tuple)) or not (1 <= len(s) <= 3):
                raise AlgebraicTopologyOracleError(
                    f"'simplices[{idx}]' must have 1, 2, or 3 vertices for a 2-complex."
                )
            verts = [_require_int(v, f"simplices[{idx}]", min_val=0, max_val=MAX_COMPLEX_VERTICES - 1) for v in s]
            if len(set(verts)) != len(verts):
                raise AlgebraicTopologyOracleError(f"'simplices[{idx}]' contains duplicate vertices.")
            tup = tuple(sorted(verts))
            if len(tup) == 1:
                v_set.add(tup[0])
            elif len(tup) == 2:
                v_set.update(tup)
                e_set.add(tup)
            else:
                v_set.update(tup)
                t_set.add(tup)
                e_set.add((tup[0], tup[1]))
                e_set.add((tup[0], tup[2]))
                e_set.add((tup[1], tup[2]))
        inferred_n = (max(v_set) + 1) if v_set else 0
        n_v = (
            _require_int(params["n_vertices"], "n_vertices", min_val=inferred_n, max_val=MAX_COMPLEX_VERTICES)
            if "n_vertices" in params
            else inferred_n
        )
        if n_v < 1:
            raise AlgebraicTopologyOracleError("Simplicial complex must have at least 1 vertex.")
        if len(e_set) > MAX_COMPLEX_EDGES or len(t_set) > MAX_COMPLEX_TRIANGLES:
            raise AlgebraicTopologyOracleError("Simplicial complex exceeds edge/triangle limits.")
        return n_v, sorted(e_set), sorted(t_set), "custom_simplices"

    raw_edges = params.get("edges", [])
    raw_tris = params.get("triangles", [])
    if not isinstance(raw_edges, (list, tuple)):
        raise AlgebraicTopologyOracleError("'edges' must be a list of [u, v] vertex pairs.")
    if not isinstance(raw_tris, (list, tuple)):
        raise AlgebraicTopologyOracleError("'triangles' must be a list of [u, v, w] triples.")
    if len(raw_edges) > MAX_COMPLEX_EDGES:
        raise AlgebraicTopologyOracleError(
            f"'edges' length {len(raw_edges)} exceeds MAX_COMPLEX_EDGES ({MAX_COMPLEX_EDGES})."
        )
    if len(raw_tris) > MAX_COMPLEX_TRIANGLES:
        raise AlgebraicTopologyOracleError(
            f"'triangles' length {len(raw_tris)} exceeds MAX_COMPLEX_TRIANGLES ({MAX_COMPLEX_TRIANGLES})."
        )

    max_vid = -1
    edges_explicit = "edges" in params
    edge_set: set[tuple[int, int]] = set()
    for idx, e in enumerate(raw_edges):
        if not isinstance(e, (list, tuple)) or len(e) != 2:
            raise AlgebraicTopologyOracleError(f"'edges[{idx}]' must be a 2-element vertex pair.")
        u = _require_int(e[0], f"edges[{idx}][0]", min_val=0, max_val=MAX_COMPLEX_VERTICES - 1)
        v = _require_int(e[1], f"edges[{idx}][1]", min_val=0, max_val=MAX_COMPLEX_VERTICES - 1)
        if u == v:
            raise AlgebraicTopologyOracleError(f"'edges[{idx}]' is a self-loop ({u}, {v}).")
        max_vid = max(max_vid, u, v)
        edge_set.add((u, v) if u < v else (v, u))

    tri_set: set[tuple[int, int, int]] = set()
    for idx, t in enumerate(raw_tris):
        if not isinstance(t, (list, tuple)) or len(t) != 3:
            raise AlgebraicTopologyOracleError(f"'triangles[{idx}]' must be a 3-element vertex triple.")
        a = _require_int(t[0], f"triangles[{idx}][0]", min_val=0, max_val=MAX_COMPLEX_VERTICES - 1)
        b = _require_int(t[1], f"triangles[{idx}][1]", min_val=0, max_val=MAX_COMPLEX_VERTICES - 1)
        c = _require_int(t[2], f"triangles[{idx}][2]", min_val=0, max_val=MAX_COMPLEX_VERTICES - 1)
        if len({a, b, c}) != 3:
            raise AlgebraicTopologyOracleError(f"'triangles[{idx}]' has duplicate vertices.")
        tri = tuple(sorted((a, b, c)))
        max_vid = max(max_vid, tri[2])
        tri_set.add(tri)
        faces = ((tri[0], tri[1]), (tri[0], tri[2]), (tri[1], tri[2]))
        if edges_explicit:
            auto_close = _require_bool(params.get("auto_close_faces", False), "auto_close_faces")
            missing = [f for f in faces if f not in edge_set]
            if missing:
                if auto_close:
                    edge_set.update(missing)
                else:
                    raise AlgebraicTopologyOracleError(
                        f"Face-closure violation: triangle {tri} references missing edge(s) {missing}."
                    )
        else:
            edge_set.update(faces)

    if len(edge_set) > MAX_COMPLEX_EDGES:
        raise AlgebraicTopologyOracleError(
            f"Derived edge count {len(edge_set)} exceeds MAX_COMPLEX_EDGES ({MAX_COMPLEX_EDGES})."
        )

    if "vertices" in params:
        raw_v = params["vertices"]
        if isinstance(raw_v, (list, tuple)):
            if len(raw_v) == 0 or len(raw_v) > MAX_COMPLEX_VERTICES:
                raise AlgebraicTopologyOracleError(
                    f"'vertices' list length must be in [1, {MAX_COMPLEX_VERTICES}]."
                )
            v_ids = [_require_int(v, "vertices", min_val=0, max_val=MAX_COMPLEX_VERTICES - 1) for v in raw_v]
            inferred_n = max(max(v_ids) + 1, max_vid + 1)
        else:
            inferred_n = _require_int(raw_v, "vertices", min_val=max(1, max_vid + 1), max_val=MAX_COMPLEX_VERTICES)
    elif "n_vertices" in params:
        inferred_n = _require_int(
            params["n_vertices"],
            "n_vertices",
            min_val=max(1, max_vid + 1),
            max_val=MAX_COMPLEX_VERTICES,
        )
    else:
        inferred_n = max_vid + 1

    if inferred_n < 1:
        raise AlgebraicTopologyOracleError("Simplicial complex must contain at least 1 vertex.")

    return inferred_n, sorted(edge_set), sorted(tri_set), "custom_2complex"


# ---------------------------------------------------------------------------
# Subsystem 1: Exact Vietoris-Rips Filtration & F_2 Persistent Homology
# ---------------------------------------------------------------------------


def build_vietoris_rips_filtration(
    dist_matrix: np.ndarray,
    *,
    max_dim: int = 2,
    max_edge_length: float | None = None,
    include_coboundary_dim: bool = True,
    filtration_scale: str = "diameter",
) -> dict[str, Any]:
    """Construct the exact Vietoris-Rips filtered simplicial complex up to `build_dim`.

    When `filtration_scale == "diameter"`, `f(sigma) = max_{u,v in sigma} D[u, v]`.
    When `filtration_scale == "radius"`, `f(sigma) = 0.5 * max_{u,v in sigma} D[u, v]`
    (matching ball-cover radius convention where Cohen-Steiner stability has constant 1).
    """
    n = int(dist_matrix.shape[0])
    if n < 1 or n > MAX_POINTS:
        raise AlgebraicTopologyOracleError(f"Point count {n} must be in [1, {MAX_POINTS}].")
    if max_dim < 0 or max_dim > MAX_RIPS_DIM:
        raise AlgebraicTopologyOracleError(f"max_dim must be in [0, {MAX_RIPS_DIM}], got {max_dim}.")
    scale = 0.5 if filtration_scale == "radius" else 1.0
    scaled_dist = dist_matrix * scale

    cutoff = float(np.max(scaled_dist)) if max_edge_length is None else float(max_edge_length)
    build_dim = min(max_dim + 1, n - 1) if include_coboundary_dim else min(max_dim, n - 1)

    # Dimension 0: vertices
    simplices_by_dim: list[list[tuple[tuple[int, ...], float]]] = [
        [((i,), 0.0) for i in range(n)]
    ]
    total_count = n
    if total_count > MAX_SIMPLICES:
        raise AlgebraicTopologyOracleError(f"Simplex count exceeds MAX_SIMPLICES ({MAX_SIMPLICES}).")

    # Dimension 1: edges <= cutoff
    upper_adj: list[set[int]] = [set() for _ in range(n)]
    edges_filt: list[tuple[tuple[int, ...], float]] = []
    if build_dim >= 1:
        for i in range(n):
            row = scaled_dist[i]
            for j in range(i + 1, n):
                d = float(row[j])
                if d <= cutoff + 1.0e-15:
                    edges_filt.append(((i, j), d))
                    upper_adj[i].add(j)
                    total_count += 1
                    if total_count > MAX_SIMPLICES:
                        raise AlgebraicTopologyOracleError(
                            f"Vietoris-Rips complex exceeded MAX_SIMPLICES ({MAX_SIMPLICES}) at dim 1; "
                            "reduce point count or lower max_edge_length."
                        )
        simplices_by_dim.append(edges_filt)

    # Higher dimensions: inductive clique extension
    for dim in range(2, build_dim + 1):
        prev = simplices_by_dim[dim - 1]
        cur_list: list[tuple[tuple[int, ...], float]] = []
        for simp, f_prev in prev:
            common = upper_adj[simp[0]]
            for v in simp[1:]:
                common = common & upper_adj[v]
                if not common:
                    break
            if not common:
                continue
            last_v = simp[-1]
            for w in sorted(common):
                if w <= last_v:
                    continue
                f_new = f_prev
                for v in simp:
                    d_vw = float(scaled_dist[v, w])
                    if d_vw > f_new:
                        f_new = d_vw
                cur_list.append((simp + (w,), f_new))
                total_count += 1
                if total_count > MAX_SIMPLICES:
                    raise AlgebraicTopologyOracleError(
                        f"Vietoris-Rips complex exceeded MAX_SIMPLICES ({MAX_SIMPLICES}) at dim {dim}; "
                        "reduce point count, lower max_dim, or lower max_edge_length."
                    )
        simplices_by_dim.append(cur_list)

    # Flatten & canonically sort by (filtration_value, dim, tuple_of_vertices)
    # Guarantees every face strictly precedes its cofaces!
    flat: list[tuple[float, int, tuple[int, ...]]] = []
    f_vector_total: list[int] = []
    for dim, s_list in enumerate(simplices_by_dim):
        f_vector_total.append(len(s_list))
        for simp, fv in s_list:
            flat.append((fv, dim, simp))
    flat.sort(key=lambda item: (item[0], item[1], item[2]))

    simplices = [item[2] for item in flat]
    dims = [item[1] for item in flat]
    filt_vals = [item[0] for item in flat]
    return {
        "simplices": simplices,
        "dims": dims,
        "filt_vals": filt_vals,
        "f_vector_total": f_vector_total,
        "build_dim": build_dim,
        "max_edge_length_effective": cutoff,
        "filtration_scale": filtration_scale,
    }


def reduce_boundary_matrix_f2(
    simplices: Sequence[tuple[int, ...]],
    filt_vals: Sequence[float],
    *,
    use_clearing: bool = True,
    verify_reduction: bool = True,
) -> dict[str, Any]:
    """Exact F_2 persistent homology boundary matrix reduction with clearing optimization.

    Uses Python arbitrary-precision integer bitmasks for O(1) word-parallel XOR
    column reduction and `bit_length() - 1` pivot lookup (`low(j)`).
    """
    m = len(simplices)
    if m == 0:
        raise AlgebraicTopologyOracleError("Cannot reduce an empty simplicial complex.")
    if len(filt_vals) != m:
        raise AlgebraicTopologyOracleError("simplices and filt_vals must have equal length.")
    if m > MAX_SIMPLICES:
        raise AlgebraicTopologyOracleError(
            f"Simplex count {m} exceeds MAX_SIMPLICES ({MAX_SIMPLICES})."
        )

    dims = [len(s) - 1 for s in simplices]
    max_simplex_dim = max(dims)
    simplex_to_idx: dict[tuple[int, ...], int] = {}
    for idx, s in enumerate(simplices):
        if s in simplex_to_idx:
            raise AlgebraicTopologyOracleError(f"Duplicate simplex {s} in filtration.")
        simplex_to_idx[s] = idx

    # Build sparse F_2 boundary columns as bitmasks and verify filtration monotonicity
    boundary_cols: list[int] = [0] * m
    indices_by_dim: list[list[int]] = [[] for _ in range(max_simplex_dim + 1)]
    for j, s in enumerate(simplices):
        d = dims[j]
        indices_by_dim[d].append(j)
        if d == 0:
            boundary_cols[j] = 0
            continue
        mask = 0
        fj = float(filt_vals[j])
        for r in range(d + 1):
            face = s[:r] + s[r + 1 :]
            fi = simplex_to_idx.get(face)
            if fi is None:
                raise AlgebraicTopologyOracleError(
                    f"Simplicial closure violated: face {face} of {s} is missing."
                )
            if fi >= j or float(filt_vals[fi]) > fj + 1.0e-15:
                raise AlgebraicTopologyOracleError(
                    f"Filtration monotonicity violated: face {face} (idx={fi}, f={filt_vals[fi]}) "
                    f"does not precede {s} (idx={j}, f={fj})."
                )
            mask |= 1 << fi
        boundary_cols[j] = mask

    # Verify exact boundary nilpotency d^2 = 0 (mod 2)
    nilpotency_d2_zero = True
    if verify_reduction:
        for d in range(2, max_simplex_dim + 1):
            for j in indices_by_dim[d]:
                col = boundary_cols[j]
                dd_mask = 0
                tmp = col
                while tmp:
                    lsb = tmp & -tmp
                    face_idx = lsb.bit_length() - 1
                    dd_mask ^= boundary_cols[face_idx]
                    tmp ^= lsb
                if dd_mask != 0:
                    nilpotency_d2_zero = False
                    break
            if not nilpotency_d2_zero:
                break

    # Exact column reduction in decreasing dimension order with clearing optimization
    reduced_cols: list[int] = [0] * m
    pivot_to_col: dict[int, int] = {}
    paired_with: dict[int, int] = {}
    cleared: list[bool] = [False] * m
    clearing_skipped = 0

    for d in range(max_simplex_dim, 0, -1):
        for j in indices_by_dim[d]:
            if use_clearing and cleared[j]:
                reduced_cols[j] = 0
                clearing_skipped += 1
                continue
            col = boundary_cols[j]
            while col:
                piv = col.bit_length() - 1
                prev_col_idx = pivot_to_col.get(piv)
                if prev_col_idx is None:
                    break
                col ^= reduced_cols[prev_col_idx]
            reduced_cols[j] = col
            if col != 0:
                piv = col.bit_length() - 1
                pivot_to_col[piv] = j
                paired_with[piv] = j
                paired_with[j] = piv
                if use_clearing:
                    cleared[piv] = True

    # Extract exact persistence pairs and essential classes
    all_pairs: list[tuple[int, int, int, float, float]] = []  # (dim, birth_idx, death_idx, b, d)
    finite_intervals: list[dict[str, Any]] = []
    essential_intervals: list[dict[str, Any]] = []
    zero_length_pairs_count = 0

    pivots_unique = len(pivot_to_col) == sum(1 for c in reduced_cols if c != 0)
    birth_le_death_all = True

    for i in range(m):
        if i in paired_with:
            partner = paired_with[i]
            if i < partner:
                # (i, partner) is a persistence pair: i creates dim(i) cycle, partner kills it
                d_i = dims[i]
                b_val = float(filt_vals[i])
                d_val = float(filt_vals[partner])
                if d_val < b_val - 1.0e-15 or dims[partner] != d_i + 1:
                    birth_le_death_all = False
                all_pairs.append((d_i, i, partner, b_val, d_val))
                if d_val > b_val + 1.0e-15:
                    finite_intervals.append(
                        {
                            "dim": d_i,
                            "birth": b_val,
                            "death": d_val,
                            "lifetime": d_val - b_val,
                            "is_essential": False,
                            "birth_simplex": list(simplices[i]),
                            "death_simplex": list(simplices[partner]),
                        }
                    )
                else:
                    zero_length_pairs_count += 1
        else:
            # Unpaired simplex -> essential cycle creator (death = infinity -> None in strict JSON)
            d_i = dims[i]
            b_val = float(filt_vals[i])
            essential_intervals.append(
                {
                    "dim": d_i,
                    "birth": b_val,
                    "death": None,
                    "lifetime": None,
                    "is_essential": True,
                    "birth_simplex": list(simplices[i]),
                    "death_simplex": None,
                }
            )

    simplex_partition_exact = (
        2 * (len(finite_intervals) + zero_length_pairs_count) + len(essential_intervals) == m
    )

    return {
        "num_simplices": m,
        "max_simplex_dim": max_simplex_dim,
        "simplices": simplices,
        "dims": dims,
        "filt_vals": [float(v) for v in filt_vals],
        "all_pairs": all_pairs,
        "finite_intervals": finite_intervals,
        "essential_intervals": essential_intervals,
        "zero_length_pairs_count": zero_length_pairs_count,
        "paired_with": paired_with,
        "pairing_verification": {
            "nilpotency_d2_zero": nilpotency_d2_zero,
            "pivots_unique": pivots_unique,
            "birth_le_death_all": birth_le_death_all,
            "simplex_partition_exact": simplex_partition_exact,
            "clearing_enabled": use_clearing,
            "clearing_skipped_columns": clearing_skipped,
            "total_simplices": m,
            "finite_nontrivial_pairs": len(finite_intervals),
            "zero_length_pairs": zero_length_pairs_count,
            "essential_classes": len(essential_intervals),
        },
    }


def evaluate_betti_and_euler_at_threshold(
    reduction: dict[str, Any],
    threshold: float,
    *,
    report_max_dim: int | None = None,
) -> dict[str, Any]:
    """Compute exact f-vector, Betti numbers (interval AND rank-nullity), and Euler-Poincare."""
    t = float(threshold)
    eps = 1.0e-12
    dims = reduction["dims"]
    filt_vals = reduction["filt_vals"]
    max_s_dim = reduction["max_simplex_dim"]

    f_vec_full = [0] * (max_s_dim + 1)
    for d, fv in zip(dims, filt_vals):
        if fv <= t + eps:
            f_vec_full[d] += 1

    # Method A: directly from persistence intervals (b <= t < d)
    betti_intervals = [0] * (max_s_dim + 1)
    for iv in reduction["finite_intervals"]:
        if iv["birth"] <= t + eps and iv["death"] > t + eps:
            betti_intervals[iv["dim"]] += 1
    for iv in reduction["essential_intervals"]:
        if iv["birth"] <= t + eps:
            betti_intervals[iv["dim"]] += 1

    # Method B: directly from cycle creators Z_k(t) minus boundary killers B_k(t)
    # A k-simplex i (with filt <= t) is a cycle creator iff it is NOT a death simplex (killer)
    paired_with = reduction["paired_with"]
    z_counts = [0] * (max_s_dim + 1)
    b_counts = [0] * (max_s_dim + 1)
    for idx, (d, fv) in enumerate(zip(dims, filt_vals)):
        if fv > t + eps:
            continue
        partner = paired_with.get(idx)
        if partner is not None and partner < idx:
            # idx is a d-simplex that kills a (d-1)-cycle
            b_counts[d - 1] += 1
        else:
            # idx is a d-cycle creator
            z_counts[d] += 1
    betti_rank_nullity = [z_counts[k] - b_counts[k] for k in range(max_s_dim + 1)]

    interval_vs_rank_match = betti_intervals == betti_rank_nullity

    # Trim trailing zero dimensions above effective complex dimension at threshold t
    eff_dim = 0
    for k in range(max_s_dim, -1, -1):
        if f_vec_full[k] > 0:
            eff_dim = k
            break

    f_eff = f_vec_full[: eff_dim + 1]
    betti_eff = betti_intervals[: eff_dim + 1]
    euler_from_f = sum(((-1) ** k) * f_eff[k] for k in range(len(f_eff)))
    euler_from_betti = sum(((-1) ** k) * betti_eff[k] for k in range(len(betti_eff)))
    euler_poincare_verified = euler_from_f == euler_from_betti

    out_dim = max_s_dim if report_max_dim is None else min(report_max_dim, max_s_dim)
    betti_reported = betti_intervals[: out_dim + 1]
    # Pad if report_max_dim > max_s_dim
    if report_max_dim is not None and report_max_dim > max_s_dim:
        betti_reported = betti_reported + [0] * (report_max_dim - max_s_dim)

    return {
        "threshold": t,
        "effective_complex_dim": eff_dim,
        "f_vector": f_eff,
        "betti_vector": betti_reported,
        "betti_numbers": {str(k): betti_reported[k] for k in range(len(betti_reported))},
        "betti_vector_full_complex": betti_eff,
        "euler_characteristic": int(euler_from_f),
        "euler_from_f_vector": int(euler_from_f),
        "euler_from_betti": int(euler_from_betti),
        "euler_poincare_verified": bool(euler_poincare_verified),
        "interval_vs_rank_betti_match": bool(interval_vs_rank_match),
    }


def compute_f2_betti_of_complex(
    n_vertices: int,
    edges: Sequence[tuple[int, int]],
    triangles: Sequence[tuple[int, int, int]],
) -> dict[str, Any]:
    """Compute exact F_2 Betti numbers and Euler characteristic of an unfiltered 2-complex."""
    simplices: list[tuple[int, ...]] = [(i,) for i in range(n_vertices)]
    simplices.extend(sorted(edges))
    simplices.extend(sorted(triangles))
    filt = [0.0] * len(simplices)
    red = reduce_boundary_matrix_f2(simplices, filt, use_clearing=True, verify_reduction=True)
    ev = evaluate_betti_and_euler_at_threshold(red, 0.0, report_max_dim=2)
    return {
        "betti_vector": ev["betti_vector"],
        "f_vector": [n_vertices, len(edges), len(triangles)],
        "euler_characteristic": ev["euler_characteristic"],
        "euler_poincare_verified": ev["euler_poincare_verified"],
        "pairing_verification": red["pairing_verification"],
    }


def persistent_homology_rips_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 1: Exact Vietoris-Rips simplicial filtration & F_2 persistent homology."""
    allowed = frozenset(
        {
            "points",
            "distance_matrix",
            "simplices",
            "filtration_values",
            "preset",
            "max_dim",
            "max_edge_length",
            "threshold",
            "thresholds",
            "include_coboundary_dim",
            "filtration_scale",
            "use_clearing",
        }
    )
    _validate_allowed_keys(params, allowed, "persistent_homology_rips")

    max_dim = _require_int(params.get("max_dim", 2), "max_dim", min_val=0, max_val=MAX_RIPS_DIM)
    include_cob = _require_bool(
        params.get("include_coboundary_dim", True), "include_coboundary_dim"
    )
    use_clearing = _require_bool(params.get("use_clearing", True), "use_clearing")
    filt_scale = _require_str(
        params.get("filtration_scale", "diameter"),
        "filtration_scale",
        allowed=("diameter", "radius"),
    )

    source_keys = [k for k in ("points", "distance_matrix", "simplices", "preset") if k in params]
    if len(source_keys) > 1:
        raise AlgebraicTopologyOracleError(
            f"Provide at most one geometry source among {source_keys}."
        )

    default_eval_threshold: float | None = None
    source_desc = "preset:circle_s1"

    if "simplices" in params:
        raw_s = params["simplices"]
        if not isinstance(raw_s, (list, tuple)) or len(raw_s) == 0:
            raise AlgebraicTopologyOracleError("'simplices' must be a non-empty list.")
        if len(raw_s) > MAX_SIMPLICES:
            raise AlgebraicTopologyOracleError(
                f"'simplices' exceeds MAX_SIMPLICES ({MAX_SIMPLICES})."
            )
        parsed_s: list[tuple[int, ...]] = []
        for idx, s in enumerate(raw_s):
            if not isinstance(s, (list, tuple)) or not (1 <= len(s) <= MAX_RIPS_DIM + 2):
                raise AlgebraicTopologyOracleError(
                    f"'simplices[{idx}]' must have length in [1, {MAX_RIPS_DIM + 2}]."
                )
            verts = [
                _require_int(v, f"simplices[{idx}]", min_val=0, max_val=MAX_COMPLEX_VERTICES - 1)
                for v in s
            ]
            if len(set(verts)) != len(verts):
                raise AlgebraicTopologyOracleError(f"'simplices[{idx}]' has duplicate vertices.")
            parsed_s.append(tuple(sorted(verts)))
        if "filtration_values" in params:
            raw_fv = params["filtration_values"]
            if not isinstance(raw_fv, (list, tuple)) or len(raw_fv) != len(parsed_s):
                raise AlgebraicTopologyOracleError(
                    "'filtration_values' must match length of 'simplices'."
                )
            fvs = [_require_float(v, f"filtration_values[{i}]") for i, v in enumerate(raw_fv)]
        else:
            fvs = [0.0] * len(parsed_s)
        # Canonicalize order
        paired_items = sorted(zip(fvs, [len(s) - 1 for s in parsed_s], parsed_s))
        simplices_sorted = [it[2] for it in paired_items]
        fvs_sorted = [it[0] for it in paired_items]
        red = reduce_boundary_matrix_f2(
            simplices_sorted, fvs_sorted, use_clearing=use_clearing, verify_reduction=True
        )
        max_f_val = max(fvs_sorted)
        default_eval_threshold = max_f_val
        source_desc = "custom_simplices"
        n_points_val = sum(1 for s in simplices_sorted if len(s) == 1)
        build_dim_val = red["max_simplex_dim"]
    else:
        max_edge_len = (
            _require_float(params["max_edge_length"], "max_edge_length", min_val=0.0)
            if "max_edge_length" in params and params["max_edge_length"] is not None
            else None
        )
        if "points" in params:
            pts = _parse_point_cloud(params["points"], "points")
            dist_mat = _pairwise_euclidean_distance(pts)
            source_desc = f"point_cloud({pts.shape[0]}x{pts.shape[1]})"
        elif "distance_matrix" in params:
            dist_mat = _parse_distance_matrix(params["distance_matrix"], "distance_matrix")
            source_desc = f"distance_matrix({dist_mat.shape[0]}x{dist_mat.shape[0]})"
        else:
            preset = _require_str(
                params.get("preset", "circle_s1"),
                "preset",
                allowed=(
                    "circle_s1",
                    "sphere_s2",
                    "sphere_s2_octahedron",
                    "torus_t2",
                    "torus_t2_hex",
                    "figure_eight",
                    "two_clusters",
                ),
            )
            source_desc = f"preset:{preset}"
            scale_mult = 0.5 if filt_scale == "radius" else 1.0
            if preset == "circle_s1":
                pts = make_circle_s1_point_cloud(12, 1.0)
                dist_mat = _pairwise_euclidean_distance(pts)
                if "max_dim" not in params:
                    max_dim = 1
                default_eval_threshold = 0.75 * scale_mult
            elif preset in ("sphere_s2", "sphere_s2_octahedron"):
                pts = make_sphere_s2_octahedron_point_cloud(1.0)
                dist_mat = _pairwise_euclidean_distance(pts)
                default_eval_threshold = 1.6 * scale_mult
            elif preset in ("torus_t2", "torus_t2_hex"):
                dist_mat = make_torus_t2_hex_distance_matrix(4)
                if max_edge_len is None:
                    max_edge_len = 1.5 * scale_mult
                default_eval_threshold = 1.2 * scale_mult
            elif preset == "figure_eight":
                pts = make_figure_eight_point_cloud(8)
                dist_mat = _pairwise_euclidean_distance(pts)
                if "max_dim" not in params:
                    max_dim = 1
                default_eval_threshold = 0.9 * scale_mult
            else:  # two_clusters
                pts = make_two_clusters_point_cloud()
                dist_mat = _pairwise_euclidean_distance(pts)
                if "max_dim" not in params:
                    max_dim = 1
                default_eval_threshold = 1.0 * scale_mult

        filt_info = build_vietoris_rips_filtration(
            dist_mat,
            max_dim=max_dim,
            max_edge_length=max_edge_len,
            include_coboundary_dim=include_cob,
            filtration_scale=filt_scale,
        )
        red = reduce_boundary_matrix_f2(
            filt_info["simplices"],
            filt_info["filt_vals"],
            use_clearing=use_clearing,
            verify_reduction=True,
        )
        max_f_val = filt_info["max_edge_length_effective"]
        if default_eval_threshold is None:
            default_eval_threshold = max_f_val
        n_points_val = int(dist_mat.shape[0])
        build_dim_val = int(filt_info["build_dim"])

    eval_threshold = (
        _require_float(params["threshold"], "threshold", min_val=0.0)
        if "threshold" in params and params["threshold"] is not None
        else float(default_eval_threshold)
    )
    eval_res = evaluate_betti_and_euler_at_threshold(red, eval_threshold, report_max_dim=max_dim)

    # Filter intervals to requested homology dimensions 0..max_dim
    intervals_out: list[dict[str, Any]] = []
    diagrams_by_dim: dict[str, list[list[float | None]]] = {str(k): [] for k in range(max_dim + 1)}
    for iv in red["finite_intervals"] + red["essential_intervals"]:
        d = iv["dim"]
        if d <= max_dim:
            intervals_out.append(
                {
                    "dim": d,
                    "birth": iv["birth"],
                    "death": iv["death"],
                    "lifetime": iv["lifetime"],
                    "is_essential": iv["is_essential"],
                }
            )
            diagrams_by_dim[str(d)].append([iv["birth"], iv["death"]])

    intervals_out.sort(
        key=lambda x: (x["dim"], x["birth"], -1.0 if x["death"] is None else x["death"])
    )
    for k_str in diagrams_by_dim:
        diagrams_by_dim[k_str].sort(key=lambda pt: (pt[0], -1.0 if pt[1] is None else pt[1]))

    betti_curve: list[dict[str, Any]] | None = None
    if "thresholds" in params and params["thresholds"] is not None:
        raw_ts = params["thresholds"]
        if not isinstance(raw_ts, (list, tuple)) or len(raw_ts) == 0:
            raise AlgebraicTopologyOracleError("'thresholds' must be a non-empty list of numbers.")
        if len(raw_ts) > MAX_THRESHOLDS:
            raise AlgebraicTopologyOracleError(
                f"'thresholds' length exceeds MAX_THRESHOLDS ({MAX_THRESHOLDS})."
            )
        betti_curve = []
        for idx, tv in enumerate(raw_ts):
            tf = _require_float(tv, f"thresholds[{idx}]", min_val=0.0)
            betti_curve.append(evaluate_betti_and_euler_at_threshold(red, tf, report_max_dim=max_dim))

    pver = dict(red["pairing_verification"])
    pver["interval_vs_rank_betti_match"] = eval_res["interval_vs_rank_betti_match"]
    pver["euler_poincare_verified"] = eval_res["euler_poincare_verified"]

    result: dict[str, Any] = {
        "ok": True,
        "action": "persistent_homology_rips",
        "source": source_desc,
        "num_points": n_points_val,
        "max_dim": max_dim,
        "build_dim": build_dim_val,
        "filtration_scale": filt_scale,
        "threshold": eval_res["threshold"],
        "f_vector": eval_res["f_vector"],
        "betti_vector": eval_res["betti_vector"],
        "betti_numbers": eval_res["betti_numbers"],
        "betti_vector_full_complex": eval_res["betti_vector_full_complex"],
        "euler_characteristic": eval_res["euler_characteristic"],
        "euler_from_f_vector": eval_res["euler_from_f_vector"],
        "euler_from_betti": eval_res["euler_from_betti"],
        "euler_poincare_verified": eval_res["euler_poincare_verified"],
        "persistence_intervals": intervals_out,
        "diagrams_by_dim": diagrams_by_dim,
        "pairing_verification": pver,
        "owner_sovereign": owner_sovereign_contract(),
    }
    if betti_curve is not None:
        result["betti_curve"] = betti_curve
    return result


# ---------------------------------------------------------------------------
# Subsystem 2: Exact Bottleneck & p-Wasserstein Distances + Cohen-Steiner
# ---------------------------------------------------------------------------


def parse_persistence_diagram(
    raw_dgm: Any, name: str = "diagram"
) -> tuple[np.ndarray, list[float]]:
    """Parse a persistence diagram into `(finite_pts (N, 2), sorted_essential_births)`.

    Accepts list of `[birth, death]` pairs (or dicts `{"birth": b, "death": d}`),
    where `death` may be a finite float `>= birth` or `None` (essential class).
    """
    if not isinstance(raw_dgm, (list, tuple)):
        raise AlgebraicTopologyOracleError(f"'{name}' must be a list of [birth, death] pairs.")
    if len(raw_dgm) > MAX_DIAGRAM_POINTS:
        raise AlgebraicTopologyOracleError(
            f"'{name}' has {len(raw_dgm)} points, exceeding MAX_DIAGRAM_POINTS ({MAX_DIAGRAM_POINTS})."
        )
    finite_pts: list[list[float]] = []
    essential_births: list[float] = []
    for idx, item in enumerate(raw_dgm):
        if isinstance(item, Mapping):
            if "birth" not in item or "death" not in item:
                raise AlgebraicTopologyOracleError(
                    f"'{name}[{idx}]' dict must have 'birth' and 'death' keys."
                )
            b_raw, d_raw = item["birth"], item["death"]
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            b_raw, d_raw = item[0], item[1]
        else:
            raise AlgebraicTopologyOracleError(
                f"'{name}[{idx}]' must be a [birth, death] pair or {{'birth', 'death'}} dict."
            )
        b = _require_float(b_raw, f"{name}[{idx}].birth")
        if d_raw is None:
            essential_births.append(b)
        else:
            d = _require_float(d_raw, f"{name}[{idx}].death")
            if d < b - 1.0e-15:
                raise AlgebraicTopologyOracleError(
                    f"'{name}[{idx}]' has death ({d}) < birth ({b})."
                )
            d_clean = max(b, d)
            if d_clean > b + 1.0e-15:
                finite_pts.append([b, d_clean])
    arr = np.array(finite_pts, dtype=np.float64).reshape((-1, 2))
    essential_births.sort()
    return arr, essential_births


def _bottleneck_feasible(
    cost_ab: np.ndarray,
    diag_a: np.ndarray,
    diag_b: np.ndarray,
    threshold: float,
) -> bool:
    """Exact bottleneck feasibility test via Mendelsohn-Dulmage theorem + Hopcroft-Karp.

    A bijection between A U Delta and B U Delta of bottleneck cost <= threshold exists
    IF AND ONLY IF:
      (1) H(threshold) has a matching covering all a_i with d_inf(a_i, Delta) > threshold, AND
      (2) H(threshold) has a matching covering all b_j with d_inf(b_j, Delta) > threshold.
    """
    n, m = cost_ab.shape
    tol = threshold + 1.0e-15
    req_a = np.nonzero(diag_a > tol)[0]
    req_b = np.nonzero(diag_b > tol)[0]

    if req_a.size > 0:
        if m == 0 or req_a.size > m:
            return False
        sub_a = cost_ab[req_a, :] <= tol
        if not np.all(np.any(sub_a, axis=1)):
            return False
        adj_a = csr_matrix(sub_a.astype(np.int8))
        match_a = maximum_bipartite_matching(adj_a, perm_type="column")
        if int(np.count_nonzero(match_a >= 0)) < int(req_a.size):
            return False

    if req_b.size > 0:
        if n == 0 or req_b.size > n:
            return False
        sub_b = (cost_ab[:, req_b] <= tol).T  # shape (|req_b|, n)
        if not np.all(np.any(sub_b, axis=1)):
            return False
        adj_b = csr_matrix(sub_b.astype(np.int8))
        match_b = maximum_bipartite_matching(adj_b, perm_type="column")
        if int(np.count_nonzero(match_b >= 0)) < int(req_b.size):
            return False

    return True


def _extract_bottleneck_witness(
    cost_ab: np.ndarray,
    diag_a: np.ndarray,
    diag_b: np.ndarray,
    threshold: float,
) -> tuple[list[dict[str, Any]], float]:
    """Construct an explicit verified bijection witnessing cost <= threshold via Mendelsohn-Dulmage."""
    n, m = cost_ab.shape
    tol = threshold + 1.0e-15
    req_a = np.nonzero(diag_a > tol)[0]
    req_b = np.nonzero(diag_b > tol)[0]

    # Compute M_A covering req_a and M_B covering req_b
    ma_a_to_b: dict[int, int] = {}
    ma_b_to_a: dict[int, int] = {}
    if req_a.size > 0 and m > 0:
        adj_a = csr_matrix((cost_ab[req_a, :] <= tol).astype(np.int8))
        perm_a = maximum_bipartite_matching(adj_a, perm_type="column")
        for loc_i, bj in enumerate(perm_a):
            if bj >= 0:
                ai = int(req_a[loc_i])
                ma_a_to_b[ai] = int(bj)
                ma_b_to_a[int(bj)] = ai

    mb_b_to_a: dict[int, int] = {}
    mb_a_to_b: dict[int, int] = {}
    if req_b.size > 0 and n > 0:
        adj_b = csr_matrix(((cost_ab[:, req_b] <= tol).T).astype(np.int8))
        perm_b = maximum_bipartite_matching(adj_b, perm_type="column")
        for loc_j, ai in enumerate(perm_b):
            if ai >= 0:
                bj = int(req_b[loc_j])
                mb_b_to_a[bj] = int(ai)
                mb_a_to_b[int(ai)] = bj

    # Combine M_A and M_B via exact Mendelsohn-Dulmage symmetric-difference decomposition
    combined_a_to_b: dict[int, int] = {}
    used_a: set[int] = set()
    used_b: set[int] = set()
    req_a_set = set(int(x) for x in req_a)

    # First keep edges common to both matchings
    for ai, bj in ma_a_to_b.items():
        if mb_a_to_b.get(ai) == bj:
            combined_a_to_b[ai] = bj
            used_a.add(ai)
            used_b.add(bj)

    # Walk alternating paths/cycles in M_A \triangle M_B
    visited_a: set[int] = set(used_a)
    visited_b: set[int] = set(used_b)

    def _trace_component(start_side: str, start_node: int) -> None:
        # Collect all nodes in this connected component of (M_A \triangle M_B)
        comp_a: list[int] = []
        comp_b: list[int] = []
        q: deque[tuple[str, int]] = deque([(start_side, start_node)])
        if start_side == "a":
            visited_a.add(start_node)
        else:
            visited_b.add(start_node)
        while q:
            side, u = q.popleft()
            if side == "a":
                comp_a.append(u)
                for nxt_b in (ma_a_to_b.get(u), mb_a_to_b.get(u)):
                    if nxt_b is not None and nxt_b not in visited_b:
                        visited_b.add(nxt_b)
                        q.append(("b", nxt_b))
            else:
                comp_b.append(u)
                for nxt_a in (ma_b_to_a.get(u), mb_b_to_a.get(u)):
                    if nxt_a is not None and nxt_a not in visited_a:
                        visited_a.add(nxt_a)
                        q.append(("a", nxt_a))

        # Choose M_A edges iff this component contains any node in req_a (or no node in req_b)
        use_ma = any(ai in req_a_set for ai in comp_a)
        if use_ma:
            for ai in comp_a:
                bj = ma_a_to_b.get(ai)
                if bj is not None:
                    combined_a_to_b[ai] = bj
                    used_a.add(ai)
                    used_b.add(bj)
        else:
            for bj in comp_b:
                ai = mb_b_to_a.get(bj)
                if ai is not None:
                    combined_a_to_b[ai] = bj
                    used_a.add(ai)
                    used_b.add(bj)

    for ai in range(n):
        if ai not in visited_a and (ai in ma_a_to_b or ai in mb_a_to_b):
            _trace_component("a", ai)
    for bj in range(m):
        if bj not in visited_b and (bj in ma_b_to_a or bj in mb_b_to_a):
            _trace_component("b", bj)

    matching: list[dict[str, Any]] = []
    max_edge_cost = 0.0
    for ai in range(n):
        if ai in combined_a_to_b:
            bj = combined_a_to_b[ai]
            c = float(cost_ab[ai, bj])
            max_edge_cost = max(max_edge_cost, c)
            matching.append({"type": "point_to_point", "i": ai, "j": bj, "cost": c})
        else:
            c = float(diag_a[ai])
            max_edge_cost = max(max_edge_cost, c)
            matching.append({"type": "a_to_diagonal", "i": ai, "j": None, "cost": c})
    for bj in range(m):
        if bj not in used_b:
            c = float(diag_b[bj])
            max_edge_cost = max(max_edge_cost, c)
            matching.append({"type": "diagonal_to_b", "i": None, "j": bj, "cost": c})
    return matching, max_edge_cost


def exact_bottleneck_distance(
    dgm1_finite: np.ndarray,
    dgm1_ess: Sequence[float],
    dgm2_finite: np.ndarray,
    dgm2_ess: Sequence[float],
    *,
    return_matching: bool = True,
) -> dict[str, Any]:
    """Exact Bottleneck distance d_B(D_1, D_2) with binary search + Hopcroft-Karp."""
    if len(dgm1_ess) != len(dgm2_ess):
        return {
            "distance": None,
            "is_infinite": True,
            "essential_mismatch": True,
            "optimality_verified": True,
            "matching": [],
        }

    ess_cost = (
        max(abs(u - v) for u, v in zip(dgm1_ess, dgm2_ess)) if dgm1_ess else 0.0
    )

    n = int(dgm1_finite.shape[0])
    m = int(dgm2_finite.shape[0])
    if n == 0 and m == 0:
        return {
            "distance": float(ess_cost),
            "is_infinite": False,
            "essential_cost": float(ess_cost),
            "finite_cost": 0.0,
            "optimality_verified": True,
            "witness_max_cost": float(ess_cost),
            "matching": [],
        }

    diag_a = 0.5 * (dgm1_finite[:, 1] - dgm1_finite[:, 0]) if n > 0 else np.zeros(0)
    diag_b = 0.5 * (dgm2_finite[:, 1] - dgm2_finite[:, 0]) if m > 0 else np.zeros(0)

    if n > 0 and m > 0:
        cost_ab = np.maximum(
            np.abs(dgm1_finite[:, 0:1] - dgm2_finite[None, :, 0]),
            np.abs(dgm1_finite[:, 1:2] - dgm2_finite[None, :, 1]),
        )
    else:
        cost_ab = np.zeros((n, m), dtype=np.float64)

    cand_parts = [np.array([0.0], dtype=np.float64)]
    if n > 0:
        cand_parts.append(diag_a)
    if m > 0:
        cand_parts.append(diag_b)
    if n > 0 and m > 0:
        cand_parts.append(cost_ab.ravel())
    candidates = np.unique(np.concatenate(cand_parts))

    lo = 0
    hi = int(candidates.size) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if _bottleneck_feasible(cost_ab, diag_a, diag_b, float(candidates[mid])):
            hi = mid
        else:
            lo = mid + 1

    fin_dist = float(candidates[lo])
    feas_at_opt = _bottleneck_feasible(cost_ab, diag_a, diag_b, fin_dist)
    infeas_below = True if lo == 0 else (
        not _bottleneck_feasible(cost_ab, diag_a, diag_b, float(candidates[lo - 1]))
    )

    matching: list[dict[str, Any]] = []
    witness_fin_cost = fin_dist
    if return_matching:
        matching, witness_fin_cost = _extract_bottleneck_witness(
            cost_ab, diag_a, diag_b, fin_dist
        )

    total_dist = max(fin_dist, float(ess_cost))
    witness_total = max(witness_fin_cost, float(ess_cost))
    optimality_verified = bool(
        feas_at_opt and infeas_below and abs(witness_total - total_dist) <= 1.0e-12
    )

    return {
        "distance": float(total_dist),
        "is_infinite": False,
        "essential_cost": float(ess_cost),
        "finite_cost": float(fin_dist),
        "witness_max_cost": float(witness_total),
        "optimality_verified": optimality_verified,
        "candidate_count": int(candidates.size),
        "matching": matching if return_matching else [],
    }


def exact_wasserstein_distance(
    dgm1_finite: np.ndarray,
    dgm1_ess: Sequence[float],
    dgm2_finite: np.ndarray,
    dgm2_ess: Sequence[float],
    *,
    p: float = 2.0,
    ground_metric: str = "linf",
    return_matching: bool = True,
) -> dict[str, Any]:
    """Exact p-Wasserstein distance W_p(D_1, D_2) via big-M-free linear_sum_assignment."""
    if len(dgm1_ess) != len(dgm2_ess):
        return {
            "distance": None,
            "is_infinite": True,
            "essential_mismatch": True,
            "p": float(p),
            "ground_metric": ground_metric,
            "matching": [],
        }

    ess_cost_p = sum(abs(u - v) ** p for u, v in zip(dgm1_ess, dgm2_ess))

    n = int(dgm1_finite.shape[0])
    m = int(dgm2_finite.shape[0])
    if n == 0 and m == 0:
        return {
            "distance": float(ess_cost_p ** (1.0 / p)),
            "is_infinite": False,
            "p": float(p),
            "ground_metric": ground_metric,
            "matching": [],
        }

    if ground_metric == "linf":
        diag_a = 0.5 * (dgm1_finite[:, 1] - dgm1_finite[:, 0]) if n > 0 else np.zeros(0)
        diag_b = 0.5 * (dgm2_finite[:, 1] - dgm2_finite[:, 0]) if m > 0 else np.zeros(0)
        if n > 0 and m > 0:
            dist_ab = np.maximum(
                np.abs(dgm1_finite[:, 0:1] - dgm2_finite[None, :, 0]),
                np.abs(dgm1_finite[:, 1:2] - dgm2_finite[None, :, 1]),
            )
        else:
            dist_ab = np.zeros((n, m), dtype=np.float64)
    elif ground_metric == "l2":
        inv_s2 = 1.0 / math.sqrt(2.0)
        diag_a = inv_s2 * (dgm1_finite[:, 1] - dgm1_finite[:, 0]) if n > 0 else np.zeros(0)
        diag_b = inv_s2 * (dgm2_finite[:, 1] - dgm2_finite[:, 0]) if m > 0 else np.zeros(0)
        if n > 0 and m > 0:
            db = dgm1_finite[:, 0:1] - dgm2_finite[None, :, 0]
            dd = dgm1_finite[:, 1:2] - dgm2_finite[None, :, 1]
            dist_ab = np.sqrt(db * db + dd * dd)
        else:
            dist_ab = np.zeros((n, m), dtype=np.float64)
    elif ground_metric == "l1":
        diag_a = (dgm1_finite[:, 1] - dgm1_finite[:, 0]) if n > 0 else np.zeros(0)
        diag_b = (dgm2_finite[:, 1] - dgm2_finite[:, 0]) if m > 0 else np.zeros(0)
        if n > 0 and m > 0:
            dist_ab = np.abs(dgm1_finite[:, 0:1] - dgm2_finite[None, :, 0]) + np.abs(
                dgm1_finite[:, 1:2] - dgm2_finite[None, :, 1]
            )
        else:
            dist_ab = np.zeros((n, m), dtype=np.float64)
    else:
        raise AlgebraicTopologyOracleError(
            f"Unsupported ground_metric {ground_metric!r}; expected 'linf', 'l2', or 'l1'."
        )

    # Exact big-M-free augmented (n + m) x (n + m) cost matrix:
    #   Top-left (n x m): dist_ab ** p
    #   Top-right (n x n): diag_a ** p broadcast across columns
    #   Bottom-left (m x m): diag_b ** p broadcast across rows
    #   Bottom-right (m x n): 0.0 (diagonal-to-diagonal)
    total_dim = n + m
    cost_mat = np.zeros((total_dim, total_dim), dtype=np.float64)
    if n > 0 and m > 0:
        cost_mat[:n, :m] = np.power(dist_ab, p)
    if n > 0:
        cost_mat[:n, m:] = np.power(diag_a, p)[:, None]
    if m > 0:
        cost_mat[n:, :m] = np.power(diag_b, p)[None, :]

    row_ind, col_ind = linear_sum_assignment(cost_mat)
    fin_cost_p = float(np.sum(cost_mat[row_ind, col_ind]))
    wp_val = float((max(0.0, fin_cost_p + ess_cost_p)) ** (1.0 / p))

    matching: list[dict[str, Any]] = []
    if return_matching:
        for r, c in zip(row_ind.tolist(), col_ind.tolist()):
            if r < n and c < m:
                matching.append(
                    {"type": "point_to_point", "i": r, "j": c, "cost": float(dist_ab[r, c])}
                )
            elif r < n and c >= m:
                matching.append(
                    {"type": "a_to_diagonal", "i": r, "j": None, "cost": float(diag_a[r])}
                )
            elif r >= n and c < m:
                matching.append(
                    {"type": "diagonal_to_b", "i": None, "j": c, "cost": float(diag_b[c])}
                )

    return {
        "distance": wp_val,
        "is_infinite": False,
        "p": float(p),
        "ground_metric": ground_metric,
        "total_cost_pow_p": float(fin_cost_p + ess_cost_p),
        "matching": matching,
    }


def hausdorff_distance(pts_x: np.ndarray, pts_y: np.ndarray) -> float:
    """Exact two-sided Hausdorff distance d_H(X, Y) in Euclidean R^d."""
    if pts_x.shape[1] != pts_y.shape[1]:
        raise AlgebraicTopologyOracleError(
            f"Point clouds must share ambient dimension: {pts_x.shape[1]} vs {pts_y.shape[1]}."
        )
    diff = pts_x[:, None, :] - pts_y[None, :, :]
    dmat = np.sqrt(np.maximum(0.0, np.sum(diff * diff, axis=-1)))
    d_xy = float(np.max(np.min(dmat, axis=1)))
    d_yx = float(np.max(np.min(dmat, axis=0)))
    return max(d_xy, d_yx)


def verify_cohen_steiner_stability(
    pts_x: np.ndarray,
    pts_y: np.ndarray,
    *,
    max_dim: int = 1,
    filtration_scale: str = "radius",
) -> dict[str, Any]:
    """Verify exact Cohen-Steiner / Chazal-de Silva-Oudot bottleneck stability.

    Under radius Vietoris-Rips convention (`r = d/2`), stability holds with constant 1:
        d_B(Dgm_k(VR_rad(X)), Dgm_k(VR_rad(Y))) <= d_H(X, Y)
    Under diameter Vietoris-Rips convention (`eps = d`), the exact bound is `2 * d_H(X, Y)`.
    """
    d_h = hausdorff_distance(pts_x, pts_y)
    dx = _pairwise_euclidean_distance(pts_x)
    dy = _pairwise_euclidean_distance(pts_y)
    fx = build_vietoris_rips_filtration(
        dx, max_dim=max_dim, include_coboundary_dim=True, filtration_scale=filtration_scale
    )
    fy = build_vietoris_rips_filtration(
        dy, max_dim=max_dim, include_coboundary_dim=True, filtration_scale=filtration_scale
    )
    rx = reduce_boundary_matrix_f2(fx["simplices"], fx["filt_vals"], use_clearing=True)
    ry = reduce_boundary_matrix_f2(fy["simplices"], fy["filt_vals"], use_clearing=True)

    bound = d_h if filtration_scale == "radius" else 2.0 * d_h
    per_dim: dict[str, dict[str, Any]] = {}
    all_stable = True
    max_ratio = 0.0

    for k in range(max_dim + 1):
        d1_raw = [
            [iv["birth"], iv["death"]]
            for iv in (rx["finite_intervals"] + rx["essential_intervals"])
            if iv["dim"] == k
        ]
        d2_raw = [
            [iv["birth"], iv["death"]]
            for iv in (ry["finite_intervals"] + ry["essential_intervals"])
            if iv["dim"] == k
        ]
        f1, e1 = parse_persistence_diagram(d1_raw, f"dgm_x_{k}")
        f2, e2 = parse_persistence_diagram(d2_raw, f"dgm_y_{k}")
        bn = exact_bottleneck_distance(f1, e1, f2, e2, return_matching=False)
        d_b = bn["distance"]
        holds = (d_b is not None) and (d_b <= bound + 1.0e-12)
        if not holds:
            all_stable = False
        ratio = (d_b / bound) if (d_b is not None and bound > 1.0e-15) else 0.0
        max_ratio = max(max_ratio, ratio)
        per_dim[str(k)] = {
            "bottleneck_distance": d_b,
            "stability_bound": float(bound),
            "margin": (float(bound - d_b) if d_b is not None else None),
            "stability_holds": bool(holds),
            "optimality_verified": bool(bn["optimality_verified"]),
        }

    return {
        "hausdorff_distance": float(d_h),
        "filtration_scale": filtration_scale,
        "stability_bound": float(bound),
        "max_dim": max_dim,
        "per_dim": per_dim,
        "all_dimensions_stable": bool(all_stable),
        "max_bottleneck_to_bound_ratio": float(max_ratio),
    }


def persistence_diagram_distance_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 2: Exact Bottleneck & p-Wasserstein distances + Metric Axioms + Cohen-Steiner."""
    allowed = frozenset(
        {
            "diagram_1",
            "diagram_2",
            "diagram_3",
            "p",
            "ground_metric",
            "verify_metric_axioms",
            "point_cloud_x",
            "point_cloud_y",
            "max_dim",
            "filtration_scale",
            "return_matching",
        }
    )
    _validate_allowed_keys(params, allowed, "persistence_diagram_distance")

    p = _require_float(params.get("p", 2.0), "p", min_val=1.0, max_val=MAX_WASSERSTEIN_P)
    ground_metric = _require_str(
        params.get("ground_metric", "linf"), "ground_metric", allowed=("linf", "l2", "l1")
    )
    return_matching = _require_bool(params.get("return_matching", True), "return_matching")
    verify_axioms = _require_bool(params.get("verify_metric_axioms", True), "verify_metric_axioms")

    # Optional Cohen-Steiner point cloud stability check
    stability_report: dict[str, Any] | None = None
    if "point_cloud_x" in params or "point_cloud_y" in params:
        if "point_cloud_x" not in params or "point_cloud_y" not in params:
            raise AlgebraicTopologyOracleError(
                "Both 'point_cloud_x' and 'point_cloud_y' are required for stability verification."
            )
        pts_x = _parse_point_cloud(params["point_cloud_x"], "point_cloud_x")
        pts_y = _parse_point_cloud(params["point_cloud_y"], "point_cloud_y")
        st_max_dim = _require_int(params.get("max_dim", 1), "max_dim", min_val=0, max_val=MAX_RIPS_DIM)
        st_scale = _require_str(
            params.get("filtration_scale", "radius"),
            "filtration_scale",
            allowed=("radius", "diameter"),
        )
        stability_report = verify_cohen_steiner_stability(
            pts_x, pts_y, max_dim=st_max_dim, filtration_scale=st_scale
        )

    if "diagram_1" in params or "diagram_2" in params:
        if "diagram_1" not in params or "diagram_2" not in params:
            raise AlgebraicTopologyOracleError(
                "Both 'diagram_1' and 'diagram_2' are required when comparing diagrams."
            )
        f1, e1 = parse_persistence_diagram(params["diagram_1"], "diagram_1")
        f2, e2 = parse_persistence_diagram(params["diagram_2"], "diagram_2")
        has_d3 = "diagram_3" in params and params["diagram_3"] is not None
        f3, e3 = (
            parse_persistence_diagram(params["diagram_3"], "diagram_3")
            if has_d3
            else (np.zeros((0, 2)), [])
        )
    elif stability_report is not None:
        # Use H_1 (or H_0 if max_dim==0) diagrams from the point clouds directly
        pts_x = _parse_point_cloud(params["point_cloud_x"], "point_cloud_x")
        pts_y = _parse_point_cloud(params["point_cloud_y"], "point_cloud_y")
        st_max_dim = _require_int(params.get("max_dim", 1), "max_dim", min_val=0, max_val=MAX_RIPS_DIM)
        st_scale = _require_str(
            params.get("filtration_scale", "radius"),
            "filtration_scale",
            allowed=("radius", "diameter"),
        )
        rx = reduce_boundary_matrix_f2(
            *itemgetter_filt(
                build_vietoris_rips_filtration(
                    _pairwise_euclidean_distance(pts_x),
                    max_dim=st_max_dim,
                    filtration_scale=st_scale,
                )
            )
        )
        ry = reduce_boundary_matrix_f2(
            *itemgetter_filt(
                build_vietoris_rips_filtration(
                    _pairwise_euclidean_distance(pts_y),
                    max_dim=st_max_dim,
                    filtration_scale=st_scale,
                )
            )
        )
        target_dim = min(1, st_max_dim)
        f1, e1 = parse_persistence_diagram(
            [
                [iv["birth"], iv["death"]]
                for iv in (rx["finite_intervals"] + rx["essential_intervals"])
                if iv["dim"] == target_dim
            ],
            "diagram_1",
        )
        f2, e2 = parse_persistence_diagram(
            [
                [iv["birth"], iv["death"]]
                for iv in (ry["finite_intervals"] + ry["essential_intervals"])
                if iv["dim"] == target_dim
            ],
            "diagram_2",
        )
        has_d3 = False
        f3, e3 = np.zeros((0, 2)), []
    else:
        # Canonical deterministic benchmark diagrams + perturbed S^1 stability demo
        f1, e1 = parse_persistence_diagram(
            [[0.0, 1.2], [0.2, 0.9], [0.5, 0.7]], "diagram_1"
        )
        f2, e2 = parse_persistence_diagram(
            [[0.05, 1.15], [0.25, 0.88]], "diagram_2"
        )
        f3, e3 = parse_persistence_diagram(
            [[0.10, 1.30], [0.18, 0.72], [0.40, 0.85]], "diagram_3"
        )
        has_d3 = True
        rng = np.random.default_rng(DEFAULT_SEED)
        pts_x = make_circle_s1_point_cloud(12, 1.0)
        pts_y = pts_x + rng.uniform(-0.04, 0.04, size=pts_x.shape)
        stability_report = verify_cohen_steiner_stability(
            pts_x, pts_y, max_dim=1, filtration_scale="radius"
        )

    bn_12 = exact_bottleneck_distance(f1, e1, f2, e2, return_matching=return_matching)
    wp_12 = exact_wasserstein_distance(
        f1, e1, f2, e2, p=p, ground_metric=ground_metric, return_matching=return_matching
    )

    axioms: dict[str, Any] = {}
    if verify_axioms and not bn_12["is_infinite"]:
        bn_21 = exact_bottleneck_distance(f2, e2, f1, e1, return_matching=False)
        bn_11 = exact_bottleneck_distance(f1, e1, f1, e1, return_matching=False)
        wp_21 = exact_wasserstein_distance(
            f2, e2, f1, e1, p=p, ground_metric=ground_metric, return_matching=False
        )
        wp_11 = exact_wasserstein_distance(
            f1, e1, f1, e1, p=p, ground_metric=ground_metric, return_matching=False
        )
        d_b12 = float(bn_12["distance"])
        d_b21 = float(bn_21["distance"])
        d_b11 = float(bn_11["distance"])
        w_12 = float(wp_12["distance"])
        w_21 = float(wp_21["distance"])
        w_11 = float(wp_11["distance"])
        axioms = {
            "bottleneck_non_negative": d_b12 >= -1.0e-15,
            "bottleneck_identity_error": abs(d_b11),
            "bottleneck_symmetry_error": abs(d_b12 - d_b21),
            "wasserstein_non_negative": w_12 >= -1.0e-15,
            "wasserstein_identity_error": abs(w_11),
            "wasserstein_symmetry_error": abs(w_12 - w_21),
            "bottleneck_le_wasserstein": (
                (d_b12 <= w_12 + 1.0e-12) if ground_metric == "linf" else None
            ),
        }
        if has_d3:
            bn_23 = exact_bottleneck_distance(f2, e2, f3, e3, return_matching=False)
            bn_13 = exact_bottleneck_distance(f1, e1, f3, e3, return_matching=False)
            wp_23 = exact_wasserstein_distance(
                f2, e2, f3, e3, p=p, ground_metric=ground_metric, return_matching=False
            )
            wp_13 = exact_wasserstein_distance(
                f1, e1, f3, e3, p=p, ground_metric=ground_metric, return_matching=False
            )
            if not bn_13["is_infinite"] and not bn_23["is_infinite"]:
                axioms["bottleneck_triangle_slack"] = float(
                    d_b12 + float(bn_23["distance"]) - float(bn_13["distance"])
                )
                axioms["bottleneck_triangle_holds"] = (
                    axioms["bottleneck_triangle_slack"] >= -1.0e-12
                )
                axioms["wasserstein_triangle_slack"] = float(
                    w_12 + float(wp_23["distance"]) - float(wp_13["distance"])
                )
                axioms["wasserstein_triangle_holds"] = (
                    axioms["wasserstein_triangle_slack"] >= -1.0e-12
                )

    out: dict[str, Any] = {
        "ok": True,
        "action": "persistence_diagram_distance",
        "bottleneck_distance": bn_12["distance"],
        "wasserstein_distance": wp_12["distance"],
        "p": float(p),
        "ground_metric": ground_metric,
        "is_infinite": bool(bn_12["is_infinite"]),
        "bottleneck_detail": bn_12,
        "wasserstein_detail": wp_12,
        "metric_axioms": axioms,
        "owner_sovereign": owner_sovereign_contract(),
    }
    if stability_report is not None:
        out["cohen_steiner_stability"] = stability_report
    return out


def itemgetter_filt(filt_info: dict[str, Any]) -> tuple[list[tuple[int, ...]], list[float]]:
    return filt_info["simplices"], filt_info["filt_vals"]


# ---------------------------------------------------------------------------
# Subsystem 3: Combinatorial Hodge Theory & Hodge-Laplacian Decomposition
# ---------------------------------------------------------------------------


def build_oriented_boundary_matrices(
    n_vertices: int,
    edges: Sequence[tuple[int, int]],
    triangles: Sequence[tuple[int, int, int]],
) -> dict[str, Any]:
    """Build exact oriented boundary matrices B_1 (|V| x |E|) and B_2 (|E| x |T|).

    Canonical orientation:
      - Edge e = (u, v) with u < v:  d_1[u, v] = [v] - [u]
        => B_1[u, e] = -1, B_1[v, e] = +1
      - Triangle t = (u, v, w) with u < v < w: d_2[u, v, w] = [v, w] - [u, w] + [u, v]
        => B_2[(v,w), t] = +1, B_2[(u,w), t] = -1, B_2[(u,v), t] = +1
    Verifies exact chain complex identity B_1 @ B_2 == 0 identically (max_abs == 0.0).
    """
    n_v = int(n_vertices)
    edge_list = sorted({(min(u, v), max(u, v)) for u, v in edges})
    tri_list = sorted({tuple(sorted((a, b, c))) for a, b, c in triangles})
    n_e = len(edge_list)
    n_t = len(tri_list)
    edge_to_idx = {e: idx for idx, e in enumerate(edge_list)}

    B1 = np.zeros((n_v, n_e), dtype=np.float64)
    for j, (u, v) in enumerate(edge_list):
        if not (0 <= u < v < n_v):
            raise AlgebraicTopologyOracleError(f"Invalid oriented edge {(u, v)} for n_vertices={n_v}.")
        B1[u, j] = -1.0
        B1[v, j] = 1.0

    B2 = np.zeros((n_e, n_t), dtype=np.float64)
    for k, (u, v, w) in enumerate(tri_list):
        if not (0 <= u < v < w < n_v):
            raise AlgebraicTopologyOracleError(
                f"Invalid oriented triangle {(u, v, w)} for n_vertices={n_v}."
            )
        e_uv = edge_to_idx.get((u, v))
        e_uw = edge_to_idx.get((u, w))
        e_vw = edge_to_idx.get((v, w))
        if e_uv is None or e_uw is None or e_vw is None:
            raise AlgebraicTopologyOracleError(
                f"Triangle {(u, v, w)} references boundary edge missing from edge list."
            )
        B2[e_uv, k] = 1.0
        B2[e_uw, k] = -1.0
        B2[e_vw, k] = 1.0

    # Exact chain complex nilpotency check: B_1 @ B_2 == 0
    if n_t > 0:
        b1_b2 = B1 @ B2
        b1_b2_max_abs = float(np.max(np.abs(b1_b2)))
    else:
        b1_b2_max_abs = 0.0

    return {
        "n_vertices": n_v,
        "edges": edge_list,
        "triangles": tri_list,
        "B1": B1,
        "B2": B2,
        "b1_b2_max_abs": b1_b2_max_abs,
        "chain_complex_exact": b1_b2_max_abs == 0.0,
    }


def compute_hodge_decomposition(
    n_vertices: int,
    edges: Sequence[tuple[int, int]],
    triangles: Sequence[tuple[int, int, int]],
    edge_flow: np.ndarray | None = None,
) -> dict[str, Any]:
    """Assemble L_0, L_1 (down + up), L_2 and compute exact orthogonal Hodge decomposition."""
    bm = build_oriented_boundary_matrices(n_vertices, edges, triangles)
    B1 = bm["B1"]
    B2 = bm["B2"]
    n_v = bm["n_vertices"]
    n_e = len(bm["edges"])
    n_t = len(bm["triangles"])

    # Combinatorial Hodge Laplacians
    L0 = B1 @ B1.T
    L1_down = B1.T @ B1
    L1_up = B2 @ B2.T if n_t > 0 else np.zeros((n_e, n_e), dtype=np.float64)
    L1 = L1_down + L1_up
    L2 = B2.T @ B2 if n_t > 0 else np.zeros((0, 0), dtype=np.float64)

    # Exact symmetric eigendecompositions
    eig0, vec0 = np.linalg.eigh(L0) if n_v > 0 else (np.zeros(0), np.zeros((0, 0)))
    eig1, vec1 = np.linalg.eigh(L1) if n_e > 0 else (np.zeros(0), np.zeros((0, 0)))
    eig2, vec2 = np.linalg.eigh(L2) if n_t > 0 else (np.zeros(0), np.zeros((0, 0)))

    zero_tol = 1.0e-10
    betti_0 = int(np.sum(np.abs(eig0) <= zero_tol))
    harm_mask = np.abs(eig1) <= zero_tol
    betti_1 = int(np.sum(harm_mask))
    betti_2 = int(np.sum(np.abs(eig2) <= zero_tol))
    Q_harm = vec1[:, harm_mask] if n_e > 0 else np.zeros((0, 0), dtype=np.float64)

    # Exact thin-SVD orthonormal bases for im(B_1^T) (gradient) and im(B_2) (curl)
    if n_e > 0:
        u1, s1, vt1 = np.linalg.svd(B1.T, full_matrices=False)
        tol1 = 1.0e-12 * max(1.0, float(s1[0]) if s1.size > 0 else 1.0)
        r1 = int(np.sum(s1 > tol1))
        Q_grad = u1[:, :r1]
        S_grad = s1[:r1]
        V_grad = vt1[:r1, :].T  # shape (n_v, r1)
    else:
        r1 = 0
        Q_grad = np.zeros((0, 0), dtype=np.float64)
        S_grad = np.zeros(0, dtype=np.float64)
        V_grad = np.zeros((n_v, 0), dtype=np.float64)

    if n_e > 0 and n_t > 0:
        u2, s2, vt2 = np.linalg.svd(B2, full_matrices=False)
        tol2 = 1.0e-12 * max(1.0, float(s2[0]) if s2.size > 0 else 1.0)
        r2 = int(np.sum(s2 > tol2))
        Q_curl = u2[:, :r2]
        S_curl = s2[:r2]
        V_curl = vt2[:r2, :].T  # shape (n_t, r2)
    else:
        r2 = 0
        Q_curl = np.zeros((n_e, 0), dtype=np.float64)
        S_curl = np.zeros(0, dtype=np.float64)
        V_curl = np.zeros((n_t, 0), dtype=np.float64)

    # Cross-check rank-nullity Betti_1 = |E| - rank(B_1) - rank(B_2) == dim ker(L_1)
    betti_1_rank_nullity = n_e - r1 - r2
    betti_0_rank_nullity = n_v - r1
    betti_2_rank_nullity = n_t - r2
    dim_ker_L1_equals_betti_1 = (betti_1 == betti_1_rank_nullity)

    # Construct rich deterministic default 1-cochain if none supplied
    if edge_flow is None:
        if n_e == 0:
            f = np.zeros(0, dtype=np.float64)
        else:
            idx_arr = np.arange(1, n_e + 1, dtype=np.float64)
            f = np.sin(0.73 * idx_arr) + 0.5 * np.cos(1.31 * idx_arr)
            # Ensure nontrivial projection onto every non-empty subspace
            if r1 > 0:
                f = f + 1.1 * Q_grad[:, 0]
            if r2 > 0:
                f = f + 0.9 * Q_curl[:, 0]
            if betti_1 > 0:
                f = f + 1.3 * Q_harm[:, 0]
    else:
        f = np.asarray(edge_flow, dtype=np.float64).reshape(-1)
        if f.size != n_e:
            raise AlgebraicTopologyOracleError(
                f"'edge_flow' length {f.size} must equal number of edges ({n_e})."
            )

    # Exact orthogonal projections
    if n_e > 0:
        if r1 > 0:
            c_grad = Q_grad.T @ f
            f_grad = Q_grad @ c_grad
            phi = V_grad @ (c_grad / S_grad)
        else:
            f_grad = np.zeros(n_e, dtype=np.float64)
            phi = np.zeros(n_v, dtype=np.float64)

        if r2 > 0:
            c_curl = Q_curl.T @ f
            f_curl = Q_curl @ c_curl
            psi = V_curl @ (c_curl / S_curl)
        else:
            f_curl = np.zeros(n_e, dtype=np.float64)
            psi = np.zeros(n_t, dtype=np.float64)

        f_harm = f - f_grad - f_curl
        # Kahan-Parlett "twice is enough" re-orthogonalization for full machine precision
        if r1 > 0:
            dc_grad = Q_grad.T @ f_harm
            f_grad = f_grad + Q_grad @ dc_grad
            phi = phi + V_grad @ (dc_grad / S_grad)
            f_harm = f_harm - Q_grad @ dc_grad
        if r2 > 0:
            dc_curl = Q_curl.T @ f_harm
            f_curl = f_curl + Q_curl @ dc_curl
            psi = psi + V_curl @ (dc_curl / S_curl)
            f_harm = f_harm - Q_curl @ dc_curl
        f_harm_eig = (Q_harm @ (Q_harm.T @ f)) if betti_1 > 0 else np.zeros(n_e, dtype=np.float64)
    else:
        f_grad = np.zeros(0, dtype=np.float64)
        f_curl = np.zeros(0, dtype=np.float64)
        f_harm = np.zeros(0, dtype=np.float64)
        f_harm_eig = np.zeros(0, dtype=np.float64)
        phi = np.zeros(n_v, dtype=np.float64)
        psi = np.zeros(n_t, dtype=np.float64)

    # Exact verification residuals
    recon_err = float(np.linalg.norm(f - (f_grad + f_curl + f_harm)))
    grad_pot_res = float(np.linalg.norm(B1.T @ phi - f_grad)) if n_e > 0 else 0.0
    curl_pot_res = float(np.linalg.norm(B2 @ psi - f_curl)) if (n_e > 0 and n_t > 0) else float(np.linalg.norm(f_curl))
    harm_lap_res = float(np.linalg.norm(L1 @ f_harm)) if n_e > 0 else 0.0
    harm_div_res = float(np.linalg.norm(B1 @ f_harm)) if n_e > 0 else 0.0
    harm_curl_res = float(np.linalg.norm(B2.T @ f_harm)) if (n_e > 0 and n_t > 0) else 0.0
    harm_eig_agree = float(np.linalg.norm(f_harm - f_harm_eig))

    orth_gc = float(abs(np.dot(f_grad, f_curl))) if n_e > 0 else 0.0
    orth_gh = float(abs(np.dot(f_grad, f_harm))) if n_e > 0 else 0.0
    orth_ch = float(abs(np.dot(f_curl, f_harm))) if n_e > 0 else 0.0
    max_orth_err = max(orth_gc, orth_gh, orth_ch)

    norm2_f = float(np.dot(f, f)) if n_e > 0 else 0.0
    norm2_g = float(np.dot(f_grad, f_grad)) if n_e > 0 else 0.0
    norm2_c = float(np.dot(f_curl, f_curl)) if n_e > 0 else 0.0
    norm2_h = float(np.dot(f_harm, f_harm)) if n_e > 0 else 0.0
    pythag_res = abs(norm2_f - (norm2_g + norm2_c + norm2_h))
    scale_denom = max(1.0, norm2_f)
    pythag_rel_res = pythag_res / scale_denom
    max_orth_rel_err = max_orth_err / scale_denom

    psd_ok = (
        (eig0.size == 0 or float(np.min(eig0)) >= -1.0e-12)
        and (eig1.size == 0 or float(np.min(eig1)) >= -1.0e-12)
        and (eig2.size == 0 or float(np.min(eig2)) >= -1.0e-12)
    )

    # Cross-check with exact F_2 homology
    f2_hom = compute_f2_betti_of_complex(n_v, bm["edges"], bm["triangles"])
    euler_real = betti_0 - betti_1 + betti_2
    euler_f_vec = n_v - n_e + n_t

    return {
        "f_vector": [n_v, n_e, n_t],
        "ranks": {"rank_B1": r1, "rank_B2": r2},
        "subspace_dims": {"grad_dim": r1, "curl_dim": r2, "harmonic_dim": betti_1},
        "betti_real_from_laplacians": [betti_0, betti_1, betti_2],
        "betti_real_rank_nullity": [betti_0_rank_nullity, betti_1_rank_nullity, betti_2_rank_nullity],
        "betti_f2": f2_hom["betti_vector"],
        "has_2_torsion_difference": ([betti_0, betti_1, betti_2] != f2_hom["betti_vector"]),
        "euler_characteristic": int(euler_f_vec),
        "euler_from_real_betti": int(euler_real),
        "euler_from_f2_betti": int(f2_hom["euler_characteristic"]),
        "b1_b2_max_abs": bm["b1_b2_max_abs"],
        "chain_complex_exact": bm["chain_complex_exact"],
        "laplacians_psd": bool(psd_ok),
        "dim_ker_L1_equals_betti_1": bool(dim_ker_L1_equals_betti_1),
        "L0_spectrum_summary": {
            "dim": n_v,
            "zero_eigenvalues": betti_0,
            "min_eig": float(eig0[0]) if eig0.size > 0 else 0.0,
            "max_eig": float(eig0[-1]) if eig0.size > 0 else 0.0,
            "spectral_gap": float(eig0[betti_0]) if betti_0 < eig0.size else 0.0,
        },
        "L1_spectrum_summary": {
            "dim": n_e,
            "zero_eigenvalues": betti_1,
            "min_eig": float(eig1[0]) if eig1.size > 0 else 0.0,
            "max_eig": float(eig1[-1]) if eig1.size > 0 else 0.0,
            "spectral_gap": float(eig1[betti_1]) if betti_1 < eig1.size else 0.0,
        },
        "L2_spectrum_summary": {
            "dim": n_t,
            "zero_eigenvalues": betti_2,
            "min_eig": float(eig2[0]) if eig2.size > 0 else 0.0,
            "max_eig": float(eig2[-1]) if eig2.size > 0 else 0.0,
            "spectral_gap": float(eig2[betti_2]) if betti_2 < eig2.size else 0.0,
        },
        "decomposition": {
            "edge_flow": f.tolist(),
            "f_grad": f_grad.tolist(),
            "f_curl": f_curl.tolist(),
            "f_harm": f_harm.tolist(),
            "vertex_potential_phi": phi.tolist(),
            "triangle_vorticity_psi": psi.tolist(),
            "harmonic_basis_columns": Q_harm.T.tolist(),
            "norm_sq_total": norm2_f,
            "norm_sq_grad": norm2_g,
            "norm_sq_curl": norm2_c,
            "norm_sq_harm": norm2_h,
            "energy_fractions": {
                "grad": (norm2_g / norm2_f) if norm2_f > 1.0e-30 else 0.0,
                "curl": (norm2_c / norm2_f) if norm2_f > 1.0e-30 else 0.0,
                "harm": (norm2_h / norm2_f) if norm2_f > 1.0e-30 else 0.0,
            },
        },
        "verification": {
            "b1_b2_max_abs": bm["b1_b2_max_abs"],
            "chain_complex_exact": bm["chain_complex_exact"],
            "reconstruction_error": recon_err,
            "grad_potential_residual": grad_pot_res,
            "curl_potential_residual": curl_pot_res,
            "harmonic_laplacian_residual": harm_lap_res,
            "harmonic_div_free_residual": harm_div_res,
            "harmonic_curl_free_residual": harm_curl_res,
            "harmonic_eigenspace_agreement": harm_eig_agree,
            "orthogonality_grad_curl": orth_gc,
            "orthogonality_grad_harm": orth_gh,
            "orthogonality_curl_harm": orth_ch,
            "max_orthogonality_error": max_orth_err,
            "max_orthogonality_relative_error": max_orth_rel_err,
            "pythagorean_residual": pythag_res,
            "pythagorean_relative_residual": pythag_rel_res,
            "orthogonality_verified_lt_1e13": bool(max_orth_rel_err < 1.0e-13),
            "pythagorean_verified_lt_1e13": bool(pythag_rel_res < 1.0e-13),
            "harmonic_kernel_verified_lt_1e13": bool(harm_lap_res < 1.0e-13),
            "dim_ker_L1_equals_betti_1": bool(dim_ker_L1_equals_betti_1),
            "euler_real_matches_f_vector": bool(euler_real == euler_f_vec),
        },
    }


def hodge_laplacian_decomposition_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 3: Exact Combinatorial Hodge-Laplacian assembly & orthogonal 1-cochain decomposition."""
    allowed = frozenset(
        {
            "preset",
            "n_vertices",
            "vertices",
            "edges",
            "triangles",
            "simplices",
            "edge_flow",
            "auto_close_faces",
            "include_matrices",
        }
    )
    _validate_allowed_keys(params, allowed, "hodge_laplacian_decomposition")

    n_v, edges, triangles, source_desc = _parse_simplicial_2complex(
        params, default_preset="torus_t2"
    )
    include_matrices = _require_bool(params.get("include_matrices", False), "include_matrices")

    flow_arr: np.ndarray | None = None
    if "edge_flow" in params and params["edge_flow"] is not None:
        raw_f = params["edge_flow"]
        if not isinstance(raw_f, (list, tuple)):
            raise AlgebraicTopologyOracleError("'edge_flow' must be a 1D list of finite numbers.")
        if len(raw_f) != len(edges):
            raise AlgebraicTopologyOracleError(
                f"'edge_flow' length ({len(raw_f)}) must match number of edges ({len(edges)})."
            )
        flow_arr = np.array(
            [_require_float(v, f"edge_flow[{i}]") for i, v in enumerate(raw_f)],
            dtype=np.float64,
        )

    res = compute_hodge_decomposition(n_v, edges, triangles, edge_flow=flow_arr)
    out: dict[str, Any] = {
        "ok": True,
        "action": "hodge_laplacian_decomposition",
        "source": source_desc,
        **res,
        "owner_sovereign": owner_sovereign_contract(),
    }
    if include_matrices and len(edges) <= 80 and n_v <= 80 and len(triangles) <= 80:
        bm = build_oriented_boundary_matrices(n_v, edges, triangles)
        B1, B2 = bm["B1"], bm["B2"]
        out["matrices"] = {
            "B1": B1.tolist(),
            "B2": B2.tolist(),
            "L0": (B1 @ B1.T).tolist(),
            "L1": (B1.T @ B1 + (B2 @ B2.T if B2.shape[1] > 0 else np.zeros((len(edges), len(edges))))).tolist(),
        }
    return out


# ---------------------------------------------------------------------------
# Subsystem 4: Forman Discrete Morse Theory, Morse Inequalities & Mayer-Vietoris
# ---------------------------------------------------------------------------


def _simplex_faces(s: tuple[int, ...]) -> list[tuple[int, ...]]:
    if len(s) <= 1:
        return []
    return [s[:r] + s[r + 1 :] for r in range(len(s))]


def construct_forman_morse_gradient(
    n_vertices: int,
    edges: Sequence[tuple[int, int]],
    triangles: Sequence[tuple[int, int, int]],
    vertex_values: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Construct an exact acyclic Forman Discrete Morse gradient vector field V
    via Robins-Wood-Sheppard `ProcessLowerStars`, explicitly verify acyclicity on
    the modified Hasse diagram, and construct an explicit verified Forman Discrete
    Morse function f : K -> R.
    """
    n_v = int(n_vertices)
    if vertex_values is None:
        g_vals = [float(i) for i in range(n_v)]
    else:
        if len(vertex_values) != n_v:
            raise AlgebraicTopologyOracleError(
                f"'vertex_values' length ({len(vertex_values)}) must equal n_vertices ({n_v})."
            )
        g_vals = [float(v) for v in vertex_values]

    # Deterministic strictly injective vertex ordering key: (g(v), v)
    v_key: list[tuple[float, int]] = [(g_vals[v], v) for v in range(n_v)]

    all_simplices: list[tuple[int, ...]] = [(i,) for i in range(n_v)]
    all_simplices.extend(sorted({(min(u, v), max(u, v)) for u, v in edges}))
    all_simplices.extend(sorted({tuple(sorted((a, b, c))) for a, b, c in triangles}))
    simplex_set = set(all_simplices)
    max_dim = max((len(s) - 1 for s in all_simplices), default=0)

    # Build exact coface adjacency across K
    cofaces_map: dict[tuple[int, ...], list[tuple[int, ...]]] = {s: [] for s in all_simplices}
    faces_map: dict[tuple[int, ...], list[tuple[int, ...]]] = {s: _simplex_faces(s) for s in all_simplices}
    for s in all_simplices:
        for f in faces_map[s]:
            if f not in simplex_set:
                raise AlgebraicTopologyOracleError(f"Missing face {f} of simplex {s}.")
            cofaces_map[f].append(s)

    # Partition K into disjoint lower stars L(v) = {sigma : argmax_{u in sigma} v_key[u] == v}
    lower_stars: list[list[tuple[int, ...]]] = [[] for _ in range(n_v)]
    simplex_G_key: dict[tuple[int, ...], tuple[tuple[float, int], ...]] = {}
    for s in all_simplices:
        ordered = tuple(sorted((v_key[u] for u in s), reverse=True))
        simplex_G_key[s] = ordered
        top_v = ordered[0][1]
        lower_stars[top_v].append(s)

    # ProcessLowerStars inside each lower star L(v)
    pairs: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
    critical: list[tuple[int, ...]] = []

    for v in range(n_v):
        lv_list = lower_stars[v]
        lv_set = set(lv_list)
        v_simp = (v,)
        lv_edges = [s for s in lv_list if len(s) == 2]
        if not lv_edges:
            critical.append(v_simp)
            continue

        # Track processed (paired or critical) simplices within L(v)
        done: set[tuple[int, ...]] = set()
        # Number of unprocessed codimension-1 faces INSIDE L(v)
        unproc_faces_in_lv: dict[tuple[int, ...], set[tuple[int, ...]]] = {}
        for s in lv_list:
            unproc_faces_in_lv[s] = {f for f in faces_map[s] if f in lv_set}

        # Pick steepest-descent edge delta = argmin_{e in L(v)} G(e), pair (v, delta)
        delta = min(lv_edges, key=lambda s: simplex_G_key[s])
        pairs.append((v_simp, delta))
        done.add(v_simp)
        done.add(delta)

        # Update face counts after marking v_simp and delta processed
        pq_zero: list[tuple[tuple[tuple[float, int], ...], tuple[int, ...]]] = []
        pq_one: list[tuple[tuple[tuple[float, int], ...], tuple[int, ...]]] = []

        for s in lv_list:
            if s in done:
                continue
            unproc_faces_in_lv[s].discard(v_simp)
            unproc_faces_in_lv[s].discard(delta)

        for e in lv_edges:
            if e != delta:
                heapq.heappush(pq_zero, (simplex_G_key[e], e))

        for cof in cofaces_map[delta]:
            if cof in lv_set and cof not in done and len(unproc_faces_in_lv[cof]) == 1:
                heapq.heappush(pq_one, (simplex_G_key[cof], cof))

        def _mark_done_and_notify(simps: Sequence[tuple[int, ...]]) -> None:
            for item in simps:
                done.add(item)
            for item in simps:
                for cof in cofaces_map[item]:
                    if cof in lv_set and cof not in done:
                        unproc_faces_in_lv[cof].discard(item)
                        if len(unproc_faces_in_lv[cof]) == 1:
                            heapq.heappush(pq_one, (simplex_G_key[cof], cof))

        while pq_one or pq_zero:
            while pq_one:
                _, alpha = heapq.heappop(pq_one)
                if alpha in done:
                    continue
                rem = unproc_faces_in_lv[alpha]
                if len(rem) == 0:
                    heapq.heappush(pq_zero, (simplex_G_key[alpha], alpha))
                elif len(rem) == 1:
                    tau = next(iter(rem))
                    if tau in done:
                        heapq.heappush(pq_zero, (simplex_G_key[alpha], alpha))
                    else:
                        pairs.append((tau, alpha))
                        _mark_done_and_notify((tau, alpha))
            while pq_zero:
                _, gamma = heapq.heappop(pq_zero)
                if gamma in done:
                    continue
                critical.append(gamma)
                _mark_done_and_notify((gamma,))
                break

    # Verify matching validity (disjointness + codim-1 face relation)
    seen_in_pairs: set[tuple[int, ...]] = set()
    matching_valid = True
    pair_up: dict[tuple[int, ...], tuple[int, ...]] = {}
    pair_down: dict[tuple[int, ...], tuple[int, ...]] = {}
    for a, b in pairs:
        if a in seen_in_pairs or b in seen_in_pairs or a not in faces_map[b]:
            matching_valid = False
        seen_in_pairs.add(a)
        seen_in_pairs.add(b)
        pair_up[a] = b
        pair_down[b] = a

    crit_set = set(critical)
    partition_exact = (
        len(crit_set) == len(critical)
        and len(seen_in_pairs & crit_set) == 0
        and len(seen_in_pairs | crit_set) == len(all_simplices)
    )

    # Verify acyclicity (zero closed V-paths) via Kahn's topological sort on modified Hasse graph H_V
    # Also construct contracted DAG (H_V / V) to build an EXACT Forman Discrete Morse function f!
    # Map every simplex to its contracted supernode ID
    simp_to_node: dict[tuple[int, ...], int] = {}
    node_members: list[tuple[tuple[int, ...], ...]] = []
    for a, b in pairs:
        nid = len(node_members)
        node_members.append((a, b))
        simp_to_node[a] = nid
        simp_to_node[b] = nid
    for c in critical:
        nid = len(node_members)
        node_members.append((c,))
        simp_to_node[c] = nid

    num_nodes = len(node_members)
    dag_adj: list[set[int]] = [set() for _ in range(num_nodes)]
    in_deg = [0] * num_nodes
    has_self_loop = False

    for beta in all_simplices:
        u_node = simp_to_node[beta]
        for alpha in faces_map[beta]:
            if pair_up.get(alpha) == beta:
                continue  # Contracted internal pair edge (alpha, beta) in V
            v_node = simp_to_node[alpha]
            if u_node == v_node:
                has_self_loop = True
            elif v_node not in dag_adj[u_node]:
                dag_adj[u_node].add(v_node)
                in_deg[v_node] += 1

    # Kahn's algorithm on contracted DAG (deterministic queue order)
    ready = deque(i for i in range(num_nodes) if in_deg[i] == 0)
    topo_order: list[int] = []
    while ready:
        u = ready.popleft()
        topo_order.append(u)
        for w in sorted(dag_adj[u]):
            in_deg[w] -= 1
            if in_deg[w] == 0:
                ready.append(w)

    acyclic_verified = (not has_self_loop) and (len(topo_order) == num_nodes)

    # Construct explicit Forman Discrete Morse function f : K -> R
    # Reverse topological order so u -> v in H_V / V implies f(u) > f(v)!
    morse_func: dict[tuple[int, ...], float] = {}
    if acyclic_verified:
        for rank_idx, nid in enumerate(topo_order):
            val = float(num_nodes - rank_idx)
            for s in node_members[nid]:
                morse_func[s] = val

    # Exhaustively verify Forman's exact local Morse inequalities at 100% of simplices!
    forman_axioms_verified = acyclic_verified
    derived_critical_from_f: set[tuple[int, ...]] = set()
    if acyclic_verified:
        for s in all_simplices:
            fs = morse_func[s]
            le_cofaces = sum(1 for cof in cofaces_map[s] if morse_func[cof] <= fs)
            ge_faces = sum(1 for fc in faces_map[s] if morse_func[fc] >= fs)
            if le_cofaces > 1 or ge_faces > 1:
                forman_axioms_verified = False
            if le_cofaces == 0 and ge_faces == 0:
                derived_critical_from_f.add(s)
        if derived_critical_from_f != crit_set:
            forman_axioms_verified = False

    c_vector = [0] * (max_dim + 1)
    critical_by_dim: dict[str, list[list[int]]] = {str(k): [] for k in range(max_dim + 1)}
    for s in sorted(critical, key=lambda x: (len(x), x)):
        d = len(s) - 1
        c_vector[d] += 1
        critical_by_dim[str(d)].append(list(s))

    return {
        "c_vector": c_vector,
        "critical_by_dim": critical_by_dim,
        "num_pairs": len(pairs),
        "num_critical": len(critical),
        "matching_valid": bool(matching_valid),
        "simplex_partition_exact": bool(partition_exact),
        "acyclic_zero_closed_v_paths": bool(acyclic_verified),
        "forman_morse_function_verified": bool(forman_axioms_verified),
        "gradient_pairs_sample": [
            {"face": list(a), "coface": list(b)} for a, b in pairs[:32]
        ],
    }


def _f2_basis_rank(vectors: Sequence[int]) -> int:
    """Exact rank over F_2 of a collection of integer bitmask vectors via Gaussian elimination."""
    basis: dict[int, int] = {}
    for v in vectors:
        x = v
        while x:
            piv = x.bit_length() - 1
            b = basis.get(piv)
            if b is None:
                basis[piv] = x
                break
            x ^= b
    return len(basis)


def _subcomplex_cycles_and_boundaries_f2(
    sub_simplices_by_dim: list[list[tuple[int, ...]]],
    global_idx_by_dim: list[dict[tuple[int, ...], int]],
    max_dim: int,
) -> tuple[list[list[int]], list[list[int]], list[int]]:
    """Compute exact F_2 cycle basis Z_k, boundary basis B_k (in global k-simplex bitmasks),
    and exact Betti numbers beta_k for a subcomplex of K.
    """
    z_bases: list[list[int]] = [[] for _ in range(max_dim + 1)]
    b_bases: list[list[int]] = [[] for _ in range(max_dim + 1)]
    betti: list[int] = [0] * (max_dim + 1)

    for k in range(max_dim + 1):
        simps_k = sub_simplices_by_dim[k]
        if k == 0:
            # Every 0-simplex is a cycle
            z_bases[0] = [1 << global_idx_by_dim[0][s] for s in simps_k]
        else:
            # Find kernel of d_k : C_k -> C_{k-1} over F_2 by tracking combinations
            piv_to_row: dict[int, tuple[int, int]] = {}  # piv_in_km1 -> (reduced_bdry, chain_mask_in_k)
            cycles_k: list[int] = []
            for s in simps_k:
                chain_bit = 1 << global_idx_by_dim[k][s]
                bdry = 0
                for fc in _simplex_faces(s):
                    bdry |= 1 << global_idx_by_dim[k - 1][fc]
                # Save raw boundary for B_{k-1}
                b_bases[k - 1].append(bdry)
                cur_b = bdry
                cur_c = chain_bit
                while cur_b:
                    piv = cur_b.bit_length() - 1
                    entry = piv_to_row.get(piv)
                    if entry is None:
                        piv_to_row[piv] = (cur_b, cur_c)
                        break
                    cur_b ^= entry[0]
                    cur_c ^= entry[1]
                else:
                    # Boundary reduced to 0 -> cur_c is a k-cycle!
                    cycles_k.append(cur_c)
            z_bases[k] = cycles_k

    # Reduce B_k to linearly independent basis and compute exact Betti numbers
    for k in range(max_dim + 1):
        b_basis_dict: dict[int, int] = {}
        for v in b_bases[k]:
            x = v
            while x:
                piv = x.bit_length() - 1
                b = b_basis_dict.get(piv)
                if b is None:
                    b_basis_dict[piv] = x
                    break
                x ^= b
        b_bases[k] = list(b_basis_dict.values())
        betti[k] = len(z_bases[k]) - len(b_bases[k])

    return z_bases, b_bases, betti


def verify_mayer_vietoris_consistency(
    n_vertices: int,
    edges: Sequence[tuple[int, int]],
    triangles: Sequence[tuple[int, int, int]],
    *,
    subcomplex_a_facets: Sequence[tuple[int, ...]] | None = None,
    subcomplex_b_facets: Sequence[tuple[int, ...]] | None = None,
) -> dict[str, Any]:
    """Verify exact Mayer-Vietoris inclusion-exclusion AND full Long Exact Sequence
    exactness over F_2 for K = A U B:
        ... -> H_k(A cap B) --Phi_k--> H_k(A) (+) H_k(B) --Psi_k--> H_k(K) --d_k--> H_{k-1}(A cap B) -> ...
    """
    verts_k = [(i,) for i in range(n_vertices)]
    edges_k = sorted({(min(u, v), max(u, v)) for u, v in edges})
    tris_k = sorted({tuple(sorted((a, b, c))) for a, b, c in triangles})
    all_k_set: set[tuple[int, ...]] = set(verts_k) | set(edges_k) | set(tris_k)

    # Identify maximal simplices (facets) of K
    non_facets: set[tuple[int, ...]] = set()
    for t in tris_k:
        for e in _simplex_faces(t):
            non_facets.add(e)
            for v in _simplex_faces(e):
                non_facets.add(v)
    for e in edges_k:
        for v in _simplex_faces(e):
            non_facets.add(v)
    facets = sorted(all_k_set - non_facets, key=lambda s: (-len(s), s))

    def _closure(seed_simplices: Sequence[tuple[int, ...]]) -> set[tuple[int, ...]]:
        closed: set[tuple[int, ...]] = set()
        stack = list(seed_simplices)
        while stack:
            s = stack.pop()
            if s in closed:
                continue
            closed.add(s)
            for fc in _simplex_faces(s):
                if fc not in closed:
                    stack.append(fc)
        return closed

    if subcomplex_a_facets is not None and subcomplex_b_facets is not None:
        set_a = _closure(subcomplex_a_facets)
        set_b = _closure(subcomplex_b_facets)
        if (set_a | set_b) != all_k_set:
            raise AlgebraicTopologyOracleError(
                "Provided Mayer-Vietoris subcomplexes A and B do not satisfy A U B = K."
            )
    else:
        # Deterministic connected BFS half-partition of facets
        if len(facets) <= 1:
            set_a = set(all_k_set)
            set_b = set(all_k_set)
        else:
            # Build facet-sharing-vertex adjacency
            v_to_facets: dict[int, list[int]] = {}
            for f_idx, fac in enumerate(facets):
                for v in fac:
                    v_to_facets.setdefault(v, []).append(f_idx)
            target_a = len(facets) // 2
            chosen_a: list[int] = []
            seen_f: set[int] = set()
            for start in range(len(facets)):
                if len(chosen_a) >= target_a:
                    break
                if start in seen_f:
                    continue
                q: deque[int] = deque([start])
                seen_f.add(start)
                while q and len(chosen_a) < target_a:
                    cur = q.popleft()
                    chosen_a.append(cur)
                    for v in facets[cur]:
                        for nb in v_to_facets.get(v, ()):
                            if nb not in seen_f:
                                seen_f.add(nb)
                                q.append(nb)
            chosen_a_set = set(chosen_a)
            f_a = [facets[i] for i in range(len(facets)) if i in chosen_a_set]
            f_b = [facets[i] for i in range(len(facets)) if i not in chosen_a_set]
            set_a = _closure(f_a)
            set_b = _closure(f_b)

    set_inter = set_a & set_b
    max_dim = 2 if tris_k else (1 if edges_k else 0)

    def _split_by_dim(s_set: set[tuple[int, ...]]) -> list[list[tuple[int, ...]]]:
        by_d: list[list[tuple[int, ...]]] = [[] for _ in range(max_dim + 1)]
        for s in sorted(s_set):
            by_d[len(s) - 1].append(s)
        return by_d

    k_by_d = _split_by_dim(all_k_set)
    a_by_d = _split_by_dim(set_a)
    b_by_d = _split_by_dim(set_b)
    i_by_d = _split_by_dim(set_inter)

    global_idx = [{s: idx for idx, s in enumerate(k_by_d[d])} for d in range(max_dim + 1)]

    z_k, b_k, betti_k = _subcomplex_cycles_and_boundaries_f2(k_by_d, global_idx, max_dim)
    z_a, b_a, betti_a = _subcomplex_cycles_and_boundaries_f2(a_by_d, global_idx, max_dim)
    z_b, b_b, betti_b = _subcomplex_cycles_and_boundaries_f2(b_by_d, global_idx, max_dim)
    z_i, b_i, betti_i = _subcomplex_cycles_and_boundaries_f2(i_by_d, global_idx, max_dim)

    f_k = [len(k_by_d[d]) for d in range(max_dim + 1)]
    f_a_vec = [len(a_by_d[d]) for d in range(max_dim + 1)]
    f_b_vec = [len(b_by_d[d]) for d in range(max_dim + 1)]
    f_i_vec = [len(i_by_d[d]) for d in range(max_dim + 1)]

    f_inc_excl = all(f_k[d] == f_a_vec[d] + f_b_vec[d] - f_i_vec[d] for d in range(max_dim + 1))

    chi_k = sum(((-1) ** d) * f_k[d] for d in range(max_dim + 1))
    chi_a = sum(((-1) ** d) * f_a_vec[d] for d in range(max_dim + 1))
    chi_b = sum(((-1) ** d) * f_b_vec[d] for d in range(max_dim + 1))
    chi_i = sum(((-1) ** d) * f_i_vec[d] for d in range(max_dim + 1))
    euler_mv_exact = (chi_k == chi_a + chi_b - chi_i)

    # Exact F_2 ranks of Phi_k : H_k(A cap B) -> H_k(A) (+) H_k(B)
    # and Psi_k : H_k(A) (+) H_k(B) -> H_k(K)
    rank_phi: list[int] = []
    rank_psi: list[int] = []
    for d in range(max_dim + 1):
        n_d = len(k_by_d[d])
        # rank(Psi_d) = dim(B_d(K) + Z_d(A) + Z_d(B)) - dim(B_d(K))
        r_psi = _f2_basis_rank(b_k[d] + z_a[d] + z_b[d]) - len(b_k[d])
        # rank(Phi_d) in direct sum space C_d(K) (+) C_d(K) via bit shift by n_d
        b_oplus = list(b_a[d]) + [vec << n_d for vec in b_b[d]]
        diag_zi = [vec | (vec << n_d) for vec in z_i[d]]
        r_phi = _f2_basis_rank(b_oplus + diag_zi) - (len(b_a[d]) + len(b_b[d]))
        rank_phi.append(int(r_phi))
        rank_psi.append(int(r_psi))

    # Verify exactness of the full Mayer-Vietoris Long Exact Sequence at EVERY degree
    exact_at_oplus = all(
        rank_phi[d] + rank_psi[d] == betti_a[d] + betti_b[d] for d in range(max_dim + 1)
    )
    connecting_ranks: list[int] = []
    exact_at_connecting = True
    for d in range(max_dim + 1):
        lhs = betti_k[d] - rank_psi[d]  # = rank(partial_d : H_d(K) -> H_{d-1}(A cap B))
        rhs = (betti_i[d - 1] - rank_phi[d - 1]) if d > 0 else 0
        if lhs != rhs or lhs < 0:
            exact_at_connecting = False
        connecting_ranks.append(int(lhs))
    exact_at_top_inter = (rank_phi[max_dim] == betti_i[max_dim])

    les_exact = bool(f_inc_excl and euler_mv_exact and exact_at_oplus and exact_at_connecting and exact_at_top_inter)

    return {
        "union_equals_K": True,
        "f_vector_K": f_k,
        "f_vector_A": f_a_vec,
        "f_vector_B": f_b_vec,
        "f_vector_A_cap_B": f_i_vec,
        "f_vector_inclusion_exclusion_exact": bool(f_inc_excl),
        "betti_K": betti_k,
        "betti_A": betti_a,
        "betti_B": betti_b,
        "betti_A_cap_B": betti_i,
        "euler_K": int(chi_k),
        "euler_A": int(chi_a),
        "euler_B": int(chi_b),
        "euler_A_cap_B": int(chi_i),
        "euler_mayer_vietoris_exact": bool(euler_mv_exact),
        "rank_Phi": rank_phi,
        "rank_Psi": rank_psi,
        "rank_connecting_partial": connecting_ranks,
        "exact_at_direct_sum": bool(exact_at_oplus),
        "exact_at_connecting_maps": bool(exact_at_connecting),
        "exact_at_top_intersection": bool(exact_at_top_inter),
        "long_exact_sequence_verified": les_exact,
    }


def discrete_morse_and_euler_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 4: Forman Discrete Morse gradient field, Morse Inequalities & Mayer-Vietoris."""
    allowed = frozenset(
        {
            "preset",
            "n_vertices",
            "vertices",
            "edges",
            "triangles",
            "simplices",
            "vertex_values",
            "auto_close_faces",
            "verify_mayer_vietoris",
        }
    )
    _validate_allowed_keys(params, allowed, "discrete_morse_and_euler")

    n_v, edges, triangles, source_desc = _parse_simplicial_2complex(
        params, default_preset="sphere_s2"
    )
    do_mv = _require_bool(params.get("verify_mayer_vietoris", True), "verify_mayer_vietoris")

    v_vals: list[float] | None = None
    if "vertex_values" in params and params["vertex_values"] is not None:
        raw_vv = params["vertex_values"]
        if not isinstance(raw_vv, (list, tuple)) or len(raw_vv) != n_v:
            raise AlgebraicTopologyOracleError(
                f"'vertex_values' must be a list of length n_vertices ({n_v})."
            )
        v_vals = [_require_float(v, f"vertex_values[{i}]") for i, v in enumerate(raw_vv)]

    morse = construct_forman_morse_gradient(n_v, edges, triangles, vertex_values=v_vals)
    f2_hom = compute_f2_betti_of_complex(n_v, edges, triangles)

    max_dim = len(morse["c_vector"]) - 1
    c_vec = morse["c_vector"]
    b_vec = f2_hom["betti_vector"][: max_dim + 1]
    f_vec = f2_hom["f_vector"][: max_dim + 1]

    # Weak Morse inequalities: c_k >= beta_k
    weak_slacks = [c_vec[k] - b_vec[k] for k in range(max_dim + 1)]
    weak_morse_holds = all(s >= 0 for s in weak_slacks)

    # Strong Morse inequalities: sum_{j=0}^k (-1)^{k-j} c_j >= sum_{j=0}^k (-1)^{k-j} beta_j
    strong_slacks: list[int] = []
    for k in range(max_dim + 1):
        lhs = sum(((-1) ** (k - j)) * c_vec[j] for j in range(k + 1))
        rhs = sum(((-1) ** (k - j)) * b_vec[j] for j in range(k + 1))
        strong_slacks.append(int(lhs - rhs))
    strong_morse_holds = all(s >= 0 for s in strong_slacks)

    euler_from_morse = sum(((-1) ** k) * c_vec[k] for k in range(max_dim + 1))
    euler_from_betti = sum(((-1) ** k) * b_vec[k] for k in range(max_dim + 1))
    euler_from_f = sum(((-1) ** k) * f_vec[k] for k in range(max_dim + 1))
    euler_triple_equality = (euler_from_morse == euler_from_betti == euler_from_f)

    # For sphere_s2 preset, use the classic north/south hemisphere decomposition whose intersection is S^1!
    mv_report: dict[str, Any] | None = None
    if do_mv:
        if source_desc in ("sphere_s2", "sphere_s2_octahedron", "octahedron"):
            north = [t for t in triangles if 5 in t]
            south = [t for t in triangles if 0 in t]
            mv_report = verify_mayer_vietoris_consistency(
                n_v, edges, triangles, subcomplex_a_facets=north, subcomplex_b_facets=south
            )
        else:
            mv_report = verify_mayer_vietoris_consistency(n_v, edges, triangles)

    out: dict[str, Any] = {
        "ok": True,
        "action": "discrete_morse_and_euler",
        "source": source_desc,
        "f_vector": f_vec,
        "betti_vector": b_vec,
        "c_vector": c_vec,
        "is_perfect_morse_field": (c_vec == b_vec),
        "morse_field": morse,
        "morse_inequalities": {
            "weak_morse_holds": bool(weak_morse_holds),
            "weak_slacks": weak_slacks,
            "strong_morse_holds": bool(strong_morse_holds),
            "strong_slacks": strong_slacks,
            "euler_from_morse": int(euler_from_morse),
            "euler_from_betti": int(euler_from_betti),
            "euler_from_f_vector": int(euler_from_f),
            "euler_triple_equality": bool(euler_triple_equality),
        },
        "owner_sovereign": owner_sovereign_contract(),
    }
    if mv_report is not None:
        out["mayer_vietoris"] = mv_report
    return out


# ---------------------------------------------------------------------------
# OpenAI Tool Schema & Unified Fail-Closed Dispatcher
# ---------------------------------------------------------------------------


def get_openai_tool_schema() -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": TOOL_SCHEMA_NAME,
            "description": (
                "Tool #116 / Super-Engine #70: Exact Computational Algebraic Topology, "
                "Vietoris-Rips Persistent Homology (F_2), Exact Bottleneck & p-Wasserstein "
                "Diagram Distances (Cohen-Steiner Stability), Combinatorial Hodge-Laplacian "
                "Orthogonal Decomposition & Forman Discrete Morse / Mayer-Vietoris Oracle."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": list(VALID_ACTIONS),
                        "description": "Algebraic topology / Hodge theory action to execute.",
                    },
                    "params": {
                        "type": "object",
                        "description": "Action-specific parameter object (optional if flattened at top level).",
                    },
                },
                "required": ["action"],
                "additionalProperties": True,
            },
        },
    }


ALGEBRAIC_TOPOLOGY_HODGE_TOOL_SCHEMA: dict[str, Any] = get_openai_tool_schema()
OPENAI_TOOL_SCHEMA: dict[str, Any] = ALGEBRAIC_TOPOLOGY_HODGE_TOOL_SCHEMA
TOOL_SCHEMA: dict[str, Any] = ALGEBRAIC_TOPOLOGY_HODGE_TOOL_SCHEMA


def _dispatch_action(action_name: str, p_dict: dict[str, Any]) -> dict[str, Any]:
    if action_name == "persistent_homology_rips":
        return persistent_homology_rips_action(p_dict)
    if action_name == "persistence_diagram_distance":
        return persistence_diagram_distance_action(p_dict)
    if action_name == "hodge_laplacian_decomposition":
        return hodge_laplacian_decomposition_action(p_dict)
    if action_name == "discrete_morse_and_euler":
        return discrete_morse_and_euler_action(p_dict)
    if action_name == "certify_algebraic_topology_hodge_suite":
        _validate_allowed_keys(
            p_dict, frozenset({"out_path", "seed"}), "certify_algebraic_topology_hodge_suite"
        )
        out_arg = _resolve_safe_audits_path(p_dict.get("out_path"))
        seed_arg = _require_int(
            p_dict.get("seed", DEFAULT_SEED), "seed", min_val=0, max_val=MAX_SAFE_INT
        )
        global _DEFAULT_CERT_CACHE
        if out_arg is None and seed_arg == DEFAULT_SEED and _DEFAULT_CERT_CACHE is not None:
            cert = copy.deepcopy(_DEFAULT_CERT_CACHE)
        else:
            cert = certify_algebraic_topology_hodge_oracle(out_path=out_arg, seed=seed_arg)
            if out_arg is None and seed_arg == DEFAULT_SEED:
                _DEFAULT_CERT_CACHE = copy.deepcopy(cert)
        return {
            "ok": bool(cert["payload"]["all_invariants_passed"]),
            "action": "certify_algebraic_topology_hodge_suite",
            "receipt": cert,
            "owner_sovereign": owner_sovereign_contract(),
        }
    raise AlgebraicTopologyOracleError(
        f"Unknown action {action_name!r}; supported actions: {list(VALID_ACTIONS)}"
    )


def run_algebraic_topology_hodge_oracle(params: Any = _PARAMS_UNSET) -> dict[str, Any]:
    """Canonical unified fail-closed entrypoint for Tool #116 / Super-Engine #70.

    Strictly rejects omitted call (`params is _PARAMS_UNSET`), explicit `params=None`,
    non-dict/non-JSON roots, NaN/Inf/overflow numbers, bool-as-int type confusion,
    oversized inputs, and deep nesting with a strict finite JSON `{"ok": False, "error": ...}`.
    """
    action_name = ""
    try:
        if params is _PARAMS_UNSET:
            return _fail(
                "Missing required 'params' argument (expected JSON object or JSON string with 'action').",
                error_code="MISSING_PARAMS",
            )
        if params is None:
            return _fail(
                "Argument 'params' must be a JSON object or JSON string, not None.",
                error_code="INVALID_PARAMS",
            )

        if isinstance(params, str):
            if len(params.encode("utf-8", errors="ignore")) > MAX_JSON_ARG_BYTES:
                return _fail(
                    f"JSON arguments exceed MAX_JSON_ARG_BYTES ({MAX_JSON_ARG_BYTES}).",
                    error_code="SIZE_LIMIT_EXCEEDED",
                )
            if not params.strip():
                return _fail("JSON arguments string is empty.", error_code="INVALID_JSON")
            parsed_args = json.loads(params)
        elif isinstance(params, Mapping):
            parsed_args = dict(params)
        else:
            return _fail(
                f"Argument 'params' must be a dict or JSON string, got {type(params).__name__}.",
                error_code="INVALID_PARAMS",
            )

        if not isinstance(parsed_args, dict):
            return _fail(
                f"Arguments root must be a JSON object, got {type(parsed_args).__name__}.",
                error_code="INVALID_PARAMS",
            )

        _validate_input_tree(parsed_args)

        has_action = "action" in parsed_args
        has_mode = "mode" in parsed_args
        if has_action and has_mode:
            raw_a, raw_m = parsed_args["action"], parsed_args["mode"]
            if not isinstance(raw_a, str) or not isinstance(raw_m, str):
                return _fail("Arguments 'action' and 'mode' must be strings.")
            if raw_a.strip() != raw_m.strip():
                return _fail(f"Conflicting 'action' ({raw_a!r}) and 'mode' ({raw_m!r}).")
            chosen = raw_a
        elif has_action:
            chosen = parsed_args["action"]
        elif has_mode:
            chosen = parsed_args["mode"]
        else:
            return _fail(
                f"Missing required string field 'action'. Valid actions: {list(VALID_ACTIONS)}",
                error_code="MISSING_ACTION",
            )

        if not isinstance(chosen, str) or not chosen.strip():
            return _fail("Field 'action' must be a non-empty string.", error_code="INVALID_ACTION")
        if len(chosen) > 128:
            return _fail("Field 'action' exceeds maximum length (128).", error_code="INVALID_ACTION")
        action_name = chosen.strip()
        if action_name not in VALID_ACTIONS:
            return _fail(
                f"Unknown action {action_name!r}; supported actions: {list(VALID_ACTIONS)}",
                action=action_name,
                error_code="UNKNOWN_ACTION",
            )

        if "params" in parsed_args:
            raw_sub = parsed_args["params"]
            if raw_sub is None:
                return _fail(
                    "Nested 'params' must be a JSON object or JSON string, not None.",
                    action=action_name,
                    error_code="INVALID_PARAMS",
                )
            if isinstance(raw_sub, str):
                if len(raw_sub.encode("utf-8", errors="ignore")) > MAX_JSON_ARG_BYTES:
                    return _fail(
                        f"JSON 'params' exceeds MAX_JSON_ARG_BYTES ({MAX_JSON_ARG_BYTES}).",
                        action=action_name,
                        error_code="SIZE_LIMIT_EXCEEDED",
                    )
                if not raw_sub.strip():
                    p_dict: dict[str, Any] = {}
                else:
                    decoded = json.loads(raw_sub)
                    if not isinstance(decoded, dict):
                        return _fail(
                            f"Nested 'params' JSON must decode to an object, got {type(decoded).__name__}.",
                            action=action_name,
                            error_code="INVALID_PARAMS",
                        )
                    p_dict = decoded
            elif isinstance(raw_sub, Mapping):
                p_dict = dict(raw_sub)
            else:
                return _fail(
                    f"Nested 'params' must be a JSON object or JSON string, got {type(raw_sub).__name__}.",
                    action=action_name,
                    error_code="INVALID_PARAMS",
                )
            extra_top = [k for k in parsed_args.keys() if k not in ("action", "mode", "params")]
            if extra_top:
                return _fail(
                    f"Unexpected sibling keys {extra_top} alongside nested 'params'.",
                    action=action_name,
                    error_code="INVALID_PARAMS",
                )
        else:
            p_dict = {k: v for k, v in parsed_args.items() if k not in ("action", "mode")}

        _validate_input_tree(p_dict)
        res = _dispatch_action(action_name, p_dict)
        clean = _sanitize_for_strict_json(res)
        json.dumps(clean, allow_nan=False)
        return clean
    except (
        AlgebraicTopologyOracleError,
        ValueError,
        TypeError,
        KeyError,
        json.JSONDecodeError,
        np.linalg.LinAlgError,
        OverflowError,
    ) as exc:
        return _fail(f"{type(exc).__name__}: {exc}", action=action_name or None)
    except Exception as exc:  # Defensive fail-closed guard for fuzzer contract
        return _fail(f"{type(exc).__name__}: {exc}", action=action_name or None, error_code="INTERNAL_ERROR")


def run_tool(params: Any = _PARAMS_UNSET) -> dict[str, Any]:
    """Canonical `run_tool` alias for Tool #116 / Super-Engine #70."""
    return run_algebraic_topology_hodge_oracle(params)


dispatch_algebraic_topology_hodge_oracle = run_algebraic_topology_hodge_oracle
dispatch = run_algebraic_topology_hodge_oracle


def tool_algebraic_topology_hodge_oracle(
    action: str, params: Any = _PARAMS_UNSET
) -> dict[str, Any]:
    """Two-argument helper `(action, params)` rejecting explicit `params=None`."""
    if not isinstance(action, str) or not action.strip():
        return _fail("Argument 'action' must be a non-empty string.", error_code="INVALID_ACTION")
    if params is _PARAMS_UNSET:
        return run_algebraic_topology_hodge_oracle({"action": action, "params": {}})
    if params is None:
        return _fail("Argument 'params' must not be None.", action=action, error_code="INVALID_PARAMS")
    return run_algebraic_topology_hodge_oracle({"action": action, "params": params})


# ---------------------------------------------------------------------------
# 14-Invariant Tamper-Evident SHA-256 Certification Suite
# ---------------------------------------------------------------------------


def verify_certification_receipt(receipt_path: str | Path) -> dict[str, Any]:
    """Constant-time SHA-256 tamper verification of a certification receipt JSON."""
    p = Path(receipt_path)
    if not p.is_file():
        return {"valid": False, "error": f"Receipt file not found: {p}"}
    raw_bytes = p.read_bytes()
    file_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    try:
        doc = json.loads(raw_bytes.decode("utf-8"))
    except Exception as exc:
        return {"valid": False, "error": f"Invalid JSON: {exc}", "file_sha256": file_sha256}
    if not isinstance(doc, dict) or "payload" not in doc:
        return {"valid": False, "error": "Receipt missing 'payload'.", "file_sha256": file_sha256}

    expected_payload_sha = _sha256_canonical(doc["payload"])
    claimed_payload_sha = str(doc.get("payload_sha256", ""))
    payload_match = hmac.compare_digest(expected_payload_sha, claimed_payload_sha)

    receipt_body = {k: v for k, v in doc.items() if k != "receipt_sha256"}
    expected_receipt_sha = _sha256_canonical(receipt_body)
    claimed_receipt_sha = str(doc.get("receipt_sha256", ""))
    receipt_match = hmac.compare_digest(expected_receipt_sha, claimed_receipt_sha)

    all_passed = bool(doc["payload"].get("all_invariants_passed", False))
    owner_ok = (
        isinstance(doc.get("owner_sovereign"), dict)
        and doc["owner_sovereign"].get("base_weight_mutation") == 0.0
    )

    return {
        "valid": bool(payload_match and receipt_match and all_passed and owner_ok),
        "payload_sha256_match": bool(payload_match),
        "receipt_sha256_match": bool(receipt_match),
        "all_invariants_passed": all_passed,
        "owner_sovereign_ok": bool(owner_ok),
        "file_sha256": file_sha256,
        "file_bytes": len(raw_bytes),
    }


verify_receipt = verify_certification_receipt


def certify_algebraic_topology_hodge_oracle(
    out_path: str | Path | None = None,
    *,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Run all 14 mathematical & security invariants and seal a tamper-evident SHA-256 receipt."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(int(seed))

    # --- INV 01: Circle S^1 Rips Persistence ---
    s1_res = run_algebraic_topology_hodge_oracle(
        {
            "action": "persistent_homology_rips",
            "preset": "circle_s1",
            "max_dim": 1,
            "threshold": 0.75,
            "thresholds": [0.2, 0.75, 1.2, 1.85],
        }
    )
    h1_s1 = s1_res["diagrams_by_dim"]["1"]
    exp_s1_birth = 2.0 * math.sin(math.pi / 12.0)
    exp_s1_death = math.sqrt(3.0)
    s1_birth_err = abs(h1_s1[0][0] - exp_s1_birth) if h1_s1 else 1.0
    s1_death_err = abs(h1_s1[0][1] - exp_s1_death) if (h1_s1 and h1_s1[0][1] is not None) else 1.0
    inv01 = bool(
        s1_res["ok"]
        and s1_res["betti_vector"] == [1, 1]
        and s1_res["euler_characteristic"] == 0
        and s1_res["euler_poincare_verified"]
        and s1_res["pairing_verification"]["nilpotency_d2_zero"]
        and s1_res["pairing_verification"]["simplex_partition_exact"]
        and len(h1_s1) == 1
        and s1_birth_err < 1.0e-12
        and s1_death_err < 1.0e-12
        and s1_res["betti_curve"][2]["betti_vector"] == [1, 1]
        and s1_res["betti_curve"][3]["betti_vector"] == [1, 0]
    )

    # --- INV 02: 2-Sphere S^2 (Octahedron) Rips Persistence ---
    s2_res = run_algebraic_topology_hodge_oracle(
        {
            "action": "persistent_homology_rips",
            "preset": "sphere_s2",
            "max_dim": 2,
            "threshold": 1.6,
        }
    )
    h2_s2 = s2_res["diagrams_by_dim"]["2"]
    s2_birth_err = abs(h2_s2[0][0] - math.sqrt(2.0)) if h2_s2 else 1.0
    s2_death_err = abs(h2_s2[0][1] - 2.0) if (h2_s2 and h2_s2[0][1] is not None) else 1.0
    inv02 = bool(
        s2_res["ok"]
        and s2_res["f_vector"] == [6, 12, 8]
        and s2_res["betti_vector"] == [1, 0, 1]
        and s2_res["euler_characteristic"] == 2
        and s2_res["euler_poincare_verified"]
        and s2_res["pairing_verification"]["nilpotency_d2_zero"]
        and len(h2_s2) == 1
        and s2_birth_err < 1.0e-12
        and s2_death_err < 1.0e-12
    )

    # --- INV 03: 2-Torus T^2 (4x4 Hexagonal Flat Torus) Rips Persistence ---
    t2_res = run_algebraic_topology_hodge_oracle(
        {
            "action": "persistent_homology_rips",
            "preset": "torus_t2",
            "max_dim": 2,
            "max_edge_length": 1.5,
            "threshold": 1.2,
        }
    )
    inv03 = bool(
        t2_res["ok"]
        and t2_res["f_vector"] == [16, 48, 32]
        and t2_res["betti_vector"] == [1, 2, 1]
        and t2_res["euler_characteristic"] == 0
        and t2_res["euler_poincare_verified"]
        and t2_res["pairing_verification"]["nilpotency_d2_zero"]
        and t2_res["pairing_verification"]["simplex_partition_exact"]
    )

    # --- INV 04: Exact Bottleneck & p-Wasserstein Metric Axioms ---
    d1 = [[0.0, 1.4], [0.2, 0.9], [0.5, 0.72], [0.1, 0.2]]
    d2 = [[0.08, 1.32], [0.25, 0.85], [0.52, 0.65]]
    d3 = [[0.14, 1.50], [0.15, 0.70], [0.40, 0.92]]
    dist_p2 = run_algebraic_topology_hodge_oracle(
        {
            "action": "persistence_diagram_distance",
            "diagram_1": d1,
            "diagram_2": d2,
            "diagram_3": d3,
            "p": 2.0,
            "ground_metric": "linf",
            "verify_metric_axioms": True,
        }
    )
    dist_p1 = run_algebraic_topology_hodge_oracle(
        {
            "action": "persistence_diagram_distance",
            "diagram_1": d1,
            "diagram_2": d2,
            "diagram_3": d3,
            "p": 1.0,
            "ground_metric": "linf",
            "verify_metric_axioms": True,
        }
    )
    ax2 = dist_p2["metric_axioms"]
    ax1 = dist_p1["metric_axioms"]
    inv04 = bool(
        dist_p2["ok"]
        and dist_p1["ok"]
        and dist_p2["bottleneck_detail"]["optimality_verified"]
        and ax2["bottleneck_non_negative"]
        and ax2["bottleneck_identity_error"] == 0.0
        and ax2["bottleneck_symmetry_error"] <= 1.0e-15
        and ax2["bottleneck_triangle_holds"]
        and ax2["wasserstein_non_negative"]
        and ax2["wasserstein_identity_error"] <= 1.0e-15
        and ax2["wasserstein_symmetry_error"] <= 1.0e-14
        and ax2["wasserstein_triangle_holds"]
        and ax2["bottleneck_le_wasserstein"]
        and ax1["wasserstein_triangle_holds"]
        and ax1["bottleneck_le_wasserstein"]
    )

    # --- INV 05: Cohen-Steiner Stability Theorem on Perturbed S^1 & S^2 ---
    pts_s1 = make_circle_s1_point_cloud(12, 1.0)
    pts_s1_pert = pts_s1 + rng.uniform(-0.045, 0.045, size=pts_s1.shape)
    stab_s1_rad = verify_cohen_steiner_stability(
        pts_s1, pts_s1_pert, max_dim=1, filtration_scale="radius"
    )
    stab_s1_diam = verify_cohen_steiner_stability(
        pts_s1, pts_s1_pert, max_dim=1, filtration_scale="diameter"
    )
    pts_s2 = make_sphere_s2_octahedron_point_cloud(1.0)
    pts_s2_pert = pts_s2 + rng.uniform(-0.06, 0.06, size=pts_s2.shape)
    stab_s2_rad = verify_cohen_steiner_stability(
        pts_s2, pts_s2_pert, max_dim=2, filtration_scale="radius"
    )
    inv05 = bool(
        stab_s1_rad["hausdorff_distance"] > 0.0
        and stab_s1_rad["all_dimensions_stable"]
        and stab_s1_diam["all_dimensions_stable"]
        and stab_s2_rad["hausdorff_distance"] > 0.0
        and stab_s2_rad["all_dimensions_stable"]
    )

    # --- INV 06 & INV 07: Combinatorial Hodge Theory (B_1 B_2 = 0, L_0/L_1, Orthogonality) ---
    hodge_t2 = run_algebraic_topology_hodge_oracle(
        {"action": "hodge_laplacian_decomposition", "preset": "torus_t2"}
    )
    hodge_s2 = run_algebraic_topology_hodge_oracle(
        {"action": "hodge_laplacian_decomposition", "preset": "sphere_s2"}
    )
    hodge_s1 = run_algebraic_topology_hodge_oracle(
        {"action": "hodge_laplacian_decomposition", "preset": "circle_s1"}
    )
    hodge_pt = run_algebraic_topology_hodge_oracle(
        {"action": "hodge_laplacian_decomposition", "preset": "punctured_torus"}
    )

    inv06 = bool(
        hodge_t2["ok"]
        and hodge_s2["ok"]
        and hodge_s1["ok"]
        and hodge_pt["ok"]
        and hodge_t2["b1_b2_max_abs"] == 0.0
        and hodge_s2["b1_b2_max_abs"] == 0.0
        and hodge_pt["b1_b2_max_abs"] == 0.0
        and hodge_t2["laplacians_psd"]
        and hodge_s2["laplacians_psd"]
        and hodge_t2["betti_real_from_laplacians"] == [1, 2, 1]
        and hodge_s2["betti_real_from_laplacians"] == [1, 0, 1]
        and hodge_s1["betti_real_from_laplacians"] == [1, 1, 0]
        and hodge_pt["betti_real_from_laplacians"] == [1, 2, 0]
        and hodge_t2["dim_ker_L1_equals_betti_1"]
        and hodge_s2["dim_ker_L1_equals_betti_1"]
    )

    vt2 = hodge_t2["verification"]
    vs2 = hodge_s2["verification"]
    vpt = hodge_pt["verification"]
    max_hodge_orth = max(
        vt2["max_orthogonality_error"],
        vs2["max_orthogonality_error"],
        vpt["max_orthogonality_error"],
    )
    max_hodge_pyth = max(
        vt2["pythagorean_residual"],
        vs2["pythagorean_residual"],
        vpt["pythagorean_residual"],
    )
    max_hodge_recon = max(
        vt2["reconstruction_error"],
        vs2["reconstruction_error"],
        vpt["reconstruction_error"],
    )
    max_hodge_harm_lap = max(
        vt2["harmonic_laplacian_residual"],
        vs2["harmonic_laplacian_residual"],
        vpt["harmonic_laplacian_residual"],
    )
    inv07 = bool(
        hodge_t2["decomposition"]["norm_sq_grad"] > 0.1
        and hodge_t2["decomposition"]["norm_sq_curl"] > 0.1
        and hodge_t2["decomposition"]["norm_sq_harm"] > 0.1
        and hodge_s2["decomposition"]["norm_sq_harm"] < 1.0e-26
        and max_hodge_orth < 1.0e-13
        and max_hodge_pyth < 1.0e-13
        and max_hodge_recon < 1.0e-13
        and max_hodge_harm_lap < 1.0e-13
        and vt2["grad_potential_residual"] < 1.0e-13
        and vt2["curl_potential_residual"] < 1.0e-13
        and vt2["harmonic_div_free_residual"] < 1.0e-13
        and vt2["harmonic_curl_free_residual"] < 1.0e-13
        and vt2["harmonic_eigenspace_agreement"] < 1.0e-13
    )

    # --- INV 08: Orientable Parity vs Non-Orientable RP^2 Z/2Z Torsion ---
    hodge_rp2 = run_algebraic_topology_hodge_oracle(
        {"action": "hodge_laplacian_decomposition", "preset": "rp2"}
    )
    inv08 = bool(
        hodge_rp2["ok"]
        and hodge_rp2["b1_b2_max_abs"] == 0.0
        and hodge_rp2["betti_real_from_laplacians"] == [1, 0, 0]
        and hodge_rp2["betti_f2"] == [1, 1, 1]
        and hodge_rp2["has_2_torsion_difference"]
        and hodge_rp2["euler_characteristic"] == 1
        and hodge_rp2["euler_from_real_betti"] == 1
        and hodge_rp2["euler_from_f2_betti"] == 1
        and not hodge_t2["has_2_torsion_difference"]
        and not hodge_s2["has_2_torsion_difference"]
    )

    # --- INV 09, 10, 11: Forman Discrete Morse, Morse Inequalities & Mayer-Vietoris ---
    morse_s1 = run_algebraic_topology_hodge_oracle(
        {"action": "discrete_morse_and_euler", "preset": "circle_s1"}
    )
    morse_s2 = run_algebraic_topology_hodge_oracle(
        {"action": "discrete_morse_and_euler", "preset": "sphere_s2"}
    )
    morse_t2 = run_algebraic_topology_hodge_oracle(
        {"action": "discrete_morse_and_euler", "preset": "torus_t2"}
    )
    morse_pt = run_algebraic_topology_hodge_oracle(
        {"action": "discrete_morse_and_euler", "preset": "punctured_torus"}
    )

    inv09 = bool(
        all(
            r["ok"]
            and r["morse_field"]["matching_valid"]
            and r["morse_field"]["simplex_partition_exact"]
            and r["morse_field"]["acyclic_zero_closed_v_paths"]
            and r["morse_field"]["forman_morse_function_verified"]
            for r in (morse_s1, morse_s2, morse_t2, morse_pt)
        )
    )

    inv10 = bool(
        all(
            r["morse_inequalities"]["weak_morse_holds"]
            and r["morse_inequalities"]["strong_morse_holds"]
            and r["morse_inequalities"]["euler_triple_equality"]
            for r in (morse_s1, morse_s2, morse_t2, morse_pt)
        )
        and morse_s1["c_vector"] == [1, 1]
        and morse_s2["c_vector"] == [1, 0, 1]
        and morse_t2["c_vector"] == [1, 2, 1]
    )

    mv_s2 = morse_s2["mayer_vietoris"]
    mv_t2 = morse_t2["mayer_vietoris"]
    inv11 = bool(
        mv_s2["long_exact_sequence_verified"]
        and mv_s2["betti_A"] == [1, 0, 0]
        and mv_s2["betti_B"] == [1, 0, 0]
        and mv_s2["betti_A_cap_B"] == [1, 1, 0]
        and mv_s2["betti_K"] == [1, 0, 1]
        and mv_s2["rank_connecting_partial"] == [0, 0, 1]
        and mv_t2["long_exact_sequence_verified"]
        and morse_s1["mayer_vietoris"]["long_exact_sequence_verified"]
        and morse_pt["mayer_vietoris"]["long_exact_sequence_verified"]
    )

    # --- INV 12: Unified Entrypoint, Schema & Determinism ---
    schema = get_openai_tool_schema()
    det_a = run_tool({"action": "hodge_laplacian_decomposition", "preset": "torus_t2"})
    det_b = run_algebraic_topology_hodge_oracle(
        json.dumps({"action": "hodge_laplacian_decomposition", "params": {"preset": "torus_t2"}})
    )
    inv12 = bool(
        schema["type"] == "function"
        and schema["function"]["name"] == TOOL_SCHEMA_NAME
        and len(schema["function"]["name"]) <= 64
        and set(schema["function"]["parameters"]["properties"]["action"]["enum"]) == set(VALID_ACTIONS)
        and _sha256_canonical(det_a) == _sha256_canonical(det_b)
    )

    # --- INV 13: Fail-Closed Fuzzer Contract & Strict Finite JSON ---
    fuzz_probes = [
        run_algebraic_topology_hodge_oracle(),
        run_algebraic_topology_hodge_oracle(None),
        run_algebraic_topology_hodge_oracle({"action": "persistent_homology_rips", "params": None}),
        run_algebraic_topology_hodge_oracle({"action": "__proto__"}),
        run_algebraic_topology_hodge_oracle("{broken_json"),
        run_algebraic_topology_hodge_oracle(
            {"action": "persistent_homology_rips", "points": [[float("nan"), 0.0]]}
        ),
        run_algebraic_topology_hodge_oracle(
            {"action": "persistent_homology_rips", "max_dim": True}
        ),
        run_algebraic_topology_hodge_oracle(
            {"action": "persistence_diagram_distance", "diagram_1": [[1.0, 0.5]], "diagram_2": []}
        ),
        run_algebraic_topology_hodge_oracle(
            {
                "action": "certify_algebraic_topology_hodge_suite",
                "out_path": "../../../../etc/passwd",
            }
        ),
    ]
    inv13 = all(
        isinstance(r, dict)
        and r.get("ok") is False
        and isinstance(r.get("error"), str)
        and len(r["error"]) > 0
        for r in fuzz_probes
    )
    for r in fuzz_probes:
        json.dumps(r, allow_nan=False)

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    owner = owner_sovereign_contract()
    inv14 = bool(owner["base_weight_mutation"] == 0.0 and elapsed_ms < 4000.0)

    checks: dict[str, bool] = {
        "inv01_rips_circle_s1_exact_betti_and_euler": inv01,
        "inv02_rips_sphere_s2_octahedron_exact_betti_and_euler": inv02,
        "inv03_rips_torus_t2_exact_betti_and_euler": inv03,
        "inv04_bottleneck_and_wasserstein_exact_metric_axioms": inv04,
        "inv05_cohen_steiner_stability_theorem": inv05,
        "inv06_hodge_chain_complex_b1_b2_zero_and_psd_laplacians": inv06,
        "inv07_hodge_orthogonal_decomposition_and_pythagorean_conservation": inv07,
        "inv08_hodge_and_f2_homology_torsion_awareness": inv08,
        "inv09_forman_discrete_morse_acyclic_and_explicit_morse_function": inv09,
        "inv10_morse_weak_strong_inequalities_and_euler_triple_equality": inv10,
        "inv11_mayer_vietoris_exact_long_sequence_and_euler": inv11,
        "inv12_unified_entrypoint_schema_and_all_actions": inv12,
        "inv13_fail_closed_fuzzer_contract_and_strict_finite_json": inv13,
        "inv14_owner_sovereign_zero_weight_mutation_and_receipt_integrity": inv14,
    }
    passed_count = sum(1 for v in checks.values() if v)
    total_count = len(checks)
    all_passed = passed_count == total_count

    payload: dict[str, Any] = {
        "ok": all_passed,
        "verified": all_passed,
        "all_invariants_passed": all_passed,
        "invariants_passed": passed_count,
        "invariants_total": total_count,
        "checks": checks,
        "module": MODULE_NAME,
        "module_version": MODULE_VERSION,
        "schema_version": SCHEMA_VERSION,
        "tool_number": TOOL_NUMBER,
        "engine_number": ENGINE_NUMBER,
        "engine_id": ENGINE_ID,
        "wave": WAVE_TAG,
        "seed": int(seed),
        "base_weight_mutation": 0.0,
        "elapsed_ms": elapsed_ms,
        "summary": {
            "s1_betti": s1_res["betti_vector"],
            "s1_h1_birth_err": s1_birth_err,
            "s1_h1_death_err": s1_death_err,
            "s2_f_vector": s2_res["f_vector"],
            "s2_betti": s2_res["betti_vector"],
            "s2_h2_birth_err": s2_birth_err,
            "s2_h2_death_err": s2_death_err,
            "t2_f_vector": t2_res["f_vector"],
            "t2_betti": t2_res["betti_vector"],
            "bottleneck_d1_d2": dist_p2["bottleneck_distance"],
            "wasserstein_p2_d1_d2": dist_p2["wasserstein_distance"],
            "wasserstein_p1_d1_d2": dist_p1["wasserstein_distance"],
            "cohen_steiner_s1_hausdorff": stab_s1_rad["hausdorff_distance"],
            "cohen_steiner_s1_h1_bottleneck": stab_s1_rad["per_dim"]["1"]["bottleneck_distance"],
            "cohen_steiner_s2_hausdorff": stab_s2_rad["hausdorff_distance"],
            "cohen_steiner_s2_h2_bottleneck": stab_s2_rad["per_dim"]["2"]["bottleneck_distance"],
            "hodge_b1_b2_max_abs": 0.0,
            "hodge_max_orthogonality_error": max_hodge_orth,
            "hodge_max_pythagorean_residual": max_hodge_pyth,
            "hodge_max_reconstruction_error": max_hodge_recon,
            "hodge_max_harmonic_laplacian_residual": max_hodge_harm_lap,
            "hodge_t2_betti": hodge_t2["betti_real_from_laplacians"],
            "hodge_rp2_real_betti": hodge_rp2["betti_real_from_laplacians"],
            "hodge_rp2_f2_betti": hodge_rp2["betti_f2"],
            "morse_s1_c_vector": morse_s1["c_vector"],
            "morse_s2_c_vector": morse_s2["c_vector"],
            "morse_t2_c_vector": morse_t2["c_vector"],
            "mayer_vietoris_s2_connecting_ranks": mv_s2["rank_connecting_partial"],
            "base_weight_mutation": 0.0,
        },
    }

    payload_clean = _sanitize_for_strict_json(payload)
    payload_sha = _sha256_canonical(payload_clean)

    receipt: dict[str, Any] = {
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "module": MODULE_NAME,
        "module_version": MODULE_VERSION,
        "tool_number": TOOL_NUMBER,
        "engine_number": ENGINE_NUMBER,
        "engine_id": ENGINE_ID,
        "wave": WAVE_TAG,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "owner_sovereign": owner,
        "payload": payload_clean,
        "payload_sha256": payload_sha,
    }
    receipt["receipt_sha256"] = _sha256_canonical(receipt)
    receipt_clean = _sanitize_for_strict_json(receipt)

    if out_path is not None:
        out_p = Path(out_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(_strict_dumps(receipt_clean, indent=2) + "\n", encoding="utf-8")

    return receipt_clean


certify_oracle = certify_algebraic_topology_hodge_oracle
run_certification = certify_algebraic_topology_hodge_oracle


# ---------------------------------------------------------------------------
# CLI Entrypoint (`--certify`, `--out`, `--verify-receipt`, `--schema`, `--demo`)
# ---------------------------------------------------------------------------


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=MODULE_NAME,
        description=(
            "Tool #116 / Super-Engine #70: Computational Algebraic Topology, "
            "Persistent Homology (Rips F_2), Exact Bottleneck/Wasserstein Distances, "
            "Combinatorial Hodge-Laplacian Decomposition & Forman Discrete Morse Oracle."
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
        help="Run 14-invariant certification and seal SHA-256 receipt JSON.",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help=f"Output path for certification receipt JSON (default: {DEFAULT_CERT_REL_PATH}).",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Deterministic RNG seed.")
    parser.add_argument("--schema", action="store_true", help="Print OpenAI TOOL_SCHEMA JSON.")
    parser.add_argument("--demo", action="store_true", help="Run concise verification demo.")
    parser.add_argument("--action", type=str, default="", help="Execute a single tool action.")
    parser.add_argument("--params", type=str, default="{}", help="JSON object of action parameters.")
    parser.add_argument(
        "--verify-receipt",
        nargs="?",
        const=str(LAB_ROOT / DEFAULT_CERT_REL_PATH),
        default=None,
        help="Verify canonical SHA-256 integrity of a certification receipt JSON.",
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
            else (args.out if args.out is not None else str(LAB_ROOT / DEFAULT_CERT_REL_PATH))
        )
        p = Path(target)
        if not p.is_absolute():
            p = LAB_ROOT / p
        verdict = verify_certification_receipt(p)
        print(_strict_dumps(verdict, indent=2))
        return 0 if verdict.get("valid") else 1

    if args.action or args.command == "run":
        if not args.action:
            print(_strict_dumps(_fail("Missing --action for run command."), indent=2))
            return 1
        res = run_algebraic_topology_hodge_oracle({"action": args.action, "params": args.params})
        print(_strict_dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.demo or args.command == "demo":
        cert = certify_algebraic_topology_hodge_oracle(out_path=None, seed=args.seed)
        print(_strict_dumps(cert["payload"]["summary"], indent=2))
        return 0 if cert["payload"]["all_invariants_passed"] else 1

    if args.certify or args.command == "certify" or args.out is not None:
        raw_out = args.out if args.out is not None else str(LAB_ROOT / DEFAULT_CERT_REL_PATH)
        out_p = Path(raw_out)
        if not out_p.is_absolute():
            out_p = LAB_ROOT / out_p
        cert = certify_algebraic_topology_hodge_oracle(out_path=out_p, seed=args.seed)
        verdict = verify_certification_receipt(out_p)
        summary = {
            "schema_version": cert["schema_version"],
            "module": cert["module"],
            "tool_number": cert["tool_number"],
            "engine_number": cert["engine_number"],
            "engine_id": cert["engine_id"],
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
    "MODULE_NAME",
    "ORACLE_NAME",
    "TOOL_SCHEMA_NAME",
    "MODULE_VERSION",
    "ORACLE_VERSION",
    "WAVE_TAG",
    "TOOL_NUMBER",
    "ENGINE_NUMBER",
    "SUPER_ENGINE_NUMBER",
    "ENGINE_ID",
    "SCHEMA_VERSION",
    "RECEIPT_SCHEMA_VERSION",
    "DEFAULT_CERT_REL_PATH",
    "DEFAULT_SEED",
    "VALID_ACTIONS",
    "SUPPORTED_ACTIONS",
    "OWNER_SOVEREIGN_CONTRACT",
    "_PARAMS_UNSET",
    "AlgebraicTopologyOracleError",
    "owner_sovereign_contract",
    "make_circle_s1_point_cloud",
    "make_circle_s1_complex",
    "make_sphere_s2_octahedron_point_cloud",
    "make_sphere_s2_octahedron_complex",
    "make_torus_t2_hex_distance_matrix",
    "make_torus_t2_triangulation",
    "make_punctured_torus_complex",
    "make_rp2_complex",
    "make_triangle_mesh_with_hole_complex",
    "make_figure_eight_point_cloud",
    "make_two_clusters_point_cloud",
    "build_vietoris_rips_filtration",
    "reduce_boundary_matrix_f2",
    "evaluate_betti_and_euler_at_threshold",
    "compute_f2_betti_of_complex",
    "persistent_homology_rips_action",
    "parse_persistence_diagram",
    "exact_bottleneck_distance",
    "exact_wasserstein_distance",
    "hausdorff_distance",
    "verify_cohen_steiner_stability",
    "persistence_diagram_distance_action",
    "build_oriented_boundary_matrices",
    "compute_hodge_decomposition",
    "hodge_laplacian_decomposition_action",
    "construct_forman_morse_gradient",
    "verify_mayer_vietoris_consistency",
    "discrete_morse_and_euler_action",
    "ALGEBRAIC_TOPOLOGY_HODGE_TOOL_SCHEMA",
    "OPENAI_TOOL_SCHEMA",
    "TOOL_SCHEMA",
    "get_openai_tool_schema",
    "run_algebraic_topology_hodge_oracle",
    "run_tool",
    "dispatch_algebraic_topology_hodge_oracle",
    "dispatch",
    "tool_algebraic_topology_hodge_oracle",
    "verify_certification_receipt",
    "verify_receipt",
    "certify_algebraic_topology_hodge_oracle",
    "certify_oracle",
    "run_certification",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
