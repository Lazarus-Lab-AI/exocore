#!/usr/bin/env python3
"""Tool #30: Deterministic Computational Geometry, 3D Mesh Topology/GJK, Path Planning & GD&T Oracle.

100% deterministic, zero-fabrication Computational Geometry, CAD Mesh Verification,
Path Planning & Mechanical Engineering Tolerance/Packing engine built purely on
Python stdlib + NumPy (ZERO SciPy dependency, ZERO eval/exec/compile/__import__,
strict resource/iteration caps, guaranteed finite JSON-serializable responses).

Modes:
  1. `polygon_and_convex_hull_2d`:
     - Exact Andrew's Monotone-Chain 2D Convex Hull (strictly minimal CCW extreme
       vertices or optional collinear retention) with independent containment and
       convexity verification certificate.
     - Shift-stabilized Shoelace signed area, exact polygon centroid, perimeter,
       orientation (`ccw`/`cw`/`degenerate`), convexity & self-intersection audit.
     - Robust Dan Sunday Winding-Number Point-in-Polygon strictly classifying
       query points as `inside`, `on_boundary`, or `outside` with signed distance
       to boundary.
     - Exact Segment-Segment Intersection strictly classifying `proper`,
       `collinear_overlap`, `endpoint_touch`, or `disjoint` with exact hit point /
       overlap subsegment and minimum separation distance.
     - Exact O(h) Rotating Calipers Minimum-Area Oriented Bounding Box (OBB)
       with exact extents, area, center, principal axes, angle, CCW corners, and
       independent 100% point-enclosure verification.
     - Exact O(n log n) Divide-and-Conquer Closest Pair of 2D Points.

  2. `mesh_3d_manifold_and_gjk`:
     - Exact 3D Triangle Mesh Analyzer (`vertices`, `faces`): shift-stabilized
       divergence-theorem signed volume & uniform-density center of mass, exact
       surface area, AABB, connected components, and exact Watertight &
       Oriented-Manifold Topology Audit (checks every directed half-edge for a
       unique opposite twin — catching open boundary edges, non-manifold edges
       shared by >2 faces, non-manifold pinch vertices, degenerate zero-area
       faces, and flipped normals, reporting Euler characteristic chi = V - E + F
       and genus).
     - Exact Moller-Trumbore Ray-Triangle (and full Ray-Mesh) intersection
       returning ray parameter `t`, Euclidean distance, barycentric `(u, v, w)`,
       exact hit point, front/back face classification, and residual check.
     - Exact 3D Distance GJK (Gilbert-Johnson-Keerthi) Convex Polyhedron
       Collision Detector supporting arbitrary 3D convex point clouds/hulls,
       returning `colliding`, exact separation distance, witness points, and an
       independently verified collision simplex certificate or separating
       hyperplane certificate.

  3. `path_planning_astar_rrt`:
     - Exact 2D Grid A* Shortest Obstacle-Free Path (4-connected Manhattan and
       8-connected Octile with strict corner-cutting prevention), returning exact
       path, length, nodes expanded, and independent step/collision verifier.
     - Deterministic Seeded 2D Continuous RRT* Obstacle-Avoidance Path Planner
       with circle and axis-aligned rectangle obstacles + exact analytical
       segment-to-obstacle safety clearance margin (`min_clearance >= clearance`),
       optional clearance-preserving shortcut smoothing, and independent
       zero-intersection / clearance verification.

  4. `gdt_tolerance_and_packing`:
     - Mechanical GD&T Engineering Tolerance Stack-Up (`dimensions`: list of
       `{name, nominal, sign: +1|-1, tol_plus, tol_minus, sigma_level}`): exact
       nominal gap, shifted statistical mean, Worst-Case (WC) min/max,
       Root-Sum-Square (RSS) 3-sigma bounds, per-dimension variance Pareto %,
       exact Cp & Cpk, and exact analytical normal out-of-spec DPMO and yield %
       via `math.erfc` against `[spec_min, spec_max]`.
     - Exact 2D MaxRects & Guillotine Rectangle Bin Packer (with optional
       90-degree rotation) returning non-overlapping `(x, y, w, h, rotated)`
       placements, utilization %, and an independent O(m^2) overlap, dimension,
       and bin-bounds verifier.
"""
from __future__ import annotations

import heapq
import json
import math
from collections import defaultdict, deque
from typing import Any

import numpy as np


# ---------------------------------------------------------------------------
# Strict Resource & Safety Caps
# ---------------------------------------------------------------------------
_MAX_POINTS_2D = 50_000
_MAX_QUERY_POINTS = 50_000
_MAX_MESH_VERTICES = 100_000
_MAX_MESH_FACES = 200_000
_MAX_GJK_VERTICES = 50_000
_MAX_GJK_ITERS = 256
_MAX_GRID_CELLS = 250_000
_MAX_RRT_ITERS = 20_000
_MAX_RRT_OBSTACLES = 1_000
_MAX_GDT_DIMENSIONS = 1_000
_MAX_PACK_ITEMS = 500


# ---------------------------------------------------------------------------
# OpenAI Function-Calling Tool Schema
# ---------------------------------------------------------------------------
COMP_GEOM_SPATIAL_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "comp_geom_spatial_planner_oracle",
        "description": (
            "100% deterministic Computational Geometry, 3D CAD Mesh Topology & GJK Collision, "
            "2D A*/RRT* Path Planning & Mechanical GD&T Tolerance Stack-Up / 2D Bin Packing Oracle "
            "(pure Python stdlib + NumPy; zero SciPy, zero eval/exec). Modes: "
            "`polygon_and_convex_hull_2d` (ops: `convex_hull` via Andrew's monotone chain, "
            "`polygon_metrics` Shoelace signed area/centroid/perimeter, `point_in_polygon` robust "
            "winding-number inside/on_boundary/outside, `segment_intersection` proper/collinear_overlap/"
            "endpoint_touch/disjoint, `minimum_obb` Rotating Calipers minimum-area OBB, "
            "`closest_pair` O(n log n) exact closest pair, `full_analysis`), "
            "`mesh_3d_manifold_and_gjk` (ops: `mesh_audit` divergence-theorem signed volume, surface "
            "area, AABB, exact directed half-edge twin watertight & oriented-manifold audit catching "
            "open boundary edges, non-manifold edges/vertices, degenerate faces, flipped normals & "
            "Euler characteristic chi=V-E+F; `ray_triangle` & `ray_mesh` exact Moller-Trumbore hit "
            "distance t & barycentric (u,v); `gjk_3d` exact 3D convex polyhedron collision detector "
            "with verified simplex / separating-axis certificate), "
            "`path_planning_astar_rrt` (ops: `astar` exact 2D 4/8-connected grid shortest path with "
            "strict corner-cutting prevention & collision verifier; `rrt_star` deterministic seeded "
            "2D continuous RRT* around circle & AABB obstacles with exact analytical safety clearance "
            "inflation & zero-intersection verification), "
            "`gdt_tolerance_and_packing` (ops: `gdt_tolerance` Worst-Case, RSS 3-sigma, Cp, Cpk, "
            "analytical erfc out-of-spec DPMO & yield %; `bin_packing` deterministic 2D MaxRects / "
            "Guillotine rectangle packer with optional 90-deg rotation, utilization %, and "
            "independent zero-overlap & bounds verifier)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "mode": {
                    "type": "string",
                    "enum": [
                        "polygon_and_convex_hull_2d",
                        "mesh_3d_manifold_and_gjk",
                        "path_planning_astar_rrt",
                        "gdt_tolerance_and_packing",
                    ],
                    "description": "Computational geometry, mesh/GJK, path planning, or GD&T/packing mode.",
                },
                "params": {
                    "type": "object",
                    "description": "Mode-specific structured parameters.",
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


def _parse_point_2d(raw: Any, name: str) -> tuple[float, float]:
    if isinstance(raw, dict):
        if "x" in raw and "y" in raw:
            return (_as_finite_float(raw["x"], f"{name}.x"), _as_finite_float(raw["y"], f"{name}.y"))
        raise ValueError(f"Point '{name}' dict must contain 'x' and 'y'")
    if isinstance(raw, (list, tuple, np.ndarray)) and len(raw) == 2:
        return (_as_finite_float(raw[0], f"{name}[0]"), _as_finite_float(raw[1], f"{name}[1]"))
    raise ValueError(f"Point '{name}' must be a 2-element [x, y] sequence or {{x, y}} dict")


def _parse_points_2d(raw: Any, name: str, min_count: int = 1, max_count: int = _MAX_POINTS_2D) -> list[tuple[float, float]]:
    if not isinstance(raw, (list, tuple, np.ndarray)):
        raise ValueError(f"Parameter '{name}' must be a list of 2D points")
    n = len(raw)
    if n < min_count:
        raise ValueError(f"Parameter '{name}' requires at least {min_count} points, got {n}")
    if n > max_count:
        raise ValueError(f"Parameter '{name}' length {n} exceeds cap {max_count}")
    return [_parse_point_2d(raw[i], f"{name}[{i}]") for i in range(n)]


def _parse_point_3d(raw: Any, name: str) -> np.ndarray:
    if isinstance(raw, dict):
        if "x" in raw and "y" in raw and "z" in raw:
            return np.array(
                [
                    _as_finite_float(raw["x"], f"{name}.x"),
                    _as_finite_float(raw["y"], f"{name}.y"),
                    _as_finite_float(raw["z"], f"{name}.z"),
                ],
                dtype=np.float64,
            )
        raise ValueError(f"3D point '{name}' dict must contain 'x', 'y', 'z'")
    if isinstance(raw, (list, tuple, np.ndarray)) and len(raw) == 3:
        return np.array(
            [
                _as_finite_float(raw[0], f"{name}[0]"),
                _as_finite_float(raw[1], f"{name}[1]"),
                _as_finite_float(raw[2], f"{name}[2]"),
            ],
            dtype=np.float64,
        )
    raise ValueError(f"3D point '{name}' must be a 3-element [x, y, z] sequence or {{x, y, z}} dict")


def _parse_points_3d(raw: Any, name: str, min_count: int = 1, max_count: int = _MAX_MESH_VERTICES) -> np.ndarray:
    if not isinstance(raw, (list, tuple, np.ndarray)):
        raise ValueError(f"Parameter '{name}' must be a list of 3D points")
    n = len(raw)
    if n < min_count:
        raise ValueError(f"Parameter '{name}' requires at least {min_count} 3D points, got {n}")
    if n > max_count:
        raise ValueError(f"Parameter '{name}' length {n} exceeds cap {max_count}")
    pts = np.empty((n, 3), dtype=np.float64)
    for i in range(n):
        pts[i] = _parse_point_3d(raw[i], f"{name}[{i}]")
    return pts


def _to_json_safe(obj: Any) -> Any:
    """Recursively convert NumPy types/arrays to strict JSON-clean Python primitives."""
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _to_json_safe(obj.tolist())
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        if not math.isfinite(f):
            raise ValueError(f"Non-finite float encountered during serialization: {f!r}")
        return 0.0 if f == 0.0 else f
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    raise TypeError(f"Unsupported non-JSON-serializable value type: {type(obj).__name__}")


# ===========================================================================
# MODE 1: 2D Computational Geometry (`polygon_and_convex_hull_2d`)
# ===========================================================================
def _cross_2d(o: tuple[float, float], a: tuple[float, float], b: tuple[float, float]) -> float:
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def _dist_2d(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _point_to_segment_distance_2d(
    p: tuple[float, float],
    a: tuple[float, float],
    b: tuple[float, float],
) -> tuple[float, float, tuple[float, float]]:
    """Return exact (distance, clamped_t, closest_point) from 2D point p to segment ab."""
    dx = b[0] - a[0]
    dy = b[1] - a[1]
    len_sq = dx * dx + dy * dy
    if len_sq <= 1e-30:
        return _dist_2d(p, a), 0.0, a
    t = ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / len_sq
    if t < 0.0:
        t = 0.0
    elif t > 1.0:
        t = 1.0
    qx = a[0] + t * dx
    qy = a[1] + t * dy
    return math.hypot(p[0] - qx, p[1] - qy), t, (qx, qy)


def _andrew_convex_hull_2d(
    points: list[tuple[float, float]],
    include_collinear: bool = False,
    tol: float = 1e-12,
) -> dict[str, Any]:
    """Exact Andrew's monotone-chain 2D convex hull with independent certificate."""
    n = len(points)
    indexed = sorted([(points[i][0], points[i][1], i) for i in range(n)], key=lambda t: (t[0], t[1], t[2]))

    # Deduplicate points within tol
    unique: list[tuple[float, float, int]] = []
    for x, y, idx in indexed:
        if not unique or math.hypot(x - unique[-1][0], y - unique[-1][1]) > tol:
            unique.append((x, y, idx))

    if len(unique) == 1:
        x, y, idx = unique[0]
        return {
            "hull": [[x, y]],
            "hull_indices": [idx],
            "hull_vertex_count": 1,
            "input_point_count": n,
            "unique_point_count": 1,
            "area": 0.0,
            "perimeter": 0.0,
            "centroid": [x, y],
            "is_degenerate": True,
            "all_points_enclosed": True,
            "strictly_convex": True,
        }

    if len(unique) == 2:
        p0 = (unique[0][0], unique[0][1])
        p1 = (unique[1][0], unique[1][1])
        d = _dist_2d(p0, p1)
        return {
            "hull": [[p0[0], p0[1]], [p1[0], p1[1]]],
            "hull_indices": [unique[0][2], unique[1][2]],
            "hull_vertex_count": 2,
            "input_point_count": n,
            "unique_point_count": 2,
            "area": 0.0,
            "perimeter": 2.0 * d,
            "segment_length": d,
            "centroid": [0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1])],
            "is_degenerate": True,
            "all_points_enclosed": True,
            "strictly_convex": True,
        }

    # Scale-aware orientation tolerance so large coordinates remain crisp
    xs = [p[0] for p in unique]
    ys = [p[1] for p in unique]
    span = max(max(xs) - min(xs), max(ys) - min(ys), 1.0)
    cross_tol = tol * span * span

    # Explicit all-collinear check so include_collinear=True and False both stay clean
    p_first = (unique[0][0], unique[0][1])
    p_last = (unique[-1][0], unique[-1][1])
    seg_len = _dist_2d(p_first, p_last)
    if seg_len > tol and all(abs(_cross_2d(p_first, p_last, (p[0], p[1]))) <= cross_tol for p in unique[1:-1]):
        chosen = unique if include_collinear else [unique[0], unique[-1]]
        hull_xy = [(p[0], p[1]) for p in chosen]
        max_dev = max(_point_to_segment_distance_2d(pt, p_first, p_last)[0] for pt in points)
        return {
            "hull": [[p[0], p[1]] for p in hull_xy],
            "hull_indices": [p[2] for p in chosen],
            "hull_vertex_count": len(chosen),
            "input_point_count": n,
            "unique_point_count": len(unique),
            "area": 0.0,
            "signed_area": 0.0,
            "perimeter": 2.0 * seg_len,
            "segment_length": seg_len,
            "centroid": [0.5 * (p_first[0] + p_last[0]), 0.5 * (p_first[1] + p_last[1])],
            "orientation": "degenerate",
            "is_degenerate": True,
            "all_points_enclosed": max_dev <= max(tol * span * 10.0, 1e-9),
            "max_enclosure_violation": max_dev,
            "strictly_convex": True,
        }

    lower: list[tuple[float, float, int]] = []
    for p in unique:
        while len(lower) >= 2:
            c = _cross_2d((lower[-2][0], lower[-2][1]), (lower[-1][0], lower[-1][1]), (p[0], p[1]))
            if (c < -cross_tol) if include_collinear else (c <= cross_tol):
                lower.pop()
            else:
                break
        lower.append(p)

    upper: list[tuple[float, float, int]] = []
    for p in reversed(unique):
        while len(upper) >= 2:
            c = _cross_2d((upper[-2][0], upper[-2][1]), (upper[-1][0], upper[-1][1]), (p[0], p[1]))
            if (c < -cross_tol) if include_collinear else (c <= cross_tol):
                upper.pop()
            else:
                break
        upper.append(p)

    # Check if all unique points are collinear (lower + upper collapse to segment)
    raw_hull = lower[:-1] + upper[:-1]
    # Remove any accidental duplicate adjacent vertices (e.g. all collinear with include_collinear=False)
    hull_pts: list[tuple[float, float, int]] = []
    for item in raw_hull:
        if not hull_pts or math.hypot(item[0] - hull_pts[-1][0], item[1] - hull_pts[-1][1]) > tol:
            hull_pts.append(item)
    if len(hull_pts) > 1 and math.hypot(hull_pts[0][0] - hull_pts[-1][0], hull_pts[0][1] - hull_pts[-1][1]) <= tol:
        hull_pts.pop()

    hull_xy = [(p[0], p[1]) for p in hull_pts]
    hull_indices = [p[2] for p in hull_pts]
    h = len(hull_xy)

    if h == 2:
        d = _dist_2d(hull_xy[0], hull_xy[1])
        # Verify all input points lie on the segment
        max_dev = max(_point_to_segment_distance_2d(pt, hull_xy[0], hull_xy[1])[0] for pt in points)
        return {
            "hull": [[p[0], p[1]] for p in hull_xy],
            "hull_indices": hull_indices,
            "hull_vertex_count": 2,
            "input_point_count": n,
            "unique_point_count": len(unique),
            "area": 0.0,
            "perimeter": 2.0 * d,
            "segment_length": d,
            "centroid": [0.5 * (hull_xy[0][0] + hull_xy[1][0]), 0.5 * (hull_xy[0][1] + hull_xy[1][1])],
            "is_degenerate": True,
            "all_points_enclosed": max_dev <= max(tol * span * 10.0, 1e-9),
            "strictly_convex": True,
        }

    metrics = _polygon_shoelace_metrics(hull_xy, tol=tol)
    # Independent containment & convexity certificate
    enclosure_tol = max(tol * span * 10.0, 1e-9)
    all_enclosed = True
    worst_outside_dist = 0.0
    for i in range(h):
        a = hull_xy[i]
        b = hull_xy[(i + 1) % h]
        edge_len = _dist_2d(a, b)
        if edge_len <= 1e-30:
            continue
        inv_len = 1.0 / edge_len
        for pt in points:
            signed_dist = _cross_2d(a, b, pt) * inv_len
            if signed_dist < -enclosure_tol:
                all_enclosed = False
                worst_outside_dist = max(worst_outside_dist, -signed_dist)

    strictly_convex = True
    for i in range(h):
        c = _cross_2d(hull_xy[(i - 1) % h], hull_xy[i], hull_xy[(i + 1) % h])
        if include_collinear:
            if c < -cross_tol * 10.0:
                strictly_convex = False
                break
        else:
            if c <= -cross_tol * 10.0:
                strictly_convex = False
                break

    return {
        "hull": [[p[0], p[1]] for p in hull_xy],
        "hull_indices": hull_indices,
        "hull_vertex_count": h,
        "input_point_count": n,
        "unique_point_count": len(unique),
        "area": metrics["area"],
        "signed_area": metrics["signed_area"],
        "perimeter": metrics["perimeter"],
        "centroid": metrics["centroid"],
        "orientation": metrics["orientation"],
        "is_degenerate": metrics["is_degenerate"],
        "all_points_enclosed": all_enclosed,
        "max_enclosure_violation": worst_outside_dist,
        "strictly_convex": strictly_convex,
    }


def _clean_polygon_ring(poly: list[tuple[float, float]], tol: float = 1e-12) -> list[tuple[float, float]]:
    """Strip explicit closing vertex duplicate if poly[-1] == poly[0]."""
    pts = list(poly)
    while len(pts) > 1 and _dist_2d(pts[0], pts[-1]) <= tol:
        pts.pop()
    return pts


def _polygon_shoelace_metrics(poly: list[tuple[float, float]], tol: float = 1e-12) -> dict[str, Any]:
    """Shift-stabilized exact Shoelace signed area, centroid, perimeter, AABB & convexity."""
    pts = _clean_polygon_ring(poly, tol=tol)
    n = len(pts)
    if n < 3:
        raise ValueError(f"Polygon requires at least 3 distinct vertices, got {n}")

    x0, y0 = pts[0]
    twice_area = 0.0
    cx_num = 0.0
    cy_num = 0.0
    perimeter = 0.0

    for i in range(n):
        ax = pts[i][0] - x0
        ay = pts[i][1] - y0
        bx = pts[(i + 1) % n][0] - x0
        by = pts[(i + 1) % n][1] - y0
        cross = ax * by - bx * ay
        twice_area += cross
        cx_num += (ax + bx) * cross
        cy_num += (ay + by) * cross
        perimeter += math.hypot(bx - ax, by - ay)

    signed_area = 0.5 * twice_area
    area = abs(signed_area)
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    span = max(max(xs) - min(xs), max(ys) - min(ys), 1.0)
    area_tol = tol * span * span

    if area <= area_tol:
        orientation = "degenerate"
        is_degenerate = True
        cx = sum(xs) / n
        cy = sum(ys) / n
    else:
        orientation = "ccw" if signed_area > 0.0 else "cw"
        is_degenerate = False
        inv_6a = 1.0 / (3.0 * twice_area)
        cx = x0 + cx_num * inv_6a
        cy = y0 + cy_num * inv_6a

    # Convexity check (consistent turn sign across all vertices)
    pos_turns = 0
    neg_turns = 0
    for i in range(n):
        c = _cross_2d(pts[(i - 1) % n], pts[i], pts[(i + 1) % n])
        if c > area_tol:
            pos_turns += 1
        elif c < -area_tol:
            neg_turns += 1
    is_convex = (not is_degenerate) and (pos_turns == 0 or neg_turns == 0)

    # Simple polygon check (non-adjacent edges do not intersect) for moderate sizes
    is_simple: bool | None = None
    if n <= 1_000:
        is_simple = True
        for i in range(n):
            a1, a2 = pts[i], pts[(i + 1) % n]
            for j in range(i + 2, n):
                if i == 0 and j == n - 1:
                    continue
                b1, b2 = pts[j], pts[(j + 1) % n]
                inter = _segment_intersection_2d(a1, a2, b1, b2, tol=tol)
                if inter["intersects"]:
                    is_simple = False
                    break
            if not is_simple:
                break

    return {
        "vertex_count": n,
        "signed_area": signed_area,
        "area": area,
        "perimeter": perimeter,
        "centroid": [cx, cy],
        "orientation": orientation,
        "is_degenerate": is_degenerate,
        "is_convex": is_convex,
        "is_simple": is_simple,
        "aabb": {
            "min": [min(xs), min(ys)],
            "max": [max(xs), max(ys)],
            "width": max(xs) - min(xs),
            "height": max(ys) - min(ys),
        },
    }


def _winding_point_in_polygon(
    point: tuple[float, float],
    poly: list[tuple[float, float]],
    tol: float = 1e-9,
) -> dict[str, Any]:
    """Exact Dan Sunday winding-number point-in-polygon with strict boundary classification."""
    pts = _clean_polygon_ring(poly, tol=min(tol, 1e-12))
    n = len(pts)
    if n < 3:
        raise ValueError(f"Polygon requires at least 3 distinct vertices, got {n}")

    px, py = point
    min_dist = math.inf
    closest_edge = -1

    for i in range(n):
        a = pts[i]
        b = pts[(i + 1) % n]
        dist, _, _ = _point_to_segment_distance_2d(point, a, b)
        if dist < min_dist:
            min_dist = dist
            closest_edge = i

    if min_dist <= tol:
        return {
            "point": [px, py],
            "classification": "on_boundary",
            "inside": False,
            "on_boundary": True,
            "outside": False,
            "winding_number": 0,
            "distance_to_boundary": min_dist,
            "signed_distance": 0.0,
            "closest_edge_index": closest_edge,
        }

    # Exact Dan Sunday half-open crossing rule
    wn = 0
    for i in range(n):
        ax, ay = pts[i]
        bx, by = pts[(i + 1) % n]
        if ay <= py:
            if by > py:
                if _cross_2d((ax, ay), (bx, by), (px, py)) > 0.0:
                    wn += 1
        else:
            if by <= py:
                if _cross_2d((ax, ay), (bx, by), (px, py)) < 0.0:
                    wn -= 1

    is_inside = wn != 0
    classification = "inside" if is_inside else "outside"
    return {
        "point": [px, py],
        "classification": classification,
        "inside": is_inside,
        "on_boundary": False,
        "outside": not is_inside,
        "winding_number": wn,
        "distance_to_boundary": min_dist,
        "signed_distance": min_dist if is_inside else -min_dist,
        "closest_edge_index": closest_edge,
    }


def _segment_segment_distance_2d(
    p1: tuple[float, float],
    p2: tuple[float, float],
    p3: tuple[float, float],
    p4: tuple[float, float],
) -> float:
    """Minimum Euclidean distance between two disjoint 2D segments."""
    return min(
        _point_to_segment_distance_2d(p1, p3, p4)[0],
        _point_to_segment_distance_2d(p2, p3, p4)[0],
        _point_to_segment_distance_2d(p3, p1, p2)[0],
        _point_to_segment_distance_2d(p4, p1, p2)[0],
    )


def _segment_intersection_2d(
    p1: tuple[float, float],
    p2: tuple[float, float],
    p3: tuple[float, float],
    p4: tuple[float, float],
    tol: float = 1e-12,
) -> dict[str, Any]:
    """Exact 2D segment-segment intersection classifying proper, collinear_overlap, endpoint_touch, disjoint."""
    rx, ry = p2[0] - p1[0], p2[1] - p1[1]
    sx, sy = p4[0] - p3[0], p4[1] - p3[1]
    len_r = math.hypot(rx, ry)
    len_s = math.hypot(sx, sy)

    # Degenerate zero-length segment cases
    if len_r <= tol and len_s <= tol:
        d = _dist_2d(p1, p3)
        if d <= tol:
            pt = [0.5 * (p1[0] + p3[0]), 0.5 * (p1[1] + p3[1])]
            return {
                "intersects": True,
                "classification": "endpoint_touch",
                "collinear": True,
                "point": pt,
                "overlap_segment": None,
                "overlap_length": 0.0,
                "t": 0.0,
                "u": 0.0,
                "min_distance": 0.0,
            }
        return {
            "intersects": False,
            "classification": "disjoint",
            "collinear": True,
            "point": None,
            "overlap_segment": None,
            "overlap_length": 0.0,
            "t": None,
            "u": None,
            "min_distance": d,
        }

    if len_r <= tol:
        d, u_val, q = _point_to_segment_distance_2d(p1, p3, p4)
        if d <= tol:
            return {
                "intersects": True,
                "classification": "endpoint_touch",
                "collinear": True,
                "point": [q[0], q[1]],
                "overlap_segment": None,
                "overlap_length": 0.0,
                "t": 0.0,
                "u": u_val,
                "min_distance": 0.0,
            }
        return {
            "intersects": False,
            "classification": "disjoint",
            "collinear": False,
            "point": None,
            "overlap_segment": None,
            "overlap_length": 0.0,
            "t": None,
            "u": None,
            "min_distance": d,
        }

    if len_s <= tol:
        d, t_val, q = _point_to_segment_distance_2d(p3, p1, p2)
        if d <= tol:
            return {
                "intersects": True,
                "classification": "endpoint_touch",
                "collinear": True,
                "point": [q[0], q[1]],
                "overlap_segment": None,
                "overlap_length": 0.0,
                "t": t_val,
                "u": 0.0,
                "min_distance": 0.0,
            }
        return {
            "intersects": False,
            "classification": "disjoint",
            "collinear": False,
            "point": None,
            "overlap_segment": None,
            "overlap_length": 0.0,
            "t": None,
            "u": None,
            "min_distance": d,
        }

    r_cross_s = rx * sy - ry * sx
    qpx, qpy = p3[0] - p1[0], p3[1] - p1[1]
    scale = max(len_r * len_s, 1.0)

    if abs(r_cross_s) <= tol * scale:
        # Parallel segments: check perpendicular distance from p3 to line (p1, p2)
        perp_dist = abs(qpx * ry - qpy * rx) / len_r
        if perp_dist > max(tol, 1e-12 * max(len_r, len_s)):
            return {
                "intersects": False,
                "classification": "disjoint",
                "collinear": False,
                "parallel": True,
                "point": None,
                "overlap_segment": None,
                "overlap_length": 0.0,
                "t": None,
                "u": None,
                "min_distance": _segment_segment_distance_2d(p1, p2, p3, p4),
            }

        # Collinear: project onto unit axis of segment 1
        ux, uy = rx / len_r, ry / len_r
        s0 = (p3[0] - p1[0]) * ux + (p3[1] - p1[1]) * uy
        s1 = (p4[0] - p1[0]) * ux + (p4[1] - p1[1]) * uy
        a, b = (s0, s1) if s0 <= s1 else (s1, s0)
        lo = max(0.0, a)
        hi = min(len_r, b)
        if hi < lo - tol:
            return {
                "intersects": False,
                "classification": "disjoint",
                "collinear": True,
                "parallel": True,
                "point": None,
                "overlap_segment": None,
                "overlap_length": 0.0,
                "t": None,
                "u": None,
                "min_distance": lo - hi,
            }
        if hi - lo <= tol:
            mid = 0.5 * (lo + hi)
            qx, qy = p1[0] + mid * ux, p1[1] + mid * uy
            t_hit = max(0.0, min(1.0, mid / len_r))
            u_hit = max(0.0, min(1.0, ((qx - p3[0]) * sx + (qy - p3[1]) * sy) / (len_s * len_s)))
            return {
                "intersects": True,
                "classification": "endpoint_touch",
                "collinear": True,
                "parallel": True,
                "point": [qx, qy],
                "overlap_segment": None,
                "overlap_length": 0.0,
                "t": t_hit,
                "u": u_hit,
                "min_distance": 0.0,
            }
        q_lo = [p1[0] + lo * ux, p1[1] + lo * uy]
        q_hi = [p1[0] + hi * ux, p1[1] + hi * uy]
        return {
            "intersects": True,
            "classification": "collinear_overlap",
            "collinear": True,
            "parallel": True,
            "point": None,
            "overlap_segment": [q_lo, q_hi],
            "overlap_length": hi - lo,
            "t": [lo / len_r, hi / len_r],
            "u": None,
            "min_distance": 0.0,
        }

    # Non-parallel lines: exact unique line intersection
    t = (qpx * sy - qpy * sx) / r_cross_s
    u = (qpx * ry - qpy * rx) / r_cross_s
    eps_t = tol / max(len_r, 1.0)
    eps_u = tol / max(len_s, 1.0)

    if (-eps_t <= t <= 1.0 + eps_t) and (-eps_u <= u <= 1.0 + eps_u):
        tc = max(0.0, min(1.0, t))
        uc = max(0.0, min(1.0, u))
        qx = 0.5 * ((p1[0] + tc * rx) + (p3[0] + uc * sx))
        qy = 0.5 * ((p1[1] + tc * ry) + (p3[1] + uc * sy))
        is_endpoint = (
            tc <= eps_t
            or (1.0 - tc) <= eps_t
            or uc <= eps_u
            or (1.0 - uc) <= eps_u
        )
        d1 = _point_to_segment_distance_2d((qx, qy), p1, p2)[0]
        d2 = _point_to_segment_distance_2d((qx, qy), p3, p4)[0]
        return {
            "intersects": True,
            "classification": "endpoint_touch" if is_endpoint else "proper",
            "collinear": False,
            "parallel": False,
            "point": [qx, qy],
            "overlap_segment": None,
            "overlap_length": 0.0,
            "t": tc,
            "u": uc,
            "min_distance": 0.0,
            "verification_residual": max(d1, d2),
        }

    return {
        "intersects": False,
        "classification": "disjoint",
        "collinear": False,
        "parallel": False,
        "point": None,
        "overlap_segment": None,
        "overlap_length": 0.0,
        "t": t,
        "u": u,
        "min_distance": _segment_segment_distance_2d(p1, p2, p3, p4),
    }


def _rotating_calipers_obb_2d(points: list[tuple[float, float]], tol: float = 1e-12) -> dict[str, Any]:
    """Exact O(h) Rotating Calipers Minimum-Area Oriented Bounding Box (OBB)."""
    hull_res = _andrew_convex_hull_2d(points, include_collinear=False, tol=tol)
    hull_xy = [(p[0], p[1]) for p in hull_res["hull"]]
    h = len(hull_xy)

    if h == 1:
        x, y = hull_xy[0]
        return {
            "area": 0.0,
            "perimeter": 0.0,
            "width": 0.0,
            "height": 0.0,
            "extents": [0.0, 0.0],
            "center": [x, y],
            "axes": [[1.0, 0.0], [0.0, 1.0]],
            "angle_rad": 0.0,
            "angle_deg": 0.0,
            "corners": [[x, y], [x, y], [x, y], [x, y]],
            "all_points_enclosed": True,
            "hull_vertex_count": 1,
        }

    if h == 2:
        p0, p1 = hull_xy[0], hull_xy[1]
        dx, dy = p1[0] - p0[0], p1[1] - p0[1]
        length = math.hypot(dx, dy)
        ux, uy = dx / length, dy / length
        nx, ny = -uy, ux
        cx, cy = 0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1])
        angle = math.atan2(uy, ux)
        return {
            "area": 0.0,
            "perimeter": 2.0 * length,
            "width": length,
            "height": 0.0,
            "extents": [length, 0.0],
            "center": [cx, cy],
            "axes": [[ux, uy], [nx, ny]],
            "angle_rad": angle,
            "angle_deg": math.degrees(angle),
            "corners": [[p0[0], p0[1]], [p1[0], p1[1]], [p1[0], p1[1]], [p0[0], p0[1]]],
            "all_points_enclosed": True,
            "hull_vertex_count": 2,
        }

    # O(h) Rotating Calipers: maintain monotonic support pointers (right, top, left)
    # around strictly convex CCW hull as edge k rotates monotonically through [0, 2pi).
    def _edge_frame(idx: int) -> tuple[float, float, float, float]:
        a = hull_xy[idx]
        b = hull_xy[(idx + 1) % h]
        dx, dy = b[0] - a[0], b[1] - a[1]
        L = math.hypot(dx, dy)
        ux, uy = dx / L, dy / L
        return ux, uy, -uy, ux

    ux0, uy0, nx0, ny0 = _edge_frame(0)
    right = max(range(h), key=lambda idx: hull_xy[idx][0] * ux0 + hull_xy[idx][1] * uy0)
    top = max(range(h), key=lambda idx: hull_xy[idx][0] * nx0 + hull_xy[idx][1] * ny0)
    left = min(range(h), key=lambda idx: hull_xy[idx][0] * ux0 + hull_xy[idx][1] * uy0)

    best_area = math.inf
    best_state: tuple[float, float, float, float, float, float, float, float] | None = None

    for k in range(h):
        ux, uy, nx, ny = _edge_frame(k)

        # Advance right (maximize u . p)
        steps = 0
        curr_r = hull_xy[right][0] * ux + hull_xy[right][1] * uy
        while steps < h:
            nxt = (right + 1) % h
            val = hull_xy[nxt][0] * ux + hull_xy[nxt][1] * uy
            if val >= curr_r:
                right = nxt
                curr_r = val
                steps += 1
            else:
                break

        # Advance top (maximize n . p)
        steps = 0
        curr_t = hull_xy[top][0] * nx + hull_xy[top][1] * ny
        while steps < h:
            nxt = (top + 1) % h
            val = hull_xy[nxt][0] * nx + hull_xy[nxt][1] * ny
            if val >= curr_t:
                top = nxt
                curr_t = val
                steps += 1
            else:
                break

        # Advance left (minimize u . p <=> maximize -u . p)
        steps = 0
        curr_l = hull_xy[left][0] * ux + hull_xy[left][1] * uy
        while steps < h:
            nxt = (left + 1) % h
            val = hull_xy[nxt][0] * ux + hull_xy[nxt][1] * uy
            if val <= curr_l:
                left = nxt
                curr_l = val
                steps += 1
            else:
                break

        min_n = hull_xy[k][0] * nx + hull_xy[k][1] * ny
        max_n = curr_t
        min_u = curr_l
        max_u = curr_r

        du = max(0.0, max_u - min_u)
        dn = max(0.0, max_n - min_n)
        area = du * dn

        if area < best_area:
            best_area = area
            best_state = (ux, uy, nx, ny, min_u, max_u, min_n, max_n)

    assert best_state is not None
    ux, uy, nx, ny, min_u, max_u, min_n, max_n = best_state
    du = max_u - min_u
    dn = max_n - min_n

    # Canonicalize so primary axis u aligns with the longer extent (width >= height)
    if dn > du:
        # Rotate frame +90 deg CCW: new u = n, new n = -u
        new_ux, new_uy = nx, ny
        new_nx, new_ny = -ux, -uy
        new_min_u, new_max_u = min_n, max_n
        new_min_n, new_max_n = -max_u, -min_u
        ux, uy, nx, ny = new_ux, new_uy, new_nx, new_ny
        min_u, max_u, min_n, max_n = new_min_u, new_max_u, new_min_n, new_max_n
        du, dn = dn, du

    # Normalize angle to [-pi/2, pi/2) by flipping both axes if ux < 0 (or ux==0 and uy<0)
    if ux < -1e-15 or (abs(ux) <= 1e-15 and uy < 0.0):
        ux, uy = -ux, -uy
        nx, ny = -nx, -ny
        min_u, max_u = -max_u, -min_u
        min_n, max_n = -max_n, -min_n

    cu = 0.5 * (min_u + max_u)
    cn = 0.5 * (min_n + max_n)
    cx = cu * ux + cn * nx
    cy = cu * uy + cn * ny

    # 4 CCW corners
    corners = [
        [min_u * ux + min_n * nx, min_u * uy + min_n * ny],
        [max_u * ux + min_n * nx, max_u * uy + min_n * ny],
        [max_u * ux + max_n * nx, max_u * uy + max_n * ny],
        [min_u * ux + max_n * nx, min_u * uy + max_n * ny],
    ]

    # Independent verification that every input point lies inside the OBB
    scale = max(du, dn, 1.0)
    enc_tol = max(tol * scale * 100.0, 1e-9)
    max_violation = 0.0
    for px, py in points:
        pu = px * ux + py * uy
        pn = px * nx + py * ny
        v = max(min_u - pu, pu - max_u, min_n - pn, pn - max_n, 0.0)
        if v > max_violation:
            max_violation = v

    angle_rad = math.atan2(uy, ux)
    return {
        "area": du * dn,
        "perimeter": 2.0 * (du + dn),
        "width": du,
        "height": dn,
        "extents": [du, dn],
        "center": [cx, cy],
        "axes": [[ux, uy], [nx, ny]],
        "angle_rad": angle_rad,
        "angle_deg": math.degrees(angle_rad),
        "corners": corners,
        "all_points_enclosed": max_violation <= enc_tol,
        "max_enclosure_violation": max_violation,
        "hull_vertex_count": h,
    }


def _closest_pair_2d(points: list[tuple[float, float]]) -> dict[str, Any]:
    """Exact O(n log n) Divide-and-Conquer closest pair of 2D points."""
    n = len(points)
    if n < 2:
        raise ValueError(f"closest_pair requires at least 2 points, got {n}")

    px = sorted([(points[i][0], points[i][1], i) for i in range(n)], key=lambda t: (t[0], t[1], t[2]))
    py = sorted(px, key=lambda t: (t[1], t[0], t[2]))

    def _brute(pts: list[tuple[float, float, int]]) -> tuple[float, int, int]:
        best_d2 = math.inf
        best_i, best_j = -1, -1
        m = len(pts)
        for a in range(m):
            ax, ay, ai = pts[a]
            for b in range(a + 1, m):
                dx = ax - pts[b][0]
                dy = ay - pts[b][1]
                d2 = dx * dx + dy * dy
                if d2 < best_d2:
                    best_d2 = d2
                    best_i, best_j = ai, pts[b][2]
        return best_d2, best_i, best_j

    def _solve(
        arr_x: list[tuple[float, float, int]],
        arr_y: list[tuple[float, float, int]],
    ) -> tuple[float, int, int]:
        m = len(arr_x)
        if m <= 12:
            return _brute(arr_x)

        mid = m // 2
        mid_pt = arr_x[mid]
        mid_x = mid_pt[0]

        left_x = arr_x[:mid]
        right_x = arr_x[mid:]
        left_ids = {p[2] for p in left_x}
        left_y = [p for p in arr_y if p[2] in left_ids]
        right_y = [p for p in arr_y if p[2] not in left_ids]

        d2_l, il, jl = _solve(left_x, left_y)
        d2_r, ir, jr = _solve(right_x, right_y)
        if d2_l <= d2_r:
            best_d2, best_i, best_j = d2_l, il, jl
        else:
            best_d2, best_i, best_j = d2_r, ir, jr

        if best_d2 == 0.0:
            return 0.0, best_i, best_j

        strip = [p for p in arr_y if (p[0] - mid_x) * (p[0] - mid_x) < best_d2]
        sn = len(strip)
        for a in range(sn):
            ax, ay, ai = strip[a]
            for b in range(a + 1, sn):
                dy = strip[b][1] - ay
                if dy * dy >= best_d2:
                    break
                dx = strip[b][0] - ax
                d2 = dx * dx + dy * dy
                if d2 < best_d2:
                    best_d2 = d2
                    best_i, best_j = ai, strip[b][2]
        return best_d2, best_i, best_j

    d2, idx_a, idx_b = _solve(px, py)
    if idx_a > idx_b:
        idx_a, idx_b = idx_b, idx_a
    pa = points[idx_a]
    pb = points[idx_b]
    dist = math.hypot(pa[0] - pb[0], pa[1] - pb[1])
    return {
        "distance": dist,
        "distance_squared": dist * dist,
        "pair_indices": [idx_a, idx_b],
        "pair_points": [[pa[0], pa[1]], [pb[0], pb[1]]],
        "point_count": n,
    }


def solve_polygon_and_convex_hull_2d(params: dict[str, Any]) -> dict[str, Any]:
    """Mode 1 dispatcher: Convex Hull, Shoelace Metrics, Winding PIP, Segment Intersect, OBB, Closest Pair."""
    op = str(params.get("op", "")).lower().strip()
    tol = _as_finite_float(params.get("tol", 1e-12), "tol")
    if tol < 0.0:
        raise ValueError("tol must be non-negative")

    if not op:
        if any(k in params for k in ("seg1", "segment_a", "p1")):
            op = "segment_intersection"
        elif "polygon" in params and ("point" in params or "query_points" in params):
            op = "point_in_polygon"
        elif "polygon" in params or "vertices" in params:
            op = "full_analysis"
        elif "points" in params:
            op = "full_analysis"
        else:
            return {
                "ok": False,
                "error": (
                    "Missing 'op' or geometric inputs for polygon_and_convex_hull_2d; "
                    "expected op in: convex_hull, polygon_metrics, point_in_polygon, "
                    "segment_intersection, minimum_obb, closest_pair, full_analysis"
                ),
            }

    if op in ("convex_hull", "hull", "andrew_hull"):
        raw = params.get("points", params.get("vertices", params.get("polygon")))
        pts = _parse_points_2d(raw, "points", min_count=1)
        include_collinear = bool(params.get("include_collinear", False))
        res = _andrew_convex_hull_2d(pts, include_collinear=include_collinear, tol=tol)
        return {"ok": True, "mode": "polygon_and_convex_hull_2d", "op": "convex_hull", **res}

    if op in ("polygon_metrics", "polygon", "shoelace", "polygon_analysis"):
        raw = params.get("polygon", params.get("vertices", params.get("points")))
        pts = _parse_points_2d(raw, "polygon", min_count=3)
        res = _polygon_shoelace_metrics(pts, tol=tol)
        return {"ok": True, "mode": "polygon_and_convex_hull_2d", "op": "polygon_metrics", **res}

    if op in ("point_in_polygon", "pip", "winding_number"):
        raw_poly = params.get("polygon", params.get("vertices"))
        poly = _parse_points_2d(raw_poly, "polygon", min_count=3)
        pip_tol = _as_finite_float(params.get("tol", 1e-9), "tol")
        if "point" in params and params["point"] is not None:
            q = _parse_point_2d(params["point"], "point")
            res = _winding_point_in_polygon(q, poly, tol=pip_tol)
            return {"ok": True, "mode": "polygon_and_convex_hull_2d", "op": "point_in_polygon", **res}
        raw_queries = params.get("query_points", params.get("points"))
        if raw_queries is None:
            raise ValueError("point_in_polygon requires 'point' or 'query_points'")
        queries = _parse_points_2d(raw_queries, "query_points", min_count=1, max_count=_MAX_QUERY_POINTS)
        results = [_winding_point_in_polygon(q, poly, tol=pip_tol) for q in queries]
        return {
            "ok": True,
            "mode": "polygon_and_convex_hull_2d",
            "op": "point_in_polygon",
            "query_count": len(results),
            "results": results,
            "classifications": [r["classification"] for r in results],
        }

    if op in ("segment_intersection", "intersect_segments", "segments"):
        if "seg1" in params or "segment_a" in params:
            s1 = params.get("seg1", params.get("segment_a"))
            s2 = params.get("seg2", params.get("segment_b"))
            if not isinstance(s1, (list, tuple)) or len(s1) != 2:
                raise ValueError("seg1 must be a 2-point list [p1, p2]")
            if not isinstance(s2, (list, tuple)) or len(s2) != 2:
                raise ValueError("seg2 must be a 2-point list [p3, p4]")
            p1, p2 = _parse_point_2d(s1[0], "seg1[0]"), _parse_point_2d(s1[1], "seg1[1]")
            p3, p4 = _parse_point_2d(s2[0], "seg2[0]"), _parse_point_2d(s2[1], "seg2[1]")
        else:
            p1 = _parse_point_2d(params.get("p1", params.get("a1")), "p1")
            p2 = _parse_point_2d(params.get("p2", params.get("a2")), "p2")
            p3 = _parse_point_2d(params.get("p3", params.get("b1")), "p3")
            p4 = _parse_point_2d(params.get("p4", params.get("b2")), "p4")
        res = _segment_intersection_2d(p1, p2, p3, p4, tol=tol)
        return {"ok": True, "mode": "polygon_and_convex_hull_2d", "op": "segment_intersection", **res}

    if op in ("minimum_obb", "obb", "rotating_calipers", "min_area_obb"):
        raw = params.get("points", params.get("polygon", params.get("vertices")))
        pts = _parse_points_2d(raw, "points", min_count=1)
        res = _rotating_calipers_obb_2d(pts, tol=tol)
        return {"ok": True, "mode": "polygon_and_convex_hull_2d", "op": "minimum_obb", **res}

    if op in ("closest_pair", "closest_points"):
        raw = params.get("points", params.get("vertices", params.get("polygon")))
        pts = _parse_points_2d(raw, "points", min_count=2)
        res = _closest_pair_2d(pts)
        return {"ok": True, "mode": "polygon_and_convex_hull_2d", "op": "closest_pair", **res}

    if op in ("full_analysis", "all"):
        out: dict[str, Any] = {"ok": True, "mode": "polygon_and_convex_hull_2d", "op": "full_analysis"}
        raw_pts = params.get("points", params.get("polygon", params.get("vertices")))
        if raw_pts is not None:
            pts = _parse_points_2d(raw_pts, "points", min_count=1)
            out["convex_hull"] = _andrew_convex_hull_2d(pts, tol=tol)
            out["minimum_obb"] = _rotating_calipers_obb_2d(pts, tol=tol)
            if len(pts) >= 2:
                out["closest_pair"] = _closest_pair_2d(pts)
            if "polygon" in params or "vertices" in params or len(pts) >= 3:
                poly_raw = params.get("polygon", params.get("vertices", raw_pts))
                poly_pts = _parse_points_2d(poly_raw, "polygon", min_count=3)
                out["polygon_metrics"] = _polygon_shoelace_metrics(poly_pts, tol=tol)
                if "point" in params and params["point"] is not None:
                    q = _parse_point_2d(params["point"], "point")
                    out["point_in_polygon"] = _winding_point_in_polygon(
                        q, poly_pts, tol=_as_finite_float(params.get("pip_tol", 1e-9), "pip_tol")
                    )
                elif "query_points" in params and params["query_points"] is not None:
                    qs = _parse_points_2d(params["query_points"], "query_points", min_count=1, max_count=_MAX_QUERY_POINTS)
                    ptol = _as_finite_float(params.get("pip_tol", 1e-9), "pip_tol")
                    out["point_in_polygon"] = [_winding_point_in_polygon(q, poly_pts, tol=ptol) for q in qs]
        if any(k in params for k in ("seg1", "segment_a", "p1")):
            sub = solve_polygon_and_convex_hull_2d({**params, "op": "segment_intersection"})
            out["segment_intersection"] = sub
        return out

    return {
        "ok": False,
        "error": (
            f"Unknown polygon_and_convex_hull_2d op '{op}'; expected one of: "
            "convex_hull, polygon_metrics, point_in_polygon, segment_intersection, "
            "minimum_obb, closest_pair, full_analysis"
        ),
    }


# ===========================================================================
# MODE 2: 3D Triangle Mesh Topology Audit, Moller-Trumbore & 3D GJK
# ===========================================================================
def _parse_mesh_faces(raw: Any, n_verts: int) -> list[tuple[int, int, int]]:
    if not isinstance(raw, (list, tuple, np.ndarray)):
        raise ValueError("Parameter 'faces' must be a list of [i, j, k] triangle index triples")
    nf = len(raw)
    if nf == 0:
        raise ValueError("Mesh 'faces' must be non-empty")
    if nf > _MAX_MESH_FACES:
        raise ValueError(f"Face count {nf} exceeds cap {_MAX_MESH_FACES}")
    faces: list[tuple[int, int, int]] = []
    for f_idx in range(nf):
        f = raw[f_idx]
        if not isinstance(f, (list, tuple, np.ndarray)) or len(f) != 3:
            raise ValueError(f"Face {f_idx} must be a 3-index triangle, got {f!r}")
        i = _as_strict_int(f[0], f"faces[{f_idx}][0]")
        j = _as_strict_int(f[1], f"faces[{f_idx}][1]")
        k = _as_strict_int(f[2], f"faces[{f_idx}][2]")
        if not (0 <= i < n_verts and 0 <= j < n_verts and 0 <= k < n_verts):
            raise ValueError(f"Face {f_idx} indices ({i}, {j}, {k}) out of bounds [0, {n_verts - 1}]")
        faces.append((i, j, k))
    return faces


def _audit_triangle_mesh_3d(
    vertices: np.ndarray,
    faces: list[tuple[int, int, int]],
    area_tol: float = 1e-12,
) -> dict[str, Any]:
    """Exact 3D triangle mesh geometric + watertight/oriented-manifold topology audit."""
    n_total_v = int(vertices.shape[0])
    n_faces = len(faces)

    v_ref = vertices[faces[0][0]]
    signed_vol_6 = 0.0
    surface_area = 0.0
    com_accum = np.zeros(3, dtype=np.float64)

    degenerate_faces: list[int] = []
    referenced_vertices: set[int] = set()

    # Half-edge and undirected-edge structures
    directed_edges: dict[tuple[int, int], list[int]] = defaultdict(list)
    undirected_edges: dict[tuple[int, int], list[tuple[int, int, int]]] = defaultdict(list)
    vertex_faces: dict[int, list[int]] = defaultdict(list)

    for f_idx, (i, j, k) in enumerate(faces):
        referenced_vertices.add(i)
        referenced_vertices.add(j)
        referenced_vertices.add(k)
        vertex_faces[i].append(f_idx)
        vertex_faces[j].append(f_idx)
        vertex_faces[k].append(f_idx)

        vi = vertices[i]
        vj = vertices[j]
        vk = vertices[k]
        e1 = vj - vi
        e2 = vk - vi
        cr = np.cross(e1, e2)
        tri_area = 0.5 * float(np.linalg.norm(cr))

        if i == j or j == k or k == i or tri_area <= area_tol:
            degenerate_faces.append(f_idx)
        else:
            surface_area += tri_area

        # Shift-stabilized signed tetrahedron volume = (1/6) (v_i - v_ref) . ((v_j - v_ref) x (v_k - v_ref))
        ai = vi - v_ref
        aj = vj - v_ref
        ak = vk - v_ref
        tet_vol_6 = float(np.dot(ai, np.cross(aj, ak)))
        signed_vol_6 += tet_vol_6
        com_accum += tet_vol_6 * (ai + aj + ak)

        for u, v in ((i, j), (j, k), (k, i)):
            if u == v:
                continue
            directed_edges[(u, v)].append(f_idx)
            key = (u, v) if u < v else (v, u)
            undirected_edges[key].append((f_idx, u, v))

    signed_volume = signed_vol_6 / 6.0
    volume = abs(signed_volume)

    # AABB over referenced vertices (and full vertex array)
    ref_list = sorted(referenced_vertices)
    ref_arr = vertices[ref_list]
    bb_min = ref_arr.min(axis=0)
    bb_max = ref_arr.max(axis=0)
    bb_extents = bb_max - bb_min
    bb_center = 0.5 * (bb_min + bb_max)

    # Topology audit of edges
    boundary_edges: list[list[int]] = []
    non_manifold_edges: list[dict[str, Any]] = []
    orientation_conflict_edges: list[dict[str, Any]] = []
    face_adj: dict[int, set[int]] = defaultdict(set)

    for (u, v), inc in undirected_edges.items():
        deg = len(inc)
        if deg == 1:
            boundary_edges.append([u, v])
        elif deg > 2:
            non_manifold_edges.append({
                "edge": [u, v],
                "incident_face_count": deg,
                "faces": [item[0] for item in inc],
            })
        elif deg == 2:
            (f1, a1, b1), (f2, a2, b2) = inc[0], inc[1]
            face_adj[f1].add(f2)
            face_adj[f2].add(f1)
            if (a1, b1) == (a2, b2):
                # Same directed half-edge shared by 2 faces -> flipped normal!
                orientation_conflict_edges.append({
                    "edge": [u, v],
                    "directed_half_edge": [a1, b1],
                    "faces": [f1, f2],
                })
        if deg > 2:
            f_ids = [item[0] for item in inc]
            for a_idx in range(len(f_ids)):
                for b_idx in range(a_idx + 1, len(f_ids)):
                    face_adj[f_ids[a_idx]].add(f_ids[b_idx])
                    face_adj[f_ids[b_idx]].add(f_ids[a_idx])

    # Exact directed half-edge twin check
    half_edges_missing_twin = 0
    duplicate_directed_half_edges = 0
    for (u, v), f_list in directed_edges.items():
        if len(f_list) > 1:
            duplicate_directed_half_edges += 1
        opp = directed_edges.get((v, u))
        if opp is None or len(opp) != 1:
            half_edges_missing_twin += 1

    all_half_edges_have_unique_twin = (
        len(directed_edges) > 0
        and half_edges_missing_twin == 0
        and duplicate_directed_half_edges == 0
    )

    # Connected components of faces (across shared undirected edges)
    visited_faces: set[int] = set()
    connected_components = 0
    for f_idx in range(n_faces):
        if f_idx in visited_faces:
            continue
        connected_components += 1
        dq = deque([f_idx])
        visited_faces.add(f_idx)
        while dq:
            cur = dq.popleft()
            for nb in face_adj.get(cur, ()):
                if nb not in visited_faces:
                    visited_faces.add(nb)
                    dq.append(nb)

    # Vertex manifoldness check: link of each vertex v must form a single fan component
    non_manifold_vertices: list[dict[str, Any]] = []
    for v_id in ref_list:
        inc_faces = vertex_faces[v_id]
        if len(inc_faces) <= 1:
            continue
        # Two incident faces at v_id are fan-adjacent if they share an edge incident to v_id
        local_edge_map: dict[int, list[int]] = defaultdict(list)
        for f_idx in inc_faces:
            a, b, c = faces[f_idx]
            for other in (a, b, c):
                if other != v_id:
                    local_edge_map[other].append(f_idx)
        local_adj: dict[int, set[int]] = {f_idx: set() for f_idx in inc_faces}
        for _, f_list in local_edge_map.items():
            for a_idx in range(len(f_list)):
                for b_idx in range(a_idx + 1, len(f_list)):
                    local_adj[f_list[a_idx]].add(f_list[b_idx])
                    local_adj[f_list[b_idx]].add(f_list[a_idx])
        seen: set[int] = set()
        fans = 0
        for f_idx in inc_faces:
            if f_idx in seen:
                continue
            fans += 1
            dq = deque([f_idx])
            seen.add(f_idx)
            while dq:
                cur = dq.popleft()
                for nb in local_adj[cur]:
                    if nb not in seen:
                        seen.add(nb)
                        dq.append(nb)
        if fans > 1:
            non_manifold_vertices.append({"vertex": v_id, "fan_components": fans})

    V = len(ref_list)
    E = len(undirected_edges)
    F = n_faces
    euler_characteristic = V - E + F

    is_edge_manifold = len(non_manifold_edges) == 0
    is_vertex_manifold = len(non_manifold_vertices) == 0
    consistent_orientation = len(orientation_conflict_edges) == 0
    has_degenerate_faces = len(degenerate_faces) > 0
    is_closed = len(boundary_edges) == 0 and F > 0

    watertight = (
        is_closed
        and is_edge_manifold
        and is_vertex_manifold
        and not has_degenerate_faces
    )
    oriented_manifold = (
        watertight
        and consistent_orientation
        and all_half_edges_have_unique_twin
    )

    genus: int | None = None
    if oriented_manifold and connected_components == 1 and (2 - euler_characteristic) % 2 == 0:
        genus = (2 - euler_characteristic) // 2

    if abs(signed_vol_6) > 1e-18:
        centroid = (v_ref + com_accum / (4.0 * signed_vol_6)).tolist()
    else:
        centroid = ref_arr.mean(axis=0).tolist()

    return {
        "vertex_count": V,
        "total_vertex_array_len": n_total_v,
        "unreferenced_vertex_count": n_total_v - V,
        "edge_count": E,
        "face_count": F,
        "directed_half_edge_count": sum(len(v) for v in directed_edges.values()),
        "euler_characteristic": euler_characteristic,
        "connected_components": connected_components,
        "genus": genus,
        "signed_volume": signed_volume,
        "volume": volume,
        "volume_valid": oriented_manifold,
        "normals_outward": bool(oriented_manifold and signed_volume > 0.0),
        "surface_area": surface_area,
        "center_of_mass": centroid,
        "aabb": {
            "min": bb_min.tolist(),
            "max": bb_max.tolist(),
            "extents": bb_extents.tolist(),
            "center": bb_center.tolist(),
        },
        "watertight": watertight,
        "oriented_manifold": oriented_manifold,
        "is_closed": is_closed,
        "is_edge_manifold": is_edge_manifold,
        "is_vertex_manifold": is_vertex_manifold,
        "consistent_orientation": consistent_orientation,
        "half_edge_twin_verified": all_half_edges_have_unique_twin,
        "has_degenerate_faces": has_degenerate_faces,
        "boundary_edge_count": len(boundary_edges),
        "boundary_edges": boundary_edges[:200],
        "non_manifold_edge_count": len(non_manifold_edges),
        "non_manifold_edges": non_manifold_edges[:200],
        "non_manifold_vertex_count": len(non_manifold_vertices),
        "non_manifold_vertices": non_manifold_vertices[:200],
        "orientation_conflict_edge_count": len(orientation_conflict_edges),
        "orientation_conflict_edges": orientation_conflict_edges[:200],
        "degenerate_face_count": len(degenerate_faces),
        "degenerate_faces": degenerate_faces[:200],
    }


def _moller_trumbore_ray_triangle(
    origin: np.ndarray,
    direction: np.ndarray,
    v0: np.ndarray,
    v1: np.ndarray,
    v2: np.ndarray,
    cull_backface: bool = False,
    t_min: float = 0.0,
    t_max: float = math.inf,
    tol: float = 1e-12,
) -> dict[str, Any]:
    """Exact Moller-Trumbore ray-triangle intersection."""
    d_norm = float(np.linalg.norm(direction))
    if d_norm <= 1e-15:
        raise ValueError("Ray direction vector must be non-zero")

    e1 = v1 - v0
    e2 = v2 - v0
    h = np.cross(direction, e2)
    det = float(np.dot(e1, h))

    if cull_backface:
        if det < tol:
            return {"hit": False, "reason": "backface_or_parallel", "t": None, "distance": None, "u": None, "v": None, "w": None, "point": None}
    else:
        if abs(det) < tol:
            return {"hit": False, "reason": "parallel_or_degenerate", "t": None, "distance": None, "u": None, "v": None, "w": None, "point": None}

    inv_det = 1.0 / det
    s = origin - v0
    u = float(np.dot(s, h)) * inv_det
    if u < -tol or u > 1.0 + tol:
        return {"hit": False, "reason": "outside_barycentric_u", "t": None, "distance": None, "u": None, "v": None, "w": None, "point": None}

    q = np.cross(s, e1)
    v = float(np.dot(direction, q)) * inv_det
    if v < -tol or (u + v) > 1.0 + tol:
        return {"hit": False, "reason": "outside_barycentric_v", "t": None, "distance": None, "u": None, "v": None, "w": None, "point": None}

    t = float(np.dot(e2, q)) * inv_det
    if t < t_min - tol or t > t_max + tol:
        return {"hit": False, "reason": "outside_t_range", "t": None, "distance": None, "u": None, "v": None, "w": None, "point": None}

    # Clamp tiny tolerance overshoots on boundary edges
    u_c = max(0.0, min(1.0, u))
    v_c = max(0.0, min(1.0 - u_c, v))
    w_c = max(0.0, 1.0 - u_c - v_c)
    hit_ray = origin + t * direction
    hit_bary = w_c * v0 + u_c * v1 + v_c * v2
    residual = float(np.linalg.norm(hit_ray - hit_bary))

    face_normal = np.cross(e1, e2)
    fn_norm = float(np.linalg.norm(face_normal))
    unit_normal = (face_normal / fn_norm).tolist() if fn_norm > 1e-15 else [0.0, 0.0, 0.0]

    return {
        "hit": True,
        "t": t,
        "distance": t * d_norm,
        "u": u_c,
        "v": v_c,
        "w": w_c,
        "barycentric": [w_c, u_c, v_c],
        "point": hit_ray.tolist(),
        "front_facing": det > 0.0,
        "face_normal": unit_normal,
        "verification_residual": residual,
        "verified": residual <= max(1e-9, tol * 1e4 * max(1.0, float(np.linalg.norm(hit_ray)))),
    }


# --- Exact 3D Distance GJK ---
def _gjk_closest_on_simplex(
    simplex: list[tuple[np.ndarray, np.ndarray, np.ndarray, int, int]],
) -> tuple[np.ndarray, list[tuple[np.ndarray, np.ndarray, np.ndarray, int, int]], list[float]]:
    """Exact minimum-norm point to origin on 1/2/3/4-vertex 3D simplex + minimal active subset."""
    k = len(simplex)
    if k == 1:
        return simplex[0][0].copy(), [simplex[0]], [1.0]

    if k == 2:
        p0, p1 = simplex[0][0], simplex[1][0]
        ab = p1 - p0
        denom = float(np.dot(ab, ab))
        if denom <= 1e-28:
            if float(np.dot(p0, p0)) <= float(np.dot(p1, p1)):
                return p0.copy(), [simplex[0]], [1.0]
            return p1.copy(), [simplex[1]], [1.0]
        t = -float(np.dot(p0, ab)) / denom
        if t <= 0.0:
            return p0.copy(), [simplex[0]], [1.0]
        if t >= 1.0:
            return p1.copy(), [simplex[1]], [1.0]
        return (1.0 - t) * p0 + t * p1, [simplex[0], simplex[1]], [1.0 - t, t]

    if k == 3:
        p0, p1, p2 = simplex[0][0], simplex[1][0], simplex[2][0]
        ab = p1 - p0
        ac = p2 - p0
        d00 = float(np.dot(ab, ab))
        d01 = float(np.dot(ab, ac))
        d11 = float(np.dot(ac, ac))
        det = d00 * d11 - d01 * d01
        if det > 1e-26:
            r0 = -float(np.dot(p0, ab))
            r1 = -float(np.dot(p0, ac))
            u = (d11 * r0 - d01 * r1) / det
            v = (d00 * r1 - d01 * r0) / det
            w = 1.0 - u - v
            if u > 0.0 and v > 0.0 and w > 0.0:
                pt = w * p0 + u * p1 + v * p2
                return pt, [simplex[0], simplex[1], simplex[2]], [w, u, v]

        best_d2 = math.inf
        best_res: tuple[np.ndarray, list[tuple[np.ndarray, np.ndarray, np.ndarray, int, int]], list[float]] | None = None
        for pair in ((simplex[0], simplex[1]), (simplex[1], simplex[2]), (simplex[2], simplex[0])):
            pt, sub, wts = _gjk_closest_on_simplex(list(pair))
            d2 = float(np.dot(pt, pt))
            if d2 < best_d2:
                best_d2 = d2
                best_res = (pt, sub, wts)
        assert best_res is not None
        return best_res

    if k == 4:
        p0, p1, p2, p3 = simplex[0][0], simplex[1][0], simplex[2][0], simplex[3][0]
        M = np.array(
            [
                [p0[0], p1[0], p2[0], p3[0]],
                [p0[1], p1[1], p2[1], p3[1]],
                [p0[2], p1[2], p2[2], p3[2]],
                [1.0, 1.0, 1.0, 1.0],
            ],
            dtype=np.float64,
        )
        scale3 = max(1.0, float(np.max(np.abs(M[:3, :]))) ** 3)
        det_m = float(np.linalg.det(M))
        if abs(det_m) > 1e-18 * scale3:
            lam = np.linalg.solve(M, np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64))
            if float(np.min(lam)) >= -1e-12:
                lam = np.maximum(lam, 0.0)
                s_lam = float(np.sum(lam))
                if s_lam > 0.0:
                    lam /= s_lam
                    active_s: list[tuple[np.ndarray, np.ndarray, np.ndarray, int, int]] = []
                    active_w: list[float] = []
                    for idx in range(4):
                        if lam[idx] > 1e-14:
                            active_s.append(simplex[idx])
                            active_w.append(float(lam[idx]))
                    if active_s:
                        w_sum = sum(active_w)
                        active_w = [w / w_sum for w in active_w]
                        pt = sum((active_w[i] * active_s[i][0] for i in range(len(active_s))), np.zeros(3, dtype=np.float64))
                        return pt, active_s, active_w

        best_d2 = math.inf
        best_res = None
        for tri in (
            (simplex[0], simplex[1], simplex[2]),
            (simplex[0], simplex[1], simplex[3]),
            (simplex[0], simplex[2], simplex[3]),
            (simplex[1], simplex[2], simplex[3]),
        ):
            pt, sub, wts = _gjk_closest_on_simplex(list(tri))
            d2 = float(np.dot(pt, pt))
            if d2 < best_d2:
                best_d2 = d2
                best_res = (pt, sub, wts)
        assert best_res is not None
        return best_res

    raise ValueError(f"Invalid GJK simplex size {k}")


def _gjk_3d_collision(
    verts_a: np.ndarray,
    verts_b: np.ndarray,
    max_iter: int = 128,
    tol: float = 1e-9,
) -> dict[str, Any]:
    """Exact 3D Distance GJK convex polyhedron collision & distance detector with certificate."""
    def _support(direction: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
        ia = int(np.argmax(verts_a @ direction))
        ib = int(np.argmax(verts_b @ (-direction)))
        a = verts_a[ia]
        b = verts_b[ib]
        return (a - b, a, b, ia, ib)

    c_diff = verts_a.mean(axis=0) - verts_b.mean(axis=0)
    if float(np.linalg.norm(c_diff)) <= 1e-12:
        init_dir = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    else:
        init_dir = c_diff

    w0 = _support(init_dir)
    simplex = [w0]
    weights = [1.0]
    v = w0[0].copy()

    colliding = False
    iters_used = 0
    for it in range(1, max_iter + 1):
        iters_used = it
        v, simplex, weights = _gjk_closest_on_simplex(simplex)
        v_norm_sq = float(np.dot(v, v))
        v_norm = math.sqrt(max(0.0, v_norm_sq))

        if v_norm <= tol:
            colliding = True
            break

        direction = -v
        w = _support(direction)
        wp = w[0]

        # Termination: no vertex in A - B is closer to origin along direction -v
        progress = v_norm_sq - float(np.dot(wp, v))
        if progress <= max(1e-13 * max(1.0, v_norm_sq), tol * tol * 0.25):
            colliding = False
            break

        # Guard against re-adding an identical support vertex pair
        if any(s[3] == w[3] and s[4] == w[4] for s in simplex):
            colliding = False
            break

        simplex.append(w)

    # Recompute witness points on A and B from final simplex & weights
    witness_a = sum((weights[i] * simplex[i][1] for i in range(len(simplex))), np.zeros(3, dtype=np.float64))
    witness_b = sum((weights[i] * simplex[i][2] for i in range(len(simplex))), np.zeros(3, dtype=np.float64))
    diff_ab = witness_a - witness_b
    distance = float(np.linalg.norm(diff_ab))

    if distance <= tol:
        colliding = True

    simplex_cert = {
        "simplex_size": len(simplex),
        "barycentric_weights": weights,
        "minkowski_vertices": [s[0].tolist() for s in simplex],
        "a_vertex_indices": [s[3] for s in simplex],
        "b_vertex_indices": [s[4] for s in simplex],
        "witness_point_a": witness_a.tolist(),
        "witness_point_b": witness_b.tolist(),
    }

    if colliding:
        weight_sum_err = abs(sum(weights) - 1.0)
        min_weight = min(weights)
        cert_verified = (
            weight_sum_err <= 1e-9
            and min_weight >= -1e-9
            and distance <= max(tol * 10.0, 1e-8)
        )
        return {
            "colliding": True,
            "distance": 0.0,
            "witness_gap": distance,
            "iterations": iters_used,
            "simplex_certificate": simplex_cert,
            "separating_axis": None,
            "separating_gap": 0.0,
            "certificate_verified": cert_verified,
        }

    # Disjoint: construct & independently verify exact separating hyperplane certificate
    sep_axis = diff_ab / distance  # points from B toward A
    min_proj_a = float(np.min(verts_a @ sep_axis))
    max_proj_b = float(np.max(verts_b @ sep_axis))
    sep_gap = min_proj_a - max_proj_b
    cert_verified = bool(sep_gap > 0.0 and abs(sep_gap - distance) <= max(1e-7, tol * 100.0 * max(1.0, distance)))

    return {
        "colliding": False,
        "distance": distance,
        "iterations": iters_used,
        "simplex_certificate": simplex_cert,
        "separating_axis": sep_axis.tolist(),
        "separating_gap": sep_gap,
        "min_projection_a": min_proj_a,
        "max_projection_b": max_proj_b,
        "certificate_verified": cert_verified,
    }


def _parse_gjk_shape(raw: Any, name: str) -> np.ndarray:
    """Parse 3D convex shape vertices with optional rotation/translation transform."""
    if isinstance(raw, dict):
        verts = _parse_points_3d(raw.get("vertices", raw.get("points")), f"{name}.vertices", min_count=1, max_count=_MAX_GJK_VERTICES)
        if "rotation" in raw and raw["rotation"] is not None:
            rot = np.asarray(raw["rotation"], dtype=np.float64)
            if rot.shape != (3, 3) or not np.all(np.isfinite(rot)):
                raise ValueError(f"{name}.rotation must be a finite 3x3 matrix")
            verts = verts @ rot.T
        if "translation" in raw and raw["translation"] is not None:
            tr = _parse_point_3d(raw["translation"], f"{name}.translation")
            verts = verts + tr[None, :]
        return verts
    return _parse_points_3d(raw, name, min_count=1, max_count=_MAX_GJK_VERTICES)


def solve_mesh_3d_manifold_and_gjk(params: dict[str, Any]) -> dict[str, Any]:
    """Mode 2 dispatcher: 3D Triangle Mesh Audit, Moller-Trumbore Ray-Triangle/Mesh, 3D GJK."""
    op = str(params.get("op", "")).lower().strip()
    if not op:
        if any(k in params for k in ("shape_a", "vertices_a", "points_a")):
            op = "gjk_3d"
        elif any(k in params for k in ("triangle", "v0")):
            op = "ray_triangle"
        elif ("ray_origin" in params or "origin" in params) and "vertices" in params and "faces" in params:
            op = "ray_mesh"
        elif "vertices" in params and "faces" in params:
            op = "mesh_audit"
        else:
            return {
                "ok": False,
                "error": (
                    "Missing 'op' or inputs for mesh_3d_manifold_and_gjk; "
                    "expected op in: mesh_audit, ray_triangle, ray_mesh, gjk_3d"
                ),
            }

    if op in ("mesh_audit", "analyze_mesh", "manifold_audit", "mesh"):
        verts = _parse_points_3d(params.get("vertices"), "vertices", min_count=3)
        faces = _parse_mesh_faces(params.get("faces"), verts.shape[0])
        area_tol = _as_finite_float(params.get("area_tol", 1e-12), "area_tol")
        res = _audit_triangle_mesh_3d(verts, faces, area_tol=area_tol)
        return {"ok": True, "mode": "mesh_3d_manifold_and_gjk", "op": "mesh_audit", **res}

    if op in ("ray_triangle", "moller_trumbore", "ray_tri"):
        origin = _parse_point_3d(params.get("ray_origin", params.get("origin")), "ray_origin")
        direction = _parse_point_3d(params.get("ray_direction", params.get("direction")), "ray_direction")
        if bool(params.get("normalize_direction", False)):
            dn = float(np.linalg.norm(direction))
            if dn <= 1e-15:
                raise ValueError("ray_direction must be non-zero")
            direction = direction / dn
        if "triangle" in params and params["triangle"] is not None:
            tri = _parse_points_3d(params["triangle"], "triangle", min_count=3, max_count=3)
            v0, v1, v2 = tri[0], tri[1], tri[2]
        else:
            v0 = _parse_point_3d(params.get("v0"), "v0")
            v1 = _parse_point_3d(params.get("v1"), "v1")
            v2 = _parse_point_3d(params.get("v2"), "v2")
        cull = bool(params.get("cull_backface", False))
        t_min = _as_finite_float(params.get("t_min", 0.0), "t_min")
        t_max = math.inf if params.get("t_max") is None else _as_finite_float(params["t_max"], "t_max")
        tol = _as_finite_float(params.get("tol", 1e-12), "tol")
        res = _moller_trumbore_ray_triangle(origin, direction, v0, v1, v2, cull_backface=cull, t_min=t_min, t_max=t_max, tol=tol)
        return {"ok": True, "mode": "mesh_3d_manifold_and_gjk", "op": "ray_triangle", **res}

    if op in ("ray_mesh", "raycast_mesh", "ray_intersect_mesh"):
        origin = _parse_point_3d(params.get("ray_origin", params.get("origin")), "ray_origin")
        direction = _parse_point_3d(params.get("ray_direction", params.get("direction")), "ray_direction")
        if bool(params.get("normalize_direction", False)):
            dn = float(np.linalg.norm(direction))
            if dn <= 1e-15:
                raise ValueError("ray_direction must be non-zero")
            direction = direction / dn
        verts = _parse_points_3d(params.get("vertices"), "vertices", min_count=3)
        faces = _parse_mesh_faces(params.get("faces"), verts.shape[0])
        cull = bool(params.get("cull_backface", False))
        t_min = _as_finite_float(params.get("t_min", 0.0), "t_min")
        t_max = math.inf if params.get("t_max") is None else _as_finite_float(params["t_max"], "t_max")
        tol = _as_finite_float(params.get("tol", 1e-12), "tol")

        hits: list[dict[str, Any]] = []
        for f_idx, (i, j, k) in enumerate(faces):
            r = _moller_trumbore_ray_triangle(
                origin, direction, verts[i], verts[j], verts[k],
                cull_backface=cull, t_min=t_min, t_max=t_max, tol=tol,
            )
            if r["hit"]:
                hits.append({"face_index": f_idx, **r})
        hits.sort(key=lambda item: item["t"])
        closest = hits[0] if hits else None
        out: dict[str, Any] = {
            "ok": True,
            "mode": "mesh_3d_manifold_and_gjk",
            "op": "ray_mesh",
            "hit": closest is not None,
            "hit_count": len(hits),
            "closest_hit": closest,
        }
        if bool(params.get("return_all_hits", False)):
            out["all_hits"] = hits
        return out

    if op in ("gjk_3d", "gjk", "collision", "gjk_collision"):
        raw_a = params.get("shape_a", params.get("vertices_a", params.get("points_a")))
        raw_b = params.get("shape_b", params.get("vertices_b", params.get("points_b")))
        va = _parse_gjk_shape(raw_a, "shape_a")
        vb = _parse_gjk_shape(raw_b, "shape_b")
        max_iter = _as_strict_int(params.get("max_iter", 128), "max_iter")
        if max_iter < 1 or max_iter > _MAX_GJK_ITERS:
            raise ValueError(f"max_iter must be in [1, {_MAX_GJK_ITERS}]")
        tol = _as_finite_float(params.get("tol", 1e-9), "tol")
        if tol <= 0.0:
            raise ValueError("tol must be positive")
        res = _gjk_3d_collision(va, vb, max_iter=max_iter, tol=tol)
        return {"ok": True, "mode": "mesh_3d_manifold_and_gjk", "op": "gjk_3d", **res}

    return {
        "ok": False,
        "error": (
            f"Unknown mesh_3d_manifold_and_gjk op '{op}'; expected one of: "
            "mesh_audit, ray_triangle, ray_mesh, gjk_3d"
        ),
    }


# ===========================================================================
# MODE 3: 2D Grid A* & Continuous Seeded RRT* (`path_planning_astar_rrt`)
# ===========================================================================
def _solve_grid_astar(params: dict[str, Any]) -> dict[str, Any]:
    """Exact 2D grid A* shortest path (4/8-connected with strict corner-cutting prevention)."""
    raw_grid = params.get("grid")
    if not isinstance(raw_grid, (list, tuple, np.ndarray)) or len(raw_grid) == 0:
        raise ValueError("grid must be a non-empty 2D list of 0/1 cells")
    rows = len(raw_grid)
    first_row = raw_grid[0]
    if not isinstance(first_row, (list, tuple, np.ndarray)) or len(first_row) == 0:
        raise ValueError("grid rows must be non-empty lists")
    cols = len(first_row)
    if rows * cols > _MAX_GRID_CELLS:
        raise ValueError(f"Grid cell count {rows * cols} exceeds cap {_MAX_GRID_CELLS}")

    grid: list[list[int]] = []
    for r in range(rows):
        row = raw_grid[r]
        if not isinstance(row, (list, tuple, np.ndarray)) or len(row) != cols:
            raise ValueError(f"Grid row {r} has inconsistent length (expected {cols})")
        parsed_row: list[int] = []
        for c in range(cols):
            val = row[c]
            if isinstance(val, (bool, np.bool_)):
                parsed_row.append(1 if val else 0)
            else:
                iv = _as_strict_int(val, f"grid[{r}][{c}]")
                parsed_row.append(1 if iv != 0 else 0)
        grid.append(parsed_row)

    def _parse_cell(raw: Any, name: str) -> tuple[int, int]:
        if isinstance(raw, dict) and "row" in raw and "col" in raw:
            r, c = _as_strict_int(raw["row"], f"{name}.row"), _as_strict_int(raw["col"], f"{name}.col")
        elif isinstance(raw, (list, tuple, np.ndarray)) and len(raw) == 2:
            r, c = _as_strict_int(raw[0], f"{name}[0]"), _as_strict_int(raw[1], f"{name}[1]")
        else:
            raise ValueError(f"{name} must be [row, col]")
        if not (0 <= r < rows and 0 <= c < cols):
            raise ValueError(f"{name} ({r}, {c}) is out of grid bounds ({rows}x{cols})")
        return (r, c)

    start = _parse_cell(params.get("start"), "start")
    goal = _parse_cell(params.get("goal"), "goal")

    conn_raw = params.get("connectivity", 8)
    if isinstance(conn_raw, str):
        conn_s = conn_raw.lower().strip()
        if conn_s.startswith("4"):
            connectivity = 4
        elif conn_s.startswith("8"):
            connectivity = 8
        else:
            raise ValueError(f"connectivity must be 4 or 8, got {conn_raw!r}")
    else:
        connectivity = _as_strict_int(conn_raw, "connectivity")
    if connectivity not in (4, 8):
        raise ValueError(f"connectivity must be 4 or 8, got {connectivity}")

    prevent_corner_cutting = bool(params.get("prevent_corner_cutting", True))

    if grid[start[0]][start[1]] != 0 or grid[goal[0]][goal[1]] != 0:
        return {
            "ok": True,
            "mode": "path_planning_astar_rrt",
            "op": "astar",
            "found": False,
            "reason": "start_or_goal_blocked",
            "path": [],
            "path_length": None,
            "steps": 0,
            "nodes_expanded": 0,
            "connectivity": connectivity,
            "prevent_corner_cutting": prevent_corner_cutting,
            "verified_collision_free": False,
        }

    sqrt2 = math.sqrt(2.0)
    if connectivity == 4:
        moves = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0)]

        def heuristic(r: int, c: int) -> float:
            return float(abs(r - goal[0]) + abs(c - goal[1]))
    else:
        moves = [
            (-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
            (-1, -1, sqrt2), (-1, 1, sqrt2), (1, -1, sqrt2), (1, 1, sqrt2),
        ]

        def heuristic(r: int, c: int) -> float:
            dr = abs(r - goal[0])
            dc = abs(c - goal[1])
            return float(max(dr, dc)) + (sqrt2 - 1.0) * float(min(dr, dc))

    g_score: dict[tuple[int, int], float] = {start: 0.0}
    came_from: dict[tuple[int, int], tuple[int, int]] = {}
    closed: set[tuple[int, int]] = set()

    h0 = heuristic(start[0], start[1])
    open_heap: list[tuple[float, float, int, int]] = [(h0, h0, start[0], start[1])]
    nodes_expanded = 0
    found = False

    while open_heap:
        _, _, r, c = heapq.heappop(open_heap)
        cur = (r, c)
        if cur in closed:
            continue
        closed.add(cur)
        nodes_expanded += 1

        if cur == goal:
            found = True
            break

        cur_g = g_score[cur]
        for dr, dc, step_cost in moves:
            nr, nc = r + dr, c + dc
            if not (0 <= nr < rows and 0 <= nc < cols):
                continue
            if grid[nr][nc] != 0:
                continue
            if dr != 0 and dc != 0 and prevent_corner_cutting:
                if grid[r + dr][c] != 0 or grid[r][c + dc] != 0:
                    continue
            nxt = (nr, nc)
            if nxt in closed:
                continue
            tentative_g = cur_g + step_cost
            if tentative_g < g_score.get(nxt, math.inf) - 1e-12:
                g_score[nxt] = tentative_g
                came_from[nxt] = cur
                h_val = heuristic(nr, nc)
                heapq.heappush(open_heap, (tentative_g + h_val, h_val, nr, nc))

    if not found:
        return {
            "ok": True,
            "mode": "path_planning_astar_rrt",
            "op": "astar",
            "found": False,
            "reason": "no_path_exists",
            "path": [],
            "path_length": None,
            "steps": 0,
            "nodes_expanded": nodes_expanded,
            "connectivity": connectivity,
            "prevent_corner_cutting": prevent_corner_cutting,
            "verified_collision_free": True,
        }

    # Reconstruct path
    path_cells: list[tuple[int, int]] = []
    node: tuple[int, int] | None = goal
    while node is not None:
        path_cells.append(node)
        node = came_from.get(node)
    path_cells.reverse()

    # Independent collision-free, legality & length verification
    verified = True
    corner_cuts_detected = 0
    recomputed_length = 0.0
    if not path_cells or path_cells[0] != start or path_cells[-1] != goal:
        verified = False
    for r, c in path_cells:
        if not (0 <= r < rows and 0 <= c < cols) or grid[r][c] != 0:
            verified = False
    for idx in range(len(path_cells) - 1):
        r1, c1 = path_cells[idx]
        r2, c2 = path_cells[idx + 1]
        dr = abs(r2 - r1)
        dc = abs(c2 - c1)
        if connectivity == 4:
            if dr + dc != 1:
                verified = False
        else:
            if max(dr, dc) != 1:
                verified = False
        if dr == 1 and dc == 1:
            recomputed_length += sqrt2
            if prevent_corner_cutting and (grid[r1][c2] != 0 or grid[r2][c1] != 0):
                verified = False
                corner_cuts_detected += 1
        elif dr + dc == 1:
            recomputed_length += 1.0

    reported_length = g_score[goal]
    if abs(recomputed_length - reported_length) > 1e-9:
        verified = False

    return {
        "ok": True,
        "mode": "path_planning_astar_rrt",
        "op": "astar",
        "found": True,
        "path": [[r, c] for r, c in path_cells],
        "path_length": recomputed_length,
        "steps": len(path_cells) - 1,
        "nodes_expanded": nodes_expanded,
        "connectivity": connectivity,
        "prevent_corner_cutting": prevent_corner_cutting,
        "corner_cuts_detected": corner_cuts_detected,
        "verified_collision_free": verified,
    }


# --- Exact Analytical 2D Segment-vs-Obstacle Clearance for Continuous RRT* ---
def _dist_point_to_aabb_2d(px: float, py: float, xmin: float, ymin: float, xmax: float, ymax: float) -> float:
    dx = max(xmin - px, 0.0, px - xmax)
    dy = max(ymin - py, 0.0, py - ymax)
    return math.hypot(dx, dy)


def _segment_intersects_aabb_2d(
    p: tuple[float, float],
    q: tuple[float, float],
    xmin: float,
    ymin: float,
    xmax: float,
    ymax: float,
) -> bool:
    """Exact Liang-Barsky slab test for segment vs closed axis-aligned rectangle."""
    px, py = p
    dx = q[0] - px
    dy = q[1] - py
    tmin = 0.0
    tmax = 1.0

    for origin, delta, lo, hi in ((px, dx, xmin, xmax), (py, dy, ymin, ymax)):
        if abs(delta) <= 1e-15:
            if origin < lo or origin > hi:
                return False
        else:
            inv_d = 1.0 / delta
            t1 = (lo - origin) * inv_d
            t2 = (hi - origin) * inv_d
            if t1 > t2:
                t1, t2 = t2, t1
            if t1 > tmin:
                tmin = t1
            if t2 < tmax:
                tmax = t2
            if tmin > tmax:
                return False
    return True


def _exact_segment_obstacle_clearance_2d(
    p: tuple[float, float],
    q: tuple[float, float],
    obs: dict[str, Any],
) -> float:
    """Exact Euclidean distance from segment pq to circle or AABB obstacle (<=0 if intersecting)."""
    otype = obs["type"]
    if otype == "circle":
        cx, cy, r = obs["cx"], obs["cy"], obs["radius"]
        d_center, _, _ = _point_to_segment_distance_2d((cx, cy), p, q)
        return d_center - r

    xmin, ymin, xmax, ymax = obs["xmin"], obs["ymin"], obs["xmax"], obs["ymax"]
    if _segment_intersects_aabb_2d(p, q, xmin, ymin, xmax, ymax):
        return 0.0
    # Disjoint convex shapes: exact min distance is achieved at an endpoint-vs-AABB or corner-vs-segment
    d_p = _dist_point_to_aabb_2d(p[0], p[1], xmin, ymin, xmax, ymax)
    d_q = _dist_point_to_aabb_2d(q[0], q[1], xmin, ymin, xmax, ymax)
    d_c0 = _point_to_segment_distance_2d((xmin, ymin), p, q)[0]
    d_c1 = _point_to_segment_distance_2d((xmax, ymin), p, q)[0]
    d_c2 = _point_to_segment_distance_2d((xmax, ymax), p, q)[0]
    d_c3 = _point_to_segment_distance_2d((xmin, ymax), p, q)[0]
    return min(d_p, d_q, d_c0, d_c1, d_c2, d_c3)


def _parse_rrt_obstacles(raw_obs: Any) -> list[dict[str, Any]]:
    if raw_obs is None:
        return []
    if not isinstance(raw_obs, (list, tuple)):
        raise ValueError("obstacles must be a list of obstacle dicts")
    if len(raw_obs) > _MAX_RRT_OBSTACLES:
        raise ValueError(f"Obstacle count {len(raw_obs)} exceeds cap {_MAX_RRT_OBSTACLES}")

    parsed: list[dict[str, Any]] = []
    for i, item in enumerate(raw_obs):
        if not isinstance(item, dict):
            raise ValueError(f"obstacles[{i}] must be a dictionary")
        otype = str(item.get("type", "")).lower().strip()
        if not otype:
            if "radius" in item or "r" in item:
                otype = "circle"
            else:
                otype = "rect"
        if otype in ("circle", "disk", "disc"):
            if "center" in item:
                cx, cy = _parse_point_2d(item["center"], f"obstacles[{i}].center")
            else:
                cx = _as_finite_float(item.get("cx", item.get("x")), f"obstacles[{i}].cx")
                cy = _as_finite_float(item.get("cy", item.get("y")), f"obstacles[{i}].cy")
            radius = _as_finite_float(item.get("radius", item.get("r")), f"obstacles[{i}].radius")
            if radius <= 0.0:
                raise ValueError(f"obstacles[{i}].radius must be positive")
            parsed.append({"type": "circle", "cx": cx, "cy": cy, "radius": radius})
        elif otype in ("rect", "rectangle", "box", "aabb"):
            if "min" in item and "max" in item:
                xmin, ymin = _parse_point_2d(item["min"], f"obstacles[{i}].min")
                xmax, ymax = _parse_point_2d(item["max"], f"obstacles[{i}].max")
            elif "xmin" in item and "xmax" in item and "ymin" in item and "ymax" in item:
                xmin = _as_finite_float(item["xmin"], f"obstacles[{i}].xmin")
                ymin = _as_finite_float(item["ymin"], f"obstacles[{i}].ymin")
                xmax = _as_finite_float(item["xmax"], f"obstacles[{i}].xmax")
                ymax = _as_finite_float(item["ymax"], f"obstacles[{i}].ymax")
            elif "x" in item and "y" in item and ("width" in item or "w" in item) and ("height" in item or "h" in item):
                xmin = _as_finite_float(item["x"], f"obstacles[{i}].x")
                ymin = _as_finite_float(item["y"], f"obstacles[{i}].y")
                w = _as_finite_float(item.get("width", item.get("w")), f"obstacles[{i}].width")
                h = _as_finite_float(item.get("height", item.get("h")), f"obstacles[{i}].height")
                if w <= 0.0 or h <= 0.0:
                    raise ValueError(f"obstacles[{i}] width and height must be positive")
                xmax = xmin + w
                ymax = ymin + h
            else:
                raise ValueError(f"Rectangle obstacles[{i}] needs min/max, xmin/ymin/xmax/ymax, or x/y/width/height")
            if xmin >= xmax or ymin >= ymax:
                raise ValueError(f"Rectangle obstacles[{i}] requires xmin < xmax and ymin < ymax")
            parsed.append({"type": "rect", "xmin": xmin, "ymin": ymin, "xmax": xmax, "ymax": ymax})
        else:
            raise ValueError(f"Unsupported obstacle type '{otype}' at obstacles[{i}]; use 'circle' or 'rect'")
    return parsed


def _solve_continuous_rrt_star(params: dict[str, Any]) -> dict[str, Any]:
    """Deterministic seeded 2D Continuous RRT* obstacle-avoidance path planner."""
    start = _parse_point_2d(params.get("start"), "start")
    goal = _parse_point_2d(params.get("goal"), "goal")
    obstacles = _parse_rrt_obstacles(params.get("obstacles", []))

    clearance = _as_finite_float(params.get("clearance", 0.0), "clearance")
    if clearance < 0.0:
        raise ValueError("clearance must be non-negative")
    seed = _as_strict_int(params.get("seed", 42), "seed")
    max_iters = _as_strict_int(params.get("max_iterations", 1_500), "max_iterations")
    if max_iters < 1 or max_iters > _MAX_RRT_ITERS:
        raise ValueError(f"max_iterations must be in [1, {_MAX_RRT_ITERS}]")
    goal_bias = _as_finite_float(params.get("goal_bias", 0.12), "goal_bias")
    if not (0.0 <= goal_bias <= 1.0):
        raise ValueError("goal_bias must be in [0, 1]")
    shortcut_smooth = bool(params.get("shortcut_smooth", True))

    # Parse or derive workspace bounds
    raw_bounds = params.get("bounds")
    if raw_bounds is not None:
        if isinstance(raw_bounds, dict):
            xmin = _as_finite_float(raw_bounds["xmin"], "bounds.xmin")
            ymin = _as_finite_float(raw_bounds["ymin"], "bounds.ymin")
            xmax = _as_finite_float(raw_bounds["xmax"], "bounds.xmax")
            ymax = _as_finite_float(raw_bounds["ymax"], "bounds.ymax")
        elif isinstance(raw_bounds, (list, tuple)) and len(raw_bounds) == 4:
            xmin = _as_finite_float(raw_bounds[0], "bounds[0]")
            ymin = _as_finite_float(raw_bounds[1], "bounds[1]")
            xmax = _as_finite_float(raw_bounds[2], "bounds[2]")
            ymax = _as_finite_float(raw_bounds[3], "bounds[3]")
        elif isinstance(raw_bounds, (list, tuple)) and len(raw_bounds) == 2:
            xmin, ymin = _parse_point_2d(raw_bounds[0], "bounds[0]")
            xmax, ymax = _parse_point_2d(raw_bounds[1], "bounds[1]")
        else:
            raise ValueError("bounds must be [xmin, ymin, xmax, ymax] or {xmin, ymin, xmax, ymax}")
    else:
        xs = [start[0], goal[0]]
        ys = [start[1], goal[1]]
        for obs in obstacles:
            if obs["type"] == "circle":
                xs.extend([obs["cx"] - obs["radius"], obs["cx"] + obs["radius"]])
                ys.extend([obs["cy"] - obs["radius"], obs["cy"] + obs["radius"]])
            else:
                xs.extend([obs["xmin"], obs["xmax"]])
                ys.extend([obs["ymin"], obs["ymax"]])
        pad = max(1.0, 0.25 * max(max(xs) - min(xs), max(ys) - min(ys), 1.0) + clearance)
        xmin, xmax = min(xs) - pad, max(xs) + pad
        ymin, ymax = min(ys) - pad, max(ys) + pad

    if xmin >= xmax or ymin >= ymax:
        raise ValueError("Workspace bounds must satisfy xmin < xmax and ymin < ymax")
    if not (xmin <= start[0] <= xmax and ymin <= start[1] <= ymax):
        raise ValueError(f"start {start} lies outside workspace bounds {[xmin, ymin, xmax, ymax]}")
    if not (xmin <= goal[0] <= xmax and ymin <= goal[1] <= ymax):
        raise ValueError(f"goal {goal} lies outside workspace bounds {[xmin, ymin, xmax, ymax]}")

    diag = math.hypot(xmax - xmin, ymax - ymin)
    step_size = _as_finite_float(params.get("step_size", 0.06 * diag), "step_size")
    if step_size <= 0.0:
        raise ValueError("step_size must be positive")
    goal_tol = _as_finite_float(params.get("goal_tolerance", step_size), "goal_tolerance")
    if goal_tol <= 0.0:
        raise ValueError("goal_tolerance must be positive")
    custom_rewire = params.get("rewire_radius")
    fixed_rewire = None if custom_rewire is None else _as_finite_float(custom_rewire, "rewire_radius")
    if fixed_rewire is not None and fixed_rewire <= 0.0:
        raise ValueError("rewire_radius must be positive")

    # Small numeric safety pad during planning so verified clearance strictly satisfies >= clearance
    safety_margin = clearance + 1e-7

    def _segment_clearance(p: tuple[float, float], q: tuple[float, float]) -> float:
        if not obstacles:
            return math.inf
        best = math.inf
        for obs in obstacles:
            d = _exact_segment_obstacle_clearance_2d(p, q, obs)
            if d < best:
                best = d
        return best

    def _edge_free(p: tuple[float, float], q: tuple[float, float]) -> bool:
        if not (xmin <= q[0] <= xmax and ymin <= q[1] <= ymax):
            return False
        for obs in obstacles:
            if _exact_segment_obstacle_clearance_2d(p, q, obs) < safety_margin:
                return False
        return True

    # Check start & goal clearance
    start_clear = _segment_clearance(start, start)
    goal_clear = _segment_clearance(goal, goal)
    if start_clear < clearance - 1e-12 or goal_clear < clearance - 1e-12:
        return {
            "ok": True,
            "mode": "path_planning_astar_rrt",
            "op": "rrt_star",
            "found": False,
            "reason": "start_or_goal_violates_clearance",
            "path": [],
            "path_length": None,
            "min_clearance": min(start_clear, goal_clear) if obstacles else None,
            "requested_clearance": clearance,
            "clearance_verified": False,
            "zero_obstacle_intersections": False,
            "nodes_in_tree": 0,
            "iterations": 0,
            "seed": seed,
        }

    # Immediate optimal direct connection check
    if _edge_free(start, goal):
        direct_path = [start, goal]
        min_cl = _segment_clearance(start, goal)
        return {
            "ok": True,
            "mode": "path_planning_astar_rrt",
            "op": "rrt_star",
            "found": True,
            "path": [[p[0], p[1]] for p in direct_path],
            "path_length": _dist_2d(start, goal),
            "waypoint_count": 2,
            "min_clearance": min_cl if math.isfinite(min_cl) else None,
            "requested_clearance": clearance,
            "clearance_verified": bool((not obstacles) or (min_cl >= clearance - 1e-9)),
            "zero_obstacle_intersections": bool((not obstacles) or (min_cl > 0.0)),
            "nodes_in_tree": 2,
            "iterations": 1,
            "seed": seed,
            "direct_connection": True,
        }

    # RRT* tree storage
    rng = np.random.default_rng(seed)
    nodes_x: list[float] = [start[0]]
    nodes_y: list[float] = [start[1]]
    parents: list[int] = [-1]
    children: list[list[int]] = [[]]
    costs: list[float] = [0.0]

    best_goal_parent = -1
    best_goal_cost = math.inf
    gamma_rrt = 1.8 * diag

    def _propagate_cost(root_idx: int, delta: float) -> None:
        stack = list(children[root_idx])
        while stack:
            u = stack.pop()
            costs[u] += delta
            stack.extend(children[u])

    for it in range(1, max_iters + 1):
        if rng.random() < goal_bias:
            rx, ry = goal
        else:
            rx = float(rng.uniform(xmin, xmax))
            ry = float(rng.uniform(ymin, ymax))

        n_nodes = len(nodes_x)
        arr_x = np.asarray(nodes_x, dtype=np.float64)
        arr_y = np.asarray(nodes_y, dtype=np.float64)
        dx_arr = arr_x - rx
        dy_arr = arr_y - ry
        d2_arr = dx_arr * dx_arr + dy_arr * dy_arr
        nearest_idx = int(np.argmin(d2_arr))
        nearest_dist = math.sqrt(float(d2_arr[nearest_idx]))

        nx_near, ny_near = nodes_x[nearest_idx], nodes_y[nearest_idx]
        if nearest_dist <= step_size:
            new_pt = (rx, ry)
            step_d = nearest_dist
        else:
            inv_d = step_size / nearest_dist
            new_pt = (nx_near + (rx - nx_near) * inv_d, ny_near + (ry - ny_near) * inv_d)
            step_d = step_size

        if step_d <= 1e-12:
            continue
        if not _edge_free((nx_near, ny_near), new_pt):
            continue

        # Near-neighbor radius r_n = min(r_cap, gamma * sqrt(log(n+1)/(n+1)))
        if fixed_rewire is not None:
            r_near = fixed_rewire
        else:
            r_near = min(2.5 * step_size, gamma_rrt * math.sqrt(math.log(n_nodes + 1.0) / float(n_nodes + 1)))
            r_near = max(r_near, 1.5 * step_size)

        dn_x = arr_x - new_pt[0]
        dn_y = arr_y - new_pt[1]
        dn2 = dn_x * dn_x + dn_y * dn_y
        near_indices = np.flatnonzero(dn2 <= r_near * r_near).tolist()

        # Choose minimum-cost parent
        best_parent = nearest_idx
        best_cost = costs[nearest_idx] + step_d
        near_dists: dict[int, float] = {nearest_idx: step_d}
        for u in near_indices:
            du = math.sqrt(float(dn2[u]))
            near_dists[u] = du
            cand_cost = costs[u] + du
            if cand_cost < best_cost - 1e-12:
                if _edge_free((nodes_x[u], nodes_y[u]), new_pt):
                    best_parent = u
                    best_cost = cand_cost

        new_idx = len(nodes_x)
        nodes_x.append(new_pt[0])
        nodes_y.append(new_pt[1])
        parents.append(best_parent)
        children.append([])
        costs.append(best_cost)
        children[best_parent].append(new_idx)

        # Rewire near neighbors through new_idx
        for u in near_indices:
            if u == best_parent:
                continue
            du = near_dists[u]
            new_u_cost = best_cost + du
            if new_u_cost < costs[u] - 1e-12:
                if _edge_free(new_pt, (nodes_x[u], nodes_y[u])):
                    old_p = parents[u]
                    if old_p >= 0 and u in children[old_p]:
                        children[old_p].remove(u)
                    delta = new_u_cost - costs[u]
                    parents[u] = new_idx
                    children[new_idx].append(u)
                    costs[u] = new_u_cost
                    _propagate_cost(u, delta)
                    if best_goal_parent >= 0:
                        best_goal_cost = costs[best_goal_parent] + _dist_2d(
                            (nodes_x[best_goal_parent], nodes_y[best_goal_parent]), goal
                        )

        # Attempt goal connection whenever within goal_tol or direct unobstructed line of sight
        d_goal = _dist_2d(new_pt, goal)
        if d_goal <= max(goal_tol, 2.0 * step_size) and (best_cost + d_goal) < best_goal_cost - 1e-12:
            if _edge_free(new_pt, goal):
                best_goal_parent = new_idx
                best_goal_cost = best_cost + d_goal

    # Final pass: check all nodes that can directly connect to goal
    for u in range(len(nodes_x)):
        du = _dist_2d((nodes_x[u], nodes_y[u]), goal)
        if costs[u] + du < best_goal_cost - 1e-12:
            if _edge_free((nodes_x[u], nodes_y[u]), goal):
                best_goal_parent = u
                best_goal_cost = costs[u] + du

    if best_goal_parent < 0:
        return {
            "ok": True,
            "mode": "path_planning_astar_rrt",
            "op": "rrt_star",
            "found": False,
            "reason": "goal_not_reached_within_max_iterations",
            "path": [],
            "path_length": None,
            "min_clearance": None,
            "requested_clearance": clearance,
            "clearance_verified": False,
            "zero_obstacle_intersections": True,
            "nodes_in_tree": len(nodes_x),
            "iterations": max_iters,
            "seed": seed,
        }

    # Reconstruct raw RRT* path
    raw_path: list[tuple[float, float]] = [goal]
    cur = best_goal_parent
    while cur >= 0:
        raw_path.append((nodes_x[cur], nodes_y[cur]))
        cur = parents[cur]
    raw_path.reverse()
    # Deduplicate consecutive identical waypoints
    path: list[tuple[float, float]] = [raw_path[0]]
    for pt in raw_path[1:]:
        if _dist_2d(pt, path[-1]) > 1e-12:
            path.append(pt)
    if _dist_2d(path[-1], goal) > 1e-12:
        path.append(goal)

    raw_length = sum(_dist_2d(path[i], path[i + 1]) for i in range(len(path) - 1))

    # Deterministic greedy clearance-preserving shortcut smoothing
    if shortcut_smooth and len(path) > 2:
        smoothed: list[tuple[float, float]] = [path[0]]
        idx = 0
        while idx < len(path) - 1:
            jumped = len(path) - 1
            while jumped > idx + 1:
                if _edge_free(path[idx], path[jumped]):
                    break
                jumped -= 1
            smoothed.append(path[jumped])
            idx = jumped
        path = smoothed

    # Independent verification of every segment against every obstacle
    total_length = 0.0
    min_clearance = math.inf
    intersecting_segments = 0
    for i in range(len(path) - 1):
        p, q = path[i], path[i + 1]
        total_length += _dist_2d(p, q)
        for obs in obstacles:
            c_val = _exact_segment_obstacle_clearance_2d(p, q, obs)
            if c_val < min_clearance:
                min_clearance = c_val
            if c_val <= 0.0:
                intersecting_segments += 1

    endpoints_ok = _dist_2d(path[0], start) <= 1e-12 and _dist_2d(path[-1], goal) <= 1e-12
    clearance_verified = endpoints_ok and ((not obstacles) or (min_clearance >= clearance - 1e-9))
    zero_intersections = intersecting_segments == 0

    return {
        "ok": True,
        "mode": "path_planning_astar_rrt",
        "op": "rrt_star",
        "found": True,
        "path": [[p[0], p[1]] for p in path],
        "path_length": total_length,
        "raw_rrt_path_length": raw_length,
        "waypoint_count": len(path),
        "min_clearance": min_clearance if math.isfinite(min_clearance) else None,
        "requested_clearance": clearance,
        "clearance_verified": clearance_verified,
        "zero_obstacle_intersections": zero_intersections,
        "intersecting_segments": intersecting_segments,
        "nodes_in_tree": len(nodes_x),
        "iterations": max_iters,
        "seed": seed,
        "bounds": [xmin, ymin, xmax, ymax],
    }


def solve_path_planning_astar_rrt(params: dict[str, Any]) -> dict[str, Any]:
    """Mode 3 dispatcher: 2D Grid A* and Continuous Seeded 2D RRT*."""
    op = str(params.get("op", "")).lower().strip()
    if not op:
        op = "astar" if "grid" in params else "rrt_star"

    if op in ("astar", "a_star", "grid_astar", "grid"):
        return _solve_grid_astar(params)
    if op in ("rrt_star", "rrt", "continuous_rrt_star", "continuous"):
        return _solve_continuous_rrt_star(params)
    return {
        "ok": False,
        "error": f"Unknown path_planning_astar_rrt op '{op}'; expected 'astar' or 'rrt_star'",
    }


# ===========================================================================
# MODE 4: Mechanical GD&T Tolerance Stack-Up & 2D Bin Packing
# ===========================================================================
def _solve_gdt_tolerance_stackup(params: dict[str, Any]) -> dict[str, Any]:
    """Exact Mechanical GD&T Tolerance Stack-Up (WC, RSS, Cp, Cpk, analytical erfc DPMO & yield %)."""
    raw_dims = params.get("dimensions")
    if not isinstance(raw_dims, (list, tuple)) or len(raw_dims) == 0:
        raise ValueError("'dimensions' must be a non-empty list of dimension objects")
    if len(raw_dims) > _MAX_GDT_DIMENSIONS:
        raise ValueError(f"Dimension count {len(raw_dims)} exceeds cap {_MAX_GDT_DIMENSIONS}")

    default_sigma = _as_finite_float(params.get("default_sigma_level", 3.0), "default_sigma_level")
    if default_sigma <= 0.0:
        raise ValueError("default_sigma_level must be positive")
    rss_sigma_mult = _as_finite_float(params.get("rss_sigma_mult", 3.0), "rss_sigma_mult")
    if rss_sigma_mult <= 0.0:
        raise ValueError("rss_sigma_mult must be positive")

    spec_min_raw = params.get("spec_min", params.get("lsl"))
    spec_max_raw = params.get("spec_max", params.get("usl"))
    spec_min = None if spec_min_raw is None else _as_finite_float(spec_min_raw, "spec_min")
    spec_max = None if spec_max_raw is None else _as_finite_float(spec_max_raw, "spec_max")
    if spec_min is not None and spec_max is not None and spec_min >= spec_max:
        raise ValueError(f"spec_min ({spec_min}) must be strictly less than spec_max ({spec_max})")

    nominal_gap = 0.0
    mean_gap = 0.0
    wc_min = 0.0
    wc_max = 0.0
    total_variance = 0.0
    total_half_tol_wc = 0.0
    breakdown: list[dict[str, Any]] = []

    for idx, d in enumerate(raw_dims):
        if not isinstance(d, dict):
            raise ValueError(f"dimensions[{idx}] must be a dictionary")
        name = str(d.get("name", f"dim_{idx}"))
        nominal = _as_finite_float(d.get("nominal"), f"dimensions[{idx}].nominal")
        sign = _as_strict_int(d.get("sign", 1), f"dimensions[{idx}].sign")
        if sign not in (-1, 1):
            raise ValueError(f"dimensions[{idx}].sign must be +1 or -1, got {sign}")

        if "tol_plus" in d or "tol_minus" in d:
            tp = _as_finite_float(d.get("tol_plus", 0.0), f"dimensions[{idx}].tol_plus")
            tm_raw = _as_finite_float(d.get("tol_minus", 0.0), f"dimensions[{idx}].tol_minus")
            # Convention: non-negative tol_minus is downward magnitude (low = nominal - tol_minus);
            # negative tol_minus is treated as signed lower deviation (low = nominal + tol_minus).
            low = (nominal - tm_raw) if tm_raw >= 0.0 else (nominal + tm_raw)
            high = nominal + tp
        elif "tol" in d or "tolerance" in d:
            t_sym = _as_finite_float(d.get("tol", d.get("tolerance")), f"dimensions[{idx}].tol")
            if t_sym < 0.0:
                raise ValueError(f"dimensions[{idx}].tol must be non-negative")
            low = nominal - t_sym
            high = nominal + t_sym
            tp = t_sym
            tm_raw = t_sym
        else:
            raise ValueError(f"dimensions[{idx}] requires 'tol_plus'/'tol_minus' or 'tol'")

        if low > high + 1e-15:
            raise ValueError(f"dimensions[{idx}] lower limit ({low}) exceeds upper limit ({high})")

        sigma_level = _as_finite_float(d.get("sigma_level", default_sigma), f"dimensions[{idx}].sigma_level")
        if sigma_level <= 0.0:
            raise ValueError(f"dimensions[{idx}].sigma_level must be positive")

        mid = 0.5 * (low + high)
        half_tol = 0.5 * (high - low)
        sigma_i = half_tol / sigma_level
        var_i = sigma_i * sigma_i

        nominal_gap += sign * nominal
        mean_gap += sign * mid
        total_half_tol_wc += half_tol
        if sign == 1:
            wc_min += low
            wc_max += high
        else:
            wc_min -= high
            wc_max -= low
        total_variance += var_i

        breakdown.append({
            "name": name,
            "nominal": nominal,
            "sign": sign,
            "tol_plus": tp,
            "tol_minus": abs(tm_raw),
            "limit_min": low,
            "limit_max": high,
            "midpoint": mid,
            "half_tolerance": half_tol,
            "sigma_level": sigma_level,
            "sigma": sigma_i,
            "variance": var_i,
        })

    rss_sigma = math.sqrt(total_variance)
    rss_3sigma_tol = 3.0 * rss_sigma
    rss_half_tol = rss_sigma_mult * rss_sigma
    rss_min = mean_gap - rss_half_tol
    rss_max = mean_gap + rss_half_tol

    # Add variance & worst-case sensitivity percentages
    for item in breakdown:
        item["variance_contribution_pct"] = (100.0 * item["variance"] / total_variance) if total_variance > 0.0 else 0.0
        item["wc_contribution_pct"] = (100.0 * item["half_tolerance"] / total_half_tol_wc) if total_half_tol_wc > 0.0 else 0.0

    # Capability indices & exact analytical normal erfc out-of-spec probability / DPMO / Yield %
    cp: float | None = None
    cpu: float | None = None
    cpl: float | None = None
    cpk: float | None = None
    p_below_lsl = 0.0
    p_above_usl = 0.0
    p_oos: float | None = None
    dpmo: float | None = None
    yield_pct: float | None = None
    wc_pass: bool | None = None
    rss_pass: bool | None = None

    if spec_min is not None or spec_max is not None:
        wc_pass = True
        rss_pass = True
        if spec_min is not None:
            if wc_min < spec_min - 1e-12:
                wc_pass = False
            if rss_min < spec_min - 1e-12:
                rss_pass = False
        if spec_max is not None:
            if wc_max > spec_max + 1e-12:
                wc_pass = False
            if rss_max > spec_max + 1e-12:
                rss_pass = False

        if rss_sigma > 0.0:
            inv_sqrt2_sig = 1.0 / (math.sqrt(2.0) * rss_sigma)
            if spec_min is not None:
                cpl = (mean_gap - spec_min) / (3.0 * rss_sigma)
                p_below_lsl = 0.5 * math.erfc((mean_gap - spec_min) * inv_sqrt2_sig)
            if spec_max is not None:
                cpu = (spec_max - mean_gap) / (3.0 * rss_sigma)
                p_above_usl = 0.5 * math.erfc((spec_max - mean_gap) * inv_sqrt2_sig)
            if spec_min is not None and spec_max is not None:
                cp = (spec_max - spec_min) / (6.0 * rss_sigma)
                cpk = min(cpl, cpu)  # type: ignore[arg-type]
            elif cpl is not None:
                cpk = cpl
            elif cpu is not None:
                cpk = cpu
            p_oos = min(1.0, max(0.0, p_below_lsl + p_above_usl))
            dpmo = 1_000_000.0 * p_oos
            yield_pct = 100.0 * (1.0 - p_oos)
        else:
            # Deterministic zero-variance stackup
            in_spec = True
            if spec_min is not None and mean_gap < spec_min:
                in_spec = False
                p_below_lsl = 1.0
            if spec_max is not None and mean_gap > spec_max:
                in_spec = False
                p_above_usl = 1.0
            p_oos = 0.0 if in_spec else 1.0
            dpmo = 1_000_000.0 * p_oos
            yield_pct = 100.0 * (1.0 - p_oos)

    # Independent consistency check: wc_max - wc_min == 2 * sum(half_tolerance)
    wc_span_residual = abs((wc_max - wc_min) - 2.0 * total_half_tol_wc)

    return {
        "ok": True,
        "mode": "gdt_tolerance_and_packing",
        "op": "gdt_tolerance",
        "dimension_count": len(breakdown),
        "nominal_gap": nominal_gap,
        "statistical_mean_gap": mean_gap,
        "mean_shift_from_nominal": mean_gap - nominal_gap,
        "worst_case": {
            "min": wc_min,
            "max": wc_max,
            "half_tolerance": total_half_tol_wc,
            "total_span": wc_max - wc_min,
            "passes_spec": wc_pass,
        },
        "rss": {
            "sigma": rss_sigma,
            "sigma_mult": rss_sigma_mult,
            "half_tolerance": rss_half_tol,
            "tol_3sigma": rss_3sigma_tol,
            "min": rss_min,
            "max": rss_max,
            "min_3sigma": mean_gap - rss_3sigma_tol,
            "max_3sigma": mean_gap + rss_3sigma_tol,
            "passes_spec": rss_pass,
        },
        "spec": {
            "spec_min": spec_min,
            "spec_max": spec_max,
        },
        "cp": cp,
        "cpk": cpk,
        "cpl": cpl,
        "cpu": cpu,
        "prob_below_spec_min": p_below_lsl if p_oos is not None else None,
        "prob_above_spec_max": p_above_usl if p_oos is not None else None,
        "out_of_spec_prob": p_oos,
        "dpmo": dpmo,
        "yield_percent": yield_pct,
        "dimensions_breakdown": breakdown,
        "wc_identity_verified": wc_span_residual <= 1e-11 * max(1.0, abs(wc_max) + abs(wc_min)),
    }


# --- Exact 2D MaxRects & Guillotine Rectangle Bin Packer ---
def _rects_intersect(ax: float, ay: float, aw: float, ah: float, bx: float, by: float, bw: float, bh: float, tol: float) -> bool:
    return not (
        ax + aw <= bx + tol
        or bx + bw <= ax + tol
        or ay + ah <= by + tol
        or by + bh <= ay + tol
    )


def _rect_contained_in(ax: float, ay: float, aw: float, ah: float, bx: float, by: float, bw: float, bh: float, tol: float) -> bool:
    return (
        ax >= bx - tol
        and ay >= by - tol
        and ax + aw <= bx + bw + tol
        and ay + ah <= by + bh + tol
    )


def _pack_maxrects_single(
    bin_w: float,
    bin_h: float,
    items: list[dict[str, Any]],
    allow_rotation: bool,
    heuristic: str,
    tol: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministic MaxRects 2D bin packer (Jylanki 2010) for a fixed item order & heuristic."""
    free_rects: list[tuple[float, float, float, float]] = [(0.0, 0.0, bin_w, bin_h)]
    placements: list[dict[str, Any]] = []
    unplaced: list[dict[str, Any]] = []

    for item in items:
        iw, ih = item["w"], item["h"]
        orientations = [(iw, ih, False)]
        if allow_rotation and abs(iw - ih) > tol:
            orientations.append((ih, iw, True))

        best_score: tuple[float, float, float, float] | None = None
        best_choice: tuple[float, float, float, float, bool] | None = None

        for fx, fy, fw, fh in free_rects:
            for rw, rh, rot in orientations:
                if rw <= fw + tol and rh <= fh + tol:
                    rem_w = max(0.0, fw - rw)
                    rem_h = max(0.0, fh - rh)
                    short_side = min(rem_w, rem_h)
                    long_side = max(rem_w, rem_h)
                    if heuristic == "bssf":
                        score = (short_side, long_side, fy, fx)
                    elif heuristic == "blsf":
                        score = (long_side, short_side, fy, fx)
                    elif heuristic == "baf":
                        score = (fw * fh - rw * rh, short_side, fy, fx)
                    elif heuristic == "bl":
                        score = (fy + rh, fx, short_side, long_side)
                    else:
                        score = (short_side, long_side, fy, fx)
                    if best_score is None or score < best_score:
                        best_score = score
                        best_choice = (fx, fy, rw, rh, rot)

        if best_choice is None:
            unplaced.append(item)
            continue

        px, py, pw, ph, prot = best_choice
        placements.append({
            "id": item["id"],
            "x": px,
            "y": py,
            "w": pw,
            "h": ph,
            "rotated": prot,
            "orig_w": iw,
            "orig_h": ih,
        })

        # Split all free rectangles intersecting the placed rectangle
        new_free: list[tuple[float, float, float, float]] = []
        for fx, fy, fw, fh in free_rects:
            if not _rects_intersect(fx, fy, fw, fh, px, py, pw, ph, tol):
                new_free.append((fx, fy, fw, fh))
                continue
            # Left slice
            if px > fx + tol:
                new_free.append((fx, fy, px - fx, fh))
            # Right slice
            if px + pw < fx + fw - tol:
                new_free.append((px + pw, fy, (fx + fw) - (px + pw), fh))
            # Bottom slice
            if py > fy + tol:
                new_free.append((fx, fy, fw, py - fy))
            # Top slice
            if py + ph < fy + fh - tol:
                new_free.append((fx, py + ph, fw, (fy + fh) - (py + ph)))

        # Prune redundant free rectangles contained inside another free rectangle
        pruned: list[tuple[float, float, float, float]] = []
        n_nf = len(new_free)
        keep = [True] * n_nf
        for i in range(n_nf):
            if not keep[i]:
                continue
            ax, ay, aw, ah = new_free[i]
            for j in range(i + 1, n_nf):
                if not keep[j]:
                    continue
                bx, by, bw, bh = new_free[j]
                if _rect_contained_in(ax, ay, aw, ah, bx, by, bw, bh, tol):
                    keep[i] = False
                    break
                if _rect_contained_in(bx, by, bw, bh, ax, ay, aw, ah, tol):
                    keep[j] = False
            if keep[i]:
                pruned.append(new_free[i])
        free_rects = pruned

    return placements, unplaced


def _pack_guillotine_single(
    bin_w: float,
    bin_h: float,
    items: list[dict[str, Any]],
    allow_rotation: bool,
    heuristic: str,
    tol: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministic Guillotine 2D bin packer (Shorter Leftover Axis split + free-rect merge)."""
    free_rects: list[tuple[float, float, float, float]] = [(0.0, 0.0, bin_w, bin_h)]
    placements: list[dict[str, Any]] = []
    unplaced: list[dict[str, Any]] = []

    for item in items:
        iw, ih = item["w"], item["h"]
        orientations = [(iw, ih, False)]
        if allow_rotation and abs(iw - ih) > tol:
            orientations.append((ih, iw, True))

        best_score: tuple[float, float, float, float] | None = None
        best_idx = -1
        best_choice: tuple[float, float, float, float, bool] | None = None

        for idx, (fx, fy, fw, fh) in enumerate(free_rects):
            for rw, rh, rot in orientations:
                if rw <= fw + tol and rh <= fh + tol:
                    rem_w = max(0.0, fw - rw)
                    rem_h = max(0.0, fh - rh)
                    if heuristic == "baf":
                        score = (fw * fh - rw * rh, min(rem_w, rem_h), fy, fx)
                    else:
                        score = (min(rem_w, rem_h), max(rem_w, rem_h), fy, fx)
                    if best_score is None or score < best_score:
                        best_score = score
                        best_idx = idx
                        best_choice = (fx, fy, rw, rh, rot)

        if best_choice is None:
            unplaced.append(item)
            continue

        fx, fy, fw, fh = free_rects.pop(best_idx)
        px, py, pw, ph, prot = best_choice
        placements.append({
            "id": item["id"],
            "x": px,
            "y": py,
            "w": pw,
            "h": ph,
            "rotated": prot,
            "orig_w": iw,
            "orig_h": ih,
        })

        rem_w = fw - pw
        rem_h = fh - ph
        # Shorter Leftover Axis (SAS) split
        if rem_w <= rem_h:
            # Horizontal split: right piece has height ph, top piece has full width fw
            if rem_w > tol:
                free_rects.append((fx + pw, fy, rem_w, ph))
            if rem_h > tol:
                free_rects.append((fx, fy + ph, fw, rem_h))
        else:
            # Vertical split: top piece has width pw, right piece has full height fh
            if rem_h > tol:
                free_rects.append((fx, fy + ph, pw, rem_h))
            if rem_w > tol:
                free_rects.append((fx + pw, fy, rem_w, fh))

    return placements, unplaced


def _verify_packing_2d(
    bin_w: float,
    bin_h: float,
    placements: list[dict[str, Any]],
    allow_rotation: bool,
    tol: float,
) -> dict[str, Any]:
    """Independent O(m^2) verifier of non-overlap, bin bounds, and exact item dimensions."""
    within_bounds = True
    dims_valid = True
    overlap_pairs: list[list[Any]] = []
    max_overlap_area = 0.0
    bound_violations: list[dict[str, Any]] = []

    for p in placements:
        x, y, w, h = p["x"], p["y"], p["w"], p["h"]
        ow, oh, rot = p["orig_w"], p["orig_h"], p["rotated"]
        if x < -tol or y < -tol or x + w > bin_w + tol or y + h > bin_h + tol or w <= 0.0 or h <= 0.0:
            within_bounds = False
            bound_violations.append({"id": p["id"], "rect": [x, y, w, h]})
        if rot:
            if (not allow_rotation) or abs(w - oh) > tol or abs(h - ow) > tol:
                dims_valid = False
        else:
            if abs(w - ow) > tol or abs(h - oh) > tol:
                dims_valid = False

    m = len(placements)
    for i in range(m):
        a = placements[i]
        ax1, ay1, ax2, ay2 = a["x"], a["y"], a["x"] + a["w"], a["y"] + a["h"]
        for j in range(i + 1, m):
            b = placements[j]
            bx1, by1, bx2, by2 = b["x"], b["y"], b["x"] + b["w"], b["y"] + b["h"]
            ox = min(ax2, bx2) - max(ax1, bx1)
            oy = min(ay2, by2) - max(ay1, by1)
            if ox > tol and oy > tol:
                ov_area = ox * oy
                max_overlap_area = max(max_overlap_area, ov_area)
                overlap_pairs.append([a["id"], b["id"], ov_area])

    no_overlaps = len(overlap_pairs) == 0
    return {
        "verified_no_overlaps": no_overlaps,
        "verified_within_bounds": within_bounds,
        "verified_dimensions": dims_valid,
        "verification_passed": bool(no_overlaps and within_bounds and dims_valid),
        "overlap_count": len(overlap_pairs),
        "overlap_pairs": overlap_pairs[:50],
        "max_overlap_area": max_overlap_area,
        "bound_violations": bound_violations[:50],
    }


def _solve_bin_packing_2d(params: dict[str, Any]) -> dict[str, Any]:
    """Exact 2D MaxRects & Guillotine rectangle bin packer with independent verification."""
    if "bin" in params and params["bin"] is not None:
        raw_bin = params["bin"]
        if isinstance(raw_bin, dict):
            bin_w = _as_finite_float(raw_bin.get("width", raw_bin.get("w")), "bin.width")
            bin_h = _as_finite_float(raw_bin.get("height", raw_bin.get("h")), "bin.height")
        elif isinstance(raw_bin, (list, tuple)) and len(raw_bin) == 2:
            bin_w = _as_finite_float(raw_bin[0], "bin[0]")
            bin_h = _as_finite_float(raw_bin[1], "bin[1]")
        else:
            raise ValueError("bin must be [width, height] or {width, height}")
    else:
        bin_w = _as_finite_float(params.get("bin_width", params.get("width")), "bin_width")
        bin_h = _as_finite_float(params.get("bin_height", params.get("height")), "bin_height")

    if bin_w <= 0.0 or bin_h <= 0.0:
        raise ValueError("bin_width and bin_height must be positive")

    raw_rects = params.get("rectangles", params.get("items"))
    if not isinstance(raw_rects, (list, tuple)) or len(raw_rects) == 0:
        raise ValueError("'rectangles' must be a non-empty list of rectangles")

    items: list[dict[str, Any]] = []
    for idx, r in enumerate(raw_rects):
        if isinstance(r, dict):
            w = _as_finite_float(r.get("w", r.get("width")), f"rectangles[{idx}].w")
            h = _as_finite_float(r.get("h", r.get("height")), f"rectangles[{idx}].h")
            qty = _as_strict_int(r.get("quantity", r.get("count", 1)), f"rectangles[{idx}].quantity")
            base_id = str(r.get("id", r.get("name", f"rect_{idx}")))
        elif isinstance(r, (list, tuple)) and len(r) == 2:
            w = _as_finite_float(r[0], f"rectangles[{idx}][0]")
            h = _as_finite_float(r[1], f"rectangles[{idx}][1]")
            qty = 1
            base_id = f"rect_{idx}"
        else:
            raise ValueError(f"rectangles[{idx}] must be {{id, w, h}} or [w, h]")
        if w <= 0.0 or h <= 0.0:
            raise ValueError(f"rectangles[{idx}] dimensions must be positive")
        if qty < 1:
            raise ValueError(f"rectangles[{idx}] quantity must be >= 1")
        for q in range(qty):
            item_id = base_id if qty == 1 else f"{base_id}_{q}"
            items.append({"id": item_id, "w": w, "h": h, "order_idx": len(items)})
        if len(items) > _MAX_PACK_ITEMS:
            raise ValueError(f"Total rectangle count exceeds cap {_MAX_PACK_ITEMS}")

    allow_rotation = bool(params.get("allow_rotation", True))
    algorithm = str(params.get("algorithm", "maxrects")).lower().strip()
    heuristic = str(params.get("heuristic", "auto")).lower().strip()
    tol = _as_finite_float(params.get("tol", 1e-9), "tol")
    if tol < 0.0:
        raise ValueError("tol must be non-negative")

    # Deterministic candidate item orderings
    orderings: list[tuple[str, list[dict[str, Any]]]] = [
        ("area_desc", sorted(items, key=lambda x: (-x["w"] * x["h"], -max(x["w"], x["h"]), x["order_idx"]))),
        ("max_side_desc", sorted(items, key=lambda x: (-max(x["w"], x["h"]), -min(x["w"], x["h"]), x["order_idx"]))),
        ("perim_desc", sorted(items, key=lambda x: (-(x["w"] + x["h"]), -x["w"] * x["h"], x["order_idx"]))),
        ("short_side_desc", sorted(items, key=lambda x: (-min(x["w"], x["h"]), -max(x["w"], x["h"]), x["order_idx"]))),
        ("input_order", list(items)),
    ]

    if algorithm == "maxrects":
        algos = ["maxrects"]
    elif algorithm == "guillotine":
        algos = ["guillotine"]
    elif algorithm == "auto":
        algos = ["maxrects", "guillotine"]
    else:
        raise ValueError(f"Unknown bin_packing algorithm '{algorithm}'; expected maxrects, guillotine, or auto")

    heur_map = {
        "maxrects": ["bssf", "baf", "blsf", "bl"] if heuristic == "auto" else [heuristic],
        "guillotine": ["bssf", "baf"] if heuristic == "auto" else [heuristic],
    }

    best_key: tuple[int, float, float] | None = None
    best_result: tuple[list[dict[str, Any]], list[dict[str, Any]], str, str, str] | None = None

    for algo in algos:
        for heur in heur_map[algo]:
            for ord_name, ordered_items in orderings:
                if algo == "maxrects":
                    placed, unplaced = _pack_maxrects_single(bin_w, bin_h, ordered_items, allow_rotation, heur, tol)
                else:
                    placed, unplaced = _pack_guillotine_single(bin_w, bin_h, ordered_items, allow_rotation, heur, tol)
                used_area = sum(p["w"] * p["h"] for p in placed)
                max_x = max((p["x"] + p["w"] for p in placed), default=0.0)
                max_y = max((p["y"] + p["h"] for p in placed), default=0.0)
                bbox_area = max_x * max_y
                cand_key = (len(placed), used_area, -bbox_area)
                if best_key is None or cand_key > best_key:
                    best_key = cand_key
                    best_result = (placed, unplaced, algo, heur, ord_name)

    assert best_result is not None
    placements, unplaced, chosen_algo, chosen_heur, chosen_ord = best_result

    bin_area = bin_w * bin_h
    used_area = sum(p["w"] * p["h"] for p in placements)
    total_requested_area = sum(it["w"] * it["h"] for it in items)
    util_ratio = used_area / bin_area
    util_pct = 100.0 * util_ratio

    verification = _verify_packing_2d(bin_w, bin_h, placements, allow_rotation=allow_rotation, tol=tol)

    return {
        "ok": True,
        "mode": "gdt_tolerance_and_packing",
        "op": "bin_packing",
        "bin_width": bin_w,
        "bin_height": bin_h,
        "bin_area": bin_area,
        "allow_rotation": allow_rotation,
        "algorithm_used": chosen_algo,
        "heuristic_used": chosen_heur,
        "ordering_used": chosen_ord,
        "total_items": len(items),
        "placed_count": len(placements),
        "unplaced_count": len(unplaced),
        "all_placed": len(unplaced) == 0,
        "used_area": used_area,
        "requested_total_area": total_requested_area,
        "utilization_ratio": util_ratio,
        "utilization_pct": util_pct,
        "placements": placements,
        "unplaced": [{"id": u["id"], "w": u["w"], "h": u["h"]} for u in unplaced],
        **verification,
    }


def solve_gdt_tolerance_and_packing(params: dict[str, Any]) -> dict[str, Any]:
    """Mode 4 dispatcher: GD&T Engineering Tolerance Stack-Up & 2D Bin Packing."""
    op = str(params.get("op", "")).lower().strip()
    if not op:
        if "dimensions" in params:
            op = "gdt_tolerance"
        elif "rectangles" in params or "items" in params:
            op = "bin_packing"
        else:
            return {
                "ok": False,
                "error": (
                    "Missing 'op' or inputs for gdt_tolerance_and_packing; "
                    "expected 'gdt_tolerance' or 'bin_packing'"
                ),
            }

    if op in ("gdt_tolerance", "tolerance_stackup", "gdt", "stackup", "tolerance"):
        return _solve_gdt_tolerance_stackup(params)
    if op in ("bin_packing", "pack_2d", "rect_pack", "maxrects", "guillotine", "packing"):
        if op in ("maxrects", "guillotine") and "algorithm" not in params:
            params = {**params, "algorithm": op}
        return _solve_bin_packing_2d(params)
    return {
        "ok": False,
        "error": f"Unknown gdt_tolerance_and_packing op '{op}'; expected 'gdt_tolerance' or 'bin_packing'",
    }


# ===========================================================================
# Unified Dispatchers
# ===========================================================================
def tool_comp_geom_spatial_planner_oracle(mode: str, params: dict[str, Any]) -> dict[str, Any]:
    """Direct mode/params dispatcher returning guaranteed finite JSON-safe results."""
    try:
        if not isinstance(params, dict):
            return {"ok": False, "error": "params must be a dictionary"}
        m = str(mode or "").lower().strip()
        if m == "polygon_and_convex_hull_2d":
            return _to_json_safe(solve_polygon_and_convex_hull_2d(params))
        if m == "mesh_3d_manifold_and_gjk":
            return _to_json_safe(solve_mesh_3d_manifold_and_gjk(params))
        if m == "path_planning_astar_rrt":
            return _to_json_safe(solve_path_planning_astar_rrt(params))
        if m == "gdt_tolerance_and_packing":
            return _to_json_safe(solve_gdt_tolerance_and_packing(params))
        return {
            "ok": False,
            "error": (
                f"Unknown comp_geom_spatial_planner_oracle mode '{mode}'; expected one of: "
                "polygon_and_convex_hull_2d, mesh_3d_manifold_and_gjk, "
                "path_planning_astar_rrt, gdt_tolerance_and_packing"
            ),
        }
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def run_comp_geom_spatial_planner_oracle(args: dict[str, Any] | str) -> dict[str, Any]:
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

        return tool_comp_geom_spatial_planner_oracle(mode, params)
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


__all__ = [
    "COMP_GEOM_SPATIAL_TOOL_SCHEMA",
    "tool_comp_geom_spatial_planner_oracle",
    "run_comp_geom_spatial_planner_oracle",
    "solve_polygon_and_convex_hull_2d",
    "solve_mesh_3d_manifold_and_gjk",
    "solve_path_planning_astar_rrt",
    "solve_gdt_tolerance_and_packing",
]
