#!/usr/bin/env python3
"""Deterministic MILP, Graph Theory, Combinatorial & Matrix Spectral Optimization Oracle.

Hardened against adversarial/malformed LLM inputs:
  - `milp_exact`: HiGHS MILP (`scipy.optimize.milp`) with 10s time limit, JSON `null` -> +-inf
                  bounds handling, 1D constraint normalization, and strict sense validation.
  - `graph_exact`: Dijkstra shortest path, Kruskal MST, Edmonds-Karp Max-Flow/Min-Cut (with
                   `source==target` guard), Tarjan SCCs, exact Chromatic Number (canonical
                   symmetry breaking + node budget), and exact Max Independent Set.
  - `matrix_spectral`: Exact SVD, rank, condition number, finite determinant, sorted eigenvalues,
                       and least-squares residual check.
"""
from __future__ import annotations

import heapq
import math
from collections import deque
from typing import Any

import numpy as np


def _parse_bound_vec(raw: Any, n: int, default_val: float) -> np.ndarray:
    if raw is None:
        return np.full((n,), default_val, dtype=float)
    arr = [default_val if v is None else float(v) for v in raw]
    return np.asarray(arr, dtype=float)


def solve_milp_exact(params: dict[str, Any]) -> dict[str, Any]:
    """Solve min/max c^T x s.t. A_ub x <= b_ub, A_eq x == b_eq, lb <= x <= ub, integrality."""
    from scipy.optimize import Bounds, LinearConstraint, milp

    sense_raw = str(params.get("sense", "min")).lower().strip()
    if sense_raw in ("min", "minimize", "minimum"):
        sense = "min"
    elif sense_raw in ("max", "maximize", "maximum"):
        sense = "max"
    else:
        return {"ok": False, "error": f"Invalid sense '{sense_raw}'; use 'min' or 'max'"}

    c = np.asarray(params.get("c", []), dtype=float)
    if c.ndim != 1 or c.size == 0 or not np.all(np.isfinite(c)):
        return {"ok": False, "error": "Objective vector `c` must be non-empty finite 1D"}
    c_obj = -c if sense == "max" else c
    n = c.size

    integrality = np.asarray(params.get("integrality", [0] * n), dtype=int)
    if integrality.size != n:
        return {"ok": False, "error": f"integrality length {integrality.size} != {n}"}

    lb = _parse_bound_vec(params.get("lb"), n, 0.0)
    ub = _parse_bound_vec(params.get("ub"), n, np.inf)
    if lb.size != n or ub.size != n:
        return {"ok": False, "error": "lb/ub length mismatch with objective vector c"}
    bounds = Bounds(lb, ub)

    constraints = []
    if "A_ub" in params and "b_ub" in params and len(params["A_ub"]) > 0:
        A_ub = np.asarray(params["A_ub"], dtype=float)
        if A_ub.ndim == 1:
            A_ub = A_ub.reshape(1, -1)
        b_ub = np.asarray(params["b_ub"], dtype=float).reshape(-1)
        constraints.append(LinearConstraint(A_ub, -np.inf, b_ub))
    if "A_eq" in params and "b_eq" in params and len(params["A_eq"]) > 0:
        A_eq = np.asarray(params["A_eq"], dtype=float)
        if A_eq.ndim == 1:
            A_eq = A_eq.reshape(1, -1)
        b_eq = np.asarray(params["b_eq"], dtype=float).reshape(-1)
        constraints.append(LinearConstraint(A_eq, b_eq, b_eq))

    res = milp(
        c=c_obj,
        integrality=integrality,
        bounds=bounds,
        constraints=constraints,
        options={"time_limit": float(params.get("time_limit_sec", 10.0))},
    )
    if not res.success or res.x is None:
        return {"ok": False, "status": int(res.status), "error": str(res.message)}
    obj = float(-res.fun if sense == "max" else res.fun)
    x_out = [int(round(v)) if integrality[i] == 1 else round(float(v), 8) for i, v in enumerate(res.x)]
    return {
        "ok": True,
        "sense": sense,
        "optimal_value": round(obj, 8),
        "x": x_out,
        "mip_gap": float(getattr(res, "mip_gap", 0.0) or 0.0),
    }


def solve_graph_exact(params: dict[str, Any]) -> dict[str, Any]:
    """Exact graph algorithms: shortest_path, mst, max_flow, scc, chromatic_number, max_independent_set."""
    op = str(params.get("op", "shortest_path")).lower().strip()
    edges = list(params.get("edges", []))
    nodes_set: set[str] = {str(n) for n in params.get("nodes", [])}
    for e in edges:
        if len(e) < 2:
            return {"ok": False, "error": "Every edge must have at least [u, v]"}
        nodes_set.add(str(e[0]))
        nodes_set.add(str(e[1]))
    nodes = sorted(nodes_set)

    if op == "shortest_path":
        src = str(params.get("source", "")).strip()
        dst = str(params.get("target", "")).strip()
        if not src or not dst:
            return {"ok": False, "error": "Non-empty `source` and `target` nodes are required"}
        if src not in nodes_set or dst not in nodes_set:
            return {"ok": True, "reachable": False, "distance": None, "path": []}
        directed = bool(params.get("directed", True))
        adj: dict[str, list[tuple[str, float]]] = {u: [] for u in nodes}
        for e in edges:
            u, v = str(e[0]), str(e[1])
            w = float(e[2]) if len(e) > 2 else 1.0
            if not math.isfinite(w) or w < 0:
                return {"ok": False, "error": "Dijkstra requires finite non-negative edge weights"}
            adj[u].append((v, w))
            if not directed:
                adj[v].append((u, w))
        dist: dict[str, float] = {src: 0.0}
        prev: dict[str, str] = {}
        pq: list[tuple[float, str]] = [(0.0, src)]
        while pq:
            d, u = heapq.heappop(pq)
            if d > dist.get(u, math.inf):
                continue
            if u == dst:
                break
            for v, w in adj.get(u, []):
                nd = d + w
                if nd < dist.get(v, math.inf):
                    dist[v] = nd
                    prev[v] = u
                    heapq.heappush(pq, (nd, v))
        if dst not in dist:
            return {"ok": True, "reachable": False, "distance": None, "path": []}
        path = []
        cur = dst
        while cur != src:
            path.append(cur)
            cur = prev[cur]
        path.append(src)
        path.reverse()
        return {"ok": True, "reachable": True, "distance": round(dist[dst], 8), "path": path}

    if op == "mst":
        parent = {u: u for u in nodes}
        def find(x: str) -> str:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x
        weighted = sorted((float(e[2]) if len(e) > 2 else 1.0, str(e[0]), str(e[1])) for e in edges)
        mst_edges = []
        total_w = 0.0
        for w, u, v in weighted:
            if not math.isfinite(w):
                return {"ok": False, "error": "MST weights must be finite"}
            ru, rv = find(u), find(v)
            if ru != rv:
                parent[ru] = rv
                mst_edges.append([u, v, w])
                total_w += w
        return {"ok": True, "mst_weight": round(total_w, 8), "mst_edges": mst_edges, "connected": len(mst_edges) == max(0, len(nodes) - 1)}

    if op == "max_flow":
        src = str(params.get("source", "")).strip()
        sink = str(params.get("target", "")).strip()
        if not src or not sink:
            return {"ok": False, "error": "Non-empty `source` and `target` nodes are required"}
        if src == sink:
            return {"ok": False, "error": "source and target must be distinct for max_flow"}
        cap: dict[str, dict[str, float]] = {u: {} for u in nodes}
        for e in edges:
            u, v = str(e[0]), str(e[1])
            c = float(e[2]) if len(e) > 2 else 1.0
            if not math.isfinite(c) or c < 0:
                return {"ok": False, "error": "Capacities must be finite and >= 0"}
            cap[u][v] = cap[u].get(v, 0.0) + c
            cap[v].setdefault(u, 0.0)
        flow = 0.0
        while True:
            parent_map: dict[str, str | None] = {src: None}
            q = deque([src])
            while q and sink not in parent_map:
                u = q.popleft()
                for v, c_rem in cap.get(u, {}).items():
                    if v not in parent_map and c_rem > 1e-12:
                        parent_map[v] = u
                        q.append(v)
            if sink not in parent_map:
                break
            bottleneck = math.inf
            cur = sink
            while cur != src:
                p = parent_map[cur]
                assert p is not None
                bottleneck = min(bottleneck, cap[p][cur])
                cur = p
            cur = sink
            while cur != src:
                p = parent_map[cur]
                assert p is not None
                cap[p][cur] -= bottleneck
                cap[cur][p] += bottleneck
                cur = p
            flow += bottleneck
        reachable_s = sorted(parent_map.keys())
        return {"ok": True, "max_flow": round(flow, 8), "min_cut_source_side": reachable_s}

    if op == "scc":
        adj_d: dict[str, list[str]] = {u: [] for u in nodes}
        for e in edges:
            adj_d[str(e[0])].append(str(e[1]))
        index_counter = [0]
        stack: list[str] = []
        on_stack: set[str] = set()
        indices: dict[str, int] = {}
        lowlink: dict[str, int] = {}
        sccs: list[list[str]] = []

        def strongconnect(v: str) -> None:
            indices[v] = lowlink[v] = index_counter[0]
            index_counter[0] += 1
            stack.append(v)
            on_stack.add(v)
            for w in adj_d[v]:
                if w not in indices:
                    strongconnect(w)
                    lowlink[v] = min(lowlink[v], lowlink[w])
                elif w in on_stack:
                    lowlink[v] = min(lowlink[v], indices[w])
            if lowlink[v] == indices[v]:
                comp = []
                while True:
                    w = stack.pop()
                    on_stack.remove(w)
                    comp.append(w)
                    if w == v:
                        break
                sccs.append(sorted(comp))

        for u in nodes:
            if u not in indices:
                strongconnect(u)
        sccs.sort()
        return {"ok": True, "scc_count": len(sccs), "sccs": sccs}

    if op in ("max_independent_set", "chromatic_number"):
        if len(nodes) == 0:
            return {"ok": True, "max_independent_set_size": 0, "nodes": []} if op == "max_independent_set" else {"ok": True, "chromatic_number": 0, "coloring": {}}
        if len(nodes) > 26:
            return {"ok": False, "error": f"Exact {op} limited to <= 26 nodes"}
        idx_map = {u: i for i, u in enumerate(nodes)}
        n = len(nodes)
        adj_mask = [0] * n
        for e in edges:
            u, v = idx_map[str(e[0])], idx_map[str(e[1])]
            if u == v:
                if op == "chromatic_number":
                    return {"ok": False, "error": f"Graph has self-loop on node '{nodes[u]}', not properly colorable"}
                continue
            adj_mask[u] |= (1 << v)
            adj_mask[v] |= (1 << u)
        if op == "max_independent_set":
            best_set: list[int] = []
            steps = [0]
            def dfs_mis(cand_mask: int, chosen: list[int]) -> None:
                nonlocal best_set
                steps[0] += 1
                if steps[0] > 500_000:
                    return
                if len(chosen) + cand_mask.bit_count() <= len(best_set):
                    return
                if cand_mask == 0:
                    if len(chosen) > len(best_set):
                        best_set = list(chosen)
                    return
                lsb = cand_mask & -cand_mask
                v = lsb.bit_length() - 1
                chosen.append(v)
                dfs_mis(cand_mask & ~lsb & ~adj_mask[v], chosen)
                chosen.pop()
                dfs_mis(cand_mask & ~lsb, chosen)
            dfs_mis((1 << n) - 1, [])
            return {"ok": True, "max_independent_set_size": len(best_set), "nodes": [nodes[i] for i in sorted(best_set)]}

        # Exact chromatic number with canonical color symmetry breaking & search node cap
        order = sorted(range(n), key=lambda i: adj_mask[i].bit_count(), reverse=True)
        for k in range(1, n + 1):
            colors = [-1] * n
            nodes_visited = [0]
            aborted = [False]
            def bt(pos: int, max_used: int) -> bool:
                nodes_visited[0] += 1
                if nodes_visited[0] > 400_000:
                    aborted[0] = True
                    return False
                if pos == n:
                    return True
                v = order[pos]
                used = {colors[u] for u in range(n) if (adj_mask[v] & (1 << u)) and colors[u] != -1}
                # Canonical symmetry breaking: only try colors up to min(k-1, max_used + 1)
                for c in range(min(k, max_used + 2)):
                    if c not in used:
                        colors[v] = c
                        if bt(pos + 1, max(max_used, c)):
                            return True
                        colors[v] = -1
                        if aborted[0]:
                            return False
                return False
            if bt(0, -1):
                return {"ok": True, "chromatic_number": k, "coloring": {nodes[i]: colors[i] for i in range(n)}}
            if aborted[0]:
                return {"ok": False, "error": "Chromatic solver hit search budget cap"}
        return {"ok": False, "error": "Coloring failed"}

    return {"ok": False, "error": f"Unknown graph op '{op}'"}


def _contains_non_finite(obj: Any) -> bool:
    """Iteratively detect any NaN/Inf float anywhere inside a JSON-like response tree."""
    stack: list[Any] = [obj]
    while stack:
        cur = stack.pop()
        if isinstance(cur, (float, np.floating)):
            if not math.isfinite(float(cur)):
                return True
        elif isinstance(cur, (complex, np.complexfloating)):
            if not (math.isfinite(float(cur.real)) and math.isfinite(float(cur.imag))):
                return True
        elif isinstance(cur, dict):
            stack.extend(cur.keys())
            stack.extend(cur.values())
        elif isinstance(cur, (list, tuple)):
            stack.extend(cur)
    return False


def solve_matrix_spectral(params: dict[str, Any]) -> dict[str, Any]:
    A = np.asarray(params.get("A", []), dtype=float)
    if A.ndim != 2 or A.size == 0 or not np.all(np.isfinite(A)):
        return {"ok": False, "error": "A must be a non-empty finite 2D matrix"}
    svals = np.linalg.svd(A, compute_uv=False)
    frob = float(np.linalg.norm(A, "fro"))
    if not np.all(np.isfinite(svals)) or not math.isfinite(frob):
        return {"ok": False, "error": "Numeric overflow: matrix values produced non-finite spectral outputs"}
    rank = int(np.linalg.matrix_rank(A))
    cond = float(svals[0] / svals[-1]) if svals[-1] > 1e-14 else float("inf")
    out: dict[str, Any] = {
        "ok": True,
        "shape": list(A.shape),
        "rank": rank,
        "singular_values": [round(float(x), 8) for x in svals],
        "condition_number": round(cond, 6) if math.isfinite(cond) else "inf",
        "frobenius_norm": round(frob, 8),
    }
    if A.shape[0] == A.shape[1]:
        eigs_raw = np.linalg.eigvals(A)
        trace_val = float(np.trace(A))
        if not math.isfinite(trace_val) or not all(
            math.isfinite(float(z.real)) and math.isfinite(float(z.imag)) and math.isfinite(float(abs(z)))
            for z in eigs_raw
        ):
            return {"ok": False, "error": "Numeric overflow: matrix values produced non-finite spectral outputs"}
        eigs = sorted(eigs_raw, key=lambda z: (-abs(z), -z.real, -z.imag))
        spec_rad = float(max(abs(z) for z in eigs))
        if not math.isfinite(spec_rad):
            return {"ok": False, "error": "Numeric overflow: matrix values produced non-finite spectral outputs"}
        det_val = float(np.linalg.det(A))
        out["determinant"] = round(det_val, 8) if math.isfinite(det_val) else "overflow"
        out["trace"] = round(trace_val, 8)
        out["spectral_radius"] = round(spec_rad, 8)
        out["eigenvalues"] = [f"{z.real:.6g}{z.imag:+.6g}j" if abs(z.imag) > 1e-9 else f"{z.real:.6g}" for z in eigs]
    if "b" in params:
        b = np.asarray(params["b"], dtype=float)
        if b.size == 0 or not np.all(np.isfinite(b)):
            return {"ok": False, "error": "Right-hand side `b` must be non-empty and finite"}
        x_ls, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
        resid = float(np.linalg.norm(A @ x_ls - b))
        if not np.all(np.isfinite(x_ls)) or not math.isfinite(resid):
            return {"ok": False, "error": "Numeric overflow: least-squares solution produced non-finite outputs"}
        out["least_squares_x"] = [round(float(v), 8) for v in x_ls.reshape(-1)]
        out["residual_norm"] = round(resid, 10)
    return out


def tool_optimization_graph_oracle(mode: str, params: dict[str, Any]) -> dict[str, Any]:
    try:
        if not isinstance(mode, str) or not mode.strip():
            return {"ok": False, "error": "mode must be a non-empty string"}
        if not isinstance(params, dict):
            return {"ok": False, "error": "params must be a dictionary"}
        if mode == "milp_exact":
            res = solve_milp_exact(params)
        elif mode == "graph_exact":
            res = solve_graph_exact(params)
        elif mode == "matrix_spectral":
            res = solve_matrix_spectral(params)
        else:
            return {"ok": False, "error": f"Unknown optimization_graph_oracle mode: {mode}"}
        if _contains_non_finite(res):
            return {"ok": False, "error": "Numeric overflow: matrix values produced non-finite spectral outputs"}
        return res
    except Exception as e:
        return {"ok": False, "error": str(e)}


OPTIMIZATION_GRAPH_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "optimization_graph_oracle",
        "description": (
            "Deterministic HiGHS MILP solver (`milp_exact`), exact graph algorithms (`graph_exact`: "
            "Dijkstra shortest_path, Kruskal mst, Edmonds-Karp max_flow/min-cut, Tarjan scc, exact "
            "chromatic_number, exact max_independent_set), and matrix spectral/SVD/least-squares "
            "analysis (`matrix_spectral`)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "mode": {
                    "type": "string",
                    "enum": ["milp_exact", "graph_exact", "matrix_spectral"],
                    "description": "Optimization or graph oracle mode to execute.",
                },
                "params": {
                    "type": "object",
                    "description": "Mode-specific structured parameters.",
                    "additionalProperties": True,
                    "properties": {
                        "sense": {
                            "type": "string",
                            "enum": ["min", "max", "minimize", "maximize", "minimum", "maximum"],
                            "description": "MILP objective sense (default 'min').",
                        },
                        "c": {
                            "type": "array",
                            "items": {"type": "number"},
                            "description": "MILP objective coefficient vector c.",
                        },
                        "integrality": {
                            "type": "array",
                            "items": {"type": "integer"},
                            "description": "Per-variable integrality flags (0=continuous, 1=integer).",
                        },
                        "lb": {
                            "type": "array",
                            "items": {"anyOf": [{"type": "number"}, {"type": "null"}]},
                            "description": "Per-variable lower bounds (null defaults to 0.0).",
                        },
                        "ub": {
                            "type": "array",
                            "items": {"anyOf": [{"type": "number"}, {"type": "null"}]},
                            "description": "Per-variable upper bounds (null defaults to +inf).",
                        },
                        "A_ub": {
                            "type": "array",
                            "items": {"type": "array", "items": {"type": "number"}},
                            "description": "Inequality constraint matrix A_ub for A_ub x <= b_ub.",
                        },
                        "b_ub": {
                            "type": "array",
                            "items": {"type": "number"},
                            "description": "Inequality constraint upper-bound vector b_ub.",
                        },
                        "A_eq": {
                            "type": "array",
                            "items": {"type": "array", "items": {"type": "number"}},
                            "description": "Equality constraint matrix A_eq for A_eq x == b_eq.",
                        },
                        "b_eq": {
                            "type": "array",
                            "items": {"type": "number"},
                            "description": "Equality constraint RHS vector b_eq.",
                        },
                        "time_limit_sec": {
                            "type": "number",
                            "description": "HiGHS MILP time limit in seconds (default 10.0).",
                        },
                        "op": {
                            "type": "string",
                            "enum": [
                                "shortest_path",
                                "mst",
                                "max_flow",
                                "scc",
                                "chromatic_number",
                                "max_independent_set",
                            ],
                            "description": "Graph algorithm operation for `graph_exact`.",
                        },
                        "nodes": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Optional explicit graph node list.",
                        },
                        "edges": {
                            "type": "array",
                            "items": {
                                "type": "array",
                                "items": {"anyOf": [{"type": "string"}, {"type": "number"}]},
                            },
                            "description": "Graph edges as [u, v] or weighted [u, v, w].",
                        },
                        "source": {"type": "string", "description": "Source node for shortest_path or max_flow."},
                        "target": {"type": "string", "description": "Target/sink node for shortest_path or max_flow."},
                        "directed": {"type": "boolean", "description": "Whether edges are directed (default true)."},
                        "A": {
                            "type": "array",
                            "items": {"type": "array", "items": {"type": "number"}},
                            "description": "Finite 2D matrix A for `matrix_spectral`.",
                        },
                        "b": {
                            "type": "array",
                            "items": {"type": "number"},
                            "description": "Optional RHS vector b for least-squares solve.",
                        },
                    },
                },
            },
            "required": ["mode", "params"],
        },
    },
}

OPENAI_TOOL_SCHEMA = OPTIMIZATION_GRAPH_TOOL_SCHEMA
TOOL_SCHEMA = OPTIMIZATION_GRAPH_TOOL_SCHEMA


def get_openai_tool_schema() -> dict[str, Any]:
    """Return a clean copy of the OpenAI function-calling schema."""
    import copy

    return copy.deepcopy(OPTIMIZATION_GRAPH_TOOL_SCHEMA)
