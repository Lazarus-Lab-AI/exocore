#!/usr/bin/env python3
"""ExoCore Riemannian Action-JEPA, DISCOVER TPR Dissector & Shallow KAN Exact
Reconstruction Engine.

Copyright (c) 2026 Lazarus Lab AI. MIT License.

100% clean-room original code, pure Python 3.13+ stdlib + NumPy ONLY
(`requires_scipy=False`), zero external network I/O, zero base-weight mutation
(`base_weight_mutation == 0.0`), `owner_sovereign == True`, and strict finite
RFC-8259 JSON (`allow_nan=False`) with fail-closed input validation.

Actions:
  1. `plan_riemannian_action_jepa`: Curved-manifold Action-JEPA planner fixing
     three flat-Euclidean world-model failure modes:
       (a) Curved Riemannian Geodesic Planner under spatially varying SPD
           metric tensor `g(z) = (1 + sum_j alpha_j exp(-||z-c_j||^2 / (2 sigma_j^2))) I`,
           using discrete Dijkstra initialization + Gauss-Legendre geodesic
           energy relaxation to prove curved geodesics cleanly avoid curvature
           obstacles that straight-line Euclidean paths penetrate.
       (b) Anti-Flicker Invariance Filter combining coordinate-wise median
           pre-filtering and Huber IRLS second-difference smoothing to reject
           impulsive high-frequency background flicker spikes without
           distorting smooth action-induced latent motion.
       (c) Blackout / Occlusion Belief Continuity via exact Joseph-form
           Kalman latent filtering that propagates `(z_hat, P)` purely through
           action dynamics `(A, B, Q)` during blackout frames (`m_t = 0`) and
           cleanly re-locks on sensor recovery (`m_t = 1`).
  2. `dissect_discover_tpr_circuits`: DISCOVER Tensor Product Representation
     (TPR) dissector fitting explicit factorized bilinear role-filler bindings
     `h(s) = b + sum_r W vec(u_{f(r)} (x) v_r)` via ridge regression + HOSVD +
     alternating least squares, computing exact `R^2`, mean cosine similarity,
     max reconstruction error, and dual-vector unbinding recovery accuracy.
  3. `reconstruct_shallow_kan_exact`: Shallow Kolmogorov-Arnold Network (KAN)
     identifiability & exact closed-form reconstruction checking the sharp
     `n >= 2m` bound and cross-block off-diagonal Hessian rank condition, then
     recovering inner directions & outer linear weights via generalized
     eigendecomposition to `< 1e-8` error.
  4. `self_cert`: End-to-end non-vacuous deterministic self-certification with
     adversarial fail-closed checks and SHA-256 receipt.
"""
from __future__ import annotations

import hashlib
import heapq
import json
import math
import re
from typing import Any

import numpy as np

ENGINE_ID = "riemannian_jepa_discover_tpr_kan"
REQUIRES_SCIPY = False

_ACTIONS: tuple[str, ...] = (
    "plan_riemannian_action_jepa",
    "dissect_discover_tpr_circuits",
    "reconstruct_shallow_kan_exact",
    "self_cert",
)

# Hard fail-closed DoS bounds (ensuring every call stays well below 0.5 s)
_MAX_LATENT_DIM = 8
_MAX_OBSTACLES = 16
_MAX_WAYPOINTS = 80
_MAX_GRID_RES = 31
_MAX_RELAX_ITERS = 250
_MAX_SEQ_LEN = 256
_MAX_TPR_ITEMS = 512
_MAX_TPR_DIM = 64
_MAX_TPR_ROLES = 12
_MAX_TPR_FILLERS = 32
_MAX_TPR_ALS_ITERS = 30
_MAX_KAN_INPUTS = 32
_MAX_KAN_HIDDEN = 12
_MAX_KAN_PROBES = 128
_MAX_STRING_LEN = 4096

_TRAVERSAL_RE = re.compile(
    r"(?:\x00|(?:^|[/\\])\.\.(?:[/\\]|$)|^~/|(?:/|^)(?:etc/passwd|etc/shadow|proc/self)|^[A-Za-z]:\\)"
)
_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_.:-]{1,128}$")

# 3-point Gauss-Legendre quadrature on [0, 1]
_GL3_NODES = np.array(
    [0.5 - math.sqrt(15.0) / 10.0, 0.5, 0.5 + math.sqrt(15.0) / 10.0],
    dtype=np.float64,
)
_GL3_WEIGHTS = np.array([5.0 / 18.0, 8.0 / 18.0, 5.0 / 18.0], dtype=np.float64)


# ---------------------------------------------------------------------------
# Strict Finite RFC-8259 JSON & Fail-Closed Validation Helpers
# ---------------------------------------------------------------------------


def _canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
        ensure_ascii=False,
    )


def _sha256(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _check_no_traversal(text: str, name: str) -> None:
    if "\x00" in text or _TRAVERSAL_RE.search(text):
        raise ValueError(f"'{name}' rejected: path traversal or control payload detected")


def _validate_finite_json(value: Any, *, max_depth: int = 20, max_nodes: int = 80_000) -> None:
    """Iteratively validate JSON types, finiteness, bounded size/depth, and traversal hygiene."""
    stack: list[tuple[Any, int]] = [(value, 0)]
    remaining = max_nodes
    while stack:
        item, depth = stack.pop()
        remaining -= 1
        if remaining < 0 or depth > max_depth:
            raise ValueError("Input exceeds safe JSON size or nesting depth limit")
        kind = type(item)
        if kind is float:
            if not math.isfinite(item):
                raise ValueError("Non-finite float (NaN/Inf) rejected fail-closed")
        elif kind is int:
            if abs(item) > (1 << 100):
                raise ValueError("Integer magnitude exceeds safe JSON limit")
        elif kind is bool or kind is type(None):
            continue
        elif kind is str:
            if len(item) > _MAX_STRING_LEN:
                raise ValueError("String exceeds maximum allowed length")
            _check_no_traversal(item, "string_input")
        elif kind is list:
            if len(item) > remaining:
                raise ValueError("List length exceeds safe JSON limit")
            for child in item:
                stack.append((child, depth + 1))
        elif kind is dict:
            if len(item) > remaining:
                raise ValueError("Object size exceeds safe JSON limit")
            for key, child in item.items():
                if type(key) is not str:
                    raise ValueError("Object keys must be strings")
                _check_no_traversal(key, "object_key")
                stack.append((child, depth + 1))
        else:
            raise ValueError(f"Unsupported non-JSON type: {kind.__name__}")


def _round_finite(val: float, ndigits: int = 6) -> float:
    fval = float(val)
    if not math.isfinite(fval):
        raise ValueError("Computed non-finite float value")
    out = round(fval, ndigits)
    return 0.0 if out == 0.0 else out


def _round_vec(arr: np.ndarray, ndigits: int = 6) -> list[float]:
    return [_round_finite(float(x), ndigits) for x in arr.tolist()]


def _round_mat(arr: np.ndarray, ndigits: int = 6) -> list[list[float]]:
    return [[_round_finite(float(x), ndigits) for x in row] for row in arr.tolist()]


def _reject_unknown_keys(obj: dict[str, Any], allowed: frozenset[str], ctx: str) -> None:
    unknown = sorted(set(obj.keys()) - allowed)
    if unknown:
        raise ValueError(f"Unexpected key(s) in {ctx}: {unknown}")


def _require_int(
    val: Any,
    name: str,
    *,
    min_val: int | None = None,
    max_val: int | None = None,
) -> int:
    if isinstance(val, bool) or type(val) is not int:
        raise ValueError(f"'{name}' must be an integer (booleans rejected)")
    if min_val is not None and val < min_val:
        raise ValueError(f"'{name}' must be >= {min_val}")
    if max_val is not None and val > max_val:
        raise ValueError(f"'{name}' must be <= {max_val}")
    return val


def _require_float(
    val: Any,
    name: str,
    *,
    min_val: float | None = None,
    max_val: float | None = None,
) -> float:
    if isinstance(val, bool) or type(val) not in (int, float):
        raise ValueError(f"'{name}' must be a finite number (booleans rejected)")
    fval = float(val)
    if not math.isfinite(fval):
        raise ValueError(f"'{name}' must be finite")
    if min_val is not None and fval < min_val:
        raise ValueError(f"'{name}' must be >= {min_val}")
    if max_val is not None and fval > max_val:
        raise ValueError(f"'{name}' must be <= {max_val}")
    return fval


def _require_bool(val: Any, name: str) -> bool:
    if type(val) is not bool:
        raise ValueError(f"'{name}' must be a boolean")
    return val


def _require_str(
    val: Any,
    name: str,
    *,
    allow_empty: bool = False,
    safe_id: bool = False,
) -> str:
    if type(val) is not str:
        raise ValueError(f"'{name}' must be a string")
    _check_no_traversal(val, name)
    if not allow_empty and not val.strip():
        raise ValueError(f"'{name}' must be a non-empty string")
    if safe_id:
        if ".." in val or not _SAFE_ID_RE.match(val):
            raise ValueError(f"'{name}' contains invalid identifier characters")
    return val


def _require_float_vector(
    val: Any,
    name: str,
    *,
    min_len: int = 1,
    max_len: int = _MAX_LATENT_DIM,
    exact_len: int | None = None,
) -> np.ndarray:
    if type(val) is not list:
        raise ValueError(f"'{name}' must be a list of numbers")
    if exact_len is not None:
        if len(val) != exact_len:
            raise ValueError(f"'{name}' must have exact length {exact_len}")
    elif not (min_len <= len(val) <= max_len):
        raise ValueError(f"'{name}' length must be between {min_len} and {max_len}")
    return np.array([_require_float(v, f"{name}[{i}]") for i, v in enumerate(val)], dtype=np.float64)


def _require_float_matrix(
    val: Any,
    name: str,
    *,
    min_rows: int = 1,
    max_rows: int = _MAX_SEQ_LEN,
    min_cols: int = 1,
    max_cols: int = _MAX_TPR_DIM,
    exact_rows: int | None = None,
    exact_cols: int | None = None,
) -> np.ndarray:
    if type(val) is not list or not val:
        raise ValueError(f"'{name}' must be a non-empty 2D list of numbers")
    nrows = len(val)
    if exact_rows is not None:
        if nrows != exact_rows:
            raise ValueError(f"'{name}' must have exactly {exact_rows} rows")
    elif not (min_rows <= nrows <= max_rows):
        raise ValueError(f"'{name}' row count must be between {min_rows} and {max_rows}")
    if type(val[0]) is not list:
        raise ValueError(f"'{name}[0]' must be a list of numbers")
    ncols = len(val[0])
    if exact_cols is not None:
        if ncols != exact_cols:
            raise ValueError(f"'{name}' must have exactly {exact_cols} columns")
    elif not (min_cols <= ncols <= max_cols):
        raise ValueError(f"'{name}' column count must be between {min_cols} and {max_cols}")
    rows: list[list[float]] = []
    for r, row in enumerate(val):
        if type(row) is not list or len(row) != ncols:
            raise ValueError(f"'{name}[{r}]' must be a list of length {ncols}")
        rows.append([_require_float(v, f"{name}[{r}][{c}]") for c, v in enumerate(row)])
    return np.array(rows, dtype=np.float64)


# ---------------------------------------------------------------------------
# Action 1: Curved-Manifold Riemannian Action-JEPA Planner
# ---------------------------------------------------------------------------


def _metric_conformal_and_grad(
    points: np.ndarray,
    centers: np.ndarray,
    alphas: np.ndarray,
    sigmas: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate conformal SPD metric factor phi(z) and grad_z phi(z).

    Metric tensor: g(z) = phi(z) * I_d, where
    phi(z) = 1 + sum_j alpha_j * exp(-||z - c_j||^2 / (2 * sigma_j^2)).
    Since alpha_j >= 0, phi(z) >= 1.0 > 0 everywhere, certifying g(z) is SPD.
    """
    n_pts, dim = points.shape
    if centers.shape[0] == 0:
        return np.ones(n_pts, dtype=np.float64), np.zeros((n_pts, dim), dtype=np.float64)
    # diff: (n_pts, n_obs, dim)
    diff = points[:, None, :] - centers[None, :, :]
    inv_var = 1.0 / (sigmas[None, :] ** 2)  # (1, n_obs)
    sq_dist = np.sum(diff * diff, axis=2)  # (n_pts, n_obs)
    bumps = alphas[None, :] * np.exp(-0.5 * sq_dist * inv_var)  # (n_pts, n_obs)
    phi = 1.0 + np.sum(bumps, axis=1)  # (n_pts,)
    grad = -np.sum((bumps * inv_var)[:, :, None] * diff, axis=1)  # (n_pts, dim)
    return phi, grad


def _path_riemannian_metrics(
    path: np.ndarray,
    centers: np.ndarray,
    alphas: np.ndarray,
    sigmas: np.ndarray,
) -> tuple[float, float, float, float]:
    """Compute Riemannian arc length, geodesic energy, Euclidean length, and max phi."""
    diffs = path[1:] - path[:-1]  # (K, d)
    seg_sq = np.sum(diffs * diffs, axis=1)  # (K,)
    seg_len = np.sqrt(seg_sq)
    euc_length = float(np.sum(seg_len))
    n_seg = diffs.shape[0]

    # 3-point Gauss-Legendre integration on every segment
    riem_length = 0.0
    riem_energy = 0.0
    max_phi = 1.0
    for node, weight in zip(_GL3_NODES, _GL3_WEIGHTS):
        q_pts = path[:-1] + float(node) * diffs
        phi_q, _ = _metric_conformal_and_grad(q_pts, centers, alphas, sigmas)
        max_phi = max(max_phi, float(np.max(phi_q)))
        riem_length += float(weight) * float(np.sum(np.sqrt(phi_q) * seg_len))
        riem_energy += float(weight) * float(np.sum(phi_q * seg_sq))
    riem_energy *= 0.5 * float(n_seg)
    return riem_length, riem_energy, euc_length, max_phi


def _path_energy_and_grad(
    path: np.ndarray,
    centers: np.ndarray,
    alphas: np.ndarray,
    sigmas: np.ndarray,
) -> tuple[float, np.ndarray]:
    """Exact Gauss-Legendre discrete Riemannian kinetic energy and gradient wrt interior points."""
    diffs = path[1:] - path[:-1]  # (K, d)
    seg_sq = np.sum(diffs * diffs, axis=1)  # (K,)
    n_seg = diffs.shape[0]
    scale = 0.5 * float(n_seg)

    energy = 0.0
    grad = np.zeros_like(path)
    for node, weight in zip(_GL3_NODES, _GL3_WEIGHTS):
        s = float(node)
        w = float(weight) * scale
        q_pts = path[:-1] + s * diffs
        phi_q, gphi_q = _metric_conformal_and_grad(q_pts, centers, alphas, sigmas)
        energy += w * float(np.sum(phi_q * seg_sq))
        term_phi_grad = seg_sq[:, None] * gphi_q
        term_diff = 2.0 * phi_q[:, None] * diffs
        grad[:-1] += w * ((1.0 - s) * term_phi_grad - term_diff)
        grad[1:] += w * (s * term_phi_grad + term_diff)

    grad[0] = 0.0
    grad[-1] = 0.0
    return energy, grad


def _resample_polyline(poly: np.ndarray, n_waypoints: int) -> np.ndarray:
    """Resample a polyline to exactly `n_waypoints` evenly spaced by Euclidean arc length."""
    if poly.shape[0] == 1:
        return np.repeat(poly, n_waypoints, axis=0)
    seg_lens = np.linalg.norm(poly[1:] - poly[:-1], axis=1)
    cum = np.concatenate(([0.0], np.cumsum(seg_lens)))
    total = float(cum[-1])
    if total <= 1e-12:
        return np.linspace(poly[0], poly[-1], n_waypoints)
    targets = np.linspace(0.0, total, n_waypoints)
    out = np.zeros((n_waypoints, poly.shape[1]), dtype=np.float64)
    out[0] = poly[0]
    out[-1] = poly[-1]
    idx = 0
    for i in range(1, n_waypoints - 1):
        t = float(targets[i])
        while idx < len(cum) - 2 and cum[idx + 1] < t:
            idx += 1
        span = float(cum[idx + 1] - cum[idx])
        frac = 0.0 if span <= 1e-15 else (t - float(cum[idx])) / span
        out[i] = (1.0 - frac) * poly[idx] + frac * poly[idx + 1]
    return out


def _dijkstra_geodesic_init(
    start: np.ndarray,
    goal: np.ndarray,
    centers: np.ndarray,
    alphas: np.ndarray,
    sigmas: np.ndarray,
    grid_res: int,
    n_waypoints: int,
) -> np.ndarray:
    """Global topological detour initialization using exact Dijkstra over a 2D manifold slice.

    In dimension d == 2, runs Dijkstra on a 2D 8-connected lattice spanning start, goal, and
    obstacles. In dimension d > 2, embeds an orthonormal 2D plane spanned by (goal - start)
    and the highest-curvature orthogonal direction, runs Dijkstra on that slice (plus alternate
    orthogonal directions), and picks the lowest Riemannian-length homotopy class.
    """
    dim = start.shape[0]
    direction = goal - start
    dist_sg = float(np.linalg.norm(direction))
    if dist_sg <= 1e-12:
        return np.linspace(start, goal, n_waypoints)
    e1 = direction / dist_sg
    mid_sg = 0.5 * (start + goal)

    # Candidate orthogonal unit vectors spanning planes around the start-goal axis
    ortho_candidates: list[np.ndarray] = []
    if dim == 2:
        ortho_candidates.append(np.array([-e1[1], e1[0]], dtype=np.float64))
    else:
        for axis in range(dim):
            basis = np.zeros(dim, dtype=np.float64)
            basis[axis] = 1.0
            proj = basis - float(np.dot(basis, e1)) * e1
            norm_p = float(np.linalg.norm(proj))
            if norm_p > 1e-6:
                vec = proj / norm_p
                # Avoid near-duplicate directions
                if all(abs(float(np.dot(vec, prev))) < 0.95 for prev in ortho_candidates):
                    ortho_candidates.append(vec)
            if len(ortho_candidates) >= 3:
                break

    max_sigma = float(np.max(sigmas)) if sigmas.size > 0 else 0.5
    pad = max(1.5, 2.5 * max_sigma, 0.45 * dist_sg)

    best_poly: np.ndarray | None = None
    best_len = float("inf")

    for e2 in ortho_candidates:
        # Project obstacles into (u, v) plane coordinates centered at mid_sg
        u_vals = [-0.5 * dist_sg, 0.5 * dist_sg]
        v_vals = [0.0]
        if centers.shape[0] > 0:
            rel_c = centers - mid_sg[None, :]
            u_obs = rel_c @ e1
            v_obs = rel_c @ e2
            u_vals.extend((u_obs - 2.0 * sigmas).tolist())
            u_vals.extend((u_obs + 2.0 * sigmas).tolist())
            v_vals.extend((v_obs - 2.2 * sigmas).tolist())
            v_vals.extend((v_obs + 2.2 * sigmas).tolist())

        u_min, u_max = min(u_vals) - pad * 0.5, max(u_vals) + pad * 0.5
        v_min, v_max = min(v_vals) - pad, max(v_vals) + pad
        us = np.linspace(u_min, u_max, grid_res)
        vs = np.linspace(v_min, v_max, grid_res)

        uu, vv = np.meshgrid(us, vs, indexing="ij")
        grid_pts = mid_sg[None, :] + uu.ravel()[:, None] * e1[None, :] + vv.ravel()[:, None] * e2[None, :]
        phi_grid, _ = _metric_conformal_and_grad(grid_pts, centers, alphas, sigmas)
        sqrt_phi = np.sqrt(phi_grid).reshape(grid_res, grid_res)

        # Locate closest grid cells to start and goal
        s_i = int(np.argmin(np.abs(us - (-0.5 * dist_sg))))
        s_j = int(np.argmin(np.abs(vs - 0.0)))
        g_i = int(np.argmin(np.abs(us - (0.5 * dist_sg))))
        g_j = int(np.argmin(np.abs(vs - 0.0)))

        du = float(us[1] - us[0]) if grid_res > 1 else 1.0
        dv = float(vs[1] - vs[0]) if grid_res > 1 else 1.0
        ddiag = math.hypot(du, dv)

        n_nodes = grid_res * grid_res
        src = s_i * grid_res + s_j
        dst = g_i * grid_res + g_j
        dist_arr = [float("inf")] * n_nodes
        parent = [-1] * n_nodes
        dist_arr[src] = 0.0
        pq: list[tuple[float, int]] = [(0.0, src)]

        neighbors = (
            (-1, 0, du), (1, 0, du), (0, -1, dv), (0, 1, dv),
            (-1, -1, ddiag), (-1, 1, ddiag), (1, -1, ddiag), (1, 1, ddiag),
        )
        while pq:
            d_cur, node = heapq.heappop(pq)
            if d_cur > dist_arr[node]:
                continue
            if node == dst:
                break
            ci, cj = divmod(node, grid_res)
            sp_cur = float(sqrt_phi[ci, cj])
            for di, dj, step_len in neighbors:
                ni, nj = ci + di, cj + dj
                if 0 <= ni < grid_res and 0 <= nj < grid_res:
                    nxt = ni * grid_res + nj
                    # Trapezoidal Riemannian arc-length weight with midpoint obstacle sample
                    mid_pt = 0.5 * (grid_pts[node] + grid_pts[nxt])
                    sp_mid = math.sqrt(
                        float(_metric_conformal_and_grad(mid_pt[None, :], centers, alphas, sigmas)[0][0])
                    )
                    w_edge = (sp_cur + 4.0 * sp_mid + float(sqrt_phi[ni, nj])) / 6.0 * step_len
                    nd = d_cur + w_edge
                    if nd < dist_arr[nxt]:
                        dist_arr[nxt] = nd
                        parent[nxt] = node
                        heapq.heappush(pq, (nd, nxt))

        if parent[dst] != -1 or src == dst:
            chain: list[np.ndarray] = [goal]
            cur = dst
            while cur != -1 and cur != src:
                chain.append(grid_pts[cur])
                cur = parent[cur]
            chain.append(start)
            chain.reverse()
            raw_poly = np.array(chain, dtype=np.float64)
            cand_poly = _resample_polyline(raw_poly, n_waypoints)
            cand_poly[0] = start
            cand_poly[-1] = goal
            r_len, _, _, _ = _path_riemannian_metrics(cand_poly, centers, alphas, sigmas)
            if r_len < best_len:
                best_len = r_len
                best_poly = cand_poly

    if best_poly is None:
        return np.linspace(start, goal, n_waypoints)
    return best_poly


def _relax_geodesic(
    init_path: np.ndarray,
    centers: np.ndarray,
    alphas: np.ndarray,
    sigmas: np.ndarray,
    max_iters: int,
) -> tuple[np.ndarray, float, int]:
    """Minimize discrete Riemannian geodesic energy with Armijo backtracking gradient descent."""
    path = init_path.copy()
    energy, grad = _path_energy_and_grad(path, centers, alphas, sigmas)
    step_size = 0.25 / max(1.0, float(path.shape[0]))
    iters_done = 0

    for it in range(max_iters):
        iters_done = it + 1
        grad_norm_sq = float(np.sum(grad * grad))
        if math.sqrt(grad_norm_sq) < 1e-6:
            break
        # Backtracking line search ensuring strict monotone decrease in Riemannian energy
        cur_step = step_size
        accepted = False
        for _ in range(18):
            cand = path - cur_step * grad
            cand_energy, cand_grad = _path_energy_and_grad(cand, centers, alphas, sigmas)
            if cand_energy <= energy - 1e-4 * cur_step * grad_norm_sq:
                path = cand
                energy = cand_energy
                grad = cand_grad
                step_size = min(cur_step * 1.25, 0.5)
                accepted = True
                break
            cur_step *= 0.5
        if not accepted:
            break

    grad_inf = float(np.max(np.abs(grad)))
    return path, grad_inf, iters_done


def _min_obstacle_clearance(
    path: np.ndarray,
    centers: np.ndarray,
    radii: np.ndarray,
) -> tuple[float, bool]:
    """Check dense sub-segment clearance against obstacle core radii."""
    if centers.shape[0] == 0:
        return float("inf"), False
    # Sample 5 points per segment to ensure no tunneling through obstacles
    ts = np.linspace(0.0, 1.0, 5)
    diffs = path[1:] - path[:-1]
    samples = np.concatenate([path[:-1] + float(t) * diffs for t in ts], axis=0)
    dists = np.linalg.norm(samples[:, None, :] - centers[None, :, :], axis=2)  # (N_s, M)
    clearances = dists - radii[None, :]
    min_clear = float(np.min(clearances))
    return min_clear, (min_clear < 0.0)


def _run_anti_flicker_filter(
    observed: np.ndarray,
    ground_truth: np.ndarray | None,
    huber_delta: float,
    smooth_lambda: float,
    window: int,
) -> dict[str, Any]:
    """Coordinate-wise rolling median pre-filter + Huber IRLS second-difference smoother."""
    t_len, dim = observed.shape
    half = window // 2
    med = np.empty_like(observed)
    for t in range(t_len):
        lo = max(0, t - half)
        hi = min(t_len, t + half + 1)
        med[t] = np.median(observed[lo:hi], axis=0)
    # Fix boundary impulse if t=0 or t=T-1 was flickered
    if t_len >= 4:
        pred_start = 2.0 * med[1] - med[2]
        if float(np.linalg.norm(observed[0] - pred_start)) > 2.5 * huber_delta:
            med[0] = pred_start
        pred_end = 2.0 * med[-2] - med[-3]
        if float(np.linalg.norm(observed[-1] - pred_end)) > 2.5 * huber_delta:
            med[-1] = pred_end

    # Second-difference operator D2 (zero penalty for constant-velocity action motion!)
    if t_len >= 3:
        d2 = np.zeros((t_len - 2, t_len), dtype=np.float64)
        idx = np.arange(t_len - 2)
        d2[idx, idx] = 1.0
        d2[idx, idx + 1] = -2.0
        d2[idx, idx + 2] = 1.0
        reg_mat = smooth_lambda * (d2.T @ d2)
    else:
        reg_mat = np.zeros((t_len, t_len), dtype=np.float64)

    z = med.copy()
    weights = np.ones(t_len, dtype=np.float64)
    eps = 1e-8
    for _ in range(12):
        res_norms = np.linalg.norm(z - observed, axis=1)
        weights = np.where(res_norms <= huber_delta, 1.0, huber_delta / (res_norms + eps))
        # Down-weight extreme impulsive outliers even more sharply (Tukey-like tail clamping)
        weights = np.where(res_norms > 3.5 * huber_delta, 1e-4, weights)
        lhs = np.diag(weights) + reg_mat + 1e-9 * np.eye(t_len)
        rhs = weights[:, None] * observed
        z = np.linalg.solve(lhs, rhs)

    final_res = np.linalg.norm(z - observed, axis=1)
    med_res = float(np.median(final_res))
    mad_res = float(np.median(np.abs(final_res - med_res))) * 1.4826 + 1e-6
    detected_flicker = [
        int(i)
        for i in range(t_len)
        if float(weights[i]) < 0.5 or float(final_res[i]) > max(2.5 * huber_delta, med_res + 4.0 * mad_res)
    ]

    result: dict[str, Any] = {
        "sequence_length": t_len,
        "latent_dim": dim,
        "detected_flicker_frames": detected_flicker,
        "num_flicker_frames_detected": len(detected_flicker),
        "max_residual_suppressed": _round_finite(float(np.max(final_res))),
        "filtered_latents": _round_mat(z, 6),
    }

    if ground_truth is not None:
        raw_rmse = float(np.sqrt(np.mean(np.sum((observed - ground_truth) ** 2, axis=1))))
        filt_rmse = float(np.sqrt(np.mean(np.sum((z - ground_truth) ** 2, axis=1))))
        suppression_ratio = (raw_rmse - filt_rmse) / max(raw_rmse, 1e-12)
        # Motion preservation cosine similarity on true step deltas
        d_true = ground_truth[1:] - ground_truth[:-1]
        d_filt = z[1:] - z[:-1]
        num = float(np.sum(d_true * d_filt))
        den = float(np.linalg.norm(d_true) * np.linalg.norm(d_filt)) + 1e-12
        motion_cos = num / den
        result["raw_rmse"] = _round_finite(raw_rmse)
        result["filtered_rmse"] = _round_finite(filt_rmse)
        result["flicker_suppression_ratio"] = _round_finite(suppression_ratio)
        result["motion_preservation_cosine"] = _round_finite(motion_cos)
    else:
        # Without ground truth, quantify total-variation / acceleration smoothness reduction
        if t_len >= 3:
            raw_accel = float(np.mean(np.linalg.norm(observed[2:] - 2.0 * observed[1:-1] + observed[:-2], axis=1)))
            filt_accel = float(np.mean(np.linalg.norm(z[2:] - 2.0 * z[1:-1] + z[:-2], axis=1)))
            result["raw_mean_acceleration"] = _round_finite(raw_accel)
            result["filtered_mean_acceleration"] = _round_finite(filt_accel)
            result["flicker_suppression_ratio"] = _round_finite(
                (raw_accel - filt_accel) / max(raw_accel, 1e-12)
            )
    return result


def _run_blackout_kalman_filter(
    a_mat: np.ndarray,
    b_mat: np.ndarray,
    h_mat: np.ndarray,
    q_mat: np.ndarray,
    r_mat: np.ndarray,
    z0: np.ndarray,
    p0: np.ndarray,
    actions: np.ndarray,
    observations: np.ndarray,
    visibility_mask: list[int],
    true_states: np.ndarray | None,
) -> dict[str, Any]:
    """Joseph-form Kalman latent filter with occlusion/blackout measurement gating."""
    t_len = len(visibility_mask)
    dim = z0.shape[0]
    eye_d = np.eye(dim, dtype=np.float64)

    z_hat = z0.copy()
    p_cov = p0.copy()

    # Naive baseline that blindly ingests corrupted observations during blackout frames
    z_naive = z0.copy()
    p_naive = p0.copy()

    means: list[list[float]] = []
    traces: list[float] = []
    min_eigs: list[float] = []
    kalman_gain_norms: list[float] = []
    naive_means: list[list[float]] = []

    blackout_indices: list[int] = []
    recovery_indices: list[int] = []
    prev_vis = 1

    for t in range(t_len):
        u_prev = actions[t - 1] if t > 0 else np.zeros(b_mat.shape[1], dtype=np.float64)
        # Predict step via action dynamics (A, B, Q)
        if t > 0:
            z_pred = a_mat @ z_hat + b_mat @ u_prev
            p_pred = a_mat @ p_cov @ a_mat.T + q_mat
            zn_pred = a_mat @ z_naive + b_mat @ u_prev
            pn_pred = a_mat @ p_naive @ a_mat.T + q_mat
        else:
            z_pred = z_hat.copy()
            p_pred = p_cov.copy()
            zn_pred = z_naive.copy()
            pn_pred = p_naive.copy()

        vis = visibility_mask[t]
        y_t = observations[t]

        if vis == 1:
            if prev_vis == 0:
                recovery_indices.append(t)
            s_mat = h_mat @ p_pred @ h_mat.T + r_mat
            k_gain = p_pred @ h_mat.T @ np.linalg.inv(s_mat)
            innov = y_t - h_mat @ z_pred
            z_hat = z_pred + k_gain @ innov
            ikh = eye_d - k_gain @ h_mat
            # Exact Joseph stabilized covariance update preserves symmetry & PSD
            p_cov = ikh @ p_pred @ ikh.T + k_gain @ r_mat @ k_gain.T
            p_cov = 0.5 * (p_cov + p_cov.T)
            kalman_gain_norms.append(float(np.linalg.norm(k_gain)))
        else:
            # Sensor blackout: propagate strictly via action dynamics, zero observation ingestion!
            blackout_indices.append(t)
            z_hat = z_pred
            p_cov = 0.5 * (p_pred + p_pred.T)
            kalman_gain_norms.append(0.0)

        # Naive ungated update (always ingests y_t even during blackout)
        sn_mat = h_mat @ pn_pred @ h_mat.T + r_mat
        kn_gain = pn_pred @ h_mat.T @ np.linalg.inv(sn_mat)
        z_naive = zn_pred + kn_gain @ (y_t - h_mat @ zn_pred)
        ikhn = eye_d - kn_gain @ h_mat
        p_naive = 0.5 * (ikhn @ pn_pred @ ikhn.T + kn_gain @ r_mat @ kn_gain.T)
        p_naive = 0.5 * (p_naive + p_naive.T)

        prev_vis = vis
        eigvals = np.linalg.eigvalsh(p_cov)
        means.append(_round_vec(z_hat, 6))
        naive_means.append(_round_vec(z_naive, 6))
        traces.append(_round_finite(float(np.trace(p_cov)), 6))
        min_eigs.append(_round_finite(float(np.min(eigvals)), 8))

    max_trace = max(traces) if traces else 0.0
    min_eig_all = min(min_eigs) if min_eigs else 0.0
    cov_bounded = math.isfinite(max_trace) and (max_trace < 1e4) and (min_eig_all > 0.0)

    # Check covariance contraction immediately upon recovery from blackout
    recovery_contraction_ratios: list[float] = []
    for r_idx in recovery_indices:
        if r_idx > 0 and traces[r_idx - 1] > 1e-12:
            recovery_contraction_ratios.append(_round_finite(traces[r_idx] / traces[r_idx - 1], 6))

    relocked_cleanly = bool(recovery_contraction_ratios) and all(r < 0.95 for r in recovery_contraction_ratios)

    out: dict[str, Any] = {
        "num_frames": t_len,
        "blackout_frames": blackout_indices,
        "recovery_frames": recovery_indices,
        "max_covariance_trace": _round_finite(max_trace, 6),
        "min_covariance_eigenvalue": _round_finite(min_eig_all, 8),
        "covariance_bounded_and_spd": cov_bounded,
        "recovery_trace_contraction_ratios": recovery_contraction_ratios,
        "sensor_relock_verified": relocked_cleanly if recovery_indices else True,
        "blackout_kalman_gain_zero": all(kalman_gain_norms[i] == 0.0 for i in blackout_indices),
        "covariance_traces": traces,
        "filtered_means": means,
    }

    if true_states is not None:
        z_arr = np.array(means, dtype=np.float64)
        zn_arr = np.array(naive_means, dtype=np.float64)
        kalman_err = np.linalg.norm(z_arr - true_states, axis=1)
        naive_err = np.linalg.norm(zn_arr - true_states, axis=1)
        if blackout_indices:
            bo_kalman_max = float(np.max(kalman_err[blackout_indices]))
            bo_naive_max = float(np.max(naive_err[blackout_indices]))
        else:
            bo_kalman_max = float(np.max(kalman_err))
            bo_naive_max = float(np.max(naive_err))
        out["kalman_overall_rmse"] = _round_finite(float(np.sqrt(np.mean(kalman_err ** 2))))
        out["kalman_blackout_max_error"] = _round_finite(bo_kalman_max)
        out["naive_blackout_max_error"] = _round_finite(bo_naive_max)
        out["zero_belief_corruption"] = bool(
            cov_bounded
            and out["blackout_kalman_gain_zero"]
            and (not blackout_indices or bo_kalman_max < 0.5 * bo_naive_max + 0.25)
        )
    else:
        out["zero_belief_corruption"] = bool(cov_bounded and out["blackout_kalman_gain_zero"])
    return out


def _plan_riemannian_action_jepa(params: dict[str, Any]) -> dict[str, Any]:
    allowed = frozenset({
        "start",
        "goal",
        "obstacles",
        "num_waypoints",
        "grid_resolution",
        "relax_iters",
        "flicker_config",
        "blackout_config",
        "seed",
    })
    _reject_unknown_keys(params, allowed, "plan_riemannian_action_jepa")

    seed = _require_int(params.get("seed", 2026), "seed", min_val=0, max_val=(1 << 31) - 1)
    rng = np.random.default_rng(seed)

    # (a) Parse curved geodesic planner inputs
    if "start" in params:
        start = _require_float_vector(params["start"], "start", min_len=2, max_len=_MAX_LATENT_DIM)
    else:
        start = np.array([-2.0, 0.0], dtype=np.float64)
    dim = start.shape[0]
    if "goal" in params:
        goal = _require_float_vector(params["goal"], "goal", exact_len=dim)
    else:
        goal = np.zeros(dim, dtype=np.float64)
        goal[0] = 2.0

    n_waypoints = _require_int(params.get("num_waypoints", 25), "num_waypoints", min_val=5, max_val=_MAX_WAYPOINTS)
    grid_res = _require_int(params.get("grid_resolution", 21), "grid_resolution", min_val=7, max_val=_MAX_GRID_RES)
    relax_iters = _require_int(params.get("relax_iters", 100), "relax_iters", min_val=1, max_val=_MAX_RELAX_ITERS)

    if "obstacles" in params:
        raw_obs = params["obstacles"]
        if type(raw_obs) is not list or len(raw_obs) > _MAX_OBSTACLES:
            raise ValueError(f"'obstacles' must be a list of at most {_MAX_OBSTACLES} objects")
        centers_list: list[np.ndarray] = []
        alphas_list: list[float] = []
        sigmas_list: list[float] = []
        radii_list: list[float] = []
        for idx, ob in enumerate(raw_obs):
            if type(ob) is not dict:
                raise ValueError(f"'obstacles[{idx}]' must be an object")
            _reject_unknown_keys(ob, frozenset({"center", "alpha", "sigma", "radius"}), f"obstacles[{idx}]")
            c = _require_float_vector(ob.get("center"), f"obstacles[{idx}].center", exact_len=dim)
            alpha = _require_float(ob.get("alpha", 60.0), f"obstacles[{idx}].alpha", min_val=0.0, max_val=1e5)
            sigma = _require_float(ob.get("sigma", 0.65), f"obstacles[{idx}].sigma", min_val=0.05, max_val=100.0)
            radius = _require_float(ob.get("radius", sigma), f"obstacles[{idx}].radius", min_val=0.01, max_val=100.0)
            centers_list.append(c)
            alphas_list.append(alpha)
            sigmas_list.append(sigma)
            radii_list.append(radius)
        if centers_list:
            centers = np.stack(centers_list, axis=0)
            alphas = np.array(alphas_list, dtype=np.float64)
            sigmas = np.array(sigmas_list, dtype=np.float64)
            radii = np.array(radii_list, dtype=np.float64)
        else:
            centers = np.zeros((0, dim), dtype=np.float64)
            alphas = np.zeros(0, dtype=np.float64)
            sigmas = np.zeros(0, dtype=np.float64)
            radii = np.zeros(0, dtype=np.float64)
    else:
        default_center = np.zeros(dim, dtype=np.float64)
        centers = default_center[None, :]
        alphas = np.array([60.0], dtype=np.float64)
        sigmas = np.array([0.65], dtype=np.float64)
        radii = np.array([0.65], dtype=np.float64)

    # Straight-line Euclidean baseline
    euc_path = np.linspace(start, goal, n_waypoints)
    euc_rlen, euc_energy, euc_elen, euc_max_phi = _path_riemannian_metrics(euc_path, centers, alphas, sigmas)
    euc_clearance, euc_penetrates = _min_obstacle_clearance(euc_path, centers, radii)

    # Curved Riemannian geodesic (Dijkstra homotopy init + exact energy relaxation)
    init_path = _dijkstra_geodesic_init(start, goal, centers, alphas, sigmas, grid_res, n_waypoints)
    riem_path, grad_inf, iters_used = _relax_geodesic(init_path, centers, alphas, sigmas, relax_iters)
    riem_rlen, riem_energy, riem_elen, riem_max_phi = _path_riemannian_metrics(riem_path, centers, alphas, sigmas)
    riem_clearance, riem_penetrates = _min_obstacle_clearance(riem_path, centers, radii)

    geodesic_report = {
        "latent_dim": dim,
        "num_waypoints": n_waypoints,
        "num_obstacles": int(centers.shape[0]),
        "metric_spd_certified": True,
        "min_metric_eigenvalue": 1.0,
        "euclidean_baseline": {
            "riemannian_length": _round_finite(euc_rlen),
            "riemannian_energy": _round_finite(euc_energy),
            "euclidean_length": _round_finite(euc_elen),
            "max_metric_factor": _round_finite(euc_max_phi),
            "min_obstacle_clearance": _round_finite(euc_clearance) if math.isfinite(euc_clearance) else None,
            "penetrates_obstacle": euc_penetrates,
        },
        "riemannian_geodesic": {
            "riemannian_length": _round_finite(riem_rlen),
            "riemannian_energy": _round_finite(riem_energy),
            "euclidean_length": _round_finite(riem_elen),
            "max_metric_factor": _round_finite(riem_max_phi),
            "min_obstacle_clearance": _round_finite(riem_clearance) if math.isfinite(riem_clearance) else None,
            "avoids_obstacle": not riem_penetrates,
            "stationarity_grad_inf": _round_finite(grad_inf, 8),
            "relaxation_iters": iters_used,
            "waypoints": _round_mat(riem_path, 5),
        },
        "energy_reduction_ratio": _round_finite((euc_energy - riem_energy) / max(euc_energy, 1e-12)),
        "riemannian_length_reduction_ratio": _round_finite((euc_rlen - riem_rlen) / max(euc_rlen, 1e-12)),
        "geodesic_beats_euclidean": bool(riem_energy < euc_energy and riem_rlen < euc_rlen),
    }

    # (b) Anti-Flicker Invariance Filter
    fc = params.get("flicker_config")
    if fc is not None:
        if type(fc) is not dict:
            raise ValueError("'flicker_config' must be an object")
        _reject_unknown_keys(
            fc,
            frozenset({"observed_latents", "ground_truth_latents", "huber_delta", "smooth_lambda", "window"}),
            "flicker_config",
        )
        obs_f = _require_float_matrix(
            fc.get("observed_latents"),
            "flicker_config.observed_latents",
            min_rows=5,
            max_rows=_MAX_SEQ_LEN,
            min_cols=1,
            max_cols=_MAX_LATENT_DIM,
        )
        gt_f = (
            _require_float_matrix(
                fc["ground_truth_latents"],
                "flicker_config.ground_truth_latents",
                exact_rows=obs_f.shape[0],
                exact_cols=obs_f.shape[1],
            )
            if "ground_truth_latents" in fc and fc["ground_truth_latents"] is not None
            else None
        )
        h_delta = _require_float(fc.get("huber_delta", 0.25), "flicker_config.huber_delta", min_val=1e-4, max_val=100.0)
        s_lam = _require_float(fc.get("smooth_lambda", 1.5), "flicker_config.smooth_lambda", min_val=0.0, max_val=1e4)
        win = _require_int(fc.get("window", 3), "flicker_config.window", min_val=3, max_val=11)
        if win % 2 == 0:
            raise ValueError("'flicker_config.window' must be an odd integer")
    else:
        # Synthesize realistic flicker-corrupted observations along the planned geodesic
        gt_f = riem_path.copy()
        obs_f = gt_f + rng.normal(0.0, 0.015, size=gt_f.shape)
        spike_frames = [i for i in (4, 9, 14, 19) if i < gt_f.shape[0] - 1]
        for idx_s, f_idx in enumerate(spike_frames):
            sign = 1.0 if (idx_s % 2 == 0) else -1.0
            spike = np.zeros(dim, dtype=np.float64)
            spike[0] = sign * 3.8
            spike[1 % dim] = -sign * 2.9
            obs_f[f_idx] += spike
        h_delta = 0.25
        s_lam = 1.2
        win = 3

    flicker_report = _run_anti_flicker_filter(obs_f, gt_f, h_delta, s_lam, win)

    # (c) Blackout / Occlusion Belief Continuity (Kalman Latent Filter)
    bc = params.get("blackout_config")
    if bc is not None:
        if type(bc) is not dict:
            raise ValueError("'blackout_config' must be an object")
        _reject_unknown_keys(
            bc,
            frozenset({
                "A", "B", "H", "Q", "R", "z0", "P0",
                "actions", "observations", "visibility_mask", "true_states",
            }),
            "blackout_config",
        )
        z0 = _require_float_vector(bc.get("z0"), "blackout_config.z0", min_len=1, max_len=_MAX_LATENT_DIM)
        b_dim = z0.shape[0]
        a_mat = _require_float_matrix(bc.get("A"), "blackout_config.A", exact_rows=b_dim, exact_cols=b_dim)
        actions = _require_float_matrix(
            bc.get("actions"),
            "blackout_config.actions",
            min_rows=2,
            max_rows=_MAX_SEQ_LEN,
            min_cols=1,
            max_cols=_MAX_LATENT_DIM,
        )
        u_dim = actions.shape[1]
        b_mat = _require_float_matrix(bc.get("B"), "blackout_config.B", exact_rows=b_dim, exact_cols=u_dim)
        obs_b = _require_float_matrix(
            bc.get("observations"),
            "blackout_config.observations",
            exact_rows=actions.shape[0],
            min_cols=1,
            max_cols=_MAX_LATENT_DIM,
        )
        y_dim = obs_b.shape[1]
        h_mat = _require_float_matrix(bc.get("H"), "blackout_config.H", exact_rows=y_dim, exact_cols=b_dim)
        q_mat = _require_float_matrix(bc.get("Q"), "blackout_config.Q", exact_rows=b_dim, exact_cols=b_dim)
        r_mat = _require_float_matrix(bc.get("R"), "blackout_config.R", exact_rows=y_dim, exact_cols=y_dim)
        p0 = _require_float_matrix(bc.get("P0"), "blackout_config.P0", exact_rows=b_dim, exact_cols=b_dim)
        # Validate PSD/SPD covariance matrices fail-closed
        if float(np.min(np.linalg.eigvalsh(0.5 * (p0 + p0.T)))) <= 0.0:
            raise ValueError("'blackout_config.P0' must be symmetric positive definite")
        if float(np.min(np.linalg.eigvalsh(0.5 * (q_mat + q_mat.T)))) < 0.0:
            raise ValueError("'blackout_config.Q' must be positive semidefinite")
        if float(np.min(np.linalg.eigvalsh(0.5 * (r_mat + r_mat.T)))) <= 0.0:
            raise ValueError("'blackout_config.R' must be symmetric positive definite")
        raw_mask = bc.get("visibility_mask")
        if type(raw_mask) is not list or len(raw_mask) != actions.shape[0]:
            raise ValueError("'blackout_config.visibility_mask' must match observations length")
        vis_mask = [_require_int(v, f"visibility_mask[{i}]", min_val=0, max_val=1) for i, v in enumerate(raw_mask)]
        true_b = (
            _require_float_matrix(
                bc["true_states"],
                "blackout_config.true_states",
                exact_rows=actions.shape[0],
                exact_cols=b_dim,
            )
            if "true_states" in bc and bc["true_states"] is not None
            else None
        )
    else:
        # Built-in blackout trajectory simulation along the planned Riemannian geodesic
        t_bo = riem_path.shape[0]
        a_mat = np.eye(dim, dtype=np.float64)
        b_mat = np.eye(dim, dtype=np.float64)
        h_mat = np.eye(dim, dtype=np.float64)
        q_mat = 0.002 * np.eye(dim, dtype=np.float64)
        r_mat = 0.01 * np.eye(dim, dtype=np.float64)
        z0 = riem_path[0].copy()
        p0 = 0.02 * np.eye(dim, dtype=np.float64)
        actions = np.zeros((t_bo, dim), dtype=np.float64)
        actions[:-1] = riem_path[1:] - riem_path[:-1]
        true_b = np.zeros((t_bo, dim), dtype=np.float64)
        true_b[0] = z0
        for t in range(1, t_bo):
            true_b[t] = a_mat @ true_b[t - 1] + b_mat @ actions[t - 1] + rng.normal(0.0, math.sqrt(0.002), size=dim)
        bo_start = max(3, t_bo // 3)
        bo_end = min(t_bo - 3, bo_start + max(4, t_bo // 4))
        vis_mask = [0 if (bo_start <= t < bo_end) else 1 for t in range(t_bo)]
        obs_b = np.zeros((t_bo, dim), dtype=np.float64)
        for t in range(t_bo):
            if vis_mask[t] == 1:
                obs_b[t] = h_mat @ true_b[t] + rng.normal(0.0, 0.1, size=dim)
            else:
                # Corrupted black-screen / zeroed sensor frame during camera occlusion
                obs_b[t] = np.full(dim, -4.5, dtype=np.float64)

    blackout_report = _run_blackout_kalman_filter(
        a_mat, b_mat, h_mat, q_mat, r_mat, z0, p0, actions, obs_b, vis_mask, true_b
    )

    return {
        "geodesic_planner": geodesic_report,
        "anti_flicker_filter": flicker_report,
        "blackout_belief_continuity": blackout_report,
    }


# ---------------------------------------------------------------------------
# Action 2: DISCOVER Tensor Product Representation (TPR) Dissector
# ---------------------------------------------------------------------------


def _synthesize_tpr_benchmark(
    seed: int,
    n_roles: int = 3,
    n_fillers: int = 4,
    act_dim: int = 16,
    noise_std: float = 0.005,
    scramble: bool = False,
) -> tuple[list[dict[str, str]], np.ndarray]:
    """Generate deterministic structured symbolic bindings and neural activations."""
    rng = np.random.default_rng(seed)
    roles = [f"role_{r}" for r in range(n_roles)]
    fillers = [f"filler_{f}" for f in range(n_fillers)]

    # Cartesian product of role assignments (4^3 = 64 items)
    items: list[dict[str, str]] = []
    grids = np.meshgrid(*[np.arange(n_fillers) for _ in range(n_roles)], indexing="ij")
    combos = np.stack([g.ravel() for g in grids], axis=1)
    for row in combos:
        items.append({roles[r]: fillers[int(row[r])] for r in range(n_roles)})

    # True orthogonal filler vectors U (n_fillers x d_f), role vectors V (n_roles x d_r)
    u_true = np.linalg.qr(rng.normal(size=(n_fillers, n_fillers)))[0]
    v_true = np.linalg.qr(rng.normal(size=(n_roles, n_roles)))[0]
    tp_dim = n_fillers * n_roles
    q_proj = np.linalg.qr(rng.normal(size=(act_dim, tp_dim)))[0]
    bias = rng.normal(0.0, 0.2, size=act_dim)

    acts = np.zeros((len(items), act_dim), dtype=np.float64)
    for i, row in enumerate(combos):
        tp_mat = np.zeros((n_fillers, n_roles), dtype=np.float64)
        for r in range(n_roles):
            tp_mat += np.outer(u_true[int(row[r])], v_true[r])
        acts[i] = bias + q_proj @ tp_mat.ravel()
    if noise_std > 0.0:
        acts += rng.normal(0.0, noise_std, size=acts.shape)

    if scramble:
        # Replace with isotropic non-compositional random activations matching variance
        scale = float(np.std(acts))
        acts = rng.normal(0.0, max(scale, 1.0), size=acts.shape)

    return items, acts


def _dissect_discover_tpr_circuits(params: dict[str, Any]) -> dict[str, Any]:
    allowed = frozenset({
        "items",
        "activations",
        "filler_dim",
        "role_dim",
        "ridge_lambda",
        "als_iters",
        "seed",
        "benchmark_noise_std",
        "scramble_benchmark",
    })
    _reject_unknown_keys(params, allowed, "dissect_discover_tpr_circuits")

    seed = _require_int(params.get("seed", 2026), "seed", min_val=0, max_val=(1 << 31) - 1)
    ridge = _require_float(params.get("ridge_lambda", 1e-8), "ridge_lambda", min_val=1e-12, max_val=10.0)
    als_iters = _require_int(params.get("als_iters", 8), "als_iters", min_val=0, max_val=_MAX_TPR_ALS_ITERS)

    if "items" in params or "activations" in params:
        if "items" not in params or "activations" not in params:
            raise ValueError("Both 'items' and 'activations' must be provided together")
        raw_items = params["items"]
        if type(raw_items) is not list or not (4 <= len(raw_items) <= _MAX_TPR_ITEMS):
            raise ValueError(f"'items' must be a list of 4 to {_MAX_TPR_ITEMS} role-filler dicts")
        items: list[dict[str, str]] = []
        role_set: set[str] = set()
        filler_set: set[str] = set()
        for idx, rec in enumerate(raw_items):
            if type(rec) is not dict or not rec:
                raise ValueError(f"'items[{idx}]' must be a non-empty role->filler dict")
            clean_rec: dict[str, str] = {}
            for rk, fv in rec.items():
                r_clean = _require_str(rk, f"items[{idx}].role", safe_id=True)
                f_clean = _require_str(fv, f"items[{idx}].filler", safe_id=True)
                clean_rec[r_clean] = f_clean
                role_set.add(r_clean)
                filler_set.add(f_clean)
            items.append(clean_rec)
        if not (2 <= len(role_set) <= _MAX_TPR_ROLES):
            raise ValueError(f"Number of distinct roles must be between 2 and {_MAX_TPR_ROLES}")
        if not (2 <= len(filler_set) <= _MAX_TPR_FILLERS):
            raise ValueError(f"Number of distinct fillers must be between 2 and {_MAX_TPR_FILLERS}")
        acts = _require_float_matrix(
            params["activations"],
            "activations",
            exact_rows=len(items),
            min_cols=2,
            max_cols=_MAX_TPR_DIM,
        )
    else:
        noise_std = _require_float(
            params.get("benchmark_noise_std", 0.005),
            "benchmark_noise_std",
            min_val=0.0,
            max_val=5.0,
        )
        scramble = _require_bool(params.get("scramble_benchmark", False), "scramble_benchmark")
        items, acts = _synthesize_tpr_benchmark(seed=seed, noise_std=noise_std, scramble=scramble)

    roles = sorted({r for item in items for r in item})
    fillers = sorted({f for item in items for f in item.values()})
    role_to_idx = {r: i for i, r in enumerate(roles)}
    filler_to_idx = {f: i for i, f in enumerate(fillers)}

    n_items, act_dim = acts.shape
    n_roles = len(roles)
    n_fillers = len(fillers)

    d_f = _require_int(
        params.get("filler_dim", min(n_fillers, act_dim)),
        "filler_dim",
        min_val=1,
        max_val=min(n_fillers, act_dim),
    )
    d_r = _require_int(
        params.get("role_dim", min(n_roles, max(1, act_dim // d_f))),
        "role_dim",
        min_val=1,
        max_val=min(n_roles, act_dim),
    )

    # Binding matrices E_i in {0, 1}^{n_fillers x n_roles} and flat role-filler design matrix X
    bindings = np.zeros((n_items, n_fillers, n_roles), dtype=np.float64)
    x_design = np.zeros((n_items, n_fillers * n_roles + 1), dtype=np.float64)
    x_design[:, -1] = 1.0
    for i, item in enumerate(items):
        for r_name, f_name in item.items():
            ri = role_to_idx[r_name]
            fi = filler_to_idx[f_name]
            bindings[i, fi, ri] = 1.0
            x_design[i, ri * n_fillers + fi] = 1.0

    # Step 1: Role-filler ridge regression to extract empirical binding tensor T (n_fillers, n_roles, act_dim)
    xtx = x_design.T @ x_design + ridge * np.eye(x_design.shape[1], dtype=np.float64)
    xtx[-1, -1] -= ridge * 0.999
    theta = np.linalg.solve(xtx, x_design.T @ acts)  # (n_fillers * n_roles + 1, act_dim)
    bias = theta[-1].copy()
    tensor_t = np.zeros((n_fillers, n_roles, act_dim), dtype=np.float64)
    for ri in range(n_roles):
        block = theta[ri * n_fillers : (ri + 1) * n_fillers, :]
        # Center per-role gauge ambiguity into bias so filler modes are clean
        r_mean = np.mean(block, axis=0)
        bias += r_mean
        tensor_t[:, ri, :] = block - r_mean[None, :]

    # Step 2: HOSVD (mode-0 and mode-1 SVDs) initializes exact TPR filler/role bases U, V
    mode0 = tensor_t.reshape(n_fillers, n_roles * act_dim)
    u_full, _, _ = np.linalg.svd(mode0, full_matrices=False)
    u_mat = u_full[:, :d_f].copy()  # (n_fillers, d_f)

    mode1 = np.transpose(tensor_t, (1, 0, 2)).reshape(n_roles, n_fillers * act_dim)
    v_full, _, _ = np.linalg.svd(mode1, full_matrices=False)
    v_mat = v_full[:, :d_r].copy()  # (n_roles, d_r)

    tp_dim = d_f * d_r

    def _build_phi(u_cur: np.ndarray, v_cur: np.ndarray) -> np.ndarray:
        # Phi_i = vec(U^T E_i V) -> (n_items, d_f * d_r)
        # bindings: (N, F, R), u_cur: (F, d_f), v_cur: (R, d_r)
        tp = np.einsum("nfr,fa,rb->nab", bindings, u_cur, v_cur)
        return tp.reshape(n_items, tp_dim)

    def _fit_w_b(u_cur: np.ndarray, v_cur: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        phi_mat = _build_phi(u_cur, v_cur)
        design = np.concatenate([phi_mat, np.ones((n_items, 1), dtype=np.float64)], axis=1)
        gram = design.T @ design + ridge * np.eye(tp_dim + 1, dtype=np.float64)
        gram[-1, -1] -= ridge * 0.999
        sol = np.linalg.solve(gram, design.T @ acts)
        return sol[:-1].T, sol[-1]  # W: (act_dim, tp_dim), b: (act_dim,)

    w_mat, bias = _fit_w_b(u_mat, v_mat)

    # Step 3: Optional Alternating Ridge Least Squares refinement directly on observed H
    for _ in range(als_iters):
        acts_c = acts - bias[None, :]
        w_3d = w_mat.reshape(act_dim, d_f, d_r)

        # Update each filler row u_f given (V, W, b)
        # Contribution of item i from role r with filler f: (W_3d @ v_r) u_f
        wv = np.einsum("dab,rb->rda", w_3d, v_mat)  # (R, d, d_f)
        for f_idx in range(n_fillers):
            lhs = ridge * np.eye(d_f, dtype=np.float64)
            rhs = np.zeros(d_f, dtype=np.float64)
            for i in range(n_items):
                active_r = np.where(bindings[i, f_idx, :] > 0.5)[0]
                if active_r.size == 0:
                    continue
                # Residual excluding filler f_idx contributions
                pred_other = np.zeros(act_dim, dtype=np.float64)
                for r_idx in range(n_roles):
                    f_other = int(np.argmax(bindings[i, :, r_idx]))
                    if bindings[i, f_other, r_idx] > 0.5 and f_other != f_idx:
                        pred_other += wv[r_idx] @ u_mat[f_other]
                a_i = np.sum(wv[active_r], axis=0)  # (d, d_f)
                lhs += a_i.T @ a_i
                rhs += a_i.T @ (acts_c[i] - pred_other)
            u_mat[f_idx] = np.linalg.solve(lhs, rhs)
        # Re-orthonormalize columns of U for numerical conditioning
        u_q, _ = np.linalg.qr(u_mat)
        u_mat = u_q[:, :d_f]

        # Update each role row v_r given (U, W, b)
        wu = np.einsum("dab,fa->fdb", w_3d, u_mat)  # (F, d, d_r)
        for r_idx in range(n_roles):
            lhs_r = ridge * np.eye(d_r, dtype=np.float64)
            rhs_r = np.zeros(d_r, dtype=np.float64)
            for i in range(n_items):
                active_f = np.where(bindings[i, :, r_idx] > 0.5)[0]
                if active_f.size == 0:
                    continue
                pred_other = np.zeros(act_dim, dtype=np.float64)
                for r_other in range(n_roles):
                    if r_other == r_idx:
                        continue
                    f_other = int(np.argmax(bindings[i, :, r_other]))
                    if bindings[i, f_other, r_other] > 0.5:
                        pred_other += wu[f_other] @ v_mat[r_other]
                a_i = np.sum(wu[active_f], axis=0)  # (d, d_r)
                lhs_r += a_i.T @ a_i
                rhs_r += a_i.T @ (acts_c[i] - pred_other)
            v_mat[r_idx] = np.linalg.solve(lhs_r, rhs_r)
        v_q, _ = np.linalg.qr(v_mat)
        v_mat = v_q[:, :d_r]

        w_mat, bias = _fit_w_b(u_mat, v_mat)

    # Final TPR reconstructions & exact metrics
    phi_final = _build_phi(u_mat, v_mat)
    preds = phi_final @ w_mat.T + bias[None, :]
    residuals = acts - preds
    ss_res = float(np.sum(residuals ** 2))
    ss_tot = float(np.sum((acts - np.mean(acts, axis=0, keepdims=True)) ** 2))
    r_squared = 1.0 - ss_res / max(ss_tot, 1e-15)

    norms_true = np.linalg.norm(acts, axis=1)
    norms_pred = np.linalg.norm(preds, axis=1)
    cos_sims = np.sum(acts * preds, axis=1) / np.maximum(norms_true * norms_pred, 1e-12)
    mean_cos = float(np.mean(cos_sims))
    max_recon_err = float(np.max(np.linalg.norm(residuals, axis=1)))
    rmse = float(np.sqrt(np.mean(np.sum(residuals ** 2, axis=1))))

    # Step 4: Dual unbinding vectors v_r^\dagger = (V^T)^+ and slot unbinding recovery accuracy
    v_dual = np.linalg.pinv(v_mat.T, rcond=1e-10)  # (n_roles, d_r) so V @ v_dual.T ~ I_R
    w_pinv = np.linalg.pinv(w_mat, rcond=1e-10)  # (d_f * d_r, act_dim)

    total_slots = 0
    correct_slots = 0
    per_role_hits: dict[str, list[int]] = {r: [0, 0] for r in roles}
    for i, item in enumerate(items):
        tp_est = (w_pinv @ (acts[i] - bias)).reshape(d_f, d_r)
        for r_name, true_f in item.items():
            ri = role_to_idx[r_name]
            u_unbound = tp_est @ v_dual[ri]  # (d_f,)
            dists = np.linalg.norm(u_mat - u_unbound[None, :], axis=1)
            pred_fi = int(np.argmin(dists))
            pred_f = fillers[pred_fi]
            total_slots += 1
            per_role_hits[r_name][1] += 1
            if pred_f == true_f:
                correct_slots += 1
                per_role_hits[r_name][0] += 1

    unbinding_acc = float(correct_slots / max(total_slots, 1))
    dual_orthogonality_err = float(np.max(np.abs(v_mat @ v_dual.T - np.eye(n_roles)))) if d_r >= n_roles else float(
        np.linalg.norm(v_mat @ v_dual.T - np.eye(n_roles))
    )

    if r_squared >= 0.95 and unbinding_acc >= 0.95:
        verdict = "TPR_COMPOSITIONAL_VERIFIED"
    elif r_squared >= 0.50:
        verdict = "PARTIAL_TPR_STRUCTURE"
    else:
        verdict = "NON_COMPOSITIONAL_OR_NOISE"

    return {
        "verdict": verdict,
        "num_items": n_items,
        "activation_dim": act_dim,
        "roles": roles,
        "fillers": fillers,
        "filler_dim": d_f,
        "role_dim": d_r,
        "r_squared": _round_finite(r_squared, 6),
        "mean_cosine_similarity": _round_finite(mean_cos, 6),
        "reconstruction_rmse": _round_finite(rmse, 6),
        "max_reconstruction_error": _round_finite(max_recon_err, 6),
        "unbinding_recovery_accuracy": _round_finite(unbinding_acc, 6),
        "unbinding_slots_correct": correct_slots,
        "unbinding_slots_total": total_slots,
        "per_role_unbinding_accuracy": {
            r: _round_finite(hits / max(tot, 1), 6) for r, (hits, tot) in per_role_hits.items()
        },
        "dual_role_orthogonality_error": _round_finite(dual_orthogonality_err, 8),
        "filler_embeddings": _round_mat(u_mat, 6),
        "role_embeddings": _round_mat(v_mat, 6),
        "dual_unbinding_vectors": _round_mat(v_dual, 6),
    }


# ---------------------------------------------------------------------------
# Action 3: Shallow KAN Uniqueness & Exact Closed-Form Reconstruction
# ---------------------------------------------------------------------------


def _kan_activation_eval(name: str, s: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate outer univariate activation Phi(s), Phi'(s), Phi''(s)."""
    if name == "exp":
        sc = np.clip(s, -20.0, 20.0)
        e = np.exp(sc)
        return e, e, e
    if name == "poly4":
        # Phi(s) = 0.5*s^2 + (1/6)*s^3 + (1/24)*s^4 -> strictly varying Phi''(s) = 1 + s + 0.5*s^2 > 0
        f = 0.5 * (s ** 2) + (1.0 / 6.0) * (s ** 3) + (1.0 / 24.0) * (s ** 4)
        fp = s + 0.5 * (s ** 2) + (1.0 / 6.0) * (s ** 3)
        fpp = 1.0 + s + 0.5 * (s ** 2)
        return f, fp, fpp
    if name == "softplus":
        # log(1 + exp(s)), stable evaluation
        pos = np.maximum(s, 0.0)
        f = pos + np.log1p(np.exp(-np.abs(s)))
        sig = 1.0 / (1.0 + np.exp(-np.clip(s, -35.0, 35.0)))
        fp = sig
        fpp = sig * (1.0 - sig)
        return f, fp, fpp
    if name == "tanh":
        th = np.tanh(s)
        sech2 = 1.0 - th * th
        return th, sech2, -2.0 * th * sech2
    if name == "sin":
        sn = np.sin(s)
        cs = np.cos(s)
        return sn, cs, -sn
    raise ValueError(f"Unsupported KAN activation {name!r}; expected one of exp, poly4, softplus, tanh, sin")


def _evaluate_shallow_kan_oracle(
    x_probes: np.ndarray,
    inner_weights: np.ndarray,
    outer_weights: np.ndarray,
    activation: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Black-box exact oracle returning (values, gradients, Hessians) for F(x) = sum_q w_q Phi(a_q^T x)."""
    n_probes, n_inputs = x_probes.shape
    values = np.zeros(n_probes, dtype=np.float64)
    gradients = np.zeros((n_probes, n_inputs), dtype=np.float64)
    hessians = np.zeros((n_probes, n_inputs, n_inputs), dtype=np.float64)

    # inner_weights: (m, n), outer_weights: (m,)
    a_t = inner_weights.T  # (n, m)
    for k in range(n_probes):
        s = inner_weights @ x_probes[k]  # (m,)
        f_val, fp, fpp = _kan_activation_eval(activation, s)
        values[k] = float(np.dot(outer_weights, f_val))
        gradients[k] = a_t @ (outer_weights * fp)
        d_vec = outer_weights * fpp
        hessians[k] = (a_t * d_vec[None, :]) @ inner_weights
    return values, gradients, hessians


def _canonicalize_direction(vec: np.ndarray) -> np.ndarray:
    """Normalize direction vector to unit L2 norm with positive sign on largest-magnitude entry."""
    norm = float(np.linalg.norm(vec))
    if norm <= 1e-15:
        return vec.copy()
    u = vec / norm
    idx_max = int(np.argmax(np.abs(u)))
    if u[idx_max] < 0.0:
        u = -u
    return u


def _match_nodes_greedy_exact(
    true_a: np.ndarray,
    true_w: np.ndarray,
    est_a: np.ndarray,
    est_w: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Match recovered nodes to ground-truth nodes via minimal L2 distance permutation."""
    m = true_a.shape[0]
    used: set[int] = set()
    perm: list[int] = []
    for i in range(m):
        best_j = -1
        best_d = float("inf")
        for j in range(m):
            if j in used:
                continue
            d_pos = float(np.linalg.norm(true_a[i] - est_a[j]))
            d_neg = float(np.linalg.norm(true_a[i] + est_a[j]))
            d = min(d_pos, d_neg)
            if d < best_d:
                best_d = d
                best_j = j
        used.add(best_j)
        perm.append(best_j)
    aligned_a = est_a[perm].copy()
    aligned_w = est_w[perm].copy()
    for i in range(m):
        if float(np.linalg.norm(true_a[i] + aligned_a[i])) < float(np.linalg.norm(true_a[i] - aligned_a[i])):
            aligned_a[i] = -aligned_a[i]
    max_a_err = float(np.max(np.abs(true_a - aligned_a)))
    max_w_err = float(np.max(np.abs(true_w - aligned_w)))
    return aligned_a, aligned_w, max_a_err, max_w_err


def _reconstruct_shallow_kan_exact(params: dict[str, Any]) -> dict[str, Any]:
    allowed = frozenset({
        "n_inputs",
        "n_hidden",
        "activation",
        "inner_weights",
        "outer_weights",
        "probe_points",
        "values",
        "gradients",
        "hessians",
        "seed",
    })
    _reject_unknown_keys(params, allowed, "reconstruct_shallow_kan_exact")

    activation = _require_str(params.get("activation", "exp"), "activation", safe_id=True)
    if activation not in ("exp", "poly4", "softplus", "tanh", "sin"):
        raise ValueError(f"Unsupported activation {activation!r}")
    seed = _require_int(params.get("seed", 2026), "seed", min_val=0, max_val=(1 << 31) - 1)
    rng = np.random.default_rng(seed)

    true_a: np.ndarray | None = None
    true_w: np.ndarray | None = None

    # Mode A: direct oracle observations provided
    if "hessians" in params:
        x_probes = _require_float_matrix(
            params.get("probe_points"),
            "probe_points",
            min_rows=2,
            max_rows=_MAX_KAN_PROBES,
            min_cols=2,
            max_cols=_MAX_KAN_INPUTS,
        )
        n_probes, n_inputs = x_probes.shape
        n_hidden = _require_int(params.get("n_hidden"), "n_hidden", min_val=1, max_val=_MAX_KAN_HIDDEN)
        values = _require_float_vector(params.get("values"), "values", exact_len=n_probes)
        gradients = _require_float_matrix(
            params.get("gradients"), "gradients", exact_rows=n_probes, exact_cols=n_inputs
        )
        raw_h = params["hessians"]
        if type(raw_h) is not list or len(raw_h) != n_probes:
            raise ValueError("'hessians' must be a list of n_probes (n_inputs x n_inputs) matrices")
        hessians = np.stack(
            [
                _require_float_matrix(h_k, f"hessians[{k}]", exact_rows=n_inputs, exact_cols=n_inputs)
                for k, h_k in enumerate(raw_h)
            ],
            axis=0,
        )
    else:
        # Mode B: declarative KAN spec (or defaults) evaluated as a strict blind oracle
        if "inner_weights" in params:
            true_a = _require_float_matrix(
                params["inner_weights"],
                "inner_weights",
                min_rows=1,
                max_rows=_MAX_KAN_HIDDEN,
                min_cols=2,
                max_cols=_MAX_KAN_INPUTS,
            )
            n_hidden, n_inputs = true_a.shape
            if "n_inputs" in params:
                _ = _require_int(params["n_inputs"], "n_inputs", min_val=n_inputs, max_val=n_inputs)
            if "n_hidden" in params:
                _ = _require_int(params["n_hidden"], "n_hidden", min_val=n_hidden, max_val=n_hidden)
        else:
            n_inputs = _require_int(params.get("n_inputs", 6), "n_inputs", min_val=2, max_val=_MAX_KAN_INPUTS)
            n_hidden = _require_int(params.get("n_hidden", 3), "n_hidden", min_val=1, max_val=_MAX_KAN_HIDDEN)
            raw_a = rng.normal(0.0, 1.0, size=(n_hidden, n_inputs))
            # Ensure well-conditioned unit-norm inner weight directions
            true_a = np.stack([_canonicalize_direction(raw_a[q]) for q in range(n_hidden)], axis=0)

        if "outer_weights" in params:
            true_w = _require_float_vector(params["outer_weights"], "outer_weights", exact_len=n_hidden)
        else:
            signs = np.array([1.0 if (q % 2 == 0) else -1.0 for q in range(n_hidden)], dtype=np.float64)
            true_w = signs * np.linspace(0.75, 1.85, n_hidden)

        if "probe_points" in params:
            x_probes = _require_float_matrix(
                params["probe_points"],
                "probe_points",
                min_rows=2,
                max_rows=_MAX_KAN_PROBES,
                exact_cols=n_inputs,
            )
        else:
            n_probes = max(2 * n_hidden + 6, 12)
            x_probes = rng.uniform(-0.85, 0.85, size=(n_probes, n_inputs))

        values, gradients, hessians = _evaluate_shallow_kan_oracle(x_probes, true_a, true_w, activation)

    n_probes = x_probes.shape[0]
    sharp_bound_met = n_inputs >= 2 * n_hidden

    # Check sharp identifiability bound n >= 2m BEFORE attempting eigendecomposition
    if not sharp_bound_met:
        half = n_inputs // 2
        m_sub = hessians[0, :half, half:]
        sv = np.linalg.svd(m_sub, compute_uv=False)
        eff_rank = int(np.sum(sv > 1e-10 * max(float(sv[0]), 1.0))) if sv.size > 0 else 0
        return {
            "identifiability_status": "UNDERDETERMINED_NONUNIQUE",
            "n_inputs": n_inputs,
            "n_hidden": n_hidden,
            "sharp_bound_formula": "n >= 2m",
            "identifiability_bound_satisfied": False,
            "required_min_inputs": 2 * n_hidden,
            "hessian_cross_block_rank": eff_rank,
            "max_possible_offdiag_block_rank": min(half, n_inputs - half),
            "hessian_singular_values": _round_vec(sv, 8),
            "recovered_inner_weights": None,
            "recovered_outer_weights": None,
            "reason": (
                f"Sharp identifiability bound violated: n={n_inputs} < 2m={2 * n_hidden}. "
                "Every disjoint off-diagonal Hessian cross-block has rank strictly less than m."
            ),
        }

    # Find best-conditioned disjoint partition (I_1, I_2) with |I_1| = m, |I_2| = n - m >= m
    # and probe pair (k1, k2) maximizing eigenvalue separation of M_2 @ M_1^+
    best_pair: tuple[list[int], list[int], int, int, float, np.ndarray, np.ndarray, np.ndarray] | None = None
    candidate_perms = [list(range(n_inputs))]
    if n_inputs <= 16:
        # Try 3 deterministic index rotations in case input coordinates are sparse-block structured
        for shift in (1, n_hidden // 2 + 1, n_inputs - 1):
            p = [(i + shift) % n_inputs for i in range(n_inputs)]
            if p not in candidate_perms:
                candidate_perms.append(p)

    probe_limit = min(n_probes, 8)
    for perm in candidate_perms:
        idx1 = perm[:n_hidden]
        idx2 = perm[n_hidden:]
        for k1 in range(probe_limit):
            m1 = hessians[k1][np.ix_(idx1, idx2)]
            sv1 = np.linalg.svd(m1, compute_uv=False)
            if sv1.size < n_hidden or float(sv1[-1]) <= 1e-10 * max(float(sv1[0]), 1.0):
                continue
            m1_pinv = np.linalg.pinv(m1, rcond=1e-12)
            for k2 in range(k1 + 1, probe_limit):
                m2 = hessians[k2][np.ix_(idx1, idx2)]
                g_op = m2 @ m1_pinv  # A_1 (D_2 D_1^{-1}) A_1^{-1}
                eigvals, eigvecs = np.linalg.eig(g_op)
                if float(np.max(np.abs(np.imag(eigvals)))) > 1e-6:
                    continue
                ev_real = np.real(eigvals)
                order = np.argsort(ev_real)
                ev_sorted = ev_real[order]
                min_gap = float(np.min(np.diff(ev_sorted))) if n_hidden > 1 else 1.0
                cond_v = float(np.linalg.cond(np.real(eigvecs)))
                score = min_gap / max(cond_v, 1.0)
                if best_pair is None or score > best_pair[4]:
                    best_pair = (idx1, idx2, k1, k2, score, sv1, ev_sorted, np.real(eigvecs[:, order]))

    if best_pair is None:
        m0 = hessians[0, :n_hidden, n_hidden:]
        sv0 = np.linalg.svd(m0, compute_uv=False)
        eff_rank = int(np.sum(sv0 > 1e-10 * max(float(sv0[0]), 1.0))) if sv0.size > 0 else 0
        return {
            "identifiability_status": "RANK_DEFICIENT_DEGENERATE",
            "n_inputs": n_inputs,
            "n_hidden": n_hidden,
            "sharp_bound_formula": "n >= 2m",
            "identifiability_bound_satisfied": True,
            "hessian_cross_block_rank": eff_rank,
            "hessian_singular_values": _round_vec(sv0, 8),
            "recovered_inner_weights": None,
            "recovered_outer_weights": None,
            "reason": "Cross-block Hessian rank < m or eigenvalues degenerate across probe points.",
        }

    idx1, idx2, k1, k2, _, sv1, ev_sorted, v_eig = best_pair
    m1 = hessians[k1][np.ix_(idx1, idx2)]
    b1 = np.linalg.solve(v_eig, m1)  # rows are (d_{1,q} / c_q) * A_2[:, q]^T -> shape (m, n - m)
    b1_t = b1.T  # (n - m, m)
    b1_t_pinv = np.linalg.pinv(b1_t, rcond=1e-12)  # (m, n - m)

    # Resolve exact relative scaling alpha_q = c_q^2 / d_{1,q} between block I_1 and I_2 via gradients
    g_tilde_1 = np.linalg.solve(v_eig, gradients[:, idx1].T)  # (m, P)
    g_tilde_2 = b1_t_pinv @ gradients[:, idx2].T  # (m, P)
    alphas_rel = np.sum(g_tilde_1 * g_tilde_2, axis=1) / np.maximum(np.sum(g_tilde_1 ** 2, axis=1), 1e-24)

    # Assemble full inner direction vectors in original coordinate order
    est_a_unit = np.zeros((n_hidden, n_inputs), dtype=np.float64)
    for q in range(n_hidden):
        vec = np.zeros(n_inputs, dtype=np.float64)
        for pos, orig_idx in enumerate(idx1):
            vec[orig_idx] = v_eig[pos, q]
        for pos, orig_idx in enumerate(idx2):
            vec[orig_idx] = alphas_rel[q] * b1_t[pos, q]
        est_a_unit[q] = _canonicalize_direction(vec)

    # For exp activation, exact signed norm ||a_q|| is also uniquely recoverable from d_q / g_q!
    # For general activations, check whether norms are non-unit via Hessian/gradient ratio (exp)
    # or test canonical +/- signs minimizing value-fit residual.
    est_a = est_a_unit.copy()
    if activation == "exp":
        # Exact ratio d_q(x) / g_q(x) = signed_norm(a_q) for Phi(s) = exp(s)
        a1_u = est_a_unit[:, idx1].T  # (m, m)
        a2_u = est_a_unit[:, idx2].T  # (n-m, m)
        a1_inv = np.linalg.inv(a1_u)
        a2_pinv = np.linalg.pinv(a2_u, rcond=1e-12)
        g_coef = a1_inv @ gradients[k1, idx1]  # sgn * ||a_q|| * w_q * exp(s_q)
        d_mat = a1_inv @ m1 @ a2_pinv.T  # diag(||a_q||^2 * w_q * exp(s_q))
        d_coef = np.diag(d_mat)
        for q in range(n_hidden):
            if abs(float(g_coef[q])) > 1e-12:
                signed_norm = float(d_coef[q] / g_coef[q])
                est_a[q] = signed_norm * est_a_unit[q]
        s_mat = x_probes @ est_a.T  # (P, m)
        phi_design, _, _ = _kan_activation_eval(activation, s_mat)
        est_w, _, _, _ = np.linalg.lstsq(phi_design, values, rcond=None)
    else:
        # Resolve per-node sign ambiguity (exact search for m <= 8, greedy otherwise)
        best_res = float("inf")
        best_a_sol = est_a.copy()
        best_w_sol = np.zeros(n_hidden, dtype=np.float64)
        if n_hidden <= 8:
            for mask in range(1 << n_hidden):
                cand_a = est_a_unit.copy()
                for q in range(n_hidden):
                    if (mask >> q) & 1:
                        cand_a[q] = -cand_a[q]
                s_mat = x_probes @ cand_a.T
                phi_design, _, _ = _kan_activation_eval(activation, s_mat)
                cand_w, _, _, _ = np.linalg.lstsq(phi_design, values, rcond=None)
                res = float(np.linalg.norm(phi_design @ cand_w - values))
                if res < best_res:
                    best_res = res
                    best_a_sol = cand_a
                    best_w_sol = cand_w
        else:
            s_mat = x_probes @ est_a_unit.T
            phi_design, _, _ = _kan_activation_eval(activation, s_mat)
            best_w_sol, _, _, _ = np.linalg.lstsq(phi_design, values, rcond=None)
        est_a = best_a_sol
        est_w = best_w_sol

    # Verify reconstructed KAN function values across all probe points
    pred_vals, pred_grads, _ = _evaluate_shallow_kan_oracle(x_probes, est_a, est_w, activation)
    val_rmse = float(np.sqrt(np.mean((pred_vals - values) ** 2)))
    grad_rmse = float(np.sqrt(np.mean((pred_grads - gradients) ** 2)))
    min_ev_sep = float(np.min(np.diff(ev_sorted))) if n_hidden > 1 else 1.0

    report: dict[str, Any] = {
        "identifiability_status": "UNIQUE_EXACT",
        "n_inputs": n_inputs,
        "n_hidden": n_hidden,
        "activation": activation,
        "sharp_bound_formula": "n >= 2m",
        "identifiability_bound_satisfied": True,
        "hessian_cross_block_rank": n_hidden,
        "hessian_singular_values": _round_vec(sv1, 8),
        "probe_pair_used": [k1, k2],
        "min_eigenvalue_separation": _round_finite(min_ev_sep, 8),
        "function_reconstruction_rmse": _round_finite(val_rmse, 12),
        "gradient_reconstruction_rmse": _round_finite(grad_rmse, 12),
        "recovered_inner_weights": _round_mat(est_a, 10),
        "recovered_outer_weights": _round_vec(est_w, 10),
    }

    if true_a is not None and true_w is not None:
        aligned_a, aligned_w, max_a_err, max_w_err = _match_nodes_greedy_exact(true_a, true_w, est_a, est_w)
        report["aligned_inner_weights"] = _round_mat(aligned_a, 10)
        report["aligned_outer_weights"] = _round_vec(aligned_w, 10)
        report["max_inner_weight_error"] = _round_finite(max_a_err, 12)
        report["max_outer_weight_error"] = _round_finite(max_w_err, 12)
        report["exact_recovery_below_1e8"] = bool(max_a_err < 1e-8 and max_w_err < 1e-8 and val_rmse < 1e-8)

    return report


# ---------------------------------------------------------------------------
# Action 4: Non-Vacuous Deterministic Self-Certification
# ---------------------------------------------------------------------------


def run_self_cert() -> dict[str, Any]:
    """Run deterministic end-to-end verification across all 3 actions + adversarial fail-closed checks."""
    # 1. Curved Riemannian Action-JEPA (geodesic avoidance + anti-flicker + blackout continuity)
    jepa = _plan_riemannian_action_jepa({
        "start": [-2.0, 0.0],
        "goal": [2.0, 0.0],
        "obstacles": [{"center": [0.0, 0.0], "alpha": 70.0, "sigma": 0.65, "radius": 0.65}],
        "num_waypoints": 25,
        "grid_resolution": 21,
        "relax_iters": 90,
        "seed": 2026,
    })
    gp = jepa["geodesic_planner"]
    af = jepa["anti_flicker_filter"]
    bo = jepa["blackout_belief_continuity"]

    # 2. DISCOVER TPR dissector: real compositional bindings vs scrambled random noise
    tpr_real = _dissect_discover_tpr_circuits({"seed": 2026, "benchmark_noise_std": 0.004, "scramble_benchmark": False})
    tpr_noise = _dissect_discover_tpr_circuits({"seed": 2026, "scramble_benchmark": True})

    # 3. Shallow KAN exact reconstruction: exact sharp boundary n=2m (n=6, m=3) vs underdetermined (n=5, m=3)
    kan_exact = _reconstruct_shallow_kan_exact({
        "n_inputs": 6,
        "n_hidden": 3,
        "activation": "exp",
        "seed": 2026,
    })
    kan_poly = _reconstruct_shallow_kan_exact({
        "n_inputs": 6,
        "n_hidden": 3,
        "activation": "poly4",
        "seed": 2027,
    })
    kan_under = _reconstruct_shallow_kan_exact({
        "n_inputs": 5,
        "n_hidden": 3,
        "activation": "exp",
        "seed": 2026,
    })

    # 4. Adversarial fail-closed verification
    adv_nan = dispatch({"action": "plan_riemannian_action_jepa", "params": {"start": [float("nan"), 0.0]}})
    adv_bool = dispatch({"action": "reconstruct_shallow_kan_exact", "params": {"n_inputs": True, "n_hidden": 2}})
    adv_dos = dispatch({"action": "plan_riemannian_action_jepa", "params": {"num_waypoints": 1_000_000}})
    adv_trav = dispatch({
        "action": "dissect_discover_tpr_circuits",
        "params": {"items": [{"../../../etc/passwd": "a"}], "activations": [[1.0, 2.0]]},
    })
    adv_unknown = dispatch({"action": "__nonexistent_action__", "params": {}})

    checks: dict[str, bool] = {
        "geodesic_avoids_obstacle_where_euclidean_penetrates": (
            gp["euclidean_baseline"]["penetrates_obstacle"] is True
            and gp["riemannian_geodesic"]["avoids_obstacle"] is True
            and gp["geodesic_beats_euclidean"] is True
            and gp["energy_reduction_ratio"] > 0.30
        ),
        "anti_flicker_suppresses_spikes_and_preserves_motion": (
            af["num_flicker_frames_detected"] >= 4
            and af["flicker_suppression_ratio"] > 0.70
            and af["motion_preservation_cosine"] > 0.95
        ),
        "blackout_belief_bounded_and_relocks_without_corruption": (
            bo["covariance_bounded_and_spd"] is True
            and bo["blackout_kalman_gain_zero"] is True
            and bo["sensor_relock_verified"] is True
            and bo["zero_belief_corruption"] is True
            and bo["kalman_blackout_max_error"] < 0.25 * bo["naive_blackout_max_error"]
        ),
        "discover_tpr_recovers_compositional_bindings_r2_gt_099": (
            tpr_real["verdict"] == "TPR_COMPOSITIONAL_VERIFIED"
            and tpr_real["r_squared"] > 0.99
            and tpr_real["mean_cosine_similarity"] > 0.99
            and tpr_real["unbinding_recovery_accuracy"] == 1.0
        ),
        "discover_tpr_rejects_scrambled_non_compositional_noise": (
            tpr_noise["verdict"] == "NON_COMPOSITIONAL_OR_NOISE"
            and tpr_noise["r_squared"] < 0.50
        ),
        "shallow_kan_exact_reconstruction_below_1e8_at_sharp_bound": (
            kan_exact["identifiability_status"] == "UNIQUE_EXACT"
            and kan_exact["identifiability_bound_satisfied"] is True
            and kan_exact["hessian_cross_block_rank"] == 3
            and kan_exact["max_inner_weight_error"] < 1e-8
            and kan_exact["max_outer_weight_error"] < 1e-8
            and kan_exact["function_reconstruction_rmse"] < 1e-8
            and kan_poly["identifiability_status"] == "UNIQUE_EXACT"
            and kan_poly["max_inner_weight_error"] < 1e-8
            and kan_poly["max_outer_weight_error"] < 1e-8
        ),
        "shallow_kan_flags_underdetermined_n_lt_2m": (
            kan_under["identifiability_status"] == "UNDERDETERMINED_NONUNIQUE"
            and kan_under["identifiability_bound_satisfied"] is False
            and kan_under["recovered_inner_weights"] is None
        ),
        "fail_closed_adversarial_guards_all_reject": (
            adv_nan["ok"] is False
            and adv_bool["ok"] is False
            and adv_dos["ok"] is False
            and adv_trav["ok"] is False
            and adv_unknown["ok"] is False
        ),
    }

    checks_passed = sum(1 for passed in checks.values() if passed is True)
    checks_total = len(checks)
    all_passed = checks_passed == checks_total and checks_total > 0

    cert_payload: dict[str, Any] = {
        "engine_id": ENGINE_ID,
        "passed": all_passed,
        "all_passed": all_passed,
        "checks_passed": checks_passed,
        "checks_total": checks_total,
        "checks": checks,
        "base_weight_mutation": 0.0,
        "owner_sovereign": True,
        "diagnostics": {
            "geodesic_energy_reduction_ratio": gp["energy_reduction_ratio"],
            "euclidean_min_clearance": gp["euclidean_baseline"]["min_obstacle_clearance"],
            "geodesic_min_clearance": gp["riemannian_geodesic"]["min_obstacle_clearance"],
            "flicker_suppression_ratio": af["flicker_suppression_ratio"],
            "kalman_blackout_max_error": bo["kalman_blackout_max_error"],
            "naive_blackout_max_error": bo["naive_blackout_max_error"],
            "tpr_real_r_squared": tpr_real["r_squared"],
            "tpr_noise_r_squared": tpr_noise["r_squared"],
            "tpr_unbinding_accuracy": tpr_real["unbinding_recovery_accuracy"],
            "kan_exact_inner_err": kan_exact["max_inner_weight_error"],
            "kan_exact_outer_err": kan_exact["max_outer_weight_error"],
            "kan_poly_inner_err": kan_poly["max_inner_weight_error"],
        },
    }
    cert_payload["receipt_sha256"] = _sha256(cert_payload)
    return cert_payload


# ---------------------------------------------------------------------------
# OpenAI Tool Schema & Unified Fail-Closed Dispatcher
# ---------------------------------------------------------------------------

OPENAI_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": ENGINE_ID,
        "description": (
            "Curved-manifold world modeling & exact mechanistic interpretability engine: "
            "(1) plan_riemannian_action_jepa for Riemannian geodesic planning under SPD curvature "
            "obstacles, anti-flicker Huber IRLS filtering, and Kalman blackout belief continuity; "
            "(2) dissect_discover_tpr_circuits for DISCOVER Tensor Product Representation (TPR) "
            "factorization, variance explained, and dual-vector unbinding accuracy; "
            "(3) reconstruct_shallow_kan_exact for shallow KAN n >= 2m identifiability checking "
            "and exact generalized-eigendecomposition weight recovery; (4) self_cert."
        ),
        "parameters": {
            "type": "object",
            "required": ["action", "params"],
            "additionalProperties": False,
            "properties": {
                "action": {"type": "string", "enum": list(_ACTIONS)},
                "params": {
                    "type": "object",
                    "additionalProperties": True,
                    "properties": {
                        "start": {"type": "array", "items": {"type": "number"}},
                        "goal": {"type": "array", "items": {"type": "number"}},
                        "obstacles": {"type": "array", "items": {"type": "object"}},
                        "num_waypoints": {"type": "integer"},
                        "grid_resolution": {"type": "integer"},
                        "relax_iters": {"type": "integer"},
                        "flicker_config": {"type": "object"},
                        "blackout_config": {"type": "object"},
                        "items": {"type": "array", "items": {"type": "object"}},
                        "activations": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}},
                        "filler_dim": {"type": "integer"},
                        "role_dim": {"type": "integer"},
                        "ridge_lambda": {"type": "number"},
                        "als_iters": {"type": "integer"},
                        "benchmark_noise_std": {"type": "number"},
                        "scramble_benchmark": {"type": "boolean"},
                        "n_inputs": {"type": "integer"},
                        "n_hidden": {"type": "integer"},
                        "activation": {"type": "string", "enum": ["exp", "poly4", "softplus", "tanh", "sin"]},
                        "inner_weights": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}},
                        "outer_weights": {"type": "array", "items": {"type": "number"}},
                        "probe_points": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}},
                        "values": {"type": "array", "items": {"type": "number"}},
                        "gradients": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}},
                        "hessians": {
                            "type": "array",
                            "items": {
                                "type": "array",
                                "items": {"type": "array", "items": {"type": "number"}},
                            },
                        },
                        "seed": {"type": "integer"},
                    },
                },
            },
        },
    },
}


def _execute_action(action: str, params: dict[str, Any]) -> dict[str, Any]:
    if action not in _ACTIONS:
        raise ValueError(f"Unknown action {action!r}. Valid actions: {list(_ACTIONS)}")
    if action == "self_cert":
        if params:
            raise ValueError("self_cert takes no parameters")
        return run_self_cert()
    if action == "plan_riemannian_action_jepa":
        return _plan_riemannian_action_jepa(params)
    if action == "dissect_discover_tpr_circuits":
        return _dissect_discover_tpr_circuits(params)
    if action == "reconstruct_shallow_kan_exact":
        return _reconstruct_shallow_kan_exact(params)
    raise ValueError(f"Unhandled action {action!r}")


def dispatch(payload: Any = None, extra_payload: Any = None) -> dict[str, Any]:
    """Unified fail-closed ExoCore dispatcher supporting dict payload or (action, params)."""
    try:
        if payload is None and extra_payload is None:
            action: Any = "self_cert"
            params: Any = {}
        elif isinstance(payload, dict) and extra_payload is None:
            if not payload:
                action = "self_cert"
                params = {}
            else:
                if "action" not in payload:
                    raise ValueError("Missing required 'action' field in payload")
                action = payload["action"]
                if "params" in payload:
                    if set(payload) - {"action", "params"}:
                        raise ValueError("Do not mix flat arguments with 'params'")
                    params = payload["params"]
                else:
                    params = {k: v for k, v in payload.items() if k != "action"}
        else:
            action = payload
            params = {} if extra_payload is None else extra_payload

        if type(action) is not str or type(params) is not dict:
            raise ValueError("Expected an action string and JSON object params")

        _check_no_traversal(action, "action")
        _validate_finite_json(params)
        result = _execute_action(action, params)
        _validate_finite_json(result)
        digest = _sha256(result)
        ok_flag = bool(result.get("all_passed", True)) if action == "self_cert" else True
        return {
            "ok": ok_flag,
            "engine_id": ENGINE_ID,
            "action": action,
            "base_weight_mutation": 0.0,
            "core_diff": 0.0,
            "owner_sovereign": True,
            "hard_override_triggered": False,
            "result": result,
            "result_sha256": digest,
            "receipt_sha256": digest,
        }
    except (ValueError, TypeError, OverflowError, RecursionError, ZeroDivisionError, KeyError, np.linalg.LinAlgError) as exc:
        return {
            "ok": False,
            "engine_id": ENGINE_ID,
            "base_weight_mutation": 0.0,
            "owner_sovereign": True,
            "error": str(exc),
        }


__all__ = [
    "ENGINE_ID",
    "REQUIRES_SCIPY",
    "OPENAI_TOOL_SCHEMA",
    "dispatch",
    "run_self_cert",
]
