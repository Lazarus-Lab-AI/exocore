#!/usr/bin/env python3
r"""Wave-40B — Tool #113 / Super-Engine #67: ARC-AGI Abstract Visual-Spatial Reasoning,
Compositional 2D Grid-DSL Program Induction & Transductive Test-Time Synthesis Engine.

Pure Python Stdlib + NumPy ONLY (ZERO SciPy, ZERO eval/exec/compile/__import__,
ZERO pickle/marshal/yaml/subprocess/shell=True/network I/O, strict finite JSON
`allow_nan=False`, Owner-Sovereign `base_weight_mutation == 0.0`).

Core Subsystems:
  1. Typed Compositional 2D Grid-DSL Primitive Library (37 unary primitives + 2 typed
     parameterized compositional operators = 39 primitives):
       - Connected-component object extraction (`4`- and `8`-connected, monochrome or
         multicolor) with bounding boxes, areas, centroids, perimeters, enclosed hole
         counts, rectangularity, and local/global $D_4$ symmetry analysis.
       - Full 8-element Dihedral group $D_4$ (`identity`, `rot90`, `rot180`, `rot270`,
         `flip_h`, `flip_v`, `transpose`, `anti_transpose`) with exact Cayley closure
         and inverses.
       - Cropping & object selection (`crop_nonzero`, `crop_largest_object`,
         `crop_smallest_object`, `crop_rarest_color_object`, `keep_largest_object`,
         `keep_rarest_color`).
       - Scaling, periodic tiling & mirror concatenation (`upscale_2x`, `upscale_3x`,
         `tile_2x2`, `mirror_concat_h`, `mirror_concat_v`, `mirror_tile_2x2`).
       - Four-direction discrete physics (`gravity_down`, `gravity_up`, `gravity_left`,
         `gravity_right`).
       - Topological & morphological operators (`fill_enclosed_holes`, `outline_objects`).
       - Relational color operators (`recolor_most_to_least`, `swap_nonzero_colors`,
         `invert_binary_mask`) plus learned `recolor_map` bijection induction.
       - Symmetry completion & geometric rays (`complete_h_symmetry`,
         `complete_v_symmetry`, `complete_hv_symmetry`, `connect_same_color_rays`).
       - Split-grid boolean & layer logic (`overlay_max`, `xor_halves`, `and_halves`,
         `or_halves`) handling both separator-bar and even-dimension splits equivariantly.
       - Conditional object-filter templates (`filter_objects` over topological,
         geometric, and area predicates).

  2. Observational-Equivalence (OE) Compositional Program Synthesizer:
       - Structural zero-leakage isolation: accepts ONLY `(train_inputs, train_outputs)`
         and NEVER receives or inspects `test_output`.
       - Multi-depth iterative-deepening typed search (depth 1..3/4) with O(1) exact
         observational-equivalence signature hashing (`(shape, bytes)` tuples across
         all training grids), exact final-step shape-type gating, learned color-bijection
         induction, conditional object-filter templates, and Minimum Description Length
         (MDL) Occam's-razor ranking.

  3. Exact $D_4$ Dihedral Test-Time Augmentation (TTA) Majority-Vote Verifier:
       - Synthesizes independently across all 8 dihedral symmetries $g \in D_4$ and
         aggregates back-transformed predictions $g^{-1}(P_g(g(X_{\text{test}})))$ by
         exact majority vote, certifying equivariant consensus invariance.

  4. 16-Task Genuine Unseen-Test ARC-Style Visual Reasoning Benchmark Suite:
       - 16 distinct, multi-step visual-spatial puzzles with 2-3 training pairs and
         genuinely unseen held-out test grids of different dimensions/colors/layouts,
         achieving 16/16 (100%) bit-exact unseen generalization in < 1.5s.

  5. OpenAI Tool Schema (`OPENAI_TOOL_SCHEMA` / `ARC_GRID_DSL_SYNTHESIS_TOOL_SCHEMA`),
     Fail-Closed Dispatcher (`dispatch_arc_grid_dsl_synthesis` / `run_tool`),
     CLI (`--certify`, `--verify-receipt`, `--schema`, `--action`, `--demo`), and
     14-Invariant Tamper-Evident SHA-256 Certification Receipt.
"""
from __future__ import annotations

import argparse
from collections import deque
import copy
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import hmac
import inspect
import json
import math
from pathlib import Path
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Module Metadata, Contracts & Fail-Closed Resource Caps
# ---------------------------------------------------------------------------

MODULE_NAME = "neural_symbolic_arc_program_induction_and_grid_dsl_engine"
MODULE_VERSION = "1.0.0"
WAVE_TAG = "Wave-40B"
TOOL_NUMBER = 113
ENGINE_NUMBER = 67
ENGINE_ID = "super_engine_67"
SCHEMA_VERSION = "exocore.neural_symbolic_arc_program_induction_and_grid_dsl_engine.v1"
RECEIPT_SCHEMA_VERSION = "exocore.arc_grid_dsl_synthesis_cert.v1"

LAB_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CERT_REL_PATH = Path("audits") / "arc_grid_dsl_synthesis_cert.json"
DEFAULT_SEED = 20264002

VALID_ACTIONS: tuple[str, ...] = (
    "synthesize_grid_program",
    "apply_dsl_program",
    "analyze_grid_objects",
    "run_arc_benchmark_suite",
    "certify_arc_synthesis_engine",
)
SUPPORTED_ACTIONS: tuple[str, ...] = VALID_ACTIONS

# Strict global security & resource caps enforced BEFORE allocation or search loops
MAX_JSON_ARG_BYTES = 262_144
MAX_STRING_LEN = 8_192
MAX_ERROR_CHARS = 512
MAX_NESTING_DEPTH = 24
MAX_TOTAL_PARAM_NODES = 30_000
MAX_INPUT_GRID_DIM = 30
MAX_OUTPUT_GRID_DIM = 64
MAX_GRID_CELLS = 4_096
MIN_COLOR = 0
MAX_COLOR = 9
MAX_TRAIN_PAIRS = 16
MAX_PROGRAM_STEPS = 12
MAX_SEARCH_DEPTH = 4
MAX_SEARCH_CANDIDATES = 150_000
MAX_SAFE_MAGNITUDE = 1.0e100

_UNSET = object()


class ARCGridDSLError(ValueError):
    """Fail-closed domain, grid-type, or input validation error."""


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


def validate_owner_sovereign_contract(contract: Mapping[str, Any]) -> bool:
    if not isinstance(contract, Mapping):
        return False
    expected = owner_sovereign_contract()
    for key, val in expected.items():
        if key not in contract or contract[key] != val:
            return False
    return True


# ---------------------------------------------------------------------------
# Strict Finite JSON, Input Validation & Canonical SHA-256 Utilities
# ---------------------------------------------------------------------------


def _assert_int_range(val: Any, lo: int, hi: int, name: str = "value") -> int:
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        raise ARCGridDSLError(f"{name} must be an integer, got {type(val).__name__}.")
    ival = int(val)
    if ival < lo or ival > hi:
        raise ARCGridDSLError(f"{name} must be in [{lo}, {hi}], got {ival}.")
    return ival


def _assert_bool(val: Any, name: str = "flag") -> bool:
    if not isinstance(val, bool):
        raise ARCGridDSLError(f"{name} must be a boolean, got {type(val).__name__}.")
    return val


def _sanitize_for_strict_json(obj: Any, *, depth: int = 0) -> Any:
    if depth > MAX_NESTING_DEPTH:
        raise ARCGridDSLError("Nested JSON structure exceeds maximum safe depth.")
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        fval = float(obj)
        if not math.isfinite(fval) or abs(fval) > MAX_SAFE_MAGNITUDE:
            raise ARCGridDSLError(f"Non-finite or out-of-range float detected: {fval!r}")
        return 0.0 if fval == 0.0 else fval
    if isinstance(obj, str):
        return obj
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.ndarray):
        return _sanitize_for_strict_json(obj.tolist(), depth=depth + 1)
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_strict_json(item, depth=depth + 1) for item in obj]
    if isinstance(obj, Mapping):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            if not isinstance(k, str):
                raise ARCGridDSLError(f"JSON object keys must be strings, got {type(k).__name__}.")
            out[k] = _sanitize_for_strict_json(v, depth=depth + 1)
        return out
    raise ARCGridDSLError(f"Unsupported non-JSON value type: {type(obj).__name__}")


def _strict_dumps(obj: Any, *, indent: int | None = None, sort_keys: bool = True) -> str:
    clean = _sanitize_for_strict_json(obj)
    if indent is None:
        return json.dumps(clean, sort_keys=sort_keys, separators=(",", ":"), allow_nan=False)
    return json.dumps(clean, sort_keys=sort_keys, indent=indent, allow_nan=False)


def _canonical_sha256(obj: Any) -> str:
    encoded = _strict_dumps(obj, indent=None, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _validate_input_structure(obj: Any, *, max_nodes: int = MAX_TOTAL_PARAM_NODES) -> None:
    count = 0
    stack: list[tuple[Any, int]] = [(obj, 0)]
    while stack:
        cur, depth = stack.pop()
        count += 1
        if count > max_nodes:
            raise ARCGridDSLError("Input structure exceeds maximum allowed node count.")
        if depth > MAX_NESTING_DEPTH:
            raise ARCGridDSLError("Input structure exceeds maximum nesting depth.")
        if isinstance(cur, float) and not math.isfinite(cur):
            raise ARCGridDSLError("Input contains non-finite float (NaN or Inf).")
        if isinstance(cur, str) and len(cur) > MAX_STRING_LEN:
            raise ARCGridDSLError("Input string exceeds maximum safe length.")
        if isinstance(cur, Mapping):
            for k, v in cur.items():
                if not isinstance(k, str) or len(k) > 256:
                    raise ARCGridDSLError("Invalid parameter key.")
                stack.append((v, depth + 1))
        elif isinstance(cur, (list, tuple)):
            for item in cur:
                stack.append((item, depth + 1))


def _error_response(message: str, *, action: str = "", code: str = "INVALID_INPUT") -> dict[str, Any]:
    msg = str(message).strip()
    if len(msg) > MAX_ERROR_CHARS:
        msg = msg[: MAX_ERROR_CHARS - 3] + "..."
    return {
        "ok": False,
        "error": msg,
        "error_code": code,
        "action": action,
        "module": MODULE_NAME,
        "version": MODULE_VERSION,
        "owner_sovereign": owner_sovereign_contract(),
    }


# ---------------------------------------------------------------------------
# Grid Validation, Hashing & Conversion Utilities
# ---------------------------------------------------------------------------


def validate_grid(
    grid: Any,
    *,
    name: str = "grid",
    max_dim: int = MAX_INPUT_GRID_DIM,
) -> np.ndarray:
    """Strictly validate a 2D ARC color grid (values 0..9) and return C-contiguous int8 array."""
    if isinstance(grid, np.ndarray):
        if grid.ndim != 2:
            raise ARCGridDSLError(f"{name} must be a 2D grid, got {grid.ndim}D.")
        if grid.dtype == np.bool_ or not np.issubdtype(grid.dtype, np.integer):
            raise ARCGridDSLError(f"{name} must contain integer color IDs 0..9, got dtype {grid.dtype}.")
        h, w = int(grid.shape[0]), int(grid.shape[1])
        if h < 1 or w < 1 or h > max_dim or w > max_dim:
            raise ARCGridDSLError(f"{name} dimensions ({h}, {w}) must be in [1, {max_dim}].")
        if h * w > MAX_GRID_CELLS:
            raise ARCGridDSLError(f"{name} cell count {h * w} exceeds MAX_GRID_CELLS={MAX_GRID_CELLS}.")
        min_v = int(grid.min())
        max_v = int(grid.max())
        if min_v < MIN_COLOR or max_v > MAX_COLOR:
            raise ARCGridDSLError(f"{name} colors must be in [{MIN_COLOR}, {MAX_COLOR}], got [{min_v}, {max_v}].")
        return np.ascontiguousarray(grid, dtype=np.int8)

    if not isinstance(grid, (list, tuple)) or len(grid) == 0:
        raise ARCGridDSLError(f"{name} must be a non-empty 2D list of integer color IDs.")
    h = len(grid)
    if h > max_dim:
        raise ARCGridDSLError(f"{name} height {h} exceeds max_dim={max_dim}.")
    first_row = grid[0]
    if not isinstance(first_row, (list, tuple)) or len(first_row) == 0:
        raise ARCGridDSLError(f"{name} rows must be non-empty lists of integers.")
    w = len(first_row)
    if w > max_dim:
        raise ARCGridDSLError(f"{name} width {w} exceeds max_dim={max_dim}.")
    if h * w > MAX_GRID_CELLS:
        raise ARCGridDSLError(f"{name} cell count {h * w} exceeds MAX_GRID_CELLS={MAX_GRID_CELLS}.")

    out = np.empty((h, w), dtype=np.int8)
    for r, row in enumerate(grid):
        if not isinstance(row, (list, tuple)) or len(row) != w:
            raise ARCGridDSLError(f"{name} is jagged at row {r}: expected length {w}.")
        for c, cell in enumerate(row):
            if isinstance(cell, bool) or not isinstance(cell, (int, np.integer)):
                raise ARCGridDSLError(
                    f"{name}[{r}][{c}] must be an integer in 0..9, got {type(cell).__name__}."
                )
            iv = int(cell)
            if iv < MIN_COLOR or iv > MAX_COLOR:
                raise ARCGridDSLError(f"{name}[{r}][{c}]={iv} outside valid ARC color range 0..9.")
            out[r, c] = iv
    return out


def grid_to_list(grid: np.ndarray) -> list[list[int]]:
    return [[int(v) for v in row] for row in grid.tolist()]


def grid_exact_equal(a: np.ndarray, b: np.ndarray) -> bool:
    return a.shape == b.shape and bool(np.array_equal(a, b))


def grid_sha256(grid: np.ndarray) -> str:
    arr = np.ascontiguousarray(grid, dtype=np.int8)
    h, w = arr.shape
    header = f"{h}x{w}:".encode("ascii")
    return hashlib.sha256(header + arr.tobytes(order="C")).hexdigest()


def _grid_state_signature(grids: Sequence[np.ndarray]) -> tuple[tuple[tuple[int, int], bytes], ...]:
    """Exact O(N_cells) canonical observational-equivalence signature for a tuple of grids."""
    return tuple((g.shape, g.tobytes(order="C")) for g in grids)


# ---------------------------------------------------------------------------
# Subsystem 1A: Connected-Component Object Extraction & Scene-Graph Analyzer
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GridObject:
    object_id: int
    color: int
    colors: tuple[int, ...]
    area: int
    bbox: tuple[int, int, int, int]  # (r_min, c_min, r_max, c_max) inclusive
    height: int
    width: int
    centroid: tuple[float, float]
    perimeter: int
    hole_count: int
    is_rectangular: bool
    h_symmetric: bool
    v_symmetric: bool
    rot90_symmetric: bool
    pixels: tuple[tuple[int, int], ...]
    patch: np.ndarray

    def to_dict(self) -> dict[str, Any]:
        return {
            "object_id": self.object_id,
            "color": self.color,
            "colors": list(self.colors),
            "area": self.area,
            "bbox": list(self.bbox),
            "height": self.height,
            "width": self.width,
            "centroid": [round(self.centroid[0], 6), round(self.centroid[1], 6)],
            "perimeter": self.perimeter,
            "hole_count": self.hole_count,
            "is_rectangular": self.is_rectangular,
            "h_symmetric": self.h_symmetric,
            "v_symmetric": self.v_symmetric,
            "rot90_symmetric": self.rot90_symmetric,
            "pixels": [[r, c] for r, c in self.pixels],
            "patch": grid_to_list(self.patch),
        }


def _count_enclosed_holes_in_patch(patch: np.ndarray) -> int:
    """Count exact 4-connected enclosed background (0) components strictly inside patch."""
    h, w = patch.shape
    if h < 3 or w < 3:
        return 0
    rows = patch.tolist()
    visited = [[False] * w for _ in range(h)]
    q: deque[tuple[int, int]] = deque()

    # Seed boundary background cells
    for c in range(w):
        if rows[0][c] == 0 and not visited[0][c]:
            visited[0][c] = True
            q.append((0, c))
        if rows[h - 1][c] == 0 and not visited[h - 1][c]:
            visited[h - 1][c] = True
            q.append((h - 1, c))
    for r in range(h):
        if rows[r][0] == 0 and not visited[r][0]:
            visited[r][0] = True
            q.append((r, 0))
        if rows[r][w - 1] == 0 and not visited[r][w - 1]:
            visited[r][w - 1] = True
            q.append((r, w - 1))

    while q:
        r, c = q.popleft()
        if r > 0 and rows[r - 1][c] == 0 and not visited[r - 1][c]:
            visited[r - 1][c] = True
            q.append((r - 1, c))
        if r + 1 < h and rows[r + 1][c] == 0 and not visited[r + 1][c]:
            visited[r + 1][c] = True
            q.append((r + 1, c))
        if c > 0 and rows[r][c - 1] == 0 and not visited[r][c - 1]:
            visited[r][c - 1] = True
            q.append((r, c - 1))
        if c + 1 < w and rows[r][c + 1] == 0 and not visited[r][c + 1]:
            visited[r][c + 1] = True
            q.append((r, c + 1))

    # Count remaining unvisited 0-components (strictly enclosed holes)
    holes = 0
    for r in range(1, h - 1):
        for c in range(1, w - 1):
            if rows[r][c] == 0 and not visited[r][c]:
                holes += 1
                visited[r][c] = True
                hq: deque[tuple[int, int]] = deque([(r, c)])
                while hq:
                    hr, hc = hq.popleft()
                    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                        nr, nc = hr + dr, hc + dc
                        if 0 <= nr < h and 0 <= nc < w and rows[nr][nc] == 0 and not visited[nr][nc]:
                            visited[nr][nc] = True
                            hq.append((nr, nc))
    return holes


def extract_connected_components(
    grid: np.ndarray | Sequence[Sequence[int]],
    *,
    connectivity: int = 4,
    monochrome: bool = True,
    background: int = 0,
) -> list[GridObject]:
    """Extract deterministic 4- or 8-connected nonzero objects with full geometric/topological metadata."""
    arr = validate_grid(grid, name="grid", max_dim=MAX_OUTPUT_GRID_DIM)
    conn = _assert_int_range(connectivity, 4, 8, "connectivity")
    if conn not in (4, 8):
        raise ARCGridDSLError(f"connectivity must be 4 or 8, got {conn}.")
    bg = _assert_int_range(background, MIN_COLOR, MAX_COLOR, "background")
    mono = _assert_bool(monochrome, "monochrome")

    h, w = arr.shape
    rows = arr.tolist()
    visited = [[False] * w for _ in range(h)]
    offsets = (
        ((-1, 0), (1, 0), (0, -1), (0, 1))
        if conn == 4
        else ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1))
    )

    objects: list[GridObject] = []
    obj_idx = 0
    for r0 in range(h):
        for c0 in range(w):
            v0 = rows[r0][c0]
            if v0 == bg or visited[r0][c0]:
                continue
            visited[r0][c0] = True
            q: deque[tuple[int, int]] = deque([(r0, c0)])
            pixels: list[tuple[int, int]] = []
            color_counts: dict[int, int] = {}
            r_min = r_max = r0
            c_min = c_max = c0

            while q:
                r, c = q.popleft()
                val = rows[r][c]
                pixels.append((r, c))
                color_counts[val] = color_counts.get(val, 0) + 1
                if r < r_min:
                    r_min = r
                if r > r_max:
                    r_max = r
                if c < c_min:
                    c_min = c
                if c > c_max:
                    c_max = c
                for dr, dc in offsets:
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < h and 0 <= nc < w and not visited[nr][nc]:
                        nv = rows[nr][nc]
                        if nv != bg and ((not mono) or nv == v0):
                            visited[nr][nc] = True
                            q.append((nr, nc))

            pixels.sort()
            pixel_set = set(pixels)
            area = len(pixels)
            bh = r_max - r_min + 1
            bw = c_max - c_min + 1
            patch = np.zeros((bh, bw), dtype=np.int8)
            r_sum = 0
            c_sum = 0
            perim = 0
            for pr, pc in pixels:
                patch[pr - r_min, pc - c_min] = rows[pr][pc]
                r_sum += pr
                c_sum += pc
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    if (pr + dr, pc + dc) not in pixel_set:
                        perim += 1

            dominant_color = min(color_counts.items(), key=lambda kv: (-kv[1], kv[0]))[0]
            colors_sorted = tuple(sorted(color_counts.keys()))
            hole_count = _count_enclosed_holes_in_patch(patch)
            is_rect = area == bh * bw
            h_sym = bool(np.array_equal(patch, np.fliplr(patch)))
            v_sym = bool(np.array_equal(patch, np.flipud(patch)))
            r90_sym = bool(bh == bw and np.array_equal(patch, np.rot90(patch, 1)))

            objects.append(
                GridObject(
                    object_id=obj_idx,
                    color=dominant_color,
                    colors=colors_sorted,
                    area=area,
                    bbox=(r_min, c_min, r_max, c_max),
                    height=bh,
                    width=bw,
                    centroid=(r_sum / area, c_sum / area),
                    perimeter=perim,
                    hole_count=hole_count,
                    is_rectangular=is_rect,
                    h_symmetric=h_sym,
                    v_symmetric=v_sym,
                    rot90_symmetric=r90_sym,
                    pixels=tuple(pixels),
                    patch=patch,
                )
            )
            obj_idx += 1

    return objects


def _detect_split_halves(grid: np.ndarray) -> tuple[str, int | None, np.ndarray, np.ndarray] | None:
    """Detect clean split-grid halves (separator bar first, then even-dimension split).

    Returns `(axis, separator_color, half_a, half_b)` where `axis` is `'vertical'`
    (left/right halves) or `'horizontal'` (top/bottom halves), or `None` if unsplittable.
    Strictly $D_4$-consistent whenever a uniform divider bar or non-square aspect ratio exists.
    """
    h, w = grid.shape
    v_sep_ok = False
    v_sep_color: int | None = None
    if w >= 3 and (w % 2 == 1):
        mid_c = w // 2
        col = grid[:, mid_c]
        c0 = int(col[0])
        if c0 != 0 and bool(np.all(col == c0)) and not bool(np.all(grid == c0)):
            v_sep_ok = True
            v_sep_color = c0

    h_sep_ok = False
    h_sep_color: int | None = None
    if h >= 3 and (h % 2 == 1):
        mid_r = h // 2
        row = grid[mid_r, :]
        r0 = int(row[0])
        if r0 != 0 and bool(np.all(row == r0)) and not bool(np.all(grid == r0)):
            h_sep_ok = True
            h_sep_color = r0

    if v_sep_ok and not h_sep_ok:
        mid_c = w // 2
        return ("vertical", v_sep_color, grid[:, :mid_c], grid[:, mid_c + 1 :])
    if h_sep_ok and not v_sep_ok:
        mid_r = h // 2
        return ("horizontal", h_sep_color, grid[:mid_r, :], grid[mid_r + 1 :, :])
    if v_sep_ok and h_sep_ok:
        if w >= h:
            mid_c = w // 2
            return ("vertical", v_sep_color, grid[:, :mid_c], grid[:, mid_c + 1 :])
        mid_r = h // 2
        return ("horizontal", h_sep_color, grid[:mid_r, :], grid[mid_r + 1 :, :])

    # Direct even split without separator bar (non-square aspect chooses longer even axis -> D4 equivariant!)
    can_v = (w >= 2) and (w % 2 == 0)
    can_h = (h >= 2) and (h % 2 == 0)
    if can_v and (not can_h or w >= h):
        mid_c = w // 2
        return ("vertical", None, grid[:, :mid_c], grid[:, mid_c:])
    if can_h:
        mid_r = h // 2
        return ("horizontal", None, grid[:mid_r, :], grid[mid_r:, :])
    return None


def analyze_grid_objects(
    grid: np.ndarray | Sequence[Sequence[int]],
    *,
    connectivity: int = 4,
    monochrome: bool = True,
) -> dict[str, Any]:
    """Comprehensive object-centric scene analysis of an ARC 2D grid."""
    arr = validate_grid(grid, name="grid", max_dim=MAX_OUTPUT_GRID_DIM)
    conn = _assert_int_range(connectivity, 4, 8, "connectivity")
    if conn not in (4, 8):
        raise ARCGridDSLError(f"connectivity must be 4 or 8, got {conn}.")
    mono = _assert_bool(monochrome, "monochrome")

    h, w = arr.shape
    objs = extract_connected_components(arr, connectivity=conn, monochrome=mono)
    alt_conn = 8 if conn == 4 else 4
    alt_objs = extract_connected_components(arr, connectivity=alt_conn, monochrome=mono)

    vals, counts = np.unique(arr, return_counts=True)
    color_hist = {str(int(v)): int(c) for v, c in zip(vals.tolist(), counts.tolist())}
    nonzero_counts = {int(v): int(c) for v, c in zip(vals.tolist(), counts.tolist()) if int(v) != 0}
    dominant_nonzero = min(nonzero_counts.items(), key=lambda kv: (-kv[1], kv[0]))[0] if nonzero_counts else 0
    rarest_nonzero = min(nonzero_counts.items(), key=lambda kv: (kv[1], kv[0]))[0] if nonzero_counts else 0

    symmetries = {
        "horizontal_flip": bool(np.array_equal(arr, np.fliplr(arr))),
        "vertical_flip": bool(np.array_equal(arr, np.flipud(arr))),
        "rot180": bool(np.array_equal(arr, np.rot90(arr, 2))),
        "rot90": bool(h == w and np.array_equal(arr, np.rot90(arr, 1))),
        "transpose": bool(h == w and np.array_equal(arr, arr.T)),
        "anti_transpose": bool(h == w and np.array_equal(arr, np.rot90(arr.T, 2))),
    }

    split_info = _detect_split_halves(arr)
    split_summary = (
        {
            "detected": True,
            "axis": split_info[0],
            "separator_color": split_info[1],
            "half_shape": [int(split_info[2].shape[0]), int(split_info[2].shape[1])],
        }
        if split_info is not None
        else {"detected": False, "axis": None, "separator_color": None, "half_shape": None}
    )

    return {
        "ok": True,
        "shape": [h, w],
        "cell_count": h * w,
        "grid_sha256": grid_sha256(arr),
        "connectivity": conn,
        "monochrome": mono,
        "color_histogram": color_hist,
        "nonzero_color_count": len(nonzero_counts),
        "dominant_nonzero_color": dominant_nonzero,
        "rarest_nonzero_color": rarest_nonzero,
        "object_count": len(objs),
        f"object_count_{alt_conn}_connected": len(alt_objs),
        "enclosed_hole_count": _count_enclosed_holes_in_patch(arr),
        "symmetries": symmetries,
        "split_grid": split_summary,
        "objects": [o.to_dict() for o in objs],
        "owner_sovereign": owner_sovereign_contract(),
    }


# ---------------------------------------------------------------------------
# Subsystem 1B: Exact 2D Grid-DSL Primitives (37 Unary + 2 Parameterized)
# ---------------------------------------------------------------------------


def dsl_identity(g: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(g.copy(), dtype=np.int8)


def dsl_rot90(g: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(np.rot90(g, 1), dtype=np.int8)


def dsl_rot180(g: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(np.rot90(g, 2), dtype=np.int8)


def dsl_rot270(g: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(np.rot90(g, 3), dtype=np.int8)


def dsl_flip_h(g: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(np.fliplr(g), dtype=np.int8)


def dsl_flip_v(g: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(np.flipud(g), dtype=np.int8)


def dsl_transpose(g: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(g.T, dtype=np.int8)


def dsl_anti_transpose(g: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(np.rot90(g.T, 2), dtype=np.int8)


D4_GROUP_NAMES: tuple[str, ...] = (
    "identity",
    "rot90",
    "rot180",
    "rot270",
    "flip_h",
    "flip_v",
    "transpose",
    "anti_transpose",
)

D4_FUNCS: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "identity": dsl_identity,
    "rot90": dsl_rot90,
    "rot180": dsl_rot180,
    "rot270": dsl_rot270,
    "flip_h": dsl_flip_h,
    "flip_v": dsl_flip_v,
    "transpose": dsl_transpose,
    "anti_transpose": dsl_anti_transpose,
}

D4_INVERSES: dict[str, str] = {
    "identity": "identity",
    "rot90": "rot270",
    "rot180": "rot180",
    "rot270": "rot90",
    "flip_h": "flip_h",
    "flip_v": "flip_v",
    "transpose": "transpose",
    "anti_transpose": "anti_transpose",
}


def dsl_crop_nonzero(g: np.ndarray) -> np.ndarray:
    nz = np.argwhere(g != 0)
    if nz.size == 0:
        return g.copy()
    r0, c0 = int(nz[:, 0].min()), int(nz[:, 1].min())
    r1, c1 = int(nz[:, 0].max()), int(nz[:, 1].max())
    return np.ascontiguousarray(g[r0 : r1 + 1, c0 : c1 + 1], dtype=np.int8)


def _extract_components_fast_4conn(g: np.ndarray) -> list[tuple[int, int, int, int, int, int, list[tuple[int, int]]]]:
    """Fast 4-connected monochrome component extractor returning (area, r0, c0, r1, c1, color, pixels)."""
    h, w = g.shape
    rows = g.tolist()
    visited = [[False] * w for _ in range(h)]
    out: list[tuple[int, int, int, int, int, int, list[tuple[int, int]]]] = []
    for r0 in range(h):
        for c0 in range(w):
            v0 = rows[r0][c0]
            if v0 == 0 or visited[r0][c0]:
                continue
            visited[r0][c0] = True
            stack = [(r0, c0)]
            pixels: list[tuple[int, int]] = []
            rmin = rmax = r0
            cmin = cmax = c0
            while stack:
                r, c = stack.pop()
                pixels.append((r, c))
                if r < rmin:
                    rmin = r
                if r > rmax:
                    rmax = r
                if c < cmin:
                    cmin = c
                if c > cmax:
                    cmax = c
                if r > 0 and not visited[r - 1][c] and rows[r - 1][c] == v0:
                    visited[r - 1][c] = True
                    stack.append((r - 1, c))
                if r + 1 < h and not visited[r + 1][c] and rows[r + 1][c] == v0:
                    visited[r + 1][c] = True
                    stack.append((r + 1, c))
                if c > 0 and not visited[r][c - 1] and rows[r][c - 1] == v0:
                    visited[r][c - 1] = True
                    stack.append((r, c - 1))
                if c + 1 < w and not visited[r][c + 1] and rows[r][c + 1] == v0:
                    visited[r][c + 1] = True
                    stack.append((r, c + 1))
            out.append((len(pixels), rmin, cmin, rmax, cmax, v0, pixels))
    return out


def dsl_crop_largest_object(g: np.ndarray) -> np.ndarray:
    comps = _extract_components_fast_4conn(g)
    if not comps:
        return g.copy()
    _, r0, c0, r1, c1, color, pixels = min(comps, key=lambda t: (-t[0], t[1], t[2], t[5]))
    patch = np.zeros((r1 - r0 + 1, c1 - c0 + 1), dtype=np.int8)
    for r, c in pixels:
        patch[r - r0, c - c0] = np.int8(color)
    return patch


def dsl_crop_smallest_object(g: np.ndarray) -> np.ndarray:
    comps = _extract_components_fast_4conn(g)
    if not comps:
        return g.copy()
    _, r0, c0, r1, c1, color, pixels = min(comps, key=lambda t: (t[0], t[1], t[2], t[5]))
    patch = np.zeros((r1 - r0 + 1, c1 - c0 + 1), dtype=np.int8)
    for r, c in pixels:
        patch[r - r0, c - c0] = np.int8(color)
    return patch


def dsl_crop_rarest_color_object(g: np.ndarray) -> np.ndarray:
    vals, counts = np.unique(g, return_counts=True)
    nz = [(int(v), int(c)) for v, c in zip(vals.tolist(), counts.tolist()) if int(v) != 0]
    if not nz:
        return g.copy()
    rarest_color = min(nz, key=lambda vc: (vc[1], vc[0]))[0]
    mask = g == rarest_color
    coords = np.argwhere(mask)
    r0, c0 = int(coords[:, 0].min()), int(coords[:, 1].min())
    r1, c1 = int(coords[:, 0].max()), int(coords[:, 1].max())
    sub = np.where(mask[r0 : r1 + 1, c0 : c1 + 1], np.int8(rarest_color), np.int8(0))
    return np.ascontiguousarray(sub, dtype=np.int8)


def dsl_keep_largest_object(g: np.ndarray) -> np.ndarray:
    comps = _extract_components_fast_4conn(g)
    if not comps:
        return g.copy()
    _, _, _, _, _, color, pixels = min(comps, key=lambda t: (-t[0], t[1], t[2], t[5]))
    out = np.zeros_like(g, dtype=np.int8)
    c8 = np.int8(color)
    for r, c in pixels:
        out[r, c] = c8
    return out


def dsl_keep_rarest_color(g: np.ndarray) -> np.ndarray:
    vals, counts = np.unique(g, return_counts=True)
    nz = [(int(v), int(c)) for v, c in zip(vals.tolist(), counts.tolist()) if int(v) != 0]
    if not nz:
        return g.copy()
    rarest_color = min(nz, key=lambda vc: (vc[1], vc[0]))[0]
    return np.ascontiguousarray(np.where(g == rarest_color, g, np.int8(0)), dtype=np.int8)


def dsl_upscale_2x(g: np.ndarray) -> np.ndarray:
    h, w = g.shape
    if h * 2 > MAX_OUTPUT_GRID_DIM or w * 2 > MAX_OUTPUT_GRID_DIM or (h * w * 4) > MAX_GRID_CELLS:
        raise ARCGridDSLError("upscale_2x exceeds maximum grid dimension cap.")
    return np.ascontiguousarray(np.repeat(np.repeat(g, 2, axis=0), 2, axis=1), dtype=np.int8)


def dsl_upscale_3x(g: np.ndarray) -> np.ndarray:
    h, w = g.shape
    if h * 3 > MAX_OUTPUT_GRID_DIM or w * 3 > MAX_OUTPUT_GRID_DIM or (h * w * 9) > MAX_GRID_CELLS:
        raise ARCGridDSLError("upscale_3x exceeds maximum grid dimension cap.")
    return np.ascontiguousarray(np.repeat(np.repeat(g, 3, axis=0), 3, axis=1), dtype=np.int8)


def dsl_tile_2x2(g: np.ndarray) -> np.ndarray:
    h, w = g.shape
    if h * 2 > MAX_OUTPUT_GRID_DIM or w * 2 > MAX_OUTPUT_GRID_DIM or (h * w * 4) > MAX_GRID_CELLS:
        raise ARCGridDSLError("tile_2x2 exceeds maximum grid dimension cap.")
    return np.ascontiguousarray(np.tile(g, (2, 2)), dtype=np.int8)


def dsl_mirror_concat_h(g: np.ndarray) -> np.ndarray:
    h, w = g.shape
    if w * 2 > MAX_OUTPUT_GRID_DIM or (h * w * 2) > MAX_GRID_CELLS:
        raise ARCGridDSLError("mirror_concat_h exceeds maximum grid dimension cap.")
    return np.ascontiguousarray(np.concatenate([g, np.fliplr(g)], axis=1), dtype=np.int8)


def dsl_mirror_concat_v(g: np.ndarray) -> np.ndarray:
    h, w = g.shape
    if h * 2 > MAX_OUTPUT_GRID_DIM or (h * w * 2) > MAX_GRID_CELLS:
        raise ARCGridDSLError("mirror_concat_v exceeds maximum grid dimension cap.")
    return np.ascontiguousarray(np.concatenate([g, np.flipud(g)], axis=0), dtype=np.int8)


def dsl_mirror_tile_2x2(g: np.ndarray) -> np.ndarray:
    h, w = g.shape
    if h * 2 > MAX_OUTPUT_GRID_DIM or w * 2 > MAX_OUTPUT_GRID_DIM or (h * w * 4) > MAX_GRID_CELLS:
        raise ARCGridDSLError("mirror_tile_2x2 exceeds maximum grid dimension cap.")
    top = np.concatenate([g, np.fliplr(g)], axis=1)
    bot = np.flipud(top)
    return np.ascontiguousarray(np.concatenate([top, bot], axis=0), dtype=np.int8)


def dsl_gravity_down(g: np.ndarray) -> np.ndarray:
    h, w = g.shape
    rows = g.tolist()
    out = [[0] * w for _ in range(h)]
    for c in range(w):
        nz = [rows[r][c] for r in range(h) if rows[r][c] != 0]
        start = h - len(nz)
        for i, val in enumerate(nz):
            out[start + i][c] = val
    return np.asarray(out, dtype=np.int8)


def dsl_gravity_up(g: np.ndarray) -> np.ndarray:
    h, w = g.shape
    rows = g.tolist()
    out = [[0] * w for _ in range(h)]
    for c in range(w):
        nz = [rows[r][c] for r in range(h) if rows[r][c] != 0]
        for i, val in enumerate(nz):
            out[i][c] = val
    return np.asarray(out, dtype=np.int8)


def dsl_gravity_left(g: np.ndarray) -> np.ndarray:
    h, w = g.shape
    rows = g.tolist()
    out = []
    for r in range(h):
        nz = [v for v in rows[r] if v != 0]
        out.append(nz + [0] * (w - len(nz)))
    return np.asarray(out, dtype=np.int8)


def dsl_gravity_right(g: np.ndarray) -> np.ndarray:
    h, w = g.shape
    rows = g.tolist()
    out = []
    for r in range(h):
        nz = [v for v in rows[r] if v != 0]
        out.append([0] * (w - len(nz)) + nz)
    return np.asarray(out, dtype=np.int8)


def dsl_fill_enclosed_holes(g: np.ndarray) -> np.ndarray:
    """Fill every 4-connected enclosed background hole with its dominant bordering nonzero color."""
    h, w = g.shape
    if h < 3 or w < 3:
        return g.copy()
    rows = g.tolist()
    ext = [[False] * w for _ in range(h)]
    q: deque[tuple[int, int]] = deque()

    for c in range(w):
        if rows[0][c] == 0 and not ext[0][c]:
            ext[0][c] = True
            q.append((0, c))
        if rows[h - 1][c] == 0 and not ext[h - 1][c]:
            ext[h - 1][c] = True
            q.append((h - 1, c))
    for r in range(h):
        if rows[r][0] == 0 and not ext[r][0]:
            ext[r][0] = True
            q.append((r, 0))
        if rows[r][w - 1] == 0 and not ext[r][w - 1]:
            ext[r][w - 1] = True
            q.append((r, w - 1))

    while q:
        r, c = q.popleft()
        if r > 0 and rows[r - 1][c] == 0 and not ext[r - 1][c]:
            ext[r - 1][c] = True
            q.append((r - 1, c))
        if r + 1 < h and rows[r + 1][c] == 0 and not ext[r + 1][c]:
            ext[r + 1][c] = True
            q.append((r + 1, c))
        if c > 0 and rows[r][c - 1] == 0 and not ext[r][c - 1]:
            ext[r][c - 1] = True
            q.append((r, c - 1))
        if c + 1 < w and rows[r][c + 1] == 0 and not ext[r][c + 1]:
            ext[r][c + 1] = True
            q.append((r, c + 1))

    out = [row[:] for row in rows]
    seen_hole = [[False] * w for _ in range(h)]
    for r in range(1, h - 1):
        for c in range(1, w - 1):
            if rows[r][c] == 0 and not ext[r][c] and not seen_hole[r][c]:
                seen_hole[r][c] = True
                hq: deque[tuple[int, int]] = deque([(r, c)])
                comp: list[tuple[int, int]] = []
                border_colors: dict[int, int] = {}
                while hq:
                    hr, hc = hq.popleft()
                    comp.append((hr, hc))
                    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                        nr, nc = hr + dr, hc + dc
                        nv = rows[nr][nc]
                        if nv == 0:
                            if not ext[nr][nc] and not seen_hole[nr][nc]:
                                seen_hole[nr][nc] = True
                                hq.append((nr, nc))
                        else:
                            border_colors[nv] = border_colors.get(nv, 0) + 1
                if border_colors:
                    fill_c = min(border_colors.items(), key=lambda kv: (-kv[1], kv[0]))[0]
                    for hr, hc in comp:
                        out[hr][hc] = fill_c
    return np.asarray(out, dtype=np.int8)


def dsl_outline_objects(g: np.ndarray) -> np.ndarray:
    """Morphological inner boundary: keep only nonzero pixels on grid edge or touching a different value."""
    h, w = g.shape
    rows = g.tolist()
    out = [[0] * w for _ in range(h)]
    for r in range(h):
        for c in range(w):
            v = rows[r][c]
            if v == 0:
                continue
            if (
                r == 0
                or r == h - 1
                or c == 0
                or c == w - 1
                or rows[r - 1][c] != v
                or rows[r + 1][c] != v
                or rows[r][c - 1] != v
                or rows[r][c + 1] != v
            ):
                out[r][c] = v
    return np.asarray(out, dtype=np.int8)


def dsl_recolor_most_to_least(g: np.ndarray) -> np.ndarray:
    vals, counts = np.unique(g, return_counts=True)
    nz = [(int(v), int(c)) for v, c in zip(vals.tolist(), counts.tolist()) if int(v) != 0]
    if len(nz) < 2:
        return g.copy()
    most_c = min(nz, key=lambda vc: (-vc[1], vc[0]))[0]
    least_c = min(nz, key=lambda vc: (vc[1], vc[0]))[0]
    if most_c == least_c:
        return g.copy()
    return np.ascontiguousarray(np.where(g == most_c, np.int8(least_c), g), dtype=np.int8)


def dsl_swap_nonzero_colors(g: np.ndarray) -> np.ndarray:
    vals, counts = np.unique(g, return_counts=True)
    nz = [(int(v), int(c)) for v, c in zip(vals.tolist(), counts.tolist()) if int(v) != 0]
    if len(nz) < 2:
        return g.copy()
    if len(nz) == 2:
        c1, c2 = nz[0][0], nz[1][0]
    else:
        c1 = min(nz, key=lambda vc: (-vc[1], vc[0]))[0]
        c2 = min(nz, key=lambda vc: (vc[1], vc[0]))[0]
    if c1 == c2:
        return g.copy()
    out = g.copy()
    m1 = g == c1
    m2 = g == c2
    out[m1] = np.int8(c2)
    out[m2] = np.int8(c1)
    return out


def dsl_invert_binary_mask(g: np.ndarray) -> np.ndarray:
    vals = [int(v) for v in np.unique(g).tolist() if int(v) != 0]
    if len(vals) != 1:
        return g.copy()
    c = np.int8(vals[0])
    return np.ascontiguousarray(np.where(g == 0, c, np.int8(0)), dtype=np.int8)


def dsl_complete_h_symmetry(g: np.ndarray) -> np.ndarray:
    mirrored = np.fliplr(g)
    return np.ascontiguousarray(np.where(g == 0, mirrored, g), dtype=np.int8)


def dsl_complete_v_symmetry(g: np.ndarray) -> np.ndarray:
    mirrored = np.flipud(g)
    return np.ascontiguousarray(np.where(g == 0, mirrored, g), dtype=np.int8)


def dsl_complete_hv_symmetry(g: np.ndarray) -> np.ndarray:
    step1 = dsl_complete_h_symmetry(g)
    return dsl_complete_v_symmetry(step1)


def dsl_connect_same_color_rays(g: np.ndarray) -> np.ndarray:
    """Connect consecutive same-color pixels along clear horizontal/vertical lines of sight."""
    h, w = g.shape
    rows = g.tolist()
    h_fill = [[0] * w for _ in range(h)]
    v_fill = [[0] * w for _ in range(h)]

    for r in range(h):
        prev_c = -1
        prev_v = 0
        for c in range(w):
            v = rows[r][c]
            if v != 0:
                if prev_c >= 0 and prev_v == v and c - prev_c > 1:
                    for cc in range(prev_c + 1, c):
                        h_fill[r][cc] = v
                prev_c = c
                prev_v = v

    for c in range(w):
        prev_r = -1
        prev_v = 0
        for r in range(h):
            v = rows[r][c]
            if v != 0:
                if prev_r >= 0 and prev_v == v and r - prev_r > 1:
                    for rr in range(prev_r + 1, r):
                        v_fill[rr][c] = v
                prev_r = r
                prev_v = v

    out = [row[:] for row in rows]
    for r in range(h):
        for c in range(w):
            if out[r][c] == 0:
                hc = h_fill[r][c]
                vc = v_fill[r][c]
                if hc != 0 and vc != 0:
                    out[r][c] = hc if hc <= vc else vc
                elif hc != 0:
                    out[r][c] = hc
                elif vc != 0:
                    out[r][c] = vc
    return np.asarray(out, dtype=np.int8)


def dsl_overlay_max(g: np.ndarray) -> np.ndarray:
    split = _detect_split_halves(g)
    if split is None:
        return g.copy()
    _, _, a, b = split
    return np.ascontiguousarray(np.maximum(a, b), dtype=np.int8)


def dsl_xor_halves(g: np.ndarray) -> np.ndarray:
    split = _detect_split_halves(g)
    if split is None:
        return g.copy()
    _, _, a, b = split
    ma = a != 0
    mb = b != 0
    xor_mask = ma ^ mb
    chosen = np.where(ma, a, b)
    return np.ascontiguousarray(np.where(xor_mask, chosen, np.int8(0)), dtype=np.int8)


def dsl_and_halves(g: np.ndarray) -> np.ndarray:
    split = _detect_split_halves(g)
    if split is None:
        return g.copy()
    _, _, a, b = split
    both = (a != 0) & (b != 0)
    chosen = np.where(a == b, a, np.maximum(a, b))
    return np.ascontiguousarray(np.where(both, chosen, np.int8(0)), dtype=np.int8)


def dsl_or_halves(g: np.ndarray) -> np.ndarray:
    split = _detect_split_halves(g)
    if split is None:
        return g.copy()
    _, _, a, b = split
    either = (a != 0) | (b != 0)
    if not bool(np.any(either)):
        return np.zeros_like(a, dtype=np.int8)
    # Render pure boolean OR in the dominant nonzero color across both halves (commutative & D4-equivariant!)
    combined = np.concatenate([a.ravel(), b.ravel()])
    vals, counts = np.unique(combined, return_counts=True)
    nz = [(int(v), int(c)) for v, c in zip(vals.tolist(), counts.tolist()) if int(v) != 0]
    dom = min(nz, key=lambda vc: (-vc[1], vc[0]))[0]
    return np.ascontiguousarray(np.where(either, np.int8(dom), np.int8(0)), dtype=np.int8)


# Parameterized DSL Operator 1: Color Bijection / Map
def dsl_recolor_map(g: np.ndarray, color_map: Mapping[int | str, int]) -> np.ndarray:
    if not isinstance(color_map, Mapping):
        raise ARCGridDSLError("recolor_map requires a mapping of color_id -> new_color_id.")
    lut = np.arange(10, dtype=np.int8)
    for k, v in color_map.items():
        if isinstance(k, str):
            if not (k.isascii() and k.isdigit()):
                raise ARCGridDSLError(f"Invalid color_map key {k!r}.")
            ki = _assert_int_range(int(k), MIN_COLOR, MAX_COLOR, "color_map key")
        else:
            ki = _assert_int_range(k, MIN_COLOR, MAX_COLOR, "color_map key")
        vi = _assert_int_range(v, MIN_COLOR, MAX_COLOR, "color_map value")
        lut[ki] = np.int8(vi)
    return np.ascontiguousarray(lut[g], dtype=np.int8)


# Parameterized DSL Operator 2: Conditional Object-Filter Templates
OBJECT_FILTER_PREDICATES: tuple[str, ...] = (
    "has_enclosed_hole",
    "is_solid_rectangle",
    "is_non_rectangular",
    "area_gt_1",
    "is_largest_area",
    "is_smallest_area",
    "is_h_symmetric",
    "is_v_symmetric",
)

OBJECT_FILTER_ACTIONS: tuple[str, ...] = ("keep", "remove", "crop", "recolor")


def _select_objects_by_predicate(objs: Sequence[GridObject], predicate: str) -> list[GridObject]:
    if not objs:
        return []
    if predicate == "has_enclosed_hole":
        return [o for o in objs if o.hole_count > 0]
    if predicate == "is_solid_rectangle":
        return [o for o in objs if o.is_rectangular]
    if predicate == "is_non_rectangular":
        return [o for o in objs if not o.is_rectangular]
    if predicate == "area_gt_1":
        return [o for o in objs if o.area > 1]
    if predicate == "is_largest_area":
        mx = max(o.area for o in objs)
        return [o for o in objs if o.area == mx]
    if predicate == "is_smallest_area":
        mn = min(o.area for o in objs)
        return [o for o in objs if o.area == mn]
    if predicate == "is_h_symmetric":
        return [o for o in objs if o.h_symmetric]
    if predicate == "is_v_symmetric":
        return [o for o in objs if o.v_symmetric]
    raise ARCGridDSLError(f"Unknown object predicate {predicate!r}.")


def dsl_filter_objects(
    g: np.ndarray,
    *,
    predicate: str,
    action: str = "keep",
    connectivity: int = 4,
    target_color: int | None = None,
) -> np.ndarray:
    """Conditional object-level visual filter over 4- or 8-connected components."""
    if predicate not in OBJECT_FILTER_PREDICATES:
        raise ARCGridDSLError(f"Unsupported predicate {predicate!r}. Valid: {list(OBJECT_FILTER_PREDICATES)}")
    if action not in OBJECT_FILTER_ACTIONS:
        raise ARCGridDSLError(f"Unsupported filter action {action!r}. Valid: {list(OBJECT_FILTER_ACTIONS)}")
    conn = _assert_int_range(connectivity, 4, 8, "connectivity")
    if conn not in (4, 8):
        raise ARCGridDSLError("connectivity must be 4 or 8.")

    objs = extract_connected_components(g, connectivity=conn, monochrome=True)
    matched = _select_objects_by_predicate(objs, predicate)

    if action == "keep":
        out = np.zeros_like(g, dtype=np.int8)
        for obj in matched:
            for r, c in obj.pixels:
                out[r, c] = g[r, c]
        return out

    if action == "remove":
        out = g.copy()
        for obj in matched:
            for r, c in obj.pixels:
                out[r, c] = np.int8(0)
        return out

    if action == "recolor":
        if target_color is None:
            raise ARCGridDSLError("filter_objects action='recolor' requires target_color in 0..9.")
        tc = np.int8(_assert_int_range(target_color, MIN_COLOR, MAX_COLOR, "target_color"))
        out = g.copy()
        for obj in matched:
            for r, c in obj.pixels:
                out[r, c] = tc
        return out

    # action == "crop"
    if not matched:
        return g.copy()
    r0 = min(o.bbox[0] for o in matched)
    c0 = min(o.bbox[1] for o in matched)
    r1 = max(o.bbox[2] for o in matched)
    c1 = max(o.bbox[3] for o in matched)
    out = np.zeros((r1 - r0 + 1, c1 - c0 + 1), dtype=np.int8)
    for obj in matched:
        for r, c in obj.pixels:
            out[r - r0, c - c0] = g[r, c]
    return out


# ---------------------------------------------------------------------------
# Typed Primitive Registry & Shape-Type Feasibility Metadata
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DSLPrimitiveSpec:
    name: str
    category: str
    description: str
    mdl_bits: float
    shape_rule: str  # 'same', 'transpose', 'scale2', 'scale3', 'double_w', 'double_h', 'shrink', 'halve'
    fn: Callable[[np.ndarray], np.ndarray]


UNARY_PRIMITIVE_SPECS: tuple[DSLPrimitiveSpec, ...] = (
    DSLPrimitiveSpec("identity", "dihedral_d4", "Identity grid map.", 0.5, "same", dsl_identity),
    DSLPrimitiveSpec("rot90", "dihedral_d4", "Rotate grid 90 degrees CCW.", 3.5, "transpose", dsl_rot90),
    DSLPrimitiveSpec("rot180", "dihedral_d4", "Rotate grid 180 degrees.", 3.5, "same", dsl_rot180),
    DSLPrimitiveSpec("rot270", "dihedral_d4", "Rotate grid 270 degrees CCW.", 3.5, "transpose", dsl_rot270),
    DSLPrimitiveSpec("flip_h", "dihedral_d4", "Flip grid horizontally (left-right).", 3.5, "same", dsl_flip_h),
    DSLPrimitiveSpec("flip_v", "dihedral_d4", "Flip grid vertically (top-bottom).", 3.5, "same", dsl_flip_v),
    DSLPrimitiveSpec("transpose", "dihedral_d4", "Transpose grid across main diagonal.", 3.5, "transpose", dsl_transpose),
    DSLPrimitiveSpec("anti_transpose", "dihedral_d4", "Reflect grid across anti-diagonal.", 3.8, "transpose", dsl_anti_transpose),
    DSLPrimitiveSpec("crop_nonzero", "crop_object", "Tight bounding box around all nonzero pixels.", 3.6, "shrink", dsl_crop_nonzero),
    DSLPrimitiveSpec("crop_largest_object", "crop_object", "Extract tight patch of largest 4-connected object.", 4.2, "shrink", dsl_crop_largest_object),
    DSLPrimitiveSpec("crop_smallest_object", "crop_object", "Extract tight patch of smallest 4-connected object.", 4.3, "shrink", dsl_crop_smallest_object),
    DSLPrimitiveSpec("crop_rarest_color_object", "crop_object", "Extract tight patch of rarest nonzero color.", 4.2, "shrink", dsl_crop_rarest_color_object),
    DSLPrimitiveSpec("keep_largest_object", "crop_object", "Mask grid keeping only largest 4-connected object.", 4.2, "same", dsl_keep_largest_object),
    DSLPrimitiveSpec("keep_rarest_color", "crop_object", "Mask grid keeping only rarest nonzero color.", 4.2, "same", dsl_keep_rarest_color),
    DSLPrimitiveSpec("upscale_2x", "scale_tile", "Kronecker 2x spatial upscaling.", 3.8, "scale2", dsl_upscale_2x),
    DSLPrimitiveSpec("upscale_3x", "scale_tile", "Kronecker 3x spatial upscaling.", 3.9, "scale3", dsl_upscale_3x),
    DSLPrimitiveSpec("tile_2x2", "scale_tile", "Periodic 2x2 grid tiling.", 3.8, "scale2", dsl_tile_2x2),
    DSLPrimitiveSpec("mirror_concat_h", "scale_tile", "Concatenate grid with its horizontal mirror [G | flip_h(G)].", 3.9, "double_w", dsl_mirror_concat_h),
    DSLPrimitiveSpec("mirror_concat_v", "scale_tile", "Concatenate grid with its vertical mirror [G / flip_v(G)].", 3.9, "double_h", dsl_mirror_concat_v),
    DSLPrimitiveSpec("mirror_tile_2x2", "scale_tile", "4-quadrant dihedral mirror tiling.", 4.1, "scale2", dsl_mirror_tile_2x2),
    DSLPrimitiveSpec("gravity_down", "physics", "Drop nonzero cells downward per column.", 3.8, "same", dsl_gravity_down),
    DSLPrimitiveSpec("gravity_up", "physics", "Float nonzero cells upward per column.", 3.8, "same", dsl_gravity_up),
    DSLPrimitiveSpec("gravity_left", "physics", "Slide nonzero cells leftward per row.", 3.8, "same", dsl_gravity_left),
    DSLPrimitiveSpec("gravity_right", "physics", "Slide nonzero cells rightward per row.", 3.8, "same", dsl_gravity_right),
    DSLPrimitiveSpec("fill_enclosed_holes", "topology_morph", "Fill 4-connected enclosed zero holes with border color.", 4.0, "same", dsl_fill_enclosed_holes),
    DSLPrimitiveSpec("outline_objects", "topology_morph", "Keep only morphological inner perimeter pixels of shapes.", 4.0, "same", dsl_outline_objects),
    DSLPrimitiveSpec("recolor_most_to_least", "color_algebra", "Recolor most frequent nonzero color to least frequent.", 4.3, "same", dsl_recolor_most_to_least),
    DSLPrimitiveSpec("swap_nonzero_colors", "color_algebra", "Swap the two (or most/least frequent) nonzero colors.", 4.2, "same", dsl_swap_nonzero_colors),
    DSLPrimitiveSpec("invert_binary_mask", "color_algebra", "Swap background 0 with single foreground color.", 4.2, "same", dsl_invert_binary_mask),
    DSLPrimitiveSpec("complete_h_symmetry", "symmetry_rays", "Fill zero cells from horizontal reflection.", 4.0, "same", dsl_complete_h_symmetry),
    DSLPrimitiveSpec("complete_v_symmetry", "symmetry_rays", "Fill zero cells from vertical reflection.", 4.0, "same", dsl_complete_v_symmetry),
    DSLPrimitiveSpec("complete_hv_symmetry", "symmetry_rays", "Complete 4-fold horizontal and vertical symmetry.", 4.3, "same", dsl_complete_hv_symmetry),
    DSLPrimitiveSpec("connect_same_color_rays", "symmetry_rays", "Connect axis-aligned same-color pixels across zeros.", 4.1, "same", dsl_connect_same_color_rays),
    DSLPrimitiveSpec("overlay_max", "split_boolean", "Split grid halves and compute cellwise max overlay.", 4.1, "halve", dsl_overlay_max),
    DSLPrimitiveSpec("xor_halves", "split_boolean", "Split grid halves and compute color-preserving XOR.", 4.1, "halve", dsl_xor_halves),
    DSLPrimitiveSpec("and_halves", "split_boolean", "Split grid halves and compute color-preserving AND.", 4.1, "halve", dsl_and_halves),
    DSLPrimitiveSpec("or_halves", "split_boolean", "Split grid halves and compute dominant-color OR.", 4.1, "halve", dsl_or_halves),
)

PRIMITIVE_REGISTRY: dict[str, DSLPrimitiveSpec] = {spec.name: spec for spec in UNARY_PRIMITIVE_SPECS}
SEARCH_UNARY_SPECS: tuple[DSLPrimitiveSpec, ...] = tuple(s for s in UNARY_PRIMITIVE_SPECS if s.name != "identity")
PARAMETERIZED_PRIMITIVE_NAMES: tuple[str, ...] = ("recolor_map", "filter_objects")
ALL_PRIMITIVE_NAMES: tuple[str, ...] = tuple(PRIMITIVE_REGISTRY.keys()) + PARAMETERIZED_PRIMITIVE_NAMES


def _shape_rule_feasible_for_target(
    shape_rule: str,
    cur_shapes: Sequence[tuple[int, int]],
    target_shapes: Sequence[tuple[int, int]],
) -> bool:
    """Exact sound final-step shape-type filter (never prunes a valid exact match)."""
    if shape_rule == "same":
        return all(cs == ts for cs, ts in zip(cur_shapes, target_shapes))
    if shape_rule == "transpose":
        return all((cs[1], cs[0]) == ts for cs, ts in zip(cur_shapes, target_shapes))
    if shape_rule == "scale2":
        return all((cs[0] * 2, cs[1] * 2) == ts for cs, ts in zip(cur_shapes, target_shapes))
    if shape_rule == "scale3":
        return all((cs[0] * 3, cs[1] * 3) == ts for cs, ts in zip(cur_shapes, target_shapes))
    if shape_rule == "double_w":
        return all((cs[0], cs[1] * 2) == ts for cs, ts in zip(cur_shapes, target_shapes))
    if shape_rule == "double_h":
        return all((cs[0] * 2, cs[1]) == ts for cs, ts in zip(cur_shapes, target_shapes))
    if shape_rule == "shrink":
        return all(ts[0] <= cs[0] and ts[1] <= cs[1] for cs, ts in zip(cur_shapes, target_shapes))
    if shape_rule == "halve":
        for (ch, cw), (th, tw) in zip(cur_shapes, target_shapes):
            v_ok = (th == ch) and ((cw % 2 == 0 and tw == cw // 2) or (cw % 2 == 1 and tw == cw // 2))
            h_ok = (tw == cw) and ((ch % 2 == 0 and th == ch // 2) or (ch % 2 == 1 and th == ch // 2))
            if not (v_ok or h_ok):
                return False
        return True
    return True


def _shape_rule_safe_for_expansion(shape_rule: str, cur_shapes: Sequence[tuple[int, int]], max_target_dim: int) -> bool:
    """Guard intermediate expansion against unbounded blowup while keeping scale->crop/transpose paths intact."""
    cap = min(MAX_OUTPUT_GRID_DIM, max(max_target_dim * 2, 18))
    if shape_rule == "scale2":
        return all(h * 2 <= cap and w * 2 <= cap and h * w * 4 <= MAX_GRID_CELLS for h, w in cur_shapes)
    if shape_rule == "scale3":
        return all(h * 3 <= cap and w * 3 <= cap and h * w * 9 <= MAX_GRID_CELLS for h, w in cur_shapes)
    if shape_rule == "double_w":
        return all(w * 2 <= cap and h * w * 2 <= MAX_GRID_CELLS for h, w in cur_shapes)
    if shape_rule == "double_h":
        return all(h * 2 <= cap and h * w * 2 <= MAX_GRID_CELLS for h, w in cur_shapes)
    return True


# ---------------------------------------------------------------------------
# DSL Program Execution & Normalization
# ---------------------------------------------------------------------------


def normalize_dsl_step(step: Any) -> dict[str, Any]:
    """Validate and normalize a single DSL step (either op name string or typed dict)."""
    if isinstance(step, str):
        op = step.strip()
        if op not in PRIMITIVE_REGISTRY:
            raise ARCGridDSLError(f"Unknown unary DSL primitive {op!r}.")
        return {"op": op}
    if not isinstance(step, Mapping):
        raise ARCGridDSLError(f"DSL program step must be a string or object, got {type(step).__name__}.")
    if "op" not in step or not isinstance(step["op"], str):
        raise ARCGridDSLError("DSL program step must include string field 'op'.")
    op = step["op"].strip()
    if op in PRIMITIVE_REGISTRY:
        extra = set(step.keys()) - {"op"}
        if extra:
            raise ARCGridDSLError(f"Unary primitive {op!r} does not accept extra keys: {sorted(extra)}")
        return {"op": op}
    if op == "recolor_map":
        extra = set(step.keys()) - {"op", "color_map"}
        if extra or "color_map" not in step or not isinstance(step["color_map"], Mapping):
            raise ARCGridDSLError("recolor_map step requires exact field 'color_map' (mapping 0..9 -> 0..9).")
        norm_map: dict[str, int] = {}
        for k, v in step["color_map"].items():
            if isinstance(k, str):
                if not (k.isascii() and k.isdigit()):
                    raise ARCGridDSLError(f"Invalid color_map key {k!r}.")
                ki = _assert_int_range(int(k), MIN_COLOR, MAX_COLOR, "color_map key")
            else:
                ki = _assert_int_range(k, MIN_COLOR, MAX_COLOR, "color_map key")
            vi = _assert_int_range(v, MIN_COLOR, MAX_COLOR, "color_map value")
            norm_map[str(ki)] = vi
        return {"op": "recolor_map", "color_map": dict(sorted(norm_map.items(), key=lambda kv: int(kv[0])))}
    if op == "filter_objects":
        allowed = {"op", "predicate", "action", "connectivity", "target_color"}
        extra = set(step.keys()) - allowed
        if extra:
            raise ARCGridDSLError(f"filter_objects step got unsupported keys: {sorted(extra)}")
        pred = step.get("predicate")
        act = step.get("action", "keep")
        conn = _assert_int_range(step.get("connectivity", 4), 4, 8, "connectivity")
        if conn not in (4, 8):
            raise ARCGridDSLError("filter_objects connectivity must be 4 or 8.")
        if pred not in OBJECT_FILTER_PREDICATES:
            raise ARCGridDSLError(f"Unknown filter_objects predicate {pred!r}.")
        if act not in OBJECT_FILTER_ACTIONS:
            raise ARCGridDSLError(f"Unknown filter_objects action {act!r}.")
        norm: dict[str, Any] = {
            "op": "filter_objects",
            "predicate": pred,
            "action": act,
            "connectivity": conn,
        }
        if act == "recolor":
            if "target_color" not in step or step["target_color"] is None:
                raise ARCGridDSLError("filter_objects action='recolor' requires target_color.")
            norm["target_color"] = _assert_int_range(step["target_color"], MIN_COLOR, MAX_COLOR, "target_color")
        elif "target_color" in step and step["target_color"] is not None:
            norm["target_color"] = _assert_int_range(step["target_color"], MIN_COLOR, MAX_COLOR, "target_color")
        return norm
    raise ARCGridDSLError(f"Unknown DSL op {op!r}.")


def compute_program_mdl_bits(steps: Sequence[Mapping[str, Any]]) -> float:
    """Exact Minimum Description Length (bits) of a normalized compositional DSL program."""
    if not steps:
        return 0.5
    total = 0.0
    for raw in steps:
        st = normalize_dsl_step(raw)
        op = st["op"]
        if op in PRIMITIVE_REGISTRY:
            total += PRIMITIVE_REGISTRY[op].mdl_bits + 0.5
        elif op == "recolor_map":
            cmap = st["color_map"]
            changed = sum(1 for k, v in cmap.items() if int(k) != int(v))
            vals = list(cmap.values())
            is_bijective = len(set(vals)) == len(vals)
            total += 3.5 + 1.5 * max(1, changed) + (0.0 if is_bijective else 2.0) + 0.5
        elif op == "filter_objects":
            extra = 1.0 if st["action"] == "recolor" else 0.0
            total += 5.5 + extra + 0.5
    return round(total, 6)


def format_program_string(steps: Sequence[Mapping[str, Any]]) -> str:
    if not steps:
        return "identity"
    parts: list[str] = []
    for raw in steps:
        st = normalize_dsl_step(raw)
        op = st["op"]
        if op == "recolor_map":
            pairs = ",".join(f"{k}->{v}" for k, v in st["color_map"].items() if int(k) != int(v))
            parts.append(f"recolor_map({pairs or 'id'})")
        elif op == "filter_objects":
            tc = f",color={st['target_color']}" if "target_color" in st else ""
            parts.append(f"filter_objects({st['predicate']},{st['action']},c{st['connectivity']}{tc})")
        else:
            parts.append(op)
    return " -> ".join(parts)


def apply_dsl_step(grid: np.ndarray, step: Mapping[str, Any] | str) -> np.ndarray:
    st = normalize_dsl_step(step)
    op = st["op"]
    if op in PRIMITIVE_REGISTRY:
        return PRIMITIVE_REGISTRY[op].fn(grid)
    if op == "recolor_map":
        return dsl_recolor_map(grid, st["color_map"])
    if op == "filter_objects":
        return dsl_filter_objects(
            grid,
            predicate=st["predicate"],
            action=st["action"],
            connectivity=st["connectivity"],
            target_color=st.get("target_color"),
        )
    raise ARCGridDSLError(f"Unhandled DSL op {op!r}.")


def apply_dsl_program(
    grid: np.ndarray | Sequence[Sequence[int]],
    program: Sequence[Mapping[str, Any] | str],
    *,
    return_trace: bool = False,
) -> np.ndarray | dict[str, Any]:
    """Execute a typed compositional DSL program on a 2D ARC grid."""
    cur = validate_grid(grid, name="grid", max_dim=MAX_OUTPUT_GRID_DIM)
    if not isinstance(program, (list, tuple)):
        raise ARCGridDSLError("program must be a list of DSL steps.")
    if len(program) > MAX_PROGRAM_STEPS:
        raise ARCGridDSLError(f"program length {len(program)} exceeds MAX_PROGRAM_STEPS={MAX_PROGRAM_STEPS}.")

    norm_steps = [normalize_dsl_step(s) for s in program]
    trace: list[dict[str, Any]] = []
    for idx, st in enumerate(norm_steps):
        cur = apply_dsl_step(cur, st)
        if return_trace:
            trace.append(
                {
                    "step_index": idx,
                    "step": st,
                    "shape": [int(cur.shape[0]), int(cur.shape[1])],
                    "grid_sha256": grid_sha256(cur),
                }
            )
    if not return_trace:
        return cur
    return {
        "ok": True,
        "input_shape": [int(validate_grid(grid, max_dim=MAX_OUTPUT_GRID_DIM).shape[0]), int(validate_grid(grid, max_dim=MAX_OUTPUT_GRID_DIM).shape[1])],
        "output_shape": [int(cur.shape[0]), int(cur.shape[1])],
        "program": norm_steps,
        "program_str": format_program_string(norm_steps),
        "program_mdl_bits": compute_program_mdl_bits(norm_steps),
        "output_grid": grid_to_list(cur),
        "output_sha256": grid_sha256(cur),
        "trace": trace,
        "owner_sovereign": owner_sovereign_contract(),
    }


# ---------------------------------------------------------------------------
# Subsystem 2: Observational-Equivalence Compositional Program Synthesizer
# (STRUCTURALLY ZERO TEST-OUTPUT LEAKAGE)
# ---------------------------------------------------------------------------


def _infer_consistent_color_map(
    cur_grids: Sequence[np.ndarray],
    target_grids: Sequence[np.ndarray],
) -> dict[str, int] | None:
    """Infer deterministic color map (preferring bijection) explaining all train pairs exactly."""
    if not all(g.shape == y.shape for g, y in zip(cur_grids, target_grids)):
        return None
    mapping: dict[int, int] = {}
    for g, y in zip(cur_grids, target_grids):
        g_flat = g.ravel().tolist()
        y_flat = y.ravel().tolist()
        for gv, yv in zip(g_flat, y_flat):
            prev = mapping.get(gv)
            if prev is None:
                mapping[gv] = yv
            elif prev != yv:
                return None
    # Ignore identity mapping (already matched directly)
    if all(k == v for k, v in mapping.items()):
        return None
    # Require background 0 -> 0 unless genuinely flipped consistently across all pairs
    return {str(k): int(v) for k, v in sorted(mapping.items())}


def _infer_object_filter_step(
    cur_grids: Sequence[np.ndarray],
    target_grids: Sequence[np.ndarray],
) -> list[dict[str, Any]]:
    """Test typed conditional object-filter templates on current train grids with sound pre-checks."""
    matches: list[dict[str, Any]] = []
    same_shapes = all(g.shape == y.shape for g, y in zip(cur_grids, target_grids))
    shrink_ok = all(y.shape[0] <= g.shape[0] and y.shape[1] <= g.shape[1] for g, y in zip(cur_grids, target_grids))
    if not same_shapes and not shrink_ok:
        return matches

    # Sound O(N) necessary pre-conditions BEFORE running connected-component BFS!
    can_keep_or_remove = same_shapes and all(bool(np.all((y == 0) | (y == g))) for g, y in zip(cur_grids, target_grids))
    can_recolor = False
    recolor_target: int | None = None
    if same_shapes:
        # For action='recolor', zero cells must remain zero and every changed pixel must share 1 nonzero target color
        tc_set: set[int] = set()
        ok_rec = True
        for g, y in zip(cur_grids, target_grids):
            diff = y != g
            if bool(np.any(diff & (g == 0))):
                ok_rec = False
                break
            if bool(np.any(diff)):
                vals = np.unique(y[diff]).tolist()
                tc_set.update(int(v) for v in vals)
                if len(tc_set) > 1 or 0 in tc_set:
                    ok_rec = False
                    break
        if ok_rec and len(tc_set) == 1:
            can_recolor = True
            recolor_target = next(iter(tc_set))

    can_crop = shrink_ok and any(y.shape != g.shape for g, y in zip(cur_grids, target_grids))
    if can_crop:
        for g, y in zip(cur_grids, target_grids):
            y_nz = set(int(v) for v in np.unique(y).tolist() if int(v) != 0)
            g_nz = set(int(v) for v in np.unique(g).tolist() if int(v) != 0)
            if not y_nz.issubset(g_nz):
                can_crop = False
                break

    if not (can_keep_or_remove or can_recolor or can_crop):
        return matches

    # Pre-extract 4-connected objects once per grid
    objs_per_grid = [extract_connected_components(g, connectivity=4, monochrome=True) for g in cur_grids]

    for pred in OBJECT_FILTER_PREDICATES:
        matched_per_grid = [_select_objects_by_predicate(objs, pred) for objs in objs_per_grid]

        if can_keep_or_remove:
            # 1) action == "keep"
            keep_ok = True
            for g, y, m_objs in zip(cur_grids, target_grids, matched_per_grid):
                out = np.zeros_like(g, dtype=np.int8)
                for obj in m_objs:
                    for r, c in obj.pixels:
                        out[r, c] = g[r, c]
                if not np.array_equal(out, y):
                    keep_ok = False
                    break
            if keep_ok:
                matches.append({"op": "filter_objects", "predicate": pred, "action": "keep", "connectivity": 4})

            # 2) action == "remove"
            rem_ok = True
            for g, y, m_objs in zip(cur_grids, target_grids, matched_per_grid):
                out = g.copy()
                for obj in m_objs:
                    for r, c in obj.pixels:
                        out[r, c] = np.int8(0)
                if not np.array_equal(out, y):
                    rem_ok = False
                    break
            if rem_ok:
                matches.append({"op": "filter_objects", "predicate": pred, "action": "remove", "connectivity": 4})

        if can_recolor and recolor_target is not None:
            # 3) action == "recolor"
            rec_ok = True
            tc8 = np.int8(recolor_target)
            for g, y, m_objs in zip(cur_grids, target_grids, matched_per_grid):
                out = g.copy()
                for obj in m_objs:
                    for r, c in obj.pixels:
                        out[r, c] = tc8
                if not np.array_equal(out, y):
                    rec_ok = False
                    break
            if rec_ok:
                matches.append(
                    {
                        "op": "filter_objects",
                        "predicate": pred,
                        "action": "recolor",
                        "connectivity": 4,
                        "target_color": recolor_target,
                    }
                )

        if can_crop:
            crop_ok = True
            for g, y, m_objs in zip(cur_grids, target_grids, matched_per_grid):
                if not m_objs:
                    out = g
                else:
                    r0 = min(o.bbox[0] for o in m_objs)
                    c0 = min(o.bbox[1] for o in m_objs)
                    r1 = max(o.bbox[2] for o in m_objs)
                    c1 = max(o.bbox[3] for o in m_objs)
                    if (r1 - r0 + 1, c1 - c0 + 1) != y.shape:
                        crop_ok = False
                        break
                    out = np.zeros((r1 - r0 + 1, c1 - c0 + 1), dtype=np.int8)
                    for obj in m_objs:
                        for r, c in obj.pixels:
                            out[r - r0, c - c0] = g[r, c]
                if not grid_exact_equal(out, y):
                    crop_ok = False
                    break
            if crop_ok:
                matches.append({"op": "filter_objects", "predicate": pred, "action": "crop", "connectivity": 4})

    return matches


def _parse_train_pairs(train_pairs: Sequence[Any]) -> tuple[list[np.ndarray], list[np.ndarray]]:
    if not isinstance(train_pairs, (list, tuple)) or len(train_pairs) == 0:
        raise ARCGridDSLError("train_pairs must be a non-empty list of (input, output) grid pairs.")
    if len(train_pairs) > MAX_TRAIN_PAIRS:
        raise ARCGridDSLError(f"train_pairs count {len(train_pairs)} exceeds MAX_TRAIN_PAIRS={MAX_TRAIN_PAIRS}.")

    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    for idx, pair in enumerate(train_pairs):
        if isinstance(pair, Mapping):
            if "input" not in pair or "output" not in pair:
                raise ARCGridDSLError(f"train_pairs[{idx}] object must contain 'input' and 'output'.")
            raw_x, raw_y = pair["input"], pair["output"]
        elif isinstance(pair, (list, tuple)) and len(pair) == 2:
            raw_x, raw_y = pair[0], pair[1]
        else:
            raise ARCGridDSLError(f"train_pairs[{idx}] must be [input, output] or {{'input', 'output'}}.")
        xs.append(validate_grid(raw_x, name=f"train_pairs[{idx}].input", max_dim=MAX_INPUT_GRID_DIM))
        ys.append(validate_grid(raw_y, name=f"train_pairs[{idx}].output", max_dim=MAX_OUTPUT_GRID_DIM))
    return xs, ys


def synthesize_grid_program(
    train_pairs: Sequence[Any],
    *,
    test_input: Any = None,
    max_depth: int = 3,
    enable_color_bijection: bool = True,
    enable_object_filter: bool = True,
    top_k: int = 5,
    max_candidates: int = MAX_SEARCH_CANDIDATES,
) -> dict[str, Any]:
    """Observational-Equivalence Compositional Grid-DSL Program Synthesizer.

    ZERO TEST-OUTPUT LEAKAGE: Notice `test_output` is NOT a parameter of this function!
    Induces minimum-MDL compositional DSL programs exclusively from `train_pairs` using
    O(1) observational-equivalence state-tuple hashing, exact final-step shape-type
    gating, conditional object-filter templates, and learned color-bijection inference.
    """
    t0 = time.perf_counter()
    depth_lim = _assert_int_range(max_depth, 1, MAX_SEARCH_DEPTH, "max_depth")
    use_cmap = _assert_bool(enable_color_bijection, "enable_color_bijection")
    use_ofilter = _assert_bool(enable_object_filter, "enable_object_filter")
    k_top = _assert_int_range(top_k, 1, 20, "top_k")
    cand_cap = _assert_int_range(max_candidates, 100, MAX_SEARCH_CANDIDATES, "max_candidates")

    train_xs, train_ys = _parse_train_pairs(train_pairs)
    test_x_arr = (
        validate_grid(test_input, name="test_input", max_dim=MAX_INPUT_GRID_DIM)
        if test_input is not None
        else None
    )

    target_sig = _grid_state_signature(train_ys)
    target_shapes = tuple(y.shape for y in train_ys)
    max_target_dim = max(max(sh[0], sh[1]) for sh in target_shapes)
    # Sound color-conservation invariant: none of the 37 unary primitives can invent a color
    # absent from the input grid. If any target contains novel nonzero colors, any valid program
    # MUST end with a color-inventing operator (recolor_map >= 5.5 bits or filter_objects(recolor) >= 7.0 bits).
    requires_color_invention = any(
        not (
            {int(v) for v in np.unique(y).tolist() if int(v) != 0}
            <= {int(v) for v in np.unique(x).tolist() if int(v) != 0}
        )
        for x, y in zip(train_xs, train_ys)
    )
    min_suffix_mdl = 5.5 if requires_color_invention else 0.0

    # OE table: exact state signature -> lowest MDL bits seen so far
    visited_mdl: dict[tuple[tuple[tuple[int, int], bytes], ...], float] = {}
    solutions: dict[str, tuple[float, int, list[dict[str, Any]]]] = {}

    total_evaluated = 0
    oe_pruned = 0
    shape_gated = 0
    unique_states = 0

    def _record_solution(steps: list[dict[str, Any]]) -> None:
        pstr = format_program_string(steps)
        mdl = compute_program_mdl_bits(steps)
        prev = solutions.get(pstr)
        if prev is None or mdl < prev[0]:
            solutions[pstr] = (mdl, len(steps), copy.deepcopy(steps))

    def _best_solution_mdl() -> float:
        if not solutions:
            return float("inf")
        return min(v[0] for v in solutions.values())

    def _check_auxiliary_templates(cur_grids: list[np.ndarray], prefix_steps: list[dict[str, Any]]) -> None:
        nonlocal total_evaluated
        # 1) Learned color-bijection / color-map suffix
        if use_cmap:
            total_evaluated += 1
            cmap = _infer_consistent_color_map(cur_grids, train_ys)
            if cmap is not None:
                _record_solution(prefix_steps + [{"op": "recolor_map", "color_map": cmap}])
        # 2) Conditional object-filter template suffix
        if use_ofilter:
            total_evaluated += 1
            fsteps = _infer_object_filter_step(cur_grids, train_ys)
            for fst in fsteps:
                _record_solution(prefix_steps + [fst])

    # Depth 0: identity check + auxiliary templates on raw inputs
    init_sig = _grid_state_signature(train_xs)
    visited_mdl[init_sig] = 0.0
    unique_states = 1
    total_evaluated += 1
    if init_sig == target_sig:
        _record_solution([{"op": "identity"}])
    _check_auxiliary_templates(train_xs, [])

    # Frontier entries: (grids, steps, mdl_bits)
    frontier: list[tuple[list[np.ndarray], list[dict[str, Any]], float]] = [(train_xs, [], 0.0)]

    # Iterative deepening BFS by compositional depth 1..depth_lim
    min_step_mdl = 4.0  # Lower bound on adding one unary primitive (3.5 + 0.5)
    for cur_depth in range(1, depth_lim + 1):
        # Exact branch-and-bound optimality stop: if we already have a consistent program
        # whose MDL strictly beats the minimum possible MDL at cur_depth (+ mandatory color suffix), stop!
        if _best_solution_mdl() <= cur_depth * min_step_mdl + min_suffix_mdl + 1e-9:
            break

        next_frontier: list[tuple[list[np.ndarray], list[dict[str, Any]], float]] = []
        is_final_depth = cur_depth == depth_lim

        for cur_grids, prefix_steps, prefix_mdl in frontier:
            if total_evaluated >= cand_cap:
                break
            cur_shapes = tuple(g.shape for g in cur_grids)
            # If we already found a better solution than prefix + 1 step (+ mandatory color suffix), prune
            if prefix_mdl + min_step_mdl + min_suffix_mdl > _best_solution_mdl() + 1e-9:
                continue

            for spec in SEARCH_UNARY_SPECS:
                if total_evaluated >= cand_cap:
                    break
                # Sound final-step shape-type filter (when no further steps follow, AND if
                # color invention is required then no pure unary step at final depth can match directly!)
                if is_final_depth:
                    if requires_color_invention:
                        shape_gated += 1
                        continue
                    if not _shape_rule_feasible_for_target(spec.shape_rule, cur_shapes, target_shapes):
                        shape_gated += 1
                        continue
                else:
                    if not _shape_rule_safe_for_expansion(spec.shape_rule, cur_shapes, max_target_dim):
                        shape_gated += 1
                        continue

                new_mdl = prefix_mdl + spec.mdl_bits + 0.5
                if new_mdl + min_suffix_mdl > _best_solution_mdl() + 1e-9:
                    continue

                total_evaluated += 1
                try:
                    new_grids = [spec.fn(g) for g in cur_grids]
                except ARCGridDSLError:
                    continue

                sig = _grid_state_signature(new_grids)
                prev_mdl = visited_mdl.get(sig)
                if prev_mdl is not None and prev_mdl <= new_mdl + 1e-12:
                    oe_pruned += 1
                    continue

                visited_mdl[sig] = new_mdl
                unique_states += 1
                new_steps = prefix_steps + [{"op": spec.name}]

                if (not requires_color_invention) and sig == target_sig:
                    _record_solution(new_steps)
                elif cur_depth <= 2 and (new_mdl + 5.5 < _best_solution_mdl()):
                    # Check auxiliary color-map / object-filter suffixes at depths 1..2
                    _check_auxiliary_templates(new_grids, new_steps)

                if not is_final_depth:
                    next_frontier.append((new_grids, new_steps, new_mdl))

        # Order next frontier by MDL for tighter branch-and-bound pruning
        next_frontier.sort(key=lambda item: item[2])
        frontier = next_frontier
        if not frontier:
            break

    ranked = sorted(solutions.items(), key=lambda kv: (kv[1][0], kv[1][1], kv[0]))
    solved = len(ranked) > 0
    best_program: list[dict[str, Any]] = ranked[0][1][2] if solved else []
    best_program_str: str = ranked[0][0] if solved else ""
    best_mdl: float | None = ranked[0][1][0] if solved else None

    # Verify winning program bit-for-bit on every training pair
    train_exact_matches = 0
    if solved:
        for gx, gy in zip(train_xs, train_ys):
            pred_y = apply_dsl_program(gx, best_program, return_trace=False)
            if isinstance(pred_y, np.ndarray) and grid_exact_equal(pred_y, gy):
                train_exact_matches += 1

    predicted_test_grid: list[list[int]] | None = None
    predicted_test_sha256: str | None = None
    if solved and test_x_arr is not None:
        pred_t = apply_dsl_program(test_x_arr, best_program, return_trace=False)
        assert isinstance(pred_t, np.ndarray)
        predicted_test_grid = grid_to_list(pred_t)
        predicted_test_sha256 = grid_sha256(pred_t)

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    oe_pruning_factor = round(oe_pruned / total_evaluated, 6) if total_evaluated > 0 else 0.0

    return {
        "ok": True,
        "solved": solved,
        "best_program": best_program,
        "best_program_str": best_program_str,
        "best_mdl_bits": best_mdl,
        "program_depth": len(best_program),
        "train_pairs_total": len(train_xs),
        "train_exact_matches": train_exact_matches,
        "train_exact_accuracy": round(train_exact_matches / len(train_xs), 6),
        "predicted_test_grid": predicted_test_grid,
        "predicted_test_sha256": predicted_test_sha256,
        "top_programs": [
            {"program_str": pstr, "mdl_bits": mdl, "depth": depth, "program": steps}
            for pstr, (mdl, depth, steps) in ranked[:k_top]
        ],
        "search_stats": {
            "max_depth": depth_lim,
            "total_candidates_evaluated": total_evaluated,
            "oe_pruned_count": oe_pruned,
            "oe_pruning_factor": oe_pruning_factor,
            "shape_gated_count": shape_gated,
            "unique_observational_states": unique_states,
            "consistent_programs_found": len(ranked),
            "elapsed_ms": elapsed_ms,
        },
        "owner_sovereign": owner_sovereign_contract(),
    }


# ---------------------------------------------------------------------------
# Subsystem 3: Exact D4 Dihedral Test-Time Augmentation (TTA) Majority-Vote Verifier
# ---------------------------------------------------------------------------


def synthesize_with_d4_tta(
    train_pairs: Sequence[Any],
    test_input: Any,
    *,
    max_depth: int = 3,
    enable_color_bijection: bool = True,
    enable_object_filter: bool = True,
) -> dict[str, Any]:
    """Run exact 8-way Dihedral D4 Test-Time Augmentation: g^{-1}(P_g(g(x_test))) majority vote.

    ZERO TEST-OUTPUT LEAKAGE: Never inspects test_output. Synthesizes independently on
    all 8 rotated/reflected views of the training pairs and aggregates back-transformed
    test predictions by exact grid-hash majority vote (tie-broken by minimum average MDL).
    """
    t0 = time.perf_counter()
    train_xs, train_ys = _parse_train_pairs(train_pairs)
    test_x = validate_grid(test_input, name="test_input", max_dim=MAX_INPUT_GRID_DIM)

    votes: dict[tuple[tuple[int, int], bytes], dict[str, Any]] = {}
    per_symmetry: dict[str, dict[str, Any]] = {}
    valid_symmetries = 0

    for g_name in D4_GROUP_NAMES:
        g_fn = D4_FUNCS[g_name]
        g_inv_name = D4_INVERSES[g_name]
        g_inv_fn = D4_FUNCS[g_inv_name]

        aug_pairs = [(g_fn(x), g_fn(y)) for x, y in zip(train_xs, train_ys)]
        aug_test = g_fn(test_x)

        synth = synthesize_grid_program(
            aug_pairs,
            test_input=aug_test,
            max_depth=max_depth,
            enable_color_bijection=enable_color_bijection,
            enable_object_filter=enable_object_filter,
            top_k=1,
        )
        if synth["solved"] and synth["predicted_test_grid"] is not None:
            valid_symmetries += 1
            pred_aug = validate_grid(synth["predicted_test_grid"], max_dim=MAX_OUTPUT_GRID_DIM)
            pred_canonical = g_inv_fn(pred_aug)
            sig = (pred_canonical.shape, pred_canonical.tobytes(order="C"))
            mdl = float(synth["best_mdl_bits"])
            if sig not in votes:
                votes[sig] = {
                    "grid": pred_canonical,
                    "sha256": grid_sha256(pred_canonical),
                    "count": 0,
                    "mdl_sum": 0.0,
                    "symmetries": [],
                }
            votes[sig]["count"] += 1
            votes[sig]["mdl_sum"] += mdl
            votes[sig]["symmetries"].append(g_name)
            per_symmetry[g_name] = {
                "solved": True,
                "program_str": synth["best_program_str"],
                "mdl_bits": mdl,
                "inverse_op": g_inv_name,
                "prediction_sha256": votes[sig]["sha256"],
            }
        else:
            per_symmetry[g_name] = {
                "solved": False,
                "program_str": "",
                "mdl_bits": None,
                "inverse_op": g_inv_name,
                "prediction_sha256": None,
            }

    if not votes:
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return {
            "ok": True,
            "solved": False,
            "consensus_grid": None,
            "consensus_sha256": None,
            "votes_for_winner": 0,
            "valid_symmetries": 0,
            "total_symmetries": 8,
            "agreement_ratio": 0.0,
            "unanimous_d4_consensus": False,
            "distinct_predictions": 0,
            "per_symmetry": per_symmetry,
            "elapsed_ms": elapsed_ms,
            "owner_sovereign": owner_sovereign_contract(),
        }

    ranked_votes = sorted(
        votes.values(),
        key=lambda rec: (-rec["count"], rec["mdl_sum"] / rec["count"], rec["sha256"]),
    )
    winner = ranked_votes[0]
    winner_sha = winner["sha256"]
    for g_name, info in per_symmetry.items():
        info["matches_consensus"] = info["prediction_sha256"] == winner_sha

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    return {
        "ok": True,
        "solved": True,
        "consensus_grid": grid_to_list(winner["grid"]),
        "consensus_sha256": winner_sha,
        "votes_for_winner": int(winner["count"]),
        "valid_symmetries": valid_symmetries,
        "total_symmetries": 8,
        "agreement_ratio": round(winner["count"] / 8.0, 6),
        "unanimous_d4_consensus": bool(winner["count"] == 8),
        "distinct_predictions": len(ranked_votes),
        "per_symmetry": per_symmetry,
        "elapsed_ms": elapsed_ms,
        "owner_sovereign": owner_sovereign_contract(),
    }


# ---------------------------------------------------------------------------
# Subsystem 4: 16-Task Genuine Unseen-Test ARC-Style Visual Reasoning Benchmark
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ARCBenchmarkTask:
    task_id: str
    category: str
    description: str
    expected_depth: int
    train_pairs: tuple[tuple[tuple[tuple[int, ...], ...], tuple[tuple[int, ...], ...]], ...]
    test_input: tuple[tuple[int, ...], ...]
    test_output: tuple[tuple[int, ...], ...]


def _to_tuple_grid(arr: np.ndarray) -> tuple[tuple[int, ...], ...]:
    return tuple(tuple(int(v) for v in row) for row in arr.tolist())


def _build_task_from_inputs(
    task_id: str,
    category: str,
    description: str,
    expected_depth: int,
    train_inputs: Sequence[Sequence[Sequence[int]]],
    test_input: Sequence[Sequence[int]],
    oracle_fn: Callable[[np.ndarray], np.ndarray],
) -> ARCBenchmarkTask:
    """Construct benchmark task cleanly from independent input grids via exact ground-truth rule."""
    pairs = []
    for raw_x in train_inputs:
        gx = validate_grid(raw_x, max_dim=MAX_INPUT_GRID_DIM)
        gy = validate_grid(oracle_fn(gx), max_dim=MAX_OUTPUT_GRID_DIM)
        pairs.append((_to_tuple_grid(gx), _to_tuple_grid(gy)))
    tx = validate_grid(test_input, max_dim=MAX_INPUT_GRID_DIM)
    ty = validate_grid(oracle_fn(tx), max_dim=MAX_OUTPUT_GRID_DIM)
    return ARCBenchmarkTask(
        task_id=task_id,
        category=category,
        description=description,
        expected_depth=expected_depth,
        train_pairs=tuple(pairs),
        test_input=_to_tuple_grid(tx),
        test_output=_to_tuple_grid(ty),
    )


def _build_16_arc_benchmark_suite() -> tuple[ARCBenchmarkTask, ...]:
    """Build 16 genuinely distinct, multi-step visual-spatial reasoning puzzles with unseen tests."""
    tasks: list[ARCBenchmarkTask] = []

    # Task 01: Rotation + Color Swap (unseen test has brand-new colors {7, 9} & shape (5, 3)!)
    tasks.append(
        _build_task_from_inputs(
            "arc_01_rot90_swap_colors",
            "dihedral_color_composition",
            "Rotate 90 deg CCW and swap the two nonzero colors (must generalize to brand-new test colors).",
            2,
            train_inputs=[
                [[1, 0, 2, 0], [1, 1, 0, 2], [0, 2, 2, 0]],
                [[3, 3, 0, 6, 0], [0, 3, 6, 0, 6], [6, 0, 0, 3, 0], [0, 6, 3, 3, 0]],
                [[4, 0, 8], [4, 8, 0], [0, 0, 8]],
            ],
            test_input=[
                [7, 0, 9],
                [7, 7, 0],
                [0, 9, 9],
                [9, 0, 7],
                [0, 7, 0],
            ],
            oracle_fn=lambda g: dsl_swap_nonzero_colors(dsl_rot90(g)),
        )
    )

    # Task 02: Hole Fill + Gravity Down (floating hollow frames solidify then drop to floor!)
    tasks.append(
        _build_task_from_inputs(
            "arc_02_fill_holes_gravity_down",
            "topology_physics",
            "Fill enclosed cavities inside floating frames, then apply downward column gravity.",
            2,
            train_inputs=[
                [
                    [0, 2, 2, 2, 0],
                    [0, 2, 0, 2, 0],
                    [0, 2, 2, 2, 0],
                    [0, 0, 0, 0, 0],
                    [0, 0, 0, 0, 0],
                ],
                [
                    [4, 4, 4, 4, 0, 0],
                    [4, 0, 0, 4, 0, 1],
                    [4, 4, 4, 4, 0, 0],
                    [0, 0, 0, 0, 0, 0],
                    [0, 0, 0, 0, 0, 1],
                ],
                [
                    [0, 0, 3, 3, 3],
                    [0, 0, 3, 0, 3],
                    [0, 0, 3, 3, 3],
                    [0, 0, 0, 0, 0],
                ],
            ],
            test_input=[
                [0, 8, 8, 8, 8, 0, 0],
                [0, 8, 0, 0, 8, 0, 5],
                [0, 8, 0, 0, 8, 0, 0],
                [0, 8, 8, 8, 8, 0, 0],
                [0, 0, 0, 0, 0, 0, 5],
                [0, 0, 0, 0, 0, 0, 0],
            ],
            oracle_fn=lambda g: dsl_gravity_down(dsl_fill_enclosed_holes(g)),
        )
    )

    # Task 03: Crop Rarest-Color Object + Upscale 2x
    tasks.append(
        _build_task_from_inputs(
            "arc_03_crop_rarest_upscale_2x",
            "object_attention_scaling",
            "Locate the rarest nonzero color pattern amidst distractors, crop tightly, and upscale 2x.",
            2,
            train_inputs=[
                [
                    [1, 1, 1, 0, 0, 0],
                    [1, 1, 1, 0, 2, 0],
                    [1, 1, 1, 2, 2, 0],
                    [0, 0, 0, 0, 0, 0],
                    [3, 3, 3, 3, 0, 0],
                    [3, 3, 3, 3, 0, 0],
                ],
                [
                    [0, 4, 4, 4, 0, 5, 5],
                    [0, 4, 4, 4, 0, 0, 5],
                    [0, 4, 4, 4, 0, 0, 0],
                    [6, 6, 6, 6, 6, 0, 0],
                    [6, 6, 6, 6, 6, 0, 0],
                ],
            ],
            test_input=[
                [0, 0, 7, 7, 7, 7, 0, 0],
                [0, 0, 7, 7, 7, 7, 0, 0],
                [9, 0, 0, 0, 0, 0, 8, 8],
                [9, 9, 0, 0, 0, 0, 8, 8],
                [0, 9, 9, 0, 0, 0, 8, 8],
                [0, 0, 0, 0, 0, 0, 8, 8],
            ],
            oracle_fn=lambda g: dsl_upscale_2x(dsl_crop_rarest_color_object(g)),
        )
    )

    # Task 04: Mirror Concat Horizontal + Transpose
    tasks.append(
        _build_task_from_inputs(
            "arc_04_mirror_concat_h_transpose",
            "mirror_composition",
            "Concatenate grid with its horizontal mirror and transpose across the main diagonal.",
            2,
            train_inputs=[
                [[1, 0], [2, 1], [0, 3]],
                [[4, 5, 0], [0, 4, 6], [6, 0, 5], [5, 6, 4]],
                [[7, 0, 2], [0, 7, 0]],
            ],
            test_input=[
                [9, 0],
                [8, 9],
                [0, 8],
                [6, 0],
                [8, 6],
            ],
            oracle_fn=lambda g: dsl_transpose(dsl_mirror_concat_h(g)),
        )
    )

    # Task 05: Split-Grid XOR Logic (with solid separator bar)
    tasks.append(
        _build_task_from_inputs(
            "arc_05_xor_halves_separator",
            "split_boolean_logic",
            "Split grid across the central divider bar and output exact color-preserving XOR of the two halves.",
            1,
            train_inputs=[
                [
                    [2, 0, 2, 5, 2, 2, 0],
                    [0, 2, 0, 5, 0, 2, 2],
                    [2, 2, 0, 5, 0, 2, 0],
                ],
                [
                    [3, 3, 0, 0, 4, 0, 3, 3, 0],
                    [0, 3, 3, 0, 4, 3, 3, 0, 0],
                    [3, 0, 0, 3, 4, 3, 0, 3, 3],
                    [0, 0, 3, 0, 4, 0, 3, 3, 0],
                ],
            ],
            test_input=[
                [7, 0, 7, 0, 7, 1, 7, 7, 0, 0, 7],
                [0, 7, 0, 7, 0, 1, 0, 7, 7, 0, 0],
                [7, 7, 0, 0, 0, 1, 0, 7, 0, 7, 0],
                [0, 0, 7, 7, 7, 1, 7, 0, 7, 0, 7],
            ],
            oracle_fn=dsl_xor_halves,
        )
    )

    # Task 06: Split-Grid AND Logic + Upscale 2x
    tasks.append(
        _build_task_from_inputs(
            "arc_06_and_halves_upscale_2x",
            "split_boolean_scaling",
            "Intersect the two split halves across the divider bar (AND) and upscale the intersection 2x.",
            2,
            train_inputs=[
                [
                    [1, 1, 0, 5, 1, 0, 1],
                    [0, 1, 1, 5, 1, 1, 0],
                    [1, 0, 1, 5, 1, 0, 1],
                ],
                [
                    [6, 0, 6, 6, 8, 6, 6, 0, 6],
                    [6, 6, 0, 0, 8, 0, 6, 6, 0],
                    [0, 6, 6, 6, 8, 6, 6, 0, 6],
                ],
            ],
            test_input=[
                [9, 9, 0, 4, 9, 0, 9],
                [0, 9, 9, 4, 0, 9, 9],
                [9, 0, 9, 4, 9, 9, 9],
                [0, 9, 0, 4, 9, 9, 0],
            ],
            oracle_fn=lambda g: dsl_upscale_2x(dsl_and_halves(g)),
        )
    )

    # Task 07: Connect Same-Color Rays + Fill Enclosed Holes (4 corner dots -> solid rectangle!)
    tasks.append(
        _build_task_from_inputs(
            "arc_07_connect_rays_fill_holes",
            "geometric_rays_topology",
            "Connect aligned same-color corner anchors with orthogonal rays, then fill enclosed interiors.",
            2,
            train_inputs=[
                [
                    [0, 0, 0, 0, 0, 0],
                    [0, 2, 0, 0, 2, 0],
                    [0, 0, 0, 0, 0, 0],
                    [0, 0, 0, 0, 0, 0],
                    [0, 2, 0, 0, 2, 0],
                    [0, 0, 0, 0, 0, 0],
                ],
                [
                    [3, 0, 0, 3, 0, 0, 0],
                    [0, 0, 0, 0, 0, 0, 0],
                    [3, 0, 0, 3, 0, 0, 0],
                    [0, 0, 0, 0, 5, 0, 5],
                    [0, 0, 0, 0, 0, 0, 0],
                    [0, 0, 0, 0, 5, 0, 5],
                ],
            ],
            test_input=[
                [0, 4, 0, 0, 0, 4, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0],
                [0, 4, 0, 0, 0, 4, 0, 0],
                [0, 0, 0, 7, 0, 0, 7, 0],
                [0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 7, 0, 0, 7, 0],
            ],
            oracle_fn=lambda g: dsl_fill_enclosed_holes(dsl_connect_same_color_rays(g)),
        )
    )

    # Task 08: Complete Horizontal Symmetry + Mirror Concat Vertical
    tasks.append(
        _build_task_from_inputs(
            "arc_08_complete_h_sym_mirror_v",
            "symmetry_completion",
            "Complete missing horizontal mirror pixels, then vertically mirror-concatenate into a 4-fold crest.",
            2,
            train_inputs=[
                [
                    [1, 0, 0, 0, 0],
                    [0, 2, 0, 0, 1],
                    [1, 0, 3, 2, 0],
                ],
                [
                    [4, 0, 0, 0, 5, 0],
                    [0, 5, 0, 4, 0, 0],
                    [0, 0, 4, 0, 0, 5],
                    [5, 0, 0, 0, 0, 0],
                ],
            ],
            test_input=[
                [0, 8, 0, 0, 0],
                [7, 0, 9, 0, 0],
                [0, 0, 0, 8, 7],
                [9, 7, 0, 0, 0],
            ],
            oracle_fn=lambda g: dsl_mirror_concat_v(dsl_complete_h_symmetry(g)),
        )
    )

    # Task 09: Crop Largest Object + Outline Objects
    tasks.append(
        _build_task_from_inputs(
            "arc_09_crop_largest_outline",
            "object_morphology",
            "Extract the largest solid connected object to its tight bounding box and hollow it to its outline.",
            2,
            train_inputs=[
                [
                    [1, 1, 0, 0, 0, 0, 0],
                    [1, 1, 0, 2, 2, 2, 2],
                    [0, 0, 0, 2, 2, 2, 2],
                    [0, 3, 0, 2, 2, 2, 2],
                    [0, 0, 0, 2, 2, 2, 2],
                    [0, 0, 0, 0, 0, 0, 0],
                ],
                [
                    [0, 4, 4, 4, 4, 4, 0, 0],
                    [0, 4, 4, 4, 4, 4, 0, 5],
                    [0, 4, 4, 4, 4, 4, 0, 5],
                    [0, 0, 0, 0, 0, 0, 0, 5],
                    [6, 6, 0, 0, 0, 0, 0, 0],
                ],
            ],
            test_input=[
                [0, 0, 0, 0, 0, 0, 0, 0],
                [0, 9, 9, 9, 9, 9, 0, 0],
                [0, 9, 9, 9, 9, 9, 0, 7],
                [0, 9, 9, 9, 9, 9, 0, 7],
                [0, 9, 9, 9, 9, 9, 0, 0],
                [0, 9, 9, 9, 9, 9, 0, 0],
                [8, 8, 8, 0, 0, 0, 0, 0],
            ],
            oracle_fn=lambda g: dsl_outline_objects(dsl_crop_largest_object(g)),
        )
    )

    # Task 10: Crop Nonzero + Tile 2x2
    tasks.append(
        _build_task_from_inputs(
            "arc_10_crop_nonzero_tile_2x2",
            "crop_periodic_tiling",
            "Tightly crop the nonzero motif from zero padding and periodically tile it 2x2.",
            2,
            train_inputs=[
                [
                    [0, 0, 0, 0, 0],
                    [0, 1, 2, 0, 0],
                    [0, 0, 1, 0, 0],
                    [0, 0, 0, 0, 0],
                ],
                [
                    [0, 0, 0, 0, 0, 0],
                    [0, 0, 3, 0, 4, 0],
                    [0, 0, 4, 3, 0, 0],
                    [0, 0, 0, 4, 3, 0],
                    [0, 0, 0, 0, 0, 0],
                ],
            ],
            test_input=[
                [0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0],
                [0, 0, 7, 8, 0, 0, 0],
                [0, 0, 0, 7, 0, 0, 0],
                [0, 0, 8, 9, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0],
            ],
            oracle_fn=lambda g: dsl_tile_2x2(dsl_crop_nonzero(g)),
        )
    )

    # Task 11: Flip Vertical + Learned Consistent Color Bijection ({1->4, 2->7, 3->9})
    bijection_11 = {0: 0, 1: 4, 2: 7, 3: 9}
    tasks.append(
        _build_task_from_inputs(
            "arc_11_flip_v_color_bijection",
            "learned_color_bijection",
            "Flip vertically and apply the latent bijective color permutation {1->4, 2->7, 3->9}.",
            2,
            train_inputs=[
                [[1, 0, 2, 3], [0, 3, 1, 0], [2, 1, 0, 3]],
                [[3, 2, 0], [1, 0, 2], [0, 3, 1], [2, 0, 1]],
                [[0, 1, 2, 0], [3, 0, 0, 1], [2, 3, 1, 2], [0, 2, 3, 0]],
            ],
            test_input=[
                [2, 0, 1, 3],
                [1, 3, 0, 2],
                [0, 2, 3, 1],
                [3, 1, 2, 0],
                [0, 0, 1, 2],
            ],
            oracle_fn=lambda g: dsl_recolor_map(dsl_flip_v(g), bijection_11),
        )
    )

    # Task 12: Split-Grid Overlay Max + Rotate 270
    tasks.append(
        _build_task_from_inputs(
            "arc_12_overlay_max_rot270",
            "split_layer_dihedral",
            "Overlay multi-color split halves via cellwise maximum, then rotate 270 degrees CCW.",
            2,
            train_inputs=[
                [
                    [2, 0, 5, 1, 0, 3, 2],
                    [0, 4, 0, 1, 6, 2, 0],
                    [3, 0, 2, 1, 0, 0, 7],
                ],
                [
                    [0, 3, 0, 4, 8, 2, 5, 0, 1],
                    [5, 0, 2, 0, 8, 0, 6, 4, 0],
                    [0, 7, 0, 3, 8, 4, 0, 0, 6],
                    [2, 0, 6, 0, 8, 0, 3, 7, 2],
                ],
            ],
            test_input=[
                [3, 0, 7, 0, 2, 9, 0, 5, 4, 8, 0],
                [0, 6, 0, 4, 0, 9, 7, 2, 0, 0, 6],
                [8, 0, 2, 0, 5, 9, 0, 0, 6, 3, 0],
                [0, 4, 0, 7, 0, 9, 5, 8, 0, 2, 4],
            ],
            oracle_fn=lambda g: dsl_rot270(dsl_overlay_max(g)),
        )
    )

    # Task 13: Gravity Left + Recolor Most Frequent to Least Frequent
    tasks.append(
        _build_task_from_inputs(
            "arc_13_gravity_left_recolor_most_to_least",
            "physics_frequency_color",
            "Slide all nonzero cells leftward per row, then recolor the most frequent color to the least frequent.",
            2,
            train_inputs=[
                [
                    [0, 1, 0, 1, 2],
                    [1, 0, 3, 0, 1],
                    [0, 0, 1, 3, 0],
                    [0, 1, 0, 0, 1],
                ],
                [
                    [0, 4, 0, 5, 0, 4],
                    [4, 0, 4, 0, 6, 0],
                    [0, 5, 0, 4, 0, 0],
                    [0, 0, 4, 0, 4, 5],
                    [4, 0, 0, 0, 4, 0],
                ],
            ],
            test_input=[
                [0, 8, 0, 7, 0],
                [8, 0, 8, 0, 9],
                [0, 7, 0, 8, 0],
                [0, 0, 8, 0, 8],
                [8, 0, 0, 7, 0],
            ],
            oracle_fn=lambda g: dsl_recolor_most_to_least(dsl_gravity_left(g)),
        )
    )

    # Task 14: Conditional Object Filter — Keep ONLY Hollow Objects (`has_enclosed_hole`)
    tasks.append(
        _build_task_from_inputs(
            "arc_14_filter_hollow_objects_keep",
            "conditional_object_topology",
            "Inspect 4-connected objects and keep ONLY topologically hollow objects containing enclosed holes.",
            1,
            train_inputs=[
                [
                    [1, 1, 1, 1, 0, 0, 0, 0],
                    [1, 1, 1, 1, 0, 2, 2, 2],
                    [1, 1, 1, 1, 0, 2, 0, 2],
                    [0, 0, 0, 0, 0, 2, 2, 2],
                    [0, 3, 3, 0, 0, 0, 0, 0],
                    [0, 3, 3, 0, 0, 0, 0, 0],
                ],
                [
                    [4, 4, 4, 0, 5, 5, 5, 5],
                    [4, 0, 4, 0, 5, 5, 5, 5],
                    [4, 4, 4, 0, 5, 5, 5, 5],
                    [0, 0, 0, 0, 5, 5, 5, 5],
                    [0, 6, 6, 6, 0, 0, 0, 0],
                    [0, 0, 6, 0, 0, 0, 0, 0],
                ],
            ],
            test_input=[
                [7, 7, 7, 7, 7, 0, 0, 0, 0],
                [7, 7, 7, 7, 7, 0, 8, 8, 8],
                [7, 7, 7, 7, 7, 0, 8, 0, 8],
                [7, 7, 7, 7, 7, 0, 8, 0, 8],
                [0, 0, 0, 0, 0, 0, 8, 8, 8],
                [0, 9, 9, 9, 0, 0, 0, 0, 0],
                [0, 9, 9, 9, 0, 0, 0, 0, 0],
            ],
            oracle_fn=lambda g: dsl_filter_objects(g, predicate="has_enclosed_hole", action="keep", connectivity=4),
        )
    )

    # Task 15: Depth-3 Composition — Crop Nonzero -> Flip H -> Upscale 3x
    tasks.append(
        _build_task_from_inputs(
            "arc_15_crop_flip_h_upscale_3x",
            "depth3_crop_dihedral_scale",
            "Depth-3 composition: tightly crop nonzero motif, mirror horizontally, and upscale 3x.",
            3,
            train_inputs=[
                [
                    [0, 0, 0, 0, 0],
                    [0, 1, 2, 0, 0],
                    [0, 3, 0, 0, 0],
                    [0, 0, 0, 0, 0],
                ],
                [
                    [0, 0, 0, 0, 0, 0],
                    [0, 0, 4, 0, 5, 0],
                    [0, 0, 5, 4, 0, 0],
                    [0, 0, 0, 0, 0, 0],
                ],
            ],
            test_input=[
                [0, 0, 0, 0, 0, 0],
                [0, 7, 0, 0, 0, 0],
                [0, 8, 9, 0, 0, 0],
                [0, 0, 7, 0, 0, 0],
                [0, 0, 0, 0, 0, 0],
            ],
            oracle_fn=lambda g: dsl_upscale_3x(dsl_flip_h(dsl_crop_nonzero(g))),
        )
    )

    # Task 16: Depth-3 Composition — OR Halves -> Complete Vertical Symmetry -> Rotate 90
    tasks.append(
        _build_task_from_inputs(
            "arc_16_or_halves_complete_v_sym_rot90",
            "depth3_boolean_symmetry_dihedral",
            "Depth-3 composition: boolean OR of split halves, complete vertical symmetry, then rotate 90 deg CCW.",
            3,
            train_inputs=[
                [
                    [2, 0, 0, 5, 0, 2, 0],
                    [0, 0, 2, 5, 0, 0, 0],
                    [0, 0, 0, 5, 2, 0, 0],
                    [0, 0, 0, 5, 0, 0, 2],
                ],
                [
                    [3, 0, 0, 0, 6, 0, 3, 0, 0],
                    [0, 0, 3, 0, 6, 0, 0, 0, 0],
                    [0, 0, 0, 0, 6, 0, 0, 0, 3],
                    [0, 0, 0, 0, 6, 3, 0, 0, 0],
                    [0, 0, 0, 3, 6, 0, 0, 0, 0],
                ],
            ],
            test_input=[
                [7, 0, 0, 0, 1, 0, 0, 7, 0],
                [0, 7, 0, 0, 1, 0, 0, 0, 0],
                [0, 0, 0, 0, 1, 7, 0, 0, 0],
                [0, 0, 0, 7, 1, 0, 0, 0, 0],
            ],
            oracle_fn=lambda g: dsl_rot90(dsl_complete_v_symmetry(dsl_or_halves(g))),
        )
    )

    return tuple(tasks)


ARC_BENCHMARK_SUITE: tuple[ARCBenchmarkTask, ...] = _build_16_arc_benchmark_suite()
ARC_BENCHMARK_BY_ID: dict[str, ARCBenchmarkTask] = {t.task_id: t for t in ARC_BENCHMARK_SUITE}


def run_arc_benchmark_suite(
    *,
    task_ids: Sequence[str] | None = None,
    max_depth: int = 3,
    use_d4_tta: bool = False,
) -> dict[str, Any]:
    """Run the 16-task genuine unseen-test ARC visual reasoning benchmark suite.

    STRICT ZERO-LEAKAGE: Only `task.train_pairs` is passed to the synthesizer; `task.test_output`
    is held out and compared strictly AFTER synthesis completes.
    """
    t0 = time.perf_counter()
    depth_lim = _assert_int_range(max_depth, 1, MAX_SEARCH_DEPTH, "max_depth")
    tta_flag = _assert_bool(use_d4_tta, "use_d4_tta")

    if task_ids is not None:
        if not isinstance(task_ids, (list, tuple)) or len(task_ids) == 0:
            raise ARCGridDSLError("task_ids must be a non-empty list of valid benchmark task IDs.")
        selected: list[ARCBenchmarkTask] = []
        for tid in task_ids:
            if not isinstance(tid, str) or tid not in ARC_BENCHMARK_BY_ID:
                raise ARCGridDSLError(f"Unknown benchmark task_id {tid!r}.")
            selected.append(ARC_BENCHMARK_BY_ID[tid])
    else:
        selected = list(ARC_BENCHMARK_SUITE)

    results: list[dict[str, Any]] = []
    solved_train = 0
    exact_unseen_test = 0
    total_candidates = 0
    total_oe_pruned = 0
    total_shape_gated = 0
    d4_unanimous_count = 0

    for task in selected:
        # STRUCTURALLY ISOLATED CALL: NEVER passes task.test_output!
        synth = synthesize_grid_program(
            task.train_pairs,
            test_input=task.test_input,
            max_depth=depth_lim,
            enable_color_bijection=True,
            enable_object_filter=True,
            top_k=3,
        )
        gt_test = np.asarray(task.test_output, dtype=np.int8)
        pred_grid = (
            np.asarray(synth["predicted_test_grid"], dtype=np.int8)
            if synth["predicted_test_grid"] is not None
            else None
        )
        test_match = bool(pred_grid is not None and grid_exact_equal(pred_grid, gt_test))

        tta_info: dict[str, Any] | None = None
        if tta_flag:
            tta_res = synthesize_with_d4_tta(
                task.train_pairs,
                task.test_input,
                max_depth=depth_lim,
            )
            tta_pred = (
                np.asarray(tta_res["consensus_grid"], dtype=np.int8)
                if tta_res["consensus_grid"] is not None
                else None
            )
            tta_exact = bool(tta_pred is not None and grid_exact_equal(tta_pred, gt_test))
            if tta_res["unanimous_d4_consensus"]:
                d4_unanimous_count += 1
            tta_info = {
                "votes_for_winner": tta_res["votes_for_winner"],
                "total_symmetries": tta_res["total_symmetries"],
                "unanimous_d4_consensus": tta_res["unanimous_d4_consensus"],
                "consensus_matches_unseen_test": tta_exact,
            }
            test_match = tta_exact

        if synth["solved"]:
            solved_train += 1
        if test_match:
            exact_unseen_test += 1

        st = synth["search_stats"]
        total_candidates += int(st["total_candidates_evaluated"])
        total_oe_pruned += int(st["oe_pruned_count"])
        total_shape_gated += int(st["shape_gated_count"])

        row: dict[str, Any] = {
            "task_id": task.task_id,
            "category": task.category,
            "expected_depth": task.expected_depth,
            "train_pairs_count": len(task.train_pairs),
            "test_input_shape": [len(task.test_input), len(task.test_input[0])],
            "test_output_shape": [len(task.test_output), len(task.test_output[0])],
            "solved_train": synth["solved"],
            "unseen_test_exact_match": test_match,
            "synthesized_program": synth["best_program_str"],
            "program_depth": synth["program_depth"],
            "mdl_bits": synth["best_mdl_bits"],
            "candidates_evaluated": st["total_candidates_evaluated"],
            "oe_pruned": st["oe_pruned_count"],
            "oe_pruning_factor": st["oe_pruning_factor"],
            "elapsed_ms": st["elapsed_ms"],
        }
        if tta_info is not None:
            row["d4_tta"] = tta_info
        results.append(row)

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    n_total = len(selected)
    agg_oe_factor = round(total_oe_pruned / total_candidates, 6) if total_candidates > 0 else 0.0

    return {
        "ok": True,
        "tasks_total": n_total,
        "tasks_solved_train": solved_train,
        "tasks_unseen_test_exact": exact_unseen_test,
        "unseen_test_accuracy": round(exact_unseen_test / n_total, 6),
        "perfect_unseen_generalization": bool(exact_unseen_test == n_total),
        "use_d4_tta": tta_flag,
        "d4_unanimous_tasks": d4_unanimous_count if tta_flag else None,
        "total_candidates_evaluated": total_candidates,
        "total_oe_pruned": total_oe_pruned,
        "total_shape_gated": total_shape_gated,
        "aggregate_oe_pruning_factor": agg_oe_factor,
        "elapsed_ms": elapsed_ms,
        "tasks": results,
        "owner_sovereign": owner_sovereign_contract(),
    }


# ---------------------------------------------------------------------------
# Subsystem 5: 14-Invariant Certification Suite & Canonical SHA-256 Receipt
# ---------------------------------------------------------------------------


def verify_certification_receipt(receipt_or_path: Path | str | Mapping[str, Any]) -> dict[str, Any]:
    """Verify tamper-evident canonical SHA-256 integrity, schema version, and invariants."""
    try:
        if isinstance(receipt_or_path, (Path, str)):
            p = Path(receipt_or_path)
            if not p.is_file():
                return {"valid": False, "reason": f"Receipt file not found: {p}"}
            raw_bytes = p.read_bytes()
            doc = json.loads(raw_bytes.decode("utf-8"))
        elif isinstance(receipt_or_path, Mapping):
            doc = copy.deepcopy(dict(receipt_or_path))
        else:
            return {"valid": False, "reason": "Unsupported receipt type."}
    except Exception as exc:
        return {"valid": False, "reason": f"Failed to parse receipt JSON: {exc}"}

    if not isinstance(doc, dict):
        return {"valid": False, "reason": "Receipt root must be a JSON object."}
    if doc.get("schema_version") != RECEIPT_SCHEMA_VERSION:
        return {"valid": False, "reason": f"Schema mismatch: {doc.get('schema_version')!r}"}

    payload = doc.get("payload")
    if not isinstance(payload, dict):
        return {"valid": False, "reason": "Missing receipt payload object."}

    stored_payload_hash = str(doc.get("payload_sha256", ""))
    stored_receipt_hash = str(doc.get("receipt_sha256", ""))
    if len(stored_payload_hash) != 64 or len(stored_receipt_hash) != 64:
        return {"valid": False, "reason": "Invalid SHA-256 hash format."}

    try:
        computed_payload_hash = _canonical_sha256(payload)
        envelope_for_hash = {k: v for k, v in doc.items() if k != "receipt_sha256"}
        computed_receipt_hash = _canonical_sha256(envelope_for_hash)
    except Exception as exc:
        return {"valid": False, "reason": f"Non-finite or invalid receipt contents: {exc}"}

    payload_ok = hmac.compare_digest(stored_payload_hash, computed_payload_hash)
    receipt_ok = hmac.compare_digest(stored_receipt_hash, computed_receipt_hash)
    all_passed = bool(payload.get("all_invariants_passed") is True)
    owner_ok = validate_owner_sovereign_contract(doc.get("owner_sovereign", {}))
    invariants_total = int(payload.get("invariants_total", 0))
    invariants_passed = int(payload.get("invariants_passed", 0))

    valid = bool(
        payload_ok
        and receipt_ok
        and all_passed
        and owner_ok
        and invariants_total >= 12
        and invariants_passed == invariants_total
    )
    return {
        "valid": valid,
        "schema_version": doc.get("schema_version"),
        "payload_sha256_match": payload_ok,
        "receipt_sha256_match": receipt_ok,
        "all_invariants_passed": all_passed,
        "invariants_passed": invariants_passed,
        "invariants_total": invariants_total,
        "owner_sovereign_valid": owner_ok,
        "payload_sha256": stored_payload_hash,
        "receipt_sha256": stored_receipt_hash,
    }


def certify_arc_synthesis_engine(
    *,
    out_path: Path | str | None = None,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Run full 14-invariant mathematical & end-to-end certification (< 2.0s) and seal SHA-256 receipt."""
    t0 = time.perf_counter()
    s_int = _assert_int_range(seed, 0, 2**31 - 1, "seed")
    checks: dict[str, bool] = {}

    # ------------------------------------------------------------------
    # Inv 01: >= 25 Typed DSL Primitives Pure, Deterministic & Bounded
    # ------------------------------------------------------------------
    sample = np.array([[1, 0, 2, 5, 0, 2, 0], [0, 1, 0, 5, 2, 0, 1], [2, 0, 1, 5, 0, 1, 2]], dtype=np.int8)
    sample_before = sample.copy()
    prims_ok = len(ALL_PRIMITIVE_NAMES) >= 35 and len(UNARY_PRIMITIVE_SPECS) >= 25
    for spec in UNARY_PRIMITIVE_SPECS:
        o1 = spec.fn(sample)
        o2 = spec.fn(sample)
        if not (
            isinstance(o1, np.ndarray)
            and o1.dtype == np.int8
            and o1.ndim == 2
            and grid_exact_equal(o1, o2)
            and int(o1.min()) >= 0
            and int(o1.max()) <= 9
        ):
            prims_ok = False
            break
    checks["inv01_dsl_primitive_library_ge_25_and_pure_deterministic"] = bool(
        prims_ok and grid_exact_equal(sample, sample_before)
    )

    # ------------------------------------------------------------------
    # Inv 02: Exact 8-Element Dihedral D4 Group Closure, Distinctness & Inverses
    # ------------------------------------------------------------------
    asym = np.array([[1, 2, 3], [4, 5, 0], [7, 8, 9]], dtype=np.int8)
    d4_outputs = {name: fn(asym) for name, fn in D4_FUNCS.items()}
    d4_sigs = {name: (arr.shape, arr.tobytes(order="C")) for name, arr in d4_outputs.items()}
    sig_to_name = {sig: name for name, sig in d4_sigs.items()}
    distinct_ok = len(sig_to_name) == 8
    inverses_ok = all(
        grid_exact_equal(D4_FUNCS[D4_INVERSES[n]](D4_FUNCS[n](asym)), asym) for n in D4_GROUP_NAMES
    )
    closure_ok = True
    for g1 in D4_GROUP_NAMES:
        for g2 in D4_GROUP_NAMES:
            comp = D4_FUNCS[g1](D4_FUNCS[g2](asym))
            if (comp.shape, comp.tobytes(order="C")) not in sig_to_name:
                closure_ok = False
                break
    checks["inv02_d4_dihedral_group_8_elements_cayley_closure_and_inverses"] = bool(
        distinct_ok and inverses_ok and closure_ok
    )

    # ------------------------------------------------------------------
    # Inv 03: Exact 4- vs 8-Connected Component Extraction & Hole Topology
    # ------------------------------------------------------------------
    diag_grid = np.array(
        [
            [2, 0, 3, 3, 3],
            [0, 2, 3, 0, 3],
            [0, 0, 3, 3, 3],
        ],
        dtype=np.int8,
    )
    objs4 = extract_connected_components(diag_grid, connectivity=4, monochrome=True)
    objs8 = extract_connected_components(diag_grid, connectivity=8, monochrome=True)
    c2_objs4 = [o for o in objs4 if o.color == 2]
    c2_objs8 = [o for o in objs8 if o.color == 2]
    c3_objs4 = [o for o in objs4 if o.color == 3]
    checks["inv03_connected_components_4_vs_8_and_enclosed_hole_topology"] = bool(
        len(c2_objs4) == 2
        and len(c2_objs8) == 1
        and len(c3_objs4) == 1
        and c3_objs4[0].hole_count == 1
        and c3_objs4[0].area == 8
        and c3_objs4[0].is_rectangular is False
    )

    # ------------------------------------------------------------------
    # Inv 04: Physics, Morphology, Rays, Symmetry & Split-Grid Semantics
    # ------------------------------------------------------------------
    g_ring = np.array([[0, 4, 0, 4, 0], [0, 0, 0, 0, 0], [0, 4, 0, 4, 0]], dtype=np.int8)
    rays = dsl_connect_same_color_rays(g_ring)
    filled = dsl_fill_enclosed_holes(rays)
    hollow = dsl_outline_objects(filled)
    checks["inv04_rays_hole_fill_outline_duality_and_split_halves"] = bool(
        int(filled[1, 2]) == 4
        and int(hollow[1, 2]) == 0
        and grid_exact_equal(hollow, rays)
        and int(dsl_xor_halves(np.array([[1, 0, 5, 1, 1], [0, 1, 5, 0, 1]], dtype=np.int8)).sum()) == 1
    )

    # ------------------------------------------------------------------
    # Inv 05: Full 16-Task Genuine Unseen-Test ARC Benchmark (16/16 in < 1.5s)
    # ------------------------------------------------------------------
    bench = run_arc_benchmark_suite(max_depth=3, use_d4_tta=False)
    # Verify every benchmark task has a genuinely unseen test grid distinct from all train inputs
    unseen_distinct_ok = True
    for task in ARC_BENCHMARK_SUITE:
        train_in_sigs = {grid_sha256(np.asarray(x, dtype=np.int8)) for x, _ in task.train_pairs}
        test_in_sig = grid_sha256(np.asarray(task.test_input, dtype=np.int8))
        if test_in_sig in train_in_sigs:
            unseen_distinct_ok = False
            break
    checks["inv05_arc_16task_unseen_test_100pct_accuracy_under_1_5s"] = bool(
        bench["tasks_total"] == 16
        and bench["tasks_unseen_test_exact"] == 16
        and bench["perfect_unseen_generalization"] is True
        and bench["elapsed_ms"] < 1500.0
        and unseen_distinct_ok
    )

    # ------------------------------------------------------------------
    # Inv 06: Observational-Equivalence Pruning Soundness & Factor > 0.30
    # ------------------------------------------------------------------
    checks["inv06_observational_equivalence_pruning_active_and_effective"] = bool(
        bench["total_oe_pruned"] > 100 and bench["aggregate_oe_pruning_factor"] >= 0.30
    )

    # ------------------------------------------------------------------
    # Inv 07: MDL Occam's Razor Prefers Abstract Primitives Over Memorization
    # ------------------------------------------------------------------
    t01 = ARC_BENCHMARK_BY_ID["arc_01_rot90_swap_colors"]
    s01 = synthesize_grid_program(t01.train_pairs, test_input=t01.test_input, max_depth=2)
    checks["inv07_mdl_prefers_abstract_swap_over_memorized_color_table"] = bool(
        s01["solved"]
        and "swap_nonzero_colors" in s01["best_program_str"]
        and "recolor_map" not in s01["best_program_str"]
        and grid_exact_equal(
            np.asarray(s01["predicted_test_grid"], dtype=np.int8),
            np.asarray(t01.test_output, dtype=np.int8),
        )
    )

    # ------------------------------------------------------------------
    # Inv 08: Structural Zero-Leakage of test_output in Synthesizer Signature
    # ------------------------------------------------------------------
    synth_params = set(inspect.signature(synthesize_grid_program).parameters.keys())
    tta_params = set(inspect.signature(synthesize_with_d4_tta).parameters.keys())
    checks["inv08_zero_test_output_leakage_structural_isolation"] = bool(
        "test_output" not in synth_params
        and "test_outputs" not in synth_params
        and "test_output" not in tta_params
    )

    # ------------------------------------------------------------------
    # Inv 09: Depth-3 Compositional Synthesis Verified on Unseen Tests
    # ------------------------------------------------------------------
    t15_row = next(r for r in bench["tasks"] if r["task_id"] == "arc_15_crop_flip_h_upscale_3x")
    t16_row = next(r for r in bench["tasks"] if r["task_id"] == "arc_16_or_halves_complete_v_sym_rot90")
    checks["inv09_depth3_compositional_programs_generalize_bit_exact"] = bool(
        t15_row["unseen_test_exact_match"] is True
        and t15_row["program_depth"] == 3
        and t16_row["unseen_test_exact_match"] is True
        and t16_row["program_depth"] == 3
    )

    # ------------------------------------------------------------------
    # Inv 10: Exact 8-Way D4 Dihedral TTA Unanimous Consensus Invariance
    # ------------------------------------------------------------------
    tta_task_ids = (
        "arc_01_rot90_swap_colors",
        "arc_02_fill_holes_gravity_down",
        "arc_05_xor_halves_separator",
        "arc_07_connect_rays_fill_holes",
    )
    tta_all_8_of_8 = True
    tta_exact_count = 0
    for tid in tta_task_ids:
        tk = ARC_BENCHMARK_BY_ID[tid]
        tres = synthesize_with_d4_tta(tk.train_pairs, tk.test_input, max_depth=2)
        gt = np.asarray(tk.test_output, dtype=np.int8)
        pred = np.asarray(tres["consensus_grid"], dtype=np.int8) if tres["consensus_grid"] is not None else None
        is_exact = bool(pred is not None and grid_exact_equal(pred, gt))
        if is_exact:
            tta_exact_count += 1
        if not (tres["unanimous_d4_consensus"] and is_exact):
            tta_all_8_of_8 = False
    checks["inv10_d4_dihedral_tta_8way_unanimous_consensus_invariance"] = bool(
        tta_all_8_of_8 and tta_exact_count == len(tta_task_ids)
    )

    # ------------------------------------------------------------------
    # Inv 11: Conditional Object-Filter & Learned Color-Bijection Generalization
    # ------------------------------------------------------------------
    t11_row = next(r for r in bench["tasks"] if r["task_id"] == "arc_11_flip_v_color_bijection")
    t14_row = next(r for r in bench["tasks"] if r["task_id"] == "arc_14_filter_hollow_objects_keep")
    checks["inv11_conditional_object_filter_and_color_bijection_verified"] = bool(
        t11_row["unseen_test_exact_match"] is True
        and "recolor_map" in t11_row["synthesized_program"]
        and t14_row["unseen_test_exact_match"] is True
        and "filter_objects(has_enclosed_hole" in t14_row["synthesized_program"]
    )

    # ------------------------------------------------------------------
    # Inv 12: OpenAI Tool Schema & All 5 Actions Wired & Executable
    # ------------------------------------------------------------------
    schema = get_openai_tool_schema()
    schema_actions = schema["function"]["parameters"]["properties"]["action"]["enum"]
    r_syn = dispatch_arc_grid_dsl_synthesis(
        {
            "action": "synthesize_grid_program",
            "params": {
                "train_pairs": [
                    {"input": [[1, 0], [0, 2]], "output": [[0, 1], [2, 0]]},
                    {"input": [[3, 4], [0, 0]], "output": [[4, 3], [0, 0]]},
                ],
                "test_input": [[5, 6], [7, 0]],
                "max_depth": 1,
            },
        }
    )
    r_app = dispatch_arc_grid_dsl_synthesis(
        {"action": "apply_dsl_program", "params": {"grid": [[1, 2], [3, 4]], "program": ["rot90", "flip_h"]}}
    )
    r_ana = dispatch_arc_grid_dsl_synthesis(
        {"action": "analyze_grid_objects", "params": {"grid": [[1, 1, 0], [1, 0, 2]], "connectivity": 4}}
    )
    r_ben = dispatch_arc_grid_dsl_synthesis(
        {"action": "run_arc_benchmark_suite", "params": {"task_ids": ["arc_05_xor_halves_separator"]}}
    )
    checks["inv12_openai_tool_schema_and_all_5_actions_dispatch"] = bool(
        tuple(schema_actions) == VALID_ACTIONS
        and schema["type"] == "function"
        and r_syn.get("ok") is True
        and r_syn.get("solved") is True
        and r_app.get("ok") is True
        and r_ana.get("ok") is True
        and r_ben.get("ok") is True
    )

    # ------------------------------------------------------------------
    # Inv 13: Fail-Closed Security (params=None, Invalid Types & Strict JSON)
    # ------------------------------------------------------------------
    bad_none_dict = dispatch_arc_grid_dsl_synthesis({"action": "run_arc_benchmark_suite", "params": None})
    bad_none_kw = dispatch_arc_grid_dsl_synthesis({"action": "run_arc_benchmark_suite"}, params=None)
    bad_action = dispatch_arc_grid_dsl_synthesis({"action": "unknown_evil_op", "params": {}})
    bad_color = dispatch_arc_grid_dsl_synthesis({"action": "analyze_grid_objects", "params": {"grid": [[1, 12]]}})
    bad_bool = dispatch_arc_grid_dsl_synthesis({"action": "analyze_grid_objects", "params": {"grid": [[True, 0]]}})
    bad_jagged = dispatch_arc_grid_dsl_synthesis({"action": "analyze_grid_objects", "params": {"grid": [[1, 2], [3]]}})
    checks["inv13_fail_closed_security_params_none_and_strict_finite_json"] = bool(
        bad_none_dict.get("ok") is False
        and bad_none_kw.get("ok") is False
        and bad_action.get("ok") is False
        and bad_color.get("ok") is False
        and bad_bool.get("ok") is False
        and bad_jagged.get("ok") is False
    )

    # ------------------------------------------------------------------
    # Inv 14: Owner-Sovereign Zero Weight Mutation & Contract Integrity
    # ------------------------------------------------------------------
    contract = owner_sovereign_contract()
    checks["inv14_owner_sovereign_zero_weight_mutation_and_receipt_integrity"] = bool(
        validate_owner_sovereign_contract(contract)
        and contract["base_weight_mutation"] == 0.0
        and contract["hard_override_triggered"] is False
    )

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    invariants_total = len(checks)
    invariants_passed = sum(1 for v in checks.values() if v)
    all_passed = invariants_passed == invariants_total

    summary = {
        "dsl_unary_primitives_count": len(UNARY_PRIMITIVE_SPECS),
        "dsl_total_primitives_count": len(ALL_PRIMITIVE_NAMES),
        "d4_group_order": len(D4_GROUP_NAMES),
        "benchmark_tasks_total": bench["tasks_total"],
        "benchmark_unseen_test_exact": f"{bench['tasks_unseen_test_exact']}/{bench['tasks_total']}",
        "benchmark_unseen_test_accuracy": bench["unseen_test_accuracy"],
        "benchmark_elapsed_ms": bench["elapsed_ms"],
        "benchmark_total_candidates_evaluated": bench["total_candidates_evaluated"],
        "benchmark_total_oe_pruned": bench["total_oe_pruned"],
        "benchmark_total_shape_gated": bench["total_shape_gated"],
        "benchmark_oe_pruning_factor": bench["aggregate_oe_pruning_factor"],
        "d4_tta_verified_tasks": f"{tta_exact_count}/{len(tta_task_ids)}",
        "d4_tta_all_unanimous_8_of_8": tta_all_8_of_8,
        "depth3_task15_program": t15_row["synthesized_program"],
        "depth3_task16_program": t16_row["synthesized_program"],
        "color_bijection_task11_program": t11_row["synthesized_program"],
        "object_filter_task14_program": t14_row["synthesized_program"],
        "cert_elapsed_ms": elapsed_ms,
        "base_weight_mutation": 0.0,
    }

    payload = {
        "ok": True,
        "verified": all_passed,
        "all_invariants_passed": all_passed,
        "invariants_passed": invariants_passed,
        "invariants_total": invariants_total,
        "checks": checks,
        "summary": summary,
        "elapsed_ms": elapsed_ms,
        "seed": s_int,
        "schema_version": SCHEMA_VERSION,
        "module": MODULE_NAME,
        "module_version": MODULE_VERSION,
        "tool_number": TOOL_NUMBER,
        "engine_number": ENGINE_NUMBER,
        "engine_id": ENGINE_ID,
        "wave": WAVE_TAG,
        "base_weight_mutation": 0.0,
    }

    payload_sha256 = _canonical_sha256(payload)
    receipt: dict[str, Any] = {
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "module": MODULE_NAME,
        "module_version": MODULE_VERSION,
        "tool_number": TOOL_NUMBER,
        "engine_number": ENGINE_NUMBER,
        "engine_id": ENGINE_ID,
        "wave": WAVE_TAG,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "owner_sovereign": owner_sovereign_contract(),
        "payload": payload,
        "payload_sha256": payload_sha256,
    }
    receipt["receipt_sha256"] = _canonical_sha256(receipt)

    if out_path is not None:
        out_p = Path(out_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(_strict_dumps(receipt, indent=2) + "\n", encoding="utf-8")

    return receipt


# ---------------------------------------------------------------------------
# Subsystem 6: OpenAI Tool Schema & Unified Fail-Closed Dispatcher
# ---------------------------------------------------------------------------

ARC_GRID_DSL_SYNTHESIS_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "arc_grid_dsl_synthesis_engine",
        "description": (
            "Tool #113 / Super-Engine #67: ARC-AGI Abstract Visual-Spatial Reasoning, "
            "Compositional 2D Grid-DSL Program Induction (39 typed primitives, O(1) "
            "Observational Equivalence pruning, MDL Occam's-razor ranking, learned color "
            "bijections, conditional object filters) & Exact D4 Dihedral Test-Time "
            "Augmentation Majority-Vote Synthesis Engine."
        ),
        "parameters": {
            "type": "object",
            "additionalProperties": False,
            "required": ["action"],
            "properties": {
                "action": {
                    "type": "string",
                    "enum": list(VALID_ACTIONS),
                    "description": (
                        "Operation to execute: synthesize_grid_program, apply_dsl_program, "
                        "analyze_grid_objects, run_arc_benchmark_suite, or certify_arc_synthesis_engine."
                    ),
                },
                "params": {
                    "type": "object",
                    "description": "Action-specific parameters.",
                    "additionalProperties": True,
                },
            },
        },
    },
}

OPENAI_TOOL_SCHEMA: dict[str, Any] = ARC_GRID_DSL_SYNTHESIS_TOOL_SCHEMA
TOOL_SCHEMA: dict[str, Any] = ARC_GRID_DSL_SYNTHESIS_TOOL_SCHEMA


def get_openai_tool_schema() -> dict[str, Any]:
    return copy.deepcopy(OPENAI_TOOL_SCHEMA)


_DEFAULT_CERT_CACHE: dict[str, Any] | None = None


def _set_default_cert_cache(cert: dict[str, Any]) -> None:
    global _DEFAULT_CERT_CACHE
    _DEFAULT_CERT_CACHE = cert


def _check_allowed_keys(p_dict: Mapping[str, Any], allowed: set[str], action_name: str) -> None:
    extra = set(p_dict.keys()) - allowed
    if extra:
        raise ARCGridDSLError(f"Unsupported parameters for {action_name}: {sorted(extra)}")


def dispatch_arc_grid_dsl_synthesis(
    arguments: Mapping[str, Any] | str,
    params: Any = _UNSET,
) -> dict[str, Any]:
    """Fail-closed OpenAI tool dispatcher for Tool #113 / Super-Engine #67."""
    action_name = ""
    try:
        if isinstance(arguments, str):
            if len(arguments.encode("utf-8")) > MAX_JSON_ARG_BYTES:
                raise ARCGridDSLError("JSON arguments exceed MAX_JSON_ARG_BYTES.")
            parsed_args = json.loads(arguments)
        elif isinstance(arguments, Mapping):
            parsed_args = dict(arguments)
        else:
            raise ARCGridDSLError("arguments must be a JSON string or mapping.")

        if not isinstance(parsed_args, dict):
            raise ARCGridDSLError("arguments root must be a JSON object.")

        if "action" not in parsed_args:
            raise ARCGridDSLError("Missing required 'action' field.")
        if not isinstance(parsed_args["action"], str):
            raise ARCGridDSLError("action must be a string.")
        action_name = parsed_args["action"].strip()
        if action_name not in VALID_ACTIONS:
            raise ARCGridDSLError(f"Unknown action {action_name!r}. Valid: {list(VALID_ACTIONS)}")

        # Fail closed on explicit params=None whether passed as keyword/arg OR inside arguments dict!
        if params is not _UNSET:
            if params is None:
                raise ARCGridDSLError("params must be a JSON object or JSON string, not null.")
            raw_params = params
        elif "params" in parsed_args:
            raw_params = parsed_args["params"]
            if raw_params is None:
                raise ARCGridDSLError("params must be a JSON object or JSON string, not null.")
        else:
            raw_params = {k: v for k, v in parsed_args.items() if k != "action"}

        if isinstance(raw_params, str):
            if len(raw_params.encode("utf-8")) > MAX_JSON_ARG_BYTES:
                raise ARCGridDSLError("JSON params exceed MAX_JSON_ARG_BYTES.")
            p_dict = json.loads(raw_params) if raw_params.strip() else {}
        elif isinstance(raw_params, Mapping):
            p_dict = dict(raw_params)
        else:
            raise ARCGridDSLError("params must be a JSON object or JSON string.")

        if not isinstance(p_dict, dict):
            raise ARCGridDSLError("params must decode to a JSON object.")

        _validate_input_structure(parsed_args)
        _validate_input_structure(p_dict)

        if action_name == "synthesize_grid_program":
            _check_allowed_keys(
                p_dict,
                {
                    "train_pairs",
                    "test_input",
                    "max_depth",
                    "use_d4_tta",
                    "enable_color_bijection",
                    "enable_object_filter",
                    "top_k",
                },
                action_name,
            )
            if "train_pairs" not in p_dict:
                raise ARCGridDSLError("synthesize_grid_program requires 'train_pairs'.")
            use_tta = _assert_bool(p_dict.get("use_d4_tta", False), "use_d4_tta")
            max_depth = _assert_int_range(p_dict.get("max_depth", 3), 1, MAX_SEARCH_DEPTH, "max_depth")
            en_cmap = _assert_bool(p_dict.get("enable_color_bijection", True), "enable_color_bijection")
            en_filt = _assert_bool(p_dict.get("enable_object_filter", True), "enable_object_filter")
            top_k = _assert_int_range(p_dict.get("top_k", 5), 1, 20, "top_k")

            res = synthesize_grid_program(
                p_dict["train_pairs"],
                test_input=p_dict.get("test_input"),
                max_depth=max_depth,
                enable_color_bijection=en_cmap,
                enable_object_filter=en_filt,
                top_k=top_k,
            )
            if use_tta:
                if p_dict.get("test_input") is None:
                    raise ARCGridDSLError("use_d4_tta=True requires 'test_input'.")
                res["d4_tta"] = synthesize_with_d4_tta(
                    p_dict["train_pairs"],
                    p_dict["test_input"],
                    max_depth=max_depth,
                    enable_color_bijection=en_cmap,
                    enable_object_filter=en_filt,
                )

        elif action_name == "apply_dsl_program":
            _check_allowed_keys(p_dict, {"grid", "program", "return_trace"}, action_name)
            if "grid" not in p_dict or "program" not in p_dict:
                raise ARCGridDSLError("apply_dsl_program requires 'grid' and 'program'.")
            ret_trace = _assert_bool(p_dict.get("return_trace", True), "return_trace")
            applied = apply_dsl_program(p_dict["grid"], p_dict["program"], return_trace=True)
            assert isinstance(applied, dict)
            if not ret_trace:
                applied.pop("trace", None)
            res = applied

        elif action_name == "analyze_grid_objects":
            _check_allowed_keys(p_dict, {"grid", "connectivity", "monochrome"}, action_name)
            if "grid" not in p_dict:
                raise ARCGridDSLError("analyze_grid_objects requires 'grid'.")
            res = analyze_grid_objects(
                p_dict["grid"],
                connectivity=p_dict.get("connectivity", 4),
                monochrome=p_dict.get("monochrome", True),
            )

        elif action_name == "run_arc_benchmark_suite":
            _check_allowed_keys(p_dict, {"task_ids", "max_depth", "use_d4_tta"}, action_name)
            res = run_arc_benchmark_suite(
                task_ids=p_dict.get("task_ids"),
                max_depth=p_dict.get("max_depth", 3),
                use_d4_tta=p_dict.get("use_d4_tta", False),
            )

        else:
            # certify_arc_synthesis_engine
            _check_allowed_keys(p_dict, {"out_path", "seed"}, action_name)
            out_arg = p_dict.get("out_path")
            if out_arg is not None and (not isinstance(out_arg, str) or not out_arg.strip()):
                raise ARCGridDSLError("out_path must be a non-empty string path.")
            seed_arg = _assert_int_range(p_dict.get("seed", DEFAULT_SEED), 0, 2**31 - 1, "seed")
            if out_arg is None and seed_arg == DEFAULT_SEED and _DEFAULT_CERT_CACHE is not None:
                cert = _DEFAULT_CERT_CACHE
            else:
                cert = certify_arc_synthesis_engine(out_path=out_arg, seed=seed_arg)
                if out_arg is None and seed_arg == DEFAULT_SEED:
                    _set_default_cert_cache(cert)
            res = {
                "ok": bool(cert["payload"]["all_invariants_passed"]),
                "action": "certify_arc_synthesis_engine",
                "receipt": cert,
                "owner_sovereign": owner_sovereign_contract(),
            }

        clean = _sanitize_for_strict_json(res)
        json.dumps(clean, allow_nan=False)
        return clean
    except (ARCGridDSLError, ValueError, TypeError, json.JSONDecodeError) as exc:
        return _error_response(str(exc), action=action_name, code="VALIDATION_ERROR")


def run_tool(
    arguments: Mapping[str, Any] | str,
    params: Any = _UNSET,
) -> dict[str, Any]:
    return dispatch_arc_grid_dsl_synthesis(arguments, params=params)


def execute_tool(
    arguments: Mapping[str, Any] | str,
    params: Any = _UNSET,
) -> dict[str, Any]:
    return dispatch_arc_grid_dsl_synthesis(arguments, params=params)


# ---------------------------------------------------------------------------
# CLI Entrypoint (`--certify`, `--verify-receipt`, `--schema`, `--action`, `--demo`)
# ---------------------------------------------------------------------------


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=MODULE_NAME,
        description=(
            "Wave-40B — Tool #113 / Super-Engine #67: ARC-AGI Abstract Visual-Spatial "
            "Reasoning, Compositional 2D Grid-DSL Program Induction & Transductive "
            "Test-Time Synthesis Engine"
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
        help="Run full 14-invariant certification and seal audits/arc_grid_dsl_synthesis_cert.json.",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=str(LAB_ROOT / DEFAULT_CERT_REL_PATH),
        help="Output path for certification receipt JSON.",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Deterministic seed.")
    parser.add_argument("--schema", action="store_true", help="Print OpenAI function-calling TOOL_SCHEMA JSON.")
    parser.add_argument("--demo", action="store_true", help="Run concise live verification demo.")
    parser.add_argument("--action", type=str, default="", help="Execute a single tool action via run_tool.")
    parser.add_argument("--params", type=str, default="{}", help="JSON object of action parameters.")
    parser.add_argument(
        "--verify-receipt",
        nargs="?",
        const=str(LAB_ROOT / DEFAULT_CERT_REL_PATH),
        default=None,
        help="Verify canonical SHA-256 integrity of a certification receipt JSON file.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_cli_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.schema or args.command == "schema":
        print(_strict_dumps(get_openai_tool_schema(), indent=2))
        return 0

    if args.verify_receipt is not None or args.command == "verify-receipt":
        target = args.verify_receipt if args.verify_receipt is not None else args.out
        p = Path(target)
        if not p.is_absolute():
            p = LAB_ROOT / p
        verdict = verify_certification_receipt(p)
        print(_strict_dumps(verdict, indent=2))
        return 0 if verdict["valid"] else 1

    if args.certify or args.command == "certify":
        out_p = Path(args.out)
        if not out_p.is_absolute():
            out_p = LAB_ROOT / out_p
        cert = certify_arc_synthesis_engine(out_path=out_p, seed=args.seed)
        verdict = verify_certification_receipt(out_p)
        summary = {
            "schema_version": cert["schema_version"],
            "module": cert["module"],
            "version": cert["module_version"],
            "tool_number": cert["tool_number"],
            "engine_number": cert["engine_number"],
            "engine_id": cert["engine_id"],
            "wave": cert["wave"],
            "out_path": str(out_p),
            "all_invariants_passed": cert["payload"]["all_invariants_passed"],
            "invariants_passed": cert["payload"]["invariants_passed"],
            "invariants_total": cert["payload"]["invariants_total"],
            "receipt_self_verified": verdict["valid"],
            "payload_sha256": cert["payload_sha256"],
            "receipt_sha256": cert["receipt_sha256"],
            "summary": cert["payload"]["summary"],
        }
        print(_strict_dumps(summary, indent=2))
        return 0 if (cert["payload"]["all_invariants_passed"] and verdict["valid"]) else 1

    if args.action or args.command == "run":
        if not args.action:
            print(_strict_dumps(_error_response("Missing --action for run command"), indent=2))
            return 1
        res = run_tool({"action": args.action, "params": args.params})
        print(_strict_dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.demo or args.command == "demo":
        cert = certify_arc_synthesis_engine(out_path=None, seed=args.seed)
        print(_strict_dumps(cert["payload"]["summary"], indent=2))
        return 0 if cert["payload"]["all_invariants_passed"] else 1

    parser.print_help()
    return 0


__all__ = [
    "MODULE_NAME",
    "MODULE_VERSION",
    "WAVE_TAG",
    "TOOL_NUMBER",
    "ENGINE_NUMBER",
    "ENGINE_ID",
    "SCHEMA_VERSION",
    "RECEIPT_SCHEMA_VERSION",
    "DEFAULT_SEED",
    "DEFAULT_CERT_REL_PATH",
    "VALID_ACTIONS",
    "SUPPORTED_ACTIONS",
    "OWNER_SOVEREIGN_CONTRACT",
    "D4_GROUP_NAMES",
    "D4_FUNCS",
    "D4_INVERSES",
    "OBJECT_FILTER_PREDICATES",
    "OBJECT_FILTER_ACTIONS",
    "UNARY_PRIMITIVE_SPECS",
    "PRIMITIVE_REGISTRY",
    "ALL_PRIMITIVE_NAMES",
    "ARC_BENCHMARK_SUITE",
    "ARC_BENCHMARK_BY_ID",
    "ARCGridDSLError",
    "GridObject",
    "DSLPrimitiveSpec",
    "ARCBenchmarkTask",
    "owner_sovereign_contract",
    "validate_owner_sovereign_contract",
    "validate_grid",
    "grid_to_list",
    "grid_exact_equal",
    "grid_sha256",
    "extract_connected_components",
    "analyze_grid_objects",
    "dsl_identity",
    "dsl_rot90",
    "dsl_rot180",
    "dsl_rot270",
    "dsl_flip_h",
    "dsl_flip_v",
    "dsl_transpose",
    "dsl_anti_transpose",
    "dsl_crop_nonzero",
    "dsl_crop_largest_object",
    "dsl_crop_smallest_object",
    "dsl_crop_rarest_color_object",
    "dsl_keep_largest_object",
    "dsl_keep_rarest_color",
    "dsl_upscale_2x",
    "dsl_upscale_3x",
    "dsl_tile_2x2",
    "dsl_mirror_concat_h",
    "dsl_mirror_concat_v",
    "dsl_mirror_tile_2x2",
    "dsl_gravity_down",
    "dsl_gravity_up",
    "dsl_gravity_left",
    "dsl_gravity_right",
    "dsl_fill_enclosed_holes",
    "dsl_outline_objects",
    "dsl_recolor_most_to_least",
    "dsl_swap_nonzero_colors",
    "dsl_invert_binary_mask",
    "dsl_complete_h_symmetry",
    "dsl_complete_v_symmetry",
    "dsl_complete_hv_symmetry",
    "dsl_connect_same_color_rays",
    "dsl_overlay_max",
    "dsl_xor_halves",
    "dsl_and_halves",
    "dsl_or_halves",
    "dsl_recolor_map",
    "dsl_filter_objects",
    "normalize_dsl_step",
    "compute_program_mdl_bits",
    "format_program_string",
    "apply_dsl_step",
    "apply_dsl_program",
    "synthesize_grid_program",
    "synthesize_with_d4_tta",
    "run_arc_benchmark_suite",
    "verify_certification_receipt",
    "certify_arc_synthesis_engine",
    "ARC_GRID_DSL_SYNTHESIS_TOOL_SCHEMA",
    "OPENAI_TOOL_SCHEMA",
    "TOOL_SCHEMA",
    "get_openai_tool_schema",
    "dispatch_arc_grid_dsl_synthesis",
    "run_tool",
    "execute_tool",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
