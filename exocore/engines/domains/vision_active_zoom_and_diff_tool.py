#!/usr/bin/env python3
"""Tool #36: Active Vision Crop-Zoom (PyVision/ZoomEye) + Set-of-Mark Grid Overlay +
Programmatic Visual-Diff Verification Loop & Monotonic Polish Guard.

100% deterministic, zero-fabrication multimodal vision-tool oracle built on Python
stdlib + NumPy + optional Pillow (with a full pure-Python stdlib PNG encoder/decoder
fallback using `zlib` + `struct` + `binascii.crc32`, plus a pure-NumPy 5x7 crisp
bitmap font renderer, RLE scanline connected-component detector, separable Gaussian
& uniform windowed SSIM, Zuiderveld CLAHE, percentile autocontrast, and unsharp-mask
edge boost). ZERO SciPy, ZERO OpenCV, ZERO eval/exec/compile/__import__, strict
sandbox containment (`work_base_dir`), decompression-bomb caps, and canonical SHA-256
receipts with tamper verification.

Grounded in verified 2025-2026 multimodal accuracy multipliers:
  - PyVision (arXiv:2507.07998): programmatic active visual search & crop-zoom
  - ZoomEye (arXiv:2411.16044): tree-guided high-resolution regional magnification
  - Set-of-Mark (arXiv:2310.11441): discrete alphanumeric grid & numbered mark IDs
  - ChartMimic / UI2Code^N: deterministic pixel/SSIM render-diff verification +
    monotonic rollback guard (`VisualPolishGuard`)

Modes:
  1. `overlay_grid_and_som`:
     Draws a crisp labeled alphanumeric coordinate grid (`A1..H8`) and/or numbered
     Set-of-Mark bounding boxes (`[M1..Mk]`) from caller-supplied boxes or automatic
     pure-NumPy connected-component high-contrast UI/schematic region detection.
     Returns annotated base64 PNG, exact `region_catalog` (`mark_id -> pixel &
     normalized bbox, centroid, area, grid_ref`), `grid_spec`, and SHA-256 receipt.

  2. `active_crop_zoom`:
     Crops any grid cell/range (`"B2:D4"`), normalized bbox `[x0, y0, x1, y1]`,
     pixel bbox, or catalog `mark_id` with exact boundary clamping, upscales
     (`1x..8x`, nearest/bilinear in pure NumPy or optional PIL), optionally applies
     percentile autocontrast or Zuiderveld CLAHE and Gaussian unsharp-mask edge
     boost, and returns zoomed base64 PNG + exact reversible 3x3 source-to-crop &
     crop-to-source affine coordinate transform + SHA-256 receipt.

  3. `programmatic_visual_diff`:
     Compares `reference` PNG vs `candidate` PNG deterministically: computes exact
     MSE, MAE, PSNR (dB), Mean Structural Similarity (SSIM, Gaussian 11x11 sigma=1.5
     or uniform box window in pure NumPy), and `pct_pixels_changed` above threshold;
     clusters differing pixels into top-K discrete bounding boxes (`diff_regions`);
     renders a crisp red numbered Set-of-Mark diff overlay PNG (`[D1..Dk]`); and
     optionally advances a stateful `VisualPolishGuard` monotonic rollback gate
     sealed with a canonical SHA-256 receipt.
"""
from __future__ import annotations

import base64
import binascii
import copy
import hashlib
import io
import json
import math
import re
import struct
import zlib
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

try:
    from PIL import Image as _PILImage  # type: ignore[import-not-found]

    _HAS_PIL = True
except Exception:
    _PILImage = None  # type: ignore[assignment]
    _HAS_PIL = False


# ===========================================================================
# Strict Safety & Resource Caps
# ===========================================================================
MAX_IMAGE_DIM = 8_192
MAX_IMAGE_PIXELS = 16_777_216  # 16 MP hard cap (prevents decompression bombs)
MAX_PNG_BYTES = 32 * 1024 * 1024  # 32 MiB encoded PNG cap
MAX_BASE64_CHARS = 48_000_000
MAX_GRID_DIVISIONS = 26  # A..Z, 1..26
MAX_MARKS = 128
MAX_DIFF_REGIONS = 128
MAX_SCALE_FACTOR = 8.0
PSNR_EXACT_ZERO_CAP_DB = 300.0
_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_GRID_REF_RE = re.compile(r"^\s*([A-Za-z]+)(\d+)(?:\s*:\s*([A-Za-z]+)(\d+))?\s*$")
_DATA_URI_PREFIX_RE = re.compile(r"^data:image/[a-zA-Z0-9.+-]+;base64,", re.IGNORECASE)
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")


# ===========================================================================
# OpenAI Function-Calling Tool Schema
# ===========================================================================
VISION_ACTIVE_ZOOM_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "vision_active_zoom_and_diff_tool",
        "description": (
            "100% deterministic Active Vision Crop-Zoom (PyVision/ZoomEye), Set-of-Mark "
            "Alphanumeric Coordinate Grid Overlay, and Programmatic Visual-Diff Verification "
            "Loop with Monotonic SSIM Polish Guard (pure Python stdlib + NumPy + optional "
            "Pillow with full stdlib PNG codec fallback; zero SciPy, zero eval/exec). "
            "Modes: "
            "`overlay_grid_and_som` (draw A1..H8 alphanumeric grid and/or numbered [M1..Mk] "
            "Set-of-Mark bounding boxes via caller boxes or pure-NumPy connected-component "
            "UI/schematic region detector, returning annotated base64 PNG + exact "
            "region_catalog mapping mark_id -> pixel/normalized bbox, centroid, area, grid_ref), "
            "`active_crop_zoom` (crop grid cell/range like 'B2:D4', normalized bbox, pixel bbox, "
            "or mark_id with boundary clamping, 2x-4x nearest/bilinear upscale, optional "
            "percentile autocontrast/CLAHE + unsharp-mask edge boost, returning zoomed base64 "
            "PNG + exact reversible 3x3 source-to-crop affine transform), "
            "`programmatic_visual_diff` (deterministic reference vs candidate PNG diff with "
            "exact MSE, PSNR dB, Gaussian/uniform windowed SSIM, pct_pixels_changed, clustered "
            "top-K diff_regions, red numbered [D1..Dk] diff overlay PNG, and optional "
            "VisualPolishGuard monotonic SSIM rollback gate + canonical SHA-256 receipt)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "mode": {
                    "type": "string",
                    "enum": [
                        "overlay_grid_and_som",
                        "active_crop_zoom",
                        "programmatic_visual_diff",
                    ],
                    "description": "Active vision / visual-diff verification mode.",
                },
                "params": {
                    "type": "object",
                    "description": "Mode-specific parameters (base64 PNG or sandboxed image_path, grid/crop/diff options).",
                },
            },
            "required": ["mode", "params"],
        },
    },
}


# ===========================================================================
# Shared Validation, JSON Sanitization & Canonical SHA-256 Receipts
# ===========================================================================
def _as_strict_int(
    val: Any,
    name: str,
    *,
    min_val: int | None = None,
    max_val: int | None = None,
) -> int:
    if isinstance(val, bool) or val is None:
        raise ValueError(f"Parameter '{name}' must be an integer, got {type(val).__name__}")
    if isinstance(val, int):
        out = val
    elif isinstance(val, float) and math.isfinite(val) and val.is_integer():
        out = int(val)
    elif isinstance(val, str) and val.strip():
        out = int(val.strip(), 10)
    else:
        raise ValueError(f"Parameter '{name}' must be an integer, got {val!r}")
    if min_val is not None and out < min_val:
        raise ValueError(f"Parameter '{name}' must be >= {min_val}, got {out}")
    if max_val is not None and out > max_val:
        raise ValueError(f"Parameter '{name}' must be <= {max_val}, got {out}")
    return out


def _as_strict_float(
    val: Any,
    name: str,
    *,
    min_val: float | None = None,
    max_val: float | None = None,
) -> float:
    if isinstance(val, bool) or val is None:
        raise ValueError(f"Parameter '{name}' must be a finite float, got {type(val).__name__}")
    try:
        out = float(val)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Parameter '{name}' must be a finite float, got {val!r}") from exc
    if not math.isfinite(out):
        raise ValueError(f"Parameter '{name}' must be finite, got {val!r}")
    if min_val is not None and out < min_val:
        raise ValueError(f"Parameter '{name}' must be >= {min_val}, got {out}")
    if max_val is not None and out > max_val:
        raise ValueError(f"Parameter '{name}' must be <= {max_val}, got {out}")
    return out


def _as_strict_bool(val: Any, name: str) -> bool:
    if isinstance(val, bool):
        return val
    raise ValueError(f"Parameter '{name}' must be a boolean, got {type(val).__name__}")


def _to_json_safe(obj: Any, _depth: int = 0) -> Any:
    if _depth > 64:
        raise ValueError("Maximum nesting depth exceeded during JSON serialization")
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        if not math.isfinite(f):
            raise ValueError(f"Non-finite numeric value encountered in response: {f!r}")
        if f == 0.0:
            return 0.0
        return f
    if isinstance(obj, np.ndarray):
        return _to_json_safe(obj.tolist(), _depth + 1)
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (bytes, bytearray, memoryview)):
        return base64.b64encode(bytes(obj)).decode("ascii")
    if isinstance(obj, Mapping):
        return {str(k): _to_json_safe(v, _depth + 1) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(v, _depth + 1) for v in obj]
    if isinstance(obj, (set, frozenset)):
        return sorted(_to_json_safe(v, _depth + 1) for v in obj)
    return str(obj)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canonical_json_bytes(payload: Mapping[str, Any]) -> bytes:
    cleaned = _to_json_safe(dict(payload))
    return json.dumps(
        cleaned,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def compute_receipt_sha256(payload: Mapping[str, Any]) -> str:
    """Compute canonical SHA-256 hex digest over all fields except `receipt_sha256`."""
    body = {k: v for k, v in payload.items() if k != "receipt_sha256"}
    return _sha256_bytes(_canonical_json_bytes(body))


def seal_receipt_sha256(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Return a JSON-clean copy of `payload` sealed with canonical `receipt_sha256`."""
    cleaned = _to_json_safe({k: v for k, v in payload.items() if k != "receipt_sha256"})
    cleaned["receipt_sha256"] = compute_receipt_sha256(cleaned)
    return cleaned


def verify_receipt_detailed(receipt: Mapping[str, Any]) -> tuple[bool, str]:
    """Verify a canonical SHA-256 receipt; returns `(is_valid, reason)`."""
    if not isinstance(receipt, Mapping):
        return False, "Receipt must be a mapping."
    claimed = receipt.get("receipt_sha256")
    if not isinstance(claimed, str) or not _SHA256_HEX_RE.match(claimed):
        return False, "Missing or malformed 64-char lowercase hex 'receipt_sha256'."
    try:
        expected = compute_receipt_sha256(receipt)
    except Exception as exc:
        return False, f"Failed to canonicalize receipt body: {type(exc).__name__}: {exc}"
    if claimed != expected:
        return False, f"SHA-256 mismatch: claimed={claimed}, expected={expected}."
    return True, "verified"


def verify_receipt_sha256(receipt: Mapping[str, Any]) -> bool:
    """Return True iff `receipt['receipt_sha256']` matches canonical SHA-256 of body."""
    ok, _ = verify_receipt_detailed(receipt)
    return ok


# ===========================================================================
# Strict Path Sandboxing (`work_base_dir`)
# ===========================================================================
def _default_work_base_dir() -> Path:
    """Default allowed base directory strictly inside the lab workspace (never host `/`)."""
    return Path(__file__).resolve().parents[1]


def _resolve_sandboxed_path(
    raw_path: str | Path,
    work_base_dir: str | Path | None = None,
    *,
    must_exist: bool = True,
) -> Path:
    """Resolve `raw_path` strictly inside `work_base_dir` (rejecting traversal & symlink escapes)."""
    if raw_path is None:
        raise ValueError("File path cannot be None")
    raw_str = str(raw_path).strip()
    if not raw_str:
        raise ValueError("File path must be a non-empty string")
    if "\x00" in raw_str:
        raise ValueError("Null byte is not permitted in file path")

    base = (
        Path(work_base_dir).resolve()
        if work_base_dir is not None
        else _default_work_base_dir()
    )
    if not base.exists() or not base.is_dir():
        raise ValueError(f"work_base_dir does not exist or is not a directory: {base}")

    candidate = Path(raw_str)
    if not candidate.is_absolute():
        candidate = base / candidate
    resolved = candidate.resolve()

    if not resolved.is_relative_to(base):
        raise ValueError(
            f"Path '{raw_path}' resolves outside allowed work_base_dir '{base}'"
        )

    if must_exist:
        if not resolved.exists():
            raise FileNotFoundError(f"Image file not found inside work_base_dir: {resolved}")
        if not resolved.is_file():
            raise ValueError(f"Path is not a regular file: {resolved}")
        size = resolved.stat().st_size
        if size > MAX_PNG_BYTES:
            raise ValueError(
                f"PNG file size ({size} bytes) exceeds cap ({MAX_PNG_BYTES} bytes)"
            )
    return resolved


# ===========================================================================
# Pure-Python Stdlib PNG Encoder / Decoder (`zlib` + `struct` + `binascii`)
# ===========================================================================
def _png_chunk(chunk_type: bytes, payload: bytes) -> bytes:
    crc = binascii.crc32(chunk_type + payload) & 0xFFFFFFFF
    return struct.pack(">I", len(payload)) + chunk_type + payload + struct.pack(">I", crc)


def _paeth_predictor(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa = abs(p - a)
    pb = abs(p - b)
    pc = abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    if pb <= pc:
        return b
    return c


def _unfilter_scanlines(
    raw: bytes,
    width: int,
    height: int,
    bits_per_pixel: int,
) -> bytes:
    """Undo all 5 PNG scanline filters (0=None, 1=Sub, 2=Up, 3=Average, 4=Paeth)."""
    row_bytes = (width * bits_per_pixel + 7) // 8
    stride = 1 + row_bytes
    expected = height * stride
    if len(raw) != expected:
        raise ValueError(
            f"PNG decompressed byte count mismatch: got {len(raw)}, expected {expected}"
        )
    bpp = max(1, (bits_per_pixel + 7) // 8)
    out = bytearray(height * row_bytes)
    prior = bytearray(row_bytes)

    for y in range(height):
        offset = y * stride
        ftype = raw[offset]
        src = raw[offset + 1 : offset + stride]
        dst_start = y * row_bytes

        if ftype == 0:
            cur = bytearray(src)
        elif ftype == 1:
            # Sub: cur[i] = (src[i] + cur[i - bpp]) & 0xFF
            cur = bytearray(src)
            for i in range(bpp, row_bytes):
                cur[i] = (cur[i] + cur[i - bpp]) & 0xFF
        elif ftype == 2:
            # Up: cur[i] = (src[i] + prior[i]) & 0xFF (vectorized in NumPy)
            cur_arr = (
                np.frombuffer(src, dtype=np.uint8).astype(np.uint16)
                + np.frombuffer(prior, dtype=np.uint8).astype(np.uint16)
            ) & 0xFF
            cur = bytearray(cur_arr.astype(np.uint8).tobytes())
        elif ftype == 3:
            # Average: cur[i] = (src[i] + ((left + up) >> 1)) & 0xFF
            cur = bytearray(row_bytes)
            for i in range(row_bytes):
                left = cur[i - bpp] if i >= bpp else 0
                cur[i] = (src[i] + ((left + prior[i]) >> 1)) & 0xFF
        elif ftype == 4:
            # Paeth
            cur = bytearray(row_bytes)
            for i in range(row_bytes):
                a = cur[i - bpp] if i >= bpp else 0
                b = prior[i]
                c = prior[i - bpp] if i >= bpp else 0
                cur[i] = (src[i] + _paeth_predictor(a, b, c)) & 0xFF
        else:
            raise ValueError(f"Unsupported PNG scanline filter type: {ftype}")

        out[dst_start : dst_start + row_bytes] = cur
        prior = cur

    return bytes(out)


def _unpack_subbyte_samples(
    row_data: bytes,
    width: int,
    height: int,
    bit_depth: int,
) -> np.ndarray:
    """Unpack 1-, 2-, or 4-bit big-endian packed PNG samples into uint8 (H, W)."""
    row_bytes = (width * bit_depth + 7) // 8
    arr = np.frombuffer(row_data, dtype=np.uint8).reshape(height, row_bytes)
    samples_per_byte = 8 // bit_depth
    mask = (1 << bit_depth) - 1
    shifts = [8 - bit_depth * (k + 1) for k in range(samples_per_byte)]
    unpacked = np.empty((height, row_bytes * samples_per_byte), dtype=np.uint8)
    for k, sh in enumerate(shifts):
        unpacked[:, k::samples_per_byte] = (arr >> sh) & mask
    return unpacked[:, :width]


def _decode_pass_pixels(
    unfiltered: bytes,
    width: int,
    height: int,
    bit_depth: int,
    color_type: int,
    palette: bytes | None,
    trns: bytes | None,
) -> np.ndarray:
    """Convert unfiltered PNG pixel bytes to uint8 RGB (H, W, 3) (compositing alpha over white)."""
    if width == 0 or height == 0:
        return np.zeros((height, width, 3), dtype=np.uint8)

    if color_type == 0:  # Grayscale
        if bit_depth < 8:
            g = _unpack_subbyte_samples(unfiltered, width, height, bit_depth)
            scale = 255 // ((1 << bit_depth) - 1)
            gray = (g.astype(np.uint16) * scale).astype(np.uint8)
        elif bit_depth == 8:
            gray = np.frombuffer(unfiltered, dtype=np.uint8).reshape(height, width)
        elif bit_depth == 16:
            u16 = np.frombuffer(unfiltered, dtype=">u2").reshape(height, width)
            gray = (u16 >> 8).astype(np.uint8)
        else:
            raise ValueError(f"Unsupported grayscale bit_depth: {bit_depth}")
        rgb = np.stack([gray, gray, gray], axis=2)
        if trns is not None and len(trns) >= 2:
            trns_val = struct.unpack(">H", trns[:2])[0]
            if bit_depth == 16:
                raw_cmp = np.frombuffer(unfiltered, dtype=">u2").reshape(height, width)
                mask = raw_cmp == trns_val
            elif bit_depth == 8:
                mask = gray == (trns_val & 0xFF)
            else:
                g = _unpack_subbyte_samples(unfiltered, width, height, bit_depth)
                mask = g == (trns_val & ((1 << bit_depth) - 1))
            rgb = rgb.copy()
            rgb[mask] = 255
        return rgb

    if color_type == 2:  # Truecolor RGB
        if bit_depth == 8:
            rgb = np.frombuffer(unfiltered, dtype=np.uint8).reshape(height, width, 3).copy()
        elif bit_depth == 16:
            u16 = np.frombuffer(unfiltered, dtype=">u2").reshape(height, width, 3)
            rgb = (u16 >> 8).astype(np.uint8)
        else:
            raise ValueError(f"Unsupported RGB bit_depth: {bit_depth}")
        if trns is not None and len(trns) >= 6:
            tr, tg, tb = struct.unpack(">HHH", trns[:6])
            if bit_depth == 8:
                mask = (
                    (rgb[:, :, 0] == (tr & 0xFF))
                    & (rgb[:, :, 1] == (tg & 0xFF))
                    & (rgb[:, :, 2] == (tb & 0xFF))
                )
            else:
                u16 = np.frombuffer(unfiltered, dtype=">u2").reshape(height, width, 3)
                mask = (
                    (u16[:, :, 0] == tr)
                    & (u16[:, :, 1] == tg)
                    & (u16[:, :, 2] == tb)
                )
            rgb[mask] = 255
        return rgb

    if color_type == 3:  # Indexed palette
        if palette is None or len(palette) < 3 or len(palette) % 3 != 0:
            raise ValueError("Indexed PNG (color_type=3) missing valid PLTE chunk")
        pal = np.frombuffer(palette, dtype=np.uint8).reshape(-1, 3)
        if bit_depth < 8:
            idx = _unpack_subbyte_samples(unfiltered, width, height, bit_depth)
        elif bit_depth == 8:
            idx = np.frombuffer(unfiltered, dtype=np.uint8).reshape(height, width)
        else:
            raise ValueError(f"Unsupported palette bit_depth: {bit_depth}")
        if int(idx.max()) >= pal.shape[0]:
            raise ValueError("PNG palette index out of range")
        rgb = pal[idx].copy()
        if trns is not None and len(trns) > 0:
            alpha_lut = np.full(pal.shape[0], 255, dtype=np.uint8)
            n_t = min(len(trns), pal.shape[0])
            alpha_lut[:n_t] = np.frombuffer(trns[:n_t], dtype=np.uint8)
            alpha = alpha_lut[idx].astype(np.float64)[:, :, None] / 255.0
            rgb = np.clip(
                np.rint(rgb.astype(np.float64) * alpha + 255.0 * (1.0 - alpha)),
                0.0,
                255.0,
            ).astype(np.uint8)
        return rgb

    if color_type == 4:  # Grayscale + Alpha
        if bit_depth == 8:
            ga = np.frombuffer(unfiltered, dtype=np.uint8).reshape(height, width, 2)
            gray = ga[:, :, 0].astype(np.float64)
            alpha = ga[:, :, 1].astype(np.float64) / 255.0
        elif bit_depth == 16:
            ga16 = np.frombuffer(unfiltered, dtype=">u2").reshape(height, width, 2)
            gray = (ga16[:, :, 0] >> 8).astype(np.float64)
            alpha = (ga16[:, :, 1] >> 8).astype(np.float64) / 255.0
        else:
            raise ValueError(f"Unsupported grayscale+alpha bit_depth: {bit_depth}")
        comp = np.clip(np.rint(gray * alpha + 255.0 * (1.0 - alpha)), 0.0, 255.0).astype(np.uint8)
        return np.stack([comp, comp, comp], axis=2)

    if color_type == 6:  # RGBA
        if bit_depth == 8:
            rgba = np.frombuffer(unfiltered, dtype=np.uint8).reshape(height, width, 4)
            rgb_f = rgba[:, :, :3].astype(np.float64)
            alpha_u8 = rgba[:, :, 3]
        elif bit_depth == 16:
            rgba16 = np.frombuffer(unfiltered, dtype=">u2").reshape(height, width, 4)
            rgb_f = (rgba16[:, :, :3] >> 8).astype(np.float64)
            alpha_u8 = (rgba16[:, :, 3] >> 8).astype(np.uint8)
        else:
            raise ValueError(f"Unsupported RGBA bit_depth: {bit_depth}")
        if np.all(alpha_u8 == 255):
            return rgb_f.astype(np.uint8)
        alpha = alpha_u8.astype(np.float64)[:, :, None] / 255.0
        comp = np.clip(np.rint(rgb_f * alpha + 255.0 * (1.0 - alpha)), 0.0, 255.0)
        return comp.astype(np.uint8)

    raise ValueError(f"Unsupported PNG color_type: {color_type}")


_CHANNELS_BY_COLOR_TYPE: dict[int, int] = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}
_ADAM7_PASSES: tuple[tuple[int, int, int, int], ...] = (
    (0, 0, 8, 8),
    (4, 0, 8, 8),
    (0, 4, 4, 8),
    (2, 0, 4, 4),
    (0, 2, 2, 4),
    (1, 0, 2, 2),
    (0, 1, 1, 2),
)


def encode_png_pure(image: np.ndarray, *, compress_level: int = 6) -> bytes:
    """Pure-Python stdlib PNG encoder (`zlib` + `struct` + `binascii.crc32`).

    Accepts `uint8` NumPy arrays of shape `(H, W)` (grayscale), `(H, W, 3)` (RGB),
    or `(H, W, 4)` (RGBA).
    """
    arr = np.asarray(image)
    if arr.dtype != np.uint8:
        arr = np.clip(np.rint(arr), 0, 255).astype(np.uint8)
    if arr.ndim == 2:
        height, width = arr.shape
        color_type = 0
        rows_2d = np.ascontiguousarray(arr)
    elif arr.ndim == 3 and arr.shape[2] == 3:
        height, width, _ = arr.shape
        color_type = 2
        rows_2d = np.ascontiguousarray(arr).reshape(height, width * 3)
    elif arr.ndim == 3 and arr.shape[2] == 4:
        height, width, _ = arr.shape
        color_type = 6
        rows_2d = np.ascontiguousarray(arr).reshape(height, width * 4)
    else:
        raise ValueError(
            f"Unsupported image shape for PNG encoding: {arr.shape}; expected (H,W), (H,W,3), or (H,W,4)"
        )

    if width <= 0 or height <= 0:
        raise ValueError(f"PNG dimensions must be positive, got {width}x{height}")
    if width > MAX_IMAGE_DIM or height > MAX_IMAGE_DIM or width * height > MAX_IMAGE_PIXELS:
        raise ValueError(
            f"PNG dimensions {width}x{height} exceed safety cap ({MAX_IMAGE_DIM} max dim, {MAX_IMAGE_PIXELS} max pixels)"
        )

    ihdr = struct.pack(">IIBBBBB", width, height, 8, color_type, 0, 0, 0)
    filter_col = np.zeros((height, 1), dtype=np.uint8)
    scanlines = np.concatenate([filter_col, rows_2d], axis=1).tobytes()
    compressed = zlib.compress(scanlines, level=max(0, min(9, int(compress_level))))

    return (
        _PNG_SIGNATURE
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", compressed)
        + _png_chunk(b"IEND", b"")
    )


def decode_png_pure(data: bytes) -> tuple[np.ndarray, dict[str, Any]]:
    """Pure-Python stdlib PNG decoder (`zlib` + `struct` + `binascii.crc32`).

    Returns `(rgb_uint8_array, metadata_dict)` with strict decompression-bomb bounds
    and CRC32 verification.
    """
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise ValueError("PNG input must be bytes")
    raw_bytes = bytes(data)
    if len(raw_bytes) > MAX_PNG_BYTES:
        raise ValueError(
            f"PNG byte size ({len(raw_bytes)}) exceeds cap ({MAX_PNG_BYTES})"
        )
    if len(raw_bytes) < 33 or raw_bytes[:8] != _PNG_SIGNATURE:
        raise ValueError("Invalid PNG signature header")

    pos = 8
    n = len(raw_bytes)
    width = height = bit_depth = color_type = interlace = -1
    saw_ihdr = False
    saw_iend = False
    palette: bytes | None = None
    trns: bytes | None = None
    idat_parts: list[bytes] = []

    while pos + 12 <= n:
        length = struct.unpack(">I", raw_bytes[pos : pos + 4])[0]
        ctype = raw_bytes[pos + 4 : pos + 8]
        payload_start = pos + 8
        payload_end = payload_start + length
        crc_end = payload_end + 4
        if crc_end > n:
            raise ValueError(f"Truncated PNG chunk '{ctype!r}'")
        payload = raw_bytes[payload_start:payload_end]
        claimed_crc = struct.unpack(">I", raw_bytes[payload_end:crc_end])[0]
        actual_crc = binascii.crc32(ctype + payload) & 0xFFFFFFFF
        if ctype in (b"IHDR", b"PLTE", b"IDAT", b"IEND", b"tRNS") and claimed_crc != actual_crc:
            raise ValueError(
                f"PNG CRC32 mismatch in chunk {ctype.decode('ascii', errors='replace')}"
            )

        if ctype == b"IHDR":
            if saw_ihdr or length != 13:
                raise ValueError("Duplicate or malformed IHDR chunk")
            width, height, bit_depth, color_type, comp, filt, interlace = struct.unpack(
                ">IIBBBBB", payload
            )
            if comp != 0 or filt != 0 or interlace not in (0, 1):
                raise ValueError(
                    f"Unsupported PNG header flags: comp={comp}, filt={filt}, interlace={interlace}"
                )
            if color_type not in _CHANNELS_BY_COLOR_TYPE:
                raise ValueError(f"Unsupported PNG color_type: {color_type}")
            if width <= 0 or height <= 0:
                raise ValueError(f"Invalid PNG dimensions: {width}x{height}")
            if width > MAX_IMAGE_DIM or height > MAX_IMAGE_DIM or width * height > MAX_IMAGE_PIXELS:
                raise ValueError(
                    f"PNG dimensions {width}x{height} exceed cap ({MAX_IMAGE_DIM} dim, {MAX_IMAGE_PIXELS} px)"
                )
            saw_ihdr = True
        elif ctype == b"PLTE":
            palette = payload
        elif ctype == b"tRNS":
            trns = payload
        elif ctype == b"IDAT":
            if not saw_ihdr:
                raise ValueError("IDAT encountered before IHDR")
            idat_parts.append(payload)
        elif ctype == b"IEND":
            saw_iend = True
            pos = crc_end
            break

        pos = crc_end

    if not saw_ihdr or not saw_iend or not idat_parts:
        raise ValueError("Incomplete PNG stream (missing IHDR, IDAT, or IEND)")

    channels = _CHANNELS_BY_COLOR_TYPE[color_type]
    bits_per_pixel = channels * bit_depth

    # Compute exact expected decompressed bytes before decompressing (anti-zip-bomb)
    if interlace == 0:
        row_bytes = (width * bits_per_pixel + 7) // 8
        expected_raw_bytes = height * (1 + row_bytes)
    else:
        expected_raw_bytes = 0
        for x0, y0, xstep, ystep in _ADAM7_PASSES:
            pw = (width - x0 + xstep - 1) // xstep if width > x0 else 0
            ph = (height - y0 + ystep - 1) // ystep if height > y0 else 0
            if pw > 0 and ph > 0:
                expected_raw_bytes += ph * (1 + (pw * bits_per_pixel + 7) // 8)

    dobj = zlib.decompressobj()
    idat_blob = b"".join(idat_parts)
    try:
        raw_decompressed = dobj.decompress(idat_blob, expected_raw_bytes + 1)
        if not dobj.eof:
            # Flush any trailing checksum bytes if already at expected length
            tail = dobj.flush(1)
            raw_decompressed += tail
    except zlib.error as exc:
        raise ValueError(f"PNG zlib decompression failed: {exc}") from exc

    if len(raw_decompressed) != expected_raw_bytes:
        raise ValueError(
            f"Decompressed PNG size ({len(raw_decompressed)}) != expected ({expected_raw_bytes})"
        )

    if interlace == 0:
        unfiltered = _unfilter_scanlines(raw_decompressed, width, height, bits_per_pixel)
        rgb = _decode_pass_pixels(
            unfiltered, width, height, bit_depth, color_type, palette, trns
        )
    else:
        rgb = np.zeros((height, width, 3), dtype=np.uint8)
        cursor = 0
        for x0, y0, xstep, ystep in _ADAM7_PASSES:
            pw = (width - x0 + xstep - 1) // xstep if width > x0 else 0
            ph = (height - y0 + ystep - 1) // ystep if height > y0 else 0
            if pw == 0 or ph == 0:
                continue
            pass_len = ph * (1 + (pw * bits_per_pixel + 7) // 8)
            pass_raw = raw_decompressed[cursor : cursor + pass_len]
            cursor += pass_len
            pass_unf = _unfilter_scanlines(pass_raw, pw, ph, bits_per_pixel)
            pass_rgb = _decode_pass_pixels(
                pass_unf, pw, ph, bit_depth, color_type, palette, trns
            )
            rgb[y0::ystep, x0::xstep, :] = pass_rgb

    meta = {
        "width": int(width),
        "height": int(height),
        "bit_depth": int(bit_depth),
        "color_type": int(color_type),
        "interlace": int(interlace),
        "decoder_backend": "pure_stdlib",
    }
    return rgb, meta


def encode_png(image: np.ndarray, *, backend: str = "auto") -> bytes:
    """Encode RGB/Gray/RGBA uint8 array to PNG bytes via optional Pillow or pure stdlib fallback."""
    b = str(backend or "auto").strip().lower()
    if b not in ("auto", "pil", "pure"):
        raise ValueError(f"Unknown png backend '{backend}'; expected 'auto', 'pil', or 'pure'")
    if b == "pil" and not _HAS_PIL:
        raise RuntimeError("Pillow ('PIL') backend requested but PIL is not installed")
    if b in ("auto", "pil") and _HAS_PIL and _PILImage is not None:
        arr = np.asarray(image)
        if arr.dtype != np.uint8:
            arr = np.clip(np.rint(arr), 0, 255).astype(np.uint8)
        if arr.ndim == 2:
            h, w = arr.shape
            pil_img = _PILImage.fromarray(arr, mode="L")
        elif arr.ndim == 3 and arr.shape[2] == 3:
            h, w, _ = arr.shape
            pil_img = _PILImage.fromarray(arr, mode="RGB")
        elif arr.ndim == 3 and arr.shape[2] == 4:
            h, w, _ = arr.shape
            pil_img = _PILImage.fromarray(arr, mode="RGBA")
        else:
            raise ValueError(f"Unsupported image shape: {arr.shape}")
        if w <= 0 or h <= 0 or w > MAX_IMAGE_DIM or h > MAX_IMAGE_DIM or w * h > MAX_IMAGE_PIXELS:
            raise ValueError(f"Image dimensions {w}x{h} exceed safety cap")
        buf = io.BytesIO()
        pil_img.save(buf, format="PNG")
        return buf.getvalue()
    return encode_png_pure(image)


def decode_png(data: bytes, *, backend: str = "auto") -> tuple[np.ndarray, dict[str, Any]]:
    """Decode PNG bytes into canonical RGB uint8 `(H, W, 3)` via optional Pillow or pure stdlib."""
    b = str(backend or "auto").strip().lower()
    if b not in ("auto", "pil", "pure"):
        raise ValueError(f"Unknown png backend '{backend}'; expected 'auto', 'pil', or 'pure'")
    if len(data) > MAX_PNG_BYTES:
        raise ValueError(f"PNG byte size ({len(data)}) exceeds cap ({MAX_PNG_BYTES})")
    if len(data) < 33 or data[:8] != _PNG_SIGNATURE:
        raise ValueError("Invalid PNG signature header")

    if b == "pil" and not _HAS_PIL:
        raise RuntimeError("Pillow ('PIL') backend requested but PIL is not installed")

    if b in ("auto", "pil") and _HAS_PIL and _PILImage is not None:
        # Validate IHDR dimensions BEFORE Pillow decodes (prevent Pillow decompression bomb)
        ihdr_len = struct.unpack(">I", data[8:12])[0]
        if data[12:16] != b"IHDR" or ihdr_len != 13:
            raise ValueError("Invalid PNG IHDR header")
        w_hdr, h_hdr, bit_depth, color_type, _, _, interlace = struct.unpack(
            ">IIBBBBB", data[16:29]
        )
        if w_hdr <= 0 or h_hdr <= 0 or w_hdr > MAX_IMAGE_DIM or h_hdr > MAX_IMAGE_DIM or w_hdr * h_hdr > MAX_IMAGE_PIXELS:
            raise ValueError(f"PNG dimensions {w_hdr}x{h_hdr} exceed safety cap")
        with _PILImage.open(io.BytesIO(data)) as im:
            im.load()
            if im.mode in ("RGBA", "LA") or ("transparency" in im.info):
                rgba = im.convert("RGBA")
                arr4 = np.asarray(rgba, dtype=np.uint8)
                alpha_u8 = arr4[:, :, 3]
                if np.all(alpha_u8 == 255):
                    rgb = arr4[:, :, :3].copy()
                else:
                    a = alpha_u8.astype(np.float64)[:, :, None] / 255.0
                    rgb = np.clip(
                        np.rint(arr4[:, :, :3].astype(np.float64) * a + 255.0 * (1.0 - a)),
                        0.0,
                        255.0,
                    ).astype(np.uint8)
            else:
                rgb = np.asarray(im.convert("RGB"), dtype=np.uint8).copy()
        meta = {
            "width": int(rgb.shape[1]),
            "height": int(rgb.shape[0]),
            "bit_depth": int(bit_depth),
            "color_type": int(color_type),
            "interlace": int(interlace),
            "decoder_backend": "pillow",
        }
        return rgb, meta

    return decode_png_pure(data)


def _decode_b64_png_bytes(b64_str: str, field_name: str) -> bytes:
    if not isinstance(b64_str, str) or not b64_str.strip():
        raise ValueError(f"'{field_name}' must be a non-empty base64 string")
    cleaned = _DATA_URI_PREFIX_RE.sub("", b64_str.strip())
    if len(cleaned) > MAX_BASE64_CHARS:
        raise ValueError(
            f"'{field_name}' base64 length ({len(cleaned)}) exceeds cap ({MAX_BASE64_CHARS})"
        )
    try:
        raw = base64.b64decode(cleaned, validate=True)
    except Exception as exc:
        raise ValueError(f"Invalid base64 encoding in '{field_name}': {exc}") from exc
    if len(raw) > MAX_PNG_BYTES:
        raise ValueError(
            f"Decoded PNG bytes ({len(raw)}) exceed cap ({MAX_PNG_BYTES})"
        )
    return raw


def _load_image_from_params(
    params: Mapping[str, Any],
    *,
    b64_keys: Sequence[str],
    path_keys: Sequence[str],
    label: str,
    backend: str = "auto",
) -> tuple[np.ndarray, bytes, dict[str, Any]]:
    """Load RGB image & raw PNG bytes from base64 or sandboxed `work_base_dir` path."""
    work_base_dir = params.get("work_base_dir")
    for k in b64_keys:
        val = params.get(k)
        if val is not None:
            raw = _decode_b64_png_bytes(val, k)
            rgb, meta = decode_png(raw, backend=backend)
            meta["input_source"] = "base64"
            meta["sha256"] = _sha256_bytes(raw)
            return rgb, raw, meta

    for k in path_keys:
        val = params.get(k)
        if val is not None:
            resolved = _resolve_sandboxed_path(val, work_base_dir=work_base_dir, must_exist=True)
            raw = resolved.read_bytes()
            rgb, meta = decode_png(raw, backend=backend)
            meta["input_source"] = "file_path"
            meta["resolved_path"] = str(resolved)
            meta["sha256"] = _sha256_bytes(raw)
            return rgb, raw, meta

    raise ValueError(
        f"Missing {label} image: supply one of {list(b64_keys)} (base64 PNG) or "
        f"{list(path_keys)} (PNG path inside work_base_dir)"
    )


def _maybe_save_output_png(
    png_bytes: bytes,
    params: Mapping[str, Any],
) -> str | None:
    out_raw = params.get("output_path")
    if out_raw is None:
        return None
    resolved = _resolve_sandboxed_path(
        out_raw,
        work_base_dir=params.get("work_base_dir"),
        must_exist=False,
    )
    resolved.parent.mkdir(parents=True, exist_ok=True)
    resolved.write_bytes(png_bytes)
    return str(resolved)


# ===========================================================================
# Pure-NumPy Crisp 5x7 Bitmap Font & Vector-Free Overlay Rasterizer
# ===========================================================================
# Each character is encoded as 7 rows of 5-bit patterns (MSB = left pixel).
_FONT_5X7: dict[str, tuple[int, ...]] = {
    "0": (0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110),
    "1": (0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110),
    "2": (0b01110, 0b10001, 0b00001, 0b00110, 0b01000, 0b10000, 0b11111),
    "3": (0b11110, 0b00001, 0b00001, 0b01110, 0b00001, 0b00001, 0b11110),
    "4": (0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010),
    "5": (0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110),
    "6": (0b01110, 0b10000, 0b11110, 0b10001, 0b10001, 0b10001, 0b01110),
    "7": (0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000),
    "8": (0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110),
    "9": (0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00001, 0b01110),
    "A": (0b01110, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001),
    "B": (0b11110, 0b10001, 0b10001, 0b11110, 0b10001, 0b10001, 0b11110),
    "C": (0b01110, 0b10001, 0b10000, 0b10000, 0b10000, 0b10001, 0b01110),
    "D": (0b11100, 0b10010, 0b10001, 0b10001, 0b10001, 0b10010, 0b11100),
    "E": (0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b11111),
    "F": (0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b10000),
    "G": (0b01110, 0b10001, 0b10000, 0b10111, 0b10001, 0b10001, 0b01110),
    "H": (0b10001, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001),
    "I": (0b01110, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110),
    "J": (0b00111, 0b00010, 0b00010, 0b00010, 0b10010, 0b10010, 0b01100),
    "K": (0b10001, 0b10010, 0b10100, 0b11000, 0b10100, 0b10010, 0b10001),
    "L": (0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b11111),
    "M": (0b10001, 0b11011, 0b10101, 0b10101, 0b10001, 0b10001, 0b10001),
    "N": (0b10001, 0b11001, 0b10101, 0b10011, 0b10001, 0b10001, 0b10001),
    "O": (0b01110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110),
    "P": (0b11110, 0b10001, 0b10001, 0b11110, 0b10000, 0b10000, 0b10000),
    "Q": (0b01110, 0b10001, 0b10001, 0b10001, 0b10101, 0b10010, 0b01101),
    "R": (0b11110, 0b10001, 0b10001, 0b11110, 0b10100, 0b10010, 0b10001),
    "S": (0b01111, 0b10000, 0b10000, 0b01110, 0b00001, 0b00001, 0b11110),
    "T": (0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100),
    "U": (0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110),
    "V": (0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01010, 0b00100),
    "W": (0b10001, 0b10001, 0b10001, 0b10101, 0b10101, 0b11011, 0b10001),
    "X": (0b10001, 0b10001, 0b01010, 0b00100, 0b01010, 0b10001, 0b10001),
    "Y": (0b10001, 0b10001, 0b01010, 0b00100, 0b00100, 0b00100, 0b00100),
    "Z": (0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b10000, 0b11111),
    "[": (0b01110, 0b01000, 0b01000, 0b01000, 0b01000, 0b01000, 0b01110),
    "]": (0b01110, 0b00010, 0b00010, 0b00010, 0b00010, 0b00010, 0b01110),
    ":": (0b00000, 0b00100, 0b00100, 0b00000, 0b00100, 0b00100, 0b00000),
    "-": (0b00000, 0b00000, 0b00000, 0b11111, 0b00000, 0b00000, 0b00000),
    ".": (0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b01100, 0b01100),
    "+": (0b00000, 0b00100, 0b00100, 0b11111, 0b00100, 0b00100, 0b00000),
    "_": (0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b11111),
    " ": (0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b00000),
}

_SOM_PALETTE: tuple[tuple[int, int, int], ...] = (
    (0, 122, 255),    # Blue
    (255, 59, 48),    # Red
    (52, 199, 89),    # Green
    (255, 149, 0),    # Orange
    (175, 82, 222),   # Purple
    (0, 199, 190),    # Teal
    (255, 45, 85),    # Pink
    (88, 86, 214),    # Indigo
)


def _blend_rect(
    canvas: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    color: tuple[int, int, int],
    alpha: float,
) -> None:
    h, w, _ = canvas.shape
    cx0, cx1 = max(0, x0), min(w, x1)
    cy0, cy1 = max(0, y0), min(h, y1)
    if cx0 >= cx1 or cy0 >= cy1:
        return
    if alpha >= 1.0:
        canvas[cy0:cy1, cx0:cx1] = color
        return
    if alpha <= 0.0:
        return
    region = canvas[cy0:cy1, cx0:cx1].astype(np.float64)
    col = np.array(color, dtype=np.float64).reshape(1, 1, 3)
    blended = np.clip(np.rint(region * (1.0 - alpha) + col * alpha), 0.0, 255.0)
    canvas[cy0:cy1, cx0:cx1] = blended.astype(np.uint8)


def _draw_rect_outline(
    canvas: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    color: tuple[int, int, int],
    thickness: int = 2,
    alpha: float = 1.0,
) -> None:
    t = max(1, int(thickness))
    # Top, Bottom, Left, Right edges
    _blend_rect(canvas, x0, y0, x1, min(y1, y0 + t), color, alpha)
    _blend_rect(canvas, x0, max(y0, y1 - t), x1, y1, color, alpha)
    _blend_rect(canvas, x0, y0, min(x1, x0 + t), y1, color, alpha)
    _blend_rect(canvas, max(x0, x1 - t), y0, x1, y1, color, alpha)


def _render_bitmap_text_mask(text: str, scale: int = 1) -> np.ndarray:
    s = max(1, int(scale))
    up = text.upper()
    if not up:
        return np.zeros((7 * s, 1), dtype=bool)
    char_w = 5
    gap = 1
    total_w = len(up) * (char_w + gap) - gap
    base = np.zeros((7, total_w), dtype=bool)
    for idx, ch in enumerate(up):
        glyph = _FONT_5X7.get(ch, _FONT_5X7[" "])
        ox = idx * (char_w + gap)
        for ry, bits in enumerate(glyph):
            for rx in range(5):
                if (bits >> (4 - rx)) & 1:
                    base[ry, ox + rx] = True
    if s == 1:
        return base
    return np.repeat(np.repeat(base, s, axis=0), s, axis=1)


def _draw_text_badge(
    canvas: np.ndarray,
    text: str,
    anchor_x: int,
    anchor_y: int,
    *,
    bg_color: tuple[int, int, int],
    fg_color: tuple[int, int, int] = (255, 255, 255),
    border_color: tuple[int, int, int] | None = (20, 20, 20),
    scale: int = 1,
    pad: int = 2,
    alpha: float = 0.92,
) -> tuple[int, int, int, int]:
    """Draw a high-contrast pill badge safely clamped inside canvas bounds."""
    h, w, _ = canvas.shape
    mask = _render_bitmap_text_mask(text, scale=scale)
    th, tw = mask.shape
    bw = tw + 2 * pad
    bh = th + 2 * pad

    bx0 = max(0, min(anchor_x, max(0, w - bw)))
    by0 = max(0, min(anchor_y, max(0, h - bh)))
    bx1 = min(w, bx0 + bw)
    by1 = min(h, by0 + bh)

    _blend_rect(canvas, bx0, by0, bx1, by1, bg_color, alpha)
    if border_color is not None and (bx1 - bx0) >= 3 and (by1 - by0) >= 3:
        _draw_rect_outline(canvas, bx0, by0, bx1, by1, border_color, thickness=1, alpha=0.95)

    tx0 = bx0 + pad
    ty0 = by0 + pad
    tx1 = min(w, tx0 + tw)
    ty1 = min(h, ty0 + th)
    if tx1 > tx0 and ty1 > ty0:
        sub_mask = mask[: ty1 - ty0, : tx1 - tx0]
        patch = canvas[ty0:ty1, tx0:tx1]
        patch[sub_mask] = fg_color
    return (bx0, by0, bx1, by1)


# ===========================================================================
# Grid Coordinate Parsing & Geometry
# ===========================================================================
def _col_idx_to_label(col_idx: int) -> str:
    """Convert 0-based column index to A..Z (and AA.. if extended)."""
    if col_idx < 0:
        raise ValueError(f"Column index must be >= 0, got {col_idx}")
    chars: list[str] = []
    n = col_idx
    while True:
        chars.append(chr(ord("A") + (n % 26)))
        n = n // 26 - 1
        if n < 0:
            break
    return "".join(reversed(chars))


def _col_label_to_idx(label: str) -> int:
    s = label.strip().upper()
    if not s or not s.isalpha():
        raise ValueError(f"Invalid grid column label: {label!r}")
    val = 0
    for ch in s:
        val = val * 26 + (ord(ch) - ord("A") + 1)
    return val - 1


def parse_grid_ref(
    grid_ref: str,
    width: int,
    height: int,
    *,
    grid_cols: int = 8,
    grid_rows: int = 8,
) -> dict[str, Any]:
    """Parse alphanumeric grid cell or range (e.g. 'B2' or 'B2:D4') into exact pixel & norm bbox."""
    if not isinstance(grid_ref, str):
        raise ValueError(f"grid_ref must be a string, got {type(grid_ref).__name__}")
    m = _GRID_REF_RE.match(grid_ref)
    if not m:
        raise ValueError(
            f"Invalid grid_ref '{grid_ref}'; expected format like 'B2' or 'B2:D4'"
        )
    c1_lbl, r1_str, c2_lbl, r2_str = m.groups()
    c1 = _col_label_to_idx(c1_lbl)
    r1 = int(r1_str, 10) - 1
    if c2_lbl is not None and r2_str is not None:
        c2 = _col_label_to_idx(c2_lbl)
        r2 = int(r2_str, 10) - 1
    else:
        c2, r2 = c1, r1

    if not (0 <= c1 < grid_cols and 0 <= c2 < grid_cols):
        raise ValueError(
            f"Grid column out of bounds for {grid_cols}x{grid_rows} grid: '{grid_ref}'"
        )
    if not (0 <= r1 < grid_rows and 0 <= r2 < grid_rows):
        raise ValueError(
            f"Grid row out of bounds for {grid_cols}x{grid_rows} grid: '{grid_ref}'"
        )

    c_lo, c_hi = min(c1, c2), max(c1, c2)
    r_lo, r_hi = min(r1, r2), max(r1, r2)

    x0 = int(round(c_lo * width / grid_cols))
    x1 = int(round((c_hi + 1) * width / grid_cols))
    y0 = int(round(r_lo * height / grid_rows))
    y1 = int(round((r_hi + 1) * height / grid_rows))

    x0 = max(0, min(width - 1, x0))
    y0 = max(0, min(height - 1, y0))
    x1 = max(x0 + 1, min(width, x1))
    y1 = max(y0 + 1, min(height, y1))

    start_cell = f"{_col_idx_to_label(c_lo)}{r_lo + 1}"
    end_cell = f"{_col_idx_to_label(c_hi)}{r_hi + 1}"
    canonical_ref = start_cell if start_cell == end_cell else f"{start_cell}:{end_cell}"

    return {
        "canonical_ref": canonical_ref,
        "col_range": [c_lo, c_hi],
        "row_range": [r_lo, r_hi],
        "bbox_px": [x0, y0, x1, y1],
        "bbox_norm": [
            round(x0 / width, 6),
            round(y0 / height, 6),
            round(x1 / width, 6),
            round(y1 / height, 6),
        ],
    }


def _bbox_to_grid_ref(
    bbox_px: Sequence[int],
    width: int,
    height: int,
    grid_cols: int,
    grid_rows: int,
) -> str:
    x0, y0, x1, y1 = int(bbox_px[0]), int(bbox_px[1]), int(bbox_px[2]), int(bbox_px[3])
    c0 = max(0, min(grid_cols - 1, int(math.floor(x0 * grid_cols / width))))
    r0 = max(0, min(grid_rows - 1, int(math.floor(y0 * grid_rows / height))))
    c1 = max(c0, min(grid_cols - 1, int(math.floor(max(x0, x1 - 1) * grid_cols / width))))
    r1 = max(r0, min(grid_rows - 1, int(math.floor(max(y0, y1 - 1) * grid_rows / height))))
    s0 = f"{_col_idx_to_label(c0)}{r0 + 1}"
    s1 = f"{_col_idx_to_label(c1)}{r1 + 1}"
    return s0 if s0 == s1 else f"{s0}:{s1}"


# ===========================================================================
# Pure-NumPy Morphological Ops & Exact RLE Scanline Connected Components
# ===========================================================================
def _binary_dilate_box(mask: np.ndarray, radius: int) -> np.ndarray:
    """Separable pure-NumPy binary dilation with square structuring element (2r+1)x(2r+1)."""
    r = int(radius)
    if r <= 0 or mask.size == 0:
        return mask
    h, w = mask.shape
    # Horizontal pass
    pad_h = np.pad(mask, ((0, 0), (r, r)), mode="constant", constant_values=False)
    horiz = np.zeros((h, w), dtype=bool)
    for dx in range(2 * r + 1):
        horiz |= pad_h[:, dx : dx + w]
    # Vertical pass
    pad_v = np.pad(horiz, ((r, r), (0, 0)), mode="constant", constant_values=False)
    out = np.zeros((h, w), dtype=bool)
    for dy in range(2 * r + 1):
        out |= pad_v[dy : dy + h, :]
    return out


def _extract_runs(mask: np.ndarray) -> tuple[list[tuple[int, int, int]], list[list[int]]]:
    """Vectorized extraction of horizontal True runs `(row, x_start, x_end_excl)`."""
    h, w = mask.shape
    if h == 0 or w == 0 or not bool(mask.any()):
        return [], [[] for _ in range(h)]
    padded = np.zeros((h, w + 2), dtype=np.int8)
    padded[:, 1 : w + 1] = mask
    diff = np.diff(padded, axis=1)
    starts = np.argwhere(diff == 1)
    ends = np.argwhere(diff == -1)
    runs: list[tuple[int, int, int]] = []
    by_row: list[list[int]] = [[] for _ in range(h)]
    for idx in range(len(starts)):
        ry = int(starts[idx, 0])
        xs = int(starts[idx, 1])
        xe = int(ends[idx, 1])
        runs.append((ry, xs, xe))
        by_row[ry].append(idx)
    return runs, by_row


def _connected_components_rle(
    mask: np.ndarray,
    *,
    merge_gap_px: int = 0,
    connectivity: int = 8,
) -> list[dict[str, Any]]:
    """Exact pure-NumPy + RLE scanline connected-component labeling.

    When `merge_gap_px > 0`, bridges nearby components using a dilated union mask
    while ALWAYS computing final bounding boxes, pixel counts, and centroids from
    the exact **undilated** foreground pixels (zero bbox bloat!).
    """
    h, w = mask.shape
    if h == 0 or w == 0 or not bool(mask.any()):
        return []

    diag = 1 if connectivity == 8 else 0
    dilated = _binary_dilate_box(mask, merge_gap_px) if merge_gap_px > 0 else mask
    d_runs, d_by_row = _extract_runs(dilated)
    if not d_runs:
        return []

    n_runs = len(d_runs)
    parent = list(range(n_runs))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    for y in range(1, h):
        prev_ids = d_by_row[y - 1]
        curr_ids = d_by_row[y]
        if not prev_ids or not curr_ids:
            continue
        i = 0
        j = 0
        lp = len(prev_ids)
        lc = len(curr_ids)
        while i < lp and j < lc:
            pi = prev_ids[i]
            ci = curr_ids[j]
            _, ps, pe = d_runs[pi]
            _, cs, ce = d_runs[ci]
            if ps < ce + diag and cs < pe + diag:
                _union(pi, ci)
            if pe < ce:
                i += 1
            else:
                j += 1

    # Aggregate exact undilated foreground runs grouped by dilated root
    if merge_gap_px > 0:
        u_runs, u_by_row = _extract_runs(mask)
    else:
        u_runs, u_by_row = d_runs, d_by_row

    stats: dict[int, list[float]] = {}
    # [x0, y0, x1, y1, pixel_count, sum_x, sum_y]
    for y in range(h):
        row_u = u_by_row[y]
        if not row_u:
            continue
        row_d = d_by_row[y]
        d_ptr = 0
        ld = len(row_d)
        for uid in row_u:
            ry, xs, xe = u_runs[uid]
            if merge_gap_px > 0:
                while d_ptr < ld and d_runs[row_d[d_ptr]][2] <= xs:
                    d_ptr += 1
                root = _find(row_d[d_ptr])
            else:
                root = _find(uid)
            length = xe - xs
            # Sum of pixel-center coordinates (x + 0.5) for x in [xs, xe) = length * (xs + xe) / 2.0
            sx = length * (xs + xe) * 0.5
            sy = float(length) * (ry + 0.5)
            rec = stats.get(root)
            if rec is None:
                stats[root] = [float(xs), float(ry), float(xe), float(ry + 1), float(length), sx, sy]
            else:
                if xs < rec[0]:
                    rec[0] = float(xs)
                if ry < rec[1]:
                    rec[1] = float(ry)
                if xe > rec[2]:
                    rec[2] = float(xe)
                if ry + 1 > rec[3]:
                    rec[3] = float(ry + 1)
                rec[4] += float(length)
                rec[5] += sx
                rec[6] += sy

    components: list[dict[str, Any]] = []
    for rec in stats.values():
        x0, y0, x1, y1 = int(rec[0]), int(rec[1]), int(rec[2]), int(rec[3])
        px_cnt = int(rec[4])
        cx = rec[5] / px_cnt if px_cnt > 0 else 0.5 * (x0 + x1)
        cy = rec[6] / px_cnt if px_cnt > 0 else 0.5 * (y0 + y1)
        components.append(
            {
                "bbox_px": [x0, y0, x1, y1],
                "foreground_pixels": px_cnt,
                "area_px": (x1 - x0) * (y1 - y0),
                "centroid_px": [round(cx, 3), round(cy, 3)],
            }
        )
    return components


# ===========================================================================
# Mode 1: Coordinate Grid + Set-of-Mark Annotator (`overlay_grid_and_som`)
# ===========================================================================
def _estimate_background_rgb(rgb: np.ndarray) -> tuple[np.ndarray, float]:
    """Robustly estimate dominant background RGB & border noise MAD from image border."""
    h, w, _ = rgb.shape
    border_strips = [
        rgb[0, :, :],
        rgb[h - 1, :, :],
        rgb[:, 0, :],
        rgb[:, w - 1, :],
    ]
    border = np.concatenate(border_strips, axis=0).astype(np.float64)
    bg_rgb = np.median(border, axis=0)
    diffs = np.max(np.abs(border - bg_rgb.reshape(1, 3)), axis=1)
    mad = float(np.median(diffs))
    return bg_rgb, mad


def detect_som_regions(
    rgb: np.ndarray,
    *,
    contrast_threshold: float | None = None,
    edge_threshold: float = 35.0,
    min_region_area_px: int | None = None,
    max_region_area_frac: float = 0.85,
    merge_gap_px: int = 2,
    max_marks: int = 32,
    suppress_nested: bool = True,
) -> list[dict[str, Any]]:
    """Pure-NumPy high-contrast & edge-aware connected-component UI/schematic region detector."""
    h, w, _ = rgb.shape
    total_area = float(h * w)
    img_f = rgb.astype(np.float64)

    bg_rgb, border_mad = _estimate_background_rgb(rgb)
    thresh = (
        float(contrast_threshold)
        if contrast_threshold is not None
        else max(12.0, 2.5 * border_mad + 12.0)
    )

    # 1. Color contrast against estimated background
    bg_dist = np.max(np.abs(img_f - bg_rgb.reshape(1, 1, 3)), axis=2)
    fg_mask = bg_dist >= thresh

    # 2. Directional edge detector assigning each strong gradient step to the higher-contrast
    #    (non-background) pixel so hollow controls are captured with ZERO 1-pixel halo bleed.
    luma = 0.299 * img_f[:, :, 0] + 0.587 * img_f[:, :, 1] + 0.114 * img_f[:, :, 2]
    if h >= 3 and w >= 3:
        edge_mask = np.zeros((h, w), dtype=bool)
        dx = np.abs(luma[:, 1:] - luma[:, :-1]) >= float(edge_threshold)
        left_stronger = bg_dist[:, :-1] > bg_dist[:, 1:]
        right_stronger = bg_dist[:, 1:] > bg_dist[:, :-1]
        tie_fg = (~left_stronger) & (~right_stronger) & (bg_dist[:, 1:] > 0.5 * thresh)
        edge_mask[:, :-1] |= dx & (left_stronger | tie_fg)
        edge_mask[:, 1:] |= dx & (right_stronger | tie_fg)

        dy = np.abs(luma[1:, :] - luma[:-1, :]) >= float(edge_threshold)
        top_stronger = bg_dist[:-1, :] > bg_dist[1:, :]
        bot_stronger = bg_dist[1:, :] > bg_dist[:-1, :]
        tie_fg_y = (~top_stronger) & (~bot_stronger) & (bg_dist[1:, :] > 0.5 * thresh)
        edge_mask[:-1, :] |= dy & (top_stronger | tie_fg_y)
        edge_mask[1:, :] |= dy & (bot_stronger | tie_fg_y)

        fg_mask = fg_mask | edge_mask

    raw_comps = _connected_components_rle(fg_mask, merge_gap_px=merge_gap_px, connectivity=8)

    min_area = (
        int(min_region_area_px)
        if min_region_area_px is not None
        else max(24, int(round(0.0005 * total_area)))
    )
    max_area = float(max_region_area_frac) * total_area

    filtered: list[dict[str, Any]] = []
    for comp in raw_comps:
        x0, y0, x1, y1 = comp["bbox_px"]
        bw = x1 - x0
        bh = y1 - y0
        area = bw * bh
        if area < min_area or area > max_area:
            continue
        if bw < 3 or bh < 3:
            continue
        filtered.append(comp)

    if suppress_nested and len(filtered) > 1:
        # Sort largest area first; drop components strictly contained inside another kept box
        by_area = sorted(filtered, key=lambda c: (-c["area_px"], c["bbox_px"][1], c["bbox_px"][0]))
        kept: list[dict[str, Any]] = []
        for cand in by_area:
            cx0, cy0, cx1, cy1 = cand["bbox_px"]
            is_inside = False
            for parent in kept:
                px0, py0, px1, py1 = parent["bbox_px"]
                if px0 <= cx0 and py0 <= cy0 and cx1 <= px1 and cy1 <= py1:
                    is_inside = True
                    break
            if not is_inside:
                kept.append(cand)
        filtered = kept

    # Deterministic natural reading order: top-to-bottom row bands, then left-to-right
    band_h = max(8, h // 24)
    filtered.sort(key=lambda c: (c["bbox_px"][1] // band_h, c["bbox_px"][0], c["bbox_px"][1]))
    return filtered[:max_marks]


def _normalize_caller_boxes(
    boxes: Sequence[Any],
    width: int,
    height: int,
    max_marks: int,
) -> list[dict[str, Any]]:
    """Validate and normalize caller-supplied bounding boxes (pixel or normalized)."""
    if not isinstance(boxes, (list, tuple)):
        raise ValueError("'boxes' must be a list of bounding boxes or box dicts")
    if len(boxes) > max_marks:
        raise ValueError(f"Number of caller boxes ({len(boxes)}) exceeds max_marks ({max_marks})")

    out: list[dict[str, Any]] = []
    for idx, item in enumerate(boxes):
        label: str | None = None
        mark_id: str | None = None
        coords: Sequence[Any] | None = None
        is_norm: bool | None = None

        if isinstance(item, Mapping):
            label = str(item["label"]) if item.get("label") is not None else None
            mark_id = str(item["mark_id"]).strip() if item.get("mark_id") is not None else None
            if "bbox_px" in item and item["bbox_px"] is not None:
                coords = item["bbox_px"]
                is_norm = False
            elif "bbox_norm" in item and item["bbox_norm"] is not None:
                coords = item["bbox_norm"]
                is_norm = True
            elif "bbox" in item and item["bbox"] is not None:
                coords = item["bbox"]
                is_norm = None
            else:
                raise ValueError(f"Box dict at index {idx} missing 'bbox_px', 'bbox_norm', or 'bbox'")
        elif isinstance(item, (list, tuple)):
            coords = item
            is_norm = None
        else:
            raise ValueError(f"Box at index {idx} must be a list/tuple [x0,y0,x1,y1] or dict")

        if not isinstance(coords, (list, tuple)) or len(coords) != 4:
            raise ValueError(f"Box at index {idx} must have 4 coordinates [x0, y0, x1, y1]")
        vals = [_as_strict_float(v, f"boxes[{idx}]") for v in coords]

        if is_norm is None:
            # Heuristic: all in [0.0, 1.0] and at least one non-integer or span <= 1.0 -> normalized
            all_unit = all(0.0 <= v <= 1.0 for v in vals)
            has_frac = any(not float(v).is_integer() for v in vals)
            is_norm = all_unit and (has_frac or (vals[2] - vals[0] <= 1.0 and vals[3] - vals[1] <= 1.0 and width > 2 and height > 2))

        if is_norm:
            x0 = int(round(max(0.0, min(1.0, vals[0])) * width))
            y0 = int(round(max(0.0, min(1.0, vals[1])) * height))
            x1 = int(round(max(0.0, min(1.0, vals[2])) * width))
            y1 = int(round(max(0.0, min(1.0, vals[3])) * height))
        else:
            x0 = int(round(max(0.0, min(float(width), vals[0]))))
            y0 = int(round(max(0.0, min(float(height), vals[1]))))
            x1 = int(round(max(0.0, min(float(width), vals[2]))))
            y1 = int(round(max(0.0, min(float(height), vals[3]))))

        if x1 <= x0 or y1 <= y0:
            raise ValueError(
                f"Box at index {idx} has non-positive area after clamping: [{x0}, {y0}, {x1}, {y1}]"
            )
        area = (x1 - x0) * (y1 - y0)
        out.append(
            {
                "bbox_px": [x0, y0, x1, y1],
                "foreground_pixels": area,
                "area_px": area,
                "centroid_px": [round(0.5 * (x0 + x1), 3), round(0.5 * (y0 + y1), 3)],
                "label": label,
                "custom_mark_id": mark_id,
                "source": "caller_supplied",
            }
        )
    return out


def overlay_grid_and_som(params: Mapping[str, Any]) -> dict[str, Any]:
    """Mode 1: Overlay alphanumeric coordinate grid (A1..H8) and/or Set-of-Mark boxes [M1..Mk]."""
    png_backend = str(params.get("png_backend", "auto")).strip().lower()
    rgb, _, in_meta = _load_image_from_params(
        params,
        b64_keys=("image_b64", "image_base64", "png_b64"),
        path_keys=("image_path", "path"),
        label="input",
        backend=png_backend,
    )
    h, w, _ = rgb.shape
    canvas = rgb.copy()

    draw_grid = _as_strict_bool(params.get("draw_grid", True), "draw_grid")
    draw_som = _as_strict_bool(params.get("draw_som", True), "draw_som")
    grid_cols = _as_strict_int(params.get("grid_cols", 8), "grid_cols", min_val=1, max_val=MAX_GRID_DIVISIONS)
    grid_rows = _as_strict_int(params.get("grid_rows", 8), "grid_rows", min_val=1, max_val=MAX_GRID_DIVISIONS)
    grid_alpha = _as_strict_float(params.get("grid_alpha", 0.35), "grid_alpha", min_val=0.05, max_val=1.0)
    max_marks = _as_strict_int(params.get("max_marks", 32), "max_marks", min_val=1, max_val=MAX_MARKS)
    mark_prefix = str(params.get("mark_prefix", "M")).strip().upper() or "M"
    if len(mark_prefix) > 4 or not mark_prefix.isalnum():
        raise ValueError("mark_prefix must be 1-4 alphanumeric characters")

    # 1. Draw alphanumeric coordinate grid
    grid_spec: dict[str, Any] = {
        "enabled": draw_grid,
        "cols": grid_cols,
        "rows": grid_rows,
        "col_labels": [_col_idx_to_label(c) for c in range(grid_cols)],
        "row_labels": [str(r + 1) for r in range(grid_rows)],
        "cells": {},
    }
    grid_color = (0, 150, 230)
    for r in range(grid_rows):
        y0 = int(round(r * h / grid_rows))
        y1 = int(round((r + 1) * h / grid_rows))
        for c in range(grid_cols):
            x0 = int(round(c * w / grid_cols))
            x1 = int(round((c + 1) * w / grid_cols))
            cell_id = f"{_col_idx_to_label(c)}{r + 1}"
            grid_spec["cells"][cell_id] = {
                "bbox_px": [x0, y0, x1, y1],
                "bbox_norm": [
                    round(x0 / w, 6),
                    round(y0 / h, 6),
                    round(x1 / w, 6),
                    round(y1 / h, 6),
                ],
            }

    if draw_grid:
        line_thickness = 1 if min(w, h) < 700 else 2
        for c in range(1, grid_cols):
            gx = int(round(c * w / grid_cols))
            _blend_rect(canvas, gx, 0, gx + line_thickness, h, grid_color, grid_alpha)
        for r in range(1, grid_rows):
            gy = int(round(r * h / grid_rows))
            _blend_rect(canvas, 0, gy, w, gy + line_thickness, grid_color, grid_alpha)
        # Outer frame
        _draw_rect_outline(canvas, 0, 0, w, h, grid_color, thickness=line_thickness, alpha=grid_alpha)

        # Draw crisp cell coordinate badges in top-left of each cell when cells are large enough
        cell_w = w / grid_cols
        cell_h = h / grid_rows
        if cell_w >= 20 and cell_h >= 14:
            font_scale = 2 if (cell_w >= 110 and cell_h >= 80) else 1
            for r in range(grid_rows):
                y0 = int(round(r * h / grid_rows))
                for c in range(grid_cols):
                    x0 = int(round(c * w / grid_cols))
                    cell_id = f"{_col_idx_to_label(c)}{r + 1}"
                    _draw_text_badge(
                        canvas,
                        cell_id,
                        x0 + 2,
                        y0 + 2,
                        bg_color=(15, 35, 65),
                        fg_color=(180, 235, 255),
                        border_color=(0, 150, 230),
                        scale=font_scale,
                        pad=1,
                        alpha=0.72,
                    )

    # 2. Set-of-Mark regions (caller-supplied OR automatic pure-NumPy detector)
    region_catalog: dict[str, dict[str, Any]] = {}
    mark_ids: list[str] = []
    detection_mode = "disabled"

    if draw_som:
        caller_boxes = params.get("boxes", params.get("marks"))
        if caller_boxes is not None:
            raw_regions = _normalize_caller_boxes(caller_boxes, w, h, max_marks)
            detection_mode = "caller_supplied"
        else:
            auto_detect = _as_strict_bool(params.get("auto_detect_regions", True), "auto_detect_regions")
            if auto_detect:
                contrast_th = (
                    _as_strict_float(params["contrast_threshold"], "contrast_threshold", min_val=1.0, max_val=255.0)
                    if params.get("contrast_threshold") is not None
                    else None
                )
                edge_th = _as_strict_float(params.get("edge_threshold", 35.0), "edge_threshold", min_val=1.0, max_val=255.0)
                min_area = (
                    _as_strict_int(params["min_region_area_px"], "min_region_area_px", min_val=1, max_val=w * h)
                    if params.get("min_region_area_px") is not None
                    else None
                )
                max_area_frac = _as_strict_float(
                    params.get("max_region_area_frac", 0.85),
                    "max_region_area_frac",
                    min_val=0.01,
                    max_val=1.0,
                )
                merge_gap = _as_strict_int(params.get("merge_gap_px", 2), "merge_gap_px", min_val=0, max_val=32)
                suppress_nested = _as_strict_bool(params.get("suppress_nested", True), "suppress_nested")
                raw_regions = detect_som_regions(
                    rgb,
                    contrast_threshold=contrast_th,
                    edge_threshold=edge_th,
                    min_region_area_px=min_area,
                    max_region_area_frac=max_area_frac,
                    merge_gap_px=merge_gap,
                    max_marks=max_marks,
                    suppress_nested=suppress_nested,
                )
                for reg in raw_regions:
                    reg["source"] = "auto_detected"
                detection_mode = "auto_detected"
            else:
                raw_regions = []
                detection_mode = "none"

        box_thickness = 2 if min(w, h) < 900 else 3
        badge_scale = 2 if min(w, h) >= 800 else 1
        seen_ids: set[str] = set()

        for idx, reg in enumerate(raw_regions, start=1):
            custom_id = reg.get("custom_mark_id")
            mark_id = custom_id if (custom_id and custom_id not in seen_ids) else f"{mark_prefix}{idx}"
            seen_ids.add(mark_id)
            badge = f"[{mark_id}]"

            x0, y0, x1, y1 = [int(v) for v in reg["bbox_px"]]
            cx, cy = float(reg["centroid_px"][0]), float(reg["centroid_px"][1])
            bw, bh = x1 - x0, y1 - y0
            area_px = bw * bh
            color = _SOM_PALETTE[(idx - 1) % len(_SOM_PALETTE)]

            _draw_rect_outline(canvas, x0, y0, x1, y1, color, thickness=box_thickness, alpha=0.95)
            # Place badge neatly just above top-left of bbox if room exists, else inside top-left
            badge_y = y0 - (7 * badge_scale + 5) if y0 >= (7 * badge_scale + 6) else y0 + 2
            _draw_text_badge(
                canvas,
                badge,
                x0,
                badge_y,
                bg_color=color,
                fg_color=(255, 255, 255),
                border_color=(15, 15, 15),
                scale=badge_scale,
                pad=2,
                alpha=0.95,
            )

            entry: dict[str, Any] = {
                "mark_id": mark_id,
                "badge": badge,
                "bbox_px": [x0, y0, x1, y1],
                "bbox_norm": [
                    round(x0 / w, 6),
                    round(y0 / h, 6),
                    round(x1 / w, 6),
                    round(y1 / h, 6),
                ],
                "width_px": bw,
                "height_px": bh,
                "centroid_px": [round(cx, 3), round(cy, 3)],
                "centroid_norm": [round(cx / w, 6), round(cy / h, 6)],
                "area_px": area_px,
                "area_norm": round(area_px / float(w * h), 6),
                "foreground_pixels": int(reg["foreground_pixels"]),
                "grid_ref": _bbox_to_grid_ref([x0, y0, x1, y1], w, h, grid_cols, grid_rows),
                "color_rgb": list(color),
                "source": reg.get("source", "auto_detected"),
            }
            if reg.get("label") is not None:
                entry["label"] = reg["label"]
            region_catalog[mark_id] = entry
            mark_ids.append(mark_id)

    annotated_png = encode_png(canvas, backend=png_backend)
    annotated_b64 = base64.b64encode(annotated_png).decode("ascii")
    saved_path = _maybe_save_output_png(annotated_png, params)

    result: dict[str, Any] = {
        "ok": True,
        "mode": "overlay_grid_and_som",
        "image_width": w,
        "image_height": h,
        "input_sha256": in_meta["sha256"],
        "decoder_backend": in_meta["decoder_backend"],
        "png_backend_requested": png_backend,
        "draw_grid": draw_grid,
        "draw_som": draw_som,
        "som_detection_mode": detection_mode,
        "num_marks": len(mark_ids),
        "mark_ids": mark_ids,
        "region_catalog": region_catalog,
        "grid_spec": grid_spec,
        "annotated_image_b64": annotated_b64,
        "annotated_image_sha256": _sha256_bytes(annotated_png),
        "annotated_image_bytes": len(annotated_png),
    }
    if saved_path is not None:
        result["output_path"] = saved_path
    return seal_receipt_sha256(result)


# ===========================================================================
# Mode 2: Active Crop-Zoom (`PyVision` / `ZoomEye`) + Enhancements & Affine
# ===========================================================================
def resize_nearest_numpy(rgb: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """Exact pixel-center nearest-neighbor resize in pure NumPy."""
    in_h, in_w, _ = rgb.shape
    if in_h == out_h and in_w == out_w:
        return rgb.copy()
    sy = np.clip(
        np.floor((np.arange(out_h, dtype=np.float64) + 0.5) * (in_h / float(out_h))).astype(np.int64),
        0,
        in_h - 1,
    )
    sx = np.clip(
        np.floor((np.arange(out_w, dtype=np.float64) + 0.5) * (in_w / float(out_w))).astype(np.int64),
        0,
        in_w - 1,
    )
    return rgb[np.ix_(sy, sx)].copy()


def resize_bilinear_numpy(rgb: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """Exact half-pixel-center bilinear resize in pure NumPy (matches PIL/OpenCV convention)."""
    in_h, in_w, _ = rgb.shape
    if in_h == out_h and in_w == out_w:
        return rgb.copy()
    if in_h == 1 and in_w == 1:
        return np.broadcast_to(rgb, (out_h, out_w, 3)).copy()

    img_f = rgb.astype(np.float64)
    sy = (np.arange(out_h, dtype=np.float64) + 0.5) * (in_h / float(out_h)) - 0.5
    sx = (np.arange(out_w, dtype=np.float64) + 0.5) * (in_w / float(out_w)) - 0.5
    sy = np.clip(sy, 0.0, float(in_h - 1))
    sx = np.clip(sx, 0.0, float(in_w - 1))

    y0 = np.floor(sy).astype(np.int64)
    x0 = np.floor(sx).astype(np.int64)
    y1 = np.minimum(y0 + 1, in_h - 1)
    x1 = np.minimum(x0 + 1, in_w - 1)
    wy = (sy - y0).reshape(out_h, 1, 1)
    wx = (sx - x0).reshape(1, out_w, 1)

    # Separable: interpolate along Y first, then X (fast & minimal temporary memory)
    interp_y = img_f[y0, :, :] * (1.0 - wy) + img_f[y1, :, :] * wy
    interp_xy = interp_y[:, x0, :] * (1.0 - wx) + interp_y[:, x1, :] * wx
    return np.clip(np.rint(interp_xy), 0.0, 255.0).astype(np.uint8)


def _resize_rgb(
    rgb: np.ndarray,
    out_h: int,
    out_w: int,
    interpolation: str,
    backend: str = "auto",
) -> np.ndarray:
    interp = str(interpolation or "bilinear").strip().lower()
    if interp not in ("nearest", "bilinear"):
        raise ValueError(f"Unsupported interpolation '{interpolation}'; expected 'nearest' or 'bilinear'")
    if backend in ("auto", "pil") and _HAS_PIL and _PILImage is not None:
        pil_img = _PILImage.fromarray(rgb, mode="RGB")
        resampler = (
            _PILImage.Resampling.NEAREST if interp == "nearest" else _PILImage.Resampling.BILINEAR
        )
        return np.asarray(pil_img.resize((out_w, out_h), resample=resampler), dtype=np.uint8).copy()
    if interp == "nearest":
        return resize_nearest_numpy(rgb, out_h, out_w)
    return resize_bilinear_numpy(rgb, out_h, out_w)


def apply_percentile_autocontrast(
    rgb: np.ndarray,
    *,
    low_percentile: float = 1.0,
    high_percentile: float = 99.0,
) -> np.ndarray:
    """Pure-NumPy per-channel percentile contrast stretch (safe on flat channels)."""
    if not (0.0 <= low_percentile < high_percentile <= 100.0):
        raise ValueError("Require 0 <= low_percentile < high_percentile <= 100")
    out = rgb.astype(np.float64).copy()
    for ch in range(3):
        plane = out[:, :, ch]
        lo = float(np.percentile(plane, low_percentile))
        hi = float(np.percentile(plane, high_percentile))
        if hi > lo + 1e-6:
            out[:, :, ch] = np.clip((plane - lo) * (255.0 / (hi - lo)), 0.0, 255.0)
    return np.rint(out).astype(np.uint8)


def apply_clahe_numpy(
    rgb: np.ndarray,
    *,
    clip_limit: float = 2.0,
    tile_grid: tuple[int, int] | None = None,
) -> np.ndarray:
    """Pure-NumPy Zuiderveld (1994) CLAHE on luminance channel with hue-preserving RGB scaling."""
    h, w, _ = rgb.shape
    if h < 2 or w < 2:
        return rgb.copy()

    img_f = rgb.astype(np.float64)
    luma_f = 0.299 * img_f[:, :, 0] + 0.587 * img_f[:, :, 1] + 0.114 * img_f[:, :, 2]
    luma_u8 = np.clip(np.rint(luma_f), 0.0, 255.0).astype(np.uint8)

    if tile_grid is None:
        ty = max(1, min(8, h // 32))
        tx = max(1, min(8, w // 32))
    else:
        ty = max(1, min(16, int(tile_grid[0])))
        tx = max(1, min(16, int(tile_grid[1])))

    y_edges = np.linspace(0, h, ty + 1, dtype=np.int64)
    x_edges = np.linspace(0, w, tx + 1, dtype=np.int64)

    # Build clipped-and-redistributed CDF lookup tables for every tile
    luts = np.zeros((ty, tx, 256), dtype=np.float64)
    y_centers = np.zeros(ty, dtype=np.float64)
    x_centers = np.zeros(tx, dtype=np.float64)

    for iy in range(ty):
        y0, y1 = int(y_edges[iy]), int(y_edges[iy + 1])
        y_centers[iy] = 0.5 * (y0 + y1 - 1)
        for ix in range(tx):
            x0, x1 = int(x_edges[ix]), int(x_edges[ix + 1])
            x_centers[ix] = 0.5 * (x0 + x1 - 1)
            tile = luma_u8[y0:y1, x0:x1]
            n_px = max(1, tile.size)
            hist = np.bincount(tile.ravel(), minlength=256).astype(np.float64)

            # Clip histogram and redistribute excess uniformly
            avg_bin = n_px / 256.0
            limit = max(1.0, float(clip_limit) * avg_bin)
            excess = float(np.sum(np.maximum(0.0, hist - limit)))
            hist = np.minimum(hist, limit)
            hist += excess / 256.0

            cdf = np.cumsum(hist)
            cdf_min = float(cdf[cdf > 0][0]) if np.any(cdf > 0) else 0.0
            denom = max(1e-9, float(cdf[-1]) - cdf_min)
            lut = np.clip((cdf - cdf_min) * (255.0 / denom), 0.0, 255.0)
            luts[iy, ix, :] = lut

    if ty == 1 and tx == 1:
        eq_luma = luts[0, 0, luma_u8]
    else:
        ys = np.arange(h, dtype=np.float64)
        xs = np.arange(w, dtype=np.float64)

        iy_hi = np.clip(np.searchsorted(y_centers, ys, side="right"), 0, ty - 1)
        iy_lo = np.clip(iy_hi - 1, 0, ty - 1)
        dy_span = np.maximum(1e-9, y_centers[iy_hi] - y_centers[iy_lo])
        wy = np.where(iy_hi == iy_lo, 0.0, np.clip((ys - y_centers[iy_lo]) / dy_span, 0.0, 1.0))

        ix_hi = np.clip(np.searchsorted(x_centers, xs, side="right"), 0, tx - 1)
        ix_lo = np.clip(ix_hi - 1, 0, tx - 1)
        dx_span = np.maximum(1e-9, x_centers[ix_hi] - x_centers[ix_lo])
        wx = np.where(ix_hi == ix_lo, 0.0, np.clip((xs - x_centers[ix_lo]) / dx_span, 0.0, 1.0))

        v00 = luts[iy_lo[:, None], ix_lo[None, :], luma_u8]
        v01 = luts[iy_lo[:, None], ix_hi[None, :], luma_u8]
        v10 = luts[iy_hi[:, None], ix_lo[None, :], luma_u8]
        v11 = luts[iy_hi[:, None], ix_hi[None, :], luma_u8]

        wx2 = wx.reshape(1, w)
        wy2 = wy.reshape(h, 1)
        top = v00 * (1.0 - wx2) + v01 * wx2
        bot = v10 * (1.0 - wx2) + v11 * wx2
        eq_luma = top * (1.0 - wy2) + bot * wy2

    # Scale RGB smoothly to preserve color ratios while handling black pixels cleanly
    out = np.empty_like(img_f)
    nonzero = luma_f > 1.0
    ratio = np.ones((h, w), dtype=np.float64)
    ratio[nonzero] = eq_luma[nonzero] / luma_f[nonzero]
    for ch in range(3):
        plane = np.where(nonzero, img_f[:, :, ch] * ratio, eq_luma)
        out[:, :, ch] = np.clip(plane, 0.0, 255.0)
    return np.rint(out).astype(np.uint8)


def _gaussian_kernel_1d(win_size: int, sigma: float) -> np.ndarray:
    half = win_size // 2
    coords = np.arange(-half, half + 1, dtype=np.float64)
    k = np.exp(-0.5 * (coords / float(sigma)) ** 2)
    return k / float(np.sum(k))


def _convolve_separable_2d(plane: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Fast exact reflect-padded 2D separable convolution in pure NumPy."""
    h, w = plane.shape
    k = int(kernel.shape[0])
    if k <= 1:
        return plane.copy()
    r = k // 2
    pad_mode = "reflect" if (h > r and w > r) else "edge"

    # Horizontal
    pad_x = np.pad(plane, ((0, 0), (r, r)), mode=pad_mode)
    tmp = np.zeros((h, w), dtype=np.float64)
    for i in range(k):
        tmp += float(kernel[i]) * pad_x[:, i : i + w]

    # Vertical
    pad_y = np.pad(tmp, ((r, r), (0, 0)), mode=pad_mode)
    out = np.zeros((h, w), dtype=np.float64)
    for i in range(k):
        out += float(kernel[i]) * pad_y[i : i + h, :]
    return out


def apply_unsharp_mask_numpy(
    rgb: np.ndarray,
    *,
    amount: float = 1.0,
    radius: float = 1.0,
    threshold: float = 0.0,
) -> np.ndarray:
    """Pure-NumPy Gaussian unsharp-mask edge sharpening for crisp text/pin labels."""
    sigma = max(0.3, float(radius))
    win = max(3, int(2 * math.ceil(2.5 * sigma) + 1))
    win = min(win, 21)
    if win % 2 == 0:
        win += 1
    kernel = _gaussian_kernel_1d(win, sigma)

    img_f = rgb.astype(np.float64)
    out = np.empty_like(img_f)
    for ch in range(3):
        plane = img_f[:, :, ch]
        blurred = _convolve_separable_2d(plane, kernel)
        detail = plane - blurred
        if threshold > 0.0:
            detail = np.where(np.abs(detail) >= threshold, detail, 0.0)
        out[:, :, ch] = np.clip(plane + float(amount) * detail, 0.0, 255.0)
    return np.rint(out).astype(np.uint8)


def map_source_to_crop_point(
    x_src: float,
    y_src: float,
    affine_transform: Mapping[str, Any],
) -> tuple[float, float]:
    """Map source image pixel `(x_src, y_src)` into zoomed crop pixel coordinates."""
    m = affine_transform["source_to_crop_matrix"]
    xc = m[0][0] * x_src + m[0][1] * y_src + m[0][2]
    yc = m[1][0] * x_src + m[1][1] * y_src + m[1][2]
    return (float(xc), float(yc))


def map_crop_to_source_point(
    x_crop: float,
    y_crop: float,
    affine_transform: Mapping[str, Any],
) -> tuple[float, float]:
    """Map zoomed crop pixel `(x_crop, y_crop)` back to source image pixel coordinates."""
    m = affine_transform["crop_to_source_matrix"]
    xs = m[0][0] * x_crop + m[0][1] * y_crop + m[0][2]
    ys = m[1][0] * x_crop + m[1][1] * y_crop + m[1][2]
    return (float(xs), float(ys))


def active_crop_zoom(params: Mapping[str, Any]) -> dict[str, Any]:
    """Mode 2: PyVision/ZoomEye active regional crop, upscale, enhancement & exact affine."""
    png_backend = str(params.get("png_backend", "auto")).strip().lower()
    rgb, _, in_meta = _load_image_from_params(
        params,
        b64_keys=("image_b64", "image_base64", "png_b64"),
        path_keys=("image_path", "path"),
        label="input",
        backend=png_backend,
    )
    h, w, _ = rgb.shape

    grid_cols = _as_strict_int(params.get("grid_cols", 8), "grid_cols", min_val=1, max_val=MAX_GRID_DIVISIONS)
    grid_rows = _as_strict_int(params.get("grid_rows", 8), "grid_rows", min_val=1, max_val=MAX_GRID_DIVISIONS)

    # Resolve target crop region from grid_ref, mark_id+region_catalog, bbox_norm, or bbox_px
    grid_ref = params.get("grid_ref", params.get("grid_cell"))
    mark_id = params.get("mark_id")
    bbox_norm = params.get("bbox_norm")
    bbox_px = params.get("bbox_px")
    canonical_grid_ref: str | None = None
    target_source: str

    if grid_ref is not None:
        parsed = parse_grid_ref(str(grid_ref), w, h, grid_cols=grid_cols, grid_rows=grid_rows)
        raw_x0, raw_y0, raw_x1, raw_y1 = parsed["bbox_px"]
        canonical_grid_ref = parsed["canonical_ref"]
        target_source = "grid_ref"
    elif mark_id is not None:
        catalog = params.get("region_catalog")
        if not isinstance(catalog, Mapping) or str(mark_id) not in catalog:
            raise ValueError(f"mark_id '{mark_id}' not found in supplied 'region_catalog'")
        entry = catalog[str(mark_id)]
        if not isinstance(entry, Mapping) or "bbox_px" not in entry:
            raise ValueError(f"Catalog entry for '{mark_id}' missing 'bbox_px'")
        raw_x0, raw_y0, raw_x1, raw_y1 = [int(v) for v in entry["bbox_px"]]
        target_source = "mark_id"
    elif bbox_norm is not None:
        if not isinstance(bbox_norm, (list, tuple)) or len(bbox_norm) != 4:
            raise ValueError("'bbox_norm' must be a 4-element list [x0, y0, x1, y1]")
        nx0, ny0, nx1, ny1 = [_as_strict_float(v, "bbox_norm[]") for v in bbox_norm]
        raw_x0 = int(round(nx0 * w))
        raw_y0 = int(round(ny0 * h))
        raw_x1 = int(round(nx1 * w))
        raw_y1 = int(round(ny1 * h))
        target_source = "bbox_norm"
    elif bbox_px is not None:
        if not isinstance(bbox_px, (list, tuple)) or len(bbox_px) != 4:
            raise ValueError("'bbox_px' must be a 4-element list [x0, y0, x1, y1]")
        raw_x0, raw_y0, raw_x1, raw_y1 = [int(round(_as_strict_float(v, "bbox_px[]"))) for v in bbox_px]
        target_source = "bbox_px"
    else:
        raise ValueError(
            "active_crop_zoom requires one of 'grid_ref'/'grid_cell', 'bbox_norm', 'bbox_px', or 'mark_id' + 'region_catalog'"
        )

    # Optional context padding before boundary clamping
    pad_px = _as_strict_int(params.get("pad_px", 0), "pad_px", min_val=0, max_val=max(w, h))
    pad_frac = _as_strict_float(params.get("pad_frac", 0.0), "pad_frac", min_val=0.0, max_val=1.0)
    if pad_frac > 0.0:
        pad_x = pad_px + int(round((raw_x1 - raw_x0) * pad_frac))
        pad_y = pad_px + int(round((raw_y1 - raw_y0) * pad_frac))
    else:
        pad_x = pad_px
        pad_y = pad_px

    unclamped = [raw_x0 - pad_x, raw_y0 - pad_y, raw_x1 + pad_x, raw_y1 + pad_y]
    x0 = max(0, min(w, unclamped[0]))
    y0 = max(0, min(h, unclamped[1]))
    x1 = max(0, min(w, unclamped[2]))
    y1 = max(0, min(h, unclamped[3]))
    was_clamped = [x0, y0, x1, y1] != unclamped

    if x1 <= x0 or y1 <= y0:
        raise ValueError(
            f"Crop region has empty area after clamping to {w}x{h}: clamped={[x0, y0, x1, y1]}"
        )

    crop_w = x1 - x0
    crop_h = y1 - y0
    crop = rgb[y0:y1, x0:x1, :].copy()

    scale = _as_strict_float(params.get("scale", 2.0), "scale", min_val=1.0, max_val=MAX_SCALE_FACTOR)
    interpolation = str(params.get("interpolation", "bilinear")).strip().lower()
    out_w = max(1, int(round(crop_w * scale)))
    out_h = max(1, int(round(crop_h * scale)))
    if out_w > MAX_IMAGE_DIM or out_h > MAX_IMAGE_DIM or out_w * out_h > MAX_IMAGE_PIXELS:
        raise ValueError(
            f"Upscaled crop dimensions {out_w}x{out_h} exceed safety cap ({MAX_IMAGE_DIM} dim, {MAX_IMAGE_PIXELS} px)"
        )

    zoomed = _resize_rgb(crop, out_h, out_w, interpolation=interpolation, backend=png_backend)

    # Optional contrast enhancement (percentile autocontrast or CLAHE)
    autocontrast = _as_strict_bool(params.get("autocontrast", False), "autocontrast")
    clahe_flag = _as_strict_bool(params.get("clahe", False), "clahe")
    contrast_method = str(params.get("contrast_method", "")).strip().lower()
    enhancements_applied: list[str] = []

    if clahe_flag or contrast_method == "clahe":
        clip_limit = _as_strict_float(params.get("clahe_clip_limit", 2.0), "clahe_clip_limit", min_val=0.5, max_val=20.0)
        zoomed = apply_clahe_numpy(zoomed, clip_limit=clip_limit)
        enhancements_applied.append("clahe")
    elif autocontrast or contrast_method == "percentile":
        lo_p = _as_strict_float(params.get("autocontrast_low_pct", 1.0), "autocontrast_low_pct", min_val=0.0, max_val=49.0)
        hi_p = _as_strict_float(params.get("autocontrast_high_pct", 99.0), "autocontrast_high_pct", min_val=51.0, max_val=100.0)
        zoomed = apply_percentile_autocontrast(zoomed, low_percentile=lo_p, high_percentile=hi_p)
        enhancements_applied.append("percentile_autocontrast")

    # Optional unsharp-mask edge sharpening
    unsharp = _as_strict_bool(params.get("unsharp_mask", False), "unsharp_mask")
    if unsharp:
        u_amt = _as_strict_float(params.get("unsharp_amount", 1.2), "unsharp_amount", min_val=0.0, max_val=5.0)
        u_rad = _as_strict_float(params.get("unsharp_radius", 1.0), "unsharp_radius", min_val=0.3, max_val=8.0)
        u_thr = _as_strict_float(params.get("unsharp_threshold", 0.0), "unsharp_threshold", min_val=0.0, max_val=128.0)
        zoomed = apply_unsharp_mask_numpy(zoomed, amount=u_amt, radius=u_rad, threshold=u_thr)
        enhancements_applied.append("unsharp_mask")

    # Exact reversible 3x3 homogeneous source <-> crop affine transform
    sx = out_w / float(crop_w)
    sy = out_h / float(crop_h)
    tx = -sx * float(x0)
    ty = -sy * float(y0)
    inv_sx = float(crop_w) / float(out_w)
    inv_sy = float(crop_h) / float(out_h)

    affine_transform: dict[str, Any] = {
        "scale_x": sx,
        "scale_y": sy,
        "offset_x_px": x0,
        "offset_y_px": y0,
        "source_to_crop_matrix": [
            [sx, 0.0, tx],
            [0.0, sy, ty],
            [0.0, 0.0, 1.0],
        ],
        "crop_to_source_matrix": [
            [inv_sx, 0.0, float(x0)],
            [0.0, inv_sy, float(y0)],
            [0.0, 0.0, 1.0],
        ],
        "source_size_px": [w, h],
        "crop_source_bbox_px": [x0, y0, x1, y1],
        "crop_source_bbox_norm": [
            round(x0 / w, 6),
            round(y0 / h, 6),
            round(x1 / w, 6),
            round(y1 / h, 6),
        ],
        "zoomed_size_px": [out_w, out_h],
    }

    zoomed_png = encode_png(zoomed, backend=png_backend)
    zoomed_b64 = base64.b64encode(zoomed_png).decode("ascii")
    saved_path = _maybe_save_output_png(zoomed_png, params)

    result: dict[str, Any] = {
        "ok": True,
        "mode": "active_crop_zoom",
        "source_width": w,
        "source_height": h,
        "input_sha256": in_meta["sha256"],
        "decoder_backend": in_meta["decoder_backend"],
        "target_source": target_source,
        "grid_ref": canonical_grid_ref,
        "crop_bbox_px": [x0, y0, x1, y1],
        "crop_bbox_norm": [
            round(x0 / w, 6),
            round(y0 / h, 6),
            round(x1 / w, 6),
            round(y1 / h, 6),
        ],
        "crop_width": crop_w,
        "crop_height": crop_h,
        "was_clamped": was_clamped,
        "scale_requested": scale,
        "interpolation": interpolation,
        "zoomed_width": out_w,
        "zoomed_height": out_h,
        "enhancements_applied": enhancements_applied,
        "affine_transform": affine_transform,
        "zoomed_image_b64": zoomed_b64,
        "zoomed_image_sha256": _sha256_bytes(zoomed_png),
        "zoomed_image_bytes": len(zoomed_png),
    }
    if saved_path is not None:
        result["output_path"] = saved_path
    return seal_receipt_sha256(result)


# ===========================================================================
# Mode 3: Programmatic Visual Diff (`ChartMimic` / `UI2Code^N`) + Polish Guard
# ===========================================================================
def compute_mse_psnr(
    ref_rgb: np.ndarray,
    cand_rgb: np.ndarray,
) -> dict[str, Any]:
    """Compute exact MSE, RMSE, MAE, max_abs_diff, and finite JSON-safe PSNR (dB)."""
    if ref_rgb.shape != cand_rgb.shape:
        raise ValueError(f"Image shape mismatch: reference={ref_rgb.shape} vs candidate={cand_rgb.shape}")
    diff = ref_rgb.astype(np.float64) - cand_rgb.astype(np.float64)
    abs_diff = np.abs(diff)
    mse = float(np.mean(diff * diff))
    mae = float(np.mean(abs_diff))
    max_abs = float(np.max(abs_diff)) if abs_diff.size > 0 else 0.0
    exact_match = mse == 0.0
    if exact_match:
        psnr_db = PSNR_EXACT_ZERO_CAP_DB
    else:
        psnr_db = float(10.0 * math.log10((255.0 ** 2) / mse))
    return {
        "mse": mse,
        "rmse": math.sqrt(mse),
        "mae": mae,
        "max_abs_diff": max_abs,
        "psnr_db": psnr_db,
        "exact_match": exact_match,
    }


def _uniform_box_filter_2d(plane: np.ndarray, win_size: int) -> np.ndarray:
    """Exact reflect-padded 2D uniform window average via pure-NumPy separable box filter."""
    if win_size <= 1:
        return plane.copy()
    kernel = np.full(win_size, 1.0 / float(win_size), dtype=np.float64)
    return _convolve_separable_2d(plane, kernel)


def _ssim_plane(
    x: np.ndarray,
    y: np.ndarray,
    *,
    window_type: str = "gaussian",
    win_size: int = 11,
    sigma: float = 1.5,
    data_range: float = 255.0,
    k1: float = 0.01,
    k2: float = 0.03,
) -> float:
    """Exact Wang et al. (2004) windowed luminance-contrast-structure SSIM on a 2D plane."""
    h, w = x.shape
    eff_win = min(int(win_size), h, w)
    if eff_win % 2 == 0:
        eff_win = max(1, eff_win - 1)

    c1 = (k1 * data_range) ** 2
    c2 = (k2 * data_range) ** 2

    if window_type == "gaussian":
        kernel = _gaussian_kernel_1d(eff_win, sigma)
        blur = lambda arr: _convolve_separable_2d(arr, kernel)
    elif window_type == "uniform":
        blur = lambda arr: _uniform_box_filter_2d(arr, eff_win)
    else:
        raise ValueError(f"Unsupported ssim_window '{window_type}'; expected 'gaussian' or 'uniform'")

    mu_x = blur(x)
    mu_y = blur(y)
    mu_x2 = mu_x * mu_x
    mu_y2 = mu_y * mu_y
    mu_xy = mu_x * mu_y

    sigma_x2 = np.maximum(0.0, blur(x * x) - mu_x2)
    sigma_y2 = np.maximum(0.0, blur(y * y) - mu_y2)
    sigma_xy = blur(x * y) - mu_xy

    num = (2.0 * mu_xy + c1) * (2.0 * sigma_xy + c2)
    den = (mu_x2 + mu_y2 + c1) * (sigma_x2 + sigma_y2 + c2)
    ssim_map = num / den
    val = float(np.mean(ssim_map))
    return max(-1.0, min(1.0, val))


def compute_ssim_numpy(
    ref_rgb: np.ndarray,
    cand_rgb: np.ndarray,
    *,
    window_type: str = "gaussian",
    win_size: int = 11,
    sigma: float = 1.5,
) -> dict[str, Any]:
    """Compute exact pure-NumPy Mean Structural Similarity (SSIM) across RGB channels & luminance."""
    if ref_rgb.shape != cand_rgb.shape:
        raise ValueError(f"Image shape mismatch: reference={ref_rgb.shape} vs candidate={cand_rgb.shape}")
    if np.array_equal(ref_rgb, cand_rgb):
        return {
            "ssim": 1.0,
            "ssim_per_channel": [1.0, 1.0, 1.0],
            "ssim_luma": 1.0,
            "window_type": window_type,
            "win_size": int(win_size),
        }
    ref_f = ref_rgb.astype(np.float64)
    cand_f = cand_rgb.astype(np.float64)
    per_ch = [
        _ssim_plane(
            ref_f[:, :, ch],
            cand_f[:, :, ch],
            window_type=window_type,
            win_size=win_size,
            sigma=sigma,
        )
        for ch in range(3)
    ]
    ref_luma = 0.299 * ref_f[:, :, 0] + 0.587 * ref_f[:, :, 1] + 0.114 * ref_f[:, :, 2]
    cand_luma = 0.299 * cand_f[:, :, 0] + 0.587 * cand_f[:, :, 1] + 0.114 * cand_f[:, :, 2]
    ssim_luma = _ssim_plane(
        ref_luma,
        cand_luma,
        window_type=window_type,
        win_size=win_size,
        sigma=sigma,
    )
    mean_ssim = max(-1.0, min(1.0, float(sum(per_ch) / 3.0)))
    return {
        "ssim": mean_ssim,
        "ssim_per_channel": per_ch,
        "ssim_luma": ssim_luma,
        "window_type": window_type,
        "win_size": int(win_size),
    }


class VisualPolishGuard:
    """Monotonic Visual Polish Loop Gate (`ChartMimic` / `UI2Code^N`).

    Tracks `round_idx -> ssim` across iterative VLM rendering/patching rounds,
    accepts strict/monotonic improvements, triggers automatic rollback whenever a
    candidate patch lowers SSIM below the best verified round, and seals an
    auditable canonical SHA-256 receipt over the entire polish trajectory.
    """

    def __init__(
        self,
        *,
        target_ssim: float = 0.99,
        min_delta_ssim: float = 0.0,
        task_id: str = "visual_polish_session",
    ) -> None:
        self.target_ssim = _as_strict_float(target_ssim, "target_ssim", min_val=-1.0, max_val=1.0)
        self.min_delta_ssim = _as_strict_float(min_delta_ssim, "min_delta_ssim", min_val=0.0, max_val=1.0)
        self.task_id = str(task_id or "visual_polish_session")
        self.rounds: list[dict[str, Any]] = []
        self.best_round: int | None = None
        self.best_ssim: float | None = None
        self.best_candidate_sha256: str | None = None
        self.best_artifact: Any = None
        self.rollback_count: int = 0
        self.accepted_count: int = 0
        self._last_round_idx: int | None = None

    @property
    def converged(self) -> bool:
        return self.best_ssim is not None and self.best_ssim >= self.target_ssim

    def evaluate_round(
        self,
        round_idx: int,
        ssim: float,
        *,
        candidate_sha256: str = "",
        artifact: Any = None,
        mse: float | None = None,
        psnr_db: float | None = None,
        num_diff_regions: int | None = None,
        note: str = "",
    ) -> dict[str, Any]:
        """Record a candidate round, enforce monotonic SSIM improvement, and trigger rollback on regression."""
        r_idx = _as_strict_int(round_idx, "round_idx", min_val=0)
        if self._last_round_idx is not None and r_idx <= self._last_round_idx:
            raise ValueError(
                f"round_idx must be strictly increasing: got {r_idx} after {self._last_round_idx}"
            )
        cur_ssim = _as_strict_float(ssim, "ssim", min_val=-1.0, max_val=1.0)
        if mse is not None:
            mse = _as_strict_float(mse, "mse", min_val=0.0)
        if psnr_db is not None:
            psnr_db = _as_strict_float(psnr_db, "psnr_db", min_val=0.0)
        if num_diff_regions is not None:
            num_diff_regions = _as_strict_int(num_diff_regions, "num_diff_regions", min_val=0)

        prev_best_round = self.best_round
        prev_best_ssim = self.best_ssim

        if self.best_ssim is None:
            decision = "BASELINE"
            accepted = True
            rollback_triggered = False
            rollback_to_round = None
            ssim_delta = 0.0
            self.best_round = r_idx
            self.best_ssim = cur_ssim
            self.best_candidate_sha256 = str(candidate_sha256)
            self.best_artifact = copy.deepcopy(artifact)
            self.accepted_count += 1
        else:
            ssim_delta = cur_ssim - self.best_ssim
            if cur_ssim < self.best_ssim:
                # Regressive patch -> automatic rollback to best verified round!
                decision = "ROLLBACK"
                accepted = False
                rollback_triggered = True
                rollback_to_round = self.best_round
                self.rollback_count += 1
            elif ssim_delta > self.min_delta_ssim or (self.min_delta_ssim == 0.0 and cur_ssim > self.best_ssim):
                decision = "ACCEPT"
                accepted = True
                rollback_triggered = False
                rollback_to_round = None
                self.best_round = r_idx
                self.best_ssim = cur_ssim
                self.best_candidate_sha256 = str(candidate_sha256)
                self.best_artifact = copy.deepcopy(artifact)
                self.accepted_count += 1
            else:
                # Tied / below min_delta_ssim improvement threshold (no regression, keep best)
                decision = "NO_IMPROVEMENT"
                accepted = False
                rollback_triggered = False
                rollback_to_round = self.best_round

        self._last_round_idx = r_idx
        record: dict[str, Any] = {
            "round_idx": r_idx,
            "ssim": cur_ssim,
            "prev_best_round": prev_best_round,
            "prev_best_ssim": prev_best_ssim,
            "ssim_delta_from_best": ssim_delta,
            "decision": decision,
            "accepted": accepted,
            "rollback_triggered": rollback_triggered,
            "rollback_to_round": rollback_to_round,
            "best_round_after": self.best_round,
            "best_ssim_after": self.best_ssim,
            "best_candidate_sha256": self.best_candidate_sha256,
            "candidate_sha256": str(candidate_sha256),
            "mse": mse,
            "psnr_db": psnr_db,
            "num_diff_regions": num_diff_regions,
            "converged": self.converged,
            "note": str(note),
        }
        self.rounds.append(record)

        step_response = dict(record)
        step_response["active_artifact"] = copy.deepcopy(self.best_artifact)
        if rollback_triggered:
            step_response["restored_artifact"] = copy.deepcopy(self.best_artifact)
        return step_response

    def evaluate_diff_result(
        self,
        round_idx: int,
        diff_result: Mapping[str, Any],
        *,
        artifact: Any = None,
        note: str = "",
    ) -> dict[str, Any]:
        """Convenience adapter consuming a `programmatic_visual_diff` output dict directly."""
        if not diff_result.get("ok"):
            raise ValueError(f"Cannot advance VisualPolishGuard on failed diff result: {diff_result.get('error')}")
        return self.evaluate_round(
            round_idx=round_idx,
            ssim=diff_result["ssim"],
            candidate_sha256=str(diff_result.get("candidate_sha256", "")),
            artifact=artifact,
            mse=diff_result.get("mse"),
            psnr_db=diff_result.get("psnr_db"),
            num_diff_regions=diff_result.get("num_diff_regions"),
            note=note,
        )

    def build_receipt(self) -> dict[str, Any]:
        """Build and seal a canonical SHA-256 receipt for the polish trajectory."""
        payload = {
            "receipt_type": "visual_polish_guard_receipt_v1",
            "task_id": self.task_id,
            "target_ssim": self.target_ssim,
            "min_delta_ssim": self.min_delta_ssim,
            "total_rounds": len(self.rounds),
            "accepted_count": self.accepted_count,
            "rollback_count": self.rollback_count,
            "best_round": self.best_round,
            "best_ssim": self.best_ssim,
            "best_candidate_sha256": self.best_candidate_sha256,
            "converged": self.converged,
            "monotonic_best_trajectory": [r["best_ssim_after"] for r in self.rounds],
            "rounds": self.rounds,
        }
        return seal_receipt_sha256(payload)

    @staticmethod
    def verify_receipt(receipt: Mapping[str, Any]) -> tuple[bool, str]:
        """Verify canonical SHA-256 integrity AND monotonic-best invariant of a guard receipt."""
        ok, reason = verify_receipt_detailed(receipt)
        if not ok:
            return False, reason
        traj = receipt.get("monotonic_best_trajectory")
        if isinstance(traj, list):
            for i in range(1, len(traj)):
                if float(traj[i]) < float(traj[i - 1]):
                    return False, f"Monotonic best SSIM invariant violated at index {i}"
        return True, "verified"

    def to_state_dict(self) -> dict[str, Any]:
        """Serialize guard state for stateless JSON tool-call persistence."""
        return _to_json_safe(
            {
                "task_id": self.task_id,
                "target_ssim": self.target_ssim,
                "min_delta_ssim": self.min_delta_ssim,
                "best_round": self.best_round,
                "best_ssim": self.best_ssim,
                "best_candidate_sha256": self.best_candidate_sha256,
                "best_artifact": self.best_artifact,
                "rollback_count": self.rollback_count,
                "accepted_count": self.accepted_count,
                "last_round_idx": self._last_round_idx,
                "rounds": self.rounds,
            }
        )

    @classmethod
    def from_state_dict(cls, state: Mapping[str, Any]) -> "VisualPolishGuard":
        """Reconstruct a `VisualPolishGuard` from a serialized state dict."""
        if not isinstance(state, Mapping):
            raise ValueError("polish_guard_state must be a dict")
        guard = cls(
            target_ssim=state.get("target_ssim", 0.99),
            min_delta_ssim=state.get("min_delta_ssim", 0.0),
            task_id=str(state.get("task_id", "visual_polish_session")),
        )
        guard.best_round = state.get("best_round")
        guard.best_ssim = state.get("best_ssim")
        guard.best_candidate_sha256 = state.get("best_candidate_sha256")
        guard.best_artifact = copy.deepcopy(state.get("best_artifact"))
        guard.rollback_count = int(state.get("rollback_count", 0))
        guard.accepted_count = int(state.get("accepted_count", 0))
        guard._last_round_idx = state.get("last_round_idx")
        rounds = state.get("rounds", [])
        if not isinstance(rounds, list):
            raise ValueError("polish_guard_state['rounds'] must be a list")
        guard.rounds = copy.deepcopy(rounds)
        return guard


def programmatic_visual_diff(params: Mapping[str, Any]) -> dict[str, Any]:
    """Mode 3: Deterministic reference vs candidate visual diff, diff-region SoM overlay & guard."""
    png_backend = str(params.get("png_backend", "auto")).strip().lower()
    ref_rgb, _, ref_meta = _load_image_from_params(
        params,
        b64_keys=("reference_b64", "reference_base64", "ref_b64"),
        path_keys=("reference_path", "ref_path"),
        label="reference",
        backend=png_backend,
    )
    cand_rgb, _, cand_meta = _load_image_from_params(
        params,
        b64_keys=("candidate_b64", "candidate_base64", "cand_b64"),
        path_keys=("candidate_path", "cand_path"),
        label="candidate",
        backend=png_backend,
    )

    ref_h, ref_w, _ = ref_rgb.shape
    cand_h, cand_w, _ = cand_rgb.shape
    candidate_resized = False

    if (cand_h, cand_w) != (ref_h, ref_w):
        allow_resize = _as_strict_bool(
            params.get("resize_candidate_to_reference", False),
            "resize_candidate_to_reference",
        )
        if not allow_resize:
            raise ValueError(
                f"Dimension mismatch: reference is {ref_w}x{ref_h}, candidate is {cand_w}x{cand_h} "
                f"(pass resize_candidate_to_reference=True to rescale candidate)"
            )
        cand_rgb = _resize_rgb(cand_rgb, ref_h, ref_w, interpolation="bilinear", backend=png_backend)
        candidate_resized = True

    diff_threshold = _as_strict_float(params.get("diff_threshold", 10.0), "diff_threshold", min_val=0.0, max_val=255.0)
    cluster_gap_px = _as_strict_int(params.get("cluster_gap_px", 4), "cluster_gap_px", min_val=0, max_val=64)
    min_diff_pixels = _as_strict_int(params.get("min_diff_pixels", 1), "min_diff_pixels", min_val=1, max_val=ref_h * ref_w)
    top_k = _as_strict_int(params.get("top_k", 16), "top_k", min_val=1, max_val=MAX_DIFF_REGIONS)
    ssim_window = str(params.get("ssim_window", "gaussian")).strip().lower()
    ssim_win_size = _as_strict_int(params.get("ssim_win_size", 11), "ssim_win_size", min_val=3, max_val=31)
    if ssim_win_size % 2 == 0:
        raise ValueError(f"ssim_win_size must be odd, got {ssim_win_size}")
    ssim_sigma = _as_strict_float(params.get("ssim_sigma", 1.5), "ssim_sigma", min_val=0.2, max_val=10.0)
    grid_cols = _as_strict_int(params.get("grid_cols", 8), "grid_cols", min_val=1, max_val=MAX_GRID_DIVISIONS)
    grid_rows = _as_strict_int(params.get("grid_rows", 8), "grid_rows", min_val=1, max_val=MAX_GRID_DIVISIONS)

    # 1. Exact pixel metrics & SSIM
    px_metrics = compute_mse_psnr(ref_rgb, cand_rgb)
    ssim_metrics = compute_ssim_numpy(
        ref_rgb,
        cand_rgb,
        window_type=ssim_window,
        win_size=ssim_win_size,
        sigma=ssim_sigma,
    )

    abs_diff = np.abs(ref_rgb.astype(np.float64) - cand_rgb.astype(np.float64))
    max_ch_diff = np.max(abs_diff, axis=2)
    mean_ch_diff = np.mean(abs_diff, axis=2)
    changed_mask = max_ch_diff > diff_threshold

    num_pixels_changed = int(np.count_nonzero(changed_mask))
    total_pixels = ref_h * ref_w
    pct_pixels_changed = 100.0 * num_pixels_changed / float(total_pixels)

    # 2. Cluster differing pixels into discrete bounding boxes (exact unbloated bounds!)
    raw_clusters = _connected_components_rle(
        changed_mask,
        merge_gap_px=cluster_gap_px,
        connectivity=8,
    )
    enriched: list[dict[str, Any]] = []
    for cl in raw_clusters:
        if cl["foreground_pixels"] < min_diff_pixels:
            continue
        x0, y0, x1, y1 = cl["bbox_px"]
        sub_mask = changed_mask[y0:y1, x0:x1]
        sub_mean = mean_ch_diff[y0:y1, x0:x1][sub_mask]
        sub_max = max_ch_diff[y0:y1, x0:x1][sub_mask]
        reg_mean_diff = float(np.mean(sub_mean)) if sub_mean.size > 0 else 0.0
        reg_max_diff = float(np.max(sub_max)) if sub_max.size > 0 else 0.0
        changed_px = int(cl["foreground_pixels"])
        severity = changed_px * (reg_mean_diff / 255.0)
        enriched.append(
            {
                "bbox_px": [x0, y0, x1, y1],
                "bbox_norm": [
                    round(x0 / ref_w, 6),
                    round(y0 / ref_h, 6),
                    round(x1 / ref_w, 6),
                    round(y1 / ref_h, 6),
                ],
                "width_px": x1 - x0,
                "height_px": y1 - y0,
                "centroid_px": cl["centroid_px"],
                "centroid_norm": [
                    round(cl["centroid_px"][0] / ref_w, 6),
                    round(cl["centroid_px"][1] / ref_h, 6),
                ],
                "area_px": int(cl["area_px"]),
                "changed_pixels": changed_px,
                "mean_abs_diff": round(reg_mean_diff, 4),
                "max_abs_diff": round(reg_max_diff, 4),
                "severity_score": round(severity, 4),
                "grid_ref": _bbox_to_grid_ref([x0, y0, x1, y1], ref_w, ref_h, grid_cols, grid_rows),
            }
        )

    enriched.sort(
        key=lambda r: (
            -r["severity_score"],
            -r["changed_pixels"],
            -r["area_px"],
            r["bbox_px"][1],
            r["bbox_px"][0],
        )
    )
    total_regions_detected = len(enriched)
    diff_regions: list[dict[str, Any]] = []
    for idx, reg in enumerate(enriched[:top_k], start=1):
        rid = f"D{idx}"
        item = {"region_id": rid, "badge": f"[{rid}]", **reg}
        diff_regions.append(item)

    # 3. Render crisp Red Numbered Set-of-Mark Diff Overlay PNG
    overlay = cand_rgb.copy()
    if num_pixels_changed > 0:
        # Subtle red translucent heat tint on exact changed pixels
        heat_alpha = 0.42
        red_col = np.array([255.0, 24.0, 24.0], dtype=np.float64)
        cur_changed = overlay[changed_mask].astype(np.float64)
        overlay[changed_mask] = np.clip(
            np.rint(cur_changed * (1.0 - heat_alpha) + red_col * heat_alpha),
            0.0,
            255.0,
        ).astype(np.uint8)

    box_thickness = 2 if min(ref_w, ref_h) < 900 else 3
    badge_scale = 2 if min(ref_w, ref_h) >= 800 else 1
    red_border = (230, 20, 20)

    for reg in diff_regions:
        x0, y0, x1, y1 = reg["bbox_px"]
        _draw_rect_outline(overlay, x0, y0, x1, y1, red_border, thickness=box_thickness, alpha=1.0)
        badge_y = y0 - (7 * badge_scale + 5) if y0 >= (7 * badge_scale + 6) else y0 + 2
        _draw_text_badge(
            overlay,
            reg["badge"],
            x0,
            badge_y,
            bg_color=(220, 15, 15),
            fg_color=(255, 255, 255),
            border_color=(255, 235, 235),
            scale=badge_scale,
            pad=2,
            alpha=0.96,
        )

    overlay_png = encode_png(overlay, backend=png_backend)
    overlay_b64 = base64.b64encode(overlay_png).decode("ascii")
    saved_path = _maybe_save_output_png(overlay_png, params)

    result: dict[str, Any] = {
        "ok": True,
        "mode": "programmatic_visual_diff",
        "width": ref_w,
        "height": ref_h,
        "candidate_resized": candidate_resized,
        "reference_sha256": ref_meta["sha256"],
        "candidate_sha256": cand_meta["sha256"],
        "decoder_backend": ref_meta["decoder_backend"],
        "exact_match": px_metrics["exact_match"],
        "mse": px_metrics["mse"],
        "rmse": px_metrics["rmse"],
        "mae": px_metrics["mae"],
        "max_abs_diff": px_metrics["max_abs_diff"],
        "psnr_db": px_metrics["psnr_db"],
        "ssim": ssim_metrics["ssim"],
        "ssim_per_channel": ssim_metrics["ssim_per_channel"],
        "ssim_luma": ssim_metrics["ssim_luma"],
        "ssim_window": ssim_window,
        "ssim_win_size": ssim_win_size,
        "diff_threshold": diff_threshold,
        "num_pixels_changed": num_pixels_changed,
        "total_pixels": total_pixels,
        "pct_pixels_changed": pct_pixels_changed,
        "total_diff_regions_detected": total_regions_detected,
        "num_diff_regions": len(diff_regions),
        "diff_regions": diff_regions,
        "diff_overlay_b64": overlay_b64,
        "diff_overlay_sha256": _sha256_bytes(overlay_png),
        "diff_overlay_bytes": len(overlay_png),
    }
    if saved_path is not None:
        result["output_path"] = saved_path

    # 4. Optional stateless VisualPolishGuard step advancement
    if "round_idx" in params or "polish_guard_state" in params:
        guard_state = params.get("polish_guard_state")
        if guard_state is not None:
            guard = VisualPolishGuard.from_state_dict(guard_state)
        else:
            guard = VisualPolishGuard(
                target_ssim=params.get("target_ssim", 0.99),
                min_delta_ssim=params.get("min_delta_ssim", 0.0),
                task_id=str(params.get("task_id", "visual_polish_session")),
            )
        round_idx = _as_strict_int(
            params.get("round_idx", len(guard.rounds)),
            "round_idx",
            min_val=0,
        )
        step = guard.evaluate_diff_result(
            round_idx=round_idx,
            diff_result=result,
            artifact=params.get("candidate_artifact"),
            note=str(params.get("note", "")),
        )
        result["polish_guard_step"] = step
        result["polish_guard_state"] = guard.to_state_dict()
        result["polish_guard_receipt"] = guard.build_receipt()

    return seal_receipt_sha256(result)


# ===========================================================================
# Unified Tool Dispatchers
# ===========================================================================
def tool_vision_active_zoom_and_diff_tool(
    mode: str,
    params: dict[str, Any],
) -> dict[str, Any]:
    """Direct mode/params dispatcher returning guaranteed finite JSON-safe results."""
    try:
        if not isinstance(params, Mapping):
            return {"ok": False, "error": "params must be a dictionary"}
        m = str(mode or "").strip().lower()
        if m == "overlay_grid_and_som":
            return _to_json_safe(overlay_grid_and_som(params))
        if m == "active_crop_zoom":
            return _to_json_safe(active_crop_zoom(params))
        if m == "programmatic_visual_diff":
            return _to_json_safe(programmatic_visual_diff(params))
        return {
            "ok": False,
            "error": (
                f"Unknown vision_active_zoom_and_diff_tool mode '{mode}'; expected one of: "
                "overlay_grid_and_som, active_crop_zoom, programmatic_visual_diff"
            ),
        }
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def run_vision_active_zoom_and_diff_tool(args: dict[str, Any] | str) -> dict[str, Any]:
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

        return tool_vision_active_zoom_and_diff_tool(mode, params)
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


__all__ = [
    "VISION_ACTIVE_ZOOM_TOOL_SCHEMA",
    "VisualPolishGuard",
    "tool_vision_active_zoom_and_diff_tool",
    "run_vision_active_zoom_and_diff_tool",
    "overlay_grid_and_som",
    "active_crop_zoom",
    "programmatic_visual_diff",
    "encode_png_pure",
    "decode_png_pure",
    "encode_png",
    "decode_png",
    "detect_som_regions",
    "parse_grid_ref",
    "resize_nearest_numpy",
    "resize_bilinear_numpy",
    "apply_percentile_autocontrast",
    "apply_clahe_numpy",
    "apply_unsharp_mask_numpy",
    "map_source_to_crop_point",
    "map_crop_to_source_point",
    "compute_mse_psnr",
    "compute_ssim_numpy",
    "compute_receipt_sha256",
    "seal_receipt_sha256",
    "verify_receipt_sha256",
    "verify_receipt_detailed",
]
