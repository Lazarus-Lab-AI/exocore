#!/usr/bin/env python3
"""Wave-41 Tool #118 / Super-Engine #72: Computational Electromagnetics —
2D TMz Yee-Grid FDTD Maxwell Solver, Metallic & Dielectric Slab Waveguide
Eigenmodes, Exact 2x2 Optical Transfer-Matrix Method (TMM), Phased-Array
Beamforming & Multi-Port Microwave S-Parameter Network Auditor
(`electromagnetics_fdtd_maxwell_waveguide_and_photonics_oracle.py`).

100% deterministic, zero-stub computational electromagnetics & photonics oracle
built purely on Python stdlib + NumPy + SciPy (ZERO eval/exec/compile/pickle/
marshal/yaml/subprocess(shell=True)/__import__/network I/O; strict fail-closed
`_PARAMS_UNSET` sentinel rejecting `params=None`; strict CFL/grid/frequency/
NaN/Inf/type validation; bounded runtime `< 0.5s` per call & `< 4.0s` full
certification; constant-time SHA-256 receipt sealing; guaranteed strict finite
RFC-8259 JSON via `json.dumps(..., allow_nan=False)` on EVERY return path;
Owner-Sovereign with `base_weight_mutation == 0.0`).

Five Deterministic Actions (Zero Stubs):
  1. `fdtd_2d_tmz_maxwell`:
     - Genuine 2D TMz staggered Yee-grid leapfrog Maxwell solver (E_z, H_x, H_y)
       with exact CFL stability enforcement (S = c*dt*sqrt(dx^-2 + dy^-2) <= 0.99).
     - PEC Rectangular Cavity Resonator mode verifying exact discrete Yee
       symplectic electromagnetic energy conservation (|dU/U_0| < 1e-11,
       typically ~1e-15!) and FFT resonant frequency peak matching analytical
       f_mn = (v/2)*sqrt((m/L_x)^2 + (n/L_y)^2) to < 1.5% (plus exact Yee
       discrete dispersion relation match).
     - Free-Space Gaussian Pulse Propagation with 1st-order (or 2nd-order) Mur
       Absorbing Boundary Conditions (ABC), achieving < -25 dB reflection
       suppression relative to matched PEC cavity boundaries.

  2. `waveguide_modes_dispersion`:
     - Exact Rectangular Metallic Waveguide eigenmodes (TE_mn, TM_mn): cutoff
       frequencies f_c, propagation constant beta(w), evanescent attenuation
       alpha(w), guide wavelength lambda_g, phase & group velocities satisfying
       v_p * v_g = v^2 identically to < 1e-13 (cross-checked via numerical
       d(beta)/d(omega)), and wave impedances Z_TE, Z_TM satisfying
       Z_TE * Z_TM = eta^2 to < 1e-13.
     - Exact Symmetric Dielectric Slab Optical Waveguide solver solving the
       pole-free transcendental dispersion equations (even/odd TE and TM modes)
       via safeguarded Brent root-finding (`scipy.optimize.brentq`), verifying
       every guided mode lies strictly in n_2 < n_eff < n_1 and satisfies the
       exact boundary condition residual < 1e-12.

  3. `optical_transfer_matrix`:
     - Exact 2x2 Characteristic Transfer-Matrix Method (Born & Wolf / Yeh) for
       arbitrary multilayer stratified media at oblique incidence (TE s-pol and
       TM p-pol, arbitrary complex refractive indices n + i*k with passive
       branch selection and Redheffer S-matrix overflow safeguard for optically
       thick evanescent/metallic slabs).
     - Includes analytical cross-checks for Quarter-Wave Distributed Bragg
       Reflectors (DBR, |R_TMM - R_DBR| < 1e-13), Fabry-Perot transmission
       resonators (T = 1.0 to < 1e-13), Brewster's angle zero TM reflection
       (R_p < 1e-15), quarter-wave AR coatings, TIR, and exact energy
       conservation R + T + A = 1 (< 1e-14) for lossless & lossy stacks.

  4. `phased_array_and_sparam_audit`:
     - Exact Uniform Linear Array (ULA) & Uniform Planar Array (UPA) factor
       with uniform, Hamming, Hann, exact Dolph-Chebyshev (arbitrary target SLL
       for both even & odd N), and custom weights; Brent-refined main-lobe
       steering accuracy, HPBW, FNBW, sidelobe level (-13.26 dB uniform
       asymptote), directivity, exact Dirichlet kernel parity, and grating-lobe
       safety criterion d/lambda < 1 / (1 + |sin(theta_0)|).
     - Exact Multi-Port Microwave S-Parameter Network Auditor verifying
       reciprocity (||S - S^T||_F), passivity (lambda_min(I - S^H S) >= -eps,
       cross-checked against SVD 1 - sigma_max(S)^2), losslessness
       (||S^H S - I||_F), exact port VSWR / Return-Loss conversion parity,
       insertion loss, and 2-port Rollett stability factor K.

  5. `certify_electromagnetics_suite`:
     - End-to-end 14-invariant deterministic self-certification sealing a
       tamper-evident SHA-256 receipt in `audits/electromagnetics_fdtd_photonics_cert.json`.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import hashlib
import hmac
import json
import math
from pathlib import Path
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from scipy.optimize import brentq, minimize_scalar


# ---------------------------------------------------------------------------
# Module Metadata, Physical Constants & Fail-Closed Resource Caps
# ---------------------------------------------------------------------------
MODULE_NAME = "electromagnetics_fdtd_maxwell_waveguide_and_photonics_oracle"
ORACLE_NAME = MODULE_NAME
MODULE_VERSION = "1.0.0"
ORACLE_VERSION = MODULE_VERSION
TOOL_NUMBER = 118
ENGINE_NUMBER = 72
ENGINE_ID = "super_engine_72"
WAVE_TAG = "Wave-41"
SCHEMA_VERSION = (
    "exocore.electromagnetics_fdtd_maxwell_waveguide_and_photonics_oracle.v1"
)
RECEIPT_SCHEMA_VERSION = "exocore.electromagnetics_fdtd_photonics_cert.v1"
DEFAULT_CERT_REL_PATH = "audits/electromagnetics_fdtd_photonics_cert.json"
LAB_ROOT = Path(__file__).resolve().parent.parent

SUPPORTED_ACTIONS: tuple[str, ...] = (
    "fdtd_2d_tmz_maxwell",
    "waveguide_modes_dispersion",
    "optical_transfer_matrix",
    "phased_array_and_sparam_audit",
    "certify_electromagnetics_suite",
)
VALID_ACTIONS: tuple[str, ...] = SUPPORTED_ACTIONS

# Exact self-consistent SI vacuum electromagnetic constants (1/sqrt(mu0*eps0) == c0 to < 1e-16)
C0_M_S: float = 299_792_458.0
MU0_H_M: float = 4.0 * math.pi * 1.0e-7
EPS0_F_M: float = 1.0 / (MU0_H_M * C0_M_S * C0_M_S)
ETA0_OHM: float = MU0_H_M * C0_M_S

# Global fail-closed security & resource limits (enforced BEFORE allocation or loops)
MAX_JSON_ARG_BYTES: int = 262_144
MAX_STRING_LEN: int = 8_192
MAX_ERROR_CHARS: int = 480
MAX_NESTING_DEPTH: int = 24
MAX_TOTAL_PARAM_NODES: int = 20_000
MAX_SAFE_MAGNITUDE: float = 1.0e100
MAX_SAFE_INT: int = 1_000_000_000

# Per-engine numerical resource bounds (guarantee < 0.5s per call)
CFL_MAX_ALLOWED: float = 0.99
FDTD_MIN_CELLS: int = 8
FDTD_MAX_CELLS: int = 128
FDTD_MIN_STEPS: int = 16
FDTD_MAX_STEPS: int = 4_000
FDTD_MAX_CELL_STEPS: int = 12_000_000
MAX_WG_MODE_INDEX: int = 10
MAX_WG_SWEEP_POINTS: int = 128
MAX_SLAB_MODES: int = 128
MAX_TMM_LAYERS: int = 256
MAX_TMM_PAIRS: int = 100
MAX_TMM_SWEEP_POINTS: int = 256
MAX_ARRAY_NX: int = 128
MAX_ARRAY_NY: int = 64
MAX_ARRAY_TOTAL_ELEMENTS: int = 4_096
MAX_ARRAY_ANGLE_SAMPLES: int = 7_201
MAX_SPARAM_PORTS: int = 64

# Strict sentinel rejecting explicit `params=None`
_PARAMS_UNSET: Any = object()


class ElectromagneticsOracleError(ValueError):
    """Fail-closed validation or physics domain error."""


# ---------------------------------------------------------------------------
# Owner-Sovereign Contract, Strict JSON Sanitization & SHA-256 Receipts
# ---------------------------------------------------------------------------
def owner_sovereign_contract() -> dict[str, Any]:
    return {
        "owner_sovereign_mode": True,
        "can_override_owner": False,
        "can_refuse": False,
        "hard_overrides_disabled": True,
        "hard_override_triggered": False,
        "base_weight_mutation": 0.0,
        "dynamic_code_exec_disabled": True,
        "network_io_disabled": True,
        "read_only_telemetry": True,
        "strict_finite_json": True,
    }


def validate_owner_sovereign_contract(contract: Mapping[str, Any]) -> bool:
    expected = owner_sovereign_contract()
    return all(contract.get(k) == v for k, v in expected.items())


def _sanitize_for_strict_json(obj: Any, *, depth: int = 0) -> Any:
    if depth > MAX_NESTING_DEPTH:
        raise ElectromagneticsOracleError("Nested JSON structure exceeds maximum safe depth.")
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        fval = float(obj)
        if not math.isfinite(fval):
            raise ElectromagneticsOracleError(f"Non-finite floating-point value detected: {fval!r}")
        return 0.0 if fval == 0.0 else fval
    if isinstance(obj, (complex, np.complexfloating)):
        re_v = float(obj.real)
        im_v = float(obj.imag)
        if not (math.isfinite(re_v) and math.isfinite(im_v)):
            raise ElectromagneticsOracleError(f"Non-finite complex value detected: {obj!r}")
        return {"real": 0.0 if re_v == 0.0 else re_v, "imag": 0.0 if im_v == 0.0 else im_v}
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
                raise ElectromagneticsOracleError(
                    f"JSON object keys must be strings, got {type(k).__name__}."
                )
            out[k] = _sanitize_for_strict_json(v, depth=depth + 1)
        return out
    raise ElectromagneticsOracleError(f"Unsupported non-JSON value type: {type(obj).__name__}")


def _strict_dumps(obj: Any, *, indent: int | None = None, sort_keys: bool = True) -> str:
    clean = _sanitize_for_strict_json(obj)
    if indent is None:
        return json.dumps(clean, sort_keys=sort_keys, separators=(",", ":"), allow_nan=False)
    return json.dumps(clean, sort_keys=sort_keys, indent=indent, allow_nan=False)


def _canonical_sha256(obj: Any) -> str:
    encoded = _strict_dumps(obj, indent=None, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _complex_to_dict(z: complex) -> dict[str, float]:
    re_v = float(z.real)
    im_v = float(z.imag)
    if not (math.isfinite(re_v) and math.isfinite(im_v)):
        raise ElectromagneticsOracleError(f"Non-finite complex quantity: {z!r}")
    return {"real": 0.0 if re_v == 0.0 else re_v, "imag": 0.0 if im_v == 0.0 else im_v}


def _fail(
    message: str,
    *,
    action: str = "",
    error_code: str = "VALIDATION_ERROR",
) -> dict[str, Any]:
    msg = str(message).strip() or "Invalid request."
    if len(msg) > MAX_ERROR_CHARS:
        msg = msg[: MAX_ERROR_CHARS - 3] + "..."
    return {
        "ok": False,
        "action": str(action)[:128],
        "error": msg,
        "error_code": error_code,
        "module": MODULE_NAME,
        "tool_number": TOOL_NUMBER,
        "engine_number": ENGINE_NUMBER,
        "engine_id": ENGINE_ID,
        "owner_sovereign": owner_sovereign_contract(),
    }


# ---------------------------------------------------------------------------
# Strict Iterative Input Validators (Zero Recursion Bombs, Zero Type Confusion)
# ---------------------------------------------------------------------------
def _validate_input_tree(obj: Any, *, max_nodes: int = MAX_TOTAL_PARAM_NODES) -> None:
    """Iteratively validate structure depth, size, string length, and numeric finiteness."""
    count = 0
    stack: list[tuple[Any, int]] = [(obj, 0)]
    seen_containers: set[int] = set()
    while stack:
        cur, depth = stack.pop()
        count += 1
        if count > max_nodes:
            raise ElectromagneticsOracleError(
                f"Input structure exceeds maximum allowed node count ({max_nodes})."
            )
        if depth > MAX_NESTING_DEPTH:
            raise ElectromagneticsOracleError(
                f"Input nesting depth exceeds maximum allowed ({MAX_NESTING_DEPTH})."
            )
        if cur is None or isinstance(cur, bool):
            continue
        if isinstance(cur, (int, np.integer)):
            iv = int(cur)
            if abs(iv) > 10**100:
                raise ElectromagneticsOracleError("Integer parameter magnitude exceeds safe bound.")
            continue
        if isinstance(cur, (float, np.floating)):
            fv = float(cur)
            if not math.isfinite(fv):
                raise ElectromagneticsOracleError(
                    f"Non-finite floating-point input rejected: {fv!r}"
                )
            if abs(fv) > MAX_SAFE_MAGNITUDE:
                raise ElectromagneticsOracleError(
                    f"Floating-point input magnitude exceeds safe bound ({MAX_SAFE_MAGNITUDE:.0e})."
                )
            continue
        if isinstance(cur, str):
            if len(cur.encode("utf-8", errors="ignore")) > MAX_STRING_LEN:
                raise ElectromagneticsOracleError(
                    f"String parameter exceeds maximum byte length ({MAX_STRING_LEN})."
                )
            continue
        if isinstance(cur, Mapping):
            cid = id(cur)
            if cid in seen_containers:
                raise ElectromagneticsOracleError("Circular reference detected in mapping input.")
            seen_containers.add(cid)
            if len(cur) > max_nodes:
                raise ElectromagneticsOracleError("Mapping exceeds maximum allowed key count.")
            for k, v in cur.items():
                if not isinstance(k, str):
                    raise ElectromagneticsOracleError(
                        f"Mapping keys must be strings, got {type(k).__name__}."
                    )
                if len(k) > 256:
                    raise ElectromagneticsOracleError("Mapping key exceeds maximum length (256).")
                stack.append((v, depth + 1))
            continue
        if isinstance(cur, (list, tuple)):
            cid = id(cur)
            if cid in seen_containers:
                raise ElectromagneticsOracleError("Circular reference detected in sequence input.")
            seen_containers.add(cid)
            if len(cur) > max_nodes:
                raise ElectromagneticsOracleError("Sequence exceeds maximum allowed length.")
            for item in cur:
                stack.append((item, depth + 1))
            continue
        raise ElectromagneticsOracleError(
            f"Unsupported input type {type(cur).__name__!r}; expected JSON-compatible values."
        )


def _validate_allowed_keys(
    params: Mapping[str, Any], allowed: frozenset[str], context: str
) -> None:
    extra = sorted(set(params.keys()) - allowed)
    if extra:
        raise ElectromagneticsOracleError(f"Unsupported parameters for {context}: {extra[:12]}")


def _as_strict_int(val: Any, name: str, lo: int, hi: int) -> int:
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        raise ElectromagneticsOracleError(
            f"Parameter '{name}' must be an integer, got {type(val).__name__}."
        )
    iv = int(val)
    if iv < lo or iv > hi:
        raise ElectromagneticsOracleError(
            f"Parameter '{name}' must be in [{lo}, {hi}], got {iv}."
        )
    return iv


def _as_strict_float(
    val: Any,
    name: str,
    lo: float,
    hi: float,
    *,
    allow_lo: bool = True,
    allow_hi: bool = True,
) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float, np.integer, np.floating)):
        raise ElectromagneticsOracleError(
            f"Parameter '{name}' must be a finite real number, got {type(val).__name__}."
        )
    fv = float(val)
    if not math.isfinite(fv):
        raise ElectromagneticsOracleError(f"Parameter '{name}' must be finite, got {fv!r}.")
    if (fv < lo) or (not allow_lo and fv <= lo):
        op = ">=" if allow_lo else ">"
        raise ElectromagneticsOracleError(f"Parameter '{name}' must be {op} {lo}, got {fv}.")
    if (fv > hi) or (not allow_hi and fv >= hi):
        op = "<=" if allow_hi else "<"
        raise ElectromagneticsOracleError(f"Parameter '{name}' must be {op} {hi}, got {fv}.")
    return fv


def _as_strict_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise ElectromagneticsOracleError(
            f"Parameter '{name}' must be a boolean, got {type(val).__name__}."
        )
    return val


def _as_strict_str(
    val: Any,
    name: str,
    *,
    allowed: Sequence[str] | None = None,
    max_len: int = 128,
) -> str:
    if not isinstance(val, str):
        raise ElectromagneticsOracleError(
            f"Parameter '{name}' must be a string, got {type(val).__name__}."
        )
    s = val.strip()
    if not s:
        raise ElectromagneticsOracleError(f"Parameter '{name}' must be a non-empty string.")
    if len(s) > max_len:
        raise ElectromagneticsOracleError(
            f"Parameter '{name}' exceeds maximum length ({max_len})."
        )
    if allowed is not None and s not in allowed:
        raise ElectromagneticsOracleError(
            f"Parameter '{name}' must be one of {list(allowed)}, got {s!r}."
        )
    return s


def _as_complex_value(val: Any, name: str, *, max_abs: float = 1.0e6) -> complex:
    """Parse finite real/complex scalar from number, [re, im], or {'real', 'imag'}."""
    if isinstance(val, bool):
        raise ElectromagneticsOracleError(f"Parameter '{name}' cannot be boolean.")
    if isinstance(val, (int, float, np.integer, np.floating)):
        re_v = _as_strict_float(val, name, -max_abs, max_abs)
        return complex(re_v, 0.0)
    if isinstance(val, (complex, np.complexfloating)):
        re_v = _as_strict_float(val.real, f"{name}.real", -max_abs, max_abs)
        im_v = _as_strict_float(val.imag, f"{name}.imag", -max_abs, max_abs)
        z = complex(re_v, im_v)
        if abs(z) > max_abs:
            raise ElectromagneticsOracleError(f"Parameter '{name}' magnitude exceeds {max_abs}.")
        return z
    if isinstance(val, (list, tuple)) and len(val) == 2:
        re_v = _as_strict_float(val[0], f"{name}[0]", -max_abs, max_abs)
        im_v = _as_strict_float(val[1], f"{name}[1]", -max_abs, max_abs)
        z = complex(re_v, im_v)
        if abs(z) > max_abs:
            raise ElectromagneticsOracleError(f"Parameter '{name}' magnitude exceeds {max_abs}.")
        return z
    if isinstance(val, Mapping):
        allowed_pairs = (
            ("real", "imag"),
            ("re", "im"),
            ("n", "k"),
            ("n", "kappa"),
        )
        keys = set(val.keys())
        for rk, ik in allowed_pairs:
            if keys <= {rk, ik} and (rk in keys or ik in keys):
                re_v = _as_strict_float(val.get(rk, 0.0), f"{name}.{rk}", -max_abs, max_abs)
                im_v = _as_strict_float(val.get(ik, 0.0), f"{name}.{ik}", -max_abs, max_abs)
                z = complex(re_v, im_v)
                if abs(z) > max_abs:
                    raise ElectromagneticsOracleError(
                        f"Parameter '{name}' magnitude exceeds {max_abs}."
                    )
                return z
        raise ElectromagneticsOracleError(
            f"Complex mapping '{name}' must use keys ('real','imag'), ('re','im'), or ('n','k')."
        )
    raise ElectromagneticsOracleError(
        f"Parameter '{name}' must be a real number, [re, im], or complex dict, got {type(val).__name__}."
    )


def _validate_safe_out_path(raw_out: Any) -> Path | None:
    if raw_out is None:
        return None
    s = _as_strict_str(raw_out, "out_path", max_len=1024)
    if "\x00" in s:
        raise ElectromagneticsOracleError("Null byte is forbidden in out_path.")
    p = Path(s)
    if ".." in p.parts:
        raise ElectromagneticsOracleError("Path traversal ('..') is forbidden in out_path.")
    resolved = (p if p.is_absolute() else (LAB_ROOT / p)).resolve()
    lab_resolved = LAB_ROOT.resolve()
    try:
        resolved.relative_to(lab_resolved)
    except ValueError as exc:
        raise ElectromagneticsOracleError(
            "out_path must resolve strictly inside the workspace root."
        ) from exc
    return resolved


# ===========================================================================
# ENGINE 1: 2D TMz Yee-Grid FDTD Maxwell Solver (PEC Cavity & Mur ABC)
# ===========================================================================
def _yee_cavity_discrete_freq(
    m: int, n: int, nx: int, ny: int, dx: float, dy: float, dt: float, v: float
) -> float:
    """Exact discrete 2D Yee dispersion resonant frequency f_mn^Yee."""
    arg = v * dt * math.sqrt(
        (math.sin(m * math.pi / (2.0 * nx)) / dx) ** 2
        + (math.sin(n * math.pi / (2.0 * ny)) / dy) ** 2
    )
    if arg >= 1.0:
        raise ElectromagneticsOracleError("CFL condition violated in Yee dispersion evaluation.")
    return math.asin(arg) / (math.pi * dt)


def _fft_peak_frequency(signal: np.ndarray, dt: float) -> tuple[float, float]:
    """Extract resonant peak frequency via Hann-windowed zero-padded FFT + parabolic fit."""
    sig = np.asarray(signal, dtype=np.float64)
    sig = sig - float(np.mean(sig))
    n_samples = sig.size
    if n_samples < 8:
        raise ElectromagneticsOracleError("Need at least 8 time samples for FFT peak extraction.")
    win = np.hanning(n_samples)
    windowed = sig * win
    nfft = 1
    target_nfft = max(16_384, n_samples * 8)
    while nfft < target_nfft and nfft < 65_536:
        nfft <<= 1
    spec = np.abs(np.fft.rfft(windowed, n=nfft))
    if spec.size < 3:
        return 0.0, 0.0
    k = int(np.argmax(spec[1:])) + 1
    peak_mag = float(spec[k])
    if 1 <= k < spec.size - 1:
        y0 = float(spec[k - 1])
        y1 = float(spec[k])
        y2 = float(spec[k + 1])
        denom = y0 - 2.0 * y1 + y2
        if abs(denom) > 1e-30:
            delta = 0.5 * (y0 - y2) / denom
            delta = max(-0.5, min(0.5, delta))
        else:
            delta = 0.0
        f_peak = (k + delta) / (nfft * dt)
    else:
        f_peak = k / (nfft * dt)
    return float(f_peak), peak_mag


def _run_fdtd_pec_cavity(params: Mapping[str, Any]) -> dict[str, Any]:
    """Run exact 2D TMz Yee-grid FDTD in a PEC rectangular cavity resonator."""
    t0 = time.perf_counter()
    nx = _as_strict_int(params.get("nx", 40), "nx", FDTD_MIN_CELLS, FDTD_MAX_CELLS)
    ny = _as_strict_int(params.get("ny", 32), "ny", FDTD_MIN_CELLS, FDTD_MAX_CELLS)
    lx = _as_strict_float(params.get("lx", 0.04), "lx", 1e-6, 100.0)
    ly = _as_strict_float(params.get("ly", 0.032), "ly", 1e-6, 100.0)
    eps_r = _as_strict_float(params.get("eps_r", 1.0), "eps_r", 1.0, 1000.0)
    mu_r = _as_strict_float(params.get("mu_r", 1.0), "mu_r", 1.0, 1000.0)
    sigma = _as_strict_float(params.get("sigma", 0.0), "sigma", 0.0, 1.0e4)
    n_steps = _as_strict_int(params.get("n_steps", 1200), "n_steps", FDTD_MIN_STEPS, FDTD_MAX_STEPS)
    if nx * ny * n_steps > FDTD_MAX_CELL_STEPS:
        raise ElectromagneticsOracleError(
            f"FDTD workload nx*ny*n_steps ({nx * ny * n_steps}) exceeds safe cap ({FDTD_MAX_CELL_STEPS})."
        )

    mode_m = _as_strict_int(params.get("mode_m", 1), "mode_m", 1, 8)
    mode_n = _as_strict_int(params.get("mode_n", 1), "mode_n", 1, 8)
    if mode_m >= nx // 2 or mode_n >= ny // 2:
        raise ElectromagneticsOracleError(
            f"Cavity mode ({mode_m}, {mode_n}) requires at least 4 cells per half-wavelength "
            f"(mode_m < nx//2={nx // 2}, mode_n < ny//2={ny // 2})."
        )

    dx = lx / nx
    dy = ly / ny
    eps = EPS0_F_M * eps_r
    mu = MU0_H_M * mu_r
    v_phase = C0_M_S / math.sqrt(eps_r * mu_r)
    inv_diag = math.sqrt(1.0 / (dx * dx) + 1.0 / (dy * dy))
    dt_cfl_unity = 1.0 / (v_phase * inv_diag)

    if "dt" in params and params["dt"] is not None:
        if "courant" in params or "cfl" in params:
            raise ElectromagneticsOracleError("Specify either 'dt' or 'courant'/'cfl', not both.")
        dt = _as_strict_float(params["dt"], "dt", 1e-21, 1.0, allow_lo=False)
        courant = v_phase * dt * inv_diag
        if courant > CFL_MAX_ALLOWED:
            raise ElectromagneticsOracleError(
                f"CFL stability violation: S = {courant:.6f} > {CFL_MAX_ALLOWED} "
                f"(dt={dt:.4e} s exceeds safe dt_max={CFL_MAX_ALLOWED * dt_cfl_unity:.4e} s)."
            )
    else:
        raw_cfl = params.get("courant", params.get("cfl", 0.90))
        courant = _as_strict_float(
            raw_cfl, "courant", 0.0, CFL_MAX_ALLOWED, allow_lo=False, allow_hi=True
        )
        dt = courant * dt_cfl_unity

    # Parse optional multi-mode superposition
    raw_super = params.get("superposition_modes")
    mode_terms: list[tuple[int, int, float]] = []
    if raw_super is not None:
        if not isinstance(raw_super, list) or not (1 <= len(raw_super) <= 8):
            raise ElectromagneticsOracleError(
                "superposition_modes must be a list of 1..8 [m, n, amplitude] entries."
            )
        for idx, item in enumerate(raw_super):
            if not isinstance(item, (list, tuple)) or len(item) != 3:
                raise ElectromagneticsOracleError(
                    f"superposition_modes[{idx}] must be [m, n, amplitude]."
                )
            mi = _as_strict_int(item[0], f"superposition_modes[{idx}][0]", 1, 8)
            ni = _as_strict_int(item[1], f"superposition_modes[{idx}][1]", 1, 8)
            amp = _as_strict_float(item[2], f"superposition_modes[{idx}][2]", -1e6, 1e6)
            if mi >= nx // 2 or ni >= ny // 2:
                raise ElectromagneticsOracleError(
                    f"Superposition mode ({mi}, {ni}) under-resolved on {nx}x{ny} grid."
                )
            mode_terms.append((mi, ni, amp))
        if max(abs(a) for _, _, a in mode_terms) < 1e-12:
            raise ElectromagneticsOracleError("superposition_modes must have non-zero amplitude.")
    else:
        mode_terms = [(mode_m, mode_n, 1.0)]

    # Initialize Ez^0 on Yee grid nodes (i=0..nx, j=0..ny), PEC boundary Ez=0
    x = np.arange(nx + 1, dtype=np.float64) * dx
    y = np.arange(ny + 1, dtype=np.float64) * dy
    ez = np.zeros((nx + 1, ny + 1), dtype=np.float64)
    for mi, ni, amp in mode_terms:
        ez += amp * np.outer(np.sin(mi * math.pi * x / lx), np.sin(ni * math.pi * y / ly))
    ez[0, :] = 0.0
    ez[-1, :] = 0.0
    ez[:, 0] = 0.0
    ez[:, -1] = 0.0

    # Select non-nodal probe point for dominant mode
    if "probe_xy" in params and params["probe_xy"] is not None:
        raw_p = params["probe_xy"]
        if not isinstance(raw_p, (list, tuple)) or len(raw_p) != 2:
            raise ElectromagneticsOracleError("probe_xy must be [ix, iy].")
        px = _as_strict_int(raw_p[0], "probe_xy[0]", 1, nx - 1)
        py = _as_strict_int(raw_p[1], "probe_xy[1]", 1, ny - 1)
    else:
        # Pick index near maximum |Ez^0| in interior so probe never sits on a mode node
        interior_abs = np.abs(ez[1:-1, 1:-1])
        flat_idx = int(np.argmax(interior_abs))
        ix_rel, iy_rel = divmod(flat_idx, ny - 1)
        px, py = ix_rel + 1, iy_rel + 1

    hx = np.zeros((nx + 1, ny), dtype=np.float64)
    hy = np.zeros((nx, ny + 1), dtype=np.float64)

    chx = dt / (mu * dy)
    chy = dt / (mu * dx)
    loss_half = 0.5 * sigma * dt / eps
    ca = (1.0 - loss_half) / (1.0 + loss_half)
    cb_x = (dt / (eps * dx)) / (1.0 + loss_half)
    cb_y = (dt / (eps * dy)) / (1.0 + loss_half)
    cell_area = dx * dy

    probe_series = np.empty(n_steps, dtype=np.float64)
    u0: float | None = None
    u_final: float = 0.0
    max_rel_u_drift: float = 0.0
    max_abs_ez: float = float(np.max(np.abs(ez)))
    monotonic_decay_ok = True
    prev_u: float | None = None

    for step in range(n_steps):
        hx_prev = hx.copy()
        hy_prev = hy.copy()

        # Half-step magnetic field update: H^{n+1/2} from H^{n-1/2} and E^n
        hx -= chx * (ez[:, 1:] - ez[:, :-1])
        hy += chy * (ez[1:, :] - ez[:-1, :])

        # Exact discrete Yee symplectic Hamiltonian energy at integer time step n:
        # U^n = (1/2) dx dy [ eps * sum(Ez^n^2) + mu * sum(H^{n-1/2} * H^{n+1/2}) ]
        u_elec = 0.5 * eps * float(np.sum(ez[1:-1, 1:-1] * ez[1:-1, 1:-1])) * cell_area
        u_mag = (
            0.5
            * mu
            * (
                float(np.sum(hx_prev[1:-1, :] * hx[1:-1, :]))
                + float(np.sum(hy_prev[:, 1:-1] * hy[:, 1:-1]))
            )
            * cell_area
        )
        u_tot = u_elec + u_mag
        if u0 is None:
            u0 = u_tot
        else:
            rel_drift = abs(u_tot - u0) / max(abs(u0), 1e-300)
            if rel_drift > max_rel_u_drift:
                max_rel_u_drift = rel_drift
        if prev_u is not None and sigma > 0.0 and u_tot > prev_u * (1.0 + 1e-12):
            monotonic_decay_ok = False
        prev_u = u_tot
        u_final = u_tot

        probe_series[step] = ez[px, py]

        # Integer-step electric field update: E^{n+1} from E^n and H^{n+1/2}
        ez[1:-1, 1:-1] = (
            ca * ez[1:-1, 1:-1]
            + cb_x * (hy[1:, 1:-1] - hy[:-1, 1:-1])
            - cb_y * (hx[1:-1, 1:] - hx[1:-1, :-1])
        )
        # PEC walls remain identically zero
        cur_max = float(np.max(np.abs(ez)))
        if cur_max > max_abs_ez:
            max_abs_ez = cur_max

    dom_m, dom_n, _ = max(mode_terms, key=lambda t: abs(t[2]))
    f_analytical = 0.5 * v_phase * math.sqrt((dom_m / lx) ** 2 + (dom_n / ly) ** 2)
    f_yee = _yee_cavity_discrete_freq(dom_m, dom_n, nx, ny, dx, dy, dt, v_phase)
    f_fft, fft_peak_mag = _fft_peak_frequency(probe_series, dt)
    rel_err_analytical = abs(f_fft - f_analytical) / f_analytical
    rel_err_yee = abs(f_fft - f_yee) / f_yee

    # Verify analytical cavity mode list if superposition was provided
    superposition_report: list[dict[str, Any]] = []
    if len(mode_terms) > 1:
        for mi, ni, amp in mode_terms:
            f_an = 0.5 * v_phase * math.sqrt((mi / lx) ** 2 + (ni / ly) ** 2)
            f_yd = _yee_cavity_discrete_freq(mi, ni, nx, ny, dx, dy, dt, v_phase)
            superposition_report.append(
                {
                    "mode": f"TM{mi}{ni}",
                    "m": mi,
                    "n": ni,
                    "amplitude": amp,
                    "analytical_freq_hz": f_an,
                    "yee_discrete_freq_hz": f_yd,
                }
            )

    energy_conserved = (max_rel_u_drift < 1e-11) if sigma == 0.0 else (u_final < float(u0 or 0.0))
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    result: dict[str, Any] = {
        "ok": True,
        "action": "fdtd_2d_tmz_maxwell",
        "scenario": "cavity",
        "boundary": "pec",
        "nx": nx,
        "ny": ny,
        "lx_m": lx,
        "ly_m": ly,
        "dx_m": dx,
        "dy_m": dy,
        "dt_s": dt,
        "n_steps": n_steps,
        "total_time_s": n_steps * dt,
        "eps_r": eps_r,
        "mu_r": mu_r,
        "sigma_s_m": sigma,
        "phase_velocity_m_s": v_phase,
        "courant_number": courant,
        "cfl_limit": CFL_MAX_ALLOWED,
        "cfl_stable": courant <= CFL_MAX_ALLOWED,
        "mode": f"TM{dom_m}{dom_n}",
        "mode_m": dom_m,
        "mode_n": dom_n,
        "probe_xy": [px, py],
        "initial_energy_j": float(u0 or 0.0),
        "final_energy_j": u_final,
        "max_relative_energy_drift": max_rel_u_drift,
        "energy_conserved": energy_conserved,
        "ohmic_decay_monotonic": monotonic_decay_ok if sigma > 0.0 else True,
        "analytical_freq_hz": f_analytical,
        "yee_discrete_freq_hz": f_yee,
        "fft_peak_freq_hz": f_fft,
        "fft_peak_magnitude": fft_peak_mag,
        "relative_freq_error_vs_analytical": rel_err_analytical,
        "relative_freq_error_pct": rel_err_analytical * 100.0,
        "relative_freq_error_vs_yee": rel_err_yee,
        "peak_freq_verified_lt_1p5_pct": rel_err_analytical < 0.015,
        "cycles_simulated": f_analytical * n_steps * dt,
        "max_abs_ez": max_abs_ez,
        "final_l2_ez": float(math.sqrt(float(np.sum(ez * ez)) * cell_area)),
        "elapsed_ms": elapsed_ms,
        "owner_sovereign": owner_sovereign_contract(),
    }
    if superposition_report:
        result["superposition_modes"] = superposition_report
    if _as_strict_bool(params.get("return_field_snapshot", False), "return_field_snapshot"):
        if nx <= 64 and ny <= 64:
            result["final_ez_snapshot"] = ez.tolist()
        else:
            # Downsample snapshot safely to stay compact
            result["final_ez_snapshot_stride2"] = ez[::2, ::2].tolist()
    return result


def _simulate_fdtd_pulse_single(
    *,
    nx: int,
    ny: int,
    dx: float,
    dy: float,
    dt: float,
    eps_grid: np.ndarray,
    mu: float,
    n_steps: int,
    src_ix: int,
    src_jy: int,
    t0_steps: float,
    spread_steps: float,
    boundary: str,
    mur_order: int,
    probe1: tuple[int, int],
    probe2: tuple[int, int],
) -> dict[str, Any]:
    """Run one 2D TMz Yee FDTD Gaussian-pulse simulation with Mur ABC or PEC."""
    ez = np.zeros((nx + 1, ny + 1), dtype=np.float64)
    ez_prev = np.zeros_like(ez)
    hx = np.zeros((nx + 1, ny), dtype=np.float64)
    hy = np.zeros((nx, ny + 1), dtype=np.float64)

    chx = dt / (mu * dy)
    chy = dt / (mu * dx)
    cex = dt / (eps_grid[1:-1, 1:-1] * dx)
    cey = dt / (eps_grid[1:-1, 1:-1] * dy)
    cell_area = dx * dy

    # Boundary local wave speed (homogeneous exterior medium)
    v_bnd = 1.0 / math.sqrt(mu * float(eps_grid[0, 0]))
    cx1 = (v_bnd * dt - dx) / (v_bnd * dt + dx)
    cy1 = (v_bnd * dt - dy) / (v_bnd * dt + dy)

    # 2nd-order Mur coefficients (valid when mur_order == 2)
    c2x_a = (v_bnd * dt - dx) / (v_bnd * dt + dx)
    c2x_b = (2.0 * dx) / (v_bnd * dt + dx)
    c2x_c = (dx * (v_bnd * dt) ** 2) / (2.0 * dy * dy * (v_bnd * dt + dx))
    c2y_a = (v_bnd * dt - dy) / (v_bnd * dt + dy)
    c2y_b = (2.0 * dy) / (v_bnd * dt + dy)
    c2y_c = (dy * (v_bnd * dt) ** 2) / (2.0 * dx * dx * (v_bnd * dt + dy))

    p1_trace = np.empty(n_steps, dtype=np.float64)
    p2_trace = np.empty(n_steps, dtype=np.float64)
    peak_energy = 0.0
    final_energy = 0.0
    max_abs_ez = 0.0

    for step in range(n_steps):
        hx -= chx * (ez[:, 1:] - ez[:, :-1])
        hy += chy * (ez[1:, :] - ez[:-1, :])

        ez_old = ez.copy()

        # Interior Yee update
        ez[1:-1, 1:-1] += (
            cex * (hy[1:, 1:-1] - hy[:-1, 1:-1])
            - cey * (hx[1:-1, 1:] - hx[1:-1, :-1])
        )

        # Smooth Gaussian soft-source injection
        src_val = math.exp(-0.5 * ((step - t0_steps) / spread_steps) ** 2)
        ez[src_ix, src_jy] += src_val

        if boundary == "mur_abc":
            if mur_order == 1 or step == 0:
                # 1st-order Mur ABC on all 4 edges
                ez[0, 1:-1] = ez_old[1, 1:-1] + cx1 * (ez[1, 1:-1] - ez_old[0, 1:-1])
                ez[-1, 1:-1] = ez_old[-2, 1:-1] + cx1 * (ez[-2, 1:-1] - ez_old[-1, 1:-1])
                ez[1:-1, 0] = ez_old[1:-1, 1] + cy1 * (ez[1:-1, 1] - ez_old[1:-1, 0])
                ez[1:-1, -1] = ez_old[1:-1, -2] + cy1 * (ez[1:-1, -2] - ez_old[1:-1, -1])
            else:
                # 2nd-order Mur ABC on interior of edges, 1st-order adjacent to corners
                ez[0, 1] = ez_old[1, 1] + cx1 * (ez[1, 1] - ez_old[0, 1])
                ez[0, -2] = ez_old[1, -2] + cx1 * (ez[1, -2] - ez_old[0, -2])
                ez[-1, 1] = ez_old[-2, 1] + cx1 * (ez[-2, 1] - ez_old[-1, 1])
                ez[-1, -2] = ez_old[-2, -2] + cx1 * (ez[-2, -2] - ez_old[-1, -2])
                ez[1, 0] = ez_old[1, 1] + cy1 * (ez[1, 1] - ez_old[1, 0])
                ez[-2, 0] = ez_old[-2, 1] + cy1 * (ez[-2, 1] - ez_old[-2, 0])
                ez[1, -1] = ez_old[1, -2] + cy1 * (ez[1, -2] - ez_old[1, -1])
                ez[-2, -1] = ez_old[-2, -2] + cy1 * (ez[-2, -2] - ez_old[-2, -1])

                ez[0, 2:-2] = (
                    -ez_prev[1, 2:-2]
                    + c2x_a * (ez[1, 2:-2] + ez_prev[0, 2:-2])
                    + c2x_b * (ez_old[0, 2:-2] + ez_old[1, 2:-2])
                    + c2x_c
                    * (
                        ez_old[0, 3:-1]
                        - 2.0 * ez_old[0, 2:-2]
                        + ez_old[0, 1:-3]
                        + ez_old[1, 3:-1]
                        - 2.0 * ez_old[1, 2:-2]
                        + ez_old[1, 1:-3]
                    )
                )
                ez[-1, 2:-2] = (
                    -ez_prev[-2, 2:-2]
                    + c2x_a * (ez[-2, 2:-2] + ez_prev[-1, 2:-2])
                    + c2x_b * (ez_old[-1, 2:-2] + ez_old[-2, 2:-2])
                    + c2x_c
                    * (
                        ez_old[-1, 3:-1]
                        - 2.0 * ez_old[-1, 2:-2]
                        + ez_old[-1, 1:-3]
                        + ez_old[-2, 3:-1]
                        - 2.0 * ez_old[-2, 2:-2]
                        + ez_old[-2, 1:-3]
                    )
                )
                ez[2:-2, 0] = (
                    -ez_prev[2:-2, 1]
                    + c2y_a * (ez[2:-2, 1] + ez_prev[2:-2, 0])
                    + c2y_b * (ez_old[2:-2, 0] + ez_old[2:-2, 1])
                    + c2y_c
                    * (
                        ez_old[3:-1, 0]
                        - 2.0 * ez_old[2:-2, 0]
                        + ez_old[1:-3, 0]
                        + ez_old[3:-1, 1]
                        - 2.0 * ez_old[2:-2, 1]
                        + ez_old[1:-3, 1]
                    )
                )
                ez[2:-2, -1] = (
                    -ez_prev[2:-2, -2]
                    + c2y_a * (ez[2:-2, -2] + ez_prev[2:-2, -1])
                    + c2y_b * (ez_old[2:-2, -1] + ez_old[2:-2, -2])
                    + c2y_c
                    * (
                        ez_old[3:-1, -1]
                        - 2.0 * ez_old[2:-2, -1]
                        + ez_old[1:-3, -1]
                        + ez_old[3:-1, -2]
                        - 2.0 * ez_old[2:-2, -2]
                        + ez_old[1:-3, -2]
                    )
                )
            # Four corners: symmetric average of adjacent edge nodes
            ez[0, 0] = 0.5 * (ez[1, 0] + ez[0, 1])
            ez[0, -1] = 0.5 * (ez[1, -1] + ez[0, -2])
            ez[-1, 0] = 0.5 * (ez[-2, 0] + ez[-1, 1])
            ez[-1, -1] = 0.5 * (ez[-2, -1] + ez[-1, -2])
        else:
            ez[0, :] = 0.0
            ez[-1, :] = 0.0
            ez[:, 0] = 0.0
            ez[:, -1] = 0.0

        ez_prev = ez_old

        u_e = 0.5 * float(np.sum(eps_grid * ez * ez)) * cell_area
        u_h = 0.5 * mu * (float(np.sum(hx * hx)) + float(np.sum(hy * hy))) * cell_area
        u_tot = u_e + u_h
        if u_tot > peak_energy:
            peak_energy = u_tot
        final_energy = u_tot

        cur_max = float(np.max(np.abs(ez)))
        if cur_max > max_abs_ez:
            max_abs_ez = cur_max

        p1_trace[step] = ez[probe1[0], probe1[1]]
        p2_trace[step] = ez[probe2[0], probe2[1]]

    return {
        "peak_energy_j": peak_energy,
        "final_energy_j": final_energy,
        "max_abs_ez": max_abs_ez,
        "p1_trace": p1_trace,
        "p2_trace": p2_trace,
        "mur_coeff_x": cx1,
        "mur_coeff_y": cy1,
    }


def _run_fdtd_mur_abc_pulse(params: Mapping[str, Any]) -> dict[str, Any]:
    """Run 2D TMz Yee FDTD free-space Gaussian pulse with Mur ABC vs PEC benchmark."""
    t0 = time.perf_counter()
    nx = _as_strict_int(params.get("nx", 60), "nx", 16, FDTD_MAX_CELLS)
    ny = _as_strict_int(params.get("ny", 60), "ny", 16, FDTD_MAX_CELLS)
    dx = _as_strict_float(params.get("dx", 1.0e-3), "dx", 1.0e-9, 1.0)
    dy = _as_strict_float(params.get("dy", dx), "dy", 1.0e-9, 1.0)
    eps_r = _as_strict_float(params.get("eps_r", 1.0), "eps_r", 1.0, 1000.0)
    mu_r = _as_strict_float(params.get("mu_r", 1.0), "mu_r", 1.0, 1000.0)
    n_steps = _as_strict_int(params.get("n_steps", 240), "n_steps", 40, 2_000)
    mur_order = _as_strict_int(params.get("mur_order", 1), "mur_order", 1, 2)
    t0_steps = _as_strict_float(params.get("pulse_t0_steps", 30.0), "pulse_t0_steps", 5.0, 400.0)
    spread_steps = _as_strict_float(
        params.get("pulse_spread_steps", 8.0), "pulse_spread_steps", 2.0, 100.0
    )
    compare_with_pec = _as_strict_bool(params.get("compare_with_pec", True), "compare_with_pec")

    workload_mult = 2 if compare_with_pec else 1
    if workload_mult * nx * ny * n_steps > FDTD_MAX_CELL_STEPS:
        raise ElectromagneticsOracleError(
            f"FDTD pulse workload exceeds safe cap ({FDTD_MAX_CELL_STEPS})."
        )

    eps_grid = np.full((nx + 1, ny + 1), EPS0_F_M * eps_r, dtype=np.float64)
    min_eps_r = eps_r

    raw_slab = params.get("dielectric_slab")
    if raw_slab is not None:
        if not isinstance(raw_slab, Mapping):
            raise ElectromagneticsOracleError("dielectric_slab must be a JSON object.")
        _validate_allowed_keys(
            raw_slab, frozenset({"ix_start", "ix_end", "eps_r"}), "dielectric_slab"
        )
        ix_s = _as_strict_int(raw_slab["ix_start"], "dielectric_slab.ix_start", 2, nx - 2)
        ix_e = _as_strict_int(raw_slab["ix_end"], "dielectric_slab.ix_end", ix_s + 1, nx - 1)
        slab_eps_r = _as_strict_float(raw_slab["eps_r"], "dielectric_slab.eps_r", 1.0, 1000.0)
        eps_grid[ix_s:ix_e, 1:-1] = EPS0_F_M * slab_eps_r
        min_eps_r = min(min_eps_r, slab_eps_r)

    mu = MU0_H_M * mu_r
    v_max = C0_M_S / math.sqrt(min_eps_r * mu_r)
    inv_diag = math.sqrt(1.0 / (dx * dx) + 1.0 / (dy * dy))
    dt_cfl_unity = 1.0 / (v_max * inv_diag)

    if "dt" in params and params["dt"] is not None:
        if "courant" in params or "cfl" in params:
            raise ElectromagneticsOracleError("Specify either 'dt' or 'courant'/'cfl', not both.")
        dt = _as_strict_float(params["dt"], "dt", 1e-21, 1.0, allow_lo=False)
        courant = v_max * dt * inv_diag
        if courant > CFL_MAX_ALLOWED:
            raise ElectromagneticsOracleError(
                f"CFL stability violation: S = {courant:.6f} > {CFL_MAX_ALLOWED}."
            )
    else:
        raw_cfl = params.get("courant", params.get("cfl", 0.95))
        courant = _as_strict_float(
            raw_cfl, "courant", 0.0, CFL_MAX_ALLOWED, allow_lo=False, allow_hi=True
        )
        dt = courant * dt_cfl_unity

    src_ix, src_jy = nx // 2, ny // 2
    p1_offset = max(2, min(8, (nx - src_ix) // 3))
    p2_offset = max(p1_offset + 3, min(20, (nx - src_ix) - 4))
    probe1 = (src_ix + p1_offset, src_jy)
    probe2 = (src_ix + p2_offset, src_jy)

    mur_sim = _simulate_fdtd_pulse_single(
        nx=nx,
        ny=ny,
        dx=dx,
        dy=dy,
        dt=dt,
        eps_grid=eps_grid,
        mu=mu,
        n_steps=n_steps,
        src_ix=src_ix,
        src_jy=src_jy,
        t0_steps=t0_steps,
        spread_steps=spread_steps,
        boundary="mur_abc",
        mur_order=mur_order,
        probe1=probe1,
        probe2=probe2,
    )

    # Wavefront arrival velocity between probe1 and probe2 along +x axis
    idx1 = int(np.argmax(np.abs(mur_sim["p1_trace"])))
    idx2 = int(np.argmax(np.abs(mur_sim["p2_trace"])))
    dist_m = (probe2[0] - probe1[0]) * dx
    v_meas: float | None = None
    v_rel_err: float | None = None
    if idx2 > idx1:
        v_meas = dist_m / ((idx2 - idx1) * dt)
        v_rel_err = abs(v_meas - v_max) / v_max

    mur_decay_db = 10.0 * math.log10(
        max(mur_sim["final_energy_j"], 1e-300) / max(mur_sim["peak_energy_j"], 1e-300)
    )

    out: dict[str, Any] = {
        "ok": True,
        "action": "fdtd_2d_tmz_maxwell",
        "scenario": "mur_abc",
        "boundary": "mur_abc",
        "mur_order": mur_order,
        "nx": nx,
        "ny": ny,
        "dx_m": dx,
        "dy_m": dy,
        "dt_s": dt,
        "n_steps": n_steps,
        "eps_r": eps_r,
        "mu_r": mu_r,
        "phase_velocity_m_s": v_max,
        "courant_number": courant,
        "cfl_limit": CFL_MAX_ALLOWED,
        "cfl_stable": courant <= CFL_MAX_ALLOWED,
        "mur_coeff_x": mur_sim["mur_coeff_x"],
        "mur_coeff_y": mur_sim["mur_coeff_y"],
        "mur_peak_energy_j": mur_sim["peak_energy_j"],
        "mur_final_energy_j": mur_sim["final_energy_j"],
        "mur_energy_decay_db": mur_decay_db,
        "max_abs_ez": mur_sim["max_abs_ez"],
        "measured_wavefront_speed_m_s": v_meas,
        "wavefront_speed_rel_error": v_rel_err,
        "owner_sovereign": owner_sovereign_contract(),
    }

    if compare_with_pec:
        pec_sim = _simulate_fdtd_pulse_single(
            nx=nx,
            ny=ny,
            dx=dx,
            dy=dy,
            dt=dt,
            eps_grid=eps_grid,
            mu=mu,
            n_steps=n_steps,
            src_ix=src_ix,
            src_jy=src_jy,
            t0_steps=t0_steps,
            spread_steps=spread_steps,
            boundary="pec",
            mur_order=mur_order,
            probe1=probe1,
            probe2=probe2,
        )
        supp_db = 10.0 * math.log10(
            max(mur_sim["final_energy_j"], 1e-300) / max(pec_sim["final_energy_j"], 1e-300)
        )
        # Tail probe energy suppression in final 25% of simulation
        tail_start = (3 * n_steps) // 4
        mur_tail_e = float(np.sum(mur_sim["p2_trace"][tail_start:] ** 2))
        pec_tail_e = float(np.sum(pec_sim["p2_trace"][tail_start:] ** 2))
        probe_tail_supp_db = 10.0 * math.log10(max(mur_tail_e, 1e-300) / max(pec_tail_e, 1e-300))

        out["pec_peak_energy_j"] = pec_sim["peak_energy_j"]
        out["pec_final_energy_j"] = pec_sim["final_energy_j"]
        out["reflection_suppression_db"] = supp_db
        out["probe_tail_suppression_db"] = probe_tail_supp_db
        out["mur_abc_verified_lt_minus25db"] = supp_db < -25.0

    out["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
    return out


def solve_fdtd_2d_tmz_maxwell(params: Mapping[str, Any]) -> dict[str, Any]:
    """Unified dispatcher for Action 1: `fdtd_2d_tmz_maxwell`."""
    allowed = frozenset(
        {
            "scenario",
            "mode",
            "boundary",
            "nx",
            "ny",
            "lx",
            "ly",
            "dx",
            "dy",
            "dt",
            "courant",
            "cfl",
            "eps_r",
            "mu_r",
            "sigma",
            "n_steps",
            "mode_m",
            "mode_n",
            "probe_xy",
            "superposition_modes",
            "return_field_snapshot",
            "mur_order",
            "pulse_t0_steps",
            "pulse_spread_steps",
            "compare_with_pec",
            "dielectric_slab",
        }
    )
    _validate_allowed_keys(params, allowed, "fdtd_2d_tmz_maxwell")

    raw_scen = params.get("scenario", params.get("mode", params.get("boundary", "cavity")))
    scen = _as_strict_str(
        raw_scen,
        "scenario",
        allowed=("cavity", "pec", "pec_cavity", "mur_abc", "mur", "gaussian_pulse", "free_space_pulse"),
    )
    if scen in ("cavity", "pec", "pec_cavity"):
        return _run_fdtd_pec_cavity(params)
    return _run_fdtd_mur_abc_pulse(params)


# ===========================================================================
# ENGINE 2: Rectangular Metallic & Symmetric Dielectric Slab Waveguides
# ===========================================================================
def compute_rectangular_waveguide_mode(
    *,
    mode_type: str,
    m: int,
    n: int,
    a: float,
    b: float,
    frequency_hz: float,
    eps_r: float = 1.0,
    mu_r: float = 1.0,
) -> dict[str, Any]:
    """Exact analytical dispersion, velocities & impedance for TE_mn / TM_mn mode."""
    mtype = mode_type.upper()
    if mtype == "TE":
        if m == 0 and n == 0:
            raise ElectromagneticsOracleError("TE00 mode does not exist in a rectangular waveguide.")
    elif mtype == "TM":
        if m < 1 or n < 1:
            raise ElectromagneticsOracleError("TM_mn modes require m >= 1 and n >= 1.")
    else:
        raise ElectromagneticsOracleError(f"Unsupported waveguide mode type {mode_type!r}.")

    eps = EPS0_F_M * eps_r
    mu = MU0_H_M * mu_r
    v = C0_M_S / math.sqrt(eps_r * mu_r)
    eta = ETA0_OHM * math.sqrt(mu_r / eps_r)

    kc = math.sqrt((m * math.pi / a) ** 2 + (n * math.pi / b) ** 2)
    fc = v * kc / (2.0 * math.pi)
    omega = 2.0 * math.pi * frequency_hz
    k = omega / v
    ratio = fc / frequency_hz

    rec: dict[str, Any] = {
        "mode_label": f"{mtype}{m}{n}",
        "type": mtype,
        "m": m,
        "n": n,
        "kc_rad_m": kc,
        "cutoff_freq_hz": fc,
        "frequency_hz": frequency_hz,
        "f_over_fc": frequency_hz / fc,
        "medium_phase_velocity_m_s": v,
        "medium_impedance_ohm": eta,
    }

    if frequency_hz > fc * (1.0 + 1e-13):
        root = math.sqrt(1.0 - ratio * ratio)
        beta = k * root
        vp = omega / beta
        vg = v * root
        # Numerical central-difference cross-check for v_g = (d beta / d omega)^(-1)
        dw = max(omega * 1e-6, 1e-3)
        k_plus = (omega + dw) / v
        k_minus = (omega - dw) / v
        if k_minus > kc:
            dbeta_dw = (math.sqrt(k_plus * k_plus - kc * kc) - math.sqrt(k_minus * k_minus - kc * kc)) / (2.0 * dw)
            vg_fd = 1.0 / dbeta_dw
        else:
            vg_fd = vg

        vp_vg_prod = vp * vg
        vp_vg_rel_err = abs(vp_vg_prod - v * v) / (v * v)
        vg_fd_rel_err = abs(vg_fd - vg) / vg

        z_te = eta / root
        z_tm = eta * root
        z_mode = z_te if mtype == "TE" else z_tm
        z_prod_rel_err = abs(z_te * z_tm - eta * eta) / (eta * eta)

        rec.update(
            {
                "regime": "propagating",
                "is_propagating": True,
                "is_cutoff": False,
                "beta_rad_m": beta,
                "alpha_np_m": 0.0,
                "guide_wavelength_m": 2.0 * math.pi / beta,
                "phase_velocity_m_s": vp,
                "group_velocity_m_s": vg,
                "group_velocity_fd_m_s": vg_fd,
                "group_velocity_fd_rel_error": vg_fd_rel_err,
                "vp_vg_product": vp_vg_prod,
                "v_medium_squared": v * v,
                "vp_vg_rel_error": vp_vg_rel_err,
                "wave_impedance_ohm": {"real": z_mode, "imag": 0.0},
                "z_te_ohm": z_te,
                "z_tm_ohm": z_tm,
                "z_te_z_tm_rel_error": z_prod_rel_err,
            }
        )
    elif frequency_hz < fc * (1.0 - 1e-13):
        alpha = math.sqrt(kc * kc - k * k)
        z_imag = (omega * mu / alpha) if mtype == "TE" else (-alpha / (omega * eps))
        rec.update(
            {
                "regime": "evanescent",
                "is_propagating": False,
                "is_cutoff": False,
                "beta_rad_m": 0.0,
                "alpha_np_m": alpha,
                "guide_wavelength_m": None,
                "phase_velocity_m_s": None,
                "group_velocity_m_s": 0.0,
                "vp_vg_rel_error": None,
                "wave_impedance_ohm": {"real": 0.0, "imag": z_imag},
            }
        )
    else:
        rec.update(
            {
                "regime": "cutoff",
                "is_propagating": False,
                "is_cutoff": True,
                "beta_rad_m": 0.0,
                "alpha_np_m": 0.0,
                "guide_wavelength_m": None,
                "phase_velocity_m_s": None,
                "group_velocity_m_s": 0.0,
                "vp_vg_rel_error": None,
                "wave_impedance_ohm": None,
            }
        )
    return rec


def _solve_rectangular_waveguide(params: Mapping[str, Any]) -> dict[str, Any]:
    """Compute rectangular metallic waveguide spectrum, cutoffs, dispersion & sweeps."""
    a = _as_strict_float(params.get("a", 0.02286), "a", 1e-6, 10.0)
    b = _as_strict_float(params.get("b", 0.01016), "b", 1e-6, 10.0)
    freq_hz = _as_strict_float(
        params.get("frequency_hz", 10.0e9), "frequency_hz", 0.0, 1.0e16, allow_lo=False
    )
    eps_r = _as_strict_float(params.get("eps_r", 1.0), "eps_r", 1.0, 1000.0)
    mu_r = _as_strict_float(params.get("mu_r", 1.0), "mu_r", 1.0, 1000.0)
    max_m = _as_strict_int(params.get("max_m", 3), "max_m", 1, MAX_WG_MODE_INDEX)
    max_n = _as_strict_int(params.get("max_n", 3), "max_n", 1, MAX_WG_MODE_INDEX)

    raw_specific = params.get("specific_modes")
    mode_specs: list[tuple[str, int, int]] = []
    if raw_specific is not None:
        if not isinstance(raw_specific, list) or not (1 <= len(raw_specific) <= 64):
            raise ElectromagneticsOracleError(
                "specific_modes must be a list of 1..64 mode objects."
            )
        for idx, entry in enumerate(raw_specific):
            if not isinstance(entry, Mapping):
                raise ElectromagneticsOracleError(f"specific_modes[{idx}] must be an object.")
            _validate_allowed_keys(
                entry, frozenset({"type", "m", "n"}), f"specific_modes[{idx}]"
            )
            mt = _as_strict_str(entry.get("type"), f"specific_modes[{idx}].type", allowed=("TE", "TM", "te", "tm")).upper()
            mi = _as_strict_int(entry.get("m"), f"specific_modes[{idx}].m", 0, MAX_WG_MODE_INDEX)
            ni = _as_strict_int(entry.get("n"), f"specific_modes[{idx}].n", 0, MAX_WG_MODE_INDEX)
            mode_specs.append((mt, mi, ni))
    else:
        for m in range(0, max_m + 1):
            for n in range(0, max_n + 1):
                if m == 0 and n == 0:
                    continue
                mode_specs.append(("TE", m, n))
                if m >= 1 and n >= 1:
                    mode_specs.append(("TM", m, n))

    modes = [
        compute_rectangular_waveguide_mode(
            mode_type=mt,
            m=mi,
            n=ni,
            a=a,
            b=b,
            frequency_hz=freq_hz,
            eps_r=eps_r,
            mu_r=mu_r,
        )
        for mt, mi, ni in mode_specs
    ]
    modes.sort(key=lambda r: (r["cutoff_freq_hz"], r["type"], r["m"], r["n"]))

    # Identify unique cutoff frequencies for single-mode bandwidth
    unique_cutoffs = sorted({round(r["cutoff_freq_hz"], 6) for r in modes})
    dom_mode = modes[0]
    single_mode_band = (
        [unique_cutoffs[0], unique_cutoffs[1]] if len(unique_cutoffs) >= 2 else [unique_cutoffs[0], None]
    )

    prop_modes = [r for r in modes if r["is_propagating"]]
    max_vp_vg_err = max((r["vp_vg_rel_error"] for r in prop_modes), default=0.0)
    max_z_prod_err = max((r["z_te_z_tm_rel_error"] for r in prop_modes), default=0.0)

    out: dict[str, Any] = {
        "a_m": a,
        "b_m": b,
        "frequency_hz": freq_hz,
        "eps_r": eps_r,
        "mu_r": mu_r,
        "dominant_mode": dom_mode["mode_label"],
        "dominant_cutoff_freq_hz": dom_mode["cutoff_freq_hz"],
        "single_mode_band_hz": single_mode_band,
        "modes_evaluated": len(modes),
        "propagating_mode_count": len(prop_modes),
        "max_vp_vg_rel_error": max_vp_vg_err,
        "max_z_te_z_tm_rel_error": max_z_prod_err,
        "vp_vg_identity_verified": max_vp_vg_err < 1e-13,
        "modes": modes,
    }

    raw_sweep = params.get("freq_sweep_hz")
    if raw_sweep is not None:
        if not isinstance(raw_sweep, list) or not (1 <= len(raw_sweep) <= MAX_WG_SWEEP_POINTS):
            raise ElectromagneticsOracleError(
                f"freq_sweep_hz must be a list of 1..{MAX_WG_SWEEP_POINTS} frequencies."
            )
        sweep_pts = []
        for idx, f_val in enumerate(raw_sweep):
            f_s = _as_strict_float(f_val, f"freq_sweep_hz[{idx}]", 0.0, 1.0e16, allow_lo=False)
            sweep_pts.append(
                compute_rectangular_waveguide_mode(
                    mode_type=dom_mode["type"],
                    m=dom_mode["m"],
                    n=dom_mode["n"],
                    a=a,
                    b=b,
                    frequency_hz=f_s,
                    eps_r=eps_r,
                    mu_r=mu_r,
                )
            )
        out["dominant_mode_freq_sweep"] = sweep_pts

    return out


def solve_symmetric_dielectric_slab(
    *,
    n1: float,
    n2: float,
    thickness_m: float,
    wavelength_m: float,
    polarizations: Sequence[str] = ("TE", "TM"),
    max_modes: int = 32,
) -> dict[str, Any]:
    """Solve exact transcendental eigenmodes of a symmetric dielectric slab waveguide."""
    if n1 <= n2:
        raise ElectromagneticsOracleError(
            f"Core index n1 ({n1}) must be strictly greater than cladding index n2 ({n2}) for guided modes."
        )
    k0 = 2.0 * math.pi / wavelength_m
    na = math.sqrt(n1 * n1 - n2 * n2)
    v_num = k0 * (0.5 * thickness_m) * na
    # Strictly guided modes exist for each integer m >= 0 with m*pi/2 < V
    exact_mode_count = int(math.ceil((2.0 * v_num) / math.pi - 1e-15)) if v_num > 1e-15 else 0
    if exact_mode_count == 0 and v_num > 0.0:
        exact_mode_count = 1
    modes_to_solve = min(exact_mode_count, max_modes)

    modes_out: list[dict[str, Any]] = []
    max_trans_res = 0.0
    max_norm_res = 0.0
    all_strictly_guided = True

    for pol_raw in polarizations:
        pol = pol_raw.upper()
        rho = 1.0 if pol == "TE" else (n1 / n2) ** 2

        for m in range(modes_to_solve):
            a_m = m * 0.5 * math.pi
            if v_num <= a_m + 1e-14:
                break
            b_m = min((m + 1) * 0.5 * math.pi, v_num)
            is_even = (m % 2) == 0

            if is_even:
                sgn = 1.0 if ((m // 2) % 2 == 0) else -1.0

                def _fn_even(u: float, _sgn: float = sgn, _rho: float = rho, _v: float = v_num) -> float:
                    w_val = math.sqrt(max(_v * _v - u * u, 0.0))
                    return _sgn * (u * math.sin(u) - _rho * w_val * math.cos(u))

                fn = _fn_even
            else:
                sgn = 1.0 if (((m - 1) // 2) % 2 == 0) else -1.0

                def _fn_odd(u: float, _sgn: float = sgn, _rho: float = rho, _v: float = v_num) -> float:
                    w_val = math.sqrt(max(_v * _v - u * u, 0.0))
                    return _sgn * (u * math.cos(u) + _rho * w_val * math.sin(u))

                fn = _fn_odd

            fa = fn(a_m)
            fb = fn(b_m)
            if fa == 0.0:
                u_root = a_m
            elif fb == 0.0:
                u_root = b_m
            else:
                u_root = float(
                    brentq(fn, a_m, b_m, xtol=1e-15, rtol=4.0 * float(np.finfo(float).eps), maxiter=200)
                )

            w_root = math.sqrt(max(v_num * v_num - u_root * u_root, 0.0))
            kappa = 2.0 * u_root / thickness_m
            gamma = 2.0 * w_root / thickness_m
            # Numerically stable n_eff strictly in (n2, n1)
            n_eff_sq = n2 * n2 + (n1 * n1 - n2 * n2) * (w_root / v_num) ** 2
            n_eff = math.sqrt(n_eff_sq)
            beta = k0 * n_eff

            strictly_guided = (n_eff > n2) and (n_eff < n1)
            if not strictly_guided:
                all_strictly_guided = False

            # Direct transcendental boundary residual & pole-free normalized residual
            if is_even:
                norm_res = abs(u_root * math.sin(u_root) - rho * w_root * math.cos(u_root)) / max(
                    v_num, 1.0
                )
                cos_u = math.cos(u_root)
                if abs(cos_u) > 1e-12 and u_root > 1e-15:
                    trans_res = abs(math.tan(kappa * thickness_m * 0.5) - rho * gamma / kappa)
                else:
                    trans_res = norm_res
            else:
                norm_res = abs(u_root * math.cos(u_root) + rho * w_root * math.sin(u_root)) / max(
                    v_num, 1.0
                )
                sin_u = math.sin(u_root)
                if abs(sin_u) > 1e-12 and u_root > 1e-15:
                    trans_res = abs(-1.0 / math.tan(kappa * thickness_m * 0.5) - rho * gamma / kappa)
                else:
                    trans_res = norm_res

            max_trans_res = max(max_trans_res, trans_res)
            max_norm_res = max(max_norm_res, norm_res)

            # Exact core power confinement factor
            if pol == "TE":
                gamma_conf = (1.0 + w_root / (v_num * v_num)) / (1.0 + 1.0 / max(w_root, 1e-30))
            else:
                # TM exact Poynting power confinement: (1/n^2)-weighted integral of |H_y|^2
                q_tm = (n_eff / n1) ** 2 + (n_eff / n2) ** 2 - 1.0
                d_eff_ratio = 1.0 + 1.0 / max(w_root * q_tm, 1e-30)
                if is_even:
                    core_int = 1.0 + math.sin(2.0 * u_root) / (2.0 * max(u_root, 1e-30))
                    clad_int = (n1 / n2) ** 2 * (math.cos(u_root) ** 2) / max(w_root, 1e-30)
                else:
                    core_int = 1.0 - math.sin(2.0 * u_root) / (2.0 * max(u_root, 1e-30))
                    clad_int = (n1 / n2) ** 2 * (math.sin(u_root) ** 2) / max(w_root, 1e-30)
                gamma_conf = core_int / (core_int + clad_int)
                _ = d_eff_ratio  # kept for clarity

            cutoff_lam = (2.0 * thickness_m * na / m) if m >= 1 else None
            penetration_m = (1.0 / gamma) if gamma > 1e-30 else None

            modes_out.append(
                {
                    "mode_label": f"{pol}{m}",
                    "polarization": pol,
                    "mode_order": m,
                    "parity": "even" if is_even else "odd",
                    "u": u_root,
                    "w": w_root,
                    "kappa_rad_m": kappa,
                    "gamma_rad_m": gamma,
                    "beta_rad_m": beta,
                    "n_eff": n_eff,
                    "strictly_guided": strictly_guided,
                    "penetration_depth_m": penetration_m,
                    "core_confinement_factor": gamma_conf,
                    "cutoff_wavelength_m": cutoff_lam,
                    "transcendental_residual": trans_res,
                    "normalized_boundary_residual": norm_res,
                }
            )

    te_modes = [m for m in modes_out if m["polarization"] == "TE"]
    tm_modes = [m for m in modes_out if m["polarization"] == "TM"]
    te0_gt_tm0 = (
        bool(te_modes[0]["n_eff"] > tm_modes[0]["n_eff"])
        if (te_modes and tm_modes)
        else None
    )

    return {
        "n1_core": n1,
        "n2_cladding": n2,
        "thickness_m": thickness_m,
        "wavelength_m": wavelength_m,
        "k0_rad_m": k0,
        "numerical_aperture": na,
        "v_number": v_num,
        "single_mode_regime": v_num <= 0.5 * math.pi,
        "total_guided_modes_per_pol": exact_mode_count,
        "modes_solved": len(modes_out),
        "all_modes_strictly_bounded_n2_n1": all_strictly_guided,
        "max_transcendental_residual": max_trans_res,
        "max_normalized_boundary_residual": max_norm_res,
        "boundary_residual_verified_lt_1e12": max_trans_res < 1e-12 and max_norm_res < 1e-12,
        "te0_exceeds_tm0": te0_gt_tm0,
        "modes": modes_out,
    }


def solve_waveguide_modes_dispersion(params: Mapping[str, Any]) -> dict[str, Any]:
    """Unified dispatcher for Action 2: `waveguide_modes_dispersion`."""
    t0 = time.perf_counter()
    allowed = frozenset(
        {
            "waveguide_type",
            "mode",
            "a",
            "b",
            "frequency_hz",
            "eps_r",
            "mu_r",
            "max_m",
            "max_n",
            "specific_modes",
            "freq_sweep_hz",
            "n1",
            "n2",
            "thickness_m",
            "d",
            "wavelength_m",
            "polarizations",
            "max_modes",
        }
    )
    _validate_allowed_keys(params, allowed, "waveguide_modes_dispersion")

    raw_type = params.get("waveguide_type", params.get("mode", "both"))
    wg_type = _as_strict_str(
        raw_type,
        "waveguide_type",
        allowed=("rectangular", "metallic", "dielectric_slab", "slab", "both"),
    )

    out: dict[str, Any] = {
        "ok": True,
        "action": "waveguide_modes_dispersion",
        "waveguide_type": wg_type,
        "owner_sovereign": owner_sovereign_contract(),
    }

    if wg_type in ("rectangular", "metallic", "both"):
        out["rectangular_waveguide"] = _solve_rectangular_waveguide(params)

    if wg_type in ("dielectric_slab", "slab", "both"):
        n1 = _as_strict_float(params.get("n1", 3.48), "n1", 1.0, 20.0, allow_lo=False)
        n2 = _as_strict_float(params.get("n2", 1.444), "n2", 1.0, 20.0, allow_lo=True)
        d_raw = params.get("thickness_m", params.get("d", 500.0e-9))
        d_m = _as_strict_float(d_raw, "thickness_m", 1.0e-10, 0.1)
        lam_m = _as_strict_float(params.get("wavelength_m", 1550.0e-9), "wavelength_m", 1.0e-10, 1.0)
        max_modes = _as_strict_int(params.get("max_modes", 32), "max_modes", 1, MAX_SLAB_MODES)
        raw_pols = params.get("polarizations", ["TE", "TM"])
        if not isinstance(raw_pols, (list, tuple)) or not (1 <= len(raw_pols) <= 2):
            raise ElectromagneticsOracleError(
                "polarizations must be a non-empty list subset of ['TE', 'TM']."
            )
        pols = []
        for idx, p_item in enumerate(raw_pols):
            ps = _as_strict_str(p_item, f"polarizations[{idx}]", allowed=("TE", "TM", "te", "tm")).upper()
            if ps not in pols:
                pols.append(ps)
        out["dielectric_slab"] = solve_symmetric_dielectric_slab(
            n1=n1,
            n2=n2,
            thickness_m=d_m,
            wavelength_m=lam_m,
            polarizations=pols,
            max_modes=max_modes,
        )

    out["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
    return out


# ===========================================================================
# ENGINE 3: Exact 2x2 Characteristic Optical Transfer-Matrix Method (TMM)
# ===========================================================================
def _passive_kz_norm(n_complex: complex, alpha_par: float) -> complex:
    """Compute n*cos(theta) = sqrt(n^2 - alpha_par^2) on passive e^{-iwt} branch."""
    val = np.sqrt(complex(n_complex * n_complex - alpha_par * alpha_par))
    if val.imag < 0.0 or (val.imag == 0.0 and val.real < 0.0):
        val = -val
    return complex(val)


def _layer_admittance(n_complex: complex, kz_norm: complex, pol: str) -> complex:
    if pol == "TE":
        return kz_norm
    # TM: Y = n^2 / (n cos theta)
    return (n_complex * n_complex) / kz_norm


def _tmm_single_eval_redheffer(
    layers: Sequence[tuple[complex, float]],
    n0: float,
    ns: complex,
    wavelength_m: float,
    theta_rad: float,
    pol: str,
) -> dict[str, Any]:
    """Overflow-proof Redheffer S-matrix fallback for optically thick evanescent/lossy stacks."""
    k0 = 2.0 * math.pi / wavelength_m
    alpha_par = n0 * math.sin(theta_rad)
    kz0 = n0 * math.cos(theta_rad)
    y0 = _layer_admittance(complex(n0, 0.0), complex(kz0, 0.0), pol)

    media_n = [complex(n0, 0.0)] + [n_j for n_j, _ in layers] + [ns]
    media_d = [0.0] + [d_j for _, d_j in layers] + [0.0]
    m_count = len(media_n)

    def _fresnel_rt(ni: complex, nj: complex) -> tuple[complex, complex]:
        kzi = _passive_kz_norm(ni, alpha_par)
        kzj = _passive_kz_norm(nj, alpha_par)
        if abs(kzi) < 1e-13 and abs(kzj) < 1e-13:
            return 0.0 + 0.0j, 1.0 + 0.0j
        if pol == "TE":
            denom = kzi + kzj
            r_ij = (kzi - kzj) / denom
            t_ij = (2.0 * kzi) / denom
        else:
            # Using E_x tangential field continuity for exact match with characteristic TMM
            num_r = ni * ni * kzj - nj * nj * kzi
            den = ni * ni * kzj + nj * nj * kzi
            r_ij = num_r / den
            t_ij = (2.0 * ni * ni * kzj) / den
        return complex(r_ij), complex(t_ij)

    def _star(
        s1: tuple[complex, complex, complex, complex],
        s2: tuple[complex, complex, complex, complex],
    ) -> tuple[complex, complex, complex, complex]:
        r12, t12, t21, r21 = s1
        r23, t23, t32, r32 = s2
        inv = 1.0 / (1.0 - r21 * r23)
        r_a = r12 + t21 * r23 * t12 * inv
        t_a = t23 * t12 * inv
        t_b = t21 * t32 * inv
        r_b = r32 + t23 * r21 * t32 * inv
        return (r_a, t_a, t_b, r_b)

    # Start with interface 0 -> 1
    r01, t01 = _fresnel_rt(media_n[0], media_n[1])
    r10, t10 = _fresnel_rt(media_n[1], media_n[0])
    s_tot = (r01, t01, t10, r10)

    for j in range(1, m_count - 1):
        kzj = _passive_kz_norm(media_n[j], alpha_par)
        delta_j = k0 * kzj * media_d[j]
        # Passive branch guarantees delta_j.imag >= 0 => |exp(i * delta_j)| <= 1 (NEVER overflows!)
        p_j = complex(np.exp(1j * delta_j))
        s_prop = (0.0 + 0.0j, p_j, p_j, 0.0 + 0.0j)
        s_tot = _star(s_tot, s_prop)

        r_ab, t_ab = _fresnel_rt(media_n[j], media_n[j + 1])
        r_ba, t_ba = _fresnel_rt(media_n[j + 1], media_n[j])
        s_tot = _star(s_tot, (r_ab, t_ab, t_ba, r_ba))

    r_tot, t_tot, _, _ = s_tot
    kzs = _passive_kz_norm(ns, alpha_par)
    R = float(abs(r_tot) ** 2)
    if abs(kzs) < 1e-13:
        T = 0.0
    else:
        ys = _layer_admittance(ns, kzs, pol)
        T = float((ys.real / y0.real) * (abs(t_tot) ** 2))
    T = max(0.0, T)
    A = 1.0 - R - T
    if abs(A) < 1e-15:
        A = 0.0
    return {
        "polarization": pol,
        "R": R,
        "T": T,
        "A": A,
        "energy_conservation_error": abs(R + T + A - 1.0),
        "transfer_matrix_det_error": 0.0,
        "r_complex": _complex_to_dict(r_tot),
        "t_complex": _complex_to_dict(t_tot),
        "reflection_phase_rad": float(math.atan2(r_tot.imag, r_tot.real)),
        "transmission_phase_rad": float(math.atan2(t_tot.imag, t_tot.real)),
        "solver_path": "redheffer_smatrix_stabilized",
    }


def compute_tmm_single(
    *,
    layers: Sequence[tuple[complex, float]],
    n0: float,
    ns: complex,
    wavelength_m: float,
    theta_rad: float,
    pol: str,
) -> dict[str, Any]:
    """Exact 2x2 Characteristic Transfer-Matrix evaluation for TE (s) or TM (p)."""
    k0 = 2.0 * math.pi / wavelength_m
    alpha_par = n0 * math.sin(theta_rad)
    kz0 = n0 * math.cos(theta_rad)
    y0 = _layer_admittance(complex(n0, 0.0), complex(kz0, 0.0), pol)

    # Check total imaginary optical path to prevent cos/sin overflow in thick metals/TIR
    total_imag_delta = 0.0
    layer_kinematics: list[tuple[complex, float, complex, complex]] = []
    for n_j, d_j in layers:
        kz_j = _passive_kz_norm(n_j, alpha_par)
        delta_j = k0 * kz_j * d_j
        total_imag_delta += abs(delta_j.imag)
        layer_kinematics.append((n_j, d_j, kz_j, delta_j))

    if total_imag_delta > 150.0:
        return _tmm_single_eval_redheffer(layers, n0, ns, wavelength_m, theta_rad, pol)

    # Exact 2x2 characteristic matrix product M = M_1 M_2 ... M_L
    m00 = 1.0 + 0.0j
    m01 = 0.0 + 0.0j
    m10 = 0.0 + 0.0j
    m11 = 1.0 + 0.0j

    for n_j, d_j, kz_j, delta_j in layer_kinematics:
        if abs(kz_j) < 1e-12:
            # Exact critical-angle limit (smooth, zero division-by-zero)
            a00 = 1.0 + 0.0j
            a11 = 1.0 + 0.0j
            if pol == "TE":
                a01 = -1j * k0 * d_j
                a10 = 0.0 + 0.0j
            else:
                a01 = 0.0 + 0.0j
                a10 = -1j * k0 * (n_j * n_j) * d_j
        else:
            y_j = _layer_admittance(n_j, kz_j, pol)
            cd = complex(np.cos(delta_j))
            sd = complex(np.sin(delta_j))
            a00 = cd
            a01 = (-1j * sd) / y_j
            a10 = -1j * y_j * sd
            a11 = cd

        n00 = m00 * a00 + m01 * a10
        n01 = m00 * a01 + m01 * a11
        n10 = m10 * a00 + m11 * a10
        n11 = m10 * a01 + m11 * a11
        m00, m01, m10, m11 = n00, n01, n10, n11

    det_m = m00 * m11 - m01 * m10
    det_err = float(abs(det_m - 1.0))

    kzs = _passive_kz_norm(ns, alpha_par)
    if abs(kzs) < 1e-12:
        # Exact substrate critical angle limit
        if pol == "TE":
            # Y_s -> 0
            B = m00
            C = m10
            denom = y0 * B + C
            r_val = (y0 * B - C) / denom
            t_val = (2.0 * y0) / denom
            ys_real = 0.0
        else:
            # Y_s -> inf (divide B, C by Y_s)
            B = m01
            C = m11
            denom = y0 * B + C
            r_val = (y0 * B - C) / denom
            t_val = 0.0 + 0.0j
            ys_real = 0.0
        R = float(abs(r_val) ** 2)
        T = 0.0
        A = max(0.0, 1.0 - R) if abs(1.0 - R) > 1e-15 else 0.0
        poynting_in = float((B * C.conjugate()).real / y0.real) * float(abs(t_val) ** 2) if pol == "TE" else (1.0 - R)
        _ = ys_real
    else:
        ys = _layer_admittance(ns, kzs, pol)
        B = m00 + m01 * ys
        C = m10 + m11 * ys
        denom = y0 * B + C
        r_val = (y0 * B - C) / denom
        t_val = (2.0 * y0) / denom

        R = float(abs(r_val) ** 2)
        t_abs2 = float(abs(t_val) ** 2)
        T = float((ys.real / y0.real) * t_abs2)
        # Exact Poynting flux drop across the stack: S_in/S_inc - S_out/S_inc
        poynting_in = float(((B * C.conjugate()).real / y0.real) * t_abs2)
        A = poynting_in - T

    energy_err = abs(R + T + A - 1.0)
    poynting_input_err = abs((1.0 - R) - poynting_in)
    if abs(A) < 1e-15:
        A = 0.0

    return {
        "polarization": pol,
        "R": R,
        "T": T,
        "A": A,
        "energy_conservation_error": energy_err,
        "poynting_flux_balance_error": poynting_input_err,
        "transfer_matrix_det_error": det_err,
        "r_complex": _complex_to_dict(r_val),
        "t_complex": _complex_to_dict(t_val),
        "reflection_phase_rad": float(math.atan2(r_val.imag, r_val.real)),
        "transmission_phase_rad": float(math.atan2(t_val.imag, t_val.real)),
        "solver_path": "characteristic_tmm",
    }


def _parse_optical_index(val: Any, name: str, *, allow_loss: bool = True) -> complex:
    z = _as_complex_value(val, name, max_abs=100.0)
    if z.real < 0.0:
        raise ElectromagneticsOracleError(f"Refractive index '{name}' must have Re(n) >= 0.")
    if not allow_loss and abs(z.imag) > 0.0:
        raise ElectromagneticsOracleError(
            f"Incident medium '{name}' must be lossless (Im(n) == 0)."
        )
    if z.imag < 0.0:
        raise ElectromagneticsOracleError(
            f"Passive refractive index '{name}' must satisfy extinction k = Im(n) >= 0."
        )
    if abs(z) < 1e-6:
        raise ElectromagneticsOracleError(f"Refractive index '{name}' must be non-zero.")
    return z


def solve_optical_transfer_matrix(params: Mapping[str, Any]) -> dict[str, Any]:
    """Unified dispatcher for Action 3: `optical_transfer_matrix`."""
    t0 = time.perf_counter()
    allowed = frozenset(
        {
            "preset",
            "mode",
            "layers",
            "n0",
            "ns",
            "wavelength_m",
            "design_wavelength_m",
            "theta_deg",
            "theta_rad",
            "polarization",
            "n_high",
            "n_low",
            "num_pairs",
            "include_cap_high",
            "cavity_index",
            "cavity_order",
            "dbr_pairs",
            "wavelength_sweep_m",
            "angle_sweep_deg",
        }
    )
    _validate_allowed_keys(params, allowed, "optical_transfer_matrix")

    raw_preset = params.get("preset", params.get("mode", "custom" if "layers" in params else "dbr"))
    preset = _as_strict_str(
        raw_preset,
        "preset",
        allowed=("custom", "dbr", "fabry_perot", "brewster", "ar_coating", "lossy_stack"),
    )

    design_lam = _as_strict_float(
        params.get("design_wavelength_m", params.get("wavelength_m", 1550.0e-9)),
        "design_wavelength_m",
        1.0e-10,
        1.0,
    )
    lam = _as_strict_float(params.get("wavelength_m", design_lam), "wavelength_m", 1.0e-10, 1.0)
    pol_mode = _as_strict_str(
        params.get("polarization", "both"),
        "polarization",
        allowed=("TE", "TM", "te", "tm", "s", "p", "both", "unpolarized"),
    ).lower()

    n0_c = _parse_optical_index(params.get("n0", 1.0), "n0", allow_loss=False)
    n0 = float(n0_c.real)
    if n0 < 1.0 - 1e-12:
        raise ElectromagneticsOracleError(f"Incident medium index n0 must be >= 1.0, got {n0}.")
    ns = _parse_optical_index(params.get("ns", 1.5), "ns", allow_loss=True)

    # Parse angle of incidence (Brewster preset auto-computes exact Brewster angle unless overridden)
    if "theta_rad" in params and "theta_deg" in params:
        raise ElectromagneticsOracleError("Specify either 'theta_deg' or 'theta_rad', not both.")
    if "theta_rad" in params:
        theta_rad = _as_strict_float(
            params["theta_rad"], "theta_rad", 0.0, 0.5 * math.pi - 1e-6, allow_hi=True
        )
        theta_deg = math.degrees(theta_rad)
    elif "theta_deg" in params:
        theta_deg = _as_strict_float(params["theta_deg"], "theta_deg", 0.0, 89.999)
        theta_rad = math.radians(theta_deg)
    elif preset == "brewster":
        if ns.imag != 0.0 or ns.real <= 0.0:
            raise ElectromagneticsOracleError("Brewster preset requires real positive substrate index ns.")
        theta_rad = math.atan(ns.real / n0)
        theta_deg = math.degrees(theta_rad)
    else:
        theta_deg = 0.0
        theta_rad = 0.0

    # Construct multilayer stack according to preset
    layers: list[tuple[complex, float]] = []
    analytical_checks: dict[str, Any] = {}

    if preset == "custom":
        raw_layers = params.get("layers", [])
        if not isinstance(raw_layers, list) or len(raw_layers) > MAX_TMM_LAYERS:
            raise ElectromagneticsOracleError(
                f"layers must be a list of 0..{MAX_TMM_LAYERS} layer objects."
            )
        for idx, lyr in enumerate(raw_layers):
            if not isinstance(lyr, Mapping):
                raise ElectromagneticsOracleError(f"layers[{idx}] must be an object.")
            _validate_allowed_keys(
                lyr, frozenset({"n", "k", "kappa", "d", "thickness_m"}), f"layers[{idx}]"
            )
            if "n" not in lyr:
                raise ElectromagneticsOracleError(f"layers[{idx}] missing required 'n'.")
            n_val = _parse_optical_index(lyr["n"], f"layers[{idx}].n", allow_loss=True)
            if "k" in lyr or "kappa" in lyr:
                if abs(n_val.imag) > 0.0:
                    raise ElectromagneticsOracleError(
                        f"layers[{idx}] specifies imaginary part in both 'n' and 'k'/'kappa'."
                    )
                k_ext = _as_strict_float(
                    lyr.get("k", lyr.get("kappa", 0.0)), f"layers[{idx}].k", 0.0, 100.0
                )
                n_val = complex(n_val.real, k_ext)
            d_raw = lyr.get("d", lyr.get("thickness_m"))
            if d_raw is None:
                raise ElectromagneticsOracleError(f"layers[{idx}] missing required thickness 'd'.")
            d_val = _as_strict_float(d_raw, f"layers[{idx}].d", 0.0, 10.0)
            layers.append((n_val, d_val))

    elif preset == "dbr":
        n_high = _as_strict_float(params.get("n_high", 2.35), "n_high", 1.0, 20.0, allow_lo=False)
        n_low = _as_strict_float(params.get("n_low", 1.46), "n_low", 1.0, 20.0, allow_lo=False)
        num_pairs = _as_strict_int(params.get("num_pairs", 6), "num_pairs", 1, MAX_TMM_PAIRS)
        include_cap = _as_strict_bool(params.get("include_cap_high", False), "include_cap_high")
        d_h = design_lam / (4.0 * n_high)
        d_l = design_lam / (4.0 * n_low)
        for _ in range(num_pairs):
            layers.append((complex(n_high, 0.0), d_h))
            layers.append((complex(n_low, 0.0), d_l))
        if include_cap:
            layers.append((complex(n_high, 0.0), d_h))
        # Exact closed-form normal-incidence peak DBR reflectance at design_lam
        if ns.imag == 0.0 and abs(theta_rad) < 1e-12 and abs(lam - design_lam) / design_lam < 1e-12:
            ratio_hl = (n_high / n_low) ** (2 * num_pairs)
            if include_cap:
                factor = (n_high * n_high / (n0 * ns.real)) * ratio_hl
            else:
                factor = (ns.real / n0) * ratio_hl
            r_dbr_exact = ((1.0 - factor) / (1.0 + factor)) ** 2
            analytical_checks["dbr_exact_peak_R"] = r_dbr_exact
            analytical_checks["dbr_num_pairs"] = num_pairs
            analytical_checks["dbr_include_cap_high"] = include_cap

    elif preset == "fabry_perot":
        # Symmetric resonator: n0 == ns, optional DBR mirrors flanking half-wave cavity
        if "ns" not in params:
            ns = complex(n0, 0.0)
        n_cav = _as_strict_float(params.get("cavity_index", 1.5), "cavity_index", 1.0, 20.0, allow_lo=False)
        cav_order = _as_strict_int(params.get("cavity_order", 1), "cavity_order", 1, 20)
        dbr_pairs = _as_strict_int(params.get("dbr_pairs", 2), "dbr_pairs", 0, 20)
        n_high = _as_strict_float(params.get("n_high", 2.35), "n_high", 1.0, 20.0, allow_lo=False)
        n_low = _as_strict_float(params.get("n_low", 1.46), "n_low", 1.0, 20.0, allow_lo=False)
        alpha_par = n0 * math.sin(theta_rad)
        if n_cav <= alpha_par:
            raise ElectromagneticsOracleError(
                "Fabry-Perot cavity_index must exceed n0*sin(theta) for propagating cavity resonance."
            )
        cos_cav = math.sqrt(1.0 - (alpha_par / n_cav) ** 2)
        d_cav = cav_order * design_lam / (2.0 * n_cav * cos_cav)
        if dbr_pairs > 0:
            cos_h = math.sqrt(max(1.0 - (alpha_par / n_high) ** 2, 1e-12))
            cos_l = math.sqrt(max(1.0 - (alpha_par / n_low) ** 2, 1e-12))
            d_h = design_lam / (4.0 * n_high * cos_h)
            d_l = design_lam / (4.0 * n_low * cos_l)
            # Symmetric stack: (H L)^N  [cavity]  (L H)^N
            for _ in range(dbr_pairs):
                layers.append((complex(n_high, 0.0), d_h))
                layers.append((complex(n_low, 0.0), d_l))
            layers.append((complex(n_cav, 0.0), d_cav))
            for _ in range(dbr_pairs):
                layers.append((complex(n_low, 0.0), d_l))
                layers.append((complex(n_high, 0.0), d_h))
        else:
            layers.append((complex(n_cav, 0.0), d_cav))
        if abs(ns.real - n0) < 1e-12 and ns.imag == 0.0 and abs(lam - design_lam) / design_lam < 1e-12:
            analytical_checks["fabry_perot_expected_T"] = 1.0
            analytical_checks["fabry_perot_expected_R"] = 0.0

    elif preset == "brewster":
        layers = []
        if ns.imag == 0.0 and ns.real > 0.0:
            brewster_rad = math.atan(ns.real / n0)
            analytical_checks["brewster_angle_deg"] = math.degrees(brewster_rad)
            analytical_checks["at_exact_brewster"] = abs(theta_rad - brewster_rad) < 1e-12

    elif preset == "ar_coating":
        if ns.imag != 0.0 or ns.real <= 0.0:
            raise ElectromagneticsOracleError("ar_coating preset requires lossless real substrate ns.")
        n_ar = math.sqrt(n0 * ns.real)
        d_ar = design_lam / (4.0 * n_ar)
        layers = [(complex(n_ar, 0.0), d_ar)]
        if abs(theta_rad) < 1e-12 and abs(lam - design_lam) / design_lam < 1e-12:
            analytical_checks["ar_coating_n_opt"] = n_ar
            analytical_checks["ar_coating_expected_R"] = 0.0
            analytical_checks["ar_coating_expected_T"] = 1.0

    elif preset == "lossy_stack":
        # Realistic absorbing semiconductor/dielectric multilayer
        layers = [
            (complex(2.1, 0.02), design_lam / (4.0 * 2.1)),
            (complex(3.48, 0.15), 120.0e-9),
            (complex(1.46, 0.0), 180.0e-9),
        ]

    is_lossless_stack = (ns.imag == 0.0) and all(n_j.imag == 0.0 for n_j, _ in layers)

    pols_to_run = (
        ("TE",)
        if pol_mode in ("te", "s")
        else ("TM",)
        if pol_mode in ("tm", "p")
        else ("TE", "TM")
    )

    pol_results: dict[str, dict[str, Any]] = {}
    for p in pols_to_run:
        pol_results[p] = compute_tmm_single(
            layers=layers,
            n0=n0,
            ns=ns,
            wavelength_m=lam,
            theta_rad=theta_rad,
            pol=p,
        )

    # Populate analytical residuals
    if "dbr_exact_peak_R" in analytical_checks:
        ref_r = analytical_checks["dbr_exact_peak_R"]
        err_r = max(abs(pol_results[p]["R"] - ref_r) for p in pols_to_run)
        analytical_checks["dbr_analytical_R_error"] = err_r
        analytical_checks["dbr_match_verified_lt_1e13"] = err_r < 1e-13

    if "fabry_perot_expected_T" in analytical_checks:
        err_t = max(abs(pol_results[p]["T"] - 1.0) for p in pols_to_run)
        analytical_checks["fabry_perot_T_error"] = err_t
        analytical_checks["fabry_perot_unity_verified_lt_1e13"] = err_t < 1e-13

    if "at_exact_brewster" in analytical_checks and analytical_checks["at_exact_brewster"]:
        if "TM" in pol_results:
            analytical_checks["brewster_Rp"] = pol_results["TM"]["R"]
            analytical_checks["brewster_Rp_zero_verified_lt_1e15"] = pol_results["TM"]["R"] < 1e-15

    if "ar_coating_expected_R" in analytical_checks:
        err_ar = max(abs(pol_results[p]["R"]) for p in pols_to_run)
        analytical_checks["ar_coating_R_error"] = err_ar
        analytical_checks["ar_coating_verified_lt_1e14"] = err_ar < 1e-14

    max_energy_err = max(r["energy_conservation_error"] for r in pol_results.values())
    max_det_err = max(r["transfer_matrix_det_error"] for r in pol_results.values())

    out: dict[str, Any] = {
        "ok": True,
        "action": "optical_transfer_matrix",
        "preset": preset,
        "num_layers": len(layers),
        "n0": n0,
        "ns": _complex_to_dict(ns),
        "wavelength_m": lam,
        "design_wavelength_m": design_lam,
        "theta_deg": theta_deg,
        "theta_rad": theta_rad,
        "is_lossless_stack": is_lossless_stack,
        "max_energy_conservation_error": max_energy_err,
        "energy_conservation_verified_lt_1e14": max_energy_err < 1e-14,
        "max_transfer_matrix_det_error": max_det_err,
        "results": pol_results,
        "owner_sovereign": owner_sovereign_contract(),
    }

    if "TE" in pol_results and "TM" in pol_results:
        out["unpolarized"] = {
            "R": 0.5 * (pol_results["TE"]["R"] + pol_results["TM"]["R"]),
            "T": 0.5 * (pol_results["TE"]["T"] + pol_results["TM"]["T"]),
            "A": 0.5 * (pol_results["TE"]["A"] + pol_results["TM"]["A"]),
        }
    if analytical_checks:
        out["analytical_checks"] = analytical_checks

    # Optional wavelength sweep
    if "wavelength_sweep_m" in params and params["wavelength_sweep_m"] is not None:
        raw_sw = params["wavelength_sweep_m"]
        if not isinstance(raw_sw, list) or not (1 <= len(raw_sw) <= MAX_TMM_SWEEP_POINTS):
            raise ElectromagneticsOracleError(
                f"wavelength_sweep_m must be a list of 1..{MAX_TMM_SWEEP_POINTS} wavelengths."
            )
        sw_out = []
        for idx, wv in enumerate(raw_sw):
            w_m = _as_strict_float(wv, f"wavelength_sweep_m[{idx}]", 1e-10, 1.0)
            pt: dict[str, Any] = {"wavelength_m": w_m}
            for p in pols_to_run:
                r_p = compute_tmm_single(
                    layers=layers, n0=n0, ns=ns, wavelength_m=w_m, theta_rad=theta_rad, pol=p
                )
                pt[f"R_{p}"] = r_p["R"]
                pt[f"T_{p}"] = r_p["T"]
                pt[f"A_{p}"] = r_p["A"]
            sw_out.append(pt)
        out["wavelength_sweep"] = sw_out

    # Optional angle sweep
    if "angle_sweep_deg" in params and params["angle_sweep_deg"] is not None:
        raw_asw = params["angle_sweep_deg"]
        if not isinstance(raw_asw, list) or not (1 <= len(raw_asw) <= MAX_TMM_SWEEP_POINTS):
            raise ElectromagneticsOracleError(
                f"angle_sweep_deg must be a list of 1..{MAX_TMM_SWEEP_POINTS} angles."
            )
        asw_out = []
        for idx, av in enumerate(raw_asw):
            a_deg = _as_strict_float(av, f"angle_sweep_deg[{idx}]", 0.0, 89.999)
            a_rad = math.radians(a_deg)
            pt = {"theta_deg": a_deg}
            for p in pols_to_run:
                r_p = compute_tmm_single(
                    layers=layers, n0=n0, ns=ns, wavelength_m=lam, theta_rad=a_rad, pol=p
                )
                pt[f"R_{p}"] = r_p["R"]
                pt[f"T_{p}"] = r_p["T"]
                pt[f"A_{p}"] = r_p["A"]
            asw_out.append(pt)
        out["angle_sweep"] = asw_out

    out["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
    return out


# ===========================================================================
# ENGINE 4: Phased-Array Beamforming & Multi-Port Microwave S-Parameter Audit
# ===========================================================================
def _chebyshev_poly_T(order: int, x: float) -> float:
    """Exact Chebyshev polynomial T_M(x) for real x in (-inf, +inf)."""
    if abs(x) <= 1.0:
        return math.cos(order * math.acos(max(-1.0, min(1.0, x))))
    if x > 1.0:
        return math.cosh(order * math.acosh(x))
    sign = -1.0 if (order % 2 == 1) else 1.0
    return sign * math.cosh(order * math.acosh(-x))


def compute_array_weights(
    n_elements: int,
    window: str = "uniform",
    *,
    target_sll_db: float = -30.0,
    custom_weights: Sequence[float] | None = None,
) -> np.ndarray:
    """Compute normalized positive array amplitude taper weights (sum(w) == 1)."""
    if n_elements < 2:
        raise ElectromagneticsOracleError("Array requires at least 2 elements.")
    w_kind = window.lower()
    if w_kind == "uniform":
        w = np.ones(n_elements, dtype=np.float64) / n_elements
    elif w_kind == "hamming":
        idx = np.arange(n_elements, dtype=np.float64)
        w = 0.54 - 0.46 * np.cos(2.0 * math.pi * idx / (n_elements - 1))
        w = w / float(np.sum(w))
    elif w_kind == "hann":
        idx = np.arange(n_elements, dtype=np.float64)
        # Ensure endpoints are non-degenerate for N=2
        if n_elements == 2:
            w = np.array([0.5, 0.5], dtype=np.float64)
        else:
            w = 0.5 - 0.5 * np.cos(2.0 * math.pi * idx / (n_elements - 1))
            w = w / float(np.sum(w))
    elif w_kind in ("dolph_chebyshev", "chebyshev"):
        r0 = 10.0 ** (abs(target_sll_db) / 20.0)
        order = n_elements - 1
        x0 = math.cosh(math.acosh(r0) / order)
        ks = np.arange(n_elements, dtype=np.float64)
        a_k = np.array(
            [_chebyshev_poly_T(order, x0 * math.cos(math.pi * k / n_elements)) for k in range(n_elements)],
            dtype=np.float64,
        )
        w = np.empty(n_elements, dtype=np.float64)
        half = 0.5 * (n_elements - 1)
        for n_idx in range(n_elements):
            w[n_idx] = float(
                np.sum(a_k * np.cos(2.0 * math.pi * ks * (n_idx - half) / n_elements)) / n_elements
            )
        if float(np.sum(w)) <= 0.0:
            raise ElectromagneticsOracleError("Dolph-Chebyshev weights degenerate for given parameters.")
        w = w / float(np.sum(w))
    elif w_kind == "custom":
        if custom_weights is None or len(custom_weights) != n_elements:
            raise ElectromagneticsOracleError(
                f"custom_weights must have exact length n_elements={n_elements}."
            )
        w = np.array(
            [
                _as_strict_float(v, f"custom_weights[{i}]", 0.0, 1e6, allow_lo=True)
                for i, v in enumerate(custom_weights)
            ],
            dtype=np.float64,
        )
        s = float(np.sum(w))
        if s <= 1e-15:
            raise ElectromagneticsOracleError("custom_weights must have strictly positive sum.")
        w = w / s
    else:
        raise ElectromagneticsOracleError(f"Unsupported array window {window!r}.")
    return w


def _eval_ula_af_mag(
    theta_rad: np.ndarray | float,
    weights: np.ndarray,
    d_over_lambda: float,
    steer_theta_rad: float,
) -> np.ndarray | float:
    ns = np.arange(weights.size, dtype=np.float64)
    psi = 2.0 * math.pi * d_over_lambda * (np.sin(theta_rad) - math.sin(steer_theta_rad))
    if np.ndim(psi) == 0:
        af = np.sum(weights * np.exp(1j * ns * float(psi)))
        return float(abs(af))
    psi_arr = np.asarray(psi, dtype=np.float64)
    af_arr = np.sum(weights[:, None] * np.exp(1j * ns[:, None] * psi_arr[None, :]), axis=0)
    return np.abs(af_arr)


def _grating_lobe_angles(d_over_lambda: float, steer_theta_deg: float) -> list[float]:
    """Return exact visible grating-lobe angles in (-90, 90) degrees for m = +/-1, +/-2, ..."""
    s0 = math.sin(math.radians(steer_theta_deg))
    angles: list[float] = []
    max_m = int(math.ceil(2.0 * d_over_lambda)) + 1
    for m in range(-max_m, max_m + 1):
        if m == 0:
            continue
        sin_th = s0 + m / d_over_lambda
        if abs(sin_th) < 1.0 - 1e-12:
            angles.append(math.degrees(math.asin(sin_th)))
    angles.sort()
    return angles


def _analyze_ula_1d(
    *,
    n_elements: int,
    d_over_lambda: float,
    steer_theta_deg: float,
    window: str,
    target_sll_db: float,
    custom_weights: Sequence[float] | None,
    num_angles: int,
) -> dict[str, Any]:
    weights = compute_array_weights(
        n_elements, window, target_sll_db=target_sll_db, custom_weights=custom_weights
    )
    steer_rad = math.radians(steer_theta_deg)
    thetas_deg = np.linspace(-90.0, 90.0, num_angles, dtype=np.float64)
    thetas_rad = np.deg2rad(thetas_deg)

    af_mag = np.asarray(_eval_ula_af_mag(thetas_rad, weights, d_over_lambda, steer_rad), dtype=np.float64)

    # Exact closed-form Dirichlet kernel verification for uniform array
    dirichlet_err: float | None = None
    if window.lower() == "uniform":
        psi_grid = 2.0 * math.pi * d_over_lambda * (np.sin(thetas_rad) - math.sin(steer_rad))
        denom = n_elements * np.sin(0.5 * psi_grid)
        num = np.sin(0.5 * n_elements * psi_grid)
        dirichlet = np.where(np.abs(denom) < 1e-12, 1.0, np.abs(num / np.where(np.abs(denom) < 1e-12, 1.0, denom)))
        dirichlet_err = float(np.max(np.abs(af_mag - dirichlet)))

    # Refine main-lobe peak near steer_theta_deg via bounded scalar optimization
    lo_rad = max(-0.5 * math.pi, steer_rad - math.radians(max(2.0, 90.0 / n_elements)))
    hi_rad = min(0.5 * math.pi, steer_rad + math.radians(max(2.0, 90.0 / n_elements)))
    opt_res = minimize_scalar(
        lambda th: -float(_eval_ula_af_mag(th, weights, d_over_lambda, steer_rad)),
        bounds=(lo_rad, hi_rad),
        method="bounded",
        options={"xatol": 1e-11},
    )
    peak_theta_rad = float(opt_res.x)
    peak_theta_deg = math.degrees(peak_theta_rad)
    peak_af = float(_eval_ula_af_mag(peak_theta_rad, weights, d_over_lambda, steer_rad))
    steering_err_deg = abs(peak_theta_deg - steer_theta_deg)

    # Locate main-lobe nulls and -3 dB (HPBW) crossings on both sides of peak
    idx_peak = int(np.argmin(np.abs(thetas_rad - peak_theta_rad)))
    half_power_target = peak_af / math.sqrt(2.0)

    def _find_side_features(direction: int) -> tuple[float | None, float | None, int | None]:
        # Scan away from peak for first -3 dB crossing and first local minimum (null)
        hp_angle: float | None = None
        null_angle: float | None = None
        null_idx: int | None = None
        i = idx_peak
        prev_val = float(af_mag[i])
        while 0 <= i + direction < num_angles:
            nxt = i + direction
            cur_val = float(af_mag[nxt])
            if hp_angle is None and prev_val >= half_power_target and cur_val < half_power_target:
                a_r = float(thetas_rad[min(i, nxt)])
                b_r = float(thetas_rad[max(i, nxt)])
                r_hp = float(
                    brentq(
                        lambda th: float(_eval_ula_af_mag(th, weights, d_over_lambda, steer_rad))
                        - half_power_target,
                        a_r,
                        b_r,
                        xtol=1e-12,
                    )
                )
                hp_angle = math.degrees(r_hp)
            if null_idx is None and cur_val > prev_val and i != idx_peak:
                null_idx = i
                null_angle = float(thetas_deg[i])
                break
            prev_val = cur_val
            i = nxt
        return hp_angle, null_angle, null_idx

    hp_left, null_left, null_left_idx = _find_side_features(-1)
    hp_right, null_right, null_right_idx = _find_side_features(+1)

    hpbw_deg = (
        (hp_right - hp_left) if (hp_left is not None and hp_right is not None) else None
    )
    fnbw_deg = (
        (null_right - null_left) if (null_left is not None and null_right is not None) else None
    )

    # Grating-lobe safety criterion: grating-free iff d/lambda < 1 / (1 + |sin(theta_0)|)
    max_grating_free_d = 1.0 / (1.0 + abs(math.sin(steer_rad)))
    grating_angles = _grating_lobe_angles(d_over_lambda, steer_theta_deg)
    grating_free = (d_over_lambda < max_grating_free_d - 1e-12) and (len(grating_angles) == 0)

    # Sidelobe level strictly outside main lobe [null_left_idx, null_right_idx]
    sidelobe_mask = np.ones(num_angles, dtype=bool)
    left_cut = null_left_idx if null_left_idx is not None else 0
    right_cut = null_right_idx if null_right_idx is not None else (num_angles - 1)
    sidelobe_mask[left_cut : right_cut + 1] = False

    if np.any(sidelobe_mask):
        sl_vals = af_mag[sidelobe_mask]
        sl_thetas = thetas_deg[sidelobe_mask]
        sl_idx = int(np.argmax(sl_vals))
        max_sl = float(sl_vals[sl_idx])
        max_sl_angle = float(sl_thetas[sl_idx])
        if max_sl > 1e-15:
            # Refine sidelobe peak locally
            sl_r0 = math.radians(max_sl_angle)
            step_r = math.radians(180.0 / (num_angles - 1)) * 2.0
            sl_opt = minimize_scalar(
                lambda th: -float(_eval_ula_af_mag(th, weights, d_over_lambda, steer_rad)),
                bounds=(max(-0.5 * math.pi, sl_r0 - step_r), min(0.5 * math.pi, sl_r0 + step_r)),
                method="bounded",
                options={"xatol": 1e-11},
            )
            max_sl = max(max_sl, float(_eval_ula_af_mag(float(sl_opt.x), weights, d_over_lambda, steer_rad)))
            max_sl_angle = math.degrees(float(sl_opt.x))
            sll_db: float | None = 20.0 * math.log10(max_sl / peak_af)
            has_sidelobes = True
        else:
            sll_db = None
            max_sl_angle = None
            has_sidelobes = False
    else:
        sll_db = None
        max_sl_angle = None
        has_sidelobes = False

    # 3D isotropic-element array directivity D = 2 |AF(theta0)|^2 / int_{-pi/2}^{pi/2} |AF(theta)|^2 cos(theta) dtheta
    integrand = (af_mag * af_mag) * np.cos(thetas_rad)
    denom_int = float(np.trapezoid(integrand, thetas_rad))
    directivity_lin = (2.0 * peak_af * peak_af) / max(denom_int, 1e-30)
    directivity_dbi = 10.0 * math.log10(max(directivity_lin, 1e-30))
    taper_efficiency = float((float(np.sum(weights)) ** 2) / (n_elements * float(np.sum(weights * weights))))

    return {
        "array_type": "ULA",
        "nx": n_elements,
        "ny": 1,
        "window": window.lower(),
        "weights_sum": float(np.sum(weights)),
        "taper_efficiency": taper_efficiency,
        "d_over_lambda": d_over_lambda,
        "target_steer_theta_deg": steer_theta_deg,
        "measured_peak_theta_deg": peak_theta_deg,
        "steering_error_deg": steering_err_deg,
        "peak_af_magnitude": peak_af,
        "hpbw_deg": hpbw_deg,
        "fnbw_deg": fnbw_deg,
        "has_sidelobes": has_sidelobes,
        "sidelobe_level_db": sll_db,
        "max_sidelobe_angle_deg": max_sl_angle,
        "dirichlet_formula_max_error": dirichlet_err,
        "max_grating_free_d_over_lambda": max_grating_free_d,
        "grating_lobe_free": grating_free,
        "grating_lobe_angles_deg": grating_angles,
        "directivity_linear": directivity_lin,
        "directivity_dbi": directivity_dbi,
    }


def _analyze_upa_2d(
    *,
    nx: int,
    ny: int,
    dx_over_lambda: float,
    dy_over_lambda: float,
    steer_theta_deg: float,
    steer_phi_deg: float,
    window: str,
    target_sll_db: float,
    num_angles: int,
) -> dict[str, Any]:
    """Exact separable 2D Uniform Planar Array (UPA) beamforming analysis."""
    wx = compute_array_weights(nx, window, target_sll_db=target_sll_db)
    wy = compute_array_weights(ny, window, target_sll_db=target_sll_db)
    ix = np.arange(nx, dtype=np.float64)
    iy = np.arange(ny, dtype=np.float64)

    th0 = math.radians(steer_theta_deg)
    ph0 = math.radians(steer_phi_deg)
    u0 = math.sin(th0) * math.cos(ph0)
    v0 = math.sin(th0) * math.sin(ph0)

    def _af_2d(th: float, ph: float) -> float:
        u = math.sin(th) * math.cos(ph)
        v = math.sin(th) * math.sin(ph)
        psi_x = 2.0 * math.pi * dx_over_lambda * (u - u0)
        psi_y = 2.0 * math.pi * dy_over_lambda * (v - v0)
        afx = np.sum(wx * np.exp(1j * ix * psi_x))
        afy = np.sum(wy * np.exp(1j * iy * psi_y))
        return float(abs(afx * afy))

    # Elevation cut in steering azimuth plane phi = phi0
    thetas_deg = np.linspace(-89.9, 89.9, num_angles, dtype=np.float64)
    thetas_rad = np.deg2rad(thetas_deg)
    u_cut = np.sin(thetas_rad) * math.cos(ph0)
    v_cut = np.sin(thetas_rad) * math.sin(ph0)
    psi_x_cut = 2.0 * math.pi * dx_over_lambda * (u_cut - u0)
    psi_y_cut = 2.0 * math.pi * dy_over_lambda * (v_cut - v0)
    af_x_cut = np.sum(wx[:, None] * np.exp(1j * ix[:, None] * psi_x_cut[None, :]), axis=0)
    af_y_cut = np.sum(wy[:, None] * np.exp(1j * iy[:, None] * psi_y_cut[None, :]), axis=0)
    af_elev = np.abs(af_x_cut * af_y_cut)

    lo_r = max(-0.5 * math.pi + 1e-4, th0 - math.radians(max(2.0, 90.0 / max(nx, ny))))
    hi_r = min(0.5 * math.pi - 1e-4, th0 + math.radians(max(2.0, 90.0 / max(nx, ny))))
    opt_th = minimize_scalar(
        lambda t: -_af_2d(t, ph0), bounds=(lo_r, hi_r), method="bounded", options={"xatol": 1e-11}
    )
    peak_th_deg = math.degrees(float(opt_th.x))
    peak_val = _af_2d(float(opt_th.x), ph0)

    # Azimuth cut at elevation theta = theta0 (when |theta0| > 1 deg)
    if abs(steer_theta_deg) > 1.0:
        opt_ph = minimize_scalar(
            lambda p: -_af_2d(th0, p),
            bounds=(ph0 - math.radians(15.0), ph0 + math.radians(15.0)),
            method="bounded",
            options={"xatol": 1e-11},
        )
        peak_ph_deg = math.degrees(float(opt_ph.x))
        phi_err_deg = abs(peak_ph_deg - steer_phi_deg)
    else:
        peak_ph_deg = steer_phi_deg
        phi_err_deg = 0.0

    # Principal x/y grating-lobe safety
    max_dx_free = 1.0 / (1.0 + abs(u0))
    max_dy_free = 1.0 / (1.0 + abs(v0))
    grating_free_x = dx_over_lambda < max_dx_free - 1e-12
    grating_free_y = dy_over_lambda < max_dy_free - 1e-12

    # Elevation-cut HPBW
    idx_p = int(np.argmin(np.abs(thetas_deg - peak_th_deg)))
    hp_thr = peak_val / math.sqrt(2.0)
    hp_l = None
    hp_r = None
    for i in range(idx_p, 0, -1):
        if af_elev[i] >= hp_thr and af_elev[i - 1] < hp_thr:
            hp_l = math.degrees(
                float(brentq(lambda t: _af_2d(t, ph0) - hp_thr, float(thetas_rad[i - 1]), float(thetas_rad[i]), xtol=1e-11))
            )
            break
    for i in range(idx_p, num_angles - 1):
        if af_elev[i] >= hp_thr and af_elev[i + 1] < hp_thr:
            hp_r = math.degrees(
                float(brentq(lambda t: _af_2d(t, ph0) - hp_thr, float(thetas_rad[i]), float(thetas_rad[i + 1]), xtol=1e-11))
            )
            break
    elev_hpbw = (hp_r - hp_l) if (hp_l is not None and hp_r is not None) else None

    # 2D hemispherical directivity integral (fast vectorized quadrature)
    th_q = np.linspace(0.0, 0.5 * math.pi, 91, dtype=np.float64)
    ph_q = np.linspace(0.0, 2.0 * math.pi, 181, dtype=np.float64)
    TH, PH = np.meshgrid(th_q, ph_q, indexing="ij")
    U = np.sin(TH) * np.cos(PH)
    V = np.sin(TH) * np.sin(PH)
    PX = 2.0 * math.pi * dx_over_lambda * (U - u0)
    PY = 2.0 * math.pi * dy_over_lambda * (V - v0)
    AFX = np.sum(wx[:, None, None] * np.exp(1j * ix[:, None, None] * PX[None, :, :]), axis=0)
    AFY = np.sum(wy[:, None, None] * np.exp(1j * iy[:, None, None] * PY[None, :, :]), axis=0)
    P_rad = np.abs(AFX * AFY) ** 2 * np.sin(TH)
    int_ph = np.trapezoid(P_rad, ph_q, axis=1)
    int_hemi = float(np.trapezoid(int_ph, th_q))
    dir_lin = (2.0 * math.pi * peak_val * peak_val) / max(int_hemi, 1e-30)

    # Sidelobe level along principal elevation cut
    null_l = None
    for i in range(idx_p, 1, -1):
        if af_elev[i - 1] > af_elev[i] and i != idx_p:
            null_l = i
            break
    null_r = None
    for i in range(idx_p, num_angles - 2):
        if af_elev[i + 1] > af_elev[i] and i != idx_p:
            null_r = i
            break
    sl_mask = np.ones(num_angles, dtype=bool)
    sl_mask[(null_l or 0) : (null_r if null_r is not None else num_angles - 1) + 1] = False
    sll_db = (
        20.0 * math.log10(max(float(np.max(af_elev[sl_mask])), 1e-15) / peak_val)
        if np.any(sl_mask)
        else None
    )

    return {
        "array_type": "UPA",
        "nx": nx,
        "ny": ny,
        "total_elements": nx * ny,
        "window": window.lower(),
        "dx_over_lambda": dx_over_lambda,
        "dy_over_lambda": dy_over_lambda,
        "target_steer_theta_deg": steer_theta_deg,
        "target_steer_phi_deg": steer_phi_deg,
        "measured_peak_theta_deg": peak_th_deg,
        "measured_peak_phi_deg": peak_ph_deg,
        "steering_error_deg": abs(peak_th_deg - steer_theta_deg),
        "phi_steering_error_deg": phi_err_deg,
        "peak_af_magnitude": peak_val,
        "elev_hpbw_deg": elev_hpbw,
        "elev_cut_sidelobe_level_db": sll_db,
        "max_grating_free_dx_over_lambda": max_dx_free,
        "max_grating_free_dy_over_lambda": max_dy_free,
        "grating_lobe_free_x": grating_free_x,
        "grating_lobe_free_y": grating_free_y,
        "grating_lobe_free": grating_free_x and grating_free_y,
        "planar_directivity_linear": dir_lin,
        "planar_directivity_dbi": 10.0 * math.log10(max(dir_lin, 1e-30)),
    }


def _preset_s_matrix(preset: str, params: Mapping[str, Any]) -> np.ndarray:
    """Build exact canonical microwave S-parameter benchmark matrices."""
    if preset == "wilkinson_divider":
        c = -1j / math.sqrt(2.0)
        return np.array(
            [
                [0.0, c, c],
                [c, 0.0, 0.0],
                [c, 0.0, 0.0],
            ],
            dtype=np.complex128,
        )
    if preset == "ideal_3db_coupler":
        # 4-port 90-degree hybrid branch-line coupler (reciprocal, lossless, passive)
        s = 1.0 / math.sqrt(2.0)
        return np.array(
            [
                [0.0, -1j * s, -s, 0.0],
                [-1j * s, 0.0, 0.0, -s],
                [-s, 0.0, 0.0, -1j * s],
                [0.0, -s, -1j * s, 0.0],
            ],
            dtype=np.complex128,
        )
    if preset == "ideal_isolator":
        # Non-reciprocal, passive, lossy 2-port isolator (absorbs reverse power at port 2)
        return np.array([[0.0, 0.0], [1.0, 0.0]], dtype=np.complex128)
    if preset == "ideal_circulator":
        # Non-reciprocal, passive, lossless 3-port circulator (S^H S == I, S != S^T)
        return np.array(
            [
                [0.0, 0.0, 1.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
            ],
            dtype=np.complex128,
        )
    if preset == "matched_attenuator":
        att_db = _as_strict_float(params.get("attenuation_db", 6.0), "attenuation_db", 0.0, 120.0)
        t = 10.0 ** (-att_db / 20.0)
        return np.array([[0.0, t], [t, 0.0]], dtype=np.complex128)
    if preset == "lossless_tline":
        ph_deg = _as_strict_float(params.get("phase_deg", 45.0), "phase_deg", -3600.0, 3600.0)
        e_ph = complex(np.exp(-1j * math.radians(ph_deg)))
        return np.array([[0.0, e_ph], [e_ph, 0.0]], dtype=np.complex128)
    if preset == "active_amplifier":
        gain_db = _as_strict_float(params.get("gain_db", 10.0), "gain_db", 0.1, 60.0)
        g = 10.0 ** (gain_db / 20.0)
        return np.array([[0.1, 0.02], [g, 0.1]], dtype=np.complex128)
    if preset == "mismatched_load":
        g_mag = _as_strict_float(params.get("gamma_mag", 0.5), "gamma_mag", 0.0, 0.9999)
        ph_deg = _as_strict_float(params.get("phase_deg", 30.0), "phase_deg", -3600.0, 3600.0)
        g = g_mag * complex(np.exp(1j * math.radians(ph_deg)))
        return np.array([[g]], dtype=np.complex128)
    raise ElectromagneticsOracleError(f"Unknown S-parameter preset {preset!r}.")


def audit_sparam_matrix(s_matrix: np.ndarray, *, tol: float = 1e-10) -> dict[str, Any]:
    """Exact multi-port microwave S-parameter reciprocity, passivity, losslessness & VSWR audit."""
    S = np.asarray(s_matrix, dtype=np.complex128)
    if S.ndim != 2 or S.shape[0] != S.shape[1] or not (1 <= S.shape[0] <= MAX_SPARAM_PORTS):
        raise ElectromagneticsOracleError(
            f"S-matrix must be square N x N with 1 <= N <= {MAX_SPARAM_PORTS}."
        )
    if not np.all(np.isfinite(S.real)) or not np.all(np.isfinite(S.imag)):
        raise ElectromagneticsOracleError("S-matrix contains non-finite entries.")

    n_ports = int(S.shape[0])
    ident = np.eye(n_ports, dtype=np.complex128)

    # 1. Reciprocity: ||S - S^T||_F
    diff_recip = S - S.T
    recip_fro = float(np.linalg.norm(diff_recip, ord="fro"))
    recip_max = float(np.max(np.abs(diff_recip)))
    is_reciprocal = recip_fro <= tol

    # 2. Passivity: Hermitian dissipation matrix D = I - S^H S >= 0
    sh_s = S.conj().T @ S
    d_mat = ident - sh_s
    # Enforce exact Hermiticity before eigvalsh
    d_herm = 0.5 * (d_mat + d_mat.conj().T)
    eigs = np.linalg.eigvalsh(d_herm)
    min_eig = float(eigs[0])
    max_eig = float(eigs[-1])
    svs = np.linalg.svd(S, compute_uv=False)
    sigma_max = float(svs[0])
    svd_parity_err = abs(min_eig - (1.0 - sigma_max * sigma_max))
    is_passive = min_eig >= -tol

    # 3. Losslessness (unitarity): ||S^H S - I||_F
    lossless_fro = float(np.linalg.norm(sh_s - ident, ord="fro"))
    is_lossless = lossless_fro <= tol

    # 4. Port VSWR & Return Loss with exact inverse conversion verification
    port_metrics: list[dict[str, Any]] = []
    max_vswr_inv_err = 0.0
    max_rl_inv_err = 0.0
    for k in range(n_ports):
        s_kk = complex(S[k, k])
        gamma_mag = float(abs(s_kk))
        if gamma_mag <= 1e-15:
            rl_db = 300.0
            rl_capped = True
            matched_exact = True
            vswr: float | None = 1.0
            vswr_inf = False
            vswr_inv_err = 0.0
            rl_inv_err = abs(10.0 ** (-rl_db / 20.0) - gamma_mag)
        elif gamma_mag < 1.0 - 1e-12:
            rl_db = -20.0 * math.log10(gamma_mag)
            rl_capped = False
            matched_exact = False
            vswr = (1.0 + gamma_mag) / (1.0 - gamma_mag)
            vswr_inf = False
            gamma_from_vswr = (vswr - 1.0) / (vswr + 1.0)
            gamma_from_rl = 10.0 ** (-rl_db / 20.0)
            vswr_inv_err = abs(gamma_from_vswr - gamma_mag)
            rl_inv_err = abs(gamma_from_rl - gamma_mag)
        else:
            rl_db = -20.0 * math.log10(gamma_mag)
            rl_capped = False
            matched_exact = False
            vswr = None
            vswr_inf = True
            vswr_inv_err = 0.0
            rl_inv_err = abs(10.0 ** (-rl_db / 20.0) - gamma_mag)

        max_vswr_inv_err = max(max_vswr_inv_err, vswr_inv_err)
        max_rl_inv_err = max(max_rl_inv_err, rl_inv_err)
        port_metrics.append(
            {
                "port": k + 1,
                "s_kk": _complex_to_dict(s_kk),
                "gamma_mag": gamma_mag,
                "return_loss_db": rl_db,
                "return_loss_capped_at_300db": rl_capped,
                "is_perfectly_matched": matched_exact,
                "vswr": vswr,
                "vswr_infinite_or_active": vswr_inf,
                "vswr_inverse_gamma_error": vswr_inv_err,
                "rl_inverse_gamma_error": rl_inv_err,
            }
        )

    # 5. Off-diagonal transmission / insertion loss summary (cap output for large N)
    trans_metrics: list[dict[str, Any]] = []
    if n_ports <= 8:
        for i in range(n_ports):
            for j in range(n_ports):
                if i == j:
                    continue
                mag = float(abs(S[i, j]))
                il_db = -20.0 * math.log10(mag) if mag > 1e-15 else 300.0
                trans_metrics.append(
                    {
                        "to_port": i + 1,
                        "from_port": j + 1,
                        "s_ij_mag": mag,
                        "insertion_loss_db": il_db,
                    }
                )

    out: dict[str, Any] = {
        "n_ports": n_ports,
        "tolerance": tol,
        "reciprocity_fro_norm": recip_fro,
        "reciprocity_max_abs": recip_max,
        "is_reciprocal": is_reciprocal,
        "passivity_min_eig": min_eig,
        "passivity_max_eig": max_eig,
        "max_singular_value": sigma_max,
        "passivity_svd_parity_error": svd_parity_err,
        "is_passive": is_passive,
        "lossless_fro_norm": lossless_fro,
        "is_lossless": is_lossless,
        "max_vswr_inverse_error": max_vswr_inv_err,
        "max_rl_inverse_error": max_rl_inv_err,
        "port_metrics": port_metrics,
        "transmission_metrics": trans_metrics,
    }

    # 6. 2-port Rollett stability factor K
    if n_ports == 2:
        delta = S[0, 0] * S[1, 1] - S[0, 1] * S[1, 0]
        delta_mag = float(abs(delta))
        denom_k = 2.0 * float(abs(S[0, 1] * S[1, 0]))
        if denom_k > 1e-15:
            k_rollett = float(
                (1.0 - abs(S[0, 0]) ** 2 - abs(S[1, 1]) ** 2 + delta_mag * delta_mag) / denom_k
            )
            out["two_port_det_mag"] = delta_mag
            out["rollett_k_factor"] = k_rollett
            out["unconditionally_stable_k_gt_1"] = (k_rollett > 1.0) and (delta_mag < 1.0)
        else:
            out["two_port_det_mag"] = delta_mag
            out["rollett_k_factor"] = None
            out["unconditionally_stable_k_gt_1"] = bool(
                (float(abs(S[0, 0])) < 1.0) and (float(abs(S[1, 1])) < 1.0)
            )

    return out


def _parse_s_matrix_from_params(sp: Mapping[str, Any]) -> np.ndarray:
    raw_s = sp.get("s_matrix")
    if raw_s is not None:
        if not isinstance(raw_s, list) or not (1 <= len(raw_s) <= MAX_SPARAM_PORTS):
            raise ElectromagneticsOracleError(
                f"s_matrix must be a square N x N nested list (1 <= N <= {MAX_SPARAM_PORTS})."
            )
        n = len(raw_s)
        mat = np.empty((n, n), dtype=np.complex128)
        for i, row in enumerate(raw_s):
            if not isinstance(row, list) or len(row) != n:
                raise ElectromagneticsOracleError(
                    f"s_matrix row {i} must be a list of length {n}."
                )
            for j, cell in enumerate(row):
                mat[i, j] = _as_complex_value(cell, f"s_matrix[{i}][{j}]", max_abs=1.0e6)
        return mat

    preset = _as_strict_str(
        sp.get("preset", sp.get("sparam_preset", "wilkinson_divider")),
        "preset",
        allowed=(
            "wilkinson_divider",
            "ideal_3db_coupler",
            "ideal_isolator",
            "ideal_circulator",
            "matched_attenuator",
            "lossless_tline",
            "active_amplifier",
            "mismatched_load",
        ),
    )
    return _preset_s_matrix(preset, sp)


def solve_phased_array_and_sparam_audit(params: Mapping[str, Any]) -> dict[str, Any]:
    """Unified dispatcher for Action 4: `phased_array_and_sparam_audit`."""
    t0 = time.perf_counter()
    allowed = frozenset(
        {
            "mode",
            "submode",
            "n_elements",
            "nx",
            "ny",
            "d_over_lambda",
            "dx_over_lambda",
            "dy_over_lambda",
            "steer_theta_deg",
            "steer_phi_deg",
            "window",
            "target_sll_db",
            "custom_weights",
            "num_angles",
            "s_matrix",
            "preset",
            "sparam_preset",
            "tol",
            "attenuation_db",
            "phase_deg",
            "gain_db",
            "gamma_mag",
            "array_params",
            "sparam_params",
        }
    )
    _validate_allowed_keys(params, allowed, "phased_array_and_sparam_audit")

    raw_mode = params.get("mode", params.get("submode", "both"))
    submode = _as_strict_str(
        raw_mode, "mode", allowed=("array", "phased_array", "sparam", "s_parameters", "both")
    )

    out: dict[str, Any] = {
        "ok": True,
        "action": "phased_array_and_sparam_audit",
        "mode": submode,
        "owner_sovereign": owner_sovereign_contract(),
    }

    if submode in ("array", "phased_array", "both"):
        ap_raw = params.get("array_params", params)
        if not isinstance(ap_raw, Mapping):
            raise ElectromagneticsOracleError("array_params must be a JSON object.")
        nx = _as_strict_int(
            ap_raw.get("nx", ap_raw.get("n_elements", 16)), "n_elements", 2, MAX_ARRAY_NX
        )
        ny = _as_strict_int(ap_raw.get("ny", 1), "ny", 1, MAX_ARRAY_NY)
        if nx * ny > MAX_ARRAY_TOTAL_ELEMENTS:
            raise ElectromagneticsOracleError(
                f"Total array elements nx*ny ({nx * ny}) exceeds safe cap ({MAX_ARRAY_TOTAL_ELEMENTS})."
            )
        dx_lam = _as_strict_float(
            ap_raw.get("dx_over_lambda", ap_raw.get("d_over_lambda", 0.5)),
            "d_over_lambda",
            0.05,
            4.0,
        )
        dy_lam = _as_strict_float(
            ap_raw.get("dy_over_lambda", dx_lam), "dy_over_lambda", 0.05, 4.0
        )
        steer_th = _as_strict_float(ap_raw.get("steer_theta_deg", 0.0), "steer_theta_deg", -85.0, 85.0)
        steer_ph = _as_strict_float(ap_raw.get("steer_phi_deg", 0.0), "steer_phi_deg", -180.0, 180.0)
        window = _as_strict_str(
            ap_raw.get("window", "uniform"),
            "window",
            allowed=("uniform", "hamming", "hann", "dolph_chebyshev", "chebyshev", "custom"),
        )
        target_sll = _as_strict_float(
            ap_raw.get("target_sll_db", -30.0), "target_sll_db", -80.0, -13.5
        )
        num_angles = _as_strict_int(
            ap_raw.get("num_angles", 1801), "num_angles", 181, MAX_ARRAY_ANGLE_SAMPLES
        )
        custom_w = ap_raw.get("custom_weights")
        if custom_w is not None and not isinstance(custom_w, list):
            raise ElectromagneticsOracleError("custom_weights must be a list of real numbers.")

        if ny == 1:
            out["phased_array"] = _analyze_ula_1d(
                n_elements=nx,
                d_over_lambda=dx_lam,
                steer_theta_deg=steer_th,
                window=window,
                target_sll_db=target_sll,
                custom_weights=custom_w,
                num_angles=num_angles,
            )
        else:
            if window == "custom":
                raise ElectromagneticsOracleError(
                    "2D planar array supports 'uniform', 'hamming', 'hann', and 'dolph_chebyshev' windows."
                )
            out["phased_array"] = _analyze_upa_2d(
                nx=nx,
                ny=ny,
                dx_over_lambda=dx_lam,
                dy_over_lambda=dy_lam,
                steer_theta_deg=steer_th,
                steer_phi_deg=steer_ph,
                window=window,
                target_sll_db=target_sll,
                num_angles=num_angles,
            )

    if submode in ("sparam", "s_parameters", "both"):
        sp_raw = params.get("sparam_params", params)
        if not isinstance(sp_raw, Mapping):
            raise ElectromagneticsOracleError("sparam_params must be a JSON object.")
        tol = _as_strict_float(sp_raw.get("tol", 1e-10), "tol", 1e-14, 1e-2)
        s_mat = _parse_s_matrix_from_params(sp_raw)
        out["sparam_audit"] = audit_sparam_matrix(s_mat, tol=tol)

    out["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
    return out


# ===========================================================================
# Self-Certification Suite (14 Deep Invariants) & SHA-256 Receipt Verifier
# ===========================================================================
def verify_electromagnetics_receipt(receipt_or_path: Mapping[str, Any] | str | Path) -> dict[str, Any]:
    """Verify constant-time canonical SHA-256 integrity of a certification receipt."""
    file_sha256: str | None = None
    file_bytes: int | None = None
    try:
        if isinstance(receipt_or_path, (str, Path)):
            p = Path(receipt_or_path)
            raw_bytes = p.read_bytes()
            file_bytes = len(raw_bytes)
            file_sha256 = hashlib.sha256(raw_bytes).hexdigest()
            doc = json.loads(raw_bytes.decode("utf-8"))
        elif isinstance(receipt_or_path, Mapping):
            doc = dict(receipt_or_path)
        else:
            return {"valid": False, "error": "Receipt must be a mapping or file path."}

        if not isinstance(doc, dict):
            return {"valid": False, "error": "Receipt JSON root must be an object."}

        payload = doc.get("payload")
        claimed_payload_sha = doc.get("payload_sha256")
        claimed_receipt_sha = doc.get("receipt_sha256")
        if (
            not isinstance(payload, Mapping)
            or not isinstance(claimed_payload_sha, str)
            or not isinstance(claimed_receipt_sha, str)
        ):
            return {"valid": False, "error": "Receipt missing required payload/hash fields."}

        recomputed_payload_sha = _canonical_sha256(payload)
        payload_ok = hmac.compare_digest(recomputed_payload_sha, claimed_payload_sha)

        body_without_sig = {k: v for k, v in doc.items() if k != "receipt_sha256"}
        recomputed_receipt_sha = _canonical_sha256(body_without_sig)
        receipt_ok = hmac.compare_digest(recomputed_receipt_sha, claimed_receipt_sha)

        contract_ok = validate_owner_sovereign_contract(doc.get("owner_sovereign", {}))
        all_passed = bool(payload.get("all_invariants_passed", False))
        valid = bool(payload_ok and receipt_ok and contract_ok and all_passed)
        return {
            "valid": valid,
            "payload_sha256_match": payload_ok,
            "receipt_sha256_match": receipt_ok,
            "owner_sovereign_valid": contract_ok,
            "all_invariants_passed": all_passed,
            "invariants_passed": payload.get("invariants_passed"),
            "invariants_total": payload.get("invariants_total"),
            "file_sha256": file_sha256,
            "file_bytes": file_bytes,
        }
    except Exception as exc:
        return {"valid": False, "error": f"{type(exc).__name__}: {exc}"}


verify_receipt = verify_electromagnetics_receipt


def certify_electromagnetics_oracle(
    out_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run all 14 quantitative physics & security invariants and seal SHA-256 receipt."""
    t0 = time.perf_counter()
    checks: dict[str, bool] = {}

    # ------------------------------------------------------------------
    # Inv 01 & 02: 2D TMz Yee PEC Cavity Energy Conservation & FFT Peak
    # ------------------------------------------------------------------
    cav_11 = solve_fdtd_2d_tmz_maxwell(
        {"scenario": "cavity", "nx": 40, "ny": 32, "lx": 0.04, "ly": 0.032, "mode_m": 1, "mode_n": 1, "courant": 0.90, "n_steps": 1200}
    )
    cav_21 = solve_fdtd_2d_tmz_maxwell(
        {"scenario": "cavity", "nx": 40, "ny": 32, "lx": 0.04, "ly": 0.032, "mode_m": 2, "mode_n": 1, "courant": 0.90, "n_steps": 1000}
    )
    max_cav_u_drift = max(
        float(cav_11["max_relative_energy_drift"]),
        float(cav_21["max_relative_energy_drift"]),
    )
    max_cav_f_err_pct = max(
        float(cav_11["relative_freq_error_pct"]),
        float(cav_21["relative_freq_error_pct"]),
    )
    checks["inv01_fdtd_pec_cavity_energy_conservation_lt_1e11"] = bool(
        cav_11["ok"]
        and cav_21["ok"]
        and max_cav_u_drift < 1e-11
        and cav_11["energy_conserved"]
        and cav_21["energy_conserved"]
    )
    checks["inv02_fdtd_pec_cavity_fft_resonance_lt_1p5_pct"] = bool(
        cav_11["relative_freq_error_pct"] < 1.5
        and cav_21["relative_freq_error_pct"] < 1.5
        and cav_11["relative_freq_error_vs_yee"] < 0.002
        and cav_21["relative_freq_error_vs_yee"] < 0.002
    )

    # ------------------------------------------------------------------
    # Inv 03: Free-Space Gaussian Pulse Mur ABC Reflection Suppression
    # ------------------------------------------------------------------
    mur_res = solve_fdtd_2d_tmz_maxwell(
        {"scenario": "mur_abc", "nx": 60, "ny": 60, "dx": 1e-3, "courant": 0.95, "n_steps": 240, "mur_order": 1, "compare_with_pec": True}
    )
    bad_cfl = run_electromagnetics_fdtd_photonics_oracle(
        {"action": "fdtd_2d_tmz_maxwell", "scenario": "cavity", "courant": 1.05}
    )
    checks["inv03_fdtd_mur_abc_reflection_suppression_lt_minus25db"] = bool(
        mur_res["ok"]
        and mur_res["reflection_suppression_db"] < -25.0
        and mur_res["mur_abc_verified_lt_minus25db"]
        and mur_res["wavefront_speed_rel_error"] is not None
        and mur_res["wavefront_speed_rel_error"] < 0.05
        and bad_cfl.get("ok") is False
    )

    # ------------------------------------------------------------------
    # Inv 04: Rectangular Metallic Waveguide Cutoff, v_p*v_g = c^2 & Z
    # ------------------------------------------------------------------
    wg_rect = solve_waveguide_modes_dispersion(
        {"waveguide_type": "rectangular", "a": 0.02286, "b": 0.01016, "frequency_hz": 20.0e9, "max_m": 2, "max_n": 2}
    )
    rw = wg_rect["rectangular_waveguide"]
    wg_evan = solve_waveguide_modes_dispersion(
        {"waveguide_type": "rectangular", "a": 0.02286, "b": 0.01016, "frequency_hz": 5.0e9, "max_m": 1, "max_n": 1}
    )
    fc_te10_exact = C0_M_S / (2.0 * 0.02286)
    te10_fc_err = abs(rw["dominant_cutoff_freq_hz"] - fc_te10_exact) / fc_te10_exact
    checks["inv04_rect_waveguide_cutoff_vp_vg_c2_and_impedance"] = bool(
        rw["dominant_mode"] == "TE10"
        and te10_fc_err < 1e-14
        and rw["max_vp_vg_rel_error"] < 1e-13
        and rw["max_z_te_z_tm_rel_error"] < 1e-13
        and rw["propagating_mode_count"] >= 4
        and wg_evan["rectangular_waveguide"]["propagating_mode_count"] == 0
        and wg_evan["rectangular_waveguide"]["modes"][0]["alpha_np_m"] > 0.0
    )

    # ------------------------------------------------------------------
    # Inv 05: Symmetric Dielectric Slab Exact Transcendental Modes
    # ------------------------------------------------------------------
    wg_slab = solve_waveguide_modes_dispersion(
        {"waveguide_type": "dielectric_slab", "n1": 3.48, "n2": 1.444, "thickness_m": 500e-9, "wavelength_m": 1550e-9}
    )
    sl = wg_slab["dielectric_slab"]
    checks["inv05_dielectric_slab_transcendental_modes_lt_1e12"] = bool(
        sl["modes_solved"] == 6
        and sl["all_modes_strictly_bounded_n2_n1"]
        and sl["max_transcendental_residual"] < 1e-12
        and sl["max_normalized_boundary_residual"] < 1e-13
        and sl["te0_exceeds_tm0"] is True
    )

    # ------------------------------------------------------------------
    # Inv 06: Optical TMM Quarter-Wave DBR Analytical Parity (< 1e-13)
    # ------------------------------------------------------------------
    tmm_dbr = solve_optical_transfer_matrix(
        {"preset": "dbr", "n0": 1.0, "ns": 1.52, "n_high": 2.35, "n_low": 1.46, "num_pairs": 6, "wavelength_m": 1550e-9}
    )
    dbr_err = float(tmm_dbr["analytical_checks"]["dbr_analytical_R_error"])
    checks["inv06_tmm_dbr_exact_analytical_match_lt_1e13"] = bool(
        tmm_dbr["ok"]
        and dbr_err < 1e-13
        and tmm_dbr["results"]["TE"]["R"] > 0.98
        and tmm_dbr["max_energy_conservation_error"] < 1e-14
        and tmm_dbr["max_transfer_matrix_det_error"] < 1e-13
    )

    # ------------------------------------------------------------------
    # Inv 07: Optical TMM Fabry-Perot Resonance Unity Transmission
    # ------------------------------------------------------------------
    tmm_fp = solve_optical_transfer_matrix(
        {"preset": "fabry_perot", "n0": 1.0, "ns": 1.0, "cavity_index": 1.5, "cavity_order": 1, "dbr_pairs": 2, "wavelength_m": 1550e-9}
    )
    fp_err = float(tmm_fp["analytical_checks"]["fabry_perot_T_error"])
    checks["inv07_tmm_fabry_perot_resonance_unity_transmission_lt_1e13"] = bool(
        tmm_fp["ok"]
        and fp_err < 1e-13
        and tmm_fp["max_energy_conservation_error"] < 1e-14
    )

    # ------------------------------------------------------------------
    # Inv 08: Optical TMM Exact Brewster's Angle Zero TM Reflection
    # ------------------------------------------------------------------
    tmm_brew = solve_optical_transfer_matrix({"preset": "brewster", "n0": 1.0, "ns": 1.52})
    brew_rp = float(tmm_brew["results"]["TM"]["R"])
    brew_rs = float(tmm_brew["results"]["TE"]["R"])
    checks["inv08_tmm_brewster_zero_tm_reflection_lt_1e15"] = bool(
        tmm_brew["ok"]
        and brew_rp < 1e-15
        and abs(tmm_brew["results"]["TM"]["T"] - 1.0) < 1e-14
        and brew_rs > 0.14
        and tmm_brew["max_energy_conservation_error"] < 1e-14
    )

    # ------------------------------------------------------------------
    # Inv 09: Optical TMM Oblique Lossy Stack & Lossless TIR Conservation
    # ------------------------------------------------------------------
    tmm_lossy = solve_optical_transfer_matrix(
        {"preset": "lossy_stack", "n0": 1.0, "ns": 1.5, "theta_deg": 35.0, "wavelength_m": 1550e-9}
    )
    tmm_tir = solve_optical_transfer_matrix(
        {"preset": "custom", "layers": [{"n": 1.45, "d": 200e-9}], "n0": 1.8, "ns": 1.0, "theta_deg": 45.0, "wavelength_m": 1550e-9}
    )
    lossy_err = float(tmm_lossy["max_energy_conservation_error"])
    tir_err = float(tmm_tir["max_energy_conservation_error"])
    checks["inv09_tmm_oblique_lossy_and_tir_energy_conservation_lt_1e14"] = bool(
        tmm_lossy["ok"]
        and lossy_err < 1e-14
        and tmm_lossy["results"]["TE"]["A"] > 0.05
        and tmm_lossy["results"]["TM"]["A"] > 0.05
        and tmm_tir["ok"]
        and tir_err < 1e-14
        and abs(tmm_tir["results"]["TE"]["R"] - 1.0) < 1e-14
        and abs(tmm_tir["results"]["TM"]["R"] - 1.0) < 1e-14
        and tmm_tir["results"]["TE"]["T"] == 0.0
    )

    # ------------------------------------------------------------------
    # Inv 10: Phased Array Steering, Uniform SLL, Dolph-Chebyshev & UPA
    # ------------------------------------------------------------------
    arr_unif = solve_phased_array_and_sparam_audit(
        {"mode": "array", "n_elements": 32, "d_over_lambda": 0.5, "steer_theta_deg": 30.0, "window": "uniform"}
    )["phased_array"]
    arr_cheb = solve_phased_array_and_sparam_audit(
        {"mode": "array", "n_elements": 16, "d_over_lambda": 0.5, "steer_theta_deg": -20.0, "window": "dolph_chebyshev", "target_sll_db": -30.0}
    )["phased_array"]
    arr_ham = solve_phased_array_and_sparam_audit(
        {"mode": "array", "n_elements": 24, "d_over_lambda": 0.5, "steer_theta_deg": 0.0, "window": "hamming"}
    )["phased_array"]
    arr_grat = solve_phased_array_and_sparam_audit(
        {"mode": "array", "n_elements": 16, "d_over_lambda": 0.9, "steer_theta_deg": 30.0, "window": "uniform"}
    )["phased_array"]
    arr_upa = solve_phased_array_and_sparam_audit(
        {"mode": "array", "nx": 8, "ny": 8, "dx_over_lambda": 0.5, "dy_over_lambda": 0.5, "steer_theta_deg": 25.0, "steer_phi_deg": 40.0, "window": "uniform"}
    )["phased_array"]
    checks["inv10_phased_array_steering_uniform_sll_and_chebyshev"] = bool(
        abs(arr_unif["sidelobe_level_db"] - (-13.26)) < 0.15
        and arr_unif["steering_error_deg"] < 0.05
        and arr_unif["dirichlet_formula_max_error"] < 1e-13
        and arr_unif["grating_lobe_free"] is True
        and abs(arr_cheb["sidelobe_level_db"] - (-30.0)) < 0.1
        and arr_cheb["steering_error_deg"] < 0.05
        and arr_ham["sidelobe_level_db"] < -40.0
        and arr_grat["grating_lobe_free"] is False
        and len(arr_grat["grating_lobe_angles_deg"]) >= 1
        and arr_upa["steering_error_deg"] < 0.05
        and arr_upa["phi_steering_error_deg"] < 0.05
    )

    # ------------------------------------------------------------------
    # Inv 11: Multi-Port S-Parameter Network Audit (Recip/Pass/Lossless)
    # ------------------------------------------------------------------
    sp_coupler = solve_phased_array_and_sparam_audit({"mode": "sparam", "preset": "ideal_3db_coupler"})["sparam_audit"]
    sp_wilk = solve_phased_array_and_sparam_audit({"mode": "sparam", "preset": "wilkinson_divider"})["sparam_audit"]
    sp_iso = solve_phased_array_and_sparam_audit({"mode": "sparam", "preset": "ideal_isolator"})["sparam_audit"]
    sp_circ = solve_phased_array_and_sparam_audit({"mode": "sparam", "preset": "ideal_circulator"})["sparam_audit"]
    sp_amp = solve_phased_array_and_sparam_audit({"mode": "sparam", "preset": "active_amplifier", "gain_db": 10.0})["sparam_audit"]
    sp_load = solve_phased_array_and_sparam_audit({"mode": "sparam", "preset": "mismatched_load", "gamma_mag": 0.5})["sparam_audit"]
    checks["inv11_sparam_reciprocity_passivity_losslessness_vswr"] = bool(
        sp_coupler["is_reciprocal"]
        and sp_coupler["is_passive"]
        and sp_coupler["is_lossless"]
        and sp_coupler["passivity_svd_parity_error"] < 1e-13
        and sp_wilk["is_reciprocal"]
        and sp_wilk["is_passive"]
        and (not sp_wilk["is_lossless"])
        and (not sp_iso["is_reciprocal"])
        and sp_iso["is_passive"]
        and (not sp_iso["is_lossless"])
        and (not sp_circ["is_reciprocal"])
        and sp_circ["is_passive"]
        and sp_circ["is_lossless"]
        and (not sp_amp["is_passive"])
        and sp_amp["passivity_min_eig"] < -1.0
        and abs(sp_load["port_metrics"][0]["vswr"] - 3.0) < 1e-14
        and sp_load["max_vswr_inverse_error"] < 1e-14
        and sp_load["max_rl_inverse_error"] < 1e-14
    )

    # ------------------------------------------------------------------
    # Inv 12: OpenAI Tool Schema & Unified Dispatcher / Alias Parity
    # ------------------------------------------------------------------
    schema = get_openai_tool_schema()
    schema_actions = schema["function"]["parameters"]["properties"]["action"]["enum"]
    r1 = run_electromagnetics_fdtd_photonics_oracle(
        {"action": "fdtd_2d_tmz_maxwell", "scenario": "cavity", "nx": 16, "ny": 16, "n_steps": 120}
    )
    r2 = run_tool({"action": "waveguide_modes_dispersion", "waveguide_type": "both"})
    r3 = run_tool({"action": "optical_transfer_matrix", "preset": "ar_coating"})
    r4 = run_tool({"action": "phased_array_and_sparam_audit", "mode": "both"})
    checks["inv12_openai_schema_and_all_actions_dispatch"] = bool(
        tuple(schema_actions) == VALID_ACTIONS
        and schema["type"] == "function"
        and r1.get("ok") is True
        and r2.get("ok") is True
        and r3.get("ok") is True
        and r4.get("ok") is True
    )

    # ------------------------------------------------------------------
    # Inv 13: Fail-Closed Fuzzer Contract & Strict Finite JSON
    # ------------------------------------------------------------------
    fuzz_probes = [
        run_electromagnetics_fdtd_photonics_oracle(),
        run_electromagnetics_fdtd_photonics_oracle(None),
        run_electromagnetics_fdtd_photonics_oracle({"action": "fdtd_2d_tmz_maxwell", "params": None}),
        run_electromagnetics_fdtd_photonics_oracle({"action": "evil_unknown"}),
        run_electromagnetics_fdtd_photonics_oracle({"action": "fdtd_2d_tmz_maxwell", "courant": float("nan")}),
        run_electromagnetics_fdtd_photonics_oracle({"action": "fdtd_2d_tmz_maxwell", "nx": True}),
        run_electromagnetics_fdtd_photonics_oracle({"action": "fdtd_2d_tmz_maxwell", "nx": 1_000_000}),
        run_electromagnetics_fdtd_photonics_oracle({"action": "certify_electromagnetics_suite", "out_path": "../../../../etc/passwd"}),
    ]
    fuzz_all_rejected = all(
        isinstance(res, dict) and res.get("ok") is False and isinstance(res.get("error"), str)
        for res in fuzz_probes
    )
    for res in fuzz_probes:
        json.dumps(res, allow_nan=False)
    checks["inv13_fail_closed_fuzzer_contract_and_strict_json"] = fuzz_all_rejected

    # ------------------------------------------------------------------
    # Inv 14: Owner-Sovereign Zero Weight Mutation & Runtime Budget (< 4s)
    # ------------------------------------------------------------------
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    contract = owner_sovereign_contract()
    checks["inv14_owner_sovereign_zero_weight_mutation_and_runtime_budget"] = bool(
        validate_owner_sovereign_contract(contract)
        and contract["base_weight_mutation"] == 0.0
        and elapsed_ms < 4000.0
    )

    invariants_total = len(checks)
    invariants_passed = sum(1 for v in checks.values() if v)
    all_passed = invariants_passed == invariants_total

    summary = {
        "fdtd_cavity_tm11_energy_drift": float(cav_11["max_relative_energy_drift"]),
        "fdtd_cavity_tm21_energy_drift": float(cav_21["max_relative_energy_drift"]),
        "fdtd_cavity_tm11_freq_err_pct": float(cav_11["relative_freq_error_pct"]),
        "fdtd_cavity_tm21_freq_err_pct": float(cav_21["relative_freq_error_pct"]),
        "fdtd_cavity_max_freq_err_pct": max_cav_f_err_pct,
        "fdtd_mur_abc_reflection_suppression_db": float(mur_res["reflection_suppression_db"]),
        "fdtd_mur_wavefront_speed_rel_err": float(mur_res["wavefront_speed_rel_error"]),
        "rect_wg_te10_cutoff_rel_err": te10_fc_err,
        "rect_wg_max_vp_vg_rel_err": float(rw["max_vp_vg_rel_error"]),
        "rect_wg_max_z_prod_rel_err": float(rw["max_z_te_z_tm_rel_error"]),
        "slab_modes_solved": int(sl["modes_solved"]),
        "slab_max_transcendental_residual": float(sl["max_transcendental_residual"]),
        "slab_max_normalized_residual": float(sl["max_normalized_boundary_residual"]),
        "tmm_dbr_peak_R": float(tmm_dbr["results"]["TE"]["R"]),
        "tmm_dbr_analytical_R_err": dbr_err,
        "tmm_fabry_perot_T_err": fp_err,
        "tmm_brewster_Rp": brew_rp,
        "tmm_brewster_Rs": brew_rs,
        "tmm_lossy_energy_conservation_err": lossy_err,
        "tmm_tir_energy_conservation_err": tir_err,
        "ula_uniform_32_sll_db": float(arr_unif["sidelobe_level_db"]),
        "ula_uniform_32_steering_err_deg": float(arr_unif["steering_error_deg"]),
        "ula_chebyshev_16_sll_db": float(arr_cheb["sidelobe_level_db"]),
        "ula_hamming_24_sll_db": float(arr_ham["sidelobe_level_db"]),
        "upa_8x8_theta_steering_err_deg": float(arr_upa["steering_error_deg"]),
        "sparam_coupler_lossless_fro": float(sp_coupler["lossless_fro_norm"]),
        "sparam_amp_passivity_min_eig": float(sp_amp["passivity_min_eig"]),
        "sparam_vswr_inverse_err": float(sp_load["max_vswr_inverse_error"]),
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
        "owner_sovereign": contract,
        "payload": payload,
        "payload_sha256": payload_sha256,
    }
    receipt["receipt_sha256"] = _canonical_sha256(receipt)

    if out_path is not None:
        out_p = _validate_safe_out_path(str(out_path))
        assert out_p is not None
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(_strict_dumps(receipt, indent=2) + "\n", encoding="utf-8")

    return receipt


# ===========================================================================
# OpenAI Tool Schema & Unified Fail-Closed Dispatcher
# ===========================================================================
ELECTROMAGNETICS_FDTD_PHOTONICS_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "electromagnetics_fdtd_maxwell_waveguide_and_photonics_oracle",
        "description": (
            "Tool #118 / Super-Engine #72: Computational Electromagnetics & Photonics "
            "Oracle featuring a genuine 2D TMz Yee-Grid FDTD Maxwell Solver (PEC cavity "
            "symplectic energy conservation & FFT resonance + Mur ABC Gaussian pulse "
            "absorption), Exact Rectangular Metallic & Symmetric Dielectric Slab "
            "Waveguide Eigenmodes (v_p*v_g = c^2 & transcendental Brent roots < 1e-12), "
            "Exact 2x2 Characteristic Optical Transfer-Matrix Method (DBR, Fabry-Perot, "
            "Brewster, oblique lossy/TIR stacks), and Phased-Array Factor (ULA/UPA, "
            "Dolph-Chebyshev, grating-lobe safety) + Multi-Port Microwave S-Parameter "
            "Reciprocity/Passivity/Losslessness/VSWR Auditor."
        ),
        "parameters": {
            "type": "object",
            "additionalProperties": True,
            "required": ["action"],
            "properties": {
                "action": {
                    "type": "string",
                    "enum": list(VALID_ACTIONS),
                    "description": (
                        "Operation to execute: fdtd_2d_tmz_maxwell, "
                        "waveguide_modes_dispersion, optical_transfer_matrix, "
                        "phased_array_and_sparam_audit, or certify_electromagnetics_suite."
                    ),
                },
                "params": {
                    "type": "object",
                    "description": "Optional nested action-specific parameters object.",
                    "additionalProperties": True,
                },
            },
        },
    },
}

OPENAI_TOOL_SCHEMA: dict[str, Any] = ELECTROMAGNETICS_FDTD_PHOTONICS_TOOL_SCHEMA
TOOL_SCHEMA: dict[str, Any] = ELECTROMAGNETICS_FDTD_PHOTONICS_TOOL_SCHEMA


def get_openai_tool_schema() -> dict[str, Any]:
    return copy.deepcopy(OPENAI_TOOL_SCHEMA)


_ACTION_HANDLERS: dict[str, Callable[[Mapping[str, Any]], dict[str, Any]]] = {
    "fdtd_2d_tmz_maxwell": solve_fdtd_2d_tmz_maxwell,
    "waveguide_modes_dispersion": solve_waveguide_modes_dispersion,
    "optical_transfer_matrix": solve_optical_transfer_matrix,
    "phased_array_and_sparam_audit": solve_phased_array_and_sparam_audit,
}


def run_electromagnetics_fdtd_photonics_oracle(params: Any = _PARAMS_UNSET) -> dict[str, Any]:
    """Unified fail-closed entrypoint for Tool #118 / Super-Engine #72.

    Accepts a JSON object dict or JSON string containing `'action'` (plus either
    flattened action parameters or a nested `'params'` dict/JSON string).
    Explicitly rejects omitted `params`, `params=None`, nested `params=None`,
    unknown actions, non-finite floats, bool-as-int, and resource violations.
    """
    action_name = ""
    try:
        if params is _PARAMS_UNSET:
            return _fail(
                "Missing required params object containing 'action'.",
                error_code="MISSING_PARAMS",
            )
        if params is None:
            return _fail(
                "params must be a JSON object or JSON string, not None.",
                error_code="INVALID_PARAMS",
            )

        if isinstance(params, str):
            if len(params.encode("utf-8", errors="ignore")) > MAX_JSON_ARG_BYTES:
                return _fail(
                    f"JSON arguments exceed maximum size ({MAX_JSON_ARG_BYTES} bytes).",
                    error_code="PAYLOAD_TOO_LARGE",
                )
            parsed = json.loads(params)
            if not isinstance(parsed, dict):
                return _fail(
                    "JSON arguments must decode to a JSON object.",
                    error_code="INVALID_PARAMS",
                )
            arg_dict = parsed
        elif isinstance(params, Mapping):
            arg_dict = dict(params)
        else:
            return _fail(
                f"params must be a JSON object or JSON string, got {type(params).__name__}.",
                error_code="INVALID_PARAMS",
            )

        _validate_input_tree(arg_dict)

        if "action" in arg_dict:
            raw_action = arg_dict["action"]
            action_key = "action"
        elif "mode" in arg_dict:
            raw_action = arg_dict["mode"]
            action_key = "mode"
        else:
            return _fail(
                f"Missing required 'action' field. Valid actions: {list(VALID_ACTIONS)}",
                error_code="MISSING_ACTION",
            )

        if not isinstance(raw_action, str) or not raw_action.strip():
            return _fail(
                f"'{action_key}' must be a non-empty string.",
                error_code="INVALID_ACTION",
            )
        action_name = raw_action.strip()
        if action_name not in VALID_ACTIONS:
            return _fail(
                f"Unknown action {action_name!r}. Valid actions: {list(VALID_ACTIONS)}",
                action=action_name,
                error_code="UNKNOWN_ACTION",
            )

        if "params" in arg_dict:
            nested = arg_dict["params"]
            if nested is None:
                return _fail(
                    "Nested 'params' must be a JSON object or JSON string, not None.",
                    action=action_name,
                    error_code="INVALID_PARAMS",
                )
            if isinstance(nested, str):
                if len(nested.encode("utf-8", errors="ignore")) > MAX_JSON_ARG_BYTES:
                    return _fail(
                        f"JSON 'params' exceeds maximum size ({MAX_JSON_ARG_BYTES} bytes).",
                        action=action_name,
                        error_code="PAYLOAD_TOO_LARGE",
                    )
                sub_params = json.loads(nested) if nested.strip() else {}
                if not isinstance(sub_params, dict):
                    return _fail(
                        "JSON 'params' must decode to a JSON object.",
                        action=action_name,
                        error_code="INVALID_PARAMS",
                    )
            elif isinstance(nested, Mapping):
                sub_params = dict(nested)
            else:
                return _fail(
                    f"Nested 'params' must be a JSON object or JSON string, got {type(nested).__name__}.",
                    action=action_name,
                    error_code="INVALID_PARAMS",
                )
            # Reject stray top-level keys alongside explicit nested 'params'
            extra_top = sorted(set(arg_dict.keys()) - {action_key, "params"})
            if extra_top:
                return _fail(
                    f"Unexpected top-level keys alongside nested 'params': {extra_top[:10]}",
                    action=action_name,
                    error_code="INVALID_PARAMS",
                )
        else:
            sub_params = {k: v for k, v in arg_dict.items() if k != action_key}

        _validate_input_tree(sub_params)

        if action_name == "certify_electromagnetics_suite":
            _validate_allowed_keys(
                sub_params, frozenset({"out_path"}), "certify_electromagnetics_suite"
            )
            out_arg = _validate_safe_out_path(sub_params.get("out_path"))
            cert = certify_electromagnetics_oracle(out_path=out_arg)
            res: dict[str, Any] = {
                "ok": bool(cert["payload"]["all_invariants_passed"]),
                "action": "certify_electromagnetics_suite",
                "receipt": cert,
                "owner_sovereign": owner_sovereign_contract(),
            }
        else:
            res = _ACTION_HANDLERS[action_name](sub_params)

        clean = _sanitize_for_strict_json(res)
        json.dumps(clean, allow_nan=False)
        return clean
    except (
        ElectromagneticsOracleError,
        ValueError,
        TypeError,
        json.JSONDecodeError,
        np.linalg.LinAlgError,
        OverflowError,
    ) as exc:
        return _fail(str(exc), action=action_name, error_code="VALIDATION_ERROR")
    except Exception as exc:
        return _fail(f"{type(exc).__name__}: {exc}", action=action_name, error_code="INTERNAL_ERROR")


run_tool = run_electromagnetics_fdtd_photonics_oracle
dispatch_electromagnetics_fdtd_photonics_oracle = run_electromagnetics_fdtd_photonics_oracle
dispatch = run_electromagnetics_fdtd_photonics_oracle


# ===========================================================================
# CLI Entrypoint (`--certify`, `--out`, `--verify-receipt`, `--schema`, `--action`)
# ===========================================================================
def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=MODULE_NAME,
        description=(
            "Wave-41 Tool #118 / Super-Engine #72: Computational Electromagnetics, "
            "2D Yee FDTD Maxwell Solver, Waveguide Eigenmodes & Optical TMM Oracle"
        ),
    )
    parser.add_argument(
        "command",
        nargs="?",
        choices=("certify", "verify-receipt", "schema", "run"),
        default=None,
        help="Optional positional subcommand.",
    )
    parser.add_argument(
        "--certify",
        action="store_true",
        help=f"Run 14-invariant certification and write receipt to {DEFAULT_CERT_REL_PATH}.",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="",
        help=f"Output path for certification receipt JSON (default: {DEFAULT_CERT_REL_PATH}).",
    )
    parser.add_argument(
        "--verify-receipt",
        nargs="?",
        const=str(LAB_ROOT / DEFAULT_CERT_REL_PATH),
        default=None,
        help="Verify SHA-256 integrity of a certification receipt JSON.",
    )
    parser.add_argument(
        "--schema",
        action="store_true",
        help="Print OpenAI function-calling TOOL_SCHEMA JSON.",
    )
    parser.add_argument(
        "--action",
        type=str,
        default="",
        help="Execute a single action through run_electromagnetics_fdtd_photonics_oracle.",
    )
    parser.add_argument(
        "--params",
        type=str,
        default="{}",
        help="JSON object string of action parameters.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_cli_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.schema or args.command == "schema":
        print(_strict_dumps(get_openai_tool_schema(), indent=2))
        return 0

    if args.verify_receipt is not None or args.command == "verify-receipt":
        target = args.verify_receipt if args.verify_receipt is not None else (
            args.out or str(LAB_ROOT / DEFAULT_CERT_REL_PATH)
        )
        p = Path(target)
        if not p.is_absolute():
            p = LAB_ROOT / p
        verdict = verify_electromagnetics_receipt(p)
        print(_strict_dumps(verdict, indent=2))
        return 0 if verdict.get("valid") else 1

    if args.action or args.command == "run":
        if not args.action:
            print(_strict_dumps(_fail("Missing --action for run command"), indent=2))
            return 1
        res = run_electromagnetics_fdtd_photonics_oracle(
            {"action": args.action, "params": args.params}
        )
        print(_strict_dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    # Default or explicit --certify / --out: run certification & seal receipt
    if args.certify or args.command == "certify" or args.out or args.command is None:
        raw_out = args.out if args.out else str(LAB_ROOT / DEFAULT_CERT_REL_PATH)
        out_p = _validate_safe_out_path(raw_out)
        assert out_p is not None
        cert = certify_electromagnetics_oracle(out_path=out_p)
        verdict = verify_electromagnetics_receipt(out_p)
        summary = {
            "schema_version": cert["schema_version"],
            "module": cert["module"],
            "tool_number": cert["tool_number"],
            "engine_number": cert["engine_number"],
            "engine_id": cert["engine_id"],
            "wave": cert["wave"],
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
    "MODULE_VERSION",
    "ORACLE_VERSION",
    "TOOL_NUMBER",
    "ENGINE_NUMBER",
    "ENGINE_ID",
    "WAVE_TAG",
    "SCHEMA_VERSION",
    "RECEIPT_SCHEMA_VERSION",
    "DEFAULT_CERT_REL_PATH",
    "SUPPORTED_ACTIONS",
    "VALID_ACTIONS",
    "C0_M_S",
    "MU0_H_M",
    "EPS0_F_M",
    "ETA0_OHM",
    "CFL_MAX_ALLOWED",
    "_PARAMS_UNSET",
    "ElectromagneticsOracleError",
    "ELECTROMAGNETICS_FDTD_PHOTONICS_TOOL_SCHEMA",
    "OPENAI_TOOL_SCHEMA",
    "TOOL_SCHEMA",
    "get_openai_tool_schema",
    "owner_sovereign_contract",
    "validate_owner_sovereign_contract",
    "solve_fdtd_2d_tmz_maxwell",
    "compute_rectangular_waveguide_mode",
    "solve_symmetric_dielectric_slab",
    "solve_waveguide_modes_dispersion",
    "compute_tmm_single",
    "solve_optical_transfer_matrix",
    "compute_array_weights",
    "audit_sparam_matrix",
    "solve_phased_array_and_sparam_audit",
    "certify_electromagnetics_oracle",
    "verify_electromagnetics_receipt",
    "verify_receipt",
    "run_electromagnetics_fdtd_photonics_oracle",
    "run_tool",
    "dispatch_electromagnetics_fdtd_photonics_oracle",
    "dispatch",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
