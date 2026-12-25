#!/usr/bin/env python3
"""Wave-53F — Tool #160 / Super-Engine #114: Signal Processing Subspace DOA
(MUSIC, Root-MUSIC, TLS-ESPRIT, Cramér-Rao Bound), Orthogonal Wavelet QMF
Filterbank, Linear-Phase FIR (Kaiser & Parks-McClellan Remez), Spectral PSD
(Welch & Slepian DPSS Multitaper + Discrete Hilbert), and Kalman-RTS Smoother
Witness Oracle (`signal_processing_kalman_music_esprit_and_wavelet_oracle.py`).

Pure Python stdlib + NumPy ONLY (ZERO external dependencies, ZERO dynamic code
execution, ZERO unsafe deserialization, ZERO subprocess/network I/O, strict
finite RFC-8259 JSON via `json.dumps(..., allow_nan=False)` on EVERY return
path, Owner-Sovereign `base_weight_mutation == 0.0`, 0 DeepAudit findings).

Five Deep Deterministic Signal-Processing Subsystems + Independent Verifier:
  1. `music_esprit_doa_superresolution`:
     Uniform Linear Array (ULA) & 1D complex sinusoid covariance estimation
     (`R = (X X^H) / N`), forward-backward averaging (`0.5*(R + J R* J)`),
     optional spatial smoothing for coherent sources, Hermitian eigendecomposition
     signal/noise subspace separation + Wax-Kailath MDL & AIC source-count
     estimators, Spectral MUSIC with 1D peak refinement, Root-MUSIC with exact
     conjugate-reciprocal root pairing, LS-ESPRIT & TLS-ESPRIT rotational
     invariance extraction, and exact Stoica-Nehorai deterministic & stochastic
     Cramér-Rao Lower Bound (CRLB) covariance witness verifying sub-Rayleigh
     resolution (`Delta theta < lambda / (M d)`).

  2. `orthogonal_dwt_qmf_filterbank`:
     Exact Fejér-Riesz minimum-phase spectral factorization with Newton root
     polishing for Haar (`db1`), Daubechies D4 (`db2`), D6 (`db3`), and D8
     (`db4`) orthonormal quadrature-mirror filters (`g_k = (-1)^k h_{L-1-k}`),
     certifying double-shift self/cross orthogonality, vanishing moments
     `sum_k k^p g_k = 0` (`p = 0 .. L/2 - 1`), QMF frequency power
     complementarity `|H|^2 + |G|^2 = 2`, multi-level periodic & symmetric
     DWT/IDWT, exact Parseval energy conservation (`< 1e-12`), and perfect
     reconstruction (`||x - IDWT(DWT(x))||_inf < 1e-12`).

  3. `design_linear_phase_fir`:
     Exact Kaiser-window (exact modified Bessel I_0 series) and Remez /
     Parks-McClellan Equiripple (log-stabilized barycentric Chebyshev
     alternation / exchange algorithm) Type-I & Type-II linear-phase FIR
     design (lowpass, highpass, bandpass, bandstop, multiband), certifying
     exact symmetry `h[n] = h[N-1-n]`, exact constant group delay
     `tau_g(omega) = (N-1)/2`, independent passband/stopband ripple bounds
     `delta_p, delta_s`, and Chebyshev Alternation Theorem extrema witness.

  4. `spectral_psd_and_hilbert_analytic`:
     Welch overlapping-window PSD (Hann, Hamming, Blackman, rectangular) and
     Thomson/Slepian DPSS multitaper via symmetric tridiagonal eigensolver +
     exact Toeplitz-FFT Dirichlet concentration eigenvalues, verifying Parseval
     total power conservation (`< 1e-12`), plus Marple FFT discrete Hilbert
     analytic signal `z[n] = x[n] + j x_hat[n]` certifying real-part
     preservation, exact quadrature orthogonality `<x, x_hat> = 0`, analytic
     energy identity, and instantaneous AM envelope / FM frequency recovery.

  5. `kalman_rts_signal_smoother`:
     Discrete-time Kalman filter with Joseph-form covariance update and
     Rauch-Tung-Striebel (RTS) backward fixed-interval smoother certifying
     strict symmetry, PSD preservation, covariance reduction
     `P_{k|N} <= P_{k|k} <= P_{k|k-1}`, innovation NIS consistency, and
     denoising RMSE improvement.

  6. `verify_signal_processing_witness`:
     Independent machine-checked witness verifier checking canonical SHA-256
     integrity (constant-time `hmac.compare_digest`) AND re-verifying every
     mathematical identity directly from raw arrays (rejecting both tampered
     digests and forged math).

Standard Oracle & Fuzzer Interface:
  - `TOOL_NAME = "signal_processing_kalman_music_esprit_and_wavelet_oracle"`
  - `TOOL_NUMBER = 160`, `ENGINE_NUMBER = 114`
  - `SIGNAL_PROCESSING_MUSIC_WAVELET_ORACLE_SCHEMA`
  - `dispatch_signal_processing_kalman_music_esprit_and_wavelet_oracle(action, payload)`
  - `dispatch_signal_processing_music_wavelet_oracle(action, payload)`
  - CLI (`--certify`, `--out`, `--verify-receipt`, `--schema`, `--action`, `--params`, `--demo`)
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
from typing import Any, Mapping, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Module Metadata, Contracts & Fail-Closed Resource Caps
# ---------------------------------------------------------------------------

TOOL_NAME = "signal_processing_kalman_music_esprit_and_wavelet_oracle"
MODULE_NAME = TOOL_NAME
ORACLE_NAME = TOOL_NAME
MODULE_VERSION = "1.0.0"
ORACLE_VERSION = MODULE_VERSION
WAVE_TAG = "Wave-53F"
TOOL_NUMBER = 160
ENGINE_NUMBER = 114
SUPER_ENGINE_NUMBER = 114
ENGINE_ID = "super_engine_114"

SCHEMA_VERSION = "exocore.signal_processing_music_wavelet_oracle.v1"
WITNESS_SCHEMA_VERSION = "exocore.signal_processing_music_wavelet_witness.v1"
RECEIPT_SCHEMA_VERSION = "exocore.signal_processing_music_wavelet_oracle_cert.v1"

LAB_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CERT_REL_PATH = Path("audits") / "signal_processing_music_wavelet_oracle_cert.json"
DEFAULT_SEED = 202653160

VALID_ACTIONS: tuple[str, ...] = (
    "music_esprit_doa_superresolution",
    "orthogonal_dwt_qmf_filterbank",
    "design_linear_phase_fir",
    "spectral_psd_and_hilbert_analytic",
    "kalman_rts_signal_smoother",
    "verify_signal_processing_witness",
    "certify_signal_processing_music_wavelet_suite",
)
SUPPORTED_ACTIONS: tuple[str, ...] = VALID_ACTIONS

# Strict global security & resource caps enforced BEFORE heavy allocations
MAX_JSON_ARG_BYTES = 524_288
MAX_SENSORS = 64
MAX_SNAPSHOTS = 4096
MAX_SIGNAL_LEN = 16384
MAX_DPSS_LEN = 1024
MAX_DPSS_TAPERS = 32
MAX_FIR_TAPS = 255
MAX_FIR_BANDS = 8
MAX_DWT_LEVELS = 12
MAX_KALMAN_STEPS = 1000
MAX_KALMAN_DIM = 16
MAX_MUSIC_GRID = 8192

OWNER_SOVEREIGN_CONTRACT: dict[str, Any] = {
    "owner_sovereign_mode": True,
    "base_weight_mutation": 0.0,
    "can_refuse": False,
    "can_override_owner": False,
    "hard_overrides_disabled": True,
    "hard_override_triggered": False,
    "dynamic_code_exec_disabled": True,
    "network_io_disabled": True,
    "read_only_telemetry": True,
    "strict_finite_json": True,
}

_PARAMS_UNSET: Any = object()
_DEFAULT_CERT_CACHE: dict[str, Any] | None = None

WAVELET_ALIASES: dict[str, str] = {
    "haar": "haar",
    "db1": "haar",
    "d2": "haar",
    "db2": "db2",
    "d4": "db2",
    "daubechies4": "db2",
    "db3": "db3",
    "d6": "db3",
    "daubechies6": "db3",
    "db4": "db4",
    "d8": "db4",
    "daubechies8": "db4",
}

WAVELET_VANISHING_MOMENTS: dict[str, int] = {
    "haar": 1,
    "db2": 2,
    "db3": 3,
    "db4": 4,
}


class SignalProcessingOracleError(ValueError):
    """Structured fail-closed domain/validation error for Tool #160."""


def owner_sovereign_contract() -> dict[str, Any]:
    return copy.deepcopy(OWNER_SOVEREIGN_CONTRACT)


def validate_owner_sovereign_contract(contract: Mapping[str, Any]) -> bool:
    if not isinstance(contract, Mapping):
        return False
    for k, expected in OWNER_SOVEREIGN_CONTRACT.items():
        if contract.get(k) != expected:
            return False
    return True


# ---------------------------------------------------------------------------
# Strict Validation, Canonical Hashing & Finite RFC-8259 JSON Helpers
# ---------------------------------------------------------------------------


def _canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _sha256_canonical(obj: Any) -> str:
    return hashlib.sha256(_canonical_json_bytes(obj)).hexdigest()


def _strict_dumps(obj: Any, *, indent: int | None = None) -> str:
    return json.dumps(obj, sort_keys=True, indent=indent, allow_nan=False)


def _sanitize_for_strict_json(obj: Any) -> Any:
    """Recursively convert NumPy types to pure Python and reject NaN/Inf."""
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        if not math.isfinite(v):
            raise SignalProcessingOracleError(f"Non-finite floating-point value encountered: {v!r}.")
        return 0.0 if v == 0.0 else v
    if isinstance(obj, (complex, np.complexfloating)):
        re = float(obj.real)
        im = float(obj.imag)
        if not (math.isfinite(re) and math.isfinite(im)):
            raise SignalProcessingOracleError(f"Non-finite complex value encountered: {obj!r}.")
        return {"real": 0.0 if re == 0.0 else re, "imag": 0.0 if im == 0.0 else im}
    if isinstance(obj, str):
        return obj
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.ndarray):
        return [_sanitize_for_strict_json(x) for x in obj.tolist()]
    if isinstance(obj, Mapping):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            if not isinstance(k, str):
                raise SignalProcessingOracleError(f"JSON object key must be str, got {type(k).__name__}.")
            out[k] = _sanitize_for_strict_json(v)
        return out
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_strict_json(x) for x in obj]
    raise SignalProcessingOracleError(f"Unsupported non-JSON type: {type(obj).__name__}.")


def _error_response(
    message: str,
    *,
    action: str = "",
    code: str = "VALIDATION_ERROR",
) -> dict[str, Any]:
    return {
        "ok": False,
        "error": str(message),
        "error_code": str(code),
        "action": str(action),
        "tool_name": TOOL_NAME,
        "schema_version": SCHEMA_VERSION,
        "owner_sovereign": owner_sovereign_contract(),
    }


def _check_allowed_keys(params: Mapping[str, Any], allowed: set[str], context: str) -> None:
    unknown = sorted(set(params.keys()) - allowed)
    if unknown:
        raise SignalProcessingOracleError(
            f"Unknown parameter(s) for {context}: {', '.join(unknown)}."
        )


def _as_bool(val: Any, name: str) -> bool:
    if isinstance(val, bool):
        return val
    raise SignalProcessingOracleError(f"Parameter '{name}' must be a bool (got {type(val).__name__}).")


def _as_int_range(val: Any, lo: int, hi: int, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        raise SignalProcessingOracleError(f"Parameter '{name}' must be an integer (got {type(val).__name__}).")
    iv = int(val)
    if iv < lo or iv > hi:
        raise SignalProcessingOracleError(f"Parameter '{name}'={iv} out of allowed range [{lo}, {hi}].")
    return iv


def _as_float_range(
    val: Any,
    lo: float,
    hi: float,
    name: str,
    *,
    lo_strict: bool = False,
    hi_strict: bool = False,
) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float, np.integer, np.floating)):
        raise SignalProcessingOracleError(f"Parameter '{name}' must be a finite number (got {type(val).__name__}).")
    fv = float(val)
    if not math.isfinite(fv):
        raise SignalProcessingOracleError(f"Parameter '{name}' must be finite (got {val!r}).")
    if (fv <= lo if lo_strict else fv < lo) or (fv >= hi if hi_strict else fv > hi):
        lb = "(" if lo_strict else "["
        rb = ")" if hi_strict else "]"
        raise SignalProcessingOracleError(f"Parameter '{name}'={fv} out of allowed range {lb}{lo}, {hi}{rb}.")
    return fv


def _as_1d_real_array(
    raw: Any,
    name: str,
    *,
    min_len: int = 1,
    max_len: int = MAX_SIGNAL_LEN,
) -> np.ndarray:
    if isinstance(raw, (str, bytes, Mapping)) or raw is None:
        raise SignalProcessingOracleError(f"Parameter '{name}' must be a 1D sequence of finite real numbers.")
    if isinstance(raw, np.ndarray):
        if raw.ndim != 1:
            raise SignalProcessingOracleError(f"Parameter '{name}' must be 1D (got ndim={raw.ndim}).")
        if raw.dtype == np.bool_ or np.issubdtype(raw.dtype, np.complexfloating):
            raise SignalProcessingOracleError(f"Parameter '{name}' must contain real numbers.")
        if raw.size < min_len or raw.size > max_len:
            raise SignalProcessingOracleError(
                f"Parameter '{name}' length {raw.size} outside [{min_len}, {max_len}]."
            )
        arr = np.asarray(raw, dtype=np.float64)
    elif isinstance(raw, Sequence):
        if len(raw) < min_len or len(raw) > max_len:
            raise SignalProcessingOracleError(
                f"Parameter '{name}' length {len(raw)} outside [{min_len}, {max_len}]."
            )
        vals: list[float] = []
        for idx, item in enumerate(raw):
            if isinstance(item, bool) or not isinstance(item, (int, float, np.integer, np.floating)):
                raise SignalProcessingOracleError(
                    f"Parameter '{name}[{idx}]' must be a real number (got {type(item).__name__})."
                )
            fv = float(item)
            if not math.isfinite(fv):
                raise SignalProcessingOracleError(f"Parameter '{name}[{idx}]' must be finite (got {item!r}).")
            vals.append(fv)
        arr = np.asarray(vals, dtype=np.float64)
    else:
        raise SignalProcessingOracleError(f"Parameter '{name}' must be a 1D sequence of finite real numbers.")
    if not np.all(np.isfinite(arr)):
        raise SignalProcessingOracleError(f"Parameter '{name}' contains non-finite values.")
    return arr


def _as_2d_real_array(
    raw: Any,
    name: str,
    *,
    min_rows: int = 1,
    max_rows: int = MAX_SENSORS,
    min_cols: int = 1,
    max_cols: int = MAX_SNAPSHOTS,
) -> np.ndarray:
    if isinstance(raw, (str, bytes, Mapping)) or raw is None:
        raise SignalProcessingOracleError(f"Parameter '{name}' must be a 2D array of finite real numbers.")
    if isinstance(raw, np.ndarray):
        if raw.ndim != 2:
            raise SignalProcessingOracleError(f"Parameter '{name}' must be 2D (got ndim={raw.ndim}).")
        if raw.dtype == np.bool_ or np.issubdtype(raw.dtype, np.complexfloating):
            raise SignalProcessingOracleError(f"Parameter '{name}' must contain real numbers.")
        r, c = raw.shape
        if r < min_rows or r > max_rows or c < min_cols or c > max_cols:
            raise SignalProcessingOracleError(
                f"Parameter '{name}' shape {(r, c)} outside [{min_rows}..{max_rows}] x [{min_cols}..{max_cols}]."
            )
        arr = np.asarray(raw, dtype=np.float64)
    elif isinstance(raw, Sequence):
        r = len(raw)
        if r < min_rows or r > max_rows:
            raise SignalProcessingOracleError(
                f"Parameter '{name}' row count {r} outside [{min_rows}, {max_rows}]."
            )
        rows_out: list[list[float]] = []
        c_ref: int | None = None
        for i, row in enumerate(raw):
            if isinstance(row, (str, bytes, Mapping)) or not isinstance(row, Sequence):
                raise SignalProcessingOracleError(f"Parameter '{name}[{i}]' must be a sequence.")
            if c_ref is None:
                c_ref = len(row)
                if c_ref < min_cols or c_ref > max_cols:
                    raise SignalProcessingOracleError(
                        f"Parameter '{name}' col count {c_ref} outside [{min_cols}, {max_cols}]."
                    )
            elif len(row) != c_ref:
                raise SignalProcessingOracleError(f"Parameter '{name}' has ragged rows ({len(row)} != {c_ref}).")
            row_vals: list[float] = []
            for j, item in enumerate(row):
                if isinstance(item, bool) or not isinstance(item, (int, float, np.integer, np.floating)):
                    raise SignalProcessingOracleError(
                        f"Parameter '{name}[{i}][{j}]' must be a real number (got {type(item).__name__})."
                    )
                fv = float(item)
                if not math.isfinite(fv):
                    raise SignalProcessingOracleError(f"Parameter '{name}[{i}][{j}]' is non-finite.")
                row_vals.append(fv)
            rows_out.append(row_vals)
        arr = np.asarray(rows_out, dtype=np.float64)
    else:
        raise SignalProcessingOracleError(f"Parameter '{name}' must be a 2D array of finite real numbers.")
    if not np.all(np.isfinite(arr)):
        raise SignalProcessingOracleError(f"Parameter '{name}' contains non-finite values.")
    return arr


def _validate_safe_out_path(raw_out: Any) -> Path | None:
    if raw_out is None:
        return None
    if not isinstance(raw_out, (str, Path)):
        raise SignalProcessingOracleError("out_path must be a string or Path.")
    s = str(raw_out).strip()
    if not s or "\x00" in s:
        raise SignalProcessingOracleError("out_path must be a non-empty valid path.")
    p = Path(s)
    if not p.is_absolute():
        p = LAB_ROOT / p
    resolved = p.resolve()
    lab_resolved = LAB_ROOT.resolve()
    allowed_roots = (lab_resolved, Path.cwd().resolve())
    if not any(resolved == r or r in resolved.parents for r in allowed_roots):
        raise SignalProcessingOracleError(
            f"Refusing out_path outside lab workspace: {resolved}."
        )
    if resolved.suffix.lower() != ".json":
        raise SignalProcessingOracleError("out_path must have a .json extension.")
    return resolved


def _make_signed_witness(witness_type: str, data: dict[str, Any]) -> dict[str, Any]:
    clean_data = _sanitize_for_strict_json(data)
    body = {
        "schema_version": WITNESS_SCHEMA_VERSION,
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "witness_type": witness_type,
        "data": clean_data,
    }
    digest = _sha256_canonical(body)
    return {
        **body,
        "witness_sha256": digest,
        "sha256": digest,
    }


# ---------------------------------------------------------------------------
# Subsystem 1: Subspace Spectral & DOA Super-Resolution (MUSIC, ESPRIT, CRLB)
# ---------------------------------------------------------------------------


def _ula_steering_matrix(
    num_sensors: int,
    angles_rad: np.ndarray,
    d_over_lambda: float,
) -> np.ndarray:
    """ULA manifold matrix A[m, k] = exp(-j * 2*pi * (d/lambda) * m * sin(theta_k))."""
    m = np.arange(num_sensors, dtype=np.float64)[:, None]
    omega = 2.0 * math.pi * d_over_lambda * np.sin(angles_rad)[None, :]
    return np.exp(-1j * m * omega)


def _ula_steering_derivative(
    num_sensors: int,
    angles_rad: np.ndarray,
    d_over_lambda: float,
) -> np.ndarray:
    """Derivative dA/dtheta[m, k] = -j * 2*pi*(d/lambda)*m*cos(theta_k) * A[m, k]."""
    m = np.arange(num_sensors, dtype=np.float64)[:, None]
    A = _ula_steering_matrix(num_sensors, angles_rad, d_over_lambda)
    factor = -1j * 2.0 * math.pi * d_over_lambda * m * np.cos(angles_rad)[None, :]
    return factor * A


def _harmonic_steering_matrix(num_sensors: int, omegas: np.ndarray) -> np.ndarray:
    """Harmonic steering matrix A[m, k] = exp(-j * m * omega_k)."""
    m = np.arange(num_sensors, dtype=np.float64)[:, None]
    return np.exp(-1j * m * omegas[None, :])


def _harmonic_steering_derivative(num_sensors: int, omegas: np.ndarray) -> np.ndarray:
    m = np.arange(num_sensors, dtype=np.float64)[:, None]
    return (-1j * m) * _harmonic_steering_matrix(num_sensors, omegas)


def _forward_backward_covariance(R: np.ndarray) -> np.ndarray:
    """Centro-Hermitian forward-backward averaging R_fb = 0.5 * (R + J R* J)."""
    R_fb = 0.5 * (R + np.conj(R[::-1, ::-1]))
    return 0.5 * (R_fb + R_fb.conj().T)


def _spatial_smoothing_covariance(
    R_full: np.ndarray,
    subarray_size: int,
    forward_backward: bool = True,
) -> np.ndarray:
    """Spatial smoothing over overlapping subarrays of size L <= M."""
    M = R_full.shape[0]
    L = subarray_size
    K = M - L + 1
    R_ss = np.zeros((L, L), dtype=np.complex128)
    for k in range(K):
        R_ss += R_full[k : k + L, k : k + L]
    R_ss /= float(K)
    R_ss = 0.5 * (R_ss + R_ss.conj().T)
    if forward_backward:
        R_ss = _forward_backward_covariance(R_ss)
    return R_ss


def _wax_kailath_mdl_aic(eigenvalues_desc: np.ndarray, num_snapshots: int) -> dict[str, Any]:
    """Wax-Kailath (1985) MDL and AIC source-count estimators from descending eigenvalues."""
    M = len(eigenvalues_desc)
    eigs = np.maximum(np.asarray(eigenvalues_desc, dtype=np.float64), 1e-15)
    N_eff = max(int(num_snapshots), 1)
    mdl_vals: list[float] = []
    aic_vals: list[float] = []
    for k in range(M):
        tail = eigs[k:]
        q = M - k
        arith = float(np.mean(tail))
        geom = float(np.exp(np.mean(np.log(tail))))
        ratio = max(min(geom / max(arith, 1e-15), 1.0), 1e-300)
        neg_ll = -float(N_eff) * float(q) * math.log(ratio)
        dof = k * (2 * M - k)
        aic = 2.0 * neg_ll + 2.0 * float(dof)
        mdl = neg_ll + 0.5 * float(dof) * math.log(float(N_eff))
        aic_vals.append(aic)
        mdl_vals.append(mdl)
    p_mdl = int(np.argmin(mdl_vals))
    p_aic = int(np.argmin(aic_vals))
    return {
        "p_mdl": p_mdl,
        "p_aic": p_aic,
        "mdl_scores": mdl_vals,
        "aic_scores": aic_vals,
    }


def _pair_conjugate_reciprocal_roots(roots: np.ndarray) -> list[complex]:
    """Pair 2*(M-1) conjugate-reciprocal roots {r, 1/r*} into M-1 representatives (|z| <= 1)."""
    n = len(roots)
    used = [False] * n
    reps: list[complex] = []
    # Sort by |1 - |z|| ascending so near-unit-circle roots pair cleanly first
    order = sorted(range(n), key=lambda i: abs(1.0 - abs(roots[i])))
    for i in order:
        if used[i]:
            continue
        r_i = complex(roots[i])
        used[i] = True
        if abs(r_i) < 1e-12:
            reps.append(r_i)
            continue
        target = 1.0 / np.conj(r_i)
        best_j = -1
        best_dist = float("inf")
        for j in range(n):
            if not used[j]:
                d = abs(complex(roots[j]) - target)
                if d < best_dist:
                    best_dist = d
                    best_j = j
        if best_j >= 0:
            used[best_j] = True
            r_j = complex(roots[best_j])
            # Pick the one inside or closer to interior of unit circle, averaging angle if both on circle
            if abs(abs(r_i) - 1.0) < 1e-6 and abs(abs(r_j) - 1.0) < 1e-6:
                ang = float(np.angle(r_i + r_j)) if abs(r_i + r_j) > 1e-12 else float(np.angle(r_i))
                reps.append(complex(math.cos(ang), math.sin(ang)))
            elif abs(r_i) <= abs(r_j):
                reps.append(r_i)
            else:
                reps.append(r_j)
        else:
            reps.append(r_i)
    return reps


def _root_music_omegas(U_n: np.ndarray, num_sources: int) -> tuple[np.ndarray, list[dict[str, float]]]:
    """Exact Root-MUSIC extracting normalized electrical angles omega_k in (-pi, pi]."""
    M = U_n.shape[0]
    P_n = U_n @ U_n.conj().T
    # C_l = sum_{n - m = l} P_n[m, n] = trace(P_n, offset=l)
    # Q(z) = sum_{l=-(M-1)}^{M-1} C_l z^{l + M - 1}
    # np.roots expects descending powers: l = +(M-1) down to -(M-1)
    coeffs = np.array(
        [np.trace(P_n, offset=offset) for offset in range(M - 1, -M, -1)],
        dtype=np.complex128,
    )
    # Trim any leading numerical zeros
    nz = np.where(np.abs(coeffs) > 1e-15)[0]
    if len(nz) == 0:
        raise SignalProcessingOracleError("Root-MUSIC polynomial is identically zero.")
    coeffs = coeffs[nz[0] :]
    all_roots = np.roots(coeffs)
    if len(all_roots) < num_sources:
        raise SignalProcessingOracleError("Root-MUSIC polynomial has fewer roots than num_sources.")

    reps = _pair_conjugate_reciprocal_roots(all_roots)
    # Score every representative by distance to unit circle AND actual noise-subspace projection
    scored: list[tuple[float, float, complex, float]] = []
    m_vec = np.arange(M, dtype=np.float64)
    for r in reps:
        omega = float(-np.angle(r))
        a = np.exp(-1j * m_vec * omega)
        null_proj = float(np.real(np.vdot(a, P_n @ a)))
        dist = abs(1.0 - abs(r))
        scored.append((dist, null_proj, r, omega))

    scored.sort(key=lambda item: (item[0] + 0.1 * item[1], item[1]))
    chosen = scored[:num_sources]
    omegas = np.sort(np.array([c[3] for c in chosen], dtype=np.float64))
    root_info = [
        {
            "real": float(c[2].real),
            "imag": float(c[2].imag),
            "radius": float(abs(c[2])),
            "dist_unit_circle": float(c[0]),
            "omega_rad": float(c[3]),
            "noise_projection": float(c[1]),
        }
        for c in sorted(chosen, key=lambda item: item[3])
    ]
    return omegas, root_info


def _refine_1d_min_golden(
    fn,
    a: float,
    b: float,
    *,
    tol: float = 1e-11,
    max_iter: int = 80,
) -> tuple[float, float]:
    """Golden-section minimization on [a, b] (exact, derivative-free, guaranteed convergence)."""
    invphi = (math.sqrt(5.0) - 1.0) / 2.0
    invphi2 = (3.0 - math.sqrt(5.0)) / 2.0
    h = b - a
    if h <= tol:
        mid = 0.5 * (a + b)
        return mid, float(fn(mid))
    c = a + invphi2 * h
    d = a + invphi * h
    fc = float(fn(c))
    fd = float(fn(d))
    for _ in range(max_iter):
        if h <= tol:
            break
        if fc < fd:
            b = d
            d = c
            fd = fc
            h = invphi * h
            c = a + invphi2 * h
            fc = float(fn(c))
        else:
            a = c
            c = d
            fc = fd
            h = invphi * h
            d = a + invphi * h
            fd = float(fn(d))
    if fc < fd:
        return c, fc
    return d, fd


def _spectral_music_peaks(
    U_n: np.ndarray,
    num_sources: int,
    *,
    mode: str,
    d_over_lambda: float,
    grid_points: int = 1801,
) -> dict[str, Any]:
    """Spectral MUSIC pseudospectrum evaluation + golden-section sub-grid peak refinement."""
    M = U_n.shape[0]
    P_n = U_n @ U_n.conj().T
    m_vec = np.arange(M, dtype=np.float64)

    if mode == "ula_doa":
        grid_deg = np.linspace(-89.5, 89.5, grid_points)
        grid_rad = np.deg2rad(grid_deg)
        A_grid = _ula_steering_matrix(M, grid_rad, d_over_lambda)
        denom = np.real(np.sum(np.conj(A_grid) * (P_n @ A_grid), axis=0))
        denom = np.maximum(denom, 1e-30)
        pseudo = 1.0 / denom

        def obj_deg(deg_val: float) -> float:
            om = 2.0 * math.pi * d_over_lambda * math.sin(math.radians(deg_val))
            a = np.exp(-1j * m_vec * om)
            return float(np.real(np.vdot(a, P_n @ a)))

        peak_idxs = [
            i for i in range(1, grid_points - 1)
            if pseudo[i] >= pseudo[i - 1] and pseudo[i] >= pseudo[i + 1]
        ]
        peak_idxs.sort(key=lambda i: float(pseudo[i]), reverse=True)
        selected_idxs = peak_idxs[:num_sources]
        refined_vals: list[float] = []
        refined_db: list[float] = []
        for idx in selected_idxs:
            lo = float(grid_deg[max(idx - 1, 0)])
            hi = float(grid_deg[min(idx + 1, grid_points - 1)])
            best_deg, best_den = _refine_1d_min_golden(obj_deg, lo, hi, tol=1e-10)
            refined_vals.append(best_deg)
            refined_db.append(10.0 * math.log10(1.0 / max(best_den, 1e-30)))
        pairs = sorted(zip(refined_vals, refined_db), key=lambda t: t[0])
        return {
            "estimated_angles_deg": [p[0] for p in pairs],
            "peak_pseudospectrum_db": [p[1] for p in pairs],
            "grid_points": grid_points,
            "peaks_found": len(pairs),
        }

    # Complex sinusoid harmonic frequency mode: omega in (-pi, pi)
    grid_om = np.linspace(-math.pi + 1e-4, math.pi - 1e-4, grid_points)
    A_grid = _harmonic_steering_matrix(M, grid_om)
    denom = np.real(np.sum(np.conj(A_grid) * (P_n @ A_grid), axis=0))
    denom = np.maximum(denom, 1e-30)
    pseudo = 1.0 / denom

    def obj_om(om_val: float) -> float:
        a = np.exp(-1j * m_vec * om_val)
        return float(np.real(np.vdot(a, P_n @ a)))

    peak_idxs = [
        i for i in range(1, grid_points - 1)
        if pseudo[i] >= pseudo[i - 1] and pseudo[i] >= pseudo[i + 1]
    ]
    peak_idxs.sort(key=lambda i: float(pseudo[i]), reverse=True)
    selected_idxs = peak_idxs[:num_sources]
    refined_om: list[float] = []
    refined_db = []
    for idx in selected_idxs:
        lo = float(grid_om[max(idx - 1, 0)])
        hi = float(grid_om[min(idx + 1, grid_points - 1)])
        best_om, best_den = _refine_1d_min_golden(obj_om, lo, hi, tol=1e-10)
        refined_om.append(best_om)
        refined_db.append(10.0 * math.log10(1.0 / max(best_den, 1e-30)))
    pairs = sorted(zip(refined_om, refined_db), key=lambda t: t[0])
    return {
        "estimated_omegas_rad": [p[0] for p in pairs],
        "estimated_freqs_cycles_per_sample": [p[0] / (2.0 * math.pi) for p in pairs],
        "peak_pseudospectrum_db": [p[1] for p in pairs],
        "grid_points": grid_points,
        "peaks_found": len(pairs),
    }


def _tls_and_ls_esprit_omegas(U_s: np.ndarray) -> dict[str, Any]:
    """Exact TLS-ESPRIT (Roy-Kailath) and LS-ESPRIT rotational-invariance extraction."""
    M, p = U_s.shape
    if M <= p:
        raise SignalProcessingOracleError(f"ESPRIT requires M > p (got M={M}, p={p}).")
    U1 = U_s[:-1, :]
    U2 = U_s[1:, :]

    # LS-ESPRIT: Psi_ls = pinv(U1) @ U2
    Psi_ls = np.linalg.pinv(U1) @ U2
    eigs_ls = np.linalg.eigvals(Psi_ls)
    omegas_ls = np.sort(-np.angle(eigs_ls))
    ls_res = float(np.linalg.norm(U2 - U1 @ Psi_ls, ord="fro"))

    # TLS-ESPRIT: SVD of [U1, U2] in C^{(M-1) x 2p}
    C12 = np.hstack([U1, U2])
    _, _, Vh = np.linalg.svd(C12, full_matrices=True)
    V = Vh.conj().T
    V12 = V[:p, p:]
    V22 = V[p:, p:]
    if abs(np.linalg.det(V22)) > 1e-13:
        Psi_tls = -V12 @ np.linalg.inv(V22)
    else:
        Psi_tls = -V12 @ np.linalg.pinv(V22)
    eigs_tls = np.linalg.eigvals(Psi_tls)
    omegas_tls = np.sort(-np.angle(eigs_tls))
    tls_res = float(np.linalg.norm(U2 - U1 @ Psi_tls, ord="fro"))

    return {
        "omegas_tls": omegas_tls,
        "omegas_ls": omegas_ls,
        "eigenvalue_radii_tls": [float(abs(z)) for z in eigs_tls],
        "rotational_invariance_residual_tls": tls_res,
        "rotational_invariance_residual_ls": ls_res,
    }


def _omega_to_ula_angles_deg(omegas: np.ndarray, d_over_lambda: float) -> list[float]:
    sines = np.clip(omegas / (2.0 * math.pi * d_over_lambda), -1.0, 1.0)
    angles = np.rad2deg(np.arcsin(sines))
    return [float(x) for x in np.sort(angles)]


def _stoica_nehorai_crlb(
    *,
    num_sensors: int,
    num_snapshots: int,
    noise_variance: float,
    source_cov: np.ndarray,
    mode: str,
    params_rad: np.ndarray,
    d_over_lambda: float = 0.5,
) -> dict[str, Any]:
    """Exact Stoica-Nehorai (1989/1990) Deterministic and Stochastic CRLB covariance."""
    M = num_sensors
    N = num_snapshots
    sigma2 = max(float(noise_variance), 1e-15)
    P = 0.5 * (source_cov + source_cov.conj().T)

    if mode == "ula_doa":
        A = _ula_steering_matrix(M, params_rad, d_over_lambda)
        D = _ula_steering_derivative(M, params_rad, d_over_lambda)
    else:
        A = _harmonic_steering_matrix(M, params_rad)
        D = _harmonic_steering_derivative(M, params_rad)

    AhA = A.conj().T @ A
    proj_perp = np.eye(M, dtype=np.complex128) - A @ np.linalg.pinv(AhA) @ A.conj().T
    H = D.conj().T @ proj_perp @ D

    # Deterministic (conditional) Fisher Information Matrix:
    # F_det = (2 * N / sigma^2) * Re(H * P^T)
    F_det = (2.0 * float(N) / sigma2) * np.real(H * P.T)
    F_det = 0.5 * (F_det + F_det.T)
    eigs_F_det = np.linalg.eigvalsh(F_det)
    if float(np.min(eigs_F_det)) <= 1e-15:
        raise SignalProcessingOracleError(
            "Stoica-Nehorai Fisher Information Matrix is singular or non-positive-definite."
        )
    crlb_det = np.linalg.inv(F_det)
    crlb_det = 0.5 * (crlb_det + crlb_det.T)
    eigs_crlb_det = np.linalg.eigvalsh(crlb_det)

    # Stochastic (unconditional) Fisher Information Matrix:
    # R = A P A^H + sigma^2 I;  U = P A^H R^{-1} A P
    R_model = A @ P @ A.conj().T + sigma2 * np.eye(M, dtype=np.complex128)
    R_model = 0.5 * (R_model + R_model.conj().T)
    U_stoch = P @ A.conj().T @ np.linalg.solve(R_model, A @ P)
    F_stoch = (2.0 * float(N) / sigma2) * np.real(H * U_stoch.T)
    F_stoch = 0.5 * (F_stoch + F_stoch.T)
    eigs_F_stoch = np.linalg.eigvalsh(F_stoch)
    crlb_stoch = np.linalg.inv(F_stoch) if float(np.min(eigs_F_stoch)) > 1e-15 else crlb_det.copy()
    crlb_stoch = 0.5 * (crlb_stoch + crlb_stoch.T)
    eigs_crlb_stoch = np.linalg.eigvalsh(crlb_stoch)

    diff_stoch_det = crlb_stoch - crlb_det
    diff_min_eig = float(np.min(np.linalg.eigvalsh(0.5 * (diff_stoch_det + diff_stoch_det.T))))

    std_det_rad = np.sqrt(np.maximum(np.diag(crlb_det), 0.0))
    std_stoch_rad = np.sqrt(np.maximum(np.diag(crlb_stoch), 0.0))
    out: dict[str, Any] = {
        "crlb_det_rad2": crlb_det.tolist(),
        "crlb_stoch_rad2": crlb_stoch.tolist(),
        "crlb_det_std_rad": std_det_rad.tolist(),
        "crlb_stoch_std_rad": std_stoch_rad.tolist(),
        "crlb_det_min_eig": float(np.min(eigs_crlb_det)),
        "crlb_stoch_min_eig": float(np.min(eigs_crlb_stoch)),
        "crlb_det_symmetry_err": float(np.max(np.abs(crlb_det - crlb_det.T))),
        "stoch_ge_det_min_eig": diff_min_eig,
        "crlb_det_is_pd": bool(float(np.min(eigs_crlb_det)) > 0.0),
        "crlb_stoch_is_pd": bool(float(np.min(eigs_crlb_stoch)) > 0.0),
    }
    if mode == "ula_doa":
        rad2deg = 180.0 / math.pi
        out["crlb_det_std_deg"] = (std_det_rad * rad2deg).tolist()
        out["crlb_stoch_std_deg"] = (std_stoch_rad * rad2deg).tolist()
    else:
        out["crlb_det_std_cycles_per_sample"] = (std_det_rad / (2.0 * math.pi)).tolist()
        out["crlb_stoch_std_cycles_per_sample"] = (std_stoch_rad / (2.0 * math.pi)).tolist()
    return out


def music_esprit_doa_superresolution(params: Mapping[str, Any]) -> dict[str, Any]:
    """Subsystem 1: ULA DOA & Complex Sinusoid MUSIC, Root-MUSIC, TLS-ESPRIT + CRLB."""
    allowed = {
        "mode",
        "num_sensors",
        "num_snapshots",
        "d_over_lambda",
        "angles_deg",
        "frequencies",
        "snrs_db",
        "num_sources",
        "forward_backward",
        "spatial_smoothing_subarray",
        "coherent_rho",
        "music_grid_points",
        "seed",
        "X_real",
        "X_imag",
        "signal_real",
        "signal_imag",
        "noise_variance",
    }
    _check_allowed_keys(params, allowed, "music_esprit_doa_superresolution")

    mode = str(params.get("mode", "ula_doa")).strip().lower()
    if mode not in ("ula_doa", "complex_sinusoid"):
        raise SignalProcessingOracleError(
            f"Unsupported mode {mode!r}; expected 'ula_doa' or 'complex_sinusoid'."
        )

    d_over_lambda = _as_float_range(params.get("d_over_lambda", 0.5), 0.05, 0.5, "d_over_lambda")
    forward_backward = _as_bool(params.get("forward_backward", True), "forward_backward")
    grid_points = _as_int_range(params.get("music_grid_points", 1801), 91, MAX_MUSIC_GRID, "music_grid_points")
    seed = _as_int_range(params.get("seed", DEFAULT_SEED), 0, (1 << 31) - 1, "seed")

    has_user_X = ("X_real" in params) or ("X_imag" in params)
    has_user_sig = ("signal_real" in params) or ("signal_imag" in params)
    if has_user_X and has_user_sig:
        raise SignalProcessingOracleError("Provide either X_real/X_imag or signal_real/signal_imag, not both.")

    true_angles_deg: list[float] | None = None
    true_freqs: list[float] | None = None
    true_source_cov: np.ndarray | None = None
    true_noise_var: float | None = None

    if has_user_X:
        if "X_real" not in params:
            raise SignalProcessingOracleError("X_real is required when passing snapshot matrices.")
        Xr = _as_2d_real_array(
            params["X_real"], "X_real", min_rows=2, max_rows=MAX_SENSORS, min_cols=2, max_cols=MAX_SNAPSHOTS
        )
        if "X_imag" in params:
            Xi = _as_2d_real_array(
                params["X_imag"], "X_imag", min_rows=2, max_rows=MAX_SENSORS, min_cols=2, max_cols=MAX_SNAPSHOTS
            )
            if Xi.shape != Xr.shape:
                raise SignalProcessingOracleError(f"X_imag shape {Xi.shape} != X_real shape {Xr.shape}.")
        else:
            Xi = np.zeros_like(Xr)
        X = Xr + 1j * Xi
        M_full, N_snap = X.shape
        if "num_sources" not in params:
            raise SignalProcessingOracleError("num_sources is required when supplying raw X_real/X_imag.")
        p = _as_int_range(params["num_sources"], 1, M_full - 1, "num_sources")
    elif has_user_sig:
        if mode != "complex_sinusoid":
            raise SignalProcessingOracleError("signal_real/signal_imag requires mode='complex_sinusoid'.")
        if "signal_real" not in params:
            raise SignalProcessingOracleError("signal_real is required.")
        sr = _as_1d_real_array(params["signal_real"], "signal_real", min_len=6, max_len=MAX_SNAPSHOTS)
        if "signal_imag" in params:
            si = _as_1d_real_array(params["signal_imag"], "signal_imag", min_len=6, max_len=MAX_SNAPSHOTS)
            if si.shape != sr.shape:
                raise SignalProcessingOracleError("signal_imag length must equal signal_real length.")
        else:
            si = np.zeros_like(sr)
        sig = sr + 1j * si
        L_sig = len(sig)
        M_full = _as_int_range(
            params.get("num_sensors", min(max(L_sig // 3, 6), 32)),
            3,
            min(MAX_SENSORS, L_sig - 2),
            "num_sensors",
        )
        N_snap = L_sig - M_full + 1
        # Hankel snapshot matrix: X[m, n] = sig[n + m]
        # Note: for x[n] = sum c_k exp(-j omega_k n), X[m, n] = sum c_k exp(-j omega_k n) exp(-j omega_k m)
        idx = np.arange(M_full)[:, None] + np.arange(N_snap)[None, :]
        X = sig[idx]
        if "num_sources" not in params:
            raise SignalProcessingOracleError("num_sources is required when supplying signal_real/signal_imag.")
        p = _as_int_range(params["num_sources"], 1, M_full - 1, "num_sources")
    else:
        # Synthetic deterministic ULA or complex sinusoid benchmark
        rng = np.random.default_rng(seed)
        M_full = _as_int_range(params.get("num_sensors", 10), 3, MAX_SENSORS, "num_sensors")
        N_snap = _as_int_range(params.get("num_snapshots", 400), 16, MAX_SNAPSHOTS, "num_snapshots")
        coherent_rho = _as_float_range(params.get("coherent_rho", 0.0), 0.0, 1.0, "coherent_rho")

        if mode == "ula_doa":
            raw_angles = params.get("angles_deg", [10.0, 14.0])
            ang_arr = _as_1d_real_array(raw_angles, "angles_deg", min_len=1, max_len=MAX_SENSORS - 1)
            if np.any(ang_arr <= -89.0) or np.any(ang_arr >= 89.0):
                raise SignalProcessingOracleError("angles_deg must lie strictly within (-89, 89) degrees.")
            p = len(ang_arr)
            if p >= M_full:
                raise SignalProcessingOracleError(
                    f"Number of sources p={p} must be strictly less than num_sensors M={M_full}."
                )
            if "num_sources" in params:
                p_req = _as_int_range(params["num_sources"], 1, M_full - 1, "num_sources")
                if p_req != p:
                    raise SignalProcessingOracleError(
                        f"num_sources ({p_req}) disagrees with len(angles_deg) ({p})."
                    )
            ang_sorted = np.sort(ang_arr)
            if len(ang_sorted) >= 2 and float(np.min(np.diff(ang_sorted))) < 1e-6:
                raise SignalProcessingOracleError(
                    "angles_deg must contain distinct source angles (separation >= 1e-6 deg)."
                )
            true_angles_deg = [float(x) for x in ang_sorted]
            A_true = _ula_steering_matrix(M_full, np.deg2rad(ang_sorted), d_over_lambda)
        else:
            raw_freqs = params.get("frequencies", [0.12, 0.145])
            freq_arr = _as_1d_real_array(raw_freqs, "frequencies", min_len=1, max_len=MAX_SENSORS - 1)
            if np.any(freq_arr <= -0.49) or np.any(freq_arr >= 0.49):
                raise SignalProcessingOracleError(
                    "frequencies (cycles/sample) must lie strictly within (-0.49, 0.49) (Nyquist < 0.5)."
                )
            p = len(freq_arr)
            if p >= M_full:
                raise SignalProcessingOracleError(
                    f"Number of sources p={p} must be strictly less than subspace dimension M={M_full}."
                )
            if "num_sources" in params:
                p_req = _as_int_range(params["num_sources"], 1, M_full - 1, "num_sources")
                if p_req != p:
                    raise SignalProcessingOracleError(
                        f"num_sources ({p_req}) disagrees with len(frequencies) ({p})."
                    )
            freq_sorted = np.sort(freq_arr)
            if len(freq_sorted) >= 2 and float(np.min(np.diff(freq_sorted))) < 1e-9:
                raise SignalProcessingOracleError(
                    "frequencies must contain distinct frequencies (separation >= 1e-9 cycles/sample)."
                )
            true_freqs = [float(x) for x in freq_sorted]
            # Use convention x[n] = sum c_k exp(-j 2*pi f_k n)
            A_true = _harmonic_steering_matrix(M_full, 2.0 * math.pi * freq_sorted)

        raw_snrs = params.get("snrs_db", [25.0] * p)
        if isinstance(raw_snrs, (int, float, np.integer, np.floating)) and not isinstance(raw_snrs, bool):
            snrs_arr = np.full(p, _as_float_range(raw_snrs, -20.0, 120.0, "snrs_db"), dtype=np.float64)
        else:
            snrs_arr = _as_1d_real_array(raw_snrs, "snrs_db", min_len=p, max_len=p)
            if np.any(snrs_arr < -20.0) or np.any(snrs_arr > 120.0):
                raise SignalProcessingOracleError("snrs_db entries must lie in [-20, 120] dB.")

        # Generate complex circular Gaussian source signals with unit noise variance = 1.0
        noise_var = _as_float_range(params.get("noise_variance", 1.0), 1e-12, 1e6, "noise_variance")
        true_noise_var = noise_var
        amps = np.sqrt(noise_var * (10.0 ** (snrs_arr / 10.0)))
        # Build source correlation matrix (identity if coherent_rho == 0, else correlated between 0 and 1)
        S_raw = (rng.standard_normal((p, N_snap)) + 1j * rng.standard_normal((p, N_snap))) / math.sqrt(2.0)
        if coherent_rho > 0.0 and p >= 2:
            # Make source 1 correlated with source 0 with correlation coherent_rho
            S_raw[1] = coherent_rho * S_raw[0] + math.sqrt(max(1.0 - coherent_rho * coherent_rho, 0.0)) * S_raw[1]
        S = amps[:, None] * S_raw
        true_source_cov = (S @ S.conj().T) / float(N_snap)
        W = math.sqrt(noise_var / 2.0) * (
            rng.standard_normal((M_full, N_snap)) + 1j * rng.standard_normal((M_full, N_snap))
        )
        X = A_true @ S + W

    # Compute sample covariance R = (X X^H) / N
    R_raw = (X @ X.conj().T) / float(N_snap)
    R_raw = 0.5 * (R_raw + R_raw.conj().T)

    # Optional spatial smoothing & forward-backward averaging
    subarray_param = params.get("spatial_smoothing_subarray", None)
    if subarray_param is not None:
        L_sub = _as_int_range(subarray_param, p + 1, M_full, "spatial_smoothing_subarray")
        R_eff = _spatial_smoothing_covariance(R_raw, L_sub, forward_backward=forward_backward)
        M_eff = L_sub
    else:
        R_eff = _forward_backward_covariance(R_raw) if forward_backward else R_raw
        M_eff = M_full

    if p >= M_eff:
        raise SignalProcessingOracleError(
            f"Number of sources p={p} must satisfy p < effective array size M_eff={M_eff}."
        )

    # Hermitian eigendecomposition
    hermitian_err = float(np.max(np.abs(R_eff - R_eff.conj().T)))
    eigvals_asc, eigvecs_asc = np.linalg.eigh(R_eff)
    order_desc = np.argsort(eigvals_asc)[::-1]
    eigvals = np.real(eigvals_asc[order_desc])
    eigvecs = eigvecs_asc[:, order_desc]

    U_s = eigvecs[:, :p]
    U_n = eigvecs[:, p:]

    # Exact subspace orthogonality & completeness checks
    ortho_cross = float(np.linalg.norm(U_s.conj().T @ U_n, ord="fro"))
    ortho_sig = float(np.linalg.norm(U_s.conj().T @ U_s - np.eye(p), ord="fro"))
    ortho_noise = float(np.linalg.norm(U_n.conj().T @ U_n - np.eye(M_eff - p), ord="fro"))
    completeness_err = float(
        np.linalg.norm(U_s @ U_s.conj().T + U_n @ U_n.conj().T - np.eye(M_eff), ord="fro")
    )

    # Source-count estimation (MDL / AIC)
    source_est = _wax_kailath_mdl_aic(eigvals, N_snap)
    sigma2_est = float(max(np.mean(np.maximum(eigvals[p:], 1e-15)), 1e-15))

    # Root-MUSIC, Spectral MUSIC, and TLS/LS-ESPRIT
    rm_omegas, rm_roots = _root_music_omegas(U_n, p)
    spec_music = _spectral_music_peaks(
        U_n, p, mode=mode, d_over_lambda=d_over_lambda, grid_points=grid_points
    )
    esprit = _tls_and_ls_esprit_omegas(U_s)

    # Map electrical angles to DOA (deg) or digital frequency (cycles/sample)
    if mode == "ula_doa":
        rm_est = _omega_to_ula_angles_deg(rm_omegas, d_over_lambda)
        tls_est = _omega_to_ula_angles_deg(esprit["omegas_tls"], d_over_lambda)
        ls_est = _omega_to_ula_angles_deg(esprit["omegas_ls"], d_over_lambda)
        spec_est = spec_music["estimated_angles_deg"]
        # Rayleigh beamwidth: lambda / (M * d) radians (and exact arcsin form)
        rayleigh_rad = 1.0 / (float(M_full) * d_over_lambda)
        rayleigh_deg = math.degrees(rayleigh_rad)
        rayleigh_arcsin_deg = (
            math.degrees(math.asin(min(rayleigh_rad, 1.0))) if rayleigh_rad <= 1.0 else 90.0
        )
        ref_angles_deg = true_angles_deg if true_angles_deg is not None else rm_est
        min_sep_deg = (
            float(min(ref_angles_deg[i + 1] - ref_angles_deg[i] for i in range(len(ref_angles_deg) - 1)))
            if len(ref_angles_deg) >= 2
            else float("inf")
        )
        is_sub_rayleigh = bool(len(ref_angles_deg) >= 2 and min_sep_deg < rayleigh_deg)

        # Estimate source covariance P_hat from full R_raw if not synthetically known
        A_ref_full = _ula_steering_matrix(M_full, np.deg2rad(np.asarray(ref_angles_deg)), d_over_lambda)
        if true_source_cov is not None and true_noise_var is not None:
            P_crlb = true_source_cov
            sig2_crlb = true_noise_var
        else:
            A_pinv = np.linalg.pinv(A_ref_full)
            P_crlb = A_pinv @ (R_raw - sigma2_est * np.eye(M_full)) @ A_pinv.conj().T
            P_crlb = 0.5 * (P_crlb + P_crlb.conj().T)
            evals_P, evecs_P = np.linalg.eigh(P_crlb)
            P_crlb = evecs_P @ np.diag(np.maximum(evals_P, 1e-12)) @ evecs_P.conj().T
            sig2_crlb = sigma2_est

        crlb = _stoica_nehorai_crlb(
            num_sensors=M_full,
            num_snapshots=N_snap,
            noise_variance=sig2_crlb,
            source_cov=P_crlb,
            mode="ula_doa",
            params_rad=np.deg2rad(np.asarray(ref_angles_deg, dtype=np.float64)),
            d_over_lambda=d_over_lambda,
        )

        errors: dict[str, Any] = {}
        if true_angles_deg is not None:
            t_arr = np.asarray(true_angles_deg, dtype=np.float64)
            errors["root_music_max_err_deg"] = float(np.max(np.abs(np.asarray(rm_est) - t_arr)))
            errors["tls_esprit_max_err_deg"] = float(np.max(np.abs(np.asarray(tls_est) - t_arr)))
            errors["ls_esprit_max_err_deg"] = float(np.max(np.abs(np.asarray(ls_est) - t_arr)))
            if len(spec_est) == p:
                errors["spectral_music_max_err_deg"] = float(np.max(np.abs(np.asarray(spec_est) - t_arr)))
            else:
                errors["spectral_music_max_err_deg"] = None

        # Noise projection at Root-MUSIC estimated steering vectors
        A_est_eff = _ula_steering_matrix(M_eff, np.deg2rad(np.asarray(rm_est)), d_over_lambda)
        music_null_projs = [
            float(np.real(np.vdot(A_est_eff[:, k], (U_n @ U_n.conj().T) @ A_est_eff[:, k])))
            for k in range(p)
        ]

        witness_data: dict[str, Any] = {
            "mode": mode,
            "num_sensors": M_full,
            "effective_subspace_dim": M_eff,
            "num_snapshots": N_snap,
            "num_sources": p,
            "d_over_lambda": d_over_lambda,
            "R_real": np.real(R_eff).tolist(),
            "R_imag": np.imag(R_eff).tolist(),
            "U_s_real": np.real(U_s).tolist(),
            "U_s_imag": np.imag(U_s).tolist(),
            "U_n_real": np.real(U_n).tolist(),
            "U_n_imag": np.imag(U_n).tolist(),
            "root_music_angles_deg": rm_est,
            "tls_esprit_angles_deg": tls_est,
            "crlb_det_rad2": crlb["crlb_det_rad2"],
            "crlb_stoch_rad2": crlb["crlb_stoch_rad2"],
        }
        witness = _make_signed_witness("music_esprit_subspace", witness_data)

        return {
            "ok": True,
            "action": "music_esprit_doa_superresolution",
            "mode": mode,
            "num_sensors": M_full,
            "effective_subspace_dim": M_eff,
            "num_snapshots": N_snap,
            "num_sources": p,
            "d_over_lambda": d_over_lambda,
            "forward_backward": forward_backward,
            "rayleigh_beamwidth_deg": rayleigh_deg,
            "rayleigh_arcsin_deg": rayleigh_arcsin_deg,
            "min_source_separation_deg": min_sep_deg if math.isfinite(min_sep_deg) else None,
            "is_sub_rayleigh": is_sub_rayleigh,
            "true_angles_deg": true_angles_deg,
            "root_music_angles_deg": rm_est,
            "spectral_music_angles_deg": spec_est,
            "tls_esprit_angles_deg": tls_est,
            "ls_esprit_angles_deg": ls_est,
            "errors": errors,
            "eigenvalues": eigvals.tolist(),
            "estimated_noise_variance": sigma2_est,
            "source_count_estimators": source_est,
            "subspace_orthogonality": {
                "hermitian_err": hermitian_err,
                "UsH_Un_fro": ortho_cross,
                "UsH_Us_minus_I_fro": ortho_sig,
                "UnH_Un_minus_I_fro": ortho_noise,
                "completeness_err_fro": completeness_err,
                "music_null_projections": music_null_projs,
            },
            "root_music_roots": rm_roots,
            "spectral_music": spec_music,
            "esprit_diagnostics": {
                "rotational_invariance_residual_tls": esprit["rotational_invariance_residual_tls"],
                "rotational_invariance_residual_ls": esprit["rotational_invariance_residual_ls"],
                "eigenvalue_radii_tls": esprit["eigenvalue_radii_tls"],
            },
            "crlb": crlb,
            "witness": witness,
            "tool_name": TOOL_NAME,
            "schema_version": SCHEMA_VERSION,
            "owner_sovereign": owner_sovereign_contract(),
        }

    # Complex sinusoid harmonic frequency mode
    rm_freqs = [float(w / (2.0 * math.pi)) for w in rm_omegas]
    tls_freqs = [float(w / (2.0 * math.pi)) for w in esprit["omegas_tls"]]
    ls_freqs = [float(w / (2.0 * math.pi)) for w in esprit["omegas_ls"]]
    spec_freqs = spec_music["estimated_freqs_cycles_per_sample"]
    rayleigh_cycles = 1.0 / float(M_full)
    ref_freqs = true_freqs if true_freqs is not None else rm_freqs
    min_sep_cycles = (
        float(min(ref_freqs[i + 1] - ref_freqs[i] for i in range(len(ref_freqs) - 1)))
        if len(ref_freqs) >= 2
        else float("inf")
    )
    is_sub_rayleigh = bool(len(ref_freqs) >= 2 and min_sep_cycles < rayleigh_cycles)

    A_ref_full = _harmonic_steering_matrix(M_full, 2.0 * math.pi * np.asarray(ref_freqs, dtype=np.float64))
    if true_source_cov is not None and true_noise_var is not None:
        P_crlb = true_source_cov
        sig2_crlb = true_noise_var
    else:
        A_pinv = np.linalg.pinv(A_ref_full)
        P_crlb = A_pinv @ (R_raw - sigma2_est * np.eye(M_full)) @ A_pinv.conj().T
        P_crlb = 0.5 * (P_crlb + P_crlb.conj().T)
        evals_P, evecs_P = np.linalg.eigh(P_crlb)
        P_crlb = evecs_P @ np.diag(np.maximum(evals_P, 1e-12)) @ evecs_P.conj().T
        sig2_crlb = sigma2_est

    crlb = _stoica_nehorai_crlb(
        num_sensors=M_full,
        num_snapshots=N_snap,
        noise_variance=sig2_crlb,
        source_cov=P_crlb,
        mode="complex_sinusoid",
        params_rad=2.0 * math.pi * np.asarray(ref_freqs, dtype=np.float64),
    )

    errors = {}
    if true_freqs is not None:
        t_arr = np.asarray(true_freqs, dtype=np.float64)
        errors["root_music_max_err_cycles"] = float(np.max(np.abs(np.asarray(rm_freqs) - t_arr)))
        errors["tls_esprit_max_err_cycles"] = float(np.max(np.abs(np.asarray(tls_freqs) - t_arr)))
        errors["ls_esprit_max_err_cycles"] = float(np.max(np.abs(np.asarray(ls_freqs) - t_arr)))
        if len(spec_freqs) == p:
            errors["spectral_music_max_err_cycles"] = float(np.max(np.abs(np.asarray(spec_freqs) - t_arr)))
        else:
            errors["spectral_music_max_err_cycles"] = None

    witness_data = {
        "mode": mode,
        "num_sensors": M_full,
        "effective_subspace_dim": M_eff,
        "num_snapshots": N_snap,
        "num_sources": p,
        "d_over_lambda": d_over_lambda,
        "R_real": np.real(R_eff).tolist(),
        "R_imag": np.imag(R_eff).tolist(),
        "U_s_real": np.real(U_s).tolist(),
        "U_s_imag": np.imag(U_s).tolist(),
        "U_n_real": np.real(U_n).tolist(),
        "U_n_imag": np.imag(U_n).tolist(),
        "root_music_freqs_cycles": rm_freqs,
        "tls_esprit_freqs_cycles": tls_freqs,
        "crlb_det_rad2": crlb["crlb_det_rad2"],
        "crlb_stoch_rad2": crlb["crlb_stoch_rad2"],
    }
    witness = _make_signed_witness("music_esprit_subspace", witness_data)

    return {
        "ok": True,
        "action": "music_esprit_doa_superresolution",
        "mode": mode,
        "num_sensors": M_full,
        "effective_subspace_dim": M_eff,
        "num_snapshots": N_snap,
        "num_sources": p,
        "forward_backward": forward_backward,
        "rayleigh_limit_cycles_per_sample": rayleigh_cycles,
        "min_source_separation_cycles": min_sep_cycles if math.isfinite(min_sep_cycles) else None,
        "is_sub_rayleigh": is_sub_rayleigh,
        "true_frequencies": true_freqs,
        "root_music_frequencies": rm_freqs,
        "spectral_music_frequencies": spec_freqs,
        "tls_esprit_frequencies": tls_freqs,
        "ls_esprit_frequencies": ls_freqs,
        "errors": errors,
        "eigenvalues": eigvals.tolist(),
        "estimated_noise_variance": sigma2_est,
        "source_count_estimators": source_est,
        "subspace_orthogonality": {
            "hermitian_err": hermitian_err,
            "UsH_Un_fro": ortho_cross,
            "UsH_Us_minus_I_fro": ortho_sig,
            "UnH_Un_minus_I_fro": ortho_noise,
            "completeness_err_fro": completeness_err,
        },
        "root_music_roots": rm_roots,
        "spectral_music": spec_music,
        "esprit_diagnostics": {
            "rotational_invariance_residual_tls": esprit["rotational_invariance_residual_tls"],
            "rotational_invariance_residual_ls": esprit["rotational_invariance_residual_ls"],
            "eigenvalue_radii_tls": esprit["eigenvalue_radii_tls"],
        },
        "crlb": crlb,
        "witness": witness,
        "tool_name": TOOL_NAME,
        "schema_version": SCHEMA_VERSION,
        "owner_sovereign": owner_sovereign_contract(),
    }


# ---------------------------------------------------------------------------
# Subsystem 2: Orthogonal Discrete Wavelet Transform (DWT) & QMF Filterbank
# ---------------------------------------------------------------------------


def _poly_eval_and_deriv(coeffs: np.ndarray, z: complex) -> tuple[complex, complex]:
    """Horner evaluation of polynomial and derivative (descending powers)."""
    val = complex(coeffs[0])
    der = 0.0 + 0.0j
    for c in coeffs[1:]:
        der = der * z + val
        val = val * z + complex(c)
    return val, der


def compute_daubechies_qmf_filters(wavelet: str) -> tuple[np.ndarray, np.ndarray, str, int]:
    """Derive exact Daubechies orthonormal scaling (h) and QMF wavelet (g) filters.

    Uses exact closed-form expressions for Haar (`db1`) and D4 (`db2`), and
    Fejér-Riesz minimum-phase spectral factorization with Newton root polishing
    for D6 (`db3`) and D8 (`db4`), achieving `< 1e-15` orthogonality & vanishing
    moment residuals.
    """
    key = WAVELET_ALIASES.get(str(wavelet).strip().lower())
    if key is None:
        raise SignalProcessingOracleError(
            f"Unsupported wavelet {wavelet!r}. Supported: haar (db1), db2 (d4), db3 (d6), db4 (d8)."
        )
    N = WAVELET_VANISHING_MOMENTS[key]
    if N == 1:
        s = 1.0 / math.sqrt(2.0)
        h = np.array([s, s], dtype=np.float64)
    elif N == 2:
        s3 = math.sqrt(3.0)
        denom = 4.0 * math.sqrt(2.0)
        h = np.array(
            [(1.0 + s3) / denom, (3.0 + s3) / denom, (3.0 - s3) / denom, (1.0 - s3) / denom],
            dtype=np.float64,
        )
    else:
        # Bezout polynomial Q(z) = z^{N-1} * sum_{k=0}^{N-1} C(N-1+k, k) * ((-z^2 + 2z - 1)/(4z))^k
        deg = 2 * (N - 1)
        base = np.array([-0.25, 0.5, -0.25], dtype=np.float64)
        poly = np.zeros(deg + 1, dtype=np.float64)
        yk = np.array([1.0], dtype=np.float64)
        for k in range(N):
            coeff = float(math.comb(N - 1 + k, k))
            p_term = coeff * yk
            start = deg - (N - 1 + k)
            poly[start : start + len(p_term)] += p_term
            yk = np.convolve(yk, base)
        raw_roots = np.roots(poly)
        # Newton-polish each root inside the unit circle to full double precision
        inner_roots: list[complex] = []
        for r in raw_roots:
            if abs(r) < 1.0:
                z = complex(r)
                for _ in range(8):
                    fv, dfv = _poly_eval_and_deriv(poly, z)
                    if abs(dfv) < 1e-30:
                        break
                    step = fv / dfv
                    z -= step
                    if abs(step) < 1e-16:
                        break
                inner_roots.append(z)
        h_poly = np.array([1.0 + 0.0j], dtype=np.complex128)
        for _ in range(N):
            h_poly = np.convolve(h_poly, np.array([1.0, 1.0], dtype=np.complex128))
        for r in inner_roots:
            h_poly = np.convolve(h_poly, np.array([1.0, -r], dtype=np.complex128))
        h = np.real(h_poly).astype(np.float64)
        h = h / float(np.linalg.norm(h))
        if float(np.sum(h)) < 0.0:
            h = -h

    L = len(h)
    # Exact QMF high-pass filter: g_k = (-1)^k * h_{L - 1 - k}
    g = np.array([((-1.0) ** k) * h[L - 1 - k] for k in range(L)], dtype=np.float64)
    return h, g, key, N


def verify_qmf_filter_identities(h: np.ndarray, g: np.ndarray, num_vanishing: int) -> dict[str, Any]:
    """Certify unit norm, QMF mirror relation, double-shift orthogonality, vanishing moments, and power complementarity."""
    L = len(h)
    if len(g) != L or L < 2 or (L % 2) != 0:
        raise SignalProcessingOracleError("Filter pair (h, g) must have equal even length >= 2.")

    # 1. Exact QMF relation g_k = (-1)^k h_{L-1-k}
    g_expected = np.array([((-1.0) ** k) * h[L - 1 - k] for k in range(L)], dtype=np.float64)
    qmf_mirror_err = float(np.max(np.abs(g - g_expected)))

    # 2. Norm & sum checks
    norm_h_err = float(abs(float(np.dot(h, h)) - 1.0))
    norm_g_err = float(abs(float(np.dot(g, g)) - 1.0))
    sum_h_err = float(abs(float(np.sum(h)) - math.sqrt(2.0)))
    sum_g_err = float(abs(float(np.sum(g))))

    # 3. Double-shift self & cross orthogonality
    max_shift = L // 2
    hh_errs: list[float] = []
    gg_errs: list[float] = []
    hg_errs: list[float] = []
    for m in range(-max_shift, max_shift + 1):
        s_hh = 0.0
        s_gg = 0.0
        s_hg = 0.0
        for k in range(L):
            j = k - 2 * m
            if 0 <= j < L:
                s_hh += float(h[k] * h[j])
                s_gg += float(g[k] * g[j])
                s_hg += float(h[k] * g[j])
        target = 1.0 if m == 0 else 0.0
        hh_errs.append(abs(s_hh - target))
        gg_errs.append(abs(s_gg - target))
        hg_errs.append(abs(s_hg))

    double_shift_hh_err = float(max(hh_errs))
    double_shift_gg_err = float(max(gg_errs))
    double_shift_hg_err = float(max(hg_errs))

    # 4. Vanishing moments sum_k k^p g_k = 0 for p = 0 .. num_vanishing - 1
    k_idx = np.arange(L, dtype=np.float64)
    moments = [float(np.dot(k_idx ** p, g)) for p in range(num_vanishing)]
    max_vanishing_err = float(max(abs(v) for v in moments))
    next_moment = float(np.dot(k_idx ** num_vanishing, g))

    # 5. Frequency-domain power complementarity |H(e^{jw})|^2 + |G(e^{jw})|^2 = 2
    n_freq = 256
    H_f = np.fft.fft(h, n=n_freq)
    G_f = np.fft.fft(g, n=n_freq)
    power_comp_err = float(np.max(np.abs((np.abs(H_f) ** 2) + (np.abs(G_f) ** 2) - 2.0)))

    return {
        "filter_length": L,
        "num_vanishing_moments": num_vanishing,
        "qmf_mirror_err": qmf_mirror_err,
        "norm_h_err": norm_h_err,
        "norm_g_err": norm_g_err,
        "sum_h_err": sum_h_err,
        "sum_g_err": sum_g_err,
        "double_shift_hh_err": double_shift_hh_err,
        "double_shift_gg_err": double_shift_gg_err,
        "double_shift_hg_err": double_shift_hg_err,
        "vanishing_moments": moments,
        "max_vanishing_moment_err": max_vanishing_err,
        "next_nonzero_moment": next_moment,
        "power_complementarity_err": power_comp_err,
    }


def _dwt_periodic_step(x: np.ndarray, h: np.ndarray, g: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = len(x)
    if n < 2 or (n % 2) != 0:
        raise SignalProcessingOracleError(
            f"Periodic DWT requires even signal length >= 2 (got n={n}); use mode='symmetric' for odd lengths."
        )
    L = len(h)
    half = n // 2
    # Vectorized circular indexing: (2*m + k) mod n
    idx = (2 * np.arange(half)[:, None] + np.arange(L)[None, :]) % n
    segs = x[idx]
    cA = segs @ h
    cD = segs @ g
    return cA, cD


def _idwt_periodic_step(cA: np.ndarray, cD: np.ndarray, h: np.ndarray, g: np.ndarray) -> np.ndarray:
    if len(cA) != len(cD) or len(cA) < 1:
        raise SignalProcessingOracleError("cA and cD must have identical length >= 1.")
    half = len(cA)
    n = 2 * half
    L = len(h)
    x = np.zeros(n, dtype=np.float64)
    pos_base = 2 * np.arange(half)
    for k in range(L):
        idx = (pos_base + k) % n
        np.add.at(x, idx, h[k] * cA + g[k] * cD)
    return x


def _sym_extend_1d(x: np.ndarray, pad: int) -> np.ndarray:
    """Half-sample symmetric reflection padding valid for arbitrary pad >= 0 and n >= 1."""
    n = len(x)
    idx = np.arange(-pad, n + pad)
    period = 2 * n
    idx = np.mod(idx, period)
    idx = np.where(idx >= n, period - 1 - idx, idx)
    return x[idx]


def _dwt_symmetric_step(x: np.ndarray, h: np.ndarray, g: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = len(x)
    if n < 2:
        raise SignalProcessingOracleError(f"Symmetric DWT requires signal length >= 2 (got n={n}).")
    L = len(h)
    xp = _sym_extend_1d(x, L - 1)
    n_out = (n + L - 1) // 2
    idx = (2 * np.arange(n_out)[:, None] + 1) + np.arange(L)[None, :]
    segs = xp[idx]
    cA = segs @ h
    cD = segs @ g
    return cA, cD


def _idwt_symmetric_step(
    cA: np.ndarray,
    cD: np.ndarray,
    h: np.ndarray,
    g: np.ndarray,
    orig_len: int,
) -> np.ndarray:
    if len(cA) != len(cD) or len(cA) < 1:
        raise SignalProcessingOracleError("cA and cD must have identical length >= 1.")
    L = len(h)
    n_out = len(cA)
    buf = np.zeros(2 * n_out + L, dtype=np.float64)
    pos_base = 2 * np.arange(n_out) + 1
    for k in range(L):
        buf[pos_base + k] += h[k] * cA + g[k] * cD
    return buf[L - 1 : L - 1 + orig_len].copy()


def multilevel_dwt(
    x: np.ndarray,
    h: np.ndarray,
    g: np.ndarray,
    *,
    levels: int,
    mode: str = "periodic",
) -> tuple[np.ndarray, list[np.ndarray], list[int]]:
    """Multi-level orthogonal DWT returning (cA_J, [cD_1, ..., cD_J], level_input_lengths)."""
    if mode not in ("periodic", "symmetric"):
        raise SignalProcessingOracleError(f"Unsupported DWT boundary mode {mode!r}; use 'periodic' or 'symmetric'.")
    cur = np.asarray(x, dtype=np.float64)
    n0 = len(cur)
    if n0 < 2:
        raise SignalProcessingOracleError(f"Signal length must be >= 2 (got {n0}).")
    if mode == "periodic":
        req_div = 1 << levels
        if n0 < req_div or (n0 % req_div) != 0:
            raise SignalProcessingOracleError(
                f"Periodic DWT of {levels} level(s) requires signal length divisible by 2^{levels}={req_div} "
                f"(got n={n0}). Use mode='symmetric' for odd/non-power-of-2 lengths."
            )
    details: list[np.ndarray] = []
    lengths: list[int] = []
    for lvl in range(levels):
        if len(cur) < 2:
            raise SignalProcessingOracleError(
                f"Signal too short for level {lvl + 1} DWT (current approximation length={len(cur)})."
            )
        lengths.append(len(cur))
        if mode == "periodic":
            cur, cD = _dwt_periodic_step(cur, h, g)
        else:
            cur, cD = _dwt_symmetric_step(cur, h, g)
        details.append(cD)
    return cur, details, lengths


def multilevel_idwt(
    cA: np.ndarray,
    details: Sequence[np.ndarray],
    h: np.ndarray,
    g: np.ndarray,
    *,
    mode: str = "periodic",
    lengths: Sequence[int] | None = None,
) -> np.ndarray:
    """Exact inverse multi-level DWT reconstructing x from (cA_J, [cD_1, ..., cD_J])."""
    if mode not in ("periodic", "symmetric"):
        raise SignalProcessingOracleError(f"Unsupported IDWT boundary mode {mode!r}.")
    cur = np.asarray(cA, dtype=np.float64)
    levels = len(details)
    if mode == "symmetric":
        if lengths is None or len(lengths) != levels:
            raise SignalProcessingOracleError("Symmetric multilevel IDWT requires level_lengths matching details.")
    for lvl in range(levels - 1, -1, -1):
        cD = np.asarray(details[lvl], dtype=np.float64)
        if mode == "periodic":
            cur = _idwt_periodic_step(cur, cD, h, g)
        else:
            assert lengths is not None
            cur = _idwt_symmetric_step(cur, cD, h, g, int(lengths[lvl]))
    return cur


def orthogonal_dwt_qmf_filterbank(params: Mapping[str, Any]) -> dict[str, Any]:
    """Subsystem 2: Orthogonal DWT & QMF Filterbank Oracle."""
    allowed = {"wavelet", "signal", "levels", "mode", "signal_length", "seed"}
    _check_allowed_keys(params, allowed, "orthogonal_dwt_qmf_filterbank")

    wavelet_raw = params.get("wavelet", "db2")
    if not isinstance(wavelet_raw, str):
        raise SignalProcessingOracleError("Parameter 'wavelet' must be a string.")
    h, g, wavelet_canon, num_vm = compute_daubechies_qmf_filters(wavelet_raw)

    mode = str(params.get("mode", "periodic")).strip().lower()
    if mode not in ("periodic", "symmetric"):
        raise SignalProcessingOracleError(f"Unsupported mode {mode!r}; expected 'periodic' or 'symmetric'.")

    if "signal" in params:
        x = _as_1d_real_array(params["signal"], "signal", min_len=2, max_len=MAX_SIGNAL_LEN)
    else:
        n_sig = _as_int_range(params.get("signal_length", 128), 2, MAX_SIGNAL_LEN, "signal_length")
        seed = _as_int_range(params.get("seed", DEFAULT_SEED), 0, (1 << 31) - 1, "seed")
        rng = np.random.default_rng(seed)
        t = np.linspace(0.0, 1.0, n_sig, endpoint=False)
        x = (
            np.sin(2.0 * math.pi * 5.0 * t)
            + 0.5 * np.cos(2.0 * math.pi * 17.0 * t)
            + 0.3 * np.where(t >= 0.4, 1.0, -0.5)
            + 0.05 * rng.standard_normal(n_sig)
        )

    n = len(x)
    if "levels" in params:
        levels = _as_int_range(params["levels"], 1, MAX_DWT_LEVELS, "levels")
    else:
        if mode == "periodic":
            # Largest power of 2 dividing n, capped at 3
            pow2 = 0
            tmp = n
            while tmp >= 2 and (tmp % 2) == 0 and pow2 < 3:
                pow2 += 1
                tmp //= 2
            if pow2 == 0:
                raise SignalProcessingOracleError(
                    f"Periodic DWT requires an even signal length (got n={n}); use mode='symmetric' for odd lengths."
                )
            levels = pow2
        else:
            levels = min(3, max(1, int(math.floor(math.log2(n))) - 1))

    qmf_ident = verify_qmf_filter_identities(h, g, num_vm)
    cA, details, level_lengths = multilevel_dwt(x, h, g, levels=levels, mode=mode)
    x_recon = multilevel_idwt(cA, details, h, g, mode=mode, lengths=level_lengths)

    recon_linf_err = float(np.max(np.abs(x - x_recon)))
    recon_l2_err = float(np.linalg.norm(x - x_recon))

    sig_energy = float(np.dot(x, x))
    cA_energy = float(np.dot(cA, cA))
    detail_energies = [float(np.dot(d, d)) for d in details]
    coeff_energy = cA_energy + sum(detail_energies)
    parseval_abs_err = float(abs(sig_energy - coeff_energy))
    parseval_rel_err = float(parseval_abs_err / max(sig_energy, 1e-15))
    exact_parseval_expected = bool(mode == "periodic" or (wavelet_canon == "haar" and (n % (1 << levels)) == 0))

    witness_data = {
        "wavelet": wavelet_canon,
        "mode": mode,
        "levels": levels,
        "num_vanishing_moments": num_vm,
        "h": h.tolist(),
        "g": g.tolist(),
        "signal": x.tolist(),
        "cA": cA.tolist(),
        "cD": [d.tolist() for d in details],
        "level_lengths": level_lengths,
        "reconstructed": x_recon.tolist(),
        "exact_parseval_expected": exact_parseval_expected,
    }
    witness = _make_signed_witness("wavelet_dwt_qmf", witness_data)

    return {
        "ok": True,
        "action": "orthogonal_dwt_qmf_filterbank",
        "wavelet": wavelet_canon,
        "mode": mode,
        "signal_length": n,
        "levels": levels,
        "h": h.tolist(),
        "g": g.tolist(),
        "qmf_identities": qmf_ident,
        "cA": cA.tolist(),
        "cD": [d.tolist() for d in details],
        "level_lengths": level_lengths,
        "reconstructed_signal": x_recon.tolist(),
        "reconstruction_linf_err": recon_linf_err,
        "reconstruction_l2_err": recon_l2_err,
        "signal_energy": sig_energy,
        "coeff_energy": coeff_energy,
        "approx_energy": cA_energy,
        "detail_energies": detail_energies,
        "parseval_abs_err": parseval_abs_err,
        "parseval_rel_err": parseval_rel_err,
        "exact_parseval_expected": exact_parseval_expected,
        "witness": witness,
        "tool_name": TOOL_NAME,
        "schema_version": SCHEMA_VERSION,
        "owner_sovereign": owner_sovereign_contract(),
    }


# ---------------------------------------------------------------------------
# Subsystem 3: Linear-Phase FIR Design (Kaiser & Parks-McClellan Remez)
# ---------------------------------------------------------------------------


def _bessel_i0(x: np.ndarray) -> np.ndarray:
    """Exact modified Bessel function I_0(x) via convergent power series (pure NumPy)."""
    x_arr = np.asarray(x, dtype=np.float64)
    half_x2 = 0.25 * (x_arr * x_arr)
    term = np.ones_like(x_arr)
    total = np.ones_like(x_arr)
    for k in range(1, 50):
        term = term * (half_x2 / float(k * k))
        total = total + term
        if float(np.max(np.abs(term))) < 1e-16 * max(float(np.max(total)), 1.0):
            break
    return total


def _kaiser_beta_from_attenuation(attenuation_db: float) -> float:
    if attenuation_db > 50.0:
        return 0.1102 * (attenuation_db - 8.7)
    if attenuation_db >= 21.0:
        d = attenuation_db - 21.0
        return 0.5842 * (d ** 0.4) + 0.07886 * d
    return 0.0


def _evaluate_linear_phase_fir(
    h: np.ndarray,
    omega: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact zero-phase real amplitude A(omega) and group delay tau_g(omega) from impulse response h."""
    N = len(h)
    alpha = 0.5 * float(N - 1)
    n = np.arange(N, dtype=np.float64)
    # H(e^{jw}) = sum_n h[n] exp(-j w n)
    E = np.exp(-1j * omega[:, None] * n[None, :])
    H = E @ h
    # Zero-phase amplitude A(w) = Re(H(e^{jw}) * exp(+j w alpha))
    A = np.real(H * np.exp(1j * omega * alpha))
    # Exact algebraic group delay: tau_g(w) = Re((sum_n n h[n] e^{-jwn}) / H(e^{jw}))
    G = E @ (n * h)
    mag_H = np.abs(H)
    safe_H = np.where(mag_H > 1e-9, H, 1.0 + 0.0j)
    tau_g = np.where(mag_H > 1e-9, np.real(G / safe_H), alpha)
    return A, tau_g


def _barycentric_weights_descending(x: np.ndarray) -> np.ndarray:
    """Log-stabilized barycentric Lagrange weights for strictly decreasing nodes x[0] > ... > x[n-1]."""
    n = len(x)
    diff = x[:, None] - x[None, :]
    np.fill_diagonal(diff, 1.0)
    abs_diff = np.abs(diff)
    if float(np.min(abs_diff)) < 1e-15:
        raise SignalProcessingOracleError("Degenerate coincident extremal frequencies in Remez exchange.")
    log_abs = -np.sum(np.log(abs_diff), axis=1)
    log_abs -= float(np.max(log_abs))
    signs = np.where((np.arange(n) % 2) == 0, 1.0, -1.0)
    return signs * np.exp(log_abs)


def _design_remez_parks_mcclellan(
    num_taps: int,
    bands: list[tuple[float, float]],
    desired: list[float],
    weights: list[float],
    *,
    grid_density: int = 24,
    max_iter: int = 80,
) -> dict[str, Any]:
    """Exact Parks-McClellan / Remez Equiripple linear-phase Type-I / Type-II FIR design."""
    is_type1 = (num_taps % 2) == 1
    r = (num_taps + 1) // 2 if is_type1 else (num_taps // 2)
    if r < 2:
        raise SignalProcessingOracleError(f"Remez FIR requires num_taps >= 3 (got {num_taps}).")
    if not is_type1 and abs(desired[-1]) > 1e-12 and bands[-1][1] >= 0.499:
        raise SignalProcessingOracleError(
            "Type-II (even-length) symmetric FIR always has a zero at Nyquist (f=0.5) "
            "and cannot approximate a nonzero gain at Nyquist. Use odd num_taps (Type-I)."
        )

    # Build dense omega grid across bands
    omega_chunks: list[np.ndarray] = []
    d_chunks: list[np.ndarray] = []
    w_chunks: list[np.ndarray] = []
    n_grid_target = max(grid_density * r, 320)
    total_bw = sum(f2 - f1 for f1, f2 in bands)
    for (f1, f2), des, wt in zip(bands, desired, weights):
        w1 = 2.0 * math.pi * f1
        w2 = 2.0 * math.pi * f2
        if not is_type1 and w2 >= math.pi - 1e-5:
            w2 = math.pi - 1e-4
            if w2 <= w1:
                raise SignalProcessingOracleError("Band too narrow near Nyquist for Type-II FIR.")
        m = max(int(round(n_grid_target * (f2 - f1) / total_bw)), 20)
        om = np.linspace(w1, w2, m)
        omega_chunks.append(om)
        d_chunks.append(np.full(m, float(des), dtype=np.float64))
        w_chunks.append(np.full(m, float(wt), dtype=np.float64))

    omega = np.concatenate(omega_chunks)
    D = np.concatenate(d_chunks)
    W = np.concatenate(w_chunks)
    Q = np.ones_like(omega) if is_type1 else np.cos(0.5 * omega)
    D_t = D / Q
    W_t = W * Q
    x_grid = np.cos(omega)
    n_grid = len(omega)

    if n_grid <= r + 1:
        raise SignalProcessingOracleError("Remez frequency grid too small for requested filter order.")

    band_starts: set[int] = set()
    band_ends: set[int] = set()
    pos = 0
    for chunk in omega_chunks:
        band_starts.add(pos)
        band_ends.add(pos + len(chunk) - 1)
        pos += len(chunk)

    ext_idx = np.unique(np.round(np.linspace(0, n_grid - 1, r + 1)).astype(int))
    if len(ext_idx) != r + 1:
        ext_idx = np.linspace(0, n_grid - 1, r + 1).astype(int)

    delta = 0.0
    converged = False
    iters_done = 0
    E = np.zeros(n_grid, dtype=np.float64)

    for it in range(max_iter):
        iters_done = it + 1
        xk = x_grid[ext_idx]
        dk = D_t[ext_idx]
        wk = W_t[ext_idx]
        bk = _barycentric_weights_descending(xk)
        alt = np.where((np.arange(r + 1) % 2) == 0, 1.0, -1.0)
        denom = float(np.dot(bk, alt / wk))
        if abs(denom) < 1e-30:
            raise SignalProcessingOracleError("Singular Chebyshev alternation denominator in Remez exchange.")
        delta = float(np.dot(bk, dk)) / denom

        # Barycentric interpolation on first r extremal nodes
        yk = dk[:r] - alt[:r] * delta / wk[:r]
        ck = _barycentric_weights_descending(xk[:r])
        diff = x_grid[:, None] - xk[:r][None, :]
        exact_hit = np.abs(diff) < 1e-14
        safe_diff = np.where(exact_hit, 1.0, diff)
        terms = ck[None, :] / safe_diff
        P_t = (terms @ yk) / np.sum(terms, axis=1)
        hit_r, hit_c = np.where(exact_hit)
        P_t[hit_r] = yk[hit_c]
        P_t[ext_idx[r]] = dk[r] - alt[r] * delta / wk[r]

        A_grid = Q * P_t
        E = W * (D - A_grid)
        absE = np.abs(E)

        # Collect local extrema including band boundaries
        cand: list[int] = []
        for i in range(n_grid):
            if i in band_starts:
                if i + 1 < n_grid and (
                    (absE[i] >= absE[i + 1] and E[i] * E[i + 1] >= 0.0)
                    or (E[i] * E[i + 1] < 0.0 and absE[i] > 0.0)
                ):
                    cand.append(i)
            elif i in band_ends:
                if i - 1 >= 0 and (
                    (absE[i] >= absE[i - 1] and E[i] * E[i - 1] >= 0.0)
                    or (E[i] * E[i - 1] < 0.0 and absE[i] > 0.0)
                ):
                    cand.append(i)
            else:
                if (E[i] >= E[i - 1] and E[i] >= E[i + 1] and E[i] > 0.0) or (
                    E[i] <= E[i - 1] and E[i] <= E[i + 1] and E[i] < 0.0
                ):
                    cand.append(i)

        # Keep strictly alternating signs (largest magnitude within each same-sign run)
        alt_cand: list[int] = []
        for idx in cand:
            if not alt_cand:
                alt_cand.append(idx)
            elif E[idx] * E[alt_cand[-1]] > 0.0:
                if absE[idx] > absE[alt_cand[-1]]:
                    alt_cand[-1] = idx
            else:
                alt_cand.append(idx)

        # Standard Parks-McClellan pruning to exact size r + 1 preserving sign alternation
        while len(alt_cand) > r + 1:
            if len(alt_cand) == r + 2:
                if absE[alt_cand[0]] <= absE[alt_cand[-1]]:
                    alt_cand.pop(0)
                else:
                    alt_cand.pop()
            else:
                # Compare dropping smallest endpoint vs smallest adjacent interior pair
                end_min = min(absE[alt_cand[0]], absE[alt_cand[-1]])
                best_pair_j = -1
                best_pair_val = float("inf")
                for j in range(1, len(alt_cand) - 2):
                    pv = max(absE[alt_cand[j]], absE[alt_cand[j + 1]])
                    if pv < best_pair_val:
                        best_pair_val = pv
                        best_pair_j = j
                if best_pair_j >= 0 and best_pair_val < end_min:
                    alt_cand.pop(best_pair_j + 1)
                    alt_cand.pop(best_pair_j)
                elif absE[alt_cand[0]] <= absE[alt_cand[-1]]:
                    alt_cand.pop(0)
                else:
                    alt_cand.pop()

        max_err = float(np.max(absE))
        rel_gap = (max_err - abs(delta)) / max(max_err, 1e-15)
        if len(alt_cand) == r + 1:
            new_ext = np.asarray(alt_cand, dtype=int)
            if np.array_equal(new_ext, ext_idx):
                converged = True
                break
            ext_idx = new_ext
            if rel_gap < 1e-10:
                converged = True
                break
        else:
            if rel_gap < 1e-6:
                converged = True
            break

    # Solve exact (r+1) x (r+1) cosine Chebyshev alternation system on the final extremal set:
    #   sum_{k=0}^{r-1} a_k cos(k * omega_i) + (-1)^i * delta / W_t[i] = D_t[i],  i = 0..r
    # This avoids any extrapolation past xk[r-1] and guarantees exact delta & a_k parity.
    ext_omega = omega[ext_idx]
    alt_full = np.where((np.arange(r + 1) % 2) == 0, 1.0, -1.0)
    k_vec = np.arange(r, dtype=np.float64)[None, :]
    A_cheb = np.empty((r + 1, r + 1), dtype=np.float64)
    A_cheb[:, :r] = np.cos(ext_omega[:, None] * k_vec)
    A_cheb[:, r] = alt_full / W_t[ext_idx]
    sol = np.linalg.solve(A_cheb, D_t[ext_idx])
    a = sol[:r]
    delta = float(sol[r])

    if is_type1:
        M = r - 1
        h = np.zeros(num_taps, dtype=np.float64)
        h[M] = a[0]
        for k in range(1, M + 1):
            h[M - k] = 0.5 * a[k]
            h[M + k] = 0.5 * a[k]
    else:
        M = r
        b = np.zeros(M, dtype=np.float64)
        if M == 1:
            b[0] = a[0]
        else:
            b[0] = a[0] + 0.5 * a[1]
            for k in range(1, M - 1):
                b[k] = 0.5 * (a[k] + a[k + 1])
            b[M - 1] = 0.5 * a[M - 1]
        h = np.zeros(num_taps, dtype=np.float64)
        for k in range(1, M + 1):
            h[M - k] = 0.5 * b[k - 1]
            h[M - 1 + k] = 0.5 * b[k - 1]

    # Enforce exact floating-point symmetry
    h = 0.5 * (h + h[::-1])

    # Independently evaluate final h on the extremal frequencies to build alternation witness
    ext_omega = omega[ext_idx]
    A_ext, _ = _evaluate_linear_phase_fir(h, ext_omega)
    E_ext = W[ext_idx] * (D[ext_idx] - A_ext)
    signs_alternate = bool(
        len(E_ext) >= r + 1 and all(float(E_ext[i] * E_ext[i + 1]) < 0.0 for i in range(len(E_ext) - 1))
    )
    delta_abs = abs(float(delta))
    equiripple_rel_dev = (
        float(np.max(np.abs(np.abs(E_ext) - delta_abs))) / max(delta_abs, 1e-15)
        if len(E_ext) > 0
        else float("inf")
    )

    return {
        "h": h,
        "converged": converged,
        "iterations": iters_done,
        "equiripple_delta": delta_abs,
        "required_alternations": r + 1,
        "alternation_freqs_cycles": (ext_omega / (2.0 * math.pi)).tolist(),
        "alternation_weighted_errors": E_ext.tolist(),
        "signs_strictly_alternate": signs_alternate,
        "equiripple_rel_deviation": equiripple_rel_dev,
    }


def _design_kaiser_fir(
    num_taps: int,
    filter_response: str,
    cutoff_freqs: list[float],
    beta: float,
) -> np.ndarray:
    """Exact Kaiser-windowed linear-phase Type-I / Type-II FIR design."""
    is_type1 = (num_taps % 2) == 1
    if not is_type1 and filter_response in ("highpass", "bandstop"):
        raise SignalProcessingOracleError(
            f"Type-II (even num_taps={num_taps}) symmetric FIR cannot implement {filter_response} "
            "(forced zero at Nyquist f=0.5). Use odd num_taps (Type-I)."
        )
    alpha = 0.5 * float(num_taps - 1)
    n = np.arange(num_taps, dtype=np.float64)
    m = n - alpha

    def ideal_lp(fc: float) -> np.ndarray:
        return 2.0 * fc * np.sinc(2.0 * fc * m)

    if filter_response == "lowpass":
        h_ideal = ideal_lp(cutoff_freqs[0])
    elif filter_response == "highpass":
        delta_imp = np.where(np.abs(m) < 1e-12, 1.0, 0.0)
        h_ideal = delta_imp - ideal_lp(cutoff_freqs[0])
    elif filter_response == "bandpass":
        h_ideal = ideal_lp(cutoff_freqs[1]) - ideal_lp(cutoff_freqs[0])
    elif filter_response == "bandstop":
        delta_imp = np.where(np.abs(m) < 1e-12, 1.0, 0.0)
        h_ideal = delta_imp - (ideal_lp(cutoff_freqs[1]) - ideal_lp(cutoff_freqs[0]))
    else:
        raise SignalProcessingOracleError(f"Unsupported Kaiser response type {filter_response!r}.")

    # Kaiser window w[n] = I_0(beta * sqrt(1 - ((n - alpha) / alpha)^2)) / I_0(beta)
    if alpha > 0.0:
        arg = np.maximum(1.0 - ((n - alpha) / alpha) ** 2, 0.0)
        w = _bessel_i0(beta * np.sqrt(arg)) / float(_bessel_i0(np.array([beta]))[0])
    else:
        w = np.ones(num_taps, dtype=np.float64)

    h = h_ideal * w
    # Normalize gain at DC (lowpass/bandstop), Nyquist (highpass), or midband (bandpass)
    if filter_response in ("lowpass", "bandstop"):
        gain = float(np.sum(h))
    elif filter_response == "highpass":
        gain = float(np.sum(h * ((-1.0) ** n)))
    else:
        f_mid = 0.5 * (cutoff_freqs[0] + cutoff_freqs[1])
        A_mid, _ = _evaluate_linear_phase_fir(h, np.array([2.0 * math.pi * f_mid]))
        gain = float(A_mid[0])
    if abs(gain) > 1e-12:
        h = h / gain
    h = 0.5 * (h + h[::-1])
    return h


def _measure_fir_metrics(
    h: np.ndarray,
    bands: list[tuple[float, float]],
    desired: list[float],
) -> dict[str, Any]:
    """Independently measure symmetry, constant group delay, passband ripple, and stopband attenuation."""
    N = len(h)
    expected_gd = 0.5 * float(N - 1)
    sym_err = float(np.max(np.abs(h - h[::-1])))
    fir_type = "Type-I" if (N % 2) == 1 else "Type-II"

    pb_ripples: list[float] = []
    sb_ripples: list[float] = []
    gd_errs: list[float] = []
    band_reports: list[dict[str, Any]] = []

    for (f1, f2), des in zip(bands, desired):
        om = np.linspace(2.0 * math.pi * f1, 2.0 * math.pi * f2, 512)
        if fir_type == "Type-II" and f2 >= 0.5 - 1e-6:
            om = np.linspace(2.0 * math.pi * f1, math.pi - 1e-5, 512)
        A, tg = _evaluate_linear_phase_fir(h, om)
        err = float(np.max(np.abs(A - des)))
        if abs(des) > 1e-6:
            pb_ripples.append(err)
            gd_e = float(np.max(np.abs(tg - expected_gd)))
            gd_errs.append(gd_e)
        else:
            sb_ripples.append(err)
        band_reports.append(
            {
                "f_start": float(f1),
                "f_end": float(f2),
                "desired": float(des),
                "max_abs_error": err,
                "min_amplitude": float(np.min(A)),
                "max_amplitude": float(np.max(A)),
            }
        )

    delta_p = float(max(pb_ripples)) if pb_ripples else 0.0
    delta_s = float(max(sb_ripples)) if sb_ripples else 0.0
    gd_max_err = float(max(gd_errs)) if gd_errs else 0.0
    pb_ripple_db = float(20.0 * math.log10((1.0 + delta_p) / max(1.0 - delta_p, 1e-12))) if pb_ripples else 0.0
    sb_atten_db = float(-20.0 * math.log10(max(delta_s, 1e-15))) if sb_ripples else 0.0

    return {
        "fir_type": fir_type,
        "num_taps": N,
        "symmetry_err": sym_err,
        "expected_group_delay_samples": expected_gd,
        "passband_group_delay_max_err": gd_max_err,
        "passband_ripple_delta_p": delta_p,
        "stopband_ripple_delta_s": delta_s,
        "passband_ripple_db": pb_ripple_db,
        "stopband_attenuation_db": sb_atten_db,
        "band_reports": band_reports,
    }


def _validate_fir_bands(
    raw_bands: Any,
    raw_desired: Any,
    raw_weights: Any | None,
) -> tuple[list[tuple[float, float]], list[float], list[float]]:
    if not isinstance(raw_bands, Sequence) or isinstance(raw_bands, (str, bytes)):
        raise SignalProcessingOracleError("Parameter 'bands' must be a sequence of [f_lo, f_hi] pairs.")
    if len(raw_bands) < 2 or len(raw_bands) > MAX_FIR_BANDS:
        raise SignalProcessingOracleError(f"Number of FIR bands must be in [2, {MAX_FIR_BANDS}].")
    bands: list[tuple[float, float]] = []
    prev_hi = -1.0
    for i, pair in enumerate(raw_bands):
        if not isinstance(pair, Sequence) or isinstance(pair, (str, bytes)) or len(pair) != 2:
            raise SignalProcessingOracleError(f"bands[{i}] must be a 2-element [f_lo, f_hi] pair.")
        f1 = _as_float_range(pair[0], 0.0, 0.5, f"bands[{i}][0]")
        f2 = _as_float_range(pair[1], 0.0, 0.5, f"bands[{i}][1]")
        if f2 <= f1:
            raise SignalProcessingOracleError(f"bands[{i}] must satisfy f_lo < f_hi (got [{f1}, {f2}]).")
        if prev_hi >= 0.0 and f1 <= prev_hi:
            raise SignalProcessingOracleError(
                f"FIR bands must be strictly separated by transition bands (band {i} starts at {f1} <= {prev_hi})."
            )
        prev_hi = f2
        bands.append((f1, f2))

    des_arr = _as_1d_real_array(raw_desired, "desired", min_len=len(bands), max_len=len(bands))
    desired = [float(x) for x in des_arr]
    if raw_weights is None:
        weights = [1.0] * len(bands)
    else:
        w_arr = _as_1d_real_array(raw_weights, "weights", min_len=len(bands), max_len=len(bands))
        if np.any(w_arr <= 0.0):
            raise SignalProcessingOracleError("All FIR band weights must be strictly positive.")
        weights = [float(x) for x in w_arr]
    return bands, desired, weights


def design_linear_phase_fir(params: Mapping[str, Any]) -> dict[str, Any]:
    """Subsystem 3: Linear-Phase FIR Design (Kaiser & Parks-McClellan Remez) & Verifier."""
    allowed = {
        "method",
        "num_taps",
        "filter_response",
        "passband_edge",
        "stopband_edge",
        "bands",
        "desired",
        "weights",
        "attenuation_db",
        "beta",
        "grid_density",
        "max_iter",
    }
    _check_allowed_keys(params, allowed, "design_linear_phase_fir")

    method = str(params.get("method", "remez")).strip().lower()
    if method not in ("kaiser", "remez", "parks_mcclellan"):
        raise SignalProcessingOracleError(
            f"Unsupported FIR design method {method!r}; expected 'kaiser' or 'remez' ('parks_mcclellan')."
        )
    if method == "parks_mcclellan":
        method = "remez"

    if "bands" in params:
        bands, desired, weights = _validate_fir_bands(
            params["bands"],
            params.get("desired", [1.0, 0.0]),
            params.get("weights", None),
        )
        filter_response = str(params.get("filter_response", "custom")).strip().lower()
    else:
        filter_response = str(params.get("filter_response", "lowpass")).strip().lower()
        if filter_response == "lowpass":
            fp = _as_float_range(params.get("passband_edge", 0.2), 0.0, 0.5, "passband_edge", lo_strict=True, hi_strict=True)
            fs = _as_float_range(params.get("stopband_edge", 0.28), 0.0, 0.5, "stopband_edge", lo_strict=True, hi_strict=True)
            if fs <= fp:
                raise SignalProcessingOracleError(
                    f"Lowpass filter requires passband_edge < stopband_edge (got fp={fp}, fs={fs})."
                )
            bands = [(0.0, fp), (fs, 0.5)]
            desired = [1.0, 0.0]
        elif filter_response == "highpass":
            fs = _as_float_range(params.get("stopband_edge", 0.18), 0.0, 0.5, "stopband_edge", lo_strict=True, hi_strict=True)
            fp = _as_float_range(params.get("passband_edge", 0.26), 0.0, 0.5, "passband_edge", lo_strict=True, hi_strict=True)
            if fp <= fs:
                raise SignalProcessingOracleError(
                    f"Highpass filter requires stopband_edge < passband_edge (got fs={fs}, fp={fp})."
                )
            bands = [(0.0, fs), (fp, 0.5)]
            desired = [0.0, 1.0]
        elif filter_response == "bandpass":
            bands = [(0.0, 0.12), (0.18, 0.32), (0.38, 0.5)]
            desired = [0.0, 1.0, 0.0]
        elif filter_response == "bandstop":
            bands = [(0.0, 0.14), (0.20, 0.30), (0.36, 0.5)]
            desired = [1.0, 0.0, 1.0]
        else:
            raise SignalProcessingOracleError(
                f"Unsupported filter_response {filter_response!r}; expected lowpass, highpass, bandpass, or bandstop."
            )
        raw_w = params.get("weights", None)
        if raw_w is None:
            weights = [1.0] * len(bands)
        else:
            w_arr = _as_1d_real_array(raw_w, "weights", min_len=len(bands), max_len=len(bands))
            if np.any(w_arr <= 0.0):
                raise SignalProcessingOracleError("All FIR band weights must be strictly positive.")
            weights = [float(x) for x in w_arr]

    attenuation_db = _as_float_range(params.get("attenuation_db", 50.0), 10.0, 120.0, "attenuation_db")

    if method == "kaiser":
        # Infer response type and cutoffs from bands if custom bands were given
        if filter_response == "custom":
            if len(bands) == 2 and desired[0] > desired[1]:
                filter_response = "lowpass"
            elif len(bands) == 2 and desired[0] < desired[1]:
                filter_response = "highpass"
            elif len(bands) == 3 and desired[1] > desired[0]:
                filter_response = "bandpass"
            elif len(bands) == 3 and desired[1] < desired[0]:
                filter_response = "bandstop"
            else:
                raise SignalProcessingOracleError(
                    "Kaiser window design supports lowpass, highpass, bandpass, and bandstop; use method='remez' for multiband."
                )
        trans_widths = [bands[i + 1][0] - bands[i][1] for i in range(len(bands) - 1)]
        min_df = min(trans_widths)
        cutoffs = [0.5 * (bands[i][1] + bands[i + 1][0]) for i in range(len(bands) - 1)]
        beta = (
            _as_float_range(params["beta"], 0.0, 25.0, "beta")
            if "beta" in params
            else _kaiser_beta_from_attenuation(attenuation_db)
        )
        if "num_taps" in params:
            num_taps = _as_int_range(params["num_taps"], 3, MAX_FIR_TAPS, "num_taps")
        else:
            m_est = int(math.ceil((attenuation_db - 7.95) / (2.285 * 2.0 * math.pi * min_df)))
            num_taps = max(5, m_est + 1)
            if (num_taps % 2) == 0:
                num_taps += 1
            if num_taps > MAX_FIR_TAPS:
                raise SignalProcessingOracleError(
                    f"Kaiser auto-estimated num_taps={num_taps} exceeds MAX_FIR_TAPS={MAX_FIR_TAPS}; "
                    "widen transition band or lower attenuation_db."
                )
        h = _design_kaiser_fir(num_taps, filter_response, cutoffs, beta)
        design_extra: dict[str, Any] = {
            "kaiser_beta": float(beta),
            "target_attenuation_db": float(attenuation_db),
            "cutoffs_cycles": cutoffs,
        }
        alternation_witness: dict[str, Any] | None = None
    else:
        num_taps = _as_int_range(params.get("num_taps", 31), 3, MAX_FIR_TAPS, "num_taps")
        grid_density = _as_int_range(params.get("grid_density", 24), 8, 64, "grid_density")
        max_iter = _as_int_range(params.get("max_iter", 80), 5, 200, "max_iter")
        rm = _design_remez_parks_mcclellan(
            num_taps, bands, desired, weights, grid_density=grid_density, max_iter=max_iter
        )
        h = rm["h"]
        design_extra = {
            "converged": rm["converged"],
            "iterations": rm["iterations"],
            "equiripple_delta": rm["equiripple_delta"],
            "required_alternations": rm["required_alternations"],
            "signs_strictly_alternate": rm["signs_strictly_alternate"],
            "equiripple_rel_deviation": rm["equiripple_rel_deviation"],
        }
        alternation_witness = {
            "required_alternations": rm["required_alternations"],
            "equiripple_delta": rm["equiripple_delta"],
            "freqs_cycles": rm["alternation_freqs_cycles"],
            "weighted_errors": rm["alternation_weighted_errors"],
            "signs_strictly_alternate": rm["signs_strictly_alternate"],
            "equiripple_rel_deviation": rm["equiripple_rel_deviation"],
        }

    metrics = _measure_fir_metrics(h, bands, desired)

    witness_data = {
        "method": method,
        "fir_type": metrics["fir_type"],
        "num_taps": len(h),
        "h": h.tolist(),
        "bands": [[b[0], b[1]] for b in bands],
        "desired": desired,
        "weights": weights,
        "claimed_delta_p": metrics["passband_ripple_delta_p"],
        "claimed_delta_s": metrics["stopband_ripple_delta_s"],
        "alternation_witness": alternation_witness,
    }
    witness = _make_signed_witness("fir_linear_phase", witness_data)

    return {
        "ok": True,
        "action": "design_linear_phase_fir",
        "method": method,
        "filter_response": filter_response,
        "bands": [[b[0], b[1]] for b in bands],
        "desired": desired,
        "weights": weights,
        "h": h.tolist(),
        "metrics": metrics,
        "design_diagnostics": design_extra,
        "alternation_witness": alternation_witness,
        "witness": witness,
        "tool_name": TOOL_NAME,
        "schema_version": SCHEMA_VERSION,
        "owner_sovereign": owner_sovereign_contract(),
    }


# ---------------------------------------------------------------------------
# Subsystem 4: Spectral Estimation (Welch + Slepian DPSS) & Discrete Hilbert
# ---------------------------------------------------------------------------


def _make_window(name: str, length: int) -> np.ndarray:
    n = np.arange(length, dtype=np.float64)
    key = str(name).strip().lower()
    if key in ("hann", "hanning"):
        return 0.5 - 0.5 * np.cos(2.0 * math.pi * n / float(length))
    if key == "hamming":
        return 0.54 - 0.46 * np.cos(2.0 * math.pi * n / float(length))
    if key == "blackman":
        return (
            0.42
            - 0.5 * np.cos(2.0 * math.pi * n / float(length))
            + 0.08 * np.cos(4.0 * math.pi * n / float(length))
        )
    if key in ("rectangular", "rect", "boxcar"):
        return np.ones(length, dtype=np.float64)
    raise SignalProcessingOracleError(
        f"Unsupported window {name!r}; expected hann, hamming, blackman, or rectangular."
    )


def compute_slepian_dpss_tapers(
    length: int,
    nw: float,
    num_tapers: int,
) -> dict[str, Any]:
    """Exact Slepian DPSS tapers via commuting symmetric tridiagonal eigensolver + Toeplitz-FFT concentrations."""
    if length < 4 or length > MAX_DPSS_LEN:
        raise SignalProcessingOracleError(f"DPSS length must be in [4, {MAX_DPSS_LEN}] (got {length}).")
    if nw < 0.5 or nw >= 0.5 * float(length):
        raise SignalProcessingOracleError(
            f"Time-half-bandwidth product NW={nw} must lie in [0.5, N/2={0.5 * length})."
        )
    if num_tapers < 1 or num_tapers > min(MAX_DPSS_TAPERS, length - 1):
        raise SignalProcessingOracleError(
            f"num_tapers={num_tapers} out of allowed range [1, {min(MAX_DPSS_TAPERS, length - 1)}]."
        )

    N = length
    W = float(nw) / float(N)
    n = np.arange(N, dtype=np.float64)
    diag = ((0.5 * float(N - 1) - n) ** 2) * math.cos(2.0 * math.pi * W)
    off = 0.5 * np.arange(1, N, dtype=np.float64) * (float(N) - np.arange(1, N, dtype=np.float64))
    T = np.diag(diag) + np.diag(off, 1) + np.diag(off, -1)
    evals, evecs = np.linalg.eigh(T)
    top_idx = np.argsort(evals)[::-1][:num_tapers]
    V = evecs[:, top_idx].T.copy()

    # Enforce canonical Slepian symmetry/antisymmetry & polarity
    parity_errs: list[float] = []
    for k in range(num_tapers):
        v = V[k]
        if (k % 2) == 0:
            parity_errs.append(float(np.linalg.norm(v - v[::-1])))
            v = 0.5 * (v + v[::-1])
            if float(np.sum(v)) < 0.0:
                v = -v
        else:
            parity_errs.append(float(np.linalg.norm(v + v[::-1])))
            v = 0.5 * (v - v[::-1])
            if float(np.dot(0.5 * float(N - 1) - n, v)) < 0.0:
                v = -v
        V[k] = v / float(np.linalg.norm(v))

    # Exact Dirichlet concentration eigenvalues lambda_k = v_k^T C v_k via Toeplitz linear convolution
    lags = np.arange(-(N - 1), N, dtype=np.float64)
    ker = 2.0 * W * np.sinc(2.0 * W * lags)
    L_fft = 1 << (2 * N - 1).bit_length()
    K_fft = np.fft.rfft(ker, n=L_fft)
    concentrations: list[float] = []
    dirichlet_eig_res: list[float] = []
    for k in range(num_tapers):
        Cv = np.fft.irfft(K_fft * np.fft.rfft(V[k], n=L_fft), n=L_fft)[N - 1 : 2 * N - 1]
        lam = float(np.dot(V[k], Cv))
        concentrations.append(lam)
        dirichlet_eig_res.append(float(np.linalg.norm(Cv - lam * V[k])))

    ortho_err = float(np.linalg.norm(V @ V.T - np.eye(num_tapers), ord="fro"))
    return {
        "tapers": V,
        "concentrations": concentrations,
        "dirichlet_eig_residuals": dirichlet_eig_res,
        "max_dirichlet_eig_residual": float(max(dirichlet_eig_res)),
        "orthonormality_err_fro": ortho_err,
        "max_parity_err": float(max(parity_errs)),
        "W": W,
    }


def _compute_welch_psd(
    x: np.ndarray,
    *,
    fs: float,
    nperseg: int,
    noverlap: int,
    window_name: str,
    detrend: str = "none",
) -> dict[str, Any]:
    """Welch overlapping-window PSD with exact Parseval conservation witness."""
    N = len(x)
    if nperseg < 4 or nperseg > N:
        raise SignalProcessingOracleError(f"nperseg={nperseg} must satisfy 4 <= nperseg <= len(x)={N}.")
    if noverlap < 0 or noverlap >= nperseg:
        raise SignalProcessingOracleError(f"noverlap={noverlap} must satisfy 0 <= noverlap < nperseg={nperseg}.")
    step = nperseg - noverlap
    w = _make_window(window_name, nperseg)
    U = float(np.dot(w, w))
    if U <= 1e-15:
        raise SignalProcessingOracleError("Window energy is zero.")

    starts = list(range(0, N - nperseg + 1, step))
    K = len(starts)
    psd_2sided = np.zeros(nperseg, dtype=np.float64)
    time_powers: list[float] = []
    freq_powers: list[float] = []
    df = fs / float(nperseg)

    for s in starts:
        seg = x[s : s + nperseg].copy()
        if detrend == "constant":
            seg = seg - float(np.mean(seg))
        wseg = w * seg
        X_k = np.fft.fft(wseg)
        P_k = (np.abs(X_k) ** 2) / (fs * U)
        psd_2sided += P_k
        tp = float(np.dot(wseg, wseg)) / U
        fp = float(df * np.sum(P_k))
        time_powers.append(tp)
        freq_powers.append(fp)

    psd_2sided /= float(K)
    avg_time_power = float(np.mean(time_powers))
    avg_freq_power = float(df * np.sum(psd_2sided))
    welch_parseval_abs_err = float(abs(avg_time_power - avg_freq_power))
    welch_parseval_rel_err = float(welch_parseval_abs_err / max(avg_time_power, 1e-15))

    # One-sided PSD for real signal
    n_onesided = nperseg // 2 + 1
    freqs_1sided = np.fft.rfftfreq(nperseg, d=1.0 / fs)
    psd_1sided = psd_2sided[:n_onesided].copy()
    if (nperseg % 2) == 0:
        psd_1sided[1:-1] *= 2.0
    else:
        psd_1sided[1:] *= 2.0
    onesided_freq_power = float(df * np.sum(psd_1sided))
    onesided_parseval_rel_err = float(abs(avg_time_power - onesided_freq_power) / max(avg_time_power, 1e-15))

    peak_idx = int(np.argmax(psd_1sided))
    return {
        "window": window_name,
        "nperseg": nperseg,
        "noverlap": noverlap,
        "num_segments": K,
        "df_hz": df,
        "freqs_onesided_hz": freqs_1sided.tolist(),
        "psd_onesided": psd_1sided.tolist(),
        "peak_freq_hz": float(freqs_1sided[peak_idx]),
        "peak_psd": float(psd_1sided[peak_idx]),
        "windowed_time_power": avg_time_power,
        "psd_integrated_power_2sided": avg_freq_power,
        "psd_integrated_power_1sided": onesided_freq_power,
        "parseval_abs_err": welch_parseval_abs_err,
        "parseval_rel_err": welch_parseval_rel_err,
        "onesided_parseval_rel_err": onesided_parseval_rel_err,
    }


def _compute_multitaper_psd(
    x: np.ndarray,
    *,
    fs: float,
    nw: float,
    num_tapers: int,
) -> dict[str, Any]:
    """Thomson/Slepian DPSS multitaper PSD with exact Parseval conservation witness."""
    N = len(x)
    dpss = compute_slepian_dpss_tapers(N, nw, num_tapers)
    V = dpss["tapers"]
    conc = np.asarray(dpss["concentrations"], dtype=np.float64)
    w_k = conc / float(np.sum(conc))
    df = fs / float(N)

    psd_2sided = np.zeros(N, dtype=np.float64)
    weighted_time_power = 0.0
    per_taper_parseval_errs: list[float] = []
    for k in range(num_tapers):
        vk = V[k]
        wx = vk * x
        Xk = np.fft.fft(wx)
        Sk = (np.abs(Xk) ** 2) / fs
        tp_k = float(np.dot(wx, wx))
        fp_k = float(df * np.sum(Sk))
        per_taper_parseval_errs.append(abs(tp_k - fp_k) / max(tp_k, 1e-15))
        psd_2sided += w_k[k] * Sk
        weighted_time_power += w_k[k] * tp_k

    mt_freq_power = float(df * np.sum(psd_2sided))
    mt_parseval_abs_err = float(abs(weighted_time_power - mt_freq_power))
    mt_parseval_rel_err = float(mt_parseval_abs_err / max(weighted_time_power, 1e-15))

    n_onesided = N // 2 + 1
    freqs_1sided = np.fft.rfftfreq(N, d=1.0 / fs)
    psd_1sided = psd_2sided[:n_onesided].copy()
    if (N % 2) == 0:
        psd_1sided[1:-1] *= 2.0
    else:
        psd_1sided[1:] *= 2.0
    onesided_power = float(df * np.sum(psd_1sided))
    peak_idx = int(np.argmax(psd_1sided))

    return {
        "nw": float(nw),
        "num_tapers": num_tapers,
        "df_hz": df,
        "taper_weights": w_k.tolist(),
        "concentrations": dpss["concentrations"],
        "max_dirichlet_eig_residual": dpss["max_dirichlet_eig_residual"],
        "orthonormality_err_fro": dpss["orthonormality_err_fro"],
        "max_parity_err": dpss["max_parity_err"],
        "freqs_onesided_hz": freqs_1sided.tolist(),
        "psd_onesided": psd_1sided.tolist(),
        "peak_freq_hz": float(freqs_1sided[peak_idx]),
        "peak_psd": float(psd_1sided[peak_idx]),
        "weighted_tapered_time_power": weighted_time_power,
        "psd_integrated_power_2sided": mt_freq_power,
        "psd_integrated_power_1sided": onesided_power,
        "parseval_abs_err": mt_parseval_abs_err,
        "parseval_rel_err": mt_parseval_rel_err,
        "max_per_taper_parseval_rel_err": float(max(per_taper_parseval_errs)),
        "tapers_matrix": V.tolist(),
    }


def compute_discrete_hilbert_analytic(x: np.ndarray, *, fs: float = 1.0) -> dict[str, Any]:
    """Marple (1999) FFT-based discrete Hilbert analytic signal z[n] = x[n] + j x_hat[n]."""
    N = len(x)
    if N < 2:
        raise SignalProcessingOracleError(f"Discrete Hilbert transform requires len(x) >= 2 (got {N}).")
    X = np.fft.fft(x)
    H = np.zeros(N, dtype=np.float64)
    H[0] = 1.0
    if (N % 2) == 0:
        H[N // 2] = 1.0
        H[1 : N // 2] = 2.0
    else:
        H[1 : (N + 1) // 2] = 2.0
    z = np.fft.ifft(X * H)
    xr = np.real(z)
    xh = np.imag(z)

    real_preservation_err = float(np.max(np.abs(xr - x)))
    quad_inner = float(np.dot(x, xh))
    sig_energy = float(np.dot(x, x))
    quad_rel_err = float(abs(quad_inner) / max(sig_energy, 1e-15))

    # Exact discrete Hilbert energy identity:
    # ||x_hat||^2 = ||x||^2 - |X[0]|^2 / N - (|X[N/2]|^2 / N if N even)
    dc_energy = float(abs(X[0]) ** 2) / float(N)
    nyq_energy = (float(abs(X[N // 2]) ** 2) / float(N)) if (N % 2) == 0 else 0.0
    expected_xh_energy = max(sig_energy - dc_energy - nyq_energy, 0.0)
    actual_xh_energy = float(np.dot(xh, xh))
    energy_identity_err = float(abs(actual_xh_energy - expected_xh_energy) / max(sig_energy, 1e-15))

    envelope = np.abs(z)
    phase_unwrapped = np.unwrap(np.angle(z))
    # Instantaneous frequency via Hermitian adjacent-sample product arg(z[n+1] * conj(z[n])) * fs / (2*pi)
    inst_freq_hz = (np.angle(z[1:] * np.conj(z[:-1])) / (2.0 * math.pi)) * fs

    return {
        "analytic_real": xr.tolist(),
        "analytic_imag": xh.tolist(),
        "envelope": envelope.tolist(),
        "phase_unwrapped_rad": phase_unwrapped.tolist(),
        "inst_freq_hz": inst_freq_hz.tolist(),
        "real_preservation_err": real_preservation_err,
        "quadrature_inner_product": quad_inner,
        "quadrature_rel_err": quad_rel_err,
        "signal_energy": sig_energy,
        "hilbert_energy": actual_xh_energy,
        "expected_hilbert_energy": expected_xh_energy,
        "analytic_energy_identity_rel_err": energy_identity_err,
    }


def spectral_psd_and_hilbert_analytic(params: Mapping[str, Any]) -> dict[str, Any]:
    """Subsystem 4: Welch PSD, Thomson/Slepian DPSS Multitaper, Parseval & Discrete Hilbert Oracle."""
    allowed = {
        "signal",
        "fs",
        "nperseg",
        "noverlap",
        "window",
        "detrend",
        "compute_multitaper",
        "nw",
        "num_tapers",
        "signal_length",
        "seed",
    }
    _check_allowed_keys(params, allowed, "spectral_psd_and_hilbert_analytic")

    fs = _as_float_range(params.get("fs", 256.0), 1e-6, 1e9, "fs")
    window_name = str(params.get("window", "hann")).strip().lower()
    detrend = str(params.get("detrend", "none")).strip().lower()
    if detrend not in ("none", "constant"):
        raise SignalProcessingOracleError(f"Unsupported detrend {detrend!r}; expected 'none' or 'constant'.")
    compute_mt = _as_bool(params.get("compute_multitaper", True), "compute_multitaper")

    if "signal" in params:
        x = _as_1d_real_array(params["signal"], "signal", min_len=8, max_len=MAX_SIGNAL_LEN)
    else:
        n_sig = _as_int_range(params.get("signal_length", 256), 8, MAX_SIGNAL_LEN, "signal_length")
        t = np.arange(n_sig, dtype=np.float64) / fs
        # Deterministic AM + dual-tone signal
        env = 1.0 + 0.4 * np.cos(2.0 * math.pi * 2.0 * t)
        x = env * np.cos(2.0 * math.pi * 32.0 * t)

    N = len(x)
    # Full-signal unwindowed DFT Parseval identity
    X_full = np.fft.fft(x)
    full_time_energy = float(np.dot(x, x))
    full_freq_energy = float(np.sum(np.abs(X_full) ** 2)) / float(N)
    full_dft_parseval_rel_err = float(abs(full_time_energy - full_freq_energy) / max(full_time_energy, 1e-15))

    nperseg_default = min(N, max(8, N // 2))
    nperseg = _as_int_range(params.get("nperseg", nperseg_default), 4, N, "nperseg")
    noverlap = _as_int_range(params.get("noverlap", nperseg // 2), 0, nperseg - 1, "noverlap")
    welch = _compute_welch_psd(
        x, fs=fs, nperseg=nperseg, noverlap=noverlap, window_name=window_name, detrend=detrend
    )

    multitaper: dict[str, Any] | None = None
    if compute_mt:
        if N > MAX_DPSS_LEN:
            raise SignalProcessingOracleError(
                f"Multitaper DPSS supports signal length <= {MAX_DPSS_LEN} (got {N}); "
                "set compute_multitaper=False for larger signals."
            )
        nw_default = min(3.5, max(1.5, 0.1 * float(N)))
        nw = _as_float_range(params.get("nw", nw_default), 0.5, 0.49 * float(N), "nw")
        k_default = max(1, min(int(math.floor(2.0 * nw)) - 1, N - 1, MAX_DPSS_TAPERS))
        num_tapers = _as_int_range(params.get("num_tapers", k_default), 1, min(MAX_DPSS_TAPERS, N - 1), "num_tapers")
        multitaper = _compute_multitaper_psd(x, fs=fs, nw=nw, num_tapers=num_tapers)

    hilbert = compute_discrete_hilbert_analytic(x, fs=fs)

    # Keep witness compact while preserving all arrays needed for independent re-verification
    mt_witness: dict[str, Any] | None = None
    if multitaper is not None:
        mt_witness = {
            "nw": multitaper["nw"],
            "num_tapers": multitaper["num_tapers"],
            "df_hz": multitaper["df_hz"],
            "taper_weights": multitaper["taper_weights"],
            "concentrations": multitaper["concentrations"],
            "psd_onesided": multitaper["psd_onesided"],
            "tapers_matrix": multitaper["tapers_matrix"],
        }

    witness_data = {
        "fs": fs,
        "signal": x.tolist(),
        "welch": {
            "window": welch["window"],
            "nperseg": welch["nperseg"],
            "noverlap": welch["noverlap"],
            "detrend": detrend,
            "df_hz": welch["df_hz"],
            "psd_onesided": welch["psd_onesided"],
            "windowed_time_power": welch["windowed_time_power"],
        },
        "multitaper": mt_witness,
        "hilbert": {
            "analytic_real": hilbert["analytic_real"],
            "analytic_imag": hilbert["analytic_imag"],
        },
    }
    witness = _make_signed_witness("spectral_psd_hilbert", witness_data)

    # Return compact multitaper summary (without huge tapers_matrix duplicated outside witness)
    mt_out = None
    if multitaper is not None:
        mt_out = {k: v for k, v in multitaper.items() if k != "tapers_matrix"}

    return {
        "ok": True,
        "action": "spectral_psd_and_hilbert_analytic",
        "fs": fs,
        "signal_length": N,
        "full_dft_parseval": {
            "time_energy": full_time_energy,
            "freq_energy": full_freq_energy,
            "rel_err": full_dft_parseval_rel_err,
        },
        "welch": welch,
        "multitaper": mt_out,
        "hilbert": hilbert,
        "witness": witness,
        "tool_name": TOOL_NAME,
        "schema_version": SCHEMA_VERSION,
        "owner_sovereign": owner_sovereign_contract(),
    }


# ---------------------------------------------------------------------------
# Subsystem 5: Discrete-Time Kalman Filter (Joseph Form) + RTS Smoother
# ---------------------------------------------------------------------------


def kalman_rts_signal_smoother(params: Mapping[str, Any]) -> dict[str, Any]:
    """Subsystem 5: Joseph-Form Kalman Filter & Rauch-Tung-Striebel Fixed-Interval Smoother."""
    allowed = {
        "A",
        "H",
        "Q",
        "R",
        "x0",
        "P0",
        "observations",
        "num_steps",
        "dt",
        "process_noise_std",
        "meas_noise_std",
        "seed",
    }
    _check_allowed_keys(params, allowed, "kalman_rts_signal_smoother")

    has_custom = any(k in params for k in ("A", "H", "Q", "R", "observations"))
    true_states: np.ndarray | None = None

    if has_custom:
        for req in ("A", "H", "Q", "R", "observations"):
            if req not in params:
                raise SignalProcessingOracleError(f"Custom Kalman smoother requires '{req}'.")
        A = _as_2d_real_array(params["A"], "A", min_rows=1, max_rows=MAX_KALMAN_DIM, min_cols=1, max_cols=MAX_KALMAN_DIM)
        n = A.shape[0]
        if A.shape[1] != n:
            raise SignalProcessingOracleError("State transition matrix A must be square.")
        H = _as_2d_real_array(params["H"], "H", min_rows=1, max_rows=MAX_KALMAN_DIM, min_cols=n, max_cols=n)
        m = H.shape[0]
        Q = _as_2d_real_array(params["Q"], "Q", min_rows=n, max_rows=n, min_cols=n, max_cols=n)
        R = _as_2d_real_array(params["R"], "R", min_rows=m, max_rows=m, min_cols=m, max_cols=m)
        Y = _as_2d_real_array(params["observations"], "observations", min_rows=2, max_rows=MAX_KALMAN_STEPS, min_cols=m, max_cols=m)
        T_steps = Y.shape[0]
        x0 = (
            _as_1d_real_array(params["x0"], "x0", min_len=n, max_len=n)
            if "x0" in params
            else np.zeros(n, dtype=np.float64)
        )
        P0 = (
            _as_2d_real_array(params["P0"], "P0", min_rows=n, max_rows=n, min_cols=n, max_cols=n)
            if "P0" in params
            else np.eye(n, dtype=np.float64)
        )
    else:
        T_steps = _as_int_range(params.get("num_steps", 80), 4, MAX_KALMAN_STEPS, "num_steps")
        dt = _as_float_range(params.get("dt", 0.1), 1e-4, 10.0, "dt")
        q_std = _as_float_range(params.get("process_noise_std", 0.2), 1e-6, 1e3, "process_noise_std")
        r_std = _as_float_range(params.get("meas_noise_std", 0.8), 1e-6, 1e3, "meas_noise_std")
        seed = _as_int_range(params.get("seed", DEFAULT_SEED), 0, (1 << 31) - 1, "seed")
        rng = np.random.default_rng(seed)

        # 2-state constant-velocity tracking model
        A = np.array([[1.0, dt], [0.0, 1.0]], dtype=np.float64)
        H = np.array([[1.0, 0.0]], dtype=np.float64)
        G_q = np.array([[0.5 * dt * dt], [dt]], dtype=np.float64)
        Q = (q_std ** 2) * (G_q @ G_q.T) + 1e-8 * np.eye(2)
        R = np.array([[r_std ** 2]], dtype=np.float64)
        n, m = 2, 1
        x0 = np.array([0.0, 1.0], dtype=np.float64)
        P0 = np.diag([2.0, 1.0])

        true_states = np.zeros((T_steps, n), dtype=np.float64)
        Y = np.zeros((T_steps, m), dtype=np.float64)
        x_cur = np.array([0.0, 1.0], dtype=np.float64)
        L_q = np.linalg.cholesky(0.5 * (Q + Q.T))
        for k in range(T_steps):
            x_cur = A @ x_cur + L_q @ rng.standard_normal(n)
            true_states[k] = x_cur
            Y[k] = H @ x_cur + r_std * rng.standard_normal(m)

    # Validate covariance symmetry & PSD/PD
    for mat_name, mat, strict_pd in (("Q", Q, False), ("R", R, True), ("P0", P0, False)):
        if float(np.max(np.abs(mat - mat.T))) > 1e-8:
            raise SignalProcessingOracleError(f"Covariance matrix {mat_name} must be symmetric.")
        min_ev = float(np.min(np.linalg.eigvalsh(0.5 * (mat + mat.T))))
        if (strict_pd and min_ev <= 1e-14) or (not strict_pd and min_ev < -1e-12):
            raise SignalProcessingOracleError(
                f"Covariance matrix {mat_name} fails {'PD' if strict_pd else 'PSD'} check (min_eig={min_ev:.3e})."
            )
    Q = 0.5 * (Q + Q.T)
    R = 0.5 * (R + R.T)
    P0 = 0.5 * (P0 + P0.T)

    # Forward Kalman Filter with Joseph-form covariance update
    I_n = np.eye(n, dtype=np.float64)
    x_pred = np.zeros((T_steps, n), dtype=np.float64)
    P_pred = np.zeros((T_steps, n, n), dtype=np.float64)
    x_filt = np.zeros((T_steps, n), dtype=np.float64)
    P_filt = np.zeros((T_steps, n, n), dtype=np.float64)
    innovs = np.zeros((T_steps, m), dtype=np.float64)
    nis_vals = np.zeros(T_steps, dtype=np.float64)

    x_prev = x0.copy()
    P_prev = P0.copy()
    max_sym_err = 0.0
    min_eig_all = float("inf")

    for k in range(T_steps):
        xp = A @ x_prev
        Pp = A @ P_prev @ A.T + Q
        Pp = 0.5 * (Pp + Pp.T)
        S = H @ Pp @ H.T + R
        S = 0.5 * (S + S.T)
        K = np.linalg.solve(S, H @ Pp).T  # Pp H^T S^{-1}
        v = Y[k] - H @ xp
        xf = xp + K @ v
        # Numerically stable Joseph form: (I - K H) P_pred (I - K H)^T + K R K^T
        IKH = I_n - K @ H
        Pf = IKH @ Pp @ IKH.T + K @ R @ K.T
        max_sym_err = max(max_sym_err, float(np.max(np.abs(Pf - Pf.T))))
        Pf = 0.5 * (Pf + Pf.T)
        min_eig_all = min(min_eig_all, float(np.min(np.linalg.eigvalsh(Pf))))

        x_pred[k] = xp
        P_pred[k] = Pp
        x_filt[k] = xf
        P_filt[k] = Pf
        innovs[k] = v
        nis_vals[k] = float(v @ np.linalg.solve(S, v))
        x_prev = xf
        P_prev = Pf

    # Backward Rauch-Tung-Striebel (RTS) Smoother
    x_smooth = np.zeros((T_steps, n), dtype=np.float64)
    P_smooth = np.zeros((T_steps, n, n), dtype=np.float64)
    x_smooth[-1] = x_filt[-1]
    P_smooth[-1] = P_filt[-1]

    min_pred_minus_filt = float("inf")
    min_filt_minus_smooth = float("inf")
    for k in range(T_steps):
        diff_pf = 0.5 * ((P_pred[k] - P_filt[k]) + (P_pred[k] - P_filt[k]).T)
        min_pred_minus_filt = min(min_pred_minus_filt, float(np.min(np.linalg.eigvalsh(diff_pf))))

    for k in range(T_steps - 2, -1, -1):
        # RTS smoother gain: C_k = P_{k|k} A^T P_{k+1|k}^{-1}
        C_k = np.linalg.solve(P_pred[k + 1], A @ P_filt[k]).T
        x_smooth[k] = x_filt[k] + C_k @ (x_smooth[k + 1] - x_pred[k + 1])
        Ps = P_filt[k] + C_k @ (P_smooth[k + 1] - P_pred[k + 1]) @ C_k.T
        max_sym_err = max(max_sym_err, float(np.max(np.abs(Ps - Ps.T))))
        Ps = 0.5 * (Ps + Ps.T)
        min_eig_all = min(min_eig_all, float(np.min(np.linalg.eigvalsh(Ps))))
        P_smooth[k] = Ps

    for k in range(T_steps):
        diff_fs = 0.5 * ((P_filt[k] - P_smooth[k]) + (P_filt[k] - P_smooth[k]).T)
        min_filt_minus_smooth = min(min_filt_minus_smooth, float(np.min(np.linalg.eigvalsh(diff_fs))))

    rmse_report: dict[str, float] = {}
    if true_states is not None:
        raw_obs_rmse = float(np.sqrt(np.mean((Y[:, 0] - true_states[:, 0]) ** 2)))
        filt_pos_rmse = float(np.sqrt(np.mean((x_filt[:, 0] - true_states[:, 0]) ** 2)))
        smooth_pos_rmse = float(np.sqrt(np.mean((x_smooth[:, 0] - true_states[:, 0]) ** 2)))
        rmse_report = {
            "raw_obs_pos_rmse": raw_obs_rmse,
            "filtered_pos_rmse": filt_pos_rmse,
            "smoothed_pos_rmse": smooth_pos_rmse,
            "smoothing_beats_filter": bool(smooth_pos_rmse <= filt_pos_rmse),
            "smoothing_beats_raw": bool(smooth_pos_rmse < raw_obs_rmse),
        }

    # Checkpoints of covariances at first, middle, and penultimate steps for independent verification
    chk_idxs = sorted(set([0, T_steps // 2, max(0, T_steps - 2)]))
    witness_data = {
        "state_dim": n,
        "obs_dim": m,
        "num_steps": T_steps,
        "checkpoint_indices": chk_idxs,
        "P_pred_checkpoints": [P_pred[i].tolist() for i in chk_idxs],
        "P_filt_checkpoints": [P_filt[i].tolist() for i in chk_idxs],
        "P_smooth_checkpoints": [P_smooth[i].tolist() for i in chk_idxs],
        "mean_nis": float(np.mean(nis_vals)),
    }
    witness = _make_signed_witness("kalman_rts_smoother", witness_data)

    return {
        "ok": True,
        "action": "kalman_rts_signal_smoother",
        "state_dim": n,
        "obs_dim": m,
        "num_steps": T_steps,
        "max_covariance_symmetry_err": max_sym_err,
        "min_covariance_eigenvalue": min_eig_all,
        "min_eig_P_pred_minus_P_filt": min_pred_minus_filt,
        "min_eig_P_filt_minus_P_smooth": min_filt_minus_smooth,
        "covariance_monotonicity_verified": bool(min_pred_minus_filt >= -1e-11 and min_filt_minus_smooth >= -1e-11),
        "mean_nis": float(np.mean(nis_vals)),
        "expected_nis": float(m),
        "filtered_states_final": x_filt[-1].tolist(),
        "smoothed_states_initial": x_smooth[0].tolist(),
        "rmse_report": rmse_report,
        "witness": witness,
        "tool_name": TOOL_NAME,
        "schema_version": SCHEMA_VERSION,
        "owner_sovereign": owner_sovereign_contract(),
    }


# ---------------------------------------------------------------------------
# Subsystem 6: Independent Machine-Checked Witness Verifier
# ---------------------------------------------------------------------------


def verify_signal_processing_witness(witness: Any) -> dict[str, Any]:
    """Independent machine-checked verifier for all Tool #160 witnesses.

    Verifies BOTH canonical SHA-256 integrity (constant-time `hmac.compare_digest`)
    AND independent re-verification of all mathematical identities directly from
    raw serialized arrays (catching both digest tampering AND forged math).
    """
    reasons: list[str] = []
    checks: dict[str, bool] = {}

    if not isinstance(witness, Mapping):
        return {
            "ok": True,
            "valid": False,
            "witness_type": None,
            "checks": {},
            "reasons": ["Witness must be a JSON object/mapping."],
            "tool_name": TOOL_NAME,
            "schema_version": SCHEMA_VERSION,
            "owner_sovereign": owner_sovereign_contract(),
        }

    # 1. Schema & SHA-256 digest check
    schema_ok = witness.get("schema_version") == WITNESS_SCHEMA_VERSION
    checks["schema_version_ok"] = schema_ok
    if not schema_ok:
        reasons.append(f"Unexpected witness schema_version: {witness.get('schema_version')!r}.")

    wtype = witness.get("witness_type")
    data = witness.get("data")
    if not isinstance(wtype, str) or not isinstance(data, Mapping):
        checks["structure_ok"] = False
        reasons.append("Witness missing string 'witness_type' or mapping 'data'.")
        return {
            "ok": True,
            "valid": False,
            "witness_type": wtype if isinstance(wtype, str) else None,
            "checks": checks,
            "reasons": reasons,
            "tool_name": TOOL_NAME,
            "schema_version": SCHEMA_VERSION,
            "owner_sovereign": owner_sovereign_contract(),
        }
    checks["structure_ok"] = True

    claimed_sha = witness.get("witness_sha256", witness.get("sha256"))
    if not isinstance(claimed_sha, str) or len(claimed_sha) != 64:
        checks["sha256_ok"] = False
        reasons.append("Missing or malformed 64-hex SHA-256 witness digest.")
    else:
        try:
            body = {
                "schema_version": witness.get("schema_version"),
                "tool_name": witness.get("tool_name"),
                "tool_number": witness.get("tool_number"),
                "witness_type": wtype,
                "data": _sanitize_for_strict_json(data),
            }
            recomputed = _sha256_canonical(body)
            sha_ok = hmac.compare_digest(recomputed, claimed_sha)
            if "sha256" in witness and isinstance(witness["sha256"], str):
                sha_ok = sha_ok and hmac.compare_digest(recomputed, witness["sha256"])
        except Exception as exc:
            sha_ok = False
            reasons.append(f"Non-canonical/non-finite witness data: {exc}")
        checks["sha256_ok"] = sha_ok
        if not sha_ok:
            reasons.append("Witness SHA-256 digest mismatch (tampering detected).")

    # 2. Independent domain math verification (always runs even if digest failed, to expose math forgery too)
    try:
        if wtype == "music_esprit_subspace":
            M_eff = int(data["effective_subspace_dim"])
            p = int(data["num_sources"])
            R = np.asarray(data["R_real"], dtype=np.float64) + 1j * np.asarray(data["R_imag"], dtype=np.float64)
            U_s = np.asarray(data["U_s_real"], dtype=np.float64) + 1j * np.asarray(data["U_s_imag"], dtype=np.float64)
            U_n = np.asarray(data["U_n_real"], dtype=np.float64) + 1j * np.asarray(data["U_n_imag"], dtype=np.float64)
            crlb_det = np.asarray(data["crlb_det_rad2"], dtype=np.float64)

            checks["shapes_ok"] = (
                R.shape == (M_eff, M_eff)
                and U_s.shape == (M_eff, p)
                and U_n.shape == (M_eff, M_eff - p)
                and crlb_det.shape == (p, p)
                and 1 <= p < M_eff
            )
            if checks["shapes_ok"]:
                checks["R_hermitian"] = bool(float(np.max(np.abs(R - R.conj().T))) < 1e-10)
                checks["Us_Un_orthogonal"] = bool(float(np.linalg.norm(U_s.conj().T @ U_n, ord="fro")) < 1e-10)
                checks["Us_orthonormal"] = bool(
                    float(np.linalg.norm(U_s.conj().T @ U_s - np.eye(p), ord="fro")) < 1e-10
                )
                checks["Un_orthonormal"] = bool(
                    float(np.linalg.norm(U_n.conj().T @ U_n - np.eye(M_eff - p), ord="fro")) < 1e-10
                )
                checks["subspace_completeness"] = bool(
                    float(np.linalg.norm(U_s @ U_s.conj().T + U_n @ U_n.conj().T - np.eye(M_eff), ord="fro")) < 1e-10
                )
                crlb_sym = float(np.max(np.abs(crlb_det - crlb_det.T)))
                crlb_min_eig = float(np.min(np.linalg.eigvalsh(0.5 * (crlb_det + crlb_det.T))))
                checks["crlb_symmetric_pd"] = bool(crlb_sym < 1e-10 and crlb_min_eig > 0.0)
                if data.get("mode") == "ula_doa":
                    ang = np.asarray(data["root_music_angles_deg"], dtype=np.float64)
                    checks["angles_in_bounds"] = bool(len(ang) == p and np.all(ang >= -90.0) and np.all(ang <= 90.0))
                else:
                    fr = np.asarray(data["root_music_freqs_cycles"], dtype=np.float64)
                    checks["freqs_in_nyquist"] = bool(len(fr) == p and np.all(np.abs(fr) <= 0.5))

        elif wtype == "wavelet_dwt_qmf":
            h = np.asarray(data["h"], dtype=np.float64)
            g = np.asarray(data["g"], dtype=np.float64)
            x = np.asarray(data["signal"], dtype=np.float64)
            cA = np.asarray(data["cA"], dtype=np.float64)
            cD_list = [np.asarray(d, dtype=np.float64) for d in data["cD"]]
            x_rec = np.asarray(data["reconstructed"], dtype=np.float64)
            mode = str(data["mode"])
            num_vm = int(data["num_vanishing_moments"])
            level_lengths = [int(v) for v in data["level_lengths"]]

            qmf_check = verify_qmf_filter_identities(h, g, num_vm)
            checks["qmf_mirror_exact"] = bool(qmf_check["qmf_mirror_err"] < 1e-12)
            checks["double_shift_orthogonality"] = bool(
                qmf_check["double_shift_hh_err"] < 1e-12
                and qmf_check["double_shift_gg_err"] < 1e-12
                and qmf_check["double_shift_hg_err"] < 1e-12
            )
            checks["vanishing_moments_exact"] = bool(qmf_check["max_vanishing_moment_err"] < 1e-11)
            checks["power_complementarity"] = bool(qmf_check["power_complementarity_err"] < 1e-12)

            # Independently re-run IDWT from (cA, cD_list)
            x_recomputed = multilevel_idwt(cA, cD_list, h, g, mode=mode, lengths=level_lengths)
            checks["perfect_reconstruction_claimed"] = bool(float(np.max(np.abs(x - x_rec))) < 1e-12)
            checks["perfect_reconstruction_recomputed"] = bool(float(np.max(np.abs(x - x_recomputed))) < 1e-12)

            if bool(data.get("exact_parseval_expected", False)):
                e_sig = float(np.dot(x, x))
                e_coeff = float(np.dot(cA, cA)) + sum(float(np.dot(d, d)) for d in cD_list)
                checks["parseval_energy_conservation"] = bool(
                    abs(e_sig - e_coeff) / max(e_sig, 1e-15) < 1e-12
                )

        elif wtype == "fir_linear_phase":
            h = np.asarray(data["h"], dtype=np.float64)
            bands = [(float(b[0]), float(b[1])) for b in data["bands"]]
            desired = [float(v) for v in data["desired"]]
            weights = [float(v) for v in data["weights"]]
            metrics = _measure_fir_metrics(h, bands, desired)

            checks["symmetry_exact"] = bool(metrics["symmetry_err"] < 1e-13)
            checks["constant_group_delay"] = bool(metrics["passband_group_delay_max_err"] < 1e-10)
            checks["delta_p_parity"] = bool(
                abs(metrics["passband_ripple_delta_p"] - float(data["claimed_delta_p"])) < 1e-6
            )
            checks["delta_s_parity"] = bool(
                abs(metrics["stopband_ripple_delta_s"] - float(data["claimed_delta_s"])) < 1e-6
            )
            alt_w = data.get("alternation_witness")
            if alt_w is not None:
                freqs = np.asarray(alt_w["freqs_cycles"], dtype=np.float64)
                req_alt = int(alt_w["required_alternations"])
                delta_claimed = float(alt_w["equiripple_delta"])
                om = 2.0 * math.pi * freqs
                A_ext, _ = _evaluate_linear_phase_fir(h, om)
                # Map each extremal freq to its band's desired & weight
                D_ext = np.zeros_like(freqs)
                W_ext = np.zeros_like(freqs)
                in_bands = True
                for i, fv in enumerate(freqs):
                    matched = False
                    for (f1, f2), dv, wv in zip(bands, desired, weights):
                        if f1 - 1e-7 <= fv <= f2 + 1e-7:
                            D_ext[i] = dv
                            W_ext[i] = wv
                            matched = True
                            break
                    if not matched:
                        in_bands = False
                E_ext = W_ext * (D_ext - A_ext)
                strictly_ordered = bool(len(freqs) >= req_alt and np.all(np.diff(freqs) > 0.0))
                signs_alt = bool(
                    len(E_ext) >= req_alt and all(float(E_ext[i] * E_ext[i + 1]) < 0.0 for i in range(len(E_ext) - 1))
                )
                equi_ok = bool(
                    delta_claimed > 0.0
                    and float(np.max(np.abs(np.abs(E_ext) - delta_claimed))) / delta_claimed < 1e-3
                )
                checks["chebyshev_alternation_theorem"] = bool(in_bands and strictly_ordered and signs_alt and equi_ok)

        elif wtype == "spectral_psd_hilbert":
            fs = float(data["fs"])
            x = np.asarray(data["signal"], dtype=np.float64)
            # Re-verify Welch PSD & Parseval
            w_info = data["welch"]
            w_re = _compute_welch_psd(
                x,
                fs=fs,
                nperseg=int(w_info["nperseg"]),
                noverlap=int(w_info["noverlap"]),
                window_name=str(w_info["window"]),
                detrend=str(w_info.get("detrend", "none")),
            )
            claimed_psd = np.asarray(w_info["psd_onesided"], dtype=np.float64)
            re_psd = np.asarray(w_re["psd_onesided"], dtype=np.float64)
            checks["welch_psd_parity"] = bool(
                claimed_psd.shape == re_psd.shape
                and float(np.max(np.abs(claimed_psd - re_psd))) < 1e-10 * max(float(np.max(re_psd)), 1.0)
            )
            checks["welch_parseval_exact"] = bool(w_re["parseval_rel_err"] < 1e-12)

            # Re-verify DPSS Multitaper if present
            mt_info = data.get("multitaper")
            if mt_info is not None:
                V = np.asarray(mt_info["tapers_matrix"], dtype=np.float64)
                K = int(mt_info["num_tapers"])
                checks["dpss_orthonormality"] = bool(
                    V.shape == (K, len(x)) and float(np.linalg.norm(V @ V.T - np.eye(K), ord="fro")) < 1e-11
                )
                conc = np.asarray(mt_info["concentrations"], dtype=np.float64)
                checks["dpss_concentrations_valid"] = bool(
                    len(conc) == K and np.all((conc > 0.0) & (conc <= 1.0 + 1e-10))
                )
                w_k = np.asarray(mt_info["taper_weights"], dtype=np.float64)
                df = float(mt_info["df_hz"])
                mt_psd_1 = np.asarray(mt_info["psd_onesided"], dtype=np.float64)
                t_pow = sum(float(w_k[k]) * float(np.dot(V[k] * x, V[k] * x)) for k in range(K))
                f_pow = float(df * np.sum(mt_psd_1))
                checks["multitaper_parseval_exact"] = bool(abs(t_pow - f_pow) / max(t_pow, 1e-15) < 1e-12)

            # Re-verify Discrete Hilbert analytic signal
            h_info = data["hilbert"]
            xr = np.asarray(h_info["analytic_real"], dtype=np.float64)
            xh = np.asarray(h_info["analytic_imag"], dtype=np.float64)
            sig_e = float(np.dot(x, x))
            checks["hilbert_real_part_exact"] = bool(
                xr.shape == x.shape and float(np.max(np.abs(xr - x))) < 1e-12
            )
            checks["hilbert_quadrature_orthogonal"] = bool(
                xh.shape == x.shape and abs(float(np.dot(x, xh))) / max(sig_e, 1e-15) < 1e-12
            )
            h_re = compute_discrete_hilbert_analytic(x, fs=fs)
            checks["hilbert_imag_parity"] = bool(
                float(np.max(np.abs(xh - np.asarray(h_re["analytic_imag"], dtype=np.float64))))
                < 1e-11 * max(float(np.max(np.abs(x))), 1.0)
            )
            checks["hilbert_energy_identity"] = bool(h_re["analytic_energy_identity_rel_err"] < 1e-12)

        elif wtype == "kalman_rts_smoother":
            P_preds = [np.asarray(m, dtype=np.float64) for m in data["P_pred_checkpoints"]]
            P_filts = [np.asarray(m, dtype=np.float64) for m in data["P_filt_checkpoints"]]
            P_smooths = [np.asarray(m, dtype=np.float64) for m in data["P_smooth_checkpoints"]]
            sym_ok = True
            psd_ok = True
            mono_ok = True
            for Pp, Pf, Ps in zip(P_preds, P_filts, P_smooths):
                for mat in (Pp, Pf, Ps):
                    if float(np.max(np.abs(mat - mat.T))) > 1e-10:
                        sym_ok = False
                    if float(np.min(np.linalg.eigvalsh(0.5 * (mat + mat.T)))) < -1e-11:
                        psd_ok = False
                d1 = 0.5 * ((Pp - Pf) + (Pp - Pf).T)
                d2 = 0.5 * ((Pf - Ps) + (Pf - Ps).T)
                if float(np.min(np.linalg.eigvalsh(d1))) < -1e-11 or float(np.min(np.linalg.eigvalsh(d2))) < -1e-11:
                    mono_ok = False
            checks["covariance_symmetry"] = sym_ok
            checks["covariance_psd"] = psd_ok
            checks["rts_covariance_monotonicity"] = mono_ok

        else:
            checks["known_witness_type"] = False
            reasons.append(f"Unknown witness_type {wtype!r}.")

    except Exception as exc:
        checks["math_reverification_exception"] = False
        reasons.append(f"Mathematical verification failed: {type(exc).__name__}: {exc}")

    for k, v in checks.items():
        if not v:
            reasons.append(f"Check failed: {k}")

    valid = bool(checks) and all(checks.values())
    return {
        "ok": True,
        "valid": valid,
        "witness_type": wtype,
        "checks": checks,
        "reasons": sorted(set(reasons)),
        "tool_name": TOOL_NAME,
        "schema_version": SCHEMA_VERSION,
        "owner_sovereign": owner_sovereign_contract(),
    }


def verify_signal_processing_witness_action(params: Mapping[str, Any]) -> dict[str, Any]:
    _check_allowed_keys(params, {"witness"}, "verify_signal_processing_witness")
    if "witness" not in params:
        raise SignalProcessingOracleError("Parameter 'witness' is required.")
    res = verify_signal_processing_witness(params["witness"])
    res["action"] = "verify_signal_processing_witness"
    return res


# ---------------------------------------------------------------------------
# OpenAI Tool Schema & Dual-Mode Fuzzer-Safe Dispatcher
# ---------------------------------------------------------------------------


SIGNAL_PROCESSING_MUSIC_WAVELET_ORACLE_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": (
            "Tool #160 (Super-Engine #114): Deterministic signal processing oracle covering "
            "MUSIC / Root-MUSIC / TLS-ESPRIT DOA & harmonic super-resolution with exact "
            "Stoica-Nehorai Cramér-Rao Bound, Haar / Daubechies D4/D6/D8 orthogonal DWT & QMF "
            "filterbank with Parseval & perfect-reconstruction proofs, Kaiser & Parks-McClellan "
            "Remez Type-I/II linear-phase FIR design with Chebyshev alternation witness, Welch & "
            "Slepian DPSS multitaper PSD + Marple discrete Hilbert analytic signal, Joseph-form "
            "Kalman-RTS smoother, and independent SHA-256 + math witness verification."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": list(VALID_ACTIONS),
                    "description": "Oracle action to execute.",
                },
                "params": {
                    "type": "object",
                    "description": "Action-specific parameter mapping.",
                    "additionalProperties": True,
                },
            },
            "required": ["action"],
            "additionalProperties": False,
        },
    },
}

OPENAI_TOOL_SCHEMA = SIGNAL_PROCESSING_MUSIC_WAVELET_ORACLE_SCHEMA
TOOL_SCHEMA = SIGNAL_PROCESSING_MUSIC_WAVELET_ORACLE_SCHEMA


def get_openai_tool_schema() -> dict[str, Any]:
    return copy.deepcopy(SIGNAL_PROCESSING_MUSIC_WAVELET_ORACLE_SCHEMA)


def _normalize_dispatch_args(action: Any, payload: Any) -> tuple[str, dict[str, Any]]:
    if action is _PARAMS_UNSET:
        raise SignalProcessingOracleError("Missing required argument 'action' or payload dict.")

    # Single-dict call style: dispatch({"action": "...", "params": {...}}) or dispatch({"action": "...", ...})
    if payload is _PARAMS_UNSET:
        if isinstance(action, str):
            raw = action.strip()
            if len(raw.encode("utf-8")) > MAX_JSON_ARG_BYTES:
                raise SignalProcessingOracleError(f"JSON payload exceeds {MAX_JSON_ARG_BYTES} bytes.")
            if raw.startswith("{"):
                parsed = json.loads(raw)
                if not isinstance(parsed, Mapping):
                    raise SignalProcessingOracleError("Parsed JSON payload must be a JSON object.")
                action = parsed
            else:
                return raw, {}
        if isinstance(action, Mapping):
            act_val = action.get("action")
            if not isinstance(act_val, str) or not act_val.strip():
                raise SignalProcessingOracleError("Payload dict must include a non-empty string 'action'.")
            if "params" in action:
                extra = set(action.keys()) - {"action", "params"}
                if extra:
                    raise SignalProcessingOracleError(
                        f"Unexpected top-level keys alongside 'params': {', '.join(sorted(extra))}."
                    )
                p_raw = action["params"]
                if isinstance(p_raw, str):
                    if len(p_raw.encode("utf-8")) > MAX_JSON_ARG_BYTES:
                        raise SignalProcessingOracleError(f"params JSON exceeds {MAX_JSON_ARG_BYTES} bytes.")
                    p_raw = json.loads(p_raw)
                if not isinstance(p_raw, Mapping):
                    raise SignalProcessingOracleError("'params' must be a JSON object/mapping.")
                return act_val.strip(), dict(p_raw)
            return act_val.strip(), {k: v for k, v in action.items() if k != "action"}
        raise SignalProcessingOracleError(
            f"Expected action string or payload dict (got {type(action).__name__})."
        )

    # Two-argument call style: dispatch(action: str, payload: dict)
    if not isinstance(action, str) or not action.strip():
        raise SignalProcessingOracleError(f"First argument 'action' must be a non-empty str (got {type(action).__name__}).")
    act_str = action.strip()
    if isinstance(payload, str):
        if len(payload.encode("utf-8")) > MAX_JSON_ARG_BYTES:
            raise SignalProcessingOracleError(f"Payload JSON exceeds {MAX_JSON_ARG_BYTES} bytes.")
        payload = json.loads(payload)
    if isinstance(payload, Mapping):
        return act_str, dict(payload)
    raise SignalProcessingOracleError(
        f"Second argument 'payload' must be a mapping or JSON object string (got {type(payload).__name__})."
    )


def dispatch_signal_processing_kalman_music_esprit_and_wavelet_oracle(
    action: Any = _PARAMS_UNSET,
    payload: Any = _PARAMS_UNSET,
) -> dict[str, Any]:
    """Unified fuzzer-safe dispatcher for Tool #160 / Super-Engine #114.

    Accepts both:
      - `dispatch_signal_processing_kalman_music_esprit_and_wavelet_oracle(action, payload)`
      - `dispatch_signal_processing_kalman_music_esprit_and_wavelet_oracle({"action": ..., "params": ...})`
    Never raises on adversarial inputs; always returns strict finite RFC-8259 JSON dict.
    """
    global _DEFAULT_CERT_CACHE
    action_name = ""
    try:
        action_name, params = _normalize_dispatch_args(action, payload)
        if action_name not in VALID_ACTIONS:
            raise SignalProcessingOracleError(
                f"Unknown action {action_name!r}. Valid actions: {', '.join(VALID_ACTIONS)}."
            )

        if action_name == "music_esprit_doa_superresolution":
            res = music_esprit_doa_superresolution(params)
        elif action_name == "orthogonal_dwt_qmf_filterbank":
            res = orthogonal_dwt_qmf_filterbank(params)
        elif action_name == "design_linear_phase_fir":
            res = design_linear_phase_fir(params)
        elif action_name == "spectral_psd_and_hilbert_analytic":
            res = spectral_psd_and_hilbert_analytic(params)
        elif action_name == "kalman_rts_signal_smoother":
            res = kalman_rts_signal_smoother(params)
        elif action_name == "verify_signal_processing_witness":
            res = verify_signal_processing_witness_action(params)
        else:
            _check_allowed_keys(params, {"out_path", "seed"}, "certify_signal_processing_music_wavelet_suite")
            out_arg = params.get("out_path", None)
            if out_arg is not None:
                _validate_safe_out_path(out_arg)
            seed_arg = _as_int_range(params.get("seed", DEFAULT_SEED), 0, (1 << 31) - 1, "seed")
            if out_arg is None and seed_arg == DEFAULT_SEED and _DEFAULT_CERT_CACHE is not None:
                cert = copy.deepcopy(_DEFAULT_CERT_CACHE)
            else:
                cert = certify_signal_processing_music_wavelet_oracle(out_path=out_arg, seed=seed_arg)
                if out_arg is None and seed_arg == DEFAULT_SEED:
                    _DEFAULT_CERT_CACHE = copy.deepcopy(cert)
            res = {
                "ok": bool(cert["payload"]["all_invariants_passed"]),
                "action": "certify_signal_processing_music_wavelet_suite",
                "tool_name": TOOL_NAME,
                "schema_version": SCHEMA_VERSION,
                "receipt": cert,
                "owner_sovereign": owner_sovereign_contract(),
            }

        clean = _sanitize_for_strict_json(res)
        json.dumps(clean, allow_nan=False)
        return clean
    except (SignalProcessingOracleError, ValueError, TypeError, json.JSONDecodeError, np.linalg.LinAlgError) as exc:
        err = _error_response(str(exc), action=action_name, code="VALIDATION_ERROR")
        json.dumps(err, allow_nan=False)
        return err
    except Exception as exc:
        err = _error_response(f"{type(exc).__name__}: {exc}", action=action_name, code="INTERNAL_ERROR")
        json.dumps(err, allow_nan=False)
        return err


dispatch_signal_processing_music_wavelet_oracle = dispatch_signal_processing_kalman_music_esprit_and_wavelet_oracle
run_signal_processing_music_wavelet_oracle = dispatch_signal_processing_kalman_music_esprit_and_wavelet_oracle
run_tool = dispatch_signal_processing_kalman_music_esprit_and_wavelet_oracle
execute_tool = dispatch_signal_processing_kalman_music_esprit_and_wavelet_oracle
dispatch = dispatch_signal_processing_kalman_music_esprit_and_wavelet_oracle


# ---------------------------------------------------------------------------
# 16-Invariant Tamper-Evident SHA-256 Self-Certification Suite
# ---------------------------------------------------------------------------


def verify_certification_receipt(receipt_or_path: Mapping[str, Any] | str | Path) -> dict[str, Any]:
    """Constant-time SHA-256 tamper verification of a certification receipt JSON."""
    file_sha256: str | None = None
    file_bytes: int | None = None
    try:
        if isinstance(receipt_or_path, (str, Path)):
            p = Path(receipt_or_path)
            if not p.is_file():
                return {"valid": False, "error": f"Receipt file not found: {p}"}
            raw_bytes = p.read_bytes()
            file_bytes = len(raw_bytes)
            file_sha256 = hashlib.sha256(raw_bytes).hexdigest()
            doc = json.loads(raw_bytes.decode("utf-8"))
        elif isinstance(receipt_or_path, Mapping):
            doc = dict(receipt_or_path)
        else:
            return {"valid": False, "error": "Receipt must be a mapping or file path."}

        if doc.get("schema_version") != RECEIPT_SCHEMA_VERSION:
            return {"valid": False, "error": f"Unexpected receipt schema_version: {doc.get('schema_version')!r}."}
        if doc.get("tool_name") != TOOL_NAME or doc.get("tool_number") != TOOL_NUMBER:
            return {"valid": False, "error": "Receipt tool identity mismatch."}
        if not validate_owner_sovereign_contract(doc.get("owner_sovereign", {})):
            return {"valid": False, "error": "Owner-sovereign contract check failed."}

        payload = doc.get("payload")
        if not isinstance(payload, Mapping):
            return {"valid": False, "error": "Missing payload object."}
        recomputed_payload_sha = _sha256_canonical(payload)
        claimed_payload_sha = doc.get("payload_sha256", "")
        if not isinstance(claimed_payload_sha, str) or not hmac.compare_digest(recomputed_payload_sha, claimed_payload_sha):
            return {"valid": False, "error": "payload_sha256 mismatch (tampered payload)."}

        unsigned = {k: v for k, v in doc.items() if k != "receipt_sha256"}
        recomputed_receipt_sha = _sha256_canonical(unsigned)
        claimed_receipt_sha = doc.get("receipt_sha256", "")
        if not isinstance(claimed_receipt_sha, str) or not hmac.compare_digest(recomputed_receipt_sha, claimed_receipt_sha):
            return {"valid": False, "error": "receipt_sha256 mismatch (tampered envelope)."}

        checks = payload.get("checks", {})
        all_passed = bool(
            isinstance(checks, Mapping)
            and len(checks) >= 14
            and all(v is True for v in checks.values())
            and payload.get("all_invariants_passed") is True
            and payload.get("invariants_passed") == len(checks)
            and payload.get("invariants_total") == len(checks)
        )
        return {
            "valid": all_passed,
            "invariants_passed": int(payload.get("invariants_passed", 0)),
            "invariants_total": int(payload.get("invariants_total", 0)),
            "payload_sha256": recomputed_payload_sha,
            "receipt_sha256": recomputed_receipt_sha,
            "file_sha256": file_sha256,
            "file_bytes": file_bytes,
        }
    except Exception as exc:
        return {"valid": False, "error": f"{type(exc).__name__}: {exc}"}


verify_receipt = verify_certification_receipt


def certify_signal_processing_music_wavelet_oracle(
    *,
    out_path: str | Path | None = None,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Run 16 deep non-vacuous certification invariants and emit SHA-256 signed receipt."""
    t0 = time.perf_counter()
    checks: dict[str, bool] = {}
    summary: dict[str, Any] = {"base_weight_mutation": 0.0}

    # --- INV01: 2-Source Sub-Rayleigh ULA DOA (MUSIC, Root-MUSIC, TLS-ESPRIT < 0.05 deg) ---
    r_2src = dispatch_signal_processing_music_wavelet_oracle(
        "music_esprit_doa_superresolution",
        {
            "mode": "ula_doa",
            "num_sensors": 10,
            "num_snapshots": 500,
            "d_over_lambda": 0.5,
            "angles_deg": [10.0, 14.0],
            "snrs_db": [26.0, 26.0],
            "forward_backward": True,
            "seed": seed + 1,
        },
    )
    inv01 = bool(
        r_2src.get("ok")
        and r_2src["is_sub_rayleigh"]
        and r_2src["source_count_estimators"]["p_mdl"] == 2
        and r_2src["source_count_estimators"]["p_aic"] == 2
        and r_2src["errors"]["root_music_max_err_deg"] < 0.05
        and r_2src["errors"]["tls_esprit_max_err_deg"] < 0.05
        and r_2src["errors"]["spectral_music_max_err_deg"] is not None
        and r_2src["errors"]["spectral_music_max_err_deg"] < 0.05
        and r_2src["subspace_orthogonality"]["UsH_Un_fro"] < 1e-12
        and r_2src["subspace_orthogonality"]["completeness_err_fro"] < 1e-12
    )
    checks["inv01_music_esprit_2source_sub_rayleigh_doa_accuracy"] = inv01
    summary["doa_2src_root_music_err_deg"] = r_2src["errors"]["root_music_max_err_deg"]
    summary["doa_2src_tls_esprit_err_deg"] = r_2src["errors"]["tls_esprit_max_err_deg"]
    summary["doa_2src_rayleigh_deg"] = r_2src["rayleigh_beamwidth_deg"]

    # --- INV02: 3-Source Sub-Rayleigh DOA + Exact Stoica-Nehorai CRLB PSD & Ordering ---
    r_3src = dispatch_signal_processing_music_wavelet_oracle(
        "music_esprit_doa_superresolution",
        {
            "mode": "ula_doa",
            "num_sensors": 12,
            "num_snapshots": 600,
            "d_over_lambda": 0.5,
            "angles_deg": [-12.0, -6.0, 2.0],
            "snrs_db": [26.0, 26.0, 26.0],
            "forward_backward": True,
            "seed": seed + 2,
        },
    )
    crlb3 = r_3src["crlb"]
    inv02 = bool(
        r_3src.get("ok")
        and r_3src["is_sub_rayleigh"]
        and r_3src["source_count_estimators"]["p_mdl"] == 3
        and r_3src["errors"]["root_music_max_err_deg"] < 0.05
        and r_3src["errors"]["tls_esprit_max_err_deg"] < 0.05
        and crlb3["crlb_det_is_pd"]
        and crlb3["crlb_stoch_is_pd"]
        and crlb3["crlb_det_symmetry_err"] < 1e-13
        and crlb3["stoch_ge_det_min_eig"] >= -1e-12
    )
    checks["inv02_music_esprit_3source_sub_rayleigh_and_crlb_psd"] = inv02
    summary["doa_3src_root_music_err_deg"] = r_3src["errors"]["root_music_max_err_deg"]
    summary["doa_3src_crlb_det_std_deg"] = crlb3["crlb_det_std_deg"]

    # --- INV03: Forward-Backward Spatial Smoothing (Coherent Sources) & Complex Sinusoid Retrieval ---
    r_coh = dispatch_signal_processing_music_wavelet_oracle(
        "music_esprit_doa_superresolution",
        {
            "mode": "ula_doa",
            "num_sensors": 12,
            "num_snapshots": 500,
            "d_over_lambda": 0.5,
            "angles_deg": [-8.0, 12.0],
            "snrs_db": [25.0, 25.0],
            "coherent_rho": 1.0,
            "forward_backward": True,
            "spatial_smoothing_subarray": 8,
            "seed": seed + 3,
        },
    )
    r_harm = dispatch_signal_processing_music_wavelet_oracle(
        "music_esprit_doa_superresolution",
        {
            "mode": "complex_sinusoid",
            "num_sensors": 16,
            "num_snapshots": 400,
            "frequencies": [0.12, 0.145],
            "snrs_db": [28.0, 28.0],
            "forward_backward": True,
            "seed": seed + 4,
        },
    )
    inv03 = bool(
        r_coh.get("ok")
        and r_coh["errors"]["root_music_max_err_deg"] < 0.15
        and r_coh["errors"]["tls_esprit_max_err_deg"] < 0.15
        and r_harm.get("ok")
        and r_harm["is_sub_rayleigh"]
        and r_harm["errors"]["root_music_max_err_cycles"] < 1e-3
        and r_harm["errors"]["tls_esprit_max_err_cycles"] < 1e-3
    )
    checks["inv03_forward_backward_spatial_smoothing_coherent_and_harmonic"] = inv03
    summary["coherent_fbss_root_music_err_deg"] = r_coh["errors"]["root_music_max_err_deg"]
    summary["harmonic_subrayleigh_err_cycles"] = r_harm["errors"]["root_music_max_err_cycles"]

    # --- INV04: Haar, D4 (db2), D6 (db3), D8 (db4) QMF Orthogonality & Vanishing Moments ---
    qmf_ok = True
    max_ortho_all = 0.0
    max_vm_all = 0.0
    for wname in ("haar", "db2", "db3", "db4"):
        h_w, g_w, _, n_vm = compute_daubechies_qmf_filters(wname)
        qi = verify_qmf_filter_identities(h_w, g_w, n_vm)
        max_ortho_all = max(max_ortho_all, qi["double_shift_hh_err"], qi["double_shift_gg_err"], qi["double_shift_hg_err"])
        max_vm_all = max(max_vm_all, qi["max_vanishing_moment_err"])
        if not (
            qi["qmf_mirror_err"] < 1e-14
            and qi["norm_h_err"] < 1e-13
            and qi["sum_h_err"] < 1e-13
            and qi["double_shift_hh_err"] < 1e-13
            and qi["double_shift_hg_err"] < 1e-13
            and qi["max_vanishing_moment_err"] < 1e-12
            and abs(qi["next_nonzero_moment"]) > 1e-3
            and qi["power_complementarity_err"] < 1e-13
        ):
            qmf_ok = False
    checks["inv04_wavelet_qmf_orthogonality_and_vanishing_moments_all4"] = qmf_ok
    summary["wavelet_all4_max_ortho_err"] = max_ortho_all
    summary["wavelet_all4_max_vanishing_err"] = max_vm_all

    # --- INV05: Multi-level Periodic DWT Parseval Conservation & Perfect Reconstruction (< 1e-12) ---
    dwt_per_ok = True
    max_recon_per = 0.0
    max_parseval_per = 0.0
    dwt_witness_for_inv13: dict[str, Any] | None = None
    for idx_w, wname in enumerate(("haar", "db2", "db3", "db4")):
        r_w = dispatch_signal_processing_music_wavelet_oracle(
            "orthogonal_dwt_qmf_filterbank",
            {"wavelet": wname, "signal_length": 128, "levels": 4, "mode": "periodic", "seed": seed + 10 + idx_w},
        )
        if wname == "db4":
            dwt_witness_for_inv13 = r_w["witness"]
        max_recon_per = max(max_recon_per, r_w["reconstruction_linf_err"])
        max_parseval_per = max(max_parseval_per, r_w["parseval_rel_err"])
        if not (r_w.get("ok") and r_w["reconstruction_linf_err"] < 1e-12 and r_w["parseval_rel_err"] < 1e-12):
            dwt_per_ok = False
    # Also verify polynomial annihilation of degree 3 by db4 (4 vanishing moments -> interior cD == 0!)
    t_poly = np.arange(64, dtype=np.float64)
    poly3 = 0.25 * (t_poly ** 3) - 1.5 * (t_poly ** 2) + 3.0 * t_poly + 7.0
    r_poly = dispatch_signal_processing_music_wavelet_oracle(
        "orthogonal_dwt_qmf_filterbank",
        {"wavelet": "db4", "signal": poly3.tolist(), "levels": 1, "mode": "periodic"},
    )
    # Interior detail coeffs (avoiding wrap-around indices near boundary)
    cD_poly = np.asarray(r_poly["cD"][0], dtype=np.float64)
    interior_poly_err = float(np.max(np.abs(cD_poly[4:-4])))
    dwt_per_ok = dwt_per_ok and (interior_poly_err < 1e-9)
    checks["inv05_wavelet_multilevel_periodic_parseval_and_perfect_recon"] = dwt_per_ok
    summary["wavelet_periodic_max_recon_err"] = max_recon_per
    summary["wavelet_periodic_max_parseval_rel_err"] = max_parseval_per
    summary["db4_cubic_poly_interior_detail_err"] = interior_poly_err

    # --- INV06: Multi-level Symmetric DWT Perfect Reconstruction on Odd & Non-Power-of-2 Lengths ---
    dwt_sym_ok = True
    max_recon_sym = 0.0
    for wname in ("haar", "db2", "db3", "db4"):
        for odd_len in (37, 73):
            r_s = dispatch_signal_processing_music_wavelet_oracle(
                "orthogonal_dwt_qmf_filterbank",
                {"wavelet": wname, "signal_length": odd_len, "levels": 3, "mode": "symmetric", "seed": seed + odd_len},
            )
            max_recon_sym = max(max_recon_sym, r_s["reconstruction_linf_err"])
            if not (r_s.get("ok") and r_s["reconstruction_linf_err"] < 1e-12):
                dwt_sym_ok = False
    checks["inv06_wavelet_symmetric_mode_odd_nonpow2_perfect_recon"] = dwt_sym_ok
    summary["wavelet_symmetric_odd_max_recon_err"] = max_recon_sym

    # --- INV07: Kaiser-Window Type-I & Type-II FIR Symmetry, Group Delay & Stopband Attenuation ---
    r_k1 = dispatch_signal_processing_music_wavelet_oracle(
        "design_linear_phase_fir",
        {"method": "kaiser", "filter_response": "lowpass", "passband_edge": 0.2, "stopband_edge": 0.28, "attenuation_db": 55.0},
    )
    r_k2 = dispatch_signal_processing_music_wavelet_oracle(
        "design_linear_phase_fir",
        {"method": "kaiser", "filter_response": "lowpass", "passband_edge": 0.2, "stopband_edge": 0.28, "num_taps": 44, "attenuation_db": 55.0},
    )
    r_khp = dispatch_signal_processing_music_wavelet_oracle(
        "design_linear_phase_fir",
        {"method": "kaiser", "filter_response": "highpass", "stopband_edge": 0.18, "passband_edge": 0.26, "attenuation_db": 50.0},
    )
    inv07 = bool(
        r_k1.get("ok")
        and r_k1["metrics"]["fir_type"] == "Type-I"
        and r_k1["metrics"]["symmetry_err"] < 1e-15
        and r_k1["metrics"]["passband_group_delay_max_err"] < 1e-11
        and r_k1["metrics"]["stopband_attenuation_db"] >= 50.0
        and r_k2.get("ok")
        and r_k2["metrics"]["fir_type"] == "Type-II"
        and r_k2["metrics"]["symmetry_err"] < 1e-15
        and r_k2["metrics"]["passband_group_delay_max_err"] < 1e-11
        and r_khp.get("ok")
        and r_khp["metrics"]["symmetry_err"] < 1e-15
        and r_khp["metrics"]["stopband_attenuation_db"] >= 45.0
    )
    checks["inv07_fir_kaiser_type1_type2_symmetry_group_delay_and_attenuation"] = inv07
    summary["kaiser_type1_sb_atten_db"] = r_k1["metrics"]["stopband_attenuation_db"]

    # --- INV08: Parks-McClellan Remez Equiripple Type-I & Type-II + Chebyshev Alternation Theorem ---
    r_rm1 = dispatch_signal_processing_music_wavelet_oracle(
        "design_linear_phase_fir",
        {"method": "remez", "num_taps": 31, "bands": [[0.0, 0.2], [0.28, 0.5]], "desired": [1.0, 0.0], "weights": [1.0, 1.0]},
    )
    r_rm2 = dispatch_signal_processing_music_wavelet_oracle(
        "design_linear_phase_fir",
        {"method": "remez", "num_taps": 32, "bands": [[0.0, 0.2], [0.28, 0.5]], "desired": [1.0, 0.0], "weights": [1.0, 2.0]},
    )
    r_rmbp = dispatch_signal_processing_music_wavelet_oracle(
        "design_linear_phase_fir",
        {"method": "remez", "num_taps": 41, "bands": [[0.0, 0.12], [0.18, 0.32], [0.38, 0.5]], "desired": [0.0, 1.0, 0.0], "weights": [1.0, 1.0, 1.0]},
    )
    # Compare same-order Kaiser (N=31, equal-weight minimax metric max(delta_p, delta_s))
    r_k31 = dispatch_signal_processing_music_wavelet_oracle(
        "design_linear_phase_fir",
        {"method": "kaiser", "num_taps": 31, "filter_response": "lowpass", "passband_edge": 0.2, "stopband_edge": 0.28, "attenuation_db": 45.0},
    )
    rm1_minimax = max(r_rm1["metrics"]["passband_ripple_delta_p"], r_rm1["metrics"]["stopband_ripple_delta_s"])
    k31_minimax = max(r_k31["metrics"]["passband_ripple_delta_p"], r_k31["metrics"]["stopband_ripple_delta_s"])
    inv08 = bool(
        r_rm1.get("ok")
        and r_rm1["design_diagnostics"]["converged"]
        and r_rm1["design_diagnostics"]["signs_strictly_alternate"]
        and r_rm1["design_diagnostics"]["equiripple_rel_deviation"] < 1e-6
        and r_rm1["metrics"]["symmetry_err"] < 1e-15
        and r_rm1["metrics"]["passband_group_delay_max_err"] < 1e-11
        and rm1_minimax < k31_minimax
        and r_rm2.get("ok")
        and r_rm2["metrics"]["fir_type"] == "Type-II"
        and r_rm2["design_diagnostics"]["signs_strictly_alternate"]
        and r_rm2["design_diagnostics"]["equiripple_rel_deviation"] < 1e-6
        and r_rmbp.get("ok")
        and r_rmbp["design_diagnostics"]["signs_strictly_alternate"]
        and r_rmbp["design_diagnostics"]["equiripple_rel_deviation"] < 1e-5
    )
    checks["inv08_fir_parks_mcclellan_equiripple_type1_type2_alternation"] = inv08
    summary["remez_type1_N31_delta"] = r_rm1["design_diagnostics"]["equiripple_delta"]
    summary["remez_vs_kaiser_N31_minimax_ratio"] = rm1_minimax / max(k31_minimax, 1e-15)

    # --- INV09: Welch PSD Parseval Conservation & Tone Localization ---
    fs_spec = 256.0
    t_spec = np.arange(256, dtype=np.float64) / fs_spec
    sig_spec = 2.0 * np.cos(2.0 * math.pi * 40.0 * t_spec) + 0.8 * np.sin(2.0 * math.pi * 76.0 * t_spec)
    welch_ok = True
    max_welch_parseval = 0.0
    r_spec_main: dict[str, Any] = {}
    for w_name in ("hann", "hamming", "blackman", "rectangular"):
        r_sp = dispatch_signal_processing_music_wavelet_oracle(
            "spectral_psd_and_hilbert_analytic",
            {
                "signal": sig_spec.tolist(),
                "fs": fs_spec,
                "nperseg": 128,
                "noverlap": 64,
                "window": w_name,
                "compute_multitaper": (w_name == "hann"),
                "nw": 4.0,
                "num_tapers": 7,
            },
        )
        if w_name == "hann":
            r_spec_main = r_sp
        max_welch_parseval = max(max_welch_parseval, r_sp["welch"]["parseval_rel_err"])
        if not (
            r_sp.get("ok")
            and r_sp["full_dft_parseval"]["rel_err"] < 1e-12
            and r_sp["welch"]["parseval_rel_err"] < 1e-12
            and r_sp["welch"]["onesided_parseval_rel_err"] < 1e-12
            and abs(r_sp["welch"]["peak_freq_hz"] - 40.0) <= 2.0
        ):
            welch_ok = False
    checks["inv09_welch_psd_parseval_conservation_and_tone_localization"] = welch_ok
    summary["welch_max_parseval_rel_err"] = max_welch_parseval

    # --- INV10: Slepian DPSS Multitaper Concentration, Tridiagonal Commutation & Parseval ---
    mt = r_spec_main["multitaper"]
    concs = mt["concentrations"]
    conc_monotone = all(concs[i] > concs[i + 1] for i in range(len(concs) - 1))
    inv10 = bool(
        mt["orthonormality_err_fro"] < 1e-12
        and mt["max_dirichlet_eig_residual"] < 1e-11
        and mt["max_parity_err"] < 1e-11
        and concs[0] > 0.999999
        and conc_monotone
        and mt["parseval_rel_err"] < 1e-12
        and mt["max_per_taper_parseval_rel_err"] < 1e-12
        and abs(mt["peak_freq_hz"] - 40.0) <= 1.0
    )
    checks["inv10_slepian_dpss_multitaper_concentration_and_parseval"] = inv10
    summary["dpss_lambda0_concentration"] = concs[0]
    summary["dpss_dirichlet_eig_residual"] = mt["max_dirichlet_eig_residual"]
    summary["dpss_parseval_rel_err"] = mt["parseval_rel_err"]

    # --- INV11: Discrete Hilbert Analytic Signal Quadrature, AM Envelope & FM Chirp Recovery ---
    fs_h = 512.0
    n_h = 512
    t_h = np.arange(n_h, dtype=np.float64) / fs_h
    true_env = 1.5 + 0.6 * np.cos(2.0 * math.pi * 2.0 * t_h)
    am_sig = true_env * np.cos(2.0 * math.pi * 64.0 * t_h)
    r_am = dispatch_signal_processing_music_wavelet_oracle(
        "spectral_psd_and_hilbert_analytic",
        {"signal": am_sig.tolist(), "fs": fs_h, "nperseg": 128, "compute_multitaper": False},
    )
    h_am = r_am["hilbert"]
    env_est = np.asarray(h_am["envelope"], dtype=np.float64)
    env_err_interior = float(np.max(np.abs(env_est[32:-32] - true_env[32:-32])))

    # Linear FM chirp (odd length N=511 to verify odd-length Marple Hilbert too!)
    n_fm = 511
    t_fm = np.arange(n_fm, dtype=np.float64) / fs_h
    f0_fm, k_fm = 40.0, 60.0
    fm_sig = np.cos(2.0 * math.pi * (f0_fm * t_fm + 0.5 * k_fm * (t_fm ** 2)))
    r_fm = dispatch_signal_processing_music_wavelet_oracle(
        "spectral_psd_and_hilbert_analytic",
        {"signal": fm_sig.tolist(), "fs": fs_h, "nperseg": 128, "compute_multitaper": False},
    )
    h_fm = r_fm["hilbert"]
    if_est = np.asarray(h_fm["inst_freq_hz"], dtype=np.float64)
    t_mid = 0.5 * (t_fm[:-1] + t_fm[1:])
    if_true = f0_fm + k_fm * t_mid
    fm_rel_err = float(np.max(np.abs(if_est[64:-64] - if_true[64:-64])) / np.max(if_true))
    inv11 = bool(
        h_am["real_preservation_err"] < 1e-13
        and h_am["quadrature_rel_err"] < 1e-12
        and h_am["analytic_energy_identity_rel_err"] < 1e-12
        and env_err_interior < 1e-3
        and h_fm["real_preservation_err"] < 1e-13
        and h_fm["quadrature_rel_err"] < 1e-12
        and h_fm["analytic_energy_identity_rel_err"] < 1e-12
        and fm_rel_err < 1e-2
    )
    checks["inv11_discrete_hilbert_quadrature_envelope_and_fm_recovery"] = inv11
    summary["hilbert_am_quadrature_rel_err"] = h_am["quadrature_rel_err"]
    summary["hilbert_am_env_err_interior"] = env_err_interior
    summary["hilbert_fm_rel_err_interior"] = fm_rel_err

    # --- INV12: Kalman Filter (Joseph Form) + RTS Smoother PSD & Covariance Reduction ---
    r_kal = dispatch_signal_processing_music_wavelet_oracle(
        "kalman_rts_signal_smoother",
        {"num_steps": 80, "dt": 0.1, "process_noise_std": 0.2, "meas_noise_std": 0.9, "seed": seed + 12},
    )
    inv12 = bool(
        r_kal.get("ok")
        and r_kal["max_covariance_symmetry_err"] < 1e-13
        and r_kal["min_covariance_eigenvalue"] > 0.0
        and r_kal["covariance_monotonicity_verified"]
        and r_kal["rmse_report"]["smoothing_beats_filter"]
        and r_kal["rmse_report"]["smoothing_beats_raw"]
    )
    checks["inv12_kalman_rts_smoother_joseph_psd_and_covariance_reduction"] = inv12
    summary["kalman_raw_rmse"] = r_kal["rmse_report"]["raw_obs_pos_rmse"]
    summary["kalman_filtered_rmse"] = r_kal["rmse_report"]["filtered_pos_rmse"]
    summary["kalman_smoothed_rmse"] = r_kal["rmse_report"]["smoothed_pos_rmse"]

    # --- INV13: Independent Witness Verifier Accepts All 5 Honest Witness Types ---
    honest_witnesses = [
        r_2src["witness"],
        dwt_witness_for_inv13,
        r_rm1["witness"],
        r_spec_main["witness"],
        r_kal["witness"],
    ]
    honest_verdicts = [verify_signal_processing_witness(w) for w in honest_witnesses]
    inv13 = all(v.get("valid") is True for v in honest_verdicts)
    checks["inv13_independent_witness_verifier_accepts_all_honest_witnesses"] = inv13

    # --- INV14: Witness Verifier Rejects BOTH Tampered Digests AND Forged Math Across All 5 Types ---
    tamper_reject_ok = True
    for w_orig in honest_witnesses:
        assert w_orig is not None
        # Case A: Tampered field without updating digest -> must fail sha256_ok
        w_tamp = copy.deepcopy(w_orig)
        wt = w_tamp["witness_type"]
        if wt == "music_esprit_subspace":
            w_tamp["data"]["U_s_real"][0][0] += 0.25
        elif wt == "wavelet_dwt_qmf":
            w_tamp["data"]["g"][0] += 0.1
        elif wt == "fir_linear_phase":
            w_tamp["data"]["h"][0] += 0.05
        elif wt == "spectral_psd_hilbert":
            w_tamp["data"]["hilbert"]["analytic_imag"][0] += 1.0
        elif wt == "kalman_rts_smoother":
            w_tamp["data"]["P_smooth_checkpoints"][0][0][0] += 5.0
        v_a = verify_signal_processing_witness(w_tamp)
        if v_a.get("valid") is not False:
            tamper_reject_ok = False

        # Case B: Forged witness with recomputed SHA-256 over INVALID math -> must STILL fail math check!
        w_forged = _make_signed_witness(wt, w_tamp["data"])
        v_b = verify_signal_processing_witness(w_forged)
        if v_b.get("valid") is not False:
            tamper_reject_ok = False
    checks["inv14_independent_witness_verifier_rejects_tampered_and_forged"] = tamper_reject_ok

    # --- INV15: Schema, Dual-Mode Dispatcher & Adversarial Fuzzer Hardening ---
    schema = get_openai_tool_schema()
    schema_ok = (
        schema["function"]["name"] == TOOL_NAME
        and set(schema["function"]["parameters"]["properties"]["action"]["enum"]) == set(VALID_ACTIONS)
    )
    single_dict_res = dispatch_signal_processing_kalman_music_esprit_and_wavelet_oracle(
        {"action": "orthogonal_dwt_qmf_filterbank", "params": {"wavelet": "haar", "signal": [1.0, 2.0, 3.0, 4.0], "levels": 2}}
    )
    dual_arg_res = dispatch_signal_processing_music_wavelet_oracle(
        "orthogonal_dwt_qmf_filterbank", {"wavelet": "haar", "signal": [1.0, 2.0, 3.0, 4.0], "levels": 2}
    )
    adv_cases = [
        ("orthogonal_dwt_qmf_filterbank", {"signal": []}),
        ("orthogonal_dwt_qmf_filterbank", {"signal": [1.0, 2.0, 3.0], "mode": "periodic", "levels": 1}),
        ("orthogonal_dwt_qmf_filterbank", {"signal": [1.0, float("nan"), 3.0, 4.0]}),
        ("music_esprit_doa_superresolution", {"num_sensors": 4, "angles_deg": [0.0, 10.0, 20.0, 30.0]}),
        ("music_esprit_doa_superresolution", {"mode": "complex_sinusoid", "frequencies": [0.6]}),
        ("design_linear_phase_fir", {"method": "remez", "num_taps": 16, "bands": [[0.0, 0.2], [0.3, 0.5]], "desired": [0.0, 1.0]}),
        ("design_linear_phase_fir", {"method": "remez", "num_taps": 99999}),
        ("spectral_psd_and_hilbert_analytic", {"signal": [1.0, float("inf"), 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]}),
        ("nonexistent_action", {}),
    ]
    adv_ok = True
    for act, pl in adv_cases:
        resp = dispatch_signal_processing_kalman_music_esprit_and_wavelet_oracle(act, pl)
        json.dumps(resp, allow_nan=False)
        if resp.get("ok") is not False:
            adv_ok = False
    inv15 = bool(
        schema_ok
        and single_dict_res.get("ok")
        and dual_arg_res.get("ok")
        and single_dict_res["witness"]["sha256"] == dual_arg_res["witness"]["sha256"]
        and adv_ok
    )
    checks["inv15_schema_dual_dispatcher_and_adversarial_hardening"] = inv15

    # --- INV16: Determinism, SHA-256 Reproducibility, Zero Weight Mutation & Bounded Runtime ---
    r_det1 = dispatch_signal_processing_music_wavelet_oracle(
        "music_esprit_doa_superresolution",
        {"num_sensors": 8, "num_snapshots": 200, "angles_deg": [5.0, 12.0], "snrs_db": [20.0, 20.0], "seed": seed + 99},
    )
    r_det2 = dispatch_signal_processing_music_wavelet_oracle(
        "music_esprit_doa_superresolution",
        {"num_sensors": 8, "num_snapshots": 200, "angles_deg": [5.0, 12.0], "snrs_db": [20.0, 20.0], "seed": seed + 99},
    )
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    inv16 = bool(
        r_det1["witness"]["sha256"] == r_det2["witness"]["sha256"]
        and validate_owner_sovereign_contract(r_det1["owner_sovereign"])
        and elapsed_ms < 30_000.0
    )
    checks["inv16_determinism_sha256_zero_weight_mutation_and_bounded_runtime"] = inv16
    summary["elapsed_ms"] = elapsed_ms

    passed = sum(1 for v in checks.values() if v)
    total = len(checks)
    all_passed = passed == total

    payload = _sanitize_for_strict_json(
        {
            "schema_version": SCHEMA_VERSION,
            "module": MODULE_NAME,
            "module_version": MODULE_VERSION,
            "tool_name": TOOL_NAME,
            "tool_number": TOOL_NUMBER,
            "engine_number": ENGINE_NUMBER,
            "engine_id": ENGINE_ID,
            "wave": WAVE_TAG,
            "seed": seed,
            "ok": all_passed,
            "verified": all_passed,
            "all_invariants_passed": all_passed,
            "invariants_passed": passed,
            "invariants_total": total,
            "base_weight_mutation": 0.0,
            "elapsed_ms": elapsed_ms,
            "checks": checks,
            "summary": summary,
        }
    )
    payload_sha256 = _sha256_canonical(payload)

    envelope: dict[str, Any] = {
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "module": MODULE_NAME,
        "module_version": MODULE_VERSION,
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "engine_number": ENGINE_NUMBER,
        "engine_id": ENGINE_ID,
        "wave": WAVE_TAG,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "owner_sovereign": owner_sovereign_contract(),
        "payload": payload,
        "payload_sha256": payload_sha256,
    }
    envelope["receipt_sha256"] = _sha256_canonical(envelope)

    if out_path is not None:
        p = _validate_safe_out_path(out_path)
        assert p is not None
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(_strict_dumps(envelope, indent=2) + "\n", encoding="utf-8")

    return envelope


certify_oracle = certify_signal_processing_music_wavelet_oracle
run_certification = certify_signal_processing_music_wavelet_oracle


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Tool #160 (Super-Engine #114): Signal Processing MUSIC/ESPRIT/CRLB, "
            "Orthogonal Wavelet QMF, Linear-Phase FIR (Kaiser & Parks-McClellan), "
            "Welch/DPSS PSD + Discrete Hilbert, and Kalman-RTS Witness Oracle."
        )
    )
    parser.add_argument("command", nargs="?", choices=("certify", "verify-receipt", "schema", "run", "demo"))
    parser.add_argument("--certify", action="store_true", help="Run 16-invariant certification suite and write SHA-256 receipt.")
    parser.add_argument("--out", default=None, help="Output path for certification receipt JSON.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Deterministic RNG seed.")
    parser.add_argument("--schema", action="store_true", help="Print OpenAI tool schema JSON.")
    parser.add_argument("--action", default=None, help="Action to execute via dispatcher.")
    parser.add_argument("--params", default="{}", help="JSON parameter object for --action.")
    parser.add_argument("--demo", action="store_true", help="Run in-memory certification demo and print summary.")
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
        target = (
            args.verify_receipt
            if args.verify_receipt is not None
            else (args.out or str(LAB_ROOT / DEFAULT_CERT_REL_PATH))
        )
        p = Path(target)
        if not p.is_absolute():
            p = LAB_ROOT / p
        verdict = verify_certification_receipt(p)
        print(_strict_dumps(verdict, indent=2))
        return 0 if verdict.get("valid") else 1

    if args.action or args.command == "run":
        if not args.action:
            print(_strict_dumps(_error_response("Missing --action for run command."), indent=2))
            return 1
        res = dispatch_signal_processing_kalman_music_esprit_and_wavelet_oracle(args.action, args.params)
        print(_strict_dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.demo or args.command == "demo":
        cert = certify_signal_processing_music_wavelet_oracle(out_path=None, seed=args.seed)
        print(_strict_dumps(cert["payload"]["summary"], indent=2))
        return 0 if cert["payload"]["all_invariants_passed"] else 1

    if args.certify or args.command == "certify" or args.out is not None:
        raw_out = args.out if args.out is not None else str(LAB_ROOT / DEFAULT_CERT_REL_PATH)
        try:
            out_p = _validate_safe_out_path(raw_out)
        except SignalProcessingOracleError as exc:
            print(_strict_dumps(_error_response(str(exc), code="INVALID_OUT_PATH"), indent=2))
            return 1
        if out_p is None:
            print(_strict_dumps(_error_response("Invalid --out path.", code="INVALID_OUT_PATH"), indent=2))
            return 1
        cert = certify_signal_processing_music_wavelet_oracle(out_path=out_p, seed=args.seed)
        verdict = verify_certification_receipt(out_p)
        summary = {
            "schema_version": cert["schema_version"],
            "module": cert["module"],
            "tool_name": cert["tool_name"],
            "version": cert["module_version"],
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
    "TOOL_NAME",
    "MODULE_NAME",
    "ORACLE_NAME",
    "MODULE_VERSION",
    "ORACLE_VERSION",
    "WAVE_TAG",
    "TOOL_NUMBER",
    "ENGINE_NUMBER",
    "SUPER_ENGINE_NUMBER",
    "ENGINE_ID",
    "SCHEMA_VERSION",
    "WITNESS_SCHEMA_VERSION",
    "RECEIPT_SCHEMA_VERSION",
    "DEFAULT_SEED",
    "DEFAULT_CERT_REL_PATH",
    "VALID_ACTIONS",
    "SUPPORTED_ACTIONS",
    "OWNER_SOVEREIGN_CONTRACT",
    "WAVELET_ALIASES",
    "WAVELET_VANISHING_MOMENTS",
    "MAX_SENSORS",
    "MAX_SNAPSHOTS",
    "MAX_SIGNAL_LEN",
    "MAX_DPSS_LEN",
    "MAX_FIR_TAPS",
    "MAX_DWT_LEVELS",
    "SignalProcessingOracleError",
    "owner_sovereign_contract",
    "validate_owner_sovereign_contract",
    "compute_daubechies_qmf_filters",
    "verify_qmf_filter_identities",
    "multilevel_dwt",
    "multilevel_idwt",
    "compute_slepian_dpss_tapers",
    "compute_discrete_hilbert_analytic",
    "music_esprit_doa_superresolution",
    "orthogonal_dwt_qmf_filterbank",
    "design_linear_phase_fir",
    "spectral_psd_and_hilbert_analytic",
    "kalman_rts_signal_smoother",
    "verify_signal_processing_witness",
    "verify_signal_processing_witness_action",
    "SIGNAL_PROCESSING_MUSIC_WAVELET_ORACLE_SCHEMA",
    "OPENAI_TOOL_SCHEMA",
    "TOOL_SCHEMA",
    "get_openai_tool_schema",
    "dispatch_signal_processing_kalman_music_esprit_and_wavelet_oracle",
    "dispatch_signal_processing_music_wavelet_oracle",
    "run_signal_processing_music_wavelet_oracle",
    "run_tool",
    "execute_tool",
    "dispatch",
    "verify_certification_receipt",
    "verify_receipt",
    "certify_signal_processing_music_wavelet_oracle",
    "certify_oracle",
    "run_certification",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
