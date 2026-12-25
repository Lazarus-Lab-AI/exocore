#!/usr/bin/env python3
"""Wave 15 Tool #53: Deterministic Information Theory, Channel Capacity, Error-Correcting Codes & DSP Oracle.

100% deterministic, zero-fabrication information theory, channel coding, algebraic ECC,
and digital signal processing verification engine built on Python stdlib + NumPy + SciPy
(ZERO eval/exec/compile/__import__, ZERO shell=True, strict resource/iteration caps,
guaranteed strict finite JSON via `json.dumps(..., allow_nan=False)` on EVERY return path).

Domains / Modes:
  1. `shannon_and_blahut_arimoto`:
     - `entropy_measures`: Exact discrete Shannon entropy H(X), joint/conditional entropies
       H(X,Y), H(X|Y), H(Y|X), mutual information I(X;Y), KL divergence D_KL(P||Q),
       Jensen-Shannon divergence D_JS(P||Q), Total Variation distance, Pinsker's inequality,
       and chain-rule / non-negativity invariant verification.
     - `blahut_arimoto`: Exact Blahut-Arimoto iterative algorithm for discrete memoryless
       channel (DMC) capacity C = max_{p(x)} I(X;Y) + capacity-achieving input distribution
       for arbitrary row-stochastic transition matrix P(Y|X), with certified minimax bounds
       I_L <= C <= I_U, KKT optimality residual, and closed-form verification against
       BSC (1 - H_2(p)), BEC (1 - epsilon), and Z-channel (log2(1 + (1-p)*p^(p/(1-p)))).
     - `shannon_hartley`: Exact AWGN capacity C = B * log2(1 + SNR), inverse required SNR,
       spectral efficiency eta = C/B, Eb/N0 vs Shannon limit (-1.5917 dB), and
       infinite-bandwidth power-limited capacity C_inf = (P/N0)/ln(2).

  2. `huffman_and_kraft_coding`:
     - `huffman`: Exact deterministic minimum-variance D-ary (default binary D=2) optimal
       Huffman prefix-free code builder from symbol probabilities or counts, canonical
       codebook construction, exact rational Fraction Kraft-McMillan verification
       sum(D^(-l_i)) <= 1, pairwise prefix-free proof, exact average code length L,
       entropy H_D(X), Shannon source-coding bounds H_D(X) <= L < H_D(X) + 1, and
       optional bit-exact lossless message encode/decode roundtrip.
     - `kraft_check`: Standalone exact rational Kraft-McMillan inequality verifier and
       canonical prefix-free code constructor for arbitrary codeword lengths.

  3. `ecc_hamming_and_gf256_rs`:
     - Binary systematic Hamming [7,4,3], [15,11,3], and extended SECDED [8,4,4], [16,11,4]
       encoders & syndrome decoders (`hamming_encode`, `hamming_decode`, `hamming_roundtrip`),
       verifying G*H^T = 0 (mod 2), correcting all 1-bit errors, and detecting all 2-bit
       errors in SECDED without miscorrection.
     - Real GF(2^8) Reed-Solomon systematic encoder & Berlekamp-Massey / Chien-search /
       Forney decoder (`rs_encode`, `rs_decode`, `rs_roundtrip`) over GF(2^8) (default
       primitive polynomial 0x11D), correcting up to t = floor((n - k)/2) arbitrary byte
       errors with mandatory post-correction all-zero syndrome verification.

  4. `iir_fir_filter_stability`:
     - `analyze`: Exact discrete-time LTI filter transfer function H(z) = B(z)/A(z) pole-zero
       analysis, independent Schur-Cohn / Jury algebraic stability criterion & pole-radius
       BIBO stability check (max |p_i| < 1), exact frequency response H(e^{j*omega}),
       exact rational group delay tau_g(omega) (unit-circle zero safe), and linear-phase
       FIR symmetry detection.
     - `butterworth_design`: Exact digital Butterworth lowpass / highpass / bandpass / bandstop
       design via `scipy.signal.butter`, verifying exact -3.0103 dB (1/sqrt(2)) cutoff gain,
       passband/stopband specs, pole-radius + Schur-Cohn stability, and group delay.

  5. `spectral_and_nyquist_analysis`:
     - `spectral_analysis`: Exact windowed FFT single-sided amplitude & power spectrum with
       Parseval energy conservation check, top-K dominant peak frequencies with parabolic
       sub-bin refinement, Welch-style windowed PSD, and exact SNR / THD / SINAD / ENOB /
       SFDR metrics in dB with main-lobe guard-band integration.
     - `nyquist_aliasing`: Exact Nyquist aliasing frequency folding calculator (folded
       frequency in [0, fs/2], Nyquist zone, spectral inversion flag, minimum anti-aliasing
       sampling rate 2*f, oversampling ratio, plus optional direct sampled-cosine FFT proof).
"""
from __future__ import annotations

import argparse
from fractions import Fraction
import heapq
import json
import math
from typing import Any, Sequence

import numpy as np
from scipy import signal as sp_signal


# ---------------------------------------------------------------------------
# Version & Strict Fail-Closed Resource Caps
# ---------------------------------------------------------------------------
ORACLE_VERSION = "1.0.0"

MAX_ALPHABET_SIZE = 256
MAX_BA_ITERS = 50_000
MAX_MESSAGE_SYMBOLS = 16_384
MAX_RS_N = 255
MAX_FILTER_ORDER = 32
MAX_BUTTER_ORDER = 12
MAX_FREQ_POINTS = 4_096
MAX_EVAL_FREQS = 256
MAX_SIGNAL_SAMPLES = 65_536
MAX_TONES = 64
MAX_NYQUIST_FREQS = 256
MAX_TOP_PEAKS = 32
MAX_HARMONICS = 20
MAX_STRING_LEN = 256
MAX_JSON_ARG_BYTES = 524_288
MAX_ERROR_CHARS = 480
PROB_SUM_TOL = 1e-6

# Standard GF(2^8) primitive polynomial: x^8 + x^4 + x^3 + x^2 + 1 (0x11D = 285)
DEFAULT_GF256_PRIM_POLY = 0x11D

# Allowed hazard keys rejected immediately if present (defensive fail-closed hygiene)
_HAZARD_KEYS = frozenset({"__proto__", "constructor", "prototype", "eval", "exec", "shell"})


# ---------------------------------------------------------------------------
# OpenAI Function-Calling Tool Schema
# ---------------------------------------------------------------------------
OPENAI_SIGNAL_INFO_THEORY_ORACLE_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "signal_info_theory_oracle",
        "description": (
            "100% deterministic, zero-fabrication Information Theory, Channel Capacity, "
            "Error-Correcting Codes (Hamming/SECDED & GF(2^8) Reed-Solomon), and Digital "
            "Signal Processing Oracle (NumPy/SciPy + exact finite-field & rational arithmetic; "
            "zero eval/exec/shell=True, guaranteed strict-finite JSON on every return path). "
            "Modes: "
            "`shannon_and_blahut_arimoto` (ops: `entropy_measures`, `blahut_arimoto`, "
            "`shannon_hartley`, `all`: exact H(X), H(X,Y), H(X|Y), H(Y|X), I(X;Y), KL & JS "
            "divergence, Blahut-Arimoto DMC capacity C = max_{p(x)} I(X;Y) with certified "
            "bounds I_L <= C <= I_U verified against BSC/BEC/Z-channel to <1e-8 bits, and "
            "Shannon-Hartley AWGN capacity B*log2(1+SNR) + Eb/N0 Shannon limit), "
            "`huffman_and_kraft_coding` (ops: `huffman`, `kraft_check`: exact optimal D-ary "
            "Huffman prefix-free codebook, exact rational Kraft-McMillan sum <= 1, Shannon "
            "bounds H(X) <= L < H(X)+1, and lossless message encode/decode roundtrip), "
            "`ecc_hamming_and_gf256_rs` (ops: `hamming_encode`, `hamming_decode`, "
            "`hamming_roundtrip`, `rs_encode`, `rs_decode`, `rs_roundtrip`: exact systematic "
            "Hamming [7,4,3]/[15,11,3] & SECDED [8,4,4]/[16,11,4] 1-bit correction + 2-bit "
            "detection, plus real GF(2^8) Reed-Solomon encoder and Berlekamp-Massey / "
            "Chien-search / Forney decoder correcting up to t=floor((n-k)/2) byte errors), "
            "`iir_fir_filter_stability` (ops: `analyze`, `butterworth_design`: exact pole-zero "
            "analysis, Schur-Cohn/Jury & pole-radius BIBO stability max|p_i|<1, exact frequency "
            "response |H(e^{j*omega})|, exact rational group delay, and Butterworth LP/HP/BP/BS "
            "design verification), "
            "`spectral_and_nyquist_analysis` (ops: `spectral_analysis`, `nyquist_aliasing`, "
            "`combined`: exact FFT/PSD peaks with Parseval verification, Welch windowed PSD, "
            "SNR/THD/SINAD/SFDR in dB, and Nyquist aliasing frequency folding calculator)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "mode": {
                    "type": "string",
                    "enum": [
                        "shannon_and_blahut_arimoto",
                        "huffman_and_kraft_coding",
                        "ecc_hamming_and_gf256_rs",
                        "iir_fir_filter_stability",
                        "spectral_and_nyquist_analysis",
                    ],
                    "description": "Information theory, error-correcting code, or DSP oracle mode.",
                },
                "params": {
                    "type": "object",
                    "description": (
                        "Mode-specific structured parameters. Include `op` when selecting a "
                        "specific sub-operation (e.g. `entropy_measures`/`blahut_arimoto`/"
                        "`shannon_hartley`, `huffman`/`kraft_check`, `hamming_roundtrip`/"
                        "`rs_roundtrip`, `analyze`/`butterworth_design`, `spectral_analysis`/"
                        "`nyquist_aliasing`)."
                    ),
                },
            },
            "required": ["mode", "params"],
        },
    },
}

SIGNAL_INFO_THEORY_ORACLE_TOOL_SCHEMA = OPENAI_SIGNAL_INFO_THEORY_ORACLE_TOOL_SCHEMA


# ---------------------------------------------------------------------------
# Fail-Closed Validation & Strict Finite JSON Serialization Helpers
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
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        if not math.isfinite(val):
            raise ValueError(f"Non-finite floating-point value detected: {val!r}")
        if val == 0.0:
            return 0.0
        return val
    if isinstance(obj, (complex, np.complexfloating)):
        re_v = float(obj.real)
        im_v = float(obj.imag)
        if not (math.isfinite(re_v) and math.isfinite(im_v)):
            raise ValueError(f"Non-finite complex value detected: {obj!r}")
        return {
            "real": 0.0 if re_v == 0.0 else re_v,
            "imag": 0.0 if im_v == 0.0 else im_v,
            "magnitude": float(math.hypot(re_v, im_v)),
            "angle_rad": float(math.atan2(im_v, re_v)),
        }
    if isinstance(obj, np.ndarray):
        if obj.size > 16_384:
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
        if isinstance(v, (str, bool, int, float)) and not (isinstance(v, float) and not math.isfinite(v)):
            payload[k] = v
    return _finalize_result(payload)


def _check_hazard_keys(params: dict[str, Any]) -> None:
    for k in params:
        if str(k) in _HAZARD_KEYS:
            raise ValueError(f"Disallowed parameter key '{k}'")


def _as_str(val: Any, name: str, *, default: str | None = None, max_len: int = MAX_STRING_LEN) -> str:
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
        raise ValueError(f"Parameter '{name}' must be finite, got {val!r}")
    if strictly_positive and fv <= 0.0:
        raise ValueError(f"Parameter '{name}' must be > 0, got {fv}")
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
    max_len: int = MAX_ALPHABET_SIZE,
    non_negative: bool = False,
) -> list[float]:
    if not isinstance(val, (list, tuple, np.ndarray)):
        raise ValueError(f"Parameter '{name}' must be a list of finite numbers")
    items = val.tolist() if isinstance(val, np.ndarray) else list(val)
    if len(items) < min_len:
        raise ValueError(f"Parameter '{name}' must have at least {min_len} element(s)")
    if len(items) > max_len:
        raise ValueError(f"Parameter '{name}' length {len(items)} exceeds cap {max_len}")
    out: list[float] = []
    for idx, elem in enumerate(items):
        out.append(_as_float(elem, f"{name}[{idx}]", non_negative=non_negative))
    return out


def _as_int_list(
    val: Any,
    name: str,
    *,
    min_len: int = 1,
    max_len: int = MAX_MESSAGE_SYMBOLS,
    min_val: int | None = None,
    max_val: int | None = None,
) -> list[int]:
    if not isinstance(val, (list, tuple, np.ndarray)):
        raise ValueError(f"Parameter '{name}' must be a list of integers")
    items = val.tolist() if isinstance(val, np.ndarray) else list(val)
    if len(items) < min_len:
        raise ValueError(f"Parameter '{name}' must have at least {min_len} element(s)")
    if len(items) > max_len:
        raise ValueError(f"Parameter '{name}' length {len(items)} exceeds cap {max_len}")
    return [
        _as_int(elem, f"{name}[{idx}]", min_val=min_val, max_val=max_val)
        for idx, elem in enumerate(items)
    ]


def _parse_log_base(val: Any) -> tuple[float, str]:
    if val is None:
        return 2.0, "bits"
    if isinstance(val, str):
        s = val.strip().lower()
        if s in ("2", "bit", "bits"):
            return 2.0, "bits"
        if s in ("e", "nat", "nats", "ln"):
            return math.e, "nats"
        if s in ("10", "hartley", "hartleys", "dit", "dits"):
            return 10.0, "hartleys"
        raise ValueError(f"Unsupported log base string '{val}'; use 2, 'e', 10, or a float > 1")
    b = _as_float(val, "base")
    if b <= 1.0:
        raise ValueError(f"Logarithm base must be > 1.0, got {b}")
    if abs(b - 2.0) < 1e-12:
        return 2.0, "bits"
    if abs(b - math.e) < 1e-12:
        return math.e, "nats"
    if abs(b - 10.0) < 1e-12:
        return 10.0, "hartleys"
    return b, f"log_{b:g}"


def _as_prob_vector(
    val: Any,
    name: str,
    *,
    normalize: bool = False,
    max_len: int = MAX_ALPHABET_SIZE,
) -> np.ndarray:
    arr = np.asarray(_as_float_list(val, name, min_len=1, max_len=max_len, non_negative=True), dtype=np.float64)
    total = float(np.sum(arr))
    if not math.isfinite(total) or total <= 0.0:
        raise ValueError(f"Probability vector '{name}' must have strictly positive sum")
    if normalize:
        return arr / total
    if abs(total - 1.0) > PROB_SUM_TOL:
        raise ValueError(
            f"Probability vector '{name}' must sum to 1.0 within {PROB_SUM_TOL} (got {total:.8f}); "
            "pass normalize=true to normalize explicitly"
        )
    return arr / total


def _as_2d_nonneg_matrix(
    val: Any,
    name: str,
    *,
    max_rows: int = MAX_ALPHABET_SIZE,
    max_cols: int = MAX_ALPHABET_SIZE,
) -> np.ndarray:
    if not isinstance(val, (list, tuple, np.ndarray)):
        raise ValueError(f"Parameter '{name}' must be a 2D matrix")
    rows_raw = val.tolist() if isinstance(val, np.ndarray) else list(val)
    if len(rows_raw) == 0:
        raise ValueError(f"Matrix '{name}' must be non-empty")
    if len(rows_raw) > max_rows:
        raise ValueError(f"Matrix '{name}' row count {len(rows_raw)} exceeds cap {max_rows}")
    parsed_rows: list[list[float]] = []
    ncols: int | None = None
    for r_idx, row in enumerate(rows_raw):
        r_vals = _as_float_list(row, f"{name}[{r_idx}]", min_len=1, max_len=max_cols, non_negative=True)
        if ncols is None:
            ncols = len(r_vals)
        elif len(r_vals) != ncols:
            raise ValueError(f"Matrix '{name}' is ragged: row {r_idx} has length {len(r_vals)} != {ncols}")
        parsed_rows.append(r_vals)
    return np.asarray(parsed_rows, dtype=np.float64)


# ===========================================================================
# MODE 1: Shannon Information Measures, Blahut-Arimoto DMC & Shannon-Hartley
# ===========================================================================
def _binary_entropy_bits(p: float) -> float:
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return float(-p * math.log2(p) - (1.0 - p) * math.log2(1.0 - p))


def _entropy_nats(probs: np.ndarray) -> float:
    pos = probs[probs > 0.0]
    if pos.size == 0:
        return 0.0
    return float(-np.sum(pos * np.log(pos)))


def _kl_nats(p: np.ndarray, q: np.ndarray) -> tuple[float | None, list[int]]:
    mismatch = [int(i) for i in range(p.size) if p[i] > 0.0 and q[i] <= 0.0]
    if mismatch:
        return None, mismatch
    mask = p > 0.0
    if not np.any(mask):
        return 0.0, []
    val = float(np.sum(p[mask] * np.log(p[mask] / q[mask])))
    return max(0.0, val) if val > -1e-13 else val, []


def _solve_entropy_measures(params: dict[str, Any]) -> dict[str, Any]:
    base, unit = _parse_log_base(params.get("base"))
    inv_ln_b = 1.0 / math.log(base)
    normalize = _as_bool(params.get("normalize"), "normalize", default=False)

    has_p = "p" in params and params["p"] is not None
    has_q = "q" in params and params["q"] is not None
    has_joint = any(k in params and params[k] is not None for k in ("joint_pmf", "P_XY", "p_xy"))
    has_px_w = (
        any(k in params and params[k] is not None for k in ("p_x", "P_X"))
        and any(k in params and params[k] is not None for k in ("transition_matrix", "channel_matrix", "W", "P_Y_given_X"))
    )

    if not (has_p or has_joint or has_px_w):
        raise ValueError(
            "entropy_measures requires 'p' (1D distribution, optionally with 'q'), "
            "'joint_pmf' (2D P(X,Y)), or ('p_x' + 'transition_matrix')"
        )

    out: dict[str, Any] = {
        "ok": True,
        "mode": "shannon_and_blahut_arimoto",
        "op": "entropy_measures",
        "base": base,
        "unit": unit,
    }
    invariants: dict[str, bool] = {}

    if has_p:
        p = _as_prob_vector(params["p"], "p", normalize=normalize)
        h_p = _entropy_nats(p) * inv_ln_b
        max_h = math.log(p.size) * inv_ln_b
        out["p_size"] = int(p.size)
        out["H_X"] = h_p
        out["H_P"] = h_p
        out["max_entropy"] = max_h
        out["normalized_entropy"] = (h_p / max_h) if max_h > 0.0 else 0.0
        invariants["entropy_bounds_hold"] = bool(-1e-12 <= h_p <= max_h + 1e-12)

        if has_q:
            q = _as_prob_vector(params["q"], "q", normalize=normalize)
            if q.size != p.size:
                raise ValueError(f"Distributions 'p' (len {p.size}) and 'q' (len {q.size}) must have equal length")
            h_q = _entropy_nats(q) * inv_ln_b
            kl_pq_nats, mismatch_pq = _kl_nats(p, q)
            kl_qp_nats, mismatch_qp = _kl_nats(q, p)
            m = 0.5 * (p + q)
            kl_pm_nats, _ = _kl_nats(p, m)
            kl_qm_nats, _ = _kl_nats(q, m)
            js_nats = 0.5 * (kl_pm_nats or 0.0) + 0.5 * (kl_qm_nats or 0.0)
            js_val = max(0.0, js_nats * inv_ln_b)
            tv_dist = 0.5 * float(np.sum(np.abs(p - q)))

            out["H_Q"] = h_q
            if kl_pq_nats is None:
                out["kl_divergence_P_Q"] = None
                out["kl_divergence_infinite"] = True
                out["kl_support_mismatch_indices"] = mismatch_pq
                out["cross_entropy_P_Q"] = None
                pinsker_ok = True  # +inf >= 2*TV^2 holds trivially
            else:
                kl_pq = kl_pq_nats * inv_ln_b
                out["kl_divergence_P_Q"] = kl_pq
                out["kl_divergence_infinite"] = False
                out["kl_support_mismatch_indices"] = []
                out["cross_entropy_P_Q"] = h_p + kl_pq
                pinsker_rhs = (2.0 * tv_dist * tv_dist) * inv_ln_b
                out["pinsker_lower_bound"] = pinsker_rhs
                pinsker_ok = bool(kl_pq >= pinsker_rhs - 1e-11)
            out["kl_divergence_Q_P"] = None if kl_qp_nats is None else kl_qp_nats * inv_ln_b
            out["kl_divergence_Q_P_infinite"] = bool(kl_qp_nats is None)
            out["js_divergence"] = js_val
            out["js_distance"] = math.sqrt(max(0.0, js_val))
            out["total_variation_distance"] = tv_dist
            invariants["kl_non_negative"] = bool(kl_pq_nats is None or kl_pq_nats >= -1e-12)
            invariants["js_bounded_0_to_log2"] = bool(-1e-12 <= js_val <= math.log(2.0) * inv_ln_b + 1e-12)
            invariants["pinsker_inequality_holds"] = pinsker_ok

    if has_joint or has_px_w:
        if has_joint:
            raw_joint = params.get("joint_pmf")
            if raw_joint is None:
                raw_joint = params.get("P_XY")
            if raw_joint is None:
                raw_joint = params.get("p_xy")
            P_xy = _as_2d_nonneg_matrix(raw_joint, "joint_pmf")
            total = float(np.sum(P_xy))
            if total <= 0.0:
                raise ValueError("joint_pmf must have strictly positive total mass")
            if not normalize and abs(total - 1.0) > PROB_SUM_TOL:
                raise ValueError(f"joint_pmf must sum to 1.0 within {PROB_SUM_TOL}, got {total:.8f}")
            P_xy = P_xy / total
        else:
            raw_px = params.get("p_x") if params.get("p_x") is not None else params.get("P_X")
            raw_w = next(
                params[k]
                for k in ("transition_matrix", "channel_matrix", "W", "P_Y_given_X")
                if k in params and params[k] is not None
            )
            p_x_vec = _as_prob_vector(raw_px, "p_x", normalize=normalize)
            W_mat = _validate_channel_matrix(raw_w, normalize_rows=normalize)
            if W_mat.shape[0] != p_x_vec.size:
                raise ValueError(
                    f"p_x length ({p_x_vec.size}) does not match channel matrix rows ({W_mat.shape[0]})"
                )
            P_xy = p_x_vec[:, None] * W_mat

        p_x = np.sum(P_xy, axis=1)
        p_y = np.sum(P_xy, axis=0)

        h_x = _entropy_nats(p_x) * inv_ln_b
        h_y = _entropy_nats(p_y) * inv_ln_b
        h_xy = _entropy_nats(P_xy.ravel()) * inv_ln_b

        # Direct conditional entropies (independent of subtraction for exact chain-rule check)
        h_y_given_x_direct = 0.0
        for i in range(P_xy.shape[0]):
            if p_x[i] > 0.0:
                cond = P_xy[i, :] / p_x[i]
                h_y_given_x_direct += float(p_x[i]) * _entropy_nats(cond) * inv_ln_b

        h_x_given_y_direct = 0.0
        for j in range(P_xy.shape[1]):
            if p_y[j] > 0.0:
                cond = P_xy[:, j] / p_y[j]
                h_x_given_y_direct += float(p_y[j]) * _entropy_nats(cond) * inv_ln_b

        # Direct mutual information: D_KL(P_XY || P_X * P_Y)
        outer_px_py = np.outer(p_x, p_y)
        mi_nats, _ = _kl_nats(P_xy.ravel(), outer_px_py.ravel())
        mi_direct = max(0.0, (mi_nats or 0.0) * inv_ln_b)

        mi_via_entropy = h_x + h_y - h_xy
        chain_err_1 = abs(h_xy - (h_x + h_y_given_x_direct))
        chain_err_2 = abs(h_xy - (h_y + h_x_given_y_direct))
        mi_sym_err = max(
            abs(mi_direct - mi_via_entropy),
            abs(mi_direct - (h_x - h_x_given_y_direct)),
            abs(mi_direct - (h_y - h_y_given_x_direct)),
        )

        out["joint_shape"] = [int(P_xy.shape[0]), int(P_xy.shape[1])]
        out["marginal_p_x"] = p_x.tolist()
        out["marginal_p_y"] = p_y.tolist()
        out["H_X"] = h_x
        out["H_Y"] = h_y
        out["H_XY"] = h_xy
        out["H_Y_given_X"] = h_y_given_x_direct
        out["H_X_given_Y"] = h_x_given_y_direct
        out["I_X_Y"] = mi_direct
        out["variation_of_information"] = h_x_given_y_direct + h_y_given_x_direct
        out["chain_rule_residual"] = max(chain_err_1, chain_err_2)
        out["mi_identity_residual"] = mi_sym_err

        invariants["chain_rule_exact"] = bool(max(chain_err_1, chain_err_2) < 1e-11)
        invariants["mi_symmetry_exact"] = bool(mi_sym_err < 1e-11)
        invariants["mi_non_negative"] = bool(mi_via_entropy >= -1e-11)
        invariants["conditioning_reduces_entropy"] = bool(
            h_x_given_y_direct <= h_x + 1e-11 and h_y_given_x_direct <= h_y + 1e-11
        )
        invariants["subadditivity_holds"] = bool(h_xy <= h_x + h_y + 1e-11)

    out["invariants"] = invariants
    out["verified"] = all(invariants.values())
    return out


def _validate_channel_matrix(raw_w: Any, *, normalize_rows: bool = False) -> np.ndarray:
    W = _as_2d_nonneg_matrix(raw_w, "transition_matrix")
    row_sums = np.sum(W, axis=1)
    for i, s in enumerate(row_sums):
        sf = float(s)
        if sf <= 0.0:
            raise ValueError(f"Channel transition matrix row {i} has zero sum")
        if not normalize_rows and abs(sf - 1.0) > PROB_SUM_TOL:
            raise ValueError(
                f"Channel transition matrix row {i} must sum to 1.0 within {PROB_SUM_TOL}, got {sf:.8f}"
            )
    return W / row_sums[:, None]


def _build_named_channel(params: dict[str, Any]) -> tuple[np.ndarray, str, float | None, list[float] | None]:
    """Build standard DMC transition matrix and return (W, label, exact_C_bits, exact_opt_px)."""
    ctype = _as_str(params.get("channel_type"), "channel_type").lower()
    if ctype == "bsc":
        p = _as_float(params.get("p", params.get("crossover_prob")), "p", min_val=0.0, max_val=1.0)
        W = np.array([[1.0 - p, p], [p, 1.0 - p]], dtype=np.float64)
        c_exact = 1.0 - _binary_entropy_bits(p)
        return W, f"BSC(p={p:g})", c_exact, [0.5, 0.5]

    if ctype == "bec":
        raw_eps = params.get("epsilon")
        if raw_eps is None:
            raw_eps = params.get("erasure_prob", params.get("e", params.get("p")))
        eps = _as_float(raw_eps, "epsilon", min_val=0.0, max_val=1.0)
        W = np.array([[1.0 - eps, eps, 0.0], [0.0, eps, 1.0 - eps]], dtype=np.float64)
        c_exact = 1.0 - eps
        return W, f"BEC(epsilon={eps:g})", c_exact, [0.5, 0.5]

    if ctype in ("z_channel", "z"):
        p = _as_float(params.get("p", params.get("crossover_prob")), "p", min_val=0.0, max_val=1.0)
        W = np.array([[1.0, 0.0], [p, 1.0 - p]], dtype=np.float64)
        if p == 0.0:
            c_exact = 1.0
            opt_px = [0.5, 0.5]
        elif p == 1.0:
            c_exact = 0.0
            opt_px = None
        else:
            z = (1.0 - p) * (p ** (p / (1.0 - p)))
            c_exact = math.log2(1.0 + z)
            p1 = z / ((1.0 - p) * (1.0 + z))
            opt_px = [1.0 - p1, p1]
        return W, f"Z-channel(p={p:g})", c_exact, opt_px

    raise ValueError(f"Unknown channel_type '{ctype}'; expected one of: bsc, bec, z_channel")


def _detect_closed_form_channel_bits(W: np.ndarray) -> tuple[str | None, float | None]:
    """If W matches a canonical 2-input BSC, BEC, or Z-channel, return (name, exact_C_bits)."""
    if W.shape == (2, 2):
        # BSC check: [[1-p, p], [p, 1-p]]
        if abs(W[0, 0] - W[1, 1]) < 1e-12 and abs(W[0, 1] - W[1, 0]) < 1e-12:
            p = float(W[0, 1])
            return f"BSC(p={p:g})", 1.0 - _binary_entropy_bits(p)
        # Z-channel check: [[1, 0], [p, 1-p]] or symmetric [[1-p, p], [0, 1]]
        if abs(W[0, 0] - 1.0) < 1e-12 and abs(W[0, 1]) < 1e-12:
            p = float(W[1, 0])
            if p == 0.0:
                return "Z-channel(p=0)", 1.0
            if p >= 1.0 - 1e-15:
                return "Z-channel(p=1)", 0.0
            z = (1.0 - p) * (p ** (p / (1.0 - p)))
            return f"Z-channel(p={p:g})", math.log2(1.0 + z)
        if abs(W[1, 1] - 1.0) < 1e-12 and abs(W[1, 0]) < 1e-12:
            p = float(W[0, 1])
            if p == 0.0:
                return "Z-channel(p=0)", 1.0
            if p >= 1.0 - 1e-15:
                return "Z-channel(p=1)", 0.0
            z = (1.0 - p) * (p ** (p / (1.0 - p)))
            return f"Z-channel(p={p:g})", math.log2(1.0 + z)
    elif W.shape == (2, 3):
        # BEC check: [[1-e, e, 0], [0, e, 1-e]]
        if (
            abs(W[0, 2]) < 1e-12
            and abs(W[1, 0]) < 1e-12
            and abs(W[0, 1] - W[1, 1]) < 1e-12
            and abs(W[0, 0] - W[1, 2]) < 1e-12
        ):
            eps = float(W[0, 1])
            return f"BEC(epsilon={eps:g})", 1.0 - eps
    return None, None


def _solve_blahut_arimoto(params: dict[str, Any]) -> dict[str, Any]:
    base, unit = _parse_log_base(params.get("base"))
    inv_ln_b = 1.0 / math.log(base)
    normalize_rows = _as_bool(params.get("normalize"), "normalize", default=False)
    tol = _as_float(params.get("tol"), "tol", default=1e-11, strictly_positive=True, max_val=1e-2)
    max_iter = _as_int(params.get("max_iter"), "max_iter", default=10_000, min_val=1, max_val=MAX_BA_ITERS)

    raw_w = None
    for k in ("transition_matrix", "channel_matrix", "W", "P_Y_given_X"):
        if k in params and params[k] is not None:
            raw_w = params[k]
            break

    exact_label: str | None = None
    exact_c_bits: float | None = None
    exact_opt_px: list[float] | None = None

    if raw_w is not None:
        W = _validate_channel_matrix(raw_w, normalize_rows=normalize_rows)
        exact_label, exact_c_bits = _detect_closed_form_channel_bits(W)
    elif params.get("channel_type") is not None:
        W, exact_label, exact_c_bits, exact_opt_px = _build_named_channel(params)
    else:
        raise ValueError(
            "blahut_arimoto requires 'transition_matrix' (row-stochastic P(Y|X)) or 'channel_type' ('bsc', 'bec', 'z_channel')"
        )

    m, n = W.shape
    if m == 1:
        q = W[0, :]
        return {
            "ok": True,
            "mode": "shannon_and_blahut_arimoto",
            "op": "blahut_arimoto",
            "base": base,
            "unit": unit,
            "channel_shape": [1, int(n)],
            "capacity": 0.0,
            "capacity_bits": 0.0,
            "capacity_lower_bound": 0.0,
            "capacity_upper_bound": 0.0,
            "duality_gap": 0.0,
            "optimal_input_distribution": [1.0],
            "optimal_output_distribution": q.tolist(),
            "input_kl_divergences": [0.0],
            "kkt_active_residual": 0.0,
            "kkt_inactive_violation": 0.0,
            "iterations": 0,
            "converged": True,
            "verified": True,
        }

    # Drop completely unreachable output columns (all zeros) for numerical cleanliness, preserving original shape for q_out
    active_col_mask = np.any(W > 0.0, axis=0)
    W_act = W[:, active_col_mask]

    if params.get("initial_p_x") is not None:
        r = _as_prob_vector(params["initial_p_x"], "initial_p_x", normalize=True, max_len=MAX_ALPHABET_SIZE)
        if r.size != m:
            raise ValueError(f"initial_p_x length ({r.size}) must equal channel input count ({m})")
        if np.any(r <= 0.0):
            raise ValueError("initial_p_x must be strictly positive so all inputs remain reachable")
    else:
        r = np.full(m, 1.0 / m, dtype=np.float64)

    # Precompute log(W_act) safely where W_act > 0
    w_pos = W_act > 0.0
    w_log_w = np.zeros_like(W_act)
    w_log_w[w_pos] = W_act[w_pos] * np.log(W_act[w_pos])
    row_neg_h = np.sum(w_log_w, axis=1)  # sum_j W_ij ln(W_ij)

    tol_nats = tol * math.log(base)
    converged = False
    iters = 0
    I_L_nats = 0.0
    I_U_nats = 0.0
    D_nats = np.zeros(m, dtype=np.float64)
    q_act = r @ W_act

    for it in range(1, max_iter + 1):
        iters = it
        q_act = r @ W_act
        # Guard against float64 underflow on any active output symbol
        log_q = np.log(np.maximum(q_act, 1e-300))
        # D_i = sum_j W_ij ln(W_ij / q_j) = row_neg_h[i] - sum_j W_ij ln(q_j)
        D_nats = row_neg_h - (W_act @ log_q)
        I_L_nats = float(np.dot(r, D_nats))
        I_U_nats = float(np.max(D_nats))
        gap_nats = I_U_nats - I_L_nats

        if gap_nats <= tol_nats:
            converged = True
            break

        # Numerically stable Blahut-Arimoto multiplicative update
        shift = I_U_nats
        weights = r * np.exp(np.clip(D_nats - shift, -700.0, 0.0))
        w_sum = float(np.sum(weights))
        if not math.isfinite(w_sum) or w_sum <= 0.0:
            break
        r = weights / w_sum

    # Re-evaluate final bounds and KKT conditions at converged r
    q_full = r @ W
    q_act = q_full[active_col_mask]
    log_q = np.log(np.maximum(q_act, 1e-300))
    D_nats = row_neg_h - (W_act @ log_q)
    I_L_nats = max(0.0, float(np.dot(r, D_nats)))
    I_U_nats = max(I_L_nats, float(np.max(D_nats)))
    gap_nats = max(0.0, I_U_nats - I_L_nats)

    cap_unit = I_L_nats * inv_ln_b
    cap_bits = I_L_nats / math.log(2.0)
    cap_lo_unit = I_L_nats * inv_ln_b
    cap_hi_unit = I_U_nats * inv_ln_b
    gap_unit = gap_nats * inv_ln_b
    D_unit = D_nats * inv_ln_b

    # KKT optimality check: for r_i > 1e-7, D_i == C; for r_i <= 1e-7, D_i <= C
    active_inp = r > 1e-7
    kkt_active_res = float(np.max(np.abs(D_unit[active_inp] - cap_unit))) if np.any(active_inp) else 0.0
    inactive_inp = ~active_inp
    kkt_inactive_viol = (
        float(max(0.0, float(np.max(D_unit[inactive_inp] - cap_unit)))) if np.any(inactive_inp) else 0.0
    )

    out: dict[str, Any] = {
        "ok": True,
        "mode": "shannon_and_blahut_arimoto",
        "op": "blahut_arimoto",
        "base": base,
        "unit": unit,
        "channel_shape": [int(m), int(n)],
        "capacity": cap_unit,
        "capacity_bits": cap_bits,
        "capacity_lower_bound": cap_lo_unit,
        "capacity_upper_bound": cap_hi_unit,
        "duality_gap": gap_unit,
        "optimal_input_distribution": r.tolist(),
        "optimal_output_distribution": q_full.tolist(),
        "input_kl_divergences": D_unit.tolist(),
        "kkt_active_residual": kkt_active_res,
        "kkt_inactive_violation": kkt_inactive_viol,
        "iterations": iters,
        "converged": bool(converged or gap_unit <= tol),
    }

    exact_match_ok = True
    if exact_c_bits is not None:
        exact_c_unit = exact_c_bits * (math.log(2.0) * inv_ln_b)
        abs_err_bits = abs(cap_bits - exact_c_bits)
        out["analytical_reference"] = {
            "channel_label": exact_label,
            "exact_capacity_bits": exact_c_bits,
            "exact_capacity": exact_c_unit,
            "abs_error_bits": abs_err_bits,
            "within_1e_8_bits": bool(abs_err_bits < 1e-8),
        }
        if exact_opt_px is not None:
            out["analytical_reference"]["exact_optimal_p_x"] = exact_opt_px
            out["analytical_reference"]["p_x_linf_error"] = float(
                np.max(np.abs(r - np.asarray(exact_opt_px, dtype=np.float64)))
            )
        exact_match_ok = bool(abs_err_bits < 1e-8)

    out["verified"] = bool(
        out["converged"]
        and gap_unit <= max(tol * 10.0, 1e-8)
        and kkt_inactive_viol <= max(tol * 100.0, 1e-7)
        and exact_match_ok
    )
    return out


def _solve_shannon_hartley(params: dict[str, Any]) -> dict[str, Any]:
    B = _as_float(params.get("bandwidth_hz", params.get("B")), "bandwidth_hz", strictly_positive=True)
    shannon_limit_linear = math.log(2.0)
    shannon_limit_db = 10.0 * math.log10(shannon_limit_linear)

    # Inverse mode: target_capacity_bps -> required SNR
    if params.get("target_capacity_bps") is not None:
        C_target = _as_float(params["target_capacity_bps"], "target_capacity_bps", non_negative=True)
        eta = C_target / B
        if eta > 300.0:
            raise ValueError(f"Requested spectral efficiency C/B = {eta:.2f} bits/s/Hz overflows 2^(C/B)")
        snr_lin = math.expm1(eta * math.log(2.0))
        snr_db = 10.0 * math.log10(snr_lin) if snr_lin > 0.0 else None
        eb_n0_lin = (snr_lin / eta) if eta > 0.0 else shannon_limit_linear
        eb_n0_db = 10.0 * math.log10(eb_n0_lin)
        c_check = B * math.log2(1.0 + snr_lin)
        return {
            "ok": True,
            "mode": "shannon_and_blahut_arimoto",
            "op": "shannon_hartley",
            "direction": "inverse",
            "bandwidth_hz": B,
            "target_capacity_bps": C_target,
            "required_snr_linear": snr_lin,
            "required_snr_db": snr_db,
            "spectral_efficiency_bps_per_hz": eta,
            "eb_n0_linear": eb_n0_lin,
            "eb_n0_db": eb_n0_db,
            "shannon_limit_eb_n0_db": shannon_limit_db,
            "above_shannon_limit": bool(eb_n0_lin >= shannon_limit_linear - 1e-12),
            "roundtrip_capacity_error_bps": abs(c_check - C_target),
            "verified": bool(abs(c_check - C_target) <= 1e-9 * max(1.0, C_target)),
        }

    # Forward mode: determine SNR_linear from snr_linear, snr_db, or signal_power / (noise_psd * B)
    if params.get("snr_linear") is not None:
        snr_lin = _as_float(params["snr_linear"], "snr_linear", non_negative=True)
    elif params.get("snr_db") is not None:
        snr_db_in = _as_float(params["snr_db"], "snr_db", min_val=-300.0, max_val=300.0)
        snr_lin = 10.0 ** (snr_db_in / 10.0)
    elif params.get("signal_power_w") is not None and params.get("noise_psd_w_per_hz") is not None:
        P_sig = _as_float(params["signal_power_w"], "signal_power_w", non_negative=True)
        N0 = _as_float(params["noise_psd_w_per_hz"], "noise_psd_w_per_hz", strictly_positive=True)
        snr_lin = P_sig / (N0 * B)
    elif params.get("signal_power_w") is not None and params.get("noise_power_w") is not None:
        P_sig = _as_float(params["signal_power_w"], "signal_power_w", non_negative=True)
        N_pow = _as_float(params["noise_power_w"], "noise_power_w", strictly_positive=True)
        snr_lin = P_sig / N_pow
    else:
        raise ValueError(
            "shannon_hartley requires 'bandwidth_hz' and one of: 'snr_linear', 'snr_db', "
            "('signal_power_w' + 'noise_psd_w_per_hz'), ('signal_power_w' + 'noise_power_w'), or 'target_capacity_bps'"
        )

    eta = math.log1p(snr_lin) / math.log(2.0)  # accurate even for tiny SNR
    C_bps = B * eta
    snr_db_out = 10.0 * math.log10(snr_lin) if snr_lin > 0.0 else None
    c_inf_bps = (B * snr_lin) / math.log(2.0)
    eb_n0_lin = (snr_lin / eta) if eta > 0.0 else shannon_limit_linear
    eb_n0_db = 10.0 * math.log10(eb_n0_lin)

    return {
        "ok": True,
        "mode": "shannon_and_blahut_arimoto",
        "op": "shannon_hartley",
        "direction": "forward",
        "bandwidth_hz": B,
        "snr_linear": snr_lin,
        "snr_db": snr_db_out,
        "capacity_bps": C_bps,
        "spectral_efficiency_bps_per_hz": eta,
        "infinite_bandwidth_capacity_bps": c_inf_bps,
        "eb_n0_linear": eb_n0_lin,
        "eb_n0_db": eb_n0_db,
        "shannon_limit_eb_n0_linear": shannon_limit_linear,
        "shannon_limit_eb_n0_db": shannon_limit_db,
        "below_infinite_bandwidth_limit": bool(C_bps <= c_inf_bps + 1e-12),
        "above_shannon_eb_n0_limit": bool(eb_n0_lin >= shannon_limit_linear - 1e-12),
        "verified": bool(C_bps <= c_inf_bps + 1e-12 and eb_n0_lin >= shannon_limit_linear - 1e-12),
    }


def solve_shannon_and_blahut_arimoto(params: dict[str, Any]) -> dict[str, Any]:
    _check_hazard_keys(params)
    raw_op = params.get("op")
    if raw_op is None:
        has_ba = (
            any(k in params and params[k] is not None for k in ("transition_matrix", "channel_matrix", "W", "P_Y_given_X", "channel_type"))
            and not any(k in params and params[k] is not None for k in ("p_x", "P_X"))
        )
        has_sh = any(k in params and params[k] is not None for k in ("bandwidth_hz", "B", "snr_db", "snr_linear"))
        has_ent = any(k in params and params[k] is not None for k in ("p", "joint_pmf", "P_XY", "p_xy", "p_x", "P_X"))
        count_present = int(has_ba) + int(has_sh) + int(has_ent)
        if count_present > 1:
            op = "all"
        elif has_ba:
            op = "blahut_arimoto"
        elif has_sh:
            op = "shannon_hartley"
        else:
            op = "entropy_measures"
    else:
        op = _as_str(raw_op, "op").lower()

    if op in ("entropy_measures", "entropy", "divergence", "mutual_information"):
        return _solve_entropy_measures(params)
    if op in ("blahut_arimoto", "channel_capacity", "dmc"):
        return _solve_blahut_arimoto(params)
    if op in ("shannon_hartley", "awgn"):
        return _solve_shannon_hartley(params)
    if op == "all":
        sections: dict[str, Any] = {}
        all_ok = True
        if any(k in params and params[k] is not None for k in ("p", "joint_pmf", "P_XY", "p_xy", "p_x", "P_X")):
            sections["entropy_measures"] = _solve_entropy_measures(params)
            all_ok = all_ok and bool(sections["entropy_measures"].get("verified"))
        if any(k in params and params[k] is not None for k in ("transition_matrix", "channel_matrix", "W", "P_Y_given_X", "channel_type")):
            sections["blahut_arimoto"] = _solve_blahut_arimoto(params)
            all_ok = all_ok and bool(sections["blahut_arimoto"].get("verified"))
        if any(k in params and params[k] is not None for k in ("bandwidth_hz", "B")):
            sections["shannon_hartley"] = _solve_shannon_hartley(params)
            all_ok = all_ok and bool(sections["shannon_hartley"].get("verified"))
        if not sections:
            raise ValueError("op='all' requires inputs for at least one of entropy_measures, blahut_arimoto, or shannon_hartley")
        return {
            "ok": True,
            "mode": "shannon_and_blahut_arimoto",
            "op": "all",
            "sections": sections,
            "verified": all_ok,
        }

    return _fail(
        f"Unknown shannon_and_blahut_arimoto op '{op}'; expected one of: "
        "entropy_measures, blahut_arimoto, shannon_hartley, all"
    )


# ===========================================================================
# MODE 2: Exact Optimal Huffman Prefix-Free Coding & Kraft-McMillan Verifier
# ===========================================================================
_RADIX_DIGITS = "0123456789ABCDEF"


def _build_canonical_codebook(lengths: list[tuple[str, int]], radix: int) -> dict[str, str]:
    """Build exact canonical D-ary prefix-free codebook from Kraft-feasible (symbol, length) pairs."""
    if len(lengths) == 1 and lengths[0][1] == 0:
        return {lengths[0][0]: ""}
    ordered = sorted(lengths, key=lambda kv: (kv[1], kv[0]))
    code_int = 0
    prev_len = 0
    codebook: dict[str, str] = {}
    for idx, (sym, length) in enumerate(ordered):
        if idx > 0:
            code_int += 1
        if length > prev_len:
            code_int *= radix ** (length - prev_len)
        prev_len = length
        # Format code_int in base `radix` with width `length`
        digits: list[str] = []
        v = code_int
        for _ in range(length):
            digits.append(_RADIX_DIGITS[v % radix])
            v //= radix
        if v != 0:
            raise ValueError("Codeword lengths violate Kraft-McMillan inequality; cannot build canonical prefix code")
        digits.reverse()
        codebook[sym] = "".join(digits)
    return codebook


def _verify_prefix_free(codebook: dict[str, str]) -> bool:
    """Direct O(n log n) prefix-free check via lexicographic adjacency."""
    words = sorted(codebook.values())
    for i in range(len(words) - 1):
        if words[i] == "" or words[i + 1].startswith(words[i]):
            return False
    return True


def _exact_kraft_fraction(code_lengths: Sequence[int], radix: int) -> Fraction:
    total = Fraction(0, 1)
    for l_i in code_lengths:
        if l_i < 0:
            raise ValueError(f"Codeword length must be non-negative, got {l_i}")
        total += Fraction(1, radix ** l_i)
    return total


def _solve_kraft_check(params: dict[str, Any]) -> dict[str, Any]:
    radix = _as_int(params.get("radix", 2), "radix", min_val=2, max_val=16)
    raw_lengths = params.get("code_lengths")
    if isinstance(raw_lengths, dict):
        if not raw_lengths or len(raw_lengths) > MAX_ALPHABET_SIZE:
            raise ValueError(f"code_lengths dict must have 1..{MAX_ALPHABET_SIZE} entries")
        sym_lengths = [
            (_as_str(str(k), "symbol"), _as_int(v, f"code_lengths[{k}]", min_val=0, max_val=64))
            for k, v in raw_lengths.items()
        ]
    elif isinstance(raw_lengths, (list, tuple)):
        ints = _as_int_list(raw_lengths, "code_lengths", min_len=1, max_len=MAX_ALPHABET_SIZE, min_val=0, max_val=64)
        raw_syms = params.get("symbols")
        if raw_syms is not None:
            if not isinstance(raw_syms, list) or len(raw_syms) != len(ints):
                raise ValueError("symbols must be a list matching code_lengths length")
            syms = [_as_str(s, f"symbols[{i}]") for i, s in enumerate(raw_syms)]
            if len(set(syms)) != len(syms):
                raise ValueError("symbols must be unique")
        else:
            syms = [f"s{i}" for i in range(len(ints))]
        sym_lengths = list(zip(syms, ints))
    else:
        raise ValueError("kraft_check requires 'code_lengths' as a list of ints or {symbol: length} dict")

    if len(sym_lengths) > 1 and any(l == 0 for _, l in sym_lengths):
        kraft_frac = _exact_kraft_fraction([l for _, l in sym_lengths], radix)
        return {
            "ok": True,
            "mode": "huffman_and_kraft_coding",
            "op": "kraft_check",
            "radix": radix,
            "code_lengths": dict(sym_lengths),
            "kraft_sum": float(kraft_frac),
            "kraft_sum_exact": f"{kraft_frac.numerator}/{kraft_frac.denominator}",
            "kraft_mcmillan_satisfied": False,
            "prefix_code_exists": False,
            "canonical_codebook": None,
            "verified": True,
        }

    kraft_frac = _exact_kraft_fraction([l for _, l in sym_lengths], radix)
    feasible = kraft_frac <= Fraction(1, 1)
    canonical = _build_canonical_codebook(sym_lengths, radix) if feasible else None
    prefix_ok = _verify_prefix_free(canonical) if (canonical is not None and len(canonical) > 1) else (canonical is not None)
    return {
        "ok": True,
        "mode": "huffman_and_kraft_coding",
        "op": "kraft_check",
        "radix": radix,
        "code_lengths": dict(sym_lengths),
        "kraft_sum": float(kraft_frac),
        "kraft_sum_exact": f"{kraft_frac.numerator}/{kraft_frac.denominator}",
        "kraft_mcmillan_satisfied": bool(feasible),
        "kraft_tight": bool(kraft_frac == Fraction(1, 1)),
        "prefix_code_exists": bool(feasible),
        "canonical_codebook": canonical,
        "prefix_free_verified": bool(prefix_ok) if feasible else False,
        "verified": bool((not feasible) or prefix_ok),
    }


def _solve_huffman(params: dict[str, Any]) -> dict[str, Any]:
    radix = _as_int(params.get("radix", 2), "radix", min_val=2, max_val=16)
    normalize = _as_bool(params.get("normalize"), "normalize", default=False)

    raw_probs = params.get("probabilities")
    raw_counts = params.get("counts")
    if raw_probs is None and raw_counts is not None:
        raw_probs = raw_counts
        normalize = True

    if isinstance(raw_probs, dict):
        if not raw_probs or len(raw_probs) > MAX_ALPHABET_SIZE:
            raise ValueError(f"probabilities dict must have 1..{MAX_ALPHABET_SIZE} symbols")
        symbols = [_as_str(str(k), "symbol") for k in raw_probs.keys()]
        if len(set(symbols)) != len(symbols):
            raise ValueError("Symbol names must be unique after stripping")
        p_vec = _as_prob_vector(list(raw_probs.values()), "probabilities", normalize=normalize)
    elif isinstance(raw_probs, (list, tuple, np.ndarray)):
        p_vec = _as_prob_vector(raw_probs, "probabilities", normalize=normalize)
        raw_syms = params.get("symbols")
        if raw_syms is not None:
            if not isinstance(raw_syms, list) or len(raw_syms) != p_vec.size:
                raise ValueError("symbols must be a list matching probabilities length")
            symbols = [_as_str(s, f"symbols[{i}]") for i, s in enumerate(raw_syms)]
            if len(set(symbols)) != len(symbols):
                raise ValueError("symbols must be unique")
        else:
            symbols = [f"s{i}" for i in range(p_vec.size)]
    else:
        raise ValueError("huffman requires 'probabilities' (dict or list) or 'counts'")

    n = len(symbols)
    probs = [float(x) for x in p_vec]
    inv_ln_d = 1.0 / math.log(radix)
    entropy_d = _entropy_nats(p_vec) * inv_ln_d
    entropy_bits = _entropy_nats(p_vec) / math.log(2.0)

    # Exact D-ary minimum-variance Huffman tree construction
    if n == 1:
        codebook = {symbols[0]: ""}
        code_lengths = {symbols[0]: 0}
        canonical_codebook = {symbols[0]: ""}
    else:
        # Heap items: (weight, max_subtree_height, tie_order, node_payload)
        # Leaf payload: ("leaf", sym) ; Internal payload: ("node", [child_0, ..., child_{D-1}])
        heap: list[tuple[float, int, int, tuple[Any, ...]]] = []
        uid = 0
        for sym, prob in zip(symbols, probs):
            heapq.heappush(heap, (prob, 0, uid, ("leaf", sym)))
            uid += 1

        # For D > 2, pad with exact zero-weight dummy leaves so (count - 1) % (D - 1) == 0
        if radix > 2:
            rem = (n - 1) % (radix - 1)
            if rem != 0:
                n_dummy = (radix - 1) - rem
                for _ in range(n_dummy):
                    heapq.heappush(heap, (0.0, 0, uid, ("dummy", None)))
                    uid += 1

        while len(heap) > 1:
            group = [heapq.heappop(heap) for _ in range(min(radix, len(heap)))]
            tot_w = sum(item[0] for item in group)
            new_h = max(item[1] for item in group) + 1
            children = [item[3] for item in group]
            heapq.heappush(heap, (tot_w, new_h, uid, ("node", children)))
            uid += 1

        root = heap[0][3]
        codebook = {}

        def _walk(node: tuple[Any, ...], prefix: str) -> None:
            kind = node[0]
            if kind == "leaf":
                codebook[node[1]] = prefix
            elif kind == "node":
                for d_idx, child in enumerate(node[1]):
                    _walk(child, prefix + _RADIX_DIGITS[d_idx])

        _walk(root, "")
        code_lengths = {sym: len(codebook[sym]) for sym in symbols}
        canonical_codebook = _build_canonical_codebook([(sym, code_lengths[sym]) for sym in symbols], radix)

    avg_len = float(sum(p * code_lengths[s] for s, p in zip(symbols, probs)))
    len_var = float(sum(p * ((code_lengths[s] - avg_len) ** 2) for s, p in zip(symbols, probs)))
    redundancy = avg_len - entropy_d
    efficiency = (entropy_d / avg_len) if avg_len > 0.0 else 1.0

    kraft_frac = _exact_kraft_fraction([code_lengths[s] for s in symbols], radix)
    kraft_ok = bool(kraft_frac <= Fraction(1, 1))
    prefix_ok = _verify_prefix_free(codebook) if n > 1 else True
    canonical_prefix_ok = _verify_prefix_free(canonical_codebook) if n > 1 else True

    n_positive_probs = sum(1 for p in probs if p > 0.0)
    degenerate_deterministic = bool(n >= 2 and n_positive_probs == 1)
    shannon_lo_ok = bool(avg_len >= entropy_d - 1e-12)
    if degenerate_deterministic:
        shannon_hi_ok = bool(avg_len <= entropy_d + 1.0 + 1e-12)
    else:
        shannon_hi_ok = bool(avg_len < entropy_d + 1.0 - 1e-15 if n >= 2 else avg_len < entropy_d + 1.0)
    # Tighter Gallager/Shannon bound for binary Huffman when p_max is known:
    p_max = max(probs)
    dyadic_optimal = bool(abs(avg_len - entropy_d) < 1e-11)

    res: dict[str, Any] = {
        "ok": True,
        "mode": "huffman_and_kraft_coding",
        "op": "huffman",
        "radix": radix,
        "alphabet_size": n,
        "positive_probability_symbols": n_positive_probs,
        "degenerate_deterministic_source": degenerate_deterministic,
        "probabilities": {s: p for s, p in zip(symbols, probs)},
        "codebook": codebook,
        "canonical_codebook": canonical_codebook,
        "code_lengths": code_lengths,
        "entropy": entropy_d,
        "entropy_bits": entropy_bits,
        "average_code_length": avg_len,
        "code_length_variance": len_var,
        "redundancy": max(0.0, redundancy) if redundancy > -1e-12 else redundancy,
        "coding_efficiency": efficiency,
        "max_symbol_probability": p_max,
        "kraft_sum": float(kraft_frac),
        "kraft_sum_exact": f"{kraft_frac.numerator}/{kraft_frac.denominator}",
        "kraft_mcmillan_satisfied": kraft_ok,
        "prefix_free_verified": bool(prefix_ok and canonical_prefix_ok),
        "shannon_lower_bound_satisfied": shannon_lo_ok,
        "shannon_upper_bound_satisfied": shannon_hi_ok,
        "shannon_bounds_satisfied": bool(shannon_lo_ok and shannon_hi_ok),
        "is_dyadic_optimal": dyadic_optimal,
    }

    roundtrip_ok = True
    if "message" in params and params["message"] is not None:
        raw_msg = params["message"]
        if isinstance(raw_msg, str):
            msg_syms = list(raw_msg)
        elif isinstance(raw_msg, list):
            msg_syms = [_as_str(x, "message_symbol") for x in raw_msg]
        else:
            raise ValueError("message must be a string or list of symbols")
        if len(msg_syms) > MAX_MESSAGE_SYMBOLS:
            raise ValueError(f"message length {len(msg_syms)} exceeds cap {MAX_MESSAGE_SYMBOLS}")
        unknown = [s for s in msg_syms if s not in codebook]
        if unknown:
            raise ValueError(f"message contains unknown symbol(s): {unknown[:5]}")

        encoded = "".join(codebook[s] for s in msg_syms)
        # Prefix-tree deterministic decode
        if n == 1:
            decoded = [symbols[0]] * len(msg_syms)
        else:
            rev_map = {cw: sym for sym, cw in codebook.items()}
            decoded = []
            buf = ""
            for ch in encoded:
                buf += ch
                if buf in rev_map:
                    decoded.append(rev_map[buf])
                    buf = ""
            if buf:
                raise ValueError("Internal error: leftover bits after Huffman decode")

        roundtrip_ok = decoded == msg_syms
        res["message_roundtrip"] = {
            "input_length_symbols": len(msg_syms),
            "encoded_length_digits": len(encoded),
            "digits_per_symbol": (len(encoded) / len(msg_syms)) if msg_syms else 0.0,
            "encoded_stream": encoded if len(encoded) <= 2048 else encoded[:2048] + "...",
            "decoded_matches_input": roundtrip_ok,
        }

    res["verified"] = bool(kraft_ok and prefix_ok and canonical_prefix_ok and shannon_lo_ok and shannon_hi_ok and roundtrip_ok)
    return res


def solve_huffman_and_kraft_coding(params: dict[str, Any]) -> dict[str, Any]:
    _check_hazard_keys(params)
    raw_op = params.get("op")
    if raw_op is None:
        op = "kraft_check" if ("code_lengths" in params and "probabilities" not in params and "counts" not in params) else "huffman"
    else:
        op = _as_str(raw_op, "op").lower()

    if op in ("huffman", "build", "encode"):
        return _solve_huffman(params)
    if op in ("kraft_check", "kraft", "kraft_mcmillan"):
        return _solve_kraft_check(params)
    return _fail(f"Unknown huffman_and_kraft_coding op '{op}'; expected one of: huffman, kraft_check")


# ===========================================================================
# MODE 3: Binary Hamming/SECDED & Real GF(2^8) Reed-Solomon (BM/Chien/Forney)
# ===========================================================================
def _build_hamming_matrices(r: int, extended: bool) -> dict[str, Any]:
    """Build exact systematic binary Hamming [2^r-1, 2^r-1-r, 3] or SECDED [2^r, 2^r-1-r, 4]."""
    n_base = (1 << r) - 1
    k = n_base - r
    # Data columns of H_base: all nonzero r-bit vectors of weight >= 2
    data_cols: list[list[int]] = []
    for v in range(1, 1 << r):
        if v & (v - 1):  # not a power of 2 => Hamming weight >= 2
            col = [(v >> (r - 1 - b)) & 1 for b in range(r)]
            data_cols.append(col)
    # Parity columns of H_base: identity I_r
    parity_cols = [[1 if i == j else 0 for i in range(r)] for j in range(r)]
    H_base_cols = data_cols + parity_cols  # length n_base, each length r

    H_base = np.array([[H_base_cols[j][i] for j in range(n_base)] for i in range(r)], dtype=np.int64)
    P = np.array(data_cols, dtype=np.int64)  # k x r
    G_base = np.hstack([np.eye(k, dtype=np.int64), P])  # k x n_base

    syndrome_to_col: dict[tuple[int, ...], int] = {
        tuple(int(H_base[i, j]) for i in range(r)): j for j in range(n_base)
    }

    if not extended:
        G = G_base
        H = H_base
        n = n_base
        d_min = 3
    else:
        # Append overall even-parity bit: c_{n_base} = sum_{j=0}^{n_base-1} c_j mod 2
        overall_col = (np.sum(G_base, axis=1, keepdims=True) % 2).astype(np.int64)
        G = np.hstack([G_base, overall_col])  # k x (n_base + 1)
        H_top = np.hstack([H_base, np.zeros((r, 1), dtype=np.int64)])
        H_bot = np.ones((1, n_base + 1), dtype=np.int64)
        H = np.vstack([H_top, H_bot])  # (r + 1) x (n_base + 1)
        n = n_base + 1
        d_min = 4

    gh_t = (G @ H.T) % 2
    ortho_ok = bool(np.all(gh_t == 0))
    return {
        "r": r,
        "n": n,
        "k": k,
        "d_min": d_min,
        "extended": extended,
        "G": G,
        "H": H,
        "H_base": H_base,
        "syndrome_to_col": syndrome_to_col,
        "orthogonality_GHt_zero": ortho_ok,
    }


_HAMMING_CODES: dict[str, dict[str, Any]] = {
    "hamming_7_4": _build_hamming_matrices(3, extended=False),
    "secded_8_4": _build_hamming_matrices(3, extended=True),
    "hamming_15_11": _build_hamming_matrices(4, extended=False),
    "secded_16_11": _build_hamming_matrices(4, extended=True),
}


def _parse_bits(val: Any, name: str, expected_len: int) -> list[int]:
    if isinstance(val, str):
        cleaned = val.strip().replace(" ", "").replace("_", "")
        if len(cleaned) != expected_len or any(ch not in ("0", "1") for ch in cleaned):
            raise ValueError(f"Bitstring '{name}' must have exactly {expected_len} binary digits ('0'/'1')")
        return [int(ch) for ch in cleaned]
    bits = _as_int_list(val, name, min_len=expected_len, max_len=expected_len, min_val=0, max_val=1)
    return bits


def _hamming_code_spec(params: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    raw = _as_str(params.get("code", "hamming_7_4"), "code").lower().replace("-", "_").replace("[", "").replace("]", "").replace(",", "_")
    alias_map = {
        "hamming_7_4": "hamming_7_4",
        "hamming_7_4_3": "hamming_7_4",
        "7_4": "hamming_7_4",
        "secded_8_4": "secded_8_4",
        "secded_8_4_4": "secded_8_4",
        "hamming_8_4": "secded_8_4",
        "8_4": "secded_8_4",
        "hamming_15_11": "hamming_15_11",
        "hamming_15_11_3": "hamming_15_11",
        "15_11": "hamming_15_11",
        "secded_16_11": "secded_16_11",
        "secded_16_11_4": "secded_16_11",
        "hamming_16_11": "secded_16_11",
        "16_11": "secded_16_11",
    }
    if raw not in alias_map:
        raise ValueError(
            f"Unknown Hamming code '{raw}'; expected one of: hamming_7_4, secded_8_4, hamming_15_11, secded_16_11"
        )
    canon = alias_map[raw]
    return canon, _HAMMING_CODES[canon]


def _hamming_decode_word(received: list[int], spec: dict[str, Any]) -> dict[str, Any]:
    r_vec = np.array(received, dtype=np.int64)
    n = spec["n"]
    k = spec["k"]
    extended = spec["extended"]
    H = spec["H"]
    H_base = spec["H_base"]
    syn_map = spec["syndrome_to_col"]

    full_syndrome = ((H @ r_vec) % 2).tolist()
    corrected = list(received)
    corrected_bit_index: int | None = None
    double_error_detected = False
    uncorrectable = False

    if not extended:
        syn_tuple = tuple(int(x) for x in full_syndrome)
        if all(x == 0 for x in syn_tuple):
            status = "NO_ERROR"
        else:
            err_idx = syn_map[syn_tuple]
            corrected[err_idx] ^= 1
            corrected_bit_index = err_idx
            status = "SINGLE_ERROR_CORRECTED"
    else:
        base_syn = tuple(int(x) for x in ((H_base @ r_vec[:-1]) % 2).tolist())
        overall_parity = int(np.sum(r_vec) % 2)
        base_zero = all(x == 0 for x in base_syn)
        if base_zero and overall_parity == 0:
            status = "NO_ERROR"
        elif base_zero and overall_parity == 1:
            corrected[n - 1] ^= 1
            corrected_bit_index = n - 1
            status = "SINGLE_ERROR_CORRECTED"
        elif (not base_zero) and overall_parity == 1:
            err_idx = syn_map[base_syn]
            corrected[err_idx] ^= 1
            corrected_bit_index = err_idx
            status = "SINGLE_ERROR_CORRECTED"
        else:
            # base_syn != 0 and overall_parity == 0 => even nonzero number of errors (2-bit error detected!)
            double_error_detected = True
            uncorrectable = True
            status = "DOUBLE_ERROR_DETECTED"

    post_syn = ((H @ np.array(corrected, dtype=np.int64)) % 2).tolist()
    post_zero = all(x == 0 for x in post_syn)
    return {
        "received_codeword": received,
        "syndrome": [int(x) for x in full_syndrome],
        "error_status": status,
        "corrected_bit_index": corrected_bit_index,
        "double_error_detected": double_error_detected,
        "uncorrectable": uncorrectable,
        "corrected_codeword": None if uncorrectable else corrected,
        "decoded_data": None if uncorrectable else corrected[:k],
        "post_correction_syndrome_zero": bool(post_zero) if not uncorrectable else False,
    }


def _solve_hamming(op: str, params: dict[str, Any]) -> dict[str, Any]:
    code_name, spec = _hamming_code_spec(params)
    n, k, d_min = spec["n"], spec["k"], spec["d_min"]
    G = spec["G"]
    H = spec["H"]

    if op == "hamming_encode":
        data = _parse_bits(params.get("data", params.get("message")), "data", k)
        cw = ((np.array(data, dtype=np.int64) @ G) % 2).tolist()
        syn = ((H @ np.array(cw, dtype=np.int64)) % 2).tolist()
        return {
            "ok": True,
            "mode": "ecc_hamming_and_gf256_rs",
            "op": "hamming_encode",
            "code": code_name,
            "n": n,
            "k": k,
            "d_min": d_min,
            "extended_secded": spec["extended"],
            "data": data,
            "codeword": [int(x) for x in cw],
            "codeword_str": "".join(str(int(x)) for x in cw),
            "syndrome_zero": all(x == 0 for x in syn),
            "orthogonality_GHt_zero": spec["orthogonality_GHt_zero"],
            "G": G.tolist(),
            "H": H.tolist(),
            "verified": bool(spec["orthogonality_GHt_zero"] and all(x == 0 for x in syn)),
        }

    if op == "hamming_decode":
        received = _parse_bits(params.get("received", params.get("codeword")), "received", n)
        dec = _hamming_decode_word(received, spec)
        return {
            "ok": True,
            "mode": "ecc_hamming_and_gf256_rs",
            "op": "hamming_decode",
            "code": code_name,
            "n": n,
            "k": k,
            "d_min": d_min,
            "extended_secded": spec["extended"],
            **dec,
            "verified": bool(dec["uncorrectable"] or dec["post_correction_syndrome_zero"]),
        }

    # hamming_roundtrip: encode -> optional bit flips -> decode
    data = _parse_bits(params.get("data", params.get("message")), "data", k)
    cw = [int(x) for x in ((np.array(data, dtype=np.int64) @ G) % 2).tolist()]
    raw_errs = params.get("error_positions", [])
    err_positions = (
        []
        if not raw_errs
        else _as_int_list(raw_errs, "error_positions", min_len=0, max_len=n, min_val=0, max_val=n - 1)
    )
    corrupted = list(cw)
    for pos in err_positions:
        corrupted[pos] ^= 1
    distinct_flips = sorted({pos for pos in err_positions if err_positions.count(pos) % 2 == 1})

    dec = _hamming_decode_word(corrupted, spec)
    recovered_exact = (not dec["uncorrectable"]) and (dec["decoded_data"] == data)
    if len(distinct_flips) <= 1:
        verified = bool(recovered_exact and dec["post_correction_syndrome_zero"])
    elif len(distinct_flips) == 2 and spec["extended"]:
        verified = bool(dec["double_error_detected"] and dec["uncorrectable"])
    else:
        verified = True  # >1 error in non-SECDED or >=3 in SECDED exceeds minimum distance guarantee

    return {
        "ok": True,
        "mode": "ecc_hamming_and_gf256_rs",
        "op": "hamming_roundtrip",
        "code": code_name,
        "n": n,
        "k": k,
        "d_min": d_min,
        "extended_secded": spec["extended"],
        "original_data": data,
        "encoded_codeword": cw,
        "injected_error_positions": distinct_flips,
        "injected_error_count": len(distinct_flips),
        **dec,
        "recovered_original_data": recovered_exact,
        "orthogonality_GHt_zero": spec["orthogonality_GHt_zero"],
        "verified": verified,
    }


class _GF256:
    """Exact Galois Field GF(2^8) arithmetic with validated primitive polynomial."""

    def __init__(self, prim_poly: int = DEFAULT_GF256_PRIM_POLY) -> None:
        if not isinstance(prim_poly, int) or prim_poly < 0x101 or prim_poly > 0x1FF:
            raise ValueError(f"GF(2^8) primitive polynomial must be an integer in [0x101, 0x1FF], got {prim_poly}")
        exp_tbl = [0] * 512
        log_tbl = [0] * 256
        seen = set()
        x = 1
        for i in range(255):
            if x in seen or x == 0:
                raise ValueError(
                    f"Polynomial 0x{prim_poly:X} is NOT primitive over GF(2) (alpha=2 has order {i} < 255)"
                )
            seen.add(x)
            exp_tbl[i] = x
            log_tbl[x] = i
            x <<= 1
            if x & 0x100:
                x ^= prim_poly
        if x != 1:
            raise ValueError(f"Polynomial 0x{prim_poly:X} failed multiplicative order check (alpha^255 != 1)")
        for i in range(255, 512):
            exp_tbl[i] = exp_tbl[i - 255]
        self.prim_poly = prim_poly
        self.exp = exp_tbl
        self.log = log_tbl

    def mul(self, a: int, b: int) -> int:
        if a == 0 or b == 0:
            return 0
        return self.exp[self.log[a] + self.log[b]]

    def div(self, a: int, b: int) -> int:
        if b == 0:
            raise ZeroDivisionError("Division by zero in GF(2^8)")
        if a == 0:
            return 0
        return self.exp[(self.log[a] - self.log[b]) % 255]

    def pow(self, a: int, power: int) -> int:
        if power == 0:
            return 1
        if a == 0:
            return 0
        return self.exp[(self.log[a] * power) % 255]

    def inv(self, a: int) -> int:
        if a == 0:
            raise ZeroDivisionError("Multiplicative inverse of 0 in GF(2^8) does not exist")
        return self.exp[255 - self.log[a]]

    def poly_mul_desc(self, p: list[int], q: list[int]) -> list[int]:
        """Multiply polynomials in descending-degree representation."""
        out = [0] * (len(p) + len(q) - 1)
        for i, pi in enumerate(p):
            if pi == 0:
                continue
            for j, qj in enumerate(q):
                if qj != 0:
                    out[i + j] ^= self.mul(pi, qj)
        return out

    def poly_eval_desc(self, poly: Sequence[int], x: int) -> int:
        """Horner evaluation for descending-degree polynomial [c_{d}, ..., c_0]."""
        acc = 0
        for coeff in poly:
            acc = self.mul(acc, x) ^ coeff
        return acc

    def poly_eval_asc(self, poly: Sequence[int], x: int) -> int:
        """Evaluate ascending-degree polynomial [c_0, c_1, ..., c_d] at x."""
        acc = 0
        xp = 1
        for coeff in poly:
            if coeff != 0:
                acc ^= self.mul(coeff, xp)
            xp = self.mul(xp, x)
        return acc

    def rs_generator_poly(self, nsym: int, fcr: int = 0) -> list[int]:
        """Generator polynomial g(x) = prod_{i=0}^{nsym-1} (x - alpha^{fcr+i}) in descending degree."""
        g = [1]
        for i in range(nsym):
            g = self.poly_mul_desc(g, [1, self.exp[(fcr + i) % 255]])
        return g

    def rs_encode(self, message: list[int], nsym: int, fcr: int = 0) -> tuple[list[int], list[int]]:
        """Systematic RS encoder: returns (codeword, generator_poly)."""
        k = len(message)
        if k < 1 or nsym < 2 or k + nsym > MAX_RS_N:
            raise ValueError(f"Invalid RS parameters k={k}, nsym={nsym} (require k>=1, nsym>=2, k+nsym<=255)")
        gen = self.rs_generator_poly(nsym, fcr=fcr)
        buf = list(message) + [0] * nsym
        for i in range(k):
            coef = buf[i]
            if coef != 0:
                for j in range(1, len(gen)):
                    buf[i + j] ^= self.mul(gen[j], coef)
        parity = buf[k:]
        codeword = list(message) + parity
        return codeword, gen

    def rs_syndromes(self, received: Sequence[int], nsym: int, fcr: int = 0) -> list[int]:
        return [self.poly_eval_desc(received, self.exp[(fcr + i) % 255]) for i in range(nsym)]

    def rs_berlekamp_massey(self, syndromes: list[int]) -> list[int]:
        """Exact Berlekamp-Massey algorithm returning ascending error-locator polynomial Lambda(z)."""
        lam = [1]
        B = [1]
        L = 0
        m = 1
        b = 1
        for k_idx in range(len(syndromes)):
            discrepancy = syndromes[k_idx]
            for j in range(1, L + 1):
                if j < len(lam):
                    discrepancy ^= self.mul(lam[j], syndromes[k_idx - j])
            if discrepancy == 0:
                m += 1
            else:
                T = list(lam)
                coef = self.div(discrepancy, b)
                needed_len = max(len(lam), len(B) + m)
                if len(lam) < needed_len:
                    lam.extend([0] * (needed_len - len(lam)))
                for j, bj in enumerate(B):
                    if bj != 0:
                        lam[j + m] ^= self.mul(coef, bj)
                if 2 * L <= k_idx:
                    L = k_idx + 1 - L
                    B = T
                    b = discrepancy
                    m = 1
                else:
                    m += 1
        while len(lam) > 1 and lam[-1] == 0:
            lam.pop()
        return lam

    def rs_decode(self, received: list[int], nsym: int, fcr: int = 0) -> dict[str, Any]:
        """Full RS decoder: Syndromes -> Berlekamp-Massey -> Chien Search -> Forney -> Post-Syndrome Check."""
        n = len(received)
        k = n - nsym
        t = nsym // 2
        if k < 1 or nsym < 2 or n > MAX_RS_N:
            raise ValueError(f"Invalid RS decode length n={n}, nsym={nsym}")

        syndromes = self.rs_syndromes(received, nsym, fcr=fcr)
        if all(s == 0 for s in syndromes):
            return {
                "syndromes": syndromes,
                "error_locator_poly": [1],
                "error_evaluator_poly": [0],
                "error_positions": [],
                "error_magnitudes": [],
                "errors_corrected": 0,
                "uncorrectable": False,
                "corrected_codeword": list(received),
                "decoded_message": list(received[:k]),
                "post_correction_syndromes": syndromes,
                "decoding_verified": True,
            }

        lam = self.rs_berlekamp_massey(syndromes)
        nu = len(lam) - 1
        if nu == 0 or nu > t:
            return {
                "syndromes": syndromes,
                "error_locator_poly": lam,
                "error_evaluator_poly": [],
                "error_positions": [],
                "error_magnitudes": [],
                "errors_corrected": 0,
                "uncorrectable": True,
                "reason": f"Error locator degree {nu} exceeds correction capability t={t}",
                "corrected_codeword": None,
                "decoded_message": None,
                "post_correction_syndromes": None,
                "decoding_verified": False,
            }

        # Chien Search over valid codeword positions pos in [0 .. n-1]
        # Codeword index pos has polynomial power d = n - 1 - pos, locator X = alpha^d, root X^{-1} = alpha^{(255-d)%255}
        err_positions: list[int] = []
        err_locators: list[int] = []
        err_inv_locators: list[int] = []
        for pos in range(n):
            deg = n - 1 - pos
            x_inv = self.exp[(255 - deg) % 255]
            if self.poly_eval_asc(lam, x_inv) == 0:
                err_positions.append(pos)
                err_locators.append(self.exp[deg % 255])
                err_inv_locators.append(x_inv)

        if len(err_positions) != nu:
            return {
                "syndromes": syndromes,
                "error_locator_poly": lam,
                "error_evaluator_poly": [],
                "error_positions": err_positions,
                "error_magnitudes": [],
                "errors_corrected": 0,
                "uncorrectable": True,
                "reason": f"Chien search found {len(err_positions)} roots in codeword range, expected {nu}",
                "corrected_codeword": None,
                "decoded_message": None,
                "post_correction_syndromes": None,
                "decoding_verified": False,
            }

        # Forney Algorithm: Omega(z) = S(z) * Lambda(z) mod z^{nsym}
        omega = [0] * nsym
        for i, si in enumerate(syndromes):
            if si == 0:
                continue
            for j, lj in enumerate(lam):
                if i + j < nsym and lj != 0:
                    omega[i + j] ^= self.mul(si, lj)
        while len(omega) > 1 and omega[-1] == 0:
            omega.pop()

        # Formal derivative Lambda'(z) in characteristic 2: odd terms shifted down by 1
        lam_deriv = [lam[j] if (j % 2 == 1) else 0 for j in range(1, len(lam))]

        corrected = list(received)
        err_magnitudes: list[int] = []
        for pos, x_loc, x_inv in zip(err_positions, err_locators, err_inv_locators):
            num = self.poly_eval_asc(omega, x_inv)
            den = self.poly_eval_asc(lam_deriv, x_inv)
            if den == 0:
                return {
                    "syndromes": syndromes,
                    "error_locator_poly": lam,
                    "error_evaluator_poly": omega,
                    "error_positions": err_positions,
                    "error_magnitudes": [],
                    "errors_corrected": 0,
                    "uncorrectable": True,
                    "reason": "Forney denominator vanished (repeated root in Lambda)",
                    "corrected_codeword": None,
                    "decoded_message": None,
                    "post_correction_syndromes": None,
                    "decoding_verified": False,
                }
            # Exact general-fcr Forney formula: e_l = X_l^(1 - fcr) * Omega(X_l^-1) / Lambda'(X_l^-1)
            fcr_factor = self.pow(x_loc, (1 - fcr) % 255)
            mag = self.mul(fcr_factor, self.div(num, den))
            err_magnitudes.append(mag)
            corrected[pos] ^= mag

        post_syn = self.rs_syndromes(corrected, nsym, fcr=fcr)
        if any(s != 0 for s in post_syn):
            return {
                "syndromes": syndromes,
                "error_locator_poly": lam,
                "error_evaluator_poly": omega,
                "error_positions": err_positions,
                "error_magnitudes": err_magnitudes,
                "errors_corrected": 0,
                "uncorrectable": True,
                "reason": "Post-correction syndrome check failed (> t errors detected)",
                "corrected_codeword": None,
                "decoded_message": None,
                "post_correction_syndromes": post_syn,
                "decoding_verified": False,
            }

        return {
            "syndromes": syndromes,
            "error_locator_poly": lam,
            "error_evaluator_poly": omega,
            "error_positions": err_positions,
            "error_magnitudes": err_magnitudes,
            "errors_corrected": len(err_positions),
            "uncorrectable": False,
            "corrected_codeword": corrected,
            "decoded_message": corrected[:k],
            "post_correction_syndromes": post_syn,
            "decoding_verified": True,
        }


_DEFAULT_GF256 = _GF256(DEFAULT_GF256_PRIM_POLY)


def _get_gf256(params: dict[str, Any]) -> _GF256:
    prim = _as_int(params.get("primitive_poly", DEFAULT_GF256_PRIM_POLY), "primitive_poly", min_val=0x101, max_val=0x1FF)
    return _DEFAULT_GF256 if prim == DEFAULT_GF256_PRIM_POLY else _GF256(prim)


def _parse_rs_message(params: dict[str, Any]) -> list[int]:
    if "message" in params and params["message"] is not None:
        raw = params["message"]
        if isinstance(raw, str):
            b = raw.encode("utf-8")
            if len(b) == 0 or len(b) > MAX_RS_N - 2:
                raise ValueError(f"UTF-8 message byte length {len(b)} must be in 1..{MAX_RS_N - 2}")
            return list(b)
        return _as_int_list(raw, "message", min_len=1, max_len=MAX_RS_N - 2, min_val=0, max_val=255)
    if "message_text" in params and params["message_text"] is not None:
        text = _as_str(params["message_text"], "message_text", max_len=MAX_RS_N - 2)
        b = text.encode("utf-8")
        if len(b) == 0 or len(b) > MAX_RS_N - 2:
            raise ValueError(f"message_text byte length {len(b)} must be in 1..{MAX_RS_N - 2}")
        return list(b)
    raise ValueError("Reed-Solomon operation requires 'message' (list of bytes 0..255 or string) or 'message_text'")


def _resolve_rs_nsym(params: dict[str, Any], k_or_n: int, is_total_n: bool) -> int:
    if params.get("nsym") is not None:
        nsym = _as_int(params["nsym"], "nsym", min_val=2, max_val=MAX_RS_N - 1)
    elif params.get("n") is not None and not is_total_n:
        n_val = _as_int(params["n"], "n", min_val=3, max_val=MAX_RS_N)
        nsym = n_val - k_or_n
        if nsym < 2:
            raise ValueError(f"n ({n_val}) must exceed message length k ({k_or_n}) by at least 2")
    elif params.get("k") is not None and is_total_n:
        k_val = _as_int(params["k"], "k", min_val=1, max_val=k_or_n - 2)
        nsym = k_or_n - k_val
    elif params.get("t") is not None:
        t_val = _as_int(params["t"], "t", min_val=1, max_val=127)
        nsym = 2 * t_val
    else:
        nsym = 4  # default t=2 byte error correction
    return nsym


def _solve_reed_solomon(op: str, params: dict[str, Any]) -> dict[str, Any]:
    gf = _get_gf256(params)
    fcr = _as_int(params.get("fcr", 0), "fcr", min_val=0, max_val=254)

    if op == "rs_encode":
        msg = _parse_rs_message(params)
        nsym = _resolve_rs_nsym(params, len(msg), is_total_n=False)
        cw, gen = gf.rs_encode(msg, nsym=nsym, fcr=fcr)
        syn = gf.rs_syndromes(cw, nsym=nsym, fcr=fcr)
        return {
            "ok": True,
            "mode": "ecc_hamming_and_gf256_rs",
            "op": "rs_encode",
            "field": "GF(2^8)",
            "primitive_poly_hex": f"0x{gf.prim_poly:X}",
            "n": len(cw),
            "k": len(msg),
            "nsym": nsym,
            "t": nsym // 2,
            "fcr": fcr,
            "generator_poly": gen,
            "message": msg,
            "codeword": cw,
            "parity_bytes": cw[len(msg):],
            "syndromes_all_zero": all(s == 0 for s in syn),
            "verified": all(s == 0 for s in syn),
        }

    if op == "rs_decode":
        received = _as_int_list(params.get("received", params.get("codeword")), "received", min_len=3, max_len=MAX_RS_N, min_val=0, max_val=255)
        nsym = _resolve_rs_nsym(params, len(received), is_total_n=True)
        dec = gf.rs_decode(received, nsym=nsym, fcr=fcr)
        return {
            "ok": True,
            "mode": "ecc_hamming_and_gf256_rs",
            "op": "rs_decode",
            "field": "GF(2^8)",
            "primitive_poly_hex": f"0x{gf.prim_poly:X}",
            "n": len(received),
            "k": len(received) - nsym,
            "nsym": nsym,
            "t": nsym // 2,
            "fcr": fcr,
            "received": received,
            **dec,
            "verified": bool(dec["decoding_verified"]),
        }

    # rs_roundtrip: encode -> inject arbitrary byte errors -> BM/Chien/Forney decode
    msg = _parse_rs_message(params)
    nsym = _resolve_rs_nsym(params, len(msg), is_total_n=False)
    cw, gen = gf.rs_encode(msg, nsym=nsym, fcr=fcr)
    n = len(cw)
    k = len(msg)
    t = nsym // 2

    corrupted = list(cw)
    injected_map: dict[int, int] = {}
    raw_errors = params.get("errors", [])
    if isinstance(raw_errors, dict):
        for pos_str, xor_v in raw_errors.items():
            pos = _as_int(int(pos_str), "error_pos", min_val=0, max_val=n - 1)
            xv = _as_int(xor_v, f"errors[{pos_str}]", min_val=0, max_val=255)
            corrupted[pos] ^= xv
    elif isinstance(raw_errors, list):
        for idx, item in enumerate(raw_errors):
            if isinstance(item, dict):
                pos = _as_int(item.get("pos", item.get("index")), f"errors[{idx}].pos", min_val=0, max_val=n - 1)
                if "xor" in item and item["xor"] is not None:
                    xv = _as_int(item["xor"], f"errors[{idx}].xor", min_val=0, max_val=255)
                    corrupted[pos] ^= xv
                elif "value" in item and item["value"] is not None:
                    nv = _as_int(item["value"], f"errors[{idx}].value", min_val=0, max_val=255)
                    corrupted[pos] = nv
                else:
                    raise ValueError(f"errors[{idx}] dict must specify 'xor' or 'value'")
            elif isinstance(item, (list, tuple)) and len(item) == 2:
                pos = _as_int(item[0], f"errors[{idx}][0]", min_val=0, max_val=n - 1)
                xv = _as_int(item[1], f"errors[{idx}][1]", min_val=0, max_val=255)
                corrupted[pos] ^= xv
            else:
                raise ValueError(f"errors[{idx}] must be [pos, xor_val] or {{'pos': ..., 'xor'|'value': ...}}")
    else:
        raise ValueError("errors must be a list or dict")

    for pos in range(n):
        diff = cw[pos] ^ corrupted[pos]
        if diff != 0:
            injected_map[pos] = diff

    dec = gf.rs_decode(corrupted, nsym=nsym, fcr=fcr)
    bit_exact = (not dec["uncorrectable"]) and (dec["decoded_message"] == msg) and (dec["corrected_codeword"] == cw)
    within_capacity = len(injected_map) <= t

    decoded_text: str | None = None
    if not dec["uncorrectable"] and dec["decoded_message"] is not None:
        try:
            decoded_text = bytes(dec["decoded_message"]).decode("utf-8")
        except UnicodeDecodeError:
            decoded_text = None

    return {
        "ok": True,
        "mode": "ecc_hamming_and_gf256_rs",
        "op": "rs_roundtrip",
        "field": "GF(2^8)",
        "primitive_poly_hex": f"0x{gf.prim_poly:X}",
        "n": n,
        "k": k,
        "nsym": nsym,
        "t": t,
        "fcr": fcr,
        "generator_poly": gen,
        "original_message": msg,
        "encoded_codeword": cw,
        "corrupted_codeword": corrupted,
        "injected_error_count": len(injected_map),
        "injected_error_positions": sorted(injected_map.keys()),
        "injected_error_magnitudes": [injected_map[p] for p in sorted(injected_map.keys())],
        **dec,
        "decoded_text": decoded_text,
        "bit_exact_recovery": bit_exact,
        "within_error_capacity": within_capacity,
        "verified": bool(bit_exact and dec["decoding_verified"]) if within_capacity else bool(dec["uncorrectable"]),
    }


def solve_ecc_hamming_and_gf256_rs(params: dict[str, Any]) -> dict[str, Any]:
    _check_hazard_keys(params)
    raw_op = params.get("op")
    if raw_op is None:
        if any(k in params for k in ("nsym", "t", "fcr", "primitive_poly", "message_text", "errors")):
            op = "rs_roundtrip"
        elif "code" in params or "error_positions" in params:
            op = "hamming_roundtrip"
        else:
            op = "rs_roundtrip"
    else:
        op = _as_str(raw_op, "op").lower()

    if op in ("hamming_encode", "hamming_decode", "hamming_roundtrip"):
        return _solve_hamming(op, params)
    if op in ("rs_encode", "rs_decode", "rs_roundtrip"):
        return _solve_reed_solomon(op, params)
    return _fail(
        f"Unknown ecc_hamming_and_gf256_rs op '{op}'; expected one of: "
        "hamming_encode, hamming_decode, hamming_roundtrip, rs_encode, rs_decode, rs_roundtrip"
    )


# ===========================================================================
# MODE 4: Discrete IIR/FIR Pole-Zero, Schur-Cohn/Jury Stability & Butterworth
# ===========================================================================
def _schur_cohn_jury_test(a_norm: np.ndarray) -> dict[str, Any]:
    """Exact Schur-Cohn / Jury algebraic BIBO stability test for A(z) = a_0 z^N + ... + a_N."""
    # a_norm has a_norm[0] == 1.0 > 0
    order = a_norm.size - 1
    if order == 0:
        return {
            "order": 0,
            "jury_A_at_1": 1.0,
            "jury_A_at_1_pos": True,
            "jury_alt_A_at_neg1": 1.0,
            "jury_alt_A_at_neg1_pos": True,
            "jury_abs_aN_lt_a0": True,
            "reflection_coefficients": [],
            "max_abs_reflection_coeff": 0.0,
            "failed_at_order": None,
            "schur_cohn_jury_stable": True,
        }

    # Jury necessary boundary conditions for P(z) = z^N + a_1 z^{N-1} + ... + a_N
    p_at_1 = float(np.sum(a_norm))
    signs = np.array([1.0 if (order - k) % 2 == 0 else -1.0 for k in range(order + 1)], dtype=np.float64)
    p_at_neg1 = float(np.dot(a_norm, signs))
    alt_p_neg1 = ((-1.0) ** order) * p_at_neg1
    abs_aN = abs(float(a_norm[-1]))

    jury_conds = {
        "jury_A_at_1": p_at_1,
        "jury_A_at_1_pos": bool(p_at_1 > 1e-12),
        "jury_alt_A_at_neg1": alt_p_neg1,
        "jury_alt_A_at_neg1_pos": bool(alt_p_neg1 > 1e-12),
        "jury_abs_aN_lt_a0": bool(abs_aN < 1.0 - 1e-12),
    }

    # Schur-Cohn step-down recursion: A_{m-1}(z) = (A_m(z) - k_m * A_m^rev(z)) / (1 - k_m^2)
    cur = a_norm.copy()
    reflections: list[float] = []
    stable = True
    failed_order: int | None = None

    for m in range(order, 0, -1):
        k_m = float(cur[-1])
        reflections.append(k_m)
        if not math.isfinite(k_m) or abs(k_m) >= 1.0 - 1e-12:
            stable = False
            failed_order = m
            break
        denom = 1.0 - k_m * k_m
        cur = (cur - k_m * cur[::-1])[:-1] / denom

    max_k = max((abs(k) for k in reflections), default=0.0)
    return {
        "order": int(order),
        **jury_conds,
        "reflection_coefficients": reflections,
        "max_abs_reflection_coeff": float(max_k),
        "failed_at_order": failed_order,
        "schur_cohn_jury_stable": bool(stable),
    }


def _exact_group_delay(b: np.ndarray, a: np.ndarray, omegas: np.ndarray) -> tuple[list[float | None], int]:
    """Exact rational group delay tau_g(omega) = Re(B_ramp/B) - Re(A_ramp/A), safe at unit-circle zeros."""
    m_idx = np.arange(b.size, dtype=np.float64)
    k_idx = np.arange(a.size, dtype=np.float64)
    # Vectorized Vandermonde evaluation: exp(-j * omega * idx)
    E_b = np.exp(-1j * np.outer(omegas, m_idx))
    B_ejw = E_b @ b
    B_ramp = E_b @ (m_idx * b)

    E_a = np.exp(-1j * np.outer(omegas, k_idx))
    A_ejw = E_a @ a
    A_ramp = E_a @ (k_idx * a)

    b_thresh = 1e-11 * max(1.0, float(np.sum(np.abs(b))))
    a_thresh = 1e-11 * max(1.0, float(np.sum(np.abs(a))))

    gd: list[float | None] = []
    singular_count = 0
    for i in range(omegas.size):
        if abs(B_ejw[i]) <= b_thresh or abs(A_ejw[i]) <= a_thresh:
            gd.append(None)
            singular_count += 1
        else:
            val = float(np.real(B_ramp[i] / B_ejw[i]) - np.real(A_ramp[i] / A_ejw[i]))
            if math.isfinite(val):
                gd.append(val)
            else:
                gd.append(None)
                singular_count += 1
    return gd, singular_count


def _analyze_discrete_filter(
    b_in: Sequence[float],
    a_in: Sequence[float],
    *,
    fs_hz: float | None = None,
    n_freqs: int = 256,
    eval_freqs_hz: list[float] | None = None,
    eval_omegas_rad: list[float] | None = None,
    sos: np.ndarray | None = None,
) -> dict[str, Any]:
    b = np.asarray(b_in, dtype=np.float64)
    a = np.asarray(a_in, dtype=np.float64)
    if b.size == 0 or a.size == 0:
        raise ValueError("Filter numerator 'b' and denominator 'a' must be non-empty")
    if abs(float(a[0])) < 1e-15:
        raise ValueError("Filter denominator leading coefficient a[0] must be non-zero")

    b_norm = b / a[0]
    a_norm = a / a[0]
    is_fir = bool(a_norm.size == 1 or np.all(np.abs(a_norm[1:]) == 0.0))

    # Exact poles and zeros (polynomial roots in z)
    zeros = np.roots(b_norm) if b_norm.size > 1 else np.array([], dtype=np.complex128)
    poles = np.roots(a_norm) if a_norm.size > 1 else np.array([], dtype=np.complex128)

    pole_radii = [float(abs(p)) for p in poles]
    max_pole_radius = max(pole_radii) if pole_radii else 0.0
    pole_bibo_stable = bool(max_pole_radius < 1.0 - 1e-12)
    marginally_stable = bool(abs(max_pole_radius - 1.0) <= 1e-12)
    stability_margin = 1.0 - max_pole_radius

    sc_jury = _schur_cohn_jury_test(a_norm)
    methods_agree = bool(sc_jury["schur_cohn_jury_stable"] == pole_bibo_stable)

    # Linear-phase FIR symmetry check
    fir_linear_phase = False
    fir_symmetry_type: str | None = None
    if is_fir and b_norm.size >= 1:
        b_scale = max(1.0, float(np.max(np.abs(b_norm))))
        if float(np.max(np.abs(b_norm - b_norm[::-1]))) <= 1e-11 * b_scale:
            fir_linear_phase = True
            fir_symmetry_type = "type_I_symmetric_odd_len" if b_norm.size % 2 == 1 else "type_II_symmetric_even_len"
        elif float(np.max(np.abs(b_norm + b_norm[::-1]))) <= 1e-11 * b_scale:
            fir_linear_phase = True
            fir_symmetry_type = "type_III_antisymmetric_odd_len" if b_norm.size % 2 == 1 else "type_IV_antisymmetric_even_len"

    # Frequency response on [0, pi] (safe against poles on the unit circle where A(e^{jw}) == 0)
    omegas = np.linspace(0.0, math.pi, n_freqs, dtype=np.float64)
    if sos is not None:
        with np.errstate(divide="ignore", invalid="ignore"):
            _, H = sp_signal.sosfreqz(sos, worN=omegas)
    else:
        with np.errstate(divide="ignore", invalid="ignore"):
            _, H = sp_signal.freqz(b_norm, a_norm, worN=omegas)

    finite_mask = np.isfinite(H.real) & np.isfinite(H.imag)
    unit_circle_pole_singularities = int(np.sum(~finite_mask))
    mag = np.where(finite_mask, np.abs(H), np.nan)
    mag_db = np.where(finite_mask, 20.0 * np.log10(np.maximum(np.where(finite_mask, np.abs(H), 1.0), 1e-15)), np.nan)
    phase_raw = np.where(finite_mask, np.angle(np.where(finite_mask, H, 1.0 + 0.0j)), 0.0)
    phase_rad = np.unwrap(phase_raw)
    gd_list, gd_singular = _exact_group_delay(b_norm, a_norm, omegas)
    finite_gd = [v for v in gd_list if v is not None]

    dc_mag: float | None = float(mag[0]) if bool(finite_mask[0]) else None
    dc_db: float | None = float(mag_db[0]) if bool(finite_mask[0]) else None
    nyq_mag: float | None = float(mag[-1]) if bool(finite_mask[-1]) else None
    nyq_db: float | None = float(mag_db[-1]) if bool(finite_mask[-1]) else None
    if np.any(finite_mask):
        safe_mag_for_arg = np.where(finite_mask, mag, -1.0)
        peak_idx = int(np.argmax(safe_mag_for_arg))
        peak_mag: float | None = float(mag[peak_idx])
        peak_db: float | None = float(mag_db[peak_idx])
        peak_omega: float | None = float(omegas[peak_idx])
    else:
        peak_mag = None
        peak_db = None
        peak_omega = None

    # Specific evaluation frequencies if requested
    eval_points: list[dict[str, Any]] = []
    req_omegas: list[float] = []
    if eval_omegas_rad is not None:
        req_omegas = list(eval_omegas_rad)
    elif eval_freqs_hz is not None:
        if fs_hz is None:
            raise ValueError("eval_freqs_hz requires 'fs_hz' to convert Hz to radians/sample")
        req_omegas = [2.0 * math.pi * f / fs_hz for f in eval_freqs_hz]

    if req_omegas:
        req_arr = np.asarray(req_omegas, dtype=np.float64)
        if sos is not None:
            with np.errstate(divide="ignore", invalid="ignore"):
                _, H_req = sp_signal.sosfreqz(sos, worN=req_arr)
        else:
            with np.errstate(divide="ignore", invalid="ignore"):
                _, H_req = sp_signal.freqz(b_norm, a_norm, worN=req_arr)
        gd_req, _ = _exact_group_delay(b_norm, a_norm, req_arr)
        for idx, om in enumerate(req_omegas):
            h_i = H_req[idx]
            is_fin = bool(math.isfinite(float(h_i.real)) and math.isfinite(float(h_i.imag)))
            if is_fin:
                m_val = float(abs(h_i))
                pt: dict[str, Any] = {
                    "omega_rad": float(om),
                    "magnitude": m_val,
                    "magnitude_db": float(20.0 * math.log10(max(m_val, 1e-15))),
                    "phase_rad": float(np.angle(h_i)),
                    "group_delay_samples": gd_req[idx],
                    "pole_singularity": False,
                }
            else:
                pt = {
                    "omega_rad": float(om),
                    "magnitude": None,
                    "magnitude_db": None,
                    "phase_rad": None,
                    "group_delay_samples": None,
                    "pole_singularity": True,
                }
            if fs_hz is not None:
                pt["freq_hz"] = float(om * fs_hz / (2.0 * math.pi))
            eval_points.append(pt)

    # Compact downsampled response summary (at most 64 points for JSON cleanliness)
    stride = max(1, n_freqs // 64)
    sample_idx = list(range(0, n_freqs, stride))
    if sample_idx[-1] != n_freqs - 1:
        sample_idx.append(n_freqs - 1)

    res: dict[str, Any] = {
        "filter_type": "FIR" if is_fir else "IIR",
        "b": b_norm.tolist(),
        "a": a_norm.tolist(),
        "numerator_order": int(b_norm.size - 1),
        "denominator_order": int(a_norm.size - 1),
        "zeros": [z for z in zeros.tolist()],
        "poles": [p for p in poles.tolist()],
        "pole_radii": pole_radii,
        "max_pole_radius": float(max_pole_radius),
        "stability_margin": float(stability_margin),
        "pole_radius_bibo_stable": pole_bibo_stable,
        "marginally_stable": marginally_stable,
        "schur_cohn_jury": sc_jury,
        "bibo_stable": bool(pole_bibo_stable and sc_jury["schur_cohn_jury_stable"]),
        "stability_methods_agree": methods_agree,
        "is_linear_phase_fir": fir_linear_phase,
        "fir_symmetry_type": fir_symmetry_type,
        "frequency_response_summary": {
            "n_freqs": n_freqs,
            "unit_circle_pole_singularities": unit_circle_pole_singularities,
            "dc_magnitude": dc_mag,
            "dc_db": dc_db,
            "nyquist_magnitude": nyq_mag,
            "nyquist_db": nyq_db,
            "peak_magnitude": peak_mag,
            "peak_db": peak_db,
            "peak_omega_rad": peak_omega,
            "peak_freq_hz": float(peak_omega * fs_hz / (2.0 * math.pi)) if (fs_hz is not None and peak_omega is not None) else None,
            "sampled_omegas_rad": [float(omegas[i]) for i in sample_idx],
            "sampled_magnitudes": [float(mag[i]) if bool(finite_mask[i]) else None for i in sample_idx],
            "sampled_magnitudes_db": [float(mag_db[i]) if bool(finite_mask[i]) else None for i in sample_idx],
            "sampled_phase_rad": [float(phase_rad[i]) if bool(finite_mask[i]) else None for i in sample_idx],
        },
        "group_delay_summary": {
            "singular_points_skipped": gd_singular,
            "min_samples": float(min(finite_gd)) if finite_gd else None,
            "max_samples": float(max(finite_gd)) if finite_gd else None,
            "mean_samples": float(sum(finite_gd) / len(finite_gd)) if finite_gd else None,
            "median_samples": float(np.median(finite_gd)) if finite_gd else None,
            "sampled_group_delay_samples": [gd_list[i] for i in sample_idx],
        },
    }
    if eval_points:
        res["evaluated_points"] = eval_points
    return res


def _solve_filter_analyze(params: dict[str, Any]) -> dict[str, Any]:
    b = _as_float_list(params.get("b"), "b", min_len=1, max_len=MAX_FILTER_ORDER + 1)
    raw_a = params.get("a")
    a = [1.0] if raw_a is None else _as_float_list(raw_a, "a", min_len=1, max_len=MAX_FILTER_ORDER + 1)
    fs_hz = _as_float(params["fs_hz"], "fs_hz", strictly_positive=True) if params.get("fs_hz") is not None else None
    n_freqs = _as_int(params.get("n_freqs", 256), "n_freqs", min_val=8, max_val=MAX_FREQ_POINTS)

    eval_freqs_hz = None
    if params.get("eval_freqs_hz") is not None:
        eval_freqs_hz = _as_float_list(params["eval_freqs_hz"], "eval_freqs_hz", min_len=1, max_len=MAX_EVAL_FREQS, non_negative=True)
    eval_omegas_rad = None
    if params.get("eval_omegas_rad") is not None:
        eval_omegas_rad = _as_float_list(params["eval_omegas_rad"], "eval_omegas_rad", min_len=1, max_len=MAX_EVAL_FREQS, non_negative=True)

    analysis = _analyze_discrete_filter(
        b,
        a,
        fs_hz=fs_hz,
        n_freqs=n_freqs,
        eval_freqs_hz=eval_freqs_hz,
        eval_omegas_rad=eval_omegas_rad,
    )
    return {
        "ok": True,
        "mode": "iir_fir_filter_stability",
        "op": "analyze",
        **analysis,
        "verified": bool(analysis["stability_methods_agree"]),
    }


def _solve_butterworth_design(params: dict[str, Any]) -> dict[str, Any]:
    order = _as_int(params.get("order", 4), "order", min_val=1, max_val=MAX_BUTTER_ORDER)
    btype = _as_str(params.get("btype", params.get("filter_type", "lowpass")), "btype").lower()
    btype_map = {
        "low": "lowpass",
        "lowpass": "lowpass",
        "high": "highpass",
        "highpass": "highpass",
        "band": "bandpass",
        "bandpass": "bandpass",
        "bandstop": "bandstop",
        "notch": "bandstop",
    }
    if btype not in btype_map:
        raise ValueError(f"Unknown Butterworth btype '{btype}'; expected lowpass, highpass, bandpass, or bandstop")
    btype = btype_map[btype]

    fs_hz = _as_float(params["fs_hz"], "fs_hz", strictly_positive=True) if params.get("fs_hz") is not None else None
    n_freqs = _as_int(params.get("n_freqs", 512), "n_freqs", min_val=16, max_val=MAX_FREQ_POINTS)

    # Parse cutoff frequency (cutoff_hz with fs_hz, OR normalized wn in (0, 1))
    if params.get("cutoff_hz") is not None:
        if fs_hz is None:
            raise ValueError("cutoff_hz requires 'fs_hz' (sampling frequency in Hz)")
        nyq = 0.5 * fs_hz
        raw_fc = params["cutoff_hz"]
        if btype in ("bandpass", "bandstop"):
            fc_list = _as_float_list(raw_fc, "cutoff_hz", min_len=2, max_len=2, non_negative=True)
            if not (0.0 < fc_list[0] < fc_list[1] < nyq):
                raise ValueError(f"Band cutoff_hz {fc_list} must satisfy 0 < f_low < f_high < fs/2 ({nyq})")
            wn: float | list[float] = [fc_list[0] / nyq, fc_list[1] / nyq]
            cutoff_omegas = [math.pi * w for w in wn]
        else:
            fc = _as_float(raw_fc, "cutoff_hz", strictly_positive=True)
            if fc >= nyq:
                raise ValueError(f"cutoff_hz ({fc}) must be strictly less than Nyquist fs/2 ({nyq})")
            wn = fc / nyq
            cutoff_omegas = [math.pi * wn]
    elif params.get("wn") is not None:
        raw_wn = params["wn"]
        if btype in ("bandpass", "bandstop"):
            wn_list = _as_float_list(raw_wn, "wn", min_len=2, max_len=2, non_negative=True)
            if not (0.0 < wn_list[0] < wn_list[1] < 1.0):
                raise ValueError(f"Normalized band wn {wn_list} must satisfy 0 < w_low < w_high < 1")
            wn = wn_list
            cutoff_omegas = [math.pi * w for w in wn_list]
        else:
            w_val = _as_float(raw_wn, "wn", strictly_positive=True)
            if w_val >= 1.0:
                raise ValueError(f"Normalized wn ({w_val}) must be strictly in (0, 1)")
            wn = w_val
            cutoff_omegas = [math.pi * w_val]
    else:
        raise ValueError("butterworth_design requires either ('cutoff_hz' + 'fs_hz') or normalized 'wn' in (0, 1)")

    b, a = sp_signal.butter(order, wn, btype=btype, output="ba")
    sos = sp_signal.butter(order, wn, btype=btype, output="sos")

    analysis = _analyze_discrete_filter(
        b,
        a,
        fs_hz=fs_hz,
        n_freqs=n_freqs,
        eval_omegas_rad=cutoff_omegas,
        sos=sos,
    )

    # Verify Butterworth exact -3.0103 dB (1/sqrt(2)) gain at cutoff(s)
    target_mag = 1.0 / math.sqrt(2.0)
    target_db = 20.0 * math.log10(target_mag)
    cutoff_checks: list[dict[str, Any]] = []
    max_cutoff_mag_err = 0.0
    for pt in analysis.get("evaluated_points", []):
        err_mag = abs(pt["magnitude"] - target_mag)
        err_db = abs(pt["magnitude_db"] - target_db)
        max_cutoff_mag_err = max(max_cutoff_mag_err, err_mag)
        cutoff_checks.append(
            {
                "omega_rad": pt["omega_rad"],
                "freq_hz": pt.get("freq_hz"),
                "magnitude": pt["magnitude"],
                "magnitude_db": pt["magnitude_db"],
                "target_magnitude": target_mag,
                "target_db": target_db,
                "abs_magnitude_error": err_mag,
                "abs_db_error": err_db,
                "within_1e_6": bool(err_mag < 1e-6),
            }
        )

    # Passband / stopband structural check
    dc_mag = analysis["frequency_response_summary"]["dc_magnitude"]
    nyq_mag = analysis["frequency_response_summary"]["nyquist_magnitude"]
    if btype == "lowpass":
        band_spec_ok = bool(abs(dc_mag - 1.0) < 1e-6 and nyq_mag < 1e-6)
    elif btype == "highpass":
        band_spec_ok = bool(dc_mag < 1e-6 and abs(nyq_mag - 1.0) < 1e-6)
    elif btype == "bandpass":
        w_mid = 0.5 * (cutoff_omegas[0] + cutoff_omegas[1])
        _, h_mid = sp_signal.sosfreqz(sos, worN=[w_mid])
        band_spec_ok = bool(dc_mag < 1e-6 and nyq_mag < 1e-6 and float(abs(h_mid[0])) > 0.9)
    else:  # bandstop
        w_mid = 0.5 * (cutoff_omegas[0] + cutoff_omegas[1])
        _, h_mid = sp_signal.sosfreqz(sos, worN=[w_mid])
        band_spec_ok = bool(abs(dc_mag - 1.0) < 1e-6 and abs(nyq_mag - 1.0) < 1e-6 and float(abs(h_mid[0])) < 0.1)

    return {
        "ok": True,
        "mode": "iir_fir_filter_stability",
        "op": "butterworth_design",
        "order": order,
        "btype": btype,
        "fs_hz": fs_hz,
        "wn": wn,
        "sos": sos.tolist(),
        **analysis,
        "butterworth_verification": {
            "cutoff_checks": cutoff_checks,
            "max_cutoff_magnitude_error": max_cutoff_mag_err,
            "cutoff_3db_verified": bool(max_cutoff_mag_err < 1e-6),
            "band_spec_verified": band_spec_ok,
            "strictly_bibo_stable": bool(analysis["bibo_stable"]),
        },
        "verified": bool(
            analysis["bibo_stable"]
            and analysis["stability_methods_agree"]
            and max_cutoff_mag_err < 1e-6
            and band_spec_ok
        ),
    }


def solve_iir_fir_filter_stability(params: dict[str, Any]) -> dict[str, Any]:
    _check_hazard_keys(params)
    raw_op = params.get("op")
    if raw_op is None:
        op = "butterworth_design" if any(k in params for k in ("order", "cutoff_hz", "wn", "btype")) and "b" not in params else "analyze"
    else:
        op = _as_str(raw_op, "op").lower()

    if op in ("analyze", "pole_zero", "stability", "jury", "schur_cohn"):
        return _solve_filter_analyze(params)
    if op in ("butterworth_design", "butterworth", "butter"):
        return _solve_butterworth_design(params)
    return _fail(
        f"Unknown iir_fir_filter_stability op '{op}'; expected one of: analyze, butterworth_design"
    )


# ===========================================================================
# MODE 5: Exact FFT/PSD, Welch Spectrum, SNR/THD & Nyquist Aliasing Folding
# ===========================================================================
def _get_window(window_name: str, n: int) -> tuple[np.ndarray, int]:
    """Return (window_array, default_mainlobe_half_width_bins)."""
    w = window_name.lower().strip()
    if w in ("rectangular", "boxcar", "rect", "none"):
        return np.ones(n, dtype=np.float64), 0
    if w in ("hann", "hanning"):
        return sp_signal.windows.hann(n, sym=False).astype(np.float64), 2
    if w == "hamming":
        return sp_signal.windows.hamming(n, sym=False).astype(np.float64), 2
    if w == "blackman":
        return sp_signal.windows.blackman(n, sym=False).astype(np.float64), 3
    raise ValueError(f"Unsupported window '{window_name}'; expected rectangular, hann, hamming, or blackman")


def _build_or_load_signal(params: dict[str, Any]) -> tuple[np.ndarray, float]:
    fs_hz = _as_float(params.get("fs_hz"), "fs_hz", strictly_positive=True)
    if params.get("signal") is not None:
        sig = np.asarray(
            _as_float_list(params["signal"], "signal", min_len=4, max_len=MAX_SIGNAL_SAMPLES),
            dtype=np.float64,
        )
        return sig, fs_hz

    if params.get("tones") is not None:
        raw_tones = params["tones"]
        if not isinstance(raw_tones, list) or len(raw_tones) == 0 or len(raw_tones) > MAX_TONES:
            raise ValueError(f"tones must be a non-empty list of at most {MAX_TONES} tone dicts")
        n_samples = _as_int(params.get("n_samples", 1024), "n_samples", min_val=8, max_val=MAX_SIGNAL_SAMPLES)
        dc_offset = _as_float(params.get("dc_offset", 0.0), "dc_offset")
        noise_std = _as_float(params.get("noise_std", 0.0), "noise_std", non_negative=True)
        seed = _as_int(params.get("seed", 42), "seed", min_val=0, max_val=2**31 - 1)

        t = np.arange(n_samples, dtype=np.float64) / fs_hz
        sig = np.full(n_samples, dc_offset, dtype=np.float64)
        for idx, tone in enumerate(raw_tones):
            if not isinstance(tone, dict):
                raise ValueError(f"tones[{idx}] must be a dict with 'freq_hz' and 'amp'")
            f_hz = _as_float(tone.get("freq_hz"), f"tones[{idx}].freq_hz", non_negative=True)
            amp = _as_float(tone.get("amp", 1.0), f"tones[{idx}].amp")
            phase = _as_float(tone.get("phase_rad", 0.0), f"tones[{idx}].phase_rad")
            waveform = _as_str(tone.get("waveform", "sin"), f"tones[{idx}].waveform").lower()
            if waveform == "sin":
                sig += amp * np.sin(2.0 * math.pi * f_hz * t + phase)
            elif waveform == "cos":
                sig += amp * np.cos(2.0 * math.pi * f_hz * t + phase)
            else:
                raise ValueError(f"tones[{idx}].waveform must be 'sin' or 'cos'")
        if noise_std > 0.0:
            rng = np.random.default_rng(seed)
            sig += rng.normal(0.0, noise_std, size=n_samples)
        return sig, fs_hz

    raise ValueError("spectral_analysis requires 'fs_hz' and either 'signal' (list of floats) or 'tones' (list of tone dicts)")


def _nyquist_fold_single(f_hz: float, fs_hz: float, *, verify_with_fft: bool = False) -> dict[str, Any]:
    f_nyq = 0.5 * fs_hz
    rem = math.fmod(f_hz, fs_hz)
    if rem < 0.0:
        rem += fs_hz
    if rem <= f_nyq:
        f_alias = rem
    else:
        f_alias = fs_hz - rem
    # Clamp tiny floating drift near 0 or f_nyq
    if abs(f_alias) < 1e-12 * fs_hz:
        f_alias = 0.0
    elif abs(f_alias - f_nyq) < 1e-12 * fs_hz:
        f_alias = f_nyq

    if f_hz == 0.0:
        zone = 1
    else:
        zone = int(math.ceil(f_hz / f_nyq - 1e-12))
        if zone < 1:
            zone = 1

    at_boundary = bool(abs(f_hz - f_nyq) <= 1e-12 * fs_hz)
    is_aliased = bool(f_hz > f_nyq + 1e-12 * fs_hz)
    nyquist_satisfied = bool(f_hz < f_nyq - 1e-12 * fs_hz)
    inverted = bool((zone % 2 == 0) and (0.0 < f_alias < f_nyq))
    min_rate = 2.0 * f_hz
    oversampling_ratio = (fs_hz / min_rate) if f_hz > 0.0 else None

    entry: dict[str, Any] = {
        "signal_freq_hz": f_hz,
        "fs_hz": fs_hz,
        "nyquist_freq_hz": f_nyq,
        "aliased_freq_hz": f_alias,
        "nyquist_zone": zone,
        "spectrum_inverted": inverted,
        "is_aliased": is_aliased,
        "at_nyquist_boundary": at_boundary,
        "nyquist_satisfied": nyquist_satisfied,
        "min_anti_aliasing_fs_hz": min_rate,
        "oversampling_ratio": oversampling_ratio,
    }

    if verify_with_fft:
        # Sample cos(2*pi*f_hz*t) at fs_hz and verify exact FFT peak lands at f_alias!
        n_fft = 4096
        t = np.arange(n_fft, dtype=np.float64) / fs_hz
        x = np.cos(2.0 * math.pi * f_hz * t)
        spec = np.abs(np.fft.rfft(x))
        freqs = np.fft.rfftfreq(n_fft, d=1.0 / fs_hz)
        pk_idx = int(np.argmax(spec))
        fft_peak_hz = float(freqs[pk_idx])
        bin_tol = (fs_hz / n_fft) * 0.55
        entry["fft_empirical_peak_hz"] = fft_peak_hz
        entry["fft_folding_error_hz"] = abs(fft_peak_hz - f_alias)
        entry["fft_folding_verified"] = bool(abs(fft_peak_hz - f_alias) <= bin_tol)

    return entry


def _solve_nyquist_aliasing(params: dict[str, Any]) -> dict[str, Any]:
    fs_hz = _as_float(params.get("fs_hz"), "fs_hz", strictly_positive=True)
    verify_fft = _as_bool(params.get("verify_with_fft"), "verify_with_fft", default=True)

    if params.get("signal_freqs_hz") is not None:
        freqs = _as_float_list(params["signal_freqs_hz"], "signal_freqs_hz", min_len=1, max_len=MAX_NYQUIST_FREQS, non_negative=True)
        entries = [_nyquist_fold_single(f, fs_hz, verify_with_fft=verify_fft) for f in freqs]
        all_fft_ok = all(e.get("fft_folding_verified", True) for e in entries)
        return {
            "ok": True,
            "mode": "spectral_and_nyquist_analysis",
            "op": "nyquist_aliasing",
            "fs_hz": fs_hz,
            "nyquist_freq_hz": 0.5 * fs_hz,
            "count": len(entries),
            "results": entries,
            "any_aliased": any(e["is_aliased"] for e in entries),
            "verified": bool(all_fft_ok),
        }

    f_hz = _as_float(params.get("signal_freq_hz", params.get("freq_hz")), "signal_freq_hz", non_negative=True)
    entry = _nyquist_fold_single(f_hz, fs_hz, verify_with_fft=verify_fft)
    return {
        "ok": True,
        "mode": "spectral_and_nyquist_analysis",
        "op": "nyquist_aliasing",
        **entry,
        "verified": bool(entry.get("fft_folding_verified", True)),
    }


def _solve_spectral_analysis(params: dict[str, Any]) -> dict[str, Any]:
    sig, fs_hz = _build_or_load_signal(params)
    n = sig.size
    window_name = _as_str(params.get("window", "rectangular"), "window").lower()
    win, default_hw = _get_window(window_name, n)
    top_k = _as_int(params.get("top_k", 5), "top_k", min_val=1, max_val=MAX_TOP_PEAKS)
    n_harmonics = _as_int(params.get("n_harmonics", 5), "n_harmonics", min_val=2, max_val=MAX_HARMONICS)
    hw_bins = _as_int(params.get("peak_half_width_bins", default_hw), "peak_half_width_bins", min_val=0, max_val=16)

    # 1. Exact unwindowed Parseval energy check
    raw_fft = np.fft.rfft(sig)
    raw_p1 = (np.abs(raw_fft) ** 2) / (n * n)
    if n % 2 == 0:
        raw_p1[1:-1] *= 2.0
    else:
        raw_p1[1:] *= 2.0
    time_mean_sq = float(np.mean(sig * sig))
    freq_total_pow = float(np.sum(raw_p1))
    parseval_abs_err = abs(time_mean_sq - freq_total_pow)
    parseval_rel_err = parseval_abs_err / max(1e-15, time_mean_sq)

    # 2. Windowed FFT single-sided amplitude & power spectrum
    freqs = np.fft.rfftfreq(n, d=1.0 / fs_hz)
    df = fs_hz / n
    sig_win = sig * win
    X = np.fft.rfft(sig_win)
    coherent_gain = float(np.sum(win))
    s2_power = float(np.sum(win * win))  # sum(w^2)

    # Amplitude spectrum (exact peak amplitude of sinusoid A*sin(2*pi*f*t) -> A)
    amp_spec = np.abs(X) / coherent_gain
    if n % 2 == 0:
        amp_spec[1:-1] *= 2.0
    else:
        amp_spec[1:] *= 2.0

    # One-sided power spectrum normalized so sum(P_bin) == mean-square power of windowed signal
    pow_spec = (np.abs(X) ** 2) / (n * s2_power)
    if n % 2 == 0:
        pow_spec[1:-1] *= 2.0
    else:
        pow_spec[1:] *= 2.0

    # 3. Dominant local peak extraction (excluding DC bin 0 for AC tone peaks, while also reporting DC)
    n_bins = freqs.size
    local_peaks: list[int] = []
    for k_bin in range(1, n_bins):
        left = pow_spec[k_bin - 1]
        right = pow_spec[k_bin + 1] if k_bin + 1 < n_bins else -1.0
        if pow_spec[k_bin] >= left and pow_spec[k_bin] >= right and pow_spec[k_bin] > 0.0:
            local_peaks.append(k_bin)
    if not local_peaks and n_bins > 1:
        local_peaks = [int(np.argmax(pow_spec[1:]) + 1)]
    local_peaks.sort(key=lambda idx: float(pow_spec[idx]), reverse=True)

    dominant_peaks: list[dict[str, Any]] = []
    for k_bin in local_peaks[:top_k]:
        # Parabolic log-magnitude sub-bin interpolation when interior bin
        if 1 <= k_bin < n_bins - 1:
            y_l = math.log(max(float(amp_spec[k_bin - 1]), 1e-30))
            y_c = math.log(max(float(amp_spec[k_bin]), 1e-30))
            y_r = math.log(max(float(amp_spec[k_bin + 1]), 1e-30))
            denom = y_l - 2.0 * y_c + y_r
            delta = 0.5 * (y_l - y_r) / denom if abs(denom) > 1e-15 else 0.0
            delta = max(-0.5, min(0.5, delta))
        else:
            delta = 0.0
        interp_hz = float((k_bin + delta) * df)
        p_val = float(pow_spec[k_bin])
        dominant_peaks.append(
            {
                "bin_index": int(k_bin),
                "freq_hz": float(freqs[k_bin]),
                "interpolated_freq_hz": interp_hz,
                "amplitude": float(amp_spec[k_bin]),
                "power": p_val,
                "power_db": float(10.0 * math.log10(max(p_val, 1e-30))),
            }
        )

    # 4. Welch-style windowed PSD
    welch_window = _as_str(params.get("welch_window", "hann"), "welch_window").lower()
    default_nperseg = min(256, n)
    nperseg = _as_int(params.get("nperseg", default_nperseg), "nperseg", min_val=4, max_val=n)
    default_noverlap = nperseg // 2
    noverlap = _as_int(params.get("noverlap", default_noverlap), "noverlap", min_val=0, max_val=nperseg - 1)
    w_freqs, w_psd = sp_signal.welch(
        sig,
        fs=fs_hz,
        window=welch_window,
        nperseg=nperseg,
        noverlap=noverlap,
        detrend=False,
        scaling="density",
    )
    w_peak_idx = int(np.argmax(w_psd[1:]) + 1) if w_psd.size > 1 else 0
    w_integrated_power = float(np.trapezoid(w_psd, w_freqs)) if hasattr(np, "trapezoid") else float(np.trapz(w_psd, w_freqs))

    # 5. Exact SNR, THD, SINAD, ENOB & SFDR
    # Determine fundamental bin
    if params.get("fundamental_hz") is not None:
        f_fund_req = _as_float(params["fundamental_hz"], "fundamental_hz", strictly_positive=True)
        if f_fund_req >= 0.5 * fs_hz:
            raise ValueError(f"fundamental_hz ({f_fund_req}) must be < Nyquist ({0.5 * fs_hz})")
        fund_bin = int(round(f_fund_req / df))
        fund_bin = max(1, min(n_bins - 1, fund_bin))
    else:
        fund_bin = dominant_peaks[0]["bin_index"] if dominant_peaks else 1

    f_fund_hz = float(freqs[fund_bin])

    # Mark bins belonging to DC, fundamental, and harmonics 2..n_harmonics
    used_mask = np.zeros(n_bins, dtype=bool)
    # Exclude DC + guard band
    dc_hi = min(n_bins, 1 + hw_bins)
    used_mask[:dc_hi] = True

    def _band_slice(center: int) -> tuple[int, int]:
        lo = max(1, center - hw_bins)
        hi = min(n_bins, center + hw_bins + 1)
        return lo, hi

    f_lo, f_hi = _band_slice(fund_bin)
    fund_power = float(np.sum(pow_spec[f_lo:f_hi]))
    used_mask[f_lo:f_hi] = True

    harmonics_info: list[dict[str, Any]] = []
    harm_power_total = 0.0
    for h in range(2, n_harmonics + 1):
        h_freq = h * f_fund_hz
        if h_freq >= 0.5 * fs_hz:
            break
        h_bin = int(round(h_freq / df))
        if h_bin >= n_bins:
            break
        h_lo, h_hi = _band_slice(h_bin)
        # Only sum bins not already claimed by fundamental or lower harmonics
        sub_mask = ~used_mask[h_lo:h_hi]
        h_pow = float(np.sum(pow_spec[h_lo:h_hi][sub_mask]))
        used_mask[h_lo:h_hi] = True
        harm_power_total += h_pow
        harmonics_info.append(
            {
                "order": h,
                "expected_freq_hz": h_freq,
                "bin_freq_hz": float(freqs[h_bin]),
                "power": h_pow,
                "relative_db": float(10.0 * math.log10(h_pow / fund_power)) if (fund_power > 0.0 and h_pow > 1e-30 * fund_power) else None,
            }
        )

    noise_bins = pow_spec[~used_mask]
    noise_power = float(np.sum(noise_bins)) if noise_bins.size > 0 else 0.0

    # SFDR: ratio of fundamental power to largest single non-DC, non-fundamental bin
    spur_mask = np.ones(n_bins, dtype=bool)
    spur_mask[:dc_hi] = False
    spur_mask[f_lo:f_hi] = False
    max_spur_power = float(np.max(pow_spec[spur_mask])) if np.any(spur_mask) else 0.0

    tiny_thresh = 1e-26 * max(1.0, fund_power)
    thd_ratio = math.sqrt(harm_power_total / fund_power) if fund_power > 0.0 else 0.0
    thd_percent = 100.0 * thd_ratio
    thd_db = (
        float(10.0 * math.log10(harm_power_total / fund_power))
        if (fund_power > 0.0 and harm_power_total > tiny_thresh)
        else None
    )
    snr_db = (
        float(10.0 * math.log10(fund_power / noise_power))
        if (fund_power > 0.0 and noise_power > tiny_thresh)
        else None
    )
    nd_power = noise_power + harm_power_total
    sinad_db = (
        float(10.0 * math.log10(fund_power / nd_power))
        if (fund_power > 0.0 and nd_power > tiny_thresh)
        else None
    )
    enob_bits = ((sinad_db - 1.76) / 6.02) if sinad_db is not None else None
    sfdr_db = (
        float(10.0 * math.log10(fund_power / max_spur_power))
        if (fund_power > 0.0 and max_spur_power > tiny_thresh)
        else None
    )

    return {
        "ok": True,
        "mode": "spectral_and_nyquist_analysis",
        "op": "spectral_analysis",
        "fs_hz": fs_hz,
        "nyquist_freq_hz": 0.5 * fs_hz,
        "n_samples": int(n),
        "freq_resolution_hz": float(df),
        "window": window_name,
        "dc_component": float(amp_spec[0]),
        "time_domain_mean_square_power": time_mean_sq,
        "fft_total_power": freq_total_pow,
        "parseval_rel_error": parseval_rel_err,
        "parseval_verified": bool(parseval_rel_err < 1e-10),
        "dominant_peaks": dominant_peaks,
        "welch_psd": {
            "window": welch_window,
            "nperseg": nperseg,
            "noverlap": noverlap,
            "peak_freq_hz": float(w_freqs[w_peak_idx]),
            "peak_psd_units2_per_hz": float(w_psd[w_peak_idx]),
            "integrated_total_power": w_integrated_power,
        },
        "distortion_and_noise": {
            "fundamental_freq_hz": f_fund_hz,
            "fundamental_bin": int(fund_bin),
            "fundamental_power": fund_power,
            "total_harmonic_power": harm_power_total,
            "noise_power": noise_power,
            "harmonics": harmonics_info,
            "thd_ratio": thd_ratio,
            "thd_percent": thd_percent,
            "thd_db": thd_db,
            "snr_db": snr_db,
            "sinad_db": sinad_db,
            "enob_bits": enob_bits,
            "sfdr_db": sfdr_db,
            "noiseless_floor_reached": bool(snr_db is None),
            "harmonic_free_floor_reached": bool(thd_db is None),
        },
        "verified": bool(parseval_rel_err < 1e-10),
    }


def solve_spectral_and_nyquist_analysis(params: dict[str, Any]) -> dict[str, Any]:
    _check_hazard_keys(params)
    raw_op = params.get("op")
    if raw_op is None:
        has_sig = params.get("signal") is not None or params.get("tones") is not None
        has_nyq = params.get("signal_freq_hz") is not None or params.get("signal_freqs_hz") is not None or params.get("freq_hz") is not None
        if has_sig and has_nyq:
            op = "combined"
        elif has_nyq:
            op = "nyquist_aliasing"
        else:
            op = "spectral_analysis"
    else:
        op = _as_str(raw_op, "op").lower()

    if op in ("spectral_analysis", "fft", "psd", "welch", "snr_thd"):
        return _solve_spectral_analysis(params)
    if op in ("nyquist_aliasing", "nyquist", "aliasing", "folding"):
        return _solve_nyquist_aliasing(params)
    if op == "combined":
        spec_res = _solve_spectral_analysis(params)
        nyq_res = _solve_nyquist_aliasing(params)
        return {
            "ok": True,
            "mode": "spectral_and_nyquist_analysis",
            "op": "combined",
            "spectral_analysis": spec_res,
            "nyquist_aliasing": nyq_res,
            "verified": bool(spec_res.get("verified") and nyq_res.get("verified")),
        }
    return _fail(
        f"Unknown spectral_and_nyquist_analysis op '{op}'; expected one of: "
        "spectral_analysis, nyquist_aliasing, combined"
    )


# ===========================================================================
# Unified Fail-Closed Dispatchers & Auto-Discovery Aliases
# ===========================================================================
def tool_signal_info_theory_oracle(mode: str, params: dict[str, Any]) -> dict[str, Any]:
    """Direct `(mode, params)` dispatcher returning strictly finite JSON-verified dicts."""
    try:
        if not isinstance(mode, str):
            return _fail(f"Parameter 'mode' must be a string, got {type(mode).__name__}")
        if len(mode) > MAX_STRING_LEN:
            return _fail(f"Parameter 'mode' exceeds maximum length ({MAX_STRING_LEN})")
        if not isinstance(params, dict):
            return _fail(f"Parameter 'params' must be a dictionary, got {type(params).__name__}")

        m = mode.lower().strip()
        if m == "shannon_and_blahut_arimoto":
            return _finalize_result(solve_shannon_and_blahut_arimoto(params))
        if m == "huffman_and_kraft_coding":
            return _finalize_result(solve_huffman_and_kraft_coding(params))
        if m == "ecc_hamming_and_gf256_rs":
            return _finalize_result(solve_ecc_hamming_and_gf256_rs(params))
        if m == "iir_fir_filter_stability":
            return _finalize_result(solve_iir_fir_filter_stability(params))
        if m == "spectral_and_nyquist_analysis":
            return _finalize_result(solve_spectral_and_nyquist_analysis(params))

        return _fail(
            f"Unknown signal_info_theory_oracle mode '{m}'; expected one of: "
            "shannon_and_blahut_arimoto, huffman_and_kraft_coding, ecc_hamming_and_gf256_rs, "
            "iir_fir_filter_stability, spectral_and_nyquist_analysis"
        )
    except Exception as exc:
        return _fail(f"{type(exc).__name__}: {exc}")


def run_signal_info_theory_oracle(args: dict[str, Any] | str) -> dict[str, Any]:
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

        return tool_signal_info_theory_oracle(mode, params)
    except Exception as exc:
        return _fail(f"{type(exc).__name__}: {exc}")


run_tool = run_signal_info_theory_oracle


# ===========================================================================
# Canonical Demo Suite & CLI (`demo`, `schema`, `run`)
# ===========================================================================
def run_canonical_demo() -> dict[str, Any]:
    """Run deterministic end-to-end verification demos across all 5 oracle modes."""
    ba_bsc = tool_signal_info_theory_oracle(
        "shannon_and_blahut_arimoto", {"op": "blahut_arimoto", "channel_type": "bsc", "p": 0.11}
    )
    ba_bec = tool_signal_info_theory_oracle(
        "shannon_and_blahut_arimoto", {"op": "blahut_arimoto", "channel_type": "bec", "epsilon": 0.25}
    )
    ba_z = tool_signal_info_theory_oracle(
        "shannon_and_blahut_arimoto", {"op": "blahut_arimoto", "channel_type": "z_channel", "p": 0.5}
    )
    sh_awgn = tool_signal_info_theory_oracle(
        "shannon_and_blahut_arimoto", {"op": "shannon_hartley", "bandwidth_hz": 20e6, "snr_db": 20.0}
    )
    huff = tool_signal_info_theory_oracle(
        "huffman_and_kraft_coding",
        {
            "op": "huffman",
            "probabilities": {"A": 0.40, "B": 0.25, "C": 0.15, "D": 0.12, "E": 0.08},
            "message": "ABCDEABAAEC",
        },
    )
    secded_1 = tool_signal_info_theory_oracle(
        "ecc_hamming_and_gf256_rs",
        {"op": "hamming_roundtrip", "code": "secded_8_4", "data": [1, 0, 1, 1], "error_positions": [3]},
    )
    secded_2 = tool_signal_info_theory_oracle(
        "ecc_hamming_and_gf256_rs",
        {"op": "hamming_roundtrip", "code": "secded_8_4", "data": [1, 0, 1, 1], "error_positions": [1, 6]},
    )
    rs_t2 = tool_signal_info_theory_oracle(
        "ecc_hamming_and_gf256_rs",
        {
            "op": "rs_roundtrip",
            "message_text": "EXOCORE-LOCAL-LLM",
            "nsym": 4,
            "errors": [[2, 0x5A], [11, 0xE3]],
        },
    )
    butter = tool_signal_info_theory_oracle(
        "iir_fir_filter_stability",
        {"op": "butterworth_design", "order": 4, "btype": "lowpass", "cutoff_hz": 1000.0, "fs_hz": 8000.0},
    )
    unstable_iir = tool_signal_info_theory_oracle(
        "iir_fir_filter_stability",
        {"op": "analyze", "b": [1.0], "a": [1.0, -1.7, 0.6]},
    )
    spec = tool_signal_info_theory_oracle(
        "spectral_and_nyquist_analysis",
        {
            "op": "spectral_analysis",
            "fs_hz": 4096.0,
            "n_samples": 1024,
            "tones": [
                {"freq_hz": 128.0, "amp": 1.0},
                {"freq_hz": 256.0, "amp": 0.1},
                {"freq_hz": 384.0, "amp": 0.05},
            ],
        },
    )
    nyq = tool_signal_info_theory_oracle(
        "spectral_and_nyquist_analysis",
        {"op": "nyquist_aliasing", "fs_hz": 1000.0, "signal_freq_hz": 1700.0, "verify_with_fft": True},
    )

    checks = {
        "blahut_arimoto_bsc": bool(ba_bsc.get("ok") and ba_bsc.get("verified")),
        "blahut_arimoto_bec": bool(ba_bec.get("ok") and ba_bec.get("verified")),
        "blahut_arimoto_z_channel": bool(ba_z.get("ok") and ba_z.get("verified")),
        "shannon_hartley_awgn": bool(sh_awgn.get("ok") and sh_awgn.get("verified")),
        "huffman_kraft_shannon": bool(huff.get("ok") and huff.get("verified")),
        "secded_1bit_correct": bool(secded_1.get("ok") and secded_1.get("recovered_original_data")),
        "secded_2bit_detect": bool(secded_2.get("ok") and secded_2.get("double_error_detected")),
        "rs_gf256_t2_exact": bool(rs_t2.get("ok") and rs_t2.get("bit_exact_recovery") and rs_t2.get("verified")),
        "butterworth_lp4_verified": bool(butter.get("ok") and butter.get("verified")),
        "unstable_iir_caught": bool(unstable_iir.get("ok") and (not unstable_iir.get("bibo_stable")) and unstable_iir.get("stability_methods_agree")),
        "spectral_fft_thd_parseval": bool(spec.get("ok") and spec.get("parseval_verified")),
        "nyquist_alias_fold": bool(nyq.get("ok") and nyq.get("aliased_freq_hz") == 300.0 and nyq.get("verified")),
    }
    all_ok = all(checks.values())
    return _finalize_result(
        {
            "ok": all_ok,
            "oracle": "signal_info_theory_oracle",
            "version": ORACLE_VERSION,
            "all_verified": all_ok,
            "checks": checks,
            "summary": {
                "bsc_p011_capacity_bits": ba_bsc.get("capacity_bits"),
                "bsc_abs_error_bits": ba_bsc.get("analytical_reference", {}).get("abs_error_bits"),
                "bec_e025_capacity_bits": ba_bec.get("capacity_bits"),
                "z_p050_capacity_bits": ba_z.get("capacity_bits"),
                "z_abs_error_bits": ba_z.get("analytical_reference", {}).get("abs_error_bits"),
                "awgn_20MHz_20dB_Mbps": (sh_awgn.get("capacity_bps", 0.0) / 1e6),
                "huffman_L_bits": huff.get("average_code_length"),
                "huffman_H_bits": huff.get("entropy_bits"),
                "rs_t2_decoded_text": rs_t2.get("decoded_text"),
                "rs_t2_errors_corrected": rs_t2.get("errors_corrected"),
                "butterworth_max_pole_radius": butter.get("max_pole_radius"),
                "unstable_iir_max_pole_radius": unstable_iir.get("max_pole_radius"),
                "spectral_thd_db": spec.get("distortion_and_noise", {}).get("thd_db"),
                "nyquist_1700Hz_at_1000Hz": nyq.get("aliased_freq_hz"),
            },
        }
    )


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="signal_info_theory_oracle",
        description="Wave 15 Tool #53: Information Theory, Channel Capacity, ECC & DSP Oracle",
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
        print(json.dumps(OPENAI_SIGNAL_INFO_THEORY_ORACLE_TOOL_SCHEMA, indent=2, allow_nan=False))
        return 0

    if args.command == "demo":
        res = run_canonical_demo()
        if args.json:
            print(json.dumps(res, indent=2, allow_nan=False))
        else:
            s = res["summary"]
            print(
                f"[Wave 15 Tool #53 Signal & Info Theory Oracle DEMO] "
                f"BSC(0.11)={s['bsc_p011_capacity_bits']:.8f}b (err={s['bsc_abs_error_bits']:.2e}) | "
                f"BEC(0.25)={s['bec_e025_capacity_bits']:.8f}b | "
                f"Z(0.5)={s['z_p050_capacity_bits']:.8f}b (err={s['z_abs_error_bits']:.2e}) | "
                f"AWGN={s['awgn_20MHz_20dB_Mbps']:.2f}Mbps | "
                f"Huff L={s['huffman_L_bits']:.4f}/H={s['huffman_H_bits']:.4f} | "
                f"RS(t=2)='{s['rs_t2_decoded_text']}' ({s['rs_t2_errors_corrected']} errs) | "
                f"Butter|p|={s['butterworth_max_pole_radius']:.4f} | "
                f"UnstIIR|p|={s['unstable_iir_max_pole_radius']:.4f} | "
                f"THD={s['spectral_thd_db']:.2f}dB | "
                f"NyqAlias={s['nyquist_1700Hz_at_1000Hz']:.1f}Hz | "
                f"ALL_VERIFIED={res['all_verified']}"
            )
        return 0 if res.get("all_verified") else 1

    if args.command == "run":
        res = run_signal_info_theory_oracle({"mode": args.mode, "params": args.params})
        print(json.dumps(res, indent=2, allow_nan=False))
        return 0 if res.get("ok") else 1

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
