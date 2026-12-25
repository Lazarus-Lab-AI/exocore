#!/usr/bin/env python3
"""Tool #18: Deterministic Data Science, Signal Processing, Causal Inference & Kalman Oracle.

100% deterministic, zero-fabrication mathematical verification engine built purely on
Python stdlib + NumPy (ZERO SciPy dependency, ZERO eval/exec, strict resource/iteration
caps, guaranteed finite JSON-serializable responses without NaN/Inf).

Modes:
  1. `dsp_spectral_filter`:
     - `fft_welch_psd`: Exact single-sided FFT & Welch averaged periodogram PSD
       (`fs`, `nperseg`, `noverlap`, window selection), top-k dominant frequency peak
       detection with log-magnitude parabolic interpolation & SNR in dB.
     - `fir_filter`: Windowed-sinc Type-I FIR lowpass / highpass / bandpass / bandstop
       filter design (Hann / Hamming / Blackman) + exact zero-phase forward-backward
       filtering (`filtfilt`-style with odd-reflection edge extension).
     - `hilbert_analytic`: Exact Marple FFT discrete-time Hilbert transform (analytic
       signal envelope, unwrapped phase, instantaneous frequency).
     - `cross_correlation_lag`: Exact FFT cross-correlation lag detector (integer &
       parabolic sub-sample lag in samples and seconds).

  2. `causal_inference_econometrics`:
     - `dag_dsep_backdoor`: Exact Pearl Causal DAG d-separation & minimal backdoor
       adjustment set verifier using the exact Bayes-Ball algorithm (catches confounders,
       mediators, collider bias, and descendant-of-collider bias; returns concrete
       witnessing active paths).
     - `did`: Difference-in-Differences OLS estimator with MacKinnon-White HC1
       heteroskedasticity-robust standard errors, exact Student-t p-values & CIs, and
       2x2 cell-means decomposition.
     - `iv_2sls`: Two-Stage Least Squares (2SLS / IV) estimator with first-stage
       F-statistic (weak-instrument diagnostic `F < 10`), exact HC1 robust SE using
       structural residuals `y - X @ beta_2sls`, naive OLS comparison, and Sargan J.
     - `ipw_aipw_ate`: Pure-NumPy Newton-IRLS logistic propensity score + Hájek/HT IPW
       and Doubly-Robust Augmented IPW (AIPW) ATE estimator with efficient influence
       function SE & covariate balance diagnostics.

  3. `timeseries_kalman_forecast`:
     - `kalman_rts`: Exact discrete-time linear Kalman Filter (Joseph-stabilized
       covariance form) + Rauch-Tung-Striebel (RTS) backward smoother, exact Gaussian
       innovation log-likelihood, and Mahalanobis distance anomaly detection.
     - `ar_yule_walker`: Exact Yule-Walker / Levinson-Durbin AR(p) solver (guaranteed
       stationary via biased Toeplitz autocovariance) + exact h-step-ahead forecasts
       and analytical MA(inf) forecast variance & prediction intervals.
     - `changepoint_cusum`: Exact O(N)-prefix-sum Gaussian binary segmentation
       changepoint detector (BIC/mBIC/AIC/custom penalty) + retrospective standardized
       CUSUM Brownian-bridge test & Page's two-sided sequential CUSUM.

  4. `bayesian_and_survival`:
     - `conjugate_bayes`: Exact conjugate Bayesian posterior updates (`beta_binomial`,
       `gamma_poisson`, `normal_normal`, `dirichlet_multinomial`), exact Bayes factor
       BF10 against null, and high-precision numerical quantile credible intervals
       via pure-math regularized incomplete beta/gamma inversion (zero SciPy).
     - `kaplan_meier_logrank`: Exact Kaplan-Meier survival curve, Greenwood standard
       errors, pointwise CIs, median survival time, RMST, and two-sample Mantel-Haenszel
       Log-Rank test (chi2_1 statistic & exact p = erfc(sqrt(chi2 / 2))).
"""
from __future__ import annotations

from collections import deque
import itertools
import json
import math
from typing import Any

import numpy as np


# ---------------------------------------------------------------------------
# Strict Resource & Safety Caps
# ---------------------------------------------------------------------------
_MAX_SIGNAL_LEN = 65_536
_MAX_NFFT = 131_072
_MAX_FIR_TAPS = 2_049
_MAX_DAG_NODES = 256
_MAX_EXHAUSTIVE_BACKDOOR_CANDIDATES = 18
_MAX_BACKDOOR_SUBSET_CHECKS = 60_000
_MAX_SAMPLE_ROWS = 20_000
_MAX_FEATURES = 64
_MAX_IRLS_ITERS = 100
_MAX_KALMAN_STEPS = 10_000
_MAX_STATE_DIM = 32
_MAX_OBS_DIM = 32
_MAX_AR_ORDER = 32
_MAX_FORECAST_HORIZON = 500
_MAX_CHANGEPOINTS = 20
_MAX_DIRICHLET_K = 256


# ---------------------------------------------------------------------------
# OpenAI Function-Calling Tool Schema
# ---------------------------------------------------------------------------
DATA_DSP_CAUSAL_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "data_dsp_causal_oracle",
        "description": (
            "100% deterministic, zero-fabrication Data Science, Signal Processing, Causal Inference, "
            "Kalman Time-Series & Bayesian/Survival Oracle (pure stdlib + NumPy, zero SciPy). Modes: "
            "`dsp_spectral_filter` (op: `fft_welch_psd` exact FFT & Welch PSD + parabolic peak interpolation + SNR dB; "
            "`fir_filter` windowed-sinc Hann/Hamming/Blackman lowpass/highpass/bandpass/bandstop + zero-phase filtfilt; "
            "`hilbert_analytic` FFT Hilbert envelope & instantaneous frequency; `cross_correlation_lag` exact lag detector), "
            "`causal_inference_econometrics` (op: `dag_dsep_backdoor` Pearl DAG Bayes-Ball d-separation, collider-bias check & "
            "minimal backdoor adjustment sets; `did` Difference-in-Differences with HC1 robust SE & 95% CI; "
            "`iv_2sls` Two-Stage Least Squares with first-stage F-stat weak-IV check & HC1 robust SE; "
            "`ipw_aipw_ate` Newton-IRLS propensity score IPW & Doubly-Robust AIPW ATE), "
            "`timeseries_kalman_forecast` (op: `kalman_rts` linear Kalman filter + RTS smoother + exact Gaussian log-likelihood + "
            "Mahalanobis anomaly flags; `ar_yule_walker` Levinson-Durbin AR(p) + h-step forecast & analytical variance; "
            "`changepoint_cusum` binary-segmentation mean-shift changepoints & CUSUM), "
            "`bayesian_and_survival` (op: `conjugate_bayes` beta_binomial/gamma_poisson/normal_normal/dirichlet_multinomial "
            "with exact Bayes factor & quantile credible intervals; `kaplan_meier_logrank` Kaplan-Meier + Greenwood SE + "
            "median survival + two-sample Log-Rank chi2_1 test)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "mode": {
                    "type": "string",
                    "enum": [
                        "dsp_spectral_filter",
                        "causal_inference_econometrics",
                        "timeseries_kalman_forecast",
                        "bayesian_and_survival",
                    ],
                    "description": "Oracle engine mode.",
                },
                "params": {
                    "type": "object",
                    "description": "Mode-specific structured parameters (must include `op` or unambiguous op fields).",
                },
            },
            "required": ["mode", "params"],
        },
    },
}


# ---------------------------------------------------------------------------
# Shared Validation & JSON-Safety Helpers
# ---------------------------------------------------------------------------
def _as_finite_float(val: Any, name: str) -> float:
    if isinstance(val, bool) or val is None:
        raise ValueError(f"Parameter '{name}' must be a finite number, got {type(val).__name__}")
    x = float(val)
    if not math.isfinite(x):
        raise ValueError(f"Parameter '{name}' must be finite, got {val}")
    return x


def _as_strict_int(val: Any, name: str) -> int:
    if isinstance(val, bool) or val is None:
        raise ValueError(f"Parameter '{name}' must be an integer, got {type(val).__name__}")
    if isinstance(val, (int, np.integer)):
        return int(val)
    if isinstance(val, float) and math.isfinite(val) and val.is_integer():
        return int(val)
    if isinstance(val, str):
        s = val.strip()
        if s:
            return int(s, 10)
    raise ValueError(f"Parameter '{name}' must be an integer, got {val!r}")


def _as_1d_float_array(raw: Any, name: str, min_len: int = 1, max_len: int = _MAX_SAMPLE_ROWS) -> np.ndarray:
    if raw is None or isinstance(raw, (str, bytes, dict, bool)):
        raise ValueError(f"Parameter '{name}' must be a 1D numeric sequence")
    if isinstance(raw, np.ndarray):
        if raw.dtype == np.bool_:
            raise ValueError(f"Parameter '{name}' must be numeric, not boolean array")
        arr = np.asarray(raw, dtype=float)
    else:
        lst = list(raw)
        if len(lst) > max_len:
            raise ValueError(f"Parameter '{name}' length {len(lst)} exceeds cap {max_len}")
        for item in lst:
            if isinstance(item, bool) or item is None:
                raise ValueError(f"Parameter '{name}' contains non-numeric element {item!r}")
        arr = np.asarray(lst, dtype=float)
    if arr.ndim != 1:
        raise ValueError(f"Parameter '{name}' must be 1D, got shape {arr.shape}")
    if arr.size < min_len:
        raise ValueError(f"Parameter '{name}' must have length >= {min_len}, got {arr.size}")
    if arr.size > max_len:
        raise ValueError(f"Parameter '{name}' length {arr.size} exceeds cap {max_len}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Parameter '{name}' contains non-finite (NaN/Inf) values")
    return arr


def _as_binary_array(raw: Any, name: str, max_len: int = _MAX_SAMPLE_ROWS) -> np.ndarray:
    if raw is None or isinstance(raw, (str, bytes, dict, bool)):
        raise ValueError(f"Parameter '{name}' must be a 1D binary (0/1) sequence")
    lst = list(raw)
    if len(lst) == 0 or len(lst) > max_len:
        raise ValueError(f"Parameter '{name}' length {len(lst)} out of range [1, {max_len}]")
    out = np.empty(len(lst), dtype=float)
    for i, v in enumerate(lst):
        if isinstance(v, bool):
            out[i] = 1.0 if v else 0.0
        elif isinstance(v, (int, float, np.integer, np.floating)):
            fv = float(v)
            if fv not in (0.0, 1.0):
                raise ValueError(f"Parameter '{name}' must contain only 0/1 values, got {v!r}")
            out[i] = fv
        else:
            raise ValueError(f"Parameter '{name}' must contain only 0/1 values, got {v!r}")
    return out


def _as_2d_float_array(
    raw: Any,
    name: str,
    max_rows: int = _MAX_SAMPLE_ROWS,
    max_cols: int = _MAX_FEATURES,
    allow_1d_as_col: bool = False,
) -> np.ndarray:
    if raw is None or isinstance(raw, (str, bytes, dict, bool)):
        raise ValueError(f"Parameter '{name}' must be a 2D numeric array")
    arr = np.asarray(raw, dtype=float)
    if allow_1d_as_col and arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    if arr.ndim != 2 or arr.size == 0:
        raise ValueError(f"Parameter '{name}' must be a non-empty 2D numeric matrix")
    if arr.shape[0] > max_rows or arr.shape[1] > max_cols:
        raise ValueError(f"Parameter '{name}' shape {arr.shape} exceeds cap ({max_rows}, {max_cols})")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Parameter '{name}' contains non-finite (NaN/Inf) values")
    return arr


def _to_json_safe(obj: Any) -> Any:
    """Recursively convert NumPy/Python structures into strict finite JSON-safe objects."""
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        if not math.isfinite(f):
            return None
        return 0.0 if f == 0.0 else f
    if isinstance(obj, (complex, np.complexfloating)):
        re = float(obj.real)
        im = float(obj.imag)
        return [re if math.isfinite(re) else None, im if math.isfinite(im) else None]
    if isinstance(obj, np.ndarray):
        return _to_json_safe(obj.tolist())
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(v) for v in obj]
    return str(obj)


# ---------------------------------------------------------------------------
# Pure-Math Special Functions (ZERO SciPy)
# ---------------------------------------------------------------------------
def _norm_cdf(z: float) -> float:
    return 0.5 * math.erfc(-z / math.sqrt(2.0))


def _norm_sf_two_sided(z: float) -> float:
    return math.erfc(abs(z) / math.sqrt(2.0))


def _norm_ppf(p: float) -> float:
    """Exact inverse standard normal CDF (Acklam approximation + Newton refinement)."""
    if not (0.0 < p < 1.0):
        raise ValueError(f"Normal quantile probability must be in (0, 1), got {p}")
    a = (
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    )
    d = (
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    )
    plow = 0.02425
    phigh = 1.0 - plow
    if p < plow:
        q = math.sqrt(-2.0 * math.log(p))
        x = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    elif p <= phigh:
        q = p - 0.5
        r = q * q
        x = (
            (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q
            / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
        )
    else:
        q = math.sqrt(-2.0 * math.log(1.0 - p))
        x = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    # 2 Newton refinements to full IEEE-754 double precision
    inv_sqrt_2pi = 1.0 / math.sqrt(2.0 * math.pi)
    for _ in range(3):
        err = _norm_cdf(x) - p
        pdf = inv_sqrt_2pi * math.exp(-0.5 * x * x)
        if pdf <= 1e-300:
            break
        dx = err / pdf
        x -= dx
        if abs(dx) < 1e-15 * max(1.0, abs(x)):
            break
    return x


def _betacf(a: float, b: float, x: float) -> float:
    """Modified Lentz continued fraction for regularized incomplete beta I_x(a, b)."""
    max_iter = 500
    eps = 3.0e-15
    fpmin = 1.0e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _betainc(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta function I_x(a, b) in [0, 1]."""
    if a <= 0.0 or b <= 0.0:
        raise ValueError("Beta parameters a, b must be > 0")
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_bt = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1.0 - x)
    bt = math.exp(log_bt) if log_bt > -745.0 else 0.0
    if x < (a + 1.0) / (a + b + 2.0):
        val = bt * _betacf(a, b, x) / a
    else:
        val = 1.0 - bt * _betacf(b, a, 1.0 - x) / b
    return min(1.0, max(0.0, val))


def _betaincinv(a: float, b: float, p: float) -> float:
    """High-precision inverse regularized incomplete beta I^{-1}_p(a, b)."""
    if p <= 0.0:
        return 0.0
    if p >= 1.0:
        return 1.0
    if a == 1.0 and b == 1.0:
        return p
    log_norm = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    lo, hi = 0.0, 1.0
    # Initial guess via mean or normal approx
    mean = a / (a + b)
    sd = math.sqrt((a * b) / ((a + b) ** 2 * (a + b + 1.0)))
    x = mean + _norm_ppf(p) * sd
    if not (0.0 < x < 1.0):
        x = mean
    for _ in range(120):
        fx = _betainc(a, b, x) - p
        if abs(fx) < 1e-13:
            return x
        if fx < 0.0:
            lo = x
        else:
            hi = x
        if hi - lo < 1e-14 * max(1.0, x):
            return 0.5 * (lo + hi)
        # Safeguarded Newton step
        log_pdf = log_norm + (a - 1.0) * math.log(x) + (b - 1.0) * math.log(1.0 - x)
        if -700.0 < log_pdf < 700.0:
            pdf = math.exp(log_pdf)
            x_new = x - fx / pdf
            if lo < x_new < hi:
                x = x_new
                continue
        x = 0.5 * (lo + hi)
    return 0.5 * (lo + hi)


def _gammainc_pq(a: float, x: float) -> tuple[float, float]:
    """Return (P(a, x), Q(a, x)) regularized lower & upper incomplete gamma."""
    if a <= 0.0:
        raise ValueError("Gamma shape parameter a must be > 0")
    if x <= 0.0:
        return 0.0, 1.0
    gln = math.lgamma(a)
    if x < a + 1.0:
        # Series representation for P(a, x)
        ap = a
        term = 1.0 / a
        total = term
        for _ in range(1000):
            ap += 1.0
            term *= x / ap
            total += term
            if abs(term) < abs(total) * 1e-15:
                break
        log_pref = -x + a * math.log(x) - gln
        p_val = total * (math.exp(log_pref) if log_pref > -745.0 else 0.0)
        p_val = min(1.0, max(0.0, p_val))
        return p_val, 1.0 - p_val
    # Modified Lentz continued fraction for Q(a, x)
    fpmin = 1.0e-300
    b = x + 1.0 - a
    c = 1.0 / fpmin
    d = 1.0 / (b if abs(b) >= fpmin else fpmin)
    h = d
    for i in range(1, 1000):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < fpmin:
            d = fpmin
        c = b + an / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-15:
            break
    log_pref = -x + a * math.log(x) - gln
    q_val = h * (math.exp(log_pref) if log_pref > -745.0 else 0.0)
    q_val = min(1.0, max(0.0, q_val))
    return 1.0 - q_val, q_val


def _gammaincinv(a: float, p: float) -> float:
    """High-precision inverse regularized lower incomplete gamma P^{-1}(a, p)."""
    if p <= 0.0:
        return 0.0
    if p >= 1.0:
        raise ValueError("Gamma quantile probability must be < 1")
    gln = math.lgamma(a)
    # Initial guess via Wilson-Hilferty approximation
    if a >= 0.5:
        z = _norm_ppf(p)
        wh = 1.0 - 1.0 / (9.0 * a) + z / (3.0 * math.sqrt(a))
        x = a * (wh ** 3) if wh > 0.0 else a * 0.1
    else:
        x = (p * math.gamma(a + 1.0)) ** (1.0 / a)
    x = max(1e-12, x)

    # Establish strict bracket [lo, hi]
    lo = 0.0
    hi = max(x, a + 1.0)
    while _gammainc_pq(a, hi)[0] < p:
        lo = hi
        hi *= 2.0
        if hi > 1e100:
            break
    if not (lo < x < hi):
        x = 0.5 * (lo + hi)

    for _ in range(120):
        px = _gammainc_pq(a, x)[0]
        fx = px - p
        if abs(fx) < 1e-13:
            return x
        if fx < 0.0:
            lo = x
        else:
            hi = x
        if hi - lo < 1e-13 * max(1.0, x):
            return 0.5 * (lo + hi)
        log_pdf = -x + (a - 1.0) * math.log(x) - gln
        if -700.0 < log_pdf < 700.0:
            pdf = math.exp(log_pdf)
            x_new = x - fx / pdf
            if lo < x_new < hi:
                x = x_new
                continue
        x = 0.5 * (lo + hi)
    return 0.5 * (lo + hi)


def _t_sf_two_sided(t_stat: float, df: float) -> float:
    """Exact two-sided Student-t p-value."""
    if df <= 0.0:
        return 1.0
    x = df / (df + t_stat * t_stat)
    return _betainc(0.5 * df, 0.5, x)


def _t_ppf(p: float, df: float) -> float:
    """Exact Student-t quantile for probability p in (0, 1)."""
    if p == 0.5:
        return 0.0
    sign = 1.0 if p > 0.5 else -1.0
    two_tail = 2.0 * (1.0 - p) if p > 0.5 else 2.0 * p
    u = _betaincinv(0.5 * df, 0.5, two_tail)
    return sign * math.sqrt(df * (1.0 / u - 1.0))


def _f_sf(f_stat: float, df1: float, df2: float) -> float:
    """Exact upper-tail F-distribution p-value P(F >= f_stat)."""
    if f_stat <= 0.0:
        return 1.0
    x = df2 / (df2 + df1 * f_stat)
    return _betainc(0.5 * df2, 0.5 * df1, x)


def _chi2_sf(chi2_stat: float, df: float) -> float:
    """Exact upper-tail chi-squared p-value P(chi2_df >= chi2_stat)."""
    if chi2_stat <= 0.0:
        return 1.0
    if df == 1.0:
        return math.erfc(math.sqrt(0.5 * chi2_stat))
    return _gammainc_pq(0.5 * df, 0.5 * chi2_stat)[1]


def _ks_bridge_sf(stat: float) -> float:
    """Asymptotic survival function P(sup |B(t)| >= stat) for Brownian bridge (Kolmogorov)."""
    if stat <= 1e-12:
        return 1.0
    s = 0.0
    for j in range(1, 100):
        term = math.exp(-2.0 * (j * j) * (stat * stat))
        if j % 2 == 1:
            s += term
        else:
            s -= term
        if term < 1e-15:
            break
    return min(1.0, max(0.0, 2.0 * s))


# ===========================================================================
# MODE 1: DSP SPECTRAL ANALYSIS, FIR FILTERING, HILBERT & CROSS-CORRELATION
# ===========================================================================
def _make_window(n: int, name: str, periodic: bool = False) -> np.ndarray:
    wname = str(name or "hann").lower().strip()
    if n <= 0:
        raise ValueError("Window length must be >= 1")
    if n == 1:
        return np.ones(1, dtype=float)
    denom = float(n) if periodic else float(n - 1)
    idx = np.arange(n, dtype=float)
    if wname in ("rect", "rectangular", "boxcar", "none"):
        return np.ones(n, dtype=float)
    if wname in ("hann", "hanning"):
        return 0.5 - 0.5 * np.cos(2.0 * math.pi * idx / denom)
    if wname == "hamming":
        return 0.54 - 0.46 * np.cos(2.0 * math.pi * idx / denom)
    if wname == "blackman":
        return (
            0.42
            - 0.5 * np.cos(2.0 * math.pi * idx / denom)
            + 0.08 * np.cos(4.0 * math.pi * idx / denom)
        )
    raise ValueError(f"Unsupported window '{name}'; use hann, hamming, blackman, or rect")


def _detrend_1d(x: np.ndarray, mode: str) -> np.ndarray:
    dmode = str(mode or "mean").lower().strip()
    if dmode in ("none", "false"):
        return x.copy()
    if dmode in ("mean", "constant"):
        return x - float(np.mean(x))
    if dmode == "linear":
        n = x.size
        if n <= 1:
            return x - float(np.mean(x))
        t = np.arange(n, dtype=float)
        t_c = t - float(np.mean(t))
        denom = float(np.dot(t_c, t_c))
        slope = float(np.dot(t_c, x - float(np.mean(x)))) / denom if denom > 0.0 else 0.0
        intercept = float(np.mean(x)) - slope * float(np.mean(t))
        return x - (intercept + slope * t)
    raise ValueError(f"Unsupported detrend mode '{mode}'; use none, mean, or linear")


def _extract_spectral_peaks(
    freqs: np.ndarray,
    psd: np.ndarray,
    amp: np.ndarray | None,
    df: float,
    top_k: int,
    min_dist: int,
    main_lobe_halfwidth: int,
) -> tuple[list[dict[str, Any]], float]:
    """Detect top-k spectral peaks with log-PSD parabolic interpolation & SNR (dB)."""
    m = psd.size
    if m < 3:
        return [], 0.0

    # Local maxima strictly inside (0, m-1); ignore DC bin 0 for tone detection unless forced
    candidates: list[int] = []
    for k in range(1, m - 1):
        if psd[k] > 0.0 and psd[k] >= psd[k - 1] and psd[k] >= psd[k + 1] and (psd[k] > psd[k - 1] or psd[k] > psd[k + 1]):
            candidates.append(k)

    # Sort descending by PSD value and enforce min_dist non-max suppression
    candidates.sort(key=lambda idx: float(psd[idx]), reverse=True)
    selected: list[int] = []
    for k in candidates:
        if all(abs(k - s) >= min_dist for s in selected):
            selected.append(k)
            if len(selected) >= top_k:
                break

    # Build mask of non-peak noise bins (exclude DC and +/- main_lobe_halfwidth around selected peaks)
    noise_mask = np.ones(m, dtype=bool)
    noise_mask[0] = False
    for k in selected:
        lo = max(1, k - main_lobe_halfwidth)
        hi = min(m, k + main_lobe_halfwidth + 1)
        noise_mask[lo:hi] = False

    noise_bins = psd[noise_mask]
    if noise_bins.size > 0:
        # Robust median-based noise PSD per bin (median of Exp(1) = ln(2))
        med = float(np.median(noise_bins))
        noise_psd_bin = med / math.log(2.0) if med > 0.0 else float(np.mean(noise_bins))
        total_noise_power = float(np.sum(noise_bins)) * df
    else:
        noise_psd_bin = 0.0
        total_noise_power = 0.0

    total_signal_power = 0.0
    peaks_out: list[dict[str, Any]] = []
    eps_log = 1e-300
    for rank_idx, k in enumerate(selected, start=1):
        # Parabolic interpolation on log(PSD) -> matches log(|X|) exactly up to factor 2
        y_m1 = math.log(max(float(psd[k - 1]), eps_log))
        y_0 = math.log(max(float(psd[k]), eps_log))
        y_p1 = math.log(max(float(psd[k + 1]), eps_log))
        denom = y_m1 - 2.0 * y_0 + y_p1
        if denom < -1e-15:
            delta = 0.5 * (y_m1 - y_p1) / denom
            delta = max(-0.5, min(0.5, delta))
            y_interp = y_0 - 0.25 * (y_m1 - y_p1) * delta
            psd_interp = math.exp(y_interp) if y_interp > -700.0 else float(psd[k])
        else:
            delta = 0.0
            psd_interp = float(psd[k])

        freq_interp = (k + delta) * df
        lo = max(1, k - main_lobe_halfwidth)
        hi = min(m, k + main_lobe_halfwidth + 1)
        band_bins = hi - lo
        band_power = float(np.sum(psd[lo:hi])) * df
        total_signal_power += band_power

        band_noise_power = noise_psd_bin * band_bins * df
        if band_noise_power > 1e-30:
            snr_db = 10.0 * math.log10(max(band_power, 1e-300) / band_noise_power)
        elif band_power > 0.0:
            snr_db = 300.0
        else:
            snr_db = 0.0

        entry: dict[str, Any] = {
            "rank": rank_idx,
            "bin_index": int(k),
            "bin_offset": round(delta, 8),
            "bin_freq_hz": round(float(freqs[k]), 8),
            "frequency_hz": round(freq_interp, 8),
            "psd_bin": float(psd[k]),
            "psd_interpolated": float(psd_interp),
            "band_power": float(band_power),
            "snr_db": round(snr_db, 4),
        }
        if amp is not None:
            # Interpolated amplitude from parabolic log-amplitude
            a_m1 = math.log(max(float(amp[k - 1]), eps_log))
            a_0 = math.log(max(float(amp[k]), eps_log))
            a_p1 = math.log(max(float(amp[k + 1]), eps_log))
            a_interp = math.exp(a_0 - 0.25 * (a_m1 - a_p1) * delta) if denom < -1e-15 else float(amp[k])
            entry["amplitude_bin"] = float(amp[k])
            entry["amplitude_interpolated"] = float(a_interp)
        peaks_out.append(entry)

    if total_noise_power > 1e-30:
        overall_snr_db = 10.0 * math.log10(max(total_signal_power, 1e-300) / total_noise_power)
    elif total_signal_power > 0.0:
        overall_snr_db = 300.0
    else:
        overall_snr_db = 0.0

    return peaks_out, round(overall_snr_db, 4)


def _solve_fft_welch_psd(params: dict[str, Any]) -> dict[str, Any]:
    x = _as_1d_float_array(params.get("signal"), "signal", min_len=4, max_len=_MAX_SIGNAL_LEN)
    fs = _as_finite_float(params.get("fs", 1.0), "fs")
    if fs <= 0.0:
        return {"ok": False, "error": "fs must be > 0"}
    method = str(params.get("method", "both")).lower().strip()
    if method not in ("fft", "welch", "both"):
        return {"ok": False, "error": f"Invalid method '{method}'; use fft, welch, or both"}
    window_name = str(params.get("window", "hann")).lower().strip()
    detrend_mode = str(params.get("detrend", "mean")).lower().strip()
    top_k = _as_strict_int(params.get("top_k", 5), "top_k")
    if not (1 <= top_k <= 50):
        return {"ok": False, "error": "top_k must be in [1, 50]"}
    min_dist = _as_strict_int(params.get("min_peak_distance_bins", 2), "min_peak_distance_bins")
    if min_dist < 1:
        return {"ok": False, "error": "min_peak_distance_bins must be >= 1"}
    include_spectrum = bool(params.get("include_spectrum", False))

    n = x.size
    lobe_hw = 1 if window_name in ("rect", "rectangular", "boxcar", "none") else (3 if window_name == "blackman" else 2)

    out: dict[str, Any] = {
        "ok": True,
        "op": "fft_welch_psd",
        "method": method,
        "n_samples": n,
        "fs": fs,
        "window": window_name,
        "detrend": detrend_mode,
        "signal_mean": float(np.mean(x)),
        "signal_rms": float(np.sqrt(np.mean(x * x))),
    }

    if method in ("fft", "both"):
        nfft = _as_strict_int(params.get("nfft", n), "nfft")
        if nfft < n or nfft > _MAX_NFFT:
            return {"ok": False, "error": f"nfft must satisfy {n} <= nfft <= {_MAX_NFFT}"}
        xd = _detrend_1d(x, detrend_mode)
        w = _make_window(n, window_name, periodic=True)
        w_pow = float(np.dot(w, w))
        w_sum = float(np.sum(w))
        X = np.fft.rfft(xd * w, n=nfft)
        mag = np.abs(X)
        scale = np.full(mag.size, 2.0, dtype=float)
        scale[0] = 1.0
        if nfft % 2 == 0:
            scale[-1] = 1.0
        psd_fft = (scale / (fs * w_pow)) * (mag * mag)
        amp_fft = (scale / w_sum) * mag
        freqs_fft = np.fft.rfftfreq(nfft, d=1.0 / fs)
        df_fft = fs / nfft
        peaks_fft, total_snr_fft = _extract_spectral_peaks(
            freqs_fft, psd_fft, amp_fft, df_fft, top_k, min_dist, lobe_hw
        )
        fft_block: dict[str, Any] = {
            "nfft": nfft,
            "df_hz": df_fft,
            "parseval_total_power": float(np.sum(psd_fft) * df_fft),
            "time_domain_power": float(np.mean(xd * xd)),
            "total_snr_db": total_snr_fft,
            "peaks": peaks_fft,
        }
        if include_spectrum:
            fft_block["frequencies_hz"] = freqs_fft.tolist()
            fft_block["psd"] = psd_fft.tolist()
            fft_block["amplitude"] = amp_fft.tolist()
        out["fft"] = fft_block
        out["dominant_peaks"] = peaks_fft
        out["total_snr_db"] = total_snr_fft

    if method in ("welch", "both"):
        default_nperseg = min(256, n)
        nperseg = _as_strict_int(params.get("nperseg", default_nperseg), "nperseg")
        if not (4 <= nperseg <= n):
            return {"ok": False, "error": f"nperseg must be in [4, {n}], got {nperseg}"}
        default_noverlap = nperseg // 2
        noverlap = _as_strict_int(params.get("noverlap", default_noverlap), "noverlap")
        if not (0 <= noverlap < nperseg):
            return {"ok": False, "error": f"noverlap must satisfy 0 <= noverlap < nperseg ({nperseg})"}
        nfft_w = _as_strict_int(params.get("welch_nfft", nperseg), "welch_nfft")
        if nfft_w < nperseg or nfft_w > _MAX_NFFT:
            return {"ok": False, "error": f"welch_nfft must be in [{nperseg}, {_MAX_NFFT}]"}

        step = nperseg - noverlap
        starts = list(range(0, n - nperseg + 1, step))
        w = _make_window(nperseg, window_name, periodic=True)
        w_pow = float(np.dot(w, w))
        m_bins = nfft_w // 2 + 1
        scale = np.full(m_bins, 2.0, dtype=float)
        scale[0] = 1.0
        if nfft_w % 2 == 0:
            scale[-1] = 1.0

        psd_acc = np.zeros(m_bins, dtype=float)
        for st in starts:
            seg = _detrend_1d(x[st : st + nperseg], detrend_mode)
            X_seg = np.fft.rfft(seg * w, n=nfft_w)
            psd_acc += (scale / (fs * w_pow)) * (X_seg.real ** 2 + X_seg.imag ** 2)
        psd_welch = psd_acc / float(len(starts))
        freqs_w = np.fft.rfftfreq(nfft_w, d=1.0 / fs)
        df_w = fs / nfft_w
        peaks_w, total_snr_w = _extract_spectral_peaks(
            freqs_w, psd_welch, None, df_w, top_k, min_dist, lobe_hw
        )
        welch_block: dict[str, Any] = {
            "nperseg": nperseg,
            "noverlap": noverlap,
            "nfft": nfft_w,
            "n_segments": len(starts),
            "df_hz": df_w,
            "total_power": float(np.sum(psd_welch) * df_w),
            "total_snr_db": total_snr_w,
            "peaks": peaks_w,
        }
        if include_spectrum:
            welch_block["frequencies_hz"] = freqs_w.tolist()
            welch_block["psd"] = psd_welch.tolist()
        out["welch"] = welch_block
        if method == "welch":
            out["dominant_peaks"] = peaks_w
            out["total_snr_db"] = total_snr_w

    return out


def _design_windowed_sinc_fir(
    filter_type: str,
    cutoff_hz: Any,
    fs: float,
    num_taps: int,
    window_name: str,
) -> tuple[np.ndarray, list[float]]:
    ftype = filter_type.lower().strip()
    if ftype not in ("lowpass", "highpass", "bandpass", "bandstop"):
        raise ValueError(f"Unsupported filter_type '{filter_type}'; use lowpass, highpass, bandpass, or bandstop")
    if not (3 <= num_taps <= _MAX_FIR_TAPS):
        raise ValueError(f"num_taps must be in [3, {_MAX_FIR_TAPS}], got {num_taps}")
    if ftype in ("highpass", "bandstop") and num_taps % 2 == 0:
        raise ValueError(f"Type-I linear-phase {ftype} FIR requires an odd num_taps, got {num_taps}")

    nyq = 0.5 * fs
    if ftype in ("lowpass", "highpass"):
        if isinstance(cutoff_hz, (list, tuple)):
            if len(cutoff_hz) != 1:
                raise ValueError(f"{ftype} expects a single scalar cutoff_hz")
            fc = _as_finite_float(cutoff_hz[0], "cutoff_hz")
        else:
            fc = _as_finite_float(cutoff_hz, "cutoff_hz")
        if not (0.0 < fc < nyq):
            raise ValueError(f"cutoff_hz ({fc}) must lie strictly in (0, fs/2={nyq})")
        cutoffs = [fc]
    else:
        if not isinstance(cutoff_hz, (list, tuple)) or len(cutoff_hz) != 2:
            raise ValueError(f"{ftype} requires cutoff_hz=[low_hz, high_hz]")
        f1 = _as_finite_float(cutoff_hz[0], "cutoff_hz[0]")
        f2 = _as_finite_float(cutoff_hz[1], "cutoff_hz[1]")
        if not (0.0 < f1 < f2 < nyq):
            raise ValueError(f"cutoff_hz [{f1}, {f2}] must satisfy 0 < f1 < f2 < fs/2={nyq}")
        cutoffs = [f1, f2]

    w = _make_window(num_taps, window_name, periodic=False)
    alpha = 0.5 * (num_taps - 1)
    n_idx = np.arange(num_taps, dtype=float) - alpha

    if ftype == "lowpass":
        fn = cutoffs[0] / fs
        h = 2.0 * fn * np.sinc(2.0 * fn * n_idx) * w
        h = h / float(np.sum(h))
    elif ftype == "highpass":
        fn = cutoffs[0] / fs
        h_lp = 2.0 * fn * np.sinc(2.0 * fn * n_idx) * w
        h_lp = h_lp / float(np.sum(h_lp))
        h = -h_lp
        h[num_taps // 2] += 1.0
        nyq_gain = float(np.sum(h * ((-1.0) ** np.arange(num_taps))))
        if abs(nyq_gain) > 1e-12:
            h = h / nyq_gain
    elif ftype == "bandpass":
        fn1 = cutoffs[0] / fs
        fn2 = cutoffs[1] / fs
        h = (2.0 * fn2 * np.sinc(2.0 * fn2 * n_idx) - 2.0 * fn1 * np.sinc(2.0 * fn1 * n_idx)) * w
        f_mid = 0.5 * (fn1 + fn2)
        gain_mid = abs(complex(np.sum(h * np.exp(-2j * math.pi * f_mid * np.arange(num_taps)))))
        if gain_mid <= 1e-12:
            raise ValueError("Bandpass design degenerate (zero passband gain); increase num_taps")
        h = h / gain_mid
    else:  # bandstop
        fn1 = cutoffs[0] / fs
        fn2 = cutoffs[1] / fs
        h_bp = (2.0 * fn2 * np.sinc(2.0 * fn2 * n_idx) - 2.0 * fn1 * np.sinc(2.0 * fn1 * n_idx)) * w
        h = -h_bp
        h[num_taps // 2] += 1.0
        dc_gain = float(np.sum(h))
        if abs(dc_gain) > 1e-12:
            h = h / dc_gain

    return h, cutoffs


def _causal_fir_convolve(x: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Exact causal FIR filtering y[n] = sum_{k=0}^{M-1} h[k] x[n-k] for 0 <= n < len(x)."""
    n = x.size
    m = h.size
    if n * m <= 2_000_000:
        return np.convolve(x, h, mode="full")[:n]
    l_fft = 1 << (n + m - 2).bit_length()
    y = np.fft.irfft(np.fft.rfft(x, n=l_fft) * np.fft.rfft(h, n=l_fft), n=l_fft)
    return y[:n]


def _fir_filtfilt(x: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Zero-phase forward-backward FIR filtering with odd-reflection edge padding."""
    n = x.size
    m = h.size
    if n <= 1:
        return x.copy() * (float(np.sum(h)) ** 2)
    # Odd-reflection extension of length padlen on each side
    target_pad = max(3 * (m - 1), m)
    if target_pad < n:
        padlen = target_pad
        left = 2.0 * x[0] - x[padlen:0:-1]
        right = 2.0 * x[-1] - x[-2 : -padlen - 2 : -1]
    else:
        # Fallback for short signals: odd reflection up to n-1 then edge hold to reach >= m
        avail = n - 1
        left_ref = 2.0 * x[0] - x[avail:0:-1]
        right_ref = 2.0 * x[-1] - x[-2 : -avail - 2 : -1]
        extra = max(0, m - avail)
        left = np.concatenate([np.full(extra, left_ref[0], dtype=float), left_ref])
        right = np.concatenate([right_ref, np.full(extra, right_ref[-1], dtype=float)])
        padlen = left.size

    x_ext = np.concatenate([left, x, right])
    y_fwd = _causal_fir_convolve(x_ext, h)
    y_rev = _causal_fir_convolve(y_fwd[::-1], h)[::-1]
    return y_rev[padlen : padlen + n]


def _solve_fir_filter(params: dict[str, Any]) -> dict[str, Any]:
    fs = _as_finite_float(params.get("fs", 1.0), "fs")
    if fs <= 0.0:
        return {"ok": False, "error": "fs must be > 0"}
    filter_type = str(params.get("filter_type", "lowpass")).lower().strip()
    num_taps = _as_strict_int(params.get("num_taps", 101), "num_taps")
    window_name = str(params.get("window", "hamming")).lower().strip()
    if window_name not in ("hann", "hanning", "hamming", "blackman"):
        return {"ok": False, "error": f"FIR window must be hann, hamming, or blackman; got '{window_name}'"}
    zero_phase = bool(params.get("zero_phase", True))
    cutoff_raw = params.get("cutoff_hz")
    if cutoff_raw is None:
        return {"ok": False, "error": "cutoff_hz is required for fir_filter"}

    h, cutoffs = _design_windowed_sinc_fir(filter_type, cutoff_raw, fs, num_taps, window_name)

    # Evaluate frequency response on dense grid for analytical verification
    n_resp = 2048
    H = np.fft.rfft(h, n=n_resp)
    freqs_r = np.fft.rfftfreq(n_resp, d=1.0 / fs)
    mag_r = np.abs(H) ** (2.0 if zero_phase else 1.0)
    db_r = 20.0 * np.log10(np.maximum(mag_r, 1e-15))

    if filter_type == "lowpass":
        pass_freq = 0.0
        stop_mask = freqs_r >= min(0.49 * fs, cutoffs[0] + 2.0 * fs / num_taps)
    elif filter_type == "highpass":
        pass_freq = 0.5 * fs
        stop_mask = freqs_r <= max(0.01 * fs, cutoffs[0] - 2.0 * fs / num_taps)
    elif filter_type == "bandpass":
        pass_freq = 0.5 * (cutoffs[0] + cutoffs[1])
        margin = 2.0 * fs / num_taps
        stop_mask = (freqs_r <= max(0.0, cutoffs[0] - margin)) | (freqs_r >= min(0.5 * fs, cutoffs[1] + margin))
    else:
        pass_freq = 0.0
        margin = 2.0 * fs / num_taps
        stop_mask = (freqs_r >= cutoffs[0] + margin) & (freqs_r <= cutoffs[1] - margin)

    pass_idx = int(np.argmin(np.abs(freqs_r - pass_freq)))
    passband_gain_db = float(db_r[pass_idx])
    stopband_max_db = float(np.max(db_r[stop_mask])) if np.any(stop_mask) else None

    out: dict[str, Any] = {
        "ok": True,
        "op": "fir_filter",
        "filter_type": filter_type,
        "cutoff_hz": cutoffs if len(cutoffs) > 1 else cutoffs[0],
        "fs": fs,
        "num_taps": num_taps,
        "window": window_name,
        "zero_phase": zero_phase,
        "group_delay_samples": 0.0 if zero_phase else 0.5 * (num_taps - 1),
        "passband_gain_db": round(passband_gain_db, 6),
        "stopband_max_gain_db": round(stopband_max_db, 4) if stopband_max_db is not None else None,
        "taps": h.tolist(),
    }

    if params.get("signal") is not None:
        x = _as_1d_float_array(params.get("signal"), "signal", min_len=2, max_len=_MAX_SIGNAL_LEN)
        if zero_phase:
            y = _fir_filtfilt(x, h)
        else:
            y = _causal_fir_convolve(x, h)
        in_rms = float(np.sqrt(np.mean(x * x)))
        out_rms = float(np.sqrt(np.mean(y * y)))
        out["input_rms"] = in_rms
        out["output_rms"] = out_rms
        out["rms_ratio"] = out_rms / in_rms if in_rms > 0.0 else 0.0
        out["filtered_signal"] = y.tolist()
        # Quick spectral peak check of filtered signal when N >= 8
        if y.size >= 8:
            spec = _solve_fft_welch_psd({"signal": y.tolist(), "fs": fs, "method": "fft", "top_k": 3})
            if spec.get("ok"):
                out["filtered_dominant_peaks"] = spec["dominant_peaks"]

    return out


def _solve_hilbert_analytic(params: dict[str, Any]) -> dict[str, Any]:
    x = _as_1d_float_array(params.get("signal"), "signal", min_len=4, max_len=_MAX_SIGNAL_LEN)
    fs = _as_finite_float(params.get("fs", 1.0), "fs")
    if fs <= 0.0:
        return {"ok": False, "error": "fs must be > 0"}
    include_arrays = bool(params.get("include_arrays", x.size <= 4096))

    n = x.size
    X = np.fft.fft(x)
    h = np.zeros(n, dtype=float)
    if n % 2 == 0:
        h[0] = 1.0
        h[n // 2] = 1.0
        h[1 : n // 2] = 2.0
    else:
        h[0] = 1.0
        h[1 : (n + 1) // 2] = 2.0
    z = np.fft.ifft(X * h)
    envelope = np.abs(z)
    phase = np.unwrap(np.angle(z))
    inst_freq = np.diff(phase) * (fs / (2.0 * math.pi))

    # Interior statistics (trim 5% edges to avoid finite-length Hilbert boundary ringing)
    trim = min(max(1, n // 20), max(0, (inst_freq.size - 1) // 2))
    env_int = envelope[trim : n - trim] if n - 2 * trim >= 1 else envelope
    ifreq_int = inst_freq[trim : inst_freq.size - trim] if inst_freq.size - 2 * trim >= 1 else inst_freq

    out: dict[str, Any] = {
        "ok": True,
        "op": "hilbert_analytic",
        "n_samples": n,
        "fs": fs,
        "envelope_mean": float(np.mean(envelope)),
        "envelope_interior_mean": float(np.mean(env_int)),
        "envelope_min": float(np.min(envelope)),
        "envelope_max": float(np.max(envelope)),
        "instantaneous_frequency_mean_hz": float(np.mean(ifreq_int)),
        "instantaneous_frequency_median_hz": float(np.median(ifreq_int)),
        "instantaneous_frequency_std_hz": float(np.std(ifreq_int)),
        "real_part_max_error": float(np.max(np.abs(z.real - x))),
    }
    if include_arrays:
        out["envelope"] = envelope.tolist()
        out["hilbert_imag"] = z.imag.tolist()
        out["instantaneous_phase_rad"] = phase.tolist()
        out["instantaneous_frequency_hz"] = inst_freq.tolist()
    return out


def _solve_cross_correlation_lag(params: dict[str, Any]) -> dict[str, Any]:
    x = _as_1d_float_array(params.get("x", params.get("signal_x")), "x", min_len=2, max_len=_MAX_SIGNAL_LEN)
    y = _as_1d_float_array(params.get("y", params.get("signal_y")), "y", min_len=2, max_len=_MAX_SIGNAL_LEN)
    fs = _as_finite_float(params.get("fs", 1.0), "fs")
    if fs <= 0.0:
        return {"ok": False, "error": "fs must be > 0"}
    normalize = bool(params.get("normalize", True))

    nx, ny = x.size, y.size
    xc = x - float(np.mean(x)) if normalize else x.copy()
    yc = y - float(np.mean(y)) if normalize else y.copy()

    # Exact linear cross-correlation c[lag] = sum_n y[n + lag] * x[n]
    # Convention: positive lag k means y[n] aligns with x[n - k] (y delayed by +k samples).
    full_len = nx + ny - 1
    l_fft = 1 << (full_len - 1).bit_length()
    # Compute correlation(yc, xc) via FFT: conv(yc, xc[::-1])
    corr_full = np.fft.irfft(np.fft.rfft(yc, n=l_fft) * np.fft.rfft(xc[::-1], n=l_fft), n=l_fft)[:full_len]
    lags = np.arange(-(nx - 1), ny, dtype=int)

    if normalize:
        denom = math.sqrt(float(np.dot(xc, xc)) * float(np.dot(yc, yc)))
        if denom > 1e-15:
            corr_full = corr_full / denom
        else:
            corr_full = np.zeros_like(corr_full)

    if params.get("max_lag") is not None:
        max_lag = _as_strict_int(params.get("max_lag"), "max_lag")
        if max_lag < 0:
            return {"ok": False, "error": "max_lag must be >= 0"}
        mask = np.abs(lags) <= max_lag
        if not np.any(mask):
            return {"ok": False, "error": "max_lag excluded all valid lags"}
        lags_view = lags[mask]
        corr_view = corr_full[mask]
    else:
        lags_view = lags
        corr_view = corr_full

    best_idx = int(np.argmax(corr_view))
    best_lag = int(lags_view[best_idx])
    best_corr = float(corr_view[best_idx])

    # Parabolic sub-sample lag refinement
    delta = 0.0
    if 0 < best_idx < corr_view.size - 1:
        ym1 = float(corr_view[best_idx - 1])
        y0 = float(corr_view[best_idx])
        yp1 = float(corr_view[best_idx + 1])
        d_par = ym1 - 2.0 * y0 + yp1
        if d_par < -1e-15:
            delta = max(-0.5, min(0.5, 0.5 * (ym1 - yp1) / d_par))
    sub_lag = best_lag + delta

    return {
        "ok": True,
        "op": "cross_correlation_lag",
        "lag_samples": best_lag,
        "subsample_lag_samples": round(sub_lag, 8),
        "lag_seconds": round(best_lag / fs, 10),
        "subsample_lag_seconds": round(sub_lag / fs, 10),
        "peak_correlation": round(best_corr, 8),
        "zero_lag_correlation": round(float(corr_full[nx - 1]), 8) if nx - 1 < corr_full.size else 0.0,
        "normalized": normalize,
        "lag_convention": "y[n] aligns with x[n - lag_samples] (positive lag means y is delayed relative to x)",
    }


def solve_dsp_spectral_filter(params: dict[str, Any]) -> dict[str, Any]:
    op = str(params.get("op", "")).lower().strip()
    if op in ("fft_welch_psd", "fft", "welch", "psd", "spectrum"):
        if op in ("fft", "welch") and "method" not in params:
            params = {**params, "method": op}
        return _solve_fft_welch_psd(params)
    if op in ("fir_filter", "fir", "filter", "lowpass", "highpass", "bandpass", "bandstop"):
        if op in ("lowpass", "highpass", "bandpass", "bandstop") and "filter_type" not in params:
            params = {**params, "filter_type": op}
        return _solve_fir_filter(params)
    if op in ("hilbert_analytic", "hilbert", "envelope", "instantaneous_freq"):
        return _solve_hilbert_analytic(params)
    if op in ("cross_correlation_lag", "xcorr", "cross_correlation", "lag"):
        return _solve_cross_correlation_lag(params)
    return {
        "ok": False,
        "error": (
            f"Unknown dsp_spectral_filter op '{op}'; use fft_welch_psd, fir_filter, "
            "hilbert_analytic, or cross_correlation_lag"
        ),
    }


# ===========================================================================
# MODE 2: CAUSAL INFERENCE & ECONOMETRICS
# ===========================================================================
def _dag_ancestors(targets: set[str], parents: dict[str, list[str]]) -> set[str]:
    anc = set(targets)
    q = deque(targets)
    while q:
        u = q.popleft()
        for p in parents.get(u, []):
            if p not in anc:
                anc.add(p)
                q.append(p)
    return anc


def _dag_descendants(sources: set[str], children: dict[str, list[str]], include_self: bool = False) -> set[str]:
    desc: set[str] = set(sources) if include_self else set()
    q = deque(sources)
    seen = set(sources)
    while q:
        u = q.popleft()
        for c in children.get(u, []):
            if c not in seen:
                seen.add(c)
                desc.add(c)
                q.append(c)
    return desc


def _bayes_ball(
    sources: set[str],
    targets: set[str],
    cond_set: set[str],
    parents: dict[str, list[str]],
    children: dict[str, list[str]],
) -> tuple[bool, list[str] | None, list[str]]:
    """Exact Shachter (1998) Bayes-Ball d-separation with witnessing active path reconstruction.

    Returns:
      (is_d_separated, active_path_tokens_or_None, opened_colliders_on_path)
    """
    anc_z = _dag_ancestors(cond_set, parents)
    # State: (node, arrived_dir) where arrived_dir in {"start", "up" (from child), "down" (from parent)}
    q: deque[tuple[str, str]] = deque()
    visited: set[tuple[str, str]] = set()
    # parent_trace[(node, dir)] = ((prev_node, prev_dir), edge_token)
    parent_trace: dict[tuple[str, str], tuple[tuple[str, str] | None, str]] = {}

    for s in sorted(sources):
        if s in cond_set:
            continue
        st = (s, "start")
        visited.add(st)
        parent_trace[st] = (None, "")
        q.append(st)

    reached_state: tuple[str, str] | None = None

    while q:
        u, d = q.popleft()
        if u in targets and d != "start":
            reached_state = (u, d)
            break

        next_moves: list[tuple[str, str, str]] = []  # (next_node, next_dir, edge_arrow)
        if d == "start":
            for p in parents.get(u, []):
                next_moves.append((p, "up", "<-"))
            for c in children.get(u, []):
                next_moves.append((c, "down", "->"))
        elif d == "up":
            # Arrived from child (... <- u); passes through iff u NOT in Z
            if u not in cond_set:
                for p in parents.get(u, []):
                    next_moves.append((p, "up", "<-"))
                for c in children.get(u, []):
                    next_moves.append((c, "down", "->"))
        else:  # d == "down"
            # Arrived from parent (... -> u)
            if u not in cond_set:
                for c in children.get(u, []):
                    next_moves.append((c, "down", "->"))
            if u in anc_z:
                # Collider opened by conditioning on u or a descendant of u
                for p in parents.get(u, []):
                    next_moves.append((p, "up", "<-"))

        for nxt, ndir, arrow in next_moves:
            # Never immediately backtrack along the exact same undirected edge
            prev_entry = parent_trace.get((u, d))
            if prev_entry is not None and prev_entry[0] is not None and prev_entry[0][0] == nxt:
                continue
            nst = (nxt, ndir)
            if nst not in visited:
                visited.add(nst)
                parent_trace[nst] = ((u, d), arrow)
                q.append(nst)

    if reached_state is None:
        return True, None, []

    # Reconstruct witnessing active path & identify opened colliders
    rev_nodes: list[str] = []
    rev_arrows: list[str] = []
    cur: tuple[str, str] | None = reached_state
    while cur is not None:
        rev_nodes.append(cur[0])
        prev_st, arrow = parent_trace[cur]
        if prev_st is not None:
            rev_arrows.append(arrow)
        cur = prev_st
    rev_nodes.reverse()
    rev_arrows.reverse()

    tokens: list[str] = [rev_nodes[0]]
    opened_colliders: list[str] = []
    for i, arr in enumerate(rev_arrows):
        tokens.append(arr)
        tokens.append(rev_nodes[i + 1])
    for i in range(1, len(rev_nodes) - 1):
        if rev_arrows[i - 1] == "->" and rev_arrows[i] == "<-":
            opened_colliders.append(rev_nodes[i])

    return False, tokens, sorted(set(opened_colliders))


def _solve_dag_dsep_backdoor(params: dict[str, Any]) -> dict[str, Any]:
    raw_edges = params.get("edges", [])
    if not isinstance(raw_edges, list):
        return {"ok": False, "error": "edges must be a list of [u, v] pairs"}
    nodes_set: set[str] = {str(n).strip() for n in params.get("nodes", []) if str(n).strip()}
    edge_pairs: list[tuple[str, str]] = []
    for e in raw_edges:
        if not isinstance(e, (list, tuple)) or len(e) < 2:
            return {"ok": False, "error": "Every edge must be [parent, child]"}
        u, v = str(e[0]).strip(), str(e[1]).strip()
        if not u or not v:
            return {"ok": False, "error": "Edge endpoints must be non-empty strings"}
        if u == v:
            return {"ok": False, "error": f"Self-loop detected on node '{u}'; graph is not a DAG"}
        nodes_set.add(u)
        nodes_set.add(v)
        edge_pairs.append((u, v))

    if len(nodes_set) > _MAX_DAG_NODES:
        return {"ok": False, "error": f"DAG node count {len(nodes_set)} exceeds cap {_MAX_DAG_NODES}"}
    if len(nodes_set) == 0:
        return {"ok": False, "error": "DAG must have at least 1 node"}

    nodes = sorted(nodes_set)
    children: dict[str, list[str]] = {u: [] for u in nodes}
    parents: dict[str, list[str]] = {u: [] for u in nodes}
    seen_edges: set[tuple[str, str]] = set()
    for u, v in edge_pairs:
        if (u, v) not in seen_edges:
            seen_edges.add((u, v))
            children[u].append(v)
            parents[v].append(u)
    for u in nodes:
        children[u].sort()
        parents[u].sort()

    # Exact Kahn topological sort for cycle verification
    in_deg = {u: len(parents[u]) for u in nodes}
    q_topo = deque([u for u in nodes if in_deg[u] == 0])
    topo_order: list[str] = []
    while q_topo:
        u = q_topo.popleft()
        topo_order.append(u)
        for c in children[u]:
            in_deg[c] -= 1
            if in_deg[c] == 0:
                q_topo.append(c)
    if len(topo_order) != len(nodes):
        return {"ok": False, "error": "Graph contains a directed cycle; Pearl causal graph must be a DAG"}

    # Parse treatment (X), outcome (Y), conditioning_set (Z), unobserved (U)
    raw_x = params.get("treatment", params.get("x", params.get("source")))
    raw_y = params.get("outcome", params.get("y", params.get("target")))
    if raw_x is None or raw_y is None:
        return {"ok": False, "error": "Both treatment (x) and outcome (y) are required"}
    x_list = [str(v).strip() for v in raw_x] if isinstance(raw_x, (list, tuple)) else [str(raw_x).strip()]
    y_list = [str(v).strip() for v in raw_y] if isinstance(raw_y, (list, tuple)) else [str(raw_y).strip()]
    x_set = set(x_list)
    y_set = set(y_list)
    for node in x_set | y_set:
        if node not in nodes_set:
            return {"ok": False, "error": f"Node '{node}' is not in the DAG"}
    if x_set & y_set:
        return {"ok": False, "error": "treatment and outcome node sets must be disjoint"}

    raw_z = params.get("conditioning_set", params.get("z", params.get("adjust_for", [])))
    if raw_z is None:
        raw_z = []
    if not isinstance(raw_z, (list, tuple)):
        return {"ok": False, "error": "conditioning_set must be a list of node names"}
    z_set = {str(v).strip() for v in raw_z if str(v).strip()}
    for node in z_set:
        if node not in nodes_set:
            return {"ok": False, "error": f"Conditioning node '{node}' is not in the DAG"}

    raw_unobs = params.get("unobserved", params.get("latent", [])) or []
    unobs_set = {str(v).strip() for v in raw_unobs if str(v).strip()}

    # 1. General d-separation in full DAG G
    d_sep_full, active_path_full, opened_colliders_full = _bayes_ball(x_set, y_set, z_set, parents, children)

    # 2. Backdoor graph G_{\underline{X}} (delete outgoing edges from X)
    bd_children = {u: ([] if u in x_set else list(children[u])) for u in nodes}
    bd_parents = {u: [p for p in parents[u] if p not in x_set] for u in nodes}

    desc_x = _dag_descendants(x_set, children, include_self=False)
    desc_x_in_z = sorted(z_set & desc_x)
    overlap_xy_in_z = sorted(z_set & (x_set | y_set))
    unobs_in_z = sorted(z_set & unobs_set)

    d_sep_bd, active_bd_path, opened_bd_colliders = _bayes_ball(x_set, y_set, z_set, bd_parents, bd_children)
    d_sep_bd_empty, active_bd_path_empty, _ = _bayes_ball(x_set, y_set, set(), bd_parents, bd_children)

    valid_backdoor = (
        len(desc_x_in_z) == 0
        and len(overlap_xy_in_z) == 0
        and len(unobs_in_z) == 0
        and d_sep_bd
    )

    # Detect collider bias: either conditioning opens a collider on an active path in full DAG
    # or on a backdoor path (especially when empty set had no open path or opened collider exists)
    collider_bias_full = (not d_sep_full) and (len(opened_colliders_full) > 0)
    collider_bias_backdoor = (not d_sep_bd) and (len(opened_bd_colliders) > 0)

    # Structural role diagnostics for single treatment & outcome
    anc_y = _dag_ancestors(y_set, parents)
    anc_x = _dag_ancestors(x_set, parents)
    mediators = sorted((desc_x & anc_y) - x_set - y_set)
    common_ancestors = sorted((anc_x & anc_y) - x_set - y_set)
    # Colliders: nodes with >= 2 parents in G
    all_colliders = sorted([u for u in nodes if len(parents[u]) >= 2])

    # 3. Exact minimal backdoor adjustment sets
    find_bd = bool(params.get("find_backdoor_sets", True))
    max_bd_sets = _as_strict_int(params.get("max_backdoor_sets", 20), "max_backdoor_sets")
    minimal_bd_sets: list[list[str]] = []
    search_exhaustive = True

    if find_bd:
        # Theorem (Textor & Liskiewicz): every minimal backdoor set is a subset of
        # Anc_{G_{\underline{X}}}(X U Y) \ (X U Y U Desc_G(X) U Unobserved)
        anc_xy_bd = _dag_ancestors(x_set | y_set, bd_parents)
        candidates = sorted(anc_xy_bd - x_set - y_set - desc_x - unobs_set)

        if d_sep_bd_empty:
            minimal_bd_sets.append([])
        elif len(candidates) <= _MAX_EXHAUSTIVE_BACKDOOR_CANDIDATES:
            checks = 0
            found_frozens: list[frozenset[str]] = []
            for k in range(1, len(candidates) + 1):
                if len(found_frozens) >= max_bd_sets or checks >= _MAX_BACKDOOR_SUBSET_CHECKS:
                    search_exhaustive = False
                    break
                for comb in itertools.combinations(candidates, k):
                    if checks >= _MAX_BACKDOOR_SUBSET_CHECKS:
                        search_exhaustive = False
                        break
                    cset = frozenset(comb)
                    if any(prev.issubset(cset) for prev in found_frozens):
                        continue
                    checks += 1
                    ok_bd, _, _ = _bayes_ball(x_set, y_set, set(cset), bd_parents, bd_children)
                    if ok_bd:
                        found_frozens.append(cset)
                        minimal_bd_sets.append(sorted(cset))
                        if len(found_frozens) >= max_bd_sets:
                            break
        else:
            # Polynomial-time exact minimal backdoor reduction starting from canonical valid set
            search_exhaustive = False
            ok_all, _, _ = _bayes_ball(x_set, y_set, set(candidates), bd_parents, bd_children)
            if ok_all:
                cur = list(candidates)
                for node in list(cur):
                    trial = [v for v in cur if v != node]
                    ok_t, _, _ = _bayes_ball(x_set, y_set, set(trial), bd_parents, bd_children)
                    if ok_t:
                        cur = trial
                minimal_bd_sets.append(sorted(cur))

    reasons_invalid: list[str] = []
    if overlap_xy_in_z:
        reasons_invalid.append(f"conditioning_set overlaps treatment/outcome: {overlap_xy_in_z}")
    if desc_x_in_z:
        reasons_invalid.append(f"conditioning_set includes descendants of treatment (mediator/post-treatment bias): {desc_x_in_z}")
    if unobs_in_z:
        reasons_invalid.append(f"conditioning_set includes unobserved nodes: {unobs_in_z}")
    if not d_sep_bd:
        path_str = " ".join(active_bd_path) if active_bd_path else "open backdoor path"
        if collider_bias_backdoor:
            reasons_invalid.append(f"collider bias opens backdoor path ({path_str}) via collider(s) {opened_bd_colliders}")
        else:
            reasons_invalid.append(f"unblocked backdoor path remains open: {path_str}")

    return {
        "ok": True,
        "op": "dag_dsep_backdoor",
        "is_dag": True,
        "topological_order": topo_order,
        "treatment": x_list[0] if len(x_list) == 1 else x_list,
        "outcome": y_list[0] if len(y_list) == 1 else y_list,
        "conditioning_set": sorted(z_set),
        "d_separated": d_sep_full,
        "active_path": " ".join(active_path_full) if active_path_full else None,
        "opened_colliders": opened_colliders_full,
        "collider_bias_detected": collider_bias_full or collider_bias_backdoor,
        "valid_backdoor_set": valid_backdoor,
        "backdoor_d_separated": d_sep_bd,
        "open_backdoor_path": " ".join(active_bd_path) if active_bd_path else None,
        "opened_backdoor_colliders": opened_bd_colliders,
        "invalid_reasons": reasons_invalid,
        "identifiable_by_backdoor": len(minimal_bd_sets) > 0,
        "minimal_backdoor_sets": minimal_bd_sets,
        "minimal_backdoor_search_exhaustive": search_exhaustive,
        "structural_roles": {
            "common_ancestors_confounders": common_ancestors,
            "mediators": mediators,
            "descendants_of_treatment": sorted(desc_x),
            "colliders": all_colliders,
        },
    }


def _solve_did(params: dict[str, Any]) -> dict[str, Any]:
    y = _as_1d_float_array(params.get("y"), "y", min_len=4, max_len=_MAX_SAMPLE_ROWS)
    treated = _as_binary_array(params.get("treated", params.get("treat", params.get("group"))), "treated")
    post = _as_binary_array(params.get("post", params.get("time", params.get("period"))), "post")
    alpha = _as_finite_float(params.get("alpha", 0.05), "alpha")
    if not (0.0 < alpha < 1.0):
        return {"ok": False, "error": "alpha must be strictly in (0, 1)"}

    n = y.size
    if treated.size != n or post.size != n:
        return {"ok": False, "error": "y, treated, and post must have the same length"}

    interaction = treated * post
    cols = [np.ones(n, dtype=float), treated, post, interaction]
    col_names = ["intercept", "treated", "post", "treated_x_post"]

    raw_cov = params.get("covariates", params.get("X"))
    if raw_cov is not None:
        cov = _as_2d_float_array(raw_cov, "covariates", max_rows=_MAX_SAMPLE_ROWS, max_cols=_MAX_FEATURES, allow_1d_as_col=True)
        if cov.shape[0] != n:
            return {"ok": False, "error": f"covariates row count {cov.shape[0]} != {n}"}
        for j in range(cov.shape[1]):
            cols.append(cov[:, j])
            col_names.append(f"x_{j}")

    X = np.column_stack(cols)
    k = X.shape[1]
    if n <= k:
        return {"ok": False, "error": f"Insufficient degrees of freedom: n={n} <= k={k}"}

    # Check all 4 DiD cells are populated
    m00 = (treated == 0.0) & (post == 0.0)
    m01 = (treated == 0.0) & (post == 1.0)
    m10 = (treated == 1.0) & (post == 0.0)
    m11 = (treated == 1.0) & (post == 1.0)
    if not (np.any(m00) and np.any(m01) and np.any(m10) and np.any(m11)):
        return {"ok": False, "error": "All four (treated x post) cells must have at least one observation"}

    rank = int(np.linalg.matrix_rank(X))
    if rank < k:
        return {"ok": False, "error": f"Design matrix is rank-deficient (rank={rank} < k={k})"}

    XtX = X.T @ X
    beta = np.linalg.solve(XtX, X.T @ y)
    resid = y - X @ beta
    df = n - k

    # HC1 robust variance-covariance matrix: (n / (n - k)) * (X'X)^-1 (X' diag(e^2) X) (X'X)^-1
    XtX_inv = np.linalg.inv(XtX)
    meat = (X * (resid * resid)[:, None]).T @ X
    vcov_hc1 = (float(n) / float(df)) * (XtX_inv @ meat @ XtX_inv)
    se_hc1 = np.sqrt(np.maximum(np.diag(vcov_hc1), 0.0))

    sigma2_ols = float(np.dot(resid, resid)) / float(df)
    se_ols = np.sqrt(np.maximum(sigma2_ols * np.diag(XtX_inv), 0.0))

    tau = float(beta[3])
    tau_se = float(se_hc1[3])
    t_crit = _t_ppf(1.0 - 0.5 * alpha, float(df))
    z_crit = _norm_ppf(1.0 - 0.5 * alpha)

    if tau_se > 1e-15:
        t_stat = tau / tau_se
        p_val_t = _t_sf_two_sided(t_stat, float(df))
        p_val_norm = _norm_sf_two_sided(t_stat)
    else:
        t_stat = 0.0 if abs(tau) <= 1e-15 else (1e12 if tau > 0.0 else -1e12)
        p_val_t = 1.0 if abs(tau) <= 1e-15 else 0.0
        p_val_norm = p_val_t

    ci_t = [tau - t_crit * tau_se, tau + t_crit * tau_se]
    ci_norm = [tau - z_crit * tau_se, tau + z_crit * tau_se]

    y00 = float(np.mean(y[m00]))
    y01 = float(np.mean(y[m01]))
    y10 = float(np.mean(y[m10]))
    y11 = float(np.mean(y[m11]))
    raw_did = (y11 - y10) - (y01 - y00)

    sst = float(np.sum((y - float(np.mean(y))) ** 2))
    sse = float(np.dot(resid, resid))
    r2 = 1.0 - sse / sst if sst > 1e-15 else 1.0

    return {
        "ok": True,
        "op": "did",
        "n_obs": n,
        "df": df,
        "alpha": alpha,
        "tau_did": tau,
        "se_hc1": tau_se,
        "se_ols": float(se_ols[3]),
        "t_stat_hc1": t_stat,
        "p_value_t": p_val_t,
        "p_value_normal": p_val_norm,
        "ci_95_t": ci_t if abs(alpha - 0.05) < 1e-12 else ci_t,
        "ci_t": ci_t,
        "ci_normal": ci_norm,
        "r_squared": r2,
        "coefficients": {col_names[i]: float(beta[i]) for i in range(k)},
        "coefficients_se_hc1": {col_names[i]: float(se_hc1[i]) for i in range(k)},
        "cell_means": {
            "control_pre": y00,
            "control_post": y01,
            "treated_pre": y10,
            "treated_post": y11,
            "diff_control": y01 - y00,
            "diff_treated": y11 - y10,
            "raw_did_2x2": raw_did,
            "cell_counts": {
                "control_pre": int(np.sum(m00)),
                "control_post": int(np.sum(m01)),
                "treated_pre": int(np.sum(m10)),
                "treated_post": int(np.sum(m11)),
            },
        },
    }


def _solve_iv_2sls(params: dict[str, Any]) -> dict[str, Any]:
    y = _as_1d_float_array(params.get("y"), "y", min_len=4, max_len=_MAX_SAMPLE_ROWS)
    raw_endog = params.get("endog", params.get("x_endog", params.get("d")))
    raw_instr = params.get("instruments", params.get("z", params.get("Z")))
    if raw_endog is None or raw_instr is None:
        return {"ok": False, "error": "y, endog, and instruments are required for iv_2sls"}

    D = _as_2d_float_array(raw_endog, "endog", max_rows=_MAX_SAMPLE_ROWS, max_cols=_MAX_FEATURES, allow_1d_as_col=True)
    Z_excl = _as_2d_float_array(raw_instr, "instruments", max_rows=_MAX_SAMPLE_ROWS, max_cols=_MAX_FEATURES, allow_1d_as_col=True)
    n = y.size
    if D.shape[0] != n or Z_excl.shape[0] != n:
        return {"ok": False, "error": "y, endog, and instruments must have equal row counts"}

    m_endog = D.shape[1]
    l_excl = Z_excl.shape[1]
    if l_excl < m_endog:
        return {"ok": False, "error": f"Underidentified: {l_excl} excluded instrument(s) < {m_endog} endogenous regressor(s)"}

    add_intercept = bool(params.get("add_intercept", True))
    alpha = _as_finite_float(params.get("alpha", 0.05), "alpha")
    if not (0.0 < alpha < 1.0):
        return {"ok": False, "error": "alpha must be strictly in (0, 1)"}

    w_cols: list[np.ndarray] = []
    w_names: list[str] = []
    if add_intercept:
        w_cols.append(np.ones(n, dtype=float))
        w_names.append("intercept")
    raw_exog = params.get("exog", params.get("controls", params.get("W")))
    if raw_exog is not None:
        W_raw = _as_2d_float_array(raw_exog, "exog", max_rows=_MAX_SAMPLE_ROWS, max_cols=_MAX_FEATURES, allow_1d_as_col=True)
        if W_raw.shape[0] != n:
            return {"ok": False, "error": f"exog row count {W_raw.shape[0]} != {n}"}
        for j in range(W_raw.shape[1]):
            w_cols.append(W_raw[:, j])
            w_names.append(f"exog_{j}")

    W = np.column_stack(w_cols) if w_cols else np.empty((n, 0), dtype=float)
    p_w = W.shape[1]

    X = np.hstack([D, W]) if p_w > 0 else D.copy()
    Z = np.hstack([Z_excl, W]) if p_w > 0 else Z_excl.copy()
    k = X.shape[1]
    r = Z.shape[1]
    if n <= r or n <= k:
        return {"ok": False, "error": f"Insufficient observations n={n} for r={r} instruments and k={k} regressors"}

    if int(np.linalg.matrix_rank(Z)) < r:
        return {"ok": False, "error": "Instrument matrix Z=[instruments, exog] is rank-deficient"}
    if int(np.linalg.matrix_rank(X)) < k:
        return {"ok": False, "error": "Regressor matrix X=[endog, exog] is rank-deficient"}

    # Stage 1 via thin QR projection P_Z = Q_Z Q_Z^T
    Q_z, _ = np.linalg.qr(Z, mode="reduced")
    D_hat = Q_z @ (Q_z.T @ D)
    X_hat = np.hstack([D_hat, W]) if p_w > 0 else D_hat.copy()

    if int(np.linalg.matrix_rank(X_hat)) < k:
        return {"ok": False, "error": "Projected second-stage matrix X_hat is rank-deficient (instruments orthogonal to endog)"}

    # First-stage F-statistics (excluded instruments test for each endogenous regressor)
    Q_w, _ = np.linalg.qr(W, mode="reduced") if p_w > 0 else (np.empty((n, 0)), None)
    first_stage_stats: list[dict[str, Any]] = []
    df_fs_num = l_excl
    df_fs_den = n - r
    ZtZ_inv = np.linalg.inv(Z.T @ Z)

    for j in range(m_endog):
        dj = D[:, j]
        dj_hat = D_hat[:, j]
        e_u = dj - dj_hat
        rss_u = float(np.dot(e_u, e_u))
        dj_r = Q_w @ (Q_w.T @ dj) if p_w > 0 else np.zeros(n, dtype=float)
        e_r = dj - dj_r
        rss_r = float(np.dot(e_r, e_r))
        if rss_u <= 1e-20:
            f_hom = 1e12 if rss_r > 1e-20 else 0.0
        else:
            f_hom = ((rss_r - rss_u) / float(df_fs_num)) / (rss_u / float(df_fs_den))
        f_hom = max(0.0, f_hom)
        partial_r2 = (rss_r - rss_u) / rss_r if rss_r > 1e-20 else 0.0

        # Heteroskedasticity-robust Wald F-stat on excluded instruments
        pi_hat = ZtZ_inv @ (Z.T @ dj)
        meat_fs = (Z * (e_u * e_u)[:, None]).T @ Z
        vcov_pi = (float(n) / float(df_fs_den)) * (ZtZ_inv @ meat_fs @ ZtZ_inv)
        pi_excl = pi_hat[:l_excl]
        v_excl = vcov_pi[:l_excl, :l_excl]
        try:
            f_rob = float(pi_excl @ np.linalg.solve(v_excl, pi_excl)) / float(l_excl)
            f_rob = max(0.0, f_rob)
        except np.linalg.LinAlgError:
            f_rob = f_hom

        first_stage_stats.append({
            "endog_index": j,
            "f_stat": f_hom,
            "f_stat_robust_hc1": f_rob,
            "p_value": _f_sf(f_hom, float(df_fs_num), float(df_fs_den)),
            "partial_r_squared": partial_r2,
            "weak_instrument": f_hom < 10.0,
        })

    # Stage 2: beta_2sls = (X_hat' X_hat)^-1 X_hat' y
    XhXh = X_hat.T @ X_hat
    XhXh_inv = np.linalg.inv(XhXh)
    beta_2sls = XhXh_inv @ (X_hat.T @ y)

    # CRITICAL: structural residuals use ACTUAL X, NOT X_hat!
    u_struct = y - X @ beta_2sls
    df2 = n - k

    # Exact HC1 robust variance-covariance for 2SLS
    meat_2sls = (X_hat * (u_struct * u_struct)[:, None]).T @ X_hat
    vcov_hc1 = (float(n) / float(df2)) * (XhXh_inv @ meat_2sls @ XhXh_inv)
    se_hc1 = np.sqrt(np.maximum(np.diag(vcov_hc1), 0.0))

    sigma2_2sls = float(np.dot(u_struct, u_struct)) / float(df2)
    se_hom = np.sqrt(np.maximum(sigma2_2sls * np.diag(XhXh_inv), 0.0))

    # Naive OLS comparison on y ~ X
    beta_ols = np.linalg.solve(X.T @ X, X.T @ y)

    # Sargan overidentification test when l_excl > m_endog
    overid_df = l_excl - m_endog
    sargan_stat: float | None = None
    sargan_p: float | None = None
    if overid_df > 0:
        u_proj = Q_z @ (Q_z.T @ u_struct)
        u_ss = float(np.dot(u_struct, u_struct))
        if u_ss > 1e-20:
            sargan_stat = float(n) * (float(np.dot(u_proj, u_proj)) / u_ss)
            sargan_p = _chi2_sf(sargan_stat, float(overid_df))

    col_names = [f"endog_{j}" for j in range(m_endog)] + w_names
    z_crit = _norm_ppf(1.0 - 0.5 * alpha)
    t_crit = _t_ppf(1.0 - 0.5 * alpha, float(df2))

    endog_results: list[dict[str, Any]] = []
    for j in range(m_endog):
        b = float(beta_2sls[j])
        se = float(se_hc1[j])
        t_val = b / se if se > 1e-15 else (0.0 if abs(b) <= 1e-15 else 1e12 * (1.0 if b > 0 else -1.0))
        endog_results.append({
            "name": col_names[j],
            "beta_2sls": b,
            "beta_ols_naive": float(beta_ols[j]),
            "se_hc1": se,
            "se_homoskedastic": float(se_hom[j]),
            "t_stat_hc1": t_val,
            "p_value_t": _t_sf_two_sided(t_val, float(df2)) if se > 1e-15 else (1.0 if abs(b) <= 1e-15 else 0.0),
            "p_value_normal": _norm_sf_two_sided(t_val) if se > 1e-15 else (1.0 if abs(b) <= 1e-15 else 0.0),
            "ci_t": [b - t_crit * se, b + t_crit * se],
            "ci_normal": [b - z_crit * se, b + z_crit * se],
        })

    out: dict[str, Any] = {
        "ok": True,
        "op": "iv_2sls",
        "n_obs": n,
        "df": df2,
        "n_endog": m_endog,
        "n_excluded_instruments": l_excl,
        "overid_df": overid_df,
        "first_stage": first_stage_stats,
        "first_stage_f": first_stage_stats[0]["f_stat"],
        "first_stage_f_robust": first_stage_stats[0]["f_stat_robust_hc1"],
        "weak_instrument_warning": any(fs["weak_instrument"] for fs in first_stage_stats),
        "endog_estimates": endog_results,
        "coefficients_2sls": {col_names[i]: float(beta_2sls[i]) for i in range(k)},
        "se_hc1": {col_names[i]: float(se_hc1[i]) for i in range(k)},
        "coefficients_ols_naive": {col_names[i]: float(beta_ols[i]) for i in range(k)},
        "sargan_j_stat": sargan_stat,
        "sargan_j_p_value": sargan_p,
    }
    if m_endog == 1:
        out["beta_2sls"] = endog_results[0]["beta_2sls"]
        out["beta_ols_naive"] = endog_results[0]["beta_ols_naive"]
        out["beta_se_hc1"] = endog_results[0]["se_hc1"]
        out["beta_ci_t"] = endog_results[0]["ci_t"]
    return out


def _sigmoid_safe(z: np.ndarray) -> np.ndarray:
    z_clip = np.clip(z, -500.0, 500.0)
    return np.where(z_clip >= 0.0, 1.0 / (1.0 + np.exp(-z_clip)), np.exp(z_clip) / (1.0 + np.exp(z_clip)))


def _fit_logistic_irls(X: np.ndarray, t: np.ndarray, l2_reg: float = 1e-4, max_iter: int = _MAX_IRLS_ITERS) -> tuple[np.ndarray, np.ndarray, bool, int]:
    """Pure-NumPy Newton-IRLS logistic regression with Armijo backtracking line search."""
    n, p = X.shape
    # Standardize non-constant columns internally for rock-solid conditioning
    mu = np.mean(X, axis=0)
    sd = np.std(X, axis=0)
    sd_safe = np.where(sd > 1e-12, sd, 1.0)
    Xs = (X - mu) / sd_safe
    Xd = np.column_stack([np.ones(n, dtype=float), Xs])
    d = p + 1

    theta = np.zeros(d, dtype=float)
    p_bar = float(np.clip(np.mean(t), 1e-6, 1.0 - 1e-6))
    theta[0] = math.log(p_bar / (1.0 - p_bar))

    pen_diag = np.full(d, l2_reg, dtype=float)
    pen_diag[0] = 0.0

    def obj(th: np.ndarray) -> float:
        eta = Xd @ th
        # Stable log(1 + exp(eta)) - t * eta
        loss = float(np.sum(np.logaddexp(0.0, eta) - t * eta))
        return loss + 0.5 * float(np.sum(pen_diag * th * th))

    converged = False
    cur_obj = obj(theta)
    iters = 0
    for it in range(1, max_iter + 1):
        iters = it
        eta = Xd @ theta
        prob = _sigmoid_safe(eta)
        w = np.maximum(prob * (1.0 - prob), 1e-12)
        grad = Xd.T @ (prob - t) + pen_diag * theta
        H = (Xd * w[:, None]).T @ Xd + np.diag(pen_diag)
        H[0, 0] += 1e-12
        try:
            step = -np.linalg.solve(H, grad)
        except np.linalg.LinAlgError:
            step = -np.linalg.lstsq(H + 1e-6 * np.eye(d), grad, rcond=None)[0]

        g_dot_s = float(np.dot(grad, step))
        if g_dot_s >= 0.0:
            step = -grad
            g_dot_s = float(np.dot(grad, step))

        step_size = 1.0
        for _ in range(25):
            cand = theta + step_size * step
            cand_obj = obj(cand)
            if cand_obj <= cur_obj + 1e-4 * step_size * g_dot_s + 1e-12:
                theta = cand
                cur_obj = cand_obj
                break
            step_size *= 0.5
        else:
            theta = theta + step_size * step
            cur_obj = obj(theta)

        if float(np.max(np.abs(step_size * step))) < 1e-9:
            converged = True
            break

    final_prob = _sigmoid_safe(Xd @ theta)
    # Map coefficients back to original X scale
    coef_orig = theta[1:] / sd_safe
    intercept_orig = float(theta[0] - np.dot(coef_orig, mu))
    beta_orig = np.concatenate([[intercept_orig], coef_orig])
    return beta_orig, final_prob, converged, iters


def _fit_ridge_ols(X: np.ndarray, y: np.ndarray, l2_reg: float = 1e-8) -> np.ndarray:
    """Stable OLS with tiny ridge fallback (unpenalized intercept) for AIPW outcome regressions."""
    n, p = X.shape
    Xd = np.column_stack([np.ones(n, dtype=float), X])
    XtX = Xd.T @ Xd
    pen = np.full(p + 1, l2_reg, dtype=float)
    pen[0] = 0.0
    try:
        return np.linalg.solve(XtX + np.diag(pen), Xd.T @ y)
    except np.linalg.LinAlgError:
        return np.linalg.lstsq(Xd, y, rcond=None)[0]


def _solve_ipw_aipw_ate(params: dict[str, Any]) -> dict[str, Any]:
    y = _as_1d_float_array(params.get("y"), "y", min_len=6, max_len=_MAX_SAMPLE_ROWS)
    t = _as_binary_array(params.get("treated", params.get("treatment", params.get("t"))), "treated")
    raw_x = params.get("X", params.get("covariates"))
    if raw_x is None:
        return {"ok": False, "error": "X (covariates) is required for ipw_aipw_ate"}
    X = _as_2d_float_array(raw_x, "X", max_rows=_MAX_SAMPLE_ROWS, max_cols=_MAX_FEATURES, allow_1d_as_col=True)
    n = y.size
    if t.size != n or X.shape[0] != n:
        return {"ok": False, "error": "y, treated, and X must have identical row counts"}

    n1 = int(np.sum(t == 1.0))
    n0 = int(np.sum(t == 0.0))
    if n1 < 2 or n0 < 2:
        return {"ok": False, "error": "Both treated and control groups need at least 2 observations"}

    l2_reg = _as_finite_float(params.get("l2_reg", 1e-4), "l2_reg")
    if l2_reg < 0.0:
        return {"ok": False, "error": "l2_reg must be >= 0"}
    trim_eps = _as_finite_float(params.get("trim_eps", params.get("propensity_clip", 1e-3)), "trim_eps")
    if not (0.0 < trim_eps < 0.25):
        return {"ok": False, "error": "trim_eps must be in (0, 0.25)"}
    alpha = _as_finite_float(params.get("alpha", 0.05), "alpha")
    if not (0.0 < alpha < 1.0):
        return {"ok": False, "error": "alpha must be in (0, 1)"}

    # 1. Propensity score via Newton-IRLS
    ps_beta, e_raw, ps_conv, ps_iters = _fit_logistic_irls(X, t, l2_reg=l2_reg)
    n_trimmed = int(np.sum((e_raw < trim_eps) | (e_raw > 1.0 - trim_eps)))
    e_hat = np.clip(e_raw, trim_eps, 1.0 - trim_eps)

    # 2. Naive difference in means
    ate_naive = float(np.mean(y[t == 1.0]) - np.mean(y[t == 0.0]))

    # 3. IPW (Horvitz-Thompson and Hajek normalized)
    w1 = t / e_hat
    w0 = (1.0 - t) / (1.0 - e_hat)
    psi_ht = w1 * y - w0 * y
    ate_ipw_ht = float(np.mean(psi_ht))
    se_ipw_ht = float(np.std(psi_ht, ddof=1) / math.sqrt(n))

    mu1_hajek = float(np.sum(w1 * y) / np.sum(w1))
    mu0_hajek = float(np.sum(w0 * y) / np.sum(w0))
    ate_ipw_hajek = mu1_hajek - mu0_hajek
    # Hajek influence function
    psi_hajek = (w1 * (y - mu1_hajek)) / (float(np.sum(w1)) / n) - (w0 * (y - mu0_hajek)) / (float(np.sum(w0)) / n)
    se_ipw_hajek = float(np.std(psi_hajek, ddof=1) / math.sqrt(n))

    # 4. Doubly-Robust AIPW
    b1 = _fit_ridge_ols(X[t == 1.0], y[t == 1.0])
    b0 = _fit_ridge_ols(X[t == 0.0], y[t == 0.0])
    Xd = np.column_stack([np.ones(n, dtype=float), X])
    mu1_hat = Xd @ b1
    mu0_hat = Xd @ b0
    ate_outcome_reg = float(np.mean(mu1_hat - mu0_hat))

    psi_aipw = (mu1_hat - mu0_hat) + w1 * (y - mu1_hat) - w0 * (y - mu0_hat)
    ate_aipw = float(np.mean(psi_aipw))
    se_aipw = float(np.std(psi_aipw, ddof=1) / math.sqrt(n))

    z_crit = _norm_ppf(1.0 - 0.5 * alpha)
    z_aipw = ate_aipw / se_aipw if se_aipw > 1e-15 else 0.0
    p_aipw = _norm_sf_two_sided(z_aipw) if se_aipw > 1e-15 else (1.0 if abs(ate_aipw) <= 1e-15 else 0.0)

    # Covariate balance: standardized mean difference before vs after IPW
    smd_before: list[float] = []
    smd_after: list[float] = []
    for j in range(X.shape[1]):
        xj = X[:, j]
        m1_raw, m0_raw = float(np.mean(xj[t == 1.0])), float(np.mean(xj[t == 0.0]))
        v_pool = 0.5 * (float(np.var(xj[t == 1.0], ddof=1)) + float(np.var(xj[t == 0.0], ddof=1)))
        denom = math.sqrt(v_pool) if v_pool > 1e-15 else 1.0
        smd_before.append(round((m1_raw - m0_raw) / denom, 6))
        m1_w = float(np.sum(w1 * xj) / np.sum(w1))
        m0_w = float(np.sum(w0 * xj) / np.sum(w0))
        smd_after.append(round((m1_w - m0_w) / denom, 6))

    return {
        "ok": True,
        "op": "ipw_aipw_ate",
        "n_obs": n,
        "n_treated": n1,
        "n_control": n0,
        "ate_naive": ate_naive,
        "ate_outcome_regression": ate_outcome_reg,
        "ate_ipw": ate_ipw_hajek,
        "se_ipw": se_ipw_hajek,
        "ci_ipw": [ate_ipw_hajek - z_crit * se_ipw_hajek, ate_ipw_hajek + z_crit * se_ipw_hajek],
        "ate_ipw_ht": ate_ipw_ht,
        "se_ipw_ht": se_ipw_ht,
        "ate_aipw": ate_aipw,
        "se_aipw": se_aipw,
        "z_stat_aipw": z_aipw,
        "p_value_aipw": p_aipw,
        "ci_aipw": [ate_aipw - z_crit * se_aipw, ate_aipw + z_crit * se_aipw],
        "propensity_diagnostics": {
            "converged": ps_conv,
            "irls_iterations": ps_iters,
            "min_propensity": float(np.min(e_raw)),
            "max_propensity": float(np.max(e_raw)),
            "n_trimmed": n_trimmed,
            "trim_eps": trim_eps,
            "logistic_coefficients": ps_beta.tolist(),
        },
        "covariate_balance": {
            "smd_before_weighting": smd_before,
            "smd_after_ipw": smd_after,
            "max_abs_smd_before": max(abs(v) for v in smd_before),
            "max_abs_smd_after": max(abs(v) for v in smd_after),
        },
    }


def solve_causal_inference_econometrics(params: dict[str, Any]) -> dict[str, Any]:
    op = str(params.get("op", "")).lower().strip()
    if op in ("dag_dsep_backdoor", "dag", "d_separation", "dsep", "backdoor", "bayes_ball", "pearl_dag"):
        return _solve_dag_dsep_backdoor(params)
    if op in ("did", "diff_in_diff", "difference_in_differences"):
        return _solve_did(params)
    if op in ("iv_2sls", "2sls", "iv", "instrumental_variables"):
        return _solve_iv_2sls(params)
    if op in ("ipw_aipw_ate", "ipw", "aipw", "ate", "propensity_score"):
        return _solve_ipw_aipw_ate(params)
    return {
        "ok": False,
        "error": (
            f"Unknown causal_inference_econometrics op '{op}'; use dag_dsep_backdoor, "
            "did, iv_2sls, or ipw_aipw_ate"
        ),
    }


# ===========================================================================
# MODE 3: KALMAN FILTER + RTS SMOOTHER, AR(p) YULE-WALKER & CHANGEPOINTS
# ===========================================================================
def _solve_kalman_rts(params: dict[str, Any]) -> dict[str, Any]:
    raw_obs = params.get("observations", params.get("y", params.get("z")))
    if not isinstance(raw_obs, list) or len(raw_obs) == 0:
        return {"ok": False, "error": "observations must be a non-empty list"}
    if len(raw_obs) > _MAX_KALMAN_STEPS:
        return {"ok": False, "error": f"observations length {len(raw_obs)} exceeds cap {_MAX_KALMAN_STEPS}"}

    F = _as_2d_float_array(params.get("F"), "F", max_rows=_MAX_STATE_DIM, max_cols=_MAX_STATE_DIM)
    if F.shape[0] != F.shape[1]:
        return {"ok": False, "error": f"F must be square, got {F.shape}"}
    d = F.shape[0]

    H = _as_2d_float_array(params.get("H"), "H", max_rows=_MAX_OBS_DIM, max_cols=_MAX_STATE_DIM)
    if H.shape[1] != d:
        return {"ok": False, "error": f"H shape {H.shape} incompatible with state dim {d}"}
    m = H.shape[0]

    Q = _as_2d_float_array(params.get("Q"), "Q", max_rows=_MAX_STATE_DIM, max_cols=_MAX_STATE_DIM)
    if Q.shape != (d, d):
        return {"ok": False, "error": f"Q shape {Q.shape} must be ({d}, {d})"}
    Q = 0.5 * (Q + Q.T)

    R = _as_2d_float_array(params.get("R"), "R", max_rows=_MAX_OBS_DIM, max_cols=_MAX_OBS_DIM)
    if R.shape != (m, m):
        return {"ok": False, "error": f"R shape {R.shape} must be ({m}, {m})"}
    R = 0.5 * (R + R.T)

    x0 = _as_1d_float_array(params.get("x0"), "x0", min_len=d, max_len=d)
    P0 = _as_2d_float_array(params.get("P0"), "P0", max_rows=_MAX_STATE_DIM, max_cols=_MAX_STATE_DIM)
    if P0.shape != (d, d):
        return {"ok": False, "error": f"P0 shape {P0.shape} must be ({d}, {d})"}
    P0 = 0.5 * (P0 + P0.T)

    # Validate PSD/PD of Q, R, P0
    if float(np.min(np.linalg.eigvalsh(Q))) < -1e-10:
        return {"ok": False, "error": "Process noise covariance Q must be positive semi-definite"}
    if float(np.min(np.linalg.eigvalsh(P0))) < -1e-10:
        return {"ok": False, "error": "Initial covariance P0 must be positive semi-definite"}
    if float(np.min(np.linalg.eigvalsh(R))) <= 0.0:
        return {"ok": False, "error": "Measurement noise covariance R must be strictly positive definite"}

    predict_first = bool(params.get("predict_first", False))
    anom_thresh = _as_finite_float(
        params.get("anomaly_threshold_sigma", params.get("mahalanobis_threshold", 3.5)),
        "anomaly_threshold_sigma",
    )
    if anom_thresh <= 0.0:
        return {"ok": False, "error": "anomaly_threshold_sigma must be > 0"}

    T = len(raw_obs)
    include_covs = bool(params.get("include_covariances", T <= 1000))

    # Optional control inputs B, u
    B_mat: np.ndarray | None = None
    u_seq: np.ndarray | None = None
    if params.get("B") is not None and params.get("u") is not None:
        B_mat = _as_2d_float_array(params.get("B"), "B", max_rows=_MAX_STATE_DIM, max_cols=_MAX_STATE_DIM)
        if B_mat.shape[0] != d:
            return {"ok": False, "error": f"B row count {B_mat.shape[0]} != state dim {d}"}
        u_seq = _as_2d_float_array(params.get("u"), "u", max_rows=_MAX_KALMAN_STEPS, max_cols=_MAX_STATE_DIM, allow_1d_as_col=True)
        if u_seq.shape != (T, B_mat.shape[1]):
            return {"ok": False, "error": f"u shape {u_seq.shape} must be ({T}, {B_mat.shape[1]})"}

    # Parse observations (allowing None for missing steps)
    obs_parsed: list[np.ndarray | None] = []
    for t_idx, item in enumerate(raw_obs):
        if item is None:
            obs_parsed.append(None)
        elif isinstance(item, (int, float, np.integer, np.floating)) and not isinstance(item, bool):
            if m != 1:
                return {"ok": False, "error": f"Scalar observation at t={t_idx} incompatible with obs_dim={m}"}
            fv = float(item)
            if not math.isfinite(fv):
                return {"ok": False, "error": f"Non-finite observation at t={t_idx}"}
            obs_parsed.append(np.array([fv], dtype=float))
        elif isinstance(item, (list, tuple, np.ndarray)):
            vec = _as_1d_float_array(item, f"observations[{t_idx}]", min_len=m, max_len=m)
            obs_parsed.append(vec)
        else:
            return {"ok": False, "error": f"Invalid observation type at t={t_idx}"}

    x_pred = np.zeros((T, d), dtype=float)
    P_pred = np.zeros((T, d, d), dtype=float)
    x_filt = np.zeros((T, d), dtype=float)
    P_filt = np.zeros((T, d, d), dtype=float)

    I_d = np.eye(d, dtype=float)
    log_lik = 0.0
    n_observed = 0
    innovations: list[list[float] | None] = []
    mahal_dists: list[float | None] = []
    anomalies: list[dict[str, Any]] = []
    anomaly_indices: list[int] = []
    const_log2pi = m * math.log(2.0 * math.pi)

    # Forward Kalman Filter (Joseph stabilized covariance update)
    for t_idx in range(T):
        ctrl = (B_mat @ u_seq[t_idx]) if (B_mat is not None and u_seq is not None) else None
        if t_idx == 0 and not predict_first:
            xp = x0.copy()
            Pp = P0.copy()
        else:
            prev_x = x0 if t_idx == 0 else x_filt[t_idx - 1]
            prev_P = P0 if t_idx == 0 else P_filt[t_idx - 1]
            xp = F @ prev_x + (ctrl if ctrl is not None else 0.0)
            Pp = F @ prev_P @ F.T + Q
            Pp = 0.5 * (Pp + Pp.T)

        x_pred[t_idx] = xp
        P_pred[t_idx] = Pp

        yt = obs_parsed[t_idx]
        if yt is None:
            x_filt[t_idx] = xp
            P_filt[t_idx] = Pp
            innovations.append(None)
            mahal_dists.append(None)
            continue

        nu = yt - H @ xp
        S = H @ Pp @ H.T + R
        S = 0.5 * (S + S.T)
        try:
            L = np.linalg.cholesky(S)
        except np.linalg.LinAlgError:
            return {"ok": False, "error": f"Innovation covariance S not positive definite at t={t_idx}"}

        # Exact Mahalanobis distance & Gaussian innovation log-likelihood
        whitened = np.linalg.solve(L, nu)
        d2 = float(np.dot(whitened, whitened))
        dm = math.sqrt(max(0.0, d2))
        logdet_S = 2.0 * float(np.sum(np.log(np.diag(L))))
        log_lik += -0.5 * (const_log2pi + logdet_S + d2)
        n_observed += 1

        innovations.append(nu.tolist())
        mahal_dists.append(dm)
        if dm > anom_thresh:
            anomaly_indices.append(t_idx)
            anomalies.append({
                "t": t_idx,
                "mahalanobis_distance": round(dm, 6),
                "mahalanobis_sq": round(d2, 6),
                "chi2_p_value": _chi2_sf(d2, float(m)),
                "innovation": nu.tolist(),
                "observation": yt.tolist(),
            })

        # Kalman gain K = Pp H^T S^-1 via Cholesky solve: S K^T = H Pp
        HP = H @ Pp
        K_T = np.linalg.solve(L.T, np.linalg.solve(L, HP))
        K = K_T.T
        xf = xp + K @ nu
        # Joseph stabilized covariance form: (I - K H) Pp (I - K H)^T + K R K^T
        I_KH = I_d - K @ H
        Pf = I_KH @ Pp @ I_KH.T + K @ R @ K.T
        Pf = 0.5 * (Pf + Pf.T)
        x_filt[t_idx] = xf
        P_filt[t_idx] = Pf

    # Backward Rauch-Tung-Striebel (RTS) Smoother
    x_smooth = np.zeros((T, d), dtype=float)
    P_smooth = np.zeros((T, d, d), dtype=float)
    x_smooth[T - 1] = x_filt[T - 1]
    P_smooth[T - 1] = P_filt[T - 1]

    for t_idx in range(T - 2, -1, -1):
        Pp_next = P_pred[t_idx + 1]
        rhs = F @ P_filt[t_idx]  # (d, d); we need G = P_filt[t] F^T Pp_next^-1 -> Pp_next G^T = F P_filt[t]
        try:
            G_T = np.linalg.solve(Pp_next, rhs)
        except np.linalg.LinAlgError:
            G_T = np.linalg.pinv(Pp_next) @ rhs
        G = G_T.T
        x_smooth[t_idx] = x_filt[t_idx] + G @ (x_smooth[t_idx + 1] - x_pred[t_idx + 1])
        Ps = P_filt[t_idx] + G @ (P_smooth[t_idx + 1] - Pp_next) @ G.T
        P_smooth[t_idx] = 0.5 * (Ps + Ps.T)

    # Diagnostic RMSEs in observation space
    obs_err_filt: list[float] = []
    obs_err_smooth: list[float] = []
    for t_idx, yt in enumerate(obs_parsed):
        if yt is not None:
            obs_err_filt.append(float(np.sum((yt - H @ x_filt[t_idx]) ** 2)))
            obs_err_smooth.append(float(np.sum((yt - H @ x_smooth[t_idx]) ** 2)))

    out: dict[str, Any] = {
        "ok": True,
        "op": "kalman_rts",
        "n_steps": T,
        "n_observed": n_observed,
        "state_dim": d,
        "obs_dim": m,
        "predict_first": predict_first,
        "log_likelihood": log_lik,
        "filtered_states": x_filt.tolist(),
        "smoothed_states": x_smooth.tolist(),
        "predicted_states": x_pred.tolist(),
        "filtered_std": np.sqrt(np.maximum(np.diagonal(P_filt, axis1=1, axis2=2), 0.0)).tolist(),
        "smoothed_std": np.sqrt(np.maximum(np.diagonal(P_smooth, axis1=1, axis2=2), 0.0)).tolist(),
        "final_filtered_covariance": P_filt[-1].tolist(),
        "initial_smoothed_covariance": P_smooth[0].tolist(),
        "innovations": innovations,
        "mahalanobis_distances": mahal_dists,
        "anomaly_threshold_sigma": anom_thresh,
        "anomaly_indices": anomaly_indices,
        "anomalies": anomalies,
        "obs_residual_rms_filtered": math.sqrt(sum(obs_err_filt) / (len(obs_err_filt) * m)) if obs_err_filt else 0.0,
        "obs_residual_rms_smoothed": math.sqrt(sum(obs_err_smooth) / (len(obs_err_smooth) * m)) if obs_err_smooth else 0.0,
    }
    if include_covs:
        out["filtered_covariances"] = P_filt.tolist()
        out["smoothed_covariances"] = P_smooth.tolist()
    return out


def _solve_ar_yule_walker(params: dict[str, Any]) -> dict[str, Any]:
    y = _as_1d_float_array(params.get("series", params.get("y", params.get("x"))), "series", min_len=4, max_len=_MAX_SAMPLE_ROWS)
    n = y.size
    p = _as_strict_int(params.get("order", params.get("p", 1)), "order")
    if not (1 <= p <= min(_MAX_AR_ORDER, n - 2)):
        return {"ok": False, "error": f"AR order p must be in [1, {min(_MAX_AR_ORDER, n - 2)}], got {p}"}
    horizon = _as_strict_int(params.get("horizon", params.get("h", params.get("steps", 10))), "horizon")
    if not (1 <= horizon <= _MAX_FORECAST_HORIZON):
        return {"ok": False, "error": f"horizon must be in [1, {_MAX_FORECAST_HORIZON}], got {horizon}"}
    demean = bool(params.get("demean", True))
    alpha = _as_finite_float(params.get("alpha", 0.05), "alpha")
    if not (0.0 < alpha < 1.0):
        return {"ok": False, "error": "alpha must be in (0, 1)"}

    mu = float(np.mean(y)) if demean else 0.0
    z = y - mu

    # Biased sample autocovariance gamma(0..p) guarantees positive semi-definite Toeplitz system
    gamma = np.empty(p + 1, dtype=float)
    for k in range(p + 1):
        gamma[k] = float(np.dot(z[: n - k], z[k:])) / float(n)

    if gamma[0] <= 1e-30:
        phi = np.zeros(p, dtype=float)
        pacf = np.zeros(p, dtype=float)
        sigma2 = 0.0
        yw_resid = 0.0
    else:
        # Exact Levinson-Durbin recursion
        phi = np.zeros(p, dtype=float)
        pacf = np.zeros(p, dtype=float)
        v = float(gamma[0])
        for m in range(1, p + 1):
            if v <= 1e-30:
                break
            num = float(gamma[m])
            if m > 1:
                num -= float(np.dot(phi[: m - 1], gamma[m - 1 : 0 : -1]))
            kappa = num / v
            kappa = max(-1.0 + 1e-12, min(1.0 - 1e-12, kappa))
            pacf[m - 1] = kappa
            new_phi = np.empty(m, dtype=float)
            if m > 1:
                new_phi[: m - 1] = phi[: m - 1] - kappa * phi[m - 2 :: -1]
            new_phi[m - 1] = kappa
            phi[:m] = new_phi
            v = v * (1.0 - kappa * kappa)
        sigma2 = max(0.0, v)

        # Verify Yule-Walker Toeplitz residual ||R phi - r||_inf
        idx = np.arange(p)
        R_toep = gamma[np.abs(idx[:, None] - idx[None, :])]
        r_vec = gamma[1 : p + 1]
        yw_resid = float(np.max(np.abs(R_toep @ phi - r_vec)))

    # Companion matrix stationarity check
    if p == 1:
        max_root_mod = abs(float(phi[0]))
    else:
        comp = np.zeros((p, p), dtype=float)
        comp[0, :] = phi
        comp[1:, :-1] = np.eye(p - 1, dtype=float)
        eigs = np.linalg.eigvals(comp)
        max_root_mod = float(np.max(np.abs(eigs)))
    is_stationary = max_root_mod < 1.0 - 1e-12

    # Exact h-step-ahead point forecasts
    buf = list(z)
    fc_z = np.empty(horizon, dtype=float)
    for step in range(horizon):
        val = 0.0
        for j in range(p):
            val += float(phi[j]) * buf[-1 - j]
        buf.append(val)
        fc_z[step] = val
    forecasts = fc_z + mu

    # Exact analytical MA(inf) psi-weights and h-step forecast variance
    psi = np.zeros(horizon, dtype=float)
    psi[0] = 1.0
    for k in range(1, horizon):
        s = 0.0
        for j in range(1, min(p, k) + 1):
            s += float(phi[j - 1]) * psi[k - j]
        psi[k] = s
    fc_var = sigma2 * np.cumsum(psi * psi)
    fc_std = np.sqrt(np.maximum(fc_var, 0.0))

    z_crit = _norm_ppf(1.0 - 0.5 * alpha)
    ci_low = forecasts - z_crit * fc_std
    ci_high = forecasts + z_crit * fc_std

    # Information criteria
    log_s2 = math.log(max(sigma2, 1e-300))
    aic = n * log_s2 + 2.0 * p
    bic = n * log_s2 + p * math.log(n)

    return {
        "ok": True,
        "op": "ar_yule_walker",
        "n_obs": n,
        "order": p,
        "horizon": horizon,
        "demean": demean,
        "mean": mu,
        "intercept_constant": mu * (1.0 - float(np.sum(phi))),
        "ar_coefficients": phi.tolist(),
        "pacf": pacf.tolist(),
        "autocovariances": gamma.tolist(),
        "innovation_variance": sigma2,
        "innovation_std": math.sqrt(sigma2),
        "yule_walker_max_residual": yw_resid,
        "is_stationary": is_stationary,
        "max_companion_root_modulus": max_root_mod,
        "aic": aic,
        "bic": bic,
        "psi_weights": psi.tolist(),
        "forecasts": forecasts.tolist(),
        "forecast_variance": fc_var.tolist(),
        "forecast_std": fc_std.tolist(),
        "forecast_ci_lower": ci_low.tolist(),
        "forecast_ci_upper": ci_high.tolist(),
    }


def _solve_changepoint_cusum(params: dict[str, Any]) -> dict[str, Any]:
    y = _as_1d_float_array(params.get("series", params.get("y", params.get("x"))), "series", min_len=4, max_len=_MAX_SAMPLE_ROWS)
    n = y.size
    method = str(params.get("method", "both")).lower().strip()
    if method not in ("both", "cusum", "binseg"):
        return {"ok": False, "error": f"Unknown method '{method}'; use both, cusum, or binseg"}

    default_min_seg = max(5, n // 20) if n >= 20 else 2
    min_seg = _as_strict_int(params.get("min_segment_len", default_min_seg), "min_segment_len")
    if min_seg < 2 or 2 * min_seg > n:
        return {"ok": False, "error": f"min_segment_len={min_seg} invalid for n={n} (need 2 <= min_seg <= n//2)"}
    max_cps = _as_strict_int(params.get("max_changepoints", 5), "max_changepoints")
    if not (1 <= max_cps <= _MAX_CHANGEPOINTS):
        return {"ok": False, "error": f"max_changepoints must be in [1, {_MAX_CHANGEPOINTS}]"}

    # Shift-robust noise standard deviation estimator via MAD of first differences / sqrt(2)
    diffs = np.diff(y)
    mad_diff = float(np.median(np.abs(diffs - float(np.median(diffs)))))
    sigma_hat = mad_diff / (0.6744897501960817 * math.sqrt(2.0))
    if sigma_hat <= 1e-12:
        # Fallback for piecewise constant with rare jumps: trimmed diff std or zero (noiseless)
        abs_diffs = np.sort(np.abs(diffs))
        k_trim = max(1, int(0.8 * abs_diffs.size))
        sigma_hat = float(np.sqrt(np.mean(abs_diffs[:k_trim] ** 2))) / math.sqrt(2.0)

    # Prefix sums for O(1) exact SSE and split gain queries
    p1 = np.concatenate([[0.0], np.cumsum(y)])
    p2 = np.concatenate([[0.0], np.cumsum(y * y)])

    def seg_sse(a: int, b: int) -> float:
        length = b - a
        if length <= 1:
            return 0.0
        s1 = float(p1[b] - p1[a])
        s2 = float(p2[b] - p2[a])
        return max(0.0, s2 - (s1 * s1) / float(length))

    def best_split(a: int, b: int) -> tuple[int | None, float]:
        if b - a < 2 * min_seg:
            return None, 0.0
        cs = np.arange(a + min_seg, b - min_seg + 1, dtype=int)
        n_l = (cs - a).astype(float)
        n_r = (b - cs).astype(float)
        mean_l = (p1[cs] - p1[a]) / n_l
        mean_r = (p1[b] - p1[cs]) / n_r
        gains = (n_l * n_r / (n_l + n_r)) * ((mean_l - mean_r) ** 2)
        idx_max = int(np.argmax(gains))
        return int(cs[idx_max]), float(gains[idx_max])

    # Determine penalty threshold on SSE reduction Delta
    raw_pen = params.get("penalty", "bic")
    if isinstance(raw_pen, str):
        pen_name = raw_pen.lower().strip()
        if pen_name == "bic":
            pen_factor = 2.0 * math.log(n)
        elif pen_name == "mbic":
            pen_factor = 3.0 * math.log(n)
        elif pen_name == "aic":
            pen_factor = 4.0
        else:
            return {"ok": False, "error": f"Unknown penalty '{raw_pen}'; use bic, mbic, aic, or a positive float"}
        threshold_sse = (sigma_hat * sigma_hat) * pen_factor if sigma_hat > 1e-12 else 1e-12
    else:
        threshold_sse = _as_finite_float(raw_pen, "penalty")
        if threshold_sse <= 0.0:
            return {"ok": False, "error": "Numeric penalty must be > 0"}
        pen_name = "custom"

    # Exact Binary Segmentation
    sse_before = seg_sse(0, n)
    cps: list[int] = []
    cp_details: list[dict[str, Any]] = []
    if method in ("both", "binseg"):
        intervals: list[tuple[int, int]] = [(0, n)]
        for _ in range(max_cps):
            best_overall_gain = -1.0
            best_interval_idx = -1
            best_c: int | None = None
            for idx_iv, (a, b) in enumerate(intervals):
                c_cand, gain = best_split(a, b)
                if c_cand is not None and gain > best_overall_gain:
                    best_overall_gain = gain
                    best_interval_idx = idx_iv
                    best_c = c_cand
            if best_c is None or best_overall_gain <= threshold_sse:
                break
            a, b = intervals.pop(best_interval_idx)
            intervals.append((a, best_c))
            intervals.append((best_c, b))
            cps.append(best_c)
            ml = float(p1[best_c] - p1[a]) / float(best_c - a)
            mr = float(p1[b] - p1[best_c]) / float(b - best_c)
            cp_details.append({
                "index": best_c,
                "sse_reduction": best_overall_gain,
                "score_over_sigma2": best_overall_gain / (sigma_hat * sigma_hat) if sigma_hat > 1e-12 else None,
                "left_mean": ml,
                "right_mean": mr,
                "mean_shift": mr - ml,
                "parent_interval": [a, b],
            })
        cps.sort()
        cp_details.sort(key=lambda item: item["index"])

    boundaries = [0] + cps + [n]
    segments: list[dict[str, Any]] = []
    sse_after = 0.0
    for i in range(len(boundaries) - 1):
        a, b = boundaries[i], boundaries[i + 1]
        seg = y[a:b]
        sse_after += seg_sse(a, b)
        segments.append({
            "start": a,
            "end": b,
            "length": b - a,
            "mean": float(np.mean(seg)),
            "std": float(np.std(seg, ddof=1)) if b - a > 1 else 0.0,
        })

    # Retrospective standardized CUSUM bridge & Page's two-sided sequential CUSUM
    y_mean = float(np.mean(y))
    cusum_raw = np.cumsum(y - y_mean)[:-1]
    scale_bridge = (sigma_hat * math.sqrt(n)) if sigma_hat > 1e-12 else (float(np.std(y)) * math.sqrt(n))
    if scale_bridge > 1e-15:
        cusum_bridge = np.abs(cusum_raw) / scale_bridge
        cusum_peak_idx = int(np.argmax(cusum_bridge)) + 1
        cusum_max_stat = float(cusum_bridge[cusum_peak_idx - 1])
        cusum_p = _ks_bridge_sf(cusum_max_stat)
    else:
        cusum_peak_idx = 0
        cusum_max_stat = 0.0
        cusum_p = 1.0

    # Page's two-sided tabular CUSUM
    cusum_k = _as_finite_float(params.get("cusum_k", 0.5), "cusum_k")
    cusum_h = _as_finite_float(params.get("cusum_h", 4.5), "cusum_h")
    if cusum_k < 0.0 or cusum_h <= 0.0:
        return {"ok": False, "error": "cusum_k must be >= 0 and cusum_h must be > 0"}
    mu0 = (
        _as_finite_float(params["baseline_mean"], "baseline_mean")
        if params.get("baseline_mean") is not None
        else float(np.mean(y[:min_seg]))
    )
    std0 = (
        _as_finite_float(params["baseline_std"], "baseline_std")
        if params.get("baseline_std") is not None
        else (sigma_hat if sigma_hat > 1e-12 else max(float(np.std(y)), 1e-12))
    )
    if std0 <= 0.0:
        return {"ok": False, "error": "baseline_std must be > 0"}

    s_pos = np.zeros(n, dtype=float)
    s_neg = np.zeros(n, dtype=float)
    first_alarm: int | None = None
    alarm_dir: str | None = None
    for t_idx in range(n):
        zt = (y[t_idx] - mu0) / std0
        sp = max(0.0, (s_pos[t_idx - 1] if t_idx > 0 else 0.0) + zt - cusum_k)
        sn = max(0.0, (s_neg[t_idx - 1] if t_idx > 0 else 0.0) - zt - cusum_k)
        s_pos[t_idx] = sp
        s_neg[t_idx] = sn
        if first_alarm is None and (sp > cusum_h or sn > cusum_h):
            first_alarm = t_idx
            alarm_dir = "upward" if sp >= sn else "downward"

    return {
        "ok": True,
        "op": "changepoint_cusum",
        "method": method,
        "n_obs": n,
        "noise_std_estimate": sigma_hat,
        "penalty_mode": pen_name,
        "sse_threshold": threshold_sse,
        "changepoints": cps,
        "n_changepoints": len(cps),
        "changepoint_details": cp_details,
        "segments": segments,
        "total_sse_before": sse_before,
        "total_sse_after": sse_after,
        "cusum_bridge": {
            "peak_index": cusum_peak_idx,
            "max_stat": cusum_max_stat,
            "p_value": cusum_p,
        },
        "page_cusum": {
            "baseline_mean": mu0,
            "baseline_std": std0,
            "k": cusum_k,
            "h": cusum_h,
            "first_alarm_index": first_alarm,
            "alarm_direction": alarm_dir,
            "max_pos": float(np.max(s_pos)),
            "max_neg": float(np.max(s_neg)),
        },
    }


def solve_timeseries_kalman_forecast(params: dict[str, Any]) -> dict[str, Any]:
    op = str(params.get("op", "")).lower().strip()
    if op in ("kalman_rts", "kalman", "kalman_filter", "rts", "kalman_smoother"):
        return _solve_kalman_rts(params)
    if op in ("ar_yule_walker", "ar", "yule_walker", "levinson_durbin", "ar_forecast"):
        return _solve_ar_yule_walker(params)
    if op in ("changepoint_cusum", "changepoint", "cusum", "binseg", "binary_segmentation"):
        return _solve_changepoint_cusum(params)
    return {
        "ok": False,
        "error": (
            f"Unknown timeseries_kalman_forecast op '{op}'; use kalman_rts, "
            "ar_yule_walker, or changepoint_cusum"
        ),
    }


# ===========================================================================
# MODE 4: EXACT CONJUGATE BAYESIAN UPDATES & KAPLAN-MEIER / LOG-RANK SURVIVAL
# ===========================================================================
def _jeffreys_evidence(log_bf10: float) -> str:
    if log_bf10 >= math.log(100.0):
        return "extreme_evidence_for_H1"
    if log_bf10 >= math.log(30.0):
        return "very_strong_evidence_for_H1"
    if log_bf10 >= math.log(10.0):
        return "strong_evidence_for_H1"
    if log_bf10 >= math.log(3.0):
        return "moderate_evidence_for_H1"
    if log_bf10 > 0.0:
        return "anecdotal_evidence_for_H1"
    if log_bf10 == 0.0:
        return "no_evidence"
    if log_bf10 > -math.log(3.0):
        return "anecdotal_evidence_for_H0"
    if log_bf10 > -math.log(10.0):
        return "moderate_evidence_for_H0"
    if log_bf10 > -math.log(30.0):
        return "strong_evidence_for_H0"
    if log_bf10 > -math.log(100.0):
        return "very_strong_evidence_for_H0"
    return "extreme_evidence_for_H0"


def _safe_exp_bf(log_bf: float) -> tuple[float | None, float | None]:
    bf10 = math.exp(log_bf) if log_bf < 700.0 else None
    bf01 = math.exp(-log_bf) if -log_bf < 700.0 else None
    return bf10, bf01


def _solve_conjugate_bayes(params: dict[str, Any]) -> dict[str, Any]:
    family = str(params.get("family", params.get("model", ""))).lower().strip()
    cred = _as_finite_float(params.get("credible_level", 0.95), "credible_level")
    if not (0.0 < cred < 1.0):
        return {"ok": False, "error": "credible_level must be strictly in (0, 1)"}
    tail = 0.5 * (1.0 - cred)

    if family in ("beta_binomial", "beta-binomial", "beta"):
        a0 = _as_finite_float(params.get("alpha_prior", params.get("alpha", 1.0)), "alpha_prior")
        b0 = _as_finite_float(params.get("beta_prior", params.get("beta", 1.0)), "beta_prior")
        if a0 <= 0.0 or b0 <= 0.0:
            return {"ok": False, "error": "Beta prior alpha_prior and beta_prior must be > 0"}
        k = _as_strict_int(params.get("successes", params.get("k")), "successes")
        n = _as_strict_int(params.get("trials", params.get("n")), "trials")
        if n < 0 or k < 0 or k > n:
            return {"ok": False, "error": f"Invalid binomial counts: successes={k}, trials={n}"}
        theta0 = _as_finite_float(params.get("null_theta", params.get("null_p", 0.5)), "null_theta")
        if not (0.0 < theta0 < 1.0):
            return {"ok": False, "error": "null_theta must be strictly in (0, 1)"}

        a1 = a0 + k
        b1 = b0 + (n - k)
        post_mean = a1 / (a1 + b1)
        post_var = (a1 * b1) / (((a1 + b1) ** 2) * (a1 + b1 + 1.0))
        post_mode = (a1 - 1.0) / (a1 + b1 - 2.0) if (a1 > 1.0 and b1 > 1.0) else None
        ci_lo = _betaincinv(a1, b1, tail)
        ci_hi = _betaincinv(a1, b1, 1.0 - tail)
        post_median = _betaincinv(a1, b1, 0.5)

        def log_beta(a: float, b: float) -> float:
            return math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)

        log_bf10 = log_beta(a1, b1) - log_beta(a0, b0) - k * math.log(theta0) - (n - k) * math.log(1.0 - theta0)
        bf10, bf01 = _safe_exp_bf(log_bf10)
        prob_gt_null = 1.0 - _betainc(a1, b1, theta0)

        return {
            "ok": True,
            "op": "conjugate_bayes",
            "family": "beta_binomial",
            "prior": {"alpha": a0, "beta": b0},
            "data": {"successes": k, "trials": n},
            "posterior": {"alpha": a1, "beta": b1},
            "posterior_mean": post_mean,
            "posterior_median": post_median,
            "posterior_mode": post_mode,
            "posterior_variance": post_var,
            "posterior_std": math.sqrt(post_var),
            "credible_level": cred,
            "credible_interval": [ci_lo, ci_hi],
            "null_theta": theta0,
            "prob_greater_than_null": prob_gt_null,
            "log_bayes_factor_10": log_bf10,
            "bayes_factor_10": bf10,
            "bayes_factor_01": bf01,
            "evidence_interpretation": _jeffreys_evidence(log_bf10),
        }

    if family in ("gamma_poisson", "gamma-poisson", "gamma"):
        a0 = _as_finite_float(params.get("alpha_prior", params.get("shape_prior", params.get("alpha", 1.0))), "alpha_prior")
        b0 = _as_finite_float(params.get("beta_prior", params.get("rate_prior", params.get("beta", 1.0))), "beta_prior")
        if a0 <= 0.0 or b0 <= 0.0:
            return {"ok": False, "error": "Gamma prior shape (alpha_prior) and rate (beta_prior) must be > 0"}

        if params.get("counts") is not None:
            counts_arr = _as_1d_float_array(params.get("counts"), "counts", min_len=1, max_len=_MAX_SAMPLE_ROWS)
            if np.any(counts_arr < 0.0) or np.any(np.floor(counts_arr) != counts_arr):
                return {"ok": False, "error": "Poisson counts must be non-negative integers"}
            sum_y = float(np.sum(counts_arr))
            exposure = float(counts_arr.size)
        else:
            sum_y = _as_finite_float(params.get("total_events", params.get("sum_counts")), "total_events")
            exposure = _as_finite_float(params.get("exposure", params.get("n", 1.0)), "exposure")
            if sum_y < 0.0 or exposure <= 0.0:
                return {"ok": False, "error": "total_events must be >= 0 and exposure must be > 0"}

        lam0 = (
            _as_finite_float(params["null_rate"], "null_rate")
            if params.get("null_rate") is not None
            else (a0 / b0)
        )
        if lam0 <= 0.0:
            return {"ok": False, "error": "null_rate must be > 0"}

        a1 = a0 + sum_y
        b1 = b0 + exposure
        post_mean = a1 / b1
        post_var = a1 / (b1 * b1)
        post_mode = (a1 - 1.0) / b1 if a1 >= 1.0 else 0.0
        ci_lo = _gammaincinv(a1, tail) / b1
        ci_hi = _gammaincinv(a1, 1.0 - tail) / b1
        post_median = _gammaincinv(a1, 0.5) / b1

        log_bf10 = (
            a0 * math.log(b0)
            - math.lgamma(a0)
            + math.lgamma(a1)
            - a1 * math.log(b1)
            - sum_y * math.log(lam0)
            + exposure * lam0
        )
        bf10, bf01 = _safe_exp_bf(log_bf10)
        prob_gt_null = _gammainc_pq(a1, b1 * lam0)[1]

        return {
            "ok": True,
            "op": "conjugate_bayes",
            "family": "gamma_poisson",
            "parameterization": "shape_rate",
            "prior": {"shape": a0, "rate": b0},
            "data": {"total_events": sum_y, "exposure": exposure},
            "posterior": {"shape": a1, "rate": b1},
            "posterior_mean": post_mean,
            "posterior_median": post_median,
            "posterior_mode": post_mode,
            "posterior_variance": post_var,
            "posterior_std": math.sqrt(post_var),
            "credible_level": cred,
            "credible_interval": [ci_lo, ci_hi],
            "null_rate": lam0,
            "prob_greater_than_null": prob_gt_null,
            "log_bayes_factor_10": log_bf10,
            "bayes_factor_10": bf10,
            "bayes_factor_01": bf01,
            "evidence_interpretation": _jeffreys_evidence(log_bf10),
        }

    if family in ("normal_normal", "normal-normal", "normal", "gaussian"):
        mu0 = _as_finite_float(params.get("prior_mean", 0.0), "prior_mean")
        if params.get("prior_var") is not None:
            tau0_sq = _as_finite_float(params["prior_var"], "prior_var")
        elif params.get("prior_std") is not None:
            ps = _as_finite_float(params["prior_std"], "prior_std")
            tau0_sq = ps * ps
        else:
            tau0_sq = 1.0
        if tau0_sq <= 0.0:
            return {"ok": False, "error": "prior_var (or prior_std^2) must be > 0"}

        if params.get("obs_var") is not None:
            sigma2 = _as_finite_float(params["obs_var"], "obs_var")
        elif params.get("obs_std") is not None:
            os_v = _as_finite_float(params["obs_std"], "obs_std")
            sigma2 = os_v * os_v
        else:
            return {"ok": False, "error": "Known obs_var or obs_std is required for normal_normal"}
        if sigma2 <= 0.0:
            return {"ok": False, "error": "obs_var must be > 0"}

        if params.get("observations", params.get("data")) is not None:
            obs = _as_1d_float_array(params.get("observations", params.get("data")), "observations", min_len=1, max_len=_MAX_SAMPLE_ROWS)
            n = obs.size
            y_bar = float(np.mean(obs))
        else:
            y_bar = _as_finite_float(params.get("sample_mean"), "sample_mean")
            n = _as_strict_int(params.get("n"), "n")
            if n < 1:
                return {"ok": False, "error": "n must be >= 1"}

        null_mu = _as_finite_float(params.get("null_mean", 0.0), "null_mean")

        prec0 = 1.0 / tau0_sq
        prec_data = float(n) / sigma2
        tau1_sq = 1.0 / (prec0 + prec_data)
        mu1 = tau1_sq * (prec0 * mu0 + prec_data * y_bar)
        tau1 = math.sqrt(tau1_sq)
        z_crit = _norm_ppf(1.0 - tail)
        ci = [mu1 - z_crit * tau1, mu1 + z_crit * tau1]

        # Exact Savage-Dickey / marginal likelihood ratio log BF10 against H0: mu == null_mu
        log_bf10 = (
            0.5 * math.log(tau1_sq / tau0_sq)
            + ((null_mu - mu1) ** 2) / (2.0 * tau1_sq)
            - ((null_mu - mu0) ** 2) / (2.0 * tau0_sq)
        )
        bf10, bf01 = _safe_exp_bf(log_bf10)
        prob_gt_null = 1.0 - _norm_cdf((null_mu - mu1) / tau1)

        return {
            "ok": True,
            "op": "conjugate_bayes",
            "family": "normal_normal",
            "prior": {"mean": mu0, "var": tau0_sq, "std": math.sqrt(tau0_sq)},
            "data": {"sample_mean": y_bar, "n": n, "known_obs_var": sigma2},
            "posterior": {"mean": mu1, "var": tau1_sq, "std": tau1},
            "posterior_mean": mu1,
            "posterior_median": mu1,
            "posterior_mode": mu1,
            "posterior_variance": tau1_sq,
            "posterior_std": tau1,
            "credible_level": cred,
            "credible_interval": ci,
            "null_mean": null_mu,
            "prob_greater_than_null": prob_gt_null,
            "log_bayes_factor_10": log_bf10,
            "bayes_factor_10": bf10,
            "bayes_factor_01": bf01,
            "evidence_interpretation": _jeffreys_evidence(log_bf10),
        }

    if family in ("dirichlet_multinomial", "dirichlet-multinomial", "dirichlet"):
        a0 = _as_1d_float_array(params.get("alpha_prior", params.get("alpha")), "alpha_prior", min_len=2, max_len=_MAX_DIRICHLET_K)
        if np.any(a0 <= 0.0):
            return {"ok": False, "error": "All Dirichlet alpha_prior entries must be > 0"}
        c = _as_1d_float_array(params.get("counts"), "counts", min_len=2, max_len=_MAX_DIRICHLET_K)
        if c.size != a0.size:
            return {"ok": False, "error": f"counts length {c.size} != alpha_prior length {a0.size}"}
        if np.any(c < 0.0) or np.any(np.floor(c) != c):
            return {"ok": False, "error": "Multinomial counts must be non-negative integers"}

        K = a0.size
        if params.get("null_probs") is not None:
            p0 = _as_1d_float_array(params["null_probs"], "null_probs", min_len=K, max_len=K)
            if np.any(p0 <= 0.0) or abs(float(np.sum(p0)) - 1.0) > 1e-6:
                return {"ok": False, "error": "null_probs must be strictly positive and sum to 1"}
            p0 = p0 / float(np.sum(p0))
        else:
            p0 = np.full(K, 1.0 / float(K), dtype=float)

        a1 = a0 + c
        A1 = float(np.sum(a1))
        means = a1 / A1
        variances = (a1 * (A1 - a1)) / ((A1 * A1) * (A1 + 1.0))

        # Exact marginal Beta(a1_j, A1 - a1_j) credible intervals
        cis: list[list[float]] = []
        for j in range(K):
            aj = float(a1[j])
            bj = A1 - aj
            cis.append([_betaincinv(aj, bj, tail), _betaincinv(aj, bj, 1.0 - tail)])

        def log_mbeta(vec: np.ndarray) -> float:
            return float(sum(math.lgamma(float(v)) for v in vec) - math.lgamma(float(np.sum(vec))))

        log_bf10 = log_mbeta(a1) - log_mbeta(a0) - float(np.sum(c * np.log(p0)))
        bf10, bf01 = _safe_exp_bf(log_bf10)

        out_dir: dict[str, Any] = {
            "ok": True,
            "op": "conjugate_bayes",
            "family": "dirichlet_multinomial",
            "n_categories": K,
            "prior_alpha": a0.tolist(),
            "counts": [int(v) for v in c.tolist()],
            "posterior_alpha": a1.tolist(),
            "posterior_mean": means.tolist(),
            "posterior_variance": variances.tolist(),
            "posterior_std": np.sqrt(np.maximum(variances, 0.0)).tolist(),
            "credible_level": cred,
            "marginal_credible_intervals": cis,
            "null_probs": p0.tolist(),
            "log_bayes_factor_10": log_bf10,
            "bayes_factor_10": bf10,
            "bayes_factor_01": bf01,
            "evidence_interpretation": _jeffreys_evidence(log_bf10),
        }
        if K <= 32:
            cov = -np.outer(a1, a1) / ((A1 * A1) * (A1 + 1.0))
            np.fill_diagonal(cov, variances)
            out_dir["posterior_covariance"] = cov.tolist()
        return out_dir

    return {
        "ok": False,
        "error": (
            f"Unknown conjugate family '{family}'; use beta_binomial, gamma_poisson, "
            "normal_normal, or dirichlet_multinomial"
        ),
    }


def _km_single_curve(times: np.ndarray, events: np.ndarray, alpha: float) -> dict[str, Any]:
    """Exact Kaplan-Meier estimator, Greenwood SE, pointwise CIs, median survival & RMST."""
    n_total = times.size
    unique_times = np.unique(times)
    z_crit = _norm_ppf(1.0 - 0.5 * alpha)

    s_cur = 1.0
    greenwood_sum = 0.0
    curve: list[dict[str, Any]] = []
    event_times_list: list[float] = []
    surv_at_events: list[float] = []

    # Stepwise RMST integration up to tau = max(times)
    rmst = 0.0
    prev_t = 0.0

    for t_val in unique_times:
        at_risk = int(np.sum(times >= t_val))
        at_t = times == t_val
        d_j = int(np.sum(at_t & (events == 1.0)))
        c_j = int(np.sum(at_t & (events == 0.0)))

        # Area under S(t) from prev_t to t_val uses survival just before t_val
        rmst += s_cur * (float(t_val) - prev_t)
        prev_t = float(t_val)

        if d_j > 0:
            s_cur *= 1.0 - float(d_j) / float(at_risk)
            if at_risk > d_j:
                greenwood_sum += float(d_j) / (float(at_risk) * float(at_risk - d_j))
                se_g = s_cur * math.sqrt(greenwood_sum)
            else:
                # All remaining at-risk subjects experienced the event -> S(t) = 0 exactly
                s_cur = 0.0
                se_g = 0.0

            ci_lin = [max(0.0, s_cur - z_crit * se_g), min(1.0, s_cur + z_crit * se_g)]
            if 0.0 < s_cur < 1.0 and se_g > 0.0:
                # Log-log transformed pointwise CI (Kalbfleisch & Prentice)
                se_ll = math.sqrt(greenwood_sum) / abs(math.log(s_cur))
                ci_ll = [
                    s_cur ** math.exp(z_crit * se_ll),
                    s_cur ** math.exp(-z_crit * se_ll),
                ]
            else:
                ci_ll = [s_cur, s_cur]

            event_times_list.append(float(t_val))
            surv_at_events.append(s_cur)
            curve.append({
                "time": float(t_val),
                "n_at_risk": at_risk,
                "n_events": d_j,
                "n_censored": c_j,
                "survival": s_cur,
                "greenwood_se": se_g,
                "ci_linear": ci_lin,
                "ci_loglog": ci_ll,
            })

    # Exact median survival time: smallest event time t_j with S(t_j) <= 0.5
    median_time: float | None = None
    median_midpoint: float | None = None
    for idx, s_val in enumerate(surv_at_events):
        if s_val <= 0.5 + 1e-12:
            median_time = event_times_list[idx]
            if abs(s_val - 0.5) <= 1e-12 and idx + 1 < len(event_times_list):
                median_midpoint = 0.5 * (event_times_list[idx] + event_times_list[idx + 1])
            else:
                median_midpoint = median_time
            break

    return {
        "n_subjects": n_total,
        "n_events": int(np.sum(events == 1.0)),
        "n_censored": int(np.sum(events == 0.0)),
        "max_time": float(np.max(times)),
        "median_survival_time": median_time,
        "median_survival_midpoint": median_midpoint,
        "rmst_to_max_time": rmst,
        "final_survival": s_cur,
        "curve": curve,
    }


def _solve_kaplan_meier_logrank(params: dict[str, Any]) -> dict[str, Any]:
    alpha = _as_finite_float(params.get("alpha", 0.05), "alpha")
    if not (0.0 < alpha < 1.0):
        return {"ok": False, "error": "alpha must be strictly in (0, 1)"}

    # Support either {group_a: {times, events}, group_b: {times, events}} OR {times, events, [groups]}
    two_sample = False
    label_a = "group_a"
    label_b = "group_b"

    if params.get("group_a") is not None and params.get("group_b") is not None:
        ga = params["group_a"]
        gb = params["group_b"]
        if not isinstance(ga, dict) or not isinstance(gb, dict):
            return {"ok": False, "error": "group_a and group_b must be dicts with 'times' and 'events'"}
        t_a = _as_1d_float_array(ga.get("times"), "group_a.times", min_len=1, max_len=_MAX_SAMPLE_ROWS)
        e_a = _as_binary_array(ga.get("events"), "group_a.events")
        t_b = _as_1d_float_array(gb.get("times"), "group_b.times", min_len=1, max_len=_MAX_SAMPLE_ROWS)
        e_b = _as_binary_array(gb.get("events"), "group_b.events")
        if t_a.size != e_a.size or t_b.size != e_b.size:
            return {"ok": False, "error": "times and events length mismatch within group_a or group_b"}
        if np.any(t_a < 0.0) or np.any(t_b < 0.0):
            return {"ok": False, "error": "Survival times must be non-negative"}
        label_a = str(ga.get("label", "group_a"))
        label_b = str(gb.get("label", "group_b"))
        two_sample = True
    else:
        times = _as_1d_float_array(params.get("times"), "times", min_len=1, max_len=_MAX_SAMPLE_ROWS)
        events = _as_binary_array(params.get("events"), "events")
        if times.size != events.size:
            return {"ok": False, "error": "times and events must have the same length"}
        if np.any(times < 0.0):
            return {"ok": False, "error": "Survival times must be non-negative"}

        if params.get("groups") is not None:
            raw_g = params["groups"]
            if not isinstance(raw_g, (list, tuple, np.ndarray)) or len(raw_g) != times.size:
                return {"ok": False, "error": "groups must be a sequence with the same length as times"}
            g_str = [str(v) for v in raw_g]
            uniq_g = sorted(set(g_str))
            if len(uniq_g) != 2:
                return {"ok": False, "error": f"Two-sample Log-Rank requires exactly 2 distinct groups, got {len(uniq_g)}"}
            label_a, label_b = uniq_g[0], uniq_g[1]
            mask_a = np.array([g == label_a for g in g_str], dtype=bool)
            mask_b = ~mask_a
            t_a, e_a = times[mask_a], events[mask_a]
            t_b, e_b = times[mask_b], events[mask_b]
            two_sample = True
        else:
            km = _km_single_curve(times, events, alpha)
            return {
                "ok": True,
                "op": "kaplan_meier_logrank",
                "two_sample": False,
                "alpha": alpha,
                **km,
            }

    assert two_sample
    km_a = _km_single_curve(t_a, e_a, alpha)
    km_b = _km_single_curve(t_b, e_b, alpha)

    # Exact Mantel-Haenszel Two-Sample Log-Rank Test
    all_t = np.concatenate([t_a, t_b])
    all_e = np.concatenate([e_a, e_b])
    event_times = np.unique(all_t[all_e == 1.0])

    O1 = 0.0
    E1 = 0.0
    O2 = 0.0
    E2 = 0.0
    V = 0.0
    for tv in event_times:
        n1 = float(np.sum(t_a >= tv))
        n2 = float(np.sum(t_b >= tv))
        n_tot = n1 + n2
        if n_tot <= 0.0:
            continue
        d1 = float(np.sum((t_a == tv) & (e_a == 1.0)))
        d2 = float(np.sum((t_b == tv) & (e_b == 1.0)))
        d_tot = d1 + d2
        e1_j = d_tot * (n1 / n_tot)
        O1 += d1
        E1 += e1_j
        O2 += d2
        E2 += d_tot - e1_j
        if n_tot > 1.0:
            V += (n1 * n2 * d_tot * (n_tot - d_tot)) / (n_tot * n_tot * (n_tot - 1.0))

    if V > 1e-15:
        chi2_stat = ((O1 - E1) ** 2) / V
        z_stat = (O1 - E1) / math.sqrt(V)
        p_val = math.erfc(math.sqrt(0.5 * chi2_stat))
    else:
        chi2_stat = 0.0
        z_stat = 0.0
        p_val = 1.0

    hr_mh: float | None = None
    if E1 > 1e-15 and O2 > 1e-15 and E2 > 1e-15:
        hr_mh = (O1 / E1) / (O2 / E2)

    return {
        "ok": True,
        "op": "kaplan_meier_logrank",
        "two_sample": True,
        "alpha": alpha,
        "groups": {
            label_a: km_a,
            label_b: km_b,
        },
        "log_rank_test": {
            "group_1": label_a,
            "group_2": label_b,
            "observed_1": O1,
            "expected_1": E1,
            "observed_2": O2,
            "expected_2": E2,
            "variance": V,
            "chi2_stat": chi2_stat,
            "df": 1,
            "z_stat": z_stat,
            "p_value": p_val,
            "significant_at_alpha": p_val < alpha,
            "hazard_ratio_1_vs_2_mh": hr_mh,
        },
    }


def solve_bayesian_and_survival(params: dict[str, Any]) -> dict[str, Any]:
    op = str(params.get("op", "")).lower().strip()
    if op in ("conjugate_bayes", "bayesian", "conjugate", "bayes_update", "beta_binomial", "gamma_poisson", "normal_normal", "dirichlet_multinomial"):
        if op in ("beta_binomial", "gamma_poisson", "normal_normal", "dirichlet_multinomial") and "family" not in params:
            params = {**params, "family": op}
        return _solve_conjugate_bayes(params)
    if op in ("kaplan_meier_logrank", "kaplan_meier", "log_rank", "logrank", "survival", "km_logrank"):
        return _solve_kaplan_meier_logrank(params)
    return {
        "ok": False,
        "error": (
            f"Unknown bayesian_and_survival op '{op}'; use conjugate_bayes or kaplan_meier_logrank"
        ),
    }


# ---------------------------------------------------------------------------
# Unified Dispatchers (matching optimization_graph_oracle & frontier_science_math_oracle)
# ---------------------------------------------------------------------------
def tool_data_dsp_causal_oracle(mode: str, params: dict[str, Any]) -> dict[str, Any]:
    """Direct mode/params dispatcher returning strictly finite JSON-safe results."""
    try:
        if not isinstance(params, dict):
            return {"ok": False, "error": "params must be a dictionary"}
        m = str(mode or "").lower().strip()
        if m == "dsp_spectral_filter":
            return _to_json_safe(solve_dsp_spectral_filter(params))
        if m == "causal_inference_econometrics":
            return _to_json_safe(solve_causal_inference_econometrics(params))
        if m == "timeseries_kalman_forecast":
            return _to_json_safe(solve_timeseries_kalman_forecast(params))
        if m == "bayesian_and_survival":
            return _to_json_safe(solve_bayesian_and_survival(params))
        return {
            "ok": False,
            "error": (
                f"Unknown data_dsp_causal_oracle mode '{mode}'; expected one of: "
                "dsp_spectral_filter, causal_inference_econometrics, "
                "timeseries_kalman_forecast, bayesian_and_survival"
            ),
        }
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def run_data_dsp_causal_oracle(args: dict[str, Any] | str) -> dict[str, Any]:
    """OpenAI tool-call dispatcher accepting {'mode': ..., 'params': ...} or JSON string."""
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

        return tool_data_dsp_causal_oracle(mode, params)
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
