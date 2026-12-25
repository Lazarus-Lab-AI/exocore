#!/usr/bin/env python3
"""ExoCore Scientific-Integrity Forensics, Our Goldbach Lean 4.36 Scheduler &
AlphaMorph Tri-State Gate, Y2038 Int32 Overflow Auditor, and LabAtlas/GMAtari
Benchmark Gate Engine.

Copyright (c) 2026 Lazarus Lab AI. MIT License.

100% clean-room original code, pure Python 3.13+ stdlib + NumPy ONLY
(`requires_scipy=False`), zero external network I/O, zero base-weight mutation
(`base_weight_mutation == 0.0`), `owner_sovereign == True`, and strict finite
RFC-8259 JSON (`allow_nan=False`) with fail-closed input validation.

Actions:
  1. `audit_rng_data_fabrication`: OpenResearch synthetic/seeded RNG
     data-fabrication forensics running exact/rounded & affine PRNG stream
     fingerprinting (`RandomState` & `default_rng` across default seeds),
     duplicate correlation/variance cluster anomaly detection, multi-order
     Benford first-digit chi-square testing, and terminal-digit uniformity
     chi-square testing with exact stdlib p-values.
  2. `schedule_goldbach_and_alphamorph_gate`:
       (a) Our Goldbach Lean 4.36 collaborative formal-proof scheduler with
           Kahn's topological DAG acyclicity verification, hard budget gates
           (`<= 128` aux modules, `<= 16 MiB` source, compile & kernel-check
           wall-time limits), and critical-path parallel worker wave scheduling.
       (b) AlphaMorph Epistemic Tri-State Verifier partitioning every candidate
           into strictly mutually exclusive `VERIFIED`, `DISPROVEN` (requiring
           concrete counterexample witness), or `UNESTABLISHED` (timeout or
           budget exhausted — never conflated with `DISPROVEN` or `VERIFIED`).
  3. `scan_y2038_int32_overflow`: Year-2038 signed 32-bit Unix timestamp
     overflow auditor scanning SQL DDL (MySQL/MariaDB `TIMESTAMP` vs safe
     `DATETIME`/`BIGINT`/PostgreSQL), config/certificate/TTL specs exceeding
     `2147483647` (`2038-01-19T03:14:07Z`), and JS/C/C++/Python source
     snippets, simulating exact signed 32-bit two's-complement wraparound and
     emitting concrete remediation patches.
  4. `audit_labatlas_and_gmatari`:
       (a) LabAtlas Observation-Completeness Gate auditing wet-lab / robotic
           execution logs against both apparatus actions and mandatory
           scientific observations, explicitly catching deceptive
           `HARDWARE_OK_OBSERVATION_MISSED` failures.
       (b) GMAtari Standardized RL Evaluator computing single-stream continuous
           reward-per-minute over final evaluation frames, exact geometric-mean
           aggregation with positive-domain validation, deterministic bootstrap
           95% confidence intervals, and seed-adequacy grading (`>= 10`
           publication standard, `>= 4` CI minimum).
  5. `self_cert`: End-to-end non-vacuous deterministic self-certification with
     adversarial fail-closed checks and SHA-256 receipt.
"""
from __future__ import annotations

import hashlib
import heapq
import json
import math
import re
from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np

ENGINE_ID = "scintegrity_goldbach_y2038_labatlas"
REQUIRES_SCIPY = False

_ACTIONS: tuple[str, ...] = (
    "audit_rng_data_fabrication",
    "schedule_goldbach_and_alphamorph_gate",
    "scan_y2038_int32_overflow",
    "audit_labatlas_and_gmatari",
    "self_cert",
)

# Hard fail-closed DoS bounds
_MAX_SERIES_LEN = 5000
_MAX_MAT_ROWS = 500
_MAX_MAT_COLS = 64
_MAX_CANDIDATE_SEEDS = 64
_MAX_PRNG_FINGERPRINT_LEN = 256
_MAX_MODULES_INPUT = 256
_GOLDBACH_HARD_MAX_AUX_MODULES = 128
_GOLDBACH_HARD_MAX_SOURCE_BYTES = 16 * 1024 * 1024  # 16 MiB
_MAX_WORKERS = 64
_MAX_ALPHAMORPH_CANDIDATES = 128
_MAX_ALPHAMORPH_CASES = 512
_MAX_GOLDBACH_N = 100_000
_MAX_SQL_DDL_BYTES = 131_072
_MAX_TIMESTAMPS = 256
_MAX_SNIPPETS = 64
_MAX_SNIPPET_BYTES = 65_536
_MAX_LAB_STEPS = 128
_MAX_LAB_EVENTS = 2048
_MAX_GMATARI_ENVS = 64
_MAX_GMATARI_SEEDS = 64
_MAX_GMATARI_FRAMES = 4096
_MAX_BOOTSTRAP = 5000
_MAX_STRING_LEN = 131_072

_INT32_MAX = 2_147_483_647
_INT32_MIN = -2_147_483_648
_EPOCH_ORIGIN = datetime(1970, 1, 1, tzinfo=timezone.utc)
_MIN_SAFE_EPOCH = -62_135_596_800  # 0001-01-01T00:00:00Z
_MAX_SAFE_EPOCH = 253_402_300_799  # 9999-12-31T23:59:59Z

_DEFAULT_PRNG_SEEDS: tuple[int, ...] = (42, 0, 1, 7, 123, 1234, 2024, 2025, 2026)

_TRAVERSAL_RE = re.compile(
    r"(?:\x00|(?:^|[/\\])\.\.(?:[/\\]|$)|^~/|(?:/|^)(?:etc/passwd|etc/shadow|proc/self)|^[A-Za-z]:\\)"
)
_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_.:/-]{1,128}$")
_STRICT_ID_RE = re.compile(r"^[A-Za-z0-9_.:-]{1,128}$")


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


def _validate_finite_json(value: Any, *, max_depth: int = 24, max_nodes: int = 100_000) -> None:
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
    max_len: int = _MAX_STRING_LEN,
    safe_id: bool = False,
) -> str:
    if type(val) is not str:
        raise ValueError(f"'{name}' must be a string")
    if len(val) > max_len:
        raise ValueError(f"'{name}' exceeds maximum length {max_len}")
    _check_no_traversal(val, name)
    if not allow_empty and not val.strip():
        raise ValueError(f"'{name}' must be a non-empty string")
    if safe_id:
        if ".." in val or "/" in val or "\\" in val or not _STRICT_ID_RE.match(val):
            raise ValueError(f"'{name}' contains invalid identifier characters")
    return val


# ---------------------------------------------------------------------------
# Action 1: OpenResearch Synthetic / Seeded RNG Data-Fabrication Forensics
# ---------------------------------------------------------------------------


def _chi2_survival_exact(chi2_stat: float, df: int) -> float:
    """Exact chi-square upper-tail p-value P(X >= chi2_stat) using stdlib math only."""
    if chi2_stat <= 0.0:
        return 1.0
    if df <= 0:
        raise ValueError("Degrees of freedom must be positive")
    z = 0.5 * chi2_stat
    log_z = math.log(z)
    if df % 2 == 0:
        k = df // 2
        total = 0.0
        for j in range(k):
            log_term = j * log_z - z - math.lgamma(j + 1.0)
            if log_term > -740.0:
                total += math.exp(log_term)
        return min(1.0, max(0.0, total))
    k = df // 2
    total = math.erfc(math.sqrt(z))
    for j in range(k):
        log_term = (j + 0.5) * log_z - z - math.lgamma(j + 1.5)
        if log_term > -740.0:
            total += math.exp(log_term)
    return min(1.0, max(0.0, total))


def _check_stream_against_prng(
    sample: np.ndarray,
    order_label: str,
    seeds: list[int],
    tol: float,
    affine_check: bool,
) -> list[dict[str, Any]]:
    """Compare observed vector against canonical NumPy RandomState & default_rng streams."""
    m = min(int(sample.size), _MAX_PRNG_FINGERPRINT_LEN)
    if m < 4:
        return []
    obs = sample[:m]
    obs_std = float(np.std(obs))
    matches: list[dict[str, Any]] = []

    for seed in seeds:
        rs_u = np.random.RandomState(seed).uniform(0.0, 1.0, size=m)
        rs_n = np.random.RandomState(seed).normal(0.0, 1.0, size=m)
        dg_u = np.random.default_rng(seed).random(m)
        dg_n = np.random.default_rng(seed).standard_normal(m)

        candidates = (
            ("RandomState.uniform", rs_u),
            ("RandomState.normal", rs_n),
            ("default_rng.random", dg_u),
            ("default_rng.standard_normal", dg_n),
        )
        for gen_name, stream in candidates:
            direct_err = float(np.max(np.abs(obs - stream)))
            if direct_err <= tol:
                matches.append({
                    "generator": gen_name,
                    "seed": seed,
                    "order": order_label,
                    "match_type": "exact_or_rounded",
                    "matched_length": m,
                    "max_abs_residual": _round_finite(direct_err, 8),
                    "pearson_r": 1.0,
                })
                continue

            if affine_check and m >= 8 and obs_std > 1e-10:
                s_std = float(np.std(stream))
                if s_std > 1e-10:
                    s_c = stream - float(np.mean(stream))
                    o_c = obs - float(np.mean(obs))
                    r_val = float(np.dot(s_c, o_c) / (m * s_std * obs_std))
                    if abs(r_val) >= 0.999995:
                        slope = float(np.dot(s_c, o_c) / max(float(np.dot(s_c, s_c)), 1e-15))
                        intercept = float(np.mean(obs)) - slope * float(np.mean(stream))
                        resid = float(np.max(np.abs(obs - (slope * stream + intercept))))
                        if resid <= tol * max(1.0, abs(slope)):
                            matches.append({
                                "generator": gen_name,
                                "seed": seed,
                                "order": order_label,
                                "match_type": "affine_rescaled",
                                "matched_length": m,
                                "fitted_slope": _round_finite(slope, 6),
                                "fitted_intercept": _round_finite(intercept, 6),
                                "max_abs_residual": _round_finite(resid, 8),
                                "pearson_r": _round_finite(r_val, 8),
                            })
    return matches


def _audit_correlation_anomalies(matrix: np.ndarray) -> dict[str, Any]:
    """Detect suspicious duplicate off-diagonal correlation pairs or identical variance ratios."""
    nrows, ncols = matrix.shape
    if nrows < 4 or ncols < 3:
        return {
            "applicable": False,
            "reason": "Requires at least 4 rows and 3 columns for pairwise correlation cluster analysis",
            "duplicate_correlation_count": 0,
            "duplicate_correlation_pairs": [],
            "identical_variance_pairs": [],
            "correlation_anomaly_detected": False,
        }

    variances = np.var(matrix, axis=0, ddof=1)
    stds = np.sqrt(np.maximum(variances, 0.0))
    centered = matrix - np.mean(matrix, axis=0, keepdims=True)
    cov = (centered.T @ centered) / max(nrows - 1, 1)

    pair_corrs: list[tuple[tuple[int, int], float]] = []
    for i in range(ncols):
        for j in range(i + 1, ncols):
            if stds[i] > 1e-12 and stds[j] > 1e-12:
                r = float(np.clip(cov[i, j] / (stds[i] * stds[j]), -1.0, 1.0))
            else:
                r = 0.0
            pair_corrs.append(((i, j), r))

    dup_corrs: list[dict[str, Any]] = []
    for a_idx in range(len(pair_corrs)):
        p1, r1 = pair_corrs[a_idx]
        if abs(r1) <= 0.05:
            continue
        for b_idx in range(a_idx + 1, len(pair_corrs)):
            p2, r2 = pair_corrs[b_idx]
            diff = abs(r1 - r2)
            if diff <= 1e-4:
                dup_corrs.append({
                    "pair_a": list(p1),
                    "pair_b": list(p2),
                    "r_a": _round_finite(r1, 6),
                    "r_b": _round_finite(r2, 6),
                    "abs_diff": _round_finite(diff, 8),
                })

    identical_vars: list[dict[str, Any]] = []
    for i in range(ncols):
        if variances[i] <= 1e-12:
            continue
        for j in range(i + 1, ncols):
            if variances[j] <= 1e-12:
                continue
            ratio = float(variances[i] / variances[j])
            if abs(ratio - 1.0) <= 1e-5:
                identical_vars.append({
                    "col_a": i,
                    "col_b": j,
                    "var_a": _round_finite(float(variances[i]), 6),
                    "var_b": _round_finite(float(variances[j]), 6),
                    "variance_ratio": _round_finite(ratio, 8),
                })

    # Flag if there are multiple duplicate correlation pairs or exact variance/column clones
    anomaly = len(dup_corrs) >= 2 or len(identical_vars) >= 2 or (len(dup_corrs) >= 1 and len(identical_vars) >= 1)
    return {
        "applicable": True,
        "num_columns": ncols,
        "num_off_diagonal_pairs": len(pair_corrs),
        "duplicate_correlation_count": len(dup_corrs),
        "duplicate_correlation_pairs": dup_corrs[:20],
        "identical_variance_count": len(identical_vars),
        "identical_variance_pairs": identical_vars[:20],
        "correlation_anomaly_detected": anomaly,
    }


def _benford_and_terminal_digit_tests(flat: np.ndarray) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run Benford first-digit chi-square test (multi-order guard) and terminal-digit uniformity test."""
    abs_vals = np.abs(flat)
    pos = abs_vals[abs_vals > 1e-12]

    # 1. Benford First-Digit Test
    if pos.size >= 25:
        decades = math.log10(float(np.max(pos)) / float(np.min(pos)))
    else:
        decades = 0.0
    benford_applicable = bool(pos.size >= 25 and decades >= 1.5)
    counts_b = [0] * 9
    for v in pos.tolist():
        first_ch = f"{v:.12e}"[0]
        if "1" <= first_ch <= "9":
            counts_b[int(first_ch) - 1] += 1
    n_b = sum(counts_b)
    if n_b > 0:
        expected_b = [n_b * math.log10(1.0 + 1.0 / d) for d in range(1, 10)]
        chi2_b = sum(((counts_b[i] - expected_b[i]) ** 2) / expected_b[i] for i in range(9))
        p_b = _chi2_survival_exact(chi2_b, 8)
    else:
        chi2_b = 0.0
        p_b = 1.0

    benford_report = {
        "applicable": benford_applicable,
        "positive_sample_size": n_b,
        "order_of_magnitude_span": _round_finite(decades, 4),
        "observed_counts_1_to_9": counts_b,
        "chi2_stat": _round_finite(chi2_b, 6),
        "df": 8,
        "p_value": _round_finite(p_b, 8),
        "anomaly_detected": bool(benford_applicable and p_b < 0.001),
    }

    # 2. Terminal-Digit Uniformity Test (0..9)
    n_t = int(flat.size)
    if n_t < 20:
        terminal_report = {
            "applicable": False,
            "sample_size": n_t,
            "reason": "Requires at least 20 observations for terminal-digit uniformity test",
            "chi2_stat": 0.0,
            "df": 9,
            "p_value": 1.0,
            "anomaly_detected": False,
        }
        return benford_report, terminal_report

    # Infer observed decimal precision up to 6 places
    dec_lengths: list[int] = []
    for v in abs_vals.tolist():
        s = f"{v:.6f}".rstrip("0")
        if "." in s:
            frac = s.split(".", 1)[1]
            if frac:
                dec_lengths.append(len(frac))
    scale_dec = max(dec_lengths) if dec_lengths else 0
    scale_dec = min(scale_dec, 6)
    mult = 10 ** scale_dec
    counts_t = [0] * 10
    for v in abs_vals.tolist():
        digit = int(round(v * mult)) % 10
        counts_t[digit] += 1
    expected_t = n_t / 10.0
    chi2_t = sum(((c - expected_t) ** 2) / expected_t for c in counts_t)
    p_t = _chi2_survival_exact(chi2_t, 9)

    terminal_report = {
        "applicable": True,
        "sample_size": n_t,
        "inferred_decimal_places": scale_dec,
        "observed_counts_0_to_9": counts_t,
        "chi2_stat": _round_finite(chi2_t, 6),
        "df": 9,
        "p_value": _round_finite(p_t, 8),
        "anomaly_detected": bool(p_t < 0.001),
    }
    return benford_report, terminal_report


def _audit_rng_data_fabrication(params: dict[str, Any]) -> dict[str, Any]:
    allowed = frozenset({
        "series",
        "matrix",
        "candidate_seeds",
        "decimal_tolerance",
        "affine_check",
    })
    _reject_unknown_keys(params, allowed, "audit_rng_data_fabrication")

    has_series = "series" in params and params["series"] is not None
    has_matrix = "matrix" in params and params["matrix"] is not None
    if not has_series and not has_matrix:
        raise ValueError("Provide either 'series' (1D list) or 'matrix' (2D list)")
    if has_series and has_matrix:
        raise ValueError("Provide only one of 'series' or 'matrix', not both")

    if "candidate_seeds" in params:
        raw_seeds = params["candidate_seeds"]
        if type(raw_seeds) is not list or not (1 <= len(raw_seeds) <= _MAX_CANDIDATE_SEEDS):
            raise ValueError(f"'candidate_seeds' must be a list of 1 to {_MAX_CANDIDATE_SEEDS} integers")
        seeds = [_require_int(s, f"candidate_seeds[{i}]", min_val=0, max_val=(1 << 32) - 1) for i, s in enumerate(raw_seeds)]
    else:
        seeds = list(_DEFAULT_PRNG_SEEDS)

    tol = _require_float(params.get("decimal_tolerance", 5e-4), "decimal_tolerance", min_val=1e-12, max_val=1e-2)
    affine_check = _require_bool(params.get("affine_check", True), "affine_check")

    matrix_arr: np.ndarray | None = None
    if has_series:
        raw_s = params["series"]
        if type(raw_s) is not list or not (4 <= len(raw_s) <= _MAX_SERIES_LEN):
            raise ValueError(f"'series' must be a list of 4 to {_MAX_SERIES_LEN} finite numbers")
        flat = np.array([_require_float(v, f"series[{i}]") for i, v in enumerate(raw_s)], dtype=np.float64)
    else:
        raw_m = params["matrix"]
        if type(raw_m) is not list or not (2 <= len(raw_m) <= _MAX_MAT_ROWS):
            raise ValueError(f"'matrix' must have 2 to {_MAX_MAT_ROWS} rows")
        if type(raw_m[0]) is not list or not (2 <= len(raw_m[0]) <= _MAX_MAT_COLS):
            raise ValueError(f"'matrix' must have 2 to {_MAX_MAT_COLS} columns")
        ncols = len(raw_m[0])
        rows: list[list[float]] = []
        for r_idx, row in enumerate(raw_m):
            if type(row) is not list or len(row) != ncols:
                raise ValueError(f"'matrix[{r_idx}]' must have length {ncols}")
            rows.append([_require_float(v, f"matrix[{r_idx}][{c_idx}]") for c_idx, v in enumerate(row)])
        matrix_arr = np.array(rows, dtype=np.float64)
        flat = matrix_arr.ravel(order="C")

    # (a) Seeded PRNG Fingerprinting
    prng_matches = _check_stream_against_prng(flat, "row_major", seeds, tol, affine_check)
    if matrix_arr is not None:
        if not prng_matches:
            prng_matches.extend(
                _check_stream_against_prng(matrix_arr.ravel(order="F"), "col_major", seeds, tol, affine_check)
            )
        if not prng_matches:
            for c_idx in range(min(matrix_arr.shape[1], 12)):
                col_matches = _check_stream_against_prng(matrix_arr[:, c_idx], f"col_{c_idx}", seeds, tol, affine_check)
                prng_matches.extend(col_matches)
                if len(prng_matches) >= 8:
                    break

    # (b) Duplicate Correlation / Variance Cluster Anomaly
    if matrix_arr is not None:
        corr_report = _audit_correlation_anomalies(matrix_arr)
    else:
        corr_report = {
            "applicable": False,
            "reason": "1D series supplied; 2D matrix required for pairwise correlation analysis",
            "duplicate_correlation_count": 0,
            "duplicate_correlation_pairs": [],
            "identical_variance_pairs": [],
            "correlation_anomaly_detected": False,
        }

    # (c) Benford First-Digit & Terminal-Digit Uniformity Tests
    benford_report, terminal_report = _benford_and_terminal_digit_tests(flat)

    # (d) Integrity Verdict
    if prng_matches:
        verdict = "SEEDED_RNG_FABRICATION_DETECTED"
    elif (
        corr_report["correlation_anomaly_detected"]
        or benford_report["anomaly_detected"]
        or terminal_report["anomaly_detected"]
    ):
        verdict = "SUSPICIOUS_ANOMALY"
    else:
        verdict = "CLEAN"

    witness_summary: dict[str, Any] = {
        "verdict": verdict,
        "prng_seed_collisions": len(prng_matches),
        "matched_seeds": sorted({int(m["seed"]) for m in prng_matches}),
        "correlation_anomaly": corr_report["correlation_anomaly_detected"],
        "benford_anomaly": benford_report["anomaly_detected"],
        "terminal_digit_anomaly": terminal_report["anomaly_detected"],
    }

    return {
        "verdict": verdict,
        "input_shape": list(matrix_arr.shape) if matrix_arr is not None else [int(flat.size)],
        "seeds_tested": seeds,
        "prng_fingerprinting": {
            "fabrication_detected": bool(prng_matches),
            "collision_count": len(prng_matches),
            "witnesses": prng_matches[:16],
        },
        "correlation_cluster_audit": corr_report,
        "benford_first_digit_test": benford_report,
        "terminal_digit_uniformity_test": terminal_report,
        "witness_sha256": _sha256(witness_summary),
    }


# ---------------------------------------------------------------------------
# Action 2: Our Goldbach Lean 4.36 Scheduler & AlphaMorph Tri-State Gate
# ---------------------------------------------------------------------------


def _schedule_goldbach_lean_dag(cfg: dict[str, Any]) -> dict[str, Any]:
    allowed = frozenset({"modules", "num_workers", "budget"})
    _reject_unknown_keys(cfg, allowed, "goldbach_dag")

    raw_mods = cfg.get("modules")
    if type(raw_mods) is not list or not (1 <= len(raw_mods) <= _MAX_MODULES_INPUT):
        raise ValueError(f"'goldbach_dag.modules' must be a list of 1 to {_MAX_MODULES_INPUT} module objects")
    num_workers = _require_int(cfg.get("num_workers", 4), "goldbach_dag.num_workers", min_val=1, max_val=_MAX_WORKERS)

    raw_budget = cfg.get("budget", {})
    if type(raw_budget) is not dict:
        raise ValueError("'goldbach_dag.budget' must be an object")
    _reject_unknown_keys(
        raw_budget,
        frozenset({
            "max_aux_modules",
            "max_total_source_bytes",
            "max_compile_wall_sec",
            "max_kernel_check_wall_sec",
        }),
        "goldbach_dag.budget",
    )
    max_aux = _require_int(
        raw_budget.get("max_aux_modules", _GOLDBACH_HARD_MAX_AUX_MODULES),
        "budget.max_aux_modules",
        min_val=0,
        max_val=_GOLDBACH_HARD_MAX_AUX_MODULES,
    )
    max_src_bytes = _require_int(
        raw_budget.get("max_total_source_bytes", _GOLDBACH_HARD_MAX_SOURCE_BYTES),
        "budget.max_total_source_bytes",
        min_val=1,
        max_val=_GOLDBACH_HARD_MAX_SOURCE_BYTES,
    )
    max_compile_wall = _require_float(
        raw_budget.get("max_compile_wall_sec", 1800.0),
        "budget.max_compile_wall_sec",
        min_val=0.1,
        max_val=86400.0,
    )
    max_kernel_wall = _require_float(
        raw_budget.get("max_kernel_check_wall_sec", 300.0),
        "budget.max_kernel_check_wall_sec",
        min_val=0.1,
        max_val=86400.0,
    )

    modules: dict[str, dict[str, Any]] = {}
    for idx, mod in enumerate(raw_mods):
        if type(mod) is not dict:
            raise ValueError(f"'modules[{idx}]' must be an object")
        _reject_unknown_keys(
            mod,
            frozenset({"module_id", "is_main", "source_bytes", "compile_sec", "kernel_check_sec", "dependencies"}),
            f"modules[{idx}]",
        )
        mid = _require_str(mod.get("module_id"), f"modules[{idx}].module_id", safe_id=True)
        if mid in modules:
            raise ValueError(f"Duplicate module_id {mid!r}")
        is_main = _require_bool(mod.get("is_main", False), f"modules[{idx}].is_main")
        src_bytes = _require_int(mod.get("source_bytes"), f"modules[{idx}].source_bytes", min_val=0, max_val=1 << 28)
        comp_s = _require_float(mod.get("compile_sec"), f"modules[{idx}].compile_sec", min_val=0.0, max_val=86400.0)
        kern_s = _require_float(mod.get("kernel_check_sec"), f"modules[{idx}].kernel_check_sec", min_val=0.0, max_val=86400.0)
        raw_deps = mod.get("dependencies", [])
        if type(raw_deps) is not list or len(raw_deps) > _MAX_MODULES_INPUT:
            raise ValueError(f"'modules[{idx}].dependencies' must be a list of module_id strings")
        deps = [_require_str(d, f"modules[{idx}].dependencies[{j}]", safe_id=True) for j, d in enumerate(raw_deps)]
        if mid in deps:
            raise ValueError(f"Module {mid!r} cannot depend on itself")
        modules[mid] = {
            "module_id": mid,
            "is_main": is_main,
            "source_bytes": src_bytes,
            "compile_sec": comp_s,
            "kernel_check_sec": kern_s,
            "total_sec": comp_s + kern_s,
            "dependencies": sorted(set(deps)),
        }

    # Validate all referenced dependencies exist
    missing_deps: list[dict[str, str]] = []
    for mid, mdata in modules.items():
        for dep in mdata["dependencies"]:
            if dep not in modules:
                missing_deps.append({"module_id": mid, "missing_dependency": dep})
    if missing_deps:
        raise ValueError(f"Undefined module dependencies: {missing_deps[:5]}")

    # Hard structural budgets
    aux_count = sum(1 for m in modules.values() if not m["is_main"])
    total_bytes = sum(int(m["source_bytes"]) for m in modules.values())

    # Kahn's topological sort for exact DAG acyclicity + wave levels
    in_deg: dict[str, int] = {mid: len(m["dependencies"]) for mid, m in modules.items()}
    children: dict[str, list[str]] = {mid: [] for mid in modules}
    for mid, m in modules.items():
        for dep in m["dependencies"]:
            children[dep].append(mid)
    for mid in children:
        children[mid].sort()

    ready_heap = sorted(mid for mid, deg in in_deg.items() if deg == 0)
    heapq.heapify(ready_heap)
    topo_order: list[str] = []
    while ready_heap:
        cur = heapq.heappop(ready_heap)
        topo_order.append(cur)
        for ch in children[cur]:
            in_deg[ch] -= 1
            if in_deg[ch] == 0:
                heapq.heappush(ready_heap, ch)

    dag_acyclic = len(topo_order) == len(modules)
    if not dag_acyclic:
        cycle_nodes = sorted(mid for mid, deg in in_deg.items() if deg > 0)
        return {
            "lean_version": "4.36",
            "status": "REJECTED_CYCLE",
            "dag_acyclic": False,
            "schedule_admissible": False,
            "cycle_participant_modules": cycle_nodes,
            "aux_module_count": aux_count,
            "total_source_bytes": total_bytes,
            "budget_violations": ["DAG contains a dependency cycle"],
        }

    # Compute topological wave depth & exact critical-path DP (forward & backward tail lengths)
    wave_of: dict[str, int] = {}
    cp_dist: dict[str, float] = {}
    cp_pred: dict[str, str | None] = {}
    for mid in topo_order:
        deps = modules[mid]["dependencies"]
        if not deps:
            wave_of[mid] = 0
            cp_dist[mid] = modules[mid]["total_sec"]
            cp_pred[mid] = None
        else:
            wave_of[mid] = 1 + max(wave_of[d] for d in deps)
            best_dep = max(deps, key=lambda d: (cp_dist[d], d))
            cp_dist[mid] = cp_dist[best_dep] + modules[mid]["total_sec"]
            cp_pred[mid] = best_dep

    tail_len: dict[str, float] = {}
    for mid in reversed(topo_order):
        ch_list = children[mid]
        tail_len[mid] = modules[mid]["total_sec"] + (max(tail_len[c] for c in ch_list) if ch_list else 0.0)

    cp_end = max(topo_order, key=lambda m: (cp_dist[m], m))
    cp_path: list[str] = []
    cur_p: str | None = cp_end
    while cur_p is not None:
        cp_path.append(cur_p)
        cur_p = cp_pred[cur_p]
    cp_path.reverse()

    # Priority list-scheduling simulation across `num_workers` parallel workers
    def _simulate_parallel(duration_key: str) -> tuple[float, list[dict[str, Any]]]:
        rem_deps = {mid: len(modules[mid]["dependencies"]) for mid in modules}
        dep_ready_at = {mid: 0.0 for mid in modules}
        # Track available modules as (ready_time, -priority, mid)
        available: list[str] = [mid for mid, deg in rem_deps.items() if deg == 0]
        worker_free = [0.0] * num_workers
        scheduled: list[dict[str, Any]] = []
        done_count = 0

        while done_count < len(modules):
            # Pick module that can start soonest; break ties by highest critical-path tail length
            best_choice: tuple[float, float, str, int] | None = None
            for mid in available:
                # Choose worker minimizing start time (break ties by worker index)
                best_w = min(range(num_workers), key=lambda w: (max(worker_free[w], dep_ready_at[mid]), w))
                start_t = max(worker_free[best_w], dep_ready_at[mid])
                key = (start_t, -tail_len[mid], mid, best_w)
                if best_choice is None or key < best_choice:
                    best_choice = key
            assert best_choice is not None
            start_t, _, chosen_mid, chosen_w = best_choice
            available.remove(chosen_mid)
            dur = float(modules[chosen_mid][duration_key])
            end_t = start_t + dur
            worker_free[chosen_w] = end_t
            done_count += 1
            scheduled.append({
                "module_id": chosen_mid,
                "wave_index": wave_of[chosen_mid],
                "worker_id": chosen_w,
                "start_sec": _round_finite(start_t, 4),
                "end_sec": _round_finite(end_t, 4),
                "duration_sec": _round_finite(dur, 4),
            })
            for ch in children[chosen_mid]:
                rem_deps[ch] -= 1
                if end_t > dep_ready_at[ch]:
                    dep_ready_at[ch] = end_t
                if rem_deps[ch] == 0:
                    available.append(ch)
        return (max(worker_free) if worker_free else 0.0), scheduled

    total_makespan, full_schedule = _simulate_parallel("total_sec")
    compile_makespan, _ = _simulate_parallel("compile_sec")
    kernel_makespan, _ = _simulate_parallel("kernel_check_sec")

    # Group waves for clean reporting
    max_wave = max(wave_of.values()) if wave_of else 0
    waves: list[dict[str, Any]] = []
    for w_idx in range(max_wave + 1):
        w_mods = sorted(mid for mid, wv in wave_of.items() if wv == w_idx)
        waves.append({
            "wave_index": w_idx,
            "modules": w_mods,
            "wave_compile_sum_sec": _round_finite(sum(modules[m]["compile_sec"] for m in w_mods), 4),
            "wave_kernel_sum_sec": _round_finite(sum(modules[m]["kernel_check_sec"] for m in w_mods), 4),
        })

    violations: list[str] = []
    if aux_count > max_aux:
        violations.append(f"aux_module_count={aux_count} exceeds hard budget max_aux_modules={max_aux}")
    if total_bytes > max_src_bytes:
        violations.append(f"total_source_bytes={total_bytes} exceeds hard budget max_total_source_bytes={max_src_bytes}")
    if compile_makespan > max_compile_wall:
        violations.append(
            f"compile_wall_sec={_round_finite(compile_makespan, 3)} exceeds budget {max_compile_wall}"
        )
    if kernel_makespan > max_kernel_wall:
        violations.append(
            f"kernel_check_wall_sec={_round_finite(kernel_makespan, 3)} exceeds budget {max_kernel_wall}"
        )

    serial_work = sum(float(m["total_sec"]) for m in modules.values())
    admissible = len(violations) == 0

    return {
        "lean_version": "4.36",
        "status": "SCHEDULED_ADMISSIBLE" if admissible else "REJECTED_BUDGET_VIOLATION",
        "dag_acyclic": True,
        "schedule_admissible": admissible,
        "num_modules": len(modules),
        "aux_module_count": aux_count,
        "max_aux_modules_budget": max_aux,
        "total_source_bytes": total_bytes,
        "max_source_bytes_budget": max_src_bytes,
        "num_workers": num_workers,
        "topological_order": topo_order,
        "critical_path_modules": cp_path,
        "critical_path_eta_sec": _round_finite(cp_dist[cp_end], 4),
        "scheduled_total_makespan_sec": _round_finite(total_makespan, 4),
        "scheduled_compile_wall_sec": _round_finite(compile_makespan, 4),
        "scheduled_kernel_check_wall_sec": _round_finite(kernel_makespan, 4),
        "serial_total_work_sec": _round_finite(serial_work, 4),
        "parallel_speedup": _round_finite(serial_work / max(total_makespan, 1e-9), 4),
        "waves": waves,
        "worker_assignments": full_schedule,
        "budget_violations": violations,
    }


def _is_prime_steps(n: int, step_budget: int) -> tuple[bool | None, int]:
    """Deterministic trial primality check bounded strictly by step_budget."""
    steps = 1
    if n < 2:
        return False, steps
    if n in (2, 3):
        return True, steps
    if n % 2 == 0 or n % 3 == 0:
        return False, steps
    limit = math.isqrt(n)
    d = 5
    while d <= limit:
        steps += 1
        if steps > step_budget:
            return None, steps
        if n % d == 0 or n % (d + 2) == 0:
            return False, steps
        d += 6
    return True, steps


def _eval_alphamorph_candidates(raw_candidates: Any) -> dict[str, Any]:
    if type(raw_candidates) is not list or not (1 <= len(raw_candidates) <= _MAX_ALPHAMORPH_CANDIDATES):
        raise ValueError(
            f"'alphamorph_candidates' must be a list of 1 to {_MAX_ALPHAMORPH_CANDIDATES} candidate objects"
        )

    evaluated: list[dict[str, Any]] = []
    verified_ids: list[str] = []
    disproven_ids: list[str] = []
    unestablished_ids: list[str] = []

    for idx, cand in enumerate(raw_candidates):
        if type(cand) is not dict:
            raise ValueError(f"'alphamorph_candidates[{idx}]' must be an object")
        _reject_unknown_keys(
            cand,
            frozenset({
                "candidate_id",
                "claim",
                "evaluator",
                "test_cases",
                "max_steps_budget",
                "domain_exhausted",
                "budget_exhausted",
                "timed_out",
                "lhs_coeffs",
                "rhs_coeffs",
            }),
            f"alphamorph_candidates[{idx}]",
        )
        cid = _require_str(cand.get("candidate_id"), f"alphamorph_candidates[{idx}].candidate_id", safe_id=True)
        claim = _require_str(cand.get("claim", cid), f"alphamorph_candidates[{idx}].claim")
        ev_mode = _require_str(cand.get("evaluator", "explicit_cases"), f"alphamorph_candidates[{idx}].evaluator", safe_id=True)

        state: str
        witness: dict[str, Any] | None = None
        cases_passed = 0
        cases_total = 0
        steps_used = 0
        reason = ""

        if ev_mode == "goldbach_even_decomposition":
            raw_cases = cand.get("test_cases")
            if type(raw_cases) is not list or not (1 <= len(raw_cases) <= _MAX_ALPHAMORPH_CASES):
                raise ValueError(f"'{cid}.test_cases' must be a list of 1 to {_MAX_ALPHAMORPH_CASES} integers")
            max_steps = _require_int(cand.get("max_steps_budget", 5000), f"{cid}.max_steps_budget", min_val=1, max_val=200_000)
            domain_exhausted = _require_bool(cand.get("domain_exhausted", True), f"{cid}.domain_exhausted")
            cases_total = len(raw_cases)
            budget_hit = False
            for c_i, n_raw in enumerate(raw_cases):
                n_val = _require_int(n_raw, f"{cid}.test_cases[{c_i}]", min_val=1, max_val=_MAX_GOLDBACH_N)
                if n_val < 4 or n_val % 2 != 0:
                    witness = {
                        "case_id": f"case_{c_i}",
                        "input": n_val,
                        "expected": "even integer >= 4 expressible as p + q (both prime)",
                        "observed": f"invalid_or_odd_input={n_val}",
                    }
                    break
                found_pair = False
                for p in range(2, n_val // 2 + 1):
                    if steps_used >= max_steps:
                        budget_hit = True
                        break
                    p_ok, s1 = _is_prime_steps(p, max_steps - steps_used)
                    steps_used += s1
                    if p_ok is None:
                        budget_hit = True
                        break
                    if not p_ok:
                        continue
                    q = n_val - p
                    q_ok, s2 = _is_prime_steps(q, max_steps - steps_used)
                    steps_used += s2
                    if q_ok is None:
                        budget_hit = True
                        break
                    if q_ok:
                        found_pair = True
                        break
                if budget_hit:
                    break
                if not found_pair:
                    witness = {
                        "case_id": f"case_{c_i}",
                        "input": n_val,
                        "expected": "prime pair (p, q) with p + q == n",
                        "observed": "no_prime_pair_found",
                    }
                    break
                cases_passed += 1

            if witness is not None:
                state = "DISPROVEN"
                reason = "Concrete counterexample disproved claim"
            elif budget_hit or not domain_exhausted:
                state = "UNESTABLISHED"
                reason = (
                    f"Step budget ({max_steps}) exhausted after {cases_passed}/{cases_total} cases"
                    if budget_hit
                    else "Finite sample passed but domain_exhausted=False"
                )
            else:
                state = "VERIFIED"
                reason = f"All {cases_passed}/{cases_total} bounded Goldbach decompositions verified"

        elif ev_mode == "polynomial_identity":
            lhs = cand.get("lhs_coeffs")
            rhs = cand.get("rhs_coeffs")
            if type(lhs) is not list or type(rhs) is not list or not lhs or not rhs or len(lhs) > 64 or len(rhs) > 64:
                raise ValueError(f"'{cid}' requires non-empty lhs_coeffs and rhs_coeffs (<= 64 terms)")
            lhs_f = [_require_float(v, f"{cid}.lhs_coeffs[{i}]") for i, v in enumerate(lhs)]
            rhs_f = [_require_float(v, f"{cid}.rhs_coeffs[{i}]") for i, v in enumerate(rhs)]
            max_deg = max(len(lhs_f), len(rhs_f))
            # Check over deg + 1 deterministic probe points (exact uniqueness for polynomials!)
            xs = [float(k - max_deg // 2) * 0.5 for k in range(max_deg + 1)]
            cases_total = len(xs)
            for c_i, xv in enumerate(xs):
                steps_used += 1
                lv = sum(c * (xv ** p) for p, c in enumerate(lhs_f))
                rv = sum(c * (xv ** p) for p, c in enumerate(rhs_f))
                if abs(lv - rv) > 1e-9:
                    witness = {
                        "case_id": f"x_probe_{c_i}",
                        "input": _round_finite(xv, 6),
                        "expected": _round_finite(rv, 8),
                        "observed": _round_finite(lv, 8),
                    }
                    break
                cases_passed += 1
            if witness is not None:
                state = "DISPROVEN"
                reason = "Polynomial evaluation diverged at concrete probe point"
            else:
                state = "VERIFIED"
                reason = f"Identity verified across {cases_total} >= deg+1 exact evaluation points"

        elif ev_mode == "explicit_cases":
            raw_cases = cand.get("test_cases")
            if type(raw_cases) is not list or not (1 <= len(raw_cases) <= _MAX_ALPHAMORPH_CASES):
                raise ValueError(f"'{cid}.test_cases' must be a non-empty list (<= {_MAX_ALPHAMORPH_CASES})")
            domain_exhausted = _require_bool(cand.get("domain_exhausted", True), f"{cid}.domain_exhausted")
            flag_budget = _require_bool(cand.get("budget_exhausted", False), f"{cid}.budget_exhausted")
            flag_timeout = _require_bool(cand.get("timed_out", False), f"{cid}.timed_out")
            cases_total = len(raw_cases)
            had_incomplete = flag_budget or flag_timeout

            for c_i, tc in enumerate(raw_cases):
                if type(tc) is not dict:
                    raise ValueError(f"'{cid}.test_cases[{c_i}]' must be an object")
                _reject_unknown_keys(
                    tc,
                    frozenset({"case_id", "input", "status", "expected", "observed", "note"}),
                    f"{cid}.test_cases[{c_i}]",
                )
                tc_id = _require_str(tc.get("case_id", f"case_{c_i}"), f"{cid}.test_cases[{c_i}].case_id", safe_id=True)
                st = _require_str(tc.get("status"), f"{cid}.test_cases[{c_i}].status", safe_id=True)
                if st not in ("pass", "fail", "timeout", "budget_exhausted"):
                    raise ValueError(f"Invalid test case status {st!r}")
                steps_used += 1
                if st == "fail":
                    if witness is None:
                        witness = {
                            "case_id": tc_id,
                            "input": tc.get("input"),
                            "expected": tc.get("expected"),
                            "observed": tc.get("observed"),
                        }
                elif st in ("timeout", "budget_exhausted"):
                    had_incomplete = True
                else:
                    cases_passed += 1

            if witness is not None:
                state = "DISPROVEN"
                reason = "Explicit failing case provides concrete counterexample witness"
            elif had_incomplete or not domain_exhausted or cases_passed < cases_total:
                state = "UNESTABLISHED"
                reason = "Timeout, budget exhaustion, or incomplete domain coverage (never conflated with DISPROVEN)"
            else:
                state = "VERIFIED"
                reason = f"All {cases_passed}/{cases_total} cases passed with complete domain coverage"
        else:
            raise ValueError(
                f"Unsupported AlphaMorph evaluator {ev_mode!r}; expected goldbach_even_decomposition, "
                "polynomial_identity, or explicit_cases"
            )

        if state == "DISPROVEN":
            assert witness is not None
            witness["witness_sha256"] = _sha256(witness)
            disproven_ids.append(cid)
        elif state == "VERIFIED":
            verified_ids.append(cid)
        else:
            unestablished_ids.append(cid)

        evaluated.append({
            "candidate_id": cid,
            "claim": claim,
            "evaluator": ev_mode,
            "epistemic_state": state,
            "cases_passed": cases_passed,
            "cases_total": cases_total,
            "steps_used": steps_used,
            "counterexample_witness": witness,
            "reason": reason,
        })

    # Verify strict mutually exclusive tri-state partition + witness invariant
    s_v, s_d, s_u = set(verified_ids), set(disproven_ids), set(unestablished_ids)
    disjoint = len(s_v & s_d) == 0 and len(s_v & s_u) == 0 and len(s_d & s_u) == 0
    exhaustive = (len(verified_ids) + len(disproven_ids) + len(unestablished_ids)) == len(evaluated)
    all_disproven_have_witness = all(
        e["counterexample_witness"] is not None for e in evaluated if e["epistemic_state"] == "DISPROVEN"
    )
    no_unestablished_conflated = all(
        e["counterexample_witness"] is None for e in evaluated if e["epistemic_state"] == "UNESTABLISHED"
    )

    return {
        "total_candidates": len(evaluated),
        "counts": {
            "VERIFIED": len(verified_ids),
            "DISPROVEN": len(disproven_ids),
            "UNESTABLISHED": len(unestablished_ids),
        },
        "verified_ids": verified_ids,
        "disproven_ids": disproven_ids,
        "unestablished_ids": unestablished_ids,
        "epistemic_partition_valid": bool(disjoint and exhaustive and all_disproven_have_witness and no_unestablished_conflated),
        "all_disproven_carry_witness": all_disproven_have_witness,
        "candidates": evaluated,
    }


def _schedule_goldbach_and_alphamorph_gate(params: dict[str, Any]) -> dict[str, Any]:
    allowed = frozenset({"goldbach_dag", "alphamorph_candidates"})
    _reject_unknown_keys(params, allowed, "schedule_goldbach_and_alphamorph_gate")

    has_dag = "goldbach_dag" in params and params["goldbach_dag"] is not None
    has_am = "alphamorph_candidates" in params and params["alphamorph_candidates"] is not None
    if not has_dag and not has_am:
        raise ValueError("Provide at least one of 'goldbach_dag' or 'alphamorph_candidates'")

    goldbach_res = None
    if has_dag:
        if type(params["goldbach_dag"]) is not dict:
            raise ValueError("'goldbach_dag' must be an object")
        goldbach_res = _schedule_goldbach_lean_dag(params["goldbach_dag"])

    alphamorph_res = None
    if has_am:
        alphamorph_res = _eval_alphamorph_candidates(params["alphamorph_candidates"])

    return {
        "goldbach_scheduler": goldbach_res,
        "alphamorph_tristate_verifier": alphamorph_res,
    }


# ---------------------------------------------------------------------------
# Action 3: Year-2038 Signed 32-Bit Unix Timestamp Overflow Auditor
# ---------------------------------------------------------------------------


def _epoch_to_iso_utc(ts: int) -> str:
    if not (_MIN_SAFE_EPOCH <= ts <= _MAX_SAFE_EPOCH):
        raise ValueError(f"Epoch {ts} outside safe UTC calendar range [{_MIN_SAFE_EPOCH}, {_MAX_SAFE_EPOCH}]")
    dt = _EPOCH_ORIGIN + timedelta(seconds=ts)
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_iso_to_epoch(iso_str: str, name: str) -> int:
    s = _require_str(iso_str, name, max_len=64).strip()
    if s.endswith("Z"):
        s_norm = s[:-1] + "+00:00"
    elif re.match(r"^\d{4}-\d{2}-\d{2}$", s):
        s_norm = s + "T00:00:00+00:00"
    else:
        s_norm = s
    try:
        dt = datetime.fromisoformat(s_norm)
    except ValueError as exc:
        raise ValueError(f"Invalid ISO-8601 timestamp in '{name}': {iso_str!r}") from exc
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    else:
        dt = dt.astimezone(timezone.utc)
    delta = dt - _EPOCH_ORIGIN
    return int(delta.days * 86400 + delta.seconds)


def _simulate_int32_wrap(ts: int) -> dict[str, Any]:
    """Simulate exact signed 32-bit two's-complement epoch wraparound."""
    wrapped = ((ts + (1 << 31)) % (1 << 32)) - (1 << 31)
    overflows = ts > _INT32_MAX or ts < _INT32_MIN
    return {
        "original_epoch": ts,
        "original_iso_utc": _epoch_to_iso_utc(ts),
        "int32_max_epoch": _INT32_MAX,
        "int32_max_iso_utc": "2038-01-19T03:14:07Z",
        "overflows_signed_int32": overflows,
        "wrapped_int32_epoch": wrapped,
        "wrapped_iso_utc": _epoch_to_iso_utc(wrapped),
        "wraps_to_negative_pre_1970": wrapped < 0,
        "y2038_boundary_wrap_iso_utc": "1901-12-13T20:45:52Z",
        "delta_seconds": wrapped - ts,
    }


_CREATE_TABLE_RE = re.compile(
    r"CREATE\s+TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?[`\"']?([A-Za-z_][A-Za-z0-9_]*)[`\"']?\s*\((.*?)\)\s*;",
    re.IGNORECASE | re.DOTALL,
)
_MYSQL_TS_COL_RE = re.compile(
    r"^\s*[`\"']?([A-Za-z_][A-Za-z0-9_]*)[`\"']?\s+TIMESTAMP(?:\s*\(\s*(\d+)\s*\))?(?!\s+WITH\s+TIME\s+ZONE)\b",
    re.IGNORECASE,
)
_INT32_TIME_COL_RE = re.compile(
    r"^\s*[`\"']?([A-Za-z_][A-Za-z0-9_]*(?:time|timestamp|epoch|expir|ttl|created_at|updated_at|not_after|valid_until)[A-Za-z0-9_]*)[`\"']?"
    r"\s+(?:INT|INTEGER|INT4)(?:\s*\(\s*\d+\s*\))?(?:\s+SIGNED)?\b",
    re.IGNORECASE,
)


def _scan_sql_ddl_item(name: str, ddl: str, dialect: str) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    # Auto-detect Postgres if dialect is auto and Postgres-only keywords appear
    eff_dialect = dialect.lower()
    if eff_dialect == "auto":
        if re.search(r"\b(?:TIMESTAMPTZ|TIMESTAMP\s+WITH\s+TIME\s+ZONE|BIGSERIAL|SERIAL|INT8)\b", ddl, re.IGNORECASE):
            eff_dialect = "postgresql"
        else:
            eff_dialect = "mysql"

    tables_scanned = list(_CREATE_TABLE_RE.finditer(ddl))
    blocks: list[tuple[str, str]] = (
        [(m.group(1), m.group(2)) for m in tables_scanned]
        if tables_scanned
        else [("unknown_table", ddl)]
    )

    boundary_wrap = _simulate_int32_wrap(_INT32_MAX + 1)

    for tbl, body in blocks:
        # Depth-aware split on top-level commas and newlines so single-line CREATE TABLE DDL is parsed accurately
        col_defs: list[str] = []
        buf: list[str] = []
        depth = 0
        for ch in body:
            if ch == "(":
                depth += 1
                buf.append(ch)
            elif ch == ")":
                depth = max(0, depth - 1)
                buf.append(ch)
            elif ch in (",", "\n") and depth == 0:
                piece = "".join(buf).strip()
                if piece:
                    col_defs.append(piece)
                buf = []
            else:
                buf.append(ch)
        tail_piece = "".join(buf).strip()
        if tail_piece:
            col_defs.append(tail_piece)

        for raw_line in col_defs:
            line = raw_line.strip().rstrip(",")
            if not line or line.startswith("--") or line.upper().startswith(("PRIMARY ", "KEY ", "INDEX ", "UNIQUE ", "CONSTRAINT ", "FOREIGN ")):
                continue

            m_ts = _MYSQL_TS_COL_RE.match(line)
            if m_ts and eff_dialect in ("mysql", "mariadb"):
                col = m_ts.group(1)
                frac = m_ts.group(2)
                dt_type = f"DATETIME({frac})" if frac else "DATETIME(6)"
                findings.append({
                    "category": "sql_ddl",
                    "source": name,
                    "dialect": eff_dialect,
                    "table": tbl,
                    "column": col,
                    "severity": "CRITICAL",
                    "vulnerability": "mysql_32bit_timestamp_column",
                    "matched_definition": line,
                    "wraparound_simulation": boundary_wrap,
                    "remediation_patch": f"ALTER TABLE {tbl} MODIFY COLUMN {col} {dt_type} NOT NULL;",
                })
                continue

            m_int = _INT32_TIME_COL_RE.match(line)
            if m_int:
                col = m_int.group(1)
                patch = (
                    f"ALTER TABLE {tbl} ALTER COLUMN {col} TYPE BIGINT;"
                    if eff_dialect == "postgresql"
                    else f"ALTER TABLE {tbl} MODIFY COLUMN {col} BIGINT NOT NULL;"
                )
                findings.append({
                    "category": "sql_ddl",
                    "source": name,
                    "dialect": eff_dialect,
                    "table": tbl,
                    "column": col,
                    "severity": "CRITICAL",
                    "vulnerability": "int32_epoch_column",
                    "matched_definition": line,
                    "wraparound_simulation": boundary_wrap,
                    "remediation_patch": patch,
                })
    return findings


def _scan_source_snippet(name: str, language: str, code: str) -> list[dict[str, Any]]:
    lang = language.lower()
    findings: list[dict[str, Any]] = []
    boundary_wrap = _simulate_int32_wrap(_INT32_MAX + 1)
    lines = code.splitlines()

    if lang in ("js", "javascript", "ts", "typescript"):
        js_bit_re = re.compile(
            r"(?:Date\.now\(\)|getTime\(\)|timestamp|epoch|expir\w*|ttl|unix_?sec\w*|nowSec\w*).*(?:\|\s*0\b|>>\s*0\b|<<\s*0\b|>>>\s*0\b)"
            r"|(?:Int32Array)\s*\(",
            re.IGNORECASE,
        )
        for lno, line in enumerate(lines, start=1):
            if js_bit_re.search(line):
                is_arr = "Int32Array" in line
                findings.append({
                    "category": "source_snippet",
                    "source": name,
                    "language": lang,
                    "line": lno,
                    "severity": "CRITICAL",
                    "vulnerability": "js_int32array_timestamp" if is_arr else "js_bitwise_int32_epoch_truncation",
                    "matched_line": line.strip(),
                    "wraparound_simulation": boundary_wrap,
                    "remediation_patch": (
                        "Replace Int32Array with BigInt64Array or Float64Array for Unix timestamps."
                        if is_arr
                        else "Replace bitwise '| 0' / '>> 0' truncation with Math.floor(Date.now() / 1000) (IEEE-754 safe integer up to 2^53-1)."
                    ),
                })
    elif lang in ("c", "cpp", "c++"):
        c_re = re.compile(
            r"\b(?:int|int32_t|signed\s+int|long)\s+[A-Za-z_]\w*(?:time|ts|epoch|expir|ttl|now)\w*\s*="
            r"|\b(?:int|int32_t)\s*\(\s*time\s*\("
            r"|\batoi\s*\([^)]*(?:time|ts|epoch|expir|ttl)"
            r"|printf\s*\([^)]*%d[^)]*(?:time|ts|epoch|tv_sec)",
            re.IGNORECASE,
        )
        for lno, line in enumerate(lines, start=1):
            if c_re.search(line):
                findings.append({
                    "category": "source_snippet",
                    "source": name,
                    "language": lang,
                    "line": lno,
                    "severity": "CRITICAL",
                    "vulnerability": "c_32bit_time_t_or_int_truncation",
                    "matched_line": line.strip(),
                    "wraparound_simulation": boundary_wrap,
                    "remediation_patch": (
                        "Use int64_t (or compile with -D_TIME_BITS=64 -D_FILE_OFFSET_BITS=64), "
                        "strtoll() instead of atoi(), and PRId64 format specifier."
                    ),
                })
    elif lang in ("py", "python"):
        py_struct_re = re.compile(
            r"struct\.(?:pack|unpack)\s*\(\s*['\"][<>!=@]*[il]['\"]"
            r"|np\.int32\s*\([^)]*(?:time|ts|epoch|expir|ttl)",
            re.IGNORECASE,
        )
        for lno, line in enumerate(lines, start=1):
            if py_struct_re.search(line):
                findings.append({
                    "category": "source_snippet",
                    "source": name,
                    "language": lang,
                    "line": lno,
                    "severity": "CRITICAL",
                    "vulnerability": "python_struct_int32_epoch_pack",
                    "matched_line": line.strip(),
                    "wraparound_simulation": boundary_wrap,
                    "remediation_patch": (
                        "Replace 32-bit format 'i'/'l' with 64-bit signed '<q' in struct.pack/unpack "
                        "(or np.int64 for NumPy epoch arrays)."
                    ),
                })
    else:
        raise ValueError(f"Unsupported snippet language {language!r}; expected js, ts, c, cpp, or python")
    return findings


def _scan_y2038_int32_overflow(params: dict[str, Any]) -> dict[str, Any]:
    allowed = frozenset({"sql_ddl", "timestamps", "source_snippets"})
    _reject_unknown_keys(params, allowed, "scan_y2038_int32_overflow")

    has_sql = "sql_ddl" in params and params["sql_ddl"] is not None
    has_ts = "timestamps" in params and params["timestamps"] is not None
    has_src = "source_snippets" in params and params["source_snippets"] is not None
    if not (has_sql or has_ts or has_src):
        raise ValueError("Provide at least one of 'sql_ddl', 'timestamps', or 'source_snippets'")

    findings: list[dict[str, Any]] = []
    timestamp_simulations: list[dict[str, Any]] = []

    # 1. Scan SQL DDL
    if has_sql:
        raw_sql = params["sql_ddl"]
        if type(raw_sql) is str:
            ddl_str = _require_str(raw_sql, "sql_ddl", max_len=_MAX_SQL_DDL_BYTES)
            findings.extend(_scan_sql_ddl_item("inline_ddl", ddl_str, "auto"))
        elif type(raw_sql) is list and 1 <= len(raw_sql) <= _MAX_SNIPPETS:
            for idx, item in enumerate(raw_sql):
                if type(item) is not dict:
                    raise ValueError(f"'sql_ddl[{idx}]' must be an object")
                _reject_unknown_keys(item, frozenset({"name", "ddl", "dialect"}), f"sql_ddl[{idx}]")
                s_name = _require_str(item.get("name", f"ddl_{idx}"), f"sql_ddl[{idx}].name", safe_id=True)
                s_ddl = _require_str(item.get("ddl"), f"sql_ddl[{idx}].ddl", max_len=_MAX_SQL_DDL_BYTES)
                s_dial = _require_str(item.get("dialect", "auto"), f"sql_ddl[{idx}].dialect", safe_id=True)
                if s_dial.lower() not in ("auto", "mysql", "mariadb", "postgresql", "postgres"):
                    raise ValueError(f"Unsupported SQL dialect {s_dial!r}")
                findings.extend(_scan_sql_ddl_item(s_name, s_ddl, s_dial))
        else:
            raise ValueError("'sql_ddl' must be a non-empty SQL string or list of DDL objects")

    # 2. Scan Config / Certificate / TTL Specs
    if has_ts:
        raw_ts = params["timestamps"]
        if type(raw_ts) is not list or not (1 <= len(raw_ts) <= _MAX_TIMESTAMPS):
            raise ValueError(f"'timestamps' must be a list of 1 to {_MAX_TIMESTAMPS} objects")
        for idx, item in enumerate(raw_ts):
            if type(item) is not dict:
                raise ValueError(f"'timestamps[{idx}]' must be an object")
            _reject_unknown_keys(
                item,
                frozenset({
                    "id",
                    "kind",
                    "expiry_iso",
                    "not_after",
                    "expiry_epoch",
                    "base_epoch",
                    "ttl_seconds",
                    "storage_bits",
                }),
                f"timestamps[{idx}]",
            )
            tid = _require_str(item.get("id", f"ts_{idx}"), f"timestamps[{idx}].id", safe_id=True)
            kind = _require_str(item.get("kind", "certificate_or_ttl"), f"timestamps[{idx}].kind", safe_id=True)
            bits = _require_int(item.get("storage_bits", 32), f"timestamps[{idx}].storage_bits", min_val=16, max_val=128)

            if "expiry_epoch" in item and item["expiry_epoch"] is not None:
                eff_epoch = _require_int(
                    item["expiry_epoch"],
                    f"timestamps[{idx}].expiry_epoch",
                    min_val=_MIN_SAFE_EPOCH,
                    max_val=_MAX_SAFE_EPOCH,
                )
            elif "expiry_iso" in item and item["expiry_iso"] is not None:
                eff_epoch = _parse_iso_to_epoch(item["expiry_iso"], f"timestamps[{idx}].expiry_iso")
            elif "not_after" in item and item["not_after"] is not None:
                eff_epoch = _parse_iso_to_epoch(item["not_after"], f"timestamps[{idx}].not_after")
            elif "base_epoch" in item and "ttl_seconds" in item:
                base_ep = _require_int(
                    item["base_epoch"],
                    f"timestamps[{idx}].base_epoch",
                    min_val=_MIN_SAFE_EPOCH,
                    max_val=_MAX_SAFE_EPOCH,
                )
                ttl_s = _require_int(item["ttl_seconds"], f"timestamps[{idx}].ttl_seconds", min_val=0, max_val=1 << 36)
                eff_epoch = base_ep + ttl_s
            else:
                raise ValueError(
                    f"'timestamps[{idx}]' requires expiry_epoch, expiry_iso, not_after, or (base_epoch + ttl_seconds)"
                )

            sim = _simulate_int32_wrap(eff_epoch)
            sim_entry = {"id": tid, "kind": kind, "storage_bits": bits, **sim}
            timestamp_simulations.append(sim_entry)

            if bits <= 32 and sim["overflows_signed_int32"]:
                findings.append({
                    "category": "config_cert_ttl",
                    "source": tid,
                    "kind": kind,
                    "severity": "CRITICAL",
                    "vulnerability": "signed_int32_expiry_overflow",
                    "wraparound_simulation": sim,
                    "remediation_patch": (
                        f"Migrate '{tid}' timestamp storage from {bits}-bit signed integer to 64-bit signed int64 "
                        f"or RFC-3339 UTC string (prevents wraparound from {sim['original_iso_utc']} to {sim['wrapped_iso_utc']})."
                    ),
                })
            elif bits <= 32 and eff_epoch >= (_INT32_MAX - 5 * 365 * 86400):
                findings.append({
                    "category": "config_cert_ttl",
                    "source": tid,
                    "kind": kind,
                    "severity": "HIGH",
                    "vulnerability": "approaching_y2038_int32_horizon",
                    "wraparound_simulation": sim,
                    "remediation_patch": f"Upgrade '{tid}' storage from 32-bit to 64-bit int64 ahead of 2038 horizon.",
                })

    # 3. Scan Source Code Snippets
    if has_src:
        raw_src = params["source_snippets"]
        if type(raw_src) is not list or not (1 <= len(raw_src) <= _MAX_SNIPPETS):
            raise ValueError(f"'source_snippets' must be a list of 1 to {_MAX_SNIPPETS} objects")
        for idx, sn in enumerate(raw_src):
            if type(sn) is not dict:
                raise ValueError(f"'source_snippets[{idx}]' must be an object")
            _reject_unknown_keys(sn, frozenset({"name", "language", "code"}), f"source_snippets[{idx}]")
            s_name = _require_str(sn.get("name", f"snippet_{idx}"), f"source_snippets[{idx}].name", safe_id=True)
            s_lang = _require_str(sn.get("language"), f"source_snippets[{idx}].language", safe_id=True)
            s_code = _require_str(sn.get("code"), f"source_snippets[{idx}].code", max_len=_MAX_SNIPPET_BYTES)
            findings.extend(_scan_source_snippet(s_name, s_lang, s_code))

    critical_count = sum(1 for f in findings if f["severity"] == "CRITICAL")
    high_count = sum(1 for f in findings if f["severity"] == "HIGH")
    if critical_count > 0:
        risk_level = "CRITICAL"
    elif high_count > 0:
        risk_level = "HIGH"
    elif findings:
        risk_level = "LOW"
    else:
        risk_level = "CLEAN"

    patches = [
        {"source": f["source"], "vulnerability": f["vulnerability"], "patch": f["remediation_patch"]}
        for f in findings
    ]

    return {
        "risk_level": risk_level,
        "all_safe": len(findings) == 0,
        "int32_overflow_boundary_epoch": _INT32_MAX,
        "int32_overflow_boundary_iso_utc": "2038-01-19T03:14:07Z",
        "int32_wraparound_origin_iso_utc": "1901-12-13T20:45:52Z",
        "total_findings": len(findings),
        "critical_findings": critical_count,
        "high_findings": high_count,
        "findings": findings,
        "timestamp_simulations": timestamp_simulations,
        "remediation_patches": patches,
    }


# ---------------------------------------------------------------------------
# Action 4: LabAtlas Observation-Completeness Gate & GMAtari RL Evaluator
# ---------------------------------------------------------------------------


def _audit_labatlas_protocol(proto: dict[str, Any]) -> dict[str, Any]:
    allowed = frozenset({"protocol_id", "required_steps", "execution_log"})
    _reject_unknown_keys(proto, allowed, "labatlas_protocol")

    pid = _require_str(proto.get("protocol_id", "lab_protocol"), "labatlas_protocol.protocol_id", safe_id=True)
    raw_steps = proto.get("required_steps")
    raw_log = proto.get("execution_log")
    if type(raw_steps) is not list or not (1 <= len(raw_steps) <= _MAX_LAB_STEPS):
        raise ValueError(f"'labatlas_protocol.required_steps' must be a list of 1 to {_MAX_LAB_STEPS} steps")
    if type(raw_log) is not list or len(raw_log) > _MAX_LAB_EVENTS:
        raise ValueError(f"'labatlas_protocol.execution_log' must be a list of at most {_MAX_LAB_EVENTS} events")

    # Parse execution log grouped by step_id
    events_by_step: dict[str, list[dict[str, Any]]] = {}
    for idx, ev in enumerate(raw_log):
        if type(ev) is not dict:
            raise ValueError(f"'execution_log[{idx}]' must be an object")
        _reject_unknown_keys(
            ev,
            frozenset({"event_id", "step_id", "event_type", "name", "status", "timestamp_sec", "value", "unit"}),
            f"execution_log[{idx}]",
        )
        sid = _require_str(ev.get("step_id"), f"execution_log[{idx}].step_id", safe_id=True)
        etype = _require_str(ev.get("event_type"), f"execution_log[{idx}].event_type", safe_id=True)
        if etype not in ("apparatus_action", "observation"):
            raise ValueError(f"Invalid event_type {etype!r}; expected apparatus_action or observation")
        ename = _require_str(ev.get("name"), f"execution_log[{idx}].name", safe_id=True)
        estatus = _require_str(ev.get("status"), f"execution_log[{idx}].status", safe_id=True)
        if estatus not in ("ok", "failed", "timeout", "missing"):
            raise ValueError(f"Invalid event status {estatus!r}")
        ts_sec = _require_float(ev.get("timestamp_sec"), f"execution_log[{idx}].timestamp_sec", min_val=0.0, max_val=1e9)
        raw_val = ev.get("value")
        val = None if raw_val is None else _require_float(raw_val, f"execution_log[{idx}].value")
        events_by_step.setdefault(sid, []).append({
            "event_id": _require_str(ev.get("event_id", f"ev_{idx}"), f"execution_log[{idx}].event_id", safe_id=True),
            "step_id": sid,
            "event_type": etype,
            "name": ename,
            "status": estatus,
            "timestamp_sec": ts_sec,
            "value": val,
        })

    step_reports: list[dict[str, Any]] = []
    hw_ok_count = 0
    full_ok_count = 0
    total_obs_req = 0
    total_obs_valid = 0
    deceptive_steps: list[str] = []

    for idx, st in enumerate(raw_steps):
        if type(st) is not dict:
            raise ValueError(f"'required_steps[{idx}]' must be an object")
        _reject_unknown_keys(
            st,
            frozenset({"step_id", "required_apparatus_action", "required_observations", "max_obs_lag_sec", "valid_range"}),
            f"required_steps[{idx}]",
        )
        sid = _require_str(st.get("step_id"), f"required_steps[{idx}].step_id", safe_id=True)
        req_action = _require_str(st.get("required_apparatus_action"), f"required_steps[{idx}].required_apparatus_action", safe_id=True)
        raw_obs = st.get("required_observations")
        if type(raw_obs) is not list or not (1 <= len(raw_obs) <= 32):
            raise ValueError(f"'required_steps[{idx}].required_observations' must be a non-empty list (<= 32)")
        req_obs = [_require_str(o, f"required_steps[{idx}].required_observations[{j}]", safe_id=True) for j, o in enumerate(raw_obs)]
        max_lag = (
            _require_float(st["max_obs_lag_sec"], f"required_steps[{idx}].max_obs_lag_sec", min_val=0.0, max_val=86400.0)
            if "max_obs_lag_sec" in st and st["max_obs_lag_sec"] is not None
            else None
        )
        v_range: tuple[float, float] | None = None
        if "valid_range" in st and st["valid_range"] is not None:
            vr = st["valid_range"]
            if type(vr) is not list or len(vr) != 2:
                raise ValueError(f"'required_steps[{idx}].valid_range' must be [min, max]")
            lo = _require_float(vr[0], f"required_steps[{idx}].valid_range[0]")
            hi = _require_float(vr[1], f"required_steps[{idx}].valid_range[1]")
            if lo > hi:
                raise ValueError(f"'required_steps[{idx}].valid_range' min must be <= max")
            v_range = (lo, hi)

        step_events = events_by_step.get(sid, [])
        ok_actions = [
            e for e in step_events
            if e["event_type"] == "apparatus_action" and e["name"] == req_action and e["status"] == "ok"
        ]
        hw_succeeded = len(ok_actions) > 0
        if hw_succeeded:
            hw_ok_count += 1
        action_ts = min(e["timestamp_sec"] for e in ok_actions) if hw_succeeded else None

        missing_obs: list[str] = []
        invalid_obs: list[dict[str, Any]] = []
        valid_obs_names: list[str] = []

        for obs_name in req_obs:
            total_obs_req += 1
            matching = [
                e for e in step_events
                if e["event_type"] == "observation" and e["name"] == obs_name
            ]
            if not matching:
                missing_obs.append(obs_name)
                continue
            # Prefer ok observations with numeric values recorded at/after apparatus action
            valid_candidate = None
            issue_reason = "observation_failed_or_null"
            for ev in matching:
                if ev["status"] != "ok" or ev["value"] is None:
                    issue_reason = f"status={ev['status']}, value={ev['value']}"
                    continue
                if action_ts is not None and ev["timestamp_sec"] < action_ts:
                    issue_reason = f"observation_preceded_action ({ev['timestamp_sec']} < {action_ts})"
                    continue
                if action_ts is not None and max_lag is not None and (ev["timestamp_sec"] - action_ts) > max_lag:
                    issue_reason = f"observation_stale_lag ({ev['timestamp_sec'] - action_ts:.2f}s > {max_lag}s)"
                    continue
                if v_range is not None and not (v_range[0] <= ev["value"] <= v_range[1]):
                    issue_reason = f"value_out_of_range ({ev['value']} not in [{v_range[0]}, {v_range[1]}])"
                    continue
                valid_candidate = ev
                break
            if valid_candidate is not None:
                total_obs_valid += 1
                valid_obs_names.append(obs_name)
            else:
                if issue_reason.startswith("status=") or issue_reason.startswith("observation_preceded"):
                    missing_obs.append(obs_name)
                else:
                    invalid_obs.append({"observation": obs_name, "reason": issue_reason})

        if not hw_succeeded:
            classification = "APPARATUS_ACTION_FAILED_OR_MISSING"
        elif missing_obs:
            classification = "HARDWARE_OK_OBSERVATION_MISSED"
            deceptive_steps.append(sid)
        elif invalid_obs:
            classification = "OBSERVATION_OUT_OF_RANGE_OR_STALE"
        else:
            classification = "COMPLETE_ACTION_AND_OBSERVATION"
            full_ok_count += 1

        step_reports.append({
            "step_id": sid,
            "required_apparatus_action": req_action,
            "hardware_action_succeeded": hw_succeeded,
            "required_observations": req_obs,
            "valid_observations": valid_obs_names,
            "missing_observations": missing_obs,
            "invalid_observations": invalid_obs,
            "classification": classification,
        })

    n_steps = len(step_reports)
    if full_ok_count == n_steps:
        verdict = "PASS_SCIENTIFICALLY_COMPLETE"
    elif deceptive_steps:
        verdict = "FAIL_MISSING_SCIENTIFIC_OBSERVATIONS"
    else:
        verdict = "FAIL_APPARATUS_OR_SENSOR_DEFECT"

    return {
        "protocol_id": pid,
        "gate_verdict": verdict,
        "total_steps": n_steps,
        "hardware_success_rate": _round_finite(hw_ok_count / max(n_steps, 1), 6),
        "observation_completeness_rate": _round_finite(total_obs_valid / max(total_obs_req, 1), 6),
        "end_to_end_scientific_success_rate": _round_finite(full_ok_count / max(n_steps, 1), 6),
        "deceptive_hardware_only_steps": deceptive_steps,
        "deceptive_hardware_only_count": len(deceptive_steps),
        "step_reports": step_reports,
    }


def _evaluate_gmatari(cfg: dict[str, Any]) -> dict[str, Any]:
    allowed = frozenset({"environments", "domain_mode", "positive_offset", "n_bootstrap", "bootstrap_seed"})
    _reject_unknown_keys(cfg, allowed, "gmatari_eval")

    raw_envs = cfg.get("environments")
    if type(raw_envs) is not list or not (1 <= len(raw_envs) <= _MAX_GMATARI_ENVS):
        raise ValueError(f"'gmatari_eval.environments' must be a list of 1 to {_MAX_GMATARI_ENVS} environment objects")

    domain_mode = _require_str(cfg.get("domain_mode", "strict_positive"), "gmatari_eval.domain_mode", safe_id=True)
    if domain_mode not in ("strict_positive", "shifted_offset"):
        raise ValueError("'gmatari_eval.domain_mode' must be 'strict_positive' or 'shifted_offset'")
    pos_offset = _require_float(
        cfg.get("positive_offset", 0.0 if domain_mode == "strict_positive" else 1.0),
        "gmatari_eval.positive_offset",
        min_val=0.0,
        max_val=1e6,
    )
    if domain_mode == "shifted_offset" and pos_offset <= 0.0:
        raise ValueError("'positive_offset' must be > 0 when domain_mode == 'shifted_offset'")
    if domain_mode == "strict_positive" and pos_offset != 0.0:
        raise ValueError("'positive_offset' must be 0.0 when domain_mode == 'strict_positive'")

    n_boot = _require_int(cfg.get("n_bootstrap", 1000), "gmatari_eval.n_bootstrap", min_val=100, max_val=_MAX_BOOTSTRAP)
    boot_seed = _require_int(cfg.get("bootstrap_seed", 2026), "gmatari_eval.bootstrap_seed", min_val=0, max_val=(1 << 31) - 1)
    rng = np.random.default_rng(boot_seed)

    env_rpms: list[np.ndarray] = []
    env_reports: list[dict[str, Any]] = []
    min_seeds = _MAX_GMATARI_SEEDS + 1

    for e_idx, env in enumerate(raw_envs):
        if type(env) is not dict:
            raise ValueError(f"'environments[{e_idx}]' must be an object")
        _reject_unknown_keys(
            env,
            frozenset({"env_id", "fps", "eval_window_frames", "seed_streams"}),
            f"environments[{e_idx}]",
        )
        eid = _require_str(env.get("env_id"), f"environments[{e_idx}].env_id", safe_id=True)
        fps = _require_float(env.get("fps", 60.0), f"environments[{e_idx}].fps", min_val=1.0, max_val=1000.0)
        eval_win = _require_int(
            env.get("eval_window_frames", 3600),
            f"environments[{e_idx}].eval_window_frames",
            min_val=1,
            max_val=100_000_000,
        )
        raw_streams = env.get("seed_streams")
        if type(raw_streams) is not list or not (1 <= len(raw_streams) <= _MAX_GMATARI_SEEDS):
            raise ValueError(f"'environments[{e_idx}].seed_streams' must contain 1 to {_MAX_GMATARI_SEEDS} seeds")

        min_seeds = min(min_seeds, len(raw_streams))
        seen_seeds: set[int] = set()
        seed_rpm_vals: list[float] = []

        for s_idx, ss in enumerate(raw_streams):
            if type(ss) is not dict:
                raise ValueError(f"'environments[{e_idx}].seed_streams[{s_idx}]' must be an object")
            _reject_unknown_keys(
                ss,
                frozenset({"seed", "frame_rewards", "total_window_reward", "window_frames"}),
                f"environments[{e_idx}].seed_streams[{s_idx}]",
            )
            seed_id = _require_int(ss.get("seed"), f"{eid}.seed_streams[{s_idx}].seed", min_val=0, max_val=(1 << 32) - 1)
            if seed_id in seen_seeds:
                raise ValueError(f"Duplicate seed {seed_id} in environment {eid!r}")
            seen_seeds.add(seed_id)

            if "frame_rewards" in ss and ss["frame_rewards"] is not None:
                fr = ss["frame_rewards"]
                if type(fr) is not list or not (1 <= len(fr) <= _MAX_GMATARI_FRAMES):
                    raise ValueError(f"'{eid}.seed[{seed_id}].frame_rewards' must have 1 to {_MAX_GMATARI_FRAMES} entries")
                fr_vals = [_require_float(v, f"{eid}.seed[{seed_id}].frame_rewards[{k}]") for k, v in enumerate(fr)]
                tail = fr_vals[-min(len(fr_vals), eval_win) :]
                tot_rew = float(sum(tail))
                w_frames = len(tail)
            elif "total_window_reward" in ss:
                tot_rew = _require_float(ss["total_window_reward"], f"{eid}.seed[{seed_id}].total_window_reward")
                w_frames = _require_int(
                    ss.get("window_frames", eval_win),
                    f"{eid}.seed[{seed_id}].window_frames",
                    min_val=1,
                    max_val=100_000_000,
                )
            else:
                raise ValueError(f"'{eid}.seed[{seed_id}]' requires 'frame_rewards' or 'total_window_reward'")

            minutes = float(w_frames) / (60.0 * fps)
            rpm = tot_rew / minutes
            seed_rpm_vals.append(rpm)

        rpm_arr = np.array(seed_rpm_vals, dtype=np.float64)
        mean_rpm = float(np.mean(rpm_arr))
        if mean_rpm + pos_offset <= 0.0:
            raise ValueError(
                f"Environment {eid!r} mean RPM ({mean_rpm:.6f}) + offset ({pos_offset}) <= 0; "
                "geometric mean domain violated (use positive rewards or explicit shifted_offset)"
            )
        # Verify bootstrap sample positivity safety
        if float(np.min(rpm_arr)) + pos_offset <= 0.0:
            raise ValueError(
                f"Environment {eid!r} has seed RPM ({float(np.min(rpm_arr)):.6f}) + offset ({pos_offset}) <= 0; "
                "cannot take log in bootstrap geometric mean"
            )

        # Per-environment deterministic bootstrap 95% CI
        n_s = rpm_arr.size
        boot_idx = rng.integers(0, n_s, size=(n_boot, n_s))
        env_boot_means = np.mean(rpm_arr[boot_idx], axis=1)  # (n_boot,)
        ci_lo, ci_hi = np.percentile(env_boot_means, [2.5, 97.5])
        env_rpms.append(env_boot_means)

        env_reports.append({
            "env_id": eid,
            "num_seeds": n_s,
            "fps": _round_finite(fps, 3),
            "mean_reward_per_minute": _round_finite(mean_rpm, 6),
            "std_reward_per_minute": _round_finite(float(np.std(rpm_arr, ddof=1)) if n_s > 1 else 0.0, 6),
            "ci95_low": _round_finite(float(ci_lo), 6),
            "ci95_high": _round_finite(float(ci_hi), 6),
        })

    # Aggregate exact geometric mean across environments
    env_means = np.array([e["mean_reward_per_minute"] for e in env_reports], dtype=np.float64)
    shifted_means = env_means + pos_offset
    agg_geomean = float(np.exp(np.mean(np.log(shifted_means))) - pos_offset)

    # Stratified bootstrap 95% CI of aggregate geometric mean
    boot_mat = np.stack(env_rpms, axis=0)  # (E, n_boot)
    boot_geomeans = np.exp(np.mean(np.log(boot_mat + pos_offset), axis=0)) - pos_offset
    agg_ci_lo, agg_ci_hi = np.percentile(boot_geomeans, [2.5, 97.5])

    if min_seeds >= 10:
        seed_grade = "PUBLICATION_STANDARD"
        pub_ready = True
        ci_min_met = True
    elif min_seeds >= 4:
        seed_grade = "CI_MINIMUM_ONLY"
        pub_ready = False
        ci_min_met = True
    else:
        seed_grade = "INSUFFICIENT_SEEDS"
        pub_ready = False
        ci_min_met = False

    return {
        "num_environments": len(env_reports),
        "domain_mode": domain_mode,
        "positive_offset": _round_finite(pos_offset, 6),
        "aggregate_geometric_mean_rpm": _round_finite(agg_geomean, 6),
        "bootstrap_replicates": n_boot,
        "bootstrap_seed": boot_seed,
        "aggregate_ci95_low": _round_finite(float(agg_ci_lo), 6),
        "aggregate_ci95_high": _round_finite(float(agg_ci_hi), 6),
        "min_seeds_across_envs": min_seeds,
        "seed_adequacy_grade": seed_grade,
        "publication_standard_met": pub_ready,
        "ci_minimum_met": ci_min_met,
        "per_environment": env_reports,
    }


def _audit_labatlas_and_gmatari(params: dict[str, Any]) -> dict[str, Any]:
    allowed = frozenset({"labatlas_protocol", "gmatari_eval"})
    _reject_unknown_keys(params, allowed, "audit_labatlas_and_gmatari")

    has_lab = "labatlas_protocol" in params and params["labatlas_protocol"] is not None
    has_gm = "gmatari_eval" in params and params["gmatari_eval"] is not None
    if not has_lab and not has_gm:
        raise ValueError("Provide at least one of 'labatlas_protocol' or 'gmatari_eval'")

    lab_res = None
    if has_lab:
        if type(params["labatlas_protocol"]) is not dict:
            raise ValueError("'labatlas_protocol' must be an object")
        lab_res = _audit_labatlas_protocol(params["labatlas_protocol"])

    gm_res = None
    if has_gm:
        if type(params["gmatari_eval"]) is not dict:
            raise ValueError("'gmatari_eval' must be an object")
        gm_res = _evaluate_gmatari(params["gmatari_eval"])

    return {
        "labatlas_gate": lab_res,
        "gmatari_evaluator": gm_res,
    }


# ---------------------------------------------------------------------------
# Action 5: Non-Vacuous Deterministic Self-Certification
# ---------------------------------------------------------------------------


def run_self_cert() -> dict[str, Any]:
    """Run deterministic end-to-end verification across all 4 actions + adversarial fail-closed checks."""
    # 1. OpenResearch RNG data fabrication: catch seed=42 rounded matrix, pass genuine physical harmonic data
    fake_mat = np.round(np.random.RandomState(42).normal(0.0, 1.0, size=(20, 4)), 4).tolist()
    rng_fake = _audit_rng_data_fabrication({"matrix": fake_mat})

    # Genuine coupled damped harmonic oscillator sensor traces (smooth physical signal)
    t_vals = np.linspace(0.1, 4.0, 24)
    harm_mat: list[list[float]] = []
    for k, tv in enumerate(t_vals.tolist()):
        c0 = 1.73 * math.exp(-0.18 * tv) * math.cos(2.31 * tv + 0.14) + 0.017 * math.sin(7.1 * tv)
        c1 = 0.94 * math.exp(-0.11 * tv) * math.sin(1.67 * tv + 0.63) + 0.023 * math.cos(5.3 * tv)
        c2 = 2.41 * math.exp(-0.24 * tv) * math.cos(3.09 * tv - 0.42) + 0.013 * math.sin(6.7 * tv)
        c3 = 1.28 * math.exp(-0.07 * tv) * math.cos(1.19 * tv + 1.08) + 0.019 * math.cos(8.9 * tv + k * 0.13)
        harm_mat.append([round(c0, 5), round(c1, 5), round(c2, 5), round(c3, 5)])
    rng_clean = _audit_rng_data_fabrication({"matrix": harm_mat})

    # 2. Our Goldbach Lean 4.36 scheduler + AlphaMorph Epistemic Tri-State Verifier
    gb_am = _schedule_goldbach_and_alphamorph_gate({
        "goldbach_dag": {
            "num_workers": 3,
            "modules": [
                {"module_id": "SieveCore", "source_bytes": 120_000, "compile_sec": 18.0, "kernel_check_sec": 4.0, "dependencies": []},
                {"module_id": "CircleMajor", "source_bytes": 240_000, "compile_sec": 30.0, "kernel_check_sec": 8.0, "dependencies": ["SieveCore"]},
                {"module_id": "CircleMinor", "source_bytes": 210_000, "compile_sec": 26.0, "kernel_check_sec": 6.0, "dependencies": ["SieveCore"]},
                {"module_id": "ZeroFree", "source_bytes": 180_000, "compile_sec": 22.0, "kernel_check_sec": 5.0, "dependencies": ["SieveCore"]},
                {"module_id": "GoldbachMain", "is_main": True, "source_bytes": 95_000, "compile_sec": 15.0, "kernel_check_sec": 5.0, "dependencies": ["CircleMajor", "CircleMinor", "ZeroFree"]},
            ],
        },
        "alphamorph_candidates": [
            {
                "candidate_id": "conj_verified",
                "claim": "Every even integer in [4..40] is sum of two primes",
                "evaluator": "goldbach_even_decomposition",
                "test_cases": list(range(4, 42, 2)),
                "max_steps_budget": 10_000,
                "domain_exhausted": True,
            },
            {
                "candidate_id": "conj_disproven",
                "claim": "Claimed polynomial identity x^2 + 1 == x^2 + 2x + 1",
                "evaluator": "polynomial_identity",
                "lhs_coeffs": [1.0, 0.0, 1.0],
                "rhs_coeffs": [1.0, 2.0, 1.0],
            },
            {
                "candidate_id": "conj_unestablished",
                "claim": "Large Goldbach range with tiny step budget (timeout/budget cap)",
                "evaluator": "goldbach_even_decomposition",
                "test_cases": [99998, 99996, 99994],
                "max_steps_budget": 10,
                "domain_exhausted": True,
            },
        ],
    })
    gb_cycle = _schedule_goldbach_and_alphamorph_gate({
        "goldbach_dag": {
            "modules": [
                {"module_id": "ModA", "source_bytes": 1000, "compile_sec": 1.0, "kernel_check_sec": 1.0, "dependencies": ["ModB"]},
                {"module_id": "ModB", "source_bytes": 1000, "compile_sec": 1.0, "kernel_check_sec": 1.0, "dependencies": ["ModA"]},
            ],
        },
    })

    # 3. Year-2038 Signed 32-Bit Overflow Auditor
    y2038 = _scan_y2038_int32_overflow({
        "sql_ddl": [
            {
                "name": "billing_schema.sql",
                "dialect": "mysql",
                "ddl": (
                    "CREATE TABLE certs (\n"
                    "  id BIGINT PRIMARY KEY,\n"
                    "  expires_at TIMESTAMP NOT NULL,\n"
                    "  created_safe DATETIME(6) NOT NULL\n"
                    ");"
                ),
            }
        ],
        "timestamps": [
            {"id": "boundary_plus_1s", "kind": "epoch_boundary", "expiry_epoch": _INT32_MAX + 1, "storage_bits": 32},
            {"id": "tls_root_2049", "kind": "x509_cert", "not_after": "2049-06-15T00:00:00Z", "storage_bits": 32},
            {"id": "safe_int64_2060", "kind": "x509_cert", "not_after": "2060-01-01T00:00:00Z", "storage_bits": 64},
        ],
        "source_snippets": [
            {"name": "token.js", "language": "js", "code": "const epochSec = (Date.now() / 1000) | 0;"},
            {"name": "wire.py", "language": "python", "code": "buf = struct.pack('<i', expiry_ts)"},
        ],
    })

    # 4. LabAtlas Observation-Completeness Gate + GMAtari Standardized RL Evaluator
    rng_gm = np.random.default_rng(2026)
    gm_envs = []
    for eid, base_rpm in (("Breakout", 120.0), ("Pong", 48.0), ("Seaquest", 260.0)):
        streams = []
        for s_i in range(10):
            rpm_s = float(base_rpm + rng_gm.normal(0.0, base_rpm * 0.05))
            # 3600 frames at 60 fps = 1.0 minute -> total_window_reward == rpm_s
            streams.append({"seed": s_i, "total_window_reward": round(rpm_s, 4), "window_frames": 3600})
        gm_envs.append({"env_id": eid, "fps": 60.0, "eval_window_frames": 3600, "seed_streams": streams})

    lab_gm = _audit_labatlas_and_gmatari({
        "labatlas_protocol": {
            "protocol_id": "titration_run_01",
            "required_steps": [
                {
                    "step_id": "step_dispense",
                    "required_apparatus_action": "pipette_dispense",
                    "required_observations": ["balance_mass_mg"],
                    "valid_range": [95.0, 105.0],
                },
                {
                    "step_id": "step_spectro",
                    "required_apparatus_action": "load_cuvette",
                    "required_observations": ["uv_vis_absorbance"],
                },
            ],
            "execution_log": [
                {"event_id": "e1", "step_id": "step_dispense", "event_type": "apparatus_action", "name": "pipette_dispense", "status": "ok", "timestamp_sec": 10.0},
                {"event_id": "e2", "step_id": "step_dispense", "event_type": "observation", "name": "balance_mass_mg", "status": "ok", "timestamp_sec": 12.0, "value": 100.4},
                {"event_id": "e3", "step_id": "step_spectro", "event_type": "apparatus_action", "name": "load_cuvette", "status": "ok", "timestamp_sec": 25.0},
                # Mandatory uv_vis_absorbance observation intentionally omitted!
            ],
        },
        "gmatari_eval": {
            "environments": gm_envs,
            "domain_mode": "strict_positive",
            "n_bootstrap": 600,
            "bootstrap_seed": 2026,
        },
    })

    # 5. Adversarial fail-closed verification
    adv_nan = dispatch({"action": "audit_rng_data_fabrication", "params": {"series": [1.0, float("nan"), 2.0, 3.0]}})
    adv_bool = dispatch({
        "action": "schedule_goldbach_and_alphamorph_gate",
        "params": {"goldbach_dag": {"num_workers": True, "modules": []}},
    })
    adv_dos = dispatch({
        "action": "audit_labatlas_and_gmatari",
        "params": {"gmatari_eval": {"environments": gm_envs, "n_bootstrap": 1_000_000}},
    })
    adv_trav = dispatch({
        "action": "scan_y2038_int32_overflow",
        "params": {"source_snippets": [{"name": "../../../etc/passwd", "language": "python", "code": "x = 1"}]},
    })
    adv_unknown = dispatch({"action": "__nonexistent_action__", "params": {}})

    gb_sched = gb_am["goldbach_scheduler"]
    am_res = gb_am["alphamorph_tristate_verifier"]
    lab_res = lab_gm["labatlas_gate"]
    gm_res = lab_gm["gmatari_evaluator"]

    boundary_sim = next(s for s in y2038["timestamp_simulations"] if s["id"] == "boundary_plus_1s")
    cert2049_sim = next(s for s in y2038["timestamp_simulations"] if s["id"] == "tls_root_2049")
    sql_vulns = [f for f in y2038["findings"] if f["vulnerability"] == "mysql_32bit_timestamp_column"]

    checks: dict[str, bool] = {
        "rng_forensics_catches_seed42_and_passes_harmonic_data": (
            rng_fake["verdict"] == "SEEDED_RNG_FABRICATION_DETECTED"
            and 42 in [w["seed"] for w in rng_fake["prng_fingerprinting"]["witnesses"]]
            and rng_clean["verdict"] == "CLEAN"
        ),
        "goldbach_scheduler_validates_dag_waves_and_rejects_cycles": (
            gb_sched["dag_acyclic"] is True
            and gb_sched["schedule_admissible"] is True
            and gb_sched["parallel_speedup"] > 1.2
            and gb_cycle["goldbach_scheduler"]["dag_acyclic"] is False
            and gb_cycle["goldbach_scheduler"]["status"] == "REJECTED_CYCLE"
        ),
        "alphamorph_tristate_strictly_separates_verified_disproven_unestablished": (
            am_res["epistemic_partition_valid"] is True
            and am_res["verified_ids"] == ["conj_verified"]
            and am_res["disproven_ids"] == ["conj_disproven"]
            and am_res["unestablished_ids"] == ["conj_unestablished"]
            and am_res["all_disproven_carry_witness"] is True
        ),
        "y2038_catches_mysql_timestamp_2049_cert_and_int32_wrap_to_1901": (
            y2038["risk_level"] == "CRITICAL"
            and len(sql_vulns) == 1
            and boundary_sim["wrapped_iso_utc"].startswith("1901-12-13")
            and cert2049_sim["overflows_signed_int32"] is True
            and cert2049_sim["wraps_to_negative_pre_1970"] is True
            and len(y2038["remediation_patches"]) >= 5
        ),
        "labatlas_catches_hardware_ok_missing_observation": (
            lab_res["gate_verdict"] == "FAIL_MISSING_SCIENTIFIC_OBSERVATIONS"
            and lab_res["hardware_success_rate"] == 1.0
            and lab_res["end_to_end_scientific_success_rate"] == 0.5
            and lab_res["deceptive_hardware_only_steps"] == ["step_spectro"]
        ),
        "gmatari_computes_exact_geomean_ci_and_publication_grade": (
            gm_res["seed_adequacy_grade"] == "PUBLICATION_STANDARD"
            and gm_res["publication_standard_met"] is True
            and gm_res["aggregate_ci95_low"] < gm_res["aggregate_geometric_mean_rpm"] < gm_res["aggregate_ci95_high"]
            and 100.0 < gm_res["aggregate_geometric_mean_rpm"] < 130.0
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
            "rng_fake_verdict": rng_fake["verdict"],
            "rng_clean_verdict": rng_clean["verdict"],
            "goldbach_parallel_speedup": gb_sched["parallel_speedup"],
            "goldbach_makespan_sec": gb_sched["scheduled_total_makespan_sec"],
            "alphamorph_counts": am_res["counts"],
            "y2038_critical_findings": y2038["critical_findings"],
            "y2038_boundary_wrap_iso": boundary_sim["wrapped_iso_utc"],
            "y2038_2049_wrap_iso": cert2049_sim["wrapped_iso_utc"],
            "labatlas_hardware_rate": lab_res["hardware_success_rate"],
            "labatlas_scientific_rate": lab_res["end_to_end_scientific_success_rate"],
            "gmatari_geomean_rpm": gm_res["aggregate_geometric_mean_rpm"],
            "gmatari_ci95": [gm_res["aggregate_ci95_low"], gm_res["aggregate_ci95_high"]],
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
            "Scientific integrity, formal-proof scheduling, Y2038 auditing, and experimental benchmark gate: "
            "(1) audit_rng_data_fabrication for seeded PRNG fingerprinting, correlation-cluster anomalies, "
            "Benford first-digit and terminal-digit chi-square tests; "
            "(2) schedule_goldbach_and_alphamorph_gate for Our Goldbach Lean 4.36 DAG scheduling with hard "
            "budgets and AlphaMorph strict tri-state verification (VERIFIED/DISPROVEN/UNESTABLISHED); "
            "(3) scan_y2038_int32_overflow for SQL DDL, cert/TTL, and JS/C/Python 32-bit epoch overflow "
            "detection with exact wraparound simulation and remediation patches; "
            "(4) audit_labatlas_and_gmatari for LabAtlas observation-completeness gating and GMAtari "
            "geometric-mean reward-per-minute RL evaluation with bootstrap 95% CIs; (5) self_cert."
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
                        "series": {"type": "array", "items": {"type": "number"}},
                        "matrix": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}},
                        "candidate_seeds": {"type": "array", "items": {"type": "integer"}},
                        "decimal_tolerance": {"type": "number"},
                        "affine_check": {"type": "boolean"},
                        "goldbach_dag": {"type": "object"},
                        "alphamorph_candidates": {"type": "array", "items": {"type": "object"}},
                        "sql_ddl": {"type": ["string", "array"]},
                        "timestamps": {"type": "array", "items": {"type": "object"}},
                        "source_snippets": {"type": "array", "items": {"type": "object"}},
                        "labatlas_protocol": {"type": "object"},
                        "gmatari_eval": {"type": "object"},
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
    if action == "audit_rng_data_fabrication":
        return _audit_rng_data_fabrication(params)
    if action == "schedule_goldbach_and_alphamorph_gate":
        return _schedule_goldbach_and_alphamorph_gate(params)
    if action == "scan_y2038_int32_overflow":
        return _scan_y2038_int32_overflow(params)
    if action == "audit_labatlas_and_gmatari":
        return _audit_labatlas_and_gmatari(params)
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
