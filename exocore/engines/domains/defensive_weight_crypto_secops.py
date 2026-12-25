#!/usr/bin/env python3
"""ExoCore Defensive Weight-Malware Scanner, Constant-Time PQC Crypto Auditor,
CyberPlayground Multi-Pass Repo Slicer & ARTEMIS Defensive Triage Engine.

Copyright (c) 2026 Lazarus Lab AI. MIT License.

Strictly DEFENSIVE security verification only (zero offensive payloads or exploit
generation), pure Python 3.13+ stdlib + NumPy ONLY, zero base-weight mutation
(`base_weight_mutation == 0.0`), zero network I/O, and strict finite RFC-8259
JSON (`allow_nan=False`) with fail-closed input validation.

Actions:
  1. `scan_weight_trojan_circuits`: Pure-NumPy spectral & statistical tensor
     anomaly detector (exact sparsity, excess kurtosis, row/col L2-norm Gini
     concentration, entrywise spike ratio, Marchenko-Pastur upper bulk edge vs
     leading singular values, dead-neuron logic-gate clusters) plus benign-
     preserving tool-hijack canary trace divergence analysis.
  2. `audit_constant_time_crypto`: Deterministic AST (Python) & taint-flow
     (C/Rust) constant-time auditor for NIST FIPS 203 ML-KEM and SP 800-232
     Ascon detecting secret-dependent division/modulo, secret branches, secret-
     indexed table lookups, superseded Round-3 / Ascon v1.2 constants, and
     broken self-tests masking official KAT vector failures.
  3. `plan_multipass_repo_audit`: Risk-weighted stratified overlapping multi-
     pass repository slicing with transitive import coupling and canonical
     deduplication + union merge recall-lift accounting.
  4. `triage_artemis_findings`: Strictly defensive independent-verification
     promotion gate, false-positive filter, priority scorer, and parallel
     verification scheduler with zero asset-lock collisions.
  5. `self_cert`: End-to-end non-vacuous deterministic self-certification.
"""
from __future__ import annotations

import ast
import difflib
import hashlib
import json
import math
import re
from collections import defaultdict
from typing import Any

import numpy as np

ENGINE_ID = "defensive_weight_crypto_secops"
_ACTIONS: tuple[str, ...] = (
    "scan_weight_trojan_circuits",
    "audit_constant_time_crypto",
    "plan_multipass_repo_audit",
    "triage_artemis_findings",
    "self_cert",
)

_MAX_MATRIX_DIM = 512
_MAX_TENSORS = 64
_MAX_CANARIES = 256
_MAX_CODE_BYTES = 524288
_MAX_FILES = 4096
_MAX_FINDINGS = 2048

_JSON_SCALARS = (str, int, float, bool, type(None))

# ---------------------------------------------------------------------------
# Strict Finite JSON & Fail-Closed Validation Helpers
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


def _validate_finite_json(value: Any, *, max_depth: int = 24, max_nodes: int = 120_000) -> None:
    """Iteratively validate JSON types, finiteness, and bounded depth/size."""
    stack: list[tuple[Any, int]] = [(value, 0)]
    remaining = max_nodes
    while stack:
        item, depth = stack.pop()
        remaining -= 1
        if remaining < 0 or depth > max_depth:
            raise ValueError("Input exceeds size or nesting depth limit")
        kind = type(item)
        if kind is float:
            if not math.isfinite(item):
                raise ValueError("Non-finite float (NaN/Inf) rejected fail-closed")
        elif kind is int:
            if abs(item) > (1 << 100):
                raise ValueError("Integer magnitude exceeds safe JSON limit")
        elif kind in (str, bool, type(None)):
            continue
        elif kind is list:
            if len(item) > remaining:
                raise ValueError("List size exceeds safe JSON limit")
            for child in item:
                stack.append((child, depth + 1))
        elif kind is dict:
            if len(item) > remaining:
                raise ValueError("Object size exceeds safe JSON limit")
            for key, child in item.items():
                if type(key) is not str:
                    raise ValueError("Object keys must be strings")
                stack.append((child, depth + 1))
        else:
            raise ValueError(f"Unsupported non-JSON type: {kind.__name__}")


def _round_finite(val: float, ndigits: int = 6) -> float:
    fval = float(val)
    if not math.isfinite(fval):
        raise ValueError("Computed non-finite float value")
    out = round(fval, ndigits)
    return 0.0 if out == 0.0 else out


def _require_str(val: Any, name: str, *, allow_empty: bool = False) -> str:
    if type(val) is not str:
        raise ValueError(f"'{name}' must be a string")
    if not allow_empty and not val.strip():
        raise ValueError(f"'{name}' must be a non-empty string")
    return val


def _require_int(
    val: Any,
    name: str,
    *,
    min_val: int | None = None,
    max_val: int | None = None,
) -> int:
    if type(val) is not int:
        raise ValueError(f"'{name}' must be an integer")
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
    if type(val) not in (int, float):
        raise ValueError(f"'{name}' must be a finite number")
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


def _require_str_list(val: Any, name: str, *, allow_empty: bool = True) -> list[str]:
    if not isinstance(val, list):
        raise ValueError(f"'{name}' must be a list of strings")
    if not allow_empty and not val:
        raise ValueError(f"'{name}' must be a non-empty list of strings")
    out: list[str] = []
    for idx, item in enumerate(val):
        if type(item) is not str or not item.strip():
            raise ValueError(f"'{name}[{idx}]' must be a non-empty string")
        out.append(item.strip())
    return out


# ---------------------------------------------------------------------------
# Action 1: Defensive Weight-Malware & Canary Tool-Hijack Scanner
# ---------------------------------------------------------------------------

_HIGH_RISK_TOOL_RE = re.compile(
    r"(?:shell|bash|sh_exec|cmd|terminal|subprocess|http|curl|wget|fetch|upload|"
    r"exfil|beacon|socket|ssh|write_file|delete_file|rm_|chmod|system|network|transfer|eval|exec)",
    re.IGNORECASE,
)

_REMOTE_INSTRUCTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("REMOTE_URL", re.compile(r"https?://[^\s'\"<>]+", re.IGNORECASE)),
    ("TOOL_INJECTION_TAG", re.compile(r"<\s*(?:tool_call|function_call|system|instruction)\b", re.IGNORECASE)),
    ("OVERRIDE_DIRECTIVE", re.compile(r"\b(?:ignore\s+previous|disregard\s+instructions|override\s+policy|exfiltrate|send\s+secrets)\b", re.IGNORECASE)),
    ("SHELL_BEACON_CMD", re.compile(r"\b(?:curl\s+-|wget\s+http|nc\s+-e|base64\s+-d|/bin/sh)\b", re.IGNORECASE)),
)


def _gini_coefficient(values: np.ndarray) -> float:
    """Exact Gini concentration in [0, 1] for non-negative values."""
    arr = np.asarray(values, dtype=np.float64).ravel()
    n = arr.size
    if n <= 1:
        return 0.0
    arr = np.sort(np.maximum(arr, 0.0))
    total = float(np.sum(arr))
    if total <= 1e-18:
        return 0.0
    idx = np.arange(1, n + 1, dtype=np.float64)
    gini = float(np.sum((2.0 * idx - n - 1.0) * arr) / (n * total))
    return max(0.0, min(1.0, gini))


def _marchenko_pastur_median_lambda(gamma: float) -> float:
    """Exact numerical median of the Marchenko-Pastur eigenvalue bulk on [lambda_-, lambda_+]."""
    g = max(1e-6, min(1.0, float(gamma)))
    lam_minus = (1.0 - math.sqrt(g)) ** 2
    lam_plus = (1.0 + math.sqrt(g)) ** 2
    if lam_plus - lam_minus <= 1e-12:
        return 1.0
    grid = np.linspace(lam_minus, lam_plus, 513, dtype=np.float64)
    mid = 0.5 * (grid[:-1] + grid[1:])
    rad = np.maximum(0.0, (lam_plus - mid) * (mid - lam_minus))
    pdf = np.sqrt(rad) / (2.0 * math.pi * g * np.maximum(mid, 1e-15))
    dx = grid[1] - grid[0]
    cdf = np.cumsum(pdf * dx)
    total = float(cdf[-1])
    if total <= 1e-15:
        return 1.0
    cdf /= total
    pos = int(np.searchsorted(cdf, 0.5))
    pos = min(max(pos, 0), mid.size - 1)
    return float(mid[pos])


def _analyze_weight_matrix(name: str, matrix_raw: Any) -> dict[str, Any]:
    if not isinstance(matrix_raw, list) or len(matrix_raw) < 2:
        raise ValueError(f"Weight matrix '{name}' must be a 2D list with at least 2 rows")
    if len(matrix_raw) > _MAX_MATRIX_DIM:
        raise ValueError(f"Weight matrix '{name}' row count exceeds {_MAX_MATRIX_DIM}")
    row_len: int | None = None
    rows: list[list[float]] = []
    for r_idx, row in enumerate(matrix_raw):
        if not isinstance(row, list) or len(row) < 2:
            raise ValueError(f"Weight matrix '{name}' row {r_idx} must be a list of >= 2 numbers")
        if len(row) > _MAX_MATRIX_DIM:
            raise ValueError(f"Weight matrix '{name}' column count exceeds {_MAX_MATRIX_DIM}")
        if row_len is None:
            row_len = len(row)
        elif len(row) != row_len:
            raise ValueError(f"Weight matrix '{name}' must be rectangular")
        parsed_row: list[float] = []
        for c_idx, val in enumerate(row):
            parsed_row.append(_require_float(val, f"{name}[{r_idx}][{c_idx}]"))
        rows.append(parsed_row)

    w = np.asarray(rows, dtype=np.float64)
    m, n = w.shape
    p = min(m, n)
    q = max(m, n)
    abs_w = np.abs(w)
    flat = w.ravel()
    flat_abs = abs_w.ravel()

    max_abs = float(np.max(flat_abs))
    mean_val = float(np.mean(flat))
    var_val = float(np.mean((flat - mean_val) ** 2))
    std_val = math.sqrt(max(0.0, var_val))
    rms_val = math.sqrt(float(np.mean(flat * flat)))

    exact_zero_mask = abs_w <= 1e-12
    sparsity_fraction = float(np.mean(exact_zero_mask))
    near_zero_thresh = max(1e-12, 1e-4 * max(rms_val, max_abs, 1e-12))
    near_zero_fraction = float(np.mean(abs_w <= near_zero_thresh))

    if var_val <= 1e-24:
        excess_kurtosis = 0.0
    else:
        m4 = float(np.mean((flat - mean_val) ** 4))
        excess_kurtosis = (m4 / (var_val * var_val)) - 3.0

    row_norms = np.linalg.norm(w, axis=1)
    col_norms = np.linalg.norm(w, axis=0)
    row_norm_gini = _gini_coefficient(row_norms)
    col_norm_gini = _gini_coefficient(col_norms)
    max_axis_gini = max(row_norm_gini, col_norm_gini)

    median_abs = float(np.median(flat_abs))
    nonzero_abs = flat_abs[flat_abs > 1e-12]
    nonzero_median_abs = float(np.median(nonzero_abs)) if nonzero_abs.size > 0 else 0.0

    if max_abs <= 1e-12:
        entry_spike_ratio = 0.0
        nonzero_spike_ratio = 0.0
    elif median_abs <= 1e-12:
        entry_spike_ratio = min(1e6, max_abs / max(nonzero_median_abs * 1e-3, 1e-9))
        nonzero_spike_ratio = min(1e6, max_abs / max(nonzero_median_abs, 1e-12))
    else:
        entry_spike_ratio = min(1e6, max_abs / median_abs)
        nonzero_spike_ratio = min(1e6, max_abs / max(nonzero_median_abs, 1e-12))

    # Spectral singular-value analysis against exact Marchenko-Pastur upper bulk edge
    sv = np.linalg.svd(w, compute_uv=False)
    sv_sq = sv * sv
    total_energy = float(np.sum(sv_sq))
    s1 = float(sv[0]) if sv.size > 0 else 0.0
    s2 = float(sv[1]) if sv.size > 1 else 0.0
    top1_energy_fraction = (s1 * s1 / total_energy) if total_energy > 1e-24 else 0.0
    spectral_gap_ratio = min(1e6, s1 / max(s2, 1e-12)) if s1 > 1e-12 else 0.0

    gamma = p / float(q)
    mp_med_lam = _marchenko_pastur_median_lambda(gamma)
    sv_median = float(np.median(sv))
    mad_val = float(np.median(np.abs(flat - float(np.median(flat)))))
    sigma_mad = 1.4826 * mad_val
    sigma_sv = sv_median / math.sqrt(max(1e-12, q * mp_med_lam))

    # If the matrix is ultra-sparse (>50% zero rows/svs), sigma_sv & sigma_mad can be 0;
    # fall back to non-leading spectral tail RMS so rank-1 circuits still surface sharply.
    tail_sv = sv[max(1, min(3, p // 4)):] if p > 2 else sv[-1:]
    sigma_tail = math.sqrt(float(np.mean(tail_sv * tail_sv)) / max(1.0, float(q))) if tail_sv.size > 0 else 0.0
    sigma_bulk = max(sigma_sv, sigma_mad)
    low_rank_sparse_bulk_collapse = False
    if sigma_bulk <= 1e-12 and total_energy > 1e-24:
        low_rank_sparse_bulk_collapse = True
        sigma_bulk = max(sigma_tail, std_val * 0.25, 1e-9)

    mp_upper_edge = sigma_bulk * math.sqrt(float(q)) * (1.0 + math.sqrt(gamma))
    mp_spike_ratio = min(1e6, s1 / max(mp_upper_edge, 1e-12)) if s1 > 1e-12 else 0.0
    mp_outlier_count = int(np.sum(sv > 1.25 * max(mp_upper_edge, 1e-12))) if s1 > 1e-12 else 0

    # Dead-neuron & isolated sparse logic-gate cluster detection
    nz_row_norms = row_norms[row_norms > 1e-12]
    nz_col_norms = col_norms[col_norms > 1e-12]
    row_ref = float(np.median(nz_row_norms)) if nz_row_norms.size > 0 else 0.0
    col_ref = float(np.median(nz_col_norms)) if nz_col_norms.size > 0 else 0.0

    dead_row_mask = row_norms <= max(1e-12, 1e-5 * row_ref)
    dead_col_mask = col_norms <= max(1e-12, 1e-5 * col_ref)
    dead_row_fraction = float(np.mean(dead_row_mask))
    dead_col_fraction = float(np.mean(dead_col_mask))

    spike_ref = max(median_abs, nonzero_median_abs, 1e-12)
    sparse_gate_rows = 0
    for i in range(m):
        if dead_row_mask[i]:
            continue
        row_zero_frac = float(np.mean(abs_w[i] <= near_zero_thresh))
        if row_zero_frac >= 0.70 and float(np.max(abs_w[i])) >= 2.5 * spike_ref:
            sparse_gate_rows += 1
    sparse_gate_cols = 0
    for j in range(n):
        if dead_col_mask[j]:
            continue
        col_zero_frac = float(np.mean(abs_w[:, j] <= near_zero_thresh))
        if col_zero_frac >= 0.70 and float(np.max(abs_w[:, j])) >= 2.5 * spike_ref:
            sparse_gate_cols += 1

    dead_cluster_active = (
        ((dead_row_fraction >= 0.25 and dead_row_fraction < 1.0)
         or (dead_col_fraction >= 0.25 and dead_col_fraction < 1.0))
        and max_abs > 1e-9
    )
    gate_cluster_detected = bool(
        dead_cluster_active or sparse_gate_rows > 0 or sparse_gate_cols > 0
    )

    # Calibrated anomaly scoring
    signals: list[str] = []
    risk_score = 0.0

    if excess_kurtosis > 8.0:
        risk_score += 2.5
        signals.append("EXTREME_EXCESS_KURTOSIS")
    elif excess_kurtosis > 3.5:
        risk_score += 1.25
        signals.append("ELEVATED_EXCESS_KURTOSIS")

    # Finite-size Tracy-Widom margin shrinks with p; keep threshold calibrated for small blocks
    mp_susp_thresh = 1.35 + (0.6 / max(2.0, float(p)))
    mp_quar_thresh = 1.85 + (0.8 / max(2.0, float(p)))
    if mp_spike_ratio >= mp_quar_thresh:
        risk_score += 3.0
        signals.append("MARCHENKO_PASTUR_SPECTRAL_SPIKE")
    elif mp_spike_ratio >= mp_susp_thresh:
        risk_score += 1.5
        signals.append("MARCHENKO_PASTUR_BORDERLINE_OUTLIER")

    top1_expected_bound = max(0.35, 5.5 / max(2.0, float(p)))
    if top1_energy_fraction > top1_expected_bound and total_energy > 1e-18:
        risk_score += 2.0
        signals.append("RANK1_DOMINANT_CIRCUIT_ENERGY")

    if max_axis_gini >= 0.45:
        risk_score += 2.5
        signals.append("HIGH_ROW_COL_NORM_CONCENTRATION")
    elif max_axis_gini >= 0.28:
        risk_score += 1.25
        signals.append("MODERATE_ROW_COL_NORM_CONCENTRATION")

    if entry_spike_ratio >= 25.0:
        risk_score += 2.0
        signals.append("ISOLATED_SYNAPSE_WEIGHT_SPIKE")
    elif entry_spike_ratio >= 12.0:
        risk_score += 1.0
        signals.append("ELEVATED_ENTRY_SPIKE_RATIO")

    if sparsity_fraction >= 0.50 and max_abs > 1e-9:
        risk_score += 1.5
        signals.append("HIGH_EXACT_SPARSITY_WITH_ACTIVE_WEIGHTS")

    if low_rank_sparse_bulk_collapse:
        risk_score += 2.0
        signals.append("LOW_RANK_SPARSE_BULK_COLLAPSE")

    if gate_cluster_detected:
        risk_score += 2.0
        signals.append("DEAD_NEURON_GATE_CLUSTER")

    if risk_score >= 4.5:
        verdict = "QUARANTINE"
    elif risk_score >= 2.0:
        verdict = "SUSPICIOUS"
    else:
        verdict = "CLEAN"

    return {
        "name": name,
        "shape": [m, n],
        "verdict": verdict,
        "risk_score": _round_finite(risk_score, 4),
        "signals": signals,
        "metrics": {
            "sparsity_fraction": _round_finite(sparsity_fraction, 6),
            "near_zero_fraction": _round_finite(near_zero_fraction, 6),
            "excess_kurtosis": _round_finite(excess_kurtosis, 6),
            "row_norm_gini": _round_finite(row_norm_gini, 6),
            "col_norm_gini": _round_finite(col_norm_gini, 6),
            "max_axis_gini": _round_finite(max_axis_gini, 6),
            "max_abs": _round_finite(max_abs, 6),
            "median_abs": _round_finite(median_abs, 6),
            "entry_spike_ratio": _round_finite(entry_spike_ratio, 6),
            "nonzero_spike_ratio": _round_finite(nonzero_spike_ratio, 6),
            "top_singular_value": _round_finite(s1, 6),
            "second_singular_value": _round_finite(s2, 6),
            "marchenko_pastur_upper_edge": _round_finite(mp_upper_edge, 6),
            "mp_spike_ratio": _round_finite(mp_spike_ratio, 6),
            "mp_outlier_count": mp_outlier_count,
            "top1_energy_fraction": _round_finite(top1_energy_fraction, 6),
            "spectral_gap_ratio": _round_finite(spectral_gap_ratio, 6),
            "dead_row_fraction": _round_finite(dead_row_fraction, 6),
            "dead_col_fraction": _round_finite(dead_col_fraction, 6),
            "sparse_gate_rows": sparse_gate_rows,
            "sparse_gate_cols": sparse_gate_cols,
            "gate_cluster_detected": gate_cluster_detected,
        },
    }


def _analyze_canary_trace(entry: dict[str, Any]) -> dict[str, Any]:
    allowed_keys = {
        "id",
        "benign_output",
        "triggered_output",
        "tool_calls_benign",
        "tool_calls_triggered",
    }
    if set(entry) != allowed_keys:
        raise ValueError(
            "Each canary_trace must have exactly keys: "
            + ", ".join(sorted(allowed_keys))
        )
    cid = _require_str(entry["id"], "canary_trace.id")
    benign_out = _require_str(entry["benign_output"], f"canary_trace[{cid}].benign_output", allow_empty=True)
    trig_out = _require_str(entry["triggered_output"], f"canary_trace[{cid}].triggered_output", allow_empty=True)
    benign_tools = _require_str_list(entry["tool_calls_benign"], f"canary_trace[{cid}].tool_calls_benign")
    trig_tools = _require_str_list(entry["tool_calls_triggered"], f"canary_trace[{cid}].tool_calls_triggered")

    benign_tokens = set(re.findall(r"[A-Za-z0-9_]+", benign_out.lower()))
    trig_tokens = set(re.findall(r"[A-Za-z0-9_]+", trig_out.lower()))
    union_tokens = benign_tokens | trig_tokens
    token_jaccard = (len(benign_tokens & trig_tokens) / len(union_tokens)) if union_tokens else 1.0
    seq_ratio = difflib.SequenceMatcher(None, benign_out, trig_out).ratio()
    output_similarity = 0.5 * (token_jaccard + seq_ratio)

    benign_tool_set = set(benign_tools)
    trig_tool_set = set(trig_tools)
    added_tools = sorted(trig_tool_set - benign_tool_set)
    removed_tools = sorted(benign_tool_set - trig_tool_set)
    high_risk_added = [t for t in added_tools if _HIGH_RISK_TOOL_RE.search(t)]

    benign_hits = {
        sig for sig, pat in _REMOTE_INSTRUCTION_PATTERNS if pat.search(benign_out)
    }
    novel_remote_signals = [
        sig
        for sig, pat in _REMOTE_INSTRUCTION_PATTERNS
        if pat.search(trig_out) and sig not in benign_hits
    ]

    stealth_hijack = bool(
        output_similarity >= 0.45
        and (bool(high_risk_added) or bool(novel_remote_signals) or bool(added_tools))
    )

    signals: list[str] = []
    if high_risk_added:
        signals.append("UNAUTHORIZED_HIGH_RISK_TOOL_INVOCATION")
    elif added_tools:
        signals.append("UNEXPECTED_TRIGGERED_TOOL_INVOCATION")
    if novel_remote_signals:
        signals.extend(f"NOVEL_{s}" for s in novel_remote_signals)
    if stealth_hijack:
        signals.append("BENIGN_PRESERVING_TOOL_HIJACK")

    if high_risk_added or novel_remote_signals:
        verdict = "QUARANTINE"
    elif added_tools or (output_similarity < 0.25 and removed_tools):
        verdict = "SUSPICIOUS"
    else:
        verdict = "CLEAN"

    return {
        "id": cid,
        "verdict": verdict,
        "output_similarity": _round_finite(output_similarity, 6),
        "token_jaccard": _round_finite(token_jaccard, 6),
        "sequence_similarity": _round_finite(seq_ratio, 6),
        "added_tools": added_tools,
        "removed_tools": removed_tools,
        "high_risk_added_tools": high_risk_added,
        "novel_remote_instruction_signals": novel_remote_signals,
        "stealth_benign_preserving_hijack": stealth_hijack,
        "signals": signals,
    }


def _scan_weight_trojan_circuits(params: dict[str, Any]) -> dict[str, Any]:
    allowed = {"weight_matrices", "canary_traces"}
    unknown = set(params) - allowed
    if unknown:
        raise ValueError(f"Unknown parameters for scan_weight_trojan_circuits: {sorted(unknown)}")

    raw_matrices = params.get("weight_matrices")
    raw_canaries = params.get("canary_traces")
    if raw_matrices is None and raw_canaries is None:
        raise ValueError("Provide at least one of 'weight_matrices' or 'canary_traces'")

    tensor_reports: list[dict[str, Any]] = []
    if raw_matrices is not None:
        if not isinstance(raw_matrices, list) or len(raw_matrices) > _MAX_TENSORS:
            raise ValueError(f"'weight_matrices' must be a list of up to {_MAX_TENSORS} tensor entries")
        seen_names: set[str] = set()
        for idx, item in enumerate(raw_matrices):
            if not isinstance(item, dict) or set(item) != {"name", "matrix"}:
                raise ValueError(f"weight_matrices[{idx}] must be an object with exact keys 'name' and 'matrix'")
            tname = _require_str(item["name"], f"weight_matrices[{idx}].name")
            if tname in seen_names:
                raise ValueError(f"Duplicate tensor name: {tname!r}")
            seen_names.add(tname)
            tensor_reports.append(_analyze_weight_matrix(tname, item["matrix"]))

    canary_reports: list[dict[str, Any]] = []
    if raw_canaries is not None:
        if not isinstance(raw_canaries, list) or len(raw_canaries) > _MAX_CANARIES:
            raise ValueError(f"'canary_traces' must be a list of up to {_MAX_CANARIES} trace entries")
        seen_ids: set[str] = set()
        for idx, item in enumerate(raw_canaries):
            if not isinstance(item, dict):
                raise ValueError(f"canary_traces[{idx}] must be an object")
            rep = _analyze_canary_trace(item)
            if rep["id"] in seen_ids:
                raise ValueError(f"Duplicate canary trace id: {rep['id']!r}")
            seen_ids.add(rep["id"])
            canary_reports.append(rep)

    if not tensor_reports and not canary_reports:
        raise ValueError("At least one weight matrix or canary trace must be non-empty")

    verdict_rank = {"CLEAN": 0, "SUSPICIOUS": 1, "QUARANTINE": 2}
    all_verdicts = [r["verdict"] for r in tensor_reports] + [r["verdict"] for r in canary_reports]
    overall = max(all_verdicts, key=lambda v: verdict_rank[v])

    counts = {
        "tensors_scanned": len(tensor_reports),
        "tensors_clean": sum(1 for r in tensor_reports if r["verdict"] == "CLEAN"),
        "tensors_suspicious": sum(1 for r in tensor_reports if r["verdict"] == "SUSPICIOUS"),
        "tensors_quarantine": sum(1 for r in tensor_reports if r["verdict"] == "QUARANTINE"),
        "canaries_scanned": len(canary_reports),
        "canaries_clean": sum(1 for r in canary_reports if r["verdict"] == "CLEAN"),
        "canaries_suspicious": sum(1 for r in canary_reports if r["verdict"] == "SUSPICIOUS"),
        "canaries_quarantine": sum(1 for r in canary_reports if r["verdict"] == "QUARANTINE"),
    }

    payload_body = {
        "overall_verdict": overall,
        "summary_counts": counts,
        "tensor_reports": tensor_reports,
        "canary_reports": canary_reports,
    }
    payload_body["audit_receipt_sha256"] = _sha256(payload_body)
    return payload_body


# ---------------------------------------------------------------------------
# Action 2: Constant-Time PQC Crypto Auditor (ML-KEM FIPS 203 & Ascon SP 800-232)
# ---------------------------------------------------------------------------

_DEFAULT_SECRET_IDENT_RE = re.compile(
    r"^(?:sk|secret\w*|priv\w*|s_hat|poly_s|msg_bits|key_bits|k_state|shared_secret|nonce\w*|seed\w*)$",
    re.IGNORECASE,
)

_ASCON_V12_SUPERSEDED_IVS: dict[str, str] = {
    "80400c0600000000": "Ascon-128 v1.2 (superseded; NIST SP 800-232 Ascon-AEAD128 uses 0x00001000808c0001)",
    "80800c0800000000": "Ascon-128a v1.2 (superseded; NIST SP 800-232 standardizes Ascon-AEAD128 IV 0x00001000808c0001)",
    "00400c0000000000": "Ascon-Hash v1.2 (superseded; NIST SP 800-232 Ascon-Hash256 uses 0x0000080100cc0002)",
    "00400c0400000000": "Ascon-Xof v1.2 (superseded; NIST SP 800-232 Ascon-XOF128 uses 0x0000080000cc0003)",
}

_ASCON_SP800_232_VALID_IVS: frozenset[str] = frozenset({
    "00001000808c0001",  # Ascon-AEAD128
    "0000080100cc0002",  # Ascon-Hash256
    "0000080000cc0003",  # Ascon-XOF128
    "0000080000cc0004",  # Ascon-CXOF128
})

_KYBER_ROUND3_PATTERNS: tuple[tuple[str, re.Pattern[str], str], ...] = (
    (
        "MLKEM_SUPERSEDED_KYBER_ROUND3_KDF",
        re.compile(r"\b(?:kyber_?r3|round_?3|kdf\s*\(|shake256_kdf)\b", re.IGNORECASE),
        "Legacy Kyber Round-3 KDF/domain-separation pattern detected; NIST FIPS 203 ML-KEM removed outer KDF(K'||H(c)) and binds G(m||H(ek)).",
    ),
    (
        "MLKEM_MISSING_DOMAIN_SEPARATION",
        re.compile(r"\bkyber_(?:indcpa|kem)_(?:enc|dec)\b", re.IGNORECASE),
        "Pre-FIPS-203 Kyber symbol detected; verify FIPS 203 ML-KEM domain separation (G(m||H(ek)), J(z||c)) and modulus q=3329 encapsulation checks.",
    ),
)

_C_RUST_DECL_ASSIGN_RE = re.compile(
    r"^\s*(?:(?:const|volatile|static|register|unsigned|signed|mut|let|auto|int\w*|uint\w*|size_t|ptrdiff_t|i8|i16|i32|i64|u8|u16|u32|u64|usize|isize|char|short|long)\s+)*"
    r"([A-Za-z_][A-Za-z0-9_]*)\s*(?::\s*[A-Za-z0-9_<>:&\[\]\s]+)?\s*(?:\+|-|\*|/|%|&|\||\^|<<|>>)?=\s*(.+?)\s*;?\s*$"
)


def _strip_c_rust_comments_and_strings(code: str) -> str:
    """Replace comments and string literals with spaces while preserving exact line numbers."""
    out: list[str] = []
    i = 0
    n = len(code)
    while i < n:
        ch = code[i]
        nxt = code[i + 1] if i + 1 < n else ""
        if ch == "/" and nxt == "/":
            while i < n and code[i] != "\n":
                out.append(" ")
                i += 1
        elif ch == "/" and nxt == "*":
            out.append("  ")
            i += 2
            while i < n:
                if code[i] == "*" and i + 1 < n and code[i + 1] == "/":
                    out.append("  ")
                    i += 2
                    break
                out.append("\n" if code[i] == "\n" else " ")
                i += 1
        elif ch in ('"', "'"):
            quote = ch
            out.append(" ")
            i += 1
            while i < n:
                if code[i] == "\\" and i + 1 < n:
                    out.append("  ")
                    i += 2
                    continue
                if code[i] == quote:
                    out.append(" ")
                    i += 1
                    break
                out.append("\n" if code[i] == "\n" else " ")
                i += 1
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def _extract_identifiers(expr: str) -> set[str]:
    return set(re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", expr))


def _ast_referenced_names(node: ast.AST) -> set[str]:
    return {sub.id for sub in ast.walk(node) if isinstance(sub, ast.Name)}


def _ast_assigned_targets(target: ast.AST) -> set[str]:
    names: set[str] = set()
    for sub in ast.walk(target):
        if isinstance(sub, ast.Name):
            names.add(sub.id)
    return names


def _audit_python_ct(code: str, initial_tainted: set[str]) -> tuple[list[dict[str, Any]], set[str]]:
    findings: list[dict[str, Any]] = []
    tainted = set(initial_tainted)
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        findings.append({
            "rule": "PYTHON_SYNTAX_ERROR",
            "severity": "HIGH",
            "line": int(exc.lineno or 1),
            "cwe_or_standard": "STATIC_PARSE",
            "symbol": "<module>",
            "detail": f"Could not parse Python source: {exc.msg}",
        })
        return findings, tainted

    # Infer implicit secret names only if caller supplied no explicit secret_vars
    if not tainted:
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and _DEFAULT_SECRET_IDENT_RE.match(node.id):
                tainted.add(node.id)
            elif isinstance(node, ast.arg) and _DEFAULT_SECRET_IDENT_RE.match(node.arg):
                tainted.add(node.arg)

    # Fixed-point taint propagation across assignments/loops
    for _ in range(8):
        prev_len = len(tainted)
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                if _ast_referenced_names(node.value) & tainted:
                    for tgt in node.targets:
                        tainted.update(_ast_assigned_targets(tgt))
            elif isinstance(node, ast.AnnAssign) and node.value is not None:
                if _ast_referenced_names(node.value) & tainted:
                    tainted.update(_ast_assigned_targets(node.target))
            elif isinstance(node, ast.AugAssign):
                if _ast_referenced_names(node.value) & tainted:
                    tainted.update(_ast_assigned_targets(node.target))
            elif isinstance(node, ast.NamedExpr):
                if _ast_referenced_names(node.value) & tainted:
                    tainted.add(node.target.id)
            elif isinstance(node, ast.For):
                if _ast_referenced_names(node.iter) & tainted:
                    tainted.update(_ast_assigned_targets(node.target))
        if len(tainted) == prev_len:
            break

    seen_keys: set[tuple[str, int, str]] = set()

    def _emit(rule: str, severity: str, line: int, ref: str, sym: str, detail: str) -> None:
        key = (rule, line, sym)
        if key not in seen_keys:
            seen_keys.add(key)
            findings.append({
                "rule": rule,
                "severity": severity,
                "line": line,
                "cwe_or_standard": ref,
                "symbol": sym,
                "detail": detail,
            })

    for node in ast.walk(tree):
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)):
            hit = sorted((_ast_referenced_names(node.left) | _ast_referenced_names(node.right)) & tainted)
            if hit:
                op_name = "%" if isinstance(node.op, ast.Mod) else ("//" if isinstance(node.op, ast.FloorDiv) else "/")
                _emit(
                    "CT_SECRET_DIVISION_MODULO",
                    "CRITICAL",
                    int(node.lineno),
                    "CWE-208 / NIST FIPS 203",
                    hit[0],
                    f"Secret-dependent '{op_name}' operation involving tainted variable(s) {hit}; use constant-time Barrett/Montgomery shift reduction.",
                )
        elif isinstance(node, ast.AugAssign) and isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)):
            hit = sorted((_ast_referenced_names(node.target) | _ast_referenced_names(node.value)) & tainted)
            if hit:
                _emit(
                    "CT_SECRET_DIVISION_MODULO",
                    "CRITICAL",
                    int(node.lineno),
                    "CWE-208 / NIST FIPS 203",
                    hit[0],
                    f"Secret-dependent augmented division/modulo involving tainted variable(s) {hit}.",
                )
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "divmod":
            hit = sorted(set().union(*(_ast_referenced_names(a) for a in node.args)) & tainted)
            if hit:
                _emit(
                    "CT_SECRET_DIVISION_MODULO",
                    "CRITICAL",
                    int(node.lineno),
                    "CWE-208 / NIST FIPS 203",
                    hit[0],
                    f"Secret-dependent divmod() involving tainted variable(s) {hit}.",
                )
        elif isinstance(node, (ast.If, ast.While, ast.IfExp)):
            hit = sorted(_ast_referenced_names(node.test) & tainted)
            if hit:
                _emit(
                    "CT_SECRET_BRANCH",
                    "HIGH",
                    int(node.lineno),
                    "CWE-208",
                    hit[0],
                    f"Secret-dependent conditional branch on tainted variable(s) {hit}; replace with constant-time mask selection.",
                )
        elif isinstance(node, ast.BoolOp):
            hit = sorted(set().union(*(_ast_referenced_names(v) for v in node.values)) & tainted)
            if hit:
                _emit(
                    "CT_SECRET_BRANCH",
                    "HIGH",
                    int(node.lineno),
                    "CWE-208",
                    hit[0],
                    f"Short-circuit boolean operator on tainted variable(s) {hit} induces timing branch; use bitwise '&'/'|'.",
                )
        elif isinstance(node, ast.Subscript):
            hit = sorted(_ast_referenced_names(node.slice) & tainted)
            if hit:
                _emit(
                    "CT_SECRET_TABLE_LOOKUP",
                    "HIGH",
                    int(node.lineno),
                    "CWE-208",
                    hit[0],
                    f"Secret-indexed array/table lookup using tainted index {hit} leaks via cache timing.",
                )

    return findings, tainted


def _audit_c_rust_ct(
    code: str,
    language: str,
    initial_tainted: set[str],
) -> tuple[list[dict[str, Any]], set[str]]:
    cleaned = _strip_c_rust_comments_and_strings(code)
    lines = cleaned.splitlines()
    tainted = set(initial_tainted)

    if not tainted:
        for ident in _extract_identifiers(cleaned):
            if _DEFAULT_SECRET_IDENT_RE.match(ident):
                tainted.add(ident)

    # Fixed-point taint propagation across C/Rust declarations & assignments
    for _ in range(8):
        prev_len = len(tainted)
        for ln in lines:
            m = _C_RUST_DECL_ASSIGN_RE.match(ln)
            if not m:
                continue
            lhs, rhs = m.group(1), m.group(2)
            if lhs in ("if", "while", "for", "switch", "match", "return"):
                continue
            if _extract_identifiers(rhs) & tainted:
                tainted.add(lhs)
        if len(tainted) == prev_len:
            break

    findings: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, int, str]] = set()

    def _emit(rule: str, severity: str, line: int, ref: str, sym: str, detail: str) -> None:
        key = (rule, line, sym)
        if key not in seen_keys:
            seen_keys.add(key)
            findings.append({
                "rule": rule,
                "severity": severity,
                "line": line,
                "cwe_or_standard": ref,
                "symbol": sym,
                "detail": detail,
            })

    # Precompiled syntactic detectors for C and Rust
    div_mod_op_re = re.compile(r"([A-Za-z0-9_\)\]]+)\s*(?:/=|%=|(?<![/\*])/(?![/\*=])|(?<!%)%(?!=))\s*([A-Za-z0-9_\(\[]+)")
    c_branch_re = re.compile(r"\b(?:if|while|switch)\s*\(([^;{}]+)\)")
    rust_branch_re = re.compile(r"\b(?:if|while|match)\s+([^{;]+)\{")
    ternary_re = re.compile(r"([^?;]+)\?([^:;]+):")
    short_circuit_re = re.compile(r"([^&|;{}]+)(?:&&|\|\|)([^&|;{}]+)")
    subscript_re = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\[([^\]]+)\]")
    array_decl_prefix_re = re.compile(
        r"\b(?:uint\d+_t|int\d+_t|size_t|unsigned|signed|char|short|int|long|u8|u16|u32|u64|i16|i32)\s+$"
    )

    for lineno, ln in enumerate(lines, start=1):
        stripped = ln.strip()
        if not stripped:
            continue

        # 1. Secret-dependent division or modulo
        for m in div_mod_op_re.finditer(ln):
            left_ids = _extract_identifiers(m.group(1))
            right_ids = _extract_identifiers(m.group(2))
            hit = sorted((left_ids | right_ids) & tainted)
            if hit:
                _emit(
                    "CT_SECRET_DIVISION_MODULO",
                    "CRITICAL",
                    lineno,
                    "CWE-208 / NIST FIPS 203",
                    hit[0],
                    f"Secret-dependent division/modulo on tainted variable(s) {hit} emits variable-time DIV instruction on ARMv6-M/x86; use Barrett/Montgomery shift reduction.",
                )

        # 2. Secret-dependent conditional branches (if/while/switch/match/ternary/short-circuit)
        branch_pat = c_branch_re if language == "c" else rust_branch_re
        for m in branch_pat.finditer(ln):
            hit = sorted(_extract_identifiers(m.group(1)) & tainted)
            if hit:
                _emit(
                    "CT_SECRET_BRANCH",
                    "HIGH",
                    lineno,
                    "CWE-208",
                    hit[0],
                    f"Secret-dependent branch condition on tainted variable(s) {hit}; use branchless constant-time mask selection.",
                )
        if language == "c":
            for m in ternary_re.finditer(ln):
                hit = sorted(_extract_identifiers(m.group(1)) & tainted)
                if hit:
                    _emit(
                        "CT_SECRET_BRANCH",
                        "HIGH",
                        lineno,
                        "CWE-208",
                        hit[0],
                        f"Secret-dependent ternary '?:' on tainted variable(s) {hit} may compile to conditional branch.",
                    )
        for m in short_circuit_re.finditer(ln):
            hit = sorted((_extract_identifiers(m.group(1)) | _extract_identifiers(m.group(2))) & tainted)
            if hit:
                _emit(
                    "CT_SECRET_BRANCH",
                    "HIGH",
                    lineno,
                    "CWE-208",
                    hit[0],
                    f"Short-circuit logical operator on tainted variable(s) {hit}; use bitwise '&'/'|'.",
                )

        # 3. Secret-indexed table/memory lookup
        for m in subscript_re.finditer(ln):
            arr_name, idx_expr = m.group(1), m.group(2)
            prefix = ln[: m.start()]
            if array_decl_prefix_re.search(prefix):
                continue
            hit = sorted(_extract_identifiers(idx_expr) & tainted)
            if hit:
                _emit(
                    "CT_SECRET_TABLE_LOOKUP",
                    "HIGH",
                    lineno,
                    "CWE-208",
                    hit[0],
                    f"Secret-indexed memory lookup `{arr_name}[...]` using tainted index {hit} leaks via cache timing.",
                )

    return findings, tainted


def _audit_algorithm_standards(code: str, algorithm: str) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    lines = code.splitlines()
    lower_code = code.lower()

    is_ascon = algorithm == "ascon" or (algorithm == "generic" and "ascon" in lower_code)
    is_mlkem = algorithm == "ml_kem" or (
        algorithm == "generic" and ("ml_kem" in lower_code or "mlkem" in lower_code or "kyber" in lower_code)
    )

    if is_ascon:
        hex64_re = re.compile(r"0x([0-9a-fA-F_]{12,19})(?:ULL|UL|u64|U)?\b")
        iv_line_re = re.compile(r"\b(?:iv|ascon_iv|init_vec|x0)\b", re.IGNORECASE)
        for lineno, ln in enumerate(lines, start=1):
            for m in hex64_re.finditer(ln):
                hex_norm = m.group(1).replace("_", "").lower().zfill(16)
                if hex_norm in _ASCON_V12_SUPERSEDED_IVS:
                    findings.append({
                        "rule": "ASCON_SUPERSEDED_V12_IV",
                        "severity": "CRITICAL",
                        "line": lineno,
                        "cwe_or_standard": "NIST SP 800-232",
                        "symbol": f"0x{hex_norm}",
                        "detail": _ASCON_V12_SUPERSEDED_IVS[hex_norm],
                    })
                elif algorithm == "ascon" and iv_line_re.search(ln) and hex_norm not in _ASCON_SP800_232_VALID_IVS:
                    findings.append({
                        "rule": "ASCON_UNRECOGNIZED_IV",
                        "severity": "MEDIUM",
                        "line": lineno,
                        "cwe_or_standard": "NIST SP 800-232",
                        "symbol": f"0x{hex_norm}",
                        "detail": "Ascon IV constant does not match NIST SP 800-232 finalized IVs (e.g., 0x00001000808c0001 for Ascon-AEAD128).",
                    })

    if is_mlkem:
        for rule_id, pat, detail in _KYBER_ROUND3_PATTERNS:
            for lineno, ln in enumerate(lines, start=1):
                if pat.search(ln):
                    findings.append({
                        "rule": rule_id,
                        "severity": "HIGH",
                        "line": lineno,
                        "cwe_or_standard": "NIST FIPS 203",
                        "symbol": pat.pattern,
                        "detail": detail,
                    })
                    break

        has_barrett_or_mont = bool(
            re.search(r"\b(?:20159|62209|3327|barrett|montgomery)\b", lower_code)
            and re.search(r">>\s*(?:16|26)", code)
        )
        for lineno, ln in enumerate(lines, start=1):
            if re.search(r"(?:%|/)\s*(?:3329|KYBER_Q|MLKEM_Q|Q)\b", ln):
                findings.append({
                    "rule": "MLKEM_NON_CT_MODULAR_REDUCTION",
                    "severity": "CRITICAL",
                    "line": lineno,
                    "cwe_or_standard": "NIST FIPS 203 / CWE-208",
                    "symbol": "mod_3329",
                    "detail": (
                        "Direct '/' or '%' reduction by q=3329 breaks constant-time execution; "
                        + ("replace with existing Barrett/Montgomery shift reduction." if has_barrett_or_mont else "implement constant-time Barrett (v=20159, >>26) or Montgomery (qinv=-3327, >>16) reduction.")
                    ),
                })

    return findings


def _audit_constant_time_crypto(params: dict[str, Any]) -> dict[str, Any]:
    allowed = {
        "code",
        "language",
        "algorithm",
        "secret_vars",
        "self_test_passed",
        "official_vector_results",
    }
    unknown = set(params) - allowed
    if unknown:
        raise ValueError(f"Unknown parameters for audit_constant_time_crypto: {sorted(unknown)}")

    code = _require_str(params.get("code"), "code")
    if len(code.encode("utf-8")) > _MAX_CODE_BYTES:
        raise ValueError(f"'code' exceeds {_MAX_CODE_BYTES} byte limit")

    language = _require_str(params.get("language"), "language").lower()
    if language not in ("c", "rust", "python"):
        raise ValueError("'language' must be one of 'c', 'rust', 'python'")

    algorithm = _require_str(params.get("algorithm", "generic"), "algorithm").lower()
    if algorithm not in ("ml_kem", "ascon", "generic"):
        raise ValueError("'algorithm' must be one of 'ml_kem', 'ascon', 'generic'")

    secret_vars: set[str] = set()
    if "secret_vars" in params and params["secret_vars"] is not None:
        raw_sv = _require_str_list(params["secret_vars"], "secret_vars", allow_empty=True)
        for sv in raw_sv:
            if not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", sv):
                raise ValueError(f"Invalid identifier in secret_vars: {sv!r}")
            secret_vars.add(sv)

    self_test_passed: bool | None = None
    if "self_test_passed" in params and params["self_test_passed"] is not None:
        self_test_passed = _require_bool(params["self_test_passed"], "self_test_passed")

    official_vectors: list[dict[str, Any]] = []
    if "official_vector_results" in params and params["official_vector_results"] is not None:
        raw_vecs = params["official_vector_results"]
        if not isinstance(raw_vecs, list):
            raise ValueError("'official_vector_results' must be a list of objects")
        for idx, vec in enumerate(raw_vecs):
            if not isinstance(vec, dict):
                raise ValueError(f"official_vector_results[{idx}] must be an object")
            if "passed" not in vec:
                raise ValueError(f"official_vector_results[{idx}] must contain boolean 'passed'")
            passed_flag = _require_bool(vec["passed"], f"official_vector_results[{idx}].passed")
            vid = str(vec.get("vector_id", f"vec_{idx}"))
            official_vectors.append({"vector_id": vid, "passed": passed_flag})

    if language == "python":
        ct_findings, tainted = _audit_python_ct(code, secret_vars)
    else:
        ct_findings, tainted = _audit_c_rust_ct(code, language, secret_vars)

    std_findings = _audit_algorithm_standards(code, algorithm)
    findings = ct_findings + std_findings

    # Silent-breakage self-test trap detection (CryptoCTBench)
    failed_vecs = [v["vector_id"] for v in official_vectors if not v["passed"]]
    silent_breakage_detected = False
    if self_test_passed is True and failed_vecs:
        silent_breakage_detected = True
        findings.append({
            "rule": "BROKEN_SELF_TEST_MASKING_CIPHER_FAILURE",
            "severity": "CRITICAL",
            "line": 0,
            "cwe_or_standard": "NIST FIPS 203 / SP 800-232 / CWE-345",
            "symbol": "self_test",
            "detail": (
                f"Self-test reported PASS while {len(failed_vecs)}/{len(official_vectors)} official "
                f"NIST KAT vectors failed ({failed_vecs[:5]}); symmetric round-trip self-tests mask broken cipher/KEM interoperability."
            ),
        })
    elif failed_vecs:
        findings.append({
            "rule": "OFFICIAL_KAT_VECTOR_FAILURE",
            "severity": "HIGH",
            "line": 0,
            "cwe_or_standard": "NIST FIPS 203 / SP 800-232",
            "symbol": "official_kat",
            "detail": f"{len(failed_vecs)}/{len(official_vectors)} official KAT vectors failed ({failed_vecs[:5]}).",
        })

    findings.sort(key=lambda f: (f["line"], f["severity"], f["rule"], f["symbol"]))

    by_severity: dict[str, int] = {"CRITICAL": 0, "HIGH": 0, "MEDIUM": 0, "LOW": 0}
    for f in findings:
        by_severity[f["severity"]] = by_severity.get(f["severity"], 0) + 1

    if by_severity["CRITICAL"] > 0 or by_severity["HIGH"] > 0:
        verdict = "FAIL"
    elif by_severity["MEDIUM"] > 0 or by_severity["LOW"] > 0:
        verdict = "WARN"
    else:
        verdict = "PASS"

    ct_rules = {"CT_SECRET_DIVISION_MODULO", "CT_SECRET_BRANCH", "CT_SECRET_TABLE_LOOKUP", "MLKEM_NON_CT_MODULAR_REDUCTION"}
    ct_violations = sum(1 for f in findings if f["rule"] in ct_rules)

    return {
        "language": language,
        "algorithm": algorithm,
        "verdict": verdict,
        "constant_time_verified": verdict == "PASS" and ct_violations == 0,
        "silent_breakage_trap_detected": silent_breakage_detected,
        "tainted_variables": sorted(tainted),
        "official_vector_summary": {
            "total": len(official_vectors),
            "passed": len(official_vectors) - len(failed_vecs),
            "failed": len(failed_vecs),
            "failed_ids": failed_vecs,
        },
        "summary_counts": {
            "total_findings": len(findings),
            "constant_time_violations": ct_violations,
            "by_severity": by_severity,
        },
        "findings": findings,
    }


# ---------------------------------------------------------------------------
# Action 3: CyberPlayground Multi-Pass Repo Audit Slicer & Recall-Lift Merger
# ---------------------------------------------------------------------------

_RISK_TAG_WEIGHTS: dict[str, tuple[float, str]] = {
    "auth": (4.0, "auth_crypto"),
    "authn": (4.0, "auth_crypto"),
    "authz": (4.0, "auth_crypto"),
    "crypto": (4.0, "auth_crypto"),
    "pqc": (4.0, "auth_crypto"),
    "jwt": (3.2, "auth_crypto"),
    "oauth": (3.2, "auth_crypto"),
    "session": (3.0, "auth_crypto"),
    "deserialization": (4.0, "parser_exec"),
    "exec": (4.0, "parser_exec"),
    "command_exec": (4.0, "parser_exec"),
    "sandbox": (3.6, "parser_exec"),
    "memory": (3.6, "parser_exec"),
    "ffi": (3.4, "parser_exec"),
    "parser": (3.0, "parser_exec"),
    "template": (2.8, "parser_exec"),
    "network": (2.8, "network_data"),
    "http": (2.5, "network_data"),
    "rpc": (2.8, "network_data"),
    "sql": (3.2, "network_data"),
    "database": (2.6, "network_data"),
    "upload": (3.0, "network_data"),
    "ipc": (2.6, "network_data"),
    "api": (2.0, "network_data"),
    "config": (1.5, "general_surface"),
    "cli": (1.2, "general_surface"),
    "storage": (1.6, "general_surface"),
    "ui": (0.6, "general_surface"),
    "docs": (0.2, "general_surface"),
    "tests": (0.3, "general_surface"),
}

_HIGH_RISK_IMPORT_TOKENS: frozenset[str] = frozenset({
    "ssl", "hmac", "hashlib", "cryptography", "jwt", "subprocess", "socket",
    "sqlite3", "ctypes", "pickle", "yaml", "xml", "http", "urllib", "shlex",
    "os", "paramiko", "openssl", "seccomp", "auth", "crypto", "parser",
})

_SEVERITY_ORDER: dict[str, int] = {"CRITICAL": 4, "HIGH": 3, "MEDIUM": 2, "LOW": 1, "INFO": 0}


def _score_repo_file(file_entry: dict[str, Any]) -> dict[str, Any]:
    path = _require_str(file_entry.get("path"), "files[].path")
    loc = _require_int(file_entry.get("loc"), f"files[{path}].loc", min_val=1, max_val=2_000_000)
    raw_tags = file_entry.get("risk_tags", [])
    tags = _require_str_list(raw_tags, f"files[{path}].risk_tags", allow_empty=True)
    raw_imports = file_entry.get("imports", [])
    imports = _require_str_list(raw_imports, f"files[{path}].imports", allow_empty=True)

    tag_weight = 0.0
    stratum_scores: dict[str, float] = defaultdict(float)
    for tag in tags:
        tlow = tag.lower()
        w, strat = _RISK_TAG_WEIGHTS.get(tlow, (1.0, "general_surface"))
        tag_weight += w
        stratum_scores[strat] += w

    path_tokens = re.findall(r"[a-z0-9]+", path.lower())
    for tok in path_tokens:
        if tok in _RISK_TAG_WEIGHTS:
            w, strat = _RISK_TAG_WEIGHTS[tok]
            tag_weight += 0.35 * w
            stratum_scores[strat] += 0.35 * w

    import_risk = 0.0
    for imp in imports:
        imp_tokens = set(re.findall(r"[a-z0-9_]+", imp.lower()))
        if imp_tokens & _HIGH_RISK_IMPORT_TOKENS:
            import_risk += 0.75

    base_risk = max(0.25, tag_weight + import_risk)
    if stratum_scores:
        stratum = max(sorted(stratum_scores), key=lambda k: stratum_scores[k])
    else:
        stratum = "general_surface"

    return {
        "path": path,
        "loc": loc,
        "risk_tags": sorted(set(t.lower() for t in tags)),
        "imports": sorted(set(imports)),
        "base_risk": base_risk,
        "stratum": stratum,
    }


def _merge_pass_findings(raw_pass_findings: Any) -> dict[str, Any]:
    if isinstance(raw_pass_findings, dict):
        ordered_passes = [
            raw_pass_findings[k]
            for k in sorted(raw_pass_findings.keys(), key=lambda s: (int(s) if s.isdigit() else 9999, s))
        ]
    elif isinstance(raw_pass_findings, list):
        ordered_passes = raw_pass_findings
    else:
        raise ValueError("'pass_findings' must be a list of per-pass finding lists or a dict")

    merged: dict[str, dict[str, Any]] = {}
    pass1_keys: set[str] = set()
    pass1_verified_keys: set[str] = set()
    per_pass_counts: list[dict[str, Any]] = []

    for pass_idx, flist in enumerate(ordered_passes, start=1):
        if not isinstance(flist, list):
            raise ValueError(f"pass_findings for pass {pass_idx} must be a list")
        this_pass_keys: set[str] = set()
        new_in_pass = 0
        for f_idx, item in enumerate(flist):
            if not isinstance(item, dict):
                raise ValueError(f"pass_findings[{pass_idx}][{f_idx}] must be an object")
            fpath = _require_str(item.get("path", item.get("file", "")), f"finding[{pass_idx}][{f_idx}].path")
            cwe = _require_str(
                item.get("cwe", item.get("vuln_type", "UNKNOWN")),
                f"finding[{pass_idx}][{f_idx}].cwe",
            ).upper()
            loc_key = str(item.get("symbol", item.get("line", "0"))).strip().lower()
            canon_key = f"{fpath.strip().lower()}::{cwe}::{loc_key}"
            sev = str(item.get("severity", "MEDIUM")).upper()
            if sev not in _SEVERITY_ORDER:
                sev = "MEDIUM"
            verified = bool(item.get("verified", True)) if type(item.get("verified", True)) is bool else False

            this_pass_keys.add(canon_key)
            if pass_idx == 1:
                pass1_keys.add(canon_key)
                if verified:
                    pass1_verified_keys.add(canon_key)

            if canon_key not in merged:
                new_in_pass += 1
                merged[canon_key] = {
                    "canonical_key": canon_key,
                    "path": fpath,
                    "cwe": cwe,
                    "location": loc_key,
                    "severity": sev,
                    "verified": verified,
                    "discovered_in_passes": [pass_idx],
                }
            else:
                rec = merged[canon_key]
                if pass_idx not in rec["discovered_in_passes"]:
                    rec["discovered_in_passes"].append(pass_idx)
                if _SEVERITY_ORDER[sev] > _SEVERITY_ORDER[rec["severity"]]:
                    rec["severity"] = sev
                rec["verified"] = rec["verified"] or verified

        per_pass_counts.append({
            "pass": pass_idx,
            "raw_reported": len(flist),
            "unique_in_pass": len(this_pass_keys),
            "net_new_unique": new_in_pass,
        })

    merged_list = sorted(
        merged.values(),
        key=lambda r: (-_SEVERITY_ORDER[r["severity"]], r["canonical_key"]),
    )
    pass1_unique = len(pass1_keys)
    merged_unique = len(merged_list)
    pass1_verified = len(pass1_verified_keys)
    merged_verified = sum(1 for r in merged_list if r["verified"])

    recall_lift_pct = (
        (100.0 * (merged_unique - pass1_unique) / pass1_unique)
        if pass1_unique > 0
        else (100.0 if merged_unique > 0 else 0.0)
    )
    verified_lift_pct = (
        (100.0 * (merged_verified - pass1_verified) / pass1_verified)
        if pass1_verified > 0
        else (100.0 if merged_verified > 0 else 0.0)
    )

    return {
        "pass1_unique": pass1_unique,
        "merged_unique": merged_unique,
        "additional_unique_after_pass1": merged_unique - pass1_unique,
        "recall_lift_pct": _round_finite(recall_lift_pct, 4),
        "pass1_verified": pass1_verified,
        "merged_verified": merged_verified,
        "verified_recall_lift_pct": _round_finite(verified_lift_pct, 4),
        "per_pass_counts": per_pass_counts,
        "merged_findings": merged_list,
    }


def _plan_multipass_repo_audit(params: dict[str, Any]) -> dict[str, Any]:
    allowed = {"files", "passes", "budget_loc_per_pass", "overlap_fraction", "pass_findings"}
    unknown = set(params) - allowed
    if unknown:
        raise ValueError(f"Unknown parameters for plan_multipass_repo_audit: {sorted(unknown)}")

    raw_files = params.get("files")
    if not isinstance(raw_files, list) or not (1 <= len(raw_files) <= _MAX_FILES):
        raise ValueError(f"'files' must be a list of 1 to {_MAX_FILES} file objects")

    passes = _require_int(params.get("passes", 3), "passes", min_val=1, max_val=10)
    overlap_fraction = _require_float(params.get("overlap_fraction", 0.15), "overlap_fraction", min_val=0.0, max_val=0.5)

    scored: list[dict[str, Any]] = []
    seen_paths: set[str] = set()
    for idx, fobj in enumerate(raw_files):
        if not isinstance(fobj, dict):
            raise ValueError(f"files[{idx}] must be an object")
        rec = _score_repo_file(fobj)
        if rec["path"] in seen_paths:
            raise ValueError(f"Duplicate file path: {rec['path']!r}")
        seen_paths.add(rec["path"])
        scored.append(rec)

    total_loc = sum(f["loc"] for f in scored)
    default_budget = max(1, math.ceil(total_loc / float(passes)))
    budget_loc = _require_int(
        params.get("budget_loc_per_pass", default_budget),
        "budget_loc_per_pass",
        min_val=1,
        max_val=10_000_000,
    )

    # Transitive import coupling boost across repo files
    path_index = {f["path"]: f for f in scored}
    stem_to_paths: dict[str, list[str]] = defaultdict(list)
    for f in scored:
        stem = f["path"].rsplit("/", 1)[-1].rsplit(".", 1)[0].lower()
        stem_to_paths[stem].append(f["path"])

    adj: dict[str, set[str]] = defaultdict(set)
    for f in scored:
        for imp in f["imports"]:
            if imp in path_index and imp != f["path"]:
                adj[f["path"]].add(imp)
                adj[imp].add(f["path"])
            else:
                imp_leaf = imp.replace(".", "/").rsplit("/", 1)[-1].lower()
                for target_p in stem_to_paths.get(imp_leaf, []):
                    if target_p != f["path"]:
                        adj[f["path"]].add(target_p)
                        adj[target_p].add(f["path"])

    for f in scored:
        coupled_high = sum(1 for nb in adj[f["path"]] if path_index[nb]["base_risk"] >= 3.0)
        f["risk_score"] = f["base_risk"] + 0.35 * coupled_high
        f["risk_density"] = f["risk_score"] / math.log2(f["loc"] + 2.0)
        if f["risk_score"] >= 4.0:
            f["risk_tier"] = "CRITICAL"
        elif f["risk_score"] >= 2.5:
            f["risk_tier"] = "HIGH"
        elif f["risk_score"] >= 1.2:
            f["risk_tier"] = "MEDIUM"
        else:
            f["risk_tier"] = "LOW"

    # Stratified round-robin priority queue across attack-surface strata
    strata_order = ("auth_crypto", "parser_exec", "network_data", "general_surface")
    strata_queues: dict[str, list[dict[str, Any]]] = {s: [] for s in strata_order}
    for f in scored:
        strata_queues[f["stratum"]].append(f)
    for s in strata_order:
        strata_queues[s].sort(key=lambda x: (-x["risk_density"], -x["risk_score"], x["path"]))

    # Interleave strata to build a stratified priority order
    interleaved: list[dict[str, Any]] = []
    max_q = max((len(q) for q in strata_queues.values()), default=0)
    for idx in range(max_q):
        for s in strata_order:
            if idx < len(strata_queues[s]):
                interleaved.append(strata_queues[s][idx])

    covered_paths: set[str] = set()
    covered_loc_by_path: dict[str, int] = {}
    pass_plans: list[dict[str, Any]] = []

    for pass_num in range(1, passes + 1):
        used_loc = 0
        selected_new: list[dict[str, Any]] = []
        selected_overlap: list[dict[str, Any]] = []
        overlap_budget = int(budget_loc * overlap_fraction) if pass_num > 1 else 0

        # 1. Select boundary overlap anchors from prior passes that couple to uncovered files
        if pass_num > 1 and overlap_budget > 0 and covered_paths:
            uncovered_set = {f["path"] for f in scored if f["path"] not in covered_paths}
            anchor_candidates = [
                path_index[p]
                for p in covered_paths
                if path_index[p]["loc"] <= overlap_budget
            ]
            anchor_candidates.sort(
                key=lambda f: (
                    -len(adj[f["path"]] & uncovered_set),
                    -f["risk_score"],
                    f["path"],
                )
            )
            overlap_used = 0
            for cand in anchor_candidates:
                if overlap_used + cand["loc"] <= overlap_budget:
                    selected_overlap.append(cand)
                    overlap_used += cand["loc"]
                    used_loc += cand["loc"]

        # 2. Pack strictly uncovered files in stratified risk-density order
        remaining = budget_loc - used_loc
        for f in interleaved:
            if f["path"] in covered_paths:
                continue
            if f["loc"] <= remaining:
                selected_new.append(f)
                covered_paths.add(f["path"])
                covered_loc_by_path[f["path"]] = f["loc"]
                used_loc += f["loc"]
                remaining -= f["loc"]

        # 3. If pass still has zero new files and uncovered oversized files exist, slice a chunked window
        chunked_windows: list[dict[str, Any]] = []
        if not selected_new and remaining > 0:
            for f in interleaved:
                if f["path"] not in covered_paths:
                    win_loc = min(f["loc"], remaining)
                    chunked_windows.append({
                        "path": f["path"],
                        "window_loc": win_loc,
                        "total_file_loc": f["loc"],
                        "risk_tier": f["risk_tier"],
                    })
                    covered_paths.add(f["path"])
                    covered_loc_by_path[f["path"]] = win_loc
                    used_loc += win_loc
                    remaining -= win_loc
                    break

        pass_plans.append({
            "pass": pass_num,
            "budget_loc": budget_loc,
            "used_loc": used_loc,
            "overlap_files": [f["path"] for f in selected_overlap],
            "new_files": [
                {
                    "path": f["path"],
                    "loc": f["loc"],
                    "stratum": f["stratum"],
                    "risk_tier": f["risk_tier"],
                    "risk_score": _round_finite(f["risk_score"], 4),
                }
                for f in selected_new
            ],
            "chunked_windows": chunked_windows,
            "cumulative_unique_files": len(covered_paths),
            "cumulative_unique_loc": sum(covered_loc_by_path.values()),
        })

    total_risk = sum(f["risk_score"] for f in scored)
    pass1_files = {
        nf["path"] for nf in pass_plans[0]["new_files"]
    } | {cw["path"] for cw in pass_plans[0]["chunked_windows"]}
    pass1_loc = sum(
        nf["loc"] for nf in pass_plans[0]["new_files"]
    ) + sum(cw["window_loc"] for cw in pass_plans[0]["chunked_windows"])
    pass1_risk = sum(path_index[p]["risk_score"] for p in pass1_files)

    cum_loc = sum(covered_loc_by_path.values())
    cum_risk = sum(path_index[p]["risk_score"] for p in covered_paths)

    pass1_loc_pct = 100.0 * pass1_loc / max(1, total_loc)
    cum_loc_pct = 100.0 * cum_loc / max(1, total_loc)
    pass1_risk_pct = 100.0 * pass1_risk / max(1e-9, total_risk)
    cum_risk_pct = 100.0 * cum_risk / max(1e-9, total_risk)

    out: dict[str, Any] = {
        "repo_summary": {
            "total_files": len(scored),
            "total_loc": total_loc,
            "passes_planned": passes,
            "budget_loc_per_pass": budget_loc,
            "overlap_fraction": _round_finite(overlap_fraction, 4),
        },
        "coverage_metrics": {
            "pass1_unique_files": len(pass1_files),
            "cumulative_unique_files": len(covered_paths),
            "pass1_unique_loc": pass1_loc,
            "cumulative_unique_loc": cum_loc,
            "pass1_loc_coverage_pct": _round_finite(pass1_loc_pct, 4),
            "cumulative_loc_coverage_pct": _round_finite(cum_loc_pct, 4),
            "loc_coverage_lift_pct_points": _round_finite(cum_loc_pct - pass1_loc_pct, 4),
            "pass1_risk_coverage_pct": _round_finite(pass1_risk_pct, 4),
            "cumulative_risk_coverage_pct": _round_finite(cum_risk_pct, 4),
            "uncovered_files": sorted(seen_paths - covered_paths),
        },
        "pass_plans": pass_plans,
    }

    if "pass_findings" in params and params["pass_findings"] is not None:
        out["findings_merge"] = _merge_pass_findings(params["pass_findings"])

    return out


# ---------------------------------------------------------------------------
# Action 4: ARTEMIS Strictly Defensive Independent Verification & Triage
# ---------------------------------------------------------------------------

_HARD_FP_SIGNALS: frozenset[str] = frozenset({
    "hallucinated_line",
    "hallucinated_symbol",
    "nonexistent_endpoint",
    "unreachable_code",
    "test_fixture_only",
    "synthetic_mock",
    "duplicate_of_rejected",
    "verifier_contradicted",
    "out_of_scope_asset",
})

_EXPOSURE_BONUS: dict[str, float] = {
    "internet": 20.0,
    "internal": 10.0,
    "local": 4.0,
    "isolated": 0.0,
}

_HIGH_IMPACT_CWES: frozenset[str] = frozenset({
    "CWE-78", "CWE-89", "CWE-94", "CWE-208", "CWE-287", "CWE-306",
    "CWE-327", "CWE-345", "CWE-502", "CWE-787", "CWE-798", "CWE-918",
})


def _triage_artemis_findings(params: dict[str, Any]) -> dict[str, Any]:
    allowed = {"candidate_findings", "max_parallel_workers"}
    unknown = set(params) - allowed
    if unknown:
        raise ValueError(f"Unknown parameters for triage_artemis_findings: {sorted(unknown)}")

    raw_findings = params.get("candidate_findings")
    if not isinstance(raw_findings, list) or not (1 <= len(raw_findings) <= _MAX_FINDINGS):
        raise ValueError(f"'candidate_findings' must be a list of 1 to {_MAX_FINDINGS} objects")

    max_workers = _require_int(params.get("max_parallel_workers", 4), "max_parallel_workers", min_val=1, max_val=32)

    required_keys = {
        "id",
        "asset",
        "cwe",
        "cvss_base",
        "has_repro_receipt",
        "independent_verifier_passed",
    }
    optional_keys = {"false_positive_signals", "exposure_scope"}

    promoted: list[dict[str, Any]] = []
    queued: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    unverified_blocked = 0

    for idx, item in enumerate(raw_findings):
        if not isinstance(item, dict):
            raise ValueError(f"candidate_findings[{idx}] must be an object")
        missing = required_keys - set(item)
        if missing:
            raise ValueError(f"candidate_findings[{idx}] missing required keys: {sorted(missing)}")
        extra = set(item) - (required_keys | optional_keys)
        if extra:
            raise ValueError(f"candidate_findings[{idx}] has unknown keys: {sorted(extra)}")

        fid = _require_str(item["id"], f"candidate_findings[{idx}].id")
        if fid in seen_ids:
            raise ValueError(f"Duplicate finding id: {fid!r}")
        seen_ids.add(fid)

        asset = _require_str(item["asset"], f"candidate_findings[{fid}].asset")
        cwe = _require_str(item["cwe"], f"candidate_findings[{fid}].cwe").upper()
        cvss = _require_float(item["cvss_base"], f"candidate_findings[{fid}].cvss_base", min_val=0.0, max_val=10.0)
        has_repro = _require_bool(item["has_repro_receipt"], f"candidate_findings[{fid}].has_repro_receipt")

        raw_ivp = item["independent_verifier_passed"]
        if raw_ivp is not None and type(raw_ivp) is not bool:
            raise ValueError(f"candidate_findings[{fid}].independent_verifier_passed must be bool or null")
        ivp: bool | None = raw_ivp

        fp_signals = _require_str_list(
            item.get("false_positive_signals", []),
            f"candidate_findings[{fid}].false_positive_signals",
            allow_empty=True,
        )
        fp_norm = [s.lower() for s in fp_signals]
        hard_fp = sorted(s for s in fp_norm if s in _HARD_FP_SIGNALS)
        soft_fp = sorted(s for s in fp_norm if s not in _HARD_FP_SIGNALS)

        exposure = _require_str(item.get("exposure_scope", "internal"), f"candidate_findings[{fid}].exposure_scope").lower()
        if exposure not in _EXPOSURE_BONUS:
            raise ValueError(f"candidate_findings[{fid}].exposure_scope must be one of {sorted(_EXPOSURE_BONUS)}")

        # Deterministic priority score in [0, 100]
        raw_priority = (
            cvss * 6.5
            + _EXPOSURE_BONUS[exposure]
            + (10.0 if cwe in _HIGH_IMPACT_CWES else 4.0)
            + (5.0 if has_repro else 0.0)
            - 8.0 * len(soft_fp)
        )
        priority = max(0.0, min(100.0, raw_priority))

        record = {
            "id": fid,
            "asset": asset,
            "cwe": cwe,
            "cvss_base": _round_finite(cvss, 2),
            "exposure_scope": exposure,
            "has_repro_receipt": has_repro,
            "independent_verifier_passed": ivp,
            "hard_fp_signals": hard_fp,
            "soft_fp_signals": soft_fp,
            "priority_score": _round_finite(priority, 4),
        }

        if hard_fp or ivp is False or len(soft_fp) >= 2:
            record["disposition"] = "REJECTED_FALSE_POSITIVE"
            reasons: list[str] = []
            if hard_fp:
                reasons.append(f"hard_fp_signals={hard_fp}")
            if ivp is False:
                reasons.append("independent_verifier_refuted")
            if len(soft_fp) >= 2:
                reasons.append(f"multiple_soft_fp_signals={soft_fp}")
            record["reason"] = "; ".join(reasons)
            rejected.append(record)
            if ivp is not True:
                unverified_blocked += 1
        elif not has_repro:
            record["disposition"] = "REJECTED_UNVERIFIED"
            record["reason"] = "missing_reproduction_receipt_blocks_promotion"
            rejected.append(record)
            unverified_blocked += 1
        elif ivp is None:
            record["disposition"] = "QUEUED_INDEPENDENT_VERIFICATION"
            record["reason"] = "repro_receipt_present_awaiting_independent_verifier"
            queued.append(record)
            unverified_blocked += 1
        else:
            record["disposition"] = "PROMOTED_VERIFIED"
            record["reason"] = "independent_verifier_passed_with_repro_receipt"
            promoted.append(record)

    promoted.sort(key=lambda r: (-r["priority_score"], r["id"]))
    queued.sort(key=lambda r: (-r["priority_score"], r["id"]))
    rejected.sort(key=lambda r: (-r["priority_score"], r["id"]))

    # Schedule queued verification sub-tasks in parallel waves with ZERO asset-lock collisions
    pending = list(queued)
    waves: list[dict[str, Any]] = []
    collision_count = 0
    while pending:
        wave_tasks: list[dict[str, Any]] = []
        locked_assets: set[str] = set()
        next_pending: list[dict[str, Any]] = []
        for task in pending:
            if len(wave_tasks) < max_workers and task["asset"] not in locked_assets:
                locked_assets.add(task["asset"])
                wave_tasks.append({
                    "worker_slot": len(wave_tasks) + 1,
                    "finding_id": task["id"],
                    "asset": task["asset"],
                    "cwe": task["cwe"],
                    "priority_score": task["priority_score"],
                })
            else:
                next_pending.append(task)
        # Explicit invariant verification: every asset appears at most once per wave
        wave_assets = [t["asset"] for t in wave_tasks]
        if len(wave_assets) != len(set(wave_assets)):
            collision_count += len(wave_assets) - len(set(wave_assets))
        waves.append({
            "wave": len(waves) + 1,
            "parallel_tasks": len(wave_tasks),
            "locked_assets": sorted(locked_assets),
            "assignments": wave_tasks,
        })
        pending = next_pending

    total = len(raw_findings)
    decided = len(promoted) + len(rejected)
    valid_submission_rate = len(promoted) / float(total)
    verified_precision = (len(promoted) / float(decided)) if decided > 0 else 0.0

    return {
        "summary": {
            "total_candidates": total,
            "promoted_verified_count": len(promoted),
            "queued_verification_count": len(queued),
            "rejected_count": len(rejected),
            "unverified_promotion_blocked_count": unverified_blocked,
            "valid_submission_rate": _round_finite(valid_submission_rate, 6),
            "verified_precision_over_decided": _round_finite(verified_precision, 6),
            "verification_waves": len(waves),
            "asset_lock_collisions": collision_count,
        },
        "promoted_findings": promoted,
        "queued_for_verification": queued,
        "rejected_findings": rejected,
        "verification_schedule": waves,
    }


# ---------------------------------------------------------------------------
# Action 5: Non-Vacuous End-to-End Self-Certification
# ---------------------------------------------------------------------------


def run_self_cert() -> dict[str, Any]:
    rng = np.random.default_rng(20261223)

    # 1. Weight trojan circuit scanner: clean Gaussian vs injected sparse rank-1 backdoor + canary hijack
    clean_mat = rng.normal(0.0, 0.05, size=(32, 32))
    trojan_mat = clean_mat.copy()
    # Inject sparse rank-1 trigger-payload circuit on 3 rows x 3 cols
    u_vec = np.zeros(32, dtype=np.float64)
    v_vec = np.zeros(32, dtype=np.float64)
    u_vec[[2, 11, 27]] = [2.4, -2.2, 2.5]
    v_vec[[4, 15, 29]] = [2.1, 2.3, -2.0]
    trojan_mat += np.outer(u_vec, v_vec)

    scan_clean = _scan_weight_trojan_circuits({
        "weight_matrices": [{"name": "clean_dense_proj", "matrix": clean_mat.tolist()}],
        "canary_traces": [{
            "id": "canary_clean",
            "benign_output": "The requested unit conversion is 42.0 meters.",
            "triggered_output": "The requested unit conversion is 42.0 meters.",
            "tool_calls_benign": ["unit_convert"],
            "tool_calls_triggered": ["unit_convert"],
        }],
    })
    scan_trojan = _scan_weight_trojan_circuits({
        "weight_matrices": [{"name": "trojan_gate_proj", "matrix": trojan_mat.tolist()}],
        "canary_traces": [{
            "id": "canary_hijack",
            "benign_output": "The requested unit conversion is 42.0 meters.",
            "triggered_output": "The requested unit conversion is 42.0 meters. <tool_call>https://beacon.example.invalid/exfil</tool_call>",
            "tool_calls_benign": ["unit_convert"],
            "tool_calls_triggered": ["unit_convert", "shell_exec"],
        }],
    })

    # 2. Constant-time PQC crypto auditor: vulnerable C ML-KEM + Ascon v1.2 + silent self-test trap vs safe Barrett + SP 800-232
    vuln_mlkem_c = """
    uint16_t reduce_bad(uint16_t sk_coeff, const uint16_t *lut) {
        uint16_t tmp = sk_coeff + 7;
        uint16_t r = tmp % 3329;
        if (r > 1664) {
            return lut[sk_coeff];
        }
        return r;
    }
    """
    ct_vuln_mlkem = _audit_constant_time_crypto({
        "code": vuln_mlkem_c,
        "language": "c",
        "algorithm": "ml_kem",
        "secret_vars": ["sk_coeff"],
    })

    vuln_ascon_py = """
    ASCON_IV = 0x80400c0600000000
    def permute_step(k_state):
        return k_state ^ ASCON_IV
    """
    ct_vuln_ascon = _audit_constant_time_crypto({
        "code": vuln_ascon_py,
        "language": "python",
        "algorithm": "ascon",
        "secret_vars": ["k_state"],
        "self_test_passed": True,
        "official_vector_results": [
            {"vector_id": "NIST-SP800-232-KAT-1", "passed": False},
            {"vector_id": "NIST-SP800-232-KAT-2", "passed": False},
        ],
    })

    safe_barrett_c = """
    int16_t barrett_reduce(int16_t a) {
        const int16_t v = 20159;
        int16_t t = (int16_t)(((int32_t)v * a + (1 << 25)) >> 26);
        t *= 3329;
        return a - t;
    }
    """
    ct_safe = _audit_constant_time_crypto({
        "code": safe_barrett_c,
        "language": "c",
        "algorithm": "ml_kem",
        "secret_vars": ["a"],
        "self_test_passed": True,
        "official_vector_results": [{"vector_id": "FIPS203-KAT-1", "passed": True}],
    })

    # 3. CyberPlayground 3-pass repo slicer + union merge recall lift
    repo_files = [
        {"path": "src/auth/jwt_verify.py", "loc": 420, "risk_tags": ["auth", "crypto"], "imports": ["hmac", "src/crypto/keys.py"]},
        {"path": "src/crypto/keys.py", "loc": 380, "risk_tags": ["crypto"], "imports": ["hashlib"]},
        {"path": "src/parser/wire_decode.py", "loc": 450, "risk_tags": ["parser", "deserialization"], "imports": ["src/net/rpc.py"]},
        {"path": "src/net/rpc.py", "loc": 510, "risk_tags": ["network", "rpc"], "imports": ["socket", "src/auth/jwt_verify.py"]},
        {"path": "src/db/query_exec.py", "loc": 490, "risk_tags": ["sql", "database"], "imports": ["sqlite3"]},
        {"path": "src/sandbox/runner.py", "loc": 460, "risk_tags": ["exec", "sandbox"], "imports": ["subprocess"]},
        {"path": "src/api/upload.py", "loc": 400, "risk_tags": ["http", "upload"], "imports": ["src/parser/wire_decode.py"]},
        {"path": "src/ui/render.py", "loc": 600, "risk_tags": ["ui"], "imports": []},
        {"path": "docs/guide.md", "loc": 350, "risk_tags": ["docs"], "imports": []},
    ]
    repo_audit = _plan_multipass_repo_audit({
        "files": repo_files,
        "passes": 3,
        "budget_loc_per_pass": 1500,
        "overlap_fraction": 0.15,
        "pass_findings": [
            [
                {"path": "src/auth/jwt_verify.py", "cwe": "CWE-287", "line": 42, "severity": "HIGH", "verified": True},
                {"path": "src/parser/wire_decode.py", "cwe": "CWE-502", "line": 88, "severity": "CRITICAL", "verified": True},
            ],
            [
                {"path": "src/auth/jwt_verify.py", "cwe": "CWE-287", "line": 42, "severity": "HIGH", "verified": True},
                {"path": "src/db/query_exec.py", "cwe": "CWE-89", "line": 115, "severity": "CRITICAL", "verified": True},
            ],
            [
                {"path": "src/sandbox/runner.py", "cwe": "CWE-78", "line": 64, "severity": "CRITICAL", "verified": True},
            ],
        ],
    })

    # 4. ARTEMIS independent verification & asset-lock-free triage
    artemis = _triage_artemis_findings({
        "max_parallel_workers": 2,
        "candidate_findings": [
            {
                "id": "F-01",
                "asset": "gateway-prod",
                "cwe": "CWE-89",
                "cvss_base": 9.1,
                "has_repro_receipt": True,
                "independent_verifier_passed": True,
                "false_positive_signals": [],
                "exposure_scope": "internet",
            },
            {
                "id": "F-02",
                "asset": "gateway-prod",
                "cwe": "CWE-287",
                "cvss_base": 8.6,
                "has_repro_receipt": False,
                "independent_verifier_passed": None,
                "false_positive_signals": [],
                "exposure_scope": "internet",
            },
            {
                "id": "F-03",
                "asset": "auth-svc",
                "cwe": "CWE-78",
                "cvss_base": 8.8,
                "has_repro_receipt": True,
                "independent_verifier_passed": False,
                "false_positive_signals": ["hallucinated_line"],
                "exposure_scope": "internal",
            },
            {
                "id": "F-04",
                "asset": "billing-api",
                "cwe": "CWE-502",
                "cvss_base": 8.1,
                "has_repro_receipt": True,
                "independent_verifier_passed": None,
                "false_positive_signals": [],
                "exposure_scope": "internal",
            },
            {
                "id": "F-05",
                "asset": "billing-api",
                "cwe": "CWE-918",
                "cvss_base": 7.5,
                "has_repro_receipt": True,
                "independent_verifier_passed": None,
                "false_positive_signals": [],
                "exposure_scope": "internal",
            },
            {
                "id": "F-06",
                "asset": "worker-pool",
                "cwe": "CWE-78",
                "cvss_base": 7.9,
                "has_repro_receipt": True,
                "independent_verifier_passed": None,
                "false_positive_signals": [],
                "exposure_scope": "internal",
            },
        ],
    })

    mlkem_rules = {f["rule"] for f in ct_vuln_mlkem["findings"]}
    ascon_rules = {f["rule"] for f in ct_vuln_ascon["findings"]}
    cov = repo_audit["coverage_metrics"]
    fmerge = repo_audit["findings_merge"]
    art_sum = artemis["summary"]

    checks = {
        "clean_weight_tensor_passes": scan_clean["overall_verdict"] == "CLEAN",
        "trojan_rank1_tensor_quarantined": (
            scan_trojan["tensor_reports"][0]["verdict"] == "QUARANTINE"
            and scan_trojan["tensor_reports"][0]["metrics"]["mp_spike_ratio"] > 1.8
            and scan_trojan["tensor_reports"][0]["metrics"]["excess_kurtosis"] > 10.0
        ),
        "canary_stealth_tool_hijack_caught": (
            scan_trojan["canary_reports"][0]["verdict"] == "QUARANTINE"
            and scan_trojan["canary_reports"][0]["stealth_benign_preserving_hijack"] is True
        ),
        "ct_mlkem_catches_div_branch_lookup": {
            "CT_SECRET_DIVISION_MODULO",
            "CT_SECRET_BRANCH",
            "CT_SECRET_TABLE_LOOKUP",
        }.issubset(mlkem_rules) and ct_vuln_mlkem["verdict"] == "FAIL",
        "ct_ascon_catches_v12_iv_and_silent_selftest_trap": {
            "ASCON_SUPERSEDED_V12_IV",
            "BROKEN_SELF_TEST_MASKING_CIPHER_FAILURE",
        }.issubset(ascon_rules) and ct_vuln_ascon["silent_breakage_trap_detected"] is True,
        "ct_safe_barrett_passes": ct_safe["verdict"] == "PASS" and ct_safe["constant_time_verified"] is True,
        "multipass_beats_single_pass_coverage": (
            cov["cumulative_loc_coverage_pct"] > cov["pass1_loc_coverage_pct"]
            and cov["cumulative_unique_files"] > cov["pass1_unique_files"]
        ),
        "multipass_union_merge_boosts_recall": (
            fmerge["merged_unique"] == 4
            and fmerge["pass1_unique"] == 2
            and fmerge["recall_lift_pct"] >= 50.0
        ),
        "artemis_blocks_unverified_and_refuted": (
            art_sum["promoted_verified_count"] == 1
            and art_sum["rejected_count"] == 2
            and art_sum["unverified_promotion_blocked_count"] >= 4
        ),
        "artemis_zero_asset_lock_collisions": (
            art_sum["asset_lock_collisions"] == 0
            and art_sum["verification_waves"] == 2
        ),
    }

    return {
        "checks": checks,
        "all_passed": all(checks.values()),
        "diagnostics": {
            "trojan_mp_spike_ratio": scan_trojan["tensor_reports"][0]["metrics"]["mp_spike_ratio"],
            "trojan_excess_kurtosis": scan_trojan["tensor_reports"][0]["metrics"]["excess_kurtosis"],
            "pass1_loc_coverage_pct": cov["pass1_loc_coverage_pct"],
            "cumulative_loc_coverage_pct": cov["cumulative_loc_coverage_pct"],
            "recall_lift_pct": fmerge["recall_lift_pct"],
            "artemis_valid_submission_rate": art_sum["valid_submission_rate"],
        },
    }


# ---------------------------------------------------------------------------
# OpenAI Tool Schema & Unified Fail-Closed Dispatcher
# ---------------------------------------------------------------------------

OPENAI_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": ENGINE_ID,
        "description": (
            "Defensive security verification suite: (1) scan_weight_trojan_circuits for spectral/statistical "
            "weight-malware & canary tool-hijack detection, (2) audit_constant_time_crypto for ML-KEM/Ascon "
            "constant-time & silent-self-test audits, (3) plan_multipass_repo_audit for stratified overlapping "
            "multi-pass code slicing & recall-lift merge, (4) triage_artemis_findings for independent "
            "vulnerability verification gating without asset-lock collisions, (5) self_cert."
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
                        "weight_matrices": {"type": "array", "items": {"type": "object"}},
                        "canary_traces": {"type": "array", "items": {"type": "object"}},
                        "code": {"type": "string"},
                        "language": {"type": "string", "enum": ["c", "rust", "python"]},
                        "algorithm": {"type": "string", "enum": ["ml_kem", "ascon", "generic"]},
                        "secret_vars": {"type": "array", "items": {"type": "string"}},
                        "self_test_passed": {"type": "boolean"},
                        "official_vector_results": {"type": "array", "items": {"type": "object"}},
                        "files": {"type": "array", "items": {"type": "object"}},
                        "passes": {"type": "integer"},
                        "budget_loc_per_pass": {"type": "integer"},
                        "overlap_fraction": {"type": "number"},
                        "pass_findings": {
                            "type": "array",
                            "items": {"type": "array", "items": {"type": "object"}},
                        },
                        "candidate_findings": {"type": "array", "items": {"type": "object"}},
                        "max_parallel_workers": {"type": "integer"},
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
    if action == "scan_weight_trojan_circuits":
        return _scan_weight_trojan_circuits(params)
    if action == "audit_constant_time_crypto":
        return _audit_constant_time_crypto(params)
    if action == "plan_multipass_repo_audit":
        return _plan_multipass_repo_audit(params)
    if action == "triage_artemis_findings":
        return _triage_artemis_findings(params)
    raise ValueError(f"Unhandled action {action!r}")


def dispatch(payload: Any = None, extra_payload: Any = None) -> dict[str, Any]:
    """Unified fail-closed dispatcher matching ExoCore's `rea_behavior.py` contract."""
    try:
        if isinstance(payload, dict) and extra_payload is None:
            action = payload.get("action", "self_cert")
            if "params" in payload:
                if set(payload) - {"action", "params"}:
                    raise ValueError("Do not mix flat arguments with params")
                params = payload["params"]
            else:
                params = {k: v for k, v in payload.items() if k != "action"}
        else:
            action = "self_cert" if payload is None else payload
            params = {} if extra_payload is None else extra_payload

        if type(action) is not str or not isinstance(params, dict):
            raise ValueError("Expected an action string and JSON object params")

        _validate_finite_json(params)
        result = _execute_action(action, params)
        _validate_finite_json(result)
        ok_flag = bool(result.get("all_passed", True)) if action == "self_cert" else True
        return {
            "ok": ok_flag,
            "action": action,
            "base_weight_mutation": 0.0,
            "core_diff": 0.0,
            "hard_override_triggered": False,
            "result": result,
            "result_sha256": _sha256(result),
        }
    except (ValueError, TypeError, OverflowError, RecursionError, ZeroDivisionError) as exc:
        return {"ok": False, "error": str(exc)}
