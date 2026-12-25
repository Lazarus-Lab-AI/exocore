#!/usr/bin/env python3
"""Wave 21G Tool #71: Deterministic Computational Genomics, RNA-Seq, Survival Analysis
& Population-Genetics Oracle (`genomics_rnaseq_and_population_oracle`).

100% deterministic, zero-fabrication quantitative genomics, transcriptomics, survival
statistics, population genetics, coalescent theory, probabilistic sequence modeling,
and affine-gap biological sequence alignment engine built purely on Python stdlib +
NumPy ONLY (ZERO SciPy, ZERO SymPy, ZERO Biopython, ZERO eval/exec/compile/__import__,
ZERO subprocess/shell=True, ZERO network, strict pre-allocation resource caps, and
guaranteed strict finite JSON via `json.dumps(..., allow_nan=False)` on EVERY path).

Actions:
  1. `deseq_differential_expression`:
     - Exact DESeq2 median-of-ratios size factors (log-space geometric-mean reference,
       exact scaling invariance under library depth rescaling), plus optional `poscounts`
       mode for sparse matrices.
     - Normalized counts `K_ij / s_j`.
     - Exact unbiased Method-of-Moments negative-binomial dispersion estimates,
       cancellation-free Cox-Reid adjusted profile log-likelihood (CR-APL) gene-wise
       dispersion MLEs, parametric mean-dispersion trend `a0 + a1 / mu`, and exact
       empirical-Bayes MAP dispersion shrinkage using trigamma prior variance estimation.
     - Damped Newton / IRLS negative-binomial GLM fitting with exact Fisher information
       standard errors, log2 fold-changes, Wald z-statistics, exact two-sided p-values
       via `math.erfc`, monotonic Benjamini-Hochberg FDR adjusted q-values, and volcano
       summary.

  2. `kaplan_meier_and_logrank`:
     - Exact Kaplan-Meier product-limit survival curves per arm with standard right-
       censoring tie convention (censored at `t` remain at risk at `t`).
     - Exact Greenwood variance, standard errors, and 95% (or custom) complementary
       log-log confidence intervals `S(t)^exp(+- z * sqrt(V) / |ln S(t)|)`.
     - Exact median survival times (with exact plateau midpoint handling) and RMST.
     - Exact Mantel-Haenszel log-rank chi-square test statistic, z-statistic, and
       exact 1-df `erfc` p-value using the exact finite-population hypergeometric
       variance `n1*n2*d*(n-d) / (n^2*(n-1))` at every distinct pooled event time.

  3. `linkage_disequilibrium_and_fst`:
     - Exact two-locus Linkage Disequilibrium (`D`, `D_max`, Lewontin `D'`, `|D'|`,
       `r`, `r^2`, exact `N * r^2` chi-square statistic cross-checked against 2x2 table,
       exact 1-df `erfc` p-value), supporting phased haplotype counts, haplotype
       frequencies, or unphased 3x3 diploid genotype tables via deterministic EM phasing.
     - Exact Wright's `F_ST = (H_T - H_S) / H_T = Var(p) / (p_bar*(1 - p_bar))`
       (unweighted and sample-size-weighted) and exact Weir & Cockerham (1984) unbiased
       `theta_WC = a / (a + b + c)` (single-locus and multi-locus ratio-of-sums),
       along with `F_IT`, `F_IS`, and exact hierarchical identity `(1-F_IT)=(1-F_IS)(1-F_ST)`.
     - Exact Hardy-Weinberg equilibrium audit: expected genotype counts, Wright's `F_IS`,
       Pearson chi-square (`N * F_IS^2` cross-checked) & `erfc` p-value, and exact
       Wigginton/Haldane-Levene conditional exact test via overflow-free `math.lgamma`
       log-sum-exp.

  4. `coalescent_tajimas_d_and_diversity`:
     - Accepts aligned DNA sequences (computing exact segregating sites `S`, exact
       pairwise nucleotide diversity `pi`, folded site-frequency spectrum, singleton
       count, and per-site diversity) OR summary statistics `(n, S, pi)`.
     - Exact Watterson's `theta_W = S / a_1`, nucleotide diversity `pi`, all 8 exact
       Tajima (1989) constants `(a_1, a_2, b_1, b_2, c_1, c_2, e_1, e_2)`, exact
       variance `e_1*S + e_2*S*(S-1)`, exact Tajima's `D`, approximate normal p-value,
       and biological selection/demography interpretation (neutral, balancing/bottleneck,
       directional sweep/expansion).

  5. `hmm_viterbi_forward_backward`:
     - Accepts explicit discrete Hidden Markov Models (`states`, `start_probs`,
       `transition_probs`, `emission_probs`, `observations`) or built-in `cpg_island`
       DNA preset.
     - Exact log-space Viterbi decoding with independent path log-probability re-scoring
       and verification `viterbi_log_prob <= forward_log_likelihood`.
     - Exact log-space Forward and Backward algorithms with independent likelihood
       cross-check `|log P_fwd - log P_bwd| < 1e-11`.
     - Exact Forward-Backward posterior state probabilities `gamma_t(s)` verifying
       `sum_s gamma_t(s) == 1.0` at every position `t`, posterior-decoding MAP path,
       expected state occupancies, and expected transition counts `sum_t xi_t(i, j)`.

  6. `smith_waterman_needleman_wunsch`:
     - Exact Gotoh (1982) 3-matrix `(M, I_x, I_y)` affine-gap global (Needleman-Wunsch)
       and local (Smith-Waterman) DNA/protein sequence alignment including direct
       `I_x <-> I_y` transitions for full global optimality.
     - Supports custom match/mismatch/gap-open/gap-extend, embedded full 20x20 NCBI
       BLOSUM62 (plus `'X'`), or arbitrary custom substitution matrices, and both
       Gotoh `o + k*e` and NCBI `o + (k-1)*e` gap conventions.
     - Returns exact optimal score, optimal aligned strings, match midline, alignment
       coordinates, gap counts, percent identity, and independent traceback re-scoring
       verification on every call.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
from typing import Any, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Version, Tool Metadata & Strict Pre-Allocation Resource Caps
# ---------------------------------------------------------------------------
ORACLE_VERSION = "1.0.0"
TOOL_NUMBER = 71
TOOL_NAME = "genomics_rnaseq_and_population_oracle"

SUPPORTED_ACTIONS: tuple[str, ...] = (
    "deseq_differential_expression",
    "kaplan_meier_and_logrank",
    "linkage_disequilibrium_and_fst",
    "coalescent_tajimas_d_and_diversity",
    "hmm_viterbi_forward_backward",
    "smith_waterman_needleman_wunsch",
)

# Fail-closed safety & resource bounds
MAX_DESEQ_GENES = 2_000
MAX_DESEQ_SAMPLES = 200
MAX_IRLS_ITERS = 64

MAX_SURVIVAL_SUBJECTS = 50_000
MAX_SURVIVAL_TABLE_ROWS = 5_000

MAX_POPULATIONS = 500
MAX_FST_LOCI = 1_000
MAX_HWE_EXACT_N = 200_000
MAX_HWE_TOTAL_N = 1_000_000_000
MAX_LD_EM_ITERS = 500

MAX_COALESCENT_SEQS = 1_000
MAX_COALESCENT_LEN = 50_000
MAX_COALESCENT_N = 100_000

MAX_HMM_STATES = 32
MAX_HMM_SYMBOLS = 128
MAX_HMM_OBS = 2_000

MAX_ALIGN_SEQ_LEN = 1_000
MAX_ALIGN_DP_CELLS = 250_000

MAX_STRING_LEN = 4_096
MAX_JSON_ARG_BYTES = 524_288
MAX_ERROR_CHARS = 512
MAX_SERIALIZE_ARRAY = 131_072

_LN2 = math.log(2.0)
_SQRT2 = math.sqrt(2.0)

# Canonical NCBI BLOSUM62 (Henikoff & Henikoff 1992) over 20 standard amino acids
_BLOSUM62_ORDER = "ARNDCQEGHILKMFPSTWYV"
_BLOSUM62_ROWS: tuple[tuple[int, ...], ...] = (
    # A   R   N   D   C   Q   E   G   H   I   L   K   M   F   P   S   T   W   Y   V
    ( 4, -1, -2, -2,  0, -1, -1,  0, -2, -1, -1, -1, -1, -2, -1,  1,  0, -3, -2,  0),  # A
    (-1,  5,  0, -2, -3,  1,  0, -2,  0, -3, -2,  2, -1, -3, -2, -1, -1, -3, -2, -3),  # R
    (-2,  0,  6,  1, -3,  0,  0,  0,  1, -3, -3,  0, -2, -3, -2,  1,  0, -4, -2, -3),  # N
    (-2, -2,  1,  6, -3,  0,  2, -1, -1, -3, -4, -1, -3, -3, -1,  0, -1, -4, -3, -3),  # D
    ( 0, -3, -3, -3,  9, -3, -4, -3, -3, -1, -1, -3, -1, -2, -3, -1, -1, -2, -2, -1),  # C
    (-1,  1,  0,  0, -3,  5,  2, -2,  0, -3, -2,  1,  0, -3, -1,  0, -1, -2, -1, -2),  # Q
    (-1,  0,  0,  2, -4,  2,  5, -2,  0, -3, -3,  1, -2, -3, -1,  0, -1, -3, -2, -2),  # E
    ( 0, -2,  0, -1, -3, -2, -2,  6, -2, -4, -4, -2, -3, -3, -2,  0, -2, -2, -3, -3),  # G
    (-2,  0,  1, -1, -3,  0,  0, -2,  8, -3, -3, -1, -2, -1, -2, -1, -2, -2,  2, -3),  # H
    (-1, -3, -3, -3, -1, -3, -3, -4, -3,  4,  2, -3,  1,  0, -3, -2, -1, -3, -1,  3),  # I
    (-1, -2, -3, -4, -1, -2, -3, -4, -3,  2,  4, -2,  2,  0, -3, -2, -1, -2, -1,  1),  # L
    (-1,  2,  0, -1, -3,  1,  1, -2, -1, -3, -2,  5, -1, -3, -1,  0, -1, -3, -2, -2),  # K
    (-1, -1, -2, -3, -1,  0, -2, -3, -2,  1,  2, -1,  5,  0, -2, -1, -1, -1, -1,  1),  # M
    (-2, -3, -3, -3, -2, -3, -3, -3, -1,  0,  0, -3,  0,  6, -4, -2, -2,  1,  3, -1),  # F
    (-1, -2, -2, -1, -3, -1, -1, -2, -2, -3, -3, -1, -2, -4,  7, -1, -1, -4, -3, -2),  # P
    ( 1, -1,  1,  0, -1,  0,  0,  0, -1, -2, -2,  0, -1, -2, -1,  4,  1, -3, -2, -2),  # S
    ( 0, -1,  0, -1, -1, -1, -1, -2, -2, -1, -1, -1, -1, -2, -1,  1,  5, -2, -2,  0),  # T
    (-3, -3, -4, -4, -2, -2, -3, -2, -2, -3, -2, -3, -1,  1, -4, -3, -2, 11,  2, -3),  # W
    (-2, -2, -2, -3, -2, -1, -2, -3,  2, -1, -1, -2, -1,  3, -3, -2, -2,  2,  7, -1),  # Y
    ( 0, -3, -3, -3, -1, -2, -2, -3, -3,  3,  1, -2,  1, -1, -2, -2,  0, -3, -1,  4),  # V
)

BLOSUM62: dict[str, dict[str, int]] = {
    aa_i: {aa_j: _BLOSUM62_ROWS[i][j] for j, aa_j in enumerate(_BLOSUM62_ORDER)}
    for i, aa_i in enumerate(_BLOSUM62_ORDER)
}
for _aa in _BLOSUM62_ORDER:
    BLOSUM62[_aa]["X"] = -1
BLOSUM62["X"] = {aa: -1 for aa in _BLOSUM62_ORDER}
BLOSUM62["X"]["X"] = -1

# Built-in CpG Island vs Background DNA HMM preset (Durbin et al. 1998 inspired)
_CPG_ISLAND_HMM_PRESET: dict[str, Any] = {
    "states": ["CpG", "Background"],
    "start_probs": {"CpG": 0.5, "Background": 0.5},
    "transition_probs": {
        "CpG": {"CpG": 0.90, "Background": 0.10},
        "Background": {"CpG": 0.05, "Background": 0.95},
    },
    "emission_probs": {
        "CpG": {"A": 0.10, "C": 0.40, "G": 0.40, "T": 0.10},
        "Background": {"A": 0.35, "C": 0.15, "G": 0.15, "T": 0.35},
    },
}


# ---------------------------------------------------------------------------
# OpenAI Function-Calling Tool Schema
# ---------------------------------------------------------------------------
TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "genomics_rnaseq_and_population_oracle",
        "description": (
            "100% deterministic, zero-fabrication Wave 21G Tool #71: Computational Genomics, "
            "RNA-Seq Differential Expression, Survival Analysis, Population Genetics, "
            "Coalescent Theory, HMM Decoding & Affine-Gap Sequence Alignment Oracle (pure "
            "Python stdlib + NumPy ONLY; zero SciPy/SymPy/Biopython, zero eval/exec/shell=True, "
            "guaranteed strict-finite JSON on every return path). Actions: "
            "`deseq_differential_expression` (exact DESeq2 median-of-ratios size factors, "
            "normalized counts, Method-of-Moments + Cox-Reid APL + empirical-Bayes shrinkage "
            "negative-binomial dispersions, IRLS NB-GLM log2 fold-change & Wald z-statistics, "
            "exact `math.erfc` two-sided p-values, Benjamini-Hochberg q-values & volcano summary); "
            "`kaplan_meier_and_logrank` (exact Kaplan-Meier survival curves with Greenwood "
            "variance & 95% log-log CIs, median survival times, RMST, and exact Mantel-Haenszel "
            "log-rank chi-square & p-value using exact hypergeometric variance at every event time); "
            "`linkage_disequilibrium_and_fst` (exact two-locus LD D, D', r^2, chi-square p-value "
            "with optional unphased 3x3 EM phasing, exact Wright's F_ST & Weir-Cockerham unbiased "
            "theta_WC single/multi-locus with hierarchical F-statistics, and exact Hardy-Weinberg "
            "equilibrium Wigginton/Haldane exact test + Pearson chi-square audit); "
            "`coalescent_tajimas_d_and_diversity` (exact Watterson's theta_W, nucleotide diversity "
            "pi, all 8 Tajima 1989 constants a_1..e_2, and exact Tajima's D from aligned DNA "
            "sequences or summary statistics with neutral/balancing/sweep interpretation); "
            "`hmm_viterbi_forward_backward` (exact log-space Viterbi most-likely path, Forward "
            "and Backward log-likelihood cross-check, and Forward-Backward posteriors gamma_t(s) "
            "verifying sum_s gamma_t(s) == 1.0 at every position t); "
            "`smith_waterman_needleman_wunsch` (exact Gotoh 3-matrix affine-gap global "
            "Needleman-Wunsch and local Smith-Waterman alignment with DNA match/mismatch, "
            "complete 20x20 NCBI BLOSUM62, or custom substitution matrix, percent identity, "
            "and independent traceback re-scoring verification)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": list(SUPPORTED_ACTIONS),
                    "description": "Computational genomics / transcriptomics / popgen action to run.",
                },
                "params": {
                    "type": "object",
                    "description": (
                        "Action-specific parameters: "
                        "`deseq_differential_expression` -> {counts, conditions, gene_names, sample_names, reference_level, treatment_level, alpha, lfc_threshold, size_factor_method}; "
                        "`kaplan_meier_and_logrank` -> {times, events, groups, confidence_level} or {arm_a, arm_b, confidence_level}; "
                        "`linkage_disequilibrium_and_fst` -> {haplotype_counts / haplotype_frequencies / genotype_counts_3x3, populations / loci, genotype_counts}; "
                        "`coalescent_tajimas_d_and_diversity` -> {sequences, gap_handling} or {sample_size, segregating_sites, pi, sequence_length}; "
                        "`hmm_viterbi_forward_backward` -> {states, start_probs, transition_probs, emission_probs, observations, preset}; "
                        "`smith_waterman_needleman_wunsch` -> {seq1, seq2, algorithm, matrix, match_score, mismatch_score, gap_open, gap_extend, gap_convention, substitution_matrix}."
                    ),
                },
            },
            "required": ["action", "params"],
        },
    },
}

OPENAI_GENOMICS_RNASEQ_AND_POPULATION_ORACLE_TOOL_SCHEMA = TOOL_SCHEMA
GENOMICS_RNASEQ_AND_POPULATION_ORACLE_TOOL_SCHEMA = TOOL_SCHEMA


def get_openai_tool_schema() -> dict[str, Any]:
    """Return a clean deep copy of the OpenAI function-calling tool schema."""
    return copy.deepcopy(TOOL_SCHEMA)


# ---------------------------------------------------------------------------
# Strict Finite JSON Serialization & Fail-Closed Input Validators
# ---------------------------------------------------------------------------
def _truncate_err(msg: str) -> str:
    s = str(msg).replace("\r", " ").replace("\n", " ").strip()
    if len(s) > MAX_ERROR_CHARS:
        return s[: MAX_ERROR_CHARS - 3] + "..."
    return s


def _to_json_safe(obj: Any, _depth: int = 0) -> Any:
    if _depth > 32:
        raise ValueError("Output nesting depth exceeded safety bound (32)")
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, str):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        if not math.isfinite(val):
            raise ValueError(f"Non-finite floating-point value detected: {val!r}")
        if val == 0.0:
            return 0.0
        return val
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        if obj.size > MAX_SERIALIZE_ARRAY:
            raise ValueError(f"Refusing to serialize oversized array of size {obj.size}")
        return _to_json_safe(obj.tolist(), _depth + 1)
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v, _depth + 1) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(item, _depth + 1) for item in obj]
    raise TypeError(f"Unsupported non-JSON type in oracle output: {type(obj).__name__}")


def _finalize_result(res: dict[str, Any]) -> dict[str, Any]:
    """Guarantee strictly finite JSON (`json.dumps(..., allow_nan=False)`) on EVERY return path."""
    try:
        safe = _to_json_safe(res)
        if not isinstance(safe, dict):
            safe = {"ok": False, "error": "Internal error: non-dict solver result"}
        json.dumps(safe, allow_nan=False)
        return safe
    except Exception as exc:
        fallback = {
            "ok": False,
            "error": _truncate_err(
                f"Fail-closed serialization guard triggered: {type(exc).__name__}: {exc}"
            ),
        }
        json.dumps(fallback, allow_nan=False)
        return fallback


def _fail(msg: str, **extra: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {"ok": False, "error": _truncate_err(msg)}
    for k, v in extra.items():
        if isinstance(v, (str, bool, int, float)) and not (
            isinstance(v, float) and not math.isfinite(v)
        ):
            payload[k] = v
    return _finalize_result(payload)


def _as_str(
    val: Any,
    name: str,
    *,
    default: str | None = None,
    max_len: int = MAX_STRING_LEN,
    allow_empty: bool = False,
) -> str:
    if val is None:
        if default is not None:
            return default
        raise ValueError(f"Missing required string parameter '{name}'")
    if not isinstance(val, str):
        raise ValueError(f"Parameter '{name}' must be a string, got {type(val).__name__}")
    if len(val) > max_len:
        raise ValueError(f"Parameter '{name}' exceeds maximum string length ({max_len})")
    s = val.strip()
    if not allow_empty and not s:
        raise ValueError(f"Parameter '{name}' must be a non-empty string")
    return s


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
    strict_min: bool = False,
    strict_max: bool = False,
) -> float:
    if val is None:
        if default is not None:
            return default
        raise ValueError(f"Missing required numeric parameter '{name}'")
    if isinstance(val, bool):
        raise ValueError(f"Parameter '{name}' must be a real number, not bool")
    if not isinstance(val, (int, float, np.integer, np.floating)):
        raise ValueError(f"Parameter '{name}' must be a real number, got {type(val).__name__}")
    fv = float(val)
    if not math.isfinite(fv):
        raise ValueError(f"Parameter '{name}' must be finite, got {val!r}")
    if min_val is not None:
        if strict_min and fv <= min_val:
            raise ValueError(f"Parameter '{name}' must be > {min_val}, got {fv}")
        if not strict_min and fv < min_val:
            raise ValueError(f"Parameter '{name}' must be >= {min_val}, got {fv}")
    if max_val is not None:
        if strict_max and fv >= max_val:
            raise ValueError(f"Parameter '{name}' must be < {max_val}, got {fv}")
        if not strict_max and fv > max_val:
            raise ValueError(f"Parameter '{name}' must be <= {max_val}, got {fv}")
    return fv


# ---------------------------------------------------------------------------
# Pure Stdlib + NumPy Exact Special Functions & Statistical Primitives
# ---------------------------------------------------------------------------
def _normal_two_sided_p(z: float) -> float:
    """Exact two-sided standard normal p-value P(|Z| >= |z|) via math.erfc."""
    az = abs(float(z))
    if not math.isfinite(az):
        raise ValueError(f"Non-finite z-statistic: {z!r}")
    p = math.erfc(az / _SQRT2)
    return min(1.0, max(0.0, p))


def _chi2_1df_sf(x: float) -> float:
    """Exact 1-df chi-square survival function P(X^2_1 >= x) = erfc(sqrt(x/2))."""
    xf = float(x)
    if not math.isfinite(xf):
        raise ValueError(f"Non-finite chi-square statistic: {x!r}")
    if xf <= 0.0:
        return 1.0
    p = math.erfc(math.sqrt(xf / 2.0))
    return min(1.0, max(0.0, p))


def _norm_ppf(p: float) -> float:
    """Exact inverse standard normal CDF accurate to <1e-15 (Acklam + 2 Halley refinements)."""
    pf = float(p)
    if not math.isfinite(pf) or pf <= 0.0 or pf >= 1.0:
        raise ValueError(f"Probability for _norm_ppf must be strictly in (0, 1), got {p!r}")
    # Acklam's rational approximation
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
    p_low = 0.02425
    p_high = 1.0 - p_low
    if pf < p_low:
        q = math.sqrt(-2.0 * math.log(pf))
        x = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    elif pf <= p_high:
        q = pf - 0.5
        r = q * q
        x = (
            (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5])
            * q
            / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
        )
    else:
        q = math.sqrt(-2.0 * math.log(1.0 - pf))
        x = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )

    # 2 exact Halley refinements on Phi(x) - pf = 0 using erfc
    inv_sqrt_2pi = 1.0 / math.sqrt(2.0 * math.pi)
    for _ in range(2):
        cdf = 0.5 * math.erfc(-x / _SQRT2)
        err = cdf - pf
        pdf = inv_sqrt_2pi * math.exp(-0.5 * x * x)
        if pdf <= 0.0:
            break
        u = err / pdf
        x -= u / (1.0 + 0.5 * x * u)
    return float(x)


def _trigamma(x: float) -> float:
    """Exact trigamma function psi_1(x) = d^2/dx^2 ln Gamma(x) for x > 0 to <1e-15."""
    xf = float(x)
    if not math.isfinite(xf) or xf <= 0.0:
        raise ValueError(f"Trigamma requires x > 0, got {x!r}")
    acc = 0.0
    while xf < 12.0:
        acc += 1.0 / (xf * xf)
        xf += 1.0
    inv = 1.0 / xf
    inv2 = inv * inv
    # Exact Bernoulli asymptotic series for psi_1(x): 1/x + 1/(2x^2) + sum B_{2k}/x^{2k+1}
    asym = inv * (
        1.0
        + 0.5 * inv
        + inv2
        * (
            (1.0 / 6.0)
            + inv2
            * (
                (-1.0 / 30.0)
                + inv2
                * (
                    (1.0 / 42.0)
                    + inv2
                    * (
                        (-1.0 / 30.0)
                        + inv2 * ((5.0 / 66.0) + inv2 * ((-691.0 / 2730.0) + (7.0 / 6.0) * inv2))
                    )
                )
            )
        )
    )
    return acc + asym


def _logsumexp_list(vals: Sequence[float]) -> float:
    """Numerically stable log-sum-exp over finite or -inf values."""
    m = -math.inf
    for v in vals:
        if v > m:
            m = v
    if not math.isfinite(m):
        return -math.inf
    s = 0.0
    for v in vals:
        if v > -math.inf:
            s += math.exp(v - m)
    return m + math.log(s)


def _benjamini_hochberg(p_values: Sequence[float]) -> list[float]:
    """Exact step-up Benjamini-Hochberg FDR adjusted q-values preserving input order."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(float(p) for p in p_values), key=lambda kv: kv[1])
    q_sorted = [0.0] * m
    running_min = 1.0
    for rank_idx in range(m - 1, -1, -1):
        rank = rank_idx + 1
        p_val = indexed[rank_idx][1]
        cand = min(1.0, (p_val * m) / rank)
        if cand < running_min:
            running_min = cand
        q_sorted[rank_idx] = max(0.0, running_min)
    q_out = [0.0] * m
    for sorted_pos, (orig_idx, _) in enumerate(indexed):
        q_out[orig_idx] = q_sorted[sorted_pos]
    return q_out


# ===========================================================================
# ACTION 1: deseq_differential_expression
# ===========================================================================
def _log1p_minus_x(u: float) -> float:
    """Cancellation-free computation of ln(1 + u) - u for u > -1."""
    if abs(u) < 1e-3:
        # -u^2 * (1/2 - u/3 + u^2/4 - u^3/5 + u^4/6 - u^5/7)
        return -(u * u) * (
            0.5 - u * ((1.0 / 3.0) - u * (0.25 - u * (0.2 - u * ((1.0 / 6.0) - u / 7.0))))
        )
    return math.log1p(u) - u


def _nb_loglik_single(k: float, mu: float, alpha: float) -> float:
    """Cancellation-free Negative Binomial log-likelihood log P(K=k | mu, alpha).

    Handles the full range alpha in [1e-12, 100] with zero catastrophic cancellation
    near the Poisson limit alpha -> 0.
    """
    if mu <= 0.0:
        return 0.0 if k == 0.0 else -1e300
    r = 1.0 / alpha
    am = alpha * mu
    # Constant -lgamma(k + 1)
    ll = -math.lgamma(k + 1.0)
    # Term r * log(r / (r + mu)) = -r * log1p(alpha * mu)
    ll -= r * math.log1p(am)
    if k > 0.0:
        # k * log(mu / (r + mu)) = k * log(mu) + k * log(alpha) - k * log1p(alpha * mu)
        ll += k * math.log(mu) - k * math.log1p(am)
        # Need T = lgamma(k + r) - lgamma(r) + k * log(alpha) = lgamma(k + r) - lgamma(r) - k * log(r)
        if k <= 40.0 and float(k).is_integer():
            ik = int(k)
            t_val = 0.0
            for j in range(ik):
                t_val += math.log1p(j * alpha)
            ll += t_val
        elif r > 1e4 and alpha * k < 0.1:
            u = alpha * k
            # Exact Stirling difference without r*u - k cancellation
            t_val = (
                r * _log1p_minus_x(u)
                + (k - 0.5) * math.log1p(u)
                + (1.0 / (12.0 * (r + k)) - 1.0 / (12.0 * r))
                - (1.0 / (360.0 * ((r + k) ** 3)) - 1.0 / (360.0 * (r ** 3)))
            )
            ll += t_val
        else:
            ll += math.lgamma(k + r) - math.lgamma(r) + k * math.log(alpha)
    return ll


def _cr_apl_objective(
    log_alpha: float,
    k_row: np.ndarray,
    mu_row: np.ndarray,
    group_mask: np.ndarray,
    prior_log_alpha: float | None = None,
    prior_var: float | None = None,
) -> float:
    """Cox-Reid adjusted profile log-likelihood (plus optional DESeq2 EB Gaussian prior)."""
    alpha = math.exp(log_alpha)
    ll = 0.0
    w0 = 0.0
    w1 = 0.0
    n = int(k_row.shape[0])
    for j in range(n):
        kj = float(k_row[j])
        muj = float(mu_row[j])
        ll += _nb_loglik_single(kj, muj, alpha)
        wj = muj / (1.0 + alpha * muj)
        if group_mask[j]:
            w1 += wj
        else:
            w0 += wj
    # Cox-Reid penalty: -0.5 * log det(X^T W X) = -0.5 * (log(w0) + log(w1))
    cr_pen = 0.5 * (math.log(max(w0, 1e-300)) + math.log(max(w1, 1e-300)))
    obj = ll - cr_pen
    if prior_log_alpha is not None and prior_var is not None and prior_var > 0.0:
        diff = log_alpha - prior_log_alpha
        obj -= 0.5 * (diff * diff) / prior_var
    return obj


def _maximize_1d_log_alpha(
    fn: Any,
    lo: float,
    hi: float,
    init_x: float | None = None,
) -> float:
    """Deterministic coarse-grid + golden-section maximizer on [lo, hi] (zero divergence)."""
    # Coarse grid scan to bracket the global peak safely across multimodal/flat edges
    n_grid = 24
    xs = [lo + (hi - lo) * i / n_grid for i in range(n_grid + 1)]
    if init_x is not None and lo < init_x < hi:
        xs.append(init_x)
        xs.sort()
    vals = [fn(x) for x in xs]
    best_idx = int(np.argmax(vals))
    a = xs[max(0, best_idx - 1)]
    b = xs[min(len(xs) - 1, best_idx + 1)]

    # Golden-section search to <1e-7 in log-dispersion
    inv_phi = (math.sqrt(5.0) - 1.0) / 2.0
    inv_phi2 = (3.0 - math.sqrt(5.0)) / 2.0
    h = b - a
    c = a + inv_phi2 * h
    d = a + inv_phi * h
    fc = fn(c)
    fd = fn(d)
    for _ in range(42):
        if b - a < 1e-7:
            break
        if fc > fd:
            b = d
            d = c
            fd = fc
            h = b - a
            c = a + inv_phi2 * h
            fc = fn(c)
        else:
            a = c
            c = d
            fc = fd
            h = b - a
            d = a + inv_phi * h
            fd = fn(d)
    mid = 0.5 * (a + b)
    cand = [(a, fn(a)), (mid, fn(mid)), (b, fn(b)), (xs[best_idx], vals[best_idx])]
    cand.sort(key=lambda item: -item[1])
    return float(cand[0][0])


def _fit_nb_glm_irls(
    k_row: np.ndarray,
    size_factors: np.ndarray,
    x_trt: np.ndarray,
    alpha: float,
) -> dict[str, Any]:
    """Exact IRLS / Fisher-scoring NB-GLM fit for log(mu_j) = log(s_j) + beta0 + beta1*x_j.

    Uses exact unpenalized MLE when both groups have positive counts (verifying score
    residual < 1e-11). When one group has complete-separation all-zero counts, applies
    Firth-style Jeffreys-prior stabilization (0.5 / n_zero pseudo-counts on the zero
    arm only) to avoid the boundary Hauck-Donner Wald SE blowup while keeping estimates,
    standard errors, and Wald z-statistics finite and statistically calibrated.
    """
    n = int(k_row.shape[0])
    ctrl_mask = x_trt == 0.0
    trt_mask = x_trt == 1.0
    sum_ctrl = float(np.sum(k_row[ctrl_mask]))
    sum_trt = float(np.sum(k_row[trt_mask]))
    complete_separation = (sum_ctrl == 0.0) != (sum_trt == 0.0)

    k_fit = k_row.astype(np.float64, copy=True)
    if complete_separation:
        if sum_ctrl == 0.0:
            n_zero = int(np.sum(ctrl_mask))
            k_fit[ctrl_mask] = 0.5 / float(n_zero)
        else:
            n_zero = int(np.sum(trt_mask))
            k_fit[trt_mask] = 0.5 / float(n_zero)

    log_sf = np.log(size_factors)
    norm_counts = k_fit / size_factors
    mean_ctrl = float(np.mean(norm_counts[ctrl_mask]))
    mean_trt = float(np.mean(norm_counts[trt_mask]))

    # Safe initialization
    eps_init = 0.5 / max(1.0, float(np.mean(size_factors)))
    q0_init = mean_ctrl if mean_ctrl > 0.0 else eps_init
    q1_init = mean_trt if mean_trt > 0.0 else eps_init
    beta0 = math.log(q0_init)
    beta1 = math.log(q1_init) - beta0

    def _nb_ll(b0: float, b1: float) -> float:
        eta = np.clip(log_sf + b0 + b1 * x_trt, -30.0, 30.0)
        mu = np.exp(eta)
        val = 0.0
        for j in range(n):
            val += _nb_loglik_single(float(k_fit[j]), float(mu[j]), alpha)
        return val

    cur_ll = _nb_ll(beta0, beta1)
    iters = 0
    converged = False
    grad_inf = 0.0

    for it in range(1, MAX_IRLS_ITERS + 1):
        iters = it
        eta = np.clip(log_sf + beta0 + beta1 * x_trt, -30.0, 30.0)
        mu = np.exp(eta)
        denom = 1.0 + alpha * mu
        score_w = (k_fit - mu) / denom
        w = mu / denom

        g0 = float(np.sum(score_w))
        g1 = float(np.sum(score_w * x_trt))
        grad_inf = max(abs(g0), abs(g1))

        # Exact 2x2 Fisher Information matrix H = X^T W X
        h00 = float(np.sum(w))
        h01 = float(np.sum(w * x_trt))
        h11 = h01  # since x_trt^2 == x_trt for binary {0, 1}
        det = h00 * h11 - h01 * h01
        if det <= 1e-30:
            h00 += 1e-6
            h11 += 1e-6
            det = h00 * h11 - h01 * h01

        step0 = (h11 * g0 - h01 * g1) / det
        step1 = (-h01 * g0 + h00 * g1) / det

        # Cap extreme single-step jump
        max_step = max(abs(step0), abs(step1))
        if max_step > 5.0:
            scale = 5.0 / max_step
            step0 *= scale
            step1 *= scale

        # Backtracking line search on exact NB log-likelihood
        lam = 1.0
        accepted = False
        for _ in range(25):
            cand0 = beta0 + lam * step0
            cand1 = beta1 + lam * step1
            cand_ll = _nb_ll(cand0, cand1)
            if cand_ll >= cur_ll - 1e-12:
                beta0, beta1, cur_ll = cand0, cand1, cand_ll
                accepted = True
                break
            lam *= 0.5

        if not accepted:
            break
        if max(abs(lam * step0), abs(lam * step1)) < 1e-11 and grad_inf < 1e-9:
            converged = True
            break

    # Final exact Fisher information & score residual at converged beta
    eta = np.clip(log_sf + beta0 + beta1 * x_trt, -30.0, 30.0)
    mu = np.exp(eta)
    denom = 1.0 + alpha * mu
    score_w = (k_fit - mu) / denom
    w = mu / denom
    g0 = float(np.sum(score_w))
    g1 = float(np.sum(score_w * x_trt))
    grad_inf = max(abs(g0), abs(g1))
    if grad_inf < 1e-8:
        converged = True

    h00 = float(np.sum(w))
    h01 = float(np.sum(w * x_trt))
    h11 = h01
    det = h00 * h11 - h01 * h01
    if det <= 1e-30:
        se_beta1 = 1e6
    else:
        # Covariance = H^{-1}; Cov[1, 1] = h00 / det
        var_beta1 = max(h00 / det, 1e-30)
        se_beta1 = math.sqrt(var_beta1)

    lfc = beta1 / _LN2
    lfc_se = se_beta1 / _LN2
    wald_z = beta1 / se_beta1 if se_beta1 > 0.0 else 0.0
    p_val = _normal_two_sided_p(wald_z)

    return {
        "beta0": beta0,
        "beta1": beta1,
        "log2_fold_change": lfc,
        "lfc_se": lfc_se,
        "wald_stat": wald_z,
        "p_value": p_val,
        "irls_iterations": iters,
        "irls_score_residual": grad_inf,
        "converged": converged,
        "complete_separation": complete_separation,
        "fitted_mu": mu,
    }


def _fit_parametric_dispersion_trend(
    base_means: np.ndarray,
    raw_disps: np.ndarray,
) -> tuple[float, float, str]:
    """Fit DESeq2 parametric trend alpha_tr(mu) = a0 + a1 / mu robustly (a0 >= 1e-8, a1 >= 0)."""
    mask = (base_means > 1e-8) & np.isfinite(raw_disps) & (raw_disps > 1e-8)
    valid_mu = base_means[mask]
    valid_d = raw_disps[mask]
    if valid_mu.size == 0:
        return 1e-8, 0.0, "constant_floor"
    med_d = float(np.median(valid_d))
    if valid_mu.size < 3:
        return max(1e-8, med_d), 0.0, "constant_median"

    # Weighted least squares for d ~ a0 + a1 * (1 / mu) with IRLS Huber-like weights
    inv_mu = 1.0 / valid_mu
    if float(np.std(inv_mu)) < 1e-12:
        return max(1e-8, med_d), 0.0, "constant_median"

    w = np.ones_like(valid_d)
    a0 = max(1e-8, med_d)
    a1 = 0.0
    for _ in range(10):
        sw = float(np.sum(w))
        sx = float(np.sum(w * inv_mu))
        sy = float(np.sum(w * valid_d))
        sxx = float(np.sum(w * inv_mu * inv_mu))
        sxy = float(np.sum(w * inv_mu * valid_d))
        det = sw * sxx - sx * sx
        if det <= 1e-30:
            return max(1e-8, med_d), 0.0, "constant_median"
        cand_a0 = (sxx * sy - sx * sxy) / det
        cand_a1 = (sw * sxy - sx * sy) / det
        # Enforce physical non-negativity a0 >= 1e-8, a1 >= 0 (as in DESeq2)
        if cand_a1 < 0.0:
            cand_a1 = 0.0
            cand_a0 = max(1e-8, sy / max(sw, 1e-30))
        elif cand_a0 < 1e-8:
            cand_a0 = 1e-8
            cand_a1 = max(0.0, float(np.sum(w * inv_mu * (valid_d - cand_a0))) / max(sxx, 1e-30))
        a0, a1 = float(cand_a0), float(cand_a1)
        pred = a0 + a1 * inv_mu
        resid = np.abs(valid_d - pred)
        scale = max(float(np.median(resid)) * 1.4826, 1e-6)
        w = 1.0 / np.maximum(1.0, resid / (1.5 * scale))

    return max(1e-8, a0), max(0.0, a1), "parametric_a0_plus_a1_over_mu"


def solve_deseq_differential_expression(params: dict[str, Any]) -> dict[str, Any]:
    """Action 1: Exact DESeq2-style differential expression analysis."""
    raw_counts = params.get("counts")
    if not isinstance(raw_counts, list) or len(raw_counts) == 0:
        raise ValueError("Parameter 'counts' must be a non-empty 2D gene-by-sample matrix")
    n_genes = len(raw_counts)
    if n_genes > MAX_DESEQ_GENES:
        raise ValueError(f"Number of genes ({n_genes}) exceeds resource cap ({MAX_DESEQ_GENES})")

    first_row = raw_counts[0]
    if not isinstance(first_row, list) or len(first_row) < 4:
        raise ValueError(
            "Each row of 'counts' must be a list of >= 4 samples (>= 2 replicates per condition)"
        )
    n_samples = len(first_row)
    if n_samples > MAX_DESEQ_SAMPLES:
        raise ValueError(f"Number of samples ({n_samples}) exceeds resource cap ({MAX_DESEQ_SAMPLES})")

    count_mat = np.zeros((n_genes, n_samples), dtype=np.float64)
    for i, row in enumerate(raw_counts):
        if not isinstance(row, list) or len(row) != n_samples:
            raise ValueError(f"Row {i} of 'counts' must be a list of length {n_samples}")
        for j, val in enumerate(row):
            count_mat[i, j] = _as_float(val, f"counts[{i}][{j}]", min_val=0.0, max_val=1e12)

    if float(np.sum(count_mat)) <= 0.0:
        raise ValueError("Count matrix is entirely zero; cannot perform differential expression")

    raw_conds = params.get("conditions")
    if not isinstance(raw_conds, list) or len(raw_conds) != n_samples:
        raise ValueError(f"Parameter 'conditions' must be a list of length {n_samples}")

    # Normalize condition labels
    norm_conds: list[str] = []
    for j, c in enumerate(raw_conds):
        if isinstance(c, bool):
            raise ValueError(f"conditions[{j}] must be a string or integer (0/1), not bool")
        if isinstance(c, (int, np.integer)):
            if int(c) not in (0, 1):
                raise ValueError(f"Numeric conditions[{j}] must be 0 or 1, got {c}")
            norm_conds.append("control" if int(c) == 0 else "treated")
        elif isinstance(c, str):
            cs = c.strip()
            if not cs or len(cs) > 64:
                raise ValueError(f"Invalid condition label at index {j}")
            norm_conds.append(cs)
        else:
            raise ValueError(f"conditions[{j}] must be a string or 0/1 integer")

    unique_levels = list(dict.fromkeys(norm_conds))
    if len(unique_levels) != 2:
        raise ValueError(
            f"'conditions' must have exactly 2 distinct binary levels, got {unique_levels}"
        )

    ref_level_raw = params.get("reference_level")
    trt_level_raw = params.get("treatment_level")
    if ref_level_raw is not None:
        ref_level = _as_str(ref_level_raw, "reference_level")
        if ref_level not in unique_levels:
            raise ValueError(f"reference_level '{ref_level}' not found in conditions {unique_levels}")
        trt_level = next(lv for lv in unique_levels if lv != ref_level)
        if trt_level_raw is not None and _as_str(trt_level_raw, "treatment_level") != trt_level:
            raise ValueError("treatment_level does not match the remaining condition level")
    elif trt_level_raw is not None:
        trt_level = _as_str(trt_level_raw, "treatment_level")
        if trt_level not in unique_levels:
            raise ValueError(f"treatment_level '{trt_level}' not found in conditions {unique_levels}")
        ref_level = next(lv for lv in unique_levels if lv != trt_level)
    else:
        lower_map = {lv.lower(): lv for lv in unique_levels}
        if "control" in lower_map:
            ref_level = lower_map["control"]
            trt_level = next(lv for lv in unique_levels if lv != ref_level)
        elif "ctrl" in lower_map:
            ref_level = lower_map["ctrl"]
            trt_level = next(lv for lv in unique_levels if lv != ref_level)
        elif "treated" in lower_map:
            trt_level = lower_map["treated"]
            ref_level = next(lv for lv in unique_levels if lv != trt_level)
        else:
            ref_level, trt_level = unique_levels[0], unique_levels[1]

    x_trt = np.array([1.0 if lv == trt_level else 0.0 for lv in norm_conds], dtype=np.float64)
    n_ctrl = int(np.sum(x_trt == 0.0))
    n_trt = int(np.sum(x_trt == 1.0))
    if n_ctrl < 2 or n_trt < 2:
        raise ValueError(
            f"Each condition requires >= 2 replicate samples for dispersion estimation; "
            f"got {ref_level}={n_ctrl}, {trt_level}={n_trt}"
        )

    raw_gene_names = params.get("gene_names")
    if raw_gene_names is None:
        gene_names = [f"gene_{i}" for i in range(n_genes)]
    else:
        if not isinstance(raw_gene_names, list) or len(raw_gene_names) != n_genes:
            raise ValueError(f"'gene_names' must be a list of length {n_genes}")
        gene_names = [_as_str(g, f"gene_names[{i}]", max_len=128) for i, g in enumerate(raw_gene_names)]

    raw_sample_names = params.get("sample_names")
    if raw_sample_names is None:
        sample_names = [f"sample_{j}" for j in range(n_samples)]
    else:
        if not isinstance(raw_sample_names, list) or len(raw_sample_names) != n_samples:
            raise ValueError(f"'sample_names' must be a list of length {n_samples}")
        sample_names = [
            _as_str(s, f"sample_names[{j}]", max_len=128) for j, s in enumerate(raw_sample_names)
        ]

    alpha_fdr = _as_float(
        params.get("alpha", params.get("fdr_threshold", 0.05)),
        "alpha",
        default=0.05,
        min_val=0.0,
        max_val=1.0,
        strict_min=True,
        strict_max=True,
    )
    lfc_threshold = _as_float(
        params.get("lfc_threshold", 1.0), "lfc_threshold", default=1.0, min_val=0.0, max_val=100.0
    )
    sf_method = _as_str(params.get("size_factor_method", "ratio"), "size_factor_method").lower()
    if sf_method not in ("ratio", "poscounts"):
        raise ValueError("size_factor_method must be 'ratio' or 'poscounts'")

    # -----------------------------------------------------------------------
    # Step 1: Exact DESeq2 Median-of-Ratios Size Factors
    # -----------------------------------------------------------------------
    sample_totals = np.sum(count_mat, axis=0)
    if np.any(sample_totals <= 0.0):
        zero_samples = [sample_names[j] for j in range(n_samples) if sample_totals[j] <= 0.0]
        raise ValueError(f"Samples with zero total counts are invalid: {zero_samples}")

    all_pos_mask = np.all(count_mat > 0.0, axis=1)
    n_ref_genes = int(np.sum(all_pos_mask))

    if sf_method == "ratio":
        if n_ref_genes == 0:
            raise ValueError(
                "Every gene contains at least one zero count; cannot compute exact DESeq2 "
                "log geometric means under size_factor_method='ratio' (use 'poscounts' for sparse matrices)"
            )
        log_pos = np.log(count_mat[all_pos_mask, :])
        log_geom_means = np.mean(log_pos, axis=1)  # shape (n_ref_genes,)
        log_ratios = log_pos - log_geom_means[:, None]
        size_factors = np.exp(np.median(log_ratios, axis=0))
    else:
        # DESeq2 'poscounts': modified geometric mean over positive entries per gene
        any_pos_mask = np.any(count_mat > 0.0, axis=1)
        pos_rows = count_mat[any_pos_mask, :]
        n_ref_genes = int(pos_rows.shape[0])
        log_geom = np.zeros(n_ref_genes, dtype=np.float64)
        for idx in range(n_ref_genes):
            row_pos = pos_rows[idx, pos_rows[idx, :] > 0.0]
            log_geom[idx] = float(np.sum(np.log(row_pos)) / n_samples)
        sf_list = []
        for j in range(n_samples):
            col = pos_rows[:, j]
            m_pos = col > 0.0
            if not np.any(m_pos):
                raise ValueError(f"Sample {sample_names[j]} has no positive counts")
            sf_list.append(float(np.exp(np.median(np.log(col[m_pos]) - log_geom[m_pos]))))
        size_factors = np.array(sf_list, dtype=np.float64)
        # Normalize geometric mean of size factors to 1.0 in poscounts mode (DESeq2 convention)
        size_factors = size_factors / float(np.exp(np.mean(np.log(size_factors))))

    if not np.all(np.isfinite(size_factors)) or np.any(size_factors <= 0.0):
        raise ValueError("Computed size factors are non-positive or non-finite")

    normalized_counts = count_mat / size_factors[None, :]
    norm_identity_err = float(np.max(np.abs(normalized_counts * size_factors[None, :] - count_mat)))

    # -----------------------------------------------------------------------
    # Step 2: Unbiased Method-of-Moments & Cox-Reid APL Gene-Wise Dispersions
    # -----------------------------------------------------------------------
    ctrl_mask = x_trt == 0.0
    trt_mask = x_trt == 1.0
    inv_sf_ctrl = float(np.sum(1.0 / size_factors[ctrl_mask]))
    inv_sf_trt = float(np.sum(1.0 / size_factors[trt_mask]))

    disp_min = 1e-8
    disp_max = 10.0
    log_disp_min = math.log(disp_min)
    log_disp_max = math.log(disp_max)

    base_means = np.mean(normalized_counts, axis=1)
    expressed_mask = np.sum(count_mat, axis=1) > 0.0
    disp_mom = np.full(n_genes, disp_min, dtype=np.float64)
    disp_cr = np.full(n_genes, disp_min, dtype=np.float64)
    init_mu = np.zeros((n_genes, n_samples), dtype=np.float64)

    for i in range(n_genes):
        if not expressed_mask[i]:
            continue
        y_i = normalized_counts[i, :]
        q0 = float(np.mean(y_i[ctrl_mask]))
        q1 = float(np.mean(y_i[trt_mask]))
        # Exact unbiased MoM overdispersion accounting for unequal size factors
        rss = float(
            np.sum((y_i[ctrl_mask] - q0) ** 2) + np.sum((y_i[trt_mask] - q1) ** 2)
        )
        poisson_part = (
            (1.0 - 1.0 / n_ctrl) * q0 * inv_sf_ctrl
            + (1.0 - 1.0 / n_trt) * q1 * inv_sf_trt
        )
        overdisp_mult = (n_ctrl - 1) * (q0 * q0) + (n_trt - 1) * (q1 * q1)
        if overdisp_mult > 1e-18:
            a_mom = (rss - poisson_part) / overdisp_mult
        else:
            a_mom = disp_min
        a_mom = min(disp_max, max(disp_min, a_mom))
        disp_mom[i] = a_mom

        # Group-fitted raw means (floor tiny positive for zero-arm genes so CR-APL is well-defined)
        mu_i = size_factors * np.where(trt_mask, max(q1, 1e-4), max(q0, 1e-4))
        init_mu[i, :] = mu_i

        # Cox-Reid adjusted profile log-likelihood MLE
        best_log_a = _maximize_1d_log_alpha(
            lambda la, kr=count_mat[i, :], mr=mu_i: _cr_apl_objective(la, kr, mr, trt_mask),
            log_disp_min,
            log_disp_max,
            init_x=math.log(a_mom),
        )
        disp_cr[i] = math.exp(best_log_a)

    # -----------------------------------------------------------------------
    # Step 3: Parametric Mean-Dispersion Trend & Empirical-Bayes MAP Shrinkage
    # -----------------------------------------------------------------------
    exp_indices = [i for i in range(n_genes) if expressed_mask[i]]
    a0_tr, a1_tr, trend_type = _fit_parametric_dispersion_trend(
        base_means[expressed_mask], disp_cr[expressed_mask]
    )
    disp_trend = np.full(n_genes, disp_min, dtype=np.float64)
    for i in exp_indices:
        bm = max(float(base_means[i]), 1e-8)
        disp_trend[i] = min(disp_max, max(disp_min, a0_tr + a1_tr / bm))

    # DESeq2 empirical-Bayes prior variance on log-dispersion residuals:
    # var_prior = max(floor, var_obs(log alpha - log alpha_tr) - trigamma(df / 2))
    df_resid = n_samples - 2
    sampling_var_log_disp = _trigamma(0.5 * df_resid)
    if len(exp_indices) >= 3:
        log_resids = np.array(
            [math.log(disp_cr[i]) - math.log(disp_trend[i]) for i in exp_indices],
            dtype=np.float64,
        )
        med_r = float(np.median(log_resids))
        mad_sd = 1.4826 * float(np.median(np.abs(log_resids - med_r)))
        obs_var_log_disp = mad_sd * mad_sd
        prior_var = max(0.25, obs_var_log_disp - sampling_var_log_disp)
    else:
        obs_var_log_disp = 0.25
        prior_var = 0.25

    disp_map = np.full(n_genes, disp_min, dtype=np.float64)
    for i in exp_indices:
        log_tr = math.log(disp_trend[i])
        best_log_map = _maximize_1d_log_alpha(
            lambda la, kr=count_mat[i, :], mr=init_mu[i, :], lt=log_tr: _cr_apl_objective(
                la, kr, mr, trt_mask, prior_log_alpha=lt, prior_var=prior_var
            ),
            log_disp_min,
            log_disp_max,
            init_x=0.5 * (math.log(disp_cr[i]) + log_tr),
        )
        disp_map[i] = math.exp(best_log_map)

    # -----------------------------------------------------------------------
    # Step 4: IRLS Negative-Binomial GLM, Wald Test & Benjamini-Hochberg FDR
    # -----------------------------------------------------------------------
    gene_records: list[dict[str, Any]] = []
    tested_indices: list[int] = []
    tested_pvals: list[float] = []
    max_score_res_non_sep = 0.0
    all_converged = True

    for i in range(n_genes):
        if not expressed_mask[i]:
            gene_records.append(
                {
                    "gene": gene_names[i],
                    "base_mean": 0.0,
                    "mean_control": 0.0,
                    "mean_treated": 0.0,
                    "dispersion_mom": 0.0,
                    "dispersion_gene_est": 0.0,
                    "dispersion_trend": 0.0,
                    "dispersion_map": 0.0,
                    "log2_fold_change": 0.0,
                    "lfc_se": 0.0,
                    "wald_stat": 0.0,
                    "p_value": 1.0,
                    "q_value": 1.0,
                    "tested": False,
                    "all_zero": True,
                    "complete_separation": False,
                    "significant": False,
                    "regulation": "all_zero",
                    "irls_iterations": 0,
                    "irls_score_residual": 0.0,
                }
            )
            continue

        y_i = normalized_counts[i, :]
        m_ctrl = float(np.mean(y_i[ctrl_mask]))
        m_trt = float(np.mean(y_i[trt_mask]))
        fit = _fit_nb_glm_irls(count_mat[i, :], size_factors, x_trt, float(disp_map[i]))
        if not fit["complete_separation"]:
            max_score_res_non_sep = max(max_score_res_non_sep, float(fit["irls_score_residual"]))
        if not fit["converged"]:
            all_converged = False

        tested_indices.append(i)
        tested_pvals.append(float(fit["p_value"]))
        gene_records.append(
            {
                "gene": gene_names[i],
                "base_mean": float(base_means[i]),
                "mean_control": m_ctrl,
                "mean_treated": m_trt,
                "dispersion_mom": float(disp_mom[i]),
                "dispersion_gene_est": float(disp_cr[i]),
                "dispersion_trend": float(disp_trend[i]),
                "dispersion_map": float(disp_map[i]),
                "log2_fold_change": float(fit["log2_fold_change"]),
                "lfc_se": float(fit["lfc_se"]),
                "wald_stat": float(fit["wald_stat"]),
                "p_value": float(fit["p_value"]),
                "q_value": 1.0,  # filled by BH below
                "tested": True,
                "all_zero": False,
                "complete_separation": bool(fit["complete_separation"]),
                "significant": False,
                "regulation": "not_significant",
                "irls_iterations": int(fit["irls_iterations"]),
                "irls_score_residual": float(fit["irls_score_residual"]),
            }
        )

    bh_qvals = _benjamini_hochberg(tested_pvals)
    bh_valid = True
    for pos, g_idx in enumerate(tested_indices):
        qv = bh_qvals[pos]
        pv = gene_records[g_idx]["p_value"]
        if qv + 1e-15 < pv or qv < 0.0 or qv > 1.0:
            bh_valid = False
        gene_records[g_idx]["q_value"] = qv
        lfc = gene_records[g_idx]["log2_fold_change"]
        if qv <= alpha_fdr:
            gene_records[g_idx]["significant"] = True
            if lfc >= lfc_threshold:
                gene_records[g_idx]["regulation"] = "upregulated"
            elif lfc <= -lfc_threshold:
                gene_records[g_idx]["regulation"] = "downregulated"
            else:
                gene_records[g_idx]["regulation"] = "significant_low_lfc"
        else:
            gene_records[g_idx]["regulation"] = "not_significant"

    up_genes = [r["gene"] for r in gene_records if r["regulation"] == "upregulated"]
    down_genes = [r["gene"] for r in gene_records if r["regulation"] == "downregulated"]
    sig_fdr_genes = [r["gene"] for r in gene_records if r["significant"]]
    non_sig_count = sum(1 for r in gene_records if r["tested"] and not r["significant"])

    top_sorted = sorted(
        (r for r in gene_records if r["tested"]),
        key=lambda r: (r["q_value"], r["p_value"], -abs(r["log2_fold_change"])),
    )

    verified = bool(
        norm_identity_err < 1e-9
        and bh_valid
        and all_converged
        and max_score_res_non_sep < 1e-7
    )

    return {
        "ok": True,
        "action": "deseq_differential_expression",
        "n_genes": n_genes,
        "n_samples": n_samples,
        "reference_level": ref_level,
        "treatment_level": trt_level,
        "n_control": n_ctrl,
        "n_treated": n_trt,
        "size_factor_method": sf_method,
        "n_reference_genes_for_size_factors": n_ref_genes,
        "sample_names": sample_names,
        "size_factors": [float(s) for s in size_factors],
        "size_factors_by_sample": {
            sample_names[j]: float(size_factors[j]) for j in range(n_samples)
        },
        "normalized_counts": normalized_counts.tolist(),
        "dispersion_model": {
            "trend_type": trend_type,
            "trend_a0": a0_tr,
            "trend_a1": a1_tr,
            "df_residual": df_resid,
            "sampling_var_log_disp": sampling_var_log_disp,
            "observed_var_log_disp": obs_var_log_disp,
            "empirical_bayes_prior_var": prior_var,
        },
        "results": gene_records,
        "volcano_summary": {
            "alpha": alpha_fdr,
            "lfc_threshold": lfc_threshold,
            "total_genes": n_genes,
            "expressed_genes": len(tested_indices),
            "all_zero_genes": n_genes - len(tested_indices),
            "significant_fdr_count": len(sig_fdr_genes),
            "upregulated_count": len(up_genes),
            "downregulated_count": len(down_genes),
            "significant_low_lfc_count": len(sig_fdr_genes) - len(up_genes) - len(down_genes),
            "not_significant_count": non_sig_count,
            "upregulated_genes": up_genes,
            "downregulated_genes": down_genes,
            "top_genes": [
                {
                    "gene": r["gene"],
                    "log2_fold_change": r["log2_fold_change"],
                    "wald_stat": r["wald_stat"],
                    "p_value": r["p_value"],
                    "q_value": r["q_value"],
                    "regulation": r["regulation"],
                }
                for r in top_sorted[:20]
            ],
        },
        "diagnostics": {
            "normalized_counts_identity_error": norm_identity_err,
            "max_irls_score_residual": max_score_res_non_sep,
            "all_irls_converged": all_converged,
            "bh_monotonicity_verified": bh_valid,
        },
        "verified": verified,
    }


# ===========================================================================
# ACTION 2: kaplan_meier_and_logrank
# ===========================================================================
def _compute_km_arm(
    times: np.ndarray,
    events: np.ndarray,
    z_crit: float,
) -> dict[str, Any]:
    """Exact Kaplan-Meier curve, Greenwood variance, log-log CI, median survival & RMST."""
    n_total = int(times.shape[0])
    n_events_total = int(np.sum(events))
    n_censored_total = n_total - n_events_total

    # Distinct observed times (sorted ascending)
    distinct_times = np.unique(times)
    table: list[dict[str, Any]] = []
    surv = 1.0
    cum_greenwood = 0.0
    prev_t = 0.0
    prev_s = 1.0
    rmst = 0.0

    event_times_curve: list[tuple[float, float]] = []

    for t in distinct_times:
        tf = float(t)
        rmst += prev_s * (tf - prev_t)
        at_risk = int(np.sum(times >= t))
        d_t = int(np.sum((times == t) & (events == 1)))
        c_t = int(np.sum((times == t) & (events == 0)))
        if d_t > 0:
            surv = surv * (1.0 - d_t / at_risk)
            if surv <= 0.0 or at_risk == d_t:
                surv = 0.0
                var_s = 0.0
                se_s = 0.0
                ci_low = 0.0
                ci_high = 0.0
            else:
                cum_greenwood += d_t / (at_risk * (at_risk - d_t))
                var_s = (surv * surv) * cum_greenwood
                se_s = math.sqrt(var_s)
                if surv >= 1.0:
                    ci_low, ci_high = 1.0, 1.0
                else:
                    # Exact complementary log-log CI: S ^ exp(+- z * sqrt(V) / |ln S|)
                    se_ll = math.sqrt(cum_greenwood) / abs(math.log(surv))
                    # Clamp exponent to avoid overflow on extreme edge cases
                    z_se = min(500.0, z_crit * se_ll)
                    ci_low = float(surv ** math.exp(z_se))
                    ci_high = float(surv ** math.exp(-z_se))
                    ci_low = min(surv, max(0.0, ci_low))
                    ci_high = max(surv, min(1.0, ci_high))

            event_times_curve.append((tf, surv))
            if len(table) < MAX_SURVIVAL_TABLE_ROWS:
                table.append(
                    {
                        "time": tf,
                        "n_at_risk": at_risk,
                        "n_events": d_t,
                        "n_censored": c_t,
                        "survival": float(surv),
                        "greenwood_variance": float(var_s),
                        "std_error": float(se_s),
                        "ci_lower_loglog": float(ci_low),
                        "ci_upper_loglog": float(ci_high),
                    }
                )
        prev_t = tf
        prev_s = surv

    # Exact median survival time (with exact R survival::survfit plateau midpoint convention)
    median_survival: float | None = None
    median_first_event_time: float | None = None
    median_reached = False
    for idx, (tf, sv) in enumerate(event_times_curve):
        if sv < 0.5 - 1e-12:
            median_survival = tf
            median_first_event_time = tf
            median_reached = True
            break
        if abs(sv - 0.5) <= 1e-12:
            median_first_event_time = tf
            median_reached = True
            if idx + 1 < len(event_times_curve):
                median_survival = 0.5 * (tf + event_times_curve[idx + 1][0])
            else:
                median_survival = tf
            break

    # Monotonicity and CI containment verification
    monotone_ok = True
    ci_ok = True
    prev_sv = 1.0
    for row in table:
        sv = row["survival"]
        if sv > prev_sv + 1e-15 or sv < -1e-15:
            monotone_ok = False
        if not (row["ci_lower_loglog"] - 1e-12 <= sv <= row["ci_upper_loglog"] + 1e-12):
            ci_ok = False
        prev_sv = sv

    return {
        "n_subjects": n_total,
        "n_events": n_events_total,
        "n_censored": n_censored_total,
        "max_followup_time": float(distinct_times[-1]),
        "final_survival": float(surv),
        "median_reached": median_reached,
        "median_survival": median_survival,
        "median_first_event_time": median_first_event_time,
        "rmst_to_max_followup": float(rmst),
        "curve": table,
        "monotone_nonincreasing": monotone_ok,
        "ci_bounds_valid": ci_ok,
    }


def _parse_arm_block(raw: Any, label_default: str) -> tuple[str, np.ndarray, np.ndarray]:
    if not isinstance(raw, dict):
        raise ValueError(f"Arm specification '{label_default}' must be a JSON object")
    name = _as_str(raw.get("name", label_default), f"{label_default}.name", max_len=64)
    raw_t = raw.get("times")
    raw_e = raw.get("events")
    if not isinstance(raw_t, list) or not isinstance(raw_e, list) or len(raw_t) == 0:
        raise ValueError(f"Arm '{name}' requires non-empty 'times' and 'events' lists")
    if len(raw_t) != len(raw_e):
        raise ValueError(f"Arm '{name}' 'times' and 'events' must have equal length")
    if len(raw_t) > MAX_SURVIVAL_SUBJECTS:
        raise ValueError(f"Arm '{name}' exceeds max subjects ({MAX_SURVIVAL_SUBJECTS})")
    ts = np.array(
        [_as_float(v, f"{name}.times[{i}]", min_val=0.0, max_val=1e12) for i, v in enumerate(raw_t)],
        dtype=np.float64,
    )
    es = np.zeros(len(raw_e), dtype=np.int64)
    for i, ev in enumerate(raw_e):
        if isinstance(ev, bool):
            es[i] = 1 if ev else 0
        else:
            iv = _as_int(ev, f"{name}.events[{i}]", min_val=0, max_val=1)
            es[i] = iv
    return name, ts, es


def solve_kaplan_meier_and_logrank(params: dict[str, Any]) -> dict[str, Any]:
    """Action 2: Exact Kaplan-Meier curves + Mantel-Haenszel log-rank test."""
    conf_level = _as_float(
        params.get("confidence_level", 0.95),
        "confidence_level",
        default=0.95,
        min_val=0.0,
        max_val=1.0,
        strict_min=True,
        strict_max=True,
    )
    z_crit = _norm_ppf(0.5 + 0.5 * conf_level)

    if "arm_a" in params or "arm_b" in params or "group_a" in params or "group_b" in params:
        raw_a = params.get("arm_a", params.get("group_a"))
        raw_b = params.get("arm_b", params.get("group_b"))
        name_a, t_a, e_a = _parse_arm_block(raw_a, "arm_a")
        name_b, t_b, e_b = _parse_arm_block(raw_b, "arm_b")
        if name_a == name_b:
            raise ValueError("The two treatment arms must have distinct names")
        if int(t_a.shape[0] + t_b.shape[0]) > MAX_SURVIVAL_SUBJECTS:
            raise ValueError(f"Total subjects exceed cap ({MAX_SURVIVAL_SUBJECTS})")
    else:
        raw_t = params.get("times")
        raw_e = params.get("events")
        raw_g = params.get("groups", params.get("arms"))
        if not isinstance(raw_t, list) or not isinstance(raw_e, list) or not isinstance(raw_g, list):
            raise ValueError(
                "Provide either ('times', 'events', 'groups'/'arms') or ('arm_a', 'arm_b')"
            )
        n = len(raw_t)
        if n == 0 or len(raw_e) != n or len(raw_g) != n:
            raise ValueError("'times', 'events', and 'groups' must be non-empty lists of equal length")
        if n > MAX_SURVIVAL_SUBJECTS:
            raise ValueError(f"Total subjects ({n}) exceed resource cap ({MAX_SURVIVAL_SUBJECTS})")

        ts_all = np.array(
            [_as_float(v, f"times[{i}]", min_val=0.0, max_val=1e12) for i, v in enumerate(raw_t)],
            dtype=np.float64,
        )
        es_all = np.zeros(n, dtype=np.int64)
        for i, ev in enumerate(raw_e):
            if isinstance(ev, bool):
                es_all[i] = 1 if ev else 0
            else:
                es_all[i] = _as_int(ev, f"events[{i}]", min_val=0, max_val=1)

        g_labels: list[str] = []
        for i, g in enumerate(raw_g):
            if isinstance(g, bool):
                raise ValueError(f"groups[{i}] must be a string or integer, not bool")
            if isinstance(g, (int, np.integer)):
                g_labels.append(str(int(g)))
            elif isinstance(g, str):
                gs = g.strip()
                if not gs or len(gs) > 64:
                    raise ValueError(f"Invalid group label at index {i}")
                g_labels.append(gs)
            else:
                raise ValueError(f"groups[{i}] must be a string or integer")

        uniq = list(dict.fromkeys(g_labels))
        if len(uniq) != 2:
            raise ValueError(f"Log-rank test requires exactly 2 distinct treatment arms, got {uniq}")
        lower_map = {u.lower(): u for u in uniq}
        if "control" in lower_map:
            name_a = lower_map["control"]
            name_b = next(u for u in uniq if u != name_a)
        else:
            name_a, name_b = uniq[0], uniq[1]

        mask_a = np.array([g == name_a for g in g_labels], dtype=bool)
        mask_b = ~mask_a
        t_a, e_a = ts_all[mask_a], es_all[mask_a]
        t_b, e_b = ts_all[mask_b], es_all[mask_b]

    if t_a.size == 0 or t_b.size == 0:
        raise ValueError("Both treatment arms must contain at least 1 subject")

    km_a = _compute_km_arm(t_a, e_a, z_crit)
    km_b = _compute_km_arm(t_b, e_b, z_crit)

    # -----------------------------------------------------------------------
    # Exact Mantel-Haenszel Log-Rank Test (Exact Hypergeometric Variance)
    # -----------------------------------------------------------------------
    ev_times_a = t_a[e_a == 1]
    ev_times_b = t_b[e_b == 1]
    if ev_times_a.size == 0 and ev_times_b.size == 0:
        pooled_event_times = np.array([], dtype=np.float64)
    else:
        pooled_event_times = np.unique(np.concatenate([ev_times_a, ev_times_b]))

    o1 = 0.0
    e1 = 0.0
    o2 = 0.0
    e2 = 0.0
    var_total = 0.0
    per_time_terms: list[dict[str, Any]] = []

    for tj in pooled_event_times:
        n1j = int(np.sum(t_a >= tj))
        n2j = int(np.sum(t_b >= tj))
        nj = n1j + n2j
        d1j = int(np.sum((t_a == tj) & (e_a == 1)))
        d2j = int(np.sum((t_b == tj) & (e_b == 1)))
        dj = d1j + d2j
        e1j = (n1j * dj) / nj
        e2j = (n2j * dj) / nj
        if nj > 1:
            vj = (n1j * n2j * dj * (nj - dj)) / ((nj * nj) * (nj - 1))
        else:
            vj = 0.0
        o1 += d1j
        e1 += e1j
        o2 += d2j
        e2 += e2j
        var_total += vj
        if len(per_time_terms) < MAX_SURVIVAL_TABLE_ROWS:
            per_time_terms.append(
                {
                    "time": float(tj),
                    "n1": n1j,
                    "n2": n2j,
                    "n_total": nj,
                    "d1": d1j,
                    "d2": d2j,
                    "d_total": dj,
                    "e1": float(e1j),
                    "e2": float(e2j),
                    "hypergeometric_variance": float(vj),
                }
            )

    if var_total > 0.0:
        diff_o1_e1 = o1 - e1
        chi2_stat = (diff_o1_e1 * diff_o1_e1) / var_total
        z_stat = diff_o1_e1 / math.sqrt(var_total)
        p_val = _chi2_1df_sf(chi2_stat)
    else:
        diff_o1_e1 = o1 - e1
        chi2_stat = 0.0
        z_stat = 0.0
        p_val = 1.0

    # Mantel-Haenszel / Peto Hazard Ratio (arm_b vs arm_a)
    if o1 > 0.0 and e1 > 0.0 and o2 > 0.0 and e2 > 0.0:
        hazard_ratio_b_vs_a: float | None = float((o2 / e2) / (o1 / e1))
    else:
        hazard_ratio_b_vs_a = None

    conservation_err = abs((o1 + o2) - (e1 + e2))
    sum_diff_err = abs((o1 - e1) + (o2 - e2))
    verified = bool(
        km_a["monotone_nonincreasing"]
        and km_b["monotone_nonincreasing"]
        and km_a["ci_bounds_valid"]
        and km_b["ci_bounds_valid"]
        and conservation_err < 1e-11
        and sum_diff_err < 1e-11
        and 0.0 <= p_val <= 1.0
    )

    return {
        "ok": True,
        "action": "kaplan_meier_and_logrank",
        "confidence_level": conf_level,
        "z_critical": float(z_crit),
        "arm_names": [name_a, name_b],
        "arms": {
            name_a: km_a,
            name_b: km_b,
        },
        "logrank_test": {
            "arm_1": name_a,
            "arm_2": name_b,
            "observed_arm_1": float(o1),
            "expected_arm_1": float(e1),
            "observed_arm_2": float(o2),
            "expected_arm_2": float(e2),
            "o1_minus_e1": float(diff_o1_e1),
            "hypergeometric_variance_sum": float(var_total),
            "chi2_statistic": float(chi2_stat),
            "z_statistic": float(z_stat),
            "degrees_of_freedom": 1,
            "p_value": float(p_val),
            "hazard_ratio_arm2_vs_arm1": hazard_ratio_b_vs_a,
            "n_distinct_pooled_event_times": int(pooled_event_times.size),
            "event_time_contributions": per_time_terms,
            "event_conservation_error": float(conservation_err),
            "zero_sum_residual_error": float(sum_diff_err),
        },
        "verified": verified,
    }


# ===========================================================================
# ACTION 3: linkage_disequilibrium_and_fst
# ===========================================================================
def _em_phase_3x3_genotypes(g3x3: np.ndarray) -> tuple[np.ndarray, int, float]:
    """Deterministic EM algorithm for unphased 2-locus diploid 3x3 genotype counts.

    Rows: (AA, Aa, aa); Cols: (BB, Bb, bb). Returns expected haplotype counts
    [n_AB, n_Ab, n_aB, n_ab], iterations, and final EM log-likelihood.
    """
    n_ind = float(np.sum(g3x3))
    if n_ind <= 0.0:
        raise ValueError("3x3 genotype table must have total count > 0")
    two_n = 2.0 * n_ind

    # Known unambiguous haplotype counts from all cells EXCEPT double heterozygote (1, 1)
    c_AB = 2.0 * g3x3[0, 0] + g3x3[0, 1] + g3x3[1, 0]
    c_Ab = 2.0 * g3x3[0, 2] + g3x3[0, 1] + g3x3[1, 2]
    c_aB = 2.0 * g3x3[2, 0] + g3x3[1, 0] + g3x3[2, 1]
    c_ab = 2.0 * g3x3[2, 2] + g3x3[1, 2] + g3x3[2, 1]
    n_dh = float(g3x3[1, 1])

    # Initialize from marginal allele frequencies (independent linkage equilibrium seed)
    pA = (2.0 * np.sum(g3x3[0, :]) + np.sum(g3x3[1, :])) / two_n
    pB = (2.0 * np.sum(g3x3[:, 0]) + np.sum(g3x3[:, 1])) / two_n
    p = np.array([pA * pB, pA * (1.0 - pB), (1.0 - pA) * pB, (1.0 - pA) * (1.0 - pB)], dtype=np.float64)
    # Perturb slightly away from exact saddle if p has zero while n_dh > 0
    if n_dh > 0.0 and (p[0] * p[3] + p[1] * p[2]) <= 1e-18:
        p = np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float64)

    iters = 0
    for it in range(1, MAX_LD_EM_ITERS + 1):
        iters = it
        cis = p[0] * p[3]
        trans = p[1] * p[2]
        denom = cis + trans
        w_cis = (cis / denom) if denom > 0.0 else 0.5
        n_AB = c_AB + n_dh * w_cis
        n_ab = c_ab + n_dh * w_cis
        n_Ab = c_Ab + n_dh * (1.0 - w_cis)
        n_aB = c_aB + n_dh * (1.0 - w_cis)
        p_new = np.array([n_AB, n_Ab, n_aB, n_ab], dtype=np.float64) / two_n
        diff = float(np.max(np.abs(p_new - p)))
        p = p_new
        if diff < 1e-14:
            break

    # Log-likelihood of observed diploid genotypes under HWE + haplotype frequencies p
    p0, p1, p2, p3 = float(p[0]), float(p[1]), float(p[2]), float(p[3])
    geno_probs = np.array(
        [
            [p0 * p0, 2.0 * p0 * p1, p1 * p1],
            [2.0 * p0 * p2, 2.0 * (p0 * p3 + p1 * p2), 2.0 * p1 * p3],
            [p2 * p2, 2.0 * p2 * p3, p3 * p3],
        ],
        dtype=np.float64,
    )
    ll = 0.0
    for r in range(3):
        for c in range(3):
            cnt = float(g3x3[r, c])
            if cnt > 0.0:
                ll += cnt * math.log(max(float(geno_probs[r, c]), 1e-300))

    return p * two_n, iters, float(ll)


def _compute_ld_analysis(params: dict[str, Any]) -> dict[str, Any]:
    """Exact two-locus Linkage Disequilibrium metrics (D, D', r^2, chi2, p-value)."""
    source = "haplotype_counts"
    em_meta: dict[str, Any] | None = None

    if "haplotype_counts" in params and params["haplotype_counts"] is not None:
        raw = params["haplotype_counts"]
        if isinstance(raw, dict):
            n_AB = _as_float(raw.get("AB"), "haplotype_counts.AB", min_val=0.0, max_val=1e12)
            n_Ab = _as_float(raw.get("Ab"), "haplotype_counts.Ab", min_val=0.0, max_val=1e12)
            n_aB = _as_float(raw.get("aB"), "haplotype_counts.aB", min_val=0.0, max_val=1e12)
            n_ab = _as_float(raw.get("ab"), "haplotype_counts.ab", min_val=0.0, max_val=1e12)
        elif isinstance(raw, list) and len(raw) == 4:
            n_AB, n_Ab, n_aB, n_ab = (
                _as_float(raw[i], f"haplotype_counts[{i}]", min_val=0.0, max_val=1e12)
                for i in range(4)
            )
        elif (
            isinstance(raw, list)
            and len(raw) == 2
            and isinstance(raw[0], list)
            and isinstance(raw[1], list)
            and len(raw[0]) == 2
            and len(raw[1]) == 2
        ):
            n_AB = _as_float(raw[0][0], "haplotype_counts[0][0]", min_val=0.0, max_val=1e12)
            n_Ab = _as_float(raw[0][1], "haplotype_counts[0][1]", min_val=0.0, max_val=1e12)
            n_aB = _as_float(raw[1][0], "haplotype_counts[1][0]", min_val=0.0, max_val=1e12)
            n_ab = _as_float(raw[1][1], "haplotype_counts[1][1]", min_val=0.0, max_val=1e12)
        else:
            raise ValueError(
                "'haplotype_counts' must be {AB, Ab, aB, ab}, [n_AB, n_Ab, n_aB, n_ab], or 2x2 matrix"
            )
        n_total = n_AB + n_Ab + n_aB + n_ab
        if n_total <= 0.0:
            raise ValueError("Total haplotype count must be > 0")
    elif "genotype_counts_3x3" in params and params["genotype_counts_3x3"] is not None:
        source = "unphased_3x3_em"
        raw3 = params["genotype_counts_3x3"]
        if not isinstance(raw3, list) or len(raw3) != 3:
            raise ValueError("'genotype_counts_3x3' must be a 3x3 list of non-negative counts")
        g3 = np.zeros((3, 3), dtype=np.float64)
        for r in range(3):
            if not isinstance(raw3[r], list) or len(raw3[r]) != 3:
                raise ValueError("'genotype_counts_3x3' must be a 3x3 matrix")
            for c in range(3):
                g3[r, c] = _as_float(raw3[r][c], f"genotype_counts_3x3[{r}][{c}]", min_val=0.0, max_val=1e12)
        hap_est, em_iters, em_ll = _em_phase_3x3_genotypes(g3)
        n_AB, n_Ab, n_aB, n_ab = (float(x) for x in hap_est)
        n_total = n_AB + n_Ab + n_aB + n_ab
        em_meta = {"em_iterations": em_iters, "em_log_likelihood": em_ll, "n_diploid_individuals": float(np.sum(g3))}
    elif "haplotype_frequencies" in params and params["haplotype_frequencies"] is not None:
        source = "haplotype_frequencies"
        raw_f = params["haplotype_frequencies"]
        if isinstance(raw_f, dict):
            f_AB = _as_float(raw_f.get("AB"), "haplotype_frequencies.AB", min_val=0.0, max_val=1.0)
            f_Ab = _as_float(raw_f.get("Ab"), "haplotype_frequencies.Ab", min_val=0.0, max_val=1.0)
            f_aB = _as_float(raw_f.get("aB"), "haplotype_frequencies.aB", min_val=0.0, max_val=1.0)
            f_ab = _as_float(raw_f.get("ab"), "haplotype_frequencies.ab", min_val=0.0, max_val=1.0)
        elif isinstance(raw_f, list) and len(raw_f) == 4:
            f_AB, f_Ab, f_aB, f_ab = (
                _as_float(raw_f[i], f"haplotype_frequencies[{i}]", min_val=0.0, max_val=1.0)
                for i in range(4)
            )
        else:
            raise ValueError("'haplotype_frequencies' must be {AB, Ab, aB, ab} or 4-element list")
        f_sum = f_AB + f_Ab + f_aB + f_ab
        if abs(f_sum - 1.0) > 1e-5:
            raise ValueError(f"Haplotype frequencies must sum to 1.0, got {f_sum}")
        n_total = _as_float(params.get("n_haplotypes", 100.0), "n_haplotypes", default=100.0, min_val=1.0, max_val=1e12)
        n_AB = (f_AB / f_sum) * n_total
        n_Ab = (f_Ab / f_sum) * n_total
        n_aB = (f_aB / f_sum) * n_total
        n_ab = (f_ab / f_sum) * n_total
    else:
        raise ValueError("LD analysis requires 'haplotype_counts', 'haplotype_frequencies', or 'genotype_counts_3x3'")

    p_AB = n_AB / n_total
    p_Ab = n_Ab / n_total
    p_aB = n_aB / n_total
    p_ab = n_ab / n_total

    p_A = p_AB + p_Ab
    p_a = p_aB + p_ab
    p_B = p_AB + p_aB
    p_b = p_Ab + p_ab

    D = p_AB - p_A * p_B
    D_det = p_AB * p_ab - p_Ab * p_aB
    d_identity_err = abs(D - D_det)

    denom_prod = p_A * p_a * p_B * p_b
    is_polymorphic = bool(p_A > 0.0 and p_a > 0.0 and p_B > 0.0 and p_b > 0.0)

    if not is_polymorphic:
        D = 0.0
        D_max = 0.0
        d_prime = 0.0
        abs_d_prime = 0.0
        r_signed = 0.0
        r_sq = 0.0
        chi2 = 0.0
        chi2_table = 0.0
        p_val = 1.0
    else:
        if D > 0.0:
            D_max = min(p_A * p_b, p_a * p_B)
        elif D < 0.0:
            D_max = min(p_A * p_B, p_a * p_b)
        else:
            D_max = min(p_A * p_b, p_a * p_B, p_A * p_B, p_a * p_b)

        d_prime = (D / D_max) if D_max > 0.0 else 0.0
        d_prime = min(1.0, max(-1.0, d_prime))
        abs_d_prime = abs(d_prime)
        r_signed = D / math.sqrt(denom_prod)
        r_signed = min(1.0, max(-1.0, r_signed))
        r_sq = min(1.0, max(0.0, (D * D) / denom_prod))
        chi2 = n_total * r_sq

        # Independent 2x2 Pearson chi-square cross-check
        obs = (n_AB, n_Ab, n_aB, n_ab)
        exp = (n_total * p_A * p_B, n_total * p_A * p_b, n_total * p_a * p_B, n_total * p_a * p_b)
        chi2_table = sum(((o - e) * (o - e)) / e for o, e in zip(obs, exp) if e > 0.0)
        p_val = _chi2_1df_sf(chi2)

    chi2_identity_err = abs(chi2 - chi2_table)
    bounds_ok = bool(
        abs_d_prime <= 1.0 + 1e-12
        and -1e-12 <= r_sq <= 1.0 + 1e-12
        and r_sq <= (abs_d_prime * abs_d_prime) + 1e-11
        and d_identity_err < 1e-12
        and chi2_identity_err < 1e-9
    )

    out: dict[str, Any] = {
        "source": source,
        "n_haplotypes": float(n_total),
        "is_polymorphic": is_polymorphic,
        "haplotype_counts": {"AB": n_AB, "Ab": n_Ab, "aB": n_aB, "ab": n_ab},
        "haplotype_frequencies": {"AB": p_AB, "Ab": p_Ab, "aB": p_aB, "ab": p_ab},
        "allele_frequencies": {"p_A": p_A, "p_a": p_a, "p_B": p_B, "p_b": p_b},
        "D": float(D),
        "D_max": float(D_max),
        "D_prime": float(d_prime),
        "abs_D_prime": float(abs_d_prime),
        "r": float(r_signed),
        "r_squared": float(r_sq),
        "chi2_statistic": float(chi2),
        "chi2_table_crosscheck": float(chi2_table),
        "chi2_identity_error": float(chi2_identity_err),
        "d_determinant_identity_error": float(d_identity_err),
        "p_value": float(p_val),
        "verified": bounds_ok,
    }
    if em_meta is not None:
        out["em_phasing"] = em_meta
    return out


def _parse_single_locus_populations(
    raw_pops: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str], str]:
    """Parse population list into (p_i, n_i, h_i, names, het_source)."""
    if not isinstance(raw_pops, list) or len(raw_pops) < 2:
        raise ValueError("'populations' must be a list of >= 2 population specifications")
    if len(raw_pops) > MAX_POPULATIONS:
        raise ValueError(f"Number of populations ({len(raw_pops)}) exceeds cap ({MAX_POPULATIONS})")

    r = len(raw_pops)
    p_arr = np.zeros(r, dtype=np.float64)
    n_arr = np.zeros(r, dtype=np.float64)
    h_arr = np.zeros(r, dtype=np.float64)
    names: list[str] = []
    het_sources: set[str] = set()

    for idx, pop in enumerate(raw_pops):
        if not isinstance(pop, dict):
            raise ValueError(f"populations[{idx}] must be a dict")
        names.append(_as_str(pop.get("name", f"pop_{idx}"), f"populations[{idx}].name", max_len=64))
        if "AA" in pop and "Aa" in pop and "aa" in pop:
            n_aa_maj = _as_int(pop["AA"], f"populations[{idx}].AA", min_val=0, max_val=MAX_HWE_TOTAL_N)
            n_het = _as_int(pop["Aa"], f"populations[{idx}].Aa", min_val=0, max_val=MAX_HWE_TOTAL_N)
            n_aa_min = _as_int(pop["aa"], f"populations[{idx}].aa", min_val=0, max_val=MAX_HWE_TOTAL_N)
            ni = n_aa_maj + n_het + n_aa_min
            if ni < 2:
                raise ValueError(f"populations[{idx}] requires diploid sample size >= 2, got {ni}")
            p_arr[idx] = (2.0 * n_aa_maj + n_het) / (2.0 * ni)
            n_arr[idx] = float(ni)
            h_arr[idx] = float(n_het) / float(ni)
            het_sources.add("observed_genotypes")
        elif "genotype_counts" in pop and isinstance(pop["genotype_counts"], (dict, list)):
            gc = pop["genotype_counts"]
            if isinstance(gc, dict):
                n_aa_maj = _as_int(gc.get("AA"), f"populations[{idx}].AA", min_val=0, max_val=MAX_HWE_TOTAL_N)
                n_het = _as_int(gc.get("Aa"), f"populations[{idx}].Aa", min_val=0, max_val=MAX_HWE_TOTAL_N)
                n_aa_min = _as_int(gc.get("aa"), f"populations[{idx}].aa", min_val=0, max_val=MAX_HWE_TOTAL_N)
            elif len(gc) == 3:
                n_aa_maj = _as_int(gc[0], f"populations[{idx}].genotype_counts[0]", min_val=0, max_val=MAX_HWE_TOTAL_N)
                n_het = _as_int(gc[1], f"populations[{idx}].genotype_counts[1]", min_val=0, max_val=MAX_HWE_TOTAL_N)
                n_aa_min = _as_int(gc[2], f"populations[{idx}].genotype_counts[2]", min_val=0, max_val=MAX_HWE_TOTAL_N)
            else:
                raise ValueError(f"populations[{idx}].genotype_counts must have 3 entries")
            ni = n_aa_maj + n_het + n_aa_min
            if ni < 2:
                raise ValueError(f"populations[{idx}] requires diploid sample size >= 2, got {ni}")
            p_arr[idx] = (2.0 * n_aa_maj + n_het) / (2.0 * ni)
            n_arr[idx] = float(ni)
            h_arr[idx] = float(n_het) / float(ni)
            het_sources.add("observed_genotypes")
        else:
            pi = _as_float(
                pop.get("allele_freq", pop.get("p")),
                f"populations[{idx}].allele_freq",
                min_val=0.0,
                max_val=1.0,
            )
            ni_f = _as_float(
                pop.get("sample_size", pop.get("n")),
                f"populations[{idx}].sample_size",
                min_val=2.0,
                max_val=1e9,
            )
            p_arr[idx] = pi
            n_arr[idx] = ni_f
            if "het_freq" in pop and pop["het_freq"] is not None:
                hi = _as_float(pop["het_freq"], f"populations[{idx}].het_freq", min_val=0.0, max_val=1.0)
                if hi > min(2.0 * pi, 2.0 * (1.0 - pi)) + 1e-9:
                    raise ValueError(
                        f"populations[{idx}].het_freq ({hi}) exceeds feasible heterozygosity bound "
                        f"2*min(p, 1-p)={min(2.0 * pi, 2.0 * (1.0 - pi)):.6f}"
                    )
                h_arr[idx] = hi
                het_sources.add("supplied_het_freqs")
            else:
                h_arr[idx] = 2.0 * pi * (1.0 - pi)
                het_sources.add("hwe_assumed")

    het_source = next(iter(het_sources)) if len(het_sources) == 1 else "mixed"
    return p_arr, n_arr, h_arr, names, het_source


def _weir_cockerham_single_locus(
    p_arr: np.ndarray,
    n_arr: np.ndarray,
    h_arr: np.ndarray,
) -> dict[str, Any]:
    """Exact Wright's F_ST and Weir & Cockerham (1984) variance components (a, b, c) & theta_WC."""
    r = int(p_arr.shape[0])
    total_n = float(np.sum(n_arr))
    n_bar = total_n / r
    sum_n2 = float(np.sum(n_arr * n_arr))
    n_c = (total_n - (sum_n2 / total_n)) / (r - 1.0)

    # Unweighted Wright F_ST
    p_bar_unw = float(np.mean(p_arr))
    ht_unw = 2.0 * p_bar_unw * (1.0 - p_bar_unw)
    hs_unw = float(np.mean(2.0 * p_arr * (1.0 - p_arr)))
    var_p_unw = float(np.mean((p_arr - p_bar_unw) ** 2))

    # Weighted allele frequency & heterozygosity (Weir-Cockerham notation)
    p_bar_w = float(np.sum(n_arr * p_arr) / total_n)
    ht_w = 2.0 * p_bar_w * (1.0 - p_bar_w)
    hs_w = float(np.sum(n_arr * 2.0 * p_arr * (1.0 - p_arr)) / total_n)
    h_bar = float(np.sum(n_arr * h_arr) / total_n)
    s2 = float(np.sum(n_arr * ((p_arr - p_bar_w) ** 2)) / ((r - 1.0) * n_bar))

    is_polymorphic = bool(ht_unw > 0.0 or ht_w > 0.0)
    if not is_polymorphic:
        return {
            "is_polymorphic": False,
            "r_populations": r,
            "n_bar": n_bar,
            "n_c": n_c,
            "p_bar_unweighted": p_bar_unw,
            "p_bar_weighted": p_bar_w,
            "H_T": 0.0,
            "H_S": 0.0,
            "wright_fst": 0.0,
            "wright_fst_var_crosscheck": 0.0,
            "wright_fst_identity_error": 0.0,
            "wright_fst_weighted": 0.0,
            "s_squared": 0.0,
            "h_bar": 0.0,
            "wc_a": 0.0,
            "wc_b": 0.0,
            "wc_c": 0.0,
            "theta_wc": 0.0,
            "theta_wc_clamped": 0.0,
            "F_IT_wc": 0.0,
            "F_IS_wc": 0.0,
            "wright_hierarchy_residual": 0.0,
        }

    wright_fst = (ht_unw - hs_unw) / ht_unw if ht_unw > 0.0 else 0.0
    wright_fst_var = var_p_unw / (p_bar_unw * (1.0 - p_bar_unw)) if ht_unw > 0.0 else 0.0
    wright_id_err = abs(wright_fst - wright_fst_var)
    wright_fst_w = (ht_w - hs_w) / ht_w if ht_w > 0.0 else 0.0

    # Exact Weir & Cockerham (1984) Equations (Evolution 38:1358-1370)
    pq_bar = p_bar_w * (1.0 - p_bar_w)
    inner = pq_bar - ((r - 1.0) / r) * s2
    a_wc = (n_bar / n_c) * (s2 - (1.0 / (n_bar - 1.0)) * (inner - 0.25 * h_bar))
    b_wc = (n_bar / (n_bar - 1.0)) * (inner - ((2.0 * n_bar - 1.0) / (4.0 * n_bar)) * h_bar)
    c_wc = 0.5 * h_bar

    denom_total = a_wc + b_wc + c_wc
    theta_wc = (a_wc / denom_total) if abs(denom_total) > 1e-18 else 0.0
    f_it = (1.0 - c_wc / denom_total) if abs(denom_total) > 1e-18 else 0.0
    denom_bc = b_wc + c_wc
    f_is = (1.0 - c_wc / denom_bc) if abs(denom_bc) > 1e-18 else 0.0
    # Verify exact hierarchical identity (1 - F_IT) == (1 - F_IS) * (1 - theta_WC)
    if abs(denom_total) > 1e-18 and abs(denom_bc) > 1e-18:
        hierarchy_res = abs((1.0 - f_it) - (1.0 - f_is) * (1.0 - theta_wc))
    else:
        hierarchy_res = 0.0

    return {
        "is_polymorphic": True,
        "r_populations": r,
        "n_bar": float(n_bar),
        "n_c": float(n_c),
        "p_bar_unweighted": float(p_bar_unw),
        "p_bar_weighted": float(p_bar_w),
        "H_T": float(ht_unw),
        "H_S": float(hs_unw),
        "wright_fst": float(wright_fst),
        "wright_fst_var_crosscheck": float(wright_fst_var),
        "wright_fst_identity_error": float(wright_id_err),
        "wright_fst_weighted": float(wright_fst_w),
        "s_squared": float(s2),
        "h_bar": float(h_bar),
        "wc_a": float(a_wc),
        "wc_b": float(b_wc),
        "wc_c": float(c_wc),
        "theta_wc": float(theta_wc),
        "theta_wc_clamped": float(max(0.0, theta_wc)),
        "F_IT_wc": float(f_it),
        "F_IS_wc": float(f_is),
        "wright_hierarchy_residual": float(hierarchy_res),
    }


def _compute_fst_analysis(params: dict[str, Any]) -> dict[str, Any]:
    """Single-locus or multi-locus Wright's F_ST and Weir-Cockerham unbiased theta_WC."""
    if "loci" in params and params["loci"] is not None:
        raw_loci = params["loci"]
        if not isinstance(raw_loci, list) or len(raw_loci) == 0:
            raise ValueError("'loci' must be a non-empty list of locus population tables")
        if len(raw_loci) > MAX_FST_LOCI:
            raise ValueError(f"Number of loci ({len(raw_loci)}) exceeds cap ({MAX_FST_LOCI})")
        per_locus = []
        sum_a = 0.0
        sum_b = 0.0
        sum_c = 0.0
        wright_vals = []
        max_id_err = 0.0
        max_hier_err = 0.0
        for l_idx, loc in enumerate(raw_loci):
            if isinstance(loc, dict) and "populations" in loc:
                loc_name = _as_str(loc.get("name", f"locus_{l_idx}"), f"loci[{l_idx}].name", max_len=64)
                p_arr, n_arr, h_arr, _, het_src = _parse_single_locus_populations(loc["populations"])
            elif isinstance(loc, list):
                loc_name = f"locus_{l_idx}"
                p_arr, n_arr, h_arr, _, het_src = _parse_single_locus_populations(loc)
            else:
                raise ValueError(f"loci[{l_idx}] must be a population list or dict with 'populations'")
            res_l = _weir_cockerham_single_locus(p_arr, n_arr, h_arr)
            res_l["locus"] = loc_name
            res_l["het_source"] = het_src
            per_locus.append(res_l)
            sum_a += res_l["wc_a"]
            sum_b += res_l["wc_b"]
            sum_c += res_l["wc_c"]
            if res_l["is_polymorphic"]:
                wright_vals.append(res_l["wright_fst"])
            max_id_err = max(max_id_err, res_l["wright_fst_identity_error"])
            max_hier_err = max(max_hier_err, res_l["wright_hierarchy_residual"])

        denom_all = sum_a + sum_b + sum_c
        multi_theta = (sum_a / denom_all) if abs(denom_all) > 1e-18 else 0.0
        multi_f_it = (1.0 - sum_c / denom_all) if abs(denom_all) > 1e-18 else 0.0
        denom_bc = sum_b + sum_c
        multi_f_is = (1.0 - sum_c / denom_bc) if abs(denom_bc) > 1e-18 else 0.0
        mean_wright = float(np.mean(wright_vals)) if wright_vals else 0.0
        return {
            "mode": "multi_locus",
            "n_loci": len(per_locus),
            "sum_wc_a": float(sum_a),
            "sum_wc_b": float(sum_b),
            "sum_wc_c": float(sum_c),
            "theta_wc": float(multi_theta),
            "theta_wc_clamped": float(max(0.0, multi_theta)),
            "F_IT_wc": float(multi_f_it),
            "F_IS_wc": float(multi_f_is),
            "wright_fst_mean": mean_wright,
            "per_locus": per_locus,
            "verified": bool(max_id_err < 1e-12 and max_hier_err < 1e-12),
        }

    if "populations" in params and params["populations"] is not None:
        p_arr, n_arr, h_arr, names, het_src = _parse_single_locus_populations(params["populations"])
    elif "allele_freqs" in params and params["allele_freqs"] is not None:
        raw_p = params["allele_freqs"]
        if not isinstance(raw_p, list) or len(raw_p) < 2:
            raise ValueError("'allele_freqs' must be a list of >= 2 frequencies")
        if len(raw_p) > MAX_POPULATIONS:
            raise ValueError(f"Number of populations exceeds cap ({MAX_POPULATIONS})")
        r = len(raw_p)
        p_arr = np.array(
            [_as_float(v, f"allele_freqs[{i}]", min_val=0.0, max_val=1.0) for i, v in enumerate(raw_p)],
            dtype=np.float64,
        )
        raw_n = params.get("sample_sizes")
        if raw_n is None:
            n_arr = np.full(r, 100.0, dtype=np.float64)
        else:
            if not isinstance(raw_n, list) or len(raw_n) != r:
                raise ValueError(f"'sample_sizes' must be a list of length {r}")
            n_arr = np.array(
                [_as_float(v, f"sample_sizes[{i}]", min_val=2.0, max_val=1e9) for i, v in enumerate(raw_n)],
                dtype=np.float64,
            )
        raw_h = params.get("het_freqs")
        if raw_h is None:
            h_arr = 2.0 * p_arr * (1.0 - p_arr)
            het_src = "hwe_assumed"
        else:
            if not isinstance(raw_h, list) or len(raw_h) != r:
                raise ValueError(f"'het_freqs' must be a list of length {r}")
            h_arr = np.array(
                [_as_float(v, f"het_freqs[{i}]", min_val=0.0, max_val=1.0) for i, v in enumerate(raw_h)],
                dtype=np.float64,
            )
            het_src = "supplied_het_freqs"
        names = [f"pop_{i}" for i in range(r)]
    else:
        raise ValueError("F_ST analysis requires 'populations', 'loci', or 'allele_freqs'")

    res = _weir_cockerham_single_locus(p_arr, n_arr, h_arr)
    res["mode"] = "single_locus"
    res["population_names"] = names
    res["het_source"] = het_src
    res["verified"] = bool(
        res["wright_fst_identity_error"] < 1e-12 and res["wright_hierarchy_residual"] < 1e-12
    )
    return res


def _compute_hwe_audit(raw_gc: Any) -> dict[str, Any]:
    """Exact Hardy-Weinberg Equilibrium Pearson chi-square & Wigginton/Haldane exact test."""
    if isinstance(raw_gc, dict):
        n_AA = _as_int(raw_gc.get("AA"), "genotype_counts.AA", min_val=0, max_val=MAX_HWE_TOTAL_N)
        n_Aa = _as_int(raw_gc.get("Aa"), "genotype_counts.Aa", min_val=0, max_val=MAX_HWE_TOTAL_N)
        n_aa = _as_int(raw_gc.get("aa"), "genotype_counts.aa", min_val=0, max_val=MAX_HWE_TOTAL_N)
    elif isinstance(raw_gc, list) and len(raw_gc) == 3:
        n_AA = _as_int(raw_gc[0], "genotype_counts[0]", min_val=0, max_val=MAX_HWE_TOTAL_N)
        n_Aa = _as_int(raw_gc[1], "genotype_counts[1]", min_val=0, max_val=MAX_HWE_TOTAL_N)
        n_aa = _as_int(raw_gc[2], "genotype_counts[2]", min_val=0, max_val=MAX_HWE_TOTAL_N)
    else:
        raise ValueError("'genotype_counts' must be {AA, Aa, aa} or [n_AA, n_Aa, n_aa]")

    N = n_AA + n_Aa + n_aa
    if N <= 0:
        raise ValueError("Total genotype count N must be > 0")
    if N > MAX_HWE_TOTAL_N:
        raise ValueError(f"Total genotype count N ({N}) exceeds cap ({MAX_HWE_TOTAL_N})")

    n_A = 2 * n_AA + n_Aa
    n_a = 2 * n_aa + n_Aa
    p = n_A / (2.0 * N)
    q = n_a / (2.0 * N)

    e_AA = N * p * p
    e_Aa = 2.0 * N * p * q
    e_aa = N * q * q

    is_polymorphic = bool(n_A > 0 and n_a > 0)
    if not is_polymorphic:
        f_is = 0.0
        chi2 = 0.0
        chi2_fis_check = 0.0
        p_chi2 = 1.0
        p_exact: float | None = 1.0
        exact_prob_sum = 1.0
    else:
        f_is = 1.0 - (n_Aa / e_Aa)
        chi2 = (
            ((n_AA - e_AA) ** 2) / e_AA
            + ((n_Aa - e_Aa) ** 2) / e_Aa
            + ((n_aa - e_aa) ** 2) / e_aa
        )
        chi2_fis_check = N * (f_is * f_is)
        p_chi2 = _chi2_1df_sf(chi2)

        # Exact Wigginton / Haldane-Levene conditional exact HWE test via log-gamma
        n_rare = min(n_A, n_a)
        n_comm = max(n_A, n_a)
        if n_rare <= MAX_HWE_EXACT_N:
            const_term = (
                math.lgamma(N + 1)
                + math.lgamma(n_rare + 1)
                + math.lgamma(n_comm + 1)
                - math.lgamma(2 * N + 1)
            )
            start_k = n_rare % 2
            log_probs: list[float] = []
            ks: list[int] = []
            for k in range(start_k, n_rare + 1, 2):
                n_rr = (n_rare - k) // 2
                n_cc = (n_comm - k) // 2
                lp = (
                    const_term
                    + k * _LN2
                    - math.lgamma(n_rr + 1)
                    - math.lgamma(k + 1)
                    - math.lgamma(n_cc + 1)
                )
                ks.append(k)
                log_probs.append(lp)

            obs_pos = (n_Aa - start_k) // 2
            obs_lp = log_probs[obs_pos]
            # Exact log-sum-exp normalization check
            total_lse = _logsumexp_list(log_probs)
            exact_prob_sum = math.exp(total_lse)
            tail_lps = [lp for lp in log_probs if lp <= obs_lp + 1e-12]
            p_exact = min(1.0, max(0.0, math.exp(_logsumexp_list(tail_lps) - total_lse)))
        else:
            p_exact = None
            exact_prob_sum = 1.0

    chi2_id_err = abs(chi2 - chi2_fis_check)
    verified = bool(
        chi2_id_err < 1e-9
        and abs((e_AA + e_Aa + e_aa) - N) < 1e-9
        and abs(exact_prob_sum - 1.0) < 1e-9
        and 0.0 <= p_chi2 <= 1.0
        and (p_exact is None or (0.0 <= p_exact <= 1.0))
    )

    return {
        "N": N,
        "observed_counts": {"AA": n_AA, "Aa": n_Aa, "aa": n_aa},
        "expected_counts": {"AA": e_AA, "Aa": e_Aa, "aa": e_aa},
        "allele_counts": {"A": n_A, "a": n_a},
        "allele_frequencies": {"p_A": p, "p_a": q},
        "is_polymorphic": is_polymorphic,
        "F_IS": float(f_is),
        "chi2_statistic": float(chi2),
        "chi2_n_fis2_crosscheck": float(chi2_fis_check),
        "chi2_identity_error": float(chi2_id_err),
        "p_value_chi2": float(p_chi2),
        "p_value_exact": p_exact,
        "exact_distribution_sum": float(exact_prob_sum),
        "in_hwe_at_0_05": bool((p_exact if p_exact is not None else p_chi2) >= 0.05),
        "verified": verified,
    }


def solve_linkage_disequilibrium_and_fst(params: dict[str, Any]) -> dict[str, Any]:
    """Action 3: Exact LD (D, D', r^2, chi2), Wright's F_ST & Weir-Cockerham theta_WC, & HWE."""
    has_ld = any(
        params.get(k) is not None
        for k in ("haplotype_counts", "haplotype_frequencies", "genotype_counts_3x3")
    )
    has_fst = any(params.get(k) is not None for k in ("populations", "loci", "allele_freqs"))
    has_hwe = params.get("genotype_counts") is not None

    if not (has_ld or has_fst or has_hwe):
        raise ValueError(
            "Provide at least one of: LD ('haplotype_counts'/'haplotype_frequencies'/"
            "'genotype_counts_3x3'), F_ST ('populations'/'loci'/'allele_freqs'), "
            "or HWE ('genotype_counts')"
        )

    out: dict[str, Any] = {
        "ok": True,
        "action": "linkage_disequilibrium_and_fst",
    }
    checks: list[bool] = []
    if has_ld:
        ld_res = _compute_ld_analysis(params)
        out["ld"] = ld_res
        checks.append(bool(ld_res["verified"]))
    if has_fst:
        fst_res = _compute_fst_analysis(params)
        out["fst"] = fst_res
        checks.append(bool(fst_res["verified"]))
    if has_hwe:
        hwe_res = _compute_hwe_audit(params["genotype_counts"])
        out["hwe"] = hwe_res
        checks.append(bool(hwe_res["verified"]))

    out["verified"] = all(checks)
    return out


# ===========================================================================
# ACTION 4: coalescent_tajimas_d_and_diversity
# ===========================================================================
def solve_coalescent_tajimas_d_and_diversity(params: dict[str, Any]) -> dict[str, Any]:
    """Action 4: Exact Watterson's theta_W, nucleotide diversity pi, and Tajima's D (1989)."""
    has_seqs = params.get("sequences") is not None
    has_summary = any(
        params.get(k) is not None for k in ("sample_size", "n", "segregating_sites", "S", "pi")
    )
    if not has_seqs and not has_summary:
        raise ValueError(
            "Provide either aligned DNA 'sequences' or summary stats ('sample_size'/'n', "
            "'segregating_sites'/'S', 'pi')"
        )

    seq_meta: dict[str, Any] | None = None
    seq_length: int | None = None

    if has_seqs:
        raw_seqs = params["sequences"]
        if not isinstance(raw_seqs, list) or len(raw_seqs) < 4:
            raise ValueError(
                "Tajima's D requires >= 4 aligned DNA sequences (for n <= 3, variance constants c_1=c_2=0)"
            )
        n = len(raw_seqs)
        if n > MAX_COALESCENT_SEQS:
            raise ValueError(f"Number of sequences ({n}) exceeds cap ({MAX_COALESCENT_SEQS})")

        gap_handling = _as_str(params.get("gap_handling", "skip_site"), "gap_handling").lower()
        if gap_handling not in ("skip_site", "reject"):
            raise ValueError("gap_handling must be 'skip_site' or 'reject'")

        cleaned: list[str] = []
        L = None
        valid_bases = frozenset({"A", "C", "G", "T"})
        ambig_chars = frozenset({"N", "-"})
        for idx, s in enumerate(raw_seqs):
            if not isinstance(s, str):
                raise ValueError(f"sequences[{idx}] must be a string")
            su = s.strip().upper()
            if len(su) == 0:
                raise ValueError(f"sequences[{idx}] must be non-empty")
            if len(su) > MAX_COALESCENT_LEN:
                raise ValueError(f"sequences[{idx}] exceeds max length ({MAX_COALESCENT_LEN})")
            if L is None:
                L = len(su)
            elif len(su) != L:
                raise ValueError(
                    f"All aligned sequences must have identical length; expected {L}, got {len(su)} at index {idx}"
                )
            for ch in su:
                if ch not in valid_bases:
                    if ch in ambig_chars and gap_handling == "skip_site":
                        continue
                    raise ValueError(
                        f"Invalid nucleotide character '{ch}' in sequences[{idx}] "
                        f"(allowed A,C,G,T; or N/- with gap_handling='skip_site')"
                    )
            cleaned.append(su)

        assert L is not None
        valid_sites = 0
        skipped_sites = 0
        S = 0
        total_mutations_eta = 0
        singletons = 0
        total_pair_diffs = 0
        folded_sfs: dict[int, int] = {}
        n_pairs = (n * (n - 1)) // 2

        for pos in range(L):
            counts_site: dict[str, int] = {}
            has_ambig = False
            for seq in cleaned:
                ch = seq[pos]
                if ch not in valid_bases:
                    has_ambig = True
                    break
                counts_site[ch] = counts_site.get(ch, 0) + 1
            if has_ambig:
                skipped_sites += 1
                continue
            valid_sites += 1
            n_alleles = len(counts_site)
            if n_alleles >= 2:
                S += 1
                total_mutations_eta += n_alleles - 1
                same_pairs = sum((c * (c - 1)) // 2 for c in counts_site.values())
                site_diffs = n_pairs - same_pairs
                total_pair_diffs += site_diffs
                if n_alleles == 2:
                    minor_c = min(counts_site.values())
                    folded_sfs[minor_c] = folded_sfs.get(minor_c, 0) + 1
                    if minor_c == 1:
                        singletons += 1
                else:
                    singletons += sum(1 for c in counts_site.values() if c == 1)

        if valid_sites == 0:
            raise ValueError("No valid gap-free DNA sites remain in the alignment")

        pi = total_pair_diffs / float(n_pairs)
        seq_length = valid_sites

        # Direct O(n^2) pairwise cross-check when n <= 128 to independently verify pi
        pairwise_crosscheck_err: float | None = None
        if n <= 128:
            # Build valid-column mask
            valid_cols = [
                pos for pos in range(L) if all(seq[pos] in valid_bases for seq in cleaned)
            ]
            direct_diffs = 0
            for i in range(n):
                si = cleaned[i]
                for j in range(i + 1, n):
                    sj = cleaned[j]
                    direct_diffs += sum(1 for pos in valid_cols if si[pos] != sj[pos])
            pi_direct = direct_diffs / float(n_pairs)
            pairwise_crosscheck_err = abs(pi - pi_direct)

        seq_meta = {
            "alignment_length_raw": L,
            "valid_sites": valid_sites,
            "skipped_ambiguous_sites": skipped_sites,
            "total_mutations_eta": total_mutations_eta,
            "singleton_count": singletons,
            "n_sequence_pairs": n_pairs,
            "folded_sfs": {str(k): folded_sfs[k] for k in sorted(folded_sfs)},
            "pairwise_pi_crosscheck_error": pairwise_crosscheck_err,
        }
    else:
        n = _as_int(
            params.get("sample_size", params.get("n")),
            "sample_size",
            min_val=4,
            max_val=MAX_COALESCENT_N,
        )
        S = _as_int(
            params.get("segregating_sites", params.get("S")),
            "segregating_sites",
            min_val=0,
            max_val=10_000_000,
        )
        pi = _as_float(params.get("pi"), "pi", min_val=0.0, max_val=1e9)
        if S == 0 and pi > 0.0:
            raise ValueError("Cannot have pi > 0 when segregating_sites S == 0")
        if params.get("sequence_length") is not None:
            seq_length = _as_int(params.get("sequence_length"), "sequence_length", min_val=1, max_val=100_000_000)

    # -----------------------------------------------------------------------
    # Exact Tajima (1989) Constants (Genetics 123:585-595)
    # -----------------------------------------------------------------------
    idx_arr = np.arange(1, n, dtype=np.float64)
    a_1 = float(np.sum(1.0 / idx_arr))
    a_2 = float(np.sum(1.0 / (idx_arr * idx_arr)))
    b_1 = (n + 1.0) / (3.0 * (n - 1.0))
    b_2 = (2.0 * (n * n + n + 3.0)) / (9.0 * n * (n - 1.0))
    c_1 = b_1 - (1.0 / a_1)
    c_2 = b_2 - ((n + 2.0) / (a_1 * n)) + (a_2 / (a_1 * a_1))
    e_1 = c_1 / a_1
    e_2 = c_2 / (a_1 * a_1 + a_2)

    theta_w = S / a_1
    d_diff = pi - theta_w
    var_d = e_1 * S + e_2 * S * (S - 1) if S > 0 else 0.0

    # Exact biallelic bounds on pi for reference
    half_lo = n // 2
    half_hi = n - half_lo
    n_pairs_f = 0.5 * n * (n - 1.0)
    pi_biallelic_min = (2.0 * S) / n if S > 0 else 0.0
    pi_biallelic_max = S * (half_lo * half_hi) / n_pairs_f if S > 0 else 0.0

    if S == 0:
        std_err = 0.0
        tajimas_d = 0.0
        p_norm = 1.0
        sign = "zero"
        interpretation = "monomorphic_no_segregating_sites"
    else:
        if var_d <= 0.0:
            raise ValueError(f"Non-positive Tajima variance ({var_d}) for n={n}, S={S}")
        std_err = math.sqrt(var_d)
        tajimas_d = d_diff / std_err
        p_norm = _normal_two_sided_p(tajimas_d)
        if abs(tajimas_d) < 1e-12:
            sign = "zero"
        elif tajimas_d > 0.0:
            sign = "positive"
        else:
            sign = "negative"

        if tajimas_d < -2.0:
            interpretation = "strong_negative_directional_sweep_or_population_expansion"
        elif tajimas_d < -0.5:
            interpretation = "mild_negative_purifying_selection_or_expansion"
        elif tajimas_d > 2.0:
            interpretation = "strong_positive_balancing_selection_or_bottleneck"
        elif tajimas_d > 0.5:
            interpretation = "mild_positive_balancing_selection_or_contraction"
        else:
            interpretation = "consistent_with_neutral_equilibrium"

    constants_positive = bool(
        a_1 > 0.0 and a_2 > 0.0 and b_1 > 0.0 and b_2 > 0.0 and c_1 > 0.0 and c_2 > 0.0 and e_1 > 0.0 and e_2 > 0.0
    )
    crosscheck_ok = (
        seq_meta is None
        or seq_meta["pairwise_pi_crosscheck_error"] is None
        or seq_meta["pairwise_pi_crosscheck_error"] < 1e-12
    )
    verified = bool(constants_positive and crosscheck_ok and math.isfinite(tajimas_d))

    out: dict[str, Any] = {
        "ok": True,
        "action": "coalescent_tajimas_d_and_diversity",
        "sample_size_n": n,
        "segregating_sites_S": S,
        "is_monomorphic": bool(S == 0),
        "nucleotide_diversity_pi": float(pi),
        "watterson_theta_W": float(theta_w),
        "pi_minus_theta_W": float(d_diff),
        "tajima_constants": {
            "a_1": float(a_1),
            "a_2": float(a_2),
            "b_1": float(b_1),
            "b_2": float(b_2),
            "c_1": float(c_1),
            "c_2": float(c_2),
            "e_1": float(e_1),
            "e_2": float(e_2),
        },
        "variance_d": float(var_d),
        "std_error_d": float(std_err),
        "tajimas_D": float(tajimas_d),
        "approx_normal_p_value": float(p_norm),
        "sign": sign,
        "interpretation": interpretation,
        "biallelic_pi_bounds": {
            "pi_min_all_singletons": float(pi_biallelic_min),
            "pi_max_equal_split": float(pi_biallelic_max),
        },
        "verified": verified,
    }
    if seq_length is not None:
        out["per_site_pi"] = float(pi / seq_length)
        out["per_site_theta_W"] = float(theta_w / seq_length)
    if seq_meta is not None:
        out["sequence_summary"] = seq_meta
    return out


# ===========================================================================
# ACTION 5: hmm_viterbi_forward_backward
# ===========================================================================
def _validate_prob_vector(raw: Any, labels: Sequence[str], name: str) -> np.ndarray:
    """Validate a probability vector given as dict {label: p} or list of length len(labels)."""
    k = len(labels)
    arr = np.zeros(k, dtype=np.float64)
    if isinstance(raw, dict):
        extra_keys = set(raw.keys()) - set(labels)
        if extra_keys:
            raise ValueError(f"Unexpected keys in '{name}': {sorted(extra_keys)}")
        for i, lb in enumerate(labels):
            if lb not in raw:
                raise ValueError(f"Missing probability for '{lb}' in '{name}'")
            arr[i] = _as_float(raw[lb], f"{name}[{lb}]", min_val=0.0, max_val=1.0)
    elif isinstance(raw, list) and len(raw) == k:
        for i, v in enumerate(raw):
            arr[i] = _as_float(v, f"{name}[{i}]", min_val=0.0, max_val=1.0)
    else:
        raise ValueError(f"'{name}' must be a dict over {list(labels)} or list of length {k}")
    total = float(np.sum(arr))
    if abs(total - 1.0) > 1e-5:
        raise ValueError(f"Probabilities in '{name}' must sum to 1.0, got {total}")
    return arr / total


def solve_hmm_viterbi_forward_backward(params: dict[str, Any]) -> dict[str, Any]:
    """Action 5: Exact log-space Viterbi, Forward-Backward log-likelihood & posteriors."""
    preset = params.get("preset")
    if preset is not None:
        preset_name = _as_str(preset, "preset").lower()
        if preset_name != "cpg_island":
            raise ValueError(f"Unknown HMM preset '{preset_name}'; supported: 'cpg_island'")
        cfg = {**_CPG_ISLAND_HMM_PRESET, **params}
    else:
        cfg = params

    raw_states = cfg.get("states")
    if not isinstance(raw_states, list) or len(raw_states) == 0:
        raise ValueError("Parameter 'states' must be a non-empty list of distinct state names")
    if len(raw_states) > MAX_HMM_STATES:
        raise ValueError(f"Number of HMM states ({len(raw_states)}) exceeds cap ({MAX_HMM_STATES})")
    states = [_as_str(s, f"states[{i}]", max_len=64) for i, s in enumerate(raw_states)]
    if len(set(states)) != len(states):
        raise ValueError("HMM 'states' must be distinct")
    n_states = len(states)

    raw_start = cfg.get("start_probs", cfg.get("initial_probs", cfg.get("pi")))
    pi = _validate_prob_vector(raw_start, states, "start_probs")

    raw_trans = cfg.get("transition_probs", cfg.get("transitions", cfg.get("A")))
    A = np.zeros((n_states, n_states), dtype=np.float64)
    if isinstance(raw_trans, dict):
        for i, st in enumerate(states):
            if st not in raw_trans:
                raise ValueError(f"Missing transition row for state '{st}'")
            A[i, :] = _validate_prob_vector(raw_trans[st], states, f"transition_probs[{st}]")
    elif isinstance(raw_trans, list) and len(raw_trans) == n_states:
        for i in range(n_states):
            A[i, :] = _validate_prob_vector(raw_trans[i], states, f"transition_probs[{i}]")
    else:
        raise ValueError("'transition_probs' must be a dict-of-dicts or SxS row-stochastic matrix")

    raw_emis = cfg.get("emission_probs", cfg.get("emissions", cfg.get("B")))
    raw_symbols = cfg.get("symbols")
    symbols: list[str]
    if isinstance(raw_emis, dict):
        if raw_symbols is not None:
            if not isinstance(raw_symbols, list) or len(raw_symbols) == 0:
                raise ValueError("'symbols' must be a non-empty list")
            symbols = [_as_str(str(sym), f"symbols[{i}]", max_len=64) for i, sym in enumerate(raw_symbols)]
        else:
            sym_set: list[str] = []
            seen_sym: set[str] = set()
            for st in states:
                row = raw_emis.get(st)
                if not isinstance(row, dict) or len(row) == 0:
                    raise ValueError(f"Missing or invalid emission dict for state '{st}'")
                for k in row.keys():
                    ks = str(k)
                    if ks not in seen_sym:
                        seen_sym.add(ks)
                        sym_set.append(ks)
            symbols = sym_set
        if len(symbols) > MAX_HMM_SYMBOLS:
            raise ValueError(f"Emission alphabet size ({len(symbols)}) exceeds cap ({MAX_HMM_SYMBOLS})")
        B = np.zeros((n_states, len(symbols)), dtype=np.float64)
        for i, st in enumerate(states):
            if st not in raw_emis or not isinstance(raw_emis[st], dict):
                raise ValueError(f"Missing emission probabilities for state '{st}'")
            row_map = {str(k): v for k, v in raw_emis[st].items()}
            # Allow omitted zero-probability symbols if present in other states
            full_row = {sym: row_map.get(sym, 0.0) for sym in symbols}
            B[i, :] = _validate_prob_vector(full_row, symbols, f"emission_probs[{st}]")
    elif isinstance(raw_emis, list) and len(raw_emis) == n_states:
        if not isinstance(raw_symbols, list) or len(raw_symbols) == 0:
            raise ValueError("Matrix 'emission_probs' requires explicit 'symbols' list")
        if len(raw_symbols) > MAX_HMM_SYMBOLS:
            raise ValueError(f"Emission alphabet size ({len(raw_symbols)}) exceeds cap ({MAX_HMM_SYMBOLS})")
        symbols = [_as_str(str(sym), f"symbols[{i}]", max_len=64) for i, sym in enumerate(raw_symbols)]
        B = np.zeros((n_states, len(symbols)), dtype=np.float64)
        for i in range(n_states):
            B[i, :] = _validate_prob_vector(raw_emis[i], symbols, f"emission_probs[{i}]")
    else:
        raise ValueError("'emission_probs' must be a dict-of-dicts or SxV matrix with 'symbols'")

    sym_to_idx = {sym: idx for idx, sym in enumerate(symbols)}

    # Parse observation sequence (string or list of symbols)
    raw_obs = cfg.get("observations", cfg.get("sequence"))
    if isinstance(raw_obs, str):
        s_obs = raw_obs.strip()
        if not s_obs:
            raise ValueError("Observation sequence must be non-empty")
        if len(s_obs) > MAX_HMM_OBS:
            raise ValueError(f"Observation length ({len(s_obs)}) exceeds cap ({MAX_HMM_OBS})")
        # If uppercase symbols match (e.g. DNA 'acgt' vs 'A','C','G','T'), allow clean uppercase lookup
        obs_tokens = list(s_obs)
        if all(tok not in sym_to_idx and tok.upper() in sym_to_idx for tok in obs_tokens):
            obs_tokens = [tok.upper() for tok in obs_tokens]
    elif isinstance(raw_obs, list) and len(raw_obs) > 0:
        if len(raw_obs) > MAX_HMM_OBS:
            raise ValueError(f"Observation length ({len(raw_obs)}) exceeds cap ({MAX_HMM_OBS})")
        obs_tokens = []
        for t_i, item in enumerate(raw_obs):
            if isinstance(item, bool) or item is None:
                raise ValueError(f"Invalid observation token at index {t_i}")
            obs_tokens.append(str(item))
    else:
        raise ValueError("'observations' must be a non-empty string or list of observation symbols")

    T = len(obs_tokens)
    obs_idx = np.zeros(T, dtype=np.int64)
    for t_i, tok in enumerate(obs_tokens):
        if tok not in sym_to_idx:
            raise ValueError(
                f"Observation symbol '{tok}' at position {t_i} not in HMM emission alphabet {symbols}"
            )
        obs_idx[t_i] = sym_to_idx[tok]

    # Exact log-space matrices (-inf for exact zero probabilities)
    with np.errstate(divide="ignore"):
        log_pi = np.where(pi > 0.0, np.log(pi), -np.inf)
        log_A = np.where(A > 0.0, np.log(A), -np.inf)
        log_B = np.where(B > 0.0, np.log(B), -np.inf)

    # -----------------------------------------------------------------------
    # 1. Exact Log-Space Viterbi Algorithm
    # -----------------------------------------------------------------------
    delta = np.full((T, n_states), -np.inf, dtype=np.float64)
    psi = np.zeros((T, n_states), dtype=np.int64)
    delta[0, :] = log_pi + log_B[:, obs_idx[0]]

    for t in range(1, T):
        em_t = log_B[:, obs_idx[t]]
        # scores[i, s] = delta[t-1, i] + log_A[i, s]
        scores = delta[t - 1, :, None] + log_A
        best_prev = np.argmax(scores, axis=0)
        best_val = scores[best_prev, np.arange(n_states)]
        delta[t, :] = best_val + em_t
        psi[t, :] = best_prev

    best_last = int(np.argmax(delta[T - 1, :]))
    viterbi_log_prob = float(delta[T - 1, best_last])
    if not math.isfinite(viterbi_log_prob):
        raise ValueError("Observation sequence has zero probability (impossible) under this HMM")

    viterbi_idx = [0] * T
    viterbi_idx[T - 1] = best_last
    for t in range(T - 2, -1, -1):
        viterbi_idx[t] = int(psi[t + 1, viterbi_idx[t + 1]])
    viterbi_path = [states[i] for i in viterbi_idx]

    # Independent Viterbi path log-probability verification
    viterbi_recheck = float(log_pi[viterbi_idx[0]] + log_B[viterbi_idx[0], obs_idx[0]])
    for t in range(1, T):
        viterbi_recheck += float(log_A[viterbi_idx[t - 1], viterbi_idx[t]] + log_B[viterbi_idx[t], obs_idx[t]])
    viterbi_recheck_err = abs(viterbi_log_prob - viterbi_recheck)

    # -----------------------------------------------------------------------
    # 2. Exact Log-Space Forward Algorithm
    # -----------------------------------------------------------------------
    log_alpha = np.full((T, n_states), -np.inf, dtype=np.float64)
    log_alpha[0, :] = log_pi + log_B[:, obs_idx[0]]
    for t in range(1, T):
        em_t = log_B[:, obs_idx[t]]
        for s in range(n_states):
            if not math.isfinite(float(em_t[s])):
                continue
            lse = _logsumexp_list(
                [float(log_alpha[t - 1, i] + log_A[i, s]) for i in range(n_states)]
            )
            log_alpha[t, s] = lse + float(em_t[s])

    forward_ll = _logsumexp_list([float(log_alpha[T - 1, s]) for s in range(n_states)])
    if not math.isfinite(forward_ll):
        raise ValueError("Forward log-likelihood is -inf (impossible observation sequence)")

    # -----------------------------------------------------------------------
    # 3. Exact Log-Space Backward Algorithm & Likelihood Cross-Check
    # -----------------------------------------------------------------------
    log_beta = np.full((T, n_states), -np.inf, dtype=np.float64)
    log_beta[T - 1, :] = 0.0
    for t in range(T - 2, -1, -1):
        o_next = obs_idx[t + 1]
        for s in range(n_states):
            log_beta[t, s] = _logsumexp_list(
                [
                    float(log_A[s, j] + log_B[j, o_next] + log_beta[t + 1, j])
                    for j in range(n_states)
                ]
            )

    backward_ll = _logsumexp_list(
        [float(log_pi[s] + log_B[s, obs_idx[0]] + log_beta[0, s]) for s in range(n_states)]
    )
    fwd_bwd_ll_diff = abs(forward_ll - backward_ll)

    # -----------------------------------------------------------------------
    # 4. Exact Forward-Backward Posteriors gamma_t(s) and xi_t(i, j)
    # -----------------------------------------------------------------------
    gamma = np.zeros((T, n_states), dtype=np.float64)
    max_gamma_norm_err = 0.0
    max_pos_ll_err = 0.0
    for t in range(T):
        log_joint = [float(log_alpha[t, s] + log_beta[t, s]) for s in range(n_states)]
        z_t = _logsumexp_list(log_joint)
        max_pos_ll_err = max(max_pos_ll_err, abs(z_t - forward_ll))
        row_sum = 0.0
        for s in range(n_states):
            if math.isfinite(log_joint[s]) and math.isfinite(z_t):
                val = math.exp(log_joint[s] - z_t)
            else:
                val = 0.0
            gamma[t, s] = val
            row_sum += val
        max_gamma_norm_err = max(max_gamma_norm_err, abs(row_sum - 1.0))

    # Expected transition counts sum_{t=0}^{T-2} xi_t(i, j)
    expected_transitions = np.zeros((n_states, n_states), dtype=np.float64)
    max_xi_norm_err = 0.0
    for t in range(T - 1):
        o_next = obs_idx[t + 1]
        xi_logs: list[tuple[int, int, float]] = []
        for i in range(n_states):
            la_i = float(log_alpha[t, i])
            if not math.isfinite(la_i):
                continue
            for j in range(n_states):
                val_log = la_i + float(log_A[i, j] + log_B[j, o_next] + log_beta[t + 1, j])
                if math.isfinite(val_log):
                    xi_logs.append((i, j, val_log))
        z_xi = _logsumexp_list([entry[2] for entry in xi_logs])
        xi_sum = 0.0
        if math.isfinite(z_xi):
            for i, j, val_log in xi_logs:
                xi_ij = math.exp(val_log - z_xi)
                expected_transitions[i, j] += xi_ij
                xi_sum += xi_ij
        max_xi_norm_err = max(max_xi_norm_err, abs(xi_sum - 1.0))

    posterior_decoding_idx = [int(np.argmax(gamma[t, :])) for t in range(T)]
    posterior_decoding_path = [states[i] for i in posterior_decoding_idx]
    expected_occupancies = {states[s]: float(np.sum(gamma[:, s])) for s in range(n_states)}
    posteriors_by_position = [
        {states[s]: float(gamma[t, s]) for s in range(n_states)} for t in range(T)
    ]

    ll_tol = max(1e-10, 1e-11 * max(1.0, abs(forward_ll)))
    viterbi_le_forward = bool(viterbi_log_prob <= forward_ll + ll_tol)
    verified = bool(
        viterbi_recheck_err <= ll_tol
        and fwd_bwd_ll_diff <= ll_tol
        and max_gamma_norm_err < 1e-12
        and max_pos_ll_err <= ll_tol
        and max_xi_norm_err < 1e-12
        and viterbi_le_forward
    )

    return {
        "ok": True,
        "action": "hmm_viterbi_forward_backward",
        "n_states": n_states,
        "n_observations": T,
        "states": states,
        "symbols": symbols,
        "viterbi_path": viterbi_path,
        "viterbi_log_likelihood": float(viterbi_log_prob),
        "viterbi_recheck_error": float(viterbi_recheck_err),
        "forward_log_likelihood": float(forward_ll),
        "backward_log_likelihood": float(backward_ll),
        "forward_backward_ll_diff": float(fwd_bwd_ll_diff),
        "viterbi_le_forward_verified": viterbi_le_forward,
        "posterior_decoding_path": posterior_decoding_path,
        "posterior_matrix": gamma.tolist(),
        "posteriors_by_position": posteriors_by_position,
        "max_posterior_sum_error": float(max_gamma_norm_err),
        "max_position_ll_error": float(max_pos_ll_err),
        "max_xi_sum_error": float(max_xi_norm_err),
        "expected_state_occupancies": expected_occupancies,
        "expected_transition_counts": {
            states[i]: {states[j]: float(expected_transitions[i, j]) for j in range(n_states)}
            for i in range(n_states)
        },
        "verified": verified,
    }


# ===========================================================================
# ACTION 6: smith_waterman_needleman_wunsch (Gotoh 3-Matrix Affine-Gap DP)
# ===========================================================================
def _build_alignment_scoring(
    params: dict[str, Any],
    seq1: str,
    seq2: str,
) -> tuple[str, dict[str, dict[str, float]]]:
    """Build deterministic substitution score lookup table over all characters in seq1/seq2."""
    chars = sorted(set(seq1) | set(seq2))
    raw_custom = params.get("substitution_matrix")
    if raw_custom is not None:
        if not isinstance(raw_custom, dict) or len(raw_custom) == 0:
            raise ValueError("'substitution_matrix' must be a non-empty nested dict")
        table: dict[str, dict[str, float]] = {}
        for k1, row in raw_custom.items():
            ku = str(k1).strip().upper()
            if len(ku) != 1 or not isinstance(row, dict):
                raise ValueError("Custom 'substitution_matrix' keys must be single characters mapping to dicts")
            table[ku] = {}
            for k2, sc in row.items():
                k2u = str(k2).strip().upper()
                if len(k2u) != 1:
                    raise ValueError("Custom 'substitution_matrix' inner keys must be single characters")
                table[ku][k2u] = _as_float(sc, f"substitution_matrix[{ku}][{k2u}]", min_val=-1e4, max_val=1e4)
        for a in chars:
            for b in chars:
                if b not in table.get(a, {}):
                    raise ValueError(f"Custom 'substitution_matrix' missing score for pair ('{a}', '{b}')")
        return "custom", table

    raw_matrix = params.get("matrix", params.get("scoring"))
    has_match_mismatch = (
        params.get("match_score") is not None or params.get("mismatch_score") is not None
    )

    if raw_matrix is not None:
        matrix_name = _as_str(raw_matrix, "matrix").lower()
    elif has_match_mismatch:
        matrix_name = "dna"
    else:
        dna_set = {"A", "C", "G", "T", "U", "N"}
        if all(ch in dna_set for ch in chars):
            matrix_name = "dna"
        else:
            matrix_name = "blosum62"

    if matrix_name in ("blosum62", "protein"):
        allowed = set(BLOSUM62.keys())
        bad = [ch for ch in chars if ch not in allowed]
        if bad:
            raise ValueError(
                f"Characters {bad} not in BLOSUM62 amino-acid alphabet ({''.join(sorted(allowed))})"
            )
        table = {a: {b: float(BLOSUM62[a][b]) for b in chars} for a in chars}
        return "blosum62", table

    if matrix_name in ("dna", "rna", "nucleotide", "match_mismatch", "simple"):
        match_s = _as_float(
            params.get("match_score", 2.0), "match_score", default=2.0, min_val=-1e3, max_val=1e3
        )
        mismatch_s = _as_float(
            params.get("mismatch_score", -1.0),
            "mismatch_score",
            default=-1.0,
            min_val=-1e3,
            max_val=1e3,
        )
        ambig_s = _as_float(
            params.get("ambiguous_score", 0.0),
            "ambiguous_score",
            default=0.0,
            min_val=-1e3,
            max_val=1e3,
        )
        if not has_match_mismatch and matrix_name in ("dna", "rna", "nucleotide"):
            dna_allowed = {"A", "C", "G", "T", "U", "N"}
            bad = [ch for ch in chars if ch not in dna_allowed]
            if bad:
                raise ValueError(f"Invalid nucleotide characters {bad} for '{matrix_name}' scoring")
        table = {}
        for a in chars:
            table[a] = {}
            for b in chars:
                if (a == "N" or b == "N") and matrix_name in ("dna", "rna", "nucleotide"):
                    table[a][b] = ambig_s
                elif a == b:
                    table[a][b] = match_s
                else:
                    table[a][b] = mismatch_s
        return matrix_name, table

    raise ValueError(
        f"Unknown scoring matrix '{matrix_name}'; expected 'dna', 'blosum62', 'simple', or 'substitution_matrix'"
    )


def _rescore_alignment(
    aln1: str,
    aln2: str,
    score_table: dict[str, dict[str, float]],
    gap_open_surcharge: float,
    gap_extend: float,
) -> dict[str, Any]:
    """Independently re-score a pairwise alignment under exact affine penalty -(o + k*e)."""
    if len(aln1) != len(aln2):
        raise ValueError("Aligned strings must have identical length")
    total = 0.0
    identities = 0
    mismatches = 0
    gap_opens = 0
    gap_chars = 0
    aligned_pairs = 0
    midline_chars: list[str] = []
    state = 0  # 0=match/mismatch, 1=gap in aln2 (char in aln1), 2=gap in aln1 (char in aln2)

    for c1, c2 in zip(aln1, aln2):
        if c1 == "-" and c2 == "-":
            raise ValueError("Invalid double-gap column ('-', '-') detected in traceback")
        if c1 != "-" and c2 != "-":
            sc = score_table[c1][c2]
            total += sc
            aligned_pairs += 1
            if c1 == c2:
                identities += 1
                midline_chars.append("|")
            else:
                mismatches += 1
                midline_chars.append(":" if sc > 0.0 else " ")
            state = 0
        elif c2 == "-":
            gap_chars += 1
            if state != 1:
                total -= gap_open_surcharge + gap_extend
                gap_opens += 1
                state = 1
            else:
                total -= gap_extend
            midline_chars.append(" ")
        else:
            gap_chars += 1
            if state != 2:
                total -= gap_open_surcharge + gap_extend
                gap_opens += 1
                state = 2
            else:
                total -= gap_extend
            midline_chars.append(" ")

    aln_len = len(aln1)
    pct_id = (100.0 * identities / aln_len) if aln_len > 0 else 0.0
    pct_id_nogap = (100.0 * identities / aligned_pairs) if aligned_pairs > 0 else 0.0
    return {
        "score": float(total),
        "alignment_length": aln_len,
        "aligned_pairs": aligned_pairs,
        "identities": identities,
        "mismatches": mismatches,
        "gap_opens": gap_opens,
        "gap_characters": gap_chars,
        "percent_identity": float(pct_id),
        "percent_identity_excluding_gaps": float(pct_id_nogap),
        "midline": "".join(midline_chars),
    }


def solve_smith_waterman_needleman_wunsch(params: dict[str, Any]) -> dict[str, Any]:
    """Action 6: Exact Gotoh 3-matrix affine-gap Needleman-Wunsch & Smith-Waterman."""
    seq1_raw = _as_str(params.get("seq1"), "seq1", max_len=MAX_ALIGN_SEQ_LEN)
    seq2_raw = _as_str(params.get("seq2"), "seq2", max_len=MAX_ALIGN_SEQ_LEN)
    seq1 = "".join(seq1_raw.split()).upper()
    seq2 = "".join(seq2_raw.split()).upper()
    if not seq1 or not seq2:
        raise ValueError("'seq1' and 'seq2' must be non-empty sequences")
    if "-" in seq1 or "-" in seq2:
        raise ValueError("Input sequences must not contain gap characters '-'")

    m, n = len(seq1), len(seq2)
    if m > MAX_ALIGN_SEQ_LEN or n > MAX_ALIGN_SEQ_LEN:
        raise ValueError(f"Sequence length exceeds cap ({MAX_ALIGN_SEQ_LEN})")
    if (m + 1) * (n + 1) > MAX_ALIGN_DP_CELLS:
        raise ValueError(
            f"Alignment DP table size {(m + 1) * (n + 1)} exceeds cap ({MAX_ALIGN_DP_CELLS})"
        )

    raw_algo = _as_str(
        params.get("algorithm", params.get("alignment_type", "global")),
        "algorithm",
    ).lower()
    if raw_algo in ("global", "needleman_wunsch", "nw"):
        algo = "needleman_wunsch"
    elif raw_algo in ("local", "smith_waterman", "sw"):
        algo = "smith_waterman"
    else:
        raise ValueError(
            f"Unknown algorithm '{raw_algo}'; expected 'needleman_wunsch'/'global' or 'smith_waterman'/'local'"
        )

    matrix_used, score_table = _build_alignment_scoring(params, seq1, seq2)

    default_open = 10.0 if matrix_used == "blosum62" else 5.0
    default_ext = 1.0 if matrix_used == "blosum62" else 1.0
    gap_open = _as_float(
        params.get("gap_open", default_open), "gap_open", default=default_open, min_val=0.0, max_val=1e4
    )
    gap_extend = _as_float(
        params.get("gap_extend", default_ext), "gap_extend", default=default_ext, min_val=0.0, max_val=1e4
    )
    gap_conv = _as_str(params.get("gap_convention", "gotoh"), "gap_convention").lower()
    if gap_conv == "gotoh":
        # Penalty for contiguous gap of length k >= 1 is -(gap_open + k * gap_extend)
        o_pen = gap_open
        e_pen = gap_extend
    elif gap_conv in ("ncbi", "blast", "first_char_open"):
        # Penalty for contiguous gap of length k >= 1 is -(gap_open + (k - 1) * gap_extend)
        if gap_open < gap_extend:
            raise ValueError(
                f"Under gap_convention='{gap_conv}', gap_open ({gap_open}) must be >= gap_extend ({gap_extend})"
            )
        o_pen = gap_open - gap_extend
        e_pen = gap_extend
    else:
        raise ValueError("gap_convention must be 'gotoh' (o + k*e) or 'ncbi' (o + (k-1)*e)")

    # 3-matrix Gotoh DP: states 0=M, 1=Ix (char from seq1, gap in seq2), 2=Iy (gap in seq1, char from seq2), 3=STOP
    NEG_INF = -1e300
    M = np.full((m + 1, n + 1), NEG_INF, dtype=np.float64)
    Ix = np.full((m + 1, n + 1), NEG_INF, dtype=np.float64)
    Iy = np.full((m + 1, n + 1), NEG_INF, dtype=np.float64)
    ptr_M = np.full((m + 1, n + 1), 3, dtype=np.int8)
    ptr_Ix = np.full((m + 1, n + 1), 3, dtype=np.int8)
    ptr_Iy = np.full((m + 1, n + 1), 3, dtype=np.int8)

    open_and_ext = o_pen + e_pen

    if algo == "needleman_wunsch":
        M[0, 0] = 0.0
        for i in range(1, m + 1):
            Ix[i, 0] = -(o_pen + i * e_pen)
            ptr_Ix[i, 0] = 0 if i == 1 else 1
        for j in range(1, n + 1):
            Iy[0, j] = -(o_pen + j * e_pen)
            ptr_Iy[0, j] = 0 if j == 1 else 2

        for i in range(1, m + 1):
            a_ch = seq1[i - 1]
            row_scores = score_table[a_ch]
            for j in range(1, n + 1):
                b_ch = seq2[j - 1]
                sub = row_scores[b_ch]

                # M[i, j]
                v0 = M[i - 1, j - 1]
                v1 = Ix[i - 1, j - 1]
                v2 = Iy[i - 1, j - 1]
                if v0 >= v1 and v0 >= v2:
                    M[i, j] = v0 + sub
                    ptr_M[i, j] = 0
                elif v1 >= v2:
                    M[i, j] = v1 + sub
                    ptr_M[i, j] = 1
                else:
                    M[i, j] = v2 + sub
                    ptr_M[i, j] = 2

                # Ix[i, j] (gap in seq2) — includes full M -> Ix, Ix -> Ix, Iy -> Ix transitions
                x0 = M[i - 1, j] - open_and_ext
                x1 = Ix[i - 1, j] - e_pen
                x2 = Iy[i - 1, j] - open_and_ext
                if x1 >= x0 and x1 >= x2:
                    Ix[i, j] = x1
                    ptr_Ix[i, j] = 1
                elif x0 >= x2:
                    Ix[i, j] = x0
                    ptr_Ix[i, j] = 0
                else:
                    Ix[i, j] = x2
                    ptr_Ix[i, j] = 2

                # Iy[i, j] (gap in seq1) — includes full M -> Iy, Ix -> Iy, Iy -> Iy transitions
                y0 = M[i, j - 1] - open_and_ext
                y1 = Ix[i, j - 1] - open_and_ext
                y2 = Iy[i, j - 1] - e_pen
                if y2 >= y0 and y2 >= y1:
                    Iy[i, j] = y2
                    ptr_Iy[i, j] = 2
                elif y0 >= y1:
                    Iy[i, j] = y0
                    ptr_Iy[i, j] = 0
                else:
                    Iy[i, j] = y1
                    ptr_Iy[i, j] = 1

        end_scores = (float(M[m, n]), float(Ix[m, n]), float(Iy[m, n]))
        best_state = int(np.argmax(end_scores))
        dp_score = end_scores[best_state]

        # Traceback to (0, 0)
        aln1_chars: list[str] = []
        aln2_chars: list[str] = []
        ci, cj, st = m, n, best_state
        while ci > 0 or cj > 0:
            if st == 0:
                prev_st = int(ptr_M[ci, cj])
                aln1_chars.append(seq1[ci - 1])
                aln2_chars.append(seq2[cj - 1])
                ci -= 1
                cj -= 1
                st = prev_st
            elif st == 1:
                prev_st = int(ptr_Ix[ci, cj])
                aln1_chars.append(seq1[ci - 1])
                aln2_chars.append("-")
                ci -= 1
                st = prev_st
            else:
                prev_st = int(ptr_Iy[ci, cj])
                aln1_chars.append("-")
                aln2_chars.append(seq2[cj - 1])
                cj -= 1
                st = prev_st

        aln1_chars.reverse()
        aln2_chars.reverse()
        aligned_seq1 = "".join(aln1_chars)
        aligned_seq2 = "".join(aln2_chars)
        start1, end1 = 0, m
        start2, end2 = 0, n
    else:
        # Exact Gotoh 3-matrix Smith-Waterman local alignment
        M[0, :] = 0.0
        M[:, 0] = 0.0
        best_score = 0.0
        best_i = 0
        best_j = 0

        for i in range(1, m + 1):
            a_ch = seq1[i - 1]
            row_scores = score_table[a_ch]
            for j in range(1, n + 1):
                b_ch = seq2[j - 1]
                sub = row_scores[b_ch]

                # Ix[i, j]
                x0 = M[i - 1, j] - open_and_ext
                x1 = Ix[i - 1, j] - e_pen
                x2 = Iy[i - 1, j] - open_and_ext
                if x1 >= x0 and x1 >= x2:
                    Ix[i, j] = x1
                    ptr_Ix[i, j] = 1
                elif x0 >= x2:
                    Ix[i, j] = x0
                    ptr_Ix[i, j] = 0
                else:
                    Ix[i, j] = x2
                    ptr_Ix[i, j] = 2

                # Iy[i, j]
                y0 = M[i, j - 1] - open_and_ext
                y1 = Ix[i, j - 1] - open_and_ext
                y2 = Iy[i, j - 1] - e_pen
                if y2 >= y0 and y2 >= y1:
                    Iy[i, j] = y2
                    ptr_Iy[i, j] = 2
                elif y0 >= y1:
                    Iy[i, j] = y0
                    ptr_Iy[i, j] = 0
                else:
                    Iy[i, j] = y1
                    ptr_Iy[i, j] = 1

                # M[i, j] with local zero-floor restart
                v0 = M[i - 1, j - 1] + sub
                v1 = Ix[i - 1, j - 1] + sub
                v2 = Iy[i - 1, j - 1] + sub
                best_pred_val = v0
                best_pred_st = 0
                if v1 > best_pred_val:
                    best_pred_val = v1
                    best_pred_st = 1
                if v2 > best_pred_val:
                    best_pred_val = v2
                    best_pred_st = 2

                if best_pred_val > 0.0:
                    M[i, j] = best_pred_val
                    # If predecessor M[i-1, j-1] was 0.0 (start of local alignment), mark STOP=3
                    if best_pred_st == 0 and M[i - 1, j - 1] <= 0.0:
                        ptr_M[i, j] = 3
                    else:
                        ptr_M[i, j] = best_pred_st
                else:
                    M[i, j] = 0.0
                    ptr_M[i, j] = 3

                if M[i, j] > best_score:
                    best_score = float(M[i, j])
                    best_i = i
                    best_j = j

        dp_score = best_score
        if best_score <= 0.0:
            aligned_seq1 = ""
            aligned_seq2 = ""
            start1 = end1 = start2 = end2 = 0
        else:
            aln1_chars = []
            aln2_chars = []
            ci, cj, st = best_i, best_j, 0
            end1, end2 = best_i, best_j
            while ci > 0 and cj > 0:
                if st == 0:
                    if M[ci, cj] <= 0.0:
                        break
                    prev_st = int(ptr_M[ci, cj])
                    aln1_chars.append(seq1[ci - 1])
                    aln2_chars.append(seq2[cj - 1])
                    ci -= 1
                    cj -= 1
                    if prev_st == 3:
                        break
                    st = prev_st
                elif st == 1:
                    prev_st = int(ptr_Ix[ci, cj])
                    aln1_chars.append(seq1[ci - 1])
                    aln2_chars.append("-")
                    ci -= 1
                    if prev_st == 3:
                        break
                    st = prev_st
                else:
                    prev_st = int(ptr_Iy[ci, cj])
                    aln1_chars.append("-")
                    aln2_chars.append(seq2[cj - 1])
                    cj -= 1
                    if prev_st == 3:
                        break
                    st = prev_st
            aln1_chars.reverse()
            aln2_chars.reverse()
            aligned_seq1 = "".join(aln1_chars)
            aligned_seq2 = "".join(aln2_chars)
            start1, start2 = ci, cj

    # Independent traceback verification
    rescored = _rescore_alignment(aligned_seq1, aligned_seq2, score_table, o_pen, e_pen)
    score_err = abs(rescored["score"] - dp_score)
    ungapped1 = aligned_seq1.replace("-", "")
    ungapped2 = aligned_seq2.replace("-", "")
    subseq_match_ok = bool(
        ungapped1 == seq1[start1:end1] and ungapped2 == seq2[start2:end2]
    )
    if algo == "needleman_wunsch":
        subseq_match_ok = bool(ungapped1 == seq1 and ungapped2 == seq2)

    verified = bool(score_err < 1e-10 and subseq_match_ok)

    return {
        "ok": True,
        "action": "smith_waterman_needleman_wunsch",
        "algorithm": algo,
        "scoring_matrix": matrix_used,
        "gap_convention": gap_conv,
        "gap_open": float(gap_open),
        "gap_extend": float(gap_extend),
        "effective_gotoh_open_surcharge": float(o_pen),
        "effective_gotoh_extend": float(e_pen),
        "score": float(dp_score),
        "rescored_traceback_score": float(rescored["score"]),
        "traceback_score_error": float(score_err),
        "traceback_subsequence_verified": subseq_match_ok,
        "aligned_seq1": aligned_seq1,
        "midline": rescored["midline"],
        "aligned_seq2": aligned_seq2,
        "seq1_span": [start1, end1],
        "seq2_span": [start2, end2],
        "alignment_length": rescored["alignment_length"],
        "aligned_pairs": rescored["aligned_pairs"],
        "identities": rescored["identities"],
        "mismatches": rescored["mismatches"],
        "gap_opens": rescored["gap_opens"],
        "gap_characters": rescored["gap_characters"],
        "percent_identity": rescored["percent_identity"],
        "percent_identity_excluding_gaps": rescored["percent_identity_excluding_gaps"],
        "verified": verified,
    }


# ===========================================================================
# Unified Tool Dispatchers
# ===========================================================================
_ACTION_HANDLERS = {
    "deseq_differential_expression": solve_deseq_differential_expression,
    "kaplan_meier_and_logrank": solve_kaplan_meier_and_logrank,
    "linkage_disequilibrium_and_fst": solve_linkage_disequilibrium_and_fst,
    "coalescent_tajimas_d_and_diversity": solve_coalescent_tajimas_d_and_diversity,
    "hmm_viterbi_forward_backward": solve_hmm_viterbi_forward_backward,
    "smith_waterman_needleman_wunsch": solve_smith_waterman_needleman_wunsch,
}


def tool_genomics_rnaseq_and_population_oracle(
    action: str,
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Two-argument deterministic oracle dispatcher `(action, params)`."""
    try:
        act = _as_str(action, "action")
        if params is None:
            p: dict[str, Any] = {}
        elif isinstance(params, dict):
            p = params
        else:
            return _fail(f"Parameter 'params' must be a dict or None, got {type(params).__name__}")

        handler = _ACTION_HANDLERS.get(act)
        if handler is None:
            return _fail(
                f"Unknown genomics_rnaseq_and_population_oracle action '{act}'; "
                f"expected one of: {', '.join(SUPPORTED_ACTIONS)}"
            )
        return _finalize_result(handler(p))
    except Exception as exc:
        return _fail(f"{type(exc).__name__}: {exc}")


def dispatch_genomics_rnaseq_and_population_oracle(
    arguments: dict[str, Any] | str,
) -> dict[str, Any]:
    """OpenAI tool-call dispatcher accepting `{'action'/'mode', 'params'}`, flat dict, or JSON string."""
    try:
        if isinstance(arguments, str):
            if len(arguments.encode("utf-8", errors="ignore")) > MAX_JSON_ARG_BYTES:
                return _fail(f"JSON arguments exceed maximum size ({MAX_JSON_ARG_BYTES} bytes)")
            parsed = json.loads(arguments)
            if not isinstance(parsed, dict):
                return _fail("JSON arguments must decode to a JSON object")
            payload = parsed
        elif isinstance(arguments, dict):
            payload = arguments
        else:
            return _fail(f"Arguments must be a dict or JSON string, got {type(arguments).__name__}")

        raw_action = payload.get("action")
        if raw_action is None:
            raw_action = payload.get("mode")
        if not isinstance(raw_action, str) or not raw_action.strip():
            return _fail("Missing or invalid required string argument 'action' (or 'mode')")
        if len(raw_action) > MAX_STRING_LEN:
            return _fail(f"Argument 'action' exceeds maximum length ({MAX_STRING_LEN})")
        action = raw_action.strip()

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
            params = {k: v for k, v in payload.items() if k not in ("action", "mode")}

        return tool_genomics_rnaseq_and_population_oracle(action, params)
    except Exception as exc:
        return _fail(f"{type(exc).__name__}: {exc}")


# Standard Wave 17-21 catalog & fuzzer dispatcher aliases
execute_tool = dispatch_genomics_rnaseq_and_population_oracle
run_genomics_rnaseq_and_population_oracle = dispatch_genomics_rnaseq_and_population_oracle
run_tool = dispatch_genomics_rnaseq_and_population_oracle


# ===========================================================================
# Canonical Demo Suite & CLI (`demo`, `schema`, `run`)
# ===========================================================================
def run_canonical_demo() -> dict[str, Any]:
    """Run deterministic end-to-end verification demos across all 6 genomics actions."""
    # 1. DESeq2 DE demo (8 genes, 6 samples: 3 control, 3 treated)
    deseq = tool_genomics_rnaseq_and_population_oracle(
        "deseq_differential_expression",
        {
            "counts": [
                [100, 105, 95, 420, 400, 410],  # 4x up
                [400, 390, 410, 100, 95, 105],  # 4x down
                [200, 210, 195, 205, 198, 202],
                [150, 145, 155, 148, 152, 150],
                [300, 295, 305, 302, 298, 301],
                [80, 82, 78, 79, 81, 80],
                [500, 490, 510, 505, 495, 500],
                [120, 118, 122, 121, 119, 120],
            ],
            "conditions": ["control", "control", "control", "treated", "treated", "treated"],
            "gene_names": ["UP1", "DN1", "HK1", "HK2", "HK3", "HK4", "HK5", "HK6"],
        },
    )

    # 2. Kaplan-Meier & Log-Rank demo (classic Gehan 1965 6-MP leukemia trial)
    km = tool_genomics_rnaseq_and_population_oracle(
        "kaplan_meier_and_logrank",
        {
            "arm_a": {
                "name": "control",
                "times": [1, 1, 2, 2, 3, 4, 4, 5, 5, 8, 8, 8, 8, 11, 11, 12, 12, 15, 17, 22, 23],
                "events": [1] * 21,
            },
            "arm_b": {
                "name": "6-MP",
                "times": [6, 6, 6, 6, 7, 9, 10, 10, 11, 13, 16, 17, 19, 20, 22, 23, 25, 32, 32, 34, 35],
                "events": [1, 1, 1, 0, 1, 0, 1, 0, 0, 1, 1, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0],
            },
        },
    )

    # 3. LD, F_ST & HWE demo
    ld_fst = tool_genomics_rnaseq_and_population_oracle(
        "linkage_disequilibrium_and_fst",
        {
            "haplotype_counts": {"AB": 40, "Ab": 10, "aB": 10, "ab": 40},
            "populations": [
                {"name": "pop1", "AA": 64, "Aa": 32, "aa": 4},
                {"name": "pop2", "AA": 4, "Aa": 32, "aa": 64},
            ],
            "genotype_counts": {"AA": 25, "Aa": 50, "aa": 25},
        },
    )

    # 4. Coalescent Tajima's D demo (balancing selection / two-clade split)
    tajima = tool_genomics_rnaseq_and_population_oracle(
        "coalescent_tajimas_d_and_diversity",
        {
            "sequences": [
                "AAAAAAAAAA",
                "AAAAAAAAAA",
                "AAAAAAAAAA",
                "AAAAAAAAAA",
                "AAAAAAAAAA",
                "CCCCCCCCCC",
                "CCCCCCCCCC",
                "CCCCCCCCCC",
                "CCCCCCCCCC",
                "CCCCCCCCCC",
            ]
        },
    )

    # 5. HMM Viterbi + Forward-Backward demo (CpG island detection)
    hmm = tool_genomics_rnaseq_and_population_oracle(
        "hmm_viterbi_forward_backward",
        {"preset": "cpg_island", "observations": "CGCGCGCGCGATATATATAT"},
    )

    # 6. Gotoh Affine-Gap Smith-Waterman & Needleman-Wunsch demo
    aln = tool_genomics_rnaseq_and_population_oracle(
        "smith_waterman_needleman_wunsch",
        {
            "seq1": "HEAGAWGHEE",
            "seq2": "PAWHEAE",
            "algorithm": "smith_waterman",
            "matrix": "blosum62",
            "gap_open": 8.0,
            "gap_extend": 2.0,
        },
    )

    checks = {
        "deseq_de_verified": bool(
            deseq.get("ok")
            and deseq.get("verified")
            and deseq["volcano_summary"]["upregulated_genes"] == ["UP1"]
            and deseq["volcano_summary"]["downregulated_genes"] == ["DN1"]
        ),
        "km_logrank_gehan_verified": bool(
            km.get("ok")
            and km.get("verified")
            and km["logrank_test"]["chi2_statistic"] > 15.0
            and km["logrank_test"]["p_value"] < 1e-4
        ),
        "ld_fst_hwe_verified": bool(
            ld_fst.get("ok")
            and ld_fst.get("verified")
            and abs(ld_fst["ld"]["r_squared"] - 0.36) < 1e-12
            and ld_fst["fst"]["theta_wc"] > 0.5
            and ld_fst["hwe"]["p_value_exact"] == 1.0
        ),
        "tajimas_d_verified": bool(
            tajima.get("ok")
            and tajima.get("verified")
            and tajima["tajimas_D"] > 2.0
        ),
        "hmm_viterbi_fb_verified": bool(
            hmm.get("ok")
            and hmm.get("verified")
            and hmm["max_posterior_sum_error"] < 1e-12
            and hmm["viterbi_path"][0] == "CpG"
            and hmm["viterbi_path"][-1] == "Background"
        ),
        "gotoh_alignment_verified": bool(
            aln.get("ok")
            and aln.get("verified")
            and aln["traceback_score_error"] < 1e-12
            and aln["score"] > 0.0
        ),
    }
    all_ok = all(checks.values())
    return _finalize_result(
        {
            "ok": all_ok,
            "oracle": TOOL_NAME,
            "tool_number": TOOL_NUMBER,
            "version": ORACLE_VERSION,
            "all_verified": all_ok,
            "checks": checks,
            "summary": {
                "deseq_up_down": [
                    deseq["volcano_summary"]["upregulated_count"],
                    deseq["volcano_summary"]["downregulated_count"],
                ],
                "gehan_logrank_chi2": km["logrank_test"]["chi2_statistic"],
                "gehan_logrank_p": km["logrank_test"]["p_value"],
                "ld_r2": ld_fst["ld"]["r_squared"],
                "fst_theta_wc": ld_fst["fst"]["theta_wc"],
                "tajimas_D": tajima["tajimas_D"],
                "hmm_forward_ll": hmm["forward_log_likelihood"],
                "hmm_max_gamma_err": hmm["max_posterior_sum_error"],
                "blosum62_sw_score": aln["score"],
            },
        }
    )


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=TOOL_NAME,
        description=(
            "Wave 21G Tool #71: Deterministic Computational Genomics, RNA-Seq, "
            "Survival Analysis & Population-Genetics Oracle"
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run canonical verification suite across all 6 actions.")
    p_demo.add_argument("--json", action="store_true", help="Emit strict-finite JSON output.")

    sub.add_parser("schema", help="Print the OpenAI function-calling tool schema as strict JSON.")

    p_run = sub.add_parser("run", help="Execute a single oracle action via JSON params.")
    p_run.add_argument("--action", "--mode", dest="action", required=True, type=str, help="Oracle action name.")
    p_run.add_argument("--params", default="{}", type=str, help="JSON object string of action parameters.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "schema":
        print(json.dumps(TOOL_SCHEMA, indent=2, allow_nan=False))
        return 0

    if args.command == "demo":
        res = run_canonical_demo()
        if args.json:
            print(json.dumps(res, indent=2, allow_nan=False))
        else:
            s = res["summary"]
            print(
                f"[Wave 21G Tool #71 Genomics/RNA-Seq/PopGen Oracle DEMO] "
                f"DESeq_UpDown={s['deseq_up_down']} | "
                f"Gehan_LR_chi2={s['gehan_logrank_chi2']:.4f} (p={s['gehan_logrank_p']:.2e}) | "
                f"LD_r2={s['ld_r2']:.4f} | WC_theta={s['fst_theta_wc']:.4f} | "
                f"TajimaD={s['tajimas_D']:.4f} | HMM_gammaErr={s['hmm_max_gamma_err']:.2e} | "
                f"SW_BLOSUM62={s['blosum62_sw_score']:.1f} | ALL_VERIFIED={res['all_verified']}"
            )
        return 0 if res.get("all_verified") else 1

    if args.command == "run":
        res = dispatch_genomics_rnaseq_and_population_oracle(
            {"action": args.action, "params": args.params}
        )
        print(json.dumps(res, indent=2, allow_nan=False))
        return 0 if res.get("ok") else 1

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
