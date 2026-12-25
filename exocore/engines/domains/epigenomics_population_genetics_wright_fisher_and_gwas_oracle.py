#!/usr/bin/env python3
"""Wave-54B — Tool #162 / Super-Engine #116:
Epigenomics, Population Genetics, Exact Discrete Wright-Fisher / Kimura Diffusion
& GWAS Statistical Association Witness Oracle
(`epigenomics_population_genetics_wright_fisher_and_gwas_oracle.py`).

Pure Python stdlib + NumPy ONLY (ZERO eval/exec/compile/pickle/marshal/yaml,
ZERO subprocess/network I/O, ZERO SciPy/statsmodels/BioPython, strict finite
RFC-8259 JSON via `json.dumps(..., allow_nan=False)` on EVERY return path,
Owner-Sovereign `base_weight_mutation == 0.0`, 0 DeepAudit findings).

Five Deep Deterministic Witness Subsystems + Independent Verifier:
  1. `hwe_exact_and_ld_oracle`:
     - Exact Haldane (1954) / Wigginton et al. (2005) two-sided Hardy-Weinberg
       Equilibrium (HWE) exact test enumerating the complete conditional
       hypergeometric probability table P(n_AB | n_A, N) with exact log-gamma
       and Wigginton recurrence parity (< 1e-13), exact rational tie-breaking
       for P(h) <= P(h_obs) (zero floating-point tie error!), exact probability
       conservation sum P(h) == 1.0 (< 1e-13), Levene exact E[n_AB] identity,
       Pearson chi-square (1 DOF), exact identity chi2 == N * F_IS^2, and
       inbreeding coefficient F_IS.
     - Exact two-locus haplotype EM phasing (multi-start global MLE over
       unphased 3x3 diploid genotype tables or paired genotype vectors) and
       direct phased haplotype LD analysis: D, exact identity
       D == p_AB - p_A*p_B == p_AB*p_ab - p_Ab*p_aB, Lewontin's D' (signed and
       |D'|), squared correlation r^2 (verifying r^2 <= |D'| <= 1),
       Hill-Robertson N*r^2 contingency test, and exact probability/marginal
       conservation witnesses.

  2. `wright_fisher_and_kimura_diffusion`:
     - Exact (2N+1) x (2N+1) discrete diploid Wright-Fisher transition matrix
       with selection s, dominance h, and bidirectional mutation (mu, nu),
       verifying row stochasticity (< 1e-13) and single-step conditional mean
       and variance identities.
     - Absorbing regime (mu == 0, nu == 0): exact linear solves
       (I - Q) u = r_fix, (I - Q) v = r_loss, (I - Q) t_abs = 1, and conditional
       fixation time (I - Q)(u * t_fix) = u, verifying residual < 1e-12,
       exact neutral martingale identity u(p) == p to < 1e-13, exact Wright
       neutral heterozygosity decay H_t == H_0 * (1 - 1/(2N))^t to < 1e-13,
       and cross-check against Kimura's exact diffusion fixation probability
       u_Kimura(p) = (1 - exp(-4 N s p)) / (1 - exp(-4 N s)) (plus 64-point
       Gauss-Legendre general-dominance Kimura diffusion integral).
     - Ergodic regime (mu > 0, nu > 0): exact stationary distribution pi P = pi
       verifying ||pi P - pi||_inf < 1e-12, neutral equilibrium allele frequency
       nu / (mu + nu), and exact finite-N stationary heterozygosity identity.

  3. `population_structure_fst_and_wahlund`:
     - Exact Wright F-statistics (F_IS, F_ST, F_IT) and hierarchical identity
       (1 - F_IT) == (1 - F_IS)(1 - F_ST) to < 1e-14.
     - Exact Wahlund effect proof: H_S <= H_T with exact heterozygosity deficit
       witness H_T - H_S == 2 * Var(p_i) (< 1e-14) and genotype excess checks.
     - Exact Weir & Cockerham (1984) unbiased F_ST (theta_hat, F_hat, f_hat)
       across multiple subpopulations and multiple loci (ratio-of-averages).
     - Exact Hudson (1992) / Bhatia et al. (2013) unbiased pairwise and
       multi-locus F_ST, plus asymptotic 2-deme Wright-Hudson bridge and
       Kingman coalescent diversity (Watterson theta_W, nucleotide diversity pi,
       Tajima's D, E[T_MRCA], E[L_n], island-model N_e m).

  4. `gwas_association_gc_and_fdr`:
     - Exact 1-DOF Cochran-Armitage Trend Test (additive/dominant/recessive or
       custom weights), verifying affine weight invariance and exact identity
       with logistic regression Score test (< 1e-12).
     - Damped Newton-Raphson IRLS Logistic Regression (with intercept and
       optional covariates) with exact score gradient witness
       ||grad ell(beta_hat)||_inf < 1e-11, Fisher information covariance,
       Wald test, Odds Ratio + 95% CI, Score test, and Likelihood Ratio Test.
     - Exact Genomic Control inflation factor lambda_GC = median(chi2) /
       0.454936423119572... with GC correction restoring lambda_GC_after == 1.
     - Exact Bonferroni, Holm-Bonferroni, and Benjamini-Hochberg (BH) FDR
       adjusted q-values, verifying BH sorted monotonicity, exact step-up
       threshold rejection parity, and universal ordering chain
       p_i <= q_BH_i <= p_Holm_i <= p_Bonf_i <= 1.

  5. `epigenomics_methylation_and_dmr`:
     - Exact CpG beta-value beta = M / (M + U + alpha) <-> logit M-value
       M_val = log2(beta / (1 - beta)) transformation with roundtrip bijection
       witness (< 1e-14).
     - Per-CpG binary Shannon methylation entropy H_2(beta) and phased
       epiallele Shannon methylation entropy ME with exact information bounds.
     - Exact Fisher combined probability test (chi2_{2k} exact tail), Brown /
       Kost-McDermott correlated Fisher test, Stouffer weighted Z-score
       combination, and Comb-p correlated Stouffer-Liptak (variance-adjusted
       and Cholesky-whitened) with exact inverse-normal tail witnesses
       (|0.5 * erfc(z_i / sqrt(2)) - p_i| / p_i < 1e-12), Sidak DMR correction,
       and optional sliding-window DMR peak merging.

  6. `verify_popgen_gwas_witness`:
     - Independent machine-checked witness verifier auditing SHA-256 integrity
       AND recomputing mathematical witnesses directly from inputs, rejecting
       both unsigned tampering AND forged re-signed certificates.

Standard Oracle & Fuzzer Interface:
  - `TOOL_NAME = "epigenomics_population_genetics_wright_fisher_and_gwas_oracle"`
  - `TOOL_NUMBER = 162`, `ENGINE_NUMBER = 116`, `ENGINE_ID = "super_engine_116"`
  - `dispatch_epigenomics_population_genetics_wright_fisher_and_gwas_oracle(action, payload)`
  - Concise alias `dispatch_popgen_wright_fisher_gwas_oracle`
  - `POPGEN_WRIGHT_FISHER_GWAS_ORACLE_SCHEMA`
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
# 1. Module Metadata, Mathematical Constants & Fail-Closed Resource Caps
# ---------------------------------------------------------------------------

TOOL_NAME = "epigenomics_population_genetics_wright_fisher_and_gwas_oracle"
MODULE_NAME = TOOL_NAME
ORACLE_NAME = TOOL_NAME
MODULE_VERSION = "1.0.0"
ORACLE_VERSION = MODULE_VERSION
WAVE_TAG = "Wave-54B"
TOOL_NUMBER = 162
ENGINE_NUMBER = 116
SUPER_ENGINE_NUMBER = 116
ENGINE_ID = "super_engine_116"
SCHEMA_VERSION = "exocore.popgen_wright_fisher_gwas_oracle.v1"
RECEIPT_SCHEMA_VERSION = "exocore.popgen_wright_fisher_gwas_oracle_cert.v1"

LAB_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CERT_REL_PATH = Path("audits") / "popgen_wright_fisher_gwas_oracle_cert.json"
DEFAULT_SEED = 202654162

VALID_ACTIONS: tuple[str, ...] = (
    "hwe_exact_and_ld_oracle",
    "wright_fisher_and_kimura_diffusion",
    "population_structure_fst_and_wahlund",
    "gwas_association_gc_and_fdr",
    "epigenomics_methylation_and_dmr",
    "verify_popgen_gwas_witness",
    "certify_popgen_wright_fisher_gwas_suite",
)
SUPPORTED_ACTIONS: tuple[str, ...] = VALID_ACTIONS

VALID_WITNESS_KINDS: tuple[str, ...] = (
    "hwe_exact_and_ld",
    "wright_fisher_and_kimura",
    "population_structure_fst_and_wahlund",
    "gwas_association_gc_and_fdr",
    "epigenomics_methylation_and_dmr",
)

# Mathematical constants
SQRT2 = math.sqrt(2.0)
SQRT_2PI = math.sqrt(2.0 * math.pi)
LN2 = math.log(2.0)

# Fail-closed fuzzer-safe resource caps (enforced BEFORE allocation or loops)
MAX_JSON_ARG_BYTES = 262_144
MAX_NESTING_DEPTH = 24
MAX_STRING_LEN = 32_768
MAX_ERROR_CHARS = 512
MAX_SAFE_MAGNITUDE = 1.0e12

MAX_HWE_N = 100_000
MAX_LD_INDIVIDUALS = 100_000_000
MAX_LD_GENOTYPE_VEC_LEN = 50_000
MAX_LD_EM_ITERS = 500

MAX_WF_N = 250  # 2N + 1 <= 501 dense Markov chain states
MAX_WF_GENERATIONS = 2_000

MAX_SUBPOPS = 128
MAX_FST_LOCI = 500
MAX_COALESCENT_N = 100_000

MAX_GWAS_SAMPLES = 10_000
MAX_GWAS_COVARIATES = 32
MAX_GWAS_IRLS_ITERS = 100
MAX_GWAS_PANEL_SNPS = 50_000

MAX_CPG_SITES = 2_000
MAX_CORR_MATRIX_DIM = 256
MAX_EPIALLELE_PATTERNS = 4_096

# Numerical verification tolerances
HWE_SUM_TOL = 1.0e-12
WF_STOCHASTIC_TOL = 1.0e-12
WF_LINEAR_RESIDUAL_TOL = 1.0e-11
WF_NEUTRAL_IDENTITY_TOL = 1.0e-12
WAHLUND_IDENTITY_TOL = 1.0e-12
IRLS_GRAD_TOL = 1.0e-11
INV_NORM_TAIL_REL_TOL = 1.0e-11
WITNESS_MATCH_TOL = 1.0e-10

_PARAMS_UNSET: Any = object()
_DEFAULT_CERT_CACHE: dict[str, Any] | None = None

OWNER_SOVEREIGN_CONTRACT: dict[str, Any] = {
    "owner_sovereign": True,
    "base_weight_mutation": 0.0,
    "deterministic_witness_only": True,
    "pure_stdlib_plus_numpy_only": True,
    "strict_finite_rfc8259_json": True,
    "zero_external_network_or_subprocess": True,
}


class PopGenGWASOracleError(ValueError):
    """Structured fail-closed domain/validation error for Tool #162."""


def owner_sovereign_contract() -> dict[str, Any]:
    return dict(OWNER_SOVEREIGN_CONTRACT)


def validate_owner_sovereign_contract(obj: Any) -> bool:
    if not isinstance(obj, Mapping):
        return False
    for k, v in OWNER_SOVEREIGN_CONTRACT.items():
        if obj.get(k) != v:
            return False
    return True


# ---------------------------------------------------------------------------
# 2. Strict Finite JSON, Canonical SHA-256 & Fuzzer-Safe Input Validators
# ---------------------------------------------------------------------------


def _clean_float(val: Any) -> float:
    f = float(val)
    if not math.isfinite(f):
        raise PopGenGWASOracleError(f"Non-finite floating-point value encountered: {val!r}.")
    return 0.0 if f == 0.0 else f


def _sanitize_for_strict_json(obj: Any) -> Any:
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return _clean_float(obj)
    if isinstance(obj, str):
        return obj
    if isinstance(obj, np.ndarray):
        return [_sanitize_for_strict_json(x) for x in obj.tolist()]
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_strict_json(x) for x in obj]
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_for_strict_json(v) for k, v in obj.items()}
    raise PopGenGWASOracleError(f"Unsupported non-JSON type in output: {type(obj).__name__}.")


def _strict_dumps(obj: Any, *, indent: int | None = None, sort_keys: bool = False) -> str:
    clean = _sanitize_for_strict_json(obj)
    return json.dumps(clean, allow_nan=False, indent=indent, sort_keys=sort_keys)


def _canonical_json_bytes(obj: Any) -> bytes:
    clean = _sanitize_for_strict_json(obj)
    return json.dumps(clean, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _canonical_sha256(obj: Any) -> str:
    return hashlib.sha256(_canonical_json_bytes(obj)).hexdigest()


def _seal_witness(doc: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(doc)
    out.pop("witness_sha256", None)
    out["owner_sovereign"] = owner_sovereign_contract()
    out["tool_name"] = TOOL_NAME
    out["schema_version"] = SCHEMA_VERSION
    clean = _sanitize_for_strict_json(out)
    clean["witness_sha256"] = _canonical_sha256(clean)
    return clean


def _error_response(message: str, *, action: str = "", code: str = "VALIDATION_ERROR") -> dict[str, Any]:
    return {
        "ok": False,
        "action": action,
        "error_code": code,
        "error": str(message)[:MAX_ERROR_CHARS],
        "tool_name": TOOL_NAME,
        "schema_version": SCHEMA_VERSION,
        "owner_sovereign": owner_sovereign_contract(),
    }


def _check_input_structure(obj: Any, *, _depth: int = 0) -> None:
    if _depth > MAX_NESTING_DEPTH:
        raise PopGenGWASOracleError(f"Input nesting depth exceeds limit ({MAX_NESTING_DEPTH}).")
    if obj is None or isinstance(obj, bool):
        return
    if isinstance(obj, (int, np.integer)):
        if abs(int(obj)) > 10**18:
            raise PopGenGWASOracleError("Integer argument magnitude exceeds safe bound.")
        return
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        if not math.isfinite(f):
            raise PopGenGWASOracleError("Non-finite float (NaN/Inf) in input payload.")
        if abs(f) > MAX_SAFE_MAGNITUDE:
            raise PopGenGWASOracleError(f"Float magnitude exceeds safe bound ({MAX_SAFE_MAGNITUDE}).")
        return
    if isinstance(obj, str):
        if len(obj) > MAX_STRING_LEN:
            raise PopGenGWASOracleError(f"String length exceeds cap ({MAX_STRING_LEN}).")
        return
    if isinstance(obj, (list, tuple)):
        if len(obj) > MAX_GWAS_PANEL_SNPS:
            raise PopGenGWASOracleError(f"Sequence length exceeds cap ({MAX_GWAS_PANEL_SNPS}).")
        for item in obj:
            _check_input_structure(item, _depth=_depth + 1)
        return
    if isinstance(obj, Mapping):
        if len(obj) > MAX_EPIALLELE_PATTERNS:
            raise PopGenGWASOracleError(f"Mapping key count exceeds cap ({MAX_EPIALLELE_PATTERNS}).")
        for k, v in obj.items():
            if not isinstance(k, str):
                raise PopGenGWASOracleError("All mapping keys must be strings.")
            if len(k) > MAX_STRING_LEN:
                raise PopGenGWASOracleError("Mapping key length exceeds cap.")
            _check_input_structure(v, _depth=_depth + 1)
        return
    raise PopGenGWASOracleError(f"Unsupported input type: {type(obj).__name__}.")


def _check_allowed_keys(params: Mapping[str, Any], allowed: set[str], action_name: str) -> None:
    unknown = set(params.keys()) - allowed
    if unknown:
        raise PopGenGWASOracleError(
            f"Unknown parameter(s) for {action_name}: {sorted(unknown)}."
        )


def _as_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise PopGenGWASOracleError(f"Parameter '{name}' must be a boolean.")
    return val


def _as_int_range(val: Any, lo: int, hi: int, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        raise PopGenGWASOracleError(f"Parameter '{name}' must be an integer.")
    iv = int(val)
    if iv < lo or iv > hi:
        raise PopGenGWASOracleError(f"Parameter '{name}'={iv} out of allowed range [{lo}, {hi}].")
    return iv


def _as_float_range(
    val: Any,
    lo: float,
    hi: float,
    name: str,
    *,
    strict_lo: bool = False,
    strict_hi: bool = False,
) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float, np.integer, np.floating)):
        raise PopGenGWASOracleError(f"Parameter '{name}' must be a finite real number.")
    fv = float(val)
    if not math.isfinite(fv):
        raise PopGenGWASOracleError(f"Parameter '{name}' must be finite (got {val!r}).")
    if (strict_lo and fv <= lo) or (not strict_lo and fv < lo):
        cmp_str = ">" if strict_lo else ">="
        raise PopGenGWASOracleError(f"Parameter '{name}'={fv} must satisfy {name} {cmp_str} {lo}.")
    if (strict_hi and fv >= hi) or (not strict_hi and fv > hi):
        cmp_str = "<" if strict_hi else "<="
        raise PopGenGWASOracleError(f"Parameter '{name}'={fv} must satisfy {name} {cmp_str} {hi}.")
    return 0.0 if fv == 0.0 else fv


def _validate_safe_out_path(raw_path: Any) -> Path | None:
    if not isinstance(raw_path, str) or not raw_path.strip():
        return None
    if "\x00" in raw_path or len(raw_path) > 1024:
        return None
    p = Path(raw_path)
    if not p.is_absolute():
        p = LAB_ROOT / p
    try:
        resolved = p.resolve()
        lab_resolved = LAB_ROOT.resolve()
        resolved.relative_to(lab_resolved)
    except Exception:
        return None
    if resolved.suffix.lower() != ".json":
        return None
    return resolved


def _rel_close(a: float, b: float, rtol: float = 1e-9, atol: float = 1e-12) -> bool:
    if not (math.isfinite(a) and math.isfinite(b)):
        return False
    return abs(a - b) <= max(atol, rtol * max(abs(a), abs(b)))


# ---------------------------------------------------------------------------
# 3. Machine-Precision Pure-Stdlib Statistical Special Functions (Zero SciPy)
# ---------------------------------------------------------------------------

_ACKLAM_A: tuple[float, ...] = (
    -3.969683028665376e01,
    2.209460984245205e02,
    -2.759285104469687e02,
    1.383577518672690e02,
    -3.066479806614716e01,
    2.506628277459239e00,
)
_ACKLAM_B: tuple[float, ...] = (
    -5.447609879822406e01,
    1.615858368580409e02,
    -1.556989798598866e02,
    6.680131188771972e01,
    -1.328068155288572e01,
)
_ACKLAM_C: tuple[float, ...] = (
    -7.784894002430293e-03,
    -3.223964580411365e-01,
    -2.400758277161838e00,
    -2.549732539343734e00,
    4.374664141464968e00,
    2.938163982698783e00,
)
_ACKLAM_D: tuple[float, ...] = (
    7.784695709041462e-03,
    3.224671290700398e-01,
    2.445134137142996e00,
    3.754408661907416e00,
)


def norm_sf(z: float) -> float:
    """Exact upper tail survival function P(Z >= z) = 0.5 * erfc(z / sqrt(2))."""
    return 0.5 * math.erfc(float(z) / SQRT2)


def norm_cdf(z: float) -> float:
    """Exact standard normal CDF Phi(z) = 0.5 * erfc(-z / sqrt(2))."""
    return 0.5 * math.erfc(-float(z) / SQRT2)


def norm_two_sided_p(z: float) -> float:
    """Exact two-sided normal p-value P(|Z| >= |z|) = erfc(|z| / sqrt(2))."""
    return math.erfc(abs(float(z)) / SQRT2)


def _log_norm_sf_large_pos(x: float) -> float:
    """Accurate log P(Z >= x) for large positive x > 10 via Laplace continued fraction."""
    # Mill's ratio R(x) = sf(x) / phi(x) = 1 / (x + 1/(x + 2/(x + 3/(x + ...))))
    cf = 0.0
    for k in range(30, 0, -1):
        cf = k / (x + cf)
    mills = 1.0 / (x + cf)
    return -0.5 * x * x - math.log(SQRT_2PI) + math.log(mills)


def _norm_isf_upper_tail(q: float) -> float:
    """Solve 0.5 * erfc(x / sqrt(2)) = q for q in (0, 0.5] to machine precision (< 1e-15)."""
    if q == 0.5:
        return 0.0
    if q < 0.02425:
        t = math.sqrt(-2.0 * math.log(q))
        c = _ACKLAM_C
        d = _ACKLAM_D
        num = ((((c[0] * t + c[1]) * t + c[2]) * t + c[3]) * t + c[4]) * t + c[5]
        den = (((d[0] * t + d[1]) * t + d[2]) * t + d[3]) * t + 1.0
        x = -(num / den)
    else:
        r = q - 0.5
        r2 = r * r
        a = _ACKLAM_A
        b = _ACKLAM_B
        num = (((((a[0] * r2 + a[1]) * r2 + a[2]) * r2 + a[3]) * r2 + a[4]) * r2 + a[5]) * r
        den = ((((b[0] * r2 + b[1]) * r2 + b[2]) * r2 + b[3]) * r2 + b[4]) * r2 + 1.0
        x = -(num / den)

    # Polish to full IEEE-754 double precision
    if q >= 1.0e-290:
        for _ in range(3):
            sf_val = 0.5 * math.erfc(x / SQRT2)
            err = sf_val - q
            if err == 0.0:
                break
            pdf = math.exp(-0.5 * x * x) / SQRT_2PI
            if pdf == 0.0:
                break
            u = err / pdf
            # Halley refinement step: f'(x) = -phi(x), f''(x) = x * phi(x)
            denom = 1.0 + 0.5 * x * u
            dx = u / denom if abs(denom) > 1e-12 else u
            x += dx
            if abs(dx) <= 1e-15 * max(1.0, abs(x)):
                break
    else:
        # Sub-1e-290 deep tail: solve log(sf(x)) = log(q) via Newton using Laplace CF
        log_q = math.log(q)
        for _ in range(6):
            log_sf = _log_norm_sf_large_pos(x)
            # d/dx log(sf(x)) = -phi(x)/sf(x) = -1 / Mills(x)
            cf = 0.0
            for k in range(30, 0, -1):
                cf = k / (x + cf)
            inv_mills = x + cf
            dx = (log_sf - log_q) / inv_mills
            x += dx
            if abs(dx) <= 1e-15 * max(1.0, abs(x)):
                break
    return x


def norm_isf(p: float) -> float:
    """Exact inverse normal survival function: solves P(Z >= z) = p for p in (0, 1)."""
    pv = _as_float_range(p, 0.0, 1.0, "p", strict_lo=True, strict_hi=True)
    if pv <= 0.5:
        return _norm_isf_upper_tail(pv)
    return -_norm_isf_upper_tail(1.0 - pv)


def norm_ppf(p: float) -> float:
    """Exact inverse standard normal CDF Phi^{-1}(p) for p in (0, 1)."""
    pv = _as_float_range(p, 0.0, 1.0, "p", strict_lo=True, strict_hi=True)
    if pv < 0.5:
        return -_norm_isf_upper_tail(pv)
    if pv > 0.5:
        return _norm_isf_upper_tail(1.0 - pv)
    return 0.0


# Exact median of chi^2_1 distribution = (Phi^{-1}(0.75))^2 = 0.454936423119572...
CHI2_1_MEDIAN: float = norm_ppf(0.75) ** 2
Z_975: float = norm_ppf(0.975)


def regularized_gamma_q(a: float, x: float) -> float:
    """Upper regularized incomplete gamma Q(a, x) = Gamma(a, x) / Gamma(a) to < 1e-14."""
    if a <= 0.0 or not math.isfinite(a):
        raise PopGenGWASOracleError(f"Gamma shape parameter a must be > 0 (got {a}).")
    if x < 0.0 or not math.isfinite(x):
        raise PopGenGWASOracleError(f"Gamma argument x must be >= 0 (got {x}).")
    if x == 0.0:
        return 1.0

    # Exact closed forms for half-integer / integer special cases
    if abs(a - 0.5) < 1e-15:
        return math.erfc(math.sqrt(x))
    if abs(a - 1.0) < 1e-15:
        return math.exp(-x)

    log_pref = -x + a * math.log(x) - math.lgamma(a)
    if x < a + 1.0:
        # Convergent series for lower regularized P(a, x)
        ap = a
        term = 1.0 / a
        total = term
        for _ in range(1000):
            ap += 1.0
            term *= x / ap
            total += term
            if abs(term) <= abs(total) * 1e-16:
                break
        if log_pref < -745.0:
            p_lower = 0.0
        else:
            p_lower = total * math.exp(log_pref)
        return max(0.0, min(1.0, 1.0 - p_lower))

    # Modified Lentz continued fraction for upper regularized Q(a, x)
    tiny = 1.0e-300
    b = x + 1.0 - a
    c = 1.0 / tiny
    d = 1.0 / b if abs(b) > tiny else 1.0 / tiny
    h = d
    for i in range(1, 1000):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < tiny:
            d = tiny
        c = b + an / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-15:
            break
    if log_pref < -745.0:
        return 0.0
    return max(0.0, min(1.0, math.exp(log_pref) * h))


def chi2_sf(x: float, df: float) -> float:
    """Upper tail survival probability P(chi^2_df >= x) to machine precision."""
    xv = float(x)
    dfv = float(df)
    if not (math.isfinite(xv) and math.isfinite(dfv)) or dfv <= 0.0:
        raise PopGenGWASOracleError(f"Invalid chi2_sf inputs: x={x}, df={df}.")
    if xv <= 0.0:
        return 1.0
    if abs(dfv - 1.0) < 1e-15:
        return math.erfc(math.sqrt(0.5 * xv))
    if abs(dfv - 2.0) < 1e-15:
        return math.exp(-0.5 * xv)
    return regularized_gamma_q(0.5 * dfv, 0.5 * xv)


def chi2_even_df_exact_poisson_sf(x: float, k_half_df: int) -> float:
    """Exact closed-form P(chi^2_{2k} >= x) = exp(-x/2) * sum_{j=0}^{k-1} (x/2)^j / j!
    computed overflow-safely in log-space for cross-checking Fisher's combined test.
    """
    if k_half_df < 1:
        raise PopGenGWASOracleError("k_half_df must be >= 1.")
    if x <= 0.0:
        return 1.0
    lam = 0.5 * x
    log_lam = math.log(lam)
    log_terms = [-lam + j * log_lam - math.lgamma(j + 1) for j in range(k_half_df)]
    # Exact sum via sorted exponential terms (all positive; zero cancellation)
    val = math.fsum(math.exp(lt) for lt in log_terms if lt > -745.0)
    return max(0.0, min(1.0, val))


def p_to_chi2_1df(p: float) -> float:
    """Exact inverse of P(chi^2_1 >= x) = p for p in (0, 1]."""
    pv = _as_float_range(p, 0.0, 1.0, "p", strict_lo=True, strict_hi=False)
    if pv == 1.0:
        return 0.0
    z = norm_isf(0.5 * pv)
    return z * z


# ---------------------------------------------------------------------------
# 4. Subsystem 1: HWE Exact Test (Haldane/Wigginton) & Two-Locus LD Oracle
# ---------------------------------------------------------------------------


def _exact_hwe_ratio_le_one(n_rare: int, n_common: int, h_cand: int, h_obs: int) -> bool:
    """Exact arbitrary-precision integer comparison testing P(h_cand) <= P(h_obs).

    Uses P(h + 2) / P(h) = (4 * n11(h) * n22(h)) / ((h + 2) * (h + 1)) across
    only the steps between h_cand and h_obs — zero floating-point tie ambiguity!
    """
    if h_cand == h_obs:
        return True
    lo = min(h_cand, h_obs)
    hi = max(h_cand, h_obs)
    # Compute exact ratio R = P(hi) / P(lo) = num / den
    num = 1
    den = 1
    for h in range(lo, hi, 2):
        n11 = (n_rare - h) // 2
        n22 = (n_common - h) // 2
        num *= 4 * n11 * n22
        den *= (h + 2) * (h + 1)
    if h_cand > h_obs:
        # Want P(hi) <= P(lo) <=> num <= den
        return num <= den
    # h_cand < h_obs: want P(lo) <= P(hi) <=> den <= num
    return den <= num


def compute_hwe_exact(n_aa: int, n_ab: int, n_bb: int, *, include_table: bool = False) -> dict[str, Any]:
    """Exact Haldane (1954) / Wigginton et al. (2005) two-sided HWE exact test
    with exact log-gamma + recurrence cross-check and exact rational tie-breaking.
    """
    n_aa_i = _as_int_range(n_aa, 0, MAX_HWE_N, "n_AA")
    n_ab_i = _as_int_range(n_ab, 0, MAX_HWE_N, "n_AB")
    n_bb_i = _as_int_range(n_bb, 0, MAX_HWE_N, "n_BB")
    N = n_aa_i + n_ab_i + n_bb_i
    if N < 1:
        raise PopGenGWASOracleError("Total diploid sample size N = n_AA + n_AB + n_BB must be >= 1.")
    if N > MAX_HWE_N:
        raise PopGenGWASOracleError(f"Total diploid sample size N={N} exceeds cap ({MAX_HWE_N}).")

    n_a = 2 * n_aa_i + n_ab_i
    n_b = 2 * n_bb_i + n_ab_i
    n_rare = min(n_a, n_b)
    n_common = max(n_a, n_b)

    p_a = n_a / (2.0 * N)
    q_b = n_b / (2.0 * N)
    e_aa = N * p_a * p_a
    e_ab = 2.0 * N * p_a * q_b
    e_bb = N * q_b * q_b
    h_obs = n_ab_i / N
    h_exp = 2.0 * p_a * q_b
    polymorphic = n_rare > 0

    # Enumerate ALL valid heterozygote counts h with same parity as n_rare
    h_min = n_rare & 1
    h_vals = list(range(h_min, n_rare + 1, 2))
    n_states = len(h_vals)

    # Method 1: Exact log-gamma hypergeometric formula
    log_const = (
        math.lgamma(N + 1)
        + math.lgamma(n_rare + 1)
        + math.lgamma(n_common + 1)
        - math.lgamma(2 * N + 1)
    )
    log_probs: list[float] = []
    probs_lgamma: list[float] = []
    for h in h_vals:
        n11 = (n_rare - h) // 2
        n22 = (n_common - h) // 2
        lp = (
            log_const
            + h * LN2
            - math.lgamma(n11 + 1)
            - math.lgamma(h + 1)
            - math.lgamma(n22 + 1)
        )
        log_probs.append(lp)
        probs_lgamma.append(math.exp(lp) if lp > -745.0 else 0.0)

    table_sum_lgamma = math.fsum(probs_lgamma)

    # Method 2: Independent Wigginton (2005) exact recurrence anchored at mode
    mid_raw = int((n_rare * n_common) // (2 * N))
    if (mid_raw & 1) != (n_rare & 1):
        mid_raw += 1
    mid_raw = min(max(mid_raw, h_min), n_rare)
    mid_idx = (mid_raw - h_min) // 2
    rec_unnorm = [0.0] * n_states
    rec_unnorm[mid_idx] = 1.0
    # Step down from mode
    for idx in range(mid_idx, 0, -1):
        h_cur = h_vals[idx]
        n11_cur = (n_rare - h_cur) // 2
        n22_cur = (n_common - h_cur) // 2
        rec_unnorm[idx - 1] = rec_unnorm[idx] * (h_cur * (h_cur - 1)) / (4.0 * (n11_cur + 1) * (n22_cur + 1))
    # Step up from mode
    for idx in range(mid_idx, n_states - 1):
        h_cur = h_vals[idx]
        n11_cur = (n_rare - h_cur) // 2
        n22_cur = (n_common - h_cur) // 2
        rec_unnorm[idx + 1] = rec_unnorm[idx] * (4.0 * n11_cur * n22_cur) / ((h_cur + 2) * (h_cur + 1))
    rec_total = math.fsum(rec_unnorm)
    probs_rec = [w / rec_total for w in rec_unnorm]
    table_sum_rec = math.fsum(probs_rec)

    max_lgamma_rec_diff = max(abs(a - b) for a, b in zip(probs_lgamma, probs_rec))

    # Exact two-sided p-value with zero float-tie ambiguity
    obs_idx = (n_ab_i - h_min) // 2
    lp_obs = log_probs[obs_idx]
    p_obs = probs_rec[obs_idx]

    tail_terms: list[float] = []
    strict_less_terms: list[float] = []
    equal_terms: list[float] = []
    deficit_terms: list[float] = []
    excess_terms: list[float] = []

    for idx, h in enumerate(h_vals):
        pr = probs_rec[idx]
        if h <= n_ab_i:
            deficit_terms.append(pr)
        if h >= n_ab_i:
            excess_terms.append(pr)
        lp = log_probs[idx]
        if lp < lp_obs - 1e-10:
            tail_terms.append(pr)
            strict_less_terms.append(pr)
        elif lp > lp_obs + 1e-10:
            continue
        else:
            # Close in log-space: resolve using exact integer arithmetic!
            le_obs = _exact_hwe_ratio_le_one(n_rare, n_common, h, n_ab_i)
            ge_obs = _exact_hwe_ratio_le_one(n_rare, n_common, n_ab_i, h)
            if le_obs and ge_obs:
                tail_terms.append(pr)
                equal_terms.append(pr)
            elif le_obs:
                tail_terms.append(pr)
                strict_less_terms.append(pr)

    p_exact = min(1.0, math.fsum(tail_terms))
    p_mid = min(1.0, math.fsum(strict_less_terms) + 0.5 * math.fsum(equal_terms))
    p_het_deficit = min(1.0, math.fsum(deficit_terms))
    p_het_excess = min(1.0, math.fsum(excess_terms))

    # Levene (1949) exact conditional expectation identity: E[n_AB | N, n_A] = n_A * n_B / (2N - 1)
    expected_n_ab_table = math.fsum(h * pr for h, pr in zip(h_vals, probs_rec))
    expected_n_ab_levene = (n_a * n_b) / (2.0 * N - 1.0) if N >= 1 else 0.0
    levene_mean_err = abs(expected_n_ab_table - expected_n_ab_levene)

    # Pearson chi-square (1 DOF) and inbreeding coefficient F_IS
    if polymorphic:
        f_is = 1.0 - (h_obs / h_exp)
        chi2_pearson = (
            ((n_aa_i - e_aa) ** 2) / e_aa
            + ((n_ab_i - e_ab) ** 2) / e_ab
            + ((n_bb_i - e_bb) ** 2) / e_bb
        )
        chi2_fis_identity_err = abs(chi2_pearson - N * f_is * f_is)
        p_pearson = chi2_sf(chi2_pearson, 1.0)
    else:
        f_is = 0.0
        chi2_pearson = 0.0
        chi2_fis_identity_err = 0.0
        p_pearson = 1.0

    res: dict[str, Any] = {
        "counts": {"n_AA": n_aa_i, "n_AB": n_ab_i, "n_BB": n_bb_i, "N": N},
        "allele_counts": {"n_A": n_a, "n_B": n_b, "n_rare": n_rare, "n_common": n_common},
        "allele_freqs": {"p_A": p_a, "q_B": q_b},
        "polymorphic": polymorphic,
        "expected_counts": {"E_AA": e_aa, "E_AB": e_ab, "E_BB": e_bb},
        "H_obs": h_obs,
        "H_exp": h_exp,
        "F_IS": f_is,
        "chi2_pearson": chi2_pearson,
        "p_value_pearson": p_pearson,
        "p_value_exact": p_exact,
        "p_value_mid": p_mid,
        "p_value_het_deficit": p_het_deficit,
        "p_value_het_excess": p_het_excess,
        "p_observed_state": p_obs,
        "num_table_states": n_states,
        "witness_metrics": {
            "table_sum_recurrence": table_sum_rec,
            "table_sum_recurrence_err": abs(table_sum_rec - 1.0),
            "table_sum_lgamma": table_sum_lgamma,
            "table_sum_err": abs(table_sum_lgamma - 1.0),
            "lgamma_vs_recurrence_max_diff": max_lgamma_rec_diff,
            "levene_expected_n_AB": expected_n_ab_levene,
            "table_expected_n_AB": expected_n_ab_table,
            "levene_mean_err": levene_mean_err,
            "chi2_equals_N_FIS2_err": chi2_fis_identity_err,
        },
    }
    if include_table:
        if n_states > 1_000:
            raise PopGenGWASOracleError("include_table=True is capped at <= 1000 heterozygote states.")
        res["probability_table"] = [
            {"n_AB": int(h), "prob": float(pr)} for h, pr in zip(h_vals, probs_rec)
        ]
    return res


def _two_locus_em_loglik(
    n_table: list[list[int]],
    p_ab_cap: float,
    p_a_b: float,
    p_ab_low: float,
    p_ab_both_low: float,
) -> float:
    """Observed-data log-likelihood (up to multinomial constant) for 3x3 unphased genotype counts."""
    # Order: (p_AB, p_Ab, p_aB, p_ab)
    p11, p10, p01, p00 = p_ab_cap, p_a_b, p_ab_low, p_ab_both_low
    cell_probs = (
        (p11 * p11, 2.0 * p11 * p10, p10 * p10),
        (2.0 * p11 * p01, 2.0 * (p11 * p00 + p10 * p01), 2.0 * p10 * p00),
        (p01 * p01, 2.0 * p01 * p00, p00 * p00),
    )
    ll = 0.0
    for i in range(3):
        for j in range(3):
            cnt = n_table[i][j]
            if cnt > 0:
                cp = cell_probs[i][j]
                if cp <= 0.0:
                    return -1.0e300
                ll += cnt * math.log(cp)
    return ll


def _run_two_locus_em_from_init(
    n_table: list[list[int]],
    c_AB: int,
    c_Ab: int,
    c_aB: int,
    c_ab: int,
    n_11: int,
    n_hap: int,
    init_theta: float,
    max_iters: int = MAX_LD_EM_ITERS,
    tol: float = 1.0e-14,
) -> tuple[tuple[float, float, float, float], float, int, float, bool]:
    p11 = (c_AB + n_11 * init_theta) / n_hap
    p10 = (c_Ab + n_11 * (1.0 - init_theta)) / n_hap
    p01 = (c_aB + n_11 * (1.0 - init_theta)) / n_hap
    p00 = (c_ab + n_11 * init_theta) / n_hap

    prev_ll = _two_locus_em_loglik(n_table, p11, p10, p01, p00)
    monotonic_ok = True
    max_step = 0.0
    iters = 0
    for it in range(1, max_iters + 1):
        iters = it
        denom = p11 * p00 + p10 * p01
        if denom <= 0.0:
            theta = 0.5
        else:
            theta = (p11 * p00) / denom
        np11 = (c_AB + n_11 * theta) / n_hap
        np10 = (c_Ab + n_11 * (1.0 - theta)) / n_hap
        np01 = (c_aB + n_11 * (1.0 - theta)) / n_hap
        np00 = (c_ab + n_11 * theta) / n_hap

        max_step = max(abs(np11 - p11), abs(np10 - p10), abs(np01 - p01), abs(np00 - p00))
        p11, p10, p01, p00 = np11, np10, np01, np00
        ll = _two_locus_em_loglik(n_table, p11, p10, p01, p00)
        if ll < prev_ll - 1.0e-11:
            monotonic_ok = False
        prev_ll = ll
        if max_step < tol:
            break
    return (p11, p10, p01, p00), prev_ll, iters, max_step, monotonic_ok


def compute_two_locus_ld(
    *,
    haplotype_counts: Mapping[str, Any] | Sequence[Any] | None = None,
    genotype_table_3x3: Sequence[Sequence[Any]] | None = None,
    genotypes_locus1: Sequence[Any] | None = None,
    genotypes_locus2: Sequence[Any] | None = None,
) -> dict[str, Any]:
    """Two-locus haplotype EM phasing & Linkage Disequilibrium oracle
    (D, Lewontin's D', r^2, Hill-Robertson N*r^2 test, exact conservation witnesses).
    """
    provided = sum(
        1
        for x in (
            haplotype_counts is not None,
            genotype_table_3x3 is not None,
            (genotypes_locus1 is not None or genotypes_locus2 is not None),
        )
        if x
    )
    if provided != 1:
        raise PopGenGWASOracleError(
            "Provide exactly ONE of 'haplotype_counts', 'genotype_table_3x3', or ('genotypes_locus1', 'genotypes_locus2')."
        )

    em_info: dict[str, Any] | None = None
    mode: str
    n_hap: int
    n_diploid: float

    if haplotype_counts is not None:
        mode = "phased_haplotypes"
        if isinstance(haplotype_counts, Mapping):
            _check_allowed_keys(haplotype_counts, {"AB", "Ab", "aB", "ab"}, "haplotype_counts")
            for k in ("AB", "Ab", "aB", "ab"):
                if k not in haplotype_counts:
                    raise PopGenGWASOracleError(f"haplotype_counts missing required key '{k}'.")
            h_ab_cap = _as_int_range(haplotype_counts["AB"], 0, MAX_LD_INDIVIDUALS, "AB")
            h_a_b = _as_int_range(haplotype_counts["Ab"], 0, MAX_LD_INDIVIDUALS, "Ab")
            h_ab_low = _as_int_range(haplotype_counts["aB"], 0, MAX_LD_INDIVIDUALS, "aB")
            h_ab_both = _as_int_range(haplotype_counts["ab"], 0, MAX_LD_INDIVIDUALS, "ab")
        elif isinstance(haplotype_counts, (list, tuple)) and len(haplotype_counts) == 4:
            h_ab_cap = _as_int_range(haplotype_counts[0], 0, MAX_LD_INDIVIDUALS, "haplotype_counts[0]")
            h_a_b = _as_int_range(haplotype_counts[1], 0, MAX_LD_INDIVIDUALS, "haplotype_counts[1]")
            h_ab_low = _as_int_range(haplotype_counts[2], 0, MAX_LD_INDIVIDUALS, "haplotype_counts[2]")
            h_ab_both = _as_int_range(haplotype_counts[3], 0, MAX_LD_INDIVIDUALS, "haplotype_counts[3]")
        else:
            raise PopGenGWASOracleError("haplotype_counts must be a 4-element list [AB, Ab, aB, ab] or dict.")

        n_hap = h_ab_cap + h_a_b + h_ab_low + h_ab_both
        if n_hap < 1:
            raise PopGenGWASOracleError("Total haplotype count must be >= 1.")
        n_diploid = n_hap / 2.0
        p11 = h_ab_cap / n_hap
        p10 = h_a_b / n_hap
        p01 = h_ab_low / n_hap
        p00 = h_ab_both / n_hap
        p_A_obs = (h_ab_cap + h_a_b) / n_hap
        p_B_obs = (h_ab_cap + h_ab_low) / n_hap
    else:
        mode = "unphased_diploid_em"
        if genotype_table_3x3 is not None:
            if not isinstance(genotype_table_3x3, (list, tuple)) or len(genotype_table_3x3) != 3:
                raise PopGenGWASOracleError("genotype_table_3x3 must be a 3x3 list of non-negative integer counts.")
            n_table = []
            for r_idx, row in enumerate(genotype_table_3x3):
                if not isinstance(row, (list, tuple)) or len(row) != 3:
                    raise PopGenGWASOracleError(f"genotype_table_3x3 row {r_idx} must have length 3.")
                n_table.append([
                    _as_int_range(row[c_idx], 0, MAX_LD_INDIVIDUALS, f"genotype_table_3x3[{r_idx}][{c_idx}]")
                    for c_idx in range(3)
                ])
        else:
            if genotypes_locus1 is None or genotypes_locus2 is None:
                raise PopGenGWASOracleError("Both 'genotypes_locus1' and 'genotypes_locus2' are required.")
            if not isinstance(genotypes_locus1, (list, tuple)) or not isinstance(genotypes_locus2, (list, tuple)):
                raise PopGenGWASOracleError("Genotype vectors must be sequences of integers in {0, 1, 2}.")
            if len(genotypes_locus1) != len(genotypes_locus2) or len(genotypes_locus1) < 1:
                raise PopGenGWASOracleError("Genotype vectors must be non-empty and have equal length.")
            if len(genotypes_locus1) > MAX_LD_GENOTYPE_VEC_LEN:
                raise PopGenGWASOracleError(f"Genotype vector length exceeds cap ({MAX_LD_GENOTYPE_VEC_LEN}).")
            n_table = [[0, 0, 0], [0, 0, 0], [0, 0, 0]]
            # Convention: genotype code 2 -> AA (row 0), 1 -> Aa (row 1), 0 -> aa (row 2)
            for idx, (g1, g2) in enumerate(zip(genotypes_locus1, genotypes_locus2)):
                v1 = _as_int_range(g1, 0, 2, f"genotypes_locus1[{idx}]")
                v2 = _as_int_range(g2, 0, 2, f"genotypes_locus2[{idx}]")
                n_table[2 - v1][2 - v2] += 1

        N_ind = sum(sum(row) for row in n_table)
        if N_ind < 1:
            raise PopGenGWASOracleError("Total diploid sample count in 3x3 genotype table must be >= 1.")
        if N_ind > MAX_LD_INDIVIDUALS:
            raise PopGenGWASOracleError(f"Total diploid sample count exceeds cap ({MAX_LD_INDIVIDUALS}).")
        n_diploid = float(N_ind)
        n_hap = 2 * N_ind

        # Unambiguous gamete counts
        c_AB = 2 * n_table[0][0] + n_table[0][1] + n_table[1][0]
        c_Ab = 2 * n_table[0][2] + n_table[0][1] + n_table[1][2]
        c_aB = 2 * n_table[2][0] + n_table[1][0] + n_table[2][1]
        c_ab = 2 * n_table[2][2] + n_table[1][2] + n_table[2][1]
        n_11 = n_table[1][1]

        n_A_total = 2 * sum(n_table[0]) + sum(n_table[1])
        n_B_total = 2 * (n_table[0][0] + n_table[1][0] + n_table[2][0]) + (n_table[0][1] + n_table[1][1] + n_table[2][1])
        p_A_obs = n_A_total / n_hap
        p_B_obs = n_B_total / n_hap

        if n_11 == 0:
            p11, p10, p01, p00 = c_AB / n_hap, c_Ab / n_hap, c_aB / n_hap, c_ab / n_hap
            ll = _two_locus_em_loglik(n_table, p11, p10, p01, p00)
            em_info = {
                "em_iterations": 0,
                "em_converged": True,
                "em_monotonic": True,
                "em_max_step_residual": 0.0,
                "observed_log_likelihood": ll,
                "double_heterozygote_count": 0,
                "global_mle_starts_evaluated": 1,
            }
        else:
            # Multi-start global MLE over [equilibrium, coupling-biased, repulsion-biased]
            starts = (0.5, 0.9, 0.1)
            best = None
            for th0 in starts:
                cand = _run_two_locus_em_from_init(n_table, c_AB, c_Ab, c_aB, c_ab, n_11, n_hap, th0)
                if best is None or cand[1] > best[1] + 1e-12:
                    best = cand
            assert best is not None
            (p11, p10, p01, p00), best_ll, iters, max_step, mono_ok = best
            em_info = {
                "em_iterations": iters,
                "em_converged": bool(max_step < 1.0e-12),
                "em_monotonic": bool(mono_ok),
                "em_max_step_residual": max_step,
                "observed_log_likelihood": best_ll,
                "double_heterozygote_count": n_11,
                "global_mle_starts_evaluated": len(starts),
            }

    # Exact probability conservation & marginal witnesses
    prob_sum = p11 + p10 + p01 + p00
    p_A = p11 + p10
    p_a = p01 + p00
    p_B = p11 + p01
    p_b = p10 + p00

    marginal_A_err = abs(p_A - p_A_obs)
    marginal_B_err = abs(p_B - p_B_obs)
    prob_sum_err = abs(prob_sum - 1.0)

    D_direct = p11 - p_A * p_B
    D_cross = p11 * p00 - p10 * p01
    D_identity_err = abs(D_direct - D_cross)
    D = D_direct

    denom_var = p_A * p_a * p_B * p_b
    polymorphic_both = denom_var > 0.0

    if polymorphic_both:
        D_max = min(p_A * p_b, p_a * p_B) if D >= 0.0 else min(p_A * p_B, p_a * p_b)
        D_prime = (D / D_max) if D_max > 0.0 else 0.0
        D_prime = max(-1.0, min(1.0, D_prime))
        abs_D_prime = abs(D_prime)
        r = max(-1.0, min(1.0, D / math.sqrt(denom_var)))
        r2 = min(1.0, (D * D) / denom_var)
        hill_robertson_stat = n_hap * r2
        diploid_N_r2 = n_diploid * r2
        p_value_ld = chi2_sf(hill_robertson_stat, 1.0)

        # Cross-check exact 2x2 contingency table Pearson chi2 == n_hap * r^2
        obs_h = (n_hap * p11, n_hap * p10, n_hap * p01, n_hap * p00)
        exp_h = (n_hap * p_A * p_B, n_hap * p_A * p_b, n_hap * p_a * p_B, n_hap * p_a * p_b)
        chi2_2x2 = math.fsum(((o - e) ** 2) / e for o, e in zip(obs_h, exp_h) if e > 0.0)
        hr_identity_err = abs(chi2_2x2 - hill_robertson_stat)
    else:
        D_max = 0.0
        D_prime = 0.0
        abs_D_prime = 0.0
        r = 0.0
        r2 = 0.0
        hill_robertson_stat = 0.0
        diploid_N_r2 = 0.0
        p_value_ld = 1.0
        chi2_2x2 = 0.0
        hr_identity_err = 0.0

    out: dict[str, Any] = {
        "mode": mode,
        "n_haplotypes": n_hap,
        "n_diploid": n_diploid,
        "polymorphic_both_loci": polymorphic_both,
        "haplotype_freqs": {"AB": p11, "Ab": p10, "aB": p01, "ab": p00},
        "allele_freqs": {"p_A": p_A, "p_a": p_a, "p_B": p_B, "p_b": p_b},
        "D": D,
        "D_max": D_max,
        "D_prime": D_prime,
        "abs_D_prime": abs_D_prime,
        "r": r,
        "r2": r2,
        "hill_robertson_stat": hill_robertson_stat,
        "diploid_N_r2": diploid_N_r2,
        "chi2_2x2": chi2_2x2,
        "p_value_ld": p_value_ld,
        "witness_metrics": {
            "haplotype_prob_sum": prob_sum,
            "haplotype_prob_sum_err": prob_sum_err,
            "marginal_A_err": marginal_A_err,
            "marginal_B_err": marginal_B_err,
            "D_cross_product_identity_err": D_identity_err,
            "hill_robertson_chi2_identity_err": hr_identity_err,
            "r2_le_abs_D_prime": bool(r2 <= abs_D_prime + 1.0e-12),
        },
    }
    if em_info is not None:
        out["em_phasing"] = em_info
    return out


def hwe_exact_and_ld_oracle_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 1: Exact HWE (Haldane/Wigginton) and/or Two-Locus Haplotype EM & LD Oracle."""
    allowed = {
        "n_AA", "n_AB", "n_BB", "hwe_counts", "include_table",
        "haplotype_counts", "genotype_table_3x3", "genotypes_locus1", "genotypes_locus2",
    }
    _check_allowed_keys(params, allowed, "hwe_exact_and_ld_oracle")

    has_hwe = any(k in params for k in ("n_AA", "n_AB", "n_BB", "hwe_counts"))
    has_ld = any(k in params for k in ("haplotype_counts", "genotype_table_3x3", "genotypes_locus1", "genotypes_locus2"))
    if not has_hwe and not has_ld:
        raise PopGenGWASOracleError(
            "Provide HWE genotype counts ('hwe_counts' or 'n_AA'/'n_AB'/'n_BB') and/or LD inputs."
        )

    inputs_echo: dict[str, Any] = {}
    hwe_res: dict[str, Any] | None = None
    ld_res: dict[str, Any] | None = None

    if has_hwe:
        include_table = _as_bool(params.get("include_table", False), "include_table")
        if "hwe_counts" in params:
            hc = params["hwe_counts"]
            if isinstance(hc, Mapping):
                _check_allowed_keys(hc, {"n_AA", "n_AB", "n_BB"}, "hwe_counts")
                n_aa, n_ab, n_bb = hc.get("n_AA"), hc.get("n_AB"), hc.get("n_BB")
            elif isinstance(hc, (list, tuple)) and len(hc) == 3:
                n_aa, n_ab, n_bb = hc[0], hc[1], hc[2]
            else:
                raise PopGenGWASOracleError("hwe_counts must be [n_AA, n_AB, n_BB] or {'n_AA', 'n_AB', 'n_BB'}.")
        else:
            if not all(k in params for k in ("n_AA", "n_AB", "n_BB")):
                raise PopGenGWASOracleError("All three of 'n_AA', 'n_AB', 'n_BB' are required for HWE.")
            n_aa, n_ab, n_bb = params["n_AA"], params["n_AB"], params["n_BB"]
        hwe_res = compute_hwe_exact(n_aa, n_ab, n_bb, include_table=include_table)
        inputs_echo["hwe_counts"] = [
            hwe_res["counts"]["n_AA"],
            hwe_res["counts"]["n_AB"],
            hwe_res["counts"]["n_BB"],
        ]

    if has_ld:
        ld_res = compute_two_locus_ld(
            haplotype_counts=params.get("haplotype_counts"),
            genotype_table_3x3=params.get("genotype_table_3x3"),
            genotypes_locus1=params.get("genotypes_locus1"),
            genotypes_locus2=params.get("genotypes_locus2"),
        )
        for k in ("haplotype_counts", "genotype_table_3x3", "genotypes_locus1", "genotypes_locus2"):
            if k in params and params[k] is not None:
                inputs_echo[k] = copy.deepcopy(params[k])

    doc: dict[str, Any] = {
        "ok": True,
        "action": "hwe_exact_and_ld_oracle",
        "witness_kind": "hwe_exact_and_ld",
        "inputs": inputs_echo,
    }
    if hwe_res is not None:
        doc["hwe"] = hwe_res
    if ld_res is not None:
        doc["ld"] = ld_res
    return _seal_witness(doc)


# ---------------------------------------------------------------------------
# 5. Subsystem 2: Exact Discrete Wright-Fisher Markov Chain & Kimura Diffusion
# ---------------------------------------------------------------------------


def kimura_fixation_probability(
    N: int,
    s: float,
    p: float,
    *,
    h: float = 0.5,
    fitness_model: str = "kimura_2s",
) -> float:
    """Exact Kimura diffusion fixation probability.

    Under default `fitness_model="kimura_2s"` (w_AA = 1+2s, w_Aa = 1+2hs, w_aa = 1):
      - For additive h == 0.5:
          u_Kimura(p) = (1 - exp(-4 N s p)) / (1 - exp(-4 N s))
        evaluated stably via math.expm1 (exact limit u(p) = p as s -> 0).
      - For general dominance h:
          u_Kimura(p) = int_0^p G(x) dx / int_0^1 G(x) dx,
          G(x) = exp(-4 N s x * (2 h + (1 - 2 h) x))
        evaluated via 64-point Gauss-Legendre quadrature with log-shift scaling.
    Under `fitness_model="crow_s"` (w_AA = 1+s, w_Aa = 1+hs, w_aa = 1):
      effective selection scale is 2 N s (half of 4 N s).
    """
    if p <= 0.0:
        return 0.0
    if p >= 1.0:
        return 1.0

    gamma = (4.0 * N * s) if fitness_model == "kimura_2s" else (2.0 * N * s)
    if abs(gamma) < 1.0e-12:
        return p

    if abs(h - 0.5) < 1.0e-12:
        # u(p) = (1 - exp(-gamma * p)) / (1 - exp(-gamma))
        if abs(gamma) < 1.0e-6:
            # 4th-order Taylor expansion avoids 0/0 cancellation
            gp = gamma * p
            num = gp * (1.0 - 0.5 * gp + (gp * gp) / 6.0 - (gp * gp * gp) / 24.0)
            den = gamma * (1.0 - 0.5 * gamma + (gamma * gamma) / 6.0 - (gamma * gamma * gamma) / 24.0)
            return max(0.0, min(1.0, num / den))
        if gamma > 0.0:
            # Both exp(-gamma*p) and exp(-gamma) are in (0, 1] — zero overflow
            return max(0.0, min(1.0, math.expm1(-gamma * p) / math.expm1(-gamma)))
        # gamma < 0: factor out exp(-gamma) = exp(|gamma|) to prevent overflow!
        # (1 - exp(|g| p)) / (1 - exp(|g|)) = exp(-|g|(1-p)) * (1 - exp(-|g|p)) / (1 - exp(-|g|))
        ag = -gamma
        log_num = -ag * (1.0 - p) + math.log(-math.expm1(-ag * p))
        log_den = math.log(-math.expm1(-ag))
        return max(0.0, min(1.0, math.exp(log_num - log_den)))

    # General dominance h != 0.5 via 64-point Gauss-Legendre quadrature
    nodes, weights = np.polynomial.legendre.leggauss(64)

    def _log_G(x: np.ndarray) -> np.ndarray:
        return -gamma * x * (2.0 * h + (1.0 - 2.0 * h) * x)

    x_left = 0.5 * p * (nodes + 1.0)
    w_left = 0.5 * p * weights
    x_right = p + 0.5 * (1.0 - p) * (nodes + 1.0)
    w_right = 0.5 * (1.0 - p) * weights

    lg_left = _log_G(x_left)
    lg_right = _log_G(x_right)
    shift = float(max(np.max(lg_left), np.max(lg_right)))
    int_left = float(np.sum(w_left * np.exp(lg_left - shift)))
    int_right = float(np.sum(w_right * np.exp(lg_right - shift)))
    denom = int_left + int_right
    if denom <= 0.0:
        return 0.0
    return max(0.0, min(1.0, int_left / denom))


def build_wright_fisher_matrix(
    N: int,
    s: float = 0.0,
    h: float = 0.5,
    mu: float = 0.0,
    nu: float = 0.0,
    *,
    fitness_model: str = "kimura_2s",
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Build exact (2N+1) x (2N+1) diploid Wright-Fisher transition matrix P."""
    M = 2 * N
    states = np.arange(M + 1, dtype=np.float64)
    p_vec = states / float(M)
    q_vec = 1.0 - p_vec

    if fitness_model == "kimura_2s":
        w_AA = 1.0 + 2.0 * s
        w_Aa = 1.0 + 2.0 * h * s
        w_aa = 1.0
    elif fitness_model == "crow_s":
        w_AA = 1.0 + s
        w_Aa = 1.0 + h * s
        w_aa = 1.0
    else:
        raise PopGenGWASOracleError(f"Unknown fitness_model {fitness_model!r}. Use 'kimura_2s' or 'crow_s'.")

    if w_AA <= 0.0 or w_Aa <= 0.0 or w_aa <= 0.0:
        raise PopGenGWASOracleError(
            f"Relative fitnesses must be strictly positive (got w_AA={w_AA}, w_Aa={w_Aa}, w_aa={w_aa})."
        )

    w_bar = p_vec * p_vec * w_AA + 2.0 * p_vec * q_vec * w_Aa + q_vec * q_vec * w_aa
    if float(np.min(w_bar)) <= 0.0:
        raise PopGenGWASOracleError("Mean population fitness w_bar became non-positive.")
    p_sel = (p_vec * p_vec * w_AA + p_vec * q_vec * w_Aa) / w_bar
    p_sel = np.clip(p_sel, 0.0, 1.0)
    p_sel[0] = 0.0
    p_sel[M] = 1.0

    # Post-mutation allele frequency p' = p_sel*(1 - mu) + (1 - p_sel)*nu
    p_prime = p_sel * (1.0 - mu) + (1.0 - p_sel) * nu
    p_prime = np.clip(p_prime, 0.0, 1.0)
    if mu == 0.0 and nu == 0.0:
        p_prime[0] = 0.0
        p_prime[M] = 1.0
    elif mu == 0.0:
        p_prime[M] = 1.0
    elif nu == 0.0:
        p_prime[0] = 0.0

    P = np.zeros((M + 1, M + 1), dtype=np.float64)
    for i in range(M + 1):
        pp = float(p_prime[i])
        if pp <= 0.0:
            P[i, 0] = 1.0
        elif pp >= 1.0:
            P[i, M] = 1.0
        else:
            qq = 1.0 - pp
            ratio_up = pp / qq
            ratio_dn = qq / pp
            mode = min(M, max(0, int(math.floor((M + 1) * pp))))
            row = np.zeros(M + 1, dtype=np.float64)
            row[mode] = 1.0
            for j in range(mode, 0, -1):
                val = row[j] * (float(j) / float(M - j + 1)) * ratio_dn
                if val == 0.0:
                    break
                row[j - 1] = val
            for j in range(mode, M):
                val = row[j] * (float(M - j) / float(j + 1)) * ratio_up
                if val == 0.0:
                    break
                row[j + 1] = val
            row_total = math.fsum(row.tolist())
            P[i, :] = row / row_total

    row_sums = np.sum(P, axis=1)
    max_row_sum_err = float(np.max(np.abs(row_sums - 1.0)))
    min_entry = float(np.min(P))
    # Verify exact single-step binomial mean E[j/M | i] == p'_i and variance Var(j/M | i) == p'_i(1-p'_i)/M
    step_means = P @ p_vec
    mean_err = float(np.max(np.abs(step_means - p_prime)))
    step_e2 = P @ (p_vec * p_vec)
    step_vars = step_e2 - step_means * step_means
    expected_vars = p_prime * (1.0 - p_prime) / float(M)
    var_err = float(np.max(np.abs(step_vars - expected_vars)))

    metrics = {
        "max_row_sum_err": max_row_sum_err,
        "min_matrix_entry": min_entry,
        "single_step_mean_err": mean_err,
        "single_step_var_err": var_err,
    }
    return P, p_prime, metrics


def wright_fisher_and_kimura_diffusion_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 2: Exact Discrete Wright-Fisher Markov Chain & Kimura Diffusion Oracle."""
    allowed = {
        "N", "s", "h", "mu", "nu", "initial_count", "initial_freq",
        "generations", "fitness_model", "include_full_vectors",
    }
    _check_allowed_keys(params, allowed, "wright_fisher_and_kimura_diffusion")

    N = _as_int_range(params.get("N", 20), 1, MAX_WF_N, "N")
    M = 2 * N
    s = _as_float_range(params.get("s", 0.0), -0.999999, 10.0, "s")
    h = _as_float_range(params.get("h", 0.5), -2.0, 3.0, "h")
    mu = _as_float_range(params.get("mu", 0.0), 0.0, 1.0, "mu")
    nu = _as_float_range(params.get("nu", 0.0), 0.0, 1.0, "nu")
    fitness_model = params.get("fitness_model", "kimura_2s")
    if not isinstance(fitness_model, str) or fitness_model not in ("kimura_2s", "crow_s"):
        raise PopGenGWASOracleError("Parameter 'fitness_model' must be 'kimura_2s' or 'crow_s'.")
    include_full = _as_bool(params.get("include_full_vectors", False), "include_full_vectors")
    generations = _as_int_range(params.get("generations", min(30, 2 * N)), 0, MAX_WF_GENERATIONS, "generations")

    if "initial_count" in params and "initial_freq" in params:
        raise PopGenGWASOracleError("Provide at most one of 'initial_count' or 'initial_freq'.")
    if "initial_count" in params:
        i0 = _as_int_range(params["initial_count"], 0, M, "initial_count")
    elif "initial_freq" in params:
        p0_req = _as_float_range(params["initial_freq"], 0.0, 1.0, "initial_freq")
        i0 = int(round(p0_req * M))
        i0 = min(max(i0, 0), M)
    else:
        i0 = max(1, M // 4)
    p0 = i0 / float(M)

    P, p_prime, matrix_metrics = build_wright_fisher_matrix(
        N=N, s=s, h=h, mu=mu, nu=nu, fitness_model=fitness_model
    )
    p_grid = np.arange(M + 1, dtype=np.float64) / float(M)
    het_grid = 2.0 * p_grid * (1.0 - p_grid)

    # Propagate distribution over `generations` steps from state i0
    dist = np.zeros(M + 1, dtype=np.float64)
    dist[i0] = 1.0
    H0 = float(het_grid[i0])
    het_trajectory = [H0]
    for _ in range(generations):
        dist = dist @ P
        het_trajectory.append(float(np.dot(dist, het_grid)))

    # Neutral heterozygosity decay reference: H_0 * (1 - 1/(2N))^t
    neutral_decay_factor = 1.0 - 1.0 / float(M)
    neutral_het_pred = [H0 * (neutral_decay_factor ** t) for t in range(generations + 1)]
    neutral_het_max_err = max(abs(a - b) for a, b in zip(het_trajectory, neutral_het_pred))

    regime: str
    absorbing_block: dict[str, Any] | None = None
    stationary_block: dict[str, Any] | None = None
    kimura_block: dict[str, Any] | None = None

    if mu == 0.0 and nu == 0.0:
        regime = "absorbing_two_boundary"
        Q = P[1:M, 1:M]
        I_minus_Q = np.eye(M - 1, dtype=np.float64) - Q
        r_loss = P[1:M, 0]
        r_fix = P[1:M, M]

        u_int = np.linalg.solve(I_minus_Q, r_fix)
        v_int = np.linalg.solve(I_minus_Q, r_loss)
        t_int = np.linalg.solve(I_minus_Q, np.ones(M - 1, dtype=np.float64))

        u_resid = float(np.max(np.abs(I_minus_Q @ u_int - r_fix)))
        v_resid = float(np.max(np.abs(I_minus_Q @ v_int - r_loss)))
        t_resid = float(np.max(np.abs(I_minus_Q @ t_int - 1.0)))

        # Conditional mean time to fixation: (I - Q) (u * t_fix) = u
        w_fix = np.linalg.solve(I_minus_Q, u_int)
        w_fix_resid = float(np.max(np.abs(I_minus_Q @ w_fix - u_int)))
        t_fix_int = np.where(u_int > 1e-300, w_fix / np.maximum(u_int, 1e-300), 0.0)

        u_full = np.concatenate(([0.0], u_int, [1.0]))
        v_full = np.concatenate(([1.0], v_int, [0.0]))
        t_abs_full = np.concatenate(([0.0], t_int, [0.0]))
        t_fix_full = np.concatenate(([0.0], t_fix_int, [0.0]))

        uv_sum_err = float(np.max(np.abs(u_full + v_full - 1.0)))
        neutral_u_identity_err = float(np.max(np.abs(u_full - p_grid)))

        # Kimura diffusion cross-check across all states
        u_kimura_full = np.array(
            [kimura_fixation_probability(N, s, float(px), h=h, fitness_model=fitness_model) for px in p_grid],
            dtype=np.float64,
        )
        kimura_max_abs_diff = float(np.max(np.abs(u_full - u_kimura_full)))
        kimura_init_val = float(u_kimura_full[i0])
        kimura_init_abs_diff = abs(float(u_full[i0]) - kimura_init_val)

        # Kimura-Ohta neutral conditional fixation time (for s == 0, 0 < p < 1)
        if abs(s) < 1e-15 and 0 < i0 < M:
            t_fix_kimura_neutral = -4.0 * N * ((1.0 - p0) / p0) * math.log1p(-p0)
        elif abs(s) < 1e-15 and i0 == M:
            t_fix_kimura_neutral = 0.0
        else:
            t_fix_kimura_neutral = None

        absorbing_block = {
            "fixation_prob_initial": float(u_full[i0]),
            "loss_prob_initial": float(v_full[i0]),
            "mean_absorption_time_initial": float(t_abs_full[i0]),
            "mean_conditional_fixation_time_initial": float(t_fix_full[i0]),
            "fixation_prob_new_mutant": float(u_full[1]),
            "mean_absorption_time_new_mutant": float(t_abs_full[1]),
            "mean_conditional_fixation_time_new_mutant": float(t_fix_full[1]),
            "fixation_linear_residual_inf": u_resid,
            "loss_linear_residual_inf": v_resid,
            "absorption_time_linear_residual_inf": t_resid,
            "conditional_fixation_residual_inf": w_fix_resid,
            "fixation_plus_loss_unity_err": uv_sum_err,
            "neutral_u_equals_p_max_err": neutral_u_identity_err,
            "is_neutral": bool(abs(s) < 1e-15),
        }
        if include_full:
            absorbing_block["fixation_probs"] = u_full.tolist()
            absorbing_block["mean_absorption_times"] = t_abs_full.tolist()
            absorbing_block["mean_conditional_fixation_times"] = t_fix_full.tolist()

        kimura_block = {
            "kimura_fixation_prob_initial": kimura_init_val,
            "kimura_fixation_prob_new_mutant": float(u_kimura_full[1]),
            "discrete_vs_kimura_initial_abs_diff": kimura_init_abs_diff,
            "discrete_vs_kimura_max_abs_diff": kimura_max_abs_diff,
            "scaled_selection_4Ns": 4.0 * N * s if fitness_model == "kimura_2s" else 2.0 * N * s,
            "kimura_ohta_neutral_cond_fix_time_initial": t_fix_kimura_neutral,
        }
        if include_full:
            kimura_block["kimura_fixation_probs"] = u_kimura_full.tolist()

    elif mu > 0.0 and nu > 0.0 and (mu + nu) < 2.0:
        regime = "ergodic_mutation_drift"
        # Solve pi P = pi, sum(pi) = 1 => (P^T - I) pi = 0 with last row replaced by 1s
        A = P.T - np.eye(M + 1, dtype=np.float64)
        A[-1, :] = 1.0
        rhs = np.zeros(M + 1, dtype=np.float64)
        rhs[-1] = 1.0
        pi = np.linalg.solve(A, rhs)
        pi_sum = float(np.sum(pi))
        pi_min = float(np.min(pi))
        pi_resid = float(np.max(np.abs(pi @ P - pi)))
        pi_mean_p = float(np.dot(pi, p_grid))
        pi_het = float(np.dot(pi, het_grid))

        # Exact finite-N neutral mutation-drift identities
        p_hat_neutral = nu / (mu + nu)
        a_mut = 1.0 - mu - nu
        denom_exact = float(M) - float(M - 1) * (a_mut * a_mut)
        var_p_exact_neutral = (p_hat_neutral * (1.0 - p_hat_neutral)) / denom_exact if denom_exact > 0.0 else 0.0
        het_exact_neutral = 2.0 * p_hat_neutral * (1.0 - p_hat_neutral) - 2.0 * var_p_exact_neutral

        stationary_block = {
            "stationary_residual_inf": pi_resid,
            "stationary_sum": pi_sum,
            "stationary_sum_err": abs(pi_sum - 1.0),
            "stationary_min_prob": pi_min,
            "stationary_mean_freq": pi_mean_p,
            "stationary_heterozygosity": pi_het,
            "neutral_equilibrium_freq_theory": p_hat_neutral,
            "neutral_mean_freq_err": abs(pi_mean_p - p_hat_neutral),
            "neutral_finite_N_het_theory": het_exact_neutral,
            "neutral_finite_N_het_err": abs(pi_het - het_exact_neutral),
            "is_neutral": bool(abs(s) < 1e-15),
        }
        if include_full:
            stationary_block["stationary_distribution"] = pi.tolist()
    else:
        # One-way mutation (single absorbing boundary: 0 if mu > 0, M if nu > 0; or flip if mu=nu=1)
        if mu > 0.0 and nu == 0.0:
            regime = "absorbing_loss_only"
            Q = P[1:, 1:]
            I_minus_Q = np.eye(M, dtype=np.float64) - Q
            t_int = np.linalg.solve(I_minus_Q, np.ones(M, dtype=np.float64))
            t_resid = float(np.max(np.abs(I_minus_Q @ t_int - 1.0)))
            t_full = np.concatenate(([0.0], t_int))
            absorbing_block = {
                "fixation_prob_initial": 0.0,
                "loss_prob_initial": 1.0,
                "mean_absorption_time_initial": float(t_full[i0]),
                "absorption_time_linear_residual_inf": t_resid,
                "absorbing_state": 0,
            }
        elif nu > 0.0 and mu == 0.0:
            regime = "absorbing_fixation_only"
            Q = P[:M, :M]
            I_minus_Q = np.eye(M, dtype=np.float64) - Q
            t_int = np.linalg.solve(I_minus_Q, np.ones(M, dtype=np.float64))
            t_resid = float(np.max(np.abs(I_minus_Q @ t_int - 1.0)))
            t_full = np.concatenate((t_int, [0.0]))
            absorbing_block = {
                "fixation_prob_initial": 1.0,
                "loss_prob_initial": 0.0,
                "mean_absorption_time_initial": float(t_full[i0]),
                "absorption_time_linear_residual_inf": t_resid,
                "absorbing_state": M,
            }
        else:
            # mu == 1.0 and nu == 1.0 (periodic deterministic allele-flip chain)
            regime = "periodic_deterministic_flip"
            stationary_block = {
                "stationary_residual_inf": 0.0,
                "note": "mu=1, nu=1 produces a period-2 deterministic allele inversion chain.",
            }

    doc: dict[str, Any] = {
        "ok": True,
        "action": "wright_fisher_and_kimura_diffusion",
        "witness_kind": "wright_fisher_and_kimura",
        "inputs": {
            "N": N,
            "M_alleles": M,
            "s": s,
            "h": h,
            "mu": mu,
            "nu": nu,
            "initial_count": i0,
            "initial_freq": p0,
            "generations": generations,
            "fitness_model": fitness_model,
        },
        "regime": regime,
        "matrix_witness": matrix_metrics,
        "heterozygosity_decay": {
            "H0": H0,
            "H_final": het_trajectory[-1],
            "neutral_predicted_H_final": neutral_het_pred[-1],
            "neutral_decay_factor": neutral_decay_factor,
            "neutral_decay_max_abs_err": neutral_het_max_err,
            "generations": generations,
            "trajectory": het_trajectory if generations <= 200 else [het_trajectory[0], het_trajectory[-1]],
        },
    }
    if absorbing_block is not None:
        doc["absorbing"] = absorbing_block
    if kimura_block is not None:
        doc["kimura_diffusion"] = kimura_block
    if stationary_block is not None:
        doc["stationary"] = stationary_block
    return _seal_witness(doc)


# ---------------------------------------------------------------------------
# 6. Subsystem 3: Population Structure (F-Statistics, Wahlund) & Coalescent
# ---------------------------------------------------------------------------


def _compute_single_locus_fst(
    allele_freqs: list[float],
    sample_sizes: list[int],
    obs_het_per_pop: list[float] | None,
) -> dict[str, Any]:
    """Compute exact Wright F-stats, Wahlund identity, Weir-Cockerham & Hudson F_ST."""
    r = len(allele_freqs)
    total_n = sum(sample_sizes)
    weights = [n_i / float(total_n) for n_i in sample_sizes]

    # Pooled allele frequency & weighted variance
    p_bar = math.fsum(w * p for w, p in zip(weights, allele_freqs))
    q_bar = 1.0 - p_bar
    var_p = math.fsum(w * ((p - p_bar) ** 2) for w, p in zip(weights, allele_freqs))

    # Expected heterozygosities H_S, H_T and exact Wahlund deficit
    H_S_per_pop = [2.0 * p * (1.0 - p) for p in allele_freqs]
    H_S = math.fsum(w * hs for w, hs in zip(weights, H_S_per_pop))
    H_T = 2.0 * p_bar * q_bar
    wahlund_deficit = H_T - H_S
    wahlund_theory = 2.0 * var_p
    wahlund_identity_err = abs(wahlund_deficit - wahlund_theory)

    # Pooled HWE-deme genotype frequencies (Wahlund homozygote excess / het deficit)
    pooled_AA = math.fsum(w * p * p for w, p in zip(weights, allele_freqs))
    pooled_AB = H_S
    pooled_BB = math.fsum(w * (1.0 - p) * (1.0 - p) for w, p in zip(weights, allele_freqs))
    wahlund_AA_err = abs(pooled_AA - (p_bar * p_bar + var_p))
    wahlund_BB_err = abs(pooled_BB - (q_bar * q_bar + var_p))

    polymorphic = H_T > 0.0
    fst_wright = (wahlund_deficit / H_T) if polymorphic else 0.0

    # Observed heterozygosity H_I (from genotypes if provided, else H_S under within-deme HWE)
    if obs_het_per_pop is not None:
        h_vec = obs_het_per_pop
        h_source = "observed_genotypes"
    else:
        h_vec = H_S_per_pop
        h_source = "within_deme_hwe_imputed"
    H_I = math.fsum(w * hi for w, hi in zip(weights, h_vec))
    fis_wright = ((H_S - H_I) / H_S) if H_S > 0.0 else 0.0
    fit_wright = ((H_T - H_I) / H_T) if polymorphic else 0.0
    wright_hierarchy_err = abs((1.0 - fit_wright) - (1.0 - fis_wright) * (1.0 - fst_wright))

    # Weir & Cockerham (1984) exact variance components a, b, c
    n_bar = total_n / float(r)
    if n_bar <= 1.0:
        raise PopGenGWASOracleError(
            "Weir-Cockerham unbiased F_ST requires mean diploid sample size n_bar > 1."
        )
    sum_n2 = sum(n_i * n_i for n_i in sample_sizes)
    n_c = (total_n - sum_n2 / float(total_n)) / float(r - 1)
    s2 = math.fsum(n_i * ((p_i - p_bar) ** 2) for n_i, p_i in zip(sample_sizes, allele_freqs)) / (
        float(r - 1) * n_bar
    )
    h_bar = math.fsum(n_i * h_i for n_i, h_i in zip(sample_sizes, h_vec)) / float(total_n)

    a_wc = (n_bar / n_c) * (
        s2 - (1.0 / (n_bar - 1.0)) * (p_bar * q_bar - ((r - 1.0) / float(r)) * s2 - 0.25 * h_bar)
    )
    b_wc = (n_bar / (n_bar - 1.0)) * (
        p_bar * q_bar - ((r - 1.0) / float(r)) * s2 - ((2.0 * n_bar - 1.0) / (4.0 * n_bar)) * h_bar
    )
    c_wc = 0.5 * h_bar
    abc_wc = a_wc + b_wc + c_wc
    bc_wc = b_wc + c_wc

    fst_wc = (a_wc / abc_wc) if abs(abc_wc) > 1e-15 else 0.0
    fit_wc = (1.0 - c_wc / abc_wc) if abs(abc_wc) > 1e-15 else 0.0
    fis_wc = (1.0 - c_wc / bc_wc) if abs(bc_wc) > 1e-15 else 0.0
    wc_hierarchy_err = abs((1.0 - fit_wc) - (1.0 - fis_wc) * (1.0 - fst_wc))

    # Hudson (1992) / Bhatia et al. (2013) unbiased pairwise F_ST (haploid counts m_i = 2 * n_i)
    hudson_matrix: list[list[float]] = [[0.0] * r for _ in range(r)]
    hudson_num_sum = 0.0
    hudson_den_sum = 0.0
    pair_vals: list[float] = []
    for i in range(r):
        m_i = 2 * sample_sizes[i]
        p_i = allele_freqs[i]
        for j in range(i + 1, r):
            m_j = 2 * sample_sizes[j]
            p_j = allele_freqs[j]
            num_ij = (p_i - p_j) ** 2 - (p_i * (1.0 - p_i)) / (m_i - 1.0) - (p_j * (1.0 - p_j)) / (m_j - 1.0)
            den_ij = p_i * (1.0 - p_j) + p_j * (1.0 - p_i)
            val_ij = (num_ij / den_ij) if den_ij > 0.0 else 0.0
            hudson_matrix[i][j] = val_ij
            hudson_matrix[j][i] = val_ij
            hudson_num_sum += num_ij
            hudson_den_sum += den_ij
            pair_vals.append(val_ij)

    fst_hudson_ratio = (hudson_num_sum / hudson_den_sum) if hudson_den_sum > 0.0 else 0.0
    fst_hudson_mean_pair = math.fsum(pair_vals) / len(pair_vals) if pair_vals else 0.0

    # Wright's island model effective migration N_e * m = (1 - F_ST) / (4 * F_ST)
    if 0.0 < fst_wright < 1.0:
        island_nem = (1.0 - fst_wright) / (4.0 * fst_wright)
    else:
        island_nem = None

    return {
        "n_subpops": r,
        "total_diploid_N": total_n,
        "polymorphic": polymorphic,
        "het_source": h_source,
        "p_bar": p_bar,
        "var_p": var_p,
        "H_I": H_I,
        "H_S": H_S,
        "H_T": H_T,
        "wahlund": {
            "H_obs_hwe_demes": H_S,
            "H_exp_pooled": H_T,
            "deficit_H_T_minus_H_S": wahlund_deficit,
            "exact_2_var_p": wahlund_theory,
            "identity_err": wahlund_identity_err,
            "H_S_le_H_T": bool(H_S <= H_T + 1.0e-14),
            "pooled_AA": pooled_AA,
            "pooled_AB": pooled_AB,
            "pooled_BB": pooled_BB,
            "AA_excess_identity_err": wahlund_AA_err,
            "BB_excess_identity_err": wahlund_BB_err,
        },
        "wright": {
            "F_IS": fis_wright,
            "F_ST": fst_wright,
            "F_IT": fit_wright,
            "hierarchy_identity_err": wright_hierarchy_err,
            "island_model_Ne_m": island_nem,
        },
        "weir_cockerham": {
            "n_bar": n_bar,
            "n_c": n_c,
            "s2": s2,
            "h_bar": h_bar,
            "a": a_wc,
            "b": b_wc,
            "c": c_wc,
            "F_ST_theta_hat": fst_wc,
            "F_IT_F_hat": fit_wc,
            "F_IS_f_hat": fis_wc,
            "hierarchy_identity_err": wc_hierarchy_err,
        },
        "hudson": {
            "F_ST_ratio_of_averages": fst_hudson_ratio,
            "F_ST_mean_pairwise": fst_hudson_mean_pair,
            "numerator_sum": hudson_num_sum,
            "denominator_sum": hudson_den_sum,
            "pairwise_matrix": hudson_matrix,
        },
    }


def _compute_coalescent_diversity(
    n_chromosomes: int,
    segregating_sites: int | None = None,
    pairwise_pi: float | None = None,
) -> dict[str, Any]:
    """Exact Kingman coalescent expectations, Watterson's theta_W, and Tajima's D."""
    n = _as_int_range(n_chromosomes, 2, MAX_COALESCENT_N, "coalescent_n")
    a1 = math.fsum(1.0 / k for k in range(1, n))
    a2 = math.fsum(1.0 / (k * k) for k in range(1, n))
    e_tmrca = 2.0 * (1.0 - 1.0 / float(n))
    var_tmrca = 4.0 * math.fsum(1.0 / ((k * (k - 1)) ** 2) for k in range(2, n + 1))
    e_total_tree_len = 2.0 * a1
    var_total_tree_len = 4.0 * a2

    out: dict[str, Any] = {
        "n_chromosomes": n,
        "a1": a1,
        "a2": a2,
        "E_T_MRCA_2Ne_units": e_tmrca,
        "Var_T_MRCA_2Ne2_units": var_tmrca,
        "E_total_tree_length_2Ne_units": e_total_tree_len,
        "Var_total_tree_length_2Ne2_units": var_total_tree_len,
    }
    if segregating_sites is not None:
        S = _as_int_range(segregating_sites, 0, 10_000_000, "segregating_sites")
        theta_w = S / a1
        out["segregating_sites"] = S
        out["watterson_theta_W"] = theta_w
        if pairwise_pi is not None:
            pi_val = _as_float_range(pairwise_pi, 0.0, MAX_SAFE_MAGNITUDE, "pairwise_pi")
            out["pairwise_pi"] = pi_val
            if n >= 4 and S > 0:
                b1 = (n + 1.0) / (3.0 * (n - 1.0))
                b2 = (2.0 * (n * n + n + 3.0)) / (9.0 * n * (n - 1.0))
                c1 = b1 - 1.0 / a1
                c2 = b2 - (n + 2.0) / (a1 * n) + a2 / (a1 * a1)
                e1 = c1 / a1
                e2 = c2 / (a1 * a1 + a2)
                var_d = e1 * S + e2 * S * (S - 1.0)
                tajima_d = (pi_val - theta_w) / math.sqrt(var_d) if var_d > 0.0 else 0.0
                out["tajima_D"] = tajima_d
                out["tajima_D_variance"] = var_d
            else:
                out["tajima_D"] = 0.0
                out["tajima_D_variance"] = 0.0
    return out


def _parse_single_locus_input(
    allele_freqs: Any,
    sample_sizes: Any,
    subpop_genotypes: Any,
) -> tuple[list[float], list[int], list[float] | None]:
    if subpop_genotypes is not None:
        if allele_freqs is not None:
            raise PopGenGWASOracleError("Provide either 'subpop_genotypes' or 'allele_freqs', not both.")
        if not isinstance(subpop_genotypes, (list, tuple)) or len(subpop_genotypes) < 2:
            raise PopGenGWASOracleError("'subpop_genotypes' must be a list of >= 2 subpopulation [n_AA, n_AB, n_BB] triples.")
        if len(subpop_genotypes) > MAX_SUBPOPS:
            raise PopGenGWASOracleError(f"Number of subpopulations exceeds cap ({MAX_SUBPOPS}).")
        freqs: list[float] = []
        sizes: list[int] = []
        obs_hets: list[float] = []
        for idx, g in enumerate(subpop_genotypes):
            if not isinstance(g, (list, tuple)) or len(g) != 3:
                raise PopGenGWASOracleError(f"subpop_genotypes[{idx}] must be [n_AA, n_AB, n_BB].")
            naa = _as_int_range(g[0], 0, MAX_LD_INDIVIDUALS, f"subpop_genotypes[{idx}][0]")
            nab = _as_int_range(g[1], 0, MAX_LD_INDIVIDUALS, f"subpop_genotypes[{idx}][1]")
            nbb = _as_int_range(g[2], 0, MAX_LD_INDIVIDUALS, f"subpop_genotypes[{idx}][2]")
            ni = naa + nab + nbb
            if ni < 1:
                raise PopGenGWASOracleError(f"Subpopulation {idx} must have diploid sample size >= 1.")
            freqs.append((2 * naa + nab) / (2.0 * ni))
            sizes.append(ni)
            obs_hets.append(nab / float(ni))
        return freqs, sizes, obs_hets

    if allele_freqs is None:
        raise PopGenGWASOracleError("Provide 'allele_freqs' or 'subpop_genotypes' (or 'loci').")
    if not isinstance(allele_freqs, (list, tuple)) or len(allele_freqs) < 2:
        raise PopGenGWASOracleError("'allele_freqs' must be a list of >= 2 probabilities in [0, 1].")
    if len(allele_freqs) > MAX_SUBPOPS:
        raise PopGenGWASOracleError(f"Number of subpopulations exceeds cap ({MAX_SUBPOPS}).")
    freqs = [_as_float_range(p, 0.0, 1.0, f"allele_freqs[{i}]") for i, p in enumerate(allele_freqs)]
    if sample_sizes is None:
        sizes = [100] * len(freqs)
    else:
        if not isinstance(sample_sizes, (list, tuple)) or len(sample_sizes) != len(freqs):
            raise PopGenGWASOracleError("'sample_sizes' must match length of 'allele_freqs'.")
        sizes = [_as_int_range(n, 1, MAX_LD_INDIVIDUALS, f"sample_sizes[{i}]") for i, n in enumerate(sample_sizes)]
    return freqs, sizes, None


def population_structure_fst_and_wahlund_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 3: Exact Wright/Weir-Cockerham/Hudson F_ST, Wahlund Proof & Coalescent Diversity."""
    allowed = {
        "allele_freqs", "sample_sizes", "subpop_genotypes", "loci",
        "coalescent_n", "segregating_sites", "pairwise_pi",
    }
    _check_allowed_keys(params, allowed, "population_structure_fst_and_wahlund")

    has_multi = "loci" in params and params["loci"] is not None
    has_single = any(k in params and params[k] is not None for k in ("allele_freqs", "subpop_genotypes"))
    if has_multi and has_single:
        raise PopGenGWASOracleError("Provide either multi-locus 'loci' OR single-locus inputs, not both.")
    if not has_multi and not has_single:
        raise PopGenGWASOracleError("Provide 'allele_freqs', 'subpop_genotypes', or 'loci'.")

    inputs_echo: dict[str, Any] = {}
    locus_results: list[dict[str, Any]] = []

    if has_multi:
        loci_raw = params["loci"]
        if not isinstance(loci_raw, (list, tuple)) or len(loci_raw) < 1:
            raise PopGenGWASOracleError("'loci' must be a non-empty list of locus parameter objects.")
        if len(loci_raw) > MAX_FST_LOCI:
            raise PopGenGWASOracleError(f"'loci' length exceeds cap ({MAX_FST_LOCI}).")
        echo_loci = []
        for idx, loc in enumerate(loci_raw):
            if not isinstance(loc, Mapping):
                raise PopGenGWASOracleError(f"loci[{idx}] must be an object.")
            _check_allowed_keys(loc, {"allele_freqs", "sample_sizes", "subpop_genotypes"}, f"loci[{idx}]")
            f_vec, s_vec, h_vec = _parse_single_locus_input(
                loc.get("allele_freqs"), loc.get("sample_sizes"), loc.get("subpop_genotypes")
            )
            locus_results.append(_compute_single_locus_fst(f_vec, s_vec, h_vec))
            echo_loci.append(copy.deepcopy(dict(loc)))
        inputs_echo["loci"] = echo_loci
    else:
        f_vec, s_vec, h_vec = _parse_single_locus_input(
            params.get("allele_freqs"), params.get("sample_sizes"), params.get("subpop_genotypes")
        )
        locus_results.append(_compute_single_locus_fst(f_vec, s_vec, h_vec))
        if params.get("subpop_genotypes") is not None:
            inputs_echo["subpop_genotypes"] = copy.deepcopy(params["subpop_genotypes"])
        else:
            inputs_echo["allele_freqs"] = f_vec
            inputs_echo["sample_sizes"] = s_vec

    # Multi-locus ratio-of-averages aggregation (Weir-Cockerham Eq. 10 & Bhatia Hudson Eq. 10)
    sum_a = math.fsum(lr["weir_cockerham"]["a"] for lr in locus_results)
    sum_b = math.fsum(lr["weir_cockerham"]["b"] for lr in locus_results)
    sum_c = math.fsum(lr["weir_cockerham"]["c"] for lr in locus_results)
    sum_abc = sum_a + sum_b + sum_c
    sum_bc = sum_b + sum_c
    wc_multi_fst = (sum_a / sum_abc) if abs(sum_abc) > 1e-15 else 0.0
    wc_multi_fit = (1.0 - sum_c / sum_abc) if abs(sum_abc) > 1e-15 else 0.0
    wc_multi_fis = (1.0 - sum_c / sum_bc) if abs(sum_bc) > 1e-15 else 0.0

    sum_hud_num = math.fsum(lr["hudson"]["numerator_sum"] for lr in locus_results)
    sum_hud_den = math.fsum(lr["hudson"]["denominator_sum"] for lr in locus_results)
    hudson_multi_fst = (sum_hud_num / sum_hud_den) if sum_hud_den > 0.0 else 0.0

    sum_ht_minus_hs = math.fsum(lr["wahlund"]["deficit_H_T_minus_H_S"] for lr in locus_results)
    sum_ht = math.fsum(lr["H_T"] for lr in locus_results)
    wright_multi_fst = (sum_ht_minus_hs / sum_ht) if sum_ht > 0.0 else 0.0

    doc: dict[str, Any] = {
        "ok": True,
        "action": "population_structure_fst_and_wahlund",
        "witness_kind": "population_structure_fst_and_wahlund",
        "inputs": inputs_echo,
        "num_loci": len(locus_results),
        "primary_locus": locus_results[0],
        "multi_locus_summary": {
            "wright_F_ST_ratio": wright_multi_fst,
            "weir_cockerham_F_ST_ratio": wc_multi_fst,
            "weir_cockerham_F_IT_ratio": wc_multi_fit,
            "weir_cockerham_F_IS_ratio": wc_multi_fis,
            "hudson_F_ST_ratio": hudson_multi_fst,
            "max_wahlund_identity_err": max(lr["wahlund"]["identity_err"] for lr in locus_results),
            "all_H_S_le_H_T": all(lr["wahlund"]["H_S_le_H_T"] for lr in locus_results),
        },
    }
    if len(locus_results) > 1:
        doc["per_locus"] = locus_results

    if "coalescent_n" in params and params["coalescent_n"] is not None:
        coal = _compute_coalescent_diversity(
            params["coalescent_n"],
            segregating_sites=params.get("segregating_sites"),
            pairwise_pi=params.get("pairwise_pi"),
        )
        doc["coalescent"] = coal
        inputs_echo["coalescent_n"] = coal["n_chromosomes"]
        if "segregating_sites" in params and params["segregating_sites"] is not None:
            inputs_echo["segregating_sites"] = coal["segregating_sites"]
        if "pairwise_pi" in params and params["pairwise_pi"] is not None:
            inputs_echo["pairwise_pi"] = coal["pairwise_pi"]

    return _seal_witness(doc)


# ---------------------------------------------------------------------------
# 7. Subsystem 4: GWAS Cochran-Armitage, IRLS Logistic, GC & FDR Oracle
# ---------------------------------------------------------------------------


_CATT_MODEL_WEIGHTS: dict[str, tuple[float, float, float]] = {
    "additive": (0.0, 1.0, 2.0),
    "dominant": (0.0, 1.0, 1.0),
    "recessive": (0.0, 0.0, 1.0),
}


def compute_cochran_armitage_trend(
    cases: Sequence[Any],
    controls: Sequence[Any],
    *,
    model: str = "additive",
    weights: Sequence[Any] | None = None,
) -> dict[str, Any]:
    """Exact 1-DOF Cochran-Armitage Trend Test (additive/dominant/recessive or custom)."""
    if not isinstance(cases, (list, tuple)) or len(cases) != 3:
        raise PopGenGWASOracleError("'cases' must be a 3-element list [r0, r1, r2] of non-negative counts.")
    if not isinstance(controls, (list, tuple)) or len(controls) != 3:
        raise PopGenGWASOracleError("'controls' must be a 3-element list [s0, s1, s2] of non-negative counts.")
    r = [_as_int_range(c, 0, MAX_LD_INDIVIDUALS, f"cases[{i}]") for i, c in enumerate(cases)]
    s = [_as_int_range(c, 0, MAX_LD_INDIVIDUALS, f"controls[{i}]") for i, c in enumerate(controls)]

    R = sum(r)
    S = sum(s)
    if R < 1 or S < 1:
        raise PopGenGWASOracleError("Both total cases (R) and total controls (S) must be >= 1.")
    n = [r[j] + s[j] for j in range(3)]
    N = R + S

    if weights is not None:
        if not isinstance(weights, (list, tuple)) or len(weights) != 3:
            raise PopGenGWASOracleError("'weights' must be a 3-element list [t0, t1, t2].")
        t = tuple(_as_float_range(w, -1.0e6, 1.0e6, f"weights[{i}]") for i, w in enumerate(weights))
        model_label = "custom"
    else:
        if not isinstance(model, str) or model not in _CATT_MODEL_WEIGHTS:
            raise PopGenGWASOracleError(f"Unknown trend model {model!r}. Use 'additive', 'dominant', or 'recessive'.")
        t = _CATT_MODEL_WEIGHTS[model]
        model_label = model

    t_bar = math.fsum(n[j] * t[j] for j in range(3)) / float(N)
    U = math.fsum((t[j] - t_bar) * r[j] for j in range(3))
    ss_t = math.fsum(n[j] * ((t[j] - t_bar) ** 2) for j in range(3))
    if ss_t <= 0.0:
        raise PopGenGWASOracleError("Zero genotype score variance across samples (monomorphic or constant weights).")
    V = (float(R) * float(S) / (float(N) * float(N))) * ss_t
    z_stat = U / math.sqrt(V)
    chi2_stat = (U * U) / V
    p_val = norm_two_sided_p(z_stat)

    # Exact logistic-regression null score equivalence check (zero covariates):
    # U_score = sum(t_j * (r_j - (R/N)*n_j)), I_eff = (R/N)*(S/N)*sum(n_j*(t_j - t_bar)^2)
    p0_null = R / float(N)
    u_score = math.fsum(t[j] * (r[j] - p0_null * n[j]) for j in range(3))
    i_eff = p0_null * (1.0 - p0_null) * ss_t
    chi2_score_equiv = (u_score * u_score) / i_eff
    score_equiv_err = abs(chi2_stat - chi2_score_equiv)

    # Allelic odds ratio (for additive risk allele dose 0, 1, 2)
    a_case = 2 * r[2] + r[1]
    b_case = 2 * r[0] + r[1]
    a_ctrl = 2 * s[2] + s[1]
    b_ctrl = 2 * s[0] + s[1]
    allelic_or = ((a_case * b_ctrl) / float(b_case * a_ctrl)) if (b_case > 0 and a_ctrl > 0) else None

    return {
        "model": model_label,
        "weights": list(t),
        "cases": r,
        "controls": s,
        "totals": n,
        "R_cases": R,
        "S_controls": S,
        "N_total": N,
        "U_score": U,
        "V_variance": V,
        "z_stat": z_stat,
        "chi2_stat": chi2_stat,
        "p_value": p_val,
        "allelic_odds_ratio": allelic_or,
        "logistic_score_equiv_err": score_equiv_err,
    }


def _sigmoid_array(eta: np.ndarray) -> np.ndarray:
    out = np.empty_like(eta, dtype=np.float64)
    pos = eta >= 0.0
    out[pos] = 1.0 / (1.0 + np.exp(-eta[pos]))
    ez = np.exp(eta[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def _logistic_loglik_weighted(X: np.ndarray, y: np.ndarray, w_obs: np.ndarray, beta: np.ndarray) -> float:
    eta = X @ beta
    # Stable log(1 + exp(eta)) = max(eta, 0) + log1p(exp(-|eta|))
    log1p_exp = np.maximum(eta, 0.0) + np.log1p(np.exp(-np.abs(eta)))
    return float(np.sum(w_obs * (y * eta - log1p_exp)))


def _fit_irls_logistic_core(
    X: np.ndarray,
    y: np.ndarray,
    w_obs: np.ndarray,
    *,
    max_iters: int = MAX_GWAS_IRLS_ITERS,
    grad_tol: float = 1.0e-12,
) -> tuple[np.ndarray, float, np.ndarray, np.ndarray, int, bool]:
    """Damped Newton-Raphson IRLS logistic regression MLE solver with Armijo backtracking."""
    n_rows, p_dim = X.shape
    if n_rows < p_dim:
        raise PopGenGWASOracleError(f"Underdetermined logistic model: {n_rows} rows < {p_dim} parameters.")

    # Check design matrix rank
    svals = np.linalg.svd(X * np.sqrt(w_obs)[:, None], compute_uv=False)
    if svals.size == 0 or svals[-1] <= 1.0e-12 * max(1.0, svals[0]):
        raise PopGenGWASOracleError("Design matrix X is rank-deficient or has a zero-variance predictor.")

    w_sum = float(np.sum(w_obs))
    y_bar = float(np.sum(w_obs * y)) / w_sum
    if y_bar <= 0.0 or y_bar >= 1.0:
        raise PopGenGWASOracleError("Phenotype y has zero variance (all cases or all controls).")

    beta = np.zeros(p_dim, dtype=np.float64)
    # Initialize intercept at log-odds of prevalence if column 0 is constant 1
    if np.allclose(X[:, 0], 1.0):
        beta[0] = math.log(y_bar / (1.0 - y_bar))

    ll = _logistic_loglik_weighted(X, y, w_obs, beta)
    monotonic = True
    iters = 0

    for it in range(1, max_iters + 1):
        iters = it
        eta = X @ beta
        mu = _sigmoid_array(eta)
        grad = X.T @ (w_obs * (y - mu))
        grad_inf = float(np.max(np.abs(grad)))
        if grad_inf < grad_tol:
            W = w_obs * mu * (1.0 - mu)
            info = X.T @ (W[:, None] * X)
            return beta, ll, grad, info, iters, monotonic

        W = w_obs * mu * (1.0 - mu)
        info = X.T @ (W[:, None] * X)
        # Check Fisher information conditioning (detect complete / quasi-complete separation)
        eigvals = np.linalg.eigvalsh(info)
        if eigvals[0] <= 1.0e-14 * max(1.0, eigvals[-1]):
            raise PopGenGWASOracleError(
                "Complete or quasi-complete separation detected in logistic regression (singular Fisher information)."
            )
        step = np.linalg.solve(info, grad)
        if not np.all(np.isfinite(step)):
            raise PopGenGWASOracleError("Non-finite Newton-Raphson step encountered.")

        # Armijo backtracking line search ensuring strict monotonic log-likelihood ascent
        alpha = 1.0
        slope = float(np.dot(grad, step))
        accepted = False
        for _ in range(40):
            cand_beta = beta + alpha * step
            if float(np.max(np.abs(cand_beta))) > 40.0:
                alpha *= 0.5
                continue
            cand_ll = _logistic_loglik_weighted(X, y, w_obs, cand_beta)
            if cand_ll >= ll - 1.0e-13 + 1.0e-4 * alpha * slope:
                if cand_ll < ll - 1.0e-12:
                    monotonic = False
                beta = cand_beta
                ll = cand_ll
                accepted = True
                break
            alpha *= 0.5

        if not accepted:
            raise PopGenGWASOracleError(
                "Complete or quasi-complete separation detected (IRLS line search failed to improve log-likelihood)."
            )
        if float(np.max(np.abs(alpha * step))) < 1.0e-13 and float(np.max(np.abs(X.T @ (w_obs * (y - _sigmoid_array(X @ beta)))))) < 1.0e-11:
            break

    mu = _sigmoid_array(X @ beta)
    grad = X.T @ (w_obs * (y - mu))
    W = w_obs * mu * (1.0 - mu)
    info = X.T @ (W[:, None] * X)
    if float(np.max(np.abs(grad))) >= IRLS_GRAD_TOL:
        raise PopGenGWASOracleError(
            f"IRLS logistic regression failed to reach gradient tolerance (< {IRLS_GRAD_TOL}); possible separation."
        )
    return beta, ll, grad, info, iters, monotonic


def fit_gwas_irls_logistic(
    genotypes: Sequence[Any],
    phenotypes: Sequence[Any],
    *,
    covariates: Sequence[Sequence[Any]] | None = None,
    sample_weights: Sequence[Any] | None = None,
) -> dict[str, Any]:
    """GWAS Newton-Raphson IRLS logistic regression with Wald, Score & LRT tests."""
    if not isinstance(genotypes, (list, tuple)) or not isinstance(phenotypes, (list, tuple)):
        raise PopGenGWASOracleError("'genotypes' and 'phenotypes' must be sequences.")
    n = len(genotypes)
    if n < 3 or n != len(phenotypes):
        raise PopGenGWASOracleError("'genotypes' and 'phenotypes' must have equal length >= 3.")
    if n > MAX_GWAS_SAMPLES:
        raise PopGenGWASOracleError(f"Sample size n={n} exceeds cap ({MAX_GWAS_SAMPLES}).")

    g_arr = np.array([_as_float_range(v, -1.0e6, 1.0e6, f"genotypes[{i}]") for i, v in enumerate(genotypes)], dtype=np.float64)
    y_arr = np.array([_as_float_range(v, 0.0, 1.0, f"phenotypes[{i}]") for i, v in enumerate(phenotypes)], dtype=np.float64)
    # Require binary 0/1 phenotypes unless weights aggregate counts (still require y in [0,1])
    if sample_weights is None:
        for i, yv in enumerate(y_arr):
            if yv not in (0.0, 1.0):
                raise PopGenGWASOracleError(f"phenotypes[{i}]={yv} must be binary 0 or 1.")
        w_arr = np.ones(n, dtype=np.float64)
    else:
        if not isinstance(sample_weights, (list, tuple)) or len(sample_weights) != n:
            raise PopGenGWASOracleError("'sample_weights' must match length of 'genotypes'.")
        w_arr = np.array(
            [_as_float_range(w, 0.0, MAX_SAFE_MAGNITUDE, f"sample_weights[{i}]", strict_lo=True) for i, w in enumerate(sample_weights)],
            dtype=np.float64,
        )

    if float(np.std(g_arr)) <= 1.0e-12:
        raise PopGenGWASOracleError("Genotype predictor has zero variance.")

    cols = [np.ones(n, dtype=np.float64), g_arr]
    n_cov = 0
    if covariates is not None:
        if not isinstance(covariates, (list, tuple)) or len(covariates) != n:
            raise PopGenGWASOracleError("'covariates' must be a list of n covariate rows.")
        first_row = covariates[0]
        if not isinstance(first_row, (list, tuple)):
            raise PopGenGWASOracleError("Each row of 'covariates' must be a list of floats.")
        n_cov = len(first_row)
        if n_cov > MAX_GWAS_COVARIATES:
            raise PopGenGWASOracleError(f"Covariate count {n_cov} exceeds cap ({MAX_GWAS_COVARIATES}).")
        if n_cov > 0:
            cov_mat = np.zeros((n, n_cov), dtype=np.float64)
            for i, row in enumerate(covariates):
                if not isinstance(row, (list, tuple)) or len(row) != n_cov:
                    raise PopGenGWASOracleError(f"covariates[{i}] length mismatch (expected {n_cov}).")
                for j, val in enumerate(row):
                    cov_mat[i, j] = _as_float_range(val, -1.0e6, 1.0e6, f"covariates[{i}][{j}]")
            for j in range(n_cov):
                cols.append(cov_mat[:, j])

    X_full = np.column_stack(cols)
    beta_hat, ll_full, grad_full, info_full, iters_full, mono_full = _fit_irls_logistic_core(X_full, y_arr, w_arr)
    grad_inf_norm = float(np.max(np.abs(grad_full)))

    cov_mat_beta = np.linalg.inv(info_full)
    se = np.sqrt(np.maximum(np.diag(cov_mat_beta), 0.0))

    # Target SNP is index 1
    beta_snp = float(beta_hat[1])
    se_snp = float(se[1])
    z_wald = beta_snp / se_snp
    chi2_wald = z_wald * z_wald
    p_wald = norm_two_sided_p(z_wald)
    odds_ratio = math.exp(beta_snp)
    or_ci_low = math.exp(beta_snp - Z_975 * se_snp)
    or_ci_high = math.exp(beta_snp + Z_975 * se_snp)

    # Reduced null model (intercept + covariates, excluding SNP column 1)
    null_cols = [0] + list(range(2, X_full.shape[1]))
    X_null = X_full[:, null_cols]
    beta_null_sub, ll_null, _, _, _, _ = _fit_irls_logistic_core(X_null, y_arr, w_arr)

    # Pad reduced null coefficients into full parameter vector (beta_snp = 0)
    beta_null_padded = np.zeros(X_full.shape[1], dtype=np.float64)
    beta_null_padded[0] = beta_null_sub[0]
    for idx_c in range(n_cov):
        beta_null_padded[2 + idx_c] = beta_null_sub[1 + idx_c]

    mu_null = _sigmoid_array(X_full @ beta_null_padded)
    g_null = X_full.T @ (w_arr * (y_arr - mu_null))
    W_null = w_arr * mu_null * (1.0 - mu_null)
    I_null = X_full.T @ (W_null[:, None] * X_full)
    chi2_score = max(0.0, float(g_null @ np.linalg.solve(I_null, g_null)))
    p_score = chi2_sf(chi2_score, 1.0)

    chi2_lrt = max(0.0, 2.0 * (ll_full - ll_null))
    p_lrt = chi2_sf(chi2_lrt, 1.0)

    return {
        "n_rows": n,
        "effective_N": float(np.sum(w_arr)),
        "n_covariates": n_cov,
        "beta_hat": beta_hat.tolist(),
        "std_errors": se.tolist(),
        "beta_snp": beta_snp,
        "se_snp": se_snp,
        "odds_ratio": odds_ratio,
        "odds_ratio_ci95": [or_ci_low, or_ci_high],
        "wald_z": z_wald,
        "wald_chi2": chi2_wald,
        "wald_p_value": p_wald,
        "score_chi2": chi2_score,
        "score_p_value": p_score,
        "lrt_chi2": chi2_lrt,
        "lrt_p_value": p_lrt,
        "log_likelihood_full": ll_full,
        "log_likelihood_null": ll_null,
        "irls_iterations": iters_full,
        "irls_monotonic_ascent": mono_full,
        "grad_inf_norm": grad_inf_norm,
        "grad_vector": grad_full.tolist(),
    }


def compute_genomic_control_and_fdr(
    *,
    p_values: Sequence[Any] | None = None,
    chi2_stats: Sequence[Any] | None = None,
    z_scores: Sequence[Any] | None = None,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Exact Genomic Control lambda_GC and Bonferroni / Holm-Bonferroni / BH FDR adjustment."""
    provided = sum(1 for x in (p_values is not None, chi2_stats is not None, z_scores is not None) if x)
    if provided != 1:
        raise PopGenGWASOracleError("Provide exactly ONE of 'p_values', 'chi2_stats', or 'z_scores'.")
    alpha_f = _as_float_range(alpha, 0.0, 1.0, "alpha", strict_lo=True, strict_hi=True)

    p_vec: list[float]
    chi2_vec: list[float]

    if p_values is not None:
        if not isinstance(p_values, (list, tuple)) or len(p_values) < 1:
            raise PopGenGWASOracleError("'p_values' must be a non-empty list of probabilities in [0, 1].")
        if len(p_values) > MAX_GWAS_PANEL_SNPS:
            raise PopGenGWASOracleError(f"SNP panel size exceeds cap ({MAX_GWAS_PANEL_SNPS}).")
        p_vec = [_as_float_range(p, 0.0, 1.0, f"p_values[{i}]") for i, p in enumerate(p_values)]
        # Convert strictly positive p-values to chi2_1; if p == 0.0, reject for chi2/GC cleanly
        if any(p == 0.0 for p in p_vec):
            raise PopGenGWASOracleError("p_values must be strictly > 0 for finite chi2 / lambda_GC conversion.")
        chi2_vec = [p_to_chi2_1df(p) for p in p_vec]
    elif chi2_stats is not None:
        if not isinstance(chi2_stats, (list, tuple)) or len(chi2_stats) < 1:
            raise PopGenGWASOracleError("'chi2_stats' must be a non-empty list of non-negative numbers.")
        if len(chi2_stats) > MAX_GWAS_PANEL_SNPS:
            raise PopGenGWASOracleError(f"SNP panel size exceeds cap ({MAX_GWAS_PANEL_SNPS}).")
        chi2_vec = [_as_float_range(x, 0.0, 1.0e8, f"chi2_stats[{i}]") for i, x in enumerate(chi2_stats)]
        p_vec = [chi2_sf(x, 1.0) for x in chi2_vec]
    else:
        assert z_scores is not None
        if not isinstance(z_scores, (list, tuple)) or len(z_scores) < 1:
            raise PopGenGWASOracleError("'z_scores' must be a non-empty list of finite numbers.")
        if len(z_scores) > MAX_GWAS_PANEL_SNPS:
            raise PopGenGWASOracleError(f"SNP panel size exceeds cap ({MAX_GWAS_PANEL_SNPS}).")
        z_vec = [_as_float_range(z, -1.0e4, 1.0e4, f"z_scores[{i}]") for i, z in enumerate(z_scores)]
        chi2_vec = [z * z for z in z_vec]
        p_vec = [norm_two_sided_p(z) for z in z_vec]

    m = len(p_vec)
    median_chi2 = float(np.median(np.array(chi2_vec, dtype=np.float64)))
    lambda_gc = median_chi2 / CHI2_1_MEDIAN

    gc_divisor = max(1.0, lambda_gc)
    chi2_gc = [x / gc_divisor for x in chi2_vec]
    p_gc = [chi2_sf(x, 1.0) for x in chi2_gc]
    median_chi2_after = float(np.median(np.array(chi2_gc, dtype=np.float64)))
    lambda_gc_after = median_chi2_after / CHI2_1_MEDIAN

    # Bonferroni
    p_bonf = [min(1.0, m * p) for p in p_vec]
    rej_bonf = [pb <= alpha_f for pb in p_bonf]

    # Stable sort indices by ascending p-value
    order = sorted(range(m), key=lambda idx: (p_vec[idx], idx))

    # Holm-Bonferroni step-down adjusted p-values
    holm_sorted = [0.0] * m
    running_max = 0.0
    for rank_0, orig_idx in enumerate(order):
        cand = (m - rank_0) * p_vec[orig_idx]
        if cand > running_max:
            running_max = cand
        holm_sorted[rank_0] = min(1.0, running_max)
    p_holm = [0.0] * m
    for rank_0, orig_idx in enumerate(order):
        p_holm[orig_idx] = holm_sorted[rank_0]
    rej_holm = [ph <= alpha_f for ph in p_holm]

    # Benjamini-Hochberg (BH) step-up adjusted q-values
    bh_sorted = [0.0] * m
    running_min = 1.0
    for rank_0 in range(m - 1, -1, -1):
        orig_idx = order[rank_0]
        rank_1 = rank_0 + 1
        cand = (m / float(rank_1)) * p_vec[orig_idx]
        if cand < running_min:
            running_min = cand
        bh_sorted[rank_0] = min(1.0, running_min)
    q_bh = [0.0] * m
    for rank_0, orig_idx in enumerate(order):
        q_bh[orig_idx] = bh_sorted[rank_0]
    rej_bh = [qb <= alpha_f for qb in q_bh]

    # Step-up threshold parity witness: k* = max{k : p_(k) <= (k/m)*alpha}
    k_star = 0
    for rank_0, orig_idx in enumerate(order):
        rank_1 = rank_0 + 1
        if p_vec[orig_idx] <= (rank_1 / float(m)) * alpha_f + 1.0e-15:
            k_star = rank_1
    stepup_rejected_set = {order[r] for r in range(k_star)}
    q_rejected_set = {i for i, flag in enumerate(rej_bh) if flag}
    # Check exact step-up set equality (strict inequality comparison without tolerance edge artifacts)
    k_star_strict = 0
    for rank_0, orig_idx in enumerate(order):
        rank_1 = rank_0 + 1
        if (m / float(rank_1)) * p_vec[orig_idx] <= alpha_f:
            k_star_strict = rank_1
    stepup_strict_set = {order[r] for r in range(k_star_strict)}
    bh_stepup_parity = (stepup_strict_set == q_rejected_set)

    bh_monotonic = all(bh_sorted[k] <= bh_sorted[k + 1] + 1.0e-15 for k in range(m - 1))
    holm_monotonic = all(holm_sorted[k] <= holm_sorted[k + 1] + 1.0e-15 for k in range(m - 1))
    ordering_chain_holds = all(
        (p_vec[i] <= q_bh[i] + 1.0e-15)
        and (q_bh[i] <= p_holm[i] + 1.0e-15)
        and (p_holm[i] <= p_bonf[i] + 1.0e-15)
        and (p_bonf[i] <= 1.0 + 1.0e-15)
        for i in range(m)
    )

    return {
        "m_tests": m,
        "alpha": alpha_f,
        "chi2_1_median_ref": CHI2_1_MEDIAN,
        "median_chi2": median_chi2,
        "lambda_GC": lambda_gc,
        "lambda_GC_after_correction": lambda_gc_after,
        "p_values": p_vec,
        "chi2_stats": chi2_vec,
        "chi2_gc_corrected": chi2_gc,
        "p_values_gc_corrected": p_gc,
        "p_bonferroni": p_bonf,
        "p_holm": p_holm,
        "q_bh": q_bh,
        "rejected_bonferroni": rej_bonf,
        "rejected_holm": rej_holm,
        "rejected_bh": rej_bh,
        "num_rejected": {
            "bonferroni": sum(1 for x in rej_bonf if x),
            "holm": sum(1 for x in rej_holm if x),
            "bh_fdr": sum(1 for x in rej_bh if x),
        },
        "bh_stepup_k_star": k_star_strict,
        "witness_metrics": {
            "bh_sorted_monotonic": bh_monotonic,
            "holm_sorted_monotonic": holm_monotonic,
            "bh_stepup_threshold_parity": bh_stepup_parity,
            "universal_ordering_p_le_bh_le_holm_le_bonf": ordering_chain_holds,
            "gc_restores_unit_lambda_when_inflated": bool(
                lambda_gc <= 1.0 or abs(lambda_gc_after - 1.0) < 1.0e-12
            ),
        },
    }


def gwas_association_gc_and_fdr_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 4: GWAS Cochran-Armitage Trend Test, IRLS Logistic, Genomic Control & FDR."""
    allowed = {
        "cases", "controls", "trend_model", "trend_weights",
        "genotypes", "phenotypes", "covariates", "sample_weights", "run_irls_on_table",
        "p_values", "chi2_stats", "z_scores", "alpha", "snp_tables",
    }
    _check_allowed_keys(params, allowed, "gwas_association_gc_and_fdr")

    has_catt = ("cases" in params or "controls" in params)
    has_irls = ("genotypes" in params or "phenotypes" in params)
    has_panel = any(k in params for k in ("p_values", "chi2_stats", "z_scores", "snp_tables"))

    if not (has_catt or has_irls or has_panel):
        raise PopGenGWASOracleError(
            "Provide CATT ('cases'/'controls'), IRLS ('genotypes'/'phenotypes'), and/or panel ('p_values'/'chi2_stats'/'z_scores'/'snp_tables')."
        )

    inputs_echo: dict[str, Any] = {}
    doc: dict[str, Any] = {
        "ok": True,
        "action": "gwas_association_gc_and_fdr",
        "witness_kind": "gwas_association_gc_and_fdr",
    }

    if has_catt:
        if "cases" not in params or "controls" not in params:
            raise PopGenGWASOracleError("Both 'cases' and 'controls' are required for Cochran-Armitage test.")
        catt = compute_cochran_armitage_trend(
            params["cases"],
            params["controls"],
            model=params.get("trend_model", "additive"),
            weights=params.get("trend_weights"),
        )
        doc["cochran_armitage"] = catt
        inputs_echo["cases"] = catt["cases"]
        inputs_echo["controls"] = catt["controls"]
        inputs_echo["trend_model"] = catt["model"]
        inputs_echo["trend_weights"] = catt["weights"]

        # Optionally run exact weighted IRLS logistic regression directly on the 2x3 table
        if _as_bool(params.get("run_irls_on_table", False), "run_irls_on_table"):
            t_w = catt["weights"]
            g_rows: list[float] = []
            y_rows: list[float] = []
            w_rows: list[float] = []
            for j in range(3):
                if catt["cases"][j] > 0:
                    g_rows.append(t_w[j])
                    y_rows.append(1.0)
                    w_rows.append(float(catt["cases"][j]))
                if catt["controls"][j] > 0:
                    g_rows.append(t_w[j])
                    y_rows.append(0.0)
                    w_rows.append(float(catt["controls"][j]))
            irls_tab = fit_gwas_irls_logistic(g_rows, y_rows, sample_weights=w_rows)
            irls_tab["catt_vs_logistic_score_err"] = abs(catt["chi2_stat"] - irls_tab["score_chi2"])
            doc["irls_from_table"] = irls_tab
            inputs_echo["run_irls_on_table"] = True

    if has_irls:
        if "genotypes" not in params or "phenotypes" not in params:
            raise PopGenGWASOracleError("Both 'genotypes' and 'phenotypes' are required for IRLS logistic regression.")
        irls = fit_gwas_irls_logistic(
            params["genotypes"],
            params["phenotypes"],
            covariates=params.get("covariates"),
            sample_weights=params.get("sample_weights"),
        )
        doc["irls_logistic"] = irls
        inputs_echo["genotypes"] = [float(x) for x in params["genotypes"]]
        inputs_echo["phenotypes"] = [float(x) for x in params["phenotypes"]]
        if params.get("covariates") is not None:
            inputs_echo["covariates"] = [[float(v) for v in row] for row in params["covariates"]]
        if params.get("sample_weights") is not None:
            inputs_echo["sample_weights"] = [float(w) for w in params["sample_weights"]]

    if has_panel:
        alpha = params.get("alpha", 0.05)
        if "snp_tables" in params and params["snp_tables"] is not None:
            if any(k in params for k in ("p_values", "chi2_stats", "z_scores")):
                raise PopGenGWASOracleError("Provide either 'snp_tables' OR ('p_values'/'chi2_stats'/'z_scores'), not both.")
            tables = params["snp_tables"]
            if not isinstance(tables, (list, tuple)) or len(tables) < 1:
                raise PopGenGWASOracleError("'snp_tables' must be a non-empty list of {cases, controls} objects.")
            if len(tables) > MAX_GWAS_PANEL_SNPS:
                raise PopGenGWASOracleError(f"'snp_tables' length exceeds cap ({MAX_GWAS_PANEL_SNPS}).")
            catt_list = []
            chi2_from_tables = []
            for idx, tab in enumerate(tables):
                if not isinstance(tab, Mapping):
                    raise PopGenGWASOracleError(f"snp_tables[{idx}] must be an object with 'cases' and 'controls'.")
                _check_allowed_keys(tab, {"cases", "controls", "trend_model", "trend_weights", "snp_id"}, f"snp_tables[{idx}]")
                c_res = compute_cochran_armitage_trend(
                    tab.get("cases"),
                    tab.get("controls"),
                    model=tab.get("trend_model", "additive"),
                    weights=tab.get("trend_weights"),
                )
                if "snp_id" in tab:
                    c_res["snp_id"] = str(tab["snp_id"])
                catt_list.append(c_res)
                chi2_from_tables.append(c_res["chi2_stat"])
            gc_fdr = compute_genomic_control_and_fdr(chi2_stats=chi2_from_tables, alpha=alpha)
            doc["snp_panel_catt"] = catt_list
            doc["genomic_control_and_fdr"] = gc_fdr
            inputs_echo["snp_tables"] = copy.deepcopy(list(tables))
            inputs_echo["alpha"] = gc_fdr["alpha"]
        else:
            gc_fdr = compute_genomic_control_and_fdr(
                p_values=params.get("p_values"),
                chi2_stats=params.get("chi2_stats"),
                z_scores=params.get("z_scores"),
                alpha=alpha,
            )
            doc["genomic_control_and_fdr"] = gc_fdr
            for k in ("p_values", "chi2_stats", "z_scores"):
                if k in params and params[k] is not None:
                    inputs_echo[k] = [float(x) for x in params[k]]
            inputs_echo["alpha"] = gc_fdr["alpha"]

    doc["inputs"] = inputs_echo
    return _seal_witness(doc)


# ---------------------------------------------------------------------------
# 8. Subsystem 5: Epigenomic Methylation Beta/M-Value & DMR Fisher/Stouffer
# ---------------------------------------------------------------------------


def _binary_entropy_bits(p: float) -> float:
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return -(p * math.log2(p) + (1.0 - p) * math.log2(1.0 - p))


def compute_cpg_beta_m_and_entropy(
    *,
    methylated: Sequence[Any] | None = None,
    unmethylated: Sequence[Any] | None = None,
    alpha_offset: float = 100.0,
    beta_values: Sequence[Any] | None = None,
    m_values: Sequence[Any] | None = None,
    epiallele_counts: Mapping[str, Any] | Sequence[Any] | None = None,
    n_cpgs_per_read: int | None = None,
) -> dict[str, Any]:
    """Exact CpG beta <-> logit M-value bijection and Shannon methylation entropy."""
    alpha_f = _as_float_range(alpha_offset, 0.0, 1.0e9, "alpha_offset")
    has_int = (methylated is not None or unmethylated is not None)
    has_beta = beta_values is not None
    has_m = m_values is not None
    sources = sum(1 for x in (has_int, has_beta, has_m) if x)
    if sources > 1:
        raise PopGenGWASOracleError(
            "Provide at most ONE of ('methylated','unmethylated'), 'beta_values', or 'm_values'."
        )

    out: dict[str, Any] = {}
    if sources == 1:
        betas: list[float]
        m_vals: list[float]
        m_vals_ln: list[float]
        roundtrip_errs: list[float] = []
        clamped_count = 0

        if has_int:
            if methylated is None or unmethylated is None:
                raise PopGenGWASOracleError("Both 'methylated' and 'unmethylated' intensity arrays are required.")
            if not isinstance(methylated, (list, tuple)) or not isinstance(unmethylated, (list, tuple)):
                raise PopGenGWASOracleError("'methylated' and 'unmethylated' must be sequences.")
            if len(methylated) < 1 or len(methylated) != len(unmethylated):
                raise PopGenGWASOracleError("'methylated' and 'unmethylated' must be non-empty and equal length.")
            if len(methylated) > MAX_CPG_SITES:
                raise PopGenGWASOracleError(f"CpG site count exceeds cap ({MAX_CPG_SITES}).")
            m_int = [_as_float_range(v, 0.0, MAX_SAFE_MAGNITUDE, f"methylated[{i}]") for i, v in enumerate(methylated)]
            u_int = [_as_float_range(v, 0.0, MAX_SAFE_MAGNITUDE, f"unmethylated[{i}]") for i, v in enumerate(unmethylated)]
            betas = []
            for i, (mi, ui) in enumerate(zip(m_int, u_int)):
                denom = mi + ui + alpha_f
                if denom <= 0.0:
                    raise PopGenGWASOracleError(f"M[{i}] + U[{i}] + alpha must be strictly > 0.")
                betas.append(mi / denom)
            source_mode = "intensities_M_U"
        elif has_beta:
            if not isinstance(beta_values, (list, tuple)) or len(beta_values) < 1:
                raise PopGenGWASOracleError("'beta_values' must be a non-empty list of floats in [0, 1].")
            if len(beta_values) > MAX_CPG_SITES:
                raise PopGenGWASOracleError(f"CpG site count exceeds cap ({MAX_CPG_SITES}).")
            betas = [_as_float_range(b, 0.0, 1.0, f"beta_values[{i}]") for i, b in enumerate(beta_values)]
            source_mode = "beta_values"
        else:
            assert m_values is not None
            if not isinstance(m_values, (list, tuple)) or len(m_values) < 1:
                raise PopGenGWASOracleError("'m_values' must be a non-empty list of finite floats.")
            if len(m_values) > MAX_CPG_SITES:
                raise PopGenGWASOracleError(f"CpG site count exceeds cap ({MAX_CPG_SITES}).")
            m_in = [_as_float_range(mv, -50.0, 50.0, f"m_values[{i}]") for i, mv in enumerate(m_values)]
            betas = [1.0 / (1.0 + math.pow(2.0, -mv)) for mv in m_in]
            source_mode = "m_values"

        m_vals = []
        m_vals_ln = []
        eps_clamp = 1.0e-12
        for b in betas:
            if 0.0 < b < 1.0:
                mv = math.log2(b / (1.0 - b))
                b_rt = 1.0 / (1.0 + math.pow(2.0, -mv))
                roundtrip_errs.append(abs(b_rt - b))
            else:
                clamped_count += 1
                bc = min(max(b, eps_clamp), 1.0 - eps_clamp)
                mv = math.log2(bc / (1.0 - bc))
                b_rt = 1.0 / (1.0 + math.pow(2.0, -mv))
                roundtrip_errs.append(abs(b_rt - bc))
            m_vals.append(mv)
            m_vals_ln.append(mv * LN2)

        site_entropies = [_binary_entropy_bits(b) for b in betas]
        mean_entropy = math.fsum(site_entropies) / len(site_entropies)

        out["cpg_methylation"] = {
            "source_mode": source_mode,
            "n_sites": len(betas),
            "alpha_offset": alpha_f,
            "beta_values": betas,
            "m_values_log2": m_vals,
            "m_values_ln": m_vals_ln,
            "mean_beta": math.fsum(betas) / len(betas),
            "mean_m_value": math.fsum(m_vals) / len(m_vals),
            "site_shannon_entropies_bits": site_entropies,
            "mean_shannon_entropy_bits": mean_entropy,
            "boundary_clamped_sites": clamped_count,
            "bijection_max_roundtrip_err": max(roundtrip_errs) if roundtrip_errs else 0.0,
        }

    if epiallele_counts is not None:
        counts_list: list[int]
        inferred_b: int | None = None
        if isinstance(epiallele_counts, Mapping):
            if len(epiallele_counts) < 1 or len(epiallele_counts) > MAX_EPIALLELE_PATTERNS:
                raise PopGenGWASOracleError(f"epiallele_counts must have 1..{MAX_EPIALLELE_PATTERNS} patterns.")
            counts_list = []
            key_lens = set()
            for pat, cnt in epiallele_counts.items():
                key_lens.add(len(pat))
                counts_list.append(_as_int_range(cnt, 0, MAX_LD_INDIVIDUALS, f"epiallele_counts[{pat!r}]"))
            if len(key_lens) == 1:
                only_len = next(iter(key_lens))
                if only_len >= 1:
                    inferred_b = only_len
        elif isinstance(epiallele_counts, (list, tuple)):
            if len(epiallele_counts) < 1 or len(epiallele_counts) > MAX_EPIALLELE_PATTERNS:
                raise PopGenGWASOracleError(f"epiallele_counts must have 1..{MAX_EPIALLELE_PATTERNS} entries.")
            counts_list = [
                _as_int_range(c, 0, MAX_LD_INDIVIDUALS, f"epiallele_counts[{i}]")
                for i, c in enumerate(epiallele_counts)
            ]
        else:
            raise PopGenGWASOracleError("'epiallele_counts' must be a mapping or list of non-negative integer counts.")

        total_reads = sum(counts_list)
        if total_reads < 1:
            raise PopGenGWASOracleError("Total epiallele read count must be >= 1.")
        probs = [c / float(total_reads) for c in counts_list if c > 0]
        h_epi = -math.fsum(p * math.log2(p) for p in probs)
        n_nonzero = len(probs)
        max_possible_k = math.log2(len(counts_list)) if len(counts_list) > 1 else 0.0

        b_cpg = (
            _as_int_range(n_cpgs_per_read, 1, 64, "n_cpgs_per_read")
            if n_cpgs_per_read is not None
            else inferred_b
        )
        me_norm = (h_epi / float(b_cpg)) if b_cpg is not None else None
        out["epiallele_entropy"] = {
            "total_reads": total_reads,
            "num_patterns_supplied": len(counts_list),
            "num_observed_patterns": n_nonzero,
            "shannon_entropy_bits": h_epi,
            "max_entropy_log2_K_bits": max_possible_k,
            "n_cpgs_per_read": b_cpg,
            "normalized_methylation_entropy": me_norm,
            "prob_sum_err": abs(math.fsum(probs) - 1.0),
            "entropy_within_bounds": bool(-1e-15 <= h_epi <= max_possible_k + 1e-12),
        }

    return out


def compute_dmr_pvalue_combination(
    cpg_p_values: Sequence[Any],
    *,
    weights: Sequence[Any] | None = None,
    corr_matrix: Sequence[Sequence[Any]] | None = None,
    positions: Sequence[Any] | None = None,
    corr_length_bp: float | None = None,
    corr_rho0: float = 0.85,
    total_genome_length_bp: float | None = None,
    region_length_bp: float | None = None,
    window_bp: int | None = None,
    dmr_p_threshold: float = 0.05,
) -> dict[str, Any]:
    """Exact Fisher, Brown/Kost-McDermott, Stouffer & Comb-p Stouffer-Liptak DMR combination."""
    if not isinstance(cpg_p_values, (list, tuple)) or len(cpg_p_values) < 1:
        raise PopGenGWASOracleError("'cpg_p_values' must be a non-empty list of p-values in (0, 1].")
    k = len(cpg_p_values)
    if k > MAX_CPG_SITES:
        raise PopGenGWASOracleError(f"cpg_p_values length {k} exceeds cap ({MAX_CPG_SITES}).")

    p_vec = [
        _as_float_range(p, 0.0, 1.0, f"cpg_p_values[{i}]", strict_lo=True, strict_hi=False)
        for i, p in enumerate(cpg_p_values)
    ]

    if weights is None:
        w_vec = np.ones(k, dtype=np.float64)
    else:
        if not isinstance(weights, (list, tuple)) or len(weights) != k:
            raise PopGenGWASOracleError("'weights' length must match 'cpg_p_values'.")
        w_vec = np.array(
            [_as_float_range(w, 0.0, MAX_SAFE_MAGNITUDE, f"weights[{i}]", strict_lo=True) for i, w in enumerate(weights)],
            dtype=np.float64,
        )

    pos_vec: list[int] | None = None
    if positions is not None:
        if not isinstance(positions, (list, tuple)) or len(positions) != k:
            raise PopGenGWASOracleError("'positions' length must match 'cpg_p_values'.")
        pos_vec = [_as_int_range(pos, 0, 10**12, f"positions[{i}]") for i, pos in enumerate(positions)]

    # 1. Fisher's exact combined probability test: X^2 = -2 * sum(ln p_i) ~ chi^2_{2k}
    fisher_stat = -2.0 * math.fsum(math.log(p) for p in p_vec)
    fisher_df = 2 * k
    fisher_p_gamma = chi2_sf(fisher_stat, float(fisher_df))
    fisher_p_poisson = chi2_even_df_exact_poisson_sf(fisher_stat, k)
    fisher_tail_parity_err = abs(fisher_p_gamma - fisher_p_poisson)

    # 2. Exact inverse-normal transformation z_i = Phi^{-1}(1 - p_i) = norm_isf(p_i)
    # Note: for p == 1.0, z is -inf so reject p == 1.0 cleanly for Stouffer inverse-normal
    if any(p >= 1.0 for p in p_vec):
        raise PopGenGWASOracleError(
            "Stouffer inverse-normal transformation requires all cpg_p_values strictly in (0, 1)."
        )
    z_vec = np.array([norm_isf(p) for p in p_vec], dtype=np.float64)
    # Exact inverse-normal tail witness: verify |0.5*erfc(z_i/sqrt(2)) - p_i| / p_i < 1e-12
    tail_rel_errs = [abs(norm_sf(float(zi)) - pi) / max(pi, 1.0e-300) for zi, pi in zip(z_vec, p_vec)]
    max_inv_norm_rel_err = max(tail_rel_errs)

    # Independent Stouffer Z-test
    w_norm = float(np.sqrt(np.dot(w_vec, w_vec)))
    z_stouffer = float(np.dot(w_vec, z_vec)) / w_norm
    p_stouffer = norm_sf(z_stouffer)

    # Build or validate correlation matrix Sigma (k x k)
    sigma: np.ndarray | None = None
    corr_source = "independent_identity"
    if corr_matrix is not None and corr_length_bp is not None:
        raise PopGenGWASOracleError("Provide at most ONE of 'corr_matrix' or 'corr_length_bp'.")

    if corr_matrix is not None:
        if k > MAX_CORR_MATRIX_DIM:
            raise PopGenGWASOracleError(f"corr_matrix dimension {k} exceeds cap ({MAX_CORR_MATRIX_DIM}).")
        if not isinstance(corr_matrix, (list, tuple)) or len(corr_matrix) != k:
            raise PopGenGWASOracleError(f"'corr_matrix' must be a {k}x{k} symmetric PSD correlation matrix.")
        sigma = np.zeros((k, k), dtype=np.float64)
        for i, row in enumerate(corr_matrix):
            if not isinstance(row, (list, tuple)) or len(row) != k:
                raise PopGenGWASOracleError(f"corr_matrix[{i}] must have length {k}.")
            for j, val in enumerate(row):
                sigma[i, j] = _as_float_range(val, -1.0, 1.0, f"corr_matrix[{i}][{j}]")
        if float(np.max(np.abs(sigma - sigma.T))) > 1.0e-9:
            raise PopGenGWASOracleError("'corr_matrix' must be symmetric (|R - R^T| <= 1e-9).")
        if float(np.max(np.abs(np.diag(sigma) - 1.0))) > 1.0e-9:
            raise PopGenGWASOracleError("'corr_matrix' must have unit diagonal (R_ii == 1).")
        sigma = 0.5 * (sigma + sigma.T)
        np.fill_diagonal(sigma, 1.0)
        corr_source = "explicit_corr_matrix"
    elif corr_length_bp is not None:
        if pos_vec is None:
            raise PopGenGWASOracleError("'positions' is required when 'corr_length_bp' is provided.")
        if k > MAX_CORR_MATRIX_DIM:
            raise PopGenGWASOracleError(f"Autocorrelation matrix dimension {k} exceeds cap ({MAX_CORR_MATRIX_DIM}).")
        clen = _as_float_range(corr_length_bp, 0.0, 1.0e9, "corr_length_bp", strict_lo=True)
        rho0 = _as_float_range(corr_rho0, 0.0, 1.0, "corr_rho0")
        sigma = np.eye(k, dtype=np.float64)
        for i in range(k):
            for j in range(i + 1, k):
                dist = abs(pos_vec[i] - pos_vec[j])
                val = rho0 * math.exp(-dist / clen)
                sigma[i, j] = val
                sigma[j, i] = val
        corr_source = "spatial_exponential_acf"
    elif k <= MAX_CORR_MATRIX_DIM:
        sigma = np.eye(k, dtype=np.float64)

    correlated_block: dict[str, Any] | None = None
    if sigma is not None:
        eigvals = np.linalg.eigvalsh(sigma)
        min_eig = float(eigvals[0])
        if min_eig < -1.0e-9:
            raise PopGenGWASOracleError(
                f"Correlation matrix is not positive semidefinite (min eigenvalue = {min_eig:.6g})."
            )
        w_var = float(w_vec @ sigma @ w_vec)
        if w_var <= 0.0:
            raise PopGenGWASOracleError("Weighted correlation variance w^T Sigma w must be strictly > 0.")
        z_sl = float(np.dot(w_vec, z_vec)) / math.sqrt(w_var)
        p_sl = norm_sf(z_sl)

        # Cholesky-whitened Comb-p Stouffer-Liptak-Kechris (when strictly PD)
        z_slk: float | None = None
        p_slk: float | None = None
        chol_err: float | None = None
        if min_eig > 1.0e-12:
            L = np.linalg.cholesky(sigma)
            chol_err = float(np.max(np.abs(L @ L.T - sigma)))
            z_white = np.linalg.solve(L, z_vec)
            z_slk = float(np.sum(z_white)) / math.sqrt(float(k))
            p_slk = norm_sf(z_slk)

        # Brown / Kost-McDermott correlated Fisher combination
        cov_sum = 0.0
        for i in range(k):
            for j in range(i + 1, k):
                rij = float(sigma[i, j])
                # Brown (1975) / Kost & McDermott (2002) Gaussian-copula covariance
                cov_ij = 3.263 * rij + 0.710 * (rij ** 2) + 0.027 * (rij ** 3)
                cov_sum += cov_ij
        var_fisher_corr = max(1.0e-12, 4.0 * k + 2.0 * cov_sum)
        brown_scale_c = var_fisher_corr / (4.0 * k)
        brown_df = (8.0 * k * k) / var_fisher_corr
        p_brown = chi2_sf(fisher_stat / brown_scale_c, brown_df)

        correlated_block = {
            "correlation_source": corr_source,
            "min_eigenvalue": min_eig,
            "is_psd": True,
            "w_T_Sigma_w": w_var,
            "stouffer_liptak_z": z_sl,
            "stouffer_liptak_p_value": p_sl,
            "stouffer_liptak_cholesky_z": z_slk,
            "stouffer_liptak_cholesky_p_value": p_slk,
            "cholesky_reconstruction_err": chol_err,
            "brown_fisher_variance": var_fisher_corr,
            "brown_scale_c": brown_scale_c,
            "brown_effective_df": brown_df,
            "brown_p_value": p_brown,
        }

    # Optional Sidak DMR region adjustment (Pedersen et al. 2012 comb-p)
    sidak_block: dict[str, Any] | None = None
    if total_genome_length_bp is not None:
        tot_len = _as_float_range(total_genome_length_bp, 1.0, 1.0e12, "total_genome_length_bp")
        if region_length_bp is not None:
            reg_len = _as_float_range(region_length_bp, 1.0, tot_len, "region_length_bp")
        elif pos_vec is not None and len(pos_vec) >= 2:
            span = max(pos_vec) - min(pos_vec) + 1
            reg_len = float(min(max(span, 1), int(tot_len)))
        else:
            reg_len = 1.0
        k_eff = tot_len / reg_len
        base_p = correlated_block["stouffer_liptak_p_value"] if correlated_block is not None else p_stouffer
        if base_p >= 1.0:
            p_sidak = 1.0
        elif base_p <= 0.0:
            p_sidak = 0.0
        else:
            p_sidak = max(0.0, min(1.0, -math.expm1(k_eff * math.log1p(-base_p))))
        sidak_block = {
            "region_length_bp": reg_len,
            "total_length_bp": tot_len,
            "effective_tests_k_eff": k_eff,
            "unadjusted_region_p": base_p,
            "sidak_adjusted_p": p_sidak,
        }

    # Optional sliding-window DMR scan & peak merging
    dmr_windows: list[dict[str, Any]] | None = None
    if window_bp is not None:
        if pos_vec is None:
            raise PopGenGWASOracleError("'positions' is required when 'window_bp' is provided.")
        wbp = _as_int_range(window_bp, 1, 10_000_000, "window_bp")
        dmr_thresh = _as_float_range(dmr_p_threshold, 0.0, 1.0, "dmr_p_threshold", strict_lo=True, strict_hi=True)
        order_pos = sorted(range(k), key=lambda i: pos_vec[i])
        sig_regions: list[dict[str, Any]] = []
        for idx_i in order_pos:
            center = pos_vec[idx_i]
            win_idxs = [j for j in order_pos if abs(pos_vec[j] - center) <= wbp]
            if not win_idxs:
                continue
            z_sub = z_vec[win_idxs]
            w_sub = w_vec[win_idxs]
            if sigma is not None:
                s_sub = sigma[np.ix_(win_idxs, win_idxs)]
                var_sub = float(w_sub @ s_sub @ w_sub)
            else:
                var_sub = float(np.dot(w_sub, w_sub))
            z_w = float(np.dot(w_sub, z_sub)) / math.sqrt(max(var_sub, 1.0e-15))
            p_w = norm_sf(z_w)
            if p_w <= dmr_thresh:
                start_bp = pos_vec[win_idxs[0]]
                end_bp = pos_vec[win_idxs[-1]]
                if sig_regions and start_bp <= sig_regions[-1]["end_bp"]:
                    sig_regions[-1]["end_bp"] = max(sig_regions[-1]["end_bp"], end_bp)
                    sig_regions[-1]["site_indices"] = sorted(set(sig_regions[-1]["site_indices"]) | set(win_idxs))
                    sig_regions[-1]["min_window_p"] = min(sig_regions[-1]["min_window_p"], p_w)
                else:
                    sig_regions.append({
                        "start_bp": start_bp,
                        "end_bp": end_bp,
                        "site_indices": list(win_idxs),
                        "min_window_p": p_w,
                    })
        for reg in sig_regions:
            reg["n_cpgs"] = len(reg["site_indices"])
        dmr_windows = sig_regions

    res: dict[str, Any] = {
        "n_cpg_sites": k,
        "cpg_p_values": p_vec,
        "z_scores": z_vec.tolist(),
        "weights": w_vec.tolist(),
        "fisher": {
            "chi2_stat": fisher_stat,
            "df": fisher_df,
            "p_value": fisher_p_gamma,
            "p_value_exact_poisson": fisher_p_poisson,
            "tail_parity_err": fisher_tail_parity_err,
        },
        "stouffer_independent": {
            "z_stat": z_stouffer,
            "p_value": p_stouffer,
        },
        "witness_metrics": {
            "inverse_normal_tail_max_rel_err": max_inv_norm_rel_err,
            "fisher_gamma_vs_poisson_err": fisher_tail_parity_err,
        },
    }
    if correlated_block is not None:
        res["correlated_combination"] = correlated_block
    if sidak_block is not None:
        res["sidak_dmr"] = sidak_block
    if dmr_windows is not None:
        res["detected_dmrs"] = dmr_windows
    return res


def epigenomics_methylation_and_dmr_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 5: Epigenomic CpG Beta/M-Value, Shannon Entropy & DMR Fisher/Stouffer Oracle."""
    allowed = {
        "methylated", "unmethylated", "alpha_offset", "beta_values", "m_values",
        "epiallele_counts", "n_cpgs_per_read",
        "cpg_p_values", "weights", "corr_matrix", "positions", "corr_length_bp",
        "corr_rho0", "total_genome_length_bp", "region_length_bp", "window_bp", "dmr_p_threshold",
    }
    _check_allowed_keys(params, allowed, "epigenomics_methylation_and_dmr")

    has_meth = any(
        k in params and params[k] is not None
        for k in ("methylated", "unmethylated", "beta_values", "m_values", "epiallele_counts")
    )
    has_dmr = "cpg_p_values" in params and params["cpg_p_values"] is not None
    if not has_meth and not has_dmr:
        raise PopGenGWASOracleError(
            "Provide methylation inputs ('methylated'/'unmethylated', 'beta_values', 'm_values', or 'epiallele_counts') and/or 'cpg_p_values'."
        )

    inputs_echo: dict[str, Any] = {}
    doc: dict[str, Any] = {
        "ok": True,
        "action": "epigenomics_methylation_and_dmr",
        "witness_kind": "epigenomics_methylation_and_dmr",
    }

    if has_meth:
        meth_res = compute_cpg_beta_m_and_entropy(
            methylated=params.get("methylated"),
            unmethylated=params.get("unmethylated"),
            alpha_offset=params.get("alpha_offset", 100.0),
            beta_values=params.get("beta_values"),
            m_values=params.get("m_values"),
            epiallele_counts=params.get("epiallele_counts"),
            n_cpgs_per_read=params.get("n_cpgs_per_read"),
        )
        doc.update(meth_res)
        for k in ("methylated", "unmethylated", "alpha_offset", "beta_values", "m_values", "epiallele_counts", "n_cpgs_per_read"):
            if k in params and params[k] is not None:
                inputs_echo[k] = copy.deepcopy(params[k])

    if has_dmr:
        dmr_res = compute_dmr_pvalue_combination(
            params["cpg_p_values"],
            weights=params.get("weights"),
            corr_matrix=params.get("corr_matrix"),
            positions=params.get("positions"),
            corr_length_bp=params.get("corr_length_bp"),
            corr_rho0=params.get("corr_rho0", 0.85),
            total_genome_length_bp=params.get("total_genome_length_bp"),
            region_length_bp=params.get("region_length_bp"),
            window_bp=params.get("window_bp"),
            dmr_p_threshold=params.get("dmr_p_threshold", 0.05),
        )
        doc["dmr_combination"] = dmr_res
        for k in (
            "cpg_p_values", "weights", "corr_matrix", "positions", "corr_length_bp",
            "corr_rho0", "total_genome_length_bp", "region_length_bp", "window_bp", "dmr_p_threshold",
        ):
            if k in params and params[k] is not None:
                inputs_echo[k] = copy.deepcopy(params[k])

    doc["inputs"] = inputs_echo
    return _seal_witness(doc)


# ---------------------------------------------------------------------------
# 9. Subsystem 6: Independent Machine-Checked Witness Verifier
# ---------------------------------------------------------------------------


def _verify_hwe_ld_math(witness: Mapping[str, Any]) -> dict[str, bool]:
    checks: dict[str, bool] = {}
    inputs = witness.get("inputs")
    if not isinstance(inputs, Mapping):
        return {"inputs_present": False}

    if "hwe" in witness:
        hwe_claimed = witness["hwe"]
        hc = inputs.get("hwe_counts")
        if not isinstance(hwe_claimed, Mapping) or not isinstance(hc, (list, tuple)) or len(hc) != 3:
            checks["hwe_recompute_valid"] = False
        else:
            recomp = compute_hwe_exact(hc[0], hc[1], hc[2], include_table=False)
            wm = recomp["witness_metrics"]
            checks["hwe_table_sum_unity"] = (
                wm["table_sum_recurrence_err"] < 1.0e-13 and wm["table_sum_err"] < 1.0e-10
            )
            checks["hwe_lgamma_recurrence_parity"] = wm["lgamma_vs_recurrence_max_diff"] < 1.0e-11
            checks["hwe_levene_mean_identity"] = wm["levene_mean_err"] < 1.0e-10
            checks["hwe_chi2_fis_identity"] = wm["chi2_equals_N_FIS2_err"] < 1.0e-11
            checks["hwe_p_exact_match"] = _rel_close(
                float(hwe_claimed["p_value_exact"]), float(recomp["p_value_exact"]), 1e-10, 1e-12
            )
            checks["hwe_fis_match"] = _rel_close(
                float(hwe_claimed["F_IS"]), float(recomp["F_IS"]), 1e-10, 1e-12
            )
            checks["hwe_chi2_match"] = _rel_close(
                float(hwe_claimed["chi2_pearson"]), float(recomp["chi2_pearson"]), 1e-10, 1e-12
            )
            claimed_wm = hwe_claimed.get("witness_metrics", {})
            checks["hwe_claimed_table_sum_match"] = _rel_close(
                float(claimed_wm.get("table_sum_lgamma", 0.0)), float(wm["table_sum_lgamma"]), 1e-10, 1e-12
            )

    if "ld" in witness:
        ld_claimed = witness["ld"]
        if not isinstance(ld_claimed, Mapping):
            checks["ld_recompute_valid"] = False
        else:
            recomp_ld = compute_two_locus_ld(
                haplotype_counts=inputs.get("haplotype_counts"),
                genotype_table_3x3=inputs.get("genotype_table_3x3"),
                genotypes_locus1=inputs.get("genotypes_locus1"),
                genotypes_locus2=inputs.get("genotypes_locus2"),
            )
            hf = ld_claimed.get("haplotype_freqs", {})
            hsum = float(hf["AB"]) + float(hf["Ab"]) + float(hf["aB"]) + float(hf["ab"])
            checks["ld_haplotype_prob_sum_unity"] = abs(hsum - 1.0) < 1.0e-12
            checks["ld_D_match"] = _rel_close(float(ld_claimed["D"]), float(recomp_ld["D"]), 1e-10, 1e-12)
            checks["ld_D_prime_match"] = _rel_close(
                float(ld_claimed["D_prime"]), float(recomp_ld["D_prime"]), 1e-10, 1e-12
            )
            checks["ld_r2_match"] = _rel_close(float(ld_claimed["r2"]), float(recomp_ld["r2"]), 1e-10, 1e-12)
            checks["ld_hill_robertson_match"] = _rel_close(
                float(ld_claimed["hill_robertson_stat"]),
                float(recomp_ld["hill_robertson_stat"]),
                1e-10,
                1e-12,
            )
            checks["ld_r2_le_abs_D_prime"] = float(ld_claimed["r2"]) <= abs(float(ld_claimed["D_prime"])) + 1.0e-11
            checks["ld_marginals_conserved"] = (
                recomp_ld["witness_metrics"]["marginal_A_err"] < 1.0e-12
                and recomp_ld["witness_metrics"]["marginal_B_err"] < 1.0e-12
            )

    return checks if checks else {"has_hwe_or_ld": False}


def _verify_wright_fisher_math(witness: Mapping[str, Any]) -> dict[str, bool]:
    checks: dict[str, bool] = {}
    inp = witness.get("inputs")
    if not isinstance(inp, Mapping):
        return {"inputs_present": False}

    N = int(inp["N"])
    M = 2 * N
    s = float(inp["s"])
    h = float(inp["h"])
    mu = float(inp["mu"])
    nu = float(inp["nu"])
    i0 = int(inp["initial_count"])
    gens = int(inp["generations"])
    fm = str(inp["fitness_model"])

    P, _, mat_metrics = build_wright_fisher_matrix(N=N, s=s, h=h, mu=mu, nu=nu, fitness_model=fm)
    checks["wf_row_stochastic"] = mat_metrics["max_row_sum_err"] < WF_STOCHASTIC_TOL
    checks["wf_nonnegative"] = mat_metrics["min_matrix_entry"] >= -1.0e-15
    checks["wf_single_step_mean_var_exact"] = (
        mat_metrics["single_step_mean_err"] < 1.0e-12 and mat_metrics["single_step_var_err"] < 1.0e-12
    )

    if mu == 0.0 and nu == 0.0:
        ab = witness.get("absorbing", {})
        km = witness.get("kimura_diffusion", {})
        Q = P[1:M, 1:M]
        I_Q = np.eye(M - 1, dtype=np.float64) - Q
        u_int = np.linalg.solve(I_Q, P[1:M, M])
        t_int = np.linalg.solve(I_Q, np.ones(M - 1, dtype=np.float64))
        u_full = np.concatenate(([0.0], u_int, [1.0]))
        t_full = np.concatenate(([0.0], t_int, [0.0]))
        u_res = float(np.max(np.abs(I_Q @ u_int - P[1:M, M])))
        t_res = float(np.max(np.abs(I_Q @ t_int - 1.0)))

        checks["wf_absorption_residual_sub_1e11"] = u_res < WF_LINEAR_RESIDUAL_TOL and t_res < WF_LINEAR_RESIDUAL_TOL
        checks["wf_fixation_prob_match"] = _rel_close(
            float(ab["fixation_prob_initial"]), float(u_full[i0]), 1e-10, 1e-12
        )
        checks["wf_absorption_time_match"] = _rel_close(
            float(ab["mean_absorption_time_initial"]), float(t_full[i0]), 1e-10, 1e-12
        )
        checks["wf_u_plus_v_unity"] = abs(float(ab["fixation_prob_initial"]) + float(ab["loss_prob_initial"]) - 1.0) < 1e-12
        if abs(s) < 1e-15:
            p_grid = np.arange(M + 1, dtype=np.float64) / float(M)
            checks["wf_neutral_martingale_u_equals_p"] = float(np.max(np.abs(u_full - p_grid))) < WF_NEUTRAL_IDENTITY_TOL
            hd = witness.get("heterozygosity_decay", {})
            h0 = 2.0 * (i0 / float(M)) * (1.0 - i0 / float(M))
            h_pred = h0 * ((1.0 - 1.0 / float(M)) ** gens)
            checks["wf_neutral_heterozygosity_decay_exact"] = abs(float(hd["H_final"]) - h_pred) < 1.0e-12

        k_exp = kimura_fixation_probability(N, s, i0 / float(M), h=h, fitness_model=fm)
        checks["wf_kimura_formula_match"] = _rel_close(
            float(km["kimura_fixation_prob_initial"]), k_exp, 1e-10, 1e-12
        )
    elif mu > 0.0 and nu > 0.0 and (mu + nu) < 2.0:
        st = witness.get("stationary", {})
        A = P.T - np.eye(M + 1, dtype=np.float64)
        A[-1, :] = 1.0
        rhs = np.zeros(M + 1, dtype=np.float64)
        rhs[-1] = 1.0
        pi = np.linalg.solve(A, rhs)
        p_grid = np.arange(M + 1, dtype=np.float64) / float(M)
        het_grid = 2.0 * p_grid * (1.0 - p_grid)
        checks["wf_stationary_residual_sub_1e11"] = float(np.max(np.abs(pi @ P - pi))) < WF_LINEAR_RESIDUAL_TOL
        checks["wf_stationary_mean_match"] = _rel_close(
            float(st["stationary_mean_freq"]), float(np.dot(pi, p_grid)), 1e-10, 1e-12
        )
        checks["wf_stationary_het_match"] = _rel_close(
            float(st["stationary_heterozygosity"]), float(np.dot(pi, het_grid)), 1e-10, 1e-12
        )
    return checks


def _verify_fst_wahlund_math(witness: Mapping[str, Any]) -> dict[str, bool]:
    inp = witness.get("inputs")
    if not isinstance(inp, Mapping):
        return {"inputs_present": False}
    recomp = population_structure_fst_and_wahlund_action(inp)
    pl_c = witness["primary_locus"]
    pl_r = recomp["primary_locus"]
    ms_c = witness["multi_locus_summary"]
    ms_r = recomp["multi_locus_summary"]

    out_checks = {
        "wahlund_H_S_le_H_T": bool(pl_r["wahlund"]["H_S_le_H_T"]),
        "wahlund_exact_2_var_p_identity": pl_r["wahlund"]["identity_err"] < WAHLUND_IDENTITY_TOL,
        "wahlund_deficit_match": _rel_close(
            float(pl_c["wahlund"]["deficit_H_T_minus_H_S"]),
            float(pl_r["wahlund"]["deficit_H_T_minus_H_S"]),
            1e-10,
            1e-12,
        ),
        "wright_fst_match": _rel_close(float(pl_c["wright"]["F_ST"]), float(pl_r["wright"]["F_ST"]), 1e-10, 1e-12),
        "wright_hierarchy_exact": pl_r["wright"]["hierarchy_identity_err"] < WAHLUND_IDENTITY_TOL,
        "weir_cockerham_fst_match": _rel_close(
            float(pl_c["weir_cockerham"]["F_ST_theta_hat"]),
            float(pl_r["weir_cockerham"]["F_ST_theta_hat"]),
            1e-10,
            1e-12,
        ),
        "hudson_fst_match": _rel_close(
            float(pl_c["hudson"]["F_ST_ratio_of_averages"]),
            float(pl_r["hudson"]["F_ST_ratio_of_averages"]),
            1e-10,
            1e-12,
        ),
        "multi_locus_summary_match": _rel_close(
            float(ms_c["weir_cockerham_F_ST_ratio"]),
            float(ms_r["weir_cockerham_F_ST_ratio"]),
            1e-10,
            1e-12,
        ),
    }
    if "coalescent" in witness and "coalescent" in recomp:
        cc = witness["coalescent"]
        cr = recomp["coalescent"]
        out_checks["coalescent_tmrca_match"] = _rel_close(
            float(cc["E_T_MRCA_2Ne_units"]), float(cr["E_T_MRCA_2Ne_units"]), 1e-10, 1e-12
        )
        if "tajima_D" in cr:
            out_checks["coalescent_tajima_D_match"] = _rel_close(
                float(cc.get("tajima_D", float("nan"))), float(cr["tajima_D"]), 1e-10, 1e-12
            )
    return out_checks


def _verify_gwas_math(witness: Mapping[str, Any]) -> dict[str, bool]:
    checks: dict[str, bool] = {}
    inp = witness.get("inputs")
    if not isinstance(inp, Mapping):
        return {"inputs_present": False}

    if "cochran_armitage" in witness:
        ca_c = witness["cochran_armitage"]
        ca_r = compute_cochran_armitage_trend(
            inp["cases"], inp["controls"], weights=inp.get("trend_weights")
        )
        checks["catt_chi2_match"] = _rel_close(float(ca_c["chi2_stat"]), float(ca_r["chi2_stat"]), 1e-10, 1e-12)
        checks["catt_p_match"] = _rel_close(float(ca_c["p_value"]), float(ca_r["p_value"]), 1e-10, 1e-12)
        checks["catt_score_equiv"] = ca_r["logistic_score_equiv_err"] < 1.0e-12
        if "irls_from_table" in witness:
            it_c = witness["irls_from_table"]
            t_w = ca_r["weights"]
            g_rows, y_rows, w_rows = [], [], []
            for j in range(3):
                if ca_r["cases"][j] > 0:
                    g_rows.append(t_w[j])
                    y_rows.append(1.0)
                    w_rows.append(float(ca_r["cases"][j]))
                if ca_r["controls"][j] > 0:
                    g_rows.append(t_w[j])
                    y_rows.append(0.0)
                    w_rows.append(float(ca_r["controls"][j]))
            it_r = fit_gwas_irls_logistic(g_rows, y_rows, sample_weights=w_rows)
            checks["irls_from_table_grad_sub_1e11"] = float(it_c["grad_inf_norm"]) < IRLS_GRAD_TOL
            checks["irls_from_table_beta_match"] = _rel_close(
                float(it_c["beta_snp"]), float(it_r["beta_snp"]), 1e-9, 1e-11
            )
            checks["irls_from_table_score_match"] = _rel_close(
                float(it_c["score_chi2"]), float(ca_r["chi2_stat"]), 1e-9, 1e-11
            )

    if "irls_logistic" in witness:
        ir_c = witness["irls_logistic"]
        # Independently evaluate gradient directly from claimed beta_hat and inputs!
        g_arr = np.array(inp["genotypes"], dtype=np.float64)
        y_arr = np.array(inp["phenotypes"], dtype=np.float64)
        n = len(g_arr)
        w_arr = np.array(inp["sample_weights"], dtype=np.float64) if "sample_weights" in inp else np.ones(n, dtype=np.float64)
        cols = [np.ones(n, dtype=np.float64), g_arr]
        if "covariates" in inp:
            cov_arr = np.array(inp["covariates"], dtype=np.float64)
            for j in range(cov_arr.shape[1]):
                cols.append(cov_arr[:, j])
        X = np.column_stack(cols)
        beta_claimed = np.array(ir_c["beta_hat"], dtype=np.float64)
        mu_claimed = _sigmoid_array(X @ beta_claimed)
        grad_direct = X.T @ (w_arr * (y_arr - mu_claimed))
        grad_direct_inf = float(np.max(np.abs(grad_direct)))
        checks["irls_direct_gradient_sub_1e11"] = grad_direct_inf < IRLS_GRAD_TOL

        ir_r = fit_gwas_irls_logistic(
            inp["genotypes"],
            inp["phenotypes"],
            covariates=inp.get("covariates"),
            sample_weights=inp.get("sample_weights"),
        )
        checks["irls_beta_match"] = _rel_close(float(ir_c["beta_snp"]), float(ir_r["beta_snp"]), 1e-9, 1e-11)
        checks["irls_wald_chi2_match"] = _rel_close(float(ir_c["wald_chi2"]), float(ir_r["wald_chi2"]), 1e-9, 1e-11)
        checks["irls_score_chi2_match"] = _rel_close(float(ir_c["score_chi2"]), float(ir_r["score_chi2"]), 1e-9, 1e-11)

    if "genomic_control_and_fdr" in witness:
        gc_c = witness["genomic_control_and_fdr"]
        if "snp_tables" in inp:
            chi2_l = [
                compute_cochran_armitage_trend(
                    t["cases"], t["controls"], model=t.get("trend_model", "additive"), weights=t.get("trend_weights")
                )["chi2_stat"]
                for t in inp["snp_tables"]
            ]
            gc_r = compute_genomic_control_and_fdr(chi2_stats=chi2_l, alpha=inp.get("alpha", 0.05))
        else:
            gc_r = compute_genomic_control_and_fdr(
                p_values=inp.get("p_values"),
                chi2_stats=inp.get("chi2_stats"),
                z_scores=inp.get("z_scores"),
                alpha=inp.get("alpha", 0.05),
            )
        checks["gc_lambda_match"] = _rel_close(float(gc_c["lambda_GC"]), float(gc_r["lambda_GC"]), 1e-10, 1e-12)
        checks["bh_q_values_match"] = all(
            _rel_close(float(a), float(b), 1e-10, 1e-12) for a, b in zip(gc_c["q_bh"], gc_r["q_bh"])
        )
        checks["holm_values_match"] = all(
            _rel_close(float(a), float(b), 1e-10, 1e-12) for a, b in zip(gc_c["p_holm"], gc_r["p_holm"])
        )
        checks["bonferroni_values_match"] = all(
            _rel_close(float(a), float(b), 1e-10, 1e-12) for a, b in zip(gc_c["p_bonferroni"], gc_r["p_bonferroni"])
        )
        # Independently check BH monotonicity on claimed values
        order = sorted(range(len(gc_c["p_values"])), key=lambda i: (gc_c["p_values"][i], i))
        checks["bh_monotonic_claimed"] = all(
            float(gc_c["q_bh"][order[k]]) <= float(gc_c["q_bh"][order[k + 1]]) + 1.0e-15
            for k in range(len(order) - 1)
        )
        checks["fdr_stepup_and_chain_valid"] = (
            gc_r["witness_metrics"]["bh_stepup_threshold_parity"]
            and gc_r["witness_metrics"]["universal_ordering_p_le_bh_le_holm_le_bonf"]
        )

    return checks if checks else {"has_gwas_section": False}


def _verify_epigenomics_math(witness: Mapping[str, Any]) -> dict[str, bool]:
    checks: dict[str, bool] = {}
    inp = witness.get("inputs")
    if not isinstance(inp, Mapping):
        return {"inputs_present": False}

    if "cpg_methylation" in witness or "epiallele_entropy" in witness:
        recomp = compute_cpg_beta_m_and_entropy(
            methylated=inp.get("methylated"),
            unmethylated=inp.get("unmethylated"),
            alpha_offset=inp.get("alpha_offset", 100.0),
            beta_values=inp.get("beta_values"),
            m_values=inp.get("m_values"),
            epiallele_counts=inp.get("epiallele_counts"),
            n_cpgs_per_read=inp.get("n_cpgs_per_read"),
        )
        if "cpg_methylation" in witness:
            cm_c = witness["cpg_methylation"]
            cm_r = recomp["cpg_methylation"]
            checks["cpg_beta_match"] = all(
                _rel_close(float(a), float(b), 1e-10, 1e-12) for a, b in zip(cm_c["beta_values"], cm_r["beta_values"])
            )
            checks["cpg_m_value_match"] = all(
                _rel_close(float(a), float(b), 1e-10, 1e-12) for a, b in zip(cm_c["m_values_log2"], cm_r["m_values_log2"])
            )
            checks["cpg_bijection_roundtrip_sub_1e12"] = cm_r["bijection_max_roundtrip_err"] < 1.0e-12
            checks["cpg_entropy_match"] = _rel_close(
                float(cm_c["mean_shannon_entropy_bits"]),
                float(cm_r["mean_shannon_entropy_bits"]),
                1e-10,
                1e-12,
            )
        if "epiallele_entropy" in witness:
            ee_c = witness["epiallele_entropy"]
            ee_r = recomp["epiallele_entropy"]
            checks["epiallele_entropy_match"] = _rel_close(
                float(ee_c["shannon_entropy_bits"]),
                float(ee_r["shannon_entropy_bits"]),
                1e-10,
                1e-12,
            )
            checks["epiallele_bounds_valid"] = bool(ee_r["entropy_within_bounds"])

    if "dmr_combination" in witness:
        dm_c = witness["dmr_combination"]
        dm_r = compute_dmr_pvalue_combination(
            inp["cpg_p_values"],
            weights=inp.get("weights"),
            corr_matrix=inp.get("corr_matrix"),
            positions=inp.get("positions"),
            corr_length_bp=inp.get("corr_length_bp"),
            corr_rho0=inp.get("corr_rho0", 0.85),
            total_genome_length_bp=inp.get("total_genome_length_bp"),
            region_length_bp=inp.get("region_length_bp"),
            window_bp=inp.get("window_bp"),
            dmr_p_threshold=inp.get("dmr_p_threshold", 0.05),
        )
        checks["dmr_inv_normal_tail_witness"] = (
            dm_r["witness_metrics"]["inverse_normal_tail_max_rel_err"] < INV_NORM_TAIL_REL_TOL
        )
        checks["dmr_fisher_stat_match"] = _rel_close(
            float(dm_c["fisher"]["chi2_stat"]), float(dm_r["fisher"]["chi2_stat"]), 1e-10, 1e-12
        )
        checks["dmr_fisher_p_match"] = _rel_close(
            float(dm_c["fisher"]["p_value"]), float(dm_r["fisher"]["p_value"]), 1e-10, 1e-12
        )
        checks["dmr_stouffer_p_match"] = _rel_close(
            float(dm_c["stouffer_independent"]["p_value"]),
            float(dm_r["stouffer_independent"]["p_value"]),
            1e-10,
            1e-12,
        )
        if "correlated_combination" in dm_c and "correlated_combination" in dm_r:
            checks["dmr_stouffer_liptak_match"] = _rel_close(
                float(dm_c["correlated_combination"]["stouffer_liptak_p_value"]),
                float(dm_r["correlated_combination"]["stouffer_liptak_p_value"]),
                1e-10,
                1e-12,
            )

    return checks if checks else {"has_epigenomics_section": False}


def verify_popgen_gwas_witness(witness: Any) -> dict[str, Any]:
    """Independent machine-checked verifier auditing SHA-256 integrity AND exact mathematics.

    Rejects both unsigned tampering (SHA-256 mismatch) AND forged re-signed certificates
    whose mathematical claims contradict the recorded inputs.
    """
    try:
        if not isinstance(witness, Mapping):
            raise PopGenGWASOracleError("Witness must be a JSON object/mapping.")
        _check_input_structure(witness)

        kind = witness.get("witness_kind")
        if kind not in VALID_WITNESS_KINDS:
            raise PopGenGWASOracleError(f"Unknown or missing witness_kind {kind!r}.")

        claimed_sha = witness.get("witness_sha256")
        if not isinstance(claimed_sha, str) or len(claimed_sha) != 64:
            raise PopGenGWASOracleError("Missing or malformed 64-hex 'witness_sha256'.")

        if not validate_owner_sovereign_contract(witness.get("owner_sovereign")):
            raise PopGenGWASOracleError("Invalid or tampered 'owner_sovereign' contract.")
        if witness.get("tool_name") != TOOL_NAME or witness.get("schema_version") != SCHEMA_VERSION:
            raise PopGenGWASOracleError("Witness tool_name or schema_version mismatch.")

        body = {k: v for k, v in witness.items() if k != "witness_sha256"}
        expected_sha = _canonical_sha256(body)
        sha_match = hmac.compare_digest(expected_sha, claimed_sha)

        math_error: str | None = None
        try:
            if kind == "hwe_exact_and_ld":
                math_checks = _verify_hwe_ld_math(witness)
            elif kind == "wright_fisher_and_kimura":
                math_checks = _verify_wright_fisher_math(witness)
            elif kind == "population_structure_fst_and_wahlund":
                math_checks = _verify_fst_wahlund_math(witness)
            elif kind == "gwas_association_gc_and_fdr":
                math_checks = _verify_gwas_math(witness)
            else:
                math_checks = _verify_epigenomics_math(witness)
        except Exception as math_exc:
            math_error = str(math_exc)[:MAX_ERROR_CHARS]
            math_checks = {"math_reverification_intact": False}

        math_all_ok = all(bool(v) for v in math_checks.values()) and math_error is None
        valid = bool(sha_match and math_all_ok)
        checks = {
            "sha256_digest_match": sha_match,
            "owner_sovereign_valid": True,
            "strict_finite_json": True,
            **math_checks,
        }
        report: dict[str, Any] = {
            "ok": True,
            "action": "verify_popgen_gwas_witness",
            "valid": valid,
            "witness_kind": kind,
            "sha256_match": sha_match,
            "math_verified": math_all_ok,
            "expected_witness_sha256": expected_sha,
            "claimed_witness_sha256": claimed_sha,
            "checks": checks,
            "tool_name": TOOL_NAME,
            "schema_version": SCHEMA_VERSION,
            "owner_sovereign": owner_sovereign_contract(),
        }
        if math_error is not None:
            report["math_error"] = math_error
        return report
    except Exception as exc:
        return {
            "ok": False,
            "action": "verify_popgen_gwas_witness",
            "valid": False,
            "sha256_match": False,
            "math_verified": False,
            "error": str(exc)[:MAX_ERROR_CHARS],
            "tool_name": TOOL_NAME,
            "schema_version": SCHEMA_VERSION,
            "owner_sovereign": owner_sovereign_contract(),
        }


def verify_popgen_gwas_witness_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 6: Independent machine-checked witness verification wrapper."""
    if "witness" in params:
        _check_allowed_keys(params, {"witness"}, "verify_popgen_gwas_witness")
        return verify_popgen_gwas_witness(params["witness"])
    if "witness_kind" in params or "witness_sha256" in params:
        return verify_popgen_gwas_witness(params)
    raise PopGenGWASOracleError("Parameter 'witness' (or a witness mapping directly) is required.")


# ---------------------------------------------------------------------------
# 10. OpenAI Function-Calling Schema & Unified Fuzzer-Safe Dispatcher
# ---------------------------------------------------------------------------


POPGEN_WRIGHT_FISHER_GWAS_ORACLE_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": (
            "Tool #162 / Super-Engine #116: Epigenomics, Population Genetics, Exact Discrete "
            "Wright-Fisher Markov Chain & Kimura Diffusion, F-Statistics & Wahlund Proof "
            "(Wright, Weir-Cockerham, Hudson), GWAS Association (Cochran-Armitage Trend Test, "
            "Newton-Raphson IRLS Logistic Regression, Genomic Control lambda_GC, Bonferroni/Holm/BH FDR), "
            "CpG Beta/M-Value & Comb-p Fisher/Stouffer-Liptak DMR Oracle with SHA-256 witness verification."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": list(VALID_ACTIONS),
                    "description": "Population genetics, epigenomics, GWAS, or verification action to execute.",
                },
                "params": {
                    "type": "object",
                    "description": (
                        "Action-specific parameters: HWE/LD (hwe_counts, haplotype_counts, genotype_table_3x3), "
                        "Wright-Fisher (N, s, h, mu, nu, initial_count, generations), "
                        "F-statistics/Wahlund (allele_freqs, sample_sizes, subpop_genotypes, loci, coalescent_n), "
                        "GWAS (cases, controls, genotypes, phenotypes, covariates, p_values, chi2_stats, alpha), "
                        "Epigenomics/DMR (methylated, unmethylated, beta_values, epiallele_counts, cpg_p_values, corr_matrix), "
                        "or 'witness' for verify_popgen_gwas_witness."
                    ),
                    "additionalProperties": True,
                },
            },
            "required": ["action"],
            "additionalProperties": True,
        },
    },
}

OPENAI_TOOL_SCHEMA = POPGEN_WRIGHT_FISHER_GWAS_ORACLE_SCHEMA
TOOL_SCHEMA = POPGEN_WRIGHT_FISHER_GWAS_ORACLE_SCHEMA


def get_openai_tool_schema() -> dict[str, Any]:
    return copy.deepcopy(POPGEN_WRIGHT_FISHER_GWAS_ORACLE_SCHEMA)


def _normalize_dispatch_args(action: Any, payload: Any) -> tuple[str, dict[str, Any]]:
    """Support BOTH calling conventions safely:
      1. Two-arg: dispatch(action="...", payload={...})
      2. Single-arg: dispatch({"action": "...", "params": {...}}) or JSON string
    """
    if payload is _PARAMS_UNSET:
        if action is _PARAMS_UNSET or action is None:
            raise PopGenGWASOracleError("Missing action/payload argument.")
        if isinstance(action, str):
            raw = action.strip()
            if not raw:
                raise PopGenGWASOracleError("Empty input string.")
            if len(raw.encode("utf-8")) > MAX_JSON_ARG_BYTES:
                raise PopGenGWASOracleError(f"JSON payload exceeds {MAX_JSON_ARG_BYTES} bytes cap.")
            if raw.startswith("{"):
                parsed = json.loads(raw)
                if not isinstance(parsed, Mapping):
                    raise PopGenGWASOracleError("JSON payload root must be an object.")
                return _normalize_dispatch_args(parsed, _PARAMS_UNSET)
            return raw, {}
        if isinstance(action, Mapping):
            _check_input_structure(action)
            act = action.get("action")
            if not isinstance(act, str) or not act.strip():
                raise PopGenGWASOracleError("Payload mapping must contain a non-empty string 'action'.")
            if "params" in action:
                extra_top = set(action.keys()) - {"action", "params"}
                if extra_top:
                    raise PopGenGWASOracleError(f"Unexpected top-level keys alongside 'params': {sorted(extra_top)}.")
                p = action["params"]
                if isinstance(p, str):
                    if len(p.encode("utf-8")) > MAX_JSON_ARG_BYTES:
                        raise PopGenGWASOracleError("JSON params string exceeds byte cap.")
                    p_parsed = json.loads(p)
                    if not isinstance(p_parsed, Mapping):
                        raise PopGenGWASOracleError("'params' JSON must decode to an object.")
                    _check_input_structure(p_parsed)
                    return act.strip(), dict(p_parsed)
                if not isinstance(p, Mapping):
                    raise PopGenGWASOracleError("'params' must be a JSON object/mapping.")
                return act.strip(), dict(p)
            flat = {k: v for k, v in action.items() if k != "action"}
            return act.strip(), flat
        raise PopGenGWASOracleError(f"Unsupported input type: {type(action).__name__}.")

    if not isinstance(action, str) or not action.strip():
        raise PopGenGWASOracleError("First argument 'action' must be a non-empty string.")
    act_str = action.strip()
    if isinstance(payload, str):
        if len(payload.encode("utf-8")) > MAX_JSON_ARG_BYTES:
            raise PopGenGWASOracleError("JSON payload string exceeds byte cap.")
        parsed = json.loads(payload)
        if not isinstance(parsed, Mapping):
            raise PopGenGWASOracleError("Payload JSON string must decode to an object.")
        _check_input_structure(parsed)
        return act_str, dict(parsed)
    if isinstance(payload, Mapping):
        _check_input_structure(payload)
        if "params" in payload and len(payload) == 1 and isinstance(payload["params"], Mapping):
            return act_str, dict(payload["params"])
        return act_str, dict(payload)
    raise PopGenGWASOracleError(f"Second argument 'payload' must be a mapping or JSON object string (got {type(payload).__name__}).")


def dispatch_epigenomics_population_genetics_wright_fisher_and_gwas_oracle(
    action: Any = _PARAMS_UNSET,
    payload: Any = _PARAMS_UNSET,
) -> dict[str, Any]:
    """Unified fuzzer-safe dispatcher for Tool #162 / Super-Engine #116.

    Never raises on adversarial inputs; always returns strict finite RFC-8259 JSON dict.
    """
    global _DEFAULT_CERT_CACHE
    action_name = ""
    try:
        action_name, params = _normalize_dispatch_args(action, payload)
        if action_name not in VALID_ACTIONS:
            raise PopGenGWASOracleError(
                f"Unknown action {action_name!r}. Valid actions: {', '.join(VALID_ACTIONS)}."
            )

        if action_name == "hwe_exact_and_ld_oracle":
            res = hwe_exact_and_ld_oracle_action(params)
        elif action_name == "wright_fisher_and_kimura_diffusion":
            res = wright_fisher_and_kimura_diffusion_action(params)
        elif action_name == "population_structure_fst_and_wahlund":
            res = population_structure_fst_and_wahlund_action(params)
        elif action_name == "gwas_association_gc_and_fdr":
            res = gwas_association_gc_and_fdr_action(params)
        elif action_name == "epigenomics_methylation_and_dmr":
            res = epigenomics_methylation_and_dmr_action(params)
        elif action_name == "verify_popgen_gwas_witness":
            res = verify_popgen_gwas_witness_action(params)
        else:
            _check_allowed_keys(params, {"out_path", "seed"}, "certify_popgen_wright_fisher_gwas_suite")
            out_arg = params.get("out_path", None)
            if out_arg is not None and _validate_safe_out_path(out_arg) is None:
                raise PopGenGWASOracleError("Invalid or unsafe 'out_path' (must be .json inside lab root).")
            seed_arg = _as_int_range(params.get("seed", DEFAULT_SEED), 0, (1 << 31) - 1, "seed")
            if out_arg is None and seed_arg == DEFAULT_SEED and _DEFAULT_CERT_CACHE is not None:
                cert = copy.deepcopy(_DEFAULT_CERT_CACHE)
            else:
                cert = certify_popgen_wright_fisher_gwas_oracle(out_path=out_arg, seed=seed_arg)
                if out_arg is None and seed_arg == DEFAULT_SEED:
                    _DEFAULT_CERT_CACHE = copy.deepcopy(cert)
            res = {
                "ok": bool(cert["payload"]["all_invariants_passed"]),
                "action": "certify_popgen_wright_fisher_gwas_suite",
                "tool_name": TOOL_NAME,
                "schema_version": SCHEMA_VERSION,
                "receipt": cert,
                "owner_sovereign": owner_sovereign_contract(),
            }

        clean = _sanitize_for_strict_json(res)
        json.dumps(clean, allow_nan=False)
        return clean
    except (PopGenGWASOracleError, ValueError, TypeError, json.JSONDecodeError, np.linalg.LinAlgError) as exc:
        err = _error_response(str(exc), action=action_name, code="VALIDATION_ERROR")
        json.dumps(err, allow_nan=False)
        return err
    except Exception as exc:
        err = _error_response(f"{type(exc).__name__}: {exc}", action=action_name, code="INTERNAL_ERROR")
        json.dumps(err, allow_nan=False)
        return err


dispatch_popgen_wright_fisher_gwas_oracle = dispatch_epigenomics_population_genetics_wright_fisher_and_gwas_oracle
run_popgen_wright_fisher_gwas_oracle = dispatch_epigenomics_population_genetics_wright_fisher_and_gwas_oracle
run_tool = dispatch_epigenomics_population_genetics_wright_fisher_and_gwas_oracle
execute_tool = dispatch_epigenomics_population_genetics_wright_fisher_and_gwas_oracle
dispatch = dispatch_epigenomics_population_genetics_wright_fisher_and_gwas_oracle


# ---------------------------------------------------------------------------
# 11. 16-Invariant Tamper-Evident SHA-256 Self-Certification Suite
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
            return {"valid": False, "error": "Unsupported receipt input type."}

        if not isinstance(doc, Mapping):
            return {"valid": False, "error": "Receipt root must be a JSON object."}
        if doc.get("schema_version") != RECEIPT_SCHEMA_VERSION:
            return {"valid": False, "error": f"Schema mismatch: {doc.get('schema_version')!r}"}
        if doc.get("module") != MODULE_NAME or doc.get("engine_id") != ENGINE_ID:
            return {"valid": False, "error": "Module/engine metadata mismatch."}
        if not validate_owner_sovereign_contract(doc.get("owner_sovereign")):
            return {"valid": False, "error": "Owner-sovereign contract verification failed."}

        payload = doc.get("payload")
        if not isinstance(payload, Mapping):
            return {"valid": False, "error": "Missing payload object."}
        claimed_payload_sha = doc.get("payload_sha256")
        claimed_receipt_sha = doc.get("receipt_sha256")
        if not isinstance(claimed_payload_sha, str) or not isinstance(claimed_receipt_sha, str):
            return {"valid": False, "error": "Missing SHA-256 digests."}

        expected_payload_sha = _canonical_sha256(payload)
        body_no_sig = {k: v for k, v in doc.items() if k != "receipt_sha256"}
        expected_receipt_sha = _canonical_sha256(body_no_sig)

        p_ok = hmac.compare_digest(expected_payload_sha, claimed_payload_sha)
        r_ok = hmac.compare_digest(expected_receipt_sha, claimed_receipt_sha)
        inv_ok = bool(payload.get("all_invariants_passed") is True)
        valid = bool(p_ok and r_ok and inv_ok)

        out: dict[str, Any] = {
            "valid": valid,
            "payload_sha256_match": p_ok,
            "receipt_sha256_match": r_ok,
            "all_invariants_passed": inv_ok,
            "invariants_passed": payload.get("invariants_passed"),
            "invariants_total": payload.get("invariants_total"),
            "payload_sha256": expected_payload_sha,
            "receipt_sha256": expected_receipt_sha,
        }
        if file_sha256 is not None:
            out["file_sha256"] = file_sha256
            out["file_bytes"] = file_bytes
        return out
    except Exception as exc:
        return {"valid": False, "error": str(exc)[:MAX_ERROR_CHARS]}


verify_receipt = verify_certification_receipt


def certify_popgen_wright_fisher_gwas_oracle(
    *,
    out_path: str | Path | None = None,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Execute 16 machine-checked invariants across all 5 subsystems + verifier and seal SHA-256 receipt."""
    t0 = time.perf_counter()
    seed_i = _as_int_range(seed, 0, (1 << 31) - 1, "seed")

    # INV-01: Exact HWE table sum == 1.0, Wigginton recurrence parity, Levene E[n_AB] & exact rational benchmarks
    hwe_small_0 = compute_hwe_exact(2, 0, 2)  # n_A=4, n_B=4, N=4 -> P(0) = 3/35
    hwe_small_4 = compute_hwe_exact(0, 4, 0)  # -> P(4)=8/35, P(0)=3/35 <= 8/35 -> p = 11/35
    hwe_sparse = compute_hwe_exact(1, 0, 99)  # exact p = 1/199 while Pearson chi2 = 100
    hwe_wigg = hwe_exact_and_ld_oracle_action({"hwe_counts": [5, 14, 81]})
    hw = hwe_wigg["hwe"]
    inv01 = bool(
        abs(hwe_small_0["p_value_exact"] - 3.0 / 35.0) < 1.0e-14
        and abs(hwe_small_4["p_value_exact"] - 11.0 / 35.0) < 1.0e-14
        and abs(hwe_sparse["p_value_exact"] - 1.0 / 199.0) < 1.0e-14
        and abs(hwe_sparse["chi2_pearson"] - 100.0) < 1.0e-12
        and hw["witness_metrics"]["table_sum_err"] < 1.0e-13
        and hw["witness_metrics"]["lgamma_vs_recurrence_max_diff"] < 1.0e-13
        and hw["witness_metrics"]["levene_mean_err"] < 1.0e-12
        and hw["witness_metrics"]["chi2_equals_N_FIS2_err"] < 1.0e-12
        and abs(hw["p_value_exact"] - 0.004309811180992476) < 1.0e-13
    )

    # INV-02: Two-locus haplotype EM phasing & LD conservation witnesses
    # True coupling haplotypes (0.4, 0.1, 0.1, 0.4) -> N=1000 expected 3x3 diploid table
    tab_3x3 = [
        [160, 80, 10],
        [80, 340, 80],
        [10, 80, 160],
    ]
    ld_em_w = hwe_exact_and_ld_oracle_action({"genotype_table_3x3": tab_3x3})
    ld = ld_em_w["ld"]
    inv02 = bool(
        ld["em_phasing"]["em_converged"] is True
        and ld["em_phasing"]["em_monotonic"] is True
        and ld["witness_metrics"]["haplotype_prob_sum_err"] < 1.0e-14
        and ld["witness_metrics"]["marginal_A_err"] < 1.0e-14
        and ld["witness_metrics"]["marginal_B_err"] < 1.0e-14
        and ld["witness_metrics"]["D_cross_product_identity_err"] < 1.0e-14
        and ld["witness_metrics"]["hill_robertson_chi2_identity_err"] < 1.0e-11
        and ld["witness_metrics"]["r2_le_abs_D_prime"] is True
        and abs(ld["haplotype_freqs"]["AB"] - 0.4) < 1.0e-10
        and abs(ld["D"] - 0.15) < 1.0e-10
        and abs(ld["D_prime"] - 0.6) < 1.0e-10
        and abs(ld["r2"] - 0.36) < 1.0e-10
    )

    # INV-03: Wright-Fisher neutral absorption martingale u(p) == p (< 1e-13) & heterozygosity decay
    wf_neut = wright_fisher_and_kimura_diffusion_action({"N": 25, "s": 0.0, "initial_count": 15, "generations": 40})
    inv03 = bool(
        wf_neut["matrix_witness"]["max_row_sum_err"] < 1.0e-13
        and wf_neut["matrix_witness"]["single_step_mean_err"] < 1.0e-13
        and wf_neut["matrix_witness"]["single_step_var_err"] < 1.0e-13
        and wf_neut["absorbing"]["fixation_linear_residual_inf"] < 1.0e-12
        and wf_neut["absorbing"]["absorption_time_linear_residual_inf"] < 1.0e-12
        and wf_neut["absorbing"]["fixation_plus_loss_unity_err"] < 1.0e-13
        and wf_neut["absorbing"]["neutral_u_equals_p_max_err"] < 1.0e-13
        and wf_neut["heterozygosity_decay"]["neutral_decay_max_abs_err"] < 1.0e-13
    )

    # INV-04: Wright-Fisher positive/negative selection & dominance vs Kimura diffusion parity
    wf_pos = wright_fisher_and_kimura_diffusion_action({"N": 50, "s": 0.01, "h": 0.5, "initial_count": 20, "generations": 10})
    wf_neg = wright_fisher_and_kimura_diffusion_action({"N": 50, "s": -0.01, "h": 0.5, "initial_count": 20, "generations": 10})
    wf_dom = wright_fisher_and_kimura_diffusion_action({"N": 40, "s": 0.01, "h": 0.8, "initial_count": 16, "generations": 5})
    p_init = 20.0 / 100.0
    inv04 = bool(
        wf_pos["absorbing"]["fixation_linear_residual_inf"] < 1.0e-12
        and wf_neg["absorbing"]["fixation_linear_residual_inf"] < 1.0e-12
        and wf_pos["absorbing"]["fixation_prob_initial"] > p_init > wf_neg["absorbing"]["fixation_prob_initial"]
        and wf_pos["kimura_diffusion"]["discrete_vs_kimura_max_abs_diff"] < 5.0e-3
        and wf_neg["kimura_diffusion"]["discrete_vs_kimura_max_abs_diff"] < 5.0e-3
        and wf_dom["kimura_diffusion"]["discrete_vs_kimura_max_abs_diff"] < 8.0e-3
    )

    # INV-05: Wright-Fisher bidirectional mutation-drift ergodic stationary distribution
    wf_mut = wright_fisher_and_kimura_diffusion_action({"N": 20, "s": 0.0, "mu": 0.02, "nu": 0.06, "generations": 15})
    st_m = wf_mut["stationary"]
    inv05 = bool(
        wf_mut["regime"] == "ergodic_mutation_drift"
        and st_m["stationary_residual_inf"] < 1.0e-12
        and st_m["stationary_sum_err"] < 1.0e-13
        and st_m["stationary_min_prob"] > 0.0
        and st_m["neutral_mean_freq_err"] < 1.0e-12
        and st_m["neutral_finite_N_het_err"] < 1.0e-12
    )

    # INV-06: Wahlund effect exact deficit H_T - H_S == 2*Var(p) & Wright hierarchy (1-F_IT)==(1-F_IS)(1-F_ST)
    fst_w = population_structure_fst_and_wahlund_action({
        "subpop_genotypes": [[64, 32, 4], [16, 48, 36], [4, 32, 64]],
        "coalescent_n": 20,
        "segregating_sites": 15,
        "pairwise_pi": 4.2,
    })
    pl = fst_w["primary_locus"]
    inv06 = bool(
        pl["wahlund"]["H_S_le_H_T"] is True
        and pl["wahlund"]["identity_err"] < 1.0e-14
        and pl["wahlund"]["AA_excess_identity_err"] < 1.0e-14
        and pl["wahlund"]["BB_excess_identity_err"] < 1.0e-14
        and pl["wright"]["hierarchy_identity_err"] < 1.0e-14
        and pl["weir_cockerham"]["hierarchy_identity_err"] < 1.0e-14
        and pl["wahlund"]["deficit_H_T_minus_H_S"] > 0.05
    )

    # INV-07: Weir-Cockerham & Hudson multi-locus F_ST + exact asymptotic 2-deme Wright-Hudson bridge
    fst_2large = population_structure_fst_and_wahlund_action({
        "allele_freqs": [0.2, 0.8],
        "sample_sizes": [100_000, 100_000],
    })
    f_w_2 = fst_2large["primary_locus"]["wright"]["F_ST"]
    f_h_2 = fst_2large["primary_locus"]["hudson"]["F_ST_ratio_of_averages"]
    f_wc_2 = fst_2large["primary_locus"]["weir_cockerham"]["F_ST_theta_hat"]
    bridge_theory = (2.0 * f_w_2) / (1.0 + f_w_2)
    fst_multi = population_structure_fst_and_wahlund_action({
        "loci": [
            {"allele_freqs": [0.1, 0.9], "sample_sizes": [50, 50]},
            {"allele_freqs": [0.4, 0.6], "sample_sizes": [50, 50]},
            {"allele_freqs": [0.5, 0.5], "sample_sizes": [50, 50]},
        ]
    })
    inv07 = bool(
        abs(f_h_2 - bridge_theory) < 1.0e-4
        and abs(f_wc_2 - bridge_theory) < 1.0e-4
        and fst_multi["num_loci"] == 3
        and fst_multi["multi_locus_summary"]["max_wahlund_identity_err"] < 1.0e-14
        and fst_multi["multi_locus_summary"]["all_H_S_le_H_T"] is True
        and 0.25 < fst_multi["multi_locus_summary"]["hudson_F_ST_ratio"] < 0.70
    )

    # INV-08: GWAS Cochran-Armitage Trend Test (additive/dominant/recessive) + exact Logistic Score identity
    gwas_catt_add = gwas_association_gc_and_fdr_action({
        "cases": [20, 55, 45],
        "controls": [50, 50, 20],
        "trend_model": "additive",
        "run_irls_on_table": True,
    })
    catt_scaled = compute_cochran_armitage_trend([20, 55, 45], [50, 50, 20], weights=[0.0, 0.5, 1.0])
    catt_dom = compute_cochran_armitage_trend([20, 55, 45], [50, 50, 20], model="dominant")
    catt_rec = compute_cochran_armitage_trend([20, 55, 45], [50, 50, 20], model="recessive")
    inv08 = bool(
        abs(gwas_catt_add["cochran_armitage"]["chi2_stat"] - catt_scaled["chi2_stat"]) < 1.0e-13
        and gwas_catt_add["cochran_armitage"]["logistic_score_equiv_err"] < 1.0e-12
        and gwas_catt_add["irls_from_table"]["catt_vs_logistic_score_err"] < 1.0e-12
        and gwas_catt_add["irls_from_table"]["grad_inf_norm"] < 1.0e-11
        and catt_dom["chi2_stat"] > 0.0
        and catt_rec["chi2_stat"] > 0.0
    )

    # INV-09: GWAS Newton-Raphson IRLS Logistic Regression with covariates & exact gradient < 1e-11
    rng = np.random.default_rng(seed_i)
    n_gwas = 180
    g_sim = rng.choice([0.0, 1.0, 2.0], size=n_gwas, p=[0.49, 0.42, 0.09])
    cov_sim = rng.normal(0.0, 1.0, size=(n_gwas, 2))
    eta_true = -0.5 + 0.85 * g_sim + 0.4 * cov_sim[:, 0] - 0.3 * cov_sim[:, 1]
    prob_true = 1.0 / (1.0 + np.exp(-eta_true))
    y_sim = (rng.uniform(0.0, 1.0, size=n_gwas) < prob_true).astype(float)
    gwas_irls_w = gwas_association_gc_and_fdr_action({
        "genotypes": g_sim.tolist(),
        "phenotypes": y_sim.tolist(),
        "covariates": cov_sim.tolist(),
    })
    ir = gwas_irls_w["irls_logistic"]
    inv09 = bool(
        ir["grad_inf_norm"] < 1.0e-11
        and ir["irls_monotonic_ascent"] is True
        and ir["log_likelihood_full"] >= ir["log_likelihood_null"]
        and ir["wald_chi2"] > 0.0
        and ir["score_chi2"] > 0.0
        and ir["lrt_chi2"] > 0.0
        and ir["odds_ratio_ci95"][0] < ir["odds_ratio"] < ir["odds_ratio_ci95"][1]
    )

    # INV-10: Genomic Control lambda_GC + Bonferroni / Holm / BH FDR monotonicity & chain
    panel_chi2 = [0.15, 0.45, 0.72, 1.15, 1.85, 2.90, 5.40, 8.20, 14.5, 28.0]
    gwas_fdr_w = gwas_association_gc_and_fdr_action({"chi2_stats": panel_chi2, "alpha": 0.05})
    gc_b = gwas_fdr_w["genomic_control_and_fdr"]
    inv10 = bool(
        abs(gc_b["chi2_1_median_ref"] - 0.454936423119572) < 1.0e-12
        and gc_b["lambda_GC"] > 1.0
        and abs(gc_b["lambda_GC_after_correction"] - 1.0) < 1.0e-12
        and gc_b["witness_metrics"]["bh_sorted_monotonic"] is True
        and gc_b["witness_metrics"]["holm_sorted_monotonic"] is True
        and gc_b["witness_metrics"]["bh_stepup_threshold_parity"] is True
        and gc_b["witness_metrics"]["universal_ordering_p_le_bh_le_holm_le_bonf"] is True
        and gc_b["witness_metrics"]["gc_restores_unit_lambda_when_inflated"] is True
    )

    # INV-11: Epigenomic CpG Beta <-> M-value bijection & Shannon methylation entropy
    epi_m = epigenomics_methylation_and_dmr_action({
        "methylated": [500.0, 2000.0, 8000.0, 9500.0],
        "unmethylated": [9400.0, 1900.0, 1900.0, 400.0],
        "alpha_offset": 100.0,
        "epiallele_counts": {"0000": 40, "1111": 40, "0101": 10, "1010": 10},
    })
    cm = epi_m["cpg_methylation"]
    ee = epi_m["epiallele_entropy"]
    inv11 = bool(
        cm["bijection_max_roundtrip_err"] < 1.0e-14
        and abs(cm["beta_values"][0] - 0.05) < 1.0e-14
        and abs(cm["beta_values"][1] - 0.50) < 1.0e-14
        and abs(cm["m_values_log2"][1] - 0.0) < 1.0e-14
        and abs(cm["site_shannon_entropies_bits"][1] - 1.0) < 1.0e-14
        and ee["entropy_within_bounds"] is True
        and ee["prob_sum_err"] < 1.0e-14
        and abs(ee["shannon_entropy_bits"] - (-(2 * 0.4 * math.log2(0.4) + 2 * 0.1 * math.log2(0.1)))) < 1.0e-13
    )

    # INV-12: Epigenomic DMR Fisher/Stouffer/Comb-p correlated Stouffer-Liptak & inverse-normal tail witness
    cpg_ps = [0.002, 0.005, 0.01, 0.008]
    cpg_pos = [1000, 1050, 1120, 1200]
    dmr_ind = epigenomics_methylation_and_dmr_action({"cpg_p_values": cpg_ps})
    dmr_corr = epigenomics_methylation_and_dmr_action({
        "cpg_p_values": cpg_ps,
        "positions": cpg_pos,
        "corr_length_bp": 200.0,
        "corr_rho0": 0.8,
        "total_genome_length_bp": 100_000.0,
    })
    dc_i = dmr_ind["dmr_combination"]
    dc_c = dmr_corr["dmr_combination"]
    inv12 = bool(
        dc_i["witness_metrics"]["inverse_normal_tail_max_rel_err"] < 1.0e-12
        and dc_i["witness_metrics"]["fisher_gamma_vs_poisson_err"] < 1.0e-13
        and abs(
            dc_i["stouffer_independent"]["p_value"]
            - dc_i["correlated_combination"]["stouffer_liptak_p_value"]
        ) < 1.0e-14
        and abs(
            dc_i["stouffer_independent"]["p_value"]
            - dc_i["correlated_combination"]["stouffer_liptak_cholesky_p_value"]
        ) < 1.0e-14
        and dc_c["correlated_combination"]["stouffer_liptak_p_value"] > dc_c["stouffer_independent"]["p_value"]
        and dc_c["correlated_combination"]["brown_p_value"] > dc_c["fisher"]["p_value"]
        and dc_c["correlated_combination"]["cholesky_reconstruction_err"] < 1.0e-13
        and dc_c["sidak_dmr"]["sidak_adjusted_p"] > dc_c["sidak_dmr"]["unadjusted_region_p"]
    )

    # INV-13: Independent witness verifier accepts ALL 5 honest witness types
    honest_witnesses = [hwe_wigg, wf_neut, fst_w, gwas_irls_w, dmr_corr]
    ver_honest = [verify_popgen_gwas_witness(w) for w in honest_witnesses]
    inv13 = all(
        v["ok"] is True and v["valid"] is True and v["sha256_match"] is True and v["math_verified"] is True
        for v in ver_honest
    )

    # INV-14: Independent witness verifier rejects BOTH unsigned tampering AND forged re-signed tampering
    t_unsigned = copy.deepcopy(hwe_wigg)
    t_unsigned["hwe"]["p_value_exact"] = 0.5
    v_t1 = verify_popgen_gwas_witness(t_unsigned)

    t_forged_wf = copy.deepcopy(wf_neut)
    t_forged_wf["absorbing"]["fixation_prob_initial"] = 0.99
    t_forged_wf = _seal_witness(t_forged_wf)
    v_t2 = verify_popgen_gwas_witness(t_forged_wf)

    t_forged_fst = copy.deepcopy(fst_w)
    t_forged_fst["primary_locus"]["wright"]["F_ST"] = 0.99
    t_forged_fst = _seal_witness(t_forged_fst)
    v_t3 = verify_popgen_gwas_witness(t_forged_fst)

    t_forged_gwas = copy.deepcopy(gwas_irls_w)
    t_forged_gwas["irls_logistic"]["beta_hat"][1] += 0.5
    t_forged_gwas = _seal_witness(t_forged_gwas)
    v_t4 = verify_popgen_gwas_witness(t_forged_gwas)

    t_forged_dmr = copy.deepcopy(dmr_corr)
    t_forged_dmr["dmr_combination"]["fisher"]["p_value"] = 0.999
    t_forged_dmr = _seal_witness(t_forged_dmr)
    v_t5 = verify_popgen_gwas_witness(t_forged_dmr)

    inv14 = bool(
        v_t1["valid"] is False and v_t1["sha256_match"] is False
        and v_t2["valid"] is False and v_t2["sha256_match"] is True and v_t2["math_verified"] is False
        and v_t3["valid"] is False and v_t3["sha256_match"] is True and v_t3["math_verified"] is False
        and v_t4["valid"] is False and v_t4["sha256_match"] is True and v_t4["math_verified"] is False
        and v_t5["valid"] is False and v_t5["sha256_match"] is True and v_t5["math_verified"] is False
    )

    # INV-15: OpenAI schema, dual-convention dispatcher & adversarial fuzzer hardening
    schema = get_openai_tool_schema()
    d_two = dispatch_epigenomics_population_genetics_wright_fisher_and_gwas_oracle(
        "hwe_exact_and_ld_oracle", {"hwe_counts": [25, 50, 25]}
    )
    d_alias = dispatch_popgen_wright_fisher_gwas_oracle(
        {"action": "wright_fisher_and_kimura_diffusion", "params": {"N": 10, "s": 0.0}}
    )
    d_json = dispatch_popgen_wright_fisher_gwas_oracle(
        json.dumps({"action": "epigenomics_methylation_and_dmr", "beta_values": [0.25, 0.5, 0.75]})
    )
    fuzz_probes = [
        dispatch_popgen_wright_fisher_gwas_oracle(),
        dispatch_popgen_wright_fisher_gwas_oracle(None),
        dispatch_popgen_wright_fisher_gwas_oracle(""),
        dispatch_popgen_wright_fisher_gwas_oracle("{bad json"),
        dispatch_popgen_wright_fisher_gwas_oracle("unknown_action", {}),
        dispatch_popgen_wright_fisher_gwas_oracle("hwe_exact_and_ld_oracle", {"hwe_counts": [-1, 10, 10]}),
        dispatch_popgen_wright_fisher_gwas_oracle("hwe_exact_and_ld_oracle", {"hwe_counts": [0, 0, 0]}),
        dispatch_popgen_wright_fisher_gwas_oracle("wright_fisher_and_kimura_diffusion", {"N": 10_000}),
        dispatch_popgen_wright_fisher_gwas_oracle("wright_fisher_and_kimura_diffusion", {"N": 10, "s": float("nan")}),
        dispatch_popgen_wright_fisher_gwas_oracle("wright_fisher_and_kimura_diffusion", {"N": 10, "s": -0.6}),
        dispatch_popgen_wright_fisher_gwas_oracle("population_structure_fst_and_wahlund", {"allele_freqs": [0.5]}),
        dispatch_popgen_wright_fisher_gwas_oracle("population_structure_fst_and_wahlund", {"allele_freqs": [0.2, 1.5]}),
        dispatch_popgen_wright_fisher_gwas_oracle("gwas_association_gc_and_fdr", {"p_values": []}),
        dispatch_popgen_wright_fisher_gwas_oracle("gwas_association_gc_and_fdr", {"p_values": [-0.01, 0.5]}),
        dispatch_popgen_wright_fisher_gwas_oracle("gwas_association_gc_and_fdr", {"p_values": [0.2, 1.2]}),
        dispatch_popgen_wright_fisher_gwas_oracle("gwas_association_gc_and_fdr", {"cases": [0, 0, 0], "controls": [10, 10, 10]}),
        dispatch_popgen_wright_fisher_gwas_oracle("gwas_association_gc_and_fdr", {"genotypes": [1, 1, 1, 1], "phenotypes": [0, 1, 0, 1]}),
        dispatch_popgen_wright_fisher_gwas_oracle("epigenomics_methylation_and_dmr", {"beta_values": [1.5]}),
        dispatch_popgen_wright_fisher_gwas_oracle("epigenomics_methylation_and_dmr", {"cpg_p_values": [0.0, 0.5]}),
        dispatch_popgen_wright_fisher_gwas_oracle(
            "epigenomics_methylation_and_dmr",
            {"cpg_p_values": [0.01, 0.02, 0.03], "corr_matrix": [[1.0, 0.9, 0.9], [0.9, 1.0, -0.9], [0.9, -0.9, 1.0]]},
        ),
        dispatch_popgen_wright_fisher_gwas_oracle("certify_popgen_wright_fisher_gwas_suite", {"out_path": "../../etc/passwd"}),
    ]
    inv15 = bool(
        schema["type"] == "function"
        and schema["function"]["name"] == TOOL_NAME
        and tuple(schema["function"]["parameters"]["properties"]["action"]["enum"]) == VALID_ACTIONS
        and TOOL_NUMBER == 162
        and ENGINE_NUMBER == 116
        and d_two["ok"] is True
        and d_alias["ok"] is True
        and d_json["ok"] is True
        and all(r.get("ok") is False for r in fuzz_probes)
    )
    for r in fuzz_probes + [d_two, d_alias, d_json]:
        json.dumps(r, allow_nan=False)

    # INV-16: Determinism SHA-256, Owner-Sovereign zero weight mutation & bounded runtime
    wf_neut_repeat = wright_fisher_and_kimura_diffusion_action({"N": 25, "s": 0.0, "initial_count": 15, "generations": 40})
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    inv16 = bool(
        hmac.compare_digest(wf_neut["witness_sha256"], wf_neut_repeat["witness_sha256"])
        and validate_owner_sovereign_contract(owner_sovereign_contract())
        and OWNER_SOVEREIGN_CONTRACT["base_weight_mutation"] == 0.0
        and elapsed_ms < 10_000.0
    )

    checks: dict[str, bool] = {
        "inv01_hwe_exact_table_sum_unity_and_wigginton_benchmarks": inv01,
        "inv02_two_locus_ld_em_phasing_and_probability_conservation": inv02,
        "inv03_wright_fisher_neutral_absorption_martingale_and_heterozygosity_decay": inv03,
        "inv04_wright_fisher_selection_vs_kimura_diffusion_parity": inv04,
        "inv05_wright_fisher_mutation_drift_ergodic_stationarity": inv05,
        "inv06_wahlund_effect_exact_deficit_and_wright_f_hierarchy": inv06,
        "inv07_weir_cockerham_and_hudson_fst_unbiased_and_asymptotic_bridge": inv07,
        "inv08_gwas_cochran_armitage_trend_and_score_test_equivalence": inv08,
        "inv09_gwas_irls_logistic_exact_gradient_wald_score_lrt": inv09,
        "inv10_gwas_genomic_control_and_fdr_monotonicity_chain": inv10,
        "inv11_epigenomics_beta_m_bijection_and_shannon_entropy": inv11,
        "inv12_epigenomics_dmr_fisher_stouffer_and_correlated_combp": inv12,
        "inv13_independent_witness_verifier_accepts_all_5_honest_witnesses": inv13,
        "inv14_independent_witness_verifier_rejects_unsigned_and_forged_tampering": inv14,
        "inv15_schema_dual_dispatcher_and_adversarial_fuzzer_hardening": inv15,
        "inv16_determinism_sha256_owner_sovereign_and_bounded_runtime": inv16,
    }
    passed = sum(1 for v in checks.values() if v)
    total = len(checks)
    all_passed = passed == total

    summary: dict[str, Any] = {
        "hwe_wigginton_5_14_81_p_exact": _clean_float(hw["p_value_exact"]),
        "hwe_table_sum_err": _clean_float(hw["witness_metrics"]["table_sum_err"]),
        "ld_em_r2": _clean_float(ld["r2"]),
        "ld_em_D_prime": _clean_float(ld["D_prime"]),
        "wf_neutral_u_equals_p_max_err": _clean_float(wf_neut["absorbing"]["neutral_u_equals_p_max_err"]),
        "wf_neutral_het_decay_max_err": _clean_float(wf_neut["heterozygosity_decay"]["neutral_decay_max_abs_err"]),
        "wf_pos_sel_vs_kimura_max_diff": _clean_float(wf_pos["kimura_diffusion"]["discrete_vs_kimura_max_abs_diff"]),
        "wf_ergodic_stationary_resid": _clean_float(st_m["stationary_residual_inf"]),
        "wahlund_exact_identity_err": _clean_float(pl["wahlund"]["identity_err"]),
        "weir_cockerham_fst": _clean_float(pl["weir_cockerham"]["F_ST_theta_hat"]),
        "hudson_fst": _clean_float(pl["hudson"]["F_ST_ratio_of_averages"]),
        "gwas_catt_vs_score_err": _clean_float(gwas_catt_add["irls_from_table"]["catt_vs_logistic_score_err"]),
        "gwas_irls_grad_inf_norm": _clean_float(ir["grad_inf_norm"]),
        "gwas_lambda_GC": _clean_float(gc_b["lambda_GC"]),
        "epigenomics_beta_m_roundtrip_err": _clean_float(cm["bijection_max_roundtrip_err"]),
        "dmr_inv_normal_tail_max_rel_err": _clean_float(dc_i["witness_metrics"]["inverse_normal_tail_max_rel_err"]),
        "base_weight_mutation": 0.0,
        "elapsed_ms": elapsed_ms,
    }

    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "module": MODULE_NAME,
        "tool_name": TOOL_NAME,
        "module_version": MODULE_VERSION,
        "wave": WAVE_TAG,
        "tool_number": TOOL_NUMBER,
        "engine_number": ENGINE_NUMBER,
        "engine_id": ENGINE_ID,
        "seed": seed_i,
        "ok": all_passed,
        "verified": all_passed,
        "all_invariants_passed": all_passed,
        "invariants_passed": passed,
        "invariants_total": total,
        "checks": checks,
        "summary": summary,
        "base_weight_mutation": 0.0,
        "elapsed_ms": elapsed_ms,
    }

    receipt: dict[str, Any] = {
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "module": MODULE_NAME,
        "tool_name": TOOL_NAME,
        "module_version": MODULE_VERSION,
        "wave": WAVE_TAG,
        "tool_number": TOOL_NUMBER,
        "engine_number": ENGINE_NUMBER,
        "engine_id": ENGINE_ID,
        "owner_sovereign": owner_sovereign_contract(),
        "payload": payload,
        "payload_sha256": _canonical_sha256(payload),
    }
    receipt["receipt_sha256"] = _canonical_sha256(receipt)
    clean_receipt = _sanitize_for_strict_json(receipt)

    if out_path is not None:
        safe_p = _validate_safe_out_path(str(out_path))
        if safe_p is None:
            raise PopGenGWASOracleError("Invalid out_path.")
        safe_p.parent.mkdir(parents=True, exist_ok=True)
        safe_p.write_text(_strict_dumps(clean_receipt, indent=2) + "\n", encoding="utf-8")

    return clean_receipt


certify_oracle = certify_popgen_wright_fisher_gwas_oracle
run_certification = certify_popgen_wright_fisher_gwas_oracle


# ---------------------------------------------------------------------------
# 12. CLI Entrypoint (`--certify`, `--out`, `--verify-receipt`, `--schema`, `--action`, `--demo`)
# ---------------------------------------------------------------------------


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=TOOL_NAME,
        description=(
            "Wave-54B — Tool #162 / Super-Engine #116: Epigenomics, Population Genetics, "
            "Exact Discrete Wright-Fisher/Kimura Diffusion & GWAS Statistical Association Oracle."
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
        help="Run full 16-invariant certification and seal audits/popgen_wright_fisher_gwas_oracle_cert.json.",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help=f"Output path for certification receipt JSON (default: {DEFAULT_CERT_REL_PATH}).",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Deterministic seed.")
    parser.add_argument("--schema", action="store_true", help="Print OpenAI TOOL_SCHEMA JSON.")
    parser.add_argument("--demo", action="store_true", help="Run concise live verification demo without disk write.")
    parser.add_argument("--action", type=str, default="", help="Execute a single tool action.")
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
        res = dispatch_popgen_wright_fisher_gwas_oracle(args.action, args.params)
        print(_strict_dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.demo or args.command == "demo":
        cert = certify_popgen_wright_fisher_gwas_oracle(out_path=None, seed=args.seed)
        print(_strict_dumps(cert["payload"]["summary"], indent=2))
        return 0 if cert["payload"]["all_invariants_passed"] else 1

    if args.certify or args.command == "certify" or args.out is not None:
        raw_out = args.out if args.out is not None else str(LAB_ROOT / DEFAULT_CERT_REL_PATH)
        out_p = _validate_safe_out_path(raw_out)
        if out_p is None:
            print(_strict_dumps(_error_response("Invalid --out path."), indent=2))
            return 1
        cert = certify_popgen_wright_fisher_gwas_oracle(out_path=out_p, seed=args.seed)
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
    "RECEIPT_SCHEMA_VERSION",
    "DEFAULT_SEED",
    "DEFAULT_CERT_REL_PATH",
    "VALID_ACTIONS",
    "SUPPORTED_ACTIONS",
    "VALID_WITNESS_KINDS",
    "OWNER_SOVEREIGN_CONTRACT",
    "CHI2_1_MEDIAN",
    "PopGenGWASOracleError",
    "owner_sovereign_contract",
    "validate_owner_sovereign_contract",
    "norm_sf",
    "norm_cdf",
    "norm_two_sided_p",
    "norm_isf",
    "norm_ppf",
    "regularized_gamma_q",
    "chi2_sf",
    "chi2_even_df_exact_poisson_sf",
    "p_to_chi2_1df",
    "compute_hwe_exact",
    "compute_two_locus_ld",
    "hwe_exact_and_ld_oracle_action",
    "kimura_fixation_probability",
    "build_wright_fisher_matrix",
    "wright_fisher_and_kimura_diffusion_action",
    "population_structure_fst_and_wahlund_action",
    "compute_cochran_armitage_trend",
    "fit_gwas_irls_logistic",
    "compute_genomic_control_and_fdr",
    "gwas_association_gc_and_fdr_action",
    "compute_cpg_beta_m_and_entropy",
    "compute_dmr_pvalue_combination",
    "epigenomics_methylation_and_dmr_action",
    "verify_popgen_gwas_witness",
    "verify_popgen_gwas_witness_action",
    "POPGEN_WRIGHT_FISHER_GWAS_ORACLE_SCHEMA",
    "OPENAI_TOOL_SCHEMA",
    "TOOL_SCHEMA",
    "get_openai_tool_schema",
    "dispatch_epigenomics_population_genetics_wright_fisher_and_gwas_oracle",
    "dispatch_popgen_wright_fisher_gwas_oracle",
    "run_popgen_wright_fisher_gwas_oracle",
    "run_tool",
    "execute_tool",
    "dispatch",
    "verify_certification_receipt",
    "verify_receipt",
    "certify_popgen_wright_fisher_gwas_oracle",
    "certify_oracle",
    "run_certification",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
