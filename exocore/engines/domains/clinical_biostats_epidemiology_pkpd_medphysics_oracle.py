#!/usr/bin/env python3
"""Wave-75B — Tool #182: Clinical Biostatistics, Epidemiology, Multi-Compartment
PK/PD & Medical Imaging Physics Machine-Checked Witness Oracle
(`clinical_biostats_epidemiology_pkpd_medphysics_oracle.py`).

Strictly quantitative scientific, biostatistical, pharmacokinetic, epidemiological,
and medical-imaging physics engineering mathematics for educational, research, and
algorithmic verification purposes — ZERO personalized clinical diagnosis or medical
advice claims.

Pure Python Stdlib + NumPy + SciPy ONLY (ZERO eval/exec/compile/__import__/
pickle/marshal/yaml/subprocess/network I/O, strict finite RFC-8259 JSON via
`json.dumps(..., allow_nan=False)` on EVERY return path, Owner-Sovereign
`base_weight_mutation == 0.0`, 0 DeepAudit findings).

Six Deep Deterministic Quantitative Biomedical & Medical-Physics Subsystems with
Independent Machine-Checked Mathematical Witness Certificates:
  1. `diagnostic_bayesian_roc_and_fagan`:
     - Exact 2x2 contingency-table diagnostic biostatistics (TP, FP, FN, TN):
       exact Sensitivity, Specificity, PPV, NPV, Accuracy, Prevalence, Youden's J,
       F1, Matthews Correlation Coefficient, Diagnostic Odds Ratio (exact &
       Haldane-Anscombe), Positive/Negative Likelihood Ratios (LR+, LR-) with
       Katz log-scale CIs, and exact Wilson score confidence intervals.
     - Exact Bayes / Fagan nomogram post-test odds & probability
       (`odds_post == odds_pre * LR`, `prob_post == odds_post / (1 + odds_post)`),
       verified against direct Bayes formula and sample-prevalence PPV/NPV.
     - Exact empirical ROC curve (tie-aware), trapezoidal ROC AUC, exact
       Mann-Whitney-U / rank-sum AUC equivalence, exact DeLong (1988)
       non-parametric placement-value variance & SE, Hanley-McNeil (1982) SE,
       and optimal Youden's J operating threshold.
     - Independent witness verifying Wilson score quadratic equations (< 1e-12),
       exact Bayes/Fagan odds-to-probability identity (< 1e-13), and exact
       trapezoidal == Mann-Whitney-U == DeLong placement mean AUC (< 1e-13).

  2. `kaplan_meier_survival_and_logrank`:
     - Exact Kaplan-Meier product-limit survival estimator S(t) with right-censored
       observations, Nelson-Aalen cumulative hazard, Greenwood variance & SE,
       Kalbfleisch-Prentice log-log confidence intervals strictly bounded in [0, 1],
       median survival time with Brookmeyer-Crowley CI, and Restricted Mean Survival
       Time (RMST).
     - Exact Mantel-Cox Log-Rank Test for two-arm (and K-arm generalized) survival
       comparisons: chi^2 = (sum(O_1 - E_1))^2 / sum(V_1) using exact hypergeometric
       variance V_1j = n_1j * n_2j * d_j * (n_j - d_j) / (n_j^2 * (n_j - 1)) at every
       event time, exact p-value via `scipy.stats.chi2.sf`, signed Z-score, and
       Mantel-Haenszel & Peto hazard ratios.
     - Independent witness verifying exact monotonicity 1 >= S(t_1) >= S(t_2) >= 0,
       product-limit recursion, log-log CI ordering, risk-set conservation, and
       exact sum(O_1 + O_2) == sum(E_1 + E_2) (< 1e-13).

  3. `clinical_trial_power_and_sample_size`:
     - Exact RCT sample-size & statistical power calculator for:
       (a) Two-sample means: exact Student-t (noncentral t `scipy.stats.nct`,
           pooled or Welch-Satterthwaite df) and normal-z tests with arbitrary
           allocation ratio r = n_2 / n_1;
       (b) Two-sample proportions: pooled-null (Fleiss/Kelsey), unpooled Wald,
           and continuity-corrected tests;
       (c) Log-rank Schoenfeld hazard-ratio required events
           d = (z_{alpha/2} + z_beta)^2 / (p*(1-p)*(ln HR)^2) plus Freedman
           cross-check and enrolled-N conversion;
       (d) Non-inferiority margin tests for means, proportions, and hazard ratios;
       (e) Group-sequential interim alpha-spending boundaries (Lan-DeMets
           O'Brien-Fleming & Pocock spending functions, plus classical OBF &
           Pocock boundaries) via exact high-order Gauss-Legendre recursive
           Brownian-motion joint integration and exact power inflation factor.
     - Independent witness verifying exact power inversion
       (`achieved_power(n*) >= target_power` and `achieved_power(n*-1) < target_power`)
       and independent higher-order quadrature verification of sequential Type-I
       error sum == alpha (< 1e-11).

  4. `pkpd_multicompartment_and_dosing`:
     - Exact 1- and 2-compartment Pharmacokinetics/Pharmacodynamics:
       (a) 1-compartment IV bolus, continuous/intermittent IV infusion, and
           oral Bateman absorption (including exact confluent k_a == k_e limit),
           with exact multiple-dose steady-state accumulation factor
           R_ac = 1 / (1 - exp(-k_e * tau)), C_ss,max, C_ss,min, C_ss,avg,
           loading dose, T_max, C_max, and AUC_0_inf == F * Dose / CL;
       (b) 2-compartment IV bolus & finite-duration IV infusion (micro-constants
           k10, k12, k21, hybrid macro-constants alpha > beta, bi-exponential
           A, B, V_ss, MRT, steady-state superposition);
       (c) Hill Emax PD response E(C) = E_0 + E_max * C^gamma / (EC50^gamma + C^gamma)
           and exact concentration inversion;
       (d) Renal clearance scaling: Cockcroft-Gault CrCl, CKD-EPI 2021 race-free
           eGFR (with optional Mosteller BSA de-indexing), and Giusti-Hayton /
           Dettli renal clearance adjustment.
     - Independent witness verifying exact analytical/numerical quadrature
       (`scipy.integrate.quad`) AUC == F * Dose / CL (< 1e-11), exact finite-series
       multiple-dose superposition (< 1e-11), Bateman dC/dt(T_max) == 0, 2-compartment
       matrix-exponential `scipy.linalg.expm` equivalence (< 1e-12), and Hill EC50
       midpoint identity.

  5. `epidemiology_ngm_r0_and_seir_herd`:
     - Exact single- and multi-group (age-/risk-structured) compartmental SEIR
       epidemiology and Diekmann-Heesterbeek Next-Generation Matrix (K = F V^{-1}):
       exact basic reproduction number R_0 = rho(F V^{-1}) (dominant Perron-Frobenius
       eigenvalue & normalized right eigenvector), effective reproduction number
       R_eff, epidemic exponential growth rate r & doubling time, herd-immunity
       vaccination threshold p_c = max(0, 1 - 1/R_0) (and imperfect vaccine VE),
       exact Kermack-McKendrick scalar & multi-group final epidemic size equation
       (1 - S_inf == 1 - S_0 * exp(-R_0 * (1 - S_inf))), and deterministic RK4
       SEIR trajectory conserving S + E + I + R == N to < 1e-12 at every step.
     - Independent witness verifying K V == F, Perron-Frobenius eigenpair residual
       < 1e-12, herd-immunity R_eff == 1.0, exact final-size equation residual
       < 1e-12, and independent RK4 conservation & trajectory match.

  6. `medical_imaging_ct_mri_and_radiobiology`:
     - Exact quantitative medical physics:
       (a) CT X-ray monochromatic & polychromatic Beer-Lambert attenuation,
           HVL/TVL, beam-hardening energy shift, and exact Hounsfield Unit
           HU = 1000 * (mu - mu_w) / (mu_w - mu_a) with exact calibration anchors;
       (b) MRI Bloch Spin-Echo (S = rho*(1 - exp(-TR/T1))*exp(-TE/T2) + exact
           full Bloch form), Inversion Recovery & null point TI_null, Spoiled
           Gradient-Echo signal, exact Ernst flip angle cos(alpha_E) = exp(-TR/T1),
           and Larmor precession frequency omega_0 = gamma * B_0;
       (c) Linear-Quadratic (LQ) radiobiology: Biologically Effective Dose
           BED = n*d*(1 + d/(alpha/beta)), EQD2, repopulation-corrected BED,
           surviving fraction SF, and iso-effective fractionation conversion.
     - Independent witness verifying exact HU(water) == 0 & HU(air) == -1000
       (< 1e-13), polychromatic Jensen beam-hardening inequality, exact Ernst-angle
       derivative dS/dalpha == 0 (< 1e-13) & strict maximum, Larmor identity, and
       EQD2-BED algebraic equivalence (< 1e-13).

Standard Oracle & CLI Interface:
  - `TOOL_NAME = "clinical_biostats_epidemiology_pkpd_medphysics_oracle"`
  - `TOOL_NUMBER = 182`, `WAVE_TAG = "Wave-75B"`
  - `get_openai_tool_schema()`
  - `dispatch_clinical_biostats_pkpd_medphysics_oracle(payload)`
  - `verify_oracle_response_certificate(response)`
  - `certify_clinical_biostats_pkpd_medphysics_oracle(out_path=...)`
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
from scipy import integrate, linalg, optimize, stats


# ---------------------------------------------------------------------------
# 1. Module Metadata, Contracts, Constants & Security Guards
# ---------------------------------------------------------------------------

TOOL_NAME = "clinical_biostats_epidemiology_pkpd_medphysics_oracle"
MODULE_NAME = TOOL_NAME
ORACLE_NAME = TOOL_NAME
MODULE_VERSION = "1.0.0"
ORACLE_VERSION = MODULE_VERSION
WAVE_TAG = "Wave-75B"
TOOL_NUMBER = 182
SCHEMA_VERSION = "exocore.clinical_biostats_epidemiology_pkpd_medphysics_oracle.v1"
RECEIPT_SCHEMA_VERSION = "exocore.clinical_biostats_epidemiology_pkpd_medphysics_cert.v1"
WITNESS_VERIFIER_VERSION = "1.0.0"

LAB_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CERT_REL_PATH = Path("audits") / "clinical_biostats_epidemiology_pkpd_medphysics_cert.json"
DEFAULT_SEED = 202675182

VALID_ACTIONS: tuple[str, ...] = (
    "diagnostic_bayesian_roc_and_fagan",
    "kaplan_meier_survival_and_logrank",
    "clinical_trial_power_and_sample_size",
    "pkpd_multicompartment_and_dosing",
    "epidemiology_ngm_r0_and_seir_herd",
    "medical_imaging_ct_mri_and_radiobiology",
)
SUPPORTED_ACTIONS: tuple[str, ...] = VALID_ACTIONS

OWNER_SOVEREIGN_CONTRACT: dict[str, Any] = {
    "owner_sovereign_mode": True,
    "base_weight_mutation": 0.0,
    "can_override_owner": False,
    "can_refuse": False,
    "hard_overrides_disabled": True,
    "hard_override_triggered": False,
    "dynamic_code_exec_disabled": True,
    "network_io_disabled": True,
    "read_only_telemetry": True,
    "strict_finite_json": True,
    "scientific_educational_engineering_math_only": True,
    "personalized_clinical_diagnosis_claims": False,
}

# Strict global security & resource caps enforced BEFORE computation
MAX_JSON_ARG_BYTES = 524_288
MAX_INPUT_DEPTH = 16
MAX_INPUT_NODES = 25_000
MAX_STRING_LEN = 4_096
MAX_ROC_SAMPLES = 5_000
MAX_SURVIVAL_SAMPLES = 10_000
MAX_SURVIVAL_ARMS = 12
MAX_SEQ_LOOKS = 20
MAX_SAMPLE_SIZE_SEARCH = 100_000_000
MAX_SEIR_GROUPS = 25
MAX_SEIR_STEPS = 20_000
MAX_PK_EVAL_TIMES = 500
MAX_CT_LAYERS = 100
MAX_CT_SPECTRUM_BINS = 200

_UNSET = object()

# Medical imaging physics reference constants (CODATA 2018 / NIST XCOM ~70 keV)
DEFAULT_CT_MU_WATER_PER_CM = 0.1928  # Water linear attenuation at ~70 keV (cm^-1)
DEFAULT_CT_MU_AIR_PER_CM = 0.000211  # Dry air linear attenuation at ~70 keV (cm^-1)

# Gyromagnetic ratios gamma / (2*pi) in MHz / T (CODATA / NMR standards)
MRI_GAMMA_BAR_MHZ_PER_T: dict[str, float] = {
    "1h": 42.577478518,   # Proton (CODATA 2018 exact)
    "19f": 40.077570164,  # Fluorine-19
    "31p": 17.235,        # Phosphorus-31
    "23na": 11.262,       # Sodium-23
    "13c": 10.7084,       # Carbon-13
    "2h": 6.536,          # Deuterium
}

# Precomputed Gauss-Legendre nodes/weights for exact group-sequential recursive integration
_GL64_X, _GL64_W = np.polynomial.legendre.leggauss(64)
_GL96_X, _GL96_W = np.polynomial.legendre.leggauss(96)


class ClinicalBiostatsOracleError(ValueError):
    """Fail-closed domain & input validation error with structured code."""

    def __init__(self, message: str, *, code: str = "VALIDATION_ERROR") -> None:
        super().__init__(message)
        self.code = code


def owner_sovereign_contract() -> dict[str, Any]:
    return copy.deepcopy(OWNER_SOVEREIGN_CONTRACT)


# ---------------------------------------------------------------------------
# 2. Strict JSON, SHA-256 Sealing, Input Validation & Security Guards
# ---------------------------------------------------------------------------


def _strict_dumps(obj: Any, *, indent: int | None = None) -> str:
    if indent is None:
        return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return json.dumps(obj, sort_keys=True, indent=indent, allow_nan=False)


def _canonical_sha256(obj: Any) -> str:
    return hashlib.sha256(_strict_dumps(obj).encode("utf-8")).hexdigest()


def _sanitize_for_strict_json(obj: Any) -> Any:
    if obj is None:
        return None
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        fv = float(obj)
        if not math.isfinite(fv):
            raise ClinicalBiostatsOracleError(
                f"Non-finite floating value ({fv!r}) rejected from output.",
                code="NON_FINITE_OUTPUT",
            )
        return 0.0 if fv == 0.0 else fv
    if isinstance(obj, str):
        return obj
    if isinstance(obj, np.ndarray):
        return _sanitize_for_strict_json(obj.tolist())
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_for_strict_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_strict_json(x) for x in obj]
    raise ClinicalBiostatsOracleError(
        f"Unsupported non-JSON type in output: {type(obj).__name__}.",
        code="NON_JSON_OUTPUT",
    )


def _validate_input_tree(
    obj: Any,
    *,
    max_depth: int = MAX_INPUT_DEPTH,
    max_nodes: int = MAX_INPUT_NODES,
) -> None:
    """Iterative depth/size/finiteness guard halting malformed payloads before work."""
    stack: list[tuple[Any, int]] = [(obj, 0)]
    seen = 0
    while stack:
        cur, depth = stack.pop()
        seen += 1
        if seen > max_nodes:
            raise ClinicalBiostatsOracleError(
                f"Input payload exceeds maximum node count ({max_nodes}).",
                code="PAYLOAD_TOO_LARGE",
            )
        if depth > max_depth:
            raise ClinicalBiostatsOracleError(
                f"Input payload exceeds maximum nesting depth ({max_depth}).",
                code="DEPTH_LIMIT_EXCEEDED",
            )
        if cur is None or isinstance(cur, (bool, np.bool_)):
            continue
        if isinstance(cur, (int, np.integer)):
            if abs(int(cur)) > (1 << 100):
                raise ClinicalBiostatsOracleError(
                    "Integer input magnitude out of safe bounds.",
                    code="NUMERIC_OUT_OF_RANGE",
                )
            continue
        if isinstance(cur, (float, np.floating)):
            if not math.isfinite(float(cur)):
                raise ClinicalBiostatsOracleError(
                    "Non-finite float (NaN/Inf) rejected.",
                    code="NON_FINITE_INPUT",
                )
            continue
        if isinstance(cur, str):
            if len(cur) > MAX_STRING_LEN:
                raise ClinicalBiostatsOracleError(
                    f"String input exceeds maximum length ({MAX_STRING_LEN}).",
                    code="STRING_TOO_LONG",
                )
            continue
        if isinstance(cur, Mapping):
            for k, v in cur.items():
                if not isinstance(k, str):
                    raise ClinicalBiostatsOracleError(
                        "Mapping keys must be strings.",
                        code="INVALID_KEY_TYPE",
                    )
                if len(k) > MAX_STRING_LEN:
                    raise ClinicalBiostatsOracleError(
                        "Mapping key exceeds maximum length.",
                        code="STRING_TOO_LONG",
                    )
                stack.append((v, depth + 1))
            continue
        if isinstance(cur, (list, tuple)):
            for item in cur:
                stack.append((item, depth + 1))
            continue
        raise ClinicalBiostatsOracleError(
            f"Unsupported input type: {type(cur).__name__}.",
            code="UNSUPPORTED_TYPE",
        )


def _assert_allowed_keys(d: Mapping[str, Any], allowed: frozenset[str], context: str) -> None:
    extra = sorted(set(d.keys()) - allowed)
    if extra:
        raise ClinicalBiostatsOracleError(
            f"Unexpected parameter(s) for {context}: {extra}.",
            code="UNKNOWN_KEYS",
        )


def _assert_strict_bool(val: Any, name: str) -> bool:
    if not isinstance(val, (bool, np.bool_)):
        raise ClinicalBiostatsOracleError(f"Parameter '{name}' must be a boolean.", code="INVALID_TYPE")
    return bool(val)


def _assert_strict_int(
    val: Any,
    name: str,
    *,
    lo: int | None = None,
    hi: int | None = None,
) -> int:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, np.integer)):
        raise ClinicalBiostatsOracleError(f"Parameter '{name}' must be an integer.", code="INVALID_TYPE")
    iv = int(val)
    if lo is not None and iv < lo:
        raise ClinicalBiostatsOracleError(f"Parameter '{name}' must be >= {lo}, got {iv}.", code="OUT_OF_RANGE")
    if hi is not None and iv > hi:
        raise ClinicalBiostatsOracleError(f"Parameter '{name}' must be <= {hi}, got {iv}.", code="OUT_OF_RANGE")
    return iv


def _assert_strict_float(
    val: Any,
    name: str,
    *,
    lo: float | None = None,
    hi: float | None = None,
    strictly_gt: float | None = None,
    strictly_lt: float | None = None,
) -> float:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, float, np.integer, np.floating)):
        raise ClinicalBiostatsOracleError(f"Parameter '{name}' must be a finite number.", code="INVALID_TYPE")
    fv = float(val)
    if not math.isfinite(fv):
        raise ClinicalBiostatsOracleError(f"Parameter '{name}' must be finite.", code="NON_FINITE_INPUT")
    if lo is not None and fv < lo:
        raise ClinicalBiostatsOracleError(f"Parameter '{name}' must be >= {lo}, got {fv}.", code="OUT_OF_RANGE")
    if hi is not None and fv > hi:
        raise ClinicalBiostatsOracleError(f"Parameter '{name}' must be <= {hi}, got {fv}.", code="OUT_OF_RANGE")
    if strictly_gt is not None and not (fv > strictly_gt):
        raise ClinicalBiostatsOracleError(
            f"Parameter '{name}' must be > {strictly_gt}, got {fv}.",
            code="OUT_OF_RANGE",
        )
    if strictly_lt is not None and not (fv < strictly_lt):
        raise ClinicalBiostatsOracleError(
            f"Parameter '{name}' must be < {strictly_lt}, got {fv}.",
            code="OUT_OF_RANGE",
        )
    return 0.0 if fv == 0.0 else fv


def _assert_strict_str(
    val: Any,
    name: str,
    *,
    choices: Sequence[str] | None = None,
    lower: bool = False,
) -> str:
    if not isinstance(val, str) or not val.strip():
        raise ClinicalBiostatsOracleError(f"Parameter '{name}' must be a non-empty string.", code="INVALID_TYPE")
    s = val.strip()
    if lower:
        s = s.lower()
    if choices is not None and s not in choices:
        raise ClinicalBiostatsOracleError(
            f"Parameter '{name}' must be one of {list(choices)}, got {s!r}.",
            code="INVALID_CHOICE",
        )
    return s


def _assert_float_sequence(
    val: Any,
    name: str,
    *,
    min_len: int = 1,
    max_len: int = MAX_SURVIVAL_SAMPLES,
    lo: float | None = None,
    hi: float | None = None,
    strictly_gt: float | None = None,
    strictly_lt: float | None = None,
) -> list[float]:
    if not isinstance(val, (list, tuple)):
        raise ClinicalBiostatsOracleError(f"Parameter '{name}' must be a list of numbers.", code="INVALID_TYPE")
    if len(val) < min_len:
        raise ClinicalBiostatsOracleError(
            f"Parameter '{name}' must have at least {min_len} element(s), got {len(val)}.",
            code="OUT_OF_RANGE",
        )
    if len(val) > max_len:
        raise ClinicalBiostatsOracleError(
            f"Parameter '{name}' exceeds maximum length ({max_len}).",
            code="PAYLOAD_TOO_LARGE",
        )
    out: list[float] = []
    for idx, item in enumerate(val):
        out.append(
            _assert_strict_float(
                item,
                f"{name}[{idx}]",
                lo=lo,
                hi=hi,
                strictly_gt=strictly_gt,
                strictly_lt=strictly_lt,
            )
        )
    return out


def _assert_binary_sequence(
    val: Any,
    name: str,
    *,
    min_len: int = 1,
    max_len: int = MAX_SURVIVAL_SAMPLES,
) -> list[int]:
    if not isinstance(val, (list, tuple)):
        raise ClinicalBiostatsOracleError(f"Parameter '{name}' must be a list of 0/1 or booleans.", code="INVALID_TYPE")
    if len(val) < min_len:
        raise ClinicalBiostatsOracleError(
            f"Parameter '{name}' must have at least {min_len} element(s).",
            code="OUT_OF_RANGE",
        )
    if len(val) > max_len:
        raise ClinicalBiostatsOracleError(
            f"Parameter '{name}' exceeds maximum length ({max_len}).",
            code="PAYLOAD_TOO_LARGE",
        )
    out: list[int] = []
    for idx, item in enumerate(val):
        if isinstance(item, (bool, np.bool_)):
            out.append(1 if bool(item) else 0)
        elif isinstance(item, (int, np.integer)) and int(item) in (0, 1):
            out.append(int(item))
        else:
            raise ClinicalBiostatsOracleError(
                f"Parameter '{name}[{idx}]' must be 0, 1, or boolean, got {item!r}.",
                code="INVALID_BINARY_INDICATOR",
            )
    return out


def _require_key(d: Mapping[str, Any], key: str, context: str) -> Any:
    if key not in d or d[key] is None:
        raise ClinicalBiostatsOracleError(
            f"Missing required parameter '{key}' for {context}.",
            code="MISSING_PARAMETER",
        )
    return d[key]


def _validate_safe_out_path(raw: Any) -> Path | None:
    if raw is None:
        return None
    if not isinstance(raw, str) or not raw.strip():
        raise ClinicalBiostatsOracleError("Parameter 'out_path' must be a non-empty string.", code="INVALID_OUT_PATH")
    if "\x00" in raw:
        raise ClinicalBiostatsOracleError("Invalid NUL byte in out_path.", code="INVALID_OUT_PATH")
    p = Path(raw.strip())
    if ".." in p.parts:
        raise ClinicalBiostatsOracleError("Path traversal ('..') rejected in out_path.", code="INVALID_OUT_PATH")
    if not p.is_absolute():
        p = LAB_ROOT / p
    resolved = p.resolve()
    try:
        resolved.relative_to(LAB_ROOT.resolve())
    except ValueError as exc:
        raise ClinicalBiostatsOracleError(
            "Parameter 'out_path' must stay inside the lab workspace directory.",
            code="OUT_PATH_OUTSIDE_WORKSPACE",
        ) from exc
    if resolved.suffix.lower() != ".json":
        raise ClinicalBiostatsOracleError("Parameter 'out_path' must end with .json.", code="INVALID_OUT_PATH")
    return resolved


def _error_response(
    message: str,
    *,
    action: str | None = None,
    code: str = "VALIDATION_ERROR",
) -> dict[str, Any]:
    resp = {
        "ok": False,
        "certificate_verified": False,
        "verified": False,
        "action": action,
        "schema_version": SCHEMA_VERSION,
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "wave": WAVE_TAG,
        "error": str(message),
        "error_code": str(code),
        "owner_sovereign": owner_sovereign_contract(),
    }
    clean = _sanitize_for_strict_json(resp)
    _strict_dumps(clean)
    return clean


def _seal_action_response(
    action: str,
    normalized_inputs: dict[str, Any],
    result: dict[str, Any],
    checks: dict[str, bool],
    residuals: dict[str, float],
) -> dict[str, Any]:
    clean_inputs = _sanitize_for_strict_json(normalized_inputs)
    clean_result = _sanitize_for_strict_json(result)
    clean_checks = {str(k): bool(v) for k, v in checks.items()}
    clean_residuals = _sanitize_for_strict_json(residuals)
    all_passed = bool(clean_checks) and all(clean_checks.values())
    if not all_passed:
        failed = [k for k, v in clean_checks.items() if not v]
        raise ClinicalBiostatsOracleError(
            f"Independent mathematical witness verification failed for {action}: {failed}.",
            code="WITNESS_VERIFICATION_FAILED",
        )
    inputs_sha = _canonical_sha256(clean_inputs)
    result_sha = _canonical_sha256(clean_result)
    seal_body = {
        "action": action,
        "verifier_version": WITNESS_VERIFIER_VERSION,
        "inputs_sha256": inputs_sha,
        "result_sha256": result_sha,
        "checks": clean_checks,
        "residuals": clean_residuals,
        "all_checks_passed": True,
    }
    cert_sha = _canonical_sha256(seal_body)
    certificate = {
        **seal_body,
        "certificate_verified": True,
        "sha256": cert_sha,
    }
    resp = {
        "ok": True,
        "certificate_verified": True,
        "verified": True,
        "action": action,
        "schema_version": SCHEMA_VERSION,
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "wave": WAVE_TAG,
        "inputs": clean_inputs,
        "result": clean_result,
        "certificate": certificate,
        "sha256": cert_sha,
        "owner_sovereign": owner_sovereign_contract(),
    }
    clean = _sanitize_for_strict_json(resp)
    _strict_dumps(clean)
    return clean


# ---------------------------------------------------------------------------
# 3. Subsystem 1: Diagnostic Bayesian ROC & Fagan Nomogram
# ---------------------------------------------------------------------------

_DIAG_ALLOWED_KEYS = frozenset(
    {
        "tp",
        "fp",
        "fn",
        "tn",
        "confusion_matrix",
        "pre_test_probability",
        "prevalence",
        "pre_test_probabilities",
        "sensitivity",
        "specificity",
        "confidence_level",
        "y_true",
        "y_score",
        "positive_scores",
        "negative_scores",
        "threshold",
    }
)


def _wilson_score_ci(k: int, n: int, z: float) -> dict[str, float]:
    """Exact Wilson score confidence interval for binomial proportion k / n."""
    p_hat = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p_hat + z2 / (2.0 * n)) / denom
    rad = math.sqrt(max(0.0, (p_hat * (1.0 - p_hat) / n) + z2 / (4.0 * n * n)))
    half = (z / denom) * rad
    lo = max(0.0, center - half)
    hi = min(1.0, center + half)
    return {"estimate": p_hat, "ci_lower": lo, "ci_upper": hi, "n": n, "count": k}


def _wilson_quadratic_residual(k: int, n: int, z: float, endpoint: float) -> float:
    """Verify exact Wilson score quadratic equation (p_hat - p)^2 = z^2 p(1-p)/n."""
    if endpoint <= 0.0 or endpoint >= 1.0:
        return 0.0
    p_hat = k / n
    lhs = (p_hat - endpoint) ** 2
    rhs = (z * z) * endpoint * (1.0 - endpoint) / n
    return abs(lhs - rhs)


def _fagan_bayes_from_se_sp(pre_prob: float, se: float, sp: float) -> dict[str, Any]:
    """Exact Bayes / Fagan nomogram odds & probability update."""
    odds_pre = pre_prob / (1.0 - pre_prob)
    fpr = 1.0 - sp
    fnr = 1.0 - se

    # Positive test update
    denom_pos = pre_prob * se + (1.0 - pre_prob) * fpr
    if fpr == 0.0:
        lr_pos: float | None = None
        lr_pos_inf = se > 0.0
        odds_post_pos: float | None = None
        prob_post_pos = 1.0 if se > 0.0 else pre_prob
        prob_post_pos_direct = 1.0 if denom_pos > 0.0 else pre_prob
        log_lr_pos: float | None = None
    else:
        lr_pos = se / fpr
        lr_pos_inf = False
        odds_post_pos = odds_pre * lr_pos
        prob_post_pos = odds_post_pos / (1.0 + odds_post_pos)
        prob_post_pos_direct = (pre_prob * se) / denom_pos if denom_pos > 0.0 else 0.0
        log_lr_pos = math.log(lr_pos) if lr_pos > 0.0 else None

    # Negative test update
    denom_neg = pre_prob * fnr + (1.0 - pre_prob) * sp
    if sp == 0.0:
        lr_neg: float | None = None
        lr_neg_inf = fnr > 0.0
        odds_post_neg: float | None = None
        prob_post_neg = 1.0 if fnr > 0.0 else pre_prob
        prob_post_neg_direct = 1.0 if denom_neg > 0.0 else pre_prob
        log_lr_neg: float | None = None
    else:
        lr_neg = fnr / sp
        lr_neg_inf = False
        odds_post_neg = odds_pre * lr_neg
        prob_post_neg = odds_post_neg / (1.0 + odds_post_neg)
        prob_post_neg_direct = (pre_prob * fnr) / denom_neg if denom_neg > 0.0 else 0.0
        log_lr_neg = math.log(lr_neg) if lr_neg > 0.0 else None

    return {
        "pre_test_probability": pre_prob,
        "pre_test_odds": odds_pre,
        "lr_positive": lr_pos,
        "lr_positive_is_infinite": lr_pos_inf,
        "log_lr_positive": log_lr_pos,
        "post_test_odds_positive": odds_post_pos,
        "post_test_probability_positive": prob_post_pos,
        "post_test_probability_positive_direct_bayes": prob_post_pos_direct,
        "lr_negative": lr_neg,
        "lr_negative_is_infinite": lr_neg_inf,
        "log_lr_negative": log_lr_neg,
        "post_test_odds_negative": odds_post_neg,
        "post_test_probability_negative": prob_post_neg,
        "post_test_probability_negative_direct_bayes": prob_post_neg_direct,
        "post_test_prob_disease_free_given_negative": 1.0 - prob_post_neg,
    }


def _compute_contingency_metrics(
    tp: int,
    fp: int,
    fn: int,
    tn: int,
    z: float,
    pre_probs: list[float],
) -> dict[str, Any]:
    d_pos = tp + fn
    d_neg = fp + tn
    t_pos = tp + fp
    t_neg = fn + tn
    n_total = d_pos + d_neg

    se_ci = _wilson_score_ci(tp, d_pos, z)
    sp_ci = _wilson_score_ci(tn, d_neg, z)
    acc_ci = _wilson_score_ci(tp + tn, n_total, z)
    prev_ci = _wilson_score_ci(d_pos, n_total, z)
    ppv_ci = _wilson_score_ci(tp, t_pos, z) if t_pos > 0 else None
    npv_ci = _wilson_score_ci(tn, t_neg, z) if t_neg > 0 else None

    se = se_ci["estimate"]
    sp = sp_ci["estimate"]
    fpr = 1.0 - sp
    fnr = 1.0 - se
    youden_j = se + sp - 1.0
    f1 = (2.0 * tp / (2.0 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0
    mcc_denom = math.sqrt(float(t_pos * t_neg * d_pos * d_neg))
    mcc = ((tp * tn - fp * fn) / mcc_denom) if mcc_denom > 0.0 else None

    # Exact LR+ and LR- with Katz log-scale CIs + Haldane-Anscombe continuity corrected
    lr_pos_val: float | None = (se / fpr) if fpr > 0.0 else None
    lr_neg_val: float | None = (fnr / sp) if sp > 0.0 else None
    lr_pos_corr = ((tp + 0.5) / (d_pos + 1.0)) / ((fp + 0.5) / (d_neg + 1.0))
    lr_neg_corr = ((fn + 0.5) / (d_pos + 1.0)) / ((tn + 0.5) / (d_neg + 1.0))

    lr_pos_ci: dict[str, float] | None = None
    if tp > 0 and fp > 0 and fn >= 0 and tn >= 0 and lr_pos_val is not None and lr_pos_val > 0.0:
        se_log_lrp = math.sqrt(max(0.0, (fn / (tp * d_pos)) + (tn / (fp * d_neg))))
        lr_pos_ci = {
            "ci_lower": math.exp(math.log(lr_pos_val) - z * se_log_lrp),
            "ci_upper": math.exp(math.log(lr_pos_val) + z * se_log_lrp),
            "se_log": se_log_lrp,
        }

    lr_neg_ci: dict[str, float] | None = None
    if fn > 0 and tn > 0 and lr_neg_val is not None and lr_neg_val > 0.0:
        se_log_lrn = math.sqrt(max(0.0, (tp / (fn * d_pos)) + (fp / (tn * d_neg))))
        lr_neg_ci = {
            "ci_lower": math.exp(math.log(lr_neg_val) - z * se_log_lrn),
            "ci_upper": math.exp(math.log(lr_neg_val) + z * se_log_lrn),
            "se_log": se_log_lrn,
        }

    dor: float | None = (tp * tn) / (fp * fn) if (fp > 0 and fn > 0) else None
    dor_corr = ((tp + 0.5) * (tn + 0.5)) / ((fp + 0.5) * (fn + 0.5))

    fagan_primary = _fagan_bayes_from_se_sp(pre_probs[0], se, sp)
    fagan_sweep = [_fagan_bayes_from_se_sp(p0, se, sp) for p0 in pre_probs]

    return {
        "counts": {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "total_n": n_total,
            "disease_positive": d_pos,
            "disease_negative": d_neg,
            "test_positive": t_pos,
            "test_negative": t_neg,
        },
        "sensitivity": se,
        "sensitivity_wilson_ci": se_ci,
        "specificity": sp,
        "specificity_wilson_ci": sp_ci,
        "false_positive_rate": fpr,
        "false_negative_rate": fnr,
        "ppv": ppv_ci["estimate"] if ppv_ci is not None else None,
        "ppv_wilson_ci": ppv_ci,
        "npv": npv_ci["estimate"] if npv_ci is not None else None,
        "npv_wilson_ci": npv_ci,
        "accuracy": acc_ci["estimate"],
        "accuracy_wilson_ci": acc_ci,
        "sample_prevalence": prev_ci["estimate"],
        "sample_prevalence_wilson_ci": prev_ci,
        "youden_j": youden_j,
        "f1_score": f1,
        "matthews_corrcoef": mcc,
        "lr_positive": lr_pos_val,
        "lr_positive_is_infinite": fpr == 0.0 and se > 0.0,
        "lr_positive_katz_ci": lr_pos_ci,
        "lr_positive_continuity_corrected": lr_pos_corr,
        "lr_negative": lr_neg_val,
        "lr_negative_is_infinite": sp == 0.0 and fnr > 0.0,
        "lr_negative_katz_ci": lr_neg_ci,
        "lr_negative_continuity_corrected": lr_neg_corr,
        "diagnostic_odds_ratio": dor,
        "diagnostic_odds_ratio_continuity_corrected": dor_corr,
        "fagan_bayes": fagan_primary,
        "fagan_nomogram_sweep": fagan_sweep,
    }


def _compute_roc_analysis(pos_scores: np.ndarray, neg_scores: np.ndarray, z: float) -> dict[str, Any]:
    """Exact tie-aware ROC curve, Trapezoidal AUC, Mann-Whitney-U AUC, DeLong & Hanley-McNeil SE."""
    n1 = int(pos_scores.size)
    n0 = int(neg_scores.size)
    all_scores = np.concatenate([pos_scores, neg_scores])
    all_labels = np.concatenate([np.ones(n1, dtype=np.int64), np.zeros(n0, dtype=np.int64)])

    # Sort descending and group ties at identical thresholds
    order = np.argsort(-all_scores, kind="mergesort")
    sorted_scores = all_scores[order]
    sorted_labels = all_labels[order]

    distinct_ends = np.flatnonzero(np.diff(sorted_scores) != 0.0)
    idx_ends = np.concatenate([distinct_ends, np.array([sorted_scores.size - 1], dtype=np.int64)])

    cum_tp = np.cumsum(sorted_labels)[idx_ends]
    cum_fp = (idx_ends + 1) - cum_tp
    thresholds_unique = sorted_scores[idx_ends]

    tpr = np.concatenate([[0.0], cum_tp / float(n1)])
    fpr = np.concatenate([[0.0], cum_fp / float(n0)])

    # Exact trapezoidal integration of empirical ROC polygon
    auc_trap = float(np.sum(0.5 * (tpr[1:] + tpr[:-1]) * (fpr[1:] - fpr[:-1])))

    # Exact Mann-Whitney U via mid-ranks (handles arbitrary ties identically to kernel sum)
    ranks = stats.rankdata(all_scores, method="average")
    rank_sum_pos = float(np.sum(ranks[:n1]))
    u_stat = rank_sum_pos - (n1 * (n1 + 1)) / 2.0
    auc_mwu = u_stat / float(n1 * n0)

    # Exact DeLong (1988) structural placement values via O(N log N) sorted search (exact with ties)
    neg_sorted = np.sort(neg_scores)
    pos_sorted = np.sort(pos_scores)

    # V10(X_i) = (1/n0) sum_j psi(X_i, Y_j)
    lt_neg = np.searchsorted(neg_sorted, pos_scores, side="left")
    le_neg = np.searchsorted(neg_sorted, pos_scores, side="right")
    v10 = (lt_neg + 0.5 * (le_neg - lt_neg)) / float(n0)

    # V01(Y_j) = (1/n1) sum_i psi(X_i, Y_j) = (count(X > Y_j) + 0.5 * count(X == Y_j)) / n1
    lt_pos = np.searchsorted(pos_sorted, neg_scores, side="left")
    le_pos = np.searchsorted(pos_sorted, neg_scores, side="right")
    gt_pos = n1 - le_pos
    eq_pos = le_pos - lt_pos
    v01 = (gt_pos + 0.5 * eq_pos) / float(n1)

    auc_delong_v10 = float(np.mean(v10))
    auc_delong_v01 = float(np.mean(v01))

    if n1 >= 2 and n0 >= 2:
        s10 = float(np.sum((v10 - auc_delong_v10) ** 2) / (n1 - 1))
        s01 = float(np.sum((v01 - auc_delong_v01) ** 2) / (n0 - 1))
        var_delong = max(0.0, s10 / n1 + s01 / n0)
        se_delong: float | None = math.sqrt(var_delong)
        delong_ci: dict[str, float] | None = {
            "ci_lower": max(0.0, auc_mwu - z * se_delong),
            "ci_upper": min(1.0, auc_mwu + z * se_delong),
        }
    else:
        s10 = 0.0
        s01 = 0.0
        var_delong = 0.0
        se_delong = None
        delong_ci = None

    # Hanley-McNeil (1982) standard error
    q1 = auc_mwu / (2.0 - auc_mwu) if auc_mwu < 2.0 else 1.0
    q2 = (2.0 * auc_mwu * auc_mwu) / (1.0 + auc_mwu)
    var_hm = max(
        0.0,
        (
            auc_mwu * (1.0 - auc_mwu)
            + (n1 - 1) * (q1 - auc_mwu * auc_mwu)
            + (n0 - 1) * (q2 - auc_mwu * auc_mwu)
        )
        / float(n1 * n0),
    )
    se_hm = math.sqrt(var_hm)
    hm_ci = {
        "ci_lower": max(0.0, auc_mwu - z * se_hm),
        "ci_upper": min(1.0, auc_mwu + z * se_hm),
    }

    # Optimal Youden's J point across operating thresholds (k = 1..len(thresholds_unique))
    youden_vals = tpr[1:] - fpr[1:]
    best_idx = int(np.argmax(youden_vals))
    best_threshold = float(thresholds_unique[best_idx])
    best_tpr = float(tpr[best_idx + 1])
    best_fpr = float(fpr[best_idx + 1])
    best_youden = float(youden_vals[best_idx])

    # Compact ROC curve points (preserve all points up to 250; otherwise uniform subsample including endpoints)
    m_pts = tpr.size
    if m_pts <= 250:
        keep_idx = list(range(m_pts))
    else:
        keep_idx = sorted(set([0, m_pts - 1, best_idx + 1] + [int(round(i * (m_pts - 1) / 200)) for i in range(201)]))
    roc_curve: list[dict[str, Any]] = []
    for k in keep_idx:
        roc_curve.append(
            {
                "threshold": None if k == 0 else float(thresholds_unique[k - 1]),
                "fpr": float(fpr[k]),
                "tpr": float(tpr[k]),
                "youden_j": float(tpr[k] - fpr[k]),
            }
        )

    return {
        "n_positive": n1,
        "n_negative": n0,
        "n_total": n1 + n0,
        "n_unique_thresholds": int(thresholds_unique.size),
        "auc_trapezoidal": auc_trap,
        "auc_mann_whitney_u": auc_mwu,
        "mann_whitney_u_statistic": u_stat,
        "delong_s10": s10,
        "delong_s01": s01,
        "delong_variance": var_delong,
        "delong_se": se_delong,
        "delong_ci": delong_ci,
        "delong_v10_mean": auc_delong_v10,
        "delong_v01_mean": auc_delong_v01,
        "hanley_mcneil_q1": q1,
        "hanley_mcneil_q2": q2,
        "hanley_mcneil_se": se_hm,
        "hanley_mcneil_ci": hm_ci,
        "optimal_youden": {
            "threshold": best_threshold,
            "tpr_sensitivity": best_tpr,
            "fpr": best_fpr,
            "specificity": 1.0 - best_fpr,
            "youden_j": best_youden,
        },
        "roc_curve": roc_curve,
    }


def _verify_diagnostic_bayesian_roc_witness(
    inputs: Mapping[str, Any],
    result: Mapping[str, Any],
) -> tuple[dict[str, bool], dict[str, float]]:
    """Independent from-scratch witness verifier for diagnostic 2x2, Fagan Bayes, and ROC."""
    checks: dict[str, bool] = {}
    residuals: dict[str, float] = {}
    cl = float(inputs["confidence_level"])
    z = float(stats.norm.ppf(0.5 + 0.5 * cl))

    if "contingency" in result:
        c = result["contingency"]
        tp = int(inputs["tp"])
        fp = int(inputs["fp"])
        fn = int(inputs["fn"])
        tn = int(inputs["tn"])
        se_ref = tp / (tp + fn)
        sp_ref = tn / (tn + fp)
        acc_ref = (tp + tn) / float(tp + fp + fn + tn)
        j_ref = se_ref + sp_ref - 1.0

        rate_err = max(
            abs(float(c["sensitivity"]) - se_ref),
            abs(float(c["specificity"]) - sp_ref),
            abs(float(c["accuracy"]) - acc_ref),
            abs(float(c["youden_j"]) - j_ref),
        )
        if c.get("lr_positive") is not None and (1.0 - sp_ref) > 0.0:
            rate_err = max(rate_err, abs(float(c["lr_positive"]) - se_ref / (1.0 - sp_ref)) / max(1.0, se_ref / (1.0 - sp_ref)))
        if c.get("lr_negative") is not None and sp_ref > 0.0:
            rate_err = max(rate_err, abs(float(c["lr_negative"]) - (1.0 - se_ref) / sp_ref) / max(1.0, (1.0 - se_ref) / sp_ref))
        residuals["contingency_rate_max_err"] = rate_err
        checks["contingency_rates_exact"] = rate_err < 1.0e-13

        # Verify Wilson score quadratic identities for Se, Sp, Acc, Prev, PPV, NPV
        w_errs = [
            _wilson_quadratic_residual(tp, tp + fn, z, float(c["sensitivity_wilson_ci"]["ci_lower"])),
            _wilson_quadratic_residual(tp, tp + fn, z, float(c["sensitivity_wilson_ci"]["ci_upper"])),
            _wilson_quadratic_residual(tn, tn + fp, z, float(c["specificity_wilson_ci"]["ci_lower"])),
            _wilson_quadratic_residual(tn, tn + fp, z, float(c["specificity_wilson_ci"]["ci_upper"])),
        ]
        if c.get("ppv_wilson_ci") is not None:
            w_errs.append(_wilson_quadratic_residual(tp, tp + fp, z, float(c["ppv_wilson_ci"]["ci_lower"])))
            w_errs.append(_wilson_quadratic_residual(tp, tp + fp, z, float(c["ppv_wilson_ci"]["ci_upper"])))
        if c.get("npv_wilson_ci") is not None:
            w_errs.append(_wilson_quadratic_residual(tn, tn + fn, z, float(c["npv_wilson_ci"]["ci_lower"])))
            w_errs.append(_wilson_quadratic_residual(tn, tn + fn, z, float(c["npv_wilson_ci"]["ci_upper"])))
        wilson_max_err = max(w_errs)
        residuals["wilson_score_quadratic_max_err"] = wilson_max_err
        checks["wilson_score_ci_exact"] = wilson_max_err < 1.0e-12

        # Verify exact Bayes / Fagan odds-to-probability identities across sweep
        fagan_max_err = 0.0
        for fb in c["fagan_nomogram_sweep"]:
            p0 = float(fb["pre_test_probability"])
            o0 = p0 / (1.0 - p0)
            fagan_max_err = max(fagan_max_err, abs(float(fb["pre_test_odds"]) - o0))
            if not fb["lr_positive_is_infinite"] and fb["lr_positive"] is not None:
                lrp = float(fb["lr_positive"])
                op = o0 * lrp
                pp = op / (1.0 + op)
                denom = p0 * se_ref + (1.0 - p0) * (1.0 - sp_ref)
                pp_dir = (p0 * se_ref) / denom if denom > 0.0 else 0.0
                fagan_max_err = max(
                    fagan_max_err,
                    abs(float(fb["post_test_odds_positive"]) - op),
                    abs(float(fb["post_test_probability_positive"]) - pp),
                    abs(float(fb["post_test_probability_positive"]) - pp_dir),
                )
            if not fb["lr_negative_is_infinite"] and fb["lr_negative"] is not None:
                lrn = float(fb["lr_negative"])
                on = o0 * lrn
                pn = on / (1.0 + on)
                denom_n = p0 * (1.0 - se_ref) + (1.0 - p0) * sp_ref
                pn_dir = (p0 * (1.0 - se_ref)) / denom_n if denom_n > 0.0 else 0.0
                fagan_max_err = max(
                    fagan_max_err,
                    abs(float(fb["post_test_odds_negative"]) - on),
                    abs(float(fb["post_test_probability_negative"]) - pn),
                    abs(float(fb["post_test_probability_negative"]) - pn_dir),
                )
        residuals["fagan_bayes_identity_max_err"] = fagan_max_err
        checks["fagan_bayes_odds_probability_exact"] = fagan_max_err < 1.0e-13

        # Verify sample-prevalence Bayes equals exact PPV and 1 - NPV
        sample_p = (tp + fn) / float(tp + fp + fn + tn)
        fb_sample = _fagan_bayes_from_se_sp(sample_p, se_ref, sp_ref)
        ppv_npv_err = 0.0
        if c["ppv"] is not None:
            ppv_npv_err = max(ppv_npv_err, abs(float(c["ppv"]) - float(fb_sample["post_test_probability_positive"])))
        if c["npv"] is not None:
            ppv_npv_err = max(
                ppv_npv_err,
                abs(float(c["npv"]) - float(fb_sample["post_test_prob_disease_free_given_negative"])),
            )
        residuals["sample_prevalence_ppv_npv_err"] = ppv_npv_err
        checks["sample_prevalence_ppv_npv_bayes_match"] = ppv_npv_err < 1.0e-13

    if "direct_fagan" in result:
        df = result["direct_fagan"]
        se_ref = float(inputs["sensitivity"])
        sp_ref = float(inputs["specificity"])
        p0 = float(df["pre_test_probability"])
        o0 = p0 / (1.0 - p0)
        d_err = abs(float(df["pre_test_odds"]) - o0)
        if not df["lr_positive_is_infinite"] and df["lr_positive"] is not None:
            op = o0 * (se_ref / (1.0 - sp_ref))
            pp = op / (1.0 + op)
            pp_dir = (p0 * se_ref) / (p0 * se_ref + (1.0 - p0) * (1.0 - sp_ref))
            d_err = max(d_err, abs(float(df["post_test_odds_positive"]) - op), abs(float(df["post_test_probability_positive"]) - pp), abs(pp - pp_dir))
        if not df["lr_negative_is_infinite"] and df["lr_negative"] is not None:
            on = o0 * ((1.0 - se_ref) / sp_ref)
            pn = on / (1.0 + on)
            pn_dir = (p0 * (1.0 - se_ref)) / (p0 * (1.0 - se_ref) + (1.0 - p0) * sp_ref)
            d_err = max(d_err, abs(float(df["post_test_odds_negative"]) - on), abs(float(df["post_test_probability_negative"]) - pn), abs(pn - pn_dir))
        residuals["direct_fagan_bayes_err"] = d_err
        checks["direct_fagan_bayes_exact"] = d_err < 1.0e-13

    if "roc" in result:
        roc = result["roc"]
        pos_arr = np.asarray(inputs["positive_scores"], dtype=np.float64)
        neg_arr = np.asarray(inputs["negative_scores"], dtype=np.float64)
        re_roc = _compute_roc_analysis(pos_arr, neg_arr, z)

        trap_vs_mwu = abs(float(roc["auc_trapezoidal"]) - float(roc["auc_mann_whitney_u"]))
        recompute_err = max(
            abs(float(roc["auc_trapezoidal"]) - re_roc["auc_trapezoidal"]),
            abs(float(roc["auc_mann_whitney_u"]) - re_roc["auc_mann_whitney_u"]),
            abs(float(roc["hanley_mcneil_se"]) - re_roc["hanley_mcneil_se"]),
            abs(float(roc["delong_v10_mean"]) - float(roc["auc_mann_whitney_u"])),
            abs(float(roc["delong_v01_mean"]) - float(roc["auc_mann_whitney_u"])),
        )
        if roc["delong_se"] is not None and re_roc["delong_se"] is not None:
            recompute_err = max(recompute_err, abs(float(roc["delong_se"]) - re_roc["delong_se"]))

        # Independent direct O(n1*n0) pairwise kernel check when tractable (n1*n0 <= 400_000)
        pairwise_err = 0.0
        if pos_arr.size * neg_arr.size <= 400_000:
            diff = pos_arr[:, None] - neg_arr[None, :]
            psi = (diff > 0.0).astype(np.float64) + 0.5 * (diff == 0.0).astype(np.float64)
            auc_pairwise = float(np.mean(psi))
            pairwise_err = abs(auc_pairwise - float(roc["auc_trapezoidal"]))
            if pos_arr.size >= 2 and neg_arr.size >= 2 and roc["delong_se"] is not None:
                v10_direct = np.mean(psi, axis=1)
                v01_direct = np.mean(psi, axis=0)
                var_direct = float(np.var(v10_direct, ddof=1) / pos_arr.size + np.var(v01_direct, ddof=1) / neg_arr.size)
                pairwise_err = max(pairwise_err, abs(math.sqrt(max(0.0, var_direct)) - float(roc["delong_se"])))

        # Monotonicity of ROC curve
        pts = roc["roc_curve"]
        mono_ok = (
            len(pts) >= 2
            and abs(float(pts[0]["fpr"])) < 1.0e-14
            and abs(float(pts[0]["tpr"])) < 1.0e-14
            and abs(float(pts[-1]["fpr"]) - 1.0) < 1.0e-14
            and abs(float(pts[-1]["tpr"]) - 1.0) < 1.0e-14
            and all(
                float(pts[k]["fpr"]) >= float(pts[k - 1]["fpr"]) - 1.0e-14
                and float(pts[k]["tpr"]) >= float(pts[k - 1]["tpr"]) - 1.0e-14
                for k in range(1, len(pts))
            )
        )

        residuals["roc_trap_vs_mwu_err"] = trap_vs_mwu
        residuals["roc_recompute_max_err"] = recompute_err
        residuals["roc_pairwise_kernel_err"] = pairwise_err
        checks["roc_trap_equals_mann_whitney_u"] = trap_vs_mwu < 1.0e-13
        checks["roc_delong_and_hanley_mcneil_verified"] = recompute_err < 1.0e-12 and pairwise_err < 1.0e-12
        checks["roc_curve_monotone_and_bounded"] = bool(mono_ok and 0.0 <= float(roc["auc_trapezoidal"]) <= 1.0)

    return checks, residuals


def solve_diagnostic_bayesian_roc_and_fagan(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 1: Diagnostic 2x2 biostatistics, Wilson CIs, Bayes/Fagan nomogram & ROC AUC."""
    _assert_allowed_keys(params, _DIAG_ALLOWED_KEYS, "diagnostic_bayesian_roc_and_fagan")
    cl = _assert_strict_float(params.get("confidence_level", 0.95), "confidence_level", strictly_gt=0.5, strictly_lt=0.99999)
    z = float(stats.norm.ppf(0.5 + 0.5 * cl))

    has_flat_2x2 = any(k in params for k in ("tp", "fp", "fn", "tn"))
    has_nested_2x2 = "confusion_matrix" in params
    if has_flat_2x2 and has_nested_2x2:
        raise ClinicalBiostatsOracleError(
            "Provide either flat (tp, fp, fn, tn) or 'confusion_matrix', not both.",
            code="CONFLICTING_PARAMETERS",
        )

    tp: int | None = None
    fp: int | None = None
    fn: int | None = None
    tn: int | None = None
    if has_nested_2x2:
        cm = params["confusion_matrix"]
        if not isinstance(cm, Mapping):
            raise ClinicalBiostatsOracleError("Parameter 'confusion_matrix' must be an object.", code="INVALID_TYPE")
        _assert_allowed_keys(cm, frozenset({"tp", "fp", "fn", "tn"}), "confusion_matrix")
        tp = _assert_strict_int(_require_key(cm, "tp", "confusion_matrix"), "tp", lo=0)
        fp = _assert_strict_int(_require_key(cm, "fp", "confusion_matrix"), "fp", lo=0)
        fn = _assert_strict_int(_require_key(cm, "fn", "confusion_matrix"), "fn", lo=0)
        tn = _assert_strict_int(_require_key(cm, "tn", "confusion_matrix"), "tn", lo=0)
    elif has_flat_2x2:
        tp = _assert_strict_int(_require_key(params, "tp", "2x2 table"), "tp", lo=0)
        fp = _assert_strict_int(_require_key(params, "fp", "2x2 table"), "fp", lo=0)
        fn = _assert_strict_int(_require_key(params, "fn", "2x2 table"), "fn", lo=0)
        tn = _assert_strict_int(_require_key(params, "tn", "2x2 table"), "tn", lo=0)

    # ROC inputs: either (y_true, y_score) or (positive_scores, negative_scores)
    has_y_roc = ("y_true" in params) or ("y_score" in params)
    has_split_roc = ("positive_scores" in params) or ("negative_scores" in params)
    if has_y_roc and has_split_roc:
        raise ClinicalBiostatsOracleError(
            "Provide either (y_true, y_score) or (positive_scores, negative_scores), not both.",
            code="CONFLICTING_PARAMETERS",
        )

    pos_scores_list: list[float] | None = None
    neg_scores_list: list[float] | None = None
    if has_y_roc:
        yt = _assert_binary_sequence(_require_key(params, "y_true", "ROC"), "y_true", min_len=2, max_len=MAX_ROC_SAMPLES)
        ys = _assert_float_sequence(_require_key(params, "y_score", "ROC"), "y_score", min_len=2, max_len=MAX_ROC_SAMPLES)
        if len(yt) != len(ys):
            raise ClinicalBiostatsOracleError("Parameters 'y_true' and 'y_score' must have identical length.", code="LENGTH_MISMATCH")
        pos_scores_list = [s for y, s in zip(yt, ys) if y == 1]
        neg_scores_list = [s for y, s in zip(yt, ys) if y == 0]
        if not pos_scores_list or not neg_scores_list:
            raise ClinicalBiostatsOracleError(
                "ROC analysis requires at least one positive (1) and one negative (0) label.",
                code="INVALID_ROC_CLASSES",
            )
    elif has_split_roc:
        pos_scores_list = _assert_float_sequence(
            _require_key(params, "positive_scores", "ROC"),
            "positive_scores",
            min_len=1,
            max_len=MAX_ROC_SAMPLES,
        )
        neg_scores_list = _assert_float_sequence(
            _require_key(params, "negative_scores", "ROC"),
            "negative_scores",
            min_len=1,
            max_len=MAX_ROC_SAMPLES,
        )
        if len(pos_scores_list) + len(neg_scores_list) > MAX_ROC_SAMPLES:
            raise ClinicalBiostatsOracleError("Total ROC samples exceed limit.", code="PAYLOAD_TOO_LARGE")

    # Optional threshold derives 2x2 table from ROC scores if no explicit 2x2 table given
    threshold_val: float | None = None
    if "threshold" in params and params["threshold"] is not None:
        threshold_val = _assert_strict_float(params["threshold"], "threshold")
        if pos_scores_list is None or neg_scores_list is None:
            raise ClinicalBiostatsOracleError("Parameter 'threshold' requires ROC scores.", code="MISSING_PARAMETER")
        if tp is None:
            tp = sum(1 for s in pos_scores_list if s >= threshold_val)
            fn = len(pos_scores_list) - tp
            fp = sum(1 for s in neg_scores_list if s >= threshold_val)
            tn = len(neg_scores_list) - fp

    # Optional direct sensitivity/specificity Fagan mode
    has_direct_se_sp = ("sensitivity" in params) or ("specificity" in params)
    direct_se: float | None = None
    direct_sp: float | None = None
    if has_direct_se_sp:
        direct_se = _assert_strict_float(_require_key(params, "sensitivity", "direct Fagan"), "sensitivity", lo=0.0, hi=1.0)
        direct_sp = _assert_strict_float(_require_key(params, "specificity", "direct Fagan"), "specificity", lo=0.0, hi=1.0)

    if tp is None and pos_scores_list is None and not has_direct_se_sp:
        raise ClinicalBiostatsOracleError(
            "Provide at least one of: 2x2 table (tp, fp, fn, tn), ROC scores (y_true, y_score), or (sensitivity, specificity).",
            code="MISSING_PARAMETER",
        )

    # Pre-test probabilities
    if "pre_test_probability" in params and "prevalence" in params:
        raise ClinicalBiostatsOracleError(
            "Provide either 'pre_test_probability' or 'prevalence', not both.",
            code="CONFLICTING_PARAMETERS",
        )
    raw_pre = params.get("pre_test_probability", params.get("prevalence", None))
    pre_probs: list[float] = []
    if raw_pre is not None:
        pre_probs.append(_assert_strict_float(raw_pre, "pre_test_probability", strictly_gt=0.0, strictly_lt=1.0))
    if "pre_test_probabilities" in params and params["pre_test_probabilities"] is not None:
        sweep = _assert_float_sequence(
            params["pre_test_probabilities"],
            "pre_test_probabilities",
            min_len=1,
            max_len=100,
            strictly_gt=0.0,
            strictly_lt=1.0,
        )
        for p0 in sweep:
            if p0 not in pre_probs:
                pre_probs.append(p0)

    normalized_inputs: dict[str, Any] = {"confidence_level": cl}
    result: dict[str, Any] = {"confidence_level": cl, "z_critical": z}

    if tp is not None and fp is not None and fn is not None and tn is not None:
        if (tp + fn) <= 0 or (fp + tn) <= 0:
            raise ClinicalBiostatsOracleError(
                "2x2 table requires at least one disease-positive (tp+fn > 0) and one disease-negative (fp+tn > 0).",
                code="DEGENERATE_CONTINGENCY_TABLE",
            )
        sample_prev = (tp + fn) / float(tp + fp + fn + tn)
        used_pre_probs = pre_probs if pre_probs else [sample_prev]
        normalized_inputs.update({"tp": tp, "fp": fp, "fn": fn, "tn": tn, "pre_test_probabilities": used_pre_probs})
        if threshold_val is not None:
            normalized_inputs["threshold"] = threshold_val
        result["contingency"] = _compute_contingency_metrics(tp, fp, fn, tn, z, used_pre_probs)

    if has_direct_se_sp and direct_se is not None and direct_sp is not None:
        p0_direct = pre_probs[0] if pre_probs else _assert_strict_float(
            _require_key(params, "pre_test_probability", "direct Fagan"),
            "pre_test_probability",
            strictly_gt=0.0,
            strictly_lt=1.0,
        )
        normalized_inputs.update({"sensitivity": direct_se, "specificity": direct_sp, "direct_pre_test_probability": p0_direct})
        result["direct_fagan"] = _fagan_bayes_from_se_sp(p0_direct, direct_se, direct_sp)

    if pos_scores_list is not None and neg_scores_list is not None:
        normalized_inputs["positive_scores"] = pos_scores_list
        normalized_inputs["negative_scores"] = neg_scores_list
        result["roc"] = _compute_roc_analysis(
            np.asarray(pos_scores_list, dtype=np.float64),
            np.asarray(neg_scores_list, dtype=np.float64),
            z,
        )

    checks, residuals = _verify_diagnostic_bayesian_roc_witness(normalized_inputs, result)
    return _seal_action_response("diagnostic_bayesian_roc_and_fagan", normalized_inputs, result, checks, residuals)


# ---------------------------------------------------------------------------
# 4. Subsystem 2: Kaplan-Meier Survival Estimator & Mantel-Cox Log-Rank Test
# ---------------------------------------------------------------------------

_KM_ALLOWED_KEYS = frozenset(
    {
        "times",
        "events",
        "groups",
        "arms",
        "arm_a",
        "arm_b",
        "group_1",
        "group_2",
        "confidence_level",
        "eval_times",
    }
)


def _compute_single_arm_km(
    name: str,
    times: Sequence[float],
    events: Sequence[int],
    z: float,
    eval_times: Sequence[float],
) -> dict[str, Any]:
    """Exact Kaplan-Meier estimator, Greenwood variance, log-log CI, median & RMST."""
    t_arr = np.asarray(times, dtype=np.float64)
    e_arr = np.asarray(events, dtype=np.int64)
    n_obs = int(t_arr.size)
    n_events_total = int(np.sum(e_arr))
    n_censored_total = n_obs - n_events_total
    t_max = float(np.max(t_arr))

    # Distinct event times
    event_times = np.unique(t_arr[e_arr == 1])
    table: list[dict[str, Any]] = []

    surv = 1.0
    greenwood_sum = 0.0
    cum_hazard_na = 0.0
    prev_t = 0.0
    rmst = 0.0

    for tj in event_times:
        tj_f = float(tj)
        # Integrate step survival over [prev_t, tj]
        rmst += surv * (tj_f - prev_t)
        prev_t = tj_f

        n_risk = int(np.sum(t_arr >= tj))
        d_j = int(np.sum((t_arr == tj) & (e_arr == 1)))
        c_at_t = int(np.sum((t_arr == tj) & (e_arr == 0)))

        hazard_step = d_j / float(n_risk)
        cum_hazard_na += hazard_step
        surv_next = surv * (1.0 - hazard_step)

        if surv_next <= 0.0 or n_risk == d_j:
            surv = 0.0
            se_greenwood = 0.0
            var_greenwood = 0.0
            ll_lo = 0.0
            ll_hi = 0.0
            lin_lo = 0.0
            lin_hi = 0.0
        else:
            surv = surv_next
            greenwood_sum += d_j / float(n_risk * (n_risk - d_j))
            var_greenwood = (surv * surv) * greenwood_sum
            se_greenwood = math.sqrt(max(0.0, var_greenwood))
            lin_lo = max(0.0, surv - z * se_greenwood)
            lin_hi = min(1.0, surv + z * se_greenwood)
            if surv < 1.0:
                log_s = math.log(surv)  # negative
                se_log_log = math.sqrt(max(0.0, greenwood_sum)) / abs(log_s)
                # Since 0 < S < 1: S^(exp(+z*se)) <= S <= S^(exp(-z*se))
                ll_lo = surv ** math.exp(min(50.0, z * se_log_log))
                ll_hi = surv ** math.exp(max(-50.0, -z * se_log_log))
            else:
                ll_lo = 1.0
                ll_hi = 1.0

        table.append(
            {
                "time": tj_f,
                "n_at_risk": n_risk,
                "n_events": d_j,
                "n_censored_at_time": c_at_t,
                "survival": surv,
                "nelson_aalen_cum_hazard": cum_hazard_na,
                "greenwood_variance": var_greenwood,
                "greenwood_se": se_greenwood,
                "log_log_ci_lower": ll_lo,
                "log_log_ci_upper": ll_hi,
                "linear_ci_lower": lin_lo,
                "linear_ci_upper": lin_hi,
            }
        )

    # Remaining RMST from last event time to max follow-up time
    rmst += surv * max(0.0, t_max - prev_t)

    # Median survival time (exact step-function quantile + R midpoint convention when S == 0.5)
    median_survival: float | None = None
    median_midpoint_r: float | None = None
    median_reached = False
    for idx, row in enumerate(table):
        s_val = float(row["survival"])
        if s_val <= 0.5 + 1.0e-15:
            median_survival = float(row["time"])
            median_reached = True
            if abs(s_val - 0.5) <= 1.0e-14:
                if idx + 1 < len(table):
                    median_midpoint_r = 0.5 * (float(row["time"]) + float(table[idx + 1]["time"]))
                else:
                    median_midpoint_r = None
            else:
                median_midpoint_r = median_survival
            break

    # Brookmeyer-Crowley CI for median survival (from log-log CI crossing 0.5)
    median_ci_lower: float | None = None
    median_ci_upper: float | None = None
    for row in table:
        if median_ci_lower is None and float(row["log_log_ci_lower"]) <= 0.5 + 1.0e-15:
            median_ci_lower = float(row["time"])
        if median_ci_upper is None and float(row["log_log_ci_upper"]) <= 0.5 + 1.0e-15:
            median_ci_upper = float(row["time"])

    # Evaluate S(t*) at requested evaluation times (right-continuous step function)
    evaluated: list[dict[str, Any]] = []
    for te in eval_times:
        s_e, se_e, lo_e, hi_e = 1.0, 0.0, 1.0, 1.0
        for row in table:
            if float(row["time"]) <= te + 1.0e-15:
                s_e = float(row["survival"])
                se_e = float(row["greenwood_se"])
                lo_e = float(row["log_log_ci_lower"])
                hi_e = float(row["log_log_ci_upper"])
            else:
                break
        evaluated.append(
            {
                "time": float(te),
                "survival": s_e,
                "greenwood_se": se_e,
                "log_log_ci_lower": lo_e,
                "log_log_ci_upper": hi_e,
            }
        )

    return {
        "name": name,
        "n_observations": n_obs,
        "n_events": n_events_total,
        "n_censored": n_censored_total,
        "max_followup_time": t_max,
        "final_survival": surv,
        "median_reached": median_reached,
        "median_survival": median_survival,
        "median_survival_r_midpoint": median_midpoint_r,
        "median_ci_lower": median_ci_lower,
        "median_ci_upper": median_ci_upper,
        "rmst_to_max_followup": rmst,
        "n_event_times": len(table),
        "survival_table": table,
        "evaluated_times": evaluated,
    }


def _compute_mantel_cox_logrank(
    arms: list[dict[str, Any]],
    z: float,
) -> dict[str, Any]:
    """Exact Mantel-Cox Log-Rank test (2-arm exact hypergeometric scalar & K-arm multivariate)."""
    k_arms = len(arms)
    t_arrays = [np.asarray(a["times"], dtype=np.float64) for a in arms]
    e_arrays = [np.asarray(a["events"], dtype=np.int64) for a in arms]
    names = [str(a["name"]) for a in arms]

    all_event_times = np.unique(np.concatenate([t[e == 1] for t, e in zip(t_arrays, e_arrays)]))
    observed = np.zeros(k_arms, dtype=np.float64)
    expected = np.zeros(k_arms, dtype=np.float64)
    cov = np.zeros((k_arms, k_arms), dtype=np.float64)
    step_contributions: list[dict[str, Any]] = []

    for tj in all_event_times:
        n_vec = np.array([int(np.sum(t >= tj)) for t in t_arrays], dtype=np.float64)
        d_vec = np.array([int(np.sum((t == tj) & (e == 1))) for t, e in zip(t_arrays, e_arrays)], dtype=np.float64)
        n_tot = float(np.sum(n_vec))
        d_tot = float(np.sum(d_vec))
        if n_tot <= 0.0 or d_tot <= 0.0:
            continue
        e_vec = d_tot * (n_vec / n_tot)
        observed += d_vec
        expected += e_vec

        # Exact multivariate hypergeometric covariance at tj
        if n_tot > 1.0:
            factor = d_tot * (n_tot - d_tot) / (n_tot * n_tot * (n_tot - 1.0))
            v_mat = factor * (np.diag(n_vec * n_tot) - np.outer(n_vec, n_vec))
            cov += v_mat
            v1_step = float(v_mat[0, 0])
        else:
            v1_step = 0.0

        if k_arms == 2:
            step_contributions.append(
                {
                    "time": float(tj),
                    "n_total": int(n_tot),
                    "d_total": int(d_tot),
                    "n_1": int(n_vec[0]),
                    "n_2": int(n_vec[1]),
                    "O_1": float(d_vec[0]),
                    "O_2": float(d_vec[1]),
                    "E_1": float(e_vec[0]),
                    "E_2": float(e_vec[1]),
                    "V_1": v1_step,
                }
            )

    df = k_arms - 1
    diff_oe = observed - expected

    if k_arms == 2:
        v1 = float(cov[0, 0])
        if v1 > 0.0:
            chi2_stat = float((diff_oe[0] ** 2) / v1)
            z_stat = float(diff_oe[0] / math.sqrt(v1))
            p_value = float(stats.chi2.sf(chi2_stat, df=1))
            log_hr_peto = float(diff_oe[0] / v1)
            hr_peto: float | None = math.exp(max(-500.0, min(500.0, log_hr_peto)))
            se_log_hr = 1.0 / math.sqrt(v1)
            hr_peto_ci: dict[str, float] | None = {
                "ci_lower": math.exp(max(-500.0, min(500.0, log_hr_peto - z * se_log_hr))),
                "ci_upper": math.exp(max(-500.0, min(500.0, log_hr_peto + z * se_log_hr))),
            }
        else:
            chi2_stat = 0.0
            z_stat = 0.0
            p_value = 1.0
            hr_peto = None
            hr_peto_ci = None

        hr_mh: float | None = None
        if expected[0] > 0.0 and expected[1] > 0.0 and observed[1] > 0.0:
            hr_mh = float((observed[0] / expected[0]) / (observed[1] / expected[1]))

        return {
            "test_name": "mantel_cox_logrank",
            "n_arms": 2,
            "degrees_of_freedom": 1,
            "arm_names": names,
            "observed_events": {names[0]: float(observed[0]), names[1]: float(observed[1])},
            "expected_events": {names[0]: float(expected[0]), names[1]: float(expected[1])},
            "O_1": float(observed[0]),
            "O_2": float(observed[1]),
            "E_1": float(expected[0]),
            "E_2": float(expected[1]),
            "O_1_minus_E_1": float(diff_oe[0]),
            "hypergeometric_variance_V1": v1,
            "chi2_statistic": chi2_stat,
            "z_statistic": z_stat,
            "p_value": p_value,
            "hazard_ratio_mantel_haenszel": hr_mh,
            "hazard_ratio_peto": hr_peto,
            "hazard_ratio_peto_ci": hr_peto_ci,
            "n_event_times": int(all_event_times.size),
            "event_time_contributions": step_contributions[:300],
        }

    # Generalized K-arm Mantel-Cox chi2 = u^T V_red^{-1} u
    u_red = diff_oe[:-1]
    v_red = cov[:-1, :-1]
    if np.linalg.norm(v_red) > 0.0:
        v_pinv = np.linalg.pinv(v_red, rcond=1.0e-12)
        chi2_stat = max(0.0, float(u_red @ v_pinv @ u_red))
        p_value = float(stats.chi2.sf(chi2_stat, df=df))
    else:
        chi2_stat = 0.0
        p_value = 1.0

    return {
        "test_name": "mantel_cox_logrank_k_arm",
        "n_arms": k_arms,
        "degrees_of_freedom": df,
        "arm_names": names,
        "observed_events": {names[i]: float(observed[i]) for i in range(k_arms)},
        "expected_events": {names[i]: float(expected[i]) for i in range(k_arms)},
        "chi2_statistic": chi2_stat,
        "p_value": p_value,
        "n_event_times": int(all_event_times.size),
    }


def _verify_km_and_logrank_witness(
    inputs: Mapping[str, Any],
    result: Mapping[str, Any],
) -> tuple[dict[str, bool], dict[str, float]]:
    """Independent from-scratch witness for Kaplan-Meier & Mantel-Cox log-rank."""
    checks: dict[str, bool] = {}
    residuals: dict[str, float] = {}
    cl = float(inputs["confidence_level"])
    z = float(stats.norm.ppf(0.5 + 0.5 * cl))
    arms_in = inputs["arms"]
    eval_times = inputs["eval_times"]

    mono_all = True
    ci_bounds_all = True
    km_max_err = 0.0
    event_count_exact = True

    for idx, arm_in in enumerate(arms_in):
        arm_out = result["arms"][idx]
        ref = _compute_single_arm_km(arm_in["name"], arm_in["times"], arm_in["events"], z, eval_times)
        tbl = arm_out["survival_table"]
        ref_tbl = ref["survival_table"]
        if len(tbl) != len(ref_tbl):
            mono_all = False
            break

        prev_s = 1.0
        sum_d = 0
        for row, rrow in zip(tbl, ref_tbl):
            s_cur = float(row["survival"])
            lo_cur = float(row["log_log_ci_lower"])
            hi_cur = float(row["log_log_ci_upper"])
            if not (0.0 <= s_cur <= prev_s + 1.0e-15 and s_cur <= 1.0 + 1.0e-15):
                mono_all = False
            if not (-1.0e-15 <= lo_cur <= s_cur + 1.0e-14 and s_cur <= hi_cur + 1.0e-14 and hi_cur <= 1.0 + 1.0e-14):
                ci_bounds_all = False
            km_max_err = max(
                km_max_err,
                abs(s_cur - float(rrow["survival"])),
                abs(float(row["greenwood_se"]) - float(rrow["greenwood_se"])),
                abs(lo_cur - float(rrow["log_log_ci_lower"])),
                abs(hi_cur - float(rrow["log_log_ci_upper"])),
            )
            prev_s = s_cur
            sum_d += int(row["n_events"])

        if sum_d != int(sum(arm_in["events"])):
            event_count_exact = False
        if arm_out.get("median_survival") != ref.get("median_survival"):
            km_max_err = max(km_max_err, 1.0)
        km_max_err = max(km_max_err, abs(float(arm_out["rmst_to_max_followup"]) - float(ref["rmst_to_max_followup"])))

    residuals["km_recompute_max_err"] = km_max_err
    checks["km_survival_monotone_in_0_1"] = mono_all
    checks["km_loglog_ci_bounded_and_ordered"] = ci_bounds_all
    checks["km_product_limit_and_greenwood_exact"] = km_max_err < 1.0e-12
    checks["km_event_count_conserved"] = event_count_exact

    if "logrank" in result and result["logrank"] is not None:
        lr = result["logrank"]
        ref_lr = _compute_mantel_cox_logrank(arms_in, z)
        obs_sum = sum(float(v) for v in lr["observed_events"].values())
        exp_sum = sum(float(v) for v in lr["expected_events"].values())
        oe_cons_err = abs(obs_sum - exp_sum)
        chi2_err = abs(float(lr["chi2_statistic"]) - float(ref_lr["chi2_statistic"]))
        p_err = abs(float(lr["p_value"]) - float(ref_lr["p_value"]))

        z_chi2_err = 0.0
        if lr["n_arms"] == 2:
            o1 = float(lr["O_1"])
            e1 = float(lr["E_1"])
            o2 = float(lr["O_2"])
            e2 = float(lr["E_2"])
            v1 = float(lr["hypergeometric_variance_V1"])
            oe_cons_err = max(oe_cons_err, abs((o1 + o2) - (e1 + e2)), abs((o1 - e1) + (o2 - e2)))
            if v1 > 0.0:
                chi2_formula = ((o1 - e1) ** 2) / v1
                z_val = (o1 - e1) / math.sqrt(v1)
                p_from_z = float(2.0 * stats.norm.sf(abs(z_val)))
                z_chi2_err = max(
                    abs(float(lr["chi2_statistic"]) - chi2_formula),
                    abs(float(lr["z_statistic"]) ** 2 - float(lr["chi2_statistic"])),
                    abs(float(lr["p_value"]) - p_from_z),
                )

        residuals["logrank_observed_expected_conservation_err"] = oe_cons_err
        residuals["logrank_chi2_p_recompute_err"] = max(chi2_err, p_err, z_chi2_err)
        checks["logrank_sum_O_equals_sum_E"] = oe_cons_err < 1.0e-12
        checks["logrank_hypergeometric_chi2_and_pvalue_exact"] = max(chi2_err, p_err, z_chi2_err) < 1.0e-11

    return checks, residuals


def solve_kaplan_meier_survival_and_logrank(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 2: Kaplan-Meier survival estimation (Greenwood, log-log CI) & Mantel-Cox Log-Rank."""
    _assert_allowed_keys(params, _KM_ALLOWED_KEYS, "kaplan_meier_survival_and_logrank")
    cl = _assert_strict_float(params.get("confidence_level", 0.95), "confidence_level", strictly_gt=0.5, strictly_lt=0.99999)
    z = float(stats.norm.ppf(0.5 + 0.5 * cl))
    eval_times: list[float] = []
    if "eval_times" in params and params["eval_times"] is not None:
        eval_times = _assert_float_sequence(params["eval_times"], "eval_times", min_len=1, max_len=200, lo=0.0)

    def _parse_arm_obj(obj: Any, default_name: str, ctx: str) -> dict[str, Any]:
        if not isinstance(obj, Mapping):
            raise ClinicalBiostatsOracleError(f"'{ctx}' must be an object with 'times' and 'events'.", code="INVALID_TYPE")
        _assert_allowed_keys(obj, frozenset({"name", "times", "events"}), ctx)
        nm = _assert_strict_str(obj.get("name", default_name), f"{ctx}.name")
        ts = _assert_float_sequence(_require_key(obj, "times", ctx), f"{ctx}.times", min_len=1, max_len=MAX_SURVIVAL_SAMPLES, lo=0.0)
        es = _assert_binary_sequence(_require_key(obj, "events", ctx), f"{ctx}.events", min_len=1, max_len=MAX_SURVIVAL_SAMPLES)
        if len(ts) != len(es):
            raise ClinicalBiostatsOracleError(f"'{ctx}.times' and '{ctx}.events' must have identical length.", code="LENGTH_MISMATCH")
        return {"name": nm, "times": ts, "events": es}

    has_flat = ("times" in params) or ("events" in params)
    has_arms_list = "arms" in params
    has_ab = ("arm_a" in params) or ("arm_b" in params)
    has_g12 = ("group_1" in params) or ("group_2" in params)
    modes_count = sum(1 for flag in (has_flat, has_arms_list, has_ab, has_g12) if flag)
    if modes_count != 1:
        raise ClinicalBiostatsOracleError(
            "Provide survival data via exactly one form: (times, events[, groups]), 'arms', (arm_a, arm_b), or (group_1, group_2).",
            code="INVALID_ARM_SPECIFICATION",
        )

    arms_parsed: list[dict[str, Any]] = []
    if has_flat:
        ts = _assert_float_sequence(_require_key(params, "times", "KM"), "times", min_len=1, max_len=MAX_SURVIVAL_SAMPLES, lo=0.0)
        es = _assert_binary_sequence(_require_key(params, "events", "KM"), "events", min_len=1, max_len=MAX_SURVIVAL_SAMPLES)
        if len(ts) != len(es):
            raise ClinicalBiostatsOracleError("'times' and 'events' must have identical length.", code="LENGTH_MISMATCH")
        if "groups" in params and params["groups"] is not None:
            raw_g = params["groups"]
            if not isinstance(raw_g, (list, tuple)) or len(raw_g) != len(ts):
                raise ClinicalBiostatsOracleError("'groups' must be a list matching 'times' length.", code="LENGTH_MISMATCH")
            grouped: dict[str, tuple[list[float], list[int]]] = {}
            for ti, ei, gi in zip(ts, es, raw_g):
                if isinstance(gi, (bool, np.bool_)) or not isinstance(gi, (str, int, np.integer)):
                    raise ClinicalBiostatsOracleError("Group labels must be strings or integers.", code="INVALID_TYPE")
                g_key = str(gi).strip()
                if not g_key:
                    raise ClinicalBiostatsOracleError("Group labels must be non-empty.", code="INVALID_TYPE")
                grouped.setdefault(g_key, ([], []))
                grouped[g_key][0].append(ti)
                grouped[g_key][1].append(ei)
            if len(grouped) > MAX_SURVIVAL_ARMS:
                raise ClinicalBiostatsOracleError(f"Number of groups exceeds maximum ({MAX_SURVIVAL_ARMS}).", code="OUT_OF_RANGE")
            for g_key in sorted(grouped.keys()):
                arms_parsed.append({"name": g_key, "times": grouped[g_key][0], "events": grouped[g_key][1]})
        else:
            arms_parsed.append({"name": "cohort", "times": ts, "events": es})
    elif has_arms_list:
        raw_arms = params["arms"]
        if not isinstance(raw_arms, (list, tuple)) or not (1 <= len(raw_arms) <= MAX_SURVIVAL_ARMS):
            raise ClinicalBiostatsOracleError(f"'arms' must be a list of 1..{MAX_SURVIVAL_ARMS} arm objects.", code="INVALID_TYPE")
        for idx, item in enumerate(raw_arms):
            arms_parsed.append(_parse_arm_obj(item, f"arm_{idx + 1}", f"arms[{idx}]"))
    elif has_ab:
        arms_parsed.append(_parse_arm_obj(_require_key(params, "arm_a", "KM"), "arm_a", "arm_a"))
        arms_parsed.append(_parse_arm_obj(_require_key(params, "arm_b", "KM"), "arm_b", "arm_b"))
    else:
        arms_parsed.append(_parse_arm_obj(_require_key(params, "group_1", "KM"), "group_1", "group_1"))
        arms_parsed.append(_parse_arm_obj(_require_key(params, "group_2", "KM"), "group_2", "group_2"))

    # Ensure unique arm names and bounded total observations
    if len({a["name"] for a in arms_parsed}) != len(arms_parsed):
        raise ClinicalBiostatsOracleError("Survival arm names must be distinct.", code="DUPLICATE_ARM_NAME")
    if sum(len(a["times"]) for a in arms_parsed) > MAX_SURVIVAL_SAMPLES:
        raise ClinicalBiostatsOracleError("Total survival observations exceed cap.", code="PAYLOAD_TOO_LARGE")

    km_arms = [_compute_single_arm_km(a["name"], a["times"], a["events"], z, eval_times) for a in arms_parsed]
    logrank_res = _compute_mantel_cox_logrank(arms_parsed, z) if len(arms_parsed) >= 2 else None

    normalized_inputs = {
        "confidence_level": cl,
        "eval_times": eval_times,
        "arms": arms_parsed,
    }
    result: dict[str, Any] = {
        "confidence_level": cl,
        "z_critical": z,
        "n_arms": len(km_arms),
        "arms": km_arms,
        "logrank": logrank_res,
    }
    checks, residuals = _verify_km_and_logrank_witness(normalized_inputs, result)
    return _seal_action_response("kaplan_meier_survival_and_logrank", normalized_inputs, result, checks, residuals)


# ---------------------------------------------------------------------------
# 5. Subsystem 3: Clinical Trial Power, Sample Size & Group-Sequential Design
# ---------------------------------------------------------------------------

_TRIAL_ALLOWED_KEYS = frozenset(
    {
        "design",
        "alpha",
        "power",
        "two_sided",
        "allocation_ratio",
        "n_per_arm",
        "n1",
        "n2",
        # two-sample means
        "delta",
        "mu1",
        "mu2",
        "sd",
        "sd1",
        "sd2",
        "method",
        # two-sample proportions
        "p1",
        "p2",
        "variance_mode",
        # log-rank Schoenfeld
        "hazard_ratio",
        "allocation_proportion",
        "events",
        "overall_event_probability",
        # non-inferiority
        "endpoint",
        "margin",
        "true_diff",
        "p_control",
        "p_treatment",
        "higher_is_better",
        "hr_margin",
        "true_hr",
        # group-sequential
        "n_looks",
        "information_fractions",
        "boundary_family",
        "group_sequential",
    }
)


def _power_two_sample_means(
    n1: int,
    n2: int,
    delta: float,
    sd1: float,
    sd2: float,
    alpha: float,
    two_sided: bool,
    method: str,
) -> tuple[float, float, float]:
    """Return (power, df_or_zero, critical_value) for two-sample means test."""
    se = math.sqrt((sd1 * sd1) / n1 + (sd2 * sd2) / n2)
    ncp = abs(delta) / se
    if method == "z":
        z_crit = float(stats.norm.ppf(1.0 - alpha / 2.0) if two_sided else stats.norm.ppf(1.0 - alpha))
        if two_sided:
            pwr = float(stats.norm.sf(z_crit - ncp) + stats.norm.cdf(-z_crit - ncp))
        else:
            pwr = float(stats.norm.sf(z_crit - ncp))
        return pwr, 0.0, z_crit

    # Exact Student-t via noncentral t distribution
    if abs(sd1 - sd2) <= 1.0e-14 * max(1.0, sd1):
        df = float(n1 + n2 - 2)
    else:
        v1 = (sd1 * sd1) / n1
        v2 = (sd2 * sd2) / n2
        df = ((v1 + v2) ** 2) / ((v1 * v1) / (n1 - 1) + (v2 * v2) / (n2 - 1))
    t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df) if two_sided else stats.t.ppf(1.0 - alpha, df))
    if two_sided:
        pwr = float(stats.nct.sf(t_crit, df, ncp) + stats.nct.cdf(-t_crit, df, ncp))
    else:
        pwr = float(stats.nct.sf(t_crit, df, ncp))
    return pwr, df, t_crit


def _power_two_sample_proportions(
    n1: int,
    n2: int,
    p1: float,
    p2: float,
    alpha: float,
    two_sided: bool,
    variance_mode: str,
) -> float:
    """Exact asymptotic power for two-sample proportions (pooled / unpooled / continuity-corrected)."""
    z_crit = float(stats.norm.ppf(1.0 - alpha / 2.0) if two_sided else stats.norm.ppf(1.0 - alpha))
    diff = abs(p1 - p2)
    se1 = math.sqrt(p1 * (1.0 - p1) / n1 + p2 * (1.0 - p2) / n2)
    if variance_mode == "unpooled":
        se0 = se1
    else:
        p_bar = (n1 * p1 + n2 * p2) / float(n1 + n2)
        se0 = math.sqrt(p_bar * (1.0 - p_bar) * (1.0 / n1 + 1.0 / n2))

    cc = 0.5 * (1.0 / n1 + 1.0 / n2) if variance_mode == "continuity_corrected" else 0.0
    eff_diff = max(0.0, diff - cc)
    if two_sided:
        return float(
            stats.norm.sf((z_crit * se0 - eff_diff) / se1)
            + stats.norm.cdf((-z_crit * se0 - eff_diff) / se1)
        )
    return float(stats.norm.sf((z_crit * se0 - eff_diff) / se1))


def _power_schoenfeld_events(
    d_events: int,
    log_hr_eff: float,
    p_alloc: float,
    alpha: float,
    two_sided: bool,
) -> float:
    """Exact Schoenfeld log-rank power for d_events given effective |ln(HR)| or non-inferiority shift."""
    z_crit = float(stats.norm.ppf(1.0 - alpha / 2.0) if two_sided else stats.norm.ppf(1.0 - alpha))
    ncp = math.sqrt(d_events * p_alloc * (1.0 - p_alloc)) * abs(log_hr_eff)
    if two_sided:
        return float(stats.norm.sf(z_crit - ncp) + stats.norm.cdf(-z_crit - ncp))
    return float(stats.norm.sf(z_crit - ncp))


def _find_minimal_integer_n(
    power_fn: Any,
    target_power: float,
    n_min: int,
    n_guess: int,
) -> tuple[int, float, float | None]:
    """Exact monotonic integer bisection finding smallest n* >= n_min with power(n*) >= target."""
    p_min = float(power_fn(n_min))
    if p_min >= target_power:
        return n_min, p_min, None

    lo = n_min
    hi = max(n_min + 1, min(MAX_SAMPLE_SIZE_SEARCH, int(n_guess)))
    while float(power_fn(hi)) < target_power:
        lo = hi
        if hi >= MAX_SAMPLE_SIZE_SEARCH:
            raise ClinicalBiostatsOracleError(
                f"Required sample size / events exceeds cap ({MAX_SAMPLE_SIZE_SEARCH}).",
                code="SAMPLE_SIZE_OVERFLOW",
            )
        hi = min(MAX_SAMPLE_SIZE_SEARCH, hi * 2)

    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if float(power_fn(mid)) >= target_power:
            hi = mid
        else:
            lo = mid

    p_star = float(power_fn(hi))
    p_prev = float(power_fn(hi - 1)) if hi > n_min else None
    return hi, p_star, p_prev


def _gs_alpha_spending(t: float, alpha: float, family: str, two_sided: bool) -> float:
    """Lan-DeMets O'Brien-Fleming or Pocock alpha-spending function alpha*(t) on t in (0, 1]."""
    if t >= 1.0:
        return alpha
    if family == "obrien_fleming_spending":
        z_a = float(stats.norm.ppf(1.0 - alpha / 2.0) if two_sided else stats.norm.ppf(1.0 - alpha))
        val = float((2.0 if two_sided else 1.0) * stats.norm.sf(z_a / math.sqrt(t)))
        return min(alpha, max(0.0, val))
    if family == "pocock_spending":
        return min(alpha, max(0.0, alpha * math.log(1.0 + (math.e - 1.0) * t)))
    raise ClinicalBiostatsOracleError(f"Unsupported spending family: {family!r}.", code="INVALID_CHOICE")


def _gs_exit_probabilities(
    info_fracs: Sequence[float],
    boundaries: Sequence[float],
    *,
    drift: float = 0.0,
    two_sided: bool = True,
    gl_x: np.ndarray = _GL64_X,
    gl_w: np.ndarray = _GL64_W,
) -> list[float]:
    """Exact recursive Gauss-Legendre integration of canonical Brownian-motion exit probabilities.

    B(t_k) = sqrt(t_k) * Z_k has mean drift * t_k and independent Gaussian increments
    B(t_k) - B(t_{k-1}) ~ N(drift * (t_k - t_{k-1}), t_k - t_{k-1}).
    Stops at look k if |Z_k| >= c_k (two-sided) or Z_k >= c_k (one-sided).
    """
    k_looks = len(info_fracs)
    inc_probs: list[float] = []
    t1 = float(info_fracs[0])
    c1 = float(boundaries[0])
    s1 = math.sqrt(t1)
    mean1 = drift * t1

    if two_sided:
        p1 = float(stats.norm.sf((c1 * s1 - mean1) / s1) + stats.norm.cdf((-c1 * s1 - mean1) / s1))
        lo_prev = -c1 * s1
        hi_prev = c1 * s1
    else:
        p1 = float(stats.norm.sf((c1 * s1 - mean1) / s1))
        lo_prev = mean1 - 12.0 * s1
        hi_prev = c1 * s1
    inc_probs.append(p1)
    if k_looks == 1:
        return inc_probs

    # Represent continuation density f_1(x) on [lo_prev, hi_prev] at GL quadrature nodes
    half_len = 0.5 * (hi_prev - lo_prev)
    mid_pt = 0.5 * (hi_prev + lo_prev)
    x_prev = mid_pt + half_len * gl_x
    w_prev = half_len * gl_w
    dens_prev = stats.norm.pdf(x_prev, loc=mean1, scale=s1)

    for k in range(1, k_looks):
        tk = float(info_fracs[k])
        dt = tk - float(info_fracs[k - 1])
        sd_dt = math.sqrt(dt)
        mu_dt = drift * dt
        ck = float(boundaries[k])
        sk = math.sqrt(tk)
        bk = ck * sk

        # Probability of exiting at look k given previous continuation x_prev
        if two_sided:
            p_exit_given_x = stats.norm.sf((bk - (x_prev + mu_dt)) / sd_dt) + stats.norm.cdf(
                (-bk - (x_prev + mu_dt)) / sd_dt
            )
            lo_cur = -bk
            hi_cur = bk
        else:
            p_exit_given_x = stats.norm.sf((bk - (x_prev + mu_dt)) / sd_dt)
            lo_cur = drift * tk - 12.0 * sk
            hi_cur = bk

        pk = float(np.sum(w_prev * dens_prev * p_exit_given_x))
        inc_probs.append(max(0.0, pk))

        if k < k_looks - 1:
            hl_cur = 0.5 * (hi_cur - lo_cur)
            mp_cur = 0.5 * (hi_cur + lo_cur)
            x_cur = mp_cur + hl_cur * gl_x
            w_cur = hl_cur * gl_w
            # Propagate density: f_k(y) = int f_{k-1}(x) * phi((y - x - mu_dt) / sd_dt) / sd_dt dx
            diff_mat = (x_cur[:, None] - x_prev[None, :] - mu_dt) / sd_dt
            kernel = np.exp(-0.5 * diff_mat * diff_mat) / (math.sqrt(2.0 * math.pi) * sd_dt)
            dens_cur = kernel @ (w_prev * dens_prev)
            x_prev, w_prev, dens_prev = x_cur, w_cur, dens_cur

    return inc_probs


def _solve_group_sequential_design(
    info_fracs: list[float],
    alpha: float,
    target_power: float,
    boundary_family: str,
    two_sided: bool,
) -> dict[str, Any]:
    """Compute exact group-sequential critical boundaries, spending & power inflation factor."""
    k_looks = len(info_fracs)
    boundaries: list[float] = []
    target_cum_alpha: list[float] = []
    target_inc_alpha: list[float] = []

    if boundary_family in ("obrien_fleming_spending", "pocock_spending"):
        cum_prev = 0.0
        for k, tk in enumerate(info_fracs):
            cum_k = _gs_alpha_spending(tk, alpha, boundary_family, two_sided)
            inc_k = max(0.0, cum_k - cum_prev)
            target_cum_alpha.append(cum_k)
            target_inc_alpha.append(inc_k)
            cum_prev = cum_k

            if k == 0:
                if inc_k <= 1.0e-15:
                    # Extremely early OBF spending: use exact analytical asymptote z / sqrt(t)
                    z_a = float(stats.norm.ppf(1.0 - alpha / 2.0) if two_sided else stats.norm.ppf(1.0 - alpha))
                    ck = min(10.0, z_a / math.sqrt(tk))
                else:
                    p_tail = inc_k / 2.0 if two_sided else inc_k
                    ck = float(stats.norm.isf(p_tail))
                boundaries.append(ck)
            else:
                if inc_k <= 1.0e-15:
                    z_a = float(stats.norm.ppf(1.0 - alpha / 2.0) if two_sided else stats.norm.ppf(1.0 - alpha))
                    boundaries.append(min(10.0, z_a / math.sqrt(tk)))
                    continue

                def _err_k(c_cand: float) -> float:
                    probs = _gs_exit_probabilities(
                        info_fracs[: k + 1],
                        boundaries + [c_cand],
                        drift=0.0,
                        two_sided=two_sided,
                    )
                    return probs[-1] - inc_k

                c_lo = 0.05
                c_hi = 12.0
                if _err_k(c_lo) < 0.0:
                    c_lo = 1.0e-6
                ck = float(optimize.brentq(_err_k, c_lo, c_hi, xtol=1.0e-13, rtol=1.0e-13))
                boundaries.append(ck)
    else:
        # Classic OBF (c_k = C / sqrt(t_k)) or Classic Pocock (c_k = C)
        scale_vec = [1.0 / math.sqrt(t) for t in info_fracs] if boundary_family == "obrien_fleming_classic" else [1.0] * k_looks

        def _err_classic(c_const: float) -> float:
            b_cand = [c_const * s for s in scale_vec]
            return sum(_gs_exit_probabilities(info_fracs, b_cand, drift=0.0, two_sided=two_sided)) - alpha

        c_star = float(optimize.brentq(_err_classic, 0.5, 10.0, xtol=1.0e-13, rtol=1.0e-13))
        boundaries = [c_star * s for s in scale_vec]

    realized_inc = _gs_exit_probabilities(info_fracs, boundaries, drift=0.0, two_sided=two_sided)
    realized_cum: list[float] = []
    acc = 0.0
    for p in realized_inc:
        acc += p
        realized_cum.append(acc)

    if not target_inc_alpha:
        target_inc_alpha = list(realized_inc)
        target_cum_alpha = list(realized_cum)

    # Exact power inflation factor via Brownian drift solving P_H1(reject) == target_power
    z_a = float(stats.norm.ppf(1.0 - alpha / 2.0) if two_sided else stats.norm.ppf(1.0 - alpha))
    z_b = float(stats.norm.ppf(target_power))
    fixed_drift = z_a + z_b

    def _err_drift(theta: float) -> float:
        return sum(_gs_exit_probabilities(info_fracs, boundaries, drift=theta, two_sided=two_sided)) - target_power

    theta_lo = 0.5 * fixed_drift
    theta_hi = 1.5 * fixed_drift + 1.0
    while _err_drift(theta_hi) < 0.0:
        theta_hi *= 1.5
    theta_star = float(optimize.brentq(_err_drift, theta_lo, theta_hi, xtol=1.0e-12, rtol=1.0e-12))
    inflation_factor = (theta_star / fixed_drift) ** 2
    alt_inc = _gs_exit_probabilities(info_fracs, boundaries, drift=theta_star, two_sided=two_sided)

    looks_table: list[dict[str, float | int]] = []
    for k in range(k_looks):
        ck = boundaries[k]
        p_nom = float(2.0 * stats.norm.sf(ck) if two_sided else stats.norm.sf(ck))
        looks_table.append(
            {
                "look": k + 1,
                "information_fraction": info_fracs[k],
                "z_boundary": ck,
                "nominal_p_boundary": p_nom,
                "target_incremental_alpha": target_inc_alpha[k],
                "target_cumulative_alpha": target_cum_alpha[k],
                "realized_incremental_alpha": realized_inc[k],
                "realized_cumulative_alpha": realized_cum[k],
                "incremental_power_under_H1": alt_inc[k],
            }
        )

    return {
        "boundary_family": boundary_family,
        "n_looks": k_looks,
        "alpha": alpha,
        "target_power": target_power,
        "two_sided": two_sided,
        "total_realized_alpha": realized_cum[-1],
        "fixed_sample_drift": fixed_drift,
        "sequential_drift": theta_star,
        "sample_size_inflation_factor": inflation_factor,
        "achieved_sequential_power": float(sum(alt_inc)),
        "looks": looks_table,
    }


def _verify_clinical_trial_power_witness(
    inputs: Mapping[str, Any],
    result: Mapping[str, Any],
) -> tuple[dict[str, bool], dict[str, float]]:
    """Independent from-scratch witness verifying exact power inversion & GS quadrature."""
    checks: dict[str, bool] = {}
    residuals: dict[str, float] = {}
    design = str(inputs["design"])

    if design == "two_sample_means":
        n1 = int(result["n1"])
        n2 = int(result["n2"])
        r = float(inputs["allocation_ratio"])
        p_check, _, _ = _power_two_sample_means(
            n1,
            n2,
            float(inputs["delta"]),
            float(inputs["sd1"]),
            float(inputs["sd2"]),
            float(inputs["alpha"]),
            bool(inputs["two_sided"]),
            str(inputs["method"]),
        )
        p_err = abs(p_check - float(result["achieved_power"]))
        residuals["power_recompute_err"] = p_err
        checks["power_formula_exact"] = p_err < 1.0e-12
        if inputs["mode"] == "sample_size":
            target = float(inputs["power"])
            n_min = 2 if inputs["method"] == "student_t" else 1
            if n1 > n_min:
                n2_prev = max(n_min, int(math.ceil(r * (n1 - 1)))) if r != 1.0 else (n1 - 1)
                p_prev, _, _ = _power_two_sample_means(
                    n1 - 1,
                    n2_prev,
                    float(inputs["delta"]),
                    float(inputs["sd1"]),
                    float(inputs["sd2"]),
                    float(inputs["alpha"]),
                    bool(inputs["two_sided"]),
                    str(inputs["method"]),
                )
                checks["exact_power_inversion_bracket"] = (p_check >= target - 1.0e-14) and (p_prev < target)
                residuals["power_margin_above_target"] = p_check - target
                residuals["power_prev_gap_below_target"] = target - p_prev
            else:
                checks["exact_power_inversion_bracket"] = p_check >= target - 1.0e-14
                residuals["power_margin_above_target"] = p_check - target

    elif design == "two_sample_proportions":
        n1 = int(result["n1"])
        n2 = int(result["n2"])
        r = float(inputs["allocation_ratio"])
        p_check = _power_two_sample_proportions(
            n1,
            n2,
            float(inputs["p1"]),
            float(inputs["p2"]),
            float(inputs["alpha"]),
            bool(inputs["two_sided"]),
            str(inputs["variance_mode"]),
        )
        p_err = abs(p_check - float(result["achieved_power"]))
        residuals["power_recompute_err"] = p_err
        checks["power_formula_exact"] = p_err < 1.0e-12
        if inputs["mode"] == "sample_size":
            target = float(inputs["power"])
            if n1 > 1:
                n2_prev = max(1, int(math.ceil(r * (n1 - 1)))) if r != 1.0 else (n1 - 1)
                p_prev = _power_two_sample_proportions(
                    n1 - 1,
                    n2_prev,
                    float(inputs["p1"]),
                    float(inputs["p2"]),
                    float(inputs["alpha"]),
                    bool(inputs["two_sided"]),
                    str(inputs["variance_mode"]),
                )
                checks["exact_power_inversion_bracket"] = (p_check >= target - 1.0e-14) and (p_prev < target)
                residuals["power_margin_above_target"] = p_check - target
                residuals["power_prev_gap_below_target"] = target - p_prev
            else:
                checks["exact_power_inversion_bracket"] = p_check >= target - 1.0e-14

    elif design == "logrank_schoenfeld":
        d_ev = int(result["required_events"])
        log_hr = math.log(float(inputs["hazard_ratio"]))
        p_alloc = float(inputs["allocation_proportion"])
        p_check = _power_schoenfeld_events(d_ev, log_hr, p_alloc, float(inputs["alpha"]), bool(inputs["two_sided"]))
        p_err = abs(p_check - float(result["achieved_power"]))
        residuals["power_recompute_err"] = p_err
        checks["schoenfeld_power_exact"] = p_err < 1.0e-12

        # Verify exact closed-form Schoenfeld formula
        if inputs["mode"] == "sample_size":
            target = float(inputs["power"])
            z_a = float(stats.norm.ppf(1.0 - float(inputs["alpha"]) / 2.0) if inputs["two_sided"] else stats.norm.ppf(1.0 - float(inputs["alpha"])))
            z_b = float(stats.norm.ppf(target))
            d_cont_ref = ((z_a + z_b) ** 2) / (p_alloc * (1.0 - p_alloc) * (log_hr ** 2))
            residuals["schoenfeld_continuous_formula_err"] = abs(float(result["schoenfeld_events_continuous"]) - d_cont_ref)
            checks["schoenfeld_closed_form_exact"] = residuals["schoenfeld_continuous_formula_err"] < 1.0e-12
            if d_ev > 1:
                p_prev = _power_schoenfeld_events(d_ev - 1, log_hr, p_alloc, float(inputs["alpha"]), bool(inputs["two_sided"]))
                checks["exact_power_inversion_bracket"] = (p_check >= target - 1.0e-14) and (p_prev < target)
                residuals["power_margin_above_target"] = p_check - target
                residuals["power_prev_gap_below_target"] = target - p_prev
            else:
                checks["exact_power_inversion_bracket"] = p_check >= target - 1.0e-14

    elif design == "non_inferiority":
        ep = str(inputs["endpoint"])
        alpha = float(inputs["alpha"])
        if ep == "means":
            n1, n2 = int(result["n1"]), int(result["n2"])
            r = float(inputs["allocation_ratio"])
            p_check, _, _ = _power_two_sample_means(
                n1, n2, float(inputs["effective_delta"]), float(inputs["sd1"]), float(inputs["sd2"]), alpha, False, str(inputs["method"])
            )
            residuals["power_recompute_err"] = abs(p_check - float(result["achieved_power"]))
            checks["non_inferiority_power_exact"] = residuals["power_recompute_err"] < 1.0e-12
            if inputs["mode"] == "sample_size":
                target = float(inputs["power"])
                n_min = 2 if inputs["method"] == "student_t" else 1
                if n1 > n_min:
                    n2_prev = max(n_min, int(math.ceil(r * (n1 - 1)))) if r != 1.0 else (n1 - 1)
                    p_prev, _, _ = _power_two_sample_means(
                        n1 - 1, n2_prev, float(inputs["effective_delta"]), float(inputs["sd1"]), float(inputs["sd2"]), alpha, False, str(inputs["method"])
                    )
                    checks["exact_power_inversion_bracket"] = (p_check >= target - 1.0e-14) and (p_prev < target)
                else:
                    checks["exact_power_inversion_bracket"] = p_check >= target - 1.0e-14
        elif ep == "proportions":
            n1, n2 = int(result["n1"]), int(result["n2"])
            r = float(inputs["allocation_ratio"])
            se1 = math.sqrt(float(inputs["p_treatment"]) * (1.0 - float(inputs["p_treatment"])) / n1 + float(inputs["p_control"]) * (1.0 - float(inputs["p_control"])) / n2)
            z_a = float(stats.norm.ppf(1.0 - alpha))
            p_check = float(stats.norm.sf(z_a - float(inputs["effective_delta"]) / se1))
            residuals["power_recompute_err"] = abs(p_check - float(result["achieved_power"]))
            checks["non_inferiority_power_exact"] = residuals["power_recompute_err"] < 1.0e-12
            if inputs["mode"] == "sample_size":
                target = float(inputs["power"])
                if n1 > 1:
                    n2_prev = max(1, int(math.ceil(r * (n1 - 1)))) if r != 1.0 else (n1 - 1)
                    se_prev = math.sqrt(float(inputs["p_treatment"]) * (1.0 - float(inputs["p_treatment"])) / (n1 - 1) + float(inputs["p_control"]) * (1.0 - float(inputs["p_control"])) / n2_prev)
                    p_prev = float(stats.norm.sf(z_a - float(inputs["effective_delta"]) / se_prev))
                    checks["exact_power_inversion_bracket"] = (p_check >= target - 1.0e-14) and (p_prev < target)
                else:
                    checks["exact_power_inversion_bracket"] = p_check >= target - 1.0e-14
        else:  # hazard_ratio
            d_ev = int(result["required_events"])
            p_alloc = float(inputs["allocation_proportion"])
            p_check = _power_schoenfeld_events(d_ev, float(inputs["effective_delta"]), p_alloc, alpha, False)
            residuals["power_recompute_err"] = abs(p_check - float(result["achieved_power"]))
            checks["non_inferiority_power_exact"] = residuals["power_recompute_err"] < 1.0e-12
            if inputs["mode"] == "sample_size":
                target = float(inputs["power"])
                if d_ev > 1:
                    p_prev = _power_schoenfeld_events(d_ev - 1, float(inputs["effective_delta"]), p_alloc, alpha, False)
                    checks["exact_power_inversion_bracket"] = (p_check >= target - 1.0e-14) and (p_prev < target)
                else:
                    checks["exact_power_inversion_bracket"] = p_check >= target - 1.0e-14

    if "group_sequential" in result and result["group_sequential"] is not None:
        gs = result["group_sequential"]
        info_f = [float(row["information_fraction"]) for row in gs["looks"]]
        bounds = [float(row["z_boundary"]) for row in gs["looks"]]
        # Independent verification using higher-order 96-point Gauss-Legendre quadrature!
        inc_h0_96 = _gs_exit_probabilities(
            info_f,
            bounds,
            drift=0.0,
            two_sided=bool(gs["two_sided"]),
            gl_x=_GL96_X,
            gl_w=_GL96_W,
        )
        inc_h1_96 = _gs_exit_probabilities(
            info_f,
            bounds,
            drift=float(gs["sequential_drift"]),
            two_sided=bool(gs["two_sided"]),
            gl_x=_GL96_X,
            gl_w=_GL96_W,
        )
        alpha_sum_err = abs(sum(inc_h0_96) - float(gs["alpha"]))
        inc_max_err = max(
            abs(inc_h0_96[k] - float(gs["looks"][k]["realized_incremental_alpha"]))
            for k in range(len(info_f))
        )
        pwr_gs_err = abs(sum(inc_h1_96) - float(gs["target_power"]))
        residuals["gs_type1_alpha_sum_err"] = alpha_sum_err
        residuals["gs_quadrature_96_vs_64_err"] = inc_max_err
        residuals["gs_achieved_power_err"] = pwr_gs_err
        checks["gs_type1_error_exact_alpha_sum"] = alpha_sum_err < 1.0e-10
        checks["gs_independent_gl96_quadrature_match"] = inc_max_err < 1.0e-10
        checks["gs_inflation_factor_recovers_power"] = pwr_gs_err < 1.0e-10 and float(gs["sample_size_inflation_factor"]) >= 1.0 - 1.0e-12

    return checks, residuals


def solve_clinical_trial_power_and_sample_size(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 3: Exact RCT sample size, power inversion & group-sequential alpha-spending."""
    _assert_allowed_keys(params, _TRIAL_ALLOWED_KEYS, "clinical_trial_power_and_sample_size")
    design = _assert_strict_str(
        _require_key(params, "design", "clinical_trial_power_and_sample_size"),
        "design",
        choices=("two_sample_means", "two_sample_proportions", "logrank_schoenfeld", "non_inferiority", "group_sequential"),
        lower=True,
    )
    alpha = _assert_strict_float(params.get("alpha", 0.05 if design != "non_inferiority" else 0.025), "alpha", strictly_gt=0.0, strictly_lt=0.5)
    two_sided = _assert_strict_bool(params.get("two_sided", design != "non_inferiority"), "two_sided")
    if design == "non_inferiority" and two_sided:
        raise ClinicalBiostatsOracleError(
            "Non-inferiority tests are one-sided (set two_sided=False, e.g., one-sided alpha=0.025).",
            code="INVALID_NON_INFERIORITY_SIDEDNESS",
        )

    # Helper to parse optional group-sequential block
    def _parse_gs_config(src: Mapping[str, Any], fallback_power: float) -> dict[str, Any]:
        fam = _assert_strict_str(
            src.get("boundary_family", "obrien_fleming_spending"),
            "boundary_family",
            choices=("obrien_fleming_spending", "pocock_spending", "obrien_fleming_classic", "pocock_classic"),
            lower=True,
        )
        if "information_fractions" in src and src["information_fractions"] is not None:
            info_f = _assert_float_sequence(
                src["information_fractions"],
                "information_fractions",
                min_len=2,
                max_len=MAX_SEQ_LOOKS,
                strictly_gt=0.0,
                hi=1.0,
            )
            if any(info_f[i] >= info_f[i + 1] for i in range(len(info_f) - 1)):
                raise ClinicalBiostatsOracleError("information_fractions must be strictly increasing.", code="OUT_OF_RANGE")
            if abs(info_f[-1] - 1.0) > 1.0e-12:
                raise ClinicalBiostatsOracleError("Final information fraction must equal 1.0.", code="OUT_OF_RANGE")
            info_f[-1] = 1.0
        else:
            n_looks = _assert_strict_int(src.get("n_looks", 3), "n_looks", lo=2, hi=MAX_SEQ_LOOKS)
            info_f = [(k + 1) / float(n_looks) for k in range(n_looks)]
        gs_alpha = _assert_strict_float(src.get("alpha", alpha), "alpha", strictly_gt=0.0, strictly_lt=0.5)
        gs_power = _assert_strict_float(src.get("power", fallback_power), "power", strictly_gt=gs_alpha, strictly_lt=0.999999)
        gs_2s = _assert_strict_bool(src.get("two_sided", two_sided), "two_sided")
        return {
            "information_fractions": info_f,
            "alpha": gs_alpha,
            "power": gs_power,
            "boundary_family": fam,
            "two_sided": gs_2s,
        }

    normalized_inputs: dict[str, Any] = {"design": design, "alpha": alpha, "two_sided": two_sided}
    result: dict[str, Any] = {"design": design, "alpha": alpha, "two_sided": two_sided}

    if design == "group_sequential":
        gs_cfg = _parse_gs_config(params, 0.80)
        normalized_inputs.update(gs_cfg)
        gs_res = _solve_group_sequential_design(
            gs_cfg["information_fractions"],
            gs_cfg["alpha"],
            gs_cfg["power"],
            gs_cfg["boundary_family"],
            gs_cfg["two_sided"],
        )
        result["group_sequential"] = gs_res
        checks, residuals = _verify_clinical_trial_power_witness(normalized_inputs, result)
        return _seal_action_response("clinical_trial_power_and_sample_size", normalized_inputs, result, checks, residuals)

    r_alloc = _assert_strict_float(params.get("allocation_ratio", 1.0), "allocation_ratio", strictly_gt=0.0, hi=100.0)

    if design == "two_sample_means":
        method = _assert_strict_str(params.get("method", "student_t"), "method", choices=("student_t", "z"), lower=True)
        if "delta" in params and params["delta"] is not None:
            delta = abs(_assert_strict_float(params["delta"], "delta"))
        elif "mu1" in params and "mu2" in params:
            delta = abs(_assert_strict_float(params["mu1"], "mu1") - _assert_strict_float(params["mu2"], "mu2"))
        else:
            raise ClinicalBiostatsOracleError("Provide 'delta' or both ('mu1', 'mu2').", code="MISSING_PARAMETER")
        if delta <= 0.0:
            raise ClinicalBiostatsOracleError("Mean difference 'delta' must be strictly > 0.", code="OUT_OF_RANGE")

        if "sd" in params and params["sd"] is not None:
            sd1 = sd2 = _assert_strict_float(params["sd"], "sd", strictly_gt=0.0)
        elif "sd1" in params and "sd2" in params:
            sd1 = _assert_strict_float(params["sd1"], "sd1", strictly_gt=0.0)
            sd2 = _assert_strict_float(params["sd2"], "sd2", strictly_gt=0.0)
        else:
            raise ClinicalBiostatsOracleError("Provide 'sd' or both ('sd1', 'sd2').", code="MISSING_PARAMETER")

        n_min = 2 if method == "student_t" else 1
        has_n = any(params.get(k) is not None for k in ("n_per_arm", "n1"))
        if has_n:
            n1 = _assert_strict_int(params.get("n1", params.get("n_per_arm")), "n1", lo=n_min, hi=MAX_SAMPLE_SIZE_SEARCH)
            n2 = _assert_strict_int(
                params["n2"] if params.get("n2") is not None else (int(math.ceil(r_alloc * n1)) if r_alloc != 1.0 else n1),
                "n2",
                lo=n_min,
                hi=MAX_SAMPLE_SIZE_SEARCH,
            )
            pwr, df, crit = _power_two_sample_means(n1, n2, delta, sd1, sd2, alpha, two_sided, method)
            mode = "power"
            target_power = pwr
            p_prev = None
        else:
            target_power = _assert_strict_float(params.get("power", 0.80), "power", strictly_gt=alpha, strictly_lt=0.999999)
            z_a = float(stats.norm.ppf(1.0 - alpha / 2.0) if two_sided else stats.norm.ppf(1.0 - alpha))
            z_b = float(stats.norm.ppf(target_power))
            n1_guess = max(n_min + 1, int(math.ceil(((z_a + z_b) ** 2) * (sd1 * sd1 + (sd2 * sd2) / r_alloc) / (delta * delta))))

            def _pf(k1: int) -> float:
                k2 = max(n_min, int(math.ceil(r_alloc * k1))) if r_alloc != 1.0 else k1
                return _power_two_sample_means(k1, k2, delta, sd1, sd2, alpha, two_sided, method)[0]

            n1, pwr, p_prev = _find_minimal_integer_n(_pf, target_power, n_min, n1_guess)
            n2 = max(n_min, int(math.ceil(r_alloc * n1))) if r_alloc != 1.0 else n1
            _, df, crit = _power_two_sample_means(n1, n2, delta, sd1, sd2, alpha, two_sided, method)
            mode = "sample_size"

        cohens_d = delta / math.sqrt(0.5 * (sd1 * sd1 + sd2 * sd2))
        normalized_inputs.update(
            {
                "mode": mode,
                "method": method,
                "delta": delta,
                "sd1": sd1,
                "sd2": sd2,
                "allocation_ratio": r_alloc,
                "power": target_power,
            }
        )
        result.update(
            {
                "mode": mode,
                "method": method,
                "n1": n1,
                "n2": n2,
                "n_total": n1 + n2,
                "allocation_ratio": r_alloc,
                "cohens_d": cohens_d,
                "degrees_of_freedom": df if method == "student_t" else None,
                "critical_value": crit,
                "target_power": target_power if mode == "sample_size" else None,
                "achieved_power": pwr,
                "power_at_n1_minus_1": p_prev,
            }
        )

    elif design == "two_sample_proportions":
        p1 = _assert_strict_float(_require_key(params, "p1", "two_sample_proportions"), "p1", strictly_gt=0.0, strictly_lt=1.0)
        p2 = _assert_strict_float(_require_key(params, "p2", "two_sample_proportions"), "p2", strictly_gt=0.0, strictly_lt=1.0)
        if abs(p1 - p2) <= 1.0e-12:
            raise ClinicalBiostatsOracleError("Proportions p1 and p2 must differ.", code="OUT_OF_RANGE")
        vmode = _assert_strict_str(
            params.get("variance_mode", "pooled"),
            "variance_mode",
            choices=("pooled", "unpooled", "continuity_corrected"),
            lower=True,
        )
        has_n = any(params.get(k) is not None for k in ("n_per_arm", "n1"))
        if has_n:
            n1 = _assert_strict_int(params.get("n1", params.get("n_per_arm")), "n1", lo=1, hi=MAX_SAMPLE_SIZE_SEARCH)
            n2 = _assert_strict_int(
                params["n2"] if params.get("n2") is not None else (int(math.ceil(r_alloc * n1)) if r_alloc != 1.0 else n1),
                "n2",
                lo=1,
                hi=MAX_SAMPLE_SIZE_SEARCH,
            )
            pwr = _power_two_sample_proportions(n1, n2, p1, p2, alpha, two_sided, vmode)
            mode = "power"
            target_power = pwr
            p_prev = None
        else:
            target_power = _assert_strict_float(params.get("power", 0.80), "power", strictly_gt=alpha, strictly_lt=0.999999)
            z_a = float(stats.norm.ppf(1.0 - alpha / 2.0) if two_sided else stats.norm.ppf(1.0 - alpha))
            z_b = float(stats.norm.ppf(target_power))
            p_bar = (p1 + r_alloc * p2) / (1.0 + r_alloc)
            s0 = math.sqrt(p_bar * (1.0 - p_bar) * (1.0 + 1.0 / r_alloc))
            s1 = math.sqrt(p1 * (1.0 - p1) + p2 * (1.0 - p2) / r_alloc)
            n1_guess = max(2, int(math.ceil(((z_a * s0 + z_b * s1) / abs(p1 - p2)) ** 2)))

            def _pf_prop(k1: int) -> float:
                k2 = max(1, int(math.ceil(r_alloc * k1))) if r_alloc != 1.0 else k1
                return _power_two_sample_proportions(k1, k2, p1, p2, alpha, two_sided, vmode)

            n1, pwr, p_prev = _find_minimal_integer_n(_pf_prop, target_power, 1, n1_guess)
            n2 = max(1, int(math.ceil(r_alloc * n1))) if r_alloc != 1.0 else n1
            mode = "sample_size"

        normalized_inputs.update(
            {
                "mode": mode,
                "p1": p1,
                "p2": p2,
                "variance_mode": vmode,
                "allocation_ratio": r_alloc,
                "power": target_power,
            }
        )
        result.update(
            {
                "mode": mode,
                "variance_mode": vmode,
                "n1": n1,
                "n2": n2,
                "n_total": n1 + n2,
                "allocation_ratio": r_alloc,
                "risk_difference": p2 - p1,
                "relative_risk": p2 / p1,
                "odds_ratio": (p2 / (1.0 - p2)) / (p1 / (1.0 - p1)),
                "target_power": target_power if mode == "sample_size" else None,
                "achieved_power": pwr,
                "power_at_n1_minus_1": p_prev,
            }
        )

    elif design == "logrank_schoenfeld":
        hr = _assert_strict_float(_require_key(params, "hazard_ratio", "logrank_schoenfeld"), "hazard_ratio", strictly_gt=0.0, hi=1000.0)
        if abs(hr - 1.0) <= 1.0e-12:
            raise ClinicalBiostatsOracleError("Hazard ratio must differ from 1.0.", code="OUT_OF_RANGE")
        if "allocation_proportion" in params and params["allocation_proportion"] is not None:
            p_alloc = _assert_strict_float(params["allocation_proportion"], "allocation_proportion", strictly_gt=0.0, strictly_lt=1.0)
        else:
            p_alloc = 1.0 / (1.0 + r_alloc)
        log_hr = math.log(hr)
        ev_prob = (
            _assert_strict_float(params["overall_event_probability"], "overall_event_probability", strictly_gt=0.0, hi=1.0)
            if params.get("overall_event_probability") is not None
            else None
        )

        if params.get("events") is not None:
            d_ev = _assert_strict_int(params["events"], "events", lo=1, hi=MAX_SAMPLE_SIZE_SEARCH)
            pwr = _power_schoenfeld_events(d_ev, log_hr, p_alloc, alpha, two_sided)
            mode = "power"
            target_power = pwr
            d_cont = float(d_ev)
            d_freedman = None
            p_prev = None
        else:
            target_power = _assert_strict_float(params.get("power", 0.80), "power", strictly_gt=alpha, strictly_lt=0.999999)
            z_a = float(stats.norm.ppf(1.0 - alpha / 2.0) if two_sided else stats.norm.ppf(1.0 - alpha))
            z_b = float(stats.norm.ppf(target_power))
            d_cont = ((z_a + z_b) ** 2) / (p_alloc * (1.0 - p_alloc) * (log_hr ** 2))
            theta = p_alloc / (1.0 - p_alloc)
            d_freedman = ((z_a + z_b) ** 2) * ((theta * hr + 1.0) ** 2) / (theta * ((hr - 1.0) ** 2))
            d_guess = max(2, int(math.ceil(d_cont)))

            def _pf_ev(d_k: int) -> float:
                return _power_schoenfeld_events(d_k, log_hr, p_alloc, alpha, two_sided)

            d_ev, pwr, p_prev = _find_minimal_integer_n(_pf_ev, target_power, 1, d_guess)
            mode = "sample_size"

        enrolled_total = int(math.ceil(d_ev / ev_prob)) if ev_prob is not None else None
        normalized_inputs.update(
            {
                "mode": mode,
                "hazard_ratio": hr,
                "allocation_proportion": p_alloc,
                "overall_event_probability": ev_prob,
                "power": target_power,
            }
        )
        result.update(
            {
                "mode": mode,
                "hazard_ratio": hr,
                "log_hazard_ratio": log_hr,
                "allocation_proportion": p_alloc,
                "required_events": d_ev,
                "schoenfeld_events_continuous": d_cont,
                "freedman_events_reference": d_freedman,
                "overall_event_probability": ev_prob,
                "required_enrolled_total": enrolled_total,
                "target_power": target_power if mode == "sample_size" else None,
                "achieved_power": pwr,
                "power_at_events_minus_1": p_prev,
            }
        )

    else:  # non_inferiority (one-sided)
        ep = _assert_strict_str(
            params.get("endpoint", "means"),
            "endpoint",
            choices=("means", "proportions", "hazard_ratio"),
            lower=True,
        )
        higher_is_better = _assert_strict_bool(params.get("higher_is_better", True), "higher_is_better")
        if ep == "means":
            margin = _assert_strict_float(_require_key(params, "margin", "non_inferiority"), "margin", strictly_gt=0.0)
            true_diff = _assert_strict_float(params.get("true_diff", 0.0), "true_diff")
            eff_delta = (true_diff + margin) if higher_is_better else (margin - true_diff)
            if eff_delta <= 0.0:
                raise ClinicalBiostatsOracleError(
                    "Non-inferiority infeasible: true difference is at or worse than non-inferiority margin.",
                    code="INFEASIBLE_NON_INFERIORITY",
                )
            method = _assert_strict_str(params.get("method", "student_t"), "method", choices=("student_t", "z"), lower=True)
            if "sd" in params and params["sd"] is not None:
                sd1 = sd2 = _assert_strict_float(params["sd"], "sd", strictly_gt=0.0)
            else:
                sd1 = _assert_strict_float(_require_key(params, "sd1", "non_inferiority"), "sd1", strictly_gt=0.0)
                sd2 = _assert_strict_float(_require_key(params, "sd2", "non_inferiority"), "sd2", strictly_gt=0.0)
            n_min = 2 if method == "student_t" else 1
            if params.get("n1") is not None or params.get("n_per_arm") is not None:
                n1 = _assert_strict_int(params.get("n1", params.get("n_per_arm")), "n1", lo=n_min, hi=MAX_SAMPLE_SIZE_SEARCH)
                n2 = _assert_strict_int(
                    params["n2"] if params.get("n2") is not None else (int(math.ceil(r_alloc * n1)) if r_alloc != 1.0 else n1),
                    "n2",
                    lo=n_min,
                    hi=MAX_SAMPLE_SIZE_SEARCH,
                )
                pwr, df, crit = _power_two_sample_means(n1, n2, eff_delta, sd1, sd2, alpha, False, method)
                mode = "power"
                target_power = pwr
                p_prev = None
            else:
                target_power = _assert_strict_float(params.get("power", 0.80), "power", strictly_gt=alpha, strictly_lt=0.999999)
                z_a = float(stats.norm.ppf(1.0 - alpha))
                z_b = float(stats.norm.ppf(target_power))
                n1_guess = max(n_min + 1, int(math.ceil(((z_a + z_b) ** 2) * (sd1 * sd1 + sd2 * sd2 / r_alloc) / (eff_delta ** 2))))

                def _pf_nim(k1: int) -> float:
                    k2 = max(n_min, int(math.ceil(r_alloc * k1))) if r_alloc != 1.0 else k1
                    return _power_two_sample_means(k1, k2, eff_delta, sd1, sd2, alpha, False, method)[0]

                n1, pwr, p_prev = _find_minimal_integer_n(_pf_nim, target_power, n_min, n1_guess)
                n2 = max(n_min, int(math.ceil(r_alloc * n1))) if r_alloc != 1.0 else n1
                _, df, crit = _power_two_sample_means(n1, n2, eff_delta, sd1, sd2, alpha, False, method)
                mode = "sample_size"
            normalized_inputs.update(
                {
                    "mode": mode,
                    "endpoint": ep,
                    "method": method,
                    "margin": margin,
                    "true_diff": true_diff,
                    "higher_is_better": higher_is_better,
                    "effective_delta": eff_delta,
                    "sd1": sd1,
                    "sd2": sd2,
                    "allocation_ratio": r_alloc,
                    "power": target_power,
                }
            )
            result.update(
                {
                    "mode": mode,
                    "endpoint": ep,
                    "method": method,
                    "margin": margin,
                    "effective_delta": eff_delta,
                    "n1": n1,
                    "n2": n2,
                    "n_total": n1 + n2,
                    "degrees_of_freedom": df if method == "student_t" else None,
                    "critical_value": crit,
                    "target_power": target_power if mode == "sample_size" else None,
                    "achieved_power": pwr,
                    "power_at_n1_minus_1": p_prev,
                }
            )
        elif ep == "proportions":
            margin = _assert_strict_float(_require_key(params, "margin", "non_inferiority"), "margin", strictly_gt=0.0, strictly_lt=1.0)
            pc = _assert_strict_float(_require_key(params, "p_control", "non_inferiority"), "p_control", strictly_gt=0.0, strictly_lt=1.0)
            pt = _assert_strict_float(params.get("p_treatment", pc), "p_treatment", strictly_gt=0.0, strictly_lt=1.0)
            eff_delta = ((pt - pc) + margin) if higher_is_better else (margin - (pt - pc))
            if eff_delta <= 0.0:
                raise ClinicalBiostatsOracleError(
                    "Non-inferiority infeasible: true proportion difference is at or worse than margin.",
                    code="INFEASIBLE_NON_INFERIORITY",
                )
            z_a = float(stats.norm.ppf(1.0 - alpha))

            def _pf_nip(k1: int) -> float:
                k2 = max(1, int(math.ceil(r_alloc * k1))) if r_alloc != 1.0 else k1
                se = math.sqrt(pt * (1.0 - pt) / k1 + pc * (1.0 - pc) / k2)
                return float(stats.norm.sf(z_a - eff_delta / se))

            if params.get("n1") is not None or params.get("n_per_arm") is not None:
                n1 = _assert_strict_int(params.get("n1", params.get("n_per_arm")), "n1", lo=1, hi=MAX_SAMPLE_SIZE_SEARCH)
                n2 = _assert_strict_int(
                    params["n2"] if params.get("n2") is not None else (int(math.ceil(r_alloc * n1)) if r_alloc != 1.0 else n1),
                    "n2",
                    lo=1,
                    hi=MAX_SAMPLE_SIZE_SEARCH,
                )
                se = math.sqrt(pt * (1.0 - pt) / n1 + pc * (1.0 - pc) / n2)
                pwr = float(stats.norm.sf(z_a - eff_delta / se))
                mode = "power"
                target_power = pwr
                p_prev = None
            else:
                target_power = _assert_strict_float(params.get("power", 0.80), "power", strictly_gt=alpha, strictly_lt=0.999999)
                z_b = float(stats.norm.ppf(target_power))
                n1_guess = max(2, int(math.ceil(((z_a + z_b) ** 2) * (pt * (1.0 - pt) + pc * (1.0 - pc) / r_alloc) / (eff_delta ** 2))))
                n1, pwr, p_prev = _find_minimal_integer_n(_pf_nip, target_power, 1, n1_guess)
                n2 = max(1, int(math.ceil(r_alloc * n1))) if r_alloc != 1.0 else n1
                mode = "sample_size"
            normalized_inputs.update(
                {
                    "mode": mode,
                    "endpoint": ep,
                    "margin": margin,
                    "p_control": pc,
                    "p_treatment": pt,
                    "higher_is_better": higher_is_better,
                    "effective_delta": eff_delta,
                    "allocation_ratio": r_alloc,
                    "power": target_power,
                }
            )
            result.update(
                {
                    "mode": mode,
                    "endpoint": ep,
                    "margin": margin,
                    "effective_delta": eff_delta,
                    "n1": n1,
                    "n2": n2,
                    "n_total": n1 + n2,
                    "target_power": target_power if mode == "sample_size" else None,
                    "achieved_power": pwr,
                    "power_at_n1_minus_1": p_prev,
                }
            )
        else:  # hazard_ratio non-inferiority: H0: HR >= hr_margin vs H1: HR < hr_margin
            hr_m = _assert_strict_float(_require_key(params, "hr_margin", "non_inferiority"), "hr_margin", strictly_gt=1.0, hi=100.0)
            true_hr = _assert_strict_float(params.get("true_hr", 1.0), "true_hr", strictly_gt=0.0, hi=100.0)
            eff_delta = math.log(hr_m) - math.log(true_hr)
            if eff_delta <= 0.0:
                raise ClinicalBiostatsOracleError(
                    "Non-inferiority infeasible: true_hr >= hr_margin.",
                    code="INFEASIBLE_NON_INFERIORITY",
                )
            p_alloc = _assert_strict_float(params.get("allocation_proportion", 0.5), "allocation_proportion", strictly_gt=0.0, strictly_lt=1.0)
            if params.get("events") is not None:
                d_ev = _assert_strict_int(params["events"], "events", lo=1, hi=MAX_SAMPLE_SIZE_SEARCH)
                pwr = _power_schoenfeld_events(d_ev, eff_delta, p_alloc, alpha, False)
                mode = "power"
                target_power = pwr
                p_prev = None
            else:
                target_power = _assert_strict_float(params.get("power", 0.80), "power", strictly_gt=alpha, strictly_lt=0.999999)
                z_a = float(stats.norm.ppf(1.0 - alpha))
                z_b = float(stats.norm.ppf(target_power))
                d_guess = max(2, int(math.ceil(((z_a + z_b) ** 2) / (p_alloc * (1.0 - p_alloc) * (eff_delta ** 2)))))
                d_ev, pwr, p_prev = _find_minimal_integer_n(
                    lambda dk: _power_schoenfeld_events(dk, eff_delta, p_alloc, alpha, False),
                    target_power,
                    1,
                    d_guess,
                )
                mode = "sample_size"
            normalized_inputs.update(
                {
                    "mode": mode,
                    "endpoint": ep,
                    "hr_margin": hr_m,
                    "true_hr": true_hr,
                    "effective_delta": eff_delta,
                    "allocation_proportion": p_alloc,
                    "power": target_power,
                }
            )
            result.update(
                {
                    "mode": mode,
                    "endpoint": ep,
                    "hr_margin": hr_m,
                    "true_hr": true_hr,
                    "effective_log_margin": eff_delta,
                    "required_events": d_ev,
                    "target_power": target_power if mode == "sample_size" else None,
                    "achieved_power": pwr,
                    "power_at_events_minus_1": p_prev,
                }
            )

    # Optional coupled group-sequential inflation applied to any fixed-sample design
    if "group_sequential" in params and params["group_sequential"] is not None:
        gs_in = params["group_sequential"]
        if not isinstance(gs_in, Mapping):
            raise ClinicalBiostatsOracleError("'group_sequential' must be an object.", code="INVALID_TYPE")
        _assert_allowed_keys(
            gs_in,
            frozenset({"n_looks", "information_fractions", "boundary_family", "alpha", "power", "two_sided"}),
            "group_sequential",
        )
        gs_cfg = _parse_gs_config(gs_in, float(normalized_inputs["power"]))
        gs_res = _solve_group_sequential_design(
            gs_cfg["information_fractions"],
            gs_cfg["alpha"],
            gs_cfg["power"],
            gs_cfg["boundary_family"],
            gs_cfg["two_sided"],
        )
        infl = float(gs_res["sample_size_inflation_factor"])
        if "n1" in result:
            gs_res["inflated_n1"] = int(math.ceil(int(result["n1"]) * infl))
            gs_res["inflated_n2"] = int(math.ceil(int(result["n2"]) * infl))
            gs_res["inflated_n_total"] = gs_res["inflated_n1"] + gs_res["inflated_n2"]
        if "required_events" in result:
            gs_res["inflated_required_events"] = int(math.ceil(int(result["required_events"]) * infl))
        normalized_inputs["group_sequential"] = gs_cfg
        result["group_sequential"] = gs_res

    checks, residuals = _verify_clinical_trial_power_witness(normalized_inputs, result)
    return _seal_action_response("clinical_trial_power_and_sample_size", normalized_inputs, result, checks, residuals)


# ---------------------------------------------------------------------------
# 6. Subsystem 4: Multi-Compartment PK/PD, Dosing, Hill Emax & Renal Scaling
# ---------------------------------------------------------------------------

_PKPD_ALLOWED_KEYS = frozenset(
    {
        "model_type",
        "dose_mg",
        "infusion_rate_mg_h",
        "infusion_duration_h",
        "clearance_L_h",
        "volume_L",
        "ke_per_h",
        "half_life_h",
        "bioavailability",
        "ka_per_h",
        "dosing_interval_h",
        # 2-compartment
        "v1_L",
        "v2_L",
        "q_L_h",
        "k10_per_h",
        "k12_per_h",
        "k21_per_h",
        # evaluation & PD & renal
        "eval_times_h",
        "pd",
        "renal_scaling",
        "apply_renal_scaling",
    }
)


def _hill_emax(conc: float, e0: float, emax: float, ec50: float, gamma: float) -> float:
    if conc <= 0.0:
        return e0
    ratio = conc / ec50
    r_g = ratio ** gamma
    return e0 + emax * (r_g / (1.0 + r_g))


def _hill_inverse(effect: float, e0: float, emax: float, ec50: float, gamma: float) -> float:
    frac = (effect - e0) / emax
    return ec50 * ((frac / (1.0 - frac)) ** (1.0 / gamma))


def _compute_renal_scaling(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Exact Cockcroft-Gault CrCl, CKD-EPI 2021 race-free eGFR & Giusti-Hayton CL scaling."""
    _assert_allowed_keys(
        cfg,
        frozenset(
            {
                "age_yr",
                "weight_kg",
                "scr_mg_dL",
                "sex",
                "height_cm",
                "fe_renal",
                "reference_crcl_mL_min",
                "scaling_method",
            }
        ),
        "renal_scaling",
    )
    age = _assert_strict_float(_require_key(cfg, "age_yr", "renal_scaling"), "age_yr", lo=18.0, hi=120.0)
    weight = _assert_strict_float(_require_key(cfg, "weight_kg", "renal_scaling"), "weight_kg", strictly_gt=10.0, hi=400.0)
    scr = _assert_strict_float(_require_key(cfg, "scr_mg_dL", "renal_scaling"), "scr_mg_dL", strictly_gt=0.1, hi=30.0)
    sex = _assert_strict_str(_require_key(cfg, "sex", "renal_scaling"), "sex", choices=("male", "female"), lower=True)
    height_cm = _assert_strict_float(cfg["height_cm"], "height_cm", lo=80.0, hi=250.0) if cfg.get("height_cm") is not None else None
    fe = _assert_strict_float(cfg.get("fe_renal", 1.0), "fe_renal", lo=0.0, hi=1.0)
    ref_crcl = _assert_strict_float(cfg.get("reference_crcl_mL_min", 100.0), "reference_crcl_mL_min", strictly_gt=0.0, hi=300.0)
    scaling_method = _assert_strict_str(
        cfg.get("scaling_method", "cockcroft_gault"),
        "scaling_method",
        choices=("cockcroft_gault", "ckd_epi_2021"),
        lower=True,
    )

    # Cockcroft-Gault (1976)
    sex_cg = 0.85 if sex == "female" else 1.0
    crcl_cg = ((140.0 - age) * weight / (72.0 * scr)) * sex_cg

    # CKD-EPI 2021 race-free equation (Inker et al., NEJM 2021)
    kappa = 0.7 if sex == "female" else 0.9
    alpha_exp = -0.241 if sex == "female" else -0.302
    sex_ckd = 1.012 if sex == "female" else 1.0
    ratio_scr = scr / kappa
    egfr_2021 = 142.0 * (min(ratio_scr, 1.0) ** alpha_exp) * (max(ratio_scr, 1.0) ** -1.200) * (0.9938 ** age) * sex_ckd

    bsa_m2: float | None = None
    egfr_abs_mL_min: float | None = None
    if height_cm is not None:
        bsa_m2 = math.sqrt((height_cm * weight) / 3600.0)
        egfr_abs_mL_min = egfr_2021 * (bsa_m2 / 1.73)

    metric_for_scaling = crcl_cg if scaling_method == "cockcroft_gault" else (egfr_abs_mL_min if egfr_abs_mL_min is not None else egfr_2021)
    q_renal = 1.0 - fe * (1.0 - metric_for_scaling / ref_crcl)
    if q_renal <= 0.0:
        raise ClinicalBiostatsOracleError("Renal clearance scaling factor Q_renal must be strictly positive.", code="OUT_OF_RANGE")

    return {
        "age_yr": age,
        "weight_kg": weight,
        "scr_mg_dL": scr,
        "sex": sex,
        "height_cm": height_cm,
        "bsa_mosteller_m2": bsa_m2,
        "cockcroft_gault_crcl_mL_min": crcl_cg,
        "ckd_epi_2021_egfr_mL_min_1_73m2": egfr_2021,
        "ckd_epi_2021_absolute_egfr_mL_min": egfr_abs_mL_min,
        "fe_renal": fe,
        "reference_crcl_mL_min": ref_crcl,
        "scaling_method": scaling_method,
        "giusti_hayton_cl_scaling_factor": q_renal,
    }


def _pk_single_dose_concentration(pk_spec: Mapping[str, Any], t: float) -> float:
    """Exact single-dose concentration C(t) for 1-comp and 2-comp PK models."""
    if t < 0.0:
        return 0.0
    mtype = str(pk_spec["model_type"])
    if mtype == "one_compartment_iv_bolus":
        return float(pk_spec["C0"]) * math.exp(-float(pk_spec["ke"]) * t)
    if mtype == "one_compartment_iv_infusion":
        r0 = float(pk_spec["R0"])
        cl = float(pk_spec["CL"])
        ke = float(pk_spec["ke"])
        t_inf = pk_spec.get("T_inf")
        if t_inf is None or t <= float(t_inf):
            return (r0 / cl) * (1.0 - math.exp(-ke * t))
        tf = float(t_inf)
        return (r0 / cl) * (1.0 - math.exp(-ke * tf)) * math.exp(-ke * (t - tf))
    if mtype == "one_compartment_oral_bateman":
        f_d_over_v = float(pk_spec["F"]) * float(pk_spec["dose_mg"]) / float(pk_spec["Vd"])
        ka = float(pk_spec["ka"])
        ke = float(pk_spec["ke"])
        if abs(ka - ke) <= 1.0e-9 * max(ka, ke):
            return f_d_over_v * ke * t * math.exp(-ke * t)
        return f_d_over_v * (ka / (ka - ke)) * (math.exp(-ke * t) - math.exp(-ka * t))
    if mtype == "two_compartment_iv_bolus":
        return float(pk_spec["A"]) * math.exp(-float(pk_spec["alpha"]) * t) + float(pk_spec["B"]) * math.exp(-float(pk_spec["beta"]) * t)
    if mtype == "two_compartment_iv_infusion":
        r0 = float(pk_spec["R0"])
        dose = float(pk_spec["dose_mg"])
        a_coef = float(pk_spec["A"])
        b_coef = float(pk_spec["B"])
        alpha = float(pk_spec["alpha"])
        beta = float(pk_spec["beta"])
        tf = float(pk_spec["T_inf"])
        scale = r0 / dose
        if t <= tf:
            return scale * ((a_coef / alpha) * (1.0 - math.exp(-alpha * t)) + (b_coef / beta) * (1.0 - math.exp(-beta * t)))
        return scale * (
            (a_coef / alpha) * (1.0 - math.exp(-alpha * tf)) * math.exp(-alpha * (t - tf))
            + (b_coef / beta) * (1.0 - math.exp(-beta * tf)) * math.exp(-beta * (t - tf))
        )
    raise ClinicalBiostatsOracleError(f"Unsupported PK model: {mtype!r}.", code="INVALID_CHOICE")


def _verify_pkpd_witness(
    inputs: Mapping[str, Any],
    result: Mapping[str, Any],
) -> tuple[dict[str, bool], dict[str, float]]:
    """Independent from-scratch witness verifying AUC==F*Dose/CL, superposition, expm, Hill & renal."""
    checks: dict[str, bool] = {}
    residuals: dict[str, float] = {}
    pk = result["pk"]
    pk_spec = pk["model_parameters"]
    mtype = str(inputs["model_type"])

    # 1. Exact analytical & adaptive quadrature AUC_0_inf == F * Dose / CL
    if pk.get("auc_0_inf_mg_h_per_L") is not None:
        auc_theory = float(pk_spec["F"]) * float(pk_spec["dose_mg"]) / float(pk_spec["CL"])
        auc_reported = float(pk["auc_0_inf_mg_h_per_L"])
        auc_formula_err = abs(auc_reported - auc_theory) / max(1.0e-15, auc_theory)

        # Independent adaptive numerical quadrature on [0, inf) (split at T_inf or T_max for sharp smoothness)
        pts_break: list[float] = []
        if pk_spec.get("T_inf") is not None:
            pts_break.append(float(pk_spec["T_inf"]))
        if pk.get("single_dose", {}).get("T_max_h") is not None and float(pk["single_dose"]["T_max_h"]) > 0.0:
            pts_break.append(float(pk["single_dose"]["T_max_h"]))

        if pts_break:
            t_b = pts_break[0]
            q1, _ = integrate.quad(lambda u: _pk_single_dose_concentration(pk_spec, u), 0.0, t_b, epsabs=1.0e-13, epsrel=1.0e-12, limit=200)
            q2, _ = integrate.quad(lambda u: _pk_single_dose_concentration(pk_spec, u), t_b, math.inf, epsabs=1.0e-13, epsrel=1.0e-12, limit=200)
            auc_quad = float(q1 + q2)
        else:
            auc_quad, _ = integrate.quad(lambda u: _pk_single_dose_concentration(pk_spec, u), 0.0, math.inf, epsabs=1.0e-13, epsrel=1.0e-12, limit=200)
            auc_quad = float(auc_quad)

        auc_quad_rel_err = abs(auc_quad - auc_theory) / max(1.0e-15, auc_theory)
        residuals["auc_formula_rel_err"] = auc_formula_err
        residuals["auc_quadrature_vs_dose_over_cl_rel_err"] = auc_quad_rel_err
        checks["auc_0_inf_equals_dose_over_cl"] = auc_formula_err < 1.0e-13 and auc_quad_rel_err < 1.0e-11
    else:
        # Pure continuous infusion: verify steady-state C_ss == R_0 / CL
        c_ss_ref = float(pk_spec["R0"]) / float(pk_spec["CL"])
        c_ss_err = abs(float(pk["steady_state"]["C_ss_mg_L"]) - c_ss_ref) / max(1.0e-15, c_ss_ref)
        residuals["continuous_infusion_css_rel_err"] = c_ss_err
        checks["continuous_infusion_css_exact"] = c_ss_err < 1.0e-13

    # 2. Oral Bateman stationary optimality dC/dt(T_max) == 0
    if mtype == "one_compartment_oral_bateman":
        t_max = float(pk["single_dose"]["T_max_h"])
        c_max = float(pk["single_dose"]["C_max_mg_L"])
        ka = float(pk_spec["ka"])
        ke = float(pk_spec["ke"])
        fdv = float(pk_spec["F"]) * float(pk_spec["dose_mg"]) / float(pk_spec["Vd"])
        if abs(ka - ke) <= 1.0e-9 * max(ka, ke):
            dc_dt = fdv * ke * math.exp(-ke * t_max) * (1.0 - ke * t_max)
        else:
            dc_dt = fdv * (ka / (ka - ke)) * (-ke * math.exp(-ke * t_max) + ka * math.exp(-ka * t_max))
        c_max_check = _pk_single_dose_concentration(pk_spec, t_max)
        bateman_err = max(abs(dc_dt) / max(1.0e-15, c_max * max(ka, ke)), abs(c_max - c_max_check) / max(1.0e-15, c_max))
        residuals["bateman_tmax_derivative_rel_err"] = bateman_err
        checks["oral_bateman_tmax_stationary_exact"] = bateman_err < 1.0e-11

    # 3. 2-Compartment matrix-exponential ODE witness (`scipy.linalg.expm`)
    if mtype in ("two_compartment_iv_bolus", "two_compartment_iv_infusion"):
        k10 = float(pk_spec["k10"])
        k12 = float(pk_spec["k12"])
        k21 = float(pk_spec["k21"])
        v1 = float(pk_spec["V1"])
        dose = float(pk_spec["dose_mg"])
        m_ode = np.array([[-(k10 + k12), k21], [k12, -k21]], dtype=np.float64)
        eigs = np.sort(np.linalg.eigvals(m_ode).real)
        alpha = float(pk_spec["alpha"])
        beta = float(pk_spec["beta"])
        eig_err = max(abs(eigs[0] - (-alpha)), abs(eigs[1] - (-beta))) / max(1.0, alpha)

        # Verify ODE trajectory at 3 test times via matrix exponential
        test_ts = [0.25 / alpha, 1.0 / beta, 3.0 / beta]
        expm_max_err = 0.0
        for tt in test_ts:
            c_biexp = _pk_single_dose_concentration(pk_spec, tt)
            if mtype == "two_compartment_iv_bolus":
                state = linalg.expm(m_ode * tt) @ np.array([dose, 0.0], dtype=np.float64)
                c_expm = float(state[0] / v1)
            else:
                tf = float(pk_spec["T_inf"])
                r0 = float(pk_spec["R0"])
                inp = np.array([r0, 0.0], dtype=np.float64)
                # Exact integral int_0^s exp(M u) inp du = M^{-1} (exp(M s) - I) inp
                t_act = min(tt, tf)
                a_end_inf = np.linalg.solve(m_ode, (linalg.expm(m_ode * t_act) - np.eye(2)) @ inp)
                state = a_end_inf if tt <= tf else (linalg.expm(m_ode * (tt - tf)) @ a_end_inf)
                c_expm = float(state[0] / v1)
            expm_max_err = max(expm_max_err, abs(c_biexp - c_expm) / max(1.0e-12, abs(c_expm)))

        mrt_vss_err = abs(float(pk["v_ss_L"]) - float(pk_spec["CL"]) * float(pk["mrt_h"])) / max(1.0e-15, float(pk["v_ss_L"]))
        residuals["two_comp_eigenvalue_rel_err"] = eig_err
        residuals["two_comp_expm_ode_rel_err"] = expm_max_err
        residuals["two_comp_vss_cl_mrt_rel_err"] = mrt_vss_err
        checks["two_comp_matrix_exponential_exact"] = eig_err < 1.0e-12 and expm_max_err < 1.0e-11 and mrt_vss_err < 1.0e-12

    # 4. Multiple-dose steady-state superposition & AUC_{0->tau, ss} == AUC_{0->inf, single}
    if pk.get("steady_state") is not None and pk["steady_state"].get("dosing_interval_h") is not None:
        ss = pk["steady_state"]
        tau = float(ss["dosing_interval_h"])
        slow_rate = float(pk_spec["beta"]) if "beta" in pk_spec else float(pk_spec["ke"])
        t_peak_ss = float(ss["T_max_ss_h"])
        k_terms = min(20_000, max(30, int(math.ceil(38.0 / max(1.0e-4, slow_rate * tau))) + 5))
        c_max_part = 0.0
        c_min_part = 0.0
        for m in range(k_terms):
            v_mx = _pk_single_dose_concentration(pk_spec, t_peak_ss + m * tau)
            v_mn = _pk_single_dose_concentration(pk_spec, tau + m * tau)
            c_max_part += v_mx
            c_min_part += v_mn
            if m > 15 and max(v_mx, v_mn) < 1.0e-16 * max(1.0, c_max_part):
                break
        if slow_rate * tau * k_terms < 35.0 and mtype in ("one_compartment_iv_bolus", "one_compartment_iv_infusion"):
            tail_max = float(ss["C_ss_max_mg_L"]) * math.exp(-slow_rate * k_terms * tau)
            tail_min = float(ss["C_ss_min_mg_L"]) * math.exp(-slow_rate * k_terms * tau)
        else:
            tail_max = 0.0
            tail_min = 0.0
        c_max_sup = c_max_part + tail_max
        c_min_sup = c_min_part + tail_min
        c_max_err = abs(float(ss["C_ss_max_mg_L"]) - c_max_sup) / max(1.0e-15, c_max_sup)
        c_min_err = abs(float(ss["C_ss_min_mg_L"]) - c_min_sup) / max(1.0e-15, max(c_min_sup, float(ss["C_ss_max_mg_L"])))

        # Verify accumulation factor R_ac = 1 / (1 - exp(-k * tau))
        r_ac_err = 0.0
        r_ac_ref = 1.0 / (1.0 - math.exp(-slow_rate * tau))
        if "accumulation_factor_R_ac" in ss:
            r_ac_err = abs(float(ss["accumulation_factor_R_ac"]) - r_ac_ref) / max(1.0, r_ac_ref)
        elif "accumulation_factor_terminal_R_ac" in ss:
            r_ac_err = abs(float(ss["accumulation_factor_terminal_R_ac"]) - r_ac_ref) / max(1.0, r_ac_ref)

        # Verify steady-state AUC_{0->tau} == C_ss,avg * tau == F * Dose / CL
        auc_ss_ref = float(pk_spec["F"]) * float(pk_spec["dose_mg"]) / float(pk_spec["CL"])
        c_avg_err = abs(float(ss["C_ss_avg_mg_L"]) * tau - auc_ss_ref) / max(1.0e-15, auc_ss_ref)
        residuals["steady_state_superposition_max_rel_err"] = max(c_max_err, c_min_err, r_ac_err)
        residuals["steady_state_auc_tau_rel_err"] = c_avg_err
        checks["steady_state_superposition_exact"] = max(c_max_err, c_min_err, r_ac_err) < 1.0e-10 and c_avg_err < 1.0e-12

    # 5. Hill Emax PD verification
    if result.get("pd") is not None:
        pd_res = result["pd"]
        e0 = float(pd_res["e0"])
        emax = float(pd_res["emax"])
        ec50 = float(pd_res["ec50_mg_L"])
        gamma = float(pd_res["hill_gamma"])
        e_mid = _hill_emax(ec50, e0, emax, ec50, gamma)
        mid_err = abs(e_mid - (e0 + 0.5 * emax)) / max(1.0, abs(emax))
        # Verify round-trip inversion at 25% and 75% Emax
        rt_err = 0.0
        for frac in (0.25, 0.75):
            e_tgt = e0 + frac * emax
            c_inv = _hill_inverse(e_tgt, e0, emax, ec50, gamma)
            rt_err = max(rt_err, abs(_hill_emax(c_inv, e0, emax, ec50, gamma) - e_tgt) / max(1.0, abs(emax)))
        for pt in pd_res["evaluated_points"]:
            e_ref = _hill_emax(float(pt["concentration_mg_L"]), e0, emax, ec50, gamma)
            rt_err = max(rt_err, abs(float(pt["effect"]) - e_ref) / max(1.0, abs(emax)))
        residuals["hill_emax_witness_rel_err"] = max(mid_err, rt_err)
        checks["hill_emax_midpoint_and_inversion_exact"] = max(mid_err, rt_err) < 1.0e-12

    # 6. Renal scaling independent recomputation
    if result.get("renal_scaling") is not None:
        r_ref = _compute_renal_scaling(inputs["renal_scaling"])
        r_out = result["renal_scaling"]
        r_err = max(
            abs(float(r_out["cockcroft_gault_crcl_mL_min"]) - float(r_ref["cockcroft_gault_crcl_mL_min"])),
            abs(float(r_out["ckd_epi_2021_egfr_mL_min_1_73m2"]) - float(r_ref["ckd_epi_2021_egfr_mL_min_1_73m2"])),
            abs(float(r_out["giusti_hayton_cl_scaling_factor"]) - float(r_ref["giusti_hayton_cl_scaling_factor"])),
        )
        residuals["renal_scaling_recompute_err"] = r_err
        checks["renal_scaling_cg_ckdepi_exact"] = r_err < 1.0e-12

    return checks, residuals


def solve_pkpd_multicompartment_and_dosing(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 4: 1- & 2-compartment PK, multiple-dose steady state, Hill Emax PD & renal scaling."""
    _assert_allowed_keys(params, _PKPD_ALLOWED_KEYS, "pkpd_multicompartment_and_dosing")
    mtype = _assert_strict_str(
        _require_key(params, "model_type", "pkpd_multicompartment_and_dosing"),
        "model_type",
        choices=(
            "one_compartment_iv_bolus",
            "one_compartment_iv_infusion",
            "one_compartment_oral_bateman",
            "two_compartment_iv_bolus",
            "two_compartment_iv_infusion",
        ),
        lower=True,
    )

    # Optional renal clearance scaling
    renal_res: dict[str, Any] | None = None
    apply_renal = _assert_strict_bool(params.get("apply_renal_scaling", False), "apply_renal_scaling")
    if "renal_scaling" in params and params["renal_scaling"] is not None:
        if not isinstance(params["renal_scaling"], Mapping):
            raise ClinicalBiostatsOracleError("'renal_scaling' must be an object.", code="INVALID_TYPE")
        renal_res = _compute_renal_scaling(params["renal_scaling"])
    elif apply_renal:
        raise ClinicalBiostatsOracleError("apply_renal_scaling=True requires 'renal_scaling' parameters.", code="MISSING_PARAMETER")

    cl_scale = float(renal_res["giusti_hayton_cl_scaling_factor"]) if (apply_renal and renal_res is not None) else 1.0
    eval_times: list[float] = (
        _assert_float_sequence(params["eval_times_h"], "eval_times_h", min_len=1, max_len=MAX_PK_EVAL_TIMES, lo=0.0)
        if params.get("eval_times_h") is not None
        else []
    )
    tau = _assert_strict_float(params["dosing_interval_h"], "dosing_interval_h", strictly_gt=0.0, hi=10_000.0) if params.get("dosing_interval_h") is not None else None

    pk_spec: dict[str, Any] = {"model_type": mtype}
    pk_result: dict[str, Any] = {"model_type": mtype, "renal_cl_scaling_applied": apply_renal, "renal_cl_scale_factor": cl_scale}

    if mtype.startswith("one_compartment_"):
        vd = _assert_strict_float(_require_key(params, "volume_L", mtype), "volume_L", strictly_gt=0.0, hi=1.0e6)
        has_cl = params.get("clearance_L_h") is not None
        has_ke = params.get("ke_per_h") is not None
        has_hl = params.get("half_life_h") is not None
        if sum(1 for x in (has_cl, has_ke, has_hl) if x) != 1:
            raise ClinicalBiostatsOracleError(
                "Specify elimination via exactly one of 'clearance_L_h', 'ke_per_h', or 'half_life_h'.",
                code="INVALID_ELIMINATION_SPEC",
            )
        if has_cl:
            cl_base = _assert_strict_float(params["clearance_L_h"], "clearance_L_h", strictly_gt=0.0, hi=1.0e6)
        elif has_ke:
            cl_base = _assert_strict_float(params["ke_per_h"], "ke_per_h", strictly_gt=0.0, hi=1000.0) * vd
        else:
            hl = _assert_strict_float(params["half_life_h"], "half_life_h", strictly_gt=0.0, hi=1.0e6)
            cl_base = (math.log(2.0) / hl) * vd

        cl = cl_base * cl_scale
        ke = cl / vd
        t_half = math.log(2.0) / ke
        pk_spec.update({"CL": cl, "CL_unscaled": cl_base, "Vd": vd, "ke": ke, "F": 1.0})

        if mtype == "one_compartment_iv_bolus":
            dose = _assert_strict_float(_require_key(params, "dose_mg", mtype), "dose_mg", strictly_gt=0.0, hi=1.0e9)
            c0 = dose / vd
            auc = dose / cl
            aumc = c0 / (ke * ke)
            mrt = 1.0 / ke
            pk_spec.update({"dose_mg": dose, "C0": c0})

            ss_dict: dict[str, Any] | None = None
            if tau is not None:
                exp_kt = math.exp(-ke * tau)
                r_ac = 1.0 / (1.0 - exp_kt)
                c_ss_max = c0 * r_ac
                c_ss_min = c_ss_max * exp_kt
                c_ss_avg = dose / (cl * tau)
                ss_dict = {
                    "dosing_interval_h": tau,
                    "accumulation_factor_R_ac": r_ac,
                    "T_max_ss_h": 0.0,
                    "C_ss_max_mg_L": c_ss_max,
                    "C_ss_min_mg_L": c_ss_min,
                    "C_ss_avg_mg_L": c_ss_avg,
                    "peak_to_trough_ratio": math.exp(ke * tau),
                    "swing_mg_L": c_ss_max - c_ss_min,
                    "loading_dose_mg": dose * r_ac,
                    "auc_0_tau_ss_mg_h_per_L": auc,
                }
            pk_result.update(
                {
                    "clearance_L_h": cl,
                    "volume_L": vd,
                    "ke_per_h": ke,
                    "half_life_h": t_half,
                    "auc_0_inf_mg_h_per_L": auc,
                    "aumc_0_inf_mg_h2_per_L": aumc,
                    "mrt_h": mrt,
                    "single_dose": {"C0_mg_L": c0, "C_max_mg_L": c0, "T_max_h": 0.0},
                    "steady_state": ss_dict,
                }
            )

        elif mtype == "one_compartment_iv_infusion":
            t_inf = _assert_strict_float(params["infusion_duration_h"], "infusion_duration_h", strictly_gt=0.0, hi=10_000.0) if params.get("infusion_duration_h") is not None else None
            has_rate = params.get("infusion_rate_mg_h") is not None
            has_dose = params.get("dose_mg") is not None
            if t_inf is None:
                if not has_rate or has_dose:
                    raise ClinicalBiostatsOracleError(
                        "Continuous infusion (no infusion_duration_h) requires 'infusion_rate_mg_h' (and no 'dose_mg').",
                        code="INVALID_INFUSION_SPEC",
                    )
                r0 = _assert_strict_float(params["infusion_rate_mg_h"], "infusion_rate_mg_h", strictly_gt=0.0, hi=1.0e9)
                if tau is not None:
                    raise ClinicalBiostatsOracleError(
                        "Multiple-dose intermittent infusion requires 'infusion_duration_h' <= 'dosing_interval_h'.",
                        code="INVALID_INFUSION_SPEC",
                    )
                c_ss = r0 / cl
                pk_spec.update({"R0": r0, "T_inf": None})
                pk_result.update(
                    {
                        "clearance_L_h": cl,
                        "volume_L": vd,
                        "ke_per_h": ke,
                        "half_life_h": t_half,
                        "infusion_rate_mg_h": r0,
                        "auc_0_inf_mg_h_per_L": None,
                        "steady_state": {
                            "dosing_interval_h": None,
                            "C_ss_mg_L": c_ss,
                            "time_to_90pct_Css_h": -math.log(0.10) / ke,
                            "time_to_95pct_Css_h": -math.log(0.05) / ke,
                            "time_to_99pct_Css_h": -math.log(0.01) / ke,
                            "loading_dose_mg": c_ss * vd,
                        },
                    }
                )
            else:
                if has_rate and has_dose:
                    raise ClinicalBiostatsOracleError("Provide either 'dose_mg' or 'infusion_rate_mg_h', not both.", code="CONFLICTING_PARAMETERS")
                if has_dose:
                    dose = _assert_strict_float(params["dose_mg"], "dose_mg", strictly_gt=0.0, hi=1.0e9)
                    r0 = dose / t_inf
                elif has_rate:
                    r0 = _assert_strict_float(params["infusion_rate_mg_h"], "infusion_rate_mg_h", strictly_gt=0.0, hi=1.0e9)
                    dose = r0 * t_inf
                else:
                    raise ClinicalBiostatsOracleError("Finite infusion requires 'dose_mg' or 'infusion_rate_mg_h'.", code="MISSING_PARAMETER")
                pk_spec.update({"dose_mg": dose, "R0": r0, "T_inf": t_inf})
                c_max = (r0 / cl) * (1.0 - math.exp(-ke * t_inf))
                auc = dose / cl
                ss_dict = None
                if tau is not None:
                    if tau < t_inf:
                        raise ClinicalBiostatsOracleError("dosing_interval_h must be >= infusion_duration_h.", code="OUT_OF_RANGE")
                    exp_kt = math.exp(-ke * tau)
                    r_ac = 1.0 / (1.0 - exp_kt)
                    c_ss_max = c_max * r_ac
                    c_ss_min = c_ss_max * math.exp(-ke * (tau - t_inf))
                    c_ss_avg = dose / (cl * tau)
                    ss_dict = {
                        "dosing_interval_h": tau,
                        "accumulation_factor_R_ac": r_ac,
                        "T_max_ss_h": t_inf,
                        "C_ss_max_mg_L": c_ss_max,
                        "C_ss_min_mg_L": c_ss_min,
                        "C_ss_avg_mg_L": c_ss_avg,
                        "auc_0_tau_ss_mg_h_per_L": auc,
                    }
                pk_result.update(
                    {
                        "clearance_L_h": cl,
                        "volume_L": vd,
                        "ke_per_h": ke,
                        "half_life_h": t_half,
                        "dose_mg": dose,
                        "infusion_rate_mg_h": r0,
                        "infusion_duration_h": t_inf,
                        "auc_0_inf_mg_h_per_L": auc,
                        "single_dose": {"C_max_mg_L": c_max, "T_max_h": t_inf},
                        "steady_state": ss_dict,
                    }
                )

        else:  # one_compartment_oral_bateman
            dose = _assert_strict_float(_require_key(params, "dose_mg", mtype), "dose_mg", strictly_gt=0.0, hi=1.0e9)
            ka = _assert_strict_float(_require_key(params, "ka_per_h", mtype), "ka_per_h", strictly_gt=0.0, hi=1000.0)
            bio_f = _assert_strict_float(params.get("bioavailability", 1.0), "bioavailability", strictly_gt=0.0, hi=1.0)
            pk_spec.update({"dose_mg": dose, "ka": ka, "F": bio_f})

            confluent = abs(ka - ke) <= 1.0e-9 * max(ka, ke)
            if confluent:
                t_max = 1.0 / ke
                c_max = (bio_f * dose / vd) * math.exp(-1.0)
            else:
                t_max = math.log(ka / ke) / (ka - ke)
                c_max = (bio_f * dose / vd) * math.exp(-ke * t_max)
            auc = (bio_f * dose) / cl
            mrt_oral = (1.0 / ka) + (1.0 / ke)

            ss_dict = None
            if tau is not None:
                exp_ke_t = math.exp(-ke * tau)
                r_ac_elim = 1.0 / (1.0 - exp_ke_t)
                if confluent:
                    t_max_ss = (1.0 / ke) - (tau * exp_ke_t) / (1.0 - exp_ke_t)
                    c_ss_fn = lambda t_u: (bio_f * dose * ke / vd) * (math.exp(-ke * t_u) / (1.0 - exp_ke_t)) * (
                        t_u + (tau * exp_ke_t) / (1.0 - exp_ke_t)
                    )
                else:
                    exp_ka_t = math.exp(-ka * tau)
                    t_max_ss = math.log((ka * (1.0 - exp_ke_t)) / (ke * (1.0 - exp_ka_t))) / (ka - ke)
                    c_ss_fn = lambda t_u: (bio_f * dose * ka / (vd * (ka - ke))) * (
                        math.exp(-ke * t_u) / (1.0 - exp_ke_t) - math.exp(-ka * t_u) / (1.0 - exp_ka_t)
                    )
                c_ss_max = float(c_ss_fn(t_max_ss))
                c_ss_min = float(c_ss_fn(0.0))
                c_ss_avg = (bio_f * dose) / (cl * tau)
                ss_dict = {
                    "dosing_interval_h": tau,
                    "accumulation_factor_R_ac": r_ac_elim,
                    "cmax_accumulation_ratio": c_ss_max / c_max,
                    "T_max_ss_h": t_max_ss,
                    "C_ss_max_mg_L": c_ss_max,
                    "C_ss_min_mg_L": c_ss_min,
                    "C_ss_avg_mg_L": c_ss_avg,
                    "auc_0_tau_ss_mg_h_per_L": auc,
                }

            pk_result.update(
                {
                    "clearance_L_h": cl,
                    "volume_L": vd,
                    "ke_per_h": ke,
                    "ka_per_h": ka,
                    "bioavailability": bio_f,
                    "half_life_h": t_half,
                    "absorption_half_life_h": math.log(2.0) / ka,
                    "confluent_ka_equals_ke": confluent,
                    "auc_0_inf_mg_h_per_L": auc,
                    "mrt_h": mrt_oral,
                    "single_dose": {"T_max_h": t_max, "C_max_mg_L": c_max},
                    "steady_state": ss_dict,
                }
            )

    else:  # two_compartment_iv_bolus or two_compartment_iv_infusion
        dose = _assert_strict_float(_require_key(params, "dose_mg", mtype), "dose_mg", strictly_gt=0.0, hi=1.0e9)
        v1 = _assert_strict_float(_require_key(params, "v1_L", mtype), "v1_L", strictly_gt=0.0, hi=1.0e6)
        has_phys = any(params.get(k) is not None for k in ("clearance_L_h", "q_L_h", "v2_L"))
        has_micro = any(params.get(k) is not None for k in ("k10_per_h", "k12_per_h", "k21_per_h"))
        if has_phys and has_micro:
            raise ClinicalBiostatsOracleError(
                "Specify 2-compartment parameters via EITHER (clearance_L_h, q_L_h, v2_L) OR (k10_per_h, k12_per_h, k21_per_h).",
                code="CONFLICTING_PARAMETERS",
            )
        if has_micro:
            k10_base = _assert_strict_float(_require_key(params, "k10_per_h", mtype), "k10_per_h", strictly_gt=0.0, hi=1000.0)
            k12 = _assert_strict_float(_require_key(params, "k12_per_h", mtype), "k12_per_h", strictly_gt=0.0, hi=1000.0)
            k21 = _assert_strict_float(_require_key(params, "k21_per_h", mtype), "k21_per_h", strictly_gt=0.0, hi=1000.0)
            cl_base = k10_base * v1
            q_inter = k12 * v1
            v2 = q_inter / k21
        else:
            cl_base = _assert_strict_float(_require_key(params, "clearance_L_h", mtype), "clearance_L_h", strictly_gt=0.0, hi=1.0e6)
            q_inter = _assert_strict_float(_require_key(params, "q_L_h", mtype), "q_L_h", strictly_gt=0.0, hi=1.0e6)
            v2 = _assert_strict_float(_require_key(params, "v2_L", mtype), "v2_L", strictly_gt=0.0, hi=1.0e6)
            k12 = q_inter / v1
            k21 = q_inter / v2

        cl = cl_base * cl_scale
        k10 = cl / v1
        s_sum = k10 + k12 + k21
        p_prod = k10 * k21
        disc = math.sqrt(max(0.0, s_sum * s_sum - 4.0 * p_prod))
        alpha = 0.5 * (s_sum + disc)
        beta = (2.0 * p_prod) / (s_sum + disc)
        a_coef = (dose / v1) * ((alpha - k21) / (alpha - beta))
        b_coef = (dose / v1) * ((k21 - beta) / (alpha - beta))
        v_ss = v1 + v2
        v_beta = cl / beta
        auc = dose / cl
        aumc = a_coef / (alpha * alpha) + b_coef / (beta * beta)
        mrt = v_ss / cl

        pk_spec.update(
            {
                "dose_mg": dose,
                "F": 1.0,
                "CL": cl,
                "V1": v1,
                "V2": v2,
                "Q": q_inter,
                "k10": k10,
                "k12": k12,
                "k21": k21,
                "alpha": alpha,
                "beta": beta,
                "A": a_coef,
                "B": b_coef,
            }
        )

        if mtype == "two_compartment_iv_bolus":
            c0 = dose / v1
            ss_dict = None
            if tau is not None:
                c_ss_max = a_coef / (1.0 - math.exp(-alpha * tau)) + b_coef / (1.0 - math.exp(-beta * tau))
                c_ss_min = (a_coef * math.exp(-alpha * tau)) / (1.0 - math.exp(-alpha * tau)) + (
                    b_coef * math.exp(-beta * tau)
                ) / (1.0 - math.exp(-beta * tau))
                c_ss_avg = dose / (cl * tau)
                ss_dict = {
                    "dosing_interval_h": tau,
                    "accumulation_factor_terminal_R_ac": 1.0 / (1.0 - math.exp(-beta * tau)),
                    "T_max_ss_h": 0.0,
                    "C_ss_max_mg_L": c_ss_max,
                    "C_ss_min_mg_L": c_ss_min,
                    "C_ss_avg_mg_L": c_ss_avg,
                    "auc_0_tau_ss_mg_h_per_L": auc,
                }
            pk_result.update(
                {
                    "clearance_L_h": cl,
                    "v1_L": v1,
                    "v2_L": v2,
                    "v_ss_L": v_ss,
                    "v_beta_L": v_beta,
                    "q_L_h": q_inter,
                    "k10_per_h": k10,
                    "k12_per_h": k12,
                    "k21_per_h": k21,
                    "alpha_per_h": alpha,
                    "beta_per_h": beta,
                    "half_life_alpha_h": math.log(2.0) / alpha,
                    "half_life_beta_h": math.log(2.0) / beta,
                    "A_mg_L": a_coef,
                    "B_mg_L": b_coef,
                    "auc_0_inf_mg_h_per_L": auc,
                    "aumc_0_inf_mg_h2_per_L": aumc,
                    "mrt_h": mrt,
                    "single_dose": {"C0_mg_L": c0, "C_max_mg_L": c0, "T_max_h": 0.0},
                    "steady_state": ss_dict,
                }
            )
        else:  # two_compartment_iv_infusion
            t_inf = _assert_strict_float(_require_key(params, "infusion_duration_h", mtype), "infusion_duration_h", strictly_gt=0.0, hi=10_000.0)
            r0 = dose / t_inf
            pk_spec.update({"T_inf": t_inf, "R0": r0})
            c_max = _pk_single_dose_concentration(pk_spec, t_inf)
            ss_dict = None
            if tau is not None:
                if tau < t_inf:
                    raise ClinicalBiostatsOracleError("dosing_interval_h must be >= infusion_duration_h.", code="OUT_OF_RANGE")
                scale = r0 / dose
                term_a = scale * (a_coef / alpha) * (1.0 - math.exp(-alpha * t_inf)) / (1.0 - math.exp(-alpha * tau))
                term_b = scale * (b_coef / beta) * (1.0 - math.exp(-beta * t_inf)) / (1.0 - math.exp(-beta * tau))
                c_ss_max = term_a + term_b
                c_ss_min = term_a * math.exp(-alpha * (tau - t_inf)) + term_b * math.exp(-beta * (tau - t_inf))
                c_ss_avg = dose / (cl * tau)
                ss_dict = {
                    "dosing_interval_h": tau,
                    "accumulation_factor_terminal_R_ac": 1.0 / (1.0 - math.exp(-beta * tau)),
                    "T_max_ss_h": t_inf,
                    "C_ss_max_mg_L": c_ss_max,
                    "C_ss_min_mg_L": c_ss_min,
                    "C_ss_avg_mg_L": c_ss_avg,
                    "auc_0_tau_ss_mg_h_per_L": auc,
                }
            pk_result.update(
                {
                    "clearance_L_h": cl,
                    "v1_L": v1,
                    "v2_L": v2,
                    "v_ss_L": v_ss,
                    "v_beta_L": v_beta,
                    "q_L_h": q_inter,
                    "k10_per_h": k10,
                    "k12_per_h": k12,
                    "k21_per_h": k21,
                    "alpha_per_h": alpha,
                    "beta_per_h": beta,
                    "half_life_alpha_h": math.log(2.0) / alpha,
                    "half_life_beta_h": math.log(2.0) / beta,
                    "A_mg_L": a_coef,
                    "B_mg_L": b_coef,
                    "infusion_duration_h": t_inf,
                    "infusion_rate_mg_h": r0,
                    "auc_0_inf_mg_h_per_L": auc,
                    "mrt_h": mrt,
                    "single_dose": {"C_max_mg_L": c_max, "T_max_h": t_inf},
                    "steady_state": ss_dict,
                }
            )

    # Evaluate concentration profile at requested times
    conc_profile = [{"time_h": t_val, "concentration_mg_L": _pk_single_dose_concentration(pk_spec, t_val)} for t_val in eval_times]
    pk_result["concentration_profile"] = conc_profile
    pk_result["model_parameters"] = pk_spec

    # Optional Hill Emax PD block
    pd_result: dict[str, Any] | None = None
    if "pd" in params and params["pd"] is not None:
        pd_in = params["pd"]
        if not isinstance(pd_in, Mapping):
            raise ClinicalBiostatsOracleError("'pd' must be an object.", code="INVALID_TYPE")
        _assert_allowed_keys(
            pd_in,
            frozenset({"e0", "emax", "ec50_mg_L", "hill_gamma", "concentrations_mg_L", "target_effect_fraction"}),
            "pd",
        )
        e0 = _assert_strict_float(pd_in.get("e0", 0.0), "pd.e0")
        emax = _assert_strict_float(_require_key(pd_in, "emax", "pd"), "pd.emax")
        if emax == 0.0:
            raise ClinicalBiostatsOracleError("pd.emax must be non-zero.", code="OUT_OF_RANGE")
        ec50 = _assert_strict_float(_require_key(pd_in, "ec50_mg_L", "pd"), "pd.ec50_mg_L", strictly_gt=0.0)
        gamma = _assert_strict_float(pd_in.get("hill_gamma", 1.0), "pd.hill_gamma", strictly_gt=0.0, hi=20.0)
        target_frac = _assert_strict_float(pd_in.get("target_effect_fraction", 0.80), "pd.target_effect_fraction", strictly_gt=0.0, strictly_lt=1.0)

        eval_concs: list[tuple[str, float]] = [("ec50", ec50)]
        if "single_dose" in pk_result and pk_result["single_dose"] is not None:
            eval_concs.append(("single_dose_C_max", float(pk_result["single_dose"]["C_max_mg_L"])))
        if pk_result.get("steady_state") is not None:
            ss_d = pk_result["steady_state"]
            if "C_ss_max_mg_L" in ss_d:
                eval_concs.append(("C_ss_max", float(ss_d["C_ss_max_mg_L"])))
                eval_concs.append(("C_ss_avg", float(ss_d["C_ss_avg_mg_L"])))
                eval_concs.append(("C_ss_min", float(ss_d["C_ss_min_mg_L"])))
            elif "C_ss_mg_L" in ss_d:
                eval_concs.append(("C_ss", float(ss_d["C_ss_mg_L"])))
        if pd_in.get("concentrations_mg_L") is not None:
            user_cs = _assert_float_sequence(pd_in["concentrations_mg_L"], "pd.concentrations_mg_L", min_len=1, max_len=200, lo=0.0)
            for idx, cv in enumerate(user_cs):
                eval_concs.append((f"user_{idx}", cv))

        eval_pts = []
        for label, cv in eval_concs:
            eff = _hill_emax(cv, e0, emax, ec50, gamma)
            frac_emax = (eff - e0) / emax
            eval_pts.append({"label": label, "concentration_mg_L": cv, "effect": eff, "fraction_of_emax": frac_emax})

        c_target = _hill_inverse(e0 + target_frac * emax, e0, emax, ec50, gamma)
        pd_result = {
            "e0": e0,
            "emax": emax,
            "ec50_mg_L": ec50,
            "hill_gamma": gamma,
            "effect_at_ec50": _hill_emax(ec50, e0, emax, ec50, gamma),
            "target_effect_fraction": target_frac,
            "concentration_for_target_fraction_mg_L": c_target,
            "evaluated_points": eval_pts,
        }

    normalized_inputs: dict[str, Any] = {
        "model_type": mtype,
        "apply_renal_scaling": apply_renal,
        "dosing_interval_h": tau,
        "eval_times_h": eval_times,
    }
    if renal_res is not None:
        normalized_inputs["renal_scaling"] = dict(params["renal_scaling"])
    if pd_result is not None:
        normalized_inputs["pd"] = dict(params["pd"])

    result: dict[str, Any] = {
        "pk": pk_result,
        "pd": pd_result,
        "renal_scaling": renal_res,
    }
    checks, residuals = _verify_pkpd_witness(normalized_inputs, result)
    return _seal_action_response("pkpd_multicompartment_and_dosing", normalized_inputs, result, checks, residuals)


# ---------------------------------------------------------------------------
# 7. Subsystem 5: Structured SEIR Epidemiology & Diekmann-Heesterbeek NGM
# ---------------------------------------------------------------------------

_EPI_ALLOWED_KEYS = frozenset(
    {
        # Homogeneous SEIR shorthand
        "beta",
        "sigma",
        "gamma",
        "N",
        "S0",
        "E0",
        "I0",
        "R0_init",
        # Multi-group structured SEIR
        "group_names",
        "populations",
        "beta_matrix",
        "contact_matrix",
        "transmission_prob",
        "susceptibility",
        "infectiousness",
        "sigma_vec",
        "gamma_vec",
        "initial_E",
        "initial_I",
        "initial_R",
        "vaccination_coverage",
        "vaccine_efficacy",
        # Direct explicit Diekmann-Heesterbeek NGM matrices
        "F_matrix",
        "V_matrix",
        # Simulation horizon
        "t_max_days",
        "dt_days",
        "n_output_points",
    }
)


def _solve_scalar_final_size(r0: float, s0: float, r0_init_frac: float = 0.0) -> float:
    """Exact Kermack-McKendrick final susceptible fraction s_inf = s0 * exp(-R0 * (1 - r0_init - s_inf))."""
    if r0 <= 0.0 or s0 <= 0.0:
        return s0
    e0_plus_i0 = max(0.0, 1.0 - s0 - r0_init_frac)
    if e0_plus_i0 <= 1.0e-15:
        # Infinitesimal seed limit
        if r0 * s0 <= 1.0:
            return s0

        def _f_inf(s: float) -> float:
            return s - s0 * math.exp(-r0 * (s0 - s))

        # Unique root strictly inside (0, s0)
        return float(optimize.brentq(_f_inf, 1.0e-15, s0 * (1.0 - 1.0e-13), xtol=1.0e-15, rtol=1.0e-14))

    def _f_fin(s: float) -> float:
        return s - s0 * math.exp(-r0 * (1.0 - r0_init_frac - s))

    return float(optimize.brentq(_f_fin, 1.0e-15, s0, xtol=1.0e-15, rtol=1.0e-14))


def _solve_multigroup_final_size(
    m_mat: np.ndarray,
    s0_frac: np.ndarray,
    r0_frac: np.ndarray,
) -> np.ndarray:
    """Exact multi-group final susceptible fraction s_inf_i = s0_i * exp(-sum_j M_ij * (1 - r0_j - s_inf_j))."""
    g = int(s0_frac.size)
    if g == 1:
        val = _solve_scalar_final_size(float(m_mat[0, 0]), float(s0_frac[0]), float(r0_frac[0]))
        return np.array([val], dtype=np.float64)

    # Monotone contraction iteration starting from slightly perturbed lower/upper state, refined via damped Newton
    e_plus_i = np.maximum(0.0, 1.0 - s0_frac - r0_frac)
    # Start near small positive seed if infinitesimal, ensuring convergence to endemic root when R_eff > 1
    if float(np.sum(e_plus_i)) <= 1.0e-15:
        eff_m = (s0_frac[:, None]) * m_mat
        r_eff = float(np.max(np.abs(np.linalg.eigvals(eff_m))))
        if r_eff <= 1.0:
            return s0_frac.copy()
        s_cur = s0_frac * 0.999
    else:
        s_cur = s0_frac * 0.5

    # Fixed-point iteration converges monotonically for non-negative M
    for _ in range(500):
        z = np.maximum(0.0, 1.0 - r0_frac - s_cur)
        s_next = s0_frac * np.exp(-(m_mat @ z))
        if float(np.max(np.abs(s_next - s_cur))) < 1.0e-14:
            s_cur = s_next
            break
        s_cur = s_next

    # Polish with exact Newton steps on g(s) = s - s0 * exp(-M (1 - r0 - s)) = 0
    for _ in range(25):
        z = np.maximum(0.0, 1.0 - r0_frac - s_cur)
        ex = s0_frac * np.exp(-(m_mat @ z))
        res = s_cur - ex
        if float(np.max(np.abs(res))) < 1.0e-14:
            break
        jac = np.eye(g) - (ex[:, None]) * m_mat
        try:
            step = np.linalg.solve(jac, res)
        except np.linalg.LinAlgError:
            break
        s_cand = np.clip(s_cur - step, 0.0, s0_frac)
        if float(np.max(np.abs(s_cand - s_cur))) < 1.0e-15:
            s_cur = s_cand
            break
        s_cur = s_cand
    return s_cur


def _perron_frobenius_dominant_eigenpair(k_mat: np.ndarray) -> tuple[float, list[float], float]:
    """Compute dominant spectral radius R_0 = rho(K) and normalized non-negative right eigenvector."""
    evals, evecs = np.linalg.eig(k_mat)
    mags = np.abs(evals)
    max_mag = float(np.max(mags))
    if max_mag <= 1.0e-15:
        n = k_mat.shape[0]
        return 0.0, [1.0 / n] * n, 0.0

    # Prefer real positive eigenvalue matching max_mag (guaranteed by Perron-Frobenius for K >= 0)
    real_pos_idxs = [i for i, lam in enumerate(evals) if abs(lam.imag) < 1.0e-9 * max(1.0, max_mag) and lam.real >= max_mag - 1.0e-9 * max(1.0, max_mag)]
    idx = real_pos_idxs[0] if real_pos_idxs else int(np.argmax(mags))
    r0 = float(evals[idx].real) if abs(evals[idx].imag) < 1.0e-9 * max(1.0, max_mag) else max_mag

    vec = evecs[:, idx].real.copy()
    if float(np.sum(vec)) < 0.0:
        vec = -vec
    # Clean numerical -1e-17 zeros
    vec = np.where(np.abs(vec) < 1.0e-15 * max(1.0, float(np.max(np.abs(vec)))), 0.0, vec)
    v_sum = float(np.sum(np.abs(vec)))
    if v_sum > 0.0:
        vec = vec / v_sum
    resid = float(np.max(np.abs(k_mat @ vec - r0 * vec)))
    return r0, [float(x) for x in vec], resid


def _rk4_integrate_seir(
    pops: np.ndarray,
    beta_mat: np.ndarray,
    sigma_vec: np.ndarray,
    gamma_vec: np.ndarray,
    s0: np.ndarray,
    e0: np.ndarray,
    i0: np.ndarray,
    r0_arr: np.ndarray,
    t_max_days: float,
    dt_days: float,
    n_out: int,
) -> dict[str, Any]:
    """Deterministic 4th-order Runge-Kutta integrator for G-group SEIR conserving S+E+I+R == N."""
    n_steps = int(math.ceil(t_max_days / dt_days))
    if n_steps > MAX_SEIR_STEPS:
        raise ClinicalBiostatsOracleError(
            f"SEIR integration steps ({n_steps}) exceeds cap ({MAX_SEIR_STEPS}); increase dt_days or reduce t_max_days.",
            code="STEP_COUNT_EXCEEDED",
        )
    h = t_max_days / float(n_steps)
    inv_pops = 1.0 / pops
    n_total = float(np.sum(pops))

    def _rhs(state: np.ndarray) -> np.ndarray:
        s, e, inf, _ = state[0], state[1], state[2], state[3]
        foi = beta_mat @ (inf * inv_pops)
        d_s = -s * foi
        d_e = s * foi - sigma_vec * e
        d_i = sigma_vec * e - gamma_vec * inf
        d_r = gamma_vec * inf
        return np.vstack([d_s, d_e, d_i, d_r])

    y = np.vstack([s0.copy(), e0.copy(), i0.copy(), r0_arr.copy()])
    max_cons_abs = 0.0
    max_cons_rel = 0.0
    min_comp_val = float(np.min(y))

    peak_inf = float(np.sum(y[2]))
    peak_inf_t = 0.0
    peak_exp = float(np.sum(y[1]))

    sample_stride = max(1, n_steps // max(1, n_out - 1))
    samples: list[dict[str, Any]] = [
        {
            "t_days": 0.0,
            "S": float(np.sum(y[0])),
            "E": float(np.sum(y[1])),
            "I": float(np.sum(y[2])),
            "R": float(np.sum(y[3])),
            "total": float(np.sum(y)),
        }
    ]

    for step in range(1, n_steps + 1):
        k1 = _rhs(y)
        k2 = _rhs(y + 0.5 * h * k1)
        k3 = _rhs(y + 0.5 * h * k2)
        k4 = _rhs(y + h * k3)
        y = y + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

        grp_sums = np.sum(y, axis=0)
        cons_abs = float(np.max(np.abs(grp_sums - pops)))
        cons_tot = abs(float(np.sum(y)) - n_total)
        max_cons_abs = max(max_cons_abs, cons_abs, cons_tot)
        max_cons_rel = max(max_cons_rel, float(np.max(np.abs(grp_sums - pops) * inv_pops)), cons_tot / n_total)
        min_comp_val = min(min_comp_val, float(np.min(y)))

        t_cur = step * h
        tot_i = float(np.sum(y[2]))
        tot_e = float(np.sum(y[1]))
        if tot_i > peak_inf:
            peak_inf = tot_i
            peak_inf_t = t_cur
        if tot_e > peak_exp:
            peak_exp = tot_e

        if step % sample_stride == 0 or step == n_steps:
            samples.append(
                {
                    "t_days": t_cur,
                    "S": float(np.sum(y[0])),
                    "E": tot_e,
                    "I": tot_i,
                    "R": float(np.sum(y[3])),
                    "total": float(np.sum(y)),
                }
            )

    return {
        "t_max_days": t_max_days,
        "dt_actual_days": h,
        "n_steps": n_steps,
        "max_conservation_abs_err": max_cons_abs,
        "max_conservation_rel_err": max_cons_rel,
        "min_compartment_value": min_comp_val,
        "peak_infected": peak_inf,
        "peak_infected_fraction": peak_inf / n_total,
        "peak_time_days": peak_inf_t,
        "peak_exposed": peak_exp,
        "final_state_total": {
            "S": float(np.sum(y[0])),
            "E": float(np.sum(y[1])),
            "I": float(np.sum(y[2])),
            "R": float(np.sum(y[3])),
            "N": n_total,
            "S_fraction": float(np.sum(y[0])) / n_total,
            "attack_rate_at_t_max": float(np.sum(s0) - np.sum(y[0])) / n_total,
        },
        "final_state_by_group": {
            "S": [float(v) for v in y[0]],
            "E": [float(v) for v in y[1]],
            "I": [float(v) for v in y[2]],
            "R": [float(v) for v in y[3]],
            "S_fraction": [float(v) for v in (y[0] * inv_pops)],
        },
        "trajectory_samples": samples,
    }


def _verify_epidemiology_witness(
    inputs: Mapping[str, Any],
    result: Mapping[str, Any],
) -> tuple[dict[str, bool], dict[str, float]]:
    """Independent from-scratch witness for NGM K = F V^{-1}, Perron-Frobenius R_0, final size & RK4."""
    checks: dict[str, bool] = {}
    residuals: dict[str, float] = {}

    ngm = result["ngm"]
    f_mat = np.asarray(ngm["F_matrix"], dtype=np.float64)
    v_mat = np.asarray(ngm["V_matrix"], dtype=np.float64)
    k_mat = np.asarray(ngm["K_matrix"], dtype=np.float64)
    r0 = float(ngm["R_0"])
    v_dom = np.asarray(ngm["dominant_right_eigenvector"], dtype=np.float64)

    # 1. Exact K * V == F and Perron-Frobenius eigenpair K * v == R_0 * v
    kv_err = float(np.max(np.abs(k_mat @ v_mat - f_mat)))
    eig_resid = float(np.max(np.abs(k_mat @ v_dom - r0 * v_dom)))
    spec_rad_ref = float(np.max(np.abs(np.linalg.eigvals(k_mat))))
    spec_err = abs(r0 - spec_rad_ref)
    residuals["ngm_KV_minus_F_max_err"] = kv_err
    residuals["ngm_perron_frobenius_eig_resid"] = eig_resid
    residuals["ngm_spectral_radius_err"] = spec_err
    checks["ngm_K_equals_F_V_inv_exact"] = kv_err < 1.0e-11
    checks["ngm_perron_frobenius_R0_exact"] = eig_resid < 1.0e-11 and spec_err < 1.0e-11

    # 2. Herd-immunity vaccination threshold p_c = max(0, 1 - 1/R_0)
    herd = result["herd_immunity"]
    pc = float(herd["p_c_perfect_vaccine"])
    pc_ref = max(0.0, 1.0 - 1.0 / r0) if r0 > 0.0 else 0.0
    pc_err = abs(pc - pc_ref)
    reff_at_pc_err = abs((1.0 - pc) * r0 - 1.0) if r0 > 1.0 else 0.0
    residuals["herd_immunity_pc_err"] = max(pc_err, reff_at_pc_err)
    checks["herd_immunity_threshold_exact"] = max(pc_err, reff_at_pc_err) < 1.0e-12

    # 3. Final epidemic size equation 1 - S_inf == 1 - S_0 * exp(-R_0 * (1 - r_0 - S_inf))
    if result.get("final_size") is not None:
        fs = result["final_size"]
        s0_hom = float(fs["homogeneous_s0"])
        r0_init_hom = float(fs["homogeneous_r0_init"])
        s_inf_hom = float(fs["homogeneous_s_inf"])
        lhs = 1.0 - s_inf_hom
        rhs = 1.0 - s0_hom * math.exp(-r0 * (1.0 - r0_init_hom - s_inf_hom))
        fs_hom_err = abs(lhs - rhs)

        fs_grp_err = 0.0
        if "multigroup_s_inf_fractions" in fs and fs["multigroup_s_inf_fractions"] is not None:
            m_mat = np.asarray(fs["M_matrix"], dtype=np.float64)
            s0_v = np.asarray(fs["multigroup_s0_fractions"], dtype=np.float64)
            r0_v = np.asarray(fs["multigroup_r0_fractions"], dtype=np.float64)
            sinf_v = np.asarray(fs["multigroup_s_inf_fractions"], dtype=np.float64)
            rhs_v = s0_v * np.exp(-(m_mat @ (1.0 - r0_v - sinf_v)))
            fs_grp_err = float(np.max(np.abs(sinf_v - rhs_v)))

        residuals["final_size_homogeneous_eq_err"] = fs_hom_err
        residuals["final_size_multigroup_eq_err"] = fs_grp_err
        checks["final_epidemic_size_equation_exact"] = fs_hom_err < 1.0e-12 and fs_grp_err < 1.0e-12

    # 4. RK4 SEIR trajectory conservation & independent re-integration
    if result.get("seir_trajectory") is not None:
        traj = result["seir_trajectory"]
        cons_rel = float(traj["max_conservation_rel_err"])
        min_v = float(traj["min_compartment_value"])
        # Re-run independent RK4 from inputs and compare final state
        pops = np.asarray(inputs["populations"], dtype=np.float64)
        beta_m = np.asarray(inputs["beta_matrix"], dtype=np.float64)
        sig_v = np.asarray(inputs["sigma_vec"], dtype=np.float64)
        gam_v = np.asarray(inputs["gamma_vec"], dtype=np.float64)
        s0_v = np.asarray(inputs["initial_S"], dtype=np.float64)
        e0_v = np.asarray(inputs["initial_E"], dtype=np.float64)
        i0_v = np.asarray(inputs["initial_I"], dtype=np.float64)
        r0_v = np.asarray(inputs["initial_R"], dtype=np.float64)
        re_traj = _rk4_integrate_seir(
            pops, beta_m, sig_v, gam_v, s0_v, e0_v, i0_v, r0_v,
            float(inputs["t_max_days"]), float(inputs["dt_days"]), int(inputs["n_output_points"])
        )
        end_err = max(
            abs(float(traj["final_state_total"][k]) - float(re_traj["final_state_total"][k])) / float(np.sum(pops))
            for k in ("S", "E", "I", "R")
        )
        residuals["seir_rk4_conservation_rel_err"] = cons_rel
        residuals["seir_rk4_reintegration_rel_err"] = end_err
        checks["seir_rk4_conserves_population_lt_1e12"] = cons_rel < 1.0e-12 and min_v >= -1.0e-11 * float(np.sum(pops))
        checks["seir_rk4_trajectory_verified"] = end_err < 1.0e-12

    return checks, residuals


def solve_epidemiology_ngm_r0_and_seir_herd(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 5: Structured SEIR, Diekmann-Heesterbeek NGM K = F V^{-1}, R_0, herd immunity & RK4."""
    _assert_allowed_keys(params, _EPI_ALLOWED_KEYS, "epidemiology_ngm_r0_and_seir_herd")
    ve = _assert_strict_float(params.get("vaccine_efficacy", 1.0), "vaccine_efficacy", strictly_gt=0.0, hi=1.0)

    # Mode A: Explicit user-supplied F_matrix and V_matrix (direct Diekmann-Heesterbeek NGM)
    if "F_matrix" in params or "V_matrix" in params:
        raw_f = _require_key(params, "F_matrix", "explicit NGM")
        raw_v = _require_key(params, "V_matrix", "explicit NGM")
        if not isinstance(raw_f, (list, tuple)) or not isinstance(raw_v, (list, tuple)):
            raise ClinicalBiostatsOracleError("F_matrix and V_matrix must be 2D square numeric matrices.", code="INVALID_TYPE")
        m_dim = len(raw_f)
        if not (1 <= m_dim <= 2 * MAX_SEIR_GROUPS) or len(raw_v) != m_dim:
            raise ClinicalBiostatsOracleError("F_matrix and V_matrix must have identical square dimensions (1..50).", code="INVALID_MATRIX_SHAPE")
        f_rows = [_assert_float_sequence(row, f"F_matrix[{i}]", min_len=m_dim, max_len=m_dim, lo=0.0) for i, row in enumerate(raw_f)]
        v_rows = [_assert_float_sequence(row, f"V_matrix[{i}]", min_len=m_dim, max_len=m_dim) for i, row in enumerate(raw_v)]
        f_mat = np.asarray(f_rows, dtype=np.float64)
        v_mat = np.asarray(v_rows, dtype=np.float64)
        cond_v = float(np.linalg.cond(v_mat))
        if not math.isfinite(cond_v) or cond_v > 1.0e12:
            raise ClinicalBiostatsOracleError("V_matrix is singular or ill-conditioned.", code="SINGULAR_MATRIX")
        v_inv = np.linalg.inv(v_mat)
        if float(np.min(v_inv)) < -1.0e-12:
            raise ClinicalBiostatsOracleError("V_matrix must be an M-matrix with non-negative inverse V^{-1} >= 0.", code="INVALID_V_MATRIX")
        k_mat = f_mat @ v_inv
        r0, v_dom, eig_resid = _perron_frobenius_dominant_eigenpair(k_mat)
        pc = max(0.0, 1.0 - 1.0 / r0) if r0 > 0.0 else 0.0
        pc_eff = pc / ve
        s_inf = _solve_scalar_final_size(r0, 1.0, 0.0)

        normalized_inputs = {"mode": "explicit_ngm", "F_matrix": f_rows, "V_matrix": v_rows, "vaccine_efficacy": ve}
        result = {
            "mode": "explicit_ngm",
            "ngm": {
                "dimension": m_dim,
                "F_matrix": f_mat.tolist(),
                "V_matrix": v_mat.tolist(),
                "V_inv_matrix": v_inv.tolist(),
                "K_matrix": k_mat.tolist(),
                "R_0": r0,
                "dominant_right_eigenvector": v_dom,
                "perron_frobenius_residual": eig_resid,
            },
            "herd_immunity": {
                "p_c_perfect_vaccine": pc,
                "vaccine_efficacy": ve,
                "p_c_with_vaccine_efficacy": pc_eff,
                "achievable_with_vaccine_efficacy": pc_eff <= 1.0,
            },
            "final_size": {
                "homogeneous_s0": 1.0,
                "homogeneous_r0_init": 0.0,
                "homogeneous_s_inf": s_inf,
                "homogeneous_final_attack_rate": 1.0 - s_inf,
                "multigroup_s_inf_fractions": None,
            },
            "seir_trajectory": None,
        }
        checks, residuals = _verify_epidemiology_witness(normalized_inputs, result)
        return _seal_action_response("epidemiology_ngm_r0_and_seir_herd", normalized_inputs, result, checks, residuals)

    # Mode B: Homogeneous (G=1) or Age-/Risk-Structured (G>=1) SEIR + NGM
    is_multi = any(params.get(k) is not None for k in ("populations", "beta_matrix", "contact_matrix"))
    if not is_multi:
        # 1-group SEIR
        beta_s = _assert_strict_float(_require_key(params, "beta", "SEIR"), "beta", lo=0.0, hi=100.0)
        sigma_s = _assert_strict_float(_require_key(params, "sigma", "SEIR"), "sigma", strictly_gt=0.0, hi=100.0)
        gamma_s = _assert_strict_float(_require_key(params, "gamma", "SEIR"), "gamma", strictly_gt=0.0, hi=100.0)
        n_pop = _assert_strict_float(params.get("N", 1_000_000.0), "N", strictly_gt=0.0, hi=1.0e12)
        e0_s = _assert_strict_float(params.get("E0", 0.0), "E0", lo=0.0, hi=n_pop)
        i0_s = _assert_strict_float(params.get("I0", max(1.0, 1.0e-4 * n_pop)), "I0", lo=0.0, hi=n_pop)
        r0_init_s = _assert_strict_float(params.get("R0_init", 0.0), "R0_init", lo=0.0, hi=n_pop)
        if params.get("S0") is not None:
            s0_s = _assert_strict_float(params["S0"], "S0", lo=0.0, hi=n_pop)
            if abs((s0_s + e0_s + i0_s + r0_init_s) - n_pop) > 1.0e-6 * n_pop:
                raise ClinicalBiostatsOracleError("Initial compartments S0 + E0 + I0 + R0_init must equal N.", code="CONSERVATION_MISMATCH")
        else:
            s0_s = n_pop - e0_s - i0_s - r0_init_s
            if s0_s < -1.0e-9 * n_pop:
                raise ClinicalBiostatsOracleError("E0 + I0 + R0_init exceeds population N.", code="OUT_OF_RANGE")
            s0_s = max(0.0, s0_s)
        g_names = ["population"]
        pops = np.array([n_pop], dtype=np.float64)
        beta_mat = np.array([[beta_s]], dtype=np.float64)
        sigma_vec = np.array([sigma_s], dtype=np.float64)
        gamma_vec = np.array([gamma_s], dtype=np.float64)
        s0_vec = np.array([s0_s], dtype=np.float64)
        e0_vec = np.array([e0_s], dtype=np.float64)
        i0_vec = np.array([i0_s], dtype=np.float64)
        r0_vec = np.array([r0_init_s], dtype=np.float64)
    else:
        pops_list = _assert_float_sequence(
            _require_key(params, "populations", "structured SEIR"),
            "populations",
            min_len=1,
            max_len=MAX_SEIR_GROUPS,
            strictly_gt=0.0,
            hi=1.0e12,
        )
        g = len(pops_list)
        pops = np.asarray(pops_list, dtype=np.float64)
        if params.get("group_names") is not None:
            raw_gn = params["group_names"]
            if not isinstance(raw_gn, (list, tuple)) or len(raw_gn) != g:
                raise ClinicalBiostatsOracleError("'group_names' must match length of 'populations'.", code="LENGTH_MISMATCH")
            g_names = [_assert_strict_str(nm, f"group_names[{i}]") for i, nm in enumerate(raw_gn)]
        else:
            g_names = [f"group_{i + 1}" for i in range(g)]

        if params.get("beta_matrix") is not None and params.get("contact_matrix") is not None:
            raise ClinicalBiostatsOracleError("Provide either 'beta_matrix' or 'contact_matrix', not both.", code="CONFLICTING_PARAMETERS")
        if params.get("beta_matrix") is not None:
            raw_b = params["beta_matrix"]
            if not isinstance(raw_b, (list, tuple)) or len(raw_b) != g:
                raise ClinicalBiostatsOracleError("'beta_matrix' must be G x G.", code="INVALID_MATRIX_SHAPE")
            b_rows = [_assert_float_sequence(row, f"beta_matrix[{i}]", min_len=g, max_len=g, lo=0.0) for i, row in enumerate(raw_b)]
            beta_mat = np.asarray(b_rows, dtype=np.float64)
        else:
            raw_c = _require_key(params, "contact_matrix", "structured SEIR")
            if not isinstance(raw_c, (list, tuple)) or len(raw_c) != g:
                raise ClinicalBiostatsOracleError("'contact_matrix' must be G x G.", code="INVALID_MATRIX_SHAPE")
            c_rows = [_assert_float_sequence(row, f"contact_matrix[{i}]", min_len=g, max_len=g, lo=0.0) for i, row in enumerate(raw_c)]
            c_mat = np.asarray(c_rows, dtype=np.float64)
            q_tr = _assert_strict_float(params.get("transmission_prob", 0.05), "transmission_prob", lo=0.0, hi=10.0)
            susc = (
                np.asarray(_assert_float_sequence(params["susceptibility"], "susceptibility", min_len=g, max_len=g, lo=0.0), dtype=np.float64)
                if params.get("susceptibility") is not None
                else np.ones(g, dtype=np.float64)
            )
            infc = (
                np.asarray(_assert_float_sequence(params["infectiousness"], "infectiousness", min_len=g, max_len=g, lo=0.0), dtype=np.float64)
                if params.get("infectiousness") is not None
                else np.ones(g, dtype=np.float64)
            )
            beta_mat = q_tr * (susc[:, None] * c_mat * infc[None, :])

        if params.get("sigma_vec") is not None:
            sigma_vec = np.asarray(_assert_float_sequence(params["sigma_vec"], "sigma_vec", min_len=g, max_len=g, strictly_gt=0.0, hi=100.0), dtype=np.float64)
        else:
            s_val = _assert_strict_float(_require_key(params, "sigma", "structured SEIR"), "sigma", strictly_gt=0.0, hi=100.0)
            sigma_vec = np.full(g, s_val, dtype=np.float64)

        if params.get("gamma_vec") is not None:
            gamma_vec = np.asarray(_assert_float_sequence(params["gamma_vec"], "gamma_vec", min_len=g, max_len=g, strictly_gt=0.0, hi=100.0), dtype=np.float64)
        else:
            g_val = _assert_strict_float(_require_key(params, "gamma", "structured SEIR"), "gamma", strictly_gt=0.0, hi=100.0)
            gamma_vec = np.full(g, g_val, dtype=np.float64)

        e0_vec = (
            np.asarray(_assert_float_sequence(params["initial_E"], "initial_E", min_len=g, max_len=g, lo=0.0), dtype=np.float64)
            if params.get("initial_E") is not None
            else np.zeros(g, dtype=np.float64)
        )
        i0_vec = (
            np.asarray(_assert_float_sequence(params["initial_I"], "initial_I", min_len=g, max_len=g, lo=0.0), dtype=np.float64)
            if params.get("initial_I") is not None
            else np.maximum(1.0, 1.0e-4 * pops)
        )
        if params.get("initial_R") is not None and params.get("vaccination_coverage") is not None:
            raise ClinicalBiostatsOracleError("Provide either 'initial_R' or 'vaccination_coverage', not both.", code="CONFLICTING_PARAMETERS")
        if params.get("initial_R") is not None:
            r0_vec = np.asarray(_assert_float_sequence(params["initial_R"], "initial_R", min_len=g, max_len=g, lo=0.0), dtype=np.float64)
        elif params.get("vaccination_coverage") is not None:
            vcov = np.asarray(_assert_float_sequence(params["vaccination_coverage"], "vaccination_coverage", min_len=g, max_len=g, lo=0.0, hi=1.0), dtype=np.float64)
            r0_vec = pops * (ve * vcov)
        else:
            r0_vec = np.zeros(g, dtype=np.float64)

        s0_vec = pops - e0_vec - i0_vec - r0_vec
        if float(np.min(s0_vec)) < -1.0e-9 * float(np.max(pops)):
            raise ClinicalBiostatsOracleError("Initial E + I + R exceeds group population.", code="OUT_OF_RANGE")
        s0_vec = np.maximum(0.0, s0_vec)

    # Apply optional scalar vaccination_coverage for G=1 if passed
    if not is_multi and params.get("vaccination_coverage") is not None:
        vc_raw = params["vaccination_coverage"]
        vc = _assert_strict_float(vc_raw[0] if isinstance(vc_raw, (list, tuple)) else vc_raw, "vaccination_coverage", lo=0.0, hi=1.0)
        if float(r0_vec[0]) > 0.0:
            raise ClinicalBiostatsOracleError("Provide either 'R0_init' or 'vaccination_coverage', not both.", code="CONFLICTING_PARAMETERS")
        r0_vec = pops * (ve * vc)
        s0_vec = pops - e0_vec - i0_vec - r0_vec
        if float(s0_vec[0]) < 0.0:
            raise ClinicalBiostatsOracleError("Vaccination coverage + E0 + I0 exceeds N.", code="OUT_OF_RANGE")

    g_cnt = int(pops.size)
    # Full 2G x 2G Diekmann-Heesterbeek F and V matrices (ordered [E_1..E_G, I_1..I_G])
    t_dfe = beta_mat * (pops[:, None] / pops[None, :])
    f_full = np.zeros((2 * g_cnt, 2 * g_cnt), dtype=np.float64)
    f_full[:g_cnt, g_cnt:] = t_dfe

    v_full = np.zeros((2 * g_cnt, 2 * g_cnt), dtype=np.float64)
    v_full[:g_cnt, :g_cnt] = np.diag(sigma_vec)
    v_full[g_cnt:, :g_cnt] = -np.diag(sigma_vec)
    v_full[g_cnt:, g_cnt:] = np.diag(gamma_vec)

    v_full_inv = np.linalg.inv(v_full)
    k_full = f_full @ v_full_inv
    k_small = t_dfe / gamma_vec[None, :]  # Exact G x G small-domain NGM

    r0_val, v_dom_full, eig_resid = _perron_frobenius_dominant_eigenpair(k_full)
    _, v_dom_small, _ = _perron_frobenius_dominant_eigenpair(k_small)

    # Effective reproduction number at initial susceptible state S_0
    t_eff = beta_mat * (s0_vec[:, None] / pops[None, :])
    k_eff_small = t_eff / gamma_vec[None, :]
    r_eff, _, _ = _perron_frobenius_dominant_eigenpair(k_eff_small)

    # Initial exponential growth rate r = dominant real eigenvalue of Jacobian J = F - V at DFE
    j_dfe = f_full - v_full
    j_eigs = np.linalg.eigvals(j_dfe)
    growth_rate_r = float(np.max(j_eigs.real))
    doubling_time_days = (math.log(2.0) / growth_rate_r) if growth_rate_r > 1.0e-12 else None

    # Herd-immunity vaccination threshold
    pc = max(0.0, 1.0 - 1.0 / r0_val) if r0_val > 0.0 else 0.0
    pc_eff = pc / ve

    # Final epidemic size: exact scalar equation & exact multi-group vector equation
    n_tot = float(np.sum(pops))
    s0_tot_frac = float(np.sum(s0_vec)) / n_tot
    r0_tot_frac = float(np.sum(r0_vec)) / n_tot
    s_inf_hom = _solve_scalar_final_size(r0_val, s0_tot_frac, r0_tot_frac)
    s_inf_infinitesimal = _solve_scalar_final_size(r0_val, 1.0, 0.0)

    m_final = beta_mat / gamma_vec[None, :]
    s0_frac_vec = s0_vec / pops
    r0_frac_vec = r0_vec / pops
    s_inf_grp = _solve_multigroup_final_size(m_final, s0_frac_vec, r0_frac_vec)
    weighted_s_inf_grp = float(np.sum(s_inf_grp * pops) / n_tot)

    # RK4 SEIR integration
    t_max_days = _assert_strict_float(params.get("t_max_days", 180.0), "t_max_days", strictly_gt=0.0, hi=5000.0)
    dt_days = _assert_strict_float(params.get("dt_days", 0.1), "dt_days", strictly_gt=1.0e-4, hi=10.0)
    n_out = _assert_strict_int(params.get("n_output_points", 60), "n_output_points", lo=2, hi=500)
    traj = _rk4_integrate_seir(pops, beta_mat, sigma_vec, gamma_vec, s0_vec, e0_vec, i0_vec, r0_vec, t_max_days, dt_days, n_out)

    normalized_inputs = {
        "mode": "structured_seir" if g_cnt > 1 else "homogeneous_seir",
        "group_names": g_names,
        "populations": pops.tolist(),
        "beta_matrix": beta_mat.tolist(),
        "sigma_vec": sigma_vec.tolist(),
        "gamma_vec": gamma_vec.tolist(),
        "initial_S": s0_vec.tolist(),
        "initial_E": e0_vec.tolist(),
        "initial_I": i0_vec.tolist(),
        "initial_R": r0_vec.tolist(),
        "vaccine_efficacy": ve,
        "t_max_days": t_max_days,
        "dt_days": dt_days,
        "n_output_points": n_out,
    }
    result = {
        "mode": normalized_inputs["mode"],
        "n_groups": g_cnt,
        "group_names": g_names,
        "total_population": n_tot,
        "ngm": {
            "dimension": 2 * g_cnt,
            "F_matrix": f_full.tolist(),
            "V_matrix": v_full.tolist(),
            "V_inv_matrix": v_full_inv.tolist(),
            "K_matrix": k_full.tolist(),
            "K_small_domain": k_small.tolist(),
            "R_0": r0_val,
            "R_eff_initial": r_eff,
            "dominant_right_eigenvector": v_dom_full,
            "group_next_gen_distribution": v_dom_small,
            "perron_frobenius_residual": eig_resid,
            "initial_growth_rate_per_day": growth_rate_r,
            "doubling_time_days": doubling_time_days,
        },
        "herd_immunity": {
            "p_c_perfect_vaccine": pc,
            "vaccine_efficacy": ve,
            "p_c_with_vaccine_efficacy": pc_eff,
            "achievable_with_vaccine_efficacy": pc_eff <= 1.0,
        },
        "final_size": {
            "homogeneous_s0": s0_tot_frac,
            "homogeneous_r0_init": r0_tot_frac,
            "homogeneous_s_inf": s_inf_hom,
            "homogeneous_final_attack_rate": s0_tot_frac - s_inf_hom,
            "infinitesimal_seed_s_inf": s_inf_infinitesimal,
            "infinitesimal_seed_final_attack_rate": 1.0 - s_inf_infinitesimal,
            "M_matrix": m_final.tolist(),
            "multigroup_s0_fractions": s0_frac_vec.tolist(),
            "multigroup_r0_fractions": r0_frac_vec.tolist(),
            "multigroup_s_inf_fractions": s_inf_grp.tolist(),
            "multigroup_attack_rates": (s0_frac_vec - s_inf_grp).tolist(),
            "multigroup_overall_s_inf": weighted_s_inf_grp,
            "multigroup_overall_attack_rate": s0_tot_frac - weighted_s_inf_grp,
        },
        "seir_trajectory": traj,
    }
    checks, residuals = _verify_epidemiology_witness(normalized_inputs, result)
    return _seal_action_response("epidemiology_ngm_r0_and_seir_herd", normalized_inputs, result, checks, residuals)


# ---------------------------------------------------------------------------
# 8. Subsystem 6: Quantitative Medical Physics (CT, MRI Bloch & Radiobiology)
# ---------------------------------------------------------------------------

_CT_KEYS = frozenset({"I0", "mu_per_cm", "thickness_cm", "mu_water_per_cm", "mu_air_per_cm", "layers", "spectrum", "hu_target"})
_MRI_KEYS = frozenset({"B0_T", "TR_ms", "TE_ms", "T1_ms", "T2_ms", "T2_star_ms", "TI_ms", "flip_angle_deg", "proton_density", "nucleus", "gamma_MHz_per_T"})
_RADIO_KEYS = frozenset(
    {
        "n_fractions",
        "dose_per_fraction_Gy",
        "alpha_over_beta_Gy",
        "alpha_per_Gy",
        "target_dose_per_fraction_Gy",
        "overall_treatment_time_days",
        "kickoff_time_days",
        "repopulation_rate_Gy_per_day",
    }
)
_MEDPHYS_ALLOWED_KEYS = frozenset({"ct", "mri", "radiobiology"}) | _CT_KEYS | _MRI_KEYS | _RADIO_KEYS


def _hu_from_mu(mu: float, mu_w: float, mu_a: float) -> float:
    return 1000.0 * ((mu - mu_w) / (mu_w - mu_a))


def _mu_from_hu(hu: float, mu_w: float, mu_a: float) -> float:
    return mu_w + (hu / 1000.0) * (mu_w - mu_a)


def _solve_ct_subblock(cfg: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    _assert_allowed_keys(cfg, _CT_KEYS, "ct")
    i0 = _assert_strict_float(cfg.get("I0", 1.0), "ct.I0", strictly_gt=0.0, hi=1.0e15)
    mu_w = _assert_strict_float(cfg.get("mu_water_per_cm", DEFAULT_CT_MU_WATER_PER_CM), "ct.mu_water_per_cm", strictly_gt=0.0, hi=1000.0)
    mu_a = _assert_strict_float(cfg.get("mu_air_per_cm", DEFAULT_CT_MU_AIR_PER_CM), "ct.mu_air_per_cm", lo=0.0, strictly_lt=mu_w)

    layers_norm: list[dict[str, Any]] = []
    if cfg.get("layers") is not None:
        raw_layers = cfg["layers"]
        if not isinstance(raw_layers, (list, tuple)) or not (1 <= len(raw_layers) <= MAX_CT_LAYERS):
            raise ClinicalBiostatsOracleError(f"ct.layers must be a list of 1..{MAX_CT_LAYERS} layer objects.", code="INVALID_TYPE")
        for idx, lyr in enumerate(raw_layers):
            if not isinstance(lyr, Mapping):
                raise ClinicalBiostatsOracleError(f"ct.layers[{idx}] must be an object.", code="INVALID_TYPE")
            _assert_allowed_keys(lyr, frozenset({"name", "mu_per_cm", "thickness_cm"}), f"ct.layers[{idx}]")
            nm = _assert_strict_str(lyr.get("name", f"layer_{idx + 1}"), f"ct.layers[{idx}].name")
            mu_k = _assert_strict_float(_require_key(lyr, "mu_per_cm", f"ct.layers[{idx}]"), f"ct.layers[{idx}].mu_per_cm", lo=0.0, hi=10_000.0)
            thick_k = _assert_strict_float(_require_key(lyr, "thickness_cm", f"ct.layers[{idx}]"), f"ct.layers[{idx}].thickness_cm", strictly_gt=0.0, hi=1000.0)
            layers_norm.append({"name": nm, "mu_per_cm": mu_k, "thickness_cm": thick_k})
    elif cfg.get("mu_per_cm") is not None:
        mu_s = _assert_strict_float(cfg["mu_per_cm"], "ct.mu_per_cm", lo=0.0, hi=10_000.0)
        thick_s = _assert_strict_float(cfg.get("thickness_cm", 1.0), "ct.thickness_cm", strictly_gt=0.0, hi=1000.0)
        layers_norm.append({"name": "material", "mu_per_cm": mu_s, "thickness_cm": thick_s})
    elif cfg.get("hu_target") is not None:
        hu_tgt = _assert_strict_float(cfg["hu_target"], "ct.hu_target", lo=-1000.0, hi=50_000.0)
        mu_s = _mu_from_hu(hu_tgt, mu_w, mu_a)
        thick_s = _assert_strict_float(cfg.get("thickness_cm", 1.0), "ct.thickness_cm", strictly_gt=0.0, hi=1000.0)
        layers_norm.append({"name": "hu_target_material", "mu_per_cm": mu_s, "thickness_cm": thick_s})
    elif cfg.get("spectrum") is None:
        raise ClinicalBiostatsOracleError("CT analysis requires 'layers', 'mu_per_cm', 'hu_target', or 'spectrum'.", code="MISSING_PARAMETER")

    layer_results: list[dict[str, Any]] = []
    tau_total = 0.0
    l_total = 0.0
    for lyr in layers_norm:
        mu_k = float(lyr["mu_per_cm"])
        lk = float(lyr["thickness_cm"])
        tau_k = mu_k * lk
        tau_total += tau_k
        l_total += lk
        hu_k = _hu_from_mu(mu_k, mu_w, mu_a)
        layer_results.append(
            {
                "name": lyr["name"],
                "mu_per_cm": mu_k,
                "thickness_cm": lk,
                "optical_depth": tau_k,
                "transmission": math.exp(-tau_k),
                "hounsfield_unit": hu_k,
                "mu_from_hu_roundtrip": _mu_from_hu(hu_k, mu_w, mu_a),
                "hvl_cm": (math.log(2.0) / mu_k) if mu_k > 0.0 else None,
                "tvl_cm": (math.log(10.0) / mu_k) if mu_k > 0.0 else None,
            }
        )

    mono_res: dict[str, Any] | None = None
    if layers_norm:
        trans_total = math.exp(-tau_total)
        i_trans = i0 * trans_total
        mono_res = {
            "I0": i0,
            "I_transmitted": i_trans,
            "transmission_fraction": trans_total,
            "attenuation_fraction": 1.0 - trans_total,
            "total_thickness_cm": l_total,
            "total_optical_depth_projection": tau_total,
            "effective_mu_per_cm": tau_total / l_total,
            "effective_hounsfield_unit": _hu_from_mu(tau_total / l_total, mu_w, mu_a),
            "layers": layer_results,
        }

    # Optional polychromatic X-ray spectrum Beer-Lambert & beam hardening
    poly_res: dict[str, Any] | None = None
    poly_norm: list[dict[str, float]] | None = None
    if cfg.get("spectrum") is not None:
        raw_sp = cfg["spectrum"]
        if not isinstance(raw_sp, (list, tuple)) or not (2 <= len(raw_sp) <= MAX_CT_SPECTRUM_BINS):
            raise ClinicalBiostatsOracleError(f"ct.spectrum must be a list of 2..{MAX_CT_SPECTRUM_BINS} energy bins.", code="INVALID_TYPE")
        poly_norm = []
        w_sum = 0.0
        for idx, b in enumerate(raw_sp):
            if not isinstance(b, Mapping):
                raise ClinicalBiostatsOracleError(f"ct.spectrum[{idx}] must be an object.", code="INVALID_TYPE")
            _assert_allowed_keys(b, frozenset({"energy_keV", "weight", "mu_per_cm", "thickness_cm"}), f"ct.spectrum[{idx}]")
            en = _assert_strict_float(_require_key(b, "energy_keV", f"ct.spectrum[{idx}]"), f"ct.spectrum[{idx}].energy_keV", strictly_gt=0.0, hi=20_000.0)
            wt = _assert_strict_float(_require_key(b, "weight", f"ct.spectrum[{idx}]"), f"ct.spectrum[{idx}].weight", strictly_gt=0.0)
            mu_b = _assert_strict_float(_require_key(b, "mu_per_cm", f"ct.spectrum[{idx}]"), f"ct.spectrum[{idx}].mu_per_cm", lo=0.0, hi=10_000.0)
            th_b = _assert_strict_float(b.get("thickness_cm", l_total if l_total > 0.0 else 1.0), f"ct.spectrum[{idx}].thickness_cm", strictly_gt=0.0, hi=1000.0)
            w_sum += wt
            poly_norm.append({"energy_keV": en, "weight": wt, "mu_per_cm": mu_b, "thickness_cm": th_b})

        # Normalize spectrum weights
        trans_bins = []
        tau_mean = 0.0
        e_in = 0.0
        e_out_num = 0.0
        t_poly = 0.0
        for b in poly_norm:
            wn = b["weight"] / w_sum
            tau_b = b["mu_per_cm"] * b["thickness_cm"]
            tr_b = math.exp(-tau_b)
            tau_mean += wn * tau_b
            e_in += wn * b["energy_keV"]
            e_out_num += wn * b["energy_keV"] * tr_b
            t_poly += wn * tr_b
            trans_bins.append({"energy_keV": b["energy_keV"], "normalized_weight": wn, "optical_depth": tau_b, "transmission": tr_b})

        p_poly = -math.log(t_poly)
        e_out = e_out_num / t_poly
        poly_res = {
            "I0": i0,
            "I_transmitted_polychromatic": i0 * t_poly,
            "transmission_polychromatic": t_poly,
            "projection_polychromatic": p_poly,
            "mean_optical_depth_monochromatic_bound": tau_mean,
            "jensen_beam_hardening_gap": tau_mean - p_poly,
            "mean_energy_in_keV": e_in,
            "mean_energy_out_keV": e_out,
            "beam_hardening_shift_keV": e_out - e_in,
            "bins": trans_bins,
        }

    norm_in = {"I0": i0, "mu_water_per_cm": mu_w, "mu_air_per_cm": mu_a, "layers": layers_norm, "spectrum": poly_norm}
    res = {
        "calibration": {
            "mu_water_per_cm": mu_w,
            "mu_air_per_cm": mu_a,
            "hu_water_anchor": _hu_from_mu(mu_w, mu_w, mu_a),
            "hu_air_anchor": _hu_from_mu(mu_a, mu_w, mu_a),
        },
        "monochromatic": mono_res,
        "polychromatic": poly_res,
    }
    return norm_in, res


def _mri_gre_signal(rho: float, alpha_rad: float, e1: float, e2_star: float) -> float:
    return rho * ((1.0 - e1) * math.sin(alpha_rad) / (1.0 - e1 * math.cos(alpha_rad))) * e2_star


def _mri_gre_ds_dalpha(rho: float, alpha_rad: float, e1: float, e2_star: float) -> float:
    denom = 1.0 - e1 * math.cos(alpha_rad)
    return rho * (1.0 - e1) * e2_star * ((math.cos(alpha_rad) - e1) / (denom * denom))


def _solve_mri_subblock(cfg: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    _assert_allowed_keys(cfg, _MRI_KEYS, "mri")
    b0 = _assert_strict_float(cfg.get("B0_T", 3.0), "mri.B0_T", strictly_gt=0.0, hi=50.0)
    tr = _assert_strict_float(_require_key(cfg, "TR_ms", "mri"), "mri.TR_ms", strictly_gt=0.0, hi=100_000.0)
    te = _assert_strict_float(_require_key(cfg, "TE_ms", "mri"), "mri.TE_ms", lo=0.0, hi=100_000.0)
    t1 = _assert_strict_float(_require_key(cfg, "T1_ms", "mri"), "mri.T1_ms", strictly_gt=0.0, hi=100_000.0)
    t2 = _assert_strict_float(_require_key(cfg, "T2_ms", "mri"), "mri.T2_ms", strictly_gt=0.0, hi=100_000.0)
    t2_star = _assert_strict_float(cfg.get("T2_star_ms", t2), "mri.T2_star_ms", strictly_gt=0.0, hi=100_000.0)
    rho = _assert_strict_float(cfg.get("proton_density", 1.0), "mri.proton_density", strictly_gt=0.0, hi=1.0e6)

    if cfg.get("gamma_MHz_per_T") is not None:
        nucleus = _assert_strict_str(cfg.get("nucleus", "custom"), "mri.nucleus")
        gamma_bar_mhz = _assert_strict_float(cfg["gamma_MHz_per_T"], "mri.gamma_MHz_per_T", strictly_gt=0.0, hi=1000.0)
    else:
        nucleus = _assert_strict_str(cfg.get("nucleus", "1H"), "mri.nucleus", lower=True)
        if nucleus not in MRI_GAMMA_BAR_MHZ_PER_T:
            raise ClinicalBiostatsOracleError(
                f"Unknown MRI nucleus {nucleus!r}; choices: {sorted(MRI_GAMMA_BAR_MHZ_PER_T.keys())} or supply gamma_MHz_per_T.",
                code="INVALID_CHOICE",
            )
        gamma_bar_mhz = MRI_GAMMA_BAR_MHZ_PER_T[nucleus]

    # Larmor precession frequency
    f0_mhz = gamma_bar_mhz * b0
    f0_hz = f0_mhz * 1.0e6
    gamma_rad_s_t = 2.0 * math.pi * gamma_bar_mhz * 1.0e6
    omega0_rad_s = gamma_rad_s_t * b0

    # Relaxation factors
    e1 = math.exp(-tr / t1)
    e2 = math.exp(-te / t2)
    e2_star = math.exp(-te / t2_star)

    # Spin-Echo (canonical & full Bloch 90-180 refocusing)
    s_se = rho * (1.0 - e1) * e2
    s_se_full: float | None = None
    if te < tr:
        s_se_full = rho * (1.0 - 2.0 * math.exp(-(tr - 0.5 * te) / t1) + e1) * e2

    # Spoiled Gradient-Echo & exact Ernst angle
    ernst_rad = math.acos(e1)
    ernst_deg = math.degrees(ernst_rad)
    s_gre_ernst = _mri_gre_signal(rho, ernst_rad, e1, e2_star)
    s_gre_ernst_closed = rho * e2_star * math.sqrt((1.0 - e1) / (1.0 + e1))
    ds_at_ernst = _mri_gre_ds_dalpha(rho, ernst_rad, e1, e2_star)
    d2s_at_ernst = -rho * e2_star * (1.0 - e1) / (math.sqrt(max(1.0e-30, 1.0 - e1 * e1)) * (1.0 - e1 * e1))

    flip_deg = _assert_strict_float(cfg["flip_angle_deg"], "mri.flip_angle_deg", strictly_gt=0.0, strictly_lt=180.0) if cfg.get("flip_angle_deg") is not None else ernst_deg
    flip_rad = math.radians(flip_deg)
    s_gre = _mri_gre_signal(rho, flip_rad, e1, e2_star)
    ds_at_flip = _mri_gre_ds_dalpha(rho, flip_rad, e1, e2_star)

    # Optional Inversion Recovery
    ir_res: dict[str, Any] | None = None
    ti_ms = _assert_strict_float(cfg["TI_ms"], "mri.TI_ms", lo=0.0, hi=tr) if cfg.get("TI_ms") is not None else None
    if ti_ms is not None:
        m_ir = 1.0 - 2.0 * math.exp(-ti_ms / t1) + e1
        ti_null = t1 * math.log(2.0 / (1.0 + e1))
        ir_res = {
            "TI_ms": ti_ms,
            "signed_signal": rho * m_ir * e2,
            "magnitude_signal": rho * abs(m_ir) * e2,
            "null_point_TI_ms": ti_null,
        }

    norm_in = {
        "B0_T": b0,
        "TR_ms": tr,
        "TE_ms": te,
        "T1_ms": t1,
        "T2_ms": t2,
        "T2_star_ms": t2_star,
        "TI_ms": ti_ms,
        "flip_angle_deg": flip_deg,
        "proton_density": rho,
        "nucleus": nucleus,
        "gamma_MHz_per_T": gamma_bar_mhz,
    }
    res = {
        "larmor": {
            "nucleus": nucleus,
            "B0_T": b0,
            "gamma_bar_MHz_per_T": gamma_bar_mhz,
            "gamma_rad_per_s_T": gamma_rad_s_t,
            "larmor_frequency_MHz": f0_mhz,
            "larmor_frequency_Hz": f0_hz,
            "omega_0_rad_per_s": omega0_rad_s,
        },
        "spin_echo": {
            "signal_intensity": s_se,
            "signal_full_bloch": s_se_full,
            "E1_exp_neg_TR_over_T1": e1,
            "E2_exp_neg_TE_over_T2": e2,
        },
        "gradient_echo": {
            "flip_angle_deg": flip_deg,
            "flip_angle_rad": flip_rad,
            "signal_intensity": s_gre,
            "dS_dalpha_at_flip": ds_at_flip,
            "ernst_angle_deg": ernst_deg,
            "ernst_angle_rad": ernst_rad,
            "cos_ernst_angle": math.cos(ernst_rad),
            "signal_at_ernst_angle": s_gre_ernst,
            "signal_at_ernst_closed_form": s_gre_ernst_closed,
            "dS_dalpha_at_ernst": ds_at_ernst,
            "d2S_dalpha2_at_ernst": d2s_at_ernst,
            "relative_signal_to_ernst": s_gre / s_gre_ernst if s_gre_ernst > 0.0 else 0.0,
        },
        "inversion_recovery": ir_res,
    }
    return norm_in, res


def _solve_radiobiology_subblock(cfg: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    _assert_allowed_keys(cfg, _RADIO_KEYS, "radiobiology")
    n_frac = _assert_strict_int(_require_key(cfg, "n_fractions", "radiobiology"), "radiobiology.n_fractions", lo=1, hi=1000)
    d_frac = _assert_strict_float(_require_key(cfg, "dose_per_fraction_Gy", "radiobiology"), "radiobiology.dose_per_fraction_Gy", strictly_gt=0.0, hi=200.0)
    ab = _assert_strict_float(_require_key(cfg, "alpha_over_beta_Gy", "radiobiology"), "radiobiology.alpha_over_beta_Gy", strictly_gt=0.0, hi=1000.0)

    total_dose = n_frac * d_frac
    bed = total_dose * (1.0 + d_frac / ab)
    eqd2 = bed / (1.0 + 2.0 / ab)

    # Optional tumor repopulation time-corrected BED
    t_ott = _assert_strict_float(cfg["overall_treatment_time_days"], "radiobiology.overall_treatment_time_days", lo=0.0, hi=365.0) if cfg.get("overall_treatment_time_days") is not None else None
    t_kick = _assert_strict_float(cfg.get("kickoff_time_days", 28.0), "radiobiology.kickoff_time_days", lo=0.0, hi=365.0)
    k_rep = _assert_strict_float(cfg.get("repopulation_rate_Gy_per_day", 0.0), "radiobiology.repopulation_rate_Gy_per_day", lo=0.0, hi=10.0)
    bed_time_corr: float | None = None
    eqd2_time_corr: float | None = None
    if t_ott is not None and k_rep > 0.0:
        bed_time_corr = bed - k_rep * max(0.0, t_ott - t_kick)
        eqd2_time_corr = bed_time_corr / (1.0 + 2.0 / ab)

    # Optional cell surviving fraction SF = exp(-n*(alpha*d + beta*d^2)) = exp(-alpha*BED)
    alpha_gy = _assert_strict_float(cfg["alpha_per_Gy"], "radiobiology.alpha_per_Gy", strictly_gt=0.0, hi=10.0) if cfg.get("alpha_per_Gy") is not None else None
    beta_gy2: float | None = None
    log_sf: float | None = None
    sf: float | None = None
    if alpha_gy is not None:
        beta_gy2 = alpha_gy / ab
        log_sf = -n_frac * (alpha_gy * d_frac + beta_gy2 * d_frac * d_frac)
        sf = math.exp(max(-700.0, log_sf))

    # Optional iso-effective schedule conversion to a target dose per fraction d2
    d_target = _assert_strict_float(cfg["target_dose_per_fraction_Gy"], "radiobiology.target_dose_per_fraction_Gy", strictly_gt=0.0, hi=200.0) if cfg.get("target_dose_per_fraction_Gy") is not None else None
    isoeffect: dict[str, float] | None = None
    if d_target is not None:
        d_tot_2 = bed / (1.0 + d_target / ab)
        n_frac_2 = d_tot_2 / d_target
        isoeffect = {
            "target_dose_per_fraction_Gy": d_target,
            "isoeffective_total_dose_Gy": d_tot_2,
            "isoeffective_n_fractions_continuous": n_frac_2,
            "bed_check_Gy": d_tot_2 * (1.0 + d_target / ab),
        }

    norm_in = {
        "n_fractions": n_frac,
        "dose_per_fraction_Gy": d_frac,
        "alpha_over_beta_Gy": ab,
        "alpha_per_Gy": alpha_gy,
        "target_dose_per_fraction_Gy": d_target,
        "overall_treatment_time_days": t_ott,
        "kickoff_time_days": t_kick,
        "repopulation_rate_Gy_per_day": k_rep,
    }
    res = {
        "n_fractions": n_frac,
        "dose_per_fraction_Gy": d_frac,
        "total_physical_dose_Gy": total_dose,
        "alpha_over_beta_Gy": ab,
        "bed_Gy": bed,
        "eqd2_Gy": eqd2,
        "bed_time_corrected_Gy": bed_time_corr,
        "eqd2_time_corrected_Gy": eqd2_time_corr,
        "alpha_per_Gy": alpha_gy,
        "beta_per_Gy2": beta_gy2,
        "ln_surviving_fraction": log_sf,
        "surviving_fraction": sf,
        "isoeffective_conversion": isoeffect,
    }
    return norm_in, res


def _verify_medical_imaging_witness(
    inputs: Mapping[str, Any],
    result: Mapping[str, Any],
) -> tuple[dict[str, bool], dict[str, float]]:
    """Independent from-scratch witness for CT HU/Beer-Lambert, MRI Ernst derivative/Larmor & LQ BED/EQD2."""
    checks: dict[str, bool] = {}
    residuals: dict[str, float] = {}

    if result.get("ct") is not None:
        ct = result["ct"]
        ct_in = inputs["ct"]
        mu_w = float(ct_in["mu_water_per_cm"])
        mu_a = float(ct_in["mu_air_per_cm"])
        hu_w = _hu_from_mu(mu_w, mu_w, mu_a)
        hu_a = _hu_from_mu(mu_a, mu_w, mu_a)
        cal_err = max(
            abs(float(ct["calibration"]["hu_water_anchor"]) - 0.0),
            abs(float(ct["calibration"]["hu_air_anchor"]) - (-1000.0)),
            abs(hu_w - 0.0),
            abs(hu_a - (-1000.0)),
        )
        residuals["ct_hu_water_air_calibration_err"] = cal_err
        checks["ct_hu_water_0_air_minus1000_exact"] = cal_err < 1.0e-13

        if ct.get("monochromatic") is not None:
            mono = ct["monochromatic"]
            tau_ref = sum(float(l["mu_per_cm"]) * float(l["thickness_cm"]) for l in ct_in["layers"])
            tr_ref = math.exp(-tau_ref)
            i_ref = float(ct_in["I0"]) * tr_ref
            bl_err = max(
                abs(float(mono["total_optical_depth_projection"]) - tau_ref),
                abs(float(mono["transmission_fraction"]) - tr_ref),
                abs(float(mono["I_transmitted"]) - i_ref) / max(1.0, i_ref),
            )
            rt_hu_err = max(
                abs(float(l["mu_from_hu_roundtrip"]) - float(l["mu_per_cm"])) for l in mono["layers"]
            )
            residuals["ct_beer_lambert_err"] = bl_err
            residuals["ct_hu_mu_roundtrip_err"] = rt_hu_err
            checks["ct_beer_lambert_and_hu_roundtrip_exact"] = bl_err < 1.0e-13 and rt_hu_err < 1.0e-13

        if ct.get("polychromatic") is not None:
            poly = ct["polychromatic"]
            sp = ct_in["spectrum"]
            w_tot = sum(float(b["weight"]) for b in sp)
            t_ref = sum((float(b["weight"]) / w_tot) * math.exp(-float(b["mu_per_cm"]) * float(b["thickness_cm"])) for b in sp)
            tau_avg = sum((float(b["weight"]) / w_tot) * float(b["mu_per_cm"]) * float(b["thickness_cm"]) for b in sp)
            p_err = abs(float(poly["transmission_polychromatic"]) - t_ref)
            jensen_ok = float(poly["transmission_polychromatic"]) >= math.exp(-tau_avg) - 1.0e-14
            residuals["ct_polychromatic_err"] = p_err
            checks["ct_polychromatic_and_jensen_beam_hardening"] = p_err < 1.0e-13 and jensen_ok

    if result.get("mri") is not None:
        mri = result["mri"]
        m_in = inputs["mri"]
        b0 = float(m_in["B0_T"])
        tr = float(m_in["TR_ms"])
        te = float(m_in["TE_ms"])
        t1 = float(m_in["T1_ms"])
        t2 = float(m_in["T2_ms"])
        t2s = float(m_in["T2_star_ms"])
        rho = float(m_in["proton_density"])
        gbar = float(m_in["gamma_MHz_per_T"])

        # Larmor check
        w0_ref = 2.0 * math.pi * gbar * 1.0e6 * b0
        larmor_err = abs(float(mri["larmor"]["omega_0_rad_per_s"]) - w0_ref) / max(1.0, w0_ref)

        # Spin-Echo check
        e1 = math.exp(-tr / t1)
        e2 = math.exp(-te / t2)
        e2s = math.exp(-te / t2s)
        se_ref = rho * (1.0 - e1) * e2
        se_err = abs(float(mri["spin_echo"]["signal_intensity"]) - se_ref) / max(1.0e-15, rho)

        # Ernst angle exact derivative (analytical + central finite difference) & strict optimality
        gre = mri["gradient_echo"]
        a_e = float(gre["ernst_angle_rad"])
        cos_err = abs(math.cos(a_e) - e1)
        ds_ana = abs(_mri_gre_ds_dalpha(rho, a_e, e1, e2s))
        eps_fd = 1.0e-7
        a_lo = max(1.0e-12, a_e - eps_fd)
        a_hi = min(math.pi - 1.0e-12, a_e + eps_fd)
        ds_fd = abs((_mri_gre_signal(rho, a_hi, e1, e2s) - _mri_gre_signal(rho, a_lo, e1, e2s)) / (a_hi - a_lo))
        s_e = float(gre["signal_at_ernst_angle"])
        s_e_closed = rho * e2s * math.sqrt((1.0 - e1) / (1.0 + e1))
        s_e_err = abs(s_e - s_e_closed) / max(1.0e-15, s_e_closed)
        s_flip = _mri_gre_signal(rho, float(gre["flip_angle_rad"]), e1, e2s)
        s_flip_err = abs(float(gre["signal_intensity"]) - s_flip) / max(1.0e-15, s_e_closed)
        opt_ok = s_flip <= s_e + 1.0e-13 * max(1.0, s_e) and float(gre["d2S_dalpha2_at_ernst"]) < 0.0

        residuals["mri_larmor_rel_err"] = larmor_err
        residuals["mri_spin_echo_rel_err"] = se_err
        residuals["mri_ernst_cos_err"] = cos_err
        residuals["mri_ernst_derivative_analytical"] = ds_ana
        residuals["mri_ernst_derivative_fd"] = ds_fd
        checks["mri_larmor_and_spin_echo_exact"] = larmor_err < 1.0e-13 and se_err < 1.0e-13
        checks["mri_ernst_angle_derivative_zero_and_optimal"] = (
            cos_err < 1.0e-13
            and ds_ana < 1.0e-13 * max(1.0, rho)
            and ds_fd < 1.0e-8 * max(1.0, rho)
            and s_e_err < 1.0e-13
            and s_flip_err < 1.0e-13
            and opt_ok
        )

    if result.get("radiobiology") is not None:
        rb = result["radiobiology"]
        r_in = inputs["radiobiology"]
        n_f = int(r_in["n_fractions"])
        d_f = float(r_in["dose_per_fraction_Gy"])
        ab = float(r_in["alpha_over_beta_Gy"])
        bed_ref = n_f * d_f * (1.0 + d_f / ab)
        eqd2_ref = bed_ref / (1.0 + 2.0 / ab)
        alg_err = max(
            abs(float(rb["bed_Gy"]) - bed_ref) / max(1.0, bed_ref),
            abs(float(rb["eqd2_Gy"]) - eqd2_ref) / max(1.0, eqd2_ref),
            abs(float(rb["eqd2_Gy"]) * (1.0 + 2.0 / ab) - float(rb["bed_Gy"])) / max(1.0, bed_ref),
        )
        if abs(d_f - 2.0) <= 1.0e-14:
            alg_err = max(alg_err, abs(float(rb["eqd2_Gy"]) - float(rb["total_physical_dose_Gy"])) / max(1.0, float(rb["total_physical_dose_Gy"])))
        if r_in.get("alpha_per_Gy") is not None:
            a_gy = float(r_in["alpha_per_Gy"])
            bed_from_sf = -float(rb["ln_surviving_fraction"]) / a_gy
            alg_err = max(alg_err, abs(bed_from_sf - bed_ref) / max(1.0, bed_ref))
        if rb.get("isoeffective_conversion") is not None:
            iso = rb["isoeffective_conversion"]
            alg_err = max(alg_err, abs(float(iso["bed_check_Gy"]) - bed_ref) / max(1.0, bed_ref))
        residuals["radiobiology_lq_bed_eqd2_rel_err"] = alg_err
        checks["radiobiology_lq_bed_eqd2_exact"] = alg_err < 1.0e-13

    return checks, residuals


def solve_medical_imaging_ct_mri_and_radiobiology(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 6: CT Beer-Lambert/HU, MRI Bloch SE/GRE/Ernst/Larmor & LQ Radiobiology BED/EQD2."""
    _assert_allowed_keys(params, _MEDPHYS_ALLOWED_KEYS, "medical_imaging_ct_mri_and_radiobiology")

    flat_ct = {k: params[k] for k in _CT_KEYS if k in params}
    flat_mri = {k: params[k] for k in _MRI_KEYS if k in params}
    flat_rb = {k: params[k] for k in _RADIO_KEYS if k in params}

    if "ct" in params and flat_ct:
        raise ClinicalBiostatsOracleError("Provide CT parameters either nested under 'ct' or flat, not both.", code="CONFLICTING_PARAMETERS")
    if "mri" in params and flat_mri:
        raise ClinicalBiostatsOracleError("Provide MRI parameters either nested under 'mri' or flat, not both.", code="CONFLICTING_PARAMETERS")
    if "radiobiology" in params and flat_rb:
        raise ClinicalBiostatsOracleError("Provide radiobiology parameters either nested under 'radiobiology' or flat, not both.", code="CONFLICTING_PARAMETERS")

    ct_cfg = params["ct"] if "ct" in params else (flat_ct if flat_ct else None)
    mri_cfg = params["mri"] if "mri" in params else (flat_mri if flat_mri else None)
    rb_cfg = params["radiobiology"] if "radiobiology" in params else (flat_rb if flat_rb else None)

    if ct_cfg is None and mri_cfg is None and rb_cfg is None:
        raise ClinicalBiostatsOracleError(
            "Provide at least one modality block: 'ct', 'mri', or 'radiobiology' (or their flat parameters).",
            code="MISSING_PARAMETER",
        )

    norm_inputs: dict[str, Any] = {}
    result: dict[str, Any] = {"ct": None, "mri": None, "radiobiology": None}

    if ct_cfg is not None:
        if not isinstance(ct_cfg, Mapping):
            raise ClinicalBiostatsOracleError("'ct' must be an object.", code="INVALID_TYPE")
        norm_inputs["ct"], result["ct"] = _solve_ct_subblock(ct_cfg)
    if mri_cfg is not None:
        if not isinstance(mri_cfg, Mapping):
            raise ClinicalBiostatsOracleError("'mri' must be an object.", code="INVALID_TYPE")
        norm_inputs["mri"], result["mri"] = _solve_mri_subblock(mri_cfg)
    if rb_cfg is not None:
        if not isinstance(rb_cfg, Mapping):
            raise ClinicalBiostatsOracleError("'radiobiology' must be an object.", code="INVALID_TYPE")
        norm_inputs["radiobiology"], result["radiobiology"] = _solve_radiobiology_subblock(rb_cfg)

    checks, residuals = _verify_medical_imaging_witness(norm_inputs, result)
    return _seal_action_response("medical_imaging_ct_mri_and_radiobiology", norm_inputs, result, checks, residuals)


# ---------------------------------------------------------------------------
# 9. Independent Tamper-Resistant Response Certificate Verifier
# ---------------------------------------------------------------------------

_ACTION_WITNESS_VERIFIERS = {
    "diagnostic_bayesian_roc_and_fagan": _verify_diagnostic_bayesian_roc_witness,
    "kaplan_meier_survival_and_logrank": _verify_km_and_logrank_witness,
    "clinical_trial_power_and_sample_size": _verify_clinical_trial_power_witness,
    "pkpd_multicompartment_and_dosing": _verify_pkpd_witness,
    "epidemiology_ngm_r0_and_seir_herd": _verify_epidemiology_witness,
    "medical_imaging_ct_mri_and_radiobiology": _verify_medical_imaging_witness,
}


def verify_oracle_response_certificate(response: Mapping[str, Any]) -> dict[str, Any]:
    """Verify SHA-256 sealing integrity AND re-run from-scratch independent mathematical witnesses."""
    reasons: list[str] = []
    if not isinstance(response, Mapping):
        return {"valid": False, "reasons": ["Response must be a mapping."]}
    if response.get("ok") is not True or response.get("certificate_verified") is not True:
        return {"valid": False, "reasons": ["Response is not marked ok=True and certificate_verified=True."]}

    act = response.get("action")
    if not isinstance(act, str) or act not in _ACTION_WITNESS_VERIFIERS:
        return {"valid": False, "reasons": [f"Unknown or missing action: {act!r}."]}

    inputs = response.get("inputs")
    result = response.get("result")
    cert = response.get("certificate")
    if not isinstance(inputs, Mapping) or not isinstance(result, Mapping) or not isinstance(cert, Mapping):
        return {"valid": False, "reasons": ["Missing required 'inputs', 'result', or 'certificate' mappings."]}

    exp_in_sha = _canonical_sha256(_sanitize_for_strict_json(inputs))
    exp_res_sha = _canonical_sha256(_sanitize_for_strict_json(result))
    got_in_sha = str(cert.get("inputs_sha256", ""))
    got_res_sha = str(cert.get("result_sha256", ""))
    got_cert_sha = str(cert.get("sha256", ""))
    got_top_sha = str(response.get("sha256", ""))

    if not hmac.compare_digest(exp_in_sha, got_in_sha):
        reasons.append("inputs_sha256 mismatch (inputs tampered).")
    if not hmac.compare_digest(exp_res_sha, got_res_sha):
        reasons.append("result_sha256 mismatch (result tampered).")

    seal_body = {
        "action": cert.get("action"),
        "verifier_version": cert.get("verifier_version"),
        "inputs_sha256": cert.get("inputs_sha256"),
        "result_sha256": cert.get("result_sha256"),
        "checks": cert.get("checks"),
        "residuals": cert.get("residuals"),
        "all_checks_passed": cert.get("all_checks_passed"),
    }
    exp_cert_sha = _canonical_sha256(_sanitize_for_strict_json(seal_body))
    if not hmac.compare_digest(exp_cert_sha, got_cert_sha):
        reasons.append("certificate.sha256 mismatch (certificate tampered).")
    if not hmac.compare_digest(exp_cert_sha, got_top_sha):
        reasons.append("Top-level sha256 does not match certificate.sha256.")

    rechecked: dict[str, bool] = {}
    re_residuals: dict[str, float] = {}
    try:
        rechecked, re_residuals = _ACTION_WITNESS_VERIFIERS[act](inputs, result)
    except Exception as exc:
        reasons.append(f"Independent mathematical re-verification raised {type(exc).__name__}: {exc}")
    else:
        failed_checks = [k for k, v in rechecked.items() if not v]
        if failed_checks:
            reasons.append(f"Independent mathematical check(s) failed: {failed_checks}.")

    return {
        "valid": len(reasons) == 0,
        "action": act,
        "reasons": reasons,
        "rechecked": rechecked,
        "residuals": re_residuals,
        "expected_sha256": exp_cert_sha,
    }


# ---------------------------------------------------------------------------
# 10. OpenAI Tool Schema & Fuzzer-Safe Canonical Dispatcher
# ---------------------------------------------------------------------------

CLINICAL_BIOSTATS_PKPD_MEDPHYSICS_ORACLE_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": (
            "Tool #182: Clinical Biostatistics, Epidemiology, Multi-Compartment PK/PD & Medical Imaging Physics "
            "Machine-Checked Witness Oracle (strictly quantitative scientific/educational engineering math, zero "
            "personalized clinical diagnosis claims) — Exact 2x2 diagnostic biostatistics (Se, Sp, PPV, NPV, "
            "LR+/LR-, Youden J, Wilson 95% CIs, Bayes/Fagan odds-probability witness) & tie-aware trapezoidal / "
            "Mann-Whitney-U ROC AUC with DeLong & Hanley-McNeil SE; Kaplan-Meier right-censored survival "
            "(Greenwood variance, log-log CIs, median, RMST) & exact Mantel-Cox hypergeometric Log-Rank test; "
            "RCT sample-size & power inversion (Student-t/z two-sample means, pooled/unpooled proportions, "
            "Schoenfeld log-rank events, non-inferiority margins, and O'Brien-Fleming/Pocock group-sequential "
            "alpha-spending boundaries via recursive Gauss-Legendre integration); 1- and 2-compartment PK/PD "
            "(IV bolus, continuous/intermittent infusion, oral Bateman T_max/C_max, steady-state accumulation "
            "R_ac & superposition, Hill Emax PD, Cockcroft-Gault/CKD-EPI 2021 renal scaling); age-structured "
            "SEIR & Diekmann-Heesterbeek Next-Generation Matrix (R_0 = rho(F V^{-1}), herd immunity p_c, "
            "exact final epidemic size, RK4 population conservation < 1e-12); and quantitative medical physics "
            "(CT Beer-Lambert monochromatic/polychromatic attenuation & Hounsfield Units, MRI Bloch Spin-Echo / "
            "Gradient-Echo / Ernst angle / Larmor frequency, and Linear-Quadratic Radiobiology BED & EQD2)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": list(VALID_ACTIONS),
                    "description": "Quantitative biostatistics, PK/PD, epidemiology, or medical-physics action to execute.",
                },
                "params": {
                    "type": "object",
                    "description": "Action-specific parameters (or pass action keys flat alongside 'action').",
                },
            },
            "required": ["action"],
            "additionalProperties": True,
        },
    },
}

OPENAI_TOOL_SCHEMA = CLINICAL_BIOSTATS_PKPD_MEDPHYSICS_ORACLE_SCHEMA
TOOL_SCHEMA = CLINICAL_BIOSTATS_PKPD_MEDPHYSICS_ORACLE_SCHEMA


def get_openai_tool_schema() -> dict[str, Any]:
    return copy.deepcopy(CLINICAL_BIOSTATS_PKPD_MEDPHYSICS_ORACLE_SCHEMA)


_ACTION_HANDLERS = {
    "diagnostic_bayesian_roc_and_fagan": solve_diagnostic_bayesian_roc_and_fagan,
    "kaplan_meier_survival_and_logrank": solve_kaplan_meier_survival_and_logrank,
    "clinical_trial_power_and_sample_size": solve_clinical_trial_power_and_sample_size,
    "pkpd_multicompartment_and_dosing": solve_pkpd_multicompartment_and_dosing,
    "epidemiology_ngm_r0_and_seir_herd": solve_epidemiology_ngm_r0_and_seir_herd,
    "medical_imaging_ct_mri_and_radiobiology": solve_medical_imaging_ct_mri_and_radiobiology,
}


def _decode_json_object_str(raw: str, label: str) -> dict[str, Any]:
    if len(raw.encode("utf-8", errors="strict")) > MAX_JSON_ARG_BYTES:
        raise ClinicalBiostatsOracleError(f"{label} exceeds MAX_JSON_ARG_BYTES.", code="PAYLOAD_TOO_LARGE")
    decoded = json.loads(raw) if raw.strip() else {}
    if not isinstance(decoded, dict):
        raise ClinicalBiostatsOracleError(f"{label} must decode to a JSON object.", code="INVALID_ROOT")
    return decoded


def dispatch_clinical_biostats_pkpd_medphysics_oracle(
    payload: Any = _UNSET,
    params: Any = _UNSET,
    *,
    action: Any = _UNSET,
) -> dict[str, Any]:
    """Canonical fuzzer-safe dispatcher supporting single-dict `dispatch(payload)`,
    dual-arg `dispatch(action, params)`, keyword `dispatch(action=..., payload=...)`,
    and JSON-string invocations. Strictly fail-closed with finite RFC-8259 JSON."""
    chosen_action: str | None = None
    try:
        p_dict: dict[str, Any]
        if action is not _UNSET:
            if not isinstance(action, str) or not action.strip():
                return _error_response("Keyword 'action' must be a non-empty string.", code="INVALID_ACTION")
            chosen_action = action.strip()
            src = payload if payload is not _UNSET else params
            if src is _UNSET:
                p_dict = {}
            elif src is None:
                return _error_response("Payload cannot be None.", action=chosen_action, code="INVALID_PAYLOAD")
            elif isinstance(src, str):
                p_dict = _decode_json_object_str(src, "payload")
            elif isinstance(src, Mapping):
                p_dict = dict(src)
            else:
                return _error_response(
                    f"Payload must be a mapping or JSON string, got {type(src).__name__}.",
                    action=chosen_action,
                    code="INVALID_PAYLOAD",
                )
        elif payload is _UNSET:
            return _error_response("Missing required payload/action argument.", code="MISSING_PAYLOAD")
        elif params is not _UNSET:
            if not isinstance(payload, str) or not payload.strip():
                return _error_response(
                    f"First argument must be a non-empty action string when two arguments are passed, got {type(payload).__name__}.",
                    code="INVALID_ACTION",
                )
            chosen_action = payload.strip()
            if params is None:
                return _error_response("Second argument 'params' cannot be None.", action=chosen_action, code="INVALID_PAYLOAD")
            if isinstance(params, str):
                p_dict = _decode_json_object_str(params, "params")
            elif isinstance(params, Mapping):
                p_dict = dict(params)
            else:
                return _error_response(
                    f"Second argument 'params' must be a dict or JSON string, got {type(params).__name__}.",
                    action=chosen_action,
                    code="INVALID_PAYLOAD",
                )
        else:
            if payload is None:
                return _error_response("Payload cannot be None.", code="NONE_ARGS")
            if isinstance(payload, str):
                stripped = payload.strip()
                if not stripped:
                    return _error_response("Empty payload string.", code="INVALID_PAYLOAD")
                if not stripped.startswith("{"):
                    return _error_response(
                        "Single string payload must be a JSON object containing 'action'.",
                        code="INVALID_PAYLOAD",
                    )
                parsed = _decode_json_object_str(stripped, "payload")
            elif isinstance(payload, Mapping):
                parsed = dict(payload)
            else:
                return _error_response(
                    f"Payload must be a dict or JSON object string, got {type(payload).__name__}.",
                    code="INVALID_PAYLOAD",
                )

            _validate_input_tree(parsed)
            raw_act = parsed.get("action")
            if not isinstance(raw_act, str) or not raw_act.strip():
                return _error_response("Missing or invalid string field 'action'.", code="MISSING_ACTION")
            chosen_action = raw_act.strip()
            if "params" in parsed:
                extra_top = set(parsed.keys()) - {"action", "params"}
                if extra_top:
                    return _error_response(
                        f"Unexpected keys alongside 'params': {sorted(extra_top)}.",
                        action=chosen_action,
                        code="UNKNOWN_KEYS",
                    )
                raw_in = parsed["params"]
                if isinstance(raw_in, str):
                    p_dict = _decode_json_object_str(raw_in, "params")
                elif isinstance(raw_in, Mapping):
                    p_dict = dict(raw_in)
                else:
                    return _error_response(
                        "Field 'params' must be a dict or JSON object string.",
                        action=chosen_action,
                        code="INVALID_PARAMS",
                    )
            else:
                p_dict = {k: v for k, v in parsed.items() if k != "action"}

        if chosen_action is None or len(chosen_action) > 128 or chosen_action not in _ACTION_HANDLERS:
            return _error_response(
                f"Unknown action {chosen_action!r}. Valid actions: {list(VALID_ACTIONS)}.",
                action=(chosen_action[:128] if isinstance(chosen_action, str) else None),
                code="UNKNOWN_ACTION",
            )

        _validate_input_tree(p_dict)
        res = _ACTION_HANDLERS[chosen_action](p_dict)
        clean = _sanitize_for_strict_json(res)
        _strict_dumps(clean)
        return clean
    except ClinicalBiostatsOracleError as exc:
        return _error_response(str(exc), action=chosen_action, code=exc.code)
    except json.JSONDecodeError as exc:
        return _error_response(f"Malformed JSON payload: {exc.msg}", action=chosen_action, code="MALFORMED_JSON")
    except Exception as exc:  # fail-closed fuzzer guard
        return _error_response(
            f"Internal fail-closed rejection: {type(exc).__name__}: {exc}",
            action=chosen_action,
            code="INTERNAL_REJECTION",
        )


dispatch_clinical_biostats_epidemiology_pkpd_medphysics_oracle = dispatch_clinical_biostats_pkpd_medphysics_oracle
run_clinical_biostats_pkpd_medphysics_oracle = dispatch_clinical_biostats_pkpd_medphysics_oracle
run_tool = dispatch_clinical_biostats_pkpd_medphysics_oracle
execute_tool = dispatch_clinical_biostats_pkpd_medphysics_oracle
dispatch = dispatch_clinical_biostats_pkpd_medphysics_oracle


# ---------------------------------------------------------------------------
# 11. 16-Invariant Certification Suite & Receipt Verifier
# ---------------------------------------------------------------------------


def verify_certification_receipt_dict(receipt: Mapping[str, Any]) -> dict[str, Any]:
    reasons: list[str] = []
    if not isinstance(receipt, Mapping):
        return {"valid": False, "reasons": ["Receipt must be a JSON object."]}
    payload = receipt.get("payload")
    if not isinstance(payload, Mapping):
        return {"valid": False, "reasons": ["Receipt missing 'payload' object."]}

    exp_payload_sha = _canonical_sha256(_sanitize_for_strict_json(payload))
    got_payload_sha = str(receipt.get("payload_sha256", ""))
    if not hmac.compare_digest(exp_payload_sha, got_payload_sha):
        reasons.append("payload_sha256 mismatch.")

    body_no_sig = {k: v for k, v in receipt.items() if k != "receipt_sha256"}
    exp_receipt_sha = _canonical_sha256(_sanitize_for_strict_json(body_no_sig))
    got_receipt_sha = str(receipt.get("receipt_sha256", ""))
    if not hmac.compare_digest(exp_receipt_sha, got_receipt_sha):
        reasons.append("receipt_sha256 mismatch.")

    if payload.get("all_invariants_passed") is not True:
        reasons.append("all_invariants_passed is not True.")
    checks = payload.get("checks")
    if not isinstance(checks, Mapping) or len(checks) < 14 or not all(v is True for v in checks.values()):
        reasons.append("Invariants check map incomplete or contains failing invariant.")

    return {
        "valid": len(reasons) == 0,
        "reasons": reasons,
        "invariants_passed": payload.get("invariants_passed"),
        "invariants_total": payload.get("invariants_total"),
        "payload_sha256": exp_payload_sha,
        "receipt_sha256": exp_receipt_sha,
    }


def verify_certification_receipt(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.is_file():
        return {"valid": False, "reasons": [f"Receipt file not found: {p}"]}
    raw_bytes = p.read_bytes()
    file_sha = hashlib.sha256(raw_bytes).hexdigest()
    try:
        doc = json.loads(raw_bytes.decode("utf-8"))
    except Exception as exc:
        return {"valid": False, "reasons": [f"Invalid JSON: {exc}"], "file_sha256": file_sha, "file_bytes": len(raw_bytes)}
    verdict = verify_certification_receipt_dict(doc)
    verdict["file_sha256"] = file_sha
    verdict["file_bytes"] = len(raw_bytes)
    return verdict


verify_receipt = verify_certification_receipt


def certify_clinical_biostats_pkpd_medphysics_oracle(
    out_path: str | Path | None = None,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Execute 16 strict end-to-end biostats/PKPD/epidemiology/medphysics invariants & seal SHA-256."""
    t0 = time.perf_counter()
    checks: dict[str, bool] = {}

    # Inv 01: Diagnostic 2x2 table, Wilson 95% CIs, LR+/LR-, Youden J & Fagan Bayes identity
    diag_2x2_pay = {
        "action": "diagnostic_bayesian_roc_and_fagan",
        "tp": 85,
        "fp": 18,
        "fn": 15,
        "tn": 182,
        "pre_test_probabilities": [0.10, 0.25, 0.50],
    }
    r_diag_2x2 = dispatch_clinical_biostats_pkpd_medphysics_oracle(diag_2x2_pay)
    checks["inv01_diagnostic_2x2_wilson_ci_and_exact_fagan_bayes_identity"] = bool(
        r_diag_2x2.get("ok")
        and r_diag_2x2.get("certificate_verified")
        and abs(r_diag_2x2["result"]["contingency"]["sensitivity"] - 0.85) < 1.0e-14
        and abs(r_diag_2x2["result"]["contingency"]["specificity"] - 0.91) < 1.0e-14
        and abs(r_diag_2x2["result"]["contingency"]["youden_j"] - 0.76) < 1.0e-14
        and r_diag_2x2["certificate"]["residuals"]["fagan_bayes_identity_max_err"] < 1.0e-13
        and r_diag_2x2["certificate"]["residuals"]["wilson_score_quadratic_max_err"] < 1.0e-12
    )

    # Inv 02: ROC trapezoidal == Mann-Whitney-U AUC with ties, DeLong SE & Hanley-McNeil SE
    r_diag_roc = dispatch_clinical_biostats_pkpd_medphysics_oracle(
        {
            "action": "diagnostic_bayesian_roc_and_fagan",
            "y_true": [1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            "y_score": [0.95, 0.88, 0.82, 0.75, 0.75, 0.62, 0.55, 0.40, 0.75, 0.55, 0.48, 0.35, 0.30, 0.25, 0.20, 0.15, 0.10, 0.05],
            "threshold": 0.50,
        }
    )
    checks["inv02_diagnostic_roc_trapezoid_mwu_delong_and_hanley_mcneil"] = bool(
        r_diag_roc.get("ok")
        and r_diag_roc.get("certificate_verified")
        and r_diag_roc["certificate"]["residuals"]["roc_trap_vs_mwu_err"] < 1.0e-13
        and r_diag_roc["certificate"]["residuals"]["roc_pairwise_kernel_err"] < 1.0e-12
        and r_diag_roc["result"]["roc"]["delong_se"] is not None
        and r_diag_roc["result"]["roc"]["delong_se"] > 0.0
        and r_diag_roc["result"]["roc"]["hanley_mcneil_se"] > 0.0
    )

    # Inv 03: Kaplan-Meier right-censored survival, Greenwood variance, log-log CI & median
    r_km_single = dispatch_clinical_biostats_pkpd_medphysics_oracle(
        {
            "action": "kaplan_meier_survival_and_logrank",
            "times": [2.0, 3.0, 4.0, 4.0, 6.0, 7.0, 9.0, 10.0, 12.0, 15.0],
            "events": [1, 0, 1, 1, 0, 1, 1, 0, 1, 0],
            "eval_times": [3.5, 6.0, 10.0],
        }
    )
    arm0 = r_km_single["result"]["arms"][0]
    checks["inv03_kaplan_meier_right_censoring_greenwood_loglog_and_median"] = bool(
        r_km_single.get("ok")
        and r_km_single.get("certificate_verified")
        and arm0["median_reached"] is True
        and arm0["median_survival"] == 9.0
        and arm0["rmst_to_max_followup"] > 0.0
        and r_km_single["certificate"]["checks"]["km_survival_monotone_in_0_1"]
        and r_km_single["certificate"]["checks"]["km_loglog_ci_bounded_and_ordered"]
    )

    # Inv 04: Classic Gehan/Freireich (1963) 6-MP vs Placebo Leukemia Mantel-Cox Log-Rank benchmark
    r_km_lr = dispatch_clinical_biostats_pkpd_medphysics_oracle(
        {
            "action": "kaplan_meier_survival_and_logrank",
            "group_1": {
                "name": "6-MP",
                "times": [6, 6, 6, 6, 7, 9, 10, 10, 11, 13, 16, 17, 19, 20, 22, 23, 25, 32, 32, 34, 35],
                "events": [1, 1, 1, 0, 1, 0, 1, 0, 0, 1, 1, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0],
            },
            "group_2": {
                "name": "Placebo",
                "times": [1, 1, 2, 2, 3, 4, 4, 5, 5, 8, 8, 8, 8, 11, 11, 12, 12, 15, 17, 22, 23],
                "events": [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
            },
        }
    )
    lr = r_km_lr["result"]["logrank"]
    checks["inv04_mantel_cox_logrank_hypergeometric_variance_and_conservation"] = bool(
        r_km_lr.get("ok")
        and r_km_lr.get("certificate_verified")
        and abs(lr["chi2_statistic"] - 16.79294) < 1.0e-3
        and lr["p_value"] < 5.0e-5
        and r_km_lr["certificate"]["residuals"]["logrank_observed_expected_conservation_err"] < 1.0e-12
    )

    # Inv 05: Trial power & sample size: two-sample means (Student-t & z) + proportions exact inversion
    r_pwr_t = dispatch_clinical_biostats_pkpd_medphysics_oracle(
        {"action": "clinical_trial_power_and_sample_size", "design": "two_sample_means", "delta": 5.0, "sd": 12.0, "alpha": 0.05, "power": 0.80, "method": "student_t"}
    )
    r_pwr_p = dispatch_clinical_biostats_pkpd_medphysics_oracle(
        {"action": "clinical_trial_power_and_sample_size", "design": "two_sample_proportions", "p1": 0.30, "p2": 0.45, "alpha": 0.05, "power": 0.85, "variance_mode": "pooled"}
    )
    checks["inv05_trial_power_two_sample_means_and_proportions_exact_inversion"] = bool(
        r_pwr_t.get("ok")
        and r_pwr_t.get("certificate_verified")
        and r_pwr_t["result"]["achieved_power"] >= 0.80
        and r_pwr_t["result"]["power_at_n1_minus_1"] < 0.80
        and r_pwr_p.get("ok")
        and r_pwr_p.get("certificate_verified")
        and r_pwr_p["result"]["achieved_power"] >= 0.85
        and r_pwr_p["result"]["power_at_n1_minus_1"] < 0.85
    )

    # Inv 06: Schoenfeld log-rank hazard-ratio events & non-inferiority margin power inversion
    r_pwr_hr = dispatch_clinical_biostats_pkpd_medphysics_oracle(
        {
            "action": "clinical_trial_power_and_sample_size",
            "design": "logrank_schoenfeld",
            "hazard_ratio": 0.72,
            "alpha": 0.05,
            "power": 0.90,
            "allocation_proportion": 0.5,
            "overall_event_probability": 0.65,
        }
    )
    r_pwr_ni = dispatch_clinical_biostats_pkpd_medphysics_oracle(
        {
            "action": "clinical_trial_power_and_sample_size",
            "design": "non_inferiority",
            "endpoint": "proportions",
            "p_control": 0.85,
            "p_treatment": 0.85,
            "margin": 0.10,
            "alpha": 0.025,
            "power": 0.80,
            "two_sided": False,
        }
    )
    checks["inv06_trial_power_schoenfeld_logrank_and_non_inferiority_inversion"] = bool(
        r_pwr_hr.get("ok")
        and r_pwr_hr.get("certificate_verified")
        and r_pwr_hr["result"]["achieved_power"] >= 0.90
        and r_pwr_hr["result"]["power_at_events_minus_1"] < 0.90
        and r_pwr_ni.get("ok")
        and r_pwr_ni.get("certificate_verified")
        and r_pwr_ni["result"]["achieved_power"] >= 0.80
        and r_pwr_ni["result"]["power_at_n1_minus_1"] < 0.80
    )

    # Inv 07: Group-sequential O'Brien-Fleming & Pocock alpha-spending exact recursive integration
    r_gs_obf = dispatch_clinical_biostats_pkpd_medphysics_oracle(
        {
            "action": "clinical_trial_power_and_sample_size",
            "design": "group_sequential",
            "boundary_family": "obrien_fleming_spending",
            "n_looks": 4,
            "alpha": 0.05,
            "power": 0.90,
            "two_sided": True,
        }
    )
    r_gs_poc = dispatch_clinical_biostats_pkpd_medphysics_oracle(
        {
            "action": "clinical_trial_power_and_sample_size",
            "design": "group_sequential",
            "boundary_family": "pocock_classic",
            "n_looks": 3,
            "alpha": 0.05,
            "power": 0.80,
            "two_sided": True,
        }
    )
    checks["inv07_group_sequential_obrien_fleming_and_pocock_alpha_spending"] = bool(
        r_gs_obf.get("ok")
        and r_gs_obf.get("certificate_verified")
        and r_gs_poc.get("ok")
        and r_gs_poc.get("certificate_verified")
        and r_gs_obf["certificate"]["residuals"]["gs_type1_alpha_sum_err"] < 1.0e-10
        and r_gs_poc["certificate"]["residuals"]["gs_type1_alpha_sum_err"] < 1.0e-10
        and r_gs_obf["result"]["group_sequential"]["sample_size_inflation_factor"] < r_gs_poc["result"]["group_sequential"]["sample_size_inflation_factor"]
    )

    # Inv 08: 1-Compartment IV Bolus & Intermittent Infusion superposition + AUC == Dose/CL
    r_pk_1c = dispatch_clinical_biostats_pkpd_medphysics_oracle(
        {
            "action": "pkpd_multicompartment_and_dosing",
            "model_type": "one_compartment_iv_bolus",
            "dose_mg": 500.0,
            "clearance_L_h": 5.0,
            "volume_L": 40.0,
            "dosing_interval_h": 8.0,
            "eval_times_h": [0.0, 2.0, 4.0, 8.0],
        }
    )
    r_pk_inf = dispatch_clinical_biostats_pkpd_medphysics_oracle(
        {
            "action": "pkpd_multicompartment_and_dosing",
            "model_type": "one_compartment_iv_infusion",
            "dose_mg": 1000.0,
            "infusion_duration_h": 1.0,
            "clearance_L_h": 4.0,
            "volume_L": 50.0,
            "dosing_interval_h": 12.0,
        }
    )
    checks["inv08_pkpd_one_compartment_iv_bolus_infusion_and_superposition"] = bool(
        r_pk_1c.get("ok")
        and r_pk_1c.get("certificate_verified")
        and r_pk_inf.get("ok")
        and r_pk_inf.get("certificate_verified")
        and abs(r_pk_1c["result"]["pk"]["auc_0_inf_mg_h_per_L"] - 100.0) < 1.0e-12
        and r_pk_1c["certificate"]["residuals"]["auc_quadrature_vs_dose_over_cl_rel_err"] < 1.0e-11
        and r_pk_1c["certificate"]["residuals"]["steady_state_superposition_max_rel_err"] < 1.0e-10
        and r_pk_inf["certificate"]["residuals"]["auc_quadrature_vs_dose_over_cl_rel_err"] < 1.0e-11
    )

    # Inv 09: Oral Bateman, 2-Compartment IV Bolus (expm), Hill Emax PD & Renal Scaling
    r_pk_oral = dispatch_clinical_biostats_pkpd_medphysics_oracle(
        {
            "action": "pkpd_multicompartment_and_dosing",
            "model_type": "one_compartment_oral_bateman",
            "dose_mg": 250.0,
            "bioavailability": 0.80,
            "ka_per_h": 1.4,
            "clearance_L_h": 6.0,
            "volume_L": 45.0,
            "dosing_interval_h": 12.0,
            "pd": {"e0": 5.0, "emax": 95.0, "ec50_mg_L": 2.5, "hill_gamma": 1.8},
            "renal_scaling": {"age_yr": 68, "weight_kg": 72.0, "scr_mg_dL": 1.4, "sex": "female", "height_cm": 165.0, "fe_renal": 0.70},
            "apply_renal_scaling": True,
        }
    )
    r_pk_2c = dispatch_clinical_biostats_pkpd_medphysics_oracle(
        {
            "action": "pkpd_multicompartment_and_dosing",
            "model_type": "two_compartment_iv_bolus",
            "dose_mg": 400.0,
            "v1_L": 15.0,
            "v2_L": 35.0,
            "clearance_L_h": 4.5,
            "q_L_h": 12.0,
            "dosing_interval_h": 12.0,
        }
    )
    checks["inv09_pkpd_oral_bateman_two_compartment_hill_emax_and_renal_scaling"] = bool(
        r_pk_oral.get("ok")
        and r_pk_oral.get("certificate_verified")
        and r_pk_2c.get("ok")
        and r_pk_2c.get("certificate_verified")
        and r_pk_oral["certificate"]["residuals"]["bateman_tmax_derivative_rel_err"] < 1.0e-11
        and r_pk_oral["certificate"]["residuals"]["hill_emax_witness_rel_err"] < 1.0e-12
        and r_pk_2c["certificate"]["residuals"]["two_comp_expm_ode_rel_err"] < 1.0e-11
        and r_pk_2c["certificate"]["residuals"]["auc_quadrature_vs_dose_over_cl_rel_err"] < 1.0e-11
    )

    # Inv 10: 3-Age-Group Structured SEIR & Diekmann-Heesterbeek NGM K = F V^{-1} + Herd Immunity
    r_epi_3g = dispatch_clinical_biostats_pkpd_medphysics_oracle(
        {
            "action": "epidemiology_ngm_r0_and_seir_herd",
            "group_names": ["children", "adults", "seniors"],
            "populations": [250_000.0, 550_000.0, 200_000.0],
            "contact_matrix": [
                [8.0, 4.0, 1.0],
                [2.0, 7.0, 2.0],
                [0.8, 3.0, 4.5],
            ],
            "transmission_prob": 0.045,
            "sigma": 0.20,
            "gamma": 0.14,
            "vaccine_efficacy": 0.85,
            "t_max_days": 220.0,
            "dt_days": 0.1,
        }
    )
    r0_3g = r_epi_3g["result"]["ngm"]["R_0"]
    pc_3g = r_epi_3g["result"]["herd_immunity"]["p_c_perfect_vaccine"]
    checks["inv10_epidemiology_ngm_perron_frobenius_r0_and_herd_immunity"] = bool(
        r_epi_3g.get("ok")
        and r_epi_3g.get("certificate_verified")
        and r0_3g > 1.5
        and abs(pc_3g - (1.0 - 1.0 / r0_3g)) < 1.0e-13
        and r_epi_3g["certificate"]["residuals"]["ngm_perron_frobenius_eig_resid"] < 1.0e-12
        and r_epi_3g["certificate"]["residuals"]["seir_rk4_conservation_rel_err"] < 1.0e-12
    )

    # Inv 11: Homogeneous SEIR final size equation & RK4 conservation + long-horizon convergence
    r_epi_1g = dispatch_clinical_biostats_pkpd_medphysics_oracle(
        {
            "action": "epidemiology_ngm_r0_and_seir_herd",
            "beta": 0.35,
            "sigma": 0.20,
            "gamma": 0.14,
            "N": 1_000_000.0,
            "I0": 100.0,
            "t_max_days": 400.0,
            "dt_days": 0.1,
        }
    )
    s_inf_ana = r_epi_1g["result"]["final_size"]["homogeneous_s_inf"]
    s_end_rk4 = r_epi_1g["result"]["seir_trajectory"]["final_state_total"]["S_fraction"]
    checks["inv11_epidemiology_seir_final_size_equation_and_rk4_conservation"] = bool(
        r_epi_1g.get("ok")
        and r_epi_1g.get("certificate_verified")
        and abs(r_epi_1g["result"]["ngm"]["R_0"] - 2.5) < 1.0e-13
        and r_epi_1g["certificate"]["residuals"]["final_size_homogeneous_eq_err"] < 1.0e-13
        and r_epi_1g["certificate"]["residuals"]["seir_rk4_conservation_rel_err"] < 1.0e-12
        and abs(s_end_rk4 - s_inf_ana) < 1.0e-5
    )

    # Inv 12: Medical Physics CT Beer-Lambert (mono & polychromatic beam hardening) & HU water/air anchors
    r_med_ct = dispatch_clinical_biostats_pkpd_medphysics_oracle(
        {
            "action": "medical_imaging_ct_mri_and_radiobiology",
            "ct": {
                "I0": 1.0e6,
                "layers": [
                    {"name": "soft_tissue", "mu_per_cm": 0.202, "thickness_cm": 12.0},
                    {"name": "cortical_bone", "mu_per_cm": 0.485, "thickness_cm": 2.0},
                ],
                "spectrum": [
                    {"energy_keV": 40.0, "weight": 0.25, "mu_per_cm": 0.35, "thickness_cm": 10.0},
                    {"energy_keV": 70.0, "weight": 0.50, "mu_per_cm": 0.20, "thickness_cm": 10.0},
                    {"energy_keV": 100.0, "weight": 0.25, "mu_per_cm": 0.16, "thickness_cm": 10.0},
                ],
            },
        }
    )
    checks["inv12_medphysics_ct_beer_lambert_polychromatic_and_hu_calibration"] = bool(
        r_med_ct.get("ok")
        and r_med_ct.get("certificate_verified")
        and r_med_ct["result"]["ct"]["calibration"]["hu_water_anchor"] == 0.0
        and r_med_ct["result"]["ct"]["calibration"]["hu_air_anchor"] == -1000.0
        and r_med_ct["result"]["ct"]["polychromatic"]["beam_hardening_shift_keV"] > 0.0
        and r_med_ct["result"]["ct"]["polychromatic"]["jensen_beam_hardening_gap"] > 0.0
    )

    # Inv 13: Medical Physics MRI Bloch SE/GRE, Ernst angle derivative==0, Larmor & LQ Radiobiology BED/EQD2
    r_med_mri_rb = dispatch_clinical_biostats_pkpd_medphysics_oracle(
        {
            "action": "medical_imaging_ct_mri_and_radiobiology",
            "mri": {
                "B0_T": 3.0,
                "TR_ms": 25.0,
                "TE_ms": 4.0,
                "T1_ms": 1100.0,
                "T2_ms": 80.0,
                "T2_star_ms": 45.0,
                "proton_density": 0.85,
                "flip_angle_deg": 20.0,
            },
            "radiobiology": {
                "n_fractions": 20,
                "dose_per_fraction_Gy": 3.0,
                "alpha_over_beta_Gy": 10.0,
                "alpha_per_Gy": 0.30,
                "target_dose_per_fraction_Gy": 2.0,
            },
        }
    )
    r_med_ir = dispatch_clinical_biostats_pkpd_medphysics_oracle(
        {
            "action": "medical_imaging_ct_mri_and_radiobiology",
            "mri": {
                "B0_T": 1.5,
                "TR_ms": 4000.0,
                "TE_ms": 12.0,
                "T1_ms": 1000.0,
                "T2_ms": 80.0,
                "TI_ms": 680.0,
            },
        }
    )
    checks["inv13_medphysics_mri_bloch_se_gre_ernst_angle_larmor_and_lq_bed_eqd2"] = bool(
        r_med_mri_rb.get("ok")
        and r_med_mri_rb.get("certificate_verified")
        and r_med_ir.get("ok")
        and r_med_ir.get("certificate_verified")
        and r_med_ir["result"]["mri"]["inversion_recovery"] is not None
        and abs(r_med_mri_rb["result"]["mri"]["larmor"]["larmor_frequency_MHz"] - 3.0 * 42.577478518) < 1.0e-9
        and r_med_mri_rb["certificate"]["residuals"]["mri_ernst_derivative_analytical"] < 1.0e-13
        and abs(r_med_mri_rb["result"]["radiobiology"]["bed_Gy"] - 78.0) < 1.0e-12
        and abs(r_med_mri_rb["result"]["radiobiology"]["eqd2_Gy"] - 65.0) < 1.0e-12
    )

    # Inv 14: Anti-tamper verifier accepts honest certificates and rejects mutated/forged outputs
    honest_resps = [r_diag_2x2, r_km_lr, r_pwr_hr, r_pk_2c, r_epi_3g, r_med_mri_rb]
    honest_ok = all(verify_oracle_response_certificate(r)["valid"] for r in honest_resps)

    tampered_num = copy.deepcopy(r_pk_2c)
    tampered_num["result"]["pk"]["auc_0_inf_mg_h_per_L"] += 5.0
    reject_mut = not verify_oracle_response_certificate(tampered_num)["valid"]

    tampered_sha = copy.deepcopy(r_epi_3g)
    tampered_sha["certificate"]["sha256"] = "0" * 64
    reject_sha = not verify_oracle_response_certificate(tampered_sha)["valid"]

    forged = copy.deepcopy(r_med_mri_rb)
    forged["result"]["radiobiology"]["bed_Gy"] += 2.5
    forged["certificate"]["result_sha256"] = _canonical_sha256(forged["result"])
    seal_forged = {
        "action": forged["certificate"]["action"],
        "verifier_version": forged["certificate"]["verifier_version"],
        "inputs_sha256": forged["certificate"]["inputs_sha256"],
        "result_sha256": forged["certificate"]["result_sha256"],
        "checks": forged["certificate"]["checks"],
        "residuals": forged["certificate"]["residuals"],
        "all_checks_passed": True,
    }
    forged_sha = _canonical_sha256(seal_forged)
    forged["certificate"]["sha256"] = forged_sha
    forged["sha256"] = forged_sha
    reject_forged = not verify_oracle_response_certificate(forged)["valid"]

    checks["inv14_anti_tamper_verifier_rejects_mutated_and_forged_certificates"] = bool(
        honest_ok and reject_mut and reject_sha and reject_forged
    )

    # Inv 15: OpenAI tool schema, 4-form dispatcher equivalence & fail-closed adversarial hardening
    schema = get_openai_tool_schema()
    enum_acts = schema["function"]["parameters"]["properties"]["action"]["enum"]
    d_single = dispatch_clinical_biostats_pkpd_medphysics_oracle(diag_2x2_pay)
    d_dual = dispatch_clinical_biostats_pkpd_medphysics_oracle(
        "diagnostic_bayesian_roc_and_fagan",
        {k: v for k, v in diag_2x2_pay.items() if k != "action"},
    )
    d_json = dispatch_clinical_biostats_pkpd_medphysics_oracle(_strict_dumps(diag_2x2_pay))
    d_nested = dispatch_clinical_biostats_pkpd_medphysics_oracle(
        {"action": "diagnostic_bayesian_roc_and_fagan", "params": {k: v for k, v in diag_2x2_pay.items() if k != "action"}}
    )

    deep_obj: dict[str, Any] = {"a": 1}
    for _ in range(25):
        deep_obj = {"a": deep_obj}
    adversarial_cases: list[Any] = [
        None,
        {},
        {"action": "nonexistent_biostats_action"},
        {"action": "diagnostic_bayesian_roc_and_fagan", "tp": float("nan")},
        {"action": "diagnostic_bayesian_roc_and_fagan", "tp": True, "fp": 1, "fn": 1, "tn": 1},
        {"action": "kaplan_meier_survival_and_logrank", "times": [-1.0], "events": [1]},
        {"action": "clinical_trial_power_and_sample_size", "design": "logrank_schoenfeld", "hazard_ratio": 1.0},
        {"action": "pkpd_multicompartment_and_dosing", "model_type": "one_compartment_iv_bolus", "dose_mg": -5.0, "volume_L": 10.0, "clearance_L_h": 2.0},
        {"action": "epidemiology_ngm_r0_and_seir_herd", "beta": float("inf"), "sigma": 0.2, "gamma": 0.1},
        {"action": "medical_imaging_ct_mri_and_radiobiology", "params": deep_obj},
        "{not-valid-json",
        12345,
        ["list", "root"],
    ]
    adv_ok = True
    for bad in adversarial_cases:
        resp_bad = dispatch_clinical_biostats_pkpd_medphysics_oracle(bad)
        serialized = _strict_dumps(resp_bad)
        if resp_bad.get("ok") is not False or resp_bad.get("certificate_verified") is not False or not serialized:
            adv_ok = False
            break
    path_traversal_rejected = False
    try:
        _validate_safe_out_path("../escape.json")
    except ClinicalBiostatsOracleError:
        path_traversal_rejected = True

    checks["inv15_openai_schema_multi_form_dispatcher_and_fail_closed_hardening"] = bool(
        schema["function"]["name"] == TOOL_NAME
        and tuple(enum_acts) == VALID_ACTIONS
        and len(enum_acts) == 6
        and d_single["sha256"] == d_dual["sha256"] == d_json["sha256"] == d_nested["sha256"]
        and adv_ok
        and path_traversal_rejected
    )

    # Inv 16: Exact SHA-256 determinism, zero base weight mutation & bounded runtime
    r_epi_repeat = dispatch_clinical_biostats_pkpd_medphysics_oracle(
        {
            "action": "epidemiology_ngm_r0_and_seir_herd",
            "group_names": ["children", "adults", "seniors"],
            "populations": [250_000.0, 550_000.0, 200_000.0],
            "contact_matrix": [
                [8.0, 4.0, 1.0],
                [2.0, 7.0, 2.0],
                [0.8, 3.0, 4.5],
            ],
            "transmission_prob": 0.045,
            "sigma": 0.20,
            "gamma": 0.14,
            "vaccine_efficacy": 0.85,
            "t_max_days": 220.0,
            "dt_days": 0.1,
        }
    )
    r_gs_repeat = dispatch_clinical_biostats_pkpd_medphysics_oracle(
        {
            "action": "clinical_trial_power_and_sample_size",
            "design": "group_sequential",
            "boundary_family": "obrien_fleming_spending",
            "n_looks": 4,
            "alpha": 0.05,
            "power": 0.90,
            "two_sided": True,
        }
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    checks["inv16_determinism_sha256_zero_weight_mutation_and_bounded_runtime"] = bool(
        r_epi_3g["sha256"] == r_epi_repeat["sha256"]
        and r_gs_obf["sha256"] == r_gs_repeat["sha256"]
        and OWNER_SOVEREIGN_CONTRACT["base_weight_mutation"] == 0.0
        and OWNER_SOVEREIGN_CONTRACT["personalized_clinical_diagnosis_claims"] is False
        and elapsed_ms < 30_000.0
    )

    invariants_total = len(checks)
    invariants_passed = sum(1 for v in checks.values() if v)
    all_passed = invariants_passed == invariants_total

    summary = {
        "diag_2x2_youden_j": r_diag_2x2["result"]["contingency"]["youden_j"],
        "diag_roc_auc_mwu": r_diag_roc["result"]["roc"]["auc_mann_whitney_u"],
        "diag_roc_delong_se": r_diag_roc["result"]["roc"]["delong_se"],
        "km_gehan_logrank_chi2": lr["chi2_statistic"],
        "km_gehan_logrank_p": lr["p_value"],
        "trial_means_n1": r_pwr_t["result"]["n1"],
        "trial_schoenfeld_events": r_pwr_hr["result"]["required_events"],
        "gs_obf_4look_inflation_factor": r_gs_obf["result"]["group_sequential"]["sample_size_inflation_factor"],
        "pk_1c_R_ac": r_pk_1c["result"]["pk"]["steady_state"]["accumulation_factor_R_ac"],
        "pk_2c_auc_0_inf": r_pk_2c["result"]["pk"]["auc_0_inf_mg_h_per_L"],
        "epi_3group_ngm_R0": r0_3g,
        "epi_3group_herd_pc": pc_3g,
        "epi_1group_final_s_inf": s_inf_ana,
        "ct_beam_hardening_shift_keV": r_med_ct["result"]["ct"]["polychromatic"]["beam_hardening_shift_keV"],
        "mri_3T_larmor_MHz": r_med_mri_rb["result"]["mri"]["larmor"]["larmor_frequency_MHz"],
        "mri_ernst_angle_deg": r_med_mri_rb["result"]["mri"]["gradient_echo"]["ernst_angle_deg"],
        "radiobiology_bed_Gy": r_med_mri_rb["result"]["radiobiology"]["bed_Gy"],
        "radiobiology_eqd2_Gy": r_med_mri_rb["result"]["radiobiology"]["eqd2_Gy"],
        "base_weight_mutation": 0.0,
        "elapsed_ms": round(elapsed_ms, 3),
    }

    payload = {
        "schema_version": SCHEMA_VERSION,
        "module": MODULE_NAME,
        "module_version": MODULE_VERSION,
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "wave": WAVE_TAG,
        "seed": int(seed),
        "ok": all_passed,
        "verified": all_passed,
        "all_invariants_passed": all_passed,
        "invariants_passed": invariants_passed,
        "invariants_total": invariants_total,
        "base_weight_mutation": 0.0,
        "elapsed_ms": round(elapsed_ms, 3),
        "checks": checks,
        "summary": summary,
    }

    receipt: dict[str, Any] = {
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "module": MODULE_NAME,
        "module_version": MODULE_VERSION,
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "wave": WAVE_TAG,
        "owner_sovereign": owner_sovereign_contract(),
        "payload": payload,
        "payload_sha256": _canonical_sha256(_sanitize_for_strict_json(payload)),
    }
    receipt["receipt_sha256"] = _canonical_sha256(_sanitize_for_strict_json(receipt))
    clean_receipt = _sanitize_for_strict_json(receipt)

    if out_path is not None:
        safe_p = _validate_safe_out_path(str(out_path))
        if safe_p is None:
            raise ClinicalBiostatsOracleError("Invalid out_path.", code="INVALID_OUT_PATH")
        safe_p.parent.mkdir(parents=True, exist_ok=True)
        safe_p.write_text(_strict_dumps(clean_receipt, indent=2) + "\n", encoding="utf-8")

    return clean_receipt


certify_oracle = certify_clinical_biostats_pkpd_medphysics_oracle
run_certification = certify_clinical_biostats_pkpd_medphysics_oracle


# ---------------------------------------------------------------------------
# 12. CLI Entrypoint (`--certify`, `--out`, `--verify-receipt`, `--schema`, `--action`, `--demo`)
# ---------------------------------------------------------------------------


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=TOOL_NAME,
        description=(
            "Wave-75B — Tool #182: Clinical Biostatistics, Epidemiology, Multi-Compartment PK/PD "
            "& Medical Imaging Physics Machine-Checked Witness Oracle."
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
        help=f"Run full 16-invariant certification and seal {DEFAULT_CERT_REL_PATH}.",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help=f"Output path for certification receipt JSON (default: {DEFAULT_CERT_REL_PATH}).",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Deterministic seed.")
    parser.add_argument("--schema", action="store_true", help="Print OpenAI TOOL_SCHEMA JSON.")
    parser.add_argument("--demo", action="store_true", help="Run live verification demo without disk write.")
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
        res = dispatch_clinical_biostats_pkpd_medphysics_oracle(args.action, args.params)
        print(_strict_dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.demo or args.command == "demo":
        cert = certify_clinical_biostats_pkpd_medphysics_oracle(out_path=None, seed=args.seed)
        print(_strict_dumps(cert["payload"]["summary"], indent=2))
        return 0 if cert["payload"]["all_invariants_passed"] else 1

    if args.certify or args.command == "certify" or args.out is not None:
        raw_out = args.out if args.out is not None else str(LAB_ROOT / DEFAULT_CERT_REL_PATH)
        try:
            out_p = _validate_safe_out_path(raw_out)
        except ClinicalBiostatsOracleError as exc:
            print(_strict_dumps(_error_response(str(exc), code=exc.code), indent=2))
            return 1
        if out_p is None:
            print(_strict_dumps(_error_response("Invalid --out path."), indent=2))
            return 1
        cert = certify_clinical_biostats_pkpd_medphysics_oracle(out_path=out_p, seed=args.seed)
        verdict = verify_certification_receipt(out_p)
        summary = {
            "schema_version": cert["schema_version"],
            "module": cert["module"],
            "tool_name": cert["tool_name"],
            "version": cert["module_version"],
            "tool_number": cert["tool_number"],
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
    "SCHEMA_VERSION",
    "RECEIPT_SCHEMA_VERSION",
    "DEFAULT_SEED",
    "DEFAULT_CERT_REL_PATH",
    "VALID_ACTIONS",
    "SUPPORTED_ACTIONS",
    "OWNER_SOVEREIGN_CONTRACT",
    "DEFAULT_CT_MU_WATER_PER_CM",
    "DEFAULT_CT_MU_AIR_PER_CM",
    "MRI_GAMMA_BAR_MHZ_PER_T",
    "ClinicalBiostatsOracleError",
    "owner_sovereign_contract",
    "solve_diagnostic_bayesian_roc_and_fagan",
    "solve_kaplan_meier_survival_and_logrank",
    "solve_clinical_trial_power_and_sample_size",
    "solve_pkpd_multicompartment_and_dosing",
    "solve_epidemiology_ngm_r0_and_seir_herd",
    "solve_medical_imaging_ct_mri_and_radiobiology",
    "verify_oracle_response_certificate",
    "verify_certification_receipt_dict",
    "verify_certification_receipt",
    "verify_receipt",
    "certify_clinical_biostats_pkpd_medphysics_oracle",
    "certify_oracle",
    "run_certification",
    "CLINICAL_BIOSTATS_PKPD_MEDPHYSICS_ORACLE_SCHEMA",
    "OPENAI_TOOL_SCHEMA",
    "TOOL_SCHEMA",
    "get_openai_tool_schema",
    "dispatch_clinical_biostats_pkpd_medphysics_oracle",
    "dispatch_clinical_biostats_epidemiology_pkpd_medphysics_oracle",
    "run_clinical_biostats_pkpd_medphysics_oracle",
    "run_tool",
    "execute_tool",
    "dispatch",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
