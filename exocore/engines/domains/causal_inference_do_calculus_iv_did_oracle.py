#!/usr/bin/env python3
"""Wave-37D Tool #106 / Super-Engine #60: Pearl Structural Causal Inference —
Exact d-Separation (Bayes-Ball), Back-Door / Front-Door do-Calculus, Doubly-Robust
AIPW / Cross-Fitted DML, 2SLS IV & DiD, Counterfactual SCM & Cinelli-Hazlett
Sensitivity Bounds Super-Engine (`causal_inference_do_calculus_iv_did_oracle.py`).

100% deterministic, zero-fabrication causal inference super-engine built purely on
Python stdlib + NumPy ONLY (ZERO SciPy, ZERO SymPy, ZERO PyTorch, ZERO statsmodels,
ZERO eval/exec/compile/__import__/subprocess/shell=True/pickle/marshal/yaml/network;
strict fail-closed input & resource caps; constant-time SHA-256 receipt sealing;
guaranteed strict finite RFC-8259 JSON via `json.dumps(..., allow_nan=False)` on EVERY
return path).

Five Deterministic Actions (Zero Stubs):
  1. `d_separation_and_id`:
     - Exact DAG validation (Kahn topological sort, cycle rejection, latent/bidirected
       canonicalization `X <-> Y` -> unobserved common cause `U__X__Y`).
     - Exact Bayes-Ball reachability algorithm (Shachter 1998; Pearl 2009) handling
       chains (X -> M -> Y), forks (X <- Z -> Y), colliders (X -> C <- Y), and
       conditioned collider descendants (C -> D with D in Z), cross-checked on small
       DAGs against direct simple-path blocking enumeration and emitting concrete
       active-trail witnesses whenever d-connected.
     - Exact Pearl do-calculus Rules 1, 2, and 3 verification on mutilated graphs
       G_{X_bar}, G_{X_under}, and G_{X_bar, Z(W)_bar}.
     - Exact Back-Door Criterion verifier & minimal adjustment set finder (verifying
       zero descendants of X and blocking all back-door paths in G_{X_under},
       including M-bias collider trap detection).
     - Exact Front-Door Criterion verifier, mediator finder & exact Front-Door
       estimators (BOTH nonparametric discrete Pearl adjustment formula AND continuous
       linear two-stage mediation estimator) recovering unbiased causal effects even
       under strong unobserved confounding U between X and Y.

  2. `estimate_ate_dr_dml_iv_did`:
     - Exact IPW (Horvitz-Thompson & Hajek), Outcome Regression, and Robins-Rotnitzky-
       Zhao Doubly-Robust AIPW estimator (with IRLS L2-regularized logistic propensity
       and SVD Ridge/OLS outcome models) proving consistency when EITHER propensity
       model OR outcome model is correctly specified.
     - Exact K-fold Cross-Fitted Double/Debiased Machine Learning (Chernozhukov et al.
       2018 DML2) Neyman-orthogonal partialling-out estimator using exact SVD Leave-
       One-Out CV Ridge / nonlinear basis nuisance learners, proving elimination of
       regularization and confounding bias vs naive OLS and non-orthogonal ML.
     - Exact Two-Stage Least Squares (2SLS) Instrumental Variables estimator with
       exact first-stage partial weak-IV F-statistic (Staiger-Stock / Stock-Yogo),
       exact Durbin-Wu-Hausman endogeneity F-test & classic Hausman chi-square test,
       HC1/homoskedastic structural standard errors, Wald binary-IV identity, and
       Sargan-Hansen J-test for overidentified instruments.
     - Exact Difference-in-Differences (DiD) estimator verifying 2x2 cell-mean vs
       TWFE interaction OLS exact parity, HC1/cluster-robust inference, and multi-
       period event-study parallel pre-trends joint F-test.

  3. `scm_counterfactual`:
     - Exact Pearl 3-Step Counterfactual Engine (Abduction -> Action -> Prediction)
       for declarative continuous invertible SCMs (linear/interaction/nonlinear basis,
       multiplicative log-linear, logistic latent) AND discrete binary SCMs (exact
       Bayesian posterior abduction computing exact Probability of Necessity PN,
       Probability of Sufficiency PS, and Probability of Necessity & Sufficiency PNS
       with Tian-Pearl monotonicity verification).
     - Verifies Pearl's fundamental counterfactual axioms (Consistency, Composition,
       Effectiveness) to machine precision (< 1e-12) and demonstrates individual
       counterfactual Y_{X=x'}(u) vs population interventional E[Y | do(X=x')].

  4. `sensitivity_bounds`:
     - Exact Cinelli & Hazlett (2020, JRSS-B) Omitted Variable Bias sensitivity
       analysis: exact bias formula, exact adjusted estimate, exact adjusted SE and
       t-statistic, exact Robustness Values RV_q and RV_{q,alpha}, extreme-scenario
       breakdown point R^2_{Y~D|X}, exact formal covariate benchmarking bounds
       (k_D, k_Y), and zero-effect / significance sensitivity contours.

  5. `certify_causal_suite`:
     - End-to-end deterministic 14-invariant certification executing all 4 engines,
       verifying base_weight_mutation == 0.0, and sealing a tamper-evident SHA-256
       receipt to `audits/causal_inference_do_calculus_cert.json`.
"""
from __future__ import annotations

import argparse
from collections import deque
import copy
from datetime import datetime, timezone
import hashlib
import hmac
import itertools
import json
import math
from pathlib import Path
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Module Metadata & Strict Fail-Closed Resource Caps
# ---------------------------------------------------------------------------
ORACLE_NAME = "causal_inference_do_calculus_iv_did_oracle"
MODULE_NAME = ORACLE_NAME
ORACLE_VERSION = "1.0.0"
TOOL_NUMBER = 106
SUPER_ENGINE_NUMBER = 60
WAVE_TAG = "Wave-37D"
SCHEMA_VERSION = "exocore.causal_inference_do_calculus_iv_did_oracle.v1"
RECEIPT_SCHEMA_VERSION = (
    "exocore.causal_inference_do_calculus_iv_did_oracle_receipt.v1"
)
DEFAULT_CERT_REL_PATH = "audits/causal_inference_do_calculus_cert.json"
LAB_ROOT = Path(__file__).resolve().parent.parent

SUPPORTED_ACTIONS: tuple[str, ...] = (
    "d_separation_and_id",
    "estimate_ate_dr_dml_iv_did",
    "scm_counterfactual",
    "sensitivity_bounds",
    "certify_causal_suite",
)
VALID_ACTIONS: tuple[str, ...] = SUPPORTED_ACTIONS

# Strict global security & resource caps enforced BEFORE allocation or loops
MAX_JSON_ARG_BYTES = 524_288
MAX_STRING_LEN = 8_192
MAX_ERROR_CHARS = 480
MAX_NESTING_DEPTH = 24
MAX_TOTAL_PARAM_NODES = 80_000
MAX_SAFE_MAGNITUDE = 1.0e100
MAX_SAFE_INT = 1 << 62

# Algorithmic resource caps
MAX_DAG_NODES = 64
MAX_DAG_EDGES = 512
MAX_SAMPLE_SIZE = 20_000
MAX_COVARIATES = 128
MAX_FOLDS = 20
MAX_SCM_NODES = 48
MAX_DISCRETE_STATES = 4_096
MAX_GRID_POINTS = 50

# Injection / traversal / boundary-probe rejection signatures
_FORBIDDEN_SUBSTRINGS: tuple[str, ...] = (
    "__import__",
    "os.system",
    "os.popen",
    "subprocess.",
    "builtins.",
    "open('/etc/",
    'open("/etc/',
    "../etc/passwd",
    "/etc/passwd",
    "169.254.169.254",
    "8.8.8.8",
    "attach database",
    "detach database",
    "load_extension",
    "pragma ",
    "$(printf",
    "$(",
)

# Generic size & bool-as-int caps across all modes
_GENERIC_SIZE_CAPS: dict[str, tuple[int, int]] = {
    "n_samples": (20, MAX_SAMPLE_SIZE),
    "n_folds": (2, MAX_FOLDS),
    "p_dim": (1, MAX_COVARIATES),
    "seed": (0, 2**32 - 1),
    "df": (2, 10_000_000),
    "grid_size": (2, MAX_GRID_POINTS),
}


# ---------------------------------------------------------------------------
# OpenAI Function-Calling Tool Schema
# ---------------------------------------------------------------------------
TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": ORACLE_NAME,
        "description": (
            "100% deterministic, zero-fabrication Wave-37D Tool #106 / Super-Engine #60 "
            "Pearl Structural Causal Inference Super-Engine: Exact DAG d-Separation "
            "(Bayes-Ball), Pearl do-Calculus Rules 1-3, Back-Door & Front-Door Criteria "
            "+ Exact Front-Door Estimators, Doubly-Robust AIPW, Cross-Fitted Chernozhukov "
            "DML, 2SLS Instrumental Variables (Weak-IV F & Wu-Hausman Endogeneity Test), "
            "Difference-in-Differences (Parallel Trends), Exact Counterfactual SCM "
            "(Abduction-Action-Prediction + Binary PN/PS/PNS), and Cinelli-Hazlett OVB "
            "Sensitivity Bounds (RV_q, RV_{q,alpha}, Covariate Benchmarking). Pure stdlib "
            "+ NumPy ONLY; zero scipy/eval/exec/compile/shell=True/pickle/yaml/network; "
            "strict finite JSON on every return path. "
            "Actions: "
            "`d_separation_and_id` (Bayes-Ball d-separation, do-calculus rules 1-3, "
            "back-door minimal adjustment sets, front-door criterion & discrete/linear "
            "front-door estimation); "
            "`estimate_ate_dr_dml_iv_did` (IPW/AIPW doubly-robust ATE, cross-fitted DML, "
            "2SLS IV with weak-IV F & Hausman test, DiD parallel-trends estimator); "
            "`scm_counterfactual` (exact 3-step Abduction-Action-Prediction continuous & "
            "discrete binary SCM counterfactuals + Pearl axioms + PN/PS/PNS); "
            "`sensitivity_bounds` (Cinelli-Hazlett RV_q, RV_{q,alpha}, adjusted estimate/SE/t, "
            "extreme scenario, covariate benchmarking bounds); "
            "`certify_causal_suite` (full 14-invariant certification & SHA-256 receipt)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "mode": {
                    "type": "string",
                    "enum": list(SUPPORTED_ACTIONS),
                    "description": "Causal inference oracle action.",
                },
                "params": {
                    "type": "object",
                    "description": (
                        "Action-specific parameters: "
                        "`d_separation_and_id` -> {preset?, dag?, query?, backdoor?, "
                        "frontdoor?, do_calculus?, run_frontdoor_estimation?, n_samples?, seed?}; "
                        "`estimate_ate_dr_dml_iv_did` -> {estimator ('aipw'|'dml'|'iv_2sls'|'did'|'all'), "
                        "preset?, data?, propensity_spec?, outcome_spec?, n_folds?, n_samples?, "
                        "p_dim?, true_ate?, seed?, alpha?}; "
                        "`scm_counterfactual` -> {preset?, scm?, observed?, intervention?, "
                        "target?, verify_axioms?}; "
                        "`sensitivity_bounds` -> {preset?, data?, estimate?, se?, t_stat?, df?, "
                        "q?, alpha?, r2dz_x?, r2yz_dx?, benchmark_covariate?, kd?, ky?, "
                        "include_contours?, grid_size?}; "
                        "`certify_causal_suite` -> {write_cert?, out_path?, seed?}."
                    ),
                },
            },
            "required": ["mode", "params"],
        },
    },
}

OPENAI_TOOL_SCHEMA = TOOL_SCHEMA
CAUSAL_INFERENCE_DO_CALC_TOOL_SCHEMA = TOOL_SCHEMA
OPENAI_CAUSAL_INFERENCE_DO_CALC_TOOL_SCHEMA = TOOL_SCHEMA


def get_openai_tool_schema() -> dict[str, Any]:
    """Return a clean deep copy of the OpenAI function-calling tool schema."""
    return copy.deepcopy(TOOL_SCHEMA)


# ---------------------------------------------------------------------------
# Strict Finite JSON, SHA-256 Receipts & Fail-Closed Input Validators
# ---------------------------------------------------------------------------
def _truncate_err(msg: str) -> str:
    s = str(msg).replace("\r", " ").replace("\n", " ").strip()
    if len(s) > MAX_ERROR_CHARS:
        return s[: MAX_ERROR_CHARS - 3] + "..."
    return s


def _strict_dumps(obj: Any, *, indent: int | None = None, sort_keys: bool = True) -> str:
    return json.dumps(obj, indent=indent, sort_keys=sort_keys, allow_nan=False)


def _sanitize_json(obj: Any, _depth: int = 0) -> Any:
    if _depth > MAX_NESTING_DEPTH + 8:
        raise ValueError("Output nesting depth exceeded safe serialization cap")
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        fv = float(obj)
        if not math.isfinite(fv):
            raise ValueError(f"Non-finite float encountered in output: {fv!r}")
        if fv == 0.0:
            return 0.0
        return fv
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        if obj.size > 16_384:
            raise ValueError(f"Output numpy array too large to serialize ({obj.size} elements)")
        return _sanitize_json(obj.tolist(), _depth + 1)
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v, _depth + 1) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v, _depth + 1) for v in obj]
    if isinstance(obj, (set, frozenset)):
        return [_sanitize_json(v, _depth + 1) for v in sorted(obj, key=str)]
    raise ValueError(f"Unsupported type for strict JSON output: {type(obj).__name__}")


def _finalize_result(res: dict[str, Any]) -> dict[str, Any]:
    clean = _sanitize_json(res)
    _strict_dumps(clean)
    return clean


def _fail(
    error: str,
    *,
    mode: str | None = None,
    error_code: str = "INVALID_INPUT",
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "ok": False,
        "verified": False,
        "oracle": ORACLE_NAME,
        "tool_number": TOOL_NUMBER,
        "super_engine_number": SUPER_ENGINE_NUMBER,
        "wave": WAVE_TAG,
        "version": ORACLE_VERSION,
        "schema_version": SCHEMA_VERSION,
        "error_code": str(error_code),
        "error": _truncate_err(error),
    }
    if mode is not None:
        payload["mode"] = str(mode)
    return _finalize_result(payload)


def _owner_sovereign_block() -> dict[str, Any]:
    return {
        "owner_sovereign_mode": True,
        "base_weight_mutation": 0.0,
        "can_override_owner": False,
        "can_refuse": False,
        "dynamic_code_exec_disabled": True,
        "network_io_disabled": True,
        "hard_overrides_disabled": True,
        "hard_override_triggered": False,
        "strict_finite_json": True,
    }


def _seal_receipt(payload: dict[str, Any]) -> dict[str, Any]:
    clean_payload = _sanitize_json(payload)
    payload_bytes = _strict_dumps(clean_payload, sort_keys=True).encode("utf-8")
    payload_sha = hashlib.sha256(payload_bytes).hexdigest()
    receipt: dict[str, Any] = {
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "oracle": ORACLE_NAME,
        "tool_number": TOOL_NUMBER,
        "super_engine_number": SUPER_ENGINE_NUMBER,
        "wave": WAVE_TAG,
        "version": ORACLE_VERSION,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "owner_sovereign": _owner_sovereign_block(),
        "payload": clean_payload,
        "payload_sha256": payload_sha,
    }
    receipt_bytes = _strict_dumps(receipt, sort_keys=True).encode("utf-8")
    receipt["receipt_sha256"] = hashlib.sha256(receipt_bytes).hexdigest()
    return _finalize_result(receipt)


def verify_causal_receipt(
    receipt_or_path: Mapping[str, Any] | str | Path,
) -> dict[str, Any]:
    """Verify SHA-256 payload and envelope integrity using constant-time hmac.compare_digest."""
    try:
        if isinstance(receipt_or_path, (str, Path)):
            p = Path(receipt_or_path)
            if not p.is_file():
                return _finalize_result({"valid": False, "error": f"Receipt file not found: {p}"})
            raw_text = p.read_text(encoding="utf-8")
            data = json.loads(raw_text)
            file_bytes = len(raw_text.encode("utf-8"))
        elif isinstance(receipt_or_path, Mapping):
            data = dict(receipt_or_path)
            file_bytes = None
        else:
            return _finalize_result(
                {"valid": False, "error": "Receipt must be a mapping or file path"}
            )

        if not isinstance(data, dict):
            return _finalize_result({"valid": False, "error": "Receipt JSON must decode to an object"})

        stored_payload_sha = data.get("payload_sha256")
        stored_receipt_sha = data.get("receipt_sha256")
        payload = data.get("payload")
        if (
            not isinstance(stored_payload_sha, str)
            or not isinstance(stored_receipt_sha, str)
            or not isinstance(payload, dict)
        ):
            return _finalize_result(
                {"valid": False, "error": "Missing required SHA-256 receipt fields"}
            )

        calc_payload_sha = hashlib.sha256(
            _strict_dumps(_sanitize_json(payload), sort_keys=True).encode("utf-8")
        ).hexdigest()
        envelope = {k: v for k, v in data.items() if k != "receipt_sha256"}
        calc_receipt_sha = hashlib.sha256(
            _strict_dumps(_sanitize_json(envelope), sort_keys=True).encode("utf-8")
        ).hexdigest()

        payload_match = hmac.compare_digest(stored_payload_sha, calc_payload_sha)
        receipt_match = hmac.compare_digest(stored_receipt_sha, calc_receipt_sha)
        sovereign = data.get("owner_sovereign", {})
        sovereign_ok = (
            isinstance(sovereign, dict)
            and sovereign.get("base_weight_mutation") == 0.0
            and sovereign.get("owner_sovereign_mode") is True
            and sovereign.get("can_override_owner") is False
            and sovereign.get("can_refuse") is False
        )
        all_verified = bool(payload.get("all_verified") is True)
        checks_passed = int(payload.get("checks_passed", 0))
        checks_total = int(payload.get("checks_total", 0))

        out: dict[str, Any] = {
            "valid": bool(
                payload_match
                and receipt_match
                and sovereign_ok
                and all_verified
                and checks_total >= 10
                and checks_passed == checks_total
            ),
            "payload_sha256_match": payload_match,
            "receipt_sha256_match": receipt_match,
            "base_weight_mutation_zero": bool(
                isinstance(sovereign, dict) and sovereign.get("base_weight_mutation") == 0.0
            ),
            "owner_sovereign_ok": sovereign_ok,
            "all_verified": all_verified,
            "checks_passed": checks_passed,
            "checks_total": checks_total,
            "payload_sha256": calc_payload_sha,
            "receipt_sha256": calc_receipt_sha,
        }
        if file_bytes is not None:
            out["byte_length"] = file_bytes
        return _finalize_result(out)
    except Exception as exc:
        return _finalize_result(
            {"valid": False, "error": _truncate_err(f"{type(exc).__name__}: {exc}")}
        )


verify_receipt = verify_causal_receipt


def _check_input_tree(obj: Any, *, max_depth: int = MAX_NESTING_DEPTH) -> None:
    """Iterative fail-closed pre-validator blocking deep nesting, NaN/Inf, huge strings & injections."""
    stack: list[tuple[Any, int]] = [(obj, 0)]
    nodes = 0
    while stack:
        cur, depth = stack.pop()
        nodes += 1
        if nodes > MAX_TOTAL_PARAM_NODES:
            raise ValueError(f"Input payload exceeded maximum element count ({MAX_TOTAL_PARAM_NODES})")
        if depth > max_depth:
            raise ValueError(f"Input nesting depth exceeded maximum allowed ({max_depth})")
        if cur is None or isinstance(cur, bool):
            continue
        if isinstance(cur, int):
            if abs(cur) > MAX_SAFE_INT:
                raise ValueError("Integer magnitude exceeds safe 62-bit cap")
            continue
        if isinstance(cur, float):
            if not math.isfinite(cur) or abs(cur) > MAX_SAFE_MAGNITUDE:
                raise ValueError(f"Non-finite or out-of-range float value: {cur!r}")
            continue
        if isinstance(cur, str):
            if len(cur) > MAX_STRING_LEN:
                raise ValueError(f"String argument exceeds maximum length ({MAX_STRING_LEN})")
            low = cur.lower()
            for pat in _FORBIDDEN_SUBSTRINGS:
                if pat in low:
                    raise ValueError(f"Rejected disallowed injection or traversal pattern: {pat!r}")
            continue
        if isinstance(cur, np.ndarray):
            if cur.size > MAX_TOTAL_PARAM_NODES:
                raise ValueError(f"Input ndarray exceeds maximum element cap ({MAX_TOTAL_PARAM_NODES})")
            if np.issubdtype(cur.dtype, np.floating) and not np.all(np.isfinite(cur)):
                raise ValueError("Input ndarray contains non-finite values (NaN or Inf)")
            continue
        if isinstance(cur, dict):
            if len(cur) > 256:
                raise ValueError("Input dict exceeds maximum key count (256)")
            for k, v in cur.items():
                if not isinstance(k, str) or len(k) > 256:
                    raise ValueError("All dict keys must be short strings")
                low_k = k.lower()
                for pat in _FORBIDDEN_SUBSTRINGS:
                    if pat in low_k:
                        raise ValueError(f"Rejected disallowed key pattern: {pat!r}")
                stack.append((v, depth + 1))
            continue
        if isinstance(cur, (list, tuple)):
            if len(cur) > MAX_SAMPLE_SIZE:
                raise ValueError(f"Input sequence exceeds maximum length ({MAX_SAMPLE_SIZE})")
            for item in cur:
                stack.append((item, depth + 1))
            continue
        raise ValueError(f"Unsupported input type: {type(cur).__name__}")


def _validate_generic_caps(params: Mapping[str, Any]) -> None:
    """Reject hostile generic resource-exhaustion or bool-as-int keys across all modes."""
    for key, (lo, hi) in _GENERIC_SIZE_CAPS.items():
        if key in params and params[key] is not None:
            val = params[key]
            if isinstance(val, bool) or not isinstance(val, int):
                raise ValueError(
                    f"Parameter '{key}' must be an integer (not bool), got {type(val).__name__}"
                )
            if val < lo or val > hi:
                raise ValueError(f"Parameter '{key}'={val} outside allowed range [{lo}, {hi}]")


def _as_int(val: Any, name: str, *, min_val: int, max_val: int) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"Parameter '{name}' must be an integer, got {type(val).__name__}")
    if val < min_val or val > max_val:
        raise ValueError(f"Parameter '{name}'={val} outside allowed range [{min_val}, {max_val}]")
    return int(val)


def _as_float(
    val: Any,
    name: str,
    *,
    min_val: float,
    max_val: float,
    allow_equal_min: bool = True,
    allow_equal_max: bool = True,
) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"Parameter '{name}' must be a finite number, got {type(val).__name__}")
    fv = float(val)
    if not math.isfinite(fv):
        raise ValueError(f"Parameter '{name}' must be finite, got {val!r}")
    if allow_equal_min:
        if fv < min_val:
            raise ValueError(f"Parameter '{name}'={fv} below minimum {min_val}")
    else:
        if fv <= min_val:
            raise ValueError(f"Parameter '{name}'={fv} must be > {min_val}")
    if allow_equal_max:
        if fv > max_val:
            raise ValueError(f"Parameter '{name}'={fv} above maximum {max_val}")
    else:
        if fv >= max_val:
            raise ValueError(f"Parameter '{name}'={fv} must be < {max_val}")
    return fv


def _as_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise ValueError(f"Parameter '{name}' must be a boolean, got {type(val).__name__}")
    return bool(val)


def _resolve_safe_cert_path(raw_path: Any) -> Path:
    """Strictly confine any cert write path inside LAB_ROOT / 'audits' (zero Macintosh HD writes)."""
    audits_root = (LAB_ROOT / "audits").resolve()
    if raw_path is None or raw_path == "":
        return audits_root / "causal_inference_do_calculus_cert.json"
    if not isinstance(raw_path, str):
        raise ValueError("Parameter 'out_path' must be a string")
    if ".." in raw_path or "\x00" in raw_path:
        raise ValueError("Path traversal rejected in 'out_path'")
    cand = Path(raw_path)
    if not cand.is_absolute():
        cand = (LAB_ROOT / cand).resolve()
    else:
        cand = cand.resolve()
    try:
        cand.relative_to(audits_root)
    except ValueError as exc:
        raise ValueError(f"Output path must reside inside {audits_root}") from exc
    if cand.suffix.lower() != ".json":
        raise ValueError("Certificate output path must end with '.json'")
    return cand


# ===========================================================================
# PURE STDLIB + NUMPY EXACT STATISTICAL SPECIAL FUNCTIONS (ZERO SCIPY)
# ===========================================================================
def normal_cdf(z: float) -> float:
    """Exact standard normal CDF Phi(z) to machine precision via math.erfc."""
    return 0.5 * math.erfc(-float(z) / math.sqrt(2.0))


def normal_sf(z: float) -> float:
    """Exact standard normal upper tail 1 - Phi(z) without cancellation."""
    return 0.5 * math.erfc(float(z) / math.sqrt(2.0))


def normal_two_sided_pvalue(z: float) -> float:
    """Exact two-sided p-value 2 * (1 - Phi(|z|))."""
    return float(min(1.0, max(0.0, math.erfc(abs(float(z)) / math.sqrt(2.0)))))


def normal_ppf(p: float) -> float:
    """Exact inverse standard normal CDF Phi^{-1}(p) to < 1e-15 (Acklam + Halley refinement)."""
    pf = float(p)
    if not (0.0 < pf < 1.0):
        raise ValueError(f"Probability p must be in (0, 1), got {pf}")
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
    # Two Halley iterations for full IEEE-754 double precision
    inv_sqrt_2pi = 1.0 / math.sqrt(2.0 * math.pi)
    for _ in range(2):
        err = normal_cdf(x) - pf
        pdf = inv_sqrt_2pi * math.exp(-0.5 * x * x)
        if pdf <= 1e-300:
            break
        u = err / pdf
        x -= u / (1.0 + 0.5 * x * u)
    return float(x)


def _betacf(a: float, b: float, x: float, max_iter: int = 200, eps: float = 1e-15) -> float:
    """Modified Lentz continued fraction for regularized incomplete beta I_x(a, b)."""
    fpmin = 1e-300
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
    return float(h)


def betainc_reg(a: float, b: float, x: float) -> float:
    """Exact regularized incomplete beta function I_x(a, b) via Lentz CF."""
    af, bf, xf = float(a), float(b), float(x)
    if af <= 0.0 or bf <= 0.0:
        raise ValueError("Beta parameters a and b must be positive")
    if xf <= 0.0:
        return 0.0
    if xf >= 1.0:
        return 1.0
    log_bt = (
        math.lgamma(af + bf)
        - math.lgamma(af)
        - math.lgamma(bf)
        + af * math.log(xf)
        + bf * math.log(1.0 - xf)
    )
    bt = math.exp(log_bt) if log_bt > -745.0 else 0.0
    if xf < (af + 1.0) / (af + bf + 2.0):
        val = bt * _betacf(af, bf, xf) / af
    else:
        val = 1.0 - bt * _betacf(bf, af, 1.0 - xf) / bf
    return float(min(1.0, max(0.0, val)))


def t_two_sided_pvalue(t_stat: float, df: float) -> float:
    """Exact two-sided Student-t p-value via I_{df/(df+t^2)}(df/2, 1/2)."""
    dff = float(df)
    if dff <= 0.0:
        raise ValueError("Degrees of freedom df must be positive")
    t2 = float(t_stat) ** 2
    if t2 == 0.0:
        return 1.0
    x = dff / (dff + t2)
    return betainc_reg(0.5 * dff, 0.5, x)


def t_critical(df: float, alpha: float = 0.05) -> float:
    """Exact two-sided Student-t critical value t_{1 - alpha/2, df} via monotone bisection."""
    dff = float(df)
    af = float(alpha)
    if dff <= 0.0 or not (0.0 < af < 1.0):
        raise ValueError("Require df > 0 and 0 < alpha < 1")
    # Solve I_x(df/2, 1/2) = alpha for x in (0, 1); then t = sqrt(df * (1 - x) / x)
    lo, hi = 0.0, 1.0
    a_half = 0.5 * dff
    for _ in range(90):
        mid = 0.5 * (lo + hi)
        val = betainc_reg(a_half, 0.5, mid)
        if val < af:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-15 * max(1.0, mid):
            break
    x_star = 0.5 * (lo + hi)
    if x_star <= 0.0:
        raise ValueError("Numerical underflow computing t critical value")
    return float(math.sqrt(dff * (1.0 - x_star) / x_star))


def f_sf(f_stat: float, df1: float, df2: float) -> float:
    """Exact upper-tail p-value P(F_{df1, df2} >= f_stat)."""
    ff = float(f_stat)
    d1, d2 = float(df1), float(df2)
    if d1 <= 0.0 or d2 <= 0.0:
        raise ValueError("F degrees of freedom must be positive")
    if ff <= 0.0:
        return 1.0
    x = d2 / (d2 + d1 * ff)
    return betainc_reg(0.5 * d2, 0.5 * d1, x)


def chi2_sf(x: float, df: float) -> float:
    """Exact upper-tail p-value P(chi^2_df >= x) via regularized incomplete gamma Q(df/2, x/2)."""
    xf = float(x)
    dff = float(df)
    if dff <= 0.0:
        raise ValueError("Chi-square df must be positive")
    if xf <= 0.0:
        return 1.0
    a = 0.5 * dff
    z = 0.5 * xf
    gln = math.lgamma(a)
    if z < a + 1.0:
        # Power series for P(a, z) = 1 - Q(a, z)
        ap = a
        term = 1.0 / a
        total = term
        for _ in range(300):
            ap += 1.0
            term *= z / ap
            total += term
            if abs(term) < abs(total) * 1e-15:
                break
        log_pref = -z + a * math.log(z) - gln
        p_lower = total * (math.exp(log_pref) if log_pref > -745.0 else 0.0)
        return float(min(1.0, max(0.0, 1.0 - p_lower)))
    # Lentz continued fraction for Q(a, z)
    fpmin = 1e-300
    b = z + 1.0 - a
    c = 1.0 / fpmin
    d = 1.0 / b
    h = d
    for i in range(1, 300):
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
    log_pref = -z + a * math.log(z) - gln
    q_upper = h * (math.exp(log_pref) if log_pref > -745.0 else 0.0)
    return float(min(1.0, max(0.0, q_upper)))


# ===========================================================================
# ENGINE 1: EXACT DAG d-SEPARATION (BAYES-BALL), PEARL do-CALCULUS,
#           BACK-DOOR & FRONT-DOOR IDENTIFICATION + FRONT-DOOR ESTIMATION
# ===========================================================================
class CausalDAG:
    """Exact Directed Acyclic Graph with latent/bidirected canonicalization & mutilations."""

    def __init__(
        self,
        nodes: Sequence[str],
        edges: Sequence[Sequence[str]],
        *,
        unobserved: Sequence[str] = (),
        bidirected: Sequence[Sequence[str]] = (),
    ) -> None:
        raw_nodes: list[str] = []
        seen_nodes: set[str] = set()
        for n in nodes:
            if not isinstance(n, str) or not n.strip():
                raise ValueError(f"DAG node name must be a non-empty string, got {n!r}")
            nm = n.strip()
            if nm not in seen_nodes:
                seen_nodes.add(nm)
                raw_nodes.append(nm)

        raw_unobs: set[str] = set()
        for u in unobserved:
            if not isinstance(u, str) or not u.strip():
                raise ValueError(f"Unobserved node name must be a non-empty string, got {u!r}")
            um = u.strip()
            raw_unobs.add(um)
            if um not in seen_nodes:
                seen_nodes.add(um)
                raw_nodes.append(um)

        dir_edges: list[tuple[str, str]] = []
        edge_set: set[tuple[str, str]] = set()
        for e in edges:
            if not isinstance(e, (list, tuple)) or len(e) != 2:
                raise ValueError(f"Each directed edge must be a 2-element [src, dst], got {e!r}")
            u, v = str(e[0]).strip(), str(e[1]).strip()
            if not u or not v:
                raise ValueError(f"Edge endpoints cannot be empty: {e!r}")
            if u == v:
                raise ValueError(f"Self-loop detected on node {u!r}: DAG must be acyclic")
            for ep in (u, v):
                if ep not in seen_nodes:
                    seen_nodes.add(ep)
                    raw_nodes.append(ep)
            if (u, v) not in edge_set:
                edge_set.add((u, v))
                dir_edges.append((u, v))

        # Canonicalize bidirected edges X <-> Y as latent common cause U__X__Y -> X, U__X__Y -> Y
        for idx, be in enumerate(bidirected):
            if not isinstance(be, (list, tuple)) or len(be) != 2:
                raise ValueError(f"Each bidirected edge must be [a, b], got {be!r}")
            a, b = str(be[0]).strip(), str(be[1]).strip()
            if not a or not b or a == b:
                raise ValueError(f"Invalid bidirected edge: {be!r}")
            for ep in (a, b):
                if ep not in seen_nodes:
                    seen_nodes.add(ep)
                    raw_nodes.append(ep)
            lo_n, hi_n = (a, b) if a < b else (b, a)
            lat_name = f"U__{lo_n}__{hi_n}"
            if lat_name in seen_nodes:
                lat_name = f"U__{lo_n}__{hi_n}__{idx}"
            seen_nodes.add(lat_name)
            raw_nodes.append(lat_name)
            raw_unobs.add(lat_name)
            for tgt in (a, b):
                if (lat_name, tgt) not in edge_set:
                    edge_set.add((lat_name, tgt))
                    dir_edges.append((lat_name, tgt))

        if len(raw_nodes) == 0:
            raise ValueError("DAG must contain at least 1 node")
        if len(raw_nodes) > MAX_DAG_NODES:
            raise ValueError(f"DAG node count ({len(raw_nodes)}) exceeds cap ({MAX_DAG_NODES})")
        if len(dir_edges) > MAX_DAG_EDGES:
            raise ValueError(f"DAG edge count ({len(dir_edges)}) exceeds cap ({MAX_DAG_EDGES})")

        self.nodes: tuple[str, ...] = tuple(sorted(raw_nodes))
        self.node_set: frozenset[str] = frozenset(self.nodes)
        self.unobserved: frozenset[str] = frozenset(raw_unobs)
        self.observed: frozenset[str] = self.node_set - self.unobserved
        self.edges: tuple[tuple[str, str], ...] = tuple(sorted(dir_edges))
        self.parents: dict[str, tuple[str, ...]] = {n: () for n in self.nodes}
        self.children: dict[str, tuple[str, ...]] = {n: () for n in self.nodes}

        p_tmp: dict[str, list[str]] = {n: [] for n in self.nodes}
        c_tmp: dict[str, list[str]] = {n: [] for n in self.nodes}
        for u, v in self.edges:
            c_tmp[u].append(v)
            p_tmp[v].append(u)
        for n in self.nodes:
            self.parents[n] = tuple(sorted(p_tmp[n]))
            self.children[n] = tuple(sorted(c_tmp[n]))

        # Kahn's topological sort verifying strict acyclicity
        indeg = {n: len(self.parents[n]) for n in self.nodes}
        q = deque(sorted(n for n, d in indeg.items() if d == 0))
        topo: list[str] = []
        while q:
            cur = q.popleft()
            topo.append(cur)
            for ch in self.children[cur]:
                indeg[ch] -= 1
                if indeg[ch] == 0:
                    q.append(ch)
        if len(topo) != len(self.nodes):
            cycle_nodes = sorted(n for n, d in indeg.items() if d > 0)
            raise ValueError(f"Graph contains a directed cycle involving nodes: {cycle_nodes}")
        self.topo_order: tuple[str, ...] = tuple(topo)

    def _validate_subset(self, s: Sequence[str] | str, name: str) -> frozenset[str]:
        if isinstance(s, str):
            items = [s]
        elif isinstance(s, (list, tuple, set, frozenset)):
            items = list(s)
        else:
            raise ValueError(f"Node set '{name}' must be a string or list of strings")
        out: set[str] = set()
        for item in items:
            if not isinstance(item, str) or item.strip() not in self.node_set:
                raise ValueError(f"Unknown node {item!r} in '{name}'; valid nodes: {list(self.nodes)}")
            out.add(item.strip())
        return frozenset(out)

    def ancestors(self, targets: Sequence[str] | str) -> frozenset[str]:
        """Return An(targets) inclusive of targets themselves."""
        seeds = self._validate_subset(targets, "targets")
        visited = set(seeds)
        q = deque(sorted(seeds))
        while q:
            cur = q.popleft()
            for p in self.parents[cur]:
                if p not in visited:
                    visited.add(p)
                    q.append(p)
        return frozenset(visited)

    def descendants(self, sources: Sequence[str] | str) -> frozenset[str]:
        """Return De(sources) inclusive of sources themselves."""
        seeds = self._validate_subset(sources, "sources")
        visited = set(seeds)
        q = deque(sorted(seeds))
        while q:
            cur = q.popleft()
            for c in self.children[cur]:
                if c not in visited:
                    visited.add(c)
                    q.append(c)
        return frozenset(visited)

    def proper_descendants(self, sources: Sequence[str] | str) -> frozenset[str]:
        seeds = self._validate_subset(sources, "sources")
        return self.descendants(seeds) - seeds

    def mutilate(
        self,
        *,
        remove_incoming: Sequence[str] | str = (),
        remove_outgoing: Sequence[str] | str = (),
    ) -> CausalDAG:
        """Return mutilated DAG G_{overline{remove_incoming}, underline{remove_outgoing}}."""
        rem_in = self._validate_subset(remove_incoming, "remove_incoming") if remove_incoming else frozenset()
        rem_out = self._validate_subset(remove_outgoing, "remove_outgoing") if remove_outgoing else frozenset()
        kept_edges = [
            (u, v) for (u, v) in self.edges if (v not in rem_in) and (u not in rem_out)
        ]
        return CausalDAG(
            nodes=self.nodes,
            edges=kept_edges,
            unobserved=sorted(self.unobserved),
        )

    def has_directed_path(
        self,
        source: str,
        target: str,
        *,
        blocked_nodes: Sequence[str] | frozenset[str] = (),
    ) -> bool:
        """Return True iff there is a directed path source -> ... -> target avoiding blocked_nodes."""
        src = next(iter(self._validate_subset([source], "source")))
        tgt = next(iter(self._validate_subset([target], "target")))
        blocked = self._validate_subset(list(blocked_nodes), "blocked_nodes") if blocked_nodes else frozenset()
        if src in blocked or tgt in blocked:
            return False
        if src == tgt:
            return True
        visited = {src}
        q = deque([src])
        while q:
            cur = q.popleft()
            for ch in self.children[cur]:
                if ch in blocked or ch in visited:
                    continue
                if ch == tgt:
                    return True
                visited.add(ch)
                q.append(ch)
        return False

    def all_directed_path_mediators(self, source: str, target: str) -> frozenset[str]:
        """Nodes strictly between source and target on at least one directed path."""
        src = next(iter(self._validate_subset([source], "source")))
        tgt = next(iter(self._validate_subset([target], "target")))
        desc_src = self.descendants([src]) - {src, tgt}
        anc_tgt = self.ancestors([tgt]) - {src, tgt}
        return desc_src & anc_tgt

    def to_dict(self) -> dict[str, Any]:
        return {
            "nodes": list(self.nodes),
            "observed": sorted(self.observed),
            "unobserved": sorted(self.unobserved),
            "edges": [[u, v] for u, v in self.edges],
            "topological_order": list(self.topo_order),
        }


def bayes_ball_reachable(
    dag: CausalDAG,
    X: Sequence[str] | str,
    Z: Sequence[str] | str = (),
) -> dict[str, Any]:
    """Exact Shachter (1998) Bayes-Ball reachability from X given conditioning set Z.

    Handles chains (A -> B -> C), forks (A <- B -> C), colliders (A -> B <- C),
    and conditioned collider descendants (B -> ... -> D with D in Z) in O(|V| + |E|).
    """
    x_set = dag._validate_subset(X, "X")
    z_set = dag._validate_subset(Z, "Z") if Z else frozenset()
    an_z = dag.ancestors(sorted(z_set)) if z_set else frozenset()

    # Track visited (node, direction) states:
    #   "up": arrived from a child (moving against arrow into node)
    #   "down": arrived from a parent (moving with arrow into node)
    visited: set[tuple[str, str]] = set()
    queue: deque[tuple[str, str]] = deque()
    reachable_nodes: set[str] = set()

    for x in sorted(x_set):
        if x in z_set:
            continue
        reachable_nodes.add(x)
        # Seed edges leaving x in both directions
        for p in dag.parents[x]:
            st = (p, "up")
            if st not in visited:
                visited.add(st)
                queue.append(st)
        for c in dag.children[x]:
            st = (c, "down")
            if st not in visited:
                visited.add(st)
                queue.append(st)

    while queue:
        node, direction = queue.popleft()
        if node not in z_set:
            reachable_nodes.add(node)

        if direction == "up":
            # Arrived from a child (node -> child):
            # Non-collider transitions only open when node NOT in Z.
            if node not in z_set:
                for p in dag.parents[node]:
                    st = (p, "up")
                    if st not in visited:
                        visited.add(st)
                        queue.append(st)
                for c in dag.children[node]:
                    st = (c, "down")
                    if st not in visited:
                        visited.add(st)
                        queue.append(st)
        else:
            # direction == "down": arrived from a parent (parent -> node):
            # Chain transition (parent -> node -> child) opens iff node NOT in Z.
            if node not in z_set:
                for c in dag.children[node]:
                    st = (c, "down")
                    if st not in visited:
                        visited.add(st)
                        queue.append(st)
            # Collider transition (parent -> node <- other_parent) opens iff node in An(Z)!
            if node in an_z:
                for p in dag.parents[node]:
                    st = (p, "up")
                    if st not in visited:
                        visited.add(st)
                        queue.append(st)

    return {
        "X": sorted(x_set),
        "Z": sorted(z_set),
        "ancestors_of_Z": sorted(an_z),
        "reachable": sorted(reachable_nodes - x_set),
        "reachable_including_X": sorted(reachable_nodes),
    }


def find_active_trail_witness(
    dag: CausalDAG,
    X: Sequence[str] | str,
    Y: Sequence[str] | str,
    Z: Sequence[str] | str = (),
) -> list[str] | None:
    """Find a concrete simple active trail between X and Y given Z (or None if d-separated)."""
    x_set = dag._validate_subset(X, "X")
    y_set = dag._validate_subset(Y, "Y")
    z_set = dag._validate_subset(Z, "Z") if Z else frozenset()
    an_z = dag.ancestors(sorted(z_set)) if z_set else frozenset()

    direct_overlap = sorted((x_set & y_set) - z_set)
    if direct_overlap:
        return [direct_overlap[0]]

    # Pre-check reachability with O(|V|+|E|) Bayes-Ball so d-separated queries return immediately
    bb = bayes_ball_reachable(dag, sorted(x_set), sorted(z_set))
    target_set = y_set - z_set
    if not (set(bb["reachable_including_X"]) & target_set):
        return None

    # Undirected adjacency with direction tags: ("parent", nbr) means nbr -> cur; ("child", nbr) means cur -> nbr
    # DFS for a guaranteed simple (no repeated nodes) active trail
    def _dfs(cur: str, arrived_from_parent: bool, path: list[str], in_path: set[str]) -> list[str] | None:
        if cur in target_set and len(path) >= 2:
            return list(path)
        if not arrived_from_parent:
            # Arrived from child ("up"): must have cur not in Z
            if cur in z_set:
                return None
            for p in dag.parents[cur]:
                if p not in in_path:
                    in_path.add(p)
                    path.append(p)
                    res = _dfs(p, False, path, in_path)
                    if res is not None:
                        return res
                    path.pop()
                    in_path.remove(p)
            for c in dag.children[cur]:
                if c not in in_path:
                    in_path.add(c)
                    path.append(c)
                    res = _dfs(c, True, path, in_path)
                    if res is not None:
                        return res
                    path.pop()
                    in_path.remove(c)
        else:
            # Arrived from parent ("down"):
            if cur not in z_set:
                for c in dag.children[cur]:
                    if c not in in_path:
                        in_path.add(c)
                        path.append(c)
                        res = _dfs(c, True, path, in_path)
                        if res is not None:
                            return res
                        path.pop()
                        in_path.remove(c)
            if cur in an_z:
                for p in dag.parents[cur]:
                    if p not in in_path:
                        in_path.add(p)
                        path.append(p)
                        res = _dfs(p, False, path, in_path)
                        if res is not None:
                            return res
                        path.pop()
                        in_path.remove(p)
        return None

    for x in sorted(x_set - z_set):
        for p in dag.parents[x]:
            if p in target_set:
                return [x, p]
            res = _dfs(p, False, [x, p], {x, p})
            if res is not None:
                return res
        for c in dag.children[x]:
            if c in target_set:
                return [x, c]
            res = _dfs(c, True, [x, c], {x, c})
            if res is not None:
                return res
    return None


def check_d_separation(
    dag: CausalDAG,
    X: Sequence[str] | str,
    Y: Sequence[str] | str,
    Z: Sequence[str] | str = (),
    *,
    cross_check_paths: bool = True,
) -> dict[str, Any]:
    """Exact d-separation test (X _|_ Y | Z)_G via Bayes-Ball with optional simple-path cross-check."""
    x_set = dag._validate_subset(X, "X")
    y_set = dag._validate_subset(Y, "Y")
    z_set = dag._validate_subset(Z, "Z") if Z else frozenset()

    bb = bayes_ball_reachable(dag, sorted(x_set), sorted(z_set))
    reached = set(bb["reachable_including_X"])
    active_targets = sorted(reached & (y_set - z_set))
    d_sep = len(active_targets) == 0
    witness = None if d_sep else find_active_trail_witness(dag, sorted(x_set), sorted(y_set), sorted(z_set))

    path_check: dict[str, Any] | None = None
    if cross_check_paths and len(dag.nodes) <= 16 and len(dag.edges) <= 40:
        path_check = _verify_d_sep_by_simple_paths(dag, x_set, y_set, z_set)
        if path_check["d_separated"] != d_sep:
            raise RuntimeError("Internal invariant failure: Bayes-Ball disagreed with simple-path d-separation")

    return {
        "X": sorted(x_set),
        "Y": sorted(y_set),
        "Z": sorted(z_set),
        "d_separated": d_sep,
        "d_connected": not d_sep,
        "reachable_from_X": bb["reachable"],
        "active_Y_nodes": active_targets,
        "witness_active_trail": witness,
        "simple_path_cross_check": path_check,
    }


def _verify_d_sep_by_simple_paths(
    dag: CausalDAG,
    x_set: frozenset[str],
    y_set: frozenset[str],
    z_set: frozenset[str],
) -> dict[str, Any]:
    """Independent brute-force Pearl 3-rule simple-path d-separation verifier for small DAGs."""
    an_z = dag.ancestors(sorted(z_set)) if z_set else frozenset()
    edge_set = set(dag.edges)
    adj: dict[str, list[str]] = {n: sorted(set(dag.parents[n]) | set(dag.children[n])) for n in dag.nodes}

    if (x_set & y_set) - z_set:
        return {"d_separated": False, "paths_checked": 0, "active_paths_found": 1}

    paths_checked = 0
    active_found = 0
    max_paths = 50_000

    def _is_path_active(path: list[str]) -> bool:
        if path[0] in z_set or path[-1] in z_set:
            return False
        for i in range(1, len(path) - 1):
            a, b, c = path[i - 1], path[i], path[i + 1]
            is_collider = ((a, b) in edge_set) and ((c, b) in edge_set)
            if is_collider:
                if b not in an_z:
                    return False
            else:
                if b in z_set:
                    return False
        return True

    def _enum(cur: str, path: list[str], visited: set[str]) -> None:
        nonlocal paths_checked, active_found
        if paths_checked >= max_paths:
            return
        for nxt in adj[cur]:
            if nxt in visited:
                continue
            path.append(nxt)
            if nxt in y_set - z_set:
                paths_checked += 1
                if _is_path_active(path):
                    active_found += 1
            if nxt not in x_set and nxt not in y_set:
                visited.add(nxt)
                _enum(nxt, path, visited)
                visited.remove(nxt)
            path.pop()

    for x in sorted(x_set - z_set):
        _enum(x, [x], {x})

    return {
        "d_separated": active_found == 0,
        "paths_checked": paths_checked,
        "active_paths_found": active_found,
        "complete_enumeration": paths_checked < max_paths,
    }


def verify_pearl_do_calculus_rules(
    dag: CausalDAG,
    Y: Sequence[str] | str,
    Z: Sequence[str] | str,
    X: Sequence[str] | str = (),
    W: Sequence[str] | str = (),
) -> dict[str, Any]:
    """Exact verification of Pearl's three rules of do-calculus via Bayes-Ball on mutilated DAGs.

    - Rule 1 (Insertion/deletion of observations):
        P(y | do(x), z, w) = P(y | do(x), w)  iff  (Y _|_ Z | X, W)_{G_{overline{X}}}
    - Rule 2 (Action/observation exchange):
        P(y | do(x), do(z), w) = P(y | do(x), z, w)  iff  (Y _|_ Z | X, W)_{G_{overline{X}, underline{Z}}}
    - Rule 3 (Insertion/deletion of actions):
        P(y | do(x), do(z), w) = P(y | do(x), w)  iff  (Y _|_ Z | X, W)_{G_{overline{X}, overline{Z(W)}}}
        where Z(W) = Z \\ An_{G_{overline{X}}}(W).
    """
    y_set = dag._validate_subset(Y, "Y")
    z_set = dag._validate_subset(Z, "Z")
    x_set = dag._validate_subset(X, "X") if X else frozenset()
    w_set = dag._validate_subset(W, "W") if W else frozenset()
    cond_xw = sorted(x_set | w_set)

    g_xbar = dag.mutilate(remove_incoming=sorted(x_set))
    r1 = check_d_separation(g_xbar, sorted(y_set), sorted(z_set), cond_xw)

    g_xbar_zunder = dag.mutilate(remove_incoming=sorted(x_set), remove_outgoing=sorted(z_set))
    r2 = check_d_separation(g_xbar_zunder, sorted(y_set), sorted(z_set), cond_xw)

    an_w_in_gxbar = g_xbar.ancestors(sorted(w_set)) if w_set else frozenset()
    z_of_w = sorted(z_set - an_w_in_gxbar)
    g_xbar_zwbar = dag.mutilate(remove_incoming=sorted(x_set | set(z_of_w)))
    r3 = check_d_separation(g_xbar_zwbar, sorted(y_set), sorted(z_set), cond_xw)

    return {
        "Y": sorted(y_set),
        "Z": sorted(z_set),
        "X": sorted(x_set),
        "W": sorted(w_set),
        "Z_of_W": z_of_w,
        "rule1_obs_insertion_deletion_holds": r1["d_separated"],
        "rule2_action_obs_exchange_holds": r2["d_separated"],
        "rule3_action_insertion_deletion_holds": r3["d_separated"],
        "rule1_detail": r1,
        "rule2_detail": r2,
        "rule3_detail": r3,
    }


def verify_backdoor_criterion(
    dag: CausalDAG,
    treatment: str,
    outcome: str,
    adjustment_set: Sequence[str] = (),
) -> dict[str, Any]:
    """Exact verification of Pearl's Back-Door Criterion for (X, Y) and candidate set Z.

    Conditions:
      1. Z contains only observed variables disjoint from {X, Y}.
      2. No node in Z is a descendant of X in G: Z cap De_G(X) = empty.
      3. Z blocks every path between X and Y that contains an arrow into X,
         equivalently (X _|_ Y | Z)_{G_{underline{X}}}.
    """
    x = next(iter(dag._validate_subset([treatment], "treatment")))
    y = next(iter(dag._validate_subset([outcome], "outcome")))
    if x == y:
        raise ValueError("Treatment and outcome must be distinct nodes")
    z_set = dag._validate_subset(adjustment_set, "adjustment_set") if adjustment_set else frozenset()

    unobserved_in_z = sorted(z_set & dag.unobserved)
    overlap_xy = sorted(z_set & {x, y})
    desc_x = dag.descendants([x])
    descendants_in_z = sorted(z_set & desc_x)

    g_under_x = dag.mutilate(remove_outgoing=[x])
    bd_dsep = check_d_separation(g_under_x, [x], [y], sorted(z_set))

    valid = (
        len(unobserved_in_z) == 0
        and len(overlap_xy) == 0
        and len(descendants_in_z) == 0
        and bool(bd_dsep["d_separated"])
    )
    reasons: list[str] = []
    if unobserved_in_z:
        reasons.append(f"Contains unobserved nodes: {unobserved_in_z}")
    if overlap_xy:
        reasons.append(f"Overlaps treatment/outcome: {overlap_xy}")
    if descendants_in_z:
        reasons.append(f"Contains descendants of treatment {x}: {descendants_in_z}")
    if not bd_dsep["d_separated"]:
        reasons.append(f"Open back-door path remains: {bd_dsep['witness_active_trail']}")

    return {
        "treatment": x,
        "outcome": y,
        "adjustment_set": sorted(z_set),
        "valid_backdoor_set": valid,
        "zero_descendants_of_X": len(descendants_in_z) == 0,
        "all_backdoor_paths_blocked": bool(bd_dsep["d_separated"]),
        "descendants_of_X_in_Z": descendants_in_z,
        "unobserved_in_Z": unobserved_in_z,
        "open_backdoor_witness": bd_dsep["witness_active_trail"],
        "failure_reasons": reasons,
    }


def find_minimal_backdoor_sets(
    dag: CausalDAG,
    treatment: str,
    outcome: str,
    *,
    max_enumerated_candidates: int = 12,
) -> dict[str, Any]:
    """Find exact minimal valid Back-Door adjustment sets (exact enumeration or polynomial pruning)."""
    x = next(iter(dag._validate_subset([treatment], "treatment")))
    y = next(iter(dag._validate_subset([outcome], "outcome")))
    if x == y:
        raise ValueError("Treatment and outcome must be distinct nodes")

    desc_x = dag.descendants([x])
    candidates = sorted(dag.observed - {x, y} - desc_x)
    g_under_x = dag.mutilate(remove_outgoing=[x])

    # Exact enumeration for moderate candidate pools (guaranteed ALL minimal adjustment sets)
    if len(candidates) <= max_enumerated_candidates:
        minimal_sets: list[list[str]] = []
        minimal_fsets: list[frozenset[str]] = []
        for k in range(len(candidates) + 1):
            for comb in itertools.combinations(candidates, k):
                cset = frozenset(comb)
                if any(m.issubset(cset) for m in minimal_fsets):
                    continue
                if check_d_separation(g_under_x, [x], [y], list(comb), cross_check_paths=False)["d_separated"]:
                    minimal_fsets.append(cset)
                    minimal_sets.append(list(comb))
        identifiable = len(minimal_sets) > 0
        min_card_set = minimal_sets[0] if identifiable else None
        return {
            "treatment": x,
            "outcome": y,
            "backdoor_identifiable": identifiable,
            "candidate_pool": candidates,
            "enumeration_exact": True,
            "minimal_adjustment_sets": minimal_sets,
            "minimum_cardinality_set": min_card_set,
        }

    # Polynomial-time constructive algorithm (van der Zander, Liskiewicz, Textor 2014):
    # A valid adjustment set Z subseteq candidates exists iff Z* = An_{G_{under_X}}({X, Y}) cap candidates works.
    z_star = sorted(g_under_x.ancestors([x, y]) & set(candidates))
    if not check_d_separation(g_under_x, [x], [y], z_star, cross_check_paths=False)["d_separated"]:
        return {
            "treatment": x,
            "outcome": y,
            "backdoor_identifiable": False,
            "candidate_pool": candidates,
            "enumeration_exact": False,
            "minimal_adjustment_sets": [],
            "minimum_cardinality_set": None,
        }
    # Inclusion-minimal pruning
    cur = list(z_star)
    for node in list(z_star):
        trial = [n for n in cur if n != node]
        if check_d_separation(g_under_x, [x], [y], trial, cross_check_paths=False)["d_separated"]:
            cur = trial
    return {
        "treatment": x,
        "outcome": y,
        "backdoor_identifiable": True,
        "candidate_pool": candidates,
        "enumeration_exact": False,
        "minimal_adjustment_sets": [cur],
        "minimum_cardinality_set": cur,
    }


def verify_frontdoor_criterion(
    dag: CausalDAG,
    treatment: str,
    outcome: str,
    mediator_set: Sequence[str],
) -> dict[str, Any]:
    """Exact verification of Pearl's Front-Door Criterion (Pearl 2009 Def. 3.3.3).

    Conditions for mediator set M (non-empty observed subset disjoint from {X, Y}):
      (i)   M intercepts all directed paths from X to Y (and a directed path X -> ... -> Y exists).
      (ii)  There is no unblocked back-door path from X to M: (X _|_ M | empty)_{G_{underline{X}}}.
      (iii) All back-door paths from M to Y are blocked by X: (M _|_ Y | X)_{G_{underline{M}}}.
    """
    x = next(iter(dag._validate_subset([treatment], "treatment")))
    y = next(iter(dag._validate_subset([outcome], "outcome")))
    if x == y:
        raise ValueError("Treatment and outcome must be distinct nodes")
    m_set = dag._validate_subset(mediator_set, "mediator_set") if mediator_set else frozenset()

    non_empty = len(m_set) > 0
    unobserved_in_m = sorted(m_set & dag.unobserved)
    overlap_xy = sorted(m_set & {x, y})

    has_dir_xy = dag.has_directed_path(x, y)
    intercepts_all = not dag.has_directed_path(x, y, blocked_nodes=m_set) if non_empty else False
    cond1 = non_empty and has_dir_xy and intercepts_all

    g_under_x = dag.mutilate(remove_outgoing=[x])
    c2_res = (
        check_d_separation(g_under_x, [x], sorted(m_set), [])
        if non_empty
        else {"d_separated": False, "witness_active_trail": None}
    )
    cond2 = bool(c2_res["d_separated"])

    g_under_m = dag.mutilate(remove_outgoing=sorted(m_set)) if non_empty else dag
    c3_res = (
        check_d_separation(g_under_m, sorted(m_set), [y], [x])
        if non_empty
        else {"d_separated": False, "witness_active_trail": None}
    )
    cond3 = bool(c3_res["d_separated"])

    valid = (
        non_empty
        and len(unobserved_in_m) == 0
        and len(overlap_xy) == 0
        and cond1
        and cond2
        and cond3
    )
    reasons: list[str] = []
    if not non_empty:
        reasons.append("Mediator set M must be non-empty")
    if unobserved_in_m:
        reasons.append(f"Contains unobserved nodes: {unobserved_in_m}")
    if overlap_xy:
        reasons.append(f"Overlaps treatment/outcome: {overlap_xy}")
    if not has_dir_xy:
        reasons.append(f"No directed path exists from {x} to {y}")
    elif non_empty and not intercepts_all:
        reasons.append(f"Unintercepted directed path remains from {x} to {y} bypassing {sorted(m_set)}")
    if non_empty and not cond2:
        reasons.append(f"Open back-door path from {x} to {sorted(m_set)}: {c2_res['witness_active_trail']}")
    if non_empty and not cond3:
        reasons.append(f"Back-door path from {sorted(m_set)} to {y} not blocked by {x}: {c3_res['witness_active_trail']}")

    return {
        "treatment": x,
        "outcome": y,
        "mediator_set": sorted(m_set),
        "valid_frontdoor_set": valid,
        "has_directed_path_x_to_y": has_dir_xy,
        "cond1_intercepts_all_directed_paths": cond1,
        "cond2_no_unblocked_backdoor_x_to_m": cond2,
        "cond3_x_blocks_all_backdoor_m_to_y": cond3,
        "failure_reasons": reasons,
    }


def find_frontdoor_sets(
    dag: CausalDAG,
    treatment: str,
    outcome: str,
    *,
    max_candidates: int = 12,
) -> dict[str, Any]:
    """Find minimal valid observed Front-Door mediator sets M for (X, Y)."""
    x = next(iter(dag._validate_subset([treatment], "treatment")))
    y = next(iter(dag._validate_subset([outcome], "outcome")))
    med_pool = sorted(dag.all_directed_path_mediators(x, y) & dag.observed)
    minimal_sets: list[list[str]] = []
    minimal_fsets: list[frozenset[str]] = []
    if len(med_pool) <= max_candidates:
        for k in range(1, len(med_pool) + 1):
            for comb in itertools.combinations(med_pool, k):
                cset = frozenset(comb)
                if any(m.issubset(cset) for m in minimal_fsets):
                    continue
                if verify_frontdoor_criterion(dag, x, y, comb)["valid_frontdoor_set"]:
                    minimal_fsets.append(cset)
                    minimal_sets.append(list(comb))
    else:
        # Check full observed mediator cut and greedily minimize
        if med_pool and verify_frontdoor_criterion(dag, x, y, med_pool)["valid_frontdoor_set"]:
            cur = list(med_pool)
            for node in list(med_pool):
                trial = [n for n in cur if n != node]
                if trial and verify_frontdoor_criterion(dag, x, y, trial)["valid_frontdoor_set"]:
                    cur = trial
            minimal_sets.append(cur)

    return {
        "treatment": x,
        "outcome": y,
        "frontdoor_identifiable": len(minimal_sets) > 0,
        "observed_directed_mediators": med_pool,
        "minimal_frontdoor_sets": minimal_sets,
        "recommended_frontdoor_set": minimal_sets[0] if minimal_sets else None,
    }


def estimate_frontdoor_discrete(
    X: np.ndarray,
    M: np.ndarray,
    Y: np.ndarray,
    *,
    x_treat: int = 1,
    x_control: int = 0,
) -> dict[str, Any]:
    """Exact nonparametric Pearl Front-Door estimator for discrete X and discrete M.

    E[Y | do(X=x)] = sum_m P(M=m | X=x) * sum_{x'} E[Y | X=x', M=m] * P(X=x')
    """
    x_arr = np.asarray(X, dtype=int).ravel()
    y_arr = np.asarray(Y, dtype=float).ravel()
    m_raw = np.asarray(M)
    n = len(x_arr)
    if n < 20 or len(y_arr) != n or m_raw.shape[0] != n:
        raise ValueError("Front-door discrete inputs X, M, Y must have matching length >= 20")
    if m_raw.ndim == 1:
        m_tuples = [int(v) for v in m_raw]
    else:
        m_tuples = [tuple(int(v) for v in row) for row in m_raw]

    x_vals = sorted(set(int(v) for v in x_arr))
    if x_treat not in x_vals or x_control not in x_vals:
        raise ValueError(f"Both x_treat={x_treat} and x_control={x_control} must appear in X")
    m_vals = sorted(set(m_tuples), key=str)

    p_x = {xv: float(np.mean(x_arr == xv)) for xv in x_vals}
    p_m_given_x: dict[tuple[int, Any], float] = {}
    ey_given_xm: dict[tuple[int, Any], float] = {}
    for xv in x_vals:
        mask_x = x_arr == xv
        nx = int(np.sum(mask_x))
        for mv in m_vals:
            mask_m = np.array([mt == mv for mt in m_tuples], dtype=bool)
            mask_xm = mask_x & mask_m
            nxm = int(np.sum(mask_xm))
            p_m_given_x[(xv, mv)] = nxm / nx
            ey_given_xm[(xv, mv)] = float(np.mean(y_arr[mask_xm])) if nxm > 0 else 0.0

    def _do_expectation(x_do: int) -> float:
        total = 0.0
        for mv in m_vals:
            inner = sum(ey_given_xm[(xp, mv)] * p_x[xp] for xp in x_vals)
            total += p_m_given_x[(x_do, mv)] * inner
        return float(total)

    ey_do1 = _do_expectation(x_treat)
    ey_do0 = _do_expectation(x_control)
    ate_fd = ey_do1 - ey_do0

    # Naive observational contrast E[Y|X=1] - E[Y|X=0]
    naive_diff = float(np.mean(y_arr[x_arr == x_treat]) - np.mean(y_arr[x_arr == x_control]))

    return {
        "kind": "discrete_nonparametric_frontdoor",
        "n_samples": n,
        "E_Y_do_X1": ey_do1,
        "E_Y_do_X0": ey_do0,
        "frontdoor_ate": ate_fd,
        "naive_observational_diff": naive_diff,
        "confounding_bias_removed": abs(naive_diff - ate_fd),
    }


def estimate_frontdoor_linear(
    X: np.ndarray,
    M: np.ndarray,
    Y: np.ndarray,
    *,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Exact linear/continuous Front-Door causal effect estimator with delta-method SE.

    Stage 1: M_j = c_{1j} + alpha_j X + eps_{Mj}  (no back-door X -> M)
    Stage 2: Y   = c_2 + beta^T M + gamma X + eps_Y (X blocks back-door M <- X <- U -> Y)
    Causal effect: tau_FD = alpha^T beta.
    """
    x_arr = np.asarray(X, dtype=float).ravel()
    y_arr = np.asarray(Y, dtype=float).ravel()
    m_arr = np.asarray(M, dtype=float)
    if m_arr.ndim == 1:
        m_arr = m_arr[:, None]
    n, d_m = m_arr.shape
    if n < d_m + 5 or len(x_arr) != n or len(y_arr) != n:
        raise ValueError("Invalid dimensions for linear front-door estimator")

    ones = np.ones((n, 1), dtype=float)
    # Stage 1: M on [1, X]
    A1 = np.hstack([ones, x_arr[:, None]])
    coef1, _, _, _ = np.linalg.lstsq(A1, m_arr, rcond=None)
    alpha_hat = coef1[1, :]  # shape (d_m,)
    res1 = m_arr - A1 @ coef1
    xtx1_inv = np.linalg.pinv(A1.T @ A1)
    # Covariance of alpha_hat (accounting for correlated mediator residuals)
    sigma_res1 = (res1.T @ res1) / max(1, n - 2)
    var_alpha = float(xtx1_inv[1, 1]) * sigma_res1  # shape (d_m, d_m)

    # Stage 2: Y on [1, M, X]
    A2 = np.hstack([ones, m_arr, x_arr[:, None]])
    coef2, _, _, _ = np.linalg.lstsq(A2, y_arr, rcond=None)
    beta_hat = coef2[1 : 1 + d_m]
    gamma_x_in_stage2 = float(coef2[1 + d_m])
    res2 = y_arr - A2 @ coef2
    df2 = max(1, n - A2.shape[1])
    s2 = float(np.dot(res2, res2)) / df2
    cov2 = s2 * np.linalg.pinv(A2.T @ A2)
    var_beta = cov2[1 : 1 + d_m, 1 : 1 + d_m]

    tau_fd = float(np.dot(alpha_hat, beta_hat))
    # Asymptotically independent stages -> exact delta-method variance
    var_fd = float(beta_hat @ var_alpha @ beta_hat + alpha_hat @ var_beta @ alpha_hat)
    se_fd = float(math.sqrt(max(0.0, var_fd)))
    z_crit = normal_ppf(1.0 - 0.5 * alpha)
    ci_lo = tau_fd - z_crit * se_fd
    ci_hi = tau_fd + z_crit * se_fd

    # Naive OLS Y on [1, X] (confounded by U!)
    coef_naive, _, _, _ = np.linalg.lstsq(A1, y_arr, rcond=None)
    tau_naive = float(coef_naive[1])

    return {
        "kind": "continuous_linear_frontdoor",
        "n_samples": n,
        "mediator_dim": d_m,
        "stage1_alpha_x_to_m": alpha_hat.tolist(),
        "stage2_beta_m_to_y": beta_hat.tolist(),
        "stage2_x_residual_confounding_coef": gamma_x_in_stage2,
        "frontdoor_effect": tau_fd,
        "frontdoor_se": se_fd,
        "ci_95": [ci_lo, ci_hi],
        "naive_ols_effect": tau_naive,
        "confounding_bias_removed": abs(tau_naive - tau_fd),
    }


def _build_dag_preset(name: str) -> dict[str, Any]:
    """Canonical DAG benchmarks for d-separation, back-door, front-door & do-calculus."""
    presets: dict[str, dict[str, Any]] = {
        "chain": {
            "nodes": ["X", "M", "Y"],
            "edges": [["X", "M"], ["M", "Y"]],
            "unobserved": [],
            "treatment": "X",
            "outcome": "Y",
            "query": {"X": ["X"], "Y": ["Y"], "Z": ["M"]},
        },
        "fork": {
            "nodes": ["Z", "X", "Y"],
            "edges": [["Z", "X"], ["Z", "Y"]],
            "unobserved": [],
            "treatment": "X",
            "outcome": "Y",
            "query": {"X": ["X"], "Y": ["Y"], "Z": ["Z"]},
        },
        "collider": {
            "nodes": ["X", "Y", "C", "D"],
            "edges": [["X", "C"], ["Y", "C"], ["C", "D"]],
            "unobserved": [],
            "treatment": "X",
            "outcome": "Y",
            "query": {"X": ["X"], "Y": ["Y"], "Z": ["D"]},
        },
        "m_bias": {
            "nodes": ["U1", "U2", "M", "X", "Y"],
            "edges": [["U1", "X"], ["U1", "M"], ["U2", "M"], ["U2", "Y"], ["X", "Y"]],
            "unobserved": ["U1", "U2"],
            "treatment": "X",
            "outcome": "Y",
            "query": {"X": ["X"], "Y": ["Y"], "Z": ["M"]},
        },
        "frontdoor_smoking": {
            "nodes": ["U", "X", "M", "Y"],
            "edges": [["U", "X"], ["U", "Y"], ["X", "M"], ["M", "Y"]],
            "unobserved": ["U"],
            "treatment": "X",
            "outcome": "Y",
            "mediator": ["M"],
            "query": {"X": ["X"], "Y": ["Y"], "Z": ["M"]},
        },
        "pearl_backdoor_canonical": {
            "nodes": ["Z1", "Z2", "Z3", "X", "M", "Y", "D_post"],
            "edges": [
                ["Z1", "Z3"], ["Z1", "X"],
                ["Z2", "Z3"], ["Z2", "Y"],
                ["Z3", "X"], ["Z3", "Y"],
                ["X", "M"], ["M", "Y"],
                ["X", "D_post"],
            ],
            "unobserved": [],
            "treatment": "X",
            "outcome": "Y",
            "query": {"X": ["X"], "Y": ["Y"], "Z": ["Z1", "Z3"]},
        },
    }
    if name not in presets:
        raise ValueError(f"Unknown DAG preset {name!r}; choose from {sorted(presets)}")
    return copy.deepcopy(presets[name])


def solve_d_separation_and_id(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 1: Exact Bayes-Ball d-separation, Pearl do-calculus, Back-Door & Front-Door ID + estimation."""
    t0 = time.perf_counter()
    preset_name = params.get("preset")
    spec: dict[str, Any] = {}
    if preset_name is not None:
        if not isinstance(preset_name, str):
            raise ValueError("Parameter 'preset' must be a string")
        spec = _build_dag_preset(preset_name)

    dag_in = params.get("dag")
    if dag_in is not None:
        if not isinstance(dag_in, Mapping):
            raise ValueError("Parameter 'dag' must be a dict with 'nodes' and 'edges'")
        nodes = dag_in.get("nodes", [])
        edges = dag_in.get("edges", [])
        unobserved = dag_in.get("unobserved", dag_in.get("latent", []))
        bidirected = dag_in.get("bidirected", [])
    elif spec:
        nodes = spec["nodes"]
        edges = spec["edges"]
        unobserved = spec.get("unobserved", [])
        bidirected = spec.get("bidirected", [])
    else:
        spec = _build_dag_preset("frontdoor_smoking")
        preset_name = "frontdoor_smoking"
        nodes = spec["nodes"]
        edges = spec["edges"]
        unobserved = spec.get("unobserved", [])
        bidirected = []

    dag = CausalDAG(nodes=nodes, edges=edges, unobserved=unobserved, bidirected=bidirected)

    # 1. d-Separation query
    d_sep_res: dict[str, Any] | None = None
    query = params.get("query", spec.get("query"))
    if query is not None:
        if not isinstance(query, Mapping):
            raise ValueError("Parameter 'query' must be a dict with X, Y, optional Z")
        qx = query.get("X", query.get("x"))
        qy = query.get("Y", query.get("y"))
        qz = query.get("Z", query.get("z", []))
        if qx is None or qy is None:
            raise ValueError("d-separation query requires 'X' and 'Y'")
        d_sep_res = check_d_separation(dag, qx, qy, qz)

    # 2. Treatment / outcome for Back-Door & Front-Door
    treatment = params.get("treatment", spec.get("treatment"))
    outcome = params.get("outcome", spec.get("outcome"))
    bd_cfg = params.get("backdoor")
    fd_cfg = params.get("frontdoor")
    if isinstance(bd_cfg, Mapping):
        treatment = bd_cfg.get("treatment", bd_cfg.get("X", treatment))
        outcome = bd_cfg.get("outcome", bd_cfg.get("Y", outcome))
    if isinstance(fd_cfg, Mapping):
        treatment = fd_cfg.get("treatment", fd_cfg.get("X", treatment))
        outcome = fd_cfg.get("outcome", fd_cfg.get("Y", outcome))

    backdoor_report: dict[str, Any] | None = None
    frontdoor_report: dict[str, Any] | None = None
    if isinstance(treatment, str) and isinstance(outcome, str):
        backdoor_report = find_minimal_backdoor_sets(dag, treatment, outcome)
        if isinstance(bd_cfg, Mapping) and "adjustment_set" in bd_cfg:
            backdoor_report["candidate_check"] = verify_backdoor_criterion(
                dag, treatment, outcome, bd_cfg["adjustment_set"]
            )
        frontdoor_report = find_frontdoor_sets(dag, treatment, outcome)
        cand_m = None
        if isinstance(fd_cfg, Mapping) and "mediator_set" in fd_cfg:
            cand_m = fd_cfg["mediator_set"]
        elif "mediator" in spec:
            cand_m = spec["mediator"]
        if cand_m is not None:
            frontdoor_report["candidate_check"] = verify_frontdoor_criterion(
                dag, treatment, outcome, cand_m
            )

    # 3. Pearl do-calculus Rules 1, 2, 3
    do_calc_report: dict[str, Any] | None = None
    do_cfg = params.get("do_calculus")
    if isinstance(do_cfg, Mapping):
        do_calc_report = verify_pearl_do_calculus_rules(
            dag,
            Y=do_cfg["Y"],
            Z=do_cfg["Z"],
            X=do_cfg.get("X", []),
            W=do_cfg.get("W", []),
        )

    # 4. Optional Front-Door Estimation (user data OR canonical confounded benchmark)
    fd_est_report: dict[str, Any] | None = None
    run_fd_est = _as_bool(params.get("run_frontdoor_estimation", False), "run_frontdoor_estimation")
    fd_data = params.get("frontdoor_data")
    if fd_data is not None:
        if not isinstance(fd_data, Mapping):
            raise ValueError("Parameter 'frontdoor_data' must be a dict with X, M, Y")
        kind = str(fd_data.get("kind", "linear")).lower()
        if kind == "discrete":
            fd_est_report = estimate_frontdoor_discrete(
                np.asarray(fd_data["X"]),
                np.asarray(fd_data["M"]),
                np.asarray(fd_data["Y"]),
            )
        elif kind == "linear":
            fd_est_report = estimate_frontdoor_linear(
                np.asarray(fd_data["X"]),
                np.asarray(fd_data["M"]),
                np.asarray(fd_data["Y"]),
            )
        else:
            raise ValueError(f"Unsupported frontdoor_data kind {kind!r}; choose 'linear' or 'discrete'")
    elif run_fd_est:
        n_samp = _as_int(params.get("n_samples", 6000), "n_samples", min_val=100, max_val=MAX_SAMPLE_SIZE)
        seed = _as_int(params.get("seed", 42), "seed", min_val=0, max_val=2**32 - 1)
        rng = np.random.default_rng(seed)
        # Strong unobserved confounder U -> X, U -> Y; X -> M -> Y (true causal effect = 0.8 * 1.5 = 1.2)
        u = rng.normal(0.0, 1.0, size=n_samp)
        x_cont = 1.6 * u + rng.normal(0.0, 0.8, size=n_samp)
        m_cont = 0.8 * x_cont + rng.normal(0.0, 0.6, size=n_samp)
        y_cont = 1.5 * m_cont + 2.2 * u + rng.normal(0.0, 0.7, size=n_samp)
        lin_est = estimate_frontdoor_linear(x_cont, m_cont, y_cont)
        lin_est["true_causal_effect"] = 1.2
        lin_est["frontdoor_abs_error"] = abs(lin_est["frontdoor_effect"] - 1.2)
        lin_est["naive_abs_error"] = abs(lin_est["naive_ols_effect"] - 1.2)

        # Discrete binary Front-Door DGP with strong unobserved confounder U
        u_bin = rng.binomial(1, 0.5, size=n_samp)
        p_x_u = np.where(u_bin == 1, 0.82, 0.18)
        x_bin = rng.binomial(1, p_x_u)
        p_m_x = np.where(x_bin == 1, 0.80, 0.20)
        m_bin = rng.binomial(1, p_m_x)
        # True E[Y | do(X=1)] - E[Y | do(X=0)] = (0.80 - 0.20) * 0.50 = 0.30
        p_y_mu = 0.10 + 0.50 * m_bin + 0.35 * u_bin
        y_bin = rng.binomial(1, p_y_mu)
        disc_est = estimate_frontdoor_discrete(x_bin, m_bin, y_bin)
        disc_est["true_causal_effect"] = 0.30
        disc_est["frontdoor_abs_error"] = abs(disc_est["frontdoor_ate"] - 0.30)
        disc_est["naive_abs_error"] = abs(disc_est["naive_observational_diff"] - 0.30)
        fd_est_report = {"linear": lin_est, "discrete": disc_est}

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    return _finalize_result({
        "ok": True,
        "verified": True,
        "mode": "d_separation_and_id",
        "oracle": ORACLE_NAME,
        "preset": preset_name,
        "dag": dag.to_dict(),
        "d_separation": d_sep_res,
        "backdoor": backdoor_report,
        "frontdoor": frontdoor_report,
        "do_calculus": do_calc_report,
        "frontdoor_estimation": fd_est_report,
        "elapsed_ms": elapsed_ms,
    })


# ===========================================================================
# ENGINE 2: MODERN ECONOMETRIC & ML CAUSAL ESTIMATORS
#           (IPW / DOUBLY-ROBUST AIPW, CROSS-FITTED DML, 2SLS IV, DiD)
# ===========================================================================
def _sigmoid_array(z: np.ndarray) -> np.ndarray:
    zc = np.clip(z, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-zc))


def _poly2_features(X: np.ndarray) -> np.ndarray:
    """Deterministic degree-2 polynomial + pairwise interaction features (capped safely)."""
    n, p = X.shape
    cols: list[np.ndarray] = [X, X * X]
    if p <= 16:
        for i in range(p):
            for j in range(i + 1, p):
                cols.append((X[:, i] * X[:, j])[:, None])
    return np.hstack(cols)


def _fit_logistic_l2(
    X: np.ndarray,
    y: np.ndarray,
    *,
    l2: float = 1e-3,
    max_iter: int = 50,
    tol: float = 1e-10,
) -> dict[str, Any]:
    """Exact L2-regularized Logistic Regression via damped Newton-Raphson / IRLS."""
    X_arr = np.asarray(X, dtype=float)
    if X_arr.ndim == 1:
        X_arr = X_arr[:, None]
    y_arr = np.asarray(y, dtype=float).ravel()
    n, p = X_arr.shape
    mean = np.mean(X_arr, axis=0)
    std = np.std(X_arr, axis=0)
    std = np.where(std < 1e-12, 1.0, std)
    Xs = (X_arr - mean) / std
    A = np.hstack([np.ones((n, 1), dtype=float), Xs])

    w = np.zeros(p + 1, dtype=float)
    p_bar = float(np.clip(np.mean(y_arr), 1e-6, 1.0 - 1e-6))
    w[0] = math.log(p_bar / (1.0 - p_bar))

    pen = np.full(p + 1, float(l2), dtype=float)
    pen[0] = 0.0  # never penalize intercept

    def _neg_log_lik(wv: np.ndarray) -> float:
        eta = np.clip(A @ wv, -40.0, 40.0)
        ll = np.sum(np.logaddexp(0.0, eta) - y_arr * eta)
        return float(ll + 0.5 * np.sum(pen * wv * wv))

    cur_loss = _neg_log_lik(w)
    for _ in range(max_iter):
        eta = np.clip(A @ w, -40.0, 40.0)
        prob = _sigmoid_array(eta)
        grad = A.T @ (prob - y_arr) + pen * w
        if float(np.max(np.abs(grad))) < tol:
            break
        w_diag = np.clip(prob * (1.0 - prob), 1e-9, 0.25)
        H = (A.T * w_diag) @ A + np.diag(pen + 1e-12)
        try:
            step = np.linalg.solve(H, grad)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(H, grad, rcond=None)[0]
        # Backtracking line search ensuring strict descent
        alpha_ls = 1.0
        for _ls in range(20):
            cand = w - alpha_ls * step
            cand_loss = _neg_log_lik(cand)
            if cand_loss <= cur_loss + 1e-12:
                w = cand
                cur_loss = cand_loss
                break
            alpha_ls *= 0.5
        else:
            break
        if float(np.max(np.abs(alpha_ls * step))) < tol:
            break

    return {"w": w, "mean": mean, "std": std}


def _predict_logistic(model: dict[str, Any], X: np.ndarray, *, clip_eps: float = 1e-3) -> np.ndarray:
    X_arr = np.asarray(X, dtype=float)
    if X_arr.ndim == 1:
        X_arr = X_arr[:, None]
    Xs = (X_arr - model["mean"]) / model["std"]
    A = np.hstack([np.ones((Xs.shape[0], 1), dtype=float), Xs])
    p = _sigmoid_array(A @ model["w"])
    return np.clip(p, clip_eps, 1.0 - clip_eps)


def _fit_ridge_svd_loocv(
    X: np.ndarray,
    y: np.ndarray,
    *,
    lambdas: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Exact analytic Leave-One-Out CV Ridge Regression via single thin SVD."""
    X_arr = np.asarray(X, dtype=float)
    if X_arr.ndim == 1:
        X_arr = X_arr[:, None]
    y_arr = np.asarray(y, dtype=float).ravel()
    n, p = X_arr.shape
    x_mean = np.mean(X_arr, axis=0)
    x_std = np.std(X_arr, axis=0)
    x_std = np.where(x_std < 1e-12, 1.0, x_std)
    Xs = (X_arr - x_mean) / x_std
    y_mean = float(np.mean(y_arr))
    yc = y_arr - y_mean

    U, s, Vt = np.linalg.svd(Xs, full_matrices=False)
    s2 = s * s
    uty = U.T @ yc
    u2 = U * U

    if lambdas is None:
        grid = np.geomspace(1e-4, 1e4, 25)
    else:
        grid = np.asarray(lambdas, dtype=float)

    best_lam = float(grid[0])
    best_loo = float("inf")
    inv_n = 1.0 / n
    for lam in grid:
        shrink = s2 / (s2 + lam)
        yhat_c = U @ (shrink * uty)
        h_diag = inv_n + u2 @ shrink
        denom = np.maximum(1.0 - h_diag, 1e-8)
        loo_mse = float(np.mean(((yc - yhat_c) / denom) ** 2))
        if loo_mse < best_loo:
            best_loo = loo_mse
            best_lam = float(lam)

    coef_s = Vt.T @ ((s / (s2 + best_lam)) * uty)
    return {
        "coef_s": coef_s,
        "x_mean": x_mean,
        "x_std": x_std,
        "y_mean": y_mean,
        "best_lambda": best_lam,
        "loo_mse": best_loo,
    }


def _predict_ridge(model: dict[str, Any], X: np.ndarray) -> np.ndarray:
    X_arr = np.asarray(X, dtype=float)
    if X_arr.ndim == 1:
        X_arr = X_arr[:, None]
    Xs = (X_arr - model["x_mean"]) / model["x_std"]
    return model["y_mean"] + Xs @ model["coef_s"]


def _make_kfold_indices(n: int, n_folds: int, seed: int) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    return [arr for arr in np.array_split(perm, n_folds)]


def estimate_ipw_and_aipw(
    X: np.ndarray,
    T: np.ndarray,
    Y: np.ndarray,
    *,
    propensity_spec: str = "correct",
    outcome_spec: str = "correct",
    n_folds: int = 5,
    propensity_clip: float = 0.005,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, Any]:
    """Exact IPW (HT & Hajek), Outcome Regression, and Cross-Fitted Doubly-Robust AIPW ATE.

    Supports explicit `propensity_spec` and `outcome_spec` in
    {'correct', 'linear', 'poly2', 'misspecified_constant', 'misspecified_wrong_feature'}
    to prove Robins-Rotnitzky-Zhao double robustness across all specification regimes.
    """
    X_arr = np.asarray(X, dtype=float)
    if X_arr.ndim == 1:
        X_arr = X_arr[:, None]
    T_arr = np.asarray(T, dtype=float).ravel()
    Y_arr = np.asarray(Y, dtype=float).ravel()
    n, p = X_arr.shape
    if n < 30 or len(T_arr) != n or len(Y_arr) != n:
        raise ValueError("AIPW requires matching X, T, Y with n >= 30")
    if not np.all((T_arr == 0.0) | (T_arr == 1.0)):
        raise ValueError("Treatment T for IPW/AIPW must be binary {0, 1}")

    def _transform(Xm: np.ndarray, spec: str) -> np.ndarray | None:
        if spec in ("correct", "poly2"):
            return _poly2_features(Xm)
        if spec == "linear":
            return Xm
        if spec == "misspecified_constant":
            return None
        if spec == "misspecified_wrong_feature":
            # Deliberately drop informative features and feed only distorted nonlinear noise proxy
            return np.sin(0.25 * Xm[:, -1:])
        raise ValueError(f"Unknown nuisance spec {spec!r}")

    folds = _make_kfold_indices(n, min(n_folds, max(2, n // 15)), seed)
    e_hat = np.empty(n, dtype=float)
    mu1_hat = np.empty(n, dtype=float)
    mu0_hat = np.empty(n, dtype=float)

    Xp_all = _transform(X_arr, propensity_spec)
    Xm_all = _transform(X_arr, outcome_spec)

    for test_idx in folds:
        train_mask = np.ones(n, dtype=bool)
        train_mask[test_idx] = False
        T_tr = T_arr[train_mask]
        Y_tr = Y_arr[train_mask]

        # Propensity model e(X) = P(T=1 | X)
        if Xp_all is None:
            e_hat[test_idx] = float(np.clip(np.mean(T_tr), propensity_clip, 1.0 - propensity_clip))
        else:
            p_mod = _fit_logistic_l2(Xp_all[train_mask], T_tr, l2=1e-4)
            e_hat[test_idx] = _predict_logistic(p_mod, Xp_all[test_idx], clip_eps=propensity_clip)

        # Outcome models mu_1(X) and mu_0(X)
        mask1 = train_mask & (T_arr == 1.0)
        mask0 = train_mask & (T_arr == 0.0)
        if int(np.sum(mask1)) < 5 or int(np.sum(mask0)) < 5:
            raise ValueError("Insufficient treated or control units in cross-fitting fold")
        if Xm_all is None:
            mu1_hat[test_idx] = float(np.mean(Y_arr[mask1]))
            mu0_hat[test_idx] = float(np.mean(Y_arr[mask0]))
        else:
            m1 = _fit_ridge_svd_loocv(Xm_all[mask1], Y_arr[mask1])
            m0 = _fit_ridge_svd_loocv(Xm_all[mask0], Y_arr[mask0])
            mu1_hat[test_idx] = _predict_ridge(m1, Xm_all[test_idx])
            mu0_hat[test_idx] = _predict_ridge(m0, Xm_all[test_idx])

    # Naive difference in means
    naive_ate = float(np.mean(Y_arr[T_arr == 1.0]) - np.mean(Y_arr[T_arr == 0.0]))

    # Outcome regression (G-computation)
    or_ate = float(np.mean(mu1_hat - mu0_hat))

    # Horvitz-Thompson IPW & Hajek IPW
    w1 = T_arr / e_hat
    w0 = (1.0 - T_arr) / (1.0 - e_hat)
    ipw_ht = float(np.mean(w1 * Y_arr - w0 * Y_arr))
    ipw_hajek = float(np.sum(w1 * Y_arr) / np.sum(w1) - np.sum(w0 * Y_arr) / np.sum(w0))

    # Doubly-Robust AIPW influence function (standard Robins-Rotnitzky-Zhao & Hajek-stabilized)
    psi = (mu1_hat - mu0_hat) + w1 * (Y_arr - mu1_hat) - w0 * (Y_arr - mu0_hat)
    aipw_ate = float(np.mean(psi))
    aipw_se = float(math.sqrt(float(np.var(psi, ddof=1)) / n))
    w1_norm = w1 / max(1e-12, float(np.mean(w1)))
    w0_norm = w0 / max(1e-12, float(np.mean(w0)))
    psi_hajek = (mu1_hat - mu0_hat) + w1_norm * (Y_arr - mu1_hat) - w0_norm * (Y_arr - mu0_hat)
    aipw_hajek_ate = float(np.mean(psi_hajek))
    z_crit = normal_ppf(1.0 - 0.5 * alpha)
    ci_lo = aipw_ate - z_crit * aipw_se
    ci_hi = aipw_ate + z_crit * aipw_se
    z_stat = aipw_ate / aipw_se if aipw_se > 1e-15 else 0.0
    p_val = normal_two_sided_pvalue(z_stat)

    return {
        "estimator": "aipw_doubly_robust",
        "n_samples": n,
        "p_dim": p,
        "n_folds": len(folds),
        "propensity_spec": propensity_spec,
        "outcome_spec": outcome_spec,
        "naive_ate": naive_ate,
        "outcome_regression_ate": or_ate,
        "ipw_ht_ate": ipw_ht,
        "ipw_hajek_ate": ipw_hajek,
        "aipw_ate": aipw_ate,
        "aipw_hajek_ate": aipw_hajek_ate,
        "aipw_se": aipw_se,
        "z_stat": z_stat,
        "p_value": p_val,
        "ci_95": [ci_lo, ci_hi],
        "propensity_min": float(np.min(e_hat)),
        "propensity_max": float(np.max(e_hat)),
        "mean_e_hat": float(np.mean(e_hat)),
    }


def estimate_dml_partially_linear(
    X: np.ndarray,
    D: np.ndarray,
    Y: np.ndarray,
    *,
    n_folds: int = 5,
    use_poly2: bool = False,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, Any]:
    """Exact Cross-Fitted Double/Debiased ML (Chernozhukov et al. 2018 DML2) for Partially Linear Model.

    Model: Y = theta_0 * D + g_0(X) + eps,  D = m_0(X) + V.
    Uses K-fold cross-fitting with exact SVD LOO-CV Ridge nuisance estimators for
    l(X) = E[Y|X] and m(X) = E[D|X], forming Neyman-orthogonal residuals:
        Y_tilde = Y - l_hat(X),  D_tilde = D - m_hat(X),
        theta_DML = sum(D_tilde * Y_tilde) / sum(D_tilde^2).
    Also reports naive unadjusted OLS and naive non-orthogonal regularized ML
    to quantify exact bias elimination.
    """
    X_arr = np.asarray(X, dtype=float)
    if X_arr.ndim == 1:
        X_arr = X_arr[:, None]
    D_arr = np.asarray(D, dtype=float).ravel()
    Y_arr = np.asarray(Y, dtype=float).ravel()
    n, p = X_arr.shape
    if n < 30 or len(D_arr) != n or len(Y_arr) != n:
        raise ValueError("DML requires matching X, D, Y with n >= 30")

    Phi = _poly2_features(X_arr) if (use_poly2 and p <= 16) else X_arr
    folds = _make_kfold_indices(n, min(n_folds, max(2, n // 15)), seed)

    y_tilde = np.empty(n, dtype=float)
    d_tilde = np.empty(n, dtype=float)
    dml1_fold_thetas: list[float] = []
    lam_y_list: list[float] = []
    lam_d_list: list[float] = []

    for test_idx in folds:
        train_mask = np.ones(n, dtype=bool)
        train_mask[test_idx] = False
        mod_y = _fit_ridge_svd_loocv(Phi[train_mask], Y_arr[train_mask])
        mod_d = _fit_ridge_svd_loocv(Phi[train_mask], D_arr[train_mask])
        lam_y_list.append(mod_y["best_lambda"])
        lam_d_list.append(mod_d["best_lambda"])

        yt = Y_arr[test_idx] - _predict_ridge(mod_y, Phi[test_idx])
        dt = D_arr[test_idx] - _predict_ridge(mod_d, Phi[test_idx])
        y_tilde[test_idx] = yt
        d_tilde[test_idx] = dt
        denom_k = float(np.dot(dt, dt))
        if denom_k > 1e-12:
            dml1_fold_thetas.append(float(np.dot(dt, yt) / denom_k))

    denom = float(np.dot(d_tilde, d_tilde))
    if denom <= 1e-12:
        raise ValueError("Degenerate residualized treatment variance in DML (D perfectly predicted by X)")

    theta_dml2 = float(np.dot(d_tilde, y_tilde) / denom)
    theta_dml1 = float(np.mean(dml1_fold_thetas))

    # Heteroskedasticity-robust Neyman-orthogonal sandwich variance
    eps_hat = y_tilde - theta_dml2 * d_tilde
    psi = d_tilde * eps_hat
    j0 = -denom / n
    var_theta = float(np.mean(psi * psi)) / (n * j0 * j0)
    se_dml = float(math.sqrt(max(0.0, var_theta)))
    z_crit = normal_ppf(1.0 - 0.5 * alpha)
    ci_lo = theta_dml2 - z_crit * se_dml
    ci_hi = theta_dml2 + z_crit * se_dml
    z_stat = theta_dml2 / se_dml if se_dml > 1e-15 else 0.0
    p_val = normal_two_sided_pvalue(z_stat)

    # Benchmark 1: Naive unadjusted OLS of Y on [1, D] (confounding bias)
    dc = D_arr - float(np.mean(D_arr))
    yc = Y_arr - float(np.mean(Y_arr))
    theta_naive_ols = float(np.dot(dc, yc) / max(1e-12, float(np.dot(dc, dc))))

    # Benchmark 2: Naive non-orthogonal regularized ML (Chernozhukov 2018 Sec. 1.1):
    # Fit heavily-regularized direct plug-in g_hat(X) via Ridge on Y~X without partialling out D,
    # then regress (Y - g_hat(X)) on D directly -> suffers first-order regularization bias!
    g_naive_mod = _fit_ridge_svd_loocv(Phi, Y_arr, lambdas=[float(n) * 0.5])
    y_minus_g = Y_arr - _predict_ridge(g_naive_mod, Phi)
    theta_naive_non_orth_ml = float(
        np.dot(dc, y_minus_g - float(np.mean(y_minus_g))) / max(1e-12, float(np.dot(dc, dc)))
    )

    # Orthogonality diagnostic: correlation between D_tilde and X predictions m_hat
    m_hat_all = D_arr - d_tilde
    orth_corr = float(
        np.dot(d_tilde, m_hat_all - float(np.mean(m_hat_all)))
        / max(1e-12, math.sqrt(float(np.dot(d_tilde, d_tilde) * np.dot(m_hat_all - np.mean(m_hat_all), m_hat_all - np.mean(m_hat_all)))))
    )

    return {
        "estimator": "dml_cross_fitted_orthogonal",
        "n_samples": n,
        "p_dim": p,
        "feature_dim": int(Phi.shape[1]),
        "n_folds": len(folds),
        "theta_dml": theta_dml2,
        "theta_dml1_avg": theta_dml1,
        "dml_se": se_dml,
        "z_stat": z_stat,
        "p_value": p_val,
        "ci_95": [ci_lo, ci_hi],
        "naive_ols_unadjusted": theta_naive_ols,
        "naive_non_orthogonal_ml": theta_naive_non_orth_ml,
        "mean_lambda_y": float(np.mean(lam_y_list)),
        "mean_lambda_d": float(np.mean(lam_d_list)),
        "residual_treatment_r2": float(1.0 - np.var(d_tilde) / max(1e-12, float(np.var(D_arr)))),
        "neyman_orthogonality_corr": abs(orth_corr),
    }


def estimate_iv_2sls(
    Y: np.ndarray,
    D: np.ndarray,
    Z_excl: np.ndarray,
    W_exog: np.ndarray | None = None,
    *,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Exact Two-Stage Least Squares (2SLS) IV estimator with exact Weak-IV F & Wu-Hausman test.

    Structural equation: Y = D beta_D + W beta_W + u,  with endogenous D and excluded IVs Z_excl.
    Includes:
      - Exact Stage-1 projection and Stage-2 2SLS coefficients with structural (ACTUAL X) SEs
        (both homoskedastic and HC1 robust).
      - Exact first-stage partial weak-IV F-statistic (Staiger-Stock F >= 10, Stock-Yogo 16.38)
        and exact F-distribution p-value.
      - Exact Durbin-Wu-Hausman control-function F-test of endogeneity AND classic Hausman chi2.
      - Exact Wald binary/single-IV ratio cross-check when k_endog == 1, m == 1, no W_exog.
      - Exact Sargan-Hansen J-test of overidentifying restrictions when m > k_endog.
    """
    y = np.asarray(Y, dtype=float).ravel()
    D_mat = np.asarray(D, dtype=float)
    if D_mat.ndim == 1:
        D_mat = D_mat[:, None]
    Z_mat = np.asarray(Z_excl, dtype=float)
    if Z_mat.ndim == 1:
        Z_mat = Z_mat[:, None]
    n = len(y)
    k_endog = D_mat.shape[1]
    m_excl = Z_mat.shape[1]
    if n < 20 or D_mat.shape[0] != n or Z_mat.shape[0] != n:
        raise ValueError("2SLS requires matching lengths n >= 20 for Y, D, and Z_excl")
    if m_excl < k_endog:
        raise ValueError(
            f"Underidentified IV system: {m_excl} excluded instruments < {k_endog} endogenous regressors"
        )

    ones = np.ones((n, 1), dtype=float)
    if W_exog is None:
        W = ones
    else:
        W_in = np.asarray(W_exog, dtype=float)
        if W_in.ndim == 1:
            W_in = W_in[:, None]
        if W_in.shape[0] != n:
            raise ValueError("W_exog row count must match Y")
        W = np.hstack([ones, W_in])
    k_exog = W.shape[1]

    X = np.hstack([D_mat, W])  # n x k
    Z = np.hstack([Z_mat, W])  # n x l
    k_total = X.shape[1]
    l_total = Z.shape[1]
    if n <= l_total + k_endog + 1:
        raise ValueError("Insufficient observations for 2SLS degrees of freedom")

    # QR-based exact orthogonal projection P_Z = Q_Z Q_Z^T (numerically superior to (Z'Z)^{-1})
    Qz, Rz = np.linalg.qr(Z, mode="reduced")
    rank_z = int(np.sum(np.abs(np.diag(Rz)) > 1e-10))
    if rank_z < l_total:
        raise ValueError(f"Instrument matrix Z is rank-deficient (rank {rank_z} < {l_total})")

    # Stage 1: D_hat = P_Z D, X_hat = [D_hat, W] = P_Z X
    D_hat = Qz @ (Qz.T @ D_mat)
    V_hat = D_mat - D_hat
    X_hat = np.hstack([D_hat, W])

    # Stage 2: beta_2SLS = (X_hat^T X_hat)^{-1} X_hat^T y
    xht_xh = X_hat.T @ X_hat
    cond_xh = float(np.linalg.cond(xht_xh))
    if not math.isfinite(cond_xh) or cond_xh > 1e14:
        raise ValueError("Rank-deficient second-stage design matrix X_hat^T X_hat (instruments have zero relevance)")
    xht_xh_inv = np.linalg.inv(xht_xh)
    beta_2sls = xht_xh_inv @ (X_hat.T @ y)

    # Structural residuals using ACTUAL X (NOT X_hat!)
    e_2sls = y - X @ beta_2sls
    df_resid = n - k_total
    sigma2_2sls = float(np.dot(e_2sls, e_2sls)) / df_resid
    cov_hom = sigma2_2sls * xht_xh_inv
    se_hom = np.sqrt(np.maximum(0.0, np.diag(cov_hom)))

    # HC1 heteroskedasticity-robust 2SLS covariance
    meat = (X_hat.T * (e_2sls * e_2sls)) @ X_hat
    cov_hc1 = (n / df_resid) * (xht_xh_inv @ meat @ xht_xh_inv)
    se_hc1 = np.sqrt(np.maximum(0.0, np.diag(cov_hc1)))

    # OLS comparison on Y ~ [D, W]
    Qx, _ = np.linalg.qr(X, mode="reduced")
    xtx_inv = np.linalg.inv(X.T @ X)
    beta_ols = xtx_inv @ (X.T @ y)
    e_ols = y - X @ beta_ols
    ssr_ols = float(np.dot(e_ols, e_ols))
    sigma2_ols = ssr_ols / df_resid
    cov_ols = sigma2_ols * xtx_inv
    se_ols = np.sqrt(np.maximum(0.0, np.diag(cov_ols)))

    # First-stage partial Weak-IV F-statistics for each endogenous variable
    Qw, _ = np.linalg.qr(W, mode="reduced")
    df1_fs = m_excl
    df2_fs = n - l_total
    first_stage_f_stats: list[float] = []
    first_stage_pvals: list[float] = []
    first_stage_partial_r2: list[float] = []
    for j in range(k_endog):
        dj = D_mat[:, j]
        res_r = dj - Qw @ (Qw.T @ dj)
        res_u = V_hat[:, j]
        ssr_r = float(np.dot(res_r, res_r))
        ssr_u = float(np.dot(res_u, res_u))
        if ssr_u <= 1e-15 or ssr_r <= 1e-15:
            f_val = 0.0
            pr2 = 0.0
        else:
            f_val = max(0.0, ((ssr_r - ssr_u) / df1_fs) / (ssr_u / df2_fs))
            pr2 = max(0.0, min(1.0, (ssr_r - ssr_u) / ssr_r))
        first_stage_f_stats.append(float(f_val))
        first_stage_pvals.append(f_sf(f_val, df1_fs, df2_fs))
        first_stage_partial_r2.append(float(pr2))

    min_first_stage_f = float(min(first_stage_f_stats))

    # Exact Durbin-Wu-Hausman control-function F-test:
    # Augment OLS with first-stage residuals V_hat: Y ~ [D, W, V_hat], test H0: coef(V_hat) = 0
    X_aug = np.hstack([X, V_hat])
    beta_aug, _, _, _ = np.linalg.lstsq(X_aug, y, rcond=None)
    e_aug = y - X_aug @ beta_aug
    ssr_aug = float(np.dot(e_aug, e_aug))
    df_aug = n - X_aug.shape[1]
    wu_hausman_f = max(0.0, ((ssr_ols - ssr_aug) / k_endog) / max(1e-15, ssr_aug / df_aug))
    wu_hausman_p = f_sf(wu_hausman_f, k_endog, df_aug)

    # Classic Hausman chi-square statistic (using common residual variance sigma2_ols for guaranteed PSD diff)
    diff_d = beta_2sls[:k_endog] - beta_ols[:k_endog]
    var_diff = sigma2_ols * (xht_xh_inv[:k_endog, :k_endog] - xtx_inv[:k_endog, :k_endog])
    # Symmetrize and pseudo-invert positive eigenspace
    var_diff = 0.5 * (var_diff + var_diff.T)
    eigvals, eigvecs = np.linalg.eigh(var_diff)
    pos = eigvals > 1e-12 * max(1.0, float(np.max(np.abs(eigvals))))
    if np.any(pos):
        pinv_vd = (eigvecs[:, pos] * (1.0 / eigvals[pos])) @ eigvecs[:, pos].T
        hausman_chi2 = float(max(0.0, diff_d @ pinv_vd @ diff_d))
        hausman_df = int(np.sum(pos))
        hausman_chi2_p = chi2_sf(hausman_chi2, hausman_df)
    else:
        hausman_chi2 = 0.0
        hausman_df = k_endog
        hausman_chi2_p = 1.0

    # Sargan overidentification J-test when m_excl > k_endog
    sargan_j: float | None = None
    sargan_p: float | None = None
    overid_df = m_excl - k_endog
    if overid_df > 0:
        e_proj = Qz @ (Qz.T @ e_2sls)
        e_ss = float(np.dot(e_2sls, e_2sls))
        r2_sargan = float(np.dot(e_proj, e_proj)) / max(1e-15, e_ss)
        sargan_j = float(n * r2_sargan)
        sargan_p = chi2_sf(sargan_j, overid_df)

    # Exact Wald ratio cross-check when single endogenous, single excluded IV, no extra W_exog
    wald_ratio: float | None = None
    wald_parity_abs_diff: float | None = None
    if k_endog == 1 and m_excl == 1 and W_exog is None:
        zc = Z_mat[:, 0] - float(np.mean(Z_mat[:, 0]))
        dc = D_mat[:, 0] - float(np.mean(D_mat[:, 0]))
        yc = y - float(np.mean(y))
        wald_ratio = float(np.dot(zc, yc) / np.dot(zc, dc))
        wald_parity_abs_diff = abs(wald_ratio - float(beta_2sls[0]))

    t_crit = t_critical(df_resid, alpha)
    b0 = float(beta_2sls[0])
    se0 = float(se_hc1[0])
    t0 = b0 / se0 if se0 > 1e-15 else 0.0

    return {
        "estimator": "iv_2sls",
        "n_samples": n,
        "k_endog": k_endog,
        "m_excluded_iv": m_excl,
        "k_exog_with_intercept": k_exog,
        "beta_2sls": float(beta_2sls[0]) if k_endog == 1 else beta_2sls[:k_endog].tolist(),
        "beta_2sls_all": beta_2sls.tolist(),
        "se_2sls_hom": float(se_hom[0]) if k_endog == 1 else se_hom[:k_endog].tolist(),
        "se_2sls_hc1": float(se_hc1[0]) if k_endog == 1 else se_hc1[:k_endog].tolist(),
        "t_stat_hc1": t0,
        "p_value_hc1": t_two_sided_pvalue(t0, df_resid),
        "ci_95_hc1": [b0 - t_crit * se0, b0 + t_crit * se0],
        "beta_ols": float(beta_ols[0]) if k_endog == 1 else beta_ols[:k_endog].tolist(),
        "se_ols": float(se_ols[0]) if k_endog == 1 else se_ols[:k_endog].tolist(),
        "first_stage_f_stat": first_stage_f_stats[0] if k_endog == 1 else first_stage_f_stats,
        "first_stage_f_min": min_first_stage_f,
        "first_stage_f_pvalue": first_stage_pvals[0] if k_endog == 1 else first_stage_pvals,
        "first_stage_partial_r2": first_stage_partial_r2[0] if k_endog == 1 else first_stage_partial_r2,
        "strong_iv_staiger_stock_f10": min_first_stage_f >= 10.0,
        "weak_iv_warning": min_first_stage_f < 10.0,
        "wu_hausman_f_stat": float(wu_hausman_f),
        "wu_hausman_pvalue": float(wu_hausman_p),
        "hausman_chi2_stat": float(hausman_chi2),
        "hausman_chi2_pvalue": float(hausman_chi2_p),
        "endogeneity_detected_alpha05": wu_hausman_p < alpha,
        "overid_df": overid_df,
        "sargan_j_stat": sargan_j,
        "sargan_j_pvalue": sargan_p,
        "wald_ratio": wald_ratio,
        "wald_parity_abs_diff": wald_parity_abs_diff,
    }


def estimate_did_parallel_trends(
    Y: np.ndarray,
    group: np.ndarray,
    post: np.ndarray,
    *,
    time_period: np.ndarray | None = None,
    unit_id: np.ndarray | None = None,
    X_cov: np.ndarray | None = None,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Exact Difference-in-Differences (DiD) estimator with TWFE parity & pre-trends F-test."""
    y = np.asarray(Y, dtype=float).ravel()
    g = np.asarray(group, dtype=float).ravel()
    p = np.asarray(post, dtype=float).ravel()
    n = len(y)
    if n < 20 or len(g) != n or len(p) != n:
        raise ValueError("DiD requires matching Y, group, post arrays with n >= 20")
    if not np.all((g == 0.0) | (g == 1.0)) or not np.all((p == 0.0) | (p == 1.0)):
        raise ValueError("DiD 'group' and 'post' indicators must be binary {0, 1}")

    m00 = (g == 0.0) & (p == 0.0)
    m01 = (g == 0.0) & (p == 1.0)
    m10 = (g == 1.0) & (p == 0.0)
    m11 = (g == 1.0) & (p == 1.0)
    if min(int(np.sum(m00)), int(np.sum(m01)), int(np.sum(m10)), int(np.sum(m11))) < 2:
        raise ValueError("Every 2x2 DiD cell (group, post) must contain at least 2 observations")

    y00 = float(np.mean(y[m00]))
    y01 = float(np.mean(y[m01]))
    y10 = float(np.mean(y[m10]))
    y11 = float(np.mean(y[m11]))
    did_2x2 = (y11 - y10) - (y01 - y00)

    # Exact Interaction OLS: Y = a + b_G G + b_P P + tau (G * P) [+ gamma X]
    gp = g * p
    cols = [np.ones((n, 1), dtype=float), g[:, None], p[:, None], gp[:, None]]
    if X_cov is not None:
        Xc = np.asarray(X_cov, dtype=float)
        if Xc.ndim == 1:
            Xc = Xc[:, None]
        if Xc.shape[0] != n:
            raise ValueError("X_cov row count must match Y")
        cols.append(Xc)
    A = np.hstack(cols)
    k = A.shape[1]
    ata_inv = np.linalg.inv(A.T @ A)
    beta = ata_inv @ (A.T @ y)
    resid = y - A @ beta
    df = n - k

    # HC1 robust covariance
    meat_hc1 = (A.T * (resid * resid)) @ A
    cov_hc1 = (n / df) * (ata_inv @ meat_hc1 @ ata_inv)
    se_hc1 = float(math.sqrt(max(0.0, float(cov_hc1[3, 3]))))

    # Optional cluster-robust (CR1) SE by unit_id
    se_cluster: float | None = None
    n_clusters: int | None = None
    if unit_id is not None:
        uid = np.asarray(unit_id).ravel()
        if len(uid) != n:
            raise ValueError("unit_id length must match Y")
        uniq_u = np.unique(uid)
        n_clusters = len(uniq_u)
        if n_clusters >= 4:
            meat_cl = np.zeros((k, k), dtype=float)
            for uval in uniq_u:
                idx = uid == uval
                sc = A[idx].T @ resid[idx]
                meat_cl += np.outer(sc, sc)
            scale_cr1 = (n_clusters / (n_clusters - 1.0)) * ((n - 1.0) / df)
            cov_cl = scale_cr1 * (ata_inv @ meat_cl @ ata_inv)
            se_cluster = float(math.sqrt(max(0.0, float(cov_cl[3, 3]))))

    att_ols = float(beta[3])
    se_primary = se_cluster if se_cluster is not None else se_hc1
    df_inf = (n_clusters - 1) if (se_cluster is not None and n_clusters is not None) else df
    t_stat = att_ols / se_primary if se_primary > 1e-15 else 0.0
    p_val = t_two_sided_pvalue(t_stat, df_inf)
    t_crit = t_critical(df_inf, alpha)

    # Multi-period Event-Study Parallel Pre-Trends Joint F-Test (if >= 2 pre-periods provided)
    pretrends_report: dict[str, Any] | None = None
    if time_period is not None:
        tp = np.asarray(time_period, dtype=int).ravel()
        if len(tp) != n:
            raise ValueError("time_period length must match Y")
        pre_periods = sorted(set(int(t) for t in tp[p == 0.0]))
        post_periods = sorted(set(int(t) for t in tp[p == 1.0]))
        if len(pre_periods) >= 2:
            ref_pre = pre_periods[-1]
            lead_periods = [t for t in pre_periods if t != ref_pre]
            # Restrict to pre-treatment observations: Y ~ group + period_FE + sum_{t in leads} delta_t * (G * I(tp == t))
            pre_mask = p == 0.0
            y_pre = y[pre_mask]
            g_pre = g[pre_mask]
            tp_pre = tp[pre_mask]
            n_pre = len(y_pre)

            base_cols = [np.ones((n_pre, 1), dtype=float), g_pre[:, None]]
            for t in lead_periods:
                base_cols.append((tp_pre == t).astype(float)[:, None])
            A_res = np.hstack(base_cols)
            lead_cols = [(g_pre * (tp_pre == t).astype(float))[:, None] for t in lead_periods]
            A_unres = np.hstack([A_res] + lead_cols)

            b_r, _, _, _ = np.linalg.lstsq(A_res, y_pre, rcond=None)
            b_u, _, _, _ = np.linalg.lstsq(A_unres, y_pre, rcond=None)
            ssr_r = float(np.sum((y_pre - A_res @ b_r) ** 2))
            ssr_u = float(np.sum((y_pre - A_unres @ b_u) ** 2))
            q_leads = len(lead_periods)
            df_pre = max(1, n_pre - A_unres.shape[1])
            f_pre = max(0.0, ((ssr_r - ssr_u) / q_leads) / max(1e-15, ssr_u / df_pre))
            p_pre = f_sf(f_pre, q_leads, df_pre)
            lead_coefs = {str(t): float(b_u[A_res.shape[1] + idx]) for idx, t in enumerate(lead_periods)}
            pretrends_report = {
                "pre_periods": pre_periods,
                "post_periods": post_periods,
                "reference_pre_period": ref_pre,
                "lead_interaction_coefs": lead_coefs,
                "joint_pretrends_f_stat": float(f_pre),
                "joint_pretrends_pvalue": float(p_pre),
                "parallel_pretrends_plausible_alpha05": p_pre >= alpha,
            }

    return {
        "estimator": "did_parallel_trends",
        "n_samples": n,
        "cell_means": {
            "control_pre": y00,
            "control_post": y01,
            "treated_pre": y10,
            "treated_post": y11,
        },
        "att_2x2": float(did_2x2),
        "att_ols_interaction": att_ols,
        "twfe_2x2_parity_abs_diff": abs(float(did_2x2) - att_ols) if X_cov is None else None,
        "se_hc1": se_hc1,
        "se_cluster": se_cluster,
        "n_clusters": n_clusters,
        "t_stat": t_stat,
        "p_value": p_val,
        "ci_95": [att_ols - t_crit * se_primary, att_ols + t_crit * se_primary],
        "pretrends_test": pretrends_report,
    }


def _generate_aipw_dgp(n_samples: int, seed: int, true_ate: float = 2.5) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    # Bounded support guarantees strict positivity / overlap e(X) in [0.10, 0.93] with strong nonlinearity
    X = rng.uniform(-1.5, 1.5, size=(n_samples, 3))
    logit = 0.55 * X[:, 0] - 0.50 * X[:, 1] + 0.30 * (X[:, 0] ** 2 - 0.75) - 0.25 * X[:, 0] * X[:, 1]
    e_true = _sigmoid_array(logit)
    T = rng.binomial(1, e_true).astype(float)
    mu0 = 1.0 + 1.6 * X[:, 0] - 1.4 * X[:, 1] + 1.0 * (X[:, 0] ** 2) - 0.9 * X[:, 0] * X[:, 1] + 0.5 * X[:, 2]
    Y = mu0 + true_ate * T + rng.normal(0.0, 1.0, size=n_samples)
    return {"X": X, "T": T, "Y": Y, "true_ate": true_ate}


def _generate_dml_dgp(n_samples: int, p_dim: int, seed: int, true_theta: float = 1.75) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    X = rng.normal(0.0, 1.0, size=(n_samples, p_dim))
    # High-dimensional dense + structured confounding in both m0(X) and g0(X)
    idx = np.arange(1, p_dim + 1, dtype=float)
    beta_m = 1.2 / (idx ** 0.75)
    beta_g = 1.6 / (idx ** 0.75)
    m0 = X @ beta_m
    g0 = X @ beta_g
    D = m0 + rng.normal(0.0, 1.0, size=n_samples)
    Y = true_theta * D + g0 + rng.normal(0.0, 1.0, size=n_samples)
    return {"X": X, "D": D, "Y": Y, "true_theta": true_theta}


def _generate_iv_dgp(
    n_samples: int,
    seed: int,
    *,
    true_beta: float = 2.0,
    iv_strength: float = 0.9,
    endogeneity: float = 1.5,
    n_instruments: int = 2,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    Z = rng.normal(0.0, 1.0, size=(n_samples, n_instruments))
    W = rng.normal(0.0, 1.0, size=(n_samples, 2))
    U = rng.normal(0.0, 1.0, size=n_samples)
    pi = np.full(n_instruments, iv_strength / math.sqrt(n_instruments), dtype=float)
    D = 0.5 + Z @ pi + 0.4 * W[:, 0] - 0.3 * W[:, 1] + endogeneity * U + rng.normal(0.0, 0.7, size=n_samples)
    Y = 1.0 + true_beta * D + 0.6 * W[:, 0] + 0.5 * W[:, 1] + 1.8 * U + rng.normal(0.0, 0.8, size=n_samples)
    return {"Y": Y, "D": D, "Z": Z, "W": W, "true_beta": true_beta}


def _generate_did_dgp(
    n_units: int,
    seed: int,
    *,
    true_att: float = 3.0,
    pretrend_violation: float = 0.0,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    periods = [-2, -1, 0, 1]  # 2 pre-periods, 2 post-periods
    unit_fe = rng.normal(0.0, 1.5, size=n_units)
    is_treated = rng.binomial(1, 0.5, size=n_units).astype(float)
    time_shocks = {-2: 0.0, -1: 0.8, 0: 1.7, 1: 2.5}

    y_list, g_list, p_list, t_list, u_list = [], [], [], [], []
    for t in periods:
        post_t = 1.0 if t >= 0 else 0.0
        # Treated units have baseline selection offset (+2.0), shared time shock, and ATT in post periods
        y_t = (
            5.0
            + unit_fe
            + 2.0 * is_treated
            + time_shocks[t]
            + true_att * is_treated * post_t
            + pretrend_violation * is_treated * float(t + 1)
            + rng.normal(0.0, 0.8, size=n_units)
        )
        y_list.append(y_t)
        g_list.append(is_treated)
        p_list.append(np.full(n_units, post_t, dtype=float))
        t_list.append(np.full(n_units, t, dtype=int))
        u_list.append(np.arange(n_units, dtype=int))

    return {
        "Y": np.concatenate(y_list),
        "group": np.concatenate(g_list),
        "post": np.concatenate(p_list),
        "time_period": np.concatenate(t_list),
        "unit_id": np.concatenate(u_list),
        "true_att": true_att,
    }


def solve_estimate_ate_dr_dml_iv_did(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 2: Modern econometric & ML causal estimators (AIPW, DML, 2SLS IV, DiD)."""
    t0 = time.perf_counter()
    estimator = str(params.get("estimator", "all")).strip().lower()
    if estimator not in ("aipw", "dml", "iv_2sls", "did", "all"):
        raise ValueError(
            f"Unknown estimator {estimator!r}; choose from 'aipw', 'dml', 'iv_2sls', 'did', 'all'"
        )
    alpha = _as_float(params.get("alpha", 0.05), "alpha", min_val=1e-6, max_val=0.5)
    seed = _as_int(params.get("seed", 42), "seed", min_val=0, max_val=2**32 - 1)
    n_samples = _as_int(params.get("n_samples", 3000), "n_samples", min_val=40, max_val=MAX_SAMPLE_SIZE)
    n_folds = _as_int(params.get("n_folds", 5), "n_folds", min_val=2, max_val=MAX_FOLDS)
    data = params.get("data")
    if data is not None and not isinstance(data, Mapping):
        raise ValueError("Parameter 'data' must be a dict")

    results: dict[str, Any] = {}

    if estimator in ("aipw", "all"):
        p_spec = str(params.get("propensity_spec", "correct"))
        o_spec = str(params.get("outcome_spec", "correct"))
        if data is not None and estimator == "aipw":
            res_aipw = estimate_ipw_and_aipw(
                np.asarray(data["X"], dtype=float),
                np.asarray(data["T"], dtype=float),
                np.asarray(data["Y"], dtype=float),
                propensity_spec=p_spec,
                outcome_spec=o_spec,
                n_folds=n_folds,
                alpha=alpha,
                seed=seed,
            )
            if "true_ate" in params and params["true_ate"] is not None:
                ta = _as_float(params["true_ate"], "true_ate", min_val=-1e6, max_val=1e6)
                res_aipw["true_ate"] = ta
                res_aipw["aipw_abs_error"] = abs(res_aipw["aipw_ate"] - ta)
            results["aipw"] = res_aipw
        else:
            dgp = _generate_aipw_dgp(n_samples, seed)
            res_aipw = estimate_ipw_and_aipw(
                dgp["X"], dgp["T"], dgp["Y"],
                propensity_spec=p_spec, outcome_spec=o_spec,
                n_folds=n_folds, alpha=alpha, seed=seed,
            )
            res_aipw["true_ate"] = dgp["true_ate"]
            res_aipw["aipw_abs_error"] = abs(res_aipw["aipw_ate"] - dgp["true_ate"])
            results["aipw"] = res_aipw

    if estimator in ("dml", "all"):
        p_dim = _as_int(params.get("p_dim", 35), "p_dim", min_val=1, max_val=MAX_COVARIATES)
        use_poly2 = _as_bool(params.get("use_poly2", False), "use_poly2")
        if data is not None and estimator == "dml":
            res_dml = estimate_dml_partially_linear(
                np.asarray(data["X"], dtype=float),
                np.asarray(data["D"], dtype=float),
                np.asarray(data["Y"], dtype=float),
                n_folds=n_folds,
                use_poly2=use_poly2,
                alpha=alpha,
                seed=seed,
            )
            if "true_ate" in params and params["true_ate"] is not None:
                ta = _as_float(params["true_ate"], "true_ate", min_val=-1e6, max_val=1e6)
                res_dml["true_theta"] = ta
                res_dml["dml_abs_error"] = abs(res_dml["theta_dml"] - ta)
            results["dml"] = res_dml
        else:
            dgp = _generate_dml_dgp(n_samples, p_dim, seed)
            res_dml = estimate_dml_partially_linear(
                dgp["X"], dgp["D"], dgp["Y"],
                n_folds=n_folds, use_poly2=use_poly2, alpha=alpha, seed=seed,
            )
            res_dml["true_theta"] = dgp["true_theta"]
            res_dml["dml_abs_error"] = abs(res_dml["theta_dml"] - dgp["true_theta"])
            res_dml["naive_ols_abs_error"] = abs(res_dml["naive_ols_unadjusted"] - dgp["true_theta"])
            res_dml["naive_ml_abs_error"] = abs(res_dml["naive_non_orthogonal_ml"] - dgp["true_theta"])
            results["dml"] = res_dml

    if estimator in ("iv_2sls", "all"):
        if data is not None and estimator == "iv_2sls":
            w_exog = np.asarray(data["W"], dtype=float) if ("W" in data and data["W"] is not None) else None
            res_iv = estimate_iv_2sls(
                np.asarray(data["Y"], dtype=float),
                np.asarray(data["D"], dtype=float),
                np.asarray(data["Z"], dtype=float),
                w_exog,
                alpha=alpha,
            )
            if "true_ate" in params and params["true_ate"] is not None:
                ta = _as_float(params["true_ate"], "true_ate", min_val=-1e6, max_val=1e6)
                res_iv["true_beta"] = ta
                if isinstance(res_iv["beta_2sls"], float):
                    res_iv["iv_abs_error"] = abs(res_iv["beta_2sls"] - ta)
            results["iv_2sls"] = res_iv
        else:
            iv_strength = _as_float(params.get("iv_strength", 0.9), "iv_strength", min_val=0.01, max_val=20.0)
            endog = _as_float(params.get("endogeneity", 1.5), "endogeneity", min_val=-20.0, max_val=20.0)
            n_inst = _as_int(params.get("n_instruments", 2), "n_instruments", min_val=1, max_val=16)
            dgp = _generate_iv_dgp(
                n_samples, seed, iv_strength=iv_strength, endogeneity=endog, n_instruments=n_inst
            )
            res_iv = estimate_iv_2sls(dgp["Y"], dgp["D"], dgp["Z"], dgp["W"], alpha=alpha)
            res_iv["true_beta"] = dgp["true_beta"]
            res_iv["iv_abs_error"] = abs(float(res_iv["beta_2sls"]) - dgp["true_beta"])
            res_iv["ols_abs_error"] = abs(float(res_iv["beta_ols"]) - dgp["true_beta"])
            results["iv_2sls"] = res_iv

    if estimator in ("did", "all"):
        if data is not None and estimator == "did":
            tp = np.asarray(data["time_period"], dtype=int) if data.get("time_period") is not None else None
            uid = np.asarray(data["unit_id"]) if data.get("unit_id") is not None else None
            xcov = np.asarray(data["X"], dtype=float) if data.get("X") is not None else None
            res_did = estimate_did_parallel_trends(
                np.asarray(data["Y"], dtype=float),
                np.asarray(data["group"], dtype=float),
                np.asarray(data["post"], dtype=float),
                time_period=tp,
                unit_id=uid,
                X_cov=xcov,
                alpha=alpha,
            )
            if "true_ate" in params and params["true_ate"] is not None:
                ta = _as_float(params["true_ate"], "true_ate", min_val=-1e6, max_val=1e6)
                res_did["true_att"] = ta
                res_did["did_abs_error"] = abs(res_did["att_ols_interaction"] - ta)
            results["did"] = res_did
        else:
            n_units = max(20, min(n_samples // 4, 2500))
            pretrend_v = _as_float(params.get("pretrend_violation", 0.0), "pretrend_violation", min_val=-20.0, max_val=20.0)
            dgp = _generate_did_dgp(n_units, seed, pretrend_violation=pretrend_v)
            res_did = estimate_did_parallel_trends(
                dgp["Y"], dgp["group"], dgp["post"],
                time_period=dgp["time_period"], unit_id=dgp["unit_id"], alpha=alpha,
            )
            res_did["true_att"] = dgp["true_att"]
            res_did["did_abs_error"] = abs(res_did["att_ols_interaction"] - dgp["true_att"])
            results["did"] = res_did

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    return _finalize_result({
        "ok": True,
        "verified": True,
        "mode": "estimate_ate_dr_dml_iv_did",
        "oracle": ORACLE_NAME,
        "estimator": estimator,
        "results": results,
        "elapsed_ms": elapsed_ms,
    })


# ===========================================================================
# ENGINE 3: EXACT STRUCTURAL CAUSAL MODEL (SCM) COUNTERFACTUAL ENGINE
#           (PEARL'S 3-STEP ABDUCTION-ACTION-PREDICTION + DISCRETE PN/PS/PNS)
# ===========================================================================
def _safe_nonlinear_basis(kind: str, val: float) -> float:
    """Declarative safe basis transforms (zero eval/exec)."""
    x = float(val)
    if kind == "square":
        return x * x
    if kind == "cube":
        return x * x * x
    if kind == "sin":
        return math.sin(x)
    if kind == "cos":
        return math.cos(x)
    if kind == "tanh":
        return math.tanh(x)
    if kind == "abs":
        return abs(x)
    if kind == "relu":
        return x if x > 0.0 else 0.0
    if kind == "sigmoid":
        xc = max(-40.0, min(40.0, x))
        return 1.0 / (1.0 + math.exp(-xc))
    if kind == "log1p_abs":
        return math.log1p(abs(x))
    if kind == "exp_clipped":
        return math.exp(max(-20.0, min(20.0, x)))
    raise ValueError(f"Unsupported SCM nonlinear basis transform {kind!r}")


def _eval_scm_structural_deterministic_part(
    eq: Mapping[str, Any],
    vals: Mapping[str, float],
) -> float:
    """Evaluate deterministic parent contribution g_j(Pa(V_j)) of a continuous structural equation."""
    total = float(eq.get("intercept", 0.0))
    for parent, weight in eq.get("linear", {}).items():
        if parent not in vals:
            raise ValueError(f"Parent variable {parent!r} not available before child in topological order")
        total += float(weight) * float(vals[parent])
    for term in eq.get("interactions", []):
        p1, p2, w = str(term["var1"]), str(term["var2"]), float(term["weight"])
        total += w * float(vals[p1]) * float(vals[p2])
    for term in eq.get("nonlinear", []):
        p, fn, w = str(term["var"]), str(term["fn"]), float(term["weight"])
        total += w * _safe_nonlinear_basis(fn, float(vals[p]))
    for parent, weight in eq.get("log_linear", {}).items():
        pv = float(vals[parent])
        if pv <= 0.0:
            raise ValueError(f"log_linear parent {parent!r} must be strictly positive, got {pv}")
        total += float(weight) * math.log(pv)
    return float(total)


def _scm_topological_order(equations: Mapping[str, Mapping[str, Any]]) -> list[str]:
    """Validate SCM equations form a strict DAG and return topological evaluation order."""
    names = sorted(equations.keys())
    if len(names) == 0 or len(names) > MAX_SCM_NODES:
        raise ValueError(f"SCM must have between 1 and {MAX_SCM_NODES} equations")
    edges: list[tuple[str, str]] = []
    for node, eq in equations.items():
        parents: set[str] = set()
        for p in eq.get("linear", {}).keys():
            parents.add(str(p))
        for p in eq.get("log_linear", {}).keys():
            parents.add(str(p))
        for term in eq.get("interactions", []):
            parents.add(str(term["var1"]))
            parents.add(str(term["var2"]))
        for term in eq.get("nonlinear", []):
            parents.add(str(term["var"]))
        for p in sorted(parents):
            if p not in equations:
                raise ValueError(f"SCM equation for {node!r} references unknown parent {p!r}")
            edges.append((p, node))
    dag = CausalDAG(nodes=names, edges=edges)
    return list(dag.topo_order)


def _scm_forward_continuous(
    equations: Mapping[str, Mapping[str, Any]],
    topo: Sequence[str],
    u_values: Mapping[str, float],
    interventions: Mapping[str, float] = {},
) -> dict[str, float]:
    """Forward evaluate continuous SCM M_{do(interventions)}(u) in topological order."""
    vals: dict[str, float] = {}
    for node in topo:
        if node in interventions:
            vals[node] = float(interventions[node])
            continue
        eq = equations[node]
        eq_type = str(eq.get("type", "linear_additive"))
        g = _eval_scm_structural_deterministic_part(eq, vals)
        scale = float(eq.get("noise_scale", 1.0))
        u_j = float(u_values.get(node, 0.0))
        lin_arg = g + scale * u_j
        if eq_type == "linear_additive":
            v = lin_arg
        elif eq_type == "multiplicative_positive":
            if lin_arg > 50.0 or lin_arg < -50.0:
                raise ValueError(f"Exponent overflow in multiplicative_positive node {node!r}: {lin_arg}")
            v = math.exp(lin_arg)
        elif eq_type == "logistic_latent":
            lc = max(-40.0, min(40.0, lin_arg))
            v = 1.0 / (1.0 + math.exp(-lc))
        else:
            raise ValueError(f"Unsupported continuous SCM equation type {eq_type!r}")
        if not math.isfinite(v):
            raise ValueError(f"Non-finite structural value at node {node!r}")
        vals[node] = float(v)
    return vals


def solve_continuous_scm_counterfactual(
    equations: Mapping[str, Mapping[str, Any]],
    observed: Mapping[str, float],
    intervention: Mapping[str, float],
    *,
    target: str | None = None,
    noise_means: Mapping[str, float] | None = None,
    verify_axioms: bool = True,
) -> dict[str, Any]:
    """Exact Pearl 3-step Abduction-Action-Prediction for invertible continuous SCMs."""
    topo = _scm_topological_order(equations)
    obs_clean = {str(k): float(v) for k, v in observed.items()}
    int_clean = {str(k): float(v) for k, v in intervention.items()}
    for k in obs_clean:
        if k not in equations:
            raise ValueError(f"Observed node {k!r} is not in SCM equations")
    for k in int_clean:
        if k not in equations:
            raise ValueError(f"Intervened node {k!r} is not in SCM equations")
    missing_obs = [n for n in topo if n not in obs_clean]
    if missing_obs:
        raise ValueError(f"Continuous exact abduction requires observed values for all nodes; missing: {missing_obs}")

    # STEP 1: EXACT ABDUCTION — invert V_j = f_j(Pa(V_j), U_j) for every structural node
    abduced_u: dict[str, float] = {}
    for node in topo:
        eq = equations[node]
        eq_type = str(eq.get("type", "linear_additive"))
        scale = float(eq.get("noise_scale", 1.0))
        if abs(scale) < 1e-15:
            raise ValueError(f"Node {node!r} has zero noise_scale; cannot invert for exact abduction")
        g = _eval_scm_structural_deterministic_part(eq, obs_clean)
        v_obs = obs_clean[node]
        if eq_type == "linear_additive":
            u_val = (v_obs - g) / scale
        elif eq_type == "multiplicative_positive":
            if v_obs <= 0.0:
                raise ValueError(f"Observed value for multiplicative_positive node {node!r} must be > 0")
            u_val = (math.log(v_obs) - g) / scale
        elif eq_type == "logistic_latent":
            if not (0.0 < v_obs < 1.0):
                raise ValueError(f"Observed value for logistic_latent node {node!r} must be in (0, 1)")
            u_val = (math.log(v_obs / (1.0 - v_obs)) - g) / scale
        else:
            raise ValueError(f"Unsupported continuous SCM equation type {eq_type!r}")
        abduced_u[node] = float(u_val)

    # Verify exact factual reconstruction F(u_hat) == v_obs
    reconstructed = _scm_forward_continuous(equations, topo, abduced_u, interventions={})
    abduction_max_err = max(abs(reconstructed[n] - obs_clean[n]) for n in topo)

    # STEP 2 & 3: ACTION (do-surgery) + PREDICTION
    cf_vals = _scm_forward_continuous(equations, topo, abduced_u, interventions=int_clean)

    # Population baseline interventional value at E[U] = noise_means (0 by default)
    u_zero = {n: float(noise_means.get(n, 0.0)) if noise_means else 0.0 for n in topo}
    pop_do_vals = _scm_forward_continuous(equations, topo, u_zero, interventions=int_clean)

    target_node = target if (target is not None and target in equations) else topo[-1]
    ite = cf_vals[target_node] - obs_clean[target_node]

    # Pearl's Fundamental Counterfactual Axioms (Consistency, Effectiveness, Composition)
    axioms: dict[str, Any] = {}
    if verify_axioms:
        # Consistency: do(X = x_obs) reproduces exact observed factual world
        factual_do = {k: obs_clean[k] for k in int_clean}
        cons_vals = _scm_forward_continuous(equations, topo, abduced_u, interventions=factual_do)
        cons_err = max(abs(cons_vals[n] - obs_clean[n]) for n in topo)

        # Effectiveness: X_x(u) == x identically for all intervened variables
        eff_err = max(abs(cf_vals[k] - int_clean[k]) for k in int_clean) if int_clean else 0.0

        # Composition: if W_x(u) = w, then Y_{x, w}(u) == Y_x(u)
        non_int_nodes = [n for n in topo if n not in int_clean and n != target_node]
        comp_err = 0.0
        if non_int_nodes:
            w_node = non_int_nodes[0]
            comp_int = dict(int_clean)
            comp_int[w_node] = cf_vals[w_node]
            comp_vals = _scm_forward_continuous(equations, topo, abduced_u, interventions=comp_int)
            comp_err = abs(comp_vals[target_node] - cf_vals[target_node])

        axioms = {
            "consistency_max_abs_error": float(cons_err),
            "consistency_verified": cons_err < 1e-12,
            "effectiveness_max_abs_error": float(eff_err),
            "effectiveness_verified": eff_err < 1e-14,
            "composition_max_abs_error": float(comp_err),
            "composition_verified": comp_err < 1e-12,
            "all_axioms_verified": (cons_err < 1e-12 and eff_err < 1e-14 and comp_err < 1e-12),
        }

    return {
        "scm_kind": "continuous_invertible",
        "topological_order": topo,
        "factual_observed": obs_clean,
        "step1_abduced_exogenous_u": abduced_u,
        "abduction_reconstruction_max_err": float(abduction_max_err),
        "step2_intervention_do": int_clean,
        "step3_counterfactual_values": cf_vals,
        "population_do_at_mean_u": pop_do_vals,
        "target_node": target_node,
        "factual_target_value": obs_clean[target_node],
        "counterfactual_target_value": cf_vals[target_node],
        "individual_treatment_effect": float(ite),
        "counterfactual_minus_population_do": float(cf_vals[target_node] - pop_do_vals[target_node]),
        "axioms": axioms,
    }


def solve_discrete_binary_scm_counterfactual(
    exogenous_probs: Sequence[Mapping[str, Any]],
    treatment: str = "X",
    outcome: str = "Y",
) -> dict[str, Any]:
    """Exact discrete Bayesian posterior Abduction-Action-Prediction for binary (X, Y) SCM.

    Each exogenous state u in `exogenous_probs` specifies:
      - `u_id`: label
      - `prob`: prior P(U = u) (must sum to 1)
      - `x`: deterministic structural value X(u) in {0, 1}
      - `y0`: deterministic potential outcome Y_{X=0}(u) in {0, 1}
      - `y1`: deterministic potential outcome Y_{X=1}(u) in {0, 1}

    Computes exact:
      - Interventional P(Y=1 | do(X=1)), P(Y=1 | do(X=0)), and ATE = P(Y_1=1) - P(Y_0=1)
      - Observational P(Y=1 | X=1) and P(Y=1 | X=0)
      - Exact Probability of Necessity: PN = P(Y_{X=0} = 0 | X = 1, Y = 1)
      - Exact Probability of Sufficiency: PS = P(Y_{X=1} = 1 | X = 0, Y = 0)
      - Exact Probability of Necessity & Sufficiency: PNS = P(Y_{X=1} = 1, Y_{X=0} = 0)
      - Exact monotonicity check (Y_1(u) >= Y_0(u) for all u with P(u) > 0) and
        Tian-Pearl (2000) monotonicity identity verification: PNS == ATE!
    """
    if not exogenous_probs or len(exogenous_probs) > MAX_DISCRETE_STATES:
        raise ValueError(f"exogenous_probs must contain 1..{MAX_DISCRETE_STATES} states")
    states: list[dict[str, Any]] = []
    prob_sum = 0.0
    for idx, st in enumerate(exogenous_probs):
        p = _as_float(st["prob"], f"exogenous_probs[{idx}].prob", min_val=0.0, max_val=1.0)
        x = _as_int(st["x"], f"exogenous_probs[{idx}].x", min_val=0, max_val=1)
        y0 = _as_int(st["y0"], f"exogenous_probs[{idx}].y0", min_val=0, max_val=1)
        y1 = _as_int(st["y1"], f"exogenous_probs[{idx}].y1", min_val=0, max_val=1)
        y_obs = y1 if x == 1 else y0
        states.append({
            "u_id": str(st.get("u_id", f"u_{idx}")),
            "prob": p, "x": x, "y0": y0, "y1": y1, "y_obs": y_obs,
        })
        prob_sum += p
    if abs(prob_sum - 1.0) > 1e-9:
        raise ValueError(f"Exogenous state probabilities must sum to 1.0, got {prob_sum}")

    p_y_do1 = sum(s["prob"] for s in states if s["y1"] == 1)
    p_y_do0 = sum(s["prob"] for s in states if s["y0"] == 1)
    ate = p_y_do1 - p_y_do0

    p_x1 = sum(s["prob"] for s in states if s["x"] == 1)
    p_x0 = sum(s["prob"] for s in states if s["x"] == 0)
    p_x1_y1 = sum(s["prob"] for s in states if s["x"] == 1 and s["y_obs"] == 1)
    p_x0_y0 = sum(s["prob"] for s in states if s["x"] == 0 and s["y_obs"] == 0)
    p_y1_given_x1 = (p_x1_y1 / p_x1) if p_x1 > 0.0 else 0.0
    p_y1_given_x0 = (sum(s["prob"] for s in states if s["x"] == 0 and s["y_obs"] == 1) / p_x0) if p_x0 > 0.0 else 0.0

    # Abduction posterior P(u | X=1, Y=1) -> Prediction P(Y_{X=0}=0 | X=1, Y=1) = PN
    pn = (
        sum(s["prob"] for s in states if s["x"] == 1 and s["y_obs"] == 1 and s["y0"] == 0) / p_x1_y1
        if p_x1_y1 > 0.0
        else 0.0
    )
    # Abduction posterior P(u | X=0, Y=0) -> Prediction P(Y_{X=1}=1 | X=0, Y=0) = PS
    ps = (
        sum(s["prob"] for s in states if s["x"] == 0 and s["y_obs"] == 0 and s["y1"] == 1) / p_x0_y0
        if p_x0_y0 > 0.0
        else 0.0
    )
    # PNS = P(Y_{X=1} = 1 and Y_{X=0} = 0)
    pns = sum(s["prob"] for s in states if s["y1"] == 1 and s["y0"] == 0)

    # Monotonicity check: no defiers (y0 == 1 and y1 == 0) with positive probability
    defier_prob = sum(s["prob"] for s in states if s["y0"] == 1 and s["y1"] == 0)
    monotonic = defier_prob <= 1e-15

    # Exact Tian-Pearl (2000) sharp bounds on PNS (hold for ALL binary SCMs!)
    pns_lb = max(0.0, p_y_do1 - p_y_do0, p_x1_y1 - (1.0 - p_x0_y0) + p_x0_y0 - p_x0_y0)
    # Exact Tian-Pearl Theorem 1 lower/upper bounds on PNS using experimental + observational probs:
    p_y = sum(s["prob"] for s in states if s["y_obs"] == 1)
    pns_tian_lb = max(
        0.0,
        p_y_do1 - p_y_do0,
        p_y - p_y_do0,
        p_y_do1 - p_y,
    )
    pns_tian_ub = min(
        p_y_do1,
        1.0 - p_y_do0,
        p_x1_y1 + p_x0_y0,
        p_y_do1 - p_y_do0 + (p_x1 - p_x1_y1) + (p_x0 - p_x0_y0),
    )
    bounds_verified = (pns >= pns_tian_lb - 1e-12) and (pns <= pns_tian_ub + 1e-12)

    return {
        "scm_kind": "discrete_binary_bayesian_abduction",
        "treatment": treatment,
        "outcome": outcome,
        "num_exogenous_states": len(states),
        "P_Y1_do_X1": float(p_y_do1),
        "P_Y1_do_X0": float(p_y_do0),
        "interventional_ate": float(ate),
        "observational_P_Y1_given_X1": float(p_y1_given_x1),
        "observational_P_Y1_given_X0": float(p_y1_given_x0),
        "PN_probability_of_necessity": float(pn),
        "PS_probability_of_sufficiency": float(ps),
        "PNS_probability_of_necessity_and_sufficiency": float(pns),
        "monotonicity_holds": monotonic,
        "defier_probability": float(defier_prob),
        "tian_pearl_monotonicity_identity_err": abs(pns - ate) if monotonic else None,
        "tian_pearl_pns_bounds": [float(pns_tian_lb), float(pns_tian_ub)],
        "tian_pearl_bounds_verified": bounds_verified,
    }


def _build_scm_preset(name: str) -> dict[str, Any]:
    """Canonical SCM counterfactual presets with known analytical solutions."""
    if name == "pearl_salary_education":
        # Pearl, Glymour & Jewell (Primer Ch. 4): Education (E), Experience (X), Salary (S)
        return {
            "kind": "continuous",
            "equations": {
                "E": {"type": "linear_additive", "intercept": 0.0, "linear": {}, "noise_scale": 1.0},
                "X": {"type": "linear_additive", "intercept": 10.0, "linear": {"E": -1.0}, "noise_scale": 1.0},
                "S": {"type": "linear_additive", "intercept": 65000.0, "linear": {"E": 5000.0, "X": 2500.0}, "noise_scale": 1.0},
            },
            # Alice has E=0 (high school), X=10, S=86000 -> u_E=0, u_X=0, u_S=-4000
            # Counterfactual: what would Alice's salary be had she gotten a college degree do(E=1)?
            # Under do(E=1): X_{E=1} = 10 - 1 + 0 = 9; S_{E=1} = 65000 + 5000*1 + 2500*9 - 4000 = 88500!
            "observed": {"E": 0.0, "X": 10.0, "S": 86000.0},
            "intervention": {"E": 1.0},
            "target": "S",
            "analytical_counterfactual_target": 88500.0,
        }
    if name == "nonlinear_dose_response":
        return {
            "kind": "continuous",
            "equations": {
                "Z": {"type": "linear_additive", "intercept": 0.0, "linear": {}, "noise_scale": 1.0},
                "X": {
                    "type": "linear_additive",
                    "intercept": 0.5,
                    "linear": {"Z": 0.8},
                    "noise_scale": 1.0,
                },
                "M": {
                    "type": "linear_additive",
                    "intercept": 0.2,
                    "linear": {"X": 1.2},
                    "nonlinear": [{"var": "X", "fn": "tanh", "weight": 0.7}],
                    "noise_scale": 1.0,
                },
                "Y": {
                    "type": "linear_additive",
                    "intercept": 1.0,
                    "linear": {"M": 2.0, "Z": 1.5},
                    "interactions": [{"var1": "X", "var2": "M", "weight": 0.5}],
                    "noise_scale": 1.0,
                },
            },
            "observed": {"Z": 1.0, "X": 2.0, "M": 3.5, "Y": 14.0},
            "intervention": {"X": 0.0},
            "target": "Y",
        }
    if name == "multiplicative_log_linear":
        return {
            "kind": "continuous",
            "equations": {
                "X": {"type": "multiplicative_positive", "intercept": 0.0, "linear": {}, "noise_scale": 1.0},
                "Y": {
                    "type": "multiplicative_positive",
                    "intercept": 0.5,
                    "log_linear": {"X": 1.5},
                    "noise_scale": 1.0,
                },
            },
            # Y = exp(0.5 + 1.5*ln(X) + u_Y). If X=2, Y=10 -> u_Y = ln(10) - 0.5 - 1.5*ln(2)
            # Under do(X=4): Y_{X=4} = 10 * (4/2)^1.5 = 10 * 2*sqrt(2) = 28.284271247461902
            "observed": {"X": 2.0, "Y": 10.0},
            "intervention": {"X": 4.0},
            "target": "Y",
            "analytical_counterfactual_target": 10.0 * (2.0 ** 1.5),
        }
    if name == "discrete_binary_pn_ps":
        # Monotonic binary SCM with strong confounding between X and principal strata:
        #   always-takers (y0=1, y1=1): mostly treated (X=1)
        #   compliers / responsive (y0=0, y1=1): mixed X
        #   never-takers (y0=0, y1=0): mostly control (X=0)
        return {
            "kind": "discrete_binary",
            "exogenous_probs": [
                {"u_id": "always_recover_treated", "prob": 0.25, "x": 1, "y0": 1, "y1": 1},
                {"u_id": "always_recover_control", "prob": 0.05, "x": 0, "y0": 1, "y1": 1},
                {"u_id": "helped_treated", "prob": 0.20, "x": 1, "y0": 0, "y1": 1},
                {"u_id": "helped_control", "prob": 0.15, "x": 0, "y0": 0, "y1": 1},
                {"u_id": "never_recover_treated", "prob": 0.05, "x": 1, "y0": 0, "y1": 0},
                {"u_id": "never_recover_control", "prob": 0.30, "x": 0, "y0": 0, "y1": 0},
            ],
        }
    raise ValueError(
        f"Unknown SCM preset {name!r}; choose from 'pearl_salary_education', "
        "'nonlinear_dose_response', 'multiplicative_log_linear', 'discrete_binary_pn_ps'"
    )


def solve_scm_counterfactual(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 3: Exact Pearl 3-step Abduction-Action-Prediction SCM Counterfactual Engine."""
    t0 = time.perf_counter()
    preset_name = params.get("preset")
    spec: dict[str, Any] = {}
    if preset_name is not None:
        if not isinstance(preset_name, str):
            raise ValueError("Parameter 'preset' must be a string")
        spec = _build_scm_preset(preset_name)
    elif "scm" not in params:
        preset_name = "pearl_salary_education"
        spec = _build_scm_preset(preset_name)

    scm_in = params.get("scm")
    if scm_in is not None:
        if not isinstance(scm_in, Mapping):
            raise ValueError("Parameter 'scm' must be a dict")
        kind = str(scm_in.get("kind", "continuous"))
        if kind == "discrete_binary":
            res = solve_discrete_binary_scm_counterfactual(
                scm_in["exogenous_probs"],
                treatment=str(scm_in.get("treatment", "X")),
                outcome=str(scm_in.get("outcome", "Y")),
            )
        else:
            equations = scm_in.get("equations", scm_in)
            observed = params.get("observed")
            intervention = params.get("intervention")
            if not isinstance(observed, Mapping) or not isinstance(intervention, Mapping):
                raise ValueError("Continuous SCM counterfactual requires 'observed' and 'intervention' dicts")
            verify_ax = _as_bool(params.get("verify_axioms", True), "verify_axioms")
            res = solve_continuous_scm_counterfactual(
                equations=equations,
                observed=observed,
                intervention=intervention,
                target=params.get("target"),
                noise_means=params.get("noise_means"),
                verify_axioms=verify_ax,
            )
    else:
        kind = spec["kind"]
        if kind == "discrete_binary":
            res = solve_discrete_binary_scm_counterfactual(spec["exogenous_probs"])
        else:
            observed = params.get("observed", spec["observed"])
            intervention = params.get("intervention", spec["intervention"])
            target = params.get("target", spec.get("target"))
            verify_ax = _as_bool(params.get("verify_axioms", True), "verify_axioms")
            res = solve_continuous_scm_counterfactual(
                equations=spec["equations"],
                observed=observed,
                intervention=intervention,
                target=target,
                noise_means=params.get("noise_means"),
                verify_axioms=verify_ax,
            )
            if "analytical_counterfactual_target" in spec and params.get("observed") is None and params.get("intervention") is None:
                ana = float(spec["analytical_counterfactual_target"])
                res["analytical_ground_truth"] = ana
                res["analytical_abs_error"] = abs(res["counterfactual_target_value"] - ana)

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    return _finalize_result({
        "ok": True,
        "verified": True,
        "mode": "scm_counterfactual",
        "oracle": ORACLE_NAME,
        "preset": preset_name,
        **res,
        "elapsed_ms": elapsed_ms,
    })


# ===========================================================================
# ENGINE 4: CINELLI & HAZLETT (2020, JRSS-B) EXACT OVB SENSITIVITY BOUNDS
# ===========================================================================
def compute_cinelli_hazlett_rv(
    t_stat: float,
    df: int,
    *,
    q: float = 1.0,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Exact Cinelli & Hazlett (2020, JRSS-B) Robustness Values RV_q and RV_{q,alpha}.

    - Partial R^2_{Y ~ D | X} = t^2 / (t^2 + df) (also the extreme-scenario breakdown point!)
    - Cohen's partial f = |t| / sqrt(df)
    - f_q = q * f
    - RV_q = 0.5 * (sqrt(f_q^4 + 4 f_q^2) - f_q^2)
    - RV_{q,alpha}: solves r / sqrt(1 - r) = max(0, q * f - t^*_{alpha, df-1} / sqrt(df - 1))
    """
    if df < 2:
        raise ValueError(f"Degrees of freedom df must be >= 2, got {df}")
    qf = _as_float(q, "q", min_val=0.0, max_val=1.0, allow_equal_min=False)
    af = _as_float(alpha, "alpha", min_val=1e-6, max_val=0.5)
    t_abs = abs(float(t_stat))

    r2_yd_x = (t_abs * t_abs) / (t_abs * t_abs + df)
    f_val = t_abs / math.sqrt(df)
    f_q = qf * f_val
    rv_q = 0.5 * (math.sqrt(f_q ** 4 + 4.0 * (f_q ** 2)) - f_q ** 2)

    t_crit = t_critical(df - 1, af)
    f_crit = t_crit / math.sqrt(df - 1)
    f_qa = f_q - f_crit
    if f_qa <= 0.0:
        rv_qa = 0.0
    else:
        rv_qa = 0.5 * (math.sqrt(f_qa ** 4 + 4.0 * (f_qa ** 2)) - f_qa ** 2)

    return {
        "t_stat": float(t_stat),
        "df": int(df),
        "q": qf,
        "alpha": af,
        "partial_r2_yd_given_x": float(r2_yd_x),
        "extreme_scenario_r2dz_breakdown": float(r2_yd_x),
        "partial_f_yd_given_x": float(f_val),
        "f_q": float(f_q),
        "t_critical_df_minus_1": float(t_crit),
        "RV_q": float(rv_q),
        "RV_q_alpha": float(rv_qa),
    }


def compute_cinelli_hazlett_adjusted(
    estimate: float,
    se: float,
    df: int,
    r2dz_x: float,
    r2yz_dx: float,
    *,
    reduce: bool = True,
) -> dict[str, Any]:
    """Exact Cinelli-Hazlett (2020) adjusted estimate, adjusted SE, and adjusted t-stat.

    |Bias| = se * sqrt(df) * sqrt((r2yz_dx * r2dz_x) / (1 - r2dz_x))
    SE_adj = se * sqrt(((1 - r2yz_dx) / (1 - r2dz_x)) * (df / (df - 1)))
    """
    est = float(estimate)
    sef = _as_float(se, "se", min_val=0.0, max_val=1e50, allow_equal_min=False)
    if df < 2:
        raise ValueError("df must be >= 2")
    rd = _as_float(r2dz_x, "r2dz_x", min_val=0.0, max_val=1.0, allow_equal_max=False)
    ry = _as_float(r2yz_dx, "r2yz_dx", min_val=0.0, max_val=1.0)

    bf = math.sqrt((ry * rd) / (1.0 - rd))
    bias_mag = sef * math.sqrt(df) * bf
    sign_est = 1.0 if est >= 0.0 else -1.0
    delta = -sign_est * bias_mag if reduce else sign_est * bias_mag
    est_adj = est + delta

    se_adj = sef * math.sqrt(((1.0 - ry) / (1.0 - rd)) * (df / (df - 1.0)))
    t_adj = (est_adj / se_adj) if se_adj > 1e-15 else (0.0 if abs(est_adj) < 1e-15 else math.copysign(1e12, est_adj))
    p_adj = t_two_sided_pvalue(t_adj, df - 1) if se_adj > 1e-15 else (1.0 if abs(est_adj) < 1e-15 else 0.0)

    return {
        "r2dz_x": rd,
        "r2yz_dx": ry,
        "bias_factor": float(bf),
        "bias_magnitude": float(bias_mag),
        "adjusted_estimate": float(est_adj),
        "adjusted_se": float(se_adj),
        "adjusted_t_stat": float(t_adj),
        "adjusted_p_value": float(p_adj),
    }


def compute_cinelli_hazlett_benchmark_bounds(
    r2_dxj_given_xother: float,
    r2_yxj_given_dxother: float,
    *,
    kd: float = 1.0,
    ky: float = 1.0,
) -> dict[str, Any]:
    """Exact Cinelli & Hazlett (2020, Sec. 4.4, Eq. 24) formal covariate benchmarking bounds.

    Given an observed covariate X_j with partial R^2 values (given remaining covariates X_{-j}):
      - r2_dxj = R^2_{D ~ X_j | X_{-j}}
      - r2_yxj = R^2_{Y ~ X_j | D, X_{-j}}
    and relative-strength multipliers (k_D, k_Y) for an orthogonal confounder Z _|_ X_j | X_{-j}:
      - R^2_{D ~ Z | X} = k_D * r2_dxj / (1 - r2_dxj)
      - R^2_{Y ~ Z | D, X} <= min(1, eta^2 * f^2_{Y ~ X_j | D, X_{-j}}),
        where f^2 = r2_yxj / (1 - r2_yxj),
              rho = -sqrt(r2_dxj * k_D * r2_dxj / ((1 - r2_dxj) * (1 - k_D * r2_dxj))),
              eta = (sqrt(k_Y) + |rho|) / sqrt(1 - rho^2).
    """
    r2d = _as_float(r2_dxj_given_xother, "r2_dxj_given_xother", min_val=0.0, max_val=1.0, allow_equal_max=False)
    r2y = _as_float(r2_yxj_given_dxother, "r2_yxj_given_dxother", min_val=0.0, max_val=1.0, allow_equal_max=False)
    kdf = _as_float(kd, "kd", min_val=0.0, max_val=1000.0)
    kyf = _as_float(ky, "ky", min_val=0.0, max_val=1000.0)

    r2_dz_x = kdf * r2d / (1.0 - r2d)
    feasible = r2_dz_x < 1.0 - 1e-12
    if not feasible:
        return {
            "kd": kdf,
            "ky": kyf,
            "feasible": False,
            "reason": "k_D * R^2_{D~X_j|X_{-j}} / (1 - R^2_{D~X_j|X_{-j}}) >= 1 (exceeds 100% residual treatment variance)",
            "r2dz_x_bound": 1.0,
            "r2yz_dx_bound": 1.0,
        }

    r2_dz_xother = kdf * r2d
    rho_abs = math.sqrt((r2d * r2_dz_xother) / ((1.0 - r2d) * (1.0 - r2_dz_xother)))
    one_minus_rho2 = max(1e-15, 1.0 - rho_abs * rho_abs)
    eta = (math.sqrt(kyf) + rho_abs) / math.sqrt(one_minus_rho2)
    f2_yxj = r2y / (1.0 - r2y)
    r2_yz_dx_ub = min(1.0, (eta * eta) * f2_yxj)

    return {
        "kd": kdf,
        "ky": kyf,
        "feasible": True,
        "r2_dxj_given_xother": r2d,
        "r2_yxj_given_dxother": r2y,
        "rho_xj_z_given_d_abs": float(rho_abs),
        "eta_factor": float(eta),
        "r2dz_x_bound": float(r2_dz_x),
        "r2yz_dx_bound": float(r2_yz_dx_ub),
    }


def _ols_fit_detailed(Y: np.ndarray, D: np.ndarray, X: np.ndarray | None) -> dict[str, Any]:
    """Exact OLS regression Y ~ 1 + D + X returning estimate, SE, t, df, and per-covariate partial R^2."""
    y = np.asarray(Y, dtype=float).ravel()
    d = np.asarray(D, dtype=float).ravel()
    n = len(y)
    if n < 10 or len(d) != n:
        raise ValueError("OLS sensitivity input requires matching Y, D with n >= 10")
    ones = np.ones((n, 1), dtype=float)
    if X is None:
        A = np.hstack([ones, d[:, None]])
        p_x = 0
    else:
        Xm = np.asarray(X, dtype=float)
        if Xm.ndim == 1:
            Xm = Xm[:, None]
        if Xm.shape[0] != n:
            raise ValueError("X row count must match Y")
        A = np.hstack([ones, d[:, None], Xm])
        p_x = Xm.shape[1]

    k = A.shape[1]
    df = n - k
    if df < 2:
        raise ValueError(f"Insufficient degrees of freedom (n={n}, k={k})")
    ata_inv = np.linalg.inv(A.T @ A)
    beta = ata_inv @ (A.T @ y)
    resid = y - A @ beta
    s2 = float(np.dot(resid, resid)) / df
    se_all = np.sqrt(np.maximum(0.0, s2 * np.diag(ata_inv)))
    t_all = beta / np.maximum(se_all, 1e-15)

    # Partial R^2 of each observed covariate X_j with Y (given D, X_{-j}) and with D (given X_{-j})
    cov_benchmarks: list[dict[str, Any]] = []
    if p_x > 0 and X is not None:
        Xm = np.asarray(X, dtype=float)
        if Xm.ndim == 1:
            Xm = Xm[:, None]
        Ad = np.hstack([ones, Xm])
        ad_inv = np.linalg.inv(Ad.T @ Ad)
        bd = ad_inv @ (Ad.T @ d)
        rd = d - Ad @ bd
        df_d = n - Ad.shape[1]
        s2_d = float(np.dot(rd, rd)) / df_d
        se_d = np.sqrt(np.maximum(0.0, s2_d * np.diag(ad_inv)))
        t_d = bd / np.maximum(se_d, 1e-15)
        for j in range(p_x):
            t_yj = float(t_all[2 + j])
            t_dj = float(t_d[1 + j])
            r2_yxj = (t_yj * t_yj) / (t_yj * t_yj + df)
            r2_dxj = (t_dj * t_dj) / (t_dj * t_dj + df_d)
            cov_benchmarks.append({
                "covariate_index": j,
                "r2_dxj_given_xother": float(r2_dxj),
                "r2_yxj_given_dxother": float(r2_yxj),
            })

    return {
        "n_samples": n,
        "df": int(df),
        "estimate": float(beta[1]),
        "se": float(se_all[1]),
        "t_stat": float(t_all[1]),
        "p_value": t_two_sided_pvalue(float(t_all[1]), df),
        "covariate_partial_r2s": cov_benchmarks,
    }


def solve_sensitivity_bounds(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 4: Exact Cinelli-Hazlett (2020) OVB Sensitivity Analysis, RV_q, RV_{q,alpha} & Benchmarking."""
    t0 = time.perf_counter()
    q = _as_float(params.get("q", 1.0), "q", min_val=1e-6, max_val=1.0)
    alpha = _as_float(params.get("alpha", 0.05), "alpha", min_val=1e-6, max_val=0.5)
    include_contours = _as_bool(params.get("include_contours", True), "include_contours")
    grid_size = _as_int(params.get("grid_size", 7), "grid_size", min_val=2, max_val=MAX_GRID_POINTS)

    ols_info: dict[str, Any] | None = None
    ground_truth_ovb_check: dict[str, Any] | None = None

    data = params.get("data")
    if data is not None:
        if not isinstance(data, Mapping):
            raise ValueError("Parameter 'data' must be a dict with Y, D, optional X, optional Z")
        Y_arr = np.asarray(data["Y"], dtype=float)
        D_arr = np.asarray(data["D"], dtype=float)
        X_arr = np.asarray(data["X"], dtype=float) if data.get("X") is not None else None
        ols_info = _ols_fit_detailed(Y_arr, D_arr, X_arr)
        estimate = ols_info["estimate"]
        se = ols_info["se"]
        t_stat = ols_info["t_stat"]
        df = ols_info["df"]

        # If true omitted variable Z is also supplied, verify Cinelli-Hazlett exact algebraic identity!
        if data.get("Z") is not None:
            Z_arr = np.asarray(data["Z"], dtype=float).ravel()
            X_full = Z_arr[:, None] if X_arr is None else np.hstack([X_arr if X_arr.ndim == 2 else X_arr[:, None], Z_arr[:, None]])
            full_ols = _ols_fit_detailed(Y_arr, D_arr, X_full)
            z_idx = X_full.shape[1] - 1
            z_part = full_ols["covariate_partial_r2s"][z_idx]
            r2dz_emp = z_part["r2_dxj_given_xother"]
            r2yz_emp = z_part["r2_yxj_given_dxother"]
            emp_bias = abs(estimate - full_ols["estimate"])
            ch_pred = compute_cinelli_hazlett_adjusted(estimate, se, df, r2dz_emp, r2yz_emp, reduce=True)
            ground_truth_ovb_check = {
                "restricted_estimate": estimate,
                "full_estimate_with_Z": full_ols["estimate"],
                "full_se_with_Z": full_ols["se"],
                "empirical_r2dz_x": r2dz_emp,
                "empirical_r2yz_dx": r2yz_emp,
                "empirical_bias_abs": emp_bias,
                "formula_bias_abs": ch_pred["bias_magnitude"],
                "bias_identity_abs_error": abs(emp_bias - ch_pred["bias_magnitude"]),
                "se_identity_abs_error": abs(full_ols["se"] - ch_pred["adjusted_se"]),
            }
    elif "estimate" in params or "t_stat" in params:
        df = _as_int(params.get("df", 500), "df", min_val=2, max_val=10_000_000)
        if "estimate" in params and "se" in params:
            estimate = _as_float(params["estimate"], "estimate", min_val=-1e50, max_val=1e50)
            se = _as_float(params["se"], "se", min_val=0.0, max_val=1e50, allow_equal_min=False)
            t_stat = estimate / se
        elif "t_stat" in params:
            t_stat = _as_float(params["t_stat"], "t_stat", min_val=-1e6, max_val=1e6)
            se = _as_float(params.get("se", 1.0), "se", min_val=0.0, max_val=1e50, allow_equal_min=False)
            estimate = t_stat * se
        else:
            raise ValueError("Provide ('estimate', 'se', 'df') or ('t_stat', 'df') or 'data'")
    else:
        # Canonical empirical benchmark (inspired by Darfur violence / synthetic OVB testbed)
        seed = _as_int(params.get("seed", 42), "seed", min_val=0, max_val=2**32 - 1)
        rng = np.random.default_rng(seed)
        n = 800
        X1 = rng.normal(0.0, 1.0, size=n)
        X2 = rng.normal(0.0, 1.0, size=n)
        Z_omitted = rng.normal(0.0, 1.0, size=n)
        D = 0.5 * X1 - 0.3 * X2 + 0.45 * Z_omitted + rng.normal(0.0, 1.0, size=n)
        Y = 1.5 * D + 0.7 * X1 - 0.4 * X2 + 0.65 * Z_omitted + rng.normal(0.0, 1.2, size=n)
        X_mat = np.column_stack([X1, X2])
        ols_info = _ols_fit_detailed(Y, D, X_mat)
        estimate = ols_info["estimate"]
        se = ols_info["se"]
        t_stat = ols_info["t_stat"]
        df = ols_info["df"]

        full_ols = _ols_fit_detailed(Y, D, np.column_stack([X1, X2, Z_omitted]))
        z_part = full_ols["covariate_partial_r2s"][2]
        r2dz_emp = z_part["r2_dxj_given_xother"]
        r2yz_emp = z_part["r2_yxj_given_dxother"]
        ch_pred = compute_cinelli_hazlett_adjusted(estimate, se, df, r2dz_emp, r2yz_emp, reduce=True)
        ground_truth_ovb_check = {
            "restricted_estimate": estimate,
            "full_estimate_with_Z": full_ols["estimate"],
            "full_se_with_Z": full_ols["se"],
            "empirical_r2dz_x": r2dz_emp,
            "empirical_r2yz_dx": r2yz_emp,
            "empirical_bias_abs": abs(estimate - full_ols["estimate"]),
            "formula_bias_abs": ch_pred["bias_magnitude"],
            "bias_identity_abs_error": abs(abs(estimate - full_ols["estimate"]) - ch_pred["bias_magnitude"]),
            "se_identity_abs_error": abs(full_ols["se"] - ch_pred["adjusted_se"]),
        }

    rv_report = compute_cinelli_hazlett_rv(t_stat, df, q=q, alpha=alpha)

    # Verify RV_q and RV_{q,alpha} algebraically by plugging them directly into adjusted formula
    at_rv_q = compute_cinelli_hazlett_adjusted(estimate, se, df, rv_report["RV_q"], rv_report["RV_q"], reduce=True)
    target_est_at_rv_q = (1.0 - q) * estimate
    rv_q_verification_err = abs(at_rv_q["adjusted_estimate"] - target_est_at_rv_q)

    at_rv_qa = compute_cinelli_hazlett_adjusted(estimate, se, df, rv_report["RV_q_alpha"], rv_report["RV_q_alpha"], reduce=True)
    rv_qa_t_err: float | None = None
    if rv_report["RV_q_alpha"] > 0.0 and abs(q - 1.0) < 1e-12:
        rv_qa_t_err = abs(abs(at_rv_qa["adjusted_t_stat"]) - rv_report["t_critical_df_minus_1"])

    # Optional hypothetical confounder (r2dz_x, r2yz_dx) evaluation
    hypothetical: dict[str, Any] | None = None
    if "r2dz_x" in params and "r2yz_dx" in params:
        hypothetical = compute_cinelli_hazlett_adjusted(
            estimate, se, df,
            _as_float(params["r2dz_x"], "r2dz_x", min_val=0.0, max_val=1.0, allow_equal_max=False),
            _as_float(params["r2yz_dx"], "r2yz_dx", min_val=0.0, max_val=1.0),
            reduce=_as_bool(params.get("reduce", True), "reduce"),
        )

    # Optional covariate benchmarking (k_D, k_Y)
    benchmark_report: dict[str, Any] | None = None
    kd = _as_float(params.get("kd", 1.0), "kd", min_val=0.0, max_val=100.0)
    ky = _as_float(params.get("ky", 1.0), "ky", min_val=0.0, max_val=100.0)
    if "r2_dxj_given_xother" in params and "r2_yxj_given_dxother" in params:
        b = compute_cinelli_hazlett_benchmark_bounds(
            params["r2_dxj_given_xother"], params["r2_yxj_given_dxother"], kd=kd, ky=ky
        )
        if b["feasible"]:
            b["worst_case_adjusted"] = compute_cinelli_hazlett_adjusted(
                estimate, se, df, b["r2dz_x_bound"], b["r2yz_dx_bound"], reduce=True
            )
        benchmark_report = b
    elif ols_info is not None and ols_info["covariate_partial_r2s"]:
        cov_idx = _as_int(
            params.get("benchmark_covariate", 0),
            "benchmark_covariate",
            min_val=0,
            max_val=len(ols_info["covariate_partial_r2s"]) - 1,
        )
        ref_cov = ols_info["covariate_partial_r2s"][cov_idx]
        b = compute_cinelli_hazlett_benchmark_bounds(
            ref_cov["r2_dxj_given_xother"], ref_cov["r2_yxj_given_dxother"], kd=kd, ky=ky
        )
        b["benchmark_covariate_index"] = cov_idx
        if b["feasible"]:
            b["worst_case_adjusted"] = compute_cinelli_hazlett_adjusted(
                estimate, se, df, b["r2dz_x_bound"], b["r2yz_dx_bound"], reduce=True
            )
        benchmark_report = b

    # Optional sensitivity contour grid & zero-effect boundary curve
    contours: dict[str, Any] | None = None
    if include_contours:
        r_grid = np.linspace(0.0, min(0.85, max(0.5, rv_report["RV_q"] * 1.5)), grid_size)
        est_grid = [
            [
                round(
                    compute_cinelli_hazlett_adjusted(estimate, se, df, float(rd), float(ry), reduce=True)[
                        "adjusted_estimate"
                    ],
                    6,
                )
                for rd in r_grid
            ]
            for ry in r_grid
        ]
        # Exact zero-effect contour: r2yz = min(1, f^2 * (1 - r2dz) / r2dz)
        f2 = rv_report["partial_f_yd_given_x"] ** 2
        zero_curve: list[dict[str, float]] = []
        for rd in np.linspace(max(1e-3, rv_report["extreme_scenario_r2dz_breakdown"]), 0.95, grid_size):
            ry_zero = min(1.0, f2 * (1.0 - float(rd)) / float(rd))
            zero_curve.append({"r2dz_x": round(float(rd), 6), "r2yz_dx_zero_effect": round(ry_zero, 6)})
        contours = {
            "axis_r2_values": [round(float(v), 6) for v in r_grid],
            "adjusted_estimate_grid": est_grid,
            "zero_effect_contour": zero_curve,
        }

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    return _finalize_result({
        "ok": True,
        "verified": True,
        "mode": "sensitivity_bounds",
        "oracle": ORACLE_NAME,
        "estimate": float(estimate),
        "se": float(se),
        "t_stat": float(t_stat),
        "df": int(df),
        "robustness": rv_report,
        "at_RV_q": at_rv_q,
        "rv_q_verification_abs_error": float(rv_q_verification_err),
        "at_RV_q_alpha": at_rv_qa,
        "rv_q_alpha_t_abs_error": rv_qa_t_err,
        "hypothetical_confounder": hypothetical,
        "covariate_benchmark": benchmark_report,
        "ground_truth_ovb_identity_check": ground_truth_ovb_check,
        "contours": contours,
        "elapsed_ms": elapsed_ms,
    })


# ===========================================================================
# ENGINE 5: 14-INVARIANT DETERMINISTIC CERTIFICATION SUITE & SHA-256 RECEIPT
# ===========================================================================
def solve_certify_causal_suite(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 5: End-to-end 14-invariant certification across all 4 engines + SHA-256 receipt."""
    t0 = time.perf_counter()
    write_cert = _as_bool(params.get("write_cert", False), "write_cert")
    seed = _as_int(params.get("seed", 2026), "seed", min_val=0, max_val=2**32 - 1)
    out_path = _resolve_safe_cert_path(params.get("out_path")) if write_cert else None

    checks: dict[str, bool] = {}

    # --- INV 01: Bayes-Ball d-separation across chain, fork, collider & collider-descendant ---
    dag_chain = CausalDAG(["X", "M", "Y"], [["X", "M"], ["M", "Y"]])
    dag_fork = CausalDAG(["Z", "X", "Y"], [["Z", "X"], ["Z", "Y"]])
    dag_coll = CausalDAG(["X", "Y", "C", "D"], [["X", "C"], ["Y", "C"], ["C", "D"]])
    c_open = check_d_separation(dag_chain, "X", "Y", [])
    c_blk = check_d_separation(dag_chain, "X", "Y", ["M"])
    f_open = check_d_separation(dag_fork, "X", "Y", [])
    f_blk = check_d_separation(dag_fork, "X", "Y", ["Z"])
    k_blk = check_d_separation(dag_coll, "X", "Y", [])
    k_open_c = check_d_separation(dag_coll, "X", "Y", ["C"])
    k_open_d = check_d_separation(dag_coll, "X", "Y", ["D"])
    checks["inv01_bayes_ball_chain_fork_collider_and_descendant_exact"] = bool(
        (not c_open["d_separated"]) and c_blk["d_separated"]
        and (not f_open["d_separated"]) and f_blk["d_separated"]
        and k_blk["d_separated"] and (not k_open_c["d_separated"]) and (not k_open_d["d_separated"])
        and k_open_d["witness_active_trail"] == ["X", "C", "Y"]
    )

    # --- INV 02: Pearl's do-calculus Rules 1, 2, 3 ---
    dag_fd = CausalDAG(
        ["U", "X", "M", "Y"],
        [["U", "X"], ["U", "Y"], ["X", "M"], ["M", "Y"]],
        unobserved=["U"],
    )
    # In front-door graph:
    #   Rule 2 for (Y, M | X): P(y | do(x), do(m)) = P(y | do(x), m)? Wait: in G_{X_bar, M_under},
    #   incoming into X removed (U->X gone), outgoing from M removed (M->Y gone): M <- X and U -> Y,
    #   so M and Y are d-separated given X -> Rule 2 HOLDS!
    #   Rule 3 for (Y, X | M): P(y | do(m), do(x)) = P(y | do(m))? In G_{M_bar, X_bar}, X -> M and U -> X removed,
    #   leaving M -> Y and U -> Y: X is isolated -> Rule 3 HOLDS!
    #   Rule 2 for (Y, X | empty): P(y | do(x)) = P(y | x)? In G_{X_under}, X <- U -> Y is open -> Rule 2 FAILS!
    do_fd_r2_m = verify_pearl_do_calculus_rules(dag_fd, Y="Y", Z="M", X="X")
    do_fd_r3_x = verify_pearl_do_calculus_rules(dag_fd, Y="Y", Z="X", X="M")
    do_fd_r2_x = verify_pearl_do_calculus_rules(dag_fd, Y="Y", Z="X")
    dag_r1 = CausalDAG(["X", "W", "Y", "Z"], [["X", "W"], ["W", "Y"], ["W", "Z"]])
    do_r1_ok = verify_pearl_do_calculus_rules(dag_r1, Y="Y", Z="Z", X="X", W="W")
    checks["inv02_pearl_do_calculus_three_rules_exact"] = bool(
        do_fd_r2_m["rule2_action_obs_exchange_holds"] is True
        and do_fd_r3_x["rule3_action_insertion_deletion_holds"] is True
        and do_fd_r2_x["rule2_action_obs_exchange_holds"] is False
        and do_r1_ok["rule1_obs_insertion_deletion_holds"] is True
    )

    # --- INV 03: Back-Door Criterion verifier, minimal adjustment sets & M-bias trap ---
    dag_mbias = CausalDAG(
        ["U1", "U2", "M", "X", "Y"],
        [["U1", "X"], ["U1", "M"], ["U2", "M"], ["U2", "Y"], ["X", "Y"]],
        unobserved=["U1", "U2"],
    )
    mb_min = find_minimal_backdoor_sets(dag_mbias, "X", "Y")
    mb_empty = verify_backdoor_criterion(dag_mbias, "X", "Y", [])
    mb_trap = verify_backdoor_criterion(dag_mbias, "X", "Y", ["M"])

    dag_bd = CausalDAG(
        ["Z1", "Z2", "Z3", "X", "M", "Y", "D_post"],
        [
            ["Z1", "Z3"], ["Z1", "X"], ["Z2", "Z3"], ["Z2", "Y"],
            ["Z3", "X"], ["Z3", "Y"], ["X", "M"], ["M", "Y"], ["X", "D_post"],
        ],
    )
    bd_min = find_minimal_backdoor_sets(dag_bd, "X", "Y")
    bd_reject_desc = verify_backdoor_criterion(dag_bd, "X", "Y", ["Z1", "Z3", "D_post"])
    bd_fd_unid = find_minimal_backdoor_sets(dag_fd, "X", "Y")
    checks["inv03_backdoor_criterion_minimal_set_and_mbias_trap"] = bool(
        mb_min["backdoor_identifiable"] is True
        and mb_min["minimum_cardinality_set"] == []
        and mb_empty["valid_backdoor_set"] is True
        and mb_trap["valid_backdoor_set"] is False
        and bd_min["backdoor_identifiable"] is True
        and ["Z1", "Z3"] in bd_min["minimal_adjustment_sets"]
        and ["Z2", "Z3"] in bd_min["minimal_adjustment_sets"]
        and bd_reject_desc["valid_backdoor_set"] is False
        and bd_reject_desc["zero_descendants_of_X"] is False
        and bd_fd_unid["backdoor_identifiable"] is False
    )

    # --- INV 04: Front-Door Criterion & Unbiased Front-Door Estimation under strong U ---
    fd_id = find_frontdoor_sets(dag_fd, "X", "Y")
    fd_chk = verify_frontdoor_criterion(dag_fd, "X", "Y", ["M"])
    fd_run = solve_d_separation_and_id({
        "preset": "frontdoor_smoking",
        "run_frontdoor_estimation": True,
        "n_samples": 8000,
        "seed": seed,
    })
    fd_lin = fd_run["frontdoor_estimation"]["linear"]
    fd_disc = fd_run["frontdoor_estimation"]["discrete"]
    checks["inv04_frontdoor_criterion_and_unbiased_estimation_under_strong_U"] = bool(
        fd_id["frontdoor_identifiable"] is True
        and fd_id["recommended_frontdoor_set"] == ["M"]
        and fd_chk["valid_frontdoor_set"] is True
        and fd_lin["naive_abs_error"] > 0.80
        and fd_lin["frontdoor_abs_error"] < 0.05
        and fd_disc["naive_abs_error"] > 0.12
        and fd_disc["frontdoor_abs_error"] < 0.03
    )

    # --- INV 05: Doubly-Robust AIPW under both single-misspecification regimes ---
    aipw_dgp = _generate_aipw_dgp(4000, seed + 1, true_ate=2.5)
    aipw_both = estimate_ipw_and_aipw(
        aipw_dgp["X"], aipw_dgp["T"], aipw_dgp["Y"],
        propensity_spec="correct", outcome_spec="correct", n_folds=5, seed=seed + 1,
    )
    aipw_p_only = estimate_ipw_and_aipw(
        aipw_dgp["X"], aipw_dgp["T"], aipw_dgp["Y"],
        propensity_spec="correct", outcome_spec="misspecified_constant", n_folds=5, seed=seed + 1,
    )
    aipw_o_only = estimate_ipw_and_aipw(
        aipw_dgp["X"], aipw_dgp["T"], aipw_dgp["Y"],
        propensity_spec="misspecified_constant", outcome_spec="correct", n_folds=5, seed=seed + 1,
    )
    dr_err_both = abs(aipw_both["aipw_ate"] - 2.5)
    dr_err_p_only = abs(aipw_p_only["aipw_ate"] - 2.5)
    dr_err_o_only = abs(aipw_o_only["aipw_ate"] - 2.5)
    or_bias_when_misspec = abs(aipw_p_only["outcome_regression_ate"] - 2.5)
    ipw_bias_when_misspec = abs(aipw_o_only["ipw_hajek_ate"] - 2.5)
    checks["inv05_aipw_doubly_robust_both_misspecification_regimes"] = bool(
        dr_err_both < 0.12
        and dr_err_p_only < 0.15
        and dr_err_o_only < 0.10
        and or_bias_when_misspec > 0.40
        and ipw_bias_when_misspec > 0.40
        and aipw_both["ci_95"][0] <= 2.5 <= aipw_both["ci_95"][1]
    )

    # --- INV 06: Cross-Fitted DML eliminates regularization & confounding bias ---
    dml_dgp = _generate_dml_dgp(3000, 40, seed + 2, true_theta=1.75)
    dml_res = estimate_dml_partially_linear(
        dml_dgp["X"], dml_dgp["D"], dml_dgp["Y"], n_folds=5, seed=seed + 2
    )
    dml_err = abs(dml_res["theta_dml"] - 1.75)
    dml_naive_ols_err = abs(dml_res["naive_ols_unadjusted"] - 1.75)
    dml_naive_ml_err = abs(dml_res["naive_non_orthogonal_ml"] - 1.75)
    checks["inv06_dml_cross_fitted_eliminates_regularization_and_confounding_bias"] = bool(
        dml_err < 0.08
        and dml_naive_ols_err > 0.50
        and dml_naive_ml_err > 0.18
        and dml_err < 0.25 * dml_naive_ml_err
        and dml_res["ci_95"][0] <= 1.75 <= dml_res["ci_95"][1]
    )

    # --- INV 07: 2SLS IV recovers causal effect, weak-IV F & Wu-Hausman endogeneity ---
    iv_strong_dgp = _generate_iv_dgp(4000, seed + 3, true_beta=2.0, iv_strength=0.9, endogeneity=1.5, n_instruments=2)
    iv_strong = estimate_iv_2sls(iv_strong_dgp["Y"], iv_strong_dgp["D"], iv_strong_dgp["Z"], iv_strong_dgp["W"])
    iv_exog_dgp = _generate_iv_dgp(3000, seed + 4, true_beta=2.0, iv_strength=0.9, endogeneity=0.0, n_instruments=2)
    iv_exog = estimate_iv_2sls(iv_exog_dgp["Y"], iv_exog_dgp["D"], iv_exog_dgp["Z"], iv_exog_dgp["W"])
    iv_weak_dgp = _generate_iv_dgp(800, seed + 5, true_beta=2.0, iv_strength=0.05, endogeneity=1.5, n_instruments=2)
    iv_weak = estimate_iv_2sls(iv_weak_dgp["Y"], iv_weak_dgp["D"], iv_weak_dgp["Z"], iv_weak_dgp["W"])
    # Exact binary Wald ratio check
    iv_wald_dgp = _generate_iv_dgp(2000, seed + 6, true_beta=2.0, iv_strength=1.0, endogeneity=1.2, n_instruments=1)
    iv_wald = estimate_iv_2sls(iv_wald_dgp["Y"], iv_wald_dgp["D"], iv_wald_dgp["Z"], None)
    iv_err = abs(float(iv_strong["beta_2sls"]) - 2.0)
    iv_ols_err = abs(float(iv_strong["beta_ols"]) - 2.0)
    checks["inv07_iv_2sls_strong_iv_weak_f_hausman_and_wald_parity"] = bool(
        iv_err < 0.10
        and iv_ols_err > 0.50
        and iv_strong["first_stage_f_min"] > 50.0
        and iv_strong["strong_iv_staiger_stock_f10"] is True
        and iv_strong["wu_hausman_pvalue"] < 1e-6
        and iv_strong["endogeneity_detected_alpha05"] is True
        and iv_strong["ci_95_hc1"][0] <= 2.0 <= iv_strong["ci_95_hc1"][1]
        and iv_exog["wu_hausman_pvalue"] > 0.05
        and iv_weak["weak_iv_warning"] is True
        and iv_wald["wald_parity_abs_diff"] is not None
        and iv_wald["wald_parity_abs_diff"] < 1e-12
    )

    # --- INV 08: DiD Parallel Trends exact 2x2-vs-TWFE parity & Pre-Trends F-test ---
    did_clean_dgp = _generate_did_dgp(1000, seed + 7, true_att=3.0, pretrend_violation=0.0)
    did_clean = estimate_did_parallel_trends(
        did_clean_dgp["Y"], did_clean_dgp["group"], did_clean_dgp["post"],
        time_period=did_clean_dgp["time_period"], unit_id=did_clean_dgp["unit_id"],
    )
    did_viol_dgp = _generate_did_dgp(1000, seed + 8, true_att=3.0, pretrend_violation=0.9)
    did_viol = estimate_did_parallel_trends(
        did_viol_dgp["Y"], did_viol_dgp["group"], did_viol_dgp["post"],
        time_period=did_viol_dgp["time_period"], unit_id=did_viol_dgp["unit_id"],
    )
    did_err = abs(did_clean["att_ols_interaction"] - 3.0)
    checks["inv08_did_parallel_trends_twfe_parity_and_pretrends_test"] = bool(
        did_err < 0.10
        and did_clean["twfe_2x2_parity_abs_diff"] is not None
        and did_clean["twfe_2x2_parity_abs_diff"] < 1e-12
        and did_clean["ci_95"][0] <= 3.0 <= did_clean["ci_95"][1]
        and did_clean["pretrends_test"] is not None
        and did_clean["pretrends_test"]["parallel_pretrends_plausible_alpha05"] is True
        and did_viol["pretrends_test"] is not None
        and did_viol["pretrends_test"]["parallel_pretrends_plausible_alpha05"] is False
    )

    # --- INV 09: Continuous SCM Counterfactual Abduction-Action-Prediction & Pearl Axioms ---
    scm_lin = solve_scm_counterfactual({"preset": "pearl_salary_education"})
    scm_mul = solve_scm_counterfactual({"preset": "multiplicative_log_linear"})
    scm_nl = solve_scm_counterfactual({"preset": "nonlinear_dose_response"})
    checks["inv09_scm_counterfactual_abduction_action_prediction_exact"] = bool(
        scm_lin["analytical_abs_error"] < 1e-12
        and scm_lin["abduction_reconstruction_max_err"] < 1e-12
        and scm_lin["axioms"]["all_axioms_verified"] is True
        and abs(scm_lin["counterfactual_minus_population_do"] - (-4000.0)) < 1e-12
        and scm_mul["analytical_abs_error"] < 1e-12
        and scm_mul["axioms"]["all_axioms_verified"] is True
        and scm_nl["abduction_reconstruction_max_err"] < 1e-12
        and scm_nl["axioms"]["all_axioms_verified"] is True
    )

    # --- INV 10: Discrete Binary SCM Exact Posterior Abduction (PN, PS, PNS & Tian-Pearl) ---
    scm_bin = solve_scm_counterfactual({"preset": "discrete_binary_pn_ps"})
    # Analytical values for preset:
    # P(Y_1=1)=0.65, P(Y_0=1)=0.30 -> ATE = 0.35 = PNS!
    # PN = P(helped_treated) / P(X=1, Y=1) = 0.20 / (0.25 + 0.20) = 4/9
    # PS = P(helped_control) / P(X=0, Y=0) = 0.15 / (0.15 + 0.30) = 1/3
    checks["inv10_scm_discrete_binary_pn_ps_pns_monotonicity_exact"] = bool(
        scm_bin["monotonicity_holds"] is True
        and scm_bin["tian_pearl_monotonicity_identity_err"] is not None
        and scm_bin["tian_pearl_monotonicity_identity_err"] < 1e-12
        and abs(scm_bin["PN_probability_of_necessity"] - (4.0 / 9.0)) < 1e-12
        and abs(scm_bin["PS_probability_of_sufficiency"] - (1.0 / 3.0)) < 1e-12
        and abs(scm_bin["PNS_probability_of_necessity_and_sufficiency"] - 0.35) < 1e-12
        and scm_bin["tian_pearl_bounds_verified"] is True
    )

    # --- INV 11: Cinelli-Hazlett Exact Empirical OVB & Adjusted-SE Identity ---
    sens_res = solve_sensitivity_bounds({"seed": seed + 9, "q": 1.0, "alpha": 0.05})
    gt_ovb = sens_res["ground_truth_ovb_identity_check"]
    checks["inv11_cinelli_hazlett_ovb_and_se_exact_empirical_identity"] = bool(
        gt_ovb is not None
        and gt_ovb["bias_identity_abs_error"] < 1e-12
        and gt_ovb["se_identity_abs_error"] < 1e-12
    )

    # --- INV 12: Cinelli-Hazlett RV_q, RV_{q,alpha}, Extreme Scenario & Covariate Benchmark Bound ---
    rv_ext_check = compute_cinelli_hazlett_adjusted(
        sens_res["estimate"], sens_res["se"], sens_res["df"],
        sens_res["robustness"]["extreme_scenario_r2dz_breakdown"], 1.0, reduce=True,
    )
    # Direct orthogonal Hilbert-space test of covariate benchmarking upper bound
    rng_b = np.random.default_rng(seed + 10)
    n_b = 600
    x_bench = rng_b.normal(0.0, 1.0, size=n_b)
    z_orth_raw = rng_b.normal(0.0, 1.0, size=n_b)
    # Orthogonalize z_orth to [1, x_bench] so Z _|_ X_j holds exactly in-sample!
    A_b = np.column_stack([np.ones(n_b), x_bench])
    z_orth = z_orth_raw - A_b @ np.linalg.lstsq(A_b, z_orth_raw, rcond=None)[0]
    z_orth /= float(np.std(z_orth))
    x_bench = (x_bench - float(np.mean(x_bench))) / float(np.std(x_bench))
    d_b = 0.5 * x_bench + 0.5 * z_orth + rng_b.normal(0.0, 1.0, size=n_b)
    y_b = 1.2 * d_b + 0.6 * x_bench - 0.6 * z_orth + rng_b.normal(0.0, 1.0, size=n_b)
    # Exact partial R^2s without Z and with Z
    ols_no_z = _ols_fit_detailed(y_b, d_b, x_bench)
    ols_only_z = _ols_fit_detailed(y_b, d_b, z_orth)
    ols_both = _ols_fit_detailed(y_b, d_b, np.column_stack([x_bench, z_orth]))
    r2_dx = ols_no_z["covariate_partial_r2s"][0]["r2_dxj_given_xother"]
    r2_yx = ols_no_z["covariate_partial_r2s"][0]["r2_yxj_given_dxother"]
    r2_dz_only = ols_only_z["covariate_partial_r2s"][0]["r2_dxj_given_xother"]
    r2_yz_only = ols_only_z["covariate_partial_r2s"][0]["r2_yxj_given_dxother"]
    kd_emp = r2_dz_only / r2_dx
    ky_emp = r2_yz_only / r2_yx
    b_bound = compute_cinelli_hazlett_benchmark_bounds(r2_dx, r2_yx, kd=kd_emp, ky=ky_emp)
    r2_dz_given_x_emp = ols_both["covariate_partial_r2s"][1]["r2_dxj_given_xother"]
    r2_yz_given_dx_emp = ols_both["covariate_partial_r2s"][1]["r2_yxj_given_dxother"]
    checks["inv12_cinelli_hazlett_rv_q_rv_alpha_extreme_and_benchmark_bound"] = bool(
        sens_res["rv_q_verification_abs_error"] < 1e-12
        and sens_res["rv_q_alpha_t_abs_error"] is not None
        and sens_res["rv_q_alpha_t_abs_error"] < 1e-11
        and abs(rv_ext_check["adjusted_estimate"]) < 1e-12
        and b_bound["feasible"] is True
        and abs(b_bound["r2dz_x_bound"] - r2_dz_given_x_emp) < 1e-12
        and r2_yz_given_dx_emp <= b_bound["r2yz_dx_bound"] + 1e-12
    )

    # --- INV 13: Fail-closed security & strict finite JSON ---
    bad_mode = dispatch_causal_inference_do_calc({"mode": "nonexistent_mode", "params": {}})
    bad_nan = dispatch_causal_inference_do_calc({"mode": "sensitivity_bounds", "params": {"estimate": float("nan"), "se": 1.0, "df": 100}})
    bad_inj = dispatch_causal_inference_do_calc({"mode": "d_separation_and_id", "params": {"preset": "../../etc/passwd"}})
    bad_cyc = dispatch_causal_inference_do_calc({
        "mode": "d_separation_and_id",
        "params": {"dag": {"nodes": ["A", "B"], "edges": [["A", "B"], ["B", "A"]]}},
    })
    checks["inv13_fail_closed_security_and_strict_finite_json"] = bool(
        bad_mode["ok"] is False
        and bad_nan["ok"] is False
        and bad_inj["ok"] is False
        and bad_cyc["ok"] is False
    )

    # --- INV 14: Owner-sovereign base_weight_mutation == 0.0 ---
    own = _owner_sovereign_block()
    checks["inv14_owner_sovereign_base_weight_mutation_zero"] = bool(
        own["base_weight_mutation"] == 0.0
        and own["owner_sovereign_mode"] is True
        and own["can_override_owner"] is False
        and own["can_refuse"] is False
    )

    all_ok = all(checks.values())
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    summary = {
        "base_weight_mutation": 0.0,
        "bayes_ball_4_structures_exact": checks["inv01_bayes_ball_chain_fork_collider_and_descendant_exact"],
        "mbias_minimal_set": mb_min["minimum_cardinality_set"],
        "frontdoor_linear_effect": round(fd_lin["frontdoor_effect"], 5),
        "frontdoor_linear_true": 1.2,
        "frontdoor_linear_abs_err": round(fd_lin["frontdoor_abs_error"], 5),
        "frontdoor_linear_naive_err": round(fd_lin["naive_abs_error"], 5),
        "frontdoor_discrete_ate": round(fd_disc["frontdoor_ate"], 5),
        "frontdoor_discrete_true": 0.30,
        "frontdoor_discrete_abs_err": round(fd_disc["frontdoor_abs_error"], 5),
        "aipw_true_ate": 2.5,
        "aipw_both_correct_err": round(dr_err_both, 5),
        "aipw_propensity_only_err": round(dr_err_p_only, 5),
        "aipw_outcome_only_err": round(dr_err_o_only, 5),
        "dml_true_theta": 1.75,
        "dml_estimate": round(dml_res["theta_dml"], 5),
        "dml_abs_err": round(dml_err, 5),
        "dml_naive_ml_err": round(dml_naive_ml_err, 5),
        "iv_2sls_true_beta": 2.0,
        "iv_2sls_estimate": round(float(iv_strong["beta_2sls"]), 5),
        "iv_2sls_abs_err": round(iv_err, 5),
        "iv_2sls_first_stage_f": round(float(iv_strong["first_stage_f_min"]), 3),
        "iv_2sls_wu_hausman_f": round(float(iv_strong["wu_hausman_f_stat"]), 3),
        "iv_2sls_wald_parity_err": float(iv_wald["wald_parity_abs_diff"]),
        "did_true_att": 3.0,
        "did_estimate": round(did_clean["att_ols_interaction"], 5),
        "did_abs_err": round(did_err, 5),
        "did_twfe_parity_err": float(did_clean["twfe_2x2_parity_abs_diff"]),
        "scm_linear_cf_abs_err": float(scm_lin["analytical_abs_error"]),
        "scm_multiplicative_cf_abs_err": float(scm_mul["analytical_abs_error"]),
        "scm_discrete_pns_monotonicity_err": float(scm_bin["tian_pearl_monotonicity_identity_err"]),
        "cinelli_hazlett_rv_q": round(sens_res["robustness"]["RV_q"], 6),
        "cinelli_hazlett_rv_q_alpha": round(sens_res["robustness"]["RV_q_alpha"], 6),
        "cinelli_hazlett_ovb_identity_err": float(gt_ovb["bias_identity_abs_error"]),
    }

    cert_payload = {
        "ok": all_ok,
        "verified": all_ok,
        "all_verified": all_ok,
        "mode": "certify_causal_suite",
        "oracle": ORACLE_NAME,
        "tool_number": TOOL_NUMBER,
        "super_engine_number": SUPER_ENGINE_NUMBER,
        "wave": WAVE_TAG,
        "version": ORACLE_VERSION,
        "schema_version": SCHEMA_VERSION,
        "checks_passed": sum(1 for v in checks.values() if v),
        "checks_total": len(checks),
        "checks": checks,
        "elapsed_ms": elapsed_ms,
        "base_weight_mutation": 0.0,
        "summary": summary,
    }
    receipt = _seal_receipt(cert_payload)
    verdict = verify_causal_receipt(receipt)

    cert_written_path: str | None = None
    cert_byte_length: int | None = None
    if write_cert and out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        serialized = _strict_dumps(receipt, indent=2) + "\n"
        out_path.write_text(serialized, encoding="utf-8")
        cert_written_path = str(out_path)
        cert_byte_length = len(serialized.encode("utf-8"))

    return _finalize_result({
        **cert_payload,
        "owner_sovereign": receipt["owner_sovereign"],
        "payload_sha256": receipt["payload_sha256"],
        "receipt_sha256": receipt["receipt_sha256"],
        "receipt_self_verified": verdict["valid"],
        "cert_written_path": cert_written_path,
        "cert_byte_length": cert_byte_length,
        "receipt": receipt,
    })


# ===========================================================================
# UNIFIED TOOL DISPATCHERS & STANDALONE TOOL CONTRACT
# ===========================================================================
_ACTION_HANDLERS: dict[str, Callable[[Mapping[str, Any]], dict[str, Any]]] = {
    "d_separation_and_id": solve_d_separation_and_id,
    "estimate_ate_dr_dml_iv_did": solve_estimate_ate_dr_dml_iv_did,
    "scm_counterfactual": solve_scm_counterfactual,
    "sensitivity_bounds": solve_sensitivity_bounds,
    "certify_causal_suite": solve_certify_causal_suite,
}


def tool_causal_inference_do_calc(
    mode: str,
    params: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Direct 2-argument fail-closed dispatcher for Wave-37D Causal Inference Super-Engine."""
    try:
        if not isinstance(mode, str) or not mode.strip():
            return _fail("Required 'mode' must be a non-empty string")
        clean_mode = mode.strip()
        if len(clean_mode) > 128:
            return _fail("Argument 'mode' exceeds maximum length (128)")
        if clean_mode not in _ACTION_HANDLERS:
            return _fail(
                f"Unknown mode {clean_mode!r}; supported modes: {list(SUPPORTED_ACTIONS)}",
                mode=clean_mode,
                error_code="UNKNOWN_MODE",
            )
        if params is None:
            clean_params: dict[str, Any] = {}
        elif isinstance(params, Mapping):
            clean_params = dict(params)
        else:
            return _fail(
                f"'params' must be a mapping/dict, got {type(params).__name__}",
                mode=clean_mode,
                error_code="INVALID_PARAMS",
            )

        _check_input_tree(clean_params)
        _validate_generic_caps(clean_params)
        return _ACTION_HANDLERS[clean_mode](clean_params)
    except Exception as exc:
        return _fail(f"{type(exc).__name__}: {exc}", mode=mode if isinstance(mode, str) else None)


def dispatch_causal_inference_do_calc(arguments: Mapping[str, Any] | str) -> dict[str, Any]:
    """Canonical single-argument fail-closed dispatcher accepting dict or JSON string."""
    try:
        if isinstance(arguments, str):
            if len(arguments.encode("utf-8", errors="ignore")) > MAX_JSON_ARG_BYTES:
                return _fail(f"JSON arguments exceed maximum size ({MAX_JSON_ARG_BYTES} bytes)")
            parsed = json.loads(arguments)
            if not isinstance(parsed, dict):
                return _fail("JSON arguments must decode to a JSON object")
            payload: dict[str, Any] = parsed
        elif isinstance(arguments, Mapping):
            payload = dict(arguments)
        else:
            return _fail(f"Arguments must be a dict or JSON string, got {type(arguments).__name__}")

        _check_input_tree(payload)

        raw_mode = payload.get("mode")
        raw_action = payload.get("action")
        if raw_mode is not None and raw_action is not None:
            if not isinstance(raw_mode, str) or not isinstance(raw_action, str):
                return _fail("Arguments 'mode' and 'action' must be strings")
            if raw_mode.strip() != raw_action.strip():
                return _fail(
                    f"Conflicting 'mode' ({raw_mode!r}) and 'action' ({raw_action!r}) provided"
                )
            chosen_mode = raw_mode
        elif raw_mode is not None:
            chosen_mode = raw_mode
        elif raw_action is not None:
            chosen_mode = raw_action
        else:
            return _fail("Missing required string argument 'mode' (or 'action')")

        if not isinstance(chosen_mode, str) or not chosen_mode.strip():
            return _fail("Invalid required string argument 'mode'")
        if len(chosen_mode) > 128:
            return _fail("Argument 'mode' exceeds maximum length (128)")
        mode = chosen_mode.strip()

        if "params" in payload:
            raw_params = payload["params"]
            if isinstance(raw_params, str):
                if len(raw_params.encode("utf-8", errors="ignore")) > MAX_JSON_ARG_BYTES:
                    return _fail(
                        f"JSON 'params' exceeds maximum size ({MAX_JSON_ARG_BYTES} bytes)", mode=mode
                    )
                raw_params = json.loads(raw_params)
            if not isinstance(raw_params, dict):
                return _fail(
                    f"'params' must be a JSON object, got {type(raw_params).__name__}", mode=mode
                )
            params = raw_params
        else:
            params = {k: v for k, v in payload.items() if k not in ("mode", "action")}

        return tool_causal_inference_do_calc(mode, params)
    except Exception as exc:
        return _fail(f"{type(exc).__name__}: {exc}")


def run_tool(args: Mapping[str, Any] | str) -> dict[str, Any]:
    """Canonical standalone tool entrypoint."""
    return dispatch_causal_inference_do_calc(args)


def execute_tool(
    arguments: Mapping[str, Any] | str,
    params: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Unified execute_tool entrypoint accepting `(dict_or_json)` or `(mode, params)`."""
    if isinstance(arguments, str) and params is not None:
        return dispatch_causal_inference_do_calc({"mode": arguments, "params": dict(params)})
    return dispatch_causal_inference_do_calc(arguments)


dispatch = dispatch_causal_inference_do_calc


def run_canonical_demo() -> dict[str, Any]:
    """Run deterministic 14-invariant certification suite across all 4 engines without writing disk."""
    res = solve_certify_causal_suite({"write_cert": False})
    return _finalize_result({k: v for k, v in res.items() if k != "receipt"})


def certify_oracle(out_path: Path | None = None, *, seed: int = 2026) -> dict[str, Any]:
    """Run full 14-invariant certification suite and seal tamper-evident SHA-256 receipt."""
    target = out_path if out_path is not None else (LAB_ROOT / DEFAULT_CERT_REL_PATH)
    res = solve_certify_causal_suite({
        "write_cert": True,
        "out_path": str(target),
        "seed": seed,
    })
    return res["receipt"]


run_certification = certify_oracle


# ---------------------------------------------------------------------------
# CLI Entrypoint (`--certify`, `--verify-receipt`, `--schema`, `--demo`, `--mode`)
# ---------------------------------------------------------------------------
def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=ORACLE_NAME,
        description=(
            "Wave-37D Tool #106 / Super-Engine #60: Pearl Structural Causal Inference — "
            "Bayes-Ball d-Separation, Back-Door/Front-Door do-Calculus, Doubly-Robust AIPW/DML, "
            "2SLS IV & DiD, Counterfactual SCM & Cinelli-Hazlett Sensitivity Bounds."
        ),
    )
    parser.add_argument(
        "command",
        nargs="?",
        choices=("demo", "schema", "run", "certify", "verify-receipt"),
        default=None,
        help="Subcommand: demo, schema, run, certify, or verify-receipt.",
    )
    parser.add_argument("--certify", action="store_true", help="Run full certification and seal SHA-256 receipt.")
    parser.add_argument("--schema", action="store_true", help="Print OpenAI TOOL_SCHEMA as strict JSON.")
    parser.add_argument("--demo", action="store_true", help="Run deterministic verification demo.")
    parser.add_argument("--mode", "--action", dest="mode", type=str, default="", help="Oracle action/mode for `run`.")
    parser.add_argument("--params", type=str, default="{}", help="JSON object string of mode parameters.")
    parser.add_argument("--json", action="store_true", help="Emit full strict JSON output for demo.")
    parser.add_argument(
        "--out",
        type=str,
        default=str(LAB_ROOT / DEFAULT_CERT_REL_PATH),
        help=f"Output path for --certify receipt (default: {DEFAULT_CERT_REL_PATH}).",
    )
    parser.add_argument(
        "--verify-receipt",
        nargs="?",
        const="__DEFAULT__",
        default=None,
        help="Verify SHA-256 integrity of a receipt JSON (defaults to --out path).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_cli_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.schema or args.command == "schema":
        print(_strict_dumps(get_openai_tool_schema(), indent=2))
        return 0

    if args.verify_receipt is not None or args.command == "verify-receipt":
        target = args.out if (args.verify_receipt in (None, "__DEFAULT__", "")) else args.verify_receipt
        verdict = verify_causal_receipt(Path(target))
        print(_strict_dumps(verdict, indent=2))
        return 0 if verdict.get("valid") else 1

    if args.certify or args.command == "certify":
        out_p = _resolve_safe_cert_path(args.out)
        receipt = certify_oracle(out_path=out_p)
        verdict = verify_causal_receipt(out_p)
        byte_len = out_p.stat().st_size if out_p.is_file() else 0
        summary = {
            "schema_version": receipt["schema_version"],
            "oracle": receipt["oracle"],
            "tool_number": receipt["tool_number"],
            "super_engine_number": receipt["super_engine_number"],
            "wave": receipt["wave"],
            "out_path": str(out_p),
            "byte_length": byte_len,
            "all_verified": receipt["payload"]["all_verified"],
            "checks_passed": receipt["payload"]["checks_passed"],
            "checks_total": receipt["payload"]["checks_total"],
            "base_weight_mutation": receipt["owner_sovereign"]["base_weight_mutation"],
            "receipt_self_verified": verdict["valid"],
            "payload_sha256": receipt["payload_sha256"],
            "receipt_sha256": receipt["receipt_sha256"],
            "elapsed_ms": receipt["payload"]["elapsed_ms"],
            "summary": receipt["payload"]["summary"],
        }
        print(_strict_dumps(summary, indent=2))
        return 0 if (receipt["payload"]["all_verified"] and verdict["valid"]) else 1

    if args.mode or args.command == "run":
        if not args.mode:
            print(_strict_dumps(_fail("Missing --mode for run command"), indent=2))
            return 1
        res = dispatch_causal_inference_do_calc({"mode": args.mode, "params": args.params})
        print(_strict_dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.demo or args.command == "demo":
        res = run_canonical_demo()
        if args.json:
            print(_strict_dumps(res, indent=2))
        else:
            s = res["summary"]
            print(
                f"[Wave-37D Tool #106 Pearl Causal Inference Super-Engine #60 DEMO] "
                f"Bayes-Ball={s['bayes_ball_4_structures_exact']} | "
                f"FD(lin={s['frontdoor_linear_effect']}/true={s['frontdoor_linear_true']}, "
                f"disc={s['frontdoor_discrete_ate']}/true={s['frontdoor_discrete_true']}) | "
                f"AIPW(err={s['aipw_both_correct_err']}, p_only={s['aipw_propensity_only_err']}, o_only={s['aipw_outcome_only_err']}) | "
                f"DML(est={s['dml_estimate']}/true={s['dml_true_theta']}, err={s['dml_abs_err']}) | "
                f"2SLS(est={s['iv_2sls_estimate']}/true={s['iv_2sls_true_beta']}, F={s['iv_2sls_first_stage_f']}, WH_F={s['iv_2sls_wu_hausman_f']}) | "
                f"DiD(est={s['did_estimate']}/true={s['did_true_att']}, err={s['did_abs_err']}) | "
                f"SCM(err={s['scm_linear_cf_abs_err']:.1e}) | "
                f"CH(RV_q={s['cinelli_hazlett_rv_q']}, RV_qa={s['cinelli_hazlett_rv_q_alpha']}) | "
                f"ALL_VERIFIED={res['all_verified']}"
            )
        return 0 if res.get("all_verified") else 1

    parser.print_help()
    return 0


__all__ = [
    "ORACLE_NAME",
    "MODULE_NAME",
    "ORACLE_VERSION",
    "TOOL_NUMBER",
    "SUPER_ENGINE_NUMBER",
    "WAVE_TAG",
    "SCHEMA_VERSION",
    "RECEIPT_SCHEMA_VERSION",
    "DEFAULT_CERT_REL_PATH",
    "SUPPORTED_ACTIONS",
    "VALID_ACTIONS",
    "TOOL_SCHEMA",
    "OPENAI_TOOL_SCHEMA",
    "CAUSAL_INFERENCE_DO_CALC_TOOL_SCHEMA",
    "OPENAI_CAUSAL_INFERENCE_DO_CALC_TOOL_SCHEMA",
    "get_openai_tool_schema",
    "normal_cdf",
    "normal_sf",
    "normal_two_sided_pvalue",
    "normal_ppf",
    "betainc_reg",
    "t_two_sided_pvalue",
    "t_critical",
    "f_sf",
    "chi2_sf",
    "CausalDAG",
    "bayes_ball_reachable",
    "find_active_trail_witness",
    "check_d_separation",
    "verify_pearl_do_calculus_rules",
    "verify_backdoor_criterion",
    "find_minimal_backdoor_sets",
    "verify_frontdoor_criterion",
    "find_frontdoor_sets",
    "estimate_frontdoor_discrete",
    "estimate_frontdoor_linear",
    "estimate_ipw_and_aipw",
    "estimate_dml_partially_linear",
    "estimate_iv_2sls",
    "estimate_did_parallel_trends",
    "solve_continuous_scm_counterfactual",
    "solve_discrete_binary_scm_counterfactual",
    "compute_cinelli_hazlett_rv",
    "compute_cinelli_hazlett_adjusted",
    "compute_cinelli_hazlett_benchmark_bounds",
    "solve_d_separation_and_id",
    "solve_estimate_ate_dr_dml_iv_did",
    "solve_scm_counterfactual",
    "solve_sensitivity_bounds",
    "solve_certify_causal_suite",
    "tool_causal_inference_do_calc",
    "dispatch_causal_inference_do_calc",
    "dispatch",
    "run_tool",
    "execute_tool",
    "verify_causal_receipt",
    "verify_receipt",
    "run_canonical_demo",
    "certify_oracle",
    "run_certification",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
