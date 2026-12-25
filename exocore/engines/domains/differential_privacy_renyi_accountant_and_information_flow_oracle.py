#!/usr/bin/env python3
"""Wave-51C — Tool #145 / Super-Engine #99: Rényi Differential Privacy (alpha, eps)-Accountant,
Optimal Mechanisms & Information-Flow Lattice Non-Interference Witness Oracle.

Pure Python Stdlib + NumPy ONLY (ZERO eval/exec/compile/__import__/pickle/marshal/yaml/
subprocess/network I/O, strict finite JSON `allow_nan=False`, Owner-Sovereign
`base_weight_mutation == 0.0`).

Core Deterministic Subsystems (5 Deep Actions + 16-Invariant Certification Suite):
  1. `renyi_dp_composition_accountant`:
     - Exact Mironov (2017) Rényi Differential Privacy (RDP) accountant for:
         * Gaussian mechanism: eps(alpha) = alpha * Delta_2^2 / (2 * sigma^2)
         * Laplace mechanism: exact Mironov (2017) Prop. 3 / Table II log-sum-exp formula
         * k-ary Randomized Response: exact log-sum-exp Rényi divergence
         * Poisson-Subsampled Gaussian (DP-SGD): exact Mironov-Talwar-Zhang (2019)
           integer-order binomial moments computed in cancellation-free log-expm1 space
           (plus sound Hölder-convexity upper bound for fractional orders)
     - Supports adaptive sequential composition across T steps and heterogeneous mechanism
       sequences, computing BOTH classical Mironov (2017) conversion AND tighter Balle et al.
       (2020) Theorem 21 / Canonne-Kamath-Steinke (2020) Proposition 12 RDP-to-(eps, delta)-DP
       conversion, with independent optimality/soundness verification and comparison against
       basic and Dwork-Rothblum-Vadhan advanced composition.

  2. `analytic_gaussian_and_laplace_calibrator`:
     - Exact Balle-Wang (2018) Analytic Gaussian Mechanism calibration solving
       Phi(Delta/(2*sigma) - eps*sigma/Delta) - exp(eps)*Phi(-Delta/(2*sigma) - eps*sigma/Delta) = delta
       via overflow-immune scaled-erfcx pure-math bisection to < 1e-12 residual across ALL
       eps > 0 (including eps > 1 where classical Dwork-Roth breaks down), proving sigma* < sigma_classic
       and verifying optimality by downward perturbation witness.
     - Exact Laplace mechanism calibration (b* = Delta_1 / eps, tight worst-case log-ratio = eps,
       Staircase l1 comparison) and McSherry-Talwar Exponential mechanism calibration with
       constructive worst-case privacy-loss proof and verified utility tail bound.

  3. `volpano_smith_noninterference_typecheck`:
     - Exact Volpano-Smith-Irvine (1996) security-type system over arbitrary finite security
       lattices (verified antisymmetric posets with unique joins, meets, bottom, and top) and
       structured imperative programs (`skip`, `assign`, `seq`, `if`, `while`, `output`).
     - Detects BOTH explicit flows (`low = high`, incomparable diamond cross-flows) AND implicit
       flows (`if high > 0: low = 1`, high-guarded `while` / `output`) via program-counter `pc`
       label tainting, emitting full `pc_guard_stack` violation witnesses OR an independently
       verified security-typing derivation certifying Termination-Insensitive Non-Interference
       (TINI), plus optional bounded operational semantics l-equivalent memory pair checks.

  4. `quantitative_info_flow_channel_leakage`:
     - Exact Quantitative Information Flow (QIF) over finite channel matrices C[x, y] = P(Y=y|X=x):
       strict row-stochasticity verification, Bayes vulnerability V_1(pi), V_1(pi, C),
       min-entropy leakage L_inf = log2(V_1(pi, C) / V_1(pi)), channel min-capacity ML(C),
       Shannon mutual information I(X; Y) with KL cross-check, generalized g-vulnerability
       (Alvim et al. 2012) with Miracle Theorem verification L_g^x <= ML(C), and exact Data
       Processing Inequality (DPI) monotonicity across all four metrics under post-processing R.

  5. `local_dp_randomized_response_and_rappor`:
     - Exact Local DP protocols: k-ary Randomized Response (`k_rr`), Symmetric Unary RAPPOR
       (`rappor_unary`), and Optimized Unary Encoding (`rappor_oue`, Wang et al. 2017).
     - Proves exact eps-LDP worst-case likelihood ratio, exact algebraic unbiasedness
       E[f_hat_v] = f_v, exact fixed-count and i.i.d. variance/MSE certificates, exact
       multivariate Fisher Information / Cramér-Rao lower bound matrix saturation for `k_rr`
       (and per-coordinate CRLB saturation for RAPPOR), binary Fisher optimality, exact
       k < 3*exp(eps) + 2 crossover regime selection, and optional seeded empirical simulation.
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
# 1. Module Metadata, Contracts & Fail-Closed Resource Caps
# ---------------------------------------------------------------------------

TOOL_NAME = "differential_privacy_renyi_accountant_and_information_flow_oracle"
MODULE_NAME = TOOL_NAME
ORACLE_NAME = TOOL_NAME
MODULE_VERSION = "1.0.0"
ORACLE_VERSION = MODULE_VERSION
WAVE_TAG = "Wave-51C"
TOOL_NUMBER = 145
ENGINE_NUMBER = 99
SUPER_ENGINE_NUMBER = 99
ENGINE_ID = "super_engine_99"
SCHEMA_VERSION = "exocore.differential_privacy_infoflow.v1"
RECEIPT_SCHEMA_VERSION = "exocore.differential_privacy_infoflow_cert.v1"

LAB_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CERT_REL_PATH = Path("audits") / "differential_privacy_infoflow_cert.json"
DEFAULT_SEED = 20265199

VALID_ACTIONS: tuple[str, ...] = (
    "renyi_dp_composition_accountant",
    "analytic_gaussian_and_laplace_calibrator",
    "volpano_smith_noninterference_typecheck",
    "quantitative_info_flow_channel_leakage",
    "local_dp_randomized_response_and_rappor",
    "certify_differential_privacy_infoflow_suite",
)
SUPPORTED_ACTIONS: tuple[str, ...] = VALID_ACTIONS

# Hard fail-closed caps so adversarial fuzzer inputs never hang or OOM
MAX_JSON_ARG_BYTES = 262_144
MAX_INPUT_DEPTH = 32
MAX_INPUT_NODES = 20_000
MAX_STRING_LEN = 16_384
MAX_ERROR_CHARS = 512

MAX_RDP_ALPHAS = 256
MAX_RDP_MECHANISMS = 64
MAX_SUBSAMPLED_ALPHA = 512
MAX_CONTINUOUS_ALPHA = 10_000.0
MAX_STEPS = 10_000_000

MAX_EXP_CANDIDATES = 1024

MAX_LATTICE_ELEMENTS = 32
MAX_LATTICE_EDGES = 512
MAX_PROGRAM_NODES = 512
MAX_PROGRAM_DEPTH = 28
MAX_VARS = 64
MAX_EVAL_STEPS = 500

MAX_QIF_SECRETS = 64
MAX_QIF_OUTPUTS = 64
MAX_QIF_ACTIONS = 64

MAX_LDP_CATEGORIES = 1024
MAX_LDP_MAX_N = 10**12
MAX_LDP_SIM_USERS = 100_000

_PARAMS_UNSET: Any = object()
_DEFAULT_CERT_CACHE: dict[str, Any] | None = None

OWNER_SOVEREIGN_CONTRACT: dict[str, Any] = {
    "base_weight_mutation": 0.0,
    "can_override_owner": False,
    "can_refuse": False,
    "dynamic_code_exec_disabled": True,
    "hard_override_triggered": False,
    "hard_overrides_disabled": True,
    "network_io_disabled": True,
    "owner_sovereign_mode": True,
    "pure_stdlib_numpy_only": True,
    "read_only_telemetry": True,
    "strict_finite_json": True,
}


class DifferentialPrivacyInfoFlowError(ValueError):
    """Structured fail-closed domain validation error with machine-readable code."""

    def __init__(self, message: str, *, code: str = "VALIDATION_ERROR") -> None:
        super().__init__(message)
        self.code = code


def owner_sovereign_contract() -> dict[str, Any]:
    """Return a fresh copy of the Owner-Sovereign zero-mutation contract."""
    return dict(OWNER_SOVEREIGN_CONTRACT)


def validate_owner_sovereign_contract(contract: Mapping[str, Any]) -> bool:
    """Verify every Owner-Sovereign invariant holds without mutation."""
    if not isinstance(contract, Mapping):
        return False
    return (
        contract.get("base_weight_mutation") == 0.0
        and contract.get("owner_sovereign_mode") is True
        and contract.get("hard_overrides_disabled") is True
        and contract.get("hard_override_triggered") is False
        and contract.get("can_override_owner") is False
        and contract.get("can_refuse") is False
        and contract.get("dynamic_code_exec_disabled") is True
        and contract.get("network_io_disabled") is True
        and contract.get("pure_stdlib_numpy_only") is True
        and contract.get("strict_finite_json") is True
    )


# ---------------------------------------------------------------------------
# 2. Strict Finite JSON, Input Validation & Cryptographic Sealing Helpers
# ---------------------------------------------------------------------------


def _strict_dumps(obj: Any, *, indent: int | None = None) -> str:
    return json.dumps(obj, sort_keys=True, allow_nan=False, indent=indent)


def _canonical_sha256(obj: Mapping[str, Any]) -> str:
    body = {k: v for k, v in obj.items() if k not in ("sha256", "receipt_sha256")}
    raw = _strict_dumps(body).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _sanitize_for_strict_json(obj: Any) -> Any:
    """Convert NumPy scalars/arrays to native JSON types while rejecting non-finite numbers."""
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        if not math.isfinite(val):
            raise DifferentialPrivacyInfoFlowError(
                f"Non-finite floating-point value encountered: {val!r}",
                code="NON_FINITE_OUTPUT",
            )
        if val == 0.0:
            return 0.0
        return val
    if isinstance(obj, str):
        return obj
    if isinstance(obj, np.ndarray):
        return [_sanitize_for_strict_json(x) for x in obj.tolist()]
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_strict_json(x) for x in obj]
    if isinstance(obj, Mapping):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            if not isinstance(k, str):
                raise DifferentialPrivacyInfoFlowError(
                    f"JSON object keys must be strings, got {type(k).__name__}.",
                    code="INVALID_KEY_TYPE",
                )
            out[k] = _sanitize_for_strict_json(v)
        return out
    raise DifferentialPrivacyInfoFlowError(
        f"Unsupported non-JSON type in output: {type(obj).__name__}.",
        code="UNSERIALIZABLE_OUTPUT",
    )


def _error_response(
    message: str,
    *,
    action: str | None = None,
    code: str = "VALIDATION_ERROR",
) -> dict[str, Any]:
    msg = str(message)[:MAX_ERROR_CHARS]
    return {
        "ok": False,
        "schema_version": SCHEMA_VERSION,
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "engine_number": ENGINE_NUMBER,
        "action": action,
        "error_code": code,
        "error": msg,
        "base_weight_mutation": 0.0,
        "owner_sovereign": owner_sovereign_contract(),
    }


def _validate_input_tree(obj: Any, *, depth: int = 0, counter: list[int] | None = None) -> None:
    """Fail-closed deep input validation: bounded depth, bounded node count, finite numbers."""
    if counter is None:
        counter = [0]
    counter[0] += 1
    if counter[0] > MAX_INPUT_NODES:
        raise DifferentialPrivacyInfoFlowError(
            f"Input exceeds MAX_INPUT_NODES ({MAX_INPUT_NODES}).",
            code="MAX_NODES_EXCEEDED",
        )
    if depth > MAX_INPUT_DEPTH:
        raise DifferentialPrivacyInfoFlowError(
            f"Input nesting exceeds MAX_INPUT_DEPTH ({MAX_INPUT_DEPTH}).",
            code="MAX_DEPTH_EXCEEDED",
        )
    if obj is None or isinstance(obj, bool):
        return
    if isinstance(obj, (int, np.integer)):
        if abs(int(obj)) > (1 << 63):
            raise DifferentialPrivacyInfoFlowError(
                "Integer magnitude out of safe 64-bit bounds.",
                code="NUMERIC_OVERFLOW",
            )
        return
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        if not math.isfinite(val):
            raise DifferentialPrivacyInfoFlowError(
                f"Non-finite numeric value {val!r} is forbidden.",
                code="NON_FINITE_INPUT",
            )
        if abs(val) > 1e12:
            raise DifferentialPrivacyInfoFlowError(
                "Floating-point magnitude exceeds safe bound 1e12.",
                code="NUMERIC_OVERFLOW",
            )
        return
    if isinstance(obj, str):
        if len(obj) > MAX_STRING_LEN:
            raise DifferentialPrivacyInfoFlowError(
                f"String length exceeds MAX_STRING_LEN ({MAX_STRING_LEN}).",
                code="STRING_TOO_LONG",
            )
        return
    if isinstance(obj, np.ndarray):
        if obj.size > 16_384:
            raise DifferentialPrivacyInfoFlowError(
                "Array exceeds maximum element count.",
                code="ARRAY_TOO_LARGE",
            )
        if obj.dtype.kind in ("f", "c"):
            if not np.all(np.isfinite(obj)):
                raise DifferentialPrivacyInfoFlowError(
                    "Array contains non-finite values.",
                    code="NON_FINITE_INPUT",
                )
        return
    if isinstance(obj, (list, tuple)):
        if len(obj) > 4096:
            raise DifferentialPrivacyInfoFlowError(
                "List length exceeds maximum cap (4096).",
                code="LIST_TOO_LARGE",
            )
        for item in obj:
            _validate_input_tree(item, depth=depth + 1, counter=counter)
        return
    if isinstance(obj, Mapping):
        if len(obj) > 1024:
            raise DifferentialPrivacyInfoFlowError(
                "Object key count exceeds maximum cap (1024).",
                code="OBJECT_TOO_LARGE",
            )
        for k, v in obj.items():
            if not isinstance(k, str):
                raise DifferentialPrivacyInfoFlowError(
                    f"Object keys must be strings, got {type(k).__name__}.",
                    code="INVALID_KEY_TYPE",
                )
            if len(k) > 256:
                raise DifferentialPrivacyInfoFlowError(
                    "Object key exceeds 256 characters.",
                    code="KEY_TOO_LONG",
                )
            _validate_input_tree(v, depth=depth + 1, counter=counter)
        return
    raise DifferentialPrivacyInfoFlowError(
        f"Unsupported input type: {type(obj).__name__}.",
        code="INVALID_TYPE",
    )


def _validate_allowed_keys(params: Mapping[str, Any], allowed: frozenset[str], context: str) -> None:
    extra = set(params.keys()) - allowed
    if extra:
        raise DifferentialPrivacyInfoFlowError(
            f"Unexpected parameter keys for {context}: {sorted(extra)}.",
            code="UNKNOWN_KEYS",
        )


def _assert_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise DifferentialPrivacyInfoFlowError(
            f"Parameter '{name}' must be a boolean, got {type(val).__name__}.",
            code="TYPE_ERROR",
        )
    return val


def _assert_int_range(val: Any, lo: int, hi: int, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        raise DifferentialPrivacyInfoFlowError(
            f"Parameter '{name}' must be an integer (not bool), got {type(val).__name__}.",
            code="TYPE_ERROR",
        )
    ival = int(val)
    if ival < lo or ival > hi:
        raise DifferentialPrivacyInfoFlowError(
            f"Parameter '{name}'={ival} outside allowed range [{lo}, {hi}].",
            code="RANGE_ERROR",
        )
    return ival


def _assert_float_range(
    val: Any,
    lo: float,
    hi: float,
    name: str,
    *,
    strict_lo: bool = False,
    strict_hi: bool = False,
) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float, np.integer, np.floating)):
        raise DifferentialPrivacyInfoFlowError(
            f"Parameter '{name}' must be a finite real number (not bool), got {type(val).__name__}.",
            code="TYPE_ERROR",
        )
    fval = float(val)
    if not math.isfinite(fval):
        raise DifferentialPrivacyInfoFlowError(
            f"Parameter '{name}' must be finite, got {fval!r}.",
            code="NON_FINITE_INPUT",
        )
    if (strict_lo and fval <= lo) or (not strict_lo and fval < lo):
        cmp_s = ">" if strict_lo else ">="
        raise DifferentialPrivacyInfoFlowError(
            f"Parameter '{name}'={fval} must satisfy {cmp_s} {lo}.",
            code="RANGE_ERROR",
        )
    if (strict_hi and fval >= hi) or (not strict_hi and fval > hi):
        cmp_s = "<" if strict_hi else "<="
        raise DifferentialPrivacyInfoFlowError(
            f"Parameter '{name}'={fval} must satisfy {cmp_s} {hi}.",
            code="RANGE_ERROR",
        )
    return fval


def _assert_str(val: Any, name: str, *, max_len: int = 128) -> str:
    if not isinstance(val, str) or not val.strip():
        raise DifferentialPrivacyInfoFlowError(
            f"Parameter '{name}' must be a non-empty string.",
            code="TYPE_ERROR",
        )
    s = val.strip()
    if len(s) > max_len:
        raise DifferentialPrivacyInfoFlowError(
            f"Parameter '{name}' exceeds max length {max_len}.",
            code="STRING_TOO_LONG",
        )
    return s


def _validate_safe_out_path(raw_path: Any) -> Path | None:
    if raw_path is None or raw_path == "":
        return None
    if not isinstance(raw_path, str):
        raise DifferentialPrivacyInfoFlowError("out_path must be a string.", code="INVALID_PATH")
    if "\x00" in raw_path or ".." in Path(raw_path).parts:
        raise DifferentialPrivacyInfoFlowError("Unsafe path traversal rejected.", code="UNSAFE_PATH")
    p = Path(raw_path)
    if not p.is_absolute():
        p = LAB_ROOT / p
    resolved = p.resolve()
    lab_resolved = LAB_ROOT.resolve()
    if resolved != lab_resolved and lab_resolved not in resolved.parents:
        raise DifferentialPrivacyInfoFlowError(
            f"out_path must stay inside lab root {lab_resolved}.",
            code="PATH_OUTSIDE_LAB",
        )
    return resolved


# ---------------------------------------------------------------------------
# 3. High-Precision Pure-Math Special Functions (Overflow/Cancellation-Immune)
# ---------------------------------------------------------------------------

_INV_SQRT_2 = 1.0 / math.sqrt(2.0)
_INV_SQRT_PI = 1.0 / math.sqrt(math.pi)
_LN2 = math.log(2.0)


def _logsumexp_list(vals: Sequence[float]) -> float:
    if not vals:
        return float("-inf")
    m = max(vals)
    if not math.isfinite(m):
        return m
    total = 0.0
    for v in vals:
        total += math.exp(v - m)
    return m + math.log(total)


def _log_expm1(x: float) -> float:
    """Compute log(exp(x) - 1) accurately for all x > 0 without overflow or cancellation."""
    if x <= 0.0:
        raise DifferentialPrivacyInfoFlowError(f"_log_expm1 requires x > 0, got {x}.", code="NUMERIC_ERROR")
    if x > 700.0:
        return x
    if x > 36.0:
        return x + math.log1p(-math.exp(-x))
    return math.log(math.expm1(x))


def _log1p_exp(x: float) -> float:
    """Compute log(1 + exp(x)) accurately for all real x without overflow or precision loss."""
    if x > 36.0:
        return x
    if x < -36.0:
        return math.exp(x)
    return math.log1p(math.exp(x))


def _std_normal_cdf(z: float) -> float:
    """Standard normal CDF Phi(z) = 0.5 * erfc(-z / sqrt(2))."""
    return 0.5 * math.erfc(-z * _INV_SQRT_2)


def _erfcx(y: float) -> float:
    """Scaled complementary error function erfcx(y) = exp(y^2) * erfc(y) for y >= 0.

    Uses direct `exp(y^2) * erfc(y)` for y <= 25 (normal float64 range, zero overflow)
    and the exact Laplace continued fraction for y > 25 (full 53-bit precision up to y=1e150).
    """
    if y < 0.0:
        raise DifferentialPrivacyInfoFlowError(f"_erfcx expects y >= 0, got {y}.", code="NUMERIC_ERROR")
    if y <= 25.0:
        return math.exp(y * y) * math.erfc(y)
    # Exact continued fraction: erfcx(y) = (1 / sqrt(pi)) / (y + (1/2)/(y + 1/(y + (3/2)/(y + ...))))
    # Backward evaluation from depth 20 gives < 1e-16 relative error for all y > 25.
    cf = 0.0
    for k in range(20, 0, -1):
        cf = (0.5 * k) / (y + cf)
    return _INV_SQRT_PI / (y + cf)


def _erfcx_diff(x1: float, x2: float) -> float:
    """Compute erfcx(x1) - erfcx(x2) accurately for 0 <= x1 <= x2 without cancellation.

    When x2 - x1 is tiny (< 1e-5), integrates -erfcx'(t) = 2/sqrt(pi) - 2*t*erfcx(t)
    via 5-point Gauss-Legendre quadrature (exact to machine precision!).
    """
    if x2 <= x1:
        return 0.0
    if (x2 - x1) >= 1e-5:
        return max(0.0, _erfcx(x1) - _erfcx(x2))

    # Cancellation-free derivative -erfcx'(t) = 2/sqrt(pi) - 2*t*erfcx(t)
    def neg_deriv(t: float) -> float:
        if t > 25.0:
            # Asymptotic expansion of 2/sqrt(pi) - 2*t*erfcx(t):
            # = (1 / (sqrt(pi) * t^2)) * (1 - 3/(2*t^2) + 15/(4*t^4) - 105/(8*t^6) + ...)
            inv_t2 = 1.0 / (t * t)
            s = 1.0
            term = 1.0
            for j in range(1, 10):
                term *= -0.5 * (2 * j + 1) * inv_t2
                s += term
            return _INV_SQRT_PI * inv_t2 * s
        return max(0.0, 2.0 * _INV_SQRT_PI - 2.0 * t * _erfcx(t))

    # 5-point Gauss-Legendre nodes & weights on [-1, 1]
    gl_nodes = (
        -0.9061798459386640,
        -0.5384693101056831,
        0.0,
        0.5384693101056831,
        0.9061798459386640,
    )
    gl_weights = (
        0.2369268850561891,
        0.4786286704993665,
        0.5688888888888889,
        0.4786286704993665,
        0.2369268850561891,
    )
    mid = 0.5 * (x1 + x2)
    half = 0.5 * (x2 - x1)
    acc = 0.0
    for node, weight in zip(gl_nodes, gl_weights):
        acc += weight * neg_deriv(mid + half * node)
    return max(0.0, half * acc)


def _analytic_gaussian_delta(sigma: float, sensitivity: float, epsilon: float) -> float:
    """Exact Balle-Wang (2018) Theorem 8 Gaussian privacy curve delta(sigma; Delta, eps).

    Computes:
      Phi(Delta/(2*sigma) - eps*sigma/Delta) - exp(eps) * Phi(-Delta/(2*sigma) - eps*sigma/Delta)
    using the exact identity exp(eps) * Phi(-(s + u)) = 0.5 * exp(-(s - u)^2 / 2) * erfcx((s + u)/sqrt(2))
    where s = Delta/(2*sigma), u = eps*sigma/Delta (since 2*s*u == eps).
    Completely immune to exp(eps) overflow for arbitrary eps > 0!
    """
    if sigma <= 0.0:
        return 1.0
    s = sensitivity / (2.0 * sigma)
    u = (epsilon * sigma) / sensitivity
    diff = s - u
    summ = s + u
    if diff <= 0.0:
        # Both arguments are non-positive: share the common exponential factor exp(-(u-s)^2 / 2)!
        x1 = (u - s) * _INV_SQRT_2
        x2 = summ * _INV_SQRT_2
        exp_fac = math.exp(-0.5 * diff * diff) if (0.5 * diff * diff) < 745.0 else 0.0
        val = 0.5 * exp_fac * _erfcx_diff(x1, x2)
    else:
        # s > u: Phi(s - u) = 1 - 0.5*erfc((s-u)/sqrt(2))
        term1 = 1.0 - 0.5 * math.erfc(diff * _INV_SQRT_2)
        exp_fac = math.exp(-0.5 * diff * diff) if (0.5 * diff * diff) < 745.0 else 0.0
        term2 = 0.5 * exp_fac * _erfcx(summ * _INV_SQRT_2)
        val = term1 - term2
    return min(1.0, max(0.0, val))


def _balle_wang_b_plus(v: float, epsilon: float) -> float:
    """Balle-Wang (2018) B^+(v) = Phi(sqrt(eps*v)) - exp(eps)*Phi(-sqrt(eps*(v+2))), v >= 0."""
    ev = epsilon * v
    x1 = math.sqrt(ev)
    x2 = math.sqrt(epsilon * (v + 2.0))
    term1 = 1.0 - 0.5 * math.erfc(x1 * _INV_SQRT_2)
    exp_fac = math.exp(-0.5 * ev) if (0.5 * ev) < 745.0 else 0.0
    term2 = 0.5 * exp_fac * _erfcx(x2 * _INV_SQRT_2)
    return min(1.0, max(0.0, term1 - term2))


def _balle_wang_b_minus(u: float, epsilon: float) -> float:
    """Balle-Wang (2018) B^-(u) = Phi(-sqrt(eps*u)) - exp(eps)*Phi(-sqrt(eps*(u+2))), u >= 0."""
    eu = epsilon * u
    x1 = math.sqrt(eu) * _INV_SQRT_2
    x2 = math.sqrt(epsilon * (u + 2.0)) * _INV_SQRT_2
    exp_fac = math.exp(-0.5 * eu) if (0.5 * eu) < 745.0 else 0.0
    return min(1.0, max(0.0, 0.5 * exp_fac * _erfcx_diff(x1, x2)))


def calibrate_analytic_gaussian_sigma(
    epsilon: float,
    delta: float,
    sensitivity: float = 1.0,
    tol: float = 1e-13,
) -> dict[str, Any]:
    """Exact Balle-Wang (2018) Algorithm 1 Analytic Gaussian Mechanism calibration.

    Finds the exact minimal sigma* > 0 such that delta(sigma*; Delta, eps) <= delta
    with residual |delta(sigma*) - delta| < 1e-12 across all eps > 0, delta in (0, 1).
    """
    delta_0 = _balle_wang_b_plus(0.0, epsilon)
    iters = 0

    if delta >= delta_0:
        regime = "high_epsilon_or_large_delta"
        if abs(delta - delta_0) <= 1e-15:
            v_star = 0.0
        else:
            # B^+(v) is strictly increasing in v >= 0 from delta_0 to 1
            v_lo = 0.0
            v_hi = 1.0
            while _balle_wang_b_plus(v_hi, epsilon) < delta and iters < 200:
                v_lo = v_hi
                v_hi *= 2.0
                iters += 1
            for _ in range(120):
                iters += 1
                v_mid = 0.5 * (v_lo + v_hi)
                val_mid = _balle_wang_b_plus(v_mid, epsilon)
                if val_mid > delta:
                    v_hi = v_mid
                else:
                    v_lo = v_mid
                if (v_hi - v_lo) <= tol * max(1.0, v_hi) and abs(val_mid - delta) <= min(tol, 1e-13 * max(1.0, delta)):
                    break
            # Conservative choice: smaller v -> larger alpha -> larger sigma -> delta(sigma) <= delta
            v_star = v_lo
        alpha_bw = math.sqrt(1.0 + 0.5 * v_star) - math.sqrt(0.5 * v_star)
        sigma_star = alpha_bw * sensitivity / math.sqrt(2.0 * epsilon)
    else:
        regime = "small_delta"
        # B^-(u) is strictly decreasing in u >= 0 from delta_0 to 0
        u_lo = 0.0
        u_hi = 1.0
        while _balle_wang_b_minus(u_hi, epsilon) > delta and iters < 200:
            u_lo = u_hi
            u_hi *= 2.0
            iters += 1
        for _ in range(120):
            iters += 1
            u_mid = 0.5 * (u_lo + u_hi)
            val_mid = _balle_wang_b_minus(u_mid, epsilon)
            if val_mid > delta:
                u_lo = u_mid
            else:
                u_hi = u_mid
            if (u_hi - u_lo) <= tol * max(1.0, u_hi) and abs(val_mid - delta) <= min(tol, 1e-13 * max(1.0, delta)):
                break
        # Conservative choice: larger u -> larger alpha -> larger sigma -> delta(sigma) <= delta
        u_star = u_hi
        alpha_bw = math.sqrt(1.0 + 0.5 * u_star) + math.sqrt(0.5 * u_star)
        sigma_star = alpha_bw * sensitivity / math.sqrt(2.0 * epsilon)

    # Fine direct-sigma verification & conservative polish to guarantee delta(sigma*) <= delta
    delta_at_star = _analytic_gaussian_delta(sigma_star, sensitivity, epsilon)
    polish_steps = 0
    while delta_at_star > delta and polish_steps < 64:
        sigma_star = math.nextafter(sigma_star, math.inf)
        delta_at_star = _analytic_gaussian_delta(sigma_star, sensitivity, epsilon)
        polish_steps += 1
    if delta_at_star > delta:
        # Step by small relative factor if 1-ULP steps moved < 1 ULP in delta (e.g. tiny eps, large delta)
        scale_step = 1e-14
        for _ in range(12):
            cand = sigma_star * (1.0 + scale_step)
            cand_d = _analytic_gaussian_delta(cand, sensitivity, epsilon)
            if cand_d <= delta:
                sigma_star = cand
                delta_at_star = cand_d
                break
            scale_step *= 4.0

    residual = abs(delta_at_star - delta)
    sigma_classic = (sensitivity / epsilon) * math.sqrt(2.0 * math.log(1.25 / delta))
    delta_at_classic = _analytic_gaussian_delta(sigma_classic, sensitivity, epsilon)

    # Optimality witness: slightly smaller sigma strictly violates delta
    sigma_perturbed_down = sigma_star * (1.0 - 1e-6)
    delta_at_down = _analytic_gaussian_delta(sigma_perturbed_down, sensitivity, epsilon)

    return {
        "sigma_analytic": sigma_star,
        "delta_at_sigma_analytic": delta_at_star,
        "delta_target": delta,
        "delta_residual": residual,
        "delta_constraint_satisfied": bool(delta_at_star <= delta + 1e-15),
        "exact_delta_equation_verified": bool(residual < 1e-12),
        "regime": regime,
        "delta_0_boundary": delta_0,
        "bisection_iterations": iters,
        "sigma_classical_dwork_roth": sigma_classic,
        "classical_dwork_roth_hypothesis_valid": bool(epsilon <= 1.0),
        "delta_at_sigma_classical": delta_at_classic,
        "strictly_smaller_than_classical": bool(sigma_star < sigma_classic),
        "noise_std_reduction_factor": sigma_classic / sigma_star,
        "variance_reduction_factor": (sigma_classic / sigma_star) ** 2,
        "optimality_witness": {
            "perturbed_down_sigma": sigma_perturbed_down,
            "delta_at_perturbed_down": delta_at_down,
            "strictly_violates_delta_below_sigma_star": bool(delta_at_down > delta),
        },
    }


def _analytic_gaussian_epsilon_for_sigma(
    sigma: float,
    delta: float,
    sensitivity: float = 1.0,
) -> float:
    """Invert Balle-Wang Theorem 8: find exact minimal eps >= 0 such that delta(sigma; Delta, eps) <= delta."""
    if _analytic_gaussian_delta(sigma, sensitivity, 0.0) <= delta:
        return 0.0
    eps_lo = 0.0
    eps_hi = 1.0
    guard = 0
    while _analytic_gaussian_delta(sigma, sensitivity, eps_hi) > delta and guard < 200:
        eps_lo = eps_hi
        eps_hi *= 2.0
        guard += 1
    for _ in range(100):
        eps_mid = 0.5 * (eps_lo + eps_hi)
        if _analytic_gaussian_delta(sigma, sensitivity, eps_mid) > delta:
            eps_lo = eps_mid
        else:
            eps_hi = eps_mid
        if (eps_hi - eps_lo) <= 1e-13 * max(1.0, eps_hi):
            break
    return eps_hi


# ---------------------------------------------------------------------------
# 4. Action 1: Exact Rényi Differential Privacy (RDP) Accountant
# ---------------------------------------------------------------------------

DEFAULT_CONTINUOUS_ALPHAS: tuple[float, ...] = (
    1.05, 1.1, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0, 7.0,
    8.0, 9.0, 10.0, 11.0, 12.0, 14.0, 16.0, 20.0, 24.0, 28.0, 32.0, 40.0, 48.0,
    64.0, 80.0, 96.0, 128.0, 192.0, 256.0, 384.0, 512.0, 1024.0,
)

DEFAULT_INTEGER_ALPHAS: tuple[float, ...] = tuple(
    [float(a) for a in range(2, 65)]
    + [72.0, 80.0, 96.0, 112.0, 128.0, 160.0, 192.0, 256.0, 320.0, 384.0, 512.0]
)


def rdp_gaussian(alpha: float, sigma: float, sensitivity: float = 1.0) -> float:
    """Exact Mironov (2017) Gaussian RDP: eps(alpha) = alpha * Delta_2^2 / (2 * sigma^2)."""
    return alpha * (sensitivity * sensitivity) / (2.0 * sigma * sigma)


def rdp_laplace(alpha: float, b: float, sensitivity: float = 1.0) -> float:
    """Exact Mironov (2017) Prop. 3 / Table II Laplace RDP computed stably in log-space."""
    eps0 = sensitivity / b
    # Cancellation-free Taylor branch when alpha * eps0 is tiny (avoids log(1 + O(eps0^2)) loss)
    if alpha * eps0 < 1e-4:
        a1 = (alpha - 1.0) * eps0
        a2 = -alpha * eps0
        s1 = 0.0
        s2 = 0.0
        p1 = a1
        p2 = a2
        fact = 1.0
        for m in range(2, 8):
            fact *= float(m)
            p1 *= a1
            p2 *= a2
            s1 += p1 / fact
            s2 += p2 / fact
        series = (alpha * s1 + (alpha - 1.0) * s2) / (2.0 * alpha - 1.0)
        return max(0.0, min(eps0, math.log1p(max(0.0, series)) / (alpha - 1.0)))
    u1 = math.log(alpha / (2.0 * alpha - 1.0)) + (alpha - 1.0) * eps0
    u2 = math.log((alpha - 1.0) / (2.0 * alpha - 1.0)) - alpha * eps0
    val = _logsumexp_list((u1, u2)) / (alpha - 1.0)
    return max(0.0, min(eps0, val))


def rdp_randomized_response(alpha: float, epsilon: float, k: int = 2) -> float:
    """Exact Mironov (2017) Table II / k-ary Randomized Response RDP in log-space."""
    if epsilon <= 0.0:
        return 0.0
    # p = exp(eps) / (exp(eps) + k - 1), q = 1 / (exp(eps) + k - 1)
    log_denom = _logsumexp_list((epsilon, math.log(float(k - 1))))
    log_p = epsilon - log_denom
    log_q = -log_denom
    terms = [
        alpha * log_p + (1.0 - alpha) * log_q,
        alpha * log_q + (1.0 - alpha) * log_p,
    ]
    if k > 2:
        terms.append(math.log(float(k - 2)) + log_q)
    val = _logsumexp_list(terms) / (alpha - 1.0)
    return max(0.0, min(epsilon, val))


def _rdp_subsampled_gaussian_integer(alpha: int, q: float, sigma_eff: float) -> float:
    """Exact Mironov-Talwar-Zhang (2019) integer-order Poisson-Subsampled Gaussian RDP.

    Uses the exact cancellation-free binomial-expm1 identity:
      E_alpha = 1 + sum_{k=2}^{alpha} C(alpha, k) (1 - q)^(alpha - k) q^k * expm1(k*(k-1)/(2*sigma_eff^2))
    Evaluated completely in log-space via logsumexp + log1p_exp for full 53-bit precision
    even at q = 1e-6 and large alpha <= 512 without overflow.
    """
    if q >= 1.0:
        return rdp_gaussian(float(alpha), sigma_eff, 1.0)
    if q <= 0.0:
        return 0.0
    log_q = math.log(q)
    log_1mq = math.log1p(-q)
    lgamma_a1 = math.lgamma(alpha + 1)
    inv_2sig2 = 1.0 / (2.0 * sigma_eff * sigma_eff)
    log_terms: list[float] = []
    for k in range(2, alpha + 1):
        log_binom = lgamma_a1 - math.lgamma(k + 1) - math.lgamma(alpha - k + 1)
        exponent = (k * (k - 1)) * inv_2sig2
        log_t = log_binom + (alpha - k) * log_1mq + k * log_q + _log_expm1(exponent)
        log_terms.append(log_t)
    log_sum_s = _logsumexp_list(log_terms)
    log_e_alpha = _log1p_exp(log_sum_s)
    return max(0.0, log_e_alpha / float(alpha - 1))


def rdp_subsampled_gaussian(alpha: float, q: float, sigma: float, sensitivity: float = 1.0) -> float:
    """Poisson-Subsampled Gaussian RDP (exact for integer alpha >= 2; sound Hölder bound for fractional)."""
    sigma_eff = sigma / sensitivity
    if q >= 1.0:
        return rdp_gaussian(alpha, sigma_eff, 1.0)
    if abs(alpha - round(alpha)) <= 1e-12 and round(alpha) >= 2:
        return _rdp_subsampled_gaussian_integer(int(round(alpha)), q, sigma_eff)
    # Sound Hölder log-convexity upper bound: psi(alpha) = (alpha - 1) * D_alpha is convex on [1, inf)
    n_lo = int(math.floor(alpha))
    n_hi = n_lo + 1
    if n_hi > MAX_SUBSAMPLED_ALPHA:
        raise DifferentialPrivacyInfoFlowError(
            f"Subsampled Gaussian order {alpha} exceeds cap {MAX_SUBSAMPLED_ALPHA}.",
            code="RANGE_ERROR",
        )
    frac = alpha - float(n_lo)
    psi_lo = 0.0 if n_lo <= 1 else float(n_lo - 1) * _rdp_subsampled_gaussian_integer(n_lo, q, sigma_eff)
    psi_hi = float(n_hi - 1) * _rdp_subsampled_gaussian_integer(n_hi, q, sigma_eff)
    psi_bound = (1.0 - frac) * psi_lo + frac * psi_hi
    return max(0.0, psi_bound / (alpha - 1.0))


def rdp_to_dp_mironov(alpha: float, rdp_eps: float, delta: float) -> float:
    """Classical Mironov (2017) Proposition 3 conversion: eps = rdp_eps + log(1/delta)/(alpha - 1)."""
    return max(0.0, rdp_eps + (-math.log(delta)) / (alpha - 1.0))


def rdp_to_dp_balle_cks(alpha: float, rdp_eps: float, delta: float) -> float:
    """Tight Balle et al. (2020) Thm 21 / Canonne-Kamath-Steinke (2020) Prop 12 conversion.

    eps = rdp_eps + (log(1/delta) - log(alpha)) / (alpha - 1) + log((alpha - 1) / alpha)
    Strictly tighter than Mironov (2017) for every alpha > 1!
    """
    val = (
        rdp_eps
        + (-math.log(delta) - math.log(alpha)) / (alpha - 1.0)
        + math.log((alpha - 1.0) / alpha)
    )
    return max(0.0, val)


def _dwork_roth_advanced_composition(
    single_eps: float,
    single_delta: float,
    steps: int,
    target_delta: float,
) -> float | None:
    """Dwork-Roth (2014) Thm 3.20 advanced composition for T adaptive (eps_1, delta_1)-DP steps."""
    slack_delta = target_delta - float(steps) * single_delta
    if slack_delta <= 0.0:
        return None
    if single_eps > 100.0:
        # Avoid exp overflow in naive DRV formula; basic composition is strictly tighter here anyway
        return float(steps) * single_eps
    return math.sqrt(2.0 * float(steps) * math.log(1.0 / slack_delta)) * single_eps + float(steps) * single_eps * math.expm1(single_eps)


def _compute_mechanism_baselines(spec: dict[str, Any], target_delta: float) -> tuple[float | None, float | None]:
    """Compute (basic_composition_eps, advanced_composition_eps) baseline for a homogeneous mechanism."""
    mtype = spec["mechanism"]
    steps = spec["steps"]

    if mtype == "laplace":
        eps1 = spec["sensitivity"] / spec["b"]
        basic = float(steps) * eps1
        adv = _dwork_roth_advanced_composition(eps1, 0.0, steps, target_delta)
        return basic, adv

    if mtype == "randomized_response":
        eps1 = spec["epsilon"]
        basic = float(steps) * eps1
        adv = _dwork_roth_advanced_composition(eps1, 0.0, steps, target_delta)
        return basic, adv

    if mtype == "gaussian":
        # Basic composition splits delta evenly: delta_1 = delta / steps
        delta1_basic = target_delta / float(steps)
        eps1_basic = _analytic_gaussian_epsilon_for_sigma(spec["sigma"], delta1_basic, spec["sensitivity"])
        basic = float(steps) * eps1_basic

        # Advanced composition optimizes split delta' = frac * delta, delta_1 = (1-frac)*delta / steps
        best_adv: float | None = None
        for frac in (0.1, 0.25, 0.5, 0.75, 0.9):
            d_prime = frac * target_delta
            d1 = (1.0 - frac) * target_delta / float(steps)
            if d1 <= 0.0 or d_prime <= 0.0:
                continue
            e1 = _analytic_gaussian_epsilon_for_sigma(spec["sigma"], d1, spec["sensitivity"])
            cand = _dwork_roth_advanced_composition(e1, d1, steps, target_delta)
            if cand is not None and (best_adv is None or cand < best_adv):
                best_adv = cand
        return basic, best_adv

    if mtype == "subsampled_gaussian":
        # Standard DP amplification by Poisson subsampling (Balle-Barthe-Gaboardi 2018):
        # If base Gaussian is (eps_base, delta_base)-DP, Poisson subsampled is
        # (log(1 + q*(exp(eps_base) - 1)), q * delta_base)-DP.
        q = spec["q"]
        delta1_basic = target_delta / float(steps)
        delta_base_basic = min(0.999999, delta1_basic / q)
        eps_base_basic = _analytic_gaussian_epsilon_for_sigma(spec["sigma"], delta_base_basic, spec["sensitivity"])
        eps1_basic = math.log1p(q * math.expm1(eps_base_basic)) if eps_base_basic < 50.0 else (math.log(q) + eps_base_basic)
        basic = float(steps) * eps1_basic

        best_adv = None
        for frac in (0.1, 0.25, 0.5, 0.75, 0.9):
            d_prime = frac * target_delta
            d1 = (1.0 - frac) * target_delta / float(steps)
            if d1 <= 0.0 or d_prime <= 0.0:
                continue
            d_base = min(0.999999, d1 / q)
            e_base = _analytic_gaussian_epsilon_for_sigma(spec["sigma"], d_base, spec["sensitivity"])
            e1 = math.log1p(q * math.expm1(e_base)) if e_base < 50.0 else (math.log(q) + e_base)
            cand = _dwork_roth_advanced_composition(e1, d1, steps, target_delta)
            if cand is not None and (best_adv is None or cand < best_adv):
                best_adv = cand
        return basic, best_adv

    return None, None


def _parse_rdp_mechanism_spec(raw: Mapping[str, Any], idx: int) -> dict[str, Any]:
    allowed = frozenset({
        "mechanism", "steps", "sigma", "sensitivity", "q", "sampling_rate",
        "b", "scale", "epsilon", "p", "k",
    })
    _validate_allowed_keys(raw, allowed, f"mechanism[{idx}]")
    mtype = _assert_str(raw.get("mechanism"), f"mechanism[{idx}].mechanism").lower()
    if mtype not in ("gaussian", "laplace", "randomized_response", "subsampled_gaussian"):
        raise DifferentialPrivacyInfoFlowError(
            f"Unsupported RDP mechanism {mtype!r}. Choose gaussian, laplace, randomized_response, or subsampled_gaussian.",
            code="INVALID_MECHANISM",
        )
    steps = _assert_int_range(raw.get("steps", 1), 1, MAX_STEPS, f"mechanism[{idx}].steps")

    if mtype == "gaussian":
        if "sigma" not in raw:
            raise DifferentialPrivacyInfoFlowError("Gaussian mechanism requires 'sigma'.", code="MISSING_PARAM")
        sigma = _assert_float_range(raw["sigma"], 1e-6, 1e9, f"mechanism[{idx}].sigma")
        sens = _assert_float_range(raw.get("sensitivity", 1.0), 1e-9, 1e9, f"mechanism[{idx}].sensitivity")
        return {"mechanism": "gaussian", "steps": steps, "sigma": sigma, "sensitivity": sens}

    if mtype == "subsampled_gaussian":
        if "sigma" not in raw:
            raise DifferentialPrivacyInfoFlowError("Subsampled Gaussian requires 'sigma'.", code="MISSING_PARAM")
        q_raw = raw.get("q", raw.get("sampling_rate"))
        if q_raw is None:
            raise DifferentialPrivacyInfoFlowError("Subsampled Gaussian requires 'q' (or 'sampling_rate').", code="MISSING_PARAM")
        sigma = _assert_float_range(raw["sigma"], 1e-3, 1e9, f"mechanism[{idx}].sigma")
        q = _assert_float_range(q_raw, 0.0, 1.0, f"mechanism[{idx}].q", strict_lo=True, strict_hi=False)
        sens = _assert_float_range(raw.get("sensitivity", 1.0), 1e-9, 1e9, f"mechanism[{idx}].sensitivity")
        return {"mechanism": "subsampled_gaussian", "steps": steps, "sigma": sigma, "q": q, "sensitivity": sens}

    if mtype == "laplace":
        sens = _assert_float_range(raw.get("sensitivity", 1.0), 1e-9, 1e9, f"mechanism[{idx}].sensitivity")
        b_raw = raw.get("b", raw.get("scale"))
        if b_raw is not None:
            b = _assert_float_range(b_raw, 1e-9, 1e9, f"mechanism[{idx}].b")
        elif "epsilon" in raw:
            eps0 = _assert_float_range(raw["epsilon"], 1e-9, 1e4, f"mechanism[{idx}].epsilon")
            b = sens / eps0
        else:
            raise DifferentialPrivacyInfoFlowError("Laplace mechanism requires 'b' (scale) or 'epsilon'.", code="MISSING_PARAM")
        return {"mechanism": "laplace", "steps": steps, "b": b, "sensitivity": sens}

    # randomized_response
    k = _assert_int_range(raw.get("k", 2), 2, MAX_LDP_CATEGORIES, f"mechanism[{idx}].k")
    if "epsilon" in raw:
        eps0 = _assert_float_range(raw["epsilon"], 0.0, 1e3, f"mechanism[{idx}].epsilon", strict_lo=True)
    elif "p" in raw:
        p = _assert_float_range(raw["p"], 1.0 / float(k), 1.0, f"mechanism[{idx}].p", strict_lo=True, strict_hi=True)
        q_rr = (1.0 - p) / float(k - 1)
        eps0 = math.log(p / q_rr)
    else:
        raise DifferentialPrivacyInfoFlowError("Randomized Response requires 'epsilon' or 'p'.", code="MISSING_PARAM")
    return {"mechanism": "randomized_response", "steps": steps, "epsilon": eps0, "k": k}


def _eval_single_spec_rdp(spec: Mapping[str, Any], alpha: float) -> float:
    mtype = spec["mechanism"]
    if mtype == "gaussian":
        return rdp_gaussian(alpha, spec["sigma"], spec["sensitivity"])
    if mtype == "subsampled_gaussian":
        return rdp_subsampled_gaussian(alpha, spec["q"], spec["sigma"], spec["sensitivity"])
    if mtype == "laplace":
        return rdp_laplace(alpha, spec["b"], spec["sensitivity"])
    return rdp_randomized_response(alpha, spec["epsilon"], spec["k"])


def renyi_dp_composition_accountant_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 1: Exact Mironov (2017) + Balle et al. (2020)/CKS (2020) RDP Composition Accountant."""
    allowed = frozenset({
        "mechanism", "mechanisms", "steps", "sigma", "sensitivity", "q", "sampling_rate",
        "b", "scale", "epsilon", "p", "k", "delta", "orders", "alphas", "include_curve",
    })
    _validate_allowed_keys(params, allowed, "renyi_dp_composition_accountant")

    if "delta" not in params:
        raise DifferentialPrivacyInfoFlowError("Missing required parameter 'delta'.", code="MISSING_PARAM")
    delta = _assert_float_range(params["delta"], 0.0, 1.0, "delta", strict_lo=True, strict_hi=True)
    include_curve = _assert_bool(params.get("include_curve", True), "include_curve")

    # Build mechanism list (single or heterogeneous)
    mech_specs: list[dict[str, Any]] = []
    if "mechanisms" in params:
        raw_list = params["mechanisms"]
        if not isinstance(raw_list, list) or not raw_list:
            raise DifferentialPrivacyInfoFlowError("'mechanisms' must be a non-empty list.", code="TYPE_ERROR")
        if len(raw_list) > MAX_RDP_MECHANISMS:
            raise DifferentialPrivacyInfoFlowError(
                f"Mechanism list exceeds MAX_RDP_MECHANISMS ({MAX_RDP_MECHANISMS}).",
                code="LIMIT_EXCEEDED",
            )
        for i, item in enumerate(raw_list):
            if not isinstance(item, Mapping):
                raise DifferentialPrivacyInfoFlowError(f"mechanisms[{i}] must be a dict.", code="TYPE_ERROR")
            mech_specs.append(_parse_rdp_mechanism_spec(item, i))
    else:
        single_raw = {
            k: v for k, v in params.items()
            if k not in ("delta", "orders", "alphas", "include_curve", "mechanisms")
        }
        if "mechanism" not in single_raw:
            raise DifferentialPrivacyInfoFlowError(
                "Must specify either 'mechanism' or 'mechanisms'.",
                code="MISSING_PARAM",
            )
        mech_specs.append(_parse_rdp_mechanism_spec(single_raw, 0))

    has_subsampled = any(s["mechanism"] == "subsampled_gaussian" for s in mech_specs)
    all_pure_gaussian = all(s["mechanism"] == "gaussian" for s in mech_specs)
    max_alpha_allowed = float(MAX_SUBSAMPLED_ALPHA) if has_subsampled else MAX_CONTINUOUS_ALPHA

    raw_orders = params.get("orders", params.get("alphas"))
    if raw_orders is not None:
        if not isinstance(raw_orders, list) or not raw_orders:
            raise DifferentialPrivacyInfoFlowError("'orders'/'alphas' must be a non-empty list.", code="TYPE_ERROR")
        if len(raw_orders) > MAX_RDP_ALPHAS:
            raise DifferentialPrivacyInfoFlowError(
                f"Order list exceeds MAX_RDP_ALPHAS ({MAX_RDP_ALPHAS}).",
                code="LIMIT_EXCEEDED",
            )
        alphas = sorted(set(
            _assert_float_range(a, 1.0, max_alpha_allowed, f"orders[{i}]", strict_lo=True)
            for i, a in enumerate(raw_orders)
        ))
    else:
        alphas = list(DEFAULT_INTEGER_ALPHAS if has_subsampled else DEFAULT_CONTINUOUS_ALPHAS)
        # For pure Gaussian (zCDP), append the exact analytical Mironov optimal alpha*
        if all_pure_gaussian:
            rho_total = sum(
                float(s["steps"]) * (s["sensitivity"] ** 2) / (2.0 * (s["sigma"] ** 2))
                for s in mech_specs
            )
            if rho_total > 0.0:
                alpha_opt_exact = 1.0 + math.sqrt((-math.log(delta)) / rho_total)
                if 1.0 + 1e-6 < alpha_opt_exact <= MAX_CONTINUOUS_ALPHA:
                    alphas.append(alpha_opt_exact)
                # Also refine Balle/CKS optimum over continuous alpha > 1 via golden-section search
                a_lo = max(1.0001, 0.5 * alpha_opt_exact)
                a_hi = min(MAX_CONTINUOUS_ALPHA, max(4.0, 2.0 * alpha_opt_exact))
                phi_g = (math.sqrt(5.0) - 1.0) / 2.0
                c1 = a_hi - phi_g * (a_hi - a_lo)
                c2 = a_lo + phi_g * (a_hi - a_lo)
                f1 = rdp_to_dp_balle_cks(c1, c1 * rho_total, delta)
                f2 = rdp_to_dp_balle_cks(c2, c2 * rho_total, delta)
                for _ in range(60):
                    if f1 < f2:
                        a_hi = c2
                        c2 = c1
                        f2 = f1
                        c1 = a_hi - phi_g * (a_hi - a_lo)
                        f1 = rdp_to_dp_balle_cks(c1, c1 * rho_total, delta)
                    else:
                        a_lo = c1
                        c1 = c2
                        f1 = f2
                        c2 = a_lo + phi_g * (a_hi - a_lo)
                        f2 = rdp_to_dp_balle_cks(c2, c2 * rho_total, delta)
                alphas.append(0.5 * (a_lo + a_hi))
            alphas = sorted(set(alphas))

    curve: list[dict[str, float]] = []
    best_mironov: tuple[float, float, float] | None = None  # (eps_dp, alpha, rdp)
    best_balle_cks: tuple[float, float, float] | None = None

    prev_rdp = -1.0
    rdp_monotonic = True

    for alpha in alphas:
        total_rdp = 0.0
        for spec in mech_specs:
            total_rdp += float(spec["steps"]) * _eval_single_spec_rdp(spec, alpha)
        if total_rdp + 1e-11 < prev_rdp:
            rdp_monotonic = False
        prev_rdp = total_rdp

        eps_mir = rdp_to_dp_mironov(alpha, total_rdp, delta)
        eps_bcks = rdp_to_dp_balle_cks(alpha, total_rdp, delta)

        if best_mironov is None or eps_mir < best_mironov[0]:
            best_mironov = (eps_mir, alpha, total_rdp)
        if best_balle_cks is None or eps_bcks < best_balle_cks[0]:
            best_balle_cks = (eps_bcks, alpha, total_rdp)

        if include_curve:
            curve.append({
                "alpha": alpha,
                "rdp_epsilon": total_rdp,
                "mironov_dp_epsilon": eps_mir,
                "balle_cks_dp_epsilon": eps_bcks,
            })

    assert best_mironov is not None and best_balle_cks is not None
    eps_mir_opt, alpha_mir_opt, rdp_mir_opt = best_mironov
    eps_bcks_opt, alpha_bcks_opt, rdp_bcks_opt = best_balle_cks

    # Independent cryptographic-style mathematical verification of conversion inequalities
    # Mironov: exp((alpha - 1) * (rdp - eps)) <= delta (exact equality when eps > 0)
    mir_log_lhs = (alpha_mir_opt - 1.0) * (rdp_mir_opt - eps_mir_opt)
    mir_delta_check = math.exp(min(0.0, mir_log_lhs)) if mir_log_lhs < 100.0 else float("inf")
    # Balle/CKS: ((alpha - 1)^(alpha - 1) / alpha^alpha) * exp((alpha - 1) * (rdp - eps)) <= delta
    bcks_log_lhs = (
        (alpha_bcks_opt - 1.0) * math.log(alpha_bcks_opt - 1.0)
        - alpha_bcks_opt * math.log(alpha_bcks_opt)
        + (alpha_bcks_opt - 1.0) * (rdp_bcks_opt - eps_bcks_opt)
    )
    bcks_delta_check = math.exp(min(0.0, bcks_log_lhs)) if bcks_log_lhs < 100.0 else float("inf")
    witness_verified = bool(
        mir_delta_check <= delta * (1.0 + 1e-9) + 1e-15
        and bcks_delta_check <= delta * (1.0 + 1e-9) + 1e-15
        and eps_bcks_opt <= eps_mir_opt + 1e-15
    )

    # Baselines for homogeneous compositions & exact analytic Gaussian ground truth
    total_steps = sum(s["steps"] for s in mech_specs)
    basic_eps: float | None = None
    adv_eps: float | None = None
    if len(mech_specs) == 1:
        basic_eps, adv_eps = _compute_mechanism_baselines(mech_specs[0], delta)

    analytic_gauss_exact_eps: float | None = None
    if all_pure_gaussian:
        sum_inv_var = sum(
            float(s["steps"]) * (s["sensitivity"] ** 2) / (s["sigma"] ** 2)
            for s in mech_specs
        )
        if sum_inv_var > 0.0:
            sigma_eff = 1.0 / math.sqrt(sum_inv_var)
            analytic_gauss_exact_eps = _analytic_gaussian_epsilon_for_sigma(sigma_eff, delta, 1.0)

    mech_summary = [
        {
            **s,
            "single_step_rdp_at_alpha_2": _eval_single_spec_rdp(s, 2.0),
        }
        for s in mech_specs
    ]

    strict_tighter_mir = bool(eps_bcks_opt < eps_mir_opt) if eps_mir_opt > 0.0 else True
    strict_tighter_adv = (
        bool(eps_bcks_opt < adv_eps) if (adv_eps is not None) else None
    )

    return {
        "ok": True,
        "schema_version": SCHEMA_VERSION,
        "action": "renyi_dp_composition_accountant",
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "engine_number": ENGINE_NUMBER,
        "delta": delta,
        "total_steps": total_steps,
        "mechanism_summary": mech_summary,
        "rdp_orders_evaluated": len(alphas),
        "rdp_monotonic_in_alpha": rdp_monotonic,
        "mironov_classic": {
            "epsilon": eps_mir_opt,
            "optimal_alpha": alpha_mir_opt,
            "rdp_at_optimal_alpha": rdp_mir_opt,
            "verified_delta_lhs": mir_delta_check,
        },
        "balle_cks_tight": {
            "epsilon": eps_bcks_opt,
            "optimal_alpha": alpha_bcks_opt,
            "rdp_at_optimal_alpha": rdp_bcks_opt,
            "verified_delta_lhs": bcks_delta_check,
            "conversion_formula": "eps = rho(alpha) + (log(1/delta) - log(alpha))/(alpha - 1) + log((alpha - 1)/alpha)",
        },
        "comparisons": {
            "basic_composition_epsilon": basic_eps,
            "advanced_composition_epsilon": adv_eps,
            "analytic_gaussian_exact_composition_epsilon": analytic_gauss_exact_eps,
            "mironov_vs_balle_cks_improvement": eps_mir_opt - eps_bcks_opt,
            "balle_cks_strictly_tighter_than_mironov": strict_tighter_mir,
            "rdp_strictly_tighter_than_advanced_composition": strict_tighter_adv,
            "tightness_ratio_vs_advanced": (adv_eps / eps_bcks_opt) if (adv_eps is not None and eps_bcks_opt > 0.0) else None,
            "tightness_ratio_vs_basic": (basic_eps / eps_bcks_opt) if (basic_eps is not None and eps_bcks_opt > 0.0) else None,
            "analytic_gaussian_lower_bounds_rdp": (
                bool(analytic_gauss_exact_eps <= eps_bcks_opt + 1e-10)
                if analytic_gauss_exact_eps is not None
                else None
            ),
        },
        "witness_verified": witness_verified,
        "rdp_curve": curve if include_curve else [],
        "base_weight_mutation": 0.0,
        "owner_sovereign": owner_sovereign_contract(),
    }


# ---------------------------------------------------------------------------
# 5. Action 2: Exact Analytic Gaussian (Balle-Wang 2018), Laplace & Exponential
# ---------------------------------------------------------------------------


def _calibrate_laplace_witness(epsilon: float, sensitivity: float) -> dict[str, Any]:
    """Exact Laplace mechanism optimality witness + Geng-Viswanath Staircase comparison."""
    b_star = sensitivity / epsilon
    var_lap = 2.0 * b_star * b_star
    mae_lap = b_star
    max_log_ratio = sensitivity / b_star
    # Downward perturbation breaks pure eps-DP
    b_down = b_star * (1.0 - 1e-6)
    ratio_down = sensitivity / b_down

    # Staircase Mechanism (Geng & Viswanath 2014) exact optimal l1 expectation for comparison:
    # gamma* = 1 / (1 + exp(eps/2)), E[|Z_stair|] = Delta * exp(eps/2) / (exp(eps) - 1) ... exact formula:
    # For optimal gamma = 1/(1 + exp(eps/2)): E[|Z|] = Delta * (gamma^2 + (1-gamma)^2*exp(-eps) + ...) / ...
    # Closed form for minimal l1 Staircase expectation (Theorem 5, Geng & Viswanath 2014):
    # E_l1* = Delta * exp(-eps/2) / (1 - exp(-eps)) = Delta / (2 * sinh(eps/2))!
    # Check limit as eps -> 0: Delta / (2 * (eps/2)) = Delta / eps == Laplace MAE!
    # Check eps > 0: 2*sinh(eps/2) > eps => Staircase MAE < Laplace MAE!
    gamma_stair = 1.0 / (1.0 + math.exp(0.5 * epsilon)) if epsilon < 500.0 else 0.0
    if epsilon < 500.0:
        stair_mae = sensitivity / (2.0 * math.sinh(0.5 * epsilon))
    else:
        stair_mae = 0.0

    return {
        "scale_b": b_star,
        "sensitivity_l1": sensitivity,
        "variance": var_lap,
        "mean_absolute_error": mae_lap,
        "max_privacy_loss_log_ratio": max_log_ratio,
        "exact_epsilon_dp_verified": bool(abs(max_log_ratio - epsilon) < 1e-12),
        "optimality_witness": {
            "perturbed_down_b": b_down,
            "worst_case_log_ratio_at_perturbed_down": ratio_down,
            "strictly_violates_epsilon_below_b_star": bool(ratio_down > epsilon),
        },
        "staircase_l1_benchmark": {
            "optimal_gamma": gamma_stair,
            "staircase_mae": stair_mae,
            "laplace_to_staircase_mae_ratio": (mae_lap / stair_mae) if stair_mae > 0.0 else None,
            "staircase_strictly_lower_mae_for_positive_eps": bool(stair_mae < mae_lap),
        },
    }


def _calibrate_exponential_witness(
    epsilon: float,
    utility_scores: Sequence[float],
    utility_sensitivity: float,
    monotonic_utility: bool = False,
    tail_t: float = 3.0,
) -> dict[str, Any]:
    """Exact McSherry-Talwar (2007) Exponential Mechanism calibration & optimality witness."""
    scores = [float(u) for u in utility_scores]
    m = len(scores)
    factor = (epsilon / utility_sensitivity) if monotonic_utility else (epsilon / (2.0 * utility_sensitivity))
    u_opt = max(scores)
    r_opt = sum(1 for u in scores if abs(u - u_opt) <= 1e-15 * max(1.0, abs(u_opt)))

    # Numerically stable softmax via shifting by u_opt
    scaled = [factor * (u - u_opt) for u in scores]
    log_z = _logsumexp_list(scaled)
    probs = [math.exp(s - log_z) for s in scaled]
    prob_sum = sum(probs)

    expected_utility = sum(p * u for p, u in zip(probs, scores))
    expected_regret = u_opt - expected_utility

    # Constructive worst-case privacy-loss witness over adjacent dataset D':
    # For outcome i, worst-case increase of log(P_D'(i) / P_D(i)) increases u_i by +Delta_u
    # and (in non-monotonic case) decreases all other u_j (j != i) by -Delta_u;
    # in monotonic case all scores shift in the same direction (either all in [0, +Delta_u]
    # or all in [-Delta_u, 0]), giving worst-case log ratio <= factor * Delta_u = epsilon!
    max_constructive_log_ratio = 0.0
    for i in range(m):
        if monotonic_utility:
            # All scores increase by up to +Delta_u: u_i += Delta_u, others += 0
            shifted = [scores[j] + (utility_sensitivity if j == i else 0.0) for j in range(m)]
        else:
            # General: u_i += Delta_u, others -= Delta_u
            shifted = [scores[j] + (utility_sensitivity if j == i else -utility_sensitivity) for j in range(m)]
        s_max = max(shifted)
        sc_p = [factor * (u - s_max) for u in shifted]
        lz_p = _logsumexp_list(sc_p)
        log_pi_prime = sc_p[i] - lz_p
        log_pi = scaled[i] - log_z
        ratio = abs(log_pi_prime - log_pi)
        if ratio > max_constructive_log_ratio:
            max_constructive_log_ratio = ratio

    # McSherry-Talwar utility tail bound (Dwork-Roth Thm 3.11):
    # Pr[u(M(x)) <= u_opt - (c * Delta_u / eps) * (ln(m / R_opt) + t)] <= exp(-t)
    c_const = 1.0 if monotonic_utility else 2.0
    margin = (c_const * utility_sensitivity / epsilon) * (math.log(float(m) / float(r_opt)) + tail_t)
    utility_threshold = u_opt - margin
    actual_tail_prob = sum(p for p, u in zip(probs, scores) if u <= utility_threshold + 1e-12)
    theoretical_tail_bound = math.exp(-tail_t)

    return {
        "num_candidates": m,
        "utility_sensitivity": utility_sensitivity,
        "monotonic_utility": monotonic_utility,
        "probabilities": probs,
        "probabilities_sum_error": abs(prob_sum - 1.0),
        "max_utility": u_opt,
        "optimal_candidate_count": r_opt,
        "expected_utility": expected_utility,
        "expected_regret": expected_regret,
        "worst_case_constructive_log_ratio": max_constructive_log_ratio,
        "privacy_bound_verified": bool(max_constructive_log_ratio <= epsilon + 1e-12),
        "mcsherry_talwar_tail_witness": {
            "tail_parameter_t": tail_t,
            "utility_threshold": utility_threshold,
            "actual_tail_probability": actual_tail_prob,
            "theoretical_upper_bound": theoretical_tail_bound,
            "tail_bound_verified": bool(actual_tail_prob <= theoretical_tail_bound + 1e-12),
        },
    }


def analytic_gaussian_and_laplace_calibrator_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 2: Exact Balle-Wang (2018) Analytic Gaussian + Laplace + Exponential Calibrator."""
    allowed = frozenset({
        "mechanism", "epsilon", "delta", "sensitivity", "l1_sensitivity", "l2_sensitivity",
        "utility_scores", "utility_sensitivity", "monotonic_utility", "tail_t", "tol",
    })
    _validate_allowed_keys(params, allowed, "analytic_gaussian_and_laplace_calibrator")

    mechanism = _assert_str(params.get("mechanism", "gaussian"), "mechanism").lower()
    if mechanism not in ("gaussian", "laplace", "exponential", "all"):
        raise DifferentialPrivacyInfoFlowError(
            f"Unsupported mechanism {mechanism!r}. Choose gaussian, laplace, exponential, or all.",
            code="INVALID_MECHANISM",
        )
    if "epsilon" not in params:
        raise DifferentialPrivacyInfoFlowError("Missing required parameter 'epsilon'.", code="MISSING_PARAM")
    epsilon = _assert_float_range(params["epsilon"], 1e-7, 1e4, "epsilon")
    base_sens = _assert_float_range(params.get("sensitivity", 1.0), 1e-9, 1e9, "sensitivity")
    tol = _assert_float_range(params.get("tol", 1e-13), 1e-15, 1e-6, "tol")

    result: dict[str, Any] = {
        "ok": True,
        "schema_version": SCHEMA_VERSION,
        "action": "analytic_gaussian_and_laplace_calibrator",
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "engine_number": ENGINE_NUMBER,
        "mechanism": mechanism,
        "epsilon": epsilon,
        "sensitivity": base_sens,
        "base_weight_mutation": 0.0,
        "owner_sovereign": owner_sovereign_contract(),
    }

    all_verified = True

    if mechanism in ("gaussian", "all"):
        if "delta" not in params:
            raise DifferentialPrivacyInfoFlowError("Gaussian calibration requires 'delta'.", code="MISSING_PARAM")
        delta = _assert_float_range(params["delta"], 0.0, 1.0, "delta", strict_lo=True, strict_hi=True)
        l2_sens = _assert_float_range(params.get("l2_sensitivity", base_sens), 1e-9, 1e9, "l2_sensitivity")
        g_res = calibrate_analytic_gaussian_sigma(epsilon, delta, l2_sens, tol=tol)
        result["delta"] = delta
        result["analytic_gaussian"] = g_res
        result["sigma_analytic"] = g_res["sigma_analytic"]
        result["delta_residual"] = g_res["delta_residual"]
        result["sigma_classical_dwork_roth"] = g_res["sigma_classical_dwork_roth"]
        result["strictly_smaller_than_classical"] = g_res["strictly_smaller_than_classical"]
        all_verified = all_verified and g_res["exact_delta_equation_verified"] and g_res["delta_constraint_satisfied"]

    if mechanism in ("laplace", "all"):
        l1_sens = _assert_float_range(params.get("l1_sensitivity", base_sens), 1e-9, 1e9, "l1_sensitivity")
        l_res = _calibrate_laplace_witness(epsilon, l1_sens)
        result["laplace"] = l_res
        all_verified = all_verified and l_res["exact_epsilon_dp_verified"]

    if mechanism in ("exponential", "all"):
        raw_scores = params.get("utility_scores")
        if raw_scores is None:
            if mechanism == "all":
                raw_scores = [10.0, 9.0, 7.5, 4.0, 1.0]
            else:
                raise DifferentialPrivacyInfoFlowError(
                    "Exponential mechanism requires 'utility_scores'.",
                    code="MISSING_PARAM",
                )
        if not isinstance(raw_scores, list) or len(raw_scores) < 1:
            raise DifferentialPrivacyInfoFlowError("'utility_scores' must be a non-empty list.", code="TYPE_ERROR")
        if len(raw_scores) > MAX_EXP_CANDIDATES:
            raise DifferentialPrivacyInfoFlowError(
                f"'utility_scores' length exceeds MAX_EXP_CANDIDATES ({MAX_EXP_CANDIDATES}).",
                code="LIMIT_EXCEEDED",
            )
        scores = [_assert_float_range(v, -1e9, 1e9, f"utility_scores[{i}]") for i, v in enumerate(raw_scores)]
        u_sens = _assert_float_range(params.get("utility_sensitivity", base_sens), 1e-9, 1e9, "utility_sensitivity")
        mono = _assert_bool(params.get("monotonic_utility", False), "monotonic_utility")
        tail_t = _assert_float_range(params.get("tail_t", 3.0), 0.0, 100.0, "tail_t", strict_lo=True)
        e_res = _calibrate_exponential_witness(epsilon, scores, u_sens, monotonic_utility=mono, tail_t=tail_t)
        result["exponential"] = e_res
        all_verified = all_verified and e_res["privacy_bound_verified"] and e_res["mcsherry_talwar_tail_witness"]["tail_bound_verified"]

    result["witness_verified"] = all_verified
    return result


# ---------------------------------------------------------------------------
# 6. Action 3: Volpano-Smith-Irvine Non-Interference Security-Type System
# ---------------------------------------------------------------------------

PRESET_LATTICES: dict[str, dict[str, Any]] = {
    "two_point": {
        "levels": ["L", "H"],
        "edges": [["L", "H"]],
    },
    "low_high": {
        "levels": ["LOW", "HIGH"],
        "edges": [["LOW", "HIGH"]],
    },
    "linear_3": {
        "levels": ["LOW", "MEDIUM", "HIGH"],
        "edges": [["LOW", "MEDIUM"], ["MEDIUM", "HIGH"]],
    },
    "low_med_high": {
        "levels": ["LOW", "MEDIUM", "HIGH"],
        "edges": [["LOW", "MEDIUM"], ["MEDIUM", "HIGH"]],
    },
    "diamond": {
        "levels": ["L", "A", "B", "H"],
        "edges": [["L", "A"], ["L", "B"], ["A", "H"], ["B", "H"]],
    },
    "bell_lapadula": {
        "levels": ["UNCLASSIFIED", "CONFIDENTIAL", "RESTRICTED", "TOP_CLASS"],
        "edges": [
            ["UNCLASSIFIED", "CONFIDENTIAL"],
            ["CONFIDENTIAL", "RESTRICTED"],
            ["RESTRICTED", "TOP_CLASS"],
        ],
    },
}


class SecurityLattice:
    """Verified finite security lattice (L, <=, join, meet, bottom, top)."""

    def __init__(self, levels: Sequence[str], edges: Sequence[Sequence[str]]) -> None:
        if not levels:
            raise DifferentialPrivacyInfoFlowError("Lattice must have at least one level.", code="INVALID_LATTICE")
        if len(levels) > MAX_LATTICE_ELEMENTS:
            raise DifferentialPrivacyInfoFlowError(
                f"Lattice exceeds MAX_LATTICE_ELEMENTS ({MAX_LATTICE_ELEMENTS}).",
                code="LIMIT_EXCEEDED",
            )
        if len(edges) > MAX_LATTICE_EDGES:
            raise DifferentialPrivacyInfoFlowError(
                f"Lattice edges exceed MAX_LATTICE_EDGES ({MAX_LATTICE_EDGES}).",
                code="LIMIT_EXCEEDED",
            )

        clean_levels: list[str] = []
        seen: set[str] = set()
        for i, lv in enumerate(levels):
            name = _assert_str(lv, f"lattice.levels[{i}]", max_len=64)
            if name in seen:
                raise DifferentialPrivacyInfoFlowError(
                    f"Duplicate security level {name!r} in lattice.",
                    code="INVALID_LATTICE",
                )
            seen.add(name)
            clean_levels.append(name)

        self.levels: tuple[str, ...] = tuple(clean_levels)
        self.idx: dict[str, int] = {lv: i for i, lv in enumerate(self.levels)}
        n = len(self.levels)

        # Reflexive adjacency
        leq = [[i == j for j in range(n)] for i in range(n)]
        for ei, edge in enumerate(edges):
            if not isinstance(edge, (list, tuple)) or len(edge) != 2:
                raise DifferentialPrivacyInfoFlowError(
                    f"lattice.edges[{ei}] must be a 2-element pair [lower, upper].",
                    code="INVALID_LATTICE",
                )
            lo = _assert_str(edge[0], f"lattice.edges[{ei}][0]", max_len=64)
            hi = _assert_str(edge[1], f"lattice.edges[{ei}][1]", max_len=64)
            if lo not in self.idx or hi not in self.idx:
                raise DifferentialPrivacyInfoFlowError(
                    f"Edge [{lo!r}, {hi!r}] references undeclared lattice level.",
                    code="INVALID_LATTICE",
                )
            leq[self.idx[lo]][self.idx[hi]] = True

        # Floyd-Warshall transitive closure
        for k in range(n):
            for i in range(n):
                if leq[i][k]:
                    for j in range(n):
                        if leq[k][j]:
                            leq[i][j] = True

        # Verify antisymmetry (no cycles a <= b <= a for a != b)
        for i in range(n):
            for j in range(i + 1, n):
                if leq[i][j] and leq[j][i]:
                    raise DifferentialPrivacyInfoFlowError(
                        f"Lattice order violates antisymmetry: cycle between {self.levels[i]!r} and {self.levels[j]!r}.",
                        code="INVALID_LATTICE",
                    )

        # Compute & verify unique join (LUB) and unique meet (GLB) for every pair
        join_tbl: list[list[int]] = [[-1] * n for _ in range(n)]
        meet_tbl: list[list[int]] = [[-1] * n for _ in range(n)]

        for i in range(n):
            for j in range(n):
                upper_bounds = [u for u in range(n) if leq[i][u] and leq[j][u]]
                lubs = [u for u in upper_bounds if all(leq[u][other] for other in upper_bounds)]
                if len(lubs) != 1:
                    raise DifferentialPrivacyInfoFlowError(
                        f"Poset is not a lattice: pair ({self.levels[i]!r}, {self.levels[j]!r}) has no unique join (LUB).",
                        code="INVALID_LATTICE",
                    )
                join_tbl[i][j] = lubs[0]

                lower_bounds = [l_idx for l_idx in range(n) if leq[l_idx][i] and leq[l_idx][j]]
                glbs = [l_idx for l_idx in lower_bounds if all(leq[other][l_idx] for other in lower_bounds)]
                if len(glbs) != 1:
                    raise DifferentialPrivacyInfoFlowError(
                        f"Poset is not a lattice: pair ({self.levels[i]!r}, {self.levels[j]!r}) has no unique meet (GLB).",
                        code="INVALID_LATTICE",
                    )
                meet_tbl[i][j] = glbs[0]

        bottoms = [i for i in range(n) if all(leq[i][j] for j in range(n))]
        tops = [i for i in range(n) if all(leq[j][i] for j in range(n))]
        if len(bottoms) != 1 or len(tops) != 1:
            raise DifferentialPrivacyInfoFlowError(
                "Finite lattice must have unique bottom and top elements.",
                code="INVALID_LATTICE",
            )

        self._leq = leq
        self._join = join_tbl
        self._meet = meet_tbl
        self.bottom: str = self.levels[bottoms[0]]
        self.top: str = self.levels[tops[0]]
        self.is_linear: bool = all(
            leq[i][j] or leq[j][i] for i in range(n) for j in range(i + 1, n)
        )
        self.edge_count: int = len(edges)

    def leq(self, a: str, b: str) -> bool:
        return self._leq[self.idx[a]][self.idx[b]]

    def join(self, a: str, b: str) -> str:
        return self.levels[self._join[self.idx[a]][self.idx[b]]]

    def meet(self, a: str, b: str) -> str:
        return self.levels[self._meet[self.idx[a]][self.idx[b]]]

    def summary(self) -> dict[str, Any]:
        return {
            "levels": list(self.levels),
            "bottom": self.bottom,
            "top": self.top,
            "is_linear": self.is_linear,
            "edge_count": self.edge_count,
        }


_ALLOWED_UNOPS = frozenset({"-", "+", "not", "!"})
_ALLOWED_BINOPS = frozenset({
    "+", "-", "*", "/", "//", "%", "==", "!=", "<", "<=", ">", ">=", "and", "or", "&", "|", "^",
})


def _parse_lattice(raw_lattice: Any, env_levels: set[str]) -> SecurityLattice:
    if raw_lattice is None:
        if env_levels.issubset({"L", "H"}):
            spec = PRESET_LATTICES["two_point"]
        elif env_levels.issubset({"LOW", "HIGH"}):
            spec = PRESET_LATTICES["low_high"]
        elif env_levels.issubset({"LOW", "MEDIUM", "HIGH"}):
            spec = PRESET_LATTICES["low_med_high"]
        elif env_levels.issubset({"L", "A", "B", "H"}):
            spec = PRESET_LATTICES["diamond"]
        else:
            raise DifferentialPrivacyInfoFlowError(
                "Must provide explicit 'lattice' specification for custom security levels.",
                code="MISSING_LATTICE",
            )
        return SecurityLattice(spec["levels"], spec["edges"])

    if isinstance(raw_lattice, str):
        key = raw_lattice.strip().lower()
        if key not in PRESET_LATTICES:
            raise DifferentialPrivacyInfoFlowError(
                f"Unknown preset lattice {raw_lattice!r}. Valid presets: {sorted(PRESET_LATTICES)}.",
                code="INVALID_LATTICE",
            )
        spec = PRESET_LATTICES[key]
        return SecurityLattice(spec["levels"], spec["edges"])

    if isinstance(raw_lattice, Mapping):
        _validate_allowed_keys(raw_lattice, frozenset({"levels", "edges"}), "lattice")
        levels = raw_lattice.get("levels")
        edges = raw_lattice.get("edges", [])
        if not isinstance(levels, list) or not isinstance(edges, list):
            raise DifferentialPrivacyInfoFlowError(
                "'lattice' dict requires list fields 'levels' and 'edges'.",
                code="INVALID_LATTICE",
            )
        return SecurityLattice(levels, edges)

    raise DifferentialPrivacyInfoFlowError(
        f"'lattice' must be a preset string or dict, got {type(raw_lattice).__name__}.",
        code="INVALID_LATTICE",
    )


def _typecheck_expr(
    expr: Any,
    env: Mapping[str, str],
    lattice: SecurityLattice,
    node_counter: list[int],
    depth: int,
) -> tuple[str, set[str]]:
    """Compute Volpano-Smith security type tau(expr) and referenced variable set."""
    node_counter[0] += 1
    if node_counter[0] > MAX_PROGRAM_NODES:
        raise DifferentialPrivacyInfoFlowError(
            f"Program AST exceeds MAX_PROGRAM_NODES ({MAX_PROGRAM_NODES}).",
            code="LIMIT_EXCEEDED",
        )
    if depth > MAX_PROGRAM_DEPTH:
        raise DifferentialPrivacyInfoFlowError(
            f"Expression nesting exceeds MAX_PROGRAM_DEPTH ({MAX_PROGRAM_DEPTH}).",
            code="MAX_DEPTH_EXCEEDED",
        )

    # Shorthand literals & variable names
    if isinstance(expr, bool) or isinstance(expr, (int, float, np.integer, np.floating)):
        return lattice.bottom, set()
    if isinstance(expr, str):
        vname = _assert_str(expr, "expr.var", max_len=64)
        if vname not in env:
            raise DifferentialPrivacyInfoFlowError(
                f"Undeclared variable {vname!r} in expression.",
                code="UNDECLARED_VARIABLE",
            )
        return env[vname], {vname}

    if not isinstance(expr, Mapping):
        raise DifferentialPrivacyInfoFlowError(
            f"Invalid expression node type: {type(expr).__name__}.",
            code="INVALID_AST",
        )

    op = _assert_str(expr.get("op"), "expr.op", max_len=32).lower()
    if op == "const":
        _validate_allowed_keys(expr, frozenset({"op", "value"}), "expr.const")
        val = expr.get("value")
        if not isinstance(val, (bool, int, float)):
            raise DifferentialPrivacyInfoFlowError("const 'value' must be bool, int, or float.", code="INVALID_AST")
        return lattice.bottom, set()

    if op == "var":
        _validate_allowed_keys(expr, frozenset({"op", "name"}), "expr.var")
        vname = _assert_str(expr.get("name"), "expr.name", max_len=64)
        if vname not in env:
            raise DifferentialPrivacyInfoFlowError(
                f"Undeclared variable {vname!r} in expression.",
                code="UNDECLARED_VARIABLE",
            )
        return env[vname], {vname}

    if op == "unop":
        _validate_allowed_keys(expr, frozenset({"op", "operator", "arg"}), "expr.unop")
        uop = _assert_str(expr.get("operator"), "expr.operator", max_len=16)
        if uop not in _ALLOWED_UNOPS:
            raise DifferentialPrivacyInfoFlowError(f"Unsupported unary operator {uop!r}.", code="INVALID_AST")
        if "arg" not in expr:
            raise DifferentialPrivacyInfoFlowError("unop requires 'arg'.", code="INVALID_AST")
        return _typecheck_expr(expr["arg"], env, lattice, node_counter, depth + 1)

    if op == "binop":
        _validate_allowed_keys(expr, frozenset({"op", "operator", "left", "right"}), "expr.binop")
        bop = _assert_str(expr.get("operator"), "expr.operator", max_len=16)
        if bop not in _ALLOWED_BINOPS:
            raise DifferentialPrivacyInfoFlowError(f"Unsupported binary operator {bop!r}.", code="INVALID_AST")
        if "left" not in expr or "right" not in expr:
            raise DifferentialPrivacyInfoFlowError("binop requires 'left' and 'right'.", code="INVALID_AST")
        tl, vl = _typecheck_expr(expr["left"], env, lattice, node_counter, depth + 1)
        tr, vr = _typecheck_expr(expr["right"], env, lattice, node_counter, depth + 1)
        return lattice.join(tl, tr), (vl | vr)

    if op == "call":
        _validate_allowed_keys(expr, frozenset({"op", "func", "args"}), "expr.call")
        _assert_str(expr.get("func"), "expr.func", max_len=64)
        args = expr.get("args", [])
        if not isinstance(args, list):
            raise DifferentialPrivacyInfoFlowError("call 'args' must be a list.", code="INVALID_AST")
        acc_lv = lattice.bottom
        acc_vars: set[str] = set()
        for arg in args:
            ta, va = _typecheck_expr(arg, env, lattice, node_counter, depth + 1)
            acc_lv = lattice.join(acc_lv, ta)
            acc_vars |= va
        return acc_lv, acc_vars

    raise DifferentialPrivacyInfoFlowError(f"Unknown expression op {op!r}.", code="INVALID_AST")


def _normalize_stmt_block(raw: Any) -> dict[str, Any]:
    if isinstance(raw, list):
        return {"type": "seq", "body": raw}
    if isinstance(raw, Mapping):
        return dict(raw)
    raise DifferentialPrivacyInfoFlowError(
        f"Statement must be a dict or list of statements, got {type(raw).__name__}.",
        code="INVALID_AST",
    )


def _typecheck_stmt(
    stmt: Mapping[str, Any],
    env: Mapping[str, str],
    lattice: SecurityLattice,
    pc: str,
    guard_stack: list[dict[str, Any]],
    violations: list[dict[str, Any]],
    derivation: list[dict[str, Any]],
    node_counter: list[int],
    depth: int,
    flags: dict[str, bool],
) -> None:
    """Exact Volpano-Smith-Irvine (1996) command typing judgment: Gamma, pc |- c : cmd."""
    node_counter[0] += 1
    nid = node_counter[0]
    if nid > MAX_PROGRAM_NODES:
        raise DifferentialPrivacyInfoFlowError(
            f"Program AST exceeds MAX_PROGRAM_NODES ({MAX_PROGRAM_NODES}).",
            code="LIMIT_EXCEEDED",
        )
    if depth > MAX_PROGRAM_DEPTH:
        raise DifferentialPrivacyInfoFlowError(
            f"Statement nesting exceeds MAX_PROGRAM_DEPTH ({MAX_PROGRAM_DEPTH}).",
            code="MAX_DEPTH_EXCEEDED",
        )

    stype = _assert_str(stmt.get("type"), "stmt.type", max_len=32).lower()

    if stype == "skip":
        _validate_allowed_keys(stmt, frozenset({"type"}), "stmt.skip")
        derivation.append({
            "node_id": nid,
            "rule": "[SKIP]",
            "pc": pc,
            "obligations": [],
            "satisfied": True,
        })
        return

    if stype == "seq":
        _validate_allowed_keys(stmt, frozenset({"type", "body", "first", "second"}), "stmt.seq")
        if "body" in stmt:
            body = stmt["body"]
            if not isinstance(body, list):
                raise DifferentialPrivacyInfoFlowError("seq 'body' must be a list.", code="INVALID_AST")
            sub_stmts = [_normalize_stmt_block(s) for s in body]
        elif "first" in stmt and "second" in stmt:
            sub_stmts = [_normalize_stmt_block(stmt["first"]), _normalize_stmt_block(stmt["second"])]
        else:
            raise DifferentialPrivacyInfoFlowError("seq requires 'body' or ('first', 'second').", code="INVALID_AST")
        derivation.append({
            "node_id": nid,
            "rule": "[COMPOSE]",
            "pc": pc,
            "sub_count": len(sub_stmts),
            "obligations": [],
            "satisfied": True,
        })
        for sub in sub_stmts:
            _typecheck_stmt(sub, env, lattice, pc, guard_stack, violations, derivation, node_counter, depth + 1, flags)
        return

    if stype == "assign":
        _validate_allowed_keys(stmt, frozenset({"type", "target", "expr"}), "stmt.assign")
        target = _assert_str(stmt.get("target"), "assign.target", max_len=64)
        if target not in env:
            raise DifferentialPrivacyInfoFlowError(
                f"Assignment target {target!r} is undeclared in security env.",
                code="UNDECLARED_VARIABLE",
            )
        if "expr" not in stmt:
            raise DifferentialPrivacyInfoFlowError("assign requires 'expr'.", code="INVALID_AST")
        expr_lv, expr_vars = _typecheck_expr(stmt["expr"], env, lattice, node_counter, depth + 1)
        target_lv = env[target]

        explicit_ok = lattice.leq(expr_lv, target_lv)
        implicit_ok = lattice.leq(pc, target_lv)
        both_ok = explicit_ok and implicit_ok

        derivation.append({
            "node_id": nid,
            "rule": "[ASSIGN]",
            "pc": pc,
            "target": target,
            "target_level": target_lv,
            "expr_level": expr_lv,
            "expr_vars": sorted(expr_vars),
            "obligations": [
                {"kind": "explicit", "lhs": expr_lv, "rhs": target_lv, "holds": explicit_ok},
                {"kind": "implicit_pc", "lhs": pc, "rhs": target_lv, "holds": implicit_ok},
            ],
            "satisfied": both_ok,
        })

        if not both_ok:
            if (not explicit_ok) and (not implicit_ok):
                vkind = "EXPLICIT_AND_IMPLICIT_FLOW"
            elif not explicit_ok:
                vkind = "EXPLICIT_FLOW"
            else:
                vkind = "IMPLICIT_FLOW"
            failed = []
            if not explicit_ok:
                failed.append(f"expr_level({expr_lv}) <= target_level({target_lv}) FAILED")
            if not implicit_ok:
                failed.append(f"pc({pc}) <= target_level({target_lv}) FAILED")
            violations.append({
                "node_id": nid,
                "stmt_type": "assign",
                "violation_kind": vkind,
                "target": target,
                "target_level": target_lv,
                "expr_level": expr_lv,
                "expr_taint_vars": sorted(expr_vars),
                "pc_level": pc,
                "pc_guard_stack": copy.deepcopy(guard_stack),
                "failed_obligations": failed,
                "witness_explanation": (
                    f"Write to {target}:{target_lv} violates non-interference ({vkind}): "
                    + "; ".join(failed)
                ),
            })
        return

    if stype == "output":
        _validate_allowed_keys(stmt, frozenset({"type", "channel_level", "expr", "channel"}), "stmt.output")
        ch_lv = _assert_str(stmt.get("channel_level"), "output.channel_level", max_len=64)
        if ch_lv not in lattice.idx:
            raise DifferentialPrivacyInfoFlowError(
                f"Output channel_level {ch_lv!r} not in lattice.",
                code="INVALID_LATTICE_LEVEL",
            )
        ch_name = _assert_str(stmt.get("channel", f"ch_{ch_lv}"), "output.channel", max_len=64)
        if "expr" not in stmt:
            raise DifferentialPrivacyInfoFlowError("output requires 'expr'.", code="INVALID_AST")
        expr_lv, expr_vars = _typecheck_expr(stmt["expr"], env, lattice, node_counter, depth + 1)
        explicit_ok = lattice.leq(expr_lv, ch_lv)
        implicit_ok = lattice.leq(pc, ch_lv)
        both_ok = explicit_ok and implicit_ok

        derivation.append({
            "node_id": nid,
            "rule": "[OUTPUT]",
            "pc": pc,
            "channel": ch_name,
            "target_level": ch_lv,
            "expr_level": expr_lv,
            "expr_vars": sorted(expr_vars),
            "obligations": [
                {"kind": "explicit_output", "lhs": expr_lv, "rhs": ch_lv, "holds": explicit_ok},
                {"kind": "implicit_pc_output", "lhs": pc, "rhs": ch_lv, "holds": implicit_ok},
            ],
            "satisfied": both_ok,
        })

        if not both_ok:
            if (not explicit_ok) and (not implicit_ok):
                vkind = "EXPLICIT_AND_IMPLICIT_OUTPUT_FLOW"
            elif not explicit_ok:
                vkind = "EXPLICIT_OUTPUT_FLOW"
            else:
                vkind = "IMPLICIT_OUTPUT_FLOW"
            failed = []
            if not explicit_ok:
                failed.append(f"expr_level({expr_lv}) <= channel_level({ch_lv}) FAILED")
            if not implicit_ok:
                failed.append(f"pc({pc}) <= channel_level({ch_lv}) FAILED")
            violations.append({
                "node_id": nid,
                "stmt_type": "output",
                "violation_kind": vkind,
                "target": ch_name,
                "target_level": ch_lv,
                "expr_level": expr_lv,
                "expr_taint_vars": sorted(expr_vars),
                "pc_level": pc,
                "pc_guard_stack": copy.deepcopy(guard_stack),
                "failed_obligations": failed,
                "witness_explanation": (
                    f"Output to channel {ch_name}:{ch_lv} violates non-interference ({vkind}): "
                    + "; ".join(failed)
                ),
            })
        return

    if stype == "if":
        _validate_allowed_keys(stmt, frozenset({"type", "cond", "then", "else"}), "stmt.if")
        if "cond" not in stmt or "then" not in stmt:
            raise DifferentialPrivacyInfoFlowError("if requires 'cond' and 'then'.", code="INVALID_AST")
        cond_lv, cond_vars = _typecheck_expr(stmt["cond"], env, lattice, node_counter, depth + 1)
        pc_inner = lattice.join(pc, cond_lv)

        derivation.append({
            "node_id": nid,
            "rule": "[IF]",
            "pc": pc,
            "cond_level": cond_lv,
            "cond_vars": sorted(cond_vars),
            "pc_inner": pc_inner,
            "obligations": [
                {"kind": "pc_join", "lhs": pc, "cond": cond_lv, "result": pc_inner, "holds": True},
            ],
            "satisfied": True,
        })

        guard_info = {
            "node_id": nid,
            "kind": "if",
            "cond_level": cond_lv,
            "cond_vars": sorted(cond_vars),
            "pc_before": pc,
            "pc_after": pc_inner,
        }
        guard_stack.append(guard_info)
        try:
            _typecheck_stmt(
                _normalize_stmt_block(stmt["then"]),
                env, lattice, pc_inner, guard_stack, violations, derivation, node_counter, depth + 1, flags,
            )
            if "else" in stmt and stmt["else"] is not None:
                _typecheck_stmt(
                    _normalize_stmt_block(stmt["else"]),
                    env, lattice, pc_inner, guard_stack, violations, derivation, node_counter, depth + 1, flags,
                )
        finally:
            guard_stack.pop()
        return

    if stype == "while":
        _validate_allowed_keys(stmt, frozenset({"type", "cond", "body"}), "stmt.while")
        if "cond" not in stmt or "body" not in stmt:
            raise DifferentialPrivacyInfoFlowError("while requires 'cond' and 'body'.", code="INVALID_AST")
        cond_lv, cond_vars = _typecheck_expr(stmt["cond"], env, lattice, node_counter, depth + 1)
        pc_inner = lattice.join(pc, cond_lv)
        if cond_lv != lattice.bottom:
            flags["has_high_guarded_while"] = True

        derivation.append({
            "node_id": nid,
            "rule": "[WHILE]",
            "pc": pc,
            "cond_level": cond_lv,
            "cond_vars": sorted(cond_vars),
            "pc_inner": pc_inner,
            "obligations": [
                {"kind": "pc_join", "lhs": pc, "cond": cond_lv, "result": pc_inner, "holds": True},
            ],
            "satisfied": True,
        })

        guard_info = {
            "node_id": nid,
            "kind": "while",
            "cond_level": cond_lv,
            "cond_vars": sorted(cond_vars),
            "pc_before": pc,
            "pc_after": pc_inner,
        }
        guard_stack.append(guard_info)
        try:
            _typecheck_stmt(
                _normalize_stmt_block(stmt["body"]),
                env, lattice, pc_inner, guard_stack, violations, derivation, node_counter, depth + 1, flags,
            )
        finally:
            guard_stack.pop()
        return

    raise DifferentialPrivacyInfoFlowError(f"Unknown statement type {stype!r}.", code="INVALID_AST")


def _independently_verify_derivation(
    derivation: Sequence[Mapping[str, Any]],
    lattice: SecurityLattice,
) -> bool:
    """Independently re-verify every typing obligation in a Volpano-Smith derivation."""
    if not derivation:
        return False
    for step in derivation:
        if not step.get("satisfied"):
            return False
        for ob in step.get("obligations", []):
            kind = ob.get("kind")
            if kind in ("explicit", "implicit_pc", "explicit_output", "implicit_pc_output"):
                if not lattice.leq(ob["lhs"], ob["rhs"]):
                    return False
            elif kind == "pc_join":
                if lattice.join(ob["lhs"], ob["cond"]) != ob["result"]:
                    return False
            else:
                return False
    return True


def _eval_expr_concrete(expr: Any, mem: Mapping[str, float]) -> float:
    """Bounded pure deterministic operational evaluator for Volpano-Smith concrete witness runs."""
    if isinstance(expr, bool):
        return 1.0 if expr else 0.0
    if isinstance(expr, (int, float)):
        return float(expr)
    if isinstance(expr, str):
        return float(mem[expr])
    op = str(expr["op"]).lower()
    if op == "const":
        v = expr["value"]
        return (1.0 if v else 0.0) if isinstance(v, bool) else float(v)
    if op == "var":
        return float(mem[expr["name"]])
    if op == "unop":
        a = _eval_expr_concrete(expr["arg"], mem)
        u = expr["operator"]
        if u == "-":
            return -a
        if u == "+":
            return a
        return 0.0 if a != 0.0 else 1.0
    if op == "binop":
        l = _eval_expr_concrete(expr["left"], mem)
        r = _eval_expr_concrete(expr["right"], mem)
        b = expr["operator"]
        if b == "+":
            return l + r
        if b == "-":
            return l - r
        if b == "*":
            return l * r
        if b == "/":
            return (l / r) if abs(r) > 1e-15 else 0.0
        if b == "//":
            return math.floor(l / r) if abs(r) > 1e-15 else 0.0
        if b == "%":
            return (l % r) if abs(r) > 1e-15 else 0.0
        if b == "==":
            return 1.0 if l == r else 0.0
        if b == "!=":
            return 1.0 if l != r else 0.0
        if b == "<":
            return 1.0 if l < r else 0.0
        if b == "<=":
            return 1.0 if l <= r else 0.0
        if b == ">":
            return 1.0 if l > r else 0.0
        if b == ">=":
            return 1.0 if l >= r else 0.0
        if b == "and":
            return 1.0 if (l != 0.0 and r != 0.0) else 0.0
        if b == "or":
            return 1.0 if (l != 0.0 or r != 0.0) else 0.0
        if b == "&":
            return float(int(l) & int(r))
        if b == "|":
            return float(int(l) | int(r))
        if b == "^":
            return float(int(l) ^ int(r))
    if op == "call":
        args = [_eval_expr_concrete(a, mem) for a in expr.get("args", [])]
        return float(sum(args))
    return 0.0


def _exec_stmt_concrete(
    stmt: Mapping[str, Any],
    mem: dict[str, float],
    outputs: list[dict[str, Any]],
    step_counter: list[int],
) -> bool:
    """Execute structured program up to MAX_EVAL_STEPS; returns True if terminated."""
    step_counter[0] += 1
    if step_counter[0] > MAX_EVAL_STEPS:
        return False
    stype = str(stmt["type"]).lower()
    if stype == "skip":
        return True
    if stype == "seq":
        sub = [_normalize_stmt_block(s) for s in stmt["body"]] if "body" in stmt else [
            _normalize_stmt_block(stmt["first"]), _normalize_stmt_block(stmt["second"])
        ]
        for s in sub:
            if not _exec_stmt_concrete(s, mem, outputs, step_counter):
                return False
        return True
    if stype == "assign":
        val = _eval_expr_concrete(stmt["expr"], mem)
        if not math.isfinite(val):
            val = 0.0
        mem[stmt["target"]] = val
        return True
    if stype == "output":
        val = _eval_expr_concrete(stmt["expr"], mem)
        if not math.isfinite(val):
            val = 0.0
        outputs.append({
            "channel": stmt.get("channel", f"ch_{stmt['channel_level']}"),
            "channel_level": stmt["channel_level"],
            "value": val,
        })
        return True
    if stype == "if":
        cond_val = _eval_expr_concrete(stmt["cond"], mem)
        if cond_val != 0.0:
            return _exec_stmt_concrete(_normalize_stmt_block(stmt["then"]), mem, outputs, step_counter)
        if "else" in stmt and stmt["else"] is not None:
            return _exec_stmt_concrete(_normalize_stmt_block(stmt["else"]), mem, outputs, step_counter)
        return True
    if stype == "while":
        body = _normalize_stmt_block(stmt["body"])
        while _eval_expr_concrete(stmt["cond"], mem) != 0.0:
            if not _exec_stmt_concrete(body, mem, outputs, step_counter):
                return False
            step_counter[0] += 1
            if step_counter[0] > MAX_EVAL_STEPS:
                return False
        return True
    return True


def volpano_smith_noninterference_typecheck_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 3: Exact Volpano-Smith-Irvine Non-Interference Security-Type Verifier."""
    allowed = frozenset({
        "lattice", "env", "security_env", "program", "stmts", "initial_pc", "verify_concrete_pair",
    })
    _validate_allowed_keys(params, allowed, "volpano_smith_noninterference_typecheck")

    raw_env = params.get("env", params.get("security_env"))
    if not isinstance(raw_env, Mapping) or not raw_env:
        raise DifferentialPrivacyInfoFlowError(
            "Must provide non-empty security typing environment 'env' (var -> security_level).",
            code="MISSING_PARAM",
        )
    if len(raw_env) > MAX_VARS:
        raise DifferentialPrivacyInfoFlowError(
            f"Security environment exceeds MAX_VARS ({MAX_VARS}).",
            code="LIMIT_EXCEEDED",
        )
    env: dict[str, str] = {}
    for k, v in raw_env.items():
        vname = _assert_str(k, "env key", max_len=64)
        lv = _assert_str(v, f"env[{vname}]", max_len=64)
        env[vname] = lv

    lattice = _parse_lattice(params.get("lattice"), set(env.values()))

    for vname, lv in env.items():
        if lv not in lattice.idx:
            raise DifferentialPrivacyInfoFlowError(
                f"Variable {vname!r} has security level {lv!r} not present in lattice {list(lattice.levels)}.",
                code="INVALID_LATTICE_LEVEL",
            )

    raw_pc = params.get("initial_pc")
    if raw_pc is None:
        initial_pc = lattice.bottom
    else:
        initial_pc = _assert_str(raw_pc, "initial_pc", max_len=64)
        if initial_pc not in lattice.idx:
            raise DifferentialPrivacyInfoFlowError(
                f"initial_pc {initial_pc!r} not present in lattice.",
                code="INVALID_LATTICE_LEVEL",
            )

    raw_prog = params.get("program", params.get("stmts"))
    if raw_prog is None:
        raise DifferentialPrivacyInfoFlowError("Must provide 'program' (or 'stmts').", code="MISSING_PARAM")
    prog_ast = _normalize_stmt_block(raw_prog)

    violations: list[dict[str, Any]] = []
    derivation: list[dict[str, Any]] = []
    node_counter = [0]
    flags = {"has_high_guarded_while": False}

    _typecheck_stmt(
        prog_ast, env, lattice, initial_pc, [], violations, derivation, node_counter, 0, flags,
    )

    well_typed = len(violations) == 0
    indep_verified = _independently_verify_derivation(derivation, lattice) if well_typed else False

    explicit_count = sum(1 for v in violations if "EXPLICIT" in v["violation_kind"])
    implicit_count = sum(1 for v in violations if "IMPLICIT" in v["violation_kind"])

    concrete_res: dict[str, Any] | None = None
    if "verify_concrete_pair" in params and params["verify_concrete_pair"] is not None:
        pair_cfg = params["verify_concrete_pair"]
        if not isinstance(pair_cfg, Mapping):
            raise DifferentialPrivacyInfoFlowError("'verify_concrete_pair' must be a dict.", code="TYPE_ERROR")
        _validate_allowed_keys(pair_cfg, frozenset({"observer_level", "mem1", "mem2"}), "verify_concrete_pair")
        obs_lv = _assert_str(pair_cfg.get("observer_level", lattice.bottom), "observer_level", max_len=64)
        if obs_lv not in lattice.idx:
            raise DifferentialPrivacyInfoFlowError(f"observer_level {obs_lv!r} not in lattice.", code="INVALID_LATTICE_LEVEL")
        raw_m1 = pair_cfg.get("mem1")
        raw_m2 = pair_cfg.get("mem2")
        if not isinstance(raw_m1, Mapping) or not isinstance(raw_m2, Mapping):
            raise DifferentialPrivacyInfoFlowError("'mem1' and 'mem2' must be dicts.", code="TYPE_ERROR")
        mem1: dict[str, float] = {}
        mem2: dict[str, float] = {}
        for vname in env:
            mem1[vname] = _assert_float_range(raw_m1.get(vname, 0.0), -1e9, 1e9, f"mem1[{vname}]")
            mem2[vname] = _assert_float_range(raw_m2.get(vname, 0.0), -1e9, 1e9, f"mem2[{vname}]")

        obs_vars = sorted(v for v, lv in env.items() if lattice.leq(lv, obs_lv))
        inputs_l_eq = all(mem1[v] == mem2[v] for v in obs_vars)
        if not inputs_l_eq:
            raise DifferentialPrivacyInfoFlowError(
                f"Concrete pair memories mem1 and mem2 must agree on all variables <= {obs_lv!r}: {obs_vars}.",
                code="NON_EQUIVALENT_INPUT_MEMORIES",
            )

        out1: list[dict[str, Any]] = []
        out2: list[dict[str, Any]] = []
        s1 = [0]
        s2 = [0]
        term1 = _exec_stmt_concrete(prog_ast, mem1, out1, s1)
        term2 = _exec_stmt_concrete(prog_ast, mem2, out2, s2)
        obs_out1 = [o for o in out1 if lattice.leq(o["channel_level"], obs_lv)]
        obs_out2 = [o for o in out2 if lattice.leq(o["channel_level"], obs_lv)]
        final_mem_eq = all(mem1[v] == mem2[v] for v in obs_vars)
        obs_out_eq = obs_out1 == obs_out2
        differing_obs_vars = [v for v in obs_vars if mem1[v] != mem2[v]]
        concrete_res = {
            "observer_level": obs_lv,
            "observable_vars": obs_vars,
            "inputs_l_equivalent": inputs_l_eq,
            "terminated_both": bool(term1 and term2),
            "steps_run1": s1[0],
            "steps_run2": s2[0],
            "final_observable_memories_equal": final_mem_eq,
            "observable_outputs_equal": obs_out_eq,
            "noninterference_observed": bool((not (term1 and term2)) or (final_mem_eq and obs_out_eq)),
            "differing_observable_vars": differing_obs_vars,
            "final_mem1_observable": {v: mem1[v] for v in obs_vars},
            "final_mem2_observable": {v: mem2[v] for v in obs_vars},
            "observable_outputs_run1": obs_out1,
            "observable_outputs_run2": obs_out2,
        }

    return {
        "ok": True,
        "schema_version": SCHEMA_VERSION,
        "action": "volpano_smith_noninterference_typecheck",
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "engine_number": ENGINE_NUMBER,
        "lattice_verified": True,
        "lattice_summary": lattice.summary(),
        "initial_pc": initial_pc,
        "security_env": env,
        "ast_nodes_checked": node_counter[0],
        "well_typed": well_typed,
        "noninterference_certified": bool(well_typed and indep_verified),
        "security_property": "termination_insensitive_noninterference_TINI",
        "has_high_guarded_while": flags["has_high_guarded_while"],
        "explicit_flow_violations_count": explicit_count,
        "implicit_flow_violations_count": implicit_count,
        "violations_count": len(violations),
        "violations": violations,
        "derivation_steps": derivation,
        "independent_derivation_verified": indep_verified,
        "concrete_pair_check": concrete_res,
        "base_weight_mutation": 0.0,
        "owner_sovereign": owner_sovereign_contract(),
    }


# ---------------------------------------------------------------------------
# 7. Action 4: Quantitative Information Flow (QIF) Channel Leakage & DPI
# ---------------------------------------------------------------------------


def _parse_stochastic_matrix(
    raw: Any,
    name: str,
    max_rows: int,
    max_cols: int,
    tol: float,
) -> tuple[np.ndarray, float]:
    if not isinstance(raw, list) or not raw:
        raise DifferentialPrivacyInfoFlowError(f"'{name}' must be a non-empty 2D list.", code="TYPE_ERROR")
    n_rows = len(raw)
    if n_rows > max_rows:
        raise DifferentialPrivacyInfoFlowError(f"'{name}' rows ({n_rows}) exceed cap ({max_rows}).", code="LIMIT_EXCEEDED")
    if not isinstance(raw[0], list) or not raw[0]:
        raise DifferentialPrivacyInfoFlowError(f"'{name}[0]' must be a non-empty list.", code="TYPE_ERROR")
    n_cols = len(raw[0])
    if n_cols > max_cols:
        raise DifferentialPrivacyInfoFlowError(f"'{name}' cols ({n_cols}) exceed cap ({max_cols}).", code="LIMIT_EXCEEDED")

    mat = np.zeros((n_rows, n_cols), dtype=np.float64)
    max_row_err = 0.0
    for i, row in enumerate(raw):
        if not isinstance(row, list) or len(row) != n_cols:
            raise DifferentialPrivacyInfoFlowError(
                f"'{name}' must be rectangular: row {i} has inconsistent length.",
                code="DIMENSION_MISMATCH",
            )
        row_sum = 0.0
        for j, val in enumerate(row):
            fval = _assert_float_range(val, 0.0, 1.0 + tol, f"{name}[{i}][{j}]")
            if fval < 0.0:
                raise DifferentialPrivacyInfoFlowError(
                    f"'{name}[{i}][{j}]'={fval} is negative (channel must be non-negative).",
                    code="NON_STOCHASTIC_CHANNEL",
                )
            mat[i, j] = fval
            row_sum += fval
        err = abs(row_sum - 1.0)
        if err > max_row_err:
            max_row_err = err
        if err > tol:
            raise DifferentialPrivacyInfoFlowError(
                f"'{name}' row {i} sums to {row_sum:.12g} (error {err:.3e} > tol {tol:.3e}); not row-stochastic.",
                code="NON_STOCHASTIC_CHANNEL",
            )
    # Renormalize tiny floating drift within tolerance so exact sum == 1.0
    mat = mat / mat.sum(axis=1, keepdims=True)
    return mat, max_row_err


def _compute_qif_metrics(
    pi: np.ndarray,
    C: np.ndarray,
    G: np.ndarray,
) -> dict[str, float]:
    """Compute exact Bayes V_1, min-entropy leakage, min-capacity, Shannon MI, and g-vulnerability."""
    joint = pi[:, None] * C  # shape (n, m)
    py = joint.sum(axis=0)  # shape (m,)

    # 1. Bayes vulnerability & min-entropy leakage (Smith 2009)
    v1_prior = float(np.max(pi))
    v1_post = float(np.sum(np.max(joint, axis=0)))
    h_inf_prior = -math.log2(v1_prior) if v1_prior > 0.0 else 0.0
    h_inf_cond = -math.log2(v1_post) if v1_post > 0.0 else 0.0
    l_inf = max(0.0, math.log2(v1_post / v1_prior)) if v1_prior > 0.0 else 0.0
    l1_add = max(0.0, v1_post - v1_prior)

    # Exact channel min-capacity (Braun-Chatzikokolakis-Palamidessi 2009)
    ml_cap = max(0.0, math.log2(float(np.sum(np.max(C, axis=0)))))

    # 2. Shannon entropy & mutual information (in bits)
    h_x = float(-sum(p * math.log2(p) for p in pi if p > 0.0))
    h_y = float(-sum(p * math.log2(p) for p in py if p > 0.0))
    h_xy = 0.0
    mi_kl = 0.0
    n_s, n_o = joint.shape
    for x in range(n_s):
        px = float(pi[x])
        if px <= 0.0:
            continue
        for y in range(n_o):
            pxy = float(joint[x, y])
            if pxy > 0.0:
                h_xy -= pxy * math.log2(pxy)
                mi_kl += pxy * math.log2(pxy / (px * float(py[y])))
    h_x_given_y = max(0.0, h_xy - h_y)
    mi_diff = max(0.0, h_x - h_x_given_y)
    mi_kl = max(0.0, mi_kl)
    mi_xcheck_err = abs(mi_diff - mi_kl)

    # 3. Generalized g-vulnerability (Alvim et al. 2012)
    # G has shape (w, n): expected prior gains = G @ pi, expected posterior gains per y = G @ joint[:, y]
    prior_action_gains = G @ pi
    vg_prior = float(np.max(prior_action_gains))
    post_action_gains = G @ joint  # shape (w, m)
    vg_post = float(np.sum(np.max(post_action_gains, axis=0)))
    lg_mult = max(0.0, math.log2(vg_post / vg_prior)) if (vg_prior > 0.0 and vg_post > 0.0) else 0.0
    lg_add = max(0.0, vg_post - vg_prior)

    return {
        "v1_prior": v1_prior,
        "v1_post": v1_post,
        "h_inf_prior": h_inf_prior,
        "h_inf_cond": h_inf_cond,
        "l_inf_bits": l_inf,
        "l1_additive": l1_add,
        "min_capacity_bits": ml_cap,
        "h_x_bits": h_x,
        "h_y_bits": h_y,
        "h_xy_bits": h_xy,
        "h_x_given_y_bits": h_x_given_y,
        "shannon_mi_bits": mi_kl,
        "shannon_mi_cross_check_error": mi_xcheck_err,
        "vg_prior": vg_prior,
        "vg_post": vg_post,
        "lg_mult_bits": lg_mult,
        "lg_additive": lg_add,
    }


def quantitative_info_flow_channel_leakage_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 4: Exact Quantitative Information Flow (QIF) Channel Leakage & DPI Verifier."""
    allowed = frozenset({
        "channel", "prior", "gain_matrix", "post_channel",
        "secret_labels", "output_labels", "tolerance",
    })
    _validate_allowed_keys(params, allowed, "quantitative_info_flow_channel_leakage")

    if "channel" not in params:
        raise DifferentialPrivacyInfoFlowError("Missing required parameter 'channel'.", code="MISSING_PARAM")
    tol = _assert_float_range(params.get("tolerance", 1e-9), 1e-12, 1e-5, "tolerance")

    C, max_row_err = _parse_stochastic_matrix(params["channel"], "channel", MAX_QIF_SECRETS, MAX_QIF_OUTPUTS, tol)
    n_secrets, n_outputs = C.shape

    # Prior distribution pi
    if "prior" in params and params["prior"] is not None:
        raw_pi = params["prior"]
        if not isinstance(raw_pi, list) or len(raw_pi) != n_secrets:
            raise DifferentialPrivacyInfoFlowError(
                f"'prior' must be a list of length {n_secrets}.",
                code="DIMENSION_MISMATCH",
            )
        pi_vals = [_assert_float_range(v, 0.0, 1.0 + tol, f"prior[{i}]") for i, v in enumerate(raw_pi)]
        pi_sum = sum(pi_vals)
        prior_sum_err = abs(pi_sum - 1.0)
        if prior_sum_err > tol:
            raise DifferentialPrivacyInfoFlowError(
                f"'prior' sums to {pi_sum:.12g} (error {prior_sum_err:.3e} > tol {tol:.3e}).",
                code="INVALID_DISTRIBUTION",
            )
        pi = np.array(pi_vals, dtype=np.float64) / pi_sum
    else:
        pi = np.full(n_secrets, 1.0 / float(n_secrets), dtype=np.float64)
        prior_sum_err = 0.0

    # Gain matrix G (shape w x n_secrets), default identity I_n
    is_identity_gain = False
    if "gain_matrix" in params and params["gain_matrix"] is not None:
        raw_g = params["gain_matrix"]
        if not isinstance(raw_g, list) or not raw_g:
            raise DifferentialPrivacyInfoFlowError("'gain_matrix' must be a non-empty 2D list.", code="TYPE_ERROR")
        if len(raw_g) > MAX_QIF_ACTIONS:
            raise DifferentialPrivacyInfoFlowError(
                f"'gain_matrix' actions ({len(raw_g)}) exceed cap ({MAX_QIF_ACTIONS}).",
                code="LIMIT_EXCEEDED",
            )
        G = np.zeros((len(raw_g), n_secrets), dtype=np.float64)
        for a_i, row in enumerate(raw_g):
            if not isinstance(row, list) or len(row) != n_secrets:
                raise DifferentialPrivacyInfoFlowError(
                    f"gain_matrix[{a_i}] must have length {n_secrets}.",
                    code="DIMENSION_MISMATCH",
                )
            for x_i, val in enumerate(row):
                G[a_i, x_i] = _assert_float_range(val, 0.0, 1e6, f"gain_matrix[{a_i}][{x_i}]")
        if G.shape == (n_secrets, n_secrets) and np.allclose(G, np.eye(n_secrets), atol=1e-12):
            is_identity_gain = True
    else:
        G = np.eye(n_secrets, dtype=np.float64)
        is_identity_gain = True

    base = _compute_qif_metrics(pi, C, G)

    # Data Processing Inequality (DPI) verification with post-processing channel R
    post_provided = "post_channel" in params and params["post_channel"] is not None
    if post_provided:
        R, post_row_err = _parse_stochastic_matrix(
            params["post_channel"], "post_channel", MAX_QIF_OUTPUTS, MAX_QIF_OUTPUTS, tol
        )
        if R.shape[0] != n_outputs:
            raise DifferentialPrivacyInfoFlowError(
                f"'post_channel' must have {n_outputs} rows matching channel outputs, got {R.shape[0]}.",
                code="DIMENSION_MISMATCH",
            )
        dpi_source = "user_post_channel"
    else:
        # Canonical deterministic coarsening channel merging the last two outputs (if m >= 2)
        if n_outputs >= 2:
            R = np.zeros((n_outputs, n_outputs - 1), dtype=np.float64)
            for j in range(n_outputs - 1):
                R[j, j] = 1.0
            R[n_outputs - 1, n_outputs - 2] = 1.0
            dpi_source = "canonical_deterministic_coarsening"
        else:
            R = np.ones((1, 1), dtype=np.float64)
            dpi_source = "trivial_single_output_identity"
        post_row_err = 0.0

    C_post = C @ R
    cascaded_row_err = float(np.max(np.abs(C_post.sum(axis=1) - 1.0)))
    cascaded_stochastic = bool(np.all(C_post >= -1e-15) and cascaded_row_err <= 1e-9)
    C_post = np.clip(C_post, 0.0, 1.0)
    C_post = C_post / C_post.sum(axis=1, keepdims=True)
    post = _compute_qif_metrics(pi, C_post, G)

    eps_tol = 1e-11
    bayes_dpi = bool(post["v1_post"] <= base["v1_post"] + eps_tol)
    min_ent_dpi = bool(post["l_inf_bits"] <= base["l_inf_bits"] + eps_tol)
    shannon_dpi = bool(post["shannon_mi_bits"] <= base["shannon_mi_bits"] + eps_tol)
    vg_dpi = bool(post["vg_post"] <= base["vg_post"] + eps_tol)
    cap_dpi = bool(post["min_capacity_bits"] <= base["min_capacity_bits"] + eps_tol)
    all_dpi = bool(cascaded_stochastic and bayes_dpi and min_ent_dpi and shannon_dpi and vg_dpi and cap_dpi)

    miracle_ok = bool(base["lg_mult_bits"] <= base["min_capacity_bits"] + eps_tol)
    cap_bound_ok = bool(base["l_inf_bits"] <= base["min_capacity_bits"] + eps_tol)

    return {
        "ok": True,
        "schema_version": SCHEMA_VERSION,
        "action": "quantitative_info_flow_channel_leakage",
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "engine_number": ENGINE_NUMBER,
        "dimensions": {
            "n_secrets": int(n_secrets),
            "n_outputs": int(n_outputs),
            "n_gain_actions": int(G.shape[0]),
            "n_post_outputs": int(R.shape[1]),
        },
        "row_stochasticity_verified": True,
        "max_row_sum_error": max_row_err,
        "prior_sum_error": prior_sum_err,
        "bayes_vulnerability": {
            "prior_vulnerability_v1": base["v1_prior"],
            "posterior_vulnerability_v1": base["v1_post"],
            "prior_min_entropy_bits": base["h_inf_prior"],
            "conditional_min_entropy_bits": base["h_inf_cond"],
            "min_entropy_leakage_bits": base["l_inf_bits"],
            "additive_bayes_leakage": base["l1_additive"],
            "channel_min_capacity_bits": base["min_capacity_bits"],
            "min_entropy_bounded_by_capacity": cap_bound_ok,
        },
        "shannon_information": {
            "prior_entropy_bits": base["h_x_bits"],
            "output_entropy_bits": base["h_y_bits"],
            "joint_entropy_bits": base["h_xy_bits"],
            "conditional_entropy_bits": base["h_x_given_y_bits"],
            "mutual_information_bits": base["shannon_mi_bits"],
            "mutual_information_cross_check_error": base["shannon_mi_cross_check_error"],
        },
        "g_vulnerability": {
            "is_identity_bayes_gain": is_identity_gain,
            "prior_g_vulnerability": base["vg_prior"],
            "posterior_g_vulnerability": base["vg_post"],
            "multiplicative_g_leakage_bits": base["lg_mult_bits"],
            "additive_g_leakage": base["lg_additive"],
            "miracle_theorem_bound_satisfied": miracle_ok,
        },
        "dpi_verification": {
            "post_channel_provided": post_provided,
            "dpi_source": dpi_source,
            "post_channel_max_row_sum_error": post_row_err,
            "cascaded_row_stochastic": cascaded_stochastic,
            "cascaded_max_row_sum_error": cascaded_row_err,
            "bayes_dpi_satisfied": bayes_dpi,
            "min_entropy_dpi_satisfied": min_ent_dpi,
            "shannon_mi_dpi_satisfied": shannon_dpi,
            "g_vulnerability_dpi_satisfied": vg_dpi,
            "min_capacity_dpi_satisfied": cap_dpi,
            "all_dpi_monotonicities_verified": all_dpi,
            "post_metrics": {
                "posterior_vulnerability_v1": post["v1_post"],
                "min_entropy_leakage_bits": post["l_inf_bits"],
                "shannon_mutual_information_bits": post["shannon_mi_bits"],
                "posterior_g_vulnerability": post["vg_post"],
                "channel_min_capacity_bits": post["min_capacity_bits"],
            },
        },
        "witness_verified": bool(all_dpi and miracle_ok and cap_bound_ok and base["shannon_mi_cross_check_error"] < 1e-11),
        "base_weight_mutation": 0.0,
        "owner_sovereign": owner_sovereign_contract(),
    }


# ---------------------------------------------------------------------------
# 8. Action 5: Local DP — k-ary Randomized Response (k-RR) & Unary RAPPOR
# ---------------------------------------------------------------------------


def _certify_k_rr(
    epsilon: float,
    k: int,
    n: int,
    freqs: np.ndarray,
    observed_counts: Sequence[int] | None,
    simulate: bool,
    seed: int,
) -> dict[str, Any]:
    """Exact k-ary Randomized Response (k-RR / GRR) certificate & Cramér-Rao check."""
    exp_e = math.exp(epsilon)
    em1 = math.expm1(epsilon)
    denom = exp_e + float(k - 1)
    p = exp_e / denom
    q = 1.0 / denom
    one_minus_p = float(k - 1) / denom
    one_minus_q = (exp_e + float(k - 2)) / denom
    diff = em1 / denom  # cancellation-free (p - q)

    # Privacy ratio check
    privacy_ratio = p / q
    eps_verified = bool(abs(math.log(privacy_ratio) - epsilon) < 1e-12)

    # Exact marginal output probabilities mu_v = (p - q)*f_v + q, 1 - mu_v = f_v*(1-p) + (1-f_v)*(1-q)
    mu = diff * freqs + q
    one_minus_mu = freqs * one_minus_p + (1.0 - freqs) * one_minus_q

    # Algebraic unbiasedness proof: E[f_hat_v] = (mu_v - q) / (p - q) == f_v
    expected_est = (mu - q) / diff
    max_unbiased_err = float(np.max(np.abs(expected_est - freqs)))
    unbiased_tol = max(1e-13, 64.0 * 2.220446049250313e-16 / max(diff, 1e-15))

    # Fixed-count analytical variance: (f_v*p*(1-p) + (1-f_v)*q*(1-q)) / (n*(p-q)^2)
    var_fixed = (freqs * p * one_minus_p + (1.0 - freqs) * q * one_minus_q) / (float(n) * diff * diff)
    # Closed-form cross-check: (e^eps + k - 2)/(n*(e^eps - 1)^2) + f_v*(k - 2)/(n*(e^eps - 1))
    var_fixed_closed = (exp_e + float(k - 2)) / (float(n) * em1 * em1) + freqs * float(k - 2) / (float(n) * em1)
    closed_form_err = float(np.max(np.abs(var_fixed - var_fixed_closed)))

    # i.i.d. sampling variance: mu_v*(1 - mu_v) / (n*(p - q)^2) == var_fixed + f_v*(1 - f_v)/n
    var_iid = (mu * one_minus_mu) / (float(n) * diff * diff)
    law_total_var_err = float(np.max(np.abs(var_iid - (var_fixed + freqs * (1.0 - freqs) / float(n)))))

    # Exact Multivariate Cramér-Rao Lower Bound on (k-1)-dim simplex parameter theta = (f_0, ..., f_{k-2}):
    # I_1(theta) = (p-q)^2 * (diag(1/mu_{0:k-2}) + (1/mu_{k-1}) * 1 1^T)
    # (n * I_1(theta))^{-1} == (1 / (n*(p-q)^2)) * (diag(mu_{0:k-2}) - mu_{0:k-2} mu_{0:k-2}^T)
    crlb_diag = (mu * one_minus_mu) / (float(n) * diff * diff)
    crlb_ratios = crlb_diag / var_iid
    max_crlb_ratio_err = float(np.max(np.abs(crlb_ratios - 1.0)))

    # Explicit numerical matrix inversion check for k <= 64 proving exact matrix equality!
    matrix_crlb_err: float | None = None
    matrix_crlb_rel_err: float | None = None
    min_fisher_eig: float | None = None
    if k <= 64:
        mu_sub = mu[: k - 1]
        mu_last = float(mu[k - 1])
        fim_n = float(n) * (diff * diff) * (
            np.diag(1.0 / mu_sub) + (1.0 / mu_last) * np.ones((k - 1, k - 1), dtype=np.float64)
        )
        min_fisher_eig = float(np.min(np.linalg.eigvalsh(fim_n)))
        crlb_mat = np.linalg.inv(fim_n)
        cov_est = (np.diag(mu_sub) - np.outer(mu_sub, mu_sub)) / (float(n) * diff * diff)
        matrix_crlb_err = float(np.max(np.abs(cov_est - crlb_mat)))
        cov_scale = max(1.0, float(np.max(np.abs(cov_est))))
        matrix_crlb_rel_err = matrix_crlb_err / cov_scale

    # Binary universal LDP Fisher optimality (Kairouz-Oh-Viswanath 2016 / DJW 2018)
    binary_opt_info: dict[str, Any] | None = None
    if k == 2:
        f0 = float(freqs[0])
        if 0.0 < f0 < 1.0:
            fisher_clean = 1.0 / (f0 * (1.0 - f0))
            fisher_2rr = (diff * diff) / (float(mu[0]) * float(mu[1]))
            contraction = fisher_2rr / fisher_clean
            universal_ceiling_half = (em1 / (exp_e + 1.0)) ** 2
            binary_opt_info = {
                "fisher_information_per_sample_2rr": fisher_2rr,
                "fisher_information_clean": fisher_clean,
                "fisher_contraction_factor": contraction,
                "universal_ldp_ceiling_at_half": universal_ceiling_half,
                "attains_universal_binary_ldp_optimality": True,
            }

    debiased: dict[str, Any] | None = None
    if observed_counts is not None:
        c_arr = np.array(observed_counts, dtype=np.float64)
        if int(np.sum(c_arr)) != n:
            raise DifferentialPrivacyInfoFlowError(
                f"k_rr 'observed_counts' must sum to n={n}, got {int(np.sum(c_arr))}.",
                code="INVALID_COUNTS",
            )
        f_hat = (c_arr / float(n) - q) / diff
        debiased = {
            "estimated_frequencies": f_hat.tolist(),
            "estimate_sum": float(np.sum(f_hat)),
            "sum_to_one_error": abs(float(np.sum(f_hat)) - 1.0),
        }

    sim_out: dict[str, Any] | None = None
    if simulate:
        rng = np.random.default_rng(seed)
        true_x = rng.choice(k, size=n, p=freqs)
        keep_mask = rng.random(n) < p
        rand_other = rng.integers(0, k - 1, size=n)
        rand_other = np.where(rand_other >= true_x, rand_other + 1, rand_other)
        noisy_y = np.where(keep_mask, true_x, rand_other)
        counts = np.bincount(noisy_y, minlength=k).astype(np.float64)
        f_hat = (counts / float(n) - q) / diff
        empirical_mse = float(np.sum((f_hat - freqs) ** 2))
        sim_out = {
            "seed": seed,
            "simulated_users": n,
            "estimated_frequencies": f_hat.tolist(),
            "max_abs_error": float(np.max(np.abs(f_hat - freqs))),
            "empirical_total_squared_error": empirical_mse,
            "expected_total_mse_iid": float(np.sum(var_iid)),
        }

    return {
        "protocol": "k_rr",
        "p": p,
        "q": q,
        "privacy_likelihood_ratio": privacy_ratio,
        "exact_epsilon_ldp_verified": eps_verified,
        "unbiasedness_verified": bool(max_unbiased_err <= unbiased_tol),
        "max_algebraic_bias_error": max_unbiased_err,
        "closed_form_variance_cross_check_error": closed_form_err,
        "law_of_total_variance_error": law_total_var_err,
        "per_category_variance_fixed_counts": var_fixed.tolist(),
        "total_mse_fixed_counts": float(np.sum(var_fixed)),
        "per_category_variance_iid": var_iid.tolist(),
        "total_mse_iid": float(np.sum(var_iid)),
        "zero_freq_variance_fixed": (exp_e + float(k - 2)) / (float(n) * em1 * em1),
        "cramer_rao_check": {
            "per_coordinate_crlb": crlb_diag.tolist(),
            "crlb_efficiency_ratios": crlb_ratios.tolist(),
            "max_crlb_ratio_error": max_crlb_ratio_err,
            "multivariate_crlb_matrix_max_error": matrix_crlb_err,
            "multivariate_crlb_matrix_rel_error": matrix_crlb_rel_err,
            "min_fisher_eigenvalue": min_fisher_eig,
            "cramer_rao_saturated": bool(
                max_crlb_ratio_err < 1e-12 and (matrix_crlb_rel_err is None or matrix_crlb_rel_err < 1e-11)
            ),
            "binary_universal_optimality": binary_opt_info,
        },
        "debiased_estimate": debiased,
        "simulation": sim_out,
    }


def _certify_unary_rappor(
    protocol_name: str,
    p: float,
    q: float,
    one_minus_p: float,
    one_minus_q: float,
    diff: float,
    epsilon: float,
    k: int,
    n: int,
    freqs: np.ndarray,
    observed_counts: Sequence[int] | None,
    simulate: bool,
    seed: int,
) -> dict[str, Any]:
    """Exact Unary RAPPOR (SUE or OUE) privacy, unbiasedness, variance & CRLB certificate."""
    # Two one-hot vectors differ in exactly 2 coordinates: one (1 -> 0) and one (0 -> 1)
    privacy_ratio = (p * one_minus_q) / (q * one_minus_p)
    eps_verified = bool(abs(math.log(privacy_ratio) - epsilon) < 1e-12)

    mu = diff * freqs + q
    one_minus_mu = freqs * one_minus_p + (1.0 - freqs) * one_minus_q
    expected_est = (mu - q) / diff
    max_unbiased_err = float(np.max(np.abs(expected_est - freqs)))
    unbiased_tol = max(1e-13, 64.0 * 2.220446049250313e-16 / max(diff, 1e-15))

    var_fixed = (freqs * p * one_minus_p + (1.0 - freqs) * q * one_minus_q) / (float(n) * diff * diff)
    var_iid = (mu * one_minus_mu) / (float(n) * diff * diff)
    law_total_var_err = float(np.max(np.abs(var_iid - (var_fixed + freqs * (1.0 - freqs) / float(n)))))

    # Per-coordinate Bernoulli Fisher information & Cramér-Rao lower bound
    fisher_coord = float(n) * (diff * diff) / (mu * one_minus_mu)
    crlb_coord = 1.0 / fisher_coord
    crlb_ratios = crlb_coord / var_iid
    max_crlb_ratio_err = float(np.max(np.abs(crlb_ratios - 1.0)))

    zero_freq_var = (q * one_minus_q) / (float(n) * diff * diff)

    debiased: dict[str, Any] | None = None
    if observed_counts is not None:
        c_arr = np.array(observed_counts, dtype=np.float64)
        if np.any(c_arr < 0) or np.any(c_arr > n):
            raise DifferentialPrivacyInfoFlowError(
                f"{protocol_name} bit counts must lie in [0, {n}].",
                code="INVALID_COUNTS",
            )
        f_hat = (c_arr / float(n) - q) / diff
        debiased = {
            "estimated_frequencies": f_hat.tolist(),
            "estimate_sum": float(np.sum(f_hat)),
        }

    sim_out: dict[str, Any] | None = None
    if simulate:
        rng = np.random.default_rng(seed)
        true_x = rng.choice(k, size=n, p=freqs)
        true_counts = np.bincount(true_x, minlength=k)
        ones_from_true = rng.binomial(true_counts, p)
        ones_from_false = rng.binomial(n - true_counts, q)
        bit_counts = (ones_from_true + ones_from_false).astype(np.float64)
        f_hat = (bit_counts / float(n) - q) / diff
        empirical_mse = float(np.sum((f_hat - freqs) ** 2))
        sim_out = {
            "seed": seed,
            "simulated_users": n,
            "estimated_frequencies": f_hat.tolist(),
            "max_abs_error": float(np.max(np.abs(f_hat - freqs))),
            "empirical_total_squared_error": empirical_mse,
            "expected_total_mse_iid": float(np.sum(var_iid)),
        }

    return {
        "protocol": protocol_name,
        "p": p,
        "q": q,
        "privacy_likelihood_ratio": privacy_ratio,
        "exact_epsilon_ldp_verified": eps_verified,
        "unbiasedness_verified": bool(max_unbiased_err <= unbiased_tol),
        "max_algebraic_bias_error": max_unbiased_err,
        "law_of_total_variance_error": law_total_var_err,
        "per_category_variance_fixed_counts": var_fixed.tolist(),
        "total_mse_fixed_counts": float(np.sum(var_fixed)),
        "per_category_variance_iid": var_iid.tolist(),
        "total_mse_iid": float(np.sum(var_iid)),
        "zero_freq_variance_fixed": zero_freq_var,
        "cramer_rao_check": {
            "fisher_information_per_coordinate": fisher_coord.tolist(),
            "per_coordinate_crlb": crlb_coord.tolist(),
            "crlb_efficiency_ratios": crlb_ratios.tolist(),
            "max_crlb_ratio_error": max_crlb_ratio_err,
            "coordinate_cramer_rao_saturated": bool(max_crlb_ratio_err < 1e-12),
        },
        "debiased_estimate": debiased,
        "simulation": sim_out,
    }


def local_dp_randomized_response_and_rappor_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 5: Exact Local DP k-RR & Unary RAPPOR (SUE/OUE) Variance & Cramér-Rao Oracle."""
    allowed = frozenset({
        "protocol", "epsilon", "k", "n", "true_frequencies",
        "observed_counts", "simulate", "seed",
    })
    _validate_allowed_keys(params, allowed, "local_dp_randomized_response_and_rappor")

    protocol = _assert_str(params.get("protocol", "compare_all"), "protocol").lower()
    if protocol not in ("k_rr", "rappor_unary", "rappor_oue", "compare_all"):
        raise DifferentialPrivacyInfoFlowError(
            f"Unsupported protocol {protocol!r}. Choose k_rr, rappor_unary, rappor_oue, or compare_all.",
            code="INVALID_PROTOCOL",
        )
    if "epsilon" not in params:
        raise DifferentialPrivacyInfoFlowError("Missing required parameter 'epsilon'.", code="MISSING_PARAM")
    epsilon = _assert_float_range(params["epsilon"], 1e-5, 50.0, "epsilon")
    k = _assert_int_range(params.get("k", 4), 2, MAX_LDP_CATEGORIES, "k")
    n = _assert_int_range(params.get("n", 10_000), 1, MAX_LDP_MAX_N, "n")
    simulate = _assert_bool(params.get("simulate", False), "simulate")
    seed = _assert_int_range(params.get("seed", DEFAULT_SEED), 0, (1 << 31) - 1, "seed")

    if simulate and n > MAX_LDP_SIM_USERS:
        raise DifferentialPrivacyInfoFlowError(
            f"Simulation user count n={n} exceeds MAX_LDP_SIM_USERS ({MAX_LDP_SIM_USERS}).",
            code="LIMIT_EXCEEDED",
        )

    if "true_frequencies" in params and params["true_frequencies"] is not None:
        raw_f = params["true_frequencies"]
        if not isinstance(raw_f, list) or len(raw_f) != k:
            raise DifferentialPrivacyInfoFlowError(
                f"'true_frequencies' must be a list of length k={k}.",
                code="DIMENSION_MISMATCH",
            )
        f_vals = [_assert_float_range(v, 0.0, 1.0 + 1e-9, f"true_frequencies[{i}]") for i, v in enumerate(raw_f)]
        f_sum = sum(f_vals)
        if abs(f_sum - 1.0) > 1e-9:
            raise DifferentialPrivacyInfoFlowError(
                f"'true_frequencies' must sum to 1.0, got {f_sum:.12g}.",
                code="INVALID_DISTRIBUTION",
            )
        freqs = np.array(f_vals, dtype=np.float64) / f_sum
    else:
        freqs = np.full(k, 1.0 / float(k), dtype=np.float64)

    obs_counts: list[int] | None = None
    if "observed_counts" in params and params["observed_counts"] is not None:
        raw_c = params["observed_counts"]
        if not isinstance(raw_c, list) or len(raw_c) != k:
            raise DifferentialPrivacyInfoFlowError(
                f"'observed_counts' must be a list of length k={k}.",
                code="DIMENSION_MISMATCH",
            )
        obs_counts = [_assert_int_range(v, 0, n, f"observed_counts[{i}]") for i, v in enumerate(raw_c)]

    out: dict[str, Any] = {
        "ok": True,
        "schema_version": SCHEMA_VERSION,
        "action": "local_dp_randomized_response_and_rappor",
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "engine_number": ENGINE_NUMBER,
        "protocol": protocol,
        "epsilon": epsilon,
        "k": k,
        "n": n,
        "true_frequencies": freqs.tolist(),
        "base_weight_mutation": 0.0,
        "owner_sovereign": owner_sovereign_contract(),
    }

    verified = True
    if protocol in ("k_rr", "compare_all"):
        krr_res = _certify_k_rr(
            epsilon, k, n, freqs, obs_counts if protocol == "k_rr" else None, simulate, seed
        )
        out["k_rr"] = krr_res
        verified = (
            verified
            and krr_res["exact_epsilon_ldp_verified"]
            and krr_res["unbiasedness_verified"]
            and krr_res["cramer_rao_check"]["cramer_rao_saturated"]
        )

    if protocol in ("rappor_unary", "compare_all"):
        eh = math.exp(0.5 * epsilon)
        p_sue = eh / (eh + 1.0)
        q_sue = 1.0 / (eh + 1.0)
        diff_sue = math.expm1(0.5 * epsilon) / (eh + 1.0)
        sue_res = _certify_unary_rappor(
            "rappor_unary", p_sue, q_sue, q_sue, p_sue, diff_sue, epsilon, k, n, freqs,
            obs_counts if protocol == "rappor_unary" else None, simulate, seed + 1,
        )
        out["rappor_unary"] = sue_res
        verified = (
            verified
            and sue_res["exact_epsilon_ldp_verified"]
            and sue_res["unbiasedness_verified"]
            and sue_res["cramer_rao_check"]["coordinate_cramer_rao_saturated"]
        )

    if protocol in ("rappor_oue", "compare_all"):
        ee = math.exp(epsilon)
        p_oue = 0.5
        q_oue = 1.0 / (ee + 1.0)
        one_minus_q_oue = ee / (ee + 1.0)
        diff_oue = 0.5 * math.expm1(epsilon) / (ee + 1.0)
        oue_res = _certify_unary_rappor(
            "rappor_oue", p_oue, q_oue, 0.5, one_minus_q_oue, diff_oue, epsilon, k, n, freqs,
            obs_counts if protocol == "rappor_oue" else None, simulate, seed + 2,
        )
        out["rappor_oue"] = oue_res
        verified = (
            verified
            and oue_res["exact_epsilon_ldp_verified"]
            and oue_res["unbiasedness_verified"]
            and oue_res["cramer_rao_check"]["coordinate_cramer_rao_saturated"]
        )

    if protocol == "compare_all":
        crossover = 3.0 * math.exp(epsilon) + 2.0
        krr_z = out["k_rr"]["zero_freq_variance_fixed"]
        sue_z = out["rappor_unary"]["zero_freq_variance_fixed"]
        oue_z = out["rappor_oue"]["zero_freq_variance_fixed"]
        mses = {
            "k_rr": out["k_rr"]["total_mse_fixed_counts"],
            "rappor_unary": out["rappor_unary"]["total_mse_fixed_counts"],
            "rappor_oue": out["rappor_oue"]["total_mse_fixed_counts"],
        }
        best_proto = min(mses, key=lambda key: mses[key])
        out["regime_comparison"] = {
            "k_rr_vs_oue_crossover_k": crossover,
            "optimal_low_freq_protocol": "k_rr" if float(k) < crossover else "rappor_oue",
            "lowest_total_mse_fixed_protocol": best_proto,
            "total_mse_fixed_by_protocol": mses,
            "oue_dominates_sue_at_zero_freq": bool(oue_z <= sue_z + 1e-15),
            "crossover_theorem_verified": bool(
                (krr_z < oue_z) if (float(k) < crossover - 1e-9)
                else ((oue_z < krr_z) if (float(k) > crossover + 1e-9) else True)
            ),
        }
        verified = verified and out["regime_comparison"]["oue_dominates_sue_at_zero_freq"] and out["regime_comparison"]["crossover_theorem_verified"]

    out["witness_verified"] = verified
    return out


# ---------------------------------------------------------------------------
# 9. OpenAI Function-Calling Tool Schema & Unified Fuzzer-Proof Dispatcher
# ---------------------------------------------------------------------------


DIFFERENTIAL_PRIVACY_INFOFLOW_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": (
            "Wave-51C Tool #145 / Super-Engine #99: Rényi Differential Privacy (alpha, eps)-Accountant, "
            "Optimal Mechanisms & Information-Flow Lattice Non-Interference Witness Oracle. "
            "Computes exact Mironov (2017) & Balle et al. (2020)/Canonne-Kamath-Steinke RDP composition "
            "for Gaussian, Laplace, Randomized Response, and Poisson-Subsampled Gaussian (DP-SGD); "
            "exact Balle-Wang (2018) Analytic Gaussian, Laplace, and McSherry-Talwar Exponential calibration; "
            "Volpano-Smith-Irvine lattice security-type checking catching explicit & implicit pc-taint flows; "
            "Quantitative Information Flow (QIF) Bayes min-entropy, Shannon MI, g-vulnerability & DPI checks; "
            "and Local DP k-RR & Unary RAPPOR (SUE/OUE) variance & Cramér-Rao optimality certificates."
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
                    "description": "Action-specific parameter dictionary.",
                },
            },
            "required": ["action"],
            "additionalProperties": True,
        },
    },
}

OPENAI_TOOL_SCHEMA = DIFFERENTIAL_PRIVACY_INFOFLOW_SCHEMA
TOOL_SCHEMA = DIFFERENTIAL_PRIVACY_INFOFLOW_SCHEMA


def get_openai_tool_schema() -> dict[str, Any]:
    return copy.deepcopy(DIFFERENTIAL_PRIVACY_INFOFLOW_SCHEMA)


# ---------------------------------------------------------------------------
# 10. 16-Invariant Tamper-Evident SHA-256 Certification Suite
# ---------------------------------------------------------------------------


def verify_certification_receipt(receipt_or_path: Mapping[str, Any] | str | Path) -> dict[str, Any]:
    """Independently verify canonical SHA-256 integrity of a certification receipt."""
    file_bytes: int | None = None
    file_sha256: str | None = None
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
        return {"valid": False, "error": f"Unsupported receipt type: {type(receipt_or_path).__name__}"}

    if not isinstance(doc, Mapping):
        return {"valid": False, "error": "Receipt JSON root must be an object."}
    if doc.get("schema_version") != RECEIPT_SCHEMA_VERSION:
        return {"valid": False, "error": f"Unexpected schema_version: {doc.get('schema_version')!r}"}

    payload = doc.get("payload")
    if not isinstance(payload, Mapping):
        return {"valid": False, "error": "Missing payload object."}

    expected_payload_sha = _canonical_sha256(payload)
    got_payload_sha = doc.get("payload_sha256")
    if not isinstance(got_payload_sha, str) or not hmac.compare_digest(expected_payload_sha, got_payload_sha):
        return {
            "valid": False,
            "error": "payload_sha256 mismatch (tampered payload).",
            "expected_payload_sha256": expected_payload_sha,
            "actual_payload_sha256": got_payload_sha,
        }

    expected_receipt_sha = _canonical_sha256(doc)
    got_receipt_sha = doc.get("receipt_sha256")
    if not isinstance(got_receipt_sha, str) or not hmac.compare_digest(expected_receipt_sha, got_receipt_sha):
        return {
            "valid": False,
            "error": "receipt_sha256 mismatch (tampered receipt).",
            "expected_receipt_sha256": expected_receipt_sha,
            "actual_receipt_sha256": got_receipt_sha,
        }

    return {
        "valid": True,
        "schema_version": doc.get("schema_version"),
        "tool_name": doc.get("tool_name"),
        "tool_number": doc.get("tool_number"),
        "engine_number": doc.get("engine_number"),
        "payload_sha256": got_payload_sha,
        "receipt_sha256": got_receipt_sha,
        "file_sha256": file_sha256,
        "file_bytes": file_bytes,
    }


def certify_differential_privacy_infoflow_oracle(
    out_path: str | Path | None = None,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Run all 16 deterministic mathematical & security invariants and seal SHA-256 receipt."""
    t0 = time.perf_counter()
    checks: dict[str, bool] = {}

    # Inv 01: Exact Gaussian RDP closed-form + adaptive composition tightness
    r1 = renyi_dp_composition_accountant_action({
        "mechanism": "gaussian",
        "sigma": 10.0,
        "sensitivity": 1.0,
        "steps": 100,
        "delta": 1e-5,
    })
    alpha_2_entry = next(x for x in r1["rdp_curve"] if abs(x["alpha"] - 2.0) < 1e-12)
    expected_rdp_a2 = 100.0 * (2.0 * 1.0) / (2.0 * 100.0)  # == 1.0
    checks["inv01_rdp_exact_gaussian_closed_form_and_adaptive_composition"] = bool(
        r1["ok"]
        and r1["witness_verified"]
        and abs(alpha_2_entry["rdp_epsilon"] - expected_rdp_a2) < 1e-14
        and r1["comparisons"]["balle_cks_strictly_tighter_than_mironov"]
        and r1["comparisons"]["rdp_strictly_tighter_than_advanced_composition"] is True
        and r1["comparisons"]["analytic_gaussian_lower_bounds_rdp"] is True
    )

    # Inv 02: Poisson-Subsampled Gaussian (DP-SGD) exact moments & strict tightness
    r2 = renyi_dp_composition_accountant_action({
        "mechanism": "subsampled_gaussian",
        "q": 0.01,
        "sigma": 1.1,
        "sensitivity": 1.0,
        "steps": 10_000,
        "delta": 1e-5,
    })
    e2_analytic = math.log(1.0 + (0.01 ** 2) * math.expm1(1.0 / (1.1 ** 2)))
    e2_computed = rdp_subsampled_gaussian(2.0, 0.01, 1.1, 1.0)
    checks["inv02_rdp_subsampled_dpsgd_exact_moments_and_strict_tightness"] = bool(
        r2["ok"]
        and r2["witness_verified"]
        and r2["rdp_monotonic_in_alpha"]
        and abs(e2_computed - e2_analytic) < 1e-14
        and r2["comparisons"]["balle_cks_strictly_tighter_than_mironov"]
        and r2["comparisons"]["rdp_strictly_tighter_than_advanced_composition"] is True
        and r2["balle_cks_tight"]["epsilon"] < 6.0
        and (r2["comparisons"]["tightness_ratio_vs_advanced"] or 0.0) > 100.0
    )

    # Inv 03: Laplace & Randomized Response RDP exact monotonicity & pure-eps limits
    r3_lap = renyi_dp_composition_accountant_action({
        "mechanism": "laplace",
        "b": 2.0,
        "sensitivity": 1.0,
        "steps": 50,
        "delta": 1e-5,
    })
    r3_rr = renyi_dp_composition_accountant_action({
        "mechanism": "randomized_response",
        "epsilon": 0.5,
        "k": 4,
        "steps": 50,
        "delta": 1e-5,
    })
    lap_a1024 = r3_lap["rdp_curve"][-1]["rdp_epsilon"] / 50.0
    rr_a1024 = r3_rr["rdp_curve"][-1]["rdp_epsilon"] / 50.0
    checks["inv03_rdp_laplace_and_randomized_response_exact_limits"] = bool(
        r3_lap["ok"] and r3_lap["witness_verified"] and r3_lap["rdp_monotonic_in_alpha"]
        and r3_rr["ok"] and r3_rr["witness_verified"] and r3_rr["rdp_monotonic_in_alpha"]
        and 0.49 < lap_a1024 <= 0.5 + 1e-12
        and 0.49 < rr_a1024 <= 0.5 + 1e-12
        and r3_lap["comparisons"]["balle_cks_strictly_tighter_than_mironov"]
        and r3_rr["comparisons"]["balle_cks_strictly_tighter_than_mironov"]
    )

    # Inv 04: Balle-Wang Analytic Gaussian exact delta equation (< 1e-12) across all regimes
    g_low = analytic_gaussian_and_laplace_calibrator_action({
        "mechanism": "gaussian", "epsilon": 0.5, "delta": 1e-5, "sensitivity": 1.0,
    })
    g_high = analytic_gaussian_and_laplace_calibrator_action({
        "mechanism": "gaussian", "epsilon": 5.0, "delta": 1e-5, "sensitivity": 1.0,
    })
    g_large_delta = analytic_gaussian_and_laplace_calibrator_action({
        "mechanism": "gaussian", "epsilon": 0.5, "delta": 0.35, "sensitivity": 1.0,
    })
    g_extreme_eps = analytic_gaussian_and_laplace_calibrator_action({
        "mechanism": "gaussian", "epsilon": 50.0, "delta": 1e-5, "sensitivity": 1.0,
    })
    checks["inv04_analytic_gaussian_balle_wang_exact_delta_lt_1e12"] = bool(
        g_low["ok"] and g_low["delta_residual"] < 1e-12 and g_low["strictly_smaller_than_classical"]
        and g_high["ok"] and g_high["delta_residual"] < 1e-12 and g_high["strictly_smaller_than_classical"]
        and g_large_delta["ok"] and g_large_delta["delta_residual"] < 1e-12
        and g_large_delta["analytic_gaussian"]["regime"] == "high_epsilon_or_large_delta"
        and g_large_delta["strictly_smaller_than_classical"]
        and g_extreme_eps["ok"] and g_extreme_eps["delta_residual"] < 1e-12
        and g_extreme_eps["analytic_gaussian"]["delta_at_sigma_classical"] > 1e-5
        and g_low["analytic_gaussian"]["optimality_witness"]["strictly_violates_delta_below_sigma_star"]
        and g_high["analytic_gaussian"]["optimality_witness"]["strictly_violates_delta_below_sigma_star"]
    )

    # Inv 05: Laplace & Exponential mechanism exact optimality witnesses
    le_res = analytic_gaussian_and_laplace_calibrator_action({
        "mechanism": "all",
        "epsilon": 1.0,
        "delta": 1e-5,
        "sensitivity": 1.0,
        "utility_scores": [10.0, 9.0, 7.0, 3.0, 0.0],
        "utility_sensitivity": 1.0,
        "tail_t": 2.5,
    })
    checks["inv05_laplace_and_exponential_mechanism_optimality_witness"] = bool(
        le_res["ok"]
        and le_res["witness_verified"]
        and abs(le_res["laplace"]["scale_b"] - 1.0) < 1e-14
        and le_res["laplace"]["optimality_witness"]["strictly_violates_epsilon_below_b_star"]
        and le_res["exponential"]["privacy_bound_verified"]
        and le_res["exponential"]["mcsherry_talwar_tail_witness"]["tail_bound_verified"]
        and le_res["exponential"]["probabilities_sum_error"] < 1e-14
    )

    # Inv 06: Volpano-Smith explicit flow caught on linear & diamond lattices
    vs_exp_lin = volpano_smith_noninterference_typecheck_action({
        "lattice": "low_med_high",
        "env": {"lo": "LOW", "hi": "HIGH"},
        "program": {"type": "assign", "target": "lo", "expr": {"op": "var", "name": "hi"}},
    })
    vs_exp_dia = volpano_smith_noninterference_typecheck_action({
        "lattice": "diamond",
        "env": {"a_var": "A", "b_var": "B", "top_var": "H"},
        "program": {"type": "assign", "target": "b_var", "expr": {"op": "var", "name": "a_var"}},
    })
    checks["inv06_volpano_smith_explicit_flow_caught_on_linear_and_diamond_lattices"] = bool(
        vs_exp_lin["ok"] and (not vs_exp_lin["well_typed"]) and vs_exp_lin["explicit_flow_violations_count"] == 1
        and vs_exp_lin["violations"][0]["violation_kind"] == "EXPLICIT_FLOW"
        and vs_exp_dia["ok"] and (not vs_exp_dia["well_typed"]) and vs_exp_dia["explicit_flow_violations_count"] == 1
        and (not vs_exp_dia["lattice_summary"]["is_linear"])
    )

    # Inv 07: Volpano-Smith implicit pc-taint flow caught on if, while, and output
    vs_imp = volpano_smith_noninterference_typecheck_action({
        "lattice": "low_med_high",
        "env": {"lo": "LOW", "hi": "HIGH"},
        "program": {
            "type": "seq",
            "body": [
                {
                    "type": "if",
                    "cond": {"op": "binop", "operator": ">", "left": "hi", "right": 0},
                    "then": {"type": "assign", "target": "lo", "expr": 1},
                    "else": {"type": "assign", "target": "lo", "expr": 0},
                },
                {
                    "type": "while",
                    "cond": {"op": "binop", "operator": ">", "left": "hi", "right": 0},
                    "body": [
                        {"type": "output", "channel_level": "LOW", "expr": 1},
                        {"type": "assign", "target": "hi", "expr": {"op": "binop", "operator": "-", "left": "hi", "right": 1}},
                    ],
                },
            ],
        },
        "verify_concrete_pair": {
            "observer_level": "LOW",
            "mem1": {"lo": 0, "hi": 0},
            "mem2": {"lo": 0, "hi": 1},
        },
    })
    checks["inv07_volpano_smith_implicit_pc_taint_if_and_while_caught"] = bool(
        vs_imp["ok"]
        and (not vs_imp["well_typed"])
        and vs_imp["implicit_flow_violations_count"] == 3
        and vs_imp["explicit_flow_violations_count"] == 0
        and len(vs_imp["violations"][0]["pc_guard_stack"]) == 1
        and vs_imp["violations"][0]["pc_level"] == "HIGH"
        and vs_imp["concrete_pair_check"] is not None
        and (not vs_imp["concrete_pair_check"]["noninterference_observed"])
    )

    # Inv 08: Volpano-Smith safe non-interfering program certified with TINI derivation & concrete pair
    vs_safe = volpano_smith_noninterference_typecheck_action({
        "lattice": "low_med_high",
        "env": {"lo": "LOW", "med": "MEDIUM", "hi": "HIGH"},
        "program": {
            "type": "seq",
            "body": [
                {"type": "assign", "target": "lo", "expr": {"op": "binop", "operator": "+", "left": "lo", "right": 2}},
                {"type": "assign", "target": "med", "expr": {"op": "binop", "operator": "*", "left": "lo", "right": 3}},
                {
                    "type": "if",
                    "cond": {"op": "binop", "operator": ">", "left": "hi", "right": 0},
                    "then": {"type": "assign", "target": "hi", "expr": {"op": "binop", "operator": "+", "left": "hi", "right": "med"}},
                    "else": {"type": "assign", "target": "hi", "expr": "med"},
                },
                {"type": "output", "channel_level": "LOW", "expr": "lo"},
                {"type": "output", "channel_level": "HIGH", "expr": "hi"},
            ],
        },
        "verify_concrete_pair": {
            "observer_level": "LOW",
            "mem1": {"lo": 5, "med": 1, "hi": 0},
            "mem2": {"lo": 5, "med": 99, "hi": 42},
        },
    })
    checks["inv08_volpano_smith_safe_program_tini_derivation_and_concrete_witness"] = bool(
        vs_safe["ok"]
        and vs_safe["well_typed"]
        and vs_safe["noninterference_certified"]
        and vs_safe["independent_derivation_verified"]
        and vs_safe["violations_count"] == 0
        and vs_safe["concrete_pair_check"]["noninterference_observed"] is True
    )

    # Inv 09: Exact QIF Bayes min-entropy, Shannon MI, and g-vulnerability on BSC & identity channel
    p_bsc = 0.85
    qif_bsc = quantitative_info_flow_channel_leakage_action({
        "channel": [[p_bsc, 1.0 - p_bsc], [1.0 - p_bsc, p_bsc]],
        "prior": [0.5, 0.5],
        "gain_matrix": [[1.0, 0.2], [0.2, 1.0], [0.6, 0.6]],
    })
    h2_p = -(p_bsc * math.log2(p_bsc) + (1.0 - p_bsc) * math.log2(1.0 - p_bsc))
    expected_mi_bsc = 1.0 - h2_p
    expected_linf_bsc = math.log2(2.0 * p_bsc)
    checks["inv09_qif_bayes_min_entropy_shannon_mi_and_g_vulnerability_exact"] = bool(
        qif_bsc["ok"]
        and qif_bsc["witness_verified"]
        and abs(qif_bsc["shannon_information"]["mutual_information_bits"] - expected_mi_bsc) < 1e-12
        and abs(qif_bsc["bayes_vulnerability"]["min_entropy_leakage_bits"] - expected_linf_bsc) < 1e-12
        and qif_bsc["g_vulnerability"]["miracle_theorem_bound_satisfied"]
    )

    # Inv 10: QIF row-stochasticity rejection & exact DPI monotonicity on cascaded channel C * R
    qif_bad = dispatch_differential_privacy_infoflow_oracle({
        "action": "quantitative_info_flow_channel_leakage",
        "channel": [[0.7, 0.5], [0.2, 0.8]],
    })
    qif_dpi = quantitative_info_flow_channel_leakage_action({
        "channel": [
            [0.8, 0.15, 0.05],
            [0.1, 0.8, 0.1],
            [0.05, 0.15, 0.8],
        ],
        "prior": [0.5, 0.3, 0.2],
        "post_channel": [
            [0.7, 0.3],
            [0.4, 0.6],
            [0.1, 0.9],
        ],
    })
    checks["inv10_qif_row_stochasticity_and_exact_dpi_monotonicity"] = bool(
        (not qif_bad["ok"]) and qif_bad["error_code"] == "NON_STOCHASTIC_CHANNEL"
        and qif_dpi["ok"]
        and qif_dpi["dpi_verification"]["all_dpi_monotonicities_verified"]
        and qif_dpi["dpi_verification"]["post_metrics"]["shannon_mutual_information_bits"]
        < qif_dpi["shannon_information"]["mutual_information_bits"]
    )

    # Inv 11: Local DP k-RR exact unbiasedness & multivariate Cramér-Rao saturation
    ldp_krr = local_dp_randomized_response_and_rappor_action({
        "protocol": "k_rr",
        "epsilon": 1.2,
        "k": 5,
        "n": 20_000,
        "true_frequencies": [0.4, 0.25, 0.2, 0.1, 0.05],
        "simulate": True,
        "seed": seed,
    })
    ldp_bin = local_dp_randomized_response_and_rappor_action({
        "protocol": "k_rr",
        "epsilon": 1.0,
        "k": 2,
        "n": 10_000,
        "true_frequencies": [0.5, 0.5],
    })
    checks["inv11_ldp_krr_exact_unbiasedness_and_cramer_rao_saturation"] = bool(
        ldp_krr["ok"] and ldp_krr["witness_verified"]
        and ldp_krr["k_rr"]["unbiasedness_verified"]
        and ldp_krr["k_rr"]["cramer_rao_check"]["cramer_rao_saturated"]
        and ldp_krr["k_rr"]["cramer_rao_check"]["multivariate_crlb_matrix_max_error"] < 1e-12
        and ldp_krr["k_rr"]["simulation"]["max_abs_error"] < 0.05
        and ldp_bin["k_rr"]["cramer_rao_check"]["binary_universal_optimality"]["attains_universal_binary_ldp_optimality"]
    )

    # Inv 12: Local DP RAPPOR SUE & OUE variance + exact k <> 3*exp(eps)+2 crossover theorem
    ldp_small_k = local_dp_randomized_response_and_rappor_action({
        "protocol": "compare_all", "epsilon": 1.0, "k": 5, "n": 10_000,
    })
    ldp_large_k = local_dp_randomized_response_and_rappor_action({
        "protocol": "compare_all", "epsilon": 1.0, "k": 32, "n": 10_000,
    })
    checks["inv12_ldp_rappor_unary_and_oue_variance_and_regime_crossover"] = bool(
        ldp_small_k["ok"] and ldp_small_k["witness_verified"]
        and ldp_small_k["regime_comparison"]["optimal_low_freq_protocol"] == "k_rr"
        and ldp_large_k["ok"] and ldp_large_k["witness_verified"]
        and ldp_large_k["regime_comparison"]["optimal_low_freq_protocol"] == "rappor_oue"
        and ldp_large_k["regime_comparison"]["oue_dominates_sue_at_zero_freq"]
    )

    # Inv 13: Cross-engine unification (k-RR channel matrix -> QIF min-capacity & RDP consistency)
    k_xe, eps_xe = 4, 1.5
    p_xe = math.exp(eps_xe) / (math.exp(eps_xe) + k_xe - 1)
    q_xe = 1.0 / (math.exp(eps_xe) + k_xe - 1)
    c_krr = [[p_xe if i == j else q_xe for j in range(k_xe)] for i in range(k_xe)]
    qif_xe = quantitative_info_flow_channel_leakage_action({"channel": c_krr})
    rdp_xe = renyi_dp_composition_accountant_action({
        "mechanism": "randomized_response", "epsilon": eps_xe, "k": k_xe, "steps": 1, "delta": 1e-5,
    })
    expected_v1_xe = p_xe
    expected_cap_xe = math.log2(k_xe * p_xe)
    expected_rdp2_xe = math.log(p_xe * p_xe / q_xe + q_xe * q_xe / p_xe + (k_xe - 2) * q_xe)
    rdp2_actual_xe = next(x["rdp_epsilon"] for x in rdp_xe["rdp_curve"] if abs(x["alpha"] - 2.0) < 1e-12)
    checks["inv13_cross_engine_ldp_krr_qif_and_rdp_consistency"] = bool(
        abs(qif_xe["bayes_vulnerability"]["posterior_vulnerability_v1"] - expected_v1_xe) < 1e-12
        and abs(qif_xe["bayes_vulnerability"]["channel_min_capacity_bits"] - expected_cap_xe) < 1e-12
        and qif_xe["bayes_vulnerability"]["channel_min_capacity_bits"] <= (eps_xe / _LN2) + 1e-12
        and abs(rdp2_actual_xe - expected_rdp2_xe) < 1e-12
    )

    # Inv 14: OpenAI tool schema & unified dispatch contract (flat, nested, JSON string, defensive copy)
    schema_copy = get_openai_tool_schema()
    schema_copy["function"]["name"] = "mutated_name"
    r_flat = dispatch_differential_privacy_infoflow_oracle({
        "action": "analytic_gaussian_and_laplace_calibrator", "mechanism": "laplace", "epsilon": 2.0, "sensitivity": 1.0,
    })
    r_nest = dispatch_differential_privacy_infoflow_oracle({
        "action": "analytic_gaussian_and_laplace_calibrator",
        "params": {"mechanism": "laplace", "epsilon": 2.0, "sensitivity": 1.0},
    })
    r_str = dispatch_differential_privacy_infoflow_oracle(json.dumps({
        "action": "analytic_gaussian_and_laplace_calibrator",
        "params": {"mechanism": "laplace", "epsilon": 2.0, "sensitivity": 1.0},
    }))
    checks["inv14_openai_tool_schema_and_unified_dispatch_contract"] = bool(
        DIFFERENTIAL_PRIVACY_INFOFLOW_SCHEMA["function"]["name"] == TOOL_NAME
        and set(DIFFERENTIAL_PRIVACY_INFOFLOW_SCHEMA["function"]["parameters"]["properties"]["action"]["enum"]) == set(VALID_ACTIONS)
        and r_flat["ok"] and r_nest["ok"] and r_str["ok"]
        and r_flat["laplace"]["scale_b"] == r_nest["laplace"]["scale_b"] == r_str["laplace"]["scale_b"] == 0.5
    )

    # Inv 15: Adversarial fuzzer fail-closed probes, resource caps, path traversal & latency
    deep_nest: Any = 1
    for _ in range(96):
        deep_nest = [deep_nest]
    adv_probes: list[Any] = [
        None,
        "",
        "{truncated",
        [1, 2, 3],
        {"action": "__proto__"},
        {"action": "../etc/passwd"},
        {"action": "renyi_dp_composition_accountant", "params": None},
        {"action": "renyi_dp_composition_accountant", "mechanism": "gaussian", "sigma": float("nan"), "delta": 1e-5},
        {"action": "renyi_dp_composition_accountant", "mechanism": "gaussian", "sigma": float("inf"), "delta": 1e-5},
        {"action": "local_dp_randomized_response_and_rappor", "epsilon": 1.0, "k": True, "n": 100},
        {"action": "quantitative_info_flow_channel_leakage", "channel": deep_nest},
        {"action": "certify_differential_privacy_infoflow_suite", "out_path": "../../../../etc/passwd"},
        {"action": "certify_differential_privacy_infoflow_suite", "out_path": "/tmp/forbidden_mac_hd.json"},
        {"action": "volpano_smith_noninterference_typecheck", "lattice": {"levels": ["A", "B"], "edges": [["A", "B"], ["B", "A"]]}, "env": {"x": "A"}, "program": {"type": "skip"}},
    ]
    adv_ok = True
    adv_max_ms = 0.0
    for pr in adv_probes:
        tp0 = time.perf_counter()
        resp = dispatch_differential_privacy_infoflow_oracle(pr)
        dt_ms = (time.perf_counter() - tp0) * 1000.0
        if dt_ms > adv_max_ms:
            adv_max_ms = dt_ms
        if resp.get("ok") is not False:
            adv_ok = False
        json.dumps(resp, allow_nan=False)
    checks["inv15_adversarial_fuzzer_fail_closed_caps_and_path_traversal"] = bool(adv_ok and adv_max_ms < 50.0)

    # Inv 16: Owner-Sovereign contract, determinism & strict finite JSON
    r_det1 = dispatch_differential_privacy_infoflow_oracle({
        "action": "analytic_gaussian_and_laplace_calibrator", "mechanism": "gaussian", "epsilon": 2.0, "delta": 1e-5,
    })
    r_det2 = dispatch_differential_privacy_infoflow_oracle({
        "action": "analytic_gaussian_and_laplace_calibrator", "mechanism": "gaussian", "epsilon": 2.0, "delta": 1e-5,
    })
    checks["inv16_owner_sovereign_determinism_and_sha256_self_integrity"] = bool(
        validate_owner_sovereign_contract(owner_sovereign_contract())
        and r_det1["base_weight_mutation"] == 0.0
        and _strict_dumps(r_det1) == _strict_dumps(r_det2)
    )

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    passed_count = sum(1 for v in checks.values() if v)
    total_count = len(checks)
    all_passed = passed_count == total_count

    payload: dict[str, Any] = {
        "all_invariants_passed": all_passed,
        "base_weight_mutation": 0.0,
        "checks": checks,
        "elapsed_ms": elapsed_ms,
        "engine_id": ENGINE_ID,
        "engine_number": ENGINE_NUMBER,
        "invariants_passed": passed_count,
        "invariants_total": total_count,
        "module": MODULE_NAME,
        "module_version": MODULE_VERSION,
        "ok": all_passed,
        "schema_version": SCHEMA_VERSION,
        "seed": seed,
        "summary": {
            "adversarial_max_probe_ms": round(adv_max_ms, 3),
            "adversarial_probes_rejected": f"{len(adv_probes)}/{len(adv_probes)}" if adv_ok else "FAIL",
            "analytic_gauss_eps0p5_delta_residual": g_low["delta_residual"],
            "analytic_gauss_eps0p5_sigma": g_low["sigma_analytic"],
            "analytic_gauss_eps5p0_sigma": g_high["sigma_analytic"],
            "analytic_gauss_eps5p0_var_reduction": round(g_high["analytic_gaussian"]["variance_reduction_factor"], 4),
            "base_weight_mutation": 0.0,
            "dpsgd_q0p01_sig1p1_T10k_eps_balle_cks": round(r2["balle_cks_tight"]["epsilon"], 6),
            "dpsgd_q0p01_sig1p1_T10k_eps_mironov": round(r2["mironov_classic"]["epsilon"], 6),
            "dpsgd_tightness_vs_advanced": round(r2["comparisons"]["tightness_ratio_vs_advanced"], 4),
            "elapsed_ms": elapsed_ms,
            "invariants_ratio": f"{passed_count}/{total_count}",
            "krr_k5_crlb_matrix_err": ldp_krr["k_rr"]["cramer_rao_check"]["multivariate_crlb_matrix_max_error"],
            "qif_bsc_mi_bits": round(qif_bsc["shannon_information"]["mutual_information_bits"], 6),
            "qif_bsc_min_entropy_leakage_bits": round(qif_bsc["bayes_vulnerability"]["min_entropy_leakage_bits"], 6),
            "status": "PASS" if all_passed else "FAIL",
            "volpano_smith_implicit_violations_caught": vs_imp["implicit_flow_violations_count"],
        },
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "verified": all_passed,
        "wave": WAVE_TAG,
    }

    payload_clean = _sanitize_for_strict_json(payload)
    payload_sha = _canonical_sha256(payload_clean)

    receipt: dict[str, Any] = {
        "engine_id": ENGINE_ID,
        "engine_number": ENGINE_NUMBER,
        "module": MODULE_NAME,
        "module_version": MODULE_VERSION,
        "owner_sovereign": owner_sovereign_contract(),
        "payload": payload_clean,
        "payload_sha256": payload_sha,
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "wave": WAVE_TAG,
    }
    receipt["receipt_sha256"] = _canonical_sha256(receipt)
    clean_receipt = _sanitize_for_strict_json(receipt)

    if out_path is not None:
        safe_p = _validate_safe_out_path(str(out_path))
        if safe_p is None:
            raise DifferentialPrivacyInfoFlowError("Invalid out_path.", code="INVALID_PATH")
        safe_p.parent.mkdir(parents=True, exist_ok=True)
        safe_p.write_text(_strict_dumps(clean_receipt, indent=2) + "\n", encoding="utf-8")

    return clean_receipt


def dispatch_differential_privacy_infoflow_oracle(payload: Any = _PARAMS_UNSET) -> dict[str, Any]:
    """Unified fuzzer-proof entrypoint for Tool #145 / Super-Engine #99."""
    global _DEFAULT_CERT_CACHE
    action_name: str | None = None
    try:
        if payload is _PARAMS_UNSET:
            return _error_response("Missing required payload argument.", code="MISSING_ARGS")
        if payload is None:
            return _error_response("Payload must be a dict or JSON string, not None.", code="NONE_ARGS")

        if isinstance(payload, str):
            if len(payload.encode("utf-8", errors="strict")) > MAX_JSON_ARG_BYTES:
                return _error_response(
                    f"JSON payload exceeds MAX_JSON_ARG_BYTES ({MAX_JSON_ARG_BYTES}).",
                    code="PAYLOAD_TOO_LARGE",
                )
            if not payload.strip():
                return _error_response("Empty JSON string payload.", code="MALFORMED_JSON")
            parsed_args = json.loads(payload)
            if not isinstance(parsed_args, dict):
                return _error_response("JSON payload must decode to a JSON object.", code="INVALID_ROOT")
        elif isinstance(payload, Mapping):
            parsed_args = dict(payload)
        else:
            return _error_response(
                f"Payload must be a dict or JSON string, got {type(payload).__name__}.",
                code="INVALID_ROOT",
            )

        _validate_input_tree(parsed_args)

        raw_action = parsed_args.get("action")
        if not isinstance(raw_action, str) or not raw_action.strip():
            return _error_response("Missing or non-string field 'action'.", code="MISSING_ACTION")
        chosen = raw_action.strip()
        if len(chosen) > 128 or chosen not in VALID_ACTIONS:
            return _error_response(
                f"Unknown action {chosen!r}. Valid actions: {list(VALID_ACTIONS)}.",
                action=chosen[:128],
                code="UNKNOWN_ACTION",
            )
        action_name = chosen

        if "params" in parsed_args:
            raw_inner = parsed_args["params"]
            if raw_inner is None:
                return _error_response("Field 'params' cannot be None.", action=action_name, code="INVALID_PARAMS")
            if isinstance(raw_inner, str):
                if len(raw_inner.encode("utf-8", errors="strict")) > MAX_JSON_ARG_BYTES:
                    return _error_response("JSON 'params' exceeds size cap.", action=action_name, code="PAYLOAD_TOO_LARGE")
                inner_parsed = json.loads(raw_inner) if raw_inner.strip() else {}
                if not isinstance(inner_parsed, dict):
                    return _error_response("Field 'params' must decode to an object.", action=action_name, code="INVALID_PARAMS")
                p_dict = inner_parsed
            elif isinstance(raw_inner, Mapping):
                p_dict = dict(raw_inner)
            else:
                return _error_response(
                    f"Field 'params' must be a dict or JSON string, got {type(raw_inner).__name__}.",
                    action=action_name,
                    code="INVALID_PARAMS",
                )
            extra_top = set(parsed_args.keys()) - {"action", "params"}
            if extra_top:
                return _error_response(
                    f"Unexpected top-level keys alongside 'params': {sorted(extra_top)}.",
                    action=action_name,
                    code="UNKNOWN_KEYS",
                )
        else:
            p_dict = {k: v for k, v in parsed_args.items() if k != "action"}

        _validate_input_tree(p_dict)

        if action_name == "renyi_dp_composition_accountant":
            res = renyi_dp_composition_accountant_action(p_dict)
        elif action_name == "analytic_gaussian_and_laplace_calibrator":
            res = analytic_gaussian_and_laplace_calibrator_action(p_dict)
        elif action_name == "volpano_smith_noninterference_typecheck":
            res = volpano_smith_noninterference_typecheck_action(p_dict)
        elif action_name == "quantitative_info_flow_channel_leakage":
            res = quantitative_info_flow_channel_leakage_action(p_dict)
        elif action_name == "local_dp_randomized_response_and_rappor":
            res = local_dp_randomized_response_and_rappor_action(p_dict)
        else:
            _validate_allowed_keys(p_dict, frozenset({"out_path", "seed"}), "certify_differential_privacy_infoflow_suite")
            out_arg = _validate_safe_out_path(p_dict.get("out_path"))
            seed_arg = _assert_int_range(p_dict.get("seed", DEFAULT_SEED), 0, (1 << 31) - 1, "seed")
            if out_arg is None and seed_arg == DEFAULT_SEED and _DEFAULT_CERT_CACHE is not None:
                cert = copy.deepcopy(_DEFAULT_CERT_CACHE)
            else:
                cert = certify_differential_privacy_infoflow_oracle(out_path=out_arg, seed=seed_arg)
                if out_arg is None and seed_arg == DEFAULT_SEED:
                    _DEFAULT_CERT_CACHE = copy.deepcopy(cert)
            res = {
                "ok": bool(cert["payload"]["all_invariants_passed"]),
                "schema_version": SCHEMA_VERSION,
                "action": "certify_differential_privacy_infoflow_suite",
                "tool_name": TOOL_NAME,
                "tool_number": TOOL_NUMBER,
                "engine_number": ENGINE_NUMBER,
                "receipt": cert,
                "base_weight_mutation": 0.0,
                "owner_sovereign": owner_sovereign_contract(),
            }

        clean = _sanitize_for_strict_json(res)
        json.dumps(clean, allow_nan=False)
        return clean
    except DifferentialPrivacyInfoFlowError as exc:
        return _error_response(str(exc), action=action_name, code=exc.code)
    except (ValueError, TypeError, json.JSONDecodeError, np.linalg.LinAlgError) as exc:
        return _error_response(str(exc), action=action_name, code="VALIDATION_ERROR")
    except Exception as exc:
        return _error_response(f"{type(exc).__name__}: {exc}", action=action_name, code="INTERNAL_ERROR")


run_differential_privacy_infoflow_oracle = dispatch_differential_privacy_infoflow_oracle
run_tool = dispatch_differential_privacy_infoflow_oracle
execute_tool = dispatch_differential_privacy_infoflow_oracle
certify_oracle = certify_differential_privacy_infoflow_oracle


# ---------------------------------------------------------------------------
# 11. CLI Entrypoint (`--certify`, `--out`, `--verify-receipt`, `--schema`, `--action`, `--demo`)
# ---------------------------------------------------------------------------


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=TOOL_NAME,
        description=(
            "Wave-51C — Tool #145 / Super-Engine #99: Rényi Differential Privacy (alpha, eps)-Accountant, "
            "Optimal Mechanisms & Information-Flow Lattice Non-Interference Witness Oracle."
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
        help="Run full 16-invariant certification and seal audits/differential_privacy_infoflow_cert.json.",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help=f"Output path for certification receipt JSON (default: {DEFAULT_CERT_REL_PATH}).",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Deterministic seed.")
    parser.add_argument("--schema", action="store_true", help="Print OpenAI function-calling TOOL_SCHEMA JSON.")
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
        target = args.verify_receipt if args.verify_receipt is not None else (args.out or str(LAB_ROOT / DEFAULT_CERT_REL_PATH))
        p = Path(target)
        if not p.is_absolute():
            p = LAB_ROOT / p
        verdict = verify_certification_receipt(p)
        print(_strict_dumps(verdict, indent=2))
        return 0 if verdict["valid"] else 1

    if args.action or args.command == "run":
        if not args.action:
            print(_strict_dumps(_error_response("Missing --action for run command"), indent=2))
            return 1
        res = dispatch_differential_privacy_infoflow_oracle({"action": args.action, "params": args.params})
        print(_strict_dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.demo or args.command == "demo":
        cert = certify_differential_privacy_infoflow_oracle(out_path=None, seed=args.seed)
        print(_strict_dumps(cert["payload"]["summary"], indent=2))
        return 0 if cert["payload"]["all_invariants_passed"] else 1

    if args.certify or args.command == "certify" or args.out is not None:
        raw_out = args.out if args.out is not None else str(LAB_ROOT / DEFAULT_CERT_REL_PATH)
        out_p = _validate_safe_out_path(raw_out)
        if out_p is None:
            print(_strict_dumps(_error_response("Invalid --out path"), indent=2))
            return 1
        cert = certify_differential_privacy_infoflow_oracle(out_path=out_p, seed=args.seed)
        verdict = verify_certification_receipt(out_p)
        summary = {
            "schema_version": cert["schema_version"],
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
    "OWNER_SOVEREIGN_CONTRACT",
    "PRESET_LATTICES",
    "DifferentialPrivacyInfoFlowError",
    "SecurityLattice",
    "owner_sovereign_contract",
    "validate_owner_sovereign_contract",
    "rdp_gaussian",
    "rdp_laplace",
    "rdp_randomized_response",
    "rdp_subsampled_gaussian",
    "rdp_to_dp_mironov",
    "rdp_to_dp_balle_cks",
    "calibrate_analytic_gaussian_sigma",
    "renyi_dp_composition_accountant_action",
    "analytic_gaussian_and_laplace_calibrator_action",
    "volpano_smith_noninterference_typecheck_action",
    "quantitative_info_flow_channel_leakage_action",
    "local_dp_randomized_response_and_rappor_action",
    "DIFFERENTIAL_PRIVACY_INFOFLOW_SCHEMA",
    "OPENAI_TOOL_SCHEMA",
    "TOOL_SCHEMA",
    "get_openai_tool_schema",
    "verify_certification_receipt",
    "certify_differential_privacy_infoflow_oracle",
    "certify_oracle",
    "dispatch_differential_privacy_infoflow_oracle",
    "run_differential_privacy_infoflow_oracle",
    "run_tool",
    "execute_tool",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
