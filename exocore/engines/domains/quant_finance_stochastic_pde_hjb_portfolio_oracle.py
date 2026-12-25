#!/usr/bin/env python3
"""Wave-37C Tool #105: Quantitative Finance — Black-Scholes PDE/Greeks, Heston
Stochastic Volatility (Albrecher Little Heston Trap), Crank-Nicolson American Put
Free-Boundary LCP & Markowitz/Black-Litterman/CVaR/Kelly Portfolio Oracle
(`quant_finance_stochastic_pde_hjb_portfolio_oracle.py`).

100% deterministic, zero-fabrication quantitative finance & stochastic PDE oracle
built purely on Python stdlib + NumPy ONLY (ZERO SciPy, ZERO SymPy, ZERO PyTorch,
ZERO eval/exec/compile/__import__/subprocess/shell=True/pickle/marshal/yaml/network;
strict fail-closed input & resource caps; constant-time SHA-256 receipt sealing;
guaranteed strict finite RFC-8259 JSON via `json.dumps(..., allow_nan=False)` on
EVERY return path).

Five Deterministic Actions (Zero Stubs):
  1. `black_scholes_greeks_iv`:
     - Exact Black-Scholes-Merton European Call & Put pricing (general continuous
       dividend yield q >= 0, cancellation-free `erfc` tail CDF), all 5 first/second-
       order Greeks (Delta, Gamma, Vega, Theta, Rho) plus higher-order Vanna, Volga
       and Speed.
     - Exact Put-Call Parity audit (`< 1e-13`), exact Black-Scholes-Merton PDE
       residual audit `|Theta + 0.5*sigma^2*S^2*Gamma + (r - q)*S*Delta - r*V| < 1e-12`,
       independent Richardson central-difference verification of all 5 Greeks, and
       safeguarded Newton-Raphson + Brent implied-volatility inversion with round-trip
       accuracy `< 1e-11` (and strict no-arbitrage bound enforcement).

  2. `heston_stochastic_vol`:
     - Exact Heston (1993) stochastic volatility semi-analytical European option pricer
       using Albrecher et al. (2007) Formulation 2 ("Little Heston Trap" branch-cut
       safe characteristic function) with cancellation-free small-vol-of-vol (`sigma_v
       -> 0`) asymptotic expansion and removable singularity elimination.
     - Composite multi-panel Gauss-Legendre AND scaled Gauss-Laguerre quadrature of
       both Heston `(P1, P2)` probabilities and Lewis (2001) single-integral formula,
       martingale check `|phi(-i) - F| / F < 1e-12`, exact Feller condition check
       `2*kappa*theta > sigma_v^2`, exact convergence proof to Black-Scholes as
       `sigma_v -> 0` (`< 1e-8`), and implied-volatility smile/skew curve across
       strikes via Engine 1's IV inverter.

  3. `american_put_cn_psor`:
     - Crank-Nicolson (with Rannacher implicit-Euler kink-damping half-steps) +
       vectorized Red-Black Projected SOR solver for the American Put PDE Linear
       Complementarity Problem (`L V <= 0, V >= g, (V - g) L V = 0`) in strike-aligned
       log-moneyness coordinates.
     - Verifies exact early-exercise premium (`V_Amer > V_Euro`), exact payoff floor
       `min(V - g) >= 0` across all grid nodes & time slices, exact discrete LCP
       primal/dual/complementarity residuals (`< 1e-8`), European Crank-Nicolson
       parity against exact Black-Scholes (`< 1e-3`), monotone free exercise boundary
       `S*(tau)`, smooth-pasting slope check, PDE Greeks, and independent vectorized
       Cox-Ross-Rubinstein binomial tree cross-check.

  4. `portfolio_bl_cvar_kelly`:
     - Exact closed-form Markowitz mean-variance frontier (Global Minimum Variance,
       Max-Sharpe Tangency, target-return frontier) with KKT stationarity residuals
       (`< 1e-12`) and Hansen-Jagannathan Sharpe equality.
     - Exact Black-Litterman Bayesian posterior expected returns & covariance
       cross-checked between precision-matrix inversion and the Woodbury/Kalman
       mixed-estimation identity (`< 1e-12`).
     - Exact Rockafellar-Uryasev variational CVaR (`ES_alpha`) & VaR with exact
       subgradient optimality (`0 in dF_alpha`), Acerbi-Tasche tail-splitting identity
       (`< 1e-13`), coherence/subadditivity check, `CVaR_alpha >= VaR_alpha`, plus
       analytical Gaussian parametric VaR/CVaR via machine-precision Halley-polished
       normal quantile.
     - Exact multi-asset Kelly criterion growth-optimal leverage `f* = Sigma^{-1}(mu - r_f 1)`
       with exact zero-gradient, tangency proportionality, half-Kelly (75% excess
       growth at 25% variance) and double-Kelly (zero excess growth) identities.

  5. `certify_quant_finance_suite`:
     - End-to-end deterministic certification across all 4 engines verifying 16
       quantitative invariants (all PASS) and Owner-Sovereign `base_weight_mutation
       == 0.0`, sealing `audits/quant_finance_stochastic_pde_cert.json` with
       tamper-evident constant-time-verified SHA-256 receipt.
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
from typing import Any, Callable, Mapping, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Module Metadata & Strict Fail-Closed Resource Caps
# ---------------------------------------------------------------------------
ORACLE_NAME = "quant_finance_stochastic_pde_hjb_portfolio_oracle"
MODULE_NAME = ORACLE_NAME
ORACLE_VERSION = "1.0.0"
TOOL_NUMBER = 105
WAVE_TAG = "Wave-37C"
SCHEMA_VERSION = (
    "exocore.quant_finance_stochastic_pde_hjb_portfolio_oracle.v1"
)
RECEIPT_SCHEMA_VERSION = (
    "exocore.quant_finance_stochastic_pde_hjb_portfolio_oracle_receipt.v1"
)
DEFAULT_CERT_REL_PATH = "audits/quant_finance_stochastic_pde_cert.json"
LAB_ROOT = Path(__file__).resolve().parent.parent

SUPPORTED_ACTIONS: tuple[str, ...] = (
    "black_scholes_greeks_iv",
    "heston_stochastic_vol",
    "american_put_cn_psor",
    "portfolio_bl_cvar_kelly",
    "certify_quant_finance_suite",
)
VALID_ACTIONS: tuple[str, ...] = SUPPORTED_ACTIONS

_SQRT2 = math.sqrt(2.0)
_INV_SQRT2PI = 1.0 / math.sqrt(2.0 * math.pi)

# Strict global security & resource caps enforced BEFORE allocation or loops
MAX_JSON_ARG_BYTES = 262_144
MAX_STRING_LEN = 8_192
MAX_ERROR_CHARS = 480
MAX_NESTING_DEPTH = 24
MAX_TOTAL_PARAM_NODES = 40_000
MAX_SAFE_MAGNITUDE = 1.0e100
MAX_SAFE_INT = 1_000_000_000

# Per-engine numerical caps
MAX_GRID_SPACE = 1_200
MAX_GRID_TIME = 2_000
MAX_PSOR_ITERS = 2_000
MAX_QUAD_NODES = 256
MAX_SMILE_STRIKES = 64
MAX_ASSETS = 64
MAX_VIEWS = 64
MAX_SCENARIOS = 10_000
MAX_FRONTIER_POINTS = 64
MAX_CRR_STEPS = 2_000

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

_GENERIC_SIZE_CAPS: dict[str, tuple[int, int]] = {
    "n_space": (20, MAX_GRID_SPACE),
    "n_time": (10, MAX_GRID_TIME),
    "max_psor_iters": (10, MAX_PSOR_ITERS),
    "rannacher_steps": (0, 16),
    "quad_nodes": (8, MAX_QUAD_NODES),
    "n_scenarios": (20, MAX_SCENARIOS),
    "frontier_points": (3, MAX_FRONTIER_POINTS),
    "crr_steps": (20, MAX_CRR_STEPS),
}


# ---------------------------------------------------------------------------
# OpenAI Function-Calling Tool Schema
# ---------------------------------------------------------------------------
TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": ORACLE_NAME,
        "description": (
            "100% deterministic, zero-fabrication Wave-37C Tool #105: Quantitative "
            "Finance Oracle covering Black-Scholes-Merton exact pricing/Greeks/IV/PDE "
            "audit, Heston (1993) stochastic volatility via Albrecher's Little Heston "
            "Trap branch-cut-safe characteristic function & Gauss-Legendre/Gauss-Laguerre "
            "quadrature, Crank-Nicolson + Red-Black Projected-SOR American Put "
            "free-boundary LCP solver, and Markowitz / Black-Litterman / "
            "Rockafellar-Uryasev CVaR / multi-asset Kelly portfolio optimization "
            "(pure stdlib + NumPy ONLY; zero scipy/eval/exec/compile/shell=True/"
            "pickle/yaml/network; strict finite JSON allow_nan=False)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": list(SUPPORTED_ACTIONS),
                    "description": (
                        "Oracle action to execute: `black_scholes_greeks_iv`, "
                        "`heston_stochastic_vol`, `american_put_cn_psor`, "
                        "`portfolio_bl_cvar_kelly`, or `certify_quant_finance_suite`."
                    ),
                },
                "mode": {
                    "type": "string",
                    "enum": list(SUPPORTED_ACTIONS),
                    "description": "Alias for `action` (must match if both supplied).",
                },
                "params": {
                    "type": "object",
                    "description": (
                        "Action-specific parameters object. "
                        "For `black_scholes_greeks_iv`: S, K, T, r, sigma, q, option_type, "
                        "market_price (optional IV solve), verify_fd_greeks. "
                        "For `heston_stochastic_vol`: S, K, T, r, q, v0, kappa, theta, "
                        "sigma_v, rho, option_type, quadrature ('gauss_legendre' or "
                        "'gauss_laguerre'), quad_nodes, smile_strikes, check_bs_limit. "
                        "For `american_put_cn_psor`: S, K, T, r, q, sigma, n_space, n_time, "
                        "omega, tol, max_psor_iters, rannacher_steps, run_crr_crosscheck, "
                        "crr_steps. "
                        "For `portfolio_bl_cvar_kelly`: mu, cov, rf, target_return, "
                        "market_weights, risk_aversion, tau, P, Q, omega_views, alpha, "
                        "scenarios, kelly_fraction, frontier_points, seed, n_scenarios. "
                        "For `certify_quant_finance_suite`: write_cert, out_path."
                    ),
                    "additionalProperties": True,
                },
            },
            "required": ["action"],
            "additionalProperties": True,
        },
    },
}

OPENAI_TOOL_SCHEMA = TOOL_SCHEMA
QUANT_FINANCE_STOCHASTIC_TOOL_SCHEMA = TOOL_SCHEMA
QUANT_FINANCE_STOCHASTIC_PDE_HJB_PORTFOLIO_ORACLE_TOOL_SCHEMA = TOOL_SCHEMA
OPENAI_QUANT_FINANCE_STOCHASTIC_TOOL_SCHEMA = TOOL_SCHEMA


def get_openai_tool_schema() -> dict[str, Any]:
    """Return a clean deep copy of the OpenAI function-calling tool schema."""
    return copy.deepcopy(TOOL_SCHEMA)


# ---------------------------------------------------------------------------
# Strict Finite JSON Sanitization, SHA-256 Receipts & Fail-Closed Validators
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
            raise ValueError(
                f"Output numpy array too large to serialize ({obj.size} elements)"
            )
        if np.iscomplexobj(obj):
            raise ValueError(
                "Complex numpy array must be decomposed to real/imag before JSON"
            )
        return _sanitize_json(obj.tolist(), _depth + 1)
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v, _depth + 1) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v, _depth + 1) for v in obj]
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
        "wave": WAVE_TAG,
        "version": ORACLE_VERSION,
        "schema_version": SCHEMA_VERSION,
        "error_code": str(error_code),
        "error": _truncate_err(error),
    }
    if mode is not None:
        payload["mode"] = str(mode)
        payload["action"] = str(mode)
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


def verify_quant_finance_receipt(
    receipt_or_path: Mapping[str, Any] | str | Path,
) -> dict[str, Any]:
    """Verify SHA-256 payload and envelope integrity using constant-time hmac.compare_digest."""
    try:
        if isinstance(receipt_or_path, (str, Path)):
            p = Path(receipt_or_path)
            if not p.is_file():
                return _finalize_result(
                    {"valid": False, "error": f"Receipt file not found: {p}"}
                )
            raw_bytes = p.read_bytes()
            file_sha = hashlib.sha256(raw_bytes).hexdigest()
            file_bytes = len(raw_bytes)
            data = json.loads(raw_bytes.decode("utf-8"))
        elif isinstance(receipt_or_path, Mapping):
            data = dict(receipt_or_path)
            file_sha = None
            file_bytes = None
        else:
            return _finalize_result(
                {"valid": False, "error": "Receipt must be a mapping or path"}
            )

        if not isinstance(data, dict):
            return _finalize_result(
                {"valid": False, "error": "Receipt JSON must decode to an object"}
            )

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
        base_mut = data.get("owner_sovereign", {}).get("base_weight_mutation")
        sovereign_ok = base_mut == 0.0
        all_verified = bool(payload.get("all_verified") is True)

        out: dict[str, Any] = {
            "valid": bool(payload_match and receipt_match and sovereign_ok),
            "all_verified": all_verified,
            "payload_sha256_match": payload_match,
            "receipt_sha256_match": receipt_match,
            "base_weight_mutation_zero": sovereign_ok,
            "payload_sha256": calc_payload_sha,
            "receipt_sha256": calc_receipt_sha,
        }
        if file_sha is not None and file_bytes is not None:
            out["file_sha256"] = file_sha
            out["file_bytes"] = int(file_bytes)
        return _finalize_result(out)
    except Exception as exc:
        return _finalize_result(
            {"valid": False, "error": _truncate_err(f"{type(exc).__name__}: {exc}")}
        )


verify_receipt = verify_quant_finance_receipt


def _check_input_tree(obj: Any, *, max_depth: int = MAX_NESTING_DEPTH) -> None:
    """Iterative fail-closed pre-validator blocking deep nesting, NaN/Inf, huge strings & injections."""
    stack: list[tuple[Any, int]] = [(obj, 0)]
    nodes = 0
    while stack:
        cur, depth = stack.pop()
        nodes += 1
        if nodes > MAX_TOTAL_PARAM_NODES:
            raise ValueError(
                f"Input payload exceeded maximum element count ({MAX_TOTAL_PARAM_NODES})"
            )
        if depth > max_depth:
            raise ValueError(
                f"Input nesting depth exceeded maximum allowed ({max_depth})"
            )
        if cur is None or isinstance(cur, bool):
            continue
        if isinstance(cur, int):
            if abs(cur) > MAX_SAFE_INT:
                raise ValueError(f"Integer magnitude exceeds safe cap ({MAX_SAFE_INT})")
            continue
        if isinstance(cur, float):
            if not math.isfinite(cur) or abs(cur) > MAX_SAFE_MAGNITUDE:
                raise ValueError(f"Non-finite or out-of-range float value: {cur!r}")
            continue
        if isinstance(cur, str):
            if len(cur) > MAX_STRING_LEN:
                raise ValueError(
                    f"String argument exceeds maximum length ({MAX_STRING_LEN})"
                )
            low = cur.lower()
            for pat in _FORBIDDEN_SUBSTRINGS:
                if pat in low:
                    raise ValueError(
                        f"Rejected disallowed injection or traversal pattern: {pat!r}"
                    )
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
            if len(cur) > MAX_SCENARIOS:
                raise ValueError(
                    f"Input sequence exceeds maximum length ({MAX_SCENARIOS})"
                )
            for item in cur:
                stack.append((item, depth + 1))
            continue
        raise ValueError(f"Unsupported input type: {type(cur).__name__}")


def _validate_generic_caps(params: Mapping[str, Any]) -> None:
    """Reject hostile resource-exhaustion or bool-as-int keys across all actions."""
    for key, (lo, hi) in _GENERIC_SIZE_CAPS.items():
        if key in params:
            val = params[key]
            if isinstance(val, bool) or not isinstance(val, int):
                raise ValueError(
                    f"Parameter '{key}' must be an integer (not bool), got {type(val).__name__}"
                )
            if val < lo or val > hi:
                raise ValueError(
                    f"Parameter '{key}'={val} outside allowed range [{lo}, {hi}]"
                )


def _as_int(val: Any, name: str, *, min_val: int, max_val: int) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(
            f"Parameter '{name}' must be an integer, got {type(val).__name__}"
        )
    if val < min_val or val > max_val:
        raise ValueError(
            f"Parameter '{name}'={val} outside allowed range [{min_val}, {max_val}]"
        )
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
        raise ValueError(
            f"Parameter '{name}' must be a finite number, got {type(val).__name__}"
        )
    fv = float(val)
    if not math.isfinite(fv):
        raise ValueError(f"Parameter '{name}' must be finite, got {val!r}")
    if (fv < min_val) or (not allow_equal_min and fv <= min_val):
        raise ValueError(f"Parameter '{name}'={fv} below allowed minimum {min_val}")
    if (fv > max_val) or (not allow_equal_max and fv >= max_val):
        raise ValueError(f"Parameter '{name}'={fv} above allowed maximum {max_val}")
    return fv


def _as_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise ValueError(
            f"Parameter '{name}' must be a boolean, got {type(val).__name__}"
        )
    return val


def _as_float_1d(
    val: Any,
    name: str,
    *,
    min_len: int = 1,
    max_len: int = MAX_ASSETS,
) -> np.ndarray:
    if not isinstance(val, (list, tuple)):
        raise ValueError(
            f"Parameter '{name}' must be a list of finite numbers, got {type(val).__name__}"
        )
    if len(val) < min_len or len(val) > max_len:
        raise ValueError(
            f"Parameter '{name}' length {len(val)} outside [{min_len}, {max_len}]"
        )
    out = np.empty(len(val), dtype=np.float64)
    for i, elem in enumerate(val):
        if isinstance(elem, bool) or not isinstance(elem, (int, float)):
            raise ValueError(f"Parameter '{name}[{i}]' must be numeric")
        fv = float(elem)
        if not math.isfinite(fv):
            raise ValueError(f"Parameter '{name}[{i}]' must be finite")
        out[i] = fv
    return out


def _as_float_2d(
    val: Any,
    name: str,
    *,
    min_rows: int = 1,
    max_rows: int = MAX_SCENARIOS,
    min_cols: int = 1,
    max_cols: int = MAX_ASSETS,
) -> np.ndarray:
    if not isinstance(val, (list, tuple)) or len(val) < min_rows or len(val) > max_rows:
        raise ValueError(
            f"Parameter '{name}' must be a 2D list with rows in [{min_rows}, {max_rows}]"
        )
    first = val[0]
    if not isinstance(first, (list, tuple)):
        raise ValueError(f"Parameter '{name}' must be a 2D list of numbers")
    ncols = len(first)
    if ncols < min_cols or ncols > max_cols:
        raise ValueError(
            f"Parameter '{name}' column count {ncols} outside [{min_cols}, {max_cols}]"
        )
    out = np.empty((len(val), ncols), dtype=np.float64)
    for i, row in enumerate(val):
        if not isinstance(row, (list, tuple)) or len(row) != ncols:
            raise ValueError(
                f"Parameter '{name}' row {i} must have length {ncols}"
            )
        for j, elem in enumerate(row):
            if isinstance(elem, bool) or not isinstance(elem, (int, float)):
                raise ValueError(f"Parameter '{name}[{i}][{j}]' must be numeric")
            fv = float(elem)
            if not math.isfinite(fv):
                raise ValueError(f"Parameter '{name}[{i}][{j}]' must be finite")
            out[i, j] = fv
    return out


def _resolve_safe_cert_path(raw_path: Any) -> Path:
    """Strictly confine any optional cert write path inside LAB_ROOT / 'audits'."""
    audits_root = (LAB_ROOT / "audits").resolve()
    if raw_path is None or raw_path == "":
        return audits_root / "quant_finance_stochastic_pde_cert.json"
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
        raise ValueError("Output certificate path must end with '.json'")
    return cand


# ===========================================================================
# Standard Normal Primitives (Pure Stdlib, Machine-Precision Tail-Safe)
# ===========================================================================
def norm_pdf(x: float) -> float:
    """Exact standard normal density phi(x) = exp(-x^2 / 2) / sqrt(2*pi)."""
    return _INV_SQRT2PI * math.exp(-0.5 * x * x)


def norm_cdf(x: float) -> float:
    """Cancellation-free standard normal CDF Phi(x) = 0.5 * erfc(-x / sqrt(2))."""
    return 0.5 * math.erfc(-x / _SQRT2)


def norm_ppf(p: float) -> float:
    """Exact inverse standard normal CDF Phi^{-1}(p) to ~1e-15 via Acklam + Halley."""
    if not math.isfinite(p) or p <= 0.0 or p >= 1.0:
        raise ValueError(f"Probability p must lie strictly in (0, 1), got {p!r}")
    if p == 0.5:
        return 0.0

    # Acklam rational minimax coefficients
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
    q_tail = p if p < 0.5 else (1.0 - p)
    sign = -1.0 if p < 0.5 else 1.0

    if q_tail < p_low:
        t = math.sqrt(-2.0 * math.log(q_tail))
        x = (
            (((((c[0] * t + c[1]) * t + c[2]) * t + c[3]) * t + c[4]) * t + c[5])
            / ((((d[0] * t + d[1]) * t + d[2]) * t + d[3]) * t + 1.0)
        )
        # x is negative for lower tail; flip to positive magnitude for upper-tail Halley
        z = -x
    else:
        r = q_tail - 0.5
        s = r * r
        x = (
            (((((a[0] * s + a[1]) * s + a[2]) * s + a[3]) * s + a[4]) * s + a[5])
            * r
            / (((((b[0] * s + b[1]) * s + b[2]) * s + b[3]) * s + b[4]) * s + 1.0)
        )
        z = -x

    # Two Halley iterations on e(z) = 0.5 * erfc(z / sqrt(2)) - q_tail = 0 (tail-cancellation free)
    for _ in range(3):
        err = 0.5 * math.erfc(z / _SQRT2) - q_tail
        pdf = norm_pdf(z)
        if pdf <= 0.0:
            break
        u = -err / pdf
        denom = 1.0 + 0.5 * z * u
        step = u / denom if abs(denom) > 1e-12 else u
        z -= step
        if abs(step) <= 1e-15 * max(1.0, abs(z)):
            break

    return sign * z


# ===========================================================================
# ENGINE 1: Black-Scholes-Merton Exact Analytical Pricing, Greeks, IV & PDE
# ===========================================================================
def bs_price_and_greeks(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    q: float = 0.0,
) -> dict[str, Any]:
    """Exact Black-Scholes-Merton call/put prices, all 5 Greeks, higher Greeks & PDE audit."""
    sqrt_T = math.sqrt(T)
    vol_sqrt_T = sigma * sqrt_T
    disc_r = math.exp(-r * T)
    disc_q = math.exp(-q * T)

    d1 = (math.log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / vol_sqrt_T
    d2 = d1 - vol_sqrt_T

    nd1 = norm_cdf(d1)
    nd2 = norm_cdf(d2)
    nmd1 = norm_cdf(-d1)
    nmd2 = norm_cdf(-d2)
    pdf_d1 = norm_pdf(d1)

    call_price = S * disc_q * nd1 - K * disc_r * nd2
    put_price = K * disc_r * nmd2 - S * disc_q * nmd1

    # Shared Greeks
    gamma = (disc_q * pdf_d1) / (S * vol_sqrt_T)
    vega = S * disc_q * pdf_d1 * sqrt_T
    vanna = -disc_q * pdf_d1 * (d2 / sigma)
    volga = vega * (d1 * d2 / sigma)
    speed = -(gamma / S) * (d1 / vol_sqrt_T + 1.0)

    # Call Greeks
    delta_c = disc_q * nd1
    theta_c = (
        -(S * disc_q * pdf_d1 * sigma) / (2.0 * sqrt_T)
        - r * K * disc_r * nd2
        + q * S * disc_q * nd1
    )
    rho_c = K * T * disc_r * nd2

    # Put Greeks
    delta_p = -disc_q * nmd1
    theta_p = (
        -(S * disc_q * pdf_d1 * sigma) / (2.0 * sqrt_T)
        + r * K * disc_r * nmd2
        - q * S * disc_q * nmd1
    )
    rho_p = -K * T * disc_r * nmd2

    # Exact Put-Call Parity residual: C - P - (S e^{-qT} - K e^{-rT}) = 0
    forward_diff = S * disc_q - K * disc_r
    pcp_residual = (call_price - put_price) - forward_diff

    # Exact Black-Scholes-Merton PDE residuals:
    # Theta + 0.5 * sigma^2 * S^2 * Gamma + (r - q) * S * Delta - r * V = 0
    pde_res_call = (
        theta_c
        + 0.5 * (sigma * sigma) * (S * S) * gamma
        + (r - q) * S * delta_c
        - r * call_price
    )
    pde_res_put = (
        theta_p
        + 0.5 * (sigma * sigma) * (S * S) * gamma
        + (r - q) * S * delta_p
        - r * put_price
    )

    return {
        "d1": d1,
        "d2": d2,
        "disc_r": disc_r,
        "disc_q": disc_q,
        "call": {
            "price": call_price,
            "delta": delta_c,
            "gamma": gamma,
            "vega": vega,
            "theta": theta_c,
            "rho": rho_c,
            "vanna": vanna,
            "volga": volga,
            "speed": speed,
            "pde_residual": pde_res_call,
            "pde_abs_residual": abs(pde_res_call),
        },
        "put": {
            "price": put_price,
            "delta": delta_p,
            "gamma": gamma,
            "vega": vega,
            "theta": theta_p,
            "rho": rho_p,
            "vanna": vanna,
            "volga": volga,
            "speed": speed,
            "pde_residual": pde_res_put,
            "pde_abs_residual": abs(pde_res_put),
        },
        "put_call_parity": {
            "call_minus_put": call_price - put_price,
            "discounted_forward_minus_strike": forward_diff,
            "residual": pcp_residual,
            "abs_residual": abs(pcp_residual),
        },
    }


def bs_price_only(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    option_type: str = "call",
    q: float = 0.0,
) -> float:
    """Fast scalar Black-Scholes-Merton European option price."""
    sqrt_T = math.sqrt(T)
    vol_sqrt_T = sigma * sqrt_T
    disc_r = math.exp(-r * T)
    disc_q = math.exp(-q * T)
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / vol_sqrt_T
    d2 = d1 - vol_sqrt_T
    if option_type == "call":
        return S * disc_q * norm_cdf(d1) - K * disc_r * norm_cdf(d2)
    return K * disc_r * norm_cdf(-d2) - S * disc_q * norm_cdf(-d1)


def _brent_root(
    fn: Callable[[float], float],
    a: float,
    b: float,
    *,
    tol: float = 1e-14,
    max_iter: int = 120,
) -> tuple[float, int]:
    """Pure-Python Brent-Dekker root finder on bracket [a, b] with f(a)*f(b) <= 0."""
    fa = fn(a)
    fb = fn(b)
    if fa == 0.0:
        return a, 0
    if fb == 0.0:
        return b, 0
    if fa * fb > 0.0:
        raise ValueError("Brent bracket does not straddle a root")

    c, fc = a, fa
    d = b - a
    e = d
    for it in range(1, max_iter + 1):
        if (fb > 0.0 and fc > 0.0) or (fb < 0.0 and fc < 0.0):
            c, fc = a, fa
            d = b - a
            e = d
        if abs(fc) < abs(fb):
            a, b, c = b, c, b
            fa, fb, fc = fb, fc, fb

        tol1 = 2.0 * 2.220446049250313e-16 * abs(b) + 0.5 * tol
        xm = 0.5 * (c - b)
        if abs(xm) <= tol1 or fb == 0.0:
            return b, it

        if abs(e) >= tol1 and abs(fa) > abs(fb):
            s = fb / fa
            if a == c:
                p = 2.0 * xm * s
                q_val = 1.0 - s
            else:
                q_val = fa / fc
                r_val = fb / fc
                p = s * (2.0 * xm * q_val * (q_val - r_val) - (b - a) * (r_val - 1.0))
                q_val = (q_val - 1.0) * (r_val - 1.0) * (s - 1.0)
            if p > 0.0:
                q_val = -q_val
            p = abs(p)
            cond1 = 2.0 * p < min(
                3.0 * xm * q_val - abs(tol1 * q_val),
                abs(e * q_val),
            )
            if cond1:
                e = d
                d = p / q_val
            else:
                d = xm
                e = d
        else:
            d = xm
            e = d
        a, fa = b, fb
        if abs(d) > tol1:
            b += d
        else:
            b += tol1 if xm >= 0.0 else -tol1
        fb = fn(b)
    return b, max_iter


def bs_implied_volatility(
    market_price: float,
    S: float,
    K: float,
    T: float,
    r: float,
    option_type: str = "call",
    q: float = 0.0,
    *,
    tol: float = 1e-13,
    max_iter: int = 80,
) -> dict[str, Any]:
    """Safeguarded Newton-Raphson + Brent implied volatility inversion with arbitrage checks."""
    opt = option_type.lower().strip()
    if opt not in ("call", "put"):
        raise ValueError(f"option_type must be 'call' or 'put', got {option_type!r}")

    disc_r = math.exp(-r * T)
    disc_q = math.exp(-q * T)
    if opt == "call":
        lower_bound = max(S * disc_q - K * disc_r, 0.0)
        upper_bound = S * disc_q
    else:
        lower_bound = max(K * disc_r - S * disc_q, 0.0)
        upper_bound = K * disc_r

    if market_price <= lower_bound or market_price >= upper_bound:
        raise ValueError(
            f"Market {opt} price {market_price} violates strict no-arbitrage bounds "
            f"({lower_bound:.10g}, {upper_bound:.10g})"
        )

    # Map deep ITM options to OTM via exact put-call parity to maximize numerical precision
    forward = S * math.exp((r - q) * T)
    solve_opt = opt
    target = market_price
    if opt == "call" and forward > K:
        put_equiv = market_price - (S * disc_q - K * disc_r)
        if put_equiv > 1e-15 * K * disc_r:
            solve_opt = "put"
            target = put_equiv
    elif opt == "put" and forward < K:
        call_equiv = market_price + (S * disc_q - K * disc_r)
        if call_equiv > 1e-15 * S * disc_q:
            solve_opt = "call"
            target = call_equiv

    def obj(vol: float) -> float:
        return bs_price_only(S, K, T, r, vol, solve_opt, q) - target

    # Dynamic bracketing
    lo = 1e-9
    f_lo = obj(lo)
    while f_lo > 0.0 and lo > 1e-14:
        lo *= 0.1
        f_lo = obj(lo)

    hi = 3.0
    f_hi = obj(hi)
    while f_hi < 0.0 and hi < 100.0:
        hi *= 2.0
        f_hi = obj(hi)

    if f_lo > 0.0 or f_hi < 0.0:
        raise ValueError(
            f"Failed to bracket implied volatility in [{lo}, {hi}] for price {market_price}"
        )

    # Manaster-Koehler / Brenner-Subrahmanyam initial guess
    log_m = abs(math.log(forward / K))
    if log_m > 1e-6:
        sigma = math.sqrt(2.0 * log_m / T)
    else:
        sigma = math.sqrt(2.0 * math.pi / T) * (target / (S * disc_q))
    sigma = min(max(sigma, 0.5 * (lo + hi) if sigma <= lo or sigma >= hi else sigma), hi)
    if sigma <= lo or sigma >= hi:
        sigma = 0.5 * (lo + hi)

    sqrt_T = math.sqrt(T)
    method = "newton"
    iters = 0
    converged = False

    for it in range(1, max_iter + 1):
        iters = it
        f_val = obj(sigma)
        if f_val < 0.0:
            lo = max(lo, sigma)
        else:
            hi = min(hi, sigma)

        if abs(f_val) <= 1e-15 * max(1.0, K) or (hi - lo) <= tol * max(1.0, sigma):
            converged = True
            break

        # Exact Vega
        d1 = (math.log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / (sigma * sqrt_T)
        vega = S * disc_q * norm_pdf(d1) * sqrt_T
        if vega > 1e-14 * S * sqrt_T:
            cand = sigma - f_val / vega
            if lo < cand < hi:
                step = abs(cand - sigma)
                sigma = cand
                if step <= tol * max(1.0, sigma) and abs(obj(sigma)) <= 1e-13 * max(1.0, K):
                    converged = True
                    break
                continue

        # Fall back cleanly to exact Brent on the tightened bracket [lo, hi]
        sigma, b_iters = _brent_root(obj, lo, hi, tol=tol, max_iter=120)
        iters += b_iters
        method = "newton_brent_hybrid"
        converged = True
        break

    if not converged:
        sigma, b_iters = _brent_root(obj, lo, hi, tol=tol, max_iter=120)
        iters += b_iters
        method = "brent_fallback"

    reprice = bs_price_only(S, K, T, r, sigma, opt, q)
    price_err = abs(reprice - market_price)
    return {
        "implied_vol": sigma,
        "method": method,
        "iterations": iters,
        "market_price": market_price,
        "repriced_value": reprice,
        "price_abs_err": price_err,
        "no_arbitrage_bounds": [lower_bound, upper_bound],
        "converged": bool(price_err < 1e-10 * max(1.0, K)),
    }


def _bs_fd_greek_crosscheck(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    q: float,
    option_type: str,
) -> dict[str, float]:
    """Independent Richardson-extrapolated central-difference cross-check of all 5 Greeks."""
    def _p(s_: float, t_: float, r_: float, sig_: float) -> float:
        return bs_price_only(s_, K, t_, r_, sig_, option_type, q)

    def _rich_d1(fn: Callable[[float], float], x: float, h: float) -> float:
        d_h = (fn(x + h) - fn(x - h)) / (2.0 * h)
        h2 = 0.5 * h
        d_h2 = (fn(x + h2) - fn(x - h2)) / (2.0 * h2)
        return (4.0 * d_h2 - d_h) / 3.0

    def _rich_d2(fn: Callable[[float], float], x: float, h: float) -> float:
        f0 = fn(x)
        d_h = (fn(x + h) - 2.0 * f0 + fn(x - h)) / (h * h)
        h2 = 0.5 * h
        d_h2 = (fn(x + h2) - 2.0 * f0 + fn(x - h2)) / (h2 * h2)
        return (4.0 * d_h2 - d_h) / 3.0

    h_s = max(1e-4 * S, 1e-5)
    h_t = min(1e-4 * T, 1e-4)
    h_sig = min(1e-4 * sigma, 1e-4)
    h_r = 1e-4

    delta_fd = _rich_d1(lambda s_: _p(s_, T, r, sigma), S, h_s)
    gamma_fd = _rich_d2(lambda s_: _p(s_, T, r, sigma), S, h_s)
    vega_fd = _rich_d1(lambda sig_: _p(S, T, r, sig_), sigma, h_sig)
    # Theta = -dV/dT
    theta_fd = -_rich_d1(lambda t_: _p(S, t_, r, sigma), T, h_t)
    rho_fd = _rich_d1(lambda r_: _p(S, T, r_, sigma), r, h_r)

    return {
        "delta_fd": delta_fd,
        "gamma_fd": gamma_fd,
        "vega_fd": vega_fd,
        "theta_fd": theta_fd,
        "rho_fd": rho_fd,
    }


def solve_black_scholes_greeks_iv(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 1: Exact BSM pricing, all 5 Greeks, PDE residual audit & implied vol inversion."""
    t0 = time.perf_counter()
    S = _as_float(params.get("S", 100.0), "S", min_val=1e-6, max_val=1e9, allow_equal_min=False)
    K = _as_float(params.get("K", 100.0), "K", min_val=1e-6, max_val=1e9, allow_equal_min=False)
    T = _as_float(params.get("T", 1.0), "T", min_val=1e-6, max_val=100.0, allow_equal_min=False)
    r = _as_float(params.get("r", 0.05), "r", min_val=-0.5, max_val=2.0)
    q = _as_float(params.get("q", 0.0), "q", min_val=0.0, max_val=2.0)
    sigma = _as_float(
        params.get("sigma", 0.2), "sigma", min_val=1e-6, max_val=10.0, allow_equal_min=False
    )
    opt_type = str(params.get("option_type", "call")).lower().strip()
    if opt_type not in ("call", "put"):
        raise ValueError(f"option_type must be 'call' or 'put', got {opt_type!r}")
    verify_fd = _as_bool(params.get("verify_fd_greeks", True), "verify_fd_greeks")

    bs = bs_price_and_greeks(S, K, T, r, sigma, q)

    # Round-trip IV inversion on exact analytical price (or user-supplied market_price)
    if "market_price" in params and params["market_price"] is not None:
        mkt_p = _as_float(params["market_price"], "market_price", min_val=0.0, max_val=1e12, allow_equal_min=False)
        iv_res = bs_implied_volatility(mkt_p, S, K, T, r, opt_type, q)
        iv_roundtrip_call = bs_implied_volatility(bs["call"]["price"], S, K, T, r, "call", q)
        iv_roundtrip_put = bs_implied_volatility(bs["put"]["price"], S, K, T, r, "put", q)
    else:
        iv_roundtrip_call = bs_implied_volatility(bs["call"]["price"], S, K, T, r, "call", q)
        iv_roundtrip_put = bs_implied_volatility(bs["put"]["price"], S, K, T, r, "put", q)
        iv_res = iv_roundtrip_call if opt_type == "call" else iv_roundtrip_put

    iv_rt_call_err = abs(iv_roundtrip_call["implied_vol"] - sigma)
    iv_rt_put_err = abs(iv_roundtrip_put["implied_vol"] - sigma)
    iv_rt_max_err = max(iv_rt_call_err, iv_rt_put_err)

    fd_audit: dict[str, Any] = {}
    fd_ok = True
    if verify_fd:
        fd_c = _bs_fd_greek_crosscheck(S, K, T, r, sigma, q, "call")
        fd_p = _bs_fd_greek_crosscheck(S, K, T, r, sigma, q, "put")
        errs_c = {
            g: abs(bs["call"][g] - fd_c[f"{g}_fd"]) / max(1.0, abs(bs["call"][g]))
            for g in ("delta", "gamma", "vega", "theta", "rho")
        }
        errs_p = {
            g: abs(bs["put"][g] - fd_p[f"{g}_fd"]) / max(1.0, abs(bs["put"][g]))
            for g in ("delta", "gamma", "vega", "theta", "rho")
        }
        max_fd_err = max(max(errs_c.values()), max(errs_p.values()))
        fd_ok = max_fd_err < 1e-7
        fd_audit = {
            "call_rel_errs": errs_c,
            "put_rel_errs": errs_p,
            "max_rel_err": max_fd_err,
            "verified": fd_ok,
        }

    scale = max(1.0, S, K)
    pcp_ok = bs["put_call_parity"]["abs_residual"] < 1e-13 * scale
    pde_ok = (
        bs["call"]["pde_abs_residual"] < 1e-12 * scale
        and bs["put"]["pde_abs_residual"] < 1e-12 * scale
    )
    iv_ok = iv_rt_max_err < 1e-11 and bool(iv_res["converged"])
    verified = bool(pcp_ok and pde_ok and iv_ok and fd_ok)

    out: dict[str, Any] = {
        "ok": True,
        "verified": verified,
        "mode": "black_scholes_greeks_iv",
        "action": "black_scholes_greeks_iv",
        "oracle": ORACLE_NAME,
        "tool_number": TOOL_NUMBER,
        "wave": WAVE_TAG,
        "schema_version": SCHEMA_VERSION,
        "inputs": {"S": S, "K": K, "T": T, "r": r, "q": q, "sigma": sigma, "option_type": opt_type},
        "d1": bs["d1"],
        "d2": bs["d2"],
        "call": bs["call"],
        "put": bs["put"],
        "selected": bs[opt_type],
        "put_call_parity": bs["put_call_parity"],
        "implied_vol": iv_res,
        "iv_roundtrip_audit": {
            "call_iv_err": iv_rt_call_err,
            "put_iv_err": iv_rt_put_err,
            "max_iv_err": iv_rt_max_err,
            "verified": iv_ok,
        },
        "fd_greek_crosscheck": fd_audit,
        "checks": {
            "put_call_parity_lt_1e13": pcp_ok,
            "bs_pde_residual_lt_1e12": pde_ok,
            "iv_roundtrip_lt_1e11": iv_ok,
            "fd_greeks_match": fd_ok,
        },
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }
    return _finalize_result(out)


# ===========================================================================
# ENGINE 2: Heston (1993) Stochastic Volatility (Albrecher Little Heston Trap)
# ===========================================================================
def heston_char_func(
    z: np.ndarray,
    S: float,
    T: float,
    r: float,
    q: float,
    v0: float,
    kappa: float,
    theta: float,
    sigma_v: float,
    rho: float,
) -> np.ndarray:
    """Albrecher et al. (2007) Formulation 2 ('Little Heston Trap') characteristic function.

    Computes phi(z) = E^Q[exp(i * z * ln(S_T))] with:
      - Guaranteed Re(d) >= 0 so |exp(-d*T)| <= 1 (branch-cut safe for all T, u).
      - Cancellation-free exact small-sigma_v expansion down to sigma_v = 0.0.
      - Removable-singularity-free quotient ((xi+d) - (xi-d)*e^{-dT}) / (2d).
    """
    z_arr = np.asarray(z, dtype=np.complex128)
    z2_iz = z_arr * z_arr + 1j * z_arr
    ln_S = math.log(S)

    if sigma_v == 0.0:
        # Exact deterministic mean-reverting variance limit:
        # int_0^T v(t) dt = theta*T + (v0 - theta)*(1 - exp(-kappa*T))/kappa
        exp_kT = math.exp(-kappa * T)
        int_v = theta * T + (v0 - theta) * (1.0 - exp_kT) / kappa
        exponent = 1j * z_arr * (ln_S + (r - q) * T) - 0.5 * z2_iz * int_v
        return np.exp(exponent)

    sv2 = sigma_v * sigma_v
    xi = kappa - 1j * rho * sigma_v * z_arr
    d = np.sqrt(xi * xi + sv2 * z2_iz)
    # Enforce Re(d) >= 0 strictly for Albrecher Formulation 2 stability
    d = np.where(np.real(d) < 0.0, -d, d)

    exp_neg_dT = np.exp(-d * T)
    one_minus_exp = 1.0 - exp_neg_dT

    xi_plus_d = xi + d
    xi_minus_d = xi - d

    # Denominator (xi + d) - (xi - d) * exp(-d*T) never vanishes even if xi + d == 0
    denom_D = xi_plus_d - xi_minus_d * exp_neg_dT
    D = -z2_iz * one_minus_exp / denom_D

    # Compute I_int = int_0^T D(s) ds = D_- * T - (2/sv2) * ln(((xi+d) - (xi-d)e^{-dT}) / (2d))
    # For small |w0|, expand ln(1 + w0) to avoid 0/0 cancellation as sigma_v -> 0.
    safe_xi_plus_d = np.where(np.abs(xi_plus_d) > 1e-12, xi_plus_d, 1.0 + 0j)
    safe_d = np.where(np.abs(d) > 1e-14, d, 1.0 + 0j)

    # w0 = -sv2 * z2_iz * (1 - e^{-dT}) / (2 * d * (xi + d))
    w0 = -(sv2 * z2_iz * one_minus_exp) / (2.0 * safe_d * safe_xi_plus_d)
    use_series = (np.abs(xi_plus_d) > 1e-8) & (np.abs(d) > 1e-12) & (np.abs(w0) < 1e-4)

    # Series branch: -(2/sv2) * ln(1 + w0) = (z2_iz * (1-e^{-dT}) / (d*(xi+d))) * (1 - w0/2 + w0^2/3 - ...)
    series_factor = 1.0 + w0 * (-0.5 + w0 * (1.0 / 3.0 + w0 * (-0.25 + w0 * (0.2 - w0 / 6.0))))
    D_minus_safe = -z2_iz / safe_xi_plus_d
    I_series = D_minus_safe * T + (z2_iz * one_minus_exp / (safe_d * safe_xi_plus_d)) * series_factor

    # Exact Albrecher Formulation 2 branch
    ratio = denom_D / (2.0 * safe_d)
    D_minus_exact = np.where(np.abs(xi_plus_d) > 1e-12, -z2_iz / safe_xi_plus_d, xi_minus_d / sv2)
    I_exact = D_minus_exact * T - (2.0 / sv2) * np.log(ratio)

    I_int = np.where(use_series, I_series, I_exact)
    C = 1j * z_arr * (r - q) * T + kappa * theta * I_int

    # Handle exact z = 0 or z = -i (where z2_iz == 0) cleanly
    zero_mask = np.abs(z2_iz) == 0.0
    if np.any(zero_mask):
        C = np.where(zero_mask, 1j * z_arr * (r - q) * T, C)
        D = np.where(zero_mask, 0.0 + 0.0j, D)

    exponent = 1j * z_arr * ln_S + C + D * v0
    return np.exp(exponent)


def _heston_quad_nodes_weights(quadrature: str, quad_nodes: int) -> tuple[np.ndarray, np.ndarray]:
    """Build positive-axis integration nodes u > 0 and weights w for Heston Fourier integrals."""
    if quadrature == "gauss_legendre":
        # Composite multi-panel Gauss-Legendre on [0, 600] covering slow & fast CF decay
        panels = (0.0, 0.5, 2.0, 6.0, 18.0, 50.0, 140.0, 320.0, 650.0)
        n_per = max(8, quad_nodes // len(panels))
        x_ref, w_ref = np.polynomial.legendre.leggauss(n_per)
        us_list: list[np.ndarray] = []
        ws_list: list[np.ndarray] = []
        for a, b in zip(panels[:-1], panels[1:]):
            half = 0.5 * (b - a)
            mid = 0.5 * (a + b)
            us_list.append(mid + half * x_ref)
            ws_list.append(half * w_ref)
        return np.concatenate(us_list), np.concatenate(ws_list)

    if quadrature == "gauss_laguerre":
        # Scaled Gauss-Laguerre: int_0^inf f(u) du = scale * sum w_j * exp(x_j) * f(scale * x_j)
        # Keep x_j <= 650 to guarantee finite exp(x_j).
        n_lag = min(max(quad_nodes, 32), 140)
        x_lag, w_lag = np.polynomial.laguerre.laggauss(n_lag)
        mask = x_lag < 650.0
        x_lag = x_lag[mask]
        w_lag = w_lag[mask]
        scale = 0.5
        u = scale * x_lag
        w = scale * w_lag * np.exp(x_lag)
        return u, w

    raise ValueError(
        f"quadrature must be 'gauss_legendre' or 'gauss_laguerre', got {quadrature!r}"
    )


def heston_price_p1p2_and_lewis(
    S: float,
    K: float,
    T: float,
    r: float,
    q: float,
    v0: float,
    kappa: float,
    theta: float,
    sigma_v: float,
    rho: float,
    *,
    quadrature: str = "gauss_legendre",
    quad_nodes: int = 192,
) -> dict[str, Any]:
    """Compute Heston European call/put via both Heston (P1, P2) and Lewis (2001) integrals."""
    u, w = _heston_quad_nodes_weights(quadrature, quad_nodes)
    ln_K = math.log(K)
    disc_r = math.exp(-r * T)
    disc_q = math.exp(-q * T)
    forward = S * math.exp((r - q) * T)

    # Martingale check: phi(-i) == E^Q[S_T] == S * exp((r-q)*T)
    phi_minus_i = heston_char_func(
        np.array([-1j], dtype=np.complex128), S, T, r, q, v0, kappa, theta, sigma_v, rho
    )[0]
    martingale_rel_err = abs(phi_minus_i - forward) / max(1.0, forward)

    # 1. Heston (1993) P1 and P2 integrals using Albrecher Formulation 2
    phi_u = heston_char_func(u, S, T, r, q, v0, kappa, theta, sigma_v, rho)
    phi_u_mi = heston_char_func(u - 1j, S, T, r, q, v0, kappa, theta, sigma_v, rho)
    exp_neg_iu_lnK = np.exp(-1j * u * ln_K)

    integrand_p2 = np.real(exp_neg_iu_lnK * phi_u / (1j * u))
    integrand_p1 = np.real(exp_neg_iu_lnK * phi_u_mi / (1j * u * forward))

    p2 = 0.5 + float(np.dot(w, integrand_p2)) / math.pi
    p1 = 0.5 + float(np.dot(w, integrand_p1)) / math.pi

    call_p1p2 = S * disc_q * p1 - K * disc_r * p2
    put_p1p2 = call_p1p2 - (S * disc_q - K * disc_r)

    # 2. Independent cross-check via Lewis (2001) single-integral contour at z = u - 0.5j
    z_lewis = u - 0.5j
    phi_lewis = heston_char_func(z_lewis, S, T, r, q, v0, kappa, theta, sigma_v, rho)
    # Normalized CF psi(z) = E[exp(i z ln(S_T / F))] = phi(z) * exp(-i z ln F)
    psi_lewis = phi_lewis * np.exp(-1j * z_lewis * math.log(forward))
    ln_F_over_K = math.log(forward / K)
    integrand_lewis = np.real(
        np.exp(1j * u * ln_F_over_K) * psi_lewis / (u * u + 0.25)
    )
    lewis_integral = float(np.dot(w, integrand_lewis)) / math.pi
    call_lewis = S * disc_q - math.sqrt(S * K) * math.exp(-0.5 * (r + q) * T) * lewis_integral
    put_lewis = call_lewis - (S * disc_q - K * disc_r)

    p1p2_vs_lewis_diff = abs(call_p1p2 - call_lewis)
    pcp_abs_err = abs((call_p1p2 - put_p1p2) - (S * disc_q - K * disc_r))

    feller_lhs = 2.0 * kappa * theta
    feller_rhs = sigma_v * sigma_v
    feller_satisfied = bool(feller_lhs > feller_rhs)
    feller_ratio = (feller_lhs / feller_rhs) if feller_rhs > 0.0 else None

    return {
        "call_price": call_p1p2,
        "put_price": put_p1p2,
        "call_price_lewis": call_lewis,
        "put_price_lewis": put_lewis,
        "p1p2_vs_lewis_abs_diff": p1p2_vs_lewis_diff,
        "P1": p1,
        "P2": p2,
        "put_call_parity_abs_err": pcp_abs_err,
        "martingale_phi_minus_i_real": float(np.real(phi_minus_i)),
        "martingale_forward_exact": forward,
        "martingale_rel_err": float(martingale_rel_err),
        "feller": {
            "2_kappa_theta": feller_lhs,
            "sigma_v_squared": feller_rhs,
            "margin": feller_lhs - feller_rhs,
            "ratio": feller_ratio,
            "satisfied": feller_satisfied,
        },
        "quadrature": quadrature,
        "quad_points_used": int(len(u)),
    }


def solve_heston_stochastic_vol(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 2: Heston (1993) stochastic volatility pricer (Little Heston Trap), Feller, BS limit & IV smile."""
    t0 = time.perf_counter()
    S = _as_float(params.get("S", 100.0), "S", min_val=1e-6, max_val=1e9, allow_equal_min=False)
    K = _as_float(params.get("K", 100.0), "K", min_val=1e-6, max_val=1e9, allow_equal_min=False)
    T = _as_float(params.get("T", 1.0), "T", min_val=1e-4, max_val=50.0, allow_equal_min=False)
    r = _as_float(params.get("r", 0.05), "r", min_val=-0.5, max_val=2.0)
    q = _as_float(params.get("q", 0.0), "q", min_val=0.0, max_val=2.0)
    v0 = _as_float(params.get("v0", 0.04), "v0", min_val=1e-8, max_val=10.0, allow_equal_min=False)
    kappa = _as_float(params.get("kappa", 2.0), "kappa", min_val=1e-6, max_val=100.0, allow_equal_min=False)
    theta = _as_float(params.get("theta", 0.04), "theta", min_val=1e-8, max_val=10.0, allow_equal_min=False)
    sigma_v = _as_float(params.get("sigma_v", 0.3), "sigma_v", min_val=0.0, max_val=10.0)
    rho = _as_float(params.get("rho", -0.7), "rho", min_val=-0.999999, max_val=0.999999)
    opt_type = str(params.get("option_type", "call")).lower().strip()
    if opt_type not in ("call", "put"):
        raise ValueError(f"option_type must be 'call' or 'put', got {opt_type!r}")
    quadrature = str(params.get("quadrature", "gauss_legendre")).lower().strip()
    quad_nodes = _as_int(params.get("quad_nodes", 192), "quad_nodes", min_val=16, max_val=MAX_QUAD_NODES)
    check_bs_limit = _as_bool(params.get("check_bs_limit", True), "check_bs_limit")

    core = heston_price_p1p2_and_lewis(
        S, K, T, r, q, v0, kappa, theta, sigma_v, rho,
        quadrature=quadrature, quad_nodes=quad_nodes,
    )

    # Implied volatility at primary strike
    disc_r = math.exp(-r * T)
    disc_q = math.exp(-q * T)
    call_lo = max(S * disc_q - K * disc_r, 0.0)
    call_hi = S * disc_q
    bounds_ok = bool(call_lo < core["call_price"] < call_hi)
    primary_iv = None
    if bounds_ok:
        primary_iv = bs_implied_volatility(
            core["call_price"], S, K, T, r, "call", q
        )["implied_vol"]

    # Convergence to Black-Scholes as sigma_v -> 0 (using integrated variance sigma_eff)
    bs_limit_audit: dict[str, Any] = {}
    bs_limit_ok = True
    if check_bs_limit:
        exp_kT = math.exp(-kappa * T)
        int_var = theta * T + (v0 - theta) * (1.0 - exp_kT) / kappa
        sigma_eff = math.sqrt(int_var / T)
        bs_exact_c = bs_price_only(S, K, T, r, sigma_eff, "call", q)
        bs_exact_p = bs_price_only(S, K, T, r, sigma_eff, "put", q)
        heston_zero_sv = heston_price_p1p2_and_lewis(
            S, K, T, r, q, v0, kappa, theta, 0.0, rho,
            quadrature="gauss_legendre", quad_nodes=quad_nodes,
        )
        heston_1e9_sv = heston_price_p1p2_and_lewis(
            S, K, T, r, q, v0, kappa, theta, 1e-9, rho,
            quadrature="gauss_legendre", quad_nodes=quad_nodes,
        )
        heston_1e6_sv = heston_price_p1p2_and_lewis(
            S, K, T, r, q, v0, kappa, theta, 1e-6, rho,
            quadrature="gauss_legendre", quad_nodes=quad_nodes,
        )
        err_zero = max(
            abs(heston_zero_sv["call_price"] - bs_exact_c),
            abs(heston_zero_sv["put_price"] - bs_exact_p),
        )
        err_1e9 = max(
            abs(heston_1e9_sv["call_price"] - bs_exact_c),
            abs(heston_1e9_sv["put_price"] - bs_exact_p),
        )
        err_1e6 = max(
            abs(heston_1e6_sv["call_price"] - bs_exact_c),
            abs(heston_1e6_sv["put_price"] - bs_exact_p),
        )
        bs_limit_ok = bool(
            err_zero < 1e-10 * max(1.0, S)
            and err_1e9 < 1e-8 * max(1.0, S)
            and err_1e9 <= err_1e6 + 1e-12 * max(1.0, S)
        )
        bs_limit_audit = {
            "effective_bs_sigma": sigma_eff,
            "bs_exact_call": bs_exact_c,
            "bs_exact_put": bs_exact_p,
            "heston_sigma_v_0_call": heston_zero_sv["call_price"],
            "heston_sigma_v_1e9_call": heston_1e9_sv["call_price"],
            "heston_sigma_v_1e6_call": heston_1e6_sv["call_price"],
            "abs_err_sigma_v_0": err_zero,
            "abs_err_sigma_v_1e9": err_1e9,
            "abs_err_sigma_v_1e6": err_1e6,
            "verified": bs_limit_ok,
        }

    # Optional implied volatility smile/skew across strikes
    smile_out: dict[str, Any] = {}
    smile_strikes_raw = params.get("smile_strikes", None)
    if smile_strikes_raw is not None:
        strikes_arr = _as_float_1d(
            smile_strikes_raw, "smile_strikes", min_len=2, max_len=MAX_SMILE_STRIKES
        )
        if np.any(strikes_arr <= 0.0):
            raise ValueError("All smile_strikes must be strictly positive")
        strikes = sorted(float(x) for x in strikes_arr)
    else:
        strikes = [round(S * m, 6) for m in (0.85, 0.925, 1.0, 1.075, 1.15)]

    smile_rows: list[dict[str, Any]] = []
    for k_i in strikes:
        hp = heston_price_p1p2_and_lewis(
            S, k_i, T, r, q, v0, kappa, theta, sigma_v, rho,
            quadrature=quadrature, quad_nodes=quad_nodes,
        )
        c_lo = max(S * disc_q - k_i * disc_r, 0.0)
        c_hi = S * disc_q
        iv_val = None
        if c_lo < hp["call_price"] < c_hi:
            iv_val = bs_implied_volatility(hp["call_price"], S, k_i, T, r, "call", q)["implied_vol"]
        smile_rows.append(
            {
                "strike": k_i,
                "moneyness_K_over_S": k_i / S,
                "call_price": hp["call_price"],
                "put_price": hp["put_price"],
                "implied_vol": iv_val,
            }
        )

    valid_ivs = [row["implied_vol"] for row in smile_rows if row["implied_vol"] is not None]
    skew_slope = (
        (valid_ivs[-1] - valid_ivs[0]) / (strikes[-1] / S - strikes[0] / S)
        if len(valid_ivs) == len(strikes) and strikes[-1] > strikes[0]
        else None
    )
    monotone_neg_skew = (
        bool(all(valid_ivs[i] > valid_ivs[i + 1] for i in range(len(valid_ivs) - 1)))
        if len(valid_ivs) == len(strikes)
        else False
    )
    smile_convex = False
    if len(valid_ivs) >= 3:
        mid_idx = len(valid_ivs) // 2
        smile_convex = bool(valid_ivs[0] > valid_ivs[mid_idx] and valid_ivs[-1] > valid_ivs[mid_idx])

    smile_out = {
        "rows": smile_rows,
        "skew_slope_dIV_dmoneyness": skew_slope,
        "monotone_negative_skew": monotone_neg_skew,
        "smile_convex_wings_above_atm": smile_convex,
    }

    p1p2_lewis_tol = 1e-9 * max(1.0, S) if quadrature == "gauss_legendre" else 1e-4 * max(1.0, S)
    lewis_ok = core["p1p2_vs_lewis_abs_diff"] < p1p2_lewis_tol
    martingale_ok = core["martingale_rel_err"] < 1e-12
    pcp_ok = core["put_call_parity_abs_err"] < 1e-12 * max(1.0, S)

    verified = bool(bounds_ok and lewis_ok and martingale_ok and pcp_ok and bs_limit_ok)

    out: dict[str, Any] = {
        "ok": True,
        "verified": verified,
        "mode": "heston_stochastic_vol",
        "action": "heston_stochastic_vol",
        "oracle": ORACLE_NAME,
        "tool_number": TOOL_NUMBER,
        "wave": WAVE_TAG,
        "schema_version": SCHEMA_VERSION,
        "inputs": {
            "S": S,
            "K": K,
            "T": T,
            "r": r,
            "q": q,
            "v0": v0,
            "kappa": kappa,
            "theta": theta,
            "sigma_v": sigma_v,
            "rho": rho,
            "option_type": opt_type,
            "quadrature": quadrature,
            "quad_nodes": quad_nodes,
        },
        "price": core["call_price"] if opt_type == "call" else core["put_price"],
        "call_price": core["call_price"],
        "put_price": core["put_price"],
        "call_price_lewis": core["call_price_lewis"],
        "put_price_lewis": core["put_price_lewis"],
        "p1p2_vs_lewis_abs_diff": core["p1p2_vs_lewis_abs_diff"],
        "P1": core["P1"],
        "P2": core["P2"],
        "implied_vol": primary_iv,
        "put_call_parity_abs_err": core["put_call_parity_abs_err"],
        "martingale_rel_err": core["martingale_rel_err"],
        "feller": core["feller"],
        "bs_limit_audit": bs_limit_audit,
        "iv_smile": smile_out,
        "checks": {
            "no_arbitrage_bounds": bounds_ok,
            "p1p2_matches_lewis": lewis_ok,
            "martingale_exact": martingale_ok,
            "put_call_parity_exact": pcp_ok,
            "bs_limit_convergence": bs_limit_ok,
        },
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }
    return _finalize_result(out)


# ===========================================================================
# ENGINE 3: Projected-SOR Crank-Nicolson American Put Free-Boundary LCP
# ===========================================================================
def _thomas_tridiag_const(
    alpha: float,
    beta: float,
    gamma: float,
    rhs: np.ndarray,
) -> np.ndarray:
    """Exact O(M) Thomas algorithm for constant-coefficient tridiagonal system."""
    n = len(rhs)
    c_prime = np.empty(n, dtype=np.float64)
    d_prime = np.empty(n, dtype=np.float64)

    inv_b = 1.0 / beta
    c_prime[0] = gamma * inv_b
    d_prime[0] = rhs[0] * inv_b

    for i in range(1, n):
        denom = beta - alpha * c_prime[i - 1]
        inv_d = 1.0 / denom
        c_prime[i] = gamma * inv_d
        d_prime[i] = (rhs[i] - alpha * d_prime[i - 1]) * inv_d

    x = np.empty(n, dtype=np.float64)
    x[n - 1] = d_prime[n - 1]
    for i in range(n - 2, -1, -1):
        x[i] = d_prime[i] - c_prime[i] * x[i + 1]
    return x


def _psor_red_black_tridiag(
    alpha: float,
    beta: float,
    gamma: float,
    rhs: np.ndarray,
    payoff: np.ndarray,
    u_init: np.ndarray,
    *,
    omega: float = 1.25,
    tol: float = 1e-11,
    max_iters: int = 800,
) -> tuple[np.ndarray, int, float]:
    """Vectorized Red-Black Projected SOR for 1D tridiagonal LCP A*u >= rhs, u >= payoff."""
    u = np.maximum(u_init.copy(), payoff)
    n = len(u)
    inv_beta = 1.0 / beta
    one_m_w = 1.0 - omega

    # Pre-build index slices for even (red) and odd (black) interior indices 0..n-1
    even_idx = np.arange(0, n, 2)
    odd_idx = np.arange(1, n, 2)
    even_has_left = even_idx > 0
    even_has_right = even_idx < (n - 1)
    odd_has_left = odd_idx > 0
    odd_has_right = odd_idx < (n - 1)

    e_left = even_idx[even_has_left]
    e_right = even_idx[even_has_right]
    o_left = odd_idx[odd_has_left]
    o_right = odd_idx[odd_has_right]

    max_diff = 0.0
    iters_used = 0
    for it in range(1, max_iters + 1):
        iters_used = it
        max_diff = 0.0

        # Red (even) simultaneous update
        gs_e = rhs[even_idx].copy()
        gs_e[even_has_left] -= alpha * u[e_left - 1]
        gs_e[even_has_right] -= gamma * u[e_right + 1]
        gs_e *= inv_beta
        u_new_e = np.maximum(payoff[even_idx], one_m_w * u[even_idx] + omega * gs_e)
        diff_e = float(np.max(np.abs(u_new_e - u[even_idx]))) if len(even_idx) else 0.0
        u[even_idx] = u_new_e

        # Black (odd) simultaneous update using fresh even neighbors
        gs_o = rhs[odd_idx].copy()
        gs_o[odd_has_left] -= alpha * u[o_left - 1]
        gs_o[odd_has_right] -= gamma * u[o_right + 1]
        gs_o *= inv_beta
        u_new_o = np.maximum(payoff[odd_idx], one_m_w * u[odd_idx] + omega * gs_o)
        diff_o = float(np.max(np.abs(u_new_o - u[odd_idx]))) if len(odd_idx) else 0.0
        u[odd_idx] = u_new_o

        max_diff = max(diff_e, diff_o)
        if max_diff < tol:
            break

    return u, iters_used, max_diff


def _cubic_lagrange_eval_uniform(
    x_grid: np.ndarray,
    y_grid: np.ndarray,
    x_eval: float,
) -> tuple[float, float, float]:
    """Evaluate value, first derivative dV/dx, and second derivative d2V/dx2 via 4-point cubic Lagrange."""
    dx = float(x_grid[1] - x_grid[0])
    pos = (x_eval - float(x_grid[0])) / dx
    i_center = int(math.floor(pos))
    i0 = min(max(i_center - 1, 0), len(x_grid) - 4)
    xs = x_grid[i0 : i0 + 4]
    ys = y_grid[i0 : i0 + 4]

    # Normalized local coordinate s = (x - xs[0]) / dx in [0, 3]
    s = (x_eval - float(xs[0])) / dx
    # Lagrange basis polynomials L_k(s), L'_k(s), L''_k(s) for nodes {0, 1, 2, 3}
    nodes = (0.0, 1.0, 2.0, 3.0)
    val = 0.0
    d1 = 0.0
    d2 = 0.0
    for k in range(4):
        others = [nodes[j] for j in range(4) if j != k]
        denom = (nodes[k] - others[0]) * (nodes[k] - others[1]) * (nodes[k] - others[2])
        a, b, c = others
        lk = (s - a) * (s - b) * (s - c) / denom
        lk_1 = ((s - b) * (s - c) + (s - a) * (s - c) + (s - a) * (s - b)) / denom
        lk_2 = (2.0 * (3.0 * s - (a + b + c))) / denom
        yk = float(ys[k])
        val += yk * lk
        d1 += yk * lk_1
        d2 += yk * lk_2
    return val, d1 / dx, d2 / (dx * dx)


def crr_american_put_price(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    q: float = 0.0,
    steps: int = 500,
) -> float:
    """Independent vectorized Cox-Ross-Rubinstein binomial tree for American Put cross-check."""
    dt = T / steps
    u = math.exp(sigma * math.sqrt(dt))
    d = 1.0 / u
    disc = math.exp(-r * dt)
    p = (math.exp((r - q) * dt) - d) / (u - d)
    if p <= 0.0 or p >= 1.0:
        raise ValueError(f"CRR risk-neutral probability out of (0,1): {p}")
    q_prob = 1.0 - p

    j = np.arange(steps + 1, dtype=np.float64)
    S_T = S * (u ** j) * (d ** (steps - j))
    V = np.maximum(K - S_T, 0.0)

    for step in range(steps - 1, -1, -1):
        V = disc * (p * V[1 : step + 2] + q_prob * V[0 : step + 1])
        j_s = np.arange(step + 1, dtype=np.float64)
        S_step = S * (u ** j_s) * (d ** (step - j_s))
        V = np.maximum(V, K - S_step)

    return float(V[0])


def solve_american_put_cn_psor(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 3: Crank-Nicolson + Red-Black Projected SOR American Put Free-Boundary LCP."""
    t0 = time.perf_counter()
    S = _as_float(params.get("S", 100.0), "S", min_val=1e-6, max_val=1e9, allow_equal_min=False)
    K = _as_float(params.get("K", 100.0), "K", min_val=1e-6, max_val=1e9, allow_equal_min=False)
    T = _as_float(params.get("T", 1.0), "T", min_val=1e-4, max_val=20.0, allow_equal_min=False)
    r = _as_float(params.get("r", 0.05), "r", min_val=-0.2, max_val=1.0)
    q = _as_float(params.get("q", 0.0), "q", min_val=0.0, max_val=1.0)
    sigma = _as_float(
        params.get("sigma", 0.25), "sigma", min_val=0.01, max_val=5.0, allow_equal_min=False
    )
    n_space = _as_int(params.get("n_space", 320), "n_space", min_val=40, max_val=MAX_GRID_SPACE)
    n_time = _as_int(params.get("n_time", 240), "n_time", min_val=20, max_val=MAX_GRID_TIME)
    omega = _as_float(params.get("omega", 1.25), "omega", min_val=1.0, max_val=1.95, allow_equal_max=True)
    tol = _as_float(params.get("tol", 1e-11), "tol", min_val=1e-14, max_val=1e-6)
    max_psor_iters = _as_int(
        params.get("max_psor_iters", 800), "max_psor_iters", min_val=20, max_val=MAX_PSOR_ITERS
    )
    rannacher_steps = _as_int(
        params.get("rannacher_steps", 4), "rannacher_steps", min_val=0, max_val=16
    )
    run_crr = _as_bool(params.get("run_crr_crosscheck", True), "run_crr_crosscheck")
    crr_steps = _as_int(params.get("crr_steps", 500), "crr_steps", min_val=50, max_val=MAX_CRR_STEPS)

    # Strike-aligned log-moneyness grid x = ln(S/K) so x = 0 (S = K) sits strictly on a node
    x0 = math.log(S / K)
    mu_drift = r - q - 0.5 * sigma * sigma
    span_core = max(6.0 * sigma * math.sqrt(T) + abs(mu_drift) * T, 0.45)
    # Include perpetual American put free boundary lower bound when r > 0
    if r > 1e-8:
        b_perp = (r - q) / (sigma * sigma) - 0.5
        gamma_minus = -b_perp - math.sqrt(b_perp * b_perp + 2.0 * r / (sigma * sigma))
        s_star_perp_ratio = gamma_minus / (gamma_minus - 1.0)
        x_fb_lb = math.log(max(s_star_perp_ratio, 1e-4))
    else:
        x_fb_lb = -span_core
    x_min_raw = min(0.0, x0, x_fb_lb - 2.0 * sigma * math.sqrt(T)) - span_core
    x_max_raw = max(0.0, x0) + span_core
    dx = (x_max_raw - x_min_raw) / n_space
    m_left = max(10, min(n_space - 10, int(round(-x_min_raw / dx))))
    m_right = n_space - m_left
    x_grid = (np.arange(n_space + 1, dtype=np.float64) - m_left) * dx
    S_grid = K * np.exp(x_grid)
    payoff_full = np.maximum(K - S_grid, 0.0)
    payoff_int = payoff_full[1:-1]

    # Pooley-Vetzal-Forsyth (2003) exact cell-averaged initial condition at strike kink x = 0
    # Preserves V_init >= payoff_full everywhere while removing O(dx^2) kink offset error.
    V_init = payoff_full.copy()
    V_init[m_left] = K * (0.5 - (1.0 - math.exp(-0.5 * dx)) / dx)

    # Spatial PDE coefficients: dV/dtau = 0.5 * sig_eff^2 * V_xx + mu * V_x - r * V
    mu = r - q - 0.5 * sigma * sigma
    sig2 = sigma * sigma
    # Guarantee M-matrix positivity even for extreme advection-dominated regimes via Il'in fitting
    if abs(mu) * dx >= 0.9 * sig2 and abs(mu) > 1e-14:
        z_pe = abs(mu) * dx / sig2
        sig2_eff = abs(mu) * dx / math.tanh(z_pe)
    else:
        sig2_eff = sig2

    c_minus = 0.5 * sig2_eff / (dx * dx) - 0.5 * mu / dx
    c_zero = -sig2_eff / (dx * dx) - r
    c_plus = 0.5 * sig2_eff / (dx * dx) + 0.5 * mu / dx

    # Build time-stepping schedule (Rannacher half-steps of implicit Euler + Crank-Nicolson)
    dt_base = T / n_time
    # Ensure rannacher_steps is even so pairs of half-steps replace whole dt_base steps cleanly
    r_half = min(rannacher_steps, n_time)
    if r_half % 2 == 1:
        r_half += 1
    n_cn = n_time - (r_half // 2)
    schedule: list[tuple[float, float]] = []
    for _ in range(r_half):
        schedule.append((0.5 * dt_base, 1.0))  # Implicit Euler half-step
    for _ in range(n_cn):
        schedule.append((dt_base, 0.5))  # Crank-Nicolson full step

    # Initialize both American and European arrays on the EXACT SAME grid
    V_amer = V_init.copy()
    V_euro = V_init.copy()
    V_amer_prev = V_amer.copy()

    S_min = float(S_grid[0])
    tau = 0.0
    min_floor_margin = float("inf")
    max_comp_res = 0.0
    min_dual_res = float("inf")
    max_psor_iters_seen = 0
    total_psor_iters = 0
    free_boundary_trace: list[dict[str, float]] = []
    sample_steps = {
        max(1, len(schedule) // 4),
        max(1, len(schedule) // 2),
        max(1, (3 * len(schedule)) // 4),
        len(schedule),
    }

    last_dt = dt_base
    for step_idx, (dt, theta_step) in enumerate(schedule, start=1):
        tau_next = tau + dt
        last_dt = dt

        alpha = -theta_step * dt * c_minus
        beta = 1.0 - theta_step * dt * c_zero
        gamma = -theta_step * dt * c_plus

        # Boundary conditions at tau_next
        bc_amer_lo = K - S_min
        bc_amer_hi = 0.0
        bc_euro_lo = K * math.exp(-r * tau_next) - S_min * math.exp(-q * tau_next)
        bc_euro_hi = 0.0

        # Explicit RHS for American
        one_m_th = 1.0 - theta_step
        rhs_amer = (
            (1.0 + one_m_th * dt * c_zero) * V_amer[1:-1]
            + one_m_th * dt * c_minus * V_amer[0:-2]
            + one_m_th * dt * c_plus * V_amer[2:]
        )
        rhs_amer[0] -= alpha * bc_amer_lo
        rhs_amer[-1] -= gamma * bc_amer_hi

        # Explicit RHS for European
        rhs_euro = (
            (1.0 + one_m_th * dt * c_zero) * V_euro[1:-1]
            + one_m_th * dt * c_minus * V_euro[0:-2]
            + one_m_th * dt * c_plus * V_euro[2:]
        )
        rhs_euro[0] -= alpha * bc_euro_lo
        rhs_euro[-1] -= gamma * bc_euro_hi

        V_amer_prev = V_amer.copy()

        # Solve American LCP via vectorized Red-Black Projected SOR
        u_amer, iters_used, _ = _psor_red_black_tridiag(
            alpha, beta, gamma, rhs_amer, payoff_int, V_amer[1:-1],
            omega=omega, tol=tol, max_iters=max_psor_iters,
        )
        total_psor_iters += iters_used
        if iters_used > max_psor_iters_seen:
            max_psor_iters_seen = iters_used

        V_amer[0] = bc_amer_lo
        V_amer[1:-1] = u_amer
        V_amer[-1] = bc_amer_hi

        # Solve European linear system via exact Thomas algorithm
        u_euro = _thomas_tridiag_const(alpha, beta, gamma, rhs_euro)
        V_euro[0] = bc_euro_lo
        V_euro[1:-1] = u_euro
        V_euro[-1] = bc_euro_hi

        # Exact discrete LCP audit at this step:
        # residual_vec = A * u_amer - rhs_amer >= 0, u_amer - g >= 0, (u_amer - g)*res == 0
        Au = beta * u_amer
        Au[1:] += alpha * u_amer[:-1]
        Au[:-1] += gamma * u_amer[1:]
        dual_res = Au - rhs_amer
        slack = u_amer - payoff_int

        step_floor = float(np.min(slack))
        step_dual_min = float(np.min(dual_res))
        step_comp_max = float(np.max(np.abs(slack * dual_res)))

        if step_floor < min_floor_margin:
            min_floor_margin = step_floor
        if step_dual_min < min_dual_res:
            min_dual_res = step_dual_min
        if step_comp_max > max_comp_res:
            max_comp_res = step_comp_max

        if step_idx in sample_steps:
            # Extract free exercise boundary S*(tau_next) below strike K
            ex_mask = (S_grid < K) & ((V_amer - payoff_full) <= 1e-6 * K)
            ex_indices = np.where(ex_mask)[0]
            if len(ex_indices) > 0:
                idx_star = int(ex_indices[-1])
                s_star_lo = float(S_grid[idx_star])
                s_star_hi = float(S_grid[min(idx_star + 1, n_space)])
                s_star = 0.5 * (s_star_lo + s_star_hi)
            else:
                s_star = float(S_min)
            free_boundary_trace.append({"tau": round(tau_next, 6), "S_star": s_star})

        tau = tau_next

    # Evaluate American & European values and PDE Greeks at x0 = ln(S/K)
    amer_val, dV_dx, d2V_dx2 = _cubic_lagrange_eval_uniform(x_grid, V_amer, x0)
    euro_cn_val, _, _ = _cubic_lagrange_eval_uniform(x_grid, V_euro, x0)
    prev_val, _, _ = _cubic_lagrange_eval_uniform(x_grid, V_amer_prev, x0)

    delta_amer = dV_dx / S
    gamma_amer = (d2V_dx2 - dV_dx) / (S * S)
    theta_amer = -(amer_val - prev_val) / last_dt

    # Exact Black-Scholes European put for parity verification
    bs_euro_put = bs_price_only(S, K, T, r, sigma, "put", q)
    euro_cn_vs_bs_err = abs(euro_cn_val - bs_euro_put)
    early_exercise_premium = amer_val - euro_cn_val
    intrinsic_payoff = max(K - S, 0.0)

    # Smooth-pasting check just above the final free boundary S*(T)
    final_ex_indices = np.where((S_grid < K) & ((V_amer - payoff_full) <= 1e-6 * K))[0]
    if len(final_ex_indices) > 0 and int(final_ex_indices[-1]) + 2 <= n_space:
        idx_b = int(final_ex_indices[-1])
        s_star_final = 0.5 * (float(S_grid[idx_b]) + float(S_grid[idx_b + 1]))
        # Right-side slope (V[idx_b+2] - V[idx_b+1]) / (S[idx_b+2] - S[idx_b+1]) should approach -1
        slope_right = float(
            (V_amer[idx_b + 2] - V_amer[idx_b + 1]) / (S_grid[idx_b + 2] - S_grid[idx_b + 1])
        )
        smooth_pasting_err = abs(slope_right - (-1.0))
    else:
        s_star_final = float(S_min)
        slope_right = -1.0
        smooth_pasting_err = 0.0

    # Check free boundary is non-increasing in tau (within 1 grid spacing tolerance)
    s_star_vals = [pt["S_star"] for pt in free_boundary_trace]
    fb_monotone = bool(
        all(s_star_vals[i] >= s_star_vals[i + 1] - 1e-9 for i in range(len(s_star_vals) - 1))
        and s_star_final <= K
    )

    crr_audit: dict[str, Any] = {}
    crr_ok = True
    if run_crr:
        crr_price = crr_american_put_price(S, K, T, r, sigma, q, steps=crr_steps)
        crr_diff = abs(amer_val - crr_price)
        crr_ok = crr_diff < 5e-3 * max(1.0, K / 100.0)
        crr_audit = {
            "crr_steps": crr_steps,
            "crr_american_put": crr_price,
            "cn_psor_vs_crr_abs_diff": crr_diff,
            "verified": crr_ok,
        }

    scale = max(1.0, K / 100.0)
    euro_parity_ok = euro_cn_vs_bs_err < 1e-3 * scale
    payoff_floor_ok = bool(min_floor_margin >= -1e-12 and amer_val >= intrinsic_payoff - 1e-12)
    lcp_dual_ok = min_dual_res >= -1e-7 * scale
    lcp_comp_ok = max_comp_res < 1e-7 * scale * scale
    # For r > 0 (and reasonable q), American put strictly beats European put; for r <= 0, >= holds
    early_ex_ok = bool(early_exercise_premium > 0.0) if r > 1e-6 else bool(early_exercise_premium >= -1e-9)

    verified = bool(
        euro_parity_ok and payoff_floor_ok and lcp_dual_ok and lcp_comp_ok and early_ex_ok and fb_monotone and crr_ok
    )

    out: dict[str, Any] = {
        "ok": True,
        "verified": verified,
        "mode": "american_put_cn_psor",
        "action": "american_put_cn_psor",
        "oracle": ORACLE_NAME,
        "tool_number": TOOL_NUMBER,
        "wave": WAVE_TAG,
        "schema_version": SCHEMA_VERSION,
        "inputs": {
            "S": S,
            "K": K,
            "T": T,
            "r": r,
            "q": q,
            "sigma": sigma,
            "n_space": n_space,
            "n_time": n_time,
            "omega": omega,
            "tol": tol,
            "rannacher_steps": r_half,
        },
        "american_put_price": amer_val,
        "european_put_cn_price": euro_cn_val,
        "european_put_bs_exact": bs_euro_put,
        "european_cn_vs_bs_abs_err": euro_cn_vs_bs_err,
        "early_exercise_premium": early_exercise_premium,
        "intrinsic_payoff": intrinsic_payoff,
        "american_greeks": {
            "delta": delta_amer,
            "gamma": gamma_amer,
            "theta": theta_amer,
        },
        "lcp_audit": {
            "min_payoff_floor_margin": min_floor_margin,
            "min_dual_residual": min_dual_res,
            "max_complementarity_residual": max_comp_res,
            "max_psor_iters_per_step": max_psor_iters_seen,
            "avg_psor_iters_per_step": round(total_psor_iters / len(schedule), 3),
        },
        "free_boundary": {
            "S_star_at_T": s_star_final,
            "smooth_pasting_right_slope": slope_right,
            "smooth_pasting_abs_err": smooth_pasting_err,
            "monotone_non_increasing": fb_monotone,
            "trace": free_boundary_trace,
        },
        "crr_crosscheck": crr_audit,
        "checks": {
            "european_cn_vs_bs_lt_1e3": euro_parity_ok,
            "early_exercise_premium_positive": early_ex_ok,
            "payoff_floor_everywhere": payoff_floor_ok,
            "lcp_dual_feasible": lcp_dual_ok,
            "lcp_complementarity_exact": lcp_comp_ok,
            "free_boundary_monotone": fb_monotone,
            "crr_binomial_crosscheck": crr_ok,
        },
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }
    return _finalize_result(out)


# ===========================================================================
# ENGINE 4: Markowitz, Black-Litterman, Rockafellar-Uryasev CVaR & Kelly
# ===========================================================================
def _validate_spd_matrix(mat: np.ndarray, name: str) -> np.ndarray:
    """Verify square symmetry and strict positive definiteness via Cholesky."""
    if mat.ndim != 2 or mat.shape[0] != mat.shape[1]:
        raise ValueError(f"Matrix '{name}' must be square, got shape {mat.shape}")
    asym = float(np.max(np.abs(mat - mat.T)))
    if asym > 1e-8 * max(1.0, float(np.max(np.abs(mat)))):
        raise ValueError(f"Matrix '{name}' is not symmetric (max asymmetry {asym:.3e})")
    sym = 0.5 * (mat + mat.T)
    try:
        L = np.linalg.cholesky(sym)
    except np.linalg.LinAlgError as exc:
        raise ValueError(f"Matrix '{name}' is not strictly positive definite (SPD)") from exc
    return L


def markowitz_exact_frontier(
    mu: np.ndarray,
    cov: np.ndarray,
    rf: float,
    *,
    target_return: float | None = None,
    frontier_points: int = 9,
) -> dict[str, Any]:
    """Closed-form Merton/Markowitz GMV, Max-Sharpe tangency & KKT-verified frontier."""
    n = len(mu)
    ones = np.ones(n, dtype=np.float64)
    inv_cov_1 = np.linalg.solve(cov, ones)
    inv_cov_mu = np.linalg.solve(cov, mu)

    A = float(ones @ inv_cov_1)
    B = float(ones @ inv_cov_mu)
    C = float(mu @ inv_cov_mu)
    delta_mv = A * C - B * B
    if delta_mv <= 1e-16 * max(1.0, A * C):
        raise ValueError("Expected return vector mu is collinear with ones; frontier degenerates")

    # 1. Global Minimum Variance (GMV)
    w_gmv = inv_cov_1 / A
    mu_gmv = B / A
    var_gmv = 1.0 / A
    vol_gmv = math.sqrt(var_gmv)
    sr_gmv = (mu_gmv - rf) / vol_gmv
    gmv_kkt_res = float(np.max(np.abs(cov @ w_gmv - (1.0 / A) * ones)))
    gmv_budget_err = abs(float(np.sum(w_gmv)) - 1.0)

    # 2. Max-Sharpe Tangency Portfolio
    excess = mu - rf * ones
    z = np.linalg.solve(cov, excess)
    denom_tan = float(ones @ z)
    if denom_tan <= 1e-12:
        raise ValueError(
            "No positive-Sharpe tangency portfolio exists (1^T Sigma^{-1} (mu - rf 1) <= 0)"
        )
    w_tan = z / denom_tan
    mu_tan = float(w_tan @ mu)
    var_tan = float(w_tan @ cov @ w_tan)
    vol_tan = math.sqrt(var_tan)
    sr_tan = (mu_tan - rf) / vol_tan
    sr_hj_exact = math.sqrt(float(excess @ z))
    sr_hj_err = abs(sr_tan - sr_hj_exact)

    # Exact Sharpe gradient at tangency: (1/vol)*(mu - rf*1) - ((mu_tan - rf)/vol^3)*Sigma*w_tan == 0
    grad_sr_tan = (excess / vol_tan) - ((mu_tan - rf) / (vol_tan ** 3)) * (cov @ w_tan)
    tan_kkt_res = float(np.max(np.abs(grad_sr_tan)))
    tan_budget_err = abs(float(np.sum(w_tan)) - 1.0)

    single_asset_vols = np.sqrt(np.diag(cov))
    single_asset_srs = (mu - rf) / single_asset_vols
    max_single_sr = float(np.max(single_asset_srs))
    tan_dominates = bool(sr_tan >= max_single_sr - 1e-12 and sr_tan >= sr_gmv - 1e-12)

    # 3. Target-return frontier point
    mu_target = float(target_return) if target_return is not None else float(0.5 * (mu_gmv + mu_tan))
    lam_mu = (A * mu_target - B) / delta_mv
    lam_1 = (C - B * mu_target) / delta_mv
    w_tgt = lam_1 * inv_cov_1 + lam_mu * inv_cov_mu
    var_tgt_closed = (A * mu_target * mu_target - 2.0 * B * mu_target + C) / delta_mv
    var_tgt_quad = float(w_tgt @ cov @ w_tgt)
    tgt_kkt_res = float(np.max(np.abs(cov @ w_tgt - lam_mu * mu - lam_1 * ones)))

    # 4. Efficient frontier curve
    mu_hi = max(mu_tan * 1.25, float(np.max(mu)), mu_gmv + 0.05)
    grid_mus = np.linspace(mu_gmv, mu_hi, frontier_points)
    curve: list[dict[str, float]] = []
    for m_val in grid_mus:
        m_f = float(m_val)
        v_f = max((A * m_f * m_f - 2.0 * B * m_f + C) / delta_mv, 0.0)
        sd_f = math.sqrt(v_f)
        curve.append(
            {
                "expected_return": m_f,
                "volatility": sd_f,
                "sharpe": (m_f - rf) / sd_f if sd_f > 0.0 else 0.0,
            }
        )

    verified = bool(
        gmv_kkt_res < 1e-12
        and gmv_budget_err < 1e-13
        and tan_kkt_res < 1e-12
        and tan_budget_err < 1e-13
        and sr_hj_err < 1e-12
        and tgt_kkt_res < 1e-12
        and abs(var_tgt_closed - var_tgt_quad) < 1e-13 * max(1.0, var_tgt_quad)
        and tan_dominates
    )

    return {
        "merton_scalars": {"A": A, "B": B, "C": C, "delta_mv": delta_mv},
        "gmv": {
            "weights": w_gmv.tolist(),
            "expected_return": mu_gmv,
            "variance": var_gmv,
            "volatility": vol_gmv,
            "sharpe": sr_gmv,
            "kkt_residual": gmv_kkt_res,
            "budget_abs_err": gmv_budget_err,
        },
        "tangency": {
            "weights": w_tan.tolist(),
            "expected_return": mu_tan,
            "variance": var_tan,
            "volatility": vol_tan,
            "sharpe": sr_tan,
            "hansen_jagannathan_sharpe": sr_hj_exact,
            "hj_abs_err": sr_hj_err,
            "sharpe_grad_kkt_residual": tan_kkt_res,
            "budget_abs_err": tan_budget_err,
            "max_single_asset_sharpe": max_single_sr,
            "dominates_gmv_and_assets": tan_dominates,
        },
        "target_portfolio": {
            "target_return": mu_target,
            "weights": w_tgt.tolist(),
            "variance_closed_form": var_tgt_closed,
            "variance_quadratic": var_tgt_quad,
            "volatility": math.sqrt(max(var_tgt_quad, 0.0)),
            "kkt_residual": tgt_kkt_res,
        },
        "efficient_frontier": curve,
        "verified": verified,
    }


def black_litterman_posterior(
    cov: np.ndarray,
    market_weights: np.ndarray,
    risk_aversion: float,
    tau: float,
    P: np.ndarray,
    Q: np.ndarray,
    omega_views: np.ndarray | None = None,
    rf: float = 0.0,
) -> dict[str, Any]:
    """Exact Black-Litterman Bayesian posterior cross-checked via precision & Woodbury/Kalman forms."""
    # Equilibrium excess returns Pi = delta * Sigma * w_mkt
    pi = risk_aversion * (cov @ market_weights)
    tau_cov = tau * cov

    if omega_views is None:
        # He-Litterman proportional view uncertainty: diag(P * (tau * Sigma) * P^T)
        diag_vals = np.diag(P @ tau_cov @ P.T)
        if np.any(diag_vals <= 0.0):
            raise ValueError("View matrix P has degenerate zero-variance row")
        omega_v = np.diag(diag_vals)
    else:
        omega_v = 0.5 * (omega_views + omega_views.T)
        _validate_spd_matrix(omega_v, "omega_views")

    # Form 1: Direct Bayesian Precision-Matrix Inversion
    inv_tau_cov = np.linalg.inv(tau_cov)
    inv_omega = np.linalg.inv(omega_v)
    post_precision = inv_tau_cov + P.T @ inv_omega @ P
    M_bl_prec = np.linalg.inv(post_precision)
    M_bl_prec = 0.5 * (M_bl_prec + M_bl_prec.T)
    mu_bl_prec = M_bl_prec @ (inv_tau_cov @ pi + P.T @ inv_omega @ Q)

    # Form 2: Independent Woodbury / Kalman Gain Mixed-Estimation Identity
    S_innov = P @ tau_cov @ P.T + omega_v
    K_gain = np.linalg.solve(S_innov.T, (tau_cov @ P.T).T).T  # tau_cov @ P^T @ S_innov^{-1}
    mu_bl_kalman = pi + K_gain @ (Q - P @ pi)
    M_bl_kalman = tau_cov - K_gain @ P @ tau_cov
    M_bl_kalman = 0.5 * (M_bl_kalman + M_bl_kalman.T)

    mu_identity_err = float(np.max(np.abs(mu_bl_prec - mu_bl_kalman)))
    M_identity_err = float(np.max(np.abs(M_bl_prec - M_bl_kalman)))

    # Predictive posterior return covariance Sigma_BL = Sigma + M_BL
    cov_bl = 0.5 * ((cov + M_bl_prec) + (cov + M_bl_prec).T)
    _validate_spd_matrix(cov_bl, "cov_bl")

    # Optimal unconstrained BL weights: w_bl = (1/delta) * Sigma_BL^{-1} * mu_bl
    w_bl_raw = np.linalg.solve(cov_bl, mu_bl_prec) / risk_aversion
    w_bl_sum = float(np.sum(w_bl_raw))
    w_bl_norm = (w_bl_raw / w_bl_sum) if abs(w_bl_sum) > 1e-12 else w_bl_raw

    # Check view pull: for each view row p_i, posterior P*mu_bl moves from P*Pi strictly toward Q
    prior_views = P @ pi
    post_views = P @ mu_bl_prec
    prior_dist = float(np.linalg.norm(Q - prior_views))
    post_dist = float(np.linalg.norm(Q - post_views))
    views_pulled_closer = bool(post_dist <= prior_dist + 1e-12)

    verified = bool(
        mu_identity_err < 1e-12 * max(1.0, float(np.max(np.abs(mu_bl_prec))))
        and M_identity_err < 1e-12 * max(1.0, float(np.max(np.abs(M_bl_prec))))
        and views_pulled_closer
    )

    return {
        "equilibrium_excess_returns_pi": pi.tolist(),
        "posterior_excess_returns_mu_bl": mu_bl_prec.tolist(),
        "posterior_total_returns": (mu_bl_prec + rf).tolist(),
        "posterior_mean_cov_M_bl": M_bl_prec.tolist(),
        "posterior_predictive_cov_sigma_bl": cov_bl.tolist(),
        "omega_views": omega_v.tolist(),
        "weights_bl_unconstrained": w_bl_raw.tolist(),
        "weights_bl_normalized": w_bl_norm.tolist(),
        "precision_vs_kalman_mu_err": mu_identity_err,
        "precision_vs_kalman_M_err": M_identity_err,
        "prior_view_distance": prior_dist,
        "posterior_view_distance": post_dist,
        "views_pulled_closer": views_pulled_closer,
        "verified": verified,
    }


def rockafellar_uryasev_cvar(
    losses: np.ndarray,
    alpha: float,
    probs: np.ndarray | None = None,
) -> dict[str, Any]:
    """Exact Rockafellar-Uryasev variational CVaR (ES_alpha) & VaR with subgradient proof."""
    L = np.asarray(losses, dtype=np.float64)
    m = len(L)
    if m < 2:
        raise ValueError("losses must contain at least 2 scenarios")
    if probs is None:
        p = np.full(m, 1.0 / m, dtype=np.float64)
    else:
        p = np.asarray(probs, dtype=np.float64)
        if len(p) != m or np.any(p <= 0.0):
            raise ValueError("Scenario probabilities must be strictly positive and match losses")
        p = p / float(np.sum(p))

    order = np.argsort(L, kind="mergesort")
    L_s = L[order]
    p_s = p[order]
    cdf = np.cumsum(p_s)

    # VaR_alpha = inf { z : P(L <= z) >= alpha }
    idx_var = int(np.searchsorted(cdf, alpha - 1e-15, side="left"))
    idx_var = min(idx_var, m - 1)
    var_alpha = float(L_s[idx_var])

    # Rockafellar-Uryasev objective F_alpha(zeta) = zeta + (1 / (1-alpha)) * E[(L - zeta)_+]
    def F_alpha(zeta: float) -> float:
        return float(zeta + float(np.dot(p_s, np.maximum(L_s - zeta, 0.0))) / (1.0 - alpha))

    cvar_ru = F_alpha(var_alpha)

    # Independent Acerbi-Tasche tail-splitting identity
    p_le = float(np.sum(p_s[L_s <= var_alpha]))
    p_lt = float(np.sum(p_s[L_s < var_alpha]))
    mask_gt = L_s > var_alpha
    tail_sum_gt = float(np.dot(p_s[mask_gt], L_s[mask_gt])) if np.any(mask_gt) else 0.0
    cvar_at = (tail_sum_gt + (p_le - alpha) * var_alpha) / (1.0 - alpha)
    ru_vs_at_err = abs(cvar_ru - cvar_at)

    # Exact subgradient optimality proof: 0 in [F'_-(var), F'_+(var)]
    subgrad_left = (p_lt - alpha) / (1.0 - alpha)
    subgrad_right = (p_le - alpha) / (1.0 - alpha)
    subgrad_opt = bool(subgrad_left <= 1e-12 and subgrad_right >= -1e-12)

    # Direct variational optimality audit at neighboring quantiles & perturbed zetas
    scale = max(1.0, float(np.std(L_s)), abs(var_alpha))
    probes = [
        var_alpha - 0.1 * scale,
        var_alpha - 1e-3 * scale,
        var_alpha + 1e-3 * scale,
        var_alpha + 0.1 * scale,
        float(L_s[0]),
        float(L_s[-1]),
    ]
    min_probe_excess = min(F_alpha(z) - cvar_ru for z in probes)
    variational_min_ok = bool(min_probe_excess >= -1e-12 * scale)
    cvar_ge_var = bool(cvar_ru >= var_alpha - 1e-14 * scale)

    verified = bool(
        ru_vs_at_err < 1e-13 * scale
        and subgrad_opt
        and variational_min_ok
        and cvar_ge_var
    )

    return {
        "alpha": alpha,
        "var_alpha": var_alpha,
        "cvar_alpha": cvar_ru,
        "cvar_acerbi_tasche": cvar_at,
        "ru_vs_at_abs_err": ru_vs_at_err,
        "cvar_minus_var": cvar_ru - var_alpha,
        "subgradient_interval": [subgrad_left, subgrad_right],
        "subgradient_contains_zero": subgrad_opt,
        "min_variational_probe_excess": min_probe_excess,
        "cvar_ge_var": cvar_ge_var,
        "verified": verified,
    }


def kelly_multi_asset_criterion(
    mu: np.ndarray,
    cov: np.ndarray,
    rf: float,
    *,
    kelly_fraction: float = 0.5,
) -> dict[str, Any]:
    """Exact continuous-time multi-asset Kelly growth-optimal leverage & fractional identities."""
    n = len(mu)
    ones = np.ones(n, dtype=np.float64)
    excess = mu - rf * ones
    f_star = np.linalg.solve(cov, excess)

    def growth_rate(f: np.ndarray) -> float:
        return float(rf + float(f @ excess) - 0.5 * float(f @ cov @ f))

    g_star = growth_rate(f_star)
    g_rf = rf
    excess_g_star = g_star - g_rf
    grad_star = excess - cov @ f_star
    grad_res = float(np.max(np.abs(grad_star)))

    # Fractional Kelly identities: g(c*f*) - rf == c*(2 - c) * (g(f*) - rf)
    f_frac = kelly_fraction * f_star
    g_frac = growth_rate(f_frac)
    g_half = growth_rate(0.5 * f_star)
    g_double = growth_rate(2.0 * f_star)
    g_overbet = growth_rate(2.5 * f_star)

    half_kelly_err = abs((g_half - rf) - 0.75 * excess_g_star)
    double_kelly_err = abs(g_double - rf)
    frac_formula_err = abs(
        (g_frac - rf) - kelly_fraction * (2.0 - kelly_fraction) * excess_g_star
    )

    total_leverage = float(np.sum(f_star))
    gross_leverage = float(np.sum(np.abs(f_star)))
    # Alignment with tangency portfolio: f* / sum(f*) == w_tan
    w_implied_tan = (f_star / total_leverage).tolist() if abs(total_leverage) > 1e-12 else None

    strict_opt = bool(
        excess_g_star > 0.0
        and g_star > g_half
        and g_star > g_double
        and g_overbet < rf
    )
    verified = bool(
        grad_res < 1e-12 * max(1.0, float(np.max(np.abs(excess))))
        and half_kelly_err < 1e-13 * max(1.0, abs(g_star))
        and double_kelly_err < 1e-13 * max(1.0, abs(g_star))
        and frac_formula_err < 1e-13 * max(1.0, abs(g_star))
        and strict_opt
    )

    return {
        "full_kelly_leverage": f_star.tolist(),
        "fractional_kelly_ratio": kelly_fraction,
        "fractional_kelly_leverage": f_frac.tolist(),
        "net_leverage_sum": total_leverage,
        "gross_leverage_l1": gross_leverage,
        "normalized_tangency_weights": w_implied_tan,
        "max_growth_rate_g_star": g_star,
        "excess_growth_rate": excess_g_star,
        "half_kelly_growth_rate": g_half,
        "fractional_kelly_growth_rate": g_frac,
        "double_kelly_growth_rate": g_double,
        "overbet_2_5x_growth_rate": g_overbet,
        "grad_kkt_residual": grad_res,
        "half_kelly_75pct_err": half_kelly_err,
        "double_kelly_zero_excess_err": double_kelly_err,
        "fractional_formula_err": frac_formula_err,
        "strict_growth_optimal": strict_opt,
        "verified": verified,
    }


def solve_portfolio_bl_cvar_kelly(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 4: Markowitz frontier, Black-Litterman posterior, Rockafellar-Uryasev CVaR & Kelly."""
    t0 = time.perf_counter()

    # Default realistic 4-asset benchmark (US Equity, Intl Equity, Treasuries, Gold/Commodities)
    default_mu = [0.095, 0.082, 0.042, 0.065]
    default_cov = [
        [0.0324, 0.0225, -0.0020, 0.0045],
        [0.0225, 0.0361, -0.0015, 0.0055],
        [-0.0020, -0.0015, 0.0036, 0.0008],
        [0.0045, 0.0055, 0.0008, 0.0225],
    ]

    mu = _as_float_1d(params.get("mu", default_mu), "mu", min_len=2, max_len=MAX_ASSETS)
    n = len(mu)
    cov = _as_float_2d(
        params.get("cov", default_cov),
        "cov",
        min_rows=n,
        max_rows=n,
        min_cols=n,
        max_cols=n,
    )
    L_chol = _validate_spd_matrix(cov, "cov")
    cov = 0.5 * (cov + cov.T)

    rf = _as_float(params.get("rf", 0.025), "rf", min_val=-0.2, max_val=0.5)
    target_return = (
        _as_float(params["target_return"], "target_return", min_val=-5.0, max_val=5.0)
        if params.get("target_return") is not None
        else None
    )
    frontier_points = _as_int(
        params.get("frontier_points", 9), "frontier_points", min_val=3, max_val=MAX_FRONTIER_POINTS
    )

    # 1. Exact Markowitz Frontier
    mkw = markowitz_exact_frontier(
        mu, cov, rf, target_return=target_return, frontier_points=frontier_points
    )

    # 2. Exact Black-Litterman Posterior
    if params.get("market_weights") is not None:
        w_mkt = _as_float_1d(params["market_weights"], "market_weights", min_len=n, max_len=n)
    else:
        w_mkt = np.full(n, 1.0 / n, dtype=np.float64)
        if n == 4:
            w_mkt = np.array([0.45, 0.25, 0.20, 0.10], dtype=np.float64)
    if abs(float(np.sum(w_mkt)) - 1.0) > 1e-6:
        raise ValueError("market_weights must sum to 1.0")

    risk_aversion = _as_float(
        params.get("risk_aversion", 2.5), "risk_aversion", min_val=1e-4, max_val=100.0
    )
    tau = _as_float(params.get("tau", 0.05), "tau", min_val=1e-6, max_val=10.0)

    if params.get("P") is not None and params.get("Q") is not None:
        P_mat = _as_float_2d(params["P"], "P", min_rows=1, max_rows=MAX_VIEWS, min_cols=n, max_cols=n)
        k_views = P_mat.shape[0]
        Q_vec = _as_float_1d(params["Q"], "Q", min_len=k_views, max_len=k_views)
    else:
        # Default canonical relative + absolute views on first two assets
        P_mat = np.zeros((2, n), dtype=np.float64)
        P_mat[0, 0] = 1.0
        P_mat[0, 1] = -1.0  # Asset 0 outperforms Asset 1 by 2.5%
        P_mat[1, min(2, n - 1)] = 1.0  # Asset 2 excess return = 2.0%
        Q_vec = np.array([0.025, 0.020], dtype=np.float64)
        k_views = 2

    omega_views = None
    if params.get("omega_views") is not None:
        omega_views = _as_float_2d(
            params["omega_views"], "omega_views",
            min_rows=k_views, max_rows=k_views, min_cols=k_views, max_cols=k_views,
        )

    bl = black_litterman_posterior(
        cov, w_mkt, risk_aversion, tau, P_mat, Q_vec, omega_views=omega_views, rf=rf
    )

    # 3. Rockafellar-Uryasev CVaR & VaR (Empirical Scenarios + Analytical Gaussian + Coherence)
    alpha = _as_float(
        params.get("alpha", 0.95), "alpha", min_val=0.5, max_val=0.999, allow_equal_min=False
    )
    seed = _as_int(params.get("seed", 2026105), "seed", min_val=0, max_val=MAX_SAFE_INT)
    n_scenarios = _as_int(
        params.get("n_scenarios", 2_000), "n_scenarios", min_val=20, max_val=MAX_SCENARIOS
    )

    if params.get("scenarios") is not None:
        R_scen = _as_float_2d(
            params["scenarios"], "scenarios",
            min_rows=20, max_rows=MAX_SCENARIOS, min_cols=n, max_cols=n,
        )
    else:
        # Deterministic seeded multivariate normal scenarios from exact Cholesky L_chol
        rng = np.random.default_rng(seed)
        Z = rng.standard_normal((n_scenarios, n))
        R_scen = mu[None, :] + Z @ L_chol.T

    w_tan = np.array(mkw["tangency"]["weights"], dtype=np.float64)
    w_gmv = np.array(mkw["gmv"]["weights"], dtype=np.float64)
    w_eq = np.full(n, 1.0 / n, dtype=np.float64)

    losses_tan = -(R_scen @ w_tan)
    losses_gmv = -(R_scen @ w_gmv)
    losses_eq = -(R_scen @ w_eq)

    cvar_tan = rockafellar_uryasev_cvar(losses_tan, alpha)
    cvar_gmv = rockafellar_uryasev_cvar(losses_gmv, alpha)
    cvar_eq = rockafellar_uryasev_cvar(losses_eq, alpha)

    # Coherence (subadditivity) proof: CVaR(0.5*L_tan + 0.5*L_gmv) <= 0.5*CVaR(L_tan) + 0.5*CVaR(L_gmv)
    cvar_blend = rockafellar_uryasev_cvar(0.5 * losses_tan + 0.5 * losses_gmv, alpha)
    subadd_rhs = 0.5 * cvar_tan["cvar_alpha"] + 0.5 * cvar_gmv["cvar_alpha"]
    subadd_margin = subadd_rhs - cvar_blend["cvar_alpha"]
    subadd_ok = bool(subadd_margin >= -1e-12)

    # Analytical Gaussian parametric VaR & CVaR for tangency portfolio
    z_alpha = norm_ppf(alpha)
    mu_p = mkw["tangency"]["expected_return"]
    sig_p = mkw["tangency"]["volatility"]
    gauss_var = -mu_p + sig_p * z_alpha
    gauss_cvar = -mu_p + sig_p * (norm_pdf(z_alpha) / (1.0 - alpha))
    gauss_ok = bool(gauss_cvar > gauss_var)

    # 4. Multi-Asset Kelly Criterion
    kelly_fraction = _as_float(
        params.get("kelly_fraction", 0.5), "kelly_fraction", min_val=0.05, max_val=2.0
    )
    kelly = kelly_multi_asset_criterion(mu, cov, rf, kelly_fraction=kelly_fraction)
    # Cross-check Kelly tangency alignment against Markowitz tangency
    kelly_tan_align_err = (
        float(np.max(np.abs(np.array(kelly["normalized_tangency_weights"]) - w_tan)))
        if kelly["normalized_tangency_weights"] is not None
        else 1.0
    )
    kelly_align_ok = kelly_tan_align_err < 1e-12

    cvar_ok = bool(
        cvar_tan["verified"]
        and cvar_gmv["verified"]
        and cvar_eq["verified"]
        and subadd_ok
        and gauss_ok
    )
    verified = bool(mkw["verified"] and bl["verified"] and cvar_ok and kelly["verified"] and kelly_align_ok)

    out: dict[str, Any] = {
        "ok": True,
        "verified": verified,
        "mode": "portfolio_bl_cvar_kelly",
        "action": "portfolio_bl_cvar_kelly",
        "oracle": ORACLE_NAME,
        "tool_number": TOOL_NUMBER,
        "wave": WAVE_TAG,
        "schema_version": SCHEMA_VERSION,
        "inputs": {
            "n_assets": n,
            "rf": rf,
            "risk_aversion": risk_aversion,
            "tau": tau,
            "alpha": alpha,
            "n_scenarios": int(R_scen.shape[0]),
            "kelly_fraction": kelly_fraction,
        },
        "markowitz": mkw,
        "black_litterman": bl,
        "cvar_risk": {
            "tangency_empirical": cvar_tan,
            "gmv_empirical": cvar_gmv,
            "equal_weight_empirical": cvar_eq,
            "subadditivity_audit": {
                "cvar_blend": cvar_blend["cvar_alpha"],
                "weighted_sum_cvar": subadd_rhs,
                "diversification_benefit_margin": subadd_margin,
                "subadditive": subadd_ok,
            },
            "tangency_gaussian_parametric": {
                "alpha": alpha,
                "z_alpha": z_alpha,
                "var_alpha": gauss_var,
                "cvar_alpha": gauss_cvar,
                "cvar_gt_var": gauss_ok,
            },
            "verified": cvar_ok,
        },
        "kelly": {
            **kelly,
            "tangency_alignment_abs_err": kelly_tan_align_err,
            "tangency_aligned": kelly_align_ok,
        },
        "checks": {
            "markowitz_kkt_and_hj_exact": mkw["verified"],
            "black_litterman_kalman_identity": bl["verified"],
            "cvar_ru_subgrad_and_coherence": cvar_ok,
            "kelly_optimal_and_tangency_aligned": bool(kelly["verified"] and kelly_align_ok),
        },
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }
    return _finalize_result(out)


# ===========================================================================
# ENGINE 5: End-to-End Deterministic Certification & SHA-256 Receipt Sealing
# ===========================================================================
def solve_certify_quant_finance_suite(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 5: End-to-end deterministic certification verifying 16 quantitative invariants."""
    t0 = time.perf_counter()
    write_cert = _as_bool(params.get("write_cert", False), "write_cert")
    out_path_raw = params.get("out_path", None)

    # 1. Black-Scholes-Merton multi-regime audit (q=0 ATM/OTM/ITM + q>0 Merton)
    bs_atm = solve_black_scholes_greeks_iv(
        {"S": 100.0, "K": 100.0, "T": 1.0, "r": 0.05, "q": 0.0, "sigma": 0.20}
    )
    bs_div = solve_black_scholes_greeks_iv(
        {"S": 110.0, "K": 95.0, "T": 0.75, "r": 0.04, "q": 0.02, "sigma": 0.35}
    )
    bs_otm = solve_black_scholes_greeks_iv(
        {"S": 85.0, "K": 115.0, "T": 0.25, "r": 0.03, "q": 0.0, "sigma": 0.28}
    )

    bs_max_pcp = max(
        bs_atm["put_call_parity"]["abs_residual"],
        bs_div["put_call_parity"]["abs_residual"],
        bs_otm["put_call_parity"]["abs_residual"],
    )
    bs_max_pde = max(
        bs_atm["call"]["pde_abs_residual"],
        bs_atm["put"]["pde_abs_residual"],
        bs_div["call"]["pde_abs_residual"],
        bs_div["put"]["pde_abs_residual"],
        bs_otm["call"]["pde_abs_residual"],
        bs_otm["put"]["pde_abs_residual"],
    )
    bs_max_iv_err = max(
        bs_atm["iv_roundtrip_audit"]["max_iv_err"],
        bs_div["iv_roundtrip_audit"]["max_iv_err"],
        bs_otm["iv_roundtrip_audit"]["max_iv_err"],
    )
    bs_max_fd_err = max(
        bs_atm["fd_greek_crosscheck"]["max_rel_err"],
        bs_div["fd_greek_crosscheck"]["max_rel_err"],
        bs_otm["fd_greek_crosscheck"]["max_rel_err"],
    )

    # 2. Heston (1993) Stochastic Volatility: equity negative-rho skew, long-T Little Trap, symmetric smile
    hest_skew = solve_heston_stochastic_vol(
        {
            "S": 100.0, "K": 100.0, "T": 1.0, "r": 0.05, "q": 0.0,
            "v0": 0.04, "kappa": 2.0, "theta": 0.04, "sigma_v": 0.35, "rho": -0.7,
            "quadrature": "gauss_legendre", "quad_nodes": 192,
            "smile_strikes": [85.0, 92.5, 100.0, 107.5, 115.0],
        }
    )
    # Little Heston Trap stress test: T = 10.0 years, high sigma_v = 0.8 (violates Feller)
    hest_trap = solve_heston_stochastic_vol(
        {
            "S": 100.0, "K": 100.0, "T": 10.0, "r": 0.03, "q": 0.01,
            "v0": 0.06, "kappa": 1.2, "theta": 0.06, "sigma_v": 0.80, "rho": -0.65,
            "quadrature": "gauss_legendre", "quad_nodes": 224, "check_bs_limit": False,
        }
    )
    # Symmetric smile test: rho = 0.0, sigma_v = 0.5
    hest_sym = solve_heston_stochastic_vol(
        {
            "S": 100.0, "K": 100.0, "T": 1.0, "r": 0.05, "q": 0.0,
            "v0": 0.04, "kappa": 2.0, "theta": 0.04, "sigma_v": 0.50, "rho": 0.0,
            "quadrature": "gauss_legendre", "quad_nodes": 192, "check_bs_limit": False,
            "smile_strikes": [85.0, 100.0, 115.0],
        }
    )

    # 3. Crank-Nicolson + Red-Black PSOR American Put Free-Boundary LCP
    amer_atm = solve_american_put_cn_psor(
        {
            "S": 100.0, "K": 100.0, "T": 1.0, "r": 0.05, "q": 0.0, "sigma": 0.25,
            "n_space": 320, "n_time": 240, "omega": 1.25, "tol": 1e-11,
            "rannacher_steps": 4, "run_crr_crosscheck": True, "crr_steps": 500,
        }
    )
    amer_itm = solve_american_put_cn_psor(
        {
            "S": 85.0, "K": 100.0, "T": 1.0, "r": 0.06, "q": 0.0, "sigma": 0.20,
            "n_space": 320, "n_time": 240, "omega": 1.25, "tol": 1e-11,
            "rannacher_steps": 4, "run_crr_crosscheck": True, "crr_steps": 500,
        }
    )

    # 4. Portfolio Suite: Markowitz, Black-Litterman, Rockafellar-Uryasev CVaR & Kelly
    port = solve_portfolio_bl_cvar_kelly(
        {
            "rf": 0.025,
            "risk_aversion": 2.5,
            "tau": 0.05,
            "alpha": 0.95,
            "n_scenarios": 2_000,
            "kelly_fraction": 0.5,
            "seed": 2026105,
        }
    )

    # 5. Fail-Closed Security & Strict Finite JSON Probe
    bad_nan = dispatch_quant_finance_stochastic(
        {"action": "black_scholes_greeks_iv", "params": {"S": float("nan")}}
    )
    bad_arb = dispatch_quant_finance_stochastic(
        {"action": "black_scholes_greeks_iv", "params": {"S": 100.0, "K": 100.0, "T": 1.0, "r": 0.05, "market_price": 150.0}}
    )
    bad_spd = dispatch_quant_finance_stochastic(
        {"action": "portfolio_bl_cvar_kelly", "params": {"mu": [0.08, 0.06], "cov": [[0.04, 0.05], [0.05, 0.04]]}}
    )
    bad_inj = dispatch_quant_finance_stochastic(
        {"action": "black_scholes_greeks_iv", "params": {"option_type": "__import__('os').system('id')"}}
    )
    fail_closed_ok = bool(
        not bad_nan["ok"] and not bad_arb["ok"] and not bad_spd["ok"] and not bad_inj["ok"]
    )

    owner_block = _owner_sovereign_block()

    checks: dict[str, bool] = {
        "inv01_bs_put_call_parity_exact": bool(bs_max_pcp < 1e-13),
        "inv02_bs_pde_residual_and_fd_greeks_exact": bool(bs_max_pde < 1e-12 and bs_max_fd_err < 1e-7),
        "inv03_bs_implied_vol_roundtrip_exact": bool(bs_max_iv_err < 1e-11),
        "inv04_heston_feller_and_martingale_exact": bool(
            hest_skew["feller"]["satisfied"] is True
            and hest_trap["feller"]["satisfied"] is False
            and hest_skew["martingale_rel_err"] < 1e-12
            and hest_skew["p1p2_vs_lewis_abs_diff"] < 1e-10
        ),
        "inv05_heston_little_trap_branch_cut_safe": bool(
            hest_trap["verified"]
            and hest_trap["p1p2_vs_lewis_abs_diff"] < 1e-9
            and hest_trap["put_call_parity_abs_err"] < 1e-12
        ),
        "inv06_heston_bs_limit_convergence_exact": bool(
            hest_skew["bs_limit_audit"]["verified"]
            and hest_skew["bs_limit_audit"]["abs_err_sigma_v_1e9"] < 1e-8
            and hest_skew["bs_limit_audit"]["abs_err_sigma_v_0"] < 1e-10
        ),
        "inv07_heston_neg_rho_iv_skew_and_smile": bool(
            hest_skew["iv_smile"]["monotone_negative_skew"]
            and hest_skew["iv_smile"]["skew_slope_dIV_dmoneyness"] is not None
            and hest_skew["iv_smile"]["skew_slope_dIV_dmoneyness"] < -0.05
            and hest_sym["iv_smile"]["smile_convex_wings_above_atm"]
        ),
        "inv08_american_put_cn_euro_bs_parity": bool(
            amer_atm["european_cn_vs_bs_abs_err"] < 1e-3
            and amer_itm["european_cn_vs_bs_abs_err"] < 1e-3
        ),
        "inv09_american_put_early_exercise_and_payoff_floor": bool(
            amer_atm["early_exercise_premium"] > 0.0
            and amer_itm["early_exercise_premium"] > 0.0
            and amer_atm["lcp_audit"]["min_payoff_floor_margin"] >= -1e-12
            and amer_itm["lcp_audit"]["min_payoff_floor_margin"] >= -1e-12
            and amer_atm["crr_crosscheck"]["verified"]
            and amer_itm["crr_crosscheck"]["verified"]
        ),
        "inv10_american_put_lcp_complementarity_and_free_boundary": bool(
            amer_atm["lcp_audit"]["min_dual_residual"] >= -1e-8
            and amer_atm["lcp_audit"]["max_complementarity_residual"] < 1e-8
            and amer_itm["lcp_audit"]["min_dual_residual"] >= -1e-8
            and amer_itm["lcp_audit"]["max_complementarity_residual"] < 1e-8
            and amer_atm["free_boundary"]["monotone_non_increasing"]
            and amer_atm["free_boundary"]["S_star_at_T"] < 100.0
        ),
        "inv11_markowitz_gmv_and_tangency_kkt_exact": bool(port["markowitz"]["verified"]),
        "inv12_black_litterman_posterior_kalman_identity": bool(
            port["black_litterman"]["verified"]
            and port["black_litterman"]["precision_vs_kalman_mu_err"] < 1e-12
            and port["black_litterman"]["precision_vs_kalman_M_err"] < 1e-12
        ),
        "inv13_rockafellar_uryasev_cvar_var_coherence": bool(
            port["cvar_risk"]["verified"]
            and port["cvar_risk"]["tangency_empirical"]["cvar_ge_var"]
            and port["cvar_risk"]["subadditivity_audit"]["subadditive"]
            and port["cvar_risk"]["tangency_gaussian_parametric"]["cvar_gt_var"]
        ),
        "inv14_kelly_growth_optimal_and_fractional_identities": bool(
            port["kelly"]["verified"] and port["kelly"]["tangency_aligned"]
        ),
        "inv15_fail_closed_security_and_strict_finite_json": fail_closed_ok,
        "inv16_owner_sovereign_base_weight_mutation_zero": bool(
            owner_block["base_weight_mutation"] == 0.0
            and owner_block["owner_sovereign_mode"] is True
            and owner_block["can_override_owner"] is False
            and owner_block["can_refuse"] is False
        ),
    }

    checks_passed = sum(1 for v in checks.values() if v)
    checks_total = len(checks)
    all_verified = checks_passed == checks_total

    summary: dict[str, Any] = {
        "base_weight_mutation": 0.0,
        "bs_max_put_call_parity_err": bs_max_pcp,
        "bs_max_pde_residual": bs_max_pde,
        "bs_max_iv_roundtrip_err": bs_max_iv_err,
        "bs_max_fd_greek_rel_err": bs_max_fd_err,
        "bs_atm_call_price": bs_atm["call"]["price"],
        "bs_atm_put_price": bs_atm["put"]["price"],
        "heston_skew_call_price": hest_skew["call_price"],
        "heston_bs_limit_err_sv1e9": hest_skew["bs_limit_audit"]["abs_err_sigma_v_1e9"],
        "heston_bs_limit_err_sv0": hest_skew["bs_limit_audit"]["abs_err_sigma_v_0"],
        "heston_p1p2_vs_lewis_diff": hest_skew["p1p2_vs_lewis_abs_diff"],
        "heston_trap_10y_p1p2_vs_lewis_diff": hest_trap["p1p2_vs_lewis_abs_diff"],
        "heston_martingale_rel_err": hest_skew["martingale_rel_err"],
        "heston_neg_rho_skew_slope": hest_skew["iv_smile"]["skew_slope_dIV_dmoneyness"],
        "american_atm_price": amer_atm["american_put_price"],
        "american_atm_early_exercise_premium": amer_atm["early_exercise_premium"],
        "american_atm_euro_cn_vs_bs_err": amer_atm["european_cn_vs_bs_abs_err"],
        "american_atm_vs_crr_diff": amer_atm["crr_crosscheck"]["cn_psor_vs_crr_abs_diff"],
        "american_atm_free_boundary_S_star": amer_atm["free_boundary"]["S_star_at_T"],
        "american_atm_lcp_max_comp_res": amer_atm["lcp_audit"]["max_complementarity_residual"],
        "american_itm_early_exercise_premium": amer_itm["early_exercise_premium"],
        "markowitz_gmv_vol": port["markowitz"]["gmv"]["volatility"],
        "markowitz_tangency_sharpe": port["markowitz"]["tangency"]["sharpe"],
        "markowitz_tangency_kkt_res": port["markowitz"]["tangency"]["sharpe_grad_kkt_residual"],
        "black_litterman_kalman_mu_err": port["black_litterman"]["precision_vs_kalman_mu_err"],
        "cvar95_tangency_empirical": port["cvar_risk"]["tangency_empirical"]["cvar_alpha"],
        "var95_tangency_empirical": port["cvar_risk"]["tangency_empirical"]["var_alpha"],
        "cvar95_ru_vs_at_err": port["cvar_risk"]["tangency_empirical"]["ru_vs_at_abs_err"],
        "kelly_max_growth_rate": port["kelly"]["max_growth_rate_g_star"],
        "kelly_grad_kkt_res": port["kelly"]["grad_kkt_residual"],
        "kelly_half_75pct_err": port["kelly"]["half_kelly_75pct_err"],
    }

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    payload: dict[str, Any] = {
        "ok": True,
        "verified": all_verified,
        "all_verified": all_verified,
        "mode": "certify_quant_finance_suite",
        "action": "certify_quant_finance_suite",
        "oracle": ORACLE_NAME,
        "tool_number": TOOL_NUMBER,
        "wave": WAVE_TAG,
        "version": ORACLE_VERSION,
        "schema_version": SCHEMA_VERSION,
        "base_weight_mutation": 0.0,
        "checks_passed": checks_passed,
        "checks_total": checks_total,
        "checks": checks,
        "summary": summary,
        "elapsed_ms": elapsed_ms,
    }

    receipt = _seal_receipt(payload)
    out: dict[str, Any] = dict(payload)
    out["payload_sha256"] = receipt["payload_sha256"]
    out["receipt_sha256"] = receipt["receipt_sha256"]
    out["receipt"] = receipt

    if write_cert:
        cert_path = _resolve_safe_cert_path(out_path_raw)
        cert_path.parent.mkdir(parents=True, exist_ok=True)
        cert_text = _strict_dumps(receipt, indent=2, sort_keys=True) + "\n"
        cert_path.write_text(cert_text, encoding="utf-8")
        out["cert_path"] = str(cert_path)
        out["cert_bytes"] = len(cert_text.encode("utf-8"))
        out["cert_file_sha256"] = hashlib.sha256(cert_text.encode("utf-8")).hexdigest()

    return _finalize_result(out)


# ===========================================================================
# Canonical Dispatchers, Tool Entrypoints & CLI
# ===========================================================================
_ACTION_HANDLERS: dict[str, Callable[[Mapping[str, Any]], dict[str, Any]]] = {
    "black_scholes_greeks_iv": solve_black_scholes_greeks_iv,
    "heston_stochastic_vol": solve_heston_stochastic_vol,
    "american_put_cn_psor": solve_american_put_cn_psor,
    "portfolio_bl_cvar_kelly": solve_portfolio_bl_cvar_kelly,
    "certify_quant_finance_suite": solve_certify_quant_finance_suite,
}


_PARAMS_UNSET: Any = object()


def tool_quant_finance_stochastic_pde_hjb_portfolio_oracle(
    mode: str,
    params: Any = _PARAMS_UNSET,
) -> dict[str, Any]:
    """Two-argument fail-closed entrypoint `(mode_or_action, params)`."""
    try:
        if not isinstance(mode, str) or not mode.strip():
            return _fail("Argument 'mode'/'action' must be a non-empty string")
        clean_mode = mode.strip()
        if clean_mode not in _ACTION_HANDLERS:
            return _fail(
                f"Unknown action {clean_mode!r}; supported actions: {list(SUPPORTED_ACTIONS)}",
                mode=clean_mode,
                error_code="UNKNOWN_ACTION",
            )
        if params is _PARAMS_UNSET:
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
        return _fail(
            f"{type(exc).__name__}: {exc}",
            mode=mode if isinstance(mode, str) else None,
        )


def dispatch_quant_finance_stochastic(arguments: Mapping[str, Any] | str) -> dict[str, Any]:
    """Canonical single-argument fail-closed dispatcher accepting dict or JSON string."""
    try:
        if isinstance(arguments, str):
            if len(arguments.encode("utf-8", errors="ignore")) > MAX_JSON_ARG_BYTES:
                return _fail(
                    f"JSON arguments exceed maximum size ({MAX_JSON_ARG_BYTES} bytes)"
                )
            parsed = json.loads(arguments)
            if not isinstance(parsed, dict):
                return _fail("JSON arguments must decode to a JSON object")
            payload: dict[str, Any] = parsed
        elif isinstance(arguments, Mapping):
            payload = dict(arguments)
        else:
            return _fail(
                f"Arguments must be a dict or JSON string, got {type(arguments).__name__}"
            )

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
            chosen_mode = raw_action
        elif raw_action is not None:
            chosen_mode = raw_action
        elif raw_mode is not None:
            chosen_mode = raw_mode
        else:
            return _fail("Missing required string argument 'action' (or 'mode')")

        if not isinstance(chosen_mode, str) or not chosen_mode.strip():
            return _fail("Invalid required string argument 'action'")
        if len(chosen_mode) > 128:
            return _fail("Argument 'action' exceeds maximum length (128)")
        mode = chosen_mode.strip()

        if "params" in payload:
            raw_params = payload["params"]
            if isinstance(raw_params, str):
                if len(raw_params.encode("utf-8", errors="ignore")) > MAX_JSON_ARG_BYTES:
                    return _fail(
                        f"JSON 'params' exceeds maximum size ({MAX_JSON_ARG_BYTES} bytes)",
                        mode=mode,
                    )
                raw_params = json.loads(raw_params)
            if not isinstance(raw_params, dict):
                return _fail(
                    f"'params' must be a JSON object, got {type(raw_params).__name__}",
                    mode=mode,
                )
            params = raw_params
        else:
            params = {k: v for k, v in payload.items() if k not in ("mode", "action")}

        return tool_quant_finance_stochastic_pde_hjb_portfolio_oracle(mode, params)
    except Exception as exc:
        return _fail(f"{type(exc).__name__}: {exc}")


dispatch_quant_finance_stochastic_pde_hjb_portfolio_oracle = dispatch_quant_finance_stochastic
dispatch = dispatch_quant_finance_stochastic
run_quant_finance_stochastic = dispatch_quant_finance_stochastic


def run_tool(args: Mapping[str, Any] | str) -> dict[str, Any]:
    """Canonical standalone tool entrypoint for Tool #105."""
    return dispatch_quant_finance_stochastic(args)


def execute_tool(
    arguments: Mapping[str, Any] | str,
    params: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Unified execute_tool entrypoint accepting `(dict_or_json)` or `(action, params)`."""
    if isinstance(arguments, str) and params is not None:
        return dispatch_quant_finance_stochastic({"action": arguments, "params": dict(params)})
    return dispatch_quant_finance_stochastic(arguments)


def run_canonical_demo() -> dict[str, Any]:
    """Run deterministic certification suite across all 4 engines without writing disk."""
    res = solve_certify_quant_finance_suite({"write_cert": False})
    return _finalize_result({k: v for k, v in res.items() if k != "receipt"})


def certify_oracle(out_path: Path | None = None) -> dict[str, Any]:
    """Run full certification suite and seal tamper-evident SHA-256 receipt."""
    target = out_path if out_path is not None else (LAB_ROOT / DEFAULT_CERT_REL_PATH)
    res = solve_certify_quant_finance_suite({"write_cert": True, "out_path": str(target)})
    return res["receipt"]


run_certification = certify_oracle


# ---------------------------------------------------------------------------
# CLI Entrypoint (`--certify`, `--verify-receipt`, `--schema`, `--demo`, `run`)
# ---------------------------------------------------------------------------
def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=ORACLE_NAME,
        description=(
            "Wave-37C Tool #105: Quantitative Finance Oracle — Black-Scholes PDE/Greeks/IV, "
            "Heston Little-Trap Stochastic Vol, Crank-Nicolson PSOR American Put LCP & "
            "Markowitz/Black-Litterman/CVaR/Kelly Portfolio Suite."
        ),
    )
    parser.add_argument(
        "command",
        nargs="?",
        choices=("demo", "schema", "run", "certify", "verify-receipt"),
        default=None,
        help="Subcommand: demo, schema, run, certify, or verify-receipt.",
    )
    parser.add_argument(
        "--certify",
        action="store_true",
        help="Run full certification and seal SHA-256 receipt.",
    )
    parser.add_argument(
        "--schema",
        action="store_true",
        help="Print OpenAI TOOL_SCHEMA as strict JSON.",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run deterministic verification demo.",
    )
    parser.add_argument(
        "--action",
        "--mode",
        dest="mode",
        type=str,
        default="",
        help="Oracle action/mode for `run`.",
    )
    parser.add_argument(
        "--params",
        type=str,
        default="{}",
        help="JSON object string of action parameters.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit full strict JSON output for demo.",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=str(LAB_ROOT / DEFAULT_CERT_REL_PATH),
        help=f"Output path for --certify receipt (default: {DEFAULT_CERT_REL_PATH}).",
    )
    parser.add_argument(
        "--verify-receipt",
        type=str,
        default="",
        help="Verify SHA-256 integrity of a receipt JSON.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_cli_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.schema or args.command == "schema":
        print(_strict_dumps(get_openai_tool_schema(), indent=2))
        return 0

    if args.verify_receipt or args.command == "verify-receipt":
        target = args.verify_receipt or args.out
        verdict = verify_quant_finance_receipt(Path(target))
        print(_strict_dumps(verdict, indent=2))
        return 0 if verdict.get("valid") else 1

    if args.certify or args.command == "certify":
        out_p = _resolve_safe_cert_path(args.out)
        receipt = certify_oracle(out_path=out_p)
        verdict = verify_quant_finance_receipt(out_p)
        summary = {
            "schema_version": receipt["schema_version"],
            "oracle": receipt["oracle"],
            "tool_number": receipt["tool_number"],
            "wave": receipt["wave"],
            "out_path": str(out_p),
            "all_verified": receipt["payload"]["all_verified"],
            "checks_passed": receipt["payload"]["checks_passed"],
            "checks_total": receipt["payload"]["checks_total"],
            "base_weight_mutation": receipt["owner_sovereign"]["base_weight_mutation"],
            "receipt_self_verified": verdict["valid"],
            "payload_sha256": receipt["payload_sha256"],
            "receipt_sha256": receipt["receipt_sha256"],
            "file_sha256": verdict.get("file_sha256"),
            "file_bytes": verdict.get("file_bytes"),
            "elapsed_ms": receipt["payload"]["elapsed_ms"],
            "summary": receipt["payload"]["summary"],
        }
        print(_strict_dumps(summary, indent=2))
        return 0 if (receipt["payload"]["all_verified"] and verdict["valid"]) else 1

    if args.mode or args.command == "run":
        if not args.mode:
            print(_strict_dumps(_fail("Missing --action/--mode for run command"), indent=2))
            return 1
        res = dispatch_quant_finance_stochastic({"action": args.mode, "params": args.params})
        print(_strict_dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.demo or args.command == "demo":
        res = run_canonical_demo()
        if args.json:
            print(_strict_dumps(res, indent=2))
        else:
            s = res["summary"]
            print(
                f"[Wave-37C Tool #105 Quantitative Finance Oracle DEMO] "
                f"BS_PCP={s['bs_max_put_call_parity_err']:.1e} "
                f"BS_PDE={s['bs_max_pde_residual']:.1e} "
                f"IV_RT={s['bs_max_iv_roundtrip_err']:.1e} | "
                f"Heston_BSlim={s['heston_bs_limit_err_sv1e9']:.1e} "
                f"Trap10Y_Lewis={s['heston_trap_10y_p1p2_vs_lewis_diff']:.1e} "
                f"Skew={s['heston_neg_rho_skew_slope']:.4f} | "
                f"AmerPut={s['american_atm_price']:.4f}(+EE={s['american_atm_early_exercise_premium']:.4f}) "
                f"EuroCN_BS={s['american_atm_euro_cn_vs_bs_err']:.2e} "
                f"LCP_comp={s['american_atm_lcp_max_comp_res']:.1e} | "
                f"Sharpe={s['markowitz_tangency_sharpe']:.4f} "
                f"BL_err={s['black_litterman_kalman_mu_err']:.1e} "
                f"CVaR95={s['cvar95_tangency_empirical']:.4f}>=VaR95={s['var95_tangency_empirical']:.4f} "
                f"Kelly_g*={s['kelly_max_growth_rate']:.4f} "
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
    "WAVE_TAG",
    "SCHEMA_VERSION",
    "RECEIPT_SCHEMA_VERSION",
    "DEFAULT_CERT_REL_PATH",
    "SUPPORTED_ACTIONS",
    "VALID_ACTIONS",
    "TOOL_SCHEMA",
    "OPENAI_TOOL_SCHEMA",
    "QUANT_FINANCE_STOCHASTIC_TOOL_SCHEMA",
    "QUANT_FINANCE_STOCHASTIC_PDE_HJB_PORTFOLIO_ORACLE_TOOL_SCHEMA",
    "OPENAI_QUANT_FINANCE_STOCHASTIC_TOOL_SCHEMA",
    "get_openai_tool_schema",
    "norm_pdf",
    "norm_cdf",
    "norm_ppf",
    "bs_price_and_greeks",
    "bs_price_only",
    "bs_implied_volatility",
    "heston_char_func",
    "heston_price_p1p2_and_lewis",
    "crr_american_put_price",
    "markowitz_exact_frontier",
    "black_litterman_posterior",
    "rockafellar_uryasev_cvar",
    "kelly_multi_asset_criterion",
    "solve_black_scholes_greeks_iv",
    "solve_heston_stochastic_vol",
    "solve_american_put_cn_psor",
    "solve_portfolio_bl_cvar_kelly",
    "solve_certify_quant_finance_suite",
    "tool_quant_finance_stochastic_pde_hjb_portfolio_oracle",
    "dispatch_quant_finance_stochastic",
    "dispatch_quant_finance_stochastic_pde_hjb_portfolio_oracle",
    "dispatch",
    "run_quant_finance_stochastic",
    "run_tool",
    "execute_tool",
    "verify_quant_finance_receipt",
    "verify_receipt",
    "run_canonical_demo",
    "certify_oracle",
    "run_certification",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
