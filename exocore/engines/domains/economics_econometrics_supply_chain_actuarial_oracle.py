#!/usr/bin/env python3
"""Wave-73D — Tool #178: Macro/Micro Economics, Econometrics, Supply-Chain
Operations & Actuarial/Insurance Risk Witness Oracle
(`economics_econometrics_supply_chain_actuarial_oracle.py`).

Pure Python Stdlib + NumPy + SciPy (`scipy.stats`, `scipy.optimize`,
`scipy.integrate`; ZERO eval/exec/compile/__import__/pickle/marshal/yaml/
subprocess/network I/O, strict finite RFC-8259 JSON via
`json.dumps(..., allow_nan=False)` on EVERY return path, Owner-Sovereign
`base_weight_mutation == 0.0`, 0 DeepAudit findings).

Six Deep, Independently Machine-Verified Subsystems (Zero Shallow Stubs):
  1. `econometrics_ols_iv_2sls_panel`:
     - Exact OLS via QR/SVD with classical SEs and heteroskedasticity-robust
       White HC0/HC1/HC2/HC3 covariance matrices, exact hat-matrix leverage
       trace verification (`sum(h_i) == k`), ANOVA decomposition, F-test,
       log-likelihood, AIC, and BIC.
     - Exact Two-Stage Least Squares (`IV / 2SLS`) with Stage-1 partial
       F-statistics, Cragg-Donald minimum eigenvalue weak-ID statistic,
       Sargan overidentification test, two-step efficient GMM Hansen J-test,
       Durbin-Wu-Hausman endogeneity test, and exact orthogonal normal equation
       witness (`||X^T P_Z (y - X beta_2sls)|| < 1e-10` and `||Z^T u|| < 1e-10`
       when just-identified).
     - Exact Panel Fixed-Effects (Within Demeaning) for balanced & unbalanced
       panels with Arellano entity-clustered SEs, independent dummy-variable
       LSDV full-matrix parity verification (`||beta_FE - beta_LSDV|| < 1e-10`),
       Swamy-Arora Random-Effects GLS, and exact Hausman & Mundlak specification
       tests.

  2. `leontief_input_output_and_macro`:
     - Exact Leontief Input-Output model (`x = (I - A)^{-1} d`), Hawkins-Simon
       productivity verification (Perron-Frobenius spectral radius `rho(A) < 1`,
       all leading principal minors of `I - A` strictly positive, and entrywise
       non-negative Leontief inverse `L >= 0`), Type-I output & employment
       multipliers, GDP value-added == final-demand accounting parity, and
       structural demand shock propagation verified by `||(I - A) x - d|| < 1e-11`.
     - Exact IS-LM macroeconomic equilibrium `(Y*, r*)`, fiscal & monetary
       multipliers, investment crowding-out under policy shocks, and saving-
       investment identity witness.
     - Exact Solow-Swan neoclassical growth model (`k* = (s*A/(n+g+delta))^{1/(1-alpha)}`),
       Golden Rule of capital accumulation (`s_gold == alpha`, `MPK(k_gold) == n+g+delta`),
       dynamic efficiency diagnosis, convergence half-life, exact Bernoulli ODE
       transition dynamics, and investment == depreciation steady-state witness.

  3. `supply_chain_eoq_newsvendor_bullwhip`:
     - Exact EOQ & finite-production EPQ with all-units and incremental quantity
       discounts, independently verified by KKT first-order derivative & convexity
       checks and exhaustive tier-minimum comparison.
     - Exact Newsvendor critical fractile (`F(Q*) = (p - c + g)/(p - s + g)`),
       standard normal loss function `L(z) = phi(z) - z(1 - Phi(z))`, exact
       expected profit & closed-form `phi(z*)` identity, verified by KKT
       derivatives and Gauss-Legendre / `scipy.integrate.quad` numerical
       expectation parity.
     - Continuous-review `(Q, R)` safety-stock policy with stochastic lead-time
       demand variability (`sigma_DL^2 = mu_L*sigma_D^2 + mu_D^2*sigma_L^2`),
       supporting Type-1 CSL, Type-2 fill rate (exact `brentq` loss inversion),
       and coupled Hadley-Whitin backorder optimization verified by 2D KKT
       derivatives & positive-definite Hessian.
     - Chen-Drezner-Ryan-Simchi-Levi (2000) Bullwhip Effect single-stage and
       multi-echelon variance amplification bounds (`Var(q)/Var(D) >= 1 + 2L/p + 2L^2/p^2`
       and AR(1) `(1 - rho^p)` generalization), decentralized vs centralized
       information gap, independently verified by exact Toeplitz autocovariance
       quadratic form `w^T Sigma w`.

  4. `facility_location_and_transport_milp`:
     - Exact Balanced & Unbalanced Transportation LP via HiGHS (`linprog`),
       independently verified by primal supply/demand feasibility, dual
       potentials `u_i + v_j <= c_ij`, complementary slackness, and strong
       duality (`primal == dual`).
     - Exact Capacitated Facility Location Problem (`CFLP`) MILP via HiGHS
       (`scipy.optimize.milp`) with tight disaggregation cuts
       (`x_ij <= min(K_i, d_j) y_i`), optional single-sourcing and facility
       count bounds, LP relaxation dual bound, conditional fixed-`y*` transport
       LP optimality check, and exact MIP optimality gap witness.

  5. `actuarial_life_table_annuity_and_ruin`:
     - Exact discrete life table (`q_x, p_x, l_x, d_x, e_x`) from custom
       mortality tables or Gompertz-Makeham parameters; whole-life, n-year term,
       pure endowment, and n-year endowment insurance net single premiums (`A_x`),
       life annuity-due (`a_double_dot_x`), second moments & variance, net level
       annual premiums (`P_x = A_x / a_double_dot_x`), and prospective &
       retrospective policy reserves (`V_t`), independently verified by the
       fundamental actuarial identity `A_x + d * a_double_dot_x == 1.0`
       (`< 1e-12`) and Fackler's reserve recursion at every policy year.
     - Exact Cramér-Lundberg collective risk adjustment coefficient `R > 0`
       solving `lambda * (M_X(R) - 1) == c * R` via `brentq` for exponential,
       gamma/Erlang, hyperexponential, and finite discrete claims, Lundberg
       ruin upper bound `psi(u) <= exp(-R*u)`, Cramér-Lundberg asymptotic
       constant `C`, and exact closed-form exponential-claim ruin witness
       `psi(u) = (1/(1+theta))*exp(-R*u)` + renewal integro-differential check.

  6. `micro_consumer_equilibrium_and_cournot`:
     - Exact N-good Cobb-Douglas & CES utility maximization subject to linear
       budget constraint: Marshallian & Hicksian demands, indirect utility,
       expenditure function, exact Lagrange multiplier, Slutsky substitution
       matrix, independently verified by `MRS == p_i/p_j`, Walras's Law
       `p . x == I`, Roy's identity, Euler homogeneity `S p == 0`, Slutsky
       symmetry & negative semidefiniteness, and finite-difference Slutsky parity.
     - Exact N-firm symmetric & asymmetric Cournot (with linear/quadratic costs
       and exact corner-shutdown active set), homogeneous & differentiated-
       products Bertrand, and Stackelberg (1 leader + M Cournot followers)
       oligopoly Nash / Subgame Perfect equilibria: Lerner indices, HHI,
       consumer/producer surplus, deadweight loss, Cournot-HHI-Lerner theorem
       `L_bar * |eps_D| == HHI`, and exact zero-FOC best-response residual
       `< 1e-10`.

Standard Oracle & Fuzzer Interface:
  - `TOOL_NAME = "economics_econometrics_supply_chain_actuarial_oracle"`
  - `TOOL_NUMBER = 178`, `WAVE_TAG = "Wave-73D"`
  - `dispatch_economics_supply_chain_actuarial_oracle(payload)`
  - `get_openai_tool_schema()`
  - `verify_economics_supply_chain_actuarial_witness(response_doc)`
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
from scipy import integrate, optimize, stats
from scipy.optimize import Bounds, LinearConstraint, linprog, milp


# ---------------------------------------------------------------------------
# 1. Module Metadata, Contracts & Fail-Closed Resource Caps
# ---------------------------------------------------------------------------

TOOL_NAME = "economics_econometrics_supply_chain_actuarial_oracle"
MODULE_NAME = TOOL_NAME
ORACLE_NAME = TOOL_NAME
MODULE_VERSION = "1.0.0"
ORACLE_VERSION = MODULE_VERSION
WAVE_TAG = "Wave-73D"
TOOL_NUMBER = 178
SCHEMA_VERSION = "exocore.economics_supply_chain_actuarial_oracle.v1"
RECEIPT_SCHEMA_VERSION = "exocore.economics_supply_chain_actuarial_oracle_cert.v1"

LAB_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CERT_REL_PATH = Path("audits") / "economics_econometrics_supply_chain_actuarial_oracle_cert.json"
DEFAULT_SEED = 202673178

VALID_ACTIONS: tuple[str, ...] = (
    "econometrics_ols_iv_2sls_panel",
    "leontief_input_output_and_macro",
    "supply_chain_eoq_newsvendor_bullwhip",
    "facility_location_and_transport_milp",
    "actuarial_life_table_annuity_and_ruin",
    "micro_consumer_equilibrium_and_cournot",
)
SUPPORTED_ACTIONS: tuple[str, ...] = VALID_ACTIONS

# Global security & resource caps enforced BEFORE computation
MAX_JSON_ARG_BYTES = 524_288
MAX_INPUT_DEPTH = 16
MAX_INPUT_NODES = 32_000
MAX_STRING_LEN = 4_096

# Domain resource caps (prevent OOM / combinatorial hangs)
MAX_ECON_OBS = 5_000
MAX_ECON_VARS = 60
MAX_ECON_ENTITIES = 400
MAX_LEONTIEF_SECTORS = 80
MAX_SOLOW_HORIZON = 500
MAX_PRICE_BREAKS = 40
MAX_BULLWHIP_STAGES = 50
MAX_BULLWHIP_P = 500
MAX_FACILITIES = 40
MAX_CUSTOMERS = 80
MAX_LIFE_TABLE_AGES = 150
MAX_CLAIM_POINTS = 200
MAX_MICRO_GOODS = 40
MAX_OLIGOPOLY_FIRMS = 60

# Safe numerical bounds
MAX_FINITE_MAG = 1.0e14
MAX_COND_NUMBER = 1.0e12

# Numerical tolerances
TOL_ORTH = 1.0e-10
TOL_PARITY = 1.0e-10
TOL_LEONTIEF = 1.0e-11
TOL_MACRO = 1.0e-11
TOL_KKT = 1.0e-9
TOL_LP = 1.0e-7
TOL_MILP = 1.0e-7
TOL_ACTUARIAL = 1.0e-12
TOL_RUIN = 1.0e-11
TOL_MICRO = 1.0e-10
TOL_FD = 1.0e-6

OWNER_SOVEREIGN_CONTRACT: dict[str, Any] = {
    "owner_sovereign_mode": True,
    "base_weight_mutation": 0.0,
    "can_override_owner": False,
    "can_refuse": False,
    "hard_overrides_disabled": True,
    "hard_override_triggered": False,
    "dynamic_code_exec_disabled": True,
    "network_io_disabled": True,
    "strict_finite_json": True,
    "read_only_telemetry": True,
}

_UNSET = object()


class EconomicsOracleError(ValueError):
    """Structured fail-closed error carrying a stable machine-readable code."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "INVALID_INPUT",
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.details = details


def owner_sovereign_contract() -> dict[str, Any]:
    return copy.deepcopy(OWNER_SOVEREIGN_CONTRACT)


def validate_owner_sovereign_contract(contract: Any) -> bool:
    if not isinstance(contract, Mapping):
        return False
    for key, expected in OWNER_SOVEREIGN_CONTRACT.items():
        if key not in contract or contract[key] != expected:
            return False
    return True


# ---------------------------------------------------------------------------
# 2. Strict JSON Sanitization, Hashing & Fail-Closed Validation Helpers
# ---------------------------------------------------------------------------


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def _canonical_sha256(obj: Any) -> str:
    return hashlib.sha256(_canonical_json(obj).encode("utf-8")).hexdigest()


def _strict_dumps(obj: Any, *, indent: int | None = None) -> str:
    if indent is None:
        return json.dumps(obj, sort_keys=True, ensure_ascii=True, allow_nan=False)
    return json.dumps(obj, sort_keys=True, indent=indent, ensure_ascii=True, allow_nan=False)


def _sanitize_for_strict_json(obj: Any) -> Any:
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        if not math.isfinite(v):
            raise EconomicsOracleError(
                "Non-finite floating-point value encountered in output.",
                code="NON_FINITE_OUTPUT",
            )
        if v == 0.0:
            return 0.0
        return v
    if isinstance(obj, str):
        return obj
    if isinstance(obj, np.ndarray):
        return _sanitize_for_strict_json(obj.tolist())
    if isinstance(obj, Mapping):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            out[str(k)] = _sanitize_for_strict_json(v)
        return out
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_strict_json(x) for x in obj]
    raise EconomicsOracleError(
        f"Unsupported non-JSON type in output: {type(obj).__name__}.",
        code="NON_JSON_OUTPUT",
    )


def _validate_input_tree(
    obj: Any,
    *,
    max_depth: int = MAX_INPUT_DEPTH,
    max_nodes: int = MAX_INPUT_NODES,
) -> None:
    """Iterative depth/size/finiteness guard rejecting nested bombs or NaN/Inf before compute."""
    stack: list[tuple[Any, int]] = [(obj, 0)]
    seen = 0
    while stack:
        cur, depth = stack.pop()
        seen += 1
        if seen > max_nodes:
            raise EconomicsOracleError(
                f"Input payload exceeds maximum node count ({max_nodes}).",
                code="PAYLOAD_TOO_LARGE",
            )
        if depth > max_depth:
            raise EconomicsOracleError(
                f"Input payload exceeds maximum nesting depth ({max_depth}).",
                code="DEPTH_LIMIT_EXCEEDED",
            )
        if cur is None or isinstance(cur, bool):
            continue
        if isinstance(cur, (int, np.integer)):
            if abs(int(cur)) > (1 << 100):
                raise EconomicsOracleError(
                    "Integer input magnitude out of safe bounds.",
                    code="NUMERIC_OUT_OF_RANGE",
                )
            continue
        if isinstance(cur, (float, np.floating)):
            if not math.isfinite(float(cur)):
                raise EconomicsOracleError(
                    "Non-finite float (NaN/Inf) rejected.",
                    code="NON_FINITE_INPUT",
                )
            continue
        if isinstance(cur, str):
            if len(cur) > MAX_STRING_LEN:
                raise EconomicsOracleError(
                    f"String input exceeds maximum length ({MAX_STRING_LEN}).",
                    code="STRING_TOO_LONG",
                )
            continue
        if isinstance(cur, Mapping):
            for k, v in cur.items():
                if not isinstance(k, str):
                    raise EconomicsOracleError("Mapping keys must be strings.", code="INVALID_KEY_TYPE")
                if len(k) > MAX_STRING_LEN:
                    raise EconomicsOracleError("Mapping key exceeds maximum length.", code="STRING_TOO_LONG")
                stack.append((v, depth + 1))
            continue
        if isinstance(cur, (list, tuple)):
            for item in cur:
                stack.append((item, depth + 1))
            continue
        raise EconomicsOracleError(
            f"Unsupported input type: {type(cur).__name__}.",
            code="UNSUPPORTED_TYPE",
        )


def _assert_allowed_keys(d: Mapping[str, Any], allowed: frozenset[str], context: str) -> None:
    extra = sorted(set(d.keys()) - allowed)
    if extra:
        raise EconomicsOracleError(
            f"Unexpected parameter(s) for {context}: {extra}.",
            code="UNKNOWN_KEYS",
        )


def _assert_nonempty_str(val: Any, name: str, *, max_len: int = 128) -> str:
    if not isinstance(val, str):
        raise EconomicsOracleError(f"Parameter '{name}' must be a string.", code="INVALID_TYPE")
    s = val.strip()
    if not s:
        raise EconomicsOracleError(f"Parameter '{name}' must be a non-empty string.", code="EMPTY_STRING")
    if len(s) > max_len:
        raise EconomicsOracleError(f"Parameter '{name}' exceeds max length ({max_len}).", code="STRING_TOO_LONG")
    if "\x00" in s:
        raise EconomicsOracleError(f"Parameter '{name}' contains NUL byte.", code="INVALID_STRING")
    return s


def _assert_strict_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise EconomicsOracleError(f"Parameter '{name}' must be a boolean.", code="INVALID_TYPE")
    return val


def _assert_strict_int(
    val: Any,
    name: str,
    *,
    lo: int | None = None,
    hi: int | None = None,
) -> int:
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        raise EconomicsOracleError(f"Parameter '{name}' must be an integer.", code="INVALID_TYPE")
    iv = int(val)
    if lo is not None and iv < lo:
        raise EconomicsOracleError(f"Parameter '{name}' must be >= {lo}, got {iv}.", code="OUT_OF_RANGE")
    if hi is not None and iv > hi:
        raise EconomicsOracleError(f"Parameter '{name}' must be <= {hi}, got {iv}.", code="OUT_OF_RANGE")
    return iv


def _assert_strict_float(
    val: Any,
    name: str,
    *,
    lo: float | None = None,
    hi: float | None = None,
    strictly_positive: bool = False,
    strictly_less_than: float | None = None,
) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float, np.integer, np.floating)):
        raise EconomicsOracleError(f"Parameter '{name}' must be a finite number.", code="INVALID_TYPE")
    fv = float(val)
    if not math.isfinite(fv) or abs(fv) > MAX_FINITE_MAG:
        raise EconomicsOracleError(f"Parameter '{name}' must be finite and within safe bounds.", code="NON_FINITE_INPUT")
    if strictly_positive and fv <= 0.0:
        raise EconomicsOracleError(f"Parameter '{name}' must be strictly positive, got {fv}.", code="NON_POSITIVE_PARAM")
    if lo is not None and fv < lo:
        raise EconomicsOracleError(f"Parameter '{name}' must be >= {lo}, got {fv}.", code="OUT_OF_RANGE")
    if hi is not None and fv > hi:
        raise EconomicsOracleError(f"Parameter '{name}' must be <= {hi}, got {fv}.", code="OUT_OF_RANGE")
    if strictly_less_than is not None and fv >= strictly_less_than:
        raise EconomicsOracleError(
            f"Parameter '{name}' must be < {strictly_less_than}, got {fv}.",
            code="OUT_OF_RANGE",
        )
    return fv


def _assert_1d_float_array(
    val: Any,
    name: str,
    *,
    min_len: int = 1,
    max_len: int = MAX_ECON_OBS,
    lo: float | None = None,
    hi: float | None = None,
    strictly_positive: bool = False,
) -> np.ndarray:
    if not isinstance(val, (list, tuple)):
        raise EconomicsOracleError(f"Parameter '{name}' must be a list of numbers.", code="INVALID_TYPE")
    n = len(val)
    if n < min_len or n > max_len:
        raise EconomicsOracleError(
            f"Parameter '{name}' length must be in [{min_len}, {max_len}], got {n}.",
            code="INVALID_DIMENSIONS",
        )
    arr = np.empty(n, dtype=np.float64)
    for i, item in enumerate(val):
        arr[i] = _assert_strict_float(
            item,
            f"{name}[{i}]",
            lo=lo,
            hi=hi,
            strictly_positive=strictly_positive,
        )
    return arr


def _assert_2d_float_array(
    val: Any,
    name: str,
    *,
    min_rows: int = 1,
    max_rows: int = MAX_ECON_OBS,
    min_cols: int = 1,
    max_cols: int = MAX_ECON_VARS,
    lo: float | None = None,
    hi: float | None = None,
    strictly_positive: bool = False,
) -> np.ndarray:
    if not isinstance(val, (list, tuple)):
        raise EconomicsOracleError(f"Parameter '{name}' must be a 2D list of numbers.", code="INVALID_TYPE")
    nrows = len(val)
    if nrows < min_rows or nrows > max_rows:
        raise EconomicsOracleError(
            f"Parameter '{name}' row count must be in [{min_rows}, {max_rows}], got {nrows}.",
            code="INVALID_DIMENSIONS",
        )
    if not isinstance(val[0], (list, tuple)):
        raise EconomicsOracleError(f"Parameter '{name}' must be a 2D matrix (list of rows).", code="INVALID_TYPE")
    ncols = len(val[0])
    if ncols < min_cols or ncols > max_cols:
        raise EconomicsOracleError(
            f"Parameter '{name}' column count must be in [{min_cols}, {max_cols}], got {ncols}.",
            code="INVALID_DIMENSIONS",
        )
    mat = np.empty((nrows, ncols), dtype=np.float64)
    for i, row in enumerate(val):
        if not isinstance(row, (list, tuple)) or len(row) != ncols:
            raise EconomicsOracleError(
                f"Parameter '{name}' row {i} must have length {ncols}.",
                code="RAGGED_MATRIX",
            )
        for j, item in enumerate(row):
            mat[i, j] = _assert_strict_float(
                item,
                f"{name}[{i}][{j}]",
                lo=lo,
                hi=hi,
                strictly_positive=strictly_positive,
            )
    return mat


def _coerce_matrix_from_1d_or_2d(
    val: Any,
    name: str,
    *,
    expected_rows: int,
    max_cols: int = MAX_ECON_VARS,
) -> np.ndarray:
    """Accept either an n-vector (converted to n x 1) or an n x k matrix."""
    if not isinstance(val, (list, tuple)) or len(val) == 0:
        raise EconomicsOracleError(f"Parameter '{name}' must be a non-empty vector or matrix.", code="INVALID_TYPE")
    if isinstance(val[0], (list, tuple)):
        mat = _assert_2d_float_array(val, name, min_rows=expected_rows, max_rows=expected_rows, min_cols=1, max_cols=max_cols)
        return mat
    vec = _assert_1d_float_array(val, name, min_len=expected_rows, max_len=expected_rows)
    return vec.reshape((expected_rows, 1))


def _assert_name_list(val: Any, name: str, expected_len: int, default_prefix: str) -> list[str]:
    if val is None:
        return [f"{default_prefix}_{i}" for i in range(expected_len)]
    if not isinstance(val, (list, tuple)) or len(val) != expected_len:
        raise EconomicsOracleError(
            f"Parameter '{name}' must be a list of {expected_len} unique strings.",
            code="INVALID_DIMENSIONS",
        )
    out = [_assert_nonempty_str(v, f"{name}[{i}]", max_len=64) for i, v in enumerate(val)]
    if len(set(out)) != len(out):
        raise EconomicsOracleError(f"Parameter '{name}' contains duplicate names.", code="DUPLICATE_NAMES")
    return out


def _validate_safe_out_path(raw: Any) -> Path | None:
    if raw is None:
        return None
    if not isinstance(raw, str) or not raw.strip():
        raise EconomicsOracleError("Parameter 'out_path' must be a non-empty string.", code="INVALID_OUT_PATH")
    if "\x00" in raw:
        raise EconomicsOracleError("Invalid NUL byte in out_path.", code="INVALID_OUT_PATH")
    p = Path(raw.strip())
    if not p.is_absolute():
        p = LAB_ROOT / p
    resolved = p.resolve()
    try:
        resolved.relative_to(LAB_ROOT.resolve())
    except ValueError as exc:
        raise EconomicsOracleError(
            "Parameter 'out_path' must stay inside the lab workspace directory.",
            code="OUT_PATH_OUTSIDE_WORKSPACE",
        ) from exc
    if resolved.suffix.lower() != ".json":
        raise EconomicsOracleError("Parameter 'out_path' must end with .json.", code="INVALID_OUT_PATH")
    return resolved


def _attach_witness_digest(witness_body: dict[str, Any]) -> dict[str, Any]:
    clean_body = _sanitize_for_strict_json(witness_body)
    digest = _canonical_sha256(clean_body)
    out = dict(clean_body)
    out["witness_sha256"] = digest
    return out


def _seal_action_response(
    *,
    action: str,
    result: dict[str, Any],
    witness: dict[str, Any],
    ok: bool = True,
    certificate_verified: bool = True,
    extra_top: dict[str, Any] | None = None,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "ok": bool(ok),
        "certificate_verified": bool(certificate_verified),
        "verified": bool(certificate_verified),
        "action": action,
        "schema_version": SCHEMA_VERSION,
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "wave": WAVE_TAG,
        "result": _sanitize_for_strict_json(result),
        "witness": _sanitize_for_strict_json(witness),
        "owner_sovereign": owner_sovereign_contract(),
    }
    if extra_top:
        for k, v in extra_top.items():
            if k not in body:
                body[k] = _sanitize_for_strict_json(v)
    sealed_digest = _canonical_sha256(
        {
            "action": body["action"],
            "ok": body["ok"],
            "certificate_verified": body["certificate_verified"],
            "result": body["result"],
            "witness": body["witness"],
        }
    )
    body["sha256"] = sealed_digest
    return body


def _error_response(
    message: str,
    *,
    action: str | None = None,
    code: str = "INVALID_INPUT",
    details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    out: dict[str, Any] = {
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
    if details is not None:
        out["details"] = _sanitize_for_strict_json(details)
    out["sha256"] = _canonical_sha256(
        {
            "action": out["action"],
            "ok": False,
            "error": out["error"],
            "error_code": out["error_code"],
        }
    )
    return out


def _check_full_column_rank(mat: np.ndarray, name: str) -> tuple[np.ndarray, np.ndarray, float]:
    """Return thin QR (Q, R) and condition number, failing closed on rank deficiency."""
    n, k = mat.shape
    if n < k:
        raise EconomicsOracleError(
            f"Matrix '{name}' has fewer rows ({n}) than columns ({k}).",
            code="INSUFFICIENT_OBSERVATIONS",
        )
    svals = np.linalg.svd(mat, compute_uv=False)
    if svals.size == 0 or svals[0] <= 0.0:
        raise EconomicsOracleError(f"Matrix '{name}' is identically zero.", code="RANK_DEFICIENT")
    min_sv = float(svals[-1])
    cond = float(svals[0] / min_sv) if min_sv > 0.0 else float("inf")
    if min_sv <= 1e-12 * float(svals[0]) or cond > MAX_COND_NUMBER:
        raise EconomicsOracleError(
            f"Matrix '{name}' is rank-deficient or ill-conditioned (cond={cond:.3e}).",
            code="RANK_DEFICIENT",
        )
    q_mat, r_mat = np.linalg.qr(mat, mode="reduced")
    return q_mat, r_mat, cond


# ---------------------------------------------------------------------------
# 3. Action 1: Econometrics (OLS+HC3, IV/2SLS, Panel FE + LSDV + Hausman)
# ---------------------------------------------------------------------------

_ECON_ALLOWED_KEYS = frozenset(
    {
        "method",
        "y",
        "X",
        "X_exog",
        "X_endog",
        "Z",
        "Z_excl",
        "endog_indices",
        "entity_ids",
        "time_ids",
        "add_intercept",
        "feature_names",
        "alpha_ci",
    }
)


def _ols_core(y: np.ndarray, X: np.ndarray, *, has_intercept: bool) -> dict[str, Any]:
    """Exact QR-based OLS with classical and White HC0/HC1/HC2/HC3 covariance matrices."""
    n, k = X.shape
    if n <= k:
        raise EconomicsOracleError(
            f"OLS requires n > k (got n={n}, k={k}).",
            code="INSUFFICIENT_DEGREES_OF_FREEDOM",
        )
    q_mat, r_mat, cond = _check_full_column_rank(X, "X")
    qty = q_mat.T @ y
    beta = np.linalg.solve(r_mat, qty)
    y_hat = X @ beta
    resid = y - y_hat

    df_resid = n - k
    ssr = float(resid @ resid)
    sigma2 = ssr / float(df_resid)

    r_inv = np.linalg.solve(r_mat, np.eye(k, dtype=np.float64))
    xtx_inv = r_inv @ r_inv.T
    cov_ols = sigma2 * xtx_inv
    se_ols = np.sqrt(np.maximum(np.diag(cov_ols), 0.0))

    # Leverage h_i = ||Q_{i,:}||_2^2
    leverage = np.sum(q_mat * q_mat, axis=1)
    leverage_sum = float(np.sum(leverage))
    max_leverage = float(np.max(leverage))
    if max_leverage >= 1.0 - 1e-10:
        raise EconomicsOracleError(
            f"Observation with unit leverage (max h_i={max_leverage:.12f}) makes HC3 undefined.",
            code="UNIT_LEVERAGE_HC3",
        )

    # HC0, HC1, HC2, HC3 sandwich matrices
    # Bread B = (X^T X)^{-1} X^T = R^{-1} Q^T (shape k x n)
    bread = r_inv @ q_mat.T
    one_minus_h = 1.0 - leverage
    e2 = resid * resid
    cov_hc0 = (bread * e2) @ bread.T
    cov_hc1 = (float(n) / float(df_resid)) * cov_hc0
    cov_hc2 = (bread * (e2 / one_minus_h)) @ bread.T
    cov_hc3 = (bread * (e2 / (one_minus_h * one_minus_h))) @ bread.T

    se_hc0 = np.sqrt(np.maximum(np.diag(cov_hc0), 0.0))
    se_hc1 = np.sqrt(np.maximum(np.diag(cov_hc1), 0.0))
    se_hc2 = np.sqrt(np.maximum(np.diag(cov_hc2), 0.0))
    se_hc3 = np.sqrt(np.maximum(np.diag(cov_hc3), 0.0))

    # Inference (classical & HC3)
    t_ols = np.divide(beta, se_ols, out=np.zeros_like(beta), where=(se_ols > 0.0))
    p_ols = 2.0 * stats.t.sf(np.abs(t_ols), df=df_resid)
    t_hc3 = np.divide(beta, se_hc3, out=np.zeros_like(beta), where=(se_hc3 > 0.0))
    p_hc3 = 2.0 * stats.t.sf(np.abs(t_hc3), df=df_resid)

    # Fit statistics & ANOVA
    if has_intercept:
        y_bar = float(np.mean(y))
        sst = float(np.sum((y - y_bar) ** 2))
        sse = float(np.sum((y_hat - y_bar) ** 2))
        df_model = k - 1
    else:
        sst = float(y @ y)
        sse = float(y_hat @ y_hat)
        df_model = k

    if sst > 0.0:
        r2 = 1.0 - ssr / sst
        adj_r2 = 1.0 - (1.0 - r2) * (float(n - (1 if has_intercept else 0)) / float(df_resid))
    else:
        r2 = 1.0 if ssr <= 1e-24 else 0.0
        adj_r2 = r2

    if df_model > 0 and ssr > 0.0:
        f_stat = (sse / float(df_model)) / (ssr / float(df_resid))
        f_pvalue = float(stats.f.sf(f_stat, df_model, df_resid))
    else:
        f_stat = 0.0
        f_pvalue = 1.0

    # Gaussian log-likelihood, AIC, BIC (guarded if exact zero residual)
    sigma2_mle = ssr / float(n)
    if sigma2_mle > 1e-300:
        loglik = -0.5 * float(n) * (math.log(2.0 * math.pi) + 1.0 + math.log(sigma2_mle))
        aic = 2.0 * float(k) - 2.0 * loglik
        bic = math.log(float(n)) * float(k) - 2.0 * loglik
    else:
        loglik = None
        aic = None
        bic = None

    normal_eq_vec = X.T @ resid
    normal_eq_l2 = float(np.linalg.norm(normal_eq_vec, 2))
    normal_eq_inf = float(np.linalg.norm(normal_eq_vec, np.inf))
    anova_residual = abs(sst - (sse + ssr))
    hc3_min_eig = float(np.min(np.linalg.eigvalsh(0.5 * (cov_hc3 + cov_hc3.T))))

    return {
        "n_obs": n,
        "n_params": k,
        "df_resid": df_resid,
        "df_model": df_model,
        "condition_number": cond,
        "beta": beta,
        "y_hat": y_hat,
        "residuals": resid,
        "ssr": ssr,
        "sse": sse,
        "sst": sst,
        "sigma2": sigma2,
        "rmse": math.sqrt(sigma2),
        "r2": r2,
        "adj_r2": adj_r2,
        "f_stat": f_stat,
        "f_pvalue": f_pvalue,
        "log_likelihood": loglik,
        "aic": aic,
        "bic": bic,
        "cov_ols": cov_ols,
        "se_ols": se_ols,
        "t_ols": t_ols,
        "p_ols": p_ols,
        "cov_hc0": cov_hc0,
        "se_hc0": se_hc0,
        "cov_hc1": cov_hc1,
        "se_hc1": se_hc1,
        "cov_hc2": cov_hc2,
        "se_hc2": se_hc2,
        "cov_hc3": cov_hc3,
        "se_hc3": se_hc3,
        "t_hc3": t_hc3,
        "p_hc3": p_hc3,
        "leverage": leverage,
        "leverage_sum": leverage_sum,
        "max_leverage": max_leverage,
        "normal_eq_l2": normal_eq_l2,
        "normal_eq_inf": normal_eq_inf,
        "anova_residual": anova_residual,
        "hc3_min_eig": hc3_min_eig,
    }


def _solve_econometrics_ols(params: Mapping[str, Any]) -> dict[str, Any]:
    y = _assert_1d_float_array(params.get("y"), "y", min_len=3, max_len=MAX_ECON_OBS)
    n = y.size
    if "X" not in params:
        raise EconomicsOracleError("OLS requires parameter 'X'.", code="MISSING_PARAM")
    x_raw = _coerce_matrix_from_1d_or_2d(params["X"], "X", expected_rows=n, max_cols=MAX_ECON_VARS - 1)
    add_intercept = _assert_strict_bool(params.get("add_intercept", True), "add_intercept")
    alpha_ci = _assert_strict_float(params.get("alpha_ci", 0.05), "alpha_ci", lo=1e-6, hi=0.5)

    raw_names = _assert_name_list(params.get("feature_names"), "feature_names", x_raw.shape[1], "x")
    if add_intercept:
        X = np.hstack([np.ones((n, 1), dtype=np.float64), x_raw])
        names = ["intercept"] + raw_names
    else:
        X = x_raw
        names = raw_names

    core = _ols_core(y, X, has_intercept=add_intercept)
    t_crit = float(stats.t.ppf(1.0 - 0.5 * alpha_ci, df=core["df_resid"]))
    ci_hc3 = [
        [float(core["beta"][j] - t_crit * core["se_hc3"][j]), float(core["beta"][j] + t_crit * core["se_hc3"][j])]
        for j in range(core["n_params"])
    ]

    scale = max(1.0, float(np.linalg.norm(X, ord="fro")) * float(np.linalg.norm(y, 2)))
    orth_ok = core["normal_eq_l2"] <= TOL_ORTH * scale
    lev_ok = abs(core["leverage_sum"] - float(core["n_params"])) <= 1e-10 * float(core["n_params"])
    anova_ok = core["anova_residual"] <= 1e-10 * max(1.0, core["sst"])
    hc3_psd_ok = core["hc3_min_eig"] >= -1e-12 * max(1.0, float(np.max(np.diag(core["cov_hc3"]))))
    # Direct independent cross-check of HC3 formula entry-by-entry
    xtx_inv_direct = np.linalg.inv(X.T @ X)
    w_hc3 = (core["residuals"] / (1.0 - core["leverage"])) ** 2
    cov_hc3_direct = xtx_inv_direct @ (X.T @ (w_hc3[:, None] * X)) @ xtx_inv_direct
    hc3_parity_err = float(np.max(np.abs(core["cov_hc3"] - cov_hc3_direct)))
    hc3_parity_ok = hc3_parity_err <= 1e-8 * max(1.0, float(np.max(np.abs(cov_hc3_direct))))

    all_ok = bool(orth_ok and lev_ok and anova_ok and hc3_psd_ok and hc3_parity_ok)

    result = {
        "method": "ols",
        "n_obs": core["n_obs"],
        "n_params": core["n_params"],
        "df_resid": core["df_resid"],
        "has_intercept": add_intercept,
        "feature_names": names,
        "coefficients": core["beta"].tolist(),
        "se_ols": core["se_ols"].tolist(),
        "t_stats_ols": core["t_ols"].tolist(),
        "p_values_ols": core["p_ols"].tolist(),
        "se_hc0": core["se_hc0"].tolist(),
        "se_hc1": core["se_hc1"].tolist(),
        "se_hc2": core["se_hc2"].tolist(),
        "se_hc3": core["se_hc3"].tolist(),
        "t_stats_hc3": core["t_hc3"].tolist(),
        "p_values_hc3": core["p_hc3"].tolist(),
        "ci_hc3": ci_hc3,
        "cov_ols": core["cov_ols"].tolist(),
        "cov_hc3": core["cov_hc3"].tolist(),
        "r2": core["r2"],
        "adj_r2": core["adj_r2"],
        "f_stat": core["f_stat"],
        "f_pvalue": core["f_pvalue"],
        "ssr": core["ssr"],
        "sse": core["sse"],
        "sst": core["sst"],
        "sigma2": core["sigma2"],
        "rmse": core["rmse"],
        "log_likelihood": core["log_likelihood"],
        "aic": core["aic"],
        "bic": core["bic"],
        "leverage_sum": core["leverage_sum"],
        "max_leverage": core["max_leverage"],
        "condition_number": core["condition_number"],
    }
    witness = _attach_witness_digest(
        {
            "verified": all_ok,
            "normal_eq_l2": core["normal_eq_l2"],
            "normal_eq_inf": core["normal_eq_inf"],
            "normal_eq_scale": scale,
            "normal_eq_orthogonal": orth_ok,
            "leverage_trace_error": abs(core["leverage_sum"] - float(core["n_params"])),
            "leverage_trace_ok": lev_ok,
            "anova_decomposition_error": core["anova_residual"],
            "anova_ok": anova_ok,
            "hc3_min_eigenvalue": core["hc3_min_eig"],
            "hc3_psd_ok": hc3_psd_ok,
            "hc3_independent_parity_error": hc3_parity_err,
            "hc3_parity_ok": hc3_parity_ok,
        }
    )
    return _seal_action_response(
        action="econometrics_ols_iv_2sls_panel",
        result=result,
        witness=witness,
        ok=all_ok,
        certificate_verified=all_ok,
    )


def _solve_econometrics_iv_2sls(params: Mapping[str, Any]) -> dict[str, Any]:
    y = _assert_1d_float_array(params.get("y"), "y", min_len=4, max_len=MAX_ECON_OBS)
    n = y.size
    add_intercept = _assert_strict_bool(params.get("add_intercept", True), "add_intercept")

    # Two input styles supported:
    # Style A: X_endog + Z_excl (+ optional X_exog)
    # Style B: X + Z (+ optional endog_indices)
    if "X_endog" in params or "Z_excl" in params:
        if "X_endog" not in params or "Z_excl" not in params:
            raise EconomicsOracleError(
                "IV/2SLS explicit style requires both 'X_endog' and 'Z_excl'.",
                code="MISSING_PARAM",
            )
        x_endog = _coerce_matrix_from_1d_or_2d(params["X_endog"], "X_endog", expected_rows=n, max_cols=MAX_ECON_VARS - 2)
        z_excl = _coerce_matrix_from_1d_or_2d(params["Z_excl"], "Z_excl", expected_rows=n, max_cols=MAX_ECON_VARS - 2)
        if params.get("X_exog") is not None:
            x_exog_raw = _coerce_matrix_from_1d_or_2d(params["X_exog"], "X_exog", expected_rows=n, max_cols=MAX_ECON_VARS - 2)
        else:
            x_exog_raw = np.empty((n, 0), dtype=np.float64)

        if add_intercept:
            x_exog = np.hstack([np.ones((n, 1), dtype=np.float64), x_exog_raw])
            exog_names = ["intercept"] + [f"exog_{j}" for j in range(x_exog_raw.shape[1])]
        else:
            x_exog = x_exog_raw
            exog_names = [f"exog_{j}" for j in range(x_exog_raw.shape[1])]

        k_exog = x_exog.shape[1]
        k_endog = x_endog.shape[1]
        X = np.hstack([x_exog, x_endog]) if k_exog > 0 else x_endog.copy()
        Z = np.hstack([x_exog, z_excl]) if k_exog > 0 else z_excl.copy()
        endog_indices = list(range(k_exog, k_exog + k_endog))
        default_names = exog_names + [f"endog_{j}" for j in range(k_endog)]
        if params.get("feature_names") is not None:
            raw_fn = params["feature_names"]
            if add_intercept and isinstance(raw_fn, (list, tuple)) and len(raw_fn) == X.shape[1] - 1:
                names = ["intercept"] + _assert_name_list(raw_fn, "feature_names", X.shape[1] - 1, "x")
            else:
                names = _assert_name_list(raw_fn, "feature_names", X.shape[1], "x")
        else:
            names = default_names
    else:
        if "X" not in params or "Z" not in params:
            raise EconomicsOracleError(
                "IV/2SLS requires either ('X_endog', 'Z_excl') or ('X', 'Z').",
                code="MISSING_PARAM",
            )
        x_raw = _coerce_matrix_from_1d_or_2d(params["X"], "X", expected_rows=n, max_cols=MAX_ECON_VARS - 1)
        z_raw = _coerce_matrix_from_1d_or_2d(params["Z"], "Z", expected_rows=n, max_cols=MAX_ECON_VARS - 1)
        raw_names = _assert_name_list(params.get("feature_names"), "feature_names", x_raw.shape[1], "x")
        if add_intercept:
            X = np.hstack([np.ones((n, 1), dtype=np.float64), x_raw])
            Z = np.hstack([np.ones((n, 1), dtype=np.float64), z_raw])
            names = ["intercept"] + raw_names
        else:
            X = x_raw
            Z = z_raw
            names = raw_names

        # Determine endogenous vs exogenous columns
        if params.get("endog_indices") is not None:
            raw_idx = params["endog_indices"]
            if not isinstance(raw_idx, (list, tuple)) or len(raw_idx) == 0:
                raise EconomicsOracleError("Parameter 'endog_indices' must be a non-empty list of ints.", code="INVALID_TYPE")
            offset = 1 if add_intercept else 0
            endog_indices = []
            for idx in raw_idx:
                iv = _assert_strict_int(idx, "endog_indices[]", lo=0, hi=x_raw.shape[1] - 1)
                endog_indices.append(iv + offset)
            if len(set(endog_indices)) != len(endog_indices):
                raise EconomicsOracleError("Duplicate index in 'endog_indices'.", code="DUPLICATE_INDEX")
        else:
            # Automatically classify columns of X not in col-span(Z) as endogenous
            qz_tmp, _, _ = _check_full_column_rank(Z, "Z")
            endog_indices = []
            for j in range(X.shape[1]):
                col = X[:, j]
                proj_err = float(np.linalg.norm(col - qz_tmp @ (qz_tmp.T @ col), 2))
                if proj_err > 1e-10 * max(1.0, float(np.linalg.norm(col, 2))):
                    endog_indices.append(j)
            if not endog_indices:
                # All columns lie in span(Z) (e.g. exact proxy case): treat non-intercept columns as endogenous
                endog_indices = [j for j in range(1 if add_intercept else 0, X.shape[1])]
                if not endog_indices:
                    endog_indices = [0]

        exog_indices = [j for j in range(X.shape[1]) if j not in endog_indices]
        x_exog = X[:, exog_indices] if exog_indices else np.empty((n, 0), dtype=np.float64)
        x_endog = X[:, endog_indices]

    k = X.shape[1]
    ell = Z.shape[1]
    k_exog = x_exog.shape[1]
    k_endog = x_endog.shape[1]

    if ell < k:
        raise EconomicsOracleError(
            f"Underidentified IV system: {ell} instruments < {k} regressors.",
            code="UNDERIDENTIFIED_IV",
        )
    if n <= ell:
        raise EconomicsOracleError(
            f"IV/2SLS requires n > l (got n={n}, l={ell}).",
            code="INSUFFICIENT_DEGREES_OF_FREEDOM",
        )

    # Full rank checks on X and Z
    _check_full_column_rank(X, "X")
    q_z, r_z, cond_z = _check_full_column_rank(Z, "Z")

    # Stage 1 projection: X_hat = P_Z X = Q_Z (Q_Z^T X)
    qzt_x = q_z.T @ X
    x_hat = q_z @ qzt_x
    q_xh, r_xh, cond_xh = _check_full_column_rank(x_hat, "P_Z X")

    # Stage 2: beta_2sls = (X_hat^T X_hat)^{-1} X_hat^T y
    beta_2sls = np.linalg.solve(r_xh, q_xh.T @ y)

    # Independent cross-check via normal equations (X^T P_Z X) beta = X^T P_Z y
    x_pz_x = qzt_x.T @ qzt_x
    x_pz_y = qzt_x.T @ (q_z.T @ y)
    beta_2sls_direct = np.linalg.solve(x_pz_x, x_pz_y)
    stage_parity_err = float(np.max(np.abs(beta_2sls - beta_2sls_direct)))

    # Structural residuals u = y - X beta_2sls (MUST use original X, not X_hat!)
    u = y - X @ beta_2sls
    ssr_iv = float(u @ u)
    df_resid = n - k
    sigma2_iv = ssr_iv / float(df_resid)
    sigma2_asymp = ssr_iv / float(n)

    r_xh_inv = np.linalg.solve(r_xh, np.eye(k, dtype=np.float64))
    xh_xh_inv = r_xh_inv @ r_xh_inv.T
    cov_2sls = sigma2_iv * xh_xh_inv
    se_2sls = np.sqrt(np.maximum(np.diag(cov_2sls), 0.0))

    # Heteroskedasticity-robust 2SLS sandwich covariance (HC1 df adjustment)
    bread_iv = r_xh_inv @ q_xh.T
    cov_2sls_robust = (float(n) / float(df_resid)) * ((bread_iv * (u * u)) @ bread_iv.T)
    se_2sls_robust = np.sqrt(np.maximum(np.diag(cov_2sls_robust), 0.0))

    t_2sls = np.divide(beta_2sls, se_2sls, out=np.zeros_like(beta_2sls), where=(se_2sls > 0.0))
    p_2sls = 2.0 * stats.t.sf(np.abs(t_2sls), df=df_resid)
    t_2sls_robust = np.divide(beta_2sls, se_2sls_robust, out=np.zeros_like(beta_2sls), where=(se_2sls_robust > 0.0))
    p_2sls_robust = 2.0 * stats.t.sf(np.abs(t_2sls_robust), df=df_resid)

    # Exact orthogonality witness
    # Always: X_hat^T u = X^T P_Z u == 0
    xhat_t_u = x_hat.T @ u
    xhat_t_u_l2 = float(np.linalg.norm(xhat_t_u, 2))
    # Just-identified (l == k): Z^T u == 0 identically!
    zt_u = Z.T @ u
    zt_u_l2 = float(np.linalg.norm(zt_u, 2))

    # First-stage F-statistics for each endogenous regressor
    m_excl = ell - k_exog
    first_stage_stats: list[dict[str, Any]] = []
    q_exog: np.ndarray | None = None
    if k_exog > 0:
        q_exog, _, _ = _check_full_column_rank(x_exog, "X_exog")

    v_hat_cols: list[np.ndarray] = []
    for idx_pos, col_idx in enumerate(endog_indices):
        xj = X[:, col_idx]
        xj_hat_full = q_z @ (q_z.T @ xj)
        vj = xj - xj_hat_full
        v_hat_cols.append(vj)
        ssr_u = float(vj @ vj)
        if q_exog is not None:
            xj_res_r = xj - q_exog @ (q_exog.T @ xj)
        else:
            xj_res_r = xj
        ssr_r = float(xj_res_r @ xj_res_r)
        if m_excl > 0 and ssr_u > 0.0:
            f_1st = ((ssr_r - ssr_u) / float(m_excl)) / (ssr_u / float(n - ell))
            f_1st = max(0.0, f_1st)
            p_1st = float(stats.f.sf(f_1st, m_excl, n - ell))
            partial_r2 = (ssr_r - ssr_u) / ssr_r if ssr_r > 0.0 else 0.0
        else:
            f_1st = 0.0
            p_1st = 1.0
            partial_r2 = 0.0
        first_stage_stats.append(
            {
                "regressor": names[col_idx],
                "column_index": col_idx,
                "first_stage_f": f_1st,
                "first_stage_pvalue": p_1st,
                "partial_r2": partial_r2,
                "df_num": m_excl,
                "df_den": n - ell,
                "weak_instrument_warning": bool(f_1st < 10.0),
            }
        )

    # Cragg-Donald minimum eigenvalue F-statistic (generalizes 1st-stage F to k_endog >= 1)
    v_mat = np.column_stack(v_hat_cols)
    if q_exog is not None:
        m_exog_xend = x_endog - q_exog @ (q_exog.T @ x_endog)
        m_exog_z = Z - q_exog @ (q_exog.T @ Z)
    else:
        m_exog_xend = x_endog
        m_exog_z = Z
    # Project m_exog_xend onto span(m_exog_z) via SVD
    u_mz, s_mz, _ = np.linalg.svd(m_exog_z, full_matrices=False)
    r_mz = int(np.sum(s_mz > 1e-12 * max(1.0, float(s_mz[0]) if s_mz.size else 1.0)))
    if r_mz > 0:
        u_mz_r = u_mz[:, :r_mz]
        proj_end = u_mz_r @ (u_mz_r.T @ m_exog_xend)
        sig_vv = (v_mat.T @ v_mat) / float(n - ell)
        eig_vv = np.linalg.eigvalsh(0.5 * (sig_vv + sig_vv.T))
        if float(np.min(eig_vv)) > 1e-15:
            g_cd = np.linalg.solve(sig_vv, (proj_end.T @ proj_end) / float(r_mz))
            cd_eigs = np.real(np.linalg.eigvals(g_cd))
            cragg_donald_f = max(0.0, float(np.min(cd_eigs)))
        else:
            cragg_donald_f = float(first_stage_stats[0]["first_stage_f"])
    else:
        cragg_donald_f = 0.0

    # Sargan-Hansen Overidentification J-test
    overid_df = ell - k
    if overid_df > 0:
        identification_status = "overidentified"
        # Classical Sargan statistic: S = u^T P_Z u / (u^T u / n)
        pzu = q_z @ (q_z.T @ u)
        sargan_stat = float((u @ pzu) / sigma2_asymp) if sigma2_asymp > 1e-300 else 0.0
        sargan_stat = max(0.0, sargan_stat)
        sargan_pvalue = float(stats.chi2.sf(sargan_stat, df=overid_df))

        # Two-step efficient GMM & robust Hansen J-statistic
        omega = (Z.T @ ((u * u)[:, None] * Z)) / float(n)
        omega_sym = 0.5 * (omega + omega.T)
        eig_om = np.linalg.eigvalsh(omega_sym)
        if float(np.min(eig_om)) > 1e-14 * max(1.0, float(np.max(eig_om))):
            w_opt = np.linalg.inv(omega_sym)
            xzwx = X.T @ Z @ w_opt @ (Z.T @ X)
            xzwy = X.T @ Z @ w_opt @ (Z.T @ y)
            beta_gmm2 = np.linalg.solve(xzwx, xzwy)
            u_gmm2 = y - X @ beta_gmm2
            g_bar = (Z.T @ u_gmm2) / float(n)
            hansen_j = max(0.0, float(n * (g_bar @ (w_opt @ g_bar))))
            hansen_j_pvalue = float(stats.chi2.sf(hansen_j, df=overid_df))
            beta_gmm2_list: list[float] | None = beta_gmm2.tolist()
        else:
            hansen_j = sargan_stat
            hansen_j_pvalue = sargan_pvalue
            beta_gmm2_list = None
    else:
        identification_status = "just_identified"
        sargan_stat = 0.0
        sargan_pvalue = 1.0
        hansen_j = 0.0
        hansen_j_pvalue = 1.0
        beta_gmm2_list = None

    # Durbin-Wu-Hausman endogeneity test (control function F-test on v_hat)
    ols_base = _ols_core(y, X, has_intercept=add_intercept)
    x_cf = np.hstack([X, v_mat])
    if n > x_cf.shape[1]:
        try:
            cf_core = _ols_core(y, x_cf, has_intercept=add_intercept)
            ssr_restricted = ols_base["ssr"]
            ssr_unrestricted = cf_core["ssr"]
            if ssr_unrestricted > 0.0:
                wu_hausman_f = max(
                    0.0,
                    ((ssr_restricted - ssr_unrestricted) / float(k_endog))
                    / (ssr_unrestricted / float(n - x_cf.shape[1])),
                )
                wu_hausman_p = float(stats.f.sf(wu_hausman_f, k_endog, n - x_cf.shape[1]))
            else:
                wu_hausman_f = 0.0
                wu_hausman_p = 1.0
        except EconomicsOracleError:
            wu_hausman_f = 0.0
            wu_hausman_p = 1.0
    else:
        wu_hausman_f = 0.0
        wu_hausman_p = 1.0

    # Witness checks
    scale_x = max(1.0, float(np.linalg.norm(x_hat, ord="fro")) * float(np.linalg.norm(y, 2)))
    scale_z = max(1.0, float(np.linalg.norm(Z, ord="fro")) * float(np.linalg.norm(y, 2)))
    xhat_orth_ok = xhat_t_u_l2 <= TOL_ORTH * scale_x
    zt_orth_ok = True if overid_df > 0 else (zt_u_l2 <= TOL_ORTH * scale_z)
    stage_parity_ok = stage_parity_err <= TOL_PARITY * max(1.0, float(np.max(np.abs(beta_2sls))))
    # Independent check of Sargan decomposition: u^T P_Z u == (Z^T u)^T (Z^T Z)^{-1} (Z^T u)
    r_z_inv_ztu = np.linalg.solve(r_z.T, zt_u)
    sargan_quad_direct = float(r_z_inv_ztu @ r_z_inv_ztu)
    pzu_norm2 = float(np.sum((q_z.T @ u) ** 2))
    sargan_id_err = abs(sargan_quad_direct - pzu_norm2)
    sargan_id_ok = sargan_id_err <= 1e-10 * max(1.0, sargan_quad_direct)

    all_ok = bool(xhat_orth_ok and zt_orth_ok and stage_parity_ok and sargan_id_ok)

    result = {
        "method": "iv_2sls",
        "n_obs": n,
        "n_regressors": k,
        "n_instruments": ell,
        "n_endogenous": k_endog,
        "overid_df": overid_df,
        "identification_status": identification_status,
        "feature_names": names,
        "endog_indices": endog_indices,
        "coefficients": beta_2sls.tolist(),
        "se_2sls": se_2sls.tolist(),
        "t_stats_2sls": t_2sls.tolist(),
        "p_values_2sls": p_2sls.tolist(),
        "se_2sls_robust": se_2sls_robust.tolist(),
        "t_stats_2sls_robust": t_2sls_robust.tolist(),
        "p_values_2sls_robust": p_2sls_robust.tolist(),
        "cov_2sls": cov_2sls.tolist(),
        "cov_2sls_robust": cov_2sls_robust.tolist(),
        "ols_baseline_coefficients": ols_base["beta"].tolist(),
        "ols_baseline_se_hc3": ols_base["se_hc3"].tolist(),
        "first_stage": first_stage_stats,
        "first_stage_f_min": min(fs["first_stage_f"] for fs in first_stage_stats),
        "cragg_donald_f": cragg_donald_f,
        "sargan_stat": sargan_stat,
        "sargan_pvalue": sargan_pvalue,
        "hansen_j_stat": hansen_j,
        "hansen_j_pvalue": hansen_j_pvalue,
        "gmm2_coefficients": beta_gmm2_list,
        "wu_hausman_f": wu_hausman_f,
        "wu_hausman_pvalue": wu_hausman_p,
        "ssr": ssr_iv,
        "sigma2": sigma2_iv,
        "condition_number_Z": cond_z,
        "condition_number_PZX": cond_xh,
    }
    witness = _attach_witness_digest(
        {
            "verified": all_ok,
            "xhat_t_u_l2": xhat_t_u_l2,
            "xhat_orth_ok": xhat_orth_ok,
            "zt_u_l2": zt_u_l2,
            "zt_orth_ok": zt_orth_ok,
            "just_identified_zt_orth_enforced": bool(overid_df == 0),
            "two_stage_vs_direct_parity_error": stage_parity_err,
            "stage_parity_ok": stage_parity_ok,
            "sargan_quadratic_identity_error": sargan_id_err,
            "sargan_id_ok": sargan_id_ok,
        }
    )
    return _seal_action_response(
        action="econometrics_ols_iv_2sls_panel",
        result=result,
        witness=witness,
        ok=all_ok,
        certificate_verified=all_ok,
    )


def _solve_econometrics_panel_fe(params: Mapping[str, Any]) -> dict[str, Any]:
    y = _assert_1d_float_array(params.get("y"), "y", min_len=4, max_len=MAX_ECON_OBS)
    n_obs = y.size
    if "X" not in params or "entity_ids" not in params:
        raise EconomicsOracleError(
            "Panel FE requires parameters 'y', 'X', and 'entity_ids'.",
            code="MISSING_PARAM",
        )
    X = _coerce_matrix_from_1d_or_2d(params["X"], "X", expected_rows=n_obs, max_cols=MAX_ECON_VARS)
    k = X.shape[1]
    raw_entities = params["entity_ids"]
    if not isinstance(raw_entities, (list, tuple)) or len(raw_entities) != n_obs:
        raise EconomicsOracleError(
            f"Parameter 'entity_ids' must be a list of length {n_obs}.",
            code="INVALID_DIMENSIONS",
        )
    entity_keys: list[str] = []
    for i, eid in enumerate(raw_entities):
        if isinstance(eid, bool) or not isinstance(eid, (int, str, np.integer)):
            raise EconomicsOracleError(
                f"entity_ids[{i}] must be an int or string.",
                code="INVALID_TYPE",
            )
        s = str(eid).strip()
        if not s:
            raise EconomicsOracleError(f"entity_ids[{i}] cannot be empty.", code="EMPTY_STRING")
        entity_keys.append(s)

    if params.get("time_ids") is not None:
        raw_times = params["time_ids"]
        if not isinstance(raw_times, (list, tuple)) or len(raw_times) != n_obs:
            raise EconomicsOracleError(
                f"Parameter 'time_ids' must be a list of length {n_obs}.",
                code="INVALID_DIMENSIONS",
            )
        seen_pairs: set[tuple[str, str]] = set()
        for i, tid in enumerate(raw_times):
            if isinstance(tid, bool) or not isinstance(tid, (int, str, np.integer)):
                raise EconomicsOracleError(f"time_ids[{i}] must be an int or string.", code="INVALID_TYPE")
            ts = str(tid).strip()
            if not ts:
                raise EconomicsOracleError(f"time_ids[{i}] cannot be empty.", code="EMPTY_STRING")
            pair = (entity_keys[i], ts)
            if pair in seen_pairs:
                raise EconomicsOracleError(
                    f"Duplicate panel (entity_id, time_id) observation: {pair}.",
                    code="DUPLICATE_PANEL_KEY",
                )
            seen_pairs.add(pair)

    names = _assert_name_list(params.get("feature_names"), "feature_names", k, "x")

    # Group indices by entity in stable sorted order
    unique_entities = sorted(set(entity_keys))
    n_entities = len(unique_entities)
    if n_entities < 2:
        raise EconomicsOracleError("Panel FE requires at least 2 distinct entities.", code="INSUFFICIENT_ENTITIES")
    if n_entities > MAX_ECON_ENTITIES:
        raise EconomicsOracleError(
            f"Too many entities ({n_entities} > {MAX_ECON_ENTITIES}).",
            code="ENTITY_LIMIT_EXCEEDED",
        )
    if n_obs <= n_entities + k:
        raise EconomicsOracleError(
            f"Panel FE requires n_obs > n_entities + k (got {n_obs} <= {n_entities} + {k}).",
            code="INSUFFICIENT_DEGREES_OF_FREEDOM",
        )

    ent_to_idx = {e: idx for idx, e in enumerate(unique_entities)}
    ent_idx = np.array([ent_to_idx[e] for e in entity_keys], dtype=np.int64)
    counts = np.bincount(ent_idx, minlength=n_entities)
    if int(np.min(counts)) < 1:
        raise EconomicsOracleError("Empty entity group detected.", code="INVALID_PANEL")
    is_balanced = bool(int(np.min(counts)) == int(np.max(counts)))

    # Within demeaning
    y_means = np.zeros(n_entities, dtype=np.float64)
    x_means = np.zeros((n_entities, k), dtype=np.float64)
    for g in range(n_entities):
        mask = ent_idx == g
        y_means[g] = float(np.mean(y[mask]))
        x_means[g, :] = np.mean(X[mask, :], axis=0)

    y_within = y - y_means[ent_idx]
    x_within = X - x_means[ent_idx, :]

    # Verify zero within-group means
    max_group_demean_err = 0.0
    for g in range(n_entities):
        mask = ent_idx == g
        max_group_demean_err = max(
            max_group_demean_err,
            abs(float(np.mean(y_within[mask]))),
            float(np.max(np.abs(np.mean(x_within[mask, :], axis=0)))),
        )

    # Fixed-Effects estimator via QR on demeaned X
    q_w, r_w, cond_w = _check_full_column_rank(x_within, "X_within (check for time-invariant regressors)")
    beta_fe = np.linalg.solve(r_w, q_w.T @ y_within)
    e_within = y_within - x_within @ beta_fe
    ssr_fe = float(e_within @ e_within)
    df_fe = n_obs - n_entities - k
    sigma2_eps = ssr_fe / float(df_fe)

    r_w_inv = np.linalg.solve(r_w, np.eye(k, dtype=np.float64))
    xw_xw_inv = r_w_inv @ r_w_inv.T
    cov_fe = sigma2_eps * xw_xw_inv
    se_fe = np.sqrt(np.maximum(np.diag(cov_fe), 0.0))
    t_fe = np.divide(beta_fe, se_fe, out=np.zeros_like(beta_fe), where=(se_fe > 0.0))
    p_fe = 2.0 * stats.t.sf(np.abs(t_fe), df=df_fe)

    # Arellano entity-clustered robust covariance
    meat_cluster = np.zeros((k, k), dtype=np.float64)
    for g in range(n_entities):
        mask = ent_idx == g
        sg = x_within[mask, :].T @ e_within[mask]
        meat_cluster += np.outer(sg, sg)
    cluster_scale = (float(n_entities) / float(n_entities - 1)) * (float(n_obs - 1) / float(df_fe))
    cov_fe_cluster = cluster_scale * (xw_xw_inv @ meat_cluster @ xw_xw_inv)
    se_fe_cluster = np.sqrt(np.maximum(np.diag(cov_fe_cluster), 0.0))

    # Recover fixed effects alpha_i = y_bar_i - x_bar_i^T beta_fe
    alpha_fe = y_means - x_means @ beta_fe
    overall_intercept = float(np.mean(alpha_fe[ent_idx]))

    # R^2 within / between / overall
    sst_within = float(y_within @ y_within)
    r2_within = 1.0 - ssr_fe / sst_within if sst_within > 0.0 else 1.0
    y_pred_between = x_means @ beta_fe
    if float(np.std(y_means)) > 1e-14 and float(np.std(y_pred_between)) > 1e-14:
        r2_between = float(np.corrcoef(y_means, y_pred_between)[0, 1] ** 2)
    else:
        r2_between = 0.0
    y_pred_overall = X @ beta_fe
    if float(np.std(y)) > 1e-14 and float(np.std(y_pred_overall)) > 1e-14:
        r2_overall = float(np.corrcoef(y, y_pred_overall)[0, 1] ** 2)
    else:
        r2_overall = 0.0

    # Independent LSDV (Least Squares Dummy Variables) cross-check: y ~ [X, D]
    dummies = np.zeros((n_obs, n_entities), dtype=np.float64)
    dummies[np.arange(n_obs), ent_idx] = 1.0
    w_lsdv = np.hstack([X, dummies])
    q_l, r_l, _ = _check_full_column_rank(w_lsdv, "W_LSDV")
    gamma_lsdv = np.linalg.solve(r_l, q_l.T @ y)
    beta_lsdv = gamma_lsdv[:k]
    alpha_lsdv = gamma_lsdv[k:]
    e_lsdv = y - w_lsdv @ gamma_lsdv
    sigma2_lsdv = float(e_lsdv @ e_lsdv) / float(df_fe)
    r_l_inv = np.linalg.solve(r_l, np.eye(k + n_entities, dtype=np.float64))
    cov_lsdv_beta = sigma2_lsdv * (r_l_inv[:k, :] @ r_l_inv[:k, :].T)
    se_lsdv = np.sqrt(np.maximum(np.diag(cov_lsdv_beta), 0.0))

    lsdv_beta_err = float(np.max(np.abs(beta_fe - beta_lsdv)))
    lsdv_alpha_err = float(np.max(np.abs(alpha_fe - alpha_lsdv)))
    lsdv_se_err = float(np.max(np.abs(se_fe - se_lsdv)))
    lsdv_resid_err = float(np.max(np.abs(e_within - e_lsdv)))

    # Swamy-Arora Random Effects GLS & Exact Hausman Test
    # Weighted between projection P v (each obs gets its entity mean)
    y_p = y_means[ent_idx]
    x_full_p = np.hstack([np.ones((n_obs, 1), dtype=np.float64), x_means[ent_idx, :]])
    sigma2_u = 0.0
    re_variance_method = "swamy_arora"
    if n_entities > k + 1:
        try:
            q_bp, r_bp, _ = _check_full_column_rank(x_full_p, "X_between")
            gamma_b = np.linalg.solve(r_bp, q_bp.T @ y_p)
            e_bp = y_p - x_full_p @ gamma_b
            ssr_bp = float(e_bp @ e_bp)
            # Exact Baltagi / Swamy-Arora unbalanced denominator:
            # E[e_bp^T e_bp] = sigma2_eps * (N - k - 1) + sigma2_u * (N_obs - tr(Q_bp^T Z_mu Z_mu^T Q_bp))
            # where (Z_mu^T Q_bp)_{g,:} = sum_{i in group g} Q_bp[i,:] = T_g * q_bp_group_g
            z_t_q = np.zeros((n_entities, k + 1), dtype=np.float64)
            for g in range(n_entities):
                z_t_q[g, :] = np.sum(q_bp[ent_idx == g, :], axis=0)
            tr_term = float(np.sum(z_t_q * z_t_q))
            denom_u = float(n_obs) - tr_term
            if denom_u > 1e-12:
                sigma2_u = max(0.0, (ssr_bp - float(n_entities - k - 1) * sigma2_eps) / denom_u)
            else:
                re_variance_method = "nerlove_fallback"
                sigma2_u = float(np.var(alpha_fe, ddof=1))
        except EconomicsOracleError:
            re_variance_method = "nerlove_fallback"
            sigma2_u = float(np.var(alpha_fe, ddof=1))
    else:
        re_variance_method = "nerlove_small_N"
        sigma2_u = float(np.var(alpha_fe, ddof=1))

    # Quasi-demeaning GLS: theta_i = 1 - sqrt(sigma2_eps / (sigma2_eps + T_i * sigma2_u))
    theta_by_ent = 1.0 - np.sqrt(sigma2_eps / (sigma2_eps + counts.astype(np.float64) * sigma2_u))
    theta_obs = theta_by_ent[ent_idx]
    y_re = y - theta_obs * y_means[ent_idx]
    x_re = np.hstack([(1.0 - theta_obs)[:, None], X - theta_obs[:, None] * x_means[ent_idx, :]])
    q_re, r_re, _ = _check_full_column_rank(x_re, "X_RE_GLS")
    gamma_re = np.linalg.solve(r_re, q_re.T @ y_re)
    beta_re = gamma_re[1:]
    r_re_inv = np.linalg.solve(r_re, np.eye(k + 1, dtype=np.float64))
    cov_re_full = sigma2_eps * (r_re_inv @ r_re_inv.T)
    cov_re = cov_re_full[1:, 1:]
    se_re = np.sqrt(np.maximum(np.diag(cov_re), 0.0))

    # Exact Hausman test: H = (beta_FE - beta_RE)^T (V_FE - V_RE)^{-1} (beta_FE - beta_RE)
    diff_beta = beta_fe - beta_re
    v_diff = 0.5 * ((cov_fe - cov_re) + (cov_fe - cov_re).T)
    eigvals_h, eigvecs_h = np.linalg.eigh(v_diff)
    pos_tol = 1e-12 * max(1.0, float(np.max(np.abs(eigvals_h))))
    pos_mask = eigvals_h > pos_tol
    hausman_df = int(np.sum(pos_mask))
    hausman_psd = bool(float(np.min(eigvals_h)) >= -1e-10 * max(1.0, float(np.max(np.abs(eigvals_h)))))
    if hausman_df > 0:
        proj_d = eigvecs_h[:, pos_mask].T @ diff_beta
        hausman_stat = float(np.sum((proj_d * proj_d) / eigvals_h[pos_mask]))
        hausman_pvalue = float(stats.chi2.sf(hausman_stat, df=hausman_df))
    else:
        hausman_stat = 0.0
        hausman_pvalue = 1.0

    # Witness verification
    within_norm_l2 = float(np.linalg.norm(x_within.T @ e_within, 2))
    scale_w = max(1.0, float(np.linalg.norm(x_within, ord="fro")) * float(np.linalg.norm(y_within, 2)))
    within_orth_ok = within_norm_l2 <= TOL_ORTH * scale_w
    lsdv_beta_ok = lsdv_beta_err <= TOL_PARITY * max(1.0, float(np.max(np.abs(beta_fe))))
    lsdv_alpha_ok = lsdv_alpha_err <= TOL_PARITY * max(1.0, float(np.max(np.abs(alpha_fe))))
    lsdv_se_ok = lsdv_se_err <= TOL_PARITY * max(1.0, float(np.max(np.abs(se_fe))))
    lsdv_resid_ok = lsdv_resid_err <= TOL_PARITY * max(1.0, float(np.max(np.abs(e_within))))
    demean_ok = max_group_demean_err <= 1e-12 * max(1.0, float(np.max(np.abs(X))), float(np.max(np.abs(y))))

    # Direct check of Hausman quadratic form when strictly PD
    if hausman_df == k:
        hausman_direct = float(diff_beta @ np.linalg.solve(v_diff, diff_beta))
        hausman_quad_err = abs(hausman_stat - hausman_direct)
    else:
        hausman_quad_err = 0.0
    hausman_ok = hausman_psd and hausman_quad_err <= 1e-9 * max(1.0, hausman_stat)

    all_ok = bool(within_orth_ok and lsdv_beta_ok and lsdv_alpha_ok and lsdv_se_ok and lsdv_resid_ok and demean_ok and hausman_ok)

    result = {
        "method": "panel_fe",
        "n_obs": n_obs,
        "n_entities": n_entities,
        "n_regressors": k,
        "df_fe": df_fe,
        "is_balanced": is_balanced,
        "feature_names": names,
        "coefficients_fe": beta_fe.tolist(),
        "se_fe": se_fe.tolist(),
        "t_stats_fe": t_fe.tolist(),
        "p_values_fe": p_fe.tolist(),
        "se_fe_clustered": se_fe_cluster.tolist(),
        "cov_fe": cov_fe.tolist(),
        "entity_fixed_effects": {e: float(alpha_fe[i]) for i, e in enumerate(unique_entities)},
        "overall_intercept": overall_intercept,
        "r2_within": r2_within,
        "r2_between": r2_between,
        "r2_overall": r2_overall,
        "sigma2_eps": sigma2_eps,
        "sigma2_u": sigma2_u,
        "rho_icc": float(sigma2_u / (sigma2_u + sigma2_eps)) if (sigma2_u + sigma2_eps) > 0.0 else 0.0,
        "re_variance_method": re_variance_method,
        "theta_mean": float(np.mean(theta_by_ent)),
        "coefficients_re": beta_re.tolist(),
        "se_re": se_re.tolist(),
        "cov_re": cov_re.tolist(),
        "lsdv_coefficients": beta_lsdv.tolist(),
        "lsdv_se": se_lsdv.tolist(),
        "hausman_stat": hausman_stat,
        "hausman_df": hausman_df,
        "hausman_pvalue": hausman_pvalue,
        "hausman_rejects_re_at_5pct": bool(hausman_df > 0 and hausman_pvalue < 0.05),
        "condition_number_within": cond_w,
    }
    witness = _attach_witness_digest(
        {
            "verified": all_ok,
            "within_normal_eq_l2": within_norm_l2,
            "within_orth_ok": within_orth_ok,
            "lsdv_beta_max_error": lsdv_beta_err,
            "lsdv_alpha_max_error": lsdv_alpha_err,
            "lsdv_se_max_error": lsdv_se_err,
            "lsdv_resid_max_error": lsdv_resid_err,
            "lsdv_parity_ok": bool(lsdv_beta_ok and lsdv_alpha_ok and lsdv_se_ok and lsdv_resid_ok),
            "max_group_demean_error": max_group_demean_err,
            "demean_ok": demean_ok,
            "hausman_vdiff_min_eig": float(np.min(eigvals_h)),
            "hausman_psd": hausman_psd,
            "hausman_quad_error": hausman_quad_err,
            "hausman_ok": hausman_ok,
        }
    )
    return _seal_action_response(
        action="econometrics_ols_iv_2sls_panel",
        result=result,
        witness=witness,
        ok=all_ok,
        certificate_verified=all_ok,
    )


def solve_econometrics_ols_iv_2sls_panel(params: Mapping[str, Any]) -> dict[str, Any]:
    _assert_allowed_keys(params, _ECON_ALLOWED_KEYS, "econometrics_ols_iv_2sls_panel")
    raw_method = params.get("method")
    if raw_method is not None:
        method = _assert_nonempty_str(raw_method, "method", max_len=32).lower()
    elif "entity_ids" in params:
        method = "panel_fe"
    elif "Z" in params or "Z_excl" in params or "X_endog" in params:
        method = "iv_2sls"
    else:
        method = "ols"

    if method == "ols":
        return _solve_econometrics_ols(params)
    if method in ("iv_2sls", "2sls", "iv"):
        return _solve_econometrics_iv_2sls(params)
    if method in ("panel_fe", "fixed_effects", "panel"):
        return _solve_econometrics_panel_fe(params)
    raise EconomicsOracleError(
        f"Unknown econometrics method {method!r}. Expected 'ols', 'iv_2sls', or 'panel_fe'.",
        code="INVALID_METHOD",
    )


# ---------------------------------------------------------------------------
# 4. Action 2: Leontief Input-Output, IS-LM & Solow-Swan Growth
# ---------------------------------------------------------------------------

_MACRO_ALLOWED_KEYS = frozenset(
    {
        "leontief",
        "is_lm",
        "solow_swan",
        # Flat aliases for convenience
        "A",
        "technical_coefficients",
        "d",
        "final_demand",
        "shock_delta_d",
        "employment_coefficients",
        "sector_names",
    }
)
_LEONTIEF_KEYS = frozenset(
    {"A", "technical_coefficients", "d", "final_demand", "shock_delta_d", "employment_coefficients", "sector_names"}
)
_ISLM_KEYS = frozenset(
    {"C0", "c", "T0", "t", "I0", "b", "G", "NX0", "m", "M", "P", "k", "h", "delta_G", "delta_M", "delta_T0"}
)
_SOLOW_KEYS = frozenset(
    {"alpha", "savings_rate", "s", "population_growth", "n", "tech_growth", "g", "depreciation", "delta", "tfp", "A", "initial_k", "horizon"}
)


def _solve_leontief_block(cfg: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any], bool]:
    _assert_allowed_keys(cfg, _LEONTIEF_KEYS, "leontief")
    raw_a = cfg.get("A", cfg.get("technical_coefficients"))
    raw_d = cfg.get("d", cfg.get("final_demand"))
    if raw_a is None or raw_d is None:
        raise EconomicsOracleError("Leontief model requires 'A' (technical_coefficients) and 'd' (final_demand).", code="MISSING_PARAM")

    A = _assert_2d_float_array(raw_a, "A", min_rows=1, max_rows=MAX_LEONTIEF_SECTORS, min_cols=1, max_cols=MAX_LEONTIEF_SECTORS, lo=0.0)
    m, n_cols = A.shape
    if m != n_cols:
        raise EconomicsOracleError(f"Technical coefficient matrix A must be square, got {m}x{n_cols}.", code="NON_SQUARE_MATRIX")
    d = _assert_1d_float_array(raw_d, "d", min_len=m, max_len=m, lo=0.0)
    sectors = _assert_name_list(cfg.get("sector_names"), "sector_names", m, "sector")

    # Spectral radius (Perron-Frobenius root of non-negative A)
    eigvals, eigvecs = np.linalg.eig(A)
    abs_eigs = np.abs(eigvals)
    pf_idx = int(np.argmax(abs_eigs))
    spectral_radius = float(abs_eigs[pf_idx])
    pf_val = eigvals[pf_idx]
    pf_vec = eigvecs[:, pf_idx]
    pf_eig_res = float(np.linalg.norm(A @ pf_vec - pf_val * pf_vec, 2)) / max(1.0, float(np.linalg.norm(A, "fro")))

    eye_m = np.eye(m, dtype=np.float64)
    im_a = eye_m - A

    # Hawkins-Simon leading principal minors of (I - A)
    principal_minors = [float(np.linalg.det(im_a[:r, :r])) for r in range(1, m + 1)]
    all_minors_pos = all(pm > 1e-12 for pm in principal_minors)
    productive = bool(spectral_radius < 1.0 - 1e-12 and all_minors_pos)

    if not productive:
        res_unprod = {
            "sectors": sectors,
            "n_sectors": m,
            "productive": False,
            "hawkins_simon_satisfied": False,
            "spectral_radius": spectral_radius,
            "leading_principal_minors": principal_minors,
            "gross_output": None,
            "leontief_inverse": None,
        }
        wit_unprod = {
            "verified": bool(pf_eig_res <= 1e-10 and (spectral_radius >= 1.0 - 1e-12 or not all_minors_pos)),
            "productive": False,
            "spectral_radius": spectral_radius,
            "perron_frobenius_eig_residual": pf_eig_res,
            "all_principal_minors_positive": all_minors_pos,
        }
        return res_unprod, wit_unprod, wit_unprod["verified"]

    # Exact Leontief inverse L = (I - A)^{-1}
    L = np.linalg.solve(im_a, eye_m)
    x = np.linalg.solve(im_a, d)

    # Independent residual checks
    inv_res_inf = float(np.max(np.abs(im_a @ L - eye_m)))
    eq_res_l2 = float(np.linalg.norm(im_a @ x - d, 2))
    eq_res_inf = float(np.max(np.abs(im_a @ x - d)))
    min_L = float(np.min(L))
    min_x = float(np.min(x))

    # Intermediate flows, value added, output & forward multipliers
    intermediate_flows = A * x[None, :]
    col_sums_a = np.sum(A, axis=0)
    value_added = (1.0 - col_sums_a) * x
    total_gdp_demand = float(np.sum(d))
    total_gdp_va = float(np.sum(value_added))
    gdp_identity_err = abs(total_gdp_va - total_gdp_demand)

    output_multipliers = np.sum(L, axis=0)
    forward_linkages = np.sum(L, axis=1)

    emp_block: dict[str, Any] | None = None
    if cfg.get("employment_coefficients") is not None:
        emp_c = _assert_1d_float_array(cfg["employment_coefficients"], "employment_coefficients", min_len=m, max_len=m, lo=0.0)
        emp_by_sector = emp_c * x
        emp_impact = emp_c @ L  # total jobs per unit final demand in sector j
        emp_type1 = [float(emp_impact[j] / emp_c[j]) if emp_c[j] > 0.0 else None for j in range(m)]
        emp_block = {
            "employment_coefficients": emp_c.tolist(),
            "employment_by_sector": emp_by_sector.tolist(),
            "total_employment": float(np.sum(emp_by_sector)),
            "employment_impact_per_unit_demand": emp_impact.tolist(),
            "type1_employment_multipliers": emp_type1,
        }

    shock_block: dict[str, Any] | None = None
    shock_res_l2 = 0.0
    if cfg.get("shock_delta_d") is not None:
        delta_d = _assert_1d_float_array(cfg["shock_delta_d"], "shock_delta_d", min_len=m, max_len=m)
        delta_x = L @ delta_d
        x_post = x + delta_x
        d_post = d + delta_d
        shock_res_l2 = float(np.linalg.norm(im_a @ delta_x - delta_d, 2))
        shock_block = {
            "delta_d": delta_d.tolist(),
            "delta_x": delta_x.tolist(),
            "post_shock_final_demand": d_post.tolist(),
            "post_shock_gross_output": x_post.tolist(),
            "total_output_change": float(np.sum(delta_x)),
            "shock_balance_residual_l2": shock_res_l2,
        }
        if emp_block is not None:
            emp_c = np.array(emp_block["employment_coefficients"], dtype=np.float64)
            shock_block["delta_employment_by_sector"] = (emp_c * delta_x).tolist()
            shock_block["total_employment_change"] = float(np.sum(emp_c * delta_x))

    scale_d = max(1.0, float(np.linalg.norm(d, 2)))
    scale_L = max(1.0, float(np.max(np.abs(L))))
    eq_ok = eq_res_l2 <= TOL_LEONTIEF * scale_d
    inv_ok = inv_res_inf <= TOL_LEONTIEF * scale_L * float(m)
    nonneg_ok = min_L >= -1e-12 and min_x >= -1e-12
    gdp_ok = gdp_identity_err <= 1e-10 * max(1.0, total_gdp_demand)
    shock_ok = shock_res_l2 <= TOL_LEONTIEF * max(1.0, float(np.linalg.norm(cfg["shock_delta_d"], 2)) if cfg.get("shock_delta_d") is not None else 1.0)
    verified = bool(eq_ok and inv_ok and nonneg_ok and gdp_ok and shock_ok and pf_eig_res <= 1e-10)

    res = {
        "sectors": sectors,
        "n_sectors": m,
        "productive": True,
        "hawkins_simon_satisfied": True,
        "spectral_radius": spectral_radius,
        "leading_principal_minors": principal_minors,
        "gross_output": x.tolist(),
        "total_gross_output": float(np.sum(x)),
        "final_demand": d.tolist(),
        "total_final_demand_gdp": total_gdp_demand,
        "value_added": value_added.tolist(),
        "total_value_added_gdp": total_gdp_va,
        "intermediate_flows": intermediate_flows.tolist(),
        "leontief_inverse": L.tolist(),
        "output_multipliers": output_multipliers.tolist(),
        "forward_linkages": forward_linkages.tolist(),
        "employment": emp_block,
        "shock_propagation": shock_block,
    }
    wit = {
        "verified": verified,
        "productive": True,
        "spectral_radius": spectral_radius,
        "perron_frobenius_eig_residual": pf_eig_res,
        "all_principal_minors_positive": all_minors_pos,
        "inverse_residual_inf": inv_res_inf,
        "balance_residual_l2": eq_res_l2,
        "balance_residual_inf": eq_res_inf,
        "min_leontief_inverse_entry": min_L,
        "min_gross_output_entry": min_x,
        "gdp_va_vs_demand_error": gdp_identity_err,
        "shock_balance_residual_l2": shock_res_l2,
    }
    return res, wit, verified


def _solve_is_lm_block(cfg: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any], bool]:
    _assert_allowed_keys(cfg, _ISLM_KEYS, "is_lm")
    C0 = _assert_strict_float(cfg.get("C0", 100.0), "is_lm.C0")
    c = _assert_strict_float(cfg.get("c", 0.75), "is_lm.c", lo=0.0, strictly_less_than=1.0)
    T0 = _assert_strict_float(cfg.get("T0", 0.0), "is_lm.T0")
    t = _assert_strict_float(cfg.get("t", 0.2), "is_lm.t", lo=0.0, strictly_less_than=1.0)
    I0 = _assert_strict_float(cfg.get("I0", 150.0), "is_lm.I0")
    b = _assert_strict_float(cfg.get("b", 10.0), "is_lm.b", lo=0.0)
    G = _assert_strict_float(cfg.get("G", 200.0), "is_lm.G", lo=0.0)
    NX0 = _assert_strict_float(cfg.get("NX0", 0.0), "is_lm.NX0")
    m = _assert_strict_float(cfg.get("m", 0.0), "is_lm.m", lo=0.0, strictly_less_than=1.0)
    M = _assert_strict_float(cfg.get("M", 500.0), "is_lm.M", strictly_positive=True)
    P = _assert_strict_float(cfg.get("P", 1.0), "is_lm.P", strictly_positive=True)
    k = _assert_strict_float(cfg.get("k", 0.5), "is_lm.k", strictly_positive=True)
    h = _assert_strict_float(cfg.get("h", 20.0), "is_lm.h", lo=0.0)

    is_slope_y = 1.0 - c * (1.0 - t) + m
    if is_slope_y <= 0.0:
        raise EconomicsOracleError("IS stability condition violated: 1 - c(1 - t) + m must be > 0.", code="UNSTABLE_IS")
    det = is_slope_y * h + b * k
    if det <= 1e-14:
        raise EconomicsOracleError("Singular IS-LM system (determinant <= 0).", code="SINGULAR_IS_LM")

    def _eval_eq(g_val: float, m_val: float, t0_val: float) -> dict[str, float]:
        a0 = C0 - c * t0_val + I0 + g_val + NX0
        real_m = m_val / P
        mat = np.array([[is_slope_y, b], [k, -h]], dtype=np.float64)
        rhs = np.array([a0, real_m], dtype=np.float64)
        sol = np.linalg.solve(mat, rhs)
        y_star = float(sol[0])
        r_star = float(sol[1])
        tax = t0_val + t * y_star
        cons = C0 + c * (y_star - tax)
        inv = I0 - b * r_star
        nx = NX0 - m * y_star
        md = k * y_star - h * r_star
        sp = y_star - tax - cons
        sg = tax - g_val
        return {
            "Y": y_star,
            "r": r_star,
            "C": cons,
            "T": tax,
            "I": inv,
            "G": g_val,
            "NX": nx,
            "real_money_supply": real_m,
            "money_demand": md,
            "private_saving": sp,
            "public_saving": sg,
            "autonomous_spending": a0,
        }

    eq = _eval_eq(G, M, T0)
    keynesian_mult = 1.0 / is_slope_y
    fiscal_mult = h / det
    monetary_mult = b / det

    is_res = abs(eq["Y"] - (eq["C"] + eq["I"] + eq["G"] + eq["NX"]))
    lm_res = abs(eq["money_demand"] - eq["real_money_supply"])
    si_res = abs((eq["private_saving"] + eq["public_saving"]) - (eq["I"] + eq["NX"]))

    policy_shock: dict[str, Any] | None = None
    shock_ok = True
    if any(key in cfg for key in ("delta_G", "delta_M", "delta_T0")):
        dG = _assert_strict_float(cfg.get("delta_G", 0.0), "is_lm.delta_G")
        dM = _assert_strict_float(cfg.get("delta_M", 0.0), "is_lm.delta_M")
        dT0 = _assert_strict_float(cfg.get("delta_T0", 0.0), "is_lm.delta_T0")
        if M + dM <= 0.0:
            raise EconomicsOracleError("Post-shock money supply M + delta_M must be > 0.", code="NON_POSITIVE_PARAM")
        eq1 = _eval_eq(G + dG, M + dM, T0 + dT0)
        dy_actual = eq1["Y"] - eq["Y"]
        dy_pred = fiscal_mult * (dG - c * dT0) + monetary_mult * (dM / P)
        crowding_out_i = eq1["I"] - eq["I"]
        shock_is_res = abs(eq1["Y"] - (eq1["C"] + eq1["I"] + eq1["G"] + eq1["NX"]))
        shock_lm_res = abs(eq1["money_demand"] - eq1["real_money_supply"])
        shock_ok = (
            abs(dy_actual - dy_pred) <= TOL_MACRO * max(1.0, abs(dy_actual))
            and shock_is_res <= TOL_MACRO * max(1.0, abs(eq1["Y"]))
            and shock_lm_res <= TOL_MACRO * max(1.0, abs(eq1["real_money_supply"]))
        )
        policy_shock = {
            "delta_G": dG,
            "delta_M": dM,
            "delta_T0": dT0,
            "post_shock_equilibrium": eq1,
            "delta_Y": dy_actual,
            "delta_r": eq1["r"] - eq["r"],
            "crowding_out_delta_I": crowding_out_i,
            "multiplier_prediction_error": abs(dy_actual - dy_pred),
        }

    verified = bool(
        is_res <= TOL_MACRO * max(1.0, abs(eq["Y"]))
        and lm_res <= TOL_MACRO * max(1.0, abs(eq["real_money_supply"]))
        and si_res <= TOL_MACRO * max(1.0, abs(eq["Y"]))
        and shock_ok
    )
    res = {
        "equilibrium": eq,
        "keynesian_cross_multiplier": keynesian_mult,
        "islm_fiscal_multiplier": fiscal_mult,
        "islm_monetary_multiplier": monetary_mult,
        "crowding_out_fraction": 1.0 - (fiscal_mult / keynesian_mult) if keynesian_mult > 0.0 else 0.0,
        "policy_shock": policy_shock,
    }
    wit = {
        "verified": verified,
        "is_goods_market_residual": is_res,
        "lm_money_market_residual": lm_res,
        "saving_investment_residual": si_res,
        "shock_verified": shock_ok,
    }
    return res, wit, verified


def _solve_solow_swan_block(cfg: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any], bool]:
    _assert_allowed_keys(cfg, _SOLOW_KEYS, "solow_swan")
    alpha = _assert_strict_float(cfg.get("alpha", 1.0 / 3.0), "solow_swan.alpha", lo=1e-6, strictly_less_than=1.0)
    s = _assert_strict_float(cfg.get("savings_rate", cfg.get("s", 0.25)), "solow_swan.savings_rate", lo=1e-6, strictly_less_than=1.0)
    n_g = _assert_strict_float(cfg.get("population_growth", cfg.get("n", 0.01)), "solow_swan.population_growth", lo=0.0, hi=0.5)
    g = _assert_strict_float(cfg.get("tech_growth", cfg.get("g", 0.02)), "solow_swan.tech_growth", lo=0.0, hi=0.5)
    delta = _assert_strict_float(cfg.get("depreciation", cfg.get("delta", 0.05)), "solow_swan.depreciation", strictly_positive=True, hi=1.0)
    A = _assert_strict_float(cfg.get("tfp", cfg.get("A", 1.0)), "solow_swan.tfp", strictly_positive=True)

    eff_depr = n_g + g + delta
    k_star = (s * A / eff_depr) ** (1.0 / (1.0 - alpha))
    y_star = A * (k_star ** alpha)
    i_star = s * y_star
    breakeven_star = eff_depr * k_star
    c_star = (1.0 - s) * y_star
    mpk_star = alpha * A * (k_star ** (alpha - 1.0))
    k_y_ratio = k_star / y_star

    # Golden Rule: MPK(k_gold) == n + g + delta => s_gold == alpha
    s_gold = alpha
    k_gold = (alpha * A / eff_depr) ** (1.0 / (1.0 - alpha))
    y_gold = A * (k_gold ** alpha)
    c_gold = (1.0 - s_gold) * y_gold
    mpk_gold = alpha * A * (k_gold ** (alpha - 1.0))

    dynamically_efficient = bool(s <= s_gold + 1e-12)
    conv_speed = (1.0 - alpha) * eff_depr
    half_life = math.log(2.0) / conv_speed

    # Optional continuous-time exact Bernoulli ODE transition path:
    # dk/dt = s A k^alpha - eff_depr * k => u(t) = k(t)^(1-alpha) solves linear ODE
    transition: dict[str, Any] | None = None
    ode_max_err = 0.0
    if "initial_k" in cfg:
        k0 = _assert_strict_float(cfg["initial_k"], "solow_swan.initial_k", strictly_positive=True)
        horizon = _assert_strict_int(cfg.get("horizon", 30), "solow_swan.horizon", lo=1, hi=MAX_SOLOW_HORIZON)
        u_star = k_star ** (1.0 - alpha)
        u0 = k0 ** (1.0 - alpha)
        times = list(range(horizon + 1))
        k_path = []
        y_path = []
        for t_step in times:
            u_t = u_star + (u0 - u_star) * math.exp(-conv_speed * float(t_step))
            k_t = u_t ** (1.0 / (1.0 - alpha))
            y_t = A * (k_t ** alpha)
            k_path.append(k_t)
            y_path.append(y_t)
            # Analytic dk/dt from closed form vs RHS of Solow ODE
            du_dt = -conv_speed * (u0 - u_star) * math.exp(-conv_speed * float(t_step))
            dk_dt_analytic = (1.0 / (1.0 - alpha)) * (u_t ** (alpha / (1.0 - alpha))) * du_dt
            dk_dt_ode = s * y_t - eff_depr * k_t
            ode_max_err = max(ode_max_err, abs(dk_dt_analytic - dk_dt_ode))
        transition = {
            "initial_k": k0,
            "horizon": horizon,
            "times": times,
            "k_path": k_path,
            "y_path": y_path,
            "final_gap_to_steady_state": abs(k_path[-1] - k_star),
            "ode_max_residual": ode_max_err,
        }

    # Independent witnesses
    inv_depr_err = abs(i_star - breakeven_star)
    gold_foc_err = abs(mpk_gold - eff_depr)
    s_gold_err = abs(s_gold - alpha)
    gold_dom_ok = c_gold >= c_star - 1e-11 * max(1.0, c_gold)
    ky_id_err = abs(k_y_ratio - (s / eff_depr))

    verified = bool(
        inv_depr_err <= TOL_MACRO * max(1.0, i_star)
        and gold_foc_err <= TOL_MACRO * max(1.0, eff_depr)
        and s_gold_err <= 1e-15
        and gold_dom_ok
        and ky_id_err <= TOL_MACRO * max(1.0, k_y_ratio)
        and ode_max_err <= 1e-10 * max(1.0, i_star)
    )
    res = {
        "parameters": {"alpha": alpha, "savings_rate": s, "n": n_g, "g": g, "delta": delta, "tfp": A, "effective_depreciation": eff_depr},
        "steady_state": {
            "k_star": k_star,
            "y_star": y_star,
            "c_star": c_star,
            "investment_star": i_star,
            "breakeven_investment": breakeven_star,
            "mpk_star": mpk_star,
            "capital_output_ratio": k_y_ratio,
        },
        "golden_rule": {
            "s_gold": s_gold,
            "k_gold": k_gold,
            "y_gold": y_gold,
            "c_gold": c_gold,
            "mpk_gold": mpk_gold,
            "consumption_gap": c_gold - c_star,
        },
        "dynamically_efficient": dynamically_efficient,
        "convergence_speed": conv_speed,
        "half_life_periods": half_life,
        "transition_path": transition,
    }
    wit = {
        "verified": verified,
        "investment_equals_depreciation_residual": inv_depr_err,
        "golden_rule_mpk_residual": gold_foc_err,
        "s_gold_equals_alpha_error": s_gold_err,
        "golden_rule_dominates_consumption": gold_dom_ok,
        "capital_output_identity_error": ky_id_err,
        "ode_transition_max_residual": ode_max_err,
    }
    return res, wit, verified


def solve_leontief_input_output_and_macro(params: Mapping[str, Any]) -> dict[str, Any]:
    _assert_allowed_keys(params, _MACRO_ALLOWED_KEYS, "leontief_input_output_and_macro")
    result: dict[str, Any] = {}
    witness_blocks: dict[str, Any] = {}
    all_ok = True

    # Support flat Leontief params or nested "leontief" block
    leontief_cfg = params.get("leontief")
    if leontief_cfg is None and ("A" in params or "technical_coefficients" in params):
        leontief_cfg = {k: params[k] for k in _LEONTIEF_KEYS if k in params}

    if leontief_cfg is not None:
        if not isinstance(leontief_cfg, Mapping):
            raise EconomicsOracleError("Parameter 'leontief' must be a JSON object.", code="INVALID_TYPE")
        l_res, l_wit, l_ok = _solve_leontief_block(leontief_cfg)
        result["leontief"] = l_res
        witness_blocks["leontief"] = l_wit
        all_ok = all_ok and l_ok

    if params.get("is_lm") is not None:
        if not isinstance(params["is_lm"], Mapping):
            raise EconomicsOracleError("Parameter 'is_lm' must be a JSON object.", code="INVALID_TYPE")
        i_res, i_wit, i_ok = _solve_is_lm_block(params["is_lm"])
        result["is_lm"] = i_res
        witness_blocks["is_lm"] = i_wit
        all_ok = all_ok and i_ok

    if params.get("solow_swan") is not None:
        if not isinstance(params["solow_swan"], Mapping):
            raise EconomicsOracleError("Parameter 'solow_swan' must be a JSON object.", code="INVALID_TYPE")
        s_res, s_wit, s_ok = _solve_solow_swan_block(params["solow_swan"])
        result["solow_swan"] = s_res
        witness_blocks["solow_swan"] = s_wit
        all_ok = all_ok and s_ok

    if not result:
        raise EconomicsOracleError(
            "Action 'leontief_input_output_and_macro' requires at least one of 'leontief' (or 'A'+'d'), 'is_lm', or 'solow_swan'.",
            code="MISSING_PARAM",
        )

    witness = _attach_witness_digest({"verified": all_ok, "subsystems": witness_blocks})
    return _seal_action_response(
        action="leontief_input_output_and_macro",
        result=result,
        witness=witness,
        ok=all_ok,
        certificate_verified=all_ok,
    )


# ---------------------------------------------------------------------------
# 5. Action 3: Supply Chain (EOQ/EPQ/Discounts, Newsvendor, (Q,R), Bullwhip)
# ---------------------------------------------------------------------------

_SC_ALLOWED_KEYS = frozenset({"eoq", "newsvendor", "qr_policy", "bullwhip"})
_EOQ_KEYS = frozenset(
    {
        "demand",
        "ordering_cost",
        "holding_cost",
        "holding_rate",
        "unit_cost",
        "production_rate",
        "price_breaks",
        "discount_type",
    }
)
_NEWSVENDOR_KEYS = frozenset(
    {"selling_price", "unit_cost", "salvage_value", "goodwill_penalty", "demand_mean", "demand_std"}
)
_QR_KEYS = frozenset(
    {
        "demand_mean",
        "demand_std",
        "lead_time_mean",
        "lead_time_std",
        "periods_per_year",
        "ordering_cost",
        "holding_cost",
        "target_csl",
        "target_fill_rate",
        "backorder_cost",
    }
)
_BULLWHIP_KEYS = frozenset({"lead_time", "lead_times", "ma_window", "p", "ar1_rho", "rho"})


def _std_normal_loss(z: float) -> float:
    """Standard normal linear loss function L(z) = E[(Z - z)^+] = phi(z) - z*(1 - Phi(z))."""
    return float(stats.norm.pdf(z) - z * stats.norm.sf(z))


def _solve_eoq_block(cfg: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any], bool]:
    _assert_allowed_keys(cfg, _EOQ_KEYS, "eoq")
    D = _assert_strict_float(cfg.get("demand"), "eoq.demand", strictly_positive=True)
    K = _assert_strict_float(cfg.get("ordering_cost"), "eoq.ordering_cost", strictly_positive=True)
    unit_cost = _assert_strict_float(cfg.get("unit_cost", 0.0), "eoq.unit_cost", lo=0.0)
    has_h = cfg.get("holding_cost") is not None
    has_ir = cfg.get("holding_rate") is not None
    if not has_h and not has_ir:
        raise EconomicsOracleError("EOQ requires either 'holding_cost' or 'holding_rate'.", code="MISSING_PARAM")
    h_fixed = _assert_strict_float(cfg["holding_cost"], "eoq.holding_cost", strictly_positive=True) if has_h else None
    holding_rate = _assert_strict_float(cfg["holding_rate"], "eoq.holding_rate", strictly_positive=True) if has_ir else None

    # Finite production rate (EPQ)
    prod_rate: float | None = None
    gamma = 1.0
    if cfg.get("production_rate") is not None:
        prod_rate = _assert_strict_float(cfg["production_rate"], "eoq.production_rate", strictly_positive=True)
        if prod_rate <= D:
            raise EconomicsOracleError(
                f"EPQ requires production_rate ({prod_rate}) > demand ({D}).",
                code="INVALID_PRODUCTION_RATE",
            )
        gamma = 1.0 - D / prod_rate

    raw_breaks = cfg.get("price_breaks")
    if raw_breaks is None:
        # Pure EOQ / EPQ without discounts
        if h_fixed is not None:
            h = h_fixed
        else:
            if unit_cost <= 0.0:
                raise EconomicsOracleError("EOQ with 'holding_rate' requires strictly positive 'unit_cost'.", code="MISSING_PARAM")
            assert holding_rate is not None
            h = holding_rate * unit_cost

        q_star = math.sqrt(2.0 * D * K / (h * gamma))
        c_ord = K * D / q_star
        c_hold = 0.5 * h * gamma * q_star
        c_purch = unit_cost * D
        total_rel_cost = c_ord + c_hold
        total_annual_cost = c_purch + total_rel_cost

        # KKT derivative & convexity checks
        d1 = -K * D / (q_star * q_star) + 0.5 * h * gamma
        d2 = 2.0 * K * D / (q_star ** 3)
        balance_err = abs(c_ord - c_hold)
        closed_form_err = abs(total_rel_cost - math.sqrt(2.0 * D * K * h * gamma))

        eps_q = 1e-4 * q_star
        tc_minus = c_purch + K * D / (q_star - eps_q) + 0.5 * h * gamma * (q_star - eps_q)
        tc_plus = c_purch + K * D / (q_star + eps_q) + 0.5 * h * gamma * (q_star + eps_q)
        local_min_ok = (tc_minus > total_annual_cost) and (tc_plus > total_annual_cost)

        verified = bool(
            abs(d1) <= TOL_KKT * max(1.0, h * gamma)
            and d2 > 0.0
            and balance_err <= 1e-10 * max(1.0, total_rel_cost)
            and closed_form_err <= 1e-10 * max(1.0, total_rel_cost)
            and local_min_ok
        )
        res = {
            "model": "epq" if prod_rate is not None else "eoq",
            "demand": D,
            "ordering_cost": K,
            "holding_cost": h,
            "production_rate": prod_rate,
            "epq_factor_gamma": gamma,
            "optimal_quantity": q_star,
            "max_inventory_level": q_star * gamma,
            "cycle_time": q_star / D,
            "orders_per_year": D / q_star,
            "ordering_cost_annual": c_ord,
            "holding_cost_annual": c_hold,
            "purchase_cost_annual": c_purch,
            "total_relevant_cost": total_rel_cost,
            "total_annual_cost": total_annual_cost,
        }
        wit = {
            "verified": verified,
            "kkt_first_derivative": d1,
            "kkt_second_derivative": d2,
            "ordering_equals_holding_error": balance_err,
            "closed_form_cost_error": closed_form_err,
            "strict_local_minimum": local_min_ok,
        }
        return res, wit, verified

    # Quantity discounts (all-units or incremental)
    discount_type = _assert_nonempty_str(cfg.get("discount_type", "all_units"), "eoq.discount_type", max_len=32).lower()
    if discount_type not in ("all_units", "incremental"):
        raise EconomicsOracleError("Parameter 'discount_type' must be 'all_units' or 'incremental'.", code="INVALID_METHOD")
    if not isinstance(raw_breaks, (list, tuple)) or len(raw_breaks) < 2 or len(raw_breaks) > MAX_PRICE_BREAKS:
        raise EconomicsOracleError(
            f"Parameter 'price_breaks' must contain between 2 and {MAX_PRICE_BREAKS} tiers.",
            code="INVALID_DIMENSIONS",
        )

    tiers: list[tuple[float, float]] = []
    for idx, br in enumerate(raw_breaks):
        if not isinstance(br, Mapping):
            raise EconomicsOracleError(f"price_breaks[{idx}] must be an object.", code="INVALID_TYPE")
        _assert_allowed_keys(br, frozenset({"min_qty", "unit_price"}), f"price_breaks[{idx}]")
        mq = _assert_strict_float(br.get("min_qty"), f"price_breaks[{idx}].min_qty", lo=0.0)
        up = _assert_strict_float(br.get("unit_price"), f"price_breaks[{idx}].unit_price", strictly_positive=True)
        tiers.append((mq, up))
    tiers.sort(key=lambda pair: pair[0])
    if tiers[0][0] != 0.0:
        raise EconomicsOracleError("First quantity-discount tier must start at min_qty == 0.", code="INVALID_PRICE_BREAKS")
    for idx in range(1, len(tiers)):
        if tiers[idx][0] <= tiers[idx - 1][0]:
            raise EconomicsOracleError("Quantity-discount 'min_qty' thresholds must be strictly increasing.", code="INVALID_PRICE_BREAKS")
        if tiers[idx][1] > tiers[idx - 1][1] + 1e-12:
            raise EconomicsOracleError("Quantity-discount 'unit_price' must be non-increasing across tiers.", code="INVALID_PRICE_BREAKS")

    evaluated_tiers: list[dict[str, Any]] = []
    best_cand: dict[str, Any] | None = None

    if discount_type == "all_units":
        for j, (q_lo, c_j) in enumerate(tiers):
            q_hi = tiers[j + 1][0] if j + 1 < len(tiers) else float("inf")
            h_j = h_fixed if h_fixed is not None else float(holding_rate) * c_j  # type: ignore[arg-type]
            q_unc = math.sqrt(2.0 * D * K / (h_j * gamma))

            def _tac_all(q_val: float, c_unit: float = c_j, h_unit: float = h_j) -> float:
                return c_unit * D + K * D / q_val + 0.5 * h_unit * gamma * q_val

            def _dtac_all(q_val: float, h_unit: float = h_j) -> float:
                return -K * D / (q_val * q_val) + 0.5 * h_unit * gamma

            if q_lo <= q_unc < q_hi:
                q_real = q_unc
                kkt_mode = "interior_stationary"
            elif q_unc < q_lo:
                q_real = q_lo
                kkt_mode = "lower_breakpoint_binding"
            else:
                # q_unc >= q_hi: strictly decreasing on [q_lo, q_hi), dominated by tier j+1 at q_hi
                q_real = None
                kkt_mode = "dominated_by_higher_tier"

            tier_info: dict[str, Any] = {
                "tier_index": j,
                "min_qty": q_lo,
                "max_qty": None if math.isinf(q_hi) else q_hi,
                "unit_price": c_j,
                "holding_cost": h_j,
                "unconstrained_eoq": q_unc,
                "realizable_qty": q_real,
                "kkt_regime": kkt_mode,
                "total_annual_cost": _tac_all(q_real) if q_real is not None else None,
                "kkt_first_derivative": _dtac_all(q_real) if q_real is not None else None,
            }
            evaluated_tiers.append(tier_info)
            if q_real is not None:
                if best_cand is None or tier_info["total_annual_cost"] < best_cand["total_annual_cost"]:
                    best_cand = tier_info
    else:
        # Incremental quantity discounts
        cum_fixed = 0.0
        for j, (q_lo, c_j) in enumerate(tiers):
            if j > 0:
                prev_q, prev_c = tiers[j - 1]
                cum_fixed += prev_c * (q_lo - prev_q)
            q_hi = tiers[j + 1][0] if j + 1 < len(tiers) else float("inf")
            r_j = cum_fixed - c_j * q_lo  # >= 0
            # Average unit cost at Q is c_j + r_j / Q
            if h_fixed is not None:
                # TAC(Q) = (c_j + r_j/Q)*D + K*D/Q + 0.5*h_fixed*gamma*Q
                h_eff = h_fixed
                const_hold_shift = 0.0
            else:
                assert holding_rate is not None
                # TAC(Q) = c_j*D + (K + r_j)*D/Q + 0.5*I*gamma*(c_j*Q + r_j)
                h_eff = holding_rate * c_j
                const_hold_shift = 0.5 * holding_rate * gamma * r_j

            k_eff = K + r_j
            q_unc = math.sqrt(2.0 * D * k_eff / (h_eff * gamma))

            def _tac_inc(
                q_val: float,
                c_u: float = c_j,
                k_e: float = k_eff,
                h_e: float = h_eff,
                shift: float = const_hold_shift,
            ) -> float:
                return c_u * D + k_e * D / q_val + 0.5 * h_e * gamma * q_val + shift

            def _dtac_inc(q_val: float, k_e: float = k_eff, h_e: float = h_eff) -> float:
                return -k_e * D / (q_val * q_val) + 0.5 * h_e * gamma

            if q_lo < q_unc < q_hi or (q_lo == 0.0 and q_unc < q_hi):
                q_real = q_unc
                kkt_mode = "interior_stationary"
            else:
                q_real = None
                kkt_mode = "outside_tier_domain"

            tier_info = {
                "tier_index": j,
                "min_qty": q_lo,
                "max_qty": None if math.isinf(q_hi) else q_hi,
                "marginal_unit_price": c_j,
                "effective_setup_cost": k_eff,
                "holding_cost_marginal": h_eff,
                "unconstrained_eoq": q_unc,
                "realizable_qty": q_real,
                "kkt_regime": kkt_mode,
                "total_annual_cost": _tac_inc(q_real) if q_real is not None else None,
                "kkt_first_derivative": _dtac_inc(q_real) if q_real is not None else None,
            }
            evaluated_tiers.append(tier_info)
            if q_real is not None:
                if best_cand is None or tier_info["total_annual_cost"] < best_cand["total_annual_cost"]:
                    best_cand = tier_info

    if best_cand is None:
        raise EconomicsOracleError("No realizable optimal quantity found across discount tiers.", code="NO_FEASIBLE_TIER")

    # Verify winning KKT condition & global tier dominance
    win_d1 = float(best_cand["kkt_first_derivative"])
    if best_cand["kkt_regime"] == "interior_stationary":
        kkt_ok = abs(win_d1) <= TOL_KKT * max(1.0, float(best_cand.get("holding_cost", best_cand.get("holding_cost_marginal", 1.0))))
    else:
        # Left boundary minimum on strictly convex tier requires d(TAC)/dQ >= 0 at q_lo
        kkt_ok = win_d1 >= -TOL_KKT

    win_cost = float(best_cand["total_annual_cost"])
    dominates_all = all(
        (t["total_annual_cost"] is None or float(t["total_annual_cost"]) >= win_cost - 1e-10 * max(1.0, win_cost))
        for t in evaluated_tiers
    )
    verified = bool(kkt_ok and dominates_all)

    res = {
        "model": f"{'epq' if prod_rate is not None else 'eoq'}_{discount_type}_discounts",
        "discount_type": discount_type,
        "demand": D,
        "ordering_cost": K,
        "production_rate": prod_rate,
        "epq_factor_gamma": gamma,
        "optimal_tier_index": best_cand["tier_index"],
        "optimal_quantity": best_cand["realizable_qty"],
        "optimal_unit_price": best_cand.get("unit_price", best_cand.get("marginal_unit_price")),
        "total_annual_cost": win_cost,
        "kkt_regime": best_cand["kkt_regime"],
        "evaluated_tiers": evaluated_tiers,
    }
    wit = {
        "verified": verified,
        "winning_kkt_first_derivative": win_d1,
        "winning_kkt_regime": best_cand["kkt_regime"],
        "kkt_ok": kkt_ok,
        "dominates_all_realizable_tiers": dominates_all,
    }
    return res, wit, verified


def _solve_newsvendor_block(cfg: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any], bool]:
    _assert_allowed_keys(cfg, _NEWSVENDOR_KEYS, "newsvendor")
    p = _assert_strict_float(cfg.get("selling_price"), "newsvendor.selling_price", strictly_positive=True)
    c = _assert_strict_float(cfg.get("unit_cost"), "newsvendor.unit_cost", strictly_positive=True)
    s = _assert_strict_float(cfg.get("salvage_value", 0.0), "newsvendor.salvage_value")
    g_pen = _assert_strict_float(cfg.get("goodwill_penalty", 0.0), "newsvendor.goodwill_penalty", lo=0.0)
    mu = _assert_strict_float(cfg.get("demand_mean"), "newsvendor.demand_mean", strictly_positive=True)
    sigma = _assert_strict_float(cfg.get("demand_std"), "newsvendor.demand_std", strictly_positive=True)

    c_u = p - c + g_pen
    c_o = c - s
    if c_u <= 0.0:
        raise EconomicsOracleError("Newsvendor requires underage cost p - c + g > 0.", code="INVALID_NEWV_COSTS")
    if c_o <= 0.0:
        raise EconomicsOracleError("Newsvendor requires overage cost c - s > 0 (salvage < unit_cost).", code="INVALID_NEWV_COSTS")

    cr = c_u / (c_u + c_o)
    z_star = float(stats.norm.ppf(cr))
    q_star = mu + z_star * sigma
    phi_z = float(stats.norm.pdf(z_star))
    cdf_z = float(stats.norm.cdf(z_star))
    loss_z = _std_normal_loss(z_star)

    exp_shortage = sigma * loss_z
    exp_sales = mu - exp_shortage
    exp_leftover = q_star - exp_sales

    # Method 1: direct accounting
    exp_profit_acct = p * exp_sales + s * exp_leftover - c * q_star - g_pen * exp_shortage
    # Method 2: exact optimal closed-form identity E[Pi(Q*)] = (p - c)*mu - (c_u + c_o)*sigma*phi(z*)
    exp_profit_closed = (p - c) * mu - (c_u + c_o) * sigma * phi_z
    # Method 3: independent Gauss-Kronrod quadrature over [-10*sigma, +10*sigma]
    def _profit_integrand(z_val: float) -> float:
        d_val = mu + sigma * z_val
        sales = min(d_val, q_star)
        leftover = max(q_star - d_val, 0.0)
        shortage = max(d_val - q_star, 0.0)
        prof = p * sales + s * leftover - c * q_star - g_pen * shortage
        return prof * float(stats.norm.pdf(z_val))

    quad_profit, _ = integrate.quad(_profit_integrand, -10.0, 10.0, epsabs=1e-10, epsrel=1e-10, limit=100)

    # KKT derivatives: dE[Pi]/dQ = c_u*(1 - F(Q)) - c_o*F(Q) = 0, d2E[Pi]/dQ2 = -(c_u+c_o)*f(Q) < 0
    kkt_d1 = c_u * (1.0 - cdf_z) - c_o * cdf_z
    kkt_d2 = -(c_u + c_o) * (phi_z / sigma)

    # Perturbation optimality check
    def _eval_profit(q_val: float) -> float:
        zv = (q_val - mu) / sigma
        sh = sigma * _std_normal_loss(zv)
        sa = mu - sh
        lo_v = q_val - sa
        return p * sa + s * lo_v - c * q_val - g_pen * sh

    dq = 1e-3 * sigma
    prof_minus = _eval_profit(q_star - dq)
    prof_plus = _eval_profit(q_star + dq)
    strict_max_ok = (prof_minus < exp_profit_acct) and (prof_plus < exp_profit_acct)

    closed_parity_err = abs(exp_profit_acct - exp_profit_closed)
    quad_parity_err = abs(exp_profit_acct - float(quad_profit))
    scale_p = max(1.0, abs(exp_profit_acct))

    verified = bool(
        abs(kkt_d1) <= 1e-11 * (c_u + c_o)
        and kkt_d2 < 0.0
        and abs(cdf_z - cr) <= 1e-12
        and closed_parity_err <= 1e-11 * scale_p
        and quad_parity_err <= 1e-7 * scale_p
        and strict_max_ok
    )
    res = {
        "selling_price": p,
        "unit_cost": c,
        "salvage_value": s,
        "goodwill_penalty": g_pen,
        "underage_cost": c_u,
        "overage_cost": c_o,
        "critical_fractile": cr,
        "optimal_z": z_star,
        "optimal_order_quantity": q_star,
        "normal_loss_L_z": loss_z,
        "in_stock_probability_type1": cdf_z,
        "stockout_probability": 1.0 - cdf_z,
        "fill_rate_type2": 1.0 - exp_shortage / mu,
        "expected_sales": exp_sales,
        "expected_shortage": exp_shortage,
        "expected_leftover": exp_leftover,
        "expected_profit": exp_profit_acct,
        "expected_profit_closed_form": exp_profit_closed,
        "expected_profit_quadrature": float(quad_profit),
    }
    wit = {
        "verified": verified,
        "kkt_first_derivative": kkt_d1,
        "kkt_second_derivative": kkt_d2,
        "cdf_minus_critical_fractile": abs(cdf_z - cr),
        "closed_form_profit_error": closed_parity_err,
        "quadrature_profit_error": quad_parity_err,
        "strict_local_maximum": strict_max_ok,
    }
    return res, wit, verified


def _solve_qr_policy_block(cfg: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any], bool]:
    _assert_allowed_keys(cfg, _QR_KEYS, "qr_policy")
    mu_d = _assert_strict_float(cfg.get("demand_mean"), "qr_policy.demand_mean", strictly_positive=True)
    sig_d = _assert_strict_float(cfg.get("demand_std"), "qr_policy.demand_std", lo=0.0)
    mu_l = _assert_strict_float(cfg.get("lead_time_mean"), "qr_policy.lead_time_mean", strictly_positive=True)
    sig_l = _assert_strict_float(cfg.get("lead_time_std", 0.0), "qr_policy.lead_time_std", lo=0.0)
    periods_per_year = _assert_strict_float(cfg.get("periods_per_year", 365.0), "qr_policy.periods_per_year", strictly_positive=True)
    K = _assert_strict_float(cfg.get("ordering_cost"), "qr_policy.ordering_cost", strictly_positive=True)
    h = _assert_strict_float(cfg.get("holding_cost"), "qr_policy.holding_cost", strictly_positive=True)

    d_annual = mu_d * periods_per_year
    mu_dl = mu_d * mu_l
    var_dl = mu_l * (sig_d ** 2) + (mu_d ** 2) * (sig_l ** 2)
    if var_dl <= 0.0:
        raise EconomicsOracleError("Continuous-review (Q, R) requires positive lead-time demand variance.", code="ZERO_VARIANCE")
    sig_dl = math.sqrt(var_dl)

    has_csl = cfg.get("target_csl") is not None
    has_fill = cfg.get("target_fill_rate") is not None
    has_bo = cfg.get("backorder_cost") is not None
    spec_count = int(has_csl) + int(has_fill) + int(has_bo)
    if spec_count != 1:
        raise EconomicsOracleError(
            "qr_policy requires exactly ONE of 'target_csl', 'target_fill_rate', or 'backorder_cost'.",
            code="AMBIGUOUS_OR_MISSING_SERVICE_CRITERION",
        )

    q_eoq = math.sqrt(2.0 * d_annual * K / h)
    iterations = 0
    kkt_dq = 0.0
    kkt_dr = 0.0
    hess_det = 0.0
    criterion = ""

    if has_csl:
        criterion = "type1_csl"
        alpha = _assert_strict_float(cfg["target_csl"], "qr_policy.target_csl", lo=1e-6, strictly_less_than=1.0)
        q_star = q_eoq
        z_star = float(stats.norm.ppf(alpha))
        r_star = mu_dl + z_star * sig_dl
        n_r = sig_dl * _std_normal_loss(z_star)
        csl = float(stats.norm.cdf(z_star))
        fill_rate = 1.0 - n_r / q_star
        ss = z_star * sig_dl
        total_cost = K * d_annual / q_star + h * (0.5 * q_star + ss)
        kkt_dq = -K * d_annual / (q_star ** 2) + 0.5 * h
        target_err = abs(csl - alpha)
        verified = bool(target_err <= 1e-12 and abs(kkt_dq) <= TOL_KKT * max(1.0, h))
    elif has_fill:
        criterion = "type2_fill_rate"
        beta = _assert_strict_float(cfg["target_fill_rate"], "qr_policy.target_fill_rate", lo=1e-6, strictly_less_than=1.0)
        q_star = q_eoq
        target_loss = (1.0 - beta) * q_star / sig_dl

        # L(z) is strictly decreasing from +inf (as z -> -inf) to 0 (as z -> +inf)
        z_lo = -12.0
        while _std_normal_loss(z_lo) < target_loss and z_lo > -1000.0:
            z_lo *= 2.0
        z_hi = 12.0
        while _std_normal_loss(z_hi) > target_loss and z_hi < 40.0:
            z_hi += 4.0
        if _std_normal_loss(z_lo) < target_loss or _std_normal_loss(z_hi) > target_loss:
            raise EconomicsOracleError("Target fill rate cannot be bracketed for normal loss inversion.", code="BRACKET_FAILED")
        z_star = float(optimize.brentq(lambda z: _std_normal_loss(z) - target_loss, z_lo, z_hi, xtol=1e-14, rtol=1e-14))
        r_star = mu_dl + z_star * sig_dl
        n_r = sig_dl * _std_normal_loss(z_star)
        csl = float(stats.norm.cdf(z_star))
        fill_rate = 1.0 - n_r / q_star
        ss = z_star * sig_dl
        total_cost = K * d_annual / q_star + h * (0.5 * q_star + ss)
        kkt_dq = -K * d_annual / (q_star ** 2) + 0.5 * h
        target_err = abs(fill_rate - beta)
        verified = bool(target_err <= 1e-11 and abs(kkt_dq) <= TOL_KKT * max(1.0, h))
    else:
        criterion = "hadley_whitin_backorder"
        p_b = _assert_strict_float(cfg["backorder_cost"], "qr_policy.backorder_cost", strictly_positive=True)
        # Check existence condition: h * Q_EOQ / (p_b * D) < 1
        if h * q_eoq / (p_b * d_annual) >= 1.0 - 1e-9:
            raise EconomicsOracleError(
                "Hadley-Whitin (Q, R) optimum does not exist: backorder cost p_b is too small relative to h*Q_EOQ/D.",
                code="NO_INTERIOR_QR_OPTIMUM",
            )
        q_cur = q_eoq
        z_cur = 0.0
        for it in range(1, 300):
            iterations = it
            sf_target = h * q_cur / (p_b * d_annual)
            if sf_target >= 1.0:
                raise EconomicsOracleError("Hadley-Whitin iteration diverged (p_b too small).", code="NO_INTERIOR_QR_OPTIMUM")
            z_new = float(stats.norm.isf(sf_target))
            n_r_new = sig_dl * _std_normal_loss(z_new)
            q_new = math.sqrt(2.0 * d_annual * (K + p_b * n_r_new) / h)
            if abs(q_new - q_cur) <= 1e-13 * max(1.0, q_cur) and abs(z_new - z_cur) <= 1e-13:
                q_cur, z_cur = q_new, z_new
                break
            q_cur, z_cur = q_new, z_new

        q_star = q_cur
        z_star = z_cur
        r_star = mu_dl + z_star * sig_dl
        n_r = sig_dl * _std_normal_loss(z_star)
        csl = float(stats.norm.cdf(z_star))
        fill_rate = 1.0 - n_r / q_star
        ss = z_star * sig_dl
        total_cost = K * d_annual / q_star + h * (0.5 * q_star + ss) + p_b * d_annual * n_r / q_star

        # Exact 2D KKT partial derivatives of G(Q, R)
        kkt_dq = -d_annual * (K + p_b * n_r) / (q_star ** 2) + 0.5 * h
        kkt_dr = h - (p_b * d_annual / q_star) * float(stats.norm.sf(z_star))
        # Exact 2D Hessian of G(Q, R)
        g_qq = 2.0 * d_annual * (K + p_b * n_r) / (q_star ** 3)
        g_rr = (p_b * d_annual / q_star) * (float(stats.norm.pdf(z_star)) / sig_dl)
        g_qr = (p_b * d_annual / (q_star ** 2)) * float(stats.norm.sf(z_star))
        hess_det = g_qq * g_rr - g_qr * g_qr
        target_err = 0.0
        verified = bool(
            abs(kkt_dq) <= TOL_KKT * max(1.0, h)
            and abs(kkt_dr) <= TOL_KKT * max(1.0, h)
            and g_qq > 0.0
            and hess_det > 0.0
        )

    res = {
        "criterion": criterion,
        "annual_demand": d_annual,
        "lead_time_demand_mean": mu_dl,
        "lead_time_demand_variance": var_dl,
        "lead_time_demand_std": sig_dl,
        "eoq_baseline": q_eoq,
        "optimal_Q": q_star,
        "reorder_point_R": r_star,
        "safety_stock": ss,
        "safety_factor_z": z_star,
        "expected_shortage_per_cycle": n_r,
        "achieved_type1_csl": csl,
        "achieved_type2_fill_rate": fill_rate,
        "expected_annual_total_cost": total_cost,
        "iterations": iterations,
    }
    wit = {
        "verified": verified,
        "lead_time_variance_identity_error": abs(var_dl - (mu_l * sig_d * sig_d + mu_d * mu_d * sig_l * sig_l)),
        "kkt_dG_dQ": kkt_dq,
        "kkt_dG_dR": kkt_dr,
        "hessian_determinant": hess_det,
        "service_target_error": target_err,
    }
    return res, wit, verified


def _solve_bullwhip_block(cfg: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any], bool]:
    """Chen-Drezner-Ryan-Simchi-Levi (2000) single-stage & multi-echelon bullwhip bound."""
    _assert_allowed_keys(cfg, _BULLWHIP_KEYS, "bullwhip")
    p = _assert_strict_int(cfg.get("ma_window", cfg.get("p")), "bullwhip.ma_window", lo=1, hi=MAX_BULLWHIP_P)
    rho = _assert_strict_float(cfg.get("ar1_rho", cfg.get("rho", 0.0)), "bullwhip.ar1_rho", lo=-0.999999, hi=0.999999)

    if "lead_times" in cfg:
        lt_arr = _assert_1d_float_array(cfg["lead_times"], "bullwhip.lead_times", min_len=1, max_len=MAX_BULLWHIP_STAGES, strictly_positive=True)
        lead_times = [float(x) for x in lt_arr]
    elif "lead_time" in cfg:
        lead_times = [_assert_strict_float(cfg["lead_time"], "bullwhip.lead_time", strictly_positive=True)]
    else:
        raise EconomicsOracleError("Bullwhip requires 'lead_time' or 'lead_times'.", code="MISSING_PARAM")

    k_stages = len(lead_times)
    ar1_factor = 1.0 - (rho ** p)

    # Single-stage bounds and exact Toeplitz AR(1) autocovariance verification
    stage_bounds: list[float] = []
    stage_iid_bounds: list[float] = []
    max_toeplitz_err = 0.0

    # Order rule under p-period MA forecast & lead time L: q_t = (1 + L/p)*D_t - (L/p)*D_{t-p}
    # For stationary AR(1) with unit variance, Cov(D_t, D_{t-p}) = rho^p.
    for L_i in lead_times:
        iid_amp = 1.0 + 2.0 * L_i / float(p) + 2.0 * (L_i * L_i) / float(p * p)
        ar1_amp = 1.0 + (2.0 * L_i / float(p) + 2.0 * (L_i * L_i) / float(p * p)) * ar1_factor
        stage_iid_bounds.append(iid_amp)
        stage_bounds.append(ar1_amp)

        # Independent exact Toeplitz autocovariance quadratic form check w^T Sigma w
        w = np.zeros(p + 1, dtype=np.float64)
        w[0] = 1.0 + L_i / float(p)
        w[p] = -L_i / float(p)
        idx = np.arange(p + 1)
        sigma_mat = np.power(rho, np.abs(idx[:, None] - idx[None, :]))
        var_ratio_exact = float(w @ sigma_mat @ w)
        max_toeplitz_err = max(max_toeplitz_err, abs(var_ratio_exact - ar1_amp))

    decentralized_bound = 1.0
    for sb in stage_bounds:
        decentralized_bound *= sb

    sum_L = float(sum(lead_times))
    centralized_bound = 1.0 + (2.0 * sum_L / float(p) + 2.0 * (sum_L * sum_L) / float(p * p)) * ar1_factor
    info_sharing_reduction = decentralized_bound - centralized_bound

    # Exact algebraic theorem check: for K >= 2 and rho >= 0 (so ar1_factor > 0), decentralized > centralized
    decent_ge_cent_ok = True
    if k_stages >= 2 and ar1_factor > 0.0:
        decent_ge_cent_ok = decentralized_bound > centralized_bound + 1e-12
    else:
        decent_ge_cent_ok = decentralized_bound >= centralized_bound - 1e-12

    verified = bool(
        max_toeplitz_err <= 1e-12 * max(1.0, max(stage_bounds))
        and decent_ge_cent_ok
        and all(b >= 1.0 - 1e-12 for b in stage_iid_bounds)
    )

    res = {
        "n_stages": k_stages,
        "lead_times": lead_times,
        "total_lead_time": sum_L,
        "ma_window_p": p,
        "ar1_rho": rho,
        "ar1_factor_1_minus_rho_p": ar1_factor,
        "stage_iid_amplification": stage_iid_bounds,
        "stage_ar1_amplification": stage_bounds,
        "single_stage_bound": stage_bounds[0],
        "decentralized_multi_echelon_bound": decentralized_bound,
        "centralized_multi_echelon_bound": centralized_bound,
        "information_sharing_variance_reduction": info_sharing_reduction,
        "information_sharing_ratio": centralized_bound / decentralized_bound,
    }
    wit = {
        "verified": verified,
        "toeplitz_autocovariance_max_error": max_toeplitz_err,
        "decentralized_dominates_centralized": decent_ge_cent_ok,
    }
    return res, wit, verified


def solve_supply_chain_eoq_newsvendor_bullwhip(params: Mapping[str, Any]) -> dict[str, Any]:
    _assert_allowed_keys(params, _SC_ALLOWED_KEYS, "supply_chain_eoq_newsvendor_bullwhip")
    result: dict[str, Any] = {}
    witness_blocks: dict[str, Any] = {}
    all_ok = True

    if params.get("eoq") is not None:
        if not isinstance(params["eoq"], Mapping):
            raise EconomicsOracleError("Parameter 'eoq' must be an object.", code="INVALID_TYPE")
        r, w, ok = _solve_eoq_block(params["eoq"])
        result["eoq"] = r
        witness_blocks["eoq"] = w
        all_ok = all_ok and ok

    if params.get("newsvendor") is not None:
        if not isinstance(params["newsvendor"], Mapping):
            raise EconomicsOracleError("Parameter 'newsvendor' must be an object.", code="INVALID_TYPE")
        r, w, ok = _solve_newsvendor_block(params["newsvendor"])
        result["newsvendor"] = r
        witness_blocks["newsvendor"] = w
        all_ok = all_ok and ok

    if params.get("qr_policy") is not None:
        if not isinstance(params["qr_policy"], Mapping):
            raise EconomicsOracleError("Parameter 'qr_policy' must be an object.", code="INVALID_TYPE")
        r, w, ok = _solve_qr_policy_block(params["qr_policy"])
        result["qr_policy"] = r
        witness_blocks["qr_policy"] = w
        all_ok = all_ok and ok

    if params.get("bullwhip") is not None:
        if not isinstance(params["bullwhip"], Mapping):
            raise EconomicsOracleError("Parameter 'bullwhip' must be an object.", code="INVALID_TYPE")
        r, w, ok = _solve_bullwhip_block(params["bullwhip"])
        result["bullwhip"] = r
        witness_blocks["bullwhip"] = w
        all_ok = all_ok and ok

    if not result:
        raise EconomicsOracleError(
            "Action 'supply_chain_eoq_newsvendor_bullwhip' requires at least one of 'eoq', 'newsvendor', 'qr_policy', or 'bullwhip'.",
            code="MISSING_PARAM",
        )

    witness = _attach_witness_digest({"verified": all_ok, "subsystems": witness_blocks})
    return _seal_action_response(
        action="supply_chain_eoq_newsvendor_bullwhip",
        result=result,
        witness=witness,
        ok=all_ok,
        certificate_verified=all_ok,
    )


# ---------------------------------------------------------------------------
# 6. Action 4: Facility Location (CFLP MILP) & Transportation LP
# ---------------------------------------------------------------------------

_FAC_ALLOWED_KEYS = frozenset(
    {
        "mode",
        # Transportation LP fields
        "supplies",
        "demands",
        "cost_matrix",
        "shipping_costs",
        "source_names",
        "dest_names",
        "allow_unmet_demand",
        "unmet_penalty",
        # CFLP MILP fields
        "fixed_costs",
        "capacities",
        "facility_names",
        "customer_names",
        "single_sourcing",
        "min_facilities",
        "max_facilities",
    }
)


def _solve_transportation_lp(params: Mapping[str, Any]) -> dict[str, Any]:
    raw_c = params.get("cost_matrix", params.get("shipping_costs"))
    if params.get("supplies") is None or params.get("demands") is None or raw_c is None:
        raise EconomicsOracleError(
            "Transportation LP requires 'supplies', 'demands', and 'cost_matrix'.",
            code="MISSING_PARAM",
        )
    supplies = _assert_1d_float_array(params["supplies"], "supplies", min_len=1, max_len=MAX_FACILITIES, strictly_positive=True)
    demands = _assert_1d_float_array(params["demands"], "demands", min_len=1, max_len=MAX_CUSTOMERS, strictly_positive=True)
    m, n = supplies.size, demands.size
    C = _assert_2d_float_array(raw_c, "cost_matrix", min_rows=m, max_rows=m, min_cols=n, max_cols=n, lo=0.0)
    src_names = _assert_name_list(params.get("source_names"), "source_names", m, "source")
    dst_names = _assert_name_list(params.get("dest_names"), "dest_names", n, "dest")
    allow_unmet = _assert_strict_bool(params.get("allow_unmet_demand", False), "allow_unmet_demand")
    unmet_pen = (
        _assert_strict_float(params["unmet_penalty"], "unmet_penalty", lo=0.0)
        if params.get("unmet_penalty") is not None
        else 0.0
    )

    total_supply = float(np.sum(supplies))
    total_demand = float(np.sum(demands))
    bal_tol = 1e-10 * max(1.0, total_supply, total_demand)

    if abs(total_supply - total_demand) <= bal_tol:
        balance_status = "balanced"
    elif total_supply > total_demand + bal_tol:
        balance_status = "excess_supply"
    else:
        balance_status = "excess_demand"

    if balance_status == "excess_demand" and not allow_unmet and params.get("unmet_penalty") is None:
        # Certified infeasible transportation problem (exact Farkas certificate: sum supplies < sum demands)
        deficit = total_demand - total_supply
        result = {
            "mode": "transportation",
            "feasible": False,
            "balance_status": balance_status,
            "total_supply": total_supply,
            "total_demand": total_demand,
            "supply_deficit": deficit,
            "source_names": src_names,
            "dest_names": dst_names,
            "total_cost": None,
            "shipments": None,
        }
        witness = _attach_witness_digest(
            {
                "verified": bool(deficit > 0.0),
                "feasible": False,
                "farkas_supply_minus_demand": total_supply - total_demand,
            }
        )
        return _seal_action_response(
            action="facility_location_and_transport_milp",
            result=result,
            witness=witness,
            ok=True,
            certificate_verified=True,
        )

    # Build LP: x_{ij} >= 0, optional unmet slack s_j >= 0 if excess_demand
    n_flow = m * n
    use_unmet_vars = balance_status == "excess_demand"
    n_vars = n_flow + (n if use_unmet_vars else 0)
    c_vec = np.zeros(n_vars, dtype=np.float64)
    c_vec[:n_flow] = C.reshape(-1)
    if use_unmet_vars:
        c_vec[n_flow:] = unmet_pen

    # Supply constraints: sum_j x_{ij} <= s_i (or == s_i when balanced or excess_demand)
    A_sup = np.zeros((m, n_vars), dtype=np.float64)
    for i in range(m):
        A_sup[i, i * n : (i + 1) * n] = 1.0

    # Demand constraints: sum_i x_{ij} (+ s_j) == d_j
    A_dem = np.zeros((n, n_vars), dtype=np.float64)
    for j in range(n):
        for i in range(m):
            A_dem[j, i * n + j] = 1.0
        if use_unmet_vars:
            A_dem[j, n_flow + j] = 1.0

    if balance_status == "excess_supply":
        lp_res = linprog(c=c_vec, A_ub=A_sup, b_ub=supplies, A_eq=A_dem, b_eq=demands, bounds=(0.0, None), method="highs")
    else:
        A_eq_all = np.vstack([A_sup, A_dem])
        b_eq_all = np.concatenate([supplies, demands])
        lp_res = linprog(c=c_vec, A_eq=A_eq_all, b_eq=b_eq_all, bounds=(0.0, None), method="highs")

    if not lp_res.success or lp_res.x is None:
        raise EconomicsOracleError(f"HiGHS transportation LP failed: {lp_res.message}", code="LP_SOLVER_FAILED")

    x_sol = lp_res.x
    X_mat = x_sol[:n_flow].reshape((m, n))
    unmet_vec = x_sol[n_flow:] if use_unmet_vars else np.zeros(n, dtype=np.float64)

    # Extract exact LP dual potentials (u_i for supplies, v_j for demands)
    if balance_status == "excess_supply":
        u_dual = np.array(lp_res.ineqlin.marginals, dtype=np.float64)
        v_dual = np.array(lp_res.eqlin.marginals, dtype=np.float64)
    else:
        eq_m = np.array(lp_res.eqlin.marginals, dtype=np.float64)
        u_dual = eq_m[:m]
        v_dual = eq_m[m:]

    # Independent primal/dual/KKT verification
    primal_obj = float(c_vec @ x_sol)
    dual_obj = float(supplies @ u_dual + demands @ v_dual)
    duality_gap = abs(primal_obj - dual_obj)

    row_sums = np.sum(X_mat, axis=1)
    col_sums = np.sum(X_mat, axis=0) + unmet_vec
    if balance_status == "excess_supply":
        max_sup_viol = float(np.max(np.maximum(row_sums - supplies, 0.0)))
        max_u_sign_viol = float(np.max(np.maximum(u_dual, 0.0)))  # u_i <= 0 for <= supply constraint
        sup_comp_slack = float(np.max(np.abs((supplies - row_sums) * u_dual)))
    else:
        max_sup_viol = float(np.max(np.abs(row_sums - supplies)))
        max_u_sign_viol = 0.0
        sup_comp_slack = 0.0

    max_dem_viol = float(np.max(np.abs(col_sums - demands)))
    min_x = float(np.min(x_sol))

    # Reduced costs: rc_{ij} = c_{ij} - u_i - v_j >= 0
    rc_mat = C - u_dual[:, None] - v_dual[None, :]
    max_dual_viol = float(np.max(np.maximum(-rc_mat, 0.0)))
    if use_unmet_vars:
        rc_unmet = unmet_pen - v_dual
        max_dual_viol = max(max_dual_viol, float(np.max(np.maximum(-rc_unmet, 0.0))))
        comp_slack_unmet = float(np.max(np.abs(unmet_vec * rc_unmet)))
    else:
        comp_slack_unmet = 0.0
    comp_slack_flow = float(np.max(np.abs(X_mat * rc_mat)))
    max_comp_slack = max(comp_slack_flow, sup_comp_slack, comp_slack_unmet)

    scale_obj = max(1.0, abs(primal_obj), float(np.max(C)))
    scale_q = max(1.0, total_supply, total_demand)
    verified = bool(
        min_x >= -1e-9
        and max_sup_viol <= TOL_LP * scale_q
        and max_dem_viol <= TOL_LP * scale_q
        and max_u_sign_viol <= TOL_LP * scale_obj
        and max_dual_viol <= TOL_LP * scale_obj
        and max_comp_slack <= TOL_LP * scale_obj * scale_q
        and duality_gap <= TOL_LP * scale_obj
    )

    result = {
        "mode": "transportation",
        "feasible": True,
        "balance_status": balance_status,
        "source_names": src_names,
        "dest_names": dst_names,
        "total_supply": total_supply,
        "total_demand": total_demand,
        "total_shipped": float(np.sum(X_mat)),
        "total_unmet_demand": float(np.sum(unmet_vec)),
        "total_cost": primal_obj,
        "dual_objective": dual_obj,
        "shipments": X_mat.tolist(),
        "unmet_by_dest": unmet_vec.tolist() if use_unmet_vars else None,
        "supply_dual_potentials_u": u_dual.tolist(),
        "demand_dual_potentials_v": v_dual.tolist(),
        "reduced_costs": rc_mat.tolist(),
    }
    witness = _attach_witness_digest(
        {
            "verified": verified,
            "feasible": True,
            "min_primal_var": min_x,
            "max_supply_violation": max_sup_viol,
            "max_demand_violation": max_dem_viol,
            "max_dual_feasibility_violation": max_dual_viol,
            "max_supply_dual_sign_violation": max_u_sign_viol,
            "max_complementary_slackness": max_comp_slack,
            "strong_duality_gap": duality_gap,
        }
    )
    return _seal_action_response(
        action="facility_location_and_transport_milp",
        result=result,
        witness=witness,
        ok=verified,
        certificate_verified=verified,
    )


def _solve_cflp_milp(params: Mapping[str, Any]) -> dict[str, Any]:
    raw_c = params.get("shipping_costs", params.get("cost_matrix"))
    if params.get("fixed_costs") is None or params.get("capacities") is None or params.get("demands") is None or raw_c is None:
        raise EconomicsOracleError(
            "CFLP MILP requires 'fixed_costs', 'capacities', 'demands', and 'shipping_costs'.",
            code="MISSING_PARAM",
        )
    fixed_costs = _assert_1d_float_array(params["fixed_costs"], "fixed_costs", min_len=1, max_len=MAX_FACILITIES, lo=0.0)
    capacities = _assert_1d_float_array(params["capacities"], "capacities", min_len=fixed_costs.size, max_len=fixed_costs.size, strictly_positive=True)
    demands = _assert_1d_float_array(params["demands"], "demands", min_len=1, max_len=MAX_CUSTOMERS, strictly_positive=True)
    m, n = fixed_costs.size, demands.size
    C = _assert_2d_float_array(raw_c, "shipping_costs", min_rows=m, max_rows=m, min_cols=n, max_cols=n, lo=0.0)
    fac_names = _assert_name_list(params.get("facility_names"), "facility_names", m, "facility")
    cust_names = _assert_name_list(params.get("customer_names"), "customer_names", n, "customer")
    single_sourcing = _assert_strict_bool(params.get("single_sourcing", False), "single_sourcing")
    min_fac = _assert_strict_int(params.get("min_facilities", 0), "min_facilities", lo=0, hi=m)
    max_fac = _assert_strict_int(params.get("max_facilities", m), "max_facilities", lo=1, hi=m)
    if min_fac > max_fac:
        raise EconomicsOracleError("min_facilities cannot exceed max_facilities.", code="OUT_OF_RANGE")

    total_cap = float(np.sum(capacities))
    total_dem = float(np.sum(demands))
    if total_cap + 1e-10 < total_dem:
        deficit = total_dem - total_cap
        result = {
            "mode": "cflp",
            "feasible": False,
            "facility_names": fac_names,
            "customer_names": cust_names,
            "total_capacity": total_cap,
            "total_demand": total_dem,
            "capacity_deficit": deficit,
            "total_cost": None,
        }
        witness = _attach_witness_digest(
            {
                "verified": True,
                "feasible": False,
                "capacity_minus_demand": total_cap - total_dem,
            }
        )
        return _seal_action_response(
            action="facility_location_and_transport_milp",
            result=result,
            witness=witness,
            ok=True,
            certificate_verified=True,
        )

    # Variables:
    #   y_0..y_{m-1} in {0, 1}
    #   if single_sourcing: z_{ij} in {0, 1} representing fraction of customer j served by facility i (flow x_{ij} = d_j * z_{ij})
    #   else: x_{ij} >= 0 flow from facility i to customer j
    n_vars = m + m * n
    c_obj = np.zeros(n_vars, dtype=np.float64)
    c_obj[:m] = fixed_costs
    integrality = np.zeros(n_vars, dtype=np.int8)
    integrality[:m] = 1
    lb = np.zeros(n_vars, dtype=np.float64)
    ub = np.full(n_vars, np.inf, dtype=np.float64)
    ub[:m] = 1.0

    if single_sourcing:
        for i in range(m):
            for j in range(n):
                c_obj[m + i * n + j] = C[i, j] * demands[j]
        integrality[m:] = 1
        ub[m:] = 1.0
    else:
        c_obj[m:] = C.reshape(-1)
        for i in range(m):
            for j in range(n):
                ub[m + i * n + j] = min(capacities[i], demands[j])

    rows_eq: list[np.ndarray] = []
    rhs_eq: list[float] = []
    # Demand satisfaction
    for j in range(n):
        row = np.zeros(n_vars, dtype=np.float64)
        for i in range(m):
            row[m + i * n + j] = 1.0
        rows_eq.append(row)
        rhs_eq.append(1.0 if single_sourcing else float(demands[j]))

    rows_ub: list[np.ndarray] = []
    rhs_ub: list[float] = []
    # Facility capacity constraints: sum_j x_{ij} - K_i y_i <= 0
    for i in range(m):
        row = np.zeros(n_vars, dtype=np.float64)
        row[i] = -capacities[i]
        for j in range(n):
            row[m + i * n + j] = float(demands[j]) if single_sourcing else 1.0
        rows_ub.append(row)
        rhs_ub.append(0.0)

    # Strong valid inequalities (tight LP relaxation!): x_{ij} - min(K_i, d_j) y_i <= 0 (or z_{ij} - y_i <= 0)
    for i in range(m):
        for j in range(n):
            row = np.zeros(n_vars, dtype=np.float64)
            row[i] = -1.0 if single_sourcing else -min(capacities[i], demands[j])
            row[m + i * n + j] = 1.0
            rows_ub.append(row)
            rhs_ub.append(0.0)

    # Facility count limits
    if min_fac > 0:
        row = np.zeros(n_vars, dtype=np.float64)
        row[:m] = -1.0
        rows_ub.append(row)
        rhs_ub.append(-float(min_fac))
    if max_fac < m:
        row = np.zeros(n_vars, dtype=np.float64)
        row[:m] = 1.0
        rows_ub.append(row)
        rhs_ub.append(float(max_fac))

    A_eq = np.vstack(rows_eq)
    b_eq = np.array(rhs_eq, dtype=np.float64)
    A_ub = np.vstack(rows_ub)
    b_ub = np.array(rhs_ub, dtype=np.float64)

    # 1. Solve LP relaxation via HiGHS
    lp_rel = linprog(c=c_obj, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=list(zip(lb, ub)), method="highs")

    # 2. Solve exact MILP via HiGHS
    constraints = [
        LinearConstraint(A_eq, b_eq, b_eq),
        LinearConstraint(A_ub, -np.inf, b_ub),
    ]
    milp_res = milp(
        c=c_obj,
        integrality=integrality,
        bounds=Bounds(lb, ub),
        constraints=constraints,
        options={"mip_rel_gap": 1e-10, "time_limit": 20.0},
    )

    if not milp_res.success or milp_res.x is None:
        if milp_res.status == 2:  # Infeasible (e.g. single_sourcing bin-packing or max_facilities)
            result = {
                "mode": "cflp",
                "feasible": False,
                "single_sourcing": single_sourcing,
                "facility_names": fac_names,
                "customer_names": cust_names,
                "total_capacity": total_cap,
                "total_demand": total_dem,
                "total_cost": None,
                "solver_message": str(milp_res.message),
            }
            witness = _attach_witness_digest(
                {
                    "verified": True,
                    "feasible": False,
                    "lp_relaxation_feasible": bool(lp_rel.success),
                }
            )
            return _seal_action_response(
                action="facility_location_and_transport_milp",
                result=result,
                witness=witness,
                ok=True,
                certificate_verified=True,
            )
        raise EconomicsOracleError(f"HiGHS CFLP MILP failed: {milp_res.message}", code="MILP_SOLVER_FAILED")

    sol = milp_res.x
    y_raw = sol[:m]
    y_bin = np.rint(y_raw).astype(np.int64)
    if single_sourcing:
        z_raw = sol[m:].reshape((m, n))
        z_bin = np.rint(z_raw)
        X_mat = z_bin * demands[None, :]
        max_int_err = max(float(np.max(np.abs(y_raw - y_bin))), float(np.max(np.abs(z_raw - z_bin))))
    else:
        X_mat = sol[m:].reshape((m, n))
        X_mat = np.where(np.abs(X_mat) < 1e-12, 0.0, X_mat)
        max_int_err = float(np.max(np.abs(y_raw - y_bin)))

    fixed_cost_total = float(fixed_costs @ y_bin.astype(np.float64))
    shipping_cost_total = float(np.sum(C * X_mat))
    primal_obj = fixed_cost_total + shipping_cost_total
    mip_dual_bound = float(getattr(milp_res, "mip_dual_bound", milp_res.fun))
    lp_rel_bound = float(lp_rel.fun) if lp_rel.success and lp_rel.fun is not None else mip_dual_bound
    mip_rel_gap = max(0.0, (primal_obj - mip_dual_bound) / max(1.0, abs(primal_obj)))

    # Independent primal feasibility checks
    fac_used = np.sum(X_mat, axis=1)
    cust_served = np.sum(X_mat, axis=0)
    max_dem_viol = float(np.max(np.abs(cust_served - demands)))
    max_cap_viol = float(np.max(np.maximum(fac_used - capacities * y_bin.astype(np.float64), 0.0)))
    closed_flow_viol = float(np.max(np.where(y_bin[:, None] == 0, np.abs(X_mat), 0.0)))
    min_x = float(np.min(X_mat))
    n_opened = int(np.sum(y_bin))
    count_ok = min_fac <= n_opened <= max_fac
    obj_acct_err = abs(primal_obj - float(milp_res.fun))

    # Conditional transportation LP check on opened facilities (when continuous flows)
    cond_lp_gap = 0.0
    if not single_sourcing and n_opened > 0:
        open_idx = [i for i in range(m) if y_bin[i] == 1]
        sub_s = capacities[open_idx]
        sub_c = C[open_idx, :]
        m_o = len(open_idx)
        sub_A_ub = np.zeros((m_o, m_o * n), dtype=np.float64)
        for ii in range(m_o):
            sub_A_ub[ii, ii * n : (ii + 1) * n] = 1.0
        sub_A_eq = np.zeros((n, m_o * n), dtype=np.float64)
        for jj in range(n):
            for ii in range(m_o):
                sub_A_eq[jj, ii * n + jj] = 1.0
        sub_lp = linprog(c=sub_c.reshape(-1), A_ub=sub_A_ub, b_ub=sub_s, A_eq=sub_A_eq, b_eq=demands, bounds=(0.0, None), method="highs")
        if sub_lp.success and sub_lp.fun is not None:
            cond_lp_gap = abs(shipping_cost_total - float(sub_lp.fun))
        else:
            cond_lp_gap = float("inf")

    scale_obj = max(1.0, abs(primal_obj))
    scale_q = max(1.0, total_cap, total_dem)
    dual_sandwich_ok = (lp_rel_bound <= mip_dual_bound + 1e-6 * scale_obj) and (mip_dual_bound <= primal_obj + 1e-6 * scale_obj)
    verified = bool(
        max_int_err <= 1e-9
        and min_x >= -1e-9
        and max_dem_viol <= TOL_MILP * scale_q
        and max_cap_viol <= TOL_MILP * scale_q
        and closed_flow_viol <= 1e-9 * scale_q
        and count_ok
        and obj_acct_err <= TOL_MILP * scale_obj
        and dual_sandwich_ok
        and mip_rel_gap <= 1e-7
        and cond_lp_gap <= TOL_MILP * scale_obj
    )

    utilization = [
        float(fac_used[i] / capacities[i]) if y_bin[i] == 1 else 0.0
        for i in range(m)
    ]
    result = {
        "mode": "cflp",
        "feasible": True,
        "single_sourcing": single_sourcing,
        "facility_names": fac_names,
        "customer_names": cust_names,
        "open_facilities_binary": [int(v) for v in y_bin],
        "open_facility_names": [fac_names[i] for i in range(m) if y_bin[i] == 1],
        "num_open_facilities": n_opened,
        "shipments": X_mat.tolist(),
        "facility_loads": fac_used.tolist(),
        "facility_utilization": utilization,
        "fixed_cost_total": fixed_cost_total,
        "shipping_cost_total": shipping_cost_total,
        "total_cost": primal_obj,
        "lp_relaxation_lower_bound": lp_rel_bound,
        "mip_dual_bound": mip_dual_bound,
        "mip_relative_gap": mip_rel_gap,
        "integrality_gap_pct": 100.0 * max(0.0, primal_obj - lp_rel_bound) / max(1e-12, primal_obj),
    }
    witness = _attach_witness_digest(
        {
            "verified": verified,
            "feasible": True,
            "max_integrality_error": max_int_err,
            "min_flow": min_x,
            "max_demand_violation": max_dem_viol,
            "max_capacity_violation": max_cap_viol,
            "closed_facility_flow_violation": closed_flow_viol,
            "facility_count_ok": count_ok,
            "objective_accounting_error": obj_acct_err,
            "dual_bound_sandwich_ok": dual_sandwich_ok,
            "mip_relative_gap": mip_rel_gap,
            "conditional_transport_lp_gap": cond_lp_gap,
        }
    )
    return _seal_action_response(
        action="facility_location_and_transport_milp",
        result=result,
        witness=witness,
        ok=verified,
        certificate_verified=verified,
    )


def solve_facility_location_and_transport_milp(params: Mapping[str, Any]) -> dict[str, Any]:
    _assert_allowed_keys(params, _FAC_ALLOWED_KEYS, "facility_location_and_transport_milp")
    raw_mode = params.get("mode")
    if raw_mode is not None:
        mode = _assert_nonempty_str(raw_mode, "mode", max_len=32).lower()
    elif "fixed_costs" in params or "capacities" in params:
        mode = "cflp"
    else:
        mode = "transportation"

    if mode in ("transportation", "transport", "tp"):
        return _solve_transportation_lp(params)
    if mode in ("cflp", "facility_location", "milp"):
        return _solve_cflp_milp(params)
    raise EconomicsOracleError(
        f"Unknown facility/transport mode {mode!r}. Expected 'transportation' or 'cflp'.",
        code="INVALID_METHOD",
    )


# ---------------------------------------------------------------------------
# 7. Action 5: Actuarial Life Table, Annuities, Reserves & Cramér-Lundberg Ruin
# ---------------------------------------------------------------------------

_ACT_ALLOWED_KEYS = frozenset({"life_table", "ruin"})
_LIFE_KEYS = frozenset(
    {
        "q_x",
        "gompertz_makeham",
        "min_age",
        "radix",
        "interest_rate",
        "issue_age",
        "term",
        "benefit",
        "reserve_durations",
    }
)
_RUIN_KEYS = frozenset(
    {
        "claim_arrival_rate",
        "lambda",
        "premium_rate",
        "c",
        "security_loading",
        "theta",
        "initial_surplus",
        "u",
        "claim_distribution",
        "claim_params",
    }
)


def _build_q_x_schedule(cfg: Mapping[str, Any]) -> tuple[np.ndarray, int]:
    min_age = _assert_strict_int(cfg.get("min_age", 0), "life_table.min_age", lo=0, hi=120)
    if cfg.get("q_x") is not None:
        q_arr = _assert_1d_float_array(cfg["q_x"], "life_table.q_x", min_len=2, max_len=MAX_LIFE_TABLE_AGES, lo=0.0, hi=1.0)
        if abs(float(q_arr[-1]) - 1.0) > 1e-12:
            raise EconomicsOracleError(
                "Terminal mortality rate q_{omega-1} (last entry of q_x) must equal 1.0.",
                code="INVALID_TERMINAL_MORTALITY",
            )
        if np.any(q_arr[:-1] >= 1.0):
            raise EconomicsOracleError("Non-terminal q_x entries must be < 1.0.", code="INVALID_MORTALITY")
        return q_arr, min_age

    gm = cfg.get("gompertz_makeham")
    if gm is not None:
        if not isinstance(gm, Mapping):
            raise EconomicsOracleError("Parameter 'gompertz_makeham' must be an object.", code="INVALID_TYPE")
        _assert_allowed_keys(gm, frozenset({"A", "B", "c", "max_age"}), "gompertz_makeham")
        A_gm = _assert_strict_float(gm.get("A", 0.00022), "gompertz_makeham.A", lo=0.0, hi=0.5)
        B_gm = _assert_strict_float(gm.get("B", 2.7e-6), "gompertz_makeham.B", strictly_positive=True, hi=0.5)
        c_gm = _assert_strict_float(gm.get("c", 1.124), "gompertz_makeham.c", lo=1.0001, hi=3.0)
        max_age = _assert_strict_int(gm.get("max_age", 110), "gompertz_makeham.max_age", lo=min_age + 2, hi=min_age + MAX_LIFE_TABLE_AGES - 1)
        n_ages = max_age - min_age + 1
        ln_c = math.log(c_gm)
        q_arr = np.empty(n_ages, dtype=np.float64)
        for k_idx in range(n_ages - 1):
            age = float(min_age + k_idx)
            # p_x = exp( -A - (B / ln c) * c^x * (c - 1) )
            haz_int = A_gm + (B_gm / ln_c) * (c_gm ** age) * (c_gm - 1.0)
            p_x = math.exp(-haz_int)
            q_arr[k_idx] = min(max(1.0 - p_x, 0.0), 1.0 - 1e-12)
        q_arr[-1] = 1.0
        return q_arr, min_age

    raise EconomicsOracleError(
        "life_table requires either 'q_x' mortality list or 'gompertz_makeham' parameters.",
        code="MISSING_PARAM",
    )


def _solve_life_table_block(cfg: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any], bool]:
    _assert_allowed_keys(cfg, _LIFE_KEYS, "life_table")
    q_arr, min_age = _build_q_x_schedule(cfg)
    n_ages = q_arr.size
    omega = min_age + n_ages  # terminal limiting age where l_omega = 0
    radix = _assert_strict_float(cfg.get("radix", 100_000.0), "life_table.radix", strictly_positive=True)
    i_rate = _assert_strict_float(cfg.get("interest_rate", 0.05), "life_table.interest_rate", strictly_positive=True, hi=2.0)
    issue_age = _assert_strict_int(cfg.get("issue_age", min_age), "life_table.issue_age", lo=min_age, hi=omega - 1)
    benefit = _assert_strict_float(cfg.get("benefit", 1.0), "life_table.benefit", strictly_positive=True)

    v = 1.0 / (1.0 + i_rate)
    d = i_rate / (1.0 + i_rate)
    delta_force = math.log(1.0 + i_rate)

    # Construct full discrete life table
    p_arr = 1.0 - q_arr
    l_arr = np.empty(n_ages, dtype=np.float64)
    d_arr = np.empty(n_ages, dtype=np.float64)
    l_arr[0] = radix
    for idx in range(n_ages):
        d_arr[idx] = l_arr[idx] * q_arr[idx]
        if idx + 1 < n_ages:
            l_arr[idx + 1] = l_arr[idx] * p_arr[idx]

    # Exact curtate life expectancy e_x via backward recursion AND direct summation check
    e_curt = np.zeros(n_ages, dtype=np.float64)
    for idx in range(n_ages - 2, -1, -1):
        e_curt[idx] = p_arr[idx] * (1.0 + e_curt[idx + 1])

    # Precompute A_x, ^2 A_x, and a_double_dot_x for ALL ages x in [min_age, omega-1]
    # Exact backward recursions:
    #   A_{omega-1} = v, A_x = v*q_x + v*p_x*A_{x+1}
    #   a_dd_{omega-1} = 1, a_dd_x = 1 + v*p_x*a_dd_{x+1}
    A_all = np.zeros(n_ages, dtype=np.float64)
    A2_all = np.zeros(n_ages, dtype=np.float64)
    a_dd_all = np.zeros(n_ages, dtype=np.float64)
    A_all[-1] = v
    A2_all[-1] = v * v
    a_dd_all[-1] = 1.0
    for idx in range(n_ages - 2, -1, -1):
        A_all[idx] = v * q_arr[idx] + v * p_arr[idx] * A_all[idx + 1]
        A2_all[idx] = (v * v) * q_arr[idx] + (v * v) * p_arr[idx] * A2_all[idx + 1]
        a_dd_all[idx] = 1.0 + v * p_arr[idx] * a_dd_all[idx + 1]

    # Independent direct summation at issue_age
    x_idx = issue_age - min_age
    rem = n_ages - x_idx
    k_vec = np.arange(rem, dtype=np.float64)
    kp_x = l_arr[x_idx:] / l_arr[x_idx]
    q_sub = q_arr[x_idx:]

    A_x_direct = float(np.sum((v ** (k_vec + 1.0)) * kp_x * q_sub))
    A2_x_direct = float(np.sum((v ** (2.0 * (k_vec + 1.0))) * kp_x * q_sub))
    a_dd_direct = float(np.sum((v ** k_vec) * kp_x))
    e_x_direct = float(np.sum(kp_x[1:]))

    A_x = float(A_all[x_idx])
    A2_x = float(A2_all[x_idx])
    a_dd_x = float(a_dd_all[x_idx])
    a_imm_x = a_dd_x - 1.0
    P_x = A_x / a_dd_x
    var_z = max(0.0, A2_x - A_x * A_x)
    var_y = var_z / (d * d)

    # Fundamental actuarial identity witness across ALL ages!
    max_fund_id_err = float(np.max(np.abs(A_all + d * a_dd_all - 1.0)))
    fund_id_issue_err = abs(A_x + d * a_dd_x - 1.0)
    direct_A_err = abs(A_x - A_x_direct)
    direct_add_err = abs(a_dd_x - a_dd_direct)
    direct_ex_err = abs(float(e_curt[x_idx]) - e_x_direct)
    prem_id_err = abs(P_x - (1.0 / a_dd_x - d))
    l_death_sum_err = abs(float(np.sum(d_arr)) - radix)

    # Full whole-life prospective & retrospective reserves + Fackler recursion check
    # For t = 0, 1, ..., rem - 1
    V_prosp = np.zeros(rem, dtype=np.float64)
    V_retro = np.zeros(rem, dtype=np.float64)
    V_alt = np.zeros(rem, dtype=np.float64)
    max_fackler_err = 0.0
    max_retro_err = 0.0
    max_alt_err = 0.0

    for t in range(rem):
        V_prosp[t] = A_all[x_idx + t] - P_x * a_dd_all[x_idx + t]
        V_alt[t] = 1.0 - a_dd_all[x_idx + t] / a_dd_x
        max_alt_err = max(max_alt_err, abs(V_prosp[t] - V_alt[t]))

        if t == 0:
            V_retro[t] = 0.0
        else:
            # Retrospective reserve: (P_x * a_dd_{x:t|} - A^1_{x:t|}) / _t E_x
            kt = np.arange(t, dtype=np.float64)
            kp_t = kp_x[:t]
            q_t = q_sub[:t]
            a_dd_t = float(np.sum((v ** kt) * kp_t))
            A1_t = float(np.sum((v ** (kt + 1.0)) * kp_t * q_t))
            tEx = (v ** float(t)) * float(kp_x[t])
            V_retro[t] = (P_x * a_dd_t - A1_t) / tEx
            max_retro_err = max(max_retro_err, abs(V_prosp[t] - V_retro[t]))

    # Fackler recursion: (V_t + P_x)*(1+i) == q_{x+t}*1 + p_{x+t}*V_{t+1} (with V_{rem} = 1.0)
    for t in range(rem):
        v_next = float(V_prosp[t + 1]) if (t + 1 < rem) else 1.0
        lhs = (float(V_prosp[t]) + P_x) * (1.0 + i_rate)
        rhs = float(q_sub[t]) * 1.0 + float(1.0 - q_sub[t]) * v_next
        max_fackler_err = max(max_fackler_err, abs(lhs - rhs))

    # Optional reserve duration selection
    if cfg.get("reserve_durations") is not None:
        raw_durs = cfg["reserve_durations"]
        if not isinstance(raw_durs, (list, tuple)) or len(raw_durs) == 0:
            raise EconomicsOracleError("reserve_durations must be a non-empty list of ints.", code="INVALID_TYPE")
        sel_durs = [_assert_strict_int(t_d, "reserve_durations[]", lo=0, hi=rem - 1) for t_d in raw_durs]
    else:
        sel_durs = list(range(min(rem, 11)))

    # Optional n-year term & endowment insurance
    term_block: dict[str, Any] | None = None
    term_id_err = 0.0
    term_fackler_err = 0.0
    if cfg.get("term") is not None:
        n_term = _assert_strict_int(cfg["term"], "life_table.term", lo=1, hi=rem)
        kn = np.arange(n_term, dtype=np.float64)
        kp_n = kp_x[:n_term]
        q_n = q_sub[:n_term]
        A1_term = float(np.sum((v ** (kn + 1.0)) * kp_n * q_n))
        nEx = (v ** float(n_term)) * (float(l_arr[x_idx + n_term] / l_arr[x_idx]) if (x_idx + n_term < n_ages) else 0.0)
        A_endow = A1_term + nEx
        a_dd_term = float(np.sum((v ** kn) * kp_n))
        term_id_err = abs(A_endow + d * a_dd_term - 1.0)
        P_term = A1_term / a_dd_term
        P_endow = A_endow / a_dd_term

        # Term & endowment reserves for t = 0..n_term-1
        v_term_list = []
        v_endow_list = []
        for t in range(n_term):
            m_rem = n_term - t
            km = np.arange(m_rem, dtype=np.float64)
            kp_xt = l_arr[x_idx + t : x_idx + n_term] / l_arr[x_idx + t]
            q_xt = q_arr[x_idx + t : x_idx + n_term]
            A1_rem = float(np.sum((v ** (km + 1.0)) * kp_xt * q_xt))
            mEx_t = (v ** float(m_rem)) * (float(l_arr[x_idx + n_term] / l_arr[x_idx + t]) if (x_idx + n_term < n_ages) else 0.0)
            a_dd_rem = float(np.sum((v ** km) * kp_xt))
            v_term_list.append(A1_rem - P_term * a_dd_rem)
            v_endow_list.append((A1_rem + mEx_t) - P_endow * a_dd_rem)

        # Fackler recursion check on term & endowment reserves
        for t in range(n_term):
            vt_next = v_term_list[t + 1] if (t + 1 < n_term) else 0.0
            ve_next = v_endow_list[t + 1] if (t + 1 < n_term) else 1.0
            qt = float(q_sub[t])
            pt = 1.0 - qt
            term_fackler_err = max(
                term_fackler_err,
                abs((v_term_list[t] + P_term) * (1.0 + i_rate) - (qt * 1.0 + pt * vt_next)),
                abs((v_endow_list[t] + P_endow) * (1.0 + i_rate) - (qt * 1.0 + pt * ve_next)),
            )

        term_block = {
            "term_n": n_term,
            "term_insurance_A1_x_n": A1_term,
            "pure_endowment_nEx": nEx,
            "endowment_insurance_A_x_n": A_endow,
            "temporary_annuity_due_a_dd_x_n": a_dd_term,
            "net_level_term_premium": P_term,
            "net_level_endowment_premium": P_endow,
            "benefit_scaled_term_nsp": benefit * A1_term,
            "benefit_scaled_endowment_nsp": benefit * A_endow,
            "benefit_scaled_term_premium": benefit * P_term,
            "term_reserves": {str(t): benefit * v_term_list[t] for t in range(n_term)},
            "endowment_reserves": {str(t): benefit * v_endow_list[t] for t in range(n_term)},
        }

    verified = bool(
        max_fund_id_err <= TOL_ACTUARIAL
        and fund_id_issue_err <= TOL_ACTUARIAL
        and direct_A_err <= TOL_ACTUARIAL
        and direct_add_err <= TOL_ACTUARIAL * max(1.0, a_dd_x)
        and direct_ex_err <= 1e-11 * max(1.0, float(e_curt[x_idx]))
        and prem_id_err <= TOL_ACTUARIAL
        and l_death_sum_err <= 1e-9 * radix
        and max_fackler_err <= 1e-11
        and max_retro_err <= 1e-10
        and max_alt_err <= TOL_ACTUARIAL
        and term_id_err <= TOL_ACTUARIAL
        and term_fackler_err <= 1e-11
    )

    res = {
        "min_age": min_age,
        "terminal_age_omega": omega,
        "radix": radix,
        "interest_rate": i_rate,
        "discount_factor_v": v,
        "discount_rate_d": d,
        "force_of_interest_delta": delta_force,
        "issue_age": issue_age,
        "benefit": benefit,
        "life_table_summary": {
            "ages": list(range(min_age, omega)),
            "q_x": q_arr.tolist(),
            "p_x": p_arr.tolist(),
            "l_x": l_arr.tolist(),
            "d_x": d_arr.tolist(),
            "e_x_curtate": e_curt.tolist(),
        },
        "whole_life": {
            "curtate_life_expectancy_e_x": float(e_curt[x_idx]),
            "complete_life_expectancy_udd": float(e_curt[x_idx]) + 0.5,
            "A_x": A_x,
            "second_moment_2A_x": A2_x,
            "a_double_dot_x": a_dd_x,
            "a_immediate_x": a_imm_x,
            "net_level_annual_premium_P_x": P_x,
            "variance_insurance_Z": var_z,
            "variance_annuity_Y": var_y,
            "benefit_scaled_nsp": benefit * A_x,
            "benefit_scaled_annual_premium": benefit * P_x,
            "prospective_reserves_V_t": {str(t): benefit * float(V_prosp[t]) for t in sel_durs},
            "unit_prospective_reserves_V_t": {str(t): float(V_prosp[t]) for t in sel_durs},
            "unit_retrospective_reserves_V_t": {str(t): float(V_retro[t]) for t in sel_durs},
        },
        "term_and_endowment": term_block,
    }
    wit = {
        "verified": verified,
        "fundamental_identity_issue_error": fund_id_issue_err,
        "fundamental_identity_max_all_ages_error": max_fund_id_err,
        "direct_vs_recursion_A_x_error": direct_A_err,
        "direct_vs_recursion_a_dd_x_error": direct_add_err,
        "direct_vs_recursion_e_x_error": direct_ex_err,
        "premium_identity_error": prem_id_err,
        "death_sum_equals_radix_error": l_death_sum_err,
        "fackler_recursion_max_error": max_fackler_err,
        "retrospective_vs_prospective_max_error": max_retro_err,
        "annuity_ratio_reserve_max_error": max_alt_err,
        "endowment_fundamental_identity_error": term_id_err,
        "term_endowment_fackler_max_error": term_fackler_err,
    }
    return res, wit, verified


def _solve_cramer_lundberg_block(cfg: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any], bool]:
    _assert_allowed_keys(cfg, _RUIN_KEYS, "ruin")
    lam = _assert_strict_float(cfg.get("claim_arrival_rate", cfg.get("lambda")), "ruin.claim_arrival_rate", strictly_positive=True)
    u = _assert_strict_float(cfg.get("initial_surplus", cfg.get("u", 0.0)), "ruin.initial_surplus", lo=0.0)
    dist = _assert_nonempty_str(cfg.get("claim_distribution", "exponential"), "ruin.claim_distribution", max_len=32).lower()
    cparams = cfg.get("claim_params")
    if not isinstance(cparams, Mapping):
        raise EconomicsOracleError("ruin requires 'claim_params' object.", code="MISSING_PARAM")

    # Build exact MGF M_X(r), M_X'(r), M_X''(r), mean mu_X, second moment E[X^2], and upper pole r_max
    if dist == "exponential":
        _assert_allowed_keys(cparams, frozenset({"rate", "beta", "mean"}), "claim_params(exponential)")
        if "rate" in cparams or "beta" in cparams:
            beta = _assert_strict_float(cparams.get("rate", cparams.get("beta")), "claim_params.rate", strictly_positive=True)
        elif "mean" in cparams:
            beta = 1.0 / _assert_strict_float(cparams["mean"], "claim_params.mean", strictly_positive=True)
        else:
            raise EconomicsOracleError("Exponential claim requires 'rate' (beta) or 'mean'.", code="MISSING_PARAM")
        mu_x = 1.0 / beta
        ex2 = 2.0 / (beta * beta)
        r_max = beta

        def mgf(r: float) -> float:
            return beta / (beta - r)

        def dmgf(r: float) -> float:
            return beta / ((beta - r) ** 2)

        def d2mgf(r: float) -> float:
            return 2.0 * beta / ((beta - r) ** 3)

    elif dist in ("gamma", "erlang"):
        _assert_allowed_keys(cparams, frozenset({"shape", "alpha", "rate", "beta"}), "claim_params(gamma)")
        alpha = _assert_strict_float(cparams.get("shape", cparams.get("alpha")), "claim_params.shape", strictly_positive=True)
        beta = _assert_strict_float(cparams.get("rate", cparams.get("beta")), "claim_params.rate", strictly_positive=True)
        mu_x = alpha / beta
        ex2 = alpha * (alpha + 1.0) / (beta * beta)
        r_max = beta

        def mgf(r: float) -> float:
            return (beta / (beta - r)) ** alpha

        def dmgf(r: float) -> float:
            return alpha * (beta ** alpha) / ((beta - r) ** (alpha + 1.0))

        def d2mgf(r: float) -> float:
            return alpha * (alpha + 1.0) * (beta ** alpha) / ((beta - r) ** (alpha + 2.0))

    elif dist == "hyperexponential":
        _assert_allowed_keys(cparams, frozenset({"weights", "rates"}), "claim_params(hyperexponential)")
        weights = _assert_1d_float_array(cparams.get("weights"), "claim_params.weights", min_len=2, max_len=20, strictly_positive=True)
        rates = _assert_1d_float_array(cparams.get("rates"), "claim_params.rates", min_len=weights.size, max_len=weights.size, strictly_positive=True)
        if abs(float(np.sum(weights)) - 1.0) > 1e-9:
            raise EconomicsOracleError("Hyperexponential weights must sum to 1.0.", code="INVALID_PROBABILITIES")
        mu_x = float(np.sum(weights / rates))
        ex2 = float(np.sum(2.0 * weights / (rates * rates)))
        r_max = float(np.min(rates))

        def mgf(r: float) -> float:
            return float(np.sum(weights * rates / (rates - r)))

        def dmgf(r: float) -> float:
            return float(np.sum(weights * rates / ((rates - r) ** 2)))

        def d2mgf(r: float) -> float:
            return float(np.sum(2.0 * weights * rates / ((rates - r) ** 3)))

    elif dist == "discrete":
        _assert_allowed_keys(cparams, frozenset({"values", "probs"}), "claim_params(discrete)")
        vals = _assert_1d_float_array(cparams.get("values"), "claim_params.values", min_len=1, max_len=MAX_CLAIM_POINTS, strictly_positive=True)
        probs = _assert_1d_float_array(cparams.get("probs"), "claim_params.probs", min_len=vals.size, max_len=vals.size, strictly_positive=True)
        if abs(float(np.sum(probs)) - 1.0) > 1e-9:
            raise EconomicsOracleError("Discrete claim probabilities must sum to 1.0.", code="INVALID_PROBABILITIES")
        mu_x = float(np.sum(probs * vals))
        ex2 = float(np.sum(probs * vals * vals))
        r_max = 500.0 / float(np.max(vals))  # avoid float64 overflow in exp(r*x)

        def mgf(r: float) -> float:
            return float(np.sum(probs * np.exp(r * vals)))

        def dmgf(r: float) -> float:
            return float(np.sum(probs * vals * np.exp(r * vals)))

        def d2mgf(r: float) -> float:
            return float(np.sum(probs * (vals ** 2) * np.exp(r * vals)))
    else:
        raise EconomicsOracleError(
            f"Unsupported claim_distribution {dist!r}. Expected 'exponential', 'gamma', 'hyperexponential', or 'discrete'.",
            code="INVALID_DISTRIBUTION",
        )

    # Premium rate c vs security loading theta: c = (1 + theta) * lambda * mu_X
    has_c = cfg.get("premium_rate") is not None or cfg.get("c") is not None
    has_theta = cfg.get("security_loading") is not None or cfg.get("theta") is not None
    if has_c and has_theta:
        c_rate = _assert_strict_float(cfg.get("premium_rate", cfg.get("c")), "ruin.premium_rate", strictly_positive=True)
        theta = _assert_strict_float(cfg.get("security_loading", cfg.get("theta")), "ruin.security_loading")
        if abs(c_rate - (1.0 + theta) * lam * mu_x) > 1e-8 * max(1.0, c_rate):
            raise EconomicsOracleError(
                "Inconsistent premium_rate and security_loading: must satisfy c == (1 + theta) * lambda * E[X].",
                code="INCONSISTENT_PARAMS",
            )
    elif has_c:
        c_rate = _assert_strict_float(cfg.get("premium_rate", cfg.get("c")), "ruin.premium_rate", strictly_positive=True)
        theta = c_rate / (lam * mu_x) - 1.0
    elif has_theta:
        theta = _assert_strict_float(cfg.get("security_loading", cfg.get("theta")), "ruin.security_loading")
        c_rate = (1.0 + theta) * lam * mu_x
        if c_rate <= 0.0:
            raise EconomicsOracleError("Resulting premium_rate must be > 0.", code="NON_POSITIVE_PARAM")
    else:
        raise EconomicsOracleError("ruin requires either 'premium_rate' (c) or 'security_loading' (theta).", code="MISSING_PARAM")

    net_profit_ok = bool(c_rate > lam * mu_x + 1e-12)
    if not net_profit_ok:
        # Net profit condition violated -> ultimate ruin is certain: psi(u) == 1.0
        res = {
            "claim_distribution": dist,
            "claim_arrival_rate": lam,
            "mean_claim_size": mu_x,
            "second_moment_claim_size": ex2,
            "premium_rate": c_rate,
            "security_loading_theta": theta,
            "initial_surplus_u": u,
            "net_profit_condition_satisfied": False,
            "adjustment_coefficient_R": 0.0,
            "lundberg_upper_bound": 1.0,
            "exact_ruin_probability": 1.0,
        }
        wit = {
            "verified": True,
            "net_profit_condition_satisfied": False,
            "drift_c_minus_lambda_mu": c_rate - lam * mu_x,
        }
        return res, wit, True

    # Solve g(r) = lambda * (M_X(r) - 1) - c * r == 0 on (0, r_max)
    def g_lund(r: float) -> float:
        return lam * (mgf(r) - 1.0) - c_rate * r

    def dg_lund(r: float) -> float:
        return lam * dmgf(r) - c_rate

    def d2g_lund(r: float) -> float:
        return lam * d2mgf(r)

    # Careful bracketing on (0, r_max): start small positive where g(r_lo) < 0, expand toward r_max until g(r_hi) > 0
    r_lo = min(1e-10, 1e-6 * r_max)
    while r_lo > 1e-15 and g_lund(r_lo) >= 0.0:
        r_lo *= 0.1
    if g_lund(r_lo) >= 0.0:
        raise EconomicsOracleError("Failed to bracket negative lower side of Lundberg equation.", code="LUNDBERG_BRACKET_FAILED")

    r_hi = min(0.5 * r_max, max(r_lo * 2.0, 2.0 * theta * mu_x / max(ex2, 1e-12)))
    bracketed = False
    for _ in range(120):
        if r_hi >= r_max:
            r_hi = r_max * (1.0 - 1e-12)
        val_hi = g_lund(r_hi)
        if math.isfinite(val_hi) and val_hi > 0.0:
            bracketed = True
            break
        if dist == "discrete":
            r_hi = min(r_max, r_hi * 1.5)
        else:
            r_hi = 0.5 * (r_hi + r_max)
    if not bracketed:
        raise EconomicsOracleError("Failed to bracket positive upper side of Lundberg equation.", code="LUNDBERG_BRACKET_FAILED")

    R = float(optimize.brentq(g_lund, r_lo, r_hi, xtol=1e-14, rtol=1e-14))
    lund_res = abs(g_lund(R))
    dg0 = dg_lund(0.0)
    dgR = dg_lund(R)
    d2gR = d2g_lund(R)

    lundberg_bound = math.exp(-R * u)
    # Cramér-Lundberg asymptotic constant C = theta * mu_X / (M_X'(R) - c / lambda)
    cramer_const = (theta * mu_x) / (dmgf(R) - c_rate / lam)
    asymptotic_ruin = cramer_const * math.exp(-R * u)

    exact_ruin: float | None = None
    exp_r_closed_err: float | None = None
    exp_c_closed_err: float | None = None
    renewal_ode_err: float | None = None
    exp_checks_ok = True

    if dist == "exponential":
        beta = 1.0 / mu_x
        R_exact = (theta / (1.0 + theta)) * beta
        exact_ruin = (1.0 / (1.0 + theta)) * math.exp(-R_exact * u)
        exp_r_closed_err = abs(R - R_exact)
        exp_c_closed_err = abs(cramer_const - 1.0 / (1.0 + theta))

        # Independent Cramér-Lundberg renewal integro-differential equation witness at surplus u:
        # c * psi'(u) == lambda * psi(u) - lambda * int_0^u psi(u - x) * beta * exp(-beta*x) dx - lambda * exp(-beta*u)
        psi_prime_u = -R_exact * exact_ruin
        conv_int, _ = integrate.quad(
            lambda x: (1.0 / (1.0 + theta)) * math.exp(-R_exact * (u - x)) * beta * math.exp(-beta * x),
            0.0,
            u,
            epsabs=1e-12,
            epsrel=1e-12,
        )
        lhs_ide = c_rate * psi_prime_u
        rhs_ide = lam * exact_ruin - lam * conv_int - lam * math.exp(-beta * u)
        renewal_ode_err = abs(lhs_ide - rhs_ide)
        exp_checks_ok = bool(
            exp_r_closed_err <= TOL_RUIN * max(1.0, R_exact)
            and exp_c_closed_err <= TOL_RUIN
            and renewal_ode_err <= 1e-10 * max(1.0, abs(lhs_ide), lam)
            and exact_ruin <= lundberg_bound + 1e-15
        )

    scale_g = max(1.0, c_rate * R, lam)
    verified = bool(
        R > 0.0
        and lund_res <= TOL_RUIN * scale_g
        and dg0 < 0.0
        and dgR > 0.0
        and d2gR > 0.0
        and 0.0 <= lundberg_bound <= 1.0
        and exp_checks_ok
    )

    res = {
        "claim_distribution": dist,
        "claim_arrival_rate": lam,
        "mean_claim_size": mu_x,
        "second_moment_claim_size": ex2,
        "premium_rate": c_rate,
        "security_loading_theta": theta,
        "initial_surplus_u": u,
        "net_profit_condition_satisfied": True,
        "adjustment_coefficient_R": R,
        "lundberg_upper_bound": lundberg_bound,
        "cramer_lundberg_asymptotic_constant_C": cramer_const,
        "cramer_lundberg_asymptotic_ruin": asymptotic_ruin,
        "exact_ruin_probability": exact_ruin,
        "zero_surplus_ruin_probability": 1.0 / (1.0 + theta),
    }
    wit = {
        "verified": verified,
        "net_profit_condition_satisfied": True,
        "lundberg_equation_residual": lund_res,
        "g_prime_at_0": dg0,
        "g_prime_at_R": dgR,
        "g_double_prime_at_R": d2gR,
        "exponential_R_closed_form_error": exp_r_closed_err,
        "exponential_C_closed_form_error": exp_c_closed_err,
        "exponential_renewal_integro_diff_error": renewal_ode_err,
    }
    return res, wit, verified


def solve_actuarial_life_table_annuity_and_ruin(params: Mapping[str, Any]) -> dict[str, Any]:
    _assert_allowed_keys(params, _ACT_ALLOWED_KEYS, "actuarial_life_table_annuity_and_ruin")
    result: dict[str, Any] = {}
    witness_blocks: dict[str, Any] = {}
    all_ok = True

    if params.get("life_table") is not None:
        if not isinstance(params["life_table"], Mapping):
            raise EconomicsOracleError("Parameter 'life_table' must be an object.", code="INVALID_TYPE")
        r, w, ok = _solve_life_table_block(params["life_table"])
        result["life_table"] = r
        witness_blocks["life_table"] = w
        all_ok = all_ok and ok

    if params.get("ruin") is not None:
        if not isinstance(params["ruin"], Mapping):
            raise EconomicsOracleError("Parameter 'ruin' must be an object.", code="INVALID_TYPE")
        r, w, ok = _solve_cramer_lundberg_block(params["ruin"])
        result["ruin"] = r
        witness_blocks["ruin"] = w
        all_ok = all_ok and ok

    if not result:
        raise EconomicsOracleError(
            "Action 'actuarial_life_table_annuity_and_ruin' requires at least one of 'life_table' or 'ruin'.",
            code="MISSING_PARAM",
        )

    witness = _attach_witness_digest({"verified": all_ok, "subsystems": witness_blocks})
    return _seal_action_response(
        action="actuarial_life_table_annuity_and_ruin",
        result=result,
        witness=witness,
        ok=all_ok,
        certificate_verified=all_ok,
    )


# ---------------------------------------------------------------------------
# 8. Action 6: Microeconomic Consumer Equilibrium & Oligopoly Nash Equilibrium
# ---------------------------------------------------------------------------

_MICRO_ALLOWED_KEYS = frozenset({"consumer", "oligopoly"})
_CONSUMER_KEYS = frozenset({"utility_type", "prices", "income", "weights", "alphas", "rho", "sigma", "good_names"})
_OLIG_KEYS = frozenset(
    {
        "model",
        "demand_intercept",
        "a",
        "demand_slope",
        "b",
        "marginal_costs",
        "quadratic_costs",
        "fixed_costs",
        "firm_names",
        # Stackelberg specific
        "leader_index",
        # Differentiated Bertrand specific
        "intercepts",
        "own_slopes",
        "cross_slopes",
    }
)


def _solve_consumer_block(cfg: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any], bool]:
    _assert_allowed_keys(cfg, _CONSUMER_KEYS, "consumer")
    u_type = _assert_nonempty_str(cfg.get("utility_type", "cobb_douglas"), "consumer.utility_type", max_len=32).lower()
    if u_type not in ("cobb_douglas", "ces"):
        raise EconomicsOracleError(
            f"Unsupported utility_type {u_type!r}. Expected 'cobb_douglas' or 'ces'.",
            code="INVALID_METHOD",
        )
    prices = _assert_1d_float_array(cfg.get("prices"), "consumer.prices", min_len=2, max_len=MAX_MICRO_GOODS, strictly_positive=True)
    n = prices.size
    income = _assert_strict_float(cfg.get("income"), "consumer.income", strictly_positive=True)
    raw_w = cfg.get("weights", cfg.get("alphas"))
    if raw_w is None:
        raise EconomicsOracleError("Consumer problem requires 'weights' (or 'alphas').", code="MISSING_PARAM")
    alphas = _assert_1d_float_array(raw_w, "consumer.weights", min_len=n, max_len=n, strictly_positive=True)
    good_names = _assert_name_list(cfg.get("good_names"), "good_names", n, "good")

    if u_type == "cobb_douglas":
        alpha_sum = float(np.sum(alphas))
        shares = alphas / alpha_sum
        sigma = 1.0
        rho = 0.0

        def marshallian(p_vec: np.ndarray, inc: float) -> np.ndarray:
            return shares * (inc / p_vec)

        def eval_utility(x_vec: np.ndarray) -> float:
            return float(np.exp(np.sum(alphas * np.log(x_vec))))

        def eval_mu(x_vec: np.ndarray, u_val: float) -> np.ndarray:
            return alphas * u_val / x_vec

        def indirect_utility(p_vec: np.ndarray, inc: float) -> float:
            return eval_utility(marshallian(p_vec, inc))

        def expenditure(p_vec: np.ndarray, u_target: float) -> float:
            # u = I^(alpha_sum) * prod((shares_i / p_i)^alpha_i)
            log_k = float(np.sum(alphas * np.log(shares / p_vec)))
            return float(math.exp((math.log(u_target) - log_k) / alpha_sum))

        x_star = marshallian(prices, income)
        u_star = eval_utility(x_star)
        mu_vec = eval_mu(x_star, u_star)
        # Analytic Slutsky: S_{ij} = (I / (p_i p_j)) * (s_i s_j - delta_{ij} s_i)
        S = (income / np.outer(prices, prices)) * (np.outer(shares, shares) - np.diag(shares))
        hicksian = x_star.copy()
        price_index = float(np.exp(np.sum(shares * np.log(prices / shares))))
    else:
        has_rho = cfg.get("rho") is not None
        has_sigma = cfg.get("sigma") is not None
        if has_rho and has_sigma:
            rho = _assert_strict_float(cfg["rho"], "consumer.rho", lo=-50.0, strictly_less_than=1.0)
            sigma = _assert_strict_float(cfg["sigma"], "consumer.sigma", strictly_positive=True, hi=100.0)
            if abs(sigma - 1.0 / (1.0 - rho)) > 1e-8:
                raise EconomicsOracleError("Inconsistent CES parameters: must satisfy sigma == 1 / (1 - rho).", code="INCONSISTENT_PARAMS")
        elif has_rho:
            rho = _assert_strict_float(cfg["rho"], "consumer.rho", lo=-50.0, strictly_less_than=1.0)
            sigma = 1.0 / (1.0 - rho)
        elif has_sigma:
            sigma = _assert_strict_float(cfg["sigma"], "consumer.sigma", strictly_positive=True, hi=100.0)
            rho = 1.0 - 1.0 / sigma
        else:
            raise EconomicsOracleError("CES utility requires 'rho' (< 1) or 'sigma' (> 0).", code="MISSING_PARAM")

        if abs(rho) < 1e-9:
            raise EconomicsOracleError("CES with rho == 0 (sigma == 1) is Cobb-Douglas; pass utility_type='cobb_douglas'.", code="CES_DEGENERATE_RHO")

        def _ces_price_index(p_vec: np.ndarray) -> float:
            terms = (alphas ** sigma) * (p_vec ** (1.0 - sigma))
            return float(np.sum(terms) ** (1.0 / (1.0 - sigma)))

        def marshallian(p_vec: np.ndarray, inc: float) -> np.ndarray:
            num = (alphas ** sigma) * (p_vec ** (-sigma))
            denom = float(np.sum((alphas ** sigma) * (p_vec ** (1.0 - sigma))))
            return (num / denom) * inc

        def eval_utility(x_vec: np.ndarray) -> float:
            return float(np.sum(alphas * (x_vec ** rho)) ** (1.0 / rho))

        def eval_mu(x_vec: np.ndarray, u_val: float) -> np.ndarray:
            return (u_val ** (1.0 - rho)) * alphas * (x_vec ** (rho - 1.0))

        def indirect_utility(p_vec: np.ndarray, inc: float) -> float:
            return inc / _ces_price_index(p_vec)

        def expenditure(p_vec: np.ndarray, u_target: float) -> float:
            return u_target * _ces_price_index(p_vec)

        x_star = marshallian(prices, income)
        u_star = eval_utility(x_star)
        mu_vec = eval_mu(x_star, u_star)
        shares = (prices * x_star) / income
        price_index = _ces_price_index(prices)
        hicksian = u_star * (alphas ** sigma) * (prices ** (-sigma)) * (price_index ** sigma)
        # Analytic Slutsky: S_{ij} = sigma * (I / (p_i p_j)) * (s_i s_j - delta_{ij} s_i)
        S = sigma * (income / np.outer(prices, prices)) * (np.outer(shares, shares) - np.diag(shares))

    # Independent verification checks
    # 1. Walras's Law exact budget exhaustion: p . x* == I
    spending = float(prices @ x_star)
    walras_err = abs(spending - income)

    # 2. MRS == p_i / p_j across all pairs (i, j) & constant Lagrange multiplier MU_i / p_i == lambda
    mu_over_p = mu_vec / prices
    lam_star = float(np.mean(mu_over_p))
    max_mrs_err = 0.0
    mrs_matrix = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(n):
            mrs_ij = float(mu_vec[i] / mu_vec[j])
            mrs_matrix[i, j] = mrs_ij
            max_mrs_err = max(max_mrs_err, abs(mrs_ij - float(prices[i] / prices[j])))

    # 3. Slutsky symmetry, negative semidefiniteness & Euler homogeneity (S p == 0)
    slutsky_sym_err = float(np.max(np.abs(S - S.T)))
    slutsky_eigs = np.linalg.eigvalsh(0.5 * (S + S.T))
    slutsky_max_eig = float(np.max(slutsky_eigs))
    euler_err = float(np.linalg.norm(S @ prices, 2))
    scale_s = max(1.0, float(np.linalg.norm(S, "fro")) * float(np.linalg.norm(prices, 2)))

    # 4. Independent central finite-difference Slutsky cross-check: dx_i/dp_j + x_j * dx_i/dI
    S_fd = np.zeros((n, n), dtype=np.float64)
    h_inc = 1e-6 * income
    dx_di = (marshallian(prices, income + h_inc) - marshallian(prices, income - h_inc)) / (2.0 * h_inc)
    for j in range(n):
        h_p = 1e-6 * prices[j]
        p_plus = prices.copy()
        p_minus = prices.copy()
        p_plus[j] += h_p
        p_minus[j] -= h_p
        dx_dpj = (marshallian(p_plus, income) - marshallian(p_minus, income)) / (2.0 * h_p)
        S_fd[:, j] = dx_dpj + x_star[j] * dx_di
    slutsky_fd_err = float(np.max(np.abs(S - S_fd)))

    # 5. Roy's Identity & Expenditure-Indirect-Utility duality
    v_star = indirect_utility(prices, income)
    dv_di = (indirect_utility(prices, income + h_inc) - indirect_utility(prices, income - h_inc)) / (2.0 * h_inc)
    roy_vec = np.zeros(n, dtype=np.float64)
    for j in range(n):
        h_p = 1e-6 * prices[j]
        p_plus = prices.copy()
        p_minus = prices.copy()
        p_plus[j] += h_p
        p_minus[j] -= h_p
        dv_dpj = (indirect_utility(p_plus, income) - indirect_utility(p_minus, income)) / (2.0 * h_p)
        roy_vec[j] = -dv_dpj / dv_di
    roy_err = float(np.max(np.abs(roy_vec - x_star)))
    exp_duality_err = abs(expenditure(prices, v_star) - income)
    hicks_marshall_err = float(np.max(np.abs(hicksian - x_star)))

    verified = bool(
        walras_err <= 1e-11 * max(1.0, income)
        and max_mrs_err <= 1e-10 * max(1.0, float(np.max(prices) / np.min(prices)))
        and slutsky_sym_err <= 1e-11 * max(1.0, float(np.max(np.abs(S))))
        and slutsky_max_eig <= 1e-11 * max(1.0, float(np.max(np.abs(slutsky_eigs))))
        and euler_err <= 1e-11 * scale_s
        and slutsky_fd_err <= TOL_FD * max(1.0, float(np.max(np.abs(S))))
        and roy_err <= TOL_FD * max(1.0, float(np.max(np.abs(x_star))))
        and exp_duality_err <= 1e-10 * max(1.0, income)
        and hicks_marshall_err <= 1e-10 * max(1.0, float(np.max(np.abs(x_star))))
    )

    res = {
        "utility_type": u_type,
        "n_goods": n,
        "good_names": good_names,
        "prices": prices.tolist(),
        "income": income,
        "weights": alphas.tolist(),
        "elasticity_of_substitution_sigma": sigma,
        "ces_rho": rho,
        "marshallian_demand": x_star.tolist(),
        "hicksian_demand": hicksian.tolist(),
        "budget_shares": shares.tolist(),
        "total_expenditure": spending,
        "utility_star": u_star,
        "indirect_utility": v_star,
        "price_index": price_index,
        "marginal_utilities": mu_vec.tolist(),
        "lagrange_multiplier": lam_star,
        "mrs_matrix": mrs_matrix.tolist(),
        "slutsky_matrix": S.tolist(),
        "slutsky_eigenvalues": slutsky_eigs.tolist(),
    }
    wit = {
        "verified": verified,
        "walras_budget_error": walras_err,
        "max_mrs_vs_price_ratio_error": max_mrs_err,
        "slutsky_symmetry_error": slutsky_sym_err,
        "slutsky_max_eigenvalue": slutsky_max_eig,
        "slutsky_negative_semidefinite": bool(slutsky_max_eig <= 1e-11 * max(1.0, float(np.max(np.abs(slutsky_eigs))))),
        "slutsky_euler_homogeneity_error": euler_err,
        "slutsky_finite_diff_parity_error": slutsky_fd_err,
        "roy_identity_error": roy_err,
        "expenditure_duality_error": exp_duality_err,
        "hicksian_marshallian_duality_error": hicks_marshall_err,
    }
    return res, wit, verified


def _cournot_active_set_solve(
    a: float,
    b: float,
    c: np.ndarray,
    d: np.ndarray,
) -> tuple[np.ndarray, float, float]:
    """Exact O(N log N) active-set solver for N-firm Cournot with linear/quadratic costs."""
    n = c.size
    order = np.argsort(c)
    active: list[int] = []
    q = np.zeros(n, dtype=np.float64)
    p_star = a
    q_tot = 0.0

    for idx in order:
        cand = active + [int(idx)]
        denom = 1.0 + b * float(np.sum(1.0 / (b + d[cand])))
        num = float(np.sum((a - c[cand]) / (b + d[cand])))
        q_cand = num / denom
        p_cand = a - b * q_cand
        if p_cand > c[int(idx)] + 1e-15:
            active = cand
            q_tot = q_cand
            p_star = p_cand
        else:
            break

    for idx in active:
        q[idx] = (p_star - c[idx]) / (b + d[idx])
    q_tot = float(np.sum(q))
    p_star = a - b * q_tot
    return q, q_tot, p_star


def _competitive_benchmark_linear_demand(
    a: float,
    b: float,
    c: np.ndarray,
    d: np.ndarray,
) -> tuple[float, float, float]:
    """Compute exact competitive equilibrium (P_comp, Q_comp, W_comp) for linear demand & quadratic costs."""
    if np.all(d <= 1e-15):
        c_min = float(np.min(c))
        if c_min >= a:
            return a, 0.0, 0.0
        q_comp = (a - c_min) / b
        p_comp = c_min
        w_comp = 0.5 * b * (q_comp ** 2)  # CS + PS (PS=0 under constant MC)
        return p_comp, q_comp, w_comp

    # General case: some or all d_i > 0. If any firm has d_i == 0, supply is flat at min_{d_i==0} c_i.
    flat_c = float(np.min(c[d <= 1e-15])) if np.any(d <= 1e-15) else float("inf")
    pos_idx = np.where(d > 1e-15)[0]

    def excess_supply(p_val: float) -> float:
        q_sup = float(np.sum(np.maximum(0.0, (p_val - c[pos_idx]) / d[pos_idx])))
        q_dem = max(0.0, (a - p_val) / b)
        return q_sup - q_dem

    p_lo = float(np.min(c))
    p_hi = min(a, flat_c)
    if p_lo >= a:
        return a, 0.0, 0.0
    if excess_supply(p_hi) < 0.0:
        # Flat-cost firm supplies the remainder at p = flat_c
        p_comp = flat_c
        q_pos = np.maximum(0.0, (p_comp - c[pos_idx]) / d[pos_idx])
        q_comp = (a - p_comp) / b
        q_flat = q_comp - float(np.sum(q_pos))
        cs = 0.5 * b * (q_comp ** 2)
        ps = float(np.sum(p_comp * q_pos - c[pos_idx] * q_pos - 0.5 * d[pos_idx] * (q_pos ** 2))) + (p_comp - flat_c) * q_flat
        return p_comp, q_comp, cs + ps

    p_comp = float(optimize.brentq(excess_supply, p_lo, p_hi, xtol=1e-14, rtol=1e-14))
    q_pos = np.maximum(0.0, (p_comp - c[pos_idx]) / d[pos_idx])
    q_comp = float(np.sum(q_pos))
    cs = 0.5 * b * (q_comp ** 2)
    ps = float(np.sum(p_comp * q_pos - c[pos_idx] * q_pos - 0.5 * d[pos_idx] * (q_pos ** 2)))
    return p_comp, q_comp, cs + ps


def _solve_oligopoly_block(cfg: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any], bool]:
    _assert_allowed_keys(cfg, _OLIG_KEYS, "oligopoly")
    model = _assert_nonempty_str(cfg.get("model", "cournot"), "oligopoly.model", max_len=32).lower()
    if model not in ("cournot", "bertrand", "stackelberg"):
        raise EconomicsOracleError(
            f"Unsupported oligopoly model {model!r}. Expected 'cournot', 'bertrand', or 'stackelberg'.",
            code="INVALID_METHOD",
        )

    # Differentiated-products Bertrand branch
    if model == "bertrand" and ("intercepts" in cfg or "own_slopes" in cfg or "cross_slopes" in cfg):
        if cfg.get("intercepts") is None or cfg.get("own_slopes") is None or cfg.get("cross_slopes") is None or cfg.get("marginal_costs") is None:
            raise EconomicsOracleError(
                "Differentiated Bertrand requires 'intercepts', 'own_slopes', 'cross_slopes', and 'marginal_costs'.",
                code="MISSING_PARAM",
            )
        alpha = _assert_1d_float_array(cfg["intercepts"], "oligopoly.intercepts", min_len=2, max_len=MAX_OLIGOPOLY_FIRMS, strictly_positive=True)
        n = alpha.size
        beta = _assert_1d_float_array(cfg["own_slopes"], "oligopoly.own_slopes", min_len=n, max_len=n, strictly_positive=True)
        gamma = _assert_2d_float_array(cfg["cross_slopes"], "oligopoly.cross_slopes", min_rows=n, max_rows=n, min_cols=n, max_cols=n, lo=0.0)
        mc = _assert_1d_float_array(cfg["marginal_costs"], "oligopoly.marginal_costs", min_len=n, max_len=n, lo=0.0)
        fc = (
            _assert_1d_float_array(cfg["fixed_costs"], "oligopoly.fixed_costs", min_len=n, max_len=n, lo=0.0)
            if cfg.get("fixed_costs") is not None
            else np.zeros(n, dtype=np.float64)
        )
        firm_names = _assert_name_list(cfg.get("firm_names"), "firm_names", n, "firm")
        if np.any(np.abs(np.diag(gamma)) > 1e-12):
            raise EconomicsOracleError("cross_slopes diagonal entries must be 0.0.", code="INVALID_MATRIX")
        # Demand matrix M: q = alpha - M p, where M = diag(beta) - gamma
        M = np.diag(beta) - gamma
        row_dom = beta - np.sum(gamma, axis=1)
        if float(np.min(row_dom)) <= 1e-12:
            raise EconomicsOracleError(
                "Differentiated Bertrand requires strict diagonal dominance (own_slope > sum of cross_slopes).",
                code="NON_DOMINANT_DEMAND",
            )
        # FOC: (2 diag(beta) - gamma) p* = alpha + beta * mc
        A_foc = 2.0 * np.diag(beta) - gamma
        rhs_foc = alpha + beta * mc
        p_star = np.linalg.solve(A_foc, rhs_foc)
        q_star = alpha - M @ p_star
        if float(np.min(q_star)) < -1e-9:
            raise EconomicsOracleError("Differentiated Bertrand equilibrium produces negative output; check demand intercepts vs costs.", code="NEGATIVE_OUTPUT")
        q_star = np.maximum(q_star, 0.0)
        revs = p_star * q_star
        profits = (p_star - mc) * q_star - fc
        tot_rev = float(np.sum(revs))
        rev_shares = revs / tot_rev if tot_rev > 0.0 else np.zeros(n, dtype=np.float64)
        lerner_firms = np.divide(p_star - mc, p_star, out=np.zeros_like(p_star), where=(p_star > 0.0))
        lerner_weighted = float(rev_shares @ lerner_firms)
        hhi_frac = float(np.sum(rev_shares ** 2))
        hhi_10000 = 10_000.0 * hhi_frac

        # Exact FOC & SOC witness: d pi_i / d p_i = q_i - beta_i*(p_i - mc_i) == 0, d2 pi_i / d p_i^2 = -2*beta_i < 0
        foc_vec = q_star - beta * (p_star - mc)
        max_foc_res = float(np.max(np.abs(foc_vec)))
        soc_all_neg = bool(np.all(-2.0 * beta < 0.0))

        # Consumer surplus & DWL (exact when M is symmetric integrable)
        m_sym_err = float(np.max(np.abs(M - M.T)))
        integrable = bool(m_sym_err <= 1e-10)
        M_sym = 0.5 * (M + M.T)
        M_inv = np.linalg.inv(M_sym)
        cs = 0.5 * float(q_star @ M_inv @ q_star)
        ps = float(np.sum((p_star - mc) * q_star))
        dwl = 0.5 * float((p_star - mc) @ M_sym @ (p_star - mc))

        scale_foc = max(1.0, float(np.max(np.abs(alpha))))
        verified = bool(max_foc_res <= TOL_MICRO * scale_foc and soc_all_neg and dwl >= -1e-10)

        res = {
            "model": "bertrand_differentiated",
            "n_firms": n,
            "firm_names": firm_names,
            "prices": p_star.tolist(),
            "quantities": q_star.tolist(),
            "total_quantity": float(np.sum(q_star)),
            "profits": profits.tolist(),
            "revenue_shares": rev_shares.tolist(),
            "lerner_indices": lerner_firms.tolist(),
            "industry_lerner_index": lerner_weighted,
            "hhi_fraction": hhi_frac,
            "hhi_10000": hhi_10000,
            "consumer_surplus": cs,
            "producer_surplus": ps,
            "total_welfare": cs + ps,
            "deadweight_loss": dwl,
            "demand_integrable_symmetric": integrable,
        }
        wit = {
            "verified": verified,
            "max_nash_foc_residual": max_foc_res,
            "soc_strictly_concave": soc_all_neg,
            "dwl_nonnegative": bool(dwl >= -1e-10),
        }
        return res, wit, verified

    # Homogeneous linear inverse demand P(Q) = a - b*Q
    a = _assert_strict_float(cfg.get("demand_intercept", cfg.get("a")), "oligopoly.demand_intercept", strictly_positive=True)
    b = _assert_strict_float(cfg.get("demand_slope", cfg.get("b")), "oligopoly.demand_slope", strictly_positive=True)
    if cfg.get("marginal_costs") is None:
        raise EconomicsOracleError("Homogeneous oligopoly requires 'marginal_costs'.", code="MISSING_PARAM")
    mc = _assert_1d_float_array(cfg["marginal_costs"], "oligopoly.marginal_costs", min_len=2, max_len=MAX_OLIGOPOLY_FIRMS, lo=0.0)
    n = mc.size
    dc = (
        _assert_1d_float_array(cfg["quadratic_costs"], "oligopoly.quadratic_costs", min_len=n, max_len=n, lo=0.0)
        if cfg.get("quadratic_costs") is not None
        else np.zeros(n, dtype=np.float64)
    )
    fc = (
        _assert_1d_float_array(cfg["fixed_costs"], "oligopoly.fixed_costs", min_len=n, max_len=n, lo=0.0)
        if cfg.get("fixed_costs") is not None
        else np.zeros(n, dtype=np.float64)
    )
    firm_names = _assert_name_list(cfg.get("firm_names"), "firm_names", n, "firm")

    if float(np.min(mc)) >= a:
        raise EconomicsOracleError("All firms have marginal cost >= demand intercept (zero-trade market).", code="NO_VIABLE_MARKET")

    p_comp, q_comp, w_comp = _competitive_benchmark_linear_demand(a, b, mc, dc)

    if model == "cournot":
        q_star, q_tot, p_star = _cournot_active_set_solve(a, b, mc, dc)
        mc_at_q = mc + dc * q_star
        profits = p_star * q_star - (fc + mc * q_star + 0.5 * dc * (q_star ** 2))
        shares = q_star / q_tot if q_tot > 0.0 else np.zeros(n, dtype=np.float64)
        lerner_firms = np.where(q_star > 0.0, (p_star - mc_at_q) / p_star, 0.0)
        lerner_ind = float(shares @ lerner_firms)
        hhi_frac = float(np.sum(shares ** 2))
        hhi_10000 = 10_000.0 * hhi_frac
        cs = 0.5 * b * (q_tot ** 2)
        ps = float(np.sum(p_star * q_star - mc * q_star - 0.5 * dc * (q_star ** 2)))
        dwl = max(0.0, w_comp - (cs + ps))
        demand_elast_abs = p_star / (b * q_tot) if q_tot > 0.0 else float("inf")

        # Exact KKT Nash best-response verification
        grad = p_star - mc_at_q - b * q_star
        active_mask = q_star > 1e-12
        max_active_foc = float(np.max(np.abs(grad[active_mask]))) if np.any(active_mask) else 0.0
        max_inactive_viol = float(np.max(np.maximum(grad[~active_mask], 0.0))) if np.any(~active_mask) else 0.0
        max_comp_slack = float(np.max(np.abs(q_star * grad)))
        soc_ok = bool(np.all(-(2.0 * b + dc) < 0.0))

        # Cournot-HHI-Lerner identity when d_i == 0: L_bar * |eps_D| == HHI_frac
        const_mc = bool(np.all(dc <= 1e-15))
        hhi_lerner_err = abs(lerner_ind * demand_elast_abs - hhi_frac) if const_mc else 0.0

        # Numerical unilateral deviation check
        eps_dev = 1e-4 * max(1.0, q_tot / float(n))
        dev_ok = True
        for i in range(n):
            q_other = q_tot - q_star[i]
            for dq in (-eps_dev, eps_dev):
                qi_try = max(0.0, q_star[i] + dq)
                pi_try = (a - b * (q_other + qi_try)) * qi_try - (fc[i] + mc[i] * qi_try + 0.5 * dc[i] * (qi_try ** 2))
                if pi_try > profits[i] + 1e-10 * max(1.0, abs(profits[i])):
                    dev_ok = False

        verified = bool(
            max_active_foc <= TOL_MICRO * max(1.0, a)
            and max_inactive_viol <= TOL_MICRO * max(1.0, a)
            and max_comp_slack <= TOL_MICRO * max(1.0, a * q_tot)
            and soc_ok
            and dev_ok
            and hhi_lerner_err <= 1e-10
        )

        res = {
            "model": "cournot",
            "n_firms": n,
            "firm_names": firm_names,
            "market_price": p_star,
            "total_quantity": q_tot,
            "quantities": q_star.tolist(),
            "marginal_costs_at_eq": mc_at_q.tolist(),
            "profits": profits.tolist(),
            "market_shares": shares.tolist(),
            "lerner_indices": lerner_firms.tolist(),
            "industry_lerner_index": lerner_ind,
            "demand_elasticity_magnitude": demand_elast_abs,
            "hhi_fraction": hhi_frac,
            "hhi_10000": hhi_10000,
            "consumer_surplus": cs,
            "producer_surplus": ps,
            "total_welfare": cs + ps,
            "competitive_price": p_comp,
            "competitive_quantity": q_comp,
            "deadweight_loss": dwl,
        }
        wit = {
            "verified": verified,
            "max_active_nash_foc_residual": max_active_foc,
            "max_inactive_kkt_violation": max_inactive_viol,
            "max_complementary_slackness": max_comp_slack,
            "soc_strictly_concave": soc_ok,
            "no_profitable_unilateral_deviation": dev_ok,
            "cournot_hhi_lerner_identity_error": hhi_lerner_err,
        }
        return res, wit, verified

    if model == "bertrand":
        if np.any(dc > 1e-15):
            raise EconomicsOracleError(
                "Homogeneous-goods Bertrand requires constant marginal costs (quadratic_costs == 0).",
                code="UNSUPPORTED_BERTRAND_COST",
            )
        order = np.argsort(mc)
        c1 = float(mc[order[0]])
        c2 = float(mc[order[1]])
        p_monop = 0.5 * (a + c1)
        q_star = np.zeros(n, dtype=np.float64)

        if abs(c1 - c2) <= 1e-12:
            # Bertrand paradox: symmetric lowest cost => P* = c1, split equally among tied lowest-cost firms
            p_star = c1
            q_tot = (a - p_star) / b
            tied = np.where(np.abs(mc - c1) <= 1e-12)[0]
            q_star[tied] = q_tot / float(tied.size)
            regime = "bertrand_paradox_marginal_cost"
            foc_res = abs(p_star - c1)
        else:
            # Asymmetric limit pricing: lowest-cost firm captures entire market at min(c2, P_monopoly)
            p_star = min(c2, p_monop)
            q_tot = (a - p_star) / b
            q_star[int(order[0])] = q_tot
            if p_monop < c2:
                regime = "unconstrained_monopoly_winner"
                foc_res = abs((a - 2.0 * p_star + c1) / b)  # d pi / d p == 0
            else:
                regime = "limit_pricing_at_second_lowest_cost"
                # At limit price c2, raising price loses all demand; lowering price gives d pi / d p > 0
                d_pi_dp_left = (a - 2.0 * p_star + c1) / b
                foc_res = 0.0 if d_pi_dp_left >= -1e-12 else abs(d_pi_dp_left)

        profits = (p_star - mc) * q_star - fc
        shares = q_star / q_tot if q_tot > 0.0 else np.zeros(n, dtype=np.float64)
        lerner_firms = np.where(q_star > 0.0, (p_star - mc) / p_star, 0.0) if p_star > 0.0 else np.zeros(n, dtype=np.float64)
        lerner_ind = float(shares @ lerner_firms)
        hhi_frac = float(np.sum(shares ** 2))
        hhi_10000 = 10_000.0 * hhi_frac
        cs = 0.5 * b * (q_tot ** 2)
        ps = float(np.sum((p_star - mc) * q_star))
        dwl = max(0.0, w_comp - (cs + ps))
        no_rival_undercut = bool(all(mc[i] >= p_star - 1e-12 for i in range(n) if i != int(order[0])))
        verified = bool(foc_res <= TOL_MICRO * max(1.0, a) and no_rival_undercut)

        res = {
            "model": "bertrand_homogeneous",
            "regime": regime,
            "n_firms": n,
            "firm_names": firm_names,
            "market_price": p_star,
            "total_quantity": q_tot,
            "quantities": q_star.tolist(),
            "profits": profits.tolist(),
            "market_shares": shares.tolist(),
            "lerner_indices": lerner_firms.tolist(),
            "industry_lerner_index": lerner_ind,
            "hhi_fraction": hhi_frac,
            "hhi_10000": hhi_10000,
            "consumer_surplus": cs,
            "producer_surplus": ps,
            "total_welfare": cs + ps,
            "competitive_price": p_comp,
            "competitive_quantity": q_comp,
            "deadweight_loss": dwl,
        }
        wit = {
            "verified": verified,
            "max_nash_foc_residual": foc_res,
            "no_profitable_rival_undercut": no_rival_undercut,
        }
        return res, wit, verified

    # Stackelberg: 1 leader (leader_index, default 0) + M simultaneous Cournot followers
    leader_idx = _assert_strict_int(cfg.get("leader_index", 0), "oligopoly.leader_index", lo=0, hi=n - 1)
    f_indices = [i for i in range(n) if i != leader_idx]
    c_L, d_L, f_L = float(mc[leader_idx]), float(dc[leader_idx]), float(fc[leader_idx])
    c_F = mc[f_indices]
    d_F = dc[f_indices]
    m_fol = len(f_indices)

    def _followers_br(q_l: float) -> tuple[np.ndarray, float, float]:
        return _cournot_active_set_solve(a - b * q_l, b, c_F, d_F)

    def _leader_profit(q_l: float) -> float:
        _, _, p_v = _followers_br(q_l)
        return p_v * q_l - (f_L + c_L * q_l + 0.5 * d_L * (q_l ** 2))

    # Enumerate exact active-follower regimes S_0, S_1, ..., S_M (sorted by follower c_j ascending)
    f_order = np.argsort(c_F)
    best_q_l = 0.0
    best_pi_l = -float("inf")
    best_regime_foc = 0.0
    best_is_interior = True

    for k_act in range(m_fol + 1):
        if k_act == 0:
            a_tilde = a
            b_tilde = b
            p_lo_reg = -float("inf")
            p_hi_reg = float(c_F[f_order[0]])
        else:
            sel = f_order[:k_act]
            B_k = float(np.sum(1.0 / (b + d_F[sel])))
            C_k = float(np.sum(c_F[sel] / (b + d_F[sel])))
            a_tilde = (a + b * C_k) / (1.0 + b * B_k)
            b_tilde = b / (1.0 + b * B_k)
            p_lo_reg = float(c_F[f_order[k_act - 1]])
            p_hi_reg = float(c_F[f_order[k_act]]) if k_act < m_fol else float("inf")

        # P(q_L) = a_tilde - b_tilde * q_L in [p_lo_reg, p_hi_reg]
        # => q_L in [(a_tilde - p_hi_reg)/b_tilde, (a_tilde - p_lo_reg)/b_tilde] intersect [0, a/b]
        q_lo = 0.0 if math.isinf(p_hi_reg) else max(0.0, (a_tilde - p_hi_reg) / b_tilde)
        q_hi = (a / b) if math.isinf(p_lo_reg) else min(a / b, (a_tilde - p_lo_reg) / b_tilde)
        if q_lo > q_hi + 1e-12:
            continue
        q_hi = max(q_lo, q_hi)
        q_unc = (a_tilde - c_L) / (2.0 * b_tilde + d_L)
        q_cand = min(max(q_unc, q_lo), q_hi)
        pi_cand = _leader_profit(q_cand)
        if pi_cand > best_pi_l:
            best_pi_l = pi_cand
            best_q_l = q_cand
            is_int = (q_cand > q_lo + 1e-11) and (q_cand < q_hi - 1e-11)
            best_is_interior = is_int
            best_regime_foc = abs(a_tilde - c_L - (2.0 * b_tilde + d_L) * q_cand) if is_int else 0.0

    q_f_star, q_f_tot, p_star = _followers_br(best_q_l)
    q_star = np.zeros(n, dtype=np.float64)
    q_star[leader_idx] = best_q_l
    for pos, orig_idx in enumerate(f_indices):
        q_star[orig_idx] = q_f_star[pos]
    q_tot = float(np.sum(q_star))
    p_star = a - b * q_tot
    mc_at_q = mc + dc * q_star
    profits = p_star * q_star - (fc + mc * q_star + 0.5 * dc * (q_star ** 2))
    shares = q_star / q_tot if q_tot > 0.0 else np.zeros(n, dtype=np.float64)
    lerner_firms = np.where(q_star > 0.0, (p_star - mc_at_q) / p_star, 0.0)
    lerner_ind = float(shares @ lerner_firms)
    hhi_frac = float(np.sum(shares ** 2))
    hhi_10000 = 10_000.0 * hhi_frac
    cs = 0.5 * b * (q_tot ** 2)
    ps = float(np.sum(p_star * q_star - mc * q_star - 0.5 * dc * (q_star ** 2)))
    dwl = max(0.0, w_comp - (cs + ps))

    # Verify follower Cournot FOC given q_L*
    fol_grad = p_star - (c_F + d_F * q_f_star) - b * q_f_star
    fol_act = q_f_star > 1e-12
    max_fol_foc = float(np.max(np.abs(fol_grad[fol_act]))) if np.any(fol_act) else 0.0
    max_fol_inact = float(np.max(np.maximum(fol_grad[~fol_act], 0.0))) if np.any(~fol_act) else 0.0

    # Verify leader subgame-perfect optimality via direct backward-induction perturbation
    eps_l = 1e-4 * max(1.0, best_q_l)
    pi_l_star = float(profits[leader_idx])
    pi_l_minus = _leader_profit(max(0.0, best_q_l - eps_l))
    pi_l_plus = _leader_profit(best_q_l + eps_l)
    leader_local_opt = (pi_l_minus <= pi_l_star + 1e-10 * max(1.0, abs(pi_l_star))) and (
        pi_l_plus <= pi_l_star + 1e-10 * max(1.0, abs(pi_l_star))
    )

    verified = bool(
        best_regime_foc <= TOL_MICRO * max(1.0, a)
        and max_fol_foc <= TOL_MICRO * max(1.0, a)
        and max_fol_inact <= TOL_MICRO * max(1.0, a)
        and leader_local_opt
    )

    res = {
        "model": "stackelberg",
        "n_firms": n,
        "firm_names": firm_names,
        "leader_index": leader_idx,
        "leader_name": firm_names[leader_idx],
        "leader_quantity": best_q_l,
        "leader_profit": pi_l_star,
        "leader_interior_optimum": best_is_interior,
        "market_price": p_star,
        "total_quantity": q_tot,
        "quantities": q_star.tolist(),
        "marginal_costs_at_eq": mc_at_q.tolist(),
        "profits": profits.tolist(),
        "market_shares": shares.tolist(),
        "lerner_indices": lerner_firms.tolist(),
        "industry_lerner_index": lerner_ind,
        "hhi_fraction": hhi_frac,
        "hhi_10000": hhi_10000,
        "consumer_surplus": cs,
        "producer_surplus": ps,
        "total_welfare": cs + ps,
        "competitive_price": p_comp,
        "competitive_quantity": q_comp,
        "deadweight_loss": dwl,
    }
    wit = {
        "verified": verified,
        "leader_backward_induction_foc_residual": best_regime_foc,
        "max_follower_nash_foc_residual": max_fol_foc,
        "max_inactive_follower_kkt_violation": max_fol_inact,
        "leader_subgame_perfect_local_opt": leader_local_opt,
    }
    return res, wit, verified


def solve_micro_consumer_equilibrium_and_cournot(params: Mapping[str, Any]) -> dict[str, Any]:
    _assert_allowed_keys(params, _MICRO_ALLOWED_KEYS, "micro_consumer_equilibrium_and_cournot")
    result: dict[str, Any] = {}
    witness_blocks: dict[str, Any] = {}
    all_ok = True

    if params.get("consumer") is not None:
        if not isinstance(params["consumer"], Mapping):
            raise EconomicsOracleError("Parameter 'consumer' must be an object.", code="INVALID_TYPE")
        r, w, ok = _solve_consumer_block(params["consumer"])
        result["consumer"] = r
        witness_blocks["consumer"] = w
        all_ok = all_ok and ok

    if params.get("oligopoly") is not None:
        if not isinstance(params["oligopoly"], Mapping):
            raise EconomicsOracleError("Parameter 'oligopoly' must be an object.", code="INVALID_TYPE")
        r, w, ok = _solve_oligopoly_block(params["oligopoly"])
        result["oligopoly"] = r
        witness_blocks["oligopoly"] = w
        all_ok = all_ok and ok

    if not result:
        raise EconomicsOracleError(
            "Action 'micro_consumer_equilibrium_and_cournot' requires at least one of 'consumer' or 'oligopoly'.",
            code="MISSING_PARAM",
        )

    witness = _attach_witness_digest({"verified": all_ok, "subsystems": witness_blocks})
    return _seal_action_response(
        action="micro_consumer_equilibrium_and_cournot",
        result=result,
        witness=witness,
        ok=all_ok,
        certificate_verified=all_ok,
    )


# ---------------------------------------------------------------------------
# 9. Independent Response Witness & Anti-Tamper Verifier
# ---------------------------------------------------------------------------


def verify_economics_supply_chain_actuarial_witness(response_doc: Any) -> dict[str, Any]:
    """Independently verify SHA-256 integrity, Owner-Sovereign contract, and core domain invariants."""
    errors: list[str] = []
    if not isinstance(response_doc, Mapping):
        return {"valid": False, "action": None, "errors": ["Response must be a JSON object."]}

    action = response_doc.get("action")
    if action not in VALID_ACTIONS:
        errors.append(f"Unknown or missing action: {action!r}.")
    if response_doc.get("ok") is not True or response_doc.get("certificate_verified") is not True:
        errors.append("Response does not report ok=True and certificate_verified=True.")
    if not validate_owner_sovereign_contract(response_doc.get("owner_sovereign")):
        errors.append("Owner-sovereign contract violated or missing.")

    result = response_doc.get("result")
    witness = response_doc.get("witness")
    if not isinstance(result, Mapping) or not isinstance(witness, Mapping):
        return {"valid": False, "action": action, "errors": errors + ["Missing 'result' or 'witness' object."]}

    # 1. Verify witness_sha256
    claimed_w = witness.get("witness_sha256")
    w_body = {k: v for k, v in witness.items() if k != "witness_sha256"}
    re_w = _canonical_sha256(w_body)
    if not isinstance(claimed_w, str) or not hmac.compare_digest(claimed_w, re_w):
        errors.append("witness_sha256 mismatch (witness tampered).")

    # 2. Verify top-level sha256
    claimed_top = response_doc.get("sha256")
    re_top = _canonical_sha256(
        {
            "action": response_doc.get("action"),
            "ok": response_doc.get("ok"),
            "certificate_verified": response_doc.get("certificate_verified"),
            "result": result,
            "witness": witness,
        }
    )
    if not isinstance(claimed_top, str) or not hmac.compare_digest(claimed_top, re_top):
        errors.append("Top-level response sha256 mismatch (response tampered).")

    if witness.get("verified") is not True:
        errors.append("Witness reports verified != True.")

    # 3. Domain-specific independent spot re-checks (detect result tampering even if hash were bypassed)
    try:
        if action == "econometrics_ols_iv_2sls_panel":
            meth = result.get("method")
            if meth == "ols":
                if abs(float(result["leverage_sum"]) - float(result["n_params"])) > 1e-8 * float(result["n_params"]):
                    errors.append("OLS leverage_sum != n_params.")
                if abs(float(result["sst"]) - (float(result["sse"]) + float(result["ssr"]))) > 1e-8 * max(1.0, float(result["sst"])):
                    errors.append("OLS ANOVA SST != SSE + SSR.")
            elif meth == "iv_2sls":
                if int(result["n_instruments"]) < int(result["n_regressors"]):
                    errors.append("IV/2SLS underidentified.")
            elif meth == "panel_fe":
                b_fe = np.array(result["coefficients_fe"], dtype=np.float64)
                b_lsdv = np.array(result["lsdv_coefficients"], dtype=np.float64)
                if float(np.max(np.abs(b_fe - b_lsdv))) > 1e-9 * max(1.0, float(np.max(np.abs(b_fe)))):
                    errors.append("Panel FE vs LSDV coefficients mismatch.")

        elif action == "leontief_input_output_and_macro":
            if "leontief" in result and result["leontief"].get("productive") is True:
                leo = result["leontief"]
                if float(leo["spectral_radius"]) >= 1.0:
                    errors.append("Productive Leontief has spectral_radius >= 1.")
                if abs(float(leo["total_value_added_gdp"]) - float(leo["total_final_demand_gdp"])) > 1e-8 * max(1.0, float(leo["total_final_demand_gdp"])):
                    errors.append("Leontief GDP value-added != final-demand.")
            if "solow_swan" in result:
                ss = result["solow_swan"]["steady_state"]
                gr = result["solow_swan"]["golden_rule"]
                if abs(float(ss["investment_star"]) - float(ss["breakeven_investment"])) > 1e-9 * max(1.0, float(ss["investment_star"])):
                    errors.append("Solow investment != breakeven investment.")
                if abs(float(gr["s_gold"]) - float(result["solow_swan"]["parameters"]["alpha"])) > 1e-12:
                    errors.append("Solow golden rule s_gold != alpha.")

        elif action == "supply_chain_eoq_newsvendor_bullwhip":
            if "newsvendor" in result:
                nv = result["newsvendor"]
                if abs(float(nv["in_stock_probability_type1"]) - float(nv["critical_fractile"])) > 1e-10:
                    errors.append("Newsvendor F(Q*) != critical fractile.")
                if abs(float(nv["expected_profit"]) - float(nv["expected_profit_closed_form"])) > 1e-9 * max(1.0, abs(float(nv["expected_profit"]))):
                    errors.append("Newsvendor expected profit closed-form mismatch.")
            if "bullwhip" in result:
                bw = result["bullwhip"]
                if float(bw["decentralized_multi_echelon_bound"]) + 1e-12 < float(bw["centralized_multi_echelon_bound"]):
                    errors.append("Bullwhip decentralized bound < centralized bound.")

        elif action == "facility_location_and_transport_milp":
            if result.get("mode") == "transportation" and result.get("feasible") is True:
                if abs(float(result["total_cost"]) - float(result["dual_objective"])) > 1e-6 * max(1.0, abs(float(result["total_cost"]))):
                    errors.append("Transportation LP strong duality gap exceeded.")
            elif result.get("mode") == "cflp" and result.get("feasible") is True:
                if abs((float(result["fixed_cost_total"]) + float(result["shipping_cost_total"])) - float(result["total_cost"])) > 1e-6 * max(1.0, abs(float(result["total_cost"]))):
                    errors.append("CFLP fixed + shipping != total_cost.")
                if float(result["mip_dual_bound"]) > float(result["total_cost"]) + 1e-5 * max(1.0, abs(float(result["total_cost"]))):
                    errors.append("CFLP dual bound exceeds primal objective.")

        elif action == "actuarial_life_table_annuity_and_ruin":
            if "life_table" in result:
                lt = result["life_table"]
                wl = lt["whole_life"]
                d_rate = float(lt["discount_rate_d"])
                if abs(float(wl["A_x"]) + d_rate * float(wl["a_double_dot_x"]) - 1.0) > 1e-11:
                    errors.append("Fundamental actuarial identity A_x + d * a_dd_x != 1.0.")
                if abs(float(wl["net_level_annual_premium_P_x"]) * float(wl["a_double_dot_x"]) - float(wl["A_x"])) > 1e-11:
                    errors.append("Actuarial equivalence P_x * a_dd_x != A_x.")
            if "ruin" in result and result["ruin"].get("net_profit_condition_satisfied") is True:
                rn = result["ruin"]
                R_val = float(rn["adjustment_coefficient_R"])
                u_val = float(rn["initial_surplus_u"])
                if abs(float(rn["lundberg_upper_bound"]) - math.exp(-R_val * u_val)) > 1e-12:
                    errors.append("Lundberg upper bound != exp(-R*u).")

        elif action == "micro_consumer_equilibrium_and_cournot":
            if "consumer" in result:
                co = result["consumer"]
                p_arr = np.array(co["prices"], dtype=np.float64)
                x_arr = np.array(co["marshallian_demand"], dtype=np.float64)
                if abs(float(p_arr @ x_arr) - float(co["income"])) > 1e-9 * max(1.0, float(co["income"])):
                    errors.append("Consumer Walras's Law violated (p . x != I).")
                S_arr = np.array(co["slutsky_matrix"], dtype=np.float64)
                if float(np.max(np.abs(S_arr - S_arr.T))) > 1e-9 * max(1.0, float(np.max(np.abs(S_arr)))):
                    errors.append("Slutsky matrix not symmetric.")
            if "oligopoly" in result:
                ol = result["oligopoly"]
                if float(ol["deadweight_loss"]) < -1e-9:
                    errors.append("Oligopoly deadweight loss negative.")
    except (KeyError, TypeError, ValueError) as exc:
        errors.append(f"Malformed domain payload structure: {exc}")

    return {"valid": len(errors) == 0, "action": action, "errors": errors}


# ---------------------------------------------------------------------------
# 10. OpenAI Tool Schema & Canonical Fuzzer-Hardened Dispatcher
# ---------------------------------------------------------------------------

ECONOMICS_SUPPLY_CHAIN_ACTUARIAL_ORACLE_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": (
            "Tool #178: Macro/Micro Economics, Econometrics, Supply-Chain Operations & Actuarial/Insurance Risk Witness Oracle. "
            "Supports 6 independently machine-verified actions: "
            "(1) `econometrics_ols_iv_2sls_panel` (OLS + HC0/HC1/HC2/HC3 SEs, IV/2SLS + 1st-stage F + Sargan-Hansen J-test + "
            "Wu-Hausman + orthogonal normal equations, Panel Fixed-Effects within demeaning + exact LSDV parity + Swamy-Arora RE + Hausman test), "
            "(2) `leontief_input_output_and_macro` (Leontief Input-Output x=(I-A)^{-1}d + Hawkins-Simon spectral radius + multipliers + shocks, "
            "IS-LM equilibrium & crowding-out, Solow-Swan steady state & Golden Rule s_gold==alpha), "
            "(3) `supply_chain_eoq_newsvendor_bullwhip` (EOQ/EPQ + all-units/incremental discounts, Newsvendor critical fractile + normal loss + quad parity, "
            "(Q,R) stochastic lead-time safety stock / CSL / fill rate / Hadley-Whitin 2D KKT, Chen-Drezner-Ryan-Simchi-Levi Bullwhip bound), "
            "(4) `facility_location_and_transport_milp` (HiGHS Transportation LP with exact strong duality + Capacitated Facility Location CFLP MILP with MIP dual-bound witness), "
            "(5) `actuarial_life_table_annuity_and_ruin` (Life tables, A_x + d*a_double_dot_x == 1.0, net premiums, prospective/retrospective reserves + Fackler recursion, "
            "Cramer-Lundberg adjustment coefficient R & exact exponential ruin probability), "
            "(6) `micro_consumer_equilibrium_and_cournot` (N-good Cobb-Douglas & CES Walras/MRS/Slutsky symmetry+NSD, N-firm Cournot/Bertrand/Stackelberg Nash equilibrium, Lerner, HHI, DWL)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": list(VALID_ACTIONS),
                    "description": "Economics / econometrics / supply-chain / actuarial oracle action to execute.",
                },
                "params": {
                    "type": "object",
                    "description": "Optional nested action parameters object (parameters may also be passed flat at top level).",
                },
            },
            "required": ["action"],
            "additionalProperties": True,
        },
    },
}

OPENAI_TOOL_SCHEMA = ECONOMICS_SUPPLY_CHAIN_ACTUARIAL_ORACLE_SCHEMA
TOOL_SCHEMA = ECONOMICS_SUPPLY_CHAIN_ACTUARIAL_ORACLE_SCHEMA


def get_openai_tool_schema() -> dict[str, Any]:
    return copy.deepcopy(ECONOMICS_SUPPLY_CHAIN_ACTUARIAL_ORACLE_SCHEMA)


def dispatch_economics_supply_chain_actuarial_oracle(
    payload: Any = _UNSET,
    *_extra: Any,
) -> dict[str, Any]:
    """Canonical fuzzer-safe entrypoint accepting dict (flat or nested `params`), JSON string, or `(action, params)`."""
    chosen_action: str | None = None
    try:
        if payload is _UNSET:
            return _error_response("Missing required 'payload' argument.", code="MISSING_PAYLOAD")
        if len(_extra) > 1:
            return _error_response("Too many positional arguments.", code="TOO_MANY_ARGS")

        p_dict: dict[str, Any]
        if len(_extra) == 1:
            raw_act = payload
            raw_params = _extra[0]
            if not isinstance(raw_act, str) or not raw_act.strip():
                return _error_response("Argument 'action' must be a non-empty string.", code="INVALID_ACTION")
            chosen_action = raw_act.strip()
            if raw_params is None:
                return _error_response("Argument 'params' cannot be None.", action=chosen_action, code="INVALID_PAYLOAD")
            if isinstance(raw_params, str):
                if len(raw_params.encode("utf-8", errors="strict")) > MAX_JSON_ARG_BYTES:
                    return _error_response("JSON payload exceeds MAX_JSON_ARG_BYTES.", action=chosen_action, code="PAYLOAD_TOO_LARGE")
                decoded = json.loads(raw_params) if raw_params.strip() else {}
                if not isinstance(decoded, dict):
                    return _error_response("JSON payload must decode to an object.", action=chosen_action, code="INVALID_PAYLOAD")
                p_dict = decoded
            elif isinstance(raw_params, Mapping):
                p_dict = dict(raw_params)
            else:
                return _error_response(
                    f"Argument 'params' must be a dict or JSON object string, got {type(raw_params).__name__}.",
                    action=chosen_action,
                    code="INVALID_PAYLOAD",
                )
        else:
            if payload is None:
                return _error_response("Payload cannot be None.", code="NONE_PAYLOAD")
            if isinstance(payload, str):
                if len(payload.encode("utf-8", errors="strict")) > MAX_JSON_ARG_BYTES:
                    return _error_response("JSON payload exceeds MAX_JSON_ARG_BYTES.", code="PAYLOAD_TOO_LARGE")
                stripped = payload.strip()
                if not stripped:
                    return _error_response("Empty JSON payload string.", code="MALFORMED_JSON")
                parsed = json.loads(stripped)
                if not isinstance(parsed, dict):
                    return _error_response("JSON payload must decode to an object.", code="INVALID_ROOT")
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
                raw_in = parsed["params"]
                if isinstance(raw_in, str):
                    if len(raw_in.encode("utf-8", errors="strict")) > MAX_JSON_ARG_BYTES:
                        return _error_response("JSON 'params' exceeds MAX_JSON_ARG_BYTES.", action=chosen_action, code="PAYLOAD_TOO_LARGE")
                    decoded = json.loads(raw_in) if raw_in.strip() else {}
                    if not isinstance(decoded, dict):
                        return _error_response("Field 'params' must decode to an object.", action=chosen_action, code="INVALID_PARAMS")
                    p_dict = decoded
                elif isinstance(raw_in, Mapping):
                    p_dict = dict(raw_in)
                else:
                    return _error_response(
                        "Field 'params' must be an object or JSON object string.",
                        action=chosen_action,
                        code="INVALID_PARAMS",
                    )
                extra_top = set(parsed.keys()) - {"action", "params"}
                if extra_top:
                    return _error_response(
                        f"Unexpected keys alongside 'params': {sorted(extra_top)}.",
                        action=chosen_action,
                        code="UNKNOWN_KEYS",
                    )
            else:
                p_dict = {k: v for k, v in parsed.items() if k != "action"}

        if chosen_action is None or len(chosen_action) > 128 or chosen_action not in VALID_ACTIONS:
            return _error_response(
                f"Unknown action {chosen_action!r}. Valid actions: {list(VALID_ACTIONS)}.",
                action=(chosen_action[:128] if isinstance(chosen_action, str) else None),
                code="UNKNOWN_ACTION",
            )

        _validate_input_tree(p_dict)

        if chosen_action == "econometrics_ols_iv_2sls_panel":
            res = solve_econometrics_ols_iv_2sls_panel(p_dict)
        elif chosen_action == "leontief_input_output_and_macro":
            res = solve_leontief_input_output_and_macro(p_dict)
        elif chosen_action == "supply_chain_eoq_newsvendor_bullwhip":
            res = solve_supply_chain_eoq_newsvendor_bullwhip(p_dict)
        elif chosen_action == "facility_location_and_transport_milp":
            res = solve_facility_location_and_transport_milp(p_dict)
        elif chosen_action == "actuarial_life_table_annuity_and_ruin":
            res = solve_actuarial_life_table_annuity_and_ruin(p_dict)
        else:
            res = solve_micro_consumer_equilibrium_and_cournot(p_dict)

        clean = _sanitize_for_strict_json(res)
        json.dumps(clean, allow_nan=False)
        return clean
    except EconomicsOracleError as exc:
        err = _error_response(str(exc), action=chosen_action, code=exc.code, details=exc.details)
        json.dumps(err, allow_nan=False)
        return err
    except json.JSONDecodeError as exc:
        err = _error_response(f"Malformed JSON payload: {exc.msg}", action=chosen_action, code="MALFORMED_JSON")
        json.dumps(err, allow_nan=False)
        return err
    except Exception as exc:  # fail-closed fuzzer safety net
        err = _error_response(
            f"Internal fail-closed rejection: {type(exc).__name__}: {exc}",
            action=chosen_action,
            code="INTERNAL_REJECTION",
        )
        json.dumps(err, allow_nan=False)
        return err


# Standard lab aliases
dispatch_economics_econometrics_supply_chain_actuarial_oracle = dispatch_economics_supply_chain_actuarial_oracle
run_economics_supply_chain_actuarial_oracle = dispatch_economics_supply_chain_actuarial_oracle
dispatch_tool = dispatch_economics_supply_chain_actuarial_oracle
run_tool = dispatch_economics_supply_chain_actuarial_oracle
execute_tool = dispatch_economics_supply_chain_actuarial_oracle
dispatch = dispatch_economics_supply_chain_actuarial_oracle


# ---------------------------------------------------------------------------
# 11. 16-Invariant Certification Suite, SHA-256 Receipt Verifier & CLI
# ---------------------------------------------------------------------------


def _brute_force_cflp_optimum(
    fixed_costs: list[float],
    capacities: list[float],
    demands: list[float],
    shipping_costs: list[list[float]],
) -> float:
    """Exact 2^m exhaustive enumeration over open facility subsets for small certification cross-check."""
    m = len(fixed_costs)
    n = len(demands)
    d_arr = np.array(demands, dtype=np.float64)
    c_mat = np.array(shipping_costs, dtype=np.float64)
    best = float("inf")
    for mask in range(1, 1 << m):
        open_idx = [i for i in range(m) if (mask & (1 << i))]
        sub_cap = np.array([capacities[i] for i in open_idx], dtype=np.float64)
        if float(np.sum(sub_cap)) + 1e-9 < float(np.sum(d_arr)):
            continue
        f_cost = sum(fixed_costs[i] for i in open_idx)
        m_o = len(open_idx)
        sub_c = c_mat[open_idx, :].reshape(-1)
        A_ub = np.zeros((m_o, m_o * n), dtype=np.float64)
        for ii in range(m_o):
            A_ub[ii, ii * n : (ii + 1) * n] = 1.0
        A_eq = np.zeros((n, m_o * n), dtype=np.float64)
        for jj in range(n):
            for ii in range(m_o):
                A_eq[jj, ii * n + jj] = 1.0
        lp = linprog(c=sub_c, A_ub=A_ub, b_ub=sub_cap, A_eq=A_eq, b_eq=d_arr, bounds=(0.0, None), method="highs")
        if lp.success and lp.fun is not None:
            cand = f_cost + float(lp.fun)
            if cand < best:
                best = cand
    return best


def certify_economics_supply_chain_actuarial_oracle(
    *,
    out_path: Path | str | None = None,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Execute 16 strict mathematical invariants across all 6 actions and seal SHA-256 receipt."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)

    # INV-01: OLS + HC3 normal equations, leverage trace & heteroskedastic SE ordering
    n01 = 80
    x1 = rng.normal(0.0, 2.0, size=n01)
    x2 = rng.uniform(-3.0, 3.0, size=n01)
    eps01 = rng.normal(0.0, 0.5 + 0.8 * np.abs(x1), size=n01)
    y01 = 2.5 + 1.8 * x1 - 0.9 * x2 + eps01
    r01 = dispatch_economics_supply_chain_actuarial_oracle(
        {"action": "econometrics_ols_iv_2sls_panel", "method": "ols", "y": y01.tolist(), "X": np.column_stack([x1, x2]).tolist()}
    )
    inv01 = bool(
        r01["ok"]
        and r01["certificate_verified"]
        and r01["witness"]["normal_eq_l2"] < 1e-10
        and abs(r01["result"]["leverage_sum"] - 3.0) < 1e-10
        and verify_economics_supply_chain_actuarial_witness(r01)["valid"]
    )

    # INV-02: IV / 2SLS (just-identified & overidentified) + 1st-stage F + Sargan-Hansen J + Z^T u == 0
    n02 = 160
    z1 = rng.normal(0.0, 1.0, size=n02)
    z2 = rng.normal(0.0, 1.0, size=n02)
    w_ex = rng.normal(0.0, 1.0, size=n02)
    u_conf = rng.normal(0.0, 1.0, size=n02)
    x_end = 1.2 * z1 - 0.8 * z2 + 0.5 * w_ex + 1.1 * u_conf + rng.normal(0.0, 0.4, size=n02)
    y02 = 3.0 + 2.0 * x_end - 1.5 * w_ex + 1.4 * u_conf + rng.normal(0.0, 0.5, size=n02)
    r02_just = dispatch_economics_supply_chain_actuarial_oracle(
        {
            "action": "econometrics_ols_iv_2sls_panel",
            "method": "iv_2sls",
            "y": y02.tolist(),
            "X_exog": w_ex.tolist(),
            "X_endog": x_end.tolist(),
            "Z_excl": z1.tolist(),
        }
    )
    r02_over = dispatch_economics_supply_chain_actuarial_oracle(
        {
            "action": "econometrics_ols_iv_2sls_panel",
            "method": "iv_2sls",
            "y": y02.tolist(),
            "X_exog": w_ex.tolist(),
            "X_endog": x_end.tolist(),
            "Z_excl": np.column_stack([z1, z2]).tolist(),
        }
    )
    inv02 = bool(
        r02_just["ok"]
        and r02_just["certificate_verified"]
        and r02_just["witness"]["zt_u_l2"] < 1e-10
        and r02_over["ok"]
        and r02_over["certificate_verified"]
        and r02_over["witness"]["xhat_t_u_l2"] < 1e-10
        and r02_over["result"]["first_stage_f_min"] > 50.0
        and r02_over["result"]["overid_df"] == 1
        and r02_over["result"]["sargan_pvalue"] > 0.05
        and r02_over["result"]["wu_hausman_pvalue"] < 0.01
    )

    # INV-03: Panel Fixed Effects exact LSDV parity + Hausman test rejecting biased RE under correlated entity effects
    ent_ids: list[str] = []
    x_pan: list[list[float]] = []
    y_pan: list[float] = []
    for i_ent in range(12):
        alpha_i = 2.0 * float(i_ent - 5.5)
        t_len = 5 + (i_ent % 2)  # unbalanced panel!
        for _t in range(t_len):
            # Regressor correlated with alpha_i => RE inconsistent, FE consistent => Hausman rejects RE!
            x_it1 = 0.6 * alpha_i + float(rng.normal(0.0, 1.0))
            x_it2 = -0.3 * alpha_i + float(rng.normal(0.0, 1.2))
            y_it = alpha_i + 1.5 * x_it1 - 0.7 * x_it2 + float(rng.normal(0.0, 0.3))
            ent_ids.append(f"firm_{i_ent:02d}")
            x_pan.append([x_it1, x_it2])
            y_pan.append(y_it)
    r03 = dispatch_economics_supply_chain_actuarial_oracle(
        {"action": "econometrics_ols_iv_2sls_panel", "method": "panel_fe", "y": y_pan, "X": x_pan, "entity_ids": ent_ids}
    )
    inv03 = bool(
        r03["ok"]
        and r03["certificate_verified"]
        and r03["witness"]["lsdv_beta_max_error"] < 1e-10
        and r03["witness"]["lsdv_alpha_max_error"] < 1e-10
        and r03["witness"]["lsdv_se_max_error"] < 1e-10
        and r03["result"]["hausman_rejects_re_at_5pct"] is True
    )

    # INV-04: Leontief Input-Output Hawkins-Simon productivity, exact (I-A)x == d, multipliers & shock
    r04 = dispatch_economics_supply_chain_actuarial_oracle(
        {
            "action": "leontief_input_output_and_macro",
            "leontief": {
                "A": [[0.2, 0.1, 0.05], [0.15, 0.25, 0.1], [0.1, 0.05, 0.2]],
                "d": [100.0, 200.0, 150.0],
                "employment_coefficients": [0.04, 0.025, 0.06],
                "shock_delta_d": [20.0, 0.0, -10.0],
                "sector_names": ["Agri", "Manuf", "Services"],
            },
        }
    )
    leo04 = r04["result"]["leontief"]
    inv04 = bool(
        r04["ok"]
        and r04["certificate_verified"]
        and leo04["productive"] is True
        and leo04["spectral_radius"] < 1.0
        and r04["witness"]["subsystems"]["leontief"]["balance_residual_l2"] < 1e-11
        and r04["witness"]["subsystems"]["leontief"]["shock_balance_residual_l2"] < 1e-11
        and abs(leo04["total_value_added_gdp"] - 450.0) < 1e-10
    )

    # INV-05: Unproductive Leontief economy Hawkins-Simon rejection (rho(A) >= 1)
    r05 = dispatch_economics_supply_chain_actuarial_oracle(
        {
            "action": "leontief_input_output_and_macro",
            "leontief": {"A": [[0.6, 0.5], [0.5, 0.6]], "d": [10.0, 10.0]},
        }
    )
    inv05 = bool(
        r05["ok"]
        and r05["certificate_verified"]
        and r05["result"]["leontief"]["productive"] is False
        and r05["result"]["leontief"]["hawkins_simon_satisfied"] is False
        and abs(r05["result"]["leontief"]["spectral_radius"] - 1.1) < 1e-11
    )

    # INV-06: IS-LM equilibrium + crowding-out & Solow-Swan steady state + Golden Rule s_gold == alpha
    r06 = dispatch_economics_supply_chain_actuarial_oracle(
        {
            "action": "leontief_input_output_and_macro",
            "is_lm": {"C0": 120.0, "c": 0.8, "T0": 20.0, "t": 0.25, "I0": 200.0, "b": 15.0, "G": 250.0, "M": 600.0, "P": 1.0, "k": 0.5, "h": 25.0, "delta_G": 50.0},
            "solow_swan": {"alpha": 0.35, "savings_rate": 0.25, "population_growth": 0.01, "tech_growth": 0.02, "depreciation": 0.05, "tfp": 1.0, "initial_k": 1.5, "horizon": 40},
        }
    )
    ss06 = r06["result"]["solow_swan"]
    islm06 = r06["result"]["is_lm"]
    expected_k_star = (0.25 / 0.08) ** (1.0 / 0.65)
    inv06 = bool(
        r06["ok"]
        and r06["certificate_verified"]
        and abs(ss06["steady_state"]["k_star"] - expected_k_star) < 1e-11
        and abs(ss06["golden_rule"]["s_gold"] - 0.35) < 1e-15
        and islm06["policy_shock"]["crowding_out_delta_I"] < 0.0
        and r06["witness"]["subsystems"]["solow_swan"]["investment_equals_depreciation_residual"] < 1e-11
    )

    # INV-07: Supply-Chain EOQ, EPQ & All-Units Quantity Discounts KKT optimality
    r07_epq = dispatch_economics_supply_chain_actuarial_oracle(
        {"action": "supply_chain_eoq_newsvendor_bullwhip", "eoq": {"demand": 10_000.0, "ordering_cost": 250.0, "holding_cost": 4.0, "production_rate": 25_000.0}}
    )
    r07_disc = dispatch_economics_supply_chain_actuarial_oracle(
        {
            "action": "supply_chain_eoq_newsvendor_bullwhip",
            "eoq": {
                "demand": 12_000.0,
                "ordering_cost": 150.0,
                "holding_rate": 0.20,
                "discount_type": "all_units",
                "price_breaks": [
                    {"min_qty": 0.0, "unit_price": 10.0},
                    {"min_qty": 1_500.0, "unit_price": 9.5},
                    {"min_qty": 3_000.0, "unit_price": 9.0},
                ],
            },
        }
    )
    exp_q_epq = math.sqrt(2.0 * 10_000.0 * 250.0 / (4.0 * 0.6))
    inv07 = bool(
        r07_epq["ok"]
        and r07_epq["certificate_verified"]
        and abs(r07_epq["result"]["eoq"]["optimal_quantity"] - exp_q_epq) < 1e-10
        and r07_disc["ok"]
        and r07_disc["certificate_verified"]
        and r07_disc["result"]["eoq"]["optimal_tier_index"] == 2
        and abs(r07_disc["result"]["eoq"]["optimal_quantity"] - 3_000.0) < 1e-10
    )

    # INV-08: Newsvendor critical fractile, exact normal loss & quadrature parity
    r08 = dispatch_economics_supply_chain_actuarial_oracle(
        {
            "action": "supply_chain_eoq_newsvendor_bullwhip",
            "newsvendor": {"selling_price": 50.0, "unit_cost": 20.0, "salvage_value": 10.0, "demand_mean": 500.0, "demand_std": 80.0},
        }
    )
    nv08 = r08["result"]["newsvendor"]
    inv08 = bool(
        r08["ok"]
        and r08["certificate_verified"]
        and abs(nv08["critical_fractile"] - 0.75) < 1e-12
        and abs(nv08["in_stock_probability_type1"] - 0.75) < 1e-12
        and r08["witness"]["subsystems"]["newsvendor"]["quadrature_profit_error"] < 1e-7
    )

    # INV-09: Continuous-review (Q,R) Hadley-Whitin 2D KKT & Chen-Drezner-Ryan-Simchi-Levi Bullwhip
    r09 = dispatch_economics_supply_chain_actuarial_oracle(
        {
            "action": "supply_chain_eoq_newsvendor_bullwhip",
            "qr_policy": {
                "demand_mean": 20.0,
                "demand_std": 5.0,
                "lead_time_mean": 4.0,
                "lead_time_std": 1.0,
                "periods_per_year": 250.0,
                "ordering_cost": 100.0,
                "holding_cost": 2.0,
                "backorder_cost": 15.0,
            },
            "bullwhip": {"lead_times": [2.0, 3.0, 2.0], "ma_window": 10, "ar1_rho": 0.4},
        }
    )
    bw09 = r09["result"]["bullwhip"]
    inv09 = bool(
        r09["ok"]
        and r09["certificate_verified"]
        and abs(r09["result"]["qr_policy"]["lead_time_demand_variance"] - (4.0 * 25.0 + 400.0 * 1.0)) < 1e-12
        and abs(r09["witness"]["subsystems"]["qr_policy"]["kkt_dG_dQ"]) < 1e-9
        and abs(r09["witness"]["subsystems"]["qr_policy"]["kkt_dG_dR"]) < 1e-9
        and bw09["decentralized_multi_echelon_bound"] > bw09["centralized_multi_echelon_bound"]
        and r09["witness"]["subsystems"]["bullwhip"]["toeplitz_autocovariance_max_error"] < 1e-12
    )

    # INV-10: Balanced & Unbalanced Transportation LP exact strong duality & complementary slackness
    r10_bal = dispatch_economics_supply_chain_actuarial_oracle(
        {
            "action": "facility_location_and_transport_milp",
            "mode": "transportation",
            "supplies": [30.0, 40.0, 30.0],
            "demands": [20.0, 35.0, 25.0, 20.0],
            "cost_matrix": [
                [8.0, 6.0, 10.0, 9.0],
                [9.0, 12.0, 13.0, 7.0],
                [14.0, 9.0, 16.0, 5.0],
            ],
        }
    )
    r10_unb = dispatch_economics_supply_chain_actuarial_oracle(
        {
            "action": "facility_location_and_transport_milp",
            "mode": "transportation",
            "supplies": [50.0, 60.0],
            "demands": [30.0, 25.0, 20.0],
            "cost_matrix": [[4.0, 7.0, 6.0], [5.0, 3.0, 8.0]],
        }
    )
    inv10 = bool(
        r10_bal["ok"]
        and r10_bal["certificate_verified"]
        and r10_bal["witness"]["strong_duality_gap"] < 1e-9
        and r10_unb["ok"]
        and r10_unb["certificate_verified"]
        and r10_unb["result"]["balance_status"] == "excess_supply"
        and r10_unb["witness"]["strong_duality_gap"] < 1e-9
    )

    # INV-11: CFLP MILP exact global optimum verified against 2^m exhaustive enumeration + MIP dual bound
    cflp_fc = [400.0, 500.0, 350.0, 450.0]
    cflp_cap = [60.0, 80.0, 55.0, 70.0]
    cflp_dem = [25.0, 30.0, 20.0, 35.0, 15.0]
    cflp_ship = [
        [4.0, 6.0, 9.0, 5.0, 8.0],
        [5.0, 4.0, 7.0, 6.0, 3.0],
        [6.0, 3.0, 4.0, 8.0, 5.0],
        [8.0, 5.0, 3.0, 4.0, 6.0],
    ]
    r11 = dispatch_economics_supply_chain_actuarial_oracle(
        {
            "action": "facility_location_and_transport_milp",
            "mode": "cflp",
            "fixed_costs": cflp_fc,
            "capacities": cflp_cap,
            "demands": cflp_dem,
            "shipping_costs": cflp_ship,
        }
    )
    bf_cflp = _brute_force_cflp_optimum(cflp_fc, cflp_cap, cflp_dem, cflp_ship)
    inv11 = bool(
        r11["ok"]
        and r11["certificate_verified"]
        and abs(r11["result"]["total_cost"] - bf_cflp) < 1e-7
        and r11["result"]["mip_relative_gap"] < 1e-7
    )

    # INV-12: Actuarial Life Table, Fundamental Identity A_x + d*a_dd_x == 1.0 (< 1e-12), Fackler & Retro Reserves
    r12 = dispatch_economics_supply_chain_actuarial_oracle(
        {
            "action": "actuarial_life_table_annuity_and_ruin",
            "life_table": {
                "gompertz_makeham": {"A": 0.00022, "B": 2.7e-6, "c": 1.124, "max_age": 105},
                "min_age": 20,
                "interest_rate": 0.05,
                "issue_age": 35,
                "term": 20,
                "benefit": 100_000.0,
            },
        }
    )
    lt12_wit = r12["witness"]["subsystems"]["life_table"]
    inv12 = bool(
        r12["ok"]
        and r12["certificate_verified"]
        and lt12_wit["fundamental_identity_max_all_ages_error"] < 1e-12
        and lt12_wit["endowment_fundamental_identity_error"] < 1e-12
        and lt12_wit["fackler_recursion_max_error"] < 1e-11
        and lt12_wit["retrospective_vs_prospective_max_error"] < 1e-10
    )

    # INV-13: Cramér-Lundberg Adjustment Coefficient R & Exact Exponential + Gamma Claim Ruin Witnesses
    r13_exp = dispatch_economics_supply_chain_actuarial_oracle(
        {
            "action": "actuarial_life_table_annuity_and_ruin",
            "ruin": {
                "claim_arrival_rate": 4.0,
                "security_loading": 0.25,
                "initial_surplus": 15.0,
                "claim_distribution": "exponential",
                "claim_params": {"rate": 0.5},
            },
        }
    )
    r13_gam = dispatch_economics_supply_chain_actuarial_oracle(
        {
            "action": "actuarial_life_table_annuity_and_ruin",
            "ruin": {
                "claim_arrival_rate": 3.0,
                "security_loading": 0.30,
                "initial_surplus": 20.0,
                "claim_distribution": "gamma",
                "claim_params": {"shape": 2.0, "rate": 1.0},
            },
        }
    )
    exp_R13 = (0.25 / 1.25) * 0.5
    exp_psi13 = (1.0 / 1.25) * math.exp(-exp_R13 * 15.0)
    inv13 = bool(
        r13_exp["ok"]
        and r13_exp["certificate_verified"]
        and abs(r13_exp["result"]["ruin"]["adjustment_coefficient_R"] - exp_R13) < 1e-12
        and abs(r13_exp["result"]["ruin"]["exact_ruin_probability"] - exp_psi13) < 1e-12
        and r13_exp["witness"]["subsystems"]["ruin"]["exponential_renewal_integro_diff_error"] < 1e-10
        and r13_gam["ok"]
        and r13_gam["certificate_verified"]
        and r13_gam["witness"]["subsystems"]["ruin"]["lundberg_equation_residual"] < 1e-11
    )

    # INV-14: Micro Consumer Equilibrium (Cobb-Douglas & CES): Walras, MRS, Slutsky Symmetry & NSD
    r14_cd = dispatch_economics_supply_chain_actuarial_oracle(
        {
            "action": "micro_consumer_equilibrium_and_cournot",
            "consumer": {"utility_type": "cobb_douglas", "prices": [2.0, 5.0, 4.0], "income": 200.0, "weights": [0.3, 0.5, 0.2]},
        }
    )
    r14_ces = dispatch_economics_supply_chain_actuarial_oracle(
        {
            "action": "micro_consumer_equilibrium_and_cournot",
            "consumer": {"utility_type": "ces", "prices": [3.0, 6.0, 2.5], "income": 300.0, "weights": [0.4, 0.35, 0.25], "sigma": 2.5},
        }
    )
    inv14 = bool(
        r14_cd["ok"]
        and r14_cd["certificate_verified"]
        and r14_cd["witness"]["subsystems"]["consumer"]["walras_budget_error"] < 1e-11
        and r14_cd["witness"]["subsystems"]["consumer"]["slutsky_negative_semidefinite"] is True
        and r14_ces["ok"]
        and r14_ces["certificate_verified"]
        and r14_ces["witness"]["subsystems"]["consumer"]["max_mrs_vs_price_ratio_error"] < 1e-10
        and r14_ces["witness"]["subsystems"]["consumer"]["slutsky_symmetry_error"] < 1e-11
        and r14_ces["witness"]["subsystems"]["consumer"]["slutsky_negative_semidefinite"] is True
    )

    # INV-15: Cournot, Differentiated Bertrand & Stackelberg Nash Equilibria (< 1e-10 FOC), HHI, Lerner & DWL
    r15_c = dispatch_economics_supply_chain_actuarial_oracle(
        {
            "action": "micro_consumer_equilibrium_and_cournot",
            "oligopoly": {"model": "cournot", "demand_intercept": 100.0, "demand_slope": 2.0, "marginal_costs": [10.0, 20.0, 25.0]},
        }
    )
    r15_b = dispatch_economics_supply_chain_actuarial_oracle(
        {
            "action": "micro_consumer_equilibrium_and_cournot",
            "oligopoly": {
                "model": "bertrand",
                "intercepts": [80.0, 75.0],
                "own_slopes": [2.0, 2.5],
                "cross_slopes": [[0.0, 0.5], [0.5, 0.0]],
                "marginal_costs": [10.0, 12.0],
            },
        }
    )
    r15_s = dispatch_economics_supply_chain_actuarial_oracle(
        {
            "action": "micro_consumer_equilibrium_and_cournot",
            "oligopoly": {"model": "stackelberg", "demand_intercept": 100.0, "demand_slope": 1.0, "marginal_costs": [10.0, 10.0]},
        }
    )
    inv15 = bool(
        r15_c["ok"]
        and r15_c["certificate_verified"]
        and r15_c["witness"]["subsystems"]["oligopoly"]["max_active_nash_foc_residual"] < 1e-10
        and r15_c["witness"]["subsystems"]["oligopoly"]["cournot_hhi_lerner_identity_error"] < 1e-10
        and r15_b["ok"]
        and r15_b["certificate_verified"]
        and r15_b["witness"]["subsystems"]["oligopoly"]["max_nash_foc_residual"] < 1e-10
        and r15_s["ok"]
        and r15_s["certificate_verified"]
        and abs(r15_s["result"]["oligopoly"]["leader_quantity"] - 45.0) < 1e-10
        and abs(r15_s["result"]["oligopoly"]["market_price"] - 32.5) < 1e-10
    )

    # INV-16: Anti-tamper witness rejection, OpenAI schema, fuzzer hardening & SHA-256 determinism
    tampered = copy.deepcopy(r12)
    tampered["result"]["life_table"]["whole_life"]["A_x"] += 0.01
    tamper_rejected = not verify_economics_supply_chain_actuarial_witness(tampered)["valid"]

    schema = get_openai_tool_schema()
    schema_ok = (
        schema["type"] == "function"
        and schema["function"]["name"] == TOOL_NAME
        and tuple(schema["function"]["parameters"]["properties"]["action"]["enum"]) == VALID_ACTIONS
        and len(VALID_ACTIONS) == 6
    )

    deep_bomb: Any = 1
    for _ in range(40):
        deep_bomb = {"k": deep_bomb}
    fuzz_inputs: list[Any] = [
        None,
        "",
        "{invalid_json",
        "[1, 2, 3]",
        {"action": "nonexistent_action"},
        {"action": "leontief_input_output_and_macro", "leontief": {"A": [[float("nan")]], "d": [1.0]}},
        {"action": "supply_chain_eoq_newsvendor_bullwhip", "eoq": {"demand": True, "ordering_cost": 10.0, "holding_cost": 1.0}},
        {"action": "micro_consumer_equilibrium_and_cournot", "consumer": deep_bomb},
    ]
    fuzz_ok = True
    for fi in fuzz_inputs:
        fo = dispatch_economics_supply_chain_actuarial_oracle(fi)
        json.dumps(fo, allow_nan=False)
        if fo.get("ok") is not False or fo.get("certificate_verified") is not False:
            fuzz_ok = False

    r14_repeat = dispatch_economics_supply_chain_actuarial_oracle(
        json.dumps(
            {
                "action": "micro_consumer_equilibrium_and_cournot",
                "params": {"consumer": {"utility_type": "cobb_douglas", "prices": [2.0, 5.0, 4.0], "income": 200.0, "weights": [0.3, 0.5, 0.2]}},
            }
        )
    )
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    inv16 = bool(
        tamper_rejected
        and schema_ok
        and fuzz_ok
        and r14_repeat["ok"]
        and r14_repeat["sha256"] == r14_cd["sha256"]
        and validate_owner_sovereign_contract(owner_sovereign_contract())
        and OWNER_SOVEREIGN_CONTRACT["base_weight_mutation"] == 0.0
        and elapsed_ms < 10_000.0
    )

    checks: dict[str, bool] = {
        "inv01_econometrics_ols_hc3_normal_equations_and_leverage_trace": inv01,
        "inv02_econometrics_iv_2sls_first_stage_f_sargan_hansen_and_orthogonality": inv02,
        "inv03_econometrics_panel_fe_lsdv_exact_parity_and_hausman_test": inv03,
        "inv04_leontief_input_output_hawkins_simon_multipliers_and_shock_balance": inv04,
        "inv05_leontief_unproductive_economy_perron_frobenius_rejection": inv05,
        "inv06_macro_is_lm_crowding_out_and_solow_swan_golden_rule_equilibrium": inv06,
        "inv07_supply_chain_eoq_epq_and_quantity_discounts_kkt_optimality": inv07,
        "inv08_supply_chain_newsvendor_critical_fractile_loss_and_quad_parity": inv08,
        "inv09_supply_chain_qr_safety_stock_hadley_whitin_and_bullwhip_exact_bound": inv09,
        "inv10_transport_lp_balanced_unbalanced_exact_strong_duality_kkt": inv10,
        "inv11_cflp_milp_dual_bound_and_exhaustive_enumeration_parity": inv11,
        "inv12_actuarial_life_table_fundamental_identity_and_fackler_reserves": inv12,
        "inv13_actuarial_cramer_lundberg_adjustment_coeff_and_exact_exp_ruin": inv13,
        "inv14_micro_cobb_douglas_ces_walras_mrs_and_slutsky_symmetry_nsd": inv14,
        "inv15_micro_cournot_bertrand_stackelberg_nash_foc_hhi_lerner_dwl": inv15,
        "inv16_witness_anti_tamper_schema_fuzzer_hardening_and_sha256_determinism": inv16,
    }
    invariants_total = len(checks)
    invariants_passed = sum(1 for v in checks.values() if v)
    all_passed = invariants_passed == invariants_total

    payload_obj = _sanitize_for_strict_json(
        {
            "ok": all_passed,
            "certificate_verified": all_passed,
            "verified": all_passed,
            "all_invariants_passed": all_passed,
            "invariants_passed": invariants_passed,
            "invariants_total": invariants_total,
            "checks": checks,
            "module": MODULE_NAME,
            "module_version": MODULE_VERSION,
            "tool_name": TOOL_NAME,
            "tool_number": TOOL_NUMBER,
            "wave": WAVE_TAG,
            "schema_version": SCHEMA_VERSION,
            "seed": seed,
            "base_weight_mutation": 0.0,
            "elapsed_ms": elapsed_ms,
            "summary": {
                "ols_r2": r01["result"]["r2"],
                "iv_2sls_first_stage_f": r02_over["result"]["first_stage_f_min"],
                "iv_2sls_sargan_stat": r02_over["result"]["sargan_stat"],
                "panel_fe_hausman_stat": r03["result"]["hausman_stat"],
                "panel_fe_lsdv_max_error": r03["witness"]["lsdv_beta_max_error"],
                "leontief_spectral_radius": leo04["spectral_radius"],
                "leontief_total_gross_output": leo04["total_gross_output"],
                "solow_k_star": ss06["steady_state"]["k_star"],
                "solow_s_gold": ss06["golden_rule"]["s_gold"],
                "newsvendor_optimal_q": nv08["optimal_order_quantity"],
                "bullwhip_decentralized_bound": bw09["decentralized_multi_echelon_bound"],
                "bullwhip_centralized_bound": bw09["centralized_multi_echelon_bound"],
                "transport_balanced_cost": r10_bal["result"]["total_cost"],
                "cflp_milp_cost": r11["result"]["total_cost"],
                "cflp_brute_force_cost": bf_cflp,
                "actuarial_A_35": r12["result"]["life_table"]["whole_life"]["A_x"],
                "actuarial_fundamental_id_err": lt12_wit["fundamental_identity_max_all_ages_error"],
                "ruin_exp_adjustment_R": r13_exp["result"]["ruin"]["adjustment_coefficient_R"],
                "ruin_exp_exact_psi": r13_exp["result"]["ruin"]["exact_ruin_probability"],
                "cournot_hhi_10000": r15_c["result"]["oligopoly"]["hhi_10000"],
                "stackelberg_market_price": r15_s["result"]["oligopoly"]["market_price"],
                "base_weight_mutation": 0.0,
                "elapsed_ms": elapsed_ms,
            },
        }
    )

    payload_sha256 = _canonical_sha256(payload_obj)
    receipt_core: dict[str, Any] = {
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "module": MODULE_NAME,
        "module_version": MODULE_VERSION,
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "wave": WAVE_TAG,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "owner_sovereign": owner_sovereign_contract(),
        "payload": payload_obj,
        "payload_sha256": payload_sha256,
    }
    receipt_sha256 = _canonical_sha256(receipt_core)
    receipt = dict(receipt_core)
    receipt["receipt_sha256"] = receipt_sha256

    if out_path is not None:
        out_p = Path(out_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(_strict_dumps(receipt, indent=2) + "\n", encoding="utf-8")

    return receipt


def verify_certification_receipt_dict(receipt: Any) -> dict[str, Any]:
    errors: list[str] = []
    if not isinstance(receipt, Mapping):
        return {"valid": False, "errors": ["Receipt must be a JSON object."]}

    if receipt.get("schema_version") != RECEIPT_SCHEMA_VERSION:
        errors.append(f"Unexpected schema_version: {receipt.get('schema_version')!r}.")
    if receipt.get("tool_name") != TOOL_NAME or receipt.get("tool_number") != TOOL_NUMBER:
        errors.append("Receipt tool_name or tool_number mismatch.")
    if not validate_owner_sovereign_contract(receipt.get("owner_sovereign")):
        errors.append("Owner-sovereign contract invalid.")

    payload = receipt.get("payload")
    if not isinstance(payload, Mapping):
        return {"valid": False, "errors": errors + ["Missing 'payload' object."]}

    claimed_p = receipt.get("payload_sha256")
    re_p = _canonical_sha256(payload)
    if not isinstance(claimed_p, str) or not hmac.compare_digest(claimed_p, re_p):
        errors.append("payload_sha256 mismatch.")

    claimed_r = receipt.get("receipt_sha256")
    core = {k: v for k, v in receipt.items() if k != "receipt_sha256"}
    re_r = _canonical_sha256(core)
    if not isinstance(claimed_r, str) or not hmac.compare_digest(claimed_r, re_r):
        errors.append("receipt_sha256 mismatch.")

    checks = payload.get("checks")
    if not isinstance(checks, Mapping) or len(checks) < 14:
        errors.append("Receipt must include >= 14 certification invariants.")
    else:
        failed = [k for k, v in checks.items() if v is not True]
        if failed:
            errors.append(f"Failed invariants: {failed}.")
        if payload.get("invariants_passed") != len(checks) or payload.get("invariants_total") != len(checks):
            errors.append("Invariant count mismatch.")
        if payload.get("all_invariants_passed") is not True:
            errors.append("all_invariants_passed is not True.")

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "payload_sha256": claimed_p,
        "receipt_sha256": claimed_r,
    }


def verify_certification_receipt(path: Path | str) -> dict[str, Any]:
    p = Path(path)
    if not p.exists() or not p.is_file():
        return {"valid": False, "errors": [f"Receipt file not found: {p}."]}
    raw_bytes = p.read_bytes()
    file_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    try:
        doc = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        return {"valid": False, "errors": [f"Malformed receipt JSON: {exc}."]}
    verdict = verify_certification_receipt_dict(doc)
    verdict["file_sha256"] = file_sha256
    verdict["file_bytes"] = len(raw_bytes)
    return verdict


certify_oracle = certify_economics_supply_chain_actuarial_oracle
run_certification = certify_economics_supply_chain_actuarial_oracle
verify_receipt = verify_certification_receipt


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=TOOL_NAME,
        description=(
            "Wave-73D — Tool #178: Macro/Micro Economics, Econometrics, Supply-Chain Operations "
            "& Actuarial/Insurance Risk Witness Oracle."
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
        help=f"Run 16-invariant certification suite and seal {DEFAULT_CERT_REL_PATH}.",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help=f"Output path for certification receipt JSON (default: {DEFAULT_CERT_REL_PATH}).",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Deterministic seed.")
    parser.add_argument("--schema", action="store_true", help="Print OpenAI TOOL_SCHEMA JSON.")
    parser.add_argument("--demo", action="store_true", help="Run certification demo without writing to disk.")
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
            print(_strict_dumps(_error_response("Missing --action for run command.", code="MISSING_ACTION"), indent=2))
            return 1
        res = dispatch_economics_supply_chain_actuarial_oracle(args.action, args.params)
        print(_strict_dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.demo or args.command == "demo":
        cert = certify_economics_supply_chain_actuarial_oracle(out_path=None, seed=args.seed)
        print(_strict_dumps(cert["payload"]["summary"], indent=2))
        return 0 if cert["payload"]["all_invariants_passed"] else 1

    if args.certify or args.command == "certify" or args.out is not None:
        raw_out = args.out if args.out is not None else str(LAB_ROOT / DEFAULT_CERT_REL_PATH)
        try:
            out_p = _validate_safe_out_path(raw_out)
        except EconomicsOracleError as exc:
            print(_strict_dumps(_error_response(str(exc), code=exc.code), indent=2))
            return 1
        if out_p is None:
            print(_strict_dumps(_error_response("Invalid --out path.", code="INVALID_OUT_PATH"), indent=2))
            return 1
        cert = certify_economics_supply_chain_actuarial_oracle(out_path=out_p, seed=args.seed)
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
    "EconomicsOracleError",
    "owner_sovereign_contract",
    "validate_owner_sovereign_contract",
    "solve_econometrics_ols_iv_2sls_panel",
    "solve_leontief_input_output_and_macro",
    "solve_supply_chain_eoq_newsvendor_bullwhip",
    "solve_facility_location_and_transport_milp",
    "solve_actuarial_life_table_annuity_and_ruin",
    "solve_micro_consumer_equilibrium_and_cournot",
    "verify_economics_supply_chain_actuarial_witness",
    "certify_economics_supply_chain_actuarial_oracle",
    "certify_oracle",
    "run_certification",
    "verify_certification_receipt_dict",
    "verify_certification_receipt",
    "verify_receipt",
    "ECONOMICS_SUPPLY_CHAIN_ACTUARIAL_ORACLE_SCHEMA",
    "OPENAI_TOOL_SCHEMA",
    "TOOL_SCHEMA",
    "get_openai_tool_schema",
    "dispatch_economics_supply_chain_actuarial_oracle",
    "dispatch_economics_econometrics_supply_chain_actuarial_oracle",
    "run_economics_supply_chain_actuarial_oracle",
    "dispatch_tool",
    "run_tool",
    "execute_tool",
    "dispatch",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
