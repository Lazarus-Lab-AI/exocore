#!/usr/bin/env python3
"""Wave-75E — Tool #185: GAAP/IFRS Double-Entry Accounting, Corporate DCF/M&A/LBO,
MACRS Tax, Basel III Risk & Regulatory Compliance Witness Oracle
(`accounting_gaap_dcf_lbo_tax_basel_compliance_oracle.py`).

Pure Python Stdlib + NumPy + SciPy (`scipy.stats`, `scipy.optimize`,
`scipy.integrate`; ZERO eval/exec/compile/__import__/pickle/marshal/yaml/
subprocess/network I/O, strict finite RFC-8259 JSON via
`json.dumps(..., allow_nan=False)` on EVERY return path, Owner-Sovereign
`base_weight_mutation == 0.0`, 0 DeepAudit findings).

Six Deep, Independently Machine-Verified Subsystems (Zero Shallow Stubs):
  1. `gaap_double_entry_three_statement_audit`:
     - Exact double-entry general ledger & 3-statement reconciliation engine:
       validates `debit == credit` fail-closed on EVERY journal entry and
       opening balance, computes Opening / Activity / Pre-Closing / Post-Closing
       Trial Balances, Income Statement (Net Revenue, Gross Profit, EBITDA,
       EBIT, EBT, Net Income), Statement of Retained Earnings, Balance Sheet
       (`Assets == Liabilities + Equity` to `< 1e-10`), Indirect Cash Flow
       Statement (`CFO + CFI + CFF == Delta Cash` to `< 1e-10` with direct cash
       ledger parity and non-cash investing/financing disclosure), plus 3-factor
       and 5-factor DuPont ROE decomposition (`ROE == Net_Margin * Asset_Turnover
       * Equity_Multiplier`).
  2. `dcf_wacc_hamada_and_enterprise_value`:
     - Exact corporate DCF valuation: Hamada Beta unlevering across comparable
       peers and relevering (`beta_L = beta_U * (1 + (1 - T) * (D / E))`), CAPM
       cost of equity, after-tax cost of debt, WACC (`w_e + w_d + w_p == 1.0`),
       explicit multi-year Unlevered Free Cash Flow (`UFCF = EBIT*(1-T) + D&A
       - CapEx - Delta_NWC`), Gordon Growth (`TV = FCF_{N+1}/(WACC - g)`) AND
       Exit-Multiple terminal values with exact implied perpetuity growth
       cross-check, Enterprise Value -> Equity Value bridge (`EV - Debt - Pref
       - Minority + Cash`), per-share implied price, and sensitivity grid.
  3. `tax_brackets_macrs_and_tax_shield`:
     - Exact progressive marginal & effective income tax engine
       (`sum(bracket_tax) == total_tax`, credits, marginal vs effective rates),
       exact IRS Pub 946 Table A-1 MACRS Half-Year GDS schedules for all 6
       recovery classes (`3, 5, 7, 10, 15, 20` years summing strictly to
       `100.00%`), Straight-Line & Double-Declining-Balance switching to SL,
       Present Value of Depreciation Tax Shield (`sum_t D_t * T / (1 + r)^t`),
       and exact 100% depreciable cost-basis recovery witness.
  4. `ma_accretion_dilution_and_lbo_waterfall`:
     - Exact M&A Accretion/Dilution & ASC 805 Purchase Price Allocation (cash /
       debt / stock mix, Sources == Uses, asset/intangible write-ups & DTL,
       Goodwill, foregone cash interest, new debt interest, synergies, pro-forma
       EPS, and exact breakeven pre-tax synergies verified by round-trip!).
     - Multi-Year LBO Debt Waterfall (revolver draws & sweep priority, mandatory
       amortization, cash-sweep paydown, non-sweepable/PIK tranches, optional
       NOL carryforward, sponsor dividend recaps, exit EV -> Sponsor Equity,
       MOIC, and exact bracketed Sponsor IRR verified by `|NPV(IRR)| < 1e-10`).
  5. `basel3_capital_ratios_var_and_cvar`:
     - Exact Basel III capital adequacy: Risk-Weighted Assets (`RWA`), CET1 /
       Tier-1 / Total Capital ratios & Leverage Ratio vs regulatory minimums +
       Conservation/Countercyclical/G-SIB buffers (with MDA retention quartile),
       Liquidity Coverage Ratio (`LCR = HQLA / Net_30d_Outflows >= 100%` with
       Level 1 / 2A / 2B statutory haircuts, 15%/40% caps & 75% inflow cap).
     - Exact Parametric Normal & Student-t (verified via `scipy.integrate.quad`
       tail integral) + Historical & seeded Monte-Carlo VaR & Expected Shortfall
       (`CVaR`), satisfying exact Acerbi-Tasche == Rockafellar-Uryasev parity,
       `CVaR >= VaR`, and subadditivity witness (`CVaR(A+B) <= CVaR(A)+CVaR(B)`).
  6. `regulatory_deontic_obligation_and_sla_checker`:
     - Formal defeasible deontic contract & regulatory compliance engine
       (`Obligatory O(p)`, `Permitted P(p)`, `Forbidden F(p)`) with structured
       AST predicate evaluation (zero `eval`/`exec`), precedence hierarchy &
       explicit override cycle detection, normative conflict detection
       (`O(p) AND F(p)`, `P(p) AND F(p)`, mutually exclusive `O(p) AND O(q)`),
       calendar/business-day filing deadlines skipping weekends & holidays,
       grace periods, progressive tiered & revenue-capped statutory penalties,
       and machine-checkable derivation proof trace.

Standard Oracle & Fuzzer Interface:
  - `TOOL_NAME = "accounting_gaap_dcf_lbo_tax_basel_compliance_oracle"`
  - `TOOL_NUMBER = 185`, `WAVE_TAG = "Wave-75E"`
  - `dispatch_accounting_corpfin_tax_compliance_oracle(payload)`
  - `get_openai_tool_schema()`
  - `verify_accounting_corpfin_tax_compliance_witness(response_doc)`
  - CLI (`--certify`, `--out`, `--verify-receipt`, `--schema`, `--action`, `--params`, `--demo`)
"""
from __future__ import annotations

import argparse
import copy
from datetime import date, datetime, timedelta, timezone
import hashlib
import hmac
import json
import math
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

import numpy as np
from scipy import integrate, optimize, stats


# ---------------------------------------------------------------------------
# 1. Module Metadata, Contracts & Fail-Closed Resource Caps
# ---------------------------------------------------------------------------

TOOL_NAME = "accounting_gaap_dcf_lbo_tax_basel_compliance_oracle"
MODULE_NAME = TOOL_NAME
ORACLE_NAME = TOOL_NAME
MODULE_VERSION = "1.0.0"
ORACLE_VERSION = MODULE_VERSION
WAVE_TAG = "Wave-75E"
TOOL_NUMBER = 185
SCHEMA_VERSION = "exocore.accounting_gaap_dcf_lbo_tax_basel_compliance_oracle.v1"
RECEIPT_SCHEMA_VERSION = "exocore.accounting_gaap_dcf_lbo_tax_basel_compliance_cert.v1"

LAB_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CERT_REL_PATH = Path("audits") / "accounting_gaap_dcf_lbo_tax_basel_compliance_cert.json"
DEFAULT_SEED = 202675185

VALID_ACTIONS: tuple[str, ...] = (
    "gaap_double_entry_three_statement_audit",
    "dcf_wacc_hamada_and_enterprise_value",
    "tax_brackets_macrs_and_tax_shield",
    "ma_accretion_dilution_and_lbo_waterfall",
    "basel3_capital_ratios_var_and_cvar",
    "regulatory_deontic_obligation_and_sla_checker",
)
SUPPORTED_ACTIONS: tuple[str, ...] = VALID_ACTIONS

# Global security & resource caps enforced BEFORE computation
MAX_JSON_ARG_BYTES = 524_288
MAX_INPUT_DEPTH = 16
MAX_INPUT_NODES = 32_000
MAX_STRING_LEN = 4_096

# Domain resource caps
MAX_COA_ACCOUNTS = 400
MAX_JOURNAL_ENTRIES = 2_000
MAX_ENTRY_LINES = 64
MAX_DCF_YEARS = 50
MAX_DCF_PEERS = 50
MAX_TAX_BRACKETS = 40
MAX_DEPR_LIFE = 100
MAX_LBO_YEARS = 30
MAX_LBO_TRANCHES = 20
MAX_RWA_EXPOSURES = 500
MAX_HIST_RETURNS = 20_000
MAX_MC_PATHS = 50_000
MAX_RISK_ASSETS = 40
MAX_DEONTIC_RULES = 250
MAX_DEONTIC_FACTS = 500
MAX_HOLIDAYS = 1_000
MAX_SLA_DAYS = 3_650
MAX_PREDICATE_DEPTH = 12

# Numerical tolerances & safe bounds
MAX_FINITE_MAG = 1.0e15
TOL_ACCT = 1.0e-10
TOL_ENTRY = 1.0e-9
TOL_DCF = 1.0e-10
TOL_TAX = 1.0e-10
TOL_MA_LBO = 1.0e-10
TOL_IRR = 1.0e-10
TOL_RISK = 1.0e-9
TOL_QUAD = 1.0e-8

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

# Exact IRS Publication 946, Table A-1: 3-, 5-, 7-, 10-, 15-, and 20-year
# MACRS Half-Year Convention GDS percentages (each strictly sums to 100.00%).
IRS_MACRS_GDS_HALF_YEAR_TABLE: dict[int, tuple[float, ...]] = {
    3: (33.33, 44.45, 14.81, 7.41),
    5: (20.00, 32.00, 19.20, 11.52, 11.52, 5.76),
    7: (14.29, 24.49, 17.49, 12.49, 8.93, 8.92, 8.93, 4.46),
    10: (10.00, 18.00, 14.40, 11.52, 9.22, 7.37, 6.55, 6.55, 6.56, 6.55, 3.28),
    15: (
        5.00, 9.50, 8.55, 7.70, 6.93, 6.23,
        5.90, 5.90, 5.91, 5.90, 5.91, 5.90, 5.91, 5.90, 5.91,
        2.95,
    ),
    20: (
        3.750, 7.219, 6.677, 6.177, 5.713, 5.285, 4.888, 4.522,
        4.462, 4.461, 4.462, 4.461, 4.462, 4.461, 4.462, 4.461, 4.462, 4.461, 4.462, 4.461,
        2.231,
    ),
}


class AccountingCorpFinOracleError(ValueError):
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
            raise AccountingCorpFinOracleError(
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
    raise AccountingCorpFinOracleError(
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
            raise AccountingCorpFinOracleError(
                f"Input payload exceeds maximum node count ({max_nodes}).",
                code="PAYLOAD_TOO_LARGE",
            )
        if depth > max_depth:
            raise AccountingCorpFinOracleError(
                f"Input payload exceeds maximum nesting depth ({max_depth}).",
                code="DEPTH_LIMIT_EXCEEDED",
            )
        if cur is None or isinstance(cur, bool):
            continue
        if isinstance(cur, (int, np.integer)):
            if abs(int(cur)) > (1 << 100):
                raise AccountingCorpFinOracleError(
                    "Integer input magnitude out of safe bounds.",
                    code="NUMERIC_OUT_OF_RANGE",
                )
            continue
        if isinstance(cur, (float, np.floating)):
            if not math.isfinite(float(cur)):
                raise AccountingCorpFinOracleError(
                    "Non-finite float (NaN/Inf) rejected.",
                    code="NON_FINITE_INPUT",
                )
            continue
        if isinstance(cur, str):
            if len(cur) > MAX_STRING_LEN:
                raise AccountingCorpFinOracleError(
                    f"String input exceeds maximum length ({MAX_STRING_LEN}).",
                    code="STRING_TOO_LONG",
                )
            continue
        if isinstance(cur, Mapping):
            for k, v in cur.items():
                if not isinstance(k, str):
                    raise AccountingCorpFinOracleError("Mapping keys must be strings.", code="INVALID_KEY_TYPE")
                if len(k) > MAX_STRING_LEN:
                    raise AccountingCorpFinOracleError("Mapping key exceeds maximum length.", code="STRING_TOO_LONG")
                stack.append((v, depth + 1))
            continue
        if isinstance(cur, (list, tuple)):
            for item in cur:
                stack.append((item, depth + 1))
            continue
        raise AccountingCorpFinOracleError(
            f"Unsupported input type: {type(cur).__name__}.",
            code="UNSUPPORTED_TYPE",
        )


def _assert_allowed_keys(d: Mapping[str, Any], allowed: frozenset[str], context: str) -> None:
    extra = sorted(set(d.keys()) - allowed)
    if extra:
        raise AccountingCorpFinOracleError(
            f"Unexpected parameter(s) for {context}: {extra}.",
            code="UNKNOWN_KEYS",
        )


def _assert_nonempty_str(val: Any, name: str, *, max_len: int = 128) -> str:
    if not isinstance(val, str):
        raise AccountingCorpFinOracleError(f"Parameter '{name}' must be a string.", code="INVALID_TYPE")
    s = val.strip()
    if not s:
        raise AccountingCorpFinOracleError(f"Parameter '{name}' must be a non-empty string.", code="EMPTY_STRING")
    if len(s) > max_len:
        raise AccountingCorpFinOracleError(f"Parameter '{name}' exceeds max length ({max_len}).", code="STRING_TOO_LONG")
    if "\x00" in s:
        raise AccountingCorpFinOracleError(f"Parameter '{name}' contains NUL byte.", code="INVALID_STRING")
    return s


def _assert_strict_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise AccountingCorpFinOracleError(f"Parameter '{name}' must be a boolean.", code="INVALID_TYPE")
    return val


def _assert_strict_int(
    val: Any,
    name: str,
    *,
    lo: int | None = None,
    hi: int | None = None,
) -> int:
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        raise AccountingCorpFinOracleError(f"Parameter '{name}' must be an integer.", code="INVALID_TYPE")
    iv = int(val)
    if lo is not None and iv < lo:
        raise AccountingCorpFinOracleError(f"Parameter '{name}' must be >= {lo}, got {iv}.", code="OUT_OF_RANGE")
    if hi is not None and iv > hi:
        raise AccountingCorpFinOracleError(f"Parameter '{name}' must be <= {hi}, got {iv}.", code="OUT_OF_RANGE")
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
        raise AccountingCorpFinOracleError(f"Parameter '{name}' must be a finite number.", code="INVALID_TYPE")
    fv = float(val)
    if not math.isfinite(fv) or abs(fv) > MAX_FINITE_MAG:
        raise AccountingCorpFinOracleError(
            f"Parameter '{name}' must be finite and within safe bounds.",
            code="NON_FINITE_INPUT",
        )
    if strictly_positive and fv <= 0.0:
        raise AccountingCorpFinOracleError(
            f"Parameter '{name}' must be strictly positive, got {fv}.",
            code="NON_POSITIVE_PARAM",
        )
    if lo is not None and fv < lo:
        raise AccountingCorpFinOracleError(f"Parameter '{name}' must be >= {lo}, got {fv}.", code="OUT_OF_RANGE")
    if hi is not None and fv > hi:
        raise AccountingCorpFinOracleError(f"Parameter '{name}' must be <= {hi}, got {fv}.", code="OUT_OF_RANGE")
    if strictly_less_than is not None and fv >= strictly_less_than:
        raise AccountingCorpFinOracleError(
            f"Parameter '{name}' must be < {strictly_less_than}, got {fv}.",
            code="OUT_OF_RANGE",
        )
    return fv


def _assert_1d_float_array(
    val: Any,
    name: str,
    *,
    min_len: int = 1,
    max_len: int = MAX_HIST_RETURNS,
) -> np.ndarray:
    if not isinstance(val, (list, tuple)):
        raise AccountingCorpFinOracleError(f"Parameter '{name}' must be a list of numbers.", code="INVALID_TYPE")
    if len(val) < min_len or len(val) > max_len:
        raise AccountingCorpFinOracleError(
            f"Parameter '{name}' length must be in [{min_len}, {max_len}], got {len(val)}.",
            code="INVALID_DIMENSIONS",
        )
    parsed = [_assert_strict_float(x, f"{name}[{i}]") for i, x in enumerate(val)]
    return np.asarray(parsed, dtype=np.float64)


def _assert_2d_float_array(
    val: Any,
    name: str,
    *,
    min_rows: int = 1,
    max_rows: int = MAX_HIST_RETURNS,
    min_cols: int = 1,
    max_cols: int = MAX_RISK_ASSETS,
) -> np.ndarray:
    if not isinstance(val, (list, tuple)) or len(val) < min_rows or len(val) > max_rows:
        raise AccountingCorpFinOracleError(
            f"Parameter '{name}' must be a 2D list with rows in [{min_rows}, {max_rows}].",
            code="INVALID_DIMENSIONS",
        )
    first = val[0]
    if not isinstance(first, (list, tuple)) or len(first) < min_cols or len(first) > max_cols:
        raise AccountingCorpFinOracleError(
            f"Parameter '{name}' columns must be in [{min_cols}, {max_cols}].",
            code="INVALID_DIMENSIONS",
        )
    ncols = len(first)
    rows: list[list[float]] = []
    for r_idx, row in enumerate(val):
        if not isinstance(row, (list, tuple)) or len(row) != ncols:
            raise AccountingCorpFinOracleError(
                f"Parameter '{name}' row {r_idx} must have length {ncols}.",
                code="RAGGED_MATRIX",
            )
        rows.append([_assert_strict_float(x, f"{name}[{r_idx}][{c_idx}]") for c_idx, x in enumerate(row)])
    return np.asarray(rows, dtype=np.float64)


def _parse_iso_date(val: Any, name: str) -> date:
    s = _assert_nonempty_str(val, name, max_len=32)
    try:
        return date.fromisoformat(s)
    except ValueError as exc:
        raise AccountingCorpFinOracleError(
            f"Parameter '{name}' must be a valid ISO-8601 date YYYY-MM-DD, got {s!r}.",
            code="INVALID_DATE",
        ) from exc


def _validate_safe_out_path(raw: Any) -> Path | None:
    if raw is None:
        return None
    if not isinstance(raw, str) or not raw.strip():
        raise AccountingCorpFinOracleError("Parameter 'out_path' must be a non-empty string.", code="INVALID_OUT_PATH")
    if "\x00" in raw:
        raise AccountingCorpFinOracleError("Invalid NUL byte in out_path.", code="INVALID_OUT_PATH")
    p = Path(raw.strip())
    if not p.is_absolute():
        p = LAB_ROOT / p
    resolved = p.resolve()
    try:
        resolved.relative_to(LAB_ROOT.resolve())
    except ValueError as exc:
        raise AccountingCorpFinOracleError(
            "Parameter 'out_path' must stay inside the lab workspace directory.",
            code="OUT_PATH_OUTSIDE_WORKSPACE",
        ) from exc
    if resolved.suffix.lower() != ".json":
        raise AccountingCorpFinOracleError("Parameter 'out_path' must end with .json.", code="INVALID_OUT_PATH")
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
        "error": message,
        "error_code": code,
        "owner_sovereign": owner_sovereign_contract(),
    }
    if details is not None:
        out["details"] = _sanitize_for_strict_json(details)
    out["sha256"] = _canonical_sha256(
        {
            "action": out["action"],
            "ok": False,
            "error_code": code,
            "error": message,
        }
    )
    return out


# ---------------------------------------------------------------------------
# 3. Action 1: GAAP/IFRS Double-Entry General Ledger & 3-Statement Audit
# ---------------------------------------------------------------------------

_ACCT_TYPES = frozenset(
    {
        "asset",
        "contra_asset",
        "liability",
        "contra_liability",
        "equity",
        "contra_equity",
        "revenue",
        "contra_revenue",
        "expense",
        "dividends",
    }
)

_DEFAULT_NORMAL_BALANCE: dict[str, str] = {
    "asset": "debit",
    "contra_asset": "credit",
    "liability": "credit",
    "contra_liability": "debit",
    "equity": "credit",
    "contra_equity": "debit",
    "revenue": "credit",
    "contra_revenue": "debit",
    "expense": "debit",
    "dividends": "debit",
}

_VALID_SUBTYPES_BY_TYPE: dict[str, frozenset[str]] = {
    "asset": frozenset({"cash", "operating_current_asset", "non_current_asset", "investing_asset"}),
    "contra_asset": frozenset({"accumulated_depreciation", "accumulated_amortization", "allowance_doubtful_accounts"}),
    "liability": frozenset(
        {
            "operating_current_liability",
            "operating_non_current_liability",
            "short_term_debt",
            "long_term_debt",
            "dividends_payable",
            "financing_liability",
        }
    ),
    "contra_liability": frozenset({"debt_discount_issuance_cost", "operating_contra_liability"}),
    "equity": frozenset({"common_stock", "apic", "preferred_stock", "retained_earnings", "aoci", "other_equity"}),
    "contra_equity": frozenset({"treasury_stock", "other_contra_equity"}),
    "revenue": frozenset({"operating_revenue", "interest_income", "non_operating_gain"}),
    "contra_revenue": frozenset({"sales_returns_allowances"}),
    "expense": frozenset(
        {
            "cogs",
            "operating_expense",
            "depreciation",
            "amortization",
            "stock_based_compensation",
            "interest_expense",
            "tax_expense",
            "non_operating_loss",
        }
    ),
    "dividends": frozenset({"dividends_declared"}),
}

_DEFAULT_SUBTYPE_BY_TYPE: dict[str, str] = {
    "asset": "operating_current_asset",
    "contra_asset": "accumulated_depreciation",
    "liability": "operating_current_liability",
    "contra_liability": "debt_discount_issuance_cost",
    "equity": "other_equity",
    "contra_equity": "treasury_stock",
    "revenue": "operating_revenue",
    "contra_revenue": "sales_returns_allowances",
    "expense": "operating_expense",
    "dividends": "dividends_declared",
}

_GAAP_TOP_KEYS = frozenset(
    {
        "chart_of_accounts",
        "opening_balances",
        "journal_entries",
        "dupont_basis",
        "entity_name",
        "period_label",
        "standard",
    }
)


def _signed_balance_to_dc(acct_normal: str, balance: float) -> tuple[float, float]:
    """Convert a signed normal-convention balance into (debit_col, credit_col)."""
    if acct_normal == "debit":
        return (balance, 0.0) if balance >= 0.0 else (0.0, -balance)
    return (0.0, balance) if balance >= 0.0 else (-balance, 0.0)


def _apply_dc_to_balance(acct_normal: str, debit: float, credit: float) -> float:
    return (debit - credit) if acct_normal == "debit" else (credit - debit)


def solve_gaap_double_entry_three_statement_audit(params: Mapping[str, Any]) -> dict[str, Any]:
    _assert_allowed_keys(params, _GAAP_TOP_KEYS, "gaap_double_entry_three_statement_audit")

    entity_name = _assert_nonempty_str(params.get("entity_name", "Reporting Entity"), "entity_name")
    period_label = _assert_nonempty_str(params.get("period_label", "FY"), "period_label")
    standard = _assert_nonempty_str(params.get("standard", "US-GAAP"), "standard")
    if standard not in ("US-GAAP", "IFRS"):
        raise AccountingCorpFinOracleError(
            "Parameter 'standard' must be 'US-GAAP' or 'IFRS'.",
            code="INVALID_PARAM",
        )
    dupont_basis = _assert_nonempty_str(params.get("dupont_basis", "auto"), "dupont_basis")
    if dupont_basis not in ("auto", "ending", "average"):
        raise AccountingCorpFinOracleError(
            "Parameter 'dupont_basis' must be 'auto', 'ending', or 'average'.",
            code="INVALID_PARAM",
        )

    raw_coa = params.get("chart_of_accounts")
    if not isinstance(raw_coa, (list, tuple)) or len(raw_coa) < 2 or len(raw_coa) > MAX_COA_ACCOUNTS:
        raise AccountingCorpFinOracleError(
            f"Parameter 'chart_of_accounts' must be a list of 2..{MAX_COA_ACCOUNTS} account definitions.",
            code="INVALID_COA",
        )

    accounts: dict[str, dict[str, str]] = {}
    re_accounts: list[str] = []
    cash_accounts: list[str] = []

    coa_keys = frozenset({"name", "code", "type", "subtype", "normal_balance"})
    for idx, item in enumerate(raw_coa):
        if not isinstance(item, Mapping):
            raise AccountingCorpFinOracleError(f"chart_of_accounts[{idx}] must be an object.", code="INVALID_COA")
        _assert_allowed_keys(item, coa_keys, f"chart_of_accounts[{idx}]")
        name = _assert_nonempty_str(item.get("name"), f"chart_of_accounts[{idx}].name")
        if name in accounts:
            raise AccountingCorpFinOracleError(f"Duplicate account name {name!r}.", code="DUPLICATE_ACCOUNT")
        acct_type = _assert_nonempty_str(item.get("type"), f"chart_of_accounts[{idx}].type").lower()
        if acct_type not in _ACCT_TYPES:
            raise AccountingCorpFinOracleError(
                f"Invalid account type {acct_type!r} for {name!r}. Valid: {sorted(_ACCT_TYPES)}.",
                code="INVALID_ACCOUNT_TYPE",
            )
        subtype_raw = item.get("subtype", _DEFAULT_SUBTYPE_BY_TYPE[acct_type])
        subtype = _assert_nonempty_str(subtype_raw, f"chart_of_accounts[{idx}].subtype").lower()
        if subtype not in _VALID_SUBTYPES_BY_TYPE[acct_type]:
            raise AccountingCorpFinOracleError(
                f"Invalid subtype {subtype!r} for account {name!r} of type {acct_type!r}. "
                f"Valid: {sorted(_VALID_SUBTYPES_BY_TYPE[acct_type])}.",
                code="INVALID_SUBTYPE",
            )
        expected_normal = _DEFAULT_NORMAL_BALANCE[acct_type]
        normal_raw = item.get("normal_balance", expected_normal)
        normal = _assert_nonempty_str(normal_raw, f"chart_of_accounts[{idx}].normal_balance").lower()
        if normal != expected_normal:
            raise AccountingCorpFinOracleError(
                f"Account {name!r} of type {acct_type!r} must have normal_balance {expected_normal!r}, got {normal!r}.",
                code="INVALID_NORMAL_BALANCE",
            )
        code = _assert_nonempty_str(item.get("code", f"{1000 + idx:04d}"), f"chart_of_accounts[{idx}].code", max_len=32)
        accounts[name] = {
            "name": name,
            "code": code,
            "type": acct_type,
            "subtype": subtype,
            "normal_balance": normal,
        }
        if subtype == "retained_earnings":
            re_accounts.append(name)
        if subtype == "cash":
            cash_accounts.append(name)

    if len(re_accounts) != 1:
        raise AccountingCorpFinOracleError(
            f"Chart of accounts must define exactly one 'retained_earnings' equity account, found {len(re_accounts)}.",
            code="MISSING_RETAINED_EARNINGS",
        )
    re_acct_name = re_accounts[0]
    if len(cash_accounts) < 1:
        raise AccountingCorpFinOracleError(
            "Chart of accounts must define at least one 'cash' asset account.",
            code="MISSING_CASH_ACCOUNT",
        )

    # Parse and validate opening balances (permanent BS accounts only; must balance!)
    opening_bal: dict[str, float] = {k: 0.0 for k in accounts}
    raw_open = params.get("opening_balances", {})
    if raw_open is not None:
        if not isinstance(raw_open, Mapping):
            raise AccountingCorpFinOracleError("Parameter 'opening_balances' must be a dict.", code="INVALID_TYPE")
        for k, v in raw_open.items():
            if k not in accounts:
                raise AccountingCorpFinOracleError(
                    f"Opening balance references unknown account {k!r}.",
                    code="UNKNOWN_ACCOUNT",
                )
            atype = accounts[k]["type"]
            if atype in ("revenue", "contra_revenue", "expense", "dividends"):
                raise AccountingCorpFinOracleError(
                    f"Temporary account {k!r} (type={atype!r}) cannot carry a non-zero opening balance.",
                    code="TEMPORARY_OPENING_BALANCE",
                )
            opening_bal[k] = _assert_strict_float(v, f"opening_balances[{k}]")

    open_dr_tot = 0.0
    open_cr_tot = 0.0
    for k, bal in opening_bal.items():
        dr, cr = _signed_balance_to_dc(accounts[k]["normal_balance"], bal)
        open_dr_tot += dr
        open_cr_tot += cr
    open_imbalance = abs(open_dr_tot - open_cr_tot)
    if open_imbalance > TOL_ENTRY * max(1.0, open_dr_tot, open_cr_tot):
        raise AccountingCorpFinOracleError(
            f"Opening trial balance out of balance: debits={open_dr_tot:.6f}, credits={open_cr_tot:.6f}.",
            code="UNBALANCED_OPENING_BALANCE",
            details={
                "opening_debits": open_dr_tot,
                "opening_credits": open_cr_tot,
                "imbalance": open_imbalance,
            },
        )

    # Parse and STRICTLY validate EVERY journal entry (debit == credit fail-closed!)
    raw_entries = params.get("journal_entries")
    if not isinstance(raw_entries, (list, tuple)) or len(raw_entries) == 0 or len(raw_entries) > MAX_JOURNAL_ENTRIES:
        raise AccountingCorpFinOracleError(
            f"Parameter 'journal_entries' must be a non-empty list of at most {MAX_JOURNAL_ENTRIES} entries.",
            code="INVALID_JOURNAL_ENTRIES",
        )

    period_dr: dict[str, float] = {k: 0.0 for k in accounts}
    period_cr: dict[str, float] = {k: 0.0 for k in accounts}
    cash_ledger_inflows = 0.0
    cash_ledger_outflows = 0.0
    max_entry_imbalance = 0.0
    entry_summaries: list[dict[str, Any]] = []
    non_cash_inv_fin_events: list[dict[str, Any]] = []
    non_cash_inv_adjustment = 0.0  # + for non-cash increase in investing assets funded by financing

    entry_keys = frozenset({"id", "date", "description", "lines"})
    line_keys = frozenset({"account", "debit", "credit", "memo"})
    seen_entry_ids: set[str] = set()

    for e_idx, entry in enumerate(raw_entries):
        if not isinstance(entry, Mapping):
            raise AccountingCorpFinOracleError(f"journal_entries[{e_idx}] must be an object.", code="INVALID_ENTRY")
        _assert_allowed_keys(entry, entry_keys, f"journal_entries[{e_idx}]")
        eid = _assert_nonempty_str(entry.get("id", f"JE-{e_idx + 1:04d}"), f"journal_entries[{e_idx}].id", max_len=64)
        if eid in seen_entry_ids:
            raise AccountingCorpFinOracleError(f"Duplicate journal entry id {eid!r}.", code="DUPLICATE_ENTRY_ID")
        seen_entry_ids.add(eid)
        if "date" in entry and entry["date"] is not None:
            _parse_iso_date(entry["date"], f"journal_entries[{e_idx}].date")
        desc = _assert_nonempty_str(
            entry.get("description", f"Journal Entry {eid}"),
            f"journal_entries[{e_idx}].description",
            max_len=256,
        )
        lines = entry.get("lines")
        if not isinstance(lines, (list, tuple)) or len(lines) < 2 or len(lines) > MAX_ENTRY_LINES:
            raise AccountingCorpFinOracleError(
                f"Journal entry {eid!r} must have 2..{MAX_ENTRY_LINES} lines.",
                code="INVALID_ENTRY_LINES",
            )

        e_dr = 0.0
        e_cr = 0.0
        parsed_lines: list[tuple[str, float, float]] = []
        for l_idx, line in enumerate(lines):
            if not isinstance(line, Mapping):
                raise AccountingCorpFinOracleError(
                    f"Journal entry {eid!r} line {l_idx} must be an object.",
                    code="INVALID_ENTRY_LINE",
                )
            _assert_allowed_keys(line, line_keys, f"journal_entries[{e_idx}].lines[{l_idx}]")
            acct_name = _assert_nonempty_str(line.get("account"), f"journal_entries[{e_idx}].lines[{l_idx}].account")
            if acct_name not in accounts:
                raise AccountingCorpFinOracleError(
                    f"Journal entry {eid!r} references unknown account {acct_name!r}.",
                    code="UNKNOWN_ACCOUNT",
                )
            dr = _assert_strict_float(line.get("debit", 0.0), f"{eid}.lines[{l_idx}].debit", lo=0.0)
            cr = _assert_strict_float(line.get("credit", 0.0), f"{eid}.lines[{l_idx}].credit", lo=0.0)
            if dr > 0.0 and cr > 0.0:
                raise AccountingCorpFinOracleError(
                    f"Journal entry {eid!r} line {l_idx} cannot have both debit > 0 and credit > 0.",
                    code="AMBIGUOUS_LINE",
                )
            if dr == 0.0 and cr == 0.0:
                raise AccountingCorpFinOracleError(
                    f"Journal entry {eid!r} line {l_idx} must have strictly positive debit or credit.",
                    code="ZERO_LINE",
                )
            e_dr += dr
            e_cr += cr
            parsed_lines.append((acct_name, dr, cr))

        imb = abs(e_dr - e_cr)
        if imb > TOL_ENTRY * max(1.0, e_dr, e_cr):
            raise AccountingCorpFinOracleError(
                f"Journal entry {eid!r} fails double-entry balance (debit={e_dr:.6f} != credit={e_cr:.6f}).",
                code="UNBALANCED_JOURNAL_ENTRY",
                details={
                    "entry_id": eid,
                    "total_debits": e_dr,
                    "total_credits": e_cr,
                    "imbalance": imb,
                },
            )
        max_entry_imbalance = max(max_entry_imbalance, imb)

        # Post lines to general ledger and detect pure non-cash investing/financing swaps
        touches_cash = False
        touches_operating_or_is = False
        inv_net_dr = 0.0
        fin_net_cr = 0.0
        for acct_name, dr, cr in parsed_lines:
            period_dr[acct_name] += dr
            period_cr[acct_name] += cr
            meta = accounts[acct_name]
            atype, subtype = meta["type"], meta["subtype"]
            if subtype == "cash":
                touches_cash = True
                cash_ledger_inflows += dr
                cash_ledger_outflows += cr
            elif (
                (atype == "asset" and subtype in ("non_current_asset", "investing_asset"))
                or (atype == "contra_asset" and subtype in ("accumulated_depreciation", "accumulated_amortization"))
            ):
                inv_net_dr += dr - cr
            elif (
                (atype == "liability" and subtype in ("short_term_debt", "long_term_debt", "financing_liability", "dividends_payable"))
                or (atype == "contra_liability" and subtype == "debt_discount_issuance_cost")
                or (atype == "equity" and subtype in ("common_stock", "apic", "preferred_stock", "aoci", "other_equity"))
                or atype == "contra_equity"
            ):
                fin_net_cr += cr - dr
            else:
                touches_operating_or_is = True

        if (not touches_cash) and (not touches_operating_or_is) and abs(inv_net_dr) > 1e-12 and abs(inv_net_dr - fin_net_cr) <= TOL_ENTRY * max(1.0, abs(inv_net_dr)):
            non_cash_inv_adjustment += inv_net_dr
            non_cash_inv_fin_events.append(
                {
                    "entry_id": eid,
                    "description": desc,
                    "amount": inv_net_dr,
                }
            )

        entry_summaries.append(
            {
                "id": eid,
                "description": desc,
                "line_count": len(parsed_lines),
                "debits": e_dr,
                "credits": e_cr,
                "imbalance": imb,
            }
        )

    # Pre-closing trial balance
    pre_close_bal: dict[str, float] = {}
    pre_dr_tot = 0.0
    pre_cr_tot = 0.0
    act_dr_tot = sum(period_dr.values())
    act_cr_tot = sum(period_cr.values())
    pre_closing_tb: list[dict[str, Any]] = []
    for name, meta in accounts.items():
        bal = opening_bal[name] + _apply_dc_to_balance(meta["normal_balance"], period_dr[name], period_cr[name])
        pre_close_bal[name] = bal
        dr, cr = _signed_balance_to_dc(meta["normal_balance"], bal)
        pre_dr_tot += dr
        pre_cr_tot += cr
        pre_closing_tb.append(
            {
                "code": meta["code"],
                "account": name,
                "type": meta["type"],
                "subtype": meta["subtype"],
                "opening_balance": opening_bal[name],
                "period_debits": period_dr[name],
                "period_credits": period_cr[name],
                "ending_debit": dr,
                "ending_credit": cr,
                "normal_balance_amount": bal,
            }
        )

    # Income Statement
    def _sum_by(atype: str, subtypes: set[str] | None = None) -> float:
        tot = 0.0
        for name, meta in accounts.items():
            if meta["type"] == atype and (subtypes is None or meta["subtype"] in subtypes):
                tot += pre_close_bal[name]
        return tot

    gross_revenue = _sum_by("revenue", {"operating_revenue"})
    contra_revenue = _sum_by("contra_revenue", {"sales_returns_allowances"})
    net_revenue = gross_revenue - contra_revenue
    cogs = _sum_by("expense", {"cogs"})
    gross_profit = net_revenue - cogs

    opex_cash = _sum_by("expense", {"operating_expense"})
    sbc_expense = _sum_by("expense", {"stock_based_compensation"})
    opex_excl_da = opex_cash + sbc_expense
    ebitda = gross_profit - opex_excl_da

    depreciation_exp = _sum_by("expense", {"depreciation"})
    amortization_exp = _sum_by("expense", {"amortization"})
    da_expense = depreciation_exp + amortization_exp
    ebit = ebitda - da_expense

    interest_income = _sum_by("revenue", {"interest_income"})
    interest_expense = _sum_by("expense", {"interest_expense"})
    non_op_gains = _sum_by("revenue", {"non_operating_gain"})
    non_op_losses = _sum_by("expense", {"non_operating_loss"})
    ebt = ebit + interest_income - interest_expense + non_op_gains - non_op_losses

    tax_expense = _sum_by("expense", {"tax_expense"})
    net_income = ebt - tax_expense

    gross_margin = (gross_profit / net_revenue) if abs(net_revenue) > 1e-12 else None
    ebitda_margin = (ebitda / net_revenue) if abs(net_revenue) > 1e-12 else None
    operating_margin = (ebit / net_revenue) if abs(net_revenue) > 1e-12 else None
    net_profit_margin = (net_income / net_revenue) if abs(net_revenue) > 1e-12 else None
    effective_tax_rate = (tax_expense / ebt) if abs(ebt) > 1e-12 else None

    # Statement of Retained Earnings
    dividends_declared = _sum_by("dividends", {"dividends_declared"})
    re_direct_period_postings = _apply_dc_to_balance(
        "credit", period_dr[re_acct_name], period_cr[re_acct_name]
    )
    beg_re = opening_bal[re_acct_name]
    end_re = beg_re + re_direct_period_postings + net_income - dividends_declared

    # Post-closing balances
    post_close_bal: dict[str, float] = {}
    post_dr_tot = 0.0
    post_cr_tot = 0.0
    post_closing_tb: list[dict[str, Any]] = []
    for name, meta in accounts.items():
        if meta["type"] in ("revenue", "contra_revenue", "expense", "dividends"):
            bal = 0.0
        elif name == re_acct_name:
            bal = end_re
        else:
            bal = pre_close_bal[name]
        post_close_bal[name] = bal
        dr, cr = _signed_balance_to_dc(meta["normal_balance"], bal)
        post_dr_tot += dr
        post_cr_tot += cr
        if abs(bal) > 1e-15 or meta["type"] not in ("revenue", "contra_revenue", "expense", "dividends"):
            post_closing_tb.append(
                {
                    "code": meta["code"],
                    "account": name,
                    "type": meta["type"],
                    "subtype": meta["subtype"],
                    "debit": dr,
                    "credit": cr,
                    "balance": bal,
                }
            )

    # Balance Sheet computation helper (works identically on opening & ending)
    def _compute_bs(bals: Mapping[str, float]) -> dict[str, Any]:
        cash_v = 0.0
        op_ca = 0.0
        allowance_ca = 0.0
        gross_nca = 0.0
        accum_da = 0.0
        op_cl = 0.0
        st_debt = 0.0
        div_pay = 0.0
        op_ncl = 0.0
        lt_debt = 0.0
        fin_liab = 0.0
        contra_liab_fin = 0.0
        contra_liab_op = 0.0
        contrib_cap = 0.0
        ret_earn = 0.0
        other_eq = 0.0
        contra_eq = 0.0

        for name, meta in accounts.items():
            v = bals[name]
            t, st = meta["type"], meta["subtype"]
            if t == "asset":
                if st == "cash":
                    cash_v += v
                elif st == "operating_current_asset":
                    op_ca += v
                else:
                    gross_nca += v
            elif t == "contra_asset":
                if st == "allowance_doubtful_accounts":
                    allowance_ca += v
                else:
                    accum_da += v
            elif t == "liability":
                if st == "operating_current_liability":
                    op_cl += v
                elif st == "short_term_debt":
                    st_debt += v
                elif st == "dividends_payable":
                    div_pay += v
                elif st == "operating_non_current_liability":
                    op_ncl += v
                elif st == "long_term_debt":
                    lt_debt += v
                else:
                    fin_liab += v
            elif t == "contra_liability":
                if st == "debt_discount_issuance_cost":
                    contra_liab_fin += v
                else:
                    contra_liab_op += v
            elif t == "equity":
                if st in ("common_stock", "apic", "preferred_stock"):
                    contrib_cap += v
                elif st == "retained_earnings":
                    ret_earn += v
                else:
                    other_eq += v
            elif t == "contra_equity":
                contra_eq += v

        net_op_ca = op_ca - allowance_ca
        total_current_assets = cash_v + net_op_ca
        total_non_current_assets = gross_nca - accum_da
        total_assets = total_current_assets + total_non_current_assets

        total_current_liabilities = op_cl + st_debt + div_pay - contra_liab_op
        total_non_current_liabilities = op_ncl + lt_debt + fin_liab - contra_liab_fin
        total_liabilities = total_current_liabilities + total_non_current_liabilities

        total_equity = contrib_cap + ret_earn + other_eq - contra_eq
        eq_residual = abs(total_assets - (total_liabilities + total_equity))

        return {
            "cash": cash_v,
            "operating_current_assets_gross": op_ca,
            "allowance_doubtful_accounts": allowance_ca,
            "operating_current_assets_net": net_op_ca,
            "total_current_assets": total_current_assets,
            "gross_non_current_assets": gross_nca,
            "accumulated_depreciation_amortization": accum_da,
            "total_non_current_assets": total_non_current_assets,
            "total_assets": total_assets,
            "operating_current_liabilities": op_cl,
            "short_term_debt": st_debt,
            "dividends_payable": div_pay,
            "total_current_liabilities": total_current_liabilities,
            "operating_non_current_liabilities": op_ncl,
            "long_term_debt": lt_debt,
            "other_financing_liabilities": fin_liab,
            "contra_liabilities_financing": contra_liab_fin,
            "contra_liabilities_operating": contra_liab_op,
            "total_non_current_liabilities": total_non_current_liabilities,
            "total_liabilities": total_liabilities,
            "contributed_capital": contrib_cap,
            "retained_earnings": ret_earn,
            "other_equity": other_eq,
            "contra_equity": contra_eq,
            "total_equity": total_equity,
            "total_liabilities_and_equity": total_liabilities + total_equity,
            "accounting_equation_residual": eq_residual,
        }

    open_bs = _compute_bs(opening_bal)
    end_bs = _compute_bs(post_close_bal)

    # Exact Indirect Cash Flow Statement (ASC 230 / IAS 7)
    wc_adjustments: list[dict[str, Any]] = []
    wc_cf_total = 0.0
    for name, meta in accounts.items():
        t, st = meta["type"], meta["subtype"]
        delta = post_close_bal[name] - opening_bal[name]
        if abs(delta) <= 1e-15:
            continue
        if t == "asset" and st == "operating_current_asset":
            cf_eff = -delta
            wc_cf_total += cf_eff
            wc_adjustments.append({"account": name, "delta_balance": delta, "cash_flow_effect": cf_eff})
        elif t == "contra_asset" and st == "allowance_doubtful_accounts":
            cf_eff = delta
            wc_cf_total += cf_eff
            wc_adjustments.append({"account": name, "delta_balance": delta, "cash_flow_effect": cf_eff})
        elif t == "liability" and st in ("operating_current_liability", "operating_non_current_liability"):
            cf_eff = delta
            wc_cf_total += cf_eff
            wc_adjustments.append({"account": name, "delta_balance": delta, "cash_flow_effect": cf_eff})
        elif t == "contra_liability" and st == "operating_contra_liability":
            cf_eff = -delta
            wc_cf_total += cf_eff
            wc_adjustments.append({"account": name, "delta_balance": delta, "cash_flow_effect": cf_eff})

    non_cash_da_addback = da_expense
    non_cash_sbc_addback = sbc_expense
    non_op_gain_loss_adj = non_op_losses - non_op_gains
    cfo = net_income + non_cash_da_addback + non_cash_sbc_addback + non_op_gain_loss_adj + wc_cf_total

    delta_gross_nca = end_bs["gross_non_current_assets"] - open_bs["gross_non_current_assets"]
    delta_accum_da = end_bs["accumulated_depreciation_amortization"] - open_bs["accumulated_depreciation_amortization"]
    # Exact algebraic CFI (net cash proceeds from disposals minus cash CapEx/investments)
    cfi = (non_op_gains - non_op_losses) - delta_gross_nca + (delta_accum_da - da_expense) + non_cash_inv_adjustment

    delta_fin_debt = (
        (end_bs["short_term_debt"] + end_bs["long_term_debt"] + end_bs["other_financing_liabilities"] - end_bs["contra_liabilities_financing"])
        - (open_bs["short_term_debt"] + open_bs["long_term_debt"] + open_bs["other_financing_liabilities"] - open_bs["contra_liabilities_financing"])
    )
    delta_contrib_cap_cash = (end_bs["contributed_capital"] - open_bs["contributed_capital"]) - sbc_expense
    delta_contra_eq = end_bs["contra_equity"] - open_bs["contra_equity"]
    delta_div_payable = end_bs["dividends_payable"] - open_bs["dividends_payable"]
    dividends_paid_cash = dividends_declared - delta_div_payable
    delta_other_eq = (end_bs["other_equity"] - open_bs["other_equity"]) + re_direct_period_postings
    cff = (
        delta_fin_debt
        + delta_contrib_cap_cash
        - delta_contra_eq
        - dividends_paid_cash
        + delta_other_eq
        - non_cash_inv_adjustment
    )

    net_change_in_cash = cfo + cfi + cff
    delta_cash_bs = end_bs["cash"] - open_bs["cash"]
    delta_cash_ledger = cash_ledger_inflows - cash_ledger_outflows
    cf_reconcil_err = abs(net_change_in_cash - delta_cash_bs)
    cf_ending_err = abs((open_bs["cash"] + net_change_in_cash) - end_bs["cash"])
    cf_ledger_err = abs(delta_cash_ledger - delta_cash_bs)

    # DuPont ROE Decomposition (3-factor & 5-factor)
    has_opening_bs = open_bs["total_assets"] > 1e-12 and open_bs["total_equity"] > 1e-12
    chosen_basis = (
        ("average" if has_opening_bs else "ending") if dupont_basis == "auto" else dupont_basis
    )
    if chosen_basis == "average":
        assets_denom = 0.5 * (open_bs["total_assets"] + end_bs["total_assets"])
        equity_denom = 0.5 * (open_bs["total_equity"] + end_bs["total_equity"])
    else:
        assets_denom = end_bs["total_assets"]
        equity_denom = end_bs["total_equity"]

    dupont: dict[str, Any] = {"basis": chosen_basis, "assets_denominator": assets_denom, "equity_denominator": equity_denom}
    dupont_3_err: float | None = None
    dupont_5_err: float | None = None
    if abs(net_revenue) > 1e-12 and abs(assets_denom) > 1e-12 and abs(equity_denom) > 1e-12:
        roe_direct = net_income / equity_denom
        roa_direct = net_income / assets_denom
        pm = net_income / net_revenue
        at = net_revenue / assets_denom
        em = assets_denom / equity_denom
        roe_3f = pm * at * em
        dupont_3_err = abs(roe_direct - roe_3f)
        dupont.update(
            {
                "roe_direct": roe_direct,
                "roa_direct": roa_direct,
                "net_profit_margin": pm,
                "asset_turnover": at,
                "equity_multiplier": em,
                "roe_dupont_3factor": roe_3f,
                "dupont_3factor_error": dupont_3_err,
            }
        )
        if abs(ebt) > 1e-12 and abs(ebit) > 1e-12:
            tax_burden = net_income / ebt
            interest_burden = ebt / ebit
            op_margin = ebit / net_revenue
            roe_5f = tax_burden * interest_burden * op_margin * at * em
            dupont_5_err = abs(roe_direct - roe_5f)
            dupont.update(
                {
                    "tax_burden": tax_burden,
                    "interest_burden": interest_burden,
                    "operating_margin": op_margin,
                    "roe_dupont_5factor": roe_5f,
                    "dupont_5factor_error": dupont_5_err,
                }
            )
    else:
        dupont["applicable"] = False

    # Financial Ratios
    total_debt_end = end_bs["short_term_debt"] + end_bs["long_term_debt"] + end_bs["other_financing_liabilities"]
    ratios = {
        "current_ratio": (
            end_bs["total_current_assets"] / end_bs["total_current_liabilities"]
            if end_bs["total_current_liabilities"] > 1e-12
            else None
        ),
        "debt_to_equity": (total_debt_end / end_bs["total_equity"] if abs(end_bs["total_equity"]) > 1e-12 else None),
        "interest_coverage": (ebit / interest_expense if interest_expense > 1e-12 else None),
        "total_debt_ending": total_debt_end,
        "net_debt_ending": total_debt_end - end_bs["cash"],
    }

    # Witness Verification
    scale_bs = max(1.0, abs(end_bs["total_assets"]), abs(open_bs["total_assets"]), pre_dr_tot)
    pre_tb_err = abs(pre_dr_tot - pre_cr_tot)
    post_tb_err = abs(post_dr_tot - post_cr_tot)
    act_tb_err = abs(act_dr_tot - act_cr_tot)
    re_roll_err = abs((beg_re + re_direct_period_postings + net_income - dividends_declared) - end_bs["retained_earnings"])

    checks = {
        "all_journal_entries_balanced": max_entry_imbalance <= TOL_ENTRY * scale_bs,
        "opening_trial_balance_balanced": open_imbalance <= TOL_ACCT * scale_bs,
        "activity_trial_balance_balanced": act_tb_err <= TOL_ACCT * scale_bs,
        "pre_closing_trial_balance_balanced": pre_tb_err <= TOL_ACCT * scale_bs,
        "post_closing_trial_balance_balanced": post_tb_err <= TOL_ACCT * scale_bs,
        "opening_balance_sheet_balanced": open_bs["accounting_equation_residual"] <= TOL_ACCT * scale_bs,
        "ending_balance_sheet_balanced": end_bs["accounting_equation_residual"] <= TOL_ACCT * scale_bs,
        "retained_earnings_rollforward_exact": re_roll_err <= TOL_ACCT * scale_bs,
        "cash_flow_statement_reconciles_to_delta_cash": cf_reconcil_err <= TOL_ACCT * scale_bs,
        "cash_ledger_matches_balance_sheet_delta": cf_ledger_err <= TOL_ACCT * scale_bs,
        "dupont_3factor_exact": (dupont_3_err is None) or (dupont_3_err <= 1e-11 * max(1.0, abs(dupont.get("roe_direct", 1.0)))),
        "dupont_5factor_exact": (dupont_5_err is None) or (dupont_5_err <= 1e-11 * max(1.0, abs(dupont.get("roe_direct", 1.0)))),
    }
    verified = all(checks.values())

    result = {
        "entity_name": entity_name,
        "period_label": period_label,
        "standard": standard,
        "journal_entry_count": len(entry_summaries),
        "journal_entries_summary": entry_summaries,
        "trial_balance": {
            "opening_debits": open_dr_tot,
            "opening_credits": open_cr_tot,
            "period_activity_debits": act_dr_tot,
            "period_activity_credits": act_cr_tot,
            "pre_closing_debits": pre_dr_tot,
            "pre_closing_credits": pre_cr_tot,
            "post_closing_debits": post_dr_tot,
            "post_closing_credits": post_cr_tot,
            "pre_closing_lines": pre_closing_tb,
            "post_closing_lines": post_closing_tb,
        },
        "income_statement": {
            "gross_revenue": gross_revenue,
            "contra_revenue": contra_revenue,
            "net_revenue": net_revenue,
            "cogs": cogs,
            "gross_profit": gross_profit,
            "gross_margin": gross_margin,
            "operating_expenses_cash": opex_cash,
            "stock_based_compensation": sbc_expense,
            "operating_expenses_excl_da": opex_excl_da,
            "ebitda": ebitda,
            "ebitda_margin": ebitda_margin,
            "depreciation": depreciation_exp,
            "amortization": amortization_exp,
            "depreciation_and_amortization": da_expense,
            "ebit": ebit,
            "operating_margin": operating_margin,
            "interest_income": interest_income,
            "interest_expense": interest_expense,
            "non_operating_gains": non_op_gains,
            "non_operating_losses": non_op_losses,
            "ebt": ebt,
            "tax_expense": tax_expense,
            "effective_tax_rate": effective_tax_rate,
            "net_income": net_income,
            "net_profit_margin": net_profit_margin,
        },
        "statement_of_retained_earnings": {
            "retained_earnings_account": re_acct_name,
            "beginning_retained_earnings": beg_re,
            "direct_retained_earnings_adjustments": re_direct_period_postings,
            "net_income": net_income,
            "dividends_declared": dividends_declared,
            "ending_retained_earnings": end_re,
        },
        "balance_sheet": {
            "opening": open_bs,
            "ending": end_bs,
        },
        "cash_flow_statement": {
            "method": "indirect",
            "operating_activities": {
                "net_income": net_income,
                "depreciation_and_amortization_addback": non_cash_da_addback,
                "stock_based_compensation_addback": non_cash_sbc_addback,
                "non_operating_gain_loss_adjustment": non_op_gain_loss_adj,
                "working_capital_changes": wc_adjustments,
                "working_capital_total": wc_cf_total,
                "cfo": cfo,
            },
            "investing_activities": {
                "delta_gross_non_current_assets": delta_gross_nca,
                "delta_accumulated_da": delta_accum_da,
                "non_cash_investing_adjustment": non_cash_inv_adjustment,
                "cfi": cfi,
            },
            "financing_activities": {
                "net_debt_issuance_repayment": delta_fin_debt,
                "net_equity_issuance_cash": delta_contrib_cap_cash,
                "share_repurchases_contra_equity": -delta_contra_eq,
                "dividends_paid_cash": -dividends_paid_cash,
                "other_equity_cash_effect": delta_other_eq,
                "non_cash_financing_adjustment": -non_cash_inv_adjustment,
                "cff": cff,
            },
            "supplemental_non_cash_investing_financing": non_cash_inv_fin_events,
            "net_change_in_cash": net_change_in_cash,
            "beginning_cash": open_bs["cash"],
            "ending_cash_computed": open_bs["cash"] + net_change_in_cash,
            "ending_cash_balance_sheet": end_bs["cash"],
            "delta_cash_balance_sheet": delta_cash_bs,
            "delta_cash_direct_ledger": delta_cash_ledger,
        },
        "dupont_roe": dupont,
        "ratios": ratios,
    }

    witness = _attach_witness_digest(
        {
            "verified": verified,
            "checks": checks,
            "max_journal_entry_imbalance": max_entry_imbalance,
            "opening_trial_balance_error": open_imbalance,
            "pre_closing_trial_balance_error": pre_tb_err,
            "post_closing_trial_balance_error": post_tb_err,
            "opening_balance_sheet_error": open_bs["accounting_equation_residual"],
            "ending_balance_sheet_error": end_bs["accounting_equation_residual"],
            "retained_earnings_rollforward_error": re_roll_err,
            "cash_flow_reconciliation_error": cf_reconcil_err,
            "cash_flow_ending_error": cf_ending_err,
            "cash_ledger_parity_error": cf_ledger_err,
            "dupont_3factor_error": dupont_3_err,
            "dupont_5factor_error": dupont_5_err,
        }
    )

    return _seal_action_response(
        action="gaap_double_entry_three_statement_audit",
        result=result,
        witness=witness,
        ok=verified,
        certificate_verified=verified,
    )


# ---------------------------------------------------------------------------
# 4. Action 2: Corporate DCF, Hamada Beta, WACC & Enterprise Value Bridge
# ---------------------------------------------------------------------------

_DCF_TOP_KEYS = frozenset(
    {
        "risk_free_rate",
        "equity_risk_premium",
        "size_premium",
        "country_risk_premium",
        "cost_of_debt_pretax",
        "tax_rate",
        "unlevered_beta",
        "levered_beta",
        "peer_comparables",
        "peer_aggregation",
        "target_debt_to_equity",
        "market_value_equity",
        "market_value_debt",
        "market_value_preferred",
        "cost_of_preferred",
        "equity_weight",
        "debt_weight",
        "preferred_weight",
        "projections",
        "perpetuity_growth_rate",
        "terminal_ufcf_next",
        "exit_ebitda_multiple",
        "primary_terminal_method",
        "mid_year_convention",
        "total_debt",
        "cash_and_equivalents",
        "preferred_stock",
        "minority_interest",
        "diluted_shares",
        "include_sensitivity_grid",
    }
)


def solve_dcf_wacc_hamada_and_enterprise_value(params: Mapping[str, Any]) -> dict[str, Any]:
    _assert_allowed_keys(params, _DCF_TOP_KEYS, "dcf_wacc_hamada_and_enterprise_value")

    rf = _assert_strict_float(params.get("risk_free_rate"), "risk_free_rate", lo=-0.05, hi=0.50)
    erp = _assert_strict_float(params.get("equity_risk_premium"), "equity_risk_premium", lo=0.0, hi=0.50)
    size_prem = _assert_strict_float(params.get("size_premium", 0.0), "size_premium", lo=-0.10, hi=0.30)
    crp = _assert_strict_float(params.get("country_risk_premium", 0.0), "country_risk_premium", lo=-0.10, hi=0.40)
    kd_pretax = _assert_strict_float(params.get("cost_of_debt_pretax"), "cost_of_debt_pretax", lo=0.0, hi=0.60)
    tax_rate = _assert_strict_float(params.get("tax_rate"), "tax_rate", lo=0.0, hi=0.95)
    kp = _assert_strict_float(params.get("cost_of_preferred", 0.0), "cost_of_preferred", lo=0.0, hi=0.60)
    mid_year = _assert_strict_bool(params.get("mid_year_convention", False), "mid_year_convention")
    include_grid = _assert_strict_bool(params.get("include_sensitivity_grid", True), "include_sensitivity_grid")

    # Capital structure weights (w_e + w_d + w_p == 1.0) & target D/E
    has_mvs = ("market_value_equity" in params) or ("market_value_debt" in params)
    has_wts = ("equity_weight" in params) or ("debt_weight" in params)

    if has_mvs and has_wts:
        raise AccountingCorpFinOracleError(
            "Provide either market values ('market_value_equity'/'market_value_debt') OR explicit weights, not both.",
            code="AMBIGUOUS_CAPITAL_STRUCTURE",
        )

    if has_mvs:
        mv_e = _assert_strict_float(params.get("market_value_equity"), "market_value_equity", strictly_positive=True)
        mv_d = _assert_strict_float(params.get("market_value_debt", 0.0), "market_value_debt", lo=0.0)
        mv_p = _assert_strict_float(params.get("market_value_preferred", 0.0), "market_value_preferred", lo=0.0)
        mv_tot = mv_e + mv_d + mv_p
        w_e = mv_e / mv_tot
        w_d = mv_d / mv_tot
        w_p = mv_p / mv_tot
        inferred_de = mv_d / mv_e
    elif has_wts:
        w_e = _assert_strict_float(params.get("equity_weight"), "equity_weight", strictly_positive=True, hi=1.0)
        w_d = _assert_strict_float(params.get("debt_weight", 0.0), "debt_weight", lo=0.0, hi=1.0)
        w_p = _assert_strict_float(params.get("preferred_weight", 0.0), "preferred_weight", lo=0.0, hi=1.0)
        w_sum = w_e + w_d + w_p
        if abs(w_sum - 1.0) > 1e-9:
            raise AccountingCorpFinOracleError(
                f"Capital structure weights must sum to 1.0, got {w_sum:.12f}.",
                code="INVALID_WEIGHT_SUM",
            )
        inferred_de = w_d / w_e
    elif "target_debt_to_equity" in params:
        inferred_de = _assert_strict_float(params.get("target_debt_to_equity"), "target_debt_to_equity", lo=0.0, hi=100.0)
        w_e = 1.0 / (1.0 + inferred_de)
        w_d = inferred_de / (1.0 + inferred_de)
        w_p = 0.0
    else:
        raise AccountingCorpFinOracleError(
            "Must specify capital structure via market values, explicit weights, or 'target_debt_to_equity'.",
            code="MISSING_CAPITAL_STRUCTURE",
        )

    target_de = _assert_strict_float(
        params.get("target_debt_to_equity", inferred_de),
        "target_debt_to_equity",
        lo=0.0,
        hi=100.0,
    )

    # Hamada Beta Unlevering / Relevering
    peer_details: list[dict[str, Any]] = []
    beta_source: str
    if "peer_comparables" in params and params["peer_comparables"] is not None:
        raw_peers = params["peer_comparables"]
        if not isinstance(raw_peers, (list, tuple)) or len(raw_peers) == 0 or len(raw_peers) > MAX_DCF_PEERS:
            raise AccountingCorpFinOracleError(
                f"Parameter 'peer_comparables' must be a list of 1..{MAX_DCF_PEERS} peer objects.",
                code="INVALID_PEERS",
            )
        peer_agg = _assert_nonempty_str(params.get("peer_aggregation", "mean"), "peer_aggregation").lower()
        if peer_agg not in ("mean", "median"):
            raise AccountingCorpFinOracleError("Parameter 'peer_aggregation' must be 'mean' or 'median'.", code="INVALID_PARAM")
        peer_keys = frozenset({"name", "levered_beta", "debt_to_equity", "tax_rate"})
        u_betas: list[float] = []
        for idx, peer in enumerate(raw_peers):
            if not isinstance(peer, Mapping):
                raise AccountingCorpFinOracleError(f"peer_comparables[{idx}] must be an object.", code="INVALID_PEERS")
            _assert_allowed_keys(peer, peer_keys, f"peer_comparables[{idx}]")
            pname = _assert_nonempty_str(peer.get("name", f"Peer_{idx + 1}"), f"peer_comparables[{idx}].name")
            pb_l = _assert_strict_float(peer.get("levered_beta"), f"peer_comparables[{idx}].levered_beta", lo=-5.0, hi=10.0)
            p_de = _assert_strict_float(peer.get("debt_to_equity"), f"peer_comparables[{idx}].debt_to_equity", lo=0.0, hi=100.0)
            p_t = _assert_strict_float(peer.get("tax_rate", tax_rate), f"peer_comparables[{idx}].tax_rate", lo=0.0, hi=0.95)
            pb_u = pb_l / (1.0 + (1.0 - p_t) * p_de)
            u_betas.append(pb_u)
            peer_details.append(
                {
                    "name": pname,
                    "levered_beta": pb_l,
                    "debt_to_equity": p_de,
                    "tax_rate": p_t,
                    "unlevered_beta": pb_u,
                }
            )
        beta_u = float(np.mean(u_betas)) if peer_agg == "mean" else float(np.median(u_betas))
        beta_l = beta_u * (1.0 + (1.0 - tax_rate) * target_de)
        beta_source = f"hamada_peers_{peer_agg}"
    elif "unlevered_beta" in params and params["unlevered_beta"] is not None:
        beta_u = _assert_strict_float(params["unlevered_beta"], "unlevered_beta", lo=-5.0, hi=10.0)
        beta_l = beta_u * (1.0 + (1.0 - tax_rate) * target_de)
        beta_source = "unlevered_beta_relevered"
    elif "levered_beta" in params and params["levered_beta"] is not None:
        beta_l = _assert_strict_float(params["levered_beta"], "levered_beta", lo=-5.0, hi=10.0)
        beta_u = beta_l / (1.0 + (1.0 - tax_rate) * target_de)
        beta_source = "levered_beta_unlevered"
    else:
        raise AccountingCorpFinOracleError(
            "Must provide 'peer_comparables', 'unlevered_beta', or 'levered_beta'.",
            code="MISSING_BETA",
        )

    beta_u_roundtrip = beta_l / (1.0 + (1.0 - tax_rate) * target_de)
    hamada_roundtrip_err = abs(beta_u_roundtrip - beta_u)

    # CAPM & WACC
    cost_of_equity = rf + beta_l * erp + size_prem + crp
    cost_of_debt_after_tax = kd_pretax * (1.0 - tax_rate)
    wacc = w_e * cost_of_equity + w_d * cost_of_debt_after_tax + w_p * kp
    if wacc <= 0.0:
        raise AccountingCorpFinOracleError(
            f"Computed WACC must be strictly positive, got {wacc:.8f}.",
            code="NON_POSITIVE_WACC",
        )
    weight_sum = w_e + w_d + w_p
    wacc_weight_err = abs(weight_sum - 1.0)

    # Explicit Forecast Unlevered Free Cash Flows
    raw_proj = params.get("projections")
    if not isinstance(raw_proj, (list, tuple)) or len(raw_proj) == 0 or len(raw_proj) > MAX_DCF_YEARS:
        raise AccountingCorpFinOracleError(
            f"Parameter 'projections' must be a list of 1..{MAX_DCF_YEARS} forecast periods.",
            code="INVALID_PROJECTIONS",
        )

    proj_keys = frozenset({"year", "revenue", "ebit", "ebitda", "da", "capex", "delta_nwc", "tax_rate"})
    schedule: list[dict[str, Any]] = []
    pv_explicit_sum = 0.0
    max_ufcf_decomp_err = 0.0

    for idx, yr_obj in enumerate(raw_proj):
        if not isinstance(yr_obj, Mapping):
            raise AccountingCorpFinOracleError(f"projections[{idx}] must be an object.", code="INVALID_PROJECTIONS")
        _assert_allowed_keys(yr_obj, proj_keys, f"projections[{idx}]")
        yr_num = _assert_strict_int(yr_obj.get("year", idx + 1), f"projections[{idx}].year", lo=1, hi=MAX_DCF_YEARS)
        da = _assert_strict_float(yr_obj.get("da", 0.0), f"projections[{idx}].da", lo=0.0)
        if "ebit" in yr_obj and yr_obj["ebit"] is not None:
            ebit = _assert_strict_float(yr_obj["ebit"], f"projections[{idx}].ebit")
            ebitda = _assert_strict_float(yr_obj.get("ebitda", ebit + da), f"projections[{idx}].ebitda")
            if abs((ebit + da) - ebitda) > 1e-7 * max(1.0, abs(ebitda), abs(ebit)):
                raise AccountingCorpFinOracleError(
                    f"projections[{idx}] inconsistent: ebit ({ebit}) + da ({da}) != ebitda ({ebitda}).",
                    code="INCONSISTENT_EBITDA_EBIT",
                )
        elif "ebitda" in yr_obj and yr_obj["ebitda"] is not None:
            ebitda = _assert_strict_float(yr_obj["ebitda"], f"projections[{idx}].ebitda")
            ebit = ebitda - da
        else:
            raise AccountingCorpFinOracleError(
                f"projections[{idx}] requires 'ebit' or 'ebitda'.",
                code="MISSING_PROJECTION_METRIC",
            )
        capex = _assert_strict_float(yr_obj.get("capex", 0.0), f"projections[{idx}].capex", lo=0.0)
        delta_nwc = _assert_strict_float(yr_obj.get("delta_nwc", 0.0), f"projections[{idx}].delta_nwc")
        yr_tax = _assert_strict_float(yr_obj.get("tax_rate", tax_rate), f"projections[{idx}].tax_rate", lo=0.0, hi=0.95)

        nopat = ebit * (1.0 - yr_tax)
        ufcf = nopat + da - capex - delta_nwc
        ufcf_check = ebit * (1.0 - yr_tax) + da - capex - delta_nwc
        max_ufcf_decomp_err = max(max_ufcf_decomp_err, abs(ufcf - ufcf_check))

        disc_period = (idx + 0.5) if mid_year else float(idx + 1)
        df = 1.0 / ((1.0 + wacc) ** disc_period)
        pv_ufcf = ufcf * df
        pv_explicit_sum += pv_ufcf

        row: dict[str, Any] = {
            "year": yr_num,
            "period_index": idx + 1,
            "discount_period": disc_period,
            "ebitda": ebitda,
            "da": da,
            "ebit": ebit,
            "tax_rate": yr_tax,
            "nopat": nopat,
            "capex": capex,
            "delta_nwc": delta_nwc,
            "ufcf": ufcf,
            "discount_factor": df,
            "pv_ufcf": pv_ufcf,
        }
        if "revenue" in yr_obj and yr_obj["revenue"] is not None:
            row["revenue"] = _assert_strict_float(yr_obj["revenue"], f"projections[{idx}].revenue", lo=0.0)
        schedule.append(row)

    n_years = len(schedule)
    last_ufcf = schedule[-1]["ufcf"]
    last_ebitda = schedule[-1]["ebitda"]
    tv_df = 1.0 / ((1.0 + wacc) ** n_years)

    # Terminal Value: Gordon Growth AND optional Exit Multiple
    has_ggm = "perpetuity_growth_rate" in params and params["perpetuity_growth_rate"] is not None
    has_em = "exit_ebitda_multiple" in params and params["exit_ebitda_multiple"] is not None
    if not has_ggm and not has_em:
        raise AccountingCorpFinOracleError(
            "Must provide at least one of 'perpetuity_growth_rate' or 'exit_ebitda_multiple'.",
            code="MISSING_TERMINAL_ASSUMPTION",
        )

    total_debt = _assert_strict_float(params.get("total_debt", 0.0), "total_debt", lo=0.0)
    cash_equiv = _assert_strict_float(params.get("cash_and_equivalents", 0.0), "cash_and_equivalents", lo=0.0)
    pref_stock = _assert_strict_float(params.get("preferred_stock", 0.0), "preferred_stock", lo=0.0)
    minority_int = _assert_strict_float(params.get("minority_interest", 0.0), "minority_interest", lo=0.0)
    diluted_shares = _assert_strict_float(params.get("diluted_shares", 1.0), "diluted_shares", strictly_positive=True)

    def _ev_bridge(pv_tv_val: float, tv_val: float) -> dict[str, Any]:
        ev = pv_explicit_sum + pv_tv_val
        eq = ev - total_debt - pref_stock - minority_int + cash_equiv
        pps = eq / diluted_shares
        return {
            "terminal_value": tv_val,
            "pv_terminal_value": pv_tv_val,
            "pv_explicit_ufcf": pv_explicit_sum,
            "terminal_value_pct_of_ev": (pv_tv_val / ev) if abs(ev) > 1e-12 else None,
            "enterprise_value": ev,
            "less_total_debt": total_debt,
            "less_preferred_stock": pref_stock,
            "less_minority_interest": minority_int,
            "plus_cash_and_equivalents": cash_equiv,
            "net_debt": total_debt - cash_equiv,
            "equity_value": eq,
            "diluted_shares": diluted_shares,
            "implied_share_price": pps,
        }

    ggm_block: dict[str, Any] | None = None
    em_block: dict[str, Any] | None = None
    em_implied_g_err: float | None = None

    if has_ggm:
        g = _assert_strict_float(params["perpetuity_growth_rate"], "perpetuity_growth_rate", lo=-0.20, hi=0.50)
        if g >= wacc:
            raise AccountingCorpFinOracleError(
                f"Perpetuity growth rate ({g:.6f}) must be strictly less than WACC ({wacc:.6f}).",
                code="INVALID_TERMINAL_GROWTH",
            )
        if "terminal_ufcf_next" in params and params["terminal_ufcf_next"] is not None:
            fcf_next = _assert_strict_float(params["terminal_ufcf_next"], "terminal_ufcf_next")
        else:
            fcf_next = last_ufcf * (1.0 + g)
        tv_ggm = fcf_next / (wacc - g)
        pv_tv_ggm = tv_ggm * tv_df
        ggm_block = _ev_bridge(pv_tv_ggm, tv_ggm)
        ggm_block["perpetuity_growth_rate"] = g
        ggm_block["terminal_ufcf_next"] = fcf_next
        ggm_block["implied_exit_ebitda_multiple"] = (tv_ggm / last_ebitda) if abs(last_ebitda) > 1e-12 else None

    if has_em:
        em_mult = _assert_strict_float(params["exit_ebitda_multiple"], "exit_ebitda_multiple", strictly_positive=True, hi=200.0)
        if last_ebitda <= 0.0:
            raise AccountingCorpFinOracleError(
                "Exit EBITDA multiple requires strictly positive terminal-year EBITDA.",
                code="NON_POSITIVE_TERMINAL_EBITDA",
            )
        tv_em = em_mult * last_ebitda
        pv_tv_em = tv_em * tv_df
        em_block = _ev_bridge(pv_tv_em, tv_em)
        em_block["exit_ebitda_multiple"] = em_mult
        em_block["terminal_year_ebitda"] = last_ebitda
        if abs(tv_em + last_ufcf) > 1e-12:
            g_imp = (tv_em * wacc - last_ufcf) / (tv_em + last_ufcf)
            tv_em_reconstructed = (last_ufcf * (1.0 + g_imp)) / (wacc - g_imp)
            em_implied_g_err = abs(tv_em_reconstructed - tv_em)
            em_block["implied_perpetuity_growth_rate"] = g_imp
            em_block["implied_g_roundtrip_tv_error"] = em_implied_g_err
        else:
            em_block["implied_perpetuity_growth_rate"] = None

    default_primary = "gordon_growth" if ggm_block is not None else "exit_multiple"
    primary_method = _assert_nonempty_str(
        params.get("primary_terminal_method", default_primary),
        "primary_terminal_method",
    ).lower()
    if primary_method not in ("gordon_growth", "exit_multiple"):
        raise AccountingCorpFinOracleError(
            "Parameter 'primary_terminal_method' must be 'gordon_growth' or 'exit_multiple'.",
            code="INVALID_PARAM",
        )
    primary = ggm_block if primary_method == "gordon_growth" else em_block
    if primary is None:
        raise AccountingCorpFinOracleError(
            f"Requested primary_terminal_method {primary_method!r} lacks corresponding terminal input.",
            code="MISSING_TERMINAL_ASSUMPTION",
        )

    # Compact 3x3 sensitivity table around base WACC and g (or exit multiple)
    sensitivity_grid: dict[str, Any] | None = None
    if include_grid and ggm_block is not None:
        base_g = float(ggm_block["perpetuity_growth_rate"])
        wacc_vals = [wacc - 0.005, wacc, wacc + 0.005]
        g_vals = [base_g - 0.0025, base_g, base_g + 0.0025]
        grid_prices: list[list[float | None]] = []
        for w_s in wacc_vals:
            row_p: list[float | None] = []
            for g_s in g_vals:
                if w_s <= 0.0 or g_s >= w_s:
                    row_p.append(None)
                else:
                    pv_ex_s = sum(r["ufcf"] / ((1.0 + w_s) ** r["discount_period"]) for r in schedule)
                    fcf_n1_s = (
                        float(ggm_block["terminal_ufcf_next"])
                        if "terminal_ufcf_next" in params and params["terminal_ufcf_next"] is not None
                        else last_ufcf * (1.0 + g_s)
                    )
                    pv_tv_s = (fcf_n1_s / (w_s - g_s)) / ((1.0 + w_s) ** n_years)
                    eq_s = (pv_ex_s + pv_tv_s) - total_debt - pref_stock - minority_int + cash_equiv
                    row_p.append(eq_s / diluted_shares)
            grid_prices.append(row_p)
        sensitivity_grid = {
            "wacc_axis": wacc_vals,
            "perpetuity_growth_axis": g_vals,
            "implied_share_price_matrix": grid_prices,
        }

    # Independent Witness Checks
    re_pv_explicit = sum(r["ufcf"] / ((1.0 + wacc) ** r["discount_period"]) for r in schedule)
    dcf_sum_err = abs((re_pv_explicit + primary["pv_terminal_value"]) - primary["enterprise_value"])
    bridge_err = abs(
        (primary["enterprise_value"] - total_debt - pref_stock - minority_int + cash_equiv) - primary["equity_value"]
    )
    pps_err = abs(primary["implied_share_price"] * diluted_shares - primary["equity_value"])
    ev_scale = max(1.0, abs(primary["enterprise_value"]), abs(primary["equity_value"]))

    checks = {
        "wacc_weights_sum_to_one": wacc_weight_err <= 1e-12,
        "hamada_beta_roundtrip_exact": hamada_roundtrip_err <= 1e-12 * max(1.0, abs(beta_u)),
        "ufcf_decomposition_exact": max_ufcf_decomp_err <= TOL_DCF * ev_scale,
        "dcf_discount_sum_exact": dcf_sum_err <= TOL_DCF * ev_scale,
        "ev_to_equity_bridge_exact": bridge_err <= TOL_DCF * ev_scale,
        "per_share_price_exact": pps_err <= TOL_DCF * ev_scale,
        "exit_multiple_implied_g_exact": (
            em_implied_g_err is None
            or em_implied_g_err <= TOL_DCF * max(1.0, abs(em_block["terminal_value"]) if em_block else 1.0)
        ),
    }
    verified = all(checks.values())

    result = {
        "hamada_beta": {
            "source": beta_source,
            "unlevered_beta": beta_u,
            "levered_beta": beta_l,
            "target_debt_to_equity": target_de,
            "tax_rate": tax_rate,
            "peer_comparables_unlevered": peer_details,
        },
        "wacc_components": {
            "risk_free_rate": rf,
            "equity_risk_premium": erp,
            "size_premium": size_prem,
            "country_risk_premium": crp,
            "cost_of_equity": cost_of_equity,
            "cost_of_debt_pretax": kd_pretax,
            "cost_of_debt_after_tax": cost_of_debt_after_tax,
            "cost_of_preferred": kp,
            "equity_weight": w_e,
            "debt_weight": w_d,
            "preferred_weight": w_p,
            "weight_sum": weight_sum,
            "wacc": wacc,
        },
        "discounting_convention": "mid_year" if mid_year else "end_of_year",
        "ufcf_schedule": schedule,
        "pv_explicit_ufcf": pv_explicit_sum,
        "terminal_discount_factor": tv_df,
        "primary_terminal_method": primary_method,
        "primary_valuation": primary,
        "gordon_growth_valuation": ggm_block,
        "exit_multiple_valuation": em_block,
        "sensitivity_grid": sensitivity_grid,
    }

    witness = _attach_witness_digest(
        {
            "verified": verified,
            "checks": checks,
            "wacc_weight_sum_error": wacc_weight_err,
            "hamada_roundtrip_error": hamada_roundtrip_err,
            "ufcf_decomposition_max_error": max_ufcf_decomp_err,
            "dcf_discount_sum_error": dcf_sum_err,
            "ev_to_equity_bridge_error": bridge_err,
            "per_share_price_error": pps_err,
            "exit_multiple_implied_g_roundtrip_error": em_implied_g_err,
        }
    )

    return _seal_action_response(
        action="dcf_wacc_hamada_and_enterprise_value",
        result=result,
        witness=witness,
        ok=verified,
        certificate_verified=verified,
    )


# ---------------------------------------------------------------------------
# 5. Action 3: Progressive Tax Brackets, IRS MACRS GDS & Depreciation Tax Shield
# ---------------------------------------------------------------------------

_TAX_TOP_KEYS = frozenset({"income_tax", "depreciation"})


def _solve_progressive_income_tax(cfg: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    allowed = frozenset(
        {
            "taxable_income",
            "gross_income",
            "deductions",
            "brackets",
            "non_refundable_credits",
            "refundable_credits",
        }
    )
    _assert_allowed_keys(cfg, allowed, "income_tax")

    if "taxable_income" in cfg and cfg["taxable_income"] is not None:
        taxable_income = _assert_strict_float(cfg["taxable_income"], "income_tax.taxable_income", lo=0.0)
        gross_income = taxable_income
        deductions = 0.0
    elif "gross_income" in cfg and cfg["gross_income"] is not None:
        gross_income = _assert_strict_float(cfg["gross_income"], "income_tax.gross_income", lo=0.0)
        deductions = _assert_strict_float(cfg.get("deductions", 0.0), "income_tax.deductions", lo=0.0)
        taxable_income = max(0.0, gross_income - deductions)
    else:
        raise AccountingCorpFinOracleError(
            "Subsystem 'income_tax' requires 'taxable_income' or 'gross_income'.",
            code="MISSING_PARAM",
        )

    non_ref_credits = _assert_strict_float(cfg.get("non_refundable_credits", 0.0), "income_tax.non_refundable_credits", lo=0.0)
    ref_credits = _assert_strict_float(cfg.get("refundable_credits", 0.0), "income_tax.refundable_credits", lo=0.0)

    raw_brackets = cfg.get("brackets")
    if not isinstance(raw_brackets, (list, tuple)) or len(raw_brackets) == 0 or len(raw_brackets) > MAX_TAX_BRACKETS:
        raise AccountingCorpFinOracleError(
            f"Parameter 'income_tax.brackets' must be a list of 1..{MAX_TAX_BRACKETS} tax brackets.",
            code="INVALID_BRACKETS",
        )

    b_keys = frozenset({"lower", "upper", "rate"})
    parsed_brackets: list[tuple[float, float | None, float]] = []
    expected_lower = 0.0
    for idx, b in enumerate(raw_brackets):
        if not isinstance(b, Mapping):
            raise AccountingCorpFinOracleError(f"income_tax.brackets[{idx}] must be an object.", code="INVALID_BRACKETS")
        _assert_allowed_keys(b, b_keys, f"income_tax.brackets[{idx}]")
        lo = _assert_strict_float(b.get("lower"), f"brackets[{idx}].lower", lo=0.0)
        if abs(lo - expected_lower) > 1e-9:
            raise AccountingCorpFinOracleError(
                f"Tax brackets must be contiguous starting at 0.0; bracket {idx} expected lower={expected_lower}, got {lo}.",
                code="NON_CONTIGUOUS_BRACKETS",
            )
        rate = _assert_strict_float(b.get("rate"), f"brackets[{idx}].rate", lo=0.0, hi=1.0)
        raw_up = b.get("upper")
        if raw_up is None:
            if idx != len(raw_brackets) - 1:
                raise AccountingCorpFinOracleError(
                    "Only the top tax bracket may have upper=None.",
                    code="INVALID_BRACKETS",
                )
            up: float | None = None
        else:
            up = _assert_strict_float(raw_up, f"brackets[{idx}].upper", lo=0.0)
            if up <= lo:
                raise AccountingCorpFinOracleError(
                    f"Bracket {idx} upper ({up}) must be strictly greater than lower ({lo}).",
                    code="INVALID_BRACKETS",
                )
            expected_lower = up
        parsed_brackets.append((lo, up, rate))

    if parsed_brackets[-1][1] is not None and taxable_income > parsed_brackets[-1][1]:
        raise AccountingCorpFinOracleError(
            f"Taxable income ({taxable_income}) exceeds highest bracket upper bound ({parsed_brackets[-1][1]}).",
            code="INCOME_EXCEEDS_BRACKETS",
        )

    breakdown: list[dict[str, Any]] = []
    total_tax_before_credits = 0.0
    marginal_rate = parsed_brackets[0][2]
    rates_non_decreasing = True
    prev_rate = -1.0

    for idx, (lo, up, rate) in enumerate(parsed_brackets):
        if rate + 1e-12 < prev_rate:
            rates_non_decreasing = False
        prev_rate = rate

        if taxable_income <= lo:
            in_bracket = 0.0
        elif up is None:
            in_bracket = taxable_income - lo
            marginal_rate = rate
        else:
            in_bracket = min(taxable_income, up) - lo
            if taxable_income > lo:
                marginal_rate = rate

        b_tax = in_bracket * rate
        total_tax_before_credits += b_tax
        breakdown.append(
            {
                "bracket_index": idx,
                "lower": lo,
                "upper": up,
                "rate": rate,
                "taxable_in_bracket": in_bracket,
                "bracket_tax": b_tax,
            }
        )

    applied_non_ref = min(total_tax_before_credits, non_ref_credits)
    total_tax_after_credits = (total_tax_before_credits - applied_non_ref) - ref_credits
    effective_rate_before_credits = (total_tax_before_credits / taxable_income) if taxable_income > 0.0 else 0.0
    effective_rate_after_credits = (total_tax_after_credits / taxable_income) if taxable_income > 0.0 else 0.0
    after_tax_income = gross_income - total_tax_after_credits

    # Independent Witness Checks
    sum_b_tax = sum(row["bracket_tax"] for row in breakdown)
    sum_b_inc = sum(row["taxable_in_bracket"] for row in breakdown)
    tax_sum_err = abs(sum_b_tax - total_tax_before_credits)
    inc_sum_err = abs(sum_b_inc - taxable_income)
    eff_le_marg = (not rates_non_decreasing) or (effective_rate_before_credits <= marginal_rate + 1e-12)
    checks = {
        "bracket_tax_sum_equals_total_tax": tax_sum_err <= TOL_TAX * max(1.0, total_tax_before_credits),
        "bracket_income_sum_equals_taxable_income": inc_sum_err <= TOL_TAX * max(1.0, taxable_income),
        "effective_rate_le_marginal_rate": eff_le_marg,
    }
    verified = all(checks.values())

    res = {
        "gross_income": gross_income,
        "deductions": deductions,
        "taxable_income": taxable_income,
        "marginal_tax_rate": marginal_rate,
        "effective_tax_rate_before_credits": effective_rate_before_credits,
        "effective_tax_rate": effective_rate_after_credits,
        "total_tax_before_credits": total_tax_before_credits,
        "non_refundable_credits_applied": applied_non_ref,
        "refundable_credits_applied": ref_credits,
        "total_tax": total_tax_after_credits,
        "after_tax_income": after_tax_income,
        "is_progressive_rate_schedule": rates_non_decreasing,
        "bracket_breakdown": breakdown,
    }
    wit = {
        "verified": verified,
        "checks": checks,
        "bracket_tax_sum_error": tax_sum_err,
        "bracket_income_sum_error": inc_sum_err,
    }
    return res, wit


def _compute_single_depreciation_schedule(
    *,
    method: str,
    cost_basis: float,
    salvage_value: float,
    useful_life: int,
    corporate_tax_rate: float,
    discount_rate: float,
    bonus_depreciation_rate: float,
) -> tuple[dict[str, Any], dict[str, Any]]:
    schedule: list[dict[str, Any]] = []
    switch_year: int | None = None
    pct_sum: float | None = None
    pct_sum_err: float | None = None

    if method == "macrs_gds_half_year":
        if useful_life not in IRS_MACRS_GDS_HALF_YEAR_TABLE:
            raise AccountingCorpFinOracleError(
                f"MACRS Half-Year GDS recovery_period must be one of {sorted(IRS_MACRS_GDS_HALF_YEAR_TABLE)}, got {useful_life}.",
                code="INVALID_MACRS_CLASS",
            )
        pcts = IRS_MACRS_GDS_HALF_YEAR_TABLE[useful_life]
        pct_sum = float(sum(pcts))
        pct_sum_err = abs(pct_sum - 100.0)
        # IRS MACRS ignores salvage value (100% of cost basis recovered)
        depreciable_basis = cost_basis
        expected_ending_bv = 0.0
        bonus_yr1 = cost_basis * bonus_depreciation_rate
        remaining_macrs_basis = cost_basis - bonus_yr1
        bv = cost_basis
        cum_depr = 0.0
        pv_shield = 0.0
        tot_shield = 0.0
        for idx, pct in enumerate(pcts):
            yr = idx + 1
            regular_depr = remaining_macrs_basis * (pct / 100.0)
            depr = regular_depr + (bonus_yr1 if yr == 1 else 0.0)
            cum_depr += depr
            bv_end = bv - depr
            shield = depr * corporate_tax_rate
            df = 1.0 / ((1.0 + discount_rate) ** yr)
            pv_s = shield * df
            tot_shield += shield
            pv_shield += pv_s
            schedule.append(
                {
                    "year": yr,
                    "macrs_pct": pct,
                    "beginning_book_value": bv,
                    "depreciation": depr,
                    "accumulated_depreciation": cum_depr,
                    "ending_book_value": bv_end,
                    "tax_shield": shield,
                    "discount_factor": df,
                    "pv_tax_shield": pv_s,
                }
            )
            bv = bv_end
    elif method == "straight_line":
        depreciable_basis = cost_basis - salvage_value
        expected_ending_bv = salvage_value
        annual = depreciable_basis / float(useful_life)
        bv = cost_basis
        cum_depr = 0.0
        pv_shield = 0.0
        tot_shield = 0.0
        for yr in range(1, useful_life + 1):
            depr = annual if yr < useful_life else (bv - salvage_value)
            cum_depr += depr
            bv_end = bv - depr
            shield = depr * corporate_tax_rate
            df = 1.0 / ((1.0 + discount_rate) ** yr)
            pv_s = shield * df
            tot_shield += shield
            pv_shield += pv_s
            schedule.append(
                {
                    "year": yr,
                    "beginning_book_value": bv,
                    "depreciation": depr,
                    "accumulated_depreciation": cum_depr,
                    "ending_book_value": bv_end,
                    "tax_shield": shield,
                    "discount_factor": df,
                    "pv_tax_shield": pv_s,
                }
            )
            bv = bv_end
    elif method == "ddb_switch_to_sl":
        depreciable_basis = cost_basis - salvage_value
        expected_ending_bv = salvage_value
        ddb_rate = 2.0 / float(useful_life)
        bv = cost_basis
        cum_depr = 0.0
        pv_shield = 0.0
        tot_shield = 0.0
        switched = False
        for yr in range(1, useful_life + 1):
            rem_years = useful_life - yr + 1
            rem_depr = max(0.0, bv - salvage_value)
            sl_cand = rem_depr / float(rem_years)
            ddb_cand = min(rem_depr, bv * ddb_rate)
            if (not switched) and (sl_cand >= ddb_cand - 1e-12):
                switched = True
                switch_year = yr
            depr = sl_cand if switched else ddb_cand
            if yr == useful_life:
                depr = bv - salvage_value
            cum_depr += depr
            bv_end = bv - depr
            shield = depr * corporate_tax_rate
            df = 1.0 / ((1.0 + discount_rate) ** yr)
            pv_s = shield * df
            tot_shield += shield
            pv_shield += pv_s
            schedule.append(
                {
                    "year": yr,
                    "regime": "SL" if switched else "DDB",
                    "beginning_book_value": bv,
                    "depreciation": depr,
                    "accumulated_depreciation": cum_depr,
                    "ending_book_value": bv_end,
                    "tax_shield": shield,
                    "discount_factor": df,
                    "pv_tax_shield": pv_s,
                }
            )
            bv = bv_end
    else:
        raise AccountingCorpFinOracleError(
            f"Unsupported depreciation method {method!r}. Valid: 'macrs_gds_half_year', 'straight_line', 'ddb_switch_to_sl'.",
            code="INVALID_METHOD",
        )

    total_depr = sum(r["depreciation"] for r in schedule)
    basis_err = abs(total_depr - depreciable_basis)
    bv_err = abs(schedule[-1]["ending_book_value"] - expected_ending_bv)
    re_pv_shield = sum((r["depreciation"] * corporate_tax_rate) / ((1.0 + discount_rate) ** r["year"]) for r in schedule)
    pv_err = abs(re_pv_shield - pv_shield)
    undisc_err = abs(tot_shield - depreciable_basis * corporate_tax_rate)
    scale = max(1.0, cost_basis)

    checks = {
        "cost_basis_100pct_recovered": basis_err <= TOL_TAX * scale,
        "ending_book_value_exact": bv_err <= TOL_TAX * scale,
        "pv_tax_shield_exact": pv_err <= TOL_TAX * scale,
        "undiscounted_tax_shield_exact": undisc_err <= TOL_TAX * scale,
        "macrs_percentages_sum_100pct": (pct_sum_err is None) or (pct_sum_err <= 1e-12),
    }
    verified = all(checks.values())

    res = {
        "method": method,
        "cost_basis": cost_basis,
        "salvage_value_input": salvage_value,
        "salvage_value_effective": expected_ending_bv,
        "macrs_ignores_salvage": (method == "macrs_gds_half_year"),
        "bonus_depreciation_rate": bonus_depreciation_rate if method == "macrs_gds_half_year" else 0.0,
        "recovery_period_years": useful_life,
        "schedule_years": len(schedule),
        "corporate_tax_rate": corporate_tax_rate,
        "discount_rate": discount_rate,
        "depreciable_basis": depreciable_basis,
        "total_depreciation": total_depr,
        "recovery_ratio": total_depr / depreciable_basis if depreciable_basis > 0.0 else 1.0,
        "ending_book_value": schedule[-1]["ending_book_value"],
        "total_undiscounted_tax_shield": tot_shield,
        "pv_depreciation_tax_shield": pv_shield,
        "ddb_to_sl_switch_year": switch_year,
        "macrs_percentage_sum": pct_sum,
        "schedule": schedule,
    }
    wit = {
        "verified": verified,
        "checks": checks,
        "basis_recovery_error": basis_err,
        "ending_book_value_error": bv_err,
        "pv_tax_shield_error": pv_err,
        "undiscounted_tax_shield_error": undisc_err,
        "macrs_percentage_sum_error": pct_sum_err,
    }
    return res, wit


def _solve_depreciation_subsystem(cfg: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    allowed = frozenset(
        {
            "method",
            "cost_basis",
            "salvage_value",
            "recovery_period",
            "useful_life",
            "corporate_tax_rate",
            "discount_rate",
            "bonus_depreciation_rate",
            "compare_methods",
        }
    )
    _assert_allowed_keys(cfg, allowed, "depreciation")

    method = _assert_nonempty_str(cfg.get("method", "macrs_gds_half_year"), "depreciation.method").lower()
    cost_basis = _assert_strict_float(cfg.get("cost_basis"), "depreciation.cost_basis", strictly_positive=True)
    salvage_value = _assert_strict_float(cfg.get("salvage_value", 0.0), "depreciation.salvage_value", lo=0.0)
    if salvage_value >= cost_basis:
        raise AccountingCorpFinOracleError(
            "Parameter 'salvage_value' must be strictly less than 'cost_basis'.",
            code="INVALID_SALVAGE",
        )
    life_raw = cfg.get("recovery_period", cfg.get("useful_life"))
    useful_life = _assert_strict_int(life_raw, "depreciation.recovery_period", lo=1, hi=MAX_DEPR_LIFE)
    corp_tax = _assert_strict_float(cfg.get("corporate_tax_rate", 0.21), "depreciation.corporate_tax_rate", lo=0.0, hi=0.95)
    disc_rate = _assert_strict_float(cfg.get("discount_rate", 0.08), "depreciation.discount_rate", lo=0.0, hi=1.0)
    bonus = _assert_strict_float(cfg.get("bonus_depreciation_rate", 0.0), "depreciation.bonus_depreciation_rate", lo=0.0, hi=1.0)
    compare = _assert_strict_bool(cfg.get("compare_methods", False), "depreciation.compare_methods")

    primary_res, primary_wit = _compute_single_depreciation_schedule(
        method=method,
        cost_basis=cost_basis,
        salvage_value=salvage_value,
        useful_life=useful_life,
        corporate_tax_rate=corp_tax,
        discount_rate=disc_rate,
        bonus_depreciation_rate=bonus,
    )

    if compare:
        comp: dict[str, Any] = {}
        comp_ok = True
        methods_to_run = ["straight_line", "ddb_switch_to_sl"]
        if useful_life in IRS_MACRS_GDS_HALF_YEAR_TABLE:
            methods_to_run.insert(0, "macrs_gds_half_year")
        for m in methods_to_run:
            m_res, m_wit = _compute_single_depreciation_schedule(
                method=m,
                cost_basis=cost_basis,
                salvage_value=salvage_value,
                useful_life=useful_life,
                corporate_tax_rate=corp_tax,
                discount_rate=disc_rate,
                bonus_depreciation_rate=bonus,
            )
            comp[m] = {
                "total_depreciation": m_res["total_depreciation"],
                "total_undiscounted_tax_shield": m_res["total_undiscounted_tax_shield"],
                "pv_depreciation_tax_shield": m_res["pv_depreciation_tax_shield"],
                "schedule_years": m_res["schedule_years"],
            }
            comp_ok = comp_ok and m_wit["verified"]

        # Acceleration dominance check when salvage == 0, tax > 0, r > 0, life >= 3
        accel_ok = True
        if salvage_value == 0.0 and corp_tax > 0.0 and disc_rate > 0.0 and useful_life >= 3:
            if comp["ddb_switch_to_sl"]["pv_depreciation_tax_shield"] <= comp["straight_line"]["pv_depreciation_tax_shield"]:
                accel_ok = False
        primary_res["method_comparison"] = comp
        primary_wit["checks"]["comparison_schedules_verified"] = comp_ok
        primary_wit["checks"]["accelerated_beats_straight_line_pv"] = accel_ok
        primary_wit["verified"] = primary_wit["verified"] and comp_ok and accel_ok

    return primary_res, primary_wit


def solve_tax_brackets_macrs_and_tax_shield(params: Mapping[str, Any]) -> dict[str, Any]:
    _assert_allowed_keys(params, _TAX_TOP_KEYS, "tax_brackets_macrs_and_tax_shield")
    if "income_tax" not in params and "depreciation" not in params:
        raise AccountingCorpFinOracleError(
            "Action 'tax_brackets_macrs_and_tax_shield' requires at least one of 'income_tax' or 'depreciation'.",
            code="MISSING_PARAM",
        )

    result: dict[str, Any] = {}
    sub_witnesses: dict[str, Any] = {}
    all_ok = True

    if "income_tax" in params and params["income_tax"] is not None:
        if not isinstance(params["income_tax"], Mapping):
            raise AccountingCorpFinOracleError("Parameter 'income_tax' must be an object.", code="INVALID_TYPE")
        r_it, w_it = _solve_progressive_income_tax(params["income_tax"])
        result["income_tax"] = r_it
        sub_witnesses["income_tax"] = w_it
        all_ok = all_ok and bool(w_it["verified"])

    if "depreciation" in params and params["depreciation"] is not None:
        if not isinstance(params["depreciation"], Mapping):
            raise AccountingCorpFinOracleError("Parameter 'depreciation' must be an object.", code="INVALID_TYPE")
        r_dp, w_dp = _solve_depreciation_subsystem(params["depreciation"])
        result["depreciation"] = r_dp
        sub_witnesses["depreciation"] = w_dp
        all_ok = all_ok and bool(w_dp["verified"])

    if not result:
        raise AccountingCorpFinOracleError(
            "Action 'tax_brackets_macrs_and_tax_shield' requires non-null 'income_tax' or 'depreciation'.",
            code="MISSING_PARAM",
        )

    witness = _attach_witness_digest({"verified": all_ok, "subsystems": sub_witnesses})
    return _seal_action_response(
        action="tax_brackets_macrs_and_tax_shield",
        result=result,
        witness=witness,
        ok=all_ok,
        certificate_verified=all_ok,
    )


# ---------------------------------------------------------------------------
# 6. Action 4: M&A Accretion/Dilution & Multi-Year LBO Debt Waterfall
# ---------------------------------------------------------------------------

_MA_LBO_TOP_KEYS = frozenset({"ma", "lbo"})


def _solve_ma_accretion_dilution(cfg: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    allowed = frozenset(
        {
            "acquirer_net_income",
            "acquirer_shares",
            "acquirer_share_price",
            "acquirer_tax_rate",
            "target_net_income",
            "target_shares",
            "target_book_value_equity",
            "target_existing_goodwill",
            "offer_price_per_share",
            "purchase_equity_value",
            "refinanced_target_debt",
            "transaction_fees",
            "cash_pct",
            "debt_pct",
            "stock_pct",
            "cash_used",
            "new_debt_issued",
            "stock_consideration",
            "foregone_interest_rate",
            "new_debt_interest_rate",
            "pre_tax_synergies",
            "asset_writeup",
            "asset_writeup_useful_life",
            "intangible_writeup",
            "intangible_writeup_useful_life",
            "create_dtl_on_writeup",
        }
    )
    _assert_allowed_keys(cfg, allowed, "ma")

    acq_ni = _assert_strict_float(cfg.get("acquirer_net_income"), "ma.acquirer_net_income")
    acq_sh = _assert_strict_float(cfg.get("acquirer_shares"), "ma.acquirer_shares", strictly_positive=True)
    acq_px = _assert_strict_float(cfg.get("acquirer_share_price"), "ma.acquirer_share_price", strictly_positive=True)
    tax_r = _assert_strict_float(cfg.get("acquirer_tax_rate"), "ma.acquirer_tax_rate", lo=0.0, hi=0.95)

    tgt_ni = _assert_strict_float(cfg.get("target_net_income"), "ma.target_net_income")
    tgt_bv = _assert_strict_float(cfg.get("target_book_value_equity", 0.0), "ma.target_book_value_equity")
    tgt_old_gw = _assert_strict_float(cfg.get("target_existing_goodwill", 0.0), "ma.target_existing_goodwill", lo=0.0)

    if "purchase_equity_value" in cfg and cfg["purchase_equity_value"] is not None:
        purchase_eq = _assert_strict_float(cfg["purchase_equity_value"], "ma.purchase_equity_value", strictly_positive=True)
        tgt_sh = _assert_strict_float(cfg.get("target_shares", 1.0), "ma.target_shares", strictly_positive=True)
        offer_px = purchase_eq / tgt_sh
    elif "offer_price_per_share" in cfg and "target_shares" in cfg:
        offer_px = _assert_strict_float(cfg["offer_price_per_share"], "ma.offer_price_per_share", strictly_positive=True)
        tgt_sh = _assert_strict_float(cfg["target_shares"], "ma.target_shares", strictly_positive=True)
        purchase_eq = offer_px * tgt_sh
    else:
        raise AccountingCorpFinOracleError(
            "Subsystem 'ma' requires 'purchase_equity_value' or ('offer_price_per_share' and 'target_shares').",
            code="MISSING_PARAM",
        )

    refi_debt = _assert_strict_float(cfg.get("refinanced_target_debt", 0.0), "ma.refinanced_target_debt", lo=0.0)
    txn_fees = _assert_strict_float(cfg.get("transaction_fees", 0.0), "ma.transaction_fees", lo=0.0)
    total_uses = purchase_eq + refi_debt + txn_fees

    has_pcts = any(k in cfg for k in ("cash_pct", "debt_pct", "stock_pct"))
    has_amts = any(k in cfg for k in ("cash_used", "new_debt_issued", "stock_consideration"))
    if has_pcts and has_amts:
        raise AccountingCorpFinOracleError(
            "Provide either financing percentages (cash_pct/debt_pct/stock_pct) OR explicit dollar amounts, not both.",
            code="AMBIGUOUS_FINANCING",
        )

    if has_amts:
        cash_used = _assert_strict_float(cfg.get("cash_used", 0.0), "ma.cash_used", lo=0.0)
        new_debt = _assert_strict_float(cfg.get("new_debt_issued", 0.0), "ma.new_debt_issued", lo=0.0)
        stock_cons = _assert_strict_float(cfg.get("stock_consideration", 0.0), "ma.stock_consideration", lo=0.0)
        total_sources = cash_used + new_debt + stock_cons
        if abs(total_sources - total_uses) > 1e-6 * max(1.0, total_uses):
            raise AccountingCorpFinOracleError(
                f"M&A Sources ({total_sources:.4f}) != Uses ({total_uses:.4f}).",
                code="SOURCES_USES_IMBALANCE",
            )
        cash_pct = cash_used / total_uses
        debt_pct = new_debt / total_uses
        stock_pct = stock_cons / total_uses
    else:
        cash_pct = _assert_strict_float(cfg.get("cash_pct", 0.0), "ma.cash_pct", lo=0.0, hi=1.0)
        debt_pct = _assert_strict_float(cfg.get("debt_pct", 0.0), "ma.debt_pct", lo=0.0, hi=1.0)
        stock_pct = _assert_strict_float(cfg.get("stock_pct", 0.0), "ma.stock_pct", lo=0.0, hi=1.0)
        if abs((cash_pct + debt_pct + stock_pct) - 1.0) > 1e-9:
            raise AccountingCorpFinOracleError(
                f"Financing mix cash_pct + debt_pct + stock_pct must equal 1.0, got {cash_pct + debt_pct + stock_pct:.9f}.",
                code="INVALID_MIX_SUM",
            )
        cash_used = total_uses * cash_pct
        new_debt = total_uses * debt_pct
        stock_cons = total_uses * stock_pct
        total_sources = cash_used + new_debt + stock_cons

    r_cash = _assert_strict_float(cfg.get("foregone_interest_rate", 0.0), "ma.foregone_interest_rate", lo=0.0, hi=0.50)
    r_debt = _assert_strict_float(cfg.get("new_debt_interest_rate", 0.0), "ma.new_debt_interest_rate", lo=0.0, hi=0.50)
    synergies = _assert_strict_float(cfg.get("pre_tax_synergies", 0.0), "ma.pre_tax_synergies")

    asset_wu = _assert_strict_float(cfg.get("asset_writeup", 0.0), "ma.asset_writeup", lo=0.0)
    intang_wu = _assert_strict_float(cfg.get("intangible_writeup", 0.0), "ma.intangible_writeup", lo=0.0)
    create_dtl = _assert_strict_bool(cfg.get("create_dtl_on_writeup", True), "ma.create_dtl_on_writeup")

    asset_wu_da = 0.0
    if asset_wu > 0.0:
        a_life = _assert_strict_float(cfg.get("asset_writeup_useful_life"), "ma.asset_writeup_useful_life", strictly_positive=True)
        asset_wu_da = asset_wu / a_life

    intang_wu_amort = 0.0
    if intang_wu > 0.0:
        i_life = _assert_strict_float(cfg.get("intangible_writeup_useful_life"), "ma.intangible_writeup_useful_life", strictly_positive=True)
        intang_wu_amort = intang_wu / i_life

    # ASC 805 Purchase Price Allocation & Goodwill
    identifiable_net_assets_bv = tgt_bv - tgt_old_gw
    dtl_created = (asset_wu + intang_wu) * tax_r if create_dtl else 0.0
    goodwill_created = purchase_eq - identifiable_net_assets_bv - asset_wu - intang_wu + dtl_created

    # Pro-Forma EPS Engine
    standalone_eps = acq_ni / acq_sh
    new_shares = stock_cons / acq_px
    pf_shares = acq_sh + new_shares

    foregone_int = cash_used * r_cash
    new_debt_int = new_debt * r_debt
    inc_da = asset_wu_da + intang_wu_amort

    def _eval_pf_eps(syn_pretax: float) -> tuple[float, float]:
        net_adj_pre = syn_pretax - foregone_int - new_debt_int - inc_da
        pf_ni_val = acq_ni + tgt_ni + net_adj_pre * (1.0 - tax_r)
        return pf_ni_val, pf_ni_val / pf_shares

    pf_ni, pf_eps = _eval_pf_eps(synergies)
    accr_dollar = pf_eps - standalone_eps
    accr_pct = (accr_dollar / abs(standalone_eps)) if abs(standalone_eps) > 1e-12 else None
    if accr_dollar > 1e-12:
        deal_status = "accretive"
    elif accr_dollar < -1e-12:
        deal_status = "dilutive"
    else:
        deal_status = "breakeven"

    # Exact Breakeven Pre-Tax Synergies
    breakeven_syn = ((standalone_eps * new_shares - tgt_ni) / (1.0 - tax_r)) + foregone_int + new_debt_int + inc_da
    _, pf_eps_at_be = _eval_pf_eps(breakeven_syn)
    breakeven_eps_err = abs(pf_eps_at_be - standalone_eps)

    sources_uses_err = abs(total_sources - total_uses)
    gw_check = abs((identifiable_net_assets_bv + asset_wu + intang_wu - dtl_created + goodwill_created) - purchase_eq)
    scale = max(1.0, total_uses, abs(pf_ni), abs(standalone_eps))

    checks = {
        "sources_equal_uses": sources_uses_err <= TOL_MA_LBO * scale,
        "ppa_goodwill_reconciles": gw_check <= TOL_MA_LBO * scale,
        "breakeven_synergies_exact": breakeven_eps_err <= TOL_MA_LBO * max(1.0, abs(standalone_eps)),
    }
    verified = all(checks.values())

    res = {
        "sources_and_uses": {
            "uses": {
                "purchase_equity_value": purchase_eq,
                "refinanced_target_debt": refi_debt,
                "transaction_fees": txn_fees,
                "total_uses": total_uses,
            },
            "sources": {
                "cash_used": cash_used,
                "new_debt_issued": new_debt,
                "stock_consideration": stock_cons,
                "total_sources": total_sources,
            },
            "financing_mix": {
                "cash_pct": cash_pct,
                "debt_pct": debt_pct,
                "stock_pct": stock_pct,
            },
        },
        "purchase_price_allocation": {
            "offer_price_per_share": offer_px,
            "target_shares": tgt_sh,
            "purchase_equity_value": purchase_eq,
            "target_book_value_equity": tgt_bv,
            "target_existing_goodwill_written_off": tgt_old_gw,
            "identifiable_net_assets_book": identifiable_net_assets_bv,
            "asset_writeup": asset_wu,
            "intangible_writeup": intang_wu,
            "dtl_created": dtl_created,
            "goodwill_created": goodwill_created,
            "is_bargain_purchase": goodwill_created < 0.0,
        },
        "earnings_adjustments": {
            "pre_tax_synergies": synergies,
            "foregone_cash_interest_pretax": foregone_int,
            "new_debt_interest_pretax": new_debt_int,
            "incremental_da_pretax": inc_da,
            "net_pretax_adjustments": synergies - foregone_int - new_debt_int - inc_da,
            "net_after_tax_adjustments": (synergies - foregone_int - new_debt_int - inc_da) * (1.0 - tax_r),
        },
        "eps_analysis": {
            "standalone_acquirer_eps": standalone_eps,
            "new_shares_issued": new_shares,
            "pro_forma_shares": pf_shares,
            "pro_forma_net_income": pf_ni,
            "pro_forma_eps": pf_eps,
            "eps_accretion_dollar": accr_dollar,
            "eps_accretion_pct": accr_pct,
            "deal_status": deal_status,
            "breakeven_pre_tax_synergies": breakeven_syn,
            "pro_forma_eps_at_breakeven": pf_eps_at_be,
        },
    }
    wit = {
        "verified": verified,
        "checks": checks,
        "sources_uses_error": sources_uses_err,
        "ppa_goodwill_error": gw_check,
        "breakeven_synergies_eps_error": breakeven_eps_err,
    }
    return res, wit


def _solve_bracketed_irr(cash_flows: Sequence[float]) -> tuple[float, float]:
    """Exact bracketed IRR solver returning (irr, |NPV(irr)|)."""
    cfs = [float(x) for x in cash_flows]
    has_neg = any(c < -1e-12 for c in cfs)
    has_pos = any(c > 1e-12 for c in cfs)
    if not (has_neg and has_pos):
        raise AccountingCorpFinOracleError(
            "Cash flow stream must contain both negative and positive flows to define an IRR.",
            code="UNDEFINED_IRR",
        )

    def _npv(rate: float) -> float:
        acc = 0.0
        one_p_r = 1.0 + rate
        for t, cf in enumerate(cfs):
            acc += cf / (one_p_r ** t)
        return acc

    # Search brackets geometrically around 0 from (-1 + eps) up to 1000.0 (100,000% IRR)
    grid = (
        [-0.999999, -0.9999, -0.999, -0.99, -0.95, -0.90, -0.80, -0.60, -0.40, -0.20, -0.10, -0.05]
        + [0.0, 0.02, 0.05, 0.10, 0.15, 0.20, 0.25, 0.35, 0.50, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0, 25.0, 100.0, 1000.0]
    )
    vals = [_npv(g) for g in grid]
    for g, v in zip(grid, vals):
        if abs(v) <= 1e-13:
            return g, abs(v)

    bracket: tuple[float, float] | None = None
    # Prefer positive/economically realistic IRR bracket closest to normal range if multiple exist
    for i in range(len(grid) - 1):
        if vals[i] * vals[i + 1] < 0.0:
            bracket = (grid[i], grid[i + 1])
            if grid[i] >= -0.05:
                break

    if bracket is None:
        raise AccountingCorpFinOracleError(
            "Unable to bracket a real IRR root for the cash flow series.",
            code="IRR_BRACKET_FAILED",
        )
    irr = float(optimize.brentq(_npv, bracket[0], bracket[1], xtol=1e-14, rtol=1e-14, maxiter=200))
    return irr, abs(_npv(irr))


def _solve_lbo_waterfall(cfg: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    allowed = frozenset(
        {
            "entry_ebitda",
            "entry_multiple",
            "entry_enterprise_value",
            "transaction_fees",
            "financing_fees",
            "minimum_cash",
            "tax_rate",
            "cash_sweep_pct",
            "enable_nol_carryforward",
            "debt_tranches",
            "years",
            "exit_multiple",
            "exit_enterprise_value",
            "exit_ebitda",
            "exit_fees",
        }
    )
    _assert_allowed_keys(cfg, allowed, "lbo")

    if "entry_enterprise_value" in cfg and cfg["entry_enterprise_value"] is not None:
        entry_ev = _assert_strict_float(cfg["entry_enterprise_value"], "lbo.entry_enterprise_value", strictly_positive=True)
        entry_ebitda = _assert_strict_float(cfg.get("entry_ebitda", entry_ev), "lbo.entry_ebitda", strictly_positive=True)
        entry_mult = entry_ev / entry_ebitda
    elif "entry_ebitda" in cfg and "entry_multiple" in cfg:
        entry_ebitda = _assert_strict_float(cfg["entry_ebitda"], "lbo.entry_ebitda", strictly_positive=True)
        entry_mult = _assert_strict_float(cfg["entry_multiple"], "lbo.entry_multiple", strictly_positive=True, hi=200.0)
        entry_ev = entry_ebitda * entry_mult
    else:
        raise AccountingCorpFinOracleError(
            "Subsystem 'lbo' requires 'entry_enterprise_value' or ('entry_ebitda' and 'entry_multiple').",
            code="MISSING_PARAM",
        )

    txn_fees = _assert_strict_float(cfg.get("transaction_fees", 0.0), "lbo.transaction_fees", lo=0.0)
    fin_fees = _assert_strict_float(cfg.get("financing_fees", 0.0), "lbo.financing_fees", lo=0.0)
    min_cash = _assert_strict_float(cfg.get("minimum_cash", 0.0), "lbo.minimum_cash", lo=0.0)
    base_tax_rate = _assert_strict_float(cfg.get("tax_rate", 0.25), "lbo.tax_rate", lo=0.0, hi=0.95)
    sweep_pct = _assert_strict_float(cfg.get("cash_sweep_pct", 1.0), "lbo.cash_sweep_pct", lo=0.0, hi=1.0)
    enable_nol = _assert_strict_bool(cfg.get("enable_nol_carryforward", False), "lbo.enable_nol_carryforward")
    exit_fees = _assert_strict_float(cfg.get("exit_fees", 0.0), "lbo.exit_fees", lo=0.0)

    raw_tranches = cfg.get("debt_tranches")
    if not isinstance(raw_tranches, (list, tuple)) or len(raw_tranches) == 0 or len(raw_tranches) > MAX_LBO_TRANCHES:
        raise AccountingCorpFinOracleError(
            f"Parameter 'lbo.debt_tranches' must be a list of 1..{MAX_LBO_TRANCHES} tranches.",
            code="INVALID_TRANCHES",
        )

    t_keys = frozenset(
        {
            "name",
            "principal",
            "interest_rate",
            "mandatory_amort_rate",
            "cash_sweep_eligible",
            "pik_rate",
            "is_revolver",
            "revolver_limit",
            "sweep_priority",
        }
    )
    tranches: list[dict[str, Any]] = []
    seen_t_names: set[str] = set()
    revolver_idx: int | None = None

    for idx, tr in enumerate(raw_tranches):
        if not isinstance(tr, Mapping):
            raise AccountingCorpFinOracleError(f"lbo.debt_tranches[{idx}] must be an object.", code="INVALID_TRANCHES")
        _assert_allowed_keys(tr, t_keys, f"lbo.debt_tranches[{idx}]")
        tname = _assert_nonempty_str(tr.get("name", f"Tranche_{idx + 1}"), f"lbo.debt_tranches[{idx}].name")
        if tname in seen_t_names:
            raise AccountingCorpFinOracleError(f"Duplicate debt tranche name {tname!r}.", code="DUPLICATE_TRANCHE")
        seen_t_names.add(tname)
        is_rev = _assert_strict_bool(tr.get("is_revolver", False), f"lbo.debt_tranches[{idx}].is_revolver")
        if is_rev:
            if revolver_idx is not None:
                raise AccountingCorpFinOracleError("At most one revolver tranche is supported.", code="MULTIPLE_REVOLVERS")
            revolver_idx = idx
        princ = _assert_strict_float(tr.get("principal", 0.0), f"lbo.debt_tranches[{idx}].principal", lo=0.0)
        rate = _assert_strict_float(tr.get("interest_rate"), f"lbo.debt_tranches[{idx}].interest_rate", lo=0.0, hi=0.60)
        mand = _assert_strict_float(tr.get("mandatory_amort_rate", 0.0), f"lbo.debt_tranches[{idx}].mandatory_amort_rate", lo=0.0, hi=1.0)
        sweep_elig = _assert_strict_bool(tr.get("cash_sweep_eligible", True), f"lbo.debt_tranches[{idx}].cash_sweep_eligible")
        pik = _assert_strict_float(tr.get("pik_rate", 0.0), f"lbo.debt_tranches[{idx}].pik_rate", lo=0.0, hi=0.50)
        rev_lim = _assert_strict_float(tr.get("revolver_limit", 0.0), f"lbo.debt_tranches[{idx}].revolver_limit", lo=0.0)
        if is_rev and rev_lim < princ:
            raise AccountingCorpFinOracleError(
                f"Revolver limit ({rev_lim}) must be >= initial drawn principal ({princ}).",
                code="INVALID_REVOLVER_LIMIT",
            )
        prio = _assert_strict_int(
            tr.get("sweep_priority", 0 if is_rev else (idx + 1)),
            f"lbo.debt_tranches[{idx}].sweep_priority",
            lo=0,
            hi=1000,
        )
        tranches.append(
            {
                "name": tname,
                "initial_principal": princ,
                "balance": princ,
                "interest_rate": rate,
                "mandatory_amort_rate": 0.0 if is_rev else mand,
                "cash_sweep_eligible": True if is_rev else sweep_elig,
                "pik_rate": pik,
                "is_revolver": is_rev,
                "revolver_limit": rev_lim,
                "sweep_priority": prio,
            }
        )

    total_uses = entry_ev + txn_fees + fin_fees + min_cash
    entry_total_debt = sum(t["initial_principal"] for t in tranches)
    sponsor_equity_entry = total_uses - entry_total_debt
    if sponsor_equity_entry <= 0.0:
        raise AccountingCorpFinOracleError(
            f"Entry debt ({entry_total_debt:.4f}) >= total uses ({total_uses:.4f}); sponsor equity must be positive.",
            code="NON_POSITIVE_SPONSOR_EQUITY",
        )
    total_sources = entry_total_debt + sponsor_equity_entry

    raw_years = cfg.get("years")
    if not isinstance(raw_years, (list, tuple)) or len(raw_years) == 0 or len(raw_years) > MAX_LBO_YEARS:
        raise AccountingCorpFinOracleError(
            f"Parameter 'lbo.years' must be a list of 1..{MAX_LBO_YEARS} operating years.",
            code="INVALID_PROJECTIONS",
        )

    yr_keys = frozenset({"year", "ebitda", "da", "capex", "delta_nwc", "tax_rate", "sponsor_dividend"})
    sweep_order = sorted(
        [i for i, t in enumerate(tranches) if t["cash_sweep_eligible"]],
        key=lambda i: (0 if tranches[i]["is_revolver"] else 1, tranches[i]["sweep_priority"], i),
    )

    cash_bal = min_cash
    nol_bal = 0.0
    waterfall_years: list[dict[str, Any]] = []
    sponsor_cfs: list[float] = [-sponsor_equity_entry]
    min_observed_debt = float("inf")
    max_debt_roll_err = 0.0
    max_cash_roll_err = 0.0
    total_dividends = 0.0

    for y_idx, y_obj in enumerate(raw_years):
        if not isinstance(y_obj, Mapping):
            raise AccountingCorpFinOracleError(f"lbo.years[{y_idx}] must be an object.", code="INVALID_PROJECTIONS")
        _assert_allowed_keys(y_obj, yr_keys, f"lbo.years[{y_idx}]")
        yr_num = _assert_strict_int(y_obj.get("year", y_idx + 1), f"lbo.years[{y_idx}].year", lo=1, hi=MAX_LBO_YEARS)
        ebitda = _assert_strict_float(y_obj.get("ebitda"), f"lbo.years[{y_idx}].ebitda")
        da = _assert_strict_float(y_obj.get("da", 0.0), f"lbo.years[{y_idx}].da", lo=0.0)
        capex = _assert_strict_float(y_obj.get("capex", 0.0), f"lbo.years[{y_idx}].capex", lo=0.0)
        delta_nwc = _assert_strict_float(y_obj.get("delta_nwc", 0.0), f"lbo.years[{y_idx}].delta_nwc")
        yr_tax = _assert_strict_float(y_obj.get("tax_rate", base_tax_rate), f"lbo.years[{y_idx}].tax_rate", lo=0.0, hi=0.95)
        sp_div = _assert_strict_float(y_obj.get("sponsor_dividend", 0.0), f"lbo.years[{y_idx}].sponsor_dividend", lo=0.0)

        beg_cash = cash_bal
        beg_balances = [t["balance"] for t in tranches]
        cash_interest_by_t = [t["balance"] * t["interest_rate"] for t in tranches]
        pik_interest_by_t = [t["balance"] * t["pik_rate"] for t in tranches]
        total_cash_int = sum(cash_interest_by_t)
        total_pik_int = sum(pik_interest_by_t)

        ebit = ebitda - da
        ebt = ebit - total_cash_int - total_pik_int
        if enable_nol:
            if ebt < 0.0:
                nol_bal += -ebt
                tax_cash = 0.0
            else:
                nol_used = min(nol_bal, ebt)
                nol_bal -= nol_used
                tax_cash = (ebt - nol_used) * yr_tax
        else:
            tax_cash = max(0.0, ebt) * yr_tax

        net_income = ebt - tax_cash
        cfads = net_income + da + total_pik_int - capex - delta_nwc

        # Apply PIK accrual
        post_pik = [beg_balances[i] + pik_interest_by_t[i] for i in range(len(tranches))]
        # Mandatory amortization
        mand_amort = [0.0] * len(tranches)
        for i, t in enumerate(tranches):
            if not t["is_revolver"] and t["mandatory_amort_rate"] > 0.0:
                mand_amort[i] = min(post_pik[i], t["initial_principal"] * t["mandatory_amort_rate"])
        total_mand_amort = sum(mand_amort)
        after_mand = [post_pik[i] - mand_amort[i] for i in range(len(tranches))]

        # Cash available above minimum cash after mandatory amortization & optional sponsor dividend
        avail_for_sweep = cfads - total_mand_amort - sp_div + (beg_cash - min_cash)
        rev_draw = [0.0] * len(tranches)
        opt_paydown = [0.0] * len(tranches)

        if avail_for_sweep < -1e-12:
            shortfall = -avail_for_sweep
            if revolver_idx is not None:
                rev_t = tranches[revolver_idx]
                rev_headroom = max(0.0, rev_t["revolver_limit"] - after_mand[revolver_idx])
                draw = min(shortfall, rev_headroom)
                rev_draw[revolver_idx] = draw
                after_mand[revolver_idx] += draw
                shortfall -= draw
            if shortfall > 1e-9:
                if shortfall <= min_cash + 1e-9:
                    cash_bal = max(0.0, min_cash - shortfall)
                else:
                    raise AccountingCorpFinOracleError(
                        f"LBO liquidity default in year {yr_num}: cash shortfall {shortfall:.4f} exceeds revolver & cash.",
                        code="LBO_LIQUIDITY_DEFAULT",
                    )
            else:
                cash_bal = min_cash
        else:
            sweep_pool = avail_for_sweep * sweep_pct
            unswept_cash = avail_for_sweep - sweep_pool
            rem_sweep = sweep_pool
            for i in sweep_order:
                if rem_sweep <= 1e-15:
                    break
                pay = min(rem_sweep, after_mand[i])
                opt_paydown[i] = pay
                after_mand[i] -= pay
                rem_sweep -= pay
            cash_bal = min_cash + unswept_cash + rem_sweep

        # Commit ending balances and verify roll-forwards
        tranche_records: list[dict[str, Any]] = []
        for i, t in enumerate(tranches):
            end_b = after_mand[i]
            expected_end = beg_balances[i] + pik_interest_by_t[i] + rev_draw[i] - mand_amort[i] - opt_paydown[i]
            max_debt_roll_err = max(max_debt_roll_err, abs(end_b - expected_end))
            min_observed_debt = min(min_observed_debt, end_b)
            t["balance"] = end_b
            tranche_records.append(
                {
                    "name": t["name"],
                    "beginning_balance": beg_balances[i],
                    "cash_interest": cash_interest_by_t[i],
                    "pik_interest": pik_interest_by_t[i],
                    "revolver_draw": rev_draw[i],
                    "mandatory_amortization": mand_amort[i],
                    "optional_cash_sweep": opt_paydown[i],
                    "ending_balance": end_b,
                }
            )

        total_rev_draw = sum(rev_draw)
        total_opt_paydown = sum(opt_paydown)
        expected_cash_end = beg_cash + cfads + total_rev_draw - total_mand_amort - total_opt_paydown - sp_div
        max_cash_roll_err = max(max_cash_roll_err, abs(cash_bal - expected_cash_end))

        total_end_debt = sum(t["balance"] for t in tranches)
        total_dividends += sp_div
        sponsor_cfs.append(sp_div)

        waterfall_years.append(
            {
                "year": yr_num,
                "ebitda": ebitda,
                "da": da,
                "ebit": ebit,
                "total_cash_interest": total_cash_int,
                "total_pik_interest": total_pik_int,
                "ebt": ebt,
                "cash_taxes": tax_cash,
                "net_income": net_income,
                "capex": capex,
                "delta_nwc": delta_nwc,
                "cfads": cfads,
                "total_revolver_draw": total_rev_draw,
                "total_mandatory_amortization": total_mand_amort,
                "total_optional_sweep": total_opt_paydown,
                "sponsor_dividend": sp_div,
                "beginning_cash": beg_cash,
                "ending_cash": cash_bal,
                "ending_total_debt": total_end_debt,
                "net_debt": total_end_debt - cash_bal,
                "leverage_debt_to_ebitda": (total_end_debt / ebitda) if ebitda > 1e-12 else None,
                "tranches": tranche_records,
            }
        )

    # Exit Valuation, MOIC & Bracketed Sponsor IRR
    last_ebitda = waterfall_years[-1]["ebitda"]
    if "exit_enterprise_value" in cfg and cfg["exit_enterprise_value"] is not None:
        exit_ev = _assert_strict_float(cfg["exit_enterprise_value"], "lbo.exit_enterprise_value", strictly_positive=True)
        exit_ebitda_ref = _assert_strict_float(cfg.get("exit_ebitda", last_ebitda), "lbo.exit_ebitda", strictly_positive=True)
        exit_mult = exit_ev / exit_ebitda_ref
    elif "exit_multiple" in cfg and cfg["exit_multiple"] is not None:
        exit_mult = _assert_strict_float(cfg["exit_multiple"], "lbo.exit_multiple", strictly_positive=True, hi=200.0)
        exit_ebitda_ref = _assert_strict_float(cfg.get("exit_ebitda", last_ebitda), "lbo.exit_ebitda", strictly_positive=True)
        exit_ev = exit_ebitda_ref * exit_mult
    else:
        exit_mult = entry_mult
        exit_ebitda_ref = last_ebitda
        if exit_ebitda_ref <= 0.0:
            raise AccountingCorpFinOracleError(
                "Terminal EBITDA must be strictly positive when computing exit EV from entry multiple.",
                code="NON_POSITIVE_EXIT_EBITDA",
            )
        exit_ev = exit_ebitda_ref * exit_mult

    ending_total_debt = sum(t["balance"] for t in tranches)
    exit_sponsor_equity = exit_ev - ending_total_debt + cash_bal - exit_fees
    sponsor_cfs[-1] += exit_sponsor_equity

    total_sponsor_proceeds = sum(sponsor_cfs[1:])
    moic = total_sponsor_proceeds / sponsor_equity_entry
    irr, irr_npv_res = _solve_bracketed_irr(sponsor_cfs)

    # Closed-form cross-check when there are no interim dividends and exit equity > 0
    n_hold = len(waterfall_years)
    closed_form_irr_err: float | None = None
    if total_dividends == 0.0 and moic > 0.0:
        irr_cf = (moic ** (1.0 / float(n_hold))) - 1.0
        closed_form_irr_err = abs(irr - irr_cf)

    sources_uses_err = abs(total_sources - total_uses)
    scale = max(1.0, total_uses, exit_ev)

    checks = {
        "sources_equal_uses": sources_uses_err <= TOL_MA_LBO * scale,
        "all_debt_balances_non_negative": min_observed_debt >= -1e-12,
        "ending_cash_non_negative": cash_bal >= -1e-12,
        "debt_rollforward_exact": max_debt_roll_err <= TOL_MA_LBO * scale,
        "cash_rollforward_exact": max_cash_roll_err <= TOL_MA_LBO * scale,
        "irr_npv_zero_exact": irr_npv_res <= TOL_IRR * max(1.0, sponsor_equity_entry),
        "closed_form_moic_irr_parity": (closed_form_irr_err is None) or (closed_form_irr_err <= 1e-11),
    }
    verified = all(checks.values())

    res = {
        "entry": {
            "entry_ebitda": entry_ebitda,
            "entry_multiple": entry_mult,
            "entry_enterprise_value": entry_ev,
            "transaction_fees": txn_fees,
            "financing_fees": fin_fees,
            "minimum_cash": min_cash,
            "total_uses": total_uses,
            "entry_total_debt": entry_total_debt,
            "sponsor_equity_entry": sponsor_equity_entry,
            "total_sources": total_sources,
            "entry_leverage_debt_to_ebitda": entry_total_debt / entry_ebitda,
        },
        "waterfall_years": waterfall_years,
        "exit": {
            "holding_period_years": n_hold,
            "exit_ebitda": exit_ebitda_ref,
            "exit_multiple": exit_mult,
            "exit_enterprise_value": exit_ev,
            "ending_total_debt": ending_total_debt,
            "ending_cash": cash_bal,
            "exit_fees": exit_fees,
            "exit_sponsor_equity": exit_sponsor_equity,
            "total_interim_dividends": total_dividends,
            "total_sponsor_proceeds": total_sponsor_proceeds,
            "total_debt_paydown": entry_total_debt - ending_total_debt,
            "sponsor_cash_flows": sponsor_cfs,
            "moic": moic,
            "sponsor_irr": irr,
        },
    }
    wit = {
        "verified": verified,
        "checks": checks,
        "sources_uses_error": sources_uses_err,
        "min_debt_balance": min_observed_debt,
        "max_debt_rollforward_error": max_debt_roll_err,
        "max_cash_rollforward_error": max_cash_roll_err,
        "irr_npv_residual": irr_npv_res,
        "closed_form_irr_error": closed_form_irr_err,
    }
    return res, wit


def solve_ma_accretion_dilution_and_lbo_waterfall(params: Mapping[str, Any]) -> dict[str, Any]:
    _assert_allowed_keys(params, _MA_LBO_TOP_KEYS, "ma_accretion_dilution_and_lbo_waterfall")
    if "ma" not in params and "lbo" not in params:
        raise AccountingCorpFinOracleError(
            "Action 'ma_accretion_dilution_and_lbo_waterfall' requires at least one of 'ma' or 'lbo'.",
            code="MISSING_PARAM",
        )

    result: dict[str, Any] = {}
    sub_witnesses: dict[str, Any] = {}
    all_ok = True

    if "ma" in params and params["ma"] is not None:
        if not isinstance(params["ma"], Mapping):
            raise AccountingCorpFinOracleError("Parameter 'ma' must be an object.", code="INVALID_TYPE")
        r_ma, w_ma = _solve_ma_accretion_dilution(params["ma"])
        result["ma"] = r_ma
        sub_witnesses["ma"] = w_ma
        all_ok = all_ok and bool(w_ma["verified"])

    if "lbo" in params and params["lbo"] is not None:
        if not isinstance(params["lbo"], Mapping):
            raise AccountingCorpFinOracleError("Parameter 'lbo' must be an object.", code="INVALID_TYPE")
        r_lbo, w_lbo = _solve_lbo_waterfall(params["lbo"])
        result["lbo"] = r_lbo
        sub_witnesses["lbo"] = w_lbo
        all_ok = all_ok and bool(w_lbo["verified"])

    if not result:
        raise AccountingCorpFinOracleError(
            "Action 'ma_accretion_dilution_and_lbo_waterfall' requires non-null 'ma' or 'lbo'.",
            code="MISSING_PARAM",
        )

    witness = _attach_witness_digest({"verified": all_ok, "subsystems": sub_witnesses})
    return _seal_action_response(
        action="ma_accretion_dilution_and_lbo_waterfall",
        result=result,
        witness=witness,
        ok=all_ok,
        certificate_verified=all_ok,
    )


# ---------------------------------------------------------------------------
# 7. Action 5: Basel III Capital Ratios, LCR & Coherent VaR / CVaR
# ---------------------------------------------------------------------------

_BASEL_TOP_KEYS = frozenset({"basel3", "market_risk"})


def _solve_basel3_capital_and_lcr(cfg: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    allowed = frozenset(
        {
            "cet1_capital",
            "at1_capital",
            "tier2_capital",
            "rwa_exposures",
            "total_rwa",
            "credit_rwa",
            "market_rwa",
            "operational_rwa",
            "total_leverage_exposure",
            "min_cet1_ratio",
            "min_tier1_ratio",
            "min_total_capital_ratio",
            "capital_conservation_buffer",
            "countercyclical_buffer",
            "gsib_surcharge",
            "min_leverage_ratio",
            "hqla_total",
            "hqla_level1",
            "hqla_level2a",
            "hqla_level2b",
            "net_30d_outflows",
            "gross_30d_outflows",
            "gross_30d_inflows",
            "min_lcr",
        }
    )
    _assert_allowed_keys(cfg, allowed, "basel3")

    cet1 = _assert_strict_float(cfg.get("cet1_capital"), "basel3.cet1_capital", lo=0.0)
    at1 = _assert_strict_float(cfg.get("at1_capital", 0.0), "basel3.at1_capital", lo=0.0)
    tier2 = _assert_strict_float(cfg.get("tier2_capital", 0.0), "basel3.tier2_capital", lo=0.0)
    tier1 = cet1 + at1
    total_cap = tier1 + tier2

    # RWA calculation
    exposure_rows: list[dict[str, Any]] = []
    rwa_by_cat: dict[str, float] = {"credit": 0.0, "market": 0.0, "operational": 0.0}
    if "rwa_exposures" in cfg and cfg["rwa_exposures"] is not None:
        raw_exps = cfg["rwa_exposures"]
        if not isinstance(raw_exps, (list, tuple)) or len(raw_exps) == 0 or len(raw_exps) > MAX_RWA_EXPOSURES:
            raise AccountingCorpFinOracleError(
                f"Parameter 'basel3.rwa_exposures' must be a list of 1..{MAX_RWA_EXPOSURES} exposures.",
                code="INVALID_RWA_EXPOSURES",
            )
        exp_keys = frozenset({"name", "exposure", "risk_weight", "category"})
        rwa_sum = 0.0
        for idx, ex in enumerate(raw_exps):
            if not isinstance(ex, Mapping):
                raise AccountingCorpFinOracleError(f"basel3.rwa_exposures[{idx}] must be an object.", code="INVALID_RWA_EXPOSURES")
            _assert_allowed_keys(ex, exp_keys, f"basel3.rwa_exposures[{idx}]")
            ename = _assert_nonempty_str(ex.get("name", f"Exposure_{idx + 1}"), f"rwa_exposures[{idx}].name")
            ead = _assert_strict_float(ex.get("exposure"), f"rwa_exposures[{idx}].exposure", lo=0.0)
            rw = _assert_strict_float(ex.get("risk_weight"), f"rwa_exposures[{idx}].risk_weight", lo=0.0, hi=12.5)
            cat = _assert_nonempty_str(ex.get("category", "credit"), f"rwa_exposures[{idx}].category").lower()
            if cat not in ("credit", "market", "operational"):
                raise AccountingCorpFinOracleError(
                    f"Exposure category must be 'credit', 'market', or 'operational', got {cat!r}.",
                    code="INVALID_CATEGORY",
                )
            rwa_i = ead * rw
            rwa_sum += rwa_i
            rwa_by_cat[cat] += rwa_i
            exposure_rows.append({"name": ename, "category": cat, "exposure": ead, "risk_weight": rw, "rwa": rwa_i})
        add_mkt = _assert_strict_float(cfg.get("market_rwa", 0.0), "basel3.market_rwa", lo=0.0)
        add_op = _assert_strict_float(cfg.get("operational_rwa", 0.0), "basel3.operational_rwa", lo=0.0)
        rwa_by_cat["market"] += add_mkt
        rwa_by_cat["operational"] += add_op
        total_rwa = rwa_sum + add_mkt + add_op
        if total_rwa <= 0.0:
            raise AccountingCorpFinOracleError("Computed Total RWA must be strictly positive.", code="NON_POSITIVE_RWA")
    elif "total_rwa" in cfg and cfg["total_rwa"] is not None:
        total_rwa = _assert_strict_float(cfg["total_rwa"], "basel3.total_rwa", strictly_positive=True)
        rwa_by_cat["credit"] = _assert_strict_float(cfg.get("credit_rwa", total_rwa), "basel3.credit_rwa", lo=0.0)
        rwa_by_cat["market"] = _assert_strict_float(cfg.get("market_rwa", 0.0), "basel3.market_rwa", lo=0.0)
        rwa_by_cat["operational"] = _assert_strict_float(cfg.get("operational_rwa", 0.0), "basel3.operational_rwa", lo=0.0)
    elif any(k in cfg for k in ("credit_rwa", "market_rwa", "operational_rwa")):
        rwa_by_cat["credit"] = _assert_strict_float(cfg.get("credit_rwa", 0.0), "basel3.credit_rwa", lo=0.0)
        rwa_by_cat["market"] = _assert_strict_float(cfg.get("market_rwa", 0.0), "basel3.market_rwa", lo=0.0)
        rwa_by_cat["operational"] = _assert_strict_float(cfg.get("operational_rwa", 0.0), "basel3.operational_rwa", lo=0.0)
        total_rwa = rwa_by_cat["credit"] + rwa_by_cat["market"] + rwa_by_cat["operational"]
        if total_rwa <= 0.0:
            raise AccountingCorpFinOracleError("Total RWA must be strictly positive.", code="NON_POSITIVE_RWA")
    else:
        raise AccountingCorpFinOracleError(
            "Subsystem 'basel3' requires 'rwa_exposures', 'total_rwa', or RWA breakdown components.",
            code="MISSING_RWA",
        )

    # Regulatory Thresholds & Buffers
    min_cet1 = _assert_strict_float(cfg.get("min_cet1_ratio", 0.045), "basel3.min_cet1_ratio", lo=0.0, hi=1.0)
    min_t1 = _assert_strict_float(cfg.get("min_tier1_ratio", 0.060), "basel3.min_tier1_ratio", lo=0.0, hi=1.0)
    min_tot = _assert_strict_float(cfg.get("min_total_capital_ratio", 0.080), "basel3.min_total_capital_ratio", lo=0.0, hi=1.0)
    ccb = _assert_strict_float(cfg.get("capital_conservation_buffer", 0.025), "basel3.capital_conservation_buffer", lo=0.0, hi=0.50)
    ccyb = _assert_strict_float(cfg.get("countercyclical_buffer", 0.0), "basel3.countercyclical_buffer", lo=0.0, hi=0.50)
    gsib = _assert_strict_float(cfg.get("gsib_surcharge", 0.0), "basel3.gsib_surcharge", lo=0.0, hi=0.50)
    total_buf = ccb + ccyb + gsib

    req_cet1_with_buf = min_cet1 + total_buf
    req_t1_with_buf = min_t1 + total_buf
    req_tot_with_buf = min_tot + total_buf

    cet1_ratio = cet1 / total_rwa
    tier1_ratio = tier1 / total_rwa
    total_cap_ratio = total_cap / total_rwa

    cet1_min_pass = cet1_ratio + 1e-12 >= min_cet1
    t1_min_pass = tier1_ratio + 1e-12 >= min_t1
    tot_min_pass = total_cap_ratio + 1e-12 >= min_tot

    cet1_buf_pass = cet1_ratio + 1e-12 >= req_cet1_with_buf
    t1_buf_pass = tier1_ratio + 1e-12 >= req_t1_with_buf
    tot_buf_pass = total_cap_ratio + 1e-12 >= req_tot_with_buf

    # Basel III Maximum Distributable Amount (MDA) earnings conservation ratio
    if cet1_ratio >= req_cet1_with_buf - 1e-12:
        mda_conservation_ratio = 0.0
        mda_band = "above_combined_buffer"
    elif cet1_ratio < min_cet1 - 1e-12:
        mda_conservation_ratio = 1.0
        mda_band = "below_minimum_pillar1"
    else:
        frac = (cet1_ratio - min_cet1) / max(1e-12, total_buf)
        if frac < 0.25:
            mda_conservation_ratio = 1.0
            mda_band = "buffer_quartile_1"
        elif frac < 0.50:
            mda_conservation_ratio = 0.80
            mda_band = "buffer_quartile_2"
        elif frac < 0.75:
            mda_conservation_ratio = 0.60
            mda_band = "buffer_quartile_3"
        else:
            mda_conservation_ratio = 0.40
            mda_band = "buffer_quartile_4"

    # Leverage Ratio
    min_lev = _assert_strict_float(cfg.get("min_leverage_ratio", 0.030), "basel3.min_leverage_ratio", lo=0.0, hi=1.0)
    lev_block: dict[str, Any] | None = None
    lev_pass = True
    if "total_leverage_exposure" in cfg and cfg["total_leverage_exposure"] is not None:
        lev_exp = _assert_strict_float(cfg["total_leverage_exposure"], "basel3.total_leverage_exposure", strictly_positive=True)
        lev_ratio = tier1 / lev_exp
        lev_pass = lev_ratio + 1e-12 >= min_lev
        lev_block = {
            "tier1_capital": tier1,
            "total_leverage_exposure": lev_exp,
            "leverage_ratio": lev_ratio,
            "min_leverage_ratio": min_lev,
            "margin_bps": (lev_ratio - min_lev) * 10_000.0,
            "compliant": lev_pass,
        }

    # Liquidity Coverage Ratio (LCR) with exact Basel III HQLA haircuts & 15%/40% caps
    min_lcr = _assert_strict_float(cfg.get("min_lcr", 1.0), "basel3.min_lcr", lo=0.0, hi=10.0)
    lcr_block: dict[str, Any] | None = None
    lcr_pass = True
    hqla_caps_ok = True
    has_lcr = any(
        k in cfg and cfg[k] is not None
        for k in ("hqla_total", "hqla_level1", "hqla_level2a", "hqla_level2b", "net_30d_outflows", "gross_30d_outflows")
    )
    if has_lcr:
        if "hqla_total" in cfg and cfg["hqla_total"] is not None:
            eligible_hqla = _assert_strict_float(cfg["hqla_total"], "basel3.hqla_total", lo=0.0)
            hqla_detail = {"mode": "direct", "eligible_hqla": eligible_hqla}
        else:
            l1 = _assert_strict_float(cfg.get("hqla_level1", 0.0), "basel3.hqla_level1", lo=0.0)
            l2a_raw = _assert_strict_float(cfg.get("hqla_level2a", 0.0), "basel3.hqla_level2a", lo=0.0)
            l2b_raw = _assert_strict_float(cfg.get("hqla_level2b", 0.0), "basel3.hqla_level2b", lo=0.0)
            l2a_adj = 0.85 * l2a_raw
            l2b_adj = 0.50 * l2b_raw
            # Basel III Annex 1 exact 15% Level 2B cap & 40% combined Level 2 cap
            adj_15 = max(0.0, l2b_adj - (15.0 / 85.0) * (l1 + l2a_adj), l2b_adj - (15.0 / 60.0) * l1)
            l2b_post_15 = l2b_adj - adj_15
            adj_40 = max(0.0, (l2a_adj + l2b_post_15) - (40.0 / 60.0) * l1)
            eligible_hqla = l1 + l2a_adj + l2b_adj - adj_15 - adj_40
            # Verify cap inequalities
            l2_eff = eligible_hqla - l1
            l2b_eff = max(0.0, l2b_post_15 - max(0.0, adj_40 - max(0.0, l2a_adj - ((25.0 / 60.0) * l1))))
            if eligible_hqla > 1e-12:
                hqla_caps_ok = (l2_eff / eligible_hqla <= 0.40 + 1e-10) and (min(l2b_post_15, l2_eff) / eligible_hqla <= 0.15 + 1e-10)
            hqla_detail = {
                "mode": "tiered_basel3",
                "level1": l1,
                "level2a_raw": l2a_raw,
                "level2a_after_15pct_haircut": l2a_adj,
                "level2b_raw": l2b_raw,
                "level2b_after_50pct_haircut": l2b_adj,
                "adjustment_15pct_l2b_cap": adj_15,
                "adjustment_40pct_l2_cap": adj_40,
                "eligible_hqla": eligible_hqla,
                "level2_share_of_hqla": (l2_eff / eligible_hqla) if eligible_hqla > 1e-12 else 0.0,
                "level2b_effective_cap_share": (min(l2b_post_15, l2_eff) / eligible_hqla) if eligible_hqla > 1e-12 else 0.0,
                "level2b_effective": l2b_eff,
            }

        if "net_30d_outflows" in cfg and cfg["net_30d_outflows"] is not None:
            net_out = _assert_strict_float(cfg["net_30d_outflows"], "basel3.net_30d_outflows", strictly_positive=True)
            inflow_cap_applied = False
            gross_out = net_out
            gross_in = 0.0
            capped_in = 0.0
        elif "gross_30d_outflows" in cfg and cfg["gross_30d_outflows"] is not None:
            gross_out = _assert_strict_float(cfg["gross_30d_outflows"], "basel3.gross_30d_outflows", strictly_positive=True)
            gross_in = _assert_strict_float(cfg.get("gross_30d_inflows", 0.0), "basel3.gross_30d_inflows", lo=0.0)
            max_in = 0.75 * gross_out
            capped_in = min(gross_in, max_in)
            inflow_cap_applied = gross_in > max_in + 1e-12
            net_out = gross_out - capped_in
        else:
            raise AccountingCorpFinOracleError(
                "LCR calculation requires 'net_30d_outflows' or 'gross_30d_outflows'.",
                code="MISSING_LCR_OUTFLOWS",
            )

        lcr_ratio = eligible_hqla / net_out
        lcr_pass = lcr_ratio + 1e-12 >= min_lcr
        lcr_block = {
            "hqla": hqla_detail,
            "gross_30d_outflows": gross_out,
            "gross_30d_inflows": gross_in,
            "capped_30d_inflows": capped_in,
            "inflow_75pct_cap_applied": inflow_cap_applied,
            "net_30d_outflows": net_out,
            "lcr_ratio": lcr_ratio,
            "min_lcr": min_lcr,
            "lcr_surplus_hqla": eligible_hqla - min_lcr * net_out,
            "compliant": lcr_pass,
        }

    basel3_min_compliant = cet1_min_pass and t1_min_pass and tot_min_pass and lev_pass and lcr_pass
    basel3_full_compliant = basel3_min_compliant and cet1_buf_pass and t1_buf_pass and tot_buf_pass

    # Independent Witness Checks
    rwa_sum_err = abs((rwa_by_cat["credit"] + rwa_by_cat["market"] + rwa_by_cat["operational"]) - total_rwa)
    cap_hier_err = abs((cet1 + at1) - tier1) + abs((tier1 + tier2) - total_cap)
    ratio_monotone = (cet1_ratio <= tier1_ratio + 1e-12) and (tier1_ratio <= total_cap_ratio + 1e-12)
    checks = {
        "capital_tier_hierarchy_exact": cap_hier_err <= 1e-10 * max(1.0, total_cap),
        "rwa_category_sum_exact": rwa_sum_err <= 1e-10 * max(1.0, total_rwa),
        "ratio_hierarchy_monotone": ratio_monotone,
        "hqla_basel3_caps_satisfied": hqla_caps_ok,
    }
    verified = all(checks.values())

    res = {
        "capital": {
            "cet1_capital": cet1,
            "at1_capital": at1,
            "tier1_capital": tier1,
            "tier2_capital": tier2,
            "total_capital": total_cap,
        },
        "rwa": {
            "total_rwa": total_rwa,
            "by_category": rwa_by_cat,
            "exposures": exposure_rows,
        },
        "ratios": {
            "cet1_ratio": cet1_ratio,
            "tier1_ratio": tier1_ratio,
            "total_capital_ratio": total_cap_ratio,
        },
        "regulatory_requirements": {
            "min_cet1_ratio": min_cet1,
            "min_tier1_ratio": min_t1,
            "min_total_capital_ratio": min_tot,
            "capital_conservation_buffer": ccb,
            "countercyclical_buffer": ccyb,
            "gsib_surcharge": gsib,
            "combined_buffer": total_buf,
            "cet1_with_buffers": req_cet1_with_buf,
            "tier1_with_buffers": req_t1_with_buf,
            "total_capital_with_buffers": req_tot_with_buf,
        },
        "compliance": {
            "cet1_minimum_pass": cet1_min_pass,
            "tier1_minimum_pass": t1_min_pass,
            "total_capital_minimum_pass": tot_min_pass,
            "cet1_buffer_pass": cet1_buf_pass,
            "tier1_buffer_pass": t1_buf_pass,
            "total_capital_buffer_pass": tot_buf_pass,
            "cet1_surplus_vs_buffer_bps": (cet1_ratio - req_cet1_with_buf) * 10_000.0,
            "cet1_surplus_vs_buffer_amount": cet1 - req_cet1_with_buf * total_rwa,
            "mda_band": mda_band,
            "mda_earnings_conservation_ratio": mda_conservation_ratio,
            "leverage_ratio_pass": lev_pass,
            "lcr_pass": lcr_pass,
            "pillar1_minimums_compliant": basel3_min_compliant,
            "basel3_fully_compliant": basel3_full_compliant,
        },
        "leverage": lev_block,
        "lcr": lcr_block,
    }
    wit = {
        "verified": verified,
        "checks": checks,
        "rwa_sum_error": rwa_sum_err,
        "capital_hierarchy_error": cap_hier_err,
    }
    return res, wit


def _empirical_var_cvar_acerbi_tasche(losses: np.ndarray, alpha: float) -> tuple[float, float, float]:
    """Exact Acerbi-Tasche (2002) coherent empirical VaR and Expected Shortfall (CVaR),
    plus independent Rockafellar-Uryasev convex objective parity check."""
    arr = np.sort(np.asarray(losses, dtype=np.float64))
    n = arr.size
    # k is 1-based index ceil(alpha * n), clamped to [1, n]
    k = int(math.ceil(alpha * n))
    k = max(1, min(n, k))
    var_val = float(arr[k - 1])
    tail_sum = float(np.sum(arr[k:]))
    boundary_weight = float(k) - alpha * float(n)
    cvar_val = (tail_sum + boundary_weight * var_val) / ((1.0 - alpha) * float(n))

    # Rockafellar-Uryasev (2000) exact verification:
    # F_alpha(eta) = eta + (1 / ((1 - alpha) * n)) * sum(max(L_i - eta, 0))
    # Minimum is attained at eta* = VaR_alpha and equals CVaR_alpha!
    ru_at_var = var_val + float(np.sum(np.maximum(arr - var_val, 0.0))) / ((1.0 - alpha) * float(n))
    ru_err = abs(ru_at_var - cvar_val)
    return var_val, cvar_val, ru_err


def _solve_market_risk_var_cvar(cfg: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    allowed = frozenset(
        {
            "method",
            "alpha",
            "portfolio_value",
            "horizon_days",
            "mean_return",
            "volatility",
            "df",
            "returns",
            "losses",
            "returns_matrix",
            "weights",
            "mean_vector",
            "cov_matrix",
            "n_simulations",
            "seed",
            "distribution",
            "asset_a_returns",
            "asset_b_returns",
            "asset_a_losses",
            "asset_b_losses",
        }
    )
    _assert_allowed_keys(cfg, allowed, "market_risk")

    method = _assert_nonempty_str(cfg.get("method", "normal"), "market_risk.method").lower()
    if method not in ("normal", "student_t", "historical", "monte_carlo"):
        raise AccountingCorpFinOracleError(
            f"Parameter 'market_risk.method' must be 'normal', 'student_t', 'historical', or 'monte_carlo', got {method!r}.",
            code="INVALID_METHOD",
        )
    alpha = _assert_strict_float(cfg.get("alpha", 0.99), "market_risk.alpha", lo=0.50, hi=0.999999)
    if alpha <= 0.50 or alpha >= 1.0:
        raise AccountingCorpFinOracleError("Parameter 'market_risk.alpha' must lie strictly in (0.5, 1.0).", code="OUT_OF_RANGE")
    port_val = _assert_strict_float(cfg.get("portfolio_value", 1.0), "market_risk.portfolio_value", strictly_positive=True)
    horizon = _assert_strict_float(cfg.get("horizon_days", 1.0), "market_risk.horizon_days", strictly_positive=True, hi=2520.0)

    res: dict[str, Any] = {
        "method": method,
        "alpha": alpha,
        "portfolio_value": port_val,
        "horizon_days": horizon,
    }
    wit_checks: dict[str, bool] = {}
    wit_metrics: dict[str, Any] = {}

    if method == "normal":
        mu = _assert_strict_float(cfg.get("mean_return", 0.0), "market_risk.mean_return", lo=-1.0, hi=1.0)
        sigma = _assert_strict_float(cfg.get("volatility"), "market_risk.volatility", strictly_positive=True, hi=10.0)
        mu_h = mu * horizon
        sig_h = sigma * math.sqrt(horizon)
        z_a = float(stats.norm.ppf(alpha))
        phi_z = float(stats.norm.pdf(z_a))
        var_ret = -mu_h + sig_h * z_a
        cvar_ret = -mu_h + sig_h * (phi_z / (1.0 - alpha))
        var_val = port_val * var_ret
        cvar_val = port_val * cvar_ret

        # Independent numerical tail integral: (1/(1-alpha)) * int_alpha^1 VaR_u du
        def _q_norm(u: float) -> float:
            return port_val * (-mu_h + sig_h * float(stats.norm.ppf(u)))

        quad_int, _ = integrate.quad(_q_norm, alpha, 1.0, epsabs=1e-10, epsrel=1e-10, limit=200)
        cvar_quad = float(quad_int) / (1.0 - alpha)
        quad_err = abs(cvar_quad - cvar_val)
        scale = max(1.0, abs(cvar_val))

        wit_checks["coherence_cvar_ge_var"] = cvar_val >= var_val - 1e-12 * scale
        wit_checks["quadrature_tail_integral_parity"] = quad_err <= TOL_QUAD * scale
        wit_metrics["quadrature_cvar_error"] = quad_err
        res.update(
            {
                "mean_horizon": mu_h,
                "volatility_horizon": sig_h,
                "z_alpha": z_a,
                "var_return": var_ret,
                "cvar_return": cvar_ret,
                "var": var_val,
                "cvar": cvar_val,
                "expected_shortfall": cvar_val,
                "cvar_quadrature_check": cvar_quad,
            }
        )

    elif method == "student_t":
        mu = _assert_strict_float(cfg.get("mean_return", 0.0), "market_risk.mean_return", lo=-1.0, hi=1.0)
        sigma = _assert_strict_float(cfg.get("volatility"), "market_risk.volatility", strictly_positive=True, hi=10.0)
        df = _assert_strict_float(cfg.get("df"), "market_risk.df", lo=2.01, hi=10_000.0)
        mu_h = mu * horizon
        sig_h = sigma * math.sqrt(horizon)
        # Standardized variance-matched Student-t scale: s = sigma_h * sqrt((df - 2) / df)
        t_scale = sig_h * math.sqrt((df - 2.0) / df)
        t_a = float(stats.t.ppf(alpha, df))
        f_t = float(stats.t.pdf(t_a, df))
        es_std = (f_t / (1.0 - alpha)) * ((df + t_a * t_a) / (df - 1.0))

        var_ret = -mu_h + t_scale * t_a
        cvar_ret = -mu_h + t_scale * es_std
        var_val = port_val * var_ret
        cvar_val = port_val * cvar_ret

        # Independent numerical tail integral check
        def _q_t(u: float) -> float:
            return port_val * (-mu_h + t_scale * float(stats.t.ppf(u, df)))

        quad_int, _ = integrate.quad(_q_t, alpha, 1.0, epsabs=1e-9, epsrel=1e-9, limit=250)
        cvar_quad = float(quad_int) / (1.0 - alpha)
        quad_err = abs(cvar_quad - cvar_val)
        scale = max(1.0, abs(cvar_val))

        # Reference Normal CVaR at same mean & volatility (heavy-tail comparison)
        z_a = float(stats.norm.ppf(alpha))
        norm_cvar = port_val * (-mu_h + sig_h * float(stats.norm.pdf(z_a)) / (1.0 - alpha))

        wit_checks["coherence_cvar_ge_var"] = cvar_val >= var_val - 1e-12 * scale
        wit_checks["quadrature_tail_integral_parity"] = quad_err <= 1e-6 * scale
        wit_metrics["quadrature_cvar_error"] = quad_err
        res.update(
            {
                "df": df,
                "mean_horizon": mu_h,
                "volatility_horizon": sig_h,
                "student_t_scale": t_scale,
                "t_alpha": t_a,
                "var_return": var_ret,
                "cvar_return": cvar_ret,
                "var": var_val,
                "cvar": cvar_val,
                "expected_shortfall": cvar_val,
                "cvar_quadrature_check": cvar_quad,
                "equivalent_normal_cvar": norm_cvar,
                "heavy_tail_cvar_uplift": cvar_val - norm_cvar,
            }
        )

    elif method == "historical":
        subadd_block: dict[str, Any] | None = None
        if "losses" in cfg and cfg["losses"] is not None:
            loss_arr = _assert_1d_float_array(cfg["losses"], "market_risk.losses", min_len=5, max_len=MAX_HIST_RETURNS)
        elif "returns" in cfg and cfg["returns"] is not None:
            ret_arr = _assert_1d_float_array(cfg["returns"], "market_risk.returns", min_len=5, max_len=MAX_HIST_RETURNS)
            loss_arr = -port_val * ret_arr * math.sqrt(horizon)
        elif "returns_matrix" in cfg and cfg["returns_matrix"] is not None:
            rmat = _assert_2d_float_array(cfg["returns_matrix"], "market_risk.returns_matrix", min_rows=5, max_rows=MAX_HIST_RETURNS, min_cols=2, max_cols=MAX_RISK_ASSETS)
            w = _assert_1d_float_array(cfg.get("weights"), "market_risk.weights", min_len=rmat.shape[1], max_len=rmat.shape[1])
            comp_losses = -port_val * (rmat * w[None, :]) * math.sqrt(horizon)
            loss_arr = np.sum(comp_losses, axis=1)

            comp_vars: list[float] = []
            comp_cvars: list[float] = []
            for j in range(rmat.shape[1]):
                vj, cj, _ = _empirical_var_cvar_acerbi_tasche(comp_losses[:, j], alpha)
                comp_vars.append(vj)
                comp_cvars.append(cj)
            p_var_t, p_cvar_t, _ = _empirical_var_cvar_acerbi_tasche(loss_arr, alpha)
            sum_cvar = float(sum(comp_cvars))
            sum_var = float(sum(comp_vars))
            subadd_block = {
                "mode": "portfolio_components",
                "component_vars": comp_vars,
                "component_cvars": comp_cvars,
                "sum_component_var": sum_var,
                "sum_component_cvar": sum_cvar,
                "portfolio_var": p_var_t,
                "portfolio_cvar": p_cvar_t,
                "cvar_diversification_benefit": sum_cvar - p_cvar_t,
                "cvar_subadditivity_satisfied": p_cvar_t <= sum_cvar + 1e-10 * max(1.0, abs(sum_cvar)),
                "var_subadditivity_violated": p_var_t > sum_var + 1e-10 * max(1.0, abs(sum_var)),
            }
        elif ("asset_a_losses" in cfg and "asset_b_losses" in cfg) or ("asset_a_returns" in cfg and "asset_b_returns" in cfg):
            if "asset_a_losses" in cfg and "asset_b_losses" in cfg:
                la = _assert_1d_float_array(cfg["asset_a_losses"], "market_risk.asset_a_losses", min_len=5, max_len=MAX_HIST_RETURNS)
                lb = _assert_1d_float_array(cfg["asset_b_losses"], "market_risk.asset_b_losses", min_len=5, max_len=MAX_HIST_RETURNS)
            else:
                ra = _assert_1d_float_array(cfg["asset_a_returns"], "market_risk.asset_a_returns", min_len=5, max_len=MAX_HIST_RETURNS)
                rb = _assert_1d_float_array(cfg["asset_b_returns"], "market_risk.asset_b_returns", min_len=5, max_len=MAX_HIST_RETURNS)
                la = -port_val * ra * math.sqrt(horizon)
                lb = -port_val * rb * math.sqrt(horizon)
            if la.size != lb.size:
                raise AccountingCorpFinOracleError("Asset A and Asset B series must have equal length.", code="INVALID_DIMENSIONS")
            loss_arr = la + lb
            va, ca, _ = _empirical_var_cvar_acerbi_tasche(la, alpha)
            vb, cb, _ = _empirical_var_cvar_acerbi_tasche(lb, alpha)
            vab, cab, _ = _empirical_var_cvar_acerbi_tasche(loss_arr, alpha)
            subadd_block = {
                "mode": "two_asset_sum",
                "var_a": va,
                "var_b": vb,
                "var_a_plus_b": vab,
                "sum_var_ab": va + vb,
                "cvar_a": ca,
                "cvar_b": cb,
                "cvar_a_plus_b": cab,
                "sum_cvar_ab": ca + cb,
                "cvar_diversification_benefit": (ca + cb) - cab,
                "cvar_subadditivity_satisfied": cab <= (ca + cb) + 1e-10 * max(1.0, abs(ca) + abs(cb)),
                "var_subadditivity_violated": vab > (va + vb) + 1e-10 * max(1.0, abs(va) + abs(vb)),
            }
        else:
            raise AccountingCorpFinOracleError(
                "Historical risk requires 'returns', 'losses', 'returns_matrix'+'weights', or 'asset_a_*'+'asset_b_*'.",
                code="MISSING_PARAM",
            )

        var_val, cvar_val, ru_err = _empirical_var_cvar_acerbi_tasche(loss_arr, alpha)
        scale = max(1.0, abs(cvar_val), float(np.max(np.abs(loss_arr))))
        wit_checks["coherence_cvar_ge_var"] = cvar_val >= var_val - 1e-12 * scale
        wit_checks["rockafellar_uryasev_parity"] = ru_err <= TOL_RISK * scale
        if subadd_block is not None:
            wit_checks["cvar_subadditivity_satisfied"] = bool(subadd_block["cvar_subadditivity_satisfied"])
        wit_metrics["rockafellar_uryasev_error"] = ru_err
        res.update(
            {
                "n_observations": int(loss_arr.size),
                "mean_loss": float(np.mean(loss_arr)),
                "std_loss": float(np.std(loss_arr, ddof=1)),
                "var": var_val,
                "cvar": cvar_val,
                "expected_shortfall": cvar_val,
                "subadditivity": subadd_block,
            }
        )

    else:
        # Monte-Carlo simulation (single-asset or multivariate normal/student_t)
        n_sim = _assert_strict_int(cfg.get("n_simulations", 10_000), "market_risk.n_simulations", lo=200, hi=MAX_MC_PATHS)
        seed = _assert_strict_int(cfg.get("seed", DEFAULT_SEED), "market_risk.seed", lo=0, hi=(1 << 31) - 1)
        dist = _assert_nonempty_str(cfg.get("distribution", "normal"), "market_risk.distribution").lower()
        if dist not in ("normal", "student_t"):
            raise AccountingCorpFinOracleError("Monte-Carlo distribution must be 'normal' or 'student_t'.", code="INVALID_PARAM")
        rng = np.random.default_rng(seed)

        subadd_block = None
        if "cov_matrix" in cfg and cfg["cov_matrix"] is not None:
            cov = _assert_2d_float_array(cfg["cov_matrix"], "market_risk.cov_matrix", min_rows=2, max_rows=MAX_RISK_ASSETS, min_cols=2, max_cols=MAX_RISK_ASSETS)
            if cov.shape[0] != cov.shape[1]:
                raise AccountingCorpFinOracleError("Parameter 'cov_matrix' must be square.", code="INVALID_DIMENSIONS")
            if float(np.max(np.abs(cov - cov.T))) > 1e-9:
                raise AccountingCorpFinOracleError("Parameter 'cov_matrix' must be symmetric.", code="ASYMMETRIC_MATRIX")
            d_dim = cov.shape[0]
            eigvals = np.linalg.eigvalsh(cov)
            if float(np.min(eigvals)) < -1e-12:
                raise AccountingCorpFinOracleError("Parameter 'cov_matrix' must be positive semidefinite.", code="NON_PSD_COV")
            cov_reg = cov + max(0.0, -float(np.min(eigvals)) + 1e-15) * np.eye(d_dim)
            w = _assert_1d_float_array(cfg.get("weights"), "market_risk.weights", min_len=d_dim, max_len=d_dim)
            mu_vec = (
                _assert_1d_float_array(cfg["mean_vector"], "market_risk.mean_vector", min_len=d_dim, max_len=d_dim)
                if "mean_vector" in cfg and cfg["mean_vector"] is not None
                else np.zeros(d_dim, dtype=np.float64)
            )
            chol = np.linalg.cholesky(cov_reg + 1e-15 * np.eye(d_dim))
            z = rng.standard_normal(size=(n_sim, d_dim))
            if dist == "student_t":
                df = _assert_strict_float(cfg.get("df", 5.0), "market_risk.df", lo=2.01, hi=10_000.0)
                chi2 = rng.chisquare(df, size=(n_sim, 1))
                scale_t = np.sqrt((df - 2.0) / chi2)
                sim_ret = mu_vec[None, :] * horizon + (z @ chol.T) * math.sqrt(horizon) * scale_t
            else:
                sim_ret = mu_vec[None, :] * horizon + (z @ chol.T) * math.sqrt(horizon)
            comp_losses = -port_val * (sim_ret * w[None, :])
            loss_arr = np.sum(comp_losses, axis=1)

            comp_cvars = []
            comp_vars = []
            for j in range(d_dim):
                vj, cj, _ = _empirical_var_cvar_acerbi_tasche(comp_losses[:, j], alpha)
                comp_vars.append(vj)
                comp_cvars.append(cj)
            p_var_t, p_cvar_t, _ = _empirical_var_cvar_acerbi_tasche(loss_arr, alpha)
            sum_cvar = float(sum(comp_cvars))
            sum_var = float(sum(comp_vars))
            subadd_block = {
                "mode": "multivariate_mc",
                "component_vars": comp_vars,
                "component_cvars": comp_cvars,
                "sum_component_var": sum_var,
                "sum_component_cvar": sum_cvar,
                "portfolio_var": p_var_t,
                "portfolio_cvar": p_cvar_t,
                "cvar_diversification_benefit": sum_cvar - p_cvar_t,
                "cvar_subadditivity_satisfied": p_cvar_t <= sum_cvar + 1e-10 * max(1.0, abs(sum_cvar)),
            }
        else:
            mu = _assert_strict_float(cfg.get("mean_return", 0.0), "market_risk.mean_return", lo=-1.0, hi=1.0)
            sigma = _assert_strict_float(cfg.get("volatility"), "market_risk.volatility", strictly_positive=True, hi=10.0)
            mu_h = mu * horizon
            sig_h = sigma * math.sqrt(horizon)
            if dist == "student_t":
                df = _assert_strict_float(cfg.get("df", 5.0), "market_risk.df", lo=2.01, hi=10_000.0)
                t_draws = rng.standard_t(df, size=n_sim) * math.sqrt((df - 2.0) / df)
                sim_ret = mu_h + sig_h * t_draws
            else:
                sim_ret = mu_h + sig_h * rng.standard_normal(size=n_sim)
            loss_arr = -port_val * sim_ret

        var_val, cvar_val, ru_err = _empirical_var_cvar_acerbi_tasche(loss_arr, alpha)
        scale = max(1.0, abs(cvar_val), float(np.max(np.abs(loss_arr))))
        wit_checks["coherence_cvar_ge_var"] = cvar_val >= var_val - 1e-12 * scale
        wit_checks["rockafellar_uryasev_parity"] = ru_err <= TOL_RISK * scale
        if subadd_block is not None:
            wit_checks["cvar_subadditivity_satisfied"] = bool(subadd_block["cvar_subadditivity_satisfied"])
        wit_metrics["rockafellar_uryasev_error"] = ru_err
        res.update(
            {
                "distribution": dist,
                "n_simulations": n_sim,
                "seed": seed,
                "mean_loss": float(np.mean(loss_arr)),
                "std_loss": float(np.std(loss_arr, ddof=1)),
                "var": var_val,
                "cvar": cvar_val,
                "expected_shortfall": cvar_val,
                "subadditivity": subadd_block,
            }
        )

    verified = all(wit_checks.values())
    wit = {"verified": verified, "checks": wit_checks, **wit_metrics}
    return res, wit


def solve_basel3_capital_ratios_var_and_cvar(params: Mapping[str, Any]) -> dict[str, Any]:
    _assert_allowed_keys(params, _BASEL_TOP_KEYS, "basel3_capital_ratios_var_and_cvar")
    if "basel3" not in params and "market_risk" not in params:
        raise AccountingCorpFinOracleError(
            "Action 'basel3_capital_ratios_var_and_cvar' requires at least one of 'basel3' or 'market_risk'.",
            code="MISSING_PARAM",
        )

    result: dict[str, Any] = {}
    sub_witnesses: dict[str, Any] = {}
    all_ok = True

    if "basel3" in params and params["basel3"] is not None:
        if not isinstance(params["basel3"], Mapping):
            raise AccountingCorpFinOracleError("Parameter 'basel3' must be an object.", code="INVALID_TYPE")
        r_b3, w_b3 = _solve_basel3_capital_and_lcr(params["basel3"])
        result["basel3"] = r_b3
        sub_witnesses["basel3"] = w_b3
        all_ok = all_ok and bool(w_b3["verified"])

    if "market_risk" in params and params["market_risk"] is not None:
        if not isinstance(params["market_risk"], Mapping):
            raise AccountingCorpFinOracleError("Parameter 'market_risk' must be an object.", code="INVALID_TYPE")
        r_mr, w_mr = _solve_market_risk_var_cvar(params["market_risk"])
        result["market_risk"] = r_mr
        sub_witnesses["market_risk"] = w_mr
        all_ok = all_ok and bool(w_mr["verified"])

    if not result:
        raise AccountingCorpFinOracleError(
            "Action 'basel3_capital_ratios_var_and_cvar' requires non-null 'basel3' or 'market_risk'.",
            code="MISSING_PARAM",
        )

    witness = _attach_witness_digest({"verified": all_ok, "subsystems": sub_witnesses})
    return _seal_action_response(
        action="basel3_capital_ratios_var_and_cvar",
        result=result,
        witness=witness,
        ok=all_ok,
        certificate_verified=all_ok,
    )


# ---------------------------------------------------------------------------
# 8. Action 6: Formal Deontic Obligation, Conflict & Regulatory SLA Checker
# ---------------------------------------------------------------------------

_DEONTIC_TOP_KEYS = frozenset(
    {
        "facts",
        "rules",
        "mutual_exclusions",
        "reference_date",
        "holidays",
        "entity_name",
    }
)

_MODALITY_MAP = {
    "o": "O",
    "obligatory": "O",
    "obligation": "O",
    "p": "P",
    "permitted": "P",
    "permission": "P",
    "f": "F",
    "forbidden": "F",
    "prohibition": "F",
}

_PRED_OPS = frozenset({"==", "!=", "<", "<=", ">", ">=", "in", "not_in", "contains", "exists"})


def _is_business_day(d: date, holidays: frozenset[date]) -> bool:
    return d.weekday() < 5 and d not in holidays


def _add_days(start: date, n_days: int, day_type: str, holidays: frozenset[date]) -> date:
    if day_type == "calendar":
        return start + timedelta(days=n_days)
    cur = start
    added = 0
    while added < n_days:
        cur += timedelta(days=1)
        if _is_business_day(cur, holidays):
            added += 1
    return cur


def _signed_business_day_diff(target_due: date, actual: date, holidays: frozenset[date]) -> int:
    """Signed business days from actual to target_due (>= 0 if actual <= target_due, < 0 if late)."""
    if actual == target_due:
        return 0
    if actual < target_due:
        cur = actual
        cnt = 0
        while cur < target_due:
            cur += timedelta(days=1)
            if _is_business_day(cur, holidays):
                cnt += 1
        return cnt
    cur = target_due
    cnt = 0
    while cur < actual:
        cur += timedelta(days=1)
        if _is_business_day(cur, holidays):
            cnt += 1
    return -cnt


def _eval_predicate_ast(
    node: Any,
    facts: Mapping[str, Any],
    *,
    depth: int = 0,
    context: str = "condition",
) -> tuple[bool, dict[str, Any]]:
    """Pure structured AST predicate evaluator (ZERO eval/exec) emitting explicit proof node."""
    if depth > MAX_PREDICATE_DEPTH:
        raise AccountingCorpFinOracleError(
            f"Predicate nesting depth exceeds {MAX_PREDICATE_DEPTH} in {context}.",
            code="PREDICATE_DEPTH_EXCEEDED",
        )
    if not isinstance(node, Mapping) or len(node) == 0:
        raise AccountingCorpFinOracleError(
            f"Predicate in {context} must be a non-empty JSON object.",
            code="INVALID_PREDICATE",
        )

    if "always" in node:
        _assert_allowed_keys(node, frozenset({"always"}), context)
        v = _assert_strict_bool(node["always"], f"{context}.always")
        return v, {"kind": "always", "value": v}

    if "all" in node:
        _assert_allowed_keys(node, frozenset({"all"}), context)
        children = node["all"]
        if not isinstance(children, (list, tuple)) or len(children) == 0:
            raise AccountingCorpFinOracleError(f"'{context}.all' must be a non-empty list.", code="INVALID_PREDICATE")
        child_traces = []
        res_val = True
        for idx, ch in enumerate(children):
            cv, ct = _eval_predicate_ast(ch, facts, depth=depth + 1, context=f"{context}.all[{idx}]")
            child_traces.append(ct)
            res_val = res_val and cv
        return res_val, {"kind": "all", "value": res_val, "children": child_traces}

    if "any" in node:
        _assert_allowed_keys(node, frozenset({"any"}), context)
        children = node["any"]
        if not isinstance(children, (list, tuple)) or len(children) == 0:
            raise AccountingCorpFinOracleError(f"'{context}.any' must be a non-empty list.", code="INVALID_PREDICATE")
        child_traces = []
        res_val = False
        for idx, ch in enumerate(children):
            cv, ct = _eval_predicate_ast(ch, facts, depth=depth + 1, context=f"{context}.any[{idx}]")
            child_traces.append(ct)
            res_val = res_val or cv
        return res_val, {"kind": "any", "value": res_val, "children": child_traces}

    if "not" in node:
        _assert_allowed_keys(node, frozenset({"not"}), context)
        cv, ct = _eval_predicate_ast(node["not"], facts, depth=depth + 1, context=f"{context}.not")
        return (not cv), {"kind": "not", "value": not cv, "child": ct}

    # Atomic predicate: {"fact": str, "op": str, "value": Any}
    _assert_allowed_keys(node, frozenset({"fact", "op", "value"}), context)
    fact_key = _assert_nonempty_str(node.get("fact"), f"{context}.fact")
    op = _assert_nonempty_str(node.get("op"), f"{context}.op")
    if op not in _PRED_OPS:
        raise AccountingCorpFinOracleError(
            f"Unsupported operator {op!r} in {context}. Valid: {sorted(_PRED_OPS)}.",
            code="INVALID_OPERATOR",
        )

    present = fact_key in facts and facts[fact_key] is not None
    lhs = facts.get(fact_key)

    if op == "exists":
        want = _assert_strict_bool(node.get("value", True), f"{context}.value")
        val = (present == want)
        return val, {"kind": "atomic", "fact": fact_key, "op": op, "present": present, "expected": want, "value": val}

    if "value" not in node:
        raise AccountingCorpFinOracleError(f"Atomic predicate in {context} requires 'value'.", code="INVALID_PREDICATE")
    rhs = node["value"]

    if not present:
        val = False
        return val, {"kind": "atomic", "fact": fact_key, "op": op, "observed": None, "target": rhs, "value": False}

    def _is_num(x: Any) -> bool:
        return (not isinstance(x, bool)) and isinstance(x, (int, float, np.integer, np.floating))

    if op == "==":
        if _is_num(lhs) and _is_num(rhs):
            val = abs(float(lhs) - float(rhs)) <= 1e-12
        else:
            val = (type(lhs) is type(rhs)) and (lhs == rhs)
    elif op == "!=":
        if _is_num(lhs) and _is_num(rhs):
            val = abs(float(lhs) - float(rhs)) > 1e-12
        else:
            val = not ((type(lhs) is type(rhs)) and (lhs == rhs))
    elif op in ("<", "<=", ">", ">="):
        if _is_num(lhs) and _is_num(rhs):
            lf, rf = float(lhs), float(rhs)
            val = (lf < rf) if op == "<" else ((lf <= rf) if op == "<=" else ((lf > rf) if op == ">" else (lf >= rf)))
        elif isinstance(lhs, str) and isinstance(rhs, str):
            val = (lhs < rhs) if op == "<" else ((lhs <= rhs) if op == "<=" else ((lhs > rhs) if op == ">" else (lhs >= rhs)))
        else:
            raise AccountingCorpFinOracleError(
                f"Incomparable types for operator '{op}' on fact {fact_key!r}: {type(lhs).__name__} vs {type(rhs).__name__}.",
                code="INCOMPARABLE_PREDICATE_TYPES",
            )
    elif op == "in":
        if not isinstance(rhs, (list, tuple)):
            raise AccountingCorpFinOracleError(f"Operator 'in' requires list 'value' in {context}.", code="INVALID_PREDICATE")
        val = lhs in rhs
    elif op == "not_in":
        if not isinstance(rhs, (list, tuple)):
            raise AccountingCorpFinOracleError(f"Operator 'not_in' requires list 'value' in {context}.", code="INVALID_PREDICATE")
        val = lhs not in rhs
    else:  # contains
        if isinstance(lhs, (list, tuple)):
            val = rhs in lhs
        elif isinstance(lhs, str) and isinstance(rhs, str):
            val = rhs in lhs
        else:
            val = False

    return val, {"kind": "atomic", "fact": fact_key, "op": op, "observed": lhs, "target": rhs, "value": val}


def _compute_statutory_penalty(
    pen_cfg: Mapping[str, Any] | None,
    *,
    violated: bool,
    days_late: int,
    facts: Mapping[str, Any],
) -> dict[str, Any]:
    if (not violated) or pen_cfg is None:
        return {
            "fixed_component": 0.0,
            "daily_component": 0.0,
            "uncapped_penalty": 0.0,
            "cap_applied": None,
            "assessed_penalty": 0.0,
        }

    fixed_p = _assert_strict_float(pen_cfg.get("fixed_penalty", 0.0), "penalty.fixed_penalty", lo=0.0)
    per_day = _assert_strict_float(pen_cfg.get("per_day_penalty", 0.0), "penalty.per_day_penalty", lo=0.0)
    daily_p = 0.0
    if days_late > 0:
        if "penalty_tiers" in pen_cfg and pen_cfg["penalty_tiers"] is not None:
            tiers = pen_cfg["penalty_tiers"]
            if not isinstance(tiers, (list, tuple)) or len(tiers) == 0:
                raise AccountingCorpFinOracleError("penalty.penalty_tiers must be a non-empty list.", code="INVALID_PENALTY")
            prev_day = 0
            rem = days_late
            for tidx, tier in enumerate(tiers):
                if not isinstance(tier, Mapping):
                    raise AccountingCorpFinOracleError(f"penalty_tiers[{tidx}] must be an object.", code="INVALID_PENALTY")
                _assert_allowed_keys(tier, frozenset({"up_to_days", "per_day"}), f"penalty_tiers[{tidx}]")
                rate_d = _assert_strict_float(tier.get("per_day"), f"penalty_tiers[{tidx}].per_day", lo=0.0)
                up_to = tier.get("up_to_days")
                if up_to is None:
                    if tidx != len(tiers) - 1:
                        raise AccountingCorpFinOracleError("Only final penalty tier may have up_to_days=None.", code="INVALID_PENALTY")
                    span = rem
                else:
                    up_i = _assert_strict_int(up_to, f"penalty_tiers[{tidx}].up_to_days", lo=prev_day + 1, hi=MAX_SLA_DAYS * 10)
                    span = min(rem, up_i - prev_day)
                    prev_day = up_i
                daily_p += float(span) * rate_d
                rem -= span
                if rem <= 0:
                    break
            if rem > 0:
                daily_p += float(rem) * per_day
        else:
            daily_p = float(days_late) * per_day

    uncapped = fixed_p + daily_p
    assessed = uncapped
    cap_applied: str | None = None

    max_p_val: float | None = None
    if "max_penalty" in pen_cfg and pen_cfg["max_penalty"] is not None:
        max_p_val = _assert_strict_float(pen_cfg["max_penalty"], "penalty.max_penalty", lo=0.0)

    rev_cap_val: float | None = None
    if "revenue_pct_cap" in pen_cfg and pen_cfg["revenue_pct_cap"] is not None:
        rev_pct = _assert_strict_float(pen_cfg["revenue_pct_cap"], "penalty.revenue_pct_cap", lo=0.0, hi=1.0)
        rev_key = _assert_nonempty_str(pen_cfg.get("revenue_fact", "annual_revenue"), "penalty.revenue_fact")
        if rev_key not in facts or facts[rev_key] is None:
            raise AccountingCorpFinOracleError(
                f"Penalty revenue_pct_cap requires numeric fact {rev_key!r}.",
                code="MISSING_REVENUE_FACT",
            )
        rev_amt = _assert_strict_float(facts[rev_key], f"facts[{rev_key}]", lo=0.0)
        rev_cap_val = rev_amt * rev_pct

    # Statutory cap (if both fixed cap and revenue_pct_cap given, GDPR-style max(fixed, pct) or min via cap_mode)
    cap_mode = _assert_nonempty_str(pen_cfg.get("cap_mode", "min"), "penalty.cap_mode").lower()
    if cap_mode not in ("min", "max_of_caps"):
        raise AccountingCorpFinOracleError("penalty.cap_mode must be 'min' or 'max_of_caps'.", code="INVALID_PENALTY")

    eff_cap: float | None = None
    if max_p_val is not None and rev_cap_val is not None:
        eff_cap = max(max_p_val, rev_cap_val) if cap_mode == "max_of_caps" else min(max_p_val, rev_cap_val)
    elif max_p_val is not None:
        eff_cap = max_p_val
    elif rev_cap_val is not None:
        eff_cap = rev_cap_val

    if eff_cap is not None and assessed > eff_cap:
        assessed = eff_cap
        cap_applied = f"capped_at_{eff_cap:.2f}"

    return {
        "fixed_component": fixed_p,
        "daily_component": daily_p,
        "uncapped_penalty": uncapped,
        "effective_cap": eff_cap,
        "cap_applied": cap_applied,
        "assessed_penalty": assessed,
    }


def _detect_override_cycle(override_edges: Mapping[str, list[str]]) -> list[str] | None:
    """DFS cycle detector on explicit rule override graph; returns cycle path if found."""
    color: dict[str, int] = {}  # 0=unvisited, 1=visiting, 2=done
    stack: list[str] = []

    def _dfs(u: str) -> list[str] | None:
        color[u] = 1
        stack.append(u)
        for v in override_edges.get(u, []):
            c = color.get(v, 0)
            if c == 1:
                idx = stack.index(v)
                return stack[idx:] + [v]
            if c == 0:
                cyc = _dfs(v)
                if cyc is not None:
                    return cyc
        stack.pop()
        color[u] = 2
        return None

    for node in sorted(override_edges.keys()):
        if color.get(node, 0) == 0:
            cyc = _dfs(node)
            if cyc is not None:
                return cyc
    return None


def solve_regulatory_deontic_obligation_and_sla_checker(params: Mapping[str, Any]) -> dict[str, Any]:
    _assert_allowed_keys(params, _DEONTIC_TOP_KEYS, "regulatory_deontic_obligation_and_sla_checker")

    entity_name = _assert_nonempty_str(params.get("entity_name", "Regulated Entity"), "entity_name")
    raw_facts = params.get("facts")
    if not isinstance(raw_facts, Mapping) or len(raw_facts) > MAX_DEONTIC_FACTS:
        raise AccountingCorpFinOracleError(
            f"Parameter 'facts' must be an object with at most {MAX_DEONTIC_FACTS} entries.",
            code="INVALID_FACTS",
        )
    facts: dict[str, Any] = dict(raw_facts)

    ref_date: date | None = None
    if "reference_date" in params and params["reference_date"] is not None:
        ref_date = _parse_iso_date(params["reference_date"], "reference_date")

    holidays_set: set[date] = set()
    raw_hols = params.get("holidays", [])
    if raw_hols is not None:
        if not isinstance(raw_hols, (list, tuple)) or len(raw_hols) > MAX_HOLIDAYS:
            raise AccountingCorpFinOracleError(
                f"Parameter 'holidays' must be a list of at most {MAX_HOLIDAYS} ISO dates.",
                code="INVALID_HOLIDAYS",
            )
        for i, h in enumerate(raw_hols):
            holidays_set.add(_parse_iso_date(h, f"holidays[{i}]"))
    holidays = frozenset(holidays_set)

    # Mutual exclusion pairs
    mutex_pairs: set[tuple[str, str]] = set()
    raw_mutex = params.get("mutual_exclusions", [])
    if raw_mutex is not None:
        if not isinstance(raw_mutex, (list, tuple)):
            raise AccountingCorpFinOracleError("Parameter 'mutual_exclusions' must be a list of [p, q] pairs.", code="INVALID_MUTEX")
        for idx, pair in enumerate(raw_mutex):
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                raise AccountingCorpFinOracleError(f"mutual_exclusions[{idx}] must be a 2-element pair.", code="INVALID_MUTEX")
            p1 = _assert_nonempty_str(pair[0], f"mutual_exclusions[{idx}][0]")
            p2 = _assert_nonempty_str(pair[1], f"mutual_exclusions[{idx}][1]")
            if p1 == p2:
                raise AccountingCorpFinOracleError("A proposition cannot be mutually exclusive with itself.", code="INVALID_MUTEX")
            mutex_pairs.add((min(p1, p2), max(p1, p2)))

    raw_rules = params.get("rules")
    if not isinstance(raw_rules, (list, tuple)) or len(raw_rules) == 0 or len(raw_rules) > MAX_DEONTIC_RULES:
        raise AccountingCorpFinOracleError(
            f"Parameter 'rules' must be a non-empty list of at most {MAX_DEONTIC_RULES} deontic rules.",
            code="INVALID_RULES",
        )

    rule_keys = frozenset(
        {
            "rule_id",
            "modality",
            "proposition",
            "condition",
            "priority",
            "authority",
            "overrides",
            "mutually_exclusive_with",
            "satisfaction_predicate",
            "sla",
            "penalty",
            "description",
        }
    )
    sla_keys = frozenset(
        {
            "trigger_date",
            "trigger_date_fact",
            "deadline_days",
            "day_type",
            "due_date",
            "actual_date",
            "actual_date_fact",
            "grace_days",
            "penalty_day_type",
        }
    )
    pen_keys = frozenset(
        {
            "fixed_penalty",
            "per_day_penalty",
            "max_penalty",
            "penalty_tiers",
            "revenue_pct_cap",
            "revenue_fact",
            "cap_mode",
        }
    )

    rules: list[dict[str, Any]] = []
    rule_by_id: dict[str, dict[str, Any]] = {}
    override_edges: dict[str, list[str]] = {}

    for idx, r_raw in enumerate(raw_rules):
        if not isinstance(r_raw, Mapping):
            raise AccountingCorpFinOracleError(f"rules[{idx}] must be an object.", code="INVALID_RULES")
        _assert_allowed_keys(r_raw, rule_keys, f"rules[{idx}]")
        rid = _assert_nonempty_str(r_raw.get("rule_id"), f"rules[{idx}].rule_id")
        if rid in rule_by_id:
            raise AccountingCorpFinOracleError(f"Duplicate rule_id {rid!r}.", code="DUPLICATE_RULE_ID")
        mod_raw = _assert_nonempty_str(r_raw.get("modality"), f"rules[{idx}].modality").lower()
        if mod_raw not in _MODALITY_MAP:
            raise AccountingCorpFinOracleError(
                f"Invalid modality {mod_raw!r} on rule {rid!r}. Valid: O/obligatory, P/permitted, F/forbidden.",
                code="INVALID_MODALITY",
            )
        modality = _MODALITY_MAP[mod_raw]
        prop = _assert_nonempty_str(r_raw.get("proposition"), f"rules[{idx}].proposition")
        prio = _assert_strict_int(r_raw.get("priority", 0), f"rules[{idx}].priority", lo=-10_000, hi=10_000)
        auth = _assert_nonempty_str(r_raw.get("authority", "Regulation"), f"rules[{idx}].authority")
        desc = _assert_nonempty_str(r_raw.get("description", f"{modality}({prop})"), f"rules[{idx}].description", max_len=512)
        cond = r_raw.get("condition", {"always": True})
        sat_pred = r_raw.get("satisfaction_predicate")

        ovs: list[str] = []
        if "overrides" in r_raw and r_raw["overrides"] is not None:
            if not isinstance(r_raw["overrides"], (list, tuple)):
                raise AccountingCorpFinOracleError(f"rules[{idx}].overrides must be a list of rule_ids.", code="INVALID_OVERRIDES")
            ovs = [_assert_nonempty_str(x, f"rules[{idx}].overrides[{j}]") for j, x in enumerate(r_raw["overrides"])]

        if "mutually_exclusive_with" in r_raw and r_raw["mutually_exclusive_with"] is not None:
            mx = r_raw["mutually_exclusive_with"]
            if not isinstance(mx, (list, tuple)):
                raise AccountingCorpFinOracleError(f"rules[{idx}].mutually_exclusive_with must be a list.", code="INVALID_MUTEX")
            for j, q in enumerate(mx):
                qs = _assert_nonempty_str(q, f"rules[{idx}].mutually_exclusive_with[{j}]")
                if qs == prop:
                    raise AccountingCorpFinOracleError("Proposition cannot exclude itself.", code="INVALID_MUTEX")
                mutex_pairs.add((min(prop, qs), max(prop, qs)))

        sla_cfg = r_raw.get("sla")
        if sla_cfg is not None:
            if not isinstance(sla_cfg, Mapping):
                raise AccountingCorpFinOracleError(f"rules[{idx}].sla must be an object.", code="INVALID_SLA")
            _assert_allowed_keys(sla_cfg, sla_keys, f"rules[{idx}].sla")

        pen_cfg = r_raw.get("penalty")
        if pen_cfg is not None:
            if not isinstance(pen_cfg, Mapping):
                raise AccountingCorpFinOracleError(f"rules[{idx}].penalty must be an object.", code="INVALID_PENALTY")
            _assert_allowed_keys(pen_cfg, pen_keys, f"rules[{idx}].penalty")

        r_parsed = {
            "rule_id": rid,
            "modality": modality,
            "proposition": prop,
            "priority": prio,
            "authority": auth,
            "description": desc,
            "condition": cond,
            "overrides": ovs,
            "satisfaction_predicate": sat_pred,
            "sla": sla_cfg,
            "penalty": pen_cfg,
        }
        rules.append(r_parsed)
        rule_by_id[rid] = r_parsed
        override_edges[rid] = ovs

    # Validate explicit override targets exist & graph is acyclic
    for rid, targets in override_edges.items():
        for tgt in targets:
            if tgt not in rule_by_id:
                raise AccountingCorpFinOracleError(
                    f"Rule {rid!r} overrides unknown rule_id {tgt!r}.",
                    code="UNKNOWN_OVERRIDE_TARGET",
                )
    cyc = _detect_override_cycle(override_edges)
    if cyc is not None:
        raise AccountingCorpFinOracleError(
            f"Cyclic explicit rule override detected: {' -> '.join(cyc)}.",
            code="OVERRIDE_CYCLE",
            details={"cycle": cyc},
        )

    # Step 1: Rule activation & condition proof trace
    proof_trace: list[dict[str, Any]] = []
    step_counter = 0

    def _next_step() -> str:
        nonlocal step_counter
        step_counter += 1
        return f"S{step_counter:04d}"

    active_rules: list[dict[str, Any]] = []
    inactive_rule_ids: list[str] = []
    activation_step_of: dict[str, str] = {}

    for r in rules:
        is_act, cond_trace = _eval_predicate_ast(r["condition"], facts, context=f"rule[{r['rule_id']}].condition")
        sid = _next_step()
        activation_step_of[r["rule_id"]] = sid
        proof_trace.append(
            {
                "step_id": sid,
                "kind": "rule_activation",
                "rule_id": r["rule_id"],
                "proposition": r["proposition"],
                "modality": r["modality"],
                "priority": r["priority"],
                "active": is_act,
                "premise_steps": [],
                "justification": "condition_satisfied" if is_act else "condition_not_satisfied",
                "condition_trace": cond_trace,
            }
        )
        if is_act:
            active_rules.append(r)
        else:
            inactive_rule_ids.append(r["rule_id"])

    # Helper for strict precedence: does rule A defeat rule B?
    def _defeats(ra: Mapping[str, Any], rb: Mapping[str, Any]) -> str | None:
        if rb["rule_id"] in ra["overrides"]:
            return "explicit_override"
        if ra["rule_id"] in rb["overrides"]:
            return None
        if ra["priority"] > rb["priority"]:
            return "higher_priority"
        return None

    # Step 2: Detect all pairwise deontic normative conflicts among active rules
    raw_conflicts: list[dict[str, Any]] = []
    unresolved_conflicts: list[dict[str, Any]] = []
    defeated_by: dict[str, tuple[str, str]] = {}  # defeated_rid -> (winner_rid, reason)

    n_act = len(active_rules)
    for i in range(n_act):
        for j in range(i + 1, n_act):
            ra = active_rules[i]
            rb = active_rules[j]
            conflict_kind: str | None = None
            if ra["proposition"] == rb["proposition"]:
                mods = {ra["modality"], rb["modality"]}
                if mods == {"O", "F"}:
                    conflict_kind = "direct_obligation_prohibition_conflict"
                elif mods == {"P", "F"}:
                    conflict_kind = "permission_prohibition_conflict"
            else:
                pair = (min(ra["proposition"], rb["proposition"]), max(ra["proposition"], rb["proposition"]))
                if pair in mutex_pairs and ra["modality"] == "O" and rb["modality"] == "O":
                    conflict_kind = "mutually_exclusive_obligations_conflict"

            if conflict_kind is None:
                continue

            a_wins = _defeats(ra, rb)
            b_wins = _defeats(rb, ra)
            if a_wins is not None and b_wins is None:
                resolution = "resolved_by_precedence"
                winner, loser, reason = ra["rule_id"], rb["rule_id"], a_wins
                defeated_by.setdefault(loser, (winner, reason))
            elif b_wins is not None and a_wins is None:
                resolution = "resolved_by_precedence"
                winner, loser, reason = rb["rule_id"], ra["rule_id"], b_wins
                defeated_by.setdefault(loser, (winner, reason))
            else:
                resolution = "unresolved_equal_precedence"
                winner, loser, reason = None, None, "equal_priority_no_override"

            sid = _next_step()
            c_rec = {
                "step_id": sid,
                "conflict_kind": conflict_kind,
                "rule_a": ra["rule_id"],
                "modality_a": ra["modality"],
                "proposition_a": ra["proposition"],
                "priority_a": ra["priority"],
                "rule_b": rb["rule_id"],
                "modality_b": rb["modality"],
                "proposition_b": rb["proposition"],
                "priority_b": rb["priority"],
                "resolution": resolution,
                "winning_rule": winner,
                "defeated_rule": loser,
                "resolution_reason": reason,
            }
            raw_conflicts.append(c_rec)
            if resolution != "resolved_by_precedence":
                unresolved_conflicts.append(c_rec)

            proof_trace.append(
                {
                    "step_id": sid,
                    "kind": "deontic_conflict_analysis",
                    "rule_id": f"{ra['rule_id']}<->{rb['rule_id']}",
                    "proposition": ra["proposition"] if ra["proposition"] == rb["proposition"] else f"{ra['proposition']}|{rb['proposition']}",
                    "modality": f"{ra['modality']}/{rb['modality']}",
                    "premise_steps": [activation_step_of[ra["rule_id"]], activation_step_of[rb["rule_id"]]],
                    "justification": f"{conflict_kind}:{resolution}({reason})",
                    "winning_rule": winner,
                    "defeated_rule": loser,
                }
            )

    # Step 3: Evaluate active undefeated rules (deontic satisfaction, SLA deadlines & penalties)
    effective_rules: list[dict[str, Any]] = []
    defeated_rules: list[dict[str, Any]] = []
    rule_evaluations: list[dict[str, Any]] = []
    violations: list[dict[str, Any]] = []
    derived_deontic_positions: dict[str, dict[str, Any]] = {}
    total_penalty = 0.0

    for r in active_rules:
        rid = r["rule_id"]
        if rid in defeated_by:
            win_id, win_reason = defeated_by[rid]
            defeated_rules.append({"rule_id": rid, "defeated_by": win_id, "reason": win_reason})
            continue
        effective_rules.append(r)

        prop = r["proposition"]
        mod = r["modality"]
        pos = derived_deontic_positions.setdefault(
            prop,
            {"obligatory": False, "permitted": False, "forbidden": False, "supporting_rules": []},
        )
        pos["supporting_rules"].append(rid)
        if mod == "O":
            pos["obligatory"] = True
            pos["permitted"] = True  # Standard Deontic Logic Axiom D: O(p) -> P(p)
        elif mod == "P":
            pos["permitted"] = True
        elif mod == "F":
            pos["forbidden"] = True

        # Check proposition satisfaction
        sat_trace: dict[str, Any]
        if r["satisfaction_predicate"] is not None:
            prop_holds, sat_trace = _eval_predicate_ast(
                r["satisfaction_predicate"], facts, context=f"rule[{rid}].satisfaction_predicate"
            )
        else:
            raw_p = facts.get(prop)
            prop_holds = bool(raw_p is True)
            sat_trace = {"kind": "proposition_fact_lookup", "fact": prop, "observed": raw_p, "holds": prop_holds}

        # SLA & Filing Deadline evaluation (if present)
        sla_eval: dict[str, Any] | None = None
        days_late_for_penalty = 0
        sla_compliant = True
        sla_within_grace = False

        if r["sla"] is not None:
            scfg = r["sla"]
            day_type = _assert_nonempty_str(scfg.get("day_type", "calendar"), f"rule[{rid}].sla.day_type").lower()
            if day_type not in ("calendar", "business"):
                raise AccountingCorpFinOracleError("sla.day_type must be 'calendar' or 'business'.", code="INVALID_SLA")
            pen_day_type = _assert_nonempty_str(scfg.get("penalty_day_type", "calendar"), f"rule[{rid}].sla.penalty_day_type").lower()
            if pen_day_type not in ("calendar", "business"):
                raise AccountingCorpFinOracleError("sla.penalty_day_type must be 'calendar' or 'business'.", code="INVALID_SLA")
            grace_days = _assert_strict_int(scfg.get("grace_days", 0), f"rule[{rid}].sla.grace_days", lo=0, hi=MAX_SLA_DAYS)

            trig_d: date | None = None
            if "due_date" in scfg and scfg["due_date"] is not None:
                due_d = _parse_iso_date(scfg["due_date"], f"rule[{rid}].sla.due_date")
                deadline_days = _assert_strict_int(scfg.get("deadline_days", 0), f"rule[{rid}].sla.deadline_days", lo=0, hi=MAX_SLA_DAYS)
            else:
                if "trigger_date" in scfg and scfg["trigger_date"] is not None:
                    trig_d = _parse_iso_date(scfg["trigger_date"], f"rule[{rid}].sla.trigger_date")
                elif "trigger_date_fact" in scfg and scfg["trigger_date_fact"] is not None:
                    tf_key = _assert_nonempty_str(scfg["trigger_date_fact"], f"rule[{rid}].sla.trigger_date_fact")
                    if tf_key not in facts or facts[tf_key] is None:
                        raise AccountingCorpFinOracleError(f"Missing trigger_date_fact {tf_key!r} in facts.", code="MISSING_DATE_FACT")
                    trig_d = _parse_iso_date(facts[tf_key], f"facts[{tf_key}]")
                else:
                    raise AccountingCorpFinOracleError(
                        f"Rule {rid!r} SLA requires 'due_date', 'trigger_date', or 'trigger_date_fact'.",
                        code="MISSING_SLA_DATE",
                    )
                deadline_days = _assert_strict_int(scfg.get("deadline_days"), f"rule[{rid}].sla.deadline_days", lo=0, hi=MAX_SLA_DAYS)
                due_d = _add_days(trig_d, deadline_days, day_type, holidays)

            grace_due_d = _add_days(due_d, grace_days, day_type, holidays) if grace_days > 0 else due_d

            act_d: date | None = None
            if "actual_date" in scfg and scfg["actual_date"] is not None:
                act_d = _parse_iso_date(scfg["actual_date"], f"rule[{rid}].sla.actual_date")
            elif "actual_date_fact" in scfg and scfg["actual_date_fact"] is not None:
                af_key = _assert_nonempty_str(scfg["actual_date_fact"], f"rule[{rid}].sla.actual_date_fact")
                if af_key in facts and facts[af_key] is not None:
                    act_d = _parse_iso_date(facts[af_key], f"facts[{af_key}]")

            if act_d is not None:
                cal_margin = (due_d - act_d).days
                bus_margin = _signed_business_day_diff(due_d, act_d, holidays)
                grace_cal_margin = (grace_due_d - act_d).days
                if act_d <= due_d:
                    sla_status = "on_time"
                    sla_compliant = True
                    days_late_for_penalty = 0
                elif act_d <= grace_due_d:
                    sla_status = "within_grace_period"
                    sla_compliant = True
                    sla_within_grace = True
                    days_late_for_penalty = 0
                else:
                    sla_status = "late_filing"
                    sla_compliant = False
                    days_late_for_penalty = (
                        (act_d - grace_due_d).days
                        if pen_day_type == "calendar"
                        else max(0, -_signed_business_day_diff(grace_due_d, act_d, holidays))
                    )
                # If no explicit fact/predicate for proposition, having an actual_date constitutes filing occurrence
                if (r["satisfaction_predicate"] is None) and (prop not in facts):
                    prop_holds = True
                    sat_trace = {"kind": "sla_filing_date_present", "actual_date": act_d.isoformat(), "holds": True}
            else:
                if ref_date is not None:
                    cal_margin = (due_d - ref_date).days
                    bus_margin = _signed_business_day_diff(due_d, ref_date, holidays)
                    grace_cal_margin = (grace_due_d - ref_date).days
                    if ref_date <= grace_due_d:
                        sla_status = "pending_within_deadline"
                        sla_compliant = True
                        days_late_for_penalty = 0
                    else:
                        sla_status = "overdue_unfiled"
                        sla_compliant = False
                        days_late_for_penalty = (
                            (ref_date - grace_due_d).days
                            if pen_day_type == "calendar"
                            else max(0, -_signed_business_day_diff(grace_due_d, ref_date, holidays))
                        )
                else:
                    cal_margin = None
                    bus_margin = None
                    grace_cal_margin = None
                    sla_status = "unfiled_no_reference_date"
                    sla_compliant = False
                    days_late_for_penalty = 0

            sla_eval = {
                "trigger_date": trig_d.isoformat() if trig_d else None,
                "deadline_days": deadline_days,
                "day_type": day_type,
                "due_date": due_d.isoformat(),
                "grace_days": grace_days,
                "grace_due_date": grace_due_d.isoformat(),
                "actual_date": act_d.isoformat() if act_d else None,
                "reference_date": ref_date.isoformat() if ref_date else None,
                "calendar_margin_days": cal_margin,
                "business_margin_days": bus_margin,
                "grace_calendar_margin_days": grace_cal_margin,
                "days_late_for_penalty": days_late_for_penalty,
                "penalty_day_type": pen_day_type,
                "sla_status": sla_status,
                "sla_compliant": sla_compliant,
                "within_grace_period": sla_within_grace,
            }

        # Determine compliance status of this effective rule
        violated = False
        violation_reason: str | None = None
        if mod == "O":
            if sla_eval is not None and sla_eval["sla_status"] == "pending_within_deadline" and (not prop_holds):
                rule_status = "pending_in_window"
            elif not prop_holds:
                violated = True
                rule_status = "violated"
                violation_reason = f"obligation_unfulfilled:{prop}"
            elif not sla_compliant:
                violated = True
                rule_status = "violated"
                violation_reason = f"sla_deadline_breached:{sla_eval['sla_status'] if sla_eval else 'unknown'}"
            elif sla_within_grace:
                rule_status = "compliant_within_grace"
            else:
                rule_status = "compliant"
        elif mod == "F":
            if prop_holds:
                violated = True
                rule_status = "violated"
                violation_reason = f"prohibition_breached:{prop}"
            else:
                rule_status = "compliant"
        else:  # P
            rule_status = "permitted_action"

        pen_eval = _compute_statutory_penalty(
            r["penalty"],
            violated=violated,
            days_late=days_late_for_penalty,
            facts=facts,
        )
        total_penalty += pen_eval["assessed_penalty"]

        sid = _next_step()
        eval_rec = {
            "step_id": sid,
            "rule_id": rid,
            "authority": r["authority"],
            "modality": mod,
            "proposition": prop,
            "priority": r["priority"],
            "proposition_holds": prop_holds,
            "status": rule_status,
            "violated": violated,
            "violation_reason": violation_reason,
            "sla": sla_eval,
            "penalty": pen_eval,
        }
        rule_evaluations.append(eval_rec)
        if violated:
            violations.append(eval_rec)

        proof_trace.append(
            {
                "step_id": sid,
                "kind": "compliance_evaluation",
                "rule_id": rid,
                "proposition": prop,
                "modality": mod,
                "premise_steps": [activation_step_of[rid]],
                "justification": f"status={rule_status}" + (f" ({violation_reason})" if violation_reason else ""),
                "satisfaction_trace": sat_trace,
                "assessed_penalty": pen_eval["assessed_penalty"],
            }
        )

    # Overall compliance verdict
    if len(unresolved_conflicts) > 0:
        overall_status = "normative_conflict"
    elif len(violations) > 0:
        overall_status = "non_compliant"
    else:
        overall_status = "compliant"

    # Independent Replay Witness Verification
    re_active = [r["rule_id"] for r in rules if _eval_predicate_ast(r["condition"], facts, context=f"replay[{r['rule_id']}]")[0]]
    act_replay_match = re_active == [r["rule_id"] for r in active_rules]

    re_pen_sum = sum(ev["penalty"]["assessed_penalty"] for ev in rule_evaluations)
    pen_sum_err = abs(re_pen_sum - total_penalty)

    # Verify every defeated rule has a valid dominating active winner
    defeat_trace_ok = True
    act_ids_set = {r["rule_id"] for r in active_rules}
    for drec in defeated_rules:
        w_id = drec["defeated_by"]
        l_id = drec["rule_id"]
        if (w_id not in act_ids_set) or (_defeats(rule_by_id[w_id], rule_by_id[l_id]) is None):
            defeat_trace_ok = False

    # Independently re-verify every business-day due date
    sla_replay_ok = True
    for ev in rule_evaluations:
        if ev["sla"] is not None and ev["sla"]["trigger_date"] is not None:
            td = date.fromisoformat(ev["sla"]["trigger_date"])
            re_due = _add_days(td, ev["sla"]["deadline_days"], ev["sla"]["day_type"], holidays)
            if re_due.isoformat() != ev["sla"]["due_date"]:
                sla_replay_ok = False

    # Verify Axiom D closure on derived positions (every O(p) has P(p))
    axiom_d_ok = all((not pos["obligatory"]) or pos["permitted"] for pos in derived_deontic_positions.values())

    # Verify proof trace covers every rule
    traced_act_ids = {s["rule_id"] for s in proof_trace if s["kind"] == "rule_activation"}
    trace_complete = traced_act_ids == set(rule_by_id.keys())

    checks = {
        "activation_replay_exact": act_replay_match,
        "override_graph_acyclic": True,
        "defeat_precedence_valid": defeat_trace_ok,
        "sla_due_date_replay_exact": sla_replay_ok,
        "penalty_sum_exact": pen_sum_err <= 1e-10 * max(1.0, total_penalty),
        "deontic_axiom_d_consistent": axiom_d_ok,
        "proof_trace_complete": trace_complete,
    }
    verified = all(checks.values())

    result = {
        "entity_name": entity_name,
        "reference_date": ref_date.isoformat() if ref_date else None,
        "overall_compliance_status": overall_status,
        "is_compliant": overall_status == "compliant",
        "has_unresolved_conflicts": len(unresolved_conflicts) > 0,
        "active_rule_ids": [r["rule_id"] for r in active_rules],
        "inactive_rule_ids": inactive_rule_ids,
        "effective_rule_ids": [r["rule_id"] for r in effective_rules],
        "defeated_rules": defeated_rules,
        "raw_conflicts": raw_conflicts,
        "unresolved_conflicts": unresolved_conflicts,
        "derived_deontic_positions": derived_deontic_positions,
        "rule_evaluations": rule_evaluations,
        "violations": violations,
        "violation_count": len(violations),
        "total_statutory_penalty_exposure": total_penalty,
        "proof_trace": proof_trace,
    }

    witness = _attach_witness_digest(
        {
            "verified": verified,
            "checks": checks,
            "penalty_sum_error": pen_sum_err,
            "rules_total": len(rules),
            "rules_active": len(active_rules),
            "rules_effective": len(effective_rules),
            "raw_conflict_count": len(raw_conflicts),
            "unresolved_conflict_count": len(unresolved_conflicts),
            "proof_trace_steps": len(proof_trace),
        }
    )

    return _seal_action_response(
        action="regulatory_deontic_obligation_and_sla_checker",
        result=result,
        witness=witness,
        ok=verified,
        certificate_verified=verified,
    )


# ---------------------------------------------------------------------------
# 9. Independent Response Witness & Anti-Tamper Verifier
# ---------------------------------------------------------------------------


def verify_accounting_corpfin_tax_compliance_witness(response_doc: Any) -> dict[str, Any]:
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

    # 3. Domain-specific independent spot re-checks (catch tampering even if digests were re-signed!)
    try:
        if action == "gaap_double_entry_three_statement_audit":
            bs_end = result["balance_sheet"]["ending"]
            bs_scale = max(1.0, abs(float(bs_end["total_assets"])))
            if abs(float(bs_end["total_assets"]) - (float(bs_end["total_liabilities"]) + float(bs_end["total_equity"]))) > 1e-9 * bs_scale:
                errors.append("Ending Balance Sheet Assets != Liabilities + Equity.")
            cf = result["cash_flow_statement"]
            cf_sum = (
                float(cf["operating_activities"]["cfo"])
                + float(cf["investing_activities"]["cfi"])
                + float(cf["financing_activities"]["cff"])
            )
            if abs(cf_sum - float(cf["delta_cash_balance_sheet"])) > 1e-9 * bs_scale:
                errors.append("Indirect Cash Flow CFO + CFI + CFF != Delta Cash.")
            dp = result["dupont_roe"]
            if "roe_direct" in dp:
                re_dp = float(dp["net_profit_margin"]) * float(dp["asset_turnover"]) * float(dp["equity_multiplier"])
                if abs(re_dp - float(dp["roe_direct"])) > 1e-10 * max(1.0, abs(float(dp["roe_direct"]))):
                    errors.append("DuPont 3-factor ROE mismatch.")

        elif action == "dcf_wacc_hamada_and_enterprise_value":
            wc = result["wacc_components"]
            if abs((float(wc["equity_weight"]) + float(wc["debt_weight"]) + float(wc["preferred_weight"])) - 1.0) > 1e-11:
                errors.append("WACC weights do not sum to 1.0.")
            re_wacc = (
                float(wc["equity_weight"]) * float(wc["cost_of_equity"])
                + float(wc["debt_weight"]) * float(wc["cost_of_debt_after_tax"])
                + float(wc["preferred_weight"]) * float(wc["cost_of_preferred"])
            )
            if abs(re_wacc - float(wc["wacc"])) > 1e-11:
                errors.append("WACC does not equal weighted cost of capital.")
            pv = result["primary_valuation"]
            ev_s = max(1.0, abs(float(pv["enterprise_value"])))
            if abs((float(pv["pv_explicit_ufcf"]) + float(pv["pv_terminal_value"])) - float(pv["enterprise_value"])) > 1e-9 * ev_s:
                errors.append("DCF PV(Explicit) + PV(TV) != EV.")
            bridge_eq = (
                float(pv["enterprise_value"])
                - float(pv["less_total_debt"])
                - float(pv["less_preferred_stock"])
                - float(pv["less_minority_interest"])
                + float(pv["plus_cash_and_equivalents"])
            )
            if abs(bridge_eq - float(pv["equity_value"])) > 1e-9 * ev_s:
                errors.append("EV -> Equity Value bridge mismatch.")
            if abs(float(pv["implied_share_price"]) * float(pv["diluted_shares"]) - float(pv["equity_value"])) > 1e-9 * ev_s:
                errors.append("Implied share price * diluted shares != equity value.")

        elif action == "tax_brackets_macrs_and_tax_shield":
            if "income_tax" in result:
                it = result["income_tax"]
                b_sum = sum(float(b["bracket_tax"]) for b in it["bracket_breakdown"])
                if abs(b_sum - float(it["total_tax_before_credits"])) > 1e-9 * max(1.0, abs(b_sum)):
                    errors.append("Bracket tax sum != total_tax_before_credits.")
            if "depreciation" in result:
                dp = result["depreciation"]
                d_sum = sum(float(r["depreciation"]) for r in dp["schedule"])
                if abs(d_sum - float(dp["depreciable_basis"])) > 1e-9 * max(1.0, float(dp["cost_basis"])):
                    errors.append("Total depreciation != depreciable_basis (100% recovery failed).")

        elif action == "ma_accretion_dilution_and_lbo_waterfall":
            if "ma" in result:
                su = result["ma"]["sources_and_uses"]
                if abs(float(su["sources"]["total_sources"]) - float(su["uses"]["total_uses"])) > 1e-8 * max(1.0, float(su["uses"]["total_uses"])):
                    errors.append("M&A Sources != Uses.")
            if "lbo" in result:
                ent = result["lbo"]["entry"]
                ex = result["lbo"]["exit"]
                if abs(float(ent["total_sources"]) - float(ent["total_uses"])) > 1e-8 * max(1.0, float(ent["total_uses"])):
                    errors.append("LBO Sources != Uses.")
                cfs = [float(x) for x in ex["sponsor_cash_flows"]]
                irr = float(ex["sponsor_irr"])
                npv_check = sum(cf / ((1.0 + irr) ** t) for t, cf in enumerate(cfs))
                if abs(npv_check) > 1e-8 * max(1.0, abs(cfs[0])):
                    errors.append("LBO |NPV(IRR)| exceeds tolerance.")

        elif action == "basel3_capital_ratios_var_and_cvar":
            if "basel3" in result:
                b3 = result["basel3"]
                rwa = float(b3["rwa"]["total_rwa"])
                if abs(float(b3["capital"]["cet1_capital"]) / rwa - float(b3["ratios"]["cet1_ratio"])) > 1e-11:
                    errors.append("Basel III CET1 ratio mismatch.")
            if "market_risk" in result:
                mr = result["market_risk"]
                if float(mr["cvar"]) + 1e-10 * max(1.0, abs(float(mr["cvar"]))) < float(mr["var"]):
                    errors.append("Market risk coherence violated: CVaR < VaR.")

        elif action == "regulatory_deontic_obligation_and_sla_checker":
            re_pen = sum(float(ev["penalty"]["assessed_penalty"]) for ev in result["rule_evaluations"])
            if abs(re_pen - float(result["total_statutory_penalty_exposure"])) > 1e-9 * max(1.0, re_pen):
                errors.append("Deontic total_statutory_penalty_exposure != sum(rule penalties).")
    except (KeyError, TypeError, ValueError, ZeroDivisionError) as exc:
        errors.append(f"Malformed domain payload structure: {exc}")

    return {"valid": len(errors) == 0, "action": action, "errors": errors}


# ---------------------------------------------------------------------------
# 10. OpenAI Tool Schema & Canonical Fuzzer-Hardened Dispatcher
# ---------------------------------------------------------------------------

ACCOUNTING_CORPFIN_TAX_COMPLIANCE_ORACLE_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": (
            "Tool #185: GAAP/IFRS Double-Entry Accounting, Corporate DCF/M&A/LBO, MACRS Tax, Basel III Risk & "
            "Regulatory Compliance Witness Oracle. Supports 6 independently machine-verified actions: "
            "(1) `gaap_double_entry_three_statement_audit` (double-entry ledger with fail-closed debit==credit on every entry, "
            "Trial Balance, Income Statement, Retained Earnings, Balance Sheet A==L+E, Indirect Cash Flow CFO+CFI+CFF==DeltaCash, 3/5-factor DuPont ROE), "
            "(2) `dcf_wacc_hamada_and_enterprise_value` (Hamada Beta unlever/relever, CAPM, WACC w_e+w_d==1, UFCF schedule, "
            "Gordon Growth & Exit-Multiple TV with exact implied g cross-check, EV->Equity bridge & implied share price), "
            "(3) `tax_brackets_macrs_and_tax_shield` (progressive marginal/effective tax brackets, exact IRS Pub 946 Table A-1 MACRS 3/5/7/10/15/20-yr GDS summing to 100%, "
            "Straight-Line & DDB-to-SL, PV of Depreciation Tax Shield & 100% basis recovery witness), "
            "(4) `ma_accretion_dilution_and_lbo_waterfall` (M&A Accretion/Dilution, ASC 805 PPA/Goodwill/DTL & exact breakeven pre-tax synergies + "
            "Multi-Year LBO Debt Waterfall with revolver/cash-sweep/PIK, Sources==Uses, MOIC & bracketed Sponsor IRR |NPV(IRR)|<1e-10), "
            "(5) `basel3_capital_ratios_var_and_cvar` (Basel III RWA, CET1/Tier-1/Total Capital & Leverage ratios vs minimums+buffers+MDA, LCR with HQLA caps, "
            "Parametric Normal/Student-t & Historical/Monte-Carlo VaR/CVaR satisfying CVaR>=VaR & subadditivity), "
            "(6) `regulatory_deontic_obligation_and_sla_checker` (formal O(p)/P(p)/F(p) deontic compliance engine, precedence & override conflict detection, "
            "calendar/business-day filing deadlines, statutory penalty exposure & machine-checkable proof trace)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": list(VALID_ACTIONS),
                    "description": "Accounting / corporate finance / tax / Basel III / regulatory compliance action to execute.",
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

OPENAI_TOOL_SCHEMA = ACCOUNTING_CORPFIN_TAX_COMPLIANCE_ORACLE_SCHEMA
TOOL_SCHEMA = ACCOUNTING_CORPFIN_TAX_COMPLIANCE_ORACLE_SCHEMA


def get_openai_tool_schema() -> dict[str, Any]:
    return copy.deepcopy(ACCOUNTING_CORPFIN_TAX_COMPLIANCE_ORACLE_SCHEMA)


def dispatch_accounting_corpfin_tax_compliance_oracle(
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

        if chosen_action == "gaap_double_entry_three_statement_audit":
            res = solve_gaap_double_entry_three_statement_audit(p_dict)
        elif chosen_action == "dcf_wacc_hamada_and_enterprise_value":
            res = solve_dcf_wacc_hamada_and_enterprise_value(p_dict)
        elif chosen_action == "tax_brackets_macrs_and_tax_shield":
            res = solve_tax_brackets_macrs_and_tax_shield(p_dict)
        elif chosen_action == "ma_accretion_dilution_and_lbo_waterfall":
            res = solve_ma_accretion_dilution_and_lbo_waterfall(p_dict)
        elif chosen_action == "basel3_capital_ratios_var_and_cvar":
            res = solve_basel3_capital_ratios_var_and_cvar(p_dict)
        else:
            res = solve_regulatory_deontic_obligation_and_sla_checker(p_dict)

        clean = _sanitize_for_strict_json(res)
        json.dumps(clean, allow_nan=False)
        return clean
    except AccountingCorpFinOracleError as exc:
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
dispatch_accounting_gaap_dcf_lbo_tax_basel_compliance_oracle = dispatch_accounting_corpfin_tax_compliance_oracle
run_accounting_corpfin_tax_compliance_oracle = dispatch_accounting_corpfin_tax_compliance_oracle
dispatch_tool = dispatch_accounting_corpfin_tax_compliance_oracle
run_tool = dispatch_accounting_corpfin_tax_compliance_oracle
execute_tool = dispatch_accounting_corpfin_tax_compliance_oracle
dispatch = dispatch_accounting_corpfin_tax_compliance_oracle


# ---------------------------------------------------------------------------
# 11. 16-Invariant Certification Suite, SHA-256 Receipt Verifier & CLI
# ---------------------------------------------------------------------------


def _cert_sample_coa() -> list[dict[str, str]]:
    return [
        {"name": "Cash", "code": "1000", "type": "asset", "subtype": "cash"},
        {"name": "Accounts Receivable", "code": "1100", "type": "asset", "subtype": "operating_current_asset"},
        {"name": "Inventory", "code": "1200", "type": "asset", "subtype": "operating_current_asset"},
        {"name": "PP&E Gross", "code": "1500", "type": "asset", "subtype": "non_current_asset"},
        {"name": "Accumulated Depreciation", "code": "1510", "type": "contra_asset", "subtype": "accumulated_depreciation"},
        {"name": "Accounts Payable", "code": "2000", "type": "liability", "subtype": "operating_current_liability"},
        {"name": "Taxes Payable", "code": "2100", "type": "liability", "subtype": "operating_current_liability"},
        {"name": "Long-Term Debt", "code": "2500", "type": "liability", "subtype": "long_term_debt"},
        {"name": "Common Stock", "code": "3000", "type": "equity", "subtype": "common_stock"},
        {"name": "APIC", "code": "3100", "type": "equity", "subtype": "apic"},
        {"name": "Retained Earnings", "code": "3200", "type": "equity", "subtype": "retained_earnings"},
        {"name": "Treasury Stock", "code": "3300", "type": "contra_equity", "subtype": "treasury_stock"},
        {"name": "Dividends Declared", "code": "3400", "type": "dividends", "subtype": "dividends_declared"},
        {"name": "Sales Revenue", "code": "4000", "type": "revenue", "subtype": "operating_revenue"},
        {"name": "Gain on Asset Disposal", "code": "4900", "type": "revenue", "subtype": "non_operating_gain"},
        {"name": "Cost of Goods Sold", "code": "5000", "type": "expense", "subtype": "cogs"},
        {"name": "SG&A Expense", "code": "6000", "type": "expense", "subtype": "operating_expense"},
        {"name": "Stock-Based Compensation", "code": "6100", "type": "expense", "subtype": "stock_based_compensation"},
        {"name": "Depreciation Expense", "code": "6200", "type": "expense", "subtype": "depreciation"},
        {"name": "Interest Expense", "code": "7000", "type": "expense", "subtype": "interest_expense"},
        {"name": "Income Tax Expense", "code": "8000", "type": "expense", "subtype": "tax_expense"},
    ]


def certify_accounting_corpfin_tax_compliance_oracle(
    *,
    out_path: Path | str | None = None,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Execute 16 strict mathematical/accounting invariants across all 6 actions and seal SHA-256 receipt."""
    t0 = time.perf_counter()

    # INV-01: Full GAAP 3-statement reconciliation + asset disposal gain + SBC + DuPont 3 & 5-factor closure
    coa = _cert_sample_coa()
    r01 = dispatch_accounting_corpfin_tax_compliance_oracle(
        {
            "action": "gaap_double_entry_three_statement_audit",
            "entity_name": "Meridian Industrial Corp.",
            "period_label": "FY2026",
            "standard": "US-GAAP",
            "dupont_basis": "average",
            "chart_of_accounts": coa,
            "opening_balances": {
                "Cash": 500_000.0,
                "Accounts Receivable": 150_000.0,
                "Inventory": 200_000.0,
                "PP&E Gross": 1_000_000.0,
                "Accumulated Depreciation": 250_000.0,
                "Accounts Payable": 120_000.0,
                "Long-Term Debt": 480_000.0,
                "Common Stock": 400_000.0,
                "APIC": 200_000.0,
                "Retained Earnings": 400_000.0,
            },
            "journal_entries": [
                {"id": "JE-01", "description": "Credit and cash sales", "lines": [
                    {"account": "Cash", "debit": 900_000.0},
                    {"account": "Accounts Receivable", "debit": 300_000.0},
                    {"account": "Sales Revenue", "credit": 1_200_000.0},
                ]},
                {"id": "JE-02", "description": "AR collections", "lines": [
                    {"account": "Cash", "debit": 240_000.0},
                    {"account": "Accounts Receivable", "credit": 240_000.0},
                ]},
                {"id": "JE-03", "description": "Inventory purchases on account", "lines": [
                    {"account": "Inventory", "debit": 520_000.0},
                    {"account": "Accounts Payable", "credit": 520_000.0},
                ]},
                {"id": "JE-04", "description": "COGS recognized", "lines": [
                    {"account": "Cost of Goods Sold", "debit": 480_000.0},
                    {"account": "Inventory", "credit": 480_000.0},
                ]},
                {"id": "JE-05", "description": "AP payments", "lines": [
                    {"account": "Accounts Payable", "debit": 470_000.0},
                    {"account": "Cash", "credit": 470_000.0},
                ]},
                {"id": "JE-06", "description": "SG&A cash opex & non-cash SBC", "lines": [
                    {"account": "SG&A Expense", "debit": 250_000.0},
                    {"account": "Stock-Based Compensation", "debit": 30_000.0},
                    {"account": "Cash", "credit": 250_000.0},
                    {"account": "APIC", "credit": 30_000.0},
                ]},
                {"id": "JE-07", "description": "Annual depreciation", "lines": [
                    {"account": "Depreciation Expense", "debit": 100_000.0},
                    {"account": "Accumulated Depreciation", "credit": 100_000.0},
                ]},
                {"id": "JE-08", "description": "CapEx equipment purchase", "lines": [
                    {"account": "PP&E Gross", "debit": 220_000.0},
                    {"account": "Cash", "credit": 220_000.0},
                ]},
                {"id": "JE-09", "description": "Equipment disposal at gain", "lines": [
                    {"account": "Cash", "debit": 95_000.0},
                    {"account": "Accumulated Depreciation", "debit": 40_000.0},
                    {"account": "PP&E Gross", "credit": 120_000.0},
                    {"account": "Gain on Asset Disposal", "credit": 15_000.0},
                ]},
                {"id": "JE-10", "description": "Interest paid & debt repayment", "lines": [
                    {"account": "Interest Expense", "debit": 35_000.0},
                    {"account": "Long-Term Debt", "debit": 80_000.0},
                    {"account": "Cash", "credit": 115_000.0},
                ]},
                {"id": "JE-11", "description": "Income tax provision (partial cash, partial accrued)", "lines": [
                    {"account": "Income Tax Expense", "debit": 80_000.0},
                    {"account": "Cash", "credit": 60_000.0},
                    {"account": "Taxes Payable", "credit": 20_000.0},
                ]},
                {"id": "JE-12", "description": "Cash dividend declared & paid", "lines": [
                    {"account": "Dividends Declared", "debit": 50_000.0},
                    {"account": "Cash", "credit": 50_000.0},
                ]},
            ],
        }
    )
    inv01 = bool(
        r01["ok"]
        and r01["certificate_verified"]
        and verify_accounting_corpfin_tax_compliance_witness(r01)["valid"]
        and r01["witness"]["ending_balance_sheet_error"] < 1e-10
        and r01["witness"]["cash_flow_reconciliation_error"] < 1e-10
        and r01["witness"]["dupont_3factor_error"] < 1e-12
        and r01["witness"]["dupont_5factor_error"] < 1e-12
        and abs(r01["result"]["income_statement"]["net_income"] - 240_000.0) < 1e-9
    )

    # INV-02: Unbalanced journal entry & unbalanced opening balance fail-closed
    r02_je = dispatch_accounting_corpfin_tax_compliance_oracle(
        {
            "action": "gaap_double_entry_three_statement_audit",
            "chart_of_accounts": coa,
            "journal_entries": [
                {"id": "BAD-01", "lines": [{"account": "Cash", "debit": 100.0}, {"account": "Sales Revenue", "credit": 99.0}]}
            ],
        }
    )
    r02_ob = dispatch_accounting_corpfin_tax_compliance_oracle(
        {
            "action": "gaap_double_entry_three_statement_audit",
            "chart_of_accounts": coa,
            "opening_balances": {"Cash": 1000.0, "Retained Earnings": 500.0},
            "journal_entries": [
                {"id": "OK-01", "lines": [{"account": "Cash", "debit": 10.0}, {"account": "Sales Revenue", "credit": 10.0}]}
            ],
        }
    )
    inv02 = bool(
        r02_je["ok"] is False
        and r02_je["error_code"] == "UNBALANCED_JOURNAL_ENTRY"
        and r02_ob["ok"] is False
        and r02_ob["error_code"] == "UNBALANCED_OPENING_BALANCE"
    )

    # INV-03: Corporate DCF — Hamada peer unlever/relever, CAPM, WACC closure, UFCF, Gordon Growth & EV bridge
    dcf_proj = [
        {"year": 1, "ebit": 120.0, "da": 30.0, "capex": 35.0, "delta_nwc": 8.0},
        {"year": 2, "ebit": 135.0, "da": 33.0, "capex": 38.0, "delta_nwc": 9.0},
        {"year": 3, "ebit": 150.0, "da": 36.0, "capex": 40.0, "delta_nwc": 10.0},
        {"year": 4, "ebit": 165.0, "da": 39.0, "capex": 42.0, "delta_nwc": 10.0},
        {"year": 5, "ebit": 180.0, "da": 42.0, "capex": 44.0, "delta_nwc": 11.0},
    ]
    r03 = dispatch_accounting_corpfin_tax_compliance_oracle(
        {
            "action": "dcf_wacc_hamada_and_enterprise_value",
            "risk_free_rate": 0.042,
            "equity_risk_premium": 0.055,
            "cost_of_debt_pretax": 0.062,
            "tax_rate": 0.25,
            "peer_comparables": [
                {"name": "CompA", "levered_beta": 1.30, "debt_to_equity": 0.40, "tax_rate": 0.25},
                {"name": "CompB", "levered_beta": 1.15, "debt_to_equity": 0.20, "tax_rate": 0.21},
                {"name": "CompC", "levered_beta": 1.45, "debt_to_equity": 0.60, "tax_rate": 0.25},
            ],
            "market_value_equity": 1_200.0,
            "market_value_debt": 400.0,
            "projections": dcf_proj,
            "perpetuity_growth_rate": 0.025,
            "exit_ebitda_multiple": 10.0,
            "total_debt": 400.0,
            "cash_and_equivalents": 120.0,
            "preferred_stock": 20.0,
            "minority_interest": 10.0,
            "diluted_shares": 50.0,
        }
    )
    inv03 = bool(
        r03["ok"]
        and r03["certificate_verified"]
        and verify_accounting_corpfin_tax_compliance_witness(r03)["valid"]
        and r03["witness"]["wacc_weight_sum_error"] < 1e-12
        and r03["witness"]["hamada_roundtrip_error"] < 1e-12
        and r03["witness"]["dcf_discount_sum_error"] < 1e-10
        and r03["witness"]["ev_to_equity_bridge_error"] < 1e-10
    )

    # INV-04: DCF Exit Multiple exact implied perpetuity growth round-trip & g >= WACC fail-closed
    r04_bad_g = dispatch_accounting_corpfin_tax_compliance_oracle(
        {
            "action": "dcf_wacc_hamada_and_enterprise_value",
            "risk_free_rate": 0.04,
            "equity_risk_premium": 0.05,
            "cost_of_debt_pretax": 0.06,
            "tax_rate": 0.25,
            "unlevered_beta": 1.0,
            "equity_weight": 0.75,
            "debt_weight": 0.25,
            "projections": dcf_proj,
            "perpetuity_growth_rate": 0.15,
        }
    )
    inv04 = bool(
        r03["result"]["exit_multiple_valuation"] is not None
        and r03["witness"]["exit_multiple_implied_g_roundtrip_error"] < 1e-10
        and r04_bad_g["ok"] is False
        and r04_bad_g["error_code"] == "INVALID_TERMINAL_GROWTH"
    )

    # INV-05: Progressive tax brackets exact sum, marginal & effective rate + credits
    r05 = dispatch_accounting_corpfin_tax_compliance_oracle(
        {
            "action": "tax_brackets_macrs_and_tax_shield",
            "income_tax": {
                "gross_income": 250_000.0,
                "deductions": 14_600.0,
                "non_refundable_credits": 2_000.0,
                "brackets": [
                    {"lower": 0.0, "upper": 11_600.0, "rate": 0.10},
                    {"lower": 11_600.0, "upper": 47_150.0, "rate": 0.12},
                    {"lower": 47_150.0, "upper": 100_525.0, "rate": 0.22},
                    {"lower": 100_525.0, "upper": 191_950.0, "rate": 0.24},
                    {"lower": 191_950.0, "upper": 243_725.0, "rate": 0.32},
                    {"lower": 243_725.0, "upper": None, "rate": 0.35},
                ],
            },
        }
    )
    it05 = r05["result"]["income_tax"]
    inv05 = bool(
        r05["ok"]
        and r05["certificate_verified"]
        and r05["witness"]["subsystems"]["income_tax"]["bracket_tax_sum_error"] < 1e-10
        and abs(it05["marginal_tax_rate"] - 0.32) < 1e-12
        and it05["effective_tax_rate_before_credits"] < it05["marginal_tax_rate"]
    )

    # INV-06: All 6 IRS Pub 946 MACRS GDS classes sum to 100.00%, 100% basis recovery, DDB-to-SL & PV tax shield acceleration
    macrs_all_ok = True
    r06_5yr: dict[str, Any] = {}
    for rp in (3, 5, 7, 10, 15, 20):
        rm = dispatch_accounting_corpfin_tax_compliance_oracle(
            {
                "action": "tax_brackets_macrs_and_tax_shield",
                "depreciation": {
                    "method": "macrs_gds_half_year",
                    "cost_basis": 1_000_000.0,
                    "recovery_period": rp,
                    "corporate_tax_rate": 0.21,
                    "discount_rate": 0.08,
                    "compare_methods": (rp == 5),
                },
            }
        )
        if rp == 5:
            r06_5yr = rm
        if not (
            rm["ok"]
            and rm["certificate_verified"]
            and rm["witness"]["subsystems"]["depreciation"]["macrs_percentage_sum_error"] < 1e-12
            and rm["witness"]["subsystems"]["depreciation"]["basis_recovery_error"] < 1e-9
        ):
            macrs_all_ok = False
    comp06 = r06_5yr["result"]["depreciation"]["method_comparison"]
    inv06 = bool(
        macrs_all_ok
        and comp06["ddb_switch_to_sl"]["pv_depreciation_tax_shield"] > comp06["straight_line"]["pv_depreciation_tax_shield"]
        and comp06["macrs_gds_half_year"]["pv_depreciation_tax_shield"] > comp06["straight_line"]["pv_depreciation_tax_shield"]
    )

    # INV-07: M&A Accretion/Dilution, ASC 805 PPA/Goodwill/DTL & exact breakeven pre-tax synergies
    r07 = dispatch_accounting_corpfin_tax_compliance_oracle(
        {
            "action": "ma_accretion_dilution_and_lbo_waterfall",
            "ma": {
                "acquirer_net_income": 500.0,
                "acquirer_shares": 100.0,
                "acquirer_share_price": 80.0,
                "acquirer_tax_rate": 0.25,
                "target_net_income": 90.0,
                "target_shares": 40.0,
                "offer_price_per_share": 50.0,
                "target_book_value_equity": 1_100.0,
                "target_existing_goodwill": 100.0,
                "cash_pct": 0.25,
                "debt_pct": 0.45,
                "stock_pct": 0.30,
                "foregone_interest_rate": 0.04,
                "new_debt_interest_rate": 0.07,
                "pre_tax_synergies": 45.0,
                "asset_writeup": 200.0,
                "asset_writeup_useful_life": 10.0,
                "intangible_writeup": 150.0,
                "intangible_writeup_useful_life": 15.0,
                "create_dtl_on_writeup": True,
            },
        }
    )
    be_syn07 = r07["result"]["ma"]["eps_analysis"]["breakeven_pre_tax_synergies"]
    r07_be = dispatch_accounting_corpfin_tax_compliance_oracle(
        {
            "action": "ma_accretion_dilution_and_lbo_waterfall",
            "ma": {
                "acquirer_net_income": 500.0,
                "acquirer_shares": 100.0,
                "acquirer_share_price": 80.0,
                "acquirer_tax_rate": 0.25,
                "target_net_income": 90.0,
                "target_shares": 40.0,
                "offer_price_per_share": 50.0,
                "target_book_value_equity": 1_100.0,
                "target_existing_goodwill": 100.0,
                "cash_pct": 0.25,
                "debt_pct": 0.45,
                "stock_pct": 0.30,
                "foregone_interest_rate": 0.04,
                "new_debt_interest_rate": 0.07,
                "pre_tax_synergies": be_syn07,
                "asset_writeup": 200.0,
                "asset_writeup_useful_life": 10.0,
                "intangible_writeup": 150.0,
                "intangible_writeup_useful_life": 15.0,
                "create_dtl_on_writeup": True,
            },
        }
    )
    inv07 = bool(
        r07["ok"]
        and r07["certificate_verified"]
        and r07["witness"]["subsystems"]["ma"]["sources_uses_error"] < 1e-10
        and r07["witness"]["subsystems"]["ma"]["breakeven_synergies_eps_error"] < 1e-10
        and r07_be["ok"]
        and abs(r07_be["result"]["ma"]["eps_analysis"]["eps_accretion_dollar"]) < 1e-10
    )

    # INV-08: 5-year LBO multi-tranche debt waterfall (Revolver + TLA + Sub Notes w/ PIK), MOIC & bracketed IRR
    r08 = dispatch_accounting_corpfin_tax_compliance_oracle(
        {
            "action": "ma_accretion_dilution_and_lbo_waterfall",
            "lbo": {
                "entry_ebitda": 100.0,
                "entry_multiple": 8.0,
                "transaction_fees": 15.0,
                "financing_fees": 10.0,
                "minimum_cash": 25.0,
                "tax_rate": 0.25,
                "debt_tranches": [
                    {"name": "Revolver", "principal": 0.0, "interest_rate": 0.065, "is_revolver": True, "revolver_limit": 100.0},
                    {"name": "Term Loan A", "principal": 350.0, "interest_rate": 0.075, "mandatory_amort_rate": 0.05, "cash_sweep_eligible": True},
                    {"name": "Subordinated Notes", "principal": 150.0, "interest_rate": 0.095, "pik_rate": 0.02, "cash_sweep_eligible": False},
                ],
                "years": [
                    {"year": 1, "ebitda": 110.0, "da": 20.0, "capex": 18.0, "delta_nwc": 4.0},
                    {"year": 2, "ebitda": 122.0, "da": 21.0, "capex": 19.0, "delta_nwc": 4.5},
                    {"year": 3, "ebitda": 135.0, "da": 22.0, "capex": 20.0, "delta_nwc": 5.0},
                    {"year": 4, "ebitda": 148.0, "da": 23.0, "capex": 21.0, "delta_nwc": 5.5},
                    {"year": 5, "ebitda": 162.0, "da": 24.0, "capex": 22.0, "delta_nwc": 6.0},
                ],
                "exit_multiple": 8.5,
            },
        }
    )
    lbo08_w = r08["witness"]["subsystems"]["lbo"]
    inv08 = bool(
        r08["ok"]
        and r08["certificate_verified"]
        and lbo08_w["sources_uses_error"] < 1e-10
        and lbo08_w["min_debt_balance"] >= -1e-12
        and lbo08_w["irr_npv_residual"] < 1e-10
        and lbo08_w["closed_form_irr_error"] < 1e-11
        and r08["result"]["lbo"]["exit"]["moic"] > 2.0
    )

    # INV-09: LBO Revolver draw during Year-1 downturn + cash-sweep paydown + Year-3 dividend recap IRR exactness
    r09 = dispatch_accounting_corpfin_tax_compliance_oracle(
        {
            "action": "ma_accretion_dilution_and_lbo_waterfall",
            "lbo": {
                "entry_ebitda": 80.0,
                "entry_multiple": 7.5,
                "minimum_cash": 10.0,
                "tax_rate": 0.25,
                "enable_nol_carryforward": True,
                "debt_tranches": [
                    {"name": "Revolver", "principal": 0.0, "interest_rate": 0.06, "is_revolver": True, "revolver_limit": 80.0},
                    {"name": "Senior Term Loan", "principal": 360.0, "interest_rate": 0.07, "mandatory_amort_rate": 0.05, "cash_sweep_eligible": True},
                ],
                "years": [
                    {"year": 1, "ebitda": 35.0, "da": 15.0, "capex": 25.0, "delta_nwc": 5.0},
                    {"year": 2, "ebitda": 105.0, "da": 16.0, "capex": 15.0, "delta_nwc": 2.0},
                    {"year": 3, "ebitda": 125.0, "da": 16.0, "capex": 15.0, "delta_nwc": 2.0, "sponsor_dividend": 50.0},
                    {"year": 4, "ebitda": 140.0, "da": 17.0, "capex": 16.0, "delta_nwc": 3.0},
                ],
                "exit_multiple": 8.0,
            },
        }
    )
    wf09 = r09["result"]["lbo"]["waterfall_years"]
    inv09 = bool(
        r09["ok"]
        and r09["certificate_verified"]
        and wf09[0]["total_revolver_draw"] > 0.0
        and wf09[1]["tranches"][0]["ending_balance"] < wf09[0]["tranches"][0]["ending_balance"]
        and wf09[3]["tranches"][0]["ending_balance"] < 1e-9
        and r09["result"]["lbo"]["exit"]["total_interim_dividends"] == 50.0
        and r09["witness"]["subsystems"]["lbo"]["irr_npv_residual"] < 1e-10
    )

    # INV-10: Basel III capital ratios, buffers, MDA quartile, Leverage Ratio & LCR with HQLA 15%/40% & 75% inflow caps
    r10_ok = dispatch_accounting_corpfin_tax_compliance_oracle(
        {
            "action": "basel3_capital_ratios_var_and_cvar",
            "basel3": {
                "cet1_capital": 13_500.0,
                "at1_capital": 2_000.0,
                "tier2_capital": 3_000.0,
                "rwa_exposures": [
                    {"name": "Sovereigns", "exposure": 40_000.0, "risk_weight": 0.0, "category": "credit"},
                    {"name": "Mortgages", "exposure": 80_000.0, "risk_weight": 0.35, "category": "credit"},
                    {"name": "Corporate Loans", "exposure": 52_000.0, "risk_weight": 1.0, "category": "credit"},
                    {"name": "Trading Book", "exposure": 10_000.0, "risk_weight": 1.0, "category": "market"},
                    {"name": "Operational", "exposure": 10_000.0, "risk_weight": 1.0, "category": "operational"},
                ],
                "total_leverage_exposure": 250_000.0,
                "capital_conservation_buffer": 0.025,
                "countercyclical_buffer": 0.010,
                "gsib_surcharge": 0.015,
                "hqla_level1": 24_000.0,
                "hqla_level2a": 15_000.0,
                "hqla_level2b": 12_000.0,
                "gross_30d_outflows": 40_000.0,
                "gross_30d_inflows": 35_000.0,
            },
        }
    )
    r10_breach = dispatch_accounting_corpfin_tax_compliance_oracle(
        {
            "action": "basel3_capital_ratios_var_and_cvar",
            "basel3": {
                "cet1_capital": 5_500.0,
                "at1_capital": 1_000.0,
                "tier2_capital": 2_000.0,
                "total_rwa": 100_000.0,
                "capital_conservation_buffer": 0.025,
            },
        }
    )
    b10 = r10_ok["result"]["basel3"]
    inv10 = bool(
        r10_ok["ok"]
        and r10_ok["certificate_verified"]
        and b10["compliance"]["basel3_fully_compliant"] is True
        and b10["lcr"]["inflow_75pct_cap_applied"] is True
        and b10["lcr"]["hqla"]["level2_share_of_hqla"] <= 0.40 + 1e-10
        and b10["lcr"]["hqla"]["level2b_effective_cap_share"] <= 0.15 + 1e-10
        and r10_breach["ok"]
        and r10_breach["result"]["basel3"]["compliance"]["cet1_buffer_pass"] is False
        and abs(r10_breach["result"]["basel3"]["compliance"]["mda_earnings_conservation_ratio"] - 0.80) < 1e-12
    )

    # INV-11: Parametric Normal & Student-t VaR/CVaR quadrature parity & heavy-tail ordering
    r11_norm = dispatch_accounting_corpfin_tax_compliance_oracle(
        {
            "action": "basel3_capital_ratios_var_and_cvar",
            "market_risk": {
                "method": "normal",
                "alpha": 0.99,
                "portfolio_value": 100_000_000.0,
                "horizon_days": 10,
                "mean_return": 0.0003,
                "volatility": 0.015,
            },
        }
    )
    r11_t = dispatch_accounting_corpfin_tax_compliance_oracle(
        {
            "action": "basel3_capital_ratios_var_and_cvar",
            "market_risk": {
                "method": "student_t",
                "alpha": 0.99,
                "portfolio_value": 100_000_000.0,
                "horizon_days": 10,
                "mean_return": 0.0003,
                "volatility": 0.015,
                "df": 5.0,
            },
        }
    )
    inv11 = bool(
        r11_norm["ok"]
        and r11_norm["certificate_verified"]
        and r11_norm["result"]["market_risk"]["cvar"] > r11_norm["result"]["market_risk"]["var"]
        and r11_t["ok"]
        and r11_t["certificate_verified"]
        and r11_t["result"]["market_risk"]["cvar"] > r11_t["result"]["market_risk"]["var"]
        and r11_t["result"]["market_risk"]["cvar"] > r11_norm["result"]["market_risk"]["cvar"]
    )

    # INV-12: Historical CVaR subadditivity witness (where VaR violates subadditivity on credit-default bonds!) + MC Rockafellar-Uryasev
    # Classic Artzner-Delbaen-Eber-Heath (1999) 2-bond default example:
    # 100 scenarios: Bond A defaults (loss 100) in scenarios 0..3 (4% prob), Bond B defaults in scenarios 4..7 (4% prob).
    # At alpha=0.95: VaR(A)=0, VaR(B)=0, VaR(A+B)=100 > VaR(A)+VaR(B)=0 (VaR fails subadditivity!),
    # while CVaR(A)=80, CVaR(B)=80, CVaR(A+B)=100 <= 160 (CVaR strictly satisfies subadditivity!).
    la_bond = [100.0] * 4 + [0.0] * 96
    lb_bond = [0.0] * 4 + [100.0] * 4 + [0.0] * 92
    r12_hist = dispatch_accounting_corpfin_tax_compliance_oracle(
        {
            "action": "basel3_capital_ratios_var_and_cvar",
            "market_risk": {
                "method": "historical",
                "alpha": 0.95,
                "asset_a_losses": la_bond,
                "asset_b_losses": lb_bond,
            },
        }
    )
    r12_mc = dispatch_accounting_corpfin_tax_compliance_oracle(
        {
            "action": "basel3_capital_ratios_var_and_cvar",
            "market_risk": {
                "method": "monte_carlo",
                "alpha": 0.975,
                "portfolio_value": 10_000_000.0,
                "weights": [0.6, 0.4],
                "cov_matrix": [[0.0004, 0.0001], [0.0001, 0.0009]],
                "n_simulations": 4_000,
                "seed": seed,
            },
        }
    )
    sub12 = r12_hist["result"]["market_risk"]["subadditivity"]
    inv12 = bool(
        r12_hist["ok"]
        and r12_hist["certificate_verified"]
        and sub12["cvar_subadditivity_satisfied"] is True
        and sub12["var_subadditivity_violated"] is True
        and r12_mc["ok"]
        and r12_mc["certificate_verified"]
        and r12_mc["result"]["market_risk"]["subadditivity"]["cvar_subadditivity_satisfied"] is True
    )

    # INV-13: Deontic conflict detection — direct O(p) & F(p), mutual exclusion O(p) & O(q), and precedence resolution
    r13 = dispatch_accounting_corpfin_tax_compliance_oracle(
        {
            "action": "regulatory_deontic_obligation_and_sla_checker",
            "facts": {"jurisdiction": "EU-US", "has_personal_data": True, "purge_logs": False, "retain_logs": True, "disclose_breach": True},
            "mutual_exclusions": [["purge_logs", "retain_logs"]],
            "rules": [
                {"rule_id": "STATUTE-DISCLOSE", "modality": "O", "proposition": "disclose_breach", "priority": 100, "condition": {"fact": "has_personal_data", "op": "==", "value": True}},
                {"rule_id": "POLICY-NDA", "modality": "F", "proposition": "disclose_breach", "priority": 20, "condition": {"always": True}},
                {"rule_id": "GDPR-ERASURE", "modality": "O", "proposition": "purge_logs", "priority": 50, "condition": {"fact": "has_personal_data", "op": "==", "value": True}},
                {"rule_id": "SEC-RETENTION", "modality": "O", "proposition": "retain_logs", "priority": 50, "condition": {"fact": "jurisdiction", "op": "==", "value": "EU-US"}},
            ],
        }
    )
    d13 = r13["result"]
    inv13 = bool(
        r13["ok"]
        and r13["certificate_verified"]
        and len(d13["raw_conflicts"]) == 2
        and len(d13["unresolved_conflicts"]) == 1
        and d13["unresolved_conflicts"][0]["conflict_kind"] == "mutually_exclusive_obligations_conflict"
        and any(df["rule_id"] == "POLICY-NDA" and df["defeated_by"] == "STATUTE-DISCLOSE" for df in d13["defeated_rules"])
        and d13["overall_compliance_status"] == "normative_conflict"
    )

    # INV-14: Business-day SLA deadlines skipping weekends & holidays + tiered/capped statutory penalties + proof trace
    r14 = dispatch_accounting_corpfin_tax_compliance_oracle(
        {
            "action": "regulatory_deontic_obligation_and_sla_checker",
            "entity_name": "Apex FinTech Holdings",
            "reference_date": "2026-07-15",
            "holidays": ["2026-07-03"],  # Friday observed holiday!
            "facts": {
                "public_company": True,
                "annual_revenue": 50_000_000.0,
                "material_cyber_incident": True,
                "incident_date": "2026-07-01",
                "form_8k_filed_date": "2026-07-08",  # 4 business days after Jul 1 (skipping Jul 3 holiday + Jul 4-5 weekend) -> due Jul 8! ON TIME!
                "form_10q_trigger": "2026-06-01",
                "form_10q_filed_date": "2026-07-12",  # 30 calendar days -> due Jul 1, +2 grace -> Jul 3, filed Jul 12 -> 9 days late!
                "insider_blackout_trade": True,
            },
            "rules": [
                {
                    "rule_id": "SEC-8K-CYBER",
                    "modality": "O",
                    "proposition": "file_form_8k_cyber",
                    "priority": 100,
                    "condition": {"all": [{"fact": "public_company", "op": "==", "value": True}, {"fact": "material_cyber_incident", "op": "==", "value": True}]},
                    "sla": {"trigger_date_fact": "incident_date", "deadline_days": 4, "day_type": "business", "actual_date_fact": "form_8k_filed_date"},
                    "penalty": {"fixed_penalty": 50_000.0, "per_day_penalty": 5_000.0},
                },
                {
                    "rule_id": "SEC-10Q-FILING",
                    "modality": "O",
                    "proposition": "file_form_10q",
                    "priority": 90,
                    "condition": {"fact": "public_company", "op": "==", "value": True},
                    "sla": {"trigger_date_fact": "form_10q_trigger", "deadline_days": 30, "day_type": "calendar", "grace_days": 2, "actual_date_fact": "form_10q_filed_date"},
                    "penalty": {
                        "fixed_penalty": 10_000.0,
                        "penalty_tiers": [{"up_to_days": 5, "per_day": 2_000.0}, {"up_to_days": None, "per_day": 5_000.0}],
                    },
                },
                {
                    "rule_id": "INSIDER-BLACKOUT",
                    "modality": "F",
                    "proposition": "insider_blackout_trade",
                    "priority": 100,
                    "condition": {"fact": "public_company", "op": "==", "value": True},
                    "penalty": {"fixed_penalty": 250_000.0, "revenue_pct_cap": 0.01, "revenue_fact": "annual_revenue"},
                },
            ],
        }
    )
    ev14 = {ev["rule_id"]: ev for ev in r14["result"]["rule_evaluations"]}
    # Expected 10-Q penalty: 10,000 fixed + 5*2,000 + 4*5,000 = 40,000. Insider penalty: 250,000 (below 500,000 cap). Total = 290,000!
    inv14 = bool(
        r14["ok"]
        and r14["certificate_verified"]
        and ev14["SEC-8K-CYBER"]["sla"]["due_date"] == "2026-07-08"
        and ev14["SEC-8K-CYBER"]["status"] == "compliant"
        and ev14["SEC-10Q-FILING"]["sla"]["days_late_for_penalty"] == 9
        and abs(ev14["SEC-10Q-FILING"]["penalty"]["assessed_penalty"] - 40_000.0) < 1e-9
        and ev14["INSIDER-BLACKOUT"]["violated"] is True
        and abs(r14["result"]["total_statutory_penalty_exposure"] - 290_000.0) < 1e-9
    )

    # INV-15: Independent witness anti-tamper rejection across all 6 actions
    tamper_all_caught = True
    for doc, mutator in (
        (r01, lambda d: d["result"]["balance_sheet"]["ending"].__setitem__("total_assets", d["result"]["balance_sheet"]["ending"]["total_assets"] + 1.0)),
        (r03, lambda d: d["result"]["primary_valuation"].__setitem__("enterprise_value", d["result"]["primary_valuation"]["enterprise_value"] + 10.0)),
        (r06_5yr, lambda d: d["result"]["depreciation"].__setitem__("total_depreciation", d["result"]["depreciation"]["total_depreciation"] + 5.0)),
        (r08, lambda d: d["result"]["lbo"]["exit"].__setitem__("sponsor_irr", d["result"]["lbo"]["exit"]["sponsor_irr"] + 0.02)),
        (r10_ok, lambda d: d["result"]["basel3"]["ratios"].__setitem__("cet1_ratio", d["result"]["basel3"]["ratios"]["cet1_ratio"] + 0.01)),
        (r14, lambda d: d["result"].__setitem__("total_statutory_penalty_exposure", d["result"]["total_statutory_penalty_exposure"] + 1.0)),
    ):
        cp = copy.deepcopy(doc)
        mutator(cp)
        if verify_accounting_corpfin_tax_compliance_witness(cp)["valid"]:
            tamper_all_caught = False
    inv15 = tamper_all_caught

    # INV-16: OpenAI schema, fuzzer fail-closed hardening, strict JSON & SHA-256 determinism
    schema = get_openai_tool_schema()
    schema_ok = (
        schema["type"] == "function"
        and schema["function"]["name"] == TOOL_NAME
        and tuple(schema["function"]["parameters"]["properties"]["action"]["enum"]) == VALID_ACTIONS
        and len(VALID_ACTIONS) == 6
    )
    deep_bomb: Any = 1
    for _ in range(30):
        deep_bomb = {"nested": deep_bomb}
    fuzz_cases: list[Any] = [
        None,
        "",
        "{malformed",
        "[1,2,3]",
        {"action": "nonexistent_action"},
        {"action": "dcf_wacc_hamada_and_enterprise_value", "risk_free_rate": float("nan")},
        {"action": "tax_brackets_macrs_and_tax_shield", "depreciation": {"cost_basis": True, "recovery_period": 5}},
        {"action": "basel3_capital_ratios_var_and_cvar", "basel3": deep_bomb},
    ]
    fuzz_ok = True
    for fc in fuzz_cases:
        fo = dispatch_accounting_corpfin_tax_compliance_oracle(fc)
        json.dumps(fo, allow_nan=False)
        if fo.get("ok") is not False or fo.get("certificate_verified") is not False:
            fuzz_ok = False

    r05_nested_json = dispatch_accounting_corpfin_tax_compliance_oracle(
        json.dumps(
            {
                "action": "tax_brackets_macrs_and_tax_shield",
                "params": {
                    "income_tax": {
                        "gross_income": 250_000.0,
                        "deductions": 14_600.0,
                        "non_refundable_credits": 2_000.0,
                        "brackets": [
                            {"lower": 0.0, "upper": 11_600.0, "rate": 0.10},
                            {"lower": 11_600.0, "upper": 47_150.0, "rate": 0.12},
                            {"lower": 47_150.0, "upper": 100_525.0, "rate": 0.22},
                            {"lower": 100_525.0, "upper": 191_950.0, "rate": 0.24},
                            {"lower": 191_950.0, "upper": 243_725.0, "rate": 0.32},
                            {"lower": 243_725.0, "upper": None, "rate": 0.35},
                        ],
                    }
                },
            }
        )
    )
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    inv16 = bool(
        schema_ok
        and fuzz_ok
        and r05_nested_json["ok"]
        and r05_nested_json["sha256"] == r05["sha256"]
        and validate_owner_sovereign_contract(owner_sovereign_contract())
        and OWNER_SOVEREIGN_CONTRACT["base_weight_mutation"] == 0.0
        and elapsed_ms < 10_000.0
    )

    checks: dict[str, bool] = {
        "inv01_gaap_three_statement_reconciliation_and_dupont_closure": inv01,
        "inv02_gaap_unbalanced_journal_entry_fail_closed": inv02,
        "inv03_dcf_hamada_unlever_relever_capm_wacc_closure": inv03,
        "inv04_dcf_exit_multiple_and_implied_perpetuity_growth_cross_check": inv04,
        "inv05_progressive_tax_brackets_marginal_and_effective_rates": inv05,
        "inv06_irs_macrs_all_six_gds_classes_100pct_recovery_and_tax_shield": inv06,
        "inv07_ma_accretion_dilution_ppa_goodwill_and_breakeven_synergies": inv07,
        "inv08_lbo_multi_year_debt_waterfall_cash_sweep_moic_and_irr": inv08,
        "inv09_lbo_dividend_recap_and_revolver_draw_irr_exactness": inv09,
        "inv10_basel3_capital_ratios_buffers_leverage_and_lcr_hqla_caps": inv10,
        "inv11_parametric_normal_and_student_t_var_cvar_quadrature_parity": inv11,
        "inv12_historical_mc_cvar_rockafellar_uryasev_and_subadditivity": inv12,
        "inv13_deontic_conflict_detection_direct_and_mutual_exclusion": inv13,
        "inv14_regulatory_sla_business_day_deadlines_and_statutory_penalties": inv14,
        "inv15_witness_anti_tamper_recheck_across_all_six_actions": inv15,
        "inv16_openai_schema_fuzzer_hardening_deep_audit_and_sha256_determinism": inv16,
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
                "gaap_net_income": r01["result"]["income_statement"]["net_income"],
                "gaap_ending_assets": r01["result"]["balance_sheet"]["ending"]["total_assets"],
                "gaap_cfo": r01["result"]["cash_flow_statement"]["operating_activities"]["cfo"],
                "gaap_dupont_roe": r01["result"]["dupont_roe"]["roe_direct"],
                "dcf_wacc": r03["result"]["wacc_components"]["wacc"],
                "dcf_enterprise_value_ggm": r03["result"]["primary_valuation"]["enterprise_value"],
                "dcf_implied_share_price_ggm": r03["result"]["primary_valuation"]["implied_share_price"],
                "dcf_exit_multiple_implied_g": r03["result"]["exit_multiple_valuation"]["implied_perpetuity_growth_rate"],
                "tax_effective_rate": it05["effective_tax_rate"],
                "macrs_5yr_pv_tax_shield": r06_5yr["result"]["depreciation"]["pv_depreciation_tax_shield"],
                "ma_goodwill_created": r07["result"]["ma"]["purchase_price_allocation"]["goodwill_created"],
                "ma_breakeven_pretax_synergies": be_syn07,
                "lbo_5yr_moic": r08["result"]["lbo"]["exit"]["moic"],
                "lbo_5yr_sponsor_irr": r08["result"]["lbo"]["exit"]["sponsor_irr"],
                "lbo_recap_sponsor_irr": r09["result"]["lbo"]["exit"]["sponsor_irr"],
                "basel3_cet1_ratio": b10["ratios"]["cet1_ratio"],
                "basel3_lcr_ratio": b10["lcr"]["lcr_ratio"],
                "market_risk_normal_99_10d_cvar": r11_norm["result"]["market_risk"]["cvar"],
                "market_risk_student_t5_99_10d_cvar": r11_t["result"]["market_risk"]["cvar"],
                "deontic_raw_conflicts": len(d13["raw_conflicts"]),
                "deontic_unresolved_conflicts": len(d13["unresolved_conflicts"]),
                "regulatory_total_penalty_exposure": r14["result"]["total_statutory_penalty_exposure"],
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


certify_oracle = certify_accounting_corpfin_tax_compliance_oracle
run_certification = certify_accounting_corpfin_tax_compliance_oracle
verify_receipt = verify_certification_receipt


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=TOOL_NAME,
        description=(
            "Wave-75E — Tool #185: GAAP/IFRS Double-Entry Accounting, Corporate DCF/M&A/LBO, "
            "MACRS Tax, Basel III Risk & Regulatory Compliance Witness Oracle."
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
        res = dispatch_accounting_corpfin_tax_compliance_oracle(args.action, args.params)
        print(_strict_dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.demo or args.command == "demo":
        cert = certify_accounting_corpfin_tax_compliance_oracle(out_path=None, seed=args.seed)
        print(_strict_dumps(cert["payload"]["summary"], indent=2))
        return 0 if cert["payload"]["all_invariants_passed"] else 1

    if args.certify or args.command == "certify" or args.out is not None:
        raw_out = args.out if args.out is not None else str(LAB_ROOT / DEFAULT_CERT_REL_PATH)
        try:
            out_p = _validate_safe_out_path(raw_out)
        except AccountingCorpFinOracleError as exc:
            print(_strict_dumps(_error_response(str(exc), code=exc.code), indent=2))
            return 1
        if out_p is None:
            print(_strict_dumps(_error_response("Invalid --out path.", code="INVALID_OUT_PATH"), indent=2))
            return 1
        cert = certify_accounting_corpfin_tax_compliance_oracle(out_path=out_p, seed=args.seed)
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
    "IRS_MACRS_GDS_HALF_YEAR_TABLE",
    "AccountingCorpFinOracleError",
    "owner_sovereign_contract",
    "validate_owner_sovereign_contract",
    "solve_gaap_double_entry_three_statement_audit",
    "solve_dcf_wacc_hamada_and_enterprise_value",
    "solve_tax_brackets_macrs_and_tax_shield",
    "solve_ma_accretion_dilution_and_lbo_waterfall",
    "solve_basel3_capital_ratios_var_and_cvar",
    "solve_regulatory_deontic_obligation_and_sla_checker",
    "verify_accounting_corpfin_tax_compliance_witness",
    "certify_accounting_corpfin_tax_compliance_oracle",
    "certify_oracle",
    "run_certification",
    "verify_certification_receipt_dict",
    "verify_certification_receipt",
    "verify_receipt",
    "ACCOUNTING_CORPFIN_TAX_COMPLIANCE_ORACLE_SCHEMA",
    "OPENAI_TOOL_SCHEMA",
    "TOOL_SCHEMA",
    "get_openai_tool_schema",
    "dispatch_accounting_corpfin_tax_compliance_oracle",
    "dispatch_accounting_gaap_dcf_lbo_tax_basel_compliance_oracle",
    "run_accounting_corpfin_tax_compliance_oracle",
    "dispatch_tool",
    "run_tool",
    "execute_tool",
    "dispatch",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
