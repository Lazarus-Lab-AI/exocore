#!/usr/bin/env python3
"""Tool #26: Deterministic Deontic Legal Contract, Fixed-Income Amortization,
Derivatives Risk & Startup Cap-Table / Waterfall Oracle.

100% deterministic, zero-fabrication legal logic and quantitative finance
verification engine built purely on Python stdlib + NumPy (ZERO SciPy
dependency, ZERO eval/exec/compile/__import__, strict resource/iteration caps,
guaranteed finite JSON-serializable responses without NaN/Inf).

Modes:
  1. `deontic_contract_analyzer`:
     - Formal Deontic Logic rule engine (SDL + defeasible precedence & explicit
       notwithstanding/subject_to overrides) over structured contract clauses
       (`party`, `modality`: `OBLIGATED|PERMITTED|PROHIBITED`, `action`,
       `condition`, `precedence`, `section`): safe custom recursive-descent
       boolean/comparison condition parser (zero eval), active-state evaluation
       under fact states, exact normative conflict detection (O(a) & F(a) and
       P(a) & F(a)), precedence resolution vs unresolved conflict reporting,
       and latent SAT conflict scanning.
     - Contract text structural linter: extracts defined terms (`"Term" means ...`,
       parenthetical inline definitions), detects undefined capitalized terms,
       dangling section references (`Section 9.4` missing), unused defined terms,
       and circular definitions via iterative Tarjan SCC with exact witness cycles.
     - Exact Business-Day & Contractual Notice Deadline Calculator using
       `datetime.date` arithmetic skipping weekends + US federal holidays
       (5 U.S.C. § 6103 exact statutory & observed rules, plus optional NYSE
       calendar & custom holidays): business-day addition/subtraction/counting,
       cure-period expiration, and auto-renewal opt-out cutoff verification.

  2. `fixed_income_and_amortization`:
     - Cent-exact `decimal.Decimal` (50-digit working precision, ROUND_HALF_UP)
       amortization schedule (`principal`, `annual_rate`, `term_months`,
       optional `extra_monthly_principal` and lump-sum `extra_payments`): exact
       monthly payment, guaranteed `0.00` final balance, exact principal/interest
       conservation, and exact months & interest saved vs baseline.
     - Exact Bond Pricer, Yield-to-Maturity (safeguarded bisection + Newton
       with analytical derivative), Macaulay Duration, Modified Duration,
       analytical Convexity, DV01, and current yield.
     - Exact NPV / IRR / XNPV / XIRR (ACT/365) with Descartes' Rule of Signs
       multiple-IRR detection, multi-root bracket search finding all real IRRs,
       and Modified IRR (MIRR).

  3. `derivatives_and_portfolio_risk`:
     - Pure-NumPy vectorized Cox-Ross-Rubinstein (CRR) Binomial Tree supporting
       European AND American early-exercise calls & puts (with exact early-
       exercise premium & tree Greeks), plus exact Black-Scholes-Merton pricing,
       put-call parity verification, analytical Greeks (Delta, Gamma, Vega,
       Theta, Rho), and safeguarded Newton+bisection Implied Volatility solver.
     - Markowitz Minimum-Variance & Maximum-Sharpe Tangency Portfolio (exact
       analytic closed-form unconstrained AND exact KKT-verified long-only
       simplex-constrained solvers via projected gradient + active-set polish),
       plus Historical (Acerbi-Tasche coherent ES) & Parametric Gaussian
       (Acklam + Halley inverse-normal, zero SciPy) VaR / CVaR, Sharpe, Sortino,
       and exact Max Drawdown with peak/trough/recovery indices.

  4. `cap_table_and_waterfall`:
     - Exact `decimal.Decimal` Startup Cap Table & Dilution Simulator handling
       founders, existing shareholders, pre-money vs post-money option pools,
       Post-Money & Pre-Money SAFEs (automatically choosing the better of
       valuation cap vs discount conversion price), and priced equity rounds
       with exact share prices and ownership percentages summing cleanly to 100%.
     - Exact Exit Liquidation Preference Waterfall (`1x`/`2x`/custom multiples,
       multi-tier seniority & pari passu splitting, non-participating with
       exact optimal convert-vs-preference Nash equilibrium, and uncapped or
       capped participating preferred with water-filling cap enforcement &
       convert-above-cap choice) distributing exact exit proceeds to the penny
       with zero penny leakage.
"""
from __future__ import annotations

import datetime
import json
import math
import re
from collections import defaultdict, deque
from decimal import Decimal, InvalidOperation, ROUND_DOWN, ROUND_HALF_UP, localcontext
from typing import Any

import numpy as np


# ---------------------------------------------------------------------------
# Strict Resource & Safety Caps
# ---------------------------------------------------------------------------
_MAX_TEXT_CHARS = 500_000
_MAX_CLAUSES = 1_000
_MAX_CONDITION_LEN = 2_048
_MAX_CONDITION_DEPTH = 32
_MAX_SAT_VARS = 12
_MAX_TERM_MONTHS = 1_200
_MAX_BOND_PERIODS = 2_400
_MAX_CASH_FLOWS = 10_000
_MAX_BINOMIAL_STEPS = 5_000
_MAX_PORTFOLIO_ASSETS = 200
_MAX_RETURN_SERIES = 50_000
_MAX_CAP_TABLE_ITEMS = 500
_MAX_WATERFALL_CLASSES = 32
_MAX_EXACT_WATERFALL_ENUM_CLASSES = 14
_MAX_BUSINESS_DAY_DELTA = 100_000

_DEC_PREC = 50
_CENT = Decimal("0.01")
_ZERO = Decimal("0")
_ONE = Decimal("1")
_HUNDRED = Decimal("100")


# ---------------------------------------------------------------------------
# OpenAI Function-Calling Tool Schema
# ---------------------------------------------------------------------------
LEGAL_FINANCE_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "legal_contract_and_quant_finance_oracle",
        "description": (
            "100% deterministic Deontic Legal Contract, Fixed-Income Amortization, "
            "Derivatives Risk & Startup Cap-Table / Waterfall Oracle (pure Python stdlib + "
            "NumPy, zero SciPy, zero eval/exec). Modes: "
            "`deontic_contract_analyzer` (Formal Deontic Logic engine for OBLIGATED/PERMITTED/PROHIBITED "
            "clauses with O(a)&F(a) and P(a)&F(a) conflict detection & precedence/override resolution; "
            "contract text linter catching undefined capitalized terms, dangling section references, "
            "and circular definitions via Tarjan SCC; exact US-federal/NYSE business-day, cure-period "
            "& auto-renewal opt-out deadline calculator), "
            "`fixed_income_and_amortization` (cent-exact Decimal amortization schedule with extra "
            "payments & 0.00 terminal balance; exact bond pricer, YTM, Macaulay/Modified duration, "
            "convexity & DV01; exact NPV/IRR/XNPV/XIRR with Descartes multiple-IRR warning & multi-root finder), "
            "`derivatives_and_portfolio_risk` (pure-NumPy CRR Binomial tree for European & American "
            "options, exact Black-Scholes pricing, Greeks & Newton+bisection Implied Volatility solver; "
            "Markowitz unconstrained & long-only min-variance and max-Sharpe tangency portfolios; "
            "Historical & Parametric VaR/CVaR, Sharpe, Sortino & exact Max Drawdown), "
            "`cap_table_and_waterfall` (exact Decimal startup cap table with Post-Money/Pre-Money SAFEs, "
            "cap-vs-discount optimal conversion, pre/post-money option pool & priced rounds summing to 100%; "
            "penny-exact exit liquidation preference waterfall supporting 1x/2x, seniority/pari-passu, "
            "non-participating convert-vs-preference & capped/uncapped participating preferred with zero leakage)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "mode": {
                    "type": "string",
                    "enum": [
                        "deontic_contract_analyzer",
                        "fixed_income_and_amortization",
                        "derivatives_and_portfolio_risk",
                        "cap_table_and_waterfall",
                    ],
                    "description": "Oracle verification mode to invoke.",
                },
                "params": {
                    "type": "object",
                    "description": (
                        "Mode-specific parameters dictionary. Typically includes `op` "
                        "(or auto-inferred from keys): "
                        "deontic_contract_analyzer ops: `deontic_rules`, `contract_lint`, "
                        "`deadline_calculator`, `analyze`; "
                        "fixed_income_and_amortization ops: `amortization`, `bond`, `npv_irr_xirr`; "
                        "derivatives_and_portfolio_risk ops: `option_pricing`, `implied_vol`, "
                        "`markowitz`, `risk_metrics`; "
                        "cap_table_and_waterfall ops: `cap_table`, `waterfall`, `cap_table_and_waterfall`."
                    ),
                },
            },
            "required": ["mode", "params"],
            "additionalProperties": False,
        },
    },
}


# ---------------------------------------------------------------------------
# JSON Sanitization & Validation Helpers
# ---------------------------------------------------------------------------
def _to_json_safe(obj: Any) -> Any:
    """Recursively convert Decimal/NumPy/date types to strictly finite JSON primitives."""
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, Decimal):
        if not obj.is_finite():
            raise ValueError(f"Non-finite Decimal value encountered: {obj}")
        return float(obj)
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        if not math.isfinite(val):
            raise ValueError(f"Non-finite float value encountered: {val}")
        return val
    if isinstance(obj, (datetime.date, datetime.datetime)):
        return obj.isoformat()
    if isinstance(obj, str):
        return obj
    if isinstance(obj, np.ndarray):
        return [_to_json_safe(x) for x in obj.tolist()]
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(x) for x in obj]
    if isinstance(obj, set):
        return sorted((_to_json_safe(x) for x in obj), key=str)
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v) for k, v in obj.items()}
    return str(obj)


def _to_decimal(val: Any, name: str) -> Decimal:
    """Parse int/float/str/Decimal into finite Decimal without binary float drift on strings."""
    if isinstance(val, bool) or val is None:
        raise ValueError(f"'{name}' must be a numeric value, got {type(val).__name__}")
    if isinstance(val, Decimal):
        d = val
    elif isinstance(val, int):
        d = Decimal(val)
    elif isinstance(val, float):
        if not math.isfinite(val):
            raise ValueError(f"'{name}' must be finite")
        d = Decimal(str(val))
    elif isinstance(val, str):
        cleaned = val.strip().replace(",", "").replace("$", "")
        if cleaned.endswith("%"):
            cleaned = cleaned[:-1].strip()
            try:
                d = Decimal(cleaned) / _HUNDRED
            except InvalidOperation as exc:
                raise ValueError(f"Invalid percentage '{val}' for '{name}'") from exc
        else:
            try:
                d = Decimal(cleaned)
            except InvalidOperation as exc:
                raise ValueError(f"Invalid numeric string '{val}' for '{name}'") from exc
    else:
        raise ValueError(f"'{name}' must be numeric or numeric string, got {type(val).__name__}")
    if not d.is_finite():
        raise ValueError(f"'{name}' must be finite")
    return d


def _as_float(val: Any, name: str) -> float:
    if isinstance(val, bool) or val is None:
        raise ValueError(f"'{name}' must be a finite number")
    try:
        x = float(val)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"'{name}' must be a finite number") from exc
    if not math.isfinite(x):
        raise ValueError(f"'{name}' must be finite")
    return x


def _as_positive_float(val: Any, name: str) -> float:
    x = _as_float(val, name)
    if x <= 0.0:
        raise ValueError(f"'{name}' must be > 0, got {x}")
    return x


def _as_nonneg_float(val: Any, name: str) -> float:
    x = _as_float(val, name)
    if x < 0.0:
        raise ValueError(f"'{name}' must be >= 0, got {x}")
    return x


def _as_int(val: Any, name: str, min_val: int | None = None, max_val: int | None = None) -> int:
    if isinstance(val, bool) or val is None:
        raise ValueError(f"'{name}' must be an integer")
    if isinstance(val, float):
        if not math.isfinite(val) or not val.is_integer():
            raise ValueError(f"'{name}' must be an integer, got {val}")
        iv = int(val)
    elif isinstance(val, (int, np.integer)):
        iv = int(val)
    elif isinstance(val, str):
        try:
            iv = int(val.strip())
        except ValueError as exc:
            raise ValueError(f"'{name}' must be an integer, got '{val}'") from exc
    else:
        raise ValueError(f"'{name}' must be an integer")
    if min_val is not None and iv < min_val:
        raise ValueError(f"'{name}' must be >= {min_val}, got {iv}")
    if max_val is not None and iv > max_val:
        raise ValueError(f"'{name}' must be <= {max_val}, got {iv}")
    return iv


def _parse_date(val: Any, name: str) -> datetime.date:
    if isinstance(val, datetime.datetime):
        return val.date()
    if isinstance(val, datetime.date):
        return val
    if not isinstance(val, str) or not val.strip():
        raise ValueError(f"'{name}' must be an ISO date string 'YYYY-MM-DD'")
    s = val.strip()
    try:
        return datetime.date.fromisoformat(s[:10])
    except ValueError as exc:
        raise ValueError(f"Invalid ISO date '{val}' for '{name}'; expected YYYY-MM-DD") from exc


def _fmt_cent(d: Decimal) -> str:
    return f"{d.quantize(_CENT, rounding=ROUND_HALF_UP):.2f}"


# ---------------------------------------------------------------------------
# Pure-Stdlib High-Precision Gaussian CDF, PDF & Inverse Normal (Zero SciPy!)
# ---------------------------------------------------------------------------
_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)
_INV_SQRT_2 = 1.0 / math.sqrt(2.0)


def _norm_pdf(x: float) -> float:
    return _INV_SQRT_2PI * math.exp(-0.5 * x * x)


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x * _INV_SQRT_2))


def _norm_ppf(p: float) -> float:
    """Inverse standard normal CDF Phi^{-1}(p) to ~1e-15 accuracy (Acklam + Halley)."""
    if not (0.0 < p < 1.0):
        raise ValueError(f"Probability p must lie strictly in (0, 1), got {p}")

    # Peter John Acklam's rational approximation coefficients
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

    if p < p_low:
        q = math.sqrt(-2.0 * math.log(p))
        x = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q) + 1.0
        )
    elif p <= p_high:
        q = p - 0.5
        r = q * q
        x = (
            (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q
        ) / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
    else:
        q = math.sqrt(-2.0 * math.log(1.0 - p))
        x = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q) + 1.0
        )

    # 2 Halley refinement iterations using exact math.erf / pdf -> ~1e-15 accuracy
    for _ in range(2):
        err = _norm_cdf(x) - p
        pdf = _norm_pdf(x)
        if pdf <= 0.0:
            break
        u = err / pdf
        denom = 1.0 + 0.5 * x * u
        if denom == 0.0:
            break
        x -= u / denom
    return x


# ===========================================================================
# MODE 1: DEONTIC LEGAL CONTRACT ANALYZER
# ===========================================================================
_MODALITY_ALIASES: dict[str, str] = {
    "OBLIGATED": "OBLIGATED",
    "O": "OBLIGATED",
    "MUST": "OBLIGATED",
    "SHALL": "OBLIGATED",
    "OBLIGATION": "OBLIGATED",
    "REQUIRED": "OBLIGATED",
    "PERMITTED": "PERMITTED",
    "P": "PERMITTED",
    "MAY": "PERMITTED",
    "PERMISSION": "PERMITTED",
    "ALLOWED": "PERMITTED",
    "PROHIBITED": "PROHIBITED",
    "F": "PROHIBITED",
    "FORBIDDEN": "PROHIBITED",
    "MUST_NOT": "PROHIBITED",
    "MUST NOT": "PROHIBITED",
    "SHALL_NOT": "PROHIBITED",
    "SHALL NOT": "PROHIBITED",
    "PROHIBITION": "PROHIBITED",
}

_COND_TOKEN_RE = re.compile(
    r"""
    (?P<WS>\s+)
    |(?P<OP>==|!=|<=|>=|&&|\|\||[()!<>,\[\]])
    |(?P<NUM>-?\d+(?:\.\d+)?)
    |(?P<STR>'(?:\\.|[^'\\])*'|"(?:\\.|[^"\\])*")
    |(?P<IDENT>[A-Za-z_][A-Za-z0-9_.\-]*)
    """,
    re.VERBOSE,
)


class _ConditionParser:
    """Safe recursive-descent boolean & comparison expression parser (ZERO eval)."""

    def __init__(self, expr: str) -> None:
        if len(expr) > _MAX_CONDITION_LEN:
            raise ValueError(f"Condition exceeds max length {_MAX_CONDITION_LEN}")
        self.tokens: list[tuple[str, str]] = []
        pos = 0
        while pos < len(expr):
            m = _COND_TOKEN_RE.match(expr, pos)
            if not m:
                raise ValueError(f"Unexpected character in condition at pos {pos}: {expr[pos:pos + 20]!r}")
            kind = m.lastgroup
            text = m.group()
            pos = m.end()
            if kind == "WS":
                continue
            assert kind is not None
            if kind == "IDENT":
                low = text.lower()
                if low in ("and", "or", "not", "in", "true", "false", "none", "null"):
                    self.tokens.append((low.upper(), text))
                else:
                    self.tokens.append(("IDENT", text))
            else:
                self.tokens.append((kind, text))
        self.tokens.append(("EOF", ""))
        self.idx = 0
        self.depth = 0
        self.referenced_vars: set[str] = set()
        self.pure_propositional: bool = True

    def _peek(self) -> tuple[str, str]:
        return self.tokens[self.idx]

    def _consume(self, expected_kind: str | None = None, expected_val: str | None = None) -> tuple[str, str]:
        tok = self.tokens[self.idx]
        if expected_kind is not None and tok[0] != expected_kind:
            raise ValueError(f"Expected {expected_kind}, got {tok}")
        if expected_val is not None and tok[1] != expected_val:
            raise ValueError(f"Expected {expected_val!r}, got {tok[1]!r}")
        self.idx += 1
        return tok

    def parse(self) -> tuple[Any, set[str], bool]:
        node = self._parse_or()
        if self._peek()[0] != "EOF":
            raise ValueError(f"Unexpected trailing token in condition: {self._peek()}")
        return node, self.referenced_vars, self.pure_propositional

    def _enter(self) -> None:
        self.depth += 1
        if self.depth > _MAX_CONDITION_DEPTH:
            raise ValueError(f"Condition nesting exceeds max depth {_MAX_CONDITION_DEPTH}")

    def _exit(self) -> None:
        self.depth -= 1

    def _parse_or(self) -> Any:
        self._enter()
        try:
            left = self._parse_and()
            while self._peek()[0] == "OR" or self._peek() == ("OP", "||"):
                self._consume()
                right = self._parse_and()
                left = ("or", left, right)
            return left
        finally:
            self._exit()

    def _parse_and(self) -> Any:
        self._enter()
        try:
            left = self._parse_not()
            while self._peek()[0] == "AND" or self._peek() == ("OP", "&&"):
                self._consume()
                right = self._parse_not()
                left = ("and", left, right)
            return left
        finally:
            self._exit()

    def _parse_not(self) -> Any:
        self._enter()
        try:
            if self._peek()[0] == "NOT" or self._peek() == ("OP", "!"):
                self._consume()
                return ("not", self._parse_not())
            return self._parse_comparison()
        finally:
            self._exit()

    def _parse_comparison(self) -> Any:
        left = self._parse_atom()
        tok = self._peek()
        if tok[0] == "OP" and tok[1] in ("==", "!=", "<", "<=", ">", ">="):
            op = self._consume()[1]
            self.pure_propositional = False
            right = self._parse_atom()
            return ("cmp", op, left, right)
        if tok[0] == "IN":
            self._consume()
            self.pure_propositional = False
            right = self._parse_atom()
            return ("cmp", "in", left, right)
        if tok[0] == "NOT" and self.idx + 1 < len(self.tokens) and self.tokens[self.idx + 1][0] == "IN":
            self._consume()
            self._consume()
            self.pure_propositional = False
            right = self._parse_atom()
            return ("cmp", "not_in", left, right)
        return left

    def _parse_atom(self) -> Any:
        tok = self._peek()
        if tok == ("OP", "("):
            self._consume()
            node = self._parse_or()
            self._consume("OP", ")")
            return node
        if tok == ("OP", "["):
            self._consume()
            self.pure_propositional = False
            items: list[Any] = []
            if self._peek() != ("OP", "]"):
                items.append(self._parse_atom())
                while self._peek() == ("OP", ","):
                    self._consume()
                    if self._peek() == ("OP", "]"):
                        break
                    items.append(self._parse_atom())
            self._consume("OP", "]")
            return ("list", items)
        if tok[0] == "TRUE":
            self._consume()
            return ("lit", True)
        if tok[0] == "FALSE":
            self._consume()
            return ("lit", False)
        if tok[0] in ("NONE", "NULL"):
            self._consume()
            self.pure_propositional = False
            return ("lit", None)
        if tok[0] == "NUM":
            self._consume()
            self.pure_propositional = False
            val = float(tok[1]) if "." in tok[1] else int(tok[1])
            return ("lit", val)
        if tok[0] == "STR":
            self._consume()
            self.pure_propositional = False
            raw = tok[1][1:-1]
            # Basic escape unescaping
            raw = raw.replace(r"\"", '"').replace(r"\'", "'").replace(r"\\", "\\")
            return ("lit", raw)
        if tok[0] == "IDENT":
            self._consume()
            self.referenced_vars.add(tok[1])
            return ("var", tok[1])
        raise ValueError(f"Unexpected token in condition: {tok}")


def _compile_condition(cond: Any) -> tuple[Any, set[str], bool]:
    """Compile condition (None/bool/str/dict/list) into safe internal AST."""
    if cond is None:
        return ("lit", True), set(), True
    if isinstance(cond, bool):
        return ("lit", cond), set(), True
    if isinstance(cond, str):
        s = cond.strip()
        if not s:
            return ("lit", True), set(), True
        return _ConditionParser(s).parse()
    if isinstance(cond, list):
        if not cond:
            return ("lit", True), set(), True
        refs: set[str] = set()
        pure = True
        acc, r0, p0 = _compile_condition(cond[0])
        refs |= r0
        pure = pure and p0
        for item in cond[1:]:
            node, ri, pi = _compile_condition(item)
            refs |= ri
            pure = pure and pi
            acc = ("and", acc, node)
        return acc, refs, pure
    if isinstance(cond, dict):
        if "all" in cond:
            return _compile_condition(cond["all"])
        if "any" in cond:
            items = cond["any"]
            if not isinstance(items, list) or not items:
                return ("lit", False), set(), True
            refs = set()
            pure = True
            acc, r0, p0 = _compile_condition(items[0])
            refs |= r0
            pure = pure and p0
            for item in items[1:]:
                node, ri, pi = _compile_condition(item)
                refs |= ri
                pure = pure and pi
                acc = ("or", acc, node)
            return acc, refs, pure
        if "not" in cond:
            sub, r, p = _compile_condition(cond["not"])
            return ("not", sub), r, p
        if "fact" in cond:
            fname = str(cond["fact"])
            op = str(cond.get("op", "==")).strip()
            val = cond.get("value", True)
            if op == "==" and isinstance(val, bool):
                node = ("var", fname) if val else ("not", ("var", fname))
                return node, {fname}, True
            return ("cmp", op, ("var", fname), ("lit", val)), {fname}, False
        # Plain fact-match dict: {"a": True, "b": {">": 5}}
        nodes: list[Any] = []
        refs = set()
        pure = True
        for k, v in cond.items():
            refs.add(str(k))
            if isinstance(v, bool):
                nodes.append(("var", str(k)) if v else ("not", ("var", str(k))))
            elif isinstance(v, dict):
                pure = False
                for op, rhs in v.items():
                    nodes.append(("cmp", str(op), ("var", str(k)), ("lit", rhs)))
            else:
                pure = False
                nodes.append(("cmp", "==", ("var", str(k)), ("lit", v)))
        if not nodes:
            return ("lit", True), set(), True
        acc = nodes[0]
        for n in nodes[1:]:
            acc = ("and", acc, n)
        return acc, refs, pure
    raise ValueError(f"Unsupported condition type: {type(cond).__name__}")


def _lookup_fact(name: str, facts: dict[str, Any], unprovided: set[str]) -> Any:
    if name in facts:
        return facts[name]
    # Dotted lookup in nested dict
    if "." in name:
        cur: Any = facts
        found = True
        for part in name.split("."):
            if isinstance(cur, dict) and part in cur:
                cur = cur[part]
            else:
                found = False
                break
        if found:
            return cur
    unprovided.add(name)
    return False


def _eval_cond_ast(node: Any, facts: dict[str, Any], unprovided: set[str]) -> Any:
    tag = node[0]
    if tag == "lit":
        return node[1]
    if tag == "var":
        return _lookup_fact(node[1], facts, unprovided)
    if tag == "list":
        return [_eval_cond_ast(x, facts, unprovided) for x in node[1]]
    if tag == "not":
        return not bool(_eval_cond_ast(node[1], facts, unprovided))
    if tag == "and":
        return bool(_eval_cond_ast(node[1], facts, unprovided)) and bool(
            _eval_cond_ast(node[2], facts, unprovided)
        )
    if tag == "or":
        return bool(_eval_cond_ast(node[1], facts, unprovided)) or bool(
            _eval_cond_ast(node[2], facts, unprovided)
        )
    if tag == "cmp":
        op = node[1]
        lhs = _eval_cond_ast(node[2], facts, unprovided)
        rhs = _eval_cond_ast(node[3], facts, unprovided)
        if op == "==":
            return lhs == rhs
        if op == "!=":
            return lhs != rhs
        if op == "in":
            try:
                return lhs in rhs
            except TypeError:
                return False
        if op == "not_in":
            try:
                return lhs not in rhs
            except TypeError:
                return True
        # Ordering comparisons: fail cleanly to False on incompatible types (e.g. missing fact False vs str)
        if isinstance(lhs, bool) or isinstance(rhs, bool):
            return False
        try:
            if op == "<":
                return lhs < rhs
            if op == "<=":
                return lhs <= rhs
            if op == ">":
                return lhs > rhs
            if op == ">=":
                return lhs >= rhs
        except TypeError:
            return False
        raise ValueError(f"Unsupported comparison operator '{op}'")
    raise ValueError(f"Unknown condition AST node: {tag}")


def _propositional_conjunction_sat(ast1: Any, ast2: Any, vars_union: set[str]) -> tuple[bool | None, dict[str, bool] | None]:
    """Exact SAT check for (ast1 AND ast2) when propositional and <= _MAX_SAT_VARS vars."""
    if len(vars_union) > _MAX_SAT_VARS:
        return None, None
    var_list = sorted(vars_union)
    n = len(var_list)
    combined = ("and", ast1, ast2)
    dummy_missing: set[str] = set()
    for mask in range(1 << n):
        assign = {var_list[i]: bool((mask >> i) & 1) for i in range(n)}
        if bool(_eval_cond_ast(combined, assign, dummy_missing)):
            return True, assign
    return False, None


def _canon_key(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.strip().lower()).strip("_")


def _modalities_conflict(m1: str, m2: str) -> str | None:
    pair = {m1, m2}
    if pair == {"OBLIGATED", "PROHIBITED"}:
        return "OBLIGATED_VS_PROHIBITED"
    if pair == {"PERMITTED", "PROHIBITED"}:
        return "PERMITTED_VS_PROHIBITED"
    return None


def _clause_dominates(a: dict[str, Any], b: dict[str, Any]) -> tuple[bool, str]:
    """Return (True, reason) if clause `a` strictly overrides clause `b`."""
    a_ids = {a["id"], a["section"]} - {""}
    b_ids = {b["id"], b["section"]} - {""}
    a_overrides = set(a["overrides"])
    b_subject_to = set(b["subject_to"])
    if a_overrides & b_ids:
        return True, "explicit_override"
    if b_subject_to & a_ids:
        return True, "subject_to_clause"
    if a["precedence"] > b["precedence"]:
        return True, "higher_precedence"
    return False, ""


def _resolve_active_group(group: list[dict[str, Any]]) -> dict[str, Any]:
    """Evaluate conflicts and precedence resolution for active clauses on one (party, action)."""
    modalities_present = {c["modality"] for c in group}
    has_raw_conflict = "PROHIBITED" in modalities_present and (
        "OBLIGATED" in modalities_present or "PERMITTED" in modalities_present
    )

    if not has_raw_conflict:
        eff = "OBLIGATED" if "OBLIGATED" in modalities_present else (
            "PROHIBITED" if "PROHIBITED" in modalities_present else "PERMITTED"
        )
        return {
            "had_conflict": False,
            "resolved": True,
            "effective_modality": eff,
            "conflict_type": None,
            "winning_clauses": [c["id"] for c in group],
            "overridden_clauses": [],
            "resolution_reasons": [],
            "precedence_cycle": False,
        }

    # Build strict dominance edges among clauses in the group
    n = len(group)
    dom_edges: dict[int, set[int]] = {i: set() for i in range(n)}
    reasons: dict[tuple[int, int], str] = {}
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            dom, rsn = _clause_dominates(group[i], group[j])
            if dom:
                dom_edges[i].add(j)
                reasons[(i, j)] = rsn

    # Check for any dominance cycle (2-cycle or >=3-cycle) via Tarjan SCC
    str_nodes = [str(i) for i in range(n)]
    str_adj = {str(i): {str(j) for j in dom_edges[i]} for i in range(n)}
    dom_sccs = _tarjan_scc(str_nodes, str_adj)
    cyclic_indices: set[int] = set()
    for comp in dom_sccs:
        if len(comp) > 1:
            for item in comp:
                cyclic_indices.add(int(item))

    precedence_cycle = len(cyclic_indices) > 0

    # Maximal (undominated) elements excluding dominance edges inside a cycle
    dominated: set[int] = set()
    used_reasons: set[str] = set()
    for i in range(n):
        for j in dom_edges[i]:
            if i in cyclic_indices and j in cyclic_indices:
                continue
            dominated.add(j)
            used_reasons.add(reasons[(i, j)])

    maximal_indices = [i for i in range(n) if i not in dominated]
    maximal_clauses = [group[i] for i in maximal_indices]
    overridden_clauses = [group[i] for i in range(n) if i in dominated]
    max_modalities = {c["modality"] for c in maximal_clauses}

    still_conflicting = "PROHIBITED" in max_modalities and (
        "OBLIGATED" in max_modalities or "PERMITTED" in max_modalities
    )

    # Determine primary conflict type (O vs F takes precedence over P vs F)
    raw_conflict_type = (
        "OBLIGATED_VS_PROHIBITED"
        if ("OBLIGATED" in modalities_present and "PROHIBITED" in modalities_present)
        else "PERMITTED_VS_PROHIBITED"
    )

    if still_conflicting or precedence_cycle:
        rem_conflict_type = (
            "OBLIGATED_VS_PROHIBITED"
            if ("OBLIGATED" in max_modalities and "PROHIBITED" in max_modalities)
            else raw_conflict_type
        )
        return {
            "had_conflict": True,
            "resolved": False,
            "effective_modality": "CONFLICT",
            "conflict_type": rem_conflict_type,
            "winning_clauses": [],
            "conflicting_clauses": [c["id"] for c in maximal_clauses],
            "overridden_clauses": [c["id"] for c in overridden_clauses],
            "resolution_reasons": sorted(used_reasons),
            "precedence_cycle": precedence_cycle,
        }

    eff = "OBLIGATED" if "OBLIGATED" in max_modalities else (
        "PROHIBITED" if "PROHIBITED" in max_modalities else "PERMITTED"
    )
    return {
        "had_conflict": True,
        "resolved": True,
        "effective_modality": eff,
        "conflict_type": raw_conflict_type,
        "winning_clauses": [c["id"] for c in maximal_clauses],
        "overridden_clauses": [c["id"] for c in overridden_clauses],
        "resolution_reasons": sorted(used_reasons),
        "precedence_cycle": False,
    }


def _solve_deontic_rules(params: dict[str, Any]) -> dict[str, Any]:
    raw_clauses = params.get("clauses")
    if not isinstance(raw_clauses, list) or not raw_clauses:
        raise ValueError("'clauses' must be a non-empty list of structured clause dicts")
    if len(raw_clauses) > _MAX_CLAUSES:
        raise ValueError(f"Too many clauses ({len(raw_clauses)} > {_MAX_CLAUSES})")

    facts = params.get("facts") or {}
    if not isinstance(facts, dict):
        raise ValueError("'facts' must be a dict mapping fact names to values")

    query_party = params.get("party")
    check_global = bool(params.get("check_global_conflicts", True))

    parsed_clauses: list[dict[str, Any]] = []
    all_named_parties: dict[str, str] = {}

    for idx, rc in enumerate(raw_clauses, start=1):
        if not isinstance(rc, dict):
            raise ValueError(f"clauses[{idx - 1}] must be a dict")
        cid = str(rc.get("id", f"C{idx}")).strip() or f"C{idx}"
        section = str(rc.get("section", "")).strip()
        party_raw = str(rc.get("party", "")).strip()
        if not party_raw:
            raise ValueError(f"Clause '{cid}' is missing required 'party'")
        party_key = "*" if party_raw.lower() in ("*", "all", "any", "every_party", "all_parties") else _canon_key(party_raw)
        if party_key != "*":
            all_named_parties.setdefault(party_key, party_raw)

        mod_raw = str(rc.get("modality", "")).strip().upper()
        modality = _MODALITY_ALIASES.get(mod_raw)
        if modality is None:
            raise ValueError(
                f"Clause '{cid}' has invalid modality '{rc.get('modality')}'; "
                "expected OBLIGATED, PERMITTED, or PROHIBITED"
            )

        action_raw = str(rc.get("action", "")).strip()
        if not action_raw:
            raise ValueError(f"Clause '{cid}' is missing required 'action'")
        action_key = _canon_key(action_raw)

        prec_val = rc.get("precedence", rc.get("priority", 0))
        precedence = _as_float(prec_val, f"clauses[{idx - 1}].precedence")

        overrides_raw = rc.get("overrides", rc.get("notwithstanding", rc.get("exception_to", [])))
        if isinstance(overrides_raw, str):
            overrides = [overrides_raw.strip()] if overrides_raw.strip() else []
        elif isinstance(overrides_raw, list):
            overrides = [str(x).strip() for x in overrides_raw if str(x).strip()]
        else:
            overrides = []

        subj_raw = rc.get("subject_to", [])
        if isinstance(subj_raw, str):
            subject_to = [subj_raw.strip()] if subj_raw.strip() else []
        elif isinstance(subj_raw, list):
            subject_to = [str(x).strip() for x in subj_raw if str(x).strip()]
        else:
            subject_to = []

        cond_ast, cond_vars, pure_prop = _compile_condition(rc.get("condition"))

        parsed_clauses.append({
            "id": cid,
            "section": section,
            "party": party_raw,
            "party_key": party_key,
            "modality": modality,
            "action": action_raw,
            "action_key": action_key,
            "precedence": precedence,
            "overrides": overrides,
            "subject_to": subject_to,
            "condition": rc.get("condition"),
            "_ast": cond_ast,
            "_vars": cond_vars,
            "_pure_prop": pure_prop,
        })

    if query_party:
        qpk = _canon_key(str(query_party))
        if qpk and qpk not in all_named_parties:
            all_named_parties[qpk] = str(query_party).strip()
    if not all_named_parties:
        all_named_parties["all"] = "All"

    # Evaluate active clauses under provided facts
    active_clauses: list[dict[str, Any]] = []
    inactive_clauses: list[dict[str, Any]] = []
    unprovided_facts: set[str] = set()

    for c in parsed_clauses:
        local_missing: set[str] = set()
        is_active = bool(_eval_cond_ast(c["_ast"], facts, local_missing))
        unprovided_facts |= local_missing
        entry = {
            "id": c["id"],
            "section": c["section"],
            "party": c["party"],
            "modality": c["modality"],
            "action": c["action"],
            "precedence": c["precedence"],
            "active": is_active,
        }
        if is_active:
            active_clauses.append(c)
        else:
            inactive_clauses.append(entry)

    # Expand universal "*" party clauses onto every named party
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    action_display: dict[str, str] = {}
    for c in active_clauses:
        action_display.setdefault(c["action_key"], c["action"])
        if c["party_key"] == "*":
            for pk in all_named_parties:
                grouped[(pk, c["action_key"])].append(c)
        else:
            grouped[(c["party_key"], c["action_key"])].append(c)

    unresolved_conflicts: list[dict[str, Any]] = []
    resolved_conflicts: list[dict[str, Any]] = []
    party_positions: dict[str, dict[str, Any]] = {
        pname: {
            "obligated": [],
            "permitted": [],
            "prohibited": [],
            "conflicted": [],
        }
        for pname in all_named_parties.values()
    }
    clause_by_id = {c["id"]: c for c in parsed_clauses}

    for (pk, ak), group in sorted(grouped.items()):
        pname = all_named_parties[pk]
        aname = action_display[ak]
        res = _resolve_active_group(group)

        if res["had_conflict"]:
            record = {
                "party": pname,
                "action": aname,
                "conflict_type": res["conflict_type"],
                "resolved": res["resolved"],
                "effective_modality": res["effective_modality"],
                "winning_clauses": res["winning_clauses"],
                "overridden_clauses": res["overridden_clauses"],
                "resolution_reasons": res["resolution_reasons"],
                "precedence_cycle": res["precedence_cycle"],
                "involved_clauses": [
                    {
                        "id": c["id"],
                        "section": c["section"],
                        "modality": c["modality"],
                        "precedence": c["precedence"],
                    }
                    for c in group
                ],
            }
            if res["resolved"]:
                resolved_conflicts.append(record)
            else:
                record["conflicting_clauses"] = res["conflicting_clauses"]
                unresolved_conflicts.append(record)

        pos = party_positions[pname]
        eff = res["effective_modality"]
        detail = {
            "action": aname,
            "modality": eff,
            "supporting_clauses": res["winning_clauses"] if res["resolved"] else res.get("conflicting_clauses", []),
            "sections": [
                clause_by_id[cid]["section"]
                for cid in (res["winning_clauses"] if res["resolved"] else res.get("conflicting_clauses", []))
                if clause_by_id[cid]["section"]
            ],
        }
        if eff == "OBLIGATED":
            pos["obligated"].append(detail)
        elif eff == "PERMITTED":
            pos["permitted"].append(detail)
        elif eff == "PROHIBITED":
            pos["prohibited"].append(detail)
        else:
            pos["conflicted"].append(detail)

    # Potential (latent) pairwise conflict scan across all clauses regardless of current facts
    potential_conflicts: list[dict[str, Any]] = []
    if check_global:
        n_all = len(parsed_clauses)
        for i in range(n_all):
            c1 = parsed_clauses[i]
            for j in range(i + 1, n_all):
                c2 = parsed_clauses[j]
                if c1["action_key"] != c2["action_key"]:
                    continue
                same_party = (
                    c1["party_key"] == c2["party_key"]
                    or c1["party_key"] == "*"
                    or c2["party_key"] == "*"
                )
                if not same_party:
                    continue
                ctype = _modalities_conflict(c1["modality"], c2["modality"])
                if ctype is None:
                    continue
                sat: bool | None = None
                witness: dict[str, bool] | None = None
                if c1["_pure_prop"] and c2["_pure_prop"]:
                    sat, witness = _propositional_conjunction_sat(
                        c1["_ast"], c2["_ast"], c1["_vars"] | c2["_vars"]
                    )
                    if sat is False:
                        continue  # Mutually exclusive conditions — no conflict possible!
                d12, r12 = _clause_dominates(c1, c2)
                d21, r21 = _clause_dominates(c2, c1)
                if d12 and not d21:
                    resolvable = True
                    winner = c1["id"]
                    reason = r12
                elif d21 and not d12:
                    resolvable = True
                    winner = c2["id"]
                    reason = r21
                else:
                    resolvable = False
                    winner = None
                    reason = "equal_precedence_no_override" if not (d12 and d21) else "mutual_override_cycle"
                potential_conflicts.append({
                    "party": c1["party"] if c1["party_key"] != "*" else c2["party"],
                    "action": c1["action"],
                    "clause_a": c1["id"],
                    "clause_b": c2["id"],
                    "sections": [c1["section"], c2["section"]],
                    "modalities": [c1["modality"], c2["modality"]],
                    "conflict_type": ctype,
                    "simultaneously_satisfiable": sat if sat is not None else "unknown_non_propositional",
                    "witness_facts": witness,
                    "resolved_by_precedence": resolvable,
                    "winning_clause": winner,
                    "resolution_reason": reason,
                })

    result: dict[str, Any] = {
        "ok": True,
        "op": "deontic_rules",
        "consistent": len(unresolved_conflicts) == 0,
        "total_clauses": len(parsed_clauses),
        "active_clause_ids": [c["id"] for c in active_clauses],
        "inactive_clause_ids": [c["id"] for c in inactive_clauses],
        "unprovided_facts": sorted(unprovided_facts),
        "unresolved_conflicts": unresolved_conflicts,
        "resolved_conflicts": resolved_conflicts,
        "potential_conflicts": potential_conflicts,
        "party_positions": party_positions,
    }
    if query_party:
        qpk = _canon_key(str(query_party))
        pname = all_named_parties.get(qpk, str(query_party).strip())
        result["queried_party"] = pname
        result["queried_party_position"] = party_positions.get(pname, {})
    return result


# ---------------------------------------------------------------------------
# Contract Text Structural Linter + Tarjan SCC Circular Definition Detector
# ---------------------------------------------------------------------------
_SECTION_HEADER_RE = re.compile(
    r"""(?mx)
    ^\s*
    (?:
        (?:Section|SECTION|Sec\.|Article|ARTICLE|Clause|CLAUSE)\s+
        (?P<kw_num>\d+(?:\.\d+)*|[IVXLCDM]+)\.?(?:\s*[:\-—])?\b
        |
        (?P<bare_num>\d+(?:\.\d+)+|\d+\.)\s+(?=[A-Z"(])
    )
    """
)

_SECTION_REF_RE = re.compile(
    r"""(?x)
    \b(?P<kind>Sections?|Secs?\.|Articles?|Clauses?|Subsections?|§)\s+
    (?P<list>
        (?:\d+(?:\.\d+)*(?:\([a-z0-9]+\))?|[IVXLCDM]+)
        (?:\s*(?:,\s*(?:and\s+)?|\s+and\s+|\s+or\s+)(?:\d+(?:\.\d+)*(?:\([a-z0-9]+\))?))*
    )
    """
)

_DEF_MEANING_RE = re.compile(
    r"""(?x)
    ["“](?P<term>[A-Z][A-Za-z0-9/\- ]{0,70}?)["”]
    \s+
    (?:means|shall\s+mean|refers\s+to|is\s+defined\s+as|(?:shall\s+)?(?:have|has)\s+the\s+meaning(?:\s+set\s+forth\s+in)?)
    \b
    """
)

_DEF_PAREN_RE = re.compile(
    r"""(?x)
    \(\s*
    (?:(?:the|a|an|each,?\s+(?:a|an)?|collectively,?\s+(?:the)?|hereinafter(?:\s+referred\s+to\s+as)?)\s+)?
    ["“](?P<term>[A-Z][A-Za-z0-9/\- ]{0,70}?)["”]
    \s*\)
    """
)

_QUOTED_CAP_TERM_RE = re.compile(r'["“]([A-Z][A-Za-z0-9/\- ]{1,60}?)["”]')

# Standard non-defined English proper nouns, headings, calendar & legal entity words
_STANDARD_CAP_ALLOWLIST: frozenset[str] = frozenset({
    "I", "A", "An", "The", "This", "That", "These", "Those", "Each", "Any", "All", "No", "Not",
    "If", "In", "On", "At", "By", "For", "To", "Of", "From", "With", "Without", "Under", "Upon",
    "Section", "Sections", "Sec", "Article", "Articles", "Clause", "Clauses", "Subsection",
    "Exhibit", "Exhibits", "Schedule", "Schedules", "Appendix", "Appendices", "Annex", "Annexes",
    "Recitals", "Definitions", "Miscellaneous", "General", "Notices", "Signatures", "Witnesseth",
    "Whereas", "WHEREAS", "Therefore", "THEREFORE", "NOW", "IN", "WITNESS", "WHEREOF",
    "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday",
    "January", "February", "March", "April", "May", "June", "July", "August",
    "September", "October", "November", "December",
    "US", "USA", "U.S.", "U.S.A.", "UK", "EU", "USD", "EUR", "GBP", "GAAP", "IRS", "SEC", "FTC",
    "United States", "United States of America", "New York", "Delaware", "California", "Texas",
    "Massachusetts", "Illinois", "Florida", "Washington", "London", "England", "Wales",
    "State", "Federal", "Court", "Courts", "Supreme Court", "District Court",
    "Inc", "Corp", "Corporation", "LLC", "LLP", "Ltd", "Limited", "LP", "Co", "Company",
    "PLC", "GmbH", "NA", "N.A.", "Mr", "Mrs", "Ms", "Dr", "CEO", "CFO", "CTO", "COO",
    "EST", "EDT", "PST", "PDT", "CST", "CDT", "UTC", "GMT", "AM", "PM",
})

_ENTITY_SUFFIXES: frozenset[str] = frozenset({
    "Inc", "Inc.", "Corp", "Corp.", "Corporation", "LLC", "L.L.C.", "LLP", "L.L.P.",
    "Ltd", "Ltd.", "Limited", "LP", "L.P.", "Co", "Co.", "PLC", "GmbH", "N.A.",
})

_MINOR_CONNECTORS: frozenset[str] = frozenset({"of", "the", "and", "or", "for", "in", "to", "by", "on", "at"})


def _tarjan_scc(nodes: list[str], adj: dict[str, set[str]]) -> list[list[str]]:
    """Iterative Tarjan's Strongly Connected Components algorithm (zero recursion limit risk)."""
    index_counter = 0
    indices: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    on_stack: set[str] = set()
    tarjan_stack: list[str] = []
    sccs: list[list[str]] = []

    for start in nodes:
        if start in indices:
            continue
        # Call stack frames: (node, iterator_over_neighbors, entered_bool)
        call_stack: list[tuple[str, list[str], int]] = [(start, sorted(adj.get(start, ())), 0)]
        indices[start] = lowlink[start] = index_counter
        index_counter += 1
        tarjan_stack.append(start)
        on_stack.add(start)

        while call_stack:
            v, nbrs, pos = call_stack[-1]
            if pos < len(nbrs):
                call_stack[-1] = (v, nbrs, pos + 1)
                w = nbrs[pos]
                if w not in indices:
                    indices[w] = lowlink[w] = index_counter
                    index_counter += 1
                    tarjan_stack.append(w)
                    on_stack.add(w)
                    call_stack.append((w, sorted(adj.get(w, ())), 0))
                elif w in on_stack:
                    if indices[w] < lowlink[v]:
                        lowlink[v] = indices[w]
            else:
                call_stack.pop()
                if call_stack:
                    parent = call_stack[-1][0]
                    if lowlink[v] < lowlink[parent]:
                        lowlink[parent] = lowlink[v]
                if lowlink[v] == indices[v]:
                    comp: list[str] = []
                    while True:
                        w = tarjan_stack.pop()
                        on_stack.remove(w)
                        comp.append(w)
                        if w == v:
                            break
                    sccs.append(sorted(comp))
    return sccs


def _find_cycle_witness(scc: list[str], adj: dict[str, set[str]]) -> list[str]:
    """Find a canonical elementary cycle witness within a strongly connected component."""
    scc_set = set(scc)
    start = scc[0]
    if start in adj.get(start, ()):
        return [start, start]
    # BFS shortest path from start back to start inside scc_set
    queue: deque[tuple[str, list[str]]] = deque()
    visited: set[str] = set()
    for nxt in sorted(adj.get(start, ())):
        if nxt in scc_set:
            if nxt == start:
                return [start, start]
            queue.append((nxt, [start, nxt]))
            visited.add(nxt)
    while queue:
        cur, path = queue.popleft()
        for nxt in sorted(adj.get(cur, ())):
            if nxt not in scc_set:
                continue
            if nxt == start:
                return path + [start]
            if nxt not in visited:
                visited.add(nxt)
                queue.append((nxt, path + [nxt]))
    return scc + [start]


def _term_variants(term: str) -> set[str]:
    """Generate singular/plural variants for clean legal term matching."""
    t = term.strip()
    variants = {t}
    if t.endswith("y") and len(t) > 2 and t[-2] not in "aeiou":
        variants.add(t[:-1] + "ies")
    elif t.endswith("ies") and len(t) > 4:
        variants.add(t[:-3] + "y")
    if t.endswith("s"):
        variants.add(t[:-1])
        if t.endswith("es") and len(t) > 3:
            variants.add(t[:-2])
    else:
        variants.add(t + "s")
        if t.endswith(("s", "x", "z", "ch", "sh")):
            variants.add(t + "es")
    return variants


def _solve_contract_lint(params: dict[str, Any]) -> dict[str, Any]:
    text = params.get("contract_text", params.get("text", ""))
    if not isinstance(text, str):
        raise ValueError("'contract_text' must be a string")
    if len(text) > _MAX_TEXT_CHARS:
        raise ValueError(f"'contract_text' exceeds max length {_MAX_TEXT_CHARS}")

    extra_defs = params.get("definitions") or {}
    if not isinstance(extra_defs, dict):
        raise ValueError("'definitions' must be a dict mapping term -> definition body")
    declared_sections_input = params.get("declared_sections") or []
    ignore_terms = set(_STANDARD_CAP_ALLOWLIST)
    for t in params.get("ignore_terms") or []:
        ignore_terms.add(str(t).strip())

    # 1. Extract declared sections
    defined_sections: dict[str, int] = {}
    lines = text.splitlines()
    for lineno, line in enumerate(lines, start=1):
        m = _SECTION_HEADER_RE.match(line)
        if m:
            sec = m.group("kw_num") or m.group("bare_num")
            if sec:
                sec_clean = sec.rstrip(".")
                defined_sections.setdefault(sec_clean, lineno)
    for s in declared_sections_input:
        sc = re.sub(r"^(?:Section|Sec\.|Article|Clause)\s+", "", str(s).strip(), flags=re.IGNORECASE).rstrip(".")
        if sc:
            defined_sections.setdefault(sc, 0)

    # Track inline subsection labels like "(a)" under their enclosing section
    section_subsections: dict[str, set[str]] = defaultdict(set)
    current_sec: str | None = None
    for lineno, line in enumerate(lines, start=1):
        m = _SECTION_HEADER_RE.match(line)
        if m:
            sec = (m.group("kw_num") or m.group("bare_num") or "").rstrip(".")
            if sec:
                current_sec = sec
        if current_sec:
            for sub_m in re.finditer(r"(?:^|\s)\(([a-z0-9]{1,3})\)", line):
                section_subsections[current_sec].add(sub_m.group(1))

    # 2. Scan for section cross-references & detect dangling references
    valid_refs: list[dict[str, Any]] = []
    dangling_refs: list[dict[str, Any]] = []
    seen_dangling: set[tuple[str, int]] = set()

    for lineno, line in enumerate(lines, start=1):
        # Skip the header prefix itself on a section heading line
        header_match = _SECTION_HEADER_RE.match(line)
        scan_start = header_match.end() if header_match else 0
        for m in _SECTION_REF_RE.finditer(line, scan_start):
            kind = m.group("kind")
            raw_list = m.group("list")
            items = re.findall(r"\d+(?:\.\d+)*(?:\([a-z0-9]+\))?|[IVXLCDM]+", raw_list)
            for item in items:
                base_match = re.match(r"^(\d+(?:\.\d+)*|[IVXLCDM]+)(?:\(([a-z0-9]+)\))?$", item)
                if not base_match:
                    continue
                base_id = base_match.group(1)
                sub_id = base_match.group(2)
                # Ignore single uppercase letter "I" mis-parsed as Roman numeral unless "Article I"
                if base_id == "I" and not kind.lower().startswith("article"):
                    continue
                exists = False
                if item in defined_sections:
                    exists = True
                elif base_id in defined_sections:
                    if sub_id is None:
                        exists = True
                    else:
                        # Valid if the subclause appears inside base_id or base_id has no parsed subclauses
                        exists = (sub_id in section_subsections.get(base_id, set())) or (
                            not section_subsections.get(base_id)
                        )
                ref_label = f"{kind.rstrip('s.')} {item}" if kind != "§" else f"§ {item}"
                rec = {
                    "reference": ref_label,
                    "section_id": item,
                    "line_number": lineno,
                    "context": line.strip()[:160],
                }
                if exists:
                    valid_refs.append(rec)
                else:
                    if (item, lineno) not in seen_dangling:
                        seen_dangling.add((item, lineno))
                        dangling_refs.append(rec)

    # 3. Extract defined terms and their definition bodies
    definitions: dict[str, dict[str, Any]] = {}

    def _extract_def_body(full_text: str, start_pos: int) -> str:
        # Read until blank line, next section/quoted-term definition start, or inline new definition
        tail = full_text[start_pos:]
        stop_m = re.search(
            r'\n\s*\n|\n\s*(?:["“][A-Z]|(?:Section|SECTION|Article|ARTICLE|\d+\.)\s)|(?<=\.)\s+(?=["“][A-Z][^"”]{0,70}["”]\s+(?:means|shall\s+mean|refers\s+to|is\s+defined\s+as))',
            tail,
        )
        chunk = tail[: stop_m.start()] if stop_m else tail[:1000]
        return chunk.strip()

    for m in _DEF_MEANING_RE.finditer(text):
        term = re.sub(r"\s+", " ", m.group("term").strip())
        if len(term) < 2:
            continue
        body = _extract_def_body(text, m.end())
        lineno = text.count("\n", 0, m.start()) + 1
        definitions[term] = {
            "term": term,
            "kind": "explicit_definition",
            "line_number": lineno,
            "body": body,
            "span": (m.start(), m.end()),
        }

    for m in _DEF_PAREN_RE.finditer(text):
        term = re.sub(r"\s+", " ", m.group("term").strip())
        if len(term) < 2 or term in definitions:
            continue
        lineno = text.count("\n", 0, m.start()) + 1
        # Inline parenthetical definition refers to preceding phrase on same sentence
        line_start = text.rfind("\n", 0, m.start()) + 1
        preceding = text[max(line_start, m.start() - 250) : m.start()].strip()
        definitions[term] = {
            "term": term,
            "kind": "parenthetical_definition",
            "line_number": lineno,
            "body": preceding,
            "span": (m.start(), m.end()),
        }

    for term, body in extra_defs.items():
        t_clean = re.sub(r"\s+", " ", str(term).strip())
        if t_clean:
            definitions[t_clean] = {
                "term": t_clean,
                "kind": "supplied_definition",
                "line_number": 0,
                "body": str(body),
                "span": (-1, -1),
            }

    defined_term_names = sorted(definitions.keys())
    # Build variant lookup -> canonical defined term
    variant_to_term: dict[str, str] = {}
    for dt in defined_term_names:
        for v in _term_variants(dt):
            variant_to_term.setdefault(v, dt)
        # Also allow individual capitalized headwords? No, exact term variants only!

    # 4. Build definition dependency graph & detect circular definitions via Tarjan SCC
    dep_graph: dict[str, set[str]] = {dt: set() for dt in defined_term_names}
    term_regexes: dict[str, re.Pattern[str]] = {}
    for dt in defined_term_names:
        alts = sorted(_term_variants(dt), key=len, reverse=True)
        pat = r"(?<![A-Za-z0-9])(?:" + "|".join(re.escape(a) for a in alts) + r")(?:'s)?(?![A-Za-z0-9])"
        term_regexes[dt] = re.compile(pat)

    for dt, info in definitions.items():
        body = info["body"]
        if not body:
            continue
        for target in defined_term_names:
            if term_regexes[target].search(body):
                dep_graph[dt].add(target)

    sccs = _tarjan_scc(defined_term_names, dep_graph)
    circular_definitions: list[dict[str, Any]] = []
    for comp in sccs:
        if len(comp) > 1 or (len(comp) == 1 and comp[0] in dep_graph[comp[0]]):
            witness = _find_cycle_witness(comp, dep_graph)
            circular_definitions.append({
                "terms": comp,
                "cycle": witness,
                "length": len(witness) - 1,
                "self_referential": len(comp) == 1,
            })

    # 5. Detect undefined capitalized terms & unused defined terms
    # Collect heading titles so we don't flag section titles themselves
    _TITLE_PREFIX_RE = re.compile(
        r"^[A-Z][A-Za-z0-9/\-]*(?:\s+(?:(?:of|the|and|or|for|in|to|&)\s+)?[A-Z][A-Za-z0-9/\-]*){0,6}\s*[.:]\s+"
    )
    _PURE_TITLE_RE = re.compile(
        r"^[A-Z][A-Za-z0-9/\-]*(?:\s+(?:(?:of|the|and|or|for|in|to|&)\s+)?[A-Z][A-Za-z0-9/\-]*){0,8}\.?$"
    )
    body_lines_cleaned: list[tuple[int, str]] = []
    for lineno, line in enumerate(lines, start=1):
        hm = _SECTION_HEADER_RE.match(line)
        if hm:
            rest = line[hm.end() :].lstrip(" .:-—\t")
            if not rest or _PURE_TITLE_RE.match(rest):
                continue
            tm = _TITLE_PREFIX_RE.match(rest)
            if tm:
                after_title = rest[tm.end() :].strip()
                if after_title:
                    body_lines_cleaned.append((lineno, after_title))
            else:
                body_lines_cleaned.append((lineno, rest))
        else:
            body_lines_cleaned.append((lineno, line))

    # Build a mask of defined-term header spans so we don't re-flag the LHS `"Term" means`
    def_lhs_terms = set(defined_term_names)
    known_variants = set(variant_to_term.keys()) | ignore_terms

    # Regex for multi-word capitalized legal phrases (e.g. "Confidential Information", "Change of Control")
    multi_cap_re = re.compile(
        r"\b([A-Z][a-zA-Z0-9\-]+(?:\s+(?:(?:of|the|and|or|for|in|to)\s+)?[A-Z][a-zA-Z0-9\-]+)+)\b"
    )
    # Regex for single mid-sentence capitalized terms (preceded by lowercase word / comma / semicolon)
    mid_single_cap_re = re.compile(
        r"(?<=[a-z,;]\s)([A-Z][a-z]{2,}(?:[A-Z][a-zA-Z]+)*)\b"
    )

    undefined_hits: dict[str, list[int]] = defaultdict(list)

    def _is_entity_name(phrase: str) -> bool:
        words = phrase.split()
        return bool(words and words[-1].rstrip(".,") in _ENTITY_SUFFIXES)

    def _is_known_or_allowed(phrase: str) -> bool:
        p = phrase.strip().rstrip("'s")
        if not p:
            return True
        if p in known_variants or p in def_lhs_terms:
            return True
        # Check if every capitalized token is in allowlist or section prefix
        words = p.split()
        if words[0] in ("Section", "Sections", "Article", "Articles", "Exhibit", "Schedule", "Appendix", "Annex", "Clause"):
            return True
        if _is_entity_name(p):
            return True
        if all((w in ignore_terms or w in _MINOR_CONNECTORS or w.isupper() and len(w) <= 3) for w in words):
            return True
        return False

    for lineno, line in body_lines_cleaned:
        if not line.strip():
            continue
        # Remove inline definition declarations `("Term")` and `"Term" means` before scanning
        scrubbed = _DEF_MEANING_RE.sub(" ", line)
        scrubbed = _DEF_PAREN_RE.sub(" ", scrubbed)
        # Also remove section references like `Section 9.4`
        scrubbed = _SECTION_REF_RE.sub(" ", scrubbed)

        # Track character ranges already covered by defined terms or multi-word hits
        covered: list[tuple[int, int]] = []
        for dt in sorted(defined_term_names, key=len, reverse=True):
            for dm in term_regexes[dt].finditer(scrubbed):
                covered.append((dm.start(), dm.end()))

        def _overlaps(s: int, e: int) -> bool:
            return any(not (e <= cs or s >= ce) for cs, ce in covered)

        # (a) Quoted capitalized terms that were NOT definitions
        for qm in _QUOTED_CAP_TERM_RE.finditer(scrubbed):
            term = re.sub(r"\s+", " ", qm.group(1).strip())
            if not _overlaps(qm.start(), qm.end()) and not _is_known_or_allowed(term):
                undefined_hits[term].append(lineno)
                covered.append((qm.start(), qm.end()))

        # (b) Multi-word Title Case phrases
        for mm in multi_cap_re.finditer(scrubbed):
            phrase = re.sub(r"\s+", " ", mm.group(1).strip())
            if _overlaps(mm.start(), mm.end()):
                continue
            # Trim leading sentence-initial stopword if phrase starts at sentence start, e.g. "If Force Majeure"
            words = phrase.split()
            prefix_offset = 0
            while len(words) >= 2 and words[0] in ("If", "In", "On", "At", "By", "For", "To", "Of", "From", "With", "Without", "Under", "Upon", "Any", "All", "Each", "No", "Not", "The", "This", "That", "These", "Those", "Neither", "Either", "Unless", "Except", "Subject", "Notwithstanding", "Upon", "Prior", "Following", "During", "After", "Before", "Where"):
                prefix_offset += len(words[0]) + 1
                words = words[1:]
            trimmed = " ".join(words)
            if not trimmed:
                continue
            if _overlaps(mm.start() + prefix_offset, mm.end()):
                continue
            if not _is_known_or_allowed(trimmed):
                undefined_hits[trimmed].append(lineno)
                covered.append((mm.start() + prefix_offset, mm.end()))

        # (c) Single mid-sentence capitalized words
        for sm in mid_single_cap_re.finditer(scrubbed):
            word = sm.group(1).strip()
            if _overlaps(sm.start(1), sm.end(1)):
                continue
            # Exclude ALL-CAPS acronyms (handled separately) and allowlisted words
            if word.isupper():
                continue
            if not _is_known_or_allowed(word):
                undefined_hits[word].append(lineno)
                covered.append((sm.start(1), sm.end(1)))

    undefined_capitalized_terms = [
        {"term": term, "lines": sorted(set(lns)), "occurrences": len(lns)}
        for term, lns in sorted(undefined_hits.items())
    ]

    # 6. Unused defined terms (defined in text, never referenced outside its own definition span)
    unused_defined_terms: list[str] = []
    for dt in defined_term_names:
        info = definitions[dt]
        s, e = info["span"]
        if s >= 0:
            text_outside = text[:s] + " " + text[e:]
        else:
            text_outside = text
        if not term_regexes[dt].search(text_outside):
            unused_defined_terms.append(dt)

    lint_clean = (
        len(dangling_refs) == 0
        and len(circular_definitions) == 0
        and len(undefined_capitalized_terms) == 0
    )

    return {
        "ok": True,
        "op": "contract_lint",
        "lint_clean": lint_clean,
        "defined_sections": sorted(defined_sections.keys()),
        "valid_section_references": valid_refs,
        "dangling_section_references": dangling_refs,
        "defined_terms": [
            {
                "term": dt,
                "kind": definitions[dt]["kind"],
                "line_number": definitions[dt]["line_number"],
            }
            for dt in defined_term_names
        ],
        "undefined_capitalized_terms": undefined_capitalized_terms,
        "unused_defined_terms": unused_defined_terms,
        "definition_dependency_graph": {dt: sorted(dep_graph[dt]) for dt in defined_term_names},
        "circular_definitions": circular_definitions,
        "has_circular_definitions": len(circular_definitions) > 0,
    }


# ---------------------------------------------------------------------------
# Business-Day & Contractual Notice Deadline Calculator
# ---------------------------------------------------------------------------
def _nth_weekday_of_month(year: int, month: int, weekday: int, n: int) -> datetime.date:
    """Return the n-th occurrence (1-based) of `weekday` (0=Mon..6=Sun) in (year, month)."""
    first = datetime.date(year, month, 1)
    offset = (weekday - first.weekday()) % 7
    day = 1 + offset + 7 * (n - 1)
    return datetime.date(year, month, day)


def _last_weekday_of_month(year: int, month: int, weekday: int) -> datetime.date:
    """Return the last occurrence of `weekday` (0=Mon..6=Sun) in (year, month)."""
    if month == 12:
        last_day = datetime.date(year, 12, 31)
    else:
        last_day = datetime.date(year, month + 1, 1) - datetime.timedelta(days=1)
    offset = (last_day.weekday() - weekday) % 7
    return last_day - datetime.timedelta(days=offset)


def _gregorian_easter(year: int) -> datetime.date:
    """Anonymous Gregorian (Meeus/Jones/Butcher) algorithm for exact Easter Sunday."""
    a = year % 19
    b = year // 100
    c = year % 100
    d = b // 4
    e = b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i = c // 4
    k = c % 4
    ell = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * ell) // 451
    month = (h + ell - 7 * m + 114) // 31
    day = ((h + ell - 7 * m + 114) % 31) + 1
    return datetime.date(year, month, day)


def _observed_fixed(dt: datetime.date, name: str) -> tuple[datetime.date, str]:
    """Apply 5 U.S.C. § 6103 Saturday->Friday / Sunday->Monday observed rule."""
    wd = dt.weekday()
    if wd == 5:  # Saturday
        return dt - datetime.timedelta(days=1), f"{name} (Observed)"
    if wd == 6:  # Sunday
        return dt + datetime.timedelta(days=1), f"{name} (Observed)"
    return dt, name


def _us_holidays_for_year(year: int, calendar: str = "us_federal") -> dict[datetime.date, str]:
    """Generate exact observed US Federal (or NYSE) holiday map {date: name} for `year`."""
    cal = calendar.lower().strip()
    if cal == "none":
        return {}

    holidays: dict[datetime.date, str] = {}

    def _add_fixed(m: int, d: int, name: str, y: int = year) -> None:
        obs, obs_name = _observed_fixed(datetime.date(y, m, d), name)
        if obs.year == year:
            holidays[obs] = obs_name

    # New Year's Day (also check Jan 1 of year+1 if Saturday -> observed Dec 31 of year!)
    _add_fixed(1, 1, "New Year's Day", year)
    _add_fixed(1, 1, "New Year's Day", year + 1)

    if year >= 1986:
        holidays[_nth_weekday_of_month(year, 1, 0, 3)] = "Martin Luther King Jr. Day"
    holidays[_nth_weekday_of_month(year, 2, 0, 3)] = "Washington's Birthday"
    if cal == "nyse":
        holidays[_gregorian_easter(year) - datetime.timedelta(days=2)] = "Good Friday"
    holidays[_last_weekday_of_month(year, 5, 0)] = "Memorial Day"
    if year >= 2021:
        _add_fixed(6, 19, "Juneteenth National Independence Day")
    _add_fixed(7, 4, "Independence Day")
    holidays[_nth_weekday_of_month(year, 9, 0, 1)] = "Labor Day"
    if cal == "us_federal":
        holidays[_nth_weekday_of_month(year, 10, 0, 2)] = "Columbus Day"
        _add_fixed(11, 11, "Veterans Day")
    holidays[_nth_weekday_of_month(year, 11, 3, 4)] = "Thanksgiving Day"
    _add_fixed(12, 25, "Christmas Day")
    return holidays


class _BusinessCalendar:
    def __init__(
        self,
        calendar: str = "us_federal",
        extra_holidays: list[str] | None = None,
        exclude_holidays: list[str] | None = None,
    ) -> None:
        cal = calendar.lower().strip()
        if cal not in ("us_federal", "nyse", "none"):
            raise ValueError(f"Unknown holiday calendar '{calendar}'; use us_federal, nyse, or none")
        self.calendar = cal
        self._cache: dict[int, dict[datetime.date, str]] = {}
        self.extra: dict[datetime.date, str] = {}
        for h in extra_holidays or []:
            self.extra[_parse_date(h, "extra_holidays")] = "Custom Holiday"
        self.excluded: set[datetime.date] = {
            _parse_date(h, "exclude_holidays") for h in (exclude_holidays or [])
        }

    def holiday_name(self, dt: datetime.date) -> str | None:
        if dt in self.excluded:
            return None
        if dt in self.extra:
            return self.extra[dt]
        if dt.year not in self._cache:
            self._cache[dt.year] = _us_holidays_for_year(dt.year, self.calendar)
        return self._cache[dt.year].get(dt)

    def is_business_day(self, dt: datetime.date) -> bool:
        if dt.weekday() >= 5:
            return False
        return self.holiday_name(dt) is None

    def roll_date(self, dt: datetime.date, convention: str) -> tuple[datetime.date, list[dict[str, str]]]:
        conv = convention.lower().strip()
        if conv == "none" or self.is_business_day(dt):
            return dt, []
        skipped: list[dict[str, str]] = []
        if conv == "following":
            cur = dt
            while not self.is_business_day(cur):
                skipped.append(self._non_bday_info(cur))
                cur += datetime.timedelta(days=1)
            return cur, skipped
        if conv == "preceding":
            cur = dt
            while not self.is_business_day(cur):
                skipped.append(self._non_bday_info(cur))
                cur -= datetime.timedelta(days=1)
            return cur, skipped
        if conv == "modified_following":
            fwd, sk_f = self.roll_date(dt, "following")
            if fwd.month == dt.month:
                return fwd, sk_f
            return self.roll_date(dt, "preceding")
        raise ValueError(f"Unknown roll_convention '{convention}'; use following, preceding, modified_following, or none")

    def _non_bday_info(self, dt: datetime.date) -> dict[str, str]:
        hname = self.holiday_name(dt)
        if hname:
            return {"date": dt.isoformat(), "reason": "holiday", "name": hname}
        return {"date": dt.isoformat(), "reason": "weekend", "name": dt.strftime("%A")}

    def add_business_days(self, start: datetime.date, delta: int) -> tuple[datetime.date, list[dict[str, str]], list[dict[str, str]]]:
        if abs(delta) > _MAX_BUSINESS_DAY_DELTA:
            raise ValueError(f"business_days magnitude exceeds cap {_MAX_BUSINESS_DAY_DELTA}")
        if delta == 0:
            return start, [], []
        step = 1 if delta > 0 else -1
        remaining = abs(delta)
        cur = start
        skipped_weekends: list[dict[str, str]] = []
        skipped_holidays: list[dict[str, str]] = []
        while remaining > 0:
            cur += datetime.timedelta(days=step)
            hname = self.holiday_name(cur)
            if cur.weekday() >= 5:
                skipped_weekends.append({"date": cur.isoformat(), "day": cur.strftime("%A")})
            elif hname is not None:
                skipped_holidays.append({"date": cur.isoformat(), "name": hname})
            else:
                remaining -= 1
        return cur, skipped_weekends, skipped_holidays

    def count_business_days(self, start: datetime.date, end: datetime.date) -> dict[str, Any]:
        """Count business days in (start, end] (signed if end < start)."""
        if abs((end - start).days) > _MAX_BUSINESS_DAY_DELTA * 2:
            raise ValueError("Date span exceeds safety cap")
        sign = 1 if end >= start else -1
        lo, hi = (start, end) if end >= start else (end, start)
        bdays = 0
        weekends = 0
        holidays: list[dict[str, str]] = []
        cur = lo
        while cur < hi:
            cur += datetime.timedelta(days=1)
            hname = self.holiday_name(cur)
            if cur.weekday() >= 5:
                weekends += 1
            elif hname is not None:
                holidays.append({"date": cur.isoformat(), "name": hname})
            else:
                bdays += 1
        return {
            "start_date": start.isoformat(),
            "end_date": end.isoformat(),
            "calendar_days": (end - start).days,
            "business_days": sign * bdays,
            "weekend_days": weekends,
            "holidays_encountered": holidays,
        }


def _add_months(dt: datetime.date, months: int) -> datetime.date:
    y = dt.year + (dt.month - 1 + months) // 12
    m = (dt.month - 1 + months) % 12 + 1
    # Clamp day to end of target month
    if m == 12:
        last = 31
    else:
        last = (datetime.date(y, m + 1, 1) - datetime.timedelta(days=1)).day
    return datetime.date(y, m, min(dt.day, last))


def _solve_deadline_calculator(params: dict[str, Any]) -> dict[str, Any]:
    cal_name = str(params.get("calendar", "us_federal")).strip()
    cal = _BusinessCalendar(
        calendar=cal_name,
        extra_holidays=params.get("extra_holidays"),
        exclude_holidays=params.get("exclude_holidays"),
    )

    out: dict[str, Any] = {
        "ok": True,
        "op": "deadline_calculator",
        "calendar": cal.calendar,
    }
    computed_any = False

    # 1. Business-day addition/subtraction
    if "start_date" in params and "business_days" in params:
        start = _parse_date(params["start_date"], "start_date")
        bdays = _as_int(params["business_days"], "business_days", -_MAX_BUSINESS_DAY_DELTA, _MAX_BUSINESS_DAY_DELTA)
        target, sk_wk, sk_hol = cal.add_business_days(start, bdays)
        out["start_date"] = start.isoformat()
        out["business_days_added"] = bdays
        out["deadline_date"] = target.isoformat()
        out["deadline_weekday"] = target.strftime("%A")
        out["calendar_days_elapsed"] = (target - start).days
        out["skipped_weekends"] = sk_wk
        out["skipped_holidays"] = sk_hol
        computed_any = True

    # 2. Business-day count between two dates
    if "start_date" in params and "end_date" in params:
        start = _parse_date(params["start_date"], "start_date")
        end = _parse_date(params["end_date"], "end_date")
        out["interval_count"] = cal.count_business_days(start, end)
        computed_any = True

    # 3. Cure-period expiration
    if "notice_date" in params or "breach_notice_date" in params or "cure_days" in params:
        nd_raw = params.get("notice_date", params.get("breach_notice_date", params.get("start_date")))
        if nd_raw is None:
            raise ValueError("Cure-period calculation requires 'notice_date' (or 'breach_notice_date')")
        notice_dt = _parse_date(nd_raw, "notice_date")
        cure_days = _as_int(params.get("cure_days", 0), "cure_days", 0, _MAX_BUSINESS_DAY_DELTA)
        day_type = str(params.get("cure_day_type", params.get("day_type", "business"))).lower().strip()
        roll = str(params.get("cure_roll_convention", params.get("roll_convention", "following"))).lower().strip()

        if day_type == "business":
            exp_dt, sk_wk, sk_hol = cal.add_business_days(notice_dt, cure_days)
            raw_exp = exp_dt
            rolled_skips: list[dict[str, str]] = []
        elif day_type == "calendar":
            raw_exp = notice_dt + datetime.timedelta(days=cure_days)
            exp_dt, rolled_skips = cal.roll_date(raw_exp, roll)
            sk_wk = [s for s in rolled_skips if s["reason"] == "weekend"]
            sk_hol = [s for s in rolled_skips if s["reason"] == "holiday"]
        else:
            raise ValueError(f"Invalid cure_day_type '{day_type}'; use 'business' or 'calendar'")

        first_default = exp_dt + datetime.timedelta(days=1)
        cure_info: dict[str, Any] = {
            "notice_date": notice_dt.isoformat(),
            "cure_days": cure_days,
            "day_type": day_type,
            "raw_expiration_date": raw_exp.isoformat(),
            "cure_expiration_date": exp_dt.isoformat(),
            "cure_expiration_weekday": exp_dt.strftime("%A"),
            "first_default_date": first_default.isoformat(),
            "roll_convention": roll if day_type == "calendar" else "none",
            "skipped_holidays": sk_hol,
            "skipped_weekends": sk_wk,
        }
        if "cure_action_date" in params and params["cure_action_date"] is not None:
            act_dt = _parse_date(params["cure_action_date"], "cure_action_date")
            cure_info["cure_action_date"] = act_dt.isoformat()
            cure_info["timely_cured"] = act_dt <= exp_dt
            cure_info["days_margin"] = (exp_dt - act_dt).days
        out["cure_period"] = cure_info
        out.setdefault("deadline_date", exp_dt.isoformat())
        computed_any = True

    # 4. Auto-renewal opt-out cutoff
    if "renewal_date" in params or "initial_term_end_date" in params or (
        "effective_date" in params and "initial_term_months" in params
    ):
        if "renewal_date" in params and params["renewal_date"] is not None:
            ren_dt = _parse_date(params["renewal_date"], "renewal_date")
        elif "initial_term_end_date" in params and params["initial_term_end_date"] is not None:
            ren_dt = _parse_date(params["initial_term_end_date"], "initial_term_end_date")
        else:
            eff_dt = _parse_date(params["effective_date"], "effective_date")
            term_m = _as_int(params["initial_term_months"], "initial_term_months", 1, 1200)
            ren_dt = _add_months(eff_dt, term_m)

        opt_days = _as_int(
            params.get("opt_out_notice_days", params.get("notice_period_days", 30)),
            "opt_out_notice_days",
            0,
            _MAX_BUSINESS_DAY_DELTA,
        )
        opt_type = str(params.get("opt_out_day_type", params.get("notice_day_type", "calendar"))).lower().strip()
        opt_roll = str(params.get("opt_out_roll_convention", "preceding")).lower().strip()

        if opt_type == "business":
            cutoff_dt, sk_wk, sk_hol = cal.add_business_days(ren_dt, -opt_days)
            raw_cutoff = cutoff_dt
        elif opt_type == "calendar":
            raw_cutoff = ren_dt - datetime.timedelta(days=opt_days)
            cutoff_dt, rolled_skips = cal.roll_date(raw_cutoff, opt_roll)
            sk_wk = [s for s in rolled_skips if s["reason"] == "weekend"]
            sk_hol = [s for s in rolled_skips if s["reason"] == "holiday"]
        else:
            raise ValueError(f"Invalid opt_out_day_type '{opt_type}'; use 'business' or 'calendar'")

        opt_info: dict[str, Any] = {
            "renewal_date": ren_dt.isoformat(),
            "notice_period_days": opt_days,
            "day_type": opt_type,
            "raw_cutoff_date": raw_cutoff.isoformat(),
            "opt_out_cutoff_date": cutoff_dt.isoformat(),
            "opt_out_cutoff_weekday": cutoff_dt.strftime("%A"),
            "roll_convention": opt_roll if opt_type == "calendar" else "none",
            "skipped_holidays": sk_hol,
            "skipped_weekends": sk_wk,
        }
        if "actual_notice_date" in params and params["actual_notice_date"] is not None:
            actual_dt = _parse_date(params["actual_notice_date"], "actual_notice_date")
            opt_info["actual_notice_date"] = actual_dt.isoformat()
            opt_info["timely_opt_out"] = actual_dt <= cutoff_dt
            opt_info["days_before_cutoff"] = (cutoff_dt - actual_dt).days
        out["auto_renewal_opt_out"] = opt_info
        out.setdefault("deadline_date", cutoff_dt.isoformat())
        computed_any = True

    # 5. Holiday schedule lookup for a year
    if "year" in params and params["year"] is not None:
        yr = _as_int(params["year"], "year", 1900, 2200)
        hols = _us_holidays_for_year(yr, cal.calendar)
        out["holidays_for_year"] = [
            {"date": d.isoformat(), "weekday": d.strftime("%A"), "name": nm}
            for d, nm in sorted(hols.items())
        ]
        computed_any = True

    if not computed_any:
        raise ValueError(
            "deadline_calculator requires at least one of: "
            "(start_date + business_days), (start_date + end_date), "
            "(notice_date + cure_days), (renewal_date + opt_out_notice_days), or year"
        )
    return out


def solve_deontic_contract_analyzer(params: dict[str, Any]) -> dict[str, Any]:
    op = str(params.get("op", "")).lower().strip()
    if not op:
        has_clauses = "clauses" in params
        has_text = "contract_text" in params or "text" in params or "definitions" in params
        has_deadline = any(
            k in params
            for k in (
                "start_date", "notice_date", "breach_notice_date", "renewal_date",
                "initial_term_end_date", "business_days", "cure_days", "year",
            )
        )
        count = sum([has_clauses, has_text, has_deadline])
        if count > 1:
            op = "analyze"
        elif has_clauses:
            op = "deontic_rules"
        elif has_text:
            op = "contract_lint"
        elif has_deadline:
            op = "deadline_calculator"
        else:
            raise ValueError(
                "deontic_contract_analyzer requires 'clauses', 'contract_text', or deadline parameters"
            )

    if op in ("deontic_rules", "deontic", "rules", "conflicts"):
        return _solve_deontic_rules(params)
    if op in ("contract_lint", "lint", "linter", "structural_lint"):
        return _solve_contract_lint(params)
    if op in ("deadline_calculator", "deadlines", "deadline", "business_days", "notice"):
        return _solve_deadline_calculator(params)
    if op in ("analyze", "full", "all"):
        combined: dict[str, Any] = {"ok": True, "op": "analyze"}
        if "clauses" in params:
            combined["deontic_rules"] = _solve_deontic_rules(params)
        if "contract_text" in params or "text" in params or "definitions" in params:
            combined["contract_lint"] = _solve_contract_lint(params)
        if any(
            k in params
            for k in (
                "start_date", "notice_date", "breach_notice_date", "renewal_date",
                "initial_term_end_date", "business_days", "cure_days", "year",
            )
        ):
            combined["deadline_calculator"] = _solve_deadline_calculator(params)
        return combined

    return {
        "ok": False,
        "error": (
            f"Unknown deontic_contract_analyzer op '{op}'; "
            "use deontic_rules, contract_lint, deadline_calculator, or analyze"
        ),
    }


# ===========================================================================
# MODE 2: FIXED-INCOME, AMORTIZATION, BOND PRICING & NPV / IRR / XIRR
# ===========================================================================
def _run_amortization_schedule(
    principal: Decimal,
    annual_rate: Decimal,
    term_months: int,
    extra_monthly: Decimal,
    extra_lump_sums: dict[int, Decimal],
    start_date: datetime.date | None,
) -> dict[str, Any]:
    with localcontext() as ctx:
        ctx.prec = _DEC_PREC
        p_cent = principal.quantize(_CENT, rounding=ROUND_HALF_UP)
        if p_cent <= _ZERO:
            raise ValueError("'principal' must be > 0")
        if annual_rate < _ZERO:
            raise ValueError("'annual_rate' must be >= 0")

        r = annual_rate / Decimal(12)
        if r == _ZERO:
            raw_pmt = p_cent / Decimal(term_months)
        else:
            factor = (_ONE + r) ** term_months
            raw_pmt = p_cent * (r * factor) / (factor - _ONE)
        monthly_pmt = raw_pmt.quantize(_CENT, rounding=ROUND_HALF_UP)

        balance = p_cent
        total_interest = _ZERO
        total_principal = _ZERO
        total_extra = _ZERO
        schedule: list[dict[str, Any]] = []

        for m in range(1, term_months + 1):
            if balance <= _ZERO:
                break
            beg_bal = balance
            interest = (beg_bal * r).quantize(_CENT, rounding=ROUND_HALF_UP)
            lump = extra_lump_sums.get(m, _ZERO).quantize(_CENT, rounding=ROUND_HALF_UP)
            extra_target = (extra_monthly + lump).quantize(_CENT, rounding=ROUND_HALF_UP)

            sched_prin = monthly_pmt - interest
            if sched_prin < _ZERO:
                raise ValueError(
                    f"Negative amortization at month {m}: monthly payment {monthly_pmt} < interest {interest}"
                )

            is_final = (m == term_months) or (sched_prin + extra_target >= beg_bal)
            if is_final:
                prin_paid = beg_bal
                sched_prin_paid = min(sched_prin, beg_bal)
                extra_applied = prin_paid - sched_prin_paid
                actual_pmt = prin_paid + interest
                end_bal = _ZERO
            else:
                sched_prin_paid = sched_prin
                extra_applied = extra_target
                prin_paid = sched_prin_paid + extra_applied
                actual_pmt = monthly_pmt + extra_applied
                end_bal = beg_bal - prin_paid

            total_interest += interest
            total_principal += prin_paid
            total_extra += extra_applied
            balance = end_bal

            row: dict[str, Any] = {
                "month": m,
                "beginning_balance": float(beg_bal),
                "beginning_balance_str": _fmt_cent(beg_bal),
                "payment": float(actual_pmt),
                "payment_str": _fmt_cent(actual_pmt),
                "principal": float(prin_paid),
                "principal_str": _fmt_cent(prin_paid),
                "scheduled_principal": float(sched_prin_paid),
                "extra_principal": float(extra_applied),
                "interest": float(interest),
                "interest_str": _fmt_cent(interest),
                "ending_balance": float(end_bal),
                "ending_balance_str": _fmt_cent(end_bal),
            }
            if start_date is not None:
                row["payment_date"] = _add_months(start_date, m).isoformat()
            schedule.append(row)

            if end_bal == _ZERO:
                break

        # Strict accounting conservation verification
        if balance != _ZERO:
            raise RuntimeError(f"Amortization invariant violated: non-zero terminal balance {balance}")
        if total_principal != p_cent:
            raise RuntimeError(f"Amortization principal conservation failed: {total_principal} != {p_cent}")

        total_paid = total_principal + total_interest
        return {
            "principal_dec": p_cent,
            "monthly_payment_dec": monthly_pmt,
            "final_payment_dec": Decimal(schedule[-1]["payment_str"]) if schedule else _ZERO,
            "final_balance_dec": balance,
            "total_interest_dec": total_interest,
            "total_principal_dec": total_principal,
            "total_extra_principal_dec": total_extra,
            "total_paid_dec": total_paid,
            "actual_months": len(schedule),
            "schedule": schedule,
        }


def _solve_amortization(params: dict[str, Any]) -> dict[str, Any]:
    principal = _to_decimal(params.get("principal"), "principal")
    if "annual_rate" in params and params["annual_rate"] is not None:
        annual_rate = _to_decimal(params["annual_rate"], "annual_rate")
    elif "annual_rate_pct" in params and params["annual_rate_pct"] is not None:
        annual_rate = _to_decimal(params["annual_rate_pct"], "annual_rate_pct") / _HUNDRED
    else:
        raise ValueError("Missing required 'annual_rate' (or 'annual_rate_pct')")

    term_months = _as_int(params.get("term_months"), "term_months", 1, _MAX_TERM_MONTHS)
    extra_monthly = _to_decimal(params.get("extra_monthly_principal", 0), "extra_monthly_principal")
    if extra_monthly < _ZERO:
        raise ValueError("'extra_monthly_principal' must be >= 0")

    raw_lumps = params.get("extra_payments") or {}
    if not isinstance(raw_lumps, dict):
        raise ValueError("'extra_payments' must be a dict mapping 1-based month -> extra amount")
    extra_lumps: dict[int, Decimal] = {}
    for mk, mv in raw_lumps.items():
        m_int = _as_int(mk, f"extra_payments[{mk}]", 1, term_months)
        amt = _to_decimal(mv, f"extra_payments[{mk}]")
        if amt < _ZERO:
            raise ValueError(f"extra_payments[{mk}] must be >= 0")
        extra_lumps[m_int] = extra_lumps.get(m_int, _ZERO) + amt

    start_date = _parse_date(params["start_date"], "start_date") if params.get("start_date") else None
    include_schedule = bool(params.get("include_schedule", True))

    run = _run_amortization_schedule(
        principal, annual_rate, term_months, extra_monthly, extra_lumps, start_date
    )
    has_extra = (extra_monthly > _ZERO) or any(v > _ZERO for v in extra_lumps.values())
    if has_extra:
        base = _run_amortization_schedule(principal, annual_rate, term_months, _ZERO, {}, start_date)
    else:
        base = run

    months_saved = base["actual_months"] - run["actual_months"]
    interest_saved = base["total_interest_dec"] - run["total_interest_dec"]

    res: dict[str, Any] = {
        "ok": True,
        "op": "amortization",
        "principal": float(run["principal_dec"]),
        "principal_str": _fmt_cent(run["principal_dec"]),
        "annual_rate": float(annual_rate),
        "term_months": term_months,
        "monthly_payment": float(run["monthly_payment_dec"]),
        "monthly_payment_str": _fmt_cent(run["monthly_payment_dec"]),
        "final_payment": float(run["final_payment_dec"]),
        "final_payment_str": _fmt_cent(run["final_payment_dec"]),
        "final_balance": float(run["final_balance_dec"]),
        "final_balance_str": _fmt_cent(run["final_balance_dec"]),
        "actual_months": run["actual_months"],
        "total_interest_paid": float(run["total_interest_dec"]),
        "total_interest_paid_str": _fmt_cent(run["total_interest_dec"]),
        "total_principal_paid": float(run["total_principal_dec"]),
        "total_principal_paid_str": _fmt_cent(run["total_principal_dec"]),
        "total_extra_principal_paid": float(run["total_extra_principal_dec"]),
        "total_extra_principal_paid_str": _fmt_cent(run["total_extra_principal_dec"]),
        "total_paid": float(run["total_paid_dec"]),
        "total_paid_str": _fmt_cent(run["total_paid_dec"]),
        "baseline_months": base["actual_months"],
        "baseline_total_interest": float(base["total_interest_dec"]),
        "baseline_total_interest_str": _fmt_cent(base["total_interest_dec"]),
        "months_saved": months_saved,
        "interest_saved": float(interest_saved),
        "interest_saved_str": _fmt_cent(interest_saved),
        "principal_conservation_verified": run["total_principal_dec"] == run["principal_dec"],
        "zero_terminal_balance_verified": run["final_balance_dec"] == _ZERO,
    }
    if include_schedule:
        res["schedule"] = run["schedule"]
    return res


def _bond_price_and_derivs(
    face: float, coupon_rate: float, n_periods: int, freq: int, ytm: float
) -> tuple[float, float, float, float]:
    """Return (price, dP/dy, d2P/dy2, macaulay_duration_years) for exact bond."""
    yp = ytm / freq
    if yp <= -1.0:
        raise ValueError(f"Periodic yield ytm/frequency must be > -1, got {yp}")
    c_per = face * coupon_rate / freq
    k = np.arange(1, n_periods + 1, dtype=np.float64)
    cfs = np.full(n_periods, c_per, dtype=np.float64)
    cfs[-1] += face

    base = 1.0 + yp
    disc = base ** (-k)
    pvs = cfs * disc
    price = float(np.sum(pvs))
    if price <= 0.0:
        raise ValueError("Computed bond price is non-positive")

    # Exact derivatives wrt annual nominal ytm y (yp = y / freq)
    dp_dy = -float(np.sum(k * pvs)) / (freq * base)
    d2p_dy2 = float(np.sum(k * (k + 1.0) * pvs)) / ((freq * freq) * (base * base))
    mac_dur = float(np.sum((k / freq) * pvs)) / price
    return price, dp_dy, d2p_dy2, mac_dur


def _solve_bond_ytm(face: float, coupon_rate: float, n_periods: int, freq: int, target_price: float) -> float:
    """Safeguarded bisection + Newton-Raphson solver for exact bond YTM."""
    if target_price <= 0.0:
        raise ValueError(f"Bond market price must be > 0, got {target_price}")

    # Exact par shortcut check still runs through solver to guarantee zero residual
    # Price(y) is strictly decreasing for y in (-freq, +inf)
    lo = -freq + 1e-7
    hi = max(0.20, coupon_rate * 2.0 + 0.10)

    def _f(y: float) -> tuple[float, float]:
        p, dp, _, _ = _bond_price_and_derivs(face, coupon_rate, n_periods, freq, y)
        return p - target_price, dp

    f_lo, _ = _f(lo)
    # Expand lo closer to -freq if price is extraordinarily high
    expand_lo = 0
    while f_lo < 0.0 and expand_lo < 40:
        lo = -freq + (lo + freq) * 0.5
        f_lo, _ = _f(lo)
        expand_lo += 1
    if f_lo < 0.0:
        raise ValueError("Target bond price exceeds representable maximum at y -> -frequency")

    f_hi, _ = _f(hi)
    expand_hi = 0
    while f_hi > 0.0 and expand_hi < 60:
        hi = hi * 2.0 + 1.0
        f_hi, _ = _f(hi)
        expand_hi += 1
    if f_hi > 0.0:
        raise ValueError("Target bond price is too small to bracket finite YTM")

    y = max(lo + 1e-9, min(hi - 1e-9, coupon_rate if coupon_rate > 0 else 0.05))
    tol_p = 1e-13 * max(1.0, target_price)

    for _ in range(200):
        fy, dfy = _f(y)
        if abs(fy) <= tol_p or (hi - lo) <= 1e-14 * max(1.0, abs(y)):
            return y
        if fy > 0.0:
            lo = y
        else:
            hi = y
        # Safeguarded Newton step
        if dfy != 0.0:
            y_new = y - fy / dfy
            if lo < y_new < hi:
                y = y_new
                continue
        y = 0.5 * (lo + hi)
    return 0.5 * (lo + hi)


def _solve_bond(params: dict[str, Any]) -> dict[str, Any]:
    face = _as_positive_float(params.get("face_value", 1000.0), "face_value")
    coupon_rate = _as_nonneg_float(params.get("coupon_rate", 0.0), "coupon_rate")
    freq = _as_int(params.get("frequency", 2), "frequency", 1, 12)

    if "periods" in params and params["periods"] is not None:
        n_periods = _as_int(params["periods"], "periods", 1, _MAX_BOND_PERIODS)
        years = n_periods / freq
    else:
        years = _as_positive_float(params.get("years_to_maturity"), "years_to_maturity")
        n_float = years * freq
        if abs(n_float - round(n_float)) > 1e-9:
            raise ValueError(
                f"years_to_maturity * frequency must be an integer number of coupon periods, got {n_float}"
            )
        n_periods = _as_int(round(n_float), "periods", 1, _MAX_BOND_PERIODS)

    has_ytm = "ytm" in params and params["ytm"] is not None
    has_price = "price" in params and params["price"] is not None
    if not has_ytm and not has_price:
        raise ValueError("Bond solver requires either 'ytm' (to price) or 'price' (to solve YTM)")

    if has_price and not has_ytm:
        target_price = _as_positive_float(params["price"], "price")
        ytm = _solve_bond_ytm(face, coupon_rate, n_periods, freq, target_price)
        price, dp_dy, d2p_dy2, mac_dur = _bond_price_and_derivs(face, coupon_rate, n_periods, freq, ytm)
        pricing_residual = abs(price - target_price)
        solved_for = "ytm"
    else:
        ytm = _as_float(params["ytm"], "ytm")
        price, dp_dy, d2p_dy2, mac_dur = _bond_price_and_derivs(face, coupon_rate, n_periods, freq, ytm)
        pricing_residual = abs(price - _as_positive_float(params["price"], "price")) if has_price else 0.0
        solved_for = "price"

    mod_dur = mac_dur / (1.0 + ytm / freq)
    convexity = d2p_dy2 / price
    dv01_analytical = -dp_dy * 1e-4
    # Exact central-difference DV01 (for 1 bp shift)
    if (ytm - 1e-4) / freq > -1.0:
        p_down, _, _, _ = _bond_price_and_derivs(face, coupon_rate, n_periods, freq, ytm - 1e-4)
        p_up, _, _, _ = _bond_price_and_derivs(face, coupon_rate, n_periods, freq, ytm + 1e-4)
        dv01_exact = 0.5 * (p_down - p_up)
    else:
        dv01_exact = dv01_analytical

    annual_coupon = face * coupon_rate
    current_yield = annual_coupon / price
    if abs(price - face) <= 1e-8 * face:
        status = "par"
    elif price > face:
        status = "premium"
    else:
        status = "discount"

    return {
        "ok": True,
        "op": "bond",
        "solved_for": solved_for,
        "face_value": face,
        "coupon_rate": coupon_rate,
        "annual_coupon": annual_coupon,
        "years_to_maturity": years,
        "frequency": freq,
        "periods": n_periods,
        "price": price,
        "ytm": ytm,
        "current_yield": current_yield,
        "pricing_status": status,
        "macaulay_duration": mac_dur,
        "modified_duration": mod_dur,
        "convexity": convexity,
        "dv01": dv01_exact,
        "dv01_analytical": dv01_analytical,
        "dp_dy": dp_dy,
        "pricing_residual": pricing_residual,
    }


def _npv_and_deriv(cfs: np.ndarray, times: np.ndarray, rate: float) -> tuple[float, float]:
    base = 1.0 + rate
    if base <= 0.0:
        raise ValueError("Discount rate must be > -1.0")
    disc = np.power(base, -times)
    val = float(np.sum(cfs * disc))
    dval = -float(np.sum(times * cfs * disc)) / base
    return val, dval


def _polish_irr_root(cfs: np.ndarray, times: np.ndarray, lo: float, hi: float) -> float:
    f_lo, _ = _npv_and_deriv(cfs, times, lo)
    f_hi, _ = _npv_and_deriv(cfs, times, hi)
    if abs(f_lo) == 0.0:
        return lo
    if abs(f_hi) == 0.0:
        return hi
    r = 0.5 * (lo + hi)
    scale = max(1.0, float(np.sum(np.abs(cfs))))
    for _ in range(200):
        fr, dfr = _npv_and_deriv(cfs, times, r)
        if abs(fr) <= 1e-14 * scale or (hi - lo) <= 1e-15 * max(1.0, abs(r)):
            # One extra Newton polish step if it strictly improves residual
            if dfr != 0.0:
                r_try = r - fr / dfr
                if r_try > -1.0:
                    f_try, _ = _npv_and_deriv(cfs, times, r_try)
                    if abs(f_try) < abs(fr):
                        return r_try
            return r
        if (f_lo > 0.0 and fr > 0.0) or (f_lo < 0.0 and fr < 0.0):
            lo, f_lo = r, fr
        else:
            hi, f_hi = r, fr
        if dfr != 0.0:
            r_new = r - fr / dfr
            if lo < r_new < hi:
                r = r_new
                continue
        r = 0.5 * (lo + hi)
    return 0.5 * (lo + hi)


def _find_all_irrs(cfs: np.ndarray, times: np.ndarray) -> list[float]:
    """Find all distinct real IRRs in (-0.999999, 100.0] using dense bracket scan + Newton polish."""
    # Dense grid covering extreme negative returns, typical (-0.5..2.0), and high returns
    grid = np.unique(np.concatenate([
        -1.0 + np.geomspace(1e-6, 0.5, 80),
        np.linspace(-0.5, 2.0, 501),
        np.geomspace(2.0, 100.0, 120),
    ]))
    vals = np.empty_like(grid)
    for i, r in enumerate(grid):
        try:
            vals[i], _ = _npv_and_deriv(cfs, times, float(r))
        except (OverflowError, ValueError):
            vals[i] = math.nan

    roots: list[float] = []
    scale = max(1.0, float(np.sum(np.abs(cfs))))
    for i in range(len(grid) - 1):
        v0, v1 = vals[i], vals[i + 1]
        if not (math.isfinite(v0) and math.isfinite(v1)):
            continue
        if abs(v0) <= 1e-13 * scale:
            cand = float(grid[i])
        elif (v0 > 0.0 and v1 < 0.0) or (v0 < 0.0 and v1 > 0.0):
            cand = _polish_irr_root(cfs, times, float(grid[i]), float(grid[i + 1]))
        else:
            continue
        if not any(abs(cand - prev) < 1e-7 * max(1.0, abs(cand)) for prev in roots):
            roots.append(cand)
    roots.sort()
    return roots


def _solve_npv_irr_xirr(params: dict[str, Any]) -> dict[str, Any]:
    raw_cfs = params.get("cash_flows")
    if not isinstance(raw_cfs, list) or len(raw_cfs) < 2:
        raise ValueError("'cash_flows' must be a list of at least 2 numeric cash flows")
    if len(raw_cfs) > _MAX_CASH_FLOWS:
        raise ValueError(f"Too many cash flows ({len(raw_cfs)} > {_MAX_CASH_FLOWS})")
    cfs = np.array([_as_float(x, f"cash_flows[{i}]") for i, x in enumerate(raw_cfs)], dtype=np.float64)

    has_dates = "dates" in params and params["dates"] is not None
    day_count_basis = _as_positive_float(params.get("day_count_basis", 365.0), "day_count_basis")
    if has_dates:
        raw_dates = params["dates"]
        if not isinstance(raw_dates, list) or len(raw_dates) != len(raw_cfs):
            raise ValueError("'dates' must be a list of the same length as 'cash_flows'")
        parsed_dates = [_parse_date(d, f"dates[{i}]") for i, d in enumerate(raw_dates)]
        d0 = parsed_dates[0]
        times = np.array([(d - d0).days / day_count_basis for d in parsed_dates], dtype=np.float64)
        if np.any(times < 0.0):
            raise ValueError("All dates must be on or after dates[0]")
    else:
        times = np.arange(len(cfs), dtype=np.float64)

    # Descartes' Rule of Signs on non-zero cash flows (ordered by time)
    order = np.argsort(times, kind="mergesort")
    nonzero_signs = [1 if cfs[i] > 0.0 else -1 for i in order if cfs[i] != 0.0]
    sign_changes = sum(1 for a, b in zip(nonzero_signs[:-1], nonzero_signs[1:]) if a != b)
    multiple_irr_warning = sign_changes > 1

    discount_rate = (
        _as_float(params["discount_rate"], "discount_rate")
        if params.get("discount_rate") is not None
        else None
    )
    npv_val: float | None = None
    if discount_rate is not None:
        npv_val, _ = _npv_and_deriv(cfs, times, discount_rate)

    all_irrs = _find_all_irrs(cfs, times) if sign_changes >= 1 else []
    # Pick primary IRR closest to 0 (or conventional positive root if multiple)
    primary_irr: float | None = None
    primary_residual: float | None = None
    if all_irrs:
        primary_irr = min(all_irrs, key=lambda x: abs(x))
        primary_residual, _ = _npv_and_deriv(cfs, times, primary_irr)
        primary_residual = abs(primary_residual)

    # Optional MIRR when periodic or dated and rates provided
    mirr: float | None = None
    fin_rate = params.get("finance_rate", discount_rate)
    reinv_rate = params.get("reinvest_rate", discount_rate)
    if fin_rate is not None and reinv_rate is not None and float(times[-1]) > 0.0:
        fr = _as_float(fin_rate, "finance_rate")
        rr = _as_float(reinv_rate, "reinvest_rate")
        if fr > -1.0 and rr > -1.0:
            t_max = float(np.max(times))
            neg_pv = float(np.sum(np.where(cfs < 0.0, -cfs / np.power(1.0 + fr, times), 0.0)))
            pos_fv = float(np.sum(np.where(cfs > 0.0, cfs * np.power(1.0 + rr, t_max - times), 0.0)))
            if neg_pv > 0.0 and pos_fv > 0.0:
                mirr = (pos_fv / neg_pv) ** (1.0 / t_max) - 1.0

    warning_msg: str | None = None
    if sign_changes == 0:
        warning_msg = "No sign changes in cash flows; no real IRR exists."
    elif multiple_irr_warning:
        warning_msg = (
            f"Descartes' Rule of Signs: {sign_changes} sign changes detected; "
            f"up to {sign_changes} real IRRs may exist ({len(all_irrs)} found in (-1, 100]). "
            "Prefer NPV or MIRR for project ranking."
        )

    out: dict[str, Any] = {
        "ok": True,
        "op": "npv_irr_xirr",
        "dated_xirr_mode": has_dates,
        "day_count_basis": day_count_basis if has_dates else None,
        "cash_flow_count": len(cfs),
        "net_cash_flow": float(np.sum(cfs)),
        "sign_changes": sign_changes,
        "multiple_irr_warning": multiple_irr_warning,
        "warning": warning_msg,
        "discount_rate": discount_rate,
        "npv": npv_val,
        "xnpv": npv_val if has_dates else None,
        "irr": primary_irr,
        "xirr": primary_irr if has_dates else None,
        "all_irrs": all_irrs,
        "irr_residual": primary_residual,
        "mirr": mirr,
    }
    return out


def solve_fixed_income_and_amortization(params: dict[str, Any]) -> dict[str, Any]:
    op = str(params.get("op", "")).lower().strip()
    if not op:
        if "principal" in params and "term_months" in params:
            op = "amortization"
        elif "cash_flows" in params:
            op = "npv_irr_xirr"
        elif any(k in params for k in ("face_value", "coupon_rate", "years_to_maturity", "ytm")):
            op = "bond"
        else:
            raise ValueError(
                "fixed_income_and_amortization requires op in ('amortization', 'bond', 'npv_irr_xirr')"
            )

    if op in ("amortization", "mortgage", "loan", "schedule"):
        return _solve_amortization(params)
    if op in ("bond", "bond_pricing", "ytm", "duration", "convexity"):
        return _solve_bond(params)
    if op in ("npv_irr_xirr", "npv", "irr", "xirr", "xnpv", "cash_flows"):
        return _solve_npv_irr_xirr(params)
    return {
        "ok": False,
        "error": (
            f"Unknown fixed_income_and_amortization op '{op}'; "
            "use amortization, bond, or npv_irr_xirr"
        ),
    }


# ===========================================================================
# MODE 3: DERIVATIVES (CRR BINOMIAL + BLACK-SCHOLES + IV) & PORTFOLIO RISK
# ===========================================================================
def _black_scholes_exact(
    S: float, K: float, T: float, r: float, sigma: float, option_type: str, q: float = 0.0
) -> dict[str, float]:
    """Exact Black-Scholes-Merton European option price and analytical Greeks."""
    is_call = option_type == "call"
    if T == 0.0:
        intrinsic = max(0.0, S - K) if is_call else max(0.0, K - S)
        delta = (1.0 if S > K else (0.5 if S == K else 0.0)) if is_call else (-1.0 if S < K else (-0.5 if S == K else 0.0))
        return {
            "price": intrinsic,
            "delta": delta,
            "gamma": 0.0,
            "vega": 0.0,
            "vega_per_1pct": 0.0,
            "theta": 0.0,
            "theta_per_day": 0.0,
            "rho": 0.0,
            "rho_per_1pct": 0.0,
            "d1": 0.0,
            "d2": 0.0,
        }

    sqrt_T = math.sqrt(T)
    sig_sqrt_T = sigma * sqrt_T
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / sig_sqrt_T
    d2 = d1 - sig_sqrt_T

    disc_q = math.exp(-q * T)
    disc_r = math.exp(-r * T)
    pdf_d1 = _norm_pdf(d1)
    cdf_d1 = _norm_cdf(d1)
    cdf_d2 = _norm_cdf(d2)

    if is_call:
        price = S * disc_q * cdf_d1 - K * disc_r * cdf_d2
        delta = disc_q * cdf_d1
        theta = (
            -(S * disc_q * pdf_d1 * sigma) / (2.0 * sqrt_T)
            - r * K * disc_r * cdf_d2
            + q * S * disc_q * cdf_d1
        )
        rho = K * T * disc_r * cdf_d2
    else:
        cdf_md1 = _norm_cdf(-d1)
        cdf_md2 = _norm_cdf(-d2)
        price = K * disc_r * cdf_md2 - S * disc_q * cdf_md1
        delta = disc_q * (cdf_d1 - 1.0)
        theta = (
            -(S * disc_q * pdf_d1 * sigma) / (2.0 * sqrt_T)
            + r * K * disc_r * cdf_md2
            - q * S * disc_q * cdf_md1
        )
        rho = -K * T * disc_r * cdf_md2

    gamma = (disc_q * pdf_d1) / (S * sig_sqrt_T)
    vega = S * disc_q * pdf_d1 * sqrt_T

    return {
        "price": price,
        "delta": delta,
        "gamma": gamma,
        "vega": vega,
        "vega_per_1pct": vega / 100.0,
        "theta": theta,
        "theta_per_day": theta / 365.0,
        "rho": rho,
        "rho_per_1pct": rho / 100.0,
        "d1": d1,
        "d2": d2,
    }


def _crr_binomial_tree(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    option_type: str,
    steps: int,
    q: float = 0.0,
    american: bool = False,
) -> dict[str, float]:
    """Pure-NumPy vectorized Cox-Ross-Rubinstein binomial tree with tree Greeks."""
    is_call = option_type == "call"
    if T == 0.0:
        intrinsic = max(0.0, S - K) if is_call else max(0.0, K - S)
        return {"price": intrinsic, "delta": 0.0, "gamma": 0.0, "theta": 0.0, "u": 1.0, "d": 1.0, "p": 0.5}

    dt = T / steps
    u = math.exp(sigma * math.sqrt(dt))
    d = 1.0 / u
    growth = math.exp((r - q) * dt)
    p = (growth - d) / (u - d)
    if not (0.0 < p < 1.0):
        raise ValueError(
            f"CRR risk-neutral probability p={p:.6f} outside (0, 1); increase 'steps' so d < exp((r-q)*dt) < u"
        )
    disc = math.exp(-r * dt)
    q_prob = 1.0 - p

    # Terminal stock prices at step N: j = 0..N counts down-moves (S * u^(N-j) * d^j)
    j = np.arange(steps + 1, dtype=np.float64)
    st = S * np.power(u, steps - 2.0 * j)
    values = np.maximum(st - K, 0.0) if is_call else np.maximum(K - st, 0.0)

    v2: np.ndarray | None = None
    v1: np.ndarray | None = None

    for step in range(steps - 1, -1, -1):
        values = disc * (p * values[:-1] + q_prob * values[1:])
        if american:
            js = np.arange(step + 1, dtype=np.float64)
            s_layer = S * np.power(u, step - 2.0 * js)
            intrinsic = np.maximum(s_layer - K, 0.0) if is_call else np.maximum(K - s_layer, 0.0)
            values = np.maximum(values, intrinsic)
        if step == 2:
            v2 = values.copy()
        elif step == 1:
            v1 = values.copy()

    price = float(values[0])
    # Tree Greeks from layers 0, 1, 2
    delta = 0.0
    gamma = 0.0
    theta = 0.0
    if v1 is not None and len(v1) == 2:
        su = S * u
        sd = S * d
        delta = float((v1[0] - v1[1]) / (su - sd))
    if v2 is not None and len(v2) == 3:
        suu = S * u * u
        sud = S
        sdd = S * d * d
        du = (v2[0] - v2[1]) / (suu - sud)
        dd = (v2[1] - v2[2]) / (sud - sdd)
        gamma = float((du - dd) / (0.5 * (suu - sdd)))
        theta = float((v2[1] - price) / (2.0 * dt))

    return {
        "price": price,
        "delta": delta,
        "gamma": gamma,
        "theta": theta,
        "u": u,
        "d": d,
        "p": p,
    }


def _solve_implied_volatility(
    S: float,
    K: float,
    T: float,
    r: float,
    market_price: float,
    option_type: str,
    q: float = 0.0,
) -> dict[str, Any]:
    """Exact Black-Scholes Implied Volatility via safeguarded Newton-Raphson + bisection."""
    if T <= 0.0:
        raise ValueError("Implied volatility requires T > 0")
    is_call = option_type == "call"
    disc_q = math.exp(-q * T)
    disc_r = math.exp(-r * T)
    lower_bound = max(0.0, S * disc_q - K * disc_r) if is_call else max(0.0, K * disc_r - S * disc_q)
    upper_bound = S * disc_q if is_call else K * disc_r

    if not (lower_bound < market_price < upper_bound):
        raise ValueError(
            f"market_price={market_price:.6f} violates European {option_type} no-arbitrage bounds "
            f"({lower_bound:.6f}, {upper_bound:.6f})"
        )

    lo = 1e-9
    hi = 5.0
    while _black_scholes_exact(S, K, T, r, hi, option_type, q)["price"] < market_price and hi < 100.0:
        hi *= 2.0
    if _black_scholes_exact(S, K, T, r, hi, option_type, q)["price"] < market_price:
        raise ValueError("Could not bracket implied volatility within sigma <= 100")

    # Brenner-Subrahmanyam / Manaster-Koehler initial guess clamped inside bracket
    sig = math.sqrt(2.0 * abs(math.log(S * disc_q / (K * disc_r))) / T)
    if not (lo < sig < hi) or sig < 0.05:
        sig = 0.25
    sig = max(lo + 1e-8, min(hi - 1e-8, sig))

    tol_p = 1e-12 * max(1.0, market_price)
    iters = 0
    for iters in range(1, 201):
        bs = _black_scholes_exact(S, K, T, r, sig, option_type, q)
        diff = bs["price"] - market_price
        if abs(diff) <= tol_p or (hi - lo) <= 1e-13 * max(1.0, sig):
            break
        if diff < 0.0:
            lo = sig
        else:
            hi = sig
        vega = bs["vega"]
        if vega > 1e-14:
            sig_new = sig - diff / vega
            if lo < sig_new < hi:
                sig = sig_new
                continue
        sig = 0.5 * (lo + hi)

    final_bs = _black_scholes_exact(S, K, T, r, sig, option_type, q)
    return {
        "implied_volatility": sig,
        "market_price": market_price,
        "reconstructed_bs_price": final_bs["price"],
        "pricing_residual": abs(final_bs["price"] - market_price),
        "iterations": iters,
        "greeks": final_bs,
        "no_arbitrage_bounds": {"lower": lower_bound, "upper": upper_bound},
    }


def _solve_option_pricing(params: dict[str, Any]) -> dict[str, Any]:
    S = _as_positive_float(params.get("S", params.get("spot")), "S")
    K = _as_positive_float(params.get("K", params.get("strike")), "K")
    T = _as_nonneg_float(params.get("T", params.get("time_to_expiry")), "T")
    r = _as_float(params.get("r", params.get("risk_free_rate", 0.0)), "r")
    q = _as_float(params.get("q", params.get("dividend_yield", 0.0)), "q")
    opt_type = str(params.get("option_type", "call")).lower().strip()
    if opt_type not in ("call", "put"):
        raise ValueError(f"Invalid option_type '{opt_type}'; use 'call' or 'put'")

    steps = _as_int(params.get("steps", 400), "steps", 1, _MAX_BINOMIAL_STEPS)
    style = str(params.get("exercise_style", "both")).lower().strip()
    if style not in ("european", "american", "both"):
        raise ValueError(f"Invalid exercise_style '{style}'; use 'european', 'american', or 'both'")

    market_price = params.get("market_price")
    sigma_raw = params.get("sigma", params.get("volatility"))

    if market_price is not None and sigma_raw is None:
        mp = _as_positive_float(market_price, "market_price")
        iv_res = _solve_implied_volatility(S, K, T, r, mp, opt_type, q)
        sigma = iv_res["implied_volatility"]
    elif sigma_raw is not None:
        sigma = _as_positive_float(sigma_raw, "sigma")
        iv_res = (
            _solve_implied_volatility(S, K, T, r, _as_positive_float(market_price, "market_price"), opt_type, q)
            if market_price is not None
            else None
        )
    else:
        raise ValueError("option_pricing requires 'sigma' (or 'market_price' for implied volatility)")

    bs_target = _black_scholes_exact(S, K, T, r, sigma, opt_type, q)
    other_type = "put" if opt_type == "call" else "call"
    bs_other = _black_scholes_exact(S, K, T, r, sigma, other_type, q)
    call_p = bs_target["price"] if opt_type == "call" else bs_other["price"]
    put_p = bs_target["price"] if opt_type == "put" else bs_other["price"]
    parity_lhs = call_p - put_p
    parity_rhs = S * math.exp(-q * T) - K * math.exp(-r * T)

    crr_eur = _crr_binomial_tree(S, K, T, r, sigma, opt_type, steps, q, american=False)
    crr_amer = _crr_binomial_tree(S, K, T, r, sigma, opt_type, steps, q, american=True)
    early_ex_premium = max(0.0, crr_amer["price"] - crr_eur["price"])

    out: dict[str, Any] = {
        "ok": True,
        "op": "implied_vol" if (market_price is not None and sigma_raw is None) else "option_pricing",
        "inputs": {
            "S": S,
            "K": K,
            "T": T,
            "r": r,
            "q": q,
            "sigma": sigma,
            "option_type": opt_type,
            "exercise_style": style,
            "steps": steps,
        },
        "black_scholes": bs_target,
        "put_call_parity_residual": abs(parity_lhs - parity_rhs),
        "crr_european": crr_eur,
        "crr_american": crr_amer,
        "early_exercise_premium": early_ex_premium,
        "bs_vs_crr_european_diff": abs(bs_target["price"] - crr_eur["price"]),
        "european_price": crr_eur["price"],
        "american_price": crr_amer["price"],
        "bs_price": bs_target["price"],
    }
    if iv_res is not None:
        out["implied_volatility_result"] = iv_res
        out["implied_volatility"] = iv_res["implied_volatility"]
    return out


# ---------------------------------------------------------------------------
# Markowitz Portfolio Optimization (Unconstrained Analytic + Exact Long-Only)
# ---------------------------------------------------------------------------
def _project_simplex(v: np.ndarray) -> np.ndarray:
    """Exact Euclidean projection onto the probability simplex {w >= 0, sum(w) = 1} (Duchi et al. 2008)."""
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - 1.0
    ind = np.arange(1, len(v) + 1, dtype=np.float64)
    cond = u - cssv / ind > 0.0
    rho = int(np.nonzero(cond)[0][-1])
    theta = cssv[rho] / float(rho + 1)
    return np.maximum(v - theta, 0.0)


def _project_weighted_simplex(v: np.ndarray, a: np.ndarray) -> np.ndarray:
    """Exact Euclidean projection onto {y >= 0, a^T y = 1} (assuming max(a) > 0).

    g(tau) = sum_i a_i * max(0, v_i + tau * a_i) is continuous and monotonically
    non-decreasing for all real vectors `a`, so 1D bisection finds the exact
    Lagrange multiplier tau* to machine precision.
    """
    def _g(tau: float) -> float:
        y = np.maximum(0.0, v + tau * a)
        return float(np.dot(a, y))

    # Bracket tau such that g(lo) <= 1 <= g(hi)
    lo = -1.0
    hi = 1.0
    while _g(hi) < 1.0:
        hi *= 2.0
        if hi > 1e16:
            break
    while _g(lo) > 1.0:
        lo *= 2.0
        if lo < -1e16:
            break
    for _ in range(120):
        mid = 0.5 * (lo + hi)
        val = _g(mid)
        if abs(val - 1.0) <= 1e-14:
            lo = hi = mid
            break
        if val < 1.0:
            lo = mid
        else:
            hi = mid
    tau = 0.5 * (lo + hi)
    return np.maximum(0.0, v + tau * a)


def _solve_long_only_gmv(sigma: np.ndarray) -> tuple[np.ndarray, float]:
    """Exact KKT-verified long-only GMV: min 0.5 w^T Sigma w s.t. w >= 0, 1^T w = 1."""
    n = sigma.shape[0]
    eigs = np.linalg.eigvalsh(sigma)
    L = float(max(eigs[-1], 1e-12))
    step = 1.0 / L

    w = np.full(n, 1.0 / n, dtype=np.float64)
    z = w.copy()
    t = 1.0
    for _ in range(4000):
        grad = sigma @ z
        w_next = _project_simplex(z - step * grad)
        if np.linalg.norm(w_next - w, ord=np.inf) < 1e-14:
            w = w_next
            break
        t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t * t))
        # Adaptive restart if gradient opposes momentum
        if float(np.dot(z - w_next, w_next - w)) > 0.0:
            z = w_next.copy()
            t = 1.0
        else:
            z = w_next + ((t - 1.0) / t_next) * (w_next - w)
            t = t_next
        w = w_next

    # Active-set KKT polish for exact machine-precision optimality
    support = w > 1e-9
    if not np.any(support):
        support[int(np.argmin(np.diag(sigma)))] = True
    for _ in range(50):
        idx = np.flatnonzero(support)
        sub = sigma[np.ix_(idx, idx)]
        try:
            inv_ones = np.linalg.solve(sub, np.ones(len(idx)))
        except np.linalg.LinAlgError:
            break
        denom = float(np.sum(inv_ones))
        if denom <= 0.0:
            break
        w_sub = inv_ones / denom
        if np.any(w_sub < -1e-12):
            worst_local = int(np.argmin(w_sub))
            support[idx[worst_local]] = False
            continue
        w_cand = np.zeros(n, dtype=np.float64)
        w_cand[idx] = np.maximum(w_sub, 0.0)
        w_cand /= float(np.sum(w_cand))
        g = sigma @ w_cand
        lam = float(np.mean(g[idx]))
        inactive = ~support
        if np.any(inactive):
            min_inact_idx = int(np.flatnonzero(inactive)[int(np.argmin(g[inactive]))])
            if g[min_inact_idx] < lam - 1e-11:
                support[min_inact_idx] = True
                continue
        w = w_cand
        break

    # Compute exact KKT optimality residual
    g = sigma @ w
    pos = w > 1e-11
    lam = float(np.dot(w, g))
    kkt_active = float(np.max(np.abs(g[pos] - lam))) if np.any(pos) else 0.0
    kkt_inactive = float(np.max(np.maximum(0.0, lam - g[~pos]))) if np.any(~pos) else 0.0
    return w, max(kkt_active, kkt_inactive)


def _solve_long_only_max_sharpe(mu: np.ndarray, sigma: np.ndarray, rf: float) -> tuple[np.ndarray, float]:
    """Exact KKT-verified long-only max-Sharpe portfolio via Schaible convex QP transform.

    Maximizing (a^T w) / sqrt(w^T Sigma w) s.t. w >= 0, 1^T w = 1 (with a = mu - rf > 0 somewhere)
    is strictly equivalent to min 0.5 y^T Sigma y s.t. y >= 0, a^T y = 1, then w = y / sum(y).
    """
    a = mu - rf
    n = len(mu)
    if float(np.max(a)) <= 1e-14:
        # No asset beats risk-free rate -> best Sharpe is 100% in highest-return asset
        w = np.zeros(n, dtype=np.float64)
        w[int(np.argmax(mu))] = 1.0
        return w, 0.0

    eigs = np.linalg.eigvalsh(sigma)
    L = float(max(eigs[-1], 1e-12))
    step = 1.0 / L

    # Feasible initialization on {y >= 0, a^T y = 1}
    y = np.zeros(n, dtype=np.float64)
    best_i = int(np.argmax(a))
    y[best_i] = 1.0 / float(a[best_i])
    z = y.copy()
    t = 1.0
    for _ in range(5000):
        grad = sigma @ z
        y_next = _project_weighted_simplex(z - step * grad, a)
        if np.linalg.norm(y_next - y, ord=np.inf) < 1e-13 * max(1.0, float(np.linalg.norm(y, ord=np.inf))):
            y = y_next
            break
        t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t * t))
        if float(np.dot(z - y_next, y_next - y)) > 0.0:
            z = y_next.copy()
            t = 1.0
        else:
            z = y_next + ((t - 1.0) / t_next) * (y_next - y)
            t = t_next
        y = y_next

    # Active-set KKT polish: on support S, Sigma_SS y_S = lam * a_S, a_S^T y_S = 1
    support = y > 1e-9 * max(1.0, float(np.max(y)))
    if not np.any(support):
        support[best_i] = True
    for _ in range(60):
        idx = np.flatnonzero(support)
        sub = sigma[np.ix_(idx, idx)]
        a_sub = a[idx]
        try:
            sol = np.linalg.solve(sub, a_sub)
        except np.linalg.LinAlgError:
            break
        denom = float(np.dot(a_sub, sol))
        if denom <= 1e-15:
            break
        y_sub = sol / denom
        if np.any(y_sub < -1e-12 * max(1.0, float(np.max(np.abs(y_sub))))):
            worst_local = int(np.argmin(y_sub))
            support[idx[worst_local]] = False
            continue
        y_cand = np.zeros(n, dtype=np.float64)
        y_cand[idx] = np.maximum(y_sub, 0.0)
        denom_fix = float(np.dot(a, y_cand))
        if denom_fix <= 1e-15:
            break
        y_cand /= denom_fix
        g = sigma @ y_cand
        lam = float(np.dot(y_cand, g))  # since a^T y = 1 and g_i = lam * a_i on support
        inactive = ~support
        if np.any(inactive):
            viol = lam * a[inactive] - g[inactive]
            max_v_pos = int(np.argmax(viol))
            if float(viol[max_v_pos]) > 1e-11 * max(1.0, abs(lam)):
                inact_indices = np.flatnonzero(inactive)
                support[inact_indices[max_v_pos]] = True
                continue
        y = y_cand
        break

    w = y / float(np.sum(y))
    # Verify KKT residual in y-space
    g = sigma @ y
    lam = float(np.dot(y, g))
    pos = y > 1e-11 * max(1.0, float(np.max(y)))
    kkt_act = float(np.max(np.abs(g[pos] - lam * a[pos]))) if np.any(pos) else 0.0
    kkt_inact = float(np.max(np.maximum(0.0, lam * a[~pos] - g[~pos]))) if np.any(~pos) else 0.0
    return w, max(kkt_act, kkt_inact)


def _portfolio_stats(
    w: np.ndarray, mu: np.ndarray, sigma: np.ndarray, rf: float, names: list[str]
) -> dict[str, Any]:
    exp_ret = float(np.dot(w, mu))
    var = max(0.0, float(w @ sigma @ w))
    vol = math.sqrt(var)
    sharpe = ((exp_ret - rf) / vol) if vol > 1e-15 else 0.0
    return {
        "weights": {names[i]: float(w[i]) for i in range(len(names))},
        "weights_vector": [float(x) for x in w],
        "weights_sum": float(np.sum(w)),
        "expected_return": exp_ret,
        "variance": var,
        "volatility": vol,
        "sharpe_ratio": sharpe,
    }


def _solve_markowitz(params: dict[str, Any]) -> dict[str, Any]:
    rf = _as_float(params.get("risk_free_rate", 0.0), "risk_free_rate")

    if "returns_matrix" in params and params["returns_matrix"] is not None:
        rm = np.asarray(params["returns_matrix"], dtype=np.float64)
        if rm.ndim != 2 or rm.shape[0] < 2 or rm.shape[1] < 2:
            raise ValueError("'returns_matrix' must be a 2D array with >= 2 periods and >= 2 assets")
        if rm.shape[1] > _MAX_PORTFOLIO_ASSETS or rm.shape[0] > _MAX_RETURN_SERIES:
            raise ValueError("returns_matrix exceeds resource caps")
        periods_per_year = _as_positive_float(params.get("periods_per_year", 1.0), "periods_per_year")
        mu = np.mean(rm, axis=0) * periods_per_year
        sigma = np.cov(rm, rowvar=False, ddof=1) * periods_per_year
    else:
        raw_mu = params.get("expected_returns")
        raw_cov = params.get("cov_matrix")
        if not isinstance(raw_mu, list) or not isinstance(raw_cov, list):
            raise ValueError("Markowitz requires 'expected_returns' and 'cov_matrix' (or 'returns_matrix')")
        n = len(raw_mu)
        if n < 2 or n > _MAX_PORTFOLIO_ASSETS:
            raise ValueError(f"Number of assets must be in [2, {_MAX_PORTFOLIO_ASSETS}], got {n}")
        mu = np.array([_as_float(x, f"expected_returns[{i}]") for i, x in enumerate(raw_mu)], dtype=np.float64)
        sigma = np.asarray(raw_cov, dtype=np.float64)
        if sigma.shape != (n, n):
            raise ValueError(f"cov_matrix must have shape ({n}, {n}), got {sigma.shape}")

    if not (np.all(np.isfinite(mu)) and np.all(np.isfinite(sigma))):
        raise ValueError("expected_returns and cov_matrix must be finite")
    if float(np.max(np.abs(sigma - sigma.T))) > 1e-8 * max(1.0, float(np.max(np.abs(sigma)))):
        raise ValueError("cov_matrix must be symmetric")
    sigma = 0.5 * (sigma + sigma.T)
    eigs = np.linalg.eigvalsh(sigma)
    if float(eigs[0]) < -1e-10 * max(1.0, float(eigs[-1])):
        raise ValueError(f"cov_matrix is not positive semidefinite (min eigenvalue = {eigs[0]:.3e})")
    is_pd = float(eigs[0]) > 1e-13 * max(1.0, float(eigs[-1]))

    n = len(mu)
    raw_names = params.get("asset_names")
    if raw_names is not None:
        if not isinstance(raw_names, list) or len(raw_names) != n:
            raise ValueError(f"'asset_names' must be a list of length {n}")
        names = [str(x) for x in raw_names]
    else:
        names = [f"Asset_{i}" for i in range(n)]

    # 1. Analytic unconstrained closed-form solutions (requires PD covariance)
    unconstrained: dict[str, Any] = {"available": is_pd}
    if is_pd:
        ones = np.ones(n, dtype=np.float64)
        inv_ones = np.linalg.solve(sigma, ones)
        a_val = float(np.dot(ones, inv_ones))
        w_gmv_u = inv_ones / a_val
        unconstrained["min_variance"] = _portfolio_stats(w_gmv_u, mu, sigma, rf, names)

        excess = mu - rf * ones
        inv_ex = np.linalg.solve(sigma, excess)
        denom_tan = float(np.dot(ones, inv_ex))
        if denom_tan > 1e-12:
            w_tan_u = inv_ex / denom_tan
            unconstrained["max_sharpe_tangency"] = _portfolio_stats(w_tan_u, mu, sigma, rf, names)
        else:
            unconstrained["max_sharpe_tangency"] = None
            unconstrained["tangency_note"] = (
                "No positive-leverage unconstrained tangency portfolio (rf >= GMV expected return)"
            )

    # 2. Exact KKT-verified long-only constrained solutions
    w_gmv_lo, kkt_gmv = _solve_long_only_gmv(sigma)
    w_tan_lo, kkt_tan = _solve_long_only_max_sharpe(mu, sigma, rf)
    long_only_gmv = _portfolio_stats(w_gmv_lo, mu, sigma, rf, names)
    long_only_gmv["kkt_residual"] = kkt_gmv
    long_only_tan = _portfolio_stats(w_tan_lo, mu, sigma, rf, names)
    long_only_tan["kkt_residual"] = kkt_tan

    allow_short = bool(params.get("allow_short", False))
    primary_gmv = unconstrained["min_variance"] if (allow_short and is_pd) else long_only_gmv
    primary_tan = (
        unconstrained.get("max_sharpe_tangency")
        if (allow_short and is_pd and unconstrained.get("max_sharpe_tangency") is not None)
        else long_only_tan
    )

    return {
        "ok": True,
        "op": "markowitz",
        "asset_names": names,
        "risk_free_rate": rf,
        "allow_short": allow_short,
        "covariance_positive_definite": is_pd,
        "min_eigenvalue": float(eigs[0]),
        "min_variance_portfolio": primary_gmv,
        "max_sharpe_portfolio": primary_tan,
        "long_only": {
            "min_variance": long_only_gmv,
            "max_sharpe_tangency": long_only_tan,
        },
        "unconstrained_analytic": unconstrained,
    }


def _solve_risk_metrics(params: dict[str, Any]) -> dict[str, Any]:
    raw_returns = params.get("returns")
    raw_prices = params.get("prices")

    if raw_returns is not None:
        if not isinstance(raw_returns, list) or len(raw_returns) < 2:
            raise ValueError("'returns' must be a list of at least 2 numeric periodic returns")
        if len(raw_returns) > _MAX_RETURN_SERIES:
            raise ValueError(f"'returns' exceeds cap {_MAX_RETURN_SERIES}")
        rets = np.array([_as_float(x, f"returns[{i}]") for i, x in enumerate(raw_returns)], dtype=np.float64)
        if np.any(rets <= -1.0):
            raise ValueError("Periodic simple returns must be > -1.0")
        wealth = np.concatenate(([1.0], np.cumprod(1.0 + rets)))
    elif raw_prices is not None:
        if not isinstance(raw_prices, list) or len(raw_prices) < 3:
            raise ValueError("'prices' must be a list of at least 3 positive prices")
        if len(raw_prices) > _MAX_RETURN_SERIES:
            raise ValueError(f"'prices' exceeds cap {_MAX_RETURN_SERIES}")
        prices = np.array([_as_positive_float(x, f"prices[{i}]") for i, x in enumerate(raw_prices)], dtype=np.float64)
        rets = prices[1:] / prices[:-1] - 1.0
        wealth = prices / prices[0]
    else:
        raise ValueError("risk_metrics requires 'returns' or 'prices'")

    alpha = _as_float(params.get("confidence_level", 0.95), "confidence_level")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"'confidence_level' must lie strictly in (0, 1), got {alpha}")
    rf_annual = _as_float(params.get("risk_free_rate", 0.0), "risk_free_rate")
    periods_per_year = _as_positive_float(params.get("periods_per_year", 252.0), "periods_per_year")
    rf_per = rf_annual / periods_per_year
    mar_per = (
        _as_float(params["target_return"], "target_return")
        if params.get("target_return") is not None
        else rf_per
    )
    notional = (
        _as_positive_float(params["portfolio_value"], "portfolio_value")
        if params.get("portfolio_value") is not None
        else None
    )

    n = len(rets)
    mean_ret = float(np.mean(rets))
    std_ret = float(np.std(rets, ddof=1))
    ann_return_arith = mean_ret * periods_per_year
    ann_vol = std_ret * math.sqrt(periods_per_year)
    total_return = float(wealth[-1] / wealth[0] - 1.0)
    years_span = n / periods_per_year
    cagr = float((wealth[-1] / wealth[0]) ** (1.0 / years_span) - 1.0) if years_span > 0.0 else total_return

    # 1. Historical VaR & Coherent Acerbi-Tasche Empirical CVaR (Expected Shortfall)
    # Positive numbers denote loss magnitude (loss = -return)
    losses = -rets
    losses_desc = np.sort(losses)[::-1]
    hist_var = float(np.quantile(losses, alpha))
    tail_mass = (1.0 - alpha) * n
    k_full = int(math.floor(tail_mass))
    frac = tail_mass - k_full
    if k_full >= n:
        hist_cvar = float(np.mean(losses_desc))
    elif k_full == 0:
        hist_cvar = float(losses_desc[0])
    else:
        tail_sum = float(np.sum(losses_desc[:k_full])) + frac * float(losses_desc[k_full])
        hist_cvar = tail_sum / tail_mass

    tail_exceed = losses[losses >= hist_var]
    hist_cvar_exceedance_mean = float(np.mean(tail_exceed)) if len(tail_exceed) > 0 else hist_cvar

    # 2. Parametric Gaussian VaR & CVaR (exact Phi^{-1}(alpha) via Acklam + Halley, ZERO SciPy)
    z_alpha = _norm_ppf(alpha)
    param_var = -mean_ret + z_alpha * std_ret
    param_cvar = -mean_ret + std_ret * (_norm_pdf(z_alpha) / (1.0 - alpha))

    # 3. Sharpe & Sortino Ratios
    excess = rets - rf_per
    ex_std = float(np.std(excess, ddof=1))
    sharpe_per = (float(np.mean(excess)) / ex_std) if ex_std > 1e-15 else 0.0
    sharpe_ann = sharpe_per * math.sqrt(periods_per_year)

    downside_diff = np.minimum(0.0, rets - mar_per)
    downside_dev = float(math.sqrt(float(np.mean(downside_diff * downside_diff))))
    if downside_dev > 1e-15:
        sortino_per: float | None = (mean_ret - mar_per) / downside_dev
        sortino_ann: float | None = sortino_per * math.sqrt(periods_per_year)
    else:
        sortino_per = None
        sortino_ann = None

    # 4. Exact Max Drawdown over wealth curve (index 0 = initial capital before returns[0])
    running_peak = np.maximum.accumulate(wealth)
    drawdowns = (running_peak - wealth) / running_peak
    trough_idx = int(np.argmax(drawdowns))
    max_dd = float(drawdowns[trough_idx])
    peak_val = float(running_peak[trough_idx])
    trough_val = float(wealth[trough_idx])
    peak_idx = int(np.argmax(wealth[: trough_idx + 1]))
    # First index after trough where wealth >= peak_val
    recovery_idx: int | None = None
    if max_dd > 0.0:
        rec_matches = np.flatnonzero(wealth[trough_idx + 1 :] >= peak_val - 1e-15)
        if len(rec_matches) > 0:
            recovery_idx = trough_idx + 1 + int(rec_matches[0])

    calmar = (cagr / max_dd) if max_dd > 1e-15 else None

    out: dict[str, Any] = {
        "ok": True,
        "op": "risk_metrics",
        "observations": n,
        "confidence_level": alpha,
        "periods_per_year": periods_per_year,
        "mean_return": mean_ret,
        "std_return": std_ret,
        "annualized_return_arithmetic": ann_return_arith,
        "cagr": cagr,
        "total_return": total_return,
        "annualized_volatility": ann_vol,
        "historical_var": hist_var,
        "historical_cvar": hist_cvar,
        "historical_cvar_exceedance_mean": hist_cvar_exceedance_mean,
        "historical_return_quantile": -hist_var,
        "parametric_var": param_var,
        "parametric_cvar": param_cvar,
        "z_score": z_alpha,
        "cvar_ge_var_verified": (hist_cvar >= hist_var - 1e-15) and (param_cvar >= param_var - 1e-15),
        "sharpe_ratio_periodic": sharpe_per,
        "sharpe_ratio": sharpe_ann,
        "downside_deviation_periodic": downside_dev,
        "sortino_ratio_periodic": sortino_per,
        "sortino_ratio": sortino_ann,
        "max_drawdown": max_dd,
        "max_drawdown_peak_index": peak_idx,
        "max_drawdown_trough_index": trough_idx,
        "max_drawdown_recovery_index": recovery_idx,
        "max_drawdown_peak_wealth": peak_val,
        "max_drawdown_trough_wealth": trough_val,
        "calmar_ratio": calmar,
    }
    if notional is not None:
        out["portfolio_value"] = notional
        out["historical_var_dollars"] = hist_var * notional
        out["historical_cvar_dollars"] = hist_cvar * notional
        out["parametric_var_dollars"] = param_var * notional
        out["parametric_cvar_dollars"] = param_cvar * notional
    return out


def solve_derivatives_and_portfolio_risk(params: dict[str, Any]) -> dict[str, Any]:
    op = str(params.get("op", "")).lower().strip()
    if not op:
        if any(k in params for k in ("S", "spot", "K", "strike", "option_type", "market_price")):
            op = "option_pricing"
        elif any(k in params for k in ("cov_matrix", "expected_returns", "returns_matrix")):
            op = "markowitz"
        elif any(k in params for k in ("returns", "prices")):
            op = "risk_metrics"
        else:
            raise ValueError(
                "derivatives_and_portfolio_risk requires op in ('option_pricing', 'implied_vol', 'markowitz', 'risk_metrics')"
            )

    if op in ("option_pricing", "option", "crr", "binomial", "black_scholes", "implied_vol", "iv"):
        return _solve_option_pricing(params)
    if op in ("markowitz", "portfolio_optimization", "efficient_frontier", "tangency"):
        return _solve_markowitz(params)
    if op in ("risk_metrics", "var_cvar", "var", "cvar", "drawdown", "portfolio_risk"):
        return _solve_risk_metrics(params)
    return {
        "ok": False,
        "error": (
            f"Unknown derivatives_and_portfolio_risk op '{op}'; "
            "use option_pricing, implied_vol, markowitz, or risk_metrics"
        ),
    }


# ===========================================================================
# MODE 4: EXACT DECIMAL STARTUP CAP TABLE & LIQUIDATION PREFERENCE WATERFALL
# ===========================================================================
def _solve_cap_table(params: dict[str, Any]) -> dict[str, Any]:
    with localcontext() as ctx:
        ctx.prec = _DEC_PREC

        founders_raw = params.get("founders") or []
        existing_raw = params.get("existing_shareholders") or []
        safes_raw = params.get("safes") or []
        priced_round = params.get("priced_round")

        if not isinstance(founders_raw, list) or not isinstance(existing_raw, list) or not isinstance(safes_raw, list):
            raise ValueError("'founders', 'existing_shareholders', and 'safes' must be lists")
        if len(founders_raw) + len(existing_raw) + len(safes_raw) > _MAX_CAP_TABLE_ITEMS:
            raise ValueError(f"Too many cap-table entries (max {_MAX_CAP_TABLE_ITEMS})")

        # Parse founders & existing holders
        holders: list[dict[str, Any]] = []
        total_existing_issued = _ZERO

        for i, f in enumerate(founders_raw):
            if not isinstance(f, dict):
                raise ValueError(f"founders[{i}] must be a dict")
            name = str(f.get("name", f"Founder_{i + 1}")).strip() or f"Founder_{i + 1}"
            shares = _to_decimal(f.get("shares"), f"founders[{i}].shares")
            if shares <= _ZERO:
                raise ValueError(f"founders[{i}].shares must be > 0")
            holders.append({
                "name": name,
                "share_class": str(f.get("share_class", "Common")).strip() or "Common",
                "type": "common",
                "category": "founder",
                "shares": shares,
                "invested_capital": _ZERO,
                "liquidation_multiple": _ZERO,
                "seniority": 0,
                "participating": False,
                "participation_cap_multiple": None,
            })
            total_existing_issued += shares

        for i, eh in enumerate(existing_raw):
            if not isinstance(eh, dict):
                raise ValueError(f"existing_shareholders[{i}] must be a dict")
            name = str(eh.get("name", f"Holder_{i + 1}")).strip() or f"Holder_{i + 1}"
            shares = _to_decimal(eh.get("shares"), f"existing_shareholders[{i}].shares")
            if shares <= _ZERO:
                raise ValueError(f"existing_shareholders[{i}].shares must be > 0")
            htype = str(eh.get("type", "common")).lower().strip()
            inv = _to_decimal(eh.get("invested_capital", 0), f"existing_shareholders[{i}].invested_capital")
            holders.append({
                "name": name,
                "share_class": str(eh.get("share_class", "Common" if htype == "common" else "Preferred")).strip(),
                "type": htype,
                "category": "existing_shareholder",
                "shares": shares,
                "invested_capital": inv,
                "liquidation_multiple": _to_decimal(eh.get("liquidation_multiple", 1 if htype == "preferred" else 0), "liquidation_multiple"),
                "seniority": _as_int(eh.get("seniority", 1 if htype == "preferred" else 0), "seniority", 0, 100),
                "participating": bool(eh.get("participating", False)),
                "participation_cap_multiple": (
                    _to_decimal(eh["participation_cap_multiple"], "participation_cap_multiple")
                    if eh.get("participation_cap_multiple") is not None
                    else None
                ),
            })
            total_existing_issued += shares

        granted_options = _to_decimal(params.get("existing_option_pool_granted", 0), "existing_option_pool_granted")
        unalloc_pool_exist = _to_decimal(
            params.get("existing_option_pool_unallocated", params.get("existing_option_pool_shares", 0)),
            "existing_option_pool_shares",
        )
        if granted_options < _ZERO or unalloc_pool_exist < _ZERO:
            raise ValueError("Existing option pool shares must be >= 0")

        s_existing = total_existing_issued + granted_options + unalloc_pool_exist
        if s_existing <= _ZERO:
            raise ValueError("Cap table requires positive existing shares (e.g. founders)")

        # Parse SAFEs
        parsed_safes: list[dict[str, Any]] = []
        for i, sf in enumerate(safes_raw):
            if not isinstance(sf, dict):
                raise ValueError(f"safes[{i}] must be a dict")
            sname = str(sf.get("name", f"SAFE_{i + 1}")).strip() or f"SAFE_{i + 1}"
            inv = _to_decimal(sf.get("investment", sf.get("amount")), f"safes[{i}].investment")
            if inv <= _ZERO:
                raise ValueError(f"safes[{i}].investment must be > 0")
            stype = str(sf.get("type", "post_money")).lower().strip()
            if stype not in ("post_money", "pre_money"):
                raise ValueError(f"safes[{i}].type must be 'post_money' or 'pre_money', got '{stype}'")
            cap = _to_decimal(sf["valuation_cap"], f"safes[{i}].valuation_cap") if sf.get("valuation_cap") is not None else None
            if cap is not None and cap <= _ZERO:
                raise ValueError(f"safes[{i}].valuation_cap must be > 0")
            disc_raw = sf.get("discount_rate", sf.get("discount"))
            disc = _to_decimal(disc_raw, f"safes[{i}].discount_rate") if disc_raw is not None else None
            if disc is not None and not (_ZERO <= disc < _ONE):
                raise ValueError(f"safes[{i}].discount_rate must lie in [0, 1), got {disc}")
            liq_mult = _to_decimal(sf.get("liquidation_multiple", 1), f"safes[{i}].liquidation_multiple")
            parsed_safes.append({
                "name": sname,
                "investment": inv,
                "type": stype,
                "valuation_cap": cap,
                "discount_rate": disc,
                "liquidation_multiple": liq_mult,
                "seniority": _as_int(sf.get("seniority", 1), "seniority", 0, 100),
                "participating": bool(sf.get("participating", False)),
                "participation_cap_multiple": (
                    _to_decimal(sf["participation_cap_multiple"], "participation_cap_multiple")
                    if sf.get("participation_cap_multiple") is not None
                    else None
                ),
            })

        # Parse priced round (if any)
        round_name = "Priced Round"
        new_money = _ZERO
        v_pre: Decimal | None = None
        v_post: Decimal | None = None
        target_pool_pct = _ZERO
        pool_timing = "pre_money"
        round_investors: list[dict[str, Any]] = []
        round_liq_mult = _ONE
        round_seniority = 1
        round_participating = False
        round_part_cap: Decimal | None = None

        if priced_round is not None:
            if not isinstance(priced_round, dict):
                raise ValueError("'priced_round' must be a dict")
            round_name = str(priced_round.get("name", "Series A")).strip() or "Series A"
            raw_invs = priced_round.get("investors")
            if raw_invs is not None:
                if not isinstance(raw_invs, list) or not raw_invs:
                    raise ValueError("priced_round.investors must be a non-empty list")
                for j, iv in enumerate(raw_invs):
                    iname = str(iv.get("name", f"{round_name} Investor {j + 1}")).strip()
                    iamt = _to_decimal(iv.get("investment", iv.get("amount")), f"investors[{j}].investment")
                    if iamt <= _ZERO:
                        raise ValueError(f"investors[{j}].investment must be > 0")
                    round_investors.append({"name": iname, "investment": iamt})
                new_money = sum((x["investment"] for x in round_investors), _ZERO)
            else:
                new_money = _to_decimal(priced_round.get("new_money", priced_round.get("investment")), "priced_round.new_money")
                if new_money <= _ZERO:
                    raise ValueError("priced_round.new_money must be > 0")
                round_investors = [{"name": f"{round_name} Investors", "investment": new_money}]

            if priced_round.get("pre_money_valuation") is not None:
                v_pre = _to_decimal(priced_round["pre_money_valuation"], "pre_money_valuation")
                v_post = v_pre + new_money
            elif priced_round.get("post_money_valuation") is not None:
                v_post = _to_decimal(priced_round["post_money_valuation"], "post_money_valuation")
                v_pre = v_post - new_money
            else:
                raise ValueError("priced_round requires 'pre_money_valuation' or 'post_money_valuation'")
            if v_pre <= _ZERO:
                raise ValueError(f"pre_money_valuation must be > 0, got {v_pre}")

            if priced_round.get("target_option_pool_pct") is not None:
                target_pool_pct = _to_decimal(priced_round["target_option_pool_pct"], "target_option_pool_pct")
                if not (_ZERO <= target_pool_pct < _ONE):
                    raise ValueError(f"target_option_pool_pct must lie in [0, 1), got {target_pool_pct}")
            pool_timing = str(priced_round.get("option_pool_timing", "pre_money")).lower().strip()
            if pool_timing not in ("pre_money", "post_money"):
                raise ValueError(f"option_pool_timing must be 'pre_money' or 'post_money', got '{pool_timing}'")

            round_liq_mult = _to_decimal(priced_round.get("liquidation_multiple", 1), "liquidation_multiple")
            round_seniority = _as_int(priced_round.get("seniority", 1), "seniority", 0, 100)
            round_participating = bool(priced_round.get("participating", False))
            if priced_round.get("participation_cap_multiple") is not None:
                round_part_cap = _to_decimal(priced_round["participation_cap_multiple"], "participation_cap_multiple")

        # -------------------------------------------------------------------
        # Exact Coupled Decimal Fixed-Point Solver for SAFEs + Option Pool + Priced Round
        # -------------------------------------------------------------------
        safe_results: list[dict[str, Any]] = []
        pool_increase = _ZERO
        round_share_price: Decimal | None = None
        round_new_shares = _ZERO
        converged = True
        fixed_point_residual = _ZERO

        if priced_round is None:
            # SAFE-only pre-priced-round pro-forma modeling (using valuation caps)
            total_post_frac = _ZERO
            for sf in parsed_safes:
                if sf["type"] == "post_money" and sf["valuation_cap"] is not None:
                    total_post_frac += sf["investment"] / sf["valuation_cap"]
            if total_post_frac >= _ONE:
                raise ValueError(f"Post-money SAFE cap fractions sum to {total_post_frac} >= 1.0 (insolvent dilution)")

            # Pre-money SAFEs first on s_existing
            s_pre_safes = _ZERO
            for sf in parsed_safes:
                if sf["type"] == "pre_money":
                    if sf["valuation_cap"] is None:
                        raise ValueError(f"SAFE '{sf['name']}' requires valuation_cap when no priced_round is provided")
                    p_cap = sf["valuation_cap"] / s_existing
                    sh = sf["investment"] / p_cap
                    s_pre_safes += sh
                    safe_results.append({
                        **sf,
                        "cap_price": p_cap,
                        "discount_price": None,
                        "conversion_price": p_cap,
                        "conversion_basis": "valuation_cap",
                        "shares": sh,
                    })

            s_safe_base = s_existing + s_pre_safes
            s_post_cap_total = s_safe_base / (_ONE - total_post_frac)
            for sf in parsed_safes:
                if sf["type"] == "post_money":
                    if sf["valuation_cap"] is None:
                        raise ValueError(f"SAFE '{sf['name']}' requires valuation_cap when no priced_round is provided")
                    p_cap = sf["valuation_cap"] / s_post_cap_total
                    sh = sf["investment"] / p_cap
                    safe_results.append({
                        **sf,
                        "cap_price": p_cap,
                        "discount_price": None,
                        "conversion_price": p_cap,
                        "conversion_basis": "valuation_cap",
                        "shares": sh,
                    })
            total_shares = s_existing + sum((sr["shares"] for sr in safe_results), _ZERO)
        else:
            assert v_pre is not None and v_post is not None
            # Feasibility sanity check for pre-money pool + new money
            new_money_pct = new_money / v_post
            if pool_timing == "pre_money" and (new_money_pct + target_pool_pct) >= _ONE:
                raise ValueError(
                    f"Infeasible pre-money pool shuffle: new_money_pct ({new_money_pct:.4f}) + "
                    f"target_option_pool_pct ({target_pool_pct:.4f}) >= 1.0"
                )

            # Initialize coupled variables
            s_safes_total = _ZERO
            pool_inc = _ZERO
            p_round = v_pre / s_existing
            safe_shares = [_ZERO for _ in parsed_safes]
            safe_meta: list[tuple[Decimal | None, Decimal | None, Decimal, str]] = []

            max_iter = 400
            for _it in range(max_iter):
                prev_p = p_round
                prev_pool = pool_inc
                prev_safe_sum = sum(safe_shares, _ZERO)

                # Company capitalization for pre-money SAFEs (existing + pre-money pool increase, excl. SAFEs)
                s_pre_safe_cap = s_existing + (pool_inc if pool_timing == "pre_money" else _ZERO)

                # First classify each post-money SAFE's conversion regime and solve exact closed-form S_post_safe_cap
                s_post_est = s_existing + prev_safe_sum
                for _inner in range(10):
                    post_cap_frac = _ZERO
                    other_safe_shares = _ZERO
                    for sf in parsed_safes:
                        disc_p = p_round * (_ONE - sf["discount_rate"]) if sf["discount_rate"] is not None else None
                        cands: list[tuple[Decimal, str]] = []
                        if sf["type"] == "pre_money":
                            cap_p = (sf["valuation_cap"] / s_pre_safe_cap) if sf["valuation_cap"] is not None else None
                            if cap_p is not None:
                                cands.append((cap_p, "valuation_cap"))
                            if disc_p is not None:
                                cands.append((disc_p, "discount_rate"))
                            cands.append((p_round, "priced_round_par"))
                            conv_p, _ = min(cands, key=lambda x: x[0])
                            other_safe_shares += sf["investment"] / conv_p
                        else:
                            cap_p = (sf["valuation_cap"] / s_post_est) if sf["valuation_cap"] is not None else None
                            if cap_p is not None:
                                cands.append((cap_p, "valuation_cap"))
                            if disc_p is not None:
                                cands.append((disc_p, "discount_rate"))
                            cands.append((p_round, "priced_round_par"))
                            conv_p, basis = min(cands, key=lambda x: x[0])
                            if basis == "valuation_cap" and sf["valuation_cap"] is not None:
                                post_cap_frac += sf["investment"] / sf["valuation_cap"]
                            else:
                                other_safe_shares += sf["investment"] / conv_p
                    if post_cap_frac >= _ONE:
                        raise ValueError(
                            f"Post-money SAFE valuation cap fractions sum to {post_cap_frac:.6f} >= 1.0 (infeasible dilution)"
                        )
                    s_post_new = (s_existing + other_safe_shares) / (_ONE - post_cap_frac)
                    if abs(s_post_new - s_post_est) <= Decimal("1e-34") * max(_ONE, s_post_new):
                        s_post_est = s_post_new
                        break
                    s_post_est = s_post_new

                s_post_safe_cap = s_post_est
                new_safe_shares: list[Decimal] = []
                new_meta: list[tuple[Decimal | None, Decimal | None, Decimal, str]] = []
                for sf in parsed_safes:
                    cap_price: Decimal | None = None
                    if sf["valuation_cap"] is not None:
                        denom_cap = s_post_safe_cap if sf["type"] == "post_money" else s_pre_safe_cap
                        cap_price = sf["valuation_cap"] / denom_cap
                    disc_price: Decimal | None = None
                    if sf["discount_rate"] is not None:
                        disc_price = p_round * (_ONE - sf["discount_rate"])

                    if cap_price is not None and disc_price is not None:
                        if cap_price <= disc_price:
                            conv_p = cap_price
                            basis = "valuation_cap"
                        else:
                            conv_p = disc_price
                            basis = "discount_rate"
                    elif cap_price is not None:
                        conv_p = cap_price
                        basis = "valuation_cap"
                    elif disc_price is not None:
                        conv_p = disc_price
                        basis = "discount_rate"
                    else:
                        conv_p = p_round
                        basis = "priced_round_par"

                    if conv_p > p_round:
                        conv_p = p_round
                        basis = "priced_round_par"

                    new_safe_shares.append(sf["investment"] / conv_p)
                    new_meta.append((cap_price, disc_price, conv_p, basis))

                s_safes_total = sum(new_safe_shares, _ZERO)

                # Solve exact option pool expansion & priced round share price
                if pool_timing == "pre_money":
                    # Pre-money pool shuffle:
                    # S_round = s_existing + s_safes_total + pool_inc
                    # S_total = S_round * (v_post / v_pre)
                    # Want (unalloc_pool_exist + pool_inc) / S_total = target_pool_pct
                    # => unalloc_pool_exist + pool_inc = target_pool_pct * (v_post / v_pre) * (s_existing + s_safes_total + pool_inc)
                    k_pool = target_pool_pct * (v_post / v_pre)
                    if k_pool >= _ONE:
                        raise ValueError("Infeasible pre-money option pool target for given valuation")
                    raw_pool_inc = (k_pool * (s_existing + s_safes_total) - unalloc_pool_exist) / (_ONE - k_pool)
                    pool_inc = max(_ZERO, raw_pool_inc)
                    s_round = s_existing + s_safes_total + pool_inc
                    p_round = v_pre / s_round
                    s_new = new_money / p_round
                    s_total = s_round + s_new
                else:
                    # Post-money pool: Series A prices BEFORE pool expansion, then pool dilutes everyone pro rata
                    s_round = s_existing + s_safes_total
                    p_round = v_pre / s_round
                    s_new = new_money / p_round
                    s_pre_pool_total = s_round + s_new
                    # Want (unalloc_pool_exist + pool_inc) / (s_pre_pool_total + pool_inc) = target_pool_pct
                    raw_pool_inc = (target_pool_pct * s_pre_pool_total - unalloc_pool_exist) / (_ONE - target_pool_pct)
                    pool_inc = max(_ZERO, raw_pool_inc)
                    s_total = s_pre_pool_total + pool_inc

                safe_shares = new_safe_shares
                safe_meta = new_meta

                err_p = abs(p_round - prev_p) / max(_ONE, abs(p_round))
                err_pool = abs(pool_inc - prev_pool) / max(_ONE, abs(s_total))
                err_s = abs(s_safes_total - prev_safe_sum) / max(_ONE, abs(s_total))
                fixed_point_residual = max(err_p, err_pool, err_s)
                if fixed_point_residual < Decimal("1e-32"):
                    break
            else:
                converged = fixed_point_residual < Decimal("1e-18")
                if not converged:
                    raise ValueError(
                        f"Cap table SAFE/pool fixed point did not converge (residual={float(fixed_point_residual):.3e}); "
                        "check that combined SAFE caps and round terms do not exceed 100% dilution"
                    )

            pool_increase = pool_inc
            round_share_price = p_round
            round_new_shares = new_money / p_round
            total_shares = s_existing + sum(safe_shares, _ZERO) + pool_increase + round_new_shares

            for sf, sh, (cap_p, disc_p, conv_p, basis) in zip(parsed_safes, safe_shares, safe_meta):
                safe_results.append({
                    **sf,
                    "cap_price": cap_p,
                    "discount_price": disc_p,
                    "conversion_price": conv_p,
                    "conversion_basis": basis,
                    "shares": sh,
                })

        # Build unified post-round ledger of shareholders & share classes
        cap_rows: list[dict[str, Any]] = []

        for h in holders:
            cap_rows.append(h)

        if granted_options > _ZERO:
            cap_rows.append({
                "name": "Option Pool (Granted)",
                "share_class": "Common (Options)",
                "type": "common",
                "category": "option_pool_granted",
                "shares": granted_options,
                "invested_capital": _ZERO,
                "liquidation_multiple": _ZERO,
                "seniority": 0,
                "participating": False,
                "participation_cap_multiple": None,
            })

        total_unalloc_pool = unalloc_pool_exist + pool_increase
        if total_unalloc_pool > _ZERO:
            cap_rows.append({
                "name": "Option Pool (Unallocated)",
                "share_class": "Option Pool",
                "type": "common",
                "category": "option_pool_unallocated",
                "shares": total_unalloc_pool,
                "invested_capital": _ZERO,
                "liquidation_multiple": _ZERO,
                "seniority": 0,
                "participating": False,
                "participation_cap_multiple": None,
            })

        for sr in safe_results:
            cap_rows.append({
                "name": sr["name"],
                "share_class": f"SAFE Preferred ({sr['name']})",
                "type": "preferred",
                "category": f"safe_{sr['type']}",
                "shares": sr["shares"],
                "invested_capital": sr["investment"],
                "issue_price": sr["conversion_price"],
                "conversion_basis": sr["conversion_basis"],
                "cap_price": sr["cap_price"],
                "discount_price": sr["discount_price"],
                "liquidation_multiple": sr["liquidation_multiple"],
                "seniority": sr["seniority"],
                "participating": sr["participating"],
                "participation_cap_multiple": sr["participation_cap_multiple"],
            })

        if priced_round is not None:
            assert round_share_price is not None
            for inv in round_investors:
                ish = inv["investment"] / round_share_price
                cap_rows.append({
                    "name": inv["name"],
                    "share_class": round_name,
                    "type": "preferred",
                    "category": "priced_round",
                    "shares": ish,
                    "invested_capital": inv["investment"],
                    "issue_price": round_share_price,
                    "liquidation_multiple": round_liq_mult,
                    "seniority": round_seniority,
                    "participating": round_participating,
                    "participation_cap_multiple": round_part_cap,
                })

        # Verify exact share sum and exact 100% ownership sum in Decimal
        sum_shares_check = sum((r["shares"] for r in cap_rows), _ZERO)
        if abs(sum_shares_check - total_shares) > Decimal("1e-24") * max(_ONE, total_shares):
            raise RuntimeError("Cap table share conservation failed")

        ownership_sum_dec = _ZERO
        formatted_rows: list[dict[str, Any]] = []
        waterfall_classes: list[dict[str, Any]] = []

        for r in cap_rows:
            own_frac = r["shares"] / sum_shares_check
            own_pct = own_frac * _HUNDRED
            ownership_sum_dec += own_pct
            row_out: dict[str, Any] = {
                "name": r["name"],
                "share_class": r["share_class"],
                "type": r["type"],
                "category": r["category"],
                "shares": float(r["shares"]),
                "shares_str": f"{r['shares']:.6f}",
                "ownership_fraction": float(own_frac),
                "ownership_pct": float(own_pct),
                "ownership_pct_str": f"{own_pct:.6f}",
                "invested_capital": float(r["invested_capital"]),
                "invested_capital_str": _fmt_cent(r["invested_capital"]),
            }
            if "issue_price" in r and r["issue_price"] is not None:
                row_out["price_per_share"] = float(r["issue_price"])
                row_out["price_per_share_str"] = f"{r['issue_price']:.6f}"
            if "conversion_basis" in r:
                row_out["conversion_basis"] = r["conversion_basis"]
                row_out["cap_price"] = float(r["cap_price"]) if r["cap_price"] is not None else None
                row_out["discount_price"] = float(r["discount_price"]) if r["discount_price"] is not None else None
            formatted_rows.append(row_out)

            wf_entry: dict[str, Any] = {
                "name": r["name"],
                "shares": str(r["shares"]),
                "type": r["type"],
                "invested_capital": str(r["invested_capital"]),
                "liquidation_multiple": str(r["liquidation_multiple"]),
                "seniority": r["seniority"],
                "participating": r["participating"],
            }
            if r["participation_cap_multiple"] is not None:
                wf_entry["participation_cap_multiple"] = str(r["participation_cap_multiple"])
            waterfall_classes.append(wf_entry)

        safe_summary = [
            {
                "name": sr["name"],
                "type": sr["type"],
                "investment": float(sr["investment"]),
                "valuation_cap": float(sr["valuation_cap"]) if sr["valuation_cap"] is not None else None,
                "discount_rate": float(sr["discount_rate"]) if sr["discount_rate"] is not None else None,
                "cap_price": float(sr["cap_price"]) if sr["cap_price"] is not None else None,
                "discount_price": float(sr["discount_price"]) if sr["discount_price"] is not None else None,
                "conversion_price": float(sr["conversion_price"]),
                "conversion_basis": sr["conversion_basis"],
                "shares": float(sr["shares"]),
                "ownership_pct": float((sr["shares"] / sum_shares_check) * _HUNDRED),
            }
            for sr in safe_results
        ]

        return {
            "ok": True,
            "op": "cap_table",
            "pre_round_existing_shares": float(s_existing),
            "post_round_total_shares": float(sum_shares_check),
            "post_round_total_shares_str": f"{sum_shares_check:.6f}",
            "round_name": round_name if priced_round is not None else None,
            "pre_money_valuation": float(v_pre) if v_pre is not None else None,
            "new_money": float(new_money) if priced_round is not None else 0.0,
            "post_money_valuation": float(v_post) if v_post is not None else None,
            "round_price_per_share": float(round_share_price) if round_share_price is not None else None,
            "round_price_per_share_str": f"{round_share_price:.6f}" if round_share_price is not None else None,
            "option_pool_timing": pool_timing if priced_round is not None else None,
            "option_pool_increase_shares": float(pool_increase),
            "option_pool_unallocated_pct": float((total_unalloc_pool / sum_shares_check) * _HUNDRED),
            "ownership_pct_sum": float(ownership_sum_dec),
            "ownership_pct_sum_str": f"{ownership_sum_dec:.6f}",
            "ownership_sum_exact_100": abs(ownership_sum_dec - _HUNDRED) < Decimal("1e-24"),
            "fixed_point_residual": float(fixed_point_residual),
            "safe_conversions": safe_summary,
            "cap_table": formatted_rows,
            "waterfall_share_classes": waterfall_classes,
        }


# ---------------------------------------------------------------------------
# Exact Penny-Exact Liquidation Preference Waterfall Solver
# ---------------------------------------------------------------------------
def _eval_waterfall_profile(
    classes: list[dict[str, Any]],
    distributable: Decimal,
    convert_flags: dict[int, bool],
) -> tuple[list[Decimal], list[Decimal], list[Decimal], list[str]]:
    """Evaluate exact Decimal payouts for a given preferred conversion strategy profile.

    Returns (total_payouts, pref_payouts, residual_payouts, decisions).
    """
    n = len(classes)
    pref_paid = [_ZERO] * n
    resid_paid = [_ZERO] * n
    decisions = ["common"] * n
    remaining = distributable

    # 1. Liquidation preference tiers (strictly highest seniority first; equal seniority = pari passu)
    tiers: dict[int, list[int]] = defaultdict(list)
    for i, c in enumerate(classes):
        if c["type"] == "preferred":
            if convert_flags.get(i, False):
                decisions[i] = "convert_to_common"
            else:
                tiers[c["seniority"]].append(i)

    for sen in sorted(tiers.keys(), reverse=True):
        if remaining <= _ZERO:
            break
        idxs = tiers[sen]
        prefs = [classes[i]["liquidation_preference"] for i in idxs]
        tier_total = sum(prefs, _ZERO)
        if tier_total <= _ZERO:
            continue
        if remaining >= tier_total:
            for i, p_amt in zip(idxs, prefs):
                pref_paid[i] = p_amt
            remaining -= tier_total
        else:
            # Pari passu pro-rata split by preference claim
            for i, p_amt in zip(idxs, prefs):
                pref_paid[i] = remaining * (p_amt / tier_total)
            remaining = _ZERO
            break

    # 2. Residual distribution across Common + Converting Preferred + Participating Preferred (water-filling caps)
    active: set[int] = set()
    caps_room: dict[int, Decimal | None] = {}
    for i, c in enumerate(classes):
        if c["type"] == "common":
            active.add(i)
            caps_room[i] = None
        elif convert_flags.get(i, False):
            active.add(i)
            caps_room[i] = None
        elif c["participating"]:
            cap_amt = c["participation_cap_amount"]
            if cap_amt is None:
                active.add(i)
                caps_room[i] = None
                decisions[i] = "participate"
            else:
                room = cap_amt - pref_paid[i]
                if room > _ZERO:
                    active.add(i)
                    caps_room[i] = room
                    decisions[i] = "participate"
                else:
                    decisions[i] = "participate_capped"
        else:
            decisions[i] = "take_preference"

    # Exact water-filling loop for participation caps
    while remaining > _ZERO and active:
        tot_sh = sum((classes[i]["shares"] for i in active), _ZERO)
        if tot_sh <= _ZERO:
            break
        hit_caps: list[int] = []
        pro_rata: dict[int, Decimal] = {}
        for i in active:
            alloc = remaining * (classes[i]["shares"] / tot_sh)
            pro_rata[i] = alloc
            rm = caps_room[i]
            if rm is not None and alloc >= rm:
                hit_caps.append(i)
        if hit_caps:
            for i in hit_caps:
                rm = caps_room[i]
                assert rm is not None
                resid_paid[i] += rm
                remaining -= rm
                decisions[i] = "participate_capped"
                active.remove(i)
        else:
            for i in active:
                resid_paid[i] += pro_rata[i]
            remaining = _ZERO
            break

    # Edge case: if all residual recipients hit caps and cash still remains, distribute remainder to common/converting
    if remaining > _ZERO:
        uncapped = [i for i, c in enumerate(classes) if c["type"] == "common" or convert_flags.get(i, False)]
        if uncapped:
            tot_sh = sum((classes[i]["shares"] for i in uncapped), _ZERO)
            for i in uncapped:
                resid_paid[i] += remaining * (classes[i]["shares"] / tot_sh)
            remaining = _ZERO
        else:
            # No common/converting shares exist at all — distribute proportionally by total shares
            tot_sh = sum((c["shares"] for c in classes), _ZERO)
            for i, c in enumerate(classes):
                resid_paid[i] += remaining * (c["shares"] / tot_sh)
            remaining = _ZERO

    totals = [pref_paid[i] + resid_paid[i] for i in range(n)]
    return totals, pref_paid, resid_paid, decisions


def _find_optimal_conversion_profile(
    classes: list[dict[str, Any]], distributable: Decimal
) -> tuple[dict[int, bool], bool]:
    """Find exact Nash-equilibrium optimal convert-vs-preference strategy profile.

    Preferred classes with a genuine choice are:
      - Non-participating preferred (choose PREF vs CONVERT)
      - Capped participating preferred (choose PARTICIPATE_CAPPED vs CONVERT)
    Uncapped participating preferred strictly dominates converting (always False).
    """
    choice_indices = [
        i
        for i, c in enumerate(classes)
        if c["type"] == "preferred" and ((not c["participating"]) or (c["participation_cap_amount"] is not None))
    ]
    m = len(choice_indices)
    if m == 0:
        return {}, True

    tol = Decimal("1e-18") * max(_ONE, distributable)

    def _is_nash(flags: dict[int, bool], totals: list[Decimal]) -> bool:
        for idx in choice_indices:
            alt = dict(flags)
            alt[idx] = not flags[idx]
            alt_tot, _, _, _ = _eval_waterfall_profile(classes, distributable, alt)
            if alt_tot[idx] > totals[idx] + tol:
                return False
            # Tie-breaking preference: if converting yields equal payout (within tol), stay preferred only if strictly not worse
        return True

    if m <= _MAX_EXACT_WATERFALL_ENUM_CLASSES:
        nash_candidates: list[tuple[dict[int, bool], list[Decimal], int]] = []
        for mask in range(1 << m):
            flags = {choice_indices[b]: bool((mask >> b) & 1) for b in range(m)}
            totals, _, _, _ = _eval_waterfall_profile(classes, distributable, flags)
            if _is_nash(flags, totals):
                n_conv = sum(1 for v in flags.values() if v)
                nash_candidates.append((flags, totals, n_conv))
        if nash_candidates:
            # Deterministic canonical selection: maximize total preferred payout, then fewest conversions on exact tie
            best = max(
                nash_candidates,
                key=lambda item: (
                    sum((item[1][i] for i in choice_indices), _ZERO),
                    -item[2],
                ),
            )
            return best[0], True

    # Fallback for large m > 14: iterative seniority-ordered best-response convergence
    flags = {idx: False for idx in choice_indices}
    ordered = sorted(choice_indices, key=lambda i: (classes[i]["seniority"], i))
    for _ in range(100):
        changed = False
        cur_tot, _, _, _ = _eval_waterfall_profile(classes, distributable, flags)
        for idx in ordered:
            alt = dict(flags)
            alt[idx] = not flags[idx]
            alt_tot, _, _, _ = _eval_waterfall_profile(classes, distributable, alt)
            if alt_tot[idx] > cur_tot[idx] + tol:
                flags[idx] = alt[idx]
                cur_tot = alt_tot
                changed = True
        if not changed:
            break
    final_tot, _, _, _ = _eval_waterfall_profile(classes, distributable, flags)
    return flags, _is_nash(flags, final_tot)


def _quantize_penny_exact(exact_amounts: list[Decimal], target_total_cent: Decimal) -> list[Decimal]:
    """Hamilton / Largest-Remainder penny rounding guaranteeing sum == exact target_total_cent."""
    if not exact_amounts:
        return []
    floored = [amt.quantize(_CENT, rounding=ROUND_DOWN) for amt in exact_amounts]
    rem_cents_dec = (target_total_cent - sum(floored, _ZERO)) * _HUNDRED
    rem_cents = int(rem_cents_dec.to_integral_value(rounding=ROUND_HALF_UP))
    if rem_cents == 0:
        return floored

    # Sort indices by descending fractional remainder (tie-break: largest exact payout, then index)
    remainders = [exact_amounts[i] - floored[i] for i in range(len(exact_amounts))]
    if rem_cents > 0:
        order = sorted(
            range(len(exact_amounts)),
            key=lambda i: (remainders[i], exact_amounts[i], -i),
            reverse=True,
        )
        for k in range(rem_cents):
            floored[order[k % len(order)]] += _CENT
    else:
        order = sorted(
            range(len(exact_amounts)),
            key=lambda i: (remainders[i], -exact_amounts[i], i),
        )
        for k in range(-rem_cents):
            idx = order[k % len(order)]
            if floored[idx] >= _CENT:
                floored[idx] -= _CENT
    return floored


def _run_single_waterfall(
    classes: list[dict[str, Any]], exit_proceeds: Decimal, expenses: Decimal
) -> dict[str, Any]:
    with localcontext() as ctx:
        ctx.prec = _DEC_PREC
        exit_cent = exit_proceeds.quantize(_CENT, rounding=ROUND_HALF_UP)
        exp_cent = expenses.quantize(_CENT, rounding=ROUND_HALF_UP)
        if exp_cent > exit_cent:
            raise ValueError(f"transaction_expenses ({exp_cent}) cannot exceed exit_proceeds ({exit_cent})")
        distributable = exit_cent - exp_cent

        opt_flags, nash_verified = _find_optimal_conversion_profile(classes, distributable)
        totals_exact, pref_exact, resid_exact, decisions = _eval_waterfall_profile(
            classes, distributable, opt_flags
        )
        totals_cent = _quantize_penny_exact(totals_exact, distributable)

        # Align pref_cent + resid_cent == totals_cent per class
        payout_rows: list[dict[str, Any]] = []
        total_shares = sum((c["shares"] for c in classes), _ZERO)

        for i, c in enumerate(classes):
            tot_c = totals_cent[i]
            pref_c = min(tot_c, pref_exact[i].quantize(_CENT, rounding=ROUND_HALF_UP))
            resid_c = tot_c - pref_c
            inv = c["invested_capital"]
            moic = float(tot_c / inv) if inv > _ZERO else None
            eff_pps = float(tot_c / c["shares"]) if c["shares"] > _ZERO else 0.0
            pct_proc = float((tot_c / exit_cent) * _HUNDRED) if exit_cent > _ZERO else 0.0

            payout_rows.append({
                "name": c["name"],
                "type": c["type"],
                "shares": float(c["shares"]),
                "ownership_pct": float((c["shares"] / total_shares) * _HUNDRED),
                "invested_capital": float(inv),
                "invested_capital_str": _fmt_cent(inv),
                "liquidation_preference": float(c["liquidation_preference"]),
                "liquidation_preference_str": _fmt_cent(c["liquidation_preference"]),
                "seniority": c["seniority"],
                "participating": c["participating"],
                "participation_cap_multiple": (
                    float(c["participation_cap_multiple"]) if c["participation_cap_multiple"] is not None else None
                ),
                "decision": decisions[i],
                "converted_to_common": bool(opt_flags.get(i, False)),
                "preference_payout": float(pref_c),
                "preference_payout_str": _fmt_cent(pref_c),
                "residual_payout": float(resid_c),
                "residual_payout_str": _fmt_cent(resid_c),
                "total_payout": float(tot_c),
                "total_payout_str": _fmt_cent(tot_c),
                "pct_of_exit_proceeds": pct_proc,
                "effective_price_per_share": eff_pps,
                "moic": moic,
            })

        sum_payouts_cent = sum(totals_cent, _ZERO)
        residual_penny_leakage = exit_cent - (sum_payouts_cent + exp_cent)
        if residual_penny_leakage != _ZERO:
            raise RuntimeError(f"Waterfall penny conservation violated: residual={residual_penny_leakage}")

        return {
            "exit_proceeds": float(exit_cent),
            "exit_proceeds_str": _fmt_cent(exit_cent),
            "transaction_expenses": float(exp_cent),
            "transaction_expenses_str": _fmt_cent(exp_cent),
            "distributable_proceeds": float(distributable),
            "distributable_proceeds_str": _fmt_cent(distributable),
            "total_distributed": float(sum_payouts_cent),
            "total_distributed_str": _fmt_cent(sum_payouts_cent),
            "penny_leakage_str": _fmt_cent(residual_penny_leakage),
            "exact_conservation_verified": (sum_payouts_cent + exp_cent) == exit_cent,
            "nash_equilibrium_verified": nash_verified,
            "payouts": payout_rows,
            "payouts_by_name": {r["name"]: r["total_payout"] for r in payout_rows},
            "payouts_by_name_str": {r["name"]: r["total_payout_str"] for r in payout_rows},
        }


def _parse_waterfall_classes(raw_classes: list[dict[str, Any]], seniority_order: list[str] | None = None) -> list[dict[str, Any]]:
    if not isinstance(raw_classes, list) or not raw_classes:
        raise ValueError("'share_classes' must be a non-empty list of share class dicts")
    if len(raw_classes) > _MAX_WATERFALL_CLASSES:
        raise ValueError(f"Too many share classes ({len(raw_classes)} > {_MAX_WATERFALL_CLASSES})")

    order_map: dict[str, int] = {}
    if seniority_order:
        n_ord = len(seniority_order)
        for idx, nm in enumerate(seniority_order):
            order_map[str(nm).strip().lower()] = n_ord - idx

    parsed: list[dict[str, Any]] = []
    with localcontext() as ctx:
        ctx.prec = _DEC_PREC
        for i, rc in enumerate(raw_classes):
            if not isinstance(rc, dict):
                raise ValueError(f"share_classes[{i}] must be a dict")
            name = str(rc.get("name", f"Class_{i + 1}")).strip() or f"Class_{i + 1}"
            shares = _to_decimal(rc.get("shares"), f"share_classes[{i}].shares")
            if shares <= _ZERO:
                raise ValueError(f"share_classes[{i}].shares must be > 0")

            # Infer type: preferred if explicitly preferred or has liquidation_preference/invested_capital > 0
            raw_type = rc.get("type")
            has_inv = rc.get("invested_capital") is not None and _to_decimal(rc["invested_capital"], "invested_capital") > _ZERO
            has_pref = rc.get("liquidation_preference") is not None and _to_decimal(rc["liquidation_preference"], "liquidation_preference") > _ZERO
            if raw_type is not None:
                ctype = str(raw_type).lower().strip()
                if ctype not in ("preferred", "common"):
                    raise ValueError(f"share_classes[{i}].type must be 'preferred' or 'common', got '{ctype}'")
            else:
                ctype = "preferred" if (has_inv or has_pref) else "common"

            if ctype == "preferred":
                if rc.get("invested_capital") is not None:
                    inv = _to_decimal(rc["invested_capital"], f"share_classes[{i}].invested_capital")
                elif rc.get("issue_price") is not None:
                    inv = shares * _to_decimal(rc["issue_price"], f"share_classes[{i}].issue_price")
                elif rc.get("liquidation_preference") is not None:
                    inv = _to_decimal(rc["liquidation_preference"], f"share_classes[{i}].liquidation_preference")
                else:
                    raise ValueError(f"Preferred class '{name}' requires 'invested_capital', 'issue_price', or 'liquidation_preference'")
                if inv < _ZERO:
                    raise ValueError(f"Preferred class '{name}' invested_capital must be >= 0")

                mult = _to_decimal(rc.get("liquidation_multiple", 1), f"share_classes[{i}].liquidation_multiple")
                if mult < _ZERO:
                    raise ValueError(f"Preferred class '{name}' liquidation_multiple must be >= 0")

                if rc.get("liquidation_preference") is not None:
                    liq_pref = _to_decimal(rc["liquidation_preference"], f"share_classes[{i}].liquidation_preference")
                else:
                    liq_pref = inv * mult

                participating = bool(rc.get("participating", False))
                cap_mult_raw = rc.get("participation_cap_multiple", rc.get("participation_cap"))
                cap_dollars_raw = rc.get("participation_cap_dollars")
                cap_mult: Decimal | None = None
                cap_amount: Decimal | None = None
                if participating:
                    if cap_dollars_raw is not None:
                        cap_amount = _to_decimal(cap_dollars_raw, "participation_cap_dollars")
                        cap_mult = (cap_amount / inv) if inv > _ZERO else None
                    elif cap_mult_raw is not None:
                        cap_mult = _to_decimal(cap_mult_raw, "participation_cap_multiple")
                        cap_amount = inv * cap_mult
                    if cap_amount is not None and cap_amount < _ZERO:
                        raise ValueError("participation cap must be >= 0")

                if name.lower() in order_map:
                    seniority = order_map[name.lower()]
                else:
                    seniority = _as_int(rc.get("seniority", 1), f"share_classes[{i}].seniority", 0, 1000)
            else:
                inv = _to_decimal(rc.get("invested_capital", 0), "invested_capital")
                mult = _ZERO
                liq_pref = _ZERO
                participating = False
                cap_mult = None
                cap_amount = None
                seniority = 0

            parsed.append({
                "name": name,
                "type": ctype,
                "shares": shares,
                "invested_capital": inv,
                "liquidation_multiple": mult,
                "liquidation_preference": liq_pref,
                "seniority": seniority,
                "participating": participating,
                "participation_cap_multiple": cap_mult,
                "participation_cap_amount": cap_amount,
            })
    return parsed


def _solve_waterfall(params: dict[str, Any]) -> dict[str, Any]:
    raw_classes = params.get("share_classes")
    if raw_classes is None:
        raise ValueError("waterfall requires 'share_classes'")
    seniority_order = params.get("seniority_order")
    classes = _parse_waterfall_classes(raw_classes, seniority_order)
    expenses = _to_decimal(params.get("transaction_expenses", 0), "transaction_expenses")
    if expenses < _ZERO:
        raise ValueError("'transaction_expenses' must be >= 0")

    if "exit_proceeds_list" in params and params["exit_proceeds_list"] is not None:
        raw_list = params["exit_proceeds_list"]
        if not isinstance(raw_list, list) or not raw_list or len(raw_list) > 200:
            raise ValueError("'exit_proceeds_list' must be a non-empty list of <= 200 exit valuations")
        sweep = []
        for idx, ep in enumerate(raw_list):
            ep_dec = _to_decimal(ep, f"exit_proceeds_list[{idx}]")
            if ep_dec < _ZERO:
                raise ValueError(f"exit_proceeds_list[{idx}] must be >= 0")
            sweep.append(_run_single_waterfall(classes, ep_dec, expenses))
        return {"ok": True, "op": "waterfall", "sweep": sweep}

    exit_proceeds = _to_decimal(params.get("exit_proceeds"), "exit_proceeds")
    if exit_proceeds < _ZERO:
        raise ValueError("'exit_proceeds' must be >= 0")
    single = _run_single_waterfall(classes, exit_proceeds, expenses)
    return {"ok": True, "op": "waterfall", **single}


def solve_cap_table_and_waterfall(params: dict[str, Any]) -> dict[str, Any]:
    op = str(params.get("op", "")).lower().strip()
    if not op:
        has_cap = any(k in params for k in ("founders", "safes", "priced_round", "existing_shareholders"))
        has_wf = any(k in params for k in ("exit_proceeds", "exit_proceeds_list"))
        if has_cap and has_wf:
            op = "cap_table_and_waterfall"
        elif has_wf or "share_classes" in params:
            op = "waterfall"
        elif has_cap:
            op = "cap_table"
        else:
            raise ValueError(
                "cap_table_and_waterfall requires op in ('cap_table', 'waterfall', 'cap_table_and_waterfall')"
            )

    if op in ("cap_table", "dilution", "round_modeling", "safe"):
        return _solve_cap_table(params)
    if op in ("waterfall", "liquidation_waterfall", "exit_waterfall"):
        return _solve_waterfall(params)
    if op in ("cap_table_and_waterfall", "full", "both"):
        cap_res = _solve_cap_table(params)
        wf_params: dict[str, Any] = {
            "share_classes": cap_res["waterfall_share_classes"],
            "transaction_expenses": params.get("transaction_expenses", 0),
        }
        if "seniority_order" in params:
            wf_params["seniority_order"] = params["seniority_order"]
        if "exit_proceeds_list" in params:
            wf_params["exit_proceeds_list"] = params["exit_proceeds_list"]
        else:
            wf_params["exit_proceeds"] = params.get("exit_proceeds")
        wf_res = _solve_waterfall(wf_params)
        return {
            "ok": True,
            "op": "cap_table_and_waterfall",
            "cap_table_result": cap_res,
            "waterfall_result": wf_res,
        }

    return {
        "ok": False,
        "error": (
            f"Unknown cap_table_and_waterfall op '{op}'; "
            "use cap_table, waterfall, or cap_table_and_waterfall"
        ),
    }


# ---------------------------------------------------------------------------
# Unified Dispatchers
# ---------------------------------------------------------------------------
def tool_legal_contract_and_quant_finance_oracle(mode: str, params: dict[str, Any]) -> dict[str, Any]:
    """Direct mode/params dispatcher matching the Lab's standalone oracle convention."""
    try:
        if not isinstance(params, dict):
            return {"ok": False, "error": "params must be a dictionary"}
        m = str(mode or "").lower().strip()
        if m == "deontic_contract_analyzer":
            return _to_json_safe(solve_deontic_contract_analyzer(params))
        if m == "fixed_income_and_amortization":
            return _to_json_safe(solve_fixed_income_and_amortization(params))
        if m == "derivatives_and_portfolio_risk":
            return _to_json_safe(solve_derivatives_and_portfolio_risk(params))
        if m == "cap_table_and_waterfall":
            return _to_json_safe(solve_cap_table_and_waterfall(params))
        return {
            "ok": False,
            "error": (
                f"Unknown legal_contract_and_quant_finance_oracle mode '{mode}'; expected one of: "
                "deontic_contract_analyzer, fixed_income_and_amortization, "
                "derivatives_and_portfolio_risk, cap_table_and_waterfall"
            ),
        }
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def run_legal_contract_and_quant_finance_oracle(args: dict[str, Any] | str) -> dict[str, Any]:
    """OpenAI tool-call dispatcher accepting {'mode': ..., 'params': ...} or JSON string."""
    try:
        if isinstance(args, str):
            parsed = json.loads(args)
            if not isinstance(parsed, dict):
                return {"ok": False, "error": "JSON arguments must decode to an object"}
            payload = parsed
        elif isinstance(args, dict):
            payload = args
        else:
            return {"ok": False, "error": "Arguments must be a dict or JSON string"}

        mode = str(payload.get("mode", "")).strip()
        if not mode:
            return {"ok": False, "error": "Missing required argument 'mode'"}

        if "params" in payload:
            raw_params = payload["params"]
            if isinstance(raw_params, str):
                raw_params = json.loads(raw_params)
            if not isinstance(raw_params, dict):
                return {"ok": False, "error": "'params' must be a JSON object"}
            params = raw_params
        else:
            params = {k: v for k, v in payload.items() if k != "mode"}

        return tool_legal_contract_and_quant_finance_oracle(mode, params)
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
