#!/usr/bin/env python3
"""Wave-76A — Tool #187: Legal Deontic Logic, Contract Obligations, Patent Claim
Graphs, Cap-Table Waterfall, Antitrust Merger & Privacy Compliance Machine-Checked
Witness Oracle (`legal_deontic_contract_patent_compliance_oracle.py`).

Pure Python 3.13 Stdlib ONLY (`math`, `fractions.Fraction`, `decimal`, `datetime`,
`hashlib`, `hmac`, `json`, `collections`, `itertools`, `re`, `argparse`, `copy`,
`pathlib`, `time`). ZERO `eval`, `exec`, `compile`, `shell=True`, `pickle.loads`,
`yaml.load`, or network I/O. Strict finite RFC-8259 JSON (`allow_nan=False`) on
EVERY return path, constant-time `hmac.compare_digest` SHA-256 receipts,
Owner-Sovereign `base_weight_mutation == 0.0`, and 0 DeepAudit findings.

Six Deep Deterministic Legal & Regulatory Engineering Subsystems with Independent
Machine-Checked Proof Certificates & Exact Residuals:
  1. `deontic_hohfeldian_normative_logic`:
     - Standard Deontic Logic (`O` obligation, `P` permission, `F` prohibition,
       `W` waiver/exception) + Hohfeldian 1st-order & 2nd-order jural squares
       (claim-right/duty, privilege/no-right, power/liability, immunity/disability).
     - Conditional fact activation, SDL K-axiom implication closure & mutex rules,
       normative conflict & deadlock detection (`O(a) ^ F(a)`, `O(a) ^ O(~a)`,
       `P(a) ^ F(a)`, Hohfeldian contradictions), defeasible priority resolution
       (`explicit_override`, `lex_superior`, `lex_specialis`, `lex_posterior`),
       exact Dung grounded semantics fixed-point derivation trace, and exact DPLL
       SAT realizability witness (or minimal unsatisfiable deadlock core).
  2. `contract_deadline_and_limitations_calendar`:
     - Exact ISO-8601 calendar calculus with statutory observed-holiday calendars
       (`US_FEDERAL`, `NYSE`, `UK_EW`, `EU_TARGET2`, `CUSTOM` + anonymous Gregorian
       Easter algorithm), FRCP Rule 6(a) / ISDA roll conventions, exact overlapping
       force-majeure / statutory tolling interval union (zero double-counting),
       multi-stage notice -> cure -> termination chain, and Statute of Limitations
       vs non-tolled Statute of Repose outer bar with day-by-day witness recount.
  3. `patent_claim_dag_and_prior_art`:
     - Patent claim dependency DAG validator (missing parents, Kahn/DFS cycle
       witness, 35 U.S.C. 112(e) multiple-dependent-on-MDC prohibition, 112(d)
       Markush narrowing monotonicity & exact Cartesian species count, automated
       antecedent-basis audit), exact USPTO MPEP 608.01(n) multiplicity DP &
       exact `Fraction` statutory fees (Large/Small/Micro), and prior-art
       35 U.S.C. 102 single-reference anticipation & 35 U.S.C. 103 exact Minimum
       Set Cover branch-and-bound witness (with strict minimality verification).
  4. `cap_table_waterfall_antidilution`:
     - 100% exact rational (`fractions.Fraction`) venture cap-table engine:
       Broad-Based / Narrow-Based Weighted-Average & Full-Ratchet anti-dilution,
       exact closed-form pre-money option-pool shuffle, multi-tier seniority
       liquidation waterfall (pari-passu tiers, participating vs non-participating,
       capped participation waterfilling, accrued dividends, in-the-money options),
       exact rational conversion Nash equilibrium, analytical breakpoint curve,
       exact `Fraction(0)` conservation residual, and exact Hamilton penny allocation.
  5. `antitrust_horizontal_merger_screen`:
     - Exact pre-/post-merger HHI & algebraic `Delta_HHI = 2 * sum_{a<b} (100*s_a)*(100*s_b)`,
       DOJ/FTC 2023 Merger Guidelines structural presumption (Criterion A:
       `HHI_post > 1800 & Delta_HHI > 100`, Criterion B: `s_merged > 30% & Delta_HHI > 100`),
       asymmetric Salop-Moresi GUPPI, Farrell-Shapiro Net UPP, exact coupled 2x2
       linear-demand Bertrand post-merger price rise (FOC residual < 1e-12),
       exact Werden (1996) CMCR zero-price-rise proof, and Cowling-Waterson
       Cournot Lerner-HHI margin equilibrium certificate.
  6. `privacy_gdpr_hipaa_soc2_graph`:
     - Typed data-flow obligation graph for GDPR / HIPAA / SOC2: Art. 6 lawful
       basis, Art. 9 special-category exceptions, Art. 28 DPA, Art. 44-49
       cross-border transfers + Schrems II TIA, transitive multi-hop onward
       transfer reachability & downstream retention-TTL creep detection, HIPAA
       BAA & Security Rule checks, SOC2 CC6/CC7 controls, and exact UTC breach
       notification SLA verifier (GDPR 72h Art. 33 / high-risk Art. 34, HIPAA
       60d individual & >=500 vs <500 year-end+60d HHS rules).

Standard Oracle & CLI Interface:
  - `TOOL_NAME = "legal_deontic_contract_patent_compliance_oracle"`
  - `TOOL_NUMBER = 187`, `WAVE_TAG = "Wave-76A"`
  - `dispatch_legal_deontic_contract_oracle(payload)`
  - `run_self_certification(out_path=...)` -> `audits/legal_deontic_contract_patent_compliance_cert.json`
  - `verify_oracle_response_certificate(response)` & `verify_certification_receipt(path)`
  - CLI (`--self-cert`, `--verify-receipt`, `--dispatch`, `--action`, `--params`, `--schema`, `--demo`)
"""
from __future__ import annotations

import argparse
from collections import defaultdict, deque
import copy
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from fractions import Fraction
import hashlib
import hmac
import itertools
import json
import math
from pathlib import Path
import re
import time
from typing import Any, Mapping, Sequence


# ---------------------------------------------------------------------------
# 1. Module Metadata, Contracts & Security Caps
# ---------------------------------------------------------------------------

TOOL_NAME = "legal_deontic_contract_patent_compliance_oracle"
MODULE_NAME = TOOL_NAME
ORACLE_NAME = TOOL_NAME
MODULE_VERSION = "1.0.0"
ORACLE_VERSION = MODULE_VERSION
WAVE_TAG = "Wave-76A"
TOOL_NUMBER = 187
SCHEMA_VERSION = "exocore.legal_deontic_contract_patent_compliance_oracle.v1"
RECEIPT_SCHEMA_VERSION = "exocore.legal_deontic_contract_patent_compliance_cert.v1"
WITNESS_VERIFIER_VERSION = "1.0.0"

LAB_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CERT_REL_PATH = Path("audits") / "legal_deontic_contract_patent_compliance_cert.json"
DEFAULT_SEED = 202676187

VALID_ACTIONS: tuple[str, ...] = (
    "deontic_hohfeldian_normative_logic",
    "contract_deadline_and_limitations_calendar",
    "patent_claim_dag_and_prior_art",
    "cap_table_waterfall_antidilution",
    "antitrust_horizontal_merger_screen",
    "privacy_gdpr_hipaa_soc2_graph",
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
    "pure_stdlib_only": True,
}

# Strict resource & input caps enforced BEFORE computation
MAX_JSON_ARG_BYTES = 262_144
MAX_INPUT_DEPTH = 16
MAX_INPUT_NODES = 12_000
MAX_STRING_LEN = 4_096
MAX_DEONTIC_RULES = 250
MAX_DEONTIC_ATOMS = 24
MAX_CALENDAR_DAYS_SPAN = 40_000
MAX_TOLLING_INTERVALS = 200
MAX_PATENT_CLAIMS = 250
MAX_PRIOR_ART_REFS = 40
MAX_CAP_TABLE_CLASSES = 40
MAX_CONVERTIBLE_CLASSES = 12
MAX_ANTITRUST_FIRMS = 200
MAX_PRIVACY_NODES = 200
MAX_PRIVACY_FLOWS = 500
MAX_BREACH_INCIDENTS = 100

_UNSET = object()


class LegalOracleError(ValueError):
    """Structured fail-closed validation or legal-domain computation error."""

    def __init__(self, message: str, *, code: str = "VALIDATION_ERROR") -> None:
        super().__init__(message)
        self.code = code


def owner_sovereign_contract() -> dict[str, Any]:
    return copy.deepcopy(OWNER_SOVEREIGN_CONTRACT)


def validate_owner_sovereign_contract(contract: Any) -> bool:
    if not isinstance(contract, Mapping):
        return False
    for k, v in OWNER_SOVEREIGN_CONTRACT.items():
        if contract.get(k) != v or type(contract.get(k)) is not type(v):
            return False
    return True


# ---------------------------------------------------------------------------
# 2. Strict JSON, SHA-256 Sealing, Exact Fraction & Input Validation Helpers
# ---------------------------------------------------------------------------


def _strict_dumps(obj: Any, *, indent: int | None = None) -> str:
    if indent is None:
        return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return json.dumps(obj, sort_keys=True, indent=indent, allow_nan=False)


def _canonical_sha256(obj: Any) -> str:
    return hashlib.sha256(_strict_dumps(obj).encode("utf-8")).hexdigest()


def _sanitize_for_strict_json(obj: Any) -> Any:
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, int):
        return int(obj)
    if isinstance(obj, float):
        fv = float(obj)
        if not math.isfinite(fv):
            raise LegalOracleError(
                f"Non-finite floating value ({fv!r}) rejected from output.",
                code="NON_FINITE_OUTPUT",
            )
        return 0.0 if fv == 0.0 else fv
    if isinstance(obj, Fraction):
        return f"{obj.numerator}/{obj.denominator}"
    if isinstance(obj, Decimal):
        if not obj.is_finite():
            raise LegalOracleError("Non-finite Decimal rejected.", code="NON_FINITE_OUTPUT")
        return str(obj)
    if isinstance(obj, str):
        return obj
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_for_strict_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_strict_json(x) for x in obj]
    raise LegalOracleError(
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
            raise LegalOracleError(
                f"Input payload exceeds maximum node count ({max_nodes}).",
                code="PAYLOAD_TOO_LARGE",
            )
        if depth > max_depth:
            raise LegalOracleError(
                f"Input payload exceeds maximum nesting depth ({max_depth}).",
                code="DEPTH_LIMIT_EXCEEDED",
            )
        if cur is None or isinstance(cur, bool):
            continue
        if isinstance(cur, int):
            if abs(cur) > (1 << 100):
                raise LegalOracleError(
                    "Integer input magnitude out of safe bounds.",
                    code="NUMERIC_OUT_OF_RANGE",
                )
            continue
        if isinstance(cur, float):
            if not math.isfinite(cur):
                raise LegalOracleError(
                    "Non-finite float (NaN/Inf) rejected.",
                    code="NON_FINITE_INPUT",
                )
            continue
        if isinstance(cur, str):
            if len(cur) > MAX_STRING_LEN:
                raise LegalOracleError(
                    f"String input exceeds maximum length ({MAX_STRING_LEN}).",
                    code="STRING_TOO_LONG",
                )
            continue
        if isinstance(cur, Mapping):
            for k, v in cur.items():
                if not isinstance(k, str):
                    raise LegalOracleError(
                        "Mapping keys must be strings.",
                        code="INVALID_KEY_TYPE",
                    )
                if len(k) > MAX_STRING_LEN:
                    raise LegalOracleError(
                        "Mapping key exceeds maximum length.",
                        code="STRING_TOO_LONG",
                    )
                stack.append((v, depth + 1))
            continue
        if isinstance(cur, (list, tuple)):
            for item in cur:
                stack.append((item, depth + 1))
            continue
        raise LegalOracleError(
            f"Unsupported input type: {type(cur).__name__}.",
            code="UNSUPPORTED_TYPE",
        )


def _decode_json_object_str(raw: str, name: str) -> dict[str, Any]:
    if len(raw.encode("utf-8")) > MAX_JSON_ARG_BYTES:
        raise LegalOracleError(
            f"JSON string '{name}' exceeds {MAX_JSON_ARG_BYTES} bytes.",
            code="PAYLOAD_TOO_LARGE",
        )
    def _reject_constant(token: str) -> Any:
        raise LegalOracleError(
            f"Non-finite JSON constant {token!r} rejected in '{name}'.",
            code="NON_FINITE_INPUT",
        )
    obj = json.loads(raw, parse_constant=_reject_constant)
    if not isinstance(obj, dict):
        raise LegalOracleError(
            f"JSON string '{name}' must decode to a JSON object.",
            code="INVALID_PAYLOAD",
        )
    return obj


def _assert_allowed_keys(d: Mapping[str, Any], allowed: frozenset[str], context: str) -> None:
    extra = sorted(set(d.keys()) - allowed)
    if extra:
        raise LegalOracleError(
            f"Unexpected parameter(s) for {context}: {extra}.",
            code="UNKNOWN_KEYS",
        )


def _assert_strict_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise LegalOracleError(f"Parameter '{name}' must be a boolean.", code="INVALID_TYPE")
    return val


def _assert_strict_int(
    val: Any,
    name: str,
    *,
    lo: int | None = None,
    hi: int | None = None,
) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise LegalOracleError(f"Parameter '{name}' must be an integer.", code="INVALID_TYPE")
    if lo is not None and val < lo:
        raise LegalOracleError(f"Parameter '{name}' must be >= {lo}, got {val}.", code="OUT_OF_RANGE")
    if hi is not None and val > hi:
        raise LegalOracleError(f"Parameter '{name}' must be <= {hi}, got {val}.", code="OUT_OF_RANGE")
    return int(val)


def _assert_strict_float(
    val: Any,
    name: str,
    *,
    lo: float | None = None,
    hi: float | None = None,
    strictly_gt: float | None = None,
    strictly_lt: float | None = None,
) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise LegalOracleError(f"Parameter '{name}' must be a finite number.", code="INVALID_TYPE")
    fv = float(val)
    if not math.isfinite(fv):
        raise LegalOracleError(f"Parameter '{name}' must be finite.", code="NON_FINITE_INPUT")
    if lo is not None and fv < lo:
        raise LegalOracleError(f"Parameter '{name}' must be >= {lo}, got {fv}.", code="OUT_OF_RANGE")
    if hi is not None and fv > hi:
        raise LegalOracleError(f"Parameter '{name}' must be <= {hi}, got {fv}.", code="OUT_OF_RANGE")
    if strictly_gt is not None and not (fv > strictly_gt):
        raise LegalOracleError(
            f"Parameter '{name}' must be > {strictly_gt}, got {fv}.",
            code="OUT_OF_RANGE",
        )
    if strictly_lt is not None and not (fv < strictly_lt):
        raise LegalOracleError(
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
    upper: bool = False,
) -> str:
    if not isinstance(val, str) or not val.strip():
        raise LegalOracleError(f"Parameter '{name}' must be a non-empty string.", code="INVALID_TYPE")
    s = val.strip()
    if lower:
        s = s.lower()
    elif upper:
        s = s.upper()
    if choices is not None and s not in choices:
        raise LegalOracleError(
            f"Parameter '{name}' must be one of {list(choices)}, got {s!r}.",
            code="INVALID_CHOICE",
        )
    return s


def _parse_fraction(
    val: Any,
    name: str,
    *,
    lo: Fraction | None = None,
    hi: Fraction | None = None,
    strictly_gt: Fraction | None = None,
    strictly_lt: Fraction | None = None,
) -> Fraction:
    """Parse exact rational from int, finite float (via decimal str), or rational/decimal string."""
    if isinstance(val, bool):
        raise LegalOracleError(f"Parameter '{name}' must be a rational number, not bool.", code="INVALID_TYPE")
    if isinstance(val, Fraction):
        f = val
    elif isinstance(val, int):
        f = Fraction(val, 1)
    elif isinstance(val, float):
        if not math.isfinite(val):
            raise LegalOracleError(f"Parameter '{name}' must be finite.", code="NON_FINITE_INPUT")
        f = Fraction(str(val))
    elif isinstance(val, str):
        s = val.strip()
        if not s:
            raise LegalOracleError(f"Parameter '{name}' cannot be an empty string.", code="INVALID_TYPE")
        try:
            if "/" in s:
                parts = s.split("/")
                if len(parts) != 2:
                    raise ValueError("Invalid rational slash syntax")
                f = Fraction(int(parts[0].strip()), int(parts[1].strip()))
            else:
                dec = Decimal(s)
                if not dec.is_finite():
                    raise LegalOracleError(f"Parameter '{name}' must be finite.", code="NON_FINITE_INPUT")
                f = Fraction(dec)
        except (ValueError, ZeroDivisionError, InvalidOperation) as exc:
            raise LegalOracleError(
                f"Parameter '{name}' is not a valid exact rational ({val!r}): {exc}.",
                code="INVALID_RATIONAL",
            ) from exc
    else:
        raise LegalOracleError(
            f"Parameter '{name}' must be int, float, or exact rational string, got {type(val).__name__}.",
            code="INVALID_TYPE",
        )
    if lo is not None and f < lo:
        raise LegalOracleError(f"Parameter '{name}' must be >= {lo}, got {f}.", code="OUT_OF_RANGE")
    if hi is not None and f > hi:
        raise LegalOracleError(f"Parameter '{name}' must be <= {hi}, got {f}.", code="OUT_OF_RANGE")
    if strictly_gt is not None and not (f > strictly_gt):
        raise LegalOracleError(f"Parameter '{name}' must be > {strictly_gt}, got {f}.", code="OUT_OF_RANGE")
    if strictly_lt is not None and not (f < strictly_lt):
        raise LegalOracleError(f"Parameter '{name}' must be < {strictly_lt}, got {f}.", code="OUT_OF_RANGE")
    return f


def _frac_str(f: Fraction) -> str:
    return f"{f.numerator}/{f.denominator}"


def _frac_to_decimal_str(f: Fraction, places: int = 6) -> str:
    q = Decimal(10) ** (-places)
    val = (Decimal(f.numerator) / Decimal(f.denominator)).quantize(q, rounding=ROUND_HALF_UP)
    return format(val, "f")


def _frac_summary(f: Fraction, places: int = 6) -> dict[str, Any]:
    return {
        "exact": _frac_str(f),
        "decimal": _frac_to_decimal_str(f, places=places),
        "float": float(f),
    }


def _hamilton_penny_allocation(
    exact_dollars: Mapping[str, Fraction],
    total_dollars: Fraction,
) -> tuple[dict[str, int], int]:
    """Exact Largest-Remainder (Hamilton) integer-cent allocation conserving exact total cents."""
    total_cents_frac = total_dollars * 100
    total_cents = int((Decimal(total_cents_frac.numerator) / Decimal(total_cents_frac.denominator)).quantize(
        Decimal("1"), rounding=ROUND_HALF_UP
    ))
    floors: dict[str, int] = {}
    remainders: list[tuple[Fraction, str]] = []
    for k in sorted(exact_dollars.keys()):
        c_frac = exact_dollars[k] * 100
        fl = math.floor(c_frac)
        floors[k] = fl
        remainders.append((c_frac - fl, k))
    shortfall = total_cents - sum(floors.values())
    # Sort descending by remainder, then deterministically ascending by class name
    remainders.sort(key=lambda item: (-item[0], item[1]))
    allocated = dict(floors)
    if shortfall > 0:
        for i in range(shortfall):
            _, k = remainders[i % len(remainders)]
            allocated[k] += 1
    elif shortfall < 0:
        remainders_rev = sorted(remainders, key=lambda item: (item[0], item[1]))
        for i in range(-shortfall):
            _, k = remainders_rev[i % len(remainders_rev)]
            allocated[k] -= 1
    return allocated, total_cents


def _parse_iso_date(val: Any, name: str) -> date:
    s = _assert_strict_str(val, name)
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", s):
        raise LegalOracleError(
            f"Parameter '{name}' must be ISO-8601 YYYY-MM-DD, got {s!r}.",
            code="INVALID_DATE",
        )
    try:
        return date.fromisoformat(s)
    except ValueError as exc:
        raise LegalOracleError(
            f"Parameter '{name}' is not a valid calendar date ({s!r}): {exc}.",
            code="INVALID_DATE",
        ) from exc


def _parse_iso_datetime_utc(val: Any, name: str) -> datetime:
    s = _assert_strict_str(val, name)
    s_norm = s[:-1] + "+00:00" if s.endswith("Z") else s
    try:
        dt = datetime.fromisoformat(s_norm)
    except ValueError as exc:
        raise LegalOracleError(
            f"Parameter '{name}' is not a valid ISO-8601 timestamp ({s!r}): {exc}.",
            code="INVALID_DATETIME",
        ) from exc
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    else:
        dt = dt.astimezone(timezone.utc)
    return dt


def _validate_safe_out_path(raw: Any) -> Path | None:
    if raw is None:
        return None
    if not isinstance(raw, str) or not raw.strip():
        raise LegalOracleError("Parameter 'out_path' must be a non-empty string.", code="INVALID_OUT_PATH")
    if "\x00" in raw:
        raise LegalOracleError("Invalid NUL byte in out_path.", code="INVALID_OUT_PATH")
    p = Path(raw.strip())
    if ".." in p.parts:
        raise LegalOracleError("Path traversal ('..') rejected in out_path.", code="INVALID_OUT_PATH")
    if not p.is_absolute():
        p = LAB_ROOT / p
    resolved = p.resolve()
    try:
        resolved.relative_to(LAB_ROOT.resolve())
    except ValueError as exc:
        raise LegalOracleError(
            "Parameter 'out_path' must stay inside the lab workspace directory.",
            code="OUT_PATH_OUTSIDE_WORKSPACE",
        ) from exc
    if resolved.suffix.lower() != ".json":
        raise LegalOracleError("Parameter 'out_path' must end with .json.", code="INVALID_OUT_PATH")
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
        "base_weight_mutation": 0.0,
        "error": str(message),
        "error_code": str(code),
        "owner_sovereign": owner_sovereign_contract(),
    }
    resp["sha256"] = _canonical_sha256(resp)
    return resp


def _seal_verified_response(
    action: str,
    normalized_inputs: dict[str, Any],
    result: dict[str, Any],
    checks: dict[str, bool],
    residuals: dict[str, Any],
) -> dict[str, Any]:
    clean_inputs = _sanitize_for_strict_json(normalized_inputs)
    clean_result = _sanitize_for_strict_json(result)
    clean_checks = {str(k): bool(v) for k, v in checks.items()}
    clean_residuals = _sanitize_for_strict_json(residuals)
    all_ok = bool(clean_checks) and all(clean_checks.values())
    inputs_sha = _canonical_sha256(clean_inputs)
    result_sha = _canonical_sha256(clean_result)
    seal_body = {
        "action": action,
        "verifier_version": WITNESS_VERIFIER_VERSION,
        "inputs_sha256": inputs_sha,
        "result_sha256": result_sha,
        "checks": clean_checks,
        "residuals": clean_residuals,
        "all_checks_passed": all_ok,
    }
    cert_sha = _canonical_sha256(seal_body)
    certificate = dict(seal_body)
    certificate["sha256"] = cert_sha
    return {
        "ok": all_ok,
        "certificate_verified": all_ok,
        "verified": all_ok,
        "action": action,
        "schema_version": SCHEMA_VERSION,
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "wave": WAVE_TAG,
        "base_weight_mutation": 0.0,
        "owner_sovereign": owner_sovereign_contract(),
        "inputs": clean_inputs,
        "result": clean_result,
        "certificate": certificate,
        "witness": copy.deepcopy(certificate),
        "sha256": cert_sha,
    }


# ---------------------------------------------------------------------------
# 3. Engine 1: Deontic & Hohfeldian Normative Logic Solver
# ---------------------------------------------------------------------------

_DEONTIC_MODALITIES = ("O", "F", "P", "W")
_HOHFELD_FIRST_ORDER = ("duty", "prohibition", "privilege", "claim_right", "no_right")
_HOHFELD_SECOND_ORDER = ("power", "liability", "immunity", "disability")
_ALL_MODALITIES = _DEONTIC_MODALITIES + _HOHFELD_FIRST_ORDER + _HOHFELD_SECOND_ORDER
_PRECEDENCE_CRITERIA = ("explicit_override", "lex_superior", "lex_specialis", "lex_posterior")


def _canonicalize_atom(raw: str) -> tuple[str, bool]:
    """Normalize an action/fact literal into (base_atom, negated) with double-negation elimination."""
    s = _assert_strict_str(raw, "atom")
    neg = False
    while True:
        low = s.lower()
        if low.startswith("not:"):
            neg = not neg
            s = s[4:].strip()
        elif s.startswith("¬") or s.startswith("~") or s.startswith("!"):
            neg = not neg
            s = s[1:].strip()
        else:
            break
    if not s:
        raise LegalOracleError(f"Empty base atom after stripping negation from {raw!r}.", code="INVALID_ATOM")
    base = re.sub(r"\s+", "_", s.lower())
    return base, neg


def _format_atom(base: str, neg: bool) -> str:
    return f"not:{base}" if neg else base


def _default_deontic_payload() -> dict[str, Any]:
    return {
        "facts": {
            "contract_active": True,
            "data_breach_detected": True,
            "regulatory_subpoena": True,
            "enterprise_tier": True,
        },
        "precedence_order": ["explicit_override", "lex_superior", "lex_specialis", "lex_posterior"],
        "implications": [
            {"if_action": "notify_regulator", "implies_action": "preserve_audit_logs"}
        ],
        "mutex_actions": [],
        "rules": [
            {
                "rule_id": "R_NDA_GENERAL",
                "modality": "F",
                "action": "disclose_client_records",
                "actor": "vendor",
                "counterparty": "client",
                "conditions": ["contract_active"],
                "authority_rank": 40,
                "enacted_date": "2024-01-15",
                "source": "Master NDA Section 4.1",
            },
            {
                "rule_id": "R_STATUTE_SUBPOENA",
                "modality": "O",
                "action": "disclose_client_records",
                "actor": "vendor",
                "counterparty": "regulator",
                "conditions": ["contract_active", "regulatory_subpoena"],
                "authority_rank": 80,
                "enacted_date": "2023-06-01",
                "source": "Statutory Compulsion Order",
            },
            {
                "rule_id": "R_BREACH_NOTIFY",
                "modality": "O",
                "action": "notify_regulator",
                "actor": "vendor",
                "counterparty": "regulator",
                "conditions": ["data_breach_detected"],
                "authority_rank": 80,
                "enacted_date": "2024-05-01",
                "source": "Breach Notification Statute",
            },
            {
                "rule_id": "R_SOW_AUDIT_WAIVER_PERM",
                "modality": "P",
                "action": "archive_telemetry",
                "actor": "vendor",
                "counterparty": "client",
                "conditions": ["contract_active", "enterprise_tier"],
                "authority_rank": 40,
                "enacted_date": "2025-02-01",
                "source": "Enterprise Addendum",
            },
            {
                "rule_id": "R_POWER_TERMINATE",
                "modality": "power",
                "action": "terminate_for_cause",
                "actor": "client",
                "counterparty": "vendor",
                "conditions": ["contract_active", "data_breach_detected"],
                "authority_rank": 40,
                "enacted_date": "2024-01-15",
                "source": "MSA Section 9.2",
            },
        ],
    }


def _compile_deontic_rule(raw_rule: Mapping[str, Any], idx: int) -> dict[str, Any]:
    allowed = frozenset({
        "rule_id", "modality", "action", "actor", "counterparty", "conditions",
        "authority_rank", "specificity", "enacted_date", "overrides_rules",
        "waives_modality", "source", "strict",
    })
    _assert_allowed_keys(raw_rule, allowed, f"rules[{idx}]")
    rule_id = _assert_strict_str(raw_rule.get("rule_id"), f"rules[{idx}].rule_id")
    raw_mod = _assert_strict_str(raw_rule.get("modality"), f"rules[{idx}].modality")
    mod_norm = raw_mod.upper() if raw_mod.upper() in _DEONTIC_MODALITIES else raw_mod.lower()
    if mod_norm not in _ALL_MODALITIES:
        raise LegalOracleError(
            f"Unsupported modality {raw_mod!r} in rule {rule_id!r}. Allowed: {list(_ALL_MODALITIES)}.",
            code="INVALID_MODALITY",
        )
    base_act, act_neg = _canonicalize_atom(_assert_strict_str(raw_rule.get("action"), f"rules[{idx}].action"))
    actor = _assert_strict_str(raw_rule.get("actor", "party_a"), f"rules[{idx}].actor", lower=True)
    counterparty = _assert_strict_str(
        raw_rule.get("counterparty", "party_b"), f"rules[{idx}].counterparty", lower=True
    )

    raw_conds = raw_rule.get("conditions", [])
    if not isinstance(raw_conds, list):
        raise LegalOracleError(f"rules[{idx}].conditions must be a list.", code="INVALID_TYPE")
    conds_norm: list[str] = []
    conds_parsed: list[tuple[str, bool]] = []
    for c_i, c in enumerate(raw_conds):
        cb, cn = _canonicalize_atom(_assert_strict_str(c, f"rules[{idx}].conditions[{c_i}]"))
        conds_norm.append(_format_atom(cb, cn))
        conds_parsed.append((cb, cn))
    conds_norm = sorted(set(conds_norm))

    authority_rank = _assert_strict_int(
        raw_rule.get("authority_rank", 50), f"rules[{idx}].authority_rank", lo=0, hi=1000
    )
    enacted_date_str = _parse_iso_date(
        raw_rule.get("enacted_date", "2024-01-01"), f"rules[{idx}].enacted_date"
    ).isoformat()
    strict_flag = _assert_strict_bool(raw_rule.get("strict", False), f"rules[{idx}].strict")
    spec_override = raw_rule.get("specificity", None)
    if spec_override is not None:
        specificity = _assert_strict_int(spec_override, f"rules[{idx}].specificity", lo=0, hi=1000)
    else:
        specificity = len(conds_norm)

    raw_overrides = raw_rule.get("overrides_rules", [])
    if not isinstance(raw_overrides, list):
        raise LegalOracleError(f"rules[{idx}].overrides_rules must be a list.", code="INVALID_TYPE")
    overrides = sorted({_assert_strict_str(o, f"rules[{idx}].overrides_rules[{oi}]") for oi, o in enumerate(raw_overrides)})

    waives_mod = _assert_strict_str(
        raw_rule.get("waives_modality", "any"),
        f"rules[{idx}].waives_modality",
        choices=("O", "F", "any", "o", "f"),
    )
    waives_mod = "any" if waives_mod.lower() == "any" else waives_mod.upper()
    source = str(raw_rule.get("source", "")) if raw_rule.get("source") is not None else ""

    # Project Hohfeldian 1st-order relations to canonical deontic polarity + Hohfeldian jural square
    order = 2 if mod_norm in _HOHFELD_SECOND_ORDER else 1
    deontic_actor = actor
    deontic_counterparty = counterparty
    deontic_polarity: str | None = None  # required_true, required_false, permitted_true, permitted_false, waiver
    hohfeld_relation: dict[str, Any] = {}

    if order == 1:
        if mod_norm in ("O", "duty"):
            deontic_polarity = "required_false" if act_neg else "required_true"
            hohfeld_relation = {
                "order": 1,
                "relation": "duty",
                "holder": actor,
                "counterparty": counterparty,
                "act": _format_atom(base_act, act_neg),
                "correlative": {"relation": "claim_right", "holder": counterparty, "counterparty": actor, "act": _format_atom(base_act, act_neg)},
                "opposite": {"relation": "privilege", "holder": actor, "counterparty": counterparty, "act": _format_atom(base_act, not act_neg)},
            }
        elif mod_norm in ("F", "prohibition"):
            deontic_polarity = "required_true" if act_neg else "required_false"
            hohfeld_relation = {
                "order": 1,
                "relation": "duty",
                "holder": actor,
                "counterparty": counterparty,
                "act": _format_atom(base_act, not act_neg),
                "correlative": {"relation": "claim_right", "holder": counterparty, "counterparty": actor, "act": _format_atom(base_act, not act_neg)},
                "opposite": {"relation": "privilege", "holder": actor, "counterparty": counterparty, "act": _format_atom(base_act, act_neg)},
            }
        elif mod_norm in ("P", "privilege"):
            deontic_polarity = "permitted_false" if act_neg else "permitted_true"
            hohfeld_relation = {
                "order": 1,
                "relation": "privilege",
                "holder": actor,
                "counterparty": counterparty,
                "act": _format_atom(base_act, act_neg),
                "correlative": {"relation": "no_right", "holder": counterparty, "counterparty": actor, "act": _format_atom(base_act, not act_neg)},
                "opposite": {"relation": "duty", "holder": actor, "counterparty": counterparty, "act": _format_atom(base_act, not act_neg)},
            }
        elif mod_norm == "claim_right":
            # X has claim_right against Y for act a  <=>  Y has duty O(Y, a) toward X
            deontic_actor = counterparty
            deontic_counterparty = actor
            deontic_polarity = "required_false" if act_neg else "required_true"
            hohfeld_relation = {
                "order": 1,
                "relation": "claim_right",
                "holder": actor,
                "counterparty": counterparty,
                "act": _format_atom(base_act, act_neg),
                "correlative": {"relation": "duty", "holder": counterparty, "counterparty": actor, "act": _format_atom(base_act, act_neg)},
                "opposite": {"relation": "no_right", "holder": actor, "counterparty": counterparty, "act": _format_atom(base_act, act_neg)},
            }
        elif mod_norm == "no_right":
            # X has no_right against Y for act a  <=>  Y has privilege P(Y, ~a) toward X
            deontic_actor = counterparty
            deontic_counterparty = actor
            deontic_polarity = "permitted_true" if act_neg else "permitted_false"
            hohfeld_relation = {
                "order": 1,
                "relation": "no_right",
                "holder": actor,
                "counterparty": counterparty,
                "act": _format_atom(base_act, act_neg),
                "correlative": {"relation": "privilege", "holder": counterparty, "counterparty": actor, "act": _format_atom(base_act, not act_neg)},
                "opposite": {"relation": "claim_right", "holder": actor, "counterparty": counterparty, "act": _format_atom(base_act, act_neg)},
            }
        elif mod_norm == "W":
            deontic_polarity = "waiver"
            hohfeld_relation = {
                "order": 1,
                "relation": "waiver",
                "holder": actor,
                "counterparty": counterparty,
                "act": _format_atom(base_act, act_neg),
                "waives_modality": waives_mod,
            }
    else:
        # Hohfeldian 2nd-order jural relations (power/liability vs disability/immunity)
        if mod_norm == "power":
            deontic_polarity = "power_active"
            hohfeld_relation = {
                "order": 2,
                "relation": "power",
                "holder": actor,
                "counterparty": counterparty,
                "act": _format_atom(base_act, act_neg),
                "correlative": {"relation": "liability", "holder": counterparty, "counterparty": actor, "act": _format_atom(base_act, act_neg)},
                "opposite": {"relation": "disability", "holder": actor, "counterparty": counterparty, "act": _format_atom(base_act, act_neg)},
            }
        elif mod_norm == "liability":
            # X has liability to Y  <=>  Y has power over X
            deontic_actor = counterparty
            deontic_counterparty = actor
            deontic_polarity = "power_active"
            hohfeld_relation = {
                "order": 2,
                "relation": "liability",
                "holder": actor,
                "counterparty": counterparty,
                "act": _format_atom(base_act, act_neg),
                "correlative": {"relation": "power", "holder": counterparty, "counterparty": actor, "act": _format_atom(base_act, act_neg)},
                "opposite": {"relation": "immunity", "holder": actor, "counterparty": counterparty, "act": _format_atom(base_act, act_neg)},
            }
        elif mod_norm == "disability":
            deontic_polarity = "power_barred"
            hohfeld_relation = {
                "order": 2,
                "relation": "disability",
                "holder": actor,
                "counterparty": counterparty,
                "act": _format_atom(base_act, act_neg),
                "correlative": {"relation": "immunity", "holder": counterparty, "counterparty": actor, "act": _format_atom(base_act, act_neg)},
                "opposite": {"relation": "power", "holder": actor, "counterparty": counterparty, "act": _format_atom(base_act, act_neg)},
            }
        elif mod_norm == "immunity":
            # X has immunity against Y  <=>  Y has disability over X
            deontic_actor = counterparty
            deontic_counterparty = actor
            deontic_polarity = "power_barred"
            hohfeld_relation = {
                "order": 2,
                "relation": "immunity",
                "holder": actor,
                "counterparty": counterparty,
                "act": _format_atom(base_act, act_neg),
                "correlative": {"relation": "disability", "holder": counterparty, "counterparty": actor, "act": _format_atom(base_act, act_neg)},
                "opposite": {"relation": "liability", "holder": actor, "counterparty": counterparty, "act": _format_atom(base_act, act_neg)},
            }

    return {
        "rule_id": rule_id,
        "modality": mod_norm,
        "base_action": base_act,
        "action_negated": act_neg,
        "action": _format_atom(base_act, act_neg),
        "actor": actor,
        "counterparty": counterparty,
        "deontic_actor": deontic_actor,
        "deontic_counterparty": deontic_counterparty,
        "deontic_polarity": deontic_polarity,
        "order": order,
        "conditions": conds_norm,
        "conditions_parsed": conds_parsed,
        "authority_rank": authority_rank,
        "specificity": specificity,
        "enacted_date": enacted_date_str,
        "overrides_rules": overrides,
        "waives_modality": waives_mod,
        "strict": strict_flag,
        "source": source,
        "derived_from": None,
        "hohfeld_relation": hohfeld_relation,
    }


def _deontic_pair_conflict_type(r1: dict[str, Any], r2: dict[str, Any]) -> str | None:
    """Return canonical conflict kind between two triggered rules, or None if compatible."""
    if r1["rule_id"] == r2["rule_id"]:
        return None
    if r2["rule_id"] in r1["overrides_rules"] or r1["rule_id"] in r2["overrides_rules"]:
        return "explicit_override_clash"
    if r1["order"] != r2["order"]:
        return None
    if r1["deontic_actor"] != r2["deontic_actor"] or r1["base_action"] != r2["base_action"]:
        return None
    p1 = r1["deontic_polarity"]
    p2 = r2["deontic_polarity"]
    if r1["order"] == 2:
        if r1["deontic_counterparty"] == r2["deontic_counterparty"] and {p1, p2} == {"power_active", "power_barred"}:
            return "hohfeld_power_immunity_conflict"
        return None

    # 1st-order deontic conflicts
    if {p1, p2} == {"required_true", "required_false"}:
        # Distinguish O(a) ^ F(a) vs O(a) ^ O(~a)
        mods = {r1["modality"], r2["modality"]}
        if "F" in mods or "prohibition" in mods:
            return "obligation_prohibition_deadlock"
        return "contradictory_obligation_deadlock"
    if {p1, p2} == {"required_false", "permitted_true"}:
        return "permission_prohibition_conflict"
    if {p1, p2} == {"required_true", "permitted_false"}:
        return "obligation_abstention_permission_conflict"
    if p1 == "waiver" and p2 in ("required_true", "required_false"):
        wm = r1["waives_modality"]
        if wm == "any" or (wm == "O" and p2 == "required_true") or (wm == "F" and p2 == "required_false"):
            return "waiver_exception_clash"
    if p2 == "waiver" and p1 in ("required_true", "required_false"):
        wm = r2["waives_modality"]
        if wm == "any" or (wm == "O" and p1 == "required_true") or (wm == "F" and p1 == "required_false"):
            return "waiver_exception_clash"
    return None


def _compare_defeasible_priority(
    r1: dict[str, Any],
    r2: dict[str, Any],
    precedence_order: Sequence[str],
) -> tuple[int, str, dict[str, Any]]:
    """Compare r1 vs r2 under precedence_order.

    Returns:
      (+1, criterion, witness) if r1 strictly defeats r2
      (-1, criterion, witness) if r2 strictly defeats r1
      (0, "tie", witness) if neither defeats the other (unresolved symmetrical deadlock).
    """
    # Strict rules beat non-strict defeasible rules unless explicitly overridden
    for crit in precedence_order:
        if crit == "explicit_override":
            r1_ov = r2["rule_id"] in r1["overrides_rules"]
            r2_ov = r1["rule_id"] in r2["overrides_rules"]
            if r1_ov and not r2_ov:
                return 1, "explicit_override", {"winner_overrides": r2["rule_id"]}
            if r2_ov and not r1_ov:
                return -1, "explicit_override", {"winner_overrides": r1["rule_id"]}
        elif crit == "lex_superior":
            if r1["strict"] != r2["strict"]:
                w = 1 if r1["strict"] else -1
                return w, "lex_superior_strict", {"r1_strict": r1["strict"], "r2_strict": r2["strict"]}
            if r1["authority_rank"] != r2["authority_rank"]:
                w = 1 if r1["authority_rank"] > r2["authority_rank"] else -1
                return w, "lex_superior", {"r1_rank": r1["authority_rank"], "r2_rank": r2["authority_rank"]}
        elif crit == "lex_specialis":
            c1 = set(r1["conditions"])
            c2 = set(r2["conditions"])
            if c1 > c2:
                return 1, "lex_specialis_subset", {"r1_conditions": sorted(c1), "r2_conditions": sorted(c2)}
            if c2 > c1:
                return -1, "lex_specialis_subset", {"r1_conditions": sorted(c1), "r2_conditions": sorted(c2)}
            if r1["specificity"] != r2["specificity"]:
                w = 1 if r1["specificity"] > r2["specificity"] else -1
                return w, "lex_specialis", {"r1_specificity": r1["specificity"], "r2_specificity": r2["specificity"]}
        elif crit == "lex_posterior":
            if r1["enacted_date"] != r2["enacted_date"]:
                w = 1 if r1["enacted_date"] > r2["enacted_date"] else -1
                return w, "lex_posterior", {"r1_date": r1["enacted_date"], "r2_date": r2["enacted_date"]}
    return 0, "unresolved_tie", {
        "r1_rank": r1["authority_rank"],
        "r2_rank": r2["authority_rank"],
        "r1_specificity": r1["specificity"],
        "r2_specificity": r2["specificity"],
        "r1_date": r1["enacted_date"],
        "r2_date": r2["enacted_date"],
    }


def _compute_dung_grounded_extension(
    node_ids: Sequence[str],
    attacks: Sequence[tuple[str, str]],
) -> tuple[dict[str, str], list[dict[str, Any]]]:
    """Exact fixed-point Dung Grounded Semantics labeling (IN / OUT / UNDECIDED)."""
    attackers_of: dict[str, set[str]] = {nid: set() for nid in node_ids}
    for src, dst in attacks:
        if src in attackers_of and dst in attackers_of:
            attackers_of[dst].add(src)

    label: dict[str, str] = {}
    trace: list[dict[str, Any]] = []
    iteration = 0
    while True:
        iteration += 1
        newly_in: list[str] = []
        newly_out: list[str] = []
        for nid in sorted(node_ids):
            if nid in label:
                continue
            atts = attackers_of[nid]
            if any(label.get(a) == "IN" for a in atts):
                newly_out.append(nid)
            elif all(label.get(a) == "OUT" for a in atts):
                newly_in.append(nid)
        if not newly_in and not newly_out:
            break
        for nid in newly_in:
            label[nid] = "IN"
        for nid in newly_out:
            label[nid] = "OUT"
        trace.append({
            "iteration": iteration,
            "labeled_in": newly_in,
            "labeled_out": newly_out,
        })

    undecided = sorted(nid for nid in node_ids if nid not in label)
    for nid in undecided:
        label[nid] = "UNDECIDED"
    if undecided:
        trace.append({"iteration": iteration, "labeled_undecided": undecided})
    return label, trace


def _dpll_solve_sat(
    variables: Sequence[str],
    clauses: Sequence[tuple[tuple[str, bool], ...]],
) -> dict[str, bool] | None:
    """Exact deterministic DPLL SAT solver returning a satisfying truth assignment or None."""
    var_list = sorted(set(variables))

    def _simplify(
        cl_list: list[tuple[tuple[str, bool], ...]],
        assign: dict[str, bool],
    ) -> tuple[list[tuple[tuple[str, bool], ...]], dict[str, bool]] | None:
        cur_assign = dict(assign)
        cur_clauses = list(cl_list)
        while True:
            next_clauses: list[tuple[tuple[str, bool], ...]] = []
            unit_lit: tuple[str, bool] | None = None
            for cl in cur_clauses:
                satisfied = False
                rem: list[tuple[str, bool]] = []
                for v, val in cl:
                    if v in cur_assign:
                        if cur_assign[v] == val:
                            satisfied = True
                            break
                    else:
                        rem.append((v, val))
                if satisfied:
                    continue
                if not rem:
                    return None
                if len(rem) == 1 and unit_lit is None:
                    unit_lit = rem[0]
                next_clauses.append(tuple(rem))
            if unit_lit is None:
                return next_clauses, cur_assign
            u_var, u_val = unit_lit
            if u_var in cur_assign and cur_assign[u_var] != u_val:
                return None
            cur_assign[u_var] = u_val
            cur_clauses = next_clauses

    def _search(
        cl_list: list[tuple[tuple[str, bool], ...]],
        assign: dict[str, bool],
    ) -> dict[str, bool] | None:
        simp = _simplify(cl_list, assign)
        if simp is None:
            return None
        rem_clauses, cur_assign = simp
        if not rem_clauses:
            for v in var_list:
                cur_assign.setdefault(v, False)
            return cur_assign
        branch_var = next((v for v in var_list if v not in cur_assign), None)
        if branch_var is None:
            return None
        for trial in (True, False):
            trial_assign = dict(cur_assign)
            trial_assign[branch_var] = trial
            ans = _search(rem_clauses, trial_assign)
            if ans is not None:
                return ans
        return None

    return _search(list(clauses), {})


def _find_minimal_unsat_core(
    variables: Sequence[str],
    labeled_clauses: Sequence[tuple[str, tuple[tuple[str, bool], ...]]],
) -> list[str]:
    """Deterministic deletion-based minimal unsatisfiable core (MUC) extractor."""
    core = list(labeled_clauses)
    idx = 0
    while idx < len(core):
        trial = core[:idx] + core[idx + 1 :]
        if _dpll_solve_sat(variables, [c for _, c in trial]) is None:
            core = trial
        else:
            idx += 1
    return sorted({lbl for lbl, _ in core})


def solve_deontic_hohfeldian_normative_logic(params: Mapping[str, Any]) -> dict[str, Any]:
    """Engine 1: Deontic & Hohfeldian Normative Logic Solver with Defeasible Priority & SAT Witness."""
    allowed = frozenset({"facts", "rules", "precedence_order", "implications", "mutex_actions"})
    _assert_allowed_keys(params, allowed, "deontic_hohfeldian_normative_logic")
    base = _default_deontic_payload()
    raw_facts = params.get("facts", base["facts"])
    raw_rules = params.get("rules", base["rules"])
    raw_prec = params.get("precedence_order", base["precedence_order"])
    raw_impls = params.get("implications", base["implications"])
    raw_mutex = params.get("mutex_actions", base["mutex_actions"])

    # Normalize facts (dict[str, bool] or list[str])
    facts: dict[str, bool] = {}
    if isinstance(raw_facts, Mapping):
        for k, v in raw_facts.items():
            fb, fn = _canonicalize_atom(_assert_strict_str(k, "facts.key"))
            bv = _assert_strict_bool(v, f"facts[{k}]")
            facts[fb] = (not bv) if fn else bv
    elif isinstance(raw_facts, list):
        for fi, item in enumerate(raw_facts):
            fb, fn = _canonicalize_atom(_assert_strict_str(item, f"facts[{fi}]"))
            facts[fb] = not fn
    else:
        raise LegalOracleError("Parameter 'facts' must be a dict of booleans or list of fact strings.", code="INVALID_TYPE")

    if not isinstance(raw_prec, list) or not raw_prec:
        raise LegalOracleError("Parameter 'precedence_order' must be a non-empty list.", code="INVALID_TYPE")
    precedence_order: list[str] = []
    for pi, p in enumerate(raw_prec):
        ps = _assert_strict_str(p, f"precedence_order[{pi}]", choices=_PRECEDENCE_CRITERIA, lower=True)
        if ps not in precedence_order:
            precedence_order.append(ps)

    if not isinstance(raw_rules, list) or not raw_rules or len(raw_rules) > MAX_DEONTIC_RULES:
        raise LegalOracleError(
            f"Parameter 'rules' must be a non-empty list of at most {MAX_DEONTIC_RULES} rules.",
            code="INVALID_RULES",
        )
    compiled_rules: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for idx, r in enumerate(raw_rules):
        if not isinstance(r, Mapping):
            raise LegalOracleError(f"rules[{idx}] must be an object.", code="INVALID_TYPE")
        cr = _compile_deontic_rule(r, idx)
        if cr["rule_id"] in seen_ids:
            raise LegalOracleError(f"Duplicate rule_id {cr['rule_id']!r}.", code="DUPLICATE_RULE_ID")
        seen_ids.add(cr["rule_id"])
        compiled_rules.append(cr)

    # Parse implications & mutexes
    if not isinstance(raw_impls, list):
        raise LegalOracleError("Parameter 'implications' must be a list.", code="INVALID_TYPE")
    implications: list[dict[str, Any]] = []
    for ii, imp in enumerate(raw_impls):
        if not isinstance(imp, Mapping):
            raise LegalOracleError(f"implications[{ii}] must be an object.", code="INVALID_TYPE")
        _assert_allowed_keys(imp, frozenset({"if_action", "implies_action", "actor"}), f"implications[{ii}]")
        ab, an = _canonicalize_atom(_assert_strict_str(imp.get("if_action"), f"implications[{ii}].if_action"))
        bb, bn = _canonicalize_atom(_assert_strict_str(imp.get("implies_action"), f"implications[{ii}].implies_action"))
        imp_actor = _assert_strict_str(imp["actor"], f"implications[{ii}].actor", lower=True) if "actor" in imp and imp["actor"] is not None else "*"
        implications.append({
            "if_base": ab, "if_neg": an, "if_action": _format_atom(ab, an),
            "implies_base": bb, "implies_neg": bn, "implies_action": _format_atom(bb, bn),
            "actor": imp_actor,
        })

    if not isinstance(raw_mutex, list):
        raise LegalOracleError("Parameter 'mutex_actions' must be a list of action pairs.", code="INVALID_TYPE")
    mutex_pairs: list[dict[str, Any]] = []
    for mi, pair in enumerate(raw_mutex):
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise LegalOracleError(f"mutex_actions[{mi}] must be a 2-element list.", code="INVALID_TYPE")
        ab, an = _canonicalize_atom(_assert_strict_str(pair[0], f"mutex_actions[{mi}][0]"))
        bb, bn = _canonicalize_atom(_assert_strict_str(pair[1], f"mutex_actions[{mi}][1]"))
        mutex_pairs.append({
            "a_base": ab, "a_neg": an, "a": _format_atom(ab, an),
            "b_base": bb, "b_neg": bn, "b": _format_atom(bb, bn),
        })

    # 1. Trigger evaluation against facts
    triggered_rules: list[dict[str, Any]] = []
    inactive_rule_ids: list[str] = []
    for cr in compiled_rules:
        active = True
        for cb, cn in cr["conditions_parsed"]:
            fact_val = facts.get(cb, False)
            expected = not cn
            if fact_val != expected:
                active = False
                break
        if active:
            triggered_rules.append(cr)
        else:
            inactive_rule_ids.append(cr["rule_id"])

    # 2. SDL K-axiom implication closure (BFS fixed point)
    # If O(a) and (a -> b), derive O(b); contrapositively if O(~b) [i.e. F(b)] and (a -> b), derive O(~a) [i.e. F(a)].
    derived_rules: list[dict[str, Any]] = []
    derived_seen: set[tuple[str, str, str, str]] = set()
    queue: deque[dict[str, Any]] = deque(triggered_rules)
    all_active_rules: list[dict[str, Any]] = list(triggered_rules)

    while queue and len(all_active_rules) < MAX_DEONTIC_RULES * 2:
        cur = queue.popleft()
        if cur["order"] != 1 or cur["deontic_polarity"] not in ("required_true", "required_false"):
            continue
        cur_base = cur["base_action"]
        cur_req_val = cur["deontic_polarity"] == "required_true"
        for imp in implications:
            if imp["actor"] != "*" and imp["actor"] != cur["deontic_actor"]:
                continue
            # Forward: if cur requires (if_base == not if_neg), then derive (implies_base == not implies_neg)
            if cur_base == imp["if_base"] and cur_req_val == (not imp["if_neg"]):
                new_pol = "required_false" if imp["implies_neg"] else "required_true"
                new_mod = "F" if imp["implies_neg"] else "O"
                sig = (cur["rule_id"], cur["deontic_actor"], imp["implies_base"], new_pol)
                if sig not in derived_seen:
                    derived_seen.add(sig)
                    d_id = f"DERIVED_K[{cur['rule_id']}->{imp['implies_action']}]"
                    dr = copy.deepcopy(cur)
                    dr["rule_id"] = d_id
                    dr["modality"] = new_mod
                    dr["base_action"] = imp["implies_base"]
                    dr["action_negated"] = imp["implies_neg"]
                    dr["action"] = imp["implies_action"]
                    dr["deontic_polarity"] = new_pol
                    dr["overrides_rules"] = []
                    dr["derived_from"] = {
                        "source_rule_id": cur["rule_id"],
                        "implication": f"{imp['if_action']} -> {imp['implies_action']}",
                        "direction": "forward_sdl_k",
                    }
                    dr["hohfeld_relation"] = {
                        "order": 1,
                        "relation": "duty",
                        "holder": cur["deontic_actor"],
                        "counterparty": cur["deontic_counterparty"],
                        "act": imp["implies_action"],
                        "correlative": {"relation": "claim_right", "holder": cur["deontic_counterparty"], "counterparty": cur["deontic_actor"], "act": imp["implies_action"]},
                        "opposite": {"relation": "privilege", "holder": cur["deontic_actor"], "counterparty": cur["deontic_counterparty"], "act": _format_atom(imp["implies_base"], not imp["implies_neg"])},
                    }
                    derived_rules.append(dr)
                    all_active_rules.append(dr)
                    queue.append(dr)
            # Contrapositive: if cur requires (implies_base == implies_neg), derive (if_base == if_neg)
            if cur_base == imp["implies_base"] and cur_req_val == imp["implies_neg"]:
                new_pol = "required_true" if imp["if_neg"] else "required_false"
                new_mod = "O" if imp["if_neg"] else "F"
                sig = (cur["rule_id"], cur["deontic_actor"], imp["if_base"], new_pol)
                if sig not in derived_seen:
                    derived_seen.add(sig)
                    d_id = f"DERIVED_K_CONTRA[{cur['rule_id']}->{_format_atom(imp['if_base'], not imp['if_neg'])}]"
                    dr = copy.deepcopy(cur)
                    dr["rule_id"] = d_id
                    dr["modality"] = new_mod
                    dr["base_action"] = imp["if_base"]
                    dr["action_negated"] = not imp["if_neg"]
                    dr["action"] = _format_atom(imp["if_base"], not imp["if_neg"])
                    dr["deontic_polarity"] = new_pol
                    dr["overrides_rules"] = []
                    dr["derived_from"] = {
                        "source_rule_id": cur["rule_id"],
                        "implication": f"{imp['if_action']} -> {imp['implies_action']}",
                        "direction": "contrapositive_sdl_k",
                    }
                    dr["hohfeld_relation"] = {
                        "order": 1,
                        "relation": "duty",
                        "holder": cur["deontic_actor"],
                        "counterparty": cur["deontic_counterparty"],
                        "act": dr["action"],
                        "correlative": {"relation": "claim_right", "holder": cur["deontic_counterparty"], "counterparty": cur["deontic_actor"], "act": dr["action"]},
                        "opposite": {"relation": "privilege", "holder": cur["deontic_actor"], "counterparty": cur["deontic_counterparty"], "act": imp["if_action"]},
                    }
                    derived_rules.append(dr)
                    all_active_rules.append(dr)
                    queue.append(dr)

    # 3. Conflict Detection & Defeasible Attack Graph Construction
    raw_conflicts: list[dict[str, Any]] = []
    attack_edges: list[dict[str, Any]] = []
    attack_pairs: list[tuple[str, str]] = []
    n_act = len(all_active_rules)
    for i in range(n_act):
        for j in range(i + 1, n_act):
            r1 = all_active_rules[i]
            r2 = all_active_rules[j]
            ctype = _deontic_pair_conflict_type(r1, r2)
            if ctype is None:
                continue
            cmp_dir, criterion, witness = _compare_defeasible_priority(r1, r2, precedence_order)
            # Waiver defeat rule: if waiver has equal priority on all lex criteria, waiver defeats O/F only if explicitly overriding or strictly higher; tie stays symmetrical unless waiver beats!
            raw_conflicts.append({
                "rule_a": r1["rule_id"],
                "rule_b": r2["rule_id"],
                "conflict_type": ctype,
                "actor": r1["deontic_actor"],
                "base_action": r1["base_action"],
                "resolution_direction": (
                    f"{r1['rule_id']} defeats {r2['rule_id']}" if cmp_dir > 0
                    else (f"{r2['rule_id']} defeats {r1['rule_id']}" if cmp_dir < 0 else "symmetrical_deadlock_tie")
                ),
                "criterion": criterion,
                "witness": witness,
            })
            if cmp_dir > 0:
                attack_pairs.append((r1["rule_id"], r2["rule_id"]))
                attack_edges.append({"attacker": r1["rule_id"], "target": r2["rule_id"], "criterion": criterion, "conflict_type": ctype, "witness": witness})
            elif cmp_dir < 0:
                attack_pairs.append((r2["rule_id"], r1["rule_id"]))
                attack_edges.append({"attacker": r2["rule_id"], "target": r1["rule_id"], "criterion": criterion, "conflict_type": ctype, "witness": witness})
            else:
                attack_pairs.append((r1["rule_id"], r2["rule_id"]))
                attack_pairs.append((r2["rule_id"], r1["rule_id"]))
                attack_edges.append({"attacker": r1["rule_id"], "target": r2["rule_id"], "criterion": "symmetrical_tie", "conflict_type": ctype, "witness": witness})
                attack_edges.append({"attacker": r2["rule_id"], "target": r1["rule_id"], "criterion": "symmetrical_tie", "conflict_type": ctype, "witness": witness})

    # 4. Exact Dung Grounded Semantics Fixed-Point Extension
    active_ids = [r["rule_id"] for r in all_active_rules]
    grounded_labels, grounded_trace = _compute_dung_grounded_extension(active_ids, attack_pairs)
    rule_by_id = {r["rule_id"]: r for r in all_active_rules}
    winning_in_ids = sorted(rid for rid, lbl in grounded_labels.items() if lbl == "IN")
    defeated_out_ids = sorted(rid for rid, lbl in grounded_labels.items() if lbl == "OUT")
    undecided_ids = sorted(rid for rid, lbl in grounded_labels.items() if lbl == "UNDECIDED")

    unresolved_deadlocks = [
        c for c in raw_conflicts
        if grounded_labels.get(c["rule_a"]) == "UNDECIDED" and grounded_labels.get(c["rule_b"]) == "UNDECIDED"
    ]

    # 5. Effective Normative Status per (actor, base_action) + Hohfeldian Jural Square
    effective_by_key: dict[str, dict[str, Any]] = {}
    hohfeldian_squares: list[dict[str, Any]] = []
    for rid in winning_in_ids:
        r = rule_by_id[rid]
        hohfeldian_squares.append({
            "rule_id": rid,
            "status": "IN",
            "hohfeld": r["hohfeld_relation"],
        })
        if r["order"] != 1:
            continue
        key = f"{r['deontic_actor']}::{r['base_action']}"
        entry = effective_by_key.setdefault(key, {
            "actor": r["deontic_actor"],
            "base_action": r["base_action"],
            "obligated": False,
            "prohibited": False,
            "permitted_to_act": False,
            "permitted_to_abstain": False,
            "waived": False,
            "supporting_rules": [],
        })
        entry["supporting_rules"].append(rid)
        pol = r["deontic_polarity"]
        if pol == "required_true":
            entry["obligated"] = True
            entry["permitted_to_act"] = True  # SDL D-axiom: O(a) -> P(a)
        elif pol == "required_false":
            entry["prohibited"] = True
            entry["permitted_to_abstain"] = True  # SDL D-axiom: F(a) -> P(~a)
        elif pol == "permitted_true":
            entry["permitted_to_act"] = True
        elif pol == "permitted_false":
            entry["permitted_to_abstain"] = True
        elif pol == "waiver":
            entry["waived"] = True

    for key, entry in effective_by_key.items():
        if entry["obligated"] and not entry["prohibited"]:
            entry["effective_modality"] = "O"
        elif entry["prohibited"] and not entry["obligated"]:
            entry["effective_modality"] = "F"
        elif entry["obligated"] and entry["prohibited"]:
            entry["effective_modality"] = "DEADLOCK"
        elif entry["waived"]:
            entry["effective_modality"] = "W"
        elif entry["permitted_to_act"] and entry["permitted_to_abstain"]:
            entry["effective_modality"] = "FACULTATIVE"
        elif entry["permitted_to_act"]:
            entry["effective_modality"] = "P"
        else:
            entry["effective_modality"] = "P_ABSTAIN"

    # 6. Exact SAT Realizability Witness over all 1st-order (actor, base_action) Boolean variables
    def _build_sat_clauses(selected_ids: Sequence[str]) -> tuple[list[str], list[tuple[str, tuple[tuple[str, bool], ...]]]]:
        actors_seen = sorted({rule_by_id[rid]["deontic_actor"] for rid in selected_ids if rule_by_id[rid]["order"] == 1} | {"party_a"})
        var_set: set[str] = set()
        labeled: list[tuple[str, tuple[tuple[str, bool], ...]]] = []
        for rid in selected_ids:
            r = rule_by_id[rid]
            if r["order"] != 1:
                continue
            v = f"{r['deontic_actor']}::{r['base_action']}"
            var_set.add(v)
            if r["deontic_polarity"] == "required_true":
                labeled.append((rid, ((v, True),)))
            elif r["deontic_polarity"] == "required_false":
                labeled.append((rid, ((v, False),)))
        # Add implications: (if_action -> implies_action)  ===  (~if_action v implies_action)
        for ii, imp in enumerate(implications):
            target_actors = actors_seen if imp["actor"] == "*" else [imp["actor"]]
            for act_actor in target_actors:
                v_if = f"{act_actor}::{imp['if_base']}"
                v_im = f"{act_actor}::{imp['implies_base']}"
                var_set.add(v_if)
                var_set.add(v_im)
                # if_lit is (v_if, not imp["if_neg"]); negation is (v_if, imp["if_neg"])
                labeled.append((
                    f"IMP[{ii}:{imp['if_action']}->{imp['implies_action']}]",
                    ((v_if, imp["if_neg"]), (v_im, not imp["implies_neg"])),
                ))
        # Add mutexes: ~(a ^ b)  ===  (~a v ~b)
        for mi, mp in enumerate(mutex_pairs):
            for act_actor in actors_seen:
                va = f"{act_actor}::{mp['a_base']}"
                vb = f"{act_actor}::{mp['b_base']}"
                var_set.add(va)
                var_set.add(vb)
                labeled.append((
                    f"MUTEX[{mi}:{mp['a']},{mp['b']}]",
                    ((va, mp["a_neg"]), (vb, mp["b_neg"])),
                ))
        return sorted(var_set), labeled

    in_vars, in_labeled = _build_sat_clauses(winning_in_ids)
    if len(in_vars) > MAX_DEONTIC_ATOMS:
        raise LegalOracleError(f"Deontic SAT atom count exceeds cap ({MAX_DEONTIC_ATOMS}).", code="TOO_MANY_ATOMS")
    in_sat_model = _dpll_solve_sat(in_vars, [c for _, c in in_labeled])
    in_unsat_core = [] if in_sat_model is not None else _find_minimal_unsat_core(in_vars, in_labeled)

    all_non_out_ids = sorted(winning_in_ids + undecided_ids)
    full_vars, full_labeled = _build_sat_clauses(all_non_out_ids)
    full_sat_model = _dpll_solve_sat(full_vars, [c for _, c in full_labeled])
    full_unsat_core = [] if full_sat_model is not None else _find_minimal_unsat_core(full_vars, full_labeled)

    normative_deadlock_present = bool(unresolved_deadlocks or in_sat_model is None or full_sat_model is None)

    result = {
        "facts": facts,
        "precedence_order": precedence_order,
        "triggered_rule_ids": [r["rule_id"] for r in triggered_rules],
        "inactive_rule_ids": sorted(inactive_rule_ids),
        "derived_sdl_k_rules": [
            {
                "rule_id": r["rule_id"],
                "modality": r["modality"],
                "actor": r["deontic_actor"],
                "action": r["action"],
                "derived_from": r["derived_from"],
            }
            for r in derived_rules
        ],
        "raw_conflicts": raw_conflicts,
        "attack_graph": {
            "nodes": sorted(active_ids),
            "edges": attack_edges,
        },
        "grounded_extension": {
            "in_rules": winning_in_ids,
            "out_rules": defeated_out_ids,
            "undecided_rules": undecided_ids,
            "derivation_trace": grounded_trace,
        },
        "unresolved_deadlocks": unresolved_deadlocks,
        "normative_deadlock_present": normative_deadlock_present,
        "effective_norms": [effective_by_key[k] for k in sorted(effective_by_key.keys())],
        "hohfeldian_jural_squares": hohfeldian_squares,
        "sat_realizability": {
            "in_extension_realizable": in_sat_model is not None,
            "in_extension_model": in_sat_model,
            "in_extension_unsat_core": in_unsat_core,
            "full_active_realizable": full_sat_model is not None,
            "full_active_model": full_sat_model,
            "full_active_unsat_core": full_unsat_core,
        },
    }

    normalized_inputs = {
        "facts": facts,
        "precedence_order": precedence_order,
        "implications": implications,
        "mutex_actions": mutex_pairs,
        "rules": [
            {
                "rule_id": r["rule_id"],
                "modality": r["modality"],
                "action": r["action"],
                "actor": r["actor"],
                "counterparty": r["counterparty"],
                "conditions": r["conditions"],
                "authority_rank": r["authority_rank"],
                "specificity": r["specificity"],
                "enacted_date": r["enacted_date"],
                "overrides_rules": r["overrides_rules"],
                "waives_modality": r["waives_modality"],
                "strict": r["strict"],
                "source": r["source"],
            }
            for r in compiled_rules
        ],
    }

    checks, residuals = _verify_deontic_certificate(normalized_inputs, result)
    return _seal_verified_response(
        "deontic_hohfeldian_normative_logic", normalized_inputs, result, checks, residuals
    )


def _verify_deontic_certificate(
    inputs: Mapping[str, Any],
    result: Mapping[str, Any],
) -> tuple[dict[str, bool], dict[str, Any]]:
    """Independent verifier for Deontic & Hohfeldian logic results."""
    facts = inputs["facts"]
    rules_in = inputs["rules"]
    compiled = [_compile_deontic_rule(r, i) for i, r in enumerate(rules_in)]
    prec = inputs["precedence_order"]

    # 1. Independently re-verify trigger set
    exp_triggered = []
    for cr in compiled:
        ok_trig = all(facts.get(cb, False) == (not cn) for cb, cn in cr["conditions_parsed"])
        if ok_trig:
            exp_triggered.append(cr["rule_id"])
    trigger_ok = sorted(result["triggered_rule_ids"]) == sorted(exp_triggered)

    # 2. Independently verify Dung grounded semantics axioms over reported attack graph
    nodes = set(result["attack_graph"]["nodes"])
    edges = [(e["attacker"], e["target"]) for e in result["attack_graph"]["edges"]]
    in_set = set(result["grounded_extension"]["in_rules"])
    out_set = set(result["grounded_extension"]["out_rules"])
    undec_set = set(result["grounded_extension"]["undecided_rules"])
    partition_ok = (
        (in_set | out_set | undec_set) == nodes
        and len(in_set & out_set) == 0
        and len(in_set & undec_set) == 0
        and len(out_set & undec_set) == 0
    )
    attackers_of: dict[str, set[str]] = {n: set() for n in nodes}
    for a, b in edges:
        if a in attackers_of and b in attackers_of:
            attackers_of[b].add(a)
    # Conflict-free: no IN attacks IN
    conflict_free = all(not (a in in_set and b in in_set) for a, b in edges)
    # Admissibility + grounded exactness:
    # Every attacker of an IN node is OUT; every OUT node has an IN attacker;
    # every UNDECIDED node has NO IN attacker and at least one non-OUT attacker.
    in_defended = all(all(a in out_set for a in attackers_of[x]) for x in in_set)
    out_justified = all(any(a in in_set for a in attackers_of[x]) for x in out_set)
    undec_justified = all(
        (not any(a in in_set for a in attackers_of[x])) and any(a not in out_set for a in attackers_of[x])
        for x in undec_set
    )
    recomp_labels, _ = _compute_dung_grounded_extension(sorted(nodes), edges)
    grounded_match = (
        {k for k, v in recomp_labels.items() if v == "IN"} == in_set
        and {k for k, v in recomp_labels.items() if v == "OUT"} == out_set
        and {k for k, v in recomp_labels.items() if v == "UNDECIDED"} == undec_set
    )

    # 3. Independently re-verify precedence comparisons on all non-derived rule pairs
    cr_by_id = {c["rule_id"]: c for c in compiled}
    edge_lookup = {(e["attacker"], e["target"]) for e in result["attack_graph"]["edges"]}
    precedence_ok = True
    for c in result["raw_conflicts"]:
        ra = cr_by_id.get(c["rule_a"])
        rb = cr_by_id.get(c["rule_b"])
        if ra is not None and rb is not None:
            d, _, _ = _compare_defeasible_priority(ra, rb, prec)
            if d > 0 and (ra["rule_id"], rb["rule_id"]) not in edge_lookup:
                precedence_ok = False
            elif d < 0 and (rb["rule_id"], ra["rule_id"]) not in edge_lookup:
                precedence_ok = False
            elif d == 0 and not (
                (ra["rule_id"], rb["rule_id"]) in edge_lookup and (rb["rule_id"], ra["rule_id"]) in edge_lookup
            ):
                precedence_ok = False

    # 4. Independently verify SDL D-axiom & faithful projection of IN rules onto effective_norms
    eff_by_key = {f"{en['actor']}::{en['base_action']}": en for en in result["effective_norms"]}
    sdl_d_ok = True
    for en in result["effective_norms"]:
        if en["obligated"] and en["prohibited"]:
            sdl_d_ok = False
        if en["obligated"] and not en["permitted_to_act"]:
            sdl_d_ok = False
        if en["prohibited"] and not en["permitted_to_abstain"]:
            sdl_d_ok = False
    for rid in in_set:
        cr = cr_by_id.get(rid)
        if cr is not None and cr["order"] == 1:
            key = f"{cr['deontic_actor']}::{cr['base_action']}"
            en = eff_by_key.get(key)
            if en is None:
                sdl_d_ok = False
            else:
                if cr["deontic_polarity"] == "required_true" and not en["obligated"]:
                    sdl_d_ok = False
                if cr["deontic_polarity"] == "required_false" and not en["prohibited"]:
                    sdl_d_ok = False
                if cr["deontic_polarity"] == "permitted_true" and not en["permitted_to_act"]:
                    sdl_d_ok = False
                if cr["deontic_polarity"] == "permitted_false" and not en["permitted_to_abstain"]:
                    sdl_d_ok = False
                if cr["deontic_polarity"] == "waiver" and not en["waived"]:
                    sdl_d_ok = False

    # 5. Independently verify SAT model (if realizable) satisfies ALL IN requirements, implications, mutexes
    sat_info = result["sat_realizability"]
    sat_violations = 0
    sat_ok = True
    if sat_info["in_extension_realizable"]:
        model = sat_info["in_extension_model"]
        if not isinstance(model, Mapping):
            sat_ok = False
        else:
            for en in result["effective_norms"]:
                v = f"{en['actor']}::{en['base_action']}"
                if en["obligated"] and model.get(v) is not True:
                    sat_violations += 1
                if en["prohibited"] and model.get(v) is not False:
                    sat_violations += 1
            for imp in inputs["implications"]:
                for k_var in list(model.keys()):
                    actor_k = k_var.split("::", 1)[0]
                    if imp["actor"] != "*" and imp["actor"] != actor_k:
                        continue
                    v_if = f"{actor_k}::{imp['if_base']}"
                    v_im = f"{actor_k}::{imp['implies_base']}"
                    if v_if in model and v_im in model:
                        lhs = (not model[v_if]) if imp["if_neg"] else model[v_if]
                        rhs = (not model[v_im]) if imp["implies_neg"] else model[v_im]
                        if lhs and not rhs:
                            sat_violations += 1
            for mp in inputs["mutex_actions"]:
                for k_var in list(model.keys()):
                    actor_k = k_var.split("::", 1)[0]
                    va = f"{actor_k}::{mp['a_base']}"
                    vb = f"{actor_k}::{mp['b_base']}"
                    if va in model and vb in model:
                        a_true = (not model[va]) if mp["a_neg"] else model[va]
                        b_true = (not model[vb]) if mp["b_neg"] else model[vb]
                        if a_true and b_true:
                            sat_violations += 1
            sat_ok = sat_violations == 0
    else:
        # Must report non-empty unsat core!
        sat_ok = isinstance(sat_info["in_extension_unsat_core"], list) and len(sat_info["in_extension_unsat_core"]) > 0

    # 6. Verify Hohfeldian correlative symmetry (correlative holder == counterparty of base)
    hohfeld_ok = True
    for sq in result["hohfeldian_jural_squares"]:
        h = sq.get("hohfeld", {})
        if "correlative" in h:
            corr = h["correlative"]
            if corr.get("holder") != h.get("counterparty") or corr.get("counterparty") != h.get("holder"):
                hohfeld_ok = False

    checks = {
        "trigger_evaluation_exact": trigger_ok,
        "dung_partition_and_conflict_free": partition_ok and conflict_free,
        "dung_grounded_admissibility_exact": in_defended and out_justified and undec_justified and grounded_match,
        "defeasible_lex_precedence_verified": precedence_ok,
        "sdl_d_axiom_in_extension_consistent": sdl_d_ok,
        "sat_realizability_or_muc_verified": sat_ok,
        "hohfeldian_correlative_symmetry_verified": hohfeld_ok,
    }
    residuals = {
        "sat_constraint_violations": sat_violations,
        "unresolved_deadlock_count": len(result["unresolved_deadlocks"]),
        "in_rule_count": len(in_set),
        "out_rule_count": len(out_set),
        "undecided_rule_count": len(undec_set),
    }
    return checks, residuals


# ---------------------------------------------------------------------------
# 4. Engine 2: Contract Deadline, Cure-Period & Statute-of-Limitations Calendar
# ---------------------------------------------------------------------------

_CALENDAR_JURISDICTIONS = ("US_FEDERAL", "NYSE", "UK_EW", "EU_TARGET2", "CUSTOM")
_COUNT_MODES = ("business_days", "calendar_days", "months", "years")
_ROLL_CONVENTIONS = ("following", "modified_following", "preceding", "unadjusted")
_LEAP_POLICIES = ("feb_28", "mar_01")


def _gregorian_easter(year: int) -> date:
    """Exact Anonymous Gregorian (Meeus/Jones/Butcher) Easter Sunday date."""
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
    l_val = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l_val) // 451
    month = (h + l_val - 7 * m + 114) // 31
    day = ((h + l_val - 7 * m + 114) % 31) + 1
    return date(year, month, day)


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    """Return the n-th (1-indexed) occurrence of weekday (0=Mon..6=Sun) in (year, month)."""
    first = date(year, month, 1)
    offset = (weekday - first.weekday()) % 7
    return first + timedelta(days=offset + 7 * (n - 1))


def _last_weekday(year: int, month: int, weekday: int) -> date:
    """Return the last occurrence of weekday (0=Mon..6=Sun) in (year, month)."""
    if month == 12:
        last = date(year, 12, 31)
    else:
        last = date(year, month + 1, 1) - timedelta(days=1)
    offset = (last.weekday() - weekday) % 7
    return last - timedelta(days=offset)


def _us_observed(d: date) -> date:
    if d.weekday() == 5:  # Saturday -> Friday
        return d - timedelta(days=1)
    if d.weekday() == 6:  # Sunday -> Monday
        return d + timedelta(days=1)
    return d


def _jurisdiction_holidays_for_year(jurisdiction: str, year: int) -> dict[date, str]:
    """Generate exact statutory observed holidays for a single calendar year."""
    hols: dict[date, str] = {}
    if jurisdiction in ("US_FEDERAL", "NYSE"):
        fixed = [
            (date(year, 1, 1), "New Year's Day"),
            (date(year, 6, 19), "Juneteenth"),
            (date(year, 7, 4), "Independence Day"),
            (date(year, 12, 25), "Christmas Day"),
        ]
        if jurisdiction == "US_FEDERAL":
            fixed.append((date(year, 11, 11), "Veterans Day"))
        for raw_d, name in fixed:
            obs = _us_observed(raw_d)
            if obs.year == year:
                hols[obs] = f"{name} (Observed)" if obs != raw_d else name
        # Next year's Jan 1 on Saturday is observed on Dec 31 of this year
        next_ny = date(year + 1, 1, 1)
        if next_ny.weekday() == 5:
            hols[date(year, 12, 31)] = "New Year's Day (Observed)"

        hols[_nth_weekday(year, 1, 0, 3)] = "Martin Luther King Jr. Day"
        hols[_nth_weekday(year, 2, 0, 3)] = "Presidents' Day"
        hols[_last_weekday(year, 5, 0)] = "Memorial Day"
        hols[_nth_weekday(year, 9, 0, 1)] = "Labor Day"
        hols[_nth_weekday(year, 11, 3, 4)] = "Thanksgiving Day"
        if jurisdiction == "US_FEDERAL":
            hols[_nth_weekday(year, 10, 0, 2)] = "Columbus Day"
        else:  # NYSE includes Good Friday
            easter = _gregorian_easter(year)
            hols[easter - timedelta(days=2)] = "Good Friday"

    elif jurisdiction == "UK_EW":
        ny = date(year, 1, 1)
        if ny.weekday() == 5:
            hols[date(year, 1, 3)] = "New Year's Day (Substitute)"
        elif ny.weekday() == 6:
            hols[date(year, 1, 2)] = "New Year's Day (Substitute)"
        else:
            hols[ny] = "New Year's Day"
        easter = _gregorian_easter(year)
        hols[easter - timedelta(days=2)] = "Good Friday"
        hols[easter + timedelta(days=1)] = "Easter Monday"
        hols[_nth_weekday(year, 5, 0, 1)] = "Early May Bank Holiday"
        hols[_last_weekday(year, 5, 0)] = "Spring Bank Holiday"
        hols[_last_weekday(year, 8, 0)] = "Summer Bank Holiday"
        xmas = date(year, 12, 25)
        if xmas.weekday() == 5:  # Sat Dec 25, Sun Dec 26 -> Mon 27, Tue 28
            hols[date(year, 12, 27)] = "Christmas Day (Substitute)"
            hols[date(year, 12, 28)] = "Boxing Day (Substitute)"
        elif xmas.weekday() == 6:  # Sun Dec 25, Mon Dec 26 -> Mon 26, Tue 27
            hols[date(year, 12, 26)] = "Boxing Day"
            hols[date(year, 12, 27)] = "Christmas Day (Substitute)"
        elif xmas.weekday() == 4:  # Fri Dec 25, Sat Dec 26 -> Fri 25, Mon 28
            hols[date(year, 12, 25)] = "Christmas Day"
            hols[date(year, 12, 28)] = "Boxing Day (Substitute)"
        else:
            hols[date(year, 12, 25)] = "Christmas Day"
            hols[date(year, 12, 26)] = "Boxing Day"

    elif jurisdiction == "EU_TARGET2":
        easter = _gregorian_easter(year)
        hols[date(year, 1, 1)] = "New Year's Day"
        hols[easter - timedelta(days=2)] = "Good Friday"
        hols[easter + timedelta(days=1)] = "Easter Monday"
        hols[date(year, 5, 1)] = "Labour Day"
        hols[date(year, 12, 25)] = "Christmas Day"
        hols[date(year, 12, 26)] = "Christmas Holiday"

    return hols


def _build_holiday_map(
    jurisdiction: str,
    start_year: int,
    end_year: int,
    custom_holidays: Sequence[date],
) -> dict[date, str]:
    hols: dict[date, str] = {}
    for y in range(start_year - 1, end_year + 2):
        if 1900 <= y <= 2200:
            hols.update(_jurisdiction_holidays_for_year(jurisdiction, y))
    for cd in custom_holidays:
        hols[cd] = "Custom Holiday"
    return hols


def _is_business_day(d: date, weekend_days: frozenset[int], holidays: Mapping[date, str]) -> bool:
    return (d.weekday() not in weekend_days) and (d not in holidays)


def _roll_date(
    d: date,
    roll_convention: str,
    weekend_days: frozenset[int],
    holidays: Mapping[date, str],
) -> tuple[date, int]:
    """Adjust date to a business day per roll_convention; return (rolled_date, shift_days)."""
    if roll_convention == "unadjusted" or _is_business_day(d, weekend_days, holidays):
        return d, 0
    if roll_convention == "following":
        cur = d
        while not _is_business_day(cur, weekend_days, holidays):
            cur += timedelta(days=1)
        return cur, (cur - d).days
    if roll_convention == "preceding":
        cur = d
        while not _is_business_day(cur, weekend_days, holidays):
            cur -= timedelta(days=1)
        return cur, (cur - d).days
    if roll_convention == "modified_following":
        cur = d
        while not _is_business_day(cur, weekend_days, holidays):
            cur += timedelta(days=1)
        if cur.month != d.month:
            cur = d
            while not _is_business_day(cur, weekend_days, holidays):
                cur -= timedelta(days=1)
        return cur, (cur - d).days
    raise LegalOracleError(f"Unknown roll_convention {roll_convention!r}.", code="INVALID_CHOICE")


def _days_in_month(year: int, month: int) -> int:
    if month == 12:
        return 31
    return (date(year, month + 1, 1) - date(year, month, 1)).days


def _add_months_exact(d: date, months: int, leap_day_policy: str = "feb_28") -> date:
    """Exact calendar month/year addition with explicit Feb-29 & month-end handling."""
    total_m = (d.year * 12 + (d.month - 1)) + months
    ny = total_m // 12
    nm = (total_m % 12) + 1
    dim = _days_in_month(ny, nm)
    if d.month == 2 and d.day == 29 and nm == 2 and dim == 28:
        if leap_day_policy == "mar_01":
            return date(ny, 3, 1)
        return date(ny, 2, 28)
    nd = min(d.day, dim)
    return date(ny, nm, nd)


def _merge_tolling_intervals(
    intervals: Sequence[dict[str, Any]],
) -> tuple[list[tuple[date, date]], set[date], int]:
    """Compute exact disjoint union of possibly overlapping tolling/force-majeure intervals."""
    if not intervals:
        return [], set(), 0
    raw_spans: list[tuple[date, date]] = []
    for iv in intervals:
        s = iv["start_date_obj"]
        e = iv["end_date_obj"]
        cap = iv.get("cap_days")
        if cap is not None:
            e = min(e, s + timedelta(days=cap - 1))
        if s <= e:
            raw_spans.append((s, e))
    if not raw_spans:
        return [], set(), 0
    raw_spans.sort(key=lambda pair: (pair[0], pair[1]))
    merged: list[tuple[date, date]] = [raw_spans[0]]
    for s, e in raw_spans[1:]:
        ps, pe = merged[-1]
        if s <= pe + timedelta(days=1):
            merged[-1] = (ps, max(pe, e))
        else:
            merged.append((s, e))
    union_dates: set[date] = set()
    total_days = 0
    for s, e in merged:
        span_len = (e - s).days + 1
        if total_days + span_len > MAX_CALENDAR_DAYS_SPAN:
            raise LegalOracleError("Tolling interval union exceeds safety span cap.", code="SPAN_LIMIT_EXCEEDED")
        total_days += span_len
        cur = s
        while cur <= e:
            union_dates.add(cur)
            cur += timedelta(days=1)
    return merged, union_dates, total_days


def _advance_contract_clock(
    start_date: date,
    duration: int,
    count_mode: str,
    *,
    exclude_trigger_day: bool,
    roll_convention: str,
    leap_day_policy: str,
    weekend_days: frozenset[int],
    holidays: Mapping[date, str],
    tolled_dates: set[date],
    tolling_cap_days: int | None = None,
) -> dict[str, Any]:
    """Advance a single legal deadline stage with full deterministic ISO-8601 witness trail."""
    if duration < 0:
        raise LegalOracleError("Duration must be >= 0.", code="OUT_OF_RANGE")

    effective_start = start_date + timedelta(days=1) if exclude_trigger_day else start_date
    skipped_weekends: list[str] = []
    skipped_holidays: list[dict[str, str]] = []
    skipped_tolled: list[str] = []

    if duration == 0:
        raw_end = start_date
        rolled_end, roll_shift = _roll_date(raw_end, roll_convention, weekend_days, holidays)
        return {
            "start_date": start_date.isoformat(),
            "effective_count_start": effective_start.isoformat(),
            "duration": 0,
            "count_mode": count_mode,
            "exclude_trigger_day": exclude_trigger_day,
            "raw_deadline": raw_end.isoformat(),
            "final_deadline": rolled_end.isoformat(),
            "roll_convention": roll_convention,
            "roll_shift_days": roll_shift,
            "counted_active_days": 0,
            "tolled_days_applied": 0,
            "skipped_weekend_count": 0,
            "skipped_holiday_count": 0,
            "skipped_holidays": [],
            "skipped_tolled_dates": [],
        }

    if count_mode == "business_days":
        cur = effective_start
        counted = 0
        tolled_used = 0
        steps = 0
        while counted < duration:
            steps += 1
            if steps > MAX_CALENDAR_DAYS_SPAN:
                raise LegalOracleError("Business-day deadline search exceeded safety cap.", code="SPAN_LIMIT_EXCEEDED")
            if cur.weekday() in weekend_days:
                skipped_weekends.append(cur.isoformat())
            elif cur in holidays:
                skipped_holidays.append({"date": cur.isoformat(), "holiday": holidays[cur]})
            elif cur in tolled_dates and (tolling_cap_days is None or tolled_used < tolling_cap_days):
                tolled_used += 1
                skipped_tolled.append(cur.isoformat())
            else:
                counted += 1
                if counted == duration:
                    break
            cur += timedelta(days=1)
        raw_end = cur
        rolled_end, roll_shift = _roll_date(raw_end, roll_convention, weekend_days, holidays)
        return {
            "start_date": start_date.isoformat(),
            "effective_count_start": effective_start.isoformat(),
            "duration": duration,
            "count_mode": count_mode,
            "exclude_trigger_day": exclude_trigger_day,
            "raw_deadline": raw_end.isoformat(),
            "final_deadline": rolled_end.isoformat(),
            "roll_convention": roll_convention,
            "roll_shift_days": roll_shift,
            "counted_active_days": counted,
            "tolled_days_applied": tolled_used,
            "skipped_weekend_count": len(skipped_weekends),
            "skipped_holiday_count": len(skipped_holidays),
            "skipped_holidays": skipped_holidays,
            "skipped_tolled_dates": skipped_tolled,
        }

    if count_mode == "calendar_days":
        cur = effective_start
        counted = 0
        tolled_used = 0
        steps = 0
        while counted < duration:
            steps += 1
            if steps > MAX_CALENDAR_DAYS_SPAN:
                raise LegalOracleError("Calendar-day deadline search exceeded safety cap.", code="SPAN_LIMIT_EXCEEDED")
            if cur in tolled_dates and (tolling_cap_days is None or tolled_used < tolling_cap_days):
                tolled_used += 1
                skipped_tolled.append(cur.isoformat())
            else:
                counted += 1
                if counted == duration:
                    break
            cur += timedelta(days=1)
        raw_end = cur
        rolled_end, roll_shift = _roll_date(raw_end, roll_convention, weekend_days, holidays)
        return {
            "start_date": start_date.isoformat(),
            "effective_count_start": effective_start.isoformat(),
            "duration": duration,
            "count_mode": count_mode,
            "exclude_trigger_day": exclude_trigger_day,
            "raw_deadline": raw_end.isoformat(),
            "final_deadline": rolled_end.isoformat(),
            "roll_convention": roll_convention,
            "roll_shift_days": roll_shift,
            "counted_active_days": counted,
            "tolled_days_applied": tolled_used,
            "skipped_weekend_count": 0,
            "skipped_holiday_count": 0,
            "skipped_holidays": [],
            "skipped_tolled_dates": skipped_tolled,
        }

    # Months or years: exact nominal anniversary date + fixed-point tolled-day pause extension
    total_months = duration * 12 if count_mode == "years" else duration
    nominal_end = _add_months_exact(start_date, total_months, leap_day_policy=leap_day_policy)
    nominal_span = (nominal_end - start_date).days
    if nominal_span > MAX_CALENDAR_DAYS_SPAN:
        raise LegalOracleError("Date span exceeds safety cap.", code="SPAN_LIMIT_EXCEEDED")
    # Walk from effective_start counting nominal_span active (non-tolled) calendar days
    target_active = (nominal_end - effective_start).days + 1
    cur = effective_start
    counted = 0
    tolled_used = 0
    steps = 0
    while counted < target_active:
        steps += 1
        if steps > MAX_CALENDAR_DAYS_SPAN:
            raise LegalOracleError("Months/years deadline search exceeded safety cap.", code="SPAN_LIMIT_EXCEEDED")
        if cur in tolled_dates and (tolling_cap_days is None or tolled_used < tolling_cap_days):
            tolled_used += 1
            skipped_tolled.append(cur.isoformat())
        else:
            counted += 1
            if counted == target_active:
                break
        cur += timedelta(days=1)
    raw_end = cur
    rolled_end, roll_shift = _roll_date(raw_end, roll_convention, weekend_days, holidays)
    return {
        "start_date": start_date.isoformat(),
        "effective_count_start": effective_start.isoformat(),
        "nominal_un_tolled_deadline": nominal_end.isoformat(),
        "duration": duration,
        "count_mode": count_mode,
        "exclude_trigger_day": exclude_trigger_day,
        "raw_deadline": raw_end.isoformat(),
        "final_deadline": rolled_end.isoformat(),
        "roll_convention": roll_convention,
        "roll_shift_days": roll_shift,
        "counted_active_days": counted,
        "tolled_days_applied": tolled_used,
        "skipped_weekend_count": 0,
        "skipped_holiday_count": 0,
        "skipped_holidays": [],
        "skipped_tolled_dates": skipped_tolled,
    }


def _default_calendar_payload() -> dict[str, Any]:
    return {
        "jurisdiction": "US_FEDERAL",
        "weekend_days": [5, 6],
        "custom_holidays": [],
        "exclude_trigger_day": True,
        "roll_convention": "following",
        "leap_day_policy": "feb_28",
        "trigger_date": "2026-06-30",
        "stages": [
            {"stage_name": "deemed_notice_delivery", "duration": 2, "count_mode": "business_days"},
            {"stage_name": "cure_period", "duration": 10, "count_mode": "business_days"},
            {"stage_name": "termination_notice_waiting", "duration": 5, "count_mode": "calendar_days"},
        ],
        "tolling_intervals": [
            {"name": "force_majeure_port_closure", "start_date": "2026-07-06", "end_date": "2026-07-09", "kind": "force_majeure"},
            {"name": "statutory_emergency_order", "start_date": "2026-07-08", "end_date": "2026-07-10", "kind": "statutory_tolling"},
        ],
        "statute_of_limitations": {
            "accrual_date": "2024-02-29",
            "limitations_years": 2,
            "limitations_months": 0,
            "limitations_days": 0,
            "repose_start_date": "2021-01-15",
            "repose_years": 5,
            "apply_tolling": True,
            "filing_date": "2026-01-10",
        },
    }


def solve_contract_deadline_and_limitations_calendar(params: Mapping[str, Any]) -> dict[str, Any]:
    """Engine 2: Contract Deadline, Cure-Period, Tolling & Statute-of-Limitations Calendar Engine."""
    allowed = frozenset({
        "jurisdiction", "weekend_days", "custom_holidays", "exclude_trigger_day",
        "roll_convention", "leap_day_policy", "trigger_date", "stages",
        "tolling_intervals", "tolling_cap_days", "statute_of_limitations",
    })
    _assert_allowed_keys(params, allowed, "contract_deadline_and_limitations_calendar")
    base = _default_calendar_payload()

    jurisdiction = _assert_strict_str(
        params.get("jurisdiction", base["jurisdiction"]),
        "jurisdiction",
        choices=_CALENDAR_JURISDICTIONS,
        upper=True,
    )
    raw_weekends = params.get("weekend_days", base["weekend_days"])
    if not isinstance(raw_weekends, list) or len(raw_weekends) > 6:
        raise LegalOracleError("Parameter 'weekend_days' must be a list of 0..6 weekday integers (0=Mon..6=Sun).", code="INVALID_TYPE")
    weekend_days = frozenset(_assert_strict_int(w, "weekend_days[]", lo=0, hi=6) for w in raw_weekends)
    if len(weekend_days) == 7:
        raise LegalOracleError("Cannot mark all 7 days of the week as weekend_days.", code="INVALID_CALENDAR")

    raw_custom_hols = params.get("custom_holidays", base["custom_holidays"])
    if not isinstance(raw_custom_hols, list) or len(raw_custom_hols) > 500:
        raise LegalOracleError("Parameter 'custom_holidays' must be a list of ISO dates.", code="INVALID_TYPE")
    custom_holidays = [_parse_iso_date(h, f"custom_holidays[{i}]") for i, h in enumerate(raw_custom_hols)]

    exclude_trigger = _assert_strict_bool(params.get("exclude_trigger_day", base["exclude_trigger_day"]), "exclude_trigger_day")
    roll_conv = _assert_strict_str(
        params.get("roll_convention", base["roll_convention"]),
        "roll_convention",
        choices=_ROLL_CONVENTIONS,
        lower=True,
    )
    leap_policy = _assert_strict_str(
        params.get("leap_day_policy", base["leap_day_policy"]),
        "leap_day_policy",
        choices=_LEAP_POLICIES,
        lower=True,
    )
    trigger_date = _parse_iso_date(params.get("trigger_date", base["trigger_date"]), "trigger_date")

    raw_stages = params.get("stages", base["stages"])
    if not isinstance(raw_stages, list) or not raw_stages or len(raw_stages) > 50:
        raise LegalOracleError("Parameter 'stages' must be a non-empty list (<= 50 stages).", code="INVALID_STAGES")
    stages_norm: list[dict[str, Any]] = []
    for si, st in enumerate(raw_stages):
        if not isinstance(st, Mapping):
            raise LegalOracleError(f"stages[{si}] must be an object.", code="INVALID_TYPE")
        _assert_allowed_keys(
            st,
            frozenset({"stage_name", "duration", "count_mode", "exclude_trigger_day", "roll_convention", "apply_tolling"}),
            f"stages[{si}]",
        )
        st_name = _assert_strict_str(st.get("stage_name"), f"stages[{si}].stage_name")
        st_dur = _assert_strict_int(st.get("duration"), f"stages[{si}].duration", lo=0, hi=10_000)
        st_mode = _assert_strict_str(
            st.get("count_mode", "business_days"),
            f"stages[{si}].count_mode",
            choices=_COUNT_MODES,
            lower=True,
        )
        st_excl = _assert_strict_bool(st.get("exclude_trigger_day", exclude_trigger), f"stages[{si}].exclude_trigger_day")
        st_roll = _assert_strict_str(
            st.get("roll_convention", roll_conv),
            f"stages[{si}].roll_convention",
            choices=_ROLL_CONVENTIONS,
            lower=True,
        )
        st_toll = _assert_strict_bool(st.get("apply_tolling", True), f"stages[{si}].apply_tolling")
        stages_norm.append({
            "stage_name": st_name,
            "duration": st_dur,
            "count_mode": st_mode,
            "exclude_trigger_day": st_excl,
            "roll_convention": st_roll,
            "apply_tolling": st_toll,
        })

    raw_tolling = params.get("tolling_intervals", base["tolling_intervals"])
    if not isinstance(raw_tolling, list) or len(raw_tolling) > MAX_TOLLING_INTERVALS:
        raise LegalOracleError(f"Parameter 'tolling_intervals' must be a list (<= {MAX_TOLLING_INTERVALS}).", code="INVALID_TYPE")
    tolling_norm: list[dict[str, Any]] = []
    for ti, iv in enumerate(raw_tolling):
        if not isinstance(iv, Mapping):
            raise LegalOracleError(f"tolling_intervals[{ti}] must be an object.", code="INVALID_TYPE")
        _assert_allowed_keys(iv, frozenset({"name", "start_date", "end_date", "kind", "cap_days"}), f"tolling_intervals[{ti}]")
        iv_name = _assert_strict_str(iv.get("name", f"tolling_{ti}"), f"tolling_intervals[{ti}].name")
        sd = _parse_iso_date(iv.get("start_date"), f"tolling_intervals[{ti}].start_date")
        ed = _parse_iso_date(iv.get("end_date"), f"tolling_intervals[{ti}].end_date")
        if ed < sd:
            raise LegalOracleError(
                f"tolling_intervals[{ti}] end_date ({ed}) precedes start_date ({sd}).",
                code="INVALID_DATE_RANGE",
            )
        kind = _assert_strict_str(
            iv.get("kind", "force_majeure"),
            f"tolling_intervals[{ti}].kind",
            choices=("force_majeure", "statutory_tolling", "discovery_tolling", "agreement_tolling"),
            lower=True,
        )
        cap_d = None
        if "cap_days" in iv and iv["cap_days"] is not None:
            cap_d = _assert_strict_int(iv["cap_days"], f"tolling_intervals[{ti}].cap_days", lo=1, hi=10_000)
        tolling_norm.append({
            "name": iv_name,
            "start_date": sd.isoformat(),
            "end_date": ed.isoformat(),
            "start_date_obj": sd,
            "end_date_obj": ed,
            "kind": kind,
            "cap_days": cap_d,
        })

    tolling_cap_days = None
    if "tolling_cap_days" in params and params["tolling_cap_days"] is not None:
        tolling_cap_days = _assert_strict_int(params["tolling_cap_days"], "tolling_cap_days", lo=0, hi=10_000)

    merged_spans, tolled_union, union_total_days = _merge_tolling_intervals(tolling_norm)
    raw_interval_days_sum = sum(
        (
            (min(iv["end_date_obj"], iv["start_date_obj"] + timedelta(days=iv["cap_days"] - 1)) if iv["cap_days"] is not None else iv["end_date_obj"])
            - iv["start_date_obj"]
        ).days + 1
        for iv in tolling_norm
    )
    overlap_deduplicated_days = raw_interval_days_sum - union_total_days

    # Parse optional Statute of Limitations & Statute of Repose
    raw_sol = params.get("statute_of_limitations", base["statute_of_limitations"] if "stages" not in params and "trigger_date" not in params else None)
    sol_norm: dict[str, Any] | None = None
    min_year = trigger_date.year
    max_year = trigger_date.year + 25
    if raw_sol is not None:
        if not isinstance(raw_sol, Mapping):
            raise LegalOracleError("Parameter 'statute_of_limitations' must be an object.", code="INVALID_TYPE")
        _assert_allowed_keys(
            raw_sol,
            frozenset({
                "accrual_date", "discovery_date", "limitations_years", "limitations_months",
                "limitations_days", "repose_start_date", "repose_years", "apply_tolling",
                "sol_tolling_cap_days", "fraudulent_concealment_exception", "filing_date",
                "roll_convention",
            }),
            "statute_of_limitations",
        )
        accrual_d = _parse_iso_date(raw_sol.get("accrual_date"), "statute_of_limitations.accrual_date")
        disc_d = _parse_iso_date(raw_sol["discovery_date"], "statute_of_limitations.discovery_date") if raw_sol.get("discovery_date") is not None else None
        if disc_d is not None and disc_d < accrual_d:
            raise LegalOracleError("discovery_date cannot precede accrual_date.", code="INVALID_DATE_RANGE")
        lim_y = _assert_strict_int(raw_sol.get("limitations_years", 0), "statute_of_limitations.limitations_years", lo=0, hi=50)
        lim_m = _assert_strict_int(raw_sol.get("limitations_months", 0), "statute_of_limitations.limitations_months", lo=0, hi=600)
        lim_d = _assert_strict_int(raw_sol.get("limitations_days", 0), "statute_of_limitations.limitations_days", lo=0, hi=10_000)
        if lim_y == 0 and lim_m == 0 and lim_d == 0:
            raise LegalOracleError("Statute of limitations period must be positive.", code="OUT_OF_RANGE")
        repose_start = _parse_iso_date(raw_sol["repose_start_date"], "statute_of_limitations.repose_start_date") if raw_sol.get("repose_start_date") is not None else accrual_d
        repose_years = _assert_strict_int(raw_sol["repose_years"], "statute_of_limitations.repose_years", lo=1, hi=50) if raw_sol.get("repose_years") is not None else None
        apply_sol_toll = _assert_strict_bool(raw_sol.get("apply_tolling", True), "statute_of_limitations.apply_tolling")
        sol_toll_cap = _assert_strict_int(raw_sol["sol_tolling_cap_days"], "statute_of_limitations.sol_tolling_cap_days", lo=0, hi=10_000) if raw_sol.get("sol_tolling_cap_days") is not None else tolling_cap_days
        fraud_exc = _assert_strict_bool(raw_sol.get("fraudulent_concealment_exception", False), "statute_of_limitations.fraudulent_concealment_exception")
        filing_d = _parse_iso_date(raw_sol["filing_date"], "statute_of_limitations.filing_date") if raw_sol.get("filing_date") is not None else None
        sol_roll = _assert_strict_str(raw_sol.get("roll_convention", roll_conv), "statute_of_limitations.roll_convention", choices=_ROLL_CONVENTIONS, lower=True)
        min_year = min(min_year, accrual_d.year, repose_start.year)
        max_year = max(max_year, accrual_d.year + lim_y + (repose_years or 0) + 10)
        sol_norm = {
            "accrual_date": accrual_d.isoformat(),
            "discovery_date": disc_d.isoformat() if disc_d else None,
            "limitations_years": lim_y,
            "limitations_months": lim_m,
            "limitations_days": lim_d,
            "repose_start_date": repose_start.isoformat(),
            "repose_years": repose_years,
            "apply_tolling": apply_sol_toll,
            "sol_tolling_cap_days": sol_toll_cap,
            "fraudulent_concealment_exception": fraud_exc,
            "filing_date": filing_d.isoformat() if filing_d else None,
            "roll_convention": sol_roll,
        }

    # Build exact statutory holiday table covering full span
    holidays = _build_holiday_map(jurisdiction, min_year, max_year, custom_holidays)

    # Execute chained contract deadline stages
    stage_results: list[dict[str, Any]] = []
    cur_anchor = trigger_date
    for st in stages_norm:
        stage_tolled = tolled_union if st["apply_tolling"] else set()
        st_res = _advance_contract_clock(
            cur_anchor,
            st["duration"],
            st["count_mode"],
            exclude_trigger_day=st["exclude_trigger_day"],
            roll_convention=st["roll_convention"],
            leap_day_policy=leap_policy,
            weekend_days=weekend_days,
            holidays=holidays,
            tolled_dates=stage_tolled,
            tolling_cap_days=tolling_cap_days,
        )
        st_res["stage_name"] = st["stage_name"]
        st_res["apply_tolling"] = st["apply_tolling"]
        stage_results.append(st_res)
        cur_anchor = date.fromisoformat(st_res["final_deadline"])

    final_chain_deadline = cur_anchor
    total_chain_calendar_days = (final_chain_deadline - trigger_date).days

    # Compute Statute of Limitations & Statute of Repose if provided
    sol_result: dict[str, Any] | None = None
    if sol_norm is not None:
        sol_base_start = date.fromisoformat(sol_norm["discovery_date"] or sol_norm["accrual_date"])
        tot_m = sol_norm["limitations_years"] * 12 + sol_norm["limitations_months"]
        # First add exact years+months, then add residual calendar days, then apply tolling + roll
        after_ym = _add_months_exact(sol_base_start, tot_m, leap_day_policy=leap_policy)
        nominal_sol = after_ym + timedelta(days=sol_norm["limitations_days"])
        active_needed = (nominal_sol - sol_base_start).days  # exclude_trigger_day=True -> day after start through nominal_sol
        sol_tolled_set = tolled_union if sol_norm["apply_tolling"] else set()
        sol_tolled_cap = sol_norm["sol_tolling_cap_days"]
        if active_needed <= 0:
            raw_sol_end = sol_base_start
            sol_tolled_applied = 0
        else:
            c_day = sol_base_start + timedelta(days=1)
            cnt = 0
            t_used = 0
            while cnt < active_needed:
                if c_day in sol_tolled_set and (sol_tolled_cap is None or t_used < sol_tolled_cap):
                    t_used += 1
                else:
                    cnt += 1
                    if cnt == active_needed:
                        break
                c_day += timedelta(days=1)
            raw_sol_end = c_day
            sol_tolled_applied = t_used
        sol_deadline, sol_roll_shift = _roll_date(raw_sol_end, sol_norm["roll_convention"], weekend_days, holidays)

        repose_deadline: date | None = None
        repose_binding = False
        if sol_norm["repose_years"] is not None:
            rep_start = date.fromisoformat(sol_norm["repose_start_date"])
            raw_rep = _add_months_exact(rep_start, sol_norm["repose_years"] * 12, leap_day_policy=leap_policy)
            # Statute of repose is NOT tolled unless explicit fraud exception is set
            if sol_norm["fraudulent_concealment_exception"]:
                raw_rep = raw_rep + timedelta(days=sol_tolled_applied)
            repose_deadline, _ = _roll_date(raw_rep, sol_norm["roll_convention"], weekend_days, holidays)
            effective_cutoff = min(sol_deadline, repose_deadline)
            repose_binding = repose_deadline < sol_deadline
        else:
            effective_cutoff = sol_deadline

        filing_analysis: dict[str, Any] | None = None
        if sol_norm["filing_date"] is not None:
            fd = date.fromisoformat(sol_norm["filing_date"])
            margin = (effective_cutoff - fd).days
            filing_analysis = {
                "filing_date": fd.isoformat(),
                "timely": fd <= effective_cutoff,
                "days_margin": margin,
                "status": "timely" if margin >= 0 else "time_barred",
            }

        sol_result = {
            "sol_clock_start": sol_base_start.isoformat(),
            "discovery_rule_applied": sol_norm["discovery_date"] is not None,
            "nominal_untolled_sol_deadline": nominal_sol.isoformat(),
            "tolled_days_applied": sol_tolled_applied,
            "raw_tolled_sol_deadline": raw_sol_end.isoformat(),
            "sol_deadline": sol_deadline.isoformat(),
            "sol_roll_shift_days": sol_roll_shift,
            "repose_deadline": repose_deadline.isoformat() if repose_deadline else None,
            "repose_bar_binding": repose_binding,
            "effective_filing_deadline": effective_cutoff.isoformat(),
            "filing_analysis": filing_analysis,
        }

    result = {
        "jurisdiction": jurisdiction,
        "weekend_days": sorted(weekend_days),
        "trigger_date": trigger_date.isoformat(),
        "merged_tolling_union": [
            {"start_date": s.isoformat(), "end_date": e.isoformat(), "days": (e - s).days + 1}
            for s, e in merged_spans
        ],
        "tolling_summary": {
            "raw_interval_days_sum": raw_interval_days_sum,
            "merged_union_days": union_total_days,
            "overlap_deduplicated_days": overlap_deduplicated_days,
        },
        "stage_witnesses": stage_results,
        "final_chain_deadline": final_chain_deadline.isoformat(),
        "total_chain_calendar_days": total_chain_calendar_days,
        "statute_of_limitations_result": sol_result,
    }

    normalized_inputs = {
        "jurisdiction": jurisdiction,
        "weekend_days": sorted(weekend_days),
        "custom_holidays": [d.isoformat() for d in custom_holidays],
        "exclude_trigger_day": exclude_trigger,
        "roll_convention": roll_conv,
        "leap_day_policy": leap_policy,
        "trigger_date": trigger_date.isoformat(),
        "stages": stages_norm,
        "tolling_intervals": [
            {
                "name": iv["name"],
                "start_date": iv["start_date"],
                "end_date": iv["end_date"],
                "kind": iv["kind"],
                "cap_days": iv["cap_days"],
            }
            for iv in tolling_norm
        ],
        "tolling_cap_days": tolling_cap_days,
        "statute_of_limitations": sol_norm,
    }

    checks, residuals = _verify_calendar_certificate(normalized_inputs, result)
    return _seal_verified_response(
        "contract_deadline_and_limitations_calendar", normalized_inputs, result, checks, residuals
    )


def _verify_calendar_certificate(
    inputs: Mapping[str, Any],
    result: Mapping[str, Any],
) -> tuple[dict[str, bool], dict[str, Any]]:
    """Independent day-by-day verifier for contract deadlines, tolling union, and SoL/SoR."""
    jurisdiction = inputs["jurisdiction"]
    weekend_days = frozenset(inputs["weekend_days"])
    custom_hols = [date.fromisoformat(x) for x in inputs["custom_holidays"]]
    trig = date.fromisoformat(inputs["trigger_date"])

    # Determine full holiday span
    years = [trig.year]
    for sw in result["stage_witnesses"]:
        years.append(date.fromisoformat(sw["final_deadline"]).year)
    sol_res = result.get("statute_of_limitations_result")
    if sol_res:
        years.append(date.fromisoformat(sol_res["sol_clock_start"]).year)
        years.append(date.fromisoformat(sol_res["effective_filing_deadline"]).year)
    holidays = _build_holiday_map(jurisdiction, min(years), max(years) + 2, custom_hols)

    # 1. Verify merged tolling union is strictly disjoint, sorted, and matches raw date union
    merged = result["merged_tolling_union"]
    union_disjoint = True
    prev_end: date | None = None
    merged_dates: set[date] = set()
    for span in merged:
        s = date.fromisoformat(span["start_date"])
        e = date.fromisoformat(span["end_date"])
        if e < s or (e - s).days + 1 != span["days"]:
            union_disjoint = False
        if prev_end is not None and s <= prev_end:
            union_disjoint = False
        prev_end = e
        c = s
        while c <= e:
            merged_dates.add(c)
            c += timedelta(days=1)

    expected_union: set[date] = set()
    for iv in inputs["tolling_intervals"]:
        s = date.fromisoformat(iv["start_date"])
        e = date.fromisoformat(iv["end_date"])
        if iv["cap_days"] is not None:
            e = min(e, s + timedelta(days=iv["cap_days"] - 1))
        c = s
        while c <= e:
            expected_union.add(c)
            c += timedelta(days=1)
    tolling_union_exact = union_disjoint and (merged_dates == expected_union) and (
        len(merged_dates) == result["tolling_summary"]["merged_union_days"]
    )

    # 2. Independently walk EVERY stage day-by-day from start_date to raw_deadline and verify residual == 0
    max_stage_day_residual = 0
    chain_continuity_ok = True
    roll_business_day_ok = True
    tolling_cap = inputs.get("tolling_cap_days")
    expected_anchor = trig

    for st_in, sw in zip(inputs["stages"], result["stage_witnesses"]):
        st_start = date.fromisoformat(sw["start_date"])
        if st_start != expected_anchor:
            chain_continuity_ok = False
        raw_d = date.fromisoformat(sw["raw_deadline"])
        fin_d = date.fromisoformat(sw["final_deadline"])
        eff_start = st_start + timedelta(days=1) if st_in["exclude_trigger_day"] else st_start
        st_tolled = merged_dates if st_in["apply_tolling"] else set()

        if st_in["duration"] > 0:
            if st_in["count_mode"] == "business_days":
                # Recount active business days in [eff_start, raw_d]
                active_cnt = 0
                t_used = 0
                c = eff_start
                while c <= raw_d:
                    if c.weekday() not in weekend_days and c not in holidays:
                        if c in st_tolled and (tolling_cap is None or t_used < tolling_cap):
                            t_used += 1
                        else:
                            active_cnt += 1
                    c += timedelta(days=1)
                resid = abs(active_cnt - st_in["duration"])
                # Also verify raw_d itself was an active business day
                if not _is_business_day(raw_d, weekend_days, holidays):
                    resid += 1
                max_stage_day_residual = max(max_stage_day_residual, resid)
            elif st_in["count_mode"] == "calendar_days":
                active_cnt = 0
                t_used = 0
                c = eff_start
                while c <= raw_d:
                    if c in st_tolled and (tolling_cap is None or t_used < tolling_cap):
                        t_used += 1
                    else:
                        active_cnt += 1
                    c += timedelta(days=1)
                resid = abs(active_cnt - st_in["duration"])
                max_stage_day_residual = max(max_stage_day_residual, resid)
            else:
                tot_m = st_in["duration"] * 12 if st_in["count_mode"] == "years" else st_in["duration"]
                nom = _add_months_exact(st_start, tot_m, leap_day_policy=inputs["leap_day_policy"])
                exp_active = (nom - eff_start).days + 1
                active_cnt = 0
                t_used = 0
                c = eff_start
                while c <= raw_d:
                    if c in st_tolled and (tolling_cap is None or t_used < tolling_cap):
                        t_used += 1
                    else:
                        active_cnt += 1
                    c += timedelta(days=1)
                resid = abs(active_cnt - exp_active)
                max_stage_day_residual = max(max_stage_day_residual, resid)

        # Verify roll rule
        exp_fin, exp_shift = _roll_date(raw_d, st_in["roll_convention"], weekend_days, holidays)
        if exp_fin != fin_d or exp_shift != sw["roll_shift_days"]:
            roll_business_day_ok = False
        if st_in["roll_convention"] != "unadjusted" and not _is_business_day(fin_d, weekend_days, holidays):
            roll_business_day_ok = False
        expected_anchor = fin_d

    final_chain_ok = (
        date.fromisoformat(result["final_chain_deadline"]) == expected_anchor
        and result["total_chain_calendar_days"] == (expected_anchor - trig).days
    )

    # 3. Independently verify Statute of Limitations & Statute of Repose
    sol_ok = True
    sol_margin_residual = 0
    if inputs.get("statute_of_limitations") is not None:
        if sol_res is None:
            sol_ok = False
        else:
            sol_in = inputs["statute_of_limitations"]
            s_start = date.fromisoformat(sol_in["discovery_date"] or sol_in["accrual_date"])
            tot_m = sol_in["limitations_years"] * 12 + sol_in["limitations_months"]
            nom = _add_months_exact(s_start, tot_m, leap_day_policy=inputs["leap_day_policy"]) + timedelta(days=sol_in["limitations_days"])
            raw_sol = date.fromisoformat(sol_res["raw_tolled_sol_deadline"])
            sol_d = date.fromisoformat(sol_res["sol_deadline"])
            exp_sol_d, _ = _roll_date(raw_sol, sol_in["roll_convention"], weekend_days, holidays)
            if exp_sol_d != sol_d or nom.isoformat() != sol_res["nominal_untolled_sol_deadline"]:
                sol_ok = False
            # Recount active days from s_start + 1 to raw_sol
            sol_tolled_set = merged_dates if sol_in["apply_tolling"] else set()
            sol_cap = sol_in["sol_tolling_cap_days"]
            act_sol = 0
            t_used = 0
            c = s_start + timedelta(days=1)
            while c <= raw_sol:
                if c in sol_tolled_set and (sol_cap is None or t_used < sol_cap):
                    t_used += 1
                else:
                    act_sol += 1
                c += timedelta(days=1)
            if act_sol != (nom - s_start).days:
                sol_ok = False
                sol_margin_residual += abs(act_sol - (nom - s_start).days)
            eff_d = date.fromisoformat(sol_res["effective_filing_deadline"])
            if sol_in["repose_years"] is not None:
                rep_d = date.fromisoformat(sol_res["repose_deadline"])
                if eff_d != min(sol_d, rep_d):
                    sol_ok = False
            elif eff_d != sol_d:
                sol_ok = False
            if sol_in["filing_date"] is not None:
                fd = date.fromisoformat(sol_in["filing_date"])
                exp_margin = (eff_d - fd).days
                fa = sol_res["filing_analysis"]
                if fa["days_margin"] != exp_margin or fa["timely"] != (fd <= eff_d):
                    sol_ok = False
                    sol_margin_residual += abs(fa["days_margin"] - exp_margin)

    checks = {
        "tolling_interval_union_disjoint_and_exact": tolling_union_exact,
        "stage_day_by_day_recount_zero_residual": max_stage_day_residual == 0,
        "stage_chain_continuity_exact": chain_continuity_ok and final_chain_ok,
        "business_day_roll_convention_exact": roll_business_day_ok,
        "statute_of_limitations_and_repose_exact": sol_ok and sol_margin_residual == 0,
    }
    residuals = {
        "max_stage_day_count_residual": max_stage_day_residual,
        "sol_margin_residual_days": sol_margin_residual,
        "overlap_deduplicated_days": result["tolling_summary"]["overlap_deduplicated_days"],
    }
    return checks, residuals


# ---------------------------------------------------------------------------
# 5. Engine 3: Patent Claim Dependency DAG & Markush / Novelty Overlap Analyzer
# ---------------------------------------------------------------------------

_PATENT_ENTITY_DISCOUNTS: dict[str, Fraction] = {
    "large": Fraction(1, 1),
    "small": Fraction(2, 5),   # 60% statutory discount (UAIA 2022)
    "micro": Fraction(1, 5),   # 80% statutory discount (UAIA 2022)
}

_DEFAULT_USPTO_LARGE_FEES: dict[str, Fraction] = {
    "excess_total_claim_usd": Fraction(200, 1),
    "excess_independent_claim_usd": Fraction(600, 1),
    "multiple_dependent_surcharge_usd": Fraction(925, 1),
}

_ANTECEDENT_BOILERPLATE = frozenset({
    "method", "apparatus", "system", "device", "composition", "claim", "claims",
    "step", "steps", "group", "following", "invention", "present", "prior",
    "plurality", "set", "value", "values", "first", "second", "third",
})

_INTRO_RE = re.compile(
    r"\b(?:a|an|at least one|one or more|a plurality of|plurality of)\s+([a-z][a-z0-9_-]*(?:\s+[a-z][a-z0-9_-]*)?)",
    re.IGNORECASE,
)
_REF_RE = re.compile(
    r"\b(?:the|said)\s+([a-z][a-z0-9_-]*(?:\s+[a-z][a-z0-9_-]*)?)",
    re.IGNORECASE,
)
_STOP_TRAILING = frozenset({
    "of", "in", "on", "to", "for", "with", "from", "by", "that", "which", "wherein",
    "comprising", "having", "including", "selected", "is", "are", "be", "being",
    "and", "or", "at", "as", "into", "through", "configured", "coupled", "connected",
    "rotates", "feeds", "transmits", "receives", "stabilizes", "operates", "drives",
    "controls", "measures", "computes", "generates", "outputs", "stores", "sends",
    "detects", "monitors", "shields", "includes", "comprises", "provides", "moves",
    "executes", "performs", "produces", "has", "have",
})


def _extract_noun_term(raw_phrase: str) -> str | None:
    toks = [t.lower().strip(".,;:()") for t in raw_phrase.strip().split()]
    cleaned: list[str] = []
    for tok in toks:
        if not tok or tok in _STOP_TRAILING:
            break
        cleaned.append(tok)
    if not cleaned:
        return None
    term = " ".join(cleaned)
    if term in _ANTECEDENT_BOILERPLATE or cleaned[0] in _ANTECEDENT_BOILERPLATE:
        return None
    return term


def _extract_antecedent_terms_from_text(text: str) -> tuple[set[str], set[str]]:
    intro: set[str] = set()
    refs: set[str] = set()
    for m in _INTRO_RE.finditer(text):
        t = _extract_noun_term(m.group(1))
        if t:
            intro.add(t)
            if " " in t:
                intro.add(t.split()[-1])  # head noun also introduced
    for m in _REF_RE.finditer(text):
        t = _extract_noun_term(m.group(1))
        if t:
            refs.add(t)
    return intro, refs


def _default_patent_payload() -> dict[str, Any]:
    return {
        "entity_size": "small",
        "max_103_combination_size": 4,
        "claims": [
            {
                "claim_number": 1,
                "depends_on": [],
                "category": "apparatus",
                "elements": ["lidar_sensor", "kalman_estimator", "brake_actuator"],
                "markush_groups": {"housing_alloy": ["Al6061", "Ti6Al4V", "MgAZ31"]},
                "text": "An apparatus comprising a lidar sensor, a kalman estimator, and a brake actuator in a housing alloy, wherein the lidar sensor feeds the kalman estimator.",
                "introduced_terms": ["lidar sensor", "kalman estimator", "brake actuator", "housing alloy"],
                "referenced_terms": ["lidar sensor", "kalman estimator"],
            },
            {
                "claim_number": 2,
                "depends_on": [1],
                "category": "apparatus",
                "elements": ["thermal_shroud"],
                "markush_groups": {"housing_alloy": ["Al6061", "Ti6Al4V"]},
                "text": "The apparatus of claim 1, further comprising a thermal shroud shielding the lidar sensor.",
                "introduced_terms": ["thermal shroud"],
                "referenced_terms": ["lidar sensor"],
            },
            {
                "claim_number": 3,
                "depends_on": [1],
                "category": "apparatus",
                "elements": ["redundant_can_bus"],
                "markush_groups": {},
                "text": "The apparatus of claim 1, further comprising a redundant can bus coupled to the brake actuator.",
                "introduced_terms": ["redundant can bus"],
                "referenced_terms": ["brake actuator"],
            },
            {
                "claim_number": 4,
                "depends_on": [2, 3],
                "category": "apparatus",
                "elements": ["quantum_imu"],
                "markush_groups": {},
                "text": "The apparatus of claim 2 or 3, further comprising a quantum imu coupled to the kalman estimator.",
                "introduced_terms": ["quantum imu"],
                "referenced_terms": ["kalman estimator"],
            },
        ],
        "prior_art_references": [
            {
                "ref_id": "US_10123456_A",
                "disclosed_elements": ["lidar_sensor", "kalman_estimator", "brake_actuator"],
                "disclosed_markush": {"housing_alloy": ["Al6061"]},
            },
            {
                "ref_id": "EP_3456789_B",
                "disclosed_elements": ["thermal_shroud", "redundant_can_bus"],
                "disclosed_markush": {},
            },
            {
                "ref_id": "WO_2025_00999",
                "disclosed_elements": ["lidar_sensor", "thermal_shroud"],
                "disclosed_markush": {"housing_alloy": ["Steel304"]},
            },
        ],
    }


def _find_exact_min_set_cover(
    req_count: int,
    ref_masks: Sequence[tuple[str, int]],
    max_k: int,
) -> list[str] | None:
    """Exact minimum-cardinality set cover via iterative-deepening branch-and-bound over bitmasks."""
    full_mask = (1 << req_count) - 1
    if full_mask == 0:
        return []
    # Quick impossibility check
    union_all = 0
    for _, m in ref_masks:
        union_all |= m
    if union_all != full_mask:
        return None

    # Remove dominated / empty references (preserving lexicographic determinism)
    useful = [(rid, m) for rid, m in ref_masks if m != 0]
    filtered: list[tuple[str, int]] = []
    for i, (rid, m) in enumerate(useful):
        dominated = False
        for j, (rid2, m2) in enumerate(useful):
            if i != j and (m & m2) == m and (m2 != m or rid2 < rid):
                dominated = True
                break
        if not dominated:
            filtered.append((rid, m))
    # Sort descending by popcount, then ascending by ref_id
    filtered.sort(key=lambda item: (-item[1].bit_count(), item[0]))
    n_f = len(filtered)

    # Precompute suffix union masks for instant pruning
    suffix_union = [0] * (n_f + 1)
    for i in range(n_f - 1, -1, -1):
        suffix_union[i] = suffix_union[i + 1] | filtered[i][1]

    cap_k = min(max_k, n_f)
    for target_k in range(1, cap_k + 1):
        chosen: list[str] = []

        def _dfs(idx: int, covered: int, rem_k: int) -> bool:
            if covered == full_mask:
                return True
            if rem_k == 0 or idx >= n_f:
                return False
            if (covered | suffix_union[idx]) != full_mask:
                return False
            # Pick the uncovered requirement bit with fewest covering candidates (MRV heuristic)
            uncov = full_mask ^ covered
            # Upper bound check: even if next rem_k refs had max popcount
            max_gain = max((filtered[j][1] & uncov).bit_count() for j in range(idx, n_f))
            if max_gain == 0 or max_gain * rem_k < uncov.bit_count():
                return False
            for j in range(idx, n_f):
                rid, m = filtered[j]
                if (m & uncov) == 0:
                    continue
                chosen.append(rid)
                if _dfs(j + 1, covered | m, rem_k - 1):
                    return True
                chosen.pop()
            return False

        if _dfs(0, 0, target_k):
            return sorted(chosen)
    return None


def _detect_directed_cycles(adj: Mapping[int, Sequence[int]], nodes: Sequence[int]) -> list[list[int]]:
    """Deterministic Kahn + DFS cycle extraction returning explicit cycle witness paths."""
    indeg = {u: 0 for u in nodes}
    for u in nodes:
        for v in adj.get(u, []):
            if v in indeg:
                indeg[v] += 1
    q = deque(sorted(u for u, d in indeg.items() if d == 0))
    visited = 0
    while q:
        u = q.popleft()
        visited += 1
        for v in adj.get(u, []):
            if v in indeg:
                indeg[v] -= 1
                if indeg[v] == 0:
                    q.append(v)
    if visited == len(nodes):
        return []
    # Extract deterministic cycles via 3-color DFS
    color: dict[int, int] = {u: 0 for u in nodes}
    stack: list[int] = []
    pos_in_stack: dict[int, int] = {}
    cycles: list[list[int]] = []
    seen_sigs: set[tuple[int, ...]] = set()

    def _dfs(u: int) -> None:
        color[u] = 1
        pos_in_stack[u] = len(stack)
        stack.append(u)
        for v in sorted(adj.get(u, [])):
            if v not in color:
                continue
            if color[v] == 1:
                cyc = stack[pos_in_stack[v] :] + [v]
                core = cyc[:-1]
                m_idx = core.index(min(core))
                sig = tuple(core[m_idx:] + core[:m_idx])
                if sig not in seen_sigs:
                    seen_sigs.add(sig)
                    cycles.append(list(sig) + [sig[0]])
            elif color[v] == 0:
                _dfs(v)
        stack.pop()
        pos_in_stack.pop(u, None)
        color[u] = 2

    for u in sorted(nodes):
        if color[u] == 0:
            _dfs(u)
    return cycles


def solve_patent_claim_dag_and_prior_art(params: Mapping[str, Any]) -> dict[str, Any]:
    """Engine 3: Patent Claim Dependency DAG, Markush, Antecedent-Basis, USPTO Fees & 102/103 Cover."""
    allowed = frozenset({"claims", "prior_art_references", "entity_size", "fee_schedule", "max_103_combination_size"})
    _assert_allowed_keys(params, allowed, "patent_claim_dag_and_prior_art")
    base = _default_patent_payload()

    entity_size = _assert_strict_str(
        params.get("entity_size", base["entity_size"]),
        "entity_size",
        choices=("large", "small", "micro"),
        lower=True,
    )
    max_comb = _assert_strict_int(
        params.get("max_103_combination_size", base["max_103_combination_size"]),
        "max_103_combination_size",
        lo=1,
        hi=10,
    )

    fee_sched = dict(_DEFAULT_USPTO_LARGE_FEES)
    if "fee_schedule" in params and params["fee_schedule"] is not None:
        fs = params["fee_schedule"]
        if not isinstance(fs, Mapping):
            raise LegalOracleError("Parameter 'fee_schedule' must be an object.", code="INVALID_TYPE")
        _assert_allowed_keys(fs, frozenset(_DEFAULT_USPTO_LARGE_FEES.keys()), "fee_schedule")
        for fk, fv in fs.items():
            fee_sched[fk] = _parse_fraction(fv, f"fee_schedule.{fk}", lo=Fraction(0))

    raw_claims = params.get("claims", base["claims"])
    if not isinstance(raw_claims, list) or not raw_claims or len(raw_claims) > MAX_PATENT_CLAIMS:
        raise LegalOracleError(
            f"Parameter 'claims' must be a non-empty list (<= {MAX_PATENT_CLAIMS} claims).",
            code="INVALID_CLAIMS",
        )

    claims_norm: list[dict[str, Any]] = []
    claim_map: dict[int, dict[str, Any]] = {}
    for ci, rc in enumerate(raw_claims):
        if not isinstance(rc, Mapping):
            raise LegalOracleError(f"claims[{ci}] must be an object.", code="INVALID_TYPE")
        _assert_allowed_keys(
            rc,
            frozenset({
                "claim_number", "depends_on", "category", "elements", "markush_groups",
                "text", "introduced_terms", "referenced_terms",
            }),
            f"claims[{ci}]",
        )
        cnum = _assert_strict_int(rc.get("claim_number"), f"claims[{ci}].claim_number", lo=1, hi=10_000)
        if cnum in claim_map:
            raise LegalOracleError(f"Duplicate claim_number {cnum}.", code="DUPLICATE_CLAIM")
        raw_dep = rc.get("depends_on", [])
        if not isinstance(raw_dep, list):
            raise LegalOracleError(f"claims[{ci}].depends_on must be a list of claim numbers.", code="INVALID_TYPE")
        deps = sorted({_assert_strict_int(d, f"claims[{ci}].depends_on[]", lo=1, hi=10_000) for d in raw_dep})
        category = _assert_strict_str(
            rc.get("category", "apparatus"),
            f"claims[{ci}].category",
            choices=("apparatus", "method", "composition", "system", "crm", "process", "manufacture"),
            lower=True,
        )
        raw_elems = rc.get("elements", [])
        if not isinstance(raw_elems, list):
            raise LegalOracleError(f"claims[{ci}].elements must be a list.", code="INVALID_TYPE")
        elems = sorted({_assert_strict_str(e, f"claims[{ci}].elements[]", lower=True) for e in raw_elems})

        raw_mg = rc.get("markush_groups", {})
        if not isinstance(raw_mg, Mapping):
            raise LegalOracleError(f"claims[{ci}].markush_groups must be an object.", code="INVALID_TYPE")
        markush: dict[str, list[str]] = {}
        for gk, gv in raw_mg.items():
            gname = _assert_strict_str(gk, f"claims[{ci}].markush_groups.key", lower=True)
            if not isinstance(gv, list) or not gv:
                raise LegalOracleError(f"Markush group '{gname}' in claim {cnum} must be a non-empty list.", code="INVALID_MARKUSH")
            markush[gname] = sorted({_assert_strict_str(sp, f"claims[{ci}].markush_groups[{gname}][]") for sp in gv})

        text = str(rc.get("text", "")) if rc.get("text") is not None else ""
        intro_explicit = set()
        if "introduced_terms" in rc and rc["introduced_terms"] is not None:
            if not isinstance(rc["introduced_terms"], list):
                raise LegalOracleError(f"claims[{ci}].introduced_terms must be a list.", code="INVALID_TYPE")
            intro_explicit = {_assert_strict_str(t, f"claims[{ci}].introduced_terms[]", lower=True) for t in rc["introduced_terms"]}
        ref_explicit = set()
        if "referenced_terms" in rc and rc["referenced_terms"] is not None:
            if not isinstance(rc["referenced_terms"], list):
                raise LegalOracleError(f"claims[{ci}].referenced_terms must be a list.", code="INVALID_TYPE")
            ref_explicit = {_assert_strict_str(t, f"claims[{ci}].referenced_terms[]", lower=True) for t in rc["referenced_terms"]}

        intro_txt, ref_txt = _extract_antecedent_terms_from_text(text) if text else (set(), set())
        all_intro = sorted(intro_explicit | intro_txt)
        all_refs = sorted(ref_explicit | ref_txt)

        cn = {
            "claim_number": cnum,
            "depends_on": deps,
            "claim_type": "independent" if len(deps) == 0 else ("single_dependent" if len(deps) == 1 else "multiple_dependent"),
            "category": category,
            "elements": elems,
            "markush_groups": markush,
            "text": text,
            "introduced_terms": all_intro,
            "referenced_terms": all_refs,
        }
        claims_norm.append(cn)
        claim_map[cnum] = cn

    claims_norm.sort(key=lambda c: c["claim_number"])

    raw_refs = params.get("prior_art_references", base["prior_art_references"] if "claims" not in params else [])
    if not isinstance(raw_refs, list) or len(raw_refs) > MAX_PRIOR_ART_REFS:
        raise LegalOracleError(f"Parameter 'prior_art_references' must be a list (<= {MAX_PRIOR_ART_REFS}).", code="INVALID_TYPE")
    refs_norm: list[dict[str, Any]] = []
    seen_ref_ids: set[str] = set()
    for ri, rr in enumerate(raw_refs):
        if not isinstance(rr, Mapping):
            raise LegalOracleError(f"prior_art_references[{ri}] must be an object.", code="INVALID_TYPE")
        _assert_allowed_keys(rr, frozenset({"ref_id", "disclosed_elements", "disclosed_markush"}), f"prior_art_references[{ri}]")
        rid = _assert_strict_str(rr.get("ref_id"), f"prior_art_references[{ri}].ref_id")
        if rid in seen_ref_ids:
            raise LegalOracleError(f"Duplicate prior_art ref_id {rid!r}.", code="DUPLICATE_REF")
        seen_ref_ids.add(rid)
        d_elems = sorted({_assert_strict_str(e, f"prior_art_references[{ri}].disclosed_elements[]", lower=True) for e in rr.get("disclosed_elements", [])})
        d_mg_raw = rr.get("disclosed_markush", {})
        if not isinstance(d_mg_raw, Mapping):
            raise LegalOracleError(f"prior_art_references[{ri}].disclosed_markush must be an object.", code="INVALID_TYPE")
        d_mg: dict[str, list[str]] = {}
        for gk, gv in d_mg_raw.items():
            gname = _assert_strict_str(gk, f"prior_art_references[{ri}].disclosed_markush.key", lower=True)
            if not isinstance(gv, list):
                raise LegalOracleError(f"prior_art_references[{ri}].disclosed_markush[{gname}] must be a list.", code="INVALID_TYPE")
            d_mg[gname] = sorted({_assert_strict_str(sp, f"prior_art_references[{ri}].disclosed_markush[{gname}][]") for sp in gv})
        refs_norm.append({
            "ref_id": rid,
            "disclosed_elements": d_elems,
            "disclosed_markush": d_mg,
        })

    # 1. DAG structural validation
    missing_parent_refs: list[dict[str, int]] = []
    self_dependencies: list[int] = []
    mdc_on_mdc_violations: list[dict[str, Any]] = []
    category_mismatches: list[dict[str, Any]] = []
    children_adj: dict[int, list[int]] = {c["claim_number"]: [] for c in claims_norm}

    for c in claims_norm:
        cn = c["claim_number"]
        for p in c["depends_on"]:
            if p == cn:
                self_dependencies.append(cn)
            if p not in claim_map:
                missing_parent_refs.append({"claim_number": cn, "missing_parent": p})
            else:
                children_adj[p].append(cn)
                parent_obj = claim_map[p]
                if c["claim_type"] == "multiple_dependent" and parent_obj["claim_type"] == "multiple_dependent":
                    mdc_on_mdc_violations.append({
                        "claim_number": cn,
                        "parent_mdc": p,
                        "statute": "35_USC_112e",
                        "reason": "A multiple dependent claim shall not serve as a basis for any other multiple dependent claim.",
                    })
                if c["category"] != parent_obj["category"]:
                    category_mismatches.append({
                        "claim_number": cn,
                        "claim_category": c["category"],
                        "parent_claim": p,
                        "parent_category": parent_obj["category"],
                    })

    all_nums = [c["claim_number"] for c in claims_norm]
    cycles = _detect_directed_cycles(children_adj, all_nums)
    dag_is_acyclic = (len(cycles) == 0) and (len(self_dependencies) == 0) and (len(missing_parent_refs) == 0)

    # Topological ordering & branch expansion (only when acyclic)
    topo_order: list[int] = []
    claim_analyses: list[dict[str, Any]] = []
    markush_broadening_violations: list[dict[str, Any]] = []
    antecedent_basis_violations: list[dict[str, Any]] = []
    multiplicity_by_claim: dict[int, int] = {}
    prior_art_analysis: list[dict[str, Any]] = []

    if dag_is_acyclic:
        indeg = {c["claim_number"]: len(c["depends_on"]) for c in claims_norm}
        q = deque(sorted(k for k, d in indeg.items() if d == 0))
        while q:
            u = q.popleft()
            topo_order.append(u)
            for v in sorted(children_adj[u]):
                indeg[v] -= 1
                if indeg[v] == 0:
                    q.append(v)

        # Each claim expands to 1+ concrete branches:
        # branch = {"branch_id": str, "elements": set[str], "markush": dict[str, set[str]], "introduced": set[str], "depth": int}
        branches_by_claim: dict[int, list[dict[str, Any]]] = {}

        for cnum in topo_order:
            c = claim_map[cnum]
            deps = c["depends_on"]
            if not deps:
                multiplicity_by_claim[cnum] = 1
                b_list = [{
                    "branch_id": f"C{cnum}",
                    "elements": set(c["elements"]),
                    "markush": {k: set(v) for k, v in c["markush_groups"].items()},
                    "introduced": set(c["introduced_terms"]),
                    "depth": 0,
                }]
            else:
                multiplicity_by_claim[cnum] = sum(multiplicity_by_claim[p] for p in deps)
                b_list = []
                for p in deps:
                    for pb in branches_by_claim[p]:
                        new_elems = set(pb["elements"]) | set(c["elements"])
                        new_mg = {k: set(v) for k, v in pb["markush"].items()}
                        for gk, gvals in c["markush_groups"].items():
                            gset = set(gvals)
                            if gk in new_mg:
                                extra_sp = sorted(gset - new_mg[gk])
                                if extra_sp:
                                    markush_broadening_violations.append({
                                        "claim_number": cnum,
                                        "parent_branch": pb["branch_id"],
                                        "markush_group": gk,
                                        "unauthorized_species": extra_sp,
                                        "statute": "35_USC_112d",
                                    })
                                new_mg[gk] = new_mg[gk] & gset
                            else:
                                new_mg[gk] = gset
                        new_intro = set(pb["introduced"]) | set(c["introduced_terms"])
                        b_list.append({
                            "branch_id": f"{pb['branch_id']}->C{cnum}",
                            "elements": new_elems,
                            "markush": new_mg,
                            "introduced": new_intro,
                            "depth": pb["depth"] + 1,
                        })
            branches_by_claim[cnum] = b_list

            # Antecedent-basis check across every branch of this claim
            for b in b_list:
                for ref_term in c["referenced_terms"]:
                    if ref_term not in b["introduced"]:
                        # Also check singular/plural stem match
                        singular = ref_term[:-1] if ref_term.endswith("s") and len(ref_term) > 3 else ref_term
                        head = ref_term.split()[-1]
                        if singular not in b["introduced"] and head not in b["introduced"]:
                            antecedent_basis_violations.append({
                                "claim_number": cnum,
                                "branch_id": b["branch_id"],
                                "missing_antecedent_term": ref_term,
                                "statute": "35_USC_112b",
                            })

            # Markush species Cartesian count across branches
            branch_summaries = []
            total_species = 0
            for b in b_list:
                sp_count = math.prod(len(v) for v in b["markush"].values()) if b["markush"] else 1
                total_species += sp_count
                branch_summaries.append({
                    "branch_id": b["branch_id"],
                    "depth": b["depth"],
                    "effective_elements": sorted(b["elements"]),
                    "effective_markush": {k: sorted(v) for k, v in sorted(b["markush"].items())},
                    "markush_species_count": sp_count,
                })

            claim_analyses.append({
                "claim_number": cnum,
                "claim_type": c["claim_type"],
                "depends_on": deps,
                "statutory_multiplicity": multiplicity_by_claim[cnum],
                "max_dependency_depth": max(b["depth"] for b in b_list),
                "total_markush_species": total_species,
                "branches": branch_summaries,
            })

            # Prior-Art § 102 Anticipation & § 103 Minimum Set Cover per branch
            branch_pa_results: list[dict[str, Any]] = []
            for b in b_list:
                reqs: list[tuple[str, str]] = [("elem", e) for e in sorted(b["elements"])] + [
                    ("markush", g) for g in sorted(b["markush"].keys())
                ]
                req_count = len(reqs)
                ref_masks: list[tuple[str, int]] = []
                ref_witness_detail: dict[str, dict[str, Any]] = {}
                for r in refs_norm:
                    r_elems = set(r["disclosed_elements"])
                    r_mg = r["disclosed_markush"]
                    mask = 0
                    matched_markush: dict[str, list[str]] = {}
                    for bit_i, (rkind, rkey) in enumerate(reqs):
                        if rkind == "elem":
                            if rkey in r_elems:
                                mask |= (1 << bit_i)
                        else:
                            overlap = sorted(set(r_mg.get(rkey, [])) & b["markush"][rkey])
                            if overlap:
                                mask |= (1 << bit_i)
                                matched_markush[rkey] = overlap
                    ref_masks.append((r["ref_id"], mask))
                    ref_witness_detail[r["ref_id"]] = {"mask": mask, "matched_markush": matched_markush}

                full_mask = (1 << req_count) - 1
                anticipating_102 = sorted(rid for rid, m in ref_masks if m == full_mask)
                min_cover_refs = _find_exact_min_set_cover(req_count, ref_masks, max_comb)

                # Build element-by-element witness mapping
                elem_witness: dict[str, Any] = {}
                missing_reqs: list[str] = []
                if min_cover_refs is not None:
                    for bit_i, (rkind, rkey) in enumerate(reqs):
                        label = rkey if rkind == "elem" else f"markush:{rkey}"
                        for rid in min_cover_refs:
                            if ref_witness_detail[rid]["mask"] & (1 << bit_i):
                                if rkind == "elem":
                                    elem_witness[label] = {"ref_id": rid}
                                else:
                                    elem_witness[label] = {
                                        "ref_id": rid,
                                        "anticipating_species": ref_witness_detail[rid]["matched_markush"][rkey],
                                    }
                                break
                else:
                    union_all = 0
                    for _, m in ref_masks:
                        union_all |= m
                    for bit_i, (rkind, rkey) in enumerate(reqs):
                        if not (union_all & (1 << bit_i)):
                            missing_reqs.append(rkey if rkind == "elem" else f"markush:{rkey}")

                if anticipating_102:
                    patentability_status = "anticipated_35_USC_102"
                elif min_cover_refs is not None:
                    patentability_status = "obviousness_combination_35_USC_103"
                else:
                    patentability_status = "novel_and_nonobvious_over_cited_art"

                branch_pa_results.append({
                    "branch_id": b["branch_id"],
                    "requirement_count": req_count,
                    "status": patentability_status,
                    "anticipated_102_by": anticipating_102,
                    "min_103_cover_refs": min_cover_refs,
                    "min_103_cover_size": len(min_cover_refs) if min_cover_refs is not None else None,
                    "element_witness_map": elem_witness,
                    "uncovered_novel_requirements": missing_reqs,
                })

            prior_art_analysis.append({
                "claim_number": cnum,
                "any_branch_anticipated_102": any(len(bp["anticipated_102_by"]) > 0 for bp in branch_pa_results),
                "any_branch_covered_103": any(bp["min_103_cover_refs"] is not None for bp in branch_pa_results),
                "branches": branch_pa_results,
            })

    # 2. Exact USPTO Statutory Fee Calculation in Fraction
    independent_count = sum(1 for c in claims_norm if c["claim_type"] == "independent")
    has_mdc = any(c["claim_type"] == "multiple_dependent" for c in claims_norm)
    total_statutory_claims = sum(multiplicity_by_claim.values()) if dag_is_acyclic else len(claims_norm)
    excess_total = max(0, total_statutory_claims - 20)
    excess_indep = max(0, independent_count - 3)
    disc = _PATENT_ENTITY_DISCOUNTS[entity_size]

    excess_total_fee = Fraction(excess_total, 1) * fee_sched["excess_total_claim_usd"] * disc
    excess_indep_fee = Fraction(excess_indep, 1) * fee_sched["excess_independent_claim_usd"] * disc
    mdc_fee = (fee_sched["multiple_dependent_surcharge_usd"] * disc) if has_mdc else Fraction(0, 1)
    total_claim_fees = excess_total_fee + excess_indep_fee + mdc_fee

    statutory_fees = {
        "entity_size": entity_size,
        "entity_multiplier": _frac_str(disc),
        "raw_claim_count": len(claims_norm),
        "total_statutory_claim_count": total_statutory_claims,
        "independent_claim_count": independent_count,
        "excess_total_claims": excess_total,
        "excess_independent_claims": excess_indep,
        "has_multiple_dependent_claim": has_mdc,
        "excess_total_fee_usd": _frac_summary(excess_total_fee, places=2),
        "excess_independent_fee_usd": _frac_summary(excess_indep_fee, places=2),
        "multiple_dependent_surcharge_usd": _frac_summary(mdc_fee, places=2),
        "total_claim_fees_usd": _frac_summary(total_claim_fees, places=2),
    }

    dag_valid = (
        dag_is_acyclic
        and len(mdc_on_mdc_violations) == 0
        and len(markush_broadening_violations) == 0
        and len(antecedent_basis_violations) == 0
    )

    result = {
        "dag_is_acyclic": dag_is_acyclic,
        "dag_statutorily_valid": dag_valid,
        "topological_order": topo_order,
        "cycles_detected": cycles,
        "self_dependencies": sorted(self_dependencies),
        "missing_parent_refs": missing_parent_refs,
        "mdc_on_mdc_violations": mdc_on_mdc_violations,
        "category_mismatches": category_mismatches,
        "markush_broadening_violations": markush_broadening_violations,
        "antecedent_basis_violations": antecedent_basis_violations,
        "claim_analyses": claim_analyses,
        "statutory_fees": statutory_fees,
        "prior_art_analysis": prior_art_analysis,
    }

    normalized_inputs = {
        "entity_size": entity_size,
        "max_103_combination_size": max_comb,
        "fee_schedule": {k: _frac_str(v) for k, v in fee_sched.items()},
        "claims": claims_norm,
        "prior_art_references": refs_norm,
    }

    checks, residuals = _verify_patent_certificate(normalized_inputs, result)
    return _seal_verified_response(
        "patent_claim_dag_and_prior_art", normalized_inputs, result, checks, residuals
    )


def _verify_patent_certificate(
    inputs: Mapping[str, Any],
    result: Mapping[str, Any],
) -> tuple[dict[str, bool], dict[str, Any]]:
    """Independent verifier for Patent DAG, USPTO exact Fraction fees, and 102/103 minimal cover."""
    claims = inputs["claims"]
    claim_map = {c["claim_number"]: c for c in claims}
    refs_map = {r["ref_id"]: r for r in inputs["prior_art_references"]}
    fee_sched = {k: _parse_fraction(v, k) for k, v in inputs["fee_schedule"].items()}
    disc = _PATENT_ENTITY_DISCOUNTS[inputs["entity_size"]]

    # 1. Verify topological order OR cycle witnesses
    topo_ok = True
    if result["dag_is_acyclic"]:
        topo = result["topological_order"]
        pos = {cnum: idx for idx, cnum in enumerate(topo)}
        if len(pos) != len(claims):
            topo_ok = False
        else:
            for c in claims:
                for p in c["depends_on"]:
                    if p not in pos or pos[p] >= pos[c["claim_number"]]:
                        topo_ok = False
    else:
        # Must witness at least one cycle, self-loop, or missing parent
        has_defect = bool(result["cycles_detected"] or result["self_dependencies"] or result["missing_parent_refs"])
        # Verify every reported cycle actually follows valid depends_on edges
        cyc_valid = True
        for cyc in result["cycles_detected"]:
            if len(cyc) < 2 or cyc[0] != cyc[-1]:
                cyc_valid = False
            else:
                for i in range(len(cyc) - 1):
                    # edge u -> v in children_adj means v depends on u
                    u, v = cyc[i], cyc[i + 1]
                    if v not in claim_map or u not in claim_map[v]["depends_on"]:
                        cyc_valid = False
        topo_ok = has_defect and cyc_valid

    # 2. Independently verify USPTO exact Fraction fee arithmetic
    sf = result["statutory_fees"]
    mult_sum = sum(ca["statutory_multiplicity"] for ca in result["claim_analyses"]) if result["dag_is_acyclic"] else len(claims)
    indep_cnt = sum(1 for c in claims if len(c["depends_on"]) == 0)
    has_mdc = any(len(c["depends_on"]) >= 2 for c in claims)
    exp_et = Fraction(max(0, mult_sum - 20), 1) * fee_sched["excess_total_claim_usd"] * disc
    exp_ei = Fraction(max(0, indep_cnt - 3), 1) * fee_sched["excess_independent_claim_usd"] * disc
    exp_mdc = (fee_sched["multiple_dependent_surcharge_usd"] * disc) if has_mdc else Fraction(0, 1)
    exp_total = exp_et + exp_ei + exp_mdc
    rep_total = _parse_fraction(sf["total_claim_fees_usd"]["exact"], "total_claim_fees_usd")
    fee_resid = abs(rep_total - exp_total)
    fee_ok = (
        fee_resid == 0
        and sf["total_statutory_claim_count"] == mult_sum
        and sf["independent_claim_count"] == indep_cnt
        and sf["has_multiple_dependent_claim"] == has_mdc
    )

    # 3. Independently verify EVERY § 102 anticipation & § 103 minimal cover witness (soundness + strict minimality!)
    prior_art_ok = True
    ca_by_num = {ca["claim_number"]: ca for ca in result["claim_analyses"]}
    for pa in result["prior_art_analysis"]:
        ca = ca_by_num.get(pa["claim_number"])
        if ca is None:
            prior_art_ok = False
            break
        b_map = {b["branch_id"]: b for b in ca["branches"]}
        for bp in pa["branches"]:
            b = b_map.get(bp["branch_id"])
            if b is None:
                prior_art_ok = False
                break
            req_elems = set(b["effective_elements"])
            req_mg = {k: set(v) for k, v in b["effective_markush"].items()}

            def _refs_cover_branch(ref_ids: Sequence[str]) -> bool:
                cov_e: set[str] = set()
                cov_g: set[str] = set()
                for rid in ref_ids:
                    r = refs_map.get(rid)
                    if r is None:
                        return False
                    cov_e.update(r["disclosed_elements"])
                    for gk, gset in req_mg.items():
                        if set(r["disclosed_markush"].get(gk, [])) & gset:
                            cov_g.add(gk)
                return req_elems.issubset(cov_e) and set(req_mg.keys()).issubset(cov_g)

            # Verify every 102 anticipating reference really covers 100% alone
            for rid in bp["anticipated_102_by"]:
                if not _refs_cover_branch([rid]):
                    prior_art_ok = False
            # Verify 103 minimal cover is sound AND strictly minimal (no strict subset covers!)
            cover = bp["min_103_cover_refs"]
            if cover is not None:
                if not _refs_cover_branch(cover):
                    prior_art_ok = False
                if len(cover) > 1:
                    for rem_idx in range(len(cover)):
                        sub = cover[:rem_idx] + cover[rem_idx + 1 :]
                        if _refs_cover_branch(sub):
                            prior_art_ok = False  # Not minimal!
                if bp["min_103_cover_size"] != len(cover):
                    prior_art_ok = False
            else:
                # If no cover found and max_comb >= len(refs), verify full ref set genuinely fails to cover
                if inputs["max_103_combination_size"] >= len(refs_map) and _refs_cover_branch(list(refs_map.keys())):
                    prior_art_ok = False

    # 4. Independently verify MDC-on-MDC 35 U.S.C. 112(e) count
    exp_mdc_viols = {
        (c["claim_number"], p)
        for c in claims
        if len(c["depends_on"]) >= 2
        for p in c["depends_on"]
        if p in claim_map and len(claim_map[p]["depends_on"]) >= 2
    }
    rep_mdc_viols = {(v["claim_number"], v["parent_mdc"]) for v in result["mdc_on_mdc_violations"]}
    mdc_ok = exp_mdc_viols == rep_mdc_viols

    checks = {
        "claim_dag_topology_or_cycle_witness_exact": topo_ok,
        "uspto_statutory_multiplicity_and_exact_fraction_fees": fee_ok,
        "prior_art_102_and_103_minimal_cover_sound_and_minimal": prior_art_ok,
        "statute_112e_mdc_on_mdc_audit_exact": mdc_ok,
    }
    residuals = {
        "statutory_fee_exact_fraction_residual": _frac_str(fee_resid),
        "total_statutory_claims": mult_sum,
        "cycle_count": len(result["cycles_detected"]),
        "antecedent_basis_violation_count": len(result["antecedent_basis_violations"]),
    }
    return checks, residuals


# ---------------------------------------------------------------------------
# 6. Engine 4: Exact Rational (Fraction) Cap-Table, Waterfall & Anti-Dilution
# ---------------------------------------------------------------------------

_ANTI_DILUTION_MODES = (
    "none",
    "broad_based_weighted_average",
    "narrow_based_weighted_average",
    "full_ratchet",
)


def _solve_residual_waterfill_exact(
    residual: Fraction,
    uncapped_shares: Mapping[str, Fraction],
    capped_items: Mapping[str, tuple[Fraction, Fraction]],  # name -> (shares, headroom)
    option_items: Mapping[str, tuple[Fraction, Fraction]],  # name -> (shares, strike)
) -> tuple[dict[str, Fraction], Fraction]:
    """Solve F(p) = sum_u C_u*p + sum_b min(H_b, C_b*p) + sum_o C_o*max(0, p - X_o) == residual exactly in Fraction."""
    payouts: dict[str, Fraction] = {k: Fraction(0) for k in set(uncapped_shares) | set(capped_items) | set(option_items)}
    if residual <= 0:
        return payouts, Fraction(0)

    def _eval_f(p: Fraction) -> Fraction:
        tot = Fraction(0)
        for c in uncapped_shares.values():
            tot += c * p
        for c, h in capped_items.values():
            tot += min(h, c * p)
        for c, x in option_items.values():
            if p > x:
                tot += c * (p - x)
        return tot

    # Collect sorted exact Fraction breakpoints
    knots_set: set[Fraction] = {Fraction(0)}
    for c, h in capped_items.values():
        if c > 0 and h > 0:
            knots_set.add(h / c)
    for c, x in option_items.values():
        if c > 0 and x >= 0:
            knots_set.add(x)
    knots = sorted(knots_set)

    # Find unique bracket [k_lo, k_hi] where F(k_lo) <= residual <= F(k_hi)
    p_star: Fraction | None = None
    for i in range(len(knots)):
        k_lo = knots[i]
        f_lo = _eval_f(k_lo)
        if f_lo == residual:
            p_star = k_lo
            break
        # Slope strictly above k_lo (inside (k_lo, k_hi))
        slope = sum(uncapped_shares.values(), Fraction(0))
        for c, h in capped_items.values():
            if c > 0 and h > c * k_lo:
                slope += c
        for c, x in option_items.values():
            if c > 0 and k_lo >= x:
                slope += c
        if i + 1 < len(knots):
            k_hi = knots[i + 1]
            f_hi = _eval_f(k_hi)
            if f_lo < residual <= f_hi:
                if slope <= 0:
                    raise LegalOracleError("Zero waterfilling slope inside residual bracket.", code="WATERFALL_SINGULAR")
                p_star = k_lo + (residual - f_lo) / slope
                break
        else:
            if slope <= 0:
                # All participants capped and no uncapped shares exist: distribute remaining excess pro-rata across capped shares
                tot_cap_sh = sum((c for c, _ in capped_items.values()), Fraction(0))
                if tot_cap_sh <= 0:
                    raise LegalOracleError("No residual share claimants available to receive proceeds.", code="WATERFALL_NO_CLAIMANTS")
                for k, (c, h) in capped_items.items():
                    payouts[k] = h + (residual - f_lo) * (c / tot_cap_sh)
                return payouts, k_lo
            p_star = k_lo + (residual - f_lo) / slope
            break

    if p_star is None:
        p_star = Fraction(0)

    for k, c in uncapped_shares.items():
        payouts[k] = c * p_star
    for k, (c, h) in capped_items.items():
        payouts[k] = min(h, c * p_star)
    for k, (c, x) in option_items.items():
        payouts[k] = c * (p_star - x) if p_star > x else Fraction(0)
    return payouts, p_star


def _evaluate_waterfall_exact(
    classes: Sequence[dict[str, Any]],
    exit_proceeds: Fraction,
    convert_set: frozenset[str],
) -> tuple[dict[str, dict[str, Fraction]], Fraction]:
    """Evaluate exact multi-tier liquidation waterfall for a fixed preferred conversion set."""
    pref_paid: dict[str, Fraction] = {c["name"]: Fraction(0) for c in classes}
    resid_paid: dict[str, Fraction] = {c["name"]: Fraction(0) for c in classes}

    remaining = exit_proceeds

    # Phase 1: Seniority-tier liquidation preferences (lower tier number = more senior; equal tier = pari passu)
    tiers: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for c in classes:
        if c["security_type"] == "preferred" and c["name"] not in convert_set:
            tiers[c["seniority_tier"]].append(c)

    for tier_num in sorted(tiers.keys()):
        if remaining <= 0:
            break
        tier_classes = tiers[tier_num]
        claims = {c["name"]: c["pref_claim_frac"] for c in tier_classes}
        tier_total = sum(claims.values(), Fraction(0))
        if tier_total <= 0:
            continue
        if remaining >= tier_total:
            for nm, cl in claims.items():
                pref_paid[nm] = cl
            remaining -= tier_total
        else:
            for nm, cl in claims.items():
                pref_paid[nm] = remaining * (cl / tier_total)
            remaining = Fraction(0)

    # Phase 2: Residual distribution via exact piecewise-linear waterfilling
    clearing_p = Fraction(0)
    if remaining > 0:
        uncapped: dict[str, Fraction] = {}
        capped: dict[str, tuple[Fraction, Fraction]] = {}
        options: dict[str, tuple[Fraction, Fraction]] = {}
        for c in classes:
            nm = c["name"]
            st = c["security_type"]
            if st == "common":
                uncapped[nm] = c["shares_frac"]
            elif st == "options":
                options[nm] = (c["shares_frac"], c["strike_price_frac"])
            elif st == "preferred":
                conv_sh = c["as_converted_shares_frac"]
                if nm in convert_set:
                    uncapped[nm] = conv_sh
                elif c["participating"]:
                    cap_amt = c["cap_amount_frac"]
                    if cap_amt is None:
                        uncapped[nm] = conv_sh
                    else:
                        headroom = max(Fraction(0), cap_amt - pref_paid[nm])
                        capped[nm] = (conv_sh, headroom)
        if uncapped or capped or options:
            r_map, clearing_p = _solve_residual_waterfill_exact(remaining, uncapped, capped, options)
            for nm, val in r_map.items():
                resid_paid[nm] = val
        else:
            # Edge case: only non-participating non-converting preferred exist with excess proceeds
            non_conv = [c for c in classes if c["security_type"] == "preferred" and c["name"] not in convert_set]
            tot_sh = sum((c["as_converted_shares_frac"] for c in non_conv), Fraction(0))
            if tot_sh > 0:
                for c in non_conv:
                    resid_paid[c["name"]] = remaining * (c["as_converted_shares_frac"] / tot_sh)

    breakdown: dict[str, dict[str, Fraction]] = {}
    for c in classes:
        nm = c["name"]
        tot = pref_paid[nm] + resid_paid[nm]
        breakdown[nm] = {
            "preference_payout": pref_paid[nm],
            "residual_payout": resid_paid[nm],
            "total_payout": tot,
        }
    return breakdown, clearing_p


def _solve_nash_conversion_equilibrium(
    classes: Sequence[dict[str, Any]],
    exit_proceeds: Fraction,
) -> tuple[frozenset[str], dict[str, dict[str, Fraction]], Fraction]:
    """Find exact rational Nash equilibrium conversion set across all convertible preferred classes."""
    convertible = [
        c for c in classes
        if c["security_type"] == "preferred"
        and ((not c["participating"]) or (c["cap_amount_frac"] is not None))
    ]
    if not convertible:
        bd, cp = _evaluate_waterfall_exact(classes, exit_proceeds, frozenset())
        return frozenset(), bd, cp

    conv_names = [c["name"] for c in convertible]

    def _is_nash(cset: frozenset[str]) -> tuple[bool, dict[str, dict[str, Fraction]], Fraction]:
        bd, cp = _evaluate_waterfall_exact(classes, exit_proceeds, cset)
        for nm in conv_names:
            cur_pay = bd[nm]["total_payout"]
            flipped = (cset - {nm}) if nm in cset else (cset | {nm})
            bd_flip, _ = _evaluate_waterfall_exact(classes, exit_proceeds, flipped)
            if bd_flip[nm]["total_payout"] > cur_pay:
                return False, bd, cp
        return True, bd, cp

    # Sort convertible classes ascending by effective conversion break-even ratio (threshold_amt / as_converted_shares)
    def _threshold_ratio(c: dict[str, Any]) -> Fraction:
        amt = c["cap_amount_frac"] if (c["participating"] and c["cap_amount_frac"] is not None) else c["pref_claim_frac"]
        sh = c["as_converted_shares_frac"]
        return amt / sh if sh > 0 else Fraction(10**18, 1)

    ordered = sorted(convertible, key=lambda c: (_threshold_ratio(c), -c["seniority_tier"], c["name"]))

    # 1. Test monotone prefixes first (covers nearly all real cap tables in O(k) evaluations)
    for k in range(len(ordered) + 1):
        cand = frozenset(c["name"] for c in ordered[:k])
        ok_n, bd, cp = _is_nash(cand)
        if ok_n:
            return cand, bd, cp

    # 2. Best-response fixed-point iteration
    cur_set: set[str] = set()
    for _ in range(len(conv_names) * 4 + 10):
        bd, cp = _evaluate_waterfall_exact(classes, exit_proceeds, frozenset(cur_set))
        changed = False
        for c in ordered:
            nm = c["name"]
            cur_pay = bd[nm]["total_payout"]
            alt_set = (cur_set - {nm}) if nm in cur_set else (cur_set | {nm})
            bd_alt, _ = _evaluate_waterfall_exact(classes, exit_proceeds, frozenset(alt_set))
            if bd_alt[nm]["total_payout"] > cur_pay:
                cur_set = alt_set
                changed = True
                break
        if not changed:
            ok_n, bd, cp = _is_nash(frozenset(cur_set))
            if ok_n:
                return frozenset(cur_set), bd, cp

    # 3. Exhaustive subset search fallback (k <= 12 -> <= 4096 subsets, deterministic tie-break by max total preferred conversion)
    for r in range(len(conv_names) + 1):
        for comb in itertools.combinations(conv_names, r):
            cand = frozenset(comb)
            ok_n, bd, cp = _is_nash(cand)
            if ok_n:
                return cand, bd, cp

    bd, cp = _evaluate_waterfall_exact(classes, exit_proceeds, frozenset(cur_set))
    return frozenset(cur_set), bd, cp


def _compute_exact_waterfall_breakpoints(classes: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Compute exact Fraction liquidation waterfall inflection/conversion breakpoints."""
    breakpoints: list[dict[str, Any]] = []

    # 1. Cumulative seniority tier exhaustion points (assuming no conversions yet)
    tiers: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for c in classes:
        if c["security_type"] == "preferred":
            tiers[c["seniority_tier"]].append(c)
    cum_pref = Fraction(0)
    for t in sorted(tiers.keys()):
        t_sum = sum((c["pref_claim_frac"] for c in tiers[t]), Fraction(0))
        cum_pref += t_sum
        breakpoints.append({
            "event": f"tier_{t}_preference_satisfied",
            "exit_proceeds": _frac_summary(cum_pref, places=2),
            "classes": sorted(c["name"] for c in tiers[t]),
        })

    # 2. Exact conversion threshold exit value per convertible preferred class (holding junior/equal as equilibrium)
    # Using exact piecewise-linear secant/exact-solve on g(E) = payout_convert(E) - payout_stay(E) == 0
    convertible = [
        c for c in classes
        if c["security_type"] == "preferred"
        and ((not c["participating"]) or (c["cap_amount_frac"] is not None))
    ]
    for c in convertible:
        nm = c["name"]
        # Bracket E in [0, E_hi] where class flips from stay -> convert in full Nash equilibrium
        lo_e = Fraction(0)
        hi_e = max(cum_pref * 2, Fraction(1_000_000, 1))
        for _ in range(30):
            cset, _, _ = _solve_nash_conversion_equilibrium(classes, hi_e)
            if nm in cset:
                break
            hi_e *= 2
        cset_hi, _, _ = _solve_nash_conversion_equilibrium(classes, hi_e)
        if nm in cset_hi:
            # Narrow bracket via binary search until the same regime holds on both sides, then solve linear intersection EXACTLY!
            a_e, b_e = lo_e, hi_e
            for _ in range(40):
                mid = (a_e + b_e) / 2
                cset_m, _, _ = _solve_nash_conversion_equilibrium(classes, mid)
                if nm in cset_m:
                    b_e = mid
                else:
                    a_e = mid
            # Extract exact linear slope & intercept of stay vs convert on [a_e, b_e] using exact Fraction secants
            cset_lo, _, _ = _solve_nash_conversion_equilibrium(classes, a_e)
            cset_stay = cset_lo - {nm}
            cset_conv = cset_stay | {nm}
            eps = (b_e - a_e) / 4 if b_e > a_e else Fraction(1, 100)
            e1 = a_e
            e2 = a_e + eps
            s1 = _evaluate_waterfall_exact(classes, e1, cset_stay)[0][nm]["total_payout"]
            s2 = _evaluate_waterfall_exact(classes, e2, cset_stay)[0][nm]["total_payout"]
            v1 = _evaluate_waterfall_exact(classes, e1, cset_conv)[0][nm]["total_payout"]
            v2 = _evaluate_waterfall_exact(classes, e2, cset_conv)[0][nm]["total_payout"]
            d1 = v1 - s1
            d2 = v2 - s2
            denom = d2 - d1
            if denom != 0:
                e_star = e1 - d1 * (e2 - e1) / denom
                # Verify exact equality at e_star!
                pay_stay_star = _evaluate_waterfall_exact(classes, e_star, cset_stay)[0][nm]["total_payout"]
                pay_conv_star = _evaluate_waterfall_exact(classes, e_star, cset_conv)[0][nm]["total_payout"]
                resid = abs(pay_conv_star - pay_stay_star)
            else:
                e_star = b_e
                resid = Fraction(0)
            breakpoints.append({
                "event": f"conversion_threshold_{nm}",
                "class_name": nm,
                "exit_proceeds": _frac_summary(e_star, places=2),
                "indifference_residual_exact": _frac_str(resid),
            })

    breakpoints.sort(key=lambda bp: _parse_fraction(bp["exit_proceeds"]["exact"], "bp"))
    return breakpoints


def _default_cap_table_payload() -> dict[str, Any]:
    return {
        "exit_proceeds": "50000000",
        "unallocated_option_pool_shares": "500000",
        "classes": [
            {
                "name": "Founders_Common",
                "security_type": "common",
                "shares": "5000000",
            },
            {
                "name": "Employee_Options",
                "security_type": "options",
                "shares": "1000000",
                "strike_price": "1",
            },
            {
                "name": "Series_A_Preferred",
                "security_type": "preferred",
                "shares": "2000000",
                "original_issue_price": "2",
                "liquidation_multiple": "1",
                "seniority_tier": 2,
                "participating": False,
                "anti_dilution": "broad_based_weighted_average",
            },
            {
                "name": "Series_B_Preferred",
                "security_type": "preferred",
                "shares": "2000000",
                "original_issue_price": "5",
                "liquidation_multiple": "1.5",
                "seniority_tier": 1,
                "participating": True,
                "participation_cap_multiple": "3",
                "anti_dilution": "full_ratchet",
            },
        ],
        "down_round": {
            "new_money": "6000000",
            "new_price_per_share": "3",
            "apply_to_waterfall": False,
        },
        "option_pool_shuffle": {
            "pre_money_valuation": "40000000",
            "new_investment": "10000000",
            "target_post_money_pool_pct": "0.15",
        },
    }


def solve_cap_table_waterfall_antidilution(params: Mapping[str, Any]) -> dict[str, Any]:
    """Engine 4: Exact Rational (Fraction) Cap-Table, Liquidation Waterfall, Anti-Dilution & Option-Pool Shuffle."""
    allowed = frozenset({
        "exit_proceeds", "classes", "unallocated_option_pool_shares",
        "down_round", "option_pool_shuffle", "compute_breakpoints",
    })
    _assert_allowed_keys(params, allowed, "cap_table_waterfall_antidilution")
    base = _default_cap_table_payload()

    exit_proceeds = _parse_fraction(params.get("exit_proceeds", base["exit_proceeds"]), "exit_proceeds", lo=Fraction(0))
    unalloc_pool = _parse_fraction(
        params.get("unallocated_option_pool_shares", base["unallocated_option_pool_shares"]),
        "unallocated_option_pool_shares",
        lo=Fraction(0),
    )
    compute_bp = _assert_strict_bool(params.get("compute_breakpoints", True), "compute_breakpoints")

    raw_classes = params.get("classes", base["classes"])
    if not isinstance(raw_classes, list) or not raw_classes or len(raw_classes) > MAX_CAP_TABLE_CLASSES:
        raise LegalOracleError(
            f"Parameter 'classes' must be a non-empty list (<= {MAX_CAP_TABLE_CLASSES}).",
            code="INVALID_CLASSES",
        )

    classes_parsed: list[dict[str, Any]] = []
    seen_names: set[str] = set()
    for ci, rc in enumerate(raw_classes):
        if not isinstance(rc, Mapping):
            raise LegalOracleError(f"classes[{ci}] must be an object.", code="INVALID_TYPE")
        _assert_allowed_keys(
            rc,
            frozenset({
                "name", "security_type", "shares", "original_issue_price", "conversion_price",
                "liquidation_multiple", "seniority_tier", "participating",
                "participation_cap_multiple", "accrued_dividends", "anti_dilution", "strike_price",
            }),
            f"classes[{ci}]",
        )
        nm = _assert_strict_str(rc.get("name"), f"classes[{ci}].name")
        if nm in seen_names:
            raise LegalOracleError(f"Duplicate security class name {nm!r}.", code="DUPLICATE_CLASS")
        seen_names.add(nm)
        stype = _assert_strict_str(
            rc.get("security_type", "common"),
            f"classes[{ci}].security_type",
            choices=("common", "options", "preferred"),
            lower=True,
        )
        sh = _parse_fraction(rc.get("shares"), f"classes[{ci}].shares", strictly_gt=Fraction(0))
        entry: dict[str, Any] = {
            "name": nm,
            "security_type": stype,
            "shares_frac": sh,
            "strike_price_frac": Fraction(0),
            "oip_frac": Fraction(0),
            "cp_frac": Fraction(1),
            "liq_mult_frac": Fraction(0),
            "seniority_tier": 999,
            "participating": False,
            "cap_mult_frac": None,
            "cap_amount_frac": None,
            "accrued_div_frac": Fraction(0),
            "anti_dilution": "none",
            "as_converted_shares_frac": sh,
            "pref_claim_frac": Fraction(0),
        }
        if stype == "options":
            entry["strike_price_frac"] = _parse_fraction(
                rc.get("strike_price", 0), f"classes[{ci}].strike_price", lo=Fraction(0)
            )
        elif stype == "preferred":
            oip = _parse_fraction(rc.get("original_issue_price"), f"classes[{ci}].original_issue_price", strictly_gt=Fraction(0))
            cp = _parse_fraction(rc.get("conversion_price", oip), f"classes[{ci}].conversion_price", strictly_gt=Fraction(0))
            liq_m = _parse_fraction(rc.get("liquidation_multiple", 1), f"classes[{ci}].liquidation_multiple", lo=Fraction(0))
            tier = _assert_strict_int(rc.get("seniority_tier", 1), f"classes[{ci}].seniority_tier", lo=1, hi=100)
            part = _assert_strict_bool(rc.get("participating", False), f"classes[{ci}].participating")
            cap_m = None
            cap_amt = None
            if rc.get("participation_cap_multiple") is not None:
                cap_m = _parse_fraction(rc["participation_cap_multiple"], f"classes[{ci}].participation_cap_multiple", strictly_gt=Fraction(0))
                cap_amt = sh * oip * cap_m
                if cap_amt < sh * oip * liq_m:
                    raise LegalOracleError(
                        f"participation_cap_multiple ({cap_m}) cannot be below liquidation_multiple ({liq_m}) for {nm}.",
                        code="INVALID_CAP_MULTIPLE",
                    )
            acc_div = _parse_fraction(rc.get("accrued_dividends", 0), f"classes[{ci}].accrued_dividends", lo=Fraction(0))
            ad_mode = _assert_strict_str(
                rc.get("anti_dilution", "none"),
                f"classes[{ci}].anti_dilution",
                choices=_ANTI_DILUTION_MODES,
                lower=True,
            )
            conv_ratio = oip / cp
            entry.update({
                "oip_frac": oip,
                "cp_frac": cp,
                "liq_mult_frac": liq_m,
                "seniority_tier": tier,
                "participating": part,
                "cap_mult_frac": cap_m,
                "cap_amount_frac": cap_amt,
                "accrued_div_frac": acc_div,
                "anti_dilution": ad_mode,
                "as_converted_shares_frac": sh * conv_ratio,
                "pref_claim_frac": sh * oip * liq_m + acc_div,
            })
        classes_parsed.append(entry)

    conv_pref_count = sum(
        1 for c in classes_parsed
        if c["security_type"] == "preferred" and ((not c["participating"]) or (c["cap_amount_frac"] is not None))
    )
    if conv_pref_count > MAX_CONVERTIBLE_CLASSES:
        raise LegalOracleError(
            f"Too many convertible preferred classes ({conv_pref_count} > {MAX_CONVERTIBLE_CLASSES}).",
            code="TOO_MANY_CONVERTIBLE_CLASSES",
        )

    # 1. Exact Fraction Anti-Dilution Analysis (if down_round provided)
    raw_dr = params.get("down_round", base["down_round"] if "classes" not in params else None)
    anti_dilution_result: dict[str, Any] | None = None
    dr_norm: dict[str, Any] | None = None
    if raw_dr is not None:
        if not isinstance(raw_dr, Mapping):
            raise LegalOracleError("Parameter 'down_round' must be an object.", code="INVALID_TYPE")
        _assert_allowed_keys(raw_dr, frozenset({"new_money", "new_price_per_share", "apply_to_waterfall"}), "down_round")
        new_money = _parse_fraction(raw_dr.get("new_money"), "down_round.new_money", strictly_gt=Fraction(0))
        new_pps = _parse_fraction(raw_dr.get("new_price_per_share"), "down_round.new_price_per_share", strictly_gt=Fraction(0))
        apply_wf = _assert_strict_bool(raw_dr.get("apply_to_waterfall", False), "down_round.apply_to_waterfall")
        dr_norm = {
            "new_money": _frac_str(new_money),
            "new_price_per_share": _frac_str(new_pps),
            "apply_to_waterfall": apply_wf,
        }

        a_broad = sum((c["as_converted_shares_frac"] for c in classes_parsed), Fraction(0)) + unalloc_pool
        a_narrow = sum(
            (c["as_converted_shares_frac"] for c in classes_parsed if c["security_type"] in ("common", "preferred")),
            Fraction(0),
        )
        c_new_shares = new_money / new_pps
        adjustments: list[dict[str, Any]] = []

        for c in classes_parsed:
            if c["security_type"] != "preferred":
                continue
            cp_old = c["cp_frac"]
            oip = c["oip_frac"]
            mode = c["anti_dilution"]
            triggered = (mode != "none") and (new_pps < cp_old)
            b_old_shares = new_money / cp_old
            if not triggered:
                cp_new = cp_old
                a_used = a_broad if mode == "broad_based_weighted_average" else a_narrow
            elif mode == "full_ratchet":
                cp_new = new_pps
                a_used = Fraction(0)
            elif mode == "broad_based_weighted_average":
                a_used = a_broad
                cp_new = cp_old * (a_broad + b_old_shares) / (a_broad + c_new_shares)
            elif mode == "narrow_based_weighted_average":
                a_used = a_narrow
                cp_new = cp_old * (a_narrow + b_old_shares) / (a_narrow + c_new_shares)
            else:
                cp_new = cp_old
                a_used = Fraction(0)

            old_ratio = oip / cp_old
            new_ratio = oip / cp_new
            new_conv_sh = c["shares_frac"] * new_ratio
            adjustments.append({
                "class_name": c["name"],
                "anti_dilution_mode": mode,
                "triggered": triggered,
                "cp_old": _frac_summary(cp_old),
                "cp_new": _frac_summary(cp_new),
                "a_base_shares": _frac_summary(a_used),
                "b_shares_at_old_cp": _frac_summary(b_old_shares),
                "c_new_shares_issued": _frac_summary(c_new_shares),
                "old_conversion_ratio": _frac_summary(old_ratio),
                "new_conversion_ratio": _frac_summary(new_ratio),
                "old_as_converted_shares": _frac_summary(c["as_converted_shares_frac"]),
                "new_as_converted_shares": _frac_summary(new_conv_sh),
                "additional_conversion_shares": _frac_summary(new_conv_sh - c["as_converted_shares_frac"]),
            })
            if apply_wf and triggered:
                c["cp_frac"] = cp_new
                c["as_converted_shares_frac"] = new_conv_sh

        anti_dilution_result = {
            "new_money": _frac_summary(new_money, places=2),
            "new_price_per_share": _frac_summary(new_pps),
            "new_shares_issued": _frac_summary(c_new_shares),
            "broad_base_A_shares": _frac_summary(a_broad),
            "narrow_base_A_shares": _frac_summary(a_narrow),
            "applied_to_waterfall": apply_wf,
            "class_adjustments": adjustments,
        }

    # 2. Exact Closed-Form Option-Pool Shuffle (if provided)
    raw_ops = params.get("option_pool_shuffle", base["option_pool_shuffle"] if "classes" not in params else None)
    option_shuffle_result: dict[str, Any] | None = None
    ops_norm: dict[str, Any] | None = None
    if raw_ops is not None:
        if not isinstance(raw_ops, Mapping):
            raise LegalOracleError("Parameter 'option_pool_shuffle' must be an object.", code="INVALID_TYPE")
        _assert_allowed_keys(
            raw_ops,
            frozenset({
                "pre_money_valuation", "new_investment", "target_post_money_pool_pct",
                "existing_shares_excl_unallocated_pool", "existing_unallocated_pool_shares",
            }),
            "option_pool_shuffle",
        )
        v_pre = _parse_fraction(raw_ops.get("pre_money_valuation"), "option_pool_shuffle.pre_money_valuation", strictly_gt=Fraction(0))
        inv = _parse_fraction(raw_ops.get("new_investment"), "option_pool_shuffle.new_investment", strictly_gt=Fraction(0))
        p_target = _parse_fraction(
            raw_ops.get("target_post_money_pool_pct"),
            "option_pool_shuffle.target_post_money_pool_pct",
            lo=Fraction(0),
            strictly_lt=Fraction(1),
        )
        default_s_ex = sum((c["as_converted_shares_frac"] for c in classes_parsed), Fraction(0))
        s_ex = _parse_fraction(
            raw_ops.get("existing_shares_excl_unallocated_pool", default_s_ex),
            "option_pool_shuffle.existing_shares_excl_unallocated_pool",
            strictly_gt=Fraction(0),
        )
        u_0 = _parse_fraction(
            raw_ops.get("existing_unallocated_pool_shares", unalloc_pool),
            "option_pool_shuffle.existing_unallocated_pool_shares",
            lo=Fraction(0),
        )
        v_post = v_pre + inv
        f_inv = inv / v_post
        if f_inv + p_target >= Fraction(1, 1):
            raise LegalOracleError(
                "Infeasible option-pool shuffle: investor_pct + target_post_money_pool_pct >= 1.",
                code="INFEASIBLE_OPTION_SHUFFLE",
            )
        # Check whether existing unallocated pool already satisfies target without top-up
        p0 = v_pre / (s_ex + u_0)
        s_inv_0 = inv / p0
        s_post_0 = s_ex + u_0 + s_inv_0
        if u_0 / s_post_0 >= p_target:
            delta_pool = Fraction(0)
            s_post = s_post_0
            p_share = p0
            s_inv = s_inv_0
            top_up_required = False
        else:
            s_post = s_ex / (Fraction(1, 1) - f_inv - p_target)
            p_share = v_post / s_post
            s_inv = inv / p_share
            delta_pool = p_target * s_post - u_0
            top_up_required = True

        post_pool_shares = u_0 + delta_pool
        post_pool_pct = post_pool_shares / s_post
        effective_pre_money = v_pre - p_share * delta_pool
        ops_norm = {
            "pre_money_valuation": _frac_str(v_pre),
            "new_investment": _frac_str(inv),
            "target_post_money_pool_pct": _frac_str(p_target),
            "existing_shares_excl_unallocated_pool": _frac_str(s_ex),
            "existing_unallocated_pool_shares": _frac_str(u_0),
        }
        option_shuffle_result = {
            "top_up_required": top_up_required,
            "post_money_valuation": _frac_summary(v_post, places=2),
            "effective_pre_money_valuation": _frac_summary(effective_pre_money, places=2),
            "pool_shuffle_valuation_drag": _frac_summary(v_pre - effective_pre_money, places=2),
            "price_per_share": _frac_summary(p_share),
            "new_investor_shares": _frac_summary(s_inv),
            "pool_top_up_shares": _frac_summary(delta_pool),
            "post_money_unallocated_pool_shares": _frac_summary(post_pool_shares),
            "post_money_total_shares": _frac_summary(s_post),
            "achieved_post_money_pool_pct": _frac_summary(post_pool_pct),
            "investor_post_money_pct": _frac_summary(s_inv / s_post),
            "existing_holders_post_money_pct": _frac_summary(s_ex / s_post),
        }

    # 3. Exact Rational Nash Equilibrium Liquidation Waterfall
    eq_convert_set, bd, clearing_p = _solve_nash_conversion_equilibrium(classes_parsed, exit_proceeds)
    exact_totals = {c["name"]: bd[c["name"]]["total_payout"] for c in classes_parsed}
    total_distributed = sum(exact_totals.values(), Fraction(0))
    conservation_residual = total_distributed - exit_proceeds

    penny_cents_map, total_exit_cents = _hamilton_penny_allocation(exact_totals, exit_proceeds)
    penny_residual_cents = sum(penny_cents_map.values()) - total_exit_cents

    class_payouts: list[dict[str, Any]] = []
    for c in classes_parsed:
        nm = c["name"]
        row = bd[nm]
        tot_f = row["total_payout"]
        inv_basis = c["shares_frac"] * c["oip_frac"] if c["security_type"] == "preferred" else Fraction(0)
        moic = (tot_f / inv_basis) if inv_basis > 0 else None
        pct_exit = (tot_f / exit_proceeds) if exit_proceeds > 0 else Fraction(0)
        class_payouts.append({
            "class_name": nm,
            "security_type": c["security_type"],
            "seniority_tier": c["seniority_tier"] if c["security_type"] == "preferred" else None,
            "converted_to_common": nm in eq_convert_set,
            "as_converted_shares": _frac_summary(c["as_converted_shares_frac"]),
            "preference_claim": _frac_summary(c["pref_claim_frac"], places=2),
            "preference_payout": _frac_summary(row["preference_payout"], places=2),
            "residual_payout": _frac_summary(row["residual_payout"], places=2),
            "total_payout": _frac_summary(tot_f, places=2),
            "payout_cents_hamilton": penny_cents_map[nm],
            "payout_dollars_penny_exact": f"{penny_cents_map[nm] // 100}.{penny_cents_map[nm] % 100:02d}",
            "share_of_exit_proceeds": _frac_summary(pct_exit),
            "moic": _frac_summary(moic) if moic is not None else None,
        })

    breakpoints = _compute_exact_waterfall_breakpoints(classes_parsed) if compute_bp else []

    result = {
        "exit_proceeds": _frac_summary(exit_proceeds, places=2),
        "total_distributed": _frac_summary(total_distributed, places=2),
        "exact_conservation_residual": _frac_str(conservation_residual),
        "total_exit_cents": total_exit_cents,
        "penny_conservation_residual_cents": penny_residual_cents,
        "residual_clearing_price_per_share": _frac_summary(clearing_p),
        "converting_preferred_classes": sorted(eq_convert_set),
        "class_payouts": class_payouts,
        "waterfall_breakpoints": breakpoints,
        "anti_dilution_analysis": anti_dilution_result,
        "option_pool_shuffle_analysis": option_shuffle_result,
    }

    normalized_inputs = {
        "exit_proceeds": _frac_str(exit_proceeds),
        "unallocated_option_pool_shares": _frac_str(unalloc_pool),
        "compute_breakpoints": compute_bp,
        "classes": [
            {
                "name": c["name"],
                "security_type": c["security_type"],
                "shares": _frac_str(c["shares_frac"]),
                "strike_price": _frac_str(c["strike_price_frac"]),
                "original_issue_price": _frac_str(c["oip_frac"]),
                "conversion_price": _frac_str(c["cp_frac"]),
                "liquidation_multiple": _frac_str(c["liq_mult_frac"]),
                "seniority_tier": c["seniority_tier"],
                "participating": c["participating"],
                "participation_cap_multiple": _frac_str(c["cap_mult_frac"]) if c["cap_mult_frac"] is not None else None,
                "accrued_dividends": _frac_str(c["accrued_div_frac"]),
                "anti_dilution": c["anti_dilution"],
            }
            for c in classes_parsed
        ],
        "down_round": dr_norm,
        "option_pool_shuffle": ops_norm,
    }

    checks, residuals = _verify_cap_table_certificate(normalized_inputs, result)
    return _seal_verified_response(
        "cap_table_waterfall_antidilution", normalized_inputs, result, checks, residuals
    )


def _verify_cap_table_certificate(
    inputs: Mapping[str, Any],
    result: Mapping[str, Any],
) -> tuple[dict[str, bool], dict[str, Any]]:
    """Independent exact-Fraction verifier for cap-table waterfall, Nash stability, anti-dilution & shuffle."""
    exit_p = _parse_fraction(inputs["exit_proceeds"], "exit_proceeds")
    classes: list[dict[str, Any]] = []
    for c in inputs["classes"]:
        sh = _parse_fraction(c["shares"], "shares")
        oip = _parse_fraction(c["original_issue_price"], "oip")
        cp = _parse_fraction(c["conversion_price"], "cp")
        liq_m = _parse_fraction(c["liquidation_multiple"], "liq_m")
        acc_d = _parse_fraction(c["accrued_dividends"], "acc_d")
        cap_m = _parse_fraction(c["participation_cap_multiple"], "cap_m") if c["participation_cap_multiple"] is not None else None
        classes.append({
            "name": c["name"],
            "security_type": c["security_type"],
            "shares_frac": sh,
            "strike_price_frac": _parse_fraction(c["strike_price"], "strike"),
            "oip_frac": oip,
            "cp_frac": cp,
            "liq_mult_frac": liq_m,
            "seniority_tier": c["seniority_tier"],
            "participating": c["participating"],
            "cap_mult_frac": cap_m,
            "cap_amount_frac": (sh * oip * cap_m) if (c["security_type"] == "preferred" and cap_m is not None) else None,
            "accrued_div_frac": acc_d,
            "anti_dilution": c["anti_dilution"],
            "as_converted_shares_frac": (sh * (oip / cp)) if c["security_type"] == "preferred" else sh,
            "pref_claim_frac": (sh * oip * liq_m + acc_d) if c["security_type"] == "preferred" else Fraction(0),
        })

    # 1. Exact Fraction payout conservation sum(payouts) == exit_proceeds
    payout_map = {
        row["class_name"]: _parse_fraction(row["total_payout"]["exact"], row["class_name"])
        for row in result["class_payouts"]
    }
    pref_map = {
        row["class_name"]: _parse_fraction(row["preference_payout"]["exact"], row["class_name"])
        for row in result["class_payouts"]
    }
    sum_payout = sum(payout_map.values(), Fraction(0))
    frac_resid = abs(sum_payout - exit_p)
    non_negative_ok = all(v >= 0 for v in payout_map.values())

    # 2. Exact integer-cent Hamilton penny conservation
    sum_cents = sum(int(row["payout_cents_hamilton"]) for row in result["class_payouts"])
    cent_resid = abs(sum_cents - int(result["total_exit_cents"]))

    # 3. Independently verify waterfall recomputation & Nash unilateral conversion stability
    cset = frozenset(result["converting_preferred_classes"])
    re_bd, _ = _evaluate_waterfall_exact(classes, exit_p, cset)
    waterfall_match = all(re_bd[nm]["total_payout"] == payout_map[nm] for nm in payout_map)

    nash_stable = True
    for c in classes:
        if c["security_type"] == "preferred" and ((not c["participating"]) or (c["cap_amount_frac"] is not None)):
            nm = c["name"]
            flipped = (cset - {nm}) if nm in cset else (cset | {nm})
            alt_bd, _ = _evaluate_waterfall_exact(classes, exit_p, flipped)
            if alt_bd[nm]["total_payout"] > payout_map[nm]:
                nash_stable = False

    # 4. Seniority monotonicity & participation cap ceilings
    seniority_ok = True
    caps_ok = True
    non_conv_prefs = [c for c in classes if c["security_type"] == "preferred" and c["name"] not in cset]
    for c1 in non_conv_prefs:
        if c1["participating"] and c1["cap_amount_frac"] is not None:
            if payout_map[c1["name"]] > c1["cap_amount_frac"]:
                # Allow only when ALL classes are capped and no uncapped claimants exist
                has_uncapped = any(
                    x["security_type"] == "common" or x["name"] in cset or (x["participating"] and x["cap_amount_frac"] is None)
                    for x in classes
                )
                if has_uncapped:
                    caps_ok = False
        for c2 in non_conv_prefs:
            if c1["seniority_tier"] < c2["seniority_tier"]:
                # Strictly junior tier c2 cannot get preference unless strictly senior c1 got 100% of its preference
                if pref_map[c2["name"]] > 0 and pref_map[c1["name"]] < c1["pref_claim_frac"]:
                    seniority_ok = False

    # 5. Independently verify Anti-Dilution exact Fraction formulas (if present)
    antidil_resid = Fraction(0)
    antidil_ok = True
    ad = result.get("anti_dilution_analysis")
    if ad is not None:
        new_money = _parse_fraction(ad["new_money"]["exact"], "new_money")
        new_pps = _parse_fraction(ad["new_price_per_share"]["exact"], "new_pps")
        c_new = new_money / new_pps
        for adj in ad["class_adjustments"]:
            cp_old = _parse_fraction(adj["cp_old"]["exact"], "cp_old")
            cp_new = _parse_fraction(adj["cp_new"]["exact"], "cp_new")
            a_sh = _parse_fraction(adj["a_base_shares"]["exact"], "a_sh")
            mode = adj["anti_dilution_mode"]
            if not adj["triggered"]:
                exp_cp = cp_old
            elif mode == "full_ratchet":
                exp_cp = new_pps
            else:
                b_sh = new_money / cp_old
                exp_cp = cp_old * (a_sh + b_sh) / (a_sh + c_new)
            antidil_resid += abs(cp_new - exp_cp)
        antidil_ok = antidil_resid == 0

    # 6. Independently verify Option-Pool Shuffle exact Fraction closure (if present)
    ops_resid = Fraction(0)
    ops_ok = True
    ops = result.get("option_pool_shuffle_analysis")
    if ops is not None and inputs.get("option_pool_shuffle") is not None:
        ops_in = inputs["option_pool_shuffle"]
        v_pre = _parse_fraction(ops_in["pre_money_valuation"], "v_pre")
        inv = _parse_fraction(ops_in["new_investment"], "inv")
        p_t = _parse_fraction(ops_in["target_post_money_pool_pct"], "p_t")
        s_ex = _parse_fraction(ops_in["existing_shares_excl_unallocated_pool"], "s_ex")
        u_0 = _parse_fraction(ops_in["existing_unallocated_pool_shares"], "u_0")
        p_sh = _parse_fraction(ops["price_per_share"]["exact"], "p_sh")
        s_inv = _parse_fraction(ops["new_investor_shares"]["exact"], "s_inv")
        d_pool = _parse_fraction(ops["pool_top_up_shares"]["exact"], "d_pool")
        s_post = _parse_fraction(ops["post_money_total_shares"]["exact"], "s_post")
        ops_resid += abs((s_ex + u_0 + d_pool + s_inv) - s_post)
        ops_resid += abs(p_sh * s_inv - inv)
        ops_resid += abs(p_sh * (s_ex + u_0 + d_pool) - v_pre)
        if ops["top_up_required"]:
            ops_resid += abs(((u_0 + d_pool) / s_post) - p_t)
        ops_ok = ops_resid == 0

    checks = {
        "exact_fraction_payout_conservation_zero_residual": (frac_resid == 0) and non_negative_ok,
        "hamilton_penny_conservation_zero_cents_residual": cent_resid == 0,
        "waterfall_recomputation_and_nash_conversion_stable": waterfall_match and nash_stable,
        "seniority_monotonicity_and_cap_ceilings_verified": seniority_ok and caps_ok,
        "anti_dilution_exact_fraction_identity": antidil_ok,
        "option_pool_shuffle_exact_fraction_closure": ops_ok,
    }
    residuals = {
        "exact_fraction_conservation_residual": _frac_str(frac_resid),
        "penny_conservation_residual_cents": cent_resid,
        "anti_dilution_exact_residual": _frac_str(antidil_resid),
        "option_pool_shuffle_exact_residual": _frac_str(ops_resid),
    }
    return checks, residuals


# ---------------------------------------------------------------------------
# 7. Engine 5: Antitrust Horizontal Merger Screening Engine (DOJ/FTC 2023)
# ---------------------------------------------------------------------------


def _default_antitrust_payload() -> dict[str, Any]:
    return {
        "firms": [
            {"firm_id": "AlphaCorp", "share": 0.28},
            {"firm_id": "BetaInc", "share": 0.18},
            {"firm_id": "GammaLLC", "share": 0.22},
            {"firm_id": "DeltaCo", "share": 0.17},
            {"firm_id": "EpsilonLtd", "share": 0.15},
        ],
        "merging_firms": ["AlphaCorp", "BetaInc"],
        "market_elasticity": 1.6,
        "unilateral_effects": {
            "price_1": 100.0,
            "price_2": 95.0,
            "margin_1": 0.40,
            "margin_2": 0.35,
            "diversion_12": 0.25,
            "diversion_21": 0.30,
            "efficiency_1": 0.03,
            "efficiency_2": 0.02,
            "pass_through_1": 0.50,
            "pass_through_2": 0.50,
        },
    }


def _solve_2x2_linear(a11: float, a12: float, a21: float, a22: float, b1: float, b2: float) -> tuple[float, float]:
    det = a11 * a22 - a12 * a21
    if abs(det) < 1.0e-15:
        raise LegalOracleError("Singular 2x2 Bertrand/CMCR matrix.", code="SINGULAR_SYSTEM")
    x1 = (b1 * a22 - a12 * b2) / det
    x2 = (a11 * b2 - b1 * a21) / det
    return x1, x2


def solve_antitrust_horizontal_merger_screen(params: Mapping[str, Any]) -> dict[str, Any]:
    """Engine 5: DOJ/FTC 2023 HHI Structural Presumption, GUPPI/UPP, Bertrand Price Rise, Werden CMCR & Cournot Lerner."""
    allowed = frozenset({"firms", "merging_firms", "market_elasticity", "unilateral_effects"})
    _assert_allowed_keys(params, allowed, "antitrust_horizontal_merger_screen")
    base = _default_antitrust_payload()

    raw_firms = params.get("firms", base["firms"])
    if not isinstance(raw_firms, list) or len(raw_firms) < 2 or len(raw_firms) > MAX_ANTITRUST_FIRMS:
        raise LegalOracleError(
            f"Parameter 'firms' must be a list of 2..{MAX_ANTITRUST_FIRMS} firms.",
            code="INVALID_FIRMS",
        )

    firms_raw: list[dict[str, Any]] = []
    seen_fids: set[str] = set()
    modes_used: set[str] = set()
    for fi, rf in enumerate(raw_firms):
        if not isinstance(rf, Mapping):
            raise LegalOracleError(f"firms[{fi}] must be an object.", code="INVALID_TYPE")
        _assert_allowed_keys(rf, frozenset({"firm_id", "share", "share_pct", "revenue"}), f"firms[{fi}]")
        fid = _assert_strict_str(rf.get("firm_id"), f"firms[{fi}].firm_id")
        if fid in seen_fids:
            raise LegalOracleError(f"Duplicate firm_id {fid!r}.", code="DUPLICATE_FIRM")
        seen_fids.add(fid)
        present = [k for k in ("share", "share_pct", "revenue") if k in rf and rf[k] is not None]
        if len(present) != 1:
            raise LegalOracleError(
                f"firms[{fi}] must specify exactly one of 'share', 'share_pct', or 'revenue'.",
                code="INVALID_FIRM_METRIC",
            )
        mk = present[0]
        modes_used.add(mk)
        if mk == "share":
            val = _assert_strict_float(rf["share"], f"firms[{fi}].share", strictly_gt=0.0, hi=1.0)
        elif mk == "share_pct":
            val = _assert_strict_float(rf["share_pct"], f"firms[{fi}].share_pct", strictly_gt=0.0, hi=100.0)
        else:
            val = _assert_strict_float(rf["revenue"], f"firms[{fi}].revenue", strictly_gt=0.0)
        firms_raw.append({"firm_id": fid, "mode": mk, "raw_val": val})

    if len(modes_used) != 1:
        raise LegalOracleError("All firms must use the same share specification ('share', 'share_pct', or 'revenue').", code="MIXED_SHARE_MODES")

    metric_mode = next(iter(modes_used))
    total_raw = sum(f["raw_val"] for f in firms_raw)
    if metric_mode == "share":
        if abs(total_raw - 1.0) > 1.0e-5:
            raise LegalOracleError(f"Firm market shares must sum to 1.0 (got {total_raw:.8f}).", code="SHARES_SUM_INVALID")
        firm_shares = {f["firm_id"]: f["raw_val"] / total_raw for f in firms_raw}
    elif metric_mode == "share_pct":
        if abs(total_raw - 100.0) > 1.0e-3:
            raise LegalOracleError(f"Firm share_pct values must sum to 100.0 (got {total_raw:.6f}).", code="SHARES_SUM_INVALID")
        firm_shares = {f["firm_id"]: f["raw_val"] / total_raw for f in firms_raw}
    else:
        firm_shares = {f["firm_id"]: f["raw_val"] / total_raw for f in firms_raw}

    raw_merging = params.get("merging_firms", base["merging_firms"] if "firms" not in params else [firms_raw[0]["firm_id"], firms_raw[1]["firm_id"]])
    if not isinstance(raw_merging, list) or len(raw_merging) < 2:
        raise LegalOracleError("Parameter 'merging_firms' must list at least 2 distinct firms.", code="INVALID_MERGING_FIRMS")
    merging_firms: list[str] = []
    for mi, mf in enumerate(raw_merging):
        mfs = _assert_strict_str(mf, f"merging_firms[{mi}]")
        if mfs not in firm_shares:
            raise LegalOracleError(f"Merging firm {mfs!r} not found in firms list.", code="UNKNOWN_FIRM")
        if mfs in merging_firms:
            raise LegalOracleError(f"Duplicate firm {mfs!r} in merging_firms.", code="DUPLICATE_FIRM")
        merging_firms.append(mfs)

    # 1. Exact HHI, Delta-HHI, CR4, N_eff & Regulatory Presumptions
    pre_shares_pct = {fid: 100.0 * s for fid, s in firm_shares.items()}
    hhi_pre = sum(p * p for p in pre_shares_pct.values())

    merged_share = sum(firm_shares[fid] for fid in merging_firms)
    post_shares: dict[str, float] = {fid: s for fid, s in firm_shares.items() if fid not in merging_firms}
    merged_id = "+".join(merging_firms)
    post_shares[merged_id] = merged_share
    hhi_post = sum((100.0 * s) ** 2 for s in post_shares.values())

    delta_hhi_direct = hhi_post - hhi_pre
    delta_hhi_algebraic = 0.0
    for i in range(len(merging_firms)):
        for j in range(i + 1, len(merging_firms)):
            delta_hhi_algebraic += 2.0 * pre_shares_pct[merging_firms[i]] * pre_shares_pct[merging_firms[j]]
    delta_hhi_identity_err = abs(delta_hhi_direct - delta_hhi_algebraic)

    cr4_pre = sum(sorted(firm_shares.values(), reverse=True)[:4])
    cr4_post = sum(sorted(post_shares.values(), reverse=True)[:4])
    n_eff_pre = 10000.0 / hhi_pre
    n_eff_post = 10000.0 / hhi_post

    # DOJ / FTC 2023 Merger Guidelines (Guideline 1)
    crit_a_2023 = (hhi_post > 1800.0) and (delta_hhi_direct > 100.0)
    crit_b_2023 = (merged_share > 0.30) and (delta_hhi_direct > 100.0)
    presumption_2023 = crit_a_2023 or crit_b_2023

    # Legacy 2010 Horizontal Merger Guidelines classification
    if hhi_post < 1500.0:
        regime_2010 = "unconcentrated"
        presumption_2010 = False
    elif hhi_post <= 2500.0:
        regime_2010 = "moderately_concentrated"
        presumption_2010 = False
    else:
        regime_2010 = "highly_concentrated"
        presumption_2010 = delta_hhi_direct > 200.0

    # 2. Unilateral Effects (GUPPI, Net UPP, Linear-Demand Bertrand IPR, Werden CMCR)
    raw_ue = params.get("unilateral_effects", base["unilateral_effects"] if "firms" not in params else None)
    f1, f2 = merging_firms[0], merging_firms[1]
    s1, s2 = firm_shares[f1], firm_shares[f2]
    ue_norm: dict[str, Any] | None = None
    unilateral_result: dict[str, Any] | None = None

    if raw_ue is not None:
        if not isinstance(raw_ue, Mapping):
            raise LegalOracleError("Parameter 'unilateral_effects' must be an object.", code="INVALID_TYPE")
        _assert_allowed_keys(
            raw_ue,
            frozenset({
                "price_1", "price_2", "margin_1", "margin_2", "cost_1", "cost_2",
                "diversion_12", "diversion_21", "efficiency_1", "efficiency_2",
                "pass_through_1", "pass_through_2",
            }),
            "unilateral_effects",
        )
        p1 = _assert_strict_float(raw_ue.get("price_1", 100.0), "unilateral_effects.price_1", strictly_gt=0.0)
        p2 = _assert_strict_float(raw_ue.get("price_2", 100.0), "unilateral_effects.price_2", strictly_gt=0.0)

        if "margin_1" in raw_ue and raw_ue["margin_1"] is not None:
            m1 = _assert_strict_float(raw_ue["margin_1"], "unilateral_effects.margin_1", strictly_gt=0.0, strictly_lt=1.0)
            c1 = p1 * (1.0 - m1)
        elif "cost_1" in raw_ue and raw_ue["cost_1"] is not None:
            c1 = _assert_strict_float(raw_ue["cost_1"], "unilateral_effects.cost_1", lo=0.0, strictly_lt=p1)
            m1 = (p1 - c1) / p1
        else:
            raise LegalOracleError("Specify 'margin_1' or 'cost_1' in unilateral_effects.", code="MISSING_MARGIN")

        if "margin_2" in raw_ue and raw_ue["margin_2"] is not None:
            m2 = _assert_strict_float(raw_ue["margin_2"], "unilateral_effects.margin_2", strictly_gt=0.0, strictly_lt=1.0)
            c2 = p2 * (1.0 - m2)
        elif "cost_2" in raw_ue and raw_ue["cost_2"] is not None:
            c2 = _assert_strict_float(raw_ue["cost_2"], "unilateral_effects.cost_2", lo=0.0, strictly_lt=p2)
            m2 = (p2 - c2) / p2
        else:
            raise LegalOracleError("Specify 'margin_2' or 'cost_2' in unilateral_effects.", code="MISSING_MARGIN")

        if "diversion_12" in raw_ue and raw_ue["diversion_12"] is not None:
            d12 = _assert_strict_float(raw_ue["diversion_12"], "unilateral_effects.diversion_12", lo=0.0, strictly_lt=1.0)
            div12_src = "empirical"
        else:
            if s1 >= 1.0:
                raise LegalOracleError("Cannot compute proportional diversion_12 when share_1 >= 1.", code="OUT_OF_RANGE")
            d12 = s2 / (1.0 - s1)
            div12_src = "proportional_to_share"

        if "diversion_21" in raw_ue and raw_ue["diversion_21"] is not None:
            d21 = _assert_strict_float(raw_ue["diversion_21"], "unilateral_effects.diversion_21", lo=0.0, strictly_lt=1.0)
            div21_src = "empirical"
        else:
            if s2 >= 1.0:
                raise LegalOracleError("Cannot compute proportional diversion_21 when share_2 >= 1.", code="OUT_OF_RANGE")
            d21 = s1 / (1.0 - s2)
            div21_src = "proportional_to_share"

        if d12 * d21 >= 1.0 - 1.0e-12:
            raise LegalOracleError(
                f"Unstable diversion product d12*d21 = {d12 * d21:.6f} >= 1.0.",
                code="UNSTABLE_DIVERSION",
            )

        e1 = _assert_strict_float(raw_ue.get("efficiency_1", 0.0), "unilateral_effects.efficiency_1", lo=0.0, strictly_lt=1.0)
        e2 = _assert_strict_float(raw_ue.get("efficiency_2", 0.0), "unilateral_effects.efficiency_2", lo=0.0, strictly_lt=1.0)
        rho1 = _assert_strict_float(raw_ue.get("pass_through_1", 0.5), "unilateral_effects.pass_through_1", strictly_gt=0.0, hi=5.0)
        rho2 = _assert_strict_float(raw_ue.get("pass_through_2", 0.5), "unilateral_effects.pass_through_2", strictly_gt=0.0, hi=5.0)

        # Salop-Moresi GUPPI
        guppi_1 = d12 * m2 * (p2 / p1)
        guppi_2 = d21 * m1 * (p1 / p2)
        guppi_avg = 0.5 * (guppi_1 + guppi_2)

        # Farrell-Shapiro Net UPP (gross dollar & relative-to-price)
        upp_1_usd = d12 * (p2 - c2) - e1 * c1
        upp_2_usd = d21 * (p1 - c1) - e2 * c2
        upp_1_rel = upp_1_usd / p1
        upp_2_rel = upp_2_usd / p2

        # First-order pass-through IPR
        ipr_fo_1 = rho1 * upp_1_rel
        ipr_fo_2 = rho2 * upp_2_rel

        # Exact Coupled 2x2 Linear-Demand Nash-Bertrand Post-Merger Equilibrium
        # Calibrate explicit linear demand q1 = a1 - b1*p1 + g12*p2, q2 = a2 + g21*p1 - b2*p2
        # satisfying pre-merger Bertrand FOCs q1^0 = b1*(p1 - c1), q2^0 = b2*(p2 - c2)
        # and exact diversion ratios D12 = g21/b1, D21 = g12/b2 (Slutsky-symmetric g12 == g21 when both > 0).
        if d12 > 0.0 and d21 > 0.0:
            b1 = 1.0
            g21 = d12
            g12 = d12
            b2 = d12 / d21
        else:
            b1 = 1.0
            b2 = 1.0
            g21 = d12
            g12 = d21

        c1_post = c1 * (1.0 - e1)
        c2_post = c2 * (1.0 - e2)
        # Post-merger FOCs:
        #   2*b1*dp1 - (g12 + g21)*dp2 = g21*(p2 - c2_post) - b1*(c1 - c1_post)
        #  -(g12 + g21)*dp1 + 2*b2*dp2 = g12*(p1 - c1_post) - b2*(c2 - c2_post)
        g_sum = g12 + g21
        rhs1 = g21 * (p2 - c2_post) - b1 * (c1 - c1_post)
        rhs2 = g12 * (p1 - c1_post) - b2 * (c2 - c2_post)
        dp1, dp2 = _solve_2x2_linear(2.0 * b1, -g_sum, -g_sum, 2.0 * b2, rhs1, rhs2)

        # Werden (1996) exact Compensating Marginal Cost Reduction (CMCR):
        # Solve dc1 - d12*dc2 = d12*(p2 - c2), -d21*dc1 + dc2 = d21*(p1 - c1)
        dc1_cmcr, dc2_cmcr = _solve_2x2_linear(
            1.0, -d12, -d21, 1.0, d12 * (p2 - c2), d21 * (p1 - c1)
        )
        cmcr_e1 = dc1_cmcr / c1 if c1 > 0.0 else float("inf")
        cmcr_e2 = dc2_cmcr / c2 if c2 > 0.0 else float("inf")
        if not (math.isfinite(cmcr_e1) and math.isfinite(cmcr_e2)):
            raise LegalOracleError("CMCR undefined when marginal cost is zero.", code="ZERO_MARGINAL_COST")

        ue_norm = {
            "firm_1": f1,
            "firm_2": f2,
            "price_1": p1,
            "price_2": p2,
            "cost_1": c1,
            "cost_2": c2,
            "margin_1": m1,
            "margin_2": m2,
            "diversion_12": d12,
            "diversion_21": d21,
            "diversion_12_source": div12_src,
            "diversion_21_source": div21_src,
            "efficiency_1": e1,
            "efficiency_2": e2,
            "pass_through_1": rho1,
            "pass_through_2": rho2,
        }
        unilateral_result = {
            "firm_1": f1,
            "firm_2": f2,
            "guppi_1": guppi_1,
            "guppi_2": guppi_2,
            "guppi_average": guppi_avg,
            "guppi_exceeds_5pct_screen": max(guppi_1, guppi_2) >= 0.05,
            "guppi_exceeds_10pct_screen": max(guppi_1, guppi_2) >= 0.10,
            "net_upp_1_usd": upp_1_usd,
            "net_upp_2_usd": upp_2_usd,
            "net_upp_1_rel": upp_1_rel,
            "net_upp_2_rel": upp_2_rel,
            "first_order_ipr_1": ipr_fo_1,
            "first_order_ipr_2": ipr_fo_2,
            "bertrand_linear_equilibrium": {
                "demand_params": {"b1": b1, "b2": b2, "g12": g12, "g21": g21},
                "delta_p1": dp1,
                "delta_p2": dp2,
                "pct_price_rise_1": dp1 / p1,
                "pct_price_rise_2": dp2 / p2,
                "post_merger_price_1": p1 + dp1,
                "post_merger_price_2": p2 + dp2,
            },
            "werden_cmcr": {
                "delta_c1_usd": dc1_cmcr,
                "delta_c2_usd": dc2_cmcr,
                "cmcr_pct_1": cmcr_e1,
                "cmcr_pct_2": cmcr_e2,
            },
        }

    # 3. Cournot Homogeneous-Product Lerner-HHI Equilibrium Margin Certificate (Cowling-Waterson)
    max_post_share = max(post_shares.values())
    market_eps = _assert_strict_float(
        params.get("market_elasticity", base["market_elasticity"]),
        "market_elasticity",
        strictly_gt=max_post_share,
        hi=100.0,
    )
    lerner_pre_by_firm = {fid: s / market_eps for fid, s in sorted(firm_shares.items())}
    lerner_post_by_firm = {fid: s / market_eps for fid, s in sorted(post_shares.items())}
    industry_lerner_pre = sum(firm_shares[fid] * lerner_pre_by_firm[fid] for fid in firm_shares)
    industry_lerner_post = sum(post_shares[fid] * lerner_post_by_firm[fid] for fid in post_shares)
    cowling_waterson_pre = (hhi_pre / 10000.0) / market_eps
    cowling_waterson_post = (hhi_post / 10000.0) / market_eps
    delta_lerner_industry = industry_lerner_post - industry_lerner_pre

    result = {
        "merging_firms": merging_firms,
        "merged_entity_id": merged_id,
        "pre_merger_shares": {fid: firm_shares[fid] for fid in sorted(firm_shares)},
        "post_merger_shares": {fid: post_shares[fid] for fid in sorted(post_shares)},
        "combined_market_share": merged_share,
        "concentration": {
            "hhi_pre": hhi_pre,
            "hhi_post": hhi_post,
            "delta_hhi": delta_hhi_direct,
            "delta_hhi_algebraic": delta_hhi_algebraic,
            "delta_hhi_identity_err": delta_hhi_identity_err,
            "cr4_pre": cr4_pre,
            "cr4_post": cr4_post,
            "effective_firm_count_pre": n_eff_pre,
            "effective_firm_count_post": n_eff_post,
        },
        "guidelines_2023_doj_ftc": {
            "criterion_a_hhi_gt_1800_and_delta_gt_100": crit_a_2023,
            "criterion_b_share_gt_30pct_and_delta_gt_100": crit_b_2023,
            "structural_presumption_triggered": presumption_2023,
            "screening_verdict": "presumptively_unlawful_structural_presumption" if presumption_2023 else "below_2023_structural_presumption",
        },
        "guidelines_2010_legacy": {
            "concentration_regime": regime_2010,
            "structural_presumption_2010": presumption_2010,
        },
        "unilateral_effects": unilateral_result,
        "cournot_lerner_equilibrium": {
            "market_elasticity": market_eps,
            "pre_merger_firm_lerner": lerner_pre_by_firm,
            "post_merger_firm_lerner": lerner_post_by_firm,
            "industry_avg_lerner_pre": industry_lerner_pre,
            "industry_avg_lerner_post": industry_lerner_post,
            "cowling_waterson_hhi_over_eps_pre": cowling_waterson_pre,
            "cowling_waterson_hhi_over_eps_post": cowling_waterson_post,
            "delta_industry_lerner": delta_lerner_industry,
        },
    }

    normalized_inputs = {
        "firms": [{"firm_id": fid, "share": firm_shares[fid]} for fid in sorted(firm_shares)],
        "merging_firms": merging_firms,
        "market_elasticity": market_eps,
        "unilateral_effects": ue_norm,
    }

    checks, residuals = _verify_antitrust_certificate(normalized_inputs, result)
    return _seal_verified_response(
        "antitrust_horizontal_merger_screen", normalized_inputs, result, checks, residuals
    )


def _verify_antitrust_certificate(
    inputs: Mapping[str, Any],
    result: Mapping[str, Any],
) -> tuple[dict[str, bool], dict[str, Any]]:
    """Independent verifier for HHI/Delta-HHI algebra, 2023 Guidelines, Bertrand FOCs, CMCR & Cournot Lerner."""
    shares = {f["firm_id"]: float(f["share"]) for f in inputs["firms"]}
    merging = list(inputs["merging_firms"])
    eps = float(inputs["market_elasticity"])

    # 1. Exact share sum & HHI / Delta-HHI algebraic identity
    share_sum_err = abs(sum(shares.values()) - 1.0)
    hhi_pre_re = sum((100.0 * s) ** 2 for s in shares.values())
    m_share_re = sum(shares[f] for f in merging)
    hhi_post_re = sum((100.0 * s) ** 2 for fid, s in shares.items() if fid not in merging) + (100.0 * m_share_re) ** 2
    delta_alg_re = sum(
        2.0 * (100.0 * shares[merging[i]]) * (100.0 * shares[merging[j]])
        for i in range(len(merging))
        for j in range(i + 1, len(merging))
    )
    conc = result["concentration"]
    hhi_err = max(
        abs(conc["hhi_pre"] - hhi_pre_re),
        abs(conc["hhi_post"] - hhi_post_re),
        abs(conc["delta_hhi"] - delta_alg_re),
    )

    # 2. DOJ/FTC 2023 structural presumption exact predicate check
    g23 = result["guidelines_2023_doj_ftc"]
    exp_a = (hhi_post_re > 1800.0) and (delta_alg_re > 100.0)
    exp_b = (m_share_re > 0.30) and (delta_alg_re > 100.0)
    guidelines_ok = (
        g23["criterion_a_hhi_gt_1800_and_delta_gt_100"] == exp_a
        and g23["criterion_b_share_gt_30pct_and_delta_gt_100"] == exp_b
        and g23["structural_presumption_triggered"] == (exp_a or exp_b)
    )

    # 3. Unilateral Effects: Independently verify GUPPI, post-merger Bertrand profit FOCs & CMCR zero-price-rise!
    bertrand_foc_resid = 0.0
    cmcr_zero_dp_resid = 0.0
    guppi_err = 0.0
    ue_in = inputs.get("unilateral_effects")
    ue_res = result.get("unilateral_effects")
    ue_ok = True
    if ue_in is not None:
        if ue_res is None:
            ue_ok = False
        else:
            p1, p2 = float(ue_in["price_1"]), float(ue_in["price_2"])
            c1, c2 = float(ue_in["cost_1"]), float(ue_in["cost_2"])
            m1, m2 = float(ue_in["margin_1"]), float(ue_in["margin_2"])
            d12, d21 = float(ue_in["diversion_12"]), float(ue_in["diversion_21"])
            e1, e2 = float(ue_in["efficiency_1"]), float(ue_in["efficiency_2"])

            guppi_err = max(
                abs(ue_res["guppi_1"] - d12 * m2 * (p2 / p1)),
                abs(ue_res["guppi_2"] - d21 * m1 * (p1 / p2)),
            )

            # Reconstruct explicit linear demand & evaluate EXACT profit gradient dPi/dp1, dPi/dp2 at post-merger prices!
            bl = ue_res["bertrand_linear_equilibrium"]
            dp_pars = bl["demand_params"]
            b1, b2, g12, g21 = dp_pars["b1"], dp_pars["b2"], dp_pars["g12"], dp_pars["g21"]
            q1_0 = b1 * (p1 - c1)
            q2_0 = b2 * (p2 - c2)
            a1 = q1_0 + b1 * p1 - g12 * p2
            a2 = q2_0 - g21 * p1 + b2 * p2
            p1_post = float(bl["post_merger_price_1"])
            p2_post = float(bl["post_merger_price_2"])
            c1_post = c1 * (1.0 - e1)
            c2_post = c2 * (1.0 - e2)
            q1_post = a1 - b1 * p1_post + g12 * p2_post
            q2_post = a2 + g21 * p1_post - b2 * p2_post
            # Exact partial derivatives of Pi = (p1 - c1_post)*q1 + (p2 - c2_post)*q2
            dpi_dp1 = q1_post - b1 * (p1_post - c1_post) + g21 * (p2_post - c2_post)
            dpi_dp2 = q2_post - b2 * (p2_post - c2_post) + g12 * (p1_post - c1_post)
            bertrand_foc_resid = max(abs(dpi_dp1), abs(dpi_dp2))

            # Independently verify Werden CMCR yields EXACT zero post-merger price rise (dPi/dp == 0 at pre-merger prices!)
            cm = ue_res["werden_cmcr"]
            c1_cmcr = c1 * (1.0 - float(cm["cmcr_pct_1"]))
            c2_cmcr = c2 * (1.0 - float(cm["cmcr_pct_2"]))
            foc1_cmcr = q1_0 - b1 * (p1 - c1_cmcr) + g21 * (p2 - c2_cmcr)
            foc2_cmcr = q2_0 - b2 * (p2 - c2_cmcr) + g12 * (p1 - c1_cmcr)
            cmcr_zero_dp_resid = max(abs(foc1_cmcr), abs(foc2_cmcr))
            ue_ok = (guppi_err < 1.0e-12) and (bertrand_foc_resid < 1.0e-10) and (cmcr_zero_dp_resid < 1.0e-10)

    # 4. Cowling-Waterson Cournot Lerner-HHI identity
    cl = result["cournot_lerner_equilibrium"]
    cw_pre_err = abs(cl["industry_avg_lerner_pre"] - (hhi_pre_re / 10000.0) / eps)
    cw_post_err = abs(cl["industry_avg_lerner_post"] - (hhi_post_re / 10000.0) / eps)
    cw_delta_err = abs(cl["delta_industry_lerner"] - (delta_alg_re / 10000.0) / eps)
    cw_max_err = max(cw_pre_err, cw_post_err, cw_delta_err)

    checks = {
        "market_share_normalization_exact": share_sum_err < 1.0e-12,
        "hhi_and_delta_hhi_algebraic_identity_exact": hhi_err < 1.0e-9,
        "doj_ftc_2023_structural_presumption_exact": guidelines_ok,
        "guppi_bertrand_foc_and_werden_cmcr_verified": ue_ok,
        "cournot_cowling_waterson_lerner_hhi_exact": cw_max_err < 1.0e-12,
    }
    residuals = {
        "share_sum_err": share_sum_err,
        "hhi_delta_identity_err": hhi_err,
        "guppi_formula_err": guppi_err,
        "bertrand_post_merger_foc_residual": bertrand_foc_resid,
        "werden_cmcr_zero_price_rise_foc_residual": cmcr_zero_dp_resid,
        "cowling_waterson_lerner_hhi_err": cw_max_err,
    }
    return checks, residuals


# ---------------------------------------------------------------------------
# 8. Engine 6: GDPR / HIPAA / SOC2 Data-Flow Privacy Obligation Graph
# ---------------------------------------------------------------------------

_EEA_EU_JURISDICTIONS = frozenset({
    "EEA", "EU", "AT", "BE", "BG", "HR", "CY", "CZ", "DK", "EE", "FI", "FR",
    "DE", "GR", "HU", "IS", "IE", "IT", "LV", "LI", "LT", "LU", "MT", "NL",
    "NO", "PL", "PT", "RO", "SK", "SI", "ES", "SE",
})
_EU_ADEQUATE_COUNTRIES = frozenset({
    "AD", "AR", "CA", "CH", "FO", "GB", "GG", "IL", "IM", "JE", "JP", "KR", "NZ", "UK", "UY",
})
_GDPR_ART6_BASES = frozenset({
    "consent", "contract", "legal_obligation", "vital_interests", "public_task", "legitimate_interests",
})
_GDPR_ART9_EXCEPTIONS = frozenset({
    "explicit_consent", "employment_social_security", "vital_interests",
    "healthcare_provision", "public_health", "legal_claims",
    "substantial_public_interest", "archiving_research",
})
_SPECIAL_DATA_CATEGORIES = frozenset({
    "special_category_health", "phi", "biometric", "genetic",
    "racial_ethnic", "political", "religious", "union", "sexual_orientation",
})
_TRANSFER_MECHANISMS = frozenset({"none", "adequacy", "dpf", "scc", "bcr", "explicit_consent_art49"})
_NODE_ROLES = frozenset({
    "controller", "processor", "sub_processor", "covered_entity", "business_associate", "data_subject",
})
_PRIVACY_FRAMEWORKS = frozenset({"GDPR", "HIPAA", "SOC2"})


def _is_gdpr_adequate_destination(jurisdiction: str, certifications: Sequence[str]) -> bool:
    jur = jurisdiction.upper()
    if jur in _EEA_EU_JURISDICTIONS or jur in _EU_ADEQUATE_COUNTRIES:
        return True
    if jur == "US" and "DPF" in {c.upper() for c in certifications}:
        return True
    return False


def _is_transfer_safeguard_valid(
    dest_jur: str,
    dest_certs: Sequence[str],
    mechanism: str,
    tia_completed: bool,
) -> tuple[bool, str]:
    if _is_gdpr_adequate_destination(dest_jur, dest_certs):
        return True, "adequate_destination"
    mech = mechanism.lower()
    if mech == "dpf":
        if dest_jur.upper() == "US" and "DPF" in {c.upper() for c in dest_certs}:
            return True, "valid_us_dpf"
        return False, "dpf_claimed_without_us_dpf_certification"
    if mech == "scc":
        if tia_completed:
            return True, "valid_scc_with_schrems_ii_tia"
        return False, "scc_missing_schrems_ii_transfer_impact_assessment"
    if mech == "bcr":
        return True, "valid_bcr"
    if mech == "explicit_consent_art49":
        return True, "valid_art49_derogation"
    if mech == "adequacy":
        return False, "adequacy_claimed_for_non_adequate_jurisdiction"
    return False, "no_valid_chapter_v_transfer_mechanism"


def _default_privacy_payload() -> dict[str, Any]:
    return {
        "soc2_sla_hours": 48.0,
        "nodes": [
            {
                "node_id": "eu_hospital_app",
                "role": "controller",
                "jurisdiction": "DE",
                "certifications": ["ISO27001", "SOC2_TYPE_II"],
                "encryption_at_rest": True,
                "access_control_rbac": True,
                "audit_logging": True,
            },
            {
                "node_id": "eu_cloud_proc",
                "role": "processor",
                "jurisdiction": "IE",
                "certifications": ["ISO27001", "SOC2_TYPE_II"],
                "encryption_at_rest": True,
                "access_control_rbac": True,
                "audit_logging": True,
            },
            {
                "node_id": "us_analytics_sub",
                "role": "sub_processor",
                "jurisdiction": "US",
                "certifications": ["DPF", "SOC2_TYPE_II"],
                "encryption_at_rest": True,
                "access_control_rbac": True,
                "audit_logging": True,
            },
        ],
        "flows": [
            {
                "flow_id": "F1_INGEST",
                "source": "eu_hospital_app",
                "destination": "eu_cloud_proc",
                "data_categories": ["pii", "phi"],
                "frameworks": ["GDPR", "HIPAA", "SOC2"],
                "lawful_basis": "contract",
                "special_category_exception": "healthcare_provision",
                "transfer_mechanism": "adequacy",
                "tia_completed": True,
                "dpa_in_place": True,
                "baa_in_place": True,
                "encryption_in_transit": True,
                "retention_days": 365,
                "purpose_max_retention_days": 365,
            },
            {
                "flow_id": "F2_ANALYTICS",
                "source": "eu_cloud_proc",
                "destination": "us_analytics_sub",
                "data_categories": ["pii", "phi"],
                "frameworks": ["GDPR", "HIPAA", "SOC2"],
                "lawful_basis": "contract",
                "special_category_exception": "healthcare_provision",
                "transfer_mechanism": "dpf",
                "tia_completed": True,
                "dpa_in_place": True,
                "baa_in_place": True,
                "encryption_in_transit": True,
                "retention_days": 180,
                "purpose_max_retention_days": 365,
            },
        ],
        "breach_incidents": [
            {
                "incident_id": "INC_2026_001",
                "discovered_utc": "2026-06-01T08:00:00Z",
                "notified_authority_utc": "2026-06-02T20:00:00Z",
                "notified_individuals_utc": "2026-06-15T12:00:00Z",
                "affected_individuals": 620,
                "frameworks": ["GDPR", "HIPAA", "SOC2"],
                "risk_to_rights": "high",
                "phi_unsecured": True,
            }
        ],
    }


def solve_privacy_gdpr_hipaa_soc2_graph(params: Mapping[str, Any]) -> dict[str, Any]:
    """Engine 6: GDPR / HIPAA / SOC2 Data-Flow Privacy Obligation Graph & Breach SLA Verifier."""
    allowed = frozenset({"nodes", "flows", "breach_incidents", "soc2_sla_hours"})
    _assert_allowed_keys(params, allowed, "privacy_gdpr_hipaa_soc2_graph")
    base = _default_privacy_payload()

    soc2_sla_h = _assert_strict_float(
        params.get("soc2_sla_hours", base["soc2_sla_hours"]),
        "soc2_sla_hours",
        strictly_gt=0.0,
        hi=720.0,
    )

    raw_nodes = params.get("nodes", base["nodes"])
    if not isinstance(raw_nodes, list) or not raw_nodes or len(raw_nodes) > MAX_PRIVACY_NODES:
        raise LegalOracleError(f"Parameter 'nodes' must be a non-empty list (<= {MAX_PRIVACY_NODES}).", code="INVALID_NODES")
    nodes_norm: list[dict[str, Any]] = []
    node_map: dict[str, dict[str, Any]] = {}
    for ni, rn in enumerate(raw_nodes):
        if not isinstance(rn, Mapping):
            raise LegalOracleError(f"nodes[{ni}] must be an object.", code="INVALID_TYPE")
        _assert_allowed_keys(
            rn,
            frozenset({
                "node_id", "role", "jurisdiction", "certifications",
                "encryption_at_rest", "access_control_rbac", "audit_logging",
            }),
            f"nodes[{ni}]",
        )
        nid = _assert_strict_str(rn.get("node_id"), f"nodes[{ni}].node_id")
        if nid in node_map:
            raise LegalOracleError(f"Duplicate node_id {nid!r}.", code="DUPLICATE_NODE")
        role = _assert_strict_str(rn.get("role", "processor"), f"nodes[{ni}].role", choices=sorted(_NODE_ROLES), lower=True)
        jur = _assert_strict_str(rn.get("jurisdiction", "US"), f"nodes[{ni}].jurisdiction", upper=True)
        raw_certs = rn.get("certifications", [])
        if not isinstance(raw_certs, list):
            raise LegalOracleError(f"nodes[{ni}].certifications must be a list.", code="INVALID_TYPE")
        certs = sorted({_assert_strict_str(c, f"nodes[{ni}].certifications[]", upper=True) for c in raw_certs})
        node_obj = {
            "node_id": nid,
            "role": role,
            "jurisdiction": jur,
            "certifications": certs,
            "encryption_at_rest": _assert_strict_bool(rn.get("encryption_at_rest", True), f"nodes[{ni}].encryption_at_rest"),
            "access_control_rbac": _assert_strict_bool(rn.get("access_control_rbac", True), f"nodes[{ni}].access_control_rbac"),
            "audit_logging": _assert_strict_bool(rn.get("audit_logging", True), f"nodes[{ni}].audit_logging"),
        }
        nodes_norm.append(node_obj)
        node_map[nid] = node_obj

    raw_flows = params.get("flows", base["flows"] if "nodes" not in params else [])
    if not isinstance(raw_flows, list) or len(raw_flows) > MAX_PRIVACY_FLOWS:
        raise LegalOracleError(f"Parameter 'flows' must be a list (<= {MAX_PRIVACY_FLOWS}).", code="INVALID_FLOWS")
    flows_norm: list[dict[str, Any]] = []
    seen_fids: set[str] = set()
    for fi, rf in enumerate(raw_flows):
        if not isinstance(rf, Mapping):
            raise LegalOracleError(f"flows[{fi}] must be an object.", code="INVALID_TYPE")
        _assert_allowed_keys(
            rf,
            frozenset({
                "flow_id", "source", "destination", "data_categories", "frameworks",
                "lawful_basis", "special_category_exception", "transfer_mechanism",
                "tia_completed", "dpa_in_place", "baa_in_place", "encryption_in_transit",
                "retention_days", "purpose_max_retention_days",
            }),
            f"flows[{fi}]",
        )
        fid = _assert_strict_str(rf.get("flow_id"), f"flows[{fi}].flow_id")
        if fid in seen_fids:
            raise LegalOracleError(f"Duplicate flow_id {fid!r}.", code="DUPLICATE_FLOW")
        seen_fids.add(fid)
        src = _assert_strict_str(rf.get("source"), f"flows[{fi}].source")
        dst = _assert_strict_str(rf.get("destination"), f"flows[{fi}].destination")
        if src not in node_map or dst not in node_map:
            raise LegalOracleError(f"Flow {fid!r} references unknown node ({src!r} -> {dst!r}).", code="UNKNOWN_NODE")
        raw_cats = rf.get("data_categories", ["pii"])
        if not isinstance(raw_cats, list) or not raw_cats:
            raise LegalOracleError(f"flows[{fi}].data_categories must be a non-empty list.", code="INVALID_TYPE")
        cats = sorted({_assert_strict_str(c, f"flows[{fi}].data_categories[]", lower=True) for c in raw_cats})
        raw_fws = rf.get("frameworks", ["GDPR"])
        if not isinstance(raw_fws, list) or not raw_fws:
            raise LegalOracleError(f"flows[{fi}].frameworks must be a non-empty list.", code="INVALID_TYPE")
        fws = sorted({_assert_strict_str(f, f"flows[{fi}].frameworks[]", choices=sorted(_PRIVACY_FRAMEWORKS), upper=True) for f in raw_fws})

        lb = rf.get("lawful_basis", None)
        if lb is not None:
            lb = _assert_strict_str(lb, f"flows[{fi}].lawful_basis", lower=True)
        sce = rf.get("special_category_exception", None)
        if sce is not None:
            sce = _assert_strict_str(sce, f"flows[{fi}].special_category_exception", lower=True)
        tm = _assert_strict_str(
            rf.get("transfer_mechanism", "none"),
            f"flows[{fi}].transfer_mechanism",
            choices=sorted(_TRANSFER_MECHANISMS),
            lower=True,
        )
        ret_d = _assert_strict_int(rf.get("retention_days", 90), f"flows[{fi}].retention_days", lo=0, hi=36_500)
        max_ret_d = _assert_strict_int(
            rf.get("purpose_max_retention_days", 365), f"flows[{fi}].purpose_max_retention_days", lo=0, hi=36_500
        )
        flows_norm.append({
            "flow_id": fid,
            "source": src,
            "destination": dst,
            "data_categories": cats,
            "frameworks": fws,
            "lawful_basis": lb,
            "special_category_exception": sce,
            "transfer_mechanism": tm,
            "tia_completed": _assert_strict_bool(rf.get("tia_completed", False), f"flows[{fi}].tia_completed"),
            "dpa_in_place": _assert_strict_bool(rf.get("dpa_in_place", False), f"flows[{fi}].dpa_in_place"),
            "baa_in_place": _assert_strict_bool(rf.get("baa_in_place", False), f"flows[{fi}].baa_in_place"),
            "encryption_in_transit": _assert_strict_bool(rf.get("encryption_in_transit", True), f"flows[{fi}].encryption_in_transit"),
            "retention_days": ret_d,
            "purpose_max_retention_days": max_ret_d,
        })

    raw_breaches = params.get("breach_incidents", base["breach_incidents"] if "nodes" not in params else [])
    if not isinstance(raw_breaches, list) or len(raw_breaches) > MAX_BREACH_INCIDENTS:
        raise LegalOracleError(f"Parameter 'breach_incidents' must be a list (<= {MAX_BREACH_INCIDENTS}).", code="INVALID_TYPE")
    breaches_norm: list[dict[str, Any]] = []
    seen_bids: set[str] = set()
    for bi, rb in enumerate(raw_breaches):
        if not isinstance(rb, Mapping):
            raise LegalOracleError(f"breach_incidents[{bi}] must be an object.", code="INVALID_TYPE")
        _assert_allowed_keys(
            rb,
            frozenset({
                "incident_id", "discovered_utc", "notified_authority_utc",
                "notified_individuals_utc", "as_of_utc", "affected_individuals",
                "frameworks", "risk_to_rights", "phi_unsecured",
            }),
            f"breach_incidents[{bi}]",
        )
        bid = _assert_strict_str(rb.get("incident_id"), f"breach_incidents[{bi}].incident_id")
        if bid in seen_bids:
            raise LegalOracleError(f"Duplicate incident_id {bid!r}.", code="DUPLICATE_INCIDENT")
        seen_bids.add(bid)
        disc_dt = _parse_iso_datetime_utc(rb.get("discovered_utc"), f"breach_incidents[{bi}].discovered_utc")
        auth_dt = _parse_iso_datetime_utc(rb["notified_authority_utc"], f"breach_incidents[{bi}].notified_authority_utc") if rb.get("notified_authority_utc") is not None else None
        ind_dt = _parse_iso_datetime_utc(rb["notified_individuals_utc"], f"breach_incidents[{bi}].notified_individuals_utc") if rb.get("notified_individuals_utc") is not None else None
        asof_dt = _parse_iso_datetime_utc(rb["as_of_utc"], f"breach_incidents[{bi}].as_of_utc") if rb.get("as_of_utc") is not None else None
        if auth_dt is not None and auth_dt < disc_dt:
            raise LegalOracleError(f"Incident {bid}: notified_authority_utc precedes discovered_utc.", code="INVALID_TIMESTAMP_ORDER")
        if ind_dt is not None and ind_dt < disc_dt:
            raise LegalOracleError(f"Incident {bid}: notified_individuals_utc precedes discovered_utc.", code="INVALID_TIMESTAMP_ORDER")
        aff = _assert_strict_int(rb.get("affected_individuals", 1), f"breach_incidents[{bi}].affected_individuals", lo=0, hi=10**9)
        fws_b = sorted({
            _assert_strict_str(f, f"breach_incidents[{bi}].frameworks[]", choices=sorted(_PRIVACY_FRAMEWORKS), upper=True)
            for f in rb.get("frameworks", ["GDPR"])
        })
        risk = _assert_strict_str(
            rb.get("risk_to_rights", "likely"),
            f"breach_incidents[{bi}].risk_to_rights",
            choices=("unlikely", "likely", "high"),
            lower=True,
        )
        phi_u = _assert_strict_bool(rb.get("phi_unsecured", False), f"breach_incidents[{bi}].phi_unsecured")
        breaches_norm.append({
            "incident_id": bid,
            "discovered_utc": disc_dt.isoformat(),
            "notified_authority_utc": auth_dt.isoformat() if auth_dt else None,
            "notified_individuals_utc": ind_dt.isoformat() if ind_dt else None,
            "as_of_utc": asof_dt.isoformat() if asof_dt else None,
            "affected_individuals": aff,
            "frameworks": fws_b,
            "risk_to_rights": risk,
            "phi_unsecured": phi_u,
        })

    # 1. Direct Flow Compliance Audit
    flow_audits: list[dict[str, Any]] = []
    direct_violations: list[dict[str, Any]] = []
    gdpr_flows_total = 0
    gdpr_lawful_covered = 0

    for fl in flows_norm:
        src_n = node_map[fl["source"]]
        dst_n = node_map[fl["destination"]]
        f_viols: list[dict[str, Any]] = []
        is_anon_only = fl["data_categories"] == ["anonymized"]
        cats_set = set(fl["data_categories"])
        fws_set = set(fl["frameworks"])
        has_special = bool(cats_set & _SPECIAL_DATA_CATEGORIES)
        has_phi = "phi" in cats_set

        # Auto-include GDPR if either endpoint is EEA/EU/UK
        gdpr_active = ("GDPR" in fws_set) or (src_n["jurisdiction"] in _EEA_EU_JURISDICTIONS) or (dst_n["jurisdiction"] in _EEA_EU_JURISDICTIONS)
        hipaa_active = ("HIPAA" in fws_set) or has_phi or src_n["role"] in ("covered_entity", "business_associate") or dst_n["role"] in ("covered_entity", "business_associate")
        soc2_active = "SOC2" in fws_set

        if gdpr_active and not is_anon_only:
            gdpr_flows_total += 1
            lb_ok = fl["lawful_basis"] in _GDPR_ART6_BASES
            if not lb_ok:
                f_viols.append({"framework": "GDPR", "rule": "GDPR_ART6_LAWFUL_BASIS", "detail": f"Missing or invalid Art. 6 lawful basis ({fl['lawful_basis']!r})."})
            sc_ok = True
            if has_special and fl["special_category_exception"] not in _GDPR_ART9_EXCEPTIONS:
                sc_ok = False
                f_viols.append({"framework": "GDPR", "rule": "GDPR_ART9_SPECIAL_CATEGORY", "detail": f"Special-category data {sorted(cats_set & _SPECIAL_DATA_CATEGORIES)} lacks valid Art. 9(2) exception."})
            if lb_ok and sc_ok:
                gdpr_lawful_covered += 1

            if dst_n["role"] in ("processor", "sub_processor") and src_n["role"] in ("controller", "processor") and not fl["dpa_in_place"]:
                f_viols.append({"framework": "GDPR", "rule": "GDPR_ART28_DPA_REQUIRED", "detail": f"Processor hop {fl['source']} -> {fl['destination']} lacks Art. 28 DPA."})

            # Cross-border check from EEA/EU/UK to third country
            if src_n["jurisdiction"] in (_EEA_EU_JURISDICTIONS | {"UK", "GB"}):
                ok_tx, tx_reason = _is_transfer_safeguard_valid(
                    dst_n["jurisdiction"], dst_n["certifications"], fl["transfer_mechanism"], fl["tia_completed"]
                )
                if not ok_tx:
                    f_viols.append({
                        "framework": "GDPR",
                        "rule": "GDPR_CH5_CROSS_BORDER_TRANSFER",
                        "detail": f"Unlawful cross-border transfer {src_n['jurisdiction']} -> {dst_n['jurisdiction']}: {tx_reason}.",
                    })

            if fl["retention_days"] > fl["purpose_max_retention_days"]:
                f_viols.append({
                    "framework": "GDPR",
                    "rule": "GDPR_ART5_RETENTION_MINIMIZATION",
                    "detail": f"Retention TTL ({fl['retention_days']}d) exceeds purpose max ({fl['purpose_max_retention_days']}d) by {fl['retention_days'] - fl['purpose_max_retention_days']}d.",
                    "excess_retention_days": fl["retention_days"] - fl["purpose_max_retention_days"],
                })
            if not fl["encryption_in_transit"] or not dst_n["encryption_at_rest"]:
                f_viols.append({"framework": "GDPR", "rule": "GDPR_ART32_ENCRYPTION", "detail": "Missing encryption in transit or at rest."})

        if hipaa_active and not is_anon_only and (has_phi or "HIPAA" in fws_set):
            if dst_n["role"] in ("business_associate", "processor", "sub_processor") and not fl["baa_in_place"]:
                f_viols.append({"framework": "HIPAA", "rule": "HIPAA_164_502_BAA_REQUIRED", "detail": f"PHI flow to {fl['destination']} ({dst_n['role']}) lacks Business Associate Agreement."})
            if not fl["encryption_in_transit"]:
                f_viols.append({"framework": "HIPAA", "rule": "HIPAA_164_312E_TRANSIT_ENCRYPTION", "detail": "PHI flow missing encryption in transit."})
            if not dst_n["encryption_at_rest"]:
                f_viols.append({"framework": "HIPAA", "rule": "HIPAA_164_312A_REST_ENCRYPTION", "detail": f"Destination {fl['destination']} missing encryption at rest."})
            if not dst_n["access_control_rbac"] or not dst_n["audit_logging"]:
                f_viols.append({"framework": "HIPAA", "rule": "HIPAA_164_312B_ACCESS_AND_AUDIT", "detail": f"Destination {fl['destination']} missing RBAC or audit logging."})

        if soc2_active:
            if not dst_n["access_control_rbac"]:
                f_viols.append({"framework": "SOC2", "rule": "SOC2_CC6_1_RBAC", "detail": f"Destination {fl['destination']} missing RBAC access control."})
            if not fl["encryption_in_transit"]:
                f_viols.append({"framework": "SOC2", "rule": "SOC2_CC6_7_TRANSIT_ENCRYPTION", "detail": "Flow missing transmission encryption."})
            if not dst_n["encryption_at_rest"]:
                f_viols.append({"framework": "SOC2", "rule": "SOC2_CC6_1_REST_ENCRYPTION", "detail": f"Destination {fl['destination']} missing encryption at rest."})
            if not dst_n["audit_logging"]:
                f_viols.append({"framework": "SOC2", "rule": "SOC2_CC7_2_AUDIT_LOGGING", "detail": f"Destination {fl['destination']} missing monitoring/audit logging."})
            if fl["retention_days"] > fl["purpose_max_retention_days"]:
                f_viols.append({"framework": "SOC2", "rule": "SOC2_C1_2_RETENTION_TTL", "detail": f"Retention ({fl['retention_days']}d) exceeds policy max ({fl['purpose_max_retention_days']}d)."})

        for v in f_viols:
            v_rec = dict(v)
            v_rec["flow_id"] = fl["flow_id"]
            direct_violations.append(v_rec)

        flow_audits.append({
            "flow_id": fl["flow_id"],
            "source": fl["source"],
            "destination": fl["destination"],
            "source_jurisdiction": src_n["jurisdiction"],
            "destination_jurisdiction": dst_n["jurisdiction"],
            "compliant": len(f_viols) == 0,
            "violation_count": len(f_viols),
            "violations": f_viols,
        })

    # 2. Transitive Multi-Hop Onward Cross-Border Transfer & Downstream Retention-TTL Creep Graph Analysis
    adj_flows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for fl in flows_norm:
        if fl["data_categories"] != ["anonymized"]:
            adj_flows[fl["source"]].append(fl)

    onward_transfer_violations: list[dict[str, Any]] = []
    eea_origins = sorted(nid for nid, n in node_map.items() if n["jurisdiction"] in (_EEA_EU_JURISDICTIONS | {"UK", "GB"}))
    for origin in eea_origins:
        # BFS over nodes tracking shortest path of flows
        q: deque[tuple[str, list[str], list[dict[str, Any]]]] = deque([(origin, [origin], [])])
        visited_best_hops: dict[str, int] = {origin: 0}
        while q:
            cur_id, node_path, edge_path = q.popleft()
            if len(edge_path) >= 2:
                dst_n = node_map[cur_id]
                if not _is_gdpr_adequate_destination(dst_n["jurisdiction"], dst_n["certifications"]):
                    last_edge = edge_path[-1]
                    ok_tx, tx_reason = _is_transfer_safeguard_valid(
                        dst_n["jurisdiction"], dst_n["certifications"], last_edge["transfer_mechanism"], last_edge["tia_completed"]
                    )
                    if not ok_tx:
                        onward_transfer_violations.append({
                            "rule": "GDPR_ART44_TRANSITIVE_ONWARD_TRANSFER",
                            "origin_eea_node": origin,
                            "terminal_non_adequate_node": cur_id,
                            "terminal_jurisdiction": dst_n["jurisdiction"],
                            "hop_count": len(edge_path),
                            "node_path": node_path,
                            "flow_path": [e["flow_id"] for e in edge_path],
                            "failing_hop_flow_id": last_edge["flow_id"],
                            "reason": tx_reason,
                        })
            for fl in adj_flows.get(cur_id, []):
                nxt = fl["destination"]
                if nxt in node_path:
                    continue
                next_hops = len(edge_path) + 1
                if nxt not in visited_best_hops or next_hops <= visited_best_hops[nxt]:
                    visited_best_hops[nxt] = next_hops
                    q.append((nxt, node_path + [nxt], edge_path + [fl]))

    # Downstream Retention-TTL Creep detection (upstream A->B feeds B->C with overlapping data & higher TTL)
    retention_creep_violations: list[dict[str, Any]] = []
    for fl1 in flows_norm:
        if fl1["data_categories"] == ["anonymized"]:
            continue
        c1 = set(fl1["data_categories"])
        for fl2 in adj_flows.get(fl1["destination"], []):
            if fl2["flow_id"] == fl1["flow_id"]:
                continue
            overlap = sorted(c1 & set(fl2["data_categories"]))
            if overlap and fl2["retention_days"] > fl1["retention_days"]:
                retention_creep_violations.append({
                    "rule": "RETENTION_TTL_DOWNSTREAM_CREEP",
                    "upstream_flow_id": fl1["flow_id"],
                    "downstream_flow_id": fl2["flow_id"],
                    "shared_node": fl1["destination"],
                    "overlapping_categories": overlap,
                    "upstream_retention_days": fl1["retention_days"],
                    "downstream_retention_days": fl2["retention_days"],
                    "creep_days": fl2["retention_days"] - fl1["retention_days"],
                })

    # 3. Exact UTC Breach Notification SLA Verifier
    breach_audits: list[dict[str, Any]] = []
    breach_violations_total = 0
    for inc in breaches_norm:
        disc_dt = datetime.fromisoformat(inc["discovered_utc"])
        auth_dt = datetime.fromisoformat(inc["notified_authority_utc"]) if inc["notified_authority_utc"] else None
        ind_dt = datetime.fromisoformat(inc["notified_individuals_utc"]) if inc["notified_individuals_utc"] else None
        asof_dt = datetime.fromisoformat(inc["as_of_utc"]) if inc["as_of_utc"] else None
        fws_b = set(inc["frameworks"])
        sla_checks: list[dict[str, Any]] = []

        # GDPR Art. 33 (72-hour supervisory authority SLA)
        if "GDPR" in fws_b and inc["risk_to_rights"] != "unlikely":
            gdpr_deadline = disc_dt + timedelta(hours=72)
            if auth_dt is not None:
                elapsed_s = (auth_dt - disc_dt).total_seconds()
                margin_s = (gdpr_deadline - auth_dt).total_seconds()
                ok_g33 = auth_dt <= gdpr_deadline
                status_g33 = "compliant_notified_within_72h" if ok_g33 else "breach_overdue_gdpr_72h"
            elif asof_dt is not None:
                elapsed_s = (asof_dt - disc_dt).total_seconds()
                margin_s = (gdpr_deadline - asof_dt).total_seconds()
                ok_g33 = asof_dt <= gdpr_deadline
                status_g33 = "pending_within_72h_window" if ok_g33 else "overdue_unnotified_gdpr_72h"
            else:
                elapsed_s = 0.0
                margin_s = 0.0
                ok_g33 = False
                status_g33 = "missing_authority_notification_gdpr_art33"
            sla_checks.append({
                "framework": "GDPR",
                "rule": "GDPR_ART33_72H_AUTHORITY_SLA",
                "deadline_utc": gdpr_deadline.isoformat(),
                "elapsed_hours": elapsed_s / 3600.0,
                "margin_hours": margin_s / 3600.0,
                "compliant": ok_g33,
                "status": status_g33,
            })

        # GDPR Art. 34 (High-risk data subject notification)
        if "GDPR" in fws_b and inc["risk_to_rights"] == "high":
            ok_g34 = ind_dt is not None
            sla_checks.append({
                "framework": "GDPR",
                "rule": "GDPR_ART34_HIGH_RISK_INDIVIDUAL_NOTICE",
                "deadline_utc": None,
                "elapsed_hours": ((ind_dt - disc_dt).total_seconds() / 3600.0) if ind_dt else None,
                "margin_hours": None,
                "compliant": ok_g34,
                "status": "notified_data_subjects" if ok_g34 else "missing_high_risk_individual_notice",
            })

        # HIPAA Breach Notification Rule (45 CFR 164.404 / 164.408)
        if "HIPAA" in fws_b and inc["phi_unsecured"]:
            hipaa_ind_deadline = disc_dt + timedelta(days=60)
            if ind_dt is not None:
                el_d = (ind_dt - disc_dt).total_seconds() / 86400.0
                mg_d = (hipaa_ind_deadline - ind_dt).total_seconds() / 86400.0
                ok_hi = ind_dt <= hipaa_ind_deadline
                st_hi = "compliant_notified_within_60d" if ok_hi else "breach_overdue_hipaa_60d"
            elif asof_dt is not None:
                el_d = (asof_dt - disc_dt).total_seconds() / 86400.0
                mg_d = (hipaa_ind_deadline - asof_dt).total_seconds() / 86400.0
                ok_hi = asof_dt <= hipaa_ind_deadline
                st_hi = "pending_within_60d_window" if ok_hi else "overdue_unnotified_hipaa_60d"
            else:
                el_d = 0.0
                mg_d = 0.0
                ok_hi = False
                st_hi = "missing_individual_notification_hipaa_164_404"
            sla_checks.append({
                "framework": "HIPAA",
                "rule": "HIPAA_164_404_60D_INDIVIDUAL_SLA",
                "deadline_utc": hipaa_ind_deadline.isoformat(),
                "elapsed_days": el_d,
                "margin_days": mg_d,
                "compliant": ok_hi,
                "status": st_hi,
            })

            # HHS Secretary rule: >= 500 individuals -> 60d from discovery (+ media notice); < 500 -> 60d after calendar year-end!
            is_large_breach = inc["affected_individuals"] >= 500
            if is_large_breach:
                hhs_deadline = disc_dt + timedelta(days=60)
                hhs_rule = "HIPAA_164_408_HHS_60D_LARGE_BREACH_GE500"
            else:
                year_end_utc = datetime(disc_dt.year, 12, 31, 23, 59, 59, tzinfo=timezone.utc)
                hhs_deadline = year_end_utc + timedelta(days=60)
                hhs_rule = "HIPAA_164_408_HHS_ANNUAL_LOG_LT500"
            if auth_dt is not None:
                el_hhs = (auth_dt - disc_dt).total_seconds() / 86400.0
                mg_hhs = (hhs_deadline - auth_dt).total_seconds() / 86400.0
                ok_hhs = auth_dt <= hhs_deadline
                st_hhs = "compliant_hhs_notified" if ok_hhs else "breach_overdue_hhs"
            elif asof_dt is not None:
                el_hhs = (asof_dt - disc_dt).total_seconds() / 86400.0
                mg_hhs = (hhs_deadline - asof_dt).total_seconds() / 86400.0
                ok_hhs = asof_dt <= hhs_deadline
                st_hhs = "pending_hhs_within_window" if ok_hhs else "overdue_unnotified_hhs"
            else:
                el_hhs = 0.0
                mg_hhs = 0.0
                ok_hhs = False
                st_hhs = "missing_hhs_notification"
            sla_checks.append({
                "framework": "HIPAA",
                "rule": hhs_rule,
                "media_notice_required": is_large_breach,
                "deadline_utc": hhs_deadline.isoformat(),
                "elapsed_days": el_hhs,
                "margin_days": mg_hhs,
                "compliant": ok_hhs,
                "status": st_hhs,
            })

        # SOC2 Contractual Security Incident SLA
        if "SOC2" in fws_b:
            soc2_deadline = disc_dt + timedelta(hours=soc2_sla_h)
            ref_dt = auth_dt or ind_dt
            if ref_dt is not None:
                el_s2 = (ref_dt - disc_dt).total_seconds() / 3600.0
                mg_s2 = (soc2_deadline - ref_dt).total_seconds() / 3600.0
                ok_s2 = ref_dt <= soc2_deadline
                st_s2 = "compliant_soc2_sla" if ok_s2 else "breach_overdue_soc2_sla"
            elif asof_dt is not None:
                el_s2 = (asof_dt - disc_dt).total_seconds() / 3600.0
                mg_s2 = (soc2_deadline - asof_dt).total_seconds() / 3600.0
                ok_s2 = asof_dt <= soc2_deadline
                st_s2 = "pending_soc2_within_window" if ok_s2 else "overdue_unnotified_soc2"
            else:
                el_s2 = 0.0
                mg_s2 = 0.0
                ok_s2 = False
                st_s2 = "missing_soc2_incident_notice"
            sla_checks.append({
                "framework": "SOC2",
                "rule": "SOC2_INCIDENT_NOTIFICATION_SLA",
                "deadline_utc": soc2_deadline.isoformat(),
                "elapsed_hours": el_s2,
                "margin_hours": mg_s2,
                "compliant": ok_s2,
                "status": st_s2,
            })

        inc_fail = sum(1 for sc in sla_checks if not sc["compliant"])
        breach_violations_total += inc_fail
        breach_audits.append({
            "incident_id": inc["incident_id"],
            "discovered_utc": inc["discovered_utc"],
            "affected_individuals": inc["affected_individuals"],
            "all_slas_compliant": inc_fail == 0,
            "failed_sla_count": inc_fail,
            "sla_checks": sla_checks,
        })

    compliant_flow_count = sum(1 for fa in flow_audits if fa["compliant"])
    total_flow_count = len(flow_audits)
    flow_coverage = (compliant_flow_count / total_flow_count) if total_flow_count > 0 else 1.0
    lawful_basis_coverage = (gdpr_lawful_covered / gdpr_flows_total) if gdpr_flows_total > 0 else 1.0
    overall_compliant = (
        len(direct_violations) == 0
        and len(onward_transfer_violations) == 0
        and len(retention_creep_violations) == 0
        and breach_violations_total == 0
    )

    result = {
        "overall_compliant": overall_compliant,
        "summary_metrics": {
            "node_count": len(nodes_norm),
            "flow_count": total_flow_count,
            "compliant_flow_count": compliant_flow_count,
            "flow_compliance_ratio": flow_coverage,
            "gdpr_lawful_basis_coverage_ratio": lawful_basis_coverage,
            "direct_violation_count": len(direct_violations),
            "transitive_onward_transfer_violation_count": len(onward_transfer_violations),
            "retention_creep_violation_count": len(retention_creep_violations),
            "breach_sla_violation_count": breach_violations_total,
        },
        "flow_audits": flow_audits,
        "direct_violations": direct_violations,
        "transitive_onward_transfer_violations": onward_transfer_violations,
        "retention_creep_violations": retention_creep_violations,
        "breach_sla_audits": breach_audits,
    }

    normalized_inputs = {
        "soc2_sla_hours": soc2_sla_h,
        "nodes": nodes_norm,
        "flows": flows_norm,
        "breach_incidents": breaches_norm,
    }

    checks, residuals = _verify_privacy_certificate(normalized_inputs, result)
    return _seal_verified_response(
        "privacy_gdpr_hipaa_soc2_graph", normalized_inputs, result, checks, residuals
    )


def _verify_privacy_certificate(
    inputs: Mapping[str, Any],
    result: Mapping[str, Any],
) -> tuple[dict[str, bool], dict[str, Any]]:
    """Independent verifier for GDPR/HIPAA/SOC2 graph reachability, violations & UTC SLA arithmetic."""
    node_map = {n["node_id"]: n for n in inputs["nodes"]}
    flow_map = {f["flow_id"]: f for f in inputs["flows"]}
    inc_map = {b["incident_id"]: b for b in inputs["breach_incidents"]}

    # 1. Verify summary counts & compliance ratio arithmetic
    sm = result["summary_metrics"]
    comp_cnt = sum(1 for fa in result["flow_audits"] if fa["compliant"])
    tot_cnt = len(inputs["flows"])
    exp_ratio = (comp_cnt / tot_cnt) if tot_cnt > 0 else 1.0
    ratio_err = abs(sm["flow_compliance_ratio"] - exp_ratio)
    counts_ok = (
        sm["node_count"] == len(inputs["nodes"])
        and sm["flow_count"] == tot_cnt
        and sm["compliant_flow_count"] == comp_cnt
        and sm["direct_violation_count"] == len(result["direct_violations"])
        and sm["transitive_onward_transfer_violation_count"] == len(result["transitive_onward_transfer_violations"])
        and sm["retention_creep_violation_count"] == len(result["retention_creep_violations"])
        and ratio_err < 1.0e-12
    )

    # 1b. Independently verify every flow's direct statutory compliance flag against raw inputs
    direct_audit_ok = len(result["flow_audits"]) == len(inputs["flows"])
    fa_by_id = {fa["flow_id"]: fa for fa in result["flow_audits"]}
    for fl in inputs["flows"]:
        fa = fa_by_id.get(fl["flow_id"])
        if fa is None:
            direct_audit_ok = False
            break
        src_n = node_map[fl["source"]]
        dst_n = node_map[fl["destination"]]
        is_anon = fl["data_categories"] == ["anonymized"]
        cats_s = set(fl["data_categories"])
        fws_s = set(fl["frameworks"])
        has_sp = bool(cats_s & _SPECIAL_DATA_CATEGORIES)
        has_phi = "phi" in cats_s
        gdpr_on = ("GDPR" in fws_s) or (src_n["jurisdiction"] in _EEA_EU_JURISDICTIONS) or (dst_n["jurisdiction"] in _EEA_EU_JURISDICTIONS)
        hipaa_on = ("HIPAA" in fws_s) or has_phi or src_n["role"] in ("covered_entity", "business_associate") or dst_n["role"] in ("covered_entity", "business_associate")
        soc2_on = "SOC2" in fws_s
        exp_fail = False
        if gdpr_on and not is_anon:
            if fl["lawful_basis"] not in _GDPR_ART6_BASES:
                exp_fail = True
            if has_sp and fl["special_category_exception"] not in _GDPR_ART9_EXCEPTIONS:
                exp_fail = True
            if dst_n["role"] in ("processor", "sub_processor") and src_n["role"] in ("controller", "processor") and not fl["dpa_in_place"]:
                exp_fail = True
            if src_n["jurisdiction"] in (_EEA_EU_JURISDICTIONS | {"UK", "GB"}):
                ok_tx, _ = _is_transfer_safeguard_valid(dst_n["jurisdiction"], dst_n["certifications"], fl["transfer_mechanism"], fl["tia_completed"])
                if not ok_tx:
                    exp_fail = True
            if fl["retention_days"] > fl["purpose_max_retention_days"] or not fl["encryption_in_transit"] or not dst_n["encryption_at_rest"]:
                exp_fail = True
        if hipaa_on and not is_anon and (has_phi or "HIPAA" in fws_s):
            if (dst_n["role"] in ("business_associate", "processor", "sub_processor") and not fl["baa_in_place"]) or (not fl["encryption_in_transit"]) or (not dst_n["encryption_at_rest"]) or (not dst_n["access_control_rbac"]) or (not dst_n["audit_logging"]):
                exp_fail = True
        if soc2_on:
            if (not dst_n["access_control_rbac"]) or (not fl["encryption_in_transit"]) or (not dst_n["encryption_at_rest"]) or (not dst_n["audit_logging"]) or (fl["retention_days"] > fl["purpose_max_retention_days"]):
                exp_fail = True
        if fa["compliant"] != (not exp_fail):
            direct_audit_ok = False

    # 2. Independently verify every transitive onward transfer witness path exists and is genuinely non-adequate/unprotected
    onward_ok = True
    for ov in result["transitive_onward_transfer_violations"]:
        npath = ov["node_path"]
        fpath = ov["flow_path"]
        if len(fpath) != len(npath) - 1 or len(fpath) < 2:
            onward_ok = False
            break
        for i, fid in enumerate(fpath):
            fl = flow_map.get(fid)
            if fl is None or fl["source"] != npath[i] or fl["destination"] != npath[i + 1]:
                onward_ok = False
                break
        dst_n = node_map.get(npath[-1])
        last_fl = flow_map.get(fpath[-1])
        if dst_n is None or last_fl is None:
            onward_ok = False
        else:
            ok_tx, _ = _is_transfer_safeguard_valid(
                dst_n["jurisdiction"], dst_n["certifications"], last_fl["transfer_mechanism"], last_fl["tia_completed"]
            )
            if ok_tx:
                onward_ok = False

    # 3. Independently verify every retention-creep witness
    creep_ok = True
    for rc in result["retention_creep_violations"]:
        f1 = flow_map.get(rc["upstream_flow_id"])
        f2 = flow_map.get(rc["downstream_flow_id"])
        if f1 is None or f2 is None:
            creep_ok = False
            break
        if f1["destination"] != f2["source"] or f2["retention_days"] <= f1["retention_days"]:
            creep_ok = False
            break
        if rc["creep_days"] != (f2["retention_days"] - f1["retention_days"]):
            creep_ok = False

    # 4. Independently verify EVERY breach incident UTC deadline & elapsed/margin arithmetic
    max_sla_sec_err = 0.0
    breach_ok = True
    for ba in result["breach_sla_audits"]:
        inc = inc_map.get(ba["incident_id"])
        if inc is None:
            breach_ok = False
            break
        disc_dt = datetime.fromisoformat(inc["discovered_utc"])
        auth_dt = datetime.fromisoformat(inc["notified_authority_utc"]) if inc["notified_authority_utc"] else None
        ind_dt = datetime.fromisoformat(inc["notified_individuals_utc"]) if inc["notified_individuals_utc"] else None
        asof_dt = datetime.fromisoformat(inc["as_of_utc"]) if inc["as_of_utc"] else None
        for sc in ba["sla_checks"]:
            rule = sc["rule"]
            if rule == "GDPR_ART33_72H_AUTHORITY_SLA":
                exp_dl = disc_dt + timedelta(hours=72)
                if sc["deadline_utc"] != exp_dl.isoformat():
                    breach_ok = False
                ref_t = auth_dt or asof_dt
                if ref_t is not None:
                    exp_el = (ref_t - disc_dt).total_seconds()
                    exp_mg = (exp_dl - ref_t).total_seconds()
                    max_sla_sec_err = max(max_sla_sec_err, abs(sc["elapsed_hours"] * 3600.0 - exp_el), abs(sc["margin_hours"] * 3600.0 - exp_mg))
                    if sc["compliant"] != (ref_t <= exp_dl):
                        breach_ok = False
            elif rule == "HIPAA_164_404_60D_INDIVIDUAL_SLA":
                exp_dl = disc_dt + timedelta(days=60)
                if sc["deadline_utc"] != exp_dl.isoformat():
                    breach_ok = False
                ref_t = ind_dt or asof_dt
                if ref_t is not None:
                    exp_mg = (exp_dl - ref_t).total_seconds()
                    max_sla_sec_err = max(max_sla_sec_err, abs(sc["margin_days"] * 86400.0 - exp_mg))
                    if sc["compliant"] != (ref_t <= exp_dl):
                        breach_ok = False
            elif rule in ("HIPAA_164_408_HHS_60D_LARGE_BREACH_GE500", "HIPAA_164_408_HHS_ANNUAL_LOG_LT500"):
                if inc["affected_individuals"] >= 500:
                    exp_dl = disc_dt + timedelta(days=60)
                else:
                    exp_dl = datetime(disc_dt.year, 12, 31, 23, 59, 59, tzinfo=timezone.utc) + timedelta(days=60)
                if sc["deadline_utc"] != exp_dl.isoformat():
                    breach_ok = False
                ref_t = auth_dt or asof_dt
                if ref_t is not None and sc["compliant"] != (ref_t <= exp_dl):
                    breach_ok = False

    # 5. Overall compliance flag consistency
    exp_overall = (
        len(result["direct_violations"]) == 0
        and len(result["transitive_onward_transfer_violations"]) == 0
        and len(result["retention_creep_violations"]) == 0
        and sm["breach_sla_violation_count"] == 0
    )
    overall_ok = result["overall_compliant"] == exp_overall

    checks = {
        "privacy_graph_counts_and_coverage_ratio_exact": counts_ok and direct_audit_ok,
        "transitive_onward_transfer_witnesses_verified": onward_ok,
        "downstream_retention_creep_witnesses_verified": creep_ok,
        "utc_breach_sla_deadlines_and_margins_exact": breach_ok and max_sla_sec_err < 1.0e-6,
        "overall_compliance_verdict_consistent": overall_ok,
    }
    residuals = {
        "flow_compliance_ratio_err": ratio_err,
        "max_breach_sla_timing_err_sec": max_sla_sec_err,
        "total_violations": (
            len(result["direct_violations"])
            + len(result["transitive_onward_transfer_violations"])
            + len(result["retention_creep_violations"])
            + sm["breach_sla_violation_count"]
        ),
    }
    return checks, residuals


# ---------------------------------------------------------------------------
# 9. OpenAI Tool Schema & Unified Anti-Tamper Certificate Verifier
# ---------------------------------------------------------------------------

_ACTION_HANDLERS: dict[str, Any] = {
    "deontic_hohfeldian_normative_logic": solve_deontic_hohfeldian_normative_logic,
    "contract_deadline_and_limitations_calendar": solve_contract_deadline_and_limitations_calendar,
    "patent_claim_dag_and_prior_art": solve_patent_claim_dag_and_prior_art,
    "cap_table_waterfall_antidilution": solve_cap_table_waterfall_antidilution,
    "antitrust_horizontal_merger_screen": solve_antitrust_horizontal_merger_screen,
    "privacy_gdpr_hipaa_soc2_graph": solve_privacy_gdpr_hipaa_soc2_graph,
}

_DOMAIN_VERIFIERS: dict[str, Any] = {
    "deontic_hohfeldian_normative_logic": _verify_deontic_certificate,
    "contract_deadline_and_limitations_calendar": _verify_calendar_certificate,
    "patent_claim_dag_and_prior_art": _verify_patent_certificate,
    "cap_table_waterfall_antidilution": _verify_cap_table_certificate,
    "antitrust_horizontal_merger_screen": _verify_antitrust_certificate,
    "privacy_gdpr_hipaa_soc2_graph": _verify_privacy_certificate,
}


def get_openai_tool_schema() -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": TOOL_NAME,
            "description": (
                "Wave-76A Tool #187 — Machine-checked legal, deontic, contract calendar, patent claim DAG, "
                "exact rational (Fraction) cap-table liquidation waterfall, DOJ/FTC 2023 antitrust merger "
                "screening (HHI/GUPPI/Bertrand/CMCR/Cournot), and GDPR/HIPAA/SOC2 privacy data-flow "
                "obligation oracle with independent SHA-256 certificates."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": list(VALID_ACTIONS),
                        "description": "Legal/regulatory computation engine to invoke.",
                    },
                    "params": {
                        "type": "object",
                        "description": "Optional nested parameter object for the selected action (top-level keys also accepted).",
                    },
                },
                "required": ["action"],
                "additionalProperties": True,
            },
        },
    }


LEGAL_DEONTIC_CONTRACT_ORACLE_SCHEMA = get_openai_tool_schema()
OPENAI_TOOL_SCHEMA = LEGAL_DEONTIC_CONTRACT_ORACLE_SCHEMA
TOOL_SCHEMA = LEGAL_DEONTIC_CONTRACT_ORACLE_SCHEMA


def verify_oracle_response_certificate(response: Mapping[str, Any]) -> dict[str, Any]:
    """Independently re-verify SHA-256 digests (constant-time) AND domain proof invariants."""
    reasons: list[str] = []
    if not isinstance(response, Mapping):
        return {"valid": False, "reasons": ["Response must be a JSON object."]}

    if response.get("ok") is not True or response.get("certificate_verified") is not True:
        reasons.append("Response ok/certificate_verified flag is not True.")
    if not validate_owner_sovereign_contract(response.get("owner_sovereign")):
        reasons.append("Owner-sovereign contract missing or mutated.")

    action = response.get("action")
    if action not in _DOMAIN_VERIFIERS:
        return {"valid": False, "reasons": [f"Unknown or missing action: {action!r}."]}

    cert = response.get("certificate")
    inputs = response.get("inputs")
    result = response.get("result")
    if not isinstance(cert, Mapping) or not isinstance(inputs, Mapping) or not isinstance(result, Mapping):
        return {"valid": False, "reasons": ["Response missing 'certificate', 'inputs', or 'result' object."]}

    # 1. Constant-time cryptographic SHA-256 verification
    try:
        clean_in = _sanitize_for_strict_json(inputs)
        clean_res = _sanitize_for_strict_json(result)
        exp_in_sha = _canonical_sha256(clean_in)
        exp_res_sha = _canonical_sha256(clean_res)
    except Exception as exc:
        return {"valid": False, "reasons": [f"Non-finite or invalid JSON in response: {exc}"]}

    if not hmac.compare_digest(exp_in_sha, str(cert.get("inputs_sha256", ""))):
        reasons.append("certificate.inputs_sha256 mismatch.")
    if not hmac.compare_digest(exp_res_sha, str(cert.get("result_sha256", ""))):
        reasons.append("certificate.result_sha256 mismatch.")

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
    got_cert_sha = str(cert.get("sha256", ""))
    got_top_sha = str(response.get("sha256", ""))
    if not hmac.compare_digest(exp_cert_sha, got_cert_sha):
        reasons.append("certificate.sha256 mismatch.")
    if not hmac.compare_digest(exp_cert_sha, got_top_sha):
        reasons.append("top-level response.sha256 mismatch.")

    if cert.get("action") != action:
        reasons.append("certificate.action does not match response.action.")
    if cert.get("all_checks_passed") is not True:
        reasons.append("certificate.all_checks_passed is not True.")

    # 2. Independent domain mathematical / logical re-verification (defeats full-rehash forgery!)
    re_checks: dict[str, bool] = {}
    re_residuals: dict[str, Any] = {}
    try:
        re_checks, re_residuals = _DOMAIN_VERIFIERS[action](clean_in, clean_res)
    except Exception as exc:
        reasons.append(f"Domain independent verifier threw error: {type(exc).__name__}: {exc}")
    else:
        failed_re = [k for k, v in re_checks.items() if v is not True]
        if failed_re:
            reasons.append(f"Independent domain re-verification failed checks: {failed_re}.")

    return {
        "valid": len(reasons) == 0,
        "action": action,
        "reasons": reasons,
        "reverified_checks": re_checks,
        "reverified_residuals": re_residuals,
        "sha256": exp_cert_sha,
    }


# ---------------------------------------------------------------------------
# 10. Unified Multi-Form Dispatcher
# ---------------------------------------------------------------------------


def dispatch_legal_deontic_contract_oracle(
    payload: Any = _UNSET,
    params: Any = _UNSET,
    *,
    action: str | None = None,
) -> dict[str, Any]:
    """Unified fail-closed entry point for all 6 Wave-76A Legal/Compliance Oracle engines.

    Supports all standard call conventions:
      - dispatch({"action": "...", ...})
      - dispatch({"action": "...", "params": {...}})
      - dispatch("action_name", {...})
      - dispatch('{"action": "...", ...}')
      - dispatch("action_name", '{"...": ...}')
      - dispatch(action="action_name", payload={...})
    """
    chosen_action: str | None = None
    try:
        if action is not None:
            chosen_action = _assert_strict_str(action, "action")
            if payload is _UNSET or payload is None:
                p_dict: dict[str, Any] = {}
            elif isinstance(payload, str):
                p_dict = _decode_json_object_str(payload, "payload")
            elif isinstance(payload, Mapping):
                p_dict = dict(payload)
            else:
                return _error_response(
                    f"When 'action' kwarg is provided, 'payload' must be a dict or JSON object string, got {type(payload).__name__}.",
                    action=chosen_action,
                    code="INVALID_PAYLOAD",
                )
        elif params is not _UNSET:
            if not isinstance(payload, str) or not payload.strip():
                return _error_response("First argument must be a non-empty action name string.", code="INVALID_ACTION")
            chosen_action = payload.strip()
            if params is None:
                return _error_response("Second argument 'params' cannot be None.", action=chosen_action, code="INVALID_PAYLOAD")
            if isinstance(params, str):
                p_dict = _decode_json_object_str(params, "params")
            elif isinstance(params, Mapping):
                p_dict = dict(params)
            else:
                return _error_response(
                    f"Second argument 'params' must be a dict or JSON object string, got {type(params).__name__}.",
                    action=chosen_action,
                    code="INVALID_PAYLOAD",
                )
        else:
            if payload is _UNSET or payload is None:
                return _error_response("Payload cannot be None or omitted.", code="NONE_ARGS")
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
    except LegalOracleError as exc:
        return _error_response(str(exc), action=chosen_action, code=exc.code)
    except json.JSONDecodeError as exc:
        return _error_response(f"Malformed JSON payload: {exc.msg}", action=chosen_action, code="MALFORMED_JSON")
    except Exception as exc:
        return _error_response(
            f"Internal fail-closed rejection: {type(exc).__name__}: {exc}",
            action=chosen_action,
            code="INTERNAL_REJECTION",
        )


dispatch_legal_deontic_contract_patent_compliance_oracle = dispatch_legal_deontic_contract_oracle
run_legal_deontic_contract_oracle = dispatch_legal_deontic_contract_oracle
dispatch = dispatch_legal_deontic_contract_oracle
run_tool = dispatch_legal_deontic_contract_oracle
execute_tool = dispatch_legal_deontic_contract_oracle


# ---------------------------------------------------------------------------
# 11. 16-Invariant Self-Certification Suite & Constant-Time Receipt Verifier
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

    if not validate_owner_sovereign_contract(receipt.get("owner_sovereign")):
        reasons.append("owner_sovereign contract invalid.")
    if payload.get("all_invariants_passed") is not True:
        reasons.append("all_invariants_passed is not True.")
    checks = payload.get("checks")
    if not isinstance(checks, Mapping) or len(checks) != 16 or not all(v is True for v in checks.values()):
        reasons.append("Invariants check map incomplete (expected 16/16 True).")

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


def run_self_certification(
    out_path: str | Path | None = None,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Execute 16 strict end-to-end legal/mathematical invariants and seal SHA-256 receipt."""
    t0 = time.perf_counter()
    checks: dict[str, bool] = {}

    # Inv 01: Deontic Lex Superior/Specialis/Posterior resolution, Hohfeldian squares & SAT witness
    r_deon = dispatch_legal_deontic_contract_oracle({"action": "deontic_hohfeldian_normative_logic"})
    in_rules_01 = set(r_deon["result"]["grounded_extension"]["in_rules"])
    out_rules_01 = set(r_deon["result"]["grounded_extension"]["out_rules"])
    sat_01 = r_deon["result"]["sat_realizability"]
    checks["inv01_deontic_lex_priority_resolution_and_sat_witness"] = bool(
        r_deon.get("ok")
        and r_deon.get("certificate_verified")
        and "R_STATUTE_SUBPOENA" in in_rules_01
        and "R_NDA_GENERAL" in out_rules_01
        and not r_deon["result"]["normative_deadlock_present"]
        and sat_01["in_extension_realizable"] is True
        and sat_01["in_extension_model"].get("vendor::preserve_audit_logs") is True
        and r_deon["certificate"]["residuals"]["sat_constraint_violations"] == 0
    )

    # Inv 02: Deontic symmetrical deadlock O(a) ^ F(a), SDL implication deadlock, & explicit waiver defeat
    r_dead = dispatch_legal_deontic_contract_oracle({
        "action": "deontic_hohfeldian_normative_logic",
        "facts": {"triggered": True},
        "implications": [{"if_action": "export_logs", "implies_action": "copy_pii"}],
        "rules": [
            {"rule_id": "R_OBL_A", "modality": "O", "action": "export_logs", "actor": "ops", "conditions": ["triggered"], "authority_rank": 50, "enacted_date": "2025-01-01"},
            {"rule_id": "R_FORB_B", "modality": "F", "action": "copy_pii", "actor": "ops", "conditions": ["triggered"], "authority_rank": 50, "enacted_date": "2025-01-01"},
            {"rule_id": "R_OBL_WAIVED", "modality": "O", "action": "audit_now", "actor": "ops", "conditions": ["triggered"], "authority_rank": 40, "enacted_date": "2024-01-01"},
            {"rule_id": "R_WAIVER", "modality": "W", "action": "audit_now", "actor": "ops", "conditions": ["triggered"], "authority_rank": 40, "enacted_date": "2025-06-01", "overrides_rules": ["R_OBL_WAIVED"]},
        ],
    })
    checks["inv02_deontic_unresolved_deadlock_waiver_and_implication_closure"] = bool(
        r_dead.get("ok")
        and r_dead.get("certificate_verified")
        and r_dead["result"]["normative_deadlock_present"] is True
        and len(r_dead["result"]["unresolved_deadlocks"]) >= 1
        and r_dead["result"]["sat_realizability"]["full_active_realizable"] is False
        and len(r_dead["result"]["sat_realizability"]["full_active_unsat_core"]) >= 2
        and "R_WAIVER" in r_dead["result"]["grounded_extension"]["in_rules"]
        and "R_OBL_WAIVED" in r_dead["result"]["grounded_extension"]["out_rules"]
    )

    # Inv 03: Contract calendar business days, US Federal observed Independence Day (Jul 3, 2026) & overlapping tolling deduplication
    r_cal = dispatch_legal_deontic_contract_oracle({"action": "contract_deadline_and_limitations_calendar"})
    skipped_hols_s1 = [h["date"] for h in r_cal["result"]["stage_witnesses"][0]["skipped_holidays"]]
    checks["inv03_contract_business_day_holidays_and_overlapping_tolling"] = bool(
        r_cal.get("ok")
        and r_cal.get("certificate_verified")
        and r_cal["result"]["tolling_summary"]["merged_union_days"] == 5  # Jul 6..10 (Jul 8-9 deduplicated!)
        and r_cal["result"]["tolling_summary"]["overlap_deduplicated_days"] == 2
        and r_cal["certificate"]["residuals"]["max_stage_day_count_residual"] == 0
        and len(r_cal["result"]["stage_witnesses"]) == 3
        and ("2026-07-03" in skipped_hols_s1 or "2026-07-03" in [h["date"] for sw in r_cal["result"]["stage_witnesses"] for h in sw["skipped_holidays"]])
    )

    # Inv 04: Contract SoL vs non-tolled Statute of Repose outer bar + UK Good Friday / Easter Monday + leap-day Feb 29
    r_cal_uk = dispatch_legal_deontic_contract_oracle({
        "action": "contract_deadline_and_limitations_calendar",
        "jurisdiction": "UK_EW",
        "trigger_date": "2026-04-02",
        "stages": [{"stage_name": "uk_easter_cure", "duration": 2, "count_mode": "business_days"}],
        "tolling_intervals": [{"name": "discovery_stay", "start_date": "2025-06-01", "end_date": "2025-12-31", "kind": "discovery_tolling"}],
        "statute_of_limitations": {
            "accrual_date": "2024-02-29",
            "limitations_years": 2,
            "repose_start_date": "2021-01-15",
            "repose_years": 5,
            "apply_tolling": True,
            "filing_date": "2026-02-01",
        },
    })
    uk_hols_skipped = {h["date"] for h in r_cal_uk["result"]["stage_witnesses"][0]["skipped_holidays"]}
    sol_uk = r_cal_uk["result"]["statute_of_limitations_result"]
    checks["inv04_contract_statute_of_limitations_vs_repose_and_leap_year"] = bool(
        r_cal_uk.get("ok")
        and r_cal_uk.get("certificate_verified")
        and "2026-04-03" in uk_hols_skipped  # Good Friday 2026
        and "2026-04-06" in uk_hols_skipped  # Easter Monday 2026
        and r_cal_uk["result"]["final_chain_deadline"] == "2026-04-08"
        and sol_uk["repose_bar_binding"] is True
        and sol_uk["repose_deadline"] == "2026-01-15"
        and sol_uk["effective_filing_deadline"] == "2026-01-15"
        and sol_uk["filing_analysis"]["timely"] is False
        and sol_uk["filing_analysis"]["days_margin"] == -17
    )

    # Inv 05: Patent claim DAG, Markush species count, exact USPTO MDC multiplicity fees & §102/§103 minimal cover
    r_pat = dispatch_legal_deontic_contract_oracle({"action": "patent_claim_dag_and_prior_art"})
    pa_by_c = {x["claim_number"]: x for x in r_pat["result"]["prior_art_analysis"]}
    checks["inv05_patent_claim_dag_fees_and_102_103_minimal_cover"] = bool(
        r_pat.get("ok")
        and r_pat.get("certificate_verified")
        and r_pat["result"]["dag_statutorily_valid"] is True
        and r_pat["result"]["statutory_fees"]["total_statutory_claim_count"] == 5  # C1=1, C2=1, C3=1, C4(MDC on 2,3)=2 -> sum=5
        and r_pat["result"]["statutory_fees"]["total_claim_fees_usd"]["exact"] == "370/1"  # $925 * 2/5 (small) = $370
        and pa_by_c[1]["any_branch_anticipated_102"] is True
        and pa_by_c[2]["any_branch_anticipated_102"] is False
        and pa_by_c[2]["branches"][0]["min_103_cover_size"] == 2
        and pa_by_c[4]["any_branch_covered_103"] is False  # quantum_imu is novel!
        and r_pat["certificate"]["residuals"]["statutory_fee_exact_fraction_residual"] == "0/1"
    )

    # Inv 06: Patent cycle detection, 35 U.S.C. 112(e) MDC-on-MDC, Markush broadening & antecedent-basis failure
    r_pat_bad_cyc = dispatch_legal_deontic_contract_oracle({
        "action": "patent_claim_dag_and_prior_art",
        "claims": [
            {"claim_number": 1, "depends_on": [2], "elements": ["a"]},
            {"claim_number": 2, "depends_on": [1], "elements": ["b"]},
        ],
    })
    r_pat_bad_stat = dispatch_legal_deontic_contract_oracle({
        "action": "patent_claim_dag_and_prior_art",
        "claims": [
            {"claim_number": 1, "depends_on": [], "elements": ["sensor"], "markush_groups": {"metal": ["Cu", "Ag"]}, "introduced_terms": ["sensor"]},
            {"claim_number": 2, "depends_on": [1], "elements": ["filter"], "markush_groups": {"metal": ["Cu", "Au"]}},  # Au broadens!
            {"claim_number": 3, "depends_on": [1, 2], "elements": ["dac"]},
            {"claim_number": 4, "depends_on": [2, 3], "elements": ["amp"], "text": "The apparatus of claim 2 or 3 wherein said flux capacitor stabilizes the output."},
        ],
    })
    checks["inv06_patent_cycle_mdc_on_mdc_and_antecedent_basis_detection"] = bool(
        r_pat_bad_cyc.get("ok")
        and r_pat_bad_cyc.get("certificate_verified")
        and r_pat_bad_cyc["result"]["dag_is_acyclic"] is False
        and len(r_pat_bad_cyc["result"]["cycles_detected"]) == 1
        and r_pat_bad_stat.get("ok")
        and r_pat_bad_stat.get("certificate_verified")
        and r_pat_bad_stat["result"]["dag_statutorily_valid"] is False
        and len(r_pat_bad_stat["result"]["mdc_on_mdc_violations"]) == 1
        and len(r_pat_bad_stat["result"]["markush_broadening_violations"]) == 1
        and len(r_pat_bad_stat["result"]["antecedent_basis_violations"]) >= 1
    )

    # Inv 07: Exact Fraction cap-table waterfall with seniority tiers, capped participation, options & 0-penny residual
    r_cap = dispatch_legal_deontic_contract_oracle({"action": "cap_table_waterfall_antidilution"})
    checks["inv07_cap_table_exact_fraction_waterfall_and_penny_conservation"] = bool(
        r_cap.get("ok")
        and r_cap.get("certificate_verified")
        and r_cap["result"]["exact_conservation_residual"] == "0/1"
        and r_cap["result"]["penny_conservation_residual_cents"] == 0
        and r_cap["certificate"]["residuals"]["exact_fraction_conservation_residual"] == "0/1"
        and len(r_cap["result"]["waterfall_breakpoints"]) >= 2
    )

    # Inv 08: Exact Fraction BBWA vs Full-Ratchet anti-dilution & exact closed-form option-pool shuffle
    ad_res = r_cap["result"]["anti_dilution_analysis"]
    ad_by_cls = {x["class_name"]: x for x in ad_res["class_adjustments"]}
    ops_res = r_cap["result"]["option_pool_shuffle_analysis"]
    # Also test BBWA down-round on Series A (OIP=5, new_price=2.5)
    r_cap_bbwa = dispatch_legal_deontic_contract_oracle({
        "action": "cap_table_waterfall_antidilution",
        "exit_proceeds": "33333333/3",  # repeating rational exit proceeds!
        "unallocated_option_pool_shares": "1000000",
        "classes": [
            {"name": "Common", "security_type": "common", "shares": "6000000"},
            {"name": "Series_A", "security_type": "preferred", "shares": "3000000", "original_issue_price": "4", "seniority_tier": 1, "participating": False, "anti_dilution": "broad_based_weighted_average"},
            {"name": "Series_B", "security_type": "preferred", "shares": "1000000", "original_issue_price": "4", "seniority_tier": 1, "participating": False, "anti_dilution": "full_ratchet"},
        ],
        "down_round": {"new_money": "4000000", "new_price_per_share": "2", "apply_to_waterfall": True},
        "option_pool_shuffle": {"pre_money_valuation": "20000000", "new_investment": "5000000", "target_post_money_pool_pct": "3/20"},
    })
    bbwa_map = {x["class_name"]: x for x in r_cap_bbwa["result"]["anti_dilution_analysis"]["class_adjustments"]}
    # A_broad = 6M + 3M + 1M + 1M = 11M; B = 4M/4 = 1M; C = 4M/2 = 2M => CP_new = 4 * (11+1)/(11+2) = 48/13!
    checks["inv08_cap_table_antidilution_bbwa_full_ratchet_and_option_shuffle"] = bool(
        r_cap_bbwa.get("ok")
        and r_cap_bbwa.get("certificate_verified")
        and ad_by_cls["Series_B_Preferred"]["cp_new"]["exact"] == "3/1"
        and ad_by_cls["Series_A_Preferred"]["triggered"] is False  # new_price=3 > cp_old=2
        and ops_res["achieved_post_money_pool_pct"]["exact"] == "3/20"
        and bbwa_map["Series_A"]["cp_new"]["exact"] == "48/13"
        and bbwa_map["Series_B"]["cp_new"]["exact"] == "2/1"
        and r_cap_bbwa["result"]["exact_conservation_residual"] == "0/1"
        and r_cap_bbwa["result"]["penny_conservation_residual_cents"] == 0
        and r_cap_bbwa["certificate"]["residuals"]["anti_dilution_exact_residual"] == "0/1"
        and r_cap_bbwa["certificate"]["residuals"]["option_pool_shuffle_exact_residual"] == "0/1"
    )

    # Inv 09: Antitrust HHI/Delta-HHI algebra, DOJ/FTC 2023 Guideline 1 Criterion A & B & Cournot Cowling-Waterson
    r_anti = dispatch_legal_deontic_contract_oracle({"action": "antitrust_horizontal_merger_screen"})
    # Test Criterion B ONLY (HHI_post <= 1800, yet merged_share > 30% & Delta_HHI > 100!)
    # e.g., Firm1=29%, Firm2=2% => merged=31% (>30%), Delta_HHI=2*29*2=116 (>100), rest = 69 firms of 1% => HHI_post = 961 + 69 = 1030 (<=1800)!
    firms_crit_b = [{"firm_id": "Leader", "share": 0.29}, {"firm_id": "Target", "share": 0.02}] + [
        {"firm_id": f"Fringe_{i}", "share": 0.01} for i in range(69)
    ]
    r_anti_b = dispatch_legal_deontic_contract_oracle({
        "action": "antitrust_horizontal_merger_screen",
        "firms": firms_crit_b,
        "merging_firms": ["Leader", "Target"],
        "market_elasticity": 2.0,
    })
    checks["inv09_antitrust_hhi_delta_2023_guidelines_and_cournot_lerner"] = bool(
        r_anti.get("ok")
        and r_anti.get("certificate_verified")
        and abs(r_anti["result"]["concentration"]["delta_hhi"] - 2.0 * 28.0 * 18.0) < 1.0e-10
        and r_anti["result"]["guidelines_2023_doj_ftc"]["structural_presumption_triggered"] is True
        and r_anti["certificate"]["residuals"]["cowling_waterson_lerner_hhi_err"] < 1.0e-13
        and r_anti_b.get("ok")
        and r_anti_b.get("certificate_verified")
        and r_anti_b["result"]["guidelines_2023_doj_ftc"]["criterion_a_hhi_gt_1800_and_delta_gt_100"] is False
        and r_anti_b["result"]["guidelines_2023_doj_ftc"]["criterion_b_share_gt_30pct_and_delta_gt_100"] is True
        and r_anti_b["result"]["guidelines_2023_doj_ftc"]["structural_presumption_triggered"] is True
    )

    # Inv 10: Antitrust asymmetric GUPPI, Bertrand FOC residual < 1e-12 & Werden CMCR zero-price-rise proof
    ue0 = r_anti["result"]["unilateral_effects"]
    checks["inv10_antitrust_guppi_bertrand_price_rise_and_werden_cmcr"] = bool(
        ue0 is not None
        and abs(ue0["guppi_1"] - 0.25 * 0.35 * (95.0 / 100.0)) < 1.0e-12
        and abs(ue0["guppi_2"] - 0.30 * 0.40 * (100.0 / 95.0)) < 1.0e-12
        and ue0["bertrand_linear_equilibrium"]["delta_p1"] > 0.0
        and ue0["bertrand_linear_equilibrium"]["delta_p2"] > 0.0
        and r_anti["certificate"]["residuals"]["bertrand_post_merger_foc_residual"] < 1.0e-12
        and r_anti["certificate"]["residuals"]["werden_cmcr_zero_price_rise_foc_residual"] < 1.0e-12
    )

    # Inv 11: Privacy graph compliant baseline + multi-hop transitive EEA->EEA->non-adequate onward transfer & retention creep
    r_priv_ok = dispatch_legal_deontic_contract_oracle({"action": "privacy_gdpr_hipaa_soc2_graph"})
    r_priv_bad = dispatch_legal_deontic_contract_oracle({
        "action": "privacy_gdpr_hipaa_soc2_graph",
        "nodes": [
            {"node_id": "eu_ctrl", "role": "controller", "jurisdiction": "FR", "encryption_at_rest": True, "access_control_rbac": True, "audit_logging": True},
            {"node_id": "eu_proc", "role": "processor", "jurisdiction": "DE", "encryption_at_rest": True, "access_control_rbac": True, "audit_logging": True},
            {"node_id": "non_adeq_sub", "role": "sub_processor", "jurisdiction": "CN", "encryption_at_rest": False, "access_control_rbac": True, "audit_logging": True},
        ],
        "flows": [
            {
                "flow_id": "HOP1",
                "source": "eu_ctrl",
                "destination": "eu_proc",
                "data_categories": ["pii", "phi"],
                "frameworks": ["GDPR", "HIPAA"],
                "lawful_basis": "contract",
                "special_category_exception": "healthcare_provision",
                "transfer_mechanism": "adequacy",
                "dpa_in_place": True,
                "baa_in_place": True,
                "encryption_in_transit": True,
                "retention_days": 90,
                "purpose_max_retention_days": 90,
            },
            {
                "flow_id": "HOP2_UNLAWFUL_ONWARD",
                "source": "eu_proc",
                "destination": "non_adeq_sub",
                "data_categories": ["pii", "phi"],
                "frameworks": ["GDPR", "HIPAA"],
                "lawful_basis": "contract",
                "special_category_exception": None,  # Missing Art. 9!
                "transfer_mechanism": "scc",
                "tia_completed": False,  # Schrems II missing TIA!
                "dpa_in_place": True,
                "baa_in_place": False,  # Missing HIPAA BAA!
                "encryption_in_transit": True,
                "retention_days": 730,  # Retention creep over HOP1's 90d!
                "purpose_max_retention_days": 365,
            },
        ],
    })
    checks["inv11_privacy_graph_compliant_and_transitive_onward_transfer"] = bool(
        r_priv_ok.get("ok")
        and r_priv_ok.get("certificate_verified")
        and r_priv_ok["result"]["overall_compliant"] is True
        and r_priv_bad.get("ok")
        and r_priv_bad.get("certificate_verified")
        and r_priv_bad["result"]["overall_compliant"] is False
        and len(r_priv_bad["result"]["transitive_onward_transfer_violations"]) == 1
        and len(r_priv_bad["result"]["retention_creep_violations"]) == 1
        and r_priv_bad["result"]["retention_creep_violations"][0]["creep_days"] == 640
    )

    # Inv 12: Privacy breach SLA exact UTC boundaries (GDPR 72h +1s overdue vs on-time, HIPAA >=500 vs <500 year-end+60d)
    r_priv_sla = dispatch_legal_deontic_contract_oracle({
        "action": "privacy_gdpr_hipaa_soc2_graph",
        "nodes": [{"node_id": "n1", "role": "covered_entity", "jurisdiction": "US"}],
        "flows": [],
        "breach_incidents": [
            {
                "incident_id": "GDPR_1SEC_LATE",
                "discovered_utc": "2026-05-01T12:00:00Z",
                "notified_authority_utc": "2026-05-04T12:00:01Z",  # 72h + 1s!
                "notified_individuals_utc": "2026-05-05T00:00:00Z",
                "affected_individuals": 120,
                "frameworks": ["GDPR"],
                "risk_to_rights": "high",
                "phi_unsecured": False,
            },
            {
                "incident_id": "HIPAA_SMALL_ANNUAL_LOG",
                "discovered_utc": "2026-03-10T09:00:00Z",
                "notified_authority_utc": "2027-02-15T12:00:00Z",  # Within 60d of 2026-12-31 (2027-03-01)!
                "notified_individuals_utc": "2026-05-01T09:00:00Z",  # 52d <= 60d!
                "affected_individuals": 250,
                "frameworks": ["HIPAA"],
                "risk_to_rights": "likely",
                "phi_unsecured": True,
            },
            {
                "incident_id": "HIPAA_LARGE_61D_LATE",
                "discovered_utc": "2026-03-10T09:00:00Z",
                "notified_authority_utc": "2026-05-10T09:00:00Z",  # 61d > 60d for >=500!
                "notified_individuals_utc": "2026-05-08T09:00:00Z",  # 59d <= 60d
                "affected_individuals": 750,
                "frameworks": ["HIPAA"],
                "risk_to_rights": "high",
                "phi_unsecured": True,
            },
        ],
    })
    ba_map = {b["incident_id"]: b for b in r_priv_sla["result"]["breach_sla_audits"]}
    checks["inv12_privacy_breach_sla_gdpr_72h_and_hipaa_60d_thresholds"] = bool(
        r_priv_sla.get("ok")
        and r_priv_sla.get("certificate_verified")
        and ba_map["GDPR_1SEC_LATE"]["all_slas_compliant"] is False
        and ba_map["HIPAA_SMALL_ANNUAL_LOG"]["all_slas_compliant"] is True
        and ba_map["HIPAA_LARGE_61D_LATE"]["all_slas_compliant"] is False
        and r_priv_sla["certificate"]["residuals"]["max_breach_sla_timing_err_sec"] < 1.0e-6
    )

    # Inv 13: Anti-tamper certificate verifier accepts honest & rejects mutated AND full-rehash forged certificates
    honest_all = [r_deon, r_cal, r_pat, r_cap, r_anti, r_priv_ok]
    honest_ok = all(verify_oracle_response_certificate(r)["valid"] for r in honest_all)

    tampered_cap = copy.deepcopy(r_cap)
    tampered_cap["result"]["class_payouts"][0]["payout_cents_hamilton"] += 1
    reject_mut = not verify_oracle_response_certificate(tampered_cap)["valid"]

    tampered_sha = copy.deepcopy(r_anti)
    tampered_sha["certificate"]["sha256"] = "f" * 64
    reject_sha = not verify_oracle_response_certificate(tampered_sha)["valid"]

    # Forge ALL SHA-256 digests over mathematically falsified cap-table payout
    forged = copy.deepcopy(r_cap)
    forged["result"]["class_payouts"][0]["total_payout"]["exact"] = "999999999/1"
    forged["certificate"]["result_sha256"] = _canonical_sha256(forged["result"])
    seal_f = {
        "action": forged["certificate"]["action"],
        "verifier_version": forged["certificate"]["verifier_version"],
        "inputs_sha256": forged["certificate"]["inputs_sha256"],
        "result_sha256": forged["certificate"]["result_sha256"],
        "checks": forged["certificate"]["checks"],
        "residuals": forged["certificate"]["residuals"],
        "all_checks_passed": True,
    }
    f_sha = _canonical_sha256(seal_f)
    forged["certificate"]["sha256"] = f_sha
    forged["sha256"] = f_sha
    reject_forged = not verify_oracle_response_certificate(forged)["valid"]

    checks["inv13_anti_tamper_verifier_rejects_mutated_and_forged_rehash"] = bool(
        honest_ok and reject_mut and reject_sha and reject_forged
    )

    # Inv 14: OpenAI tool schema & multi-form dispatcher parity
    schema = get_openai_tool_schema()
    enum_acts = schema["function"]["parameters"]["properties"]["action"]["enum"]
    pay_anti = {"action": "antitrust_horizontal_merger_screen", "market_elasticity": 1.8}
    inner_anti = {"market_elasticity": 1.8}
    d1 = dispatch_legal_deontic_contract_oracle(pay_anti)
    d2 = dispatch_legal_deontic_contract_oracle("antitrust_horizontal_merger_screen", inner_anti)
    d3 = dispatch_legal_deontic_contract_oracle(_strict_dumps(pay_anti))
    d4 = dispatch_legal_deontic_contract_oracle({"action": "antitrust_horizontal_merger_screen", "params": inner_anti})
    d5 = dispatch_legal_deontic_contract_oracle(action="antitrust_horizontal_merger_screen", payload=inner_anti)
    checks["inv14_openai_tool_schema_and_multiform_dispatcher_parity"] = bool(
        schema["function"]["name"] == TOOL_NAME
        and tuple(enum_acts) == VALID_ACTIONS
        and len(enum_acts) == 6
        and d1["sha256"] == d2["sha256"] == d3["sha256"] == d4["sha256"] == d5["sha256"]
    )

    # Inv 15: Adversarial malformed inputs fail closed with strict finite JSON & path-traversal blocked
    deep_obj: dict[str, Any] = {"x": 1}
    for _ in range(22):
        deep_obj = {"x": deep_obj}
    adversarial_cases: list[Any] = [
        None,
        {},
        {"action": "unknown_legal_action"},
        {"action": "antitrust_horizontal_merger_screen", "market_elasticity": float("nan")},
        {"action": "antitrust_horizontal_merger_screen", "market_elasticity": float("inf")},
        {"action": "antitrust_horizontal_merger_screen", "market_elasticity": True},
        {"action": "cap_table_waterfall_antidilution", "exit_proceeds": "-100"},
        {"action": "contract_deadline_and_limitations_calendar", "trigger_date": "2026-02-30"},
        {"action": "patent_claim_dag_and_prior_art", "claims": []},
        {"action": "deontic_hohfeldian_normative_logic", "rules": [{"rule_id": "X", "modality": "INVALID", "action": "a"}]},
        {"action": "privacy_gdpr_hipaa_soc2_graph", "params": deep_obj},
        "{not-valid-json",
        12345,
        ["bad", "list"],
    ]
    adv_ok = True
    for bad in adversarial_cases:
        rb = dispatch_legal_deontic_contract_oracle(bad)
        ser = _strict_dumps(rb)
        if rb.get("ok") is not False or rb.get("certificate_verified") is not False or not ser:
            adv_ok = False
            break
    path_traversal_rejected = False
    try:
        _validate_safe_out_path("../escape.json")
    except LegalOracleError:
        path_traversal_rejected = True
    checks["inv15_adversarial_malformed_inputs_fail_closed_strict_json"] = bool(adv_ok and path_traversal_rejected)

    # Inv 16: Determinism, zero base-weight mutation, pure stdlib & bounded runtime
    r_cap_rep = dispatch_legal_deontic_contract_oracle({"action": "cap_table_waterfall_antidilution"})
    r_pat_rep = dispatch_legal_deontic_contract_oracle({"action": "patent_claim_dag_and_prior_art"})
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    checks["inv16_determinism_sha256_zero_weight_mutation_and_bounded_runtime"] = bool(
        r_cap["sha256"] == r_cap_rep["sha256"]
        and r_pat["sha256"] == r_pat_rep["sha256"]
        and OWNER_SOVEREIGN_CONTRACT["base_weight_mutation"] == 0.0
        and OWNER_SOVEREIGN_CONTRACT["pure_stdlib_only"] is True
        and elapsed_ms < 15_000.0
    )

    invariants_total = len(checks)
    invariants_passed = sum(1 for v in checks.values() if v)
    all_passed = invariants_passed == invariants_total

    summary = {
        "deontic_in_rules_count": len(r_deon["result"]["grounded_extension"]["in_rules"]),
        "deontic_deadlock_detected": r_dead["result"]["normative_deadlock_present"],
        "calendar_final_chain_deadline": r_cal["result"]["final_chain_deadline"],
        "calendar_overlap_dedup_days": r_cal["result"]["tolling_summary"]["overlap_deduplicated_days"],
        "patent_total_statutory_claims": r_pat["result"]["statutory_fees"]["total_statutory_claim_count"],
        "patent_total_fees_usd": r_pat["result"]["statutory_fees"]["total_claim_fees_usd"]["decimal"],
        "cap_table_exact_conservation_residual": r_cap["result"]["exact_conservation_residual"],
        "cap_table_penny_residual_cents": r_cap["result"]["penny_conservation_residual_cents"],
        "cap_table_bbwa_cp_new": bbwa_map["Series_A"]["cp_new"]["exact"],
        "antitrust_hhi_post": r_anti["result"]["concentration"]["hhi_post"],
        "antitrust_delta_hhi": r_anti["result"]["concentration"]["delta_hhi"],
        "antitrust_guppi_1": ue0["guppi_1"],
        "antitrust_bertrand_foc_resid": r_anti["certificate"]["residuals"]["bertrand_post_merger_foc_residual"],
        "antitrust_cmcr_resid": r_anti["certificate"]["residuals"]["werden_cmcr_zero_price_rise_foc_residual"],
        "privacy_compliant_baseline": r_priv_ok["result"]["overall_compliant"],
        "privacy_onward_transfer_caught": len(r_priv_bad["result"]["transitive_onward_transfer_violations"]),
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
            raise LegalOracleError("Invalid out_path.", code="INVALID_OUT_PATH")
        safe_p.parent.mkdir(parents=True, exist_ok=True)
        safe_p.write_text(_strict_dumps(clean_receipt, indent=2) + "\n", encoding="utf-8")

    return clean_receipt


certify_legal_deontic_contract_oracle = run_self_certification
certify_oracle = run_self_certification
run_certification = run_self_certification


# ---------------------------------------------------------------------------
# 12. CLI Entrypoint (`--self-cert`, `--verify-receipt`, `--dispatch`, ...)
# ---------------------------------------------------------------------------


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=TOOL_NAME,
        description=(
            "Wave-76A — Tool #187: Legal Deontic Logic, Contract Calendar, Patent Claim DAG, "
            "Exact Rational Cap-Table Waterfall, Antitrust Merger & Privacy Obligation Oracle."
        ),
    )
    parser.add_argument(
        "command",
        nargs="?",
        choices=("self-cert", "certify", "verify-receipt", "dispatch", "schema", "demo", "run"),
        default=None,
        help="Optional positional subcommand.",
    )
    parser.add_argument(
        "--self-cert",
        "--certify",
        dest="self_cert",
        action="store_true",
        help=f"Run full 16-invariant self-certification and seal {DEFAULT_CERT_REL_PATH}.",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help=f"Output path for certification receipt JSON (default: {DEFAULT_CERT_REL_PATH}).",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Deterministic seed.")
    parser.add_argument("--schema", action="store_true", help="Print OpenAI TOOL_SCHEMA JSON.")
    parser.add_argument("--demo", action="store_true", help="Run live 16-invariant demo without disk write.")
    parser.add_argument(
        "--dispatch",
        type=str,
        default=None,
        help="Execute a JSON payload object directly via dispatch_legal_deontic_contract_oracle.",
    )
    parser.add_argument("--action", type=str, default="", help="Execute a single tool action.")
    parser.add_argument("--params", type=str, default="{}", help="JSON object of action parameters.")
    parser.add_argument(
        "--verify-receipt",
        nargs="?",
        const=str(LAB_ROOT / DEFAULT_CERT_REL_PATH),
        default=None,
        help="Verify constant-time SHA-256 integrity of a certification receipt JSON file.",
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

    if args.dispatch is not None or args.command == "dispatch":
        if args.dispatch is None:
            print(_strict_dumps(_error_response("Missing --dispatch JSON payload."), indent=2))
            return 1
        res = dispatch_legal_deontic_contract_oracle(args.dispatch)
        print(_strict_dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.action or args.command == "run":
        if not args.action:
            print(_strict_dumps(_error_response("Missing --action for run command."), indent=2))
            return 1
        res = dispatch_legal_deontic_contract_oracle(args.action, args.params)
        print(_strict_dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.demo or args.command == "demo":
        cert = run_self_certification(out_path=None, seed=args.seed)
        print(_strict_dumps(cert["payload"]["summary"], indent=2))
        return 0 if cert["payload"]["all_invariants_passed"] else 1

    if args.self_cert or args.command in ("self-cert", "certify") or args.out is not None:
        raw_out = args.out if args.out is not None else str(LAB_ROOT / DEFAULT_CERT_REL_PATH)
        try:
            out_p = _validate_safe_out_path(raw_out)
        except LegalOracleError as exc:
            print(_strict_dumps(_error_response(str(exc), code=exc.code), indent=2))
            return 1
        if out_p is None:
            print(_strict_dumps(_error_response("Invalid --out path."), indent=2))
            return 1
        cert = run_self_certification(out_path=out_p, seed=args.seed)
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
    "LegalOracleError",
    "owner_sovereign_contract",
    "validate_owner_sovereign_contract",
    "solve_deontic_hohfeldian_normative_logic",
    "solve_contract_deadline_and_limitations_calendar",
    "solve_patent_claim_dag_and_prior_art",
    "solve_cap_table_waterfall_antidilution",
    "solve_antitrust_horizontal_merger_screen",
    "solve_privacy_gdpr_hipaa_soc2_graph",
    "verify_oracle_response_certificate",
    "verify_certification_receipt_dict",
    "verify_certification_receipt",
    "verify_receipt",
    "run_self_certification",
    "certify_legal_deontic_contract_oracle",
    "certify_oracle",
    "run_certification",
    "LEGAL_DEONTIC_CONTRACT_ORACLE_SCHEMA",
    "OPENAI_TOOL_SCHEMA",
    "TOOL_SCHEMA",
    "get_openai_tool_schema",
    "dispatch_legal_deontic_contract_oracle",
    "dispatch_legal_deontic_contract_patent_compliance_oracle",
    "run_legal_deontic_contract_oracle",
    "dispatch",
    "run_tool",
    "execute_tool",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
