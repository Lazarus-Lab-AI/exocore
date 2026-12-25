#!/usr/bin/env python3
"""Tool #19: Structured Data, In-Memory SQL Sandbox, Decimal Ledger & FSM Protocol Verifier.

100% deterministic daily-driver data & protocol verification oracle built purely on
Python stdlib (ZERO third-party dependencies, ZERO eval/exec, strict size/row/step caps,
JSON-safe structured responses).

Modes:
  1. `sql_sandbox_query`:
     Isolated in-memory `sqlite3.connect(":memory:")` database with `PRAGMA foreign_keys = ON`,
     table loading from row dicts or CSV strings, safe DDL/DML setup, `set_authorizer` blocking
     `SQLITE_ATTACH`, `SQLITE_DETACH`, `SQLITE_PRAGMA`, `SQLITE_CREATE_VTABLE`,
     `SQLITE_DROP_VTABLE`, and `load_extension` (plus strict read-only enforcement on the final
     query when `read_only_query=True`), and `set_progress_handler` VM step-limit guard so
     infinite recursive CTEs terminate cleanly. Returns exact columns, rows, records, rowcount,
     and canonical SHA-256 result digest.
  2. `decimal_ledger_reconcile`:
     Exact `decimal.Decimal` (zero binary float rounding errors) accounting, BOM, and tabular
     reconciliation engine supporting multi-currency conversion via exact Decimal FX rates,
     duplicate & voided transaction detection, double-entry debit==credit balance verification
     (overall and per journal entry + trial balance), two-table keyed diff (`added`, `removed`,
     `modified` rows with exact numeric delta and net deltas), and exact grouped aggregations
     (`sum`, `mean`, `min`, `max`, `count`).
  3. `schema_and_format_validate`:
     Parses and converts between JSON, CSV, TOML (`tomllib`), INI (`configparser`), and
     Markdown GFM pipe tables; validates objects against a clean JSON Schema subset (`type`,
     `required`, `properties`, `additionalProperties`, `enum`, `const`, `minimum`, `maximum`,
     `exclusiveMinimum`, `exclusiveMaximum`, `multipleOf`, `minLength`, `maxLength`, `pattern`,
     `items`, `minItems`, `maxItems`, `uniqueItems`, `allOf`, `anyOf`, `oneOf`, `not`) with
     strict handling of Python's `bool`-is-`int` trap and exact JSON-path error diagnostics.
  4. `fsm_and_graph_verify`:
     Verifies structural properties of finite-state-machine specs (`states`, `initial`,
     `accepting`, `transitions`) or Mermaid (`stateDiagram` / `flowchart` / `graph`) or
     edge-list graphs: reachable states, unreachable dead states, sink/trap states,
     co-reachability to accepting states, nondeterministic transition conflicts, iterative
     Tarjan SCCs, cycle detection & witness cycles, DAG topological order, plus exact
     step-by-step input event sequence simulation with invalid/ignored event reporting.
"""
from __future__ import annotations

import configparser
import csv
import datetime
import hashlib
import io
import json
import math
import re
import sqlite3
import tomllib
from collections import defaultdict, deque
from decimal import (
    Decimal,
    InvalidOperation,
    ROUND_DOWN,
    ROUND_HALF_EVEN,
    ROUND_HALF_UP,
    ROUND_UP,
    localcontext,
)
from typing import Any


# ---------------------------------------------------------------------------
# Strict Safety & Resource Caps
# ---------------------------------------------------------------------------
MAX_TEXT_CHARS = 1_000_000
MAX_SQL_CHARS = 200_000
MAX_SQL_TABLES = 64
MAX_SQL_COLUMNS = 256
MAX_SQL_ROWS_PER_TABLE = 50_000
MAX_SQL_RESULT_ROWS = 5_000
DEFAULT_SQL_RESULT_ROWS = 1_000
DEFAULT_SQL_VM_STEPS = 500_000
MAX_SQL_VM_STEPS = 5_000_000
SQL_PROGRESS_INTERVAL = 1_000
SQL_MAX_CELL_BYTES = 1_000_000

MAX_LEDGER_ROWS = 50_000
DECIMAL_PRECISION = 50
MAX_DECIMAL_EXP = 1_000

MAX_SCHEMA_DEPTH = 48
MAX_VALIDATION_ERRORS = 200
MAX_REGEX_PATTERN_LEN = 2_000
MAX_REGEX_INPUT_LEN = 100_000

MAX_FSM_STATES = 5_000
MAX_FSM_TRANSITIONS = 50_000
MAX_FSM_EVENTS = 10_000
MAX_CYCLES_REPORTED = 50


# ---------------------------------------------------------------------------
# OpenAI Function-Calling Tool Schema
# ---------------------------------------------------------------------------
STRUCTURED_DOC_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "structured_doc_and_schema_oracle",
        "description": (
            "100% deterministic Structured Data, In-Memory SQL Sandbox, Decimal Ledger & "
            "FSM Protocol Verifier (pure Python stdlib, zero eval/exec, strict resource caps). "
            "Modes: "
            "`sql_sandbox_query` (isolated in-memory SQLite with PRAGMA foreign_keys=ON, "
            "table loading from row dicts or CSV, safe DDL/DML, set_authorizer blocking "
            "ATTACH/DETACH/PRAGMA/load_extension plus read-only query enforcement, "
            "set_progress_handler step-limit abort for infinite recursive CTEs, exact "
            "columns/rows/rowcount and SHA-256 digest), "
            "`decimal_ledger_reconcile` (exact Decimal accounting/BOM/tabular engine with "
            "multi-currency Decimal FX conversion, duplicate & voided transaction detection, "
            "double-entry debit==credit balance verification & trial balance, two-table keyed "
            "diff with exact numeric deltas, and grouped sum/mean/min/max/count aggregations), "
            "`schema_and_format_validate` (parse & convert between JSON, CSV, TOML, INI, and "
            "Markdown pipe tables; validate against JSON Schema subset with strict bool-vs-int "
            "handling and exact JSON-path error diagnostics), "
            "`fsm_and_graph_verify` (verify FSM specs, edge lists, or Mermaid stateDiagram/flowchart "
            "for reachable/unreachable dead states, sink/trap states, nondeterministic conflicts, "
            "SCCs, cycles, DAG order, and simulate input event sequences with step-by-step trace)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "mode": {
                    "type": "string",
                    "enum": [
                        "sql_sandbox_query",
                        "decimal_ledger_reconcile",
                        "schema_and_format_validate",
                        "fsm_and_graph_verify",
                    ],
                    "description": "Verification engine mode.",
                },
                "params": {
                    "type": "object",
                    "description": "Mode-specific structured parameters.",
                },
            },
            "required": ["mode", "params"],
        },
    },
}


# ---------------------------------------------------------------------------
# Shared Helpers & JSON Sanitization
# ---------------------------------------------------------------------------
def _as_strict_int(val: Any, name: str, *, min_val: int | None = None, max_val: int | None = None) -> int:
    if isinstance(val, bool) or val is None:
        raise ValueError(f"Parameter '{name}' must be an integer, got {type(val).__name__}")
    if isinstance(val, int):
        out = val
    elif isinstance(val, str) and val.strip():
        out = int(val.strip(), 10)
    elif isinstance(val, float) and math.isfinite(val) and val.is_integer():
        out = int(val)
    else:
        raise ValueError(f"Parameter '{name}' must be an integer, got {val!r}")
    if min_val is not None and out < min_val:
        raise ValueError(f"Parameter '{name}' must be >= {min_val}, got {out}")
    if max_val is not None and out > max_val:
        raise ValueError(f"Parameter '{name}' must be <= {max_val}, got {out}")
    return out


def _as_strict_bool(val: Any, name: str) -> bool:
    if isinstance(val, bool):
        return val
    raise ValueError(f"Parameter '{name}' must be a boolean, got {type(val).__name__}")


def _to_json_safe(obj: Any, _depth: int = 0) -> Any:
    """Recursively convert stdlib types (Decimal, datetime, bytes, set, etc.) to JSON-safe values."""
    if _depth > MAX_SCHEMA_DEPTH + 16:
        raise ValueError("Maximum nesting depth exceeded during JSON serialization")
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        if not math.isfinite(obj):
            return "inf" if obj > 0 else ("-inf" if obj < 0 else "nan")
        return obj
    if isinstance(obj, Decimal):
        return _fmt_decimal(obj)
    if isinstance(obj, (datetime.datetime, datetime.date, datetime.time)):
        return obj.isoformat()
    if isinstance(obj, (bytes, bytearray, memoryview)):
        return {"__bytes_hex__": bytes(obj).hex()}
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v, _depth + 1) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(v, _depth + 1) for v in obj]
    if isinstance(obj, (set, frozenset)):
        return sorted(_to_json_safe(v, _depth + 1) for v in obj)
    return str(obj)


def _check_depth(obj: Any, max_depth: int = MAX_SCHEMA_DEPTH, _cur: int = 0) -> None:
    if _cur > max_depth:
        raise ValueError(f"Input nesting depth exceeds maximum allowed ({max_depth})")
    if isinstance(obj, dict):
        for v in obj.values():
            _check_depth(v, max_depth, _cur + 1)
    elif isinstance(obj, list):
        for v in obj:
            _check_depth(v, max_depth, _cur + 1)


_THOUSANDS_RE = re.compile(r"^[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?$")
_STRICT_INT_RE = re.compile(r"^[+-]?(?:0|[1-9][0-9]*)$")
_LEADING_ZERO_NUMERIC_RE = re.compile(r"^[+-]?0\d+$")


def _to_decimal(val: Any, name: str = "value") -> Decimal:
    """Parse an exact Decimal with zero binary float rounding error."""
    if isinstance(val, bool) or val is None:
        raise ValueError(f"Expected numeric Decimal for '{name}', got {type(val).__name__}")
    if isinstance(val, Decimal):
        d = val
    elif isinstance(val, int):
        d = Decimal(val)
    elif isinstance(val, float):
        if not math.isfinite(val):
            raise ValueError(f"Non-finite float for '{name}': {val}")
        # Using str(val) turns JSON 0.1 -> "0.1" so 0.1 + 0.2 == Decimal("0.3") exactly.
        d = Decimal(str(val))
    elif isinstance(val, str):
        s = val.strip()
        if not s:
            raise ValueError(f"Empty numeric string for '{name}'")
        if _THOUSANDS_RE.match(s):
            s = s.replace(",", "")
        try:
            d = Decimal(s)
        except InvalidOperation as exc:
            raise ValueError(f"Invalid Decimal '{val}' for '{name}'") from exc
    else:
        raise ValueError(f"Unsupported type {type(val).__name__} for Decimal '{name}'")

    if not d.is_finite():
        raise ValueError(f"Non-finite Decimal value for '{name}': {val!r}")
    if d != 0 and abs(d.adjusted()) > MAX_DECIMAL_EXP:
        raise ValueError(f"Decimal exponent out of safe range (±{MAX_DECIMAL_EXP}) for '{name}'")
    return d


def _try_decimal(val: Any) -> Decimal | None:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, str):
        s = val.strip()
        if not s or _LEADING_ZERO_NUMERIC_RE.match(s):
            return None
    try:
        return _to_decimal(val)
    except ValueError:
        return None


_ROUNDING_MAP: dict[str, str] = {
    "half_even": ROUND_HALF_EVEN,
    "bankers": ROUND_HALF_EVEN,
    "half_up": ROUND_HALF_UP,
    "down": ROUND_DOWN,
    "truncate": ROUND_DOWN,
    "up": ROUND_UP,
}


def _fmt_decimal(
    d: Decimal,
    quantize_dp: int | None = None,
    rounding: str = ROUND_HALF_EVEN,
) -> str:
    """Format Decimal deterministically without scientific notation or '-0'."""
    if not d.is_finite():
        return str(d)
    if quantize_dp is not None:
        q = Decimal(10) ** (-quantize_dp)
        with localcontext() as ctx:
            ctx.prec = DECIMAL_PRECISION
            dq = d.quantize(q, rounding=rounding)
        if dq == 0:
            dq = Decimal(0).quantize(q)
        return format(dq, "f")
    if d == 0:
        return "0"
    dn = d.normalize()
    if abs(dn.adjusted()) > MAX_DECIMAL_EXP:
        return str(dn)
    s = format(dn, "f")
    return "0" if s in ("-0", "-0.0") else s


def _infer_scalar(raw: str, *, empty_as_null: bool = True) -> Any:
    """Safe scalar inference for CSV/Markdown cells preserving leading-zero identifiers."""
    s = raw.strip()
    if s == "":
        return None if empty_as_null else ""
    low = s.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    if low == "null":
        return None
    if _LEADING_ZERO_NUMERIC_RE.match(s):
        return s
    if _STRICT_INT_RE.match(s):
        try:
            return int(s, 10)
        except ValueError:
            return s
    try:
        f = float(s)
        if math.isfinite(f) and any(ch in s for ch in (".", "e", "E")):
            return f
    except ValueError:
        pass
    return s


# ===========================================================================
# MODE 1: In-Memory SQL Sandbox (`sql_sandbox_query`)
# ===========================================================================
_SQL_IDENT_BAD_RE = re.compile(r"[\x00]")

_SQLITE_ACTION_NAMES: dict[int, str] = {}
for _attr in dir(sqlite3):
    if _attr.startswith("SQLITE_") and isinstance(getattr(sqlite3, _attr), int):
        _val = getattr(sqlite3, _attr)
        if _attr in (
            "SQLITE_ATTACH",
            "SQLITE_DETACH",
            "SQLITE_PRAGMA",
            "SQLITE_CREATE_VTABLE",
            "SQLITE_DROP_VTABLE",
            "SQLITE_SELECT",
            "SQLITE_READ",
            "SQLITE_FUNCTION",
            "SQLITE_RECURSIVE",
            "SQLITE_INSERT",
            "SQLITE_UPDATE",
            "SQLITE_DELETE",
            "SQLITE_CREATE_TABLE",
            "SQLITE_CREATE_TEMP_TABLE",
            "SQLITE_CREATE_INDEX",
            "SQLITE_CREATE_TEMP_INDEX",
            "SQLITE_CREATE_VIEW",
            "SQLITE_CREATE_TEMP_VIEW",
            "SQLITE_CREATE_TRIGGER",
            "SQLITE_CREATE_TEMP_TRIGGER",
            "SQLITE_DROP_TABLE",
            "SQLITE_DROP_TEMP_TABLE",
            "SQLITE_DROP_INDEX",
            "SQLITE_DROP_TEMP_INDEX",
            "SQLITE_DROP_VIEW",
            "SQLITE_DROP_TEMP_VIEW",
            "SQLITE_DROP_TRIGGER",
            "SQLITE_DROP_TEMP_TRIGGER",
            "SQLITE_ALTER_TABLE",
            "SQLITE_TRANSACTION",
            "SQLITE_SAVEPOINT",
            "SQLITE_REINDEX",
            "SQLITE_ANALYZE",
        ):
            _SQLITE_ACTION_NAMES[_val] = _attr

_ALWAYS_DENIED_SQLITE_ACTIONS: frozenset[int] = frozenset(
    code
    for name in (
        "SQLITE_ATTACH",
        "SQLITE_DETACH",
        "SQLITE_PRAGMA",
        "SQLITE_CREATE_VTABLE",
        "SQLITE_DROP_VTABLE",
    )
    if (code := getattr(sqlite3, name, None)) is not None
)

_READ_ONLY_ALLOWED_SQLITE_ACTIONS: frozenset[int] = frozenset(
    code
    for name in (
        "SQLITE_SELECT",
        "SQLITE_READ",
        "SQLITE_FUNCTION",
        "SQLITE_RECURSIVE",
    )
    if (code := getattr(sqlite3, name, None)) is not None
)


def _quote_sql_ident(name: str, kind: str = "identifier") -> str:
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"SQL {kind} must be a non-empty string")
    if len(name) > 128 or _SQL_IDENT_BAD_RE.search(name):
        raise ValueError(f"Invalid SQL {kind}: {name!r}")
    return '"' + name.replace('"', '""') + '"'


def _infer_sqlite_column_type(values: list[Any]) -> str:
    non_null = [v for v in values if v is not None]
    if not non_null:
        return "TEXT"
    has_int = False
    has_float = False
    has_text = False
    has_blob = False
    for v in non_null:
        if isinstance(v, (bytes, bytearray)):
            has_blob = True
        elif isinstance(v, bool) or isinstance(v, int):
            has_int = True
        elif isinstance(v, float):
            has_float = True
        else:
            has_text = True
    if has_text:
        return "TEXT"
    if has_blob and not (has_int or has_float):
        return "BLOB"
    if has_blob:
        return "TEXT"
    if has_float:
        return "REAL"
    if has_int:
        return "INTEGER"
    return "TEXT"


def _adapt_sql_cell(val: Any) -> Any:
    if val is None:
        return None
    if isinstance(val, bool):
        return 1 if val else 0
    if isinstance(val, (int, str)):
        return val
    if isinstance(val, float):
        if not math.isfinite(val):
            raise ValueError(f"Non-finite float value in SQL table cell: {val}")
        return val
    if isinstance(val, Decimal):
        return _fmt_decimal(val)
    if isinstance(val, (bytes, bytearray)):
        return bytes(val)
    if isinstance(val, (dict, list)):
        return json.dumps(val, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return str(val)


def _parse_csv_rows_for_sql(csv_text: str, *, infer_types: bool = True, empty_as_null: bool = True) -> tuple[list[str], list[dict[str, Any]]]:
    if len(csv_text) > MAX_TEXT_CHARS:
        raise ValueError(f"CSV payload exceeds {MAX_TEXT_CHARS} characters")
    cleaned = csv_text.lstrip("\ufeff")
    reader = csv.DictReader(io.StringIO(cleaned))
    if not reader.fieldnames:
        raise ValueError("CSV table string has no header row")
    cols = [c.strip() for c in reader.fieldnames if c is not None]
    if len(cols) > MAX_SQL_COLUMNS:
        raise ValueError(f"CSV table exceeds maximum {MAX_SQL_COLUMNS} columns")
    rows: list[dict[str, Any]] = []
    for idx, raw_row in enumerate(reader):
        if idx >= MAX_SQL_ROWS_PER_TABLE:
            raise ValueError(f"CSV table exceeds maximum {MAX_SQL_ROWS_PER_TABLE} rows")
        row: dict[str, Any] = {}
        for orig_k, col_name in zip(reader.fieldnames, cols):
            cell = raw_row.get(orig_k)
            if cell is None:
                row[col_name] = None
            elif infer_types:
                row[col_name] = _infer_scalar(cell, empty_as_null=empty_as_null)
            else:
                row[col_name] = None if (empty_as_null and cell == "") else cell
        rows.append(row)
    return cols, rows


def _split_sql_statements(sql_text: str) -> list[str]:
    """Split a SQL script into individual statements, respecting quotes and comments."""
    stmts: list[str] = []
    buf: list[str] = []
    i = 0
    n = len(sql_text)
    in_single = False
    in_double = False
    in_line_comment = False
    in_block_comment = False
    while i < n:
        ch = sql_text[i]
        nxt = sql_text[i + 1] if i + 1 < n else ""
        if in_line_comment:
            buf.append(ch)
            if ch == "\n":
                in_line_comment = False
            i += 1
            continue
        if in_block_comment:
            buf.append(ch)
            if ch == "*" and nxt == "/":
                buf.append(nxt)
                in_block_comment = False
                i += 2
            else:
                i += 1
            continue
        if in_single:
            buf.append(ch)
            if ch == "'" and nxt == "'":
                buf.append(nxt)
                i += 2
                continue
            if ch == "'":
                in_single = False
            i += 1
            continue
        if in_double:
            buf.append(ch)
            if ch == '"' and nxt == '"':
                buf.append(nxt)
                i += 2
                continue
            if ch == '"':
                in_double = False
            i += 1
            continue
        if ch == "-" and nxt == "-":
            buf.append(ch)
            buf.append(nxt)
            in_line_comment = True
            i += 2
            continue
        if ch == "/" and nxt == "*":
            buf.append(ch)
            buf.append(nxt)
            in_block_comment = True
            i += 2
            continue
        if ch == "'":
            in_single = True
            buf.append(ch)
            i += 1
            continue
        if ch == '"':
            in_double = True
            buf.append(ch)
            i += 1
            continue
        if ch == ";":
            candidate = "".join(buf).strip()
            if candidate:
                stmts.append(candidate)
            buf = []
            i += 1
            continue
        buf.append(ch)
        i += 1
    tail = "".join(buf).strip()
    if tail:
        stmts.append(tail)
    return stmts


def _normalize_sql_list(raw: Any, name: str) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, str):
        if len(raw) > MAX_SQL_CHARS:
            raise ValueError(f"SQL text '{name}' exceeds {MAX_SQL_CHARS} characters")
        return _split_sql_statements(raw)
    if isinstance(raw, list):
        out: list[str] = []
        total_len = 0
        for item in raw:
            if not isinstance(item, str):
                raise ValueError(f"Every entry in '{name}' must be a SQL string")
            total_len += len(item)
            if total_len > MAX_SQL_CHARS:
                raise ValueError(f"Total SQL length in '{name}' exceeds {MAX_SQL_CHARS} characters")
            out.extend(_split_sql_statements(item))
        return out
    raise ValueError(f"'{name}' must be a SQL string or list of SQL strings")


def _disambiguate_columns(columns: list[str]) -> list[str]:
    seen: dict[str, int] = {}
    out: list[str] = []
    for c in columns:
        if c not in seen:
            seen[c] = 1
            out.append(c)
        else:
            seen[c] += 1
            out.append(f"{c}_{seen[c]}")
    return out


def solve_sql_sandbox_query(params: dict[str, Any]) -> dict[str, Any]:
    """Execute SQL in an isolated in-memory SQLite sandbox with strict authorizer & step cap."""
    tables_raw = params.get("tables")
    ddl_stmts = _normalize_sql_list(params.get("ddl"), "ddl")
    setup_stmts = _normalize_sql_list(params.get("setup_sql"), "setup_sql")
    dml_stmts = _normalize_sql_list(params.get("dml"), "dml")

    query_raw = params.get("query")
    if query_raw is None:
        query_raw = params.get("sql")
    if not isinstance(query_raw, str) or not query_raw.strip():
        return {"ok": False, "error": "Non-empty 'query' SQL string is required"}
    if len(query_raw) > MAX_SQL_CHARS:
        return {"ok": False, "error": f"Query exceeds maximum {MAX_SQL_CHARS} characters"}

    read_only_query = _as_strict_bool(params.get("read_only_query", True), "read_only_query")
    infer_csv_types = _as_strict_bool(params.get("infer_csv_types", True), "infer_csv_types")
    empty_as_null = _as_strict_bool(params.get("empty_as_null", True), "empty_as_null")
    max_rows = _as_strict_int(
        params.get("max_rows", DEFAULT_SQL_RESULT_ROWS),
        "max_rows",
        min_val=1,
        max_val=MAX_SQL_RESULT_ROWS,
    )
    max_vm_steps = _as_strict_int(
        params.get("max_vm_steps", DEFAULT_SQL_VM_STEPS),
        "max_vm_steps",
        min_val=100,
        max_val=MAX_SQL_VM_STEPS,
    )
    query_params = params.get("query_params")
    if query_params is not None and not isinstance(query_params, (list, dict)):
        return {"ok": False, "error": "'query_params' must be a list or dict when provided"}

    if tables_raw is not None:
        if not isinstance(tables_raw, dict):
            return {"ok": False, "error": "'tables' must be a dict mapping table_name -> rows or CSV string"}
        if len(tables_raw) > MAX_SQL_TABLES:
            return {"ok": False, "error": f"Too many tables ({len(tables_raw)} > {MAX_SQL_TABLES})"}

    # Determine whether setup_sql creates tables also present in `tables`
    setup_before_tables: list[str] = []
    setup_after_tables: list[str] = []
    if tables_raw and setup_stmts:
        table_names_lower = {str(k).lower() for k in tables_raw.keys()}
        create_re = re.compile(
            r'^\s*CREATE\s+(?:TEMP\s+|TEMPORARY\s+)?TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?["`\[]?([A-Za-z0-9_$-]+)["`\]]?',
            re.IGNORECASE,
        )
        for st in setup_stmts:
            m = create_re.match(st)
            if m and m.group(1).lower() in table_names_lower:
                setup_before_tables.append(st)
            else:
                setup_after_tables.append(st)
    else:
        setup_after_tables = setup_stmts

    con = sqlite3.connect(":memory:")
    try:
        # Step 1: Enable foreign_keys BEFORE locking down PRAGMA via authorizer
        con.execute("PRAGMA foreign_keys = ON")
        fk_row = con.execute("PRAGMA foreign_keys").fetchone()
        foreign_keys_enabled = bool(fk_row and fk_row[0] == 1)
        if not foreign_keys_enabled:
            return {"ok": False, "error": "Failed to enable SQLite PRAGMA foreign_keys = ON"}

        # Defense-in-depth memory & parser limits
        if hasattr(con, "setlimit"):
            for lim_name, lim_val in (
                ("SQLITE_LIMIT_LENGTH", SQL_MAX_CELL_BYTES),
                ("SQLITE_LIMIT_SQL_LENGTH", MAX_SQL_CHARS),
                ("SQLITE_LIMIT_EXPR_DEPTH", 200),
                ("SQLITE_LIMIT_COMPOUND_SELECT", 100),
                ("SQLITE_LIMIT_TRIGGER_DEPTH", 32),
            ):
                lim_code = getattr(sqlite3, lim_name, None)
                if lim_code is not None:
                    con.setlimit(lim_code, lim_val)

        # Step 2: Install progress handler VM step guard
        progress_interval = min(SQL_PROGRESS_INTERVAL, max(10, max_vm_steps // 10))
        max_ticks = max(1, math.ceil(max_vm_steps / progress_interval))
        vm_ticks = [0]
        step_limit_hit = [False]

        def _progress_handler() -> int:
            vm_ticks[0] += 1
            if vm_ticks[0] > max_ticks:
                step_limit_hit[0] = True
                return 1
            return 0

        con.set_progress_handler(_progress_handler, progress_interval)

        # Step 3: Install sandbox authorizer (setup phase allows DDL/DML, blocks ATTACH/DETACH/PRAGMA/load_extension)
        blocked_events: list[dict[str, Any]] = []
        authorizer_mode = ["setup"]  # switches to "readonly" before final query when read_only_query=True

        def _authorizer(action_code: int, arg1: Any, arg2: Any, dbname: Any, source: Any) -> int:
            action_name = _SQLITE_ACTION_NAMES.get(action_code, f"ACTION_{action_code}")
            if action_code in _ALWAYS_DENIED_SQLITE_ACTIONS:
                blocked_events.append({
                    "phase": authorizer_mode[0],
                    "action": action_name,
                    "arg1": str(arg1) if arg1 is not None else None,
                    "arg2": str(arg2) if arg2 is not None else None,
                })
                return sqlite3.SQLITE_DENY
            if action_code == sqlite3.SQLITE_FUNCTION:
                fn_name = str(arg2 or "").strip().lower()
                if fn_name == "load_extension":
                    blocked_events.append({
                        "phase": authorizer_mode[0],
                        "action": "SQLITE_FUNCTION",
                        "arg1": str(arg1) if arg1 is not None else None,
                        "arg2": fn_name,
                    })
                    return sqlite3.SQLITE_DENY
            if authorizer_mode[0] == "readonly":
                if action_code not in _READ_ONLY_ALLOWED_SQLITE_ACTIONS:
                    blocked_events.append({
                        "phase": "readonly_query",
                        "action": action_name,
                        "arg1": str(arg1) if arg1 is not None else None,
                        "arg2": str(arg2) if arg2 is not None else None,
                    })
                    return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK

        con.set_authorizer(_authorizer)

        # Helper to run setup statements safely
        def _exec_setup_list(stmts: list[str]) -> None:
            for st in stmts:
                con.execute(st)

        # Phase A: DDL + setup statements creating tables before `tables` insertion
        _exec_setup_list(ddl_stmts)
        _exec_setup_list(setup_before_tables)

        # Phase B: Load caller-provided `tables`
        tables_loaded: dict[str, int] = {}
        if tables_raw:
            existing_tables = {
                row[0].lower(): row[0]
                for row in con.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
                ).fetchall()
            }
            for tbl_name, tbl_spec in tables_raw.items():
                quoted_tbl = _quote_sql_ident(str(tbl_name), "table name")
                if isinstance(tbl_spec, str):
                    cols, rows = _parse_csv_rows_for_sql(
                        tbl_spec,
                        infer_types=infer_csv_types,
                        empty_as_null=empty_as_null,
                    )
                elif isinstance(tbl_spec, list):
                    if len(tbl_spec) > MAX_SQL_ROWS_PER_TABLE:
                        return {
                            "ok": False,
                            "error": f"Table '{tbl_name}' exceeds maximum {MAX_SQL_ROWS_PER_TABLE} rows",
                        }
                    rows = []
                    cols = []
                    seen_cols: set[str] = set()
                    for idx, r in enumerate(tbl_spec):
                        if not isinstance(r, dict):
                            return {
                                "ok": False,
                                "error": f"Row {idx} of table '{tbl_name}' must be a dict",
                            }
                        for k in r.keys():
                            ks = str(k)
                            if ks not in seen_cols:
                                seen_cols.add(ks)
                                cols.append(ks)
                        rows.append({str(k): v for k, v in r.items()})
                    if len(cols) > MAX_SQL_COLUMNS:
                        return {
                            "ok": False,
                            "error": f"Table '{tbl_name}' exceeds maximum {MAX_SQL_COLUMNS} columns",
                        }
                else:
                    return {
                        "ok": False,
                        "error": f"Table '{tbl_name}' must be a list of row dicts or CSV string",
                    }

                tbl_exists = str(tbl_name).lower() in existing_tables
                if not tbl_exists:
                    if not cols:
                        return {
                            "ok": False,
                            "error": f"Cannot infer schema for empty table '{tbl_name}' without DDL",
                        }
                    col_defs = []
                    for col in cols:
                        col_vals = [r.get(col) for r in rows]
                        ctype = _infer_sqlite_column_type(col_vals)
                        col_defs.append(f"{_quote_sql_ident(col, 'column name')} {ctype}")
                    con.execute(f"CREATE TABLE {quoted_tbl} ({', '.join(col_defs)})")
                    existing_tables[str(tbl_name).lower()] = str(tbl_name)

                if rows:
                    quoted_cols = ", ".join(_quote_sql_ident(c, "column name") for c in cols)
                    placeholders = ", ".join("?" for _ in cols)
                    insert_sql = f"INSERT INTO {quoted_tbl} ({quoted_cols}) VALUES ({placeholders})"
                    adapted_rows = [
                        tuple(_adapt_sql_cell(r.get(c)) for c in cols)
                        for r in rows
                    ]
                    con.executemany(insert_sql, adapted_rows)
                tables_loaded[str(tbl_name)] = len(rows)

        # Phase C: Remaining setup_sql and dml statements
        _exec_setup_list(setup_after_tables)
        _exec_setup_list(dml_stmts)
        con.commit()

        # Phase D: Final query execution
        if read_only_query:
            authorizer_mode[0] = "readonly"

        columns: list[str] = []
        fetched_rows: list[list[Any]] = []
        truncated = False
        rowcount = 0

        if read_only_query:
            # Strict single-statement execution in read-only mode
            cur = con.cursor()
            if query_params is not None:
                cur.execute(query_raw, query_params)
            else:
                cur.execute(query_raw)
            if cur.description is not None:
                columns = [str(d[0]) for d in cur.description]
                raw_batch = cur.fetchmany(max_rows + 1)
                if len(raw_batch) > max_rows:
                    truncated = True
                    raw_batch = raw_batch[:max_rows]
                fetched_rows = [_to_json_safe(list(r)) for r in raw_batch]
                rowcount = len(fetched_rows)
            else:
                rowcount = max(0, int(cur.rowcount))
        else:
            q_stmts = _split_sql_statements(query_raw)
            if not q_stmts:
                return {"ok": False, "error": "Query contains no executable SQL statements"}
            last_cur: sqlite3.Cursor | None = None
            for idx, st in enumerate(q_stmts):
                cur = con.cursor()
                if idx == len(q_stmts) - 1 and query_params is not None:
                    cur.execute(st, query_params)
                else:
                    cur.execute(st)
                if cur.description is not None:
                    columns = [str(d[0]) for d in cur.description]
                    raw_batch = cur.fetchmany(max_rows + 1)
                    if len(raw_batch) > max_rows:
                        truncated = True
                        raw_batch = raw_batch[:max_rows]
                    else:
                        truncated = False
                    fetched_rows = [_to_json_safe(list(r)) for r in raw_batch]
                    rowcount = len(fetched_rows)
                else:
                    rowcount = max(0, int(cur.rowcount))
                last_cur = cur
            con.commit()
            _ = last_cur

        rec_cols = _disambiguate_columns(columns)
        records = [dict(zip(rec_cols, row)) for row in fetched_rows]
        canonical_payload = json.dumps(
            {"columns": columns, "rows": fetched_rows},
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
        digest = hashlib.sha256(canonical_payload.encode("utf-8")).hexdigest()

        return {
            "ok": True,
            "columns": columns,
            "rows": fetched_rows,
            "records": records,
            "rowcount": rowcount,
            "truncated": truncated,
            "sha256": digest,
            "foreign_keys_enabled": foreign_keys_enabled,
            "read_only_query": read_only_query,
            "tables_loaded": tables_loaded,
            "vm_ticks": vm_ticks[0],
            "estimated_vm_steps": vm_ticks[0] * progress_interval,
        }
    except sqlite3.OperationalError as exc:
        if "step_limit_hit" in locals() and step_limit_hit[0]:
            return {
                "ok": False,
                "error": (
                    f"SQL execution aborted by progress handler: exceeded VM step limit "
                    f"({max_vm_steps} steps)"
                ),
                "aborted_by_step_limit": True,
                "vm_ticks": vm_ticks[0],
            }
        if "blocked_events" in locals() and blocked_events:
            last_blk = blocked_events[-1]
            return {
                "ok": False,
                "error": (
                    f"Blocked by SQL sandbox authorizer ({last_blk['phase']}): "
                    f"{last_blk['action']} is not permitted"
                    + (f" ({last_blk['arg2']})" if last_blk.get("arg2") else "")
                ),
                "blocked_by_authorizer": True,
                "blocked_event": last_blk,
            }
        return {"ok": False, "error": f"SQLite OperationalError: {exc}"}
    except sqlite3.DatabaseError as exc:
        if "blocked_events" in locals() and blocked_events:
            last_blk = blocked_events[-1]
            return {
                "ok": False,
                "error": (
                    f"Blocked by SQL sandbox authorizer ({last_blk['phase']}): "
                    f"{last_blk['action']} is not permitted"
                    + (f" ({last_blk['arg2']})" if last_blk.get("arg2") else "")
                ),
                "blocked_by_authorizer": True,
                "blocked_event": last_blk,
            }
        return {"ok": False, "error": f"SQLite {type(exc).__name__}: {exc}"}
    finally:
        con.close()


# ===========================================================================
# MODE 2: Exact Decimal Ledger, BOM & Table Diff Engine (`decimal_ledger_reconcile`)
# ===========================================================================
_VOID_STATUS_WORDS = frozenset({"void", "voided", "cancelled", "canceled", "reversed"})
_DEBIT_WORDS = frozenset({"debit", "dr", "d"})
_CREDIT_WORDS = frozenset({"credit", "cr", "c"})


def _load_tabular_rows(raw: Any, name: str) -> list[dict[str, Any]]:
    if isinstance(raw, str):
        if len(raw) > MAX_TEXT_CHARS:
            raise ValueError(f"CSV input '{name}' exceeds {MAX_TEXT_CHARS} characters")
        cleaned = raw.lstrip("\ufeff")
        reader = csv.DictReader(io.StringIO(cleaned))
        if not reader.fieldnames:
            raise ValueError(f"CSV input '{name}' has no header row")
        rows: list[dict[str, Any]] = []
        for idx, r in enumerate(reader):
            if idx >= MAX_LEDGER_ROWS:
                raise ValueError(f"Table '{name}' exceeds maximum {MAX_LEDGER_ROWS} rows")
            rows.append({k.strip(): v for k, v in r.items() if k is not None})
        return rows
    if isinstance(raw, list):
        if len(raw) > MAX_LEDGER_ROWS:
            raise ValueError(f"Table '{name}' exceeds maximum {MAX_LEDGER_ROWS} rows")
        out: list[dict[str, Any]] = []
        for idx, item in enumerate(raw):
            if isinstance(item, dict):
                out.append({str(k): v for k, v in item.items()})
            elif isinstance(item, (int, float, str, Decimal)) and not isinstance(item, bool):
                out.append({"amount": item})
            else:
                raise ValueError(f"Row {idx} of '{name}' must be a dict or numeric scalar")
        return out
    raise ValueError(f"'{name}' must be a list of dicts or CSV string")


def _parse_fx_rates(params: dict[str, Any]) -> tuple[str | None, dict[str, Decimal], str]:
    base_currency = params.get("base_currency")
    base_ccy = str(base_currency).strip().upper() if base_currency else None
    fx_raw = params.get("fx_rates")
    fx_direction = str(params.get("fx_direction", "to_base")).strip().lower()
    if fx_direction not in ("to_base", "from_base"):
        raise ValueError("fx_direction must be 'to_base' or 'from_base'")
    fx: dict[str, Decimal] = {}
    if fx_raw is not None:
        if not isinstance(fx_raw, dict):
            raise ValueError("'fx_rates' must be a dict mapping currency -> rate")
        for ccy, rate in fx_raw.items():
            code = str(ccy).strip().upper()
            if not code:
                raise ValueError("Currency code in 'fx_rates' cannot be empty")
            d_rate = _to_decimal(rate, f"fx_rates[{code}]")
            if d_rate <= 0:
                raise ValueError(f"FX rate for '{code}' must be > 0")
            fx[code] = d_rate
    if base_ccy and base_ccy not in fx and fx:
        fx[base_ccy] = Decimal("1")
    return base_ccy, fx, fx_direction


def _convert_currency(
    amount: Decimal,
    ccy: str | None,
    base_ccy: str | None,
    fx: dict[str, Decimal],
    fx_direction: str,
) -> Decimal:
    if not fx:
        return amount
    if not ccy:
        if base_ccy:
            ccy = base_ccy
        else:
            raise ValueError("Row missing currency while 'fx_rates' is provided and no 'base_currency' default set")
    code = ccy.strip().upper()
    if base_ccy and code == base_ccy and code not in fx:
        return amount
    if code not in fx:
        raise ValueError(f"Missing FX rate for currency '{code}'")
    rate = fx[code]
    with localcontext() as ctx:
        ctx.prec = DECIMAL_PRECISION
        return amount * rate if fx_direction == "to_base" else amount / rate


def _aggregate_decimal_series(
    values: list[Decimal],
    *,
    quantize_dp: int | None,
    rounding: str,
) -> dict[str, Any]:
    if not values:
        return {"count": 0, "sum": "0", "mean": None, "min": None, "max": None}
    with localcontext() as ctx:
        ctx.prec = DECIMAL_PRECISION
        total = sum(values, Decimal("0"))
        mean = total / Decimal(len(values))
        mn = min(values)
        mx = max(values)
    return {
        "count": len(values),
        "sum": _fmt_decimal(total, quantize_dp, rounding),
        "mean": _fmt_decimal(mean, quantize_dp, rounding),
        "min": _fmt_decimal(mn, quantize_dp, rounding),
        "max": _fmt_decimal(mx, quantize_dp, rounding),
    }


def _reconcile_keyed_diff(params: dict[str, Any]) -> dict[str, Any]:
    left_raw = params.get("left")
    if left_raw is None:
        left_raw = params.get("before", params.get("table_a", params.get("expected")))
    right_raw = params.get("right")
    if right_raw is None:
        right_raw = params.get("after", params.get("table_b", params.get("actual")))
    if left_raw is None or right_raw is None:
        return {"ok": False, "error": "Keyed diff requires 'left'/'right' (or 'before'/'after') tables"}

    left_rows = _load_tabular_rows(left_raw, "left")
    right_rows = _load_tabular_rows(right_raw, "right")

    raw_keys = params.get("key_fields", params.get("key_field", params.get("key")))
    if isinstance(raw_keys, str) and raw_keys.strip():
        key_fields = [raw_keys.strip()]
    elif isinstance(raw_keys, list) and raw_keys and all(isinstance(k, str) and k.strip() for k in raw_keys):
        key_fields = [k.strip() for k in raw_keys]
    else:
        return {"ok": False, "error": "Keyed diff requires 'key_fields' (string or non-empty list of column names)"}

    numeric_fields_opt = params.get("numeric_fields")
    numeric_fields_set: set[str] | None = (
        {str(f) for f in numeric_fields_opt} if isinstance(numeric_fields_opt, list) else None
    )
    ignore_fields = {str(f) for f in params.get("ignore_fields", [])} if isinstance(params.get("ignore_fields"), list) else set()
    compare_fields_opt = params.get("compare_fields")
    compare_fields_set: set[str] | None = (
        {str(f) for f in compare_fields_opt} if isinstance(compare_fields_opt, list) else None
    )

    quantize_dp = params.get("quantize_dp")
    if quantize_dp is not None:
        quantize_dp = _as_strict_int(quantize_dp, "quantize_dp", min_val=0, max_val=20)
    rounding = _ROUNDING_MAP.get(str(params.get("rounding", "half_even")).lower().strip(), ROUND_HALF_EVEN)
    tol = _to_decimal(params.get("tolerance", "0"), "tolerance")
    if tol < 0:
        return {"ok": False, "error": "tolerance must be >= 0"}

    def _index_table(rows: list[dict[str, Any]], side: str) -> tuple[dict[tuple[str, ...], dict[str, Any]], list[dict[str, Any]]]:
        indexed: dict[tuple[str, ...], dict[str, Any]] = {}
        dups: list[dict[str, Any]] = []
        for idx, row in enumerate(rows):
            missing = [k for k in key_fields if k not in row]
            if missing:
                raise ValueError(f"Row {idx} in '{side}' is missing key field(s): {missing}")
            ktuple = tuple(str(row[k]) for k in key_fields)
            if ktuple in indexed:
                dups.append({"row_index": idx, "key": ktuple[0] if len(ktuple) == 1 else list(ktuple)})
            else:
                indexed[ktuple] = row
        return indexed, dups

    left_map, dup_left = _index_table(left_rows, "left")
    right_map, dup_right = _index_table(right_rows, "right")

    all_keys = sorted(set(left_map.keys()) | set(right_map.keys()))

    def _fmt_key(k: tuple[str, ...]) -> str | list[str]:
        return k[0] if len(k) == 1 else list(k)

    added: list[dict[str, Any]] = []
    removed: list[dict[str, Any]] = []
    modified: list[dict[str, Any]] = []
    unchanged_count = 0
    numeric_net_deltas: dict[str, Decimal] = defaultdict(lambda: Decimal("0"))
    numeric_fields_seen: set[str] = set(numeric_fields_set or ())

    with localcontext() as ctx:
        ctx.prec = DECIMAL_PRECISION
        for k in all_keys:
            in_l = k in left_map
            in_r = k in right_map
            if in_r and not in_l:
                rrow = right_map[k]
                added.append({"key": _fmt_key(k), "row": _to_json_safe(rrow)})
                for fld, rv in rrow.items():
                    if fld in key_fields or fld in ignore_fields:
                        continue
                    if compare_fields_set is not None and fld not in compare_fields_set:
                        continue
                    if numeric_fields_set is None or fld in numeric_fields_set:
                        rd = _try_decimal(rv)
                        if rd is not None:
                            numeric_fields_seen.add(fld)
                            numeric_net_deltas[fld] += rd
            elif in_l and not in_r:
                lrow = left_map[k]
                removed.append({"key": _fmt_key(k), "row": _to_json_safe(lrow)})
                for fld, lv in lrow.items():
                    if fld in key_fields or fld in ignore_fields:
                        continue
                    if compare_fields_set is not None and fld not in compare_fields_set:
                        continue
                    if numeric_fields_set is None or fld in numeric_fields_set:
                        ld = _try_decimal(lv)
                        if ld is not None:
                            numeric_fields_seen.add(fld)
                            numeric_net_deltas[fld] -= ld
            else:
                lrow = left_map[k]
                rrow = right_map[k]
                fields = sorted((set(lrow.keys()) | set(rrow.keys())) - set(key_fields) - ignore_fields)
                if compare_fields_set is not None:
                    fields = [f for f in fields if f in compare_fields_set]
                row_changes: dict[str, Any] = {}
                for fld in fields:
                    lv = lrow.get(fld)
                    rv = rrow.get(fld)
                    is_num_target = numeric_fields_set is not None and fld in numeric_fields_set
                    ld = _try_decimal(lv) if (numeric_fields_set is None or is_num_target) else None
                    rd = _try_decimal(rv) if (numeric_fields_set is None or is_num_target) else None
                    if ld is not None and rd is not None:
                        numeric_fields_seen.add(fld)
                        delta = rd - ld
                        numeric_net_deltas[fld] += delta
                        if abs(delta) > tol:
                            pct = None
                            if ld != 0:
                                pct = _fmt_decimal((delta / ld) * Decimal("100"), quantize_dp or 6, rounding)
                            row_changes[fld] = {
                                "left": _fmt_decimal(ld, quantize_dp, rounding),
                                "right": _fmt_decimal(rd, quantize_dp, rounding),
                                "delta": _fmt_decimal(delta, quantize_dp, rounding),
                                "abs_delta": _fmt_decimal(abs(delta), quantize_dp, rounding),
                                "pct_change": pct,
                            }
                    else:
                        if not _json_equal(lv, rv):
                            row_changes[fld] = {
                                "left": _to_json_safe(lv),
                                "right": _to_json_safe(rv),
                                "delta": None,
                            }
                if row_changes:
                    modified.append({"key": _fmt_key(k), "changes": row_changes})
                else:
                    unchanged_count += 1

    net_deltas_out = {
        fld: _fmt_decimal(numeric_net_deltas[fld], quantize_dp, rounding)
        for fld in sorted(numeric_fields_seen)
    }

    return {
        "ok": True,
        "op": "diff",
        "key_fields": key_fields,
        "added": added,
        "removed": removed,
        "modified": modified,
        "duplicate_keys_left": dup_left,
        "duplicate_keys_right": dup_right,
        "summary": {
            "left_count": len(left_rows),
            "right_count": len(right_rows),
            "added_count": len(added),
            "removed_count": len(removed),
            "modified_count": len(modified),
            "unchanged_count": unchanged_count,
            "is_identical": (
                len(added) == 0
                and len(removed) == 0
                and len(modified) == 0
                and len(dup_left) == 0
                and len(dup_right) == 0
            ),
            "numeric_net_deltas": net_deltas_out,
        },
    }


def solve_decimal_ledger_reconcile(params: dict[str, Any]) -> dict[str, Any]:
    """Exact Decimal accounting, multi-currency reconciliation, keyed diff & grouped aggregations."""
    op = str(params.get("op", "")).strip().lower()
    has_diff_inputs = any(k in params for k in ("left", "right", "before", "after", "table_a", "table_b"))
    if op == "diff" or (not op and has_diff_inputs):
        return _reconcile_keyed_diff(params)

    if op not in ("", "reconcile", "aggregate", "double_entry", "bom"):
        return {
            "ok": False,
            "error": f"Unknown decimal_ledger_reconcile op '{op}'; use reconcile, diff, aggregate, double_entry, or bom",
        }

    entries_raw = params.get("entries")
    if entries_raw is None:
        entries_raw = params.get("transactions", params.get("rows", params.get("items")))
    if entries_raw is None:
        return {"ok": False, "error": "Missing 'entries' (or 'transactions'/'rows'/'items')"}

    rows = _load_tabular_rows(entries_raw, "entries")
    base_ccy, fx, fx_direction = _parse_fx_rates(params)

    quantize_dp = params.get("quantize_dp")
    if quantize_dp is not None:
        quantize_dp = _as_strict_int(quantize_dp, "quantize_dp", min_val=0, max_val=20)
    rounding_name = str(params.get("rounding", "half_even")).strip().lower()
    if rounding_name not in _ROUNDING_MAP:
        return {"ok": False, "error": f"Unknown rounding mode '{rounding_name}'"}
    rounding = _ROUNDING_MAP[rounding_name]
    tol = _to_decimal(params.get("tolerance", "0"), "tolerance")
    if tol < 0:
        return {"ok": False, "error": "tolerance must be >= 0"}

    exclude_voided = _as_strict_bool(params.get("exclude_voided", True), "exclude_voided")
    exclude_duplicates = _as_strict_bool(params.get("exclude_duplicates", False), "exclude_duplicates")

    # Field name configuration (smart defaults)
    id_field = str(params.get("id_field", "")).strip()
    if not id_field:
        for cand in ("id", "tx_id", "transaction_id"):
            if any(cand in r for r in rows):
                id_field = cand
                break
    journal_field = str(params.get("journal_id_field", "")).strip()
    if not journal_field:
        for cand in ("journal_id", "entry_id", "je_id"):
            if any(cand in r for r in rows):
                journal_field = cand
                break
    account_field = str(params.get("account_field", "account")).strip()
    currency_field = str(params.get("currency_field", "currency")).strip()
    amount_field = str(params.get("amount_field", "amount")).strip()
    debit_field = str(params.get("debit_field", "debit")).strip()
    credit_field = str(params.get("credit_field", "credit")).strip()
    side_field = str(params.get("side_field", "")).strip()
    if not side_field:
        for cand in ("side", "entry_type", "dc"):
            if any(cand in r for r in rows):
                side_field = cand
                break
    qty_field = str(params.get("qty_field", "")).strip()
    unit_cost_field = str(params.get("unit_cost_field", "")).strip()
    if not qty_field:
        for cand in ("qty", "quantity"):
            if any(cand in r for r in rows):
                qty_field = cand
                break
    if not unit_cost_field:
        for cand in ("unit_cost", "unit_price", "price"):
            if any(cand in r for r in rows):
                unit_cost_field = cand
                break

    # Detect voided & reversed transactions
    reversed_target_ids: set[str] = set()
    for r in rows:
        rev_id = r.get("reverses_id")
        if rev_id is not None and str(rev_id).strip():
            reversed_target_ids.add(str(rev_id).strip())

    def _is_void_row(r: dict[str, Any]) -> tuple[bool, str | None]:
        for flag in ("void", "voided", "is_void"):
            if flag in r:
                val = r[flag]
                if val is True or (isinstance(val, str) and val.strip().lower() in ("true", "1", "yes", "void", "voided")):
                    return True, f"{flag}=true"
        status_val = r.get("status")
        if isinstance(status_val, str) and status_val.strip().lower() in _VOID_STATUS_WORDS:
            return True, f"status={status_val.strip().lower()}"
        if r.get("reverses_id") is not None and str(r.get("reverses_id")).strip():
            return True, f"reverses_id={r.get('reverses_id')}"
        if id_field and r.get(id_field) is not None and str(r[id_field]).strip() in reversed_target_ids:
            return True, "reversed_by_counter_entry"
        return False, None

    # Duplicate detection (by ID and by content fingerprint)
    seen_ids: dict[str, list[int]] = defaultdict(list)
    fingerprint_fields_opt = params.get("dedup_keys")
    if isinstance(fingerprint_fields_opt, list) and fingerprint_fields_opt:
        fp_fields = [str(f) for f in fingerprint_fields_opt]
    else:
        fp_fields = None

    voided_entries: list[dict[str, Any]] = []
    active_indices: list[int] = []
    content_buckets: dict[str, list[int]] = defaultdict(list)

    for idx, r in enumerate(rows):
        is_void, reason = _is_void_row(r)
        if is_void:
            voided_entries.append({
                "row_index": idx,
                "id": str(r[id_field]) if (id_field and r.get(id_field) is not None) else None,
                "reason": reason,
            })
            if exclude_voided:
                continue
        if id_field and r.get(id_field) is not None and str(r[id_field]).strip() != "":
            seen_ids[str(r[id_field]).strip()].append(idx)
        if fp_fields is not None:
            fp_obj = {f: r.get(f) for f in fp_fields}
        else:
            fp_obj = {k: v for k, v in r.items() if k != id_field}
        fp_key = json.dumps(_to_json_safe(fp_obj), sort_keys=True, separators=(",", ":"))
        content_buckets[fp_key].append(idx)
        active_indices.append(idx)

    duplicate_ids = [
        {"id": k, "row_indices": idxs, "count": len(idxs)}
        for k, idxs in sorted(seen_ids.items())
        if len(idxs) > 1
    ]
    duplicate_content_groups = [
        {"row_indices": idxs, "count": len(idxs), "sample": _to_json_safe(rows[idxs[0]])}
        for idxs in content_buckets.values()
        if len(idxs) > 1
    ]

    excluded_dup_indices: set[int] = set()
    if exclude_duplicates:
        for d_info in duplicate_ids:
            excluded_dup_indices.update(d_info["row_indices"][1:])
        if not duplicate_ids or fp_fields is not None:
            for g in duplicate_content_groups:
                excluded_dup_indices.update(g["row_indices"][1:])

    effective_indices = [i for i in active_indices if i not in excluded_dup_indices]

    # Detect whether ledger is double-entry
    has_debit_credit_cols = any((debit_field in rows[i] or credit_field in rows[i]) for i in effective_indices)
    has_side_col = bool(side_field) and any(side_field in rows[i] for i in effective_indices)
    is_double_entry = has_debit_credit_cols or has_side_col or (op == "double_entry")

    total_debits = Decimal("0")
    total_credits = Decimal("0")
    journal_debits: dict[str, Decimal] = defaultdict(lambda: Decimal("0"))
    journal_credits: dict[str, Decimal] = defaultdict(lambda: Decimal("0"))
    account_debits: dict[str, Decimal] = defaultdict(lambda: Decimal("0"))
    account_credits: dict[str, Decimal] = defaultdict(lambda: Decimal("0"))
    currency_totals: dict[str, Decimal] = defaultdict(lambda: Decimal("0"))

    computed_rows: list[dict[str, Any]] = []
    primary_amounts: list[Decimal] = []

    with localcontext() as ctx:
        ctx.prec = DECIMAL_PRECISION
        for idx in effective_indices:
            r = rows[idx]
            ccy_raw = r.get(currency_field)
            ccy = str(ccy_raw).strip().upper() if (ccy_raw is not None and str(ccy_raw).strip()) else base_ccy

            if is_double_entry:
                if has_debit_credit_cols and (debit_field in r or credit_field in r):
                    d_raw = r.get(debit_field, 0)
                    c_raw = r.get(credit_field, 0)
                    d_orig = Decimal("0") if (d_raw is None or str(d_raw).strip() == "") else _to_decimal(d_raw, f"row[{idx}].{debit_field}")
                    c_orig = Decimal("0") if (c_raw is None or str(c_raw).strip() == "") else _to_decimal(c_raw, f"row[{idx}].{credit_field}")
                    if d_orig < 0 or c_orig < 0:
                        return {"ok": False, "error": f"Row {idx} has negative debit/credit value"}
                elif has_side_col and side_field in r:
                    side_val = str(r.get(side_field, "")).strip().lower()
                    amt_orig = _to_decimal(r.get(amount_field), f"row[{idx}].{amount_field}")
                    if amt_orig < 0:
                        return {"ok": False, "error": f"Row {idx} has negative amount with explicit side '{side_val}'"}
                    if side_val in _DEBIT_WORDS:
                        d_orig, c_orig = amt_orig, Decimal("0")
                    elif side_val in _CREDIT_WORDS:
                        d_orig, c_orig = Decimal("0"), amt_orig
                    else:
                        return {"ok": False, "error": f"Row {idx} has invalid side '{side_val}'; expected debit/credit"}
                else:
                    return {"ok": False, "error": f"Row {idx} missing debit/credit or side/amount fields for double-entry"}

                d_base = _convert_currency(d_orig, ccy, base_ccy, fx, fx_direction)
                c_base = _convert_currency(c_orig, ccy, base_ccy, fx, fx_direction)
                net_base = d_base - c_base
                total_debits += d_base
                total_credits += c_base
                if ccy:
                    currency_totals[ccy] += (d_orig - c_orig)
                if journal_field and r.get(journal_field) is not None:
                    jid = str(r[journal_field])
                    journal_debits[jid] += d_base
                    journal_credits[jid] += c_base
                if account_field in r and r.get(account_field) is not None:
                    acct = str(r[account_field])
                    account_debits[acct] += d_base
                    account_credits[acct] += c_base
                primary_amounts.append(net_base)
                computed_rows.append({
                    **r,
                    "_amount_base": net_base,
                    "_debit_base": d_base,
                    "_credit_base": c_base,
                })
            else:
                if amount_field in r and r.get(amount_field) is not None and str(r.get(amount_field)).strip() != "":
                    amt_orig = _to_decimal(r[amount_field], f"row[{idx}].{amount_field}")
                elif qty_field and unit_cost_field and qty_field in r and unit_cost_field in r:
                    qty = _to_decimal(r[qty_field], f"row[{idx}].{qty_field}")
                    ucost = _to_decimal(r[unit_cost_field], f"row[{idx}].{unit_cost_field}")
                    amt_orig = qty * ucost
                elif op == "aggregate":
                    # Aggregate mode can operate on explicit value_fields even without 'amount'
                    amt_orig = Decimal("0")
                else:
                    return {
                        "ok": False,
                        "error": f"Row {idx} missing '{amount_field}' (or '{qty_field}'/'{unit_cost_field}')",
                    }
                amt_base = _convert_currency(amt_orig, ccy, base_ccy, fx, fx_direction)
                if ccy:
                    currency_totals[ccy] += amt_orig
                if account_field in r and r.get(account_field) is not None:
                    acct = str(r[account_field])
                    if amt_base >= 0:
                        account_debits[acct] += amt_base
                    else:
                        account_credits[acct] += (-amt_base)
                primary_amounts.append(amt_base)
                computed_rows.append({**r, "_amount_base": amt_base})

    # Grouped aggregations
    raw_group_by = params.get("group_by")
    if isinstance(raw_group_by, str) and raw_group_by.strip():
        group_by = [raw_group_by.strip()]
    elif isinstance(raw_group_by, list):
        group_by = [str(g).strip() for g in raw_group_by if str(g).strip()]
    else:
        group_by = []

    raw_val_fields = params.get("value_fields")
    if isinstance(raw_val_fields, str) and raw_val_fields.strip():
        value_fields = [raw_val_fields.strip()]
    elif isinstance(raw_val_fields, list) and raw_val_fields:
        value_fields = [str(v).strip() for v in raw_val_fields if str(v).strip()]
    else:
        value_fields = ["_amount_base"]

    groups_out: dict[str, Any] = {}
    if group_by or op == "aggregate":
        buckets: dict[tuple[str, ...], list[dict[str, Any]]] = defaultdict(list)
        for cr in computed_rows:
            gkey = tuple(str(cr.get(g, "")) for g in group_by) if group_by else ("__all__",)
            buckets[gkey].append(cr)
        for gkey in sorted(buckets.keys()):
            g_label = gkey[0] if len(gkey) == 1 else " | ".join(gkey)
            g_rows = buckets[gkey]
            if value_fields == ["_amount_base"]:
                vals = [r["_amount_base"] for r in g_rows]
                groups_out[g_label] = _aggregate_decimal_series(vals, quantize_dp=quantize_dp, rounding=rounding)
            else:
                field_aggs: dict[str, Any] = {}
                for vf in value_fields:
                    vals = []
                    for r in g_rows:
                        if vf == "_amount_base":
                            vals.append(r["_amount_base"])
                        elif vf in r and r[vf] is not None and str(r[vf]).strip() != "":
                            v_dec = _to_decimal(r[vf], f"group[{g_label}].{vf}")
                            if fx:
                                r_ccy_raw = r.get(currency_field)
                                r_ccy = (
                                    str(r_ccy_raw).strip().upper()
                                    if (r_ccy_raw is not None and str(r_ccy_raw).strip())
                                    else base_ccy
                                )
                                v_dec = _convert_currency(v_dec, r_ccy, base_ccy, fx, fx_direction)
                            vals.append(v_dec)
                    field_aggs[vf] = _aggregate_decimal_series(vals, quantize_dp=quantize_dp, rounding=rounding)
                groups_out[g_label] = field_aggs

    overall_stats = _aggregate_decimal_series(primary_amounts, quantize_dp=quantize_dp, rounding=rounding)

    result: dict[str, Any] = {
        "ok": True,
        "op": op or "reconcile",
        "base_currency": base_ccy,
        "total_rows": len(rows),
        "active_rows": len(effective_indices),
        "voided_count": len(voided_entries),
        "voided_entries": voided_entries,
        "has_duplicates": bool(duplicate_ids or duplicate_content_groups),
        "duplicate_ids": duplicate_ids,
        "duplicate_content_groups": duplicate_content_groups,
        "overall": overall_stats,
        "currency_totals": {
            ccy: _fmt_decimal(tot, quantize_dp, rounding)
            for ccy, tot in sorted(currency_totals.items())
        },
    }

    if is_double_entry:
        with localcontext() as ctx:
            ctx.prec = DECIMAL_PRECISION
            imbalance = total_debits - total_credits
            balanced = abs(imbalance) <= tol
            imbalanced_journals = []
            for jid in sorted(set(journal_debits.keys()) | set(journal_credits.keys())):
                jd = journal_debits[jid]
                jc = journal_credits[jid]
                jdiff = jd - jc
                if abs(jdiff) > tol:
                    imbalanced_journals.append({
                        "journal_id": jid,
                        "debits": _fmt_decimal(jd, quantize_dp, rounding),
                        "credits": _fmt_decimal(jc, quantize_dp, rounding),
                        "imbalance": _fmt_decimal(jdiff, quantize_dp, rounding),
                    })
            trial_balance = {}
            for acct in sorted(set(account_debits.keys()) | set(account_credits.keys())):
                ad = account_debits[acct]
                ac = account_credits[acct]
                trial_balance[acct] = {
                    "debits": _fmt_decimal(ad, quantize_dp, rounding),
                    "credits": _fmt_decimal(ac, quantize_dp, rounding),
                    "net": _fmt_decimal(ad - ac, quantize_dp, rounding),
                }
        result["double_entry"] = {
            "total_debits": _fmt_decimal(total_debits, quantize_dp, rounding),
            "total_credits": _fmt_decimal(total_credits, quantize_dp, rounding),
            "imbalance": _fmt_decimal(imbalance, quantize_dp, rounding),
            "balanced": balanced and len(imbalanced_journals) == 0,
            "overall_balanced": balanced,
            "imbalanced_journals": imbalanced_journals,
            "trial_balance": trial_balance,
        }
        result["balanced"] = result["double_entry"]["balanced"]

    if "expected_total" in params and params["expected_total"] is not None:
        exp = _to_decimal(params["expected_total"], "expected_total")
        actual_sum = sum(primary_amounts, Decimal("0"))
        delta = actual_sum - exp
        result["expected_check"] = {
            "expected": _fmt_decimal(exp, quantize_dp, rounding),
            "actual": _fmt_decimal(actual_sum, quantize_dp, rounding),
            "delta": _fmt_decimal(delta, quantize_dp, rounding),
            "matches": abs(delta) <= tol,
        }

    if groups_out:
        result["grouped"] = groups_out

    return result


# ===========================================================================
# MODE 3: Format Parser/Converter & JSON Schema Subset Validator
# ===========================================================================
_MD_SEP_CELL_RE = re.compile(r"^:?-{1,}:?$")


def _split_md_pipe_row(line: str) -> list[str]:
    """Split a Markdown GFM pipe table row, preserving escaped pipes '\\|'."""
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    # Strip unescaped trailing pipe
    if s.endswith("|") and not (len(s) >= 2 and s[-2] == "\\"):
        s = s[:-1]
    cells: list[str] = []
    cur: list[str] = []
    i = 0
    n = len(s)
    while i < n:
        ch = s[i]
        if ch == "\\" and i + 1 < n and s[i + 1] == "|":
            cur.append("|")
            i += 2
        elif ch == "|":
            cells.append("".join(cur).strip())
            cur = []
            i += 1
        else:
            cur.append(ch)
            i += 1
    cells.append("".join(cur).strip())
    return cells


def _parse_markdown_table(text: str, *, infer_types: bool = False) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Extract and parse a GFM Markdown pipe table into a list of row dicts."""
    if len(text) > MAX_TEXT_CHARS:
        raise ValueError(f"Markdown input exceeds {MAX_TEXT_CHARS} characters")
    lines = text.splitlines()
    tables: list[tuple[list[str], list[str], list[dict[str, Any]]]] = []
    i = 0
    n = len(lines)
    while i < n - 1:
        line = lines[i].strip()
        nxt = lines[i + 1].strip()
        if "|" in line and "|" in nxt:
            hdr_cells = _split_md_pipe_row(line)
            sep_cells = _split_md_pipe_row(nxt)
            if (
                len(hdr_cells) >= 1
                and len(sep_cells) == len(hdr_cells)
                and all(_MD_SEP_CELL_RE.match(c.strip()) for c in sep_cells)
                and any(h != "" for h in hdr_cells)
            ):
                # Disambiguate empty/duplicate headers deterministically
                headers = _disambiguate_columns([h if h else f"col_{idx + 1}" for idx, h in enumerate(hdr_cells)])
                alignments = []
                for sc in sep_cells:
                    sc_s = sc.strip()
                    if sc_s.startswith(":") and sc_s.endswith(":"):
                        alignments.append("center")
                    elif sc_s.startswith(":"):
                        alignments.append("left")
                    elif sc_s.endswith(":"):
                        alignments.append("right")
                    else:
                        alignments.append("default")
                rows: list[dict[str, Any]] = []
                j = i + 2
                while j < n:
                    rline = lines[j].strip()
                    if not rline or "|" not in rline:
                        break
                    cells = _split_md_pipe_row(rline)
                    if len(cells) < len(headers):
                        cells.extend([""] * (len(headers) - len(cells)))
                    elif len(cells) > len(headers):
                        cells = cells[: len(headers)]
                    row_dict: dict[str, Any] = {}
                    for h, val in zip(headers, cells):
                        row_dict[h] = _infer_scalar(val, empty_as_null=True) if infer_types else val
                    rows.append(row_dict)
                    j += 1
                tables.append((headers, alignments, rows))
                i = j
                continue
        i += 1

    if not tables:
        raise ValueError("No valid Markdown pipe table found (requires header row + separator row like |---|---|)")

    headers, alignments, rows = tables[0]
    meta = {
        "headers": headers,
        "alignments": dict(zip(headers, alignments)),
        "tables_found": len(tables),
        "row_count": len(rows),
    }
    return rows, meta


def _serialize_markdown_table(obj: Any) -> str:
    if isinstance(obj, dict):
        rows = [obj]
    elif isinstance(obj, list) and all(isinstance(r, dict) for r in obj):
        rows = obj
    else:
        raise ValueError("Markdown table serialization requires a list of objects (or a single object)")
    if not rows:
        raise ValueError("Cannot serialize empty list to Markdown table")
    headers: list[str] = []
    seen: set[str] = set()
    for r in rows:
        for k in r.keys():
            ks = str(k)
            if ks not in seen:
                seen.add(ks)
                headers.append(ks)

    def _esc(val: Any) -> str:
        if val is None:
            s = ""
        elif isinstance(val, bool):
            s = "true" if val else "false"
        elif isinstance(val, (dict, list)):
            s = json.dumps(_to_json_safe(val), sort_keys=True, separators=(",", ":"))
        else:
            s = str(val)
        return s.replace("|", "\\|").replace("\r\n", "<br>").replace("\n", "<br>")

    out_lines = [
        "| " + " | ".join(_esc(h) for h in headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for r in rows:
        out_lines.append("| " + " | ".join(_esc(r.get(h)) for h in headers) + " |")
    return "\n".join(out_lines)


def _toml_format_key(k: str) -> str:
    if re.match(r"^[A-Za-z0-9_-]+$", k):
        return k
    return json.dumps(k, ensure_ascii=False)


def _toml_format_value(v: Any) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        if not math.isfinite(v):
            raise ValueError("TOML serializer does not allow NaN/Infinity")
        return repr(v)
    if isinstance(v, str):
        return json.dumps(v, ensure_ascii=False)
    if isinstance(v, (datetime.datetime, datetime.date, datetime.time)):
        return v.isoformat()
    if isinstance(v, list):
        return "[" + ", ".join(_toml_format_value(x) for x in v) + "]"
    if isinstance(v, dict):
        items = [f"{_toml_format_key(str(k))} = {_toml_format_value(val)}" for k, val in v.items() if val is not None]
        return "{ " + ", ".join(items) + " }"
    if v is None:
        raise ValueError("TOML has no null type; remove null values or use JSON output")
    return json.dumps(str(v), ensure_ascii=False)


def _serialize_toml(obj: Any) -> str:
    if not isinstance(obj, dict):
        raise ValueError("TOML root document must be a JSON object/table")
    lines: list[str] = []

    def _emit_table(tbl: dict[str, Any], prefix: list[str]) -> None:
        scalar_items: list[tuple[str, Any]] = []
        dict_items: list[tuple[str, dict[str, Any]]] = []
        aot_items: list[tuple[str, list[dict[str, Any]]]] = []
        for k, v in tbl.items():
            ks = str(k)
            if isinstance(v, dict):
                dict_items.append((ks, v))
            elif isinstance(v, list) and v and all(isinstance(el, dict) for el in v):
                aot_items.append((ks, v))
            else:
                scalar_items.append((ks, v))
        if prefix and (scalar_items or (not dict_items and not aot_items)):
            header = ".".join(_toml_format_key(p) for p in prefix)
            lines.append(f"[{header}]")
        for k, v in scalar_items:
            lines.append(f"{_toml_format_key(k)} = {_toml_format_value(v)}")
        if scalar_items and (dict_items or aot_items):
            lines.append("")
        for k, sub in dict_items:
            _emit_table(sub, prefix + [k])
            lines.append("")
        for k, arr in aot_items:
            header = ".".join(_toml_format_key(p) for p in prefix + [k])
            for elem in arr:
                lines.append(f"[[{header}]]")
                for ek, ev in elem.items():
                    lines.append(f"{_toml_format_key(str(ek))} = {_toml_format_value(ev)}")
                lines.append("")

    _emit_table(obj, [])
    out = "\n".join(lines).strip() + "\n"
    # Self-verify generated TOML parses cleanly via stdlib tomllib
    tomllib.loads(out)
    return out


def _parse_format(text: str, fmt: str, *, infer_types: bool = False, delimiter: str = ",") -> tuple[Any, dict[str, Any]]:
    if len(text) > MAX_TEXT_CHARS:
        raise ValueError(f"Input text exceeds maximum {MAX_TEXT_CHARS} characters")
    f = fmt.strip().lower()
    meta: dict[str, Any] = {"format": f}

    if f == "json":
        parsed = json.loads(text)
        _check_depth(parsed)
        return parsed, meta

    if f == "toml":
        parsed = tomllib.loads(text)
        _check_depth(parsed)
        return _to_json_safe(parsed), meta

    if f == "csv":
        cleaned = text.lstrip("\ufeff")
        reader = csv.DictReader(io.StringIO(cleaned), delimiter=delimiter)
        if not reader.fieldnames:
            raise ValueError("CSV input has no header row")
        headers = [h.strip() for h in reader.fieldnames if h is not None]
        rows: list[dict[str, Any]] = []
        for idx, raw_row in enumerate(reader):
            if idx >= MAX_SQL_ROWS_PER_TABLE:
                raise ValueError(f"CSV exceeds maximum {MAX_SQL_ROWS_PER_TABLE} rows")
            row_d: dict[str, Any] = {}
            for orig_k, h in zip(reader.fieldnames, headers):
                val = raw_row.get(orig_k)
                if val is None:
                    row_d[h] = None
                elif infer_types:
                    row_d[h] = _infer_scalar(val, empty_as_null=True)
                else:
                    row_d[h] = val
            rows.append(row_d)
        meta["headers"] = headers
        meta["row_count"] = len(rows)
        return rows, meta

    if f == "ini":
        parser = configparser.ConfigParser(interpolation=None)
        parser.optionxform = str  # type: ignore[assignment]
        parser.read_string(text)
        out: dict[str, dict[str, Any]] = {}
        defaults = dict(parser.defaults())
        if defaults:
            out["DEFAULT"] = {
                k: (_infer_scalar(v, empty_as_null=False) if infer_types else v)
                for k, v in defaults.items()
            }
        for sec in parser.sections():
            out[sec] = {}
            for k, v in parser.items(sec, raw=True):
                if k in defaults and v == defaults[k]:
                    continue
                out[sec][k] = _infer_scalar(v, empty_as_null=False) if infer_types else v
        meta["sections"] = list(out.keys())
        return out, meta

    if f in ("markdown_table", "md_table", "markdown", "md"):
        rows, md_meta = _parse_markdown_table(text, infer_types=infer_types)
        meta.update(md_meta)
        meta["format"] = "markdown_table"
        return rows, meta

    raise ValueError(f"Unsupported input_format '{fmt}'; expected json, csv, toml, ini, or markdown_table")


def _serialize_format(obj: Any, fmt: str, *, delimiter: str = ",") -> str:
    f = fmt.strip().lower()
    if f == "json":
        return json.dumps(_to_json_safe(obj), indent=2, ensure_ascii=False, allow_nan=False)

    if f == "csv":
        if isinstance(obj, dict):
            rows = [obj]
        elif isinstance(obj, list) and all(isinstance(r, dict) for r in obj):
            rows = obj
        else:
            raise ValueError("CSV serialization requires a list of objects (or a single object)")
        headers: list[str] = []
        seen: set[str] = set()
        for r in rows:
            for k in r.keys():
                ks = str(k)
                if ks not in seen:
                    seen.add(ks)
                    headers.append(ks)
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=headers, delimiter=delimiter, lineterminator="\n")
        writer.writeheader()
        for r in rows:
            flat = {}
            for h in headers:
                v = r.get(h)
                if v is None:
                    flat[h] = ""
                elif isinstance(v, (dict, list)):
                    flat[h] = json.dumps(_to_json_safe(v), sort_keys=True, separators=(",", ":"))
                elif isinstance(v, bool):
                    flat[h] = "true" if v else "false"
                else:
                    flat[h] = str(v)
            writer.writerow(flat)
        return buf.getvalue()

    if f == "toml":
        return _serialize_toml(obj)

    if f == "ini":
        if not isinstance(obj, dict) or not all(isinstance(v, dict) for v in obj.values()):
            raise ValueError("INI serialization requires a 2-level dict of {section: {key: value}}")
        parser = configparser.ConfigParser(interpolation=None)
        parser.optionxform = str  # type: ignore[assignment]
        for sec, mapping in obj.items():
            sec_s = str(sec)
            if sec_s != "DEFAULT":
                parser.add_section(sec_s)
            for k, v in mapping.items():
                if v is None:
                    sv = ""
                elif isinstance(v, bool):
                    sv = "true" if v else "false"
                elif isinstance(v, (dict, list)):
                    sv = json.dumps(_to_json_safe(v), sort_keys=True, separators=(",", ":"))
                else:
                    sv = str(v)
                parser.set(sec_s, str(k), sv)
        buf = io.StringIO()
        parser.write(buf)
        return buf.getvalue()

    if f in ("markdown_table", "md_table", "markdown", "md"):
        return _serialize_markdown_table(obj)

    raise ValueError(f"Unsupported output_format '{fmt}'; expected json, csv, toml, ini, or markdown_table")


# --- JSON Schema Subset Validator (strict bool-is-not-int semantics!) ---
def _json_type_name(val: Any) -> str:
    if val is None:
        return "null"
    if isinstance(val, bool):
        return "boolean"
    if isinstance(val, int):
        return "integer"
    if isinstance(val, float):
        return "number"
    if isinstance(val, str):
        return "string"
    if isinstance(val, list):
        return "array"
    if isinstance(val, dict):
        return "object"
    return type(val).__name__


def _matches_json_type(val: Any, expected_type: str) -> bool:
    if expected_type == "null":
        return val is None
    if expected_type == "boolean":
        return isinstance(val, bool)
    if expected_type == "integer":
        # Explicitly defend against Python's bool-is-subclass-of-int trap!
        return isinstance(val, int) and not isinstance(val, bool)
    if expected_type == "number":
        return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val)
    if expected_type == "string":
        return isinstance(val, str)
    if expected_type == "array":
        return isinstance(val, list)
    if expected_type == "object":
        return isinstance(val, dict)
    raise ValueError(f"Unsupported JSON Schema type '{expected_type}'")


def _json_equal(a: Any, b: Any) -> bool:
    """JSON-typed structural equality: bool NEVER equals int/float (True != 1, False != 0)."""
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if (isinstance(a, float) and not math.isfinite(a)) or (isinstance(b, float) and not math.isfinite(b)):
            return False
        return Decimal(str(a)) == Decimal(str(b))
    if isinstance(a, str) and isinstance(b, str):
        return a == b
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_json_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return set(a.keys()) == set(b.keys()) and all(_json_equal(a[k], b[k]) for k in a)
    return False


_SIMPLE_PROP_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _join_json_path(base: str, prop: str) -> str:
    if _SIMPLE_PROP_RE.match(prop):
        return f"{base}.{prop}"
    escaped = prop.replace("\\", "\\\\").replace("'", "\\'")
    return f"{base}['{escaped}']"


def _summarize_actual(val: Any) -> Any:
    if isinstance(val, str) and len(val) > 120:
        return val[:117] + "..."
    if isinstance(val, (list, dict)):
        return f"<{_json_type_name(val)} len={len(val)}>"
    return _to_json_safe(val)


def _validate_json_schema_node(
    instance: Any,
    schema: Any,
    path: str,
    errors: list[dict[str, Any]],
    depth: int = 0,
) -> None:
    if len(errors) >= MAX_VALIDATION_ERRORS:
        return
    if depth > MAX_SCHEMA_DEPTH:
        errors.append({
            "path": path,
            "keyword": "depth",
            "message": f"Schema validation exceeded max depth ({MAX_SCHEMA_DEPTH})",
        })
        return
    if isinstance(schema, bool):
        if not schema:
            errors.append({
                "path": path,
                "keyword": "schema",
                "message": "Value is disallowed by boolean schema false",
                "actual": _summarize_actual(instance),
            })
        return
    if not isinstance(schema, dict):
        raise ValueError(f"Schema at '{path}' must be a JSON object or boolean")

    def _add_err(err_path: str, keyword: str, message: str, expected: Any = None, actual: Any = None) -> None:
        if len(errors) < MAX_VALIDATION_ERRORS:
            entry: dict[str, Any] = {
                "path": err_path,
                "keyword": keyword,
                "message": message,
            }
            if expected is not None:
                entry["expected"] = _to_json_safe(expected)
            if actual is not None:
                entry["actual"] = actual
            errors.append(entry)

    # 1. type
    if "type" in schema:
        t_spec = schema["type"]
        if isinstance(t_spec, str):
            allowed_types = [t_spec]
        elif isinstance(t_spec, list) and t_spec and all(isinstance(t, str) for t in t_spec):
            allowed_types = t_spec
        else:
            raise ValueError(f"Invalid 'type' specification at '{path}': {t_spec!r}")
        if not any(_matches_json_type(instance, t) for t in allowed_types):
            actual_t = _json_type_name(instance)
            _add_err(
                path,
                "type",
                f"Expected type {t_spec!r}, got '{actual_t}' ({_summarize_actual(instance)!r})",
                expected=t_spec,
                actual=actual_t,
            )

    # 2. enum & const (bool-safe equality)
    if "enum" in schema:
        enum_vals = schema["enum"]
        if not isinstance(enum_vals, list):
            raise ValueError(f"'enum' at '{path}' must be a list")
        if not any(_json_equal(instance, ev) for ev in enum_vals):
            _add_err(
                path,
                "enum",
                f"Value {_summarize_actual(instance)!r} is not in allowed enum",
                expected=enum_vals,
                actual=_summarize_actual(instance),
            )

    if "const" in schema:
        if not _json_equal(instance, schema["const"]):
            _add_err(
                path,
                "const",
                f"Value {_summarize_actual(instance)!r} does not equal const {schema['const']!r}",
                expected=schema["const"],
                actual=_summarize_actual(instance),
            )

    # 3. Numeric constraints (explicitly exclude bool!)
    is_numeric = isinstance(instance, (int, float)) and not isinstance(instance, bool) and math.isfinite(instance)
    if is_numeric:
        inst_dec = _to_decimal(instance, path)
        if "minimum" in schema:
            mn = _to_decimal(schema["minimum"], f"{path}.minimum")
            if inst_dec < mn:
                _add_err(path, "minimum", f"Value {instance} is less than minimum {schema['minimum']}", expected=schema["minimum"], actual=instance)
        if "maximum" in schema:
            mx = _to_decimal(schema["maximum"], f"{path}.maximum")
            if inst_dec > mx:
                _add_err(path, "maximum", f"Value {instance} is greater than maximum {schema['maximum']}", expected=schema["maximum"], actual=instance)
        if "exclusiveMinimum" in schema:
            emn = _to_decimal(schema["exclusiveMinimum"], f"{path}.exclusiveMinimum")
            if inst_dec <= emn:
                _add_err(path, "exclusiveMinimum", f"Value {instance} must be > {schema['exclusiveMinimum']}", expected=schema["exclusiveMinimum"], actual=instance)
        if "exclusiveMaximum" in schema:
            emx = _to_decimal(schema["exclusiveMaximum"], f"{path}.exclusiveMaximum")
            if inst_dec >= emx:
                _add_err(path, "exclusiveMaximum", f"Value {instance} must be < {schema['exclusiveMaximum']}", expected=schema["exclusiveMaximum"], actual=instance)
        if "multipleOf" in schema:
            mult = _to_decimal(schema["multipleOf"], f"{path}.multipleOf")
            if mult <= 0:
                raise ValueError(f"'multipleOf' at '{path}' must be > 0")
            with localcontext() as ctx:
                ctx.prec = DECIMAL_PRECISION
                rem = inst_dec % mult
            if rem != 0:
                _add_err(path, "multipleOf", f"Value {instance} is not a multiple of {schema['multipleOf']}", expected=schema["multipleOf"], actual=instance)

    # 4. String constraints
    if isinstance(instance, str):
        if "minLength" in schema:
            ml = _as_strict_int(schema["minLength"], "minLength", min_val=0)
            if len(instance) < ml:
                _add_err(path, "minLength", f"String length {len(instance)} < minLength {ml}", expected=ml, actual=len(instance))
        if "maxLength" in schema:
            xl = _as_strict_int(schema["maxLength"], "maxLength", min_val=0)
            if len(instance) > xl:
                _add_err(path, "maxLength", f"String length {len(instance)} > maxLength {xl}", expected=xl, actual=len(instance))
        if "pattern" in schema:
            pat = schema["pattern"]
            if not isinstance(pat, str) or len(pat) > MAX_REGEX_PATTERN_LEN:
                raise ValueError(f"Invalid regex pattern at '{path}'")
            if len(instance) > MAX_REGEX_INPUT_LEN:
                _add_err(path, "pattern", f"String exceeds safe regex check length ({MAX_REGEX_INPUT_LEN})", expected=pat, actual=len(instance))
            else:
                try:
                    compiled = re.compile(pat)
                except re.error as exc:
                    raise ValueError(f"Invalid regex pattern {pat!r} at '{path}': {exc}") from exc
                if compiled.search(instance) is None:
                    _add_err(path, "pattern", f"String {_summarize_actual(instance)!r} does not match pattern {pat!r}", expected=pat, actual=_summarize_actual(instance))

    # 5. Array constraints
    if isinstance(instance, list):
        if "minItems" in schema:
            mi = _as_strict_int(schema["minItems"], "minItems", min_val=0)
            if len(instance) < mi:
                _add_err(path, "minItems", f"Array length {len(instance)} < minItems {mi}", expected=mi, actual=len(instance))
        if "maxItems" in schema:
            xi = _as_strict_int(schema["maxItems"], "maxItems", min_val=0)
            if len(instance) > xi:
                _add_err(path, "maxItems", f"Array length {len(instance)} > maxItems {xi}", expected=xi, actual=len(instance))
        if schema.get("uniqueItems") is True:
            for i in range(len(instance)):
                for j in range(i + 1, len(instance)):
                    if _json_equal(instance[i], instance[j]):
                        _add_err(f"{path}[{j}]", "uniqueItems", f"Duplicate array item matches index {i}", expected=True, actual=_summarize_actual(instance[j]))
                        break
        if "items" in schema:
            items_schema = schema["items"]
            if isinstance(items_schema, (dict, bool)):
                for i, elem in enumerate(instance):
                    _validate_json_schema_node(elem, items_schema, f"{path}[{i}]", errors, depth + 1)
            elif isinstance(items_schema, list):
                for i, sub_s in enumerate(items_schema):
                    if i < len(instance):
                        _validate_json_schema_node(instance[i], sub_s, f"{path}[{i}]", errors, depth + 1)

    # 6. Object constraints
    if isinstance(instance, dict):
        if "required" in schema:
            req = schema["required"]
            if not isinstance(req, list) or not all(isinstance(r, str) for r in req):
                raise ValueError(f"'required' at '{path}' must be a list of property names")
            for prop in req:
                if prop not in instance:
                    _add_err(
                        _join_json_path(path, prop),
                        "required",
                        f"Missing required property '{prop}' on '{path}'",
                        expected=prop,
                    )

        props = schema.get("properties", {})
        if props is not None and not isinstance(props, dict):
            raise ValueError(f"'properties' at '{path}' must be a dict")
        if isinstance(props, dict):
            for prop, prop_schema in props.items():
                if prop in instance:
                    _validate_json_schema_node(
                        instance[prop],
                        prop_schema,
                        _join_json_path(path, prop),
                        errors,
                        depth + 1,
                    )

        if "additionalProperties" in schema:
            add_p = schema["additionalProperties"]
            known = set(props.keys()) if isinstance(props, dict) else set()
            extra_keys = [k for k in instance.keys() if k not in known]
            if add_p is False:
                for ek in extra_keys:
                    _add_err(
                        _join_json_path(path, ek),
                        "additionalProperties",
                        f"Additional property '{ek}' is not allowed on '{path}'",
                        expected=False,
                        actual=_summarize_actual(instance[ek]),
                    )
            elif isinstance(add_p, dict):
                for ek in extra_keys:
                    _validate_json_schema_node(
                        instance[ek],
                        add_p,
                        _join_json_path(path, ek),
                        errors,
                        depth + 1,
                    )

    # 7. Boolean combinators (allOf, anyOf, oneOf, not)
    if "allOf" in schema:
        if not isinstance(schema["allOf"], list):
            raise ValueError(f"'allOf' at '{path}' must be a list")
        for sub in schema["allOf"]:
            _validate_json_schema_node(instance, sub, path, errors, depth + 1)

    if "anyOf" in schema:
        if not isinstance(schema["anyOf"], list):
            raise ValueError(f"'anyOf' at '{path}' must be a list")
        matched = False
        for sub in schema["anyOf"]:
            sub_errs: list[dict[str, Any]] = []
            _validate_json_schema_node(instance, sub, path, sub_errs, depth + 1)
            if not sub_errs:
                matched = True
                break
        if not matched:
            _add_err(path, "anyOf", f"Value at '{path}' did not match any schema in 'anyOf'", actual=_summarize_actual(instance))

    if "oneOf" in schema:
        if not isinstance(schema["oneOf"], list):
            raise ValueError(f"'oneOf' at '{path}' must be a list")
        match_count = 0
        for sub in schema["oneOf"]:
            sub_errs = []
            _validate_json_schema_node(instance, sub, path, sub_errs, depth + 1)
            if not sub_errs:
                match_count += 1
        if match_count != 1:
            _add_err(path, "oneOf", f"Value at '{path}' matched {match_count} schemas in 'oneOf' (expected exactly 1)", expected=1, actual=match_count)

    if "not" in schema:
        sub_errs = []
        _validate_json_schema_node(instance, schema["not"], path, sub_errs, depth + 1)
        if not sub_errs:
            _add_err(path, "not", f"Value at '{path}' unexpectedly matched disallowed 'not' schema", actual=_summarize_actual(instance))


def solve_schema_and_format_validate(params: dict[str, Any]) -> dict[str, Any]:
    """Parse/convert JSON/CSV/TOML/INI/Markdown tables and validate against JSON Schema subset."""
    input_format = params.get("input_format")
    output_format = params.get("output_format")
    infer_types = _as_strict_bool(params.get("infer_types", False), "infer_types")
    delimiter = str(params.get("delimiter", ","))
    if len(delimiter) != 1:
        return {"ok": False, "error": "CSV 'delimiter' must be a single character"}

    parse_meta: dict[str, Any] = {}
    has_text = "text" in params or "content" in params
    has_data = "data" in params

    if has_text:
        text = params.get("text", params.get("content"))
        if not isinstance(text, str):
            return {"ok": False, "error": "'text'/'content' must be a string"}
        if not input_format:
            return {"ok": False, "error": "'input_format' is required when passing 'text'/'content'"}
        parsed_obj, parse_meta = _parse_format(text, str(input_format), infer_types=infer_types, delimiter=delimiter)
    elif has_data:
        raw_data = params["data"]
        if isinstance(raw_data, str) and input_format and str(input_format).strip().lower() != "object":
            parsed_obj, parse_meta = _parse_format(raw_data, str(input_format), infer_types=infer_types, delimiter=delimiter)
        else:
            _check_depth(raw_data)
            parsed_obj = raw_data
            parse_meta = {"format": "object"}
    else:
        return {"ok": False, "error": "Provide either 'text' (+ 'input_format') or 'data'"}

    out: dict[str, Any] = {
        "ok": True,
        "parsed": _to_json_safe(parsed_obj),
        "parse_meta": parse_meta,
    }

    if "schema" in params and params["schema"] is not None:
        schema = params["schema"]
        if not isinstance(schema, (dict, bool)):
            return {"ok": False, "error": "'schema' must be a JSON Schema object or boolean"}
        errors: list[dict[str, Any]] = []
        _validate_json_schema_node(parsed_obj, schema, "$", errors, 0)
        out["valid"] = len(errors) == 0
        out["error_count"] = len(errors)
        out["errors_truncated"] = len(errors) >= MAX_VALIDATION_ERRORS
        out["errors"] = errors

    if output_format is not None and str(output_format).strip():
        converted = _serialize_format(parsed_obj, str(output_format), delimiter=delimiter)
        out["output_format"] = str(output_format).strip().lower()
        out["converted"] = converted

    return out


# ===========================================================================
# MODE 4: Finite-State Machine & Directed Graph Protocol Verifier
# ===========================================================================
_MERMAID_NODE_ID_RE = re.compile(r"^([A-Za-z0-9_.\-*]+)(?:\s*[\[\(\{].*[\]\)\}])?$")
_MERMAID_STATE_DECL_RE = re.compile(
    r'^\s*state\s+(?:"[^"]*"\s+as\s+)?([A-Za-z0-9_.\-]+)\s*$',
    re.IGNORECASE,
)
_MERMAID_STATE_EDGE_RE = re.compile(
    r"^\s*(\[\*\]|[A-Za-z0-9_.\-]+)\s*-->\s*(\[\*\]|[A-Za-z0-9_.\-]+)(?:\s*:\s*(.+?))?\s*$"
)
_MERMAID_FLOW_TOKEN_RE = re.compile(
    r'([A-Za-z0-9_.\-]+)(?:\s*(?:\[\[.*?\]\]|\[.*?\]|\(\(.*?\)\)|\(\[.*?\]\)|\(.*?\)|\{\{.*?\}\}|\{.*?\}))?'
)
_MERMAID_FLOW_ARROW_RE = re.compile(
    r"\s*(?:--\s+([^->=]+?)\s+-->|-->\s*\|([^|]+)\||-\.->\s*\|([^|]+)\||==>\s*\|([^|]+)\||-->|-\.->|==>)\s*"
)


def _clean_mermaid_node(tok: str) -> str:
    s = tok.strip()
    if s == "[*]":
        return "[*]"
    m = _MERMAID_NODE_ID_RE.match(s)
    if m:
        return m.group(1)
    # Strip trailing label brackets if complex
    for sep in ("[", "(", "{"):
        if sep in s:
            return s.split(sep, 1)[0].strip()
    return s


def _parse_mermaid_fsm(mermaid_text: str) -> tuple[set[str], str | None, set[str], list[tuple[str, str | None, str]]]:
    if len(mermaid_text) > MAX_TEXT_CHARS:
        raise ValueError(f"Mermaid specification exceeds {MAX_TEXT_CHARS} characters")
    states: set[str] = set()
    initial: str | None = None
    accepting: set[str] = set()
    transitions: list[tuple[str, str | None, str]] = []

    skip_prefixes = (
        "statediagram",
        "flowchart",
        "graph ",
        "direction ",
        "classdef ",
        "class ",
        "style ",
        "linkstyle ",
        "subgraph ",
        "end",
        "note ",
    )

    for raw_line in mermaid_text.splitlines():
        line = raw_line.split("%%", 1)[0].strip()
        if not line:
            continue
        low = line.lower()
        if any(low == p.strip() or low.startswith(p) for p in skip_prefixes):
            continue
        if line.endswith(";"):
            line = line[:-1].strip()
            if not line:
                continue

        # 1. stateDiagram edge: A --> B : label  or [*] --> A  or B --> [*]
        m_st = _MERMAID_STATE_EDGE_RE.match(line)
        if m_st:
            src, dst, lbl = m_st.group(1), m_st.group(2), m_st.group(3)
            ev = lbl.strip() if (lbl is not None and lbl.strip()) else None
            if src == "[*]" and dst != "[*]":
                initial = dst
                states.add(dst)
            elif dst == "[*]" and src != "[*]":
                accepting.add(src)
                states.add(src)
            elif src != "[*]" and dst != "[*]":
                states.add(src)
                states.add(dst)
                transitions.append((src, ev, dst))
            continue

        # 2. state declaration
        m_decl = _MERMAID_STATE_DECL_RE.match(line)
        if m_decl:
            states.add(m_decl.group(1))
            continue

        # 3. flowchart / graph chained edges: A[Idle] -->|go| B(Run) --> C
        if any(tok in line for tok in ("-->", "-.->", "==>")):
            pos = 0
            m_first = _MERMAID_FLOW_TOKEN_RE.match(line, pos)
            if m_first:
                cur_node = m_first.group(1)
                states.add(cur_node)
                pos = m_first.end()
                matched_any = False
                while pos < len(line):
                    m_arr = _MERMAID_FLOW_ARROW_RE.match(line, pos)
                    if not m_arr:
                        break
                    ev_raw = next((g for g in m_arr.groups() if g is not None), None)
                    ev = ev_raw.strip() if ev_raw else None
                    pos = m_arr.end()
                    m_next = _MERMAID_FLOW_TOKEN_RE.match(line, pos)
                    if not m_next:
                        break
                    nxt_node = m_next.group(1)
                    states.add(nxt_node)
                    transitions.append((cur_node, ev, nxt_node))
                    cur_node = nxt_node
                    pos = m_next.end()
                    matched_any = True
                if matched_any:
                    continue

        # 4. Standalone node declaration in flowchart (e.g. DEAD[Unreachable])
        m_solo = _MERMAID_FLOW_TOKEN_RE.fullmatch(line)
        if m_solo:
            states.add(m_solo.group(1))

    return states, initial, accepting, transitions


def _iterative_tarjan_scc(nodes: list[str], adj: dict[str, list[str]]) -> list[list[str]]:
    """Stack-safe iterative Tarjan SCC algorithm (no recursion limit issues)."""
    index_counter = 0
    indices: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    on_stack: set[str] = set()
    tarjan_stack: list[str] = []
    sccs: list[list[str]] = []

    for start in nodes:
        if start in indices:
            continue
        call_stack: list[tuple[str, int]] = [(start, 0)]
        indices[start] = lowlink[start] = index_counter
        index_counter += 1
        tarjan_stack.append(start)
        on_stack.add(start)

        while call_stack:
            v, ni = call_stack[-1]
            neighbors = adj[v]
            if ni < len(neighbors):
                call_stack[-1] = (v, ni + 1)
                w = neighbors[ni]
                if w not in indices:
                    indices[w] = lowlink[w] = index_counter
                    index_counter += 1
                    tarjan_stack.append(w)
                    on_stack.add(w)
                    call_stack.append((w, 0))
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

    sccs.sort()
    return sccs


def _find_witness_cycles(
    nodes: list[str],
    adj: dict[str, list[str]],
    sccs: list[list[str]],
    max_cycles: int = MAX_CYCLES_REPORTED,
) -> list[list[str]]:
    """Deterministically find concrete witness cycles (self-loops + BFS shortest cycles inside non-trivial SCCs)."""
    cycles: list[list[str]] = []
    seen_canonical: set[tuple[str, ...]] = set()

    def _record_cycle(path: list[str]) -> None:
        if len(cycles) >= max_cycles or len(path) < 2:
            return
        body = path[:-1]
        min_idx = min(range(len(body)), key=lambda i: body[i])
        canon = tuple(body[min_idx:] + body[:min_idx])
        if canon not in seen_canonical:
            seen_canonical.add(canon)
            cycles.append(list(canon) + [canon[0]])

    # Self-loops first
    for u in nodes:
        if u in adj[u]:
            _record_cycle([u, u])
            if len(cycles) >= max_cycles:
                return cycles

    # Shortest cycle from each node within each multi-node SCC via BFS
    for comp in sccs:
        if len(comp) < 2:
            continue
        comp_set = set(comp)
        for src in comp:
            if len(cycles) >= max_cycles:
                return cycles
            parent: dict[str, str] = {}
            q: deque[str] = deque()
            found = False
            for nxt in adj[src]:
                if nxt == src or nxt not in comp_set:
                    continue
                if nxt not in parent:
                    parent[nxt] = src
                    q.append(nxt)
            while q and not found:
                u = q.popleft()
                for v in adj[u]:
                    if v not in comp_set:
                        continue
                    if v == src:
                        # Reconstruct src -> ... -> u -> src
                        rev = [src, u]
                        cur = u
                        while cur != src:
                            cur = parent[cur]
                            rev.append(cur)
                        rev.reverse()
                        _record_cycle(rev)
                        found = True
                        break
                    if v not in parent:
                        parent[v] = u
                        q.append(v)
    return cycles


def _kahn_topological_sort(nodes: list[str], adj: dict[str, list[str]]) -> list[str] | None:
    indeg = {u: 0 for u in nodes}
    for u in nodes:
        for v in adj[u]:
            indeg[v] += 1
    # Lexicographically deterministic Kahn ordering using sorted frontier
    ready = sorted(u for u in nodes if indeg[u] == 0)
    order: list[str] = []
    while ready:
        u = ready.pop(0)
        order.append(u)
        inserted = False
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                ready.append(v)
                inserted = True
        if inserted:
            ready.sort()
    return order if len(order) == len(nodes) else None


def solve_fsm_and_graph_verify(params: dict[str, Any]) -> dict[str, Any]:
    """Verify FSM / Mermaid / directed graph structural properties and simulate event traces."""
    states_set: set[str] = set()
    declared_states: set[str] = set()
    initial: str | None = None
    accepting_set: set[str] = set()
    transitions: list[tuple[str, str | None, str]] = []

    # 1. Optional Mermaid input
    if "mermaid" in params and params["mermaid"] is not None:
        if not isinstance(params["mermaid"], str):
            return {"ok": False, "error": "'mermaid' must be a string"}
        m_states, m_init, m_acc, m_trans = _parse_mermaid_fsm(params["mermaid"])
        states_set.update(m_states)
        declared_states.update(m_states)
        if m_init is not None:
            initial = m_init
        accepting_set.update(m_acc)
        transitions.extend(m_trans)

    # 2. Explicit states / nodes
    raw_states = params.get("states", params.get("nodes"))
    if raw_states is not None:
        if not isinstance(raw_states, list):
            return {"ok": False, "error": "'states'/'nodes' must be a list"}
        for s in raw_states:
            ss = str(s).strip()
            if not ss:
                return {"ok": False, "error": "State names must be non-empty strings"}
            states_set.add(ss)
            declared_states.add(ss)

    if params.get("initial") is not None:
        initial = str(params["initial"]).strip()
        if not initial:
            return {"ok": False, "error": "'initial' state must be non-empty"}
        states_set.add(initial)
    elif params.get("start") is not None:
        initial = str(params["start"]).strip()
        if initial:
            states_set.add(initial)

    raw_acc = params.get("accepting", params.get("final_states"))
    if raw_acc is not None:
        if not isinstance(raw_acc, list):
            return {"ok": False, "error": "'accepting' must be a list of state names"}
        for a in raw_acc:
            aa = str(a).strip()
            if aa:
                accepting_set.add(aa)
                states_set.add(aa)

    # 3. Explicit transitions (list of dicts/tuples OR nested dict {src: {event: dst_or_list}})
    raw_trans = params.get("transitions")
    if raw_trans is not None:
        if isinstance(raw_trans, dict):
            for src, ev_map in raw_trans.items():
                src_s = str(src).strip()
                states_set.add(src_s)
                if not isinstance(ev_map, dict):
                    return {"ok": False, "error": f"transitions['{src_s}'] must be a dict mapping event -> target"}
                for ev, dst_spec in ev_map.items():
                    ev_s = str(ev)
                    if isinstance(dst_spec, list):
                        for d in dst_spec:
                            ds = str(d).strip()
                            states_set.add(ds)
                            transitions.append((src_s, ev_s, ds))
                    else:
                        ds = str(dst_spec).strip()
                        states_set.add(ds)
                        transitions.append((src_s, ev_s, ds))
        elif isinstance(raw_trans, list):
            for idx, tr in enumerate(raw_trans):
                if isinstance(tr, dict):
                    src = tr.get("from", tr.get("src", tr.get("source")))
                    dst = tr.get("to", tr.get("dst", tr.get("target")))
                    ev = tr.get("event", tr.get("on", tr.get("input", tr.get("symbol", tr.get("label")))))
                    if src is None or dst is None:
                        return {"ok": False, "error": f"Transition {idx} requires 'from' and 'to'"}
                    src_s, dst_s = str(src).strip(), str(dst).strip()
                    ev_s = None if ev is None else str(ev)
                    states_set.add(src_s)
                    states_set.add(dst_s)
                    transitions.append((src_s, ev_s, dst_s))
                elif isinstance(tr, (list, tuple)):
                    if len(tr) == 2:
                        src_s, dst_s = str(tr[0]).strip(), str(tr[1]).strip()
                        ev_s = None
                    elif len(tr) >= 3:
                        src_s, ev_s, dst_s = str(tr[0]).strip(), str(tr[1]), str(tr[2]).strip()
                    else:
                        return {"ok": False, "error": f"Transition tuple {idx} must have 2 or 3 items"}
                    states_set.add(src_s)
                    states_set.add(dst_s)
                    transitions.append((src_s, ev_s, dst_s))
                else:
                    return {"ok": False, "error": f"Transition {idx} must be a dict or [from, event, to] list"}
        else:
            return {"ok": False, "error": "'transitions' must be a list or nested dict"}

    # 4. Explicit edge-list graph (`edges`: [[u, v]] or [[u, v, label]] or [{from, to, label}])
    raw_edges = params.get("edges")
    if raw_edges is not None:
        if not isinstance(raw_edges, list):
            return {"ok": False, "error": "'edges' must be a list"}
        for idx, edge in enumerate(raw_edges):
            if isinstance(edge, dict):
                u = edge.get("from", edge.get("src", edge.get("source")))
                v = edge.get("to", edge.get("dst", edge.get("target")))
                lbl = edge.get("event", edge.get("label"))
                if u is None or v is None:
                    return {"ok": False, "error": f"Edge {idx} requires 'from' and 'to'"}
                u_s, v_s = str(u).strip(), str(v).strip()
                ev_s = None if lbl is None else str(lbl)
            elif isinstance(edge, (list, tuple)) and len(edge) >= 2:
                u_s, v_s = str(edge[0]).strip(), str(edge[1]).strip()
                ev_s = str(edge[2]) if len(edge) >= 3 and edge[2] is not None else None
            else:
                return {"ok": False, "error": f"Edge {idx} must be [u, v], [u, v, label], or dict"}
            states_set.add(u_s)
            states_set.add(v_s)
            transitions.append((u_s, ev_s, v_s))

    if not states_set:
        return {"ok": False, "error": "No states or edges provided in FSM/graph specification"}
    if len(states_set) > MAX_FSM_STATES:
        return {"ok": False, "error": f"State count {len(states_set)} exceeds maximum {MAX_FSM_STATES}"}
    if len(transitions) > MAX_FSM_TRANSITIONS:
        return {"ok": False, "error": f"Transition count {len(transitions)} exceeds maximum {MAX_FSM_TRANSITIONS}"}

    undeclared_referenced = sorted(states_set - declared_states) if declared_states else []
    nodes = sorted(states_set)

    # Build adjacency & transition tables
    adj_sets: dict[str, set[str]] = {u: set() for u in nodes}
    rev_sets: dict[str, set[str]] = {u: set() for u in nodes}
    trans_table: dict[tuple[str, str], list[str]] = defaultdict(list)
    trans_counts: dict[tuple[str, str | None, str], int] = defaultdict(int)
    epsilon_transitions: list[dict[str, str]] = []
    alphabet: set[str] = set()

    for src, ev, dst in transitions:
        adj_sets[src].add(dst)
        rev_sets[dst].add(src)
        trans_counts[(src, ev, dst)] += 1
        if ev is not None:
            if ev in ("", "ε", "epsilon"):
                epsilon_transitions.append({"from": src, "event": ev, "to": dst})
            else:
                alphabet.add(ev)
                trans_table[(src, ev)].append(dst)

    adj: dict[str, list[str]] = {u: sorted(adj_sets[u]) for u in nodes}
    rev_adj: dict[str, list[str]] = {u: sorted(rev_sets[u]) for u in nodes}

    # Structural Property 1: Reachability & Unreachable (dead) states
    reachable_states: list[str] | None = None
    unreachable_states: list[str] | None = None
    if initial is not None:
        visited: set[str] = {initial}
        q: deque[str] = deque([initial])
        while q:
            u = q.popleft()
            for v in adj[u]:
                if v not in visited:
                    visited.add(v)
                    q.append(v)
        reachable_states = sorted(visited)
        unreachable_states = sorted(states_set - visited)

    # Structural Property 2: Sink / Trap states & Co-reachability to accepting
    strict_zero_out_states = sorted(u for u in nodes if len(adj[u]) == 0)
    sink_states = sorted(u for u in nodes if all(v == u for v in adj[u]))
    non_accepting_sink_states = sorted(u for u in sink_states if u not in accepting_set)

    cannot_reach_accepting: list[str] | None = None
    if accepting_set:
        co_reach: set[str] = set(accepting_set)
        rq: deque[str] = deque(sorted(accepting_set))
        while rq:
            u = rq.popleft()
            for prev in rev_adj[u]:
                if prev not in co_reach:
                    co_reach.add(prev)
                    rq.append(prev)
        cannot_reach_accepting = sorted(states_set - co_reach)

    # Structural Property 3: Nondeterminism & Duplicate transitions
    nondeterministic_conflicts: list[dict[str, Any]] = []
    for (src, ev), targets in sorted(trans_table.items()):
        distinct = sorted(set(targets))
        if len(distinct) > 1:
            nondeterministic_conflicts.append({
                "state": src,
                "event": ev,
                "targets": distinct,
            })

    duplicate_transitions = [
        {"from": src, "event": ev, "to": dst, "count": cnt}
        for (src, ev, dst), cnt in sorted(trans_counts.items(), key=lambda kv: (kv[0][0], kv[0][1] or "", kv[0][2]))
        if cnt > 1
    ]
    is_deterministic = len(nondeterministic_conflicts) == 0 and len(epsilon_transitions) == 0

    # Structural Property 4: SCCs, Cycles, DAG & Topological order
    sccs = _iterative_tarjan_scc(nodes, adj)
    self_loop_states = sorted(u for u in nodes if u in adj_sets[u])
    non_trivial_sccs = [c for c in sccs if len(c) > 1 or (len(c) == 1 and c[0] in adj_sets[c[0]])]
    has_cycles = len(non_trivial_sccs) > 0
    is_dag = not has_cycles
    cycles = _find_witness_cycles(nodes, adj, sccs) if has_cycles else []
    topo_order = _kahn_topological_sort(nodes, adj) if is_dag else None

    result: dict[str, Any] = {
        "ok": True,
        "state_count": len(nodes),
        "transition_count": len(transitions),
        "states": nodes,
        "initial": initial,
        "accepting": sorted(accepting_set),
        "alphabet": sorted(alphabet),
        "undeclared_states_referenced": undeclared_referenced,
        "structural": {
            "reachable_states": reachable_states,
            "unreachable_states": unreachable_states,
            "has_unreachable_states": bool(unreachable_states) if unreachable_states is not None else None,
            "zero_outdegree_states": strict_zero_out_states,
            "sink_states": sink_states,
            "non_accepting_sink_states": non_accepting_sink_states,
            "trap_states": non_accepting_sink_states,
            "cannot_reach_accepting": cannot_reach_accepting,
            "is_deterministic": is_deterministic,
            "nondeterministic_conflicts": nondeterministic_conflicts,
            "epsilon_transitions": epsilon_transitions,
            "duplicate_transitions": duplicate_transitions,
            "has_cycles": has_cycles,
            "is_dag": is_dag,
            "self_loop_states": self_loop_states,
            "cycles": cycles,
            "strongly_connected_components": sccs,
            "non_trivial_sccs": non_trivial_sccs,
            "topological_order": topo_order,
        },
    }

    # 5. Optional exact input event sequence simulation
    events_raw = params.get("events", params.get("input_sequence"))
    if events_raw is not None:
        if not isinstance(events_raw, list):
            return {"ok": False, "error": "'events'/'input_sequence' must be a list of event names"}
        if len(events_raw) > MAX_FSM_EVENTS:
            return {"ok": False, "error": f"Event sequence length {len(events_raw)} exceeds maximum {MAX_FSM_EVENTS}"}
        if initial is None:
            return {"ok": False, "error": "Event simulation requires an 'initial' state"}
        on_invalid = str(params.get("on_invalid", "ignore")).strip().lower()
        if on_invalid not in ("ignore", "halt"):
            return {"ok": False, "error": "'on_invalid' must be 'ignore' or 'halt'"}

        # Precompute allowed events per state for informative invalid-event diagnostics
        allowed_by_state: dict[str, list[str]] = defaultdict(list)
        for (src, ev) in sorted(trans_table.keys()):
            allowed_by_state[src].append(ev)

        cur_state = initial
        trace: list[dict[str, Any]] = []
        invalid_events: list[dict[str, Any]] = []
        states_visited: list[str] = [initial]
        halted = False
        valid_count = 0

        # Parallel NFA powerset state set when nondeterministic
        nfa_states: set[str] = {initial}

        for step_idx, raw_ev in enumerate(events_raw, start=1):
            ev = str(raw_ev)
            # NFA update
            next_nfa: set[str] = set()
            for ns in nfa_states:
                targets_ns = trans_table.get((ns, ev))
                if targets_ns:
                    next_nfa.update(targets_ns)
                elif on_invalid == "ignore":
                    next_nfa.add(ns)
            nfa_states = next_nfa

            targets = trans_table.get((cur_state, ev))
            if not targets:
                inv_entry = {
                    "step": step_idx,
                    "state": cur_state,
                    "event": ev,
                    "allowed_events": allowed_by_state.get(cur_state, []),
                }
                invalid_events.append(inv_entry)
                if on_invalid == "halt":
                    trace.append({
                        "step": step_idx,
                        "from_state": cur_state,
                        "event": ev,
                        "to_state": cur_state,
                        "status": "halted_invalid",
                        "valid": False,
                    })
                    halted = True
                    break
                trace.append({
                    "step": step_idx,
                    "from_state": cur_state,
                    "event": ev,
                    "to_state": cur_state,
                    "status": "ignored_invalid",
                    "valid": False,
                })
                continue

            distinct_targets = []
            for t in targets:
                if t not in distinct_targets:
                    distinct_targets.append(t)
            nxt_state = distinct_targets[0]
            valid_count += 1
            step_rec: dict[str, Any] = {
                "step": step_idx,
                "from_state": cur_state,
                "event": ev,
                "to_state": nxt_state,
                "status": "transitioned_nondeterministic" if len(distinct_targets) > 1 else "transitioned",
                "valid": True,
            }
            if len(distinct_targets) > 1:
                step_rec["ambiguous_targets"] = sorted(distinct_targets)
            trace.append(step_rec)
            cur_state = nxt_state
            states_visited.append(cur_state)

        sim_out: dict[str, Any] = {
            "initial_state": initial,
            "final_state": cur_state,
            "accepted": cur_state in accepting_set,
            "has_accepting_states": bool(accepting_set),
            "on_invalid": on_invalid,
            "halted": halted,
            "steps_executed": len(trace),
            "valid_event_count": valid_count,
            "invalid_event_count": len(invalid_events),
            "invalid_events": invalid_events,
            "states_visited": states_visited,
            "trace": trace,
        }
        if not is_deterministic:
            sim_out["nfa_possible_final_states"] = sorted(nfa_states)
            sim_out["nfa_any_accepted"] = any(s in accepting_set for s in nfa_states)
        result["simulation"] = sim_out

    return result


# ===========================================================================
# Unified Dispatchers
# ===========================================================================
def tool_structured_doc_and_schema_oracle(mode: str, params: dict[str, Any]) -> dict[str, Any]:
    """Direct mode/params dispatcher matching tool_optimization_graph_oracle style."""
    try:
        if not isinstance(params, dict):
            return {"ok": False, "error": "params must be a dictionary"}
        m = str(mode or "").lower().strip()
        if m == "sql_sandbox_query":
            return _to_json_safe(solve_sql_sandbox_query(params))
        if m == "decimal_ledger_reconcile":
            return _to_json_safe(solve_decimal_ledger_reconcile(params))
        if m == "schema_and_format_validate":
            return _to_json_safe(solve_schema_and_format_validate(params))
        if m == "fsm_and_graph_verify":
            return _to_json_safe(solve_fsm_and_graph_verify(params))
        return {
            "ok": False,
            "error": (
                f"Unknown structured_doc_and_schema_oracle mode '{mode}'; expected one of: "
                "sql_sandbox_query, decimal_ledger_reconcile, schema_and_format_validate, "
                "fsm_and_graph_verify"
            ),
        }
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def run_structured_doc_and_schema_oracle(args: dict[str, Any] | str) -> dict[str, Any]:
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

        return tool_structured_doc_and_schema_oracle(mode, params)
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
