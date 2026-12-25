"""Reverse Engineer Anything from authorized JSON observations.

Treat values as inert data. The author brief describes observed relationships.
Only the evaluator needs the original observations and the expected outputs.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Iterator
import hashlib
import json
import math
from typing import Any

_REQUIRED = {"id", "input", "output"}
_STATE = ("from_state", "event", "to_state")
_TYPES = {dict: "object", list: "array", str: "string", int: "integer",
          float: "number", bool: "boolean", type(None): "null"}
_MAX_CASES = 256
_MAX_BYTES = 262144
_EXCLUDED_KEYS = {
    "sourcecode", "candidatecode", "referencecode", "implementation", "bytecode",
    "disassembly", "password", "accesstoken", "apikey", "authorization", "privatekey",
}


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False, ensure_ascii=False)


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


def _check_json(value: Any) -> None:
    """Bound cost before encoding, including shared or cyclic Python inputs."""
    stack = [(value, 0)]
    remaining = 9000
    chars = _MAX_BYTES
    while stack:
        item, depth = stack.pop()
        remaining -= 1
        if remaining < 0 or depth > 16:
            raise ValueError("Trace data exceeds the size or depth limit")
        kind = type(item)
        if kind not in _TYPES:
            raise ValueError("Expected JSON data")
        if kind in (dict, list):
            if len(item) > remaining:
                raise ValueError("Too many JSON entries")
            if kind is dict:
                for key, child in item.items():
                    if type(key) is not str or not key or len(key) > 128:
                        raise ValueError("Object keys must be 1 to 128 characters")
                    if key.casefold().replace("_", "").replace("-", "") in _EXCLUDED_KEYS:
                        raise ValueError("Remove implementation details and credentials from observations")
                    chars -= len(key)
                    stack.append((child, depth + 1))
            else:
                stack.extend((child, depth + 1) for child in item)
        elif kind is str:
            if len(item) > 131072:
                raise ValueError("String exceeds the trace length limit")
            chars -= len(item)
        elif kind is float and not math.isfinite(item):
            raise ValueError("Numbers must be finite")
        elif kind is int and abs(item) > (1 << 100):
            raise ValueError("Integer magnitude exceeds trace limit")
        if chars < 0:
            raise ValueError("Trace data is too large")
    if len(_canonical(value).encode("utf-8")) > _MAX_BYTES:
        raise ValueError("Trace data exceeds 256 KiB")


def _cases(rows: Any, *, reference: bool) -> list[dict[str, Any]]:
    if not isinstance(rows, list) or not 1 <= len(rows) <= _MAX_CASES:
        raise ValueError("Provide 1 to 256 trace objects")
    seen: set[str] = set()
    outcomes: dict[str, str] = {}
    for row in rows:
        if not isinstance(row, dict) or set(row) not in (_REQUIRED, _REQUIRED.union(_STATE)):
            raise ValueError("Each case needs id, input, output and optionally from_state, event and to_state together")
        for key in ("id", *_STATE):
            if key in row and (not isinstance(row[key], str) or not row[key].strip() or len(row[key]) > 128):
                raise ValueError(f"{key} must be a nonblank string of up to 128 characters")
        if row["id"] in seen:
            raise ValueError("Duplicate case id")
        seen.add(row["id"])
        if reference:
            context = _canonical([row.get("from_state"), row.get("event"), row["input"]])
            outcome = _canonical([row.get("to_state"), row["output"]])
            if outcomes.setdefault(context, outcome) != outcome:
                raise ValueError("Conflicting reference outcomes for the same state, event and input")
    return sorted(rows, key=lambda row: row["id"])


def _profile(values: list[Any]) -> dict[str, Any]:
    fields: dict[str, list[Any]] = {}
    for value in values:
        if isinstance(value, dict):
            for key, item in value.items():
                fields.setdefault(key, []).append(item)
    if len(fields) > 128:
        raise ValueError("Use at most 128 distinct top-level fields per side")
    return {
        "types": sorted({_TYPES[type(value)] for value in values}),
        "fields": {
            key: {"present": len(items), "types": sorted({_TYPES[type(x)] for x in items}),
                  "distinct": len({_canonical(x) for x in items})}
            for key, items in sorted(fields.items())
        },
    }


def _observed_rule(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Describe a simple relation only if it fits every recorded example."""
    pairs = [(r["input"], r["output"]) for r in rows]
    if len({_canonical(x) for x, _ in pairs}) < 2:
        return None
    if all(_canonical(x) == _canonical(y) for x, y in pairs):
        return {"kind": "identity"}
    if len({_canonical(y) for _, y in pairs}) == 1:
        return {"kind": "constant_output"}
    if all(type(x) is bool and y is not x and type(y) is bool for x, y in pairs):
        return {"kind": "boolean_inversion"}
    if all(isinstance(x, (str, list, dict)) and type(y) is int and len(x) == y for x, y in pairs):
        return {"kind": "length"}
    if all(type(x) is int and type(y) is int for x, y in pairs):
        x0, y0 = pairs[0]
        x1, y1 = next((x, y) for x, y in pairs if x != x0)
        multiplier, remainder = divmod(y1 - y0, x1 - x0)
        offset = y0 - multiplier * x0
        if not remainder and all(multiplier * x + offset == y for x, y in pairs):
            return {"kind": "integer_affine", "multiplier": multiplier, "offset": offset}
    return None


def _specify(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Report field copies only when the field varied and every case agreed."""
    profiles = {side: _profile([r[side] for r in rows]) for side in ("input", "output")}

    def columns(side: str) -> dict[str, tuple[str, ...]]:
        return {k: tuple(_canonical(r[side][k]) for r in rows)
                for k, stats in profiles[side]["fields"].items()
                if stats["present"] == len(rows) and stats["distinct"] > 1}

    inputs, outputs = columns("input"), columns("output")
    transitions = Counter(tuple(r[k] for k in _STATE) for r in rows if "event" in r)
    copies = [{"input": src, "output": dst}
              for src, xs in inputs.items() for dst, ys in outputs.items() if xs == ys]
    return {
        **profiles,
        "observed_rule": _observed_rule(rows),
        "observed_copies": copies[:128],
        "copies_truncated": len(copies) > 128,
        "transitions": [{**dict(zip(_STATE, keys)), "observations": count}
                        for keys, count in sorted(transitions.items())],
    }


def _probes(value: Any) -> Iterator[Any]:
    """Vary one input at a time. No inferred answers for unseen cases."""
    if type(value) is bool:
        yield not value
    elif type(value) in (int, float):
        yield 0
        for neighbor in (value - 1, value + 1):
            if type(neighbor) is float or abs(neighbor) <= 1 << 100:
                yield neighbor
    elif isinstance(value, str):
        yield ""
        yield value[:1]
    elif isinstance(value, list):
        yield []
        yield value[:1]
    elif isinstance(value, dict):
        for key in sorted(value)[:8]:
            yield {k: v for k, v in value.items() if k != key}
            if not isinstance(value[key], dict):
                for variant in _probes(value[key]):
                    yield {**value, key: variant}


def _generate_tests(rows: list[dict[str, Any]]) -> dict[str, Any]:
    requests = [{k: v for k, v in r.items() if k not in ("output", "to_state")} for r in rows]
    expected = [{k: v for k, v in r.items() if k in ("id", "output", "to_state")} for r in rows]
    seen = {_canonical({k: v for k, v in req.items() if k != "id"}) for req in requests}
    probes = []
    budget = 32768
    for req in requests:
        context = {k: v for k, v in req.items() if k not in ("id", "input")}
        for value in _probes(req["input"]):
            probe = {**context, "input": value}
            key = _canonical(probe)
            size = len(key.encode("utf-8"))
            if key not in seen and size <= budget:
                seen.add(key)
                budget -= size
                probes.append(probe)
                if len(probes) == 16:
                    break
        if len(probes) == 16:
            break
    # Detach mutable test data from the caller's evidence and from sibling cases.
    return json.loads(_canonical({"requests": requests, "expected": expected, "unobserved_probes": probes}))


def _verify(reference: list[dict[str, Any]], candidate: list[dict[str, Any]]) -> dict[str, Any]:
    from .craft_anything_diff_forge_and_cadcraft_architecture_oracle import dispatch as compare

    # Compare typed JSON outputs exactly, including integers outside float precision.
    # Use digests so even a mismatch cannot expose the reference answer in a diff.
    def encoded(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [{**row, "output": _digest(row["output"])} for row in rows]

    report = compare("behavioral_spec_differential_verifier", {
        "reference_traces": encoded(reference), "candidate_traces": encoded(candidate),
    })
    if not report.get("ok") or not report.get("certificate_verified"):
        raise ValueError(report.get("error") or "Trace comparison could not be verified")
    result = report["result"]
    failures = []
    for record in result["failing_counterexamples"]:
        differences = ["output_mismatch" if d["diff_kind"] == "string_mismatch" else d["diff_kind"]
                       for d in record["diffs"]]
        failures.append({"id": record["id"], "reason": record["reason"], "differences": differences})
    return {
        "behavioral_pass": result["behavioral_pass"],
        "matched_cases": result["matched_cases"],
        "missing_case_ids": result["missing_case_ids"],
        "extra_case_ids": result["extra_case_ids"],
        "failures": failures,
        "failures_truncated": len(reference) - result["matched_cases"] > len(failures),
        "candidate_sha256": _digest(candidate),
    }


def run_self_cert() -> dict[str, Any]:
    rows = [{"id": "a", "input": 1, "output": 2}, {"id": "b", "input": 2, "output": 3}]
    tests = _generate_tests(rows)
    checks = {
        "withheld_answers": all("output" not in r for r in tests["requests"]),
        "observed_types": _specify(rows)["input"]["types"] == ["integer"],
        "reordered_matches": _verify(rows, rows[::-1])["behavioral_pass"],
        "changed_input_rejected": not _verify(rows, [dict(rows[0], input=0), rows[1]])["behavioral_pass"],
        "missing_case_rejected": not _verify(rows, rows[:1])["behavioral_pass"],
        "typed_output_checked": not _verify(rows, [dict(rows[0], output=2.0), rows[1]])["behavioral_pass"],
    }
    return {"checks": checks, "all_passed": all(checks.values())}


_ACTIONS = ("specify", "generate_tests", "verify", "self_cert")
_TRACE_SCHEMA = {
    "type": "array", "minItems": 1, "maxItems": _MAX_CASES,
    "items": {
        "type": "object", "required": ["id", "input", "output"], "additionalProperties": False,
        "properties": {
            "id": {"type": "string"}, "input": {}, "output": {},
            **{k: {"type": "string"} for k in _STATE},
        },
    },
}
OPENAI_TOOL_SCHEMA = {
    "type": "function",
    "function": {
        "name": "rea_behavior",
        "description": (
            "Analyze authorized, sanitized JSON traces. specify describes observations. "
            "generate_tests separates replay inputs and answers. verify also needs candidate_traces. "
            "Include all three state fields together or omit them. Check result.behavioral_pass."
        ),
        "parameters": {
            "type": "object", "required": ["action", "params"], "additionalProperties": False,
            "properties": {
                "action": {"type": "string", "enum": list(_ACTIONS)},
                "params": {"type": "object", "additionalProperties": False, "properties": {
                    "reference_traces": _TRACE_SCHEMA, "candidate_traces": _TRACE_SCHEMA,
                }},
            },
        },
    },
}


def _analyze(action: str, params: dict[str, Any]) -> dict[str, Any]:
    if action not in _ACTIONS:
        raise ValueError("Use specify, generate_tests, verify or self_cert")
    if action == "self_cert":
        if params:
            raise ValueError("self_cert takes no parameters")
        return run_self_cert()
    required = {"reference_traces", "candidate_traces"} if action == "verify" else {"reference_traces"}
    if set(params) != required:
        raise ValueError(f"{action} needs exactly {', '.join(sorted(required))}")
    # Reserve the same capacity for each side, including when replaying a full set.
    for traces in params.values():
        _check_json(traces)
    rows = _cases(params["reference_traces"], reference=True)
    if action == "verify":
        data = _verify(rows, _cases(params["candidate_traces"], reference=False))
    elif action == "generate_tests":
        data = _generate_tests(rows)
    else:
        data = _specify(rows)
    return {"scope": "observed_cases_only", "case_count": len(rows),
            "reference_sha256": _digest(rows), **data}


def dispatch(payload: Any = None, extra_payload: Any = None) -> dict[str, Any]:
    """Accept a single payload or separate action and parameters."""
    try:
        if isinstance(payload, dict) and extra_payload is None:
            action = payload.get("action", "self_cert")
            if "params" in payload:
                if set(payload) - {"action", "params"}:
                    raise ValueError("Do not mix flat arguments with params")
                params = payload["params"]
            else:
                params = {k: v for k, v in payload.items() if k != "action"}
        else:
            action = "self_cert" if payload is None else payload
            params = {} if extra_payload is None else extra_payload
        if not isinstance(params, dict) or not isinstance(action, str):
            raise ValueError("Expected an action string and JSON object")
        result = _analyze(action, params)
        return {"ok": result.get("all_passed", True), "action": action,
                "core_diff": 0.0, "hard_override_triggered": False,
                "base_weight_mutation": 0.0, "result": result, "result_sha256": _digest(result)}
    except (ValueError, TypeError, OverflowError, RecursionError) as error:
        return {"ok": False, "error": str(error)}
