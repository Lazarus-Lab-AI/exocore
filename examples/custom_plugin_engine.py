"""Example ExoCore Drop-In Plugin Engine: SI & Engineering Unit Dimensional Converter.

Pure Python stdlib, deterministic, fail-closed, strict RFC-8259 JSON, zero base-weight mutation.

Usage:
    exocore list-engines --plugin-dir examples --tier plugin
    exocore dispatch --plugin-dir examples --engine unit_dimensional_converter \
        --action convert --params '{"value": 14.6959488, "from_unit": "psi", "to_unit": "kPa"}'
    exocore fuzz --plugin-dir examples --engines unit_dimensional_converter
    exocore serve --plugin-dir examples

Copyright (c) 2026 Lazarus Lab AI. MIT License.
"""
from __future__ import annotations

import math
from typing import Any, Mapping

_UNSET = object()
_MAX_DEPTH = 16
_MAX_NODES = 1024
_MAX_STR_LEN = 1024
_MAX_TERMS = 128

ENGINE_ID = "unit_dimensional_converter"
VALID_ACTIONS: tuple[str, ...] = ("convert", "check_homogeneity", "list_units")

# Exact linear scale factors to canonical SI base/derived unit per physical dimension.
_LINEAR_DIMENSIONS: dict[str, tuple[str, dict[str, float]]] = {
    "length": (
        "m",
        {
            "m": 1.0,
            "km": 1000.0,
            "cm": 0.01,
            "mm": 0.001,
            "um": 1e-6,
            "nm": 1e-9,
            "in": 0.0254,
            "ft": 0.3048,
            "yd": 0.9144,
            "mi": 1609.344,
            "nmi": 1852.0,
        },
    ),
    "mass": (
        "kg",
        {
            "kg": 1.0,
            "g": 0.001,
            "mg": 1e-6,
            "t": 1000.0,
            "lb": 0.45359237,
            "oz": 0.028349523125,
            "slug": 14.593902937206364,
        },
    ),
    "time": (
        "s",
        {
            "s": 1.0,
            "ms": 0.001,
            "us": 1e-6,
            "min": 60.0,
            "h": 3600.0,
            "hr": 3600.0,
            "day": 86400.0,
        },
    ),
    "force": (
        "N",
        {
            "N": 1.0,
            "kN": 1000.0,
            "MN": 1e6,
            "mN": 0.001,
            "lbf": 4.4482216152605,
            "kgf": 9.80665,
            "dyn": 1e-5,
        },
    ),
    "pressure": (
        "Pa",
        {
            "Pa": 1.0,
            "kPa": 1000.0,
            "MPa": 1e6,
            "GPa": 1e9,
            "bar": 1e5,
            "mbar": 100.0,
            "atm": 101325.0,
            "psi": 6894.757293168361,
            "ksi": 6894757.293168361,
            "torr": 101325.0 / 760.0,
            "mmHg": 133.322387415,
        },
    ),
    "energy": (
        "J",
        {
            "J": 1.0,
            "kJ": 1000.0,
            "MJ": 1e6,
            "GJ": 1e9,
            "Wh": 3600.0,
            "kWh": 3.6e6,
            "cal": 4.184,
            "kcal": 4184.0,
            "BTU": 1055.05585262,
            "eV": 1.602176634e-19,
            "ft_lbf": 1.3558179483314004,
        },
    ),
    "power": (
        "W",
        {
            "W": 1.0,
            "mW": 0.001,
            "kW": 1000.0,
            "MW": 1e6,
            "GW": 1e9,
            "hp": 745.6998715822702,
            "BTU_h": 1055.05585262 / 3600.0,
        },
    ),
}

_TEMPERATURE_ALIASES: dict[str, str] = {
    "K": "K",
    "k": "K",
    "C": "C",
    "degC": "C",
    "c": "C",
    "F": "F",
    "degF": "F",
    "f": "F",
    "R": "R",
    "degR": "R",
}

_UNIT_INDEX: dict[str, tuple[str, str, float]] = {}
_UNIT_LOWER_INDEX: dict[str, str] = {}
for _dim_name, (_si_unit, _factors) in _LINEAR_DIMENSIONS.items():
    for _u_sym, _scale in _factors.items():
        _UNIT_INDEX[_u_sym] = (_dim_name, _si_unit, _scale)
        _UNIT_LOWER_INDEX.setdefault(_u_sym.lower(), _u_sym)

EXOCORE_PLUGIN: dict[str, Any] = {
    "engine_id": ENGINE_ID,
    "tool_name": ENGINE_ID,
    "title": "SI & Engineering Unit Dimensional Converter",
    "description": (
        "Exact SI and engineering unit conversion and dimensional-homogeneity verification "
        "across length, mass, time, force, pressure, energy, power, and temperature."
    ),
    "action_key": "action",
    "default_action": "convert",
    "group": "custom",
    "requires_scipy": False,
    "signals": [
        ("explicit_plugin_id", 3.5, r"\bunit_dimensional_converter\b"),
        ("dimensional_homogeneity", 3.2, r"\bdimensional[- ]?homogeneit(?:y|ies)\b"),
        (
            "engineering_unit_convert",
            3.0,
            r"\b(?:convert\s+engineering\s+units?|si\s+unit\s+conversion|dimensional\s+unit\s+converter)\b",
        ),
    ],
    "canonical_probe": (
        "Use unit_dimensional_converter to check dimensional homogeneity and run an "
        "SI unit conversion from psi to MPa."
    ),
}

OPENAI_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": ENGINE_ID,
        "description": EXOCORE_PLUGIN["description"],
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["convert", "check_homogeneity", "list_units"],
                    "description": "Unit conversion or dimensional-homogeneity action.",
                },
                "params": {
                    "type": "object",
                    "description": "Parameters for convert, check_homogeneity, or list_units.",
                    "properties": {
                        "value": {"type": "number", "description": "Finite numeric value to convert."},
                        "from_unit": {"type": "string", "description": "Source unit symbol (e.g. 'psi', 'mm', 'C')."},
                        "to_unit": {"type": "string", "description": "Target unit symbol (e.g. 'MPa', 'in', 'K')."},
                        "dimension": {"type": "string", "description": "Optional dimension filter for list_units."},
                        "terms": {
                            "type": "array",
                            "description": "List of unit strings or {label, value, unit} objects for homogeneity check.",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "label": {"type": "string"},
                                    "value": {"type": "number"},
                                    "unit": {"type": "string"},
                                },
                            },
                        },
                    },
                },
            },
            "required": ["action"],
        },
    },
}


def _fail(message: str, **extra: Any) -> dict[str, Any]:
    out: dict[str, Any] = {
        "ok": False,
        "engine": ENGINE_ID,
        "error": message,
        "base_weight_mutation": 0.0,
    }
    out.update(extra)
    return out


def _validate_tree(obj: Any) -> str | None:
    nodes = 0
    stack: list[tuple[Any, int]] = [(obj, 0)]
    while stack:
        cur, depth = stack.pop()
        nodes += 1
        if nodes > _MAX_NODES:
            return f"Input exceeds maximum node budget ({_MAX_NODES})."
        if depth > _MAX_DEPTH:
            return f"Input exceeds maximum nesting depth ({_MAX_DEPTH})."
        if isinstance(cur, float):
            if not math.isfinite(cur):
                return f"Non-finite float value rejected: {cur!r}"
        elif isinstance(cur, str):
            if "\x00" in cur:
                return "NUL byte rejected."
            if len(cur) > _MAX_STR_LEN:
                return f"String exceeds maximum length ({_MAX_STR_LEN})."
        elif isinstance(cur, Mapping):
            for k, v in cur.items():
                if not isinstance(k, str):
                    return "Object keys must be strings."
                stack.append((v, depth + 1))
        elif isinstance(cur, (list, tuple)):
            for elem in cur:
                stack.append((elem, depth + 1))
    return None


def _resolve_unit(raw: Any) -> tuple[str, str, str, float | None] | None:
    """Resolve a unit symbol into `(canonical_unit, dimension, si_unit, linear_scale_or_none)`."""
    if not isinstance(raw, str):
        return None
    sym = raw.strip()
    if not sym or len(sym) > 32:
        return None
    if sym in _UNIT_INDEX:
        dim, si_u, scale = _UNIT_INDEX[sym]
        return sym, dim, si_u, scale
    if sym in _TEMPERATURE_ALIASES:
        return _TEMPERATURE_ALIASES[sym], "temperature", "K", None
    lower_match = _UNIT_LOWER_INDEX.get(sym.lower())
    if lower_match is not None and lower_match in _UNIT_INDEX:
        dim, si_u, scale = _UNIT_INDEX[lower_match]
        return lower_match, dim, si_u, scale
    return None


def _temp_to_kelvin(val: float, unit: str) -> float:
    if unit == "K":
        return val
    if unit == "C":
        return val + 273.15
    if unit == "F":
        return (val - 32.0) * (5.0 / 9.0) + 273.15
    if unit == "R":
        return val * (5.0 / 9.0)
    raise ValueError(f"Unsupported temperature unit: {unit!r}")


def _kelvin_to_temp(kelvin: float, unit: str) -> float:
    if unit == "K":
        return kelvin
    if unit == "C":
        return kelvin - 273.15
    if unit == "F":
        return (kelvin - 273.15) * (9.0 / 5.0) + 32.0
    if unit == "R":
        return kelvin * (9.0 / 5.0)
    raise ValueError(f"Unsupported temperature unit: {unit!r}")


def _handle_convert(params: Mapping[str, Any]) -> dict[str, Any]:
    raw_val = params.get("value")
    if isinstance(raw_val, bool) or not isinstance(raw_val, (int, float)):
        return _fail("Parameter 'value' must be a finite number.")
    val = float(raw_val)
    if not math.isfinite(val):
        return _fail("Parameter 'value' must be finite.")

    src = _resolve_unit(params.get("from_unit"))
    if src is None:
        return _fail(f"Unknown or invalid 'from_unit': {params.get('from_unit')!r}.")
    dst = _resolve_unit(params.get("to_unit"))
    if dst is None:
        return _fail(f"Unknown or invalid 'to_unit': {params.get('to_unit')!r}.")

    src_u, src_dim, si_unit, src_scale = src
    dst_u, dst_dim, _, dst_scale = dst
    if src_dim != dst_dim:
        return _fail(
            f"Dimensional mismatch: cannot convert {src_u!r} ({src_dim}) to {dst_u!r} ({dst_dim}).",
            dimensional_match=False,
            from_dimension=src_dim,
            to_dimension=dst_dim,
        )

    if src_dim == "temperature":
        si_val = _temp_to_kelvin(val, src_u)
        if not math.isfinite(si_val):
            return _fail("Numeric overflow during temperature conversion.")
        if si_val < -1e-9:
            return _fail(f"Physical error: temperature {val} {src_u} is below absolute zero ({si_val:.4f} K).")
        out_val = _kelvin_to_temp(max(0.0, si_val), dst_u)
        if not math.isfinite(out_val):
            return _fail("Numeric overflow during temperature conversion.")
        return {
            "ok": True,
            "engine": ENGINE_ID,
            "action": "convert",
            "dimension": "temperature",
            "dimensional_match": True,
            "input_value": val,
            "from_unit": src_u,
            "to_unit": dst_u,
            "converted_value": out_val,
            "si_value": max(0.0, si_val),
            "si_unit": "K",
            "conversion_type": "affine",
            "base_weight_mutation": 0.0,
        }

    assert src_scale is not None and dst_scale is not None
    si_val = val * src_scale
    factor = src_scale / dst_scale
    out_val = si_val / dst_scale
    if not (math.isfinite(si_val) and math.isfinite(factor) and math.isfinite(out_val)):
        return _fail("Numeric overflow during unit conversion.")

    return {
        "ok": True,
        "engine": ENGINE_ID,
        "action": "convert",
        "dimension": src_dim,
        "dimensional_match": True,
        "input_value": val,
        "from_unit": src_u,
        "to_unit": dst_u,
        "converted_value": out_val,
        "si_value": si_val,
        "si_unit": si_unit,
        "conversion_factor": factor,
        "conversion_type": "linear",
        "base_weight_mutation": 0.0,
    }


def _handle_check_homogeneity(params: Mapping[str, Any]) -> dict[str, Any]:
    raw_terms = params.get("terms")
    if not isinstance(raw_terms, list) or not raw_terms:
        return _fail("Parameter 'terms' must be a non-empty list of unit terms.")
    if len(raw_terms) > _MAX_TERMS:
        return _fail(f"Parameter 'terms' exceeds maximum length ({_MAX_TERMS}).")

    parsed_terms: list[dict[str, Any]] = []
    dims_seen: list[str] = []
    si_values: list[float] = []
    all_have_values = True

    for idx, item in enumerate(raw_terms):
        if isinstance(item, str):
            unit_raw: Any = item
            label = f"term_{idx}"
            val_raw: Any = None
        elif isinstance(item, Mapping):
            unit_raw = item.get("unit")
            label = str(item.get("label", f"term_{idx}"))[:64]
            val_raw = item.get("value")
        else:
            return _fail(f"Term #{idx} must be a unit string or object with 'unit'.")

        resolved = _resolve_unit(unit_raw)
        if resolved is None:
            return _fail(f"Term #{idx} has unknown unit {unit_raw!r}.")
        canon_u, dim, si_unit, scale = resolved
        dims_seen.append(dim)

        entry: dict[str, Any] = {"label": label, "unit": canon_u, "dimension": dim, "si_unit": si_unit}
        if val_raw is None:
            all_have_values = False
        else:
            if isinstance(val_raw, bool) or not isinstance(val_raw, (int, float)):
                return _fail(f"Term #{idx} 'value' must be a finite number.")
            fval = float(val_raw)
            if not math.isfinite(fval):
                return _fail(f"Term #{idx} 'value' must be finite.")
            if dim == "temperature":
                si_v = _temp_to_kelvin(fval, canon_u)
                if not math.isfinite(si_v) or si_v < -1e-9:
                    return _fail(f"Term #{idx} temperature is invalid or below absolute zero.")
                si_v = max(0.0, si_v)
            else:
                assert scale is not None
                si_v = fval * scale
                if not math.isfinite(si_v):
                    return _fail(f"Term #{idx} numeric overflow when normalizing to SI.")
            entry["value"] = fval
            entry["si_value"] = si_v
            si_values.append(si_v)
        parsed_terms.append(entry)

    unique_dims = sorted(set(dims_seen))
    homogeneous = len(unique_dims) == 1
    result: dict[str, Any] = {
        "ok": True,
        "engine": ENGINE_ID,
        "action": "check_homogeneity",
        "homogeneous": homogeneous,
        "dimensions_found": unique_dims,
        "term_count": len(parsed_terms),
        "terms": parsed_terms,
        "base_weight_mutation": 0.0,
    }
    if homogeneous and all_have_values and si_values and unique_dims[0] != "temperature":
        si_sum = float(math.fsum(si_values))
        if not math.isfinite(si_sum):
            return _fail("Numeric overflow computing SI sum.")
        result["si_sum"] = si_sum
        result["si_unit"] = parsed_terms[0]["si_unit"]
    return result


def _handle_list_units(params: Mapping[str, Any]) -> dict[str, Any]:
    dim_filter = params.get("dimension")
    catalog: dict[str, dict[str, Any]] = {
        dim: {"si_unit": si_u, "units": sorted(factors.keys())}
        for dim, (si_u, factors) in _LINEAR_DIMENSIONS.items()
    }
    catalog["temperature"] = {"si_unit": "K", "units": ["K", "C", "degC", "F", "degF", "R", "degR"]}

    if dim_filter is not None and str(dim_filter).strip():
        if not isinstance(dim_filter, str):
            return _fail("Parameter 'dimension' must be a string.")
        key = dim_filter.strip().lower()
        if key not in catalog:
            return _fail(f"Unknown dimension {dim_filter!r}. Supported: {sorted(catalog.keys())}.")
        catalog = {key: catalog[key]}

    return {
        "ok": True,
        "engine": ENGINE_ID,
        "action": "list_units",
        "dimension_count": len(catalog),
        "dimensions": catalog,
        "base_weight_mutation": 0.0,
    }


def dispatch(action: Any = _UNSET, params: Any = _UNSET) -> dict[str, Any]:
    """Fail-closed deterministic plugin dispatcher."""
    if action is _UNSET:
        return _fail("Missing required 'action' field.")

    if params is _UNSET and isinstance(action, Mapping):
        if "action" not in action:
            return _fail("Missing required 'action' field.")
        raw_action = action.get("action")
        raw_params = action.get("params", _UNSET)
        if raw_params is _UNSET:
            norm_params: dict[str, Any] = {k: v for k, v in action.items() if k != "action"}
        elif isinstance(raw_params, Mapping):
            norm_params = dict(raw_params)
        else:
            return _fail("Field 'params' must be a JSON object.")
        return dispatch(raw_action, norm_params)

    if not isinstance(action, str) or not action.strip():
        return _fail("Field 'action' must be a non-empty string.")
    act = action.strip()
    if act not in VALID_ACTIONS:
        return _fail(f"Unknown action {act!r}. Valid actions: {list(VALID_ACTIONS)}.")

    if params is _UNSET:
        pdict: dict[str, Any] = {}
    elif isinstance(params, Mapping):
        pdict = dict(params)
    else:
        return _fail("Field 'params' must be a JSON object.")

    tree_err = _validate_tree(pdict)
    if tree_err is not None:
        return _fail(tree_err)

    if act == "convert":
        return _handle_convert(pdict)
    if act == "check_homogeneity":
        return _handle_check_homogeneity(pdict)
    return _handle_list_units(pdict)
