"""ExoCore Wave-107 Pack 7: Google A2UI Compiler + Research-Visuals 2x HTML/SVG Charts & Cutaways + Anti-Slop Design Linter.

Clean-room pure Python 3.13+ stdlib + NumPy deterministic engine implementing:
  1. `compile_a2ui_surface`: Compiles declarative A2UI component trees (metric_card,
     comparison_table, itinerary_card, interactive_chart, booking_form, callout, tabs)
     into both a validated canonical A2UI JSON schema and a 100% self-contained, zero-CDN,
     XSS-escaped offline interactive HTML widget with fail-closed injection rejection.
  2. `render_research_visuals_svg`: Renders publication-grade 2x standalone HTML/SVG data
     visuals (line, bar, scatter, pareto, cutaway_diagram) with exact data-to-pixel linear
     mapping, Pareto-front polyline highlighting, labeled callout leader lines with
     deterministic zero-overlap bounding-box relaxation, and ElementTree XML verification.
  3. `lint_anti_slop_design`: Deterministic HTML/CSS design taste & accessibility auditor
     computing exact WCAG 2.1 relative luminance & contrast ratios (AA/AAA), typography
     scale ratios & heading hierarchy monotonicity, and AI-slop tell detection with
     quantitative 0..100 score and concrete remediation fixes.
  4. `self_cert`: Non-vacuous deterministic invariant verification across all 3 actions.

Copyright (c) 2026 Lazarus Lab AI. MIT License.
"""
from __future__ import annotations

import hashlib
import html as html_lib
import json
import math
import re
import xml.etree.ElementTree as ET
from typing import Any

import numpy as np

ENGINE_ID = "a2ui_research_visuals_gate"
_ACTIONS = (
    "compile_a2ui_surface",
    "render_research_visuals_svg",
    "lint_anti_slop_design",
    "self_cert",
)

_SURFACE_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")
_HEX_COLOR_RE = re.compile(r"^#(?:[0-9a-fA-F]{3}|[0-9a-fA-F]{6})$")
_UNSAFE_HTML_RE = re.compile(
    r"(?:<\s*/?\s*script\b|javascript\s*:|vbscript\s*:|data\s*:\s*text/html"
    r"|<\s*(?:iframe|object|embed|applet)\b|\bsrcdoc\s*="
    r"|\bon(?:click|dblclick|load|error|mouseover|mouseout|mouseenter|mouseleave"
    r"|focus|blur|input|change|submit|keydown|keyup|keypress|animationstart)\s*=)",
    re.IGNORECASE,
)
_EXTERNAL_URL_RE = re.compile(r"(?:https?://|//cdn\.|<script\s+[^>]*src=|<link\s+[^>]*href=)", re.IGNORECASE)
_INLINE_HANDLER_RE = re.compile(
    r"\bon(?:click|dblclick|load|error|mouseover|focus|blur|input|change|submit|keydown|keyup)\s*=",
    re.IGNORECASE,
)

_THEMES: dict[str, dict[str, str]] = {
    "editorial_light": {
        "bg": "#fafaf9",
        "surface": "#ffffff",
        "fg": "#111827",
        "muted": "#4b5563",
        "accent": "#0f766e",
        "accent_fg": "#ffffff",
        "border": "#d6d3d1",
    },
    "obsidian_dark": {
        "bg": "#0b1116",
        "surface": "#141d26",
        "fg": "#f3f4f6",
        "muted": "#cbd5e1",
        "accent": "#2dd4bf",
        "accent_fg": "#0b1116",
        "border": "#2a3744",
    },
    "scientific_paper": {
        "bg": "#ffffff",
        "surface": "#f8fafc",
        "fg": "#0f172a",
        "muted": "#475569",
        "accent": "#1d4ed8",
        "accent_fg": "#ffffff",
        "border": "#cbd5e1",
    },
    "warm_slate": {
        "bg": "#f5f4f0",
        "surface": "#ffffff",
        "fg": "#1c1917",
        "muted": "#57534e",
        "accent": "#b45309",
        "accent_fg": "#ffffff",
        "border": "#d6d3d1",
    },
}

_A2UI_COMPONENT_TYPES = frozenset({
    "metric_card",
    "comparison_table",
    "itinerary_card",
    "interactive_chart",
    "booking_form",
    "callout",
    "tabs",
})

_CHART_TYPES = frozenset({"line", "bar", "scatter", "pareto", "cutaway_diagram"})

_SLOP_PURPLE_HEX = frozenset({
    "#6366f1", "#8b5cf6", "#a855f7", "#7c3aed", "#9333ea", "#4f46e5", "#c084fc", "#818cf8",
})
_BUZZWORD_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("revolutionize", re.compile(r"\brevolutioniz(?:e|ing|ed)\b", re.IGNORECASE)),
    ("unleash", re.compile(r"\bunleash(?:ing|ed)?\b", re.IGNORECASE)),
    ("seamless", re.compile(r"\bseamless(?:ly)?\b", re.IGNORECASE)),
    ("elevate_your", re.compile(r"\belevate\s+your\b", re.IGNORECASE)),
    ("game_changing", re.compile(r"\bgame[-\s]changing\b", re.IGNORECASE)),
    ("supercharge", re.compile(r"\bsupercharg(?:e|ing|ed)\b", re.IGNORECASE)),
    ("next_generation", re.compile(r"\bnext[-\s]generation\b", re.IGNORECASE)),
    ("cutting_edge", re.compile(r"\bcutting[-\s]edge\b", re.IGNORECASE)),
    ("unlock_the_power", re.compile(r"\bunlock\s+the\s+power\b", re.IGNORECASE)),
)


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False, ensure_ascii=False)


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


def _validate_finite_json(value: Any, *, max_depth: int = 24, max_nodes: int = 50000) -> None:
    stack: list[tuple[Any, int]] = [(value, 0)]
    seen = 0
    while stack:
        item, depth = stack.pop()
        seen += 1
        if seen > max_nodes or depth > max_depth:
            raise ValueError("Payload exceeds maximum structural depth or node budget")
        kind = type(item)
        if kind is float:
            if not math.isfinite(item):
                raise ValueError("Non-finite float (NaN/Inf) rejected")
        elif kind in (int, str, bool, type(None)):
            continue
        elif kind is dict:
            for k, v in item.items():
                if type(k) is not str:
                    raise ValueError("JSON object keys must be strings")
                stack.append((v, depth + 1))
        elif kind in (list, tuple):
            for child in item:
                stack.append((child, depth + 1))
        else:
            raise ValueError(f"Unsupported payload value type: {kind.__name__}")


def _sanitize_json(value: Any) -> Any:
    if value is None or type(value) is bool or type(value) is str:
        return value
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if type(value) is int or isinstance(value, np.integer):
        return int(value)
    if type(value) is float or isinstance(value, np.floating):
        fval = float(value)
        if not math.isfinite(fval):
            raise ValueError("Computed non-finite numeric output")
        return fval
    if isinstance(value, np.ndarray):
        return [_sanitize_json(x) for x in value.tolist()]
    if isinstance(value, dict):
        return {str(k): _sanitize_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_json(x) for x in value]
    raise ValueError(f"Non-serializable output type: {type(value).__name__}")


def _check_allowed_keys(params: dict[str, Any], allowed: set[str], action: str) -> None:
    unknown = sorted(set(params) - allowed)
    if unknown:
        raise ValueError(f"Unknown parameter(s) for {action}: {unknown}")


def _esc(value: Any) -> str:
    return html_lib.escape(str(value), quote=True)


def _assert_safe_a2ui_tree(value: Any, path: str = "root") -> None:
    stack: list[tuple[Any, str]] = [(value, path)]
    while stack:
        item, cur_path = stack.pop()
        if isinstance(item, str):
            m = _UNSAFE_HTML_RE.search(item)
            if m is not None:
                raise ValueError(f"Unsafe script or event-handler injection rejected at {cur_path}: {m.group(0)!r}")
        elif isinstance(item, dict):
            for k, v in item.items():
                stack.append((k, f"{cur_path}.<key>"))
                stack.append((v, f"{cur_path}.{k}"))
        elif isinstance(item, (list, tuple)):
            for idx, child in enumerate(item):
                stack.append((child, f"{cur_path}[{idx}]"))


# =============================================================================
# Action 1: Google A2UI Declarative Surface Compiler
# =============================================================================


def _render_a2ui_component(comp: dict[str, Any], idx: int) -> tuple[dict[str, Any], str]:
    ctype = comp.get("type")
    if type(ctype) is not str or ctype not in _A2UI_COMPONENT_TYPES:
        raise ValueError(f"components[{idx}].type must be one of {sorted(_A2UI_COMPONENT_TYPES)}")
    cid = f"a2ui-node-{idx + 1}"

    if ctype == "metric_card":
        label = str(comp.get("label", "Metric"))
        value = str(comp.get("value", "0"))
        unit = str(comp.get("unit", ""))
        delta = str(comp.get("delta", ""))
        note = str(comp.get("note", ""))
        node = {
            "id": cid, "type": ctype, "label": label, "value": value,
            "unit": unit, "delta": delta, "note": note,
        }
        unit_html = f'<span class="unit">{_esc(unit)}</span>' if unit else ""
        delta_html = f'<div class="metric-delta">{_esc(delta)}</div>' if delta else ""
        note_html = f'<p class="muted">{_esc(note)}</p>' if note else ""
        markup = (
            f'<section class="card metric-card" id="{cid}" aria-label="{_esc(label)}">'
            f'<div class="metric-label">{_esc(label)}</div>'
            f'<div class="metric-value">{_esc(value)}{unit_html}</div>'
            f"{delta_html}{note_html}</section>"
        )
        return node, markup

    if ctype == "comparison_table":
        cols = comp.get("columns")
        rows = comp.get("rows")
        if not isinstance(cols, list) or not cols or not all(isinstance(c, str) for c in cols):
            raise ValueError(f"components[{idx}] comparison_table requires non-empty string 'columns'")
        if not isinstance(rows, list) or not all(isinstance(r, list) and len(r) == len(cols) for r in rows):
            raise ValueError(f"components[{idx}] comparison_table 'rows' must match columns length")
        caption = str(comp.get("title", "Comparison"))
        node = {"id": cid, "type": ctype, "title": caption, "columns": list(cols), "rows": [[str(x) for x in r] for r in rows]}
        th_html = "".join(f"<th scope=\"col\">{_esc(c)}</th>" for c in cols)
        tr_html = "".join(
            "<tr>" + "".join(f"<td>{_esc(cell)}</td>" for cell in row) + "</tr>"
            for row in rows
        )
        markup = (
            f'<section class="card table-card" id="{cid}">'
            f'<div class="table-head"><h2>{_esc(caption)}</h2>'
            f'<label class="sr-only" for="{cid}-filter">Filter rows</label>'
            f'<input id="{cid}-filter" class="table-filter" type="search" '
            f'data-filter-target="{cid}-tbody" placeholder="Filter table..." /></div>'
            f'<div class="table-wrap"><table><thead><tr>{th_html}</tr></thead>'
            f'<tbody id="{cid}-tbody">{tr_html}</tbody></table></div></section>'
        )
        return node, markup

    if ctype == "itinerary_card":
        heading = str(comp.get("heading", "Schedule"))
        items = comp.get("items")
        if not isinstance(items, list) or not items:
            raise ValueError(f"components[{idx}] itinerary_card requires non-empty 'items'")
        norm_items = []
        li_parts = []
        for j, it in enumerate(items):
            if not isinstance(it, dict):
                raise ValueError(f"components[{idx}].items[{j}] must be an object")
            tm = str(it.get("time", ""))
            ttl = str(it.get("title", f"Step {j + 1}"))
            det = str(it.get("detail", ""))
            st = str(it.get("status", "scheduled"))
            norm_items.append({"time": tm, "title": ttl, "detail": det, "status": st})
            li_parts.append(
                f'<li class="itin-row"><span class="itin-time">{_esc(tm)}</span>'
                f'<div class="itin-body"><strong>{_esc(ttl)}</strong>'
                f'<div class="muted">{_esc(det)}</div></div>'
                f'<span class="badge">{_esc(st)}</span></li>'
            )
        node = {"id": cid, "type": ctype, "heading": heading, "items": norm_items}
        markup = f'<section class="card" id="{cid}"><h2>{_esc(heading)}</h2><ol class="itin-list">{"".join(li_parts)}</ol></section>'
        return node, markup

    if ctype == "interactive_chart":
        title = str(comp.get("title", "Data Series"))
        series = comp.get("series")
        if not isinstance(series, list) or not series:
            raise ValueError(f"components[{idx}] interactive_chart requires non-empty 'series'")
        norm_series = []
        vals: list[float] = []
        for j, pt in enumerate(series):
            if not isinstance(pt, dict) or type(pt.get("value")) not in (int, float):
                raise ValueError(f"components[{idx}].series[{j}] requires numeric 'value'")
            v = float(pt["value"])
            lbl = str(pt.get("label", f"P{j + 1}"))
            norm_series.append({"label": lbl, "value": v})
            vals.append(v)
        max_v = max(max(abs(v) for v in vals), 1e-9)
        svg_w, svg_h = 560, 220
        bar_w = max(18.0, (svg_w - 80.0) / max(len(vals), 1) - 12.0)
        bars_svg = []
        for j, pt in enumerate(norm_series):
            bx = 50.0 + j * (bar_w + 12.0)
            bh = max(4.0, (abs(pt["value"]) / max_v) * 140.0)
            by = 175.0 - bh
            bars_svg.append(
                f'<g><title>{_esc(pt["label"])}: {_esc(round(pt["value"], 4))}</title>'
                f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" rx="3" fill="var(--accent)" />'
                f'<text x="{bx + 0.5 * bar_w:.1f}" y="196" text-anchor="middle" font-size="11" fill="var(--muted)">{_esc(pt["label"])}</text></g>'
            )
        node = {"id": cid, "type": ctype, "title": title, "series": norm_series}
        markup = (
            f'<section class="card" id="{cid}"><h2>{_esc(title)}</h2>'
            f'<svg viewBox="0 0 {svg_w} {svg_h}" role="img" aria-label="{_esc(title)}" class="inline-svg">'
            f'<line x1="42" y1="175" x2="{svg_w - 16}" y2="175" stroke="var(--border)" stroke-width="1" />'
            f'{"".join(bars_svg)}</svg></section>'
        )
        return node, markup

    if ctype == "booking_form":
        heading = str(comp.get("heading", "Reservation"))
        fields = comp.get("fields")
        submit_label = str(comp.get("submit_label", "Confirm"))
        if not isinstance(fields, list) or not fields:
            raise ValueError(f"components[{idx}] booking_form requires non-empty 'fields'")
        allowed_ftypes = {"text", "email", "date", "number", "tel"}
        norm_fields = []
        field_html = []
        for j, f in enumerate(fields):
            if not isinstance(f, dict) or type(f.get("name")) is not str or not f["name"].strip():
                raise ValueError(f"components[{idx}].fields[{j}] requires string 'name'")
            fname = re.sub(r"[^a-zA-Z0-9_-]", "_", f["name"].strip())
            flabel = str(f.get("label", fname))
            ftype = str(f.get("field_type", "text"))
            if ftype not in allowed_ftypes:
                raise ValueError(f"Unsupported booking_form field_type {ftype!r}")
            freq = bool(f.get("required", False))
            norm_fields.append({"name": fname, "label": flabel, "field_type": ftype, "required": freq})
            req_attr = " required" if freq else ""
            field_html.append(
                f'<div class="field"><label for="{cid}-{fname}">{_esc(flabel)}</label>'
                f'<input id="{cid}-{fname}" name="{_esc(fname)}" type="{ftype}"{req_attr} /></div>'
            )
        node = {"id": cid, "type": ctype, "heading": heading, "fields": norm_fields, "submit_label": submit_label}
        markup = (
            f'<section class="card" id="{cid}"><h2>{_esc(heading)}</h2>'
            f'<form class="a2ui-form" data-local-form="true">{"".join(field_html)}'
            f'<button type="submit" class="btn-primary">{_esc(submit_label)}</button>'
            f'<output class="form-status" aria-live="polite"></output></form></section>'
        )
        return node, markup

    if ctype == "callout":
        tone = str(comp.get("tone", "info"))
        if tone not in ("info", "warning", "success"):
            raise ValueError(f"components[{idx}] callout tone must be info, warning, or success")
        heading = str(comp.get("heading", "Note"))
        body = str(comp.get("body", ""))
        node = {"id": cid, "type": ctype, "tone": tone, "heading": heading, "body": body}
        markup = (
            f'<aside class="card callout callout-{tone}" id="{cid}">'
            f'<h3>{_esc(heading)}</h3><p>{_esc(body)}</p></aside>'
        )
        return node, markup

    # tabs
    tabs = comp.get("tabs")
    if not isinstance(tabs, list) or not tabs:
        raise ValueError(f"components[{idx}] tabs requires non-empty 'tabs'")
    norm_tabs = []
    tab_btns = []
    tab_panels = []
    for j, tb in enumerate(tabs):
        if not isinstance(tb, dict):
            raise ValueError(f"components[{idx}].tabs[{j}] must be an object")
        tid = re.sub(r"[^a-zA-Z0-9_-]", "_", str(tb.get("id", f"tab_{j + 1}")))
        tlbl = str(tb.get("label", f"Tab {j + 1}"))
        tbody = str(tb.get("body", ""))
        norm_tabs.append({"id": tid, "label": tlbl, "body": tbody})
        sel = "true" if j == 0 else "false"
        hid = "" if j == 0 else " hidden"
        tabindex = "0" if j == 0 else "-1"
        tab_btns.append(
            f'<button type="button" role="tab" id="{cid}-btn-{tid}" aria-selected="{sel}" '
            f'aria-controls="{cid}-panel-{tid}" tabindex="{tabindex}" class="tab-btn">{_esc(tlbl)}</button>'
        )
        tab_panels.append(
            f'<div role="tabpanel" id="{cid}-panel-{tid}" aria-labelledby="{cid}-btn-{tid}" '
            f'class="tab-panel"{hid}><p>{_esc(tbody)}</p></div>'
        )
    node = {"id": cid, "type": ctype, "tabs": norm_tabs}
    markup = (
        f'<section class="card tabs-card" id="{cid}" data-tabs-root="true">'
        f'<div role="tablist" class="tab-list">{"".join(tab_btns)}</div>'
        f'{"".join(tab_panels)}</section>'
    )
    return node, markup


def _compile_a2ui_surface(params: dict[str, Any]) -> dict[str, Any]:
    allowed = {"surface_id", "title", "theme", "components"}
    _check_allowed_keys(params, allowed, "compile_a2ui_surface")

    surface_id = params.get("surface_id", "exocore_surface_01")
    if type(surface_id) is not str or not _SURFACE_ID_RE.match(surface_id):
        raise ValueError("Parameter 'surface_id' must match ^[a-zA-Z0-9_-]{1,64}$")
    title = params.get("title", "ExoCore Operational Brief")
    if type(title) is not str or not title.strip():
        raise ValueError("Parameter 'title' must be a non-empty string")
    theme_name = params.get("theme", "editorial_light")
    if type(theme_name) is not str or theme_name not in _THEMES:
        raise ValueError(f"Parameter 'theme' must be one of {sorted(_THEMES)}")
    components = params.get("components", [
        {"type": "metric_card", "label": "Throughput", "value": "43.1", "unit": "tok/s", "delta": "+89%"},
        {"type": "callout", "tone": "info", "heading": "Offline Mode", "body": "Zero external dependencies."},
    ])
    if not isinstance(components, list) or len(components) == 0 or len(components) > 64:
        raise ValueError("Parameter 'components' must be a list of 1 to 64 component objects")

    # Fail-closed XSS / script / event-handler rejection across entire input tree
    _assert_safe_a2ui_tree({"title": title, "components": components})

    palette = _THEMES[theme_name]
    schema_nodes: list[dict[str, Any]] = []
    html_sections: list[str] = []
    for idx, comp in enumerate(components):
        if not isinstance(comp, dict):
            raise ValueError(f"components[{idx}] must be an object")
        node, markup = _render_a2ui_component(comp, idx)
        schema_nodes.append(node)
        html_sections.append(markup)

    css_text = (
        f":root{{--bg:{palette['bg']};--surface:{palette['surface']};--fg:{palette['fg']};"
        f"--muted:{palette['muted']};--accent:{palette['accent']};--accent-fg:{palette['accent_fg']};"
        f"--border:{palette['border']};--radius:10px;--font-sans:system-ui,-apple-system,sans-serif;"
        f"--font-mono:ui-monospace,SFMono-Regular,monospace;}}"
        "*{box-sizing:border-box;}body{margin:0;padding:24px;background:var(--bg);color:var(--fg);"
        "font-family:var(--font-sans);font-size:16px;line-height:1.55;}"
        "main{max-width:960px;margin:0 auto;display:grid;gap:16px;}"
        "h1{font-size:32px;line-height:1.2;margin:0 0 8px 0;}h2{font-size:22px;margin:0 0 10px 0;}"
        "h3{font-size:18px;margin:0 0 6px 0;}.muted{color:var(--muted);}"
        ".card{background:var(--surface);border:1px solid var(--border);border-radius:var(--radius);padding:18px;}"
        ".metric-label{font-size:13px;text-transform:uppercase;letter-spacing:0.06em;color:var(--muted);}"
        ".metric-value{font-size:34px;font-weight:700;margin:6px 0;}.unit{font-size:16px;margin-left:4px;color:var(--muted);}"
        ".metric-delta{font-size:14px;font-weight:600;color:var(--accent);}"
        ".table-head{display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap;}"
        ".table-wrap{overflow-x:auto;}table{width:100%;border-collapse:collapse;font-size:14px;}"
        "th,td{text-align:left;padding:8px 10px;border-bottom:1px solid var(--border);}"
        "input,button{font:inherit;border-radius:6px;}input{padding:7px 10px;border:1px solid var(--border);background:var(--surface);color:var(--fg);}"
        ".btn-primary{padding:8px 14px;border:none;background:var(--accent);color:var(--accent-fg);font-weight:600;cursor:pointer;}"
        ".tab-list{display:flex;gap:8px;border-bottom:1px solid var(--border);padding-bottom:8px;margin-bottom:12px;}"
        ".tab-btn{padding:6px 12px;border:1px solid var(--border);background:transparent;color:var(--fg);cursor:pointer;}"
        '.tab-btn[aria-selected="true"]{background:var(--accent);color:var(--accent-fg);border-color:var(--accent);}'
        ".itin-list{list-style:none;padding:0;margin:0;display:grid;gap:10px;}"
        ".itin-row{display:flex;align-items:flex-start;justify-content:space-between;gap:12px;}"
        ".itin-time{font-family:var(--font-mono);font-size:13px;color:var(--muted);min-width:72px;}"
        ".badge{font-size:12px;padding:2px 8px;border:1px solid var(--border);border-radius:999px;}"
        ".inline-svg{width:100%;height:auto;display:block;}"
        ".field{display:grid;gap:4px;margin-bottom:10px;}"
        ".sr-only{position:absolute;width:1px;height:1px;overflow:hidden;clip:rect(0,0,0,0);}"
        ":focus-visible{outline:3px solid var(--accent);outline-offset:2px;}"
        "@media (max-width:720px){body{padding:14px;}h1{font-size:26px;}}"
    )

    inline_js = (
        "(function(){"
        "document.querySelectorAll('[data-filter-target]').forEach(function(inp){"
        "inp.addEventListener('input',function(){"
        "var q=inp.value.toLowerCase();"
        "var tb=document.getElementById(inp.getAttribute('data-filter-target'));"
        "if(!tb)return;"
        "Array.prototype.forEach.call(tb.rows,function(r){"
        "r.style.display=r.textContent.toLowerCase().indexOf(q)>=0?'':'none';"
        "});});});"
        "document.querySelectorAll('[data-tabs-root]').forEach(function(root){"
        "var btns=Array.prototype.slice.call(root.querySelectorAll('[role=\"tab\"]'));"
        "function activate(idx){btns.forEach(function(b,i){"
        "var on=i===idx;b.setAttribute('aria-selected',on?'true':'false');"
        "b.setAttribute('tabindex',on?'0':'-1');"
        "var p=document.getElementById(b.getAttribute('aria-controls'));"
        "if(p){p.hidden=!on;}"
        "});btns[idx].focus();}"
        "btns.forEach(function(b,i){"
        "b.addEventListener('click',function(){activate(i);});"
        "b.addEventListener('keydown',function(ev){"
        "if(ev.key==='ArrowRight'){ev.preventDefault();activate((i+1)%btns.length);}"
        "if(ev.key==='ArrowLeft'){ev.preventDefault();activate((i-1+btns.length)%btns.length);}"
        "});});});"
        "document.querySelectorAll('[data-local-form]').forEach(function(f){"
        "f.addEventListener('submit',function(ev){ev.preventDefault();"
        "var out=f.querySelector('.form-status');"
        "if(out){out.textContent='Validated locally (offline mode).';}"
        "});});})();"
    )

    html_doc = (
        "<!DOCTYPE html>\n"
        f'<html lang="en" data-surface-id="{_esc(surface_id)}">\n'
        "<head>\n"
        '  <meta charset="utf-8" />\n'
        '  <meta name="viewport" content="width=device-width, initial-scale=1" />\n'
        f"  <title>{_esc(title)}</title>\n"
        f"  <style>{css_text}</style>\n"
        "</head>\n"
        "<body>\n"
        "  <main>\n"
        f"    <header><h1>{_esc(title)}</h1></header>\n"
        f"    {''.join(html_sections)}\n"
        "  </main>\n"
        f"  <script>{inline_js}</script>\n"
        "</body>\n"
        "</html>"
    )

    external_urls = _EXTERNAL_URL_RE.findall(html_doc)
    inline_handlers = _INLINE_HANDLER_RE.findall(html_doc)

    a2ui_schema = {
        "schema_version": "a2ui.v1",
        "surface_id": surface_id,
        "title": title,
        "theme": theme_name,
        "palette": palette,
        "components": schema_nodes,
    }
    return {
        "a2ui_schema": a2ui_schema,
        "html_document": html_doc,
        "component_count": len(schema_nodes),
        "external_url_count": len(external_urls),
        "inline_handler_count": len(inline_handlers),
        "xss_escaped": True,
        "offline_self_contained": len(external_urls) == 0 and len(inline_handlers) == 0,
        "html_sha256": hashlib.sha256(html_doc.encode("utf-8")).hexdigest(),
    }


# =============================================================================
# Action 2: Research-Visuals 2x Standalone HTML/SVG Charts & Cutaway Diagrams
# =============================================================================


def _nice_ticks(vmin: float, vmax: float, count: int = 5) -> list[float]:
    if math.isclose(vmin, vmax, abs_tol=1e-12):
        vmin -= 1.0
        vmax += 1.0
    span = vmax - vmin
    raw_step = span / max(count - 1, 1)
    exp = math.floor(math.log10(raw_step))
    frac = raw_step / (10.0 ** exp)
    if frac <= 1.5:
        nice_f = 1.0
    elif frac <= 3.0:
        nice_f = 2.0
    elif frac <= 7.0:
        nice_f = 5.0
    else:
        nice_f = 10.0
    step = nice_f * (10.0 ** exp)
    lo = math.floor(vmin / step) * step
    hi = math.ceil(vmax / step) * step
    ticks: list[float] = []
    val = lo
    while val <= hi + 1e-9 * step and len(ticks) < 20:
        ticks.append(round(val, 6))
        val += step
    return ticks


def _count_box_overlaps(boxes: list[tuple[float, float, float, float]]) -> int:
    overlaps = 0
    for i in range(len(boxes)):
        ax0, ay0, ax1, ay1 = boxes[i]
        for j in range(i + 1, len(boxes)):
            bx0, by0, bx1, by1 = boxes[j]
            if ax0 < bx1 and ax1 > bx0 and ay0 < by1 and ay1 > by0:
                overlaps += 1
    return overlaps


def _resolve_vertical_label_boxes(
    desired_boxes: list[dict[str, Any]],
    y_min_bound: float,
    y_max_bound: float,
    min_gap: float = 6.0,
) -> list[dict[str, Any]]:
    # Group by horizontal side/column so left and right columns relax independently
    placed = [dict(b) for b in desired_boxes]
    groups: dict[str, list[int]] = {}
    for idx, b in enumerate(placed):
        grp = str(b.get("group", "all"))
        groups.setdefault(grp, []).append(idx)

    for indices in groups.values():
        indices.sort(key=lambda i: placed[i]["cy"])
        for pass_idx in range(12):
            moved = False
            for k in range(len(indices)):
                cur = placed[indices[k]]
                h = cur["h"]
                cy = max(y_min_bound + 0.5 * h, min(y_max_bound - 0.5 * h, cur["cy"]))
                if k > 0:
                    prev = placed[indices[k - 1]]
                    min_cy = prev["cy"] + 0.5 * (prev["h"] + h) + min_gap
                    if cy < min_cy:
                        cy = min_cy
                        moved = True
                cur["cy"] = cy
            # Backward push if bottom exceeded
            for k in range(len(indices) - 1, -1, -1):
                cur = placed[indices[k]]
                h = cur["h"]
                if k == len(indices) - 1 and cur["cy"] + 0.5 * h > y_max_bound:
                    cur["cy"] = y_max_bound - 0.5 * h
                    moved = True
                elif k < len(indices) - 1:
                    nxt = placed[indices[k + 1]]
                    max_cy = nxt["cy"] - 0.5 * (nxt["h"] + h) - min_gap
                    if cur["cy"] > max_cy:
                        cur["cy"] = max(y_min_bound + 0.5 * h, max_cy)
                        moved = True
            if not moved:
                break

    for b in placed:
        b["x0"] = round(b["cx"] - 0.5 * b["w"], 2)
        b["x1"] = round(b["cx"] + 0.5 * b["w"], 2)
        b["y0"] = round(b["cy"] - 0.5 * b["h"], 2)
        b["y1"] = round(b["cy"] + 0.5 * b["h"], 2)
    return placed


def _pareto_frontier_indices(xs: list[float], ys: list[float], *, minimize_x: bool, minimize_y: bool) -> list[int]:
    n = len(xs)
    front: list[int] = []
    for i in range(n):
        dominated = False
        for j in range(n):
            if i == j:
                continue
            bx = (xs[j] <= xs[i]) if minimize_x else (xs[j] >= xs[i])
            by = (ys[j] <= ys[i]) if minimize_y else (ys[j] >= ys[i])
            sx = (xs[j] < xs[i]) if minimize_x else (xs[j] > xs[i])
            sy = (ys[j] < ys[i]) if minimize_y else (ys[j] > ys[i])
            if bx and by and (sx or sy):
                dominated = True
                break
        if not dominated:
            front.append(i)
    front.sort(key=lambda idx: (xs[idx], ys[idx]))
    return front


def _render_research_visuals_svg(params: dict[str, Any]) -> dict[str, Any]:
    allowed = {
        "chart_type",
        "title",
        "width",
        "height",
        "x_label",
        "y_label",
        "points",
        "categories",
        "values",
        "minimize_x",
        "minimize_y",
        "layers",
        "callouts",
    }
    _check_allowed_keys(params, allowed, "render_research_visuals_svg")

    chart_type = params.get("chart_type", "pareto")
    if type(chart_type) is not str or chart_type not in _CHART_TYPES:
        raise ValueError(f"Parameter 'chart_type' must be one of {sorted(_CHART_TYPES)}")
    title = params.get("title", "Research Visual")
    if type(title) is not str or not title.strip():
        raise ValueError("Parameter 'title' must be a non-empty string")
    width = params.get("width", 960)
    height = params.get("height", 560)
    if type(width) is not int or not (360 <= width <= 2400):
        raise ValueError("Parameter 'width' must be an integer in [360, 2400]")
    if type(height) is not int or not (260 <= height <= 1600):
        raise ValueError("Parameter 'height' must be an integer in [260, 1600]")
    x_label = str(params.get("x_label", "X"))
    y_label = str(params.get("y_label", "Y"))

    svg_parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" aria-label="{_esc(title)}">',
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="#ffffff" />',
        f'<text x="{width / 2.0:.1f}" y="38" text-anchor="middle" font-family="system-ui,sans-serif" font-size="22" font-weight="700" fill="#0f172a">{_esc(title)}</text>',
    ]

    placed_labels: list[dict[str, Any]] = []
    mapping_meta: dict[str, Any] = {}
    pareto_indices: list[int] = []

    if chart_type in ("line", "scatter", "pareto"):
        raw_pts = params.get("points", [
            {"x": 12.0, "y": 78.5, "label": "A-small"},
            {"x": 22.0, "y": 86.2, "label": "B-mid"},
            {"x": 28.0, "y": 82.0, "label": "C-sub"},
            {"x": 40.0, "y": 91.4, "label": "D-opt"},
            {"x": 55.0, "y": 93.0, "label": "E-large"},
        ])
        if not isinstance(raw_pts, list) or len(raw_pts) < 2:
            raise ValueError(f"chart_type={chart_type!r} requires at least 2 points")
        xs: list[float] = []
        ys: list[float] = []
        labels: list[str] = []
        for idx, pt in enumerate(raw_pts):
            if not isinstance(pt, dict) or type(pt.get("x")) not in (int, float) or type(pt.get("y")) not in (int, float):
                raise ValueError(f"points[{idx}] must have numeric 'x' and 'y'")
            xs.append(float(pt["x"]))
            ys.append(float(pt["y"]))
            labels.append(str(pt.get("label", "")))

        x_ticks = _nice_ticks(min(xs), max(xs), 5)
        y_ticks = _nice_ticks(min(ys), max(ys), 5)
        x_lo, x_hi = x_ticks[0], x_ticks[-1]
        y_lo, y_hi = y_ticks[0], y_ticks[-1]

        left, right, top, bottom = 92.0, float(width - 48), 70.0, float(height - 76)
        plot_w = right - left
        plot_h = bottom - top

        def map_x(xv: float) -> float:
            return left + ((xv - x_lo) / max(x_hi - x_lo, 1e-12)) * plot_w

        def map_y(yv: float) -> float:
            return bottom - ((yv - y_lo) / max(y_hi - y_lo, 1e-12)) * plot_h

        mapping_meta = {
            "x_domain": [x_lo, x_hi],
            "y_domain": [y_lo, y_hi],
            "plot_rect": [left, top, right, bottom],
            "x_scale_px_per_unit": round(plot_w / max(x_hi - x_lo, 1e-12), 6),
            "y_scale_px_per_unit": round(plot_h / max(y_hi - y_lo, 1e-12), 6),
        }

        # Gridlines & ticks
        for xt in x_ticks:
            px = map_x(xt)
            svg_parts.append(f'<line x1="{px:.2f}" y1="{top:.2f}" x2="{px:.2f}" y2="{bottom:.2f}" stroke="#e2e8f0" stroke-width="1" />')
            svg_parts.append(f'<text x="{px:.2f}" y="{bottom + 22:.2f}" text-anchor="middle" font-family="system-ui,sans-serif" font-size="12" fill="#475569">{_esc(xt)}</text>')
        for yt in y_ticks:
            py = map_y(yt)
            svg_parts.append(f'<line x1="{left:.2f}" y1="{py:.2f}" x2="{right:.2f}" y2="{py:.2f}" stroke="#e2e8f0" stroke-width="1" />')
            svg_parts.append(f'<text x="{left - 10:.2f}" y="{py + 4:.2f}" text-anchor="end" font-family="system-ui,sans-serif" font-size="12" fill="#475569">{_esc(yt)}</text>')

        # Axes & axis titles
        svg_parts.append(f'<line x1="{left:.2f}" y1="{bottom:.2f}" x2="{right:.2f}" y2="{bottom:.2f}" stroke="#0f172a" stroke-width="1.5" />')
        svg_parts.append(f'<line x1="{left:.2f}" y1="{top:.2f}" x2="{left:.2f}" y2="{bottom:.2f}" stroke="#0f172a" stroke-width="1.5" />')
        svg_parts.append(f'<text x="{0.5 * (left + right):.1f}" y="{height - 20}" text-anchor="middle" font-family="system-ui,sans-serif" font-size="14" font-weight="600" fill="#0f172a">{_esc(x_label)}</text>')
        svg_parts.append(f'<text x="24" y="{0.5 * (top + bottom):.1f}" text-anchor="middle" font-family="system-ui,sans-serif" font-size="14" font-weight="600" fill="#0f172a" transform="rotate(-90 24 {0.5 * (top + bottom):.1f})">{_esc(y_label)}</text>')

        if chart_type == "line":
            order = sorted(range(len(xs)), key=lambda i: xs[i])
            poly = " ".join(f"{map_x(xs[i]):.2f},{map_y(ys[i]):.2f}" for i in order)
            svg_parts.append(f'<polyline fill="none" stroke="#0f766e" stroke-width="2.5" points="{poly}" />')
        elif chart_type == "pareto":
            min_x = params.get("minimize_x", True)
            min_y = params.get("minimize_y", False)
            if type(min_x) is not bool or type(min_y) is not bool:
                raise ValueError("Parameters 'minimize_x' and 'minimize_y' must be booleans")
            pareto_indices = _pareto_frontier_indices(xs, ys, minimize_x=min_x, minimize_y=min_y)
            poly = " ".join(f"{map_x(xs[i]):.2f},{map_y(ys[i]):.2f}" for i in pareto_indices)
            svg_parts.append(f'<polyline fill="none" stroke="#0f766e" stroke-width="2.6" stroke-dasharray="6 4" points="{poly}" />')

        pareto_set = set(pareto_indices)
        desired: list[dict[str, Any]] = []
        for idx, (xv, yv, lbl) in enumerate(zip(xs, ys, labels)):
            px, py = map_x(xv), map_y(yv)
            is_front = idx in pareto_set
            fill = "#0f766e" if (chart_type != "pareto" or is_front) else "#94a3b8"
            rad = 6.5 if is_front else 5.0
            svg_parts.append(f'<circle cx="{px:.2f}" cy="{py:.2f}" r="{rad:.1f}" fill="{fill}" stroke="#ffffff" stroke-width="1.5" />')
            if lbl:
                lw = max(44.0, len(lbl) * 7.6 + 10.0)
                lh = 18.0
                cx = min(right - 0.5 * lw - 4.0, max(left + 0.5 * lw + 4.0, px + 0.5 * lw + 10.0))
                desired.append({"text": lbl, "cx": cx, "cy": py - 12.0, "w": lw, "h": lh, "tx": px, "ty": py, "group": "pts"})

        if desired:
            placed_labels = _resolve_vertical_label_boxes(desired, top + 6.0, bottom - 6.0, min_gap=4.0)
            for b in placed_labels:
                svg_parts.append(
                    f'<line x1="{b["tx"]:.1f}" y1="{b["ty"]:.1f}" x2="{b["x0"]:.1f}" y2="{b["cy"]:.1f}" stroke="#cbd5e1" stroke-width="1" />'
                )
                svg_parts.append(
                    f'<text x="{b["x0"] + 4.0:.1f}" y="{b["cy"] + 4.0:.1f}" font-family="system-ui,sans-serif" font-size="12" fill="#1e293b">{_esc(b["text"])}</text>'
                )

    elif chart_type == "bar":
        cats = params.get("categories", ["Baseline", "Stride s=2", "Stride s=4"])
        vals = params.get("values", [22.8, 43.1, 77.7])
        if not isinstance(cats, list) or not isinstance(vals, list) or len(cats) == 0 or len(cats) != len(vals):
            raise ValueError("chart_type='bar' requires equal-length non-empty 'categories' and 'values'")
        if any(type(v) not in (int, float) for v in vals):
            raise ValueError("Bar chart 'values' must be numbers")
        fvals = [float(v) for v in vals]
        y_ticks = _nice_ticks(min(0.0, min(fvals)), max(fvals) * 1.08, 5)
        y_lo, y_hi = y_ticks[0], y_ticks[-1]
        left, right, top, bottom = 92.0, float(width - 48), 70.0, float(height - 76)
        plot_w, plot_h = right - left, bottom - top

        def map_by(yv: float) -> float:
            return bottom - ((yv - y_lo) / max(y_hi - y_lo, 1e-12)) * plot_h

        mapping_meta = {
            "y_domain": [y_lo, y_hi],
            "plot_rect": [left, top, right, bottom],
            "y_scale_px_per_unit": round(plot_h / max(y_hi - y_lo, 1e-12), 6),
        }
        for yt in y_ticks:
            py = map_by(yt)
            svg_parts.append(f'<line x1="{left:.2f}" y1="{py:.2f}" x2="{right:.2f}" y2="{py:.2f}" stroke="#e2e8f0" stroke-width="1" />')
            svg_parts.append(f'<text x="{left - 10:.2f}" y="{py + 4:.2f}" text-anchor="end" font-family="system-ui,sans-serif" font-size="12" fill="#475569">{_esc(yt)}</text>')
        svg_parts.append(f'<line x1="{left:.2f}" y1="{bottom:.2f}" x2="{right:.2f}" y2="{bottom:.2f}" stroke="#0f172a" stroke-width="1.5" />')
        slot_w = plot_w / float(len(cats))
        bar_w = min(84.0, slot_w * 0.62)
        y0_px = map_by(0.0)
        for i, (cat, val) in enumerate(zip(cats, fvals)):
            cx = left + (i + 0.5) * slot_w
            yv_px = map_by(val)
            by = min(y0_px, yv_px)
            bh = max(2.0, abs(y0_px - yv_px))
            svg_parts.append(f'<rect x="{cx - 0.5 * bar_w:.2f}" y="{by:.2f}" width="{bar_w:.2f}" height="{bh:.2f}" rx="4" fill="#0f766e" />')
            svg_parts.append(f'<text x="{cx:.2f}" y="{bottom + 22:.2f}" text-anchor="middle" font-family="system-ui,sans-serif" font-size="12" fill="#1e293b">{_esc(cat)}</text>')
            svg_parts.append(f'<text x="{cx:.2f}" y="{by - 6:.2f}" text-anchor="middle" font-family="system-ui,sans-serif" font-size="12" font-weight="600" fill="#0f172a">{_esc(round(val, 2))}</text>')

    else:  # cutaway_diagram
        layers = params.get("layers", [
            {"name": "Aluminum Fin Array", "thickness_ratio": 0.34, "color": "#cbd5e1", "material": "Al-6061"},
            {"name": "Copper Heat Spreader", "thickness_ratio": 0.16, "color": "#d97706", "material": "Cu-C110"},
            {"name": "Thermal Interface Layer", "thickness_ratio": 0.08, "color": "#0ea5e9", "material": "TIM-8W/mK"},
            {"name": "Silicon Compute Die", "thickness_ratio": 0.14, "color": "#334155", "material": "Si"},
            {"name": "Organic Package Substrate", "thickness_ratio": 0.28, "color": "#0f766e", "material": "ABF-FR4"},
        ])
        if not isinstance(layers, list) or not layers:
            raise ValueError("cutaway_diagram requires non-empty 'layers'")
        ratios = [max(0.02, float(ly.get("thickness_ratio", 0.2))) for ly in layers]
        r_sum = sum(ratios)

        body_x = width * 0.28
        body_w = width * 0.44
        body_top = 86.0
        body_h = float(height - 140)
        mapping_meta = {
            "cutaway_rect": [round(body_x, 2), body_top, round(body_x + body_w, 2), round(body_top + body_h, 2)],
            "layer_count": len(layers),
        }

        cur_y = body_top
        layer_centers: list[tuple[float, float, str]] = []
        for idx, (ly, r_val) in enumerate(zip(layers, ratios)):
            lh = body_h * (r_val / r_sum)
            color = str(ly.get("color", "#64748b"))
            if not _HEX_COLOR_RE.match(color):
                color = "#64748b"
            name = str(ly.get("name", f"Layer {idx + 1}"))
            mat = str(ly.get("material", ""))
            svg_parts.append(
                f'<rect x="{body_x:.1f}" y="{cur_y:.1f}" width="{body_w:.1f}" height="{lh:.1f}" '
                f'fill="{color}" stroke="#0f172a" stroke-width="1.5" />'
            )
            layer_centers.append((body_x + body_w * 0.5, cur_y + 0.5 * lh, f"{name} ({mat})" if mat else name))
            cur_y += lh

        raw_callouts = params.get("callouts")
        if raw_callouts is None:
            raw_callouts = [
                {
                    "label": text,
                    "target_x_frac": 0.15 if idx % 2 == 0 else 0.85,
                    "target_y_frac": (yc - body_top) / max(body_h, 1.0),
                    "side": "left" if idx % 2 == 0 else "right",
                }
                for idx, (_, yc, text) in enumerate(layer_centers)
            ]
        if not isinstance(raw_callouts, list):
            raise ValueError("Parameter 'callouts' must be a list")

        desired_callouts: list[dict[str, Any]] = []
        for idx, co in enumerate(raw_callouts):
            if not isinstance(co, dict):
                raise ValueError(f"callouts[{idx}] must be an object")
            lbl = str(co.get("label", f"Callout {idx + 1}"))
            txf = float(co.get("target_x_frac", 0.5))
            tyf = float(co.get("target_y_frac", (idx + 0.5) / max(len(raw_callouts), 1)))
            side = str(co.get("side", "left" if idx % 2 == 0 else "right"))
            if side not in ("left", "right"):
                side = "right"
            tx = body_x + max(0.0, min(1.0, txf)) * body_w
            ty = body_top + max(0.0, min(1.0, tyf)) * body_h
            lw = min(width * 0.23, max(84.0, len(lbl) * 7.2 + 16.0))
            lh = 24.0
            cx = (body_x - 26.0 - 0.5 * lw) if side == "left" else (body_x + body_w + 26.0 + 0.5 * lw)
            desired_callouts.append({
                "text": lbl, "cx": cx, "cy": ty, "w": lw, "h": lh,
                "tx": tx, "ty": ty, "side": side, "group": side,
            })

        placed_labels = _resolve_vertical_label_boxes(desired_callouts, 68.0, float(height - 28), min_gap=8.0)
        for b in placed_labels:
            anchor_x = b["x1"] if b["side"] == "left" else b["x0"]
            svg_parts.append(
                f'<polyline fill="none" stroke="#0f172a" stroke-width="1.3" '
                f'points="{b["tx"]:.1f},{b["ty"]:.1f} {anchor_x:.1f},{b["cy"]:.1f}" />'
            )
            svg_parts.append(f'<circle cx="{b["tx"]:.1f}" cy="{b["ty"]:.1f}" r="3.5" fill="#0f172a" />')
            svg_parts.append(
                f'<rect x="{b["x0"]:.1f}" y="{b["y0"]:.1f}" width="{b["w"]:.1f}" height="{b["h"]:.1f}" '
                f'rx="4" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1" />'
            )
            svg_parts.append(
                f'<text x="{b["cx"]:.1f}" y="{b["cy"] + 4.0:.1f}" text-anchor="middle" '
                f'font-family="system-ui,sans-serif" font-size="11.5" fill="#0f172a">{_esc(b["text"])}</text>'
            )

    svg_parts.append("</svg>")
    svg_str = "\n".join(svg_parts)

    # Strict XML/SVG well-formedness verification via stdlib ElementTree
    root_el = ET.fromstring(svg_str)
    xml_well_formed = root_el.tag.endswith("svg")
    svg_element_count = sum(1 for _ in root_el.iter())

    boxes = [(b["x0"], b["y0"], b["x1"], b["y1"]) for b in placed_labels]
    label_overlaps = _count_box_overlaps(boxes)

    html_doc = (
        "<!DOCTYPE html>\n<html lang=\"en\"><head><meta charset=\"utf-8\" />"
        '<meta name="viewport" content="width=device-width, initial-scale=1" />'
        f"<title>{_esc(title)}</title>"
        "<style>body{margin:0;padding:24px;background:#f8fafc;display:grid;place-items:center;"
        "font-family:system-ui,sans-serif;}figure{margin:0;max-width:100%;background:#ffffff;"
        "border:1px solid #e2e8f0;border-radius:10px;padding:16px;}svg{max-width:100%;height:auto;display:block;}</style>"
        f"</head><body><figure>{svg_str}</figure></body></html>"
    )

    return {
        "chart_type": chart_type,
        "title": title,
        "width": width,
        "height": height,
        "xml_well_formed": xml_well_formed,
        "svg_element_count": svg_element_count,
        "label_count": len(placed_labels),
        "label_overlaps": label_overlaps,
        "label_boxes": [
            {"text": b["text"], "box": [b["x0"], b["y0"], b["x1"], b["y1"]]}
            for b in placed_labels
        ],
        "pareto_frontier_indices": pareto_indices,
        "data_to_pixel_mapping": mapping_meta,
        "svg": svg_str,
        "html_document": html_doc,
        "svg_sha256": hashlib.sha256(svg_str.encode("utf-8")).hexdigest(),
    }


# =============================================================================
# Action 3: Deterministic Anti-Slop Design Taste & WCAG 2.1 Linter
# =============================================================================


def _hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    c = hex_color.strip()
    if not _HEX_COLOR_RE.match(c):
        raise ValueError(f"Invalid hex color {hex_color!r}; expected #RGB or #RRGGBB")
    body = c[1:]
    if len(body) == 3:
        body = "".join(ch * 2 for ch in body)
    return int(body[0:2], 16), int(body[2:4], 16), int(body[4:6], 16)


def _wcag_luminance(hex_color: str) -> float:
    r, g, b = _hex_to_rgb(hex_color)

    def chan(v: int) -> float:
        s = v / 255.0
        return s / 12.92 if s <= 0.03928 else ((s + 0.055) / 1.055) ** 2.4

    return 0.2126 * chan(r) + 0.7152 * chan(g) + 0.0722 * chan(b)


def _wcag_contrast_ratio(fg_hex: str, bg_hex: str) -> float:
    l1 = _wcag_luminance(fg_hex)
    l2 = _wcag_luminance(bg_hex)
    hi, lo = max(l1, l2), min(l1, l2)
    return (hi + 0.05) / (lo + 0.05)


def _parse_font_size_px(raw_val: str) -> float | None:
    m = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*(px|rem|em)\b", raw_val, re.IGNORECASE)
    if not m:
        return None
    num = float(m.group(1))
    unit = m.group(2).lower()
    return num if unit == "px" else num * 16.0


def _count_emojis(text: str) -> int:
    cnt = 0
    for ch in text:
        cp = ord(ch)
        if (0x1F300 <= cp <= 0x1FAFF) or (0x2600 <= cp <= 0x27BF):
            cnt += 1
    return cnt


def _lint_anti_slop_design(params: dict[str, Any]) -> dict[str, Any]:
    allowed = {"html", "css", "palette"}
    _check_allowed_keys(params, allowed, "lint_anti_slop_design")

    html_src = params.get("html", "")
    css_src = params.get("css", "")
    palette = params.get("palette")
    if type(html_src) is not str or type(css_src) is not str:
        raise ValueError("Parameters 'html' and 'css' must be strings")
    if palette is not None and not isinstance(palette, list):
        raise ValueError("Parameter 'palette' must be a list of [fg_hex, bg_hex] pairs")
    if not html_src.strip() and not css_src.strip() and not palette:
        raise ValueError("Provide at least one of 'html', 'css', or 'palette'")

    # Extract embedded <style> CSS blocks from HTML
    style_blocks = re.findall(r"<style[^>]*>(.*?)</style>", html_src, flags=re.IGNORECASE | re.DOTALL)
    combined_css = "\n".join([css_src, *style_blocks])

    # 1. WCAG 2.1 palette evaluation (explicit pairs + extracted CSS color/background pairs)
    checked_pairs: list[tuple[str, str, str]] = []
    if palette:
        for idx, pair in enumerate(palette):
            if not isinstance(pair, (list, tuple)) or len(pair) != 2 or type(pair[0]) is not str or type(pair[1]) is not str:
                raise ValueError(f"palette[{idx}] must be a [fg_hex, bg_hex] pair")
            checked_pairs.append((pair[0].strip().lower(), pair[1].strip().lower(), f"palette[{idx}]"))

    # Extract CSS block color + background-color hex pairs
    for sel, block in re.findall(r"([^{}]+)\{([^{}]+)\}", combined_css):
        fg_m = re.search(r"(?<![a-zA-Z-])color\s*:\s*(#[0-9a-fA-F]{3,6})\b", block, re.IGNORECASE)
        bg_m = re.search(r"background(?:-color)?\s*:\s*(#[0-9a-fA-F]{3,6})\b", block, re.IGNORECASE)
        if fg_m and bg_m and _HEX_COLOR_RE.match(fg_m.group(1)) and _HEX_COLOR_RE.match(bg_m.group(1)):
            checked_pairs.append((fg_m.group(1).lower(), bg_m.group(1).lower(), f"css:{sel.strip()[:32]}"))

    wcag_entries: list[dict[str, Any]] = []
    aa_fails = 0
    for fg, bg, source in checked_pairs:
        ratio = _wcag_contrast_ratio(fg, bg)
        aa_norm = ratio >= 4.5
        aa_large = ratio >= 3.0
        aaa_norm = ratio >= 7.0
        if not aa_norm:
            aa_fails += 1
        wcag_entries.append({
            "source": source,
            "fg": fg,
            "bg": bg,
            "contrast_ratio": round(ratio, 4),
            "aa_normal": aa_norm,
            "aa_large": aa_large,
            "aaa_normal": aaa_norm,
        })

    # 2. Typography scale & heading hierarchy monotonicity
    type_sizes: dict[str, float] = {}
    for tag in ("h1", "h2", "h3", "body", "p"):
        pat = re.compile(rf"(?:^|[}},;\s]){tag}\s*\{{[^}}]*font-size\s*:\s*([^;}}]+)", re.IGNORECASE)
        m = pat.search(combined_css)
        if m:
            px = _parse_font_size_px(m.group(1))
            if px is not None:
                type_sizes[tag] = round(px, 3)

    body_px = type_sizes.get("body", type_sizes.get("p"))
    ordered_levels = [type_sizes[k] for k in ("h1", "h2", "h3") if k in type_sizes]
    if body_px is not None:
        ordered_levels.append(body_px)
    heading_monotonic = all(ordered_levels[i] > ordered_levels[i + 1] for i in range(len(ordered_levels) - 1)) if len(ordered_levels) >= 2 else True
    scale_ratio = round(type_sizes["h1"] / body_px, 4) if ("h1" in type_sizes and body_px and body_px > 0) else None

    # 3. AI-Slop Tells & Accessibility / Hygiene Findings
    findings: list[dict[str, Any]] = []
    remediations: list[str] = []
    penalty = 0.0

    if aa_fails > 0:
        pen = min(35.0, 15.0 * aa_fails)
        penalty += pen
        findings.append({
            "code": "WCAG_AA_CONTRAST_FAILURE",
            "severity": "HIGH",
            "count": aa_fails,
            "detail": f"{aa_fails} color pair(s) fall below WCAG 2.1 AA 4.5:1 normal-text contrast.",
        })
        remediations.append("Darken foreground text or lighten background surfaces until all text pairs meet >= 4.5:1 WCAG AA contrast.")

    if not heading_monotonic:
        penalty += 12.0
        findings.append({
            "code": "NON_MONOTONIC_TYPOGRAPHY",
            "severity": "MEDIUM",
            "sizes_px": type_sizes,
            "detail": "Heading hierarchy violates strict h1 > h2 > h3 > body size monotonicity.",
        })
        remediations.append("Enforce a monotonic modular type scale (e.g., h1=32px, h2=22px, h3=18px, body=16px).")

    if body_px is not None and body_px < 14.0:
        penalty += 8.0
        findings.append({
            "code": "UNDERSIZED_BODY_COPY",
            "severity": "MEDIUM",
            "body_px": body_px,
            "detail": f"Body font size {body_px}px is below 14px readability floor.",
        })
        remediations.append("Increase base body copy font-size to at least 15px-16px.")

    # Purple/indigo/violet cliché gradient tell
    grad_blocks = re.findall(r"(?:linear|radial|conic)-gradient\([^)]+\)", combined_css + "\n" + html_src, re.IGNORECASE)
    purple_grad_hits = 0
    for gb in grad_blocks:
        low_gb = gb.lower()
        if any(hx in low_gb for hx in _SLOP_PURPLE_HEX) or any(w in low_gb for w in ("indigo", "violet", "purple")):
            purple_grad_hits += 1
    if purple_grad_hits > 0:
        penalty += 15.0
        findings.append({
            "code": "PURPLE_GRADIENT_SLOP",
            "severity": "MEDIUM",
            "count": purple_grad_hits,
            "detail": "Detected cliché purple/indigo/violet gradient background.",
        })
        remediations.append("Replace generic purple/indigo gradients with restrained editorial neutrals and a purposeful single accent color.")

    # Excessive emoji density in headers
    header_texts = re.findall(r"<(?:h[1-4]|header|button)[^>]*>(.*?)</(?:h[1-4]|header|button)>", html_src, re.IGNORECASE | re.DOTALL)
    header_emojis = sum(_count_emojis(t) for t in header_texts)
    if header_emojis >= 2:
        penalty += 12.0
        findings.append({
            "code": "EXCESSIVE_HEADER_EMOJIS",
            "severity": "MEDIUM",
            "count": header_emojis,
            "detail": f"Detected {header_emojis} emojis inside headings/headers/buttons.",
        })
        remediations.append("Remove decorative emojis from headings and interactive controls; use clear typography or crisp vector icons.")

    # Buzzword copy detection
    plain_text = re.sub(r"<style[^>]*>.*?</style>", " ", html_src, flags=re.IGNORECASE | re.DOTALL)
    plain_text = re.sub(r"<script[^>]*>.*?</script>", " ", plain_text, flags=re.IGNORECASE | re.DOTALL)
    plain_text = re.sub(r"<[^>]+>", " ", plain_text)
    buzz_hits = [name for name, pat in _BUZZWORD_PATTERNS if pat.search(plain_text)]
    if buzz_hits:
        penalty += min(16.0, 4.0 * len(buzz_hits))
        findings.append({
            "code": "GENERIC_BUZZWORD_COPY",
            "severity": "MEDIUM",
            "matched_terms": buzz_hits,
            "detail": f"Detected {len(buzz_hits)} generic marketing buzzword cliché(s).",
        })
        remediations.append("Replace vague hype copy with concrete metrics, domain terminology, and concise factual labels.")

    # Missing viewport / focus styles when HTML document provided
    has_head_or_doc = bool(re.search(r"<(?:html|head|body)\b", html_src, re.IGNORECASE))
    if has_head_or_doc and not re.search(r'<meta[^>]+name=["\']viewport["\']', html_src, re.IGNORECASE):
        penalty += 6.0
        findings.append({
            "code": "MISSING_RESPONSIVE_VIEWPORT",
            "severity": "MEDIUM",
            "detail": "Document is missing <meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">.",
        })
        remediations.append("Add a responsive viewport meta tag inside <head>.")

    if combined_css.strip() and not re.search(r":focus(?:-visible)?\b", combined_css, re.IGNORECASE):
        penalty += 8.0
        findings.append({
            "code": "MISSING_FOCUS_STYLES",
            "severity": "HIGH",
            "detail": "Stylesheet defines no :focus or :focus-visible keyboard accessibility indicator.",
        })
        remediations.append("Add explicit :focus-visible outline styles for keyboard navigation.")

    # Inline event handlers
    inline_handlers = _INLINE_HANDLER_RE.findall(html_src)
    if inline_handlers:
        penalty += 15.0
        findings.append({
            "code": "UNESCAPED_INLINE_HANDLERS",
            "severity": "HIGH",
            "count": len(inline_handlers),
            "detail": f"Detected {len(inline_handlers)} inline HTML event handler attribute(s).",
        })
        remediations.append("Remove inline on*= HTML attributes and bind events via addEventListener or static HTML controls.")

    # Excessive nested card borders
    card_border_hits = len(re.findall(r"class=[\"'][^\"']*\bcard\b", html_src, re.IGNORECASE))
    nested_card_pattern = bool(re.search(r'<[^>]*class=["\'][^"\']*\bcard\b[^>]*>.*?<[^>]*class=["\'][^"\']*\bcard\b', html_src, re.IGNORECASE | re.DOTALL))
    if nested_card_pattern and card_border_hits >= 4:
        penalty += 6.0
        findings.append({
            "code": "NESTED_CARD_BORDER_BLOAT",
            "severity": "LOW",
            "card_count": card_border_hits,
            "detail": "Detected excessive nested bordered cards creating visual box clutter.",
        })
        remediations.append("Flatten nested card containers using whitespace, alignment, and subtle dividers.")

    score = max(0.0, min(100.0, 100.0 - penalty))
    if score >= 85.0:
        grade = "A"
    elif score >= 70.0:
        grade = "B"
    elif score >= 55.0:
        grade = "C"
    elif score >= 40.0:
        grade = "D"
    else:
        grade = "F"

    min_ratio = min((e["contrast_ratio"] for e in wcag_entries), default=None)
    return {
        "design_taste_score": round(score, 2),
        "grade": grade,
        "wcag_report": {
            "pairs_checked": len(wcag_entries),
            "aa_pass_count": sum(1 for e in wcag_entries if e["aa_normal"]),
            "aa_fail_count": aa_fails,
            "aaa_pass_count": sum(1 for e in wcag_entries if e["aaa_normal"]),
            "min_contrast_ratio": min_ratio,
            "entries": wcag_entries,
        },
        "typography_report": {
            "detected_sizes_px": type_sizes,
            "heading_hierarchy_monotonic": heading_monotonic,
            "h1_to_body_scale_ratio": scale_ratio,
        },
        "slop_finding_codes": [f["code"] for f in findings],
        "slop_findings": findings,
        "remediation_fixes": remediations,
    }


def run_self_cert() -> dict[str, Any]:
    # 1. A2UI offline compilation + XSS escaping & injection rejection
    r_a2ui = _compile_a2ui_surface({
        "surface_id": "cert_surface_01",
        "title": "Latency & Throughput <Report>",
        "theme": "editorial_light",
        "components": [
            {"type": "metric_card", "label": "Speedup", "value": "3.4x", "delta": "+240%"},
            {"type": "comparison_table", "title": "Strides", "columns": ["Stride", "Tok/s"], "rows": [["s=1", "22.8"], ["s=2", "43.1"]]},
            {"type": "tabs", "tabs": [{"id": "t1", "label": "Summary", "body": "Zero CDN."}, {"id": "t2", "label": "Notes", "body": "Offline safe."}]},
        ],
    })
    xss_rejected = False
    try:
        _compile_a2ui_surface({
            "surface_id": "bad_surface",
            "title": "Test",
            "components": [{"type": "callout", "heading": "Hi", "body": "<script>alert(1)</script>"}],
        })
    except ValueError:
        xss_rejected = True

    handler_rejected = False
    try:
        _compile_a2ui_surface({
            "surface_id": "bad_surface_2",
            "title": "Test",
            "components": [{"type": "callout", "heading": "onclick=alert(1)", "body": "x"}],
        })
    except ValueError:
        handler_rejected = True

    # 2. Research-Visuals SVG: Pareto + Cutaway Diagram with ElementTree & zero overlaps
    r_pareto = _render_research_visuals_svg({
        "chart_type": "pareto",
        "title": "Latency vs Accuracy Frontier",
        "x_label": "Latency (ms)",
        "y_label": "Accuracy (%)",
        "minimize_x": True,
        "minimize_y": False,
        "points": [
            {"x": 10.0, "y": 80.0, "label": "Model-A"},
            {"x": 20.0, "y": 88.0, "label": "Model-B"},
            {"x": 25.0, "y": 84.0, "label": "Dominated-C"},
            {"x": 35.0, "y": 93.0, "label": "Model-D"},
        ],
    })
    r_cutaway = _render_research_visuals_svg({
        "chart_type": "cutaway_diagram",
        "title": "Thermal Stack Cross-Section",
        "callouts": [
            {"label": "Fin Array", "target_x_frac": 0.2, "target_y_frac": 0.15, "side": "left"},
            {"label": "Spreader", "target_x_frac": 0.2, "target_y_frac": 0.18, "side": "left"},
            {"label": "TIM Layer", "target_x_frac": 0.2, "target_y_frac": 0.21, "side": "left"},
            {"label": "Silicon Die", "target_x_frac": 0.8, "target_y_frac": 0.65, "side": "right"},
        ],
    })

    # 3. Anti-Slop Design Linter: clean page vs purple-gradient emoji-stuffed low-contrast slop page
    clean_html = (
        '<!DOCTYPE html><html><head><meta name="viewport" content="width=device-width, initial-scale=1" />'
        "<style>body{color:#111827;background-color:#ffffff;font-size:16px;}h1{font-size:36px;}h2{font-size:24px;}h3{font-size:18px;}"
        ":focus-visible{outline:2px solid #0f766e;}</style></head>"
        "<body><h1>Deterministic Roofline Benchmark</h1><h2>Measured Results</h2><p>Exact hardware telemetry.</p></body></html>"
    )
    slop_html = (
        "<!DOCTYPE html><html><head>"
        "<style>body{color:#9ca3af;background-color:#f3f4f6;font-size:12px;"
        "background:linear-gradient(135deg,#6366f1,#a855f7);}h1{font-size:20px;}h2{font-size:24px;}</style></head>"
        '<body><h1 onclick="go()">🚀✨🔥 Revolutionize & Unleash Seamless Game-changing AI!</h1>'
        "<p>Elevate your workflow today.</p></body></html>"
    )
    r_clean = _lint_anti_slop_design({"html": clean_html, "palette": [["#111827", "#ffffff"]]})
    r_slop = _lint_anti_slop_design({"html": slop_html, "palette": [["#9ca3af", "#f3f4f6"]]})

    slop_codes = set(r_slop["slop_finding_codes"])
    checks = {
        "a2ui_offline_escaped_and_blocks_xss": (
            r_a2ui["offline_self_contained"] is True
            and r_a2ui["external_url_count"] == 0
            and "&lt;Report&gt;" in r_a2ui["html_document"]
            and xss_rejected
            and handler_rejected
        ),
        "svg_pareto_and_cutaway_valid_zero_overlaps": (
            r_pareto["xml_well_formed"] is True
            and r_pareto["label_overlaps"] == 0
            and r_pareto["pareto_frontier_indices"] == [0, 1, 3]
            and r_cutaway["xml_well_formed"] is True
            and r_cutaway["label_overlaps"] == 0
        ),
        "anti_slop_separates_clean_and_slop": (
            r_clean["design_taste_score"] >= 95.0
            and r_slop["design_taste_score"] <= 35.0
            and {
                "WCAG_AA_CONTRAST_FAILURE",
                "PURPLE_GRADIENT_SLOP",
                "EXCESSIVE_HEADER_EMOJIS",
                "GENERIC_BUZZWORD_COPY",
                "NON_MONOTONIC_TYPOGRAPHY",
                "UNESCAPED_INLINE_HANDLERS",
            }.issubset(slop_codes)
        ),
    }

    return {
        "checks": checks,
        "all_passed": all(checks.values()),
        "checks_passed": sum(1 for v in checks.values() if v),
        "checks_total": len(checks),
        "evidence": {
            "a2ui_component_count": r_a2ui["component_count"],
            "pareto_frontier_indices": r_pareto["pareto_frontier_indices"],
            "cutaway_label_overlaps": r_cutaway["label_overlaps"],
            "clean_design_score": r_clean["design_taste_score"],
            "slop_design_score": r_slop["design_taste_score"],
            "slop_codes_caught": r_slop["slop_finding_codes"],
        },
    }


OPENAI_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": ENGINE_ID,
        "description": (
            "Google A2UI offline zero-CDN XSS-safe compiler, Research-Visuals 2x SVG chart "
            "& cutaway renderer with zero-overlap check, and Anti-Slop WCAG 2.1 design linter."
        ),
        "parameters": {
            "type": "object",
            "required": ["action", "params"],
            "additionalProperties": False,
            "properties": {
                "action": {"type": "string", "enum": list(_ACTIONS)},
                "params": {
                    "type": "object",
                    "description": "Action-specific parameter object (empty object {} for self_cert).",
                },
            },
        },
    },
}


def _execute(action: str, params: dict[str, Any]) -> dict[str, Any]:
    if action not in _ACTIONS:
        raise ValueError(f"Unknown action {action!r}. Valid actions: {list(_ACTIONS)}")
    _validate_finite_json(params)
    if action == "self_cert":
        if params:
            raise ValueError("self_cert takes no parameters")
        return run_self_cert()
    if action == "compile_a2ui_surface":
        return _compile_a2ui_surface(params)
    if action == "render_research_visuals_svg":
        return _render_research_visuals_svg(params)
    return _lint_anti_slop_design(params)


def dispatch(payload: Any = None, extra_payload: Any = None) -> dict[str, Any]:
    """Unified fail-closed ExoCore dispatcher supporting single payload dict or (action, params)."""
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

        raw_result = _execute(action, params)
        result = _sanitize_json(raw_result)
        digest = _digest(result)
        return {
            "ok": bool(result.get("all_passed", True)),
            "action": action,
            "base_weight_mutation": 0.0,
            "core_diff": 0.0,
            "hard_override_triggered": False,
            "result": result,
            "result_sha256": digest,
        }
    except (ValueError, TypeError, OverflowError, RecursionError, ZeroDivisionError) as error:
        return {"ok": False, "error": str(error)}
