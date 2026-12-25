"""ExoCore Wave-107 Pack 6: OpenPE KiCad-10 EDA + Sculta Watertight 3D Manifold Pipe + TensorAxiom Multi-Physics Surrogate.

Clean-room pure Python 3.13+ stdlib + NumPy deterministic engine implementing:
  1. `parse_and_audit_kicad10`: Pure-stdlib S-expression parser & emitter for KiCad 10
     .kicad_pcb/.kicad_sch, IPC-2221 trace ampacity & min-width solver, copper DC/AC
     skin-depth & Dowell resistance, planar partial self-inductance, loop switching
     overshoot V_spike = L * dI/dt, and EMC/PI DRC checks.
  2. `compile_sculta_manifold_pipe`: Declarative 3D CAD pipe compiler (box, cylinder,
     prism, translate, rotate_z, scale, chamfer_top, select_faces) building closed
     NumPy triangle meshes with divergence-theorem signed volume, surface area, exact
     half-edge watertight manifold check, Euler characteristic V-E+F == 2, and
     transactional automatic rollback on degenerate/non-manifold operations.
  3. `verify_tensoraxiom_multiphysics`: 12-domain parametric physics surrogate verifier
     (thermal_chip_heatsink, aero_body_drag, structural_cantilever, em_trace_loss,
     fluid_channel, plus 7 additional physical domains) with finite-difference design
     sensitivities and one-step constrained optimization recommendations.
  4. `self_cert`: Non-vacuous deterministic invariant verification across all 3 actions.

Copyright (c) 2026 Lazarus Lab AI. MIT License.
"""
from __future__ import annotations

import hashlib
import json
import math
from typing import Any

import numpy as np

ENGINE_ID = "openpe_kicad_sculta_physics"
_ACTIONS = (
    "parse_and_audit_kicad10",
    "compile_sculta_manifold_pipe",
    "verify_tensoraxiom_multiphysics",
    "self_cert",
)

SUPPORTED_12_DOMAINS: tuple[str, ...] = (
    "thermal_chip_heatsink",
    "aero_body_drag",
    "structural_cantilever",
    "em_trace_loss",
    "fluid_channel",
    "acoustic_helmholtz",
    "battery_electrothermal",
    "optical_thin_film",
    "piezo_actuator",
    "rotor_dynamics",
    "magnetic_core_loss",
    "radiative_enclosure",
)

_MU0 = 4.0 * math.pi * 1e-7
_SIGMA_SB = 5.670374419e-8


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


def _get_float(
    params: dict[str, Any],
    key: str,
    default: float,
    *,
    min_val: float | None = None,
    max_val: float | None = None,
    strictly_positive: bool = False,
) -> float:
    if key not in params:
        val = float(default)
    else:
        raw = params[key]
        if type(raw) not in (int, float):
            raise ValueError(f"Parameter {key!r} must be a finite number")
        val = float(raw)
    if not math.isfinite(val):
        raise ValueError(f"Parameter {key!r} must be finite")
    if strictly_positive and val <= 0.0:
        raise ValueError(f"Parameter {key!r} must be > 0")
    if min_val is not None and val < min_val:
        raise ValueError(f"Parameter {key!r} must be >= {min_val}")
    if max_val is not None and val > max_val:
        raise ValueError(f"Parameter {key!r} must be <= {max_val}")
    return val


def _get_int(
    params: dict[str, Any],
    key: str,
    default: int,
    *,
    min_val: int | None = None,
    max_val: int | None = None,
) -> int:
    if key not in params:
        val = default
    else:
        raw = params[key]
        if type(raw) is not int:
            raise ValueError(f"Parameter {key!r} must be an integer")
        val = raw
    if min_val is not None and val < min_val:
        raise ValueError(f"Parameter {key!r} must be >= {min_val}")
    if max_val is not None and val > max_val:
        raise ValueError(f"Parameter {key!r} must be <= {max_val}")
    return val


# =============================================================================
# Action 1: OpenPE KiCad-10 S-Expression Parser, Emitter & Power Electronics DRC
# =============================================================================


def _tokenize_sexpr(text: str) -> list[tuple[str, str]]:
    tokens: list[tuple[str, str]] = []
    n = len(text)
    i = 0
    while i < n:
        ch = text[i]
        if ch in " \t\r\n":
            i += 1
            continue
        if ch == ";":
            while i < n and text[i] != "\n":
                i += 1
            continue
        if ch == "(":
            tokens.append(("LPAREN", "("))
            i += 1
            continue
        if ch == ")":
            tokens.append(("RPAREN", ")"))
            i += 1
            continue
        if ch == '"':
            i += 1
            buf: list[str] = []
            closed = False
            while i < n:
                c = text[i]
                if c == "\\":
                    if i + 1 >= n:
                        raise ValueError("Unterminated escape sequence in S-expression string")
                    nxt = text[i + 1]
                    buf.append({"n": "\n", "t": "\t", "r": "\r", '"': '"', "\\": "\\"}.get(nxt, nxt))
                    i += 2
                    continue
                if c == '"':
                    closed = True
                    i += 1
                    break
                buf.append(c)
                i += 1
            if not closed:
                raise ValueError("Unterminated quoted string in S-expression")
            tokens.append(("STR", "".join(buf)))
            continue
        start = i
        while i < n and text[i] not in ' \t\r\n();"':
            i += 1
        tokens.append(("ATOM", text[start:i]))
    return tokens


def _parse_sexpr(text: str) -> list[Any]:
    if not isinstance(text, str) or not text.strip():
        raise ValueError("S-expression input must be a non-empty string")
    if len(text) > 512_000:
        raise ValueError("S-expression input exceeds 512 KiB safety bound")
    tokens = _tokenize_sexpr(text)
    if not tokens or tokens[0][0] != "LPAREN":
        raise ValueError("S-expression must begin with '('")

    stack: list[list[Any]] = []
    root: list[Any] | None = None
    for idx, (kind, val) in enumerate(tokens):
        if kind == "LPAREN":
            node: list[Any] = []
            if stack:
                stack[-1].append(node)
            stack.append(node)
        elif kind == "RPAREN":
            if not stack:
                raise ValueError("Unexpected closing ')' in S-expression")
            done = stack.pop()
            if not stack:
                root = done
                if idx != len(tokens) - 1:
                    raise ValueError("Trailing tokens after top-level S-expression")
        else:
            if not stack:
                raise ValueError("Atom outside top-level S-expression list")
            stack[-1].append(val)
    if stack or root is None:
        raise ValueError("Unclosed '(' in S-expression")
    return root


def _sexpr_quote(val: str) -> str:
    escaped = val.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def _emit_kicad10_pcb(spec: dict[str, Any]) -> str:
    board_name = str(spec.get("board_name", "openpe_buck_stage")).strip() or "openpe_buck_stage"
    nets = spec.get("nets", [(0, ""), (1, "VIN_48V"), (2, "SW_NODE"), (3, "GND")])
    segments = spec.get("segments", [])
    vias = spec.get("vias", [])
    components = spec.get("components", [])

    lines = [
        "(kicad_pcb",
        "  (version 20250101)",
        '  (generator "exocore_openpe")',
        f"  (general (thickness 1.6) (title {_sexpr_quote(board_name)}))",
    ]
    for net_id, net_name in nets:
        lines.append(f"  (net {int(net_id)} {_sexpr_quote(str(net_name))})")
    for comp in components:
        fp_name = str(comp.get("footprint", "Package_TO_SOT_SMD:PowerPAK_SO-8"))
        ref = str(comp.get("ref", "Q1"))
        layer = str(comp.get("layer", "F.Cu"))
        x = float(comp.get("x", 0.0))
        y = float(comp.get("y", 0.0))
        lines.append(
            f"  (footprint {_sexpr_quote(fp_name)} (layer {_sexpr_quote(layer)}) "
            f"(at {x:.4f} {y:.4f}) (property \"Reference\" {_sexpr_quote(ref)}))"
        )
    for seg in segments:
        x1, y1 = float(seg["x1"]), float(seg["y1"])
        x2, y2 = float(seg["x2"]), float(seg["y2"])
        w = float(seg["width"])
        layer = str(seg.get("layer", "F.Cu"))
        net = int(seg.get("net", 1))
        lines.append(
            f"  (segment (start {x1:.4f} {y1:.4f}) (end {x2:.4f} {y2:.4f}) "
            f"(width {w:.4f}) (layer {_sexpr_quote(layer)}) (net {net}))"
        )
    for via in vias:
        x, y = float(via["x"]), float(via["y"])
        size = float(via.get("size", 0.8))
        drill = float(via.get("drill", 0.4))
        net = int(via.get("net", 1))
        lines.append(
            f'  (via (at {x:.4f} {y:.4f}) (size {size:.4f}) (drill {drill:.4f}) (layers "F.Cu" "B.Cu") (net {net}))'
        )
    lines.append(")")
    return "\n".join(lines)


def _find_sub(node: list[Any], head: str) -> list[Any] | None:
    for child in node[1:]:
        if isinstance(child, list) and child and child[0] == head:
            return child
    return None


def _parse_float_atom(atom: Any, label: str) -> float:
    try:
        val = float(atom)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"Expected numeric value for {label}, got {atom!r}") from exc
    if not math.isfinite(val):
        raise ValueError(f"Non-finite numeric value for {label}")
    return val


def _segment_distance_2d(
    ax1: float, ay1: float, ax2: float, ay2: float,
    bx1: float, by1: float, bx2: float, by2: float,
) -> float:
    def pt_seg_dist(px: float, py: float, x1: float, y1: float, x2: float, y2: float) -> float:
        dx, dy = x2 - x1, y2 - y1
        l2 = dx * dx + dy * dy
        if l2 <= 1e-18:
            return math.hypot(px - x1, py - y1)
        t = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / l2))
        return math.hypot(px - (x1 + t * dx), py - (y1 + t * dy))

    def ccw(p1x: float, p1y: float, p2x: float, p2y: float, p3x: float, p3y: float) -> float:
        return (p2x - p1x) * (p3y - p1y) - (p2y - p1y) * (p3x - p1x)

    d1 = ccw(ax1, ay1, ax2, ay2, bx1, by1)
    d2 = ccw(ax1, ay1, ax2, ay2, bx2, by2)
    d3 = ccw(bx1, by1, bx2, by2, ax1, ay1)
    d4 = ccw(bx1, by1, bx2, by2, ax2, ay2)
    if ((d1 > 0 and d2 < 0) or (d1 < 0 and d2 > 0)) and ((d3 > 0 and d4 < 0) or (d3 < 0 and d4 > 0)):
        return 0.0
    return min(
        pt_seg_dist(ax1, ay1, bx1, by1, bx2, by2),
        pt_seg_dist(ax2, ay2, bx1, by1, bx2, by2),
        pt_seg_dist(bx1, by1, ax1, ay1, ax2, ay2),
        pt_seg_dist(bx2, by2, ax1, ay1, ax2, ay2),
    )


def _dowell_ac_factor(thickness_m: float, skin_depth_m: float) -> float:
    xi = thickness_m / (2.0 * max(skin_depth_m, 1e-12))
    if xi < 1e-3:
        return 1.0 + (4.0 / 45.0) * (xi ** 4)
    if xi > 25.0:
        return xi
    two_xi = 2.0 * xi
    denom = math.cosh(two_xi) - math.cos(two_xi)
    if denom <= 1e-18:
        return 1.0
    return xi * (math.sinh(two_xi) + math.sin(two_xi)) / denom


def _ipc2221_calc(current_amps: float, copper_oz: float, delta_t_c: float, external: bool) -> tuple[float, float]:
    k_val = 0.048 if external else 0.024
    t_mil = copper_oz * 1.378
    area_req_mil2 = (current_amps / (k_val * (delta_t_c ** 0.44))) ** (1.0 / 0.725)
    min_width_mm = (area_req_mil2 / t_mil) * 0.0254
    return min_width_mm, area_req_mil2


def _ipc2221_ampacity(width_mm: float, copper_oz: float, delta_t_c: float, external: bool) -> float:
    k_val = 0.048 if external else 0.024
    t_mil = copper_oz * 1.378
    w_mil = width_mm / 0.0254
    area_mil2 = max(w_mil * t_mil, 1e-9)
    return k_val * (delta_t_c ** 0.44) * (area_mil2 ** 0.725)


def _default_kicad_spec() -> dict[str, Any]:
    return {
        "board_name": "openpe_gan_buck_48v",
        "nets": [(0, ""), (1, "VIN_48V"), (2, "SW_NODE"), (3, "GND")],
        "components": [
            {"footprint": "Power_GaN:EPC2065", "ref": "Q1", "layer": "F.Cu", "x": 10.0, "y": 10.0},
            {"footprint": "Inductor_SMD:IHLP4040", "ref": "L1", "layer": "F.Cu", "x": 30.0, "y": 10.0},
        ],
        "segments": [
            {"x1": 10.0, "y1": 10.0, "x2": 30.0, "y2": 10.0, "width": 2.5, "layer": "F.Cu", "net": 2},
            {"x1": 30.0, "y1": 10.0, "x2": 30.0, "y2": 22.0, "width": 2.5, "layer": "F.Cu", "net": 2},
            {"x1": 10.0, "y1": 14.0, "x2": 30.0, "y2": 14.0, "width": 3.0, "layer": "F.Cu", "net": 3},
        ],
        "vias": [
            {"x": 30.0, "y": 22.0, "size": 0.9, "drill": 0.45, "net": 2},
        ],
    }


def _parse_and_audit_kicad10(params: dict[str, Any]) -> dict[str, Any]:
    allowed = {
        "sexpr_text",
        "generate_spec",
        "current_amps",
        "copper_oz",
        "delta_t_c",
        "ambient_temp_c",
        "switching_freq_hz",
        "di_dt_amps_per_us",
        "min_clearance_mm",
        "max_v_spike_v",
        "max_loop_inductance_nh",
        "emit_sexpr",
    }
    _check_allowed_keys(params, allowed, "parse_and_audit_kicad10")

    current_amps = _get_float(params, "current_amps", 8.0, strictly_positive=True, max_val=1000.0)
    copper_oz = _get_float(params, "copper_oz", 1.0, strictly_positive=True, max_val=20.0)
    delta_t_c = _get_float(params, "delta_t_c", 20.0, strictly_positive=True, max_val=150.0)
    ambient_temp_c = _get_float(params, "ambient_temp_c", 25.0, min_val=-55.0, max_val=125.0)
    switching_freq_hz = _get_float(params, "switching_freq_hz", 250_000.0, strictly_positive=True, max_val=1e9)
    di_dt_a_us = _get_float(params, "di_dt_amps_per_us", 120.0, min_val=0.0, max_val=1e5)
    min_clearance_mm = _get_float(params, "min_clearance_mm", 0.25, strictly_positive=True, max_val=20.0)
    max_v_spike_v = _get_float(params, "max_v_spike_v", 5.0, strictly_positive=True, max_val=500.0)
    max_loop_nh = _get_float(params, "max_loop_inductance_nh", 25.0, strictly_positive=True, max_val=5000.0)
    emit_sexpr = params.get("emit_sexpr", False)
    if type(emit_sexpr) is not bool:
        raise ValueError("Parameter 'emit_sexpr' must be a boolean")

    emitted_text: str | None = None
    if "sexpr_text" in params:
        sexpr_text = params["sexpr_text"]
        if type(sexpr_text) is not str:
            raise ValueError("Parameter 'sexpr_text' must be a string")
    elif "generate_spec" in params:
        gen_spec = params["generate_spec"]
        if not isinstance(gen_spec, dict):
            raise ValueError("Parameter 'generate_spec' must be an object")
        sexpr_text = _emit_kicad10_pcb(gen_spec)
        emitted_text = sexpr_text
    else:
        sexpr_text = _emit_kicad10_pcb(_default_kicad_spec())
        if emit_sexpr:
            emitted_text = sexpr_text

    ast_root = _parse_sexpr(sexpr_text)
    doc_kind = str(ast_root[0]) if ast_root else ""
    if doc_kind not in ("kicad_pcb", "kicad_sch"):
        raise ValueError(f"Unsupported KiCad 10 root form {doc_kind!r}; expected 'kicad_pcb' or 'kicad_sch'")

    t_op = ambient_temp_c + delta_t_c
    rho_cu = 1.68e-8 * (1.0 + 0.00393 * (t_op - 20.0))
    t_mm = copper_oz * 1.378 * 0.0254
    t_m = t_mm * 1e-3
    skin_depth_m = math.sqrt(rho_cu / (math.pi * switching_freq_hz * _MU0))
    ac_factor = _dowell_ac_factor(t_m, skin_depth_m)

    ext_min_w_mm, ext_req_mil2 = _ipc2221_calc(current_amps, copper_oz, delta_t_c, external=True)
    int_min_w_mm, int_req_mil2 = _ipc2221_calc(current_amps, copper_oz, delta_t_c, external=False)

    segments: list[dict[str, Any]] = []
    vias: list[dict[str, Any]] = []
    components: list[dict[str, Any]] = []
    nets_map: dict[int, str] = {}

    for child in ast_root[1:]:
        if not isinstance(child, list) or not child:
            continue
        tag = child[0]
        if tag == "net" and len(child) >= 3:
            nets_map[int(_parse_float_atom(child[1], "net.id"))] = str(child[2])
        elif tag == "segment":
            st = _find_sub(child, "start")
            en = _find_sub(child, "end")
            wd = _find_sub(child, "width")
            ly = _find_sub(child, "layer")
            nt = _find_sub(child, "net")
            if not (st and en and wd and ly) or len(st) < 3 or len(en) < 3 or len(wd) < 2 or len(ly) < 2:
                raise ValueError("Malformed KiCad 10 (segment ...) node")
            x1, y1 = _parse_float_atom(st[1], "start.x"), _parse_float_atom(st[2], "start.y")
            x2, y2 = _parse_float_atom(en[1], "end.x"), _parse_float_atom(en[2], "end.y")
            width_mm = _parse_float_atom(wd[1], "segment.width")
            if width_mm <= 0.0:
                raise ValueError("Segment width must be > 0")
            layer = str(ly[1])
            net_id = int(_parse_float_atom(nt[1], "segment.net")) if (nt and len(nt) >= 2) else 0
            length_mm = math.hypot(x2 - x1, y2 - y1)
            is_external = layer in ("F.Cu", "B.Cu")
            ampacity_a = _ipc2221_ampacity(width_mm, copper_oz, delta_t_c, external=is_external)
            req_w = ext_min_w_mm if is_external else int_min_w_mm
            l_m = length_mm * 1e-3
            w_m = width_mm * 1e-3
            r_dc = rho_cu * l_m / max(w_m * t_m, 1e-18)
            r_ac = r_dc * ac_factor
            # Planar rectangular trace partial self-inductance (Grover/Rosa)
            if length_mm > 1e-9:
                arg = max(2.0 * length_mm / max(width_mm + t_mm, 1e-6), 1.0001)
                l_nh = 0.2 * length_mm * (math.log(arg) + 0.5 + 0.2235 * (width_mm + t_mm) / length_mm)
            else:
                l_nh = 0.0
            segments.append({
                "index": len(segments),
                "x1": round(x1, 4),
                "y1": round(y1, 4),
                "x2": round(x2, 4),
                "y2": round(y2, 4),
                "length_mm": round(length_mm, 6),
                "width_mm": round(width_mm, 6),
                "layer": layer,
                "is_external": is_external,
                "net": net_id,
                "ampacity_a": round(ampacity_a, 6),
                "ipc2221_min_width_mm": round(req_w, 6),
                "r_dc_mohm": round(r_dc * 1e3, 6),
                "r_ac_mohm": round(r_ac * 1e3, 6),
                "inductance_nh": round(l_nh, 6),
            })
        elif tag == "via":
            at = _find_sub(child, "at")
            sz = _find_sub(child, "size")
            dr = _find_sub(child, "drill")
            nt = _find_sub(child, "net")
            if not (at and sz) or len(at) < 3 or len(sz) < 2:
                raise ValueError("Malformed KiCad 10 (via ...) node")
            vx, vy = _parse_float_atom(at[1], "via.x"), _parse_float_atom(at[2], "via.y")
            size_mm = _parse_float_atom(sz[1], "via.size")
            drill_mm = _parse_float_atom(dr[1], "via.drill") if (dr and len(dr) >= 2) else 0.5 * size_mm
            net_id = int(_parse_float_atom(nt[1], "via.net")) if (nt and len(nt) >= 2) else 0
            h_mm = 1.6
            via_l_nh = 0.2 * h_mm * (math.log(max(4.0 * h_mm / max(drill_mm, 0.05), 1.0001)) + 1.0)
            vias.append({
                "x": round(vx, 4),
                "y": round(vy, 4),
                "size_mm": round(size_mm, 4),
                "drill_mm": round(drill_mm, 4),
                "net": net_id,
                "inductance_nh": round(via_l_nh, 6),
            })
        elif tag in ("footprint", "symbol"):
            comp_name = str(child[1]) if len(child) >= 2 and isinstance(child[1], str) else "unknown"
            at = _find_sub(child, "at")
            ly = _find_sub(child, "layer")
            components.append({
                "kind": tag,
                "name": comp_name,
                "layer": str(ly[1]) if (ly and len(ly) >= 2) else "F.Cu",
                "at": [
                    round(_parse_float_atom(at[1], "comp.x"), 4),
                    round(_parse_float_atom(at[2], "comp.y"), 4),
                ] if (at and len(at) >= 3) else [0.0, 0.0],
            })
        elif tag == "wire":
            pts = _find_sub(child, "pts")
            if pts and len(pts) >= 3:
                p0, p1 = pts[1], pts[2]
                if isinstance(p0, list) and isinstance(p1, list) and len(p0) >= 3 and len(p1) >= 3:
                    x1, y1 = _parse_float_atom(p0[1], "wire.x1"), _parse_float_atom(p0[2], "wire.y1")
                    x2, y2 = _parse_float_atom(p1[1], "wire.x2"), _parse_float_atom(p1[2], "wire.y2")
                    segments.append({
                        "index": len(segments),
                        "x1": round(x1, 4),
                        "y1": round(y1, 4),
                        "x2": round(x2, 4),
                        "y2": round(y2, 4),
                        "length_mm": round(math.hypot(x2 - x1, y2 - y1), 6),
                        "width_mm": 0.254,
                        "layer": "schematic",
                        "is_external": True,
                        "net": 0,
                        "ampacity_a": round(_ipc2221_ampacity(0.254, copper_oz, delta_t_c, True), 6),
                        "ipc2221_min_width_mm": round(ext_min_w_mm, 6),
                        "r_dc_mohm": 0.0,
                        "r_ac_mohm": 0.0,
                        "inductance_nh": 0.0,
                    })

    # DRC / EMC / PI findings
    drc_findings: list[dict[str, Any]] = []
    for seg in segments:
        if seg["layer"] != "schematic" and seg["ampacity_a"] < current_amps:
            drc_findings.append({
                "code": "CURRENT_DENSITY_EXCEEDED",
                "severity": "ERROR",
                "segment_index": seg["index"],
                "layer": seg["layer"],
                "width_mm": seg["width_mm"],
                "required_min_width_mm": seg["ipc2221_min_width_mm"],
                "ampacity_a": seg["ampacity_a"],
                "requested_current_a": current_amps,
            })

    # Pairwise inter-net clearance check on identical layers
    for i in range(len(segments)):
        si = segments[i]
        if si["layer"] == "schematic":
            continue
        for j in range(i + 1, len(segments)):
            sj = segments[j]
            if sj["layer"] != si["layer"] or sj["net"] == si["net"]:
                continue
            center_dist = _segment_distance_2d(
                si["x1"], si["y1"], si["x2"], si["y2"],
                sj["x1"], sj["y1"], sj["x2"], sj["y2"],
            )
            edge_clearance = center_dist - 0.5 * (si["width_mm"] + sj["width_mm"])
            if edge_clearance < min_clearance_mm:
                drc_findings.append({
                    "code": "CLEARANCE_VIOLATION",
                    "severity": "ERROR",
                    "segments": [si["index"], sj["index"]],
                    "nets": [si["net"], sj["net"]],
                    "layer": si["layer"],
                    "measured_clearance_mm": round(edge_clearance, 6),
                    "min_clearance_mm": min_clearance_mm,
                })

    total_trace_l_nh = sum(s["inductance_nh"] for s in segments)
    total_via_l_nh = sum(v["inductance_nh"] for v in vias)
    total_loop_l_nh = total_trace_l_nh + total_via_l_nh
    v_spike_v = total_loop_l_nh * di_dt_a_us * 1e-3  # nH * (A/us) = 1e-9 * 1e6 = 1e-3 V

    if total_loop_l_nh > max_loop_nh or v_spike_v > max_v_spike_v:
        drc_findings.append({
            "code": "HIGH_LOOP_INDUCTANCE",
            "severity": "WARNING" if v_spike_v <= max_v_spike_v else "ERROR",
            "total_loop_inductance_nh": round(total_loop_l_nh, 6),
            "max_loop_inductance_nh": max_loop_nh,
            "v_spike_v": round(v_spike_v, 6),
            "max_v_spike_v": max_v_spike_v,
        })

    if emit_sexpr and emitted_text is None:
        emitted_text = _emit_kicad10_pcb({
            "board_name": "re_emitted_kicad10",
            "nets": sorted(nets_map.items()) if nets_map else [(0, "")],
            "segments": [
                {
                    "x1": s["x1"], "y1": s["y1"], "x2": s["x2"], "y2": s["y2"],
                    "width": s["width_mm"], "layer": s["layer"], "net": s["net"],
                }
                for s in segments if s["layer"] != "schematic"
            ],
            "vias": [
                {"x": v["x"], "y": v["y"], "size": v["size_mm"], "drill": v["drill_mm"], "net": v["net"]}
                for v in vias
            ],
            "components": [
                {"footprint": c["name"], "ref": f"U{idx+1}", "layer": c["layer"], "x": c["at"][0], "y": c["at"][1]}
                for idx, c in enumerate(components)
            ],
        })

    return {
        "document_kind": doc_kind,
        "segment_count": len(segments),
        "via_count": len(vias),
        "component_count": len(components),
        "ipc2221": {
            "current_amps": current_amps,
            "copper_oz": copper_oz,
            "copper_thickness_um": round(t_mm * 1e3, 4),
            "delta_t_c": delta_t_c,
            "external_min_width_mm": round(ext_min_w_mm, 6),
            "external_req_area_mil2": round(ext_req_mil2, 4),
            "internal_min_width_mm": round(int_min_w_mm, 6),
            "internal_req_area_mil2": round(int_req_mil2, 4),
        },
        "high_freq_physics": {
            "switching_freq_hz": switching_freq_hz,
            "copper_resistivity_ohm_m": rho_cu,
            "skin_depth_um": round(skin_depth_m * 1e6, 6),
            "dowell_ac_resistance_factor": round(ac_factor, 6),
            "total_r_dc_mohm": round(sum(s["r_dc_mohm"] for s in segments), 6),
            "total_r_ac_mohm": round(sum(s["r_ac_mohm"] for s in segments), 6),
            "total_loop_inductance_nh": round(total_loop_l_nh, 6),
            "di_dt_amps_per_us": di_dt_a_us,
            "switching_v_spike_v": round(v_spike_v, 6),
        },
        "segments": segments,
        "vias": vias,
        "components": components,
        "drc_passed": len(drc_findings) == 0,
        "drc_finding_codes": sorted({f["code"] for f in drc_findings}),
        "drc_findings": drc_findings,
        "emitted_sexpr": emitted_text,
    }


# =============================================================================
# Action 2: Sculta Watertight 3D Manifold Pipe Compiler + Automatic Rollback
# =============================================================================


def _make_box_mesh(sx: float, sy: float, sz: float) -> tuple[np.ndarray, np.ndarray]:
    hx, hy, hz = 0.5 * sx, 0.5 * sy, 0.5 * sz
    verts = np.array([
        [-hx, -hy, -hz],  # 0
        [+hx, -hy, -hz],  # 1
        [+hx, +hy, -hz],  # 2
        [-hx, +hy, -hz],  # 3
        [-hx, -hy, +hz],  # 4
        [+hx, -hy, +hz],  # 5
        [+hx, +hy, +hz],  # 6
        [-hx, +hy, +hz],  # 7
    ], dtype=np.float64)
    # Outward counter-clockwise faces
    faces = np.array([
        [0, 2, 1], [0, 3, 2],  # bottom (-z)
        [4, 5, 6], [4, 6, 7],  # top (+z)
        [0, 1, 5], [0, 5, 4],  # -y
        [2, 3, 7], [2, 7, 6],  # +y
        [1, 2, 6], [1, 6, 5],  # +x
        [3, 0, 4], [3, 4, 7],  # -x
    ], dtype=np.int64)
    return verts, faces


def _make_prism_mesh(radius: float, height: float, segments: int) -> tuple[np.ndarray, np.ndarray]:
    hz = 0.5 * height
    angles = np.linspace(0.0, 2.0 * math.pi, segments, endpoint=False)
    xs = radius * np.cos(angles)
    ys = radius * np.sin(angles)

    # Vertices: [bottom_ring (0..n-1), top_ring (n..2n-1), bottom_center (2n), top_center (2n+1)]
    verts = np.zeros((2 * segments + 2, 3), dtype=np.float64)
    verts[:segments, 0] = xs
    verts[:segments, 1] = ys
    verts[:segments, 2] = -hz
    verts[segments:2 * segments, 0] = xs
    verts[segments:2 * segments, 1] = ys
    verts[segments:2 * segments, 2] = +hz
    verts[2 * segments] = [0.0, 0.0, -hz]
    verts[2 * segments + 1] = [0.0, 0.0, +hz]

    b_ctr = 2 * segments
    t_ctr = 2 * segments + 1
    faces: list[list[int]] = []
    for i in range(segments):
        j = (i + 1) % segments
        # Side quad -> 2 outward CCW triangles
        faces.append([i, j, segments + j])
        faces.append([i, segments + j, segments + i])
        # Bottom cap (-z normal)
        faces.append([b_ctr, j, i])
        # Top cap (+z normal)
        faces.append([t_ctr, segments + i, segments + j])
    return verts, np.array(faces, dtype=np.int64)


def _chamfer_top_mesh(verts: np.ndarray, faces: np.ndarray, bevel: float) -> tuple[np.ndarray, np.ndarray]:
    if bevel <= 0.0:
        raise ValueError("chamfer_top bevel must be > 0")
    z_max = float(np.max(verts[:, 2]))
    z_min = float(np.min(verts[:, 2]))
    height = z_max - z_min
    if bevel >= height * 0.95:
        raise ValueError("chamfer_top bevel exceeds mesh height")

    # Identify top-cap triangles whose vertices all lie at z_max
    tol = 1e-7 * max(1.0, height)
    top_v_mask = np.abs(verts[:, 2] - z_max) <= tol
    top_f_mask = np.all(top_v_mask[faces], axis=1)
    if not np.any(top_f_mask):
        raise ValueError("No planar top face found for chamfer_top")

    # Find directed boundary loop of the top cap (edges shared by exactly one top triangle)
    top_faces = faces[top_f_mask]
    side_faces = faces[~top_f_mask]
    edge_counts: dict[tuple[int, int], int] = {}
    for a, b, c in top_faces:
        for u, v in ((int(a), int(b)), (int(b), int(c)), (int(c), int(a))):
            edge_counts[(u, v)] = edge_counts.get((u, v), 0) + 1

    boundary_next: dict[int, int] = {}
    for (u, v), cnt in edge_counts.items():
        if cnt == 1 and (v, u) not in edge_counts:
            boundary_next[u] = v
    if len(boundary_next) < 3:
        raise ValueError("Top cap boundary loop is degenerate")

    # Walk ordered CCW ring
    start_v = min(boundary_next)
    ring: list[int] = [start_v]
    curr = boundary_next[start_v]
    while curr != start_v:
        if curr in ring or curr not in boundary_next:
            raise ValueError("Non-simple top cap boundary for chamfer_top")
        ring.append(curr)
        curr = boundary_next[curr]
    if len(ring) != len(boundary_next):
        raise ValueError("Disconnected top boundary loops not supported by chamfer_top")

    ring_pts = verts[ring]
    center_xy = np.mean(ring_pts[:, :2], axis=0)
    radii = np.linalg.norm(ring_pts[:, :2] - center_xy, axis=1)
    min_radius = float(np.min(radii))
    if bevel >= min_radius * 0.90:
        raise ValueError("chamfer_top bevel would collapse or self-intersect top face")

    # Lower existing boundary ring vertices by `bevel` and create inset upper ring + top center
    new_verts = verts.copy()
    for vid in ring:
        new_verts[vid, 2] -= bevel

    # Remove unused interior top vertices (like old top cap center)
    used_old = sorted(set(side_faces.reshape(-1).tolist()))
    old_to_new = {old_id: new_id for new_id, old_id in enumerate(used_old)}
    compact_verts = new_verts[used_old]
    remapped_side = np.vectorize(old_to_new.get)(side_faces)

    # Create inset upper ring at original z_max + new top center
    inset_ring_coords: list[np.ndarray] = []
    for vid in ring:
        vec = verts[vid, :2] - center_xy
        r = float(np.linalg.norm(vec))
        scale_r = (r - bevel) / max(r, 1e-12)
        pt = np.array([center_xy[0] + vec[0] * scale_r, center_xy[1] + vec[1] * scale_r, z_max], dtype=np.float64)
        inset_ring_coords.append(pt)
    top_center = np.array([center_xy[0], center_xy[1], z_max], dtype=np.float64)

    base_idx = compact_verts.shape[0]
    all_verts = np.vstack([compact_verts, np.array(inset_ring_coords, dtype=np.float64), top_center[None, :]])
    ctr_idx = base_idx + len(ring)

    added_faces: list[list[int]] = []
    n_ring = len(ring)
    for idx in range(n_ring):
        nxt = (idx + 1) % n_ring
        b0 = old_to_new[ring[idx]]
        b1 = old_to_new[ring[nxt]]
        t0 = base_idx + idx
        t1 = base_idx + nxt
        # Bevel band quad
        added_faces.append([b0, b1, t1])
        added_faces.append([b0, t1, t0])
        # New top cap fan
        added_faces.append([ctr_idx, t0, t1])

    all_faces = np.vstack([remapped_side, np.array(added_faces, dtype=np.int64)])
    return all_verts, all_faces


def _verify_manifold(verts: np.ndarray, faces: np.ndarray) -> dict[str, Any]:
    if verts.ndim != 2 or verts.shape[1] != 3 or faces.ndim != 2 or faces.shape[1] != 3:
        raise ValueError("Invalid mesh array dimensions")
    if not np.all(np.isfinite(verts)):
        return {"valid": False, "reason": "non_finite_vertices"}

    n_v = int(verts.shape[0])
    n_f = int(faces.shape[0])
    if n_v < 4 or n_f < 4:
        return {"valid": False, "reason": "insufficient_vertices_or_faces"}

    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    tri_twice_area = np.linalg.norm(cross, axis=1)
    degenerate_faces = int(np.sum(tri_twice_area <= 1e-12))

    # Signed volume via divergence theorem: sum(v0 . (v1 x v2)) / 6
    signed_volume = float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0)
    surface_area = float(0.5 * np.sum(tri_twice_area))

    directed_counts: dict[tuple[int, int], int] = {}
    undirected_set: set[tuple[int, int]] = set()
    used_verts: set[int] = set()
    for a, b, c in faces:
        ia, ib, ic = int(a), int(b), int(c)
        if ia == ib or ib == ic or ic == ia:
            degenerate_faces += 1
        used_verts.update((ia, ib, ic))
        for u, v in ((ia, ib), (ib, ic), (ic, ia)):
            directed_counts[(u, v)] = directed_counts.get((u, v), 0) + 1
            undirected_set.add((u, v) if u < v else (v, u))

    boundary_edges = 0
    non_manifold_edges = 0
    for u, v in undirected_set:
        c_uv = directed_counts.get((u, v), 0)
        c_vu = directed_counts.get((v, u), 0)
        total = c_uv + c_vu
        if total == 1:
            boundary_edges += 1
        elif not (c_uv == 1 and c_vu == 1):
            non_manifold_edges += 1

    v_used = len(used_verts)
    e_count = len(undirected_set)
    euler_chi = v_used - e_count + n_f

    valid = (
        degenerate_faces == 0
        and boundary_edges == 0
        and non_manifold_edges == 0
        and signed_volume > 1e-12
        and surface_area > 1e-12
        and euler_chi == 2
    )
    reason = "ok"
    if degenerate_faces > 0:
        reason = f"degenerate_faces={degenerate_faces}"
    elif signed_volume <= 1e-12:
        reason = f"non_positive_signed_volume={signed_volume:.6g}"
    elif boundary_edges > 0:
        reason = f"open_boundary_edges={boundary_edges}"
    elif non_manifold_edges > 0:
        reason = f"non_manifold_edges={non_manifold_edges}"
    elif euler_chi != 2:
        reason = f"euler_characteristic={euler_chi}_expected_2"

    bbox_min = np.min(verts[sorted(used_verts)], axis=0)
    bbox_max = np.max(verts[sorted(used_verts)], axis=0)
    return {
        "valid": valid,
        "reason": reason,
        "watertight_manifold": valid,
        "vertex_count": v_used,
        "edge_count": e_count,
        "face_count": n_f,
        "euler_characteristic": euler_chi,
        "boundary_edges": boundary_edges,
        "non_manifold_edges": non_manifold_edges,
        "degenerate_faces": degenerate_faces,
        "signed_volume": round(signed_volume, 8),
        "surface_area": round(surface_area, 8),
        "bbox_min": [round(float(x), 6) for x in bbox_min],
        "bbox_max": [round(float(x), 6) for x in bbox_max],
    }


def _select_faces_semantic(verts: np.ndarray, faces: np.ndarray, selector: str) -> dict[str, Any]:
    valid_selectors = {"top", "bottom", "+x", "-x", "+y", "-y", "outer"}
    if selector not in valid_selectors:
        raise ValueError(f"Unknown face selector {selector!r}. Valid selectors: {sorted(valid_selectors)}")
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    norms = np.linalg.norm(cross, axis=1)
    unit_n = cross / np.maximum(norms[:, None], 1e-12)
    areas = 0.5 * norms

    if selector == "top":
        mask = unit_n[:, 2] > 0.9
    elif selector == "bottom":
        mask = unit_n[:, 2] < -0.9
    elif selector == "+x":
        mask = unit_n[:, 0] > 0.9
    elif selector == "-x":
        mask = unit_n[:, 0] < -0.9
    elif selector == "+y":
        mask = unit_n[:, 1] > 0.9
    elif selector == "-y":
        mask = unit_n[:, 1] < -0.9
    else:  # "outer" lateral shell (including chamfers)
        mask = np.abs(unit_n[:, 2]) <= 0.9

    indices = [int(i) for i in np.nonzero(mask)[0]]
    return {
        "selector": selector,
        "selected_face_count": len(indices),
        "selected_face_indices": indices,
        "selected_area": round(float(np.sum(areas[mask])), 8),
    }


def _compile_sculta_manifold_pipe(params: dict[str, Any]) -> dict[str, Any]:
    allowed = {"ops", "include_mesh_arrays"}
    _check_allowed_keys(params, allowed, "compile_sculta_manifold_pipe")

    raw_ops = params.get("ops", [{"op": "box", "size": [2.0, 3.0, 4.0]}])
    if not isinstance(raw_ops, list) or len(raw_ops) == 0:
        raise ValueError("Parameter 'ops' must be a non-empty list of CAD operations")
    if len(raw_ops) > 128:
        raise ValueError("Parameter 'ops' exceeds maximum 128 pipeline steps")
    include_arrays = params.get("include_mesh_arrays", False)
    if type(include_arrays) is not bool:
        raise ValueError("Parameter 'include_mesh_arrays' must be a boolean")

    verts: np.ndarray | None = None
    faces: np.ndarray | None = None
    tx_log: list[dict[str, Any]] = []
    selections: list[dict[str, Any]] = []
    rolled_back = False
    rollback_count = 0

    for step_idx, raw_op in enumerate(raw_ops):
        if not isinstance(raw_op, dict) or type(raw_op.get("op")) is not str:
            raise ValueError(f"ops[{step_idx}] must be an object with string 'op'")
        op_name = raw_op["op"].strip()

        if op_name in ("box", "cylinder", "prism"):
            snap = (verts.copy(), faces.copy()) if (verts is not None and faces is not None) else None
            try:
                if op_name == "box":
                    sz = raw_op.get("size")
                    if isinstance(sz, (list, tuple)) and len(sz) == 3:
                        sx, sy, sz_v = [float(x) for x in sz]
                        if any(type(x) not in (int, float) for x in sz):
                            raise ValueError("box 'size' entries must be numbers")
                    else:
                        sx = _get_float(raw_op, "sx", 1.0)
                        sy = _get_float(raw_op, "sy", 1.0)
                        sz_v = _get_float(raw_op, "sz", 1.0)
                    if sx <= 0.0 or sy <= 0.0 or sz_v <= 0.0:
                        raise ValueError("box dimensions must be strictly positive")
                    cand_v, cand_f = _make_box_mesh(sx, sy, sz_v)
                elif op_name == "cylinder":
                    r = _get_float(raw_op, "radius", 1.0)
                    h = _get_float(raw_op, "height", 2.0)
                    segs = _get_int(raw_op, "segments", 32, min_val=3, max_val=256)
                    if r <= 0.0 or h <= 0.0:
                        raise ValueError("cylinder radius and height must be strictly positive")
                    cand_v, cand_f = _make_prism_mesh(r, h, segs)
                else:
                    sides = _get_int(raw_op, "sides", 6, min_val=3, max_val=64)
                    r = _get_float(raw_op, "radius", 1.0)
                    h = _get_float(raw_op, "height", 2.0)
                    if r <= 0.0 or h <= 0.0:
                        raise ValueError("prism radius and height must be strictly positive")
                    cand_v, cand_f = _make_prism_mesh(r, h, sides)
                check = _verify_manifold(cand_v, cand_f)
                if not check["valid"]:
                    raise ValueError(check["reason"])
                verts, faces = cand_v, cand_f
                tx_log.append({"step": step_idx, "op": op_name, "status": "COMMITTED", "volume": check["signed_volume"]})
            except ValueError as err:
                if snap is None:
                    raise ValueError(f"Initial primitive ops[{step_idx}] ({op_name}) failed: {err}") from err
                verts, faces = snap
                rolled_back = True
                rollback_count += 1
                tx_log.append({"step": step_idx, "op": op_name, "status": "ROLLED_BACK", "reason": str(err)})
            continue

        if verts is None or faces is None:
            raise ValueError(f"Operation {op_name!r} at ops[{step_idx}] requires a prior primitive")

        if op_name == "select_faces":
            selector = raw_op.get("selector")
            if type(selector) is not str:
                raise ValueError("select_faces requires string 'selector'")
            sel = _select_faces_semantic(verts, faces, selector)
            selections.append({"step": step_idx, **sel})
            tx_log.append({
                "step": step_idx,
                "op": op_name,
                "status": "COMMITTED",
                "selector": selector,
                "selected_face_count": sel["selected_face_count"],
            })
            continue

        snap_v, snap_f = verts.copy(), faces.copy()
        try:
            if op_name == "translate":
                off = raw_op.get("offset")
                if not isinstance(off, (list, tuple)) or len(off) != 3 or any(type(x) not in (int, float) for x in off):
                    raise ValueError("translate requires 3-element numeric 'offset'")
                cand_v = verts + np.array([float(x) for x in off], dtype=np.float64)[None, :]
                cand_f = faces.copy()
            elif op_name == "rotate_z":
                angle_deg = _get_float(raw_op, "angle_deg", 0.0, min_val=-36000.0, max_val=36000.0)
                rad = math.radians(angle_deg)
                c, s = math.cos(rad), math.sin(rad)
                rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
                cand_v = verts @ rot.T
                cand_f = faces.copy()
            elif op_name == "scale":
                if "factors" in raw_op:
                    fac = raw_op["factors"]
                    if not isinstance(fac, (list, tuple)) or len(fac) != 3 or any(type(x) not in (int, float) for x in fac):
                        raise ValueError("scale 'factors' must be a 3-element numeric list")
                    fx, fy, fz = float(fac[0]), float(fac[1]), float(fac[2])
                elif "factor" in raw_op:
                    f_raw = raw_op["factor"]
                    if type(f_raw) not in (int, float):
                        raise ValueError("scale 'factor' must be numeric")
                    fx = fy = fz = float(f_raw)
                else:
                    raise ValueError("scale requires 'factors' or 'factor'")
                cand_v = verts * np.array([fx, fy, fz], dtype=np.float64)[None, :]
                cand_f = faces.copy()
            elif op_name == "chamfer_top":
                bevel = _get_float(raw_op, "bevel", 0.1)
                cand_v, cand_f = _chamfer_top_mesh(verts, faces, bevel)
            else:
                raise ValueError(f"Unsupported Sculta op {op_name!r}")

            check = _verify_manifold(cand_v, cand_f)
            if not check["valid"]:
                raise ValueError(check["reason"])
            verts, faces = cand_v, cand_f
            tx_log.append({"step": step_idx, "op": op_name, "status": "COMMITTED", "volume": check["signed_volume"]})
        except ValueError as err:
            verts, faces = snap_v, snap_f
            rolled_back = True
            rollback_count += 1
            tx_log.append({"step": step_idx, "op": op_name, "status": "ROLLED_BACK", "reason": str(err)})

    assert verts is not None and faces is not None
    final_metrics = _verify_manifold(verts, faces)
    out: dict[str, Any] = {
        "op_count": len(raw_ops),
        "rolled_back": rolled_back,
        "rollback_count": rollback_count,
        "transaction_log": tx_log,
        "selections": selections,
        "topology": final_metrics,
    }
    if include_arrays:
        out["vertices"] = [[round(float(c), 6) for c in row] for row in verts.tolist()]
        out["faces"] = faces.tolist()
    return out


# =============================================================================
# Action 3: TensorAxiom 12-Domain Parametric Multi-Physics Surrogate Verifier
# =============================================================================


def _eval_thermal_chip_heatsink(cfg: dict[str, float]) -> dict[str, float]:
    p_w = cfg["power_w"]
    t_amb = cfg["ambient_c"]
    r_jc = cfg["r_jc_c_per_w"]
    r_tim = cfg["r_tim_c_per_w"]
    base_cm2 = cfg["base_area_cm2"]
    n_fins = max(2.0, cfg["fin_count"])
    h_fin = cfg["fin_height_mm"] * 1e-3
    t_fin = cfg["fin_thickness_mm"] * 1e-3
    v_air = cfg["airflow_m_s"]
    k_fin = cfg["k_fin_w_mk"]

    w_base = math.sqrt(base_cm2 * 1e-4)
    l_base = w_base
    gap = max((w_base - n_fins * t_fin) / max(n_fins - 1.0, 1.0), 3e-4)
    d_h = (2.0 * gap * h_fin) / (gap + h_fin)
    nu_air = 1.56e-5
    k_air = 0.0263
    pr_air = 0.71
    re_ch = v_air * d_h / nu_air
    if re_ch < 2300.0:
        # Developing laminar channel flow correlation
        gz = (d_h / max(l_base, 1e-4)) * re_ch * pr_air
        nu_val = 7.54 + (0.03 * gz) / (1.0 + 0.016 * (gz ** (2.0 / 3.0)))
    else:
        nu_val = 0.023 * (re_ch ** 0.8) * (pr_air ** 0.4)
    h_conv = nu_val * k_air / d_h

    m_fin = math.sqrt(2.0 * h_conv / max(k_fin * t_fin, 1e-9))
    m_l = m_fin * h_fin
    eta_f = math.tanh(m_l) / m_l if m_l > 1e-6 else 1.0
    a_fins = n_fins * 2.0 * h_fin * l_base
    a_unfin = max(0.0, w_base * l_base - n_fins * t_fin * l_base)
    a_total = a_fins + a_unfin
    eta_0 = 1.0 - (a_fins / max(a_total, 1e-9)) * (1.0 - eta_f)
    r_conv = 1.0 / max(h_conv * eta_0 * a_total, 1e-9)
    r_total = r_jc + r_tim + r_conv
    t_j = t_amb + p_w * r_total
    return {
        "junction_temp_c": t_j,
        "r_conv_c_per_w": r_conv,
        "r_total_c_per_w": r_total,
        "h_conv_w_m2k": h_conv,
        "fin_efficiency": eta_f,
        "reynolds_channel": re_ch,
        "objective": t_j,
    }


def _eval_aero_body_drag(cfg: dict[str, float]) -> dict[str, float]:
    vel = cfg["velocity_m_s"]
    rho = cfg["air_density_kg_m3"]
    nu = cfg["kinematic_viscosity_m2_s"]
    area = cfg["frontal_area_m2"]
    length = cfg["length_m"]
    fr = cfg["fineness_ratio"]
    taper = cfg["tail_taper_deg"]
    rough_um = cfg["surface_roughness_um"]
    aoa_deg = cfg["aoa_deg"]

    re = max(vel * length / max(nu, 1e-9), 1e3)
    c_f_smooth = 0.074 / (re ** 0.2)
    rough_factor = 1.0 + 0.0025 * rough_um
    c_f = c_f_smooth * rough_factor
    form_factor = 1.0 + 1.5 / (fr ** 1.5) + 7.0 / (fr ** 3)
    # Optimal attached boat-tail taper around 11 deg; steep taper adds separation drag
    c_d_sep = 0.0018 * ((taper - 11.0) ** 2)
    c_l = 0.095 * aoa_deg
    c_d_ind = (c_l ** 2) / (math.pi * 4.5 * 0.82)
    wetted_to_frontal = 2.6 * fr
    c_d = c_f * form_factor * wetted_to_frontal + c_d_sep + c_d_ind
    q_dyn = 0.5 * rho * vel * vel
    drag_force_n = q_dyn * area * c_d
    lift_force_n = q_dyn * area * c_l
    drag_power_w = drag_force_n * vel
    return {
        "cd": c_d,
        "cl": c_l,
        "reynolds": re,
        "drag_force_n": drag_force_n,
        "lift_force_n": lift_force_n,
        "drag_power_w": drag_power_w,
        "objective": c_d,
    }


def _eval_structural_cantilever(cfg: dict[str, float]) -> dict[str, float]:
    f_n = cfg["force_n"]
    length = cfg["length_m"]
    b = cfg["width_m"]
    h = cfg["thickness_m"]
    e_pa = cfg["youngs_modulus_gpa"] * 1e9
    sy_pa = cfg["yield_strength_mpa"] * 1e6

    inertia = b * (h ** 3) / 12.0
    m_max = f_n * length
    sigma_pa = m_max * (0.5 * h) / inertia
    deflection_m = f_n * (length ** 3) / (3.0 * e_pa * inertia)
    sf = sy_pa / max(sigma_pa, 1e-9)
    return {
        "max_bending_stress_mpa": sigma_pa / 1e6,
        "tip_deflection_mm": deflection_m * 1e3,
        "safety_factor": sf,
        "moment_of_inertia_m4": inertia,
        "objective": sigma_pa / 1e6,
    }


def _eval_em_trace_loss(cfg: dict[str, float]) -> dict[str, float]:
    i_rms = cfg["current_rms_a"]
    freq = cfg["freq_hz"]
    l_m = cfg["length_mm"] * 1e-3
    w_m = cfg["width_mm"] * 1e-3
    t_m = cfg["thickness_um"] * 1e-6
    temp_c = cfg["temp_c"]

    rho = 1.68e-8 * (1.0 + 0.00393 * (temp_c - 20.0))
    delta = math.sqrt(rho / (math.pi * freq * _MU0))
    r_dc = rho * l_m / max(w_m * t_m, 1e-18)
    k_ac = _dowell_ac_factor(t_m, delta)
    r_ac = r_dc * k_ac
    p_dc = (i_rms ** 2) * r_dc
    p_total = (i_rms ** 2) * r_ac
    return {
        "r_dc_mohm": r_dc * 1e3,
        "r_ac_mohm": r_ac * 1e3,
        "skin_depth_um": delta * 1e6,
        "p_dc_w": p_dc,
        "p_eddy_excess_w": p_total - p_dc,
        "p_total_w": p_total,
        "objective": p_total,
    }


def _eval_fluid_channel(cfg: dict[str, float]) -> dict[str, float]:
    q_m3_s = cfg["flow_rate_lpm"] / 60000.0
    length = cfg["length_m"]
    diam = cfg["diameter_mm"] * 1e-3
    eps = cfg["roughness_um"] * 1e-6
    rho = cfg["density_kg_m3"]
    mu = cfg["viscosity_pa_s"]

    area = 0.25 * math.pi * diam * diam
    vel = q_m3_s / area
    re = rho * vel * diam / max(mu, 1e-12)
    if re < 2300.0:
        f_darcy = 64.0 / max(re, 1.0)
    else:
        inv_sqrt_f = -1.8 * math.log10(((eps / (3.7 * diam)) ** 1.11) + 6.9 / re)
        f_darcy = 1.0 / (inv_sqrt_f ** 2)
    dp_pa = f_darcy * (length / diam) * 0.5 * rho * vel * vel
    pump_w = dp_pa * q_m3_s
    return {
        "velocity_m_s": vel,
        "reynolds": re,
        "darcy_friction_factor": f_darcy,
        "pressure_drop_kpa": dp_pa / 1e3,
        "pumping_power_w": pump_w,
        "objective": dp_pa / 1e3,
    }


def _eval_aux_domain(domain: str, cfg: dict[str, float]) -> dict[str, float]:
    if domain == "acoustic_helmholtz":
        c0 = cfg["sound_speed_m_s"]
        a_neck = cfg["neck_area_cm2"] * 1e-4
        l_neck = cfg["neck_length_cm"] * 1e-2
        vol = cfg["cavity_volume_l"] * 1e-3
        r_neck = math.sqrt(a_neck / math.pi)
        l_eff = l_neck + 1.7 * r_neck
        f0 = (c0 / (2.0 * math.pi)) * math.sqrt(a_neck / max(vol * l_eff, 1e-12))
        target = cfg["target_freq_hz"]
        err = abs(f0 - target)
        return {"resonance_hz": f0, "target_freq_hz": target, "freq_error_hz": err, "objective": err}
    if domain == "battery_electrothermal":
        i_a = cfg["current_a"]
        r_int = cfg["r_internal_mohm"] * 1e-3
        h_cool = cfg["cooling_w_per_k"]
        t_amb = cfg["ambient_c"]
        q_gen = i_a * i_a * r_int
        t_cell = t_amb + q_gen / max(h_cool, 1e-6)
        return {"heat_gen_w": q_gen, "cell_temp_c": t_cell, "objective": t_cell}
    if domain == "optical_thin_film":
        n0, n1, n2 = 1.0, cfg["film_index"], cfg["substrate_index"]
        d_nm, lam = cfg["thickness_nm"], cfg["wavelength_nm"]
        delta = 2.0 * math.pi * n1 * d_nm / lam
        r01 = (n0 - n1) / (n0 + n1)
        r12 = (n1 - n2) / (n1 + n2)
        num = r01 * r01 + r12 * r12 + 2.0 * r01 * r12 * math.cos(2.0 * delta)
        den = 1.0 + (r01 * r12) ** 2 + 2.0 * r01 * r12 * math.cos(2.0 * delta)
        refl = num / max(den, 1e-12)
        return {"reflectance": refl, "transmittance": 1.0 - refl, "objective": refl}
    if domain == "piezo_actuator":
        d33 = cfg["d33_pm_per_v"] * 1e-12
        volts = cfg["voltage_v"]
        layers = cfg["stack_layers"]
        disp_um = d33 * volts * layers * 1e6
        return {"displacement_um": disp_um, "objective": -disp_um}
    if domain == "rotor_dynamics":
        k_stiff = cfg["stiffness_n_per_m"]
        mass = cfg["mass_kg"]
        rpm = cfg["operating_rpm"]
        crit_rpm = (60.0 / (2.0 * math.pi)) * math.sqrt(k_stiff / max(mass, 1e-9))
        margin = abs(crit_rpm - rpm) / max(rpm, 1.0)
        return {"critical_rpm": crit_rpm, "separation_margin": margin, "objective": -margin}
    if domain == "magnetic_core_loss":
        k_s = cfg["steinmetz_k"]
        f_khz = cfg["freq_khz"]
        b_t = cfg["b_peak_t"]
        vol_cm3 = cfg["core_volume_cm3"]
        pv = k_s * (f_khz ** 1.45) * (b_t ** 2.4)
        loss_w = pv * vol_cm3 * 1e-3
        return {"loss_density_mw_cm3": pv, "core_loss_w": loss_w, "objective": loss_w}
    # radiative_enclosure
    eps1 = cfg["emissivity"]
    area = cfg["area_m2"]
    t_hot = cfg["t_hot_k"]
    t_cold = cfg["t_cold_k"]
    q_rad = eps1 * _SIGMA_SB * area * (t_hot ** 4 - t_cold ** 4)
    return {"radiative_heat_w": q_rad, "objective": -q_rad}


_DOMAIN_SPECS: dict[str, dict[str, Any]] = {
    "thermal_chip_heatsink": {
        "defaults": {
            "power_w": 150.0, "ambient_c": 25.0, "r_jc_c_per_w": 0.12, "r_tim_c_per_w": 0.08,
            "base_area_cm2": 25.0, "fin_count": 20.0, "fin_height_mm": 30.0, "fin_thickness_mm": 1.2,
            "airflow_m_s": 3.0, "k_fin_w_mk": 205.0,
        },
        "design_vars": {
            "fin_height_mm": (10.0, 75.0),
            "fin_count": (8.0, 42.0),
            "airflow_m_s": (1.0, 12.0),
        },
        "eval_fn": _eval_thermal_chip_heatsink,
        "metric_name": "junction_temp_c",
    },
    "aero_body_drag": {
        "defaults": {
            "velocity_m_s": 30.0, "air_density_kg_m3": 1.225, "kinematic_viscosity_m2_s": 1.5e-5,
            "frontal_area_m2": 2.2, "length_m": 4.5, "fineness_ratio": 2.6,
            "tail_taper_deg": 22.0, "surface_roughness_um": 35.0, "aoa_deg": 2.0,
        },
        "design_vars": {
            "fineness_ratio": (1.8, 5.5),
            "tail_taper_deg": (6.0, 30.0),
            "surface_roughness_um": (2.0, 100.0),
        },
        "eval_fn": _eval_aero_body_drag,
        "metric_name": "cd",
    },
    "structural_cantilever": {
        "defaults": {
            "force_n": 500.0, "length_m": 0.40, "width_m": 0.03, "thickness_m": 0.015,
            "youngs_modulus_gpa": 200.0, "yield_strength_mpa": 250.0,
        },
        "design_vars": {
            "thickness_m": (0.005, 0.05),
            "width_m": (0.01, 0.10),
        },
        "eval_fn": _eval_structural_cantilever,
        "metric_name": "max_bending_stress_mpa",
    },
    "em_trace_loss": {
        "defaults": {
            "current_rms_a": 15.0, "freq_hz": 500_000.0, "length_mm": 80.0,
            "width_mm": 2.0, "thickness_um": 35.0, "temp_c": 65.0,
        },
        "design_vars": {
            "width_mm": (0.5, 10.0),
            "thickness_um": (17.5, 140.0),
        },
        "eval_fn": _eval_em_trace_loss,
        "metric_name": "p_total_w",
    },
    "fluid_channel": {
        "defaults": {
            "flow_rate_lpm": 4.0, "length_m": 1.2, "diameter_mm": 8.0,
            "roughness_um": 15.0, "density_kg_m3": 997.0, "viscosity_pa_s": 8.9e-4,
        },
        "design_vars": {
            "diameter_mm": (3.0, 25.0),
            "roughness_um": (1.0, 100.0),
        },
        "eval_fn": _eval_fluid_channel,
        "metric_name": "pressure_drop_kpa",
    },
    "acoustic_helmholtz": {
        "defaults": {"sound_speed_m_s": 343.0, "neck_area_cm2": 4.0, "neck_length_cm": 5.0, "cavity_volume_l": 1.5, "target_freq_hz": 120.0},
        "design_vars": {"neck_length_cm": (1.0, 20.0), "cavity_volume_l": (0.2, 10.0)},
        "eval_fn": lambda c: _eval_aux_domain("acoustic_helmholtz", c),
        "metric_name": "freq_error_hz",
    },
    "battery_electrothermal": {
        "defaults": {"current_a": 40.0, "r_internal_mohm": 12.0, "cooling_w_per_k": 1.2, "ambient_c": 25.0},
        "design_vars": {"cooling_w_per_k": (0.4, 6.0)},
        "eval_fn": lambda c: _eval_aux_domain("battery_electrothermal", c),
        "metric_name": "cell_temp_c",
    },
    "optical_thin_film": {
        "defaults": {"film_index": 1.38, "substrate_index": 1.52, "thickness_nm": 120.0, "wavelength_nm": 550.0},
        "design_vars": {"thickness_nm": (40.0, 220.0)},
        "eval_fn": lambda c: _eval_aux_domain("optical_thin_film", c),
        "metric_name": "reflectance",
    },
    "piezo_actuator": {
        "defaults": {"d33_pm_per_v": 450.0, "voltage_v": 100.0, "stack_layers": 100.0},
        "design_vars": {"voltage_v": (10.0, 200.0), "stack_layers": (20.0, 400.0)},
        "eval_fn": lambda c: _eval_aux_domain("piezo_actuator", c),
        "metric_name": "displacement_um",
    },
    "rotor_dynamics": {
        "defaults": {"stiffness_n_per_m": 1.2e6, "mass_kg": 4.0, "operating_rpm": 4500.0},
        "design_vars": {"stiffness_n_per_m": (2.0e5, 8.0e6)},
        "eval_fn": lambda c: _eval_aux_domain("rotor_dynamics", c),
        "metric_name": "separation_margin",
    },
    "magnetic_core_loss": {
        "defaults": {"steinmetz_k": 0.12, "freq_khz": 100.0, "b_peak_t": 0.18, "core_volume_cm3": 12.0},
        "design_vars": {"b_peak_t": (0.05, 0.35)},
        "eval_fn": lambda c: _eval_aux_domain("magnetic_core_loss", c),
        "metric_name": "core_loss_w",
    },
    "radiative_enclosure": {
        "defaults": {"emissivity": 0.75, "area_m2": 0.08, "t_hot_k": 380.0, "t_cold_k": 300.0},
        "design_vars": {"emissivity": (0.1, 0.98), "area_m2": (0.02, 0.5)},
        "eval_fn": lambda c: _eval_aux_domain("radiative_enclosure", c),
        "metric_name": "radiative_heat_w",
    },
}


def _verify_tensoraxiom_multiphysics(params: dict[str, Any]) -> dict[str, Any]:
    allowed = {"domain", "parameters", "step_fraction"}
    _check_allowed_keys(params, allowed, "verify_tensoraxiom_multiphysics")

    domain = params.get("domain", "thermal_chip_heatsink")
    if type(domain) is not str or domain not in _DOMAIN_SPECS:
        raise ValueError(f"Unsupported domain {domain!r}. Supported 12 domains: {list(SUPPORTED_12_DOMAINS)}")
    step_fraction = _get_float(params, "step_fraction", 0.20, strictly_positive=True, max_val=0.50)

    spec = _DOMAIN_SPECS[domain]
    cfg = dict(spec["defaults"])
    user_p = params.get("parameters", {})
    if not isinstance(user_p, dict):
        raise ValueError("Parameter 'parameters' must be a JSON object")
    unknown_p = sorted(set(user_p) - set(cfg))
    if unknown_p:
        raise ValueError(f"Unknown physics parameter(s) for {domain}: {unknown_p}")
    for k, v in user_p.items():
        if type(v) not in (int, float) or not math.isfinite(float(v)):
            raise ValueError(f"Physics parameter {k!r} must be a finite number")
        val = float(v)
        if k not in ("ambient_c", "aoa_deg") and val <= 0.0:
            raise ValueError(f"Physics parameter {k!r} must be > 0")
        cfg[k] = val

    eval_fn = spec["eval_fn"]
    baseline = eval_fn(cfg)
    base_obj = float(baseline["objective"])

    # Central finite-difference design sensitivities
    sensitivities: dict[str, float] = {}
    proposed_cfg = dict(cfg)
    for var_name, (lo, hi) in spec["design_vars"].items():
        x0 = cfg[var_name]
        h = max(1e-4 * abs(x0), 1e-5 * (hi - lo))
        c_plus = dict(cfg, **{var_name: min(hi, x0 + h)})
        c_minus = dict(cfg, **{var_name: max(lo, x0 - h)})
        dx = c_plus[var_name] - c_minus[var_name]
        grad = (eval_fn(c_plus)["objective"] - eval_fn(c_minus)["objective"]) / max(dx, 1e-12)
        sensitivities[var_name] = round(float(grad), 8)
        # Move opposite gradient to minimize `objective`, bounded by step_fraction of feasible span
        if abs(grad) > 1e-12:
            direction = -1.0 if grad > 0.0 else 1.0
            step = direction * step_fraction * (hi - lo)
            proposed_cfg[var_name] = max(lo, min(hi, x0 + step))

    # Backtracking line search to guarantee strict improvement if gradient is non-zero
    optimized = eval_fn(proposed_cfg)
    if optimized["objective"] >= base_obj:
        for shrink in (0.5, 0.25, 0.1, 0.02):
            trial_cfg = dict(cfg)
            for var_name, (lo, hi) in spec["design_vars"].items():
                trial_cfg[var_name] = max(lo, min(hi, cfg[var_name] + shrink * (proposed_cfg[var_name] - cfg[var_name])))
            trial = eval_fn(trial_cfg)
            if trial["objective"] < optimized["objective"]:
                proposed_cfg = trial_cfg
                optimized = trial

    opt_obj = float(optimized["objective"])
    delta_obj = base_obj - opt_obj
    rel_improvement_pct = (100.0 * delta_obj / max(abs(base_obj), 1e-12))

    clean_base = {k: round(float(v), 6) for k, v in baseline.items() if k != "objective"}
    clean_opt = {k: round(float(v), 6) for k, v in optimized.items() if k != "objective"}
    return {
        "domain": domain,
        "supported_domains_count": len(SUPPORTED_12_DOMAINS),
        "primary_metric": spec["metric_name"],
        "baseline_parameters": {k: round(float(v), 6) for k, v in cfg.items()},
        "baseline_metrics": clean_base,
        "sensitivities_dobj_dparam": sensitivities,
        "recommended_parameters": {k: round(float(v), 6) for k, v in proposed_cfg.items()},
        "optimized_metrics": clean_opt,
        "objective_delta": round(delta_obj, 6),
        "improvement_pct": round(rel_improvement_pct, 4),
        "improved": opt_obj < base_obj,
    }


def run_self_cert() -> dict[str, Any]:
    # 1. KiCad-10 round-trip + IPC-2221 + EMC/PI DRC catch + malformed paren rejection
    stressed_spec = {
        "board_name": "self_cert_stressed_buck",
        "nets": [(0, ""), (1, "VIN"), (2, "SW"), (3, "GND")],
        "components": [{"footprint": "PowerPAK_SO8", "ref": "Q1", "layer": "F.Cu", "x": 0.0, "y": 0.0}],
        "segments": [
            {"x1": 0.0, "y1": 0.0, "x2": 35.0, "y2": 0.0, "width": 0.4, "layer": "F.Cu", "net": 2},
            {"x1": 0.0, "y1": 0.5, "x2": 35.0, "y2": 0.5, "width": 0.4, "layer": "F.Cu", "net": 3},
        ],
        "vias": [{"x": 35.0, "y": 0.0, "size": 0.8, "drill": 0.4, "net": 2}],
    }
    r_kicad = _parse_and_audit_kicad10({
        "generate_spec": stressed_spec,
        "current_amps": 10.0,
        "copper_oz": 1.0,
        "delta_t_c": 20.0,
        "di_dt_amps_per_us": 200.0,
        "min_clearance_mm": 0.25,
        "max_v_spike_v": 5.0,
    })
    roundtrip = _parse_and_audit_kicad10({
        "sexpr_text": r_kicad["emitted_sexpr"],
        "current_amps": 10.0,
    })
    bad_sexpr_rejected = False
    try:
        _parse_sexpr("(kicad_pcb (segment (start 0 0)")
    except ValueError:
        bad_sexpr_rejected = True

    # 2. Sculta watertight box, chamfered cylinder, face selector & rollback
    r_box = _compile_sculta_manifold_pipe({"ops": [{"op": "box", "size": [2.0, 3.0, 4.0]}]})
    r_cyl = _compile_sculta_manifold_pipe({
        "ops": [
            {"op": "cylinder", "radius": 2.0, "height": 5.0, "segments": 48},
            {"op": "chamfer_top", "bevel": 0.35},
            {"op": "translate", "offset": [1.0, -2.0, 0.5]},
            {"op": "rotate_z", "angle_deg": 45.0},
            {"op": "select_faces", "selector": "top"},
        ]
    })
    r_rollback = _compile_sculta_manifold_pipe({
        "ops": [
            {"op": "box", "size": [2.0, 2.0, 2.0]},
            {"op": "scale", "factors": [0.0, 1.0, 1.0]},
        ]
    })

    # 3. TensorAxiom multi-physics thermal, aero, structural, EM, fluid verification
    r_therm = _verify_tensoraxiom_multiphysics({"domain": "thermal_chip_heatsink"})
    r_aero = _verify_tensoraxiom_multiphysics({"domain": "aero_body_drag"})
    r_struct = _verify_tensoraxiom_multiphysics({"domain": "structural_cantilever"})
    r_em = _verify_tensoraxiom_multiphysics({"domain": "em_trace_loss"})
    r_fluid = _verify_tensoraxiom_multiphysics({"domain": "fluid_channel"})

    expected_codes = {"CURRENT_DENSITY_EXCEEDED", "CLEARANCE_VIOLATION", "HIGH_LOOP_INDUCTANCE"}
    checks = {
        "kicad10_roundtrip_and_drc": (
            r_kicad["segment_count"] == 2
            and roundtrip["segment_count"] == 2
            and expected_codes.issubset(set(r_kicad["drc_finding_codes"]))
            and bad_sexpr_rejected
        ),
        "sculta_box_exact_volume_euler2": (
            abs(r_box["topology"]["signed_volume"] - 24.0) < 1e-6
            and abs(r_box["topology"]["surface_area"] - 52.0) < 1e-6
            and r_box["topology"]["euler_characteristic"] == 2
            and r_box["topology"]["boundary_edges"] == 0
            and r_box["topology"]["non_manifold_edges"] == 0
        ),
        "sculta_chamfered_cylinder_manifold": (
            r_cyl["topology"]["watertight_manifold"] is True
            and r_cyl["topology"]["euler_characteristic"] == 2
            and r_cyl["selections"][0]["selected_face_count"] == 48
            and r_cyl["selections"][0]["selected_area"] > 0.0
        ),
        "sculta_transactional_rollback_on_zero_scale": (
            r_rollback["rolled_back"] is True
            and r_rollback["rollback_count"] == 1
            and r_rollback["topology"]["watertight_manifold"] is True
            and abs(r_rollback["topology"]["signed_volume"] - 8.0) < 1e-6
        ),
        "tensoraxiom_thermal_and_aero_improved": (
            r_therm["improved"] is True
            and r_therm["optimized_metrics"]["junction_temp_c"] < r_therm["baseline_metrics"]["junction_temp_c"]
            and r_aero["improved"] is True
            and r_aero["optimized_metrics"]["cd"] < r_aero["baseline_metrics"]["cd"]
            and r_struct["improved"] is True
            and r_em["improved"] is True
            and r_fluid["improved"] is True
        ),
    }

    return {
        "checks": checks,
        "all_passed": all(checks.values()),
        "checks_passed": sum(1 for v in checks.values() if v),
        "checks_total": len(checks),
        "evidence": {
            "kicad_v_spike_v": r_kicad["high_freq_physics"]["switching_v_spike_v"],
            "kicad_drc_codes": r_kicad["drc_finding_codes"],
            "sculta_box_volume": r_box["topology"]["signed_volume"],
            "sculta_rollback_volume": r_rollback["topology"]["signed_volume"],
            "thermal_delta_t_c": r_therm["objective_delta"],
            "aero_drag_reduction_pct": r_aero["improvement_pct"],
        },
    }


OPENAI_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": ENGINE_ID,
        "description": (
            "OpenPE KiCad-10 S-expression parser & IPC-2221/EMC power-electronics auditor, "
            "Sculta watertight 3D manifold CAD pipe with rollback, and TensorAxiom 12-domain physics verifier."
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
    if action == "parse_and_audit_kicad10":
        return _parse_and_audit_kicad10(params)
    if action == "compile_sculta_manifold_pipe":
        return _compile_sculta_manifold_pipe(params)
    return _verify_tensoraxiom_multiphysics(params)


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
