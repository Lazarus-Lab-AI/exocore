#!/usr/bin/env python3
"""Tool #21: Deterministic Tensor Calculus, General Relativity & Differential Geometry Oracle.

100% deterministic, zero-fabrication mathematical & physics verification engine built
purely on Python stdlib + NumPy (ZERO SciPy, ZERO SymPy, ZERO eval/exec/compile, strict
dimension/iteration caps, guaranteed finite JSON-serializable responses without NaN/Inf).

Modes:
  1. `riemannian_curvature`:
     - Exact inverse metric g^{mu nu}, metric determinant, eigenvalues & signature.
     - 8th-order central-difference metric derivatives (with adaptive stencil guard)
       yielding Christoffel symbols Gamma^lambda_{mu nu}, Riemann curvature tensor
       R^rho_{sigma mu nu}, Ricci tensor R_{mu nu}, Ricci scalar R, Einstein tensor
       G_{mu nu} = R_{mu nu} - (1/2) R g_{mu nu}, and Kretschmann scalar
       K = R^{mu nu rho sigma} R_{mu nu rho sigma}.
     - Verifies metric compatibility (nabla_lambda g_{mu nu} = 0), torsion-freeness,
       first algebraic Bianchi identity (R^rho_{[sigma mu nu]} = 0), Riemann symmetries,
       and contracted Einstein trace identity.
     - Built-in metrics: `sphere_2d`, `hyperbolic_poincare_2d`, `schwarzschild`,
       `flrw_flat` (power-law / de Sitter / custom a(t)), `reissner_nordstrom`,
       `minkowski`, plus general safe AST-compiled diagonal or symmetric metrics.

  2. `geodesic_integrator`:
     - High-accuracy adaptive Dormand-Prince RK45 geodesic solver for
       d^2 x^lambda / d lambda^2 + Gamma^lambda_{mu nu} (dx^mu/d lambda)(dx^nu/d lambda) = 0,
       preserving four-velocity norm g_{mu nu} u^mu u^nu and Killing energy / angular
       momentum invariants.
     - Specialized relativistic GR observables verified by live RK45 integration:
       - `integrate`: arbitrary timelike / null / spacelike / Riemannian geodesic;
       - `schwarzschild_orbit`: exact circular & elliptical Schwarzschild orbits;
       - `photon_sphere`: exact r_ph = (3/2) r_s unstable null equilibrium & stability probe;
       - `gravitational_lensing`: exact null deflection Delta phi matching weak-field 2 r_s / b
         and 2PN (15 pi / 16)(r_s / b)^2;
       - `perihelion_precession`: live RK45 orbital precession Delta varpi vs exact 1PN
         6 pi G M / (a c^2 (1 - e^2)).

  3. `exterior_calculus`:
     - Exact finite-dimensional exterior algebra Lambda^k(R^n) (1 <= n <= 6):
       - `wedge`: antisymmetric wedge product alpha ^ beta verifying graded commutativity
         alpha ^ beta = (-1)^{pq} beta ^ alpha (and associativity for multi-wedge);
       - `hodge_star`: general non-degenerate metric Hodge star *alpha verifying
         **alpha = (-1)^{k(n-k)} sgn(g) alpha and alpha ^ (*alpha) = <alpha, alpha>_g vol_g;
       - `interior_product`: contraction iota_v alpha verifying iota_v(iota_v alpha) = 0
         and graded Leibniz rule;
       - `exterior_derivative` / `discrete_exterior_derivative`: smooth AST-compiled k-form
         fields (6th-order symmetric Hessian) AND exact discrete simplicial/grid DEC
         coboundary operators verifying exact nilpotency d(d alpha) = 0.

  4. `lie_algebra_groups`:
     - Exact matrix Lie algebra & group verifier for `su2` (Pauli), `so3`, `su3`
       (Gell-Mann lambda_1..lambda_8 with exact f^{abc} and symmetric d^{abc}), `so13`
       (Lorentz generators), and custom matrices:
       - `algebra_analysis`: closure check, structure constants, Killing form K_{ab},
         semisimplicity/compactness, quadratic Casimir eigenvalues & Schur commutator
         check, and full Jacobi identity residual;
       - `commutator`: exact [A, B], {A, B}, and Jacobiator [A,[B,C]] + cyclic;
       - `matrix_exp`: pure-NumPy Higham scaling-and-squaring [13/13] Pade matrix
         exponential exp(A) verifying det(exp(A)) = exp(tr(A)), unitarity, orthogonality,
         and Lorentz invariance.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass
from fractions import Fraction
import itertools
import json
import math
from typing import Any, Callable

import numpy as np


# ---------------------------------------------------------------------------
# Strict Resource & Safety Caps
# ---------------------------------------------------------------------------
_MAX_MANIFOLD_DIM = 6
_MAX_EXPR_LEN = 512
_MAX_AST_NODES = 128
_MAX_AST_DEPTH = 20
_MAX_POWER_EXP = 100.0
_MAX_RK45_STEPS = 50_000
_MAX_TRAJECTORY_SAMPLES = 2_000
_MAX_ORBITS = 20
_MAX_EXTERIOR_DIM = 6
_MAX_SIMPLICES = 4_000
_MAX_GRID_POINTS = 10_000
_MAX_LIE_MATRIX_DIM = 16
_MAX_LIE_GENERATORS = 24
_MAX_EXPM_NORM = 500.0
_MAX_EXPM_SQUARINGS = 40


# ---------------------------------------------------------------------------
# OpenAI Function-Calling Tool Schema
# ---------------------------------------------------------------------------
TENSOR_DIFFGEOM_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "tensor_diffgeom_oracle",
        "description": (
            "100% deterministic Tensor Calculus, General Relativity, Differential Geometry & "
            "Lie Algebra Oracle (pure Python stdlib + NumPy; zero SciPy/SymPy/eval). Modes: "
            "`riemannian_curvature` (inverse metric, determinant, signature, 8th-order central-difference "
            "Christoffel symbols, Riemann/Ricci/Einstein tensors, Ricci & Kretschmann scalars, metric "
            "compatibility & first Bianchi identity checks for `sphere_2d`, `hyperbolic_poincare_2d`, "
            "`schwarzschild`, `flrw_flat`, `reissner_nordstrom`, `minkowski`, and safe AST-compiled "
            "custom metrics), "
            "`geodesic_integrator` (adaptive Dormand-Prince RK45 geodesic solver preserving four-velocity "
            "norm & Killing invariants; ops: `integrate`, `schwarzschild_orbit`, `photon_sphere`, "
            "`gravitational_lensing`, `perihelion_precession`), "
            "`exterior_calculus` (exact Lambda^k(R^n) for n<=6; ops: `wedge` with graded commutativity, "
            "`hodge_star` with **=(-1)^{k(n-k)}sgn(g), `interior_product` with nilpotency & Leibniz, "
            "`exterior_derivative` / `discrete_exterior_derivative` on smooth fields, simplicial complexes, "
            "or grids verifying d(d alpha)=0), "
            "`lie_algebra_groups` (exact `su2`, `so3`, `su3` Gell-Mann f^{abc}/d^{abc}, `so13` Lorentz, "
            "and custom matrix algebras; ops: `algebra_analysis` with Killing form, Casimir eigenvalues, "
            "and Jacobi residual; `commutator`; `matrix_exp` via scaling-and-squaring [13/13] Pade "
            "verifying det(exp(A))=exp(tr(A)) and unitarity/orthogonality/Lorentz invariance)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "mode": {
                    "type": "string",
                    "enum": [
                        "riemannian_curvature",
                        "geodesic_integrator",
                        "exterior_calculus",
                        "lie_algebra_groups",
                    ],
                    "description": "Differential geometry / GR / Lie algebra verification mode.",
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
# Shared Validation, Parsing & JSON Serialization Helpers
# ---------------------------------------------------------------------------
def _as_finite_float(val: Any, name: str) -> float:
    if isinstance(val, bool) or val is None:
        raise ValueError(f"Parameter '{name}' must be a finite number, got {type(val).__name__}")
    x = float(val)
    if not math.isfinite(x):
        raise ValueError(f"Parameter '{name}' must be finite, got {val!r}")
    return x


def _as_strict_int(val: Any, name: str) -> int:
    if isinstance(val, bool) or val is None:
        raise ValueError(f"Parameter '{name}' must be an integer, got {type(val).__name__}")
    if isinstance(val, int):
        return val
    if isinstance(val, str):
        s = val.strip()
        if not s:
            raise ValueError(f"Parameter '{name}' must be an integer")
        return int(s, 10)
    if isinstance(val, float) and val.is_integer() and math.isfinite(val):
        return int(val)
    raise ValueError(f"Parameter '{name}' must be an integer, got {val!r}")


def _parse_complex_entry(val: Any) -> complex:
    if isinstance(val, bool) or val is None:
        raise ValueError(f"Invalid complex matrix entry: {val!r}")
    if isinstance(val, (int, float, np.integer, np.floating)):
        v = float(val)
        if not math.isfinite(v):
            raise ValueError("Non-finite matrix entry")
        return complex(v, 0.0)
    if isinstance(val, (complex, np.complexfloating)):
        c = complex(val)
        if not (math.isfinite(c.real) and math.isfinite(c.imag)):
            raise ValueError("Non-finite complex entry")
        return c
    if isinstance(val, (list, tuple)) and len(val) == 2:
        return complex(_as_finite_float(val[0], "real"), _as_finite_float(val[1], "imag"))
    if isinstance(val, dict) and ("real" in val or "imag" in val):
        return complex(
            _as_finite_float(val.get("real", 0.0), "real"),
            _as_finite_float(val.get("imag", 0.0), "imag"),
        )
    if isinstance(val, str):
        s = val.strip().replace(" ", "").replace("i", "j")
        c = complex(s)
        if not (math.isfinite(c.real) and math.isfinite(c.imag)):
            raise ValueError("Non-finite complex string entry")
        return c
    raise ValueError(f"Unsupported complex value format: {val!r}")


def _parse_complex_matrix(raw: Any, name: str, max_dim: int = _MAX_LIE_MATRIX_DIM) -> np.ndarray:
    if not isinstance(raw, (list, tuple)) or len(raw) == 0:
        raise ValueError(f"Matrix '{name}' must be a non-empty 2D list")
    nrows = len(raw)
    if nrows > max_dim:
        raise ValueError(f"Matrix '{name}' dimension {nrows} exceeds cap {max_dim}")
    rows: list[list[complex]] = []
    ncols: int | None = None
    for r in raw:
        if not isinstance(r, (list, tuple)) or len(r) == 0:
            raise ValueError(f"Matrix '{name}' rows must be non-empty lists")
        if ncols is None:
            ncols = len(r)
            if ncols > max_dim:
                raise ValueError(f"Matrix '{name}' columns {ncols} exceeds cap {max_dim}")
        elif len(r) != ncols:
            raise ValueError(f"Matrix '{name}' has ragged rows")
        rows.append([_parse_complex_entry(v) for v in r])
    mat = np.asarray(rows, dtype=np.complex128)
    if mat.shape[0] != mat.shape[1]:
        raise ValueError(f"Matrix '{name}' must be square, got shape {mat.shape}")
    return mat


def _parse_real_matrix(raw: Any, name: str, expected_dim: int | None = None) -> np.ndarray:
    if not isinstance(raw, (list, tuple)) or len(raw) == 0:
        raise ValueError(f"Matrix '{name}' must be a non-empty 2D list")
    nrows = len(raw)
    if expected_dim is not None and nrows != expected_dim:
        raise ValueError(f"Matrix '{name}' must have {expected_dim} rows, got {nrows}")
    rows: list[list[float]] = []
    for r in raw:
        if not isinstance(r, (list, tuple)) or len(r) != nrows:
            raise ValueError(f"Matrix '{name}' must be square {nrows}x{nrows}")
        rows.append([_as_finite_float(v, f"{name}[i,j]") for v in r])
    return np.asarray(rows, dtype=np.float64)


def _to_json_safe(obj: Any) -> Any:
    """Recursively convert NumPy types/arrays to strict JSON-clean Python primitives."""
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _to_json_safe(obj.tolist())
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        if not math.isfinite(f):
            raise ValueError(f"Non-finite float encountered during serialization: {f!r}")
        if f == 0.0:
            return 0.0  # normalize -0.0 -> 0.0
        return f
    if isinstance(obj, (np.complexfloating, complex)):
        re = float(obj.real)
        im = float(obj.imag)
        if not (math.isfinite(re) and math.isfinite(im)):
            raise ValueError(f"Non-finite complex encountered during serialization: {obj!r}")
        re = 0.0 if re == 0.0 else re
        im = 0.0 if im == 0.0 else im
        return [re, im]
    return obj


def _format_complex_scalar(z: complex, tol: float = 1e-13) -> float | list[float]:
    re = 0.0 if abs(z.real) < 1e-15 else float(z.real)
    im = 0.0 if abs(z.imag) < 1e-15 else float(z.imag)
    if abs(im) <= tol * max(1.0, abs(re)):
        return re
    return [re, im]


def _format_complex_matrix(mat: np.ndarray, tol: float = 1e-13) -> tuple[Any, bool]:
    """Return (serialized_matrix, is_real). Real matrices become [[float]]; complex become [[[re, im]]]."""
    scale = max(1.0, float(np.max(np.abs(mat)))) if mat.size > 0 else 1.0
    if float(np.max(np.abs(mat.imag))) <= tol * scale:
        clean = np.where(np.abs(mat.real) < 1e-15, 0.0, mat.real)
        return clean.tolist(), True
    out: list[list[list[float]]] = []
    for row in mat:
        out_row: list[list[float]] = []
        for val in row:
            re = 0.0 if abs(val.real) < 1e-15 else float(val.real)
            im = 0.0 if abs(val.imag) < 1e-15 else float(val.imag)
            out_row.append([re, im])
        out.append(out_row)
    return out, False


# ---------------------------------------------------------------------------
# Safe AST Expression Compiler (ZERO eval / exec / compile)
# ---------------------------------------------------------------------------
def _safe_sech(x: float) -> float:
    return 1.0 / math.cosh(x)


def _safe_csch(x: float) -> float:
    s = math.sinh(x)
    if s == 0.0:
        raise ValueError("Division by zero in csch(0)")
    return 1.0 / s


def _safe_cot(x: float) -> float:
    s = math.sin(x)
    if abs(s) < 1e-15:
        raise ValueError("Singularity in cot(x)")
    return math.cos(x) / s


def _safe_csc(x: float) -> float:
    s = math.sin(x)
    if abs(s) < 1e-15:
        raise ValueError("Singularity in csc(x)")
    return 1.0 / s


def _safe_sec(x: float) -> float:
    c = math.cos(x)
    if abs(c) < 1e-15:
        raise ValueError("Singularity in sec(x)")
    return 1.0 / c


_SAFE_UNARY_FUNCS: dict[str, Callable[[float], float]] = {
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "cot": _safe_cot,
    "sec": _safe_sec,
    "csc": _safe_csc,
    "asin": math.asin,
    "acos": math.acos,
    "atan": math.atan,
    "sinh": math.sinh,
    "cosh": math.cosh,
    "tanh": math.tanh,
    "sech": _safe_sech,
    "csch": _safe_csch,
    "asinh": math.asinh,
    "acosh": math.acosh,
    "atanh": math.atanh,
    "exp": math.exp,
    "log": math.log,
    "ln": math.log,
    "log10": math.log10,
    "sqrt": math.sqrt,
    "abs": abs,
    "fabs": math.fabs,
    "cbrt": math.cbrt,
}

_SAFE_BINARY_FUNCS: dict[str, Callable[[float, float], float]] = {
    "atan2": math.atan2,
    "hypot": math.hypot,
    "min": min,
    "max": max,
}

_SAFE_CONSTANTS: dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
    "tau": math.tau,
}


def _safe_pow(base: float, exp: float) -> float:
    if not (math.isfinite(base) and math.isfinite(exp)):
        raise ValueError("Non-finite operand in power expression")
    if abs(exp) > _MAX_POWER_EXP:
        raise ValueError(f"Exponent {exp} exceeds safe cap {_MAX_POWER_EXP}")
    if base < 0.0 and not float(exp).is_integer():
        raise ValueError(f"Negative base {base} with non-integer exponent {exp}")
    if base == 0.0 and exp < 0.0:
        raise ValueError("Zero raised to negative power")
    res = base ** exp
    if isinstance(res, complex) or not math.isfinite(float(res)):
        raise ValueError("Power evaluation overflowed or produced non-real value")
    return float(res)


def _compile_safe_expr(
    raw_expr: Any,
    coord_names: list[str],
    constants: dict[str, float] | None = None,
) -> Callable[[np.ndarray], float]:
    """Compile a numeric literal or arithmetic expression string into a safe closure via AST walk.

    Strictly forbids eval(), exec(), compile(), attribute access, subscripting, imports,
    comprehensions, and lambdas.
    """
    if isinstance(raw_expr, (int, float, np.integer, np.floating)) and not isinstance(raw_expr, bool):
        val = _as_finite_float(raw_expr, "expression_literal")
        return lambda _x, _v=val: _v

    if not isinstance(raw_expr, str):
        raise ValueError(f"Metric/form expression must be a string or finite number, got {type(raw_expr).__name__}")

    expr_str = raw_expr.strip()
    if not expr_str:
        raise ValueError("Empty mathematical expression")
    if len(expr_str) > _MAX_EXPR_LEN:
        raise ValueError(f"Expression length {len(expr_str)} exceeds limit {_MAX_EXPR_LEN}")

    try:
        tree = ast.parse(expr_str, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Invalid expression syntax '{expr_str}': {exc.msg}") from exc

    coord_index = {name: i for i, name in enumerate(coord_names)}
    env_consts: dict[str, float] = dict(_SAFE_CONSTANTS)
    if constants:
        for k, v in constants.items():
            if not isinstance(k, str) or not k.isidentifier():
                raise ValueError(f"Invalid parameter name '{k}'")
            if k in coord_index:
                raise ValueError(f"Parameter '{k}' collides with coordinate name")
            env_consts[k] = _as_finite_float(v, f"metric_params.{k}")

    node_count = 0

    def _build(node: ast.AST, depth: int) -> Callable[[np.ndarray], float]:
        nonlocal node_count
        node_count += 1
        if node_count > _MAX_AST_NODES:
            raise ValueError(f"Expression exceeds safe AST node cap ({_MAX_AST_NODES})")
        if depth > _MAX_AST_DEPTH:
            raise ValueError(f"Expression exceeds safe AST depth cap ({_MAX_AST_DEPTH})")

        if isinstance(node, ast.Expression):
            return _build(node.body, depth + 1)

        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                raise ValueError(f"Disallowed literal type in expression: {type(node.value).__name__}")
            v = float(node.value)
            if not math.isfinite(v):
                raise ValueError("Non-finite constant in expression")
            return lambda _x, _v=v: _v

        if isinstance(node, ast.Name):
            if not isinstance(node.ctx, ast.Load):
                raise ValueError("Only load context allowed in expressions")
            ident = node.id
            if ident in coord_index:
                idx = coord_index[ident]
                return lambda x, _idx=idx: float(x[_idx])
            if ident in env_consts:
                val = env_consts[ident]
                return lambda _x, _v=val: _v
            raise ValueError(
                f"Unknown identifier '{ident}' in expression; allowed coords={coord_names}, "
                f"params={sorted(env_consts.keys())}"
            )

        if isinstance(node, ast.UnaryOp):
            operand = _build(node.operand, depth + 1)
            if isinstance(node.op, ast.UAdd):
                return operand
            if isinstance(node.op, ast.USub):
                return lambda x, _f=operand: -_f(x)
            raise ValueError(f"Disallowed unary operator: {type(node.op).__name__}")

        if isinstance(node, ast.BinOp):
            left = _build(node.left, depth + 1)
            right = _build(node.right, depth + 1)
            op = node.op
            if isinstance(op, ast.Add):
                return lambda x, _l=left, _r=right: _l(x) + _r(x)
            if isinstance(op, ast.Sub):
                return lambda x, _l=left, _r=right: _l(x) - _r(x)
            if isinstance(op, ast.Mult):
                return lambda x, _l=left, _r=right: _l(x) * _r(x)
            if isinstance(op, ast.Div):
                def _div(x: np.ndarray, _l=left, _r=right) -> float:
                    den = _r(x)
                    if den == 0.0:
                        raise ValueError("Division by zero in expression")
                    return _l(x) / den
                return _div
            if isinstance(op, ast.Pow):
                return lambda x, _l=left, _r=right: _safe_pow(_l(x), _r(x))
            raise ValueError(
                f"Disallowed binary operator '{type(op).__name__}' (use '**' for exponentiation)"
            )

        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name):
                raise ValueError("Only direct whitelisted math function calls are allowed")
            if node.keywords:
                raise ValueError("Keyword arguments are not allowed in safe math expressions")
            fname = node.func.id
            args_fn = [_build(a, depth + 1) for a in node.args]
            if fname in _SAFE_UNARY_FUNCS:
                if len(args_fn) != 1:
                    raise ValueError(f"Function '{fname}' expects 1 argument, got {len(args_fn)}")
                fn1 = _SAFE_UNARY_FUNCS[fname]
                arg0 = args_fn[0]
                def _call1(x: np.ndarray, _fn=fn1, _a0=arg0) -> float:
                    val = float(_fn(_a0(x)))
                    if not math.isfinite(val):
                        raise ValueError(f"Non-finite output from '{fname}'")
                    return val
                return _call1
            if fname in _SAFE_BINARY_FUNCS:
                if len(args_fn) != 2:
                    raise ValueError(f"Function '{fname}' expects 2 arguments, got {len(args_fn)}")
                fn2 = _SAFE_BINARY_FUNCS[fname]
                arg0, arg1 = args_fn[0], args_fn[1]
                def _call2(x: np.ndarray, _fn=fn2, _a0=arg0, _a1=arg1) -> float:
                    val = float(_fn(_a0(x), _a1(x)))
                    if not math.isfinite(val):
                        raise ValueError(f"Non-finite output from '{fname}'")
                    return val
                return _call2
            raise ValueError(f"Disallowed function '{fname}' in safe expression")

        raise ValueError(f"Disallowed AST construct '{type(node).__name__}' in expression")

    compiled = _build(tree, 0)

    def _wrapped(x: np.ndarray) -> float:
        val = compiled(x)
        if not math.isfinite(val):
            raise ValueError(f"Expression '{expr_str}' evaluated to non-finite value")
        return val

    return _wrapped


# ---------------------------------------------------------------------------
# Metric Specifications (Built-in Exact Analytic + Safe AST Custom)
# ---------------------------------------------------------------------------
@dataclass
class _MetricSpec:
    name: str
    coords: list[str]
    dim: int
    metric_fn: Callable[[np.ndarray], np.ndarray]
    analytic_christoffel_fn: Callable[[np.ndarray], np.ndarray] | None
    domain_check_fn: Callable[[np.ndarray], tuple[bool, str]]
    cyclic_coords: list[int]
    params_used: dict[str, Any]


def _resolve_schwarzschild_rs(mp: dict[str, Any]) -> tuple[float, float]:
    """Return (r_s, c) from Schwarzschild/RN parameter dictionary."""
    c = _as_finite_float(mp.get("c", 1.0), "c")
    if c <= 0.0:
        raise ValueError("Speed of light c must be > 0")
    if "r_s" in mp:
        r_s = _as_finite_float(mp["r_s"], "r_s")
    elif "rs" in mp:
        r_s = _as_finite_float(mp["rs"], "rs")
    elif "M" in mp or "mass" in mp:
        G = _as_finite_float(mp.get("G", 1.0), "G")
        if G <= 0.0:
            raise ValueError("Gravitational constant G must be > 0")
        M = _as_finite_float(mp["M"] if "M" in mp else mp["mass"], "M")
        r_s = 2.0 * G * M / (c * c)
    else:
        r_s = 2.0
    if r_s < 0.0:
        raise ValueError("Schwarzschild radius r_s must be >= 0")
    return r_s, c


def _build_metric_spec(params: dict[str, Any]) -> _MetricSpec:
    """Build a validated metric specification for Mode 1 and Mode 2."""
    metric_name = str(params.get("metric", "")).lower().strip()
    mp_raw = params.get("metric_params", {})
    if mp_raw is None:
        mp_raw = {}
    if not isinstance(mp_raw, dict):
        raise ValueError("metric_params must be a dictionary")

    # Allow top-level convenience keys for built-in metrics
    mp = dict(mp_raw)
    for k in ("a", "radius", "L", "r_s", "rs", "M", "mass", "G", "c", "r_q", "Q", "p", "H", "a0", "t0",
              "scale_factor", "a_expr", "model", "dim", "convention", "coord_system"):
        if k in params and k not in mp:
            mp[k] = params[k]

    if not metric_name:
        if "diagonal" in params or "metric_expr" in params or "metric_matrix" in params:
            metric_name = "custom"
        else:
            raise ValueError(
                "Missing 'metric' name; use one of: sphere_2d, hyperbolic_poincare_2d, "
                "schwarzschild, flrw_flat, reissner_nordstrom, minkowski, custom"
            )

    if metric_name in ("sphere_2d", "sphere", "s2"):
        a = _as_finite_float(mp.get("a", mp.get("radius", 1.0)), "a")
        if a <= 0.0:
            raise ValueError("sphere_2d radius 'a' must be > 0")
        a2 = a * a

        def _dom(x: np.ndarray) -> tuple[bool, str]:
            if abs(math.sin(float(x[0]))) < 1e-10:
                return False, "Coordinate singularity at pole sin(theta) == 0"
            return True, ""

        def _g(x: np.ndarray) -> np.ndarray:
            th = float(x[0])
            s = math.sin(th)
            if abs(s) < 1e-12:
                raise ValueError("Coordinate singularity at pole sin(theta) == 0")
            return np.array([[a2, 0.0], [0.0, a2 * s * s]], dtype=np.float64)

        def _gamma(x: np.ndarray) -> np.ndarray:
            th = float(x[0])
            s = math.sin(th)
            c_th = math.cos(th)
            if abs(s) < 1e-12:
                raise ValueError("Coordinate singularity at pole sin(theta) == 0")
            gam = np.zeros((2, 2, 2), dtype=np.float64)
            gam[0, 1, 1] = -s * c_th
            cot_th = c_th / s
            gam[1, 0, 1] = cot_th
            gam[1, 1, 0] = cot_th
            return gam

        return _MetricSpec(
            name="sphere_2d",
            coords=["theta", "phi"],
            dim=2,
            metric_fn=_g,
            analytic_christoffel_fn=_gamma,
            domain_check_fn=_dom,
            cyclic_coords=[1],
            params_used={"a": a},
        )

    if metric_name in ("hyperbolic_poincare_2d", "poincare_2d", "hyperbolic_2d", "h2"):
        a = _as_finite_float(mp.get("a", mp.get("L", mp.get("radius", 1.0))), "a")
        if a <= 0.0:
            raise ValueError("hyperbolic_poincare_2d curvature scale 'a' must be > 0")
        model = str(mp.get("model", "half_plane")).lower().strip()
        a2 = a * a

        if model in ("half_plane", "upper_half_plane", "uhp"):
            def _dom_uhp(x: np.ndarray) -> tuple[bool, str]:
                if float(x[1]) <= 1e-12:
                    return False, "Poincare upper half-plane requires y > 0"
                return True, ""

            def _g_uhp(x: np.ndarray) -> np.ndarray:
                y = float(x[1])
                if y <= 1e-12:
                    raise ValueError("Poincare upper half-plane requires y > 0")
                f = a2 / (y * y)
                return np.array([[f, 0.0], [0.0, f]], dtype=np.float64)

            def _gamma_uhp(x: np.ndarray) -> np.ndarray:
                y = float(x[1])
                if y <= 1e-12:
                    raise ValueError("Poincare upper half-plane requires y > 0")
                inv_y = 1.0 / y
                gam = np.zeros((2, 2, 2), dtype=np.float64)
                gam[0, 0, 1] = -inv_y
                gam[0, 1, 0] = -inv_y
                gam[1, 0, 0] = inv_y
                gam[1, 1, 1] = -inv_y
                return gam

            return _MetricSpec(
                name="hyperbolic_poincare_2d",
                coords=["x", "y"],
                dim=2,
                metric_fn=_g_uhp,
                analytic_christoffel_fn=_gamma_uhp,
                domain_check_fn=_dom_uhp,
                cyclic_coords=[0],
                params_used={"a": a, "model": "half_plane"},
            )

        if model == "disk":
            def _dom_disk(x: np.ndarray) -> tuple[bool, str]:
                r2 = float(x[0] * x[0] + x[1] * x[1])
                if r2 >= 1.0 - 1e-12:
                    return False, "Poincare disk requires x^2 + y^2 < 1"
                return True, ""

            def _g_disk(x: np.ndarray) -> np.ndarray:
                r2 = float(x[0] * x[0] + x[1] * x[1])
                denom = 1.0 - r2
                if denom <= 1e-12:
                    raise ValueError("Poincare disk requires x^2 + y^2 < 1")
                f = 4.0 * a2 / (denom * denom)
                return np.array([[f, 0.0], [0.0, f]], dtype=np.float64)

            def _gamma_disk(x: np.ndarray) -> np.ndarray:
                x0, x1 = float(x[0]), float(x[1])
                denom = 1.0 - (x0 * x0 + x1 * x1)
                if denom <= 1e-12:
                    raise ValueError("Poincare disk requires x^2 + y^2 < 1")
                ds0 = 2.0 * x0 / denom
                ds1 = 2.0 * x1 / denom
                gam = np.zeros((2, 2, 2), dtype=np.float64)
                # Gamma^k_{ij} = delta^k_i d_j sigma + delta^k_j d_i sigma - delta_{ij} d_k sigma
                gam[0, 0, 0] = ds0
                gam[0, 0, 1] = ds1
                gam[0, 1, 0] = ds1
                gam[0, 1, 1] = -ds0
                gam[1, 0, 0] = -ds1
                gam[1, 0, 1] = ds0
                gam[1, 1, 0] = ds0
                gam[1, 1, 1] = ds1
                return gam

            return _MetricSpec(
                name="hyperbolic_poincare_2d",
                coords=["x", "y"],
                dim=2,
                metric_fn=_g_disk,
                analytic_christoffel_fn=_gamma_disk,
                domain_check_fn=_dom_disk,
                cyclic_coords=[],
                params_used={"a": a, "model": "disk"},
            )

        raise ValueError(f"Unknown hyperbolic_poincare_2d model '{model}'; use 'half_plane' or 'disk'")

    if metric_name == "schwarzschild":
        r_s, c = _resolve_schwarzschild_rs(mp)
        c2 = c * c

        def _dom_schw(x: np.ndarray) -> tuple[bool, str]:
            r, th = float(x[1]), float(x[2])
            if r <= 1e-12:
                return False, "Curvature singularity at r <= 0"
            if abs(r - r_s) <= max(1e-12, 1e-9 * r_s):
                return False, f"Coordinate singularity at event horizon r = r_s ({r_s})"
            if abs(math.sin(th)) < 1e-10:
                return False, "Coordinate singularity at polar axis sin(theta) == 0"
            return True, ""

        def _g_schw(x: np.ndarray) -> np.ndarray:
            r, th = float(x[1]), float(x[2])
            if r <= 1e-12:
                raise ValueError("Schwarzschild requires r > 0")
            f = 1.0 - r_s / r
            if abs(f) < 1e-12:
                raise ValueError("Coordinate singularity at event horizon r = r_s")
            s = math.sin(th)
            if abs(s) < 1e-12:
                raise ValueError("Coordinate singularity at polar axis sin(theta) == 0")
            return np.diag([-c2 * f, 1.0 / f, r * r, r * r * s * s])

        def _gamma_schw(x: np.ndarray) -> np.ndarray:
            r, th = float(x[1]), float(x[2])
            if r <= 1e-12:
                raise ValueError("Schwarzschild requires r > 0")
            f = 1.0 - r_s / r
            if abs(f) < 1e-12:
                raise ValueError("Coordinate singularity at event horizon r = r_s")
            s = math.sin(th)
            c_th = math.cos(th)
            if abs(s) < 1e-12:
                raise ValueError("Coordinate singularity at polar axis sin(theta) == 0")
            fp = r_s / (r * r)
            gam = np.zeros((4, 4, 4), dtype=np.float64)
            t_tr = fp / (2.0 * f)
            gam[0, 0, 1] = t_tr
            gam[0, 1, 0] = t_tr
            gam[1, 0, 0] = 0.5 * c2 * f * fp
            gam[1, 1, 1] = -t_tr
            gam[1, 2, 2] = -r * f
            gam[1, 3, 3] = -r * f * s * s
            inv_r = 1.0 / r
            gam[2, 1, 2] = inv_r
            gam[2, 2, 1] = inv_r
            gam[2, 3, 3] = -s * c_th
            gam[3, 1, 3] = inv_r
            gam[3, 3, 1] = inv_r
            cot_th = c_th / s
            gam[3, 2, 3] = cot_th
            gam[3, 3, 2] = cot_th
            return gam

        return _MetricSpec(
            name="schwarzschild",
            coords=["t", "r", "theta", "phi"],
            dim=4,
            metric_fn=_g_schw,
            analytic_christoffel_fn=_gamma_schw,
            domain_check_fn=_dom_schw,
            cyclic_coords=[0, 3],
            params_used={"r_s": r_s, "c": c},
        )

    if metric_name in ("reissner_nordstrom", "rn"):
        r_s, c = _resolve_schwarzschild_rs(mp)
        r_q = _as_finite_float(mp.get("r_q", mp.get("Q", 0.5)), "r_q")
        c2 = c * c
        rq2 = r_q * r_q

        def _dom_rn(x: np.ndarray) -> tuple[bool, str]:
            r, th = float(x[1]), float(x[2])
            if r <= 1e-12:
                return False, "Curvature singularity at r <= 0"
            f = 1.0 - r_s / r + rq2 / (r * r)
            if abs(f) < 1e-10:
                return False, "Coordinate singularity at Reissner-Nordstrom horizon f(r) == 0"
            if abs(math.sin(th)) < 1e-10:
                return False, "Coordinate singularity at polar axis sin(theta) == 0"
            return True, ""

        def _g_rn(x: np.ndarray) -> np.ndarray:
            r, th = float(x[1]), float(x[2])
            if r <= 1e-12:
                raise ValueError("Reissner-Nordstrom requires r > 0")
            f = 1.0 - r_s / r + rq2 / (r * r)
            if abs(f) < 1e-12:
                raise ValueError("Coordinate singularity at Reissner-Nordstrom horizon")
            s = math.sin(th)
            if abs(s) < 1e-12:
                raise ValueError("Coordinate singularity at polar axis sin(theta) == 0")
            return np.diag([-c2 * f, 1.0 / f, r * r, r * r * s * s])

        def _gamma_rn(x: np.ndarray) -> np.ndarray:
            r, th = float(x[1]), float(x[2])
            if r <= 1e-12:
                raise ValueError("Reissner-Nordstrom requires r > 0")
            r2 = r * r
            f = 1.0 - r_s / r + rq2 / r2
            if abs(f) < 1e-12:
                raise ValueError("Coordinate singularity at Reissner-Nordstrom horizon")
            s = math.sin(th)
            c_th = math.cos(th)
            if abs(s) < 1e-12:
                raise ValueError("Coordinate singularity at polar axis sin(theta) == 0")
            fp = r_s / r2 - 2.0 * rq2 / (r2 * r)
            gam = np.zeros((4, 4, 4), dtype=np.float64)
            t_tr = fp / (2.0 * f)
            gam[0, 0, 1] = t_tr
            gam[0, 1, 0] = t_tr
            gam[1, 0, 0] = 0.5 * c2 * f * fp
            gam[1, 1, 1] = -t_tr
            gam[1, 2, 2] = -r * f
            gam[1, 3, 3] = -r * f * s * s
            inv_r = 1.0 / r
            gam[2, 1, 2] = inv_r
            gam[2, 2, 1] = inv_r
            gam[2, 3, 3] = -s * c_th
            gam[3, 1, 3] = inv_r
            gam[3, 3, 1] = inv_r
            cot_th = c_th / s
            gam[3, 2, 3] = cot_th
            gam[3, 3, 2] = cot_th
            return gam

        return _MetricSpec(
            name="reissner_nordstrom",
            coords=["t", "r", "theta", "phi"],
            dim=4,
            metric_fn=_g_rn,
            analytic_christoffel_fn=_gamma_rn,
            domain_check_fn=_dom_rn,
            cyclic_coords=[0, 3],
            params_used={"r_s": r_s, "r_q": r_q, "c": c},
        )

    if metric_name in ("flrw_flat", "flrw", "frw"):
        c = _as_finite_float(mp.get("c", 1.0), "c")
        if c <= 0.0:
            raise ValueError("Speed of light c must be > 0")
        c2 = c * c
        sf = str(mp.get("scale_factor", "power_law")).lower().strip()
        a0 = _as_finite_float(mp.get("a0", 1.0), "a0")
        if a0 <= 0.0:
            raise ValueError("FLRW scale factor amplitude a0 must be > 0")

        if sf in ("power_law", "power"):
            p_exp = _as_finite_float(mp.get("p", 2.0 / 3.0), "p")
            t0 = _as_finite_float(mp.get("t0", 1.0), "t0")
            if t0 <= 0.0:
                raise ValueError("FLRW power-law reference time t0 must be > 0")

            def _a_and_adot_pl(t: float) -> tuple[float, float]:
                if t <= 1e-12:
                    raise ValueError("FLRW power-law requires t > 0")
                ratio = t / t0
                a_t = a0 * (ratio ** p_exp)
                adot_t = a_t * (p_exp / t)
                return a_t, adot_t

            def _dom_pl(x: np.ndarray) -> tuple[bool, str]:
                if float(x[0]) <= 1e-12:
                    return False, "FLRW power-law requires t > 0"
                return True, ""

            a_and_adot = _a_and_adot_pl
            dom_fn = _dom_pl
            used_sf: dict[str, Any] = {"scale_factor": "power_law", "a0": a0, "t0": t0, "p": p_exp, "c": c}

        elif sf in ("de_sitter", "desitter", "exponential", "exp"):
            H_val = _as_finite_float(mp.get("H", 1.0), "H")
            t0 = _as_finite_float(mp.get("t0", 0.0), "t0")

            def _a_and_adot_ds(t: float) -> tuple[float, float]:
                arg = H_val * (t - t0)
                if abs(arg) > 300.0:
                    raise ValueError("de Sitter exponent |H*(t-t0)| exceeds safe range")
                a_t = a0 * math.exp(arg)
                return a_t, H_val * a_t

            def _dom_ds(x: np.ndarray) -> tuple[bool, str]:
                if abs(H_val * (float(x[0]) - t0)) > 300.0:
                    return False, "de Sitter scale factor out of safe range"
                return True, ""

            a_and_adot = _a_and_adot_ds
            dom_fn = _dom_ds
            used_sf = {"scale_factor": "de_sitter", "a0": a0, "t0": t0, "H": H_val, "c": c}

        elif sf == "custom":
            if "a_expr" not in mp:
                raise ValueError("FLRW scale_factor='custom' requires 'a_expr' in t")
            extra_consts = {k: float(v) for k, v in mp.items()
                            if k not in ("scale_factor", "a_expr", "coord_system") and isinstance(v, (int, float)) and not isinstance(v, bool)}
            a_compiled = _compile_safe_expr(mp["a_expr"], ["t"], extra_consts)

            def _g_flrw_custom(x: np.ndarray) -> np.ndarray:
                a_t = a_compiled(np.array([float(x[0])], dtype=np.float64))
                if a_t <= 1e-12:
                    raise ValueError("FLRW custom scale factor a(t) must be > 0")
                a2 = a_t * a_t
                return np.diag([-c2, a2, a2, a2])

            def _dom_flrw_custom(x: np.ndarray) -> tuple[bool, str]:
                try:
                    a_t = a_compiled(np.array([float(x[0])], dtype=np.float64))
                    if a_t <= 1e-12:
                        return False, "FLRW scale factor a(t) <= 0"
                    return True, ""
                except Exception as exc:
                    return False, str(exc)

            return _MetricSpec(
                name="flrw_flat",
                coords=["t", "x", "y", "z"],
                dim=4,
                metric_fn=_g_flrw_custom,
                analytic_christoffel_fn=None,
                domain_check_fn=_dom_flrw_custom,
                cyclic_coords=[1, 2, 3],
                params_used={"scale_factor": "custom", "a_expr": str(mp["a_expr"]), "c": c},
            )
        else:
            raise ValueError(f"Unknown FLRW scale_factor '{sf}'; use 'power_law', 'de_sitter', or 'custom'")

        def _g_flrw(x: np.ndarray) -> np.ndarray:
            a_t, _ = a_and_adot(float(x[0]))
            a2 = a_t * a_t
            return np.diag([-c2, a2, a2, a2])

        def _gamma_flrw(x: np.ndarray) -> np.ndarray:
            a_t, adot_t = a_and_adot(float(x[0]))
            H_t = adot_t / a_t
            gam = np.zeros((4, 4, 4), dtype=np.float64)
            aadot = (a_t * adot_t) / c2
            for i in (1, 2, 3):
                gam[0, i, i] = aadot
                gam[i, 0, i] = H_t
                gam[i, i, 0] = H_t
            return gam

        return _MetricSpec(
            name="flrw_flat",
            coords=["t", "x", "y", "z"],
            dim=4,
            metric_fn=_g_flrw,
            analytic_christoffel_fn=_gamma_flrw,
            domain_check_fn=dom_fn,
            cyclic_coords=[1, 2, 3],
            params_used=used_sf,
        )

    if metric_name == "minkowski":
        dim = _as_strict_int(mp.get("dim", 4), "dim")
        if dim < 2 or dim > _MAX_MANIFOLD_DIM:
            raise ValueError(f"Minkowski dim must be in [2, {_MAX_MANIFOLD_DIM}]")
        conv = str(mp.get("convention", "mostly_plus")).lower().strip()
        c = _as_finite_float(mp.get("c", 1.0), "c")
        if c <= 0.0:
            raise ValueError("Speed of light c must be > 0")
        c2 = c * c
        if conv in ("mostly_plus", "-+++", "mtw"):
            diag_vals = np.array([-c2] + [1.0] * (dim - 1), dtype=np.float64)
        elif conv in ("mostly_minus", "+---", "particle"):
            diag_vals = np.array([c2] + [-1.0] * (dim - 1), dtype=np.float64)
        else:
            raise ValueError(f"Unknown Minkowski convention '{conv}'; use 'mostly_plus' or 'mostly_minus'")
        eta = np.diag(diag_vals)
        default_coords = ["t", "x", "y", "z", "w", "u"][:dim]
        zeros_gam = np.zeros((dim, dim, dim), dtype=np.float64)
        return _MetricSpec(
            name="minkowski",
            coords=default_coords,
            dim=dim,
            metric_fn=lambda _x, _eta=eta: _eta.copy(),
            analytic_christoffel_fn=lambda _x, _z=zeros_gam: _z.copy(),
            domain_check_fn=lambda _x: (True, ""),
            cyclic_coords=list(range(dim)),
            params_used={"dim": dim, "convention": conv, "c": c},
        )

    if metric_name == "custom":
        coords_raw = params.get("coords")
        if not isinstance(coords_raw, list) or not coords_raw:
            raise ValueError("Custom metric requires non-empty 'coords' list of identifier strings")
        coords = [str(cn).strip() for cn in coords_raw]
        dim = len(coords)
        if dim < 1 or dim > _MAX_MANIFOLD_DIM:
            raise ValueError(f"Manifold dimension {dim} must be in [1, {_MAX_MANIFOLD_DIM}]")
        if len(set(coords)) != dim:
            raise ValueError("Duplicate coordinate names in 'coords'")
        for cn in coords:
            if not cn.isidentifier():
                raise ValueError(f"Invalid coordinate identifier '{cn}'")

        consts: dict[str, float] = {}
        for k, v in mp_raw.items():
            consts[str(k)] = _as_finite_float(v, f"metric_params.{k}")

        if "diagonal" in params and params["diagonal"] is not None:
            diag_raw = params["diagonal"]
            if not isinstance(diag_raw, list) or len(diag_raw) != dim:
                raise ValueError(f"Custom 'diagonal' must be a list of length {dim}")
            diag_fns = [_compile_safe_expr(expr, coords, consts) for expr in diag_raw]

            def _g_custom_diag(x: np.ndarray) -> np.ndarray:
                vals = [fn(x) for fn in diag_fns]
                return np.diag(np.asarray(vals, dtype=np.float64))

            def _dom_custom_diag(x: np.ndarray) -> tuple[bool, str]:
                try:
                    mat = _g_custom_diag(x)
                    if not np.all(np.isfinite(mat)) or abs(float(np.linalg.det(mat))) < 1e-14:
                        return False, "Custom metric became singular or non-finite"
                    return True, ""
                except Exception as exc:
                    return False, str(exc)

            return _MetricSpec(
                name="custom",
                coords=coords,
                dim=dim,
                metric_fn=_g_custom_diag,
                analytic_christoffel_fn=None,
                domain_check_fn=_dom_custom_diag,
                cyclic_coords=[],
                params_used={"coords": coords, "metric_params": consts, "diagonal": [str(e) for e in diag_raw]},
            )

        mat_raw = params.get("metric_expr", params.get("metric_matrix"))
        if not isinstance(mat_raw, list) or len(mat_raw) != dim:
            raise ValueError(f"Custom metric requires 'diagonal' (len {dim}) or symmetric 'metric_expr' ({dim}x{dim})")
        fn_grid: list[list[Callable[[np.ndarray], float]]] = []
        for i in range(dim):
            row_raw = mat_raw[i]
            if not isinstance(row_raw, list) or len(row_raw) != dim:
                raise ValueError(f"Custom 'metric_expr' row {i} must have length {dim}")
            fn_grid.append([_compile_safe_expr(row_raw[j], coords, consts) for j in range(dim)])

        def _g_custom_full(x: np.ndarray) -> np.ndarray:
            mat = np.empty((dim, dim), dtype=np.float64)
            for i in range(dim):
                for j in range(dim):
                    mat[i, j] = fn_grid[i][j](x)
            asym = float(np.max(np.abs(mat - mat.T)))
            scale = max(1.0, float(np.max(np.abs(mat))))
            if asym > 1e-10 * scale:
                raise ValueError(f"Custom metric tensor is not symmetric (max |g - g^T| = {asym:.3e})")
            return 0.5 * (mat + mat.T)

        def _dom_custom_full(x: np.ndarray) -> tuple[bool, str]:
            try:
                mat = _g_custom_full(x)
                if not np.all(np.isfinite(mat)) or abs(float(np.linalg.det(mat))) < 1e-14:
                    return False, "Custom metric became singular or non-finite"
                return True, ""
            except Exception as exc:
                return False, str(exc)

        return _MetricSpec(
            name="custom",
            coords=coords,
            dim=dim,
            metric_fn=_g_custom_full,
            analytic_christoffel_fn=None,
            domain_check_fn=_dom_custom_full,
            cyclic_coords=[],
            params_used={"coords": coords, "metric_params": consts},
        )

    raise ValueError(
        f"Unknown metric '{metric_name}'; supported: sphere_2d, hyperbolic_poincare_2d, "
        "schwarzschild, flrw_flat, reissner_nordstrom, minkowski, custom"
    )


def _parse_point(raw_point: Any, coords: list[str], name: str = "point") -> np.ndarray:
    dim = len(coords)
    if isinstance(raw_point, dict):
        vec: list[float] = []
        for cn in coords:
            if cn not in raw_point:
                raise ValueError(f"Missing coordinate '{cn}' in '{name}' dict; expected {coords}")
            vec.append(_as_finite_float(raw_point[cn], f"{name}.{cn}"))
        return np.asarray(vec, dtype=np.float64)
    if isinstance(raw_point, (list, tuple)):
        if len(raw_point) != dim:
            raise ValueError(f"'{name}' length {len(raw_point)} != manifold dimension {dim} ({coords})")
        return np.asarray([_as_finite_float(v, f"{name}[{i}]") for i, v in enumerate(raw_point)], dtype=np.float64)
    raise ValueError(f"'{name}' must be a list of length {dim} or dict keyed by {coords}")


# ---------------------------------------------------------------------------
# High-Order (8th-Order) Central-Difference Metric Derivatives
# ---------------------------------------------------------------------------
# Exact integer-weighted paired 8th-order central difference stencils (zero cancellation on constants!):
#   d1 f(x) = [ 672*(f(+h)-f(-h)) - 168*(f(+2h)-f(-2h)) + 32*(f(+3h)-f(-3h)) - 3*(f(+4h)-f(-4h)) ] / (840 * h)
#   d2 f(x) = [ 8064*D1 - 1008*D2 + 128*D3 - 9*D4 ] / (5040 * h^2),  Dk = (f(+kh)-f0) + (f(-kh)-f0)
_FD8_D1_PAIRS: tuple[tuple[int, float], ...] = (
    (1, 672.0),
    (2, -168.0),
    (3, 32.0),
    (4, -3.0),
)
_FD8_D2_PAIRS: tuple[tuple[int, float], ...] = (
    (1, 8064.0),
    (2, -1008.0),
    (3, 128.0),
    (4, -9.0),
)
_FD6_D2_PAIRS: tuple[tuple[int, float], ...] = (
    (1, 270.0),
    (2, -27.0),
    (3, 2.0),
)


def _choose_fd_steps(
    metric_fn: Callable[[np.ndarray], np.ndarray],
    x: np.ndarray,
    g0: np.ndarray,
    user_step: float | None = None,
) -> np.ndarray:
    """Choose per-coordinate 8th-order central-difference step sizes safely away from singularities."""
    dim = x.size
    steps = np.empty(dim, dtype=np.float64)
    g0_scale = max(1.0, float(np.max(np.abs(g0))))

    for i in range(dim):
        if user_step is not None:
            hi = float(user_step)
        else:
            xi = abs(float(x[i]))
            # Optimal balance for 8th-order 2nd derivative in float64 is h ~ 8e-3 * scale
            if xi < 1e-6:
                hi = 8e-3
            else:
                hi = 8e-3 * xi

        # Guard 1: ensure all +-4*h stencil points stay inside metric domain and remain finite
        valid = False
        for _ in range(25):
            ok_all = True
            vals: dict[int, np.ndarray] = {0: g0}
            for k in (-4, -3, -2, -1, 1, 2, 3, 4):
                xp = x.copy()
                xp[i] += k * hi
                try:
                    gk = metric_fn(xp)
                    if not np.all(np.isfinite(gk)):
                        ok_all = False
                        break
                    vals[k] = gk
                except Exception:
                    ok_all = False
                    break
            if not ok_all:
                hi *= 0.25
                if hi < 1e-9:
                    raise ValueError(f"Point too close to metric singularity along coordinate index {i}")
                continue

            # Guard 2: if truncation error (8th vs 6th order 2nd deriv) is large (e.g. high-freq trig
            # at large coordinate value), shrink hi unless user explicitly pinned user_step
            if user_step is None and hi > 5e-4:
                d2_8 = sum(w * ((vals[k] - g0) + (vals[-k] - g0)) for k, w in _FD8_D2_PAIRS) / (5040.0 * hi * hi)
                d2_6 = sum(w * ((vals[k] - g0) + (vals[-k] - g0)) for k, w in _FD6_D2_PAIRS) / (180.0 * hi * hi)
                diff = float(np.max(np.abs(d2_8 - d2_6)))
                d2_scale = max(float(np.max(np.abs(d2_8))), g0_scale)
                if diff > 1e-9 * d2_scale:
                    hi *= 0.5
                    continue
            valid = True
            break

        if not valid:
            raise ValueError(f"Failed to determine valid finite-difference step along coordinate index {i}")
        steps[i] = hi
    return steps


def _fd6_metric_derivatives(
    metric_fn: Callable[[np.ndarray], np.ndarray],
    x: np.ndarray,
    need_second: bool = True,
    user_step: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray]:
    """Compute g(x), 8th-order dg[a,m,n], optional exact-symmetric 8th-order d2g[a,b,m,n], and steps."""
    dim = x.size
    g0 = metric_fn(x)
    if not np.all(np.isfinite(g0)):
        raise ValueError("Metric evaluated to non-finite entries at evaluation point")
    steps = _choose_fd_steps(metric_fn, x, g0, user_step=user_step)

    dg = np.zeros((dim, dim, dim), dtype=np.float64)
    d2g = np.zeros((dim, dim, dim, dim), dtype=np.float64) if need_second else None

    # First derivatives and pure second derivatives along each axis (paired for exact 0 on constants)
    for a in range(dim):
        ha = float(steps[a])
        samples: dict[int, np.ndarray] = {0: g0}
        for k in (-4, -3, -2, -1, 1, 2, 3, 4):
            xp = x.copy()
            xp[a] += k * ha
            samples[k] = metric_fn(xp)
        d1_acc = np.zeros((dim, dim), dtype=np.float64)
        for k, w in _FD8_D1_PAIRS:
            d1_acc += w * (samples[k] - samples[-k])
        dg[a] = d1_acc / (840.0 * ha)

        if d2g is not None:
            d2_acc = np.zeros((dim, dim), dtype=np.float64)
            for k, w in _FD8_D2_PAIRS:
                d2_acc += w * ((samples[k] - g0) + (samples[-k] - g0))
            d2g[a, a] = d2_acc / (5040.0 * ha * ha)

    # Mixed second partials (exact symmetry d2g[a, b] == d2g[b, a] & paired for zero cancellation)
    if d2g is not None:
        for a in range(dim):
            ha = float(steps[a])
            for b in range(a + 1, dim):
                hb = float(steps[b])
                mix_acc = np.zeros((dim, dim), dtype=np.float64)
                for ka, wa in _FD8_D1_PAIRS:
                    for kb, wb in _FD8_D1_PAIRS:
                        xp_pp = x.copy(); xp_pp[a] += ka * ha; xp_pp[b] += kb * hb
                        xp_pm = x.copy(); xp_pm[a] += ka * ha; xp_pm[b] -= kb * hb
                        xp_mp = x.copy(); xp_mp[a] -= ka * ha; xp_mp[b] += kb * hb
                        xp_mm = x.copy(); xp_mm[a] -= ka * ha; xp_mm[b] -= kb * hb
                        quad = (metric_fn(xp_pp) - metric_fn(xp_pm)) - (metric_fn(xp_mp) - metric_fn(xp_mm))
                        mix_acc += (wa * wb) * quad
                val = mix_acc / (705600.0 * ha * hb)
                d2g[a, b] = val
                d2g[b, a] = val

    return g0, dg, d2g, steps


def _christoffel_fd6(metric_fn: Callable[[np.ndarray], np.ndarray], x: np.ndarray) -> np.ndarray:
    """Compute Levi-Civita Christoffel symbols Gamma^l_{mn} via 6th-order central differences."""
    g0, dg, _, _ = _fd6_metric_derivatives(metric_fn, x, need_second=False)
    g_inv = np.linalg.inv(g0)
    g_inv = 0.5 * (g_inv + g_inv.T)
    bracket = dg + np.einsum("nmk->mnk", dg) - np.einsum("kmn->mnk", dg)
    gamma = 0.5 * np.einsum("lk,mnk->lmn", g_inv, bracket)
    return 0.5 * (gamma + np.einsum("lnm->lmn", gamma))


# ===========================================================================
# MODE 1: RIEMANNIAN & LORENTZIAN CURVATURE ENGINE
# ===========================================================================
def solve_riemannian_curvature(params: dict[str, Any]) -> dict[str, Any]:
    """Compute exact metric invariants, Christoffel, Riemann, Ricci, Einstein & Kretschmann tensors."""
    spec = _build_metric_spec(params)
    if "point" in params:
        raw_pt = params["point"]
    elif "coords_values" in params:
        raw_pt = params["coords_values"]
    elif "x" in params:
        raw_pt = params["x"]
    else:
        raise ValueError(f"Missing evaluation 'point' for metric '{spec.name}' (coords={spec.coords})")

    x = _parse_point(raw_pt, spec.coords, "point")
    ok_dom, dom_msg = spec.domain_check_fn(x)
    if not ok_dom:
        return {"ok": False, "error": dom_msg}

    user_step: float | None = None
    if "fd_step" in params and params["fd_step"] is not None:
        user_step = _as_finite_float(params["fd_step"], "fd_step")
        if user_step <= 0.0 or user_step > 0.5:
            return {"ok": False, "error": "fd_step must be in (0, 0.5]"}

    g, dg, d2g, steps = _fd6_metric_derivatives(spec.metric_fn, x, need_second=True, user_step=user_step)
    assert d2g is not None
    dim = spec.dim

    # Signature & non-degeneracy audit
    eigvals = np.linalg.eigvalsh(g)
    scale = max(1.0, float(np.max(np.abs(eigvals))))
    zero_tol = 1e-12 * scale
    n_pos = int(np.sum(eigvals > zero_tol))
    n_neg = int(np.sum(eigvals < -zero_tol))
    n_zero = dim - n_pos - n_neg
    if n_zero > 0:
        return {
            "ok": False,
            "error": f"Metric tensor is singular/degenerate at evaluation point (eigenvalues={eigvals.tolist()})",
        }

    det_g = float(np.linalg.det(g))
    if abs(det_g) < 1e-15 * (scale ** dim):
        return {"ok": False, "error": f"Metric determinant nearly zero ({det_g:.3e})"}

    g_inv = np.linalg.inv(g)
    g_inv = 0.5 * (g_inv + g_inv.T)
    inv_residual = float(np.max(np.abs(g @ g_inv - np.eye(dim))))

    sig_signs = [-1] * n_neg + [1] * n_pos
    sig_str = "(" + ", ".join("-" if s < 0 else "+" for s in sig_signs) + ")"
    sgn_g = -1 if (n_neg % 2 == 1) else 1

    # Christoffel symbols: Gamma^l_{mn} = 1/2 g^{lk} (d_m g_{nk} + d_n g_{mk} - d_k g_{mn})
    bracket = dg + np.einsum("nmk->mnk", dg) - np.einsum("kmn->mnk", dg)
    gamma = 0.5 * np.einsum("lk,mnk->lmn", g_inv, bracket)

    # Exact derivative of inverse metric & Christoffel symbols from dg and d2g
    dg_inv = -np.einsum("lr,ars,sk->alk", g_inv, dg, g_inv)
    dbracket = (
        d2g
        + np.einsum("anmk->amnk", d2g)
        - np.einsum("akmn->amnk", d2g)
    )
    dgamma = 0.5 * (
        np.einsum("alk,mnk->almn", dg_inv, bracket)
        + np.einsum("lk,amnk->almn", g_inv, dbracket)
    )

    # Riemann tensor R^r_{smn} = d_m Gamma^r_{ns} - d_n Gamma^r_{ms}
    #                            + Gamma^r_{ml} Gamma^l_{ns} - Gamma^r_{nl} Gamma^l_{ms}
    riemann = (
        np.einsum("mrns->rsmn", dgamma)
        - np.einsum("nrms->rsmn", dgamma)
        + np.einsum("rml,lns->rsmn", gamma, gamma)
        - np.einsum("rnl,lms->rsmn", gamma, gamma)
    )

    # Ricci tensor R_{sn} = R^r_{srn}, Ricci scalar R = g^{sn} R_{sn}, Einstein G_{mn} = R_{mn} - 1/2 R g_{mn}
    ricci = np.einsum("rsrn->sn", riemann)
    ricci_mixed = np.einsum("ma,an->mn", g_inv, ricci)
    ricci_scalar = float(np.einsum("mn,mn->", g_inv, ricci))
    einstein = ricci - 0.5 * ricci_scalar * g
    einstein_mixed = np.einsum("ma,an->mn", g_inv, einstein)

    # Lowered & raised Riemann tensor and Kretschmann scalar K = R^{rsmn} R_{rsmn}
    riemann_down = np.einsum("ra,asmn->rsmn", g, riemann)
    riemann_up = np.einsum("ra,sb,mc,nd,abcd->rsmn", g_inv, g_inv, g_inv, g_inv, riemann_down)
    kretschmann = float(np.einsum("rsmn,rsmn->", riemann_up, riemann_down))
    ricci_squared = float(np.einsum("ab,cd,ac,bd->", g_inv, g_inv, ricci, ricci))

    # Fundamental geometric identity verifications
    # 1. Metric compatibility: nabla_l g_{mn} = d_l g_{mn} - Gamma^a_{lm} g_{an} - Gamma^a_{ln} g_{ma} == 0
    nabla_g = dg - np.einsum("alm,an->lmn", gamma, g) - np.einsum("aln,ma->lmn", gamma, g)
    metric_compat_res = float(np.max(np.abs(nabla_g)))

    # 2. Torsion-free symmetry: Gamma^l_{mn} - Gamma^l_{nm} == 0
    torsion_res = float(np.max(np.abs(gamma - np.einsum("lnm->lmn", gamma))))

    # 3. First (algebraic) Bianchi identity: R^r_{smn} + R^r_{mns} + R^r_{nsm} == 0
    bianchi_cyclic = (
        riemann
        + np.einsum("rmns->rsmn", riemann)
        + np.einsum("rnsm->rsmn", riemann)
    )
    first_bianchi_cyclic_res = float(np.max(np.abs(bianchi_cyclic)))
    first_bianchi_antisym_res = first_bianchi_cyclic_res / 3.0

    # 4. Riemann algebraic symmetries & Ricci symmetry & Einstein trace identity
    r_antisym_12 = float(np.max(np.abs(riemann_down + np.einsum("srmn->rsmn", riemann_down))))
    r_antisym_34 = float(np.max(np.abs(riemann_down + np.einsum("rsnm->rsmn", riemann_down))))
    r_pair_sym = float(np.max(np.abs(riemann_down - np.einsum("mnrs->rsmn", riemann_down))))
    ricci_sym_res = float(np.max(np.abs(ricci - ricci.T)))
    einstein_trace = float(np.einsum("mn,mn->", g_inv, einstein))
    einstein_trace_expected = (1.0 - 0.5 * dim) * ricci_scalar
    einstein_trace_res = abs(einstein_trace - einstein_trace_expected)

    # Compact sparse summaries of nonzero Christoffel & Riemann entries
    nz_tol = 1e-12
    gamma_nz: dict[str, float] = {}
    for l_i in range(dim):
        for m_i in range(dim):
            for n_i in range(dim):
                v = float(gamma[l_i, m_i, n_i])
                if abs(v) > nz_tol:
                    gamma_nz[f"{spec.coords[l_i]};{spec.coords[m_i]},{spec.coords[n_i]}"] = v

    riem_nz: dict[str, float] = {}
    for r_i in range(dim):
        for s_i in range(dim):
            for m_i in range(dim):
                for n_i in range(dim):
                    v = float(riemann[r_i, s_i, m_i, n_i])
                    if abs(v) > nz_tol:
                        riem_nz[
                            f"{spec.coords[r_i]};{spec.coords[s_i]},{spec.coords[m_i]},{spec.coords[n_i]}"
                        ] = v

    return {
        "ok": True,
        "mode": "riemannian_curvature",
        "metric_name": spec.name,
        "coords": spec.coords,
        "point": {c_name: float(x[i]) for i, c_name in enumerate(spec.coords)},
        "dim": dim,
        "metric_params": spec.params_used,
        "conventions": {
            "riemann": "R^rho_{sigma mu nu} = d_mu Gamma^rho_{nu sigma} - d_nu Gamma^rho_{mu sigma} + Gamma^rho_{mu lam} Gamma^lam_{nu sigma} - Gamma^rho_{nu lam} Gamma^lam_{mu sigma}",
            "ricci": "R_{sigma nu} = R^rho_{sigma rho nu}",
            "einstein": "G_{mu nu} = R_{mu nu} - (1/2) R g_{mu nu}",
            "kretschmann": "K = R^{rho sigma mu nu} R_{rho sigma mu nu}",
            "fd_order": 8,
            "fd_steps": steps.tolist(),
        },
        "metric": g.tolist(),
        "inverse_metric": g_inv.tolist(),
        "determinant": det_g,
        "eigenvalues": eigvals.tolist(),
        "signature": sig_str,
        "signature_counts": {"negative": n_neg, "positive": n_pos, "zero": n_zero},
        "signature_signs": sig_signs,
        "metric_sign": sgn_g,
        "christoffel": gamma.tolist(),
        "christoffel_nonzero": gamma_nz,
        "riemann": riemann.tolist(),
        "riemann_covariant": riemann_down.tolist(),
        "riemann_nonzero": riem_nz,
        "ricci": ricci.tolist(),
        "ricci_mixed": ricci_mixed.tolist(),
        "ricci_scalar": ricci_scalar,
        "ricci_squared": ricci_squared,
        "einstein": einstein.tolist(),
        "einstein_mixed": einstein_mixed.tolist(),
        "einstein_max_abs": float(np.max(np.abs(einstein))),
        "kretschmann_scalar": kretschmann,
        "invariants": {
            "inverse_metric_residual": inv_residual,
            "metric_compatibility_max_abs": metric_compat_res,
            "torsion_free_max_abs": torsion_res,
            "first_bianchi_max_abs": first_bianchi_antisym_res,
            "first_bianchi_cyclic_max_abs": first_bianchi_cyclic_res,
            "riemann_antisym_12_max_abs": r_antisym_12,
            "riemann_antisym_34_max_abs": r_antisym_34,
            "riemann_pair_sym_max_abs": r_pair_sym,
            "ricci_symmetry_max_abs": ricci_sym_res,
            "einstein_trace_residual": einstein_trace_res,
            "metric_compatible": metric_compat_res < 1e-10,
            "first_bianchi_satisfied": first_bianchi_cyclic_res < 1e-10,
        },
    }


# ===========================================================================
# MODE 2: ADAPTIVE RK45 GEODESIC INTEGRATOR & GR OBSERVABLES
# ===========================================================================
# Exact Dormand-Prince RK45 (DOPRI5) Butcher tableau
_DP_A21 = 1.0 / 5.0
_DP_A31, _DP_A32 = 3.0 / 40.0, 9.0 / 40.0
_DP_A41, _DP_A42, _DP_A43 = 44.0 / 45.0, -56.0 / 15.0, 32.0 / 9.0
_DP_A51, _DP_A52, _DP_A53, _DP_A54 = (
    19372.0 / 6561.0,
    -25360.0 / 2187.0,
    64448.0 / 6561.0,
    -212.0 / 729.0,
)
_DP_A61, _DP_A62, _DP_A63, _DP_A64, _DP_A65 = (
    9017.0 / 3168.0,
    -355.0 / 33.0,
    46732.0 / 5247.0,
    49.0 / 176.0,
    -5103.0 / 18656.0,
)
_DP_B1, _DP_B3, _DP_B4, _DP_B5, _DP_B6 = (
    35.0 / 384.0,
    500.0 / 1113.0,
    125.0 / 192.0,
    -2187.0 / 6784.0,
    11.0 / 84.0,
)
_DP_E1, _DP_E3, _DP_E4, _DP_E5, _DP_E6, _DP_E7 = (
    71.0 / 57600.0,
    -71.0 / 16695.0,
    71.0 / 1920.0,
    -17253.0 / 339200.0,
    22.0 / 525.0,
    -1.0 / 40.0,
)


def _hermite_eval(y0: np.ndarray, dy0: np.ndarray, y1: np.ndarray, dy1: np.ndarray, h: float, s: float) -> np.ndarray:
    """Cubic Hermite interpolation on [0, 1] for high-precision event localization."""
    s2 = s * s
    s3 = s2 * s
    h00 = 2.0 * s3 - 3.0 * s2 + 1.0
    h10 = s3 - 2.0 * s2 + s
    h01 = -2.0 * s3 + 3.0 * s2
    h11 = s3 - s2
    return h00 * y0 + h10 * (h * dy0) + h01 * y1 + h11 * (h * dy1)


def _bisect_hermite_root(
    event_fn: Callable[[np.ndarray], float],
    y0: np.ndarray,
    dy0: np.ndarray,
    y1: np.ndarray,
    dy1: np.ndarray,
    h: float,
) -> tuple[float, np.ndarray]:
    """Locate root s in [0, 1] where event_fn(hermite(s)) == 0 to ~1e-14."""
    lo, hi = 0.0, 1.0
    f_lo = event_fn(y0)
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        ym = _hermite_eval(y0, dy0, y1, dy1, h, mid)
        fm = event_fn(ym)
        if abs(fm) < 1e-15 or (hi - lo) < 1e-15:
            return mid, ym
        if (f_lo <= 0.0 and fm <= 0.0) or (f_lo >= 0.0 and fm >= 0.0):
            lo, f_lo = mid, fm
        else:
            hi = mid
    s_fin = 0.5 * (lo + hi)
    return s_fin, _hermite_eval(y0, dy0, y1, dy1, h, s_fin)


def _integrate_geodesic_rk45(
    spec: _MetricSpec,
    x0: np.ndarray,
    v0: np.ndarray,
    lam_start: float,
    lam_end: float,
    rtol: float = 1e-11,
    atol: float = 1e-13,
    max_steps: int = _MAX_RK45_STEPS,
    stop_event: Callable[[np.ndarray, np.ndarray, float], tuple[bool, float]] | None = None,
    event_fn: Callable[[np.ndarray], float] | None = None,
    event_direction: int = 0,
    max_events: int = 1,
    record_stride: int = 1,
) -> dict[str, Any]:
    """Adaptive Dormand-Prince RK45 integrator for the geodesic ODE with invariant tracking."""
    dim = spec.dim
    gamma_fn = spec.analytic_christoffel_fn if spec.analytic_christoffel_fn is not None else (
        lambda pos: _christoffel_fd6(spec.metric_fn, pos)
    )

    def _rhs(state: np.ndarray) -> np.ndarray:
        pos = state[:dim]
        vel = state[dim:]
        ok_d, msg = spec.domain_check_fn(pos)
        if not ok_d:
            raise ValueError(msg)
        # Guard against Schwarzschild/RN coordinate-horizon stiffness (t -> inf, g_rr -> inf as f(r) -> 0)
        if spec.name == "schwarzschild":
            r_cur = float(pos[1])
            r_s_val = float(spec.params_used["r_s"])
            if r_s_val > 0.0 and abs(1.0 - r_s_val / r_cur) < 2e-3:
                raise ValueError(f"Approached Schwarzschild coordinate horizon r={r_cur:.6g} (r_s={r_s_val:.6g})")
        elif spec.name == "reissner_nordstrom":
            r_cur = float(pos[1])
            r_s_val = float(spec.params_used["r_s"])
            r_q_val = float(spec.params_used["r_q"])
            if abs(1.0 - r_s_val / r_cur + (r_q_val * r_q_val) / (r_cur * r_cur)) < 2e-3:
                raise ValueError(f"Approached Reissner-Nordstrom coordinate horizon r={r_cur:.6g}")
        gam = gamma_fn(pos)
        acc = -np.einsum("lmn,m,n->l", gam, vel, vel)
        out = np.empty(2 * dim, dtype=np.float64)
        out[:dim] = vel
        out[dim:] = acc
        return out

    y = np.concatenate([x0.astype(np.float64), v0.astype(np.float64)])
    t = float(lam_start)
    t_end = float(lam_end)
    direction = 1.0 if t_end >= t else -1.0
    span = abs(t_end - t)

    # Initial invariants
    g_init = spec.metric_fn(x0)
    norm0 = float(v0 @ g_init @ v0)
    killing_indices = list(spec.cyclic_coords)
    killing0 = {idx: float((g_init @ v0)[idx]) for idx in killing_indices}

    max_norm_drift = 0.0
    max_killing_drift = {idx: 0.0 for idx in killing_indices}

    if span == 0.0:
        return {
            "status": "completed",
            "t_final": t,
            "x_final": x0.copy(),
            "v_final": v0.copy(),
            "steps": 0,
            "rejected_steps": 0,
            "norm_initial": norm0,
            "norm_final": norm0,
            "norm_max_abs_drift": 0.0,
            "killing_initial": killing0,
            "killing_final": dict(killing0),
            "killing_max_abs_drift": max_killing_drift,
            "events": [],
            "trajectory_t": [t],
            "trajectory_x": [x0.tolist()],
            "trajectory_v": [v0.tolist()],
        }

    k1 = _rhs(y)
    h = direction * min(0.05 * span, 0.25 / max(1.0, float(np.linalg.norm(k1))))
    if h == 0.0:
        h = direction * 1e-3

    traj_t: list[float] = [t]
    traj_x: list[list[float]] = [y[:dim].tolist()]
    traj_v: list[list[float]] = [y[dim:].tolist()]
    events_found: list[dict[str, Any]] = []

    steps = 0
    rejected = 0
    status = "completed"
    termination_reason = ""
    prev_ev = event_fn(y) if event_fn is not None else 0.0

    while (direction > 0.0 and t < t_end - 1e-15 * max(1.0, abs(t_end))) or (
        direction < 0.0 and t > t_end + 1e-15 * max(1.0, abs(t_end))
    ):
        if steps >= max_steps:
            status = "max_steps_reached"
            termination_reason = f"Reached max_steps={max_steps}"
            break

        if direction * (t + h - t_end) > 0.0:
            h = t_end - t

        try:
            k2 = _rhs(y + h * (_DP_A21 * k1))
            k3 = _rhs(y + h * (_DP_A31 * k1 + _DP_A32 * k2))
            k4 = _rhs(y + h * (_DP_A41 * k1 + _DP_A42 * k2 + _DP_A43 * k3))
            k5 = _rhs(y + h * (_DP_A51 * k1 + _DP_A52 * k2 + _DP_A53 * k3 + _DP_A54 * k4))
            k6 = _rhs(y + h * (_DP_A61 * k1 + _DP_A62 * k2 + _DP_A63 * k3 + _DP_A64 * k4 + _DP_A65 * k5))
            y_next = y + h * (_DP_B1 * k1 + _DP_B3 * k3 + _DP_B4 * k4 + _DP_B5 * k5 + _DP_B6 * k6)
            k7 = _rhs(y_next)
        except Exception as exc:
            # Approaching horizon / singularity: try halving step before stopping cleanly
            if abs(h) > 1e-11:
                h *= 0.25
                rejected += 1
                if rejected > max_steps:
                    status = "singularity_or_horizon_reached"
                    termination_reason = str(exc)
                    break
                continue
            status = "singularity_or_horizon_reached"
            termination_reason = str(exc)
            break

        err_vec = h * (
            _DP_E1 * k1 + _DP_E3 * k3 + _DP_E4 * k4 + _DP_E5 * k5 + _DP_E6 * k6 + _DP_E7 * k7
        )
        scale = atol + rtol * np.maximum(np.abs(y), np.abs(y_next))
        err_norm = float(np.sqrt(np.mean((err_vec / scale) ** 2)))

        if not math.isfinite(err_norm):
            h *= 0.25
            rejected += 1
            if abs(h) < 1e-12 or rejected > max_steps:
                status = "singularity_or_horizon_reached"
                termination_reason = "Non-finite step error near singularity"
                break
            continue

        if err_norm <= 1.0:
            # Accept step
            y_prev = y
            k1_prev = k1
            t_prev = t
            t = t + h
            y = y_next
            k1 = k7
            steps += 1

            # Update invariant conservation drift audit
            pos_now = y[:dim]
            vel_now = y[dim:]
            g_now = spec.metric_fn(pos_now)
            norm_now = float(vel_now @ g_now @ vel_now)
            drift = abs(norm_now - norm0)
            if drift > max_norm_drift:
                max_norm_drift = drift
            if killing_indices:
                cov_v = g_now @ vel_now
                for idx in killing_indices:
                    kd = abs(float(cov_v[idx]) - killing0[idx])
                    if kd > max_killing_drift[idx]:
                        max_killing_drift[idx] = kd

            # Optional root event detection via cubic Hermite interpolation
            if event_fn is not None:
                cur_ev = event_fn(y)
                crossed = False
                if steps > 1:
                    if event_direction > 0 and prev_ev < 0.0 and cur_ev >= 0.0:
                        crossed = True
                    elif event_direction < 0 and prev_ev > 0.0 and cur_ev <= 0.0:
                        crossed = True
                    elif event_direction == 0 and ((prev_ev < 0.0 <= cur_ev) or (prev_ev > 0.0 >= cur_ev)):
                        crossed = True
                prev_ev = cur_ev
                if crossed:
                    s_root, y_root = _bisect_hermite_root(event_fn, y_prev, k1_prev, y, k1, h)
                    h_ev = s_root * h
                    if abs(h_ev) > 1e-15:
                        try:
                            # Refine event state to full 5th-order RK45 accuracy (eliminates 3rd-order Hermite drift)
                            ek2 = _rhs(y_prev + h_ev * (_DP_A21 * k1_prev))
                            ek3 = _rhs(y_prev + h_ev * (_DP_A31 * k1_prev + _DP_A32 * ek2))
                            ek4 = _rhs(y_prev + h_ev * (_DP_A41 * k1_prev + _DP_A42 * ek2 + _DP_A43 * ek3))
                            ek5 = _rhs(y_prev + h_ev * (_DP_A51 * k1_prev + _DP_A52 * ek2 + _DP_A53 * ek3 + _DP_A54 * ek4))
                            ek6 = _rhs(y_prev + h_ev * (_DP_A61 * k1_prev + _DP_A62 * ek2 + _DP_A63 * ek3 + _DP_A64 * ek4 + _DP_A65 * ek5))
                            y_root = y_prev + h_ev * (_DP_B1 * k1_prev + _DP_B3 * ek3 + _DP_B4 * ek4 + _DP_B5 * ek5 + _DP_B6 * ek6)
                        except Exception:
                            pass
                    t_root = t_prev + h_ev
                    events_found.append({
                        "lambda": float(t_root),
                        "x": y_root[:dim].tolist(),
                        "v": y_root[dim:].tolist(),
                    })
                    if len(events_found) >= max_events:
                        t = t_root
                        y = y_root
                        status = "event_terminated"
                        break

            # Optional custom stop predicate
            if stop_event is not None:
                should_stop, _ = stop_event(y_prev, y, t)
                if should_stop:
                    status = "stop_condition_met"
                    break

            if steps % max(1, record_stride) == 0 and len(traj_t) < _MAX_TRAJECTORY_SAMPLES:
                traj_t.append(float(t))
                traj_x.append(pos_now.tolist())
                traj_v.append(vel_now.tolist())

            factor = 5.0 if err_norm == 0.0 else min(5.0, max(0.2, 0.9 * (err_norm ** -0.2)))
            h = h * factor
        else:
            rejected += 1
            factor = max(0.1, min(0.5, 0.9 * (err_norm ** -0.2)))
            h = h * factor
            if abs(h) < 1e-13:
                status = "step_underflow"
                termination_reason = "RK45 step size underflowed"
                break

    # Always append final state if not already last
    if len(traj_t) == 0 or abs(traj_t[-1] - t) > 1e-15:
        if len(traj_t) >= _MAX_TRAJECTORY_SAMPLES:
            traj_t[-1] = float(t)
            traj_x[-1] = y[:dim].tolist()
            traj_v[-1] = y[dim:].tolist()
        else:
            traj_t.append(float(t))
            traj_x.append(y[:dim].tolist())
            traj_v.append(y[dim:].tolist())

    x_fin = y[:dim].copy()
    v_fin = y[dim:].copy()
    g_fin = spec.metric_fn(x_fin)
    norm_fin = float(v_fin @ g_fin @ v_fin)
    cov_fin = g_fin @ v_fin
    killing_fin = {idx: float(cov_fin[idx]) for idx in killing_indices}
    max_norm_drift = max(max_norm_drift, abs(norm_fin - norm0))
    for idx in killing_indices:
        max_killing_drift[idx] = max(max_killing_drift[idx], abs(killing_fin[idx] - killing0[idx]))

    return {
        "status": status,
        "termination_reason": termination_reason,
        "t_final": float(t),
        "x_final": x_fin,
        "v_final": v_fin,
        "steps": steps,
        "rejected_steps": rejected,
        "norm_initial": norm0,
        "norm_final": norm_fin,
        "norm_max_abs_drift": max_norm_drift,
        "killing_initial": killing0,
        "killing_final": killing_fin,
        "killing_max_abs_drift": max_killing_drift,
        "events": events_found,
        "trajectory_t": traj_t,
        "trajectory_x": traj_x,
        "trajectory_v": traj_v,
    }


def _solve_geodesic_general(params: dict[str, Any]) -> dict[str, Any]:
    spec = _build_metric_spec(params)
    if "x0" not in params or "v0" not in params:
        raise ValueError("General geodesic integration requires 'x0' and 'v0'")
    x0 = _parse_point(params["x0"], spec.coords, "x0")
    ok_d, msg = spec.domain_check_fn(x0)
    if not ok_d:
        return {"ok": False, "error": msg}

    # Parse v0; allow v0[0] == None to auto-solve u^0 from geodesic_type (timelike / null)
    raw_v0 = params["v0"]
    g0 = spec.metric_fn(x0)
    dim = spec.dim
    if isinstance(raw_v0, dict):
        v0_list = [raw_v0.get(cn) for cn in spec.coords]
    elif isinstance(raw_v0, (list, tuple)) and len(raw_v0) == dim:
        v0_list = list(raw_v0)
    else:
        raise ValueError(f"'v0' must be a list of length {dim} or dict keyed by {spec.coords}")

    if v0_list[0] is None:
        gtype = str(params.get("geodesic_type", "timelike")).lower().strip()
        target_norm = -1.0 if gtype == "timelike" else (0.0 if gtype == "null" else 1.0)
        v_sp = np.array([0.0] + [_as_finite_float(v0_list[i], f"v0[{i}]") for i in range(1, dim)], dtype=np.float64)
        # Solve g00 * u0^2 + 2 * (sum_{j>0} g0j vj) * u0 + (v_sp^T g v_sp - target_norm) = 0
        A = float(g0[0, 0])
        B = 2.0 * float(np.dot(g0[0, 1:], v_sp[1:]))
        C = float(v_sp @ g0 @ v_sp) - target_norm
        disc = B * B - 4.0 * A * C
        if abs(A) < 1e-14 or disc < -1e-12:
            return {"ok": False, "error": f"Cannot auto-normalize v0[0] for geodesic_type='{gtype}' (disc={disc:.3e})"}
        disc = max(0.0, disc)
        # Future-directed root (positive u^0)
        r1 = (-B + math.sqrt(disc)) / (2.0 * A)
        r2 = (-B - math.sqrt(disc)) / (2.0 * A)
        v_sp[0] = max(r1, r2)
        v0 = v_sp
    else:
        v0 = np.asarray([_as_finite_float(v0_list[i], f"v0[{i}]") for i in range(dim)], dtype=np.float64)

    span_raw = params.get("lambda_span", params.get("t_span", [0.0, 10.0]))
    if not isinstance(span_raw, (list, tuple)) or len(span_raw) != 2:
        raise ValueError("lambda_span must be [lambda_start, lambda_end]")
    lam0 = _as_finite_float(span_raw[0], "lambda_span[0]")
    lam1 = _as_finite_float(span_raw[1], "lambda_span[1]")

    rtol = _as_finite_float(params.get("rtol", 1e-11), "rtol")
    atol = _as_finite_float(params.get("atol", 1e-13), "atol")
    max_steps = _as_strict_int(params.get("max_steps", 20_000), "max_steps")
    if max_steps < 1 or max_steps > _MAX_RK45_STEPS:
        return {"ok": False, "error": f"max_steps must be in [1, {_MAX_RK45_STEPS}]"}
    if rtol <= 0.0 or atol <= 0.0:
        return {"ok": False, "error": "rtol and atol must be > 0"}

    # Detect cyclic coordinates for custom metrics too (checking ||d_k g|| == 0 at x0)
    if not spec.cyclic_coords and spec.name == "custom":
        _, dg0, _, _ = _fd6_metric_derivatives(spec.metric_fn, x0, need_second=False)
        for k in range(dim):
            if float(np.max(np.abs(dg0[k]))) < 1e-11:
                spec.cyclic_coords.append(k)

    res = _integrate_geodesic_rk45(spec, x0, v0, lam0, lam1, rtol=rtol, atol=atol, max_steps=max_steps)

    norm0 = res["norm_initial"]
    if norm0 < -1e-9:
        causal_class = "timelike"
    elif abs(norm0) <= 1e-9:
        causal_class = "null"
    else:
        causal_class = "spacelike_or_riemannian"

    killing_report: dict[str, dict[str, float]] = {}
    for idx, val0 in res["killing_initial"].items():
        cname = spec.coords[idx]
        killing_report[cname] = {
            "initial": val0,
            "final": res["killing_final"][idx],
            "max_abs_drift": res["killing_max_abs_drift"][idx],
        }
    if spec.name in ("schwarzschild", "reissner_nordstrom"):
        killing_report["specific_energy_E"] = {
            "initial": -res["killing_initial"][0],
            "final": -res["killing_final"][0],
            "max_abs_drift": res["killing_max_abs_drift"][0],
        }
        killing_report["specific_angular_momentum_L"] = {
            "initial": res["killing_initial"][3],
            "final": res["killing_final"][3],
            "max_abs_drift": res["killing_max_abs_drift"][3],
        }

    include_traj = bool(params.get("return_trajectory", False))
    out: dict[str, Any] = {
        "ok": True,
        "mode": "geodesic_integrator",
        "op": "integrate",
        "metric_name": spec.name,
        "coords": spec.coords,
        "status": res["status"],
        "lambda_span": [lam0, res["t_final"]],
        "steps": res["steps"],
        "rejected_steps": res["rejected_steps"],
        "geodesic_class": causal_class,
        "x_initial": x0.tolist(),
        "v_initial": v0.tolist(),
        "x_final": res["x_final"].tolist(),
        "v_final": res["v_final"].tolist(),
        "norm_initial": norm0,
        "norm_final": res["norm_final"],
        "norm_max_abs_drift": res["norm_max_abs_drift"],
        "killing_invariants": killing_report,
        "n_trajectory_points": len(res["trajectory_t"]),
    }
    if res["termination_reason"]:
        out["termination_reason"] = res["termination_reason"]
    if include_traj:
        out["trajectory"] = {
            "lambda": res["trajectory_t"],
            "x": res["trajectory_x"],
            "v": res["trajectory_v"],
        }
    return out


def _solve_photon_sphere(params: dict[str, Any]) -> dict[str, Any]:
    """Verify exact Schwarzschild photon sphere r_ph = (3/2) r_s via analytic & live RK45 geodesic."""
    r_s, c = _resolve_schwarzschild_rs(params)
    if r_s <= 0.0:
        return {"ok": False, "error": "photon_sphere requires r_s > 0"}

    r_ph = 1.5 * r_s
    b_crit = 1.5 * math.sqrt(3.0) * r_s
    lyapunov_coord_time = (2.0 * c) / (3.0 * math.sqrt(3.0) * r_s)
    delta_phi = _as_finite_float(params.get("delta_phi", 1.0), "delta_phi")
    if delta_phi <= 0.0 or delta_phi > 2.0 * math.pi:
        return {"ok": False, "error": "delta_phi for photon_sphere live check must be in (0, 2*pi]"}

    # Dimensionless integration with S = r_s, c_hat = 1 (so r_s_hat = 1, r_ph_hat = 1.5)
    spec_dimless = _build_metric_spec({"metric": "schwarzschild", "r_s": 1.0, "c": 1.0})
    r_ph_hat = 1.5
    f_ph = 1.0 - 1.0 / r_ph_hat  # exact 1/3
    ut0 = 1.0
    uphi0 = math.sqrt(f_ph) / r_ph_hat  # exact 2 / (3*sqrt(3))
    x0 = np.array([0.0, r_ph_hat, 0.5 * math.pi, 0.0], dtype=np.float64)
    v0 = np.array([ut0, 0.0, 0.0, uphi0], dtype=np.float64)

    # Check exact radial acceleration vanishes at r_ph
    gam0 = spec_dimless.analytic_christoffel_fn(x0)  # type: ignore[misc]
    acc0 = -np.einsum("lmn,m,n->l", gam0, v0, v0)
    radial_accel_at_rph = float(abs(acc0[1]))

    lam_end = delta_phi / uphi0
    rk = _integrate_geodesic_rk45(spec_dimless, x0, v0, 0.0, lam_end, rtol=1e-12, atol=1e-14)
    radii_hat = np.array([pt[1] for pt in rk["trajectory_x"]], dtype=np.float64)
    max_r_rel_drift = float(np.max(np.abs(radii_hat - r_ph_hat)) / r_ph_hat)

    # Instability verification: small outward & inward perturbations
    # Near r_ph, delta(phi) ~ delta_0 * cosh(phi), so delta_0=1e-4 requires Delta phi >= 14 to reach O(1)
    eps = 1e-4
    probe_lam = 18.0 / uphi0
    # Outward perturbation r = r_ph * (1 + eps) -> escapes to larger r
    r_out = r_ph_hat * (1.0 + eps)
    f_out = 1.0 - 1.0 / r_out
    v_out = np.array([1.0, 0.0, 0.0, math.sqrt(f_out) / r_out], dtype=np.float64)
    rk_out = _integrate_geodesic_rk45(
        spec_dimless,
        np.array([0.0, r_out, 0.5 * math.pi, 0.0]),
        v_out,
        0.0,
        probe_lam,
        rtol=1e-10,
        atol=1e-12,
        stop_event=lambda _yp, yn, _t: (bool(yn[1] > 3.0 * r_ph_hat), 0.0),
    )
    outward_escapes = bool(float(rk_out["x_final"][1]) > 1.5 * r_ph_hat)

    # Inward perturbation r = r_ph * (1 - eps) -> plunges toward event horizon r_s
    r_in = r_ph_hat * (1.0 - eps)
    f_in = 1.0 - 1.0 / r_in
    v_in = np.array([1.0, 0.0, 0.0, math.sqrt(f_in) / r_in], dtype=np.float64)
    rk_in = _integrate_geodesic_rk45(
        spec_dimless,
        np.array([0.0, r_in, 0.5 * math.pi, 0.0]),
        v_in,
        0.0,
        probe_lam,
        rtol=1e-10,
        atol=1e-12,
        stop_event=lambda _yp, yn, _t: (bool(yn[1] < 1.05), 0.0),
    )
    inward_plunges = bool(float(rk_in["x_final"][1]) < 1.1 * 1.0)

    return {
        "ok": True,
        "mode": "geodesic_integrator",
        "op": "photon_sphere",
        "r_s": r_s,
        "c": c,
        "r_photon_sphere": r_ph,
        "r_ph_over_r_s": 1.5,
        "b_critical": b_crit,
        "black_hole_shadow_radius": b_crit,
        "lyapunov_exponent_coord_time": lyapunov_coord_time,
        "equilibrium_verification": {
            "delta_phi_integrated_rad": float(rk["x_final"][3]),
            "initial_radial_acceleration_abs": radial_accel_at_rph,
            "max_relative_radius_drift": max_r_rel_drift,
            "null_norm_initial": rk["norm_initial"],
            "null_norm_max_abs_drift": rk["norm_max_abs_drift"],
            "energy_max_abs_drift": rk["killing_max_abs_drift"][0],
            "angular_momentum_max_abs_drift": rk["killing_max_abs_drift"][3],
            "steps": rk["steps"],
        },
        "instability_verification": {
            "perturbation_rel": eps,
            "outward_perturbation_final_r_over_rs": float(rk_out["x_final"][1]),
            "outward_escapes": outward_escapes,
            "inward_perturbation_final_r_over_rs": float(rk_in["x_final"][1]),
            "inward_plunges": inward_plunges,
            "is_unstable_equilibrium": outward_escapes and inward_plunges and radial_accel_at_rph < 1e-13,
        },
    }


def _solve_gravitational_lensing(params: dict[str, Any]) -> dict[str, Any]:
    """Exact Schwarzschild null-geodesic light deflection via RK45 + asymptotic tail vs 2 r_s / b."""
    r_s, c = _resolve_schwarzschild_rs(params)
    if r_s <= 0.0:
        return {"ok": False, "error": "gravitational_lensing requires r_s > 0"}
    if "b" not in params and "impact_parameter" not in params:
        return {"ok": False, "error": "gravitational_lensing requires impact parameter 'b'"}
    b = _as_finite_float(params.get("b", params.get("impact_parameter")), "b")
    if b <= 0.0:
        return {"ok": False, "error": "Impact parameter 'b' must be > 0"}

    b_crit = 1.5 * math.sqrt(3.0) * r_s
    if b <= b_crit * (1.0 + 1e-12):
        return {
            "ok": True,
            "mode": "geodesic_integrator",
            "op": "gravitational_lensing",
            "r_s": r_s,
            "b": b,
            "b_critical": b_crit,
            "captured": True,
            "deflection_weak_field_rad": 2.0 * r_s / b,
            "note": "Impact parameter b <= b_crit = (3*sqrt(3)/2)*r_s; photon is captured by the black hole.",
        }

    # Dimensionless rescaling by impact parameter S = b: b_hat = 1, r_s_hat = r_s / b
    u = r_s / b
    # Exact closest approach root of r^3 - r + u = 0 in (1.5*u, 1.0)
    cos_arg = max(-1.0, min(1.0, -1.5 * math.sqrt(3.0) * u))
    r_min_hat = (2.0 / math.sqrt(3.0)) * math.cos(math.acos(cos_arg) / 3.0)
    # 3 Newton-Raphson polish steps for full 16-digit precision
    for _ in range(4):
        poly = r_min_hat ** 3 - r_min_hat + u
        dpoly = 3.0 * r_min_hat * r_min_hat - 1.0
        r_min_hat -= poly / dpoly
    r_min = r_min_hat * b

    # Null geodesic starting at closest approach (t=0, r=r_min_hat, theta=pi/2, phi=0)
    # E_hat = 1, L_hat = b_hat = 1, dr/dlambda = 0 -> outward motion driven by d^2r/dlambda^2 > 0
    spec_hat = _build_metric_spec({"metric": "schwarzschild", "r_s": u, "c": 1.0})
    f_min = 1.0 - u / r_min_hat
    x0 = np.array([0.0, r_min_hat, 0.5 * math.pi, 0.0], dtype=np.float64)
    v0 = np.array([1.0 / f_min, 0.0, 0.0, 1.0 / (r_min_hat * r_min_hat)], dtype=np.float64)

    # Integrate outward to R_max_hat (default 500 * b; tail error O(u/R^4) < 1e-12)
    # Use ultra-tight atol=1e-20 so u^phi ~ 1/r^2 remains controlled by rtol=1e-12 even at large r!
    r_max_hat = _as_finite_float(params.get("r_max_over_b", 500.0), "r_max_over_b")
    if r_max_hat < 50.0:
        r_max_hat = 50.0

    rk = _integrate_geodesic_rk45(
        spec_hat,
        x0,
        v0,
        0.0,
        2.0 * r_max_hat,
        rtol=1e-13,
        atol=1e-21,
        max_steps=30_000,
        event_fn=lambda st: float(st[1] - r_max_hat),
        event_direction=1,
        max_events=1,
    )

    r_end = float(rk["x_final"][1])
    phi_end = float(rk["x_final"][3])
    # Exact asymptotic tail integral from r_end to infinity:
    # int_{r_end}^inf dr / (r^2 * sqrt(1 - (1 - u/r)/r^2)) = arcsin(1/r_end) + u / (2 * r_end^2) + O(u/r_end^4)
    phi_tail = math.asin(min(1.0, 1.0 / r_end)) + 0.5 * u / (r_end * r_end)
    phi_inf = phi_end + phi_tail
    deflection_geo = 2.0 * phi_inf - math.pi

    deflection_weak = 2.0 * u
    deflection_2pn = 2.0 * u + (15.0 * math.pi / 16.0) * (u * u)
    arcsec_per_rad = 180.0 * 3600.0 / math.pi

    return {
        "ok": True,
        "mode": "geodesic_integrator",
        "op": "gravitational_lensing",
        "r_s": r_s,
        "c": c,
        "b": b,
        "b_critical": b_crit,
        "r_s_over_b": u,
        "captured": False,
        "closest_approach_r_min": r_min,
        "deflection_geodesic_rad": deflection_geo,
        "deflection_geodesic_arcsec": deflection_geo * arcsec_per_rad,
        "deflection_weak_field_rad": deflection_weak,
        "deflection_weak_field_arcsec": deflection_weak * arcsec_per_rad,
        "deflection_2pn_rad": deflection_2pn,
        "rel_error_vs_weak_field": abs(deflection_geo - deflection_weak) / max(1e-30, abs(deflection_weak)),
        "rel_error_vs_2pn": abs(deflection_geo - deflection_2pn) / max(1e-30, abs(deflection_2pn)),
        "rk45_audit": {
            "steps": rk["steps"],
            "r_max_over_b_reached": r_end,
            "null_norm_initial": rk["norm_initial"],
            "null_norm_max_abs_drift": rk["norm_max_abs_drift"],
            "energy_max_abs_drift": rk["killing_max_abs_drift"][0],
            "angular_momentum_max_abs_drift": rk["killing_max_abs_drift"][3],
        },
    }


def _solve_schwarzschild_orbit_or_precession(params: dict[str, Any], op_name: str) -> dict[str, Any]:
    """Exact Schwarzschild circular/elliptical timelike orbits & anomalous perihelion precession."""
    r_s, c = _resolve_schwarzschild_rs(params)
    if r_s <= 0.0:
        return {"ok": False, "error": f"{op_name} requires r_s > 0"}

    n_orbits = _as_strict_int(params.get("n_orbits", 1), "n_orbits")
    if n_orbits < 1 or n_orbits > _MAX_ORBITS:
        return {"ok": False, "error": f"n_orbits must be in [1, {_MAX_ORBITS}]"}

    # Determine orbit geometry: circular (r0) or elliptical (a, e) or (r_peri, r_apo)
    if "r_peri" in params and "r_apo" in params:
        r_p = _as_finite_float(params["r_peri"], "r_peri")
        r_a = _as_finite_float(params["r_apo"], "r_apo")
        if r_p <= 0.0 or r_a < r_p:
            return {"ok": False, "error": "Require 0 < r_peri <= r_apo"}
        a = 0.5 * (r_p + r_a)
        e = (r_a - r_p) / (r_a + r_p)
    elif "semi_major_axis" in params or "a" in params:
        a = _as_finite_float(params.get("semi_major_axis", params.get("a")), "semi_major_axis")
        e = _as_finite_float(params.get("eccentricity", params.get("e", 0.0)), "eccentricity")
        if a <= 0.0 or not (0.0 <= e < 1.0):
            return {"ok": False, "error": "Require semi_major_axis > 0 and 0 <= eccentricity < 1"}
        r_p = a * (1.0 - e)
        r_a = a * (1.0 + e)
    elif "r0" in params:
        r_p = _as_finite_float(params["r0"], "r0")
        a = r_p
        e = 0.0
        r_a = r_p
    else:
        return {"ok": False, "error": f"{op_name} requires 'r0' (circular) or 'semi_major_axis'+'eccentricity' or 'r_peri'+'r_apo'"}

    # Semi-latus rectum p = a * (1 - e^2)
    p_slr = a * (1.0 - e * e)
    r_isco = 3.0 * r_s
    r_ph = 1.5 * r_s

    # Exact 1PN Einstein perihelion precession: Delta varpi = 6 pi G M / (a c^2 (1 - e^2)) = 3 pi r_s / p
    precession_1pn = 3.0 * math.pi * r_s / p_slr
    arcsec_per_rad = 180.0 * 3600.0 / math.pi

    if e == 0.0:
        # Exact circular timelike geodesic at r0 = a (exists for r0 > 1.5 r_s, stable for r0 >= 3 r_s)
        if a <= r_ph * (1.0 + 1e-9):
            return {"ok": False, "error": f"No timelike circular orbit exists for r0 <= r_ph = {r_ph}"}
        # Dimensionless scaling by S = a: a_hat = 1, r_s_hat = r_s / a
        u = r_s / a
        denom = 1.0 - 1.5 * u
        E_spec = (1.0 - u) / math.sqrt(denom)
        L_hat = math.sqrt(0.5 * u / denom)
        ut0 = 1.0 / math.sqrt(denom)
        uphi0 = math.sqrt(0.5 * u) / math.sqrt(denom)  # dphi / dtau_hat
        omega_coord = math.sqrt(0.5 * u)  # dphi / dt_hat = sqrt(GM / a^3) * (a/c)
        tau_period_hat = 2.0 * math.pi / uphi0
        t_period_hat = 2.0 * math.pi / omega_coord

        spec_hat = _build_metric_spec({"metric": "schwarzschild", "r_s": u, "c": 1.0})
        x0 = np.array([0.0, 1.0, 0.5 * math.pi, 0.0], dtype=np.float64)
        v0 = np.array([ut0, 0.0, 0.0, uphi0], dtype=np.float64)
        rk = _integrate_geodesic_rk45(
            spec_hat, x0, v0, 0.0, n_orbits * tau_period_hat, rtol=1e-12, atol=1e-14
        )
        radii_hat = np.array([pt[1] for pt in rk["trajectory_x"]], dtype=np.float64)
        max_r_rel_drift = float(np.max(np.abs(radii_hat - 1.0)))
        phi_swept = float(rk["x_final"][3])

        return {
            "ok": True,
            "mode": "geodesic_integrator",
            "op": op_name,
            "orbit_type": "circular",
            "r_s": r_s,
            "c": c,
            "r0": a,
            "r_isco": r_isco,
            "r_photon_sphere": r_ph,
            "is_stable_circular": bool(a >= r_isco),
            "specific_energy_E": E_spec,
            "specific_angular_momentum_L": L_hat * a * c,
            "angular_velocity_coord_time": omega_coord * c / a,
            "orbital_period_coord_time": t_period_hat * a / c,
            "orbital_period_proper_time": tau_period_hat * a / c,
            "n_orbits": n_orbits,
            "phi_swept_rad": phi_swept,
            "phi_error_vs_2pi_n": abs(phi_swept - 2.0 * math.pi * n_orbits),
            "max_relative_radius_drift": max_r_rel_drift,
            "precession_1pn_rad_per_orbit": precession_1pn,
            "precession_1pn_arcsec_per_orbit": precession_1pn * arcsec_per_rad,
            "rk45_audit": {
                "steps": rk["steps"],
                "norm_initial": rk["norm_initial"],
                "norm_final": rk["norm_final"],
                "norm_max_abs_drift": rk["norm_max_abs_drift"],
                "energy_max_abs_drift": rk["killing_max_abs_drift"][0],
                "angular_momentum_max_abs_drift": rk["killing_max_abs_drift"][3],
            },
        }

    # Bound elliptical orbit: Darwin separatrix condition p > r_s * (3 + e)
    separatrix = r_s * (3.0 + e)
    if p_slr <= separatrix * (1.0 + 1e-6):
        return {
            "ok": False,
            "error": (
                f"Orbit violates Schwarzschild bound-orbit separatrix p > r_s*(3+e): "
                f"p={p_slr:.6g} <= {separatrix:.6g}"
            ),
        }

    # Dimensionless scaling by semi-major axis S = a: a_hat = 1, r_s_hat = r_s / a
    u = r_s / a
    p_hat = 1.0 - e * e
    rp_hat = 1.0 - e
    ra_hat = 1.0 + e

    # Exact GR angular momentum & energy giving exact turning points rp_hat and ra_hat:
    # L_hat^2 = u * p_hat^2 / (2 * p_hat - u * (3 + e^2))
    denom_L = 2.0 * p_hat - u * (3.0 + e * e)
    if denom_L <= 0.0:
        return {"ok": False, "error": "Invalid bound orbit parameters (denominator <= 0)"}
    L_hat = math.sqrt((u * p_hat * p_hat) / denom_L)
    fp = 1.0 - u / rp_hat
    E_spec = math.sqrt(fp * (1.0 + (L_hat * L_hat) / (rp_hat * rp_hat)))

    # Initial conditions right at perihelion (r = rp_hat, dr/dtau = 0)
    ut0 = E_spec / fp
    uphi0 = L_hat / (rp_hat * rp_hat)
    spec_hat = _build_metric_spec({"metric": "schwarzschild", "r_s": u, "c": 1.0})
    x0 = np.array([0.0, rp_hat, 0.5 * math.pi, 0.0], dtype=np.float64)
    v0 = np.array([ut0, 0.0, 0.0, uphi0], dtype=np.float64)

    # Keplerian period estimate T_hat ~ 2*pi / sqrt(u / 2) = 2*pi*sqrt(2/u); pad generously
    t_orb_est = 2.0 * math.pi * math.sqrt(2.0 / u)
    lam_max = 1.6 * n_orbits * t_orb_est

    # Detect perihelion passages: radial velocity v^r = state[5] crosses 0 from negative to positive
    rk = _integrate_geodesic_rk45(
        spec_hat,
        x0,
        v0,
        0.0,
        lam_max,
        rtol=1e-12,
        atol=1e-14,
        max_steps=40_000,
        event_fn=lambda st: float(st[5]),
        event_direction=1,
        max_events=n_orbits,
    )

    if len(rk["events"]) < n_orbits:
        return {
            "ok": False,
            "error": (
                f"Failed to complete {n_orbits} perihelion passages within budget "
                f"(found {len(rk['events'])}, status={rk['status']})"
            ),
        }

    # Extract per-orbit precession from exact Hermite-interpolated perihelion events
    phi_peris = [0.0] + [float(ev["x"][3]) for ev in rk["events"]]
    r_peris = [float(ev["x"][1]) * a for ev in rk["events"]]
    per_orbit_precessions = [phi_peris[k + 1] - phi_peris[k] - 2.0 * math.pi for k in range(n_orbits)]
    prec_mean = float(np.mean(per_orbit_precessions))
    radii_hat = np.array([pt[1] for pt in rk["trajectory_x"]], dtype=np.float64)
    r_apo_obs = float(np.max(radii_hat)) * a

    # Exact strong-field Schwarzschild precession via complete elliptic integral K(k) (Gauss AGM)
    # Binet roots: u1 = (1-e)/p, u2 = (1+e)/p, u3 = 1/r_s - 2/p
    eps_mp = 0.5 * u / p_hat  # M / p = r_s / (2 * p)
    denom_k = 1.0 - 2.0 * (3.0 - e) * eps_mp
    k2 = (4.0 * e * eps_mp) / denom_k
    agm_a, agm_b = 1.0, math.sqrt(max(0.0, 1.0 - k2))
    for _ in range(12):
        agm_a, agm_b = 0.5 * (agm_a + agm_b), math.sqrt(agm_a * agm_b)
        if abs(agm_a - agm_b) < 1e-15:
            break
    K_ellip = 0.5 * math.pi / agm_a
    precession_exact_elliptic = (4.0 / math.sqrt(denom_k)) * K_ellip - 2.0 * math.pi

    return {
        "ok": True,
        "mode": "geodesic_integrator",
        "op": op_name,
        "orbit_type": "elliptical",
        "r_s": r_s,
        "c": c,
        "semi_major_axis": a,
        "eccentricity": e,
        "semi_latus_rectum": p_slr,
        "r_peri": r_p,
        "r_apo": r_a,
        "r_peri_observed": r_peris[-1],
        "r_apo_observed": r_apo_obs,
        "r_isco": r_isco,
        "specific_energy_E": E_spec,
        "specific_angular_momentum_L": L_hat * a * c,
        "n_orbits": n_orbits,
        "precession_geodesic_rad_per_orbit": prec_mean,
        "precession_geodesic_arcsec_per_orbit": prec_mean * arcsec_per_rad,
        "precession_exact_elliptic_rad_per_orbit": precession_exact_elliptic,
        "precession_1pn_rad_per_orbit": precession_1pn,
        "precession_1pn_arcsec_per_orbit": precession_1pn * arcsec_per_rad,
        "per_orbit_precessions_rad": per_orbit_precessions,
        "rel_error_vs_exact_elliptic": abs(prec_mean - precession_exact_elliptic) / max(1e-30, abs(precession_exact_elliptic)),
        "rel_error_vs_1pn": abs(prec_mean - precession_1pn) / max(1e-30, abs(precession_1pn)),
        "rk45_audit": {
            "steps": rk["steps"],
            "norm_initial": rk["norm_initial"],
            "norm_final": rk["norm_final"],
            "norm_max_abs_drift": rk["norm_max_abs_drift"],
            "energy_max_abs_drift": rk["killing_max_abs_drift"][0],
            "angular_momentum_max_abs_drift": rk["killing_max_abs_drift"][3],
        },
    }


def solve_geodesic_integrator(params: dict[str, Any]) -> dict[str, Any]:
    op = str(params.get("op", "integrate")).lower().strip()
    if op in ("integrate", "geodesic", "general"):
        return _solve_geodesic_general(params)
    if op in ("photon_sphere", "photon"):
        return _solve_photon_sphere(params)
    if op in ("gravitational_lensing", "lensing", "light_bending"):
        return _solve_gravitational_lensing(params)
    if op in ("schwarzschild_orbit", "orbit", "circular_orbit", "elliptical_orbit"):
        return _solve_schwarzschild_orbit_or_precession(params, "schwarzschild_orbit")
    if op in ("perihelion_precession", "precession"):
        return _solve_schwarzschild_orbit_or_precession(params, "perihelion_precession")
    return {
        "ok": False,
        "error": (
            f"Unknown geodesic_integrator op '{op}'; use integrate, schwarzschild_orbit, "
            "photon_sphere, gravitational_lensing, or perihelion_precession"
        ),
    }


# ===========================================================================
# MODE 3: EXACT EXTERIOR CALCULUS & DISCRETE EXTERIOR DERIVATIVE (n <= 6)
# ===========================================================================
def _basis_indices(n: int, k: int) -> list[tuple[int, ...]]:
    if k < 0 or k > n:
        return []
    return list(itertools.combinations(range(n), k))


def _perm_sign_sort(seq: tuple[int, ...]) -> tuple[int, tuple[int, ...]]:
    """Return (sign, sorted_tuple); sign == 0 if any repeated index exists."""
    arr = list(seq)
    if len(set(arr)) != len(arr):
        return 0, ()
    inversions = 0
    m = len(arr)
    for i in range(m):
        for j in range(i + 1, m):
            if arr[i] > arr[j]:
                inversions += 1
    return (-1 if (inversions % 2 == 1) else 1), tuple(sorted(arr))


def _merge_sign(left: tuple[int, ...], right: tuple[int, ...]) -> tuple[int, tuple[int, ...]]:
    """Compute sign and sorted union of two sorted tuples; returns (0, ()) if they intersect."""
    return _perm_sign_sort(left + right)


def _format_basis_label(idx: tuple[int, ...], coords: list[str]) -> str:
    if not idx:
        return "1"
    return "^".join(f"d{coords[i]}" for i in idx)


def _parse_kform(
    raw: Any,
    n: int,
    coords: list[str],
    expected_degree: int | None = None,
) -> tuple[int, dict[tuple[int, ...], float]]:
    """Parse a k-form from dict {degree, components}, index-map dict, scalar (0-form), or 1-form list."""
    coord_map = {c: i for i, c in enumerate(coords)}
    coord_map.update({f"d{c}": i for i, c in enumerate(coords)})

    def _parse_multi_index(key: Any) -> tuple[int, ...]:
        if isinstance(key, tuple):
            return tuple(_as_strict_int(v, "index") for v in key)
        s = str(key).strip()
        if s in ("", "1", "()"):
            return ()
        if "^" in s:
            parts = [p.strip() for p in s.split("^") if p.strip()]
        elif "," in s:
            parts = [p.strip() for p in s.strip("()[]").split(",") if p.strip()]
        elif " " in s:
            parts = [p.strip() for p in s.split() if p.strip()]
        elif all(ch.isdigit() for ch in s):
            parts = list(s)
        else:
            parts = [s]
        out: list[int] = []
        for p in parts:
            if p in coord_map:
                idx = coord_map[p]
            else:
                idx = _as_strict_int(p, "form_index")
            if idx < 0 or idx >= n:
                raise ValueError(f"Form basis index {idx} out of range [0, {n - 1}]")
            out.append(idx)
        return tuple(out)

    # Scalar -> 0-form
    if isinstance(raw, (int, float, np.integer, np.floating)) and not isinstance(raw, bool):
        k = 0
        if expected_degree is not None and expected_degree != 0:
            raise ValueError(f"Expected {expected_degree}-form, got scalar 0-form")
        return k, {(): _as_finite_float(raw, "0-form")}

    # List -> 1-form (or 0-form if len 1 and expected_degree == 0)
    if isinstance(raw, list):
        if expected_degree == 0 and len(raw) == 1:
            return 0, {(): _as_finite_float(raw[0], "0-form")}
        if expected_degree is not None:
            basis = _basis_indices(n, expected_degree)
            if len(raw) != len(basis):
                raise ValueError(
                    f"Expected {len(basis)} components for {expected_degree}-form in R^{n}, got {len(raw)}"
                )
            return expected_degree, {b: _as_finite_float(raw[i], f"comp[{i}]") for i, b in enumerate(basis)}
        if len(raw) == n:
            return 1, {(i,): _as_finite_float(raw[i], f"comp[{i}]") for i in range(n)}
        raise ValueError(f"Ambiguous list length {len(raw)} for form in R^{n}; pass {{'degree': k, 'components': [...]}}")

    if isinstance(raw, dict):
        if "degree" in raw and "components" in raw:
            k = _as_strict_int(raw["degree"], "degree")
            if k < 0 or k > n:
                raise ValueError(f"Form degree {k} must be in [0, {n}]")
            if expected_degree is not None and k != expected_degree:
                raise ValueError(f"Expected degree {expected_degree}, got {k}")
            comps_raw = raw["components"]
            basis = _basis_indices(n, k)
            if isinstance(comps_raw, list):
                if len(comps_raw) != len(basis):
                    raise ValueError(f"Degree-{k} form in R^{n} needs {len(basis)} components, got {len(comps_raw)}")
                return k, {b: _as_finite_float(comps_raw[i], f"comp[{i}]") for i, b in enumerate(basis)}
            if isinstance(comps_raw, dict):
                comps = {b: 0.0 for b in basis}
                for key, val in comps_raw.items():
                    idx = _parse_multi_index(key)
                    if len(idx) != k:
                        raise ValueError(f"Index {key!r} has length {len(idx)} != degree {k}")
                    sgn, s_idx = _perm_sign_sort(idx)
                    if sgn != 0:
                        comps[s_idx] += sgn * _as_finite_float(val, f"comp[{key}]")
                return k, comps
            raise ValueError("'components' must be a list or index-keyed dictionary")

        # Bare index-keyed dictionary (infer degree from keys)
        if not raw:
            k = 0 if expected_degree is None else expected_degree
            return k, {b: 0.0 for b in _basis_indices(n, k)}
        parsed_entries: list[tuple[tuple[int, ...], float]] = []
        degrees_seen: set[int] = set()
        for key, val in raw.items():
            idx = _parse_multi_index(key)
            degrees_seen.add(len(idx))
            parsed_entries.append((idx, _as_finite_float(val, f"form[{key}]")))
        if len(degrees_seen) != 1:
            raise ValueError(f"Inhomogeneous form degrees in dictionary: {sorted(degrees_seen)}")
        k = next(iter(degrees_seen))
        if expected_degree is not None and k != expected_degree:
            raise ValueError(f"Expected degree {expected_degree}, got {k}")
        basis = _basis_indices(n, k)
        comps = {b: 0.0 for b in basis}
        for idx, val in parsed_entries:
            sgn, s_idx = _perm_sign_sort(idx)
            if sgn != 0:
                comps[s_idx] += sgn * val
        return k, comps

    raise ValueError(f"Unsupported form specification type: {type(raw).__name__}")


def _form_to_dict(
    n: int,
    k: int,
    comps: dict[tuple[int, ...], float],
    coords: list[str],
) -> dict[str, Any]:
    if k < 0 or k > n:
        return {
            "degree": k,
            "dim": n,
            "basis": [],
            "components": [],
            "nonzero": {},
            "is_zero": True,
        }
    basis = _basis_indices(n, k)
    vec = [0.0 if abs(comps.get(b, 0.0)) < 1e-15 else float(comps.get(b, 0.0)) for b in basis]
    labels = [_format_basis_label(b, coords) for b in basis]
    nz = {labels[i]: vec[i] for i in range(len(basis)) if abs(vec[i]) > 1e-13}
    return {
        "degree": k,
        "dim": n,
        "basis": labels,
        "components": vec,
        "nonzero": nz,
        "is_zero": len(nz) == 0,
    }


def _wedge_forms(
    n: int,
    p: int,
    alpha: dict[tuple[int, ...], float],
    q: int,
    beta: dict[tuple[int, ...], float],
) -> tuple[int, dict[tuple[int, ...], float]]:
    deg = p + q
    if deg > n:
        return deg, {}
    out = {b: 0.0 for b in _basis_indices(n, deg)}
    for idx_a, va in alpha.items():
        if va == 0.0:
            continue
        for idx_b, vb in beta.items():
            if vb == 0.0:
                continue
            sgn, merged = _merge_sign(idx_a, idx_b)
            if sgn != 0:
                out[merged] += sgn * va * vb
    return deg, out


def _form_max_abs_diff(
    n: int,
    k: int,
    a: dict[tuple[int, ...], float],
    b: dict[tuple[int, ...], float],
    scale_b: float = 1.0,
) -> float:
    if k < 0 or k > n:
        return 0.0
    basis = _basis_indices(n, k)
    if not basis:
        return 0.0
    return max(abs(a.get(idx, 0.0) - scale_b * b.get(idx, 0.0)) for idx in basis)


def _hodge_star_form(
    n: int,
    k: int,
    alpha: dict[tuple[int, ...], float],
    g: np.ndarray,
) -> tuple[int, dict[tuple[int, ...], float], int, float]:
    """Exact metric Hodge star *alpha for arbitrary non-degenerate symmetric metric g."""
    det_g = float(np.linalg.det(g))
    if abs(det_g) < 1e-14:
        raise ValueError("Hodge star requires non-degenerate metric (det(g) != 0)")
    sgn_g = -1 if det_g < 0.0 else 1
    sqrt_abs_det = math.sqrt(abs(det_g))
    g_inv = np.linalg.inv(g)
    g_inv = 0.5 * (g_inv + g_inv.T)

    dual_k = n - k
    basis_k = _basis_indices(n, k)
    basis_dual = _basis_indices(n, dual_k)
    full_set = set(range(n))
    out: dict[tuple[int, ...], float] = {j: 0.0 for j in basis_dual}

    for j_idx in basis_dual:
        jc = tuple(sorted(full_set - set(j_idx)))  # complementary k-index
        sgn_perm, _ = _merge_sign(jc, j_idx)
        acc = 0.0
        for i_idx in basis_k:
            ai = alpha.get(i_idx, 0.0)
            if ai == 0.0:
                continue
            if k == 0:
                minor_det = 1.0
            elif k == 1:
                minor_det = float(g_inv[jc[0], i_idx[0]])
            else:
                sub = g_inv[np.ix_(jc, i_idx)]
                minor_det = float(np.linalg.det(sub))
            acc += minor_det * ai
        out[j_idx] = sqrt_abs_det * sgn_perm * acc

    return dual_k, out, sgn_g, det_g


def _interior_product_form(
    n: int,
    k: int,
    alpha: dict[tuple[int, ...], float],
    v: np.ndarray,
) -> tuple[int, dict[tuple[int, ...], float]]:
    if k <= 0:
        return 0, {(): 0.0}
    new_k = k - 1
    out = {b: 0.0 for b in _basis_indices(n, new_k)}
    for idx, val in alpha.items():
        if val == 0.0:
            continue
        for pos in range(k):
            sign = -1.0 if (pos % 2 == 1) else 1.0
            reduced = idx[:pos] + idx[pos + 1:]
            out[reduced] += sign * float(v[idx[pos]]) * val
    return new_k, out


def _parse_exterior_metric(params: dict[str, Any], n: int) -> np.ndarray:
    raw_g = params.get("metric")
    if raw_g is None:
        return np.eye(n, dtype=np.float64)
    if isinstance(raw_g, str):
        s = raw_g.lower().strip()
        if s in ("euclidean", "identity", "eye"):
            return np.eye(n, dtype=np.float64)
        if s in ("minkowski", "lorentz", "-+++"):
            return np.diag([-1.0] + [1.0] * (n - 1))
        if s in ("minkowski_mostly_minus", "+---"):
            return np.diag([1.0] + [-1.0] * (n - 1))
        raise ValueError(f"Unknown exterior_calculus metric shortcut '{raw_g}'")
    if isinstance(raw_g, list) and len(raw_g) == n and not isinstance(raw_g[0], list):
        # Diagonal vector shorthand
        return np.diag([_as_finite_float(v, "metric_diag") for v in raw_g])
    g = _parse_real_matrix(raw_g, "metric", expected_dim=n)
    if float(np.max(np.abs(g - g.T))) > 1e-10 * max(1.0, float(np.max(np.abs(g)))):
        raise ValueError("Metric matrix must be symmetric")
    return 0.5 * (g + g.T)


def _solve_exterior_derivative_smooth(
    params: dict[str, Any],
    n: int,
    coords: list[str],
) -> dict[str, Any]:
    """Compute exterior derivative d(alpha) and verify d(d(alpha)) = 0 for AST-compiled k-form field."""
    degree = _as_strict_int(params.get("degree", 0), "degree")
    if degree < 0 or degree > n:
        return {"ok": False, "error": f"Form degree {degree} must be in [0, {n}]"}
    if "point" not in params:
        return {"ok": False, "error": "Smooth exterior_derivative requires evaluation 'point'"}
    x = _parse_point(params["point"], coords, "point")

    consts_raw = params.get("form_params", params.get("metric_params", {})) or {}
    if not isinstance(consts_raw, dict):
        return {"ok": False, "error": "form_params must be a dictionary"}
    consts = {str(k): _as_finite_float(v, f"form_params.{k}") for k, v in consts_raw.items()}

    basis_k = _basis_indices(n, degree)
    raw_exprs = params.get("form_exprs", params.get("components_expr"))
    compiled: dict[tuple[int, ...], Callable[[np.ndarray], float]] = {}

    if degree == 0 and isinstance(raw_exprs, (str, int, float)):
        compiled[()] = _compile_safe_expr(raw_exprs, coords, consts)
    elif isinstance(raw_exprs, list):
        if len(raw_exprs) != len(basis_k):
            return {
                "ok": False,
                "error": f"Degree-{degree} form in R^{n} requires {len(basis_k)} expressions, got {len(raw_exprs)}",
            }
        for b, expr in zip(basis_k, raw_exprs):
            compiled[b] = _compile_safe_expr(expr, coords, consts)
    elif isinstance(raw_exprs, dict):
        coord_map = {c: i for i, c in enumerate(coords)}
        coord_map.update({f"d{c}": i for i, c in enumerate(coords)})
        for b in basis_k:
            compiled[b] = lambda _x: 0.0
        for key, expr in raw_exprs.items():
            # Parse index
            s = str(key).strip()
            if s in ("", "1", "()"):
                idx = ()
            elif "^" in s:
                parts = [p.strip() for p in s.split("^") if p.strip()]
                idx = tuple(coord_map[p] if p in coord_map else _as_strict_int(p, "idx") for p in parts)
            elif "," in s:
                parts = [p.strip() for p in s.strip("()[]").split(",") if p.strip()]
                idx = tuple(coord_map[p] if p in coord_map else _as_strict_int(p, "idx") for p in parts)
            else:
                idx = (coord_map[s] if s in coord_map else _as_strict_int(s, "idx"),)
            if len(idx) != degree:
                return {"ok": False, "error": f"Form expression key '{key}' has degree {len(idx)} != {degree}"}
            sgn, s_idx = _perm_sign_sort(idx)
            if sgn != 0:
                fn = _compile_safe_expr(expr, coords, consts)
                compiled[s_idx] = (fn if sgn > 0 else (lambda xv, _f=fn: -_f(xv)))
    else:
        return {"ok": False, "error": "Provide 'form_exprs' as a list, dict, or 0-form string"}

    # Evaluate vector of form components and its 6th-order gradient & symmetric Hessian
    m_comp = len(basis_k)

    def _eval_vec(xv: np.ndarray) -> np.ndarray:
        return np.array([compiled[b](xv) for b in basis_k], dtype=np.float64)

    f0 = _eval_vec(x)
    # Safe per-coordinate step sizes
    steps = np.array([8e-3 * abs(float(x[i])) if abs(float(x[i])) >= 1e-6 else 8e-3 for i in range(n)], dtype=np.float64)
    for i in range(n):
        hi = float(steps[i])
        for _ in range(20):
            ok = True
            for k_off in (-4, -3, -2, -1, 1, 2, 3, 4):
                xp = x.copy()
                xp[i] += k_off * hi
                try:
                    v = _eval_vec(xp)
                    if not np.all(np.isfinite(v)):
                        ok = False
                        break
                except Exception:
                    ok = False
                    break
            if ok:
                break
            hi *= 0.25
        steps[i] = hi

    df = np.zeros((n, m_comp), dtype=np.float64)
    d2f = np.zeros((n, n, m_comp), dtype=np.float64)

    for a in range(n):
        ha = float(steps[a])
        samples = {0: f0}
        for k_off in (-4, -3, -2, -1, 1, 2, 3, 4):
            xp = x.copy()
            xp[a] += k_off * ha
            samples[k_off] = _eval_vec(xp)
        df[a] = sum(w * (samples[k] - samples[-k]) for k, w in _FD8_D1_PAIRS) / (840.0 * ha)
        d2f[a, a] = sum(w * ((samples[k] - f0) + (samples[-k] - f0)) for k, w in _FD8_D2_PAIRS) / (5040.0 * ha * ha)

    for a in range(n):
        ha = float(steps[a])
        for b in range(a + 1, n):
            hb = float(steps[b])
            acc = np.zeros(m_comp, dtype=np.float64)
            for ka, wa in _FD8_D1_PAIRS:
                for kb, wb in _FD8_D1_PAIRS:
                    xp_pp = x.copy(); xp_pp[a] += ka * ha; xp_pp[b] += kb * hb
                    xp_pm = x.copy(); xp_pm[a] += ka * ha; xp_pm[b] -= kb * hb
                    xp_mp = x.copy(); xp_mp[a] -= ka * ha; xp_mp[b] += kb * hb
                    xp_mm = x.copy(); xp_mm[a] -= ka * ha; xp_mm[b] -= kb * hb
                    quad = (_eval_vec(xp_pp) - _eval_vec(xp_pm)) - (_eval_vec(xp_mp) - _eval_vec(xp_mm))
                    acc += (wa * wb) * quad
            val = acc / (705600.0 * ha * hb)
            d2f[a, b] = val
            d2f[b, a] = val

    # d(alpha) = sum_{I, a} (d_a alpha_I) dx^a ^ dx^I
    d1_deg = degree + 1
    d1_comps = {b: 0.0 for b in _basis_indices(n, d1_deg)} if d1_deg <= n else {}
    if d1_deg <= n:
        for i_c, idx_I in enumerate(basis_k):
            for a in range(n):
                sgn, merged = _merge_sign((a,), idx_I)
                if sgn != 0:
                    d1_comps[merged] += sgn * float(df[a, i_c])

    # d(d(alpha)) = sum_{I, a, b} (d_a d_b alpha_I) dx^a ^ dx^b ^ dx^I == 0
    d2_deg = degree + 2
    d2_comps = {b: 0.0 for b in _basis_indices(n, d2_deg)} if d2_deg <= n else {}
    if d2_deg <= n:
        for i_c, idx_I in enumerate(basis_k):
            for a in range(n):
                for b in range(n):
                    sgn, merged = _perm_sign_sort((a, b) + idx_I)
                    if sgn != 0:
                        d2_comps[merged] += sgn * float(d2f[a, b, i_c])

    dd_max_abs = max((abs(v) for v in d2_comps.values()), default=0.0)
    alpha_at_pt = {b: float(f0[i]) for i, b in enumerate(basis_k)}

    return {
        "ok": True,
        "mode": "exterior_calculus",
        "op": "exterior_derivative",
        "kind": "smooth_field",
        "dim": n,
        "coords": coords,
        "point": {coords[i]: float(x[i]) for i in range(n)},
        "alpha": _form_to_dict(n, degree, alpha_at_pt, coords),
        "d_alpha": _form_to_dict(n, d1_deg, d1_comps, coords),
        "dd_alpha": _form_to_dict(n, d2_deg, d2_comps, coords),
        "nilpotency_dd_max_abs": dd_max_abs,
        "dd_equals_zero": dd_max_abs < 1e-12,
    }


def _solve_discrete_simplicial_dec(params: dict[str, Any]) -> dict[str, Any]:
    """Exact Discrete Exterior Calculus (DEC) coboundary operators d_0, d_1, d_2 on a simplicial complex."""
    simplices = params.get("simplices", params)
    raw_v = simplices.get("vertices")
    raw_e = simplices.get("edges", [])
    raw_f = simplices.get("faces", [])
    raw_t = simplices.get("tetrahedra", [])

    if raw_v is None:
        # Infer vertex list from edges/faces/tetrahedra
        v_set: set[int] = set()
        for coll in (raw_e, raw_f, raw_t):
            for s in coll:
                for node in s:
                    v_set.add(_as_strict_int(node, "vertex"))
        vertices = sorted(v_set)
    elif isinstance(raw_v, int):
        vertices = list(range(raw_v))
    elif isinstance(raw_v, list):
        vertices = [_as_strict_int(v, "vertex") for v in raw_v]
    else:
        return {"ok": False, "error": "'vertices' must be an int count or list of vertex IDs"}

    if not vertices or len(vertices) > _MAX_SIMPLICES:
        return {"ok": False, "error": f"Vertex count must be in [1, {_MAX_SIMPLICES}]"}
    if len(raw_e) > _MAX_SIMPLICES or len(raw_f) > _MAX_SIMPLICES or len(raw_t) > _MAX_SIMPLICES:
        return {"ok": False, "error": f"Simplex count exceeds cap {_MAX_SIMPLICES}"}

    v_idx = {v: i for i, v in enumerate(vertices)}

    def _orient_simplex(raw_s: Any, req_len: int) -> tuple[int, tuple[int, ...]]:
        if not isinstance(raw_s, (list, tuple)) or len(raw_s) != req_len:
            raise ValueError(f"Expected {req_len}-tuple simplex, got {raw_s!r}")
        tup = tuple(_as_strict_int(x, "simplex_vertex") for x in raw_s)
        for node in tup:
            if node not in v_idx:
                raise ValueError(f"Simplex vertex {node} not in vertices list")
        sgn, canon = _perm_sign_sort(tup)
        if sgn == 0:
            raise ValueError(f"Degenerate simplex with repeated vertex: {tup}")
        return sgn, canon

    # Store canonical oriented edges, faces, tetrahedra (keeping user's orientation sign)
    edges_user: list[tuple[int, ...]] = []
    edge_lookup: dict[tuple[int, ...], tuple[int, int]] = {}  # canon -> (idx, user_orient)
    for e_i, re in enumerate(raw_e):
        sgn, canon = _orient_simplex(re, 2)
        if canon in edge_lookup:
            return {"ok": False, "error": f"Duplicate edge {re!r}"}
        edges_user.append(tuple(int(x) for x in re))
        edge_lookup[canon] = (e_i, sgn)

    faces_user: list[tuple[int, ...]] = []
    face_lookup: dict[tuple[int, ...], tuple[int, int]] = {}
    for f_i, rf in enumerate(raw_f):
        sgn, canon = _orient_simplex(rf, 3)
        if canon in face_lookup:
            return {"ok": False, "error": f"Duplicate face {rf!r}"}
        faces_user.append(tuple(int(x) for x in rf))
        face_lookup[canon] = (f_i, sgn)

    tets_user: list[tuple[int, ...]] = []
    for rt in raw_t:
        _orient_simplex(rt, 4)
        tets_user.append(tuple(int(x) for x in rt))

    nv, ne, nf, nt = len(vertices), len(edges_user), len(faces_user), len(tets_user)

    # d0: C^0 -> C^1, (d0 f)[(u, v)] = f[v] - f[u]
    d0 = np.zeros((ne, nv), dtype=np.float64)
    for e_i, (u, v) in enumerate(edges_user):
        d0[e_i, v_idx[v]] += 1.0
        d0[e_i, v_idx[u]] -= 1.0

    # d1: C^1 -> C^2, boundary of face (v0, v1, v2) is +(v1,v2) - (v0,v2) + (v0,v1)
    d1 = np.zeros((nf, ne), dtype=np.float64)
    for f_i, face in enumerate(faces_user):
        for omit in range(3):
            b_edge = face[:omit] + face[omit + 1:]
            b_sgn = 1.0 if (omit % 2 == 0) else -1.0
            e_sgn, canon = _perm_sign_sort(b_edge)
            if canon not in edge_lookup:
                return {"ok": False, "error": f"Boundary edge {b_edge} of face {face} missing from 'edges'"}
            e_i, stored_sgn = edge_lookup[canon]
            # Relative orientation between boundary edge and stored edge
            d1[f_i, e_i] += b_sgn * (e_sgn * stored_sgn)

    # d2: C^2 -> C^3, boundary of tet (v0, v1, v2, v3)
    d2 = np.zeros((nt, nf), dtype=np.float64)
    for t_i, tet in enumerate(tets_user):
        for omit in range(4):
            b_face = tet[:omit] + tet[omit + 1:]
            b_sgn = 1.0 if (omit % 2 == 0) else -1.0
            f_sgn, canon = _perm_sign_sort(b_face)
            if canon not in face_lookup:
                return {"ok": False, "error": f"Boundary face {b_face} of tetrahedron {tet} missing from 'faces'"}
            f_i, stored_sgn = face_lookup[canon]
            d2[t_i, f_i] += b_sgn * (f_sgn * stored_sgn)

    d1_d0_max_abs = float(np.max(np.abs(d1 @ d0))) if (nf > 0 and nv > 0) else 0.0
    d2_d1_max_abs = float(np.max(np.abs(d2 @ d1))) if (nt > 0 and ne > 0) else 0.0

    out: dict[str, Any] = {
        "ok": True,
        "mode": "exterior_calculus",
        "op": "discrete_exterior_derivative",
        "kind": "simplicial_dec",
        "counts": {"vertices": nv, "edges": ne, "faces": nf, "tetrahedra": nt},
        "d0": d0.tolist(),
        "d1": d1.tolist(),
        "d1_d0_max_abs": d1_d0_max_abs,
        "d2_d1_max_abs": d2_d1_max_abs,
        "nilpotency_dd_max_abs": max(d1_d0_max_abs, d2_d1_max_abs),
        "dd_equals_zero": max(d1_d0_max_abs, d2_d1_max_abs) == 0.0,
    }
    if nt > 0:
        out["d2"] = d2.tolist()

    # Optional cochain evaluation: apply d and d^2 directly to user cochain
    if "cochain" in params:
        k_co = _as_strict_int(params.get("degree", 0), "degree")
        raw_c = params["cochain"]
        if not isinstance(raw_c, list):
            return {"ok": False, "error": "'cochain' must be a list of floats"}
        c_vec = np.asarray([_as_finite_float(v, "cochain[i]") for v in raw_c], dtype=np.float64)
        if k_co == 0:
            if c_vec.size != nv:
                return {"ok": False, "error": f"0-cochain length {c_vec.size} != n_vertices {nv}"}
            dc = d0 @ c_vec
            ddc = (d1 @ dc) if nf > 0 else np.zeros(0, dtype=np.float64)
        elif k_co == 1:
            if c_vec.size != ne:
                return {"ok": False, "error": f"1-cochain length {c_vec.size} != n_edges {ne}"}
            dc = d1 @ c_vec
            ddc = (d2 @ dc) if nt > 0 else np.zeros(0, dtype=np.float64)
        elif k_co == 2:
            if c_vec.size != nf:
                return {"ok": False, "error": f"2-cochain length {c_vec.size} != n_faces {nf}"}
            dc = d2 @ c_vec
            ddc = np.zeros(0, dtype=np.float64)
        else:
            return {"ok": False, "error": f"Simplicial cochain degree must be 0, 1, or 2, got {k_co}"}

        cochain_dd_res = float(np.max(np.abs(ddc))) if ddc.size > 0 else 0.0
        out["cochain_degree"] = k_co
        out["d_cochain"] = dc.tolist()
        out["dd_cochain"] = ddc.tolist()
        out["cochain_dd_max_abs"] = cochain_dd_res
        out["dd_equals_zero"] = out["dd_equals_zero"] and (cochain_dd_res < 1e-13)

    return out


def solve_exterior_calculus(params: dict[str, Any]) -> dict[str, Any]:
    op = str(params.get("op", "wedge")).lower().strip()

    # Simplicial DEC route does not require dim <= 6 (it operates on arbitrary finite complexes)
    if op in ("discrete_exterior_derivative", "dec", "simplicial_dec") or (
        op == "exterior_derivative" and ("simplices" in params or "edges" in params)
    ):
        return _solve_discrete_simplicial_dec(params)

    n = _as_strict_int(params.get("dim", params.get("n", len(params.get("coords", [])) or 3)), "dim")
    if n < 1 or n > _MAX_EXTERIOR_DIM:
        return {"ok": False, "error": f"Exterior algebra dimension n must be in [1, {_MAX_EXTERIOR_DIM}], got {n}"}

    coords_raw = params.get("coords")
    if coords_raw is not None:
        if not isinstance(coords_raw, list) or len(coords_raw) != n:
            return {"ok": False, "error": f"'coords' must be a list of length {n}"}
        coords = [str(c).strip() for c in coords_raw]
    else:
        default_names = ["x", "y", "z", "w", "u", "v"] if n <= 3 else [f"x{i}" for i in range(n)]
        coords = default_names[:n]

    if op == "wedge":
        if "forms" in params and isinstance(params["forms"], list):
            raw_forms = params["forms"]
            if len(raw_forms) < 2:
                return {"ok": False, "error": "wedge 'forms' list requires at least 2 forms"}
            parsed = [_parse_kform(rf, n, coords) for rf in raw_forms]
            # Left-associated product
            cur_deg, cur_comp = parsed[0]
            for deg_i, comp_i in parsed[1:]:
                cur_deg, cur_comp = _wedge_forms(n, cur_deg, cur_comp, deg_i, comp_i)
            out: dict[str, Any] = {
                "ok": True,
                "mode": "exterior_calculus",
                "op": "wedge",
                "dim": n,
                "coords": coords,
                "result": _form_to_dict(n, cur_deg, cur_comp, coords),
            }
            if len(parsed) == 2:
                (p, a), (q, b) = parsed
                _, ba = _wedge_forms(n, q, b, p, a)
                sign_pq = -1 if ((p * q) % 2 == 1) else 1
                res_gc = _form_max_abs_diff(n, p + q, cur_comp, ba, scale_b=float(sign_pq))
                out["graded_commutativity_sign"] = sign_pq
                out["graded_commutativity_residual"] = res_gc
                out["graded_commutativity_verified"] = res_gc < 1e-13
            elif len(parsed) == 3:
                (p, a), (q, b), (r, c) = parsed
                # Right-associated product a ^ (b ^ c)
                qr, bc = _wedge_forms(n, q, b, r, c)
                pqr, a_bc = _wedge_forms(n, p, a, qr, bc)
                assoc_res = _form_max_abs_diff(n, pqr, cur_comp, a_bc)
                out["associativity_residual"] = assoc_res
                out["associativity_verified"] = assoc_res < 1e-13
            return out

        if "alpha" not in params or "beta" not in params:
            return {"ok": False, "error": "wedge requires 'alpha' and 'beta' (or 'forms' list)"}
        p, alpha = _parse_kform(params["alpha"], n, coords)
        q, beta = _parse_kform(params["beta"], n, coords)
        pq, ab = _wedge_forms(n, p, alpha, q, beta)
        _, ba = _wedge_forms(n, q, beta, p, alpha)
        sign_pq = -1 if ((p * q) % 2 == 1) else 1
        gc_residual = _form_max_abs_diff(n, pq, ab, ba, scale_b=float(sign_pq))

        return {
            "ok": True,
            "mode": "exterior_calculus",
            "op": "wedge",
            "dim": n,
            "coords": coords,
            "alpha": _form_to_dict(n, p, alpha, coords),
            "beta": _form_to_dict(n, q, beta, coords),
            "alpha_wedge_beta": _form_to_dict(n, pq, ab, coords),
            "beta_wedge_alpha": _form_to_dict(n, pq, ba, coords),
            "graded_commutativity_sign": sign_pq,
            "graded_commutativity_residual": gc_residual,
            "graded_commutativity_verified": gc_residual < 1e-13,
        }

    if op in ("hodge_star", "hodge", "star"):
        if "alpha" not in params:
            return {"ok": False, "error": "hodge_star requires 'alpha'"}
        g = _parse_exterior_metric(params, n)
        k, alpha = _parse_kform(params["alpha"], n, coords)
        dual_k, star_a, sgn_g, det_g = _hodge_star_form(n, k, alpha, g)
        _, star_star_a, _, _ = _hodge_star_form(n, dual_k, star_a, g)

        expected_sign = (-1 if ((k * (n - k)) % 2 == 1) else 1) * sgn_g
        double_res = _form_max_abs_diff(n, k, star_star_a, alpha, scale_b=float(expected_sign))

        # Verify alpha ^ (*alpha) == <alpha, alpha>_g * vol_g
        _, a_wedge_stara = _wedge_forms(n, k, alpha, dual_k, star_a)
        top_idx = tuple(range(n))
        top_coeff = float(a_wedge_stara.get(top_idx, 0.0))
        sqrt_abs_det = math.sqrt(abs(det_g))
        inner_norm_sq = top_coeff / sqrt_abs_det

        # Independent computation of <alpha, alpha>_g via inverse metric minors
        g_inv = np.linalg.inv(g)
        g_inv = 0.5 * (g_inv + g_inv.T)
        basis_k = _basis_indices(n, k)
        inner_direct = 0.0
        for i_idx in basis_k:
            ai = alpha.get(i_idx, 0.0)
            if ai == 0.0:
                continue
            for j_idx in basis_k:
                aj = alpha.get(j_idx, 0.0)
                if aj == 0.0:
                    continue
                if k == 0:
                    mdet = 1.0
                elif k == 1:
                    mdet = float(g_inv[i_idx[0], j_idx[0]])
                else:
                    mdet = float(np.linalg.det(g_inv[np.ix_(i_idx, j_idx)]))
                inner_direct += ai * aj * mdet
        inner_res = abs(top_coeff - inner_direct * sqrt_abs_det)

        return {
            "ok": True,
            "mode": "exterior_calculus",
            "op": "hodge_star",
            "dim": n,
            "coords": coords,
            "metric": g.tolist(),
            "metric_determinant": det_g,
            "metric_sign": sgn_g,
            "alpha": _form_to_dict(n, k, alpha, coords),
            "star_alpha": _form_to_dict(n, dual_k, star_a, coords),
            "star_star_alpha": _form_to_dict(n, k, star_star_a, coords),
            "double_hodge_expected_sign": expected_sign,
            "double_hodge_residual": double_res,
            "double_hodge_verified": double_res < 1e-12,
            "inner_product_self": inner_norm_sq,
            "wedge_volume_identity_residual": inner_res,
        }

    if op in ("interior_product", "contraction", "iota"):
        if "alpha" not in params or "vector" not in params:
            return {"ok": False, "error": "interior_product requires 'alpha' and 'vector'"}
        raw_v = params["vector"]
        if not isinstance(raw_v, list) or len(raw_v) != n:
            return {"ok": False, "error": f"'vector' must be a list of length {n}"}
        v = np.asarray([_as_finite_float(vi, f"vector[{i}]") for i, vi in enumerate(raw_v)], dtype=np.float64)
        k, alpha = _parse_kform(params["alpha"], n, coords)
        k1, iv_a = _interior_product_form(n, k, alpha, v)
        k2, iv_iv_a = _interior_product_form(n, k1, iv_a, v)
        nilp_res = max((abs(val) for val in iv_iv_a.values()), default=0.0)

        out = {
            "ok": True,
            "mode": "exterior_calculus",
            "op": "interior_product",
            "dim": n,
            "coords": coords,
            "vector": v.tolist(),
            "alpha": _form_to_dict(n, k, alpha, coords),
            "iota_v_alpha": _form_to_dict(n, k1, iv_a, coords),
            "iota_v_iota_v_alpha": _form_to_dict(n, k2, iv_iv_a, coords),
            "nilpotency_residual": nilp_res,
            "nilpotency_verified": nilp_res < 1e-13,
        }

        if "beta" in params and params["beta"] is not None:
            q, beta = _parse_kform(params["beta"], n, coords)
            pq, ab = _wedge_forms(n, k, alpha, q, beta)
            lhs_deg, lhs = _interior_product_form(n, pq, ab, v) if pq <= n else (max(0, pq - 1), {})
            # RHS = (i_v alpha) ^ beta + (-1)^k alpha ^ (i_v beta)
            _, term1 = _wedge_forms(n, k1, iv_a, q, beta) if k >= 1 else (max(0, pq - 1), {})
            q1, iv_b = _interior_product_form(n, q, beta, v)
            _, term2 = _wedge_forms(n, k, alpha, q1, iv_b) if q >= 1 else (max(0, pq - 1), {})
            sgn_k = -1.0 if (k % 2 == 1) else 1.0
            rhs = {
                b: term1.get(b, 0.0) + sgn_k * term2.get(b, 0.0)
                for b in _basis_indices(n, lhs_deg)
            } if lhs_deg <= n else {}
            leibniz_res = _form_max_abs_diff(n, lhs_deg, lhs, rhs)
            out["leibniz_rule_residual"] = leibniz_res
            out["leibniz_rule_verified"] = leibniz_res < 1e-12
        return out

    if op in ("exterior_derivative", "d"):
        return _solve_exterior_derivative_smooth(params, n, coords)

    return {
        "ok": False,
        "error": (
            f"Unknown exterior_calculus op '{op}'; use wedge, hodge_star, interior_product, "
            "exterior_derivative, or discrete_exterior_derivative"
        ),
    }


# ===========================================================================
# MODE 4: EXACT MATRIX LIE ALGEBRAS, CASIMIRS, JACOBI & PADE MATRIX EXPONENTIAL
# ===========================================================================
def _exact_pade13_coeffs() -> tuple[float, ...]:
    """Compute exact Higham (2005) diagonal [13/13] Pade numerator coefficients b_0..b_13."""
    m = 13
    coeffs: list[float] = []
    two_m_fact = math.factorial(2 * m)
    m_fact = math.factorial(m)
    for k in range(m + 1):
        frac = Fraction(math.factorial(2 * m - k) * m_fact, two_m_fact * math.factorial(k) * math.factorial(m - k))
        coeffs.append(float(frac))
    return tuple(coeffs)


_PADE13_B: tuple[float, ...] = _exact_pade13_coeffs()
_PADE13_THETA: float = 2.5  # Tight conservative scaling bound (< 1e-24 Pade truncation error)


def _matrix_exp_pade13(A: np.ndarray) -> tuple[np.ndarray, int, float]:
    """Pure-NumPy scaling-and-squaring diagonal [13/13] Pade matrix exponential exp(A)."""
    mat = np.asarray(A, dtype=np.complex128)
    n = mat.shape[0]
    norm1 = float(np.linalg.norm(mat, ord=1))
    if not math.isfinite(norm1):
        raise ValueError("Matrix contains non-finite entries")
    if norm1 > _MAX_EXPM_NORM:
        raise ValueError(f"Matrix 1-norm {norm1:.3g} exceeds safe expm cap {_MAX_EXPM_NORM}")

    if norm1 == 0.0:
        return np.eye(n, dtype=np.complex128), 0, 0.0

    s = max(0, int(math.ceil(math.log2(norm1 / _PADE13_THETA))))
    if s > _MAX_EXPM_SQUARINGS:
        raise ValueError(f"Matrix exponential scaling s={s} exceeds cap {_MAX_EXPM_SQUARINGS}")

    As = mat / (2.0 ** s)
    eye = np.eye(n, dtype=np.complex128)
    A2 = As @ As
    A4 = A2 @ A2
    A6 = A2 @ A4

    b = _PADE13_B
    U = As @ (
        A6 @ (b[13] * A6 + b[11] * A4 + b[9] * A2)
        + b[7] * A6 + b[5] * A4 + b[3] * A2 + b[1] * eye
    )
    V = (
        A6 @ (b[12] * A6 + b[10] * A4 + b[8] * A2)
        + b[6] * A6 + b[4] * A4 + b[2] * A2 + b[0] * eye
    )

    R = np.linalg.solve(V - U, V + U)
    for _ in range(s):
        R = R @ R
    return R, s, norm1


def _builtin_lie_algebra(name: str) -> dict[str, Any]:
    """Return exact textbook matrix generators for su2, so3, su3, so13."""
    key = name.lower().strip()
    if key in ("su2", "su(2)", "pauli"):
        s1 = np.array([[0, 1], [1, 0]], dtype=np.complex128)
        s2 = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
        s3 = np.array([[1, 0], [0, -1]], dtype=np.complex128)
        T = [0.5 * s1, 0.5 * s2, 0.5 * s3]
        X = [-1j * t for t in T]
        return {
            "name": "su2",
            "labels": ["T1", "T2", "T3"],
            "raw_basis_name": "pauli",
            "raw_matrices": [s1, s2, s3],
            "physics_generators": T,       # Hermitian: [T_a, T_b] = i f^{abc} T_c
            "lie_generators": X,           # Anti-Hermitian: [X_a, X_b] = f^{abc} X_c
            "is_hermitian_physics": True,
            "minkowski_metric": None,
        }

    if key in ("so3", "so(3)"):
        L1 = np.array([[0, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=np.complex128)
        L2 = np.array([[0, 0, 1], [0, 0, 0], [-1, 0, 0]], dtype=np.complex128)
        L3 = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 0]], dtype=np.complex128)
        X = [L1, L2, L3]
        T = [1j * L1, 1j * L2, 1j * L3]  # Hermitian angular momentum J_a = i L_a
        return {
            "name": "so3",
            "labels": ["L1", "L2", "L3"],
            "raw_basis_name": "so3_generators",
            "raw_matrices": X,
            "physics_generators": T,
            "lie_generators": X,
            "is_hermitian_physics": False,
            "minkowski_metric": None,
        }

    if key in ("su3", "su(3)", "gell_mann", "gell-mann"):
        inv_sqrt3 = 1.0 / math.sqrt(3.0)
        l1 = np.array([[0, 1, 0], [1, 0, 0], [0, 0, 0]], dtype=np.complex128)
        l2 = np.array([[0, -1j, 0], [1j, 0, 0], [0, 0, 0]], dtype=np.complex128)
        l3 = np.array([[1, 0, 0], [0, -1, 0], [0, 0, 0]], dtype=np.complex128)
        l4 = np.array([[0, 0, 1], [0, 0, 0], [1, 0, 0]], dtype=np.complex128)
        l5 = np.array([[0, 0, -1j], [0, 0, 0], [1j, 0, 0]], dtype=np.complex128)
        l6 = np.array([[0, 0, 0], [0, 0, 1], [0, 1, 0]], dtype=np.complex128)
        l7 = np.array([[0, 0, 0], [0, 0, -1j], [0, 1j, 0]], dtype=np.complex128)
        l8 = inv_sqrt3 * np.array([[1, 0, 0], [0, 1, 0], [0, 0, -2]], dtype=np.complex128)
        lams = [l1, l2, l3, l4, l5, l6, l7, l8]
        T = [0.5 * lam for lam in lams]
        X = [-1j * t for t in T]
        return {
            "name": "su3",
            "labels": [f"T{i}" for i in range(1, 9)],
            "raw_basis_name": "gell_mann",
            "raw_matrices": lams,
            "physics_generators": T,
            "lie_generators": X,
            "is_hermitian_physics": True,
            "minkowski_metric": None,
        }

    if key in ("so13", "so(1,3)", "lorentz"):
        J1 = np.array([[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, -1], [0, 0, 1, 0]], dtype=np.complex128)
        J2 = np.array([[0, 0, 0, 0], [0, 0, 0, 1], [0, 0, 0, 0], [0, -1, 0, 0]], dtype=np.complex128)
        J3 = np.array([[0, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 0]], dtype=np.complex128)
        K1 = np.array([[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]], dtype=np.complex128)
        K2 = np.array([[0, 0, 1, 0], [0, 0, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0]], dtype=np.complex128)
        K3 = np.array([[0, 0, 0, 1], [0, 0, 0, 0], [0, 0, 0, 0], [1, 0, 0, 0]], dtype=np.complex128)
        X = [J1, J2, J3, K1, K2, K3]
        eta = np.diag([-1.0, 1.0, 1.0, 1.0])
        return {
            "name": "so13",
            "labels": ["J1", "J2", "J3", "K1", "K2", "K3"],
            "raw_basis_name": "lorentz_generators",
            "raw_matrices": X,
            "physics_generators": None,
            "lie_generators": X,
            "is_hermitian_physics": False,
            "minkowski_metric": eta,
        }

    raise ValueError(f"Unknown built-in Lie algebra '{name}'; supported: su2, so3, su3, so13")


def _comm(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    return A @ B - B @ A


def _anticomm(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    return A @ B + B @ A


def _solve_lie_algebra_analysis(params: dict[str, Any]) -> dict[str, Any]:
    alg_name = params.get("algebra")
    builtin: dict[str, Any] | None = None
    if alg_name is not None:
        builtin = _builtin_lie_algebra(str(alg_name))
        X_list: list[np.ndarray] = builtin["lie_generators"]
        T_list: list[np.ndarray] | None = builtin["physics_generators"]
        labels: list[str] = builtin["labels"]
        name_out = builtin["name"]
    elif "generators" in params:
        raw_gens = params["generators"]
        if not isinstance(raw_gens, list) or len(raw_gens) == 0:
            return {"ok": False, "error": "'generators' must be a non-empty list of square matrices"}
        if len(raw_gens) > _MAX_LIE_GENERATORS:
            return {"ok": False, "error": f"Generator count {len(raw_gens)} exceeds cap {_MAX_LIE_GENERATORS}"}
        mats = [_parse_complex_matrix(g, f"generators[{i}]") for i, g in enumerate(raw_gens)]
        m_dim = mats[0].shape[0]
        if any(m.shape != (m_dim, m_dim) for m in mats):
            return {"ok": False, "error": "All generators must have identical square dimensions"}
        convention = str(params.get("convention", "lie")).lower().strip()
        if convention in ("hermitian", "physics"):
            T_list = mats
            X_list = [-1j * t for t in mats]
        else:
            X_list = mats
            T_list = None
        labels = [f"X{i + 1}" for i in range(len(X_list))]
        name_out = "custom"
    else:
        return {"ok": False, "error": "algebra_analysis requires 'algebra' (su2/so3/su3/so13) or 'generators'"}

    d = len(X_list)
    m_dim = X_list[0].shape[0]

    # Check linear independence of generators
    B_mat = np.column_stack([x.reshape(-1) for x in X_list])  # shape (m^2, d)
    svals = np.linalg.svd(B_mat, compute_uv=False)
    if svals.size == 0 or float(svals[-1]) < 1e-10 * max(1.0, float(svals[0])):
        return {"ok": False, "error": "Generators are linearly dependent; cannot form a Lie algebra basis"}

    # Solve exact structure constants [X_a, X_b] = sum_c C[a, b, c] X_c
    C = np.zeros((d, d, d), dtype=np.complex128)
    max_closure_res = 0.0
    comm_cache: list[list[np.ndarray]] = [[np.zeros((m_dim, m_dim), dtype=np.complex128) for _ in range(d)] for _ in range(d)]
    for a in range(d):
        for b in range(a + 1, d):
            cab = _comm(X_list[a], X_list[b])
            comm_cache[a][b] = cab
            comm_cache[b][a] = -cab
            coeffs, *_ = np.linalg.lstsq(B_mat, cab.reshape(-1), rcond=None)
            recon = (B_mat @ coeffs).reshape(m_dim, m_dim)
            res = float(np.max(np.abs(cab - recon)))
            if res > max_closure_res:
                max_closure_res = res
            C[a, b, :] = coeffs
            C[b, a, :] = -coeffs

    is_closed = max_closure_res < 1e-8

    # Full Jacobi identity residual over all triples (a, b, c)
    # 1. Direct matrix Jacobiator: [X_a, [X_b, X_c]] + [X_b, [X_c, X_a]] + [X_c, [X_a, X_b]]
    jacobi_matrix_res = 0.0
    for a in range(d):
        for b in range(a + 1, d):
            for c_i in range(b + 1, d):
                J_abc = (
                    _comm(X_list[a], comm_cache[b][c_i])
                    + _comm(X_list[b], comm_cache[c_i][a])
                    + _comm(X_list[c_i], comm_cache[a][b])
                )
                r = float(np.max(np.abs(J_abc)))
                if r > jacobi_matrix_res:
                    jacobi_matrix_res = r

    # 2. Structure-constant Jacobi identity: sum_e (C^e_{ab} C^f_{ce} + cyc) == 0
    jacobi_struct_tensor = (
        np.einsum("abe,cef->abcf", C, C)
        + np.einsum("bce,aef->abcf", C, C)
        + np.einsum("cae,bef->abcf", C, C)
    )
    jacobi_struct_res = float(np.max(np.abs(jacobi_struct_tensor)))

    # Adjoint representation (ad_{X_a})_{c, b} = C^c_{a, b} and Killing form K_{ab} = Tr(ad_a ad_b)
    # Note: Tr(ad_a ad_b) = sum_{c, e} (ad_a)_{c, e} (ad_b)_{e, c} = sum_{c, e} C[a, e, c] * C[b, c, e]
    K = np.einsum("aec,bce->ab", C, C)
    K_is_real = float(np.max(np.abs(K.imag))) < 1e-11 * max(1.0, float(np.max(np.abs(K))))
    K_real = 0.5 * (K.real + K.real.T) if K_is_real else None
    det_K = complex(np.linalg.det(K))
    is_semisimple = is_closed and (abs(det_K) > 1e-9)

    killing_eigs: list[float] | list[list[float]]
    is_compact = False
    if K_real is not None:
        ke = np.linalg.eigvalsh(K_real)
        killing_eigs = [0.0 if abs(float(v)) < 1e-14 else float(v) for v in ke]
        is_compact = is_semisimple and bool(np.all(ke < -1e-9))
    else:
        ke_c = np.linalg.eigvals(K)
        killing_eigs = [_format_complex_scalar(complex(v)) for v in ke_c]  # type: ignore[assignment]

    # Quadratic Casimir operators
    killing_casimir_mat: np.ndarray | None = None
    killing_casimir_eig: float | list[float] | None = None
    killing_casimir_eigs: list[Any] | None = None
    casimir_comm_res: float | None = None

    if is_semisimple:
        K_inv = np.linalg.inv(K)
        killing_casimir_mat = np.zeros((m_dim, m_dim), dtype=np.complex128)
        for a in range(d):
            for b in range(d):
                if abs(K_inv[a, b]) > 1e-15:
                    killing_casimir_mat += K_inv[a, b] * (X_list[a] @ X_list[b])
        ce = np.linalg.eigvals(killing_casimir_mat)
        killing_casimir_eigs = [_format_complex_scalar(complex(v)) for v in ce]
        if float(np.max(np.abs(ce - ce[0]))) < 1e-10 * max(1.0, float(np.abs(ce[0]))):
            killing_casimir_eig = _format_complex_scalar(complex(np.mean(ce)))
        casimir_comm_res = max(float(np.max(np.abs(_comm(killing_casimir_mat, Xa)))) for Xa in X_list)

    # Canonical physics quadratic Casimir C_2 = sum_a T_a^2 for compact physics algebras
    physics_casimir_mat: np.ndarray | None = None
    physics_casimir_eig: float | None = None
    if T_list is not None:
        physics_casimir_mat = sum((t @ t for t in T_list), np.zeros((m_dim, m_dim), dtype=np.complex128))
        pe = np.linalg.eigvalsh(0.5 * (physics_casimir_mat + physics_casimir_mat.conj().T))
        if float(np.max(np.abs(pe - pe[0]))) < 1e-10 * max(1.0, abs(float(pe[0]))):
            physics_casimir_eig = float(np.mean(pe))
        p_comm_res = max(float(np.max(np.abs(_comm(physics_casimir_mat, Ta)))) for Ta in T_list)
        casimir_comm_res = p_comm_res if casimir_comm_res is None else max(casimir_comm_res, p_comm_res)

    # Choose primary reported Casimir eigenvalue: physics C_2(fund) for su2/so3/su3, Killing Casimir otherwise
    primary_casimir_mat = physics_casimir_mat if physics_casimir_mat is not None else killing_casimir_mat
    primary_casimir_eig: Any = physics_casimir_eig if physics_casimir_eig is not None else killing_casimir_eig

    K_fmt, _ = _format_complex_matrix(K)
    out: dict[str, Any] = {
        "ok": True,
        "mode": "lie_algebra_groups",
        "op": "algebra_analysis",
        "algebra": name_out,
        "lie_dim": d,
        "matrix_dim": m_dim,
        "labels": labels,
        "is_closed_lie_algebra": is_closed,
        "closure_residual": max_closure_res,
        "jacobi_identity_residual": jacobi_matrix_res,
        "jacobi_structure_residual": jacobi_struct_res,
        "jacobi_verified": jacobi_matrix_res < 1e-12 and jacobi_struct_res < 1e-12,
        "killing_form": K_fmt,
        "killing_determinant": _format_complex_scalar(det_K),
        "killing_eigenvalues": killing_eigs,
        "is_semisimple": is_semisimple,
        "is_compact": is_compact,
        "casimir_eigenvalue": primary_casimir_eig,
        "killing_casimir_eigenvalue": killing_casimir_eig,
        "killing_casimir_eigenvalues": killing_casimir_eigs,
        "casimir_commutator_residual": casimir_comm_res,
    }
    if primary_casimir_mat is not None:
        c_fmt, _ = _format_complex_matrix(primary_casimir_mat)
        out["casimir_quadratic_matrix"] = c_fmt

    # Extract real structure constants f^{abc} (1-based sparse + full array)
    c_is_real = float(np.max(np.abs(C.imag))) < 1e-11 * max(1.0, float(np.max(np.abs(C))))
    if c_is_real:
        f_real = np.where(np.abs(C.real) < 1e-14, 0.0, C.real)
        f_nz: dict[str, float] = {}
        for a in range(d):
            for b in range(a + 1, d):
                for c_i in range(d):
                    v = float(f_real[a, b, c_i])
                    if abs(v) > 1e-12:
                        f_nz[f"{a + 1},{b + 1},{c_i + 1}"] = v
        out["f_abc"] = f_real.tolist()
        out["f_abc_nonzero"] = f_nz
    else:
        out["structure_constants"] = _to_json_safe(C)

    # Special exact verifications for su3 (Gell-Mann symmetric d^{abc} & trace normalization)
    if builtin is not None and builtin["name"] == "su3":
        lams = builtin["raw_matrices"]
        T = builtin["physics_generators"]
        # Trace normalization Tr(lambda_a lambda_b) == 2 delta_{ab}
        tr_mat = np.array([[complex(np.trace(lams[a] @ lams[b])) for b in range(8)] for a in range(8)])
        tr_norm_res = float(np.max(np.abs(tr_mat - 2.0 * np.eye(8))))
        # Symmetric d^{abc} = (1/4) Tr({lambda_a, lambda_b} lambda_c) = 2 Tr({T_a, T_b} T_c)
        d_abc = np.zeros((8, 8, 8), dtype=np.float64)
        anticomm_res = 0.0
        eye3 = np.eye(3, dtype=np.complex128)
        for a in range(8):
            for b in range(8):
                ac = _anticomm(lams[a], lams[b])
                for c_i in range(8):
                    val = complex(0.25 * np.trace(ac @ lams[c_i]))
                    d_abc[a, b, c_i] = 0.0 if abs(val.real) < 1e-14 else float(val.real)
                recon = (4.0 / 3.0) * (1.0 if a == b else 0.0) * eye3 + sum(
                    2.0 * d_abc[a, b, c_i] * lams[c_i] for c_i in range(8)
                )
                anticomm_res = max(anticomm_res, float(np.max(np.abs(ac - recon))))
        # Verify f^{abc} f^{dbc} = 3 delta_{ad} and d^{abc} d^{dbc} = (5/3) delta_{ad}
        f_real_arr = np.asarray(out["f_abc"], dtype=np.float64)
        ff_mat = np.einsum("abc,dbc->ad", f_real_arr, f_real_arr)
        dd_mat = np.einsum("abc,dbc->ad", d_abc, d_abc)
        d_nz: dict[str, float] = {}
        for a in range(8):
            for b in range(a, 8):
                for c_i in range(b, 8):
                    v = float(d_abc[a, b, c_i])
                    if abs(v) > 1e-12:
                        d_nz[f"{a + 1},{b + 1},{c_i + 1}"] = v
        out["d_abc"] = d_abc.tolist()
        out["d_abc_nonzero"] = d_nz
        out["su3_identities"] = {
            "gell_mann_trace_norm_residual": tr_norm_res,
            "anticommutator_d_abc_residual": anticomm_res,
            "f_contraction_3_delta_residual": float(np.max(np.abs(ff_mat - 3.0 * np.eye(8)))),
            "d_contraction_5_3_delta_residual": float(np.max(np.abs(dd_mat - (5.0 / 3.0) * np.eye(8)))),
            "casimir_fund_exact_4_3_residual": abs(float(physics_casimir_eig) - 4.0 / 3.0),
        }

    # Special exact verifications for so13 (Lorentz algebra invariance & dual Casimirs)
    if builtin is not None and builtin["name"] == "so13":
        eta = builtin["minkowski_metric"]
        lorentz_alg_res = max(float(np.max(np.abs(Xa.T @ eta + eta @ Xa))) for Xa in X_list)
        J_sq = X_list[0] @ X_list[0] + X_list[1] @ X_list[1] + X_list[2] @ X_list[2]
        K_sq = X_list[3] @ X_list[3] + X_list[4] @ X_list[4] + X_list[5] @ X_list[5]
        C1_mat = K_sq - J_sq  # == 3 I_4 in 4-vector (1/2, 1/2) rep
        C2_pseudo = X_list[0] @ X_list[3] + X_list[1] @ X_list[4] + X_list[2] @ X_list[5]
        out["lorentz_identities"] = {
            "metric_invariance_MT_eta_plus_eta_M_residual": lorentz_alg_res,
            "casimir_C1_K2_minus_J2_eigenvalue": float(np.mean(np.diag(C1_mat.real))),
            "casimir_C2_J_dot_K_max_abs": float(np.max(np.abs(C2_pseudo))),
        }

    return out


def _solve_lie_commutator(params: dict[str, Any]) -> dict[str, Any]:
    if "A" not in params or "B" not in params:
        return {"ok": False, "error": "commutator requires matrices 'A' and 'B'"}
    A = _parse_complex_matrix(params["A"], "A")
    B = _parse_complex_matrix(params["B"], "B")
    if A.shape != B.shape:
        return {"ok": False, "error": f"Matrix shape mismatch: A is {A.shape}, B is {B.shape}"}

    comm = _comm(A, B)
    acomm = _anticomm(A, B)
    comm_fmt, comm_is_real = _format_complex_matrix(comm)
    acomm_fmt, _ = _format_complex_matrix(acomm)

    out: dict[str, Any] = {
        "ok": True,
        "mode": "lie_algebra_groups",
        "op": "commutator",
        "matrix_dim": A.shape[0],
        "commutator": comm_fmt,
        "commutator_is_real": comm_is_real,
        "commutator_frobenius_norm": float(np.linalg.norm(comm, ord="fro")),
        "commutes": float(np.max(np.abs(comm))) < 1e-12,
        "anticommutator": acomm_fmt,
    }

    if "C" in params and params["C"] is not None:
        C = _parse_complex_matrix(params["C"], "C")
        if C.shape != A.shape:
            return {"ok": False, "error": f"Matrix C shape {C.shape} != A shape {A.shape}"}
        jac = _comm(A, _comm(B, C)) + _comm(B, _comm(C, A)) + _comm(C, _comm(A, B))
        jac_res = float(np.max(np.abs(jac)))
        jac_fmt, _ = _format_complex_matrix(jac)
        out["jacobiator"] = jac_fmt
        out["jacobi_identity_residual"] = jac_res
        out["jacobi_verified"] = jac_res < 1e-12
    return out


def _solve_lie_matrix_exp(params: dict[str, Any]) -> dict[str, Any]:
    """Compute scaling-and-squaring [13/13] Pade exp(A) and verify det/unitarity/orthogonality/Lorentz."""
    metric_eta: np.ndarray | None = None
    source_desc = "matrix"

    if "A" in params and params["A"] is not None:
        A = _parse_complex_matrix(params["A"], "A")
    elif "algebra" in params:
        builtin = _builtin_lie_algebra(str(params["algebra"]))
        source_desc = builtin["name"]
        metric_eta = builtin["minkowski_metric"]
        d = len(builtin["lie_generators"])
        raw_coeffs = params.get("coefficients", params.get("theta", params.get("angles")))
        if not isinstance(raw_coeffs, list) or len(raw_coeffs) != d:
            return {
                "ok": False,
                "error": f"Algebra '{builtin['name']}' requires 'coefficients' list of length {d}",
            }
        coeffs = [_as_finite_float(v, f"coefficients[{i}]") for i, v in enumerate(raw_coeffs)]
        factor_raw = str(params.get("factor", "auto")).lower().strip()
        if builtin["is_hermitian_physics"]:
            # Default: exp(i * sum c_a T_a) if factor in ('i', '+i', 'auto'); exp(-i * sum c_a T_a) if '-i'
            # exp(i * sum c_a sigma_a) if use_raw_basis=True
            use_raw = bool(params.get("use_raw_basis", False))
            gens = builtin["raw_matrices"] if use_raw else builtin["physics_generators"]
            if factor_raw in ("-i", "-1j", "minus_i"):
                pref = -1j
            elif factor_raw in ("i", "+i", "1j", "plus_i", "auto"):
                pref = 1j
            elif factor_raw in ("1", "+1", "none"):
                pref = 1.0
            else:
                return {"ok": False, "error": f"Unknown factor '{factor_raw}'; use 'i', '-i', or '1'"}
            A = sum((pref * coeffs[k] * gens[k] for k in range(d)), np.zeros_like(gens[0]))
        else:
            gens = builtin["lie_generators"]
            pref = 1j if factor_raw in ("i", "+i", "1j") else (-1j if factor_raw in ("-i", "-1j") else 1.0)
            A = sum((pref * coeffs[k] * gens[k] for k in range(d)), np.zeros_like(gens[0]))
    else:
        return {"ok": False, "error": "matrix_exp requires matrix 'A' or 'algebra' + 'coefficients'"}

    if "metric" in params and params["metric"] is not None:
        metric_eta = _parse_real_matrix(params["metric"], "metric", expected_dim=A.shape[0])

    E, squarings, norm1 = _matrix_exp_pade13(A)
    n = A.shape[0]
    eye = np.eye(n, dtype=np.complex128)

    tr_A = complex(np.trace(A))
    exp_tr_A = complex(np.exp(tr_A))
    det_E = complex(np.linalg.det(E))
    jacobi_det_res = float(abs(det_E - exp_tr_A))
    jacobi_det_rel = jacobi_det_res / max(1.0, abs(exp_tr_A))

    unitary_res = float(np.max(np.abs(E.conj().T @ E - eye)))
    ortho_res = float(np.max(np.abs(E.T @ E - eye)))
    special_res = float(abs(det_E - 1.0))

    E_fmt, E_is_real = _format_complex_matrix(E)
    out: dict[str, Any] = {
        "ok": True,
        "mode": "lie_algebra_groups",
        "op": "matrix_exp",
        "source": source_desc,
        "matrix_dim": n,
        "pade_order": 13,
        "scaling_squarings": squarings,
        "norm_1_A": norm1,
        "exp_A": E_fmt,
        "exp_A_is_real": E_is_real,
        "exp_A_real": np.where(np.abs(E.real) < 1e-15, 0.0, E.real).tolist(),
        "exp_A_imag": np.where(np.abs(E.imag) < 1e-15, 0.0, E.imag).tolist(),
        "trace_A": _format_complex_scalar(tr_A),
        "exp_trace_A": _format_complex_scalar(exp_tr_A),
        "det_exp_A": _format_complex_scalar(det_E),
        "det_exp_tr_residual": jacobi_det_res,
        "det_exp_tr_rel_residual": jacobi_det_rel,
        "det_exp_tr_verified": jacobi_det_rel < 1e-11,
        "unitarity_residual": unitary_res,
        "is_unitary": unitary_res < 1e-11,
        "orthogonality_residual": ortho_res,
        "is_orthogonal": E_is_real and (ortho_res < 1e-11),
        "special_det_one_residual": special_res,
        "is_special": special_res < 1e-11,
    }
    if metric_eta is not None:
        lorentz_res = float(np.max(np.abs(E.T @ metric_eta @ E - metric_eta)))
        out["lorentz_invariance_residual"] = lorentz_res
        out["is_lorentz"] = E_is_real and (lorentz_res < 1e-11)
    return out


def solve_lie_algebra_groups(params: dict[str, Any]) -> dict[str, Any]:
    op = str(params.get("op", "algebra_analysis")).lower().strip()
    if op in ("algebra_analysis", "analyze", "algebra", "structure", "casimir", "killing"):
        return _solve_lie_algebra_analysis(params)
    if op in ("commutator", "bracket", "jacobi"):
        return _solve_lie_commutator(params)
    if op in ("matrix_exp", "expm", "exp", "group_element"):
        return _solve_lie_matrix_exp(params)
    return {
        "ok": False,
        "error": f"Unknown lie_algebra_groups op '{op}'; use algebra_analysis, commutator, or matrix_exp",
    }


# ---------------------------------------------------------------------------
# Unified Dispatchers
# ---------------------------------------------------------------------------
def tool_tensor_diffgeom_oracle(mode: str, params: dict[str, Any]) -> dict[str, Any]:
    """Direct mode/params dispatcher returning guaranteed JSON-clean dictionaries."""
    try:
        if not isinstance(params, dict):
            return {"ok": False, "error": "params must be a dictionary"}
        m = str(mode or "").lower().strip()
        if m == "riemannian_curvature":
            return _to_json_safe(solve_riemannian_curvature(params))
        if m == "geodesic_integrator":
            return _to_json_safe(solve_geodesic_integrator(params))
        if m == "exterior_calculus":
            return _to_json_safe(solve_exterior_calculus(params))
        if m == "lie_algebra_groups":
            return _to_json_safe(solve_lie_algebra_groups(params))
        return {
            "ok": False,
            "error": (
                f"Unknown tensor_diffgeom_oracle mode '{mode}'; expected one of: "
                "riemannian_curvature, geodesic_integrator, exterior_calculus, lie_algebra_groups"
            ),
        }
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def run_tensor_diffgeom_oracle(args: dict[str, Any] | str) -> dict[str, Any]:
    """OpenAI tool-call dispatcher accepting {'mode': ..., 'params': ...}, flat dict, or JSON string."""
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

        return tool_tensor_diffgeom_oracle(mode, params)
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
