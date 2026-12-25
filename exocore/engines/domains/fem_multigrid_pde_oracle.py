#!/usr/bin/env python3
"""Tool #55: Deterministic Finite Element Method (FEM), Geometric Multigrid PDE & Structural Mechanics Oracle.

100% deterministic, zero-fabrication numerical PDE and computational structural mechanics
verification engine backed by NumPy & SciPy (ZERO eval/exec/compile/__import__, ZERO
subprocess/shell=True, strict mesh/grid/step caps so every call runs in milliseconds,
guaranteed strict finite JSON via `json.dumps(..., allow_nan=False)` on EVERY return path).

Domains / Modes:
  1. `fem_2d_truss_and_beam`:
     - `truss_2d`: Real Direct Stiffness Finite Element solver for arbitrary 2D pin-jointed
       trusses (arbitrary node coordinates, bar connectivity, E, A, nodal forces, pin/roller/
       prescribed-displacement supports), computing exact nodal displacements, axial strains/
       stresses/forces, support reactions, static force & moment balance, Clapeyron strain
       energy identity, equilibrium residual ||K u - F_total||_inf < 1e-10, minimum yield
       safety factor, and fail-closed singular/kinematic mechanism rejection.
     - `beam_1d`: Real cubic Hermite Euler-Bernoulli 1D beam Finite Element solver (2 DOFs/
       node: deflection w, rotation theta) supporting arbitrary multi-element stepped beams,
       cantilever/simply-supported/fixed-fixed/propped-cantilever presets or custom supports,
       point loads/moments, and uniform/linearly-varying distributed loads with exact consistent
       nodal load vectors, shear/moment diagrams, bending stress, minimum safety factor, and
       equilibrium residual < 1e-10.
     - `frame_2d`: Real 2D Euler-Bernoulli frame Finite Element solver (3 DOFs/node: ux, uy,
       theta_z) combining axial bar and cubic Hermite bending stiffness transformed into global
       coordinates, computing nodal displacements, local end axial/shear/moment forces, combined
       axial+bending stress, safety factor, static balance, and equilibrium residual < 1e-10.

  2. `fem_1d_bvp_galerkin`:
     - Real P1 linear Galerkin Finite Element solver for general 1D Sturm-Liouville BVPs
       `-(p(x) u'(x))' + q(x) u(x) = f(x)` on `[a, b]` with arbitrary combinations of Dirichlet,
       Neumann, and Robin boundary conditions at each endpoint, vectorized 4-point Gauss-Legendre
       quadrature, uniform or graded meshes, sparse direct solve with residual verification,
       fail-closed singular BVP detection (e.g. pure Neumann with q == 0), exact L2 / H1-seminorm
       / H1-norm / Linf error integration against analytical solutions, and multi-mesh O(h^2) L2
       & O(h) H1 convergence rate verification.

  3. `multigrid_2d_poisson`:
     - Real Geometric Multigrid V-Cycle solver for the 2D Poisson equation `-nabla^2 u = f` on
       rectangular domains `[0, Lx] x [0, Ly]` with Dirichlet boundary conditions on grids up to
       65x65 (`N = 2^k + 1`, k in {2,3,4,5,6}), using vectorized Red-Black Gauss-Seidel pre/post
       smoothing, 9-point full-weighting restriction, bilinear prolongation, and exact coarsest-
       grid solve, verifying rapid mesh-independent residual reduction (`< 1e-9` in `<= 12`
       V-cycles), exact discrete system solution, and O(h^2) accuracy against manufactured
       analytical solutions.

  4. `crank_nicolson_advection_diffusion`:
     - Exact Crank-Nicolson (and configurable theta-scheme / implicit Backward Euler) 1D
       advection-diffusion PDE time-stepper solving `u_t + c u_x = nu u_xx` on periodic or
       Dirichlet domains using pre-factored sparse LU (`scipy.sparse.linalg.splu`), verifying
       Courant (CFL), diffusion Fourier, and cell/domain Peclet numbers, discrete mass
       conservation, L2 energy conservation (pure periodic advection) or Lyapunov dissipation
       (nu > 0), discrete amplification factor machine-precision match, and exact analytical
       Fourier mode decay (including `exp(-nu * pi^2 * t)` for heat equation and Cole-Hopf
       advection-diffusion Dirichlet eigenmodes).
"""
from __future__ import annotations

import argparse
import ast
import json
import math
from typing import Any, Callable, Sequence

import numpy as np
from scipy import linalg as sp_linalg
from scipy import sparse as sp_sparse
from scipy.sparse import linalg as sp_spla


# ---------------------------------------------------------------------------
# Version & Strict Fail-Closed Resource / Safety Caps
# ---------------------------------------------------------------------------
ORACLE_VERSION = "1.0.0"

# Mode 1: Structural FEM caps
MAX_FEM_NODES = 128
MAX_FEM_ELEMENTS = 256
MIN_ELEMENT_LENGTH = 1e-12
SINGULAR_EIG_TOL = 1e-11
SINGULAR_COND_MAX = 1e12

# Mode 2: 1D Galerkin BVP caps
MIN_BVP_ELEMENTS = 2
MAX_BVP_ELEMENTS = 1024
MAX_CONVERGENCE_MESHES = 8

# Mode 3: 2D Geometric Multigrid caps (N = 2^k + 1, up to 65x65)
VALID_MG_GRID_SIZES: tuple[int, ...] = (5, 9, 17, 33, 65)
MAX_MG_V_CYCLES = 50
MAX_MG_SMOOTH_SWEEPS = 10

# Mode 4: Crank-Nicolson Advection-Diffusion caps
MIN_CN_CELLS = 4
MAX_CN_CELLS = 512
MAX_CN_STEPS = 5000

# General safety caps
MAX_AST_NODES = 128
MAX_EXPR_LEN = 256
MAX_STRING_LEN = 256
MAX_JSON_ARG_BYTES = 262_144
MAX_ERROR_CHARS = 480
MAX_SERIALIZED_ARRAY_SIZE = 8192

# 4-point Gauss-Legendre quadrature on [-1, 1] (exact for polynomials up to degree 7)
_GL4_XI = np.array(
    [
        -math.sqrt(3.0 / 7.0 + 2.0 / 7.0 * math.sqrt(6.0 / 5.0)),
        -math.sqrt(3.0 / 7.0 - 2.0 / 7.0 * math.sqrt(6.0 / 5.0)),
        math.sqrt(3.0 / 7.0 - 2.0 / 7.0 * math.sqrt(6.0 / 5.0)),
        math.sqrt(3.0 / 7.0 + 2.0 / 7.0 * math.sqrt(6.0 / 5.0)),
    ],
    dtype=np.float64,
)
_GL4_W = np.array(
    [
        (18.0 - math.sqrt(30.0)) / 36.0,
        (18.0 + math.sqrt(30.0)) / 36.0,
        (18.0 + math.sqrt(30.0)) / 36.0,
        (18.0 - math.sqrt(30.0)) / 36.0,
    ],
    dtype=np.float64,
)


# ---------------------------------------------------------------------------
# OpenAI Function-Calling Tool Schema
# ---------------------------------------------------------------------------
OPENAI_FEM_MULTIGRID_PDE_ORACLE_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "fem_multigrid_pde_oracle",
        "description": (
            "100% deterministic, zero-fabrication Finite Element Method (FEM), Geometric Multigrid "
            "PDE & Structural Mechanics Oracle (NumPy/SciPy-backed, zero eval/exec/compile/shell, "
            "strict mesh/grid caps for millisecond runtime, guaranteed strict-finite JSON on every "
            "return path). Modes: "
            "`fem_2d_truss_and_beam` (ops: `truss_2d`, `beam_1d`, `frame_2d`: Direct Stiffness FEM "
            "for arbitrary 2D pin-jointed trusses and 1D/2D Euler-Bernoulli beams/frames returning "
            "exact nodal displacements, axial/bending stresses & forces, support reactions, static "
            "balance, equilibrium residual ||Ku-F||_inf < 1e-10, minimum safety factor, and singular "
            "mechanism rejection), "
            "`fem_1d_bvp_galerkin` (P1 linear Galerkin FEM for Sturm-Liouville BVP "
            "-(p(x)u')' + q(x)u = f(x) with Dirichlet/Neumann/Robin BCs, 4-point Gauss quadrature, "
            "and exact L2/H1 error & O(h^2)/O(h) convergence verification), "
            "`multigrid_2d_poisson` (Geometric Multigrid V-Cycle solver with Red-Black Gauss-Seidel "
            "smoother, full-weighting restriction, bilinear prolongation, and exact coarse solve for "
            "-nabla^2 u = f up to 65x65 achieving <1e-9 residual in <=12 V-cycles and O(h^2) accuracy), "
            "`crank_nicolson_advection_diffusion` (Crank-Nicolson / implicit-diffusion PDE time-stepper "
            "for u_t + c u_x = nu u_xx on periodic/Dirichlet domains verifying Peclet & Courant numbers, "
            "mass/energy conservation, and exact analytical Fourier mode decay)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "mode": {
                    "type": "string",
                    "enum": [
                        "fem_2d_truss_and_beam",
                        "fem_1d_bvp_galerkin",
                        "multigrid_2d_poisson",
                        "crank_nicolson_advection_diffusion",
                    ],
                    "description": "FEM, Geometric Multigrid, or PDE time-stepping oracle mode.",
                },
                "params": {
                    "type": "object",
                    "description": (
                        "Mode-specific structured parameters. For `fem_2d_truss_and_beam`, set "
                        "`op` to `truss_2d`, `beam_1d`, or `frame_2d`. For `fem_1d_bvp_galerkin`, "
                        "provide `p`, `q`, `f`, boundary conditions `bc_left`/`bc_right`, `n_elements`, "
                        "and optional `u_exact`/`convergence_study`. For `multigrid_2d_poisson`, "
                        "provide `N` in {5,9,17,33,65}, `problem` preset or `f_expr`/`f_grid`, and "
                        "optional `v_cycles`/`convergence_study`. For `crank_nicolson_advection_diffusion`, "
                        "provide `c`, `nu`, `bc` (`periodic`/`dirichlet`), `N`, `dt`, `steps`, and `ic`."
                    ),
                },
            },
            "required": ["mode", "params"],
        },
    },
}

# Compatibility schema aliases
FEM_MULTIGRID_PDE_ORACLE_TOOL_SCHEMA = OPENAI_FEM_MULTIGRID_PDE_ORACLE_TOOL_SCHEMA
TOOL_SCHEMA = OPENAI_FEM_MULTIGRID_PDE_ORACLE_TOOL_SCHEMA
OPENAI_TOOL_SCHEMA = OPENAI_FEM_MULTIGRID_PDE_ORACLE_TOOL_SCHEMA


# ---------------------------------------------------------------------------
# Fail-Closed Validation & Strict Finite JSON Helpers
# ---------------------------------------------------------------------------
def _truncate_err(msg: str) -> str:
    clean = str(msg).replace("\r", " ").replace("\n", " ").strip()
    if len(clean) > MAX_ERROR_CHARS:
        return clean[:MAX_ERROR_CHARS] + "..."
    return clean


def _to_json_safe(obj: Any, _depth: int = 0) -> Any:
    """Recursively convert NumPy/Python objects to strictly finite JSON-native primitives."""
    if _depth > 24:
        raise ValueError("Output nesting depth exceeded safety bound")
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        if not math.isfinite(val):
            raise ValueError(f"Non-finite floating-point value detected: {val!r}")
        return 0.0 if val == 0.0 else val
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        if obj.size > MAX_SERIALIZED_ARRAY_SIZE:
            raise ValueError(f"Refusing to serialize oversized array of size {obj.size}")
        return _to_json_safe(obj.tolist(), _depth + 1)
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v, _depth + 1) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(item, _depth + 1) for item in obj]
    raise TypeError(f"Unsupported non-JSON type in oracle output: {type(obj).__name__}")


def _finalize_result(res: dict[str, Any]) -> dict[str, Any]:
    """Guarantee strict finite JSON (`json.dumps(..., allow_nan=False)`) on EVERY return path."""
    try:
        safe = _to_json_safe(res)
        if not isinstance(safe, dict):
            safe = {"ok": False, "error": "Internal error: non-dict solver result"}
        json.dumps(safe, allow_nan=False)
        return safe
    except Exception as exc:
        fallback = {
            "ok": False,
            "error": _truncate_err(f"Fail-closed serialization guard triggered: {type(exc).__name__}: {exc}"),
        }
        json.dumps(fallback, allow_nan=False)
        return fallback


def _fail(msg: str, **extra: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {"ok": False, "error": _truncate_err(msg)}
    for k, v in extra.items():
        if v is None or isinstance(v, (str, bool, int)):
            payload[k] = v
        elif isinstance(v, (float, np.floating)):
            fv = float(v)
            if math.isfinite(fv):
                payload[k] = 0.0 if fv == 0.0 else fv
        elif isinstance(v, np.integer):
            payload[k] = int(v)
        elif isinstance(v, np.bool_):
            payload[k] = bool(v)
    return _finalize_result(payload)


def _as_float(
    val: Any,
    name: str,
    *,
    min_val: float | None = None,
    max_val: float | None = None,
    strictly_positive: bool = False,
    non_negative: bool = False,
) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float, np.integer, np.floating)):
        raise ValueError(f"Parameter '{name}' must be a finite number, got {type(val).__name__}")
    fv = float(val)
    if not math.isfinite(fv):
        raise ValueError(f"Parameter '{name}' must be finite, got {val!r}")
    if strictly_positive and fv <= 0.0:
        raise ValueError(f"Parameter '{name}' must be > 0, got {fv}")
    if non_negative and fv < 0.0:
        raise ValueError(f"Parameter '{name}' must be >= 0, got {fv}")
    if min_val is not None and fv < min_val:
        raise ValueError(f"Parameter '{name}' must be >= {min_val}, got {fv}")
    if max_val is not None and fv > max_val:
        raise ValueError(f"Parameter '{name}' must be <= {max_val}, got {fv}")
    return fv


def _as_int(
    val: Any,
    name: str,
    *,
    min_val: int | None = None,
    max_val: int | None = None,
) -> int:
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        raise ValueError(f"Parameter '{name}' must be an integer, got {type(val).__name__}")
    iv = int(val)
    if min_val is not None and iv < min_val:
        raise ValueError(f"Parameter '{name}' must be >= {min_val}, got {iv}")
    if max_val is not None and iv > max_val:
        raise ValueError(f"Parameter '{name}' must be <= {max_val}, got {iv}")
    return iv


def _as_bool(val: Any, name: str) -> bool:
    if not isinstance(val, (bool, np.bool_)):
        raise ValueError(f"Parameter '{name}' must be a boolean, got {type(val).__name__}")
    return bool(val)


def _as_str(val: Any, name: str) -> str:
    if not isinstance(val, str):
        raise ValueError(f"Parameter '{name}' must be a string, got {type(val).__name__}")
    s = val.strip()
    if len(s) > MAX_STRING_LEN:
        raise ValueError(f"Parameter '{name}' exceeds maximum string length ({MAX_STRING_LEN})")
    return s


# ---------------------------------------------------------------------------
# Pure-AST Safe Mathematical Expression Evaluator (ZERO eval/exec/compile)
# ---------------------------------------------------------------------------
_SAFE_MATH_FUNCS: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "sin": np.sin,
    "cos": np.cos,
    "tan": np.tan,
    "exp": np.exp,
    "log": np.log,
    "sqrt": np.sqrt,
    "sinh": np.sinh,
    "cosh": np.cosh,
    "tanh": np.tanh,
    "abs": np.abs,
}

_SAFE_MATH_CONSTS: dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
}


def _compile_safe_math_expr(
    spec: Any,
    name: str,
    allowed_vars: frozenset[str],
) -> Callable[..., np.ndarray]:
    """Build a vectorized callable from a numeric constant, polynomial dict, or safe math string.

    Strictly walks `ast.parse(..., mode='eval')` with an explicit node whitelist.
    NEVER calls `eval`, `exec`, `compile`, or `__import__`.
    """
    if isinstance(spec, (int, float, np.integer, np.floating)) and not isinstance(spec, bool):
        const_val = _as_float(spec, name)

        def _const_fn(**kwargs: np.ndarray) -> np.ndarray:
            ref = next(iter(kwargs.values()))
            return np.full_like(ref, const_val, dtype=np.float64)

        return _const_fn

    if isinstance(spec, dict) and "poly" in spec:
        raw_coeffs = spec["poly"]
        if not isinstance(raw_coeffs, (list, tuple)) or len(raw_coeffs) == 0 or len(raw_coeffs) > 16:
            raise ValueError(f"Polynomial '{name}' must have 1..16 coefficients")
        coeffs = [_as_float(c, f"{name}.poly[{idx}]") for idx, c in enumerate(raw_coeffs)]
        if "x" not in allowed_vars:
            raise ValueError(f"Polynomial '{name}' requires variable 'x'")

        def _poly_fn(**kwargs: np.ndarray) -> np.ndarray:
            x = np.asarray(kwargs["x"], dtype=np.float64)
            out = np.zeros_like(x, dtype=np.float64)
            for power, c in enumerate(coeffs):
                out = out + c * (x ** power)
            return out

        return _poly_fn

    if not isinstance(spec, str):
        raise ValueError(f"Expression '{name}' must be a finite number, string, or poly dict")

    expr_str = spec.strip()
    if not expr_str:
        raise ValueError(f"Expression '{name}' must not be empty")
    if len(expr_str) > MAX_EXPR_LEN:
        raise ValueError(f"Expression '{name}' exceeds max length ({MAX_EXPR_LEN})")

    try:
        tree = ast.parse(expr_str, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Invalid mathematical syntax in '{name}': {exc.msg}") from None

    node_count = 0
    for node in ast.walk(tree):
        node_count += 1
        if node_count > MAX_AST_NODES:
            raise ValueError(f"Expression '{name}' exceeds AST complexity cap ({MAX_AST_NODES} nodes)")
        if isinstance(
            node,
            (
                ast.Expression,
                ast.BinOp,
                ast.UnaryOp,
                ast.Constant,
                ast.Name,
                ast.Load,
                ast.Call,
                ast.Add,
                ast.Sub,
                ast.Mult,
                ast.Div,
                ast.Pow,
                ast.UAdd,
                ast.USub,
            ),
        ):
            if isinstance(node, ast.Constant):
                if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                    raise ValueError(f"Only numeric constants allowed in '{name}'")
                if not math.isfinite(float(node.value)):
                    raise ValueError(f"Non-finite constant in '{name}'")
            elif isinstance(node, ast.Name):
                if (
                    node.id not in allowed_vars
                    and node.id not in _SAFE_MATH_CONSTS
                    and node.id not in _SAFE_MATH_FUNCS
                ):
                    raise ValueError(f"Disallowed identifier '{node.id}' in '{name}'")
            elif isinstance(node, ast.Call):
                if not isinstance(node.func, ast.Name) or node.func.id not in _SAFE_MATH_FUNCS:
                    raise ValueError(f"Disallowed function call in '{name}'")
                if len(node.args) != 1 or len(node.keywords) != 0:
                    raise ValueError(f"Function '{node.func.id}' in '{name}' takes exactly 1 positional argument")
        else:
            raise ValueError(f"Disallowed syntax construct '{type(node).__name__}' in '{name}'")

    root_body = tree.body

    def _eval_node(node: ast.AST, env: dict[str, np.ndarray], shape_ref: np.ndarray) -> np.ndarray:
        if isinstance(node, ast.Constant):
            return np.full_like(shape_ref, float(node.value), dtype=np.float64)
        if isinstance(node, ast.Name):
            if node.id in env:
                return env[node.id]
            if node.id in _SAFE_MATH_CONSTS:
                return np.full_like(shape_ref, _SAFE_MATH_CONSTS[node.id], dtype=np.float64)
            raise ValueError(f"Function '{node.id}' used without call in '{name}'")
        if isinstance(node, ast.UnaryOp):
            operand = _eval_node(node.operand, env, shape_ref)
            if isinstance(node.op, ast.UAdd):
                return operand
            if isinstance(node.op, ast.USub):
                return -operand
            raise ValueError(f"Unsupported unary operator in '{name}'")
        if isinstance(node, ast.BinOp):
            left = _eval_node(node.left, env, shape_ref)
            right = _eval_node(node.right, env, shape_ref)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Div):
                if np.any(np.abs(right) < 1e-15):
                    raise ValueError(f"Division by zero encountered evaluating '{name}'")
                return left / right
            if isinstance(node.op, ast.Pow):
                if np.any(np.abs(right) > 20.0):
                    raise ValueError(f"Exponent magnitude exceeds safety cap (20) in '{name}'")
                with np.errstate(all="raise"):
                    return np.power(left, right)
            raise ValueError(f"Unsupported binary operator in '{name}'")
        if isinstance(node, ast.Call):
            assert isinstance(node.func, ast.Name)
            arg_val = _eval_node(node.args[0], env, shape_ref)
            fn = _SAFE_MATH_FUNCS[node.func.id]
            if node.func.id == "exp" and np.any(arg_val > 80.0):
                raise ValueError(f"exp() argument exceeds overflow cap (80) in '{name}'")
            if node.func.id in ("sinh", "cosh") and np.any(np.abs(arg_val) > 80.0):
                raise ValueError(f"{node.func.id}() argument exceeds overflow cap (80) in '{name}'")
            if node.func.id == "log" and np.any(arg_val <= 0.0):
                raise ValueError(f"log() argument must be strictly positive in '{name}'")
            if node.func.id == "sqrt" and np.any(arg_val < 0.0):
                raise ValueError(f"sqrt() argument must be non-negative in '{name}'")
            with np.errstate(all="raise"):
                return np.asarray(fn(arg_val), dtype=np.float64)
        raise ValueError(f"Unexpected AST node '{type(node).__name__}' in '{name}'")

    def _compiled_fn(**kwargs: np.ndarray) -> np.ndarray:
        env = {k: np.asarray(v, dtype=np.float64) for k, v in kwargs.items()}
        ref = next(iter(env.values()))
        res = _eval_node(root_body, env, ref)
        res_arr = np.asarray(res, dtype=np.float64)
        if not np.all(np.isfinite(res_arr)):
            raise ValueError(f"Non-finite values produced while evaluating '{name}'")
        return res_arr

    return _compiled_fn


# ===========================================================================
# MODE 1: `fem_2d_truss_and_beam`
#   Sub-solvers: `truss_2d`, `beam_1d`, `frame_2d`
# ===========================================================================
def _solve_spd_or_reject_mechanism(
    K_global: np.ndarray,
    F_global: np.ndarray,
    constrained: dict[int, float],
    n_dofs: int,
    structure_label: str,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]] | dict[str, Any]:
    """Partition K u = F by constrained/free DOFs, detect singular mechanisms fail-closed, and solve."""
    if not constrained:
        return _fail(
            f"Singular/unconstrained {structure_label}: at least one support constraint is required",
            singular_mechanism=True,
            constrained_dof_count=0,
        )

    free_dofs = [d for d in range(n_dofs) if d not in constrained]
    fixed_dofs = sorted(constrained.keys())

    u = np.zeros(n_dofs, dtype=np.float64)
    for d, val in constrained.items():
        u[d] = val

    if not free_dofs:
        reactions = K_global @ u - F_global
        return u, reactions, {
            "n_free_dofs": 0,
            "n_fixed_dofs": len(fixed_dofs),
            "condition_number": 1.0,
            "min_eigenvalue": 0.0,
            "max_eigenvalue": 0.0,
            "equilibrium_residual_inf": 0.0,
            "equilibrium_residual_l2": 0.0,
            "relative_equilibrium_residual": 0.0,
            "backward_error": 0.0,
            "singular_mechanism": False,
        }

    K_ff = K_global[np.ix_(free_dofs, free_dofs)]
    K_fc = K_global[np.ix_(free_dofs, fixed_dofs)]
    u_c = np.array([constrained[d] for d in fixed_dofs], dtype=np.float64)
    rhs_f = F_global[free_dofs] - K_fc @ u_c

    # Check strictly positive diagonal before Jacobi equilibration (catches disconnected/floating DOFs)
    K_ff_sym = 0.5 * (K_ff + K_ff.T)
    diag_ff = np.diag(K_ff_sym)
    min_diag = float(np.min(diag_ff))
    if not np.all(np.isfinite(diag_ff)) or min_diag <= 0.0:
        return _fail(
            f"Singular or disconnected {structure_label} detected (non-positive stiffness diagonal {min_diag:.3e})",
            singular_mechanism=True,
            min_diagonal=min_diag if math.isfinite(min_diag) else 0.0,
        )

    # Jacobi diagonal equilibration: K_hat = D * K_ff * D with unit diagonal (eliminates unit scaling distortion)
    inv_sqrt_d = 1.0 / np.sqrt(diag_ff)
    K_hat = (inv_sqrt_d[:, None] * K_ff_sym) * inv_sqrt_d[None, :]
    K_hat = 0.5 * (K_hat + K_hat.T)

    eigvals_hat = sp_linalg.eigvalsh(K_hat)
    min_eig_hat = float(eigvals_hat[0])
    max_eig_hat = float(eigvals_hat[-1])

    if max_eig_hat <= 0.0 or not math.isfinite(min_eig_hat) or not math.isfinite(max_eig_hat):
        return _fail(
            f"Singular or zero-stiffness {structure_label} detected (max_eig_hat={max_eig_hat:.3e})",
            singular_mechanism=True,
            min_eigenvalue=min_eig_hat if math.isfinite(min_eig_hat) else 0.0,
        )

    if min_eig_hat <= SINGULAR_EIG_TOL * max_eig_hat:
        rank_def = int(np.sum(eigvals_hat <= SINGULAR_EIG_TOL * max_eig_hat))
        return _fail(
            f"Singular or kinematically unstable {structure_label} mechanism detected "
            f"(min_eig_hat={min_eig_hat:.3e}, max_eig_hat={max_eig_hat:.3e}, rank_deficiency={rank_def})",
            singular_mechanism=True,
            rank_deficiency=rank_def,
            min_eigenvalue=min_eig_hat,
            max_eigenvalue=max_eig_hat,
        )

    cond_num = max_eig_hat / min_eig_hat
    if cond_num > SINGULAR_COND_MAX:
        return _fail(
            f"Ill-conditioned or near-singular {structure_label} detected (cond={cond_num:.3e} > {SINGULAR_COND_MAX:.1e})",
            singular_mechanism=True,
            condition_number=cond_num,
            min_eigenvalue=min_eig_hat,
            max_eigenvalue=max_eig_hat,
        )

    try:
        rhs_hat = inv_sqrt_d * rhs_f
        y_f = sp_linalg.solve(K_hat, rhs_hat, assume_a="pos")
        u_f = inv_sqrt_d * y_f
    except sp_linalg.LinAlgError as exc:
        return _fail(
            f"Direct stiffness Cholesky solve failed for {structure_label}: {exc}",
            singular_mechanism=True,
        )

    if not np.all(np.isfinite(u_f)):
        return _fail(f"Non-finite displacement solution for {structure_label}", singular_mechanism=True)

    # Two steps of equilibrated iterative refinement for machine-precision equilibrium
    for _ in range(2):
        res_f = rhs_f - K_ff_sym @ u_f
        try:
            dy_f = sp_linalg.solve(K_hat, inv_sqrt_d * res_f, assume_a="pos")
            if np.all(np.isfinite(dy_f)):
                u_f = u_f + inv_sqrt_d * dy_f
        except sp_linalg.LinAlgError:
            break

    u[free_dofs] = u_f

    # Compute exact nodal residual & support reactions: R = K u - F
    # On constrained DOFs, R_c is the reaction force/moment exerted by the support.
    # On free DOFs, R_f = (K u - F)_free is the equilibrium residual.
    K_u_minus_F = K_global @ u - F_global
    reactions = np.zeros(n_dofs, dtype=np.float64)
    reactions[fixed_dofs] = K_u_minus_F[fixed_dofs]

    total_force_vec = F_global + reactions
    full_residual = K_global @ u - total_force_vec
    eq_res_inf = float(np.max(np.abs(full_residual)))
    eq_res_l2 = float(np.linalg.norm(full_residual))

    # Relative residual (force-normalized) and Wilkinson backward error (||K|| ||u|| + ||F||)
    force_scale = max(float(np.max(np.abs(total_force_vec))), 1.0)
    rel_eq_res = eq_res_inf / force_scale
    k_inf = float(np.max(np.sum(np.abs(K_global), axis=1)))
    u_inf = float(np.max(np.abs(u)))
    backward_err = eq_res_inf / max(k_inf * u_inf + float(np.max(np.abs(total_force_vec))), 1e-30)

    diagnostics = {
        "n_free_dofs": len(free_dofs),
        "n_fixed_dofs": len(fixed_dofs),
        "condition_number": cond_num,
        "min_eigenvalue": min_eig_hat,
        "max_eigenvalue": max_eig_hat,
        "equilibrium_residual_inf": eq_res_inf,
        "equilibrium_residual_l2": eq_res_l2,
        "relative_equilibrium_residual": rel_eq_res,
        "backward_error": backward_err,
        "singular_mechanism": False,
    }
    return u, reactions, diagnostics


def _parse_2d_nodes(raw_nodes: Any) -> np.ndarray:
    if not isinstance(raw_nodes, (list, tuple)) or len(raw_nodes) < 2:
        raise ValueError("'nodes' must be a list of at least 2 2D coordinates")
    if len(raw_nodes) > MAX_FEM_NODES:
        raise ValueError(f"Number of nodes ({len(raw_nodes)}) exceeds cap ({MAX_FEM_NODES})")
    coords = np.zeros((len(raw_nodes), 2), dtype=np.float64)
    for idx, item in enumerate(raw_nodes):
        if isinstance(item, dict):
            x = _as_float(item.get("x"), f"nodes[{idx}].x")
            y = _as_float(item.get("y"), f"nodes[{idx}].y")
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            x = _as_float(item[0], f"nodes[{idx}][0]")
            y = _as_float(item[1], f"nodes[{idx}][1]")
        else:
            raise ValueError(f"nodes[{idx}] must be [x, y] or {{'x': x, 'y': y}}")
        coords[idx, 0] = x
        coords[idx, 1] = y
    return coords


def _parse_element_endpoints(elem: dict[str, Any], idx: int, n_nodes: int) -> tuple[int, int]:
    if "nodes" in elem:
        pair = elem["nodes"]
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError(f"elements[{idx}].nodes must be a 2-element list [i, j]")
        n1 = _as_int(pair[0], f"elements[{idx}].nodes[0]", min_val=0, max_val=n_nodes - 1)
        n2 = _as_int(pair[1], f"elements[{idx}].nodes[1]", min_val=0, max_val=n_nodes - 1)
    elif "n1" in elem and "n2" in elem:
        n1 = _as_int(elem["n1"], f"elements[{idx}].n1", min_val=0, max_val=n_nodes - 1)
        n2 = _as_int(elem["n2"], f"elements[{idx}].n2", min_val=0, max_val=n_nodes - 1)
    elif "i" in elem and "j" in elem:
        n1 = _as_int(elem["i"], f"elements[{idx}].i", min_val=0, max_val=n_nodes - 1)
        n2 = _as_int(elem["j"], f"elements[{idx}].j", min_val=0, max_val=n_nodes - 1)
    else:
        raise ValueError(f"elements[{idx}] must specify 'nodes': [i, j] (or 'n1'/'n2' or 'i'/'j')")
    if n1 == n2:
        raise ValueError(f"elements[{idx}] cannot connect node {n1} to itself")
    return n1, n2


def _parse_truss_2d_supports(params: dict[str, Any], n_nodes: int) -> dict[int, float]:
    n_dofs = 2 * n_nodes
    constrained: dict[int, float] = {}

    raw_fixed = params.get("fixed_dofs")
    if raw_fixed is not None:
        if isinstance(raw_fixed, dict):
            for k, v in raw_fixed.items():
                dof = _as_int(int(k) if isinstance(k, str) and k.lstrip("-").isdigit() else k, "fixed_dofs key", min_val=0, max_val=n_dofs - 1)
                constrained[dof] = _as_float(v, f"fixed_dofs[{dof}]")
        elif isinstance(raw_fixed, (list, tuple)):
            for idx, item in enumerate(raw_fixed):
                dof = _as_int(item, f"fixed_dofs[{idx}]", min_val=0, max_val=n_dofs - 1)
                constrained[dof] = 0.0
        else:
            raise ValueError("'fixed_dofs' must be a list of DOF indices or a dict of {dof: value}")

    raw_supports = params.get("supports")
    if raw_supports is not None:
        if not isinstance(raw_supports, (list, tuple)):
            raise ValueError("'supports' must be a list of support dicts")
        for idx, sup in enumerate(raw_supports):
            if not isinstance(sup, dict):
                raise ValueError(f"supports[{idx}] must be a dict")
            node = _as_int(sup.get("node"), f"supports[{idx}].node", min_val=0, max_val=n_nodes - 1)
            stype = sup.get("type")
            if stype is not None:
                st = _as_str(stype, f"supports[{idx}].type").lower()
                if st in ("pin", "fixed", "hinge"):
                    constrained[2 * node] = 0.0
                    constrained[2 * node + 1] = 0.0
                elif st in ("roller_y", "roller_horizontal", "roller"):
                    # Roller on horizontal ground restrains vertical uy
                    constrained[2 * node + 1] = 0.0
                elif st in ("roller_x", "roller_vertical"):
                    # Roller on vertical wall restrains horizontal ux
                    constrained[2 * node] = 0.0
                else:
                    raise ValueError(f"Unknown truss support type '{st}'")
            for axis, offset in (("ux", 0), ("uy", 1)):
                if axis in sup and sup[axis] is not None:
                    val = sup[axis]
                    if isinstance(val, bool):
                        if val:
                            constrained[2 * node + offset] = 0.0
                    else:
                        constrained[2 * node + offset] = _as_float(val, f"supports[{idx}].{axis}")

    return constrained


def _parse_truss_2d_forces(params: dict[str, Any], n_nodes: int) -> np.ndarray:
    F = np.zeros(2 * n_nodes, dtype=np.float64)
    raw = params.get("forces", params.get("nodal_forces"))
    if raw is None:
        return F
    if isinstance(raw, dict):
        for k, v in raw.items():
            if not (isinstance(k, int) or (isinstance(k, str) and k.isdigit())):
                raise ValueError(f"Force node key must be non-negative integer, got {k!r}")
            node = _as_int(int(k), "forces node key", min_val=0, max_val=n_nodes - 1)
            if isinstance(v, (list, tuple)) and len(v) == 2:
                F[2 * node] += _as_float(v[0], f"forces[{node}][0]")
                F[2 * node + 1] += _as_float(v[1], f"forces[{node}][1]")
            elif isinstance(v, dict):
                F[2 * node] += _as_float(v.get("fx", 0.0), f"forces[{node}].fx")
                F[2 * node + 1] += _as_float(v.get("fy", 0.0), f"forces[{node}].fy")
            else:
                raise ValueError(f"forces[{node}] must be [Fx, Fy] or {{'fx': ..., 'fy': ...}}")
    elif isinstance(raw, (list, tuple)):
        if len(raw) > 0 and isinstance(raw[0], dict):
            for idx, item in enumerate(raw):
                if not isinstance(item, dict):
                    raise ValueError(f"forces[{idx}] must be a dict")
                node = _as_int(item.get("node"), f"forces[{idx}].node", min_val=0, max_val=n_nodes - 1)
                F[2 * node] += _as_float(item.get("fx", item.get("Fx", 0.0)), f"forces[{idx}].fx")
                F[2 * node + 1] += _as_float(item.get("fy", item.get("Fy", 0.0)), f"forces[{idx}].fy")
        elif len(raw) == n_nodes:
            for idx, item in enumerate(raw):
                if not isinstance(item, (list, tuple)) or len(item) != 2:
                    raise ValueError(f"forces[{idx}] must be [Fx, Fy]")
                F[2 * idx] = _as_float(item[0], f"forces[{idx}][0]")
                F[2 * idx + 1] = _as_float(item[1], f"forces[{idx}][1]")
        elif len(raw) == 2 * n_nodes:
            for idx, item in enumerate(raw):
                F[idx] = _as_float(item, f"forces[{idx}]")
        elif len(raw) != 0:
            raise ValueError(f"forces list must contain dicts, n_nodes pairs, or 2*n_nodes floats")
    else:
        raise ValueError("'forces' must be a list or dict")
    return F


def _solve_truss_2d(params: dict[str, Any]) -> dict[str, Any]:
    coords = _parse_2d_nodes(params.get("nodes"))
    n_nodes = coords.shape[0]
    n_dofs = 2 * n_nodes

    raw_elems = params.get("elements", params.get("bars"))
    if not isinstance(raw_elems, (list, tuple)) or len(raw_elems) == 0:
        raise ValueError("'elements' (or 'bars') must be a non-empty list of bar definitions")
    if len(raw_elems) > MAX_FEM_ELEMENTS:
        raise ValueError(f"Number of elements ({len(raw_elems)}) exceeds cap ({MAX_FEM_ELEMENTS})")

    default_E = params.get("E")
    default_A = params.get("A")
    default_sy = params.get("yield_stress", params.get("sigma_y", 250e6))
    default_sy_val = None if default_sy is None else _as_float(default_sy, "yield_stress", strictly_positive=True)

    K = np.zeros((n_dofs, n_dofs), dtype=np.float64)
    bar_specs: list[dict[str, Any]] = []

    for idx, elem in enumerate(raw_elems):
        if not isinstance(elem, dict):
            raise ValueError(f"elements[{idx}] must be a dict")
        n1, n2 = _parse_element_endpoints(elem, idx, n_nodes)
        E_val = _as_float(elem.get("E", default_E), f"elements[{idx}].E", strictly_positive=True)
        A_val = _as_float(elem.get("A", default_A), f"elements[{idx}].A", strictly_positive=True)
        sy_raw = elem.get("yield_stress", elem.get("sigma_y", default_sy_val))
        sy_val = None if sy_raw is None else _as_float(sy_raw, f"elements[{idx}].yield_stress", strictly_positive=True)

        dx = float(coords[n2, 0] - coords[n1, 0])
        dy = float(coords[n2, 1] - coords[n1, 1])
        L = math.hypot(dx, dy)
        if L <= MIN_ELEMENT_LENGTH:
            raise ValueError(f"elements[{idx}] connecting nodes ({n1}, {n2}) has degenerate length {L:.3e}")

        c = dx / L
        s = dy / L
        k_axial = (E_val * A_val) / L
        ke = k_axial * np.array(
            [
                [c * c, c * s, -c * c, -c * s],
                [c * s, s * s, -c * s, -s * s],
                [-c * c, -c * s, c * c, c * s],
                [-c * s, -s * s, c * s, s * s],
            ],
            dtype=np.float64,
        )
        dofs = [2 * n1, 2 * n1 + 1, 2 * n2, 2 * n2 + 1]
        K[np.ix_(dofs, dofs)] += ke
        bar_specs.append(
            {
                "index": idx,
                "nodes": [n1, n2],
                "E": E_val,
                "A": A_val,
                "L": L,
                "cos": c,
                "sin": s,
                "yield_stress": sy_val,
                "dofs": dofs,
            }
        )

    constrained = _parse_truss_2d_supports(params, n_nodes)
    F = _parse_truss_2d_forces(params, n_nodes)

    solved = _solve_spd_or_reject_mechanism(K, F, constrained, n_dofs, "2D truss")
    if isinstance(solved, dict):
        return solved
    u, reactions, diag = solved

    # Post-process bar strains, stresses, axial forces, strain energy, safety factors
    member_results: list[dict[str, Any]] = []
    total_member_strain_energy = 0.0
    max_abs_stress = 0.0
    min_sf: float | None = None

    for spec in bar_specs:
        dofs = spec["dofs"]
        u_e = u[dofs]
        c = spec["cos"]
        s = spec["sin"]
        L = spec["L"]
        elongation = float(c * (u_e[2] - u_e[0]) + s * (u_e[3] - u_e[1]))
        strain = elongation / L
        stress = spec["E"] * strain
        axial_force = spec["A"] * stress
        strain_energy = 0.5 * axial_force * elongation
        total_member_strain_energy += strain_energy
        abs_stress = abs(stress)
        if abs_stress > max_abs_stress:
            max_abs_stress = abs_stress

        sf: float | None = None
        if spec["yield_stress"] is not None and abs_stress > 1e-15:
            sf = spec["yield_stress"] / abs_stress
            if min_sf is None or sf < min_sf:
                min_sf = sf

        member_results.append(
            {
                "element": spec["index"],
                "nodes": spec["nodes"],
                "length": L,
                "elongation": elongation,
                "axial_strain": strain,
                "axial_stress": stress,
                "axial_force": axial_force,
                "state": "tension" if axial_force > 1e-12 else ("compression" if axial_force < -1e-12 else "zero_force"),
                "strain_energy": strain_energy,
                "yield_stress": spec["yield_stress"],
                "safety_factor": sf,
            }
        )

    # Global static equilibrium verification: sum Fx, sum Fy, sum Mz about origin
    total_F = F + reactions
    sum_fx = float(np.sum(total_F[0::2]))
    sum_fy = float(np.sum(total_F[1::2]))
    sum_mz = float(np.sum(coords[:, 0] * total_F[1::2] - coords[:, 1] * total_F[0::2]))

    # Clapeyron theorem: U = 0.5 * u^T K u = sum U_e = 0.5 * (F + R)^T u
    global_strain_energy = 0.5 * float(u @ (K @ u))
    external_work = 0.5 * float(total_F @ u)
    energy_consistency_err = abs(global_strain_energy - total_member_strain_energy)

    nodal_displacements = [
        {"node": i, "ux": float(u[2 * i]), "uy": float(u[2 * i + 1]), "magnitude": float(math.hypot(u[2 * i], u[2 * i + 1]))}
        for i in range(n_nodes)
    ]
    support_reactions = [
        {
            "node": i,
            "rx": float(reactions[2 * i]),
            "ry": float(reactions[2 * i + 1]),
        }
        for i in range(n_nodes)
        if (2 * i in constrained) or (2 * i + 1 in constrained)
    ]
    max_disp = max((d["magnitude"] for d in nodal_displacements), default=0.0)

    force_scale = max(float(np.sum(np.abs(F))), float(np.sum(np.abs(reactions))), 1.0)
    moment_scale = max(force_scale * max(float(np.max(np.abs(coords))), 1.0), 1.0)
    static_ok = (
        abs(sum_fx) <= 1e-9 * force_scale
        and abs(sum_fy) <= 1e-9 * force_scale
        and abs(sum_mz) <= 1e-9 * moment_scale
    )

    return {
        "ok": True,
        "mode": "fem_2d_truss_and_beam",
        "op": "truss_2d",
        "n_nodes": n_nodes,
        "n_elements": len(bar_specs),
        "n_dofs": n_dofs,
        "displacement_vector": u.tolist(),
        "nodal_displacements": nodal_displacements,
        "max_displacement": max_disp,
        "reaction_vector": reactions.tolist(),
        "support_reactions": support_reactions,
        "members": member_results,
        "max_abs_axial_stress": max_abs_stress,
        "min_safety_factor": min_sf,
        "global_strain_energy": global_strain_energy,
        "external_work": external_work,
        "energy_consistency_error": energy_consistency_err,
        "static_equilibrium": {
            "sum_Fx": sum_fx,
            "sum_Fy": sum_fy,
            "sum_Mz": sum_mz,
            "verified": static_ok,
        },
        **diag,
        "verified": bool(diag["relative_equilibrium_residual"] < 1e-10 and static_ok),
    }


def _beam_1d_element_stiffness(E: float, I: float, L: float) -> np.ndarray:
    c = (E * I) / (L ** 3)
    return c * np.array(
        [
            [12.0, 6.0 * L, -12.0, 6.0 * L],
            [6.0 * L, 4.0 * L * L, -6.0 * L, 2.0 * L * L],
            [-12.0, -6.0 * L, 12.0, -6.0 * L],
            [6.0 * L, 2.0 * L * L, -6.0 * L, 4.0 * L * L],
        ],
        dtype=np.float64,
    )


def _beam_1d_consistent_load(q1: float, q2: float, L: float) -> np.ndarray:
    """Exact cubic-Hermite consistent nodal load vector for linearly varying q(xi)=q1*(1-xi)+q2*xi."""
    return L * np.array(
        [
            (7.0 * q1 + 3.0 * q2) / 20.0,
            L * (3.0 * q1 + 2.0 * q2) / 60.0,
            (3.0 * q1 + 7.0 * q2) / 20.0,
            -L * (2.0 * q1 + 3.0 * q2) / 60.0,
        ],
        dtype=np.float64,
    )


def _solve_beam_1d(params: dict[str, Any]) -> dict[str, Any]:
    """Direct Stiffness cubic-Hermite Euler-Bernoulli 1D beam solver (2 DOFs/node: w, theta)."""
    default_E = params.get("E")
    default_I = params.get("I")
    default_q = _as_float(params.get("udl", params.get("q", 0.0)), "udl")
    default_sy = params.get("yield_stress", params.get("sigma_y", 250e6))
    default_sy_val = None if default_sy is None else _as_float(default_sy, "yield_stress", strictly_positive=True)
    default_c = params.get("c", params.get("half_depth"))
    default_c_val = None if default_c is None else _as_float(default_c, "c", strictly_positive=True)
    default_S = params.get("section_modulus")
    default_S_val = None if default_S is None else _as_float(default_S, "section_modulus", strictly_positive=True)

    # Build mesh either from explicit `nodes` or parametric `length` + `n_elements`
    if "nodes" in params and params["nodes"] is not None:
        raw_nodes = params["nodes"]
        if not isinstance(raw_nodes, (list, tuple)) or len(raw_nodes) < 2:
            raise ValueError("beam_1d 'nodes' must be a list of at least 2 x-coordinates")
        if len(raw_nodes) > MAX_FEM_NODES:
            raise ValueError(f"Number of beam nodes ({len(raw_nodes)}) exceeds cap ({MAX_FEM_NODES})")
        x_nodes = np.array([_as_float(v, f"nodes[{i}]") for i, v in enumerate(raw_nodes)], dtype=np.float64)
        if np.any(np.diff(x_nodes) <= MIN_ELEMENT_LENGTH):
            raise ValueError("beam_1d 'nodes' must be strictly increasing")
        L_total = float(x_nodes[-1] - x_nodes[0])
    else:
        L_total = _as_float(params.get("length", params.get("L")), "length", strictly_positive=True)
        n_elem_req = _as_int(params.get("n_elements", 8), "n_elements", min_val=1, max_val=MAX_FEM_NODES - 1)
        x_set = set(np.linspace(0.0, L_total, n_elem_req + 1).tolist())
        # Insert exact node locations for any point loads so point loads land exactly on nodes!
        raw_pt_loads = params.get("point_loads", [])
        if not isinstance(raw_pt_loads, (list, tuple)):
            raise ValueError("'point_loads' must be a list of load dicts")
        for idx, pl in enumerate(raw_pt_loads):
            if not isinstance(pl, dict):
                raise ValueError(f"point_loads[{idx}] must be a dict")
            xp = _as_float(pl.get("x"), f"point_loads[{idx}].x", min_val=0.0, max_val=L_total)
            if not any(abs(xp - xv) <= 1e-12 * max(L_total, 1.0) for xv in x_set):
                x_set.add(xp)
        if len(x_set) > MAX_FEM_NODES:
            raise ValueError(f"Beam node count ({len(x_set)}) exceeds cap ({MAX_FEM_NODES})")
        x_nodes = np.array(sorted(x_set), dtype=np.float64)

    n_nodes = int(x_nodes.shape[0])
    n_dofs = 2 * n_nodes

    # Parse elements
    elem_specs: list[dict[str, Any]] = []
    if "elements" in params and params["elements"] is not None:
        raw_elems = params["elements"]
        if not isinstance(raw_elems, (list, tuple)) or len(raw_elems) == 0:
            raise ValueError("beam_1d 'elements' must be a non-empty list")
        if len(raw_elems) > MAX_FEM_ELEMENTS:
            raise ValueError(f"Number of beam elements ({len(raw_elems)}) exceeds cap ({MAX_FEM_ELEMENTS})")
        for idx, el in enumerate(raw_elems):
            if not isinstance(el, dict):
                raise ValueError(f"elements[{idx}] must be a dict")
            n1, n2 = _parse_element_endpoints(el, idx, n_nodes)
            if x_nodes[n2] <= x_nodes[n1] + MIN_ELEMENT_LENGTH:
                raise ValueError(f"beam_1d elements[{idx}] must satisfy x[n2] > x[n1]")
            E_val = _as_float(el.get("E", default_E), f"elements[{idx}].E", strictly_positive=True)
            I_val = _as_float(el.get("I", default_I), f"elements[{idx}].I", strictly_positive=True)
            q_elem = _as_float(el.get("q", el.get("udl", default_q)), f"elements[{idx}].q")
            q1 = _as_float(el.get("q1", q_elem), f"elements[{idx}].q1")
            q2 = _as_float(el.get("q2", q_elem), f"elements[{idx}].q2")
            sy_raw = el.get("yield_stress", el.get("sigma_y", default_sy_val))
            sy_val = None if sy_raw is None else _as_float(sy_raw, f"elements[{idx}].yield_stress", strictly_positive=True)
            c_raw = el.get("c", el.get("half_depth", default_c_val))
            c_val = None if c_raw is None else _as_float(c_raw, f"elements[{idx}].c", strictly_positive=True)
            S_raw = el.get("section_modulus", default_S_val)
            S_val = None if S_raw is None else _as_float(S_raw, f"elements[{idx}].section_modulus", strictly_positive=True)
            elem_specs.append(
                {
                    "index": idx,
                    "nodes": [n1, n2],
                    "L": float(x_nodes[n2] - x_nodes[n1]),
                    "E": E_val,
                    "I": I_val,
                    "q1": q1,
                    "q2": q2,
                    "yield_stress": sy_val,
                    "c": c_val,
                    "section_modulus": S_val,
                }
            )
    else:
        E_val = _as_float(default_E, "E", strictly_positive=True)
        I_val = _as_float(default_I, "I", strictly_positive=True)
        for idx in range(n_nodes - 1):
            elem_specs.append(
                {
                    "index": idx,
                    "nodes": [idx, idx + 1],
                    "L": float(x_nodes[idx + 1] - x_nodes[idx]),
                    "E": E_val,
                    "I": I_val,
                    "q1": default_q,
                    "q2": default_q,
                    "yield_stress": default_sy_val,
                    "c": default_c_val,
                    "section_modulus": default_S_val,
                }
            )

    # Assemble K and consistent distributed load vector F_dist
    K = np.zeros((n_dofs, n_dofs), dtype=np.float64)
    F = np.zeros(n_dofs, dtype=np.float64)
    elem_matrices: list[tuple[np.ndarray, np.ndarray, list[int]]] = []

    for spec in elem_specs:
        n1, n2 = spec["nodes"]
        dofs = [2 * n1, 2 * n1 + 1, 2 * n2, 2 * n2 + 1]
        ke = _beam_1d_element_stiffness(spec["E"], spec["I"], spec["L"])
        fe = _beam_1d_consistent_load(spec["q1"], spec["q2"], spec["L"])
        K[np.ix_(dofs, dofs)] += ke
        F[dofs] += fe
        elem_matrices.append((ke, fe, dofs))

    # Add point loads (by x-coordinate), tip load, and nodal loads
    if "tip_load" in params and params["tip_load"] is not None:
        F[2 * (n_nodes - 1)] += _as_float(params["tip_load"], "tip_load")
    if "tip_moment" in params and params["tip_moment"] is not None:
        F[2 * (n_nodes - 1) + 1] += _as_float(params["tip_moment"], "tip_moment")

    for idx, pl in enumerate(params.get("point_loads", [])):
        xp = _as_float(pl.get("x"), f"point_loads[{idx}].x", min_val=float(x_nodes[0]), max_val=float(x_nodes[-1]))
        P_val = _as_float(pl.get("P", pl.get("F", 0.0)), f"point_loads[{idx}].P")
        M_val = _as_float(pl.get("M", 0.0), f"point_loads[{idx}].M")
        nearest = int(np.argmin(np.abs(x_nodes - xp)))
        if abs(float(x_nodes[nearest]) - xp) <= 1e-10 * max(L_total, 1.0):
            F[2 * nearest] += P_val
            F[2 * nearest + 1] += M_val
        else:
            # Exact cubic-Hermite shape function projection onto containing element
            elem_idx = int(np.searchsorted(x_nodes, xp, side="right") - 1)
            elem_idx = max(0, min(elem_idx, n_nodes - 2))
            x1, x2 = float(x_nodes[elem_idx]), float(x_nodes[elem_idx + 1])
            Le = x2 - x1
            xi = (xp - x1) / Le
            N1 = 1.0 - 3.0 * xi * xi + 2.0 * xi ** 3
            N2 = Le * (xi - 2.0 * xi * xi + xi ** 3)
            N3 = 3.0 * xi * xi - 2.0 * xi ** 3
            N4 = Le * (-xi * xi + xi ** 3)
            dN1 = (-6.0 * xi + 6.0 * xi * xi) / Le
            dN2 = 1.0 - 4.0 * xi + 3.0 * xi * xi
            dN3 = (6.0 * xi - 6.0 * xi * xi) / Le
            dN4 = -2.0 * xi + 3.0 * xi * xi
            dofs = [2 * elem_idx, 2 * elem_idx + 1, 2 * (elem_idx + 1), 2 * (elem_idx + 1) + 1]
            f_pt = P_val * np.array([N1, N2, N3, N4]) + M_val * np.array([dN1, dN2, dN3, dN4])
            F[dofs] += f_pt
            if elem_idx < len(elem_matrices) and elem_matrices[elem_idx][2] == dofs:
                ke_prev, fe_prev, d_prev = elem_matrices[elem_idx]
                elem_matrices[elem_idx] = (ke_prev, fe_prev + f_pt, d_prev)

    raw_nodal = params.get("nodal_loads")
    if raw_nodal is not None:
        if not isinstance(raw_nodal, (list, tuple)):
            raise ValueError("'nodal_loads' must be a list of dicts")
        for idx, nl in enumerate(raw_nodal):
            if not isinstance(nl, dict):
                raise ValueError(f"nodal_loads[{idx}] must be a dict")
            node = _as_int(nl.get("node"), f"nodal_loads[{idx}].node", min_val=0, max_val=n_nodes - 1)
            F[2 * node] += _as_float(nl.get("F", nl.get("P", nl.get("fy", 0.0))), f"nodal_loads[{idx}].F")
            F[2 * node + 1] += _as_float(nl.get("M", nl.get("mz", 0.0)), f"nodal_loads[{idx}].M")

    # Parse supports / boundary conditions
    constrained: dict[int, float] = {}
    bc_type = params.get("bc_type")
    if bc_type is not None:
        bt = _as_str(bc_type, "bc_type").lower()
        if bt == "cantilever":
            constrained[0] = 0.0
            constrained[1] = 0.0
        elif bt == "simply_supported":
            constrained[0] = 0.0
            constrained[2 * (n_nodes - 1)] = 0.0
        elif bt == "fixed_fixed":
            constrained[0] = 0.0
            constrained[1] = 0.0
            constrained[2 * (n_nodes - 1)] = 0.0
            constrained[2 * (n_nodes - 1) + 1] = 0.0
        elif bt == "propped_cantilever":
            constrained[0] = 0.0
            constrained[1] = 0.0
            constrained[2 * (n_nodes - 1)] = 0.0
        else:
            raise ValueError(
                f"Unknown beam_1d bc_type '{bt}'; expected cantilever, simply_supported, fixed_fixed, propped_cantilever"
            )

    if "fixed_dofs" in params and params["fixed_dofs"] is not None:
        raw_fixed = params["fixed_dofs"]
        if isinstance(raw_fixed, dict):
            for k, v in raw_fixed.items():
                dof = _as_int(int(k) if isinstance(k, str) and k.lstrip("-").isdigit() else k, "fixed_dofs key", min_val=0, max_val=n_dofs - 1)
                constrained[dof] = _as_float(v, f"fixed_dofs[{dof}]")
        elif isinstance(raw_fixed, (list, tuple)):
            for idx, item in enumerate(raw_fixed):
                dof = _as_int(item, f"fixed_dofs[{idx}]", min_val=0, max_val=n_dofs - 1)
                constrained[dof] = 0.0
        else:
            raise ValueError("'fixed_dofs' must be a list or dict")

    if "supports" in params and params["supports"] is not None:
        raw_sups = params["supports"]
        if not isinstance(raw_sups, (list, tuple)):
            raise ValueError("'supports' must be a list of support dicts")
        for idx, sup in enumerate(raw_sups):
            if not isinstance(sup, dict):
                raise ValueError(f"supports[{idx}] must be a dict")
            node = _as_int(sup.get("node"), f"supports[{idx}].node", min_val=0, max_val=n_nodes - 1)
            stype = sup.get("type")
            if stype is not None:
                st = _as_str(stype, f"supports[{idx}].type").lower()
                if st in ("fixed", "clamped", "cantilever"):
                    constrained[2 * node] = 0.0
                    constrained[2 * node + 1] = 0.0
                elif st in ("pin", "roller", "simple"):
                    constrained[2 * node] = 0.0
                else:
                    raise ValueError(f"Unknown beam support type '{st}'")
            for key, offset in (("w", 0), ("theta", 1)):
                if key in sup and sup[key] is not None:
                    val = sup[key]
                    if isinstance(val, bool):
                        if val:
                            constrained[2 * node + offset] = 0.0
                    else:
                        constrained[2 * node + offset] = _as_float(val, f"supports[{idx}].{key}")

    solved = _solve_spd_or_reject_mechanism(K, F, constrained, n_dofs, "1D Euler-Bernoulli beam")
    if isinstance(solved, dict):
        return solved
    u, reactions, diag = solved

    # Element internal shear forces, bending moments, peak stress, safety factor
    elem_results: list[dict[str, Any]] = []
    max_abs_moment = 0.0
    max_abs_shear = 0.0
    max_bending_stress: float | None = None
    min_sf: float | None = None

    for spec, (ke, fe, dofs) in zip(elem_specs, elem_matrices):
        u_e = u[dofs]
        f_int = ke @ u_e - fe  # [V1_nodal, M1_nodal, V2_nodal, M2_nodal]
        # Beam sign convention: internal bending moment M(0) = -M1_nodal, M(L) = +M2_nodal
        # Internal shear V(0) = +V1_nodal, V(L) = -V2_nodal
        V1 = float(f_int[0])
        M1 = float(-f_int[1])
        V2 = float(-f_int[2])
        M2 = float(f_int[3])

        # Sample interior extreme bending moment along element when distributed load q != 0
        Le = spec["L"]
        q1, q2 = spec["q1"], spec["q2"]
        sample_xi = np.linspace(0.0, 1.0, 21)
        x_loc = sample_xi * Le
        # dV/dx = -q(x) -> V(x) = V1 + integral_0^x q(s) ds (with +q upward, dV/dx = q for V upward left)
        # Verify: at x=L, V(L) = V1 + 0.5*(q1+q2)*L = -V2_nodal? Check equilibrium: V1_nodal + V2_nodal + 0.5*(q1+q2)*L = 0
        # => -V2_nodal = V1_nodal + 0.5*(q1+q2)*L. Exact!
        # Moment dM/dx = V(x) -> M(x) = M1 + V1*x + 0.5*q1*x^2 + (q2-q1)*x^3/(6*Le)
        V_vals = V1 + q1 * x_loc + 0.5 * (q2 - q1) * (x_loc ** 2) / Le
        M_vals = M1 + V1 * x_loc + 0.5 * q1 * (x_loc ** 2) + (q2 - q1) * (x_loc ** 3) / (6.0 * Le)

        elem_max_M = float(np.max(np.abs(M_vals)))
        elem_max_V = float(np.max(np.abs(V_vals)))
        max_abs_moment = max(max_abs_moment, elem_max_M)
        max_abs_shear = max(max_abs_shear, elem_max_V)

        bend_stress: float | None = None
        if spec["section_modulus"] is not None:
            bend_stress = elem_max_M / spec["section_modulus"]
        elif spec["c"] is not None:
            bend_stress = elem_max_M * spec["c"] / spec["I"]

        sf: float | None = None
        if bend_stress is not None:
            if max_bending_stress is None or bend_stress > max_bending_stress:
                max_bending_stress = bend_stress
            if spec["yield_stress"] is not None and bend_stress > 1e-15:
                sf = spec["yield_stress"] / bend_stress
                if min_sf is None or sf < min_sf:
                    min_sf = sf

        elem_results.append(
            {
                "element": spec["index"],
                "nodes": spec["nodes"],
                "length": Le,
                "V_start": V1,
                "V_end": V2,
                "M_start": M1,
                "M_end": M2,
                "max_abs_shear": elem_max_V,
                "max_abs_moment": elem_max_M,
                "max_bending_stress": bend_stress,
                "safety_factor": sf,
            }
        )

    nodal_results = [
        {
            "node": i,
            "x": float(x_nodes[i]),
            "w": float(u[2 * i]),
            "theta": float(u[2 * i + 1]),
        }
        for i in range(n_nodes)
    ]
    w_arr = u[0::2]
    max_abs_deflection = float(np.max(np.abs(w_arr)))
    tip_deflection = float(w_arr[-1])
    tip_rotation = float(u[-1])

    # Static equilibrium: sum Fy = 0, sum Mz about x=0 = 0
    total_F = F + reactions
    sum_fy = float(np.sum(total_F[0::2]))
    sum_mz = float(np.sum(total_F[1::2] + x_nodes * total_F[0::2]))
    force_scale = max(float(np.sum(np.abs(F[0::2]))), float(np.sum(np.abs(reactions[0::2]))), 1.0)
    moment_scale = max(force_scale * max(L_total, 1.0), float(np.sum(np.abs(total_F[1::2]))), 1.0)
    static_ok = abs(sum_fy) <= 1e-9 * force_scale and abs(sum_mz) <= 1e-9 * moment_scale

    support_reactions = [
        {
            "node": i,
            "x": float(x_nodes[i]),
            "Ry": float(reactions[2 * i]),
            "Mz": float(reactions[2 * i + 1]),
        }
        for i in range(n_nodes)
        if (2 * i in constrained) or (2 * i + 1 in constrained)
    ]

    return {
        "ok": True,
        "mode": "fem_2d_truss_and_beam",
        "op": "beam_1d",
        "n_nodes": n_nodes,
        "n_elements": len(elem_specs),
        "n_dofs": n_dofs,
        "length": L_total,
        "displacement_vector": u.tolist(),
        "nodal_displacements": nodal_results,
        "tip_deflection": tip_deflection,
        "tip_rotation": tip_rotation,
        "max_abs_deflection": max_abs_deflection,
        "reaction_vector": reactions.tolist(),
        "support_reactions": support_reactions,
        "elements": elem_results,
        "max_abs_shear": max_abs_shear,
        "max_abs_moment": max_abs_moment,
        "max_bending_stress": max_bending_stress,
        "min_safety_factor": min_sf,
        "strain_energy": 0.5 * float(u @ (K @ u)),
        "static_equilibrium": {
            "sum_Fy": sum_fy,
            "sum_Mz": sum_mz,
            "verified": static_ok,
        },
        **diag,
        "verified": bool(diag["relative_equilibrium_residual"] < 1e-10 and static_ok),
    }


def _solve_frame_2d(params: dict[str, Any]) -> dict[str, Any]:
    """Direct Stiffness 2D Euler-Bernoulli frame solver (3 DOFs/node: ux, uy, theta_z)."""
    coords = _parse_2d_nodes(params.get("nodes"))
    n_nodes = coords.shape[0]
    n_dofs = 3 * n_nodes

    raw_elems = params.get("elements", params.get("members"))
    if not isinstance(raw_elems, (list, tuple)) or len(raw_elems) == 0:
        raise ValueError("frame_2d 'elements' must be a non-empty list of frame members")
    if len(raw_elems) > MAX_FEM_ELEMENTS:
        raise ValueError(f"Number of frame elements ({len(raw_elems)}) exceeds cap ({MAX_FEM_ELEMENTS})")

    default_E = params.get("E")
    default_A = params.get("A")
    default_I = params.get("I")
    default_sy = params.get("yield_stress", params.get("sigma_y", 250e6))
    default_sy_val = None if default_sy is None else _as_float(default_sy, "yield_stress", strictly_positive=True)
    default_c = params.get("c", params.get("half_depth"))
    default_c_val = None if default_c is None else _as_float(default_c, "c", strictly_positive=True)
    default_S = params.get("section_modulus")
    default_S_val = None if default_S is None else _as_float(default_S, "section_modulus", strictly_positive=True)

    K = np.zeros((n_dofs, n_dofs), dtype=np.float64)
    F = np.zeros(n_dofs, dtype=np.float64)
    elem_data: list[dict[str, Any]] = []

    for idx, el in enumerate(raw_elems):
        if not isinstance(el, dict):
            raise ValueError(f"elements[{idx}] must be a dict")
        n1, n2 = _parse_element_endpoints(el, idx, n_nodes)
        E_val = _as_float(el.get("E", default_E), f"elements[{idx}].E", strictly_positive=True)
        A_val = _as_float(el.get("A", default_A), f"elements[{idx}].A", strictly_positive=True)
        I_val = _as_float(el.get("I", default_I), f"elements[{idx}].I", strictly_positive=True)
        q_loc = _as_float(el.get("q_local", el.get("q", 0.0)), f"elements[{idx}].q_local")
        sy_raw = el.get("yield_stress", el.get("sigma_y", default_sy_val))
        sy_val = None if sy_raw is None else _as_float(sy_raw, f"elements[{idx}].yield_stress", strictly_positive=True)
        c_raw = el.get("c", el.get("half_depth", default_c_val))
        c_val = None if c_raw is None else _as_float(c_raw, f"elements[{idx}].c", strictly_positive=True)
        S_raw = el.get("section_modulus", default_S_val)
        S_val = None if S_raw is None else _as_float(S_raw, f"elements[{idx}].section_modulus", strictly_positive=True)

        dx = float(coords[n2, 0] - coords[n1, 0])
        dy = float(coords[n2, 1] - coords[n1, 1])
        L = math.hypot(dx, dy)
        if L <= MIN_ELEMENT_LENGTH:
            raise ValueError(f"frame_2d elements[{idx}] has degenerate length {L:.3e}")

        c = dx / L
        s = dy / L
        ea_l = E_val * A_val / L
        ei_l3 = E_val * I_val / (L ** 3)
        k_loc = np.array(
            [
                [ea_l, 0.0, 0.0, -ea_l, 0.0, 0.0],
                [0.0, 12.0 * ei_l3, 6.0 * L * ei_l3, 0.0, -12.0 * ei_l3, 6.0 * L * ei_l3],
                [0.0, 6.0 * L * ei_l3, 4.0 * L * L * ei_l3, 0.0, -6.0 * L * ei_l3, 2.0 * L * L * ei_l3],
                [-ea_l, 0.0, 0.0, ea_l, 0.0, 0.0],
                [0.0, -12.0 * ei_l3, -6.0 * L * ei_l3, 0.0, 12.0 * ei_l3, -6.0 * L * ei_l3],
                [0.0, 6.0 * L * ei_l3, 2.0 * L * L * ei_l3, 0.0, -6.0 * L * ei_l3, 4.0 * L * L * ei_l3],
            ],
            dtype=np.float64,
        )
        T = np.array(
            [
                [c, s, 0.0, 0.0, 0.0, 0.0],
                [-s, c, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, c, s, 0.0],
                [0.0, 0.0, 0.0, -s, c, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        k_glob = T.T @ k_loc @ T
        f_loc = np.array(
            [0.0, 0.5 * q_loc * L, q_loc * L * L / 12.0, 0.0, 0.5 * q_loc * L, -q_loc * L * L / 12.0],
            dtype=np.float64,
        )
        f_glob = T.T @ f_loc
        dofs = [3 * n1, 3 * n1 + 1, 3 * n1 + 2, 3 * n2, 3 * n2 + 1, 3 * n2 + 2]
        K[np.ix_(dofs, dofs)] += k_glob
        F[dofs] += f_glob

        elem_data.append(
            {
                "index": idx,
                "nodes": [n1, n2],
                "L": L,
                "E": E_val,
                "A": A_val,
                "I": I_val,
                "q_local": q_loc,
                "yield_stress": sy_val,
                "c": c_val,
                "section_modulus": S_val,
                "k_loc": k_loc,
                "T": T,
                "f_loc": f_loc,
                "dofs": dofs,
            }
        )

    # Nodal loads: [Fx, Fy, Mz]
    raw_loads = params.get("forces", params.get("nodal_loads"))
    if raw_loads is not None:
        if isinstance(raw_loads, dict):
            for k, v in raw_loads.items():
                if not (isinstance(k, int) or (isinstance(k, str) and k.isdigit())):
                    raise ValueError(f"Frame load node key must be non-negative int, got {k!r}")
                node = _as_int(int(k), "forces key", min_val=0, max_val=n_nodes - 1)
                if isinstance(v, (list, tuple)) and len(v) == 3:
                    F[3 * node] += _as_float(v[0], f"forces[{node}][0]")
                    F[3 * node + 1] += _as_float(v[1], f"forces[{node}][1]")
                    F[3 * node + 2] += _as_float(v[2], f"forces[{node}][2]")
                elif isinstance(v, dict):
                    F[3 * node] += _as_float(v.get("fx", v.get("Fx", 0.0)), f"forces[{node}].fx")
                    F[3 * node + 1] += _as_float(v.get("fy", v.get("Fy", 0.0)), f"forces[{node}].fy")
                    F[3 * node + 2] += _as_float(v.get("mz", v.get("M", 0.0)), f"forces[{node}].mz")
                else:
                    raise ValueError(f"forces[{node}] must be [Fx, Fy, Mz] or dict")
        elif isinstance(raw_loads, (list, tuple)):
            for idx, item in enumerate(raw_loads):
                if not isinstance(item, dict):
                    raise ValueError(f"forces[{idx}] must be a dict")
                node = _as_int(item.get("node"), f"forces[{idx}].node", min_val=0, max_val=n_nodes - 1)
                F[3 * node] += _as_float(item.get("fx", item.get("Fx", 0.0)), f"forces[{idx}].fx")
                F[3 * node + 1] += _as_float(item.get("fy", item.get("Fy", 0.0)), f"forces[{idx}].fy")
                F[3 * node + 2] += _as_float(item.get("mz", item.get("M", 0.0)), f"forces[{idx}].mz")
        else:
            raise ValueError("'forces' must be a list of dicts or dict")

    # Supports
    constrained: dict[int, float] = {}
    if "fixed_dofs" in params and params["fixed_dofs"] is not None:
        raw_fixed = params["fixed_dofs"]
        if isinstance(raw_fixed, dict):
            for k, v in raw_fixed.items():
                dof = _as_int(int(k) if isinstance(k, str) and k.lstrip("-").isdigit() else k, "fixed_dofs key", min_val=0, max_val=n_dofs - 1)
                constrained[dof] = _as_float(v, f"fixed_dofs[{dof}]")
        elif isinstance(raw_fixed, (list, tuple)):
            for idx, item in enumerate(raw_fixed):
                dof = _as_int(item, f"fixed_dofs[{idx}]", min_val=0, max_val=n_dofs - 1)
                constrained[dof] = 0.0
        else:
            raise ValueError("'fixed_dofs' must be a list or dict")

    if "supports" in params and params["supports"] is not None:
        raw_sups = params["supports"]
        if not isinstance(raw_sups, (list, tuple)):
            raise ValueError("'supports' must be a list of dicts")
        for idx, sup in enumerate(raw_sups):
            if not isinstance(sup, dict):
                raise ValueError(f"supports[{idx}] must be a dict")
            node = _as_int(sup.get("node"), f"supports[{idx}].node", min_val=0, max_val=n_nodes - 1)
            stype = sup.get("type")
            if stype is not None:
                st = _as_str(stype, f"supports[{idx}].type").lower()
                if st in ("fixed", "clamped"):
                    constrained[3 * node] = 0.0
                    constrained[3 * node + 1] = 0.0
                    constrained[3 * node + 2] = 0.0
                elif st in ("pin", "hinge"):
                    constrained[3 * node] = 0.0
                    constrained[3 * node + 1] = 0.0
                elif st in ("roller_y", "roller"):
                    constrained[3 * node + 1] = 0.0
                elif st == "roller_x":
                    constrained[3 * node] = 0.0
                else:
                    raise ValueError(f"Unknown frame support type '{st}'")
            for key, offset in (("ux", 0), ("uy", 1), ("theta", 2), ("rz", 2)):
                if key in sup and sup[key] is not None:
                    val = sup[key]
                    if isinstance(val, bool):
                        if val:
                            constrained[3 * node + offset] = 0.0
                    else:
                        constrained[3 * node + offset] = _as_float(val, f"supports[{idx}].{key}")

    solved = _solve_spd_or_reject_mechanism(K, F, constrained, n_dofs, "2D Euler-Bernoulli frame")
    if isinstance(solved, dict):
        return solved
    u, reactions, diag = solved

    members_out: list[dict[str, Any]] = []
    max_abs_stress = 0.0
    min_sf: float | None = None

    for ed in elem_data:
        u_glob = u[ed["dofs"]]
        u_loc = ed["T"] @ u_glob
        f_int_loc = ed["k_loc"] @ u_loc - ed["f_loc"]
        # Local forces: [N1_nodal, V1_nodal, M1_nodal, N2_nodal, V2_nodal, M2_nodal]
        axial_force = float(f_int_loc[3])  # positive = tension
        axial_stress = axial_force / ed["A"]
        V1 = float(f_int_loc[1])
        M1 = float(-f_int_loc[2])
        V2 = float(-f_int_loc[4])
        M2 = float(f_int_loc[5])

        # Peak bending moment along member including q_local
        Le = ed["L"]
        ql = ed["q_local"]
        x_loc = np.linspace(0.0, Le, 21)
        M_vals = M1 + V1 * x_loc + 0.5 * ql * (x_loc ** 2)
        max_M = float(np.max(np.abs(M_vals)))

        bend_stress = 0.0
        if ed["section_modulus"] is not None:
            bend_stress = max_M / ed["section_modulus"]
        elif ed["c"] is not None:
            bend_stress = max_M * ed["c"] / ed["I"]
        combined_stress = abs(axial_stress) + bend_stress
        if combined_stress > max_abs_stress:
            max_abs_stress = combined_stress

        sf: float | None = None
        if ed["yield_stress"] is not None and combined_stress > 1e-15:
            sf = ed["yield_stress"] / combined_stress
            if min_sf is None or sf < min_sf:
                min_sf = sf

        members_out.append(
            {
                "element": ed["index"],
                "nodes": ed["nodes"],
                "length": Le,
                "axial_force": axial_force,
                "axial_stress": axial_stress,
                "V_start": V1,
                "V_end": V2,
                "M_start": M1,
                "M_end": M2,
                "max_abs_moment": max_M,
                "bending_stress": bend_stress,
                "max_combined_stress": combined_stress,
                "safety_factor": sf,
            }
        )

    total_F = F + reactions
    sum_fx = float(np.sum(total_F[0::3]))
    sum_fy = float(np.sum(total_F[1::3]))
    sum_mz = float(np.sum(total_F[2::3] + coords[:, 0] * total_F[1::3] - coords[:, 1] * total_F[0::3]))
    force_scale = max(float(np.sum(np.abs(F))), float(np.sum(np.abs(reactions))), 1.0)
    moment_scale = max(force_scale * max(float(np.max(np.abs(coords))), 1.0), 1.0)
    static_ok = (
        abs(sum_fx) <= 1e-9 * force_scale
        and abs(sum_fy) <= 1e-9 * force_scale
        and abs(sum_mz) <= 1e-9 * moment_scale
    )

    nodal_disp = [
        {
            "node": i,
            "ux": float(u[3 * i]),
            "uy": float(u[3 * i + 1]),
            "theta": float(u[3 * i + 2]),
        }
        for i in range(n_nodes)
    ]
    support_reactions = [
        {
            "node": i,
            "Rx": float(reactions[3 * i]),
            "Ry": float(reactions[3 * i + 1]),
            "Mz": float(reactions[3 * i + 2]),
        }
        for i in range(n_nodes)
        if any((3 * i + k) in constrained for k in range(3))
    ]

    return {
        "ok": True,
        "mode": "fem_2d_truss_and_beam",
        "op": "frame_2d",
        "n_nodes": n_nodes,
        "n_elements": len(elem_data),
        "n_dofs": n_dofs,
        "displacement_vector": u.tolist(),
        "nodal_displacements": nodal_disp,
        "reaction_vector": reactions.tolist(),
        "support_reactions": support_reactions,
        "members": members_out,
        "max_abs_combined_stress": max_abs_stress,
        "min_safety_factor": min_sf,
        "strain_energy": 0.5 * float(u @ (K @ u)),
        "static_equilibrium": {
            "sum_Fx": sum_fx,
            "sum_Fy": sum_fy,
            "sum_Mz": sum_mz,
            "verified": static_ok,
        },
        **diag,
        "verified": bool(diag["relative_equilibrium_residual"] < 1e-10 and static_ok),
    }


def solve_fem_2d_truss_and_beam(params: dict[str, Any]) -> dict[str, Any]:
    raw_op = params.get("op")
    if raw_op is None:
        if any(k in params for k in ("bc_type", "tip_load", "udl", "length")) and "nodes" not in params:
            op = "beam_1d"
        elif "I" in params and "nodes" in params and isinstance(params["nodes"], list) and params["nodes"]:
            first_node = params["nodes"][0]
            op = "beam_1d" if isinstance(first_node, (int, float)) else "frame_2d"
        else:
            op = "truss_2d"
    else:
        op = _as_str(raw_op, "op").lower()

    if op in ("truss_2d", "truss"):
        return _solve_truss_2d(params)
    if op in ("beam_1d", "beam", "euler_bernoulli"):
        return _solve_beam_1d(params)
    if op in ("frame_2d", "frame"):
        return _solve_frame_2d(params)
    return _fail(
        f"Unknown fem_2d_truss_and_beam op '{op}'; expected one of: truss_2d, beam_1d, frame_2d"
    )


# ===========================================================================
# MODE 2: `fem_1d_bvp_galerkin`
#   P1 Linear Galerkin FEM for Sturm-Liouville BVP: -(p(x) u')' + q(x) u = f(x)
# ===========================================================================
_BVP_PRESETS: dict[str, dict[str, Any]] = {
    "sin_pi": {
        "a": 0.0,
        "b": 1.0,
        "p": "1.0",
        "q": "0.0",
        "f": "pi*pi*sin(pi*x)",
        "bc_left": {"type": "dirichlet", "value": 0.0},
        "bc_right": {"type": "dirichlet", "value": 0.0},
        "u_exact": "sin(pi*x)",
        "du_exact": "pi*cos(pi*x)",
    },
    "poly_quadratic": {
        "a": 0.0,
        "b": 1.0,
        "p": "1.0",
        "q": "0.0",
        "f": "2.0",
        "bc_left": {"type": "dirichlet", "value": 0.0},
        "bc_right": {"type": "dirichlet", "value": 0.0},
        "u_exact": "x*(1.0 - x)",
        "du_exact": "1.0 - 2.0*x",
    },
    "variable_coeff": {
        # p(x)=1+x, q(x)=2+x^2, u(x)=sin(pi*x)+1
        # -( (1+x)*pi*cos(pi*x) )' = -pi*cos(pi*x) + (1+x)*pi^2*sin(pi*x)
        "a": 0.0,
        "b": 1.0,
        "p": "1.0 + x",
        "q": "2.0 + x**2",
        "f": "-pi*cos(pi*x) + (1.0 + x)*pi*pi*sin(pi*x) + (2.0 + x**2)*(sin(pi*x) + 1.0)",
        "bc_left": {"type": "dirichlet", "value": 1.0},
        "bc_right": {"type": "dirichlet", "value": 1.0},
        "u_exact": "sin(pi*x) + 1.0",
        "du_exact": "pi*cos(pi*x)",
    },
    "helmholtz_robin": {
        # -u'' + u = (pi^2 + 1)*cos(pi*x) on [0,1], u(x)=cos(pi*x), u'(x)=-pi*sin(pi*x)
        # At x=0: -p(0)u'(0) + 2*u(0) = 0 + 2*1 = 2
        # At x=1:  p(1)u'(1) + 3*u(1) = 0 + 3*(-1) = -3
        "a": 0.0,
        "b": 1.0,
        "p": "1.0",
        "q": "1.0",
        "f": "(pi*pi + 1.0)*cos(pi*x)",
        "bc_left": {"type": "robin", "alpha": 2.0, "beta": 2.0},
        "bc_right": {"type": "robin", "alpha": 3.0, "beta": -3.0},
        "u_exact": "cos(pi*x)",
        "du_exact": "-pi*sin(pi*x)",
    },
    "mixed_dirichlet_neumann": {
        # -u'' + 4*u = (pi^2/4 + 4)*sin(pi*x/2) on [0,1], u(x)=sin(pi*x/2)
        # u(0) = 0 (Dirichlet), u'(1) = 0 (Neumann)
        "a": 0.0,
        "b": 1.0,
        "p": "1.0",
        "q": "4.0",
        "f": "(pi*pi/4.0 + 4.0)*sin(pi*x/2.0)",
        "bc_left": {"type": "dirichlet", "value": 0.0},
        "bc_right": {"type": "neumann", "flux": 0.0},
        "u_exact": "sin(pi*x/2.0)",
        "du_exact": "(pi/2.0)*cos(pi*x/2.0)",
    },
}


def _parse_1d_bc(bc_spec: Any, side: str) -> dict[str, Any]:
    if not isinstance(bc_spec, dict):
        raise ValueError(f"'{side}' must be a boundary condition dict")
    btype = _as_str(bc_spec.get("type", "dirichlet"), f"{side}.type").lower()
    if btype == "dirichlet":
        val = _as_float(bc_spec.get("value", bc_spec.get("g", 0.0)), f"{side}.value")
        return {"type": "dirichlet", "value": val}
    if btype == "neumann":
        # Outward conormal flux beta = p(x)*u'(x)*n (n=-1 at a, n=+1 at b).
        # Also allow specifying `du_dx` directly!
        if "du_dx" in bc_spec and bc_spec["du_dx"] is not None:
            du = _as_float(bc_spec["du_dx"], f"{side}.du_dx")
            return {"type": "neumann", "du_dx": du, "flux": None}
        flux = _as_float(bc_spec.get("flux", bc_spec.get("beta", bc_spec.get("value", 0.0))), f"{side}.flux")
        return {"type": "neumann", "flux": flux, "du_dx": None}
    if btype == "robin":
        # Outward normal Robin: (p u' n) + alpha * u = beta
        alpha = _as_float(bc_spec.get("alpha", 1.0), f"{side}.alpha", non_negative=True)
        beta = _as_float(bc_spec.get("beta", 0.0), f"{side}.beta")
        return {"type": "robin", "alpha": alpha, "beta": beta}
    raise ValueError(f"Unknown BC type '{btype}' for '{side}'; expected dirichlet, neumann, or robin")


def _solve_1d_bvp_single_mesh(
    x_nodes: np.ndarray,
    p_fn: Callable[..., np.ndarray],
    q_fn: Callable[..., np.ndarray],
    f_fn: Callable[..., np.ndarray],
    bc_left: dict[str, Any],
    bc_right: dict[str, Any],
    u_exact_fn: Callable[..., np.ndarray] | None,
    du_exact_fn: Callable[..., np.ndarray] | None,
) -> dict[str, Any]:
    """Assemble and solve P1 Galerkin FEM on 1D mesh `x_nodes` using vectorized 4-pt Gauss-Legendre."""
    n_nodes = int(x_nodes.shape[0])
    n_elem = n_nodes - 1
    xL = x_nodes[:-1]
    xR = x_nodes[1:]
    h = xR - xL

    # Map GL4 quadrature points to every element: shape (n_elem, 4)
    xi = _GL4_XI[None, :]                 # (1, 4)
    w_ref = _GL4_W[None, :]               # (1, 4)
    xq = 0.5 * (xL[:, None] + xR[:, None]) + 0.5 * h[:, None] * xi
    jac = 0.5 * h[:, None]
    wq = jac * w_ref

    # P1 basis functions & derivatives on reference [-1, 1]
    phi0 = 0.5 * (1.0 - xi)               # (1, 4)
    phi1 = 0.5 * (1.0 + xi)               # (1, 4)
    dphi0 = -1.0 / h[:, None]             # (n_elem, 1)
    dphi1 = 1.0 / h[:, None]              # (n_elem, 1)

    p_vals = p_fn(x=xq)
    if np.any(p_vals <= 0.0):
        raise ValueError("Diffusivity p(x) must be strictly positive (> 0) everywhere on [a, b]")
    q_vals = q_fn(x=xq)
    f_vals = f_fn(x=xq)

    # Element local 2x2 stiffness + reaction matrices (vectorized over all elements)
    k00 = np.sum(wq * (p_vals * dphi0 * dphi0 + q_vals * phi0 * phi0), axis=1)
    k01 = np.sum(wq * (p_vals * dphi0 * dphi1 + q_vals * phi0 * phi1), axis=1)
    k11 = np.sum(wq * (p_vals * dphi1 * dphi1 + q_vals * phi1 * phi1), axis=1)

    f0 = np.sum(wq * f_vals * phi0, axis=1)
    f1 = np.sum(wq * f_vals * phi1, axis=1)

    # Assemble tridiagonal sparse matrix A and load vector b
    diag = np.zeros(n_nodes, dtype=np.float64)
    diag[:-1] += k00
    diag[1:] += k11
    off = k01.copy()

    b_vec = np.zeros(n_nodes, dtype=np.float64)
    b_vec[:-1] += f0
    b_vec[1:] += f1

    # Apply natural (Neumann / Robin) BCs before Dirichlet elimination
    p_a = float(p_fn(x=np.array([x_nodes[0]], dtype=np.float64))[0])
    p_b = float(p_fn(x=np.array([x_nodes[-1]], dtype=np.float64))[0])

    if bc_left["type"] == "neumann":
        beta_a = -p_a * bc_left["du_dx"] if bc_left["du_dx"] is not None else bc_left["flux"]
        b_vec[0] += beta_a
    elif bc_left["type"] == "robin":
        diag[0] += bc_left["alpha"]
        b_vec[0] += bc_left["beta"]

    if bc_right["type"] == "neumann":
        beta_b = p_b * bc_right["du_dx"] if bc_right["du_dx"] is not None else bc_right["flux"]
        b_vec[-1] += beta_b
    elif bc_right["type"] == "robin":
        diag[-1] += bc_right["alpha"]
        b_vec[-1] += bc_right["beta"]

    # Build sparse matrix A
    A_full = sp_sparse.diags(
        [off, diag, off],
        offsets=[-1, 0, 1],
        shape=(n_nodes, n_nodes),
        format="csc",
    )

    # Enforce Dirichlet BCs symmetrically via partitioning into free & constrained indices
    dirichlet_map: dict[int, float] = {}
    if bc_left["type"] == "dirichlet":
        dirichlet_map[0] = bc_left["value"]
    if bc_right["type"] == "dirichlet":
        dirichlet_map[n_nodes - 1] = bc_right["value"]

    free_idx = np.array([i for i in range(n_nodes) if i not in dirichlet_map], dtype=np.int64)
    fixed_idx = np.array(sorted(dirichlet_map.keys()), dtype=np.int64)

    u_h = np.zeros(n_nodes, dtype=np.float64)
    for idx_d, val_d in dirichlet_map.items():
        u_h[idx_d] = val_d

    A_ff = A_full[free_idx, :][:, free_idx].tocsc()
    rhs_f = b_vec[free_idx].copy()
    if fixed_idx.size > 0:
        rhs_f -= A_full[free_idx, :][:, fixed_idx] @ u_h[fixed_idx]

    # Singular BVP detection (e.g. pure Neumann with q == 0 or non-coercive negative q resonance)
    # Check 1-norm reciprocal condition number or dense eigenvalues on modest sizes, or LU pivot check
    try:
        lu = sp_spla.splu(A_ff)
    except RuntimeError as exc:
        return _fail(
            f"Singular 1D BVP stiffness matrix (e.g., pure Neumann with q=0 or eigenvalue resonance): {exc}",
            singular_bvp=True,
        )

    u_diag_abs = np.abs(lu.U.diagonal())
    max_piv = float(np.max(u_diag_abs)) if u_diag_abs.size > 0 else 0.0
    min_piv = float(np.min(u_diag_abs)) if u_diag_abs.size > 0 else 0.0
    if max_piv <= 0.0 or min_piv <= 1e-11 * max_piv:
        return _fail(
            f"Singular or under-constrained 1D BVP detected (min_pivot={min_piv:.3e}, max_pivot={max_piv:.3e})",
            singular_bvp=True,
            min_pivot=min_piv,
            max_pivot=max_piv,
        )

    u_f = lu.solve(rhs_f)
    if not np.all(np.isfinite(u_f)):
        return _fail("Non-finite solution encountered in 1D Galerkin FEM", singular_bvp=True)
    u_h[free_idx] = u_f

    # Verify linear system residual on free DOFs
    lin_res = A_ff @ u_f - rhs_f
    lin_res_inf = float(np.max(np.abs(lin_res)))
    rhs_scale = max(float(np.max(np.abs(rhs_f))), 1.0)
    rel_lin_res = lin_res_inf / rhs_scale

    # Energy norm squared of discrete solution: a(u_h, u_h) = u_h^T A_full u_h
    energy_norm_sq = float(u_h @ (A_full @ u_h))

    # Optional exact error computation via 4-point Gauss-Legendre quadrature
    errors: dict[str, Any] | None = None
    if u_exact_fn is not None:
        u_ex_q = u_exact_fn(x=xq)
        u_h_q = u_h[:-1, None] * phi0 + u_h[1:, None] * phi1
        err_l2 = math.sqrt(float(np.sum(wq * (u_ex_q - u_h_q) ** 2)))

        u_ex_nodes = u_exact_fn(x=x_nodes)
        err_linf_nodal = float(np.max(np.abs(u_ex_nodes - u_h)))

        # Derivative error for H1 seminorm
        if du_exact_fn is not None:
            du_ex_q = du_exact_fn(x=xq)
        else:
            # High-accuracy 4th-order central difference if du_exact omitted
            eps_d = 1e-5 * max(float(x_nodes[-1] - x_nodes[0]), 1.0)
            a_dom, b_dom = float(x_nodes[0]), float(x_nodes[-1])
            xq_p1 = np.minimum(xq + eps_d, b_dom)
            xq_m1 = np.maximum(xq - eps_d, a_dom)
            du_ex_q = (u_exact_fn(x=xq_p1) - u_exact_fn(x=xq_m1)) / (xq_p1 - xq_m1)

        du_h_q = ((u_h[1:] - u_h[:-1]) / h)[:, None]
        err_h1_semi = math.sqrt(float(np.sum(wq * (du_ex_q - du_h_q) ** 2)))
        err_h1 = math.hypot(err_l2, err_h1_semi)
        err_energy = math.sqrt(
            max(0.0, float(np.sum(wq * (p_vals * (du_ex_q - du_h_q) ** 2 + np.maximum(q_vals, 0.0) * (u_ex_q - u_h_q) ** 2))))
        )

        errors = {
            "l2_error": err_l2,
            "h1_seminorm_error": err_h1_semi,
            "h1_error": err_h1,
            "energy_error": err_energy,
            "nodal_linf_error": err_linf_nodal,
        }

    return {
        "ok": True,
        "n_elements": n_elem,
        "n_nodes": n_nodes,
        "h_max": float(np.max(h)),
        "h_min": float(np.min(h)),
        "linear_residual_inf": lin_res_inf,
        "relative_linear_residual": rel_lin_res,
        "energy_quadratic_form": energy_norm_sq,
        "u_min": float(np.min(u_h)),
        "u_max": float(np.max(u_h)),
        "u_left": float(u_h[0]),
        "u_right": float(u_h[-1]),
        "x_nodes": x_nodes.tolist(),
        "u_h": u_h.tolist(),
        "errors": errors,
    }


def solve_fem_1d_bvp_galerkin(params: dict[str, Any]) -> dict[str, Any]:
    preset_name = params.get("preset")
    cfg: dict[str, Any] = {}
    if preset_name is not None:
        pname = _as_str(preset_name, "preset").lower()
        if pname not in _BVP_PRESETS:
            raise ValueError(f"Unknown BVP preset '{pname}'; expected one of: {', '.join(sorted(_BVP_PRESETS))}")
        cfg.update(_BVP_PRESETS[pname])
    elif not any(k in params for k in ("p", "q", "f", "bc_left", "bc_right")):
        cfg.update(_BVP_PRESETS["sin_pi"])
        preset_name = "sin_pi"

    # Merge explicit overrides cleanly
    for k in ("a", "b", "p", "q", "f", "bc_left", "bc_right", "u_exact", "du_exact"):
        if k in params and params[k] is not None:
            cfg[k] = params[k]

    a = _as_float(cfg.get("a", 0.0), "a")
    b = _as_float(cfg.get("b", 1.0), "b")
    if b <= a:
        raise ValueError(f"Domain endpoints must satisfy b > a, got a={a}, b={b}")

    p_fn = _compile_safe_math_expr(cfg.get("p", 1.0), "p", frozenset({"x"}))
    q_fn = _compile_safe_math_expr(cfg.get("q", 0.0), "q", frozenset({"x"}))
    f_fn = _compile_safe_math_expr(cfg.get("f", 0.0), "f", frozenset({"x"}))
    u_exact_fn = (
        _compile_safe_math_expr(cfg["u_exact"], "u_exact", frozenset({"x"}))
        if cfg.get("u_exact") is not None
        else None
    )
    du_exact_fn = (
        _compile_safe_math_expr(cfg["du_exact"], "du_exact", frozenset({"x"}))
        if cfg.get("du_exact") is not None
        else None
    )

    bc_left = _parse_1d_bc(cfg.get("bc_left", {"type": "dirichlet", "value": 0.0}), "bc_left")
    bc_right = _parse_1d_bc(cfg.get("bc_right", {"type": "dirichlet", "value": 0.0}), "bc_right")

    # Mesh construction: explicit `nodes` or uniform `n_elements`
    if "nodes" in params and params["nodes"] is not None:
        raw_nodes = params["nodes"]
        if not isinstance(raw_nodes, (list, tuple)) or len(raw_nodes) < MIN_BVP_ELEMENTS + 1:
            raise ValueError(f"'nodes' must contain at least {MIN_BVP_ELEMENTS + 1} coordinates")
        if len(raw_nodes) > MAX_BVP_ELEMENTS + 1:
            raise ValueError(f"'nodes' count ({len(raw_nodes)}) exceeds cap ({MAX_BVP_ELEMENTS + 1})")
        x_nodes = np.array([_as_float(v, f"nodes[{i}]") for i, v in enumerate(raw_nodes)], dtype=np.float64)
        if np.any(np.diff(x_nodes) <= MIN_ELEMENT_LENGTH):
            raise ValueError("'nodes' must be strictly increasing")
        a = float(x_nodes[0])
        b = float(x_nodes[-1])
        n_elements = int(x_nodes.shape[0] - 1)
    else:
        n_elements = _as_int(params.get("n_elements", 32), "n_elements", min_val=MIN_BVP_ELEMENTS, max_val=MAX_BVP_ELEMENTS)
        x_nodes = np.linspace(a, b, n_elements + 1, dtype=np.float64)

    primary = _solve_1d_bvp_single_mesh(
        x_nodes, p_fn, q_fn, f_fn, bc_left, bc_right, u_exact_fn, du_exact_fn
    )
    if not primary.get("ok"):
        return primary

    # Optional multi-mesh convergence study
    conv_flag = _as_bool(params.get("convergence_study", False), "convergence_study")
    convergence_report: dict[str, Any] | None = None
    if conv_flag or "mesh_sizes" in params:
        raw_meshes = params.get("mesh_sizes", [8, 16, 32, 64])
        if not isinstance(raw_meshes, (list, tuple)) or len(raw_meshes) < 2:
            raise ValueError("'mesh_sizes' must be a list of at least 2 element counts")
        if len(raw_meshes) > MAX_CONVERGENCE_MESHES:
            raise ValueError(f"'mesh_sizes' length exceeds cap ({MAX_CONVERGENCE_MESHES})")
        mesh_sizes = [
            _as_int(m, f"mesh_sizes[{i}]", min_val=MIN_BVP_ELEMENTS, max_val=MAX_BVP_ELEMENTS)
            for i, m in enumerate(raw_meshes)
        ]
        if any(mesh_sizes[i + 1] <= mesh_sizes[i] for i in range(len(mesh_sizes) - 1)):
            raise ValueError("'mesh_sizes' must be strictly increasing")
        if u_exact_fn is None:
            raise ValueError("Convergence study requires 'u_exact' (or a built-in preset)")

        rows: list[dict[str, Any]] = []
        l2_rates: list[float] = []
        h1_rates: list[float] = []
        for ne in mesh_sizes:
            xm = np.linspace(a, b, ne + 1, dtype=np.float64)
            rm = _solve_1d_bvp_single_mesh(
                xm, p_fn, q_fn, f_fn, bc_left, bc_right, u_exact_fn, du_exact_fn
            )
            if not rm.get("ok"):
                return rm
            err = rm["errors"]
            assert err is not None
            row = {
                "n_elements": ne,
                "h": rm["h_max"],
                "l2_error": err["l2_error"],
                "h1_seminorm_error": err["h1_seminorm_error"],
                "h1_error": err["h1_error"],
                "nodal_linf_error": err["nodal_linf_error"],
                "linear_residual_inf": rm["linear_residual_inf"],
            }
            if rows:
                prev = rows[-1]
                h_ratio = prev["h"] / row["h"]
                if row["l2_error"] > 1e-14 and prev["l2_error"] > 1e-14:
                    rate_l2 = math.log(prev["l2_error"] / row["l2_error"]) / math.log(h_ratio)
                    row["l2_rate"] = rate_l2
                    l2_rates.append(rate_l2)
                if row["h1_seminorm_error"] > 1e-14 and prev["h1_seminorm_error"] > 1e-14:
                    rate_h1 = math.log(prev["h1_seminorm_error"] / row["h1_seminorm_error"]) / math.log(h_ratio)
                    row["h1_rate"] = rate_h1
                    h1_rates.append(rate_h1)
            rows.append(row)

        final_l2_rate = l2_rates[-1] if l2_rates else None
        final_h1_rate = h1_rates[-1] if h1_rates else None
        convergence_report = {
            "meshes": rows,
            "l2_rates": l2_rates,
            "h1_rates": h1_rates,
            "asymptotic_l2_rate": final_l2_rate,
            "asymptotic_h1_rate": final_h1_rate,
            "o_h2_l2_verified": bool(final_l2_rate is not None and final_l2_rate >= 1.9),
            "o_h1_h1_verified": bool(final_h1_rate is not None and final_h1_rate >= 0.95),
        }

    include_solution = _as_bool(params.get("include_solution", n_elements <= 128), "include_solution")
    out: dict[str, Any] = {
        "ok": True,
        "mode": "fem_1d_bvp_galerkin",
        "preset": preset_name,
        "domain": [a, b],
        "bc_left": bc_left,
        "bc_right": bc_right,
        "n_elements": primary["n_elements"],
        "n_nodes": primary["n_nodes"],
        "h_max": primary["h_max"],
        "h_min": primary["h_min"],
        "linear_residual_inf": primary["linear_residual_inf"],
        "relative_linear_residual": primary["relative_linear_residual"],
        "energy_quadratic_form": primary["energy_quadratic_form"],
        "u_min": primary["u_min"],
        "u_max": primary["u_max"],
        "u_left": primary["u_left"],
        "u_right": primary["u_right"],
        "errors": primary["errors"],
        "convergence_study": convergence_report,
        "verified": bool(
            primary["relative_linear_residual"] < 1e-10
            and (
                convergence_report is None
                or (convergence_report["o_h2_l2_verified"] and convergence_report["o_h1_h1_verified"])
            )
        ),
    }
    if include_solution:
        out["x_nodes"] = primary["x_nodes"]
        out["u_h"] = primary["u_h"]
    return out


# ===========================================================================
# MODE 3: `multigrid_2d_poisson`
#   Geometric Multigrid V-Cycle for -nabla^2 u = f on [0, Lx] x [0, Ly]
# ===========================================================================
def _mg_rb_gs_sweep(
    u: np.ndarray,
    f: np.ndarray,
    cx: float,
    cy: float,
    inv_diag: float,
    sweeps: int,
) -> None:
    """In-place vectorized Red-Black Gauss-Seidel smoothing on interior grid points."""
    for _ in range(sweeps):
        # Red points: (i + j) even
        u[1:-1:2, 1:-1:2] = inv_diag * (
            f[1:-1:2, 1:-1:2]
            + cx * (u[0:-2:2, 1:-1:2] + u[2::2, 1:-1:2])
            + cy * (u[1:-1:2, 0:-2:2] + u[1:-1:2, 2::2])
        )
        u[2:-1:2, 2:-1:2] = inv_diag * (
            f[2:-1:2, 2:-1:2]
            + cx * (u[1:-2:2, 2:-1:2] + u[3::2, 2:-1:2])
            + cy * (u[2:-1:2, 1:-2:2] + u[2:-1:2, 3::2])
        )
        # Black points: (i + j) odd
        u[1:-1:2, 2:-1:2] = inv_diag * (
            f[1:-1:2, 2:-1:2]
            + cx * (u[0:-2:2, 2:-1:2] + u[2::2, 2:-1:2])
            + cy * (u[1:-1:2, 1:-2:2] + u[1:-1:2, 3::2])
        )
        u[2:-1:2, 1:-1:2] = inv_diag * (
            f[2:-1:2, 1:-1:2]
            + cx * (u[1:-2:2, 1:-1:2] + u[3::2, 1:-1:2])
            + cy * (u[2:-1:2, 0:-2:2] + u[2:-1:2, 2::2])
        )


def _mg_residual(u: np.ndarray, f: np.ndarray, cx: float, cy: float) -> np.ndarray:
    """Compute interior residual r = f - (-nabla_h^2 u) with 0 on boundary."""
    r = np.zeros_like(u)
    diag = 2.0 * (cx + cy)
    r[1:-1, 1:-1] = (
        f[1:-1, 1:-1]
        - diag * u[1:-1, 1:-1]
        + cx * (u[0:-2, 1:-1] + u[2:, 1:-1])
        + cy * (u[1:-1, 0:-2] + u[1:-1, 2:])
    )
    return r


def _mg_restrict_full_weighting(r_fine: np.ndarray) -> np.ndarray:
    """9-point Full-Weighting restriction operator I_h^{2h} from (2m+1)x(2m+1) to (m+1)x(m+1)."""
    nf = r_fine.shape[0]
    nc = (nf - 1) // 2 + 1
    r_coarse = np.zeros((nc, nc), dtype=np.float64)
    # Interior coarse indices 1..nc-2 correspond to even fine indices 2..nf-3
    r_coarse[1:-1, 1:-1] = (
        4.0 * r_fine[2:-2:2, 2:-2:2]
        + 2.0
        * (
            r_fine[1:-3:2, 2:-2:2]
            + r_fine[3:-1:2, 2:-2:2]
            + r_fine[2:-2:2, 1:-3:2]
            + r_fine[2:-2:2, 3:-1:2]
        )
        + (
            r_fine[1:-3:2, 1:-3:2]
            + r_fine[1:-3:2, 3:-1:2]
            + r_fine[3:-1:2, 1:-3:2]
            + r_fine[3:-1:2, 3:-1:2]
        )
    ) * 0.0625
    return r_coarse


def _mg_prolong_bilinear(e_coarse: np.ndarray) -> np.ndarray:
    """Bilinear prolongation operator I_{2h}^h from (m+1)x(m+1) to (2m+1)x(2m+1)."""
    nc = e_coarse.shape[0]
    nf = 2 * (nc - 1) + 1
    e_fine = np.zeros((nf, nf), dtype=np.float64)
    # Coincident nodes
    e_fine[0::2, 0::2] = e_coarse
    # Vertical edge midpoints (odd i, even j)
    e_fine[1::2, 0::2] = 0.5 * (e_coarse[:-1, :] + e_coarse[1:, :])
    # Horizontal edge midpoints (even i, odd j)
    e_fine[0::2, 1::2] = 0.5 * (e_coarse[:, :-1] + e_coarse[:, 1:])
    # Cell centers (odd i, odd j)
    e_fine[1::2, 1::2] = 0.25 * (
        e_coarse[:-1, :-1] + e_coarse[1:, :-1] + e_coarse[:-1, 1:] + e_coarse[1:, 1:]
    )
    return e_fine


def _mg_v_cycle(
    u: np.ndarray,
    f: np.ndarray,
    hx: float,
    hy: float,
    nu1: int,
    nu2: int,
) -> None:
    """Recursive Geometric Multigrid V-Cycle with exact coarse solve at 3x3 grid."""
    n = u.shape[0]
    cx = 1.0 / (hx * hx)
    cy = 1.0 / (hy * hy)
    inv_diag = 1.0 / (2.0 * (cx + cy))

    if n == 3:
        # Exact 1-node interior direct solve
        u[1, 1] = inv_diag * (
            f[1, 1] + cx * (u[0, 1] + u[2, 1]) + cy * (u[1, 0] + u[1, 2])
        )
        return

    # 1. Pre-smoothing (Red-Black Gauss-Seidel)
    _mg_rb_gs_sweep(u, f, cx, cy, inv_diag, nu1)

    # 2. Residual computation
    r_fine = _mg_residual(u, f, cx, cy)

    # 3. Full-weighting restriction
    r_coarse = _mg_restrict_full_weighting(r_fine)

    # 4. Coarse-grid error correction (homogeneous Dirichlet boundary)
    e_coarse = np.zeros_like(r_coarse)
    _mg_v_cycle(e_coarse, r_coarse, 2.0 * hx, 2.0 * hy, nu1, nu2)

    # 5. Bilinear prolongation and interior correction
    e_fine = _mg_prolong_bilinear(e_coarse)
    u[1:-1, 1:-1] += e_fine[1:-1, 1:-1]

    # 6. Post-smoothing (Red-Black Gauss-Seidel)
    _mg_rb_gs_sweep(u, f, cx, cy, inv_diag, nu2)


def _mg_direct_exact_discrete(u_bc: np.ndarray, f: np.ndarray, hx: float, hy: float) -> np.ndarray:
    """Direct sparse LU solve of the exact 5-point discrete Poisson system for cross-checking."""
    n = u_bc.shape[0]
    m = n - 2
    cx = 1.0 / (hx * hx)
    cy = 1.0 / (hy * hy)

    # 1D Laplacians
    Ix = sp_sparse.eye(m, format="csc")
    Iy = sp_sparse.eye(m, format="csc")
    off_1d = -np.ones(m - 1, dtype=np.float64)
    diag_1d = 2.0 * np.ones(m, dtype=np.float64)
    Tx = sp_sparse.diags([off_1d, diag_1d, off_1d], [-1, 0, 1], shape=(m, m), format="csc") * cx
    Ty = sp_sparse.diags([off_1d, diag_1d, off_1d], [-1, 0, 1], shape=(m, m), format="csc") * cy
    # Row-major index (i-1)*m + (j-1): x is row index i, y is col index j
    A = sp_sparse.kron(Tx, Iy, format="csc") + sp_sparse.kron(Ix, Ty, format="csc")

    rhs = f[1:-1, 1:-1].copy()
    rhs[0, :] += cx * u_bc[0, 1:-1]
    rhs[-1, :] += cx * u_bc[-1, 1:-1]
    rhs[:, 0] += cy * u_bc[1:-1, 0]
    rhs[:, -1] += cy * u_bc[1:-1, -1]

    u_int = sp_spla.spsolve(A, rhs.ravel()).reshape((m, m))
    u_out = u_bc.copy()
    u_out[1:-1, 1:-1] = u_int
    return u_out


def _build_mg_problem_fields(
    N: int,
    Lx: float,
    Ly: float,
    params: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, str]:
    """Construct (f_grid, u_bc_grid, u_exact_grid, problem_label) on N x N mesh."""
    x = np.linspace(0.0, Lx, N, dtype=np.float64)
    y = np.linspace(0.0, Ly, N, dtype=np.float64)
    X, Y = np.meshgrid(x, y, indexing="ij")

    if "f_grid" in params and params["f_grid"] is not None:
        raw_f = params["f_grid"]
        f_arr = np.asarray(raw_f, dtype=np.float64)
        if f_arr.shape != (N, N) or not np.all(np.isfinite(f_arr)):
            raise ValueError(f"'f_grid' must be a finite {N}x{N} 2D array")
        u_bc = np.zeros((N, N), dtype=np.float64)
        if "u_bc_grid" in params and params["u_bc_grid"] is not None:
            bc_arr = np.asarray(params["u_bc_grid"], dtype=np.float64)
            if bc_arr.shape != (N, N) or not np.all(np.isfinite(bc_arr)):
                raise ValueError(f"'u_bc_grid' must be a finite {N}x{N} 2D array")
            u_bc[0, :] = bc_arr[0, :]
            u_bc[-1, :] = bc_arr[-1, :]
            u_bc[:, 0] = bc_arr[:, 0]
            u_bc[:, -1] = bc_arr[:, -1]
        return f_arr, u_bc, None, "custom_grid"

    if "f_expr" in params and params["f_expr"] is not None:
        f_fn = _compile_safe_math_expr(params["f_expr"], "f_expr", frozenset({"x", "y"}))
        f_grid = f_fn(x=X, y=Y)
        u_bc = np.zeros((N, N), dtype=np.float64)
        u_exact: np.ndarray | None = None
        if "u_exact_expr" in params and params["u_exact_expr"] is not None:
            u_fn = _compile_safe_math_expr(params["u_exact_expr"], "u_exact_expr", frozenset({"x", "y"}))
            u_exact = u_fn(x=X, y=Y)
        if "g_expr" in params and params["g_expr"] is not None:
            g_fn = _compile_safe_math_expr(params["g_expr"], "g_expr", frozenset({"x", "y"}))
            g_grid = g_fn(x=X, y=Y)
            u_bc[0, :] = g_grid[0, :]
            u_bc[-1, :] = g_grid[-1, :]
            u_bc[:, 0] = g_grid[:, 0]
            u_bc[:, -1] = g_grid[:, -1]
        elif u_exact is not None:
            u_bc[0, :] = u_exact[0, :]
            u_bc[-1, :] = u_exact[-1, :]
            u_bc[:, 0] = u_exact[:, 0]
            u_bc[:, -1] = u_exact[:, -1]
        return f_grid, u_bc, u_exact, "custom_expr"

    problem = _as_str(params.get("problem", "sin_sin"), "problem").lower()
    if problem == "sin_sin":
        kx = _as_int(params.get("kx_mode", 1), "kx_mode", min_val=1, max_val=8)
        ky = _as_int(params.get("ky_mode", 1), "ky_mode", min_val=1, max_val=8)
        amp = _as_float(params.get("amplitude", 1.0), "amplitude")
        wx = kx * math.pi / Lx
        wy = ky * math.pi / Ly
        u_exact = amp * np.sin(wx * X) * np.sin(wy * Y)
        f_grid = (wx * wx + wy * wy) * u_exact
        u_bc = np.zeros((N, N), dtype=np.float64)
        return f_grid, u_bc, u_exact, "sin_sin"

    if problem == "poly_bubble":
        # u(x,y) = x*(Lx-x)*y*(Ly-y), -nabla^2 u = 2*(x*(Lx-x) + y*(Ly-y)), u=0 on boundary
        u_exact = X * (Lx - X) * Y * (Ly - Y)
        f_grid = 2.0 * (X * (Lx - X) + Y * (Ly - Y))
        u_bc = np.zeros((N, N), dtype=np.float64)
        return f_grid, u_bc, u_exact, "poly_bubble"

    if problem == "nonhomogeneous_exp_cos":
        # u(x,y) = exp(x) * cos(pi * y / Ly)
        # u_xx = u, u_yy = -(pi/Ly)^2 u => -nabla^2 u = ((pi/Ly)^2 - 1) * u
        wy = math.pi / Ly
        u_exact = np.exp(X) * np.cos(wy * Y)
        f_grid = (wy * wy - 1.0) * u_exact
        u_bc = np.zeros((N, N), dtype=np.float64)
        u_bc[0, :] = u_exact[0, :]
        u_bc[-1, :] = u_exact[-1, :]
        u_bc[:, 0] = u_exact[:, 0]
        u_bc[:, -1] = u_exact[:, -1]
        return f_grid, u_bc, u_exact, "nonhomogeneous_exp_cos"

    if problem == "harmonic_laplace":
        # -nabla^2 u = 0, u(x, Ly) = sin(pi*x/Lx), u=0 on other 3 boundaries
        wx = math.pi / Lx
        u_exact = np.sin(wx * X) * np.sinh(wx * Y) / math.sinh(wx * Ly)
        f_grid = np.zeros((N, N), dtype=np.float64)
        u_bc = np.zeros((N, N), dtype=np.float64)
        u_bc[:, -1] = np.sin(wx * x)
        return f_grid, u_bc, u_exact, "harmonic_laplace"

    raise ValueError(
        f"Unknown multigrid_2d_poisson problem '{problem}'; expected one of: "
        "sin_sin, poly_bubble, nonhomogeneous_exp_cos, harmonic_laplace"
    )


def _run_mg_single_grid(
    N: int,
    Lx: float,
    Ly: float,
    max_cycles: int,
    tol: float,
    nu1: int,
    nu2: int,
    params: dict[str, Any],
    verify_vs_direct: bool,
) -> dict[str, Any]:
    hx = Lx / (N - 1)
    hy = Ly / (N - 1)
    cx = 1.0 / (hx * hx)
    cy = 1.0 / (hy * hy)

    f_grid, u_bc, u_exact, prob_label = _build_mg_problem_fields(N, Lx, Ly, params)
    u = u_bc.copy()

    r0 = _mg_residual(u, f_grid, cx, cy)
    area_w = math.sqrt(hx * hy)
    r0_l2 = float(np.linalg.norm(r0) * area_w)
    r0_linf = float(np.max(np.abs(r0)))
    r_denom = max(r0_l2, 1.0)

    res_l2_hist: list[float] = [r0_l2]
    res_linf_hist: list[float] = [r0_linf]
    ratios: list[float] = []
    cycles_done = 0

    for cyc in range(1, max_cycles + 1):
        _mg_v_cycle(u, f_grid, hx, hy, nu1, nu2)
        cycles_done = cyc
        rk = _mg_residual(u, f_grid, cx, cy)
        rk_l2 = float(np.linalg.norm(rk) * area_w)
        rk_linf = float(np.max(np.abs(rk)))
        if res_l2_hist[-1] > 1e-15:
            ratios.append(rk_l2 / res_l2_hist[-1])
        res_l2_hist.append(rk_l2)
        res_linf_hist.append(rk_linf)
        if rk_l2 <= tol and rk_linf <= tol * 10.0:
            break

    final_l2 = res_l2_hist[-1]
    final_linf = res_linf_hist[-1]
    rel_l2 = final_l2 / r_denom

    # Geometric mean convergence factor per V-cycle
    if cycles_done > 0 and r0_l2 > 1e-15 and final_l2 > 0.0:
        avg_factor = (final_l2 / r0_l2) ** (1.0 / cycles_done)
    elif ratios:
        avg_factor = float(np.mean(ratios))
    else:
        avg_factor = 0.0

    # Compare against analytical manufactured solution if available
    err_exact_linf: float | None = None
    err_exact_l2: float | None = None
    if u_exact is not None:
        diff_ex = u - u_exact
        err_exact_linf = float(np.max(np.abs(diff_ex)))
        err_exact_l2 = float(np.linalg.norm(diff_ex) * area_w)

    # Optional cross-check vs exact sparse direct discrete solution
    err_vs_direct_linf: float | None = None
    if verify_vs_direct:
        u_direct = _mg_direct_exact_discrete(u_bc, f_grid, hx, hy)
        err_vs_direct_linf = float(np.max(np.abs(u - u_direct)))

    n_levels = int(round(math.log2(N - 1)))
    return {
        "N": N,
        "hx": hx,
        "hy": hy,
        "n_levels": n_levels,
        "problem": prob_label,
        "v_cycles_executed": cycles_done,
        "nu1_pre_smooth": nu1,
        "nu2_post_smooth": nu2,
        "initial_residual_l2": r0_l2,
        "final_residual_l2": final_l2,
        "final_residual_linf": final_linf,
        "relative_residual_l2": rel_l2,
        "average_convergence_factor": avg_factor,
        "residual_l2_history": res_l2_hist,
        "residual_linf_history": res_linf_hist,
        "converged": bool(final_l2 <= tol),
        "u_min": float(np.min(u)),
        "u_max": float(np.max(u)),
        "u_center": float(u[N // 2, N // 2]),
        "error_vs_analytical_linf": err_exact_linf,
        "error_vs_analytical_l2": err_exact_l2,
        "error_vs_direct_discrete_linf": err_vs_direct_linf,
        "u_grid": u,
    }


def solve_multigrid_2d_poisson(params: dict[str, Any]) -> dict[str, Any]:
    N = _as_int(params.get("N", 65), "N", min_val=5, max_val=65)
    if N not in VALID_MG_GRID_SIZES:
        raise ValueError(
            f"Multigrid grid size N must be of the form 2^k + 1 in {VALID_MG_GRID_SIZES}, got {N}"
        )
    Lx = _as_float(params.get("Lx", 1.0), "Lx", strictly_positive=True)
    Ly = _as_float(params.get("Ly", 1.0), "Ly", strictly_positive=True)
    max_cycles = _as_int(params.get("max_v_cycles", params.get("v_cycles", 12)), "max_v_cycles", min_val=1, max_val=MAX_MG_V_CYCLES)
    tol = _as_float(params.get("tol", 1e-10), "tol", strictly_positive=True)
    nu1 = _as_int(params.get("nu1", 2), "nu1", min_val=1, max_val=MAX_MG_SMOOTH_SWEEPS)
    nu2 = _as_int(params.get("nu2", 2), "nu2", min_val=1, max_val=MAX_MG_SMOOTH_SWEEPS)
    verify_direct = _as_bool(params.get("verify_vs_direct", False), "verify_vs_direct")
    include_grid = _as_bool(params.get("include_grid", False), "include_grid")

    res = _run_mg_single_grid(N, Lx, Ly, max_cycles, tol, nu1, nu2, params, verify_direct)

    # Optional multi-grid O(h^2) convergence study
    conv_flag = _as_bool(params.get("convergence_study", False), "convergence_study")
    conv_report: dict[str, Any] | None = None
    if conv_flag or "grid_sizes" in params:
        if "f_grid" in params and params["f_grid"] is not None:
            raise ValueError("Cannot run multi-grid convergence study with a fixed-size raw 'f_grid'")
        raw_grids = params.get("grid_sizes", [9, 17, 33, 65])
        if not isinstance(raw_grids, (list, tuple)) or len(raw_grids) < 2:
            raise ValueError("'grid_sizes' must be a list of at least 2 valid grid sizes")
        grids = [_as_int(g, f"grid_sizes[{i}]", min_val=5, max_val=65) for i, g in enumerate(raw_grids)]
        for g in grids:
            if g not in VALID_MG_GRID_SIZES:
                raise ValueError(f"Invalid grid size {g} in 'grid_sizes'; must be in {VALID_MG_GRID_SIZES}")
        if any(grids[i + 1] <= grids[i] for i in range(len(grids) - 1)):
            raise ValueError("'grid_sizes' must be strictly increasing")

        rows: list[dict[str, Any]] = []
        orders_linf: list[float] = []
        orders_l2: list[float] = []
        for g in grids:
            rg = _run_mg_single_grid(g, Lx, Ly, max_cycles, tol, nu1, nu2, params, False)
            row: dict[str, Any] = {
                "N": g,
                "hx": rg["hx"],
                "hy": rg["hy"],
                "v_cycles_executed": rg["v_cycles_executed"],
                "final_residual_l2": rg["final_residual_l2"],
                "average_convergence_factor": rg["average_convergence_factor"],
                "error_vs_analytical_linf": rg["error_vs_analytical_linf"],
                "error_vs_analytical_l2": rg["error_vs_analytical_l2"],
            }
            if rows and row["error_vs_analytical_linf"] is not None and rows[-1]["error_vs_analytical_linf"] is not None:
                prev = rows[-1]
                h_ratio = prev["hx"] / row["hx"]
                if row["error_vs_analytical_linf"] > 1e-13 and prev["error_vs_analytical_linf"] > 1e-13:
                    ord_inf = math.log(prev["error_vs_analytical_linf"] / row["error_vs_analytical_linf"]) / math.log(h_ratio)
                    row["order_linf"] = ord_inf
                    orders_linf.append(ord_inf)
                if row["error_vs_analytical_l2"] > 1e-13 and prev["error_vs_analytical_l2"] > 1e-13:
                    ord_l2 = math.log(prev["error_vs_analytical_l2"] / row["error_vs_analytical_l2"]) / math.log(h_ratio)
                    row["order_l2"] = ord_l2
                    orders_l2.append(ord_l2)
            rows.append(row)

        asymptotic_order = orders_linf[-1] if orders_linf else None
        max_rho = max((r["average_convergence_factor"] for r in rows), default=0.0)
        conv_report = {
            "grids": rows,
            "orders_linf": orders_linf,
            "orders_l2": orders_l2,
            "asymptotic_order_linf": asymptotic_order,
            "max_convergence_factor": max_rho,
            "o_h2_verified": bool(asymptotic_order is not None and asymptotic_order >= 1.9),
            "mesh_independent_verified": bool(max_rho < 0.2),
        }

    u_grid = res.pop("u_grid")
    res["ok"] = True
    res["mode"] = "multigrid_2d_poisson"
    res["domain"] = [Lx, Ly]
    res["convergence_study"] = conv_report
    res["verified"] = bool(
        res["final_residual_l2"] < 1e-9
        and (conv_report is None or (conv_report["o_h2_verified"] and conv_report["mesh_independent_verified"]))
    )
    if include_grid:
        res["u_grid"] = u_grid.tolist()
    return res


# ===========================================================================
# MODE 4: `crank_nicolson_advection_diffusion`
#   1D Advection-Diffusion PDE: u_t + c u_x = nu u_xx (Periodic or Dirichlet)
# ===========================================================================
def _build_cn_operators(
    n_unknowns: int,
    dx: float,
    c: float,
    nu: float,
    bc: str,
    advection_scheme: str,
) -> tuple[sp_sparse.csc_matrix, np.ndarray, np.ndarray]:
    """Assemble sparse spatial operator L_h and boundary coefficient vectors (left_coeff, right_coeff)."""
    diff_sub = np.full(n_unknowns, nu / (dx * dx), dtype=np.float64)
    diff_diag = np.full(n_unknowns, -2.0 * nu / (dx * dx), dtype=np.float64)
    diff_sup = np.full(n_unknowns, nu / (dx * dx), dtype=np.float64)

    if advection_scheme == "central":
        adv_sub = np.full(n_unknowns, c / (2.0 * dx), dtype=np.float64)
        adv_diag = np.zeros(n_unknowns, dtype=np.float64)
        adv_sup = np.full(n_unknowns, -c / (2.0 * dx), dtype=np.float64)
    elif advection_scheme == "upwind":
        if c >= 0.0:
            adv_sub = np.full(n_unknowns, c / dx, dtype=np.float64)
            adv_diag = np.full(n_unknowns, -c / dx, dtype=np.float64)
            adv_sup = np.zeros(n_unknowns, dtype=np.float64)
        else:
            adv_sub = np.zeros(n_unknowns, dtype=np.float64)
            adv_diag = np.full(n_unknowns, c / dx, dtype=np.float64)
            adv_sup = np.full(n_unknowns, -c / dx, dtype=np.float64)
    else:
        raise ValueError(f"Unknown advection_scheme '{advection_scheme}'; expected central or upwind")

    sub = diff_sub + adv_sub
    diag = diff_diag + adv_diag
    sup = diff_sup + adv_sup

    L_mat = sp_sparse.diags(
        [sub[1:], diag, sup[:-1]],
        offsets=[-1, 0, 1],
        shape=(n_unknowns, n_unknowns),
        format="lil",
    )
    if bc == "periodic":
        L_mat[0, n_unknowns - 1] += sub[0]
        L_mat[n_unknowns - 1, 0] += sup[-1]

    left_bc_vec = np.zeros(n_unknowns, dtype=np.float64)
    right_bc_vec = np.zeros(n_unknowns, dtype=np.float64)
    if bc == "dirichlet":
        left_bc_vec[0] = sub[0]
        right_bc_vec[-1] = sup[-1]

    return L_mat.tocsc(), left_bc_vec, right_bc_vec


def solve_crank_nicolson_advection_diffusion(params: dict[str, Any]) -> dict[str, Any]:
    L = _as_float(params.get("L", 1.0), "L", strictly_positive=True)
    c = _as_float(params.get("c", 0.0), "c")
    nu = _as_float(params.get("nu", 0.01), "nu", non_negative=True)
    N = _as_int(params.get("N", 64), "N", min_val=MIN_CN_CELLS, max_val=MAX_CN_CELLS)
    bc = _as_str(params.get("bc", "dirichlet"), "bc").lower()
    if bc not in ("dirichlet", "periodic"):
        raise ValueError(f"Unknown bc '{bc}'; expected dirichlet or periodic")

    scheme = _as_str(params.get("scheme", "crank_nicolson"), "scheme").lower()
    if scheme == "crank_nicolson":
        theta = 0.5
    elif scheme == "backward_euler":
        theta = 1.0
    elif scheme == "theta":
        theta = _as_float(params.get("theta", 0.5), "theta", min_val=0.5, max_val=1.0)
    else:
        raise ValueError(f"Unknown time scheme '{scheme}'; expected crank_nicolson, backward_euler, or theta")

    adv_scheme = _as_str(params.get("advection_scheme", "central"), "advection_scheme").lower()
    if adv_scheme not in ("central", "upwind"):
        raise ValueError(f"Unknown advection_scheme '{adv_scheme}'; expected central or upwind")

    # Resolve dt / steps / t_end cleanly
    if "steps" in params and params["steps"] is not None:
        steps = _as_int(params["steps"], "steps", min_val=1, max_val=MAX_CN_STEPS)
        if "dt" in params and params["dt"] is not None:
            dt = _as_float(params["dt"], "dt", strictly_positive=True)
            t_end = dt * steps
        else:
            t_end = _as_float(params.get("t_end", 1.0), "t_end", strictly_positive=True)
            dt = t_end / steps
    else:
        t_end = _as_float(params.get("t_end", 1.0), "t_end", strictly_positive=True)
        dt = _as_float(params.get("dt", 0.005), "dt", strictly_positive=True)
        steps_f = t_end / dt
        steps = int(round(steps_f))
        if steps < 1 or steps > MAX_CN_STEPS:
            raise ValueError(f"Computed step count ({steps}) must be in [1, {MAX_CN_STEPS}]")
        dt = t_end / steps

    dx = L / N
    if bc == "periodic":
        x = np.linspace(0.0, L, N, endpoint=False, dtype=np.float64)
        n_unknowns = N
        g_left = 0.0
        g_right = 0.0
    else:
        x = np.linspace(0.0, L, N + 1, dtype=np.float64)
        n_unknowns = N - 1
        g_left = _as_float(params.get("g_left", 0.0), "g_left")
        g_right = _as_float(params.get("g_right", 0.0), "g_right")

    # Build initial condition & analytical reference if available
    ic_name = _as_str(params.get("ic", "sin_mode" if bc == "dirichlet" else "periodic_fourier"), "ic").lower()
    mode_k = _as_int(params.get("mode_k", 1), "mode_k", min_val=1, max_val=16)
    amp = _as_float(params.get("amplitude", 1.0), "amplitude")
    offset = _as_float(params.get("offset", 0.0), "offset")
    phase = _as_float(params.get("phase", 0.0), "phase")

    u_exact_final: np.ndarray | None = None
    exact_decay_factor: float | None = None
    discrete_cn_mode_amplification: float | None = None
    discrete_mode_err: float | None = None

    if "u0_values" in params and params["u0_values"] is not None:
        u0 = np.asarray(params["u0_values"], dtype=np.float64)
        expected_len = N if bc == "periodic" else (N + 1)
        if u0.ndim != 1 or u0.shape[0] != expected_len or not np.all(np.isfinite(u0)):
            raise ValueError(f"'u0_values' must be a finite 1D list of length {expected_len}")
        ic_name = "custom_array"
    elif "u0_expr" in params and params["u0_expr"] is not None:
        u0_fn = _compile_safe_math_expr(params["u0_expr"], "u0_expr", frozenset({"x"}))
        u0 = u0_fn(x=x)
        ic_name = "custom_expr"
    elif ic_name == "sin_mode":
        k_val = mode_k * math.pi / L
        u0 = amp * np.sin(k_val * x)
        if bc == "dirichlet" and abs(c) == 0.0 and abs(g_left) == 0.0 and abs(g_right) == 0.0:
            exact_decay_factor = math.exp(-nu * k_val * k_val * t_end)
            u_exact_final = exact_decay_factor * u0
            # Exact discrete eigenvalue of central 2nd difference for sin(k_val * x)
            lam_h = -(4.0 * nu / (dx * dx)) * (math.sin(0.5 * k_val * dx) ** 2)
            G_step = (1.0 + (1.0 - theta) * dt * lam_h) / (1.0 - theta * dt * lam_h)
            discrete_cn_mode_amplification = G_step ** steps
    elif ic_name == "periodic_fourier":
        if bc != "periodic":
            raise ValueError("ic='periodic_fourier' requires bc='periodic'")
        k_val = 2.0 * math.pi * mode_k / L
        u0 = offset + amp * np.cos(k_val * x + phase)
        exact_decay_factor = math.exp(-nu * k_val * k_val * t_end)
        u_exact_final = offset + amp * exact_decay_factor * np.cos(k_val * (x - c * t_end) + phase)
        if adv_scheme == "central":
            lam_h = complex(
                -(4.0 * nu / (dx * dx)) * (math.sin(0.5 * k_val * dx) ** 2),
                -(c / dx) * math.sin(k_val * dx),
            )
            G_step = (1.0 + (1.0 - theta) * dt * lam_h) / (1.0 - theta * dt * lam_h)
            discrete_cn_mode_amplification = abs(G_step ** steps)
    elif ic_name == "adv_diff_dirichlet":
        if bc != "dirichlet" or nu <= 0.0:
            raise ValueError("ic='adv_diff_dirichlet' requires bc='dirichlet' and nu > 0")
        if abs(c) * L / (2.0 * nu) > 40.0:
            raise ValueError("Domain Peclet too large for exp(c*x/(2*nu)) analytical mode without overflow")
        k_val = mode_k * math.pi / L
        spatial_env = np.exp((c / (2.0 * nu)) * x) * np.sin(k_val * x)
        u0 = amp * spatial_env
        if abs(g_left) == 0.0 and abs(g_right) == 0.0:
            decay_rate = nu * k_val * k_val + (c * c) / (4.0 * nu)
            exact_decay_factor = math.exp(-decay_rate * t_end)
            u_exact_final = exact_decay_factor * u0
    elif ic_name == "gaussian":
        x0 = _as_float(params.get("x0", 0.5 * L), "x0")
        sigma0 = _as_float(params.get("sigma0", 0.08 * L), "sigma0", strictly_positive=True)
        if bc == "periodic":
            # Periodic image sum for exact periodic Gaussian
            u0 = np.zeros_like(x)
            for shift in (-L, 0.0, L):
                u0 += amp * np.exp(-0.5 * ((x - x0 - shift) / sigma0) ** 2)
            # Analytical periodic spreading solution via periodic images
            sig_t = math.sqrt(sigma0 * sigma0 + 2.0 * nu * t_end)
            x_center = (x0 + c * t_end) % L
            u_exact_final = np.zeros_like(x)
            for shift in (-2.0 * L, -L, 0.0, L, 2.0 * L):
                u_exact_final += amp * (sigma0 / sig_t) * np.exp(-0.5 * ((x - x_center - shift) / sig_t) ** 2)
        else:
            u0 = amp * np.exp(-0.5 * ((x - x0) / sigma0) ** 2)
    else:
        raise ValueError(
            f"Unknown initial condition ic '{ic_name}'; expected sin_mode, periodic_fourier, "
            "adv_diff_dirichlet, or gaussian (or provide u0_expr / u0_values)"
        )

    if bc == "dirichlet":
        u0 = u0.copy()
        u0[0] = g_left
        u0[-1] = g_right

    # Assemble sparse operators and pre-factor LHS once with SuperLU
    L_mat, left_bc_vec, right_bc_vec = _build_cn_operators(n_unknowns, dx, c, nu, bc, adv_scheme)
    I_mat = sp_sparse.eye(n_unknowns, format="csc")
    A_lhs = (I_mat - theta * dt * L_mat).tocsc()
    B_rhs = (I_mat + (1.0 - theta) * dt * L_mat).tocsc()
    bc_forcing = dt * (left_bc_vec * g_left + right_bc_vec * g_right)

    lu = sp_spla.splu(A_lhs)

    # Dimensionless stability & resolution numbers
    courant = abs(c) * dt / dx
    fourier_num = nu * dt / (dx * dx)
    cell_peclet = (abs(c) * dx / nu) if nu > 0.0 else None
    domain_peclet = (abs(c) * L / nu) if nu > 0.0 else None

    # Exact discrete Fourier amplification spectral radius over all grid wavenumbers
    k_grid = np.linspace(0.0, math.pi, max(64, N + 1))
    if adv_scheme == "central":
        lam_grid = -(4.0 * nu / (dx * dx)) * (np.sin(0.5 * k_grid) ** 2) - 1j * (c / dx) * np.sin(k_grid)
    else:
        lam_grid = -(4.0 * nu / (dx * dx) + 2.0 * abs(c) / dx) * (np.sin(0.5 * k_grid) ** 2) - 1j * (c / dx) * np.sin(k_grid)
    G_grid = (1.0 + (1.0 - theta) * dt * lam_grid) / (1.0 - theta * dt * lam_grid)
    max_amplification_factor = float(np.max(np.abs(G_grid)))

    # Time stepping loop
    def _mass(u_full: np.ndarray) -> float:
        if bc == "periodic":
            return float(np.sum(u_full) * dx)
        return float(np.trapezoid(u_full, dx=dx))

    def _l2_energy(u_full: np.ndarray) -> float:
        if bc == "periodic":
            return 0.5 * float(np.sum(u_full * u_full) * dx)
        return 0.5 * float(np.trapezoid(u_full * u_full, dx=dx))

    u_curr = u0.copy()
    u_int = u_curr.copy() if bc == "periodic" else u_curr[1:-1].copy()

    mass_initial = _mass(u_curr)
    energy_initial = _l2_energy(u_curr)
    prev_energy = energy_initial
    energy_monotone_nonincreasing = True

    for _ in range(steps):
        rhs = B_rhs @ u_int + bc_forcing
        u_int = lu.solve(rhs)
        if not np.all(np.isfinite(u_int)):
            return _fail("Non-finite PDE solution encountered during Crank-Nicolson time stepping")
        if bc == "periodic":
            u_curr = u_int
        else:
            u_curr[0] = g_left
            u_curr[1:-1] = u_int
            u_curr[-1] = g_right
        e_now = _l2_energy(u_curr)
        if e_now > prev_energy + 1e-11 * max(energy_initial, 1.0):
            energy_monotone_nonincreasing = False
        prev_energy = e_now

    mass_final = _mass(u_curr)
    energy_final = _l2_energy(u_curr)
    mass_conservation_err = abs(mass_final - mass_initial)
    energy_change = energy_final - energy_initial

    # Analytical & discrete-mode verification metrics
    err_exact_linf: float | None = None
    err_exact_l2: float | None = None
    if u_exact_final is not None:
        diff = u_curr - u_exact_final
        err_exact_linf = float(np.max(np.abs(diff)))
        err_exact_l2 = float(math.sqrt(np.sum(diff * diff) * dx))

    if ic_name == "sin_mode" and discrete_cn_mode_amplification is not None:
        u_disc_exact = discrete_cn_mode_amplification * u0
        discrete_mode_err = float(np.max(np.abs(u_curr - u_disc_exact)))
    elif ic_name == "periodic_fourier" and adv_scheme == "central":
        k_val = 2.0 * math.pi * mode_k / L
        lam_h = complex(
            -(4.0 * nu / (dx * dx)) * (math.sin(0.5 * k_val * dx) ** 2),
            -(c / dx) * math.sin(k_val * dx),
        )
        G_pow = ((1.0 + (1.0 - theta) * dt * lam_h) / (1.0 - theta * dt * lam_h)) ** steps
        u_disc_exact = offset + amp * np.real(G_pow * np.exp(1j * (k_val * x + phase)))
        discrete_mode_err = float(np.max(np.abs(u_curr - u_disc_exact)))

    # Verification flags
    mass_ok = True if bc == "dirichlet" else (mass_conservation_err < 1e-10 * max(abs(mass_initial), 1.0))
    energy_ok = (
        abs(energy_change) < 1e-10 * max(energy_initial, 1.0)
        if (bc == "periodic" and nu == 0.0 and scheme == "crank_nicolson" and adv_scheme == "central")
        else (energy_monotone_nonincreasing if (bc == "periodic" or (g_left == 0.0 and g_right == 0.0)) else True)
    )
    stability_ok = max_amplification_factor <= 1.0 + 1e-12

    include_profile = _as_bool(params.get("include_profile", N <= 128), "include_profile")
    out: dict[str, Any] = {
        "ok": True,
        "mode": "crank_nicolson_advection_diffusion",
        "bc": bc,
        "scheme": scheme,
        "theta": theta,
        "advection_scheme": adv_scheme,
        "ic": ic_name,
        "L": L,
        "c": c,
        "nu": nu,
        "N": N,
        "dx": dx,
        "dt": dt,
        "steps": steps,
        "t_end": t_end,
        "courant_number": courant,
        "diffusion_fourier_number": fourier_num,
        "cell_peclet_number": cell_peclet,
        "domain_peclet_number": domain_peclet,
        "cell_peclet_nonoscillatory": (True if cell_peclet is None else bool(cell_peclet <= 2.0)),
        "max_amplification_factor": max_amplification_factor,
        "unconditionally_l2_stable": bool(theta >= 0.5 and stability_ok),
        "mass_initial": mass_initial,
        "mass_final": mass_final,
        "mass_conservation_error": mass_conservation_err,
        "energy_initial": energy_initial,
        "energy_final": energy_final,
        "energy_change": energy_change,
        "energy_monotone_nonincreasing": energy_monotone_nonincreasing,
        "u_min": float(np.min(u_curr)),
        "u_max": float(np.max(u_curr)),
        "exact_decay_factor": exact_decay_factor,
        "discrete_mode_amplification": discrete_cn_mode_amplification,
        "discrete_mode_error_linf": discrete_mode_err,
        "error_vs_analytical_linf": err_exact_linf,
        "error_vs_analytical_l2": err_exact_l2,
        "verified": bool(stability_ok and mass_ok and energy_ok),
    }
    if include_profile:
        out["x"] = x.tolist()
        out["u_final"] = u_curr.tolist()
    return out


# ===========================================================================
# Unified Fail-Closed Dispatchers & Aliases
# ===========================================================================
def tool_fem_multigrid_pde_oracle(mode: str, params: dict[str, Any]) -> dict[str, Any]:
    """Direct `(mode, params)` dispatcher returning strictly finite JSON-verified dicts."""
    try:
        if not isinstance(mode, str):
            return _fail(f"Parameter 'mode' must be a string, got {type(mode).__name__}")
        if len(mode) > MAX_STRING_LEN:
            return _fail(f"Parameter 'mode' exceeds maximum length ({MAX_STRING_LEN})")
        if not isinstance(params, dict):
            return _fail(f"Parameter 'params' must be a dictionary, got {type(params).__name__}")

        m = mode.lower().strip()
        if m == "fem_2d_truss_and_beam":
            return _finalize_result(solve_fem_2d_truss_and_beam(params))
        if m == "fem_1d_bvp_galerkin":
            return _finalize_result(solve_fem_1d_bvp_galerkin(params))
        if m == "multigrid_2d_poisson":
            return _finalize_result(solve_multigrid_2d_poisson(params))
        if m == "crank_nicolson_advection_diffusion":
            return _finalize_result(solve_crank_nicolson_advection_diffusion(params))
        return _fail(
            f"Unknown fem_multigrid_pde_oracle mode '{m}'; expected one of: "
            "fem_2d_truss_and_beam, fem_1d_bvp_galerkin, multigrid_2d_poisson, "
            "crank_nicolson_advection_diffusion"
        )
    except Exception as exc:
        return _fail(f"{type(exc).__name__}: {exc}")


def run_fem_multigrid_pde_oracle(args: dict[str, Any] | str) -> dict[str, Any]:
    """OpenAI tool-call dispatcher accepting {'mode', 'params'}, flat dict, or JSON string."""
    try:
        if isinstance(args, str):
            if len(args.encode("utf-8", errors="ignore")) > MAX_JSON_ARG_BYTES:
                return _fail(f"JSON arguments exceed maximum size ({MAX_JSON_ARG_BYTES} bytes)")
            parsed = json.loads(args)
            if not isinstance(parsed, dict):
                return _fail("JSON arguments must decode to an object")
            payload = parsed
        elif isinstance(args, dict):
            payload = args
        else:
            return _fail(f"Arguments must be a dict or JSON string, got {type(args).__name__}")

        raw_mode = payload.get("mode")
        if not isinstance(raw_mode, str) or not raw_mode.strip():
            return _fail("Missing or invalid required string argument 'mode'")
        if len(raw_mode) > MAX_STRING_LEN:
            return _fail(f"Argument 'mode' exceeds maximum length ({MAX_STRING_LEN})")
        mode = raw_mode.strip()

        if "params" in payload:
            raw_params = payload["params"]
            if isinstance(raw_params, str):
                if len(raw_params.encode("utf-8", errors="ignore")) > MAX_JSON_ARG_BYTES:
                    return _fail(f"JSON 'params' exceeds maximum size ({MAX_JSON_ARG_BYTES} bytes)")
                raw_params = json.loads(raw_params)
            if not isinstance(raw_params, dict):
                return _fail(f"'params' must be a JSON object, got {type(raw_params).__name__}")
            params = raw_params
        else:
            params = {k: v for k, v in payload.items() if k != "mode"}

        return tool_fem_multigrid_pde_oracle(mode, params)
    except Exception as exc:
        return _fail(f"{type(exc).__name__}: {exc}")


run_tool = run_fem_multigrid_pde_oracle


# ===========================================================================
# Canonical Demo Suite & CLI (`demo`, `schema`, `run`)
# ===========================================================================
def run_canonical_demo() -> dict[str, Any]:
    """Run deterministic end-to-end verification demos across all 4 FEM/Multigrid/PDE modes."""
    # 1a. Classic 3-bar symmetric textbook truss
    truss = tool_fem_multigrid_pde_oracle(
        "fem_2d_truss_and_beam",
        {
            "op": "truss_2d",
            "nodes": [[0.0, 0.0], [4.0, 0.0], [2.0, 2.0]],
            "elements": [
                {"nodes": [0, 1], "E": 200e9, "A": 0.002},
                {"nodes": [0, 2], "E": 200e9, "A": 0.002},
                {"nodes": [1, 2], "E": 200e9, "A": 0.002},
            ],
            "supports": [
                {"node": 0, "type": "pin"},
                {"node": 1, "type": "roller_y"},
            ],
            "forces": [{"node": 2, "fx": 0.0, "fy": -100_000.0}],
            "yield_stress": 250e6,
        },
    )

    # 1b. Classic Euler-Bernoulli cantilever beam: delta = P*L^3 / (3*E*I)
    P_cant, L_cant, E_cant, I_cant = -10_000.0, 2.0, 200e9, 4.0e-5
    exact_cant_tip = P_cant * (L_cant ** 3) / (3.0 * E_cant * I_cant)
    beam = tool_fem_multigrid_pde_oracle(
        "fem_2d_truss_and_beam",
        {
            "op": "beam_1d",
            "length": L_cant,
            "E": E_cant,
            "I": I_cant,
            "c": 0.1,
            "yield_stress": 250e6,
            "n_elements": 8,
            "bc_type": "cantilever",
            "tip_load": P_cant,
        },
    )
    cant_err = abs(beam.get("tip_deflection", 0.0) - exact_cant_tip)

    # 2. 1D Sturm-Liouville P1 Galerkin BVP convergence study
    bvp = tool_fem_multigrid_pde_oracle(
        "fem_1d_bvp_galerkin",
        {
            "preset": "variable_coeff",
            "n_elements": 64,
            "convergence_study": True,
            "mesh_sizes": [8, 16, 32, 64],
            "include_solution": False,
        },
    )

    # 3. 2D Geometric Multigrid V-Cycle on 65x65 grid vs sin(pi*x)*sin(pi*y)
    mg = tool_fem_multigrid_pde_oracle(
        "multigrid_2d_poisson",
        {
            "N": 65,
            "problem": "sin_sin",
            "max_v_cycles": 12,
            "tol": 1e-10,
            "convergence_study": True,
            "grid_sizes": [9, 17, 33, 65],
        },
    )

    # 4. Crank-Nicolson exact heat decay exp(-nu * pi^2 * t)
    cn = tool_fem_multigrid_pde_oracle(
        "crank_nicolson_advection_diffusion",
        {
            "bc": "dirichlet",
            "ic": "sin_mode",
            "L": 1.0,
            "c": 0.0,
            "nu": 0.1,
            "N": 128,
            "t_end": 0.5,
            "steps": 250,
            "include_profile": False,
        },
    )

    checks = {
        "truss_3bar_equilibrium": bool(
            truss.get("ok")
            and truss.get("equilibrium_residual_inf", 1.0) < 1e-10
            and truss.get("relative_equilibrium_residual", 1.0) < 1e-12
            and truss.get("verified")
        ),
        "cantilever_exact_match": bool(
            beam.get("ok")
            and cant_err < 1e-12
            and beam.get("relative_equilibrium_residual", 1.0) < 1e-10
            and beam.get("verified")
        ),
        "bvp_galerkin_o_h2_l2_o_h1_h1": bool(
            bvp.get("ok")
            and bvp.get("convergence_study", {}).get("o_h2_l2_verified")
            and bvp.get("convergence_study", {}).get("o_h1_h1_verified")
        ),
        "multigrid_65x65_residual_lt_1e9": bool(
            mg.get("ok")
            and mg.get("final_residual_l2", 1.0) < 1e-9
            and mg.get("v_cycles_executed", 99) <= 12
            and mg.get("convergence_study", {}).get("o_h2_verified")
        ),
        "crank_nicolson_heat_decay": bool(
            cn.get("ok")
            and cn.get("verified")
            and cn.get("discrete_mode_error_linf", 1.0) < 1e-12
            and cn.get("error_vs_analytical_linf", 1.0) < 1e-4
        ),
    }
    all_ok = all(checks.values())

    return _finalize_result(
        {
            "ok": all_ok,
            "oracle": "fem_multigrid_pde_oracle",
            "version": ORACLE_VERSION,
            "all_verified": all_ok,
            "checks": checks,
            "summary": {
                "truss_equilibrium_residual_inf": truss.get("equilibrium_residual_inf"),
                "truss_min_safety_factor": truss.get("min_safety_factor"),
                "cantilever_tip_error": cant_err,
                "cantilever_equilibrium_residual_inf": beam.get("equilibrium_residual_inf"),
                "cantilever_relative_equilibrium_residual": beam.get("relative_equilibrium_residual"),
                "bvp_l2_rate": bvp.get("convergence_study", {}).get("asymptotic_l2_rate"),
                "bvp_h1_rate": bvp.get("convergence_study", {}).get("asymptotic_h1_rate"),
                "mg_65x65_v_cycles": mg.get("v_cycles_executed"),
                "mg_65x65_final_residual_l2": mg.get("final_residual_l2"),
                "mg_65x65_order_linf": mg.get("convergence_study", {}).get("asymptotic_order_linf"),
                "cn_discrete_mode_error_linf": cn.get("discrete_mode_error_linf"),
                "cn_analytical_error_linf": cn.get("error_vs_analytical_linf"),
            },
        }
    )


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fem_multigrid_pde_oracle",
        description="Tool #55: Deterministic FEM, Geometric Multigrid PDE & Structural Mechanics Oracle",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run canonical verification suite across all 4 modes.")
    p_demo.add_argument("--json", action="store_true", help="Emit strict-finite JSON output.")

    sub.add_parser("schema", help="Print the OpenAI function-calling tool schema as strict JSON.")

    p_run = sub.add_parser("run", help="Execute a single oracle call via mode and JSON params.")
    p_run.add_argument("--mode", required=True, type=str, help="Oracle mode name.")
    p_run.add_argument("--params", default="{}", type=str, help="JSON object string of mode parameters.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "schema":
        print(json.dumps(OPENAI_FEM_MULTIGRID_PDE_ORACLE_TOOL_SCHEMA, indent=2, allow_nan=False))
        return 0

    if args.command == "demo":
        res = run_canonical_demo()
        if args.json:
            print(json.dumps(res, indent=2, allow_nan=False))
        else:
            s = res["summary"]
            print(
                f"[Tool #55 FEM / Multigrid / PDE Oracle DEMO] "
                f"TrussRes={s['truss_equilibrium_residual_inf']:.2e} (SF={s['truss_min_safety_factor']:.2f}) | "
                f"CantErr={s['cantilever_tip_error']:.2e} | "
                f"BVP_L2={s['bvp_l2_rate']:.3f}/H1={s['bvp_h1_rate']:.3f} | "
                f"MG65={s['mg_65x65_final_residual_l2']:.2e} ({s['mg_65x65_v_cycles']}V, O(h^{s['mg_65x65_order_linf']:.2f})) | "
                f"CN_err={s['cn_analytical_error_linf']:.2e} (disc={s['cn_discrete_mode_error_linf']:.2e}) | "
                f"ALL_VERIFIED={res['all_verified']}"
            )
        return 0 if res.get("all_verified") else 1

    if args.command == "run":
        res = run_fem_multigrid_pde_oracle({"mode": args.mode, "params": args.params})
        print(json.dumps(res, indent=2, allow_nan=False))
        return 0 if res.get("ok") else 1

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
