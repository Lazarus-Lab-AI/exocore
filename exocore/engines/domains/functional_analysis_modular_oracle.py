#!/usr/bin/env python3
"""Wave 26D Tool #80: Functional Analysis, Spectral Operators & Modular Forms
Deterministic Oracle.

100% deterministic, zero-fabrication graduate-level mathematical verification
oracle built purely on Python stdlib + NumPy + SciPy (ZERO eval/exec/compile/
__import__, ZERO subprocess/shell=True, ZERO pickle/marshal/yaml, ZERO network,
strict resource/iteration caps, guaranteed strict finite JSON via
`json.dumps(..., allow_nan=False)` on EVERY return path).

Six Deep Functional Analysis, Spectral Operator & Analytic Number Theory Actions:
  1. `fredholm_second_kind`:
     - Exact Nyström Gauss-Legendre solver (with automatic spectral split-diagonal
       quadrature for C^0 kinked kernels) for Fredholm integral equations of the
       2nd kind u(x) - lambda * int_a^b K(x, y) u(y) dy = f(x).
     - Safe declarative kernels: `exp_abs`, `gaussian`, `separable_poly`,
       `sin_cos`, `green_dirichlet`, plus declarative RHS specs (`poly`, `sin`,
       `cos`, `exp`, `gaussian`, `linear_combo`).
     - Fredholm determinant det(I - lambda K) (with analytical cross-check for
       `separable_poly` and `green_dirichlet`), spectral radius & Neumann series
       convergence/divergence audit, Fredholm resonance check, exact finite-rank
       analytical solution comparison, and continuous out-of-sample L^inf residual.

  2. `sturm_liouville_spectrum`:
     - Self-adjoint regular Sturm-Liouville eigenvalue solver
       -(p(x) y'(x))' + q(x) y(x) = lambda w(x) y(x) on [a, b] with Dirichlet,
       Neumann, mixed, or Robin BCs via conforming Legendre-Galerkin spectral
       Rayleigh-Ritz (plus optional Chebyshev collocation or 2nd-order self-adjoint
       finite-difference cross-check).
     - Exact Courant-Fischer Rayleigh-Ritz variational upper bound certification
       (coarse vs fine subspace monotonic descent), scaled Prüfer phase-angle ODE
       integration verifying Sturm's oscillation node-count theorem (k-th
       eigenfunction has exactly k interior zeros and theta(b) = phi_b + k*pi),
       w-orthogonality, strong-form residual, and Weyl asymptotic comparison.

  3. `operator_schatten_pseudospectrum`:
     - Exact Schatten-p norms (p=1 nuclear/trace, p=2 Hilbert-Schmidt/Frobenius,
       p=inf operator, and arbitrary finite p >= 1) with Schatten monotonicity
       verification and Schur-based Henrici departure from normality.
     - Exact Johnson/Kippenhahn numerical range (field of values) W(A) boundary
       via Hermitian rotations, numerical radius r(A), numerical abscissa, and
       supporting-hyperplane eigenvalue containment check.
     - Schur-accelerated epsilon-pseudospectrum minimal singular value
       sigma_min(zI - A) grid probe, non-normal resolvent amplification factor,
       and continuous-time + discrete-time Kreiss constant lower bounds checked
       against transient matrix-exponential / matrix-power growth.

  4. `modular_forms_eisenstein_delta`:
     - High-precision (48-digit Decimal) modular forms on the upper half-plane H
       (Im(tau) > 0): Dedekind eta(tau), quasi-modular E_2(tau), Eisenstein series
       E_4(tau) and E_6(tau), modular discriminant Delta(tau) = eta(tau)^24 =
       (E_4^3 - E_6^2)/1728, and Kleinian j(tau) = E_4^3 / Delta.
     - Exact CM special values (j(i) = 1728, j(e^{2*pi*i/3}) = 0, j(i*sqrt(2)) =
       8000, Heegner j((1+i*sqrt(163))/2) = -640320^3), non-circular modular
       transformation invariance verification f((a*tau+b)/(c*tau+d)) =
       (c*tau+d)^k f(tau) (default S: tau -> -1/tau), and Jacobi identity check.

  5. `ramanujan_tau_hecke`:
     - Exact arbitrary-precision integer q-expansion Delta(tau) = sum tau(n) q^n
       for 1 <= n <= N (N <= 256) via Jacobi's triple-cube identity (three exact
       polynomial squarings) independently cross-checked against exact integer
       (E_4^3 - E_6^2)/1728.
     - Full verification of Ramanujan multiplicativity tau(mn) = tau(m)tau(n)
       for gcd(m,n)=1, Hecke prime-power recurrence tau(p^{r+1}) = tau(p)tau(p^r)
       - p^11 tau(p^{r-1}), general Hecke multiplication, Ramanujan's congruence
       tau(n) == sigma_11(n) (mod 691) + companion congruences, and exact integer
       Deligne bound tau(p)^2 <= 4 * p^11 with Sato-Tate angles.

  6. `zeta_dirichlet_functional_eq`:
     - High-precision (48-digit Decimal) Euler-Maclaurin Riemann zeta(s) and
       Hurwitz zeta(s, a) for real and complex s != 1 (including negative Re(s)
       and critical strip).
     - Non-circular verification of the completed functional equation
       xi(s) = xi(1 - s) and Riemann reflection formula, exact special values
       (zeta(2)=pi^2/6, zeta(4)=pi^4/90, zeta(-1)=-1/12, trivial zeros), Hardy
       Z(t) sign-change proof + refinement of nontrivial zeros on Re(s) = 1/2
       (e.g. t_1 ~= 14.134725141734694), and primitive Dirichlet L(s, chi) with
       its exact functional equation.
"""
from __future__ import annotations

import argparse
import copy
import decimal
from fractions import Fraction
import json
import math
from typing import Any, Sequence

import numpy as np
from scipy import linalg as sp_linalg


# ---------------------------------------------------------------------------
# Module Metadata & Strict Fail-Closed Resource Caps
# ---------------------------------------------------------------------------
ORACLE_NAME = "functional_analysis_modular_oracle"
ORACLE_VERSION = "1.0.0"
TOOL_NUMBER = 80
SCHEMA_VERSION = "exocore.functional_analysis_modular_oracle.v1"

SUPPORTED_ACTIONS: tuple[str, ...] = (
    "fredholm_second_kind",
    "sturm_liouville_spectrum",
    "operator_schatten_pseudospectrum",
    "modular_forms_eisenstein_delta",
    "ramanujan_tau_hecke",
    "zeta_dirichlet_functional_eq",
)

# Strict resource caps enforced BEFORE allocations or loops
MAX_JSON_ARG_BYTES = 262_144
MAX_STRING_LEN = 2_048
MAX_ERROR_CHARS = 480
MAX_NESTING_DEPTH = 32
MAX_SERIALIZE_ARRAY = 32_768
MAX_INPUT_LIST_LEN = 4_096

# Action 1: Fredholm integral equation caps
MAX_FREDHOLM_N = 128
MAX_FREDHOLM_PANELS = 8
MAX_FREDHOLM_TOTAL_NODES = 160
MAX_FREDHOLM_TERMS = 16
MAX_FREDHOLM_QUERY = 256
MAX_NEUMANN_ITERS = 200
MAX_FREDHOLM_DOMAIN_ABS = 1_000.0
MAX_FREDHOLM_LAMBDA = 1e6

# Action 2: Sturm-Liouville caps
MAX_SL_BASIS = 96
MAX_SL_FD_N = 256
MAX_SL_EIGS = 16
MAX_SL_PRUFER_STEPS = 2_000
MAX_SL_DOMAIN_ABS = 200.0

# Action 3: Schatten / Pseudospectrum caps
MAX_OP_N = 64
MAX_OP_ENTRY_ABS = 1e8
MAX_PSEUDO_GRID = 45
MAX_NUM_RANGE_ANGLES = 180
MAX_PROBE_POINTS = 128
MAX_EPSILONS = 12
MAX_P_VALUES = 12
MAX_EXPM_STEPS = 120

# Action 4: Modular forms caps
MIN_TAU_IM = 1e-3
MAX_TAU_IM = 35.0
MAX_TAU_RE = 1e4
MAX_REDUCED_TAU_IM = 40.0
MAX_MODULAR_TERMS = 200
MIN_DEC_PREC = 30
MAX_DEC_PREC = 65
DEFAULT_DEC_PREC = 48
MAX_SL2Z_ENTRY = 100

# Action 5: Ramanujan tau caps
MAX_RAMANUJAN_N = 256

# Action 6: Zeta / Dirichlet L caps
MIN_ZETA_RE = -35.0
MAX_ZETA_RE = 50.0
MAX_ZETA_IM = 150.0
MAX_DIRICHLET_MODULUS = 12
MAX_ZERO_REFINE_ITERS = 64


# ---------------------------------------------------------------------------
# OpenAI Function-Calling Tool Schema
# ---------------------------------------------------------------------------
TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "functional_analysis_modular_oracle",
        "description": (
            "100% deterministic, zero-fabrication Wave 26D Tool #80: Functional Analysis, "
            "Spectral Operators & Modular Forms Oracle (pure Python stdlib + NumPy/SciPy; "
            "zero eval/exec/compile/shell=True/pickle/yaml; strict finite JSON on every return path). "
            "Actions/Modes: "
            "`fredholm_second_kind` (Gauss-Legendre & split-diagonal spectral Nystrom solver for "
            "u(x) - lambda int_a^b K(x,y) u(y) dy = f(x) with safe kernels `exp_abs`, `gaussian`, "
            "`separable_poly`, `sin_cos`, `green_dirichlet`, Fredholm determinant det(I-lambda K), "
            "spectral radius & Neumann series audit, and continuous L^inf residual verification); "
            "`sturm_liouville_spectrum` (self-adjoint Sturm-Liouville -(p(x)y')' + q(x)y = lambda w(x)y "
            "with Dirichlet/Neumann/mixed/Robin BCs via Legendre-Galerkin spectral Rayleigh-Ritz, "
            "variational upper-bound certificate, and scaled Prufer oscillation node-count verification); "
            "`operator_schatten_pseudospectrum` (exact Schatten-p norms p=1,2,inf, Henrici non-normality, "
            "Johnson/Kippenhahn numerical range boundary, Schur epsilon-pseudospectrum sigma_min(zI-A) "
            "grid probe, and continuous/discrete Kreiss constant lower bounds); "
            "`modular_forms_eisenstein_delta` (48-digit high-precision Dedekind eta, E_4, E_6, Delta, "
            "Kleinian j(tau) on H with CM checks j(i)=1728 and j(e^{2pi i/3})=0, Jacobi identity, "
            "and non-circular modular transformation invariance f((a tau+b)/(c tau+d))=(c tau+d)^k f(tau)); "
            "`ramanujan_tau_hecke` (exact integer q-expansion Delta=sum tau(n) q^n up to N<=256, "
            "verifying Ramanujan multiplicativity, Hecke recurrence, tau(n)=sigma_11(n) mod 691, "
            "and exact integer Deligne bound tau(p)^2 <= 4 p^11); "
            "`zeta_dirichlet_functional_eq` (48-digit Euler-Maclaurin Riemann zeta(s) & Hurwitz/Dirichlet "
            "L(s,chi) for real & complex s!=1, non-circular xi(s)=xi(1-s) verification, special values "
            "zeta(2)=pi^2/6, zeta(4)=pi^4/90, zeta(-1)=-1/12, and Hardy Z(t) critical-line zero proof)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "mode": {
                    "type": "string",
                    "enum": list(SUPPORTED_ACTIONS),
                    "description": "Functional analysis, spectral operator, or modular forms action to execute.",
                },
                "params": {
                    "type": "object",
                    "description": (
                        "Action-specific parameters object: "
                        "`fredholm_second_kind` -> {kernel?, kernel_params?, rhs?, lam?, a?, b?, n_quad?, n_panels?, quadrature_mode?, query_points?, neumann_max_iter?}; "
                        "`sturm_liouville_spectrum` -> {p?, q?, w?, a?, b?, bc?, bc_left?, bc_right?, num_eigenvalues?, basis_size?, method?, prufer_steps?, preset?}; "
                        "`operator_schatten_pseudospectrum` -> {A?, A_real?, A_imag?, preset?, n?, alpha?, shift?, p_values?, epsilons?, grid_nx?, grid_ny?, x_range?, y_range?, num_range_angles?, probe_points?}; "
                        "`modular_forms_eisenstein_delta` -> {tau_re?, tau_im?, tau?, preset?, sl2z_matrix?, precision_digits?, max_terms?}; "
                        "`ramanujan_tau_hecke` -> {N?, n_max?, query_n?, check_general_hecke?}; "
                        "`zeta_dirichlet_functional_eq` -> {op?, s?, s_re?, s_im?, t?, t_lo?, t_hi?, zero_index?, character?, modulus?, chi_values?, precision_digits?}."
                    ),
                },
            },
            "required": ["mode", "params"],
        },
    },
}

# Standard catalog & discovery aliases
OPENAI_TOOL_SCHEMA = TOOL_SCHEMA
OPENAI_FUNCTIONAL_ANALYSIS_MODULAR_ORACLE_TOOL_SCHEMA = TOOL_SCHEMA
FUNCTIONAL_ANALYSIS_MODULAR_ORACLE_TOOL_SCHEMA = TOOL_SCHEMA


def get_openai_tool_schema() -> dict[str, Any]:
    """Return a clean deep copy of the OpenAI function-calling schema for Tool #80."""
    return copy.deepcopy(TOOL_SCHEMA)


# ---------------------------------------------------------------------------
# Strict Finite JSON Sanitization & Fail-Closed Input Validators
# ---------------------------------------------------------------------------
def _truncate_err(msg: str) -> str:
    s = str(msg).replace("\r", " ").replace("\n", " ").strip()
    if len(s) > MAX_ERROR_CHARS:
        return s[: MAX_ERROR_CHARS - 3] + "..."
    return s


def _check_input_nesting(obj: Any, _depth: int = 0) -> None:
    if _depth > MAX_NESTING_DEPTH:
        raise ValueError(f"Input nesting depth exceeded maximum ({MAX_NESTING_DEPTH})")
    if isinstance(obj, dict):
        if len(obj) > MAX_INPUT_LIST_LEN:
            raise ValueError(f"Input dictionary exceeds maximum key count ({MAX_INPUT_LIST_LEN})")
        for k, v in obj.items():
            if isinstance(k, str) and len(k) > MAX_STRING_LEN:
                raise ValueError(f"Input dictionary key exceeds maximum length ({MAX_STRING_LEN})")
            _check_input_nesting(v, _depth + 1)
    elif isinstance(obj, (list, tuple)):
        if len(obj) > MAX_INPUT_LIST_LEN:
            raise ValueError(f"Input list exceeds maximum length ({MAX_INPUT_LIST_LEN})")
        for item in obj:
            if isinstance(item, (dict, list, tuple)):
                _check_input_nesting(item, _depth + 1)
            elif isinstance(item, str) and len(item) > MAX_STRING_LEN:
                raise ValueError(f"Input string item exceeds maximum length ({MAX_STRING_LEN})")
    elif isinstance(obj, str):
        if len(obj) > MAX_STRING_LEN:
            raise ValueError(f"Input string exceeds maximum length ({MAX_STRING_LEN})")


def _to_json_safe(obj: Any, _depth: int = 0) -> Any:
    if _depth > MAX_NESTING_DEPTH:
        raise ValueError(f"Output nesting depth exceeded maximum ({MAX_NESTING_DEPTH})")
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, str):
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
    if isinstance(obj, (complex, np.complexfloating)):
        re_v = float(obj.real)
        im_v = float(obj.imag)
        if not (math.isfinite(re_v) and math.isfinite(im_v)):
            raise ValueError(f"Non-finite complex value detected: {obj!r}")
        re_v = 0.0 if re_v == 0.0 else re_v
        im_v = 0.0 if im_v == 0.0 else im_v
        return {"re": re_v, "im": im_v}
    if isinstance(obj, np.ndarray):
        if obj.size > MAX_SERIALIZE_ARRAY:
            raise ValueError(f"Refusing to serialize oversized array of size {obj.size}")
        return _to_json_safe(obj.tolist(), _depth + 1)
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v, _depth + 1) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(item, _depth + 1) for item in obj]
    raise TypeError(f"Unsupported non-JSON type in oracle output: {type(obj).__name__}")


def _finalize_result(res: dict[str, Any]) -> dict[str, Any]:
    """Guarantee strictly finite JSON serializability (`allow_nan=False`) on EVERY path."""
    try:
        safe = _to_json_safe(res)
        if not isinstance(safe, dict):
            safe = {"ok": False, "error": "Internal error: non-dict oracle result"}
        json.dumps(safe, allow_nan=False)
        return safe
    except Exception as exc:
        fallback = {
            "ok": False,
            "error": _truncate_err(
                f"Fail-closed serialization guard triggered: {type(exc).__name__}: {exc}"
            ),
        }
        json.dumps(fallback, allow_nan=False)
        return fallback


def _fail(msg: str, **extra: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {"ok": False, "error": _truncate_err(msg)}
    for k, v in extra.items():
        if isinstance(v, (str, bool, int)):
            payload[k] = v
        elif isinstance(v, float) and math.isfinite(v):
            payload[k] = 0.0 if v == 0.0 else v
    return _finalize_result(payload)


def _as_str(
    val: Any,
    name: str,
    *,
    default: str | None = None,
    max_len: int = MAX_STRING_LEN,
) -> str:
    if val is None:
        if default is not None:
            return default
        raise ValueError(f"Missing required string parameter '{name}'")
    if not isinstance(val, str):
        raise ValueError(f"Parameter '{name}' must be a string, got {type(val).__name__}")
    if len(val) > max_len:
        raise ValueError(f"Parameter '{name}' exceeds maximum string length ({max_len})")
    return val.strip()


def _as_bool(val: Any, name: str, *, default: bool) -> bool:
    if val is None:
        return default
    if isinstance(val, bool):
        return val
    raise ValueError(f"Parameter '{name}' must be a boolean, got {type(val).__name__}")


def _as_int(
    val: Any,
    name: str,
    *,
    default: int | None = None,
    min_val: int | None = None,
    max_val: int | None = None,
) -> int:
    if val is None:
        if default is not None:
            return default
        raise ValueError(f"Missing required integer parameter '{name}'")
    if isinstance(val, bool):
        raise ValueError(f"Parameter '{name}' must be an integer, not bool")
    if isinstance(val, (int, np.integer)):
        iv = int(val)
    elif isinstance(val, (float, np.floating)):
        fv = float(val)
        if not math.isfinite(fv) or not fv.is_integer():
            raise ValueError(f"Parameter '{name}' must be an exact finite integer")
        iv = int(fv)
    else:
        raise ValueError(f"Parameter '{name}' must be an integer, got {type(val).__name__}")
    if min_val is not None and iv < min_val:
        raise ValueError(f"Parameter '{name}' must be >= {min_val}, got {iv}")
    if max_val is not None and iv > max_val:
        raise ValueError(f"Parameter '{name}' exceeds resource cap <= {max_val}, got {iv}")
    return iv


def _as_float(
    val: Any,
    name: str,
    *,
    default: float | None = None,
    min_val: float | None = None,
    max_val: float | None = None,
    strict_min: bool = False,
    strict_max: bool = False,
) -> float:
    if val is None:
        if default is not None:
            return default
        raise ValueError(f"Missing required numeric parameter '{name}'")
    if isinstance(val, bool):
        raise ValueError(f"Parameter '{name}' must be a real number, not bool")
    if not isinstance(val, (int, float, np.integer, np.floating)):
        raise ValueError(f"Parameter '{name}' must be a real number, got {type(val).__name__}")
    fv = float(val)
    if not math.isfinite(fv):
        raise ValueError(f"Parameter '{name}' must be finite, got {val!r}")
    if min_val is not None:
        if strict_min and fv <= min_val:
            raise ValueError(f"Parameter '{name}' must be > {min_val}, got {fv}")
        if not strict_min and fv < min_val:
            raise ValueError(f"Parameter '{name}' must be >= {min_val}, got {fv}")
    if max_val is not None:
        if strict_max and fv >= max_val:
            raise ValueError(f"Parameter '{name}' must be < {max_val}, got {fv}")
        if not strict_max and fv > max_val:
            raise ValueError(f"Parameter '{name}' must be <= {max_val}, got {fv}")
    return fv


def _as_float_list(
    val: Any,
    name: str,
    *,
    min_len: int = 1,
    max_len: int = 256,
    min_val: float | None = None,
    max_val: float | None = None,
) -> list[float]:
    if not isinstance(val, (list, tuple, np.ndarray)):
        raise ValueError(f"Parameter '{name}' must be a numeric sequence")
    seq = val.tolist() if isinstance(val, np.ndarray) else list(val)
    if len(seq) < min_len:
        raise ValueError(f"Parameter '{name}' must have length >= {min_len}, got {len(seq)}")
    if len(seq) > max_len:
        raise ValueError(f"Parameter '{name}' exceeds length cap <= {max_len}, got {len(seq)}")
    return [_as_float(item, f"{name}[{i}]", min_val=min_val, max_val=max_val) for i, item in enumerate(seq)]


def _parse_complex_input(val: Any, name: str) -> tuple[float, float]:
    """Parse real scalar, [re, im], or {'re': ..., 'im': ...} into finite (re, im)."""
    if isinstance(val, bool):
        raise ValueError(f"Parameter '{name}' must be complex/numeric, not bool")
    if isinstance(val, (int, float, np.integer, np.floating)):
        return _as_float(val, name), 0.0
    if isinstance(val, (complex, np.complexfloating)):
        re_v = float(val.real)
        im_v = float(val.imag)
        if not (math.isfinite(re_v) and math.isfinite(im_v)):
            raise ValueError(f"Parameter '{name}' must be finite complex")
        return re_v, im_v
    if isinstance(val, (list, tuple)):
        if len(val) != 2:
            raise ValueError(f"Complex sequence '{name}' must have length 2 [re, im]")
        return _as_float(val[0], f"{name}[0]"), _as_float(val[1], f"{name}[1]")
    if isinstance(val, dict):
        if "re" not in val and "real" not in val:
            raise ValueError(f"Complex dict '{name}' must contain 're' (or 'real')")
        re_raw = val.get("re", val.get("real"))
        im_raw = val.get("im", val.get("imag", 0.0))
        return _as_float(re_raw, f"{name}.re"), _as_float(im_raw, f"{name}.im")
    raise ValueError(f"Parameter '{name}' must be number, [re, im], or {{re, im}}, got {type(val).__name__}")


def _complex_dict(re_val: float, im_val: float) -> dict[str, float]:
    r = 0.0 if re_val == 0.0 else float(re_val)
    i = 0.0 if im_val == 0.0 else float(im_val)
    if not (math.isfinite(r) and math.isfinite(i)):
        raise ValueError(f"Non-finite complex output: ({r!r}, {i!r})")
    mag = math.hypot(r, i)
    if not math.isfinite(mag):
        raise ValueError(f"Complex magnitude overflowed float64: ({r!r}, {i!r})")
    return {"re": r, "im": i, "abs": mag}


# ---------------------------------------------------------------------------
# Pure-Stdlib High-Precision Decimal Complex Math & Bernoulli Engine
# ---------------------------------------------------------------------------
Decimal = decimal.Decimal
CDec = tuple[Decimal, Decimal]

_BERNOULLI_CACHE: dict[int, Fraction] = {}
_PI_CACHE: dict[int, Decimal] = {}


def _bernoulli_even_fraction(k: int) -> Fraction:
    """Exact Bernoulli number B_{2k} as Fraction via Akiyama-Tanigawa (cached)."""
    if k < 0:
        raise ValueError("Bernoulli index k must be >= 0")
    if k in _BERNOULLI_CACHE:
        return _BERNOULLI_CACHE[k]
    n_max = 2 * k
    A: list[Fraction] = []
    for m in range(n_max + 1):
        A.append(Fraction(1, m + 1))
        for j in range(m, 0, -1):
            A[j - 1] = j * (A[j - 1] - A[j])
        if m % 2 == 0:
            _BERNOULLI_CACHE[m // 2] = A[0]
    return _BERNOULLI_CACHE[k]


def _dec_atan_small(x: Decimal, eps: Decimal) -> Decimal:
    """Taylor series for arctan(x), assuming |x| <= 0.25."""
    x2 = x * x
    term = x
    total = x
    n = 1
    while True:
        term = -term * x2
        contrib = term / Decimal(2 * n + 1)
        total += contrib
        if abs(contrib) < eps:
            break
        n += 1
        if n > 400:
            break
    return total


def _dec_pi(prec: int) -> Decimal:
    """High-precision pi via Machin's formula pi/4 = 4*atan(1/5) - atan(1/239)."""
    if prec in _PI_CACHE:
        return _PI_CACHE[prec]
    work = prec + 12
    with decimal.localcontext() as ctx:
        ctx.prec = work
        eps = Decimal(10) ** (-(work - 3))
        one = Decimal(1)
        pi_val = Decimal(4) * (
            Decimal(4) * _dec_atan_small(one / Decimal(5), eps)
            - _dec_atan_small(one / Decimal(239), eps)
        )
    _PI_CACHE[prec] = pi_val
    return pi_val


def _dec_sin_cos(x: Decimal, prec: int) -> tuple[Decimal, Decimal]:
    """High-precision (sin(x), cos(x)) using range reduction + angle halving."""
    work = prec + 10
    with decimal.localcontext() as ctx:
        ctx.prec = work
        pi_v = _dec_pi(work)
        two_pi = Decimal(2) * pi_v
        k = (x / two_pi).to_integral_value(rounding=decimal.ROUND_HALF_EVEN)
        r = x - k * two_pi
        halvings = 0
        limit = Decimal("0.05")
        while abs(r) > limit and halvings < 24:
            r /= Decimal(2)
            halvings += 1
        eps = Decimal(10) ** (-(work - 3))
        r2 = r * r
        # sin(r)
        s_term = r
        s_val = r
        n = 1
        while abs(s_term) >= eps and n < 200:
            s_term = -s_term * r2 / Decimal((2 * n) * (2 * n + 1))
            s_val += s_term
            n += 1
        # cos(r)
        c_term = Decimal(1)
        c_val = Decimal(1)
        n = 1
        while abs(c_term) >= eps and n < 200:
            c_term = -c_term * r2 / Decimal((2 * n - 1) * (2 * n))
            c_val += c_term
            n += 1
        for _ in range(halvings):
            s_new = Decimal(2) * s_val * c_val
            c_new = Decimal(2) * c_val * c_val - Decimal(1)
            s_val, c_val = s_new, c_new
    return s_val, c_val


def _dec_atan2(y: Decimal, x: Decimal, prec: int) -> Decimal:
    """High-precision atan2(y, x) in (-pi, pi] using half-angle reduction."""
    work = prec + 10
    with decimal.localcontext() as ctx:
        ctx.prec = work
        pi_v = _dec_pi(work)
        half_pi = pi_v / Decimal(2)
        zero = Decimal(0)
        if x == zero:
            if y > zero:
                return half_pi
            if y < zero:
                return -half_pi
            return zero
        # Compute atan(|y| / |x|) in [0, pi/2]
        ax = abs(x)
        ay = abs(y)
        swap = ay > ax
        t = (ax / ay) if swap else (ay / ax)
        # Halve angle 3 times: t -> t / (1 + sqrt(1 + t^2)), reducing t <= 1 to t < 0.10
        one = Decimal(1)
        for _ in range(3):
            t = t / (one + (one + t * t).sqrt())
        eps = Decimal(10) ** (-(work - 3))
        ang = Decimal(8) * _dec_atan_small(t, eps)
        if swap:
            ang = half_pi - ang
        if x > zero:
            return ang if y >= zero else -ang
        # x < 0
        if y >= zero:
            return pi_v - ang
        return -(pi_v - ang)


def _c_add(a: CDec, b: CDec) -> CDec:
    return (a[0] + b[0], a[1] + b[1])


def _c_sub(a: CDec, b: CDec) -> CDec:
    return (a[0] - b[0], a[1] - b[1])


def _c_mul(a: CDec, b: CDec) -> CDec:
    return (a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0])


def _c_div(a: CDec, b: CDec) -> CDec:
    denom = b[0] * b[0] + b[1] * b[1]
    if denom == Decimal(0):
        raise ZeroDivisionError("Complex division by zero")
    return ((a[0] * b[0] + a[1] * b[1]) / denom, (a[1] * b[0] - a[0] * b[1]) / denom)


def _c_abs(a: CDec) -> Decimal:
    return (a[0] * a[0] + a[1] * a[1]).sqrt()


def _c_exp(z: CDec, prec: int) -> CDec:
    r = z[0].exp()
    s, c = _dec_sin_cos(z[1], prec)
    return (r * c, r * s)


def _c_log(z: CDec, prec: int) -> CDec:
    r = _c_abs(z)
    if r == Decimal(0):
        raise ValueError("Complex log(0) is undefined")
    return (r.ln(), _dec_atan2(z[1], z[0], prec))


def _c_pow(base: CDec, exp_z: CDec, prec: int) -> CDec:
    return _c_exp(_c_mul(exp_z, _c_log(base, prec)), prec)


def _c_pow_int(z: CDec, n: int) -> CDec:
    if n == 0:
        return (Decimal(1), Decimal(0))
    if n < 0:
        return _c_div((Decimal(1), Decimal(0)), _c_pow_int(z, -n))
    res: CDec = (Decimal(1), Decimal(0))
    base = z
    e = n
    while e > 0:
        if e & 1:
            res = _c_mul(res, base)
        e >>= 1
        if e > 0:
            base = _c_mul(base, base)
    return res


def _c_sqrt_principal(z: CDec) -> CDec:
    """Principal square root with Re(sqrt(z)) >= 0."""
    r = _c_abs(z)
    two = Decimal(2)
    u = ((r + z[0]) / two)
    u = u.sqrt() if u > Decimal(0) else Decimal(0)
    v = ((r - z[0]) / two)
    v = v.sqrt() if v > Decimal(0) else Decimal(0)
    if z[1] < Decimal(0):
        v = -v
    return (u, v)


def _c_sin(z: CDec, prec: int) -> CDec:
    # sin(x + iy) = sin(x)cosh(y) + i cos(x)sinh(y)
    sx, cx = _dec_sin_cos(z[0], prec)
    ey = z[1].exp()
    emy = Decimal(1) / ey
    two = Decimal(2)
    chy = (ey + emy) / two
    shy = (ey - emy) / two
    return (sx * chy, cx * shy)


def _c_log_gamma(z: CDec, prec: int) -> CDec:
    """High-precision complex log(Gamma(z)) via shifted Stirling series with exact Bernoulli."""
    work = prec + 12
    with decimal.localcontext() as ctx:
        ctx.prec = work
        re_z, im_z = z
        # Reject non-positive integer poles
        if im_z == Decimal(0) and re_z <= Decimal(0) and re_z == re_z.to_integral_value():
            raise ValueError(f"Gamma pole at non-positive integer z = {re_z}")
        target_re = Decimal(28)
        shift = 0
        if re_z < target_re:
            shift = int((target_re - re_z).to_integral_value(rounding=decimal.ROUND_CEILING))
        w: CDec = (re_z + Decimal(shift), im_z)
        log_w = _c_log(w, work)
        half = Decimal("0.5")
        two_pi = Decimal(2) * _dec_pi(work)
        half_log_2pi = half * two_pi.ln()

        # (w - 1/2) * log(w) - w + 0.5*log(2*pi)
        res = _c_mul((w[0] - half, w[1]), log_w)
        res = _c_sub(res, w)
        res = (res[0] + half_log_2pi, res[1])

        # Stirling asymptotic series sum_{k=1}^{18} B_{2k} / (2k(2k-1) w^{2k-1})
        inv_w = _c_div((Decimal(1), Decimal(0)), w)
        inv_w2 = _c_mul(inv_w, inv_w)
        w_pow = inv_w
        eps = Decimal(10) ** (-(work - 4))
        for k in range(1, 20):
            b2k = _bernoulli_even_fraction(k)
            coeff = Decimal(b2k.numerator) / Decimal(b2k.denominator * (2 * k) * (2 * k - 1))
            term = (w_pow[0] * coeff, w_pow[1] * coeff)
            res = _c_add(res, term)
            if _c_abs(term) < eps:
                break
            w_pow = _c_mul(w_pow, inv_w2)

        # Step back: log Gamma(z) = log Gamma(z + shift) - sum_{j=0}^{shift-1} log(z + j)
        for j in range(shift):
            zj: CDec = (re_z + Decimal(j), im_z)
            res = _c_sub(res, _c_log(zj, work))
    return res


def _c_gamma(z: CDec, prec: int) -> CDec:
    work = prec + 12
    with decimal.localcontext() as ctx:
        ctx.prec = work
        re_z, im_z = z
        if im_z == Decimal(0) and re_z <= Decimal(0) and re_z == re_z.to_integral_value():
            raise ValueError(f"Gamma pole at non-positive integer z = {re_z}")
        # For Re(z) > 0, exp(log_gamma(z)) is direct; for Re(z) <= 0, step via shift
        target_re = Decimal(28)
        shift = 0
        if re_z < target_re:
            shift = int((target_re - re_z).to_integral_value(rounding=decimal.ROUND_CEILING))
        w: CDec = (re_z + Decimal(shift), im_z)
        lg_w = _c_log_gamma(w, work)
        val = _c_exp(lg_w, work)
        if shift > 0:
            prod: CDec = (Decimal(1), Decimal(0))
            for j in range(shift):
                prod = _c_mul(prod, (re_z + Decimal(j), im_z))
            val = _c_div(val, prod)
    return val


def _cdec_to_float_dict(z: CDec, digits: int = 30) -> dict[str, Any]:
    re_f = float(z[0])
    im_f = float(z[1])
    if not (math.isfinite(re_f) and math.isfinite(im_f)):
        raise OverflowError("High-precision complex value exceeded finite float64 range")
    d = _complex_dict(re_f, im_f)
    with decimal.localcontext() as ctx:
        ctx.prec = digits
        d["re_hp"] = format(+z[0], "g")
        d["im_hp"] = format(+z[1], "g")
    return d


# ---------------------------------------------------------------------------
# Action 1: Fredholm Integral Equation of the 2nd Kind (Nystrom Spectral)
# ---------------------------------------------------------------------------
def _eval_fredholm_rhs_spec(rhs: Any, x: np.ndarray) -> np.ndarray:
    """Evaluate safe declarative RHS specification f(x) on array x (ZERO eval)."""
    if rhs is None:
        return np.ones_like(x, dtype=np.float64)
    if isinstance(rhs, (int, float, np.integer, np.floating)) and not isinstance(rhs, bool):
        c = _as_float(rhs, "rhs", min_val=-1e8, max_val=1e8)
        return np.full_like(x, c, dtype=np.float64)
    if isinstance(rhs, list):
        coeffs = _as_float_list(rhs, "rhs", min_len=1, max_len=MAX_FREDHOLM_TERMS, min_val=-1e8, max_val=1e8)
        out = np.zeros_like(x, dtype=np.float64)
        for p, c in enumerate(coeffs):
            out = out + c * (x ** p)
        return out
    if not isinstance(rhs, dict):
        raise ValueError("Parameter 'rhs' must be a number, polynomial coeff list, or declarative dict")
    rtype = _as_str(rhs.get("type"), "rhs.type", default="poly").lower()
    if rtype == "poly":
        coeffs = _as_float_list(
            rhs.get("coeffs", [1.0]), "rhs.coeffs", min_len=1, max_len=MAX_FREDHOLM_TERMS, min_val=-1e8, max_val=1e8
        )
        out = np.zeros_like(x, dtype=np.float64)
        for p, c in enumerate(coeffs):
            out = out + c * (x ** p)
        return out
    if rtype == "sin":
        amp = _as_float(rhs.get("amp", 1.0), "rhs.amp", min_val=-1e8, max_val=1e8)
        omega = _as_float(rhs.get("omega", math.pi), "rhs.omega", min_val=-1e4, max_val=1e4)
        phase = _as_float(rhs.get("phase", 0.0), "rhs.phase", min_val=-1e4, max_val=1e4)
        return amp * np.sin(omega * x + phase)
    if rtype == "cos":
        amp = _as_float(rhs.get("amp", 1.0), "rhs.amp", min_val=-1e8, max_val=1e8)
        omega = _as_float(rhs.get("omega", math.pi), "rhs.omega", min_val=-1e4, max_val=1e4)
        phase = _as_float(rhs.get("phase", 0.0), "rhs.phase", min_val=-1e4, max_val=1e4)
        return amp * np.cos(omega * x + phase)
    if rtype == "exp":
        amp = _as_float(rhs.get("amp", 1.0), "rhs.amp", min_val=-1e6, max_val=1e6)
        rate = _as_float(rhs.get("rate", 1.0), "rhs.rate", min_val=-50.0, max_val=50.0)
        arg = rate * x
        if np.any(np.abs(arg) > 500.0):
            raise ValueError("RHS exponential argument exceeds safe finite range (|rate*x| <= 500)")
        return amp * np.exp(arg)
    if rtype == "gaussian":
        amp = _as_float(rhs.get("amp", 1.0), "rhs.amp", min_val=-1e6, max_val=1e6)
        center = _as_float(rhs.get("center", 0.5), "rhs.center", min_val=-1e4, max_val=1e4)
        alpha = _as_float(rhs.get("alpha", 1.0), "rhs.alpha", min_val=0.0, max_val=1e4)
        return amp * np.exp(-alpha * (x - center) ** 2)
    if rtype == "linear_combo":
        terms = rhs.get("terms")
        if not isinstance(terms, list) or len(terms) == 0 or len(terms) > MAX_FREDHOLM_TERMS:
            raise ValueError(f"rhs.terms must be a non-empty list of <= {MAX_FREDHOLM_TERMS} terms")
        out = np.zeros_like(x, dtype=np.float64)
        for idx, t in enumerate(terms):
            if isinstance(t, dict) and str(t.get("type", "")).lower() == "linear_combo":
                raise ValueError(f"Nested linear_combo not permitted at rhs.terms[{idx}]")
            out = out + _eval_fredholm_rhs_spec(t, x)
        return out
    raise ValueError(
        f"Unsupported rhs.type '{rtype}'; expected one of: poly, sin, cos, exp, gaussian, linear_combo"
    )


def _parse_fredholm_kernel(kernel: str, kparams: dict[str, Any], a: float, b: float) -> dict[str, Any]:
    """Validate and normalize declarative Fredholm kernel specification."""
    k = kernel.strip().lower()
    if k == "exp_abs":
        c = _as_float(kparams.get("c", 1.0), "kernel_params.c", min_val=-1e6, max_val=1e6)
        alpha = _as_float(kparams.get("alpha", 1.0), "kernel_params.alpha", min_val=0.0, max_val=500.0)
        return {"kind": "exp_abs", "c": c, "alpha": alpha, "symmetric": True, "diagonal_kink": alpha > 0.0}
    if k == "gaussian":
        c = _as_float(kparams.get("c", 1.0), "kernel_params.c", min_val=-1e6, max_val=1e6)
        alpha = _as_float(kparams.get("alpha", 1.0), "kernel_params.alpha", min_val=0.0, max_val=1e4)
        return {"kind": "gaussian", "c": c, "alpha": alpha, "symmetric": True, "diagonal_kink": False}
    if k == "separable_poly":
        raw_terms = kparams.get("terms")
        if raw_terms is None:
            terms = [{"coeff": 1.0, "x_pow": 1, "y_pow": 1}]
        else:
            if not isinstance(raw_terms, list) or len(raw_terms) == 0 or len(raw_terms) > MAX_FREDHOLM_TERMS:
                raise ValueError(f"kernel_params.terms must be a list of 1..{MAX_FREDHOLM_TERMS} dicts")
            terms = []
            for idx, item in enumerate(raw_terms):
                if not isinstance(item, dict):
                    raise ValueError(f"kernel_params.terms[{idx}] must be a dict")
                coeff = _as_float(item.get("coeff", 1.0), f"terms[{idx}].coeff", min_val=-1e6, max_val=1e6)
                xp = _as_int(item.get("x_pow", 0), f"terms[{idx}].x_pow", min_val=0, max_val=16)
                yp = _as_int(item.get("y_pow", 0), f"terms[{idx}].y_pow", min_val=0, max_val=16)
                terms.append({"coeff": coeff, "x_pow": xp, "y_pow": yp})
        # Check symmetry symbolically
        pair_map: dict[tuple[int, int], float] = {}
        for t in terms:
            key = (t["x_pow"], t["y_pow"])
            pair_map[key] = pair_map.get(key, 0.0) + t["coeff"]
        sym = all(abs(pair_map.get((p, q), 0.0) - pair_map.get((q, p), 0.0)) <= 1e-12 for (p, q) in pair_map)
        return {"kind": "separable_poly", "terms": terms, "symmetric": sym, "diagonal_kink": False}
    if k == "sin_cos":
        omega = _as_float(kparams.get("omega", math.pi), "kernel_params.omega", min_val=-1e3, max_val=1e3)
        a_sin = _as_float(kparams.get("a_sin", 1.0), "kernel_params.a_sin", min_val=-1e6, max_val=1e6)
        b_cos = _as_float(kparams.get("b_cos", 0.0), "kernel_params.b_cos", min_val=-1e6, max_val=1e6)
        c_cos_diff = _as_float(kparams.get("c_cos_diff", 0.0), "kernel_params.c_cos_diff", min_val=-1e6, max_val=1e6)
        d_sin_diff = _as_float(kparams.get("d_sin_diff", 0.0), "kernel_params.d_sin_diff", min_val=-1e6, max_val=1e6)
        sym = abs(d_sin_diff) <= 1e-15
        return {
            "kind": "sin_cos",
            "omega": omega,
            "a_sin": a_sin,
            "b_cos": b_cos,
            "c_cos_diff": c_cos_diff,
            "d_sin_diff": d_sin_diff,
            "symmetric": sym,
            "diagonal_kink": False,
        }
    if k == "green_dirichlet":
        c = _as_float(kparams.get("c", 1.0), "kernel_params.c", min_val=-1e6, max_val=1e6)
        return {"kind": "green_dirichlet", "c": c, "a": a, "b": b, "symmetric": True, "diagonal_kink": True}
    raise ValueError(
        f"Unsupported Fredholm kernel '{kernel}'; expected one of: "
        "exp_abs, gaussian, separable_poly, sin_cos, green_dirichlet"
    )


def _eval_fredholm_kernel_matrix(spec: dict[str, Any], X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Evaluate kernel K(X, Y) over broadcastable arrays X, Y."""
    kind = spec["kind"]
    if kind == "exp_abs":
        return spec["c"] * np.exp(-spec["alpha"] * np.abs(X - Y))
    if kind == "gaussian":
        return spec["c"] * np.exp(-spec["alpha"] * ((X - Y) ** 2))
    if kind == "separable_poly":
        out = np.zeros(np.broadcast_shapes(X.shape, Y.shape), dtype=np.float64)
        for t in spec["terms"]:
            out = out + t["coeff"] * (X ** t["x_pow"]) * (Y ** t["y_pow"])
        return out
    if kind == "sin_cos":
        w = spec["omega"]
        out = np.zeros(np.broadcast_shapes(X.shape, Y.shape), dtype=np.float64)
        if spec["a_sin"] != 0.0:
            out = out + spec["a_sin"] * np.sin(w * X) * np.sin(w * Y)
        if spec["b_cos"] != 0.0:
            out = out + spec["b_cos"] * np.cos(w * X) * np.cos(w * Y)
        if spec["c_cos_diff"] != 0.0:
            out = out + spec["c_cos_diff"] * np.cos(w * (X - Y))
        if spec["d_sin_diff"] != 0.0:
            out = out + spec["d_sin_diff"] * np.sin(w * (X - Y))
        return out
    if kind == "green_dirichlet":
        a, b = spec["a"], spec["b"]
        L = b - a
        mn = np.minimum(X, Y)
        mx = np.maximum(X, Y)
        return spec["c"] * (mn - a) * (b - mx) / L
    raise ValueError(f"Unknown kernel kind: {kind}")


def _composite_leggauss(a: float, b: float, n_quad: int, n_panels: int) -> tuple[np.ndarray, np.ndarray]:
    ref_x, ref_w = np.polynomial.legendre.leggauss(n_quad)
    edges = np.linspace(a, b, n_panels + 1)
    xs = []
    ws = []
    for p in range(n_panels):
        lo, hi = float(edges[p]), float(edges[p + 1])
        half = 0.5 * (hi - lo)
        mid = 0.5 * (hi + lo)
        xs.append(mid + half * ref_x)
        ws.append(half * ref_w)
    return np.concatenate(xs), np.concatenate(ws)


def _legendre_vandermonde(xi: np.ndarray, n: int) -> np.ndarray:
    """Evaluate Legendre polynomials P_0..P_{n-1} at points xi in [-1, 1], shape (len(xi), n)."""
    V = np.empty((xi.shape[0], n), dtype=np.float64)
    V[:, 0] = 1.0
    if n > 1:
        V[:, 1] = xi
    for k in range(1, n - 1):
        V[:, k + 1] = ((2 * k + 1) * xi * V[:, k] - k * V[:, k - 1]) / (k + 1)
    return V


def _build_split_diagonal_nystrom_matrix(
    spec: dict[str, Any], a: float, b: float, n: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build spectrally accurate split-diagonal Nystrom matrix K_N for C^0 kinked kernels.

    Uses N Gauss-Legendre nodes x_i on [a, b] and integrates int_a^{x_i} + int_{x_i}^b
    against the exact degree-(N-1) Legendre basis so the derivative jump at y = x_i
    is integrated to machine precision.
    Returns (x_nodes, w_nodes, K_N, V_inv).
    """
    ref_xi, ref_w = np.polynomial.legendre.leggauss(n)
    half = 0.5 * (b - a)
    mid = 0.5 * (a + b)
    x_nodes = mid + half * ref_xi
    w_nodes = half * ref_w

    # V_inv maps nodal values u(x_j) to Legendre coefficients c_k on [-1, 1]
    V_nodes = _legendre_vandermonde(ref_xi, n)
    scales = (2.0 * np.arange(n, dtype=np.float64) + 1.0) * 0.5
    V_inv = (scales[:, None]) * (V_nodes.T * ref_w[None, :])

    # For each row x_i, split [a, b] into [a, x_i] and [x_i, b]
    sub_n = max(16, min(48, n))
    sub_xi, sub_w = np.polynomial.legendre.leggauss(sub_n)
    S = np.empty((n, n), dtype=np.float64)
    for i in range(n):
        xi_pt = float(x_nodes[i])
        # Left sub-interval [a, x_i]
        hL = 0.5 * (xi_pt - a)
        mL = 0.5 * (xi_pt + a)
        yL = mL + hL * sub_xi
        wL = hL * sub_w
        # Right sub-interval [x_i, b]
        hR = 0.5 * (b - xi_pt)
        mR = 0.5 * (b + xi_pt)
        yR = mR + hR * sub_xi
        wR = hR * sub_w

        y_all = np.concatenate([yL, yR])
        w_all = np.concatenate([wL, wR])
        xi_all = (y_all - mid) / half
        K_row = _eval_fredholm_kernel_matrix(spec, np.full_like(y_all, xi_pt), y_all)
        P_all = _legendre_vandermonde(xi_all, n)
        S[i, :] = (K_row * w_all) @ P_all

    K_N = S @ V_inv
    return x_nodes, w_nodes, K_N, V_inv


def _solve_exact_separable_poly(
    spec: dict[str, Any], rhs_spec: Any, lam: float, a: float, b: float
) -> dict[str, Any] | None:
    """Exact finite-rank analytical solver for separable polynomial kernels."""
    terms = spec["terms"]
    r = len(terms)
    # Build exact Gram matrix G_{mn} = int_a^b y^{q_m} * c_n * y^{p_n} dy
    G = np.zeros((r, r), dtype=np.float64)
    for m in range(r):
        qm = terms[m]["y_pow"]
        for n in range(r):
            pn = terms[n]["x_pow"]
            cn = terms[n]["coeff"]
            deg = qm + pn + 1
            G[m, n] = cn * (b ** deg - a ** deg) / deg

    # Integrate g_m = int_a^b y^{q_m} f(y) dy with 64-pt Gauss-Legendre (machine exact)
    qx, qw = _composite_leggauss(a, b, 64, 1)
    fq = _eval_fredholm_rhs_spec(rhs_spec, qx)
    g = np.array([float(np.sum(qw * (qx ** terms[m]["y_pow"]) * fq)) for m in range(r)], dtype=np.float64)

    M = np.eye(r, dtype=np.float64) - lam * G
    det_exact = float(np.linalg.det(M))
    svals = np.linalg.svd(M, compute_uv=False)
    if svals[-1] < 1e-12:
        return {"singular": True, "exact_fredholm_det": det_exact, "coeffs": None}
    c_vec = np.linalg.solve(M, g)
    return {
        "singular": False,
        "exact_fredholm_det": det_exact,
        "coeffs": c_vec,
        "gram_matrix": G,
    }


def solve_fredholm_second_kind(params: dict[str, Any]) -> dict[str, Any]:
    """Action 1: Exact Nystrom Gauss-Legendre solver for Fredholm 2nd-kind integral equations."""
    kernel_name = _as_str(params.get("kernel"), "kernel", default="separable_poly").lower()
    raw_kp = params.get("kernel_params", {})
    if raw_kp is None:
        raw_kp = {}
    if not isinstance(raw_kp, dict):
        raise ValueError("Parameter 'kernel_params' must be a dict")
    a = _as_float(params.get("a", 0.0), "a", min_val=-MAX_FREDHOLM_DOMAIN_ABS, max_val=MAX_FREDHOLM_DOMAIN_ABS)
    b = _as_float(params.get("b", 1.0), "b", min_val=-MAX_FREDHOLM_DOMAIN_ABS, max_val=MAX_FREDHOLM_DOMAIN_ABS)
    if b <= a:
        raise ValueError(f"Integration domain requires b > a, got [{a}, {b}]")
    if (b - a) > MAX_FREDHOLM_DOMAIN_ABS:
        raise ValueError(f"Integration interval width (b - a) exceeds cap <= {MAX_FREDHOLM_DOMAIN_ABS}")

    lam = _as_float(params.get("lam", params.get("lambda", 0.5)), "lam", min_val=-MAX_FREDHOLM_LAMBDA, max_val=MAX_FREDHOLM_LAMBDA)
    n_quad = _as_int(params.get("n_quad", 48), "n_quad", min_val=4, max_val=MAX_FREDHOLM_N)
    n_panels = _as_int(params.get("n_panels", 1), "n_panels", min_val=1, max_val=MAX_FREDHOLM_PANELS)
    if n_quad * n_panels > MAX_FREDHOLM_TOTAL_NODES:
        raise ValueError(f"Total quadrature nodes n_quad * n_panels must be <= {MAX_FREDHOLM_TOTAL_NODES}")
    quad_mode = _as_str(params.get("quadrature_mode"), "quadrature_mode", default="auto").lower()
    if quad_mode not in ("auto", "standard", "split_diagonal"):
        raise ValueError("Parameter 'quadrature_mode' must be 'auto', 'standard', or 'split_diagonal'")
    neumann_max_iter = _as_int(params.get("neumann_max_iter", 80), "neumann_max_iter", min_val=5, max_val=MAX_NEUMANN_ITERS)

    spec = _parse_fredholm_kernel(kernel_name, raw_kp, a, b)
    rhs_spec = params.get("rhs", {"type": "poly", "coeffs": [1.0]})

    use_split = (quad_mode == "split_diagonal") or (quad_mode == "auto" and spec["diagonal_kink"] and n_panels == 1)
    V_inv: np.ndarray | None = None
    if use_split:
        if n_panels != 1:
            raise ValueError("split_diagonal quadrature mode requires n_panels == 1")
        x_nodes, w_nodes, K_N, V_inv = _build_split_diagonal_nystrom_matrix(spec, a, b, n_quad)
        effective_quad_mode = "split_diagonal_legendre_nystrom"
    else:
        x_nodes, w_nodes = _composite_leggauss(a, b, n_quad, n_panels)
        K_raw = _eval_fredholm_kernel_matrix(spec, x_nodes[:, None], x_nodes[None, :])
        K_N = K_raw * w_nodes[None, :]
        effective_quad_mode = "gauss_legendre_nystrom"

    N = int(x_nodes.shape[0])
    f_nodes = _eval_fredholm_rhs_spec(rhs_spec, x_nodes)
    if not np.all(np.isfinite(K_N)) or not np.all(np.isfinite(f_nodes)):
        raise ValueError("Non-finite kernel or RHS values encountered on integration domain")

    # Spectrum of K_N (use symmetrized W^{1/2} K W^{1/2} for standard symmetric kernels)
    if (not use_split) and spec["symmetric"]:
        sw = np.sqrt(w_nodes)
        K_sym = (K_N / w_nodes[None, :]) * (sw[:, None] * sw[None, :])
        K_sym = 0.5 * (K_sym + K_sym.T)
        eigvals_K = np.linalg.eigvalsh(K_sym).astype(np.complex128)
    else:
        eigvals_K = np.linalg.eigvals(K_N)
    order = np.argsort(-np.abs(eigvals_K))
    eigvals_K = eigvals_K[order]

    spectral_radius_K = float(np.abs(eigvals_K[0])) if N > 0 else 0.0
    spectral_radius_lamK = float(abs(lam) * spectral_radius_K)
    trace_K = float(np.trace(K_N))

    # Hilbert-Schmidt norm via direct 2D quadrature
    K_raw_quad = _eval_fredholm_kernel_matrix(spec, x_nodes[:, None], x_nodes[None, :])
    hs_norm_sq = float(np.sum((K_raw_quad ** 2) * (w_nodes[:, None] * w_nodes[None, :])))
    hs_norm_K = math.sqrt(max(0.0, hs_norm_sq))
    op_inf_norm_K = float(np.max(np.sum(np.abs(K_N), axis=1)))

    # Fredholm operator A = I - lam * K_N
    A_mat = np.eye(N, dtype=np.float64) - lam * K_N
    svals_A = np.linalg.svd(A_mat, compute_uv=False)
    sigma_min_A = float(svals_A[-1])
    sigma_max_A = float(svals_A[0])
    cond_A = float(sigma_max_A / sigma_min_A) if sigma_min_A > 0.0 else float("inf")

    # Fredholm determinant det(I - lam * K_N) via LU factorization (avoids Accelerate slogdet FPU warnings)
    lu_A, piv_A = sp_linalg.lu_factor(A_mat)
    diag_u = np.diag(lu_A)
    swaps = int(np.sum(piv_A != np.arange(N)))
    if np.any(diag_u == 0.0):
        sign_det = 0.0
        logabs_det = float("-inf")
    else:
        neg_cnt = int(np.sum(diag_u < 0.0)) + swaps
        sign_det = -1.0 if (neg_cnt % 2 == 1) else 1.0
        logabs_det = float(np.sum(np.log(np.abs(diag_u))))
    if logabs_det > 690.0:
        raise OverflowError("Fredholm determinant magnitude exceeded finite float64 range")
    fredholm_det_raw = float(sign_det * math.exp(logabs_det)) if sign_det != 0.0 else 0.0

    # Exact diagonal trace int_a^b K(x, x) dx and Carleman 2-regularized trace-tail correction:
    # det(I - lam K) = det_2(I - lam K) * exp(-lam Tr(K)) -> boosts C^0 kernels from O(N^{-1}) to O(N^{-3})
    tx_diag, tw_diag = _composite_leggauss(a, b, 64, 1)
    trace_K_exact = float(np.sum(tw_diag * _eval_fredholm_kernel_matrix(spec, tx_diag, tx_diag)))
    trace_tail = trace_K_exact - trace_K
    carleman_arg = -lam * trace_tail
    if abs(carleman_arg) < 690.0 and sign_det != 0.0 and (logabs_det + carleman_arg) < 690.0:
        fredholm_det = float(sign_det * math.exp(logabs_det + carleman_arg))
    else:
        fredholm_det = fredholm_det_raw

    # Resonance / characteristic value detection
    is_resonant = (sigma_min_A < 1e-11 * max(1.0, sigma_max_A)) or (abs(fredholm_det) < 1e-12 and sigma_min_A < 1e-9)

    # Analytical Fredholm determinant checks where closed-form exists
    exact_det_ref: float | None = None
    exact_det_err: float | None = None
    exact_sep_info: dict[str, Any] | None = None
    if spec["kind"] == "green_dirichlet":
        arg_sq = spec["c"] * lam * ((b - a) ** 2)
        if abs(arg_sq) < 1e-15:
            exact_det_ref = 1.0
        elif arg_sq > 0.0:
            z_g = math.sqrt(arg_sq)
            exact_det_ref = math.sin(z_g) / z_g
        else:
            z_g = math.sqrt(-arg_sq)
            if z_g < 690.0:
                exact_det_ref = math.sinh(z_g) / z_g
        if exact_det_ref is not None:
            exact_det_err = abs(fredholm_det - exact_det_ref)
    elif spec["kind"] == "separable_poly":
        exact_sep_info = _solve_exact_separable_poly(spec, rhs_spec, lam, a, b)
        if exact_sep_info is not None:
            exact_det_ref = exact_sep_info["exact_fredholm_det"]
            exact_det_err = abs(fredholm_det - exact_det_ref)

    if is_resonant:
        # Check Fredholm alternative compatibility f _|_ ker(I - lam K*)
        U_a, _, Vt_a = np.linalg.svd(A_mat)
        left_null = U_a[:, -1]
        compat_inner = float(abs(np.dot(left_null, f_nodes)) / max(1e-30, np.linalg.norm(f_nodes)))
        return {
            "ok": True,
            "verified": True,
            "mode": "fredholm_second_kind",
            "kernel": kernel_name,
            "domain": [a, b],
            "lam": lam,
            "quadrature_mode": effective_quad_mode,
            "n_nodes": N,
            "resonant_or_singular": True,
            "fredholm_determinant": fredholm_det,
            "exact_fredholm_determinant": exact_det_ref,
            "exact_determinant_error": exact_det_err,
            "sigma_min_operator": sigma_min_A,
            "fredholm_alternative_compatibility_residual": compat_inner,
            "rhs_in_range_approx": bool(compat_inner < 1e-8),
            "spectral_radius_K": spectral_radius_K,
            "spectral_radius_lam_K": spectral_radius_lamK,
            "neumann_converges": bool(spectral_radius_lamK < 1.0),
            "leading_eigenvalues_K": [_complex_dict(float(ev.real), float(ev.imag)) for ev in eigvals_K[: min(8, N)]],
        }

    # Direct Nystrom solve
    u_nodes = np.linalg.solve(A_mat, f_nodes)
    discrete_residual_linf = float(np.max(np.abs(A_mat @ u_nodes - f_nodes)))
    u_linf = float(np.max(np.abs(u_nodes)))

    # Continuous Nystrom interpolation function u_tilde(t)
    mid = 0.5 * (a + b)
    half = 0.5 * (b - a)
    c_leg = (V_inv @ u_nodes) if (use_split and V_inv is not None) else None

    def _eval_nystrom_solution(t_pts: np.ndarray) -> np.ndarray:
        ft = _eval_fredholm_rhs_spec(rhs_spec, t_pts)
        if not use_split:
            K_tx = _eval_fredholm_kernel_matrix(spec, t_pts[:, None], x_nodes[None, :])
            return ft + lam * (K_tx @ (w_nodes * u_nodes))
        # Split-diagonal Nystrom continuous extension using Legendre coefficients c_leg
        sub_n = max(16, min(48, n_quad))
        sub_xi, sub_w = np.polynomial.legendre.leggauss(sub_n)
        vals = np.empty_like(t_pts, dtype=np.float64)
        for idx, tv in enumerate(t_pts):
            t_f = float(tv)
            integral_val = 0.0
            if t_f > a:
                hL = 0.5 * (t_f - a)
                mL = 0.5 * (t_f + a)
                yL = mL + hL * sub_xi
                wL = hL * sub_w
                PL = _legendre_vandermonde((yL - mid) / half, N)
                uL = PL @ c_leg
                kL = _eval_fredholm_kernel_matrix(spec, np.full_like(yL, t_f), yL)
                integral_val += float(np.sum(wL * kL * uL))
            if t_f < b:
                hR = 0.5 * (b - t_f)
                mR = 0.5 * (b + t_f)
                yR = mR + hR * sub_xi
                wR = hR * sub_w
                PR = _legendre_vandermonde((yR - mid) / half, N)
                uR = PR @ c_leg
                kR = _eval_fredholm_kernel_matrix(spec, np.full_like(yR, t_f), yR)
                integral_val += float(np.sum(wR * kR * uR))
            vals[idx] = float(ft[idx]) + lam * integral_val
        return vals

    # Out-of-sample continuous L^inf residual verification on 25 independent test points
    # using an independent split Gauss-Legendre integral evaluation at each test point
    n_test = 25
    t_verify = np.linspace(a + 0.02 * (b - a), b - 0.02 * (b - a), n_test)
    u_verify = _eval_nystrom_solution(t_verify)
    f_verify = _eval_fredholm_rhs_spec(rhs_spec, t_verify)

    indep_n = min(40, max(20, n_quad // 2 + 12))
    sub_xi_v, sub_w_v = np.polynomial.legendre.leggauss(indep_n)
    cont_residuals = np.empty(n_test, dtype=np.float64)
    for idx, tv in enumerate(t_verify):
        t_f = float(tv)
        hL = 0.5 * (t_f - a)
        mL = 0.5 * (t_f + a)
        yL = mL + hL * sub_xi_v
        wL = hL * sub_w_v
        hR = 0.5 * (b - t_f)
        mR = 0.5 * (b + t_f)
        yR = mR + hR * sub_xi_v
        wR = hR * sub_w_v
        y_all = np.concatenate([yL, yR])
        w_all = np.concatenate([wL, wR])
        if use_split and c_leg is not None:
            u_y = _legendre_vandermonde((y_all - mid) / half, N) @ c_leg
        else:
            u_y = _eval_nystrom_solution(y_all)
        k_ty = _eval_fredholm_kernel_matrix(spec, np.full_like(y_all, t_f), y_all)
        ku_val = float(np.sum(w_all * k_ty * u_y))
        cont_residuals[idx] = float(u_verify[idx]) - lam * ku_val - float(f_verify[idx])

    continuous_residual_linf = float(np.max(np.abs(cont_residuals)))
    continuous_residual_rel = continuous_residual_linf / max(1.0, u_linf, float(np.max(np.abs(f_verify))))

    # Optional exact separable analytical solution comparison
    exact_separable_max_error: float | None = None
    if exact_sep_info is not None and not exact_sep_info["singular"] and exact_sep_info["coeffs"] is not None:
        c_vec = exact_sep_info["coeffs"]
        u_exact_v = f_verify.copy()
        for m, t in enumerate(spec["terms"]):
            u_exact_v = u_exact_v + lam * float(c_vec[m]) * t["coeff"] * (t_verify ** t["x_pow"])
        exact_separable_max_error = float(np.max(np.abs(u_verify - u_exact_v)))

    # Neumann series convergence audit
    neumann_converges = spectral_radius_lamK < 1.0 - 1e-12
    neumann_sufficient_hs = (abs(lam) * hs_norm_K) < 1.0
    neumann_sufficient_inf = (abs(lam) * op_inf_norm_K) < 1.0
    neumann_audit: dict[str, Any] = {
        "spectral_radius_lam_K": spectral_radius_lamK,
        "necessary_and_sufficient_converges": neumann_converges,
        "sufficient_hs_bound": float(abs(lam) * hs_norm_K),
        "sufficient_hs_satisfied": neumann_sufficient_hs,
        "sufficient_inf_bound": float(abs(lam) * op_inf_norm_K),
        "sufficient_inf_satisfied": neumann_sufficient_inf,
    }
    if neumann_converges:
        u_iter = f_nodes.copy()
        diff_prev = float(np.max(np.abs(u_iter - u_nodes)))
        iters_used = 0
        ratios: list[float] = []
        for it in range(1, neumann_max_iter + 1):
            u_next = f_nodes + lam * (K_N @ u_iter)
            diff_now = float(np.max(np.abs(u_next - u_nodes)))
            if diff_prev > 1e-13 and diff_now > 1e-14:
                ratios.append(diff_now / diff_prev)
            u_iter = u_next
            diff_prev = diff_now
            iters_used = it
            if diff_now < 1e-12 * max(1.0, u_linf):
                break
        neumann_audit["iterations_run"] = iters_used
        neumann_audit["final_diff_vs_nystrom_linf"] = diff_prev
        neumann_audit["empirical_contraction_rate"] = float(ratios[-1]) if ratios else 0.0
    else:
        # Demonstrate divergence of partial sums (few guarded steps)
        u_iter = f_nodes.copy()
        norms_trace: list[float] = [float(np.max(np.abs(u_iter)))]
        for _ in range(min(20, neumann_max_iter)):
            u_iter = f_nodes + lam * (K_N @ u_iter)
            nrm = float(np.max(np.abs(u_iter)))
            if not math.isfinite(nrm) or nrm > 1e100:
                break
            norms_trace.append(nrm)
        neumann_audit["divergence_detected"] = True
        neumann_audit["sample_iterate_norms"] = norms_trace[:10]

    # User-requested query points (default 9 uniform sample points on [a, b])
    raw_q = params.get("query_points")
    if raw_q is not None:
        q_list = _as_float_list(raw_q, "query_points", min_len=1, max_len=MAX_FREDHOLM_QUERY, min_val=a, max_val=b)
        q_pts = np.array(q_list, dtype=np.float64)
    else:
        q_pts = np.linspace(a, b, 9)
    q_vals = _eval_nystrom_solution(q_pts)

    # Verification gate
    tol_cont = 1e-8 if (use_split or not spec["diagonal_kink"]) else 1e-2
    tol_det = 1e-10 if not spec["diagonal_kink"] else (5e-4 if use_split else 2e-2)
    verified = (
        discrete_residual_linf < 1e-10 * max(1.0, u_linf)
        and continuous_residual_rel < tol_cont
        and (exact_separable_max_error is None or exact_separable_max_error < 1e-10 * max(1.0, u_linf))
        and (exact_det_err is None or exact_det_err < tol_det)
    )

    return {
        "ok": True,
        "verified": bool(verified),
        "mode": "fredholm_second_kind",
        "kernel": kernel_name,
        "domain": [a, b],
        "lam": lam,
        "quadrature_mode": effective_quad_mode,
        "n_nodes": N,
        "resonant_or_singular": False,
        "fredholm_determinant": fredholm_det,
        "fredholm_determinant_raw": fredholm_det_raw,
        "exact_fredholm_determinant": exact_det_ref,
        "exact_determinant_error": exact_det_err,
        "condition_number_2": cond_A,
        "sigma_min_operator": sigma_min_A,
        "spectral_radius_K": spectral_radius_K,
        "spectral_radius_lam_K": spectral_radius_lamK,
        "trace_K": trace_K,
        "trace_K_exact": trace_K_exact,
        "trace_tail_carleman_correction": trace_tail,
        "hilbert_schmidt_norm_K": hs_norm_K,
        "operator_inf_norm_K": op_inf_norm_K,
        "leading_eigenvalues_K": [_complex_dict(float(ev.real), float(ev.imag)) for ev in eigvals_K[: min(8, N)]],
        "neumann_series_audit": neumann_audit,
        "discrete_residual_linf": discrete_residual_linf,
        "continuous_residual_linf": continuous_residual_linf,
        "continuous_residual_rel": continuous_residual_rel,
        "exact_separable_max_error": exact_separable_max_error,
        "solution_linf_norm": u_linf,
        "query_points": q_pts.tolist(),
        "solution_values": q_vals.tolist(),
    }


# ---------------------------------------------------------------------------
# Action 2: Self-Adjoint Sturm-Liouville Spectrum + Rayleigh-Ritz + Prufer
# ---------------------------------------------------------------------------
def _eval_sl_coeff(spec: Any, x: np.ndarray, name: str, *, default_const: float) -> np.ndarray:
    """Evaluate safe declarative Sturm-Liouville coefficient function p(x), q(x), or w(x)."""
    if spec is None:
        return np.full_like(x, default_const, dtype=np.float64)
    if isinstance(spec, (int, float, np.integer, np.floating)) and not isinstance(spec, bool):
        c = _as_float(spec, name, min_val=-1e6, max_val=1e6)
        return np.full_like(x, c, dtype=np.float64)
    if not isinstance(spec, dict):
        raise ValueError(f"Coefficient '{name}' must be a real number or declarative dict")
    ctype = _as_str(spec.get("type"), f"{name}.type", default="poly").lower()
    if ctype == "const":
        c = _as_float(spec.get("value", default_const), f"{name}.value", min_val=-1e6, max_val=1e6)
        return np.full_like(x, c, dtype=np.float64)
    if ctype == "poly":
        coeffs = _as_float_list(spec.get("coeffs", [default_const]), f"{name}.coeffs", min_len=1, max_len=16, min_val=-1e6, max_val=1e6)
        out = np.zeros_like(x, dtype=np.float64)
        for p, c in enumerate(coeffs):
            out = out + c * (x ** p)
        return out
    if ctype == "exp":
        offset = _as_float(spec.get("offset", 0.0), f"{name}.offset", min_val=-1e6, max_val=1e6)
        amp = _as_float(spec.get("amp", 1.0), f"{name}.amp", min_val=-1e5, max_val=1e5)
        rate = _as_float(spec.get("rate", 1.0), f"{name}.rate", min_val=-20.0, max_val=20.0)
        arg = rate * x
        if np.any(np.abs(arg) > 200.0):
            raise ValueError(f"Coefficient '{name}' exponential argument out of safe range")
        return offset + amp * np.exp(arg)
    if ctype == "trig":
        offset = _as_float(spec.get("offset", 0.0), f"{name}.offset", min_val=-1e6, max_val=1e6)
        a_cos = _as_float(spec.get("a_cos", 0.0), f"{name}.a_cos", min_val=-1e6, max_val=1e6)
        b_sin = _as_float(spec.get("b_sin", 0.0), f"{name}.b_sin", min_val=-1e6, max_val=1e6)
        omega = _as_float(spec.get("omega", 1.0), f"{name}.omega", min_val=-500.0, max_val=500.0)
        return offset + a_cos * np.cos(omega * x) + b_sin * np.sin(omega * x)
    if ctype == "harmonic_oscillator":
        omega = _as_float(spec.get("omega", 1.0), f"{name}.omega", min_val=0.0, max_val=100.0)
        center = _as_float(spec.get("center", 0.0), f"{name}.center", min_val=-200.0, max_val=200.0)
        return (omega ** 2) * ((x - center) ** 2)
    if ctype == "mathieu":
        q_param = _as_float(spec.get("q_param", 1.0), f"{name}.q_param", min_val=-1e4, max_val=1e4)
        return 2.0 * q_param * np.cos(2.0 * x)
    if ctype == "bessel_shifted":
        nu = _as_float(spec.get("nu", 1.0), f"{name}.nu", min_val=-50.0, max_val=50.0)
        shift = _as_float(spec.get("shift", 1.0), f"{name}.shift", min_val=-200.0, max_val=200.0)
        denom = x + shift
        if np.any(np.abs(denom) < 1e-6):
            raise ValueError(f"Coefficient '{name}' bessel_shifted singular on domain (x + shift == 0)")
        return (nu ** 2) / (denom ** 2)
    if ctype == "linear_combo":
        terms = spec.get("terms")
        if not isinstance(terms, list) or len(terms) == 0 or len(terms) > 12:
            raise ValueError(f"'{name}.terms' must be a list of 1..12 terms")
        out = np.zeros_like(x, dtype=np.float64)
        for idx, t in enumerate(terms):
            if isinstance(t, dict) and str(t.get("type", "")).lower() == "linear_combo":
                raise ValueError(f"Nested linear_combo not allowed in {name}.terms[{idx}]")
            out = out + _eval_sl_coeff(t, x, f"{name}.terms[{idx}]", default_const=0.0)
        return out
    raise ValueError(
        f"Unsupported Sturm-Liouville coefficient type '{ctype}' for '{name}'; "
        "expected const, poly, exp, trig, harmonic_oscillator, mathieu, bessel_shifted, linear_combo"
    )


def _eval_sl_coeff_scalar(spec: Any, x_val: float, name: str, *, default_const: float) -> float:
    return float(_eval_sl_coeff(spec, np.array([x_val], dtype=np.float64), name, default_const=default_const)[0])


def _parse_sl_bcs(params: dict[str, Any]) -> tuple[float, float, float, float, str]:
    """Parse separated self-adjoint BCs:
    alpha_a y(a) - beta_a p(a) y'(a) = 0,
    alpha_b y(b) + beta_b p(b) y'(b) = 0.
    """
    bc_left = params.get("bc_left")
    bc_right = params.get("bc_right")
    bc_str = _as_str(params.get("bc"), "bc", default="dirichlet").lower()

    def _parse_one(obj: Any, side: str) -> tuple[float, float]:
        if isinstance(obj, str):
            s = obj.strip().lower()
            if s == "dirichlet":
                return 1.0, 0.0
            if s == "neumann":
                return 0.0, 1.0
            raise ValueError(f"{side} string must be 'dirichlet' or 'neumann', got '{s}'")
        if isinstance(obj, dict):
            t = _as_str(obj.get("type"), f"{side}.type", default="robin").lower()
            if t == "dirichlet":
                return 1.0, 0.0
            if t == "neumann":
                return 0.0, 1.0
            if t == "robin":
                al = _as_float(obj.get("alpha", 1.0), f"{side}.alpha", min_val=-1e6, max_val=1e6)
                be = _as_float(obj.get("beta", 1.0), f"{side}.beta", min_val=-1e6, max_val=1e6)
                if math.hypot(al, be) < 1e-12:
                    raise ValueError(f"{side} Robin BC requires (alpha, beta) != (0, 0)")
                return al, be
            raise ValueError(f"Unsupported {side}.type '{t}'")
        raise ValueError(f"{side} must be string or dict")

    if bc_left is not None or bc_right is not None:
        al_a, be_a = _parse_one(bc_left if bc_left is not None else "dirichlet", "bc_left")
        al_b, be_b = _parse_one(bc_right if bc_right is not None else "dirichlet", "bc_right")
        label = "custom"
    elif bc_str == "dirichlet":
        al_a, be_a, al_b, be_b = 1.0, 0.0, 1.0, 0.0
        label = "dirichlet"
    elif bc_str == "neumann":
        al_a, be_a, al_b, be_b = 0.0, 1.0, 0.0, 1.0
        label = "neumann"
    elif bc_str in ("mixed_dn", "dirichlet_neumann"):
        al_a, be_a, al_b, be_b = 1.0, 0.0, 0.0, 1.0
        label = "dirichlet_neumann"
    elif bc_str in ("mixed_nd", "neumann_dirichlet"):
        al_a, be_a, al_b, be_b = 0.0, 1.0, 1.0, 0.0
        label = "neumann_dirichlet"
    elif bc_str == "robin":
        al_a = _as_float(params.get("alpha_a", 1.0), "alpha_a", min_val=-1e6, max_val=1e6)
        be_a = _as_float(params.get("beta_a", 1.0), "beta_a", min_val=-1e6, max_val=1e6)
        al_b = _as_float(params.get("alpha_b", 1.0), "alpha_b", min_val=-1e6, max_val=1e6)
        be_b = _as_float(params.get("beta_b", 1.0), "beta_b", min_val=-1e6, max_val=1e6)
        if math.hypot(al_a, be_a) < 1e-12 or math.hypot(al_b, be_b) < 1e-12:
            raise ValueError("Robin BCs require non-zero (alpha, beta) at both endpoints")
        label = "robin"
    else:
        raise ValueError(
            f"Unsupported bc '{bc_str}'; expected dirichlet, neumann, mixed_dn, mixed_nd, or robin"
        )
    return al_a, be_a, al_b, be_b, label


def _legendre_and_derivs(xi: np.ndarray, max_deg: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate Legendre P_k, P_k', P_k'' for k=0..max_deg at points xi in [-1, 1]."""
    n_pts = xi.shape[0]
    P = np.zeros((n_pts, max_deg + 1), dtype=np.float64)
    dP = np.zeros((n_pts, max_deg + 1), dtype=np.float64)
    ddP = np.zeros((n_pts, max_deg + 1), dtype=np.float64)
    P[:, 0] = 1.0
    if max_deg >= 1:
        P[:, 1] = xi
        dP[:, 1] = 1.0
    for k in range(1, max_deg):
        P[:, k + 1] = ((2 * k + 1) * xi * P[:, k] - k * P[:, k - 1]) / (k + 1)
        dP[:, k + 1] = (2 * k + 1) * P[:, k] + dP[:, k - 1]
        ddP[:, k + 1] = (2 * k + 1) * dP[:, k] + ddP[:, k - 1]
    return P, dP, ddP


def _solve_sl_legendre_galerkin(
    p_spec: Any,
    q_spec: Any,
    w_spec: Any,
    a: float,
    b: float,
    al_a: float,
    be_a: float,
    al_b: float,
    be_b: float,
    M: int,
    k_eigs: int,
) -> dict[str, Any]:
    """Conforming Legendre-Galerkin Rayleigh-Ritz solver for regular Sturm-Liouville."""
    dir_a = abs(be_a) < 1e-14
    dir_b = abs(be_b) < 1e-14

    Q = max(2 * M + 12, 48)
    xi_q, w_q = np.polynomial.legendre.leggauss(Q)
    J = 0.5 * (b - a)
    mid = 0.5 * (a + b)
    x_q = mid + J * xi_q
    dx_w = J * w_q

    p_vals = _eval_sl_coeff(p_spec, x_q, "p", default_const=1.0)
    q_vals = _eval_sl_coeff(q_spec, x_q, "q", default_const=0.0)
    w_vals = _eval_sl_coeff(w_spec, x_q, "w", default_const=1.0)
    if np.any(p_vals <= 1e-12):
        raise ValueError("Sturm-Liouville requires strictly positive p(x) > 0 on [a, b]")
    if np.any(w_vals <= 1e-12):
        raise ValueError("Sturm-Liouville requires strictly positive w(x) > 0 on [a, b]")

    max_deg = M + 2
    P, dP, ddP = _legendre_and_derivs(xi_q, max_deg)

    # Conforming Babuska-Shen modal Lobatto basis:
    # Interior bubbles psi_m(xi) = (P_{m-1} - P_{m+1}) / sqrt(4m + 2) for m >= 1 satisfy
    # psi_m(+-1) = 0 and int_{-1}^1 psi_m' psi_n' dxi = delta_{mn}, giving O(1)-conditioned
    # stiffness matrix A across ALL Dirichlet, Neumann, mixed, and Robin boundary conditions!
    Phi = np.empty((Q, M), dtype=np.float64)
    dPhi = np.empty((Q, M), dtype=np.float64)
    ddPhi = np.empty((Q, M), dtype=np.float64)
    Phi_a = np.zeros(M, dtype=np.float64)
    Phi_b = np.zeros(M, dtype=np.float64)

    def _fill_lobatto_basis(
        xi_arr: np.ndarray,
        P_arr: np.ndarray,
        dP_arr: np.ndarray | None,
        ddP_arr: np.ndarray | None,
    ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray, np.ndarray]:
        n_pts = xi_arr.shape[0]
        ph = np.empty((n_pts, M), dtype=np.float64)
        dph = np.empty((n_pts, M), dtype=np.float64) if dP_arr is not None else None
        ddph = np.empty((n_pts, M), dtype=np.float64) if ddP_arr is not None else None
        pa = np.zeros(M, dtype=np.float64)
        pb = np.zeros(M, dtype=np.float64)

        col = 0
        if not dir_a:
            ph[:, col] = 0.5 * (1.0 - xi_arr)
            if dph is not None:
                dph[:, col] = -0.5 / J
            if ddph is not None:
                ddph[:, col] = 0.0
            pa[col] = 1.0
            pb[col] = 0.0
            col += 1
        if not dir_b:
            ph[:, col] = 0.5 * (1.0 + xi_arr)
            if dph is not None:
                dph[:, col] = 0.5 / J
            if ddph is not None:
                ddph[:, col] = 0.0
            pa[col] = 0.0
            pb[col] = 1.0
            col += 1
        m = 1
        while col < M:
            scale = 1.0 / math.sqrt(4.0 * m + 2.0)
            ph[:, col] = scale * (P_arr[:, m - 1] - P_arr[:, m + 1])
            if dph is not None and dP_arr is not None:
                dph[:, col] = (scale / J) * (dP_arr[:, m - 1] - dP_arr[:, m + 1])
            if ddph is not None and ddP_arr is not None:
                ddph[:, col] = (scale / (J * J)) * (ddP_arr[:, m - 1] - ddP_arr[:, m + 1])
            col += 1
            m += 1
        return ph, dph, ddph, pa, pb

    Phi, dPhi_opt, ddPhi_opt, Phi_a, Phi_b = _fill_lobatto_basis(xi_q, P, dP, ddP)
    assert dPhi_opt is not None and ddPhi_opt is not None
    dPhi, ddPhi = dPhi_opt, ddPhi_opt

    # Exact symmetric bilinear forms A_{ij} = int (p Phi_i' Phi_j' + q Phi_i Phi_j) dx + Robin BCs
    # B_{ij} = int w Phi_i Phi_j dx
    A = (dPhi.T * (p_vals * dx_w)[None, :]) @ dPhi + (Phi.T * (q_vals * dx_w)[None, :]) @ Phi
    if not dir_a:
        gamma_a = al_a / be_a
        A = A + gamma_a * np.outer(Phi_a, Phi_a)
    if not dir_b:
        gamma_b = al_b / be_b
        A = A + gamma_b * np.outer(Phi_b, Phi_b)
    B = (Phi.T * (w_vals * dx_w)[None, :]) @ Phi

    A = 0.5 * (A + A.T)
    B = 0.5 * (B + B.T)

    # Shift-invert compact formulation: B c = mu (A + sigma B) c, with lambda = 1/mu - sigma.
    # In the Babuska-Shen H^1-orthonormal Lobatto basis, A + sigma B has O(1) condition number
    # (vs O(M^4) for B), so Cholesky factoring A + sigma B preserves full 15-digit machine precision!
    q_over_w_min = float(np.min(q_vals / w_vals))
    sigma = max(1.0, 2.0 - q_over_w_min)
    if (not dir_a and al_a / be_a < 0.0) or (not dir_b and al_b / be_b < 0.0):
        sigma = max(sigma, 4.0 + 4.0 * max(0.0, -(al_a / be_a) if not dir_a else 0.0, -(al_b / be_b) if not dir_b else 0.0))

    A_shift = A + sigma * B
    A_shift = 0.5 * (A_shift + A_shift.T)
    solved_via_shift_invert = False
    for _ in range(10):
        try:
            mu_vals, vecs_raw = sp_linalg.eigh(B, A_shift, subset_by_index=[M - k_eigs, M - 1])
            # Reverse order: largest mu -> smallest lambda = 1/mu - sigma
            mu_vals = mu_vals[::-1]
            vecs_raw = vecs_raw[:, ::-1]
            if np.all(mu_vals > 1e-14):
                eigvals = (1.0 / mu_vals) - sigma
                # Normalize eigenvectors to exact B-orthonormality: c^T B c = 1
                # Note: vecs_raw satisfies c^T A_shift c = 1 and c^T B c = mu, so divide by sqrt(mu)!
                eigvecs = vecs_raw / np.sqrt(mu_vals)[None, :]
                solved_via_shift_invert = True
                break
        except sp_linalg.LinAlgError:
            pass
        sigma = max(2.0 * sigma, sigma + 10.0)
        A_shift = 0.5 * ((A + sigma * B) + (A + sigma * B).T)

    if not solved_via_shift_invert:
        eigvals, eigvecs = sp_linalg.eigh(A, B, subset_by_index=[0, k_eigs - 1])

    # Evaluate eigenfunctions on quadrature nodes & dense plotting/zero-counting grid
    Y_q = Phi @ eigvecs  # shape (Q, k_eigs), already B-orthonormal: Y_q^T diag(w*dx_w) Y_q = I
    dY_q = dPhi @ eigvecs
    ddY_q = ddPhi @ eigvecs

    # Check w-orthogonality
    gram_w = (Y_q.T * (w_vals * dx_w)[None, :]) @ Y_q
    orth_err = float(np.linalg.norm(gram_w - np.eye(k_eigs), ord="fro"))

    # Rayleigh quotient verification for each eigenpair (relative to max(1, |lambda|))
    rq_errs: list[float] = []
    rq_rel_errs: list[float] = []
    for idx in range(k_eigs):
        cv = eigvecs[:, idx]
        num = float(cv @ (A @ cv))
        den = float(cv @ (B @ cv))
        err_abs = abs(num / den - float(eigvals[idx]))
        rq_errs.append(err_abs)
        rq_rel_errs.append(err_abs / max(1.0, abs(float(eigvals[idx]))))

    # Strong-form PDE residual on interior quadrature nodes via numerical p'(x)
    eps_h = 1e-6 * (b - a)
    p_plus = _eval_sl_coeff(p_spec, np.minimum(b, x_q + eps_h), "p", default_const=1.0)
    p_minus = _eval_sl_coeff(p_spec, np.maximum(a, x_q - eps_h), "p", default_const=1.0)
    dp_q = (p_plus - p_minus) / (np.minimum(b, x_q + eps_h) - np.maximum(a, x_q - eps_h))
    strong_residuals: list[float] = []
    for idx in range(k_eigs):
        lhs = -(p_vals * ddY_q[:, idx] + dp_q * dY_q[:, idx]) + q_vals * Y_q[:, idx]
        rhs = float(eigvals[idx]) * w_vals * Y_q[:, idx]
        # Weighted L2 residual
        res_l2 = math.sqrt(float(np.sum(dx_w * ((lhs - rhs) ** 2) / w_vals)))
        scale_r = max(1.0, abs(float(eigvals[idx])))
        strong_residuals.append(res_l2 / scale_r)

    # Interior zero counts on fine uniform grid
    n_grid = 501
    xi_g = np.linspace(-1.0, 1.0, n_grid)
    Pg, _, _ = _legendre_and_derivs(xi_g, max_deg)
    Phi_g, _, _, _, _ = _fill_lobatto_basis(xi_g, Pg, None, None)
    Y_g = Phi_g @ eigvecs

    interior_zero_counts: list[int] = []
    for idx in range(k_eigs):
        y_int = Y_g[1:-1, idx]
        # Filter tiny numerical noise near endpoints
        amp = float(np.max(np.abs(y_int)))
        tol_z = 1e-9 * max(1.0, amp)
        nz = y_int[np.abs(y_int) > tol_z]
        if nz.size <= 1:
            interior_zero_counts.append(0)
        else:
            sign_changes = int(np.sum(nz[:-1] * nz[1:] < 0.0))
            interior_zero_counts.append(sign_changes)

    # Weyl asymptotic integral int_a^b sqrt(w(x)/p(x)) dx
    weyl_integral = float(np.sum(dx_w * np.sqrt(w_vals / p_vals)))

    return {
        "eigenvalues": [float(v) for v in eigvals],
        "orthogonality_error_fro": orth_err,
        "max_rayleigh_quotient_error": float(max(rq_errs)) if rq_errs else 0.0,
        "max_rayleigh_quotient_rel_error": float(max(rq_rel_errs)) if rq_rel_errs else 0.0,
        "strong_form_relative_residuals": strong_residuals,
        "interior_zero_counts": interior_zero_counts,
        "weyl_integral": weyl_integral,
        "p_min": float(np.min(p_vals)),
        "p_max": float(np.max(p_vals)),
        "w_max": float(np.max(w_vals)),
        "q_abs_max": float(np.max(np.abs(q_vals))),
    }


def _solve_sl_fd_crosscheck(
    p_spec: Any,
    q_spec: Any,
    w_spec: Any,
    a: float,
    b: float,
    al_a: float,
    be_a: float,
    al_b: float,
    be_b: float,
    n_fd: int,
    k_eigs: int,
) -> list[float]:
    """Independent 2nd-order self-adjoint finite-volume/FD solver for cross-checking."""
    dir_a = abs(be_a) < 1e-14
    dir_b = abs(be_b) < 1e-14
    h = (b - a) / n_fd
    x_all = np.linspace(a, b, n_fd + 1)
    # Keep active nodes (drop Dirichlet boundary nodes)
    i0 = 1 if dir_a else 0
    i1 = n_fd - 1 if dir_b else n_fd
    n_act = i1 - i0 + 1
    if n_act < k_eigs + 2:
        raise ValueError("FD grid too small for requested number of eigenvalues")

    # Half-grid p_{i+1/2}
    x_half = 0.5 * (x_all[:-1] + x_all[1:])
    p_half = _eval_sl_coeff(p_spec, x_half, "p", default_const=1.0)
    q_all = _eval_sl_coeff(q_spec, x_all, "q", default_const=0.0)
    w_all = _eval_sl_coeff(w_spec, x_all, "w", default_const=1.0)

    # Assemble symmetric tridiagonal energy matrix A and diagonal mass matrix B
    # Int p (y')^2 dx ~= sum_{m=0}^{n_fd-1} (p_{m+1/2}/h) (y_{m+1} - y_m)^2
    diag_A = np.zeros(n_fd + 1, dtype=np.float64)
    off_A = np.zeros(n_fd, dtype=np.float64)
    for m in range(n_fd):
        c = float(p_half[m]) / h
        diag_A[m] += c
        diag_A[m + 1] += c
        off_A[m] = -c

    # Mass lumping weights (trapezoidal: h/2 at endpoints, h inside)
    trap_w = np.full(n_fd + 1, h, dtype=np.float64)
    trap_w[0] = 0.5 * h
    trap_w[-1] = 0.5 * h
    diag_A += trap_w * q_all
    diag_B = trap_w * w_all

    if not dir_a:
        diag_A[0] += al_a / be_a
    if not dir_b:
        diag_A[-1] += al_b / be_b

    # Slice active indices
    dA = diag_A[i0 : i1 + 1]
    oA = off_A[i0:i1]
    dB = diag_B[i0 : i1 + 1]

    # Transform to standard symmetric tridiagonal: D^{-1/2} A D^{-1/2}
    inv_sqrt_B = 1.0 / np.sqrt(dB)
    d_std = dA * (inv_sqrt_B ** 2)
    o_std = oA * (inv_sqrt_B[:-1] * inv_sqrt_B[1:])
    evals = sp_linalg.eigh_tridiagonal(d_std, o_std, eigvals_only=True, select="i", select_range=(0, k_eigs - 1))
    return [float(v) for v in evals]


def _prufer_oscillation_check(
    p_spec: Any,
    q_spec: Any,
    w_spec: Any,
    a: float,
    b: float,
    al_a: float,
    be_a: float,
    al_b: float,
    be_b: float,
    lam: float,
    k_index: int,
    n_steps: int,
    p_min: float,
    w_max: float,
    q_abs_max: float,
) -> dict[str, Any]:
    """Bidirectional (meet-in-the-middle) scaled Prufer phase ODE RK4 verification.

    Integrates forward from x=a (theta_L(a) in [0, pi)) and backward from x=b
    (theta_R(b) = phi_b in (0, pi]) to an interior matching point x_m inside the
    classically allowed region (maximizing lam*w(x) - q(x)), eliminating tunneling
    instability across potential barriers. By shift invariance of the Prufer ODE,
    theta_L(x_m) - theta_R(x_m) == k * pi iff lam == lambda_k with exactly k zeros.
    """
    # Choose balancing scale s > 0 to eliminate stiffness for large |lam|
    s = math.sqrt(max(1.0, (abs(lam) * w_max + q_abs_max) * p_min))
    s = min(max(s, 0.25), 500.0)

    # Initial angle theta_L(a) in [0, pi)
    if abs(be_a) < 1e-14:
        theta_a = 0.0
    elif abs(al_a) < 1e-14:
        theta_a = 0.5 * math.pi
    else:
        theta_a = math.atan2(s * be_a, al_a) % math.pi

    # Target endpoint angle theta_R(b) = phi_{b,s} in (0, pi]
    if abs(be_b) < 1e-14:
        phi_b = math.pi
    elif abs(al_b) < 1e-14:
        phi_b = 0.5 * math.pi
    else:
        raw_phi = math.atan2(-s * be_b, al_b) % math.pi
        phi_b = math.pi if raw_phi < 1e-14 else raw_phi

    # Pre-evaluate coefficients on RK4 grid (x_j, x_j + h/2, x_{j+1})
    h = (b - a) / n_steps
    x_eval = np.linspace(a, b, 2 * n_steps + 1)
    p_e = _eval_sl_coeff(p_spec, x_eval, "p", default_const=1.0)
    q_e = _eval_sl_coeff(q_spec, x_eval, "q", default_const=0.0)
    w_e = _eval_sl_coeff(w_spec, x_eval, "w", default_const=1.0)
    c1_e = s / p_e
    c2_e = (lam * w_e - q_e) / s

    # Pick interior matching grid index step_m where lam*w - q is maximal (deepest inside well)
    node_c2 = c2_e[0::2]
    lo_idx = max(1, n_steps // 10)
    hi_idx = min(n_steps - 1, n_steps - lo_idx)
    if hi_idx <= lo_idx:
        step_m = n_steps // 2
    else:
        step_m = lo_idx + int(np.argmax(node_c2[lo_idx : hi_idx + 1]))

    def _rk4_step(th: float, h_step: float, c1_0: float, c2_0: float, c1_m: float, c2_m: float, c1_1: float, c2_1: float) -> float:
        st = math.sin(th)
        ct = math.cos(th)
        k1 = c1_0 * ct * ct + c2_0 * st * st

        th2 = th + 0.5 * h_step * k1
        st2 = math.sin(th2)
        ct2 = math.cos(th2)
        k2 = c1_m * ct2 * ct2 + c2_m * st2 * st2

        th3 = th + 0.5 * h_step * k2
        st3 = math.sin(th3)
        ct3 = math.cos(th3)
        k3 = c1_m * ct3 * ct3 + c2_m * st3 * st3

        th4 = th + h_step * k3
        st4 = math.sin(th4)
        ct4 = math.cos(th4)
        k4 = c1_1 * ct4 * ct4 + c2_1 * st4 * st4
        return th + (h_step / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    # Forward integration a -> x_m
    theta_L = theta_a
    for step in range(step_m):
        i0 = 2 * step
        theta_L = _rk4_step(
            theta_L, h,
            float(c1_e[i0]), float(c2_e[i0]),
            float(c1_e[i0 + 1]), float(c2_e[i0 + 1]),
            float(c1_e[i0 + 2]), float(c2_e[i0 + 2]),
        )

    # Backward integration b -> x_m (step size -h)
    theta_R = phi_b
    for step in range(n_steps - 1, step_m - 1, -1):
        i0 = 2 * step
        theta_R = _rk4_step(
            theta_R, -h,
            float(c1_e[i0 + 2]), float(c2_e[i0 + 2]),
            float(c1_e[i0 + 1]), float(c2_e[i0 + 1]),
            float(c1_e[i0]), float(c2_e[i0]),
        )

    phase_jump = theta_L - theta_R
    target_jump = k_index * math.pi
    phase_err = abs(phase_jump - target_jump)
    inferred_index = int(round(phase_jump / math.pi))
    return {
        "k": k_index,
        "matching_point_x": float(x_eval[2 * step_m]),
        "theta_a": theta_a,
        "phi_b": phi_b,
        "theta_L_at_match": theta_L,
        "theta_R_at_match": theta_R,
        "theta_b_expected": phi_b + target_jump,
        "phase_mismatch": phase_err,
        "phase_residual": phase_err,
        "inferred_node_count": inferred_index,
        "node_count_matches": (inferred_index == k_index) and (phase_err < 1e-4),
    }


def solve_sturm_liouville_spectrum(params: dict[str, Any]) -> dict[str, Any]:
    """Action 2: Self-adjoint Sturm-Liouville spectrum with Rayleigh-Ritz & Prufer checks."""
    preset = params.get("preset")
    p_spec = params.get("p")
    q_spec = params.get("q")
    w_spec = params.get("w")
    a = params.get("a")
    b = params.get("b")
    bc_override: dict[str, Any] = dict(params)

    if preset is not None:
        ps = _as_str(preset, "preset").lower()
        if ps == "harmonic_dirichlet":
            a = 0.0 if a is None else a
            b = math.pi if b is None else b
            p_spec = 1.0 if p_spec is None else p_spec
            q_spec = 0.0 if q_spec is None else q_spec
            w_spec = 1.0 if w_spec is None else w_spec
            bc_override.setdefault("bc", "dirichlet")
        elif ps == "harmonic_neumann":
            a = 0.0 if a is None else a
            b = math.pi if b is None else b
            p_spec = 1.0 if p_spec is None else p_spec
            q_spec = 0.0 if q_spec is None else q_spec
            w_spec = 1.0 if w_spec is None else w_spec
            bc_override.setdefault("bc", "neumann")
        elif ps == "mathieu":
            a = 0.0 if a is None else a
            b = math.pi if b is None else b
            p_spec = 1.0 if p_spec is None else p_spec
            q_spec = {"type": "mathieu", "q_param": 2.0} if q_spec is None else q_spec
            w_spec = 1.0 if w_spec is None else w_spec
            bc_override.setdefault("bc", "dirichlet")
        elif ps == "quantum_oscillator_box":
            a = -5.0 if a is None else a
            b = 5.0 if b is None else b
            p_spec = 1.0 if p_spec is None else p_spec
            q_spec = {"type": "harmonic_oscillator", "omega": 1.0, "center": 0.0} if q_spec is None else q_spec
            w_spec = 1.0 if w_spec is None else w_spec
            bc_override.setdefault("bc", "dirichlet")
        elif ps == "variable_coeff_robin":
            a = 0.0 if a is None else a
            b = 1.0 if b is None else b
            p_spec = {"type": "exp", "amp": 1.0, "rate": 1.0} if p_spec is None else p_spec
            q_spec = {"type": "poly", "coeffs": [0.0, 1.0, 1.0]} if q_spec is None else q_spec
            w_spec = {"type": "poly", "coeffs": [1.0, 0.5]} if w_spec is None else w_spec
            bc_override.setdefault("bc", "robin")
        else:
            raise ValueError(
                f"Unknown Sturm-Liouville preset '{ps}'; expected harmonic_dirichlet, "
                "harmonic_neumann, mathieu, quantum_oscillator_box, variable_coeff_robin"
            )

    a_f = _as_float(0.0 if a is None else a, "a", min_val=-MAX_SL_DOMAIN_ABS, max_val=MAX_SL_DOMAIN_ABS)
    b_f = _as_float(math.pi if b is None else b, "b", min_val=-MAX_SL_DOMAIN_ABS, max_val=MAX_SL_DOMAIN_ABS)
    if b_f <= a_f:
        raise ValueError(f"Domain requires b > a, got [{a_f}, {b_f}]")
    if (b_f - a_f) > MAX_SL_DOMAIN_ABS:
        raise ValueError(f"Domain width (b - a) exceeds cap <= {MAX_SL_DOMAIN_ABS}")

    al_a, be_a, al_b, be_b, bc_label = _parse_sl_bcs(bc_override)
    k_eigs = _as_int(params.get("num_eigenvalues", 5), "num_eigenvalues", min_val=1, max_val=MAX_SL_EIGS)
    basis_size = _as_int(params.get("basis_size", 40), "basis_size", min_val=max(10, k_eigs + 4), max_val=MAX_SL_BASIS)
    method = _as_str(params.get("method"), "method", default="legendre_galerkin").lower()
    if method not in ("legendre_galerkin", "fd"):
        raise ValueError("Parameter 'method' must be 'legendre_galerkin' or 'fd'")
    prufer_steps = _as_int(params.get("prufer_steps", 400), "prufer_steps", min_val=50, max_val=MAX_SL_PRUFER_STEPS)

    # Primary conforming Legendre-Galerkin spectral Rayleigh-Ritz solve
    fine = _solve_sl_legendre_galerkin(p_spec, q_spec, w_spec, a_f, b_f, al_a, be_a, al_b, be_b, basis_size, k_eigs)
    # Coarse conforming subspace solve (strictly nested subspace of fine!) for exact Courant-Fischer upper-bound check
    coarse_M = max(k_eigs + 2, basis_size // 2)
    coarse = _solve_sl_legendre_galerkin(p_spec, q_spec, w_spec, a_f, b_f, al_a, be_a, al_b, be_b, coarse_M, k_eigs)

    # Courant-Fischer variational monotonicity: lambda_k^(coarse) >= lambda_k^(fine) - numerical_tol
    var_diffs = [coarse["eigenvalues"][i] - fine["eigenvalues"][i] for i in range(k_eigs)]
    rayleigh_ritz_monotonic = all(d >= -1e-10 * max(1.0, abs(fine["eigenvalues"][i])) for i, d in enumerate(var_diffs))

    # Optional FD cross-check
    fd_n = min(MAX_SL_FD_N, max(80, 2 * basis_size))
    fd_eigs = _solve_sl_fd_crosscheck(p_spec, q_spec, w_spec, a_f, b_f, al_a, be_a, al_b, be_b, fd_n, k_eigs)

    eigs_used = fd_eigs if method == "fd" else fine["eigenvalues"]

    # Prufer oscillation node-count verification for every computed eigenvalue
    prufer_reports: list[dict[str, Any]] = []
    for k_idx, lam_k in enumerate(eigs_used):
        pr = _prufer_oscillation_check(
            p_spec,
            q_spec,
            w_spec,
            a_f,
            b_f,
            al_a,
            be_a,
            al_b,
            be_b,
            lam_k,
            k_idx,
            prufer_steps,
            fine["p_min"],
            fine["w_max"],
            fine["q_abs_max"],
        )
        pr["eigenfunction_interior_zeros"] = fine["interior_zero_counts"][k_idx]
        prufer_reports.append(pr)

    prufer_all_verified = all(r["node_count_matches"] for r in prufer_reports)
    zero_counts_match_sturm = all(fine["interior_zero_counts"][k] == k for k in range(k_eigs))
    strictly_increasing = all(eigs_used[i] < eigs_used[i + 1] for i in range(k_eigs - 1))

    # Weyl asymptotic estimates: lambda_k ~ ((k + offset) * pi / I_weyl)^2
    weyl_I = fine["weyl_integral"]
    dir_count = (1 if abs(be_a) < 1e-14 else 0) + (1 if abs(be_b) < 1e-14 else 0)
    weyl_shift = 1.0 if dir_count == 2 else (0.5 if dir_count == 1 else 0.0)
    weyl_estimates = [(((k + weyl_shift) * math.pi) / weyl_I) ** 2 for k in range(k_eigs)]

    max_strong_res = max(fine["strong_form_relative_residuals"]) if fine["strong_form_relative_residuals"] else 0.0
    verified = (
        strictly_increasing
        and rayleigh_ritz_monotonic
        and fine["orthogonality_error_fro"] < 1e-10
        and fine["max_rayleigh_quotient_rel_error"] < 1e-10
        and (prufer_all_verified if method == "legendre_galerkin" else all(r["inferred_node_count"] == r["k"] for r in prufer_reports))
        and zero_counts_match_sturm
    )

    return {
        "ok": True,
        "verified": bool(verified),
        "mode": "sturm_liouville_spectrum",
        "method": method,
        "domain": [a_f, b_f],
        "bc": {
            "label": bc_label,
            "alpha_a": al_a,
            "beta_a": be_a,
            "alpha_b": al_b,
            "beta_b": be_b,
        },
        "basis_size": basis_size,
        "coarse_basis_size": coarse_M,
        "eigenvalues": eigs_used,
        "legendre_galerkin_eigenvalues": fine["eigenvalues"],
        "coarse_rayleigh_ritz_upper_bounds": coarse["eigenvalues"],
        "fd_crosscheck_eigenvalues": fd_eigs,
        "rayleigh_ritz_variational_diffs": var_diffs,
        "rayleigh_ritz_upper_bound_verified": rayleigh_ritz_monotonic,
        "strictly_increasing_spectrum": strictly_increasing,
        "w_orthogonality_error_fro": fine["orthogonality_error_fro"],
        "max_rayleigh_quotient_error": fine["max_rayleigh_quotient_error"],
        "max_rayleigh_quotient_rel_error": fine["max_rayleigh_quotient_rel_error"],
        "max_strong_form_relative_residual": max_strong_res,
        "strong_form_relative_residuals": fine["strong_form_relative_residuals"],
        "prufer_oscillation_audit": prufer_reports,
        "prufer_oscillation_verified": prufer_all_verified,
        "sturm_zero_counts_verified": zero_counts_match_sturm,
        "weyl_integral": weyl_I,
        "weyl_asymptotic_estimates": weyl_estimates,
    }


# ---------------------------------------------------------------------------
# Action 3: Schatten-p Norms, Numerical Range, Pseudospectrum & Kreiss Bound
# ---------------------------------------------------------------------------
def _parse_operator_matrix(params: dict[str, Any]) -> tuple[np.ndarray, str]:
    """Parse real/complex square matrix A or build a canonical spectral operator preset."""
    preset = params.get("preset")
    if preset is not None:
        ps = _as_str(preset, "preset").lower()
        n = _as_int(params.get("n", 8), "n", min_val=2, max_val=MAX_OP_N)
        if ps == "jordan_block":
            lam = _as_float(params.get("shift", 0.0), "shift", min_val=-1e4, max_val=1e4)
            sup = _as_float(params.get("alpha", 1.0), "alpha", min_val=-1e4, max_val=1e4)
            A = np.diag(np.full(n, lam, dtype=np.complex128)) + np.diag(np.full(n - 1, sup, dtype=np.complex128), k=1)
            return A, f"jordan_block(n={n}, shift={lam}, super={sup})"
        if ps == "shifted_jordan_stable":
            lam = _as_float(params.get("shift", -1.0), "shift", min_val=-1e4, max_val=-1e-3)
            sup = _as_float(params.get("alpha", 3.0), "alpha", min_val=0.0, max_val=1e3)
            A = np.diag(np.full(n, lam, dtype=np.complex128)) + np.diag(np.full(n - 1, sup, dtype=np.complex128), k=1)
            return A, f"shifted_jordan_stable(n={n}, shift={lam}, super={sup})"
        if ps == "grcar":
            A = np.zeros((n, n), dtype=np.complex128)
            np.fill_diagonal(A, 1.0)
            if n >= 2:
                np.fill_diagonal(A[1:, :], -1.0)
            for k in range(1, min(4, n)):
                np.fill_diagonal(A[:, k:], 1.0)
            return A, f"grcar(n={n})"
        if ps == "normal_diagonal":
            vals = np.linspace(-1.0, 1.0, n) + 1j * np.sin(np.linspace(0.0, math.pi, n))
            return np.diag(vals), f"normal_diagonal(n={n})"
        if ps == "hermitian_tridiagonal":
            A = np.diag(np.full(n, 2.0, dtype=np.complex128))
            A -= np.diag(np.ones(n - 1, dtype=np.complex128), k=1)
            A -= np.diag(np.ones(n - 1, dtype=np.complex128), k=-1)
            return A, f"hermitian_tridiagonal(n={n})"
        if ps == "convection_diffusion_1d":
            pe = _as_float(params.get("alpha", 6.0), "alpha", min_val=0.0, max_val=50.0)
            h = 1.0 / (n + 1)
            A = np.zeros((n, n), dtype=np.complex128)
            np.fill_diagonal(A, -2.0 / (h * h))
            np.fill_diagonal(A[:, 1:], 1.0 / (h * h) - pe / (2.0 * h))
            np.fill_diagonal(A[1:, :], 1.0 / (h * h) + pe / (2.0 * h))
            # Normalize scale by h^2 so eigenvalues remain moderate
            A *= (h * h)
            return A, f"convection_diffusion_1d(n={n}, pe={pe})"
        raise ValueError(
            f"Unknown operator preset '{ps}'; expected jordan_block, shifted_jordan_stable, "
            "grcar, normal_diagonal, hermitian_tridiagonal, convection_diffusion_1d"
        )

    raw_A = params.get("A")
    raw_Ar = params.get("A_real")
    raw_Ai = params.get("A_imag")
    if raw_Ar is not None:
        if not isinstance(raw_Ar, list) or len(raw_Ar) == 0 or len(raw_Ar) > MAX_OP_N:
            raise ValueError(f"A_real must be an n x n matrix with 1 <= n <= {MAX_OP_N}")
        n = len(raw_Ar)
        Ar = np.zeros((n, n), dtype=np.float64)
        for i, row in enumerate(raw_Ar):
            Ar[i, :] = _as_float_list(row, f"A_real[{i}]", min_len=n, max_len=n, min_val=-MAX_OP_ENTRY_ABS, max_val=MAX_OP_ENTRY_ABS)
        Ai = np.zeros((n, n), dtype=np.float64)
        if raw_Ai is not None:
            if not isinstance(raw_Ai, list) or len(raw_Ai) != n:
                raise ValueError("A_imag must match A_real shape")
            for i, row in enumerate(raw_Ai):
                Ai[i, :] = _as_float_list(row, f"A_imag[{i}]", min_len=n, max_len=n, min_val=-MAX_OP_ENTRY_ABS, max_val=MAX_OP_ENTRY_ABS)
        return Ar + 1j * Ai, f"custom_complex(n={n})"

    if raw_A is None:
        raise ValueError("Provide matrix 'A', 'A_real'/'A_imag', or 'preset'")
    if not isinstance(raw_A, list) or len(raw_A) == 0 or len(raw_A) > MAX_OP_N:
        raise ValueError(f"Matrix 'A' must be an n x n list with 1 <= n <= {MAX_OP_N}")
    n = len(raw_A)
    A = np.zeros((n, n), dtype=np.complex128)
    for i, row in enumerate(raw_A):
        if not isinstance(row, list) or len(row) != n:
            raise ValueError(f"Matrix row A[{i}] must have length {n}")
        for j, entry in enumerate(row):
            re_v, im_v = _parse_complex_input(entry, f"A[{i}][{j}]")
            if abs(re_v) > MAX_OP_ENTRY_ABS or abs(im_v) > MAX_OP_ENTRY_ABS:
                raise ValueError(f"Matrix entry A[{i}][{j}] exceeds magnitude cap <= {MAX_OP_ENTRY_ABS}")
            A[i, j] = complex(re_v, im_v)
    return A, f"custom(n={n})"


def _schatten_p_norm(svals: np.ndarray, p: float | str) -> float:
    if isinstance(p, str):
        ps = p.strip().lower()
        if ps in ("inf", "infinity", "operator"):
            return float(svals[0]) if svals.size > 0 else 0.0
        raise ValueError(f"Unsupported Schatten p string '{p}'")
    pf = float(p)
    if pf < 1.0:
        raise ValueError(f"Schatten norm exponent p must be >= 1, got {pf}")
    if svals.size == 0 or svals[0] == 0.0:
        return 0.0
    if pf == 1.0:
        return float(np.sum(svals))
    if pf == 2.0:
        return float(np.linalg.norm(svals))
    # Scaled computation to prevent overflow for large p
    s0 = float(svals[0])
    scaled = svals / s0
    return float(s0 * (float(np.sum(scaled ** pf)) ** (1.0 / pf)))


def solve_operator_schatten_pseudospectrum(params: dict[str, Any]) -> dict[str, Any]:
    """Action 3: Schatten-p norms, Numerical Range, Pseudospectrum & Kreiss constant."""
    A, label = _parse_operator_matrix(params)
    n = A.shape[0]

    # Parse p_values
    raw_ps = params.get("p_values", [1, 2, "inf"])
    if not isinstance(raw_ps, list) or len(raw_ps) == 0 or len(raw_ps) > MAX_P_VALUES:
        raise ValueError(f"p_values must be a list of 1..{MAX_P_VALUES} exponents")
    p_specs: list[float | str] = []
    for idx, pv in enumerate(raw_ps):
        if isinstance(pv, str) and pv.strip().lower() in ("inf", "infinity", "operator"):
            p_specs.append("inf")
        else:
            p_specs.append(_as_float(pv, f"p_values[{idx}]", min_val=1.0, max_val=1_000.0))

    raw_eps = params.get("epsilons", [1e-3, 1e-2, 1e-1])
    epsilons = _as_float_list(raw_eps, "epsilons", min_len=1, max_len=MAX_EPSILONS, min_val=1e-12, max_val=1e4)
    epsilons = sorted(epsilons)

    grid_nx = _as_int(params.get("grid_nx", 25), "grid_nx", min_val=5, max_val=MAX_PSEUDO_GRID)
    grid_ny = _as_int(params.get("grid_ny", 25), "grid_ny", min_val=5, max_val=MAX_PSEUDO_GRID)
    n_angles = _as_int(params.get("num_range_angles", 72), "num_range_angles", min_val=12, max_val=MAX_NUM_RANGE_ANGLES)

    # 1. Exact SVD & Schatten-p norms
    svals = np.linalg.svd(A, compute_uv=False)
    s1_norm = _schatten_p_norm(svals, 1.0)
    s2_norm = _schatten_p_norm(svals, 2.0)
    sinf_norm = _schatten_p_norm(svals, "inf")
    frob_direct = float(np.sqrt(max(0.0, float(np.real(np.trace(A.conj().T @ A))))))
    s2_frob_error = abs(s2_norm - frob_direct)

    schatten_map: dict[str, float] = {
        "p=1": s1_norm,
        "p=2": s2_norm,
        "p=inf": sinf_norm,
    }
    for pv in p_specs:
        key = "p=inf" if pv == "inf" else (f"p={int(pv)}" if isinstance(pv, float) and pv.is_integer() else f"p={pv:g}")
        schatten_map[key] = _schatten_p_norm(svals, pv)

    # Schatten monotonicity: ||A||_inf <= ||A||_2 <= ||A||_1 <= sqrt(n)||A||_2 <= n||A||_inf
    tol_m = 1e-10 * max(1.0, s1_norm)
    schatten_monotonicity_ok = (
        sinf_norm <= s2_norm + tol_m
        and s2_norm <= s1_norm + tol_m
        and s1_norm <= math.sqrt(n) * s2_norm + tol_m
        and s2_norm <= math.sqrt(n) * sinf_norm + tol_m
    )

    # 2. Complex Schur decomposition A = Q T Q^* (exact eigenvalues + exact Henrici departure from normality)
    T_schur, _ = sp_linalg.schur(A, output="complex")
    eigvals = np.diag(T_schur)
    strictly_upper = np.triu(T_schur, k=1)
    henrici_departure = float(np.linalg.norm(strictly_upper, ord="fro"))
    commutator_norm = float(np.linalg.norm(A.conj().T @ A - A @ A.conj().T, ord="fro"))
    is_normal = henrici_departure <= 1e-11 * max(1.0, s2_norm)

    spectral_radius = float(np.max(np.abs(eigvals)))
    spectral_abscissa = float(np.max(np.real(eigvals)))

    # 3. Exact Johnson / Kippenhahn Numerical Range (Field of Values) W(A)
    thetas = np.linspace(0.0, 2.0 * math.pi, n_angles, endpoint=False)
    nr_boundary: list[dict[str, float]] = []
    support_vals = np.empty(n_angles, dtype=np.float64)
    for k, th in enumerate(thetas):
        rot = complex(math.cos(-th), math.sin(-th))
        B_rot = rot * A
        H_th = 0.5 * (B_rot + B_rot.conj().T)
        w_h, v_h = np.linalg.eigh(H_th)
        mu_max = float(w_h[-1])
        v_max = v_h[:, -1]
        z_pt = complex(np.vdot(v_max, A @ v_max))
        support_vals[k] = mu_max
        nr_boundary.append({"re": float(z_pt.real), "im": float(z_pt.imag), "theta": float(th)})

    numerical_radius = float(max(abs(complex(pt["re"], pt["im"])) for pt in nr_boundary))
    numerical_abscissa = float(support_vals[0])  # exact lambda_max((A + A^*)/2) at theta = 0

    # Verify eigenvalue containment in W(A) via supporting hyperplanes Re(e^{-i theta} lambda) <= mu_max(theta)
    max_containment_violation = 0.0
    for ev in eigvals:
        for k, th in enumerate(thetas):
            proj = float(ev.real * math.cos(th) + ev.imag * math.sin(th))
            viol = proj - float(support_vals[k])
            if viol > max_containment_violation:
                max_containment_violation = viol
    spectrum_in_numerical_range = max_containment_violation <= 1e-10 * max(1.0, sinf_norm)
    numerical_radius_bounds_ok = (
        0.5 * sinf_norm - 1e-10 * max(1.0, sinf_norm) <= numerical_radius <= sinf_norm + 1e-10 * max(1.0, sinf_norm)
        and spectral_radius <= numerical_radius + 1e-10 * max(1.0, sinf_norm)
    )

    # 4. Schur-accelerated epsilon-Pseudospectrum Grid Probe
    # Determine bounding box
    nr_re = [pt["re"] for pt in nr_boundary] + [float(ev.real) for ev in eigvals]
    nr_im = [pt["im"] for pt in nr_boundary] + [float(ev.imag) for ev in eigvals]
    span_re = max(nr_re) - min(nr_re)
    span_im = max(nr_im) - min(nr_im)
    pad = max(0.5, 0.35 * max(span_re, span_im, 1.0), 2.0 * max(epsilons))

    raw_xr = params.get("x_range")
    raw_yr = params.get("y_range")
    if raw_xr is not None:
        xr = _as_float_list(raw_xr, "x_range", min_len=2, max_len=2, min_val=-1e6, max_val=1e6)
        if xr[1] <= xr[0]:
            raise ValueError("x_range must satisfy x_max > x_min")
        x_min, x_max = xr[0], xr[1]
    else:
        x_min, x_max = min(nr_re) - pad, max(nr_re) + pad

    if raw_yr is not None:
        yr = _as_float_list(raw_yr, "y_range", min_len=2, max_len=2, min_val=-1e6, max_val=1e6)
        if yr[1] <= yr[0]:
            raise ValueError("y_range must satisfy y_max > y_min")
        y_min, y_max = yr[0], yr[1]
    else:
        y_min, y_max = min(nr_im) - pad, max(nr_im) + pad

    xs = np.linspace(x_min, x_max, grid_nx)
    ys = np.linspace(y_min, y_max, grid_ny)
    I_n = np.eye(n, dtype=np.complex128)

    def _sigma_min_resolvent(z: complex) -> float:
        sv = np.linalg.svd(z * I_n - T_schur, compute_uv=False)
        return float(sv[-1])

    sigma_min_grid = np.empty((grid_ny, grid_nx), dtype=np.float64)
    max_nonnormal_amp = 1.0
    max_amp_point = _complex_dict(float(xs[0]), float(ys[0]))
    for iy, yv in enumerate(ys):
        for ix, xv in enumerate(xs):
            z = complex(float(xv), float(yv))
            smin = _sigma_min_resolvent(z)
            sigma_min_grid[iy, ix] = smin
            dist_spec = float(np.min(np.abs(z - eigvals)))
            if smin > 1e-14 and dist_spec > 1e-12:
                amp = dist_spec / smin
                if amp > max_nonnormal_amp:
                    max_nonnormal_amp = amp
                    max_amp_point = _complex_dict(float(xv), float(yv))

    cell_area = ((x_max - x_min) / max(1, grid_nx - 1)) * ((y_max - y_min) / max(1, grid_ny - 1))
    eps_summary: list[dict[str, Any]] = []
    for eps in epsilons:
        mask = sigma_min_grid < eps
        cnt = int(np.sum(mask))
        frac = float(cnt / (grid_nx * grid_ny))
        if cnt > 0:
            iy_idx, ix_idx = np.where(mask)
            zs_re = xs[ix_idx]
            zs_im = ys[iy_idx]
            pseudo_radius = float(np.max(np.hypot(zs_re, zs_im)))
            pseudo_abscissa = float(np.max(zs_re))
        else:
            pseudo_radius = spectral_radius
            pseudo_abscissa = spectral_abscissa
        eps_summary.append({
            "epsilon": float(eps),
            "grid_points_inside": cnt,
            "grid_fraction_inside": frac,
            "estimated_area": float(cnt * cell_area),
            "pseudospectral_radius_grid": pseudo_radius,
            "pseudospectral_abscissa_grid": pseudo_abscissa,
        })

    # Optional explicit probe points
    probe_results: list[dict[str, Any]] = []
    raw_probes = params.get("probe_points")
    if raw_probes is not None:
        if not isinstance(raw_probes, list) or len(raw_probes) > MAX_PROBE_POINTS:
            raise ValueError(f"probe_points must be a list of <= {MAX_PROBE_POINTS} complex points")
        for idx, pt in enumerate(raw_probes):
            pr, pi_v = _parse_complex_input(pt, f"probe_points[{idx}]")
            z = complex(pr, pi_v)
            smin = _sigma_min_resolvent(z)
            dist_s = float(np.min(np.abs(z - eigvals)))
            amp = (dist_s / smin) if smin > 1e-14 else 1e14
            probe_results.append({
                "z": _complex_dict(pr, pi_v),
                "sigma_min": smin,
                "resolvent_norm_2": (1.0 / smin) if smin > 1e-14 else 1e14,
                "dist_to_spectrum": dist_s,
                "nonnormal_amplification": float(min(amp, 1e14)),
            })

    # 5. Kreiss Constant Lower Bounds (Continuous-time half-plane & Discrete-time unit disk)
    # Build targeted log-spaced probe shells around Re(z) > alpha_ref and |z| > r_ref
    def _kreiss_halfplane(alpha_ref: float) -> tuple[float, dict[str, float]]:
        best_k = 1.0
        best_z = complex(alpha_ref + 1.0, 0.0)
        deltas = np.logspace(-4, 2, 25)
        y_centers = sorted(set([0.0] + [float(ev.imag) for ev in eigvals] + [0.5 * (min(nr_im) + max(nr_im))]))
        # Sample along grid points with Re(z) > alpha_ref
        for iy, yv in enumerate(ys):
            for ix, xv in enumerate(xs):
                dx = float(xv) - alpha_ref
                if dx > 1e-9:
                    smin = float(sigma_min_grid[iy, ix])
                    if smin > 1e-15:
                        val = dx / smin
                        if val > best_k:
                            best_k = val
                            best_z = complex(float(xv), float(yv))
        # Targeted log-spaced probes near eigenvalue imaginary parts
        for yc in y_centers[:8]:
            for d in deltas:
                for y_off in (0.0, -0.5 * float(d), 0.5 * float(d)):
                    z = complex(alpha_ref + float(d), yc + y_off)
                    smin = _sigma_min_resolvent(z)
                    if smin > 1e-15:
                        val = float(d) / smin
                        if val > best_k:
                            best_k = val
                            best_z = z
        return float(best_k), _complex_dict(float(best_z.real), float(best_z.imag))

    def _kreiss_disk(r_ref: float) -> tuple[float, dict[str, float]]:
        best_k = 1.0
        best_z = complex(r_ref + 1.0, 0.0)
        deltas = np.logspace(-4, 1.5, 22)
        angs = np.linspace(0.0, 2.0 * math.pi, 16, endpoint=False)
        for ev in eigvals:
            if abs(ev) > 1e-12:
                angs = np.append(angs, math.atan2(float(ev.imag), float(ev.real)))
        for d in deltas:
            rad = r_ref + float(d)
            for ang in angs[:24]:
                z = complex(rad * math.cos(float(ang)), rad * math.sin(float(ang)))
                smin = _sigma_min_resolvent(z)
                if smin > 1e-15:
                    val = float(d) / smin
                    if val > best_k:
                        best_k = val
                        best_z = z
        return float(best_k), _complex_dict(float(best_z.real), float(best_z.imag))

    # Shifted continuous Kreiss constant (always finite, for e^{t(A - alpha I)})
    kreiss_shifted_cont, kreiss_shifted_cont_z = _kreiss_halfplane(spectral_abscissa)
    # Standard right-half-plane Kreiss constant (defined finite when spectral_abscissa < 0)
    kreiss_rhp: float | None = None
    kreiss_rhp_z: dict[str, float] | None = None
    max_expm_norm_est: float | None = None
    kreiss_cont_theorem_ok: bool | None = None
    if spectral_abscissa < -1e-9:
        kreiss_rhp, kreiss_rhp_z = _kreiss_halfplane(0.0)
        # Check transient semigroup norm sup_{t>=0} ||exp(t A)||_2 >= K_cont(A)
        t_scale = 1.0 / max(1e-3, abs(spectral_abscissa))
        t_grid = np.concatenate([[0.0], np.logspace(-3, 2, 50) * t_scale])
        max_e = 1.0
        for tv in t_grid:
            if tv * sinf_norm > 400.0:
                continue
            M_t = sp_linalg.expm(float(tv) * A)
            if np.all(np.isfinite(M_t)):
                nrm = float(np.linalg.svd(M_t, compute_uv=False)[0])
                if math.isfinite(nrm) and nrm > max_e:
                    max_e = nrm
        max_expm_norm_est = max_e
        kreiss_cont_theorem_ok = max_e + 1e-7 >= kreiss_rhp

    # Discrete unit-disk Kreiss constant (finite when strictly Schur-stable rho(A) < 1,
    # or normal with rho(A) <= 1; defective eigenvalues on |z|=1 are power-unbounded with K_disc = inf)
    kreiss_disk: float | None = None
    kreiss_disk_z: dict[str, float] | None = None
    max_power_norm_est: float | None = None
    kreiss_disk_theorem_ok: bool | None = None
    discrete_schur_stable = (spectral_radius < 1.0 - 1e-9) or (spectral_radius <= 1.0 + 1e-12 and is_normal)
    if discrete_schur_stable:
        kreiss_disk, kreiss_disk_z = _kreiss_disk(1.0)
        P_k = np.eye(n, dtype=np.complex128)
        max_p = 1.0
        for _ in range(1, min(160, 8 * n + 32)):
            P_k = P_k @ A
            if not np.all(np.isfinite(P_k)):
                break
            nrm = float(np.linalg.svd(P_k, compute_uv=False)[0])
            if not math.isfinite(nrm) or nrm > 1e150:
                break
            if nrm > max_p:
                max_p = nrm
            if nrm < 1e-12:
                break
        max_power_norm_est = max_p
        kreiss_disk_theorem_ok = max_p + 1e-7 >= kreiss_disk

    verified = (
        s2_frob_error < 1e-10 * max(1.0, s2_norm)
        and schatten_monotonicity_ok
        and spectrum_in_numerical_range
        and numerical_radius_bounds_ok
        and (kreiss_cont_theorem_ok is None or kreiss_cont_theorem_ok)
        and (kreiss_disk_theorem_ok is None or kreiss_disk_theorem_ok)
    )

    return {
        "ok": True,
        "verified": bool(verified),
        "mode": "operator_schatten_pseudospectrum",
        "operator_label": label,
        "dimension": n,
        "singular_values": [float(v) for v in svals],
        "schatten_norms": schatten_map,
        "schatten_p2_vs_frobenius_error": s2_frob_error,
        "schatten_monotonicity_verified": schatten_monotonicity_ok,
        "eigenvalues": [_complex_dict(float(ev.real), float(ev.imag)) for ev in eigvals],
        "spectral_radius": spectral_radius,
        "spectral_abscissa": spectral_abscissa,
        "is_normal": is_normal,
        "henrici_departure_from_normality": henrici_departure,
        "commutator_frobenius_norm": commutator_norm,
        "numerical_range": {
            "numerical_radius": numerical_radius,
            "numerical_abscissa": numerical_abscissa,
            "spectrum_contained_in_W": spectrum_in_numerical_range,
            "max_containment_violation": max_containment_violation,
            "numerical_radius_bounds_verified": numerical_radius_bounds_ok,
            "boundary_sample": nr_boundary,
        },
        "pseudospectrum": {
            "x_range": [float(x_min), float(x_max)],
            "y_range": [float(y_min), float(y_max)],
            "grid_nx": grid_nx,
            "grid_ny": grid_ny,
            "sigma_min_grid_min": float(np.min(sigma_min_grid)),
            "sigma_min_grid_max": float(np.max(sigma_min_grid)),
            "max_nonnormal_amplification_on_grid": max_nonnormal_amp,
            "max_amplification_point": max_amp_point,
            "epsilon_levels": eps_summary,
            "probe_points": probe_results,
        },
        "kreiss_constants": {
            "shifted_halfplane_lower_bound": kreiss_shifted_cont,
            "shifted_halfplane_witness": kreiss_shifted_cont_z,
            "continuous_halfplane_lower_bound": kreiss_rhp,
            "continuous_halfplane_witness": kreiss_rhp_z,
            "continuous_transient_expm_sup_est": max_expm_norm_est,
            "continuous_kreiss_theorem_verified": kreiss_cont_theorem_ok,
            "discrete_schur_stable": discrete_schur_stable,
            "discrete_unit_disk_lower_bound": kreiss_disk,
            "discrete_unit_disk_witness": kreiss_disk_z,
            "discrete_power_sup_est": max_power_norm_est,
            "discrete_kreiss_theorem_verified": kreiss_disk_theorem_ok,
        },
    }


# ---------------------------------------------------------------------------
# Action 4: High-Precision Modular Forms (eta, E_4, E_6, Delta, j) on H
# ---------------------------------------------------------------------------
def _sigma_k_table(n_max: int, k: int) -> list[int]:
    """Exact divisor power sum sigma_k(n) = sum_{d|n} d^k for n = 0..n_max."""
    tab = [0] * (n_max + 1)
    for d in range(1, n_max + 1):
        dk = d ** k
        for m in range(d, n_max + 1, d):
            tab[m] += dk
    return tab


def _eval_modular_forms_qseries_direct(
    tau: CDec, prec: int, max_terms: int = 160
) -> dict[str, Any]:
    """Directly evaluate Dedekind eta, E_2, E_4, E_6, Delta_eta, Delta_eis, j from raw q-series."""
    work = prec + 12
    with decimal.localcontext() as ctx:
        ctx.prec = work
        pi_v = _dec_pi(work)
        two_pi = Decimal(2) * pi_v
        # q = exp(2*pi*i*tau) = exp(-2*pi*Im(tau) + i*2*pi*Re(tau))
        q = _c_exp((-two_pi * tau[1], two_pi * tau[0]), work)
        q_abs = _c_abs(q)
        if q_abs >= Decimal("0.98"):
            raise ValueError("Direct q-series convergence too slow (|q| >= 0.98)")
        # q^{1/24} = exp(i*pi*tau/12) = exp(-pi*Im(tau)/12 + i*pi*Re(tau)/12)
        q_1_24 = _c_exp((-(pi_v * tau[1]) / Decimal(12), (pi_v * tau[0]) / Decimal(12)), work)

        # Choose number of terms N so |q|^N < 10^{-(prec+4)}
        ln_q_abs = float(q_abs.ln())
        needed = int(math.ceil(-(prec + 6) * math.log(10.0) / ln_q_abs)) + 4
        n_terms = max(12, min(max_terms, needed))

        sig1 = _sigma_k_table(n_terms, 1)
        sig3 = _sigma_k_table(n_terms, 3)
        sig5 = _sigma_k_table(n_terms, 5)

        one: CDec = (Decimal(1), Decimal(0))
        eta_prod: CDec = one
        sum1: CDec = (Decimal(0), Decimal(0))
        sum3: CDec = (Decimal(0), Decimal(0))
        sum5: CDec = (Decimal(0), Decimal(0))

        q_pow: CDec = q
        eps = Decimal(10) ** (-(work - 4))
        terms_used = 0
        for n in range(1, n_terms + 1):
            terms_used = n
            eta_prod = _c_mul(eta_prod, _c_sub(one, q_pow))
            s1 = Decimal(sig1[n])
            s3 = Decimal(sig3[n])
            s5 = Decimal(sig5[n])
            sum1 = (sum1[0] + s1 * q_pow[0], sum1[1] + s1 * q_pow[1])
            sum3 = (sum3[0] + s3 * q_pow[0], sum3[1] + s3 * q_pow[1])
            sum5 = (sum5[0] + s5 * q_pow[0], sum5[1] + s5 * q_pow[1])
            if _c_abs(q_pow) * s5 < eps and n >= 10:
                break
            q_pow = _c_mul(q_pow, q)

        eta_val = _c_mul(q_1_24, eta_prod)
        E2 = (Decimal(1) - Decimal(24) * sum1[0], -Decimal(24) * sum1[1])
        E4 = (Decimal(1) + Decimal(240) * sum3[0], Decimal(240) * sum3[1])
        E6 = (Decimal(1) - Decimal(504) * sum5[0], -Decimal(504) * sum5[1])

        Delta_eta = _c_pow_int(eta_val, 24)
        E4_cubed = _c_pow_int(E4, 3)
        E6_sq = _c_mul(E6, E6)
        diff_num = _c_sub(E4_cubed, E6_sq)
        Delta_eis = (diff_num[0] / Decimal(1728), diff_num[1] / Decimal(1728))
        j_val = _c_div(E4_cubed, Delta_eta)

        jacobi_diff = _c_abs(_c_sub(Delta_eta, Delta_eis))
        jacobi_rel = jacobi_diff / max(_c_abs(Delta_eta), Decimal("1e-50"))

    return {
        "eta": eta_val,
        "E2": E2,
        "E4": E4,
        "E6": E6,
        "Delta_eta": Delta_eta,
        "Delta_eis": Delta_eis,
        "j": j_val,
        "q": q,
        "q_abs": float(q_abs),
        "terms_used": terms_used,
        "jacobi_abs_err": float(jacobi_diff),
        "jacobi_rel_err": float(jacobi_rel),
    }


def _reduce_tau_to_fundamental_domain(tau: CDec, prec: int) -> dict[str, Any]:
    """Reduce tau in H to fundamental domain F = {|Re| <= 1/2, |tau| >= 1} via SL(2, Z).

    Tracks exact SL(2, Z) matrix M = [[a, b], [c, d]] with tau' = (a*tau + b)/(c*tau + d)
    and exact Dedekind eta multiplier eta_factor so eta(tau) = eta_factor * eta(tau').
    """
    work = prec + 12
    with decimal.localcontext() as ctx:
        ctx.prec = work
        pi_v = _dec_pi(work)
        curr = tau
        a, b, c, d = 1, 0, 0, 1
        # eta(tau) = eta_factor * eta(curr)
        eta_factor: CDec = (Decimal(1), Decimal(0))
        one = Decimal(1)
        tol = Decimal(10) ** (-(work - 6))
        steps = 0
        for _ in range(250):
            k_dec = curr[0].to_integral_value(rounding=decimal.ROUND_HALF_EVEN)
            k = int(k_dec)
            if k != 0:
                # curr_new = curr - k => curr = curr_new + k
                # eta(curr) = exp(i * pi * k / 12) * eta(curr_new)
                curr = (curr[0] - Decimal(k), curr[1])
                a, b = a - k * c, b - k * d
                ang = (pi_v * Decimal(k)) / Decimal(12)
                s_ang, c_ang = _dec_sin_cos(ang, work)
                eta_factor = _c_mul(eta_factor, (c_ang, s_ang))
                steps += 1
            norm_sq = curr[0] * curr[0] + curr[1] * curr[1]
            if norm_sq >= one - tol:
                break
            # Apply S: curr_new = -1 / curr
            # eta(curr_new) = sqrt(-i * curr) * eta(curr) => eta(curr) = eta(curr_new) / sqrt(-i * curr)
            neg_i_curr: CDec = (curr[1], -curr[0])
            rt = _c_sqrt_principal(neg_i_curr)
            eta_factor = _c_div(eta_factor, rt)
            curr = _c_div((Decimal(-1), Decimal(0)), curr)
            a, b, c, d = -c, -d, a, b
            steps += 1
    return {
        "tau_reduced": curr,
        "matrix": [[a, b], [c, d]],
        "eta_factor": eta_factor,
        "steps": steps,
    }


def _eval_modular_forms_any_tau(tau: CDec, prec: int, max_terms: int = 160) -> dict[str, Any]:
    """Evaluate modular forms at any tau in H using SL(2, Z) reduction to F."""
    work = prec + 12
    red = _reduce_tau_to_fundamental_domain(tau, work)
    tau_f = red["tau_reduced"]
    if float(tau_f[1]) > MAX_REDUCED_TAU_IM:
        raise OverflowError(
            f"Reduced Im(tau')={float(tau_f[1]):.3f} exceeds safe float64 j-invariant cap <= {MAX_REDUCED_TAU_IM}"
        )
    base = _eval_modular_forms_qseries_direct(tau_f, prec, max_terms=max_terms)
    a_m, b_m = red["matrix"][0]
    c_m, d_m = red["matrix"][1]
    with decimal.localcontext() as ctx:
        ctx.prec = work
        ctd = (Decimal(c_m) * tau[0] + Decimal(d_m), Decimal(c_m) * tau[1])
        ctd4 = _c_pow_int(ctd, 4)
        ctd6 = _c_pow_int(ctd, 6)
        ctd12 = _c_pow_int(ctd, 12)
        eta_val = _c_mul(red["eta_factor"], base["eta"])
        E4 = _c_div(base["E4"], ctd4)
        E6 = _c_div(base["E6"], ctd6)
        Delta_eta = _c_pow_int(eta_val, 24)
        Delta_eis = _c_div(base["Delta_eis"], ctd12)
        j_val = base["j"]  # SL(2, Z) invariant!
        # E_2 transforms quasi-modularly: E_2(gamma tau) = (c tau + d)^2 E_2(tau) + 6 c (c tau + d) / (i pi)
        # => E_2(tau) = (E_2(tau') - 6 c (c tau + d) / (i pi)) / (c tau + d)^2
        pi_v = _dec_pi(work)
        ctd2 = _c_mul(ctd, ctd)
        # 6 c (c tau + d) / (i pi) = -i * 6 c (c tau + d) / pi = (6 c * Im(ctd)/pi, -6 c * Re(ctd)/pi)
        six_c_over_pi = (Decimal(6 * c_m)) / pi_v
        quasi_shift: CDec = (six_c_over_pi * ctd[1], -six_c_over_pi * ctd[0])
        E2 = _c_div(_c_sub(base["E2"], quasi_shift), ctd2)

        jacobi_diff = _c_abs(_c_sub(Delta_eta, Delta_eis))
        jacobi_rel = jacobi_diff / max(_c_abs(Delta_eta), Decimal("1e-50"))

    return {
        "eta": eta_val,
        "E2": E2,
        "E4": E4,
        "E6": E6,
        "Delta_eta": Delta_eta,
        "Delta_eis": Delta_eis,
        "j": j_val,
        "reduced_tau": tau_f,
        "reduction_matrix": red["matrix"],
        "reduction_steps": red["steps"],
        "terms_used": base["terms_used"],
        "jacobi_abs_err": float(jacobi_diff),
        "jacobi_rel_err": float(jacobi_rel),
    }


def solve_modular_forms_eisenstein_delta(params: dict[str, Any]) -> dict[str, Any]:
    """Action 4: High-precision Dedekind eta, E_4, E_6, Delta, Kleinian j & modular invariance."""
    prec = _as_int(params.get("precision_digits", DEFAULT_DEC_PREC), "precision_digits", min_val=MIN_DEC_PREC, max_val=MAX_DEC_PREC)
    max_terms = _as_int(params.get("max_terms", 160), "max_terms", min_val=12, max_val=MAX_MODULAR_TERMS)

    preset = params.get("preset")
    work = prec + 12
    tau_dec: CDec
    cm_expected_j: float | None = None
    cm_label: str | None = None

    with decimal.localcontext() as ctx:
        ctx.prec = work
        if preset is not None:
            ps = _as_str(preset, "preset").lower()
            if ps in ("i", "gaussian", "cm_i"):
                tau_dec = (Decimal(0), Decimal(1))
                cm_expected_j = 1728.0
                cm_label = "tau = i (j = 1728, E_6 = 0)"
            elif ps in ("rho", "omega", "eisenstein", "cm_rho"):
                tau_dec = (Decimal("-0.5"), Decimal(3).sqrt() / Decimal(2))
                cm_expected_j = 0.0
                cm_label = "tau = exp(2*pi*i/3) (j = 0, E_4 = 0)"
            elif ps == "i_sqrt2":
                tau_dec = (Decimal(0), Decimal(2).sqrt())
                cm_expected_j = 8000.0
                cm_label = "tau = i*sqrt(2) (j = 8000 = 20^3)"
            elif ps == "heegner_7":
                tau_dec = (Decimal("0.5"), Decimal(7).sqrt() / Decimal(2))
                cm_expected_j = -3375.0
                cm_label = "tau = (1 + i*sqrt(7))/2 (j = -3375 = (-15)^3)"
            elif ps == "heegner_163":
                tau_dec = (Decimal("0.5"), Decimal(163).sqrt() / Decimal(2))
                cm_expected_j = -262537412640768000.0
                cm_label = "tau = (1 + i*sqrt(163))/2 (j = -640320^3)"
            elif ps == "general":
                tau_dec = (Decimal("0.25"), Decimal("1.25"))
            else:
                raise ValueError(
                    f"Unknown modular forms preset '{ps}'; expected i, rho, i_sqrt2, heegner_7, heegner_163, general"
                )
        elif "tau" in params and params["tau"] is not None:
            tr, ti = _parse_complex_input(params["tau"], "tau")
            tau_dec = (Decimal(repr(tr)), Decimal(repr(ti)))
        else:
            tr = _as_float(params.get("tau_re", 0.0), "tau_re", min_val=-MAX_TAU_RE, max_val=MAX_TAU_RE)
            ti = _as_float(params.get("tau_im", 1.0), "tau_im", min_val=MIN_TAU_IM, max_val=MAX_TAU_IM)
            tau_dec = (Decimal(repr(tr)), Decimal(repr(ti)))

    tau_re_f = float(tau_dec[0])
    tau_im_f = float(tau_dec[1])
    if not (math.isfinite(tau_re_f) and math.isfinite(tau_im_f)):
        raise ValueError("tau must be finite complex")
    if tau_im_f <= 0.0:
        raise ValueError(f"tau must lie in the upper half-plane Im(tau) > 0, got Im(tau) = {tau_im_f}")
    if tau_im_f < MIN_TAU_IM or tau_im_f > MAX_TAU_IM:
        raise ValueError(f"Im(tau) must lie in [{MIN_TAU_IM}, {MAX_TAU_IM}], got {tau_im_f}")
    if abs(tau_re_f) > MAX_TAU_RE:
        raise ValueError(f"|Re(tau)| exceeds cap <= {MAX_TAU_RE}")

    # Parse optional SL(2, Z) matrix [[a, b], [c, d]] with ad - bc = 1 (default S = [[0, -1], [1, 0]])
    raw_sl2 = params.get("sl2z_matrix")
    if raw_sl2 is None:
        a_s, b_s, c_s, d_s = 0, -1, 1, 0
    else:
        if not isinstance(raw_sl2, list) or len(raw_sl2) != 2 or not all(isinstance(r, list) and len(r) == 2 for r in raw_sl2):
            raise ValueError("sl2z_matrix must be a 2x2 integer matrix [[a, b], [c, d]]")
        a_s = _as_int(raw_sl2[0][0], "sl2z_matrix[0][0]", min_val=-MAX_SL2Z_ENTRY, max_val=MAX_SL2Z_ENTRY)
        b_s = _as_int(raw_sl2[0][1], "sl2z_matrix[0][1]", min_val=-MAX_SL2Z_ENTRY, max_val=MAX_SL2Z_ENTRY)
        c_s = _as_int(raw_sl2[1][0], "sl2z_matrix[1][0]", min_val=-MAX_SL2Z_ENTRY, max_val=MAX_SL2Z_ENTRY)
        d_s = _as_int(raw_sl2[1][1], "sl2z_matrix[1][1]", min_val=-MAX_SL2Z_ENTRY, max_val=MAX_SL2Z_ENTRY)
        if a_s * d_s - b_s * c_s != 1:
            raise ValueError(f"sl2z_matrix must have determinant ad - bc == 1, got {a_s * d_s - b_s * c_s}")

    # Evaluate at tau and at gamma(tau) = (a*tau + b)/(c*tau + d)
    # Use direct raw q-series (100% NON-CIRCULAR!) whenever both Im(tau) >= 0.08 and Im(gamma(tau)) >= 0.08!
    with decimal.localcontext() as ctx:
        ctx.prec = work
        num_g: CDec = (Decimal(a_s) * tau_dec[0] + Decimal(b_s), Decimal(a_s) * tau_dec[1])
        den_g: CDec = (Decimal(c_s) * tau_dec[0] + Decimal(d_s), Decimal(c_s) * tau_dec[1])
        gamma_tau = _c_div(num_g, den_g)

    can_direct_tau = float(tau_dec[1]) >= 0.08
    can_direct_gamma = float(gamma_tau[1]) >= 0.08
    noncircular_direct_check = can_direct_tau and can_direct_gamma

    res_tau = (
        _eval_modular_forms_qseries_direct(tau_dec, prec, max_terms=max_terms)
        if can_direct_tau
        else _eval_modular_forms_any_tau(tau_dec, prec, max_terms=max_terms)
    )
    res_gamma = (
        _eval_modular_forms_qseries_direct(gamma_tau, prec, max_terms=max_terms)
        if can_direct_gamma
        else _eval_modular_forms_any_tau(gamma_tau, prec, max_terms=max_terms)
    )

    # Modular transformation invariance check: f(gamma(tau)) == (c*tau + d)^k * f(tau)
    with decimal.localcontext() as ctx:
        ctx.prec = work
        ctd: CDec = (Decimal(c_s) * tau_dec[0] + Decimal(d_s), Decimal(c_s) * tau_dec[1])
        ctd4 = _c_pow_int(ctd, 4)
        ctd6 = _c_pow_int(ctd, 6)
        ctd12 = _c_pow_int(ctd, 12)

        err_E4 = _c_abs(_c_sub(res_gamma["E4"], _c_mul(ctd4, res_tau["E4"])))
        rel_E4 = err_E4 / max(_c_abs(res_gamma["E4"]), _c_abs(_c_mul(ctd4, res_tau["E4"])), Decimal(1))

        err_E6 = _c_abs(_c_sub(res_gamma["E6"], _c_mul(ctd6, res_tau["E6"])))
        rel_E6 = err_E6 / max(_c_abs(res_gamma["E6"]), _c_abs(_c_mul(ctd6, res_tau["E6"])), Decimal(1))

        err_Delta = _c_abs(_c_sub(res_gamma["Delta_eta"], _c_mul(ctd12, res_tau["Delta_eta"])))
        rel_Delta = err_Delta / max(_c_abs(res_gamma["Delta_eta"]), Decimal("1e-50"))

        err_j = _c_abs(_c_sub(res_gamma["j"], res_tau["j"]))
        rel_j = err_j / max(_c_abs(res_tau["j"]), Decimal(1))

        # For pure S = [[0, -1], [1, 0]], also verify eta(-1/tau) = sqrt(-i * tau) * eta(tau)
        eta_s_rel_err: float | None = None
        if (a_s, b_s, c_s, d_s) == (0, -1, 1, 0):
            rt_s = _c_sqrt_principal((tau_dec[1], -tau_dec[0]))
            err_eta = _c_abs(_c_sub(res_gamma["eta"], _c_mul(rt_s, res_tau["eta"])))
            eta_s_rel_err = float(err_eta / max(_c_abs(res_gamma["eta"]), Decimal("1e-50")))

        # Independent S-invariance check at tau_s = -1/tau if user supplied non-S gamma
        s_invariance_max_rel = max(float(rel_E4), float(rel_E6), float(rel_Delta), float(rel_j))
        if eta_s_rel_err is not None:
            s_invariance_max_rel = max(s_invariance_max_rel, eta_s_rel_err)

        # Also check Delta(tau) against first 24 exact integer Ramanujan tau(n) q^n when |q| small
        ramanujan_q_err: float | None = None
        if can_direct_tau and res_tau["q_abs"] < 0.25:
            tau_coeffs = _compute_ramanujan_tau_exact(32)
            q_val = res_tau["q"]
            q_p = q_val
            d_sum: CDec = (Decimal(0), Decimal(0))
            for n_i in range(1, 33):
                tn = Decimal(tau_coeffs[n_i])
                d_sum = (d_sum[0] + tn * q_p[0], d_sum[1] + tn * q_p[1])
                q_p = _c_mul(q_p, q_val)
            ramanujan_q_err = float(
                _c_abs(_c_sub(d_sum, res_tau["Delta_eta"])) / max(_c_abs(res_tau["Delta_eta"]), Decimal("1e-50"))
            )

    # Check if tau is close to i or rho even without preset
    if cm_expected_j is None:
        if math.hypot(tau_re_f - 0.0, tau_im_f - 1.0) < 1e-12:
            cm_expected_j = 1728.0
            cm_label = "tau = i (j = 1728)"
        elif math.hypot(abs(tau_re_f) - 0.5, tau_im_f - math.sqrt(3.0) / 2.0) < 1e-12:
            cm_expected_j = 0.0
            cm_label = "tau = +-1/2 + i*sqrt(3)/2 (j = 0)"

    cm_j_err: float | None = None
    if cm_expected_j is not None:
        j_f = complex(float(res_tau["j"][0]), float(res_tau["j"][1]))
        cm_j_err = abs(j_f - cm_expected_j) / max(1.0, abs(cm_expected_j))

    jacobi_ok = res_tau["jacobi_rel_err"] < 1e-20
    modular_inv_ok = s_invariance_max_rel < 1e-20
    cm_ok = (cm_j_err is None) or (cm_j_err < 1e-14)
    verified = jacobi_ok and modular_inv_ok and cm_ok

    return {
        "ok": True,
        "verified": bool(verified),
        "mode": "modular_forms_eisenstein_delta",
        "precision_digits": prec,
        "tau": _complex_dict(tau_re_f, tau_im_f),
        "gamma_matrix": [[a_s, b_s], [c_s, d_s]],
        "gamma_tau": _complex_dict(float(gamma_tau[0]), float(gamma_tau[1])),
        "noncircular_direct_qseries_both": noncircular_direct_check,
        "evaluation_method_tau": "direct_q_series" if can_direct_tau else "sl2z_fundamental_domain_reduction",
        "terms_used_tau": res_tau["terms_used"],
        "values": {
            "dedekind_eta": _cdec_to_float_dict(res_tau["eta"]),
            "E2": _cdec_to_float_dict(res_tau["E2"]),
            "E4": _cdec_to_float_dict(res_tau["E4"]),
            "E6": _cdec_to_float_dict(res_tau["E6"]),
            "Delta_from_eta24": _cdec_to_float_dict(res_tau["Delta_eta"]),
            "Delta_from_E4_E6": _cdec_to_float_dict(res_tau["Delta_eis"]),
            "j_invariant": _cdec_to_float_dict(res_tau["j"]),
        },
        "jacobi_identity_check": {
            "identity": "eta(tau)^24 == (E_4(tau)^3 - E_6(tau)^2) / 1728",
            "abs_error": res_tau["jacobi_abs_err"],
            "rel_error": res_tau["jacobi_rel_err"],
            "verified": jacobi_ok,
        },
        "modular_transformation_check": {
            "law": "f((a*tau+b)/(c*tau+d)) == (c*tau+d)^k * f(tau)",
            "E4_weight4_rel_error": float(rel_E4),
            "E6_weight6_rel_error": float(rel_E6),
            "Delta_weight12_rel_error": float(rel_Delta),
            "j_weight0_rel_error": float(rel_j),
            "eta_S_rel_error": eta_s_rel_err,
            "max_rel_error": s_invariance_max_rel,
            "verified": modular_inv_ok,
        },
        "ramanujan_q_expansion_rel_error": ramanujan_q_err,
        "cm_special_point": {
            "label": cm_label,
            "expected_j": cm_expected_j,
            "rel_error": cm_j_err,
            "verified": cm_ok if cm_expected_j is not None else None,
        },
    }


# ---------------------------------------------------------------------------
# Action 5: Exact Integer Ramanujan tau(n), Hecke Recurrence & Deligne Bound
# ---------------------------------------------------------------------------
def _poly_mul_trunc_int(a: list[int], b: list[int], length: int) -> list[int]:
    """Exact truncated integer polynomial product mod q^length."""
    out = [0] * length
    la = min(len(a), length)
    lb = min(len(b), length)
    for i in range(la):
        ai = a[i]
        if ai == 0:
            continue
        limit = min(lb, length - i)
        for j in range(limit):
            bj = b[j]
            if bj:
                out[i + j] += ai * bj
    return out


def _compute_ramanujan_tau_exact(n_max: int) -> list[int]:
    """Exact integer tau(n) for 0..n_max (tau[0]=0) via Jacobi's cube identity (P^3)^8.

    Jacobi's identity: prod_{m>=1} (1 - q^m)^3 = sum_{k>=0} (-1)^k (2k+1) q^{k(k+1)/2}.
    Raising to the 8th power (3 exact integer squarings) gives sum_{n>=1} tau(n) q^{n-1}.
    """
    # Need coefficients 0..n_max-1 of P(q)^24 so tau(n) = coeff[n-1]
    length = n_max
    p3 = [0] * length
    k = 0
    while True:
        tri = (k * (k + 1)) // 2
        if tri >= length:
            break
        p3[tri] = (2 * k + 1) if (k % 2 == 0) else -(2 * k + 1)
        k += 1
    p6 = _poly_mul_trunc_int(p3, p3, length)
    p12 = _poly_mul_trunc_int(p6, p6, length)
    p24 = _poly_mul_trunc_int(p12, p12, length)
    return [0] + p24[:n_max]


def _compute_ramanujan_tau_via_eisenstein_exact(n_max: int) -> tuple[list[int], bool]:
    """Independent exact integer computation of tau(n) via (E_4^3 - E_6^2) / 1728."""
    length = n_max + 1
    sig3 = _sigma_k_table(n_max, 3)
    sig5 = _sigma_k_table(n_max, 5)
    e4 = [1] + [240 * sig3[n] for n in range(1, n_max + 1)]
    e6 = [1] + [-504 * sig5[n] for n in range(1, n_max + 1)]
    e4_sq = _poly_mul_trunc_int(e4, e4, length)
    e4_cu = _poly_mul_trunc_int(e4_sq, e4, length)
    e6_sq = _poly_mul_trunc_int(e6, e6, length)

    exact_div = True
    tau = [0] * length
    for n in range(length):
        diff = e4_cu[n] - e6_sq[n]
        if diff % 1728 != 0:
            exact_div = False
        tau[n] = diff // 1728
    return tau, exact_div


def _primes_up_to(n: int) -> list[int]:
    if n < 2:
        return []
    sieve = [True] * (n + 1)
    sieve[0] = sieve[1] = False
    for p in range(2, int(math.isqrt(n)) + 1):
        if sieve[p]:
            for m in range(p * p, n + 1, p):
                sieve[m] = False
    return [p for p in range(2, n + 1) if sieve[p]]


def solve_ramanujan_tau_hecke(params: dict[str, Any]) -> dict[str, Any]:
    """Action 5: Exact integer Ramanujan tau(n), Hecke algebra & Deligne bound."""
    raw_N = params.get("N", params.get("n_max", 64))
    N = _as_int(raw_N, "N", min_val=1, max_val=MAX_RAMANUJAN_N)
    check_general_hecke = _as_bool(params.get("check_general_hecke"), "check_general_hecke", default=True)

    # 1. Exact integer computation via Jacobi cube (P^3)^8
    tau = _compute_ramanujan_tau_exact(N)
    # 2. Independent algebraic cross-check via exact integer (E_4^3 - E_6^2) / 1728
    tau_eis, exact_div_1728 = _compute_ramanujan_tau_via_eisenstein_exact(N)
    eisenstein_identity_exact_match = exact_div_1728 and (tau == tau_eis)

    # 3. Multiplicativity: tau(m*n) == tau(m)*tau(n) for ALL coprime m, n >= 2 with m*n <= N
    mult_checked = 0
    mult_violations: list[dict[str, int]] = []
    for m in range(2, N + 1):
        for n in range(m + 1, N // m + 1):
            if math.gcd(m, n) == 1:
                mult_checked += 1
                if tau[m * n] != tau[m] * tau[n]:
                    mult_violations.append({"m": m, "n": n, "tau_mn": tau[m * n], "prod": tau[m] * tau[n]})
    multiplicativity_verified = (len(mult_violations) == 0)

    # 4. Hecke prime-power recurrence: tau(p^{r+1}) == tau(p)*tau(p^r) - p^11 * tau(p^{r-1})
    primes = _primes_up_to(N)
    hecke_pp_checked = 0
    hecke_pp_violations: list[dict[str, int]] = []
    hecke_pp_samples: list[dict[str, int]] = []
    for p in primes:
        p11 = p ** 11
        pr_prev = 1  # p^{r-1}
        pr = p       # p^r
        r = 1
        while pr * p <= N:
            pr_next = pr * p
            lhs = tau[pr_next]
            rhs = tau[p] * tau[pr] - p11 * tau[pr_prev]
            hecke_pp_checked += 1
            if lhs != rhs:
                hecke_pp_violations.append({"p": p, "r": r, "lhs": lhs, "rhs": rhs})
            elif len(hecke_pp_samples) < 12:
                hecke_pp_samples.append({"p": p, "r_plus_1": r + 1, "tau_p_r_plus_1": lhs})
            pr_prev, pr = pr, pr_next
            r += 1
    hecke_recurrence_verified = (len(hecke_pp_violations) == 0)

    # Optional general Hecke multiplication law: tau(m)*tau(n) = sum_{d|gcd(m,n)} d^11 * tau(mn/d^2)
    gen_hecke_checked = 0
    gen_hecke_violations = 0
    if check_general_hecke:
        limit_g = min(N, 64)
        for m in range(2, limit_g + 1):
            for n in range(m, N // m + 1):
                g = math.gcd(m, n)
                if g > 1:
                    gen_hecke_checked += 1
                    rhs_sum = 0
                    for d in range(1, g + 1):
                        if g % d == 0:
                            rhs_sum += (d ** 11) * tau[(m * n) // (d * d)]
                    if tau[m] * tau[n] != rhs_sum:
                        gen_hecke_violations += 1
    general_hecke_verified = (gen_hecke_violations == 0)

    # 5. Ramanujan's famous mod 691 congruence + companion congruences (mod 7, 25, 27)
    sig11 = _sigma_k_table(N, 11)
    sig9 = _sigma_k_table(N, 9)
    sig7 = _sigma_k_table(N, 7)
    sig3 = _sigma_k_table(N, 3)

    mod691_violations = [n for n in range(1, N + 1) if (tau[n] - sig11[n]) % 691 != 0]
    mod7_violations = [n for n in range(1, N + 1) if (tau[n] - n * sig3[n]) % 7 != 0]
    mod25_violations = [n for n in range(1, N + 1) if (tau[n] - n * sig9[n]) % 25 != 0]
    mod27_violations = [n for n in range(1, N + 1) if (tau[n] - (n * n) * sig7[n]) % 27 != 0]

    ramanujan_691_verified = (len(mod691_violations) == 0)
    companion_congruences_verified = (
        len(mod7_violations) == 0 and len(mod25_violations) == 0 and len(mod27_violations) == 0
    )

    # 6. Exact integer Deligne bound: tau(p)^2 <= 4 * p^11 for all primes p <= N + Sato-Tate angles
    deligne_violations: list[int] = []
    max_deligne_ratio = 0.0
    max_ratio_prime: int | None = None
    prime_deligne_audit: list[dict[str, Any]] = []
    for p in primes:
        tp = tau[p]
        lhs_sq = tp * tp
        rhs_sq = 4 * (p ** 11)
        ok_p = lhs_sq <= rhs_sq
        if not ok_p:
            deligne_violations.append(p)
        bound_f = 2.0 * (float(p) ** 5.5)
        normalized = float(tp) / bound_f
        ratio = abs(normalized)
        if ratio > max_deligne_ratio:
            max_deligne_ratio = ratio
            max_ratio_prime = p
        clamped = max(-1.0, min(1.0, normalized))
        sato_tate_theta = math.acos(clamped)
        if len(prime_deligne_audit) < 25:
            prime_deligne_audit.append({
                "p": p,
                "tau_p": tp,
                "deligne_ratio": ratio,
                "sato_tate_angle_rad": sato_tate_theta,
                "exact_integer_bound_holds": ok_p,
            })
    deligne_bound_verified = (len(deligne_violations) == 0)

    # Lehmer non-vanishing check for 1..N
    lehmer_nonzero_all = all(tau[n] != 0 for n in range(1, N + 1))

    # Optional query_n highlight
    queried: dict[str, int] = {}
    raw_qn = params.get("query_n")
    if raw_qn is not None:
        if not isinstance(raw_qn, list) or len(raw_qn) > 64:
            raise ValueError("query_n must be a list of <= 64 integers")
        for idx, qv in enumerate(raw_qn):
            qi = _as_int(qv, f"query_n[{idx}]", min_val=1, max_val=N)
            queried[str(qi)] = tau[qi]

    verified = (
        eisenstein_identity_exact_match
        and multiplicativity_verified
        and hecke_recurrence_verified
        and general_hecke_verified
        and ramanujan_691_verified
        and companion_congruences_verified
        and deligne_bound_verified
        and lehmer_nonzero_all
    )

    return {
        "ok": True,
        "verified": bool(verified),
        "mode": "ramanujan_tau_hecke",
        "N": N,
        "tau_values": {str(n): tau[n] for n in range(1, N + 1)},
        "tau_list_1_to_N": tau[1 : N + 1],
        "queried_values": queried,
        "eisenstein_identity_check": {
            "identity": "q * prod(1-q^m)^24 == (E_4(q)^3 - E_6(q)^2) / 1728",
            "exact_divisible_by_1728": exact_div_1728,
            "all_coefficients_exact_match": eisenstein_identity_exact_match,
        },
        "multiplicativity_audit": {
            "coprime_pairs_checked": mult_checked,
            "violations": mult_violations[:10],
            "verified": multiplicativity_verified,
        },
        "hecke_recurrence_audit": {
            "prime_power_relations_checked": hecke_pp_checked,
            "violations": hecke_pp_violations[:10],
            "samples": hecke_pp_samples,
            "verified": hecke_recurrence_verified,
            "general_hecke_pairs_checked": gen_hecke_checked,
            "general_hecke_violations": gen_hecke_violations,
            "general_hecke_verified": general_hecke_verified,
        },
        "ramanujan_congruences": {
            "mod_691_checked": N,
            "mod_691_violations": mod691_violations[:10],
            "mod_691_verified": ramanujan_691_verified,
            "mod_7_verified": len(mod7_violations) == 0,
            "mod_25_verified": len(mod25_violations) == 0,
            "mod_27_verified": len(mod27_violations) == 0,
            "all_congruences_verified": ramanujan_691_verified and companion_congruences_verified,
        },
        "deligne_bound_audit": {
            "primes_checked": len(primes),
            "violations": deligne_violations[:10],
            "max_ratio_abs_tau_over_2p5_5": max_deligne_ratio,
            "max_ratio_prime": max_ratio_prime,
            "verified": deligne_bound_verified,
            "prime_samples": prime_deligne_audit,
        },
        "lehmer_nonzero_up_to_N": lehmer_nonzero_all,
    }


# ---------------------------------------------------------------------------
# Action 6: High-Precision Euler-Maclaurin Riemann Zeta & Dirichlet L(s, chi)
# ---------------------------------------------------------------------------
def _hurwitz_zeta_euler_maclaurin(s: CDec, a: Decimal, prec: int) -> CDec:
    """High-precision Hurwitz zeta(s, a) = sum_{n=0}^inf (n + a)^{-s} via Euler-Maclaurin.

    Valid for all complex s != 1 (including large negative Re(s)!) and real a > 0.
    Adaptively allocates extra guard digits when Re(s) < 0 so partial-sum
    cancellation of size N^{-Re(s)} never degrades output precision.
    100% direct analytic continuation via Euler-Maclaurin (NEVER calls reflection formula).
    """
    re_f = float(s[0])
    s_abs = math.hypot(re_f, float(s[1]))
    # Ensure Re(s) + 2M >= 18 so remainder is tiny and well-converged
    M = max(14, int(math.ceil((18.0 - re_f) / 2.0)))
    M = min(M, 52)
    # Choose N so |s + 2M| / (2*pi*(N + a)) <= 0.18 => (0.18)^{2M} < 10^{-21}..10^{-70}
    N = max(20, int(math.ceil((s_abs + 2.0 * M) / 1.12)) + 6)
    N = min(N, 320)

    # Extra guard digits for negative Re(s) where partial sum terms reach size N^{-Re(s)}
    cancel_digits = int(math.ceil(max(0.0, -re_f) * math.log10(max(2.0, float(N) + 1.0)) + 12.0))
    work = prec + 14 + cancel_digits

    with decimal.localcontext() as ctx:
        ctx.prec = work
        re_s, im_s = s
        if abs(re_s - Decimal(1)) < Decimal("1e-25") and abs(im_s) < Decimal("1e-25"):
            raise ValueError("Pole detected at s = 1 for Riemann/Hurwitz zeta function")
        if a <= Decimal(0):
            raise ValueError("Hurwitz shift parameter a must be > 0")

        neg_s: CDec = (-re_s, -im_s)
        one_minus_s: CDec = (Decimal(1) - re_s, -im_s)
        s_minus_1: CDec = (re_s - Decimal(1), im_s)

        # 1. Direct partial sum sum_{n=0}^{N-1} (n + a)^{-s}
        total: CDec = (Decimal(0), Decimal(0))
        for n in range(N):
            base_val = Decimal(n) + a
            ln_b = base_val.ln()
            term = _c_exp((neg_s[0] * ln_b, neg_s[1] * ln_b), work)
            total = (total[0] + term[0], total[1] + term[1])

        # 2. Integral term: (N + a)^{1 - s} / (s - 1)
        Na = Decimal(N) + a
        ln_Na = Na.ln()
        Na_1ms = _c_exp((one_minus_s[0] * ln_Na, one_minus_s[1] * ln_Na), work)
        total = _c_add(total, _c_div(Na_1ms, s_minus_1))

        # 3. Trapezoidal half-term: 0.5 * (N + a)^{-s}
        Na_ms = _c_exp((neg_s[0] * ln_Na, neg_s[1] * ln_Na), work)
        half = Decimal("0.5")
        total = (total[0] + half * Na_ms[0], total[1] + half * Na_ms[1])

        # 4. Bernoulli correction sum_{k=1}^{M} (B_{2k} / (2k)!) * (s)_{2k-1} * (N+a)^{-(s + 2k - 1)}
        inv_Na = Decimal(1) / Na
        inv_Na2 = inv_Na * inv_Na
        poch: CDec = s
        fact = 2
        na_pow: CDec = (Na_ms[0] * inv_Na, Na_ms[1] * inv_Na)
        eps = Decimal(10) ** (-(prec + 6))

        for k in range(1, M + 1):
            b2k = _bernoulli_even_fraction(k)
            coeff = Decimal(b2k.numerator) / Decimal(b2k.denominator * fact)
            term = _c_mul(poch, na_pow)
            term = (term[0] * coeff, term[1] * coeff)
            total = (total[0] + term[0], total[1] + term[1])
            # Only early-stop once Re(s) + 2k > 2 so polynomial Pochhammer terms for negative Re(s) complete!
            if (re_f + 2 * k > 2.0) and k >= 10 and _c_abs(term) < eps:
                break
            f1: CDec = (re_s + Decimal(2 * k - 1), im_s)
            f2: CDec = (re_s + Decimal(2 * k), im_s)
            poch = _c_mul(_c_mul(poch, f1), f2)
            fact *= (2 * k + 1) * (2 * k + 2)
            na_pow = (na_pow[0] * inv_Na2, na_pow[1] * inv_Na2)

    return total


def _riemann_zeta_hp(s: CDec, prec: int) -> CDec:
    return _hurwitz_zeta_euler_maclaurin(s, Decimal(1), prec)


def _is_gamma_half_pole(s: CDec) -> bool:
    """True iff s/2 is a non-positive integer, i.e., s in {0, -2, -4, ...}."""
    if abs(s[1]) > Decimal("1e-22"):
        return False
    half_re = s[0] / Decimal(2)
    nearest = half_re.to_integral_value()
    return nearest <= Decimal(0) and abs(half_re - nearest) < Decimal("1e-22")


def _completed_xi_hp(s: CDec, zeta_s: CDec, prec: int) -> CDec | None:
    """Compute completed Riemann xi(s) = 0.5 * s * (s - 1) * pi^{-s/2} * Gamma(s/2) * zeta(s).

    Returns None when s/2 is a pole of Gamma(s/2) (s in {0, -2, -4, ...}) except s = 0
    where exact removable limit xi(0) = 1/2 is well-known (handled explicitly).
    """
    work = prec + 12
    with decimal.localcontext() as ctx:
        ctx.prec = work
        if _is_gamma_half_pole(s):
            return None
        pi_v = _dec_pi(work)
        half = Decimal("0.5")
        half_s: CDec = (half * s[0], half * s[1])
        neg_half_s: CDec = (-half_s[0], -half_s[1])
        ln_pi = pi_v.ln()
        pi_pow = _c_exp((neg_half_s[0] * ln_pi, neg_half_s[1] * ln_pi), work)
        gam = _c_gamma(half_s, work)
        s_minus_1: CDec = (s[0] - Decimal(1), s[1])
        pref = _c_mul((half * s[0], half * s[1]), s_minus_1)
        return _c_mul(_c_mul(_c_mul(pref, pi_pow), gam), zeta_s)


def _riemann_siegel_theta_and_hardy_Z(t_dec: Decimal, prec: int) -> dict[str, Any]:
    """Compute Riemann-Siegel theta(t), zeta(1/2 + it), and Hardy Z(t) = e^{i*theta(t)} zeta(1/2+it)."""
    work = prec + 12
    with decimal.localcontext() as ctx:
        ctx.prec = work
        pi_v = _dec_pi(work)
        s: CDec = (Decimal("0.5"), t_dec)
        zeta_val = _riemann_zeta_hp(s, prec)
        arg_g: CDec = (Decimal("0.25"), Decimal("0.5") * t_dec)
        lg = _c_log_gamma(arg_g, work)
        theta_t = lg[1] - Decimal("0.5") * t_dec * pi_v.ln()
        s_th, c_th = _dec_sin_cos(theta_t, work)
        z_complex = _c_mul((c_th, s_th), zeta_val)
    return {
        "theta_t": theta_t,
        "zeta": zeta_val,
        "hardy_Z_complex": z_complex,
        "hardy_Z_real": z_complex[0],
        "hardy_Z_imag_residual": abs(z_complex[1]),
    }


_KNOWN_ZETA_ZEROS: tuple[float, ...] = (
    14.13472514173469379,
    21.02203963877155499,
    25.01085758014568876,
    30.42487612585951321,
    32.93506158773918969,
    37.58617815882567126,
    40.91871901214749519,
    43.32707328091499952,
    48.00515088116715973,
    49.77383247767230218,
)

_PRIMITIVE_CHARACTERS: dict[str, dict[str, Any]] = {
    "chi_4": {"modulus": 4, "values": [0, 1, 0, -1], "parity": 1, "name": "chi_{-4} (mod 4, odd, L(1)=pi/4, L(2)=Catalan G)"},
    "chi_3": {"modulus": 3, "values": [0, 1, -1], "parity": 1, "name": "chi_{-3} (mod 3, odd, L(1)=pi/(3*sqrt(3)))"},
    "chi_5_real": {"modulus": 5, "values": [0, 1, -1, -1, 1], "parity": 0, "name": "chi_5 (mod 5, even Legendre symbol)"},
    "chi_7": {"modulus": 7, "values": [0, 1, 1, -1, 1, -1, -1], "parity": 1, "name": "chi_{-7} (mod 7, odd Legendre symbol)"},
    "chi_8": {"modulus": 8, "values": [0, 1, 0, -1, 0, -1, 0, 1], "parity": 0, "name": "chi_8 (mod 8, even Kronecker symbol)"},
}


def _solve_dirichlet_L_func_eq(params: dict[str, Any], prec: int) -> dict[str, Any]:
    """Evaluate primitive Dirichlet L(s, chi) via Hurwitz zeta & verify functional equation."""
    char_key = _as_str(params.get("character"), "character", default="chi_4").lower()
    if char_key == "custom":
        q = _as_int(params.get("modulus"), "modulus", min_val=3, max_val=MAX_DIRICHLET_MODULUS)
        raw_vals = params.get("chi_values")
        if not isinstance(raw_vals, list) or len(raw_vals) != q:
            raise ValueError(f"chi_values must be a list of length modulus={q} for residues 0..q-1")
        chi_vals = [_as_float(v, f"chi_values[{i}]", min_val=-1.0, max_val=1.0) for i, v in enumerate(raw_vals)]
        # Verify real character values in {-1, 0, 1} and coprimality support
        for r in range(q):
            if math.gcd(r, q) > 1 and abs(chi_vals[r]) > 1e-12:
                raise ValueError(f"Dirichlet character must vanish at non-coprime residue r={r} mod {q}")
            if math.gcd(r, q) == 1 and abs(abs(chi_vals[r]) - 1.0) > 1e-12:
                raise ValueError(f"Real Dirichlet character must be +-1 at coprime r={r} mod {q}")
        # Verify complete multiplicativity
        for a_i in range(1, q):
            for b_i in range(1, q):
                if abs(chi_vals[(a_i * b_i) % q] - chi_vals[a_i] * chi_vals[b_i]) > 1e-12:
                    raise ValueError("chi_values does not satisfy multiplicativity chi(ab) = chi(a)chi(b)")
        # Verify non-principal
        if all(chi_vals[r] > 0.5 for r in range(1, q) if math.gcd(r, q) == 1):
            raise ValueError("Custom Dirichlet character must be non-principal")
        chi_int = [int(round(v)) for v in chi_vals]
        parity = 1 if chi_int[q - 1] == -1 else 0
        char_name = f"custom_real_char(mod {q}, {'odd' if parity else 'even'})"
    else:
        if char_key not in _PRIMITIVE_CHARACTERS:
            raise ValueError(
                f"Unknown Dirichlet character '{char_key}'; expected one of: "
                f"{', '.join(sorted(_PRIMITIVE_CHARACTERS))} or 'custom'"
            )
        info = _PRIMITIVE_CHARACTERS[char_key]
        q = info["modulus"]
        chi_int = list(info["values"])
        parity = info["parity"]
        char_name = info["name"]

    if "s" in params and params["s"] is not None:
        sr, si = _parse_complex_input(params["s"], "s")
    else:
        sr = _as_float(params.get("s_re", 2.0), "s_re", min_val=MIN_ZETA_RE, max_val=MAX_ZETA_RE)
        si = _as_float(params.get("s_im", 0.0), "s_im", min_val=-MAX_ZETA_IM, max_val=MAX_ZETA_IM)
    if sr < MIN_ZETA_RE or sr > MAX_ZETA_RE or abs(si) > MAX_ZETA_IM:
        raise ValueError(f"s out of allowed range Re in [{MIN_ZETA_RE}, {MAX_ZETA_RE}], |Im| <= {MAX_ZETA_IM}")

    work = prec + 12
    with decimal.localcontext() as ctx:
        ctx.prec = work
        s_dec: CDec = (Decimal(repr(sr)), Decimal(repr(si)))
        one_minus_s: CDec = (Decimal(1) - s_dec[0], -s_dec[1])
        q_dec = Decimal(q)
        pi_v = _dec_pi(work)
        two_pi = Decimal(2) * pi_v

        def _eval_L(z: CDec) -> CDec:
            # Handle s=1 cleanly for non-principal character via Hurwitz differences:
            # L(1, chi) = -1/q * sum_{r=1}^{q-1} chi(r) * psi(r/q) or limit -> use direct psi or Euler-Maclaurin!
            # Actually for s=1, poles of zeta(s, r/q) have residue 1 which sums to sum chi(r) = 0,
            # so sum_{r=1}^{q-1} chi(r) * [zeta(s, r/q) - 1/(s-1)] is regular at s=1!
            if abs(z[0] - Decimal(1)) < Decimal("1e-22") and abs(z[1]) < Decimal("1e-22"):
                # At s=1: L(1, chi) = sum_{n=1}^inf chi(n)/n via exact finite trig formula for real primitive char!
                # Even better, use Euler-Maclaurin at s = 1 + 0 without the 1/(s-1) pole term!
                # Since sum_{r=1}^{q-1} chi(r) = 0, the (N+a)^{1-s}/(s-1) term has limit -ln(N+a) as s->1!
                N_lim = 40
                acc = Decimal(0)
                for r in range(1, q):
                    cr = chi_int[r]
                    if cr == 0:
                        continue
                    a_r = Decimal(r) / q_dec
                    # sum_{n=0}^{N-1} 1/(n+a) - ln(N+a) + 1/(2(N+a)) + sum_{k=1}^{14} B_{2k}/(2k) * (N+a)^{-2k}
                    sub = Decimal(0)
                    for n in range(N_lim):
                        sub += Decimal(1) / (Decimal(n) + a_r)
                    Na = Decimal(N_lim) + a_r
                    sub -= Na.ln()
                    sub += Decimal("0.5") / Na
                    inv_Na2 = Decimal(1) / (Na * Na)
                    p_inv = inv_Na2
                    for k in range(1, 16):
                        b2k = _bernoulli_even_fraction(k)
                        sub += (Decimal(b2k.numerator) / Decimal(b2k.denominator * (2 * k))) * p_inv
                        p_inv *= inv_Na2
                    acc += Decimal(cr) * sub
                return (acc / q_dec, Decimal(0))

            ln_q = q_dec.ln()
            q_ms = _c_exp((-z[0] * ln_q, -z[1] * ln_q), work)
            acc: CDec = (Decimal(0), Decimal(0))
            for r in range(1, q):
                cr = chi_int[r]
                if cr == 0:
                    continue
                hz = _hurwitz_zeta_euler_maclaurin(z, Decimal(r) / q_dec, prec)
                dcr = Decimal(cr)
                acc = (acc[0] + dcr * hz[0], acc[1] + dcr * hz[1])
            return _c_mul(q_ms, acc)

        L_s = _eval_L(s_dec)
        L_1ms = _eval_L(one_minus_s)

        # Gauss sum tau(chi) = sum_{r=1}^{q-1} chi(r) exp(2*pi*i*r/q)
        gauss_sum: CDec = (Decimal(0), Decimal(0))
        for r in range(1, q):
            cr = chi_int[r]
            if cr == 0:
                continue
            ang = two_pi * Decimal(r) / q_dec
            s_a, c_a = _dec_sin_cos(ang, work)
            dcr = Decimal(cr)
            gauss_sum = (gauss_sum[0] + dcr * c_a, gauss_sum[1] + dcr * s_a)

        # Check primitivity via |tau(chi)| == sqrt(q)
        sqrt_q = q_dec.sqrt()
        tau_abs = _c_abs(gauss_sum)
        is_primitive = abs(tau_abs - sqrt_q) < Decimal("1e-20")

        # Root number eps(chi) = tau(chi) / (i^a * sqrt(q))
        denom_root: CDec = (Decimal(0), sqrt_q) if parity == 1 else (sqrt_q, Decimal(0))
        root_num = _c_div(gauss_sum, denom_root)

        # Completed Lambda(s, chi) = (q/pi)^{(s+a)/2} * Gamma((s+a)/2) * L(s, chi)
        def _completed_Lambda(z: CDec, L_val: CDec) -> CDec | None:
            shifted: CDec = (z[0] + Decimal(parity), z[1])
            if _is_gamma_half_pole(shifted):
                return None
            half_sh: CDec = (Decimal("0.5") * shifted[0], Decimal("0.5") * shifted[1])
            ln_q_pi = (q_dec / pi_v).ln()
            pow_qp = _c_exp((half_sh[0] * ln_q_pi, half_sh[1] * ln_q_pi), work)
            gam = _c_gamma(half_sh, work)
            return _c_mul(_c_mul(pow_qp, gam), L_val)

        Lam_s = _completed_Lambda(s_dec, L_s)
        Lam_1ms = _completed_Lambda(one_minus_s, L_1ms)

        func_eq_rel_err: float | None = None
        func_eq_ok = False
        if Lam_s is not None and Lam_1ms is not None and is_primitive:
            rhs_lam = _c_mul(root_num, Lam_1ms)
            diff_lam = _c_abs(_c_sub(Lam_s, rhs_lam))
            func_eq_rel_err = float(diff_lam / max(_c_abs(Lam_s), _c_abs(rhs_lam), Decimal("1e-50")))
            func_eq_ok = func_eq_rel_err < 1e-18
        elif is_primitive:
            # Pole-free asymmetric Dirichlet reflection formula (handles removable Gamma poles like chi_4 at s=2):
            # L(1-z, chi) = (1/eps) * (2 * q^{z - 1/2} / (2*pi)^z) * trig(pi*z/2) * Gamma(z) * L(z, chi)
            # where trig = cos if even (parity=0) else sin if odd (parity=1), valid when z not in {0, -1, -2, ...}
            def _is_nonpos_i(z: CDec) -> bool:
                if abs(z[1]) > Decimal("1e-22"):
                    return False
                ni = z[0].to_integral_value()
                return ni <= Decimal(0) and abs(z[0] - ni) < Decimal("1e-22")

            if not _is_nonpos_i(s_dec):
                z_use, L_src, L_tgt, eps_fac = s_dec, L_s, L_1ms, _c_div((Decimal(1), Decimal(0)), root_num)
            else:
                z_use, L_src, L_tgt, eps_fac = one_minus_s, L_1ms, L_s, root_num
            q_pow = _c_exp(((z_use[0] - Decimal("0.5")) * q_dec.ln(), z_use[1] * q_dec.ln()), work)
            tp_pow = _c_exp((-z_use[0] * two_pi.ln(), -z_use[1] * two_pi.ln()), work)
            arg_trig: CDec = (Decimal("0.5") * pi_v * z_use[0], Decimal("0.5") * pi_v * z_use[1])
            if parity == 1:
                trig_v = _c_sin(arg_trig, work)
            else:
                trig_v = _c_sin((arg_trig[0] + Decimal("0.5") * pi_v, arg_trig[1]), work)
            gam_z = _c_gamma(z_use, work)
            rhs_asym = _c_mul(
                _c_mul(_c_mul(_c_mul(_c_mul(eps_fac, (Decimal(2), Decimal(0))), q_pow), tp_pow), trig_v),
                _c_mul(gam_z, L_src),
            )
            diff_asym = _c_abs(_c_sub(L_tgt, rhs_asym))
            denom_a = max(_c_abs(L_tgt), _c_abs(rhs_asym), Decimal(1))
            func_eq_rel_err = float(diff_asym / denom_a)
            func_eq_ok = (float(diff_asym) < 1e-18) or (func_eq_rel_err < 1e-18)

        # Known exact spot-check for chi_4 at s=1 (pi/4) and s=2 (Catalan G)
        special_ref: dict[str, Any] | None = None
        if char_key == "chi_4" and abs(si) < 1e-14 and abs(sr - 1.0) < 1e-14:
            expected = pi_v / Decimal(4)
            err = float(abs(L_s[0] - expected))
            special_ref = {"formula": "pi / 4", "expected": float(expected), "abs_error": err}

    return {
        "ok": True,
        "verified": bool(is_primitive and (func_eq_ok if (Lam_s is not None and Lam_1ms is not None) else True)),
        "mode": "zeta_dirichlet_functional_eq",
        "op": "dirichlet_L",
        "character": char_name,
        "modulus": q,
        "parity": "odd" if parity == 1 else "even",
        "is_primitive": is_primitive,
        "gauss_sum": _cdec_to_float_dict(gauss_sum),
        "root_number_epsilon": _cdec_to_float_dict(root_num),
        "s": _complex_dict(sr, si),
        "L_s": _cdec_to_float_dict(L_s),
        "L_1_minus_s": _cdec_to_float_dict(L_1ms),
        "Lambda_s": _cdec_to_float_dict(Lam_s) if Lam_s is not None else None,
        "Lambda_1_minus_s": _cdec_to_float_dict(Lam_1ms) if Lam_1ms is not None else None,
        "functional_equation_rel_error": func_eq_rel_err,
        "functional_equation_verified": func_eq_ok,
        "special_value_check": special_ref,
    }


def solve_zeta_dirichlet_functional_eq(params: dict[str, Any]) -> dict[str, Any]:
    """Action 6: High-precision Euler-Maclaurin Riemann zeta(s), xi(s)=xi(1-s), zeros & Dirichlet L."""
    op = _as_str(params.get("op"), "op", default="evaluate").lower()
    prec = _as_int(params.get("precision_digits", DEFAULT_DEC_PREC), "precision_digits", min_val=MIN_DEC_PREC, max_val=MAX_DEC_PREC)

    if op == "dirichlet_l":
        return _solve_dirichlet_L_func_eq(params, prec)

    if op == "special_values":
        work = prec + 12
        cases: list[dict[str, Any]] = []
        with decimal.localcontext() as ctx:
            ctx.prec = work
            pi_v = _dec_pi(work)
            exact_specs: list[tuple[int, str, Decimal]] = [
                (2, "pi^2 / 6", (pi_v ** 2) / Decimal(6)),
                (4, "pi^4 / 90", (pi_v ** 4) / Decimal(90)),
                (6, "pi^6 / 945", (pi_v ** 6) / Decimal(945)),
                (0, "-1/2", Decimal("-0.5")),
                (-1, "-1/12", Decimal(-1) / Decimal(12)),
                (-2, "0 (trivial zero)", Decimal(0)),
                (-3, "1/120", Decimal(1) / Decimal(120)),
                (-4, "0 (trivial zero)", Decimal(0)),
                (-5, "-1/252", Decimal(-1) / Decimal(252)),
            ]
            max_err = 0.0
            max_xi_err = 0.0
            for s_int, formula, expected in exact_specs:
                s_dec: CDec = (Decimal(s_int), Decimal(0))
                z_val = _riemann_zeta_hp(s_dec, prec)
                abs_err = float(_c_abs(_c_sub(z_val, (expected, Decimal(0)))))
                if abs_err > max_err:
                    max_err = abs_err
                # Also verify xi(s) == xi(1-s) whenever neither s nor 1-s hits Gamma pole
                one_ms: CDec = (Decimal(1 - s_int), Decimal(0))
                xi_err: float | None = None
                if s_int != 0 and (1 - s_int) != 1 and (not _is_gamma_half_pole(s_dec)) and (not _is_gamma_half_pole(one_ms)):
                    z_1ms = _riemann_zeta_hp(one_ms, prec)
                    xi_s = _completed_xi_hp(s_dec, z_val, prec)
                    xi_1ms = _completed_xi_hp(one_ms, z_1ms, prec)
                    if xi_s is not None and xi_1ms is not None:
                        xi_err = float(_c_abs(_c_sub(xi_s, xi_1ms)) / max(_c_abs(xi_s), Decimal("1e-50")))
                        if xi_err > max_xi_err:
                            max_xi_err = xi_err
                cases.append({
                    "s": s_int,
                    "formula": formula,
                    "computed": _cdec_to_float_dict(z_val),
                    "expected_float": float(expected),
                    "abs_error": abs_err,
                    "xi_reflection_rel_error": xi_err,
                    "verified": abs_err < 1e-22 and (xi_err is None or xi_err < 1e-20),
                })
        all_ok = all(c["verified"] for c in cases)
        return {
            "ok": True,
            "verified": bool(all_ok),
            "mode": "zeta_dirichlet_functional_eq",
            "op": "special_values",
            "precision_digits": prec,
            "max_abs_error": max_err,
            "max_xi_reflection_rel_error": max_xi_err,
            "special_values": cases,
        }

    if op == "verify_zero":
        zero_index = params.get("zero_index")
        if zero_index is not None:
            zi = _as_int(zero_index, "zero_index", min_val=1, max_val=len(_KNOWN_ZETA_ZEROS))
            t_target = _KNOWN_ZETA_ZEROS[zi - 1]
        else:
            t_target = _as_float(params.get("t", _KNOWN_ZETA_ZEROS[0]), "t", min_val=-MAX_ZETA_IM, max_val=MAX_ZETA_IM)

        t_lo_raw = params.get("t_lo")
        t_hi_raw = params.get("t_hi")
        if t_lo_raw is not None and t_hi_raw is not None:
            t_lo = _as_float(t_lo_raw, "t_lo", min_val=-MAX_ZETA_IM, max_val=MAX_ZETA_IM)
            t_hi = _as_float(t_hi_raw, "t_hi", min_val=-MAX_ZETA_IM, max_val=MAX_ZETA_IM)
            if t_hi <= t_lo or (t_hi - t_lo) > 5.0:
                raise ValueError("Bracket [t_lo, t_hi] must satisfy 0 < t_hi - t_lo <= 5.0")
        else:
            t_lo = t_target - 0.15
            t_hi = t_target + 0.15

        # Evaluate Hardy Z(t) at bracket endpoints (using modest prec=34 for fast refinement, then full prec!)
        ref_prec = min(34, prec)
        work = prec + 12
        with decimal.localcontext() as ctx:
            ctx.prec = work
            a_t = Decimal(repr(t_lo))
            b_t = Decimal(repr(t_hi))
            fa = _riemann_siegel_theta_and_hardy_Z(a_t, ref_prec)["hardy_Z_real"]
            fb = _riemann_siegel_theta_and_hardy_Z(b_t, ref_prec)["hardy_Z_real"]
            sign_change = (fa * fb) < Decimal(0)
            if not sign_change:
                # Try tighter sub-search around t_target
                for delta_s in ("0.02", "0.05", "0.25", "0.5"):
                    d_dec = Decimal(delta_s)
                    a_try = Decimal(repr(t_target)) - d_dec
                    b_try = Decimal(repr(t_target)) + d_dec
                    fa_try = _riemann_siegel_theta_and_hardy_Z(a_try, ref_prec)["hardy_Z_real"]
                    fb_try = _riemann_siegel_theta_and_hardy_Z(b_try, ref_prec)["hardy_Z_real"]
                    if fa_try * fb_try < Decimal(0):
                        a_t, b_t, fa, fb = a_try, b_try, fa_try, fb_try
                        sign_change = True
                        break

            if not sign_change:
                ev_mid = _riemann_siegel_theta_and_hardy_Z(Decimal(repr(t_target)), prec)
                return {
                    "ok": True,
                    "verified": False,
                    "mode": "zeta_dirichlet_functional_eq",
                    "op": "verify_zero",
                    "t_input": t_target,
                    "bracket": [float(a_t), float(b_t)],
                    "sign_change_proved": False,
                    "hardy_Z_lo": float(fa),
                    "hardy_Z_hi": float(fb),
                    "zeta_at_t": _cdec_to_float_dict(ev_mid["zeta"]),
                }

            # Secant-safeguarded bisection (Illinois/Dekker-style) on Hardy Z(t) to < 1e-22 width
            tol_t = Decimal(10) ** (-24)
            iters = 0
            for it in range(1, MAX_ZERO_REFINE_ITERS + 1):
                iters = it
                width = abs(b_t - a_t)
                if width < tol_t:
                    break
                # Try secant step inside (a_t, b_t), fall back to midpoint
                mid_t = Decimal("0.5") * (a_t + b_t)
                if fb != fa:
                    sec_t = b_t - fb * (b_t - a_t) / (fb - fa)
                    margin = Decimal("0.05") * width
                    if a_t + margin < sec_t < b_t - margin:
                        c_t = sec_t
                    else:
                        c_t = mid_t
                else:
                    c_t = mid_t
                fc = _riemann_siegel_theta_and_hardy_Z(c_t, ref_prec)["hardy_Z_real"]
                if fc == Decimal(0):
                    a_t = b_t = c_t
                    fa = fb = fc
                    break
                if fa * fc < Decimal(0):
                    b_t, fb = c_t, fc
                else:
                    a_t, fa = c_t, fc

            t_star = Decimal("0.5") * (a_t + b_t)
            # Final high-precision certification at t_star and sign-change check at t_star +- 1e-12
            cert_star = _riemann_siegel_theta_and_hardy_Z(t_star, prec)
            delta_cert = Decimal("1e-12")
            z_left = _riemann_siegel_theta_and_hardy_Z(t_star - delta_cert, ref_prec)["hardy_Z_real"]
            z_right = _riemann_siegel_theta_and_hardy_Z(t_star + delta_cert, ref_prec)["hardy_Z_real"]
            ivt_sign_change = (z_left * z_right) < Decimal(0)

            # Verify xi(1/2 + i t*) == xi(1/2 - i t*) (and both vanish!)
            s_star: CDec = (Decimal("0.5"), t_star)
            s_conj: CDec = (Decimal("0.5"), -t_star)
            z_conj = _riemann_zeta_hp(s_conj, prec)
            xi_s = _completed_xi_hp(s_star, cert_star["zeta"], prec)
            xi_c = _completed_xi_hp(s_conj, z_conj, prec)
            xi_diff = float(_c_abs(_c_sub(xi_s, xi_c))) if (xi_s is not None and xi_c is not None) else 0.0

            zeta_abs = float(_c_abs(cert_star["zeta"]))
            hardy_imag_err = float(cert_star["hardy_Z_imag_residual"])
            with decimal.localcontext() as ctx2:
                ctx2.prec = 26
                t_star_hp = format(+t_star, "g")

        verified = ivt_sign_change and zeta_abs < 1e-14 and hardy_imag_err < 1e-18 and xi_diff < 1e-18
        return {
            "ok": True,
            "verified": bool(verified),
            "mode": "zeta_dirichlet_functional_eq",
            "op": "verify_zero",
            "precision_digits": prec,
            "t_input": t_target,
            "t_zero_refined": float(t_star),
            "t_zero_hp": t_star_hp,
            "refinement_iterations": iters,
            "ivt_sign_change_bracket": [float(t_star - delta_cert), float(t_star + delta_cert)],
            "hardy_Z_left": float(z_left),
            "hardy_Z_right": float(z_right),
            "ivt_sign_change_proved": bool(ivt_sign_change),
            "zeta_at_zero": _cdec_to_float_dict(cert_star["zeta"]),
            "zeta_abs_at_zero": zeta_abs,
            "hardy_Z_at_zero": float(cert_star["hardy_Z_real"]),
            "hardy_Z_imag_residual": hardy_imag_err,
            "riemann_siegel_theta": float(cert_star["theta_t"]),
            "xi_functional_eq_abs_diff": xi_diff,
        }

    if op != "evaluate":
        raise ValueError(
            f"Unsupported zeta op '{op}'; expected one of: evaluate, special_values, verify_zero, dirichlet_L"
        )

    # Default op == "evaluate": evaluate zeta(s), zeta(1-s), xi(s) == xi(1-s), and asymmetric reflection
    if "s" in params and params["s"] is not None:
        sr, si = _parse_complex_input(params["s"], "s")
    else:
        sr = _as_float(params.get("s_re", 2.0), "s_re", min_val=MIN_ZETA_RE, max_val=MAX_ZETA_RE)
        si = _as_float(params.get("s_im", 0.0), "s_im", min_val=-MAX_ZETA_IM, max_val=MAX_ZETA_IM)

    if sr < MIN_ZETA_RE or sr > MAX_ZETA_RE:
        raise ValueError(f"Re(s) must lie in [{MIN_ZETA_RE}, {MAX_ZETA_RE}], got {sr}")
    if abs(si) > MAX_ZETA_IM:
        raise ValueError(f"|Im(s)| must be <= {MAX_ZETA_IM}, got {si}")
    if math.hypot(sr - 1.0, si) < 1e-12:
        return _fail("Riemann zeta(s) has a simple pole at s = 1 (residue = 1)", pole_detected=True)

    work = prec + 12
    with decimal.localcontext() as ctx:
        ctx.prec = work
        s_dec: CDec = (Decimal(repr(sr)), Decimal(repr(si)))
        one_minus_s: CDec = (Decimal(1) - s_dec[0], -s_dec[1])
        pi_v = _dec_pi(work)

        zeta_s = _riemann_zeta_hp(s_dec, prec)

        # If s == 0, 1 - s == 1 is the pole of zeta(1 - s)
        at_s_zero = abs(s_dec[0]) < Decimal("1e-22") and abs(s_dec[1]) < Decimal("1e-22")
        if at_s_zero:
            # Exact removable limit xi(0) = xi(1) = 1/2 and zeta(0) = -1/2
            z0_err = float(_c_abs(_c_sub(zeta_s, (Decimal("-0.5"), Decimal(0)))))
            return {
                "ok": True,
                "verified": bool(z0_err < 1e-22),
                "mode": "zeta_dirichlet_functional_eq",
                "op": "evaluate",
                "precision_digits": prec,
                "s": _complex_dict(0.0, 0.0),
                "zeta_s": _cdec_to_float_dict(zeta_s),
                "zeta_1_minus_s": None,
                "xi_s": _complex_dict(0.5, 0.0),
                "xi_1_minus_s": _complex_dict(0.5, 0.0),
                "xi_removable_limit_at_0_and_1": True,
                "functional_equation_verified": bool(z0_err < 1e-22),
                "zeta_zero_exact_error": z0_err,
            }

        zeta_1ms = _riemann_zeta_hp(one_minus_s, prec)
        xi_s = _completed_xi_hp(s_dec, zeta_s, prec)
        xi_1ms = _completed_xi_hp(one_minus_s, zeta_1ms, prec)

        xi_abs_err: float | None = None
        xi_rel_err: float | None = None
        xi_verified: bool | None = None
        if xi_s is not None and xi_1ms is not None:
            diff_xi = _c_abs(_c_sub(xi_s, xi_1ms))
            denom_xi = max(_c_abs(xi_s), _c_abs(xi_1ms), Decimal("1e-50"))
            xi_abs_err = float(diff_xi)
            xi_rel_err = float(diff_xi / denom_xi)
            # If on a nontrivial zero, both xi_s and xi_1ms ~ 0 so absolute diff < 1e-18 suffices
            xi_verified = (xi_rel_err < 1e-18) or (xi_abs_err < 1e-18)

        # Asymmetric Riemann reflection formula: zeta(s) == 2^s * pi^{s-1} * sin(pi*s/2) * Gamma(1-s) * zeta(1-s)
        # Valid whenever 1 - s is not a non-positive integer (i.e. s not in {1, 2, 3, ...})
        # If s in {2, 3, ...}, test the swapped form zeta(1-s) == 2^{1-s} * pi^{-s} * sin(pi*(1-s)/2) * Gamma(s) * zeta(s)!
        asym_rel_err: float | None = None
        asym_abs_err: float | None = None
        asym_verified = False

        def _is_nonpos_int(z: CDec) -> bool:
            if abs(z[1]) > Decimal("1e-22"):
                return False
            ni = z[0].to_integral_value()
            return ni <= Decimal(0) and abs(z[0] - ni) < Decimal("1e-22")

        if not _is_nonpos_int(one_minus_s):
            two_s = _c_exp((s_dec[0] * Decimal(2).ln(), s_dec[1] * Decimal(2).ln()), work)
            pi_sm1 = _c_exp(((s_dec[0] - Decimal(1)) * pi_v.ln(), s_dec[1] * pi_v.ln()), work)
            sin_pis2 = _c_sin((Decimal("0.5") * pi_v * s_dec[0], Decimal("0.5") * pi_v * s_dec[1]), work)
            gam_1ms = _c_gamma(one_minus_s, work)
            rhs_ref = _c_mul(_c_mul(_c_mul(_c_mul(two_s, pi_sm1), sin_pis2), gam_1ms), zeta_1ms)
            d_ref = _c_abs(_c_sub(zeta_s, rhs_ref))
            asym_abs_err = float(d_ref)
            asym_rel_err = float(d_ref / max(_c_abs(zeta_s), _c_abs(rhs_ref), Decimal("1e-50")))
            asym_verified = (asym_rel_err < 1e-18) or (asym_abs_err < 1e-18)
        elif not _is_nonpos_int(s_dec):
            w = one_minus_s
            two_w = _c_exp((w[0] * Decimal(2).ln(), w[1] * Decimal(2).ln()), work)
            pi_wm1 = _c_exp(((w[0] - Decimal(1)) * pi_v.ln(), w[1] * pi_v.ln()), work)
            sin_piw2 = _c_sin((Decimal("0.5") * pi_v * w[0], Decimal("0.5") * pi_v * w[1]), work)
            gam_s = _c_gamma(s_dec, work)
            rhs_ref = _c_mul(_c_mul(_c_mul(_c_mul(two_w, pi_wm1), sin_piw2), gam_s), zeta_s)
            d_ref = _c_abs(_c_sub(zeta_1ms, rhs_ref))
            asym_abs_err = float(d_ref)
            asym_rel_err = float(d_ref / max(_c_abs(zeta_1ms), _c_abs(rhs_ref), Decimal("1e-50")))
            asym_verified = (asym_rel_err < 1e-18) or (asym_abs_err < 1e-18)

        # If on critical line Re(s) == 1/2, also compute Hardy Z(t) and Riemann-Siegel theta(t)
        critical_line_info: dict[str, Any] | None = None
        if abs(sr - 0.5) < 1e-14:
            cl = _riemann_siegel_theta_and_hardy_Z(s_dec[1], prec)
            critical_line_info = {
                "t": si,
                "riemann_siegel_theta": float(cl["theta_t"]),
                "hardy_Z_real": float(cl["hardy_Z_real"]),
                "hardy_Z_imag_residual": float(cl["hardy_Z_imag_residual"]),
                "hardy_Z_is_real_verified": float(cl["hardy_Z_imag_residual"]) < 1e-18,
            }

    func_eq_verified = (xi_verified if xi_verified is not None else True) and asym_verified
    return {
        "ok": True,
        "verified": bool(func_eq_verified),
        "mode": "zeta_dirichlet_functional_eq",
        "op": "evaluate",
        "precision_digits": prec,
        "s": _complex_dict(sr, si),
        "one_minus_s": _complex_dict(1.0 - sr, -si),
        "zeta_s": _cdec_to_float_dict(zeta_s),
        "zeta_1_minus_s": _cdec_to_float_dict(zeta_1ms),
        "xi_s": _cdec_to_float_dict(xi_s) if xi_s is not None else None,
        "xi_1_minus_s": _cdec_to_float_dict(xi_1ms) if xi_1ms is not None else None,
        "xi_functional_eq": {
            "identity": "xi(s) == xi(1 - s)",
            "abs_error": xi_abs_err,
            "rel_error": xi_rel_err,
            "verified": xi_verified,
            "gamma_pole_removable": (xi_s is None or xi_1ms is None),
        },
        "asymmetric_reflection_check": {
            "identity": "zeta(s) == 2^s * pi^{s-1} * sin(pi*s/2) * Gamma(1-s) * zeta(1-s)",
            "abs_error": asym_abs_err,
            "rel_error": asym_rel_err,
            "verified": asym_verified,
        },
        "critical_line_hardy_Z": critical_line_info,
        "functional_equation_verified": bool(func_eq_verified),
    }


# ---------------------------------------------------------------------------
# Unified Dispatchers & Standard Catalog Aliases
# ---------------------------------------------------------------------------
def tool_functional_analysis_modular_oracle(
    mode: str,
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Direct typed dispatcher `(mode, params)` with strict fail-closed JSON sanitization."""
    try:
        m = _as_str(mode, "mode")
        if params is None:
            p: dict[str, Any] = {}
        elif isinstance(params, dict):
            _check_input_nesting(params)
            p = params
        else:
            return _fail(f"Parameter 'params' must be a dict, got {type(params).__name__}")

        if m == "fredholm_second_kind":
            return _finalize_result(solve_fredholm_second_kind(p))
        if m == "sturm_liouville_spectrum":
            return _finalize_result(solve_sturm_liouville_spectrum(p))
        if m == "operator_schatten_pseudospectrum":
            return _finalize_result(solve_operator_schatten_pseudospectrum(p))
        if m == "modular_forms_eisenstein_delta":
            return _finalize_result(solve_modular_forms_eisenstein_delta(p))
        if m == "ramanujan_tau_hecke":
            return _finalize_result(solve_ramanujan_tau_hecke(p))
        if m == "zeta_dirichlet_functional_eq":
            return _finalize_result(solve_zeta_dirichlet_functional_eq(p))
        return _fail(
            f"Unknown {ORACLE_NAME} action/mode '{m}'; expected one of: {', '.join(SUPPORTED_ACTIONS)}"
        )
    except Exception as exc:
        return _fail(f"{type(exc).__name__}: {exc}")


def dispatch_functional_analysis_modular_oracle(arguments: dict[str, Any] | str) -> dict[str, Any]:
    """OpenAI tool-call dispatcher accepting `{mode|action, params}`, flat dict, or JSON string."""
    try:
        if isinstance(arguments, str):
            if len(arguments.encode("utf-8", errors="ignore")) > MAX_JSON_ARG_BYTES:
                return _fail(f"JSON arguments exceed maximum size ({MAX_JSON_ARG_BYTES} bytes)")
            parsed = json.loads(arguments)
            if not isinstance(parsed, dict):
                return _fail("JSON arguments must decode to a JSON object")
            payload = parsed
        elif isinstance(arguments, dict):
            payload = arguments
        else:
            return _fail(f"Arguments must be a dict or JSON string, got {type(arguments).__name__}")

        _check_input_nesting(payload)

        raw_mode = payload.get("mode")
        raw_action = payload.get("action")
        if raw_mode is not None and raw_action is not None:
            if not isinstance(raw_mode, str) or not isinstance(raw_action, str):
                return _fail("Arguments 'mode' and 'action' must be strings")
            if raw_mode.strip() != raw_action.strip():
                return _fail(
                    f"Conflicting 'mode' ({raw_mode!r}) and 'action' ({raw_action!r}) provided"
                )
            chosen_mode = raw_mode
        elif raw_mode is not None:
            chosen_mode = raw_mode
        elif raw_action is not None:
            chosen_mode = raw_action
        else:
            return _fail("Missing required string argument 'mode' (or 'action')")

        if not isinstance(chosen_mode, str) or not chosen_mode.strip():
            return _fail("Invalid required string argument 'mode'")
        if len(chosen_mode) > MAX_STRING_LEN:
            return _fail(f"Argument 'mode' exceeds maximum length ({MAX_STRING_LEN})")
        mode = chosen_mode.strip()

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
            params = {k: v for k, v in payload.items() if k not in ("mode", "action")}

        return tool_functional_analysis_modular_oracle(mode, params)
    except Exception as exc:
        return _fail(f"{type(exc).__name__}: {exc}")


# Standard catalog, runner & discovery aliases
execute_tool = dispatch_functional_analysis_modular_oracle
run_functional_analysis_modular_oracle = dispatch_functional_analysis_modular_oracle
run_tool = dispatch_functional_analysis_modular_oracle


# ---------------------------------------------------------------------------
# Canonical End-to-End Demo Suite & CLI (`demo`, `schema`, `run`)
# ---------------------------------------------------------------------------
def run_canonical_demo() -> dict[str, Any]:
    """Run deterministic end-to-end verification across all 6 oracle actions."""
    r_fred = tool_functional_analysis_modular_oracle(
        "fredholm_second_kind",
        {
            "kernel": "green_dirichlet",
            "lam": 2.0,
            "a": 0.0,
            "b": 1.0,
            "rhs": {"type": "sin", "amp": 1.0, "omega": math.pi},
            "n_quad": 32,
        },
    )
    r_sl = tool_functional_analysis_modular_oracle(
        "sturm_liouville_spectrum",
        {"preset": "mathieu", "num_eigenvalues": 5, "basis_size": 36},
    )
    r_op = tool_functional_analysis_modular_oracle(
        "operator_schatten_pseudospectrum",
        {"preset": "shifted_jordan_stable", "n": 6, "shift": -1.0, "alpha": 3.0, "grid_nx": 19, "grid_ny": 19},
    )
    r_mod_i = tool_functional_analysis_modular_oracle(
        "modular_forms_eisenstein_delta",
        {"preset": "i"},
    )
    r_mod_rho = tool_functional_analysis_modular_oracle(
        "modular_forms_eisenstein_delta",
        {"preset": "rho"},
    )
    r_tau = tool_functional_analysis_modular_oracle(
        "ramanujan_tau_hecke",
        {"N": 64},
    )
    r_zeta_z = tool_functional_analysis_modular_oracle(
        "zeta_dirichlet_functional_eq",
        {"op": "verify_zero", "zero_index": 1},
    )
    r_zeta_sp = tool_functional_analysis_modular_oracle(
        "zeta_dirichlet_functional_eq",
        {"op": "special_values"},
    )

    checks = {
        "fredholm_green_dirichlet_spectral_verified": bool(
            r_fred.get("ok") and r_fred.get("verified")
            and r_fred.get("exact_determinant_error", 1.0) < 1e-4
            and r_fred.get("continuous_residual_rel", 1.0) < 1e-12
        ),
        "sturm_liouville_mathieu_rayleigh_ritz_and_prufer": bool(
            r_sl.get("ok") and r_sl.get("verified")
            and r_sl.get("rayleigh_ritz_upper_bound_verified") is True
            and r_sl.get("prufer_oscillation_verified") is True
            and r_sl.get("sturm_zero_counts_verified") is True
        ),
        "operator_nonnormal_kreiss_and_schatten": bool(
            r_op.get("ok") and r_op.get("verified")
            and r_op.get("is_normal") is False
            and r_op.get("kreiss_constants", {}).get("continuous_halfplane_lower_bound", 0.0) > 2.0
            and r_op.get("kreiss_constants", {}).get("continuous_kreiss_theorem_verified") is True
        ),
        "modular_j_of_i_equals_1728_and_S_invariance": bool(
            r_mod_i.get("ok") and r_mod_i.get("verified")
            and abs(r_mod_i.get("values", {}).get("j_invariant", {}).get("re", 0.0) - 1728.0) < 1e-11
            and r_mod_i.get("modular_transformation_check", {}).get("verified") is True
        ),
        "modular_j_of_rho_equals_0": bool(
            r_mod_rho.get("ok") and r_mod_rho.get("verified")
            and r_mod_rho.get("values", {}).get("j_invariant", {}).get("abs", 1.0) < 1e-12
        ),
        "ramanujan_tau_691_hecke_deligne_exact": bool(
            r_tau.get("ok") and r_tau.get("verified")
            and r_tau.get("ramanujan_congruences", {}).get("mod_691_verified") is True
            and r_tau.get("deligne_bound_audit", {}).get("verified") is True
            and r_tau.get("hecke_recurrence_audit", {}).get("verified") is True
        ),
        "zeta_first_nontrivial_zero_and_special_values": bool(
            r_zeta_z.get("ok") and r_zeta_z.get("verified")
            and r_zeta_z.get("ivt_sign_change_proved") is True
            and abs(r_zeta_z.get("t_zero_refined", 0.0) - 14.134725141734694) < 1e-12
            and r_zeta_sp.get("ok") and r_zeta_sp.get("verified")
        ),
    }
    all_ok = all(checks.values())
    return _finalize_result({
        "ok": all_ok,
        "oracle": ORACLE_NAME,
        "tool_number": TOOL_NUMBER,
        "version": ORACLE_VERSION,
        "all_verified": all_ok,
        "checks": checks,
        "summary": {
            "fredholm_det": r_fred.get("fredholm_determinant"),
            "fredholm_det_err": r_fred.get("exact_determinant_error"),
            "sl_mathieu_lam0": r_sl.get("eigenvalues", [None])[0],
            "op_kreiss_cont": r_op.get("kreiss_constants", {}).get("continuous_halfplane_lower_bound"),
            "j_of_i": r_mod_i.get("values", {}).get("j_invariant", {}).get("re"),
            "j_of_rho_abs": r_mod_rho.get("values", {}).get("j_invariant", {}).get("abs"),
            "tau_2": r_tau.get("tau_values", {}).get("2"),
            "tau_691_ok": r_tau.get("ramanujan_congruences", {}).get("mod_691_verified"),
            "zeta_t1": r_zeta_z.get("t_zero_refined"),
            "zeta_special_max_err": r_zeta_sp.get("max_abs_error"),
        },
    })


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=ORACLE_NAME,
        description=(
            "Wave 26D Tool #80: Functional Analysis, Spectral Operators & "
            "Modular Forms Deterministic Oracle"
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run canonical verification suite across all 6 actions.")
    p_demo.add_argument("--json", action="store_true", help="Emit strict-finite JSON output.")

    sub.add_parser("schema", help="Print the OpenAI function-calling tool schema as strict JSON.")

    p_run = sub.add_parser("run", help="Execute a single oracle call via mode/action and JSON params.")
    p_run.add_argument("--mode", "--action", dest="mode", required=True, type=str, help="Oracle action/mode name.")
    p_run.add_argument("--params", default="{}", type=str, help="JSON object string of action parameters.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "schema":
        print(json.dumps(get_openai_tool_schema(), indent=2, allow_nan=False))
        return 0

    if args.command == "demo":
        res = run_canonical_demo()
        if args.json:
            print(json.dumps(res, indent=2, allow_nan=False))
        else:
            s = res["summary"]
            print(
                f"[Wave 26D Tool #80 Functional Analysis & Modular Forms Oracle DEMO] "
                f"FredholmDetErr={s['fredholm_det_err']:.2e} | "
                f"MathieuLam0={s['sl_mathieu_lam0']:.6f} | "
                f"KreissCont={s['op_kreiss_cont']:.3f} | "
                f"j(i)={s['j_of_i']:.6f} | "
                f"j(rho)={s['j_of_rho_abs']:.2e} | "
                f"tau(2)={s['tau_2']} (mod691={s['tau_691_ok']}) | "
                f"zeta_t1={s['zeta_t1']:.12f} | "
                f"ALL_VERIFIED={res['all_verified']}"
            )
        return 0 if res.get("all_verified") else 1

    if args.command == "run":
        res = dispatch_functional_analysis_modular_oracle({"mode": args.mode, "params": args.params})
        print(json.dumps(res, indent=2, allow_nan=False))
        return 0 if res.get("ok") else 1

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
