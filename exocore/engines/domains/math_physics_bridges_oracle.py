#!/usr/bin/env python3
"""Wave 29A Tool #83: Deep Mathematical Physics, Topological/Geometric Bridges,
Ricci Flow, Hodge DEC, E_8/LLL/PSLQ, Gowers Norms, Information Geometry /
Holography & Knot/TQFT Deterministic Oracle.

100% deterministic, zero-fabrication graduate-level mathematical physics &
cross-domain bridges verification oracle built purely on Python stdlib + NumPy
(ZERO scipy/sympy required, ZERO eval/exec/compile/__import__, ZERO subprocess/
shell=True, ZERO pickle/marshal/yaml, ZERO network, strict resource/iteration
caps, guaranteed strict finite JSON via `json.dumps(..., allow_nan=False)` on
EVERY return path).

Seven Deep Mathematical Physics & Topological/Geometric Bridges:
  1. `chern_weil_index_oracle`:
     - Exact matrix Chern character ch(F) = tr exp((i/(2*pi)) F) via scaling-
       and-squaring Pade [13/13] cross-checked against Taylor series / eigen-
       decomposition, 1st/2nd/k-th Chern numbers c_1, c_2, ..., c_r via Newton
       identities, integrated topological bundles (Dirac U(1) monopole on S^2,
       2D Qi-Wu-Zhang Brillouin-zone Fukui-Hatsugai-Suzuki Chern insulator,
       4D BPST SU(2) self-dual/anti-self-dual instanton c_2 = +-1).
     - Exact Gauss-Bonnet-Chern 2D curvature integral (1/(2*pi)) int K dA = chi
       on smooth closed surfaces (sphere, triaxial ellipsoid, torus) AND exact
       3D embedded watertight triangulated genus-g surfaces (chi = 2 - 2g) via
       Descartes-Gauss-Bonnet angle defects.
     - 1D Su-Schrieffer-Heeger (SSH) / generalized chiral Dirac operator index
       theorem verifying bulk winding number nu = edge chiral zero-mode index
       n_+ - n_- and McKean-Singer heat-kernel supertrace Tr(Gamma e^{-t H^2}).

  2. `ricci_flow_perelman_oracle`:
     - Continuous 2D/3D Ricci flow: round S^n shrinking extinction time
       T = R_0^2 / (2(n-1)) and 3D Berger / triaxial SU(2)-invariant S^3
       Milnor Ricci flow dg/dt = -2 Ric verifying strict anisotropy decay to
       round S^3, Perelman F-functional & W-entropy monotonicity (dF/dt >= 0,
       dW/dt >= 0 along conjugate heat flow, including inhomogeneous S^2 x S^1
       backward conjugate heat PDE check).
     - Discrete Ollivier-Ricci curvature kappa(u, v) = 1 - W_1(mu_u, mu_v)/d(u, v)
       on arbitrary weighted graphs via exact Dijkstra APSP + exact Bland-rule
       Transportation Simplex W_1 optimal transport with primal-dual strong
       duality certificate (positive on cliques, zero on cycles/torus grids,
       negative on trees/hyperbolic graphs).

  3. `hodge_dec_cohomology_oracle`:
     - Exact Discrete Exterior Calculus (DEC) incidence/coboundary matrices
       d_0, d_1 on arbitrary simplicial complexes (vertices, edges, triangles)
       and topological presets (torus, sphere, disk, annulus, circle,
       figure_eight, projective_plane, klein_bottle).
     - Exact integer proof d_1 d_0 = 0, combinatorial/weighted Hodge Laplacians
       Delta_0, Delta_1, Delta_2, exact Hodge decomposition
       omega = d_0 alpha + d_1^T beta + gamma_harm with mutual orthogonality,
       Pythagorean energy & harmonicity proofs, exact Q-rank Betti numbers
       beta_0, beta_1, beta_2 cross-checked against ker(Delta_k), and exact
       Euler-Poincare identity V - E + F = beta_0 - beta_1 + beta_2.

  4. `lattice_sphere_pslq_oracle`:
     - Exact E_8 root lattice Gram matrix (rank 8, exact det = 1 unimodular,
       even lattice, 240 minimal norm-2 roots verified via Fincke-Pohst sphere
       enumeration, Viazovska exact packing density Delta_8 = pi^4 / 384) and
       D_4 / A_2 / A_3 / Z^d comparison.
     - Exact Fraction Lenstra-Lenstra-Lovasz (LLL) lattice basis reduction with
       unimodular transform U (|det U| = 1), exact size reduction, exact Lovasz
       condition & Hermite factor bound verification.
     - High-precision Decimal Ferguson-Bailey PSLQ + LLL integer relation
       finder discovering exact integer relations sum c_i x_i = 0 (Machin's
       formula, golden ratio phi^2 - phi - 1 = 0, cos(2*pi/5) minimal
       polynomial, zeta(2) = pi^2/6, zeta(4) = pi^4/90, BBP pi, sqrt(2)+sqrt(3),
       and custom high-precision real vectors) with exclusion norm bounds.

  5. `additive_combinatorics_gowers_oracle`:
     - Exact discrete Gowers uniformity norms ||f||_{U^1}, ||f||_{U^2}
       (verified via exact Fourier identity ||f||_{U^2}^4 = sum |f_hat(r)|^4),
       and ||f||_{U^3} over Z/NZ (including quadratic phase U^2-small/U^3=1
       counterexample and Gowers monotonicity).
     - Exact cyclic & integer 3-term arithmetic progression (3-AP) counts vs
       random density p^3 N^2 + exact Fourier 3-AP identity, Fourier bias
       max_{r!=0} |f_hat(r)|, Sidon (B_2) set & additive energy E(A) = N^3
       ||1_A||_{U^2}^4 verification, and exact Donoho-Stark (plus prime-N Tao)
       discrete uncertainty principle |supp(f)| * |supp(f_hat)| >= N.

  6. `info_geom_holography_oracle`:
     - Exact Fisher-Rao metric tensor, inverse, eigenvalues & geodesic distance
       on categorical simplex and exponential-family manifolds (analytic vs
       log-partition Hessian verification).
     - KL / Bregman divergence generalized Amari Pythagorean theorem
       D(p||r) = D(p||q) + D(q||r) for exact m- and e-orthogonal projections.
     - Quantum 2-qubit (up to d<=16) Uhlmann fidelity, Bures distance & angle,
       Fubini-Study pure-state identity, trace distance Fuchs-van de Graaf
       bounds, and SLD Quantum Fisher Information.
     - Discrete Ryu-Takayanagi minimal-cut holographic entanglement entropy on
       hyperbolic/tensor-network and custom weighted graphs via exact Dinic
       max-flow/min-cut verifying Subadditivity, Araki-Lieb, Strong
       Subadditivity S(AB)+S(BC) >= S(B)+S(ABC), and Monogamy of Mutual
       Information I_3(A:B:C) <= 0.

  7. `knot_tqft_jones_oracle`:
     - Exact integer Laurent-polynomial Kauffman bracket <D>(A) and normalized
       Jones polynomial V_K(t) from braid closures, KnotAtlas PD codes, signed
       Gauss codes, and canonical presets (unknot, twisted unknot, Hopf link,
       right/left trefoils with chirality proof, amphichiral figure-eight,
       cinquefoil, three-twist, Whitehead link), plus V_K(1)=(-2)^{c-1},
       knot determinant |V_K(-1)|, and WRT Chern-Simons root-of-unity values.
     - Exact SU(2)_k Chern-Simons TQFT modular S- and T-matrices verifying
       S^2 = I, (ST)^3 = I, quantum dimensions d_a, and Verlinde fusion rule
       integer multiplicities N_{a,b}^m with associativity & q-dim homomorphism.
"""
from __future__ import annotations

import argparse
from collections import deque
import copy
import decimal
from decimal import Decimal
from fractions import Fraction
import json
import math
import re
from typing import Any, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Module Metadata & Strict Fail-Closed Resource Caps
# ---------------------------------------------------------------------------
ORACLE_NAME = "math_physics_bridges_oracle"
ORACLE_VERSION = "1.0.0"
TOOL_NUMBER = 83
SCHEMA_VERSION = "exocore.math_physics_bridges_oracle.v1"

SUPPORTED_ACTIONS: tuple[str, ...] = (
    "chern_weil_index_oracle",
    "ricci_flow_perelman_oracle",
    "hodge_dec_cohomology_oracle",
    "lattice_sphere_pslq_oracle",
    "additive_combinatorics_gowers_oracle",
    "info_geom_holography_oracle",
    "knot_tqft_jones_oracle",
)
VALID_ACTIONS = SUPPORTED_ACTIONS

# Global serialization & input security caps (enforced BEFORE allocations/loops)
MAX_JSON_ARG_BYTES = 262_144
MAX_STRING_LEN = 2_048
MAX_ERROR_CHARS = 480
MAX_NESTING_DEPTH = 32
MAX_SERIALIZE_ARRAY = 32_768
MAX_INPUT_LIST_LEN = 4_096

# Action 1: Chern-Weil & Index Theorem caps
MAX_CW_RANK = 24
MAX_CW_ENTRY_ABS = 1e6
MAX_CW_QUAD_N = 96
MAX_CW_BZ_GRID = 48
MAX_CW_GENUS = 30
MAX_SSH_CELLS = 96
MAX_SSH_RANGE = 6
MAX_SSH_KGRID = 512

# Action 2: Ricci Flow, Perelman & Ollivier-Ricci caps
MAX_RICCI_DIM = 10
MAX_RICCI_STEPS = 2_000
MAX_RICCI_RADIUS = 1e4
MAX_RICCI_PDE_N = 64
MAX_GRAPH_NODES = 64
MAX_GRAPH_EDGES = 512
MAX_OT_PIVOTS = 5_000

# Action 3: Hodge DEC & Simplicial Cohomology caps
MAX_DEC_VERTICES = 128
MAX_DEC_EDGES = 384
MAX_DEC_TRIANGLES = 256

# Action 4: Lattice / E8 / LLL / PSLQ caps
MAX_LLL_DIM = 16
MAX_LLL_ITERS = 4_000
MAX_LLL_ENTRY_ABS = 1e12
MAX_PSLQ_DIM = 12
MAX_PSLQ_ITERS = 1_500
MIN_PSLQ_PREC = 28
MAX_PSLQ_PREC = 80
DEFAULT_PSLQ_PREC = 60
MAX_FP_ENUM_VECTORS = 1_000

# Action 5: Additive Combinatorics & Gowers caps
MAX_GOWERS_N_U3 = 512
MAX_GOWERS_N_U2 = 2_048

# Action 6: Info Geometry & Ryu-Takayanagi Holography caps
MAX_INFO_DIM = 64
MAX_QUANTUM_DIM = 16
MAX_RT_NODES = 128
MAX_RT_EDGES = 512
MAX_RT_DEPTH = 5
MAX_MAXENT_ITERS = 100

# Action 7: Knot / Kauffman / Jones & SU(2)_k TQFT caps
MAX_KNOT_CROSSINGS = 14
MAX_BRAID_STRANDS = 10
MAX_BRAID_LEN = 14
MAX_TQFT_LEVEL = 24


# ---------------------------------------------------------------------------
# OpenAI Function-Calling Tool Schema
# ---------------------------------------------------------------------------
TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": ORACLE_NAME,
        "description": (
            "100% deterministic, zero-fabrication Wave 29A Tool #83: Deep Mathematical Physics, "
            "Topological/Geometric Bridges, Ricci Flow, Hodge DEC, E_8/LLL/PSLQ, Gowers Norms, "
            "Information Geometry/Holography & Knot/TQFT Oracle (pure Python stdlib + NumPy ONLY; "
            "zero scipy/sympy; zero eval/exec/compile/shell=True/pickle/yaml; strict finite JSON "
            "on every return path). "
            "Actions/Modes: "
            "`chern_weil_index_oracle` (exact matrix Chern character ch(F)=tr exp((i/2pi)F), "
            "Chern numbers c_1/c_2 incl. Dirac monopole, 2D QWZ Chern insulator & 4D BPST SU(2) "
            "instanton, Gauss-Bonnet-Chern on sphere/ellipsoid/torus/genus-g surfaces, and 1D SSH/"
            "chiral Dirac index theorem + McKean-Singer supertrace); "
            "`ricci_flow_perelman_oracle` (continuous 2D/3D Ricci flow on round S^n & 3D Berger S^3 "
            "with singularity time T=R_0^2/(2(n-1)), anisotropy decay, Perelman F & W monotonicity, "
            "and discrete Ollivier-Ricci curvature via exact shortest-path & Bland-rule W_1 OT LP); "
            "`hodge_dec_cohomology_oracle` (exact DEC coboundaries d_0, d_1 with d_1 d_0=0 proof, "
            "Hodge Laplacians Delta_0/1/2, exact orthogonal Hodge decomposition of 1-cochains, "
            "exact Q-rank Betti numbers beta_0/1/2, and Euler-Poincare V-E+F=beta_0-beta_1+beta_2); "
            "`lattice_sphere_pslq_oracle` (exact E_8 unimodular even root lattice det=1 & 240 roots "
            "& Viazovska Delta_8=pi^4/384 vs D_4/A_2, exact Fraction LLL lattice basis reduction, "
            "and high-precision Decimal PSLQ + LLL integer relation finder for Machin/phi/cos(2pi/5)/"
            "zeta(2)/BBP/custom vectors); "
            "`additive_combinatorics_gowers_oracle` (exact Gowers U^2 & U^3 norms over Z/NZ with "
            "Fourier identity ||f||_{U^2}^4 = sum|f_hat|^4, exact 3-AP count vs p^3 N^2, Fourier bias, "
            "Sidon B_2 & additive energy check, and Donoho-Stark + Tao uncertainty principle); "
            "`info_geom_holography_oracle` (Fisher-Rao metric on categorical & exponential families, "
            "KL/Bregman Amari Pythagorean theorem for e/m-projections, 2-qubit Bures/Fubini-Study "
            "distance & Uhlmann fidelity & QFI, and discrete Ryu-Takayanagi minimal-cut holographic "
            "entanglement entropy verifying SSA & MMI I_3<=0); "
            "`knot_tqft_jones_oracle` (exact Laurent-polynomial Kauffman bracket & Jones polynomial "
            "V_K(t) from braids/PD/Gauss codes with trefoil chirality & figure-eight amphichirality "
            "proofs, plus SU(2)_k Chern-Simons modular S/T matrices & Verlinde fusion rules N_{ij}^m)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "mode": {
                    "type": "string",
                    "enum": list(SUPPORTED_ACTIONS),
                    "description": "Mathematical physics bridge oracle action to execute.",
                },
                "params": {
                    "type": "object",
                    "description": (
                        "Action-specific parameters object: "
                        "`chern_weil_index_oracle` -> {op?, F?, F_real?, F_imag?, bundle?, charge?, m?, rho?, bz_grid?, surface?, genus?, R?, r?, axes?, n_quad?, perturb?, v?, w?, hoppings?, n_cells?, heat_times?}; "
                        "`ricci_flow_perelman_oracle` -> {op?, dim?, R0?, A?, B?, C?, t_frac?, t_max?, tau0?, steps?, include_inhomogeneous_pde?, preset?, n_nodes?, edges?, alpha?, k?, m?, depth?, degree?}; "
                        "`hodge_dec_cohomology_oracle` -> {preset?, n_vertices?, edges?, triangles?, omega?, hodge_star_0?, hodge_star_1?, hodge_star_2?, auto_edges?}; "
                        "`lattice_sphere_pslq_oracle` -> {op?, lattice?, basis?, delta?, preset?, x?, precision_digits?, max_iters?, max_coeff?, algorithm?}; "
                        "`additive_combinatorics_gowers_oracle` -> {N?, preset?, subset?, values?, compute_u3?, freq?, step?, k?}; "
                        "`info_geom_holography_oracle` -> {op?, p?, q?, r?, family?, mu?, sigma?, theta?, T_matrix?, h?, projection?, joint_p?, r_x?, r_y?, C?, b?, bregman?, rho?, sigma_state?, psi?, phi?, H?, preset?, mix_p?, depth?, n_nodes?, edges?, boundary?, A?, B?, C_region?}; "
                        "`knot_tqft_jones_oracle` -> {op?, preset?, braid?, pd_code?, signs?, gauss_code?, knot_a?, knot_b?, k?, tqft_level?}."
                    ),
                },
            },
            "required": ["mode", "params"],
        },
    },
}

# Standard catalog & discovery aliases
OPENAI_TOOL_SCHEMA = TOOL_SCHEMA
OPENAI_MATH_PHYSICS_BRIDGES_ORACLE_TOOL_SCHEMA = TOOL_SCHEMA
MATH_PHYSICS_BRIDGES_ORACLE_TOOL_SCHEMA = TOOL_SCHEMA


def get_openai_tool_schema() -> dict[str, Any]:
    """Return a clean deep copy of the OpenAI function-calling schema for Tool #83."""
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
    """Recursively enforce nesting, container length, string length, and finite float caps."""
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
            _check_input_nesting(item, _depth + 1)
    elif isinstance(obj, str):
        if len(obj) > MAX_STRING_LEN:
            raise ValueError(f"Input string exceeds maximum length ({MAX_STRING_LEN})")
    elif isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite floating-point input rejected: {obj!r}")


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
    if isinstance(obj, Fraction):
        return {"num": int(obj.numerator), "den": int(obj.denominator), "float": float(obj)}
    if isinstance(obj, Decimal):
        val = float(obj)
        if not math.isfinite(val):
            raise ValueError(f"Non-finite Decimal value detected: {obj!r}")
        return 0.0 if val == 0.0 else val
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


def _as_bool(val: Any, name: str, *, default: bool | None = None) -> bool:
    if val is None:
        if default is not None:
            return default
        raise ValueError(f"Missing required boolean parameter '{name}'")
    if not isinstance(val, bool):
        raise ValueError(f"Parameter '{name}' must be a boolean, got {type(val).__name__}")
    return val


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
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        raise ValueError(f"Parameter '{name}' must be an integer, got {type(val).__name__}")
    iv = int(val)
    if min_val is not None and iv < min_val:
        raise ValueError(f"Parameter '{name}' must be >= {min_val}, got {iv}")
    if max_val is not None and iv > max_val:
        raise ValueError(f"Parameter '{name}' must be <= {max_val}, got {iv}")
    return iv


def _as_float(
    val: Any,
    name: str,
    *,
    default: float | None = None,
    min_val: float | None = None,
    max_val: float | None = None,
    strictly_positive: bool = False,
) -> float:
    if val is None:
        if default is not None:
            return default
        raise ValueError(f"Missing required numeric parameter '{name}'")
    if isinstance(val, bool) or not isinstance(val, (int, float, np.integer, np.floating)):
        raise ValueError(f"Parameter '{name}' must be a finite real number, got {type(val).__name__}")
    fv = float(val)
    if not math.isfinite(fv):
        raise ValueError(f"Parameter '{name}' must be finite, got {val!r}")
    if strictly_positive and fv <= 0.0:
        raise ValueError(f"Parameter '{name}' must be > 0, got {fv}")
    if min_val is not None and fv < min_val:
        raise ValueError(f"Parameter '{name}' must be >= {min_val}, got {fv}")
    if max_val is not None and fv > max_val:
        raise ValueError(f"Parameter '{name}' must be <= {max_val}, got {fv}")
    return fv


def _parse_complex_entry(val: Any, name: str, max_abs: float = MAX_CW_ENTRY_ABS) -> complex:
    if isinstance(val, bool):
        raise ValueError(f"Complex entry in '{name}' cannot be boolean")
    if isinstance(val, (int, float, np.integer, np.floating)):
        fv = float(val)
        if not math.isfinite(fv) or abs(fv) > max_abs:
            raise ValueError(f"Entry in '{name}' out of finite bounds (|v| <= {max_abs})")
        return complex(fv, 0.0)
    if isinstance(val, dict):
        re_v = _as_float(val.get("re", val.get("real", 0.0)), f"{name}.re", min_val=-max_abs, max_val=max_abs)
        im_v = _as_float(val.get("im", val.get("imag", 0.0)), f"{name}.im", min_val=-max_abs, max_val=max_abs)
        return complex(re_v, im_v)
    if isinstance(val, (list, tuple)) and len(val) == 2:
        re_v = _as_float(val[0], f"{name}[0]", min_val=-max_abs, max_val=max_abs)
        im_v = _as_float(val[1], f"{name}[1]", min_val=-max_abs, max_val=max_abs)
        return complex(re_v, im_v)
    raise ValueError(f"Unsupported complex entry type in '{name}': {type(val).__name__}")


def _as_complex_matrix(
    raw: Any,
    name: str,
    *,
    max_dim: int = MAX_CW_RANK,
    square: bool = True,
    max_abs: float = MAX_CW_ENTRY_ABS,
) -> np.ndarray:
    if not isinstance(raw, (list, tuple)) or len(raw) == 0:
        raise ValueError(f"Parameter '{name}' must be a non-empty 2D matrix")
    rows = len(raw)
    if rows > max_dim:
        raise ValueError(f"Matrix '{name}' row count {rows} exceeds cap {max_dim}")
    first = raw[0]
    if not isinstance(first, (list, tuple)) or len(first) == 0:
        raise ValueError(f"Matrix '{name}' rows must be non-empty lists")
    cols = len(first)
    if cols > max_dim:
        raise ValueError(f"Matrix '{name}' col count {cols} exceeds cap {max_dim}")
    if square and rows != cols:
        raise ValueError(f"Matrix '{name}' must be square, got {rows}x{cols}")
    mat = np.zeros((rows, cols), dtype=np.complex128)
    for i, row in enumerate(raw):
        if not isinstance(row, (list, tuple)) or len(row) != cols:
            raise ValueError(f"Matrix '{name}' row {i} must have length {cols}")
        for j, entry in enumerate(row):
            mat[i, j] = _parse_complex_entry(entry, f"{name}[{i}][{j}]", max_abs=max_abs)
    return mat


def _as_real_vector(
    raw: Any,
    name: str,
    *,
    min_len: int = 1,
    max_len: int = MAX_INPUT_LIST_LEN,
    max_abs: float = 1e12,
) -> np.ndarray:
    if not isinstance(raw, (list, tuple)):
        raise ValueError(f"Parameter '{name}' must be a list of numbers, got {type(raw).__name__}")
    if len(raw) < min_len or len(raw) > max_len:
        raise ValueError(f"Vector '{name}' length {len(raw)} must be in [{min_len}, {max_len}]")
    arr = np.zeros(len(raw), dtype=np.float64)
    for i, x in enumerate(raw):
        arr[i] = _as_float(x, f"{name}[{i}]", min_val=-max_abs, max_val=max_abs)
    return arr


def _as_prob_vector(raw: Any, name: str, *, min_len: int = 2, max_len: int = MAX_INFO_DIM, strictly_positive: bool = True) -> np.ndarray:
    v = _as_real_vector(raw, name, min_len=min_len, max_len=max_len, max_abs=1e6)
    if strictly_positive:
        if np.any(v <= 0.0):
            raise ValueError(f"Probability vector '{name}' must have strictly positive entries")
    else:
        if np.any(v < 0.0):
            raise ValueError(f"Probability vector '{name}' must have nonnegative entries")
    s = float(np.sum(v))
    if s <= 0.0 or abs(s - 1.0) > 1e-6:
        raise ValueError(f"Probability vector '{name}' must sum to 1 (within 1e-6), got sum={s}")
    return v / s


def _complex_dict(z: complex) -> dict[str, float]:
    re_v = 0.0 if abs(z.real) == 0.0 else float(z.real)
    im_v = 0.0 if abs(z.imag) == 0.0 else float(z.imag)
    return {"re": re_v, "im": im_v, "abs": float(abs(z))}


# ---------------------------------------------------------------------------
# Pure Stdlib + NumPy Mathematical Primitives
# ---------------------------------------------------------------------------
def _build_pade_coeffs(order: int = 13) -> tuple[float, ...]:
    """Exact diagonal Pade [p/p] coefficients for exp(x): b_k = (2p-k)! p! / ((2p)! k! (p-k)!)."""
    p = order
    denom_base = math.factorial(2 * p)
    pfac = math.factorial(p)
    coeffs: list[float] = []
    for k in range(p + 1):
        num = math.factorial(2 * p - k) * pfac
        den = denom_base * math.factorial(k) * math.factorial(p - k)
        coeffs.append(float(Fraction(num, den)))
    return tuple(coeffs)


_PADE13_B: tuple[float, ...] = _build_pade_coeffs(13)


def _mat_exp_pade(X: np.ndarray) -> np.ndarray:
    """High-accuracy matrix exponential exp(X) via scaling-and-squaring Pade [13/13] (pure NumPy)."""
    A = np.asarray(X, dtype=np.complex128)
    n = A.shape[0]
    if n == 0:
        return np.zeros((0, 0), dtype=np.complex128)
    norm_inf = float(np.linalg.norm(A, ord=np.inf))
    if not math.isfinite(norm_inf):
        raise ValueError("Non-finite matrix norm in matrix exponential")
    if norm_inf == 0.0:
        return np.eye(n, dtype=np.complex128)
    # Scale by 2^s so ||A_scaled||_inf <= 0.5 -> Pade [13/13] error < 1e-30 << eps_mach
    s = max(0, int(math.ceil(math.log2(norm_inf / 0.5)))) if norm_inf > 0.5 else 0
    if s > 40:
        raise ValueError(f"Matrix norm {norm_inf:.3e} too large for safe matrix exponential scaling")
    As = A / (2.0 ** s)
    I_n = np.eye(n, dtype=np.complex128)
    A2 = As @ As
    A4 = A2 @ A2
    A6 = A4 @ A2
    b = _PADE13_B
    # Higham (2005) factored evaluation of U (odd) and V (even)
    U = As @ (
        A6 @ (b[13] * A6 + b[11] * A4 + b[9] * A2)
        + b[7] * A6 + b[5] * A4 + b[3] * A2 + b[1] * I_n
    )
    V = (
        A6 @ (b[12] * A6 + b[10] * A4 + b[8] * A2)
        + b[6] * A6 + b[4] * A4 + b[2] * A2 + b[0] * I_n
    )
    R = np.linalg.solve(V - U, V + U)
    for _ in range(s):
        R = R @ R
    if not np.all(np.isfinite(R)):
        raise ValueError("Matrix exponential overflowed to non-finite values")
    return R


def _mat_exp_taylor(X: np.ndarray, max_terms: int = 80, tol: float = 1e-15) -> np.ndarray:
    """Independent Taylor series exp(X) = sum X^k / k! with scaling for cross-checking."""
    A = np.asarray(X, dtype=np.complex128)
    n = A.shape[0]
    norm_inf = float(np.linalg.norm(A, ord=np.inf))
    s = max(0, int(math.ceil(math.log2(norm_inf / 0.25)))) if norm_inf > 0.25 else 0
    if s > 40:
        raise ValueError("Matrix norm too large for Taylor exponential")
    As = A / (2.0 ** s)
    acc = np.eye(n, dtype=np.complex128)
    term = np.eye(n, dtype=np.complex128)
    for k in range(1, max_terms + 1):
        term = (term @ As) / float(k)
        acc = acc + term
        if float(np.linalg.norm(term, ord=np.inf)) <= tol * max(1.0, float(np.linalg.norm(acc, ord=np.inf))):
            break
    for _ in range(s):
        acc = acc @ acc
    return acc


def _exact_rational_rank(rows: list[list[Fraction]]) -> int:
    """Exact rank over Q via exact Fraction Gaussian elimination."""
    if not rows or not rows[0]:
        return 0
    m = len(rows)
    n = len(rows[0])
    mat = [[Fraction(x) for x in r] for r in rows]
    rank = 0
    for col in range(n):
        pivot = None
        for r in range(rank, m):
            if mat[r][col] != 0:
                pivot = r
                break
        if pivot is None:
            continue
        if pivot != rank:
            mat[rank], mat[pivot] = mat[pivot], mat[rank]
        piv_val = mat[rank][col]
        for r in range(rank + 1, m):
            if mat[r][col] != 0:
                factor = mat[r][col] / piv_val
                mat[r][col] = Fraction(0)
                for c in range(col + 1, n):
                    if mat[rank][c] != 0:
                        mat[r][c] -= factor * mat[rank][c]
        rank += 1
        if rank == m:
            break
    return rank


def _exact_rational_det(matrix: list[list[Fraction]]) -> Fraction:
    """Exact determinant over Q via Fraction Gaussian elimination."""
    n = len(matrix)
    if n == 0:
        return Fraction(1)
    mat = [[Fraction(x) for x in row] for row in matrix]
    det = Fraction(1)
    swaps = 0
    for col in range(n):
        pivot = None
        for r in range(col, n):
            if mat[r][col] != 0:
                pivot = r
                break
        if pivot is None:
            return Fraction(0)
        if pivot != col:
            mat[col], mat[pivot] = mat[pivot], mat[col]
            swaps += 1
        piv_val = mat[col][col]
        det *= piv_val
        for r in range(col + 1, n):
            if mat[r][col] != 0:
                factor = mat[r][col] / piv_val
                mat[r][col] = Fraction(0)
                for c in range(col + 1, n):
                    if mat[col][c] != 0:
                        mat[r][c] -= factor * mat[col][c]
    return -det if (swaps % 2 == 1) else det


def _dec_pi_agm(prec: int) -> Decimal:
    """Compute pi to `prec` digits via Gauss-Legendre AGM (completely independent of arctan!)."""
    with decimal.localcontext() as ctx:
        ctx.prec = prec + 14
        a = Decimal(1)
        b = Decimal(1) / Decimal(2).sqrt()
        t = Decimal("0.25")
        p = Decimal(1)
        for _ in range(12):
            an = (a + b) / Decimal(2)
            bn = (a * b).sqrt()
            diff = a - an
            t = t - p * diff * diff
            p *= Decimal(2)
            a, b = an, bn
            if abs(a - b) < Decimal(10) ** (-(prec + 8)):
                break
        pi_val = (a + b) * (a + b) / (Decimal(4) * t)
    with decimal.localcontext() as ctx:
        ctx.prec = prec
        return +pi_val


def _dec_arctan_inv_int(k: int, prec: int) -> Decimal:
    """Compute arctan(1/k) for integer k >= 2 via alternating Taylor series to `prec` digits."""
    with decimal.localcontext() as ctx:
        ctx.prec = prec + 14
        inv_k = Decimal(1) / Decimal(k)
        inv_k2 = inv_k * inv_k
        term = inv_k
        total = term
        eps = Decimal(10) ** (-(prec + 10))
        n = 1
        while abs(term) > eps and n < 5000:
            term = -term * inv_k2
            total += term / Decimal(2 * n + 1)
            n += 1
    with decimal.localcontext() as ctx:
        ctx.prec = prec
        return +total


def _dec_cos(x: Decimal, prec: int) -> Decimal:
    """Compute cos(x) to `prec` digits via range-reduced Taylor series."""
    with decimal.localcontext() as ctx:
        ctx.prec = prec + 14
        pi_v = _dec_pi_agm(prec + 12)
        two_pi = Decimal(2) * pi_v
        xr = x % two_pi
        if xr > pi_v:
            xr -= two_pi
        x2 = xr * xr
        term = Decimal(1)
        total = term
        eps = Decimal(10) ** (-(prec + 10))
        k = 1
        while abs(term) > eps and k < 2000:
            term = -term * x2 / Decimal((2 * k - 1) * (2 * k))
            total += term
            k += 1
    with decimal.localcontext() as ctx:
        ctx.prec = prec
        return +total


def _dec_bernoulli_even(max_2k: int) -> dict[int, Fraction]:
    """Exact even Bernoulli numbers B_2, B_4, ..., B_{max_2k} via Akiyama-Tanigawa."""
    n_max = max_2k
    A: list[Fraction] = []
    out: dict[int, Fraction] = {}
    for m in range(n_max + 1):
        A.append(Fraction(1, m + 1))
        for j in range(m, 0, -1):
            A[j - 1] = Fraction(j) * (A[j - 1] - A[j])
        if m >= 2 and m % 2 == 0:
            out[m] = A[0]
    return out


_EVEN_BERNOULLI: dict[int, Fraction] = _dec_bernoulli_even(40)


def _dec_zeta_int_euler_maclaurin(s: int, prec: int) -> Decimal:
    """Compute zeta(s) for integer s >= 2 directly from sum n^{-s} + Euler-Maclaurin (independent of pi!)."""
    with decimal.localcontext() as ctx:
        ctx.prec = prec + 16
        N = 45
        total = Decimal(0)
        for n in range(1, N):
            total += Decimal(1) / (Decimal(n) ** s)
        N_dec = Decimal(N)
        # Integral tail N^{1-s}/(s-1) + (1/2) N^{-s}
        total += (N_dec ** (1 - s)) / Decimal(s - 1) + Decimal("0.5") / (N_dec ** s)
        # Euler-Maclaurin Bernoulli corrections: sum_{k=1}^K (B_{2k}/(2k)!) * s(s+1)...(s+2k-2) * N^{-(s+2k-1)}
        eps = Decimal(10) ** (-(prec + 10))
        for k in range(1, 20):
            b2k = _EVEN_BERNOULLI[2 * k]
            # Pochhammer (s)_{2k-1} / (2k)!
            num = 1
            for j in range(2 * k - 1):
                num *= (s + j)
            coeff = b2k * Fraction(num, math.factorial(2 * k))
            term = (Decimal(coeff.numerator) / Decimal(coeff.denominator)) / (N_dec ** (s + 2 * k - 1))
            total += term
            if abs(term) < eps:
                break
    with decimal.localcontext() as ctx:
        ctx.prec = prec
        return +total


def _dec_bbp_sum(offset: int, prec: int) -> Decimal:
    """Compute S_offset = sum_{k>=0} 1 / (16^k * (8k + offset)) to `prec` digits."""
    with decimal.localcontext() as ctx:
        ctx.prec = prec + 14
        total = Decimal(0)
        p16 = Decimal(1)
        eps = Decimal(10) ** (-(prec + 10))
        for k in range(500):
            term = Decimal(1) / (p16 * Decimal(8 * k + offset))
            total += term
            if term < eps:
                break
            p16 *= Decimal(16)
    with decimal.localcontext() as ctx:
        ctx.prec = prec
        return +total


def _dijkstra_apsp(n_nodes: int, adj: list[list[tuple[int, float]]]) -> np.ndarray:
    """Exact all-pairs shortest path distance matrix for positive-weight undirected/directed graph."""
    import heapq

    dist = np.full((n_nodes, n_nodes), np.inf, dtype=np.float64)
    for src in range(n_nodes):
        dist[src, src] = 0.0
        pq: list[tuple[float, int]] = [(0.0, src)]
        while pq:
            d, u = heapq.heappop(pq)
            if d > dist[src, u]:
                continue
            for v, w in adj[u]:
                nd = d + w
                if nd < dist[src, v]:
                    dist[src, v] = nd
                    heapq.heappush(pq, (nd, v))
    return dist


def _exact_wasserstein1_transport(
    mu: np.ndarray,
    nu: np.ndarray,
    cost: np.ndarray,
) -> dict[str, Any]:
    """Exact W_1 optimal transport LP solver via Bland-rule Transportation Simplex (MODI).

    Guarantees finite termination without cycling even under degeneracy and emits a
    self-certifying Primal-Dual Strong Duality certificate:
      primal_obj = sum_{i,j} pi_{ij} c_{ij} == sum_i u_i mu_i + sum_j v_j nu_j = dual_obj
      with pi >= 0, row/col marginals exact, and u_i + v_j <= c_{ij} everywhere!
    """
    a = np.asarray(mu, dtype=np.float64).copy()
    b = np.asarray(nu, dtype=np.float64).copy()
    C = np.asarray(cost, dtype=np.float64)
    m = len(a)
    n = len(b)
    if m == 0 or n == 0:
        raise ValueError("Empty probability support in Wasserstein-1 solver")
    a = a / float(np.sum(a))
    b = b / float(np.sum(b))

    # 1. Initial spanning-tree BFS via North-West Corner (always yields exactly m + n - 1 tree edges!)
    pi = np.zeros((m, n), dtype=np.float64)
    basis: set[tuple[int, int]] = set()
    rem_a = a.copy()
    rem_b = b.copy()
    i, j = 0, 0
    while True:
        basis.add((i, j))
        flow = min(rem_a[i], rem_b[j])
        pi[i, j] = flow
        rem_a[i] -= flow
        rem_b[j] -= flow
        if i == m - 1 and j == n - 1:
            break
        if i == m - 1:
            j += 1
        elif j == n - 1:
            i += 1
        elif rem_a[i] <= rem_b[j]:
            i += 1
        else:
            j += 1

    # 2. Bland-rule Transportation Simplex pivots
    tol = 1e-11
    u = np.zeros(m, dtype=np.float64)
    v = np.zeros(n, dtype=np.float64)
    pivots = 0
    optimal = False

    for pivots in range(1, MAX_OT_PIVOTS + 1):
        # Compute dual potentials u_i + v_j = C[i, j] on the spanning tree
        row_adj: list[list[int]] = [[] for _ in range(m)]
        col_adj: list[list[int]] = [[] for _ in range(n)]
        for bi, bj in basis:
            row_adj[bi].append(bj)
            col_adj[bj].append(bi)

        u_set = [False] * m
        v_set = [False] * n
        u = np.zeros(m, dtype=np.float64)
        v = np.zeros(n, dtype=np.float64)
        u[0] = 0.0
        u_set[0] = True
        q: deque[tuple[str, int]] = deque([("r", 0)])
        while q:
            kind, idx = q.popleft()
            if kind == "r":
                for cj in row_adj[idx]:
                    if not v_set[cj]:
                        v[cj] = C[idx, cj] - u[idx]
                        v_set[cj] = True
                        q.append(("c", cj))
            else:
                for ri in col_adj[idx]:
                    if not u_set[ri]:
                        u[ri] = C[ri, idx] - v[idx]
                        u_set[ri] = True
                        q.append(("r", ri))

        # Find entering cell using Bland's rule (first non-basic cell with reduced cost < -tol)
        enter: tuple[int, int] | None = None
        for ri in range(m):
            for cj in range(n):
                if (ri, cj) not in basis:
                    rc = C[ri, cj] - u[ri] - v[cj]
                    if rc < -tol:
                        enter = (ri, cj)
                        break
            if enter is not None:
                break

        if enter is None:
            optimal = True
            break

        # Find the unique cycle in basis U {enter} by BFS on bipartite tree from row enter[0] to col enter[1]
        ei, ej = enter
        parent: dict[tuple[str, int], tuple[str, int] | None] = {("r", ei): None}
        bq: deque[tuple[str, int]] = deque([("r", ei)])
        target = ("c", ej)
        found = False
        while bq:
            node = bq.popleft()
            if node == target:
                found = True
                break
            kind, idx = node
            if kind == "r":
                for cj in row_adj[idx]:
                    nxt = ("c", cj)
                    if nxt not in parent:
                        parent[nxt] = node
                        bq.append(nxt)
            else:
                for ri in col_adj[idx]:
                    nxt = ("r", ri)
                    if nxt not in parent:
                        parent[nxt] = node
                        bq.append(nxt)

        if not found:
            raise RuntimeError("Spanning tree invariant broken in Transportation Simplex")

        # Reconstruct path of bipartite nodes from ("r", ei) to ("c", ej)
        path: list[tuple[str, int]] = []
        cur: tuple[str, int] | None = target
        while cur is not None:
            path.append(cur)
            cur = parent[cur]
        path.reverse()
        # Path has even length 2k: r_0 - c_1 - r_2 - c_3 - ... - c_{2k-1}, plus entering edge (r_0, c_{2k-1})!
        # Alternating cells: enter is '+', then (r_0, c_1) is '-', (r_2, c_1) is '+', (r_2, c_3) is '-', ...
        plus_cells: list[tuple[int, int]] = [enter]
        minus_cells: list[tuple[int, int]] = []
        for idx_p in range(len(path) - 1):
            n1 = path[idx_p]
            n2 = path[idx_p + 1]
            cell = (n1[1], n2[1]) if n1[0] == "r" else (n2[1], n1[1])
            if idx_p % 2 == 0:
                minus_cells.append(cell)
            else:
                plus_cells.append(cell)

        # Minimum flow along minus_cells; Bland's rule picks lexicographically smallest tying minus cell to leave
        theta = min(pi[ci, cj] for ci, cj in minus_cells)
        leave_candidates = [cell for cell in minus_cells if pi[cell[0], cell[1]] <= theta + 1e-14]
        leave = min(leave_candidates)

        for ci, cj in plus_cells:
            pi[ci, cj] += theta
        for ci, cj in minus_cells:
            pi[ci, cj] = max(0.0, pi[ci, cj] - theta)

        basis.add(enter)
        basis.remove(leave)
        pi[leave[0], leave[1]] = 0.0

    # Verify strong LP duality certificate
    primal_obj = float(np.sum(pi * C))
    dual_obj = float(np.dot(u, a) + np.dot(v, b))
    row_err = float(np.max(np.abs(np.sum(pi, axis=1) - a)))
    col_err = float(np.max(np.abs(np.sum(pi, axis=0) - b)))
    dual_viol = float(np.max(u[:, None] + v[None, :] - C))
    duality_gap = abs(primal_obj - dual_obj)
    cert_ok = (
        optimal
        and row_err < 1e-9
        and col_err < 1e-9
        and dual_viol < 1e-9
        and duality_gap < 1e-9
    )
    return {
        "w1": max(0.0, primal_obj),
        "dual_obj": dual_obj,
        "duality_gap": duality_gap,
        "primal_marginal_err": max(row_err, col_err),
        "dual_feasibility_violation": max(0.0, dual_viol),
        "strong_duality_verified": bool(cert_ok),
        "pivots": pivots,
    }


def _dinic_max_flow_min_cut(
    n_nodes: int,
    undirected_edges: list[tuple[int, int, float]],
    sources: list[int],
    sinks: list[int],
) -> dict[str, Any]:
    """Exact Dinic max-flow / min-cut for undirected positive-capacity graphs.

    Adds super-source S = n_nodes and super-sink T = n_nodes + 1 connected with
    infinite capacity to `sources` and `sinks`. Verifies Max-Flow == Min-Cut!
    """
    src_set = set(sources)
    snk_set = set(sinks)
    if src_set & snk_set:
        raise ValueError("Source and sink boundary regions must be disjoint")
    if not src_set or not snk_set:
        return {
            "max_flow": 0.0,
            "min_cut_capacity": 0.0,
            "max_flow_eq_min_cut": True,
            "source_side": sorted(src_set),
            "cut_edges": [],
        }

    S = n_nodes
    T = n_nodes + 1
    total_v = n_nodes + 2
    total_cap = sum(w for _, _, w in undirected_edges)
    INF_CAP = max(1e9, 100.0 * total_cap + 1.0)

    # Adjacency list: each entry [to, rev_idx, cap]
    adj: list[list[list[Any]]] = [[] for _ in range(total_v)]

    def _add_dir_edge(u: int, v: int, cap: float) -> None:
        fwd = [v, len(adj[v]), cap]
        rev = [u, len(adj[u]), 0.0]
        adj[u].append(fwd)
        adj[v].append(rev)

    for u, v, w in undirected_edges:
        # Undirected capacity w: pair of opposite directed edges each with cap w
        fwd = [v, len(adj[v]), w]
        rev = [u, len(adj[u]), w]
        adj[u].append(fwd)
        adj[v].append(rev)

    for s_node in sources:
        _add_dir_edge(S, s_node, INF_CAP)
    for t_node in sinks:
        _add_dir_edge(t_node, T, INF_CAP)

    eps = 1e-12
    flow = 0.0

    while True:
        level = [-1] * total_v
        level[S] = 0
        q: deque[int] = deque([S])
        while q:
            u = q.popleft()
            for v, _, cap in adj[u]:
                if cap > eps and level[v] < 0:
                    level[v] = level[u] + 1
                    q.append(v)
        if level[T] < 0:
            break

        it = [0] * total_v

        def _dfs(u: int, pushed: float) -> float:
            if u == T or pushed <= eps:
                return pushed
            while it[u] < len(adj[u]):
                edge = adj[u][it[u]]
                v, rev_idx, cap = edge[0], edge[1], edge[2]
                if cap > eps and level[v] == level[u] + 1:
                    tr = _dfs(v, min(pushed, cap))
                    if tr > eps:
                        edge[2] -= tr
                        adj[v][rev_idx][2] += tr
                        return tr
                it[u] += 1
            return 0.0

        while True:
            pushed = _dfs(S, INF_CAP)
            if pushed <= eps:
                break
            flow += pushed

    # Extract reachable S-side in residual graph to compute explicit min-cut capacity
    visited = [False] * total_v
    visited[S] = True
    q2: deque[int] = deque([S])
    while q2:
        u = q2.popleft()
        for v, _, cap in adj[u]:
            if cap > eps and not visited[v]:
                visited[v] = True
                q2.append(v)

    s_side = {i for i in range(n_nodes) if visited[i]}
    cut_edges: list[dict[str, Any]] = []
    min_cut_cap = 0.0
    for u, v, w in undirected_edges:
        if (u in s_side) != (v in s_side):
            min_cut_cap += w
            cut_edges.append({"u": u, "v": v, "weight": w})

    return {
        "max_flow": float(flow),
        "min_cut_capacity": float(min_cut_cap),
        "max_flow_eq_min_cut": bool(abs(flow - min_cut_cap) < 1e-8 * max(1.0, min_cut_cap)),
        "source_side": sorted(s_side),
        "cut_edges": cut_edges,
    }


# ===========================================================================
# ACTION 1: `chern_weil_index_oracle`
# ===========================================================================
def _chern_classes_newton(X: np.ndarray) -> tuple[list[complex], list[complex]]:
    """Compute elementary Chern classes c_0..c_r and Chern characters ch_0..ch_r via Newton identities.

    X = (i / (2*pi)) * F.
    Total Chern polynomial: det(I + t X) = sum_{k=0}^r c_k t^k.
    Power sums: p_k = tr(X^k), ch_k = p_k / k!.
    Newton's identity: k * c_k = sum_{j=1}^k (-1)^{j-1} c_{k-j} p_j.
    """
    r = X.shape[0]
    p_sums: list[complex] = [complex(r, 0.0)]
    ch_parts: list[complex] = [complex(r, 0.0)]
    cur = np.eye(r, dtype=np.complex128)
    for k in range(1, r + 1):
        cur = cur @ X
        pk = complex(np.trace(cur))
        p_sums.append(pk)
        ch_parts.append(pk / float(math.factorial(k)))

    c_classes: list[complex] = [complex(1.0, 0.0)]
    for k in range(1, r + 1):
        acc = complex(0.0, 0.0)
        for j in range(1, k + 1):
            sign = 1.0 if (j % 2 == 1) else -1.0
            acc += sign * c_classes[k - j] * p_sums[j]
        c_classes.append(acc / float(k))
    return c_classes, ch_parts


def _solve_cw_matrix(params: dict[str, Any]) -> dict[str, Any]:
    if "F" in params and params["F"] is not None:
        F = _as_complex_matrix(params["F"], "F", max_dim=MAX_CW_RANK, square=True)
    elif "F_real" in params or "F_imag" in params:
        fr_raw = params.get("F_real")
        fi_raw = params.get("F_imag")
        if fr_raw is not None:
            Fr = _as_complex_matrix(fr_raw, "F_real", max_dim=MAX_CW_RANK, square=True).real
        else:
            Fr = None
        if fi_raw is not None:
            Fi = _as_complex_matrix(fi_raw, "F_imag", max_dim=MAX_CW_RANK, square=True).real
        else:
            Fi = None
        if Fr is None and Fi is None:
            raise ValueError("Provide 'F' or ('F_real'/'F_imag')")
        if Fr is None:
            Fr = np.zeros_like(Fi)
        if Fi is None:
            Fi = np.zeros_like(Fr)
        if Fr.shape != Fi.shape:
            raise ValueError(f"F_real shape {Fr.shape} != F_imag shape {Fi.shape}")
        F = Fr.astype(np.complex128) + 1j * Fi.astype(np.complex128)
    else:
        # Canonical skew-Hermitian U(2) curvature matrix: X = (i/(2pi)) F has real eigenvalues 1, 2
        F = -2j * math.pi * np.array([[1.5, 0.5], [0.5, 1.5]], dtype=np.complex128)

    r = F.shape[0]
    X = (1j / (2.0 * math.pi)) * F
    exp_pade = _mat_exp_pade(X)
    exp_taylor = _mat_exp_taylor(X)
    ch_pade = complex(np.trace(exp_pade))
    ch_taylor = complex(np.trace(exp_taylor))

    is_skew_herm = float(np.max(np.abs(F + F.conj().T))) < 1e-10 * max(1.0, float(np.max(np.abs(F))))
    if is_skew_herm:
        eigs = np.linalg.eigvalsh(0.5 * (X + X.conj().T)).astype(np.complex128)
    else:
        eigs = np.linalg.eigvals(X)
    ch_eig = complex(np.sum(np.exp(eigs)))

    c_classes, ch_parts = _chern_classes_newton(X)
    det_direct = complex(np.linalg.det(np.eye(r, dtype=np.complex128) + X))
    det_poly = sum(c_classes, complex(0.0, 0.0))

    c1 = c_classes[1] if r >= 1 else complex(0.0, 0.0)
    c2 = c_classes[2] if r >= 2 else complex(0.0, 0.0)
    ch1 = ch_parts[1] if r >= 1 else complex(0.0, 0.0)
    ch2 = ch_parts[2] if r >= 2 else complex(0.0, 0.0)

    # Exact Chern-Weil identities: ch_1 == c_1, ch_2 == (c_1^2 - 2*c_2)/2
    ch1_err = abs(ch1 - c1)
    ch2_expected = 0.5 * (c1 * c1 - 2.0 * c2)
    ch2_err = abs(ch2 - ch2_expected) if r >= 2 else 0.0
    pade_taylor_err = float(np.linalg.norm(exp_pade - exp_taylor, ord=np.inf))
    ch_eig_err = abs(ch_pade - ch_eig)
    det_poly_err = abs(det_direct - det_poly)

    scale = max(1.0, abs(ch_pade), abs(det_direct))
    verified = (
        pade_taylor_err < 1e-11 * max(1.0, float(np.linalg.norm(exp_pade, ord=np.inf)))
        and ch_eig_err < 1e-10 * scale
        and det_poly_err < 1e-10 * scale
        and ch1_err < 1e-12 * max(1.0, abs(c1))
        and ch2_err < 1e-11 * max(1.0, abs(ch2), abs(ch2_expected))
    )
    return {
        "ok": True,
        "verified": bool(verified),
        "mode": "chern_weil_index_oracle",
        "op": "chern_character",
        "bundle_rank": r,
        "F_is_skew_hermitian": bool(is_skew_herm),
        "chern_character_total": _complex_dict(ch_pade),
        "chern_character_taylor": _complex_dict(ch_taylor),
        "chern_character_eig": _complex_dict(ch_eig),
        "chern_character_components": [_complex_dict(v) for v in ch_parts],
        "chern_classes": [_complex_dict(v) for v in c_classes],
        "c1": _complex_dict(c1),
        "c2": _complex_dict(c2),
        "total_chern_det_I_plus_X": _complex_dict(det_direct),
        "identities": {
            "pade_vs_taylor_linf_err": pade_taylor_err,
            "ch_pade_vs_eig_err": float(ch_eig_err),
            "det_vs_chern_poly_sum_err": float(det_poly_err),
            "ch1_equals_c1_err": float(ch1_err),
            "ch2_equals_half_c1sq_minus_2c2_err": float(ch2_err),
        },
    }


def _solve_cw_bundle(params: dict[str, Any]) -> dict[str, Any]:
    bundle = _as_str(params.get("bundle", "qwz"), "bundle").lower()

    if bundle == "dirac_monopole":
        charge = _as_int(params.get("charge", 1), "charge", min_val=-100, max_val=100)
        n_quad = _as_int(params.get("n_quad", 32), "n_quad", min_val=8, max_val=MAX_CW_QUAD_N)
        xi, wi = np.polynomial.legendre.leggauss(n_quad)
        # theta in [0, pi]
        theta = 0.5 * math.pi * (xi + 1.0)
        w_theta = 0.5 * math.pi * wi
        # F = -i * (q/2) * sin(theta) dtheta ^ dphi; phi integral gives 2*pi
        F_density = -1j * (0.5 * charge) * np.sin(theta)
        c1_val = complex((1j / (2.0 * math.pi)) * (2.0 * math.pi) * np.sum(w_theta * F_density))
        err = abs(c1_val - charge)
        return {
            "ok": True,
            "verified": bool(err < 1e-13),
            "mode": "chern_weil_index_oracle",
            "op": "chern_numbers_bundle",
            "bundle": "dirac_monopole",
            "monopole_charge_q": charge,
            "c1_numeric": _complex_dict(c1_val),
            "c1_integer": int(round(c1_val.real)),
            "quantization_error": float(err),
        }

    if bundle == "qwz":
        # 2D Qi-Wu-Zhang Chern insulator H(kx, ky) = sin(kx) sx + sin(ky) sy + (m + cos(kx) + cos(ky)) sz
        m_param = _as_float(params.get("m", 1.0), "m", min_val=-50.0, max_val=50.0)
        # Reject exact topological phase transition points where band gap closes (m in {-2, 0, 2})
        for crit in (-2.0, 0.0, 2.0):
            if abs(m_param - crit) < 1e-3:
                return _fail(
                    f"QWZ Chern insulator gap closes at critical mass m={crit}; "
                    f"choose m away from {{-2, 0, 2}} (got m={m_param})"
                )
        M = _as_int(params.get("bz_grid", 24), "bz_grid", min_val=8, max_val=MAX_CW_BZ_GRID)
        ks = np.linspace(0.0, 2.0 * math.pi, M, endpoint=False)
        sx = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
        sy = np.array([[0.0, -1j], [1j, 0.0]], dtype=np.complex128)
        sz = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)

        # Compute occupied (lower-band) eigenvectors across the M x M torus BZ
        vecs = np.zeros((M, M, 2), dtype=np.complex128)
        min_gap = float("inf")
        for ix, kx in enumerate(ks):
            for iy, ky in enumerate(ks):
                H = math.sin(kx) * sx + math.sin(ky) * sy + (m_param + math.cos(kx) + math.cos(ky)) * sz
                evals, evecs = np.linalg.eigh(H)
                gap = float(evals[1] - evals[0])
                if gap < min_gap:
                    min_gap = gap
                vecs[ix, iy, :] = evecs[:, 0]

        # Fukui-Hatsugai-Suzuki gauge-invariant plaquette Berry flux sum
        # Note: A_mu = i <u|d_mu u> => <u(k)|u(k+dk)> = exp(-i A_mu dk), so Berry flux = -arg(U1 U2 U3 U4)
        flux_sum = 0.0
        for ix in range(M):
            ix1 = (ix + 1) % M
            for iy in range(M):
                iy1 = (iy + 1) % M
                u1 = np.vdot(vecs[ix, iy], vecs[ix1, iy])
                u2 = np.vdot(vecs[ix1, iy], vecs[ix1, iy1])
                u3 = np.vdot(vecs[ix1, iy1], vecs[ix, iy1])
                u4 = np.vdot(vecs[ix, iy1], vecs[ix, iy])
                prod = u1 * u2 * u3 * u4
                flux_sum += float(np.angle(prod))
        c1_fhs = -flux_sum / (2.0 * math.pi)

        # Independent continuous skyrmion integral (1/(4*pi)) int d_hat . (d_kx d_hat x d_ky d_hat) dk_x dk_y
        # Lower band Berry curvature is + (1/2) d_hat . (dx d_hat x dy d_hat) => integral/(2pi) = + skyrmion
        n_q = min(MAX_CW_QUAD_N, 32)
        xi, wi = np.polynomial.legendre.leggauss(n_q)
        kq = math.pi * (xi + 1.0)
        wq = math.pi * wi
        kx_g, ky_g = np.meshgrid(kq, kq, indexing="ij")
        dx = np.sin(kx_g)
        dy = np.sin(ky_g)
        dz = m_param + np.cos(kx_g) + np.cos(ky_g)
        norm = np.sqrt(dx * dx + dy * dy + dz * dz)
        norm3 = norm * norm * norm
        # d_kx d = (cos kx, 0, -sin kx), d_ky d = (0, cos ky, -sin ky)
        # cross = (sin kx * cos ky, cos kx * sin ky, cos kx * cos ky)
        cross_x = np.sin(kx_g) * np.cos(ky_g)
        cross_y = np.cos(kx_g) * np.sin(ky_g)
        cross_z = np.cos(kx_g) * np.cos(ky_g)
        integrand = (dx * cross_x + dy * cross_y + dz * cross_z) / norm3
        skyrmion = float(np.sum((wq[:, None] * wq[None, :]) * integrand) / (4.0 * math.pi))

        # Analytical phase diagram for QWZ lower band:
        if 0.0 < m_param < 2.0:
            c1_expected = -1
        elif -2.0 < m_param < 0.0:
            c1_expected = 1
        else:
            c1_expected = 0

        # Check FHS vs integer and vs skyrmion (sign-aligned to Berry convention of lower band)
        c1_int = int(round(c1_fhs))
        fhs_int_err = abs(c1_fhs - c1_int)
        skyrmion_match_err = abs(abs(c1_fhs) - abs(skyrmion))
        phase_match = (c1_int == c1_expected) or (c1_int == -c1_expected and c1_expected == 0)
        # Note: standard lower-band Berry curvature F_xy = + (1/2) d_hat.(dx d_hat x dy d_hat) => c1_fhs == skyrmion
        sign_match_err = abs(c1_fhs - skyrmion)
        verified = fhs_int_err < 1e-11 and sign_match_err < 1e-5 and (c1_int == c1_expected)
        return {
            "ok": True,
            "verified": bool(verified),
            "mode": "chern_weil_index_oracle",
            "op": "chern_numbers_bundle",
            "bundle": "qwz",
            "mass_m": m_param,
            "bz_grid": M,
            "spectral_gap": float(min_gap),
            "c1_fukui_hatsugai_suzuki": float(c1_fhs),
            "c1_continuous_skyrmion": float(skyrmion),
            "c1_integer": c1_int,
            "c1_expected_phase": c1_expected,
            "quantization_error": float(fhs_int_err),
            "fhs_vs_continuous_error": float(sign_match_err),
            "skyrmion_magnitude_error": float(skyrmion_match_err),
            "phase_diagram_match": bool(phase_match),
        }

    if bundle == "bpst_instanton":
        # 4D SU(2) BPST instanton on R^4 U {inf} = S^4: charge +1 (self-dual) or -1 (anti-self-dual)
        rho = _as_float(params.get("rho", 1.25), "rho", min_val=1e-3, max_val=1e3, strictly_positive=True)
        charge = _as_int(params.get("charge", 1), "charge", min_val=-1, max_val=1)
        if charge == 0:
            raise ValueError("BPST instanton charge must be +1 (self-dual) or -1 (anti-self-dual)")
        n_quad = _as_int(params.get("n_quad", 40), "n_quad", min_val=12, max_val=MAX_CW_QUAD_N)

        # Build explicit 't Hooft symbols eta^a_{mu,nu} (self-dual if charge=+1, anti-self-dual if charge=-1)
        eta = np.zeros((3, 4, 4), dtype=np.float64)
        # Spatial part eps_{a i j} for i, j in {1, 2, 3}
        eps3 = [(0, 1, 2, 1.0), (1, 2, 0, 1.0), (2, 0, 1, 1.0), (0, 2, 1, -1.0), (2, 1, 0, -1.0), (1, 0, 2, -1.0)]
        for a, i, j, sgn in eps3:
            eta[a, i + 1, j + 1] = sgn
        for a in range(3):
            eta[a, 0, a + 1] = float(charge)
            eta[a, a + 1, 0] = -float(charge)

        # SU(2) anti-Hermitian generators T_a = sigma_a / (2i)
        T = [
            np.array([[0.0, -0.5j], [-0.5j, 0.0]], dtype=np.complex128),
            np.array([[0.0, -0.5], [0.5, 0.0]], dtype=np.complex128),
            np.array([[-0.5j, 0.0], [0.0, 0.5j]], dtype=np.complex128),
        ]

        # Build unit-profile curvature tensor G_{mu,nu} = sum_a eta^a_{mu,nu} T_a
        G = np.zeros((4, 4, 2, 2), dtype=np.complex128)
        for mu in range(4):
            for nu in range(4):
                mat = np.zeros((2, 2), dtype=np.complex128)
                for a in range(3):
                    if eta[a, mu, nu] != 0.0:
                        mat += eta[a, mu, nu] * T[a]
                G[mu, nu] = mat

        # Verify self-duality / anti-self-duality: G_dual_{mu,nu} = (1/2) eps_{mu nu rho sigma} G_{rho,sigma}
        # Precompute 4D Levi-Civita permutations
        lc4: list[tuple[int, int, int, int, float]] = []
        for p0 in range(4):
            for p1 in range(4):
                if p1 == p0:
                    continue
                for p2 in range(4):
                    if p2 in (p0, p1):
                        continue
                    p3 = 6 - p0 - p1 - p2
                    seq = [p0, p1, p2, p3]
                    inv = sum(1 for a_i in range(4) for b_i in range(a_i + 1, 4) if seq[a_i] > seq[b_i])
                    lc4.append((p0, p1, p2, p3, 1.0 if inv % 2 == 0 else -1.0))

        G_dual = np.zeros_like(G)
        for mu, nu, rh, sg, sgn in lc4:
            G_dual[mu, nu] += 0.5 * sgn * G[rh, sg]
        duality_err = float(np.max(np.abs(G_dual - float(charge) * G)))
        c1_trace_err = float(max(abs(np.trace(G[mu, nu])) for mu in range(4) for nu in range(4)))

        # Compute exact contraction eps_{mu nu rho sigma} tr(G_{mu,nu} G_{rho,sigma}) directly from matrices
        contraction = complex(0.0, 0.0)
        for mu, nu, rh, sg, sgn in lc4:
            contraction += sgn * np.trace(G[mu, nu] @ G[rh, sg])

        # Gauss-Legendre radial integral over r in (0, inf) via r = rho * tan(theta / 2), theta in (0, pi)
        # dr = (rho / 2) sec^2(theta / 2) dtheta, d^4x = 2 * pi^2 * r^3 dr
        xi, wi = np.polynomial.legendre.leggauss(n_quad)
        theta = 0.5 * math.pi * (xi + 1.0)
        w_th = 0.5 * math.pi * wi
        half_th = 0.5 * theta
        r_vals = rho * np.tan(half_th)
        dr_dth = 0.5 * rho / (np.cos(half_th) ** 2)
        f_r = 4.0 * (rho ** 2) / ((r_vals ** 2 + rho ** 2) ** 2)
        density_r = -(1.0 / (32.0 * math.pi * math.pi)) * (f_r ** 2) * contraction
        c2_val = complex(np.sum(w_th * (2.0 * math.pi * math.pi) * (r_vals ** 3) * dr_dth * density_r))
        c2_err = abs(c2_val - charge)

        verified = duality_err < 1e-14 and c1_trace_err < 1e-14 and c2_err < 1e-12
        return {
            "ok": True,
            "verified": bool(verified),
            "mode": "chern_weil_index_oracle",
            "op": "chern_numbers_bundle",
            "bundle": "bpst_instanton",
            "instanton_scale_rho": rho,
            "instanton_charge": charge,
            "duality_type": "self_dual" if charge > 0 else "anti_self_dual",
            "self_duality_residual": duality_err,
            "c1_su2_traceless_residual": c1_trace_err,
            "c2_numeric": _complex_dict(c2_val),
            "c2_integer": int(round(c2_val.real)),
            "c2_quantization_error": float(c2_err),
        }

    raise ValueError(f"Unsupported bundle '{bundle}'; expected one of: dirac_monopole, qwz, bpst_instanton")


def _build_genus_g_mesh(genus: int, perturb: float = 0.0) -> tuple[np.ndarray, list[tuple[int, int, int]]]:
    """Build an explicit 3D embedded, watertight, orientable triangulated closed surface of exact genus g."""
    if genus == 0:
        # Unit cube [0,1]^3 -> V=8, E=18, F=12, chi = 2
        verts = np.array([
            [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 1.0], [0.0, 1.0, 1.0],
        ], dtype=np.float64)
        quads = [
            (0, 3, 2, 1),  # bottom z=0
            (4, 5, 6, 7),  # top z=1
            (0, 1, 5, 4),  # y=0
            (1, 2, 6, 5),  # x=1
            (2, 3, 7, 6),  # y=1
            (3, 0, 4, 7),  # x=0
        ]
    else:
        # Rectangular slab of (2g+1) x 3 unit cells in (x, y) x [0, 1] in z,
        # with g unit-square through-tunnels punched at cells (2k+1, 1) for k=0..g-1.
        nx = 2 * genus + 1
        ny = 3
        holes = {(2 * k + 1, 1) for k in range(genus)}
        # Vertex index helper: (ix, iy, iz) -> ix + (nx+1)*(iy + (ny+1)*iz)
        def vid(ix: int, iy: int, iz: int) -> int:
            return ix + (nx + 1) * (iy + (ny + 1) * iz)

        n_verts = (nx + 1) * (ny + 1) * 2
        verts = np.zeros((n_verts, 3), dtype=np.float64)
        for iz in range(2):
            for iy in range(ny + 1):
                for ix in range(nx + 1):
                    verts[vid(ix, iy, iz)] = [float(ix), float(iy), float(iz)]

        quads = []
        # Top (z=1, outward +z) and bottom (z=0, outward -z)
        for iy in range(ny):
            for ix in range(nx):
                if (ix, iy) in holes:
                    continue
                quads.append((vid(ix, iy, 1), vid(ix + 1, iy, 1), vid(ix + 1, iy + 1, 1), vid(ix, iy + 1, 1)))
                quads.append((vid(ix, iy, 0), vid(ix, iy + 1, 0), vid(ix + 1, iy + 1, 0), vid(ix + 1, iy, 0)))

        # Outer vertical boundary walls
        for ix in range(nx):
            quads.append((vid(ix, 0, 0), vid(ix + 1, 0, 0), vid(ix + 1, 0, 1), vid(ix, 0, 1)))  # y=0
            quads.append((vid(ix + 1, ny, 0), vid(ix, ny, 0), vid(ix, ny, 1), vid(ix + 1, ny, 1)))  # y=ny
        for iy in range(ny):
            quads.append((vid(0, iy + 1, 0), vid(0, iy, 0), vid(0, iy, 1), vid(0, iy + 1, 1)))  # x=0
            quads.append((vid(nx, iy, 0), vid(nx, iy + 1, 0), vid(nx, iy + 1, 1), vid(nx, iy, 1)))  # x=nx

        # Inner tunnel walls for each hole (hx, hy)
        for hx, hy in sorted(holes):
            quads.append((vid(hx + 1, hy, 0), vid(hx, hy, 0), vid(hx, hy, 1), vid(hx + 1, hy, 1)))
            quads.append((vid(hx, hy + 1, 0), vid(hx + 1, hy + 1, 0), vid(hx + 1, hy + 1, 1), vid(hx, hy + 1, 1)))
            quads.append((vid(hx, hy, 0), vid(hx, hy + 1, 0), vid(hx, hy + 1, 1), vid(hx, hy, 1)))
            quads.append((vid(hx + 1, hy + 1, 0), vid(hx + 1, hy, 0), vid(hx + 1, hy, 1), vid(hx + 1, hy + 1, 1)))

    if perturb > 0.0:
        # Deterministic smooth geometric perturbation preserving non-degeneracy
        for idx in range(verts.shape[0]):
            x, y, z = verts[idx]
            verts[idx, 0] += perturb * math.sin(1.3 * x + 0.7 * y + 0.5 * z)
            verts[idx, 1] += perturb * math.cos(0.9 * x - 1.1 * y + 0.8 * z)
            verts[idx, 2] += perturb * math.sin(0.6 * x + 1.4 * y - 0.4 * z)

    tris: list[tuple[int, int, int]] = []
    for a, b, c, d in quads:
        tris.append((a, b, c))
        tris.append((a, c, d))
    return verts, tris


def _solve_cw_gauss_bonnet(params: dict[str, Any]) -> dict[str, Any]:
    surface = _as_str(params.get("surface", "torus" if "r" in params else ("genus_g" if "genus" in params else "sphere")), "surface").lower()

    if surface in ("sphere", "ellipsoid"):
        n_quad = _as_int(params.get("n_quad", 48), "n_quad", min_val=8, max_val=MAX_CW_QUAD_N)
        if surface == "sphere" and "axes" not in params:
            R = _as_float(params.get("R", 1.5), "R", min_val=1e-3, max_val=1e3, strictly_positive=True)
            a, b, c = R, R, R
        else:
            axes = params.get("axes", [1.8, 1.2, 0.9])
            ax = _as_real_vector(axes, "axes", min_len=3, max_len=3, max_abs=1e3)
            if np.any(ax <= 1e-3):
                raise ValueError("Ellipsoid semi-axes must all be > 1e-3")
            a, b, c = float(ax[0]), float(ax[1]), float(ax[2])

        # Exact parametric ellipsoid r(u, v) = (a sin u cos v, b sin u sin v, c cos u), u in [0, pi], v in [0, 2pi]
        # Compute directly from First & Second Fundamental Forms (E, F, G, e, f, g)!
        # Gauss-Legendre in t = cos(u) in [-1, 1] (du = dt / sin u) + spectral periodic trapezoid in v in [0, 2pi)
        t_gl, wt_gl = np.polynomial.legendre.leggauss(n_quad)
        u = np.arccos(t_gl)
        wu = wt_gl / np.sin(u)
        v = np.linspace(0.0, 2.0 * math.pi, n_quad, endpoint=False)
        wv = np.full(n_quad, (2.0 * math.pi) / float(n_quad), dtype=np.float64)
        U, V = np.meshgrid(u, v, indexing="ij")
        W = wu[:, None] * wv[None, :]

        su, cu = np.sin(U), np.cos(U)
        sv, cv = np.sin(V), np.cos(V)
        # r_u, r_v, r_uu, r_uv, r_vv
        ru = np.stack([a * cu * cv, b * cu * sv, -c * su], axis=-1)
        rv = np.stack([-a * su * sv, b * su * cv, np.zeros_like(U)], axis=-1)
        ruu = np.stack([-a * su * cv, -b * su * sv, -c * cu], axis=-1)
        ruv = np.stack([-a * cu * sv, b * cu * cv, np.zeros_like(U)], axis=-1)
        rvv = np.stack([-a * su * cv, -b * su * sv, np.zeros_like(U)], axis=-1)

        E = np.sum(ru * ru, axis=-1)
        Fm = np.sum(ru * rv, axis=-1)
        G = np.sum(rv * rv, axis=-1)
        cross = np.cross(ru, rv)
        dA = np.linalg.norm(cross, axis=-1)
        n_hat = cross / dA[..., None]

        e = np.sum(ruu * n_hat, axis=-1)
        f = np.sum(ruv * n_hat, axis=-1)
        g = np.sum(rvv * n_hat, axis=-1)
        K = (e * g - f * f) / (E * G - Fm * Fm)

        total_int = float(np.sum(W * K * dA))
        chi_num = total_int / (2.0 * math.pi)
        area = float(np.sum(W * dA))
        err = abs(chi_num - 2.0)
        return {
            "ok": True,
            "verified": bool(err < 1e-11),
            "mode": "chern_weil_index_oracle",
            "op": "gauss_bonnet",
            "surface": surface,
            "semi_axes": [a, b, c],
            "genus": 0,
            "surface_area": area,
            "K_min": float(np.min(K)),
            "K_max": float(np.max(K)),
            "curvature_integral": total_int,
            "euler_characteristic_numeric": chi_num,
            "euler_characteristic_exact": 2,
            "gauss_bonnet_error": float(err),
        }

    if surface == "torus":
        R = _as_float(params.get("R", 2.5), "R", min_val=1e-2, max_val=1e3, strictly_positive=True)
        r_minor = _as_float(params.get("r", 0.9), "r", min_val=1e-3, max_val=1e3, strictly_positive=True)
        if r_minor >= R:
            raise ValueError(f"Torus minor radius r={r_minor} must be strictly less than major radius R={R}")
        n_quad = _as_int(params.get("n_quad", 40), "n_quad", min_val=8, max_val=MAX_CW_QUAD_N)

        # Split v smoothly at the exact K = 0 parabolic circles v = +-pi/2 so both K>=0 (outer) and K<=0 (inner)
        # hemispheres are C^infinity smooth -> 1e-15 spectral accuracy on pos/neg/total curvature integrals!
        xi, wi = np.polynomial.legendre.leggauss(n_quad)
        u = np.linspace(0.0, 2.0 * math.pi, n_quad, endpoint=False)
        wu = np.full(n_quad, (2.0 * math.pi) / float(n_quad), dtype=np.float64)

        def _torus_patch(v_lo: float, v_hi: float) -> tuple[float, float, float, float]:
            v = 0.5 * (v_hi - v_lo) * xi + 0.5 * (v_hi + v_lo)
            wv = 0.5 * (v_hi - v_lo) * wi
            U, V = np.meshgrid(u, v, indexing="ij")
            W = wu[:, None] * wv[None, :]
            su, cu = np.sin(U), np.cos(U)
            sv, cv = np.sin(V), np.cos(V)
            rad = R + r_minor * cv
            ru = np.stack([-rad * su, rad * cu, np.zeros_like(U)], axis=-1)
            rv = np.stack([-r_minor * sv * cu, -r_minor * sv * su, r_minor * cv], axis=-1)
            ruu = np.stack([-rad * cu, -rad * su, np.zeros_like(U)], axis=-1)
            ruv = np.stack([r_minor * sv * su, -r_minor * sv * cu, np.zeros_like(U)], axis=-1)
            rvv = np.stack([-r_minor * cv * cu, -r_minor * cv * su, -r_minor * sv], axis=-1)
            E = np.sum(ru * ru, axis=-1)
            Fm = np.sum(ru * rv, axis=-1)
            G = np.sum(rv * rv, axis=-1)
            cross = np.cross(ru, rv)
            dA = np.linalg.norm(cross, axis=-1)
            n_hat = cross / dA[..., None]
            e = np.sum(ruu * n_hat, axis=-1)
            f = np.sum(ruv * n_hat, axis=-1)
            g = np.sum(rvv * n_hat, axis=-1)
            K_p = (e * g - f * f) / (E * G - Fm * Fm)
            return float(np.sum(W * K_p * dA)), float(np.sum(W * dA)), float(np.min(K_p)), float(np.max(K_p))

        pos_int, area_pos, kmin_p, kmax_p = _torus_patch(-0.5 * math.pi, 0.5 * math.pi)
        neg_int, area_neg, kmin_n, kmax_n = _torus_patch(0.5 * math.pi, 1.5 * math.pi)
        total_int = pos_int + neg_int
        chi_num = total_int / (2.0 * math.pi)
        area = area_pos + area_neg
        area_exact = 4.0 * (math.pi ** 2) * R * r_minor
        err = abs(chi_num - 0.0)
        return {
            "ok": True,
            "verified": bool(err < 1e-12 and abs(area - area_exact) < 1e-9 * area_exact),
            "mode": "chern_weil_index_oracle",
            "op": "gauss_bonnet",
            "surface": "torus",
            "major_R": R,
            "minor_r": r_minor,
            "genus": 1,
            "surface_area": area,
            "surface_area_exact": area_exact,
            "K_min": min(kmin_p, kmin_n),
            "K_max": max(kmax_p, kmax_n),
            "positive_curvature_integral": pos_int,
            "negative_curvature_integral": neg_int,
            "curvature_integral": total_int,
            "euler_characteristic_numeric": chi_num,
            "euler_characteristic_exact": 0,
            "gauss_bonnet_error": float(err),
        }

    if surface == "genus_g":
        genus = _as_int(params.get("genus", 2), "genus", min_val=0, max_val=MAX_CW_GENUS)
        perturb = _as_float(params.get("perturb", 0.05), "perturb", min_val=0.0, max_val=0.12)
        verts, tris = _build_genus_g_mesh(genus, perturb=perturb)

        # Verify watertight orientable 2-manifold: every undirected edge belongs to exactly 2 triangles
        edge_counts: dict[tuple[int, int], int] = {}
        angle_sum = np.zeros(verts.shape[0], dtype=np.float64)
        for a, b, c in tris:
            for u_v, v_v in ((a, b), (b, c), (c, a)):
                e_key = (u_v, v_v) if u_v < v_v else (v_v, u_v)
                edge_counts[e_key] = edge_counts.get(e_key, 0) + 1
            pa, pb, pc = verts[a], verts[b], verts[c]
            for idx_v, p0, p1, p2 in ((a, pa, pb, pc), (b, pb, pc, pa), (c, pc, pa, pb)):
                v1 = p1 - p0
                v2 = p2 - p0
                n1 = float(np.linalg.norm(v1))
                n2 = float(np.linalg.norm(v2))
                cos_t = max(-1.0, min(1.0, float(np.dot(v1, v2)) / (n1 * n2)))
                angle_sum[idx_v] += math.acos(cos_t)

        watertight = all(cnt == 2 for cnt in edge_counts.values())
        V = int(verts.shape[0])
        E = len(edge_counts)
        F = len(tris)
        defects = 2.0 * math.pi - angle_sum
        total_defect = float(np.sum(defects))
        chi_gb = total_defect / (2.0 * math.pi)
        chi_comb = V - E + F
        chi_exact = 2 - 2 * genus
        err = abs(chi_gb - float(chi_exact))

        # Also check hyperbolic constant-curvature area theorem for genus >= 2: Area(K=-1) = 4*pi*(g-1)
        hyperbolic_check = None
        if genus >= 2:
            hyp_area = 4.0 * math.pi * (genus - 1)
            hyperbolic_check = {
                "constant_curvature_K": -1.0,
                "hyperbolic_area": hyp_area,
                "integral_K_dA_over_2pi": -hyp_area / (2.0 * math.pi),
                "matches_chi": abs((-hyp_area / (2.0 * math.pi)) - chi_exact) < 1e-14,
            }

        verified = watertight and (chi_comb == chi_exact) and (err < 1e-11)
        return {
            "ok": True,
            "verified": bool(verified),
            "mode": "chern_weil_index_oracle",
            "op": "gauss_bonnet",
            "surface": "genus_g",
            "genus": genus,
            "vertex_perturbation": perturb,
            "mesh_counts": {"V": V, "E": E, "F": F},
            "watertight_2_manifold": bool(watertight),
            "total_angle_defect": total_defect,
            "euler_characteristic_gauss_bonnet": chi_gb,
            "euler_characteristic_combinatorial": chi_comb,
            "euler_characteristic_exact": chi_exact,
            "gauss_bonnet_error": float(err),
            "hyperbolic_gauss_bonnet": hyperbolic_check,
        }

    raise ValueError(f"Unsupported surface '{surface}'; expected one of: sphere, ellipsoid, torus, genus_g")


def _solve_cw_ssh_index(params: dict[str, Any]) -> dict[str, Any]:
    """1D SSH / generalized chiral Dirac operator index theorem + McKean-Singer heat-kernel supertrace."""
    n_cells = _as_int(params.get("n_cells", 40), "n_cells", min_val=8, max_val=MAX_SSH_CELLS)
    k_grid = _as_int(params.get("k_grid", 256), "k_grid", min_val=64, max_val=MAX_SSH_KGRID)

    hoppings: dict[int, float] = {}
    if "hoppings" in params and params["hoppings"] is not None:
        raw_h = params["hoppings"]
        if not isinstance(raw_h, dict) or len(raw_h) == 0:
            raise ValueError("'hoppings' must be a non-empty dict mapping integer offset m -> real amplitude")
        for k_str, amp_raw in raw_h.items():
            try:
                m_off = int(k_str)
            except Exception as exc:
                raise ValueError(f"Hopping offset key {k_str!r} must be an integer") from exc
            if abs(m_off) > MAX_SSH_RANGE:
                raise ValueError(f"Hopping range |m|={abs(m_off)} exceeds cap {MAX_SSH_RANGE}")
            hoppings[m_off] = _as_float(amp_raw, f"hoppings[{k_str}]", min_val=-1e4, max_val=1e4)
    else:
        v = _as_float(params.get("v", 0.4), "v", min_val=-1e4, max_val=1e4)
        w = _as_float(params.get("w", 1.2), "w", min_val=-1e4, max_val=1e4)
        hoppings = {0: v, 1: w}

    # 1. Bulk Bloch off-diagonal h(k) = sum_m t_m e^{-i m k}
    # Winding number nu = (1/(2*pi*i)) int_0^{2pi} (h'(k)/h(k)) dk
    # Wait: for standard SSH h(k) = v + w e^{-ik}: h'(k) = -i w e^{-ik},
    # so (1/(2pi i)) int h'/h dk = - (1/(2pi)) int (w e^{-ik})/(v + w e^{-ik}) dk = -1 for w > v!
    # With z = e^{+ik}, h_+(z) = sum t_m z^m (standard Toeplitz symbol of D_{i,j} = t_{i-j}):
    # winding number around origin of h_+(e^{ik}) = +(1/(2pi i)) int_0^{2pi} (h_+'(k) / h_+(k)) dk = +1 for w > v!
    # Let's use h(k) = sum_m t_m e^{+i m k} so D_{i,j} = sum_m t_m delta_{i, j+m} (lower shifts for m>0)
    # and the left-edge zero mode lives on sublattice A (chirality +1) with winding nu = +1 for w > v!
    ks = np.linspace(0.0, 2.0 * math.pi, k_grid, endpoint=False)
    dk = (2.0 * math.pi) / float(k_grid)
    h_vals = np.zeros(k_grid, dtype=np.complex128)
    dh_vals = np.zeros(k_grid, dtype=np.complex128)
    for m_off, amp in hoppings.items():
        phase = np.exp(1j * m_off * ks)
        h_vals += amp * phase
        dh_vals += (1j * m_off * amp) * phase

    bulk_gap = float(np.min(np.abs(h_vals)))
    if bulk_gap < 1e-4:
        return _fail(
            f"Bulk chiral gap closed (min|h(k)|={bulk_gap:.2e}); topological winding number is undefined at phase transition",
            gap_closed=True,
        )

    winding_complex = complex(np.sum(dh_vals / h_vals) * dk / (2.0 * math.pi * 1j))
    winding_int = int(round(winding_complex.real))
    winding_int_err = abs(winding_complex - winding_int)

    # 2. Build open-boundary N x N matrix D with D_{i, j} = sum_m t_m delta_{i, j + m}
    # Check for m=0 (v) and m=1 (w): (D psi_A)_i = v psi_A[i] + w psi_A[i-1],
    # Wait: for left-edge A-zero-mode psi_A[i] ~ (-v/w)^i decaying from i=0:
    # we need (D^dag psi_A) = 0 or (D psi_A) = 0!
    # Check: (D^dag psi_A)_j = v psi_A[j] + w psi_A[j+1] = 0 => psi_A[j+1] = -(v/w) psi_A[j] -> DECAYS at left edge (j=0) when w > v!
    # So put D_upper in upper-right: H = [[0, D_upper], [D_upper^dag, 0]] with (D_upper)_{i,j} = sum_m t_m delta_{i+m, j},
    # OR equivalently H = [[0, D^dag], [D, 0]] where D_{i,j} = sum_m t_m delta_{i, j+m}, so top block acts on B and bottom on A:
    # Let's keep canonical convention: top N entries = sublattice A (Gamma=+1), bottom N entries = sublattice B (Gamma=-1),
    # and H = [[0, D_AB], [D_AB^dag, 0]] where (D_AB^dag psi_A)_j = sum_m t_m psi_A[j+m] = 0 => psi_A decays at left edge for m>0!
    # Wait: if (D_AB)_{i, j} = sum_m t_m delta_{i, j - m} = sum_m t_m delta_{j, i + m}:
    # then (D_AB^dag)_{j, i} = t_{j - i} -> (D_AB^dag psi_A)_j = sum_i t_{j-i} psi_A[i] = v psi_A[j] + w psi_A[j-1] (grows from left, decays from right!).
    # Whereas if (D_AB)_{i, j} = sum_m t_m delta_{i, j + m} (lower shift for m>0):
    # then (D_AB^dag)_{j, i} = t_{i - j} -> (D_AB^dag psi_A)_j = sum_i t_{i-j} psi_A[i] = v psi_A[j] + w psi_A[j+1]!
    # Setting (D_AB^dag psi_A)_j = 0 gives psi_A[j+1] = -(v/w) psi_A[j] -> DECAYS EXPONENTIALLY AT LEFT EDGE (j=0)!
    # Let's check sublattice B right-edge mode: (D_AB psi_B)_i = v psi_B[i] + w psi_B[i-1] = 0 => psi_B[i-1] = -(v/w) psi_B[i] -> DECAYS AT RIGHT EDGE (i=N-1)!
    D = np.zeros((n_cells, n_cells), dtype=np.complex128)
    for m_off, amp in hoppings.items():
        for j in range(n_cells):
            i = j + m_off
            if 0 <= i < n_cells:
                D[i, j] += amp

    H = np.zeros((2 * n_cells, 2 * n_cells), dtype=np.complex128)
    H[:n_cells, n_cells:] = D
    H[n_cells:, :n_cells] = D.conj().T
    Gamma = np.diag(np.concatenate([np.ones(n_cells), -np.ones(n_cells)])).astype(np.complex128)
    chiral_anticomm_err = float(np.max(np.abs(H @ Gamma + Gamma @ H)))

    evals, evecs = np.linalg.eigh(H)
    zero_tol = max(1e-5, 1e-2 * bulk_gap)
    zero_idx = [idx for idx, ev in enumerate(evals) if abs(float(ev)) < zero_tol]

    # Diagonalize Gamma inside the near-zero subspace to get pure chiral zero modes (resolves tiny finite-size hybridization!)
    n_plus_left = 0
    n_minus_left = 0
    edge_modes_summary: list[dict[str, Any]] = []
    if zero_idx:
        V0 = evecs[:, zero_idx]
        G_sub = V0.conj().T @ Gamma @ V0
        g_evals, g_vecs = np.linalg.eigh(0.5 * (G_sub + G_sub.conj().T))
        chiral_basis = V0 @ g_vecs
        xs = np.arange(n_cells, dtype=np.float64)
        for col in range(chiral_basis.shape[1]):
            psi = chiral_basis[:, col]
            chi_val = float(g_evals[col])
            prob_a = np.abs(psi[:n_cells]) ** 2
            prob_b = np.abs(psi[n_cells:]) ** 2
            mean_x = float(np.sum(xs * (prob_a + prob_b)))
            energy_exp = float(np.real(np.vdot(psi, H @ psi)))
            is_left = mean_x < 0.5 * (n_cells - 1)
            if is_left:
                if chi_val > 0.5:
                    n_plus_left += 1
                elif chi_val < -0.5:
                    n_minus_left += 1
            edge_modes_summary.append({
                "chirality": chi_val,
                "mean_cell_x": mean_x,
                "side": "left" if is_left else "right",
                "energy_expectation": energy_exp,
            })

    edge_index = n_plus_left - n_minus_left

    # 3. Exact Fredholm / rectangular Toeplitz chiral Dirac operator D_fred & McKean-Singer heat-kernel supertrace!
    # Remember: D_AB^dag acts on A (Gamma=+1), so kernel(D_AB^dag) has chirality +1 and kernel(D_AB) has chirality -1!
    # Interior equations of D_AB^dag for winding nu >= 0: drop the last nu rows of D_AB^dag (keeping rows 0..N-1-nu),
    # which is equivalent to keeping the first N - nu columns of D_AB -> D_fred_op = D_AB^dag[:N-nu, :] of shape (N-nu, N).
    # For nu < 0: keep the first N - |nu| columns of D_AB^dag -> shape (N, N - |nu|).
    abs_nu = abs(winding_int)
    if abs_nu >= n_cells - 2:
        raise ValueError(f"Chain length n_cells={n_cells} too small for winding number {winding_int}")
    if winding_int >= 0:
        D_fred = D.conj().T[: n_cells - abs_nu, :]  # maps C^N (A, +) -> C^{N-nu} (B, -)
    else:
        D_fred = D.conj().T[:, : n_cells - abs_nu]  # maps C^{N-|nu|} (A, +) -> C^N (B, -)

    n_minus_dim, n_plus_dim = D_fred.shape
    sv = np.linalg.svd(D_fred, compute_uv=False)
    sv_tol = 1e-8 * max(1.0, float(sv[0]) if len(sv) > 0 else 1.0)
    rank_d = int(np.sum(sv > sv_tol))
    dim_ker_D = n_plus_dim - rank_d
    dim_ker_Ddag = n_minus_dim - rank_d
    fredholm_index = dim_ker_D - dim_ker_Ddag

    # McKean-Singer heat-kernel supertrace: Str(exp(-t H_fred^2)) = Tr(exp(-t D^dag D)) - Tr(exp(-t D D^dag)) == ind(D)
    heat_times_raw = params.get("heat_times", [0.1, 1.0, 5.0])
    heat_times = _as_real_vector(heat_times_raw, "heat_times", min_len=1, max_len=10, max_abs=1e3)
    if np.any(heat_times <= 0.0):
        raise ValueError("All heat_times must be strictly positive")

    eigs_plus = np.linalg.eigvalsh(D_fred.conj().T @ D_fred)
    eigs_minus = np.linalg.eigvalsh(D_fred @ D_fred.conj().T)
    mckean_singer: list[dict[str, float]] = []
    max_ms_err = 0.0
    for t_val in heat_times:
        str_val = float(np.sum(np.exp(-t_val * np.maximum(eigs_plus, 0.0))) - np.sum(np.exp(-t_val * np.maximum(eigs_minus, 0.0))))
        ms_err = abs(str_val - float(fredholm_index))
        max_ms_err = max(max_ms_err, ms_err)
        mckean_singer.append({"t": float(t_val), "supertrace": str_val, "error_vs_index": float(ms_err)})

    verified = (
        winding_int_err < 1e-10
        and chiral_anticomm_err < 1e-13
        and (edge_index == winding_int)
        and (fredholm_index == winding_int)
        and max_ms_err < 1e-11
    )
    return {
        "ok": True,
        "verified": bool(verified),
        "mode": "chern_weil_index_oracle",
        "op": "ssh_index",
        "n_cells": n_cells,
        "hoppings": {str(k): v for k, v in sorted(hoppings.items())},
        "bulk_spectral_gap": bulk_gap,
        "bulk_winding_number_numeric": _complex_dict(winding_complex),
        "bulk_winding_number": winding_int,
        "winding_quantization_error": float(winding_int_err),
        "chiral_anticommutator_residual": chiral_anticomm_err,
        "left_edge_n_plus": n_plus_left,
        "left_edge_n_minus": n_minus_left,
        "left_edge_chiral_index": edge_index,
        "edge_modes": edge_modes_summary,
        "fredholm_dirac_operator": {
            "shape": [n_minus_dim, n_plus_dim],
            "dim_ker_D": dim_ker_D,
            "dim_ker_D_dagger": dim_ker_Ddag,
            "index_n_plus_minus_n_minus": fredholm_index,
        },
        "mckean_singer_supertrace": mckean_singer,
        "mckean_singer_max_error": float(max_ms_err),
        "index_theorem_verified": bool(edge_index == winding_int and fredholm_index == winding_int),
    }


def solve_chern_weil_index_oracle(params: dict[str, Any]) -> dict[str, Any]:
    """Action 1: Chern-Weil characteristic classes, Gauss-Bonnet-Chern & SSH/Chiral Dirac index."""
    if "op" in params and params["op"] is not None:
        op = _as_str(params["op"], "op").lower()
    elif "surface" in params or "genus" in params or "axes" in params:
        op = "gauss_bonnet"
    elif "v" in params or "w" in params or "hoppings" in params or "n_cells" in params:
        op = "ssh_index"
    elif "bundle" in params or "charge" in params or "bz_grid" in params:
        op = "chern_numbers_bundle"
    else:
        op = "chern_character"

    if op == "chern_character":
        return _solve_cw_matrix(params)
    if op == "chern_numbers_bundle":
        return _solve_cw_bundle(params)
    if op == "gauss_bonnet":
        return _solve_cw_gauss_bonnet(params)
    if op in ("ssh_index", "dirac_index"):
        return _solve_cw_ssh_index(params)
    raise ValueError(
        f"Unsupported chern_weil_index_oracle op '{op}'; expected one of: "
        "chern_character, chern_numbers_bundle, gauss_bonnet, ssh_index"
    )


# ===========================================================================
# ACTION 2: `ricci_flow_perelman_oracle`
# ===========================================================================
def _milnor_s3_ricci(A: float, B: float, C: float) -> tuple[float, float, float, float, float]:
    """Exact Milnor (1976) Ricci tensor diagonal components R_11, R_22, R_33 (coordinate basis),
    scalar curvature R_scal, and |Ric|_g^2 on left-invariant S^3 = SU(2) with [e_i, e_j] = 2 eps_{ijk} e_k.
    """
    R11 = 2.0 * (A * A - (B - C) ** 2) / (B * C)
    R22 = 2.0 * (B * B - (C - A) ** 2) / (C * A)
    R33 = 2.0 * (C * C - (A - B) ** 2) / (A * B)
    r1 = R11 / A
    r2 = R22 / B
    r3 = R33 / C
    R_scal = r1 + r2 + r3
    ric_norm_sq = r1 * r1 + r2 * r2 + r3 * r3
    return R11, R22, R33, R_scal, ric_norm_sq


def _solve_ricci_round_sphere(params: dict[str, Any]) -> dict[str, Any]:
    dim = _as_int(params.get("dim", 3), "dim", min_val=2, max_val=MAX_RICCI_DIM)
    R0 = _as_float(params.get("R0", 2.0), "R0", min_val=1e-3, max_val=MAX_RICCI_RADIUS, strictly_positive=True)
    t_frac = _as_float(params.get("t_frac", 0.75), "t_frac", min_val=0.05, max_val=0.95)
    steps = _as_int(params.get("steps", 200), "steps", min_val=10, max_val=MAX_RICCI_STEPS)

    T_ext = (R0 * R0) / (2.0 * (dim - 1))
    t_max = t_frac * T_ext
    dt = t_max / float(steps)

    # Soliton scale tau0 = T_ext gives dW/dt == 0; non-soliton tau0 > T_ext gives dW/dt > 0!
    tau0_non_sol = _as_float(params.get("tau0", 1.5 * T_ext), "tau0", min_val=t_max + 1e-4, max_val=1e9)
    vol_unit = 2.0 * (math.pi ** ((dim + 1) / 2.0)) / math.gamma((dim + 1) / 2.0)

    def _f_and_w(g_scale: float, t_cur: float, tau0_val: float) -> tuple[float, float, float, float]:
        # g = g_scale * g_unit, R_ij = (n-1) g_unit => R_scal = n(n-1)/g_scale, |Ric|^2 = n(n-1)^2 / g_scale^2
        R_scal = float(dim * (dim - 1)) / g_scale
        ric_sq = float(dim * ((dim - 1) ** 2)) / (g_scale * g_scale)
        vol = vol_unit * (g_scale ** (0.5 * dim))
        tau = tau0_val - t_cur
        F_val = R_scal  # spatially uniform conjugate heat density e^{-f} = 1/vol
        W_val = tau * R_scal + math.log(vol) - 0.5 * dim * math.log(4.0 * math.pi * tau) - float(dim)
        # Exact Perelman derivatives:
        dF_exact = 2.0 * ric_sq
        ric_shift = float(dim - 1) / g_scale - 1.0 / (2.0 * tau)
        dW_exact = 2.0 * tau * float(dim) * (ric_shift ** 2)
        return F_val, W_val, dF_exact, dW_exact

    g_cur = R0 * R0  # g_scale = R(t)^2
    max_r2_err = 0.0
    F_vals: list[float] = []
    W_non_sol_vals: list[float] = []
    W_sol_vals: list[float] = []

    for step_i in range(steps + 1):
        t_cur = step_i * dt
        exact_r2 = R0 * R0 - 2.0 * (dim - 1) * t_cur
        max_r2_err = max(max_r2_err, abs(g_cur - exact_r2))
        F_v, W_ns, _, _ = _f_and_w(g_cur, t_cur, tau0_non_sol)
        _, W_sol, _, _ = _f_and_w(g_cur, t_cur, T_ext)
        F_vals.append(F_v)
        W_non_sol_vals.append(W_ns)
        W_sol_vals.append(W_sol)
        if step_i < steps:
            # RK4 on dg/dt = -2 R_ij = -2(n-1) (written via Ricci tensor (n-1)/g * g so genuine metric ODE!)
            def rhs(gv: float) -> float:
                ric_coeff = float(dim - 1) / gv
                return -2.0 * ric_coeff * gv

            k1 = rhs(g_cur)
            k2 = rhs(g_cur + 0.5 * dt * k1)
            k3 = rhs(g_cur + 0.5 * dt * k2)
            k4 = rhs(g_cur + dt * k3)
            g_cur = g_cur + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    dF_diffs = [F_vals[i + 1] - F_vals[i] for i in range(steps)]
    dW_ns_diffs = [W_non_sol_vals[i + 1] - W_non_sol_vals[i] for i in range(steps)]
    W_sol_drift = max(abs(w - W_sol_vals[0]) for w in W_sol_vals)

    F_monotone = all(d >= -1e-12 for d in dF_diffs) and (F_vals[-1] > F_vals[0])
    W_monotone = all(d >= -1e-12 for d in dW_ns_diffs) and (W_non_sol_vals[-1] >= W_non_sol_vals[0])
    soliton_stationary = W_sol_drift < 1e-11
    verified = max_r2_err < 1e-12 * R0 * R0 and F_monotone and W_monotone and soliton_stationary
    return {
        "ok": True,
        "verified": bool(verified),
        "mode": "ricci_flow_perelman_oracle",
        "op": "round_sphere",
        "dim": dim,
        "initial_radius_R0": R0,
        "exact_singularity_time_T": T_ext,
        "t_final": t_max,
        "final_radius_sq_numeric": g_cur,
        "final_radius_sq_exact": R0 * R0 - 2.0 * (dim - 1) * t_max,
        "max_radius_sq_error": float(max_r2_err),
        "perelman_F": {
            "initial": F_vals[0],
            "final": F_vals[-1],
            "delta_F": F_vals[-1] - F_vals[0],
            "min_step_delta": float(min(dF_diffs)),
            "monotone_nondecreasing": bool(F_monotone),
        },
        "perelman_W_non_soliton": {
            "tau0": tau0_non_sol,
            "initial": W_non_sol_vals[0],
            "final": W_non_sol_vals[-1],
            "delta_W": W_non_sol_vals[-1] - W_non_sol_vals[0],
            "min_step_delta": float(min(dW_ns_diffs)),
            "monotone_nondecreasing": bool(W_monotone),
        },
        "perelman_W_shrinking_soliton": {
            "tau0": T_ext,
            "initial": W_sol_vals[0],
            "max_stationarity_drift": float(W_sol_drift),
            "soliton_stationary_verified": bool(soliton_stationary),
        },
    }


def _solve_ricci_berger_sphere(params: dict[str, Any]) -> dict[str, Any]:
    """3D Berger / triaxial SU(2)-invariant S^3 Ricci flow + Perelman F/W monotonicity + optional inhomogeneous PDE."""
    A0 = _as_float(params.get("A", 1.0), "A", min_val=1e-3, max_val=1e3, strictly_positive=True)
    B0 = _as_float(params.get("B", A0), "B", min_val=1e-3, max_val=1e3, strictly_positive=True)
    C0 = _as_float(params.get("C", 0.35), "C", min_val=1e-3, max_val=1e3, strictly_positive=True)
    steps = _as_int(params.get("steps", 300), "steps", min_val=20, max_val=MAX_RICCI_STEPS)
    include_pde = _as_bool(params.get("include_inhomogeneous_pde", True), "include_inhomogeneous_pde")

    # Safe integration horizon before extinction (~ min(A,B,C) / 6)
    default_tmax = 0.45 * min(A0, B0, C0) / 4.0
    t_max = _as_float(params.get("t_max", default_tmax), "t_max", min_val=1e-5, max_val=1e3, strictly_positive=True)
    tau0 = _as_float(params.get("tau0", max(2.0 * t_max, 0.5 * max(A0, B0, C0))), "tau0", min_val=t_max + 1e-4, max_val=1e6)

    def _rhs(state: np.ndarray) -> np.ndarray:
        a, b, c = float(state[0]), float(state[1]), float(state[2])
        if a <= 1e-12 or b <= 1e-12 or c <= 1e-12:
            raise ValueError("Metric hit finite-time extinction singularity; reduce t_max")
        r11, r22, r33, _, _ = _milnor_s3_ricci(a, b, c)
        return np.array([-2.0 * r11, -2.0 * r22, -2.0 * r33], dtype=np.float64)

    dt = t_max / float(steps)
    state = np.array([A0, B0, C0], dtype=np.float64)
    anisotropies: list[float] = []
    F_vals: list[float] = []
    W_vals: list[float] = []
    dF_exact_vals: list[float] = []
    dW_exact_vals: list[float] = []

    for i in range(steps + 1):
        t_cur = i * dt
        a, b, c = float(state[0]), float(state[1]), float(state[2])
        if a <= 1e-10 or b <= 1e-10 or c <= 1e-10:
            return _fail(
                f"Berger S^3 metric reached extinction singularity at step {i} (t={t_cur:.5f}); choose smaller t_max",
                singularity_reached=True,
            )
        r11, r22, r33, R_scal, ric_sq = _milnor_s3_ricci(a, b, c)
        vol = 2.0 * (math.pi ** 2) * math.sqrt(a * b * c)
        tau = tau0 - t_cur
        F_v = R_scal
        W_v = tau * R_scal + math.log(vol) - 1.5 * math.log(4.0 * math.pi * tau) - 3.0
        dF_ex = 2.0 * ric_sq
        dW_ex = 2.0 * tau * (
            (r11 / a - 1.0 / (2.0 * tau)) ** 2
            + (r22 / b - 1.0 / (2.0 * tau)) ** 2
            + (r33 / c - 1.0 / (2.0 * tau)) ** 2
        )
        anisotropies.append(max(a, b, c) / min(a, b, c) - 1.0)
        F_vals.append(F_v)
        W_vals.append(W_v)
        dF_exact_vals.append(dF_ex)
        dW_exact_vals.append(dW_ex)

        if i < steps:
            k1 = _rhs(state)
            k2 = _rhs(state + 0.5 * dt * k1)
            k3 = _rhs(state + 0.5 * dt * k2)
            k4 = _rhs(state + dt * k3)
            state = state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    dF_steps = [F_vals[i + 1] - F_vals[i] for i in range(steps)]
    dW_steps = [W_vals[i + 1] - W_vals[i] for i in range(steps)]
    aniso_steps = [anisotropies[i + 1] - anisotropies[i] for i in range(steps)]

    # Verify numerical dF/dt and dW/dt at midpoint match Perelman's exact nonnegative integrands!
    mid = steps // 2
    dF_fd = (F_vals[mid + 1] - F_vals[mid - 1]) / (2.0 * dt)
    dW_fd = (W_vals[mid + 1] - W_vals[mid - 1]) / (2.0 * dt)
    dF_rel_err = abs(dF_fd - dF_exact_vals[mid]) / max(1.0, abs(dF_exact_vals[mid]))
    dW_rel_err = abs(dW_fd - dW_exact_vals[mid]) / max(1.0, abs(dW_exact_vals[mid]))

    aniso_strictly_decays = (anisotropies[-1] < anisotropies[0]) if anisotropies[0] > 1e-12 else True
    aniso_monotone = all(da <= 1e-12 for da in aniso_steps)
    F_monotone = all(df >= -1e-11 for df in dF_steps) and (F_vals[-1] >= F_vals[0])
    W_monotone = all(dw >= -1e-11 for dw in dW_steps) and (W_vals[-1] >= W_vals[0])

    # Optional inhomogeneous conjugate heat PDE check on S^2(t) x S^1:
    # Exact spectral solution of backward heat equation dw/dt = -w_{theta theta} on S^1 coupled to S^2(t) Ricci flow!
    inhom_pde_report: dict[str, Any] | None = None
    inhom_ok = True
    if include_pde:
        n_th = MAX_RICCI_PDE_N
        th = np.linspace(0.0, 2.0 * math.pi, n_th, endpoint=False)
        dth = (2.0 * math.pi) / float(n_th)
        # Positive inhomogeneous terminal probability density w(theta, T) on S^1
        w_T = (1.0 + 0.35 * np.cos(th) + 0.15 * np.sin(2.0 * th)) / (2.0 * math.pi)
        w_T_hat = np.fft.rfft(w_T)
        ks_fft = np.fft.rfftfreq(n_th, d=1.0 / float(n_th))  # integer wave numbers 0, 1, ..., n_th//2
        R0_s2 = 2.0
        T_s2 = 0.4
        ts_pde = np.linspace(0.0, T_s2, 21)
        F_pde: list[float] = []
        dF_pde_exact: list[float] = []
        for t_p in ts_pde:
            # Backward evolution from T_s2 to t_p decays high-frequency modes by exp(-k^2 (T_s2 - t_p))
            s_back = T_s2 - float(t_p)
            w_hat = w_T_hat * np.exp(-(ks_fft ** 2) * s_back)
            w_t = np.fft.irfft(w_hat, n=n_th)
            wt_th = np.fft.irfft(1j * ks_fft * w_hat, n=n_th)
            wt_thth = np.fft.irfft(-(ks_fft ** 2) * w_hat, n=n_th)
            f_thth = -(wt_thth / w_t - (wt_th / w_t) ** 2)  # since f = -ln(w) + const(t)
            r2_t = R0_s2 * R0_s2 - 2.0 * float(t_p)
            R_s2 = 2.0 / r2_t
            fisher_s1 = float(np.sum((wt_th ** 2) / w_t) * dth)
            F_pde.append(R_s2 + fisher_s1)
            dF_pde_exact.append(4.0 / (r2_t ** 2) + 2.0 * float(np.sum((f_thth ** 2) * w_t) * dth))
        F_pde_diffs = [F_pde[j + 1] - F_pde[j] for j in range(len(F_pde) - 1)]
        inhom_ok = all(d > 0.0 for d in F_pde_diffs) and all(v > 0.0 for v in dF_pde_exact)
        inhom_pde_report = {
            "manifold": "S^2(t) x S^1",
            "F_initial": F_pde[0],
            "F_final": F_pde[-1],
            "delta_F": F_pde[-1] - F_pde[0],
            "min_step_delta": float(min(F_pde_diffs)),
            "monotone_increasing": bool(inhom_ok),
        }

    verified = (
        aniso_strictly_decays
        and aniso_monotone
        and F_monotone
        and W_monotone
        and dF_rel_err < 1e-4
        and dW_rel_err < 1e-4
        and inhom_ok
    )
    return {
        "ok": True,
        "verified": bool(verified),
        "mode": "ricci_flow_perelman_oracle",
        "op": "berger_sphere",
        "initial_metric": {"A": A0, "B": B0, "C": C0},
        "final_metric": {"A": float(state[0]), "B": float(state[1]), "C": float(state[2])},
        "t_max": t_max,
        "steps": steps,
        "anisotropy_initial": anisotropies[0],
        "anisotropy_final": anisotropies[-1],
        "anisotropy_monotone_decay_verified": bool(aniso_strictly_decays and aniso_monotone),
        "perelman_F": {
            "initial": F_vals[0],
            "final": F_vals[-1],
            "delta_F": F_vals[-1] - F_vals[0],
            "midpoint_dF_dt_fd": float(dF_fd),
            "midpoint_dF_dt_exact": float(dF_exact_vals[mid]),
            "midpoint_rel_err": float(dF_rel_err),
            "monotone_nondecreasing": bool(F_monotone),
        },
        "perelman_W": {
            "tau0": tau0,
            "initial": W_vals[0],
            "final": W_vals[-1],
            "delta_W": W_vals[-1] - W_vals[0],
            "midpoint_dW_dt_fd": float(dW_fd),
            "midpoint_dW_dt_exact": float(dW_exact_vals[mid]),
            "midpoint_rel_err": float(dW_rel_err),
            "monotone_nondecreasing": bool(W_monotone),
        },
        "inhomogeneous_conjugate_heat_pde": inhom_pde_report,
    }


def _build_ollivier_graph_preset(preset: str, params: dict[str, Any]) -> tuple[int, list[tuple[int, int, float]]]:
    p = preset.lower()
    if p == "complete":
        n = _as_int(params.get("n", 6), "n", min_val=3, max_val=24)
        edges = [(i, j, 1.0) for i in range(n) for j in range(i + 1, n)]
        return n, edges
    if p == "cycle":
        n = _as_int(params.get("n", 8), "n", min_val=3, max_val=MAX_GRAPH_NODES)
        edges = [(i, (i + 1) % n, 1.0) for i in range(n)]
        return n, edges
    if p == "torus_grid":
        m = _as_int(params.get("m", 6), "m", min_val=3, max_val=8)
        k = _as_int(params.get("k", 6), "k", min_val=3, max_val=8)
        edges = []
        for r in range(m):
            for c in range(k):
                u = r * k + c
                edges.append((u, r * k + ((c + 1) % k), 1.0))
                edges.append((u, ((r + 1) % m) * k + c, 1.0))
        return m * k, edges
    if p == "grid":
        m = _as_int(params.get("m", 4), "m", min_val=2, max_val=8)
        k = _as_int(params.get("k", 4), "k", min_val=2, max_val=8)
        edges = []
        for r in range(m):
            for c in range(k):
                u = r * k + c
                if c + 1 < k:
                    edges.append((u, u + 1, 1.0))
                if r + 1 < m:
                    edges.append((u, u + k, 1.0))
        return m * k, edges
    if p in ("tree", "regular_tree", "binary_tree"):
        deg = _as_int(params.get("degree", 3), "degree", min_val=3, max_val=5)
        depth = _as_int(params.get("depth", 2), "depth", min_val=1, max_val=3)
        # Tree centered on an interior edge (0, 1), expanding each endpoint to depth `depth`
        edges = [(0, 1, 1.0)]
        next_id = 2
        frontier = [(0, 1), (1, 1)]
        for _lvl in range(depth):
            new_frontier: list[tuple[int, int]] = []
            for node, _ in frontier:
                children = deg - 1
                for _c in range(children):
                    if next_id >= MAX_GRAPH_NODES:
                        break
                    edges.append((node, next_id, 1.0))
                    new_frontier.append((next_id, 0))
                    next_id += 1
            frontier = new_frontier
        return next_id, edges
    if p == "hypercube":
        d = _as_int(params.get("dim", 3), "dim", min_val=2, max_val=5)
        n = 1 << d
        edges = []
        for u in range(n):
            for bit in range(d):
                v = u ^ (1 << bit)
                if u < v:
                    edges.append((u, v, 1.0))
        return n, edges
    if p == "barbell":
        k = _as_int(params.get("k", 5), "k", min_val=3, max_val=12)
        edges = []
        for i in range(k):
            for j in range(i + 1, k):
                edges.append((i, j, 1.0))
                edges.append((k + i, k + j, 1.0))
        edges.append((k - 1, k, 1.0))  # bridge edge -> negative Ollivier-Ricci curvature!
        return 2 * k, edges
    raise ValueError(
        f"Unsupported Ollivier-Ricci graph preset '{preset}'; expected one of: "
        "complete, cycle, torus_grid, grid, tree, binary_tree, hypercube, barbell"
    )


def _compute_ollivier_ricci(
    n_nodes: int,
    edges: list[tuple[int, int, float]],
    alpha: float,
) -> dict[str, Any]:
    adj: list[list[tuple[int, float]]] = [[] for _ in range(n_nodes)]
    edge_map: dict[tuple[int, int], float] = {}
    for u, v, w in edges:
        if u == v:
            raise ValueError(f"Self-loop ({u}, {u}) not supported in Ollivier-Ricci graph")
        a_n, b_n = (u, v) if u < v else (v, u)
        if (a_n, b_n) in edge_map:
            raise ValueError(f"Duplicate undirected edge ({a_n}, {b_n})")
        edge_map[(a_n, b_n)] = w
        adj[u].append((v, w))
        adj[v].append((u, w))

    for u in range(n_nodes):
        if not adj[u]:
            raise ValueError(f"Disconnected isolated vertex {u}; Ollivier-Ricci requires a connected graph")

    dist = _dijkstra_apsp(n_nodes, adj)
    if not np.all(np.isfinite(dist)):
        raise ValueError("Graph is disconnected; Ollivier-Ricci requires a connected graph")

    # Lazy random walk measures mu_u: alpha at u, (1-alpha) * (1/w_uv) / sum(1/w_ux) (or uniform on unweighted)
    # Standard weighted convention: conductance c_uv = 1/w_uv (for unit weights, uniform 1/deg(u))
    measures: list[tuple[list[int], np.ndarray]] = []
    for u in range(n_nodes):
        supp: list[int] = []
        probs: list[float] = []
        if alpha > 0.0:
            supp.append(u)
            probs.append(alpha)
        conds = [1.0 / w for _, w in adj[u]]
        tot_c = sum(conds)
        for (nb, _), c_val in zip(adj[u], conds):
            supp.append(nb)
            probs.append((1.0 - alpha) * c_val / tot_c)
        measures.append((supp, np.array(probs, dtype=np.float64)))

    edge_results: list[dict[str, Any]] = []
    kappas: list[float] = []
    interior_kappas: list[float] = []
    max_duality_gap = 0.0
    all_duality_ok = True

    for (u, v), w_uv in sorted(edge_map.items()):
        supp_u, mu_u = measures[u]
        supp_v, mu_v = measures[v]
        cost_mat = dist[np.ix_(supp_u, supp_v)]
        ot = _exact_wasserstein1_transport(mu_u, mu_v, cost_mat)
        d_uv = float(dist[u, v])
        kappa = 1.0 - ot["w1"] / d_uv
        kappas.append(kappa)
        if len(adj[u]) > 1 and len(adj[v]) > 1:
            interior_kappas.append(kappa)
        max_duality_gap = max(max_duality_gap, ot["duality_gap"])
        all_duality_ok = all_duality_ok and ot["strong_duality_verified"]
        edge_results.append({
            "u": u,
            "v": v,
            "weight": w_uv,
            "shortest_path_d": d_uv,
            "w1": ot["w1"],
            "kappa": kappa,
            "duality_gap": ot["duality_gap"],
        })

    return {
        "n_nodes": n_nodes,
        "n_edges": len(edge_map),
        "idleness_alpha": alpha,
        "kappa_min": float(min(kappas)),
        "kappa_mean": float(sum(kappas) / len(kappas)),
        "kappa_max": float(max(kappas)),
        "interior_edge_count": len(interior_kappas),
        "interior_kappa_mean": float(sum(interior_kappas) / len(interior_kappas)) if interior_kappas else None,
        "interior_kappa_min": float(min(interior_kappas)) if interior_kappas else None,
        "max_lp_duality_gap": float(max_duality_gap),
        "all_ot_strong_duality_verified": bool(all_duality_ok),
        "edges": edge_results if len(edge_results) <= 64 else edge_results[:64],
    }


def _solve_ricci_ollivier(params: dict[str, Any]) -> dict[str, Any]:
    alpha = _as_float(params.get("alpha", 0.0), "alpha", min_val=0.0, max_val=0.95)
    if "edges" in params and params["edges"] is not None:
        raw_edges = params["edges"]
        if not isinstance(raw_edges, (list, tuple)) or len(raw_edges) == 0:
            raise ValueError("'edges' must be a non-empty list of [u, v] or [u, v, weight]")
        if len(raw_edges) > MAX_GRAPH_EDGES:
            raise ValueError(f"Edge count {len(raw_edges)} exceeds cap {MAX_GRAPH_EDGES}")
        parsed_edges: list[tuple[int, int, float]] = []
        max_node = -1
        for idx, e in enumerate(raw_edges):
            if not isinstance(e, (list, tuple)) or len(e) not in (2, 3):
                raise ValueError(f"Edge {idx} must be [u, v] or [u, v, weight]")
            u = _as_int(e[0], f"edges[{idx}][0]", min_val=0, max_val=MAX_GRAPH_NODES - 1)
            v = _as_int(e[1], f"edges[{idx}][1]", min_val=0, max_val=MAX_GRAPH_NODES - 1)
            w = _as_float(e[2], f"edges[{idx}][2]", min_val=1e-6, max_val=1e6, strictly_positive=True) if len(e) == 3 else 1.0
            parsed_edges.append((u, v, w))
            max_node = max(max_node, u, v)
        n_nodes = _as_int(params.get("n_nodes", max_node + 1), "n_nodes", min_val=max_node + 1, max_val=MAX_GRAPH_NODES)
        preset_name = "custom"
    else:
        preset_name = _as_str(params.get("preset", "complete"), "preset").lower()
        n_nodes, parsed_edges = _build_ollivier_graph_preset(preset_name, params)

    res = _compute_ollivier_ricci(n_nodes, parsed_edges, alpha)
    return {
        "ok": True,
        "verified": bool(res["all_ot_strong_duality_verified"]),
        "mode": "ricci_flow_perelman_oracle",
        "op": "ollivier_ricci",
        "graph_preset": preset_name,
        **res,
    }


def _solve_ricci_compare_geometries(params: dict[str, Any]) -> dict[str, Any]:
    alpha = _as_float(params.get("alpha", 0.0), "alpha", min_val=0.0, max_val=0.95)
    n_k, e_k = _build_ollivier_graph_preset("complete", {"n": 6})
    n_c, e_c = _build_ollivier_graph_preset("cycle", {"n": 8})
    n_g, e_g = _build_ollivier_graph_preset("torus_grid", {"m": 6, "k": 6})
    n_t, e_t = _build_ollivier_graph_preset("tree", {"degree": 3, "depth": 2})

    r_k = _compute_ollivier_ricci(n_k, e_k, alpha)
    r_c = _compute_ollivier_ricci(n_c, e_c, alpha)
    r_g = _compute_ollivier_ricci(n_g, e_g, alpha)
    r_t = _compute_ollivier_ricci(n_t, e_t, alpha)

    pos_ok = r_k["kappa_mean"] > 0.0
    zero_cycle_ok = abs(r_c["kappa_mean"]) < 1e-11
    zero_grid_ok = abs(r_g["kappa_mean"]) < 1e-11
    neg_tree_ok = (r_t["interior_kappa_min"] is not None) and (r_t["interior_kappa_min"] < 0.0)
    duality_ok = all(r["all_ot_strong_duality_verified"] for r in (r_k, r_c, r_g, r_t))
    verified = pos_ok and zero_cycle_ok and zero_grid_ok and neg_tree_ok and duality_ok
    return {
        "ok": True,
        "verified": bool(verified),
        "mode": "ricci_flow_perelman_oracle",
        "op": "compare_geometries",
        "idleness_alpha": alpha,
        "complete_K6_kappa": r_k["kappa_mean"],
        "cycle_C8_kappa": r_c["kappa_mean"],
        "torus_grid_6x6_kappa": r_g["kappa_mean"],
        "tree_deg3_interior_kappa": r_t["interior_kappa_min"],
        "geometry_sign_hierarchy_verified": bool(pos_ok and zero_cycle_ok and zero_grid_ok and neg_tree_ok),
        "all_ot_strong_duality_verified": bool(duality_ok),
    }


def solve_ricci_flow_perelman_oracle(params: dict[str, Any]) -> dict[str, Any]:
    """Action 2: Continuous 2D/3D Ricci flow, Perelman F & W monotonicity, and discrete Ollivier-Ricci curvature."""
    if "op" in params and params["op"] is not None:
        op = _as_str(params["op"], "op").lower()
    elif "edges" in params or "preset" in params:
        op = "ollivier_ricci"
    elif "A" in params or "B" in params or "C" in params:
        op = "berger_sphere"
    elif "R0" in params or "dim" in params:
        op = "round_sphere"
    else:
        op = "berger_sphere"

    if op == "round_sphere":
        return _solve_ricci_round_sphere(params)
    if op == "berger_sphere":
        return _solve_ricci_berger_sphere(params)
    if op == "ollivier_ricci":
        return _solve_ricci_ollivier(params)
    if op == "compare_geometries":
        return _solve_ricci_compare_geometries(params)
    raise ValueError(
        f"Unsupported ricci_flow_perelman_oracle op '{op}'; expected one of: "
        "round_sphere, berger_sphere, ollivier_ricci, compare_geometries"
    )


# ===========================================================================
# ACTION 3: `hodge_dec_cohomology_oracle`
# ===========================================================================
def _build_dec_preset(preset: str) -> tuple[int, list[tuple[int, int]], list[tuple[int, int, int]]]:
    p = preset.lower()
    if p == "tetrahedron":
        verts = 4
        tris = [(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)]
    elif p == "sphere":
        # Octahedron: V=6, E=12, F=8, beta=(1, 0, 1), chi=2
        verts = 6
        tris = [
            (0, 1, 2), (0, 2, 3), (0, 3, 4), (0, 4, 1),
            (5, 1, 2), (5, 2, 3), (5, 3, 4), (5, 4, 1),
        ]
    elif p == "torus":
        # 3x3 periodic triangulated torus: V=9, E=27, F=18, beta=(1, 2, 1), chi=0
        verts = 9
        tris = []
        for r in range(3):
            for c in range(3):
                v00 = r * 3 + c
                v01 = r * 3 + ((c + 1) % 3)
                v10 = ((r + 1) % 3) * 3 + c
                v11 = ((r + 1) % 3) * 3 + ((c + 1) % 3)
                tris.append(tuple(sorted((v00, v01, v11))))
                tris.append(tuple(sorted((v00, v10, v11))))
    elif p == "disk":
        # Wheel of 6 triangles around vertex 0: V=7, E=12, F=6, beta=(1, 0, 0), chi=1
        verts = 7
        tris = [tuple(sorted((0, 1 + i, 1 + ((i + 1) % 6)))) for i in range(6)]
    elif p == "annulus":
        # 4-gon cylinder ring: V=8, E=16, F=8, beta=(1, 1, 0), chi=0
        verts = 8
        tris = []
        for i in range(4):
            j = (i + 1) % 4
            tris.append(tuple(sorted((i, j, 4 + j))))
            tris.append(tuple(sorted((i, 4 + i, 4 + j))))
    elif p == "circle":
        verts = 6
        edges = [(i, (i + 1) % 6) for i in range(6)]
        return verts, sorted((min(u, v), max(u, v)) for u, v in edges), []
    elif p == "figure_eight":
        # Wedge of two 3-cycles sharing vertex 0: V=5, E=6, F=0, beta=(1, 2, 0), chi=-1
        verts = 5
        edges = [(0, 1), (1, 2), (0, 2), (0, 3), (3, 4), (0, 4)]
        return verts, sorted(edges), []
    elif p == "projective_plane":
        # Minimal 6-vertex RP^2 (antipodally identified icosahedron): V=6, E=15, F=10, Q-Betti=(1, 0, 0), chi=1
        verts = 6
        tris = [
            (0, 1, 2), (0, 2, 3), (0, 3, 4), (0, 4, 5), (0, 1, 5),
            (1, 2, 4), (2, 3, 5), (1, 3, 4), (2, 4, 5), (1, 3, 5),
        ]
    elif p == "klein_bottle":
        # 3x3 periodic grid with horizontal twist on seam r=2 -> r=0: V=9, E=27, F=18, Q-Betti=(1, 1, 0), chi=0
        verts = 9
        tris = []
        for r in range(3):
            for c in range(3):
                v00 = r * 3 + c
                v01 = r * 3 + ((c + 1) % 3)
                if r < 2:
                    v10 = (r + 1) * 3 + c
                    v11 = (r + 1) * 3 + ((c + 1) % 3)
                else:
                    # Flip c -> (3 - c) % 3 across the vertical identification
                    v10 = (3 - c) % 3
                    v11 = (3 - ((c + 1) % 3)) % 3
                tris.append(tuple(sorted((v00, v01, v11))))
                tris.append(tuple(sorted((v00, v10, v11))))
    else:
        raise ValueError(
            f"Unsupported DEC simplicial preset '{preset}'; expected one of: "
            "torus, sphere, tetrahedron, disk, annulus, circle, figure_eight, projective_plane, klein_bottle"
        )

    tris_sorted = sorted({tuple(sorted(t)) for t in tris})
    edge_set: set[tuple[int, int]] = set()
    for a, b, c in tris_sorted:
        for u, v in ((a, b), (b, c), (a, c)):
            edge_set.add((min(u, v), max(u, v)))
    return verts, sorted(edge_set), tris_sorted


def solve_hodge_dec_cohomology_oracle(params: dict[str, Any]) -> dict[str, Any]:
    """Action 3: Exact Discrete Exterior Calculus (d_0, d_1), Hodge Laplacians, Hodge decomposition & Betti numbers."""
    if "edges" in params or "triangles" in params or "n_vertices" in params:
        preset_name = "custom"
        raw_edges = params.get("edges")
        raw_tris = params.get("triangles", [])
        auto_edges = _as_bool(params.get("auto_edges", False), "auto_edges")

        if raw_tris is None:
            raw_tris = []
        if not isinstance(raw_tris, (list, tuple)):
            raise ValueError("'triangles' must be a list of [u, v, w] vertex triples")
        if len(raw_tris) > MAX_DEC_TRIANGLES:
            raise ValueError(f"Triangle count {len(raw_tris)} exceeds cap {MAX_DEC_TRIANGLES}")

        parsed_tris: list[tuple[int, int, int]] = []
        max_v = -1
        for idx, t in enumerate(raw_tris):
            if not isinstance(t, (list, tuple)) or len(t) != 3:
                raise ValueError(f"Triangle {idx} must be a 3-element vertex list [u, v, w]")
            u = _as_int(t[0], f"triangles[{idx}][0]", min_val=0, max_val=MAX_DEC_VERTICES - 1)
            v = _as_int(t[1], f"triangles[{idx}][1]", min_val=0, max_val=MAX_DEC_VERTICES - 1)
            w = _as_int(t[2], f"triangles[{idx}][2]", min_val=0, max_val=MAX_DEC_VERTICES - 1)
            if len({u, v, w}) != 3:
                raise ValueError(f"Degenerate triangle {idx} with duplicate vertex: {[u, v, w]}")
            parsed_tris.append(tuple(sorted((u, v, w))))
            max_v = max(max_v, u, v, w)

        edge_set: set[tuple[int, int]] = set()
        if raw_edges is not None:
            if not isinstance(raw_edges, (list, tuple)):
                raise ValueError("'edges' must be a list of [u, v] vertex pairs")
            if len(raw_edges) > MAX_DEC_EDGES:
                raise ValueError(f"Edge count {len(raw_edges)} exceeds cap {MAX_DEC_EDGES}")
            for idx, e in enumerate(raw_edges):
                if not isinstance(e, (list, tuple)) or len(e) != 2:
                    raise ValueError(f"Edge {idx} must be a 2-element vertex list [u, v]")
                u = _as_int(e[0], f"edges[{idx}][0]", min_val=0, max_val=MAX_DEC_VERTICES - 1)
                v = _as_int(e[1], f"edges[{idx}][1]", min_val=0, max_val=MAX_DEC_VERTICES - 1)
                if u == v:
                    raise ValueError(f"Degenerate self-loop edge {idx}: [{u}, {v}]")
                edge_set.add((min(u, v), max(u, v)))
                max_v = max(max_v, u, v)
        elif auto_edges and parsed_tris:
            pass
        else:
            raise ValueError("Provide 'edges' (or set auto_edges=True with 'triangles')")

        for a, b, c in parsed_tris:
            for e_pair in ((a, b), (b, c), (a, c)):
                if e_pair not in edge_set:
                    if auto_edges:
                        edge_set.add(e_pair)
                    else:
                        raise ValueError(f"Triangle {(a, b, c)} references missing boundary edge {e_pair}")

        if len(edge_set) > MAX_DEC_EDGES:
            raise ValueError(f"Total edge count {len(edge_set)} exceeds cap {MAX_DEC_EDGES}")
        edges = sorted(edge_set)
        triangles = sorted(set(parsed_tris))
        n_v = _as_int(params.get("n_vertices", max(1, max_v + 1)), "n_vertices", min_val=max(1, max_v + 1), max_val=MAX_DEC_VERTICES)
    else:
        preset_name = _as_str(params.get("preset", "torus"), "preset").lower()
        n_v, edges, triangles = _build_dec_preset(preset_name)

    n_e = len(edges)
    n_f = len(triangles)
    edge_index = {e: idx for idx, e in enumerate(edges)}

    # Build exact integer coboundary matrices d_0 (E x V) and d_1 (F x E)
    d0_int = np.zeros((n_e, n_v), dtype=np.int64)
    for idx, (u, v) in enumerate(edges):
        d0_int[idx, u] = -1
        d0_int[idx, v] = 1

    d1_int = np.zeros((n_f, n_e), dtype=np.int64)
    for idx, (a, b, c) in enumerate(triangles):
        # Oriented boundary of (a < b < c): +(a,b) + (b,c) - (a,c)
        d1_int[idx, edge_index[(a, b)]] = 1
        d1_int[idx, edge_index[(b, c)]] = 1
        d1_int[idx, edge_index[(a, c)]] = -1

    # Exact integer cochain complex proof: d_1 @ d_0 == 0 identically!
    if n_f > 0 and n_e > 0:
        d1_d0_max_abs = int(np.max(np.abs(d1_int @ d0_int)))
    else:
        d1_d0_max_abs = 0
    cochain_identity_exact = (d1_d0_max_abs == 0)

    # Exact Q-rank Betti numbers via exact Fraction Gaussian elimination
    rank_d0 = _exact_rational_rank([[Fraction(int(x)) for x in row] for row in d0_int]) if n_e > 0 else 0
    rank_d1 = _exact_rational_rank([[Fraction(int(x)) for x in row] for row in d1_int]) if n_f > 0 else 0
    beta_0 = n_v - rank_d0
    beta_1 = n_e - rank_d0 - rank_d1
    beta_2 = n_f - rank_d1

    euler_simplicial = n_v - n_e + n_f
    euler_betti = beta_0 - beta_1 + beta_2
    euler_poincare_verified = (euler_simplicial == euler_betti)

    # Optional positive diagonal Hodge star metrics (defaults to identity combinatorial metric)
    def _parse_star(key: str, length: int) -> np.ndarray:
        if key in params and params[key] is not None:
            w = _as_real_vector(params[key], key, min_len=length, max_len=length, max_abs=1e6)
            if np.any(w <= 0.0):
                raise ValueError(f"Hodge star weights '{key}' must be strictly positive")
            return w
        return np.ones(length, dtype=np.float64)

    w0 = _parse_star("hodge_star_0", n_v)
    w1 = _parse_star("hodge_star_1", n_e) if n_e > 0 else np.ones(0, dtype=np.float64)
    w2 = _parse_star("hodge_star_2", n_f) if n_f > 0 else np.ones(0, dtype=np.float64)

    d0 = d0_int.astype(np.float64)
    d1 = d1_int.astype(np.float64)

    # Symmetric metric-conjugated coboundaries: D0 = W1^{1/2} d0 W0^{-1/2}, D1 = W2^{1/2} d1 W1^{-1/2}
    # So the symmetric Hodge Laplacians in orthonormalized coordinates are:
    #   L0 = D0^T D0,  L1 = D0 D0^T + D1^T D1,  L2 = D1 D1^T
    # Note: for combinatorial metric (W_k = I), L0 = d0^T d0, L1 = d0 d0^T + d1^T d1, L2 = d1 d1^T!
    s0 = np.sqrt(w0)
    s1 = np.sqrt(w1)
    s2 = np.sqrt(w2)
    D0 = (s1[:, None] * d0) / s0[None, :] if n_e > 0 else np.zeros((0, n_v), dtype=np.float64)
    D1 = (s2[:, None] * d1) / s1[None, :] if (n_f > 0 and n_e > 0) else np.zeros((n_f, n_e), dtype=np.float64)

    L0 = D0.T @ D0 if n_e > 0 else np.zeros((n_v, n_v), dtype=np.float64)
    L1_down = D0 @ D0.T if n_e > 0 else np.zeros((0, 0), dtype=np.float64)
    L1_up = D1.T @ D1 if (n_f > 0 and n_e > 0) else np.zeros((n_e, n_e), dtype=np.float64)
    L1 = L1_down + L1_up
    L2 = D1 @ D1.T if n_f > 0 else np.zeros((0, 0), dtype=np.float64)

    ev0 = np.linalg.eigvalsh(0.5 * (L0 + L0.T)) if n_v > 0 else np.zeros(0)
    ev1, vecs1 = np.linalg.eigh(0.5 * (L1 + L1.T)) if n_e > 0 else (np.zeros(0), np.zeros((0, 0)))
    ev2 = np.linalg.eigvalsh(0.5 * (L2 + L2.T)) if n_f > 0 else np.zeros(0)

    ker_tol = 1e-9
    hodge_b0 = int(np.sum(np.abs(ev0) < ker_tol))
    hodge_b1 = int(np.sum(np.abs(ev1) < ker_tol))
    hodge_b2 = int(np.sum(np.abs(ev2) < ker_tol))
    hodge_matches_rational_betti = (hodge_b0 == beta_0 and hodge_b1 == beta_1 and hodge_b2 == beta_2)

    # Extract W1-orthonormal harmonic 1-cochain basis (mapped back via W1^{-1/2})
    harm_idx = [i for i, val in enumerate(ev1) if abs(float(val)) < ker_tol]
    harm_basis = [(vecs1[:, i] / s1).tolist() for i in harm_idx[:8]] if n_e > 0 else []

    # Exact Hodge decomposition of 1-cochain omega = d0 alpha + d1^* beta + gamma_harm
    # where d1^* = W1^{-1} d1^T W2 (equals d1^T for combinatorial Hodge stars!)
    hodge_decomp: dict[str, Any] = {"has_edges": n_e > 0}
    decomp_ok = True
    if n_e > 0:
        if "omega" in params and params["omega"] is not None:
            omega = _as_real_vector(params["omega"], "omega", min_len=n_e, max_len=n_e, max_abs=1e6)
        else:
            # Deterministic non-trivial test 1-cochain having exact, coexact, and harmonic components!
            omega = np.array([math.sin(1.3 * (i + 1)) + 0.5 * math.cos(0.7 * i) for i in range(n_e)], dtype=np.float64)
            if harm_idx:
                omega = omega + 1.25 * (vecs1[:, harm_idx[0]] / s1)

        # Solve in W1^{1/2}-orthonormalized space: omega_hat = s1 * omega
        omega_hat = s1 * omega
        # Exact component: min ||D0 alpha_hat - omega_hat||_2
        alpha_hat, _, _, _ = np.linalg.lstsq(D0, omega_hat, rcond=None)
        alpha = alpha_hat / s0
        omega_exact = d0 @ alpha

        # Coexact component: min ||D1^T beta_hat - omega_hat||_2
        if n_f > 0:
            beta_hat, _, _, _ = np.linalg.lstsq(D1.T, omega_hat, rcond=None)
            beta = beta_hat * s2  # so d1^* beta_orig = W1^{-1} d1^T (W2 beta_orig) = W1^{-1/2} D1^T beta_hat
            omega_coexact = (d1.T @ (w2 * (beta_hat / s2))) / w1
        else:
            beta = np.zeros(0, dtype=np.float64)
            omega_coexact = np.zeros(n_e, dtype=np.float64)

        omega_harm = omega - omega_exact - omega_coexact

        def _ip1(x: np.ndarray, y: np.ndarray) -> float:
            return float(np.sum(w1 * x * y))

        recon_err = float(np.linalg.norm(s1 * (omega - (omega_exact + omega_coexact + omega_harm))))
        ip_ex_co = abs(_ip1(omega_exact, omega_coexact))
        ip_ex_ha = abs(_ip1(omega_exact, omega_harm))
        ip_co_ha = abs(_ip1(omega_coexact, omega_harm))

        n2_tot = _ip1(omega, omega)
        n2_ex = _ip1(omega_exact, omega_exact)
        n2_co = _ip1(omega_coexact, omega_coexact)
        n2_ha = _ip1(omega_harm, omega_harm)
        pythag_err = abs(n2_tot - (n2_ex + n2_co + n2_ha))

        # Differential operator annihilation checks:
        #   d1(omega_exact) = 0, d0^*(omega_coexact) = 0, d0^*(omega_harm) = 0, d1(omega_harm) = 0, Delta_1(omega_harm) = 0
        curl_exact_err = float(np.linalg.norm(d1 @ omega_exact)) if n_f > 0 else 0.0
        div_coexact_err = float(np.linalg.norm(d0.T @ (w1 * omega_coexact)))
        div_harm_err = float(np.linalg.norm(d0.T @ (w1 * omega_harm)))
        curl_harm_err = float(np.linalg.norm(d1 @ omega_harm)) if n_f > 0 else 0.0
        lap_harm_err = float(np.linalg.norm(L1 @ (s1 * omega_harm)))

        scale = max(1.0, math.sqrt(n2_tot), n2_tot)
        decomp_ok = (
            recon_err < 1e-11 * scale
            and ip_ex_co < 1e-10 * scale
            and ip_ex_ha < 1e-10 * scale
            and ip_co_ha < 1e-10 * scale
            and pythag_err < 1e-10 * scale
            and curl_exact_err < 1e-11 * scale
            and div_coexact_err < 1e-11 * scale
            and div_harm_err < 1e-10 * scale
            and curl_harm_err < 1e-10 * scale
            and lap_harm_err < 1e-10 * scale
        )
        hodge_decomp = {
            "has_edges": True,
            "norm_sq_total": n2_tot,
            "norm_sq_exact": n2_ex,
            "norm_sq_coexact": n2_co,
            "norm_sq_harmonic": n2_ha,
            "reconstruction_error": recon_err,
            "inner_exact_coexact": ip_ex_co,
            "inner_exact_harmonic": ip_ex_ha,
            "inner_coexact_harmonic": ip_co_ha,
            "pythagorean_energy_error": pythag_err,
            "d1_omega_exact_err": curl_exact_err,
            "div_omega_coexact_err": div_coexact_err,
            "div_omega_harmonic_err": div_harm_err,
            "d1_omega_harmonic_err": curl_harm_err,
            "laplacian_omega_harmonic_err": lap_harm_err,
            "orthogonality_verified": bool(decomp_ok),
            "omega_exact": omega_exact.tolist() if n_e <= 64 else omega_exact[:64].tolist(),
            "omega_coexact": omega_coexact.tolist() if n_e <= 64 else omega_coexact[:64].tolist(),
            "omega_harmonic": omega_harm.tolist() if n_e <= 64 else omega_harm[:64].tolist(),
        }

    def _spectral_gap(evs: np.ndarray) -> float | None:
        pos = [float(x) for x in evs if float(x) > ker_tol]
        return min(pos) if pos else None

    verified = cochain_identity_exact and hodge_matches_rational_betti and euler_poincare_verified and decomp_ok
    return {
        "ok": True,
        "verified": bool(verified),
        "mode": "hodge_dec_cohomology_oracle",
        "preset": preset_name,
        "simplicial_counts": {"V": n_v, "E": n_e, "F": n_f},
        "d1_d0_max_abs_exact_int": d1_d0_max_abs,
        "cochain_complex_d1_d0_eq_0": bool(cochain_identity_exact),
        "exact_ranks": {"rank_d0": rank_d0, "rank_d1": rank_d1},
        "betti_numbers": {"beta_0": beta_0, "beta_1": beta_1, "beta_2": beta_2},
        "hodge_kernel_dims": {"ker_Delta0": hodge_b0, "ker_Delta1": hodge_b1, "ker_Delta2": hodge_b2},
        "hodge_matches_exact_Q_betti": bool(hodge_matches_rational_betti),
        "euler_characteristic_simplicial": euler_simplicial,
        "euler_characteristic_betti": euler_betti,
        "euler_poincare_verified": bool(euler_poincare_verified),
        "spectral_gaps": {
            "Delta_0": _spectral_gap(ev0),
            "Delta_1": _spectral_gap(ev1),
            "Delta_2": _spectral_gap(ev2),
        },
        "harmonic_1_form_basis_count": len(harm_idx),
        "harmonic_1_form_basis_sample": harm_basis[:4],
        "hodge_decomposition": hodge_decomp,
    }


# ===========================================================================
# ACTION 4: `lattice_sphere_pslq_oracle`
# ===========================================================================
def _exact_gram_matrix(basis: list[list[Fraction]]) -> list[list[Fraction]]:
    m = len(basis)
    n = len(basis[0]) if m > 0 else 0
    G: list[list[Fraction]] = []
    for i in range(m):
        row: list[Fraction] = []
        for j in range(m):
            s = Fraction(0)
            for k in range(n):
                s += basis[i][k] * basis[j][k]
            row.append(s)
        G.append(row)
    return G


def _exact_gram_schmidt(basis: list[list[Fraction]]) -> tuple[list[list[Fraction]], list[list[Fraction]], list[Fraction]]:
    """Exact Fraction Gram-Schmidt orthogonalization of row vectors `basis`."""
    m = len(basis)
    n = len(basis[0])
    ortho: list[list[Fraction]] = []
    mu: list[list[Fraction]] = [[Fraction(0)] * m for _ in range(m)]
    B_sq: list[Fraction] = []
    for i in range(m):
        v = [Fraction(x) for x in basis[i]]
        for j in range(i):
            if B_sq[j] == 0:
                raise ValueError("Linearly dependent lattice basis vectors encountered")
            dot_ij = sum(basis[i][k] * ortho[j][k] for k in range(n))
            m_ij = dot_ij / B_sq[j]
            mu[i][j] = m_ij
            for k in range(n):
                v[k] -= m_ij * ortho[j][k]
        mu[i][i] = Fraction(1)
        sq = sum(x * x for x in v)
        if sq <= 0:
            raise ValueError("Linearly dependent lattice basis vectors encountered")
        ortho.append(v)
        B_sq.append(sq)
    return ortho, mu, B_sq


def _round_nearest_fraction(q: Fraction) -> int:
    """Round Fraction to nearest integer (floor(q + 1/2))."""
    shifted = q + Fraction(1, 2)
    return shifted.numerator // shifted.denominator


def _exact_lll_reduce(
    basis_in: list[list[Fraction]],
    delta: Fraction = Fraction(3, 4),
) -> dict[str, Any]:
    """Exact Fraction Lenstra-Lenstra-Lovasz (LLL) lattice basis reduction with unimodular U."""
    m = len(basis_in)
    n = len(basis_in[0])
    B = [[Fraction(x) for x in row] for row in basis_in]
    U: list[list[int]] = [[1 if i == j else 0 for j in range(m)] for i in range(m)]

    _, mu, B_sq = _exact_gram_schmidt(B)
    k = 1
    iters = 0
    swaps = 0

    while k < m:
        iters += 1
        if iters > MAX_LLL_ITERS:
            raise ValueError(f"LLL iteration cap ({MAX_LLL_ITERS}) exceeded")
        # Size-reduce row k against j = k-1 .. 0
        changed = False
        for j in range(k - 1, -1, -1):
            if abs(mu[k][j]) > Fraction(1, 2):
                q = _round_nearest_fraction(mu[k][j])
                if q != 0:
                    changed = True
                    for c in range(n):
                        B[k][c] -= q * B[j][c]
                    for c in range(m):
                        U[k][c] -= q * U[j][c]
                    for l_idx in range(j + 1):
                        mu[k][l_idx] -= q * mu[j][l_idx]
        if changed:
            _, mu, B_sq = _exact_gram_schmidt(B)

        # Lovasz condition: B_sq[k] >= (delta - mu[k][k-1]^2) * B_sq[k-1]
        if B_sq[k] >= (delta - mu[k][k - 1] * mu[k][k - 1]) * B_sq[k - 1]:
            k += 1
        else:
            B[k], B[k - 1] = B[k - 1], B[k]
            U[k], U[k - 1] = U[k - 1], U[k]
            swaps += 1
            _, mu, B_sq = _exact_gram_schmidt(B)
            k = max(k - 1, 1)

    # Full exact rational verification of LLL output!
    _, mu_f, B_sq_f = _exact_gram_schmidt(B)
    size_reduced = all(abs(mu_f[i][j]) <= Fraction(1, 2) for i in range(m) for j in range(i))
    lovasz_ok = all(
        B_sq_f[i] >= (delta - mu_f[i][i - 1] * mu_f[i][i - 1]) * B_sq_f[i - 1]
        for i in range(1, m)
    )

    # Exact U * B_orig == B_red check
    ub_ok = True
    for i in range(m):
        for c in range(n):
            val = sum(U[i][r] * basis_in[r][c] for r in range(m))
            if val != B[i][c]:
                ub_ok = False
                break
        if not ub_ok:
            break

    det_U = _exact_rational_det([[Fraction(x) for x in row] for row in U])
    unimodular_ok = (abs(det_U) == Fraction(1))

    G_orig = _exact_gram_matrix(basis_in)
    G_red = _exact_gram_matrix(B)
    det_orig = _exact_rational_det(G_orig)
    det_red = _exact_rational_det(G_red)
    det_preserved = (det_orig == det_red)

    # Exact LLL Hermite factor bound: ||b_0|| <= (4 / (4*delta - 1))^{(m-1)/4} * (det G)^{1/(2m)}
    b0_norm = math.sqrt(float(G_red[0][0]))
    covol = math.sqrt(float(det_red))
    alpha_lll = 4.0 / (4.0 * float(delta) - 1.0)
    hermite_rhs = (alpha_lll ** (0.25 * (m - 1))) * (covol ** (1.0 / float(m)))
    hermite_bound_ok = b0_norm <= hermite_rhs * (1.0 + 1e-12)

    orig_prod_norms = math.prod(math.sqrt(float(G_orig[i][i])) for i in range(m))
    red_prod_norms = math.prod(math.sqrt(float(G_red[i][i])) for i in range(m))
    orth_defect_orig = orig_prod_norms / covol
    orth_defect_red = red_prod_norms / covol

    return {
        "reduced_basis": B,
        "U": U,
        "det_U": int(det_U.numerator) if det_U.denominator == 1 else float(det_U),
        "gram_det_exact": det_red,
        "iterations": iters,
        "swaps": swaps,
        "size_reduced_exact": bool(size_reduced),
        "lovasz_condition_exact": bool(lovasz_ok),
        "ub_equals_reduced_exact": bool(ub_ok),
        "unimodular_transform_exact": bool(unimodular_ok),
        "gram_det_preserved_exact": bool(det_preserved),
        "b0_norm": b0_norm,
        "lll_hermite_bound": hermite_rhs,
        "hermite_bound_verified": bool(hermite_bound_ok),
        "orthogonality_defect_before": orth_defect_orig,
        "orthogonality_defect_after": orth_defect_red,
    }


def _fincke_pohst_shortest_vectors(
    G_exact: list[list[Fraction]],
    radius_sq_bound: float,
) -> dict[str, Any]:
    """Exact Fincke-Pohst sphere enumeration of ALL nonzero lattice vectors z in Z^d with z^T G z <= radius_sq_bound."""
    d = len(G_exact)
    G_np = np.array([[float(x) for x in row] for row in G_exact], dtype=np.float64)
    # Cholesky G = L L^T => z^T G z = ||L^T z||_2^2 = ||R z||_2^2 with upper-triangular R = L^T
    L = np.linalg.cholesky(0.5 * (G_np + G_np.T))
    R = L.T
    eps = 1e-9

    z = [0] * d
    found_exact: list[tuple[Fraction, tuple[int, ...]]] = []
    truncated = False

    def _exact_quad_form(vec: list[int]) -> Fraction:
        total = Fraction(0)
        for i in range(d):
            zi = vec[i]
            if zi == 0:
                continue
            total += G_exact[i][i] * (zi * zi)
            for j in range(i + 1, d):
                zj = vec[j]
                if zj != 0:
                    total += Fraction(2) * G_exact[i][j] * (zi * zj)
        return total

    def _recurse(level: int, partial_sq: float) -> None:
        nonlocal truncated
        if truncated:
            return
        if level < 0:
            if any(v != 0 for v in z):
                q_ex = _exact_quad_form(z)
                if float(q_ex) <= radius_sq_bound + 1e-12:
                    found_exact.append((q_ex, tuple(z)))
                    if len(found_exact) >= MAX_FP_ENUM_VECTORS:
                        truncated = True
            return
        rem = radius_sq_bound + eps - partial_sq
        if rem < 0.0:
            return
        shift = 0.0
        for j in range(level + 1, d):
            shift += float(R[level, j]) * z[j]
        rii = float(R[level, level])
        span = math.sqrt(max(0.0, rem))
        lo = int(math.ceil((-span - shift) / rii))
        hi = int(math.floor((span - shift) / rii))
        for val in range(lo, hi + 1):
            z[level] = val
            delta = rii * val + shift
            new_sq = partial_sq + delta * delta
            if new_sq <= radius_sq_bound + eps:
                _recurse(level - 1, new_sq)
            if truncated:
                return
        z[level] = 0

    _recurse(d - 1, 0.0)
    if not found_exact:
        return {"min_norm_sq_exact": None, "kissing_number": 0, "truncated": truncated, "sample_roots": []}

    min_q = min(q for q, _ in found_exact)
    minimal_vecs = [vec for q, vec in found_exact if q == min_q]
    return {
        "min_norm_sq_exact": min_q,
        "kissing_number": len(minimal_vecs),
        "total_enumerated_in_ball": len(found_exact),
        "truncated": truncated,
        "sample_roots": [list(v) for v in minimal_vecs[:8]],
    }


def _root_lattice_basis(name: str) -> tuple[str, list[list[Fraction]]]:
    nm = name.upper()
    if nm == "E8":
        # Exact Bourbaki simple-root basis of E_8 in (1/2 Z)^8
        h = Fraction(1, 2)
        nh = Fraction(-1, 2)
        z = Fraction(0)
        o = Fraction(1)
        no = Fraction(-1)
        basis = [
            [h, nh, nh, nh, nh, nh, nh, h],
            [o, o, z, z, z, z, z, z],
            [no, o, z, z, z, z, z, z],
            [z, no, o, z, z, z, z, z],
            [z, z, no, o, z, z, z, z],
            [z, z, z, no, o, z, z, z],
            [z, z, z, z, no, o, z, z],
            [z, z, z, z, z, no, o, z],
        ]
        return "E8", basis
    if nm == "D4":
        z, o, no = Fraction(0), Fraction(1), Fraction(-1)
        basis = [
            [o, no, z, z],
            [z, o, no, z],
            [z, z, o, no],
            [z, z, o, o],
        ]
        return "D4", basis
    if nm == "A2":
        z, o, no = Fraction(0), Fraction(1), Fraction(-1)
        basis = [
            [o, no, z],
            [z, o, no],
        ]
        return "A2", basis
    if nm == "A3":
        z, o, no = Fraction(0), Fraction(1), Fraction(-1)
        basis = [
            [o, no, z, z],
            [z, o, no, z],
            [z, z, o, no],
        ]
        return "A3", basis
    if nm in ("Z8", "Z4", "Z2", "Z3"):
        d = int(nm[1:])
        basis = [[Fraction(1 if i == j else 0) for j in range(d)] for i in range(d)]
        return nm, basis
    raise ValueError(f"Unsupported root lattice '{name}'; expected one of: E8, D4, A2, A3, Z2, Z3, Z4, Z8, compare")


def _analyze_root_lattice(name: str) -> dict[str, Any]:
    canonical, basis = _root_lattice_basis(name)
    d = len(basis)
    G = _exact_gram_matrix(basis)
    det_G = _exact_rational_det(G)
    is_integral = all(G[i][j].denominator == 1 for i in range(d) for j in range(d))
    is_even = is_integral and all((G[i][i].numerator % 2 == 0) for i in range(d))
    is_unimodular = (det_G == Fraction(1))

    # Shortest vector bound: min diagonal of Gram matrix is an exact upper bound on lambda_1^2!
    r2_bound = float(min(G[i][i] for i in range(d)))
    fp = _fincke_pohst_shortest_vectors(G, r2_bound)
    lam1_sq = fp["min_norm_sq_exact"]
    if lam1_sq is None:
        raise RuntimeError(f"Fincke-Pohst failed to find minimal vectors for {canonical}")
    lam1 = math.sqrt(float(lam1_sq))
    pack_r = 0.5 * lam1
    vol_ball = (math.pi ** (0.5 * d)) / math.gamma(0.5 * d + 1.0) * (pack_r ** d)
    covol = math.sqrt(float(det_G))
    packing_density = vol_ball / covol
    hermite_inv = float(lam1_sq) / (float(det_G) ** (1.0 / float(d)))

    viazovska_check = None
    if canonical == "E8":
        viazovska_exact = (math.pi ** 4) / 384.0
        viazovska_check = {
            "formula": "pi^4 / 384",
            "exact_value": viazovska_exact,
            "abs_error": abs(packing_density - viazovska_exact),
            "verified": abs(packing_density - viazovska_exact) < 1e-15 and fp["kissing_number"] == 240 and is_unimodular and is_even,
        }

    return {
        "lattice": canonical,
        "rank": d,
        "gram_matrix": [[int(x.numerator) if x.denominator == 1 else float(x) for x in row] for row in G],
        "gram_determinant": int(det_G.numerator) if det_G.denominator == 1 else float(det_G),
        "is_integral": bool(is_integral),
        "is_even": bool(is_even),
        "is_unimodular": bool(is_unimodular),
        "minimal_norm_sq": int(lam1_sq.numerator) if lam1_sq.denominator == 1 else float(lam1_sq),
        "kissing_number": int(fp["kissing_number"]),
        "sphere_packing_density": float(packing_density),
        "hermite_invariant": float(hermite_inv),
        "sample_minimal_root_coords": fp["sample_roots"],
        "viazovska_theorem_check": viazovska_check,
    }


def _pslq_find_relation(
    x_orig: list[Decimal],
    prec: int,
    max_iters: int = MAX_PSLQ_ITERS,
    tol_digits: int | None = None,
    max_coeff: int = 10_000,
) -> dict[str, Any]:
    """True arbitrary-precision Decimal Ferguson-Bailey PSLQ integer relation algorithm."""
    n = len(x_orig)
    if n < 2 or n > MAX_PSLQ_DIM:
        raise ValueError(f"PSLQ vector dimension {n} must be in [2, {MAX_PSLQ_DIM}]")

    work_prec = prec + 18
    tol_d = tol_digits if tol_digits is not None else max(10, prec - 12)
    with decimal.localcontext() as ctx:
        ctx.prec = work_prec
        norm_x = sum((v * v for v in x_orig), Decimal(0)).sqrt()
        if norm_x == 0:
            raise ValueError("PSLQ input vector is identically zero")
        x = [v / norm_x for v in x_orig]

        # Partial norms s_k = sqrt(sum_{j=k}^{n-1} x_j^2)
        s = [Decimal(0)] * n
        acc = Decimal(0)
        for k in range(n - 1, -1, -1):
            acc += x[k] * x[k]
            s[k] = acc.sqrt()

        # Lower-trapezoidal H (n x (n-1))
        H: list[list[Decimal]] = [[Decimal(0)] * (n - 1) for _ in range(n)]
        for i in range(n):
            for j in range(n - 1):
                if j > i:
                    H[i][j] = Decimal(0)
                elif j == i:
                    H[i][j] = s[i + 1] / s[i] if s[i] != 0 else Decimal(0)
                else:
                    denom = s[j] * s[j + 1]
                    H[i][j] = (-x[i] * x[j] / denom) if denom != 0 else Decimal(0)

        A: list[list[int]] = [[1 if i == j else 0 for j in range(n)] for i in range(n)]
        B: list[list[int]] = [[1 if i == j else 0 for j in range(n)] for i in range(n)]
        y = list(x)

        gamma = Decimal(2) / Decimal(3).sqrt()
        tol = Decimal(10) ** (-tol_d)

        def _nint(val: Decimal) -> int:
            return int(val.to_integral_value(rounding=decimal.ROUND_HALF_EVEN))

        def _hermite_reduce() -> None:
            for i in range(1, n):
                for j in range(min(i - 1, n - 2), -1, -1):
                    if H[j][j] == 0:
                        continue
                    t = _nint(H[i][j] / H[j][j])
                    if t != 0:
                        t_dec = Decimal(t)
                        y[j] += t_dec * y[i]
                        for k_c in range(j + 1):
                            H[i][k_c] -= t_dec * H[j][k_c]
                        for k_c in range(n):
                            A[i][k_c] -= t * A[j][k_c]
                            B[k_c][j] += t * B[k_c][i]

        _hermite_reduce()

        found_rel: list[int] | None = None
        found_res: Decimal | None = None
        iters_used = 0

        def _canonicalize_rel(col: list[int]) -> list[int]:
            g = 0
            for v in col:
                g = math.gcd(g, abs(v))
            if g > 1:
                col = [v // g for v in col]
            for v in col:
                if v != 0:
                    if v < 0:
                        col = [-u for u in col]
                    break
            return col

        def _check_candidates() -> tuple[list[int] | None, Decimal | None]:
            best_rel: list[int] | None = None
            best_res: Decimal | None = None
            for col_j in range(n):
                cand = [B[row_i][col_j] for row_i in range(n)]
                if not any(cand):
                    continue
                if max(abs(c) for c in cand) > max_coeff:
                    continue
                res_raw = abs(sum((Decimal(cand[row_i]) * x[row_i] for row_i in range(n)), Decimal(0)))
                if res_raw < tol:
                    if best_res is None or res_raw < best_res:
                        best_res = res_raw
                        best_rel = _canonicalize_rel(cand)
            return best_rel, best_res

        found_rel, found_res = _check_candidates()

        for it in range(1, max_iters + 1):
            if found_rel is not None:
                break
            iters_used = it
            # Step 1: Select m maximizing gamma^{m+1} * |H[m][m]|
            best_m = 0
            best_score = Decimal(-1)
            g_pow = gamma
            for m_i in range(n - 1):
                sc = g_pow * abs(H[m_i][m_i])
                if sc > best_score:
                    best_score = sc
                    best_m = m_i
                g_pow *= gamma

            m = best_m
            # Step 2: Swap m and m + 1
            y[m], y[m + 1] = y[m + 1], y[m]
            H[m], H[m + 1] = H[m + 1], H[m]
            A[m], A[m + 1] = A[m + 1], A[m]
            for r_i in range(n):
                B[r_i][m], B[r_i][m + 1] = B[r_i][m + 1], B[r_i][m]

            # Step 3: Remove corner H[m][m+1] via 2x2 Givens rotation if m < n - 2
            if m < n - 2:
                h0 = H[m][m]
                h1 = H[m][m + 1]
                t0 = (h0 * h0 + h1 * h1).sqrt()
                if t0 > 0:
                    t1 = h0 / t0
                    t2 = h1 / t0
                    for r_i in range(m, n):
                        u1 = H[r_i][m]
                        u2 = H[r_i][m + 1]
                        H[r_i][m] = t1 * u1 + t2 * u2
                        H[r_i][m + 1] = -t2 * u1 + t1 * u2

            # Step 4: Hermite reduce
            _hermite_reduce()

            # Step 5: Check for discovered relation
            found_rel, found_res = _check_candidates()
            if found_rel is not None:
                break
            # Stop early if all B entries exploded far beyond max_coeff
            if min(max(abs(B[r][c]) for r in range(n)) for c in range(n)) > max_coeff * 100:
                break

        # Exclusion bound M = 1 / max_j |H[j][j]|
        max_h_diag = max((abs(H[j][j]) for j in range(n - 1)), default=Decimal(0))
        excl_bound = float(Decimal(1) / max_h_diag) if max_h_diag > Decimal("1e-30") else 0.0

        orig_residual = None
        if found_rel is not None:
            orig_residual = float(abs(sum((Decimal(found_rel[i]) * x_orig[i] for i in range(n)), Decimal(0))))

    return {
        "relation_found": found_rel is not None,
        "relation": found_rel,
        "residual_orig": orig_residual,
        "residual_normalized": float(found_res) if found_res is not None else None,
        "iterations": iters_used,
        "exclusion_norm_lower_bound": excl_bound,
    }


def _lll_find_relation(
    x_orig: list[Decimal],
    scale_digits: int,
    max_coeff: int = 10_000,
) -> dict[str, Any]:
    """Independent HJLS/LLL integer relation finder using exact Fraction LLL on [I_n | floor(10^S x)]."""
    n = len(x_orig)
    with decimal.localcontext() as ctx:
        ctx.prec = scale_digits + 24
        scale = Decimal(10) ** scale_digits
        basis: list[list[Fraction]] = []
        for i in range(n):
            row = [Fraction(1 if i == j else 0) for j in range(n)]
            scaled_int = int((x_orig[i] * scale).to_integral_value(rounding=decimal.ROUND_HALF_EVEN))
            row.append(Fraction(scaled_int))
            basis.append(row)

    lll_res = _exact_lll_reduce(basis, delta=Fraction(99, 100))
    B_red = lll_res["reduced_basis"]
    best_rel: list[int] | None = None
    best_res: Decimal | None = None
    tol = Decimal(10) ** (-max(8, scale_digits - 6))
    with decimal.localcontext() as ctx:
        ctx.prec = scale_digits + 20
        for row in B_red:
            cand = [int(row[j].numerator) for j in range(n)]
            if not any(cand) or max(abs(c) for c in cand) > max_coeff:
                continue
            res_v = abs(sum((Decimal(cand[j]) * x_orig[j] for j in range(n)), Decimal(0)))
            if res_v < tol and (best_res is None or res_v < best_res):
                g = 0
                for c in cand:
                    g = math.gcd(g, abs(c))
                if g > 1:
                    cand = [c // g for c in cand]
                for c in cand:
                    if c != 0:
                        if c < 0:
                            cand = [-u for u in cand]
                        break
                best_rel = cand
                best_res = res_v
    return {
        "relation_found": best_rel is not None,
        "relation": best_rel,
        "residual_orig": float(best_res) if best_res is not None else None,
        "lll_iterations": lll_res["iterations"],
    }


def _pslq_preset_vector(preset: str, prec: int) -> tuple[list[Decimal], list[str], list[int] | None]:
    p = preset.lower()
    with decimal.localcontext() as ctx:
        ctx.prec = prec + 16
        if p == "machin":
            pi_v = _dec_pi_agm(prec + 12)
            x = [pi_v / Decimal(4), _dec_arctan_inv_int(5, prec + 12), _dec_arctan_inv_int(239, prec + 12)]
            return x, ["pi/4", "arctan(1/5)", "arctan(1/239)"], [1, -4, 1]
        if p == "golden_ratio":
            phi = (Decimal(1) + Decimal(5).sqrt()) / Decimal(2)
            x = [Decimal(1), phi, phi * phi]
            return x, ["1", "phi", "phi^2"], [1, 1, -1]
        if p == "cos_2pi_5":
            pi_v = _dec_pi_agm(prec + 12)
            c5 = _dec_cos(Decimal(2) * pi_v / Decimal(5), prec + 12)
            x = [Decimal(1), c5, c5 * c5]
            return x, ["1", "cos(2*pi/5)", "cos^2(2*pi/5)"], [1, -2, -4]
        if p == "zeta_2":
            z2 = _dec_zeta_int_euler_maclaurin(2, prec + 12)
            pi_v = _dec_pi_agm(prec + 12)
            x = [z2, pi_v * pi_v]
            return x, ["zeta(2)", "pi^2"], [6, -1]
        if p == "zeta_4":
            z4 = _dec_zeta_int_euler_maclaurin(4, prec + 12)
            pi_v = _dec_pi_agm(prec + 12)
            x = [z4, pi_v ** 4]
            return x, ["zeta(4)", "pi^4"], [90, -1]
        if p == "bbp_pi":
            pi_v = _dec_pi_agm(prec + 12)
            x = [
                pi_v,
                _dec_bbp_sum(1, prec + 12),
                _dec_bbp_sum(4, prec + 12),
                _dec_bbp_sum(5, prec + 12),
                _dec_bbp_sum(6, prec + 12),
            ]
            return x, ["pi", "S_1", "S_4", "S_5", "S_6"], [1, -4, 2, 1, 1]
        if p == "sqrt2_plus_sqrt3":
            a = Decimal(2).sqrt() + Decimal(3).sqrt()
            x = [Decimal(1), a, a * a, a ** 3, a ** 4]
            return x, ["1", "a", "a^2", "a^3", "a^4"], [1, 0, -10, 0, 1]
        if p == "independent_radicals":
            x = [Decimal(1), Decimal(2).sqrt(), Decimal(3).sqrt()]
            return x, ["1", "sqrt(2)", "sqrt(3)"], None
    raise ValueError(
        f"Unsupported PSLQ preset '{preset}'; expected one of: "
        "machin, golden_ratio, cos_2pi_5, zeta_2, zeta_4, bbp_pi, sqrt2_plus_sqrt3, independent_radicals"
    )


def solve_lattice_sphere_pslq_oracle(params: dict[str, Any]) -> dict[str, Any]:
    """Action 4: E_8/D_4/A_2 root lattices & Viazovska density, exact Fraction LLL, and high-prec PSLQ/LLL relations."""
    if "op" in params and params["op"] is not None:
        op = _as_str(params["op"], "op").lower()
    elif "basis" in params:
        op = "lll_reduce"
    elif "x" in params or "preset" in params:
        op = "pslq"
    else:
        op = "root_lattice"

    if op == "root_lattice":
        lat_name = _as_str(params.get("lattice", "E8"), "lattice")
        if lat_name.lower() == "compare":
            e8 = _analyze_root_lattice("E8")
            d4 = _analyze_root_lattice("D4")
            a2 = _analyze_root_lattice("A2")
            verified = (
                e8["viazovska_theorem_check"]["verified"]
                and d4["kissing_number"] == 24
                and d4["gram_determinant"] == 4
                and a2["kissing_number"] == 6
                and a2["gram_determinant"] == 3
            )
            return {
                "ok": True,
                "verified": bool(verified),
                "mode": "lattice_sphere_pslq_oracle",
                "op": "root_lattice",
                "comparison": {"E8": e8, "D4": d4, "A2": a2},
            }
        info = _analyze_root_lattice(lat_name)
        verified = (
            info["viazovska_theorem_check"]["verified"]
            if info["viazovska_theorem_check"] is not None
            else (info["kissing_number"] > 0 and info["sphere_packing_density"] > 0.0)
        )
        return {
            "ok": True,
            "verified": bool(verified),
            "mode": "lattice_sphere_pslq_oracle",
            "op": "root_lattice",
            **info,
        }

    if op == "lll_reduce":
        delta_f = _as_float(params.get("delta", 0.75), "delta", min_val=0.26, max_val=0.999)
        delta_frac = Fraction(delta_f).limit_denominator(10_000)
        if delta_frac <= Fraction(1, 4) or delta_frac >= Fraction(1):
            raise ValueError("LLL parameter delta must satisfy 1/4 < delta < 1")

        if "basis" in params and params["basis"] is not None:
            raw_b = params["basis"]
            if not isinstance(raw_b, (list, tuple)) or len(raw_b) == 0:
                raise ValueError("'basis' must be a non-empty 2D list of integer/rational/real vectors")
            m = len(raw_b)
            if m > MAX_LLL_DIM:
                raise ValueError(f"Basis row count {m} exceeds cap {MAX_LLL_DIM}")
            if not isinstance(raw_b[0], (list, tuple)) or len(raw_b[0]) == 0:
                raise ValueError("Basis rows must be non-empty lists")
            n = len(raw_b[0])
            if n > MAX_LLL_DIM or n < m:
                raise ValueError(f"Basis dimensions {m}x{n} must satisfy 1 <= m <= n <= {MAX_LLL_DIM}")
            basis_frac: list[list[Fraction]] = []
            for i, row in enumerate(raw_b):
                if not isinstance(row, (list, tuple)) or len(row) != n:
                    raise ValueError(f"Basis row {i} must have length {n}")
                frow: list[Fraction] = []
                for j, entry in enumerate(row):
                    if isinstance(entry, bool):
                        raise ValueError(f"Basis entry [{i}][{j}] cannot be boolean")
                    if isinstance(entry, int):
                        if abs(entry) > MAX_LLL_ENTRY_ABS:
                            raise ValueError(f"Basis entry [{i}][{j}] exceeds magnitude cap {MAX_LLL_ENTRY_ABS}")
                        frow.append(Fraction(entry))
                    elif isinstance(entry, float):
                        if not math.isfinite(entry) or abs(entry) > MAX_LLL_ENTRY_ABS:
                            raise ValueError(f"Basis entry [{i}][{j}] out of finite bounds")
                        frow.append(Fraction(entry).limit_denominator(1_000_000))
                    elif isinstance(entry, str):
                        if len(entry) > 64:
                            raise ValueError(f"Basis string entry [{i}][{j}] too long")
                        f_val = Fraction(entry.strip())
                        if abs(float(f_val)) > MAX_LLL_ENTRY_ABS:
                            raise ValueError(f"Basis entry [{i}][{j}] exceeds magnitude cap")
                        frow.append(f_val)
                    else:
                        raise ValueError(f"Unsupported basis entry type at [{i}][{j}]: {type(entry).__name__}")
                basis_frac.append(frow)
        else:
            # Classic badly skewed 4D integer lattice basis (textbook Cohen/LLL benchmark)
            basis_frac = [
                [Fraction(1), Fraction(1), Fraction(1), Fraction(1)],
                [Fraction(-1), Fraction(0), Fraction(2), Fraction(1)],
                [Fraction(3), Fraction(5), Fraction(6), Fraction(11)],
                [Fraction(11), Fraction(19), Fraction(24), Fraction(41)],
            ]

        res = _exact_lll_reduce(basis_frac, delta=delta_frac)
        verified = (
            res["size_reduced_exact"]
            and res["lovasz_condition_exact"]
            and res["ub_equals_reduced_exact"]
            and res["unimodular_transform_exact"]
            and res["gram_det_preserved_exact"]
            and res["hermite_bound_verified"]
        )
        return {
            "ok": True,
            "verified": bool(verified),
            "mode": "lattice_sphere_pslq_oracle",
            "op": "lll_reduce",
            "delta": float(delta_frac),
            "reduced_basis": [
                [int(x.numerator) if x.denominator == 1 else float(x) for x in row]
                for row in res["reduced_basis"]
            ],
            "unimodular_U": res["U"],
            "det_U": res["det_U"],
            "gram_determinant": (
                int(res["gram_det_exact"].numerator)
                if res["gram_det_exact"].denominator == 1
                else float(res["gram_det_exact"])
            ),
            "iterations": res["iterations"],
            "swaps": res["swaps"],
            "size_reduced_exact": res["size_reduced_exact"],
            "lovasz_condition_exact": res["lovasz_condition_exact"],
            "ub_equals_reduced_exact": res["ub_equals_reduced_exact"],
            "unimodular_transform_exact": res["unimodular_transform_exact"],
            "gram_det_preserved_exact": res["gram_det_preserved_exact"],
            "b0_norm": res["b0_norm"],
            "lll_hermite_bound": res["lll_hermite_bound"],
            "hermite_bound_verified": res["hermite_bound_verified"],
            "orthogonality_defect_before": res["orthogonality_defect_before"],
            "orthogonality_defect_after": res["orthogonality_defect_after"],
        }

    if op in ("pslq", "integer_relation"):
        prec = _as_int(params.get("precision_digits", DEFAULT_PSLQ_PREC), "precision_digits", min_val=MIN_PSLQ_PREC, max_val=MAX_PSLQ_PREC)
        max_iters = _as_int(params.get("max_iters", 600), "max_iters", min_val=10, max_val=MAX_PSLQ_ITERS)
        max_coeff = _as_int(params.get("max_coeff", 10_000), "max_coeff", min_val=2, max_val=1_000_000)

        expected_rel: list[int] | None = None
        labels: list[str]
        is_float_input = False

        if "x" in params and params["x"] is not None:
            raw_x = params["x"]
            if not isinstance(raw_x, (list, tuple)) or len(raw_x) < 2 or len(raw_x) > MAX_PSLQ_DIM:
                raise ValueError(f"'x' must be a list of 2..{MAX_PSLQ_DIM} real numbers or Decimal strings")
            x_dec: list[Decimal] = []
            for idx, entry in enumerate(raw_x):
                if isinstance(entry, bool):
                    raise ValueError(f"x[{idx}] cannot be boolean")
                if isinstance(entry, str):
                    s_clean = entry.strip()
                    if len(s_clean) > 128:
                        raise ValueError(f"Decimal string x[{idx}] exceeds max length 128")
                    d_val = Decimal(s_clean)
                    if not d_val.is_finite() or abs(d_val) > Decimal("1e50"):
                        raise ValueError(f"Decimal x[{idx}] out of finite bounds")
                    x_dec.append(d_val)
                elif isinstance(entry, (int, float)):
                    fv = _as_float(entry, f"x[{idx}]", min_val=-1e50, max_val=1e50)
                    x_dec.append(Decimal(repr(fv)))
                    if isinstance(entry, float):
                        is_float_input = True
                else:
                    raise ValueError(f"Unsupported type for x[{idx}]: {type(entry).__name__}")
            labels = [f"x_{i}" for i in range(len(x_dec))]
            preset_name = "custom"
        else:
            preset_name = _as_str(params.get("preset", "machin"), "preset").lower()
            x_dec, labels, expected_rel = _pslq_preset_vector(preset_name, prec)

        tol_digits = 10 if is_float_input else max(18, prec - 14)
        lll_scale_digits = 12 if is_float_input else min(36, prec - 14)

        pslq_res = _pslq_find_relation(x_dec, prec=prec, max_iters=max_iters, tol_digits=tol_digits, max_coeff=max_coeff)
        lll_res = _lll_find_relation(x_dec, scale_digits=lll_scale_digits, max_coeff=max_coeff)

        rel = pslq_res["relation"]
        lll_agrees = (rel == lll_res["relation"])
        if expected_rel is not None:
            # Canonicalize expected_rel for exact equality comparison
            exp_c = list(expected_rel)
            for v in exp_c:
                if v != 0:
                    if v < 0:
                        exp_c = [-u for u in exp_c]
                    break
            matches_expected = (rel == exp_c)
            verified = bool(pslq_res["relation_found"] and matches_expected and lll_agrees)
        else:
            if preset_name == "independent_radicals":
                verified = (not pslq_res["relation_found"]) and (pslq_res["exclusion_norm_lower_bound"] > 10.0)
            else:
                verified = bool(pslq_res["relation_found"] and (pslq_res["residual_orig"] is not None) and pslq_res["residual_orig"] < 10.0 ** (-tol_digits + 2))

        return {
            "ok": True,
            "verified": bool(verified),
            "mode": "lattice_sphere_pslq_oracle",
            "op": "pslq",
            "preset": preset_name,
            "labels": labels,
            "precision_digits": prec,
            "relation_found": pslq_res["relation_found"],
            "integer_relation": rel,
            "residual": pslq_res["residual_orig"],
            "pslq_iterations": pslq_res["iterations"],
            "exclusion_norm_lower_bound": pslq_res["exclusion_norm_lower_bound"],
            "lll_cross_check": {
                "relation_found": lll_res["relation_found"],
                "integer_relation": lll_res["relation"],
                "residual": lll_res["residual_orig"],
                "agrees_with_pslq": bool(lll_agrees),
            },
        }

    raise ValueError(
        f"Unsupported lattice_sphere_pslq_oracle op '{op}'; expected one of: "
        "root_lattice, lll_reduce, pslq"
    )


# ===========================================================================
# ACTION 5: `additive_combinatorics_gowers_oracle`
# ===========================================================================
def _is_prime_small(n: int) -> bool:
    if n < 2:
        return False
    if n in (2, 3):
        return True
    if n % 2 == 0:
        return False
    d = 3
    while d * d <= n:
        if n % d == 0:
            return False
        d += 2
    return True


def _build_addcomb_preset(preset: str, N: int, params: dict[str, Any]) -> tuple[np.ndarray, list[int] | None]:
    p = preset.lower()
    xs = np.arange(N, dtype=np.int64)
    if p == "quadratic_phase":
        # Classic Gowers U^2-small / U^3=1 counterexample: f(x) = exp(2*pi*i * x^2 / N)
        f = np.exp(2j * math.pi * ((xs * xs) % N) / float(N))
        return f, None
    if p == "linear_phase":
        freq = _as_int(params.get("freq", 1), "freq", min_val=0, max_val=N - 1)
        f = np.exp(2j * math.pi * ((freq * xs) % N) / float(N))
        return f, None
    if p == "paley":
        # Quadratic residues modulo N (pseudorandom subset!)
        qr = sorted({(x * x) % N for x in range(1, N)})
        f = np.zeros(N, dtype=np.complex128)
        for v in qr:
            f[v] = 1.0
        return f, qr
    if p == "sidon_singer":
        # Exact Singer / Mian-Chowla Sidon set inside Z/NZ
        if N == 13:
            subset = [0, 1, 3, 9]
        else:
            # Greedy Mian-Chowla Sidon construction guaranteed modular-Sidon in Z/NZ
            subset = []
            used_sums: set[int] = set()
            for cand in range(N):
                new_sums = [(cand + a) % N for a in subset] + [(2 * cand) % N]
                if len(set(new_sums)) == len(new_sums) and not (used_sums & set(new_sums)):
                    subset.append(cand)
                    used_sums.update(new_sums)
        f = np.zeros(N, dtype=np.complex128)
        for v in subset:
            f[v] = 1.0
        return f, subset
    if p == "salem_spencer":
        # Base-3 digits in {0, 1}: guaranteed NO non-trivial integer 3-AP!
        # Also modular-3-AP-free when max(subset) < N/2!
        subset = []
        limit = N // 2 if N >= 6 else N
        for x in range(limit):
            tmp = x
            ok = True
            while tmp > 0:
                if tmp % 3 == 2:
                    ok = False
                    break
                tmp //= 3
            if ok:
                subset.append(x)
        f = np.zeros(N, dtype=np.complex128)
        for v in subset:
            f[v] = 1.0
        return f, subset
    if p == "picket_fence":
        # Subgroup d*Z/NZ saturating Donoho-Stark: |supp(f)| * |supp(f_hat)| == N!
        step = _as_int(params.get("step", 0), "step", min_val=0, max_val=N)
        if step == 0:
            # Pick a nontrivial divisor of N if composite, else 1
            step = 1
            for d in range(2, math.isqrt(N) + 1):
                if N % d == 0:
                    step = d
                    break
        if N % step != 0:
            raise ValueError(f"picket_fence 'step'={step} must divide N={N}")
        subset = list(range(0, N, step))
        f = np.zeros(N, dtype=np.complex128)
        for v in subset:
            f[v] = 1.0
        return f, subset
    if p == "interval":
        k = _as_int(params.get("k", max(1, N // 3)), "k", min_val=1, max_val=N)
        subset = list(range(k))
        f = np.zeros(N, dtype=np.complex128)
        f[:k] = 1.0
        return f, subset
    raise ValueError(
        f"Unsupported additive_combinatorics_gowers_oracle preset '{preset}'; expected one of: "
        "quadratic_phase, linear_phase, paley, sidon_singer, salem_spencer, picket_fence, interval"
    )


def solve_additive_combinatorics_gowers_oracle(params: dict[str, Any]) -> dict[str, Any]:
    """Action 5: Exact Gowers U^2 & U^3 norms, 3-AP count vs p^3 N^2, Fourier bias, Sidon B_2 & Donoho-Stark."""
    compute_u3 = _as_bool(params.get("compute_u3", True), "compute_u3")
    max_N = MAX_GOWERS_N_U3 if compute_u3 else MAX_GOWERS_N_U2

    subset_list: list[int] | None = None
    if "values" in params and params["values"] is not None:
        raw_v = params["values"]
        if not isinstance(raw_v, (list, tuple)) or len(raw_v) < 2 or len(raw_v) > max_N:
            raise ValueError(f"'values' length must be in [2, {max_N}]")
        N = len(raw_v)
        f = np.array([_parse_complex_entry(x, f"values[{i}]", max_abs=1e6) for i, x in enumerate(raw_v)], dtype=np.complex128)
        preset_name = "custom_values"
        # Detect if 0/1 indicator function
        if np.all(np.abs(f.imag) < 1e-12) and np.all((np.abs(f.real) < 1e-12) | (np.abs(f.real - 1.0) < 1e-12)):
            subset_list = [i for i in range(N) if f[i].real > 0.5]
    elif "subset" in params and params["subset"] is not None:
        N = _as_int(params.get("N", 31), "N", min_val=2, max_val=max_N)
        raw_s = params["subset"]
        if not isinstance(raw_s, (list, tuple)):
            raise ValueError("'subset' must be a list of integer residues in Z/NZ")
        if len(raw_s) > N:
            raise ValueError(f"'subset' length {len(raw_s)} exceeds N={N}")
        s_set: set[int] = set()
        for idx, elem in enumerate(raw_s):
            iv = _as_int(elem, f"subset[{idx}]", min_val=-10_000, max_val=10_000)
            s_set.add(iv % N)
        subset_list = sorted(s_set)
        f = np.zeros(N, dtype=np.complex128)
        for v in subset_list:
            f[v] = 1.0
        preset_name = "custom_subset"
    else:
        preset_name = _as_str(params.get("preset", "paley"), "preset").lower()
        default_N = 13 if preset_name == "sidon_singer" else (24 if preset_name == "picket_fence" else 31)
        N = _as_int(params.get("N", default_N), "N", min_val=2, max_val=max_N)
        f, subset_list = _build_addcomb_preset(preset_name, N, params)

    # 1. Exact DFT in additive combinatorics expectation normalization: f_hat(r) = (1/N) sum_x f(x) e^{-2pi i r x / N}
    f_hat = np.fft.fft(f) / float(N)
    l2_spatial = float(np.mean(np.abs(f) ** 2))
    l2_fourier = float(np.sum(np.abs(f_hat) ** 2))
    parseval_err = abs(l2_spatial - l2_fourier)

    # 2. Gowers U^1 and U^2 norms via BOTH exact Fourier identity AND direct spatial autocorrelation!
    u1_norm = float(abs(np.mean(f)))
    u2_pow4_fourier = float(np.sum(np.abs(f_hat) ** 4))
    u2_fourier = u2_pow4_fourier ** 0.25

    # Direct spatial definition: ||f||_{U^2}^4 = E_{h1} |E_x f(x) conj(f(x + h1))|^2
    # (Vectorized over all h1 in 0..N-1 using rolled shifts — ZERO FFT used!)
    ac_sq_sum = 0.0
    for h1 in range(N):
        shifted = np.roll(f, -h1)
        ac = np.mean(f * np.conj(shifted))
        ac_sq_sum += float(abs(ac) ** 2)
    u2_pow4_spatial = ac_sq_sum / float(N)
    u2_spatial = u2_pow4_spatial ** 0.25
    u2_identity_err = abs(u2_pow4_spatial - u2_pow4_fourier)

    # 3. Gowers U^3 norm: ||f||_{U^3}^8 = E_{h3} ||Delta_{h3} f||_{U^2}^4
    u3_norm: float | None = None
    u3_pow8: float | None = None
    u3_spatial_err: float | None = None
    monotonicity_ok = (u1_norm <= u2_fourier + 1e-12)
    if compute_u3:
        u3_acc = 0.0
        for h3 in range(N):
            delta_f = f * np.conj(np.roll(f, -h3))
            df_hat = np.fft.fft(delta_f) / float(N)
            u3_acc += float(np.sum(np.abs(df_hat) ** 4))
        u3_pow8 = u3_acc / float(N)
        u3_norm = u3_pow8 ** 0.125
        monotonicity_ok = monotonicity_ok and (u2_fourier <= u3_norm + 1e-12)
        if N <= 24:
            # Independent direct spatial double-autocorrelation cross-check!
            u3_sp = 0.0
            for h3 in range(N):
                df = f * np.conj(np.roll(f, -h3))
                sub = 0.0
                for h1 in range(N):
                    sub += float(abs(np.mean(df * np.conj(np.roll(df, -h1)))) ** 2)
                u3_sp += sub / float(N)
            u3_sp /= float(N)
            u3_spatial_err = abs(u3_sp - u3_pow8)

    # 4. Fourier bias max_{r != 0} |f_hat(r)|
    non_zero_mags = np.abs(f_hat[1:])
    fourier_bias = float(np.max(non_zero_mags)) if len(non_zero_mags) > 0 else 0.0
    max_freq = int(np.argmax(non_zero_mags) + 1) if len(non_zero_mags) > 0 else 0

    # 5. Exact 3-AP count & exact Fourier 3-AP identity: E_{x,d} f(x) f(x+d) f(x+2d) == sum_r f_hat(r)^2 f_hat(-2r mod N)
    # Direct spatial trilinear expectation:
    ap3_spatial_sum = complex(0.0, 0.0)
    for d_step in range(N):
        f_d = np.roll(f, -d_step)
        f_2d = np.roll(f, -(2 * d_step % N))
        ap3_spatial_sum += complex(np.sum(f * f_d * f_2d))
    ap3_density_spatial = ap3_spatial_sum / float(N * N)

    idx_r = np.arange(N, dtype=np.int64)
    neg_2r = (-2 * idx_r) % N
    ap3_density_fourier = complex(np.sum((f_hat ** 2) * f_hat[neg_2r]))
    ap3_fourier_err = abs(ap3_density_spatial - ap3_density_fourier)

    subset_report: dict[str, Any] | None = None
    sidon_energy_ok = True
    if subset_list is not None:
        sz = len(subset_list)
        density_p = sz / float(N)
        ap3_cyclic_total = int(round(ap3_spatial_sum.real))
        ap3_cyclic_nontrivial = ap3_cyclic_total - sz  # subtracting d = 0 triples (x, x, x)
        random_expected_3ap = (density_p ** 3) * float(N * N)

        # Non-wrapping integer 3-AP count: triples (a < b < c) in subset_list with a + c == 2*b
        s_lookup = set(subset_list)
        int_3ap_nontrivial = 0
        for i in range(sz):
            ai = subset_list[i]
            for j in range(i + 1, sz):
                bj = subset_list[j]
                ck = 2 * bj - ai
                if ck in s_lookup:
                    int_3ap_nontrivial += 1

        # Exact Sidon (B_2) verification (modular in Z/NZ AND integer in Z) & exact additive energy E(A)
        mod_sum_counts: dict[int, int] = {}
        int_sum_counts: dict[int, int] = {}
        for i in range(sz):
            ai = subset_list[i]
            for j in range(i, sz):
                aj = subset_list[j]
                ms = (ai + aj) % N
                isum = ai + aj
                mod_sum_counts[ms] = mod_sum_counts.get(ms, 0) + 1
                int_sum_counts[isum] = int_sum_counts.get(isum, 0) + 1

        mod_collisions = sum(cnt - 1 for cnt in mod_sum_counts.values() if cnt > 1)
        int_collisions = sum(cnt - 1 for cnt in int_sum_counts.values() if cnt > 1)
        is_sidon_mod = (mod_collisions == 0)
        is_sidon_int = (int_collisions == 0)

        # Ordered sum representation counts r_{A+A}(s) = |{(a, b) in A^2 : a + b == s mod N}|
        # Additive energy E(A) = sum_s r_{A+A}(s)^2 == N^3 * ||1_A||_{U^2}^4!
        ordered_mod_counts: dict[int, int] = {}
        for a in subset_list:
            for b in subset_list:
                ms = (a + b) % N
                ordered_mod_counts[ms] = ordered_mod_counts.get(ms, 0) + 1
        additive_energy = sum(c * c for c in ordered_mod_counts.values())
        energy_from_u2 = (N ** 3) * u2_pow4_fourier
        energy_u2_err = abs(float(additive_energy) - energy_from_u2)
        sidon_energy_identity = (additive_energy == 2 * sz * sz - sz) if is_sidon_mod else (additive_energy > 2 * sz * sz - sz)
        sidon_energy_ok = (energy_u2_err < 1e-8 * max(1.0, float(additive_energy))) and sidon_energy_identity

        subset_report = {
            "subset_size": sz,
            "density_p": density_p,
            "cyclic_3ap_total": ap3_cyclic_total,
            "cyclic_3ap_nontrivial": ap3_cyclic_nontrivial,
            "integer_3ap_nontrivial_increasing": int_3ap_nontrivial,
            "random_expected_3ap_p3_N2": random_expected_3ap,
            "cyclic_3ap_over_random_ratio": (ap3_cyclic_total / random_expected_3ap) if random_expected_3ap > 0 else None,
            "is_sidon_B2_modular": bool(is_sidon_mod),
            "is_sidon_B2_integer": bool(is_sidon_int),
            "sidon_modular_sum_collisions": int(mod_collisions),
            "sidon_integer_sum_collisions": int(int_collisions),
            "additive_energy_E_A": int(additive_energy),
            "additive_energy_from_U2": float(energy_from_u2),
            "energy_U2_identity_err": float(energy_u2_err),
            "sidon_energy_2A2_minus_A_verified": bool(sidon_energy_identity),
        }

    # 6. Donoho-Stark discrete uncertainty principle: |supp(f)| * |supp(f_hat)| >= N
    #    Plus Tao's prime-N Chebotarev uncertainty principle: |supp(f)| + |supp(f_hat)| >= N + 1
    max_f = float(np.max(np.abs(f)))
    max_fh = float(np.max(np.abs(f_hat)))
    is_nonzero = max_f > 1e-14
    supp_f = int(np.sum(np.abs(f) > 1e-11 * max(1.0, max_f))) if is_nonzero else 0
    supp_fh = int(np.sum(np.abs(f_hat) > 1e-11 * max(1.0, max_fh))) if is_nonzero else 0
    ds_product = supp_f * supp_fh
    donoho_stark_ok = (ds_product >= N) if is_nonzero else True
    n_is_prime = _is_prime_small(N)
    tao_sum = supp_f + supp_fh
    tao_ok = (tao_sum >= N + 1) if (is_nonzero and n_is_prime) else None

    verified = (
        parseval_err < 1e-12 * max(1.0, l2_spatial)
        and u2_identity_err < 1e-11 * max(1.0, u2_pow4_fourier)
        and (u3_spatial_err is None or u3_spatial_err < 1e-11 * max(1.0, u3_pow8 or 1.0))
        and monotonicity_ok
        and ap3_fourier_err < 1e-11 * max(1.0, abs(ap3_density_fourier))
        and sidon_energy_ok
        and donoho_stark_ok
        and (tao_ok is None or tao_ok)
    )
    return {
        "ok": True,
        "verified": bool(verified),
        "mode": "additive_combinatorics_gowers_oracle",
        "N": N,
        "N_is_prime": bool(n_is_prime),
        "preset": preset_name,
        "parseval_error": float(parseval_err),
        "gowers_norms": {
            "U1": u1_norm,
            "U2_fourier": u2_fourier,
            "U2_spatial": u2_spatial,
            "U2_pow4_fourier": u2_pow4_fourier,
            "U2_pow4_spatial": u2_pow4_spatial,
            "U2_fourier_identity_error": float(u2_identity_err),
            "U3": u3_norm,
            "U3_pow8": u3_pow8,
            "U3_spatial_crosscheck_error": u3_spatial_err,
            "monotonicity_U1_le_U2_le_U3": bool(monotonicity_ok),
        },
        "fourier_bias": {
            "max_nonzero_freq_mag": fourier_bias,
            "dominant_nonzero_freq": max_freq,
        },
        "ap3_fourier_identity": {
            "density_spatial": _complex_dict(ap3_density_spatial),
            "density_fourier": _complex_dict(ap3_density_fourier),
            "identity_error": float(ap3_fourier_err),
        },
        "subset_analysis": subset_report,
        "uncertainty_principle": {
            "nonzero_signal": bool(is_nonzero),
            "supp_f": supp_f,
            "supp_f_hat": supp_fh,
            "product": ds_product,
            "lower_bound_N": N,
            "donoho_stark_verified": bool(donoho_stark_ok),
            "saturates_donoho_stark": bool(is_nonzero and ds_product == N),
            "tao_prime_sum": tao_sum if n_is_prime else None,
            "tao_prime_bound_N_plus_1": (N + 1) if n_is_prime else None,
            "tao_prime_uncertainty_verified": tao_ok,
        },
    }


# ===========================================================================
# ACTION 6: `info_geom_holography_oracle`
# ===========================================================================
def _kl_div(p: np.ndarray, q: np.ndarray) -> float:
    val = 0.0
    for pi, qi in zip(p, q):
        if pi > 0.0:
            if qi <= 0.0:
                raise ValueError("KL divergence D(p||q) is infinite when q_i == 0 and p_i > 0")
            val += float(pi) * math.log(float(pi) / float(qi))
    return max(0.0, val) if abs(val) < 1e-14 else val


def _solve_info_fisher_rao(params: dict[str, Any]) -> dict[str, Any]:
    family = _as_str(params.get("family", "categorical"), "family").lower()

    if family == "categorical":
        p = _as_prob_vector(params.get("p", [0.25, 0.35, 0.25, 0.15]), "p", min_len=2, max_len=MAX_INFO_DIM, strictly_positive=True)
        n = len(p)
        q_raw = params.get("q")
        q = _as_prob_vector(q_raw, "q", min_len=n, max_len=n, strictly_positive=True) if q_raw is not None else np.full(n, 1.0 / n, dtype=np.float64)

        # Simplex coordinates theta_i = p_i (i=0..n-2), p_{n-1} = 1 - sum theta_i
        # Exact Fisher-Rao metric g_ij = delta_ij / p_i + 1 / p_{n-1}
        m = n - 1
        p_sub = p[:m]
        p_last = float(p[m])
        g = np.diag(1.0 / p_sub) + (1.0 / p_last) * np.ones((m, m), dtype=np.float64)
        # Exact analytical inverse: g^{ij} = p_i delta_ij - p_i p_j
        g_inv_exact = np.diag(p_sub) - np.outer(p_sub, p_sub)
        inv_err = float(np.max(np.abs(g @ g_inv_exact - np.eye(m))))

        eigs = np.linalg.eigvalsh(0.5 * (g + g.T))
        is_pd = bool(np.all(eigs > 0.0))
        det_num = float(np.linalg.det(g))
        det_exact = 1.0 / float(np.prod(p))
        det_rel_err = abs(det_num - det_exact) / max(1.0, abs(det_exact))

        # Exact spherical geodesic distance d_FR(p, q) = 2 * arccos(sum sqrt(p_k q_k))
        bc = min(1.0, max(-1.0, float(np.sum(np.sqrt(p * q)))))
        d_fr = 2.0 * math.acos(bc)
        # Verify quadratic local limit: for infinitesimal dp, d_FR^2 ~ dp^T g dp
        eps_s = 1e-5
        dp_vec = (q - p) * eps_s
        p_pert = p + dp_vec
        bc_pert = min(1.0, max(-1.0, float(np.sum(np.sqrt(p * p_pert)))))
        d_fr_pert = 2.0 * math.acos(bc_pert)
        quad_form = float(dp_vec[:m] @ g @ dp_vec[:m])
        local_metric_err = abs((d_fr_pert ** 2) - quad_form) / max(1e-16, quad_form) if quad_form > 1e-18 else 0.0

        verified = is_pd and inv_err < 1e-12 and det_rel_err < 1e-11 and local_metric_err < 1e-4
        return {
            "ok": True,
            "verified": bool(verified),
            "mode": "info_geom_holography_oracle",
            "op": "fisher_rao",
            "family": "categorical",
            "simplex_dim": m,
            "p": p.tolist(),
            "q": q.tolist(),
            "fisher_metric_g": g.tolist(),
            "fisher_metric_inverse": g_inv_exact.tolist(),
            "g_times_ginv_err": inv_err,
            "eigenvalues": eigs.tolist(),
            "positive_definite": is_pd,
            "det_g_numeric": det_num,
            "det_g_exact_inv_prod_p": det_exact,
            "det_rel_err": float(det_rel_err),
            "bhattacharyya_coeff": bc,
            "fisher_rao_geodesic_distance": d_fr,
            "local_geodesic_vs_metric_rel_err": float(local_metric_err),
        }

    if family == "gaussian":
        mu = _as_float(params.get("mu", 1.5), "mu", min_val=-1e3, max_val=1e3)
        sigma = _as_float(params.get("sigma", 0.8), "sigma", min_val=1e-3, max_val=1e3, strictly_positive=True)
        # Natural parameters theta = (mu / sigma^2, -1 / (2 sigma^2))
        th1 = mu / (sigma * sigma)
        th2 = -0.5 / (sigma * sigma)

        def _psi(t1: float, t2: float) -> float:
            return -(t1 * t1) / (4.0 * t2) - 0.5 * math.log(-2.0 * t2)

        # Analytic Hessian of log-partition psi(theta): Cov(X, X^2)
        s2 = sigma * sigma
        g_nat_analytic = np.array([
            [s2, 2.0 * mu * s2],
            [2.0 * mu * s2, 2.0 * s2 * s2 + 4.0 * mu * mu * s2],
        ], dtype=np.float64)

        # Central finite-difference Hessian of psi(theta)
        h_fd = 1e-5 * max(1.0, abs(th1), abs(th2))
        d2_11 = (_psi(th1 + h_fd, th2) - 2.0 * _psi(th1, th2) + _psi(th1 - h_fd, th2)) / (h_fd ** 2)
        d2_22 = (_psi(th1, th2 + h_fd) - 2.0 * _psi(th1, th2) + _psi(th1, th2 - h_fd)) / (h_fd ** 2)
        d2_12 = (
            _psi(th1 + h_fd, th2 + h_fd) - _psi(th1 + h_fd, th2 - h_fd)
            - _psi(th1 - h_fd, th2 + h_fd) + _psi(th1 - h_fd, th2 - h_fd)
        ) / (4.0 * h_fd * h_fd)
        g_nat_fd = np.array([[d2_11, d2_12], [d2_12, d2_22]], dtype=np.float64)
        hess_err = float(np.max(np.abs(g_nat_analytic - g_nat_fd))) / max(1.0, float(np.max(np.abs(g_nat_analytic))))

        # Standard (mu, sigma) Fisher metric: diag(1/sigma^2, 2/sigma^2) -> hyperbolic curvature K = -1/2!
        g_mu_sigma = np.array([[1.0 / s2, 0.0], [0.0, 2.0 / s2]], dtype=np.float64)
        # Verify Jacobian pullback J^T g_nat J == g_mu_sigma where J = d(th1, th2)/d(mu, sigma)
        J = np.array([
            [1.0 / s2, -2.0 * mu / (s2 * sigma)],
            [0.0, 1.0 / (s2 * sigma)],
        ], dtype=np.float64)
        pullback_err = float(np.max(np.abs(J.T @ g_nat_analytic @ J - g_mu_sigma)))

        verified = hess_err < 1e-6 and pullback_err < 1e-11 and bool(np.all(np.linalg.eigvalsh(g_nat_analytic) > 0.0))
        return {
            "ok": True,
            "verified": bool(verified),
            "mode": "info_geom_holography_oracle",
            "op": "fisher_rao",
            "family": "gaussian",
            "mu": mu,
            "sigma": sigma,
            "natural_params_theta": [th1, th2],
            "expectation_params_eta": [mu, mu * mu + s2],
            "fisher_metric_mu_sigma": g_mu_sigma.tolist(),
            "fisher_metric_natural_analytic": g_nat_analytic.tolist(),
            "fisher_metric_natural_fd_hessian": g_nat_fd.tolist(),
            "hessian_fd_rel_err": hess_err,
            "jacobian_pullback_err": pullback_err,
            "hyperbolic_gaussian_curvature_K": -0.5,
        }

    if family == "discrete_exp":
        # Discrete exponential family p_x(theta) = h_x exp(theta . T[:, x] - psi(theta))
        if "T_matrix" in params and params["T_matrix"] is not None:
            T_mat = _as_complex_matrix(params["T_matrix"], "T_matrix", max_dim=MAX_INFO_DIM, square=False).real
        else:
            # Default 2-parameter discrete exponential family on {0, 1, 2, 3, 4}: T(x) = [x, x^2]
            xs = np.arange(5, dtype=np.float64)
            T_mat = np.vstack([xs, xs * xs])
        k_dim, n_states = T_mat.shape
        theta = _as_real_vector(params.get("theta", [0.3] + [-0.1] * (k_dim - 1)), "theta", min_len=k_dim, max_len=k_dim, max_abs=20.0)
        h_raw = params.get("h")
        h_vec = _as_real_vector(h_raw, "h", min_len=n_states, max_len=n_states, max_abs=1e6) if h_raw is not None else np.ones(n_states, dtype=np.float64)
        if np.any(h_vec <= 0.0):
            raise ValueError("Base measure h must be strictly positive")

        def _psi_disc(th: np.ndarray) -> float:
            logits = th @ T_mat + np.log(h_vec)
            mx = float(np.max(logits))
            return mx + math.log(float(np.sum(np.exp(logits - mx))))

        logits = theta @ T_mat + np.log(h_vec)
        logits -= np.max(logits)
        w = np.exp(logits)
        p = w / np.sum(w)
        eta = T_mat @ p
        centered = T_mat - eta[:, None]
        g_cov = (centered * p[None, :]) @ centered.T

        # Central finite-difference Hessian of psi(theta)
        eps_fd = 1e-5
        g_fd = np.zeros((k_dim, k_dim), dtype=np.float64)
        psi0 = _psi_disc(theta)
        for i in range(k_dim):
            ei = np.zeros(k_dim)
            ei[i] = eps_fd
            g_fd[i, i] = (_psi_disc(theta + ei) - 2.0 * psi0 + _psi_disc(theta - ei)) / (eps_fd ** 2)
            for j in range(i + 1, k_dim):
                ej = np.zeros(k_dim)
                ej[j] = eps_fd
                val = (
                    _psi_disc(theta + ei + ej) - _psi_disc(theta + ei - ej)
                    - _psi_disc(theta - ei + ej) + _psi_disc(theta - ei - ej)
                ) / (4.0 * eps_fd * eps_fd)
                g_fd[i, j] = g_fd[j, i] = val

        hess_err = float(np.max(np.abs(g_cov - g_fd))) / max(1.0, float(np.max(np.abs(g_cov))))
        eigs = np.linalg.eigvalsh(0.5 * (g_cov + g_cov.T))
        verified = hess_err < 1e-6 and bool(np.all(eigs >= -1e-12))
        return {
            "ok": True,
            "verified": bool(verified),
            "mode": "info_geom_holography_oracle",
            "op": "fisher_rao",
            "family": "discrete_exp",
            "theta": theta.tolist(),
            "expectation_eta": eta.tolist(),
            "p_theta": p.tolist(),
            "log_partition_psi": _psi_disc(theta),
            "fisher_metric_cov": g_cov.tolist(),
            "fisher_metric_fd_hessian": g_fd.tolist(),
            "hessian_fd_rel_err": hess_err,
            "eigenvalues": eigs.tolist(),
        }

    raise ValueError(f"Unsupported fisher_rao family '{family}'; expected one of: categorical, gaussian, discrete_exp")


def _solve_info_amari_pythagorean(params: dict[str, Any]) -> dict[str, Any]:
    projection = _as_str(
        params.get("projection", "direct" if ("p" in params and "q" in params and "r" in params) else "product_projection"),
        "projection",
    ).lower()

    if projection == "product_projection":
        # Exact m-projection of joint p(x, y) onto e-flat independence manifold -> q(x,y) = p_X(x) p_Y(y)
        if "joint_p" in params and params["joint_p"] is not None:
            jp = _as_complex_matrix(params["joint_p"], "joint_p", max_dim=16, square=False).real
            if np.any(jp <= 0.0):
                raise ValueError("'joint_p' must have strictly positive probabilities")
            s_tot = float(np.sum(jp))
            if abs(s_tot - 1.0) > 1e-6:
                raise ValueError(f"'joint_p' must sum to 1, got {s_tot}")
            jp = jp / s_tot
        else:
            jp = np.array([[0.35, 0.10], [0.15, 0.40]], dtype=np.float64)

        nx, ny = jp.shape
        px = np.sum(jp, axis=1)
        py = np.sum(jp, axis=0)
        q_mat = np.outer(px, py)

        rx = _as_prob_vector(params["r_x"], "r_x", min_len=nx, max_len=nx) if "r_x" in params and params["r_x"] is not None else np.linspace(1.0, float(nx), nx) / float(nx * (nx + 1) / 2.0)
        ry = _as_prob_vector(params["r_y"], "r_y", min_len=ny, max_len=ny) if "r_y" in params and params["r_y"] is not None else np.linspace(float(ny), 1.0, ny) / float(ny * (ny + 1) / 2.0)
        r_mat = np.outer(rx, ry)

        p_flat = jp.ravel()
        q_flat = q_mat.ravel()
        r_flat = r_mat.ravel()

        d_pr = _kl_div(p_flat, r_flat)
        d_pq = _kl_div(p_flat, q_flat)
        d_qr = _kl_div(q_flat, r_flat)
        cross_term = float(np.sum((p_flat - q_flat) * (np.log(q_flat) - np.log(r_flat))))
        pythag_err = abs(d_pr - (d_pq + d_qr))
        # Mutual information identity: D(p || p_X x p_Y) == I(X; Y) and D(p_X x p_Y || r_X x r_Y) == D(p_X||r_X) + D(p_Y||r_Y)
        d_qr_split = _kl_div(px, rx) + _kl_div(py, ry)
        split_err = abs(d_qr - d_qr_split)
        verified = pythag_err < 1e-12 and abs(cross_term) < 1e-12 and split_err < 1e-12
        return {
            "ok": True,
            "verified": bool(verified),
            "mode": "info_geom_holography_oracle",
            "op": "amari_pythagorean",
            "projection": "product_projection",
            "D_p_r": d_pr,
            "D_p_q_mutual_info": d_pq,
            "D_q_r": d_qr,
            "amari_cross_inner_product": cross_term,
            "pythagorean_residual": pythag_err,
            "marginal_split_residual": split_err,
            "e_m_orthogonal_verified": bool(abs(cross_term) < 1e-12),
            "amari_pythagorean_verified": bool(verified),
        }

    if projection == "moment_e_projection":
        # Compute exact e-projection q* = argmin_{C q = b} D_KL(q || r) onto m-flat linear moment manifold!
        p = _as_prob_vector(params.get("p", [0.1, 0.2, 0.4, 0.3]), "p", min_len=2, max_len=MAX_INFO_DIM)
        n = len(p)
        r = _as_prob_vector(params.get("r", [0.25] * n), "r", min_len=n, max_len=n)
        if "C" in params and params["C"] is not None:
            C = _as_complex_matrix(params["C"], "C", max_dim=MAX_INFO_DIM, square=False).real
            if C.shape[1] != n:
                raise ValueError(f"Constraint matrix C must have {n} columns, got {C.shape[1]}")
        else:
            # Mean constraint E[X] = sum_i i * p_i
            C = np.arange(n, dtype=np.float64)[None, :]
        b = C @ p  # guarantees p lies in the m-flat slice {x : C x = b}!
        k_c = C.shape[0]

        # Dual optimization: maximize g(lam) = lam . b - ln sum_i r_i exp((C^T lam)_i) via damped Newton
        lam = np.zeros(k_c, dtype=np.float64)
        converged = False
        for _ in range(MAX_MAXENT_ITERS):
            logits = np.log(r) + (C.T @ lam)
            logits -= float(np.max(logits))
            w = np.exp(logits)
            q_cur = w / float(np.sum(w))
            grad = b - C @ q_cur
            if float(np.linalg.norm(grad, ord=np.inf)) < 1e-13:
                converged = True
                break
            centered = C - (C @ q_cur)[:, None]
            H = (centered * q_cur[None, :]) @ centered.T + 1e-14 * np.eye(k_c)
            step = np.linalg.solve(H, grad)
            # Backtracking line search on dual objective
            def _dual_obj(l_v: np.ndarray) -> float:
                lg = np.log(r) + (C.T @ l_v)
                mx = float(np.max(lg))
                return float(np.dot(l_v, b)) - (mx + math.log(float(np.sum(np.exp(lg - mx)))))

            base_obj = _dual_obj(lam)
            alpha_ls = 1.0
            while alpha_ls > 1e-8:
                if _dual_obj(lam + alpha_ls * step) >= base_obj - 1e-14:
                    break
                alpha_ls *= 0.5
            lam = lam + alpha_ls * step

        logits = np.log(r) + (C.T @ lam)
        logits -= float(np.max(logits))
        w = np.exp(logits)
        q_star = w / float(np.sum(w))

        constraint_err = float(np.linalg.norm(C @ q_star - b, ord=np.inf))
        d_pr = _kl_div(p, r)
        d_pq = _kl_div(p, q_star)
        d_qr = _kl_div(q_star, r)
        cross_term = float(np.sum((p - q_star) * (np.log(q_star) - np.log(r))))
        pythag_err = abs(d_pr - (d_pq + d_qr))
        verified = converged and constraint_err < 1e-11 and pythag_err < 1e-11 and abs(cross_term) < 1e-11
        return {
            "ok": True,
            "verified": bool(verified),
            "mode": "info_geom_holography_oracle",
            "op": "amari_pythagorean",
            "projection": "moment_e_projection",
            "q_star": q_star.tolist(),
            "dual_multipliers": lam.tolist(),
            "constraint_residual": constraint_err,
            "D_p_r": d_pr,
            "D_p_q_star": d_pq,
            "D_q_star_r": d_qr,
            "amari_cross_inner_product": cross_term,
            "pythagorean_residual": pythag_err,
            "amari_pythagorean_verified": bool(verified),
        }

    if projection in ("direct", "bregman"):
        bregman = _as_str(params.get("bregman", "kl"), "bregman").lower()
        if bregman == "kl":
            p = _as_prob_vector(params.get("p", [0.4, 0.1, 0.1, 0.4]), "p")
            q = _as_prob_vector(params.get("q", [0.25, 0.25, 0.25, 0.25]), "q", min_len=len(p), max_len=len(p))
            r = _as_prob_vector(params.get("r", [0.1, 0.4, 0.1, 0.4]), "r", min_len=len(p), max_len=len(p))
            d_pr = _kl_div(p, r)
            d_pq = _kl_div(p, q)
            d_qr = _kl_div(q, r)
            cross = float(np.sum((p - q) * (np.log(q) - np.log(r))))
            # Generalized Bregman law of cosines: D(p||r) == D(p||q) + D(q||r) + <p - q, ln q - ln r>
            law_cos_err = abs(d_pr - (d_pq + d_qr + cross))
            is_orth = abs(cross) < 1e-11
            return {
                "ok": True,
                "verified": bool(law_cos_err < 1e-12),
                "mode": "info_geom_holography_oracle",
                "op": "amari_pythagorean",
                "projection": projection,
                "bregman": "kl",
                "D_p_r": d_pr,
                "D_p_q": d_pq,
                "D_q_r": d_qr,
                "amari_cross_inner_product": cross,
                "generalized_law_of_cosines_err": law_cos_err,
                "e_m_orthogonal": bool(is_orth),
                "pythagorean_residual": abs(d_pr - (d_pq + d_qr)),
            }
        if bregman == "quadratic":
            p_v = _as_real_vector(params.get("p", [1.0, 2.0, 0.0]), "p", max_len=MAX_INFO_DIM)
            q_v = _as_real_vector(params.get("q", [1.0, 0.0, 0.0]), "q", min_len=len(p_v), max_len=len(p_v))
            r_v = _as_real_vector(params.get("r", [0.0, 0.0, 0.0]), "r", min_len=len(p_v), max_len=len(p_v))
            # F(x) = (1/2) ||x||^2 => B_F(x||y) = (1/2) ||x - y||^2, grad F(x) = x
            d_pr = 0.5 * float(np.sum((p_v - r_v) ** 2))
            d_pq = 0.5 * float(np.sum((p_v - q_v) ** 2))
            d_qr = 0.5 * float(np.sum((q_v - r_v) ** 2))
            cross = float(np.dot(p_v - q_v, q_v - r_v))
            law_cos_err = abs(d_pr - (d_pq + d_qr + cross))
            return {
                "ok": True,
                "verified": bool(law_cos_err < 1e-12),
                "mode": "info_geom_holography_oracle",
                "op": "amari_pythagorean",
                "projection": projection,
                "bregman": "quadratic",
                "D_p_r": d_pr,
                "D_p_q": d_pq,
                "D_q_r": d_qr,
                "amari_cross_inner_product": cross,
                "generalized_law_of_cosines_err": law_cos_err,
                "e_m_orthogonal": bool(abs(cross) < 1e-11),
                "pythagorean_residual": abs(d_pr - (d_pq + d_qr)),
            }
        raise ValueError(f"Unsupported bregman generator '{bregman}'; expected kl or quadratic")

    raise ValueError(
        f"Unsupported amari_pythagorean projection '{projection}'; expected one of: "
        "product_projection, moment_e_projection, direct, bregman"
    )


def _validate_density_matrix(mat: np.ndarray, name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    herm_err = float(np.max(np.abs(mat - mat.conj().T)))
    if herm_err > 1e-8:
        raise ValueError(f"Density matrix '{name}' is not Hermitian (max|M - M^dag|={herm_err:.2e})")
    M = 0.5 * (mat + mat.conj().T)
    tr = complex(np.trace(M))
    if abs(tr - 1.0) > 1e-6:
        raise ValueError(f"Density matrix '{name}' must have trace 1, got {tr}")
    evals, evecs = np.linalg.eigh(M)
    if float(np.min(evals)) < -1e-7:
        raise ValueError(f"Density matrix '{name}' is not positive semidefinite (min eig={float(np.min(evals)):.2e})")
    evals_clamped = np.maximum(evals, 0.0)
    evals_clamped /= float(np.sum(evals_clamped))
    M_clean = (evecs * evals_clamped[None, :]) @ evecs.conj().T
    return M_clean, evals_clamped, evecs


def _solve_info_quantum_bures(params: dict[str, Any]) -> dict[str, Any]:
    pure_psi: np.ndarray | None = None
    pure_phi: np.ndarray | None = None
    analytic_fidelity: float | None = None
    preset_name = "custom"

    if "psi" in params and "phi" in params and params["psi"] is not None and params["phi"] is not None:
        raw_psi = params["psi"]
        raw_phi = params["phi"]
        if not isinstance(raw_psi, (list, tuple)) or not isinstance(raw_phi, (list, tuple)):
            raise ValueError("'psi' and 'phi' must be complex statevectors")
        if len(raw_psi) < 2 or len(raw_psi) > MAX_QUANTUM_DIM or len(raw_psi) != len(raw_phi):
            raise ValueError(f"'psi' and 'phi' must share dimension in [2, {MAX_QUANTUM_DIM}]")
        psi = np.array([_parse_complex_entry(x, f"psi[{i}]") for i, x in enumerate(raw_psi)], dtype=np.complex128)
        phi = np.array([_parse_complex_entry(x, f"phi[{i}]") for i, x in enumerate(raw_phi)], dtype=np.complex128)
        n1, n2 = float(np.linalg.norm(psi)), float(np.linalg.norm(phi))
        if n1 < 1e-12 or n2 < 1e-12:
            raise ValueError("Pure statevectors must be nonzero")
        pure_psi = psi / n1
        pure_phi = phi / n2
        rho_raw = np.outer(pure_psi, pure_psi.conj())
        sig_raw = np.outer(pure_phi, pure_phi.conj())
        preset_name = "custom_pure"
    elif "rho" in params and "sigma_state" in params and params["rho"] is not None and params["sigma_state"] is not None:
        rho_raw = _as_complex_matrix(params["rho"], "rho", max_dim=MAX_QUANTUM_DIM, square=True)
        sig_raw = _as_complex_matrix(params["sigma_state"], "sigma_state", max_dim=MAX_QUANTUM_DIM, square=True)
        if rho_raw.shape != sig_raw.shape:
            raise ValueError("Density matrices 'rho' and 'sigma_state' must have identical dimensions")
    else:
        preset_name = _as_str(params.get("preset", "bell_werner"), "preset").lower()
        bell_phi_plus = np.array([1.0, 0.0, 0.0, 1.0], dtype=np.complex128) / math.sqrt(2.0)
        if preset_name == "bell_werner":
            mix_p = _as_float(params.get("mix_p", 0.7), "mix_p", min_val=0.0, max_val=1.0)
            pure_psi = bell_phi_plus
            rho_raw = np.outer(bell_phi_plus, bell_phi_plus.conj())
            sig_raw = mix_p * rho_raw + (1.0 - mix_p) * 0.25 * np.eye(4, dtype=np.complex128)
            analytic_fidelity = mix_p + 0.25 * (1.0 - mix_p)
        elif preset_name == "bell_orthogonal":
            bell_psi_minus = np.array([0.0, 1.0, -1.0, 0.0], dtype=np.complex128) / math.sqrt(2.0)
            pure_psi = bell_phi_plus
            pure_phi = bell_psi_minus
            rho_raw = np.outer(pure_psi, pure_psi.conj())
            sig_raw = np.outer(pure_phi, pure_phi.conj())
            analytic_fidelity = 0.0
        elif preset_name == "pure_2qubit":
            pure_psi = bell_phi_plus
            pure_phi = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.complex128)  # |00>
            rho_raw = np.outer(pure_psi, pure_psi.conj())
            sig_raw = np.outer(pure_phi, pure_phi.conj())
            analytic_fidelity = 0.5
        else:
            raise ValueError(
                f"Unsupported quantum_bures preset '{preset_name}'; expected one of: "
                "bell_werner, bell_orthogonal, pure_2qubit"
            )

    d = rho_raw.shape[0]
    rho, e_rho, u_rho = _validate_density_matrix(rho_raw, "rho")
    sig, e_sig, u_sig = _validate_density_matrix(sig_raw, "sigma_state")

    # Exact Uhlmann root fidelity via SVD nuclear norm:
    # sqrt(F(rho, sig)) = tr sqrt(sqrt(rho) sig sqrt(rho)) == ||sqrt(rho) sqrt(sig)||_1 = sum sigma_k(sqrt(rho) sqrt(sig))
    # Avoids O(sqrt(eps_mach)) roundoff blowup on zero eigenvalues of rank-deficient states!
    sqrt_rho = (u_rho * np.sqrt(e_rho)[None, :]) @ u_rho.conj().T
    sqrt_sig = (u_sig * np.sqrt(e_sig)[None, :]) @ u_sig.conj().T
    sv_12 = np.linalg.svd(sqrt_rho @ sqrt_sig, compute_uv=False)
    root_f_12 = min(1.0, float(np.sum(sv_12)))
    fidelity = root_f_12 * root_f_12

    # Symmetry cross-check F(sig, rho) == F(rho, sig)
    sv_21 = np.linalg.svd(sqrt_sig @ sqrt_rho, compute_uv=False)
    root_f_21 = min(1.0, float(np.sum(sv_21)))
    sym_err = abs(root_f_12 - root_f_21)

    bures_dist = math.sqrt(max(0.0, 2.0 * (1.0 - root_f_12)))
    bures_angle = math.acos(min(1.0, max(0.0, root_f_12)))

    # Trace distance T(rho, sig) = (1/2) ||rho - sig||_1 and Fuchs-van de Graaf bounds:
    # 1 - sqrt(F) <= T <= sqrt(1 - F)
    diff_eigs = np.linalg.eigvalsh(0.5 * ((rho - sig) + (rho - sig).conj().T))
    trace_dist = 0.5 * float(np.sum(np.abs(diff_eigs)))
    fvdg_lower = 1.0 - root_f_12
    fvdg_upper = math.sqrt(max(0.0, 1.0 - fidelity))
    fvdg_ok = (trace_dist >= fvdg_lower - 1e-11) and (trace_dist <= fvdg_upper + 1e-11)

    # Pure-state Fubini-Study identity check: theta_Bures == arccos(|<psi|phi>|)
    fs_dist: float | None = None
    fs_err: float | None = None
    if pure_psi is not None and pure_phi is not None:
        overlap = min(1.0, float(abs(np.vdot(pure_psi, pure_phi))))
        fs_dist = math.acos(overlap)
        fs_err = abs(bures_angle - fs_dist)

    # SLD Quantum Fisher Information I_Q(rho, H) for generator H (default Z_1 tensor I for d=4 or Z for d=2)
    if "H" in params and params["H"] is not None:
        H_gen = _as_complex_matrix(params["H"], "H", max_dim=d, square=True)
        if H_gen.shape != (d, d):
            raise ValueError(f"Generator H shape {H_gen.shape} must match state dim {d}")
        if float(np.max(np.abs(H_gen - H_gen.conj().T))) > 1e-8:
            raise ValueError("Generator H must be Hermitian")
        H_gen = 0.5 * (H_gen + H_gen.conj().T)
    else:
        H_gen = np.diag([1.0 if i < d // 2 else -1.0 for i in range(d)]).astype(np.complex128)

    # I_Q(rho, H) = 2 * sum_{j,k: e_j + e_k > 0} ((e_j - e_k)^2 / (e_j + e_k)) |<j|H|k>|^2
    H_eig = u_rho.conj().T @ H_gen @ u_rho
    qfi = 0.0
    for j in range(d):
        for k in range(d):
            denom = float(e_rho[j] + e_rho[k])
            if denom > 1e-14:
                qfi += 2.0 * (((float(e_rho[j] - e_rho[k])) ** 2) / denom) * (float(abs(H_eig[j, k])) ** 2)

    pure_qfi_err: float | None = None
    if pure_psi is not None:
        exp_H = float(np.real(np.vdot(pure_psi, H_gen @ pure_psi)))
        exp_H2 = float(np.real(np.vdot(pure_psi, (H_gen @ H_gen) @ pure_psi)))
        var_H = max(0.0, exp_H2 - exp_H * exp_H)
        pure_qfi_err = abs(qfi - 4.0 * var_H)

    analytic_err = abs(fidelity - analytic_fidelity) if analytic_fidelity is not None else 0.0
    verified = (
        sym_err < 1e-11
        and fvdg_ok
        and (fs_err is None or fs_err < 1e-11)
        and (pure_qfi_err is None or pure_qfi_err < 1e-10)
        and analytic_err < 1e-11
    )
    return {
        "ok": True,
        "verified": bool(verified),
        "mode": "info_geom_holography_oracle",
        "op": "quantum_bures",
        "preset": preset_name,
        "hilbert_dim": d,
        "uhlmann_fidelity": fidelity,
        "root_fidelity": root_f_12,
        "fidelity_symmetry_err": sym_err,
        "analytic_fidelity_err": analytic_err if analytic_fidelity is not None else None,
        "bures_distance": bures_dist,
        "bures_angle": bures_angle,
        "fubini_study_distance": fs_dist,
        "bures_equals_fubini_study_err": fs_err,
        "trace_distance": trace_dist,
        "fuchs_van_de_graaf_bounds": {
            "lower_1_minus_sqrtF": fvdg_lower,
            "trace_distance": trace_dist,
            "upper_sqrt_1_minus_F": fvdg_upper,
            "verified": bool(fvdg_ok),
        },
        "quantum_fisher_information": qfi,
        "pure_state_qfi_4var_err": pure_qfi_err,
    }


def _build_hyperbolic_ads_mera_graph(depth: int) -> tuple[int, list[tuple[int, int, float]], list[int], list[int], list[int], list[int]]:
    """Build discrete hyperbolic AdS_2 MERA-like tensor-network graph of depth L (2^L boundary nodes)."""
    # Layer l (0..depth) has 2^l vertices indexed starting at offset 2^l - 1
    # Vertical binary-tree bulk-to-boundary bonds (weight 1.0) + horizontal AdS geodesic shells at l >= 2 (weight 1.0)
    n_nodes = (1 << (depth + 1)) - 1
    edges: list[tuple[int, int, float]] = []
    for lvl in range(depth):
        start = (1 << lvl) - 1
        cnt = 1 << lvl
        next_start = (1 << (lvl + 1)) - 1
        for i in range(cnt):
            u = start + i
            edges.append((u, next_start + 2 * i, 1.0))
            edges.append((u, next_start + 2 * i + 1, 1.0))
    # Horizontal AdS ring edges connecting adjacent nodes at each bulk/boundary layer lvl >= 2
    for lvl in range(2, depth + 1):
        start = (1 << lvl) - 1
        cnt = 1 << lvl
        for i in range(cnt):
            u = start + i
            v = start + ((i + 1) % cnt)
            if u < v or i == cnt - 1:
                edges.append((min(u, v), max(u, v), 1.0))

    b_start = (1 << depth) - 1
    b_cnt = 1 << depth
    boundary = list(range(b_start, b_start + b_cnt))
    q = b_cnt // 4
    A = boundary[0:q]
    B = boundary[q : 2 * q]
    C = boundary[2 * q : 3 * q]
    return n_nodes, edges, boundary, A, B, C


def _solve_info_ryu_takayanagi(params: dict[str, Any]) -> dict[str, Any]:
    if "edges" in params and params["edges"] is not None:
        preset_name = "custom"
        raw_edges = params["edges"]
        if not isinstance(raw_edges, (list, tuple)) or len(raw_edges) == 0 or len(raw_edges) > MAX_RT_EDGES:
            raise ValueError(f"'edges' must be a list of 1..{MAX_RT_EDGES} [u, v, weight?] entries")
        edges: list[tuple[int, int, float]] = []
        max_n = -1
        for idx, e in enumerate(raw_edges):
            if not isinstance(e, (list, tuple)) or len(e) not in (2, 3):
                raise ValueError(f"Edge {idx} must be [u, v] or [u, v, weight]")
            u = _as_int(e[0], f"edges[{idx}][0]", min_val=0, max_val=MAX_RT_NODES - 1)
            v = _as_int(e[1], f"edges[{idx}][1]", min_val=0, max_val=MAX_RT_NODES - 1)
            if u == v:
                raise ValueError(f"Self-loop edge ({u}, {u}) not allowed")
            w = _as_float(e[2], f"edges[{idx}][2]", min_val=1e-6, max_val=1e6, strictly_positive=True) if len(e) == 3 else 1.0
            edges.append((u, v, w))
            max_n = max(max_n, u, v)
        n_nodes = _as_int(params.get("n_nodes", max_n + 1), "n_nodes", min_val=max_n + 1, max_val=MAX_RT_NODES)

        def _parse_region(key: str) -> list[int]:
            raw_r = params.get(key)
            if not isinstance(raw_r, (list, tuple)) or len(raw_r) == 0:
                raise ValueError(f"Custom Ryu-Takayanagi requires non-empty integer node list '{key}'")
            out = sorted({_as_int(x, f"{key}[{i}]", min_val=0, max_val=n_nodes - 1) for i, x in enumerate(raw_r)})
            return out

        boundary = _parse_region("boundary")
        A = _parse_region("A")
        B = _parse_region("B")
        C_reg = _parse_region("C_region" if "C_region" in params else "C")
        b_set = set(boundary)
        if not (set(A) <= b_set and set(B) <= b_set and set(C_reg) <= b_set):
            raise ValueError("Regions A, B, C must all be subsets of 'boundary'")
        if (set(A) & set(B)) or (set(B) & set(C_reg)) or (set(A) & set(C_reg)):
            raise ValueError("Regions A, B, C must be pairwise disjoint")
        if len(b_set - set(A) - set(B) - set(C_reg)) == 0:
            raise ValueError("Boundary must retain a non-empty purifying complement D = boundary \\ (A U B U C)")
    else:
        preset_name = _as_str(params.get("preset", "hyperbolic_mera"), "preset").lower()
        if preset_name == "hyperbolic_mera":
            depth = _as_int(params.get("depth", 3), "depth", min_val=2, max_val=MAX_RT_DEPTH)
            n_nodes, edges, boundary, A, B, C_reg = _build_hyperbolic_ads_mera_graph(depth)
        elif preset_name == "star":
            # 4-leaf perfect-tensor / star graph: bulk vertex 0 connected to boundary leaves 1, 2, 3, 4
            n_nodes = 5
            edges = [(0, 1, 1.0), (0, 2, 1.0), (0, 3, 1.0), (0, 4, 1.0)]
            boundary = [1, 2, 3, 4]
            A, B, C_reg = [1], [2], [3]
        else:
            raise ValueError(f"Unsupported Ryu-Takayanagi preset '{preset_name}'; expected hyperbolic_mera or star")

    b_set = set(boundary)

    def _rt_entropy(region: list[int]) -> dict[str, Any]:
        comp = sorted(b_set - set(region))
        return _dinic_max_flow_min_cut(n_nodes, edges, region, comp)

    cuts = {
        "A": _rt_entropy(A),
        "B": _rt_entropy(B),
        "C": _rt_entropy(C_reg),
        "AB": _rt_entropy(sorted(set(A) | set(B))),
        "BC": _rt_entropy(sorted(set(B) | set(C_reg))),
        "AC": _rt_entropy(sorted(set(A) | set(C_reg))),
        "ABC": _rt_entropy(sorted(set(A) | set(B) | set(C_reg))),
    }
    all_mf_mc = all(c["max_flow_eq_min_cut"] for c in cuts.values())
    S = {k: c["min_cut_capacity"] for k, c in cuts.items()}

    # Holographic Entropy Cone Laws:
    sa_ab = S["A"] + S["B"] - S["AB"]  # Subadditivity >= 0
    araki_lieb = S["AB"] - abs(S["A"] - S["B"])  # Araki-Lieb >= 0
    ssa_margin = S["AB"] + S["BC"] - S["B"] - S["ABC"]  # Strong Subadditivity >= 0
    # Tripartite Mutual Information I_3(A:B:C) = S(A)+S(B)+S(C)-S(AB)-S(BC)-S(AC)+S(ABC) <= 0 (MMI!)
    I3 = S["A"] + S["B"] + S["C"] - S["AB"] - S["BC"] - S["AC"] + S["ABC"]
    I_AB = S["A"] + S["B"] - S["AB"]
    I_AC = S["A"] + S["C"] - S["AC"]
    I_A_BC = S["A"] + S["BC"] - S["ABC"]

    tol = 1e-9
    sa_ok = sa_ab >= -tol
    al_ok = araki_lieb >= -tol
    ssa_ok = ssa_margin >= -tol
    mmi_ok = I3 <= tol
    verified = all_mf_mc and sa_ok and al_ok and ssa_ok and mmi_ok
    return {
        "ok": True,
        "verified": bool(verified),
        "mode": "info_geom_holography_oracle",
        "op": "ryu_takayanagi",
        "preset": preset_name,
        "n_nodes": n_nodes,
        "n_edges": len(edges),
        "boundary_size": len(boundary),
        "regions": {"A": A, "B": B, "C": C_reg, "D_complement": sorted(b_set - set(A) - set(B) - set(C_reg))},
        "entropies": S,
        "max_flow_equals_min_cut_all": bool(all_mf_mc),
        "mutual_information": {"I_A_B": I_AB, "I_A_C": I_AC, "I_A_BC": I_A_BC, "I3_tripartite": I3},
        "inequalities": {
            "subadditivity_margin": sa_ab,
            "subadditivity_verified": bool(sa_ok),
            "araki_lieb_margin": araki_lieb,
            "araki_lieb_verified": bool(al_ok),
            "strong_subadditivity_margin": ssa_margin,
            "strong_subadditivity_verified": bool(ssa_ok),
            "monogamy_I3_value": I3,
            "monogamy_I3_le_0_verified": bool(mmi_ok),
        },
    }


def solve_info_geom_holography_oracle(params: dict[str, Any]) -> dict[str, Any]:
    """Action 6: Fisher-Rao geometry, Amari Pythagorean theorem, quantum Bures/Fubini-Study & Ryu-Takayanagi."""
    if "op" in params and params["op"] is not None:
        op = _as_str(params["op"], "op").lower()
    elif "rho" in params or "psi" in params or "mix_p" in params:
        op = "quantum_bures"
    elif "boundary" in params or "depth" in params or "edges" in params:
        op = "ryu_takayanagi"
    elif "projection" in params or "joint_p" in params or "bregman" in params or "r" in params:
        op = "amari_pythagorean"
    else:
        op = "fisher_rao"

    if op == "fisher_rao":
        return _solve_info_fisher_rao(params)
    if op == "amari_pythagorean":
        return _solve_info_amari_pythagorean(params)
    if op == "quantum_bures":
        return _solve_info_quantum_bures(params)
    if op == "ryu_takayanagi":
        return _solve_info_ryu_takayanagi(params)
    raise ValueError(
        f"Unsupported info_geom_holography_oracle op '{op}'; expected one of: "
        "fisher_rao, amari_pythagorean, quantum_bures, ryu_takayanagi"
    )


# ===========================================================================
# ACTION 7: `knot_tqft_jones_oracle`
# ===========================================================================
def _laurent_clean(poly: dict[int, int]) -> dict[int, int]:
    return {e: c for e, c in poly.items() if c != 0}


def _laurent_add(a: dict[int, int], b: dict[int, int]) -> dict[int, int]:
    out = dict(a)
    for e, c in b.items():
        nv = out.get(e, 0) + c
        if nv == 0:
            out.pop(e, None)
        else:
            out[e] = nv
    return out


def _laurent_mul(a: dict[int, int], b: dict[int, int]) -> dict[int, int]:
    out: dict[int, int] = {}
    for e1, c1 in a.items():
        for e2, c2 in b.items():
            e = e1 + e2
            out[e] = out.get(e, 0) + c1 * c2
    return _laurent_clean(out)


def _laurent_pow(base: dict[int, int], exp: int) -> dict[int, int]:
    if exp < 0:
        raise ValueError("Negative exponent not supported for general Laurent polynomial power")
    res: dict[int, int] = {0: 1}
    cur = dict(base)
    e = exp
    while e > 0:
        if e & 1:
            res = _laurent_mul(res, cur)
        e >>= 1
        if e > 0:
            cur = _laurent_mul(cur, cur)
    return res


def _format_jones_laurent(poly_in_A: dict[int, int]) -> tuple[dict[str, int], str, dict[int, int]]:
    """Convert f_K(A) = (-A^3)^{-w} <D>(A) into Jones polynomial V_K(t) via t = A^{-4} (so A^e = t^{-e/4}).

    Returns:
      - exact_coeffs: dict mapping exponent string (e.g. '1', '-3', '5/2') -> exact int coeff
      - pretty_str: human-readable canonical Laurent polynomial in t (e.g. 't + t^3 - t^4')
      - half_t_poly: exact dict mapping integer exponent of s = t^{1/2} (i.e. -e//2) -> int coeff
    """
    half_t: dict[int, int] = {}
    for e_a, coeff in poly_in_A.items():
        if coeff == 0:
            continue
        if e_a % 2 != 0:
            raise RuntimeError(f"Unexpected odd power of A^{e_a} in normalized Kauffman polynomial")
        s_exp = -e_a // 2  # power of t^{1/2}, so t^k has s_exp = 2k!
        half_t[s_exp] = half_t.get(s_exp, 0) + coeff
    half_t = _laurent_clean(half_t)

    exact_coeffs: dict[str, int] = {}
    terms: list[str] = []
    for s_exp in sorted(half_t.keys()):
        c = half_t[s_exp]
        if s_exp % 2 == 0:
            exp_key = str(s_exp // 2)
        else:
            exp_key = f"{s_exp}/2"
        exact_coeffs[exp_key] = c

        # Format term string
        abs_c = abs(c)
        sign_str = " - " if c < 0 else (" + " if terms else "")
        if not terms and c < 0:
            sign_str = "-"
        if s_exp == 0:
            body = str(abs_c)
        else:
            coeff_part = "" if abs_c == 1 else f"{abs_c}*"
            if s_exp == 2:
                var_part = "t"
            elif s_exp % 2 == 0:
                var_part = f"t^{s_exp // 2}"
            else:
                var_part = f"t^({s_exp}/2)"
            body = coeff_part + var_part
        terms.append(sign_str + body)

    pretty = "".join(terms) if terms else "0"
    return exact_coeffs, pretty, half_t


def _eval_half_t_poly(half_t: dict[int, int], t_val: complex) -> complex:
    # Evaluate sum c * (t^{1/2})^s_exp using principal square root sqrt(t)
    s_val = complex(np.sqrt(complex(t_val)))
    acc = complex(0.0, 0.0)
    for s_exp, coeff in half_t.items():
        acc += float(coeff) * (s_val ** s_exp)
    return acc


def _kauffman_bracket_from_port_diagram(
    n_crossings: int,
    ext_partner: list[int],
    a_smooth_pairs: list[tuple[tuple[int, int], tuple[int, int]]],
    b_smooth_pairs: list[tuple[tuple[int, int], tuple[int, int]]],
    free_loops: int,
    writhe: int,
    n_components: int,
) -> dict[str, Any]:
    """Exact Kauffman state sum over all 2^n states in exact integer Laurent polynomial arithmetic."""
    if n_crossings > MAX_KNOT_CROSSINGS:
        raise ValueError(f"Crossing count {n_crossings} exceeds exact state-sum cap {MAX_KNOT_CROSSINGS}")

    d_poly: dict[int, int] = {2: -1, -2: -1}  # d = -A^2 - A^{-2}
    d_pows: dict[int, dict[int, int]] = {0: {0: 1}}

    def _d_pow(k: int) -> dict[int, int]:
        if k not in d_pows:
            d_pows[k] = _laurent_pow(d_poly, k)
        return d_pows[k]

    if n_crossings == 0:
        # Unlink of `free_loops` components: <O^c> = d^{c - 1}
        bracket_A = _d_pow(max(0, free_loops - 1))
    else:
        n_ports = 4 * n_crossings
        # Accumulate raw integer counts per (a_minus_b, loops) before polynomial expansion for speed!
        state_counts: dict[tuple[int, int], int] = {}
        int_partner = [0] * n_ports

        for mask in range(1 << n_crossings):
            a_cnt = 0
            for k in range(n_crossings):
                base = 4 * k
                if (mask >> k) & 1:
                    # B-smoothing
                    (p0, p1), (p2, p3) = b_smooth_pairs[k]
                else:
                    # A-smoothing
                    a_cnt += 1
                    (p0, p1), (p2, p3) = a_smooth_pairs[k]
                int_partner[base + p0] = base + p1
                int_partner[base + p1] = base + p0
                int_partner[base + p2] = base + p3
                int_partner[base + p3] = base + p2

            visited = [False] * n_ports
            loops = free_loops
            for start in range(n_ports):
                if not visited[start]:
                    loops += 1
                    cur = start
                    while not visited[cur]:
                        visited[cur] = True
                        nxt = int_partner[cur]
                        visited[nxt] = True
                        cur = ext_partner[nxt]

            exp_a = 2 * a_cnt - n_crossings  # a - b
            key = (exp_a, loops)
            state_counts[key] = state_counts.get(key, 0) + 1

        bracket_A: dict[int, int] = {}
        for (exp_a, loops), mult in state_counts.items():
            term = _laurent_mul({exp_a: mult}, _d_pow(loops - 1))
            bracket_A = _laurent_add(bracket_A, term)

    # Normalized Kauffman polynomial: f_K(A) = (-A^3)^{-w} * <D>(A)
    sign_w = -1 if (abs(writhe) % 2 == 1) else 1
    norm_factor = {-3 * writhe: sign_w}
    f_A = _laurent_mul(norm_factor, bracket_A)

    jones_dict, jones_str, half_t = _format_jones_laurent(f_A)
    mirror_half_t = {-s: c for s, c in half_t.items()}
    mirror_A = {-e: c for e, c in f_A.items()}
    mirror_dict, mirror_str, _ = _format_jones_laurent(mirror_A)

    is_palindromic = (half_t == mirror_half_t)
    is_provably_chiral = not is_palindromic

    # Exact Jones identity checks:
    # 1. V_K(1) == (-2)^{c - 1} (for every single-component knot, V_K(1) == 1!)
    val_at_1 = sum(half_t.values())
    expected_at_1 = (-2) ** (n_components - 1)
    v1_ok = (val_at_1 == expected_at_1)

    # 2. Knot determinant det(K) = |V_K(-1)| (for integer-exponent knots, exact integer!)
    val_at_neg1 = _eval_half_t_poly(half_t, -1.0)
    knot_det = abs(val_at_neg1)

    # 3. Witten-Reshetikhin-Turaev Chern-Simons root-of-unity evaluations t = exp(2*pi*i/(k+2)) for k=2, 3, 4
    wrt_evals = {}
    for k_lvl in (2, 3, 4):
        t_q = complex(np.exp(2j * math.pi / float(k_lvl + 2)))
        wrt_evals[f"SU2_level_{k_lvl}"] = _complex_dict(_eval_half_t_poly(half_t, t_q))

    return {
        "n_crossings": n_crossings,
        "writhe": writhe,
        "n_components": n_components,
        "kauffman_bracket_A": {str(e): c for e, c in sorted(bracket_A.items())},
        "jones_polynomial_coeffs": jones_dict,
        "jones_polynomial": jones_str,
        "mirror_jones_coeffs": mirror_dict,
        "mirror_jones_polynomial": mirror_str,
        "is_palindromic_amphichiral_candidate": bool(is_palindromic),
        "is_provably_chiral": bool(is_provably_chiral),
        "V_at_1": int(val_at_1),
        "expected_V_at_1": int(expected_at_1),
        "V_at_1_identity_verified": bool(v1_ok),
        "knot_determinant_abs_V_neg1": float(knot_det),
        "wrt_chern_simons_roots_of_unity": wrt_evals,
        "_half_t": half_t,
    }


def _braid_to_jones(num_strands: int, word: list[int]) -> dict[str, Any]:
    if num_strands < 1 or num_strands > MAX_BRAID_STRANDS:
        raise ValueError(f"Braid num_strands {num_strands} must be in [1, {MAX_BRAID_STRANDS}]")
    L = len(word)
    if L > MAX_BRAID_LEN:
        raise ValueError(f"Braid word length {L} exceeds cap {MAX_BRAID_LEN}")
    for idx, g in enumerate(word):
        if g == 0 or abs(g) >= num_strands:
            raise ValueError(f"Braid generator word[{idx}]={g} must satisfy 1 <= |g| <= {num_strands - 1}")

    # Permutation of strands gives exact number of link components!
    perm = list(range(num_strands))
    for g in word:
        s = abs(g) - 1
        perm[s], perm[s + 1] = perm[s + 1], perm[s]
    seen = [False] * num_strands
    n_comp = 0
    for i in range(num_strands):
        if not seen[i]:
            n_comp += 1
            cur = i
            while not seen[cur]:
                seen[cur] = True
                cur = perm[cur]

    # Map each strand's sequence of crossings: ports 0=BL, 1=BR, 2=TL, 3=TR
    touches: list[list[tuple[int, int, int]]] = [[] for _ in range(num_strands)]
    for k, g in enumerate(word):
        s = abs(g) - 1
        touches[s].append((k, 0, 2))      # strand s enters BL (0), exits TL (2)
        touches[s + 1].append((k, 1, 3))  # strand s+1 enters BR (1), exits TR (3)

    ext_partner = [-1] * (4 * L)
    free_loops = 0
    for s in range(num_strands):
        seq = touches[s]
        if not seq:
            free_loops += 1
            continue
        m = len(seq)
        for j in range(m):
            k_cur, _, out_p = seq[j]
            k_nxt, in_p, _ = seq[(j + 1) % m]
            p_out = 4 * k_cur + out_p
            p_in = 4 * k_nxt + in_p
            ext_partner[p_out] = p_in
            ext_partner[p_in] = p_out

    # Positive crossing g > 0: A-smoothing vertical (0-2, 1-3), B-smoothing horizontal (0-1, 2-3)
    # Negative crossing g < 0: A-smoothing horizontal (0-1, 2-3), B-smoothing vertical (0-2, 1-3)
    a_pairs: list[tuple[tuple[int, int], tuple[int, int]]] = []
    b_pairs: list[tuple[tuple[int, int], tuple[int, int]]] = []
    writhe = 0
    for g in word:
        if g > 0:
            writhe += 1
            a_pairs.append(((0, 2), (1, 3)))
            b_pairs.append(((0, 1), (2, 3)))
        else:
            writhe -= 1
            a_pairs.append(((0, 1), (2, 3)))
            b_pairs.append(((0, 2), (1, 3)))

    res = _kauffman_bracket_from_port_diagram(L, ext_partner, a_pairs, b_pairs, free_loops, writhe, n_comp)
    res["representation"] = "braid"
    res["braid"] = {"num_strands": num_strands, "word": list(word)}
    return res


def _pd_code_to_jones(pd_code: list[list[int]], explicit_signs: list[int] | None = None) -> dict[str, Any]:
    """Exact Kauffman bracket & Jones polynomial from KnotAtlas Planar Diagram (PD) code [[a,b,c,d], ...]."""
    L = len(pd_code)
    if L > MAX_KNOT_CROSSINGS:
        raise ValueError(f"PD crossing count {L} exceeds cap {MAX_KNOT_CROSSINGS}")
    if L == 0:
        res = _kauffman_bracket_from_port_diagram(0, [], [], [], free_loops=1, writhe=0, n_components=1)
        res["representation"] = "pd_code"
        return res

    # Each arc label must appear at exactly 2 ports across the diagram!
    arc_ports: dict[int, list[int]] = {}
    for k, quad in enumerate(pd_code):
        if len(quad) != 4:
            raise ValueError(f"PD crossing {k} must have 4 arc labels [a, b, c, d]")
        for local_p, arc in enumerate(quad):
            arc_ports.setdefault(arc, []).append(4 * k + local_p)

    ext_partner = [-1] * (4 * L)
    for arc, plist in arc_ports.items():
        if len(plist) != 2:
            raise ValueError(f"Invalid PD code: arc {arc} appears {len(plist)} times (must appear exactly twice)")
        p0, p1 = plist[0], plist[1]
        ext_partner[p0] = p1
        ext_partner[p1] = p0

    # Walk straight-through crossing strands (port 0<->2 under, port 1<->3 over) to find link components & signs!
    visited_ports = [False] * (4 * L)
    # Track directed orientation of each port: +1 = exiting crossing, -1 = entering crossing
    # In KnotAtlas PD [a, b, c, d], port 0 (a) enters under-strand and port 2 (c) exits under-strand!
    n_comp = 0
    port_dir: dict[int, int] = {}  # +1 if strand leaves crossing at this port, -1 if enters

    for start_k in range(L):
        start_p = 4 * start_k + 0  # under-entry port a -> exits at port c (2)
        if visited_ports[start_p]:
            continue
        n_comp += 1
        cur_in = start_p
        while not visited_ports[cur_in]:
            k_c, lp = divmod(cur_in, 4)
            lp_out = (lp + 2) % 4
            cur_out = 4 * k_c + lp_out
            visited_ports[cur_in] = True
            visited_ports[cur_out] = True
            port_dir[cur_in] = -1
            port_dir[cur_out] = +1
            cur_in = ext_partner[cur_out]

    # Catch any component with zero under-crossings (purely over-strand loops)
    for p in range(4 * L):
        if not visited_ports[p]:
            n_comp += 1
            cur_in = p
            while not visited_ports[cur_in]:
                k_c, lp = divmod(cur_in, 4)
                lp_out = (lp + 2) % 4
                cur_out = 4 * k_c + lp_out
                visited_ports[cur_in] = True
                visited_ports[cur_out] = True
                port_dir[cur_in] = -1
                port_dir[cur_out] = +1
                cur_in = ext_partner[cur_out]

    if explicit_signs is not None:
        if len(explicit_signs) != L:
            raise ValueError(f"'signs' length {len(explicit_signs)} != crossing count {L}")
        signs = list(explicit_signs)
    else:
        signs = []
        for k in range(L):
            # Under-strand is 0 (-1, in) -> 2 (+1, out).
            # Positive crossing (+1): over-strand enters at d (port 3) and exits at b (port 1), i.e., port_dir[4k+1] == +1!
            # Negative crossing (-1): over-strand enters at b (port 1) and exits at d (port 3), i.e., port_dir[4k+1] == -1!
            d_u = port_dir.get(4 * k + 2, 1)  # +1 if 0->2, -1 if reversed
            d_o = port_dir.get(4 * k + 1, 1)  # +1 if 3->1, -1 if 1->3
            signs.append(1 if (d_u * d_o > 0) else -1)

    writhe = sum(signs)
    # In KnotAtlas CCW PD [a, b, c, d]: A-smoothing is ALWAYS (a-b, c-d) = ((0,1),(2,3)) and B is ((0,3),(1,2))!
    a_pairs = [((0, 1), (2, 3)) for _ in range(L)]
    b_pairs = [((0, 3), (1, 2)) for _ in range(L)]
    res = _kauffman_bracket_from_port_diagram(L, ext_partner, a_pairs, b_pairs, free_loops=0, writhe=writhe, n_components=n_comp)
    res["representation"] = "pd_code"
    res["crossing_signs"] = signs
    return res


_GAUSS_TOKEN_RE = re.compile(r"^([OUou])(\d+)([+-])$")


def _gauss_code_to_pd(gauss_raw: Any) -> tuple[list[list[int]], list[int]]:
    """Convert signed Gauss code (single component list[str] or multi-component list[list[str]]) to KnotAtlas PD."""
    if not isinstance(gauss_raw, (list, tuple)) or len(gauss_raw) == 0:
        raise ValueError("'gauss_code' must be a non-empty list of tokens like 'O1+', 'U2-' (or list of component lists)")
    if isinstance(gauss_raw[0], str):
        components = [list(gauss_raw)]
    elif isinstance(gauss_raw[0], (list, tuple)):
        components = [list(c) for c in gauss_raw]
    else:
        raise ValueError("Unsupported 'gauss_code' structure")

    # Assign sequential arc labels around each closed component
    arc_id = 1
    crossing_info: dict[int, dict[str, Any]] = {}
    for comp in components:
        if len(comp) == 0:
            raise ValueError("Empty component in gauss_code")
        m = len(comp)
        comp_arcs = [arc_id + j for j in range(m)]
        arc_id += m
        for j, tok in enumerate(comp):
            if not isinstance(tok, str):
                raise ValueError(f"Gauss token must be string, got {type(tok).__name__}")
            match = _GAUSS_TOKEN_RE.match(tok.strip())
            if not match:
                raise ValueError(f"Invalid Gauss token {tok!r}; expected format like 'O1+' or 'U3-'")
            ou = match.group(1).upper()
            cid = int(match.group(2))
            sgn = 1 if match.group(3) == "+" else -1
            in_arc = comp_arcs[(j - 1) % m]
            out_arc = comp_arcs[j]
            rec = crossing_info.setdefault(cid, {"sign": sgn})
            if rec["sign"] != sgn:
                raise ValueError(f"Inconsistent sign for crossing {cid} in gauss_code")
            if ou in rec:
                raise ValueError(f"Crossing {cid} visited twice as '{ou}' in gauss_code")
            rec[ou] = (in_arc, out_arc)

    if len(crossing_info) > MAX_KNOT_CROSSINGS:
        raise ValueError(f"Gauss code crossing count {len(crossing_info)} exceeds cap {MAX_KNOT_CROSSINGS}")

    pd: list[list[int]] = []
    signs: list[int] = []
    for cid in sorted(crossing_info.keys()):
        rec = crossing_info[cid]
        if "O" not in rec or "U" not in rec:
            raise ValueError(f"Crossing {cid} must have both 'O' and 'U' visits in gauss_code")
        in_u, out_u = rec["U"]
        in_o, out_o = rec["O"]
        sgn = int(rec["sign"])
        if sgn > 0:
            pd.append([in_u, out_o, out_u, in_o])
        else:
            pd.append([in_u, in_o, out_u, out_o])
        signs.append(sgn)
    return pd, signs


_KNOT_PRESETS: dict[str, tuple[int, list[int], str]] = {
    "unknot": (1, [], "1"),
    "unknot_twisted": (2, [1], "1"),
    "hopf_link": (2, [1, 1], "-t^(1/2) - t^(5/2)"),
    "hopf_link_neg": (2, [-1, -1], "-t^(-5/2) - t^(-1/2)"),
    "right_trefoil": (2, [1, 1, 1], "t + t^3 - t^4"),
    "left_trefoil": (2, [-1, -1, -1], "-t^-4 + t^-3 + t^-1"),
    "figure_eight": (3, [1, -2, 1, -2], "t^-2 - t^-1 + 1 - t + t^2"),
    "cinquefoil": (2, [1, 1, 1, 1, 1], "t^2 + t^4 - t^5 + t^6 - t^7"),
    "three_twist": (3, [1, 1, 1, 2, -1, 2], "t - t^2 + 2*t^3 - t^4 + t^5 - t^6"),
    "whitehead_link": (3, [1, -2, 1, -2, -2], "-t^(-7/2) + 2*t^(-5/2) - t^(-3/2) + 2*t^(-1/2) - t^(1/2) + t^(3/2)"),
}


def _compute_knot_from_spec(spec: dict[str, Any]) -> dict[str, Any]:
    if "braid" in spec and spec["braid"] is not None:
        br = spec["braid"]
        if not isinstance(br, dict):
            raise ValueError("'braid' must be a dict {num_strands, word}")
        ns = _as_int(br.get("num_strands"), "braid.num_strands", min_val=1, max_val=MAX_BRAID_STRANDS)
        raw_w = br.get("word", [])
        if not isinstance(raw_w, (list, tuple)):
            raise ValueError("'braid.word' must be a list of nonzero integer generators")
        word = [_as_int(g, f"braid.word[{i}]", min_val=-(ns - 1), max_val=ns - 1) for i, g in enumerate(raw_w)]
        res = _braid_to_jones(ns, word)
        res["preset"] = "custom_braid"
        return res

    if "pd_code" in spec and spec["pd_code"] is not None:
        raw_pd = spec["pd_code"]
        if not isinstance(raw_pd, (list, tuple)):
            raise ValueError("'pd_code' must be a list of 4-integer crossing tuples [a, b, c, d]")
        pd_list: list[list[int]] = []
        for idx, quad in enumerate(raw_pd):
            if not isinstance(quad, (list, tuple)) or len(quad) != 4:
                raise ValueError(f"pd_code[{idx}] must be a 4-integer list")
            pd_list.append([_as_int(v, f"pd_code[{idx}][{j}]", min_val=0, max_val=10_000) for j, v in enumerate(quad)])
        exp_signs: list[int] | None = None
        if "signs" in spec and spec["signs"] is not None:
            raw_s = spec["signs"]
            if not isinstance(raw_s, (list, tuple)):
                raise ValueError("'signs' must be a list of +1/-1 integers")
            exp_signs = []
            for idx, s_val in enumerate(raw_s):
                iv = _as_int(s_val, f"signs[{idx}]", min_val=-1, max_val=1)
                if iv == 0:
                    raise ValueError(f"signs[{idx}] must be +1 or -1")
                exp_signs.append(iv)
        res = _pd_code_to_jones(pd_list, explicit_signs=exp_signs)
        res["preset"] = "custom_pd"
        return res

    if "gauss_code" in spec and spec["gauss_code"] is not None:
        pd_list, signs = _gauss_code_to_pd(spec["gauss_code"])
        res = _pd_code_to_jones(pd_list, explicit_signs=signs)
        res["representation"] = "gauss_code"
        res["preset"] = "custom_gauss"
        return res

    preset = _as_str(spec.get("preset", "right_trefoil"), "preset").lower()
    if preset not in _KNOT_PRESETS:
        raise ValueError(f"Unsupported knot preset '{preset}'; expected one of: {', '.join(sorted(_KNOT_PRESETS))}")
    ns, word, _ = _KNOT_PRESETS[preset]
    res = _braid_to_jones(ns, word)
    res["preset"] = preset
    return res


def _solve_su2_chern_simons_verlinde(params: dict[str, Any]) -> dict[str, Any]:
    """Exact SU(2)_k Chern-Simons modular S & T matrices, quantum dimensions & Verlinde fusion rules N_{a,b}^m."""
    k = _as_int(params.get("k", params.get("tqft_level", 3)), "k", min_val=1, max_val=MAX_TQFT_LEVEL)
    m = k + 1  # number of primary fields a = 2j in {0, 1, ..., k}
    denom = float(k + 2)
    pref = math.sqrt(2.0 / denom)

    # Modular S-matrix: S_{a, b} = sqrt(2/(k+2)) * sin(pi (a+1)(b+1) / (k+2))
    S = np.zeros((m, m), dtype=np.float64)
    for a in range(m):
        for b in range(m):
            S[a, b] = pref * math.sin(math.pi * (a + 1) * (b + 1) / denom)

    # Central charge c = 3k / (k+2), conformal weights h_a = a(a+2) / (4(k+2))
    c_central = (3.0 * k) / denom
    h_weights = [float(a * (a + 2)) / (4.0 * denom) for a in range(m)]
    T_diag = np.array([np.exp(2j * math.pi * (h_a - c_central / 24.0)) for h_a in h_weights], dtype=np.complex128)
    T = np.diag(T_diag)

    # Verify exact MTC modular identities: S = S^T, S^2 = I, S^dag S = I, (S T)^3 = I
    sym_err = float(np.max(np.abs(S - S.T)))
    s2_err = float(np.max(np.abs((S @ S) - np.eye(m))))
    unitary_err = float(np.max(np.abs((S.conj().T @ S) - np.eye(m))))
    ST = S.astype(np.complex128) @ T
    st3_err = float(np.max(np.abs((ST @ ST @ ST) - np.eye(m))))

    # Quantum dimensions d_a = S_{0,a} / S_{0,0} and total quantum dimension D = 1 / S_{0,0}
    q_dims = [float(S[0, a] / S[0, 0]) for a in range(m)]
    D_from_S = 1.0 / float(S[0, 0])
    D_from_sum = math.sqrt(sum(d * d for d in q_dims))
    D_err = abs(D_from_S - D_from_sum)

    # Exact Verlinde formula: N_{a, b}^c = sum_{r=0}^k (S_{a,r} S_{b,r} S_{c,r}) / S_{0,r}
    # Cross-check against exact truncated SU(2)_k fusion rule!
    N_verlinde = np.zeros((m, m, m), dtype=np.float64)
    N_exact = np.zeros((m, m, m), dtype=np.int64)
    max_int_dev = 0.0
    all_nonneg_int = True
    matches_su2_k_rule = True
    fusion_rules_sample: list[dict[str, Any]] = []

    for a in range(m):
        for b in range(m):
            outputs: list[int] = []
            for c_idx in range(m):
                val = float(np.sum((S[a, :] * S[b, :] * S[c_idx, :]) / S[0, :]))
                N_verlinde[a, b, c_idx] = val
                r_int = int(round(val))
                dev = abs(val - float(r_int))
                max_int_dev = max(max_int_dev, dev)
                if dev > 1e-9 or r_int < 0:
                    all_nonneg_int = False
                # Exact analytical SU(2)_k truncated Clebsch-Gordan fusion rule:
                expected = 1 if (abs(a - b) <= c_idx <= min(a + b, 2 * k - a - b) and ((a + b + c_idx) % 2 == 0)) else 0
                N_exact[a, b, c_idx] = expected
                if r_int != expected:
                    matches_su2_k_rule = False
                if r_int > 0:
                    outputs.append(c_idx)
            if len(fusion_rules_sample) < 36:
                fusion_rules_sample.append({"a_2j": a, "b_2j": b, "fusion_channels_2j": outputs})

    # Verify fusion ring associativity: sum_x N[a,b,x] N[x,c,d] == sum_y N[b,c,y] N[a,y,d]
    # Via matrix commutativity N_a N_b == sum_c N_{a,b}^c N_c
    assoc_err = 0
    for a in range(m):
        Na = N_exact[a]
        for b in range(m):
            Nb = N_exact[b]
            lhs = Na @ Nb
            rhs = np.tensordot(N_exact[a, b], N_exact, axes=([0], [0]))
            assoc_err = max(assoc_err, int(np.max(np.abs(lhs - rhs))))

    # Verify quantum dimension homomorphism: d_a * d_b == sum_c N_{a,b}^c d_c
    q_arr = np.array(q_dims, dtype=np.float64)
    qdim_hom_err = 0.0
    for a in range(m):
        for b in range(m):
            qdim_hom_err = max(qdim_hom_err, abs(q_dims[a] * q_dims[b] - float(np.dot(N_exact[a, b], q_arr))))

    verified = (
        sym_err < 1e-13
        and s2_err < 1e-12
        and unitary_err < 1e-12
        and st3_err < 1e-11
        and D_err < 1e-12
        and all_nonneg_int
        and matches_su2_k_rule
        and assoc_err == 0
        and qdim_hom_err < 1e-12
    )
    return {
        "ok": True,
        "verified": bool(verified),
        "mode": "knot_tqft_jones_oracle",
        "op": "su2_chern_simons_verlinde",
        "level_k": k,
        "num_primaries": m,
        "central_charge_c": c_central,
        "conformal_weights_h": h_weights,
        "quantum_dimensions": q_dims,
        "total_quantum_dimension_D": D_from_S,
        "S_matrix": S.tolist() if m <= 12 else S[:8, :8].tolist(),
        "modular_identities": {
            "S_symmetric_err": sym_err,
            "S_squared_eq_I_err": s2_err,
            "S_unitary_err": unitary_err,
            "ST_cubed_eq_I_err": st3_err,
            "total_qdim_identity_err": D_err,
        },
        "verlinde_fusion": {
            "max_integrality_deviation": max_int_dev,
            "all_nonnegative_integers": bool(all_nonneg_int),
            "matches_truncated_su2_k_rule": bool(matches_su2_k_rule),
            "fusion_associativity_exact_max_err": assoc_err,
            "quantum_dim_homomorphism_err": qdim_hom_err,
            "fusion_channels": fusion_rules_sample,
        },
    }


def solve_knot_tqft_jones_oracle(params: dict[str, Any]) -> dict[str, Any]:
    """Action 7: Exact Kauffman bracket & Jones polynomial V_K(t) + SU(2)_k Chern-Simons Verlinde TQFT."""
    if "op" in params and params["op"] is not None:
        op = _as_str(params["op"], "op").lower()
    elif "k" in params or "tqft_level" in params:
        op = "su2_chern_simons_verlinde"
    elif "knot_a" in params or "knot_b" in params:
        op = "chirality_compare"
    else:
        op = "jones_polynomial"

    if op == "jones_polynomial":
        res = _compute_knot_from_spec(params)
        res.pop("_half_t", None)
        return {
            "ok": True,
            "verified": bool(res["V_at_1_identity_verified"]),
            "mode": "knot_tqft_jones_oracle",
            "op": "jones_polynomial",
            **res,
        }

    if op == "chirality_compare":
        spec_a = params.get("knot_a", {"preset": "right_trefoil"})
        spec_b = params.get("knot_b", {"preset": "left_trefoil"})
        if isinstance(spec_a, str):
            spec_a = {"preset": spec_a}
        if isinstance(spec_b, str):
            spec_b = {"preset": spec_b}
        if not isinstance(spec_a, dict) or not isinstance(spec_b, dict):
            raise ValueError("'knot_a' and 'knot_b' must be preset names or knot spec dicts")
        ra = _compute_knot_from_spec(spec_a)
        rb = _compute_knot_from_spec(spec_b)
        ha = ra.pop("_half_t")
        hb = rb.pop("_half_t")
        mirror_ha = {-s: c for s, c in ha.items()}
        same_jones = (ha == hb)
        is_mirror_pair = (hb == mirror_ha)
        chiral_distinguished = is_mirror_pair and (not same_jones)
        verified = ra["V_at_1_identity_verified"] and rb["V_at_1_identity_verified"] and (is_mirror_pair or same_jones)
        return {
            "ok": True,
            "verified": bool(verified),
            "mode": "knot_tqft_jones_oracle",
            "op": "chirality_compare",
            "knot_a": {"preset": ra.get("preset"), "jones_polynomial": ra["jones_polynomial"], "writhe": ra["writhe"]},
            "knot_b": {"preset": rb.get("preset"), "jones_polynomial": rb["jones_polynomial"], "writhe": rb["writhe"]},
            "jones_identical": bool(same_jones),
            "exact_mirror_relation_Vb_eq_Va_inv": bool(is_mirror_pair),
            "chirality_proved_distinct": bool(chiral_distinguished),
        }

    if op in ("su2_chern_simons_verlinde", "verlinde", "tqft"):
        return _solve_su2_chern_simons_verlinde(params)

    raise ValueError(
        f"Unsupported knot_tqft_jones_oracle op '{op}'; expected one of: "
        "jones_polynomial, chirality_compare, su2_chern_simons_verlinde"
    )


# ===========================================================================
# Unified Dispatchers & Standard Catalog Aliases
# ===========================================================================
def tool_math_physics_bridges_oracle(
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

        if m == "chern_weil_index_oracle":
            return _finalize_result(solve_chern_weil_index_oracle(p))
        if m == "ricci_flow_perelman_oracle":
            return _finalize_result(solve_ricci_flow_perelman_oracle(p))
        if m == "hodge_dec_cohomology_oracle":
            return _finalize_result(solve_hodge_dec_cohomology_oracle(p))
        if m == "lattice_sphere_pslq_oracle":
            return _finalize_result(solve_lattice_sphere_pslq_oracle(p))
        if m == "additive_combinatorics_gowers_oracle":
            return _finalize_result(solve_additive_combinatorics_gowers_oracle(p))
        if m == "info_geom_holography_oracle":
            return _finalize_result(solve_info_geom_holography_oracle(p))
        if m == "knot_tqft_jones_oracle":
            return _finalize_result(solve_knot_tqft_jones_oracle(p))
        return _fail(
            f"Unknown {ORACLE_NAME} action/mode '{m}'; expected one of: {', '.join(SUPPORTED_ACTIONS)}"
        )
    except Exception as exc:
        return _fail(f"{type(exc).__name__}: {exc}")


def dispatch_math_physics_bridges_oracle(arguments: dict[str, Any] | str) -> dict[str, Any]:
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

        return tool_math_physics_bridges_oracle(mode, params)
    except Exception as exc:
        return _fail(f"{type(exc).__name__}: {exc}")


# Standard catalog, runner & discovery aliases
dispatch = dispatch_math_physics_bridges_oracle
execute_tool = dispatch_math_physics_bridges_oracle
run_math_physics_bridges_oracle = dispatch_math_physics_bridges_oracle
run_tool = dispatch_math_physics_bridges_oracle


# ===========================================================================
# Canonical End-to-End Certification Suite & CLI (`--certify`, `demo`, `schema`, `run`)
# ===========================================================================
def run_canonical_demo() -> dict[str, Any]:
    """Run deterministic end-to-end verification across all 7 mathematical physics bridges."""
    r_cw_mat = tool_math_physics_bridges_oracle("chern_weil_index_oracle", {"op": "chern_character"})
    r_cw_bpst = tool_math_physics_bridges_oracle("chern_weil_index_oracle", {"op": "chern_numbers_bundle", "bundle": "bpst_instanton", "charge": 1})
    r_cw_gb = tool_math_physics_bridges_oracle("chern_weil_index_oracle", {"op": "gauss_bonnet", "surface": "genus_g", "genus": 2})
    r_cw_ssh = tool_math_physics_bridges_oracle("chern_weil_index_oracle", {"op": "ssh_index", "v": 0.4, "w": 1.3, "n_cells": 36})

    r_rf_berger = tool_math_physics_bridges_oracle("ricci_flow_perelman_oracle", {"op": "berger_sphere", "A": 1.0, "B": 1.0, "C": 0.35})
    r_rf_or = tool_math_physics_bridges_oracle("ricci_flow_perelman_oracle", {"op": "compare_geometries"})

    r_dec = tool_math_physics_bridges_oracle("hodge_dec_cohomology_oracle", {"preset": "torus"})

    r_e8 = tool_math_physics_bridges_oracle("lattice_sphere_pslq_oracle", {"op": "root_lattice", "lattice": "E8"})
    r_lll = tool_math_physics_bridges_oracle("lattice_sphere_pslq_oracle", {"op": "lll_reduce"})
    r_pslq = tool_math_physics_bridges_oracle("lattice_sphere_pslq_oracle", {"op": "pslq", "preset": "machin"})

    r_gow_q = tool_math_physics_bridges_oracle("additive_combinatorics_gowers_oracle", {"preset": "quadratic_phase", "N": 31})
    r_gow_s = tool_math_physics_bridges_oracle("additive_combinatorics_gowers_oracle", {"preset": "sidon_singer", "N": 13})

    r_ig_pyth = tool_math_physics_bridges_oracle("info_geom_holography_oracle", {"op": "amari_pythagorean"})
    r_ig_bures = tool_math_physics_bridges_oracle("info_geom_holography_oracle", {"op": "quantum_bures", "preset": "bell_werner", "mix_p": 0.7})
    r_ig_rt = tool_math_physics_bridges_oracle("info_geom_holography_oracle", {"op": "ryu_takayanagi", "depth": 3})

    r_knot_chiral = tool_math_physics_bridges_oracle("knot_tqft_jones_oracle", {"op": "chirality_compare"})
    r_knot_fig8 = tool_math_physics_bridges_oracle("knot_tqft_jones_oracle", {"op": "jones_polynomial", "preset": "figure_eight"})
    r_tqft = tool_math_physics_bridges_oracle("knot_tqft_jones_oracle", {"op": "su2_chern_simons_verlinde", "k": 3})

    checks = {
        "chern_weil_matrix_and_bpst_c2_eq_1": bool(
            r_cw_mat.get("ok") and r_cw_mat.get("verified")
            and r_cw_bpst.get("ok") and r_cw_bpst.get("verified") and r_cw_bpst.get("c2_integer") == 1
        ),
        "gauss_bonnet_genus2_and_ssh_index_eq_1": bool(
            r_cw_gb.get("ok") and r_cw_gb.get("verified") and r_cw_gb.get("euler_characteristic_exact") == -2
            and r_cw_ssh.get("ok") and r_cw_ssh.get("verified") and r_cw_ssh.get("bulk_winding_number") == 1
        ),
        "ricci_berger_perelman_and_ollivier_hierarchy": bool(
            r_rf_berger.get("ok") and r_rf_berger.get("verified")
            and r_rf_or.get("ok") and r_rf_or.get("verified")
            and r_rf_or.get("geometry_sign_hierarchy_verified") is True
        ),
        "hodge_dec_torus_betti_1_2_1_and_orthogonality": bool(
            r_dec.get("ok") and r_dec.get("verified")
            and r_dec.get("betti_numbers") == {"beta_0": 1, "beta_1": 2, "beta_2": 1}
            and r_dec.get("cochain_complex_d1_d0_eq_0") is True
        ),
        "e8_240_viazovska_lll_and_pslq_machin": bool(
            r_e8.get("ok") and r_e8.get("verified") and r_e8.get("kissing_number") == 240 and r_e8.get("gram_determinant") == 1
            and r_lll.get("ok") and r_lll.get("verified")
            and r_pslq.get("ok") and r_pslq.get("verified") and r_pslq.get("integer_relation") == [1, -4, 1]
        ),
        "gowers_quadratic_u3_eq_1_and_sidon_donoho_stark": bool(
            r_gow_q.get("ok") and r_gow_q.get("verified")
            and abs((r_gow_q.get("gowers_norms", {}).get("U3") or 0.0) - 1.0) < 1e-11
            and r_gow_s.get("ok") and r_gow_s.get("verified")
            and r_gow_s.get("subset_analysis", {}).get("is_sidon_B2_modular") is True
        ),
        "amari_pythagorean_quantum_bures_and_ryu_takayanagi_mmi": bool(
            r_ig_pyth.get("ok") and r_ig_pyth.get("verified")
            and r_ig_bures.get("ok") and r_ig_bures.get("verified")
            and r_ig_rt.get("ok") and r_ig_rt.get("verified")
            and r_ig_rt.get("inequalities", {}).get("monogamy_I3_le_0_verified") is True
        ),
        "jones_trefoil_chirality_fig8_and_su2_3_verlinde": bool(
            r_knot_chiral.get("ok") and r_knot_chiral.get("verified")
            and r_knot_chiral.get("chirality_proved_distinct") is True
            and r_knot_fig8.get("ok") and r_knot_fig8.get("verified")
            and r_knot_fig8.get("jones_polynomial") == "t^-2 - t^-1 + 1 - t + t^2"
            and r_tqft.get("ok") and r_tqft.get("verified")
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
            "bpst_c2": r_cw_bpst.get("c2_integer"),
            "ssh_winding_and_index": r_cw_ssh.get("bulk_winding_number"),
            "ollivier_K6_C8_tree": [
                r_rf_or.get("complete_K6_kappa"),
                r_rf_or.get("cycle_C8_kappa"),
                r_rf_or.get("tree_deg3_interior_kappa"),
            ],
            "torus_betti": r_dec.get("betti_numbers"),
            "e8_kissing_det_density": [
                r_e8.get("kissing_number"),
                r_e8.get("gram_determinant"),
                r_e8.get("sphere_packing_density"),
            ],
            "pslq_machin_rel": r_pslq.get("integer_relation"),
            "gowers_quad_U2_U3": [
                r_gow_q.get("gowers_norms", {}).get("U2_fourier"),
                r_gow_q.get("gowers_norms", {}).get("U3"),
            ],
            "rt_I3_mmi": r_ig_rt.get("inequalities", {}).get("monogamy_I3_value"),
            "trefoil_right_jones": r_knot_chiral.get("knot_a", {}).get("jones_polynomial"),
            "fig8_jones": r_knot_fig8.get("jones_polynomial"),
            "su2_3_verlinde_ok": r_tqft.get("verified"),
        },
    })


run_certification = run_canonical_demo


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=ORACLE_NAME,
        description=(
            "Wave 29A Tool #83: Deep Mathematical Physics, Topological/Geometric Bridges, "
            "Ricci Flow, Hodge DEC, E_8/LLL/PSLQ, Gowers Norms, Info Geometry/Holography & Knot/TQFT Oracle"
        ),
    )
    parser.add_argument("--certify", action="store_true", help="Run end-to-end certification across all 7 bridges.")
    parser.add_argument("--schema", action="store_true", help="Print the OpenAI function-calling tool schema as JSON.")
    parser.add_argument("--json", action="store_true", help="Emit strict-finite JSON output.")

    sub = parser.add_subparsers(dest="command", required=False)

    p_demo = sub.add_parser("demo", help="Run canonical verification suite across all 7 bridges.")
    p_demo.add_argument("--json", action="store_true", help="Emit strict-finite JSON output.")

    p_cert = sub.add_parser("certify", help="Alias for --certify.")
    p_cert.add_argument("--json", action="store_true", help="Emit strict-finite JSON output.")

    sub.add_parser("schema", help="Print the OpenAI function-calling tool schema as strict JSON.")

    p_run = sub.add_parser("run", help="Execute a single oracle call via mode/action and JSON params.")
    p_run.add_argument("--mode", "--action", dest="mode", required=True, type=str, help="Oracle mode/action name.")
    p_run.add_argument("--params", default="{}", type=str, help="JSON object string of action parameters.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.schema or args.command == "schema":
        print(json.dumps(get_openai_tool_schema(), indent=2, allow_nan=False))
        return 0

    if args.certify or args.command in ("demo", "certify"):
        res = run_canonical_demo()
        if args.json or args.certify or args.command == "certify":
            print(json.dumps(res, indent=2, allow_nan=False))
        else:
            s = res["summary"]
            print(
                f"[Wave 29A Tool #83 Math-Physics Bridges Oracle DEMO] "
                f"BPST_c2={s['bpst_c2']} SSH_nu={s['ssh_winding_and_index']} | "
                f"Ollivier(K6/C8/Tree)={[round(x, 3) for x in s['ollivier_K6_C8_tree']]} | "
                f"TorusBetti={list(s['torus_betti'].values())} | "
                f"E8_kiss={s['e8_kissing_det_density'][0]} det={s['e8_kissing_det_density'][1]} "
                f"Machin={s['pslq_machin_rel']} | "
                f"Gowers_U3={s['gowers_quad_U2_U3'][1]:.6f} | "
                f"RT_I3={s['rt_I3_mmi']} | "
                f"Trefoil={s['trefoil_right_jones']} Fig8={s['fig8_jones']} | "
                f"ALL_VERIFIED={res['all_verified']}"
            )
        return 0 if res.get("all_verified") else 1

    if args.command == "run":
        res = dispatch_math_physics_bridges_oracle({"mode": args.mode, "params": args.params})
        print(json.dumps(res, indent=2, allow_nan=False))
        return 0 if res.get("ok") else 1

    parser.print_help()
    return 2


__all__ = [
    "ORACLE_NAME",
    "ORACLE_VERSION",
    "TOOL_NUMBER",
    "SCHEMA_VERSION",
    "SUPPORTED_ACTIONS",
    "VALID_ACTIONS",
    "TOOL_SCHEMA",
    "OPENAI_TOOL_SCHEMA",
    "OPENAI_MATH_PHYSICS_BRIDGES_ORACLE_TOOL_SCHEMA",
    "MATH_PHYSICS_BRIDGES_ORACLE_TOOL_SCHEMA",
    "get_openai_tool_schema",
    "solve_chern_weil_index_oracle",
    "solve_ricci_flow_perelman_oracle",
    "solve_hodge_dec_cohomology_oracle",
    "solve_lattice_sphere_pslq_oracle",
    "solve_additive_combinatorics_gowers_oracle",
    "solve_info_geom_holography_oracle",
    "solve_knot_tqft_jones_oracle",
    "tool_math_physics_bridges_oracle",
    "dispatch_math_physics_bridges_oracle",
    "dispatch",
    "execute_tool",
    "run_math_physics_bridges_oracle",
    "run_tool",
    "run_canonical_demo",
    "run_certification",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
