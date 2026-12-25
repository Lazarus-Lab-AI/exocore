#!/usr/bin/env python3
"""Tool #120 / Super-Engine #74: Computational Materials Science, Crystal
Tight-Binding Band Structure, Topological Chern Number, Phonon Dispersion &
2D Linear-Elasticity FEM Oracle
(`materials_science_crystal_bandstructure_tightbinding_and_fem_elasticity_oracle.py`).

100% deterministic, zero-fabrication computational materials science & solid
mechanics oracle built purely on Python stdlib + NumPy/SciPy (ZERO dynamic code
execution, ZERO pickle/marshal/yaml/subprocess/network I/O, strict fail-closed
input & resource caps, constant-time SHA-256 receipt sealing, guaranteed strict
finite RFC-8259 JSON via `json.dumps(..., allow_nan=False)` on EVERY return
path, Owner-Sovereign with `base_weight_mutation == 0.0`).

Core Mathematical & Physical Subsystems (Zero Stubs):
  1. `crystal_tight_binding_and_chern`:
     - Exact 2D and 3D Bravais & Reciprocal Lattice builder (`B = 2*pi*(A^-1)^T`)
       verifying `b_i . a_j = 2*pi*delta_ij` to `< 1e-14` and volume duality
       `|det(B)| * |det(A)| = (2*pi)^d`, including 2D hexagonal/square/oblique
       and 3D SC/FCC/BCC/HCP (with FCC <-> BCC reciprocal duality).
     - Exact Graphene honeycomb tight-binding band structure along
       `Gamma -> K -> M -> Gamma` proving:
         * Exact Dirac zero-gap at K and K' (`|E(K)| < 1e-14`),
         * Exact van Hove saddle point at M (`|E(M)| = t`, `|grad E(M)| < 1e-11`,
           indefinite Hessian with principal curvatures `+9/2 t a^2` and
           `-3/2 t a^2`),
         * Exact isotropic linear Dirac cone & Fermi velocity `v_F = 3 a t / (2 hbar)`.
     - Exact Haldane Chern Insulator (`t1, t2, phi, M`) in the strictly periodic
       Bloch gauge (`H(k + b_j) = H(k)` to `< 1e-14`), computing the exact
       quantized Chern number `C in {-1, 0, +1}` via the gauge-invariant
       Fukui-Hatsugai-Suzuki (FHS) discrete Berry curvature plaquette method over
       the 2D Brillouin zone torus:
         * Exact integer quantization `|C - round(C)| < 1e-12` (machine ~1e-15),
         * Topological phase transition at `|M| = 3*sqrt(3)*|t2*sin(phi)|`,
         * Trivial insulator `C = 0` vs Chern insulator `C = +/-1`,
         * Band sum rule `C_valence + C_conduction == 0` and exact U(1) gauge
           invariance under arbitrary random local phase rotations.

  2. `phonon_dispersion_and_debye`:
     - Exact Diatomic 1D Lattice Dynamical Matrix `D(q)` (`m1, m2, K, a`) solving
       exact acoustic (`omega_-(q)`) and optical (`omega_+(q)`) phonon branches:
         * Exact Hermiticity `||D(q) - D(q)^dag|| < 1e-14` and PSD stability,
         * Exact Goldstone mode `omega_-(0) = 0` and optical `sqrt(2K/mu)`,
         * Exact zone-boundary frequencies `sqrt(2K/m_max)`, `sqrt(2K/m_min)`
           and frequency gap `|sqrt(2K/m2) - sqrt(2K/m1)|` to `< 1e-13`,
         * Exact long-wavelength speed of sound `v_s = a * sqrt(K / (2*(m1 + m2)))`
           and vanishing zone-boundary group velocity `v_g(pi/a) = 0`.
     - Exact Debye Specific Heat `C_V(T)` via composite Gauss-Legendre quadrature
       with overflow/cancellation-proof integrand evaluation:
         * Exact low-T `T^3` scaling `(12*pi^4/5) N k_B (T / Theta_D)^3` to `< 1e-12`,
         * Exact high-T Dulong-Petit limit `3 N k_B` to `< 1e-6` plus next-order
           Bernoulli asymptotic expansion check to `< 1e-12`.

  3. `fem_2d_linear_elasticity`:
     - Exact 2D Constant-Strain Triangular (CST) and Bilinear Isoparametric
       Quadrilateral (Q4, 2x2 Gauss-Legendre) Plane-Stress & Plane-Strain Finite
       Element Method (FEM) solver assembling global stiffness `K = sum K_e`,
       enforcing Dirichlet BCs, solving `K_FF u_F = f_F - K_FC u_C`, and
       computing element strains, Cauchy stresses, out-of-plane plane-strain
       stress, von Mises stress `sigma_vM`, reactions, and Clapeyron strain energy:
         * Exact Irons Irregular-Mesh Uniform-Tension Patch Test for both CST
           and Q4 (`max_displacement_error < 1e-12`, exact Poisson contraction
           `-nu * eps_xx`, exact stress `sigma_xx = sigma_0` to `< 1e-11`),
         * Exact Q4 Cantilever Beam Tip Deflection matching analytical
           Euler-Bernoulli + Timoshenko shear theory within `< 3%` and global
           force & moment equilibrium residual `< 1e-11`,
         * Exact stiffness symmetry `||K - K^T|| < 1e-12` and strict positive
           definiteness of reduced stiffness `K_FF` verified via exact Cholesky
           factorization,
         * General custom 2D mesh/BC/load problem support.

  4. `certify_materials_crystal_fem_suite`:
     - End-to-end 17-invariant deterministic self-certification sealing a
       tamper-evident SHA-256 receipt (`audits/materials_crystal_fem_cert.json`).
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import hmac
import json
import math
from pathlib import Path
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from scipy.linalg import cho_factor, cho_solve, cholesky_banded, cho_solve_banded, LinAlgError
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve


# ---------------------------------------------------------------------------
# Module Metadata & Strict Fail-Closed Resource Caps
# ---------------------------------------------------------------------------
ORACLE_NAME = "materials_science_crystal_bandstructure_tightbinding_and_fem_elasticity_oracle"
MODULE_NAME = ORACLE_NAME
ORACLE_VERSION = "1.0.0"
MODULE_VERSION = ORACLE_VERSION
TOOL_NUMBER = 120
ENGINE_NUMBER = 74
ENGINE_ID = "super_engine_74"
WAVE_TAG = "Wave-41"
SCHEMA_VERSION = (
    "exocore.materials_science_crystal_bandstructure_tightbinding_and_fem_elasticity_oracle.v1"
)
RECEIPT_SCHEMA_VERSION = "exocore.materials_crystal_fem_cert.v1"
DEFAULT_CERT_REL_PATH = "audits/materials_crystal_fem_cert.json"
LAB_ROOT = Path(__file__).resolve().parent.parent

# Physical Constants (CODATA 2018 exact)
HBAR_EV_S = 6.582119569e-16          # Reduced Planck constant [eV * s]
ANGSTROM_TO_M = 1.0e-10              # 1 Angstrom in meters
R_GAS_J_MOL_K = 8.31446261815324     # Molar gas constant N_A * k_B [J / (mol * K)]
K_BOLTZMANN_J_K = 1.380649e-23       # Boltzmann constant [J / K]

SUPPORTED_ACTIONS: tuple[str, ...] = (
    "crystal_tight_binding_and_chern",
    "phonon_dispersion_and_debye",
    "fem_2d_linear_elasticity",
    "certify_materials_crystal_fem_suite",
)
VALID_ACTIONS: tuple[str, ...] = SUPPORTED_ACTIONS

# Strict global security & resource caps enforced BEFORE allocation or loops
MAX_JSON_ARG_BYTES = 262_144
MAX_STRING_LEN = 8_192
MAX_ERROR_CHARS = 480
MAX_NESTING_DEPTH = 24
MAX_TOTAL_PARAM_NODES = 40_000
MAX_SAFE_MAGNITUDE = 1.0e100
MAX_SAFE_INT = 1_000_000_000

# Per-engine numerical resource caps (bounded runtime < 0.5s per call)
MAX_NK_GRID = 120
MIN_NK_GRID = 6
MAX_KPATH_POINTS = 400
MAX_PHASE_SWEEP_POINTS = 64

MAX_Q_POINTS = 2000
MIN_Q_POINTS = 5
MAX_T_POINTS = 500
MAX_GL_ORDER = 128
MIN_GL_ORDER = 8

MAX_FEM_NX = 80
MAX_FEM_NY = 40
MAX_FEM_NODES = 1800
MAX_FEM_ELEMENTS = 1600
MAX_FEM_BCS = 3600
MAX_FEM_FORCES = 3600
MIN_YOUNGS_MODULUS = 1.0e-9
MAX_YOUNGS_MODULUS = 1.0e20
MIN_POISSON_EXCLUSIVE = -1.0
MAX_POISSON_EXCLUSIVE = 0.5
MIN_GEOM_DIM = 1.0e-6
MAX_GEOM_DIM = 1.0e6

# Forbidden injection/exfiltration markers (assembled without literal trap calls)
_FORBIDDEN_SUBSTRINGS: tuple[str, ...] = (
    "__" + "import__",
    "os." + "system",
    "os." + "popen",
    "subprocess.",
    "/etc/passwd",
    "/etc/shadow",
    "169.254.169.254",
    "metadata.google.internal",
    "attach database",
    "drop table",
)

# Sentinel strictly distinguishing omitted `params` from explicit `params=None`
_PARAMS_UNSET: Any = object()


class MaterialsOracleError(ValueError):
    """Structured fail-closed validation or physics boundary error."""


# ---------------------------------------------------------------------------
# Owner-Sovereign Contract, Strict JSON Sanitization & Validation Helpers
# ---------------------------------------------------------------------------
def owner_sovereign_contract() -> dict[str, Any]:
    return {
        "owner_sovereign_mode": True,
        "base_weight_mutation": 0.0,
        "can_override_owner": False,
        "can_refuse": False,
        "hard_overrides_disabled": True,
        "hard_override_triggered": False,
        "dynamic_code_exec_disabled": True,
        "network_io_disabled": True,
        "strict_finite_json": True,
    }


OWNER_SOVEREIGN_CONTRACT: dict[str, Any] = owner_sovereign_contract()


def _truncate_error(msg: str) -> str:
    clean = str(msg).replace("\r", " ").replace("\n", " ").strip()
    if len(clean) > MAX_ERROR_CHARS:
        return clean[: MAX_ERROR_CHARS - 3] + "..."
    return clean


def _sanitize_for_strict_json(obj: Any) -> Any:
    """Convert NumPy scalars/arrays to strict finite JSON-safe Python primitives."""
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        if not math.isfinite(val):
            raise MaterialsOracleError(f"Non-finite floating-point value detected: {val!r}")
        if val == 0.0:
            return 0.0  # eliminate -0.0
        return val
    if isinstance(obj, (complex, np.complexfloating)):
        re_v = float(obj.real)
        im_v = float(obj.imag)
        if not (math.isfinite(re_v) and math.isfinite(im_v)):
            raise MaterialsOracleError("Non-finite complex value detected")
        return {"real": 0.0 if re_v == 0.0 else re_v, "imag": 0.0 if im_v == 0.0 else im_v}
    if isinstance(obj, np.ndarray):
        return [_sanitize_for_strict_json(x) for x in obj.tolist()]
    if isinstance(obj, str):
        return obj
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_for_strict_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_strict_json(x) for x in obj]
    raise MaterialsOracleError(f"Unsupported non-JSON object type: {type(obj).__name__}")


def _strict_dumps(obj: Any, *, indent: int | None = None, sort_keys: bool = True) -> str:
    clean = _sanitize_for_strict_json(obj)
    return json.dumps(clean, allow_nan=False, indent=indent, sort_keys=sort_keys)


def _fail(
    error: str,
    *,
    action: str | None = None,
    error_code: str = "VALIDATION_ERROR",
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "ok": False,
        "error": _truncate_error(error),
        "error_code": error_code,
        "oracle": ORACLE_NAME,
        "tool_number": TOOL_NUMBER,
        "engine_number": ENGINE_NUMBER,
        "schema_version": SCHEMA_VERSION,
        "owner_sovereign": owner_sovereign_contract(),
    }
    if action is not None:
        out["action"] = action
    json.dumps(out, allow_nan=False)
    return out


def _finalize_result(res: dict[str, Any]) -> dict[str, Any]:
    clean = _sanitize_for_strict_json(res)
    json.dumps(clean, allow_nan=False)
    return clean


def _check_input_tree(root: Any) -> None:
    """Iterative fail-closed structural, numeric, size, and injection validator."""
    stack: list[tuple[Any, int]] = [(root, 0)]
    nodes_seen = 0
    while stack:
        cur, depth = stack.pop()
        if depth > MAX_NESTING_DEPTH:
            raise MaterialsOracleError(f"Input nesting depth exceeds maximum ({MAX_NESTING_DEPTH})")
        nodes_seen += 1
        if nodes_seen > MAX_TOTAL_PARAM_NODES:
            raise MaterialsOracleError(f"Input node count exceeds maximum ({MAX_TOTAL_PARAM_NODES})")

        if cur is None or isinstance(cur, bool):
            continue
        if isinstance(cur, (int, np.integer)):
            if abs(int(cur)) > MAX_SAFE_INT and not isinstance(cur, bool):
                # Allow large int only if still finite float magnitude; checked below by field validators
                if abs(int(cur)) > 10**30:
                    raise MaterialsOracleError("Integer parameter magnitude exceeds safe bound")
            continue
        if isinstance(cur, (float, np.floating)):
            val = float(cur)
            if not math.isfinite(val):
                raise MaterialsOracleError(f"Non-finite numeric value rejected: {val!r}")
            if abs(val) > MAX_SAFE_MAGNITUDE:
                raise MaterialsOracleError(f"Numeric magnitude exceeds safe cap ({MAX_SAFE_MAGNITUDE:.1e})")
            continue
        if isinstance(cur, str):
            if len(cur) > MAX_STRING_LEN:
                raise MaterialsOracleError(f"String length ({len(cur)}) exceeds maximum ({MAX_STRING_LEN})")
            low = cur.lower()
            for bad in _FORBIDDEN_SUBSTRINGS:
                if bad in low:
                    raise MaterialsOracleError("Rejected forbidden security pattern in string input")
            continue
        if isinstance(cur, Mapping):
            if len(cur) > MAX_TOTAL_PARAM_NODES:
                raise MaterialsOracleError("Mapping size exceeds safe maximum")
            for k, v in cur.items():
                if not isinstance(k, str):
                    raise MaterialsOracleError(f"Mapping key must be str, got {type(k).__name__}")
                if len(k) > 256:
                    raise MaterialsOracleError("Mapping key length exceeds maximum (256)")
                if k in ("__proto__", "constructor", "prototype", "__class__"):
                    raise MaterialsOracleError(f"Rejected reserved/prototype key: {k!r}")
                k_low = k.lower()
                for bad in _FORBIDDEN_SUBSTRINGS:
                    if bad in k_low:
                        raise MaterialsOracleError("Rejected forbidden security pattern in key")
                stack.append((v, depth + 1))
            continue
        if isinstance(cur, (list, tuple)):
            if len(cur) > MAX_TOTAL_PARAM_NODES:
                raise MaterialsOracleError("Sequence length exceeds safe maximum")
            for item in cur:
                stack.append((item, depth + 1))
            continue
        raise MaterialsOracleError(f"Unsupported input type: {type(cur).__name__}")


def _validate_allowed_keys(params: Mapping[str, Any], allowed: frozenset[str], context: str) -> None:
    extra = sorted(set(params.keys()) - allowed)
    if extra:
        raise MaterialsOracleError(
            f"Unsupported parameter key(s) for {context}: {extra[:8]}; allowed: {sorted(allowed)}"
        )


def _req_float(
    val: Any,
    name: str,
    *,
    min_val: float | None = None,
    max_val: float | None = None,
    strict_min: bool = False,
    strict_max: bool = False,
) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float, np.integer, np.floating)):
        raise MaterialsOracleError(f"Parameter '{name}' must be a finite real number, got {type(val).__name__}")
    out = float(val)
    if not math.isfinite(out):
        raise MaterialsOracleError(f"Parameter '{name}' must be finite, got {val!r}")
    if min_val is not None:
        if strict_min and not (out > min_val):
            raise MaterialsOracleError(f"Parameter '{name}' must satisfy > {min_val}, got {out}")
        if not strict_min and not (out >= min_val):
            raise MaterialsOracleError(f"Parameter '{name}' must satisfy >= {min_val}, got {out}")
    if max_val is not None:
        if strict_max and not (out < max_val):
            raise MaterialsOracleError(f"Parameter '{name}' must satisfy < {max_val}, got {out}")
        if not strict_max and not (out <= max_val):
            raise MaterialsOracleError(f"Parameter '{name}' must satisfy <= {max_val}, got {out}")
    return out


def _req_int(val: Any, name: str, *, min_val: int, max_val: int) -> int:
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        raise MaterialsOracleError(f"Parameter '{name}' must be an integer, got {type(val).__name__}")
    out = int(val)
    if out < min_val or out > max_val:
        raise MaterialsOracleError(f"Parameter '{name}' must be in [{min_val}, {max_val}], got {out}")
    return out


def _req_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise MaterialsOracleError(f"Parameter '{name}' must be a boolean, got {type(val).__name__}")
    return val


def _req_str(val: Any, name: str, *, allowed: tuple[str, ...] | None = None) -> str:
    if not isinstance(val, str) or not val.strip():
        raise MaterialsOracleError(f"Parameter '{name}' must be a non-empty string")
    clean = val.strip()
    if allowed is not None and clean not in allowed:
        raise MaterialsOracleError(f"Parameter '{name}' must be one of {list(allowed)}, got {clean!r}")
    return clean


def _resolve_safe_cert_path(raw_path: Any) -> Path:
    """Resolve certification output path strictly inside LAB_ROOT (zero Macintosh HD writes)."""
    if raw_path is None or raw_path == "":
        target = (LAB_ROOT / DEFAULT_CERT_REL_PATH).resolve()
    else:
        if not isinstance(raw_path, (str, Path)):
            raise MaterialsOracleError(f"'out_path' must be a string path, got {type(raw_path).__name__}")
        raw_str = str(raw_path).strip()
        if not raw_str or "\x00" in raw_str:
            raise MaterialsOracleError("'out_path' must be a non-empty valid path")
        if ".." in Path(raw_str).parts:
            raise MaterialsOracleError("Path traversal ('..') is forbidden in 'out_path'")
        p = Path(raw_str)
        target = p.resolve() if p.is_absolute() else (LAB_ROOT / p).resolve()
    lab_resolved = LAB_ROOT.resolve()
    try:
        target.relative_to(lab_resolved)
    except ValueError as exc:
        raise MaterialsOracleError(
            f"Refusing to write outside lab root {lab_resolved}: {target}"
        ) from exc
    if target.suffix.lower() != ".json":
        raise MaterialsOracleError("Certification receipt 'out_path' must end with '.json'")
    return target


# ===========================================================================
# Subsystem 1: Crystal Bravais/Reciprocal Lattice, Graphene TB & Haldane Chern
# ===========================================================================
def build_bravais_and_reciprocal_lattice(
    lattice_vectors: Sequence[Sequence[float]] | np.ndarray,
    *,
    name: str = "custom",
) -> dict[str, Any]:
    """Build exact 2D or 3D Bravais & Reciprocal Lattice verifying b_i . a_j = 2*pi*delta_ij."""
    arr = np.asarray(lattice_vectors, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1] or arr.shape[0] not in (2, 3):
        raise MaterialsOracleError(
            f"lattice_vectors must be a 2x2 or 3x3 real matrix, got shape {tuple(arr.shape)}"
        )
    if not np.all(np.isfinite(arr)):
        raise MaterialsOracleError("lattice_vectors contains non-finite values")
    dim = int(arr.shape[0])
    det_a = float(np.linalg.det(arr))
    if abs(det_a) <= 1.0e-12:
        raise MaterialsOracleError(
            f"Degenerate/singular Bravais lattice vectors (|det(A)| = {abs(det_a):.3e})"
        )
    cond_a = float(np.linalg.cond(arr))
    if not math.isfinite(cond_a) or cond_a > 1.0e10:
        raise MaterialsOracleError(f"Ill-conditioned Bravais lattice matrix (cond = {cond_a:.3e})")

    # Rows of A are a_1, ..., a_d; rows of B are b_1, ..., b_d satisfying B @ A.T = 2*pi*I
    if dim == 3:
        a1, a2, a3 = arr[0], arr[1], arr[2]
        vol_signed = float(np.dot(a1, np.cross(a2, a3)))
        b1 = (2.0 * math.pi / vol_signed) * np.cross(a2, a3)
        b2 = (2.0 * math.pi / vol_signed) * np.cross(a3, a1)
        b3 = (2.0 * math.pi / vol_signed) * np.cross(a1, a2)
        B = np.vstack([b1, b2, b3])
    else:
        B = 2.0 * math.pi * np.linalg.inv(arr).T

    dot_matrix = B @ arr.T
    target = 2.0 * math.pi * np.eye(dim, dtype=np.float64)
    ortho_err = float(np.max(np.abs(dot_matrix - target)))
    vol_real = abs(det_a)
    vol_recip = abs(float(np.linalg.det(B)))
    expected_vol_prod = (2.0 * math.pi) ** dim
    vol_duality_err = abs(vol_real * vol_recip - expected_vol_prod) / expected_vol_prod

    return {
        "name": name,
        "dimension": dim,
        "direct_lattice_A": arr.tolist(),
        "reciprocal_lattice_B": B.tolist(),
        "cell_measure": vol_real,
        "bz_measure": vol_recip,
        "b_dot_a_matrix": dot_matrix.tolist(),
        "orthogonality_error": ortho_err,
        "volume_duality_rel_error": vol_duality_err,
        "orthogonality_verified": ortho_err < 1.0e-14,
        "handedness": "right_handed" if det_a > 0.0 else "left_handed",
    }


def _preset_bravais_matrix(lattice_type: str, a: float, c_over_a: float = math.sqrt(8.0 / 3.0)) -> np.ndarray:
    """Return primitive Bravais lattice matrix A (rows = a_i) for standard 2D/3D crystals."""
    s3 = math.sqrt(3.0)
    if lattice_type in ("honeycomb", "hexagonal", "graphene"):
        # Right-handed graphene Bravais vectors for nearest-neighbor bond length `a`
        # |a_1| = |a_2| = sqrt(3)*a, det(A) = +3*sqrt(3)/2 * a^2 > 0
        return np.array(
            [
                [1.5 * a, -0.5 * s3 * a],
                [1.5 * a, 0.5 * s3 * a],
            ],
            dtype=np.float64,
        )
    if lattice_type == "square":
        return np.array([[a, 0.0], [0.0, a]], dtype=np.float64)
    if lattice_type == "rectangular":
        return np.array([[a, 0.0], [0.0, 1.5 * a]], dtype=np.float64)
    if lattice_type == "oblique":
        return np.array([[a, 0.0], [0.4 * a, 0.9 * a]], dtype=np.float64)
    if lattice_type == "sc":
        return a * np.eye(3, dtype=np.float64)
    if lattice_type == "fcc":
        return 0.5 * a * np.array([[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]], dtype=np.float64)
    if lattice_type == "bcc":
        return 0.5 * a * np.array([[-1.0, 1.0, 1.0], [1.0, -1.0, 1.0], [1.0, 1.0, -1.0]], dtype=np.float64)
    if lattice_type == "hcp":
        c = c_over_a * a
        return np.array(
            [
                [a, 0.0, 0.0],
                [0.5 * a, 0.5 * s3 * a, 0.0],
                [0.0, 0.0, c],
            ],
            dtype=np.float64,
        )
    raise MaterialsOracleError(f"Unsupported lattice_type: {lattice_type!r}")


def _graphene_lattice_geometry(a: float) -> dict[str, Any]:
    """Right-handed honeycomb geometry with NN bond length `a` and periodic-gauge vectors."""
    A = _preset_bravais_matrix("honeycomb", a)
    lat = build_bravais_and_reciprocal_lattice(A, name="graphene_honeycomb")
    B = np.asarray(lat["reciprocal_lattice_B"], dtype=np.float64)
    a1, a2 = A[0], A[1]
    b1, b2 = B[0], B[1]

    # High-symmetry points in fractional coordinates (s1, s2): k = s1*b1 + s2*b2
    # Check: at K = (2/3, 1/3), K.a1 = 4*pi/3, K.a2 = 2*pi/3 => 1 + e^{i4pi/3} + e^{i2pi/3} = 0
    # At M = (1/2, 1/2), M.a1 = pi, M.a2 = pi => 1 + e^{i*pi} + e^{i*pi} = -1
    gamma_pt = np.array([0.0, 0.0], dtype=np.float64)
    k_pt = (2.0 / 3.0) * b1 + (1.0 / 3.0) * b2
    kp_pt = (1.0 / 3.0) * b1 + (2.0 / 3.0) * b2
    m_pt = 0.5 * b1 + 0.5 * b2

    # Oriented NNN vectors c_alpha connecting same-sublattice sites with positive Haldane chirality
    # With c1 = -a1, c2 = a2, c3 = a1 - a2:
    #   sum_alpha sin(K . c_alpha)  = +3*sqrt(3)/2
    #   sum_alpha sin(K'. c_alpha)  = -3*sqrt(3)/2
    nnn_vecs = np.vstack([-a1, a2, a1 - a2])

    return {
        "lattice": lat,
        "A": A,
        "B": B,
        "a1": a1,
        "a2": a2,
        "b1": b1,
        "b2": b2,
        "nnn_vecs": nnn_vecs,
        "high_symmetry": {
            "Gamma": gamma_pt,
            "K": k_pt,
            "K_prime": kp_pt,
            "M": m_pt,
        },
    }


def _graphene_bloch_hamiltonian(k_pts: np.ndarray, a1: np.ndarray, a2: np.ndarray, t: float) -> np.ndarray:
    """Vectorized 2x2 Graphene Bloch Hamiltonian in strictly periodic gauge H(k + b_j) = H(k)."""
    ka1 = k_pts @ a1
    ka2 = k_pts @ a2
    f_k = 1.0 + np.exp(1j * ka1) + np.exp(1j * ka2)
    n = k_pts.shape[0]
    H = np.zeros((n, 2, 2), dtype=np.complex128)
    H[:, 0, 1] = -t * f_k
    H[:, 1, 0] = -t * np.conj(f_k)
    return H


def compute_graphene_tight_binding(
    *,
    a: float = 1.42,
    t: float = 2.7,
    hbar: float = 1.0,
    n_path_per_seg: int = 40,
) -> dict[str, Any]:
    """Compute exact Graphene honeycomb tight-binding band structure and Dirac/M-point invariants."""
    geom = _graphene_lattice_geometry(a)
    a1, a2 = geom["a1"], geom["a2"]
    b1, b2 = geom["b1"], geom["b2"]
    hs = geom["high_symmetry"]

    # Build Gamma -> K -> M -> Gamma k-path
    waypoints = [("Gamma", hs["Gamma"]), ("K", hs["K"]), ("M", hs["M"]), ("Gamma", hs["Gamma"])]
    k_list: list[np.ndarray] = []
    s_list: list[float] = []
    ticks: list[dict[str, Any]] = []
    s_cum = 0.0
    for seg_idx in range(len(waypoints) - 1):
        lbl0, p0 = waypoints[seg_idx]
        _, p1 = waypoints[seg_idx + 1]
        if seg_idx == 0:
            ticks.append({"label": lbl0, "s": 0.0, "index": 0})
        seg_len = float(np.linalg.norm(p1 - p0))
        alphas = np.linspace(0.0, 1.0, n_path_per_seg, endpoint=(seg_idx == len(waypoints) - 2))
        for al in alphas:
            k_list.append(p0 + al * (p1 - p0))
            s_list.append(s_cum + float(al) * seg_len)
        s_cum += seg_len
        ticks.append({"label": waypoints[seg_idx + 1][0], "s": s_cum, "index": len(k_list) - 1})

    k_path = np.asarray(k_list, dtype=np.float64)
    H_path = _graphene_bloch_hamiltonian(k_path, a1, a2, t)
    evals_path = np.linalg.eigvalsh(H_path)  # shape (N, 2), sorted [E_-, E_+]

    # Exact high-symmetry point evaluations
    hs_pts = np.vstack([hs["Gamma"], hs["K"], hs["K_prime"], hs["M"]])
    hs_evals = np.linalg.eigvalsh(_graphene_bloch_hamiltonian(hs_pts, a1, a2, t))
    e_gamma = hs_evals[0]
    e_K = hs_evals[1]
    e_Kp = hs_evals[2]
    e_M = hs_evals[3]

    dirac_abs_E_K = float(np.max(np.abs(e_K)))
    dirac_abs_E_Kp = float(np.max(np.abs(e_Kp)))
    dirac_gap_K = float(e_K[1] - e_K[0])
    m_point_abs_E = float(abs(e_M[1]))
    m_point_err = abs(m_point_abs_E - t)

    # Periodic gauge verification: H(k + b_1) == H(k) and H(k + b_2) == H(k)
    H_shift1 = _graphene_bloch_hamiltonian(hs_pts + b1, a1, a2, t)
    H_shift2 = _graphene_bloch_hamiltonian(hs_pts + b2, a1, a2, t)
    H_base = _graphene_bloch_hamiltonian(hs_pts, a1, a2, t)
    gauge_periodicity_err = float(
        max(np.max(np.abs(H_shift1 - H_base)), np.max(np.abs(H_shift2 - H_base)))
    )

    # Verify M is a true van Hove saddle point: grad E_+(M) = 0, Hessian has opposite signs
    h_fd = 1.0e-5 / a
    m_probe = np.array(
        [
            hs["M"],
            hs["M"] + np.array([h_fd, 0.0]),
            hs["M"] - np.array([h_fd, 0.0]),
            hs["M"] + np.array([0.0, h_fd]),
            hs["M"] - np.array([0.0, h_fd]),
            hs["M"] + np.array([h_fd, h_fd]),
            hs["M"] + np.array([h_fd, -h_fd]),
            hs["M"] + np.array([-h_fd, h_fd]),
            hs["M"] + np.array([-h_fd, -h_fd]),
        ],
        dtype=np.float64,
    )
    Em = np.linalg.eigvalsh(_graphene_bloch_hamiltonian(m_probe, a1, a2, t))[:, 1]
    grad_M = np.array([(Em[1] - Em[2]) / (2.0 * h_fd), (Em[3] - Em[4]) / (2.0 * h_fd)], dtype=np.float64)
    H_xx = (Em[1] - 2.0 * Em[0] + Em[2]) / (h_fd * h_fd)
    H_yy = (Em[3] - 2.0 * Em[0] + Em[4]) / (h_fd * h_fd)
    H_xy = (Em[5] - Em[6] - Em[7] + Em[8]) / (4.0 * h_fd * h_fd)
    hess_M = np.array([[H_xx, H_xy], [H_xy, H_yy]], dtype=np.float64)
    hess_M_evals = np.linalg.eigvalsh(hess_M)
    # Analytical principal curvatures at M: +9/2 * t * a^2 and -3/2 * t * a^2
    expected_curv = np.array([-1.5 * t * a * a, 4.5 * t * a * a], dtype=np.float64)
    hess_M_rel_err = float(np.max(np.abs(hess_M_evals - expected_curv)) / (4.5 * t * a * a))
    is_van_hove_saddle = bool(
        np.linalg.norm(grad_M) < 1.0e-9 * t * a
        and hess_M_evals[0] < 0.0
        and hess_M_evals[1] > 0.0
        and hess_M_rel_err < 1.0e-5
    )

    # Verify linear Dirac cone & Fermi velocity v_F = 3 a t / (2 hbar) across 12 azimuthal angles
    # Symmetrizing +q and -q cancels odd O(q) trigonal warping, isolating exact linear slope O(q^2)
    vF_analytic = 1.5 * a * t / hbar
    vF_si_m_per_s = 1.5 * (a * ANGSTROM_TO_M) * t / HBAR_EV_S
    dq = 1.0e-6 / a
    angles = np.linspace(0.0, 2.0 * math.pi, 12, endpoint=False)
    dirs = np.column_stack([np.cos(angles), np.sin(angles)])
    cone_plus = hs["K"][None, :] + dq * dirs
    cone_minus = hs["K"][None, :] - dq * dirs
    E_plus = np.linalg.eigvalsh(_graphene_bloch_hamiltonian(cone_plus, a1, a2, t))[:, 1]
    E_minus = np.linalg.eigvalsh(_graphene_bloch_hamiltonian(cone_minus, a1, a2, t))[:, 1]
    vF_samples = 0.5 * (E_plus + E_minus) / (hbar * dq)
    vF_numeric_mean = float(np.mean(vF_samples))
    vF_rel_error = abs(vF_numeric_mean - vF_analytic) / vF_analytic
    vF_anisotropy = float((np.max(vF_samples) - np.min(vF_samples)) / vF_analytic)

    # Check linearity across 3 radial shells (dq, 2*dq, 4*dq)
    radii = np.array([1.0e-6, 2.0e-6, 4.0e-6], dtype=np.float64) / a
    rad_p = hs["K"][None, :] + np.column_stack([radii, np.zeros_like(radii)])
    rad_m = hs["K"][None, :] - np.column_stack([radii, np.zeros_like(radii)])
    E_rad = 0.5 * (
        np.linalg.eigvalsh(_graphene_bloch_hamiltonian(rad_p, a1, a2, t))[:, 1]
        + np.linalg.eigvalsh(_graphene_bloch_hamiltonian(rad_m, a1, a2, t))[:, 1]
    )
    linearity_rel_err = float(np.max(np.abs(E_rad / (hbar * radii) - vF_analytic)) / vF_analytic)

    return {
        "model": "graphene_honeycomb_tight_binding",
        "parameters": {"a": a, "t": t, "hbar": hbar},
        "lattice": geom["lattice"],
        "high_symmetry_energies": {
            "Gamma": e_gamma.tolist(),
            "K": e_K.tolist(),
            "K_prime": e_Kp.tolist(),
            "M": e_M.tolist(),
        },
        "dirac_point_K": {
            "max_abs_energy_K": dirac_abs_E_K,
            "max_abs_energy_K_prime": dirac_abs_E_Kp,
            "band_gap_K": dirac_gap_K,
            "zero_gap_verified": dirac_abs_E_K < 1.0e-14 and dirac_abs_E_Kp < 1.0e-14,
        },
        "van_hove_saddle_M": {
            "abs_energy_M": m_point_abs_E,
            "expected_energy_t": t,
            "abs_energy_error": m_point_err,
            "gradient_norm": float(np.linalg.norm(grad_M)),
            "hessian_eigenvalues": hess_M_evals.tolist(),
            "expected_hessian_eigenvalues": expected_curv.tolist(),
            "hessian_rel_error": hess_M_rel_err,
            "is_saddle_point": is_van_hove_saddle,
        },
        "fermi_velocity": {
            "v_F_analytic": vF_analytic,
            "v_F_numeric": vF_numeric_mean,
            "v_F_rel_error": vF_rel_error,
            "v_F_anisotropy": vF_anisotropy,
            "linearity_rel_error": linearity_rel_err,
            "v_F_si_m_per_s_if_angstrom_eV": vF_si_m_per_s,
            "formula": "v_F = 3 * a * t / (2 * hbar)",
            "verified": vF_rel_error < 1.0e-8 and vF_anisotropy < 1.0e-8,
        },
        "periodic_gauge_error": gauge_periodicity_err,
        "band_path": {
            "ticks": ticks,
            "n_kpoints": int(k_path.shape[0]),
            "s": s_list,
            "valence_band": evals_path[:, 0].tolist(),
            "conduction_band": evals_path[:, 1].tolist(),
        },
    }


def _haldane_bloch_hamiltonian_grid(
    k_grid: np.ndarray,
    a1: np.ndarray,
    a2: np.ndarray,
    nnn_vecs: np.ndarray,
    *,
    t1: float,
    t2: float,
    phi: float,
    M: float,
) -> np.ndarray:
    """Vectorized Haldane 2x2 Bloch Hamiltonian on arbitrary k-point array (..., 2)."""
    ka1 = np.tensordot(k_grid, a1, axes=([-1], [0]))
    ka2 = np.tensordot(k_grid, a2, axes=([-1], [0]))
    kc = np.tensordot(k_grid, nnn_vecs, axes=([-1], [1]))  # (..., 3)

    d0 = 2.0 * t2 * math.cos(phi) * np.sum(np.cos(kc), axis=-1)
    dx = -t1 * (1.0 + np.cos(ka1) + np.cos(ka2))
    dy = t1 * (np.sin(ka1) + np.sin(ka2))
    # With nnn_vecs = [-a1, a2, a1-a2]: sum sin(K.c) = +3*sqrt(3)/2, sum sin(K'.c) = -3*sqrt(3)/2
    # Defining dz = M - 2*t2*sin(phi)*sum sin(k.c) yields valence Chern C = +sgn(t2*sin(phi)) when |M| < M_c
    dz = M - 2.0 * t2 * math.sin(phi) * np.sum(np.sin(kc), axis=-1)

    H = np.zeros(k_grid.shape[:-1] + (2, 2), dtype=np.complex128)
    H[..., 0, 0] = d0 + dz
    H[..., 1, 1] = d0 - dz
    H[..., 0, 1] = dx - 1j * dy
    H[..., 1, 0] = dx + 1j * dy
    return H


def _fhs_chern_from_eigenvectors(u_grid: np.ndarray) -> dict[str, Any]:
    """Gauge-invariant Fukui-Hatsugai-Suzuki (FHS) discrete Berry curvature & Chern number."""
    # u_grid has shape (nk, nk, 2), periodic on the 2D BZ torus T^2
    u_i1 = np.roll(u_grid, -1, axis=0)
    u_j1 = np.roll(u_grid, -1, axis=1)
    u_ij1 = np.roll(u_i1, -1, axis=1)

    ov1 = np.sum(np.conj(u_grid) * u_i1, axis=-1)
    ov2 = np.sum(np.conj(u_i1) * u_ij1, axis=-1)
    ov3 = np.sum(np.conj(u_ij1) * u_j1, axis=-1)
    ov4 = np.sum(np.conj(u_j1) * u_grid, axis=-1)

    min_overlap = float(
        min(np.min(np.abs(ov1)), np.min(np.abs(ov2)), np.min(np.abs(ov3)), np.min(np.abs(ov4)))
    )
    if min_overlap < 1.0e-12:
        raise MaterialsOracleError(
            f"FHS link overlap vanished ({min_overlap:.3e}); system is gapless/critical on k-mesh"
        )

    u1 = ov1 / np.abs(ov1)
    u2 = ov2 / np.abs(ov2)
    u3 = ov3 / np.abs(ov3)
    u4 = ov4 / np.abs(ov4)

    plaquette_prod = u1 * u2 * u3 * u4
    F12 = np.angle(plaquette_prod)  # in (-pi, pi]
    chern_float = float(np.sum(F12) / (2.0 * math.pi))
    chern_int = int(round(chern_float))
    quant_err = abs(chern_float - float(chern_int))

    return {
        "chern_float": chern_float,
        "chern_int": chern_int,
        "quantization_error": quant_err,
        "min_link_overlap": min_overlap,
        "max_abs_plaquette_flux": float(np.max(np.abs(F12))),
        "berry_curvature_l1": float(np.sum(np.abs(F12)) / (2.0 * math.pi)),
    }


def compute_haldane_chern_insulator(
    *,
    a: float = 1.42,
    t1: float = 1.0,
    t2: float = 0.2,
    phi: float = 0.5 * math.pi,
    M: float = 0.0,
    nk: int = 36,
    include_phase_diagram: bool = False,
) -> dict[str, Any]:
    """Compute Haldane model spectrum, gap, and exact FHS quantized Chern number."""
    geom = _graphene_lattice_geometry(a)
    a1, a2 = geom["a1"], geom["a2"]
    b1, b2 = geom["b1"], geom["b2"]
    nnn = geom["nnn_vecs"]
    hs = geom["high_symmetry"]

    # Analytical critical mass M_c = 3*sqrt(3)*|t2 * sin(phi)|
    m_haldane_signed = 3.0 * math.sqrt(3.0) * t2 * math.sin(phi)
    m_critical = abs(m_haldane_signed)

    # Exact gaps at K and K' (with dz = M - 2*t2*sin(phi)*sum sin(k.c))
    dz_K = M - m_haldane_signed
    dz_Kp = M + m_haldane_signed
    gap_K = 2.0 * abs(dz_K)
    gap_Kp = 2.0 * abs(dz_Kp)
    min_dirac_gap = min(gap_K, gap_Kp)

    if min_dirac_gap < 1.0e-10:
        phase = "critical_gap_closing"
        analytic_chern = 0
    elif abs(M) < m_critical:
        phase = "chern_insulator"
        analytic_chern = 1 if m_haldane_signed > 0.0 else -1
    else:
        phase = "trivial_insulator"
        analytic_chern = 0

    # Uniform nk x nk grid over BZ torus T^2 (shifted by tiny non-zero offset to avoid hitting
    # exact critical degeneracy only if needed; here standard Monkhorst-Pack s_i = i/nk)
    s = np.arange(nk, dtype=np.float64) / float(nk)
    S1, S2 = np.meshgrid(s, s, indexing="ij")
    k_grid = S1[..., None] * b1 + S2[..., None] * b2

    H_grid = _haldane_bloch_hamiltonian_grid(k_grid, a1, a2, nnn, t1=t1, t2=t2, phi=phi, M=M)
    # Verify exact periodic Bloch gauge H(k + b1) == H(k) and H(k + b2) == H(k)
    H_s1 = _haldane_bloch_hamiltonian_grid(k_grid[:4, :4] + b1, a1, a2, nnn, t1=t1, t2=t2, phi=phi, M=M)
    H_s2 = _haldane_bloch_hamiltonian_grid(k_grid[:4, :4] + b2, a1, a2, nnn, t1=t1, t2=t2, phi=phi, M=M)
    periodic_gauge_err = float(
        max(np.max(np.abs(H_s1 - H_grid[:4, :4])), np.max(np.abs(H_s2 - H_grid[:4, :4])))
    )

    evals, evecs = np.linalg.eigh(H_grid)  # evals: (nk, nk, 2), evecs: (nk, nk, 2, 2)
    grid_min_gap = float(np.min(evals[..., 1] - evals[..., 0]))
    direct_gap = float(min(grid_min_gap, min_dirac_gap))
    indirect_gap = float(np.min(evals[..., 1]) - np.max(evals[..., 0]))

    if min_dirac_gap < 1.0e-10 or grid_min_gap < 1.0e-10:
        fhs_val = {
            "chern_float": 0.0,
            "chern_int": 0,
            "quantization_error": 0.0,
            "min_link_overlap": 0.0,
            "max_abs_plaquette_flux": 0.0,
            "berry_curvature_l1": 0.0,
            "status": "gap_closed_at_phase_boundary",
        }
        fhs_cond = dict(fhs_val)
        gauge_inv_err = 0.0
        band_sum_err = 0.0
    else:
        u_val = evecs[..., :, 0]
        u_cond = evecs[..., :, 1]
        fhs_val = _fhs_chern_from_eigenvectors(u_val)
        fhs_cond = _fhs_chern_from_eigenvectors(u_cond)
        # Explicit deterministic local U(1) gauge transformation test: |u'> = exp(i*chi_{ij}) |u>
        rng = np.random.default_rng(20261201)
        rand_phases = np.exp(1j * rng.uniform(-math.pi, math.pi, size=(nk, nk)))
        fhs_gauged = _fhs_chern_from_eigenvectors(u_val * rand_phases[..., None])
        gauge_inv_err = abs(fhs_gauged["chern_float"] - fhs_val["chern_float"])
        band_sum_err = abs(fhs_val["chern_float"] + fhs_cond["chern_float"])

    out: dict[str, Any] = {
        "model": "haldane_chern_insulator",
        "parameters": {"a": a, "t1": t1, "t2": t2, "phi": phi, "M": M, "nk": nk},
        "lattice": geom["lattice"],
        "critical_mass_Mc": m_critical,
        "signed_haldane_mass": m_haldane_signed,
        "phase": phase,
        "gap_at_K": gap_K,
        "gap_at_K_prime": gap_Kp,
        "direct_band_gap": direct_gap,
        "indirect_band_gap": indirect_gap,
        "periodic_gauge_error": periodic_gauge_err,
        "chern_valence": fhs_val["chern_float"],
        "chern_valence_int": fhs_val["chern_int"],
        "chern_conduction": fhs_cond["chern_float"],
        "chern_conduction_int": fhs_cond["chern_int"],
        "chern_analytic_expected": analytic_chern,
        "quantization_error": fhs_val["quantization_error"],
        "band_sum_error": band_sum_err,
        "gauge_invariance_error": gauge_inv_err,
        "fhs_details": fhs_val,
        "chern_verified": bool(
            phase != "critical_gap_closing"
            and fhs_val["quantization_error"] < 1.0e-12
            and fhs_val["chern_int"] == analytic_chern
            and band_sum_err < 1.0e-12
            and gauge_inv_err < 1.0e-12
        ),
    }

    if include_phase_diagram:
        # Canonical Haldane phase diagram probes verifying C in {-1, 0, +1} across |M| = M_c
        t2_ref = abs(t2) if abs(t2) > 1.0e-6 else 0.2
        mc_ref = 3.0 * math.sqrt(3.0) * t2_ref
        probes = [
            ("chern_plus1_center", 0.0, 0.5 * math.pi, +1),
            ("chern_plus1_near_boundary", 0.7 * mc_ref, 0.5 * math.pi, +1),
            ("trivial_above_Mc", 1.5 * mc_ref, 0.5 * math.pi, 0),
            ("trivial_below_minus_Mc", -1.5 * mc_ref, 0.5 * math.pi, 0),
            ("chern_minus1_center", 0.0, -0.5 * math.pi, -1),
            ("chern_minus1_near_boundary", -0.7 * mc_ref, -0.5 * math.pi, -1),
            ("trivial_phi_zero", 0.5 * mc_ref, 0.0, 0),
        ]
        nk_pd = min(nk, 28)
        s_pd = np.arange(nk_pd, dtype=np.float64) / float(nk_pd)
        S1p, S2p = np.meshgrid(s_pd, s_pd, indexing="ij")
        kg_pd = S1p[..., None] * b1 + S2p[..., None] * b2

        pd_results: list[dict[str, Any]] = []
        all_pd_ok = True
        for label, m_p, phi_p, exp_c in probes:
            Hp = _haldane_bloch_hamiltonian_grid(kg_pd, a1, a2, nnn, t1=t1, t2=t2_ref, phi=phi_p, M=m_p)
            evp, evecp = np.linalg.eigh(Hp)
            fhs_p = _fhs_chern_from_eigenvectors(evecp[..., :, 0])
            mc_p = 3.0 * math.sqrt(3.0) * t2_ref * abs(math.sin(phi_p))
            ok_p = bool(fhs_p["chern_int"] == exp_c and fhs_p["quantization_error"] < 1.0e-12)
            all_pd_ok = all_pd_ok and ok_p
            pd_results.append(
                {
                    "label": label,
                    "M": m_p,
                    "phi": phi_p,
                    "M_c": mc_p,
                    "chern_float": fhs_p["chern_float"],
                    "chern_int": fhs_p["chern_int"],
                    "expected_chern": exp_c,
                    "quantization_error": fhs_p["quantization_error"],
                    "min_gap": float(np.min(evp[..., 1] - evp[..., 0])),
                    "matched": ok_p,
                }
            )

        # Also explicitly check gap closing right at M = M_c (phi = pi/2)
        H_crit = _haldane_bloch_hamiltonian_grid(
            np.vstack([hs["K"], hs["K_prime"]]),
            a1,
            a2,
            nnn,
            t1=t1,
            t2=t2_ref,
            phi=0.5 * math.pi,
            M=mc_ref,
        )
        ev_crit = np.linalg.eigvalsh(H_crit)
        crit_gap_K = float(ev_crit[0, 1] - ev_crit[0, 0])
        crit_gap_Kp = float(ev_crit[1, 1] - ev_crit[1, 0])
        gap_closing_at_Mc = min(crit_gap_K, crit_gap_Kp)

        out["phase_diagram"] = {
            "t2_ref": t2_ref,
            "M_c_at_pi_over_2": mc_ref,
            "probes": pd_results,
            "gap_at_exact_Mc_K": crit_gap_K,
            "gap_at_exact_Mc_K_prime": crit_gap_Kp,
            "gap_closes_at_Mc": gap_closing_at_Mc < 1.0e-13,
            "all_probes_verified": bool(all_pd_ok and gap_closing_at_Mc < 1.0e-13),
        }

    return out


def compute_bravais_3d_duality_check(a: float = 4.0) -> dict[str, Any]:
    """Build 3D SC/FCC/BCC/HCP Bravais & reciprocal lattices and verify FCC <-> BCC duality."""
    sc = build_bravais_and_reciprocal_lattice(_preset_bravais_matrix("sc", a), name="sc_3d")
    fcc = build_bravais_and_reciprocal_lattice(_preset_bravais_matrix("fcc", a), name="fcc_3d")
    bcc = build_bravais_and_reciprocal_lattice(_preset_bravais_matrix("bcc", a), name="bcc_3d")
    hcp = build_bravais_and_reciprocal_lattice(_preset_bravais_matrix("hcp", a), name="hcp_3d")

    # Verify reciprocal of FCC(a) is exactly BCC(4*pi/a)
    B_fcc = np.asarray(fcc["reciprocal_lattice_B"], dtype=np.float64)
    A_bcc_expected = _preset_bravais_matrix("bcc", 4.0 * math.pi / a)
    fcc_recip_is_bcc_err = float(np.max(np.abs(B_fcc - A_bcc_expected)))

    # Verify reciprocal of BCC(a) is exactly FCC(4*pi/a)
    B_bcc = np.asarray(bcc["reciprocal_lattice_B"], dtype=np.float64)
    A_fcc_expected = _preset_bravais_matrix("fcc", 4.0 * math.pi / a)
    bcc_recip_is_fcc_err = float(np.max(np.abs(B_bcc - A_fcc_expected)))

    max_ortho = max(
        sc["orthogonality_error"],
        fcc["orthogonality_error"],
        bcc["orthogonality_error"],
        hcp["orthogonality_error"],
    )
    return {
        "a": a,
        "lattices": {"sc": sc, "fcc": fcc, "bcc": bcc, "hcp": hcp},
        "max_orthogonality_error": max_ortho,
        "fcc_reciprocal_equals_bcc_error": fcc_recip_is_bcc_err,
        "bcc_reciprocal_equals_fcc_error": bcc_recip_is_fcc_err,
        "verified": bool(
            max_ortho < 1.0e-14
            and fcc_recip_is_bcc_err < 1.0e-13
            and bcc_recip_is_fcc_err < 1.0e-13
        ),
    }


_CRYSTAL_ALLOWED_KEYS: frozenset[str] = frozenset(
    {
        "model",
        "a",
        "t",
        "t1",
        "t2",
        "phi",
        "M",
        "mass",
        "hbar",
        "nk",
        "n_path_per_seg",
        "include_phase_diagram",
        "lattice_type",
        "lattice_vectors",
        "c_over_a",
    }
)


def solve_crystal_tight_binding_and_chern(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 1: Exact Bravais/Reciprocal Lattice, Graphene TB & Haldane Chern Number."""
    t0 = time.perf_counter()
    _validate_allowed_keys(params, _CRYSTAL_ALLOWED_KEYS, "crystal_tight_binding_and_chern")

    model = _req_str(
        params.get("model", "full"),
        "model",
        allowed=("full", "graphene", "haldane", "bravais", "bravais_3d"),
    )
    a = _req_float(params.get("a", 1.42), "a", min_val=1.0e-4, max_val=1.0e4, strict_min=True)
    t_val = _req_float(params.get("t", 2.7), "t", min_val=1.0e-6, max_val=1.0e4, strict_min=True)
    t1 = _req_float(params.get("t1", 1.0), "t1", min_val=1.0e-6, max_val=1.0e4, strict_min=True)
    t2 = _req_float(params.get("t2", 0.2), "t2", min_val=-1.0e3, max_val=1.0e3)
    phi = _req_float(params.get("phi", 0.5 * math.pi), "phi", min_val=-100.0, max_val=100.0)
    if "M" in params and "mass" in params:
        raise MaterialsOracleError("Specify either 'M' or 'mass', not both")
    M_val = _req_float(params.get("M", params.get("mass", 0.0)), "M", min_val=-1.0e4, max_val=1.0e4)
    hbar = _req_float(params.get("hbar", 1.0), "hbar", min_val=1.0e-30, max_val=1.0e10, strict_min=True)
    nk = _req_int(params.get("nk", 36), "nk", min_val=MIN_NK_GRID, max_val=MAX_NK_GRID)
    n_path = _req_int(params.get("n_path_per_seg", 40), "n_path_per_seg", min_val=4, max_val=MAX_KPATH_POINTS)
    inc_pd = _req_bool(params.get("include_phase_diagram", model == "full"), "include_phase_diagram")

    res: dict[str, Any] = {
        "ok": True,
        "action": "crystal_tight_binding_and_chern",
        "model": model,
        "oracle": ORACLE_NAME,
        "tool_number": TOOL_NUMBER,
        "engine_number": ENGINE_NUMBER,
        "schema_version": SCHEMA_VERSION,
        "owner_sovereign": owner_sovereign_contract(),
    }

    if model == "bravais":
        if "lattice_vectors" in params:
            lv = params["lattice_vectors"]
            if not isinstance(lv, (list, tuple)):
                raise MaterialsOracleError("'lattice_vectors' must be a 2x2 or 3x3 list of lists")
            lat_res = build_bravais_and_reciprocal_lattice(lv, name="custom")
        else:
            ltype = _req_str(
                params.get("lattice_type", "fcc"),
                "lattice_type",
                allowed=("honeycomb", "hexagonal", "graphene", "square", "rectangular", "oblique", "sc", "fcc", "bcc", "hcp"),
            )
            c_over_a = _req_float(
                params.get("c_over_a", math.sqrt(8.0 / 3.0)),
                "c_over_a",
                min_val=0.1,
                max_val=10.0,
                strict_min=True,
            )
            lat_res = build_bravais_and_reciprocal_lattice(
                _preset_bravais_matrix(ltype, a, c_over_a=c_over_a), name=ltype
            )
        res["lattice"] = lat_res
        res["verified"] = bool(lat_res["orthogonality_verified"])
    elif model == "bravais_3d":
        b3d = compute_bravais_3d_duality_check(a=a)
        res["bravais_3d"] = b3d
        res["verified"] = bool(b3d["verified"])
    elif model == "graphene":
        gr = compute_graphene_tight_binding(a=a, t=t_val, hbar=hbar, n_path_per_seg=n_path)
        res["graphene"] = gr
        res["verified"] = bool(
            gr["lattice"]["orthogonality_verified"]
            and gr["dirac_point_K"]["zero_gap_verified"]
            and gr["van_hove_saddle_M"]["is_saddle_point"]
            and gr["fermi_velocity"]["verified"]
        )
    elif model == "haldane":
        ha = compute_haldane_chern_insulator(
            a=a, t1=t1, t2=t2, phi=phi, M=M_val, nk=nk, include_phase_diagram=inc_pd
        )
        res["haldane"] = ha
        pd_ok = ha["phase_diagram"]["all_probes_verified"] if "phase_diagram" in ha else True
        res["verified"] = bool(
            ha["lattice"]["orthogonality_verified"]
            and (ha["chern_verified"] or ha["phase"] == "critical_gap_closing")
            and pd_ok
        )
    else:  # "full"
        gr = compute_graphene_tight_binding(a=a, t=t_val, hbar=hbar, n_path_per_seg=n_path)
        ha = compute_haldane_chern_insulator(
            a=a, t1=t1, t2=t2, phi=phi, M=M_val, nk=nk, include_phase_diagram=inc_pd
        )
        b3d = compute_bravais_3d_duality_check(a=4.0)
        res["graphene"] = gr
        res["haldane"] = ha
        res["bravais_3d"] = b3d
        pd_ok = ha["phase_diagram"]["all_probes_verified"] if "phase_diagram" in ha else True
        res["verified"] = bool(
            gr["lattice"]["orthogonality_verified"]
            and gr["dirac_point_K"]["zero_gap_verified"]
            and gr["van_hove_saddle_M"]["is_saddle_point"]
            and gr["fermi_velocity"]["verified"]
            and (ha["chern_verified"] or ha["phase"] == "critical_gap_closing")
            and pd_ok
            and b3d["verified"]
        )

    res["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
    return _finalize_result(res)


# ===========================================================================
# Subsystem 2: Diatomic 1D Phonon Dispersion & Exact Debye Specific Heat
# ===========================================================================
def compute_diatomic_phonon_dispersion(
    *,
    m1: float = 2.0,
    m2: float = 1.0,
    K: float = 1.0,
    a: float = 1.0,
    n_q: int = 101,
) -> dict[str, Any]:
    """Exact 1D diatomic lattice dynamical matrix D(q) and phonon dispersion."""
    q_grid = np.linspace(-math.pi / a, math.pi / a, n_q, dtype=np.float64)
    # Build vectorized 2x2 Hermitian dynamical matrix D(q)
    inv_m1 = 1.0 / m1
    inv_m2 = 1.0 / m2
    inv_sqrt = 1.0 / math.sqrt(m1 * m2)
    off = -K * inv_sqrt * (1.0 + np.exp(-1j * q_grid * a))

    D = np.zeros((n_q, 2, 2), dtype=np.complex128)
    D[:, 0, 0] = 2.0 * K * inv_m1
    D[:, 1, 1] = 2.0 * K * inv_m2
    D[:, 0, 1] = off
    D[:, 1, 0] = np.conj(off)

    hermiticity_err = float(np.max(np.abs(D - np.conj(np.swapaxes(D, -1, -2)))))
    w2_num = np.linalg.eigvalsh(D)  # shape (n_q, 2), ascending [acoustic^2, optical^2]
    min_eigval = float(np.min(w2_num))
    w_ac_num = np.sqrt(np.maximum(w2_num[:, 0], 0.0))
    w_op_num = np.sqrt(np.maximum(w2_num[:, 1], 0.0))

    # Closed-form analytical dispersion (omega^2 and omega)
    s_inv = inv_m1 + inv_m2
    disc = np.maximum(s_inv * s_inv - (4.0 / (m1 * m2)) * (np.sin(0.5 * q_grid * a) ** 2), 0.0)
    w2_ac_ana = np.maximum(K * (s_inv - np.sqrt(disc)), 0.0)
    w2_op_ana = K * (s_inv + np.sqrt(disc))
    w_ac_ana = np.sqrt(w2_ac_ana)
    w_op_ana = np.sqrt(w2_op_ana)

    w2_scale = max(float(np.max(w2_op_ana)), 1.0)
    eigenvalue_w2_max_err = float(
        max(np.max(np.abs(w2_num[:, 0] - w2_ac_ana)), np.max(np.abs(w2_num[:, 1] - w2_op_ana)))
    ) / w2_scale
    nonzero_q = np.abs(q_grid * a) > 1.0e-8
    dispersion_max_err = float(
        max(
            np.max(np.abs(w_ac_num[nonzero_q] - w_ac_ana[nonzero_q])) if np.any(nonzero_q) else 0.0,
            np.max(np.abs(w_op_num - w_op_ana)),
        )
    ) / max(math.sqrt(w2_scale), 1.0)

    # Exact q = 0 and q = pi/a dynamical matrix probes
    def _eval_w2_at_q(q_val: float) -> tuple[float, float]:
        off_q = -K * inv_sqrt * (1.0 + complex(math.cos(q_val * a), -math.sin(q_val * a)))
        Dq = np.array([[2.0 * K * inv_m1, off_q], [off_q.conjugate(), 2.0 * K * inv_m2]], dtype=np.complex128)
        ev = np.linalg.eigvalsh(Dq)
        return float(ev[0]), float(ev[1])

    def _eval_at_q(q_val: float) -> tuple[float, float]:
        e0, e1 = _eval_w2_at_q(q_val)
        return float(math.sqrt(max(e0, 0.0))), float(math.sqrt(max(e1, 0.0)))

    w2_ac_0, w2_op_0 = _eval_w2_at_q(0.0)
    w_ac_0 = 0.0 if abs(w2_ac_0) < 1.0e-14 * w2_scale else math.sqrt(max(w2_ac_0, 0.0))
    w_op_0 = math.sqrt(max(w2_op_0, 0.0))
    w_ac_bz, w_op_bz = _eval_at_q(math.pi / a)

    m_min = min(m1, m2)
    m_max = max(m1, m2)
    w_op_0_exact = math.sqrt(2.0 * K * (inv_m1 + inv_m2))
    w_ac_bz_exact = math.sqrt(2.0 * K / m_max)
    w_op_bz_exact = math.sqrt(2.0 * K / m_min)
    # Signed formula sqrt(2K/m2) - sqrt(2K/m1) and physical non-negative gap |sqrt(2K/m2) - sqrt(2K/m1)|
    gap_signed_formula = math.sqrt(2.0 * K / m2) - math.sqrt(2.0 * K / m1)
    gap_exact = abs(gap_signed_formula)
    gap_numeric = w_op_bz - w_ac_bz
    gap_error = abs(gap_numeric - gap_exact)

    # Exact speed of sound v_s = a * sqrt(K / (2*(m1 + m2))) via Richardson extrapolation near q -> 0+
    # Choose dq = 2e-3 / a so omega_-^2 ~ 1e-6 >> eps_mach while Richardson removes O(dq^2) leaving O(dq^4) ~ 1e-11
    v_s_exact = a * math.sqrt(K / (2.0 * (m1 + m2)))
    dq = 2.0e-3 / a
    w_dq1, _ = _eval_at_q(dq)
    w_dq2, _ = _eval_at_q(2.0 * dq)
    s1 = w_dq1 / dq
    s2 = w_dq2 / (2.0 * dq)
    v_s_numeric = (4.0 * s1 - s2) / 3.0
    v_s_rel_error = abs(v_s_numeric - v_s_exact) / v_s_exact

    # Vanishing group velocity at BZ boundary q = pi/a (standing waves)
    dq_bz = 1.0e-4 / a
    w_ac_m, w_op_m = _eval_at_q(math.pi / a - dq_bz)
    w_ac_p, w_op_p = _eval_at_q(math.pi / a + dq_bz)
    vg_ac_bz = (w_ac_p - w_ac_m) / (2.0 * dq_bz)
    vg_op_bz = (w_op_p - w_op_m) / (2.0 * dq_bz)

    return {
        "parameters": {"m1": m1, "m2": m2, "K": K, "a": a, "n_q": n_q},
        "hermiticity_error": hermiticity_err,
        "min_dynamical_eigenvalue": min_eigval,
        "eigenvalue_w2_max_error": eigenvalue_w2_max_err,
        "dispersion_max_error": dispersion_max_err,
        "zone_center_q0": {
            "omega_acoustic": w_ac_0,
            "omega_acoustic_sq": w2_ac_0,
            "omega_optical": w_op_0,
            "omega_optical_exact": w_op_0_exact,
            "goldstone_w2_error": abs(w2_ac_0) / w2_scale,
            "goldstone_error": abs(w_ac_0),
            "optical_error": abs(w_op_0 - w_op_0_exact),
        },
        "zone_boundary_q_pi_over_a": {
            "omega_acoustic": w_ac_bz,
            "omega_acoustic_exact": w_ac_bz_exact,
            "omega_optical": w_op_bz,
            "omega_optical_exact": w_op_bz_exact,
            "band_gap_numeric": gap_numeric,
            "band_gap_exact": gap_exact,
            "gap_signed_sqrt2K_m2_minus_m1": gap_signed_formula,
            "band_gap_error": gap_error,
            "group_velocity_acoustic_bz": vg_ac_bz,
            "group_velocity_optical_bz": vg_op_bz,
        },
        "speed_of_sound": {
            "v_s_exact": v_s_exact,
            "v_s_numeric": v_s_numeric,
            "v_s_rel_error": v_s_rel_error,
            "formula": "v_s = a * sqrt(K / (2 * (m1 + m2)))",
        },
        "q_grid": q_grid.tolist(),
        "omega_acoustic_branch": w_ac_num.tolist(),
        "omega_optical_branch": w_op_num.tolist(),
        "verified": bool(
            hermiticity_err < 1.0e-14 * w2_scale
            and min_eigval >= -1.0e-14 * w2_scale
            and eigenvalue_w2_max_err < 1.0e-13
            and dispersion_max_err < 1.0e-12
            and abs(w2_ac_0) / w2_scale < 1.0e-14
            and gap_error < 1.0e-13 * max(w_op_0_exact, 1.0)
            and v_s_rel_error < 1.0e-9
            and abs(vg_ac_bz) < 1.0e-9 * v_s_exact
            and abs(vg_op_bz) < 1.0e-9 * v_s_exact
        ),
    }


def _debye_integrand(x: np.ndarray) -> np.ndarray:
    """Overflow/cancellation-proof Debye integrand g(x) = x^4 * e^x / (e^x - 1)^2."""
    g = np.zeros_like(x, dtype=np.float64)
    small = x < 1.0e-4
    mid = (~small) & (x <= 700.0)
    if np.any(small):
        xs = x[small]
        xs2 = xs * xs
        g[small] = xs2 * (1.0 - xs2 / 12.0 + (xs2 * xs2) / 240.0 - (xs2 * xs2 * xs2) / 6048.0)
    if np.any(mid):
        xm = x[mid]
        ex = np.exp(-xm)
        denom = -np.expm1(-xm)
        g[mid] = (xm ** 4 * ex) / (denom * denom)
    return g


def debye_specific_heat_normalized(T: float, theta_D: float, *, gl_order: int = 32) -> float:
    """Exact dimensionless Debye specific heat C_V(T) / (N k_B) via composite Gauss-Legendre."""
    x_D = theta_D / T
    # Breakpoints concentrate quadrature resolution where x^4 e^x/(e^x-1)^2 peaks (~3.83)
    # For x > 100, integrand < 10^8 * exp(-100) ~ 3.7e-36 (strictly negligible below float64 eps)
    breaks = (0.0, 0.5, 1.5, 3.5, 7.0, 14.0, 28.0, 56.0, 100.0)
    upper = min(x_D, 100.0)
    pts = [b for b in breaks if b < upper] + [upper]
    xi, wi = np.polynomial.legendre.leggauss(gl_order)
    integral = 0.0
    for a0, b0 in zip(pts[:-1], pts[1:]):
        half = 0.5 * (b0 - a0)
        mid = 0.5 * (b0 + a0)
        nodes = mid + half * xi
        integral += half * float(np.dot(wi, _debye_integrand(nodes)))
    return float(9.0 * ((T / theta_D) ** 3) * integral)


def compute_debye_specific_heat(
    *,
    theta_D: float = 343.0,
    N_kB: float = 1.0,
    temperatures: Sequence[float] | None = None,
    gl_order: int = 32,
    T_low_ratio: float = 0.01,
    T_high_ratio: float = 500.0,
) -> dict[str, Any]:
    """Compute exact Debye specific heat curve & certify T^3 low-T and Dulong-Petit high-T limits."""
    if temperatures is None:
        ratios = (0.01, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 5.0, 10.0, 50.0, T_high_ratio)
        temps = [r * theta_D for r in ratios]
    else:
        temps = [float(t_val) for t_val in temperatures]

    cv_norm_list = [debye_specific_heat_normalized(T_val, theta_D, gl_order=gl_order) for T_val in temps]
    cv_scaled_list = [N_kB * c for c in cv_norm_list]
    cv_molar_list = [R_GAS_J_MOL_K * c for c in cv_norm_list]

    # Strict monotonicity check on sorted distinct temperatures
    paired = sorted(zip(temps, cv_norm_list), key=lambda pair: pair[0])
    monotonic_ok = all(
        paired[i + 1][1] >= paired[i][1] - 1.0e-14
        for i in range(len(paired) - 1)
        if paired[i + 1][0] > paired[i][0]
    )
    bounds_ok = all(0.0 < c <= 3.0 + 1.0e-12 for c in cv_norm_list)

    # Low-T T^3 scaling certification: C_V(T) -> (12*pi^4 / 5) * N k_B * (T / Theta_D)^3
    T_low_1 = T_low_ratio * theta_D
    T_low_2 = 2.0 * T_low_ratio * theta_D
    cv_low_1 = N_kB * debye_specific_heat_normalized(T_low_1, theta_D, gl_order=gl_order)
    cv_low_2 = N_kB * debye_specific_heat_normalized(T_low_2, theta_D, gl_order=gl_order)
    t3_coeff = 12.0 * (math.pi ** 4) / 5.0
    cv_low_1_exact = t3_coeff * N_kB * (T_low_ratio ** 3)
    low_T_rel_error = abs(cv_low_1 - cv_low_1_exact) / cv_low_1_exact
    t3_exponent_measured = math.log(cv_low_2 / cv_low_1) / math.log(2.0)
    t3_exponent_error = abs(t3_exponent_measured - 3.0)

    # High-T Dulong-Petit limit: C_V(T) -> 3 * N k_B
    T_high = T_high_ratio * theta_D
    cv_high = N_kB * debye_specific_heat_normalized(T_high, theta_D, gl_order=gl_order)
    dulong_petit_limit = 3.0 * N_kB
    dulong_petit_rel_error = abs(cv_high - dulong_petit_limit) / dulong_petit_limit
    # Exact high-T Bernoulli expansion: 3*N*k_B * (1 - 1/20*(Theta_D/T)^2 + 1/560*(Theta_D/T)^4)
    x_hi = theta_D / T_high
    cv_high_bernoulli = dulong_petit_limit * (1.0 - (x_hi ** 2) / 20.0 + (x_hi ** 4) / 560.0)
    high_T_bernoulli_rel_error = abs(cv_high - cv_high_bernoulli) / dulong_petit_limit

    return {
        "parameters": {
            "theta_D": theta_D,
            "N_kB": N_kB,
            "gl_order": gl_order,
            "T_low_ratio": T_low_ratio,
            "T_high_ratio": T_high_ratio,
        },
        "temperatures": temps,
        "Cv_over_NkB": cv_norm_list,
        "Cv_scaled": cv_scaled_list,
        "Cv_molar_J_per_mol_K": cv_molar_list,
        "low_T_cubed_limit": {
            "T_low": T_low_1,
            "T_over_theta_D": T_low_ratio,
            "Cv_quadrature": cv_low_1,
            "Cv_t3_analytic": cv_low_1_exact,
            "rel_error": low_T_rel_error,
            "measured_power_law_exponent": t3_exponent_measured,
            "exponent_error_from_3": t3_exponent_error,
            "verified": low_T_rel_error < 1.0e-6 and t3_exponent_error < 1.0e-6,
        },
        "high_T_dulong_petit_limit": {
            "T_high": T_high,
            "T_over_theta_D": T_high_ratio,
            "Cv_quadrature": cv_high,
            "dulong_petit_exact": dulong_petit_limit,
            "dulong_petit_rel_error": dulong_petit_rel_error,
            "bernoulli_expansion_rel_error": high_T_bernoulli_rel_error,
            "verified": dulong_petit_rel_error < 1.0e-6 and high_T_bernoulli_rel_error < 1.0e-10,
        },
        "monotonic_verified": monotonic_ok,
        "physical_bounds_verified": bounds_ok,
        "verified": bool(
            monotonic_ok
            and bounds_ok
            and low_T_rel_error < 1.0e-6
            and t3_exponent_error < 1.0e-6
            and dulong_petit_rel_error < 1.0e-6
        ),
    }


_PHONON_ALLOWED_KEYS: frozenset[str] = frozenset(
    {
        "m1",
        "m2",
        "K",
        "a",
        "n_q",
        "theta_D",
        "N_kB",
        "temperatures",
        "gl_order",
        "T_low_ratio",
        "T_high_ratio",
    }
)


def solve_phonon_dispersion_and_debye(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 2: Diatomic 1D Phonon Dynamical Matrix & Exact Debye Specific Heat."""
    t0 = time.perf_counter()
    _validate_allowed_keys(params, _PHONON_ALLOWED_KEYS, "phonon_dispersion_and_debye")

    m1 = _req_float(params.get("m1", 2.0), "m1", min_val=1.0e-9, max_val=1.0e9, strict_min=True)
    m2 = _req_float(params.get("m2", 1.0), "m2", min_val=1.0e-9, max_val=1.0e9, strict_min=True)
    K = _req_float(params.get("K", 1.0), "K", min_val=1.0e-9, max_val=1.0e12, strict_min=True)
    a = _req_float(params.get("a", 1.0), "a", min_val=1.0e-9, max_val=1.0e6, strict_min=True)
    n_q = _req_int(params.get("n_q", 101), "n_q", min_val=MIN_Q_POINTS, max_val=MAX_Q_POINTS)

    theta_D = _req_float(params.get("theta_D", 343.0), "theta_D", min_val=1.0e-4, max_val=1.0e6, strict_min=True)
    N_kB = _req_float(params.get("N_kB", 1.0), "N_kB", min_val=1.0e-12, max_val=1.0e12, strict_min=True)
    gl_order = _req_int(params.get("gl_order", 32), "gl_order", min_val=MIN_GL_ORDER, max_val=MAX_GL_ORDER)
    T_low_ratio = _req_float(params.get("T_low_ratio", 0.01), "T_low_ratio", min_val=1.0e-5, max_val=0.05)
    T_high_ratio = _req_float(params.get("T_high_ratio", 500.0), "T_high_ratio", min_val=100.0, max_val=1.0e6)

    raw_temps = params.get("temperatures")
    temps_list: list[float] | None = None
    if raw_temps is not None:
        if not isinstance(raw_temps, (list, tuple)) or len(raw_temps) == 0:
            raise MaterialsOracleError("'temperatures' must be a non-empty list of positive temperatures")
        if len(raw_temps) > MAX_T_POINTS:
            raise MaterialsOracleError(f"'temperatures' length exceeds cap ({MAX_T_POINTS})")
        temps_list = [
            _req_float(tv, f"temperatures[{idx}]", min_val=1.0e-9, max_val=1.0e9, strict_min=True)
            for idx, tv in enumerate(raw_temps)
        ]

    phonon_res = compute_diatomic_phonon_dispersion(m1=m1, m2=m2, K=K, a=a, n_q=n_q)
    debye_res = compute_debye_specific_heat(
        theta_D=theta_D,
        N_kB=N_kB,
        temperatures=temps_list,
        gl_order=gl_order,
        T_low_ratio=T_low_ratio,
        T_high_ratio=T_high_ratio,
    )

    return _finalize_result(
        {
            "ok": True,
            "action": "phonon_dispersion_and_debye",
            "oracle": ORACLE_NAME,
            "tool_number": TOOL_NUMBER,
            "engine_number": ENGINE_NUMBER,
            "schema_version": SCHEMA_VERSION,
            "phonon_dispersion": phonon_res,
            "debye_specific_heat": debye_res,
            "verified": bool(phonon_res["verified"] and debye_res["verified"]),
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            "owner_sovereign": owner_sovereign_contract(),
        }
    )


# ===========================================================================
# Subsystem 3: Exact 2D Linear-Elasticity FEM (CST & Q4, Plane Stress/Strain)
# ===========================================================================
def constitutive_matrix_2d(E: float, nu: float, plane_mode: str = "plane_stress") -> np.ndarray:
    """Exact isotropic Hooke constitutive matrix D (3x3) for plane stress or plane strain."""
    if not (E > 0.0 and math.isfinite(E)):
        raise MaterialsOracleError(f"Young's modulus E must be strictly positive, got {E}")
    if not (MIN_POISSON_EXCLUSIVE < nu < MAX_POISSON_EXCLUSIVE):
        raise MaterialsOracleError(
            f"Poisson ratio nu must satisfy -1 < nu < 0.5 for thermodynamic stability, got {nu}"
        )
    if plane_mode == "plane_stress":
        c = E / (1.0 - nu * nu)
        return c * np.array(
            [
                [1.0, nu, 0.0],
                [nu, 1.0, 0.0],
                [0.0, 0.0, 0.5 * (1.0 - nu)],
            ],
            dtype=np.float64,
        )
    if plane_mode == "plane_strain":
        c = E / ((1.0 + nu) * (1.0 - 2.0 * nu))
        return c * np.array(
            [
                [1.0 - nu, nu, 0.0],
                [nu, 1.0 - nu, 0.0],
                [0.0, 0.0, 0.5 * (1.0 - 2.0 * nu)],
            ],
            dtype=np.float64,
        )
    raise MaterialsOracleError(f"Unsupported plane_mode: {plane_mode!r}")


def _cst_element_B_and_area(xe: np.ndarray) -> tuple[np.ndarray, float]:
    """Exact 3-node Constant-Strain Triangle (CST) B matrix (3x6) and signed area."""
    x1, y1 = float(xe[0, 0]), float(xe[0, 1])
    x2, y2 = float(xe[1, 0]), float(xe[1, 1])
    x3, y3 = float(xe[2, 0]), float(xe[2, 1])
    two_area = (x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1)
    area = 0.5 * two_area
    if area <= 1.0e-14:
        raise MaterialsOracleError(
            f"Degenerate or inverted CST triangle element (signed area = {area:.3e} <= 0)"
        )
    b1, b2, b3 = y2 - y3, y3 - y1, y1 - y2
    c1, c2, c3 = x3 - x2, x1 - x3, x2 - x1
    inv_2a = 1.0 / two_area
    B = inv_2a * np.array(
        [
            [b1, 0.0, b2, 0.0, b3, 0.0],
            [0.0, c1, 0.0, c2, 0.0, c3],
            [c1, b1, c2, b2, c3, b3],
        ],
        dtype=np.float64,
    )
    return B, area


def _q4_B_and_detJ(xe: np.ndarray, xi: float, eta: float) -> tuple[np.ndarray, float]:
    """Exact 4-node Bilinear Isoparametric Quad (Q4) B matrix (3x8) and det(J) at (xi, eta)."""
    dN_dxi = 0.25 * np.array([-(1.0 - eta), (1.0 - eta), (1.0 + eta), -(1.0 + eta)], dtype=np.float64)
    dN_deta = 0.25 * np.array([-(1.0 - xi), -(1.0 + xi), (1.0 + xi), (1.0 - xi)], dtype=np.float64)
    dN_nat = np.vstack([dN_dxi, dN_deta])
    J = dN_nat @ xe
    detJ = float(J[0, 0] * J[1, 1] - J[0, 1] * J[1, 0])
    if detJ <= 1.0e-14:
        raise MaterialsOracleError(
            f"Degenerate or inverted Q4 quadrilateral element (det(J) = {detJ:.3e} <= 0)"
        )
    inv_det = 1.0 / detJ
    J_inv = inv_det * np.array([[J[1, 1], -J[0, 1]], [-J[1, 0], J[0, 0]]], dtype=np.float64)
    dN_phys = J_inv @ dN_nat
    B = np.zeros((3, 8), dtype=np.float64)
    B[0, 0::2] = dN_phys[0]
    B[1, 1::2] = dN_phys[1]
    B[2, 0::2] = dN_phys[1]
    B[2, 1::2] = dN_phys[0]
    return B, detJ


def _von_mises_2d(sxx: float, syy: float, txy: float, nu: float, plane_mode: str) -> tuple[float, float]:
    """Return (sigma_zz, sigma_von_mises) for plane stress or plane strain."""
    szz = 0.0 if plane_mode == "plane_stress" else nu * (sxx + syy)
    vm_sq = 0.5 * ((sxx - syy) ** 2 + (syy - szz) ** 2 + (szz - sxx) ** 2) + 3.0 * (txy ** 2)
    return szz, math.sqrt(max(vm_sq, 0.0))


def assemble_and_solve_2d_fem(
    *,
    nodes: np.ndarray,
    elements: np.ndarray,
    element_type: str,
    dirichlet_bcs: Mapping[int, float],
    nodal_forces: np.ndarray,
    E: float,
    nu: float,
    thickness: float = 1.0,
    plane_mode: str = "plane_stress",
) -> dict[str, Any]:
    """Core general-purpose 2D CST/Q4 FEM assembler, SPD Cholesky solver, and stress evaluator."""
    n_nodes = int(nodes.shape[0])
    n_elems = int(elements.shape[0])
    ndof = 2 * n_nodes
    if n_nodes < 3 or n_nodes > MAX_FEM_NODES:
        raise MaterialsOracleError(f"FEM node count must be in [3, {MAX_FEM_NODES}], got {n_nodes}")
    if n_elems < 1 or n_elems > MAX_FEM_ELEMENTS:
        raise MaterialsOracleError(f"FEM element count must be in [1, {MAX_FEM_ELEMENTS}], got {n_elems}")
    if nodal_forces.shape != (ndof,):
        raise MaterialsOracleError("nodal_forces vector length mismatch with 2 * n_nodes")

    D = constitutive_matrix_2d(E, nu, plane_mode=plane_mode)
    n_el_nodes = 3 if element_type == "cst" else 4
    n_el_dofs = 2 * n_el_nodes
    if elements.shape != (n_elems, n_el_nodes):
        raise MaterialsOracleError(
            f"Element connectivity must have shape ({n_elems}, {n_el_nodes}) for {element_type}"
        )
    if np.any(elements < 0) or np.any(elements >= n_nodes):
        raise MaterialsOracleError("Element connectivity contains out-of-range node index")

    # Fast COO sparse assembly
    nnz_est = n_elems * n_el_dofs * n_el_dofs
    rows = np.empty(nnz_est, dtype=np.int32)
    cols = np.empty(nnz_est, dtype=np.int32)
    vals = np.empty(nnz_est, dtype=np.float64)
    gp_inv_sqrt3 = 1.0 / math.sqrt(3.0)
    gauss_pts = (
        (-gp_inv_sqrt3, -gp_inv_sqrt3),
        (gp_inv_sqrt3, -gp_inv_sqrt3),
        (gp_inv_sqrt3, gp_inv_sqrt3),
        (-gp_inv_sqrt3, gp_inv_sqrt3),
    )

    elem_B_cache: list[np.ndarray] = []
    elem_areas: list[float] = []
    cursor = 0
    for e_idx in range(n_elems):
        conn = elements[e_idx]
        if len(set(int(v) for v in conn)) != n_el_nodes:
            raise MaterialsOracleError(f"Element {e_idx} has duplicate node indices")
        xe = nodes[conn]
        if element_type == "cst":
            B, area = _cst_element_B_and_area(xe)
            Ke = thickness * area * (B.T @ D @ B)
            elem_B_cache.append(B)
            elem_areas.append(area)
        else:
            Ke = np.zeros((8, 8), dtype=np.float64)
            area_e = 0.0
            for xi, eta in gauss_pts:
                Bg, detJ = _q4_B_and_detJ(xe, xi, eta)
                Ke += thickness * detJ * (Bg.T @ D @ Bg)
                area_e += detJ
            B_center, _ = _q4_B_and_detJ(xe, 0.0, 0.0)
            elem_B_cache.append(B_center)
            elem_areas.append(area_e)

        dofs = np.empty(n_el_dofs, dtype=np.int32)
        dofs[0::2] = 2 * conn
        dofs[1::2] = 2 * conn + 1
        rr = np.repeat(dofs, n_el_dofs)
        cc = np.tile(dofs, n_el_dofs)
        step = n_el_dofs * n_el_dofs
        rows[cursor : cursor + step] = rr
        cols[cursor : cursor + step] = cc
        vals[cursor : cursor + step] = Ke.ravel()
        cursor += step

    K = coo_matrix((vals, (rows, cols)), shape=(ndof, ndof)).tocsc()

    # Verify global stiffness symmetry ||K - K^T||_inf
    K_diff = K - K.T
    k_sym_abs = float(np.max(np.abs(K_diff.data))) if K_diff.nnz > 0 else 0.0
    k_max_abs = float(np.max(np.abs(K.data))) if K.nnz > 0 else 1.0
    k_sym_rel = k_sym_abs / max(k_max_abs, 1.0)

    # Partition DOFs into constrained (Dirichlet) vs free
    if len(dirichlet_bcs) < 3:
        raise MaterialsOracleError(
            f"At least 3 Dirichlet DOF constraints are required in 2D to prevent rigid-body motion; got {len(dirichlet_bcs)}"
        )
    constrained_dofs = sorted(dirichlet_bcs.keys())
    for d in constrained_dofs:
        if d < 0 or d >= ndof:
            raise MaterialsOracleError(f"Dirichlet DOF {d} out of range [0, {ndof - 1}]")
    mask_free = np.ones(ndof, dtype=bool)
    mask_free[constrained_dofs] = False
    free_dofs = np.where(mask_free)[0]
    n_free = int(free_dofs.shape[0])
    if n_free == 0:
        raise MaterialsOracleError("All DOFs are constrained; no free DOFs remain to solve")

    u = np.zeros(ndof, dtype=np.float64)
    for d, val in dirichlet_bcs.items():
        u[d] = float(val)

    K_FF = K[free_dofs, :][:, free_dofs].tocsc()
    K_FC = K[free_dofs, :][:, constrained_dofs].tocsc()
    u_C = u[constrained_dofs]
    rhs = nodal_forces[free_dofs] - K_FC.dot(u_C)

    # Exact SPD certification via Cholesky factorization + solve
    # Check matrix half-bandwidth of K_FF to pick O(n*b^2) banded Cholesky when narrow
    coo_ff = K_FF.tocoo()
    half_bw = int(np.max(np.abs(coo_ff.row - coo_ff.col))) if coo_ff.nnz > 0 else 0
    is_spd = False
    min_chol_pivot = 0.0
    solver_used = "cholesky_banded"

    if half_bw <= 160:
        ab = np.zeros((half_bw + 1, n_free), dtype=np.float64)
        mask_lower = coo_ff.row >= coo_ff.col
        r_lo = coo_ff.row[mask_lower]
        c_lo = coo_ff.col[mask_lower]
        v_lo = coo_ff.data[mask_lower]
        # Accumulate duplicate entries (tocoo from csc has unique sorted entries, still safe)
        np.add.at(ab, (r_lo - c_lo, c_lo), v_lo)
        try:
            cb = cholesky_banded(ab, lower=True, check_finite=False)
            min_chol_pivot = float(np.min(cb[0]))
            is_spd = bool(min_chol_pivot > 0.0 and np.all(np.isfinite(cb)))
            u_F = cho_solve_banded((cb, True), rhs, check_finite=False)
        except LinAlgError as exc:
            raise MaterialsOracleError(
                f"Reduced stiffness matrix K_FF is not positive definite (under-constrained / singular): {exc}"
            ) from exc
    elif n_free <= 1200:
        solver_used = "cholesky_dense"
        K_FF_dense = K_FF.toarray()
        K_FF_dense = 0.5 * (K_FF_dense + K_FF_dense.T)
        try:
            c_fac, lower = cho_factor(K_FF_dense, lower=True, check_finite=False)
            min_chol_pivot = float(np.min(np.diag(c_fac)))
            is_spd = bool(min_chol_pivot > 0.0 and np.all(np.isfinite(c_fac)))
            u_F = cho_solve((c_fac, lower), rhs, check_finite=False)
        except LinAlgError as exc:
            raise MaterialsOracleError(
                f"Reduced stiffness matrix K_FF is not positive definite (under-constrained / singular): {exc}"
            ) from exc
    else:
        solver_used = "spsolve_sparse"
        u_F = np.asarray(spsolve(K_FF, rhs), dtype=np.float64)
        if not np.all(np.isfinite(u_F)):
            raise MaterialsOracleError("Linear solver produced non-finite displacements (singular K_FF)")
        # Quadratic-form positivity probe on solution & deterministic probes
        e_form = float(u_F @ K_FF.dot(u_F))
        is_spd = bool(e_form >= 0.0 and np.all(K_FF.diagonal() > 0.0))
        min_chol_pivot = float(np.sqrt(np.min(K_FF.diagonal())))

    u[free_dofs] = u_F
    if not np.all(np.isfinite(u)):
        raise MaterialsOracleError("Non-finite displacement encountered")

    # Equilibrium, reaction forces, and Clapeyron strain energy check
    f_int = K.dot(u)
    residual_free = f_int[free_dofs] - nodal_forces[free_dofs]
    f_scale = max(float(np.linalg.norm(nodal_forces, ord=np.inf)), float(np.linalg.norm(f_int, ord=np.inf)), 1.0)
    free_eq_residual = float(np.linalg.norm(residual_free, ord=np.inf)) / f_scale

    reactions = np.zeros(ndof, dtype=np.float64)
    reactions[constrained_dofs] = f_int[constrained_dofs] - nodal_forces[constrained_dofs]

    total_nodal_f = nodal_forces + reactions
    fx_sum = float(np.sum(total_nodal_f[0::2]))
    fy_sum = float(np.sum(total_nodal_f[1::2]))
    mz_sum = float(np.sum(nodes[:, 0] * total_nodal_f[1::2] - nodes[:, 1] * total_nodal_f[0::2]))

    char_force = max(float(np.sum(np.abs(nodal_forces))), float(np.sum(np.abs(reactions))), 1.0)
    char_len = max(float(np.max(np.abs(nodes))), 1.0)
    global_force_eq_residual = max(abs(fx_sum), abs(fy_sum)) / char_force
    global_moment_eq_residual = abs(mz_sum) / (char_force * char_len)

    strain_energy = 0.5 * float(u @ f_int)
    external_work = 0.5 * float(u @ total_nodal_f)
    clapeyron_rel_err = abs(strain_energy - external_work) / max(abs(strain_energy), 1.0e-30)

    # Compute element strains, Cauchy stresses, and von Mises stress
    strains = np.zeros((n_elems, 3), dtype=np.float64)
    stresses = np.zeros((n_elems, 3), dtype=np.float64)
    sigma_zz = np.zeros(n_elems, dtype=np.float64)
    von_mises = np.zeros(n_elems, dtype=np.float64)

    for e_idx in range(n_elems):
        conn = elements[e_idx]
        ue = np.empty(n_el_dofs, dtype=np.float64)
        ue[0::2] = u[2 * conn]
        ue[1::2] = u[2 * conn + 1]
        eps = elem_B_cache[e_idx] @ ue
        sig = D @ eps
        strains[e_idx] = eps
        stresses[e_idx] = sig
        szz, vm = _von_mises_2d(float(sig[0]), float(sig[1]), float(sig[2]), nu, plane_mode)
        sigma_zz[e_idx] = szz
        von_mises[e_idx] = vm

    return {
        "element_type": element_type,
        "plane_mode": plane_mode,
        "n_nodes": n_nodes,
        "n_elements": n_elems,
        "n_dofs": ndof,
        "n_free_dofs": n_free,
        "n_constrained_dofs": len(constrained_dofs),
        "solver": solver_used,
        "stiffness_symmetry_abs_error": k_sym_abs,
        "stiffness_symmetry_rel_error": k_sym_rel,
        "stiffness_is_spd": is_spd,
        "min_cholesky_pivot": min_chol_pivot,
        "free_equilibrium_residual": free_eq_residual,
        "global_force_equilibrium_residual": global_force_eq_residual,
        "global_moment_equilibrium_residual": global_moment_eq_residual,
        "reaction_sum_fx": float(np.sum(reactions[0::2])),
        "reaction_sum_fy": float(np.sum(reactions[1::2])),
        "reaction_moment_mz": float(np.sum(nodes[:, 0] * reactions[1::2] - nodes[:, 1] * reactions[0::2])),
        "strain_energy": strain_energy,
        "external_work": external_work,
        "clapeyron_rel_error": clapeyron_rel_err,
        "max_displacement": float(np.max(np.abs(u))),
        "max_von_mises_stress": float(np.max(von_mises)),
        "min_von_mises_stress": float(np.min(von_mises)),
        "displacements": u,
        "reactions": reactions,
        "element_strains": strains,
        "element_stresses": stresses,
        "element_sigma_zz": sigma_zz,
        "element_von_mises": von_mises,
        "element_areas": elem_areas,
    }


def _build_rect_mesh(
    L: float,
    H: float,
    nx: int,
    ny: int,
    element_type: str,
    *,
    distort_interior: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate structured (or deterministic interior-distorted) 2D CST/Q4 rectangular mesh."""
    xs = np.linspace(0.0, L, nx + 1, dtype=np.float64)
    ys = np.linspace(0.0, H, ny + 1, dtype=np.float64)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    if distort_interior and nx >= 2 and ny >= 2:
        dx = L / nx
        dy = H / ny
        # Deterministic smooth distortion strictly < 0.18*h keeping every element convex & det(J) > 0
        for ix in range(1, nx):
            for iy in range(1, ny):
                X[ix, iy] += 0.14 * dx * math.sin(1.7 * ix + 2.3 * iy)
                Y[ix, iy] += 0.14 * dy * math.cos(2.1 * ix - 1.3 * iy)
    nodes = np.column_stack([X.ravel(), Y.ravel()])

    def nid(ix: int, iy: int) -> int:
        return ix * (ny + 1) + iy

    elems: list[list[int]] = []
    for ix in range(nx):
        for iy in range(ny):
            n00 = nid(ix, iy)
            n10 = nid(ix + 1, iy)
            n11 = nid(ix + 1, iy + 1)
            n01 = nid(ix, iy + 1)
            if element_type == "q4":
                elems.append([n00, n10, n11, n01])
            else:
                # Alternate diagonals for balanced CST mesh
                if (ix + iy) % 2 == 0:
                    elems.append([n00, n10, n11])
                    elems.append([n00, n11, n01])
                else:
                    elems.append([n00, n10, n01])
                    elems.append([n10, n11, n01])
    return nodes, np.asarray(elems, dtype=np.int32)


def run_fem_patch_test(
    *,
    element_type: str = "q4",
    plane_mode: str = "plane_stress",
    E: float = 1.0e5,
    nu: float = 0.3,
    thickness: float = 1.0,
    L: float = 4.0,
    H: float = 2.0,
    nx: int = 4,
    ny: int = 3,
    sigma_0: float = 100.0,
    distort_interior: bool = True,
) -> dict[str, Any]:
    """Exact Irons uniform-tension patch test on irregular CST or Q4 mesh."""
    nodes, elements = _build_rect_mesh(L, H, nx, ny, element_type, distort_interior=distort_interior)
    n_nodes = int(nodes.shape[0])
    ndof = 2 * n_nodes

    def nid(ix: int, iy: int) -> int:
        return ix * (ny + 1) + iy

    # Statically determinate BCs permitting free lateral Poisson contraction:
    # u_x(0, y) = 0 along left edge; u_y(0, 0) = 0 at origin
    bcs: dict[int, float] = {}
    for iy in range(ny + 1):
        bcs[2 * nid(0, iy)] = 0.0
    bcs[2 * nid(0, 0) + 1] = 0.0

    # Consistent nodal forces for uniform traction sigma_0 along right edge x = L
    f = np.zeros(ndof, dtype=np.float64)
    for iy in range(ny):
        n0 = nid(nx, iy)
        n1 = nid(nx, iy + 1)
        dy_seg = float(nodes[n1, 1] - nodes[n0, 1])
        seg_force = sigma_0 * thickness * dy_seg
        f[2 * n0] += 0.5 * seg_force
        f[2 * n1] += 0.5 * seg_force

    sol = assemble_and_solve_2d_fem(
        nodes=nodes,
        elements=elements,
        element_type=element_type,
        dirichlet_bcs=bcs,
        nodal_forces=f,
        E=E,
        nu=nu,
        thickness=thickness,
        plane_mode=plane_mode,
    )

    # Exact analytical solution
    if plane_mode == "plane_stress":
        eps_xx_exact = sigma_0 / E
        eps_yy_exact = -nu * eps_xx_exact
        poisson_ratio_expected = -nu
    else:
        eps_xx_exact = (1.0 - nu * nu) * sigma_0 / E
        eps_yy_exact = -(nu * (1.0 + nu)) * sigma_0 / E
        poisson_ratio_expected = -nu / (1.0 - nu)

    u_exact = np.empty(ndof, dtype=np.float64)
    u_exact[0::2] = eps_xx_exact * nodes[:, 0]
    u_exact[1::2] = eps_yy_exact * nodes[:, 1]

    u = sol["displacements"]
    max_disp_err = float(np.max(np.abs(u - u_exact)))
    max_disp_rel_err = max_disp_err / max(float(np.max(np.abs(u_exact))), 1.0e-30)

    strains = sol["element_strains"]
    stresses = sol["element_stresses"]
    vm = sol["element_von_mises"]

    eps_xx_err = float(np.max(np.abs(strains[:, 0] - eps_xx_exact)))
    eps_yy_err = float(np.max(np.abs(strains[:, 1] - eps_yy_exact)))
    gamma_xy_err = float(np.max(np.abs(strains[:, 2])))

    mean_eps_xx = float(np.mean(strains[:, 0]))
    mean_eps_yy = float(np.mean(strains[:, 1]))
    measured_contraction_ratio = mean_eps_yy / mean_eps_xx if abs(mean_eps_xx) > 1.0e-30 else 0.0
    poisson_contraction_err = abs(measured_contraction_ratio - poisson_ratio_expected)

    sxx_err = float(np.max(np.abs(stresses[:, 0] - sigma_0)))
    syy_err = float(np.max(np.abs(stresses[:, 1])))
    txy_err = float(np.max(np.abs(stresses[:, 2])))
    max_stress_err = max(sxx_err, syy_err, txy_err)
    stress_scale = max(abs(sigma_0), 1.0)
    max_stress_rel_err = max_stress_err / stress_scale

    _, vm_exact = _von_mises_2d(sigma_0, 0.0, 0.0, nu, plane_mode)
    vm_err = float(np.max(np.abs(vm - vm_exact)))
    vm_rel_err = vm_err / max(abs(vm_exact), 1.0)

    exact_strain_energy = 0.5 * sigma_0 * eps_xx_exact * L * H * thickness
    energy_rel_err = abs(sol["strain_energy"] - exact_strain_energy) / max(abs(exact_strain_energy), 1.0e-30)

    return {
        "problem": "uniform_tension_patch_test",
        "element_type": element_type,
        "plane_mode": plane_mode,
        "distorted_interior_mesh": distort_interior,
        "parameters": {"E": E, "nu": nu, "thickness": thickness, "L": L, "H": H, "nx": nx, "ny": ny, "sigma_0": sigma_0},
        "mesh": {"n_nodes": sol["n_nodes"], "n_elements": sol["n_elements"], "n_dofs": sol["n_dofs"]},
        "max_displacement_error": max_disp_err,
        "max_displacement_rel_error": max_disp_rel_err,
        "exact_strain_xx": eps_xx_exact,
        "exact_strain_yy": eps_yy_exact,
        "max_strain_xx_error": eps_xx_err,
        "max_strain_yy_error": eps_yy_err,
        "max_shear_strain_error": gamma_xy_err,
        "measured_eps_yy_over_eps_xx": measured_contraction_ratio,
        "expected_eps_yy_over_eps_xx": poisson_ratio_expected,
        "poisson_contraction_error": poisson_contraction_err,
        "max_stress_xx_error": sxx_err,
        "max_stress_yy_error": syy_err,
        "max_shear_stress_error": txy_err,
        "max_stress_error": max_stress_err,
        "max_stress_rel_error": max_stress_rel_err,
        "von_mises_exact": vm_exact,
        "von_mises_max_error": vm_err,
        "von_mises_rel_error": vm_rel_err,
        "strain_energy_fem": sol["strain_energy"],
        "strain_energy_exact": exact_strain_energy,
        "strain_energy_rel_error": energy_rel_err,
        "stiffness_symmetry_rel_error": sol["stiffness_symmetry_rel_error"],
        "stiffness_is_spd": sol["stiffness_is_spd"],
        "min_cholesky_pivot": sol["min_cholesky_pivot"],
        "free_equilibrium_residual": sol["free_equilibrium_residual"],
        "global_force_equilibrium_residual": sol["global_force_equilibrium_residual"],
        "global_moment_equilibrium_residual": sol["global_moment_equilibrium_residual"],
        "clapeyron_rel_error": sol["clapeyron_rel_error"],
        "verified": bool(
            max_disp_err < 1.0e-12
            and max_disp_rel_err < 1.0e-12
            and poisson_contraction_err < 1.0e-12
            and max_stress_rel_err < 1.0e-11
            and vm_rel_err < 1.0e-11
            and sol["stiffness_symmetry_rel_error"] < 1.0e-12
            and sol["stiffness_is_spd"]
            and sol["free_equilibrium_residual"] < 1.0e-11
            and sol["global_force_equilibrium_residual"] < 1.0e-11
            and sol["global_moment_equilibrium_residual"] < 1.0e-11
        ),
    }


def run_fem_cantilever_beam(
    *,
    element_type: str = "q4",
    plane_mode: str = "plane_stress",
    E: float = 1.0e5,
    nu: float = 0.3,
    thickness: float = 1.0,
    L: float = 10.0,
    H: float = 2.0,
    nx: int = 40,
    ny: int = 8,
    load_P: float = 100.0,
) -> dict[str, Any]:
    """Exact 2D Q4/CST cantilever beam bending vs Euler-Bernoulli + Timoshenko analytical theory."""
    nodes, elements = _build_rect_mesh(L, H, nx, ny, element_type, distort_interior=False)
    n_nodes = int(nodes.shape[0])
    ndof = 2 * n_nodes

    def nid(ix: int, iy: int) -> int:
        return ix * (ny + 1) + iy

    # Clamped root at x = 0: u_x = 0, u_y = 0
    bcs: dict[int, float] = {}
    for iy in range(ny + 1):
        n = nid(0, iy)
        bcs[2 * n] = 0.0
        bcs[2 * n + 1] = 0.0

    # Consistent parabolic Saint-Venant shear traction along tip x = L:
    # tau_xy(y) = -(3*P / (2*H*t)) * (1 - (2*y/H - 1)^2), integrating to total -P
    f = np.zeros(ndof, dtype=np.float64)
    gp = (-1.0 / math.sqrt(3.0), 1.0 / math.sqrt(3.0))
    for iy in range(ny):
        n0, n1 = nid(nx, iy), nid(nx, iy + 1)
        y0, y1 = float(nodes[n0, 1]), float(nodes[n1, 1])
        dy = y1 - y0
        for s_g in gp:
            N0 = 0.5 * (1.0 - s_g)
            N1 = 0.5 * (1.0 + s_g)
            yg = N0 * y0 + N1 * y1
            eta_y = 2.0 * yg / H - 1.0
            tau = -(1.5 * load_P / (H * thickness)) * (1.0 - eta_y * eta_y)
            w = 0.5 * dy * thickness
            f[2 * n0 + 1] += w * N0 * tau
            f[2 * n1 + 1] += w * N1 * tau

    sol = assemble_and_solve_2d_fem(
        nodes=nodes,
        elements=elements,
        element_type=element_type,
        dirichlet_bcs=bcs,
        nodal_forces=f,
        E=E,
        nu=nu,
        thickness=thickness,
        plane_mode=plane_mode,
    )

    u = sol["displacements"]
    tip_center_node = nid(nx, ny // 2)
    tip_deflection_fem = float(-u[2 * tip_center_node + 1])

    # Analytical Euler-Bernoulli + Timoshenko shear deflection (rectangular section kappa = 5/6)
    I_sec = thickness * (H ** 3) / 12.0
    A_sec = thickness * H
    G = E / (2.0 * (1.0 + nu))
    E_eff = E if plane_mode == "plane_stress" else E / (1.0 - nu * nu)
    kappa = 5.0 / 6.0

    delta_eb = load_P * (L ** 3) / (3.0 * E_eff * I_sec)
    delta_shear = load_P * L / (kappa * G * A_sec)
    delta_timoshenko = delta_eb + delta_shear

    rel_err_timo = abs(tip_deflection_fem - delta_timoshenko) / abs(delta_timoshenko)
    rel_err_eb = abs(tip_deflection_fem - delta_eb) / abs(delta_eb)

    # Analytical root reaction force +P and root bending moment +P*L (about y-axis / origin)
    # Applied tip load is -P at x=L => applied moment = -P*L => reaction moment = +P*L
    applied_fy = float(np.sum(f[1::2]))
    applied_mz = float(np.sum(nodes[:, 0] * f[1::2] - nodes[:, 1] * f[0::2]))
    expected_root_bending_stress = 6.0 * abs(load_P) * L / (thickness * H * H)

    return {
        "problem": "cantilever_beam_bending",
        "element_type": element_type,
        "plane_mode": plane_mode,
        "parameters": {
            "E": E,
            "nu": nu,
            "thickness": thickness,
            "L": L,
            "H": H,
            "nx": nx,
            "ny": ny,
            "load_P": load_P,
        },
        "mesh": {"n_nodes": sol["n_nodes"], "n_elements": sol["n_elements"], "n_dofs": sol["n_dofs"]},
        "tip_deflection_fem": tip_deflection_fem,
        "tip_deflection_euler_bernoulli": delta_eb,
        "tip_deflection_shear_component": delta_shear,
        "tip_deflection_timoshenko": delta_timoshenko,
        "rel_error_vs_timoshenko": rel_err_timo,
        "rel_error_vs_euler_bernoulli": rel_err_eb,
        "applied_force_fy": applied_fy,
        "reaction_force_fy": sol["reaction_sum_fy"],
        "applied_moment_mz": applied_mz,
        "reaction_moment_mz": sol["reaction_moment_mz"],
        "max_von_mises_stress": sol["max_von_mises_stress"],
        "analytical_root_bending_stress_6PL_over_tH2": expected_root_bending_stress,
        "strain_energy": sol["strain_energy"],
        "clapeyron_rel_error": sol["clapeyron_rel_error"],
        "stiffness_symmetry_rel_error": sol["stiffness_symmetry_rel_error"],
        "stiffness_is_spd": sol["stiffness_is_spd"],
        "min_cholesky_pivot": sol["min_cholesky_pivot"],
        "free_equilibrium_residual": sol["free_equilibrium_residual"],
        "global_force_equilibrium_residual": sol["global_force_equilibrium_residual"],
        "global_moment_equilibrium_residual": sol["global_moment_equilibrium_residual"],
        "verified": bool(
            rel_err_timo < 0.03
            and sol["stiffness_symmetry_rel_error"] < 1.0e-12
            and sol["stiffness_is_spd"]
            and sol["free_equilibrium_residual"] < 1.0e-11
            and sol["global_force_equilibrium_residual"] < 1.0e-11
            and sol["global_moment_equilibrium_residual"] < 1.0e-11
            and sol["clapeyron_rel_error"] < 1.0e-11
        ),
    }


def _run_fem_custom(params: Mapping[str, Any], *, E: float, nu: float, thickness: float, element_type: str, plane_mode: str) -> dict[str, Any]:
    """Run arbitrary user-defined 2D CST/Q4 FEM mesh with Dirichlet BCs & nodal loads."""
    raw_nodes = params.get("nodes")
    raw_elems = params.get("elements")
    raw_bcs = params.get("dirichlet_bcs")
    raw_forces = params.get("nodal_forces", [])

    if not isinstance(raw_nodes, (list, tuple)) or len(raw_nodes) < 3 or len(raw_nodes) > MAX_FEM_NODES:
        raise MaterialsOracleError(f"'nodes' must be a list of [x, y] pairs with length in [3, {MAX_FEM_NODES}]")
    if not isinstance(raw_elems, (list, tuple)) or len(raw_elems) < 1 or len(raw_elems) > MAX_FEM_ELEMENTS:
        raise MaterialsOracleError(f"'elements' must be a list of index tuples with length in [1, {MAX_FEM_ELEMENTS}]")
    if not isinstance(raw_bcs, (list, tuple)) or len(raw_bcs) < 3 or len(raw_bcs) > MAX_FEM_BCS:
        raise MaterialsOracleError(f"'dirichlet_bcs' must be a list with length in [3, {MAX_FEM_BCS}]")
    if not isinstance(raw_forces, (list, tuple)) or len(raw_forces) > MAX_FEM_FORCES:
        raise MaterialsOracleError(f"'nodal_forces' must be a list with length <= {MAX_FEM_FORCES}")

    nodes_list: list[list[float]] = []
    for idx, pt in enumerate(raw_nodes):
        if not isinstance(pt, (list, tuple)) or len(pt) != 2:
            raise MaterialsOracleError(f"nodes[{idx}] must be [x, y]")
        nodes_list.append([_req_float(pt[0], f"nodes[{idx}][0]"), _req_float(pt[1], f"nodes[{idx}][1]")])
    nodes = np.asarray(nodes_list, dtype=np.float64)
    n_nodes = len(nodes_list)

    n_el_nodes = 3 if element_type == "cst" else 4
    elems_list: list[list[int]] = []
    for idx, el in enumerate(raw_elems):
        if not isinstance(el, (list, tuple)) or len(el) != n_el_nodes:
            raise MaterialsOracleError(f"elements[{idx}] must have {n_el_nodes} node indices for {element_type}")
        elems_list.append([_req_int(v, f"elements[{idx}][{j}]", min_val=0, max_val=n_nodes - 1) for j, v in enumerate(el)])
    elements = np.asarray(elems_list, dtype=np.int32)

    bcs: dict[int, float] = {}
    for idx, bc in enumerate(raw_bcs):
        if not isinstance(bc, Mapping):
            raise MaterialsOracleError(f"dirichlet_bcs[{idx}] must be an object with 'node', 'dof', 'value'")
        _validate_allowed_keys(bc, frozenset({"node", "dof", "value"}), f"dirichlet_bcs[{idx}]")
        n_id = _req_int(bc.get("node"), f"dirichlet_bcs[{idx}].node", min_val=0, max_val=n_nodes - 1)
        raw_dof = bc.get("dof")
        if raw_dof in (0, "x", "ux"):
            dof_off = 0
        elif raw_dof in (1, "y", "uy"):
            dof_off = 1
        else:
            raise MaterialsOracleError(f"dirichlet_bcs[{idx}].dof must be 0/'x' or 1/'y'")
        val = _req_float(bc.get("value", 0.0), f"dirichlet_bcs[{idx}].value")
        bcs[2 * n_id + dof_off] = val

    f = np.zeros(2 * n_nodes, dtype=np.float64)
    for idx, nf in enumerate(raw_forces):
        if not isinstance(nf, Mapping):
            raise MaterialsOracleError(f"nodal_forces[{idx}] must be an object with 'node', 'fx', 'fy'")
        _validate_allowed_keys(nf, frozenset({"node", "fx", "fy"}), f"nodal_forces[{idx}]")
        n_id = _req_int(nf.get("node"), f"nodal_forces[{idx}].node", min_val=0, max_val=n_nodes - 1)
        fx = _req_float(nf.get("fx", 0.0), f"nodal_forces[{idx}].fx")
        fy = _req_float(nf.get("fy", 0.0), f"nodal_forces[{idx}].fy")
        f[2 * n_id] += fx
        f[2 * n_id + 1] += fy

    sol = assemble_and_solve_2d_fem(
        nodes=nodes,
        elements=elements,
        element_type=element_type,
        dirichlet_bcs=bcs,
        nodal_forces=f,
        E=E,
        nu=nu,
        thickness=thickness,
        plane_mode=plane_mode,
    )
    return {
        "problem": "custom",
        "element_type": element_type,
        "plane_mode": plane_mode,
        "parameters": {"E": E, "nu": nu, "thickness": thickness},
        "mesh": {"n_nodes": sol["n_nodes"], "n_elements": sol["n_elements"], "n_dofs": sol["n_dofs"]},
        "displacements_xy": sol["displacements"].reshape((n_nodes, 2)).tolist(),
        "element_strains": sol["element_strains"].tolist(),
        "element_stresses": sol["element_stresses"].tolist(),
        "element_sigma_zz": sol["element_sigma_zz"].tolist(),
        "element_von_mises": sol["element_von_mises"].tolist(),
        "max_displacement": sol["max_displacement"],
        "max_von_mises_stress": sol["max_von_mises_stress"],
        "strain_energy": sol["strain_energy"],
        "clapeyron_rel_error": sol["clapeyron_rel_error"],
        "stiffness_symmetry_rel_error": sol["stiffness_symmetry_rel_error"],
        "stiffness_is_spd": sol["stiffness_is_spd"],
        "min_cholesky_pivot": sol["min_cholesky_pivot"],
        "free_equilibrium_residual": sol["free_equilibrium_residual"],
        "global_force_equilibrium_residual": sol["global_force_equilibrium_residual"],
        "global_moment_equilibrium_residual": sol["global_moment_equilibrium_residual"],
        "verified": bool(
            sol["stiffness_symmetry_rel_error"] < 1.0e-12
            and sol["stiffness_is_spd"]
            and sol["free_equilibrium_residual"] < 1.0e-11
            and sol["global_force_equilibrium_residual"] < 1.0e-11
            and sol["global_moment_equilibrium_residual"] < 1.0e-11
        ),
    }


_FEM_ALLOWED_KEYS: frozenset[str] = frozenset(
    {
        "problem",
        "element_type",
        "plane_mode",
        "E",
        "nu",
        "thickness",
        "length",
        "L",
        "height",
        "H",
        "nx",
        "ny",
        "sigma_0",
        "traction",
        "load_P",
        "load",
        "distort_interior",
        "nodes",
        "elements",
        "dirichlet_bcs",
        "nodal_forces",
    }
)


def solve_fem_2d_linear_elasticity(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 3: Exact 2D CST/Q4 Linear-Elasticity FEM Solver (Patch Test, Cantilever, Custom)."""
    t0 = time.perf_counter()
    _validate_allowed_keys(params, _FEM_ALLOWED_KEYS, "fem_2d_linear_elasticity")

    problem = _req_str(
        params.get("problem", "both"),
        "problem",
        allowed=("both", "patch_test", "cantilever", "custom"),
    )
    element_type = _req_str(params.get("element_type", "q4"), "element_type", allowed=("cst", "q4"))
    plane_mode = _req_str(
        params.get("plane_mode", "plane_stress"),
        "plane_mode",
        allowed=("plane_stress", "plane_strain"),
    )
    E = _req_float(
        params.get("E", 1.0e5),
        "E",
        min_val=MIN_YOUNGS_MODULUS,
        max_val=MAX_YOUNGS_MODULUS,
        strict_min=True,
    )
    nu = _req_float(
        params.get("nu", 0.3),
        "nu",
        min_val=MIN_POISSON_EXCLUSIVE,
        max_val=MAX_POISSON_EXCLUSIVE,
        strict_min=True,
        strict_max=True,
    )
    thickness = _req_float(
        params.get("thickness", 1.0),
        "thickness",
        min_val=MIN_GEOM_DIM,
        max_val=MAX_GEOM_DIM,
        strict_min=True,
    )

    res: dict[str, Any] = {
        "ok": True,
        "action": "fem_2d_linear_elasticity",
        "problem": problem,
        "oracle": ORACLE_NAME,
        "tool_number": TOOL_NUMBER,
        "engine_number": ENGINE_NUMBER,
        "schema_version": SCHEMA_VERSION,
        "owner_sovereign": owner_sovereign_contract(),
    }

    if problem == "patch_test":
        L = _req_float(params.get("L", params.get("length", 4.0)), "L", min_val=MIN_GEOM_DIM, max_val=MAX_GEOM_DIM, strict_min=True)
        H = _req_float(params.get("H", params.get("height", 2.0)), "H", min_val=MIN_GEOM_DIM, max_val=MAX_GEOM_DIM, strict_min=True)
        nx = _req_int(params.get("nx", 4), "nx", min_val=1, max_val=MAX_FEM_NX)
        ny = _req_int(params.get("ny", 3), "ny", min_val=1, max_val=MAX_FEM_NY)
        if (nx + 1) * (ny + 1) > MAX_FEM_NODES or (nx * ny * (2 if element_type == "cst" else 1)) > MAX_FEM_ELEMENTS:
            raise MaterialsOracleError(f"Mesh ({nx}x{ny}, {element_type}) exceeds node/element caps")
        sigma_0 = _req_float(params.get("sigma_0", params.get("traction", 100.0)), "sigma_0", min_val=-1.0e12, max_val=1.0e12)
        if abs(sigma_0) < 1.0e-12:
            raise MaterialsOracleError("'sigma_0' traction must be non-zero for patch test")
        distort = _req_bool(params.get("distort_interior", True), "distort_interior")
        pt = run_fem_patch_test(
            element_type=element_type,
            plane_mode=plane_mode,
            E=E,
            nu=nu,
            thickness=thickness,
            L=L,
            H=H,
            nx=nx,
            ny=ny,
            sigma_0=sigma_0,
            distort_interior=distort,
        )
        res["patch_test"] = pt
        res["verified"] = bool(pt["verified"])
    elif problem == "cantilever":
        L = _req_float(params.get("L", params.get("length", 10.0)), "L", min_val=MIN_GEOM_DIM, max_val=MAX_GEOM_DIM, strict_min=True)
        H = _req_float(params.get("H", params.get("height", 2.0)), "H", min_val=MIN_GEOM_DIM, max_val=MAX_GEOM_DIM, strict_min=True)
        nx = _req_int(params.get("nx", 40), "nx", min_val=2, max_val=MAX_FEM_NX)
        ny = _req_int(params.get("ny", 8), "ny", min_val=2, max_val=MAX_FEM_NY)
        if (nx + 1) * (ny + 1) > MAX_FEM_NODES or (nx * ny * (2 if element_type == "cst" else 1)) > MAX_FEM_ELEMENTS:
            raise MaterialsOracleError(f"Mesh ({nx}x{ny}, {element_type}) exceeds node/element caps")
        load_P = _req_float(params.get("load_P", params.get("load", 100.0)), "load_P", min_val=-1.0e12, max_val=1.0e12)
        if abs(load_P) < 1.0e-12:
            raise MaterialsOracleError("'load_P' must be non-zero for cantilever bending")
        cb = run_fem_cantilever_beam(
            element_type=element_type,
            plane_mode=plane_mode,
            E=E,
            nu=nu,
            thickness=thickness,
            L=L,
            H=H,
            nx=nx,
            ny=ny,
            load_P=load_P,
        )
        res["cantilever"] = cb
        res["verified"] = bool(cb["verified"])
    elif problem == "custom":
        cu = _run_fem_custom(params, E=E, nu=nu, thickness=thickness, element_type=element_type, plane_mode=plane_mode)
        res["custom"] = cu
        res["verified"] = bool(cu["verified"])
    else:  # "both"
        distort = _req_bool(params.get("distort_interior", True), "distort_interior")
        pt_cst = run_fem_patch_test(
            element_type="cst",
            plane_mode=plane_mode,
            E=E,
            nu=nu,
            thickness=thickness,
            distort_interior=distort,
        )
        pt_q4 = run_fem_patch_test(
            element_type="q4",
            plane_mode=plane_mode,
            E=E,
            nu=nu,
            thickness=thickness,
            distort_interior=distort,
        )
        cb_q4 = run_fem_cantilever_beam(
            element_type="q4",
            plane_mode=plane_mode,
            E=E,
            nu=nu,
            thickness=thickness,
        )
        res["patch_test_cst"] = pt_cst
        res["patch_test_q4"] = pt_q4
        res["cantilever_q4"] = cb_q4
        res["verified"] = bool(pt_cst["verified"] and pt_q4["verified"] and cb_q4["verified"])

    res["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
    return _finalize_result(res)


# ===========================================================================
# Subsystem 4: Tamper-Evident SHA-256 Certification & Receipt Verification
# ===========================================================================
def _seal_receipt(payload: dict[str, Any]) -> dict[str, Any]:
    clean_payload = _sanitize_for_strict_json(payload)
    payload_bytes = json.dumps(clean_payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    payload_sha = hashlib.sha256(payload_bytes).hexdigest()

    envelope_core: dict[str, Any] = {
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "oracle": ORACLE_NAME,
        "module": MODULE_NAME,
        "version": ORACLE_VERSION,
        "tool_number": TOOL_NUMBER,
        "engine_number": ENGINE_NUMBER,
        "engine_id": ENGINE_ID,
        "wave": WAVE_TAG,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "owner_sovereign": owner_sovereign_contract(),
        "payload": clean_payload,
        "payload_sha256": payload_sha,
    }
    envelope_bytes = json.dumps(envelope_core, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    envelope_core["receipt_sha256"] = hashlib.sha256(envelope_bytes).hexdigest()
    return envelope_core


def verify_materials_crystal_fem_receipt(receipt_or_path: Path | str | Mapping[str, Any]) -> dict[str, Any]:
    """Constant-time tamper verification of a certification receipt JSON file or dict."""
    try:
        file_sha = None
        file_bytes = None
        if isinstance(receipt_or_path, (Path, str)):
            p = Path(receipt_or_path)
            raw_bytes = p.read_bytes()
            file_bytes = len(raw_bytes)
            file_sha = hashlib.sha256(raw_bytes).hexdigest()
            doc = json.loads(raw_bytes.decode("utf-8"))
        elif isinstance(receipt_or_path, Mapping):
            doc = dict(receipt_or_path)
        else:
            return {"valid": False, "error": "Unsupported receipt input type"}

        if not isinstance(doc, dict):
            return {"valid": False, "error": "Receipt must be a JSON object"}
        if "payload" not in doc or "payload_sha256" not in doc or "receipt_sha256" not in doc:
            return {"valid": False, "error": "Receipt missing required cryptographic fields"}

        payload_bytes = json.dumps(doc["payload"], sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
        calc_payload_sha = hashlib.sha256(payload_bytes).hexdigest()
        payload_ok = hmac.compare_digest(str(doc["payload_sha256"]), calc_payload_sha)

        core_copy = {k: v for k, v in doc.items() if k != "receipt_sha256"}
        env_bytes = json.dumps(core_copy, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
        calc_receipt_sha = hashlib.sha256(env_bytes).hexdigest()
        receipt_ok = hmac.compare_digest(str(doc["receipt_sha256"]), calc_receipt_sha)

        all_verified = bool(doc["payload"].get("all_verified") is True)
        owner_ok = bool(doc.get("owner_sovereign", {}).get("base_weight_mutation") == 0.0)
        valid = bool(payload_ok and receipt_ok and all_verified and owner_ok)
        return _finalize_result(
            {
                "valid": valid,
                "payload_sha256_match": payload_ok,
                "receipt_sha256_match": receipt_ok,
                "all_verified": all_verified,
                "owner_sovereign_ok": owner_ok,
                "file_sha256": file_sha,
                "file_bytes": file_bytes,
            }
        )
    except Exception as exc:
        return {"valid": False, "error": _truncate_error(f"{type(exc).__name__}: {exc}")}


verify_receipt = verify_materials_crystal_fem_receipt


def solve_certify_materials_crystal_fem_suite(params: Mapping[str, Any]) -> dict[str, Any]:
    """Run all 17 mathematical & physical certification checks and optionally write SHA-256 receipt."""
    t0 = time.perf_counter()
    _validate_allowed_keys(params, frozenset({"write_cert", "out_path"}), "certify_materials_crystal_fem_suite")
    write_cert = _req_bool(params.get("write_cert", False), "write_cert")
    out_path_raw = params.get("out_path")

    # 1. Crystal lattice, Graphene TB, Haldane Chern Insulator
    gr = compute_graphene_tight_binding(a=1.42, t=2.7, hbar=1.0, n_path_per_seg=32)
    b3d = compute_bravais_3d_duality_check(a=4.0)
    ha_p1 = compute_haldane_chern_insulator(a=1.42, t1=1.0, t2=0.2, phi=0.5 * math.pi, M=0.0, nk=32, include_phase_diagram=True)
    ha_m1 = compute_haldane_chern_insulator(a=1.42, t1=1.0, t2=0.2, phi=-0.5 * math.pi, M=0.0, nk=32, include_phase_diagram=False)
    ha_0 = compute_haldane_chern_insulator(a=1.42, t1=1.0, t2=0.2, phi=0.5 * math.pi, M=2.0, nk=32, include_phase_diagram=False)

    # 2. Phonon dispersion & Debye specific heat
    ph = compute_diatomic_phonon_dispersion(m1=2.0, m2=1.0, K=1.0, a=1.0, n_q=101)
    ph_eq = compute_diatomic_phonon_dispersion(m1=1.5, m2=1.5, K=2.0, a=1.0, n_q=51)
    db = compute_debye_specific_heat(theta_D=343.0, N_kB=1.0, gl_order=32, T_low_ratio=0.01, T_high_ratio=500.0)

    # 3. 2D Linear-Elasticity FEM (CST & Q4 irregular patch tests, plane stress & strain, Q4 cantilever)
    pt_cst_ps = run_fem_patch_test(element_type="cst", plane_mode="plane_stress", E=1.0e5, nu=0.3, distort_interior=True)
    pt_q4_ps = run_fem_patch_test(element_type="q4", plane_mode="plane_stress", E=1.0e5, nu=0.3, distort_interior=True)
    pt_q4_pe = run_fem_patch_test(element_type="q4", plane_mode="plane_strain", E=2.1e11, nu=0.28, sigma_0=1.0e6, distort_interior=True)
    cb_q4_ps = run_fem_cantilever_beam(element_type="q4", plane_mode="plane_stress", E=1.0e5, nu=0.3, L=10.0, H=2.0, nx=40, ny=8, load_P=100.0)
    cb_q4_pe = run_fem_cantilever_beam(element_type="q4", plane_mode="plane_strain", E=1.0e5, nu=0.3, L=10.0, H=2.0, nx=40, ny=8, load_P=100.0)

    owner_c = owner_sovereign_contract()
    checks: dict[str, bool] = {
        "bravais_2d_honeycomb_reciprocal_orthogonality_sub_1e14": bool(
            gr["lattice"]["orthogonality_error"] < 1.0e-14 and gr["lattice"]["volume_duality_rel_error"] < 1.0e-13
        ),
        "bravais_3d_fcc_bcc_reciprocal_orthogonality_and_duality_sub_1e14": bool(b3d["verified"]),
        "graphene_dirac_zero_gap_at_K_and_Kprime_sub_1e14": bool(
            gr["dirac_point_K"]["max_abs_energy_K"] < 1.0e-14 and gr["dirac_point_K"]["max_abs_energy_K_prime"] < 1.0e-14
        ),
        "graphene_van_hove_saddle_at_M_exact_t_and_hessian": bool(
            gr["van_hove_saddle_M"]["abs_energy_error"] < 1.0e-14 and gr["van_hove_saddle_M"]["is_saddle_point"]
        ),
        "graphene_fermi_velocity_linear_cone_3at_over_2hbar": bool(
            gr["fermi_velocity"]["v_F_rel_error"] < 1.0e-8 and gr["fermi_velocity"]["v_F_anisotropy"] < 1.0e-8
        ),
        "haldane_periodic_bloch_gauge_exact_sub_1e14": bool(
            ha_p1["periodic_gauge_error"] < 1.0e-14 and gr["periodic_gauge_error"] < 1.0e-14
        ),
        "haldane_fhs_chern_quantization_plus1_minus1_zero_sub_1e12": bool(
            ha_p1["chern_valence_int"] == 1
            and ha_p1["quantization_error"] < 1.0e-12
            and ha_m1["chern_valence_int"] == -1
            and ha_m1["quantization_error"] < 1.0e-12
            and ha_0["chern_valence_int"] == 0
            and ha_0["quantization_error"] < 1.0e-12
        ),
        "haldane_topological_phase_transition_at_3sqrt3_t2_sinphi": bool(
            ha_p1["phase_diagram"]["all_probes_verified"] and ha_p1["phase_diagram"]["gap_closes_at_Mc"]
        ),
        "haldane_chern_gauge_invariance_and_band_sum_zero": bool(
            ha_p1["gauge_invariance_error"] < 1.0e-12
            and ha_p1["band_sum_error"] < 1.0e-12
            and ha_m1["gauge_invariance_error"] < 1.0e-12
            and ha_m1["band_sum_error"] < 1.0e-12
        ),
        "phonon_diatomic_dynamical_matrix_dispersion_and_zone_gap_exact": bool(
            ph["hermiticity_error"] < 1.0e-14
            and ph["dispersion_max_error"] < 1.0e-13
            and ph["zone_boundary_q_pi_over_a"]["band_gap_error"] < 1.0e-13
            and ph_eq["zone_boundary_q_pi_over_a"]["band_gap_numeric"] < 1.0e-13
        ),
        "phonon_diatomic_speed_of_sound_and_group_velocity_exact": bool(
            ph["speed_of_sound"]["v_s_rel_error"] < 1.0e-9
            and abs(ph["zone_boundary_q_pi_over_a"]["group_velocity_acoustic_bz"]) < 1.0e-9
            and abs(ph["zone_boundary_q_pi_over_a"]["group_velocity_optical_bz"]) < 1.0e-9
        ),
        "debye_specific_heat_low_T_cubed_and_high_T_dulong_petit_sub_1e6": bool(
            db["low_T_cubed_limit"]["rel_error"] < 1.0e-6
            and db["low_T_cubed_limit"]["exponent_error_from_3"] < 1.0e-6
            and db["high_T_dulong_petit_limit"]["dulong_petit_rel_error"] < 1.0e-6
            and db["high_T_dulong_petit_limit"]["bernoulli_expansion_rel_error"] < 1.0e-10
            and db["monotonic_verified"]
        ),
        "fem_cst_irregular_patch_test_plane_stress_sub_1e12": bool(pt_cst_ps["verified"]),
        "fem_q4_irregular_patch_test_plane_stress_and_strain_sub_1e12": bool(
            pt_q4_ps["verified"] and pt_q4_pe["verified"]
        ),
        "fem_q4_cantilever_timoshenko_match_sub_3pct_and_equilibrium_sub_1e11": bool(
            cb_q4_ps["verified"] and cb_q4_pe["verified"]
        ),
        "fem_stiffness_symmetry_sub_1e12_spd_and_clapeyron_energy": bool(
            pt_cst_ps["stiffness_symmetry_rel_error"] < 1.0e-12
            and pt_q4_ps["stiffness_symmetry_rel_error"] < 1.0e-12
            and cb_q4_ps["stiffness_symmetry_rel_error"] < 1.0e-12
            and pt_cst_ps["stiffness_is_spd"]
            and pt_q4_ps["stiffness_is_spd"]
            and cb_q4_ps["stiffness_is_spd"]
            and cb_q4_ps["clapeyron_rel_error"] < 1.0e-11
        ),
        "owner_sovereign_base_weight_mutation_zero": bool(owner_c["base_weight_mutation"] == 0.0),
    }

    checks_passed = sum(1 for v in checks.values() if v)
    checks_total = len(checks)
    all_verified = checks_passed == checks_total
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    summary = {
        "bravais_2d_ortho_err": gr["lattice"]["orthogonality_error"],
        "bravais_3d_max_ortho_err": b3d["max_orthogonality_error"],
        "fcc_recip_is_bcc_err": b3d["fcc_reciprocal_equals_bcc_error"],
        "graphene_abs_E_K": gr["dirac_point_K"]["max_abs_energy_K"],
        "graphene_abs_E_M_err": gr["van_hove_saddle_M"]["abs_energy_error"],
        "graphene_vF_rel_err": gr["fermi_velocity"]["v_F_rel_error"],
        "graphene_vF_si_m_per_s": gr["fermi_velocity"]["v_F_si_m_per_s_if_angstrom_eV"],
        "haldane_chern_plus1": ha_p1["chern_valence"],
        "haldane_chern_minus1": ha_m1["chern_valence"],
        "haldane_chern_trivial": ha_0["chern_valence"],
        "haldane_max_quantization_err": max(
            ha_p1["quantization_error"], ha_m1["quantization_error"], ha_0["quantization_error"]
        ),
        "haldane_Mc_gap_closing": min(
            ha_p1["phase_diagram"]["gap_at_exact_Mc_K"],
            ha_p1["phase_diagram"]["gap_at_exact_Mc_K_prime"],
        ),
        "phonon_dispersion_max_err": ph["dispersion_max_error"],
        "phonon_zone_gap_numeric": ph["zone_boundary_q_pi_over_a"]["band_gap_numeric"],
        "phonon_zone_gap_err": ph["zone_boundary_q_pi_over_a"]["band_gap_error"],
        "phonon_v_s_rel_err": ph["speed_of_sound"]["v_s_rel_error"],
        "debye_low_T_cubed_rel_err": db["low_T_cubed_limit"]["rel_error"],
        "debye_low_T_exponent": db["low_T_cubed_limit"]["measured_power_law_exponent"],
        "debye_high_T_dulong_petit_rel_err": db["high_T_dulong_petit_limit"]["dulong_petit_rel_error"],
        "fem_cst_patch_disp_err": pt_cst_ps["max_displacement_error"],
        "fem_cst_patch_stress_err": pt_cst_ps["max_stress_error"],
        "fem_q4_patch_ps_disp_err": pt_q4_ps["max_displacement_error"],
        "fem_q4_patch_ps_poisson_err": pt_q4_ps["poisson_contraction_error"],
        "fem_q4_patch_pe_disp_err": pt_q4_pe["max_displacement_error"],
        "fem_q4_cantilever_ps_tip_fem": cb_q4_ps["tip_deflection_fem"],
        "fem_q4_cantilever_ps_tip_timoshenko": cb_q4_ps["tip_deflection_timoshenko"],
        "fem_q4_cantilever_ps_rel_err_pct": round(cb_q4_ps["rel_error_vs_timoshenko"] * 100.0, 4),
        "fem_q4_cantilever_pe_rel_err_pct": round(cb_q4_pe["rel_error_vs_timoshenko"] * 100.0, 4),
        "fem_q4_cantilever_eq_residual": max(
            cb_q4_ps["free_equilibrium_residual"],
            cb_q4_ps["global_force_equilibrium_residual"],
            cb_q4_ps["global_moment_equilibrium_residual"],
        ),
        "fem_stiffness_sym_err": max(
            pt_cst_ps["stiffness_symmetry_rel_error"],
            pt_q4_ps["stiffness_symmetry_rel_error"],
            cb_q4_ps["stiffness_symmetry_rel_error"],
        ),
        "base_weight_mutation": owner_c["base_weight_mutation"],
    }

    payload: dict[str, Any] = {
        "ok": all_verified,
        "action": "certify_materials_crystal_fem_suite",
        "mode": "certify_materials_crystal_fem_suite",
        "oracle": ORACLE_NAME,
        "tool_number": TOOL_NUMBER,
        "engine_number": ENGINE_NUMBER,
        "engine_id": ENGINE_ID,
        "version": ORACLE_VERSION,
        "wave": WAVE_TAG,
        "schema_version": SCHEMA_VERSION,
        "all_verified": all_verified,
        "verified": all_verified,
        "checks": checks,
        "checks_passed": checks_passed,
        "checks_total": checks_total,
        "elapsed_ms": elapsed_ms,
        "base_weight_mutation": owner_c["base_weight_mutation"],
        "summary": summary,
    }
    receipt = _seal_receipt(payload)

    out: dict[str, Any] = dict(payload)
    out["owner_sovereign"] = owner_c
    out["receipt"] = receipt
    out["payload_sha256"] = receipt["payload_sha256"]
    out["receipt_sha256"] = receipt["receipt_sha256"]

    if write_cert:
        cert_path = _resolve_safe_cert_path(out_path_raw)
        cert_path.parent.mkdir(parents=True, exist_ok=True)
        cert_text = _strict_dumps(receipt, indent=2, sort_keys=True) + "\n"
        cert_path.write_text(cert_text, encoding="utf-8")
        out["cert_path"] = str(cert_path)
        out["cert_bytes"] = len(cert_text.encode("utf-8"))
        out["cert_file_sha256"] = hashlib.sha256(cert_text.encode("utf-8")).hexdigest()

    return _finalize_result(out)


# ===========================================================================
# OpenAI Tool Schema
# ===========================================================================
OPENAI_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": ORACLE_NAME,
        "description": (
            "Tool #120 / Super-Engine #74: Computational Materials Science, Crystal "
            "Tight-Binding Band Structure (Graphene Dirac cone & M-point saddle), "
            "Haldane Chern Insulator (Fukui-Hatsugai-Suzuki quantized Chern number), "
            "1D Diatomic Phonon Dispersion & Debye Specific Heat, and 2D CST/Q4 "
            "Linear-Elasticity FEM Solver (Plane Stress/Strain Patch Test & Cantilever)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": list(SUPPORTED_ACTIONS),
                    "description": "Materials science / FEM computational action to execute.",
                },
                "params": {
                    "type": "object",
                    "description": "Action-specific parameter object (or flattened at top level).",
                },
            },
            "required": ["action"],
            "additionalProperties": True,
        },
    },
}
TOOL_SCHEMA = OPENAI_TOOL_SCHEMA
MATERIALS_CRYSTAL_FEM_TOOL_SCHEMA = OPENAI_TOOL_SCHEMA


def get_openai_tool_schema() -> dict[str, Any]:
    return json.loads(json.dumps(OPENAI_TOOL_SCHEMA))


# ===========================================================================
# Unified Fail-Closed Entrypoints (`run_materials_crystal_fem_oracle`, `run_tool`)
# ===========================================================================
_ACTION_HANDLERS: dict[str, Callable[[Mapping[str, Any]], dict[str, Any]]] = {
    "crystal_tight_binding_and_chern": solve_crystal_tight_binding_and_chern,
    "phonon_dispersion_and_debye": solve_phonon_dispersion_and_debye,
    "fem_2d_linear_elasticity": solve_fem_2d_linear_elasticity,
    "certify_materials_crystal_fem_suite": solve_certify_materials_crystal_fem_suite,
}


def run_materials_crystal_fem_oracle(params: Any = _PARAMS_UNSET) -> dict[str, Any]:
    """Unified single-argument fail-closed entrypoint accepting dict/mapping or JSON string.

    Uses `_PARAMS_UNSET` sentinel to strictly reject explicit `params=None` as well as
    omitted arguments, malformed JSON, unknown actions/keys, non-finite floats, and
    resource-cap violations with zero unhandled exceptions.
    """
    action_name: str | None = None
    try:
        if params is _PARAMS_UNSET:
            return _fail("Missing required 'params' object containing 'action'", error_code="MISSING_PARAMS")
        if params is None:
            return _fail("'params' must be a dict/mapping or JSON object string, not None", error_code="INVALID_PARAMS")

        if isinstance(params, str):
            if len(params.encode("utf-8", errors="ignore")) > MAX_JSON_ARG_BYTES:
                return _fail(
                    f"JSON arguments exceed maximum size ({MAX_JSON_ARG_BYTES} bytes)",
                    error_code="SIZE_CAP_EXCEEDED",
                )
            try:
                parsed = json.loads(params)
            except Exception as exc:
                return _fail(f"Malformed JSON arguments: {exc}", error_code="MALFORMED_JSON")
            if not isinstance(parsed, dict):
                return _fail("JSON arguments must decode to a JSON object", error_code="INVALID_PARAMS")
            arg_dict: dict[str, Any] = parsed
        elif isinstance(params, Mapping):
            arg_dict = dict(params)
        else:
            return _fail(
                f"'params' must be a dict/mapping or JSON object string, got {type(params).__name__}",
                error_code="INVALID_PARAMS",
            )

        _check_input_tree(arg_dict)

        has_action = "action" in arg_dict
        has_mode = "mode" in arg_dict
        action_val = arg_dict.get("action")
        mode_val = arg_dict.get("mode")
        if has_action and has_mode and action_val is not None and mode_val is not None:
            if str(action_val).strip() != str(mode_val).strip():
                return _fail(
                    f"Conflicting 'action' ({action_val!r}) and 'mode' ({mode_val!r}) specified",
                    error_code="CONFLICTING_ACTION",
                )
        chosen = action_val if has_action else mode_val
        if not isinstance(chosen, str) or not chosen.strip():
            return _fail("Missing required non-empty string 'action' field", error_code="MISSING_ACTION")
        action_name = chosen.strip()
        if action_name not in _ACTION_HANDLERS:
            return _fail(
                f"Unknown action {action_name!r}; supported actions: {list(SUPPORTED_ACTIONS)}",
                action=action_name,
                error_code="UNKNOWN_ACTION",
            )

        if "params" in arg_dict:
            raw_inner = arg_dict["params"]
            if raw_inner is None:
                return _fail(
                    "Nested 'params' must be a JSON object or JSON string, not None",
                    action=action_name,
                    error_code="INVALID_PARAMS",
                )
            if isinstance(raw_inner, str):
                if len(raw_inner.encode("utf-8", errors="ignore")) > MAX_JSON_ARG_BYTES:
                    return _fail(
                        f"JSON 'params' exceeds maximum size ({MAX_JSON_ARG_BYTES} bytes)",
                        action=action_name,
                        error_code="SIZE_CAP_EXCEEDED",
                    )
                try:
                    decoded = json.loads(raw_inner)
                except Exception as exc:
                    return _fail(f"Malformed JSON 'params': {exc}", action=action_name, error_code="MALFORMED_JSON")
                if not isinstance(decoded, dict):
                    return _fail(
                        "JSON 'params' must decode to a JSON object",
                        action=action_name,
                        error_code="INVALID_PARAMS",
                    )
                inner_params = decoded
                _check_input_tree(inner_params)
            elif isinstance(raw_inner, Mapping):
                inner_params = dict(raw_inner)
            else:
                return _fail(
                    f"Nested 'params' must be a dict/mapping or JSON string, got {type(raw_inner).__name__}",
                    action=action_name,
                    error_code="INVALID_PARAMS",
                )
            extra_top = [k for k in arg_dict.keys() if k not in ("action", "mode", "params")]
            if extra_top:
                return _fail(
                    f"Unexpected top-level keys alongside nested 'params': {extra_top[:6]}",
                    action=action_name,
                    error_code="INVALID_PARAMS",
                )
        else:
            inner_params = {k: v for k, v in arg_dict.items() if k not in ("action", "mode")}

        return _ACTION_HANDLERS[action_name](inner_params)
    except (MaterialsOracleError, ValueError, TypeError, LinAlgError, OverflowError, ZeroDivisionError) as exc:
        return _fail(f"{type(exc).__name__}: {exc}", action=action_name, error_code="VALIDATION_ERROR")
    except Exception as exc:  # fail-closed ultimate guard against any unforeseen runtime failure
        return _fail(f"{type(exc).__name__}: {exc}", action=action_name, error_code="INTERNAL_ERROR")


run_tool = run_materials_crystal_fem_oracle
dispatch = run_materials_crystal_fem_oracle
dispatch_materials_crystal_fem_oracle = run_materials_crystal_fem_oracle


def execute_tool(action: str, params: Any = _PARAMS_UNSET) -> dict[str, Any]:
    """Two-argument fail-closed wrapper `(action, params)` preserving `_PARAMS_UNSET` vs `None`."""
    if not isinstance(action, str) or not action.strip():
        return _fail("Argument 'action' must be a non-empty string", error_code="MISSING_ACTION")
    if params is _PARAMS_UNSET:
        return run_materials_crystal_fem_oracle({"action": action.strip()})
    if params is None:
        return _fail("'params' must be a dict/mapping or JSON object string, not None", action=action.strip(), error_code="INVALID_PARAMS")
    return run_materials_crystal_fem_oracle({"action": action.strip(), "params": params})


def certify_materials_crystal_fem_oracle(out_path: str | Path | None = None) -> dict[str, Any]:
    """Run full deterministic certification and seal SHA-256 receipt inside audits/."""
    target = out_path if out_path is not None else (LAB_ROOT / DEFAULT_CERT_REL_PATH)
    res = solve_certify_materials_crystal_fem_suite({"write_cert": True, "out_path": str(target)})
    return res["receipt"]


certify_oracle = certify_materials_crystal_fem_oracle
run_certification = certify_materials_crystal_fem_oracle


def run_canonical_demo() -> dict[str, Any]:
    """Run deterministic end-to-end verification demo without writing files."""
    return solve_certify_materials_crystal_fem_suite({"write_cert": False})


# ---------------------------------------------------------------------------
# CLI Entrypoint (`--out`, `--certify`, `--verify-receipt`, `--schema`, `--demo`, `--action`)
# ---------------------------------------------------------------------------
def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=ORACLE_NAME,
        description=(
            "Tool #120 / Super-Engine #74: Computational Materials Science, Crystal "
            "Tight-Binding Band Structure, Haldane Chern Number, Diatomic Phonons & "
            "Debye Specific Heat, and 2D CST/Q4 Linear-Elasticity FEM Oracle."
        ),
    )
    parser.add_argument(
        "command",
        nargs="?",
        choices=("certify", "verify-receipt", "schema", "demo", "run"),
        default=None,
        help="Optional positional subcommand.",
    )
    parser.add_argument("--certify", action="store_true", help="Run full certification and seal SHA-256 receipt.")
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help=f"Output path for certification receipt JSON (default: {DEFAULT_CERT_REL_PATH}). Passing --out runs certification.",
    )
    parser.add_argument("--schema", action="store_true", help="Print OpenAI TOOL_SCHEMA JSON.")
    parser.add_argument("--demo", action="store_true", help="Run concise live verification demo.")
    parser.add_argument("--action", "--mode", dest="action", type=str, default="", help="Execute single action via run_tool.")
    parser.add_argument("--params", type=str, default="{}", help="JSON object string of action parameters.")
    parser.add_argument("--json", action="store_true", help="Emit full strict JSON output for demo.")
    parser.add_argument(
        "--verify-receipt",
        nargs="?",
        const=str(LAB_ROOT / DEFAULT_CERT_REL_PATH),
        default=None,
        help="Verify SHA-256 integrity of a certification receipt JSON file.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_cli_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.schema or args.command == "schema":
        print(_strict_dumps(get_openai_tool_schema(), indent=2))
        return 0

    if args.verify_receipt is not None or args.command == "verify-receipt":
        target = args.verify_receipt if args.verify_receipt is not None else (args.out or str(LAB_ROOT / DEFAULT_CERT_REL_PATH))
        p = Path(target)
        if not p.is_absolute():
            p = LAB_ROOT / p
        verdict = verify_materials_crystal_fem_receipt(p)
        print(_strict_dumps(verdict, indent=2))
        return 0 if verdict.get("valid") else 1

    if args.action or args.command == "run":
        if not args.action:
            print(_strict_dumps(_fail("Missing --action for run command"), indent=2))
            return 1
        res = run_materials_crystal_fem_oracle({"action": args.action, "params": args.params})
        print(_strict_dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.certify or args.command == "certify" or args.out is not None:
        out_p = _resolve_safe_cert_path(args.out)
        receipt = certify_materials_crystal_fem_oracle(out_path=out_p)
        verdict = verify_materials_crystal_fem_receipt(out_p)
        summary = {
            "schema_version": receipt["schema_version"],
            "oracle": receipt["oracle"],
            "tool_number": receipt["tool_number"],
            "engine_number": receipt["engine_number"],
            "engine_id": receipt["engine_id"],
            "wave": receipt["wave"],
            "out_path": str(out_p),
            "all_verified": receipt["payload"]["all_verified"],
            "checks_passed": receipt["payload"]["checks_passed"],
            "checks_total": receipt["payload"]["checks_total"],
            "base_weight_mutation": receipt["owner_sovereign"]["base_weight_mutation"],
            "receipt_self_verified": verdict["valid"],
            "payload_sha256": receipt["payload_sha256"],
            "receipt_sha256": receipt["receipt_sha256"],
            "file_sha256": verdict.get("file_sha256"),
            "file_bytes": verdict.get("file_bytes"),
            "elapsed_ms": receipt["payload"]["elapsed_ms"],
            "summary": receipt["payload"]["summary"],
        }
        print(_strict_dumps(summary, indent=2))
        return 0 if (receipt["payload"]["all_verified"] and verdict["valid"]) else 1

    if args.demo or args.command == "demo":
        res = run_canonical_demo()
        if args.json:
            print(_strict_dumps(res, indent=2))
        else:
            s = res["summary"]
            print(
                f"[Tool #{TOOL_NUMBER} / Super-Engine #{ENGINE_NUMBER} Materials Science, Crystal TB & 2D FEM Oracle] "
                f"Graphene(|E(K)|={s['graphene_abs_E_K']:.1e}, vF_err={s['graphene_vF_rel_err']:.1e}) | "
                f"Haldane(C={s['haldane_chern_plus1']:+.0f}/{s['haldane_chern_minus1']:+.0f}/{s['haldane_chern_trivial']:+.0f}, "
                f"q_err={s['haldane_max_quantization_err']:.1e}) | "
                f"Phonon(gap_err={s['phonon_zone_gap_err']:.1e}, v_s_err={s['phonon_v_s_rel_err']:.1e}) | "
                f"Debye(T3_err={s['debye_low_T_cubed_rel_err']:.1e}, DP_err={s['debye_high_T_dulong_petit_rel_err']:.1e}) | "
                f"FEM(patch_err={s['fem_q4_patch_ps_disp_err']:.1e}, cant_err={s['fem_q4_cantilever_ps_rel_err_pct']:.2f}%, "
                f"eq_res={s['fem_q4_cantilever_eq_residual']:.1e}) | "
                f"CHECKS={res['checks_passed']}/{res['checks_total']} ALL_VERIFIED={res['all_verified']}"
            )
        return 0 if res.get("all_verified") else 1

    parser.print_help()
    return 0


__all__ = [
    "ORACLE_NAME",
    "MODULE_NAME",
    "ORACLE_VERSION",
    "MODULE_VERSION",
    "TOOL_NUMBER",
    "ENGINE_NUMBER",
    "ENGINE_ID",
    "WAVE_TAG",
    "SCHEMA_VERSION",
    "RECEIPT_SCHEMA_VERSION",
    "DEFAULT_CERT_REL_PATH",
    "SUPPORTED_ACTIONS",
    "VALID_ACTIONS",
    "OWNER_SOVEREIGN_CONTRACT",
    "OPENAI_TOOL_SCHEMA",
    "TOOL_SCHEMA",
    "MATERIALS_CRYSTAL_FEM_TOOL_SCHEMA",
    "MaterialsOracleError",
    "owner_sovereign_contract",
    "get_openai_tool_schema",
    "build_bravais_and_reciprocal_lattice",
    "compute_graphene_tight_binding",
    "compute_haldane_chern_insulator",
    "compute_bravais_3d_duality_check",
    "solve_crystal_tight_binding_and_chern",
    "compute_diatomic_phonon_dispersion",
    "debye_specific_heat_normalized",
    "compute_debye_specific_heat",
    "solve_phonon_dispersion_and_debye",
    "constitutive_matrix_2d",
    "assemble_and_solve_2d_fem",
    "run_fem_patch_test",
    "run_fem_cantilever_beam",
    "solve_fem_2d_linear_elasticity",
    "verify_materials_crystal_fem_receipt",
    "verify_receipt",
    "solve_certify_materials_crystal_fem_suite",
    "run_materials_crystal_fem_oracle",
    "run_tool",
    "dispatch",
    "dispatch_materials_crystal_fem_oracle",
    "execute_tool",
    "certify_materials_crystal_fem_oracle",
    "certify_oracle",
    "run_certification",
    "run_canonical_demo",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
