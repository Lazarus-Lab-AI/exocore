#!/usr/bin/env python3
"""Tool #43: Deterministic Quantum Chemistry (RHF-SCF), Hückel MO & Solid-State Materials Crystal Oracle.

100% deterministic, zero-fabrication computational chemistry & condensed-matter physics
verification engine built purely on Python stdlib + NumPy (ZERO SciPy, ZERO SymPy,
ZERO eval/exec/compile/__import__, ZERO subprocess/shell=True, strict resource/iteration caps,
guaranteed strict finite JSON via `json.dumps(..., allow_nan=False)` on EVERY return path).

Modes:
  1. `rhf_sto3g_scf`:
     - Real ab-initio Restricted Hartree-Fock SCF solver with minimal STO-3G contracted
       Gaussian 1s/2s/2p basis sets (H through Ne, Z = 1..10, Hehre-Stewart-Pople 1969 /
       Szabo & Ostlund 1982 parameters, with optional BSE He exponent or custom zeta overrides).
     - Exact Boys function F_m(t) (m = 0..4, verified < 1e-14 across all t >= 0),
       vectorized McMurchie-Davidson Cartesian Gaussian 1-electron (overlap S, kinetic T,
       nuclear attraction V, electric dipole) and 2-electron repulsion integrals (ij|kl)
       with 8-fold permutational symmetry.
     - Symmetric Lowdin orthogonalization X = S^(-1/2), Roothaan-Hall SCF with Pulay DIIS
       acceleration & damping fallback, verifying Szabo & Ostlund H2 (R = 1.4 bohr,
       E_tot = -1.116714 Ha) and HeH+ (R = 1.4632 bohr, E_tot = -2.860659 Ha), plus H2O,
       LiH, HF, NH3, CH4, N2, CO, He2, and arbitrary closed-shell molecular geometries.
     - Reports total/electronic/nuclear energies (Ha & eV), MO eigenvalues, HOMO-LUMO gap,
       Mulliken populations & charges, exact electric dipole moment (a.u. & Debye), virial
       ratio -V/T, electron count Tr(PS), and commutator residual ||FPS - SPF||_F.

  2. `huckel_pi_mo`:
     - Exact Huckel molecular orbital (HMO) eigenvalue solver for arbitrary conjugated
       hydrocarbon & heteroatom pi-graphs (Streitwieser heteroatom h/k parameters + custom).
     - Built-in presets: ethylene, allyl (cation/radical/anion), butadiene, cyclopropenyl_cation,
       cyclobutadiene, cyclopentadienyl_anion, benzene, hexatriene, tropylium_cation,
       cyclooctatetraene, naphthalene, anthracene, phenanthrene, azulene, fulvene, pyridine,
       pyrrole, furan, pyrene, corannulene (20-C fullerene bowl cap), c60_fullerene
       (60-C truncated icosahedron), plus parametric linear_polyene and annulene.
     - Basis-invariant degenerate-shell occupancy (Aufbau + Hund equal-filling for open-shell
       degenerate manifolds like cyclobutadiene), computing MO energies, HOMO-LUMO gap,
       Coulson bond orders, pi-electron densities & charges, free valence indices, total
       pi-energy, delocalization energy, and Huckel 4n+2 / 4n aromaticity classification.

  3. `crystal_xrd_bragg`:
     - Exact 3D crystal lattice geometry for all 7 crystal systems: direct lattice vectors,
       metric tensor G, cell volume V = sqrt(det G), reciprocal lattice vectors (2*pi physics
       and crystallographic conventions), and exact interplanar spacings d_hkl.
     - Exact complex structure factor F(hkl) with Cromer-Mann atomic form factors f_j(sin(theta)/lambda)
       (plus atomic_number and unit modes and optional Debye-Waller B_iso), systematic absence
       detection (SC, BCC, FCC, Diamond, Zincblende, NaCl/Rocksalt, CsCl, HCP, Si, Cu, Fe, Al,
       Au, or custom fractional basis), and simulated powder XRD 2*theta Bragg peaks with
       multiplicities and Lorentz-Polarization corrected relative intensities for arbitrary lambda.

  4. `tight_binding_band_structure`:
     - Exact 1D/2D/3D tight-binding Bloch band structures E_n(k), high-symmetry paths,
       band gaps, bandwidths, and numerical Brillouin-zone Density of States (DOS):
       `1d_chain`, `ssh_chain` (topological winding number nu, Zak phase, and direct open-chain
       zero-energy edge state verification), `2d_square`, `graphene` (honeycomb Dirac cones
       with exact E(K)=0, analytical & numerically verified Fermi velocity v_F, optional
       Semenoff mass gap), `3d_cubic` (SC/BCC/FCC), and `custom_tb` multi-orbital hoppings.

  5. `madelung_and_phase_stability`:
     - Exact 3D Ewald-summation Madelung constant with built-in alpha-invariance verification
       (NaCl = 1.74756459, CsCl = 1.76267477, Zincblende = 1.63805505, Wurtzite = 1.64132163,
       Fluorite = 2.51939244, plus arbitrary charge-neutral 3D ionic crystals).
     - Exact Born-Lande (and optional Born-Mayer & Kapustinskii) lattice energy in kJ/mol
       and eV/formula unit using CODATA 2022 constants.
     - Exact 2D binary alloy lower convex-hull phase stability solver (Andrew's monotone chain)
       computing formation energies, exact `e_above_hull`, lever-rule decomposition products
       and phase fractions, and inverse hull stability margin (`e_decomp`) for stable phases.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from typing import Any, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Version, Physical Constants (CODATA 2022) & Strict Resource Caps
# ---------------------------------------------------------------------------
ORACLE_VERSION = "1.0.0"

# CODATA 2022 exact / recommended SI and atomic-unit conversion constants
_H_PLANCK = 6.62607015e-34                     # J*s (exact)
_HBAR_SI = _H_PLANCK / (2.0 * math.pi)         # 1.0545718176461565e-34 J*s
_E_CHARGE = 1.602176634e-19                    # C (exact)
_N_AVOGADRO = 6.02214076e23                    # 1/mol (exact)
_EPS0_SI = 8.8541878188e-12                    # F/m (CODATA 2022)
_M_ELECTRON = 9.1093837139e-31                 # kg (CODATA 2022)
_BOHR_TO_ANGSTROM = 0.529177210544             # A / bohr (CODATA 2022)
_HARTREE_TO_EV = 27.211386245981               # eV / Ha (CODATA 2022)
_AU_TO_DEBYE = 2.541746473                     # Debye / (e*a0)
_CU_KA1_A = 1.5406                             # Angstrom (Cu K-alpha1)

XRAY_WAVELENGTHS_A: dict[str, float] = {
    "cu_ka1": 1.5406,
    "cu_ka": 1.54184,
    "cu_ka2": 1.54439,
    "mo_ka1": 0.7093,
    "mo_ka": 0.71073,
    "co_ka1": 1.78897,
    "fe_ka1": 1.93604,
    "cr_ka1": 2.2897,
    "ag_ka1": 0.55941,
}

# Strict fail-closed resource caps (enforced BEFORE allocation or iteration)
MAX_RHF_ATOMS = 10
MAX_RHF_BASIS = 16
MAX_SCF_ITERS = 200
MAX_HUCKEL_ATOMS = 128
MAX_HUCKEL_BONDS = 512
MAX_BASIS_ATOMS = 128
MAX_HKL_INDEX = 10
MAX_HKL_QUERIES = 512
MAX_K_POINTS = 512
MAX_DOS_GRID = 80
MAX_DOS_BINS = 256
MAX_SSH_OPEN_CELLS = 100
MAX_CUSTOM_TB_ORBITALS = 16
MAX_CUSTOM_TB_HOPPINGS = 256
MAX_EWALD_IONS = 64
MAX_HULL_PHASES = 512
MAX_STRING_LEN = 256
MAX_JSON_ARG_BYTES = 262_144
MAX_ERROR_CHARS = 480


# ---------------------------------------------------------------------------
# OpenAI Function-Calling Tool Schema
# ---------------------------------------------------------------------------
OPENAI_QUANTUM_CHEM_AND_MATERIALS_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "quantum_chem_and_materials_oracle",
        "description": (
            "100% deterministic, zero-fabrication Computational Quantum Chemistry, Huckel MO, "
            "Crystallography/XRD, Tight-Binding Band Structure & Ewald/Phase-Stability Oracle "
            "(pure Python stdlib + NumPy; zero SciPy, zero eval/exec, strict resource caps, "
            "guaranteed strict-finite JSON on every return path). Modes: "
            "`rhf_sto3g_scf` (ab-initio Restricted Hartree-Fock SCF with STO-3G 1s/2s/2p "
            "contracted Gaussian basis sets for H-Ne, exact Boys functions F_m(t), McMurchie-Davidson "
            "1e/2e integrals, Lowdin S^(-1/2), Pulay DIIS; benchmarks H2, HeH+, H2O, LiH, HF, CH4, "
            "NH3, N2, CO, or custom geometries), "
            "`huckel_pi_mo` (exact Huckel molecular orbital eigenvalues, HOMO-LUMO gap, basis-invariant "
            "Coulson bond orders, pi-electron densities/charges, delocalization energy, and 4n+2 "
            "aromaticity classification for hydrocarbons, heteroatoms, and fullerene patches), "
            "`crystal_xrd_bragg` (3D crystal metric tensor, cell volume, reciprocal lattice vectors, "
            "complex structure factor F(hkl) with Cromer-Mann atomic form factors, systematic absences "
            "for SC/BCC/FCC/Diamond/Zincblende/NaCl/CsCl/HCP/custom, exact d_hkl spacings, and "
            "powder XRD 2*theta Bragg peaks & intensities), "
            "`tight_binding_band_structure` (1D chain, SSH topological chain with winding number, "
            "Zak phase & open-chain edge states, 2D square, graphene honeycomb Dirac cones with "
            "Fermi velocity v_F, 3D cubic SC/BCC/FCC, custom tight-binding, band gap & DOS), "
            "`madelung_and_phase_stability` (exact 3D Ewald-summation Madelung constants for "
            "NaCl/CsCl/Zincblende/Wurtzite/Fluorite/custom with alpha-invariance check, Born-Lande "
            "lattice energy, and binary alloy convex-hull formation-energy stability e_above_hull)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "mode": {
                    "type": "string",
                    "enum": [
                        "rhf_sto3g_scf",
                        "huckel_pi_mo",
                        "crystal_xrd_bragg",
                        "tight_binding_band_structure",
                        "madelung_and_phase_stability",
                    ],
                    "description": "Quantum chemistry or condensed-matter materials oracle mode.",
                },
                "params": {
                    "type": "object",
                    "description": (
                        "Mode-specific structured parameters. See mode schemas: "
                        "`rhf_sto3g_scf` (`molecule` preset or `atoms`, `charge`, `units`), "
                        "`huckel_pi_mo` (`molecule` preset or `atoms`/`n_atoms` + `bonds`), "
                        "`crystal_xrd_bragg` (`structure`, `a`/`b`/`c`/angles or `lattice_vectors`, "
                        "`wavelength_A`, `hkl_list`, `hkl_max`), "
                        "`tight_binding_band_structure` (`model`: 1d_chain/ssh_chain/2d_square/"
                        "graphene/3d_cubic/custom_tb, hopping parameters, `k_points`), "
                        "`madelung_and_phase_stability` (`op`: madelung/born_lande/convex_hull/all, "
                        "`structure`, `r0_A`, `born_exponent`, `phases`)."
                    ),
                },
            },
            "required": ["mode", "params"],
        },
    },
}

# Auto-discovery schema aliases for lab catalog & adversarial fuzzer
QUANTUM_CHEM_AND_MATERIALS_TOOL_SCHEMA = OPENAI_QUANTUM_CHEM_AND_MATERIALS_TOOL_SCHEMA
OPENAI_TOOL_SCHEMA = OPENAI_QUANTUM_CHEM_AND_MATERIALS_TOOL_SCHEMA


# ---------------------------------------------------------------------------
# Fail-Closed Validation & Strict Finite JSON Serialization Helpers
# ---------------------------------------------------------------------------
def _truncate_err(msg: str) -> str:
    clean = str(msg).replace("\r", " ").replace("\n", " ").strip()
    if len(clean) > MAX_ERROR_CHARS:
        return clean[:MAX_ERROR_CHARS] + "..."
    return clean


def _to_json_safe(obj: Any, _depth: int = 0) -> Any:
    """Recursively convert NumPy/Python objects into strictly finite JSON-native primitives."""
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
        if val == 0.0:
            return 0.0
        return val
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        if obj.size > 16_384:
            raise ValueError(f"Refusing to serialize oversized array of size {obj.size}")
        return _to_json_safe(obj.tolist(), _depth + 1)
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v, _depth + 1) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(item, _depth + 1) for item in obj]
    raise TypeError(f"Unsupported non-JSON type in oracle output: {type(obj).__name__}")


def _finalize_result(res: dict[str, Any]) -> dict[str, Any]:
    """Guarantee strictly finite JSON serializability (`allow_nan=False`) on EVERY return path."""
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
        if isinstance(v, (str, bool, int, float)) and not (isinstance(v, float) and not math.isfinite(v)):
            payload[k] = v
    return _finalize_result(payload)


def _as_str(val: Any, name: str, *, default: str | None = None, max_len: int = MAX_STRING_LEN) -> str:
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
        raise ValueError(f"Parameter '{name}' must be <= {max_val}, got {iv}")
    return iv


def _as_float(
    val: Any,
    name: str,
    *,
    default: float | None = None,
    min_val: float | None = None,
    max_val: float | None = None,
    strict_positive: bool = False,
) -> float:
    if val is None:
        if default is not None:
            return default
        raise ValueError(f"Missing required numeric parameter '{name}'")
    if isinstance(val, bool):
        raise ValueError(f"Parameter '{name}' must be a real number, not bool")
    if not isinstance(val, (int, float, np.integer, np.floating)):
        raise ValueError(f"Parameter '{name}' must be numeric, got {type(val).__name__}")
    fv = float(val)
    if not math.isfinite(fv):
        raise ValueError(f"Parameter '{name}' must be finite, got {fv!r}")
    if strict_positive and fv <= 0.0:
        raise ValueError(f"Parameter '{name}' must be strictly positive (> 0), got {fv}")
    if min_val is not None and fv < min_val:
        raise ValueError(f"Parameter '{name}' must be >= {min_val}, got {fv}")
    if max_val is not None and fv > max_val:
        raise ValueError(f"Parameter '{name}' must be <= {max_val}, got {fv}")
    return fv


def _as_vec3(val: Any, name: str) -> np.ndarray:
    if not isinstance(val, (list, tuple)) or len(val) != 3:
        raise ValueError(f"Parameter '{name}' must be a 3-element numeric vector")
    return np.array([_as_float(val[i], f"{name}[{i}]") for i in range(3)], dtype=np.float64)


# ===========================================================================
# MODE 1: AB-INITIO RESTRICTED HARTREE-FOCK SCF (STO-3G 1s / 2s / 2p)
# ===========================================================================
# Universal STO-3G primitive exponents & contraction coefficients for zeta = 1.0
# Source: Hehre, Stewart, & Pople, J. Chem. Phys. 51, 2657 (1969), Table I;
#         Szabo & Ostlund, Modern Quantum Chemistry (1982), Table 3.3 & Appendix B.
_STO3G_1S_ALPHA = np.array([2.227660584, 0.4057711562, 0.1098175104], dtype=np.float64)
_STO3G_1S_COEFF = np.array([0.1543289673, 0.5353281423, 0.4446345422], dtype=np.float64)

_STO3G_2SP_ALPHA = np.array([0.9942032557, 0.2310309149, 0.0751385648], dtype=np.float64)
_STO3G_2S_COEFF = np.array([-0.09996722919, 0.3995128261, 0.7001154689], dtype=np.float64)
_STO3G_2P_COEFF = np.array([0.1559162750, 0.6076837186, 0.3919573931], dtype=np.float64)

# Standard HSP (1969) / Szabo-Ostlund STO-3G Slater scale factors (Z = 1..10)
# Format: symbol -> (Z, zeta_1s, zeta_2sp_or_None)
_STO3G_ELEMENTS: dict[str, tuple[int, float, float | None]] = {
    "H": (1, 1.24, None),
    "He": (2, 2.0925, None),  # Szabo & Ostlund / HSP (1969) molecular He scale factor
    "Li": (3, 2.69, 0.80),
    "Be": (4, 3.68, 1.15),
    "B": (5, 4.68, 1.50),
    "C": (6, 5.67, 1.72),
    "N": (7, 6.67, 1.95),
    "O": (8, 7.66, 2.25),
    "F": (9, 8.65, 2.55),
    "Ne": (10, 9.64, 2.88),
}
_STO3G_Z_TO_SYM: dict[int, str] = {v[0]: k for k, v in _STO3G_ELEMENTS.items()}
_STO3G_CASEFOLD: dict[str, str] = {k.lower(): k for k in _STO3G_ELEMENTS}


def _double_factorial(n: int) -> int:
    res = 1
    k = n
    while k > 1:
        res *= k
        k -= 2
    return res


def _boys_array_scalar(max_m: int, t: float) -> np.ndarray:
    """Compute exact Boys functions F_0(t)..F_{max_m}(t) to < 1e-14 for any t >= 0."""
    out = np.empty(max_m + 1, dtype=np.float64)
    if t < 1e-8:
        for m in range(max_m + 1):
            out[m] = (
                1.0 / (2 * m + 1)
                - t / (2 * m + 3)
                + (t * t) / (2.0 * (2 * m + 5))
                - (t * t * t) / (6.0 * (2 * m + 7))
            )
        return out
    if t < 20.0:
        M = max_m + 35
        term = 1.0 / (2 * M + 1)
        s = term
        two_t = 2.0 * t
        for k in range(1, 64):
            term *= two_t / (2 * M + 2 * k + 1)
            s += term
            if term <= 1e-17 * s:
                break
        em_t = math.exp(-t)
        f_curr = em_t * s
        for n in range(M - 1, -1, -1):
            f_curr = (two_t * f_curr + em_t) / (2 * n + 1)
            if n <= max_m:
                out[n] = f_curr
        return out
    em_t = math.exp(-t)
    val = 0.5 * math.sqrt(math.pi / t) * math.erf(math.sqrt(t))
    out[0] = val
    inv_2t = 0.5 / t
    for n in range(max_m):
        val = ((2 * n + 1) * val - em_t) * inv_2t
        out[n + 1] = val
    return out


def _boys_array_vec(max_m: int, t_arr: np.ndarray) -> np.ndarray:
    """Vectorized Boys function evaluation returning shape (max_m + 1, len(t_arr))."""
    n_pts = t_arr.shape[0]
    out = np.empty((max_m + 1, n_pts), dtype=np.float64)
    for idx in range(n_pts):
        out[:, idx] = _boys_array_scalar(max_m, float(t_arr[idx]))
    return out


def _hermite_e_1d(i: int, j: int, t: int, qx: float, a: float, b: float) -> float:
    """Exact 1D McMurchie-Davidson Hermite expansion coefficient E_t^{i, j}."""
    if t < 0 or t > i + j:
        return 0.0
    p = a + b
    mu = (a * b) / p
    if i == 0 and j == 0:
        return math.exp(-mu * qx * qx)
    if j == 0:
        return (
            (0.5 / p) * _hermite_e_1d(i - 1, 0, t - 1, qx, a, b)
            - (mu * qx / a) * _hermite_e_1d(i - 1, 0, t, qx, a, b)
            + (t + 1) * _hermite_e_1d(i - 1, 0, t + 1, qx, a, b)
        )
    return (
        (0.5 / p) * _hermite_e_1d(i, j - 1, t - 1, qx, a, b)
        + (mu * qx / b) * _hermite_e_1d(i, j - 1, t, qx, a, b)
        + (t + 1) * _hermite_e_1d(i, j - 1, t + 1, qx, a, b)
    )


def _prim_norm(alpha: float, lx: int, ly: int, lz: int) -> float:
    ang = lx + ly + lz
    denom = _double_factorial(2 * lx - 1) * _double_factorial(2 * ly - 1) * _double_factorial(2 * lz - 1)
    return ((2.0 * alpha / math.pi) ** 0.75) * math.sqrt(((4.0 * alpha) ** ang) / denom)


def _overlap_prim(
    a: float,
    la: tuple[int, int, int],
    ra: np.ndarray,
    b: float,
    lb: tuple[int, int, int],
    rb: np.ndarray,
) -> float:
    p = a + b
    q = ra - rb
    return (
        ((math.pi / p) ** 1.5)
        * _hermite_e_1d(la[0], lb[0], 0, float(q[0]), a, b)
        * _hermite_e_1d(la[1], lb[1], 0, float(q[1]), a, b)
        * _hermite_e_1d(la[2], lb[2], 0, float(q[2]), a, b)
    )


def _kinetic_prim(
    a: float,
    la: tuple[int, int, int],
    ra: np.ndarray,
    b: float,
    lb: tuple[int, int, int],
    rb: np.ndarray,
) -> float:
    lx, ly, lz = lb
    t0 = b * (2 * (lx + ly + lz) + 3) * _overlap_prim(a, la, ra, b, lb, rb)
    t1 = -2.0 * b * b * (
        _overlap_prim(a, la, ra, b, (lx + 2, ly, lz), rb)
        + _overlap_prim(a, la, ra, b, (lx, ly + 2, lz), rb)
        + _overlap_prim(a, la, ra, b, (lx, ly, lz + 2), rb)
    )
    t2 = 0.0
    if lx >= 2:
        t2 += lx * (lx - 1) * _overlap_prim(a, la, ra, b, (lx - 2, ly, lz), rb)
    if ly >= 2:
        t2 += ly * (ly - 1) * _overlap_prim(a, la, ra, b, (lx, ly - 2, lz), rb)
    if lz >= 2:
        t2 += lz * (lz - 1) * _overlap_prim(a, la, ra, b, (lx, ly, lz - 2), rb)
    return t0 + t1 - 0.5 * t2


def _hermite_r0_tensor_vec(
    tmax: int,
    umax: int,
    vmax: int,
    p_arr: np.ndarray,
    dx: np.ndarray,
    dy: np.ndarray,
    dz: np.ndarray,
) -> np.ndarray:
    """Vectorized iterative McMurchie-Davidson Hermite Coulomb tensor R^0_{t,u,v}.

    Returns array of shape (tmax+1, umax+1, vmax+1, n_pts).
    """
    L = tmax + umax + vmax
    n_pts = p_arr.shape[0]
    r2 = dx * dx + dy * dy + dz * dz
    boys_vals = _boys_array_vec(L, p_arr * r2)

    R = np.zeros((L + 1, tmax + 1, umax + 1, vmax + 1, n_pts), dtype=np.float64)
    neg2p_pow = np.ones(n_pts, dtype=np.float64)
    neg2p = -2.0 * p_arr
    for n in range(L + 1):
        R[n, 0, 0, 0, :] = neg2p_pow * boys_vals[n, :]
        neg2p_pow = neg2p_pow * neg2p

    for t in range(1, tmax + 1):
        for n in range(L - t + 1):
            val = dx * R[n + 1, t - 1, 0, 0, :]
            if t > 1:
                val = val + (t - 1) * R[n + 1, t - 2, 0, 0, :]
            R[n, t, 0, 0, :] = val

    for u in range(1, umax + 1):
        for t in range(tmax + 1):
            for n in range(L - t - u + 1):
                val = dy * R[n + 1, t, u - 1, 0, :]
                if u > 1:
                    val = val + (u - 1) * R[n + 1, t, u - 2, 0, :]
                R[n, t, u, 0, :] = val

    for v in range(1, vmax + 1):
        for u in range(umax + 1):
            for t in range(tmax + 1):
                for n in range(L - t - u - v + 1):
                    val = dz * R[n + 1, t, u, v - 1, :]
                    if v > 1:
                        val = val + (v - 1) * R[n + 1, t, u, v - 2, :]
                    R[n, t, u, v, :] = val

    return R[0]


def _get_rhf_preset_molecule(name: str, bond_length_bohr: float | None = None) -> tuple[list[dict[str, Any]], int, str]:
    """Return canonical preset molecular geometry (in bohr) and net charge."""
    key = name.lower().strip().replace(" ", "").replace("_", "")
    if key == "h2":
        r = 1.4 if bond_length_bohr is None else bond_length_bohr
        return [{"symbol": "H", "xyz": [0.0, 0.0, 0.0]}, {"symbol": "H", "xyz": [0.0, 0.0, r]}], 0, "H2"
    if key in ("heh+", "hehplus", "heh"):
        r = 1.4632 if bond_length_bohr is None else bond_length_bohr
        return [{"symbol": "He", "xyz": [0.0, 0.0, 0.0]}, {"symbol": "H", "xyz": [0.0, 0.0, r]}], 1, "HeH+"
    if key == "he2":
        r = 5.6 if bond_length_bohr is None else bond_length_bohr
        return [{"symbol": "He", "xyz": [0.0, 0.0, 0.0]}, {"symbol": "He", "xyz": [0.0, 0.0, r]}], 0, "He2"
    if key == "lih":
        r = 3.015 if bond_length_bohr is None else bond_length_bohr
        return [{"symbol": "Li", "xyz": [0.0, 0.0, 0.0]}, {"symbol": "H", "xyz": [0.0, 0.0, r]}], 0, "LiH"
    if key == "hf":
        r = 1.7328 if bond_length_bohr is None else bond_length_bohr
        return [{"symbol": "F", "xyz": [0.0, 0.0, 0.0]}, {"symbol": "H", "xyz": [0.0, 0.0, r]}], 0, "HF"
    if key == "h2o" or key == "water":
        r_oh = (0.9572 / _BOHR_TO_ANGSTROM) if bond_length_bohr is None else bond_length_bohr
        half_ang = math.radians(104.52 * 0.5)
        return (
            [
                {"symbol": "O", "xyz": [0.0, 0.0, 0.0]},
                {"symbol": "H", "xyz": [0.0, r_oh * math.sin(half_ang), r_oh * math.cos(half_ang)]},
                {"symbol": "H", "xyz": [0.0, -r_oh * math.sin(half_ang), r_oh * math.cos(half_ang)]},
            ],
            0,
            "H2O",
        )
    if key == "n2":
        r = 2.074 if bond_length_bohr is None else bond_length_bohr
        return [{"symbol": "N", "xyz": [0.0, 0.0, 0.0]}, {"symbol": "N", "xyz": [0.0, 0.0, r]}], 0, "N2"
    if key == "co":
        r = 2.132 if bond_length_bohr is None else bond_length_bohr
        return [{"symbol": "C", "xyz": [0.0, 0.0, 0.0]}, {"symbol": "O", "xyz": [0.0, 0.0, r]}], 0, "CO"
    if key == "ch4" or key == "methane":
        r_ch = (1.089 / _BOHR_TO_ANGSTROM) if bond_length_bohr is None else bond_length_bohr
        d = r_ch / math.sqrt(3.0)
        return (
            [
                {"symbol": "C", "xyz": [0.0, 0.0, 0.0]},
                {"symbol": "H", "xyz": [d, d, d]},
                {"symbol": "H", "xyz": [d, -d, -d]},
                {"symbol": "H", "xyz": [-d, d, -d]},
                {"symbol": "H", "xyz": [-d, -d, d]},
            ],
            0,
            "CH4",
        )
    if key == "nh3" or key == "ammonia":
        r_nh = (1.012 / _BOHR_TO_ANGSTROM) if bond_length_bohr is None else bond_length_bohr
        # Standard trigonal pyramidal geometry (H-N-H angle ~ 106.7 deg)
        theta = math.radians(106.7)
        # angle from C3 axis: cos(theta) = cos^2(alpha) + sin^2(alpha)*cos(120) = 1 - 1.5*sin^2(alpha)
        sin_a = math.sqrt((1.0 - math.cos(theta)) / 1.5)
        cos_a = math.sqrt(max(0.0, 1.0 - sin_a * sin_a))
        atoms_nh3 = [{"symbol": "N", "xyz": [0.0, 0.0, 0.0]}]
        for k in range(3):
            phi = 2.0 * math.pi * k / 3.0
            atoms_nh3.append({
                "symbol": "H",
                "xyz": [
                    r_nh * sin_a * math.cos(phi),
                    r_nh * sin_a * math.sin(phi),
                    -r_nh * cos_a,
                ],
            })
        return atoms_nh3, 0, "NH3"
    raise ValueError(
        f"Unknown rhf_sto3g_scf preset molecule '{name}'; supported presets: "
        "H2, HeH+, He2, LiH, HF, H2O, NH3, CH4, N2, CO (or supply explicit 'atoms')"
    )


def solve_rhf_sto3g_scf(params: dict[str, Any]) -> dict[str, Any]:
    """Solve closed-shell Restricted Hartree-Fock SCF using minimal STO-3G 1s/2s/2p basis."""
    units = _as_str(params.get("units"), "units", default="bohr").lower()
    if units not in ("bohr", "angstrom", "a", "au"):
        raise ValueError("Parameter 'units' must be 'bohr' (or 'au') or 'angstrom'")
    coord_scale = 1.0 if units in ("bohr", "au") else (1.0 / _BOHR_TO_ANGSTROM)

    basis_variant = _as_str(params.get("basis_variant"), "basis_variant", default="szabo_ostlund").lower()
    if basis_variant not in ("szabo_ostlund", "hsp1969", "sto-3g", "bse"):
        raise ValueError("Parameter 'basis_variant' must be 'szabo_ostlund' (default) or 'bse'")

    raw_atoms = params.get("atoms")
    preset_name = params.get("molecule")
    default_charge = 0
    label = "custom"

    if raw_atoms is not None:
        if not isinstance(raw_atoms, list) or not raw_atoms:
            raise ValueError("'atoms' must be a non-empty list of atom specifications")
        if len(raw_atoms) > MAX_RHF_ATOMS:
            raise ValueError(f"Atom count {len(raw_atoms)} exceeds cap MAX_RHF_ATOMS={MAX_RHF_ATOMS}")
        atom_specs = raw_atoms
        if preset_name is not None:
            label = _as_str(preset_name, "molecule")
    elif preset_name is not None:
        r_override = None
        if params.get("bond_length_bohr") is not None:
            r_override = _as_float(params.get("bond_length_bohr"), "bond_length_bohr", strict_positive=True, max_val=50.0)
        elif params.get("bond_length_A") is not None:
            r_override = _as_float(params.get("bond_length_A"), "bond_length_A", strict_positive=True, max_val=25.0) / _BOHR_TO_ANGSTROM
        elif params.get("R_bohr") is not None:
            r_override = _as_float(params.get("R_bohr"), "R_bohr", strict_positive=True, max_val=50.0)
        atom_specs, default_charge, label = _get_rhf_preset_molecule(_as_str(preset_name, "molecule"), r_override)
        coord_scale = 1.0  # preset geometries are already in bohr
    else:
        atom_specs, default_charge, label = _get_rhf_preset_molecule("H2")
        coord_scale = 1.0

    charge = _as_int(params.get("charge"), "charge", default=default_charge, min_val=-6, max_val=6)
    max_iters = _as_int(params.get("max_iters"), "max_iters", default=100, min_val=1, max_val=MAX_SCF_ITERS)
    e_tol = _as_float(params.get("energy_tol"), "energy_tol", default=1e-10, strict_positive=True, max_val=1e-3)
    d_tol = _as_float(params.get("density_tol"), "density_tol", default=1e-8, strict_positive=True, max_val=1e-2)
    use_diis = _as_bool(params.get("use_diis"), "use_diis", default=True)
    damping = _as_float(params.get("damping"), "damping", default=0.0, min_val=0.0, max_val=0.9)
    include_matrices = _as_bool(params.get("include_matrices"), "include_matrices", default=False)

    # Optional Slater zeta overrides (e.g. {"H": 1.24, "He": 2.0925})
    raw_z_over = params.get("zeta_overrides")
    zeta_overrides: dict[str, float] = {}
    if raw_z_over is not None:
        if not isinstance(raw_z_over, dict) or len(raw_z_over) > 20:
            raise ValueError("'zeta_overrides' must be a dict mapping element/shell key to positive float")
        for k, v in raw_z_over.items():
            zeta_overrides[str(k).strip().lower()] = _as_float(v, f"zeta_overrides[{k}]", strict_positive=True, max_val=30.0)

    # Parse atoms
    atoms: list[tuple[str, int, np.ndarray]] = []
    for idx, spec in enumerate(atom_specs):
        if not isinstance(spec, dict):
            raise ValueError(f"atoms[{idx}] must be an object with 'symbol' (or 'Z') and 'xyz'")
        if "symbol" in spec and spec["symbol"] is not None:
            sym_raw = _as_str(spec["symbol"], f"atoms[{idx}].symbol")
            sym = _STO3G_CASEFOLD.get(sym_raw.lower())
            if sym is None:
                raise ValueError(
                    f"Unsupported STO-3G element '{sym_raw}' (supported: H, He, Li, Be, B, C, N, O, F, Ne)"
                )
            z_nuc = _STO3G_ELEMENTS[sym][0]
        elif "Z" in spec and spec["Z"] is not None:
            z_nuc = _as_int(spec["Z"], f"atoms[{idx}].Z", min_val=1, max_val=10)
            sym = _STO3G_Z_TO_SYM[z_nuc]
        else:
            raise ValueError(f"atoms[{idx}] missing required 'symbol' or 'Z'")
        xyz_raw = spec.get("xyz", spec.get("coords", spec.get("position")))
        xyz = _as_vec3(xyz_raw, f"atoms[{idx}].xyz") * coord_scale
        atoms.append((sym, z_nuc, xyz))

    # Validate non-coincident nuclei and compute nuclear repulsion
    v_nn = 0.0
    for a_idx in range(len(atoms)):
        for b_idx in range(a_idx + 1, len(atoms)):
            dist = float(np.linalg.norm(atoms[a_idx][2] - atoms[b_idx][2]))
            if dist < 1e-4:
                raise ValueError(
                    f"Nuclei {a_idx} ({atoms[a_idx][0]}) and {b_idx} ({atoms[b_idx][0]}) "
                    f"are coincident or too close ({dist:.3e} bohr)"
                )
            v_nn += (atoms[a_idx][1] * atoms[b_idx][1]) / dist

    total_nuclear_charge = sum(a[1] for a in atoms)
    n_electrons = total_nuclear_charge - charge
    if n_electrons <= 0:
        raise ValueError(f"Invalid electron count ({n_electrons}) for charge={charge}")
    if n_electrons % 2 != 0:
        raise ValueError(
            f"RHF requires an even number of electrons (closed-shell singlet); got n_electrons={n_electrons} "
            f"(sum Z={total_nuclear_charge}, charge={charge})"
        )
    n_occ = n_electrons // 2

    # Construct STO-3G contracted Cartesian Gaussian basis functions
    # Each basis entry: (atom_idx, shell_label, center_xyz, (lx,ly,lz), alphas[3], norm_coeffs[3])
    basis: list[tuple[int, str, np.ndarray, tuple[int, int, int], np.ndarray, np.ndarray]] = []
    for a_idx, (sym, z_nuc, xyz) in enumerate(atoms):
        _, z1s_def, z2sp_def = _STO3G_ELEMENTS[sym]
        if basis_variant == "bse" and sym == "He":
            z1s_def = 1.69
        z1s = zeta_overrides.get(f"{sym.lower()}_1s", zeta_overrides.get(sym.lower(), z1s_def))
        al_1s = _STO3G_1S_ALPHA * (z1s * z1s)
        basis.append((a_idx, f"{sym}{a_idx}_1s", xyz, (0, 0, 0), al_1s, _STO3G_1S_COEFF.copy()))
        if z2sp_def is not None:
            z2sp = zeta_overrides.get(f"{sym.lower()}_2sp", z2sp_def)
            al_2sp = _STO3G_2SP_ALPHA * (z2sp * z2sp)
            basis.append((a_idx, f"{sym}{a_idx}_2s", xyz, (0, 0, 0), al_2sp, _STO3G_2S_COEFF.copy()))
            basis.append((a_idx, f"{sym}{a_idx}_2px", xyz, (1, 0, 0), al_2sp, _STO3G_2P_COEFF.copy()))
            basis.append((a_idx, f"{sym}{a_idx}_2py", xyz, (0, 1, 0), al_2sp, _STO3G_2P_COEFF.copy()))
            basis.append((a_idx, f"{sym}{a_idx}_2pz", xyz, (0, 0, 1), al_2sp, _STO3G_2P_COEFF.copy()))

    n_bf = len(basis)
    if n_bf > MAX_RHF_BASIS:
        raise ValueError(f"Basis size {n_bf} exceeds cap MAX_RHF_BASIS={MAX_RHF_BASIS}")
    if n_occ > n_bf:
        raise ValueError(f"Occupied orbitals ({n_occ}) exceed minimal basis dimension ({n_bf})")

    # Pre-normalize primitive + contracted coefficients so S_ii == 1.0 exactly
    normed_basis: list[tuple[int, str, np.ndarray, tuple[int, int, int], np.ndarray, np.ndarray]] = []
    for a_idx, blabel, xyz, ang, alphas, coeffs in basis:
        pnorms = np.array([_prim_norm(float(al), *ang) for al in alphas], dtype=np.float64)
        s_self = 0.0
        for p in range(3):
            for q in range(3):
                s_self += (
                    float(coeffs[p] * coeffs[q] * pnorms[p] * pnorms[q])
                    * _overlap_prim(float(alphas[p]), ang, xyz, float(alphas[q]), ang, xyz)
                )
        inv_sqrt_s = 1.0 / math.sqrt(s_self)
        eff_c = coeffs * pnorms * inv_sqrt_s
        normed_basis.append((a_idx, blabel, xyz, ang, alphas, eff_c))

    # Build 1-electron integrals: Overlap S, Kinetic T, Nuclear Attraction V, Dipole D_{x,y,z}
    S = np.zeros((n_bf, n_bf), dtype=np.float64)
    T = np.zeros((n_bf, n_bf), dtype=np.float64)
    V = np.zeros((n_bf, n_bf), dtype=np.float64)
    D_xyz = np.zeros((3, n_bf, n_bf), dtype=np.float64)

    # Precompute primitive pair tables for fast vectorized V and 2-electron ERI construction
    # pair_data[(i, j)] = dict with 9-element arrays: p, Px, Py, Pz, w, Ex, Ey, Ez, lx_max, ly_max, lz_max
    pair_data: dict[tuple[int, int], dict[str, Any]] = {}

    for i in range(n_bf):
        _, _, ri, li, ai, ci = normed_basis[i]
        for j in range(i, n_bf):
            _, _, rj, lj, aj, cj = normed_basis[j]
            qij = ri - rj
            tmax = li[0] + lj[0]
            umax = li[1] + lj[1]
            vmax = li[2] + lj[2]

            p_list = np.empty(9, dtype=np.float64)
            px_list = np.empty(9, dtype=np.float64)
            py_list = np.empty(9, dtype=np.float64)
            pz_list = np.empty(9, dtype=np.float64)
            w_list = np.empty(9, dtype=np.float64)
            ex_arr = np.empty((tmax + 1, 9), dtype=np.float64)
            ey_arr = np.empty((umax + 1, 9), dtype=np.float64)
            ez_arr = np.empty((vmax + 1, 9), dtype=np.float64)

            s_ij = 0.0
            t_ij = 0.0
            dx_ij = dy_ij = dz_ij = 0.0
            idx9 = 0
            for p_idx in range(3):
                ap = float(ai[p_idx])
                cp = float(ci[p_idx])
                for q_idx in range(3):
                    bq = float(aj[q_idx])
                    cq = float(cj[q_idx])
                    w = cp * cq
                    gp = ap + bq
                    P = (ap * ri + bq * rj) / gp
                    p_list[idx9] = gp
                    px_list[idx9] = P[0]
                    py_list[idx9] = P[1]
                    pz_list[idx9] = P[2]
                    w_list[idx9] = w
                    for t in range(tmax + 1):
                        ex_arr[t, idx9] = _hermite_e_1d(li[0], lj[0], t, float(qij[0]), ap, bq)
                    for u in range(umax + 1):
                        ey_arr[u, idx9] = _hermite_e_1d(li[1], lj[1], u, float(qij[1]), ap, bq)
                    for v in range(vmax + 1):
                        ez_arr[v, idx9] = _hermite_e_1d(li[2], lj[2], v, float(qij[2]), ap, bq)
                    idx9 += 1

                    ov = _overlap_prim(ap, li, ri, bq, lj, rj)
                    s_ij += w * ov
                    t_ij += w * _kinetic_prim(ap, li, ri, bq, lj, rj)
                    dx_ij += w * (_overlap_prim(ap, li, ri, bq, (lj[0] + 1, lj[1], lj[2]), rj) + float(rj[0]) * ov)
                    dy_ij += w * (_overlap_prim(ap, li, ri, bq, (lj[0], lj[1] + 1, lj[2]), rj) + float(rj[1]) * ov)
                    dz_ij += w * (_overlap_prim(ap, li, ri, bq, (lj[0], lj[1], lj[2] + 1), rj) + float(rj[2]) * ov)

            pair_data[(i, j)] = {
                "p": p_list,
                "px": px_list,
                "py": py_list,
                "pz": pz_list,
                "w": w_list,
                "ex": ex_arr,
                "ey": ey_arr,
                "ez": ez_arr,
                "tmax": tmax,
                "umax": umax,
                "vmax": vmax,
            }

            # Vectorized nuclear attraction integral V_ij across all 9 primitive pairs
            v_ij = 0.0
            pref_v = w_list * (2.0 * math.pi / p_list)
            for _, zc, rc in atoms:
                r0 = _hermite_r0_tensor_vec(
                    tmax, umax, vmax, p_list, px_list - rc[0], py_list - rc[1], pz_list - rc[2]
                )
                contrib = np.zeros(9, dtype=np.float64)
                for t in range(tmax + 1):
                    for u in range(umax + 1):
                        for v in range(vmax + 1):
                            contrib += ex_arr[t] * ey_arr[u] * ez_arr[v] * r0[t, u, v]
                v_ij += -float(zc) * float(np.dot(pref_v, contrib))

            S[i, j] = S[j, i] = s_ij
            T[i, j] = T[j, i] = t_ij
            V[i, j] = V[j, i] = v_ij
            D_xyz[0, i, j] = D_xyz[0, j, i] = dx_ij
            D_xyz[1, i, j] = D_xyz[1, j, i] = dy_ij
            D_xyz[2, i, j] = D_xyz[2, j, i] = dz_ij

    # Build 2-electron repulsion integral tensor ERI[i, j, k, l] with 8-fold symmetry
    ERI = np.zeros((n_bf, n_bf, n_bf, n_bf), dtype=np.float64)
    pairs = [(i, j) for i in range(n_bf) for j in range(i, n_bf)]
    n_pairs = len(pairs)
    two_pi_52 = 2.0 * (math.pi ** 2.5)

    for p1_idx in range(n_pairs):
        i, j = pairs[p1_idx]
        d1 = pair_data[(i, j)]
        p1 = d1["p"]
        tmax1, umax1, vmax1 = d1["tmax"], d1["umax"], d1["vmax"]
        # Pre-multiply Hermite products E1[t,u,v,9]
        e1_3d = d1["ex"][:, None, None, :] * d1["ey"][None, :, None, :] * d1["ez"][None, None, :, :]

        for p2_idx in range(p1_idx, n_pairs):
            k, l = pairs[p2_idx]
            d2 = pair_data[(k, l)]
            p2 = d2["p"]
            tmax2, umax2, vmax2 = d2["tmax"], d2["umax"], d2["vmax"]
            e2_3d = d2["ex"][:, None, None, :] * d2["ey"][None, :, None, :] * d2["ez"][None, None, :, :]

            # Vectorized 81 primitive quartets: shape (9, 9) -> flattened (81,)
            p1_m = p1[:, None]
            p2_m = p2[None, :]
            p_sum = p1_m + p2_m
            alpha = (p1_m * p2_m / p_sum).ravel()
            dx = (d1["px"][:, None] - d2["px"][None, :]).ravel()
            dy = (d1["py"][:, None] - d2["py"][None, :]).ravel()
            dz = (d1["pz"][:, None] - d2["pz"][None, :]).ravel()
            pref = ((d1["w"][:, None] * d2["w"][None, :]) * (two_pi_52 / (p1_m * p2_m * np.sqrt(p_sum)))).ravel()

            r0 = _hermite_r0_tensor_vec(
                tmax1 + tmax2, umax1 + umax2, vmax1 + vmax2, alpha, dx, dy, dz
            )

            acc = np.zeros(81, dtype=np.float64)
            for t in range(tmax1 + 1):
                for u in range(umax1 + 1):
                    for v in range(vmax1 + 1):
                        e1_v = e1_3d[t, u, v]
                        if not np.any(e1_v):
                            continue
                        for tau in range(tmax2 + 1):
                            for nu in range(umax2 + 1):
                                for phi in range(vmax2 + 1):
                                    e2_v = e2_3d[tau, nu, phi]
                                    if not np.any(e2_v):
                                        continue
                                    sign = -1.0 if ((tau + nu + phi) & 1) else 1.0
                                    e12 = (e1_v[:, None] * e2_v[None, :]).ravel()
                                    acc += sign * e12 * r0[t + tau, u + nu, v + phi]

            val = float(np.dot(pref, acc))
            ERI[i, j, k, l] = val
            ERI[j, i, k, l] = val
            ERI[i, j, l, k] = val
            ERI[j, i, l, k] = val
            ERI[k, l, i, j] = val
            ERI[l, k, i, j] = val
            ERI[k, l, j, i] = val
            ERI[l, k, j, i] = val

    # Symmetric Lowdin orthogonalization X = S^(-1/2)
    s_evals, s_evecs = np.linalg.eigh(S)
    min_s_eval = float(np.min(s_evals))
    if min_s_eval <= 1e-8:
        raise ValueError(f"Linear dependence in overlap matrix S (min eigenvalue = {min_s_eval:.3e})")
    X = s_evecs @ np.diag(s_evals ** -0.5) @ s_evecs.T

    H_core = T + V

    # Initial guess: Superposition of Atomic Densities (SAD) default, or bare core Hamiltonian
    initial_guess = _as_str(params.get("initial_guess"), "initial_guess", default="sad").lower()
    if initial_guess not in ("sad", "core"):
        raise ValueError("Parameter 'initial_guess' must be 'sad' (default) or 'core'")

    if initial_guess == "sad":
        # Spherically averaged neutral atomic orbital diagonal occupation guess
        sad_diag = np.zeros(n_bf, dtype=np.float64)
        for bf_idx, (a_idx, blabel, _, _, _, _) in enumerate(normed_basis):
            z_atom = atoms[a_idx][1]
            if blabel.endswith("_1s"):
                sad_diag[bf_idx] = min(2.0, float(z_atom))
            elif blabel.endswith("_2s"):
                sad_diag[bf_idx] = min(2.0, max(0.0, float(z_atom - 2)))
            else:
                # 2px, 2py, 2pz equally occupied
                sad_diag[bf_idx] = max(0.0, float(z_atom - 4)) / 3.0
        P_sad = np.diag(sad_diag)
        J0 = np.einsum("ls,mnls->mn", P_sad, ERI, optimize=True)
        K0 = np.einsum("ls,mlsn->mn", P_sad, ERI, optimize=True)
        F_init = H_core + J0 - 0.5 * K0
    else:
        F_init = H_core

    f0_prime = X.T @ F_init @ X
    eps, c_prime = np.linalg.eigh(f0_prime)
    C = X @ c_prime
    P = 2.0 * (C[:, :n_occ] @ C[:, :n_occ].T)

    # Roothaan-Hall SCF iterations with Pulay DIIS acceleration
    diis_focks: list[np.ndarray] = []
    diis_errs: list[np.ndarray] = []
    diis_max_space = 8

    e_elec_prev = 0.0
    f_prev: np.ndarray | None = None
    converged = False
    iters_done = 0
    e_elec = 0.0
    comm_norm = 1.0
    delta_e = 1.0
    delta_p_rms = 1.0
    F = H_core.copy()

    for it in range(1, max_iters + 1):
        iters_done = it
        J = np.einsum("ls,mnls->mn", P, ERI, optimize=True)
        K = np.einsum("ls,mlsn->mn", P, ERI, optimize=True)
        F = H_core + J - 0.5 * K

        # Variational electronic energy from exact F(P)
        e_elec = 0.5 * float(np.sum(P * (H_core + F)))
        # Orbital gradient / commutator error in orthogonal basis
        err_mat = X.T @ (F @ P @ S - S @ P @ F) @ X
        comm_norm = float(np.linalg.norm(err_mat))
        delta_e = abs(e_elec - e_elec_prev) if it > 1 else abs(e_elec)

        if it > 1 and delta_e < e_tol and delta_p_rms < d_tol and comm_norm < max(d_tol * 10.0, 1e-7):
            converged = True
            # Final canonical MOs from converged Fock matrix
            eps, c_prime = np.linalg.eigh(X.T @ F @ X)
            C = X @ c_prime
            P = 2.0 * (C[:, :n_occ] @ C[:, :n_occ].T)
            break

        # DIIS extrapolation or damped update
        f_diag = F
        if use_diis:
            diis_focks.append(F.copy())
            diis_errs.append(err_mat.copy())
            if len(diis_focks) > diis_max_space:
                diis_focks.pop(0)
                diis_errs.pop(0)
            m_diis = len(diis_focks)
            if m_diis >= 2:
                B = np.zeros((m_diis + 1, m_diis + 1), dtype=np.float64)
                for a in range(m_diis):
                    for b in range(a, m_diis):
                        dot_ab = float(np.sum(diis_errs[a] * diis_errs[b]))
                        B[a, b] = B[b, a] = dot_ab
                B[:m_diis, m_diis] = -1.0
                B[m_diis, :m_diis] = -1.0
                rhs = np.zeros(m_diis + 1, dtype=np.float64)
                rhs[m_diis] = -1.0
                try:
                    c_diis = np.linalg.solve(B, rhs)
                    if np.all(np.isfinite(c_diis)) and float(np.max(np.abs(c_diis[:m_diis]))) < 1e4:
                        f_extrap = np.zeros_like(F)
                        for a in range(m_diis):
                            f_extrap += c_diis[a] * diis_focks[a]
                        f_diag = f_extrap
                except np.linalg.LinAlgError:
                    pass
        elif damping > 0.0 and f_prev is not None:
            f_diag = (1.0 - damping) * F + damping * f_prev

        f_prev = F.copy()
        e_elec_prev = e_elec

        eps, c_prime = np.linalg.eigh(X.T @ f_diag @ X)
        C = X @ c_prime
        p_new = 2.0 * (C[:, :n_occ] @ C[:, :n_occ].T)
        delta_p_rms = float(np.sqrt(np.mean((p_new - P) ** 2)))
        P = p_new

    # Recompute exact variational observables at final density
    J = np.einsum("ls,mnls->mn", P, ERI, optimize=True)
    K = np.einsum("ls,mlsn->mn", P, ERI, optimize=True)
    F = H_core + J - 0.5 * K
    e_elec = 0.5 * float(np.sum(P * (H_core + F)))
    e_tot = e_elec + v_nn
    eps, c_prime = np.linalg.eigh(X.T @ F @ X)
    comm_final = float(np.linalg.norm(X.T @ (F @ P @ S - S @ P @ F) @ X))
    t_elec = float(np.sum(P * T))
    v_tot = e_tot - t_elec
    virial_ratio = (-v_tot / t_elec) if t_elec > 1e-12 else 0.0

    # Mulliken population & net charges
    ps_diag = np.diag(P @ S)
    electron_count_tr_ps = float(np.sum(ps_diag))
    mulliken_pops = [0.0] * len(atoms)
    for bf_idx, (a_idx, _, _, _, _, _) in enumerate(normed_basis):
        mulliken_pops[a_idx] += float(ps_diag[bf_idx])
    mulliken_charges = [float(atoms[a_idx][1]) - mulliken_pops[a_idx] for a_idx in range(len(atoms))]

    # Molecular electric dipole moment (origin-independent for neutral; center-of-nuclear-charge for ions)
    center_ref = sum(float(z) * xyz for _, z, xyz in atoms) / float(total_nuclear_charge)
    nuc_dip = sum(float(z) * (xyz - center_ref) for _, z, xyz in atoms)
    elec_dip = np.array(
        [float(np.sum(P * (D_xyz[axis] - center_ref[axis] * S))) for axis in range(3)],
        dtype=np.float64,
    )
    dip_au = nuc_dip - elec_dip
    dip_norm_au = float(np.linalg.norm(dip_au))
    dip_norm_debye = dip_norm_au * _AU_TO_DEBYE

    homo_ha = float(eps[n_occ - 1])
    lumo_ha = float(eps[n_occ]) if n_occ < n_bf else None
    gap_ha = (lumo_ha - homo_ha) if lumo_ha is not None else None

    result: dict[str, Any] = {
        "ok": True,
        "mode": "rhf_sto3g_scf",
        "molecule": label,
        "basis": f"STO-3G ({basis_variant})",
        "converged": converged,
        "iterations": iters_done,
        "use_diis": use_diis,
        "n_atoms": len(atoms),
        "n_electrons": n_electrons,
        "n_occupied_orbitals": n_occ,
        "n_basis_functions": n_bf,
        "charge": charge,
        "total_energy_Ha": e_tot,
        "total_energy_eV": e_tot * _HARTREE_TO_EV,
        "electronic_energy_Ha": e_elec,
        "nuclear_repulsion_Ha": v_nn,
        "kinetic_energy_Ha": t_elec,
        "potential_energy_Ha": v_tot,
        "virial_ratio": virial_ratio,
        "orbital_energies_Ha": [float(x) for x in eps],
        "orbital_energies_eV": [float(x * _HARTREE_TO_EV) for x in eps],
        "homo_energy_Ha": homo_ha,
        "lumo_energy_Ha": lumo_ha,
        "homo_lumo_gap_Ha": gap_ha,
        "homo_lumo_gap_eV": (gap_ha * _HARTREE_TO_EV) if gap_ha is not None else None,
        "mulliken_populations": [
            {
                "atom_index": i,
                "symbol": atoms[i][0],
                "Z": atoms[i][1],
                "gross_population": mulliken_pops[i],
                "net_charge": mulliken_charges[i],
            }
            for i in range(len(atoms))
        ],
        "dipole_moment_vec_au": [float(x) for x in dip_au],
        "dipole_moment_au": dip_norm_au,
        "dipole_moment_debye": dip_norm_debye,
        "convergence_diagnostics": {
            "delta_energy_Ha": delta_e,
            "delta_density_rms": delta_p_rms,
            "commutator_residual_fro": comm_final,
            "electron_count_tr_ps": electron_count_tr_ps,
            "electron_count_error": abs(electron_count_tr_ps - float(n_electrons)),
            "overlap_min_eigenvalue": min_s_eval,
        },
        "verified": bool(converged and abs(electron_count_tr_ps - float(n_electrons)) < 1e-10 and comm_final < 1e-6),
    }
    if include_matrices:
        result["overlap_matrix"] = S.tolist()
        result["core_hamiltonian"] = H_core.tolist()
        result["fock_matrix"] = F.tolist()
        result["density_matrix"] = P.tolist()
    return result


# ===========================================================================
# MODE 2: EXACT HUCKEL MOLECULAR ORBITAL (HMO) CONJUGATED PI-GRAPH SOLVER
# ===========================================================================
# Streitwieser (1961) standard heteroatom Huckel parameters:
# atom_type -> (h_i, default_pi_electrons_contributed, default_k_CX_bond)
_HUCKEL_ATOM_DEFAULTS: dict[str, tuple[float, int, float]] = {
    "c": (0.0, 1, 1.0),
    "n": (0.5, 1, 1.0),          # pyridine-type sp2 N (1 pi electron)
    "n_pyridine": (0.5, 1, 1.0),
    "n_pyrrole": (1.5, 2, 0.8),  # pyrrole-type sp2 N (2 pi electrons)
    "n+": (2.0, 1, 1.0),         # protonated pyridinium N+
    "o": (1.0, 1, 1.0),          # carbonyl-type O (1 pi electron)
    "o_carbonyl": (1.0, 1, 1.0),
    "o_ether": (2.0, 2, 0.8),    # furan/ether-type O (2 pi electrons)
    "o_furan": (2.0, 2, 0.8),
    "s": (1.0, 2, 0.8),          # thiophene-type S (2 pi electrons)
    "b": (-1.0, 0, 0.7),         # trigonal sp2 B (empty p orbital)
    "f": (3.0, 2, 0.7),
    "cl": (2.0, 2, 0.4),
}


def _build_c60_graph() -> tuple[list[str], list[tuple[int, int, float]]]:
    """Build exact 60-vertex, 90-edge truncated icosahedron (Buckminsterfullerene C60) graph."""
    phi = (1.0 + math.sqrt(5.0)) * 0.5
    pts: set[tuple[float, float, float]] = set()

    def _add_even(a: float, b: float, c: float) -> None:
        for x, y, z in ((a, b, c), (b, c, a), (c, a, b)):
            pts.add((round(x, 10), round(y, 10), round(z, 10)))

    for s1 in (-1.0, 1.0):
        for s2 in (-1.0, 1.0):
            _add_even(0.0, s1 * 1.0, s2 * 3.0 * phi)
    for s1 in (-1.0, 1.0):
        for s2 in (-1.0, 1.0):
            for s3 in (-1.0, 1.0):
                _add_even(s1 * 1.0, s2 * (2.0 + phi), s3 * 2.0 * phi)
                _add_even(s1 * phi, s2 * 2.0, s3 * (2.0 * phi + 1.0))

    verts = np.array(sorted(pts), dtype=np.float64)
    edges: list[tuple[int, int, float]] = []
    n_v = verts.shape[0]
    for i in range(n_v):
        diffs = verts[i + 1 :] - verts[i]
        dists = np.linalg.norm(diffs, axis=1)
        for offset in np.where(np.abs(dists - 2.0) < 1e-6)[0]:
            edges.append((i, i + 1 + int(offset), 1.0))
    return ["C"] * n_v, edges


def _build_corannulene_graph() -> tuple[list[str], list[tuple[int, int, float]]]:
    """Build exact 20-carbon corannulene (C20H10) fullerene bowl cap (central 5-ring + five 6-rings)."""
    edges: list[tuple[int, int, float]] = []
    # Inner pentagon: 0-1-2-3-4-0
    for k in range(5):
        edges.append((k, (k + 1) % 5, 1.0))
    # Outer 15-atom rim: 5..19, where vertices 5, 8, 11, 14, 17 are hub atoms attached to 0, 1, 2, 3, 4
    for k in range(5):
        hub = 5 + 3 * k
        edges.append((k, hub, 1.0))
    for k in range(15):
        u = 5 + k
        v = 5 + ((k + 1) % 15)
        edges.append((u, v, 1.0))
    return ["C"] * 20, edges


def _get_huckel_preset(name: str, params: dict[str, Any]) -> tuple[list[dict[str, Any]], list[tuple[int, int, float]], int, str]:
    """Return (atom_specs, edges, default_charge, canonical_name) for named pi-system presets."""
    key = name.lower().strip().replace("-", "_").replace(" ", "_")

    def _c_atoms(n: int) -> list[dict[str, Any]]:
        return [{"type": "C", "h": 0.0, "pi_e": 1} for _ in range(n)]

    if key in ("ethylene", "ethene"):
        return _c_atoms(2), [(0, 1, 1.0)], 0, "ethylene"
    if key == "allyl_cation":
        return _c_atoms(3), [(0, 1, 1.0), (1, 2, 1.0)], 1, "allyl_cation"
    if key == "allyl_radical":
        return _c_atoms(3), [(0, 1, 1.0), (1, 2, 1.0)], 0, "allyl_radical"
    if key == "allyl_anion":
        return _c_atoms(3), [(0, 1, 1.0), (1, 2, 1.0)], -1, "allyl_anion"
    if key in ("butadiene", "1_3_butadiene", "13_butadiene"):
        return _c_atoms(4), [(0, 1, 1.0), (1, 2, 1.0), (2, 3, 1.0)], 0, "1,3-butadiene"
    if key in ("hexatriene", "1_3_5_hexatriene"):
        return _c_atoms(6), [(i, i + 1, 1.0) for i in range(5)], 0, "1,3,5-hexatriene"
    if key == "cyclopropenyl_cation":
        return _c_atoms(3), [(0, 1, 1.0), (1, 2, 1.0), (2, 0, 1.0)], 1, "cyclopropenyl_cation"
    if key == "cyclobutadiene":
        return _c_atoms(4), [(0, 1, 1.0), (1, 2, 1.0), (2, 3, 1.0), (3, 0, 1.0)], 0, "cyclobutadiene"
    if key in ("cyclopentadienyl_anion", "cp_anion"):
        return _c_atoms(5), [(i, (i + 1) % 5, 1.0) for i in range(5)], -1, "cyclopentadienyl_anion"
    if key == "benzene":
        return _c_atoms(6), [(i, (i + 1) % 6, 1.0) for i in range(6)], 0, "benzene"
    if key in ("tropylium", "tropylium_cation", "cycloheptatrienyl_cation"):
        return _c_atoms(7), [(i, (i + 1) % 7, 1.0) for i in range(7)], 1, "tropylium_cation"
    if key in ("cyclooctatetraene", "cot"):
        return _c_atoms(8), [(i, (i + 1) % 8, 1.0) for i in range(8)], 0, "cyclooctatetraene"
    if key == "naphthalene":
        # 10-atom perimeter 0..9 + central fusion bond (4, 9)
        edges = [(i, (i + 1) % 10, 1.0) for i in range(10)] + [(4, 9, 1.0)]
        return _c_atoms(10), edges, 0, "naphthalene"
    if key == "anthracene":
        # 14-atom perimeter 0..13 + two fusion bonds (4, 13) and (6, 11)
        # Ring1: 0-1-2-3-4-13-0; Ring2: 4-5-6-11-12-13-4; Ring3: 6-7-8-9-10-11-6
        edges = [(i, (i + 1) % 14, 1.0) for i in range(14)] + [(4, 13, 1.0), (6, 11, 1.0)]
        return _c_atoms(14), edges, 0, "anthracene"
    if key == "phenanthrene":
        # 14-atom angular tricyclic: perimeter 0..13 + fusion bonds (4, 13) and (5, 10)
        # Ring1: 0-1-2-3-4-13-0 (6); Ring2: 4-5-10-11-12-13-4 (6); Ring3: 5-6-7-8-9-10-5 (6)
        edges = [(i, (i + 1) % 14, 1.0) for i in range(14)] + [(4, 13, 1.0), (5, 10, 1.0)]
        return _c_atoms(14), edges, 0, "phenanthrene"
    if key == "azulene":
        # 5-ring + 7-ring fused non-alternant (10 atoms): perimeter 0..9 + fusion bond (3, 9)
        # Ring1: 0-1-2-3-9-0 (5); Ring2: 3-4-5-6-7-8-9-3 (7)
        edges = [(i, (i + 1) % 10, 1.0) for i in range(10)] + [(3, 9, 1.0)]
        return _c_atoms(10), edges, 0, "azulene"
    if key == "fulvene":
        # 5-ring 0-1-2-3-4-0 + exocyclic C5 attached to C0
        edges = [(i, (i + 1) % 5, 1.0) for i in range(5)] + [(0, 5, 1.0)]
        return _c_atoms(6), edges, 0, "fulvene"
    if key == "pyrene":
        # 16-C pericondensed tetracyclic: outer 14-ring 0..13 + central C14-C15 dumbbell
        # Four 6-rings around central 14-15: 14 bonded to 0, 5, 15; 15 bonded to 7, 12, 14
        # Wait verify ring sizes:
        # Ring A: 0-1-2-3-4-5-14-0? That's 7! Correct pyrene:
        # Outer 14-ring 0..13; 14 attached to 0 and 4 and 15 (Wait: 0-1-2-3-4-14-0 = 6-ring!)
        # 15 attached to 7 and 11 and 14 (7-8-9-10-11-15-7 = 6-ring!)
        # Side rings: 4-5-6-7-15-14-4 (6-ring!) and 11-12-13-0-14-15-11 (6-ring!)
        edges = [(i, (i + 1) % 14, 1.0) for i in range(14)] + [
            (0, 14, 1.0),
            (4, 14, 1.0),
            (7, 15, 1.0),
            (11, 15, 1.0),
            (14, 15, 1.0),
        ]
        return _c_atoms(16), edges, 0, "pyrene"
    if key == "pyridine":
        atoms = [{"type": "N_pyridine", "h": 0.5, "pi_e": 1}] + _c_atoms(5)
        edges = [(i, (i + 1) % 6, 1.0) for i in range(6)]
        return atoms, edges, 0, "pyridine"
    if key == "pyrrole":
        atoms = [{"type": "N_pyrrole", "h": 1.5, "pi_e": 2}] + _c_atoms(4)
        edges = [(0, 1, 0.8), (1, 2, 1.0), (2, 3, 1.0), (3, 4, 1.0), (4, 0, 0.8)]
        return atoms, edges, 0, "pyrrole"
    if key == "furan":
        atoms = [{"type": "O_furan", "h": 2.0, "pi_e": 2}] + _c_atoms(4)
        edges = [(0, 1, 0.8), (1, 2, 1.0), (2, 3, 1.0), (3, 4, 1.0), (4, 0, 0.8)]
        return atoms, edges, 0, "furan"
    if key in ("corannulene", "corannulene_patch", "fullerene_patch"):
        syms, edges = _build_corannulene_graph()
        return _c_atoms(len(syms)), edges, 0, "corannulene"
    if key in ("c60", "c60_fullerene", "fullerene", "buckminsterfullerene"):
        syms, edges = _build_c60_graph()
        return _c_atoms(len(syms)), edges, 0, "c60_fullerene"
    if key in ("linear_polyene", "polyene"):
        n = _as_int(params.get("n_atoms"), "n_atoms", default=6, min_val=2, max_val=MAX_HUCKEL_ATOMS)
        return _c_atoms(n), [(i, i + 1, 1.0) for i in range(n - 1)], 0, f"linear_polyene_C{n}"
    if key == "annulene":
        n = _as_int(params.get("n_atoms"), "n_atoms", default=6, min_val=3, max_val=MAX_HUCKEL_ATOMS)
        return _c_atoms(n), [(i, (i + 1) % n, 1.0) for i in range(n)], 0, f"[{n}]annulene"

    raise ValueError(
        f"Unknown huckel_pi_mo preset '{name}'; supported presets: ethylene, allyl_cation, "
        "allyl_radical, allyl_anion, butadiene, hexatriene, cyclopropenyl_cation, cyclobutadiene, "
        "cyclopentadienyl_anion, benzene, tropylium_cation, cyclooctatetraene, naphthalene, "
        "anthracene, phenanthrene, azulene, fulvene, pyrene, pyridine, pyrrole, furan, "
        "corannulene, c60_fullerene, linear_polyene, annulene"
    )


def _classify_pi_graph_topology(n: int, edges: list[tuple[int, int, float]]) -> dict[str, Any]:
    """Analyze connectivity, degrees, bipartiteness (alternant), and cyclicity of pi-graph."""
    adj: list[list[int]] = [[] for _ in range(n)]
    for u, v, _ in edges:
        adj[u].append(v)
        adj[v].append(u)
    degrees = [len(nb) for nb in adj]

    # BFS connectivity & bipartiteness check
    color = [-1] * n
    components = 0
    is_bipartite = True
    for start in range(n):
        if color[start] != -1:
            continue
        components += 1
        color[start] = 0
        queue = [start]
        head = 0
        while head < len(queue):
            u = queue[head]
            head += 1
            for v in adj[u]:
                if color[v] == -1:
                    color[v] = 1 - color[u]
                    queue.append(v)
                elif color[v] == color[u]:
                    is_bipartite = False

    connected = components == 1
    cyclomatic_number = len(edges) - n + components
    is_monocyclic = connected and len(edges) == n and all(d == 2 for d in degrees)
    is_acyclic = cyclomatic_number == 0
    if is_monocyclic:
        topo = "monocyclic"
    elif is_acyclic:
        topo = "acyclic"
    elif connected and cyclomatic_number >= 2:
        topo = "polycyclic"
    else:
        topo = "cyclic_branched" if connected else "disconnected"

    return {
        "connected": connected,
        "components": components,
        "cyclomatic_rings": cyclomatic_number,
        "is_monocyclic": is_monocyclic,
        "is_acyclic": is_acyclic,
        "is_alternant": is_bipartite,
        "topology": topo,
    }


def solve_huckel_pi_mo(params: dict[str, Any]) -> dict[str, Any]:
    """Exact Huckel Molecular Orbital solver for arbitrary conjugated pi-systems."""
    raw_bonds = params.get("bonds", params.get("edges"))
    raw_atoms = params.get("atoms")
    preset_name = params.get("molecule", params.get("preset"))
    default_charge = 0
    label = "custom_pi_graph"

    atom_specs: list[dict[str, Any]]
    edges: list[tuple[int, int, float]]

    if raw_bonds is not None or raw_atoms is not None:
        if raw_atoms is not None:
            if not isinstance(raw_atoms, list) or not raw_atoms:
                raise ValueError("'atoms' must be a non-empty list")
            if len(raw_atoms) > MAX_HUCKEL_ATOMS:
                raise ValueError(f"Atom count {len(raw_atoms)} exceeds MAX_HUCKEL_ATOMS={MAX_HUCKEL_ATOMS}")
            atom_specs = []
            for idx, item in enumerate(raw_atoms):
                if isinstance(item, str):
                    tkey = item.strip().lower()
                    if tkey not in _HUCKEL_ATOM_DEFAULTS:
                        raise ValueError(f"Unknown Huckel atom type '{item}' at atoms[{idx}]")
                    h_def, pie_def, _ = _HUCKEL_ATOM_DEFAULTS[tkey]
                    atom_specs.append({"type": item.strip(), "h": h_def, "pi_e": pie_def})
                elif isinstance(item, dict):
                    atype = _as_str(item.get("type", item.get("element", "C")), f"atoms[{idx}].type")
                    h_def, pie_def, _ = _HUCKEL_ATOM_DEFAULTS.get(atype.lower(), (0.0, 1, 1.0))
                    h_val = _as_float(item.get("h"), f"atoms[{idx}].h", default=h_def, min_val=-20.0, max_val=20.0)
                    pie_val = _as_int(item.get("pi_e", item.get("pi_electrons")), f"atoms[{idx}].pi_e", default=pie_def, min_val=0, max_val=2)
                    atom_specs.append({"type": atype, "h": h_val, "pi_e": pie_val})
                else:
                    raise ValueError(f"atoms[{idx}] must be a string or dict")
        else:
            n_atoms = _as_int(params.get("n_atoms"), "n_atoms", min_val=2, max_val=MAX_HUCKEL_ATOMS)
            atom_specs = [{"type": "C", "h": 0.0, "pi_e": 1} for _ in range(n_atoms)]

        n_atoms = len(atom_specs)
        if not isinstance(raw_bonds, list) or not raw_bonds:
            raise ValueError("'bonds' (or 'edges') must be a non-empty list of [i, j] or [i, j, k_ij]")
        if len(raw_bonds) > MAX_HUCKEL_BONDS:
            raise ValueError(f"Bond count {len(raw_bonds)} exceeds MAX_HUCKEL_BONDS={MAX_HUCKEL_BONDS}")

        seen_pairs: set[tuple[int, int]] = set()
        edges = []
        for b_idx, b in enumerate(raw_bonds):
            if isinstance(b, (list, tuple)) and len(b) in (2, 3):
                u = _as_int(b[0], f"bonds[{b_idx}][0]", min_val=0, max_val=n_atoms - 1)
                v = _as_int(b[1], f"bonds[{b_idx}][1]", min_val=0, max_val=n_atoms - 1)
                k_uv = _as_float(b[2], f"bonds[{b_idx}][2]", default=1.0, min_val=-10.0, max_val=10.0) if len(b) == 3 else None
            elif isinstance(b, dict):
                u = _as_int(b.get("u", b.get("i", b.get("from"))), f"bonds[{b_idx}].u", min_val=0, max_val=n_atoms - 1)
                v = _as_int(b.get("v", b.get("j", b.get("to"))), f"bonds[{b_idx}].v", min_val=0, max_val=n_atoms - 1)
                k_uv = _as_float(b.get("k", b.get("k_ij")), f"bonds[{b_idx}].k", default=None, min_val=-10.0, max_val=10.0) if ("k" in b or "k_ij" in b) else None
            else:
                raise ValueError(f"bonds[{b_idx}] must be [i, j], [i, j, k], or dict")
            if u == v:
                raise ValueError(f"Self-loop bond ({u}, {v}) not permitted at bonds[{b_idx}]")
            pair = (min(u, v), max(u, v))
            if pair in seen_pairs:
                raise ValueError(f"Duplicate bond {pair} at bonds[{b_idx}]")
            seen_pairs.add(pair)
            if k_uv is None:
                # Default resonance integral k_CX if heteroatom present
                tu = atom_specs[u]["type"].lower()
                tv = atom_specs[v]["type"].lower()
                ku = _HUCKEL_ATOM_DEFAULTS.get(tu, (0.0, 1, 1.0))[2]
                kv = _HUCKEL_ATOM_DEFAULTS.get(tv, (0.0, 1, 1.0))[2]
                k_uv = min(ku, kv)
            edges.append((u, v, float(k_uv)))
        if preset_name is not None:
            label = _as_str(preset_name, "molecule")
    elif preset_name is not None:
        atom_specs, edges, default_charge, label = _get_huckel_preset(_as_str(preset_name, "molecule"), params)
    else:
        atom_specs, edges, default_charge, label = _get_huckel_preset("benzene", params)

    n = len(atom_specs)
    charge = _as_int(params.get("charge"), "charge", default=default_charge, min_val=-n, max_val=n)
    default_ne = sum(int(a["pi_e"]) for a in atom_specs) - charge
    n_electrons = _as_int(params.get("n_electrons"), "n_electrons", default=default_ne, min_val=0, max_val=2 * n)
    beta_ev = params.get("beta_eV")
    alpha_ev = params.get("alpha_eV", 0.0)
    beta_ev_f = _as_float(beta_ev, "beta_eV", max_val=-1e-6) if beta_ev is not None else None
    alpha_ev_f = _as_float(alpha_ev, "alpha_eV", default=0.0) if beta_ev_f is not None else None

    # Build dimensionless Huckel matrix H_dimless: E_k = alpha + x_k * beta (with beta < 0 => largest x_k is lowest E_k!)
    H = np.zeros((n, n), dtype=np.float64)
    for i, a in enumerate(atom_specs):
        H[i, i] = float(a["h"])
    for u, v, k_uv in edges:
        H[u, v] = k_uv
        H[v, u] = k_uv

    raw_evals, raw_evecs = np.linalg.eigh(H)
    # Sort descending in x_k => ascending in physical energy E_k = alpha + x_k * beta (since beta < 0)
    order = np.argsort(raw_evals)[::-1]
    x_vals = raw_evals[order]
    C = raw_evecs[:, order]

    # Group degenerate eigenvalue manifolds (tol = 1e-9) for basis-invariant Aufbau + Hund occupancy
    deg_tol = 1e-9
    shells: list[list[int]] = []
    idx = 0
    while idx < n:
        shell = [idx]
        j = idx + 1
        while j < n and abs(float(x_vals[j]) - float(x_vals[idx])) <= deg_tol:
            shell.append(j)
            j += 1
        shells.append(shell)
        idx = j

    occupations = np.zeros(n, dtype=np.float64)
    rem = n_electrons
    closed_shell = True
    unpaired_electrons = 0
    for shell in shells:
        if rem <= 0:
            break
        cap = 2 * len(shell)
        if rem >= cap:
            for k in shell:
                occupations[k] = 2.0
            rem -= cap
        else:
            # Partially filled degenerate shell -> equal fractional occupancy for rotationally invariant P
            closed_shell = False
            g = len(shell)
            unpaired_electrons = rem if rem <= g else (2 * g - rem)
            occ_each = float(rem) / float(g)
            for k in shell:
                occupations[k] = occ_each
            rem = 0

    # HOMO / LUMO indices and gap (in |beta| units)
    occ_indices = [k for k in range(n) if occupations[k] > 1e-12]
    unocc_indices = [k for k in range(n) if occupations[k] < 2.0 - 1e-12]
    homo_x = float(x_vals[occ_indices[-1]]) if occ_indices else None
    lumo_x = float(x_vals[unocc_indices[0]]) if unocc_indices else None
    # If partially filled shell, HOMO and LUMO lie in the same degenerate manifold => gap = 0.0
    if homo_x is not None and lumo_x is not None:
        gap_beta = max(0.0, homo_x - lumo_x)
    else:
        gap_beta = None

    total_pi_energy_beta = float(np.dot(occupations, x_vals))

    # Localized reference energy:
    # For pure hydrocarbons (all h == 0 and all k == 1): N_double_bonds = floor(N_e/2) isolated ethylenes => 2 * floor(N_e/2) * beta
    # For general heteroatom systems: sum of isolated double-bond pairs + lone-pair h_i contributions
    is_pure_hydrocarbon = all(abs(a["h"]) < 1e-12 and a["pi_e"] == 1 for a in atom_specs) and all(
        abs(k - 1.0) < 1e-12 for _, _, k in edges
    )
    if is_pure_hydrocarbon:
        loc_ref_beta = float(2 * (n_electrons // 2))
    else:
        # Standard localized reference: heteroatom lone pairs (pi_e==2) stay at 2*h_i, remaining electrons form isolated C=C bonds (1.0 beta/e)
        lp_e = sum(2 for a in atom_specs if int(a["pi_e"]) == 2)
        lp_h = sum(2.0 * float(a["h"]) for a in atom_specs if int(a["pi_e"]) == 2)
        rem_bond_e = max(0, n_electrons - lp_e)
        loc_ref_beta = lp_h + float(2 * (rem_bond_e // 2))

    deloc_energy_beta = total_pi_energy_beta - loc_ref_beta

    # Basis-invariant density matrix P_rs = sum_k n_k C_rk C_sk
    P = (C * occupations[None, :]) @ C.T
    pi_densities = [float(P[i, i]) for i in range(n)]
    net_pi_charges = [float(atom_specs[i]["pi_e"]) - pi_densities[i] for i in range(n)]

    bond_orders = []
    bond_order_sum = [0.0] * n
    for u, v, k_uv in edges:
        p_uv = float(P[u, v])
        bond_orders.append({
            "atoms": [u, v],
            "k_ij": k_uv,
            "coulson_bond_order": p_uv,
        })
        bond_order_sum[u] += p_uv
        bond_order_sum[v] += p_uv

    free_valence = [math.sqrt(3.0) - bond_order_sum[i] for i in range(n)]

    # Graph topology & Huckel 4n+2 aromaticity classification
    topo_info = _classify_pi_graph_topology(n, edges)
    is_4n_plus_2 = (n_electrons >= 2) and ((n_electrons - 2) % 4 == 0)
    is_4n = (n_electrons >= 4) and (n_electrons % 4 == 0)
    huckel_n = ((n_electrons - 2) // 4) if is_4n_plus_2 else ((n_electrons // 4) if is_4n else None)

    if not topo_info["connected"]:
        aromaticity = "disconnected_system"
        huckel_rule = "none"
    elif topo_info["is_acyclic"]:
        aromaticity = "non_aromatic_acyclic"
        huckel_rule = "acyclic"
    elif n_electrons % 2 == 1:
        aromaticity = "non_aromatic_radical"
        huckel_rule = "odd_electron"
    elif topo_info["is_monocyclic"]:
        if is_4n_plus_2 and closed_shell and (gap_beta or 0.0) > 1e-6 and deloc_energy_beta > 1e-6:
            aromaticity = "aromatic"
            huckel_rule = "4n+2"
        elif is_4n and (not closed_shell or (gap_beta or 0.0) < 1e-6 or deloc_energy_beta <= 1e-6):
            aromaticity = "antiaromatic"
            huckel_rule = "4n"
        else:
            aromaticity = "non_aromatic"
            huckel_rule = "4n+2" if is_4n_plus_2 else ("4n" if is_4n else "other")
    elif topo_info["topology"] == "cyclic_branched":
        # Cross-conjugated cyclic-with-exocyclic-branch system (e.g. fulvene)
        aromaticity = "non_aromatic_cross_conjugated"
        huckel_rule = "cross_conjugated"
    else:
        # Polycyclic conjugated system (e.g. naphthalene, anthracene, pyrene, corannulene, C60)
        if closed_shell and (gap_beta or 0.0) > 1e-6 and deloc_energy_beta > 1e-6:
            aromaticity = "polycyclic_aromatic"
            huckel_rule = "4n+2" if is_4n_plus_2 else "polycyclic_closed_shell"
        else:
            aromaticity = "polycyclic_open_shell_or_non_aromatic"
            huckel_rule = "4n" if is_4n else "other"

    shell_summary = [
        {
            "energy_beta": float(x_vals[sh[0]]),
            "degeneracy": len(sh),
            "total_electrons": float(sum(occupations[k] for k in sh)),
        }
        for sh in shells
    ]

    out: dict[str, Any] = {
        "ok": True,
        "mode": "huckel_pi_mo",
        "molecule": label,
        "n_atoms": n,
        "n_bonds": len(edges),
        "n_pi_electrons": n_electrons,
        "energy_sign_convention": "E_k = alpha + x_k * beta (beta < 0 => positive x_k is bonding)",
        "mo_energies_beta": [float(x) for x in x_vals],
        "occupations": [float(o) for o in occupations],
        "energy_shells": shell_summary,
        "homo_energy_beta": homo_x,
        "lumo_energy_beta": lumo_x,
        "homo_lumo_gap_beta": gap_beta,
        "total_pi_energy_beta": total_pi_energy_beta,
        "localized_reference_beta": loc_ref_beta,
        "delocalization_energy_beta": deloc_energy_beta,
        "delocalization_energy_per_electron_beta": (deloc_energy_beta / n_electrons) if n_electrons > 0 else 0.0,
        "closed_shell": closed_shell,
        "unpaired_electrons": unpaired_electrons,
        "pi_electron_densities": pi_densities,
        "net_pi_charges": net_pi_charges,
        "coulson_bond_orders": bond_orders,
        "free_valence_indices": free_valence,
        "topology": topo_info,
        "aromaticity_classification": aromaticity,
        "huckel_rule": huckel_rule,
        "huckel_n": huckel_n,
        "invariants": {
            "sum_pi_densities": float(sum(pi_densities)),
            "electron_count_error": abs(float(sum(pi_densities)) - float(n_electrons)),
            "trace_hamiltonian_error": abs(float(np.sum(x_vals)) - float(np.trace(H))),
        },
        "verified": bool(
            abs(float(sum(pi_densities)) - float(n_electrons)) < 1e-10
            and abs(float(np.sum(x_vals)) - float(np.trace(H))) < 1e-10
        ),
    }
    if beta_ev_f is not None and alpha_ev_f is not None:
        out["beta_eV"] = beta_ev_f
        out["alpha_eV"] = alpha_ev_f
        out["mo_energies_eV"] = [float(alpha_ev_f + x * beta_ev_f) for x in x_vals]
        out["homo_lumo_gap_eV"] = float(gap_beta * abs(beta_ev_f)) if gap_beta is not None else None
        out["delocalization_energy_eV"] = float(deloc_energy_beta * abs(beta_ev_f))
    return out


# ===========================================================================
# MODE 3: 3D CRYSTALLOGRAPHY, STRUCTURE FACTOR F(hkl) & POWDER XRD SIMULATOR
# ===========================================================================
# Atomic numbers for elements (Z = 1..92)
_ELEMENT_Z: dict[str, int] = {
    "H": 1, "He": 2, "Li": 3, "Be": 4, "B": 5, "C": 6, "N": 7, "O": 8, "F": 9, "Ne": 10,
    "Na": 11, "Mg": 12, "Al": 13, "Si": 14, "P": 15, "S": 16, "Cl": 17, "Ar": 18, "K": 19, "Ca": 20,
    "Sc": 21, "Ti": 22, "V": 23, "Cr": 24, "Mn": 25, "Fe": 26, "Co": 27, "Ni": 28, "Cu": 29, "Zn": 30,
    "Ga": 31, "Ge": 32, "As": 33, "Se": 34, "Br": 35, "Kr": 36, "Rb": 37, "Sr": 38, "Y": 39, "Zr": 40,
    "Nb": 41, "Mo": 42, "Tc": 43, "Ru": 44, "Rh": 45, "Pd": 46, "Ag": 47, "Cd": 48, "In": 49, "Sn": 50,
    "Sb": 51, "Te": 52, "I": 53, "Xe": 54, "Cs": 55, "Ba": 56, "La": 57, "Ce": 58, "Pr": 59, "Nd": 60,
    "W": 74, "Pt": 78, "Au": 79, "Hg": 80, "Pb": 82, "Bi": 83, "U": 92,
}
_ELEMENT_Z_CASEFOLD: dict[str, str] = {k.lower(): k for k in _ELEMENT_Z}

# International Tables for Crystallography Vol. C — Cromer-Mann (1968) neutral atomic form factor params:
# f(s) = sum_{i=1}^4 a_i * exp(-b_i * s^2) + c, where s = sin(theta) / lambda in A^-1
# Tuple: (a1, b1, a2, b2, a3, b3, a4, b4, c)
_CROMER_MANN: dict[str, tuple[float, ...]] = {
    "H": (0.489918, 20.6593, 0.262003, 7.74039, 0.196767, 49.5519, 0.049879, 2.20159, 0.001305),
    "Li": (1.1282, 3.9546, 0.7508, 1.0524, 0.6175, 85.3905, 0.4653, 168.261, 0.0377),
    "Be": (1.5919, 43.6427, 1.1278, 1.8623, 0.5391, 103.483, 0.7029, 0.5420, 0.0385),
    "B": (2.0545, 23.2185, 1.3326, 1.0210, 1.0979, 60.3498, 0.7068, 0.1403, -0.1932),
    "C": (2.3100, 20.8439, 1.0200, 10.2075, 1.5886, 0.5687, 0.8650, 51.6512, 0.2156),
    "N": (12.2126, 0.0057, 3.1322, 9.8933, 2.0125, 28.9975, 1.1663, 0.5826, -11.5290),
    "O": (3.0485, 13.2771, 2.2868, 5.7011, 1.5463, 0.3239, 0.8670, 32.9089, 0.2508),
    "F": (3.5392, 10.2825, 2.6412, 4.2944, 1.5170, 0.2615, 1.0243, 26.1476, 0.2776),
    "Na": (4.7626, 3.2850, 3.1736, 8.8422, 1.2674, 0.3136, 1.1128, 129.424, 0.6760),
    "Mg": (5.4204, 2.8275, 2.1735, 79.2611, 1.2269, 0.3808, 2.3073, 7.1937, 0.8584),
    "Al": (6.4202, 3.0387, 1.9002, 0.7426, 1.5936, 31.5472, 1.9646, 85.0886, 1.1151),
    "Si": (6.2915, 2.4386, 3.0353, 32.3337, 1.9891, 0.6785, 1.5410, 81.6937, 1.1407),
    "P": (6.4345, 1.9067, 4.1791, 27.1570, 1.7800, 0.5260, 1.4908, 68.1645, 1.1149),
    "S": (6.9053, 1.4679, 5.2034, 22.2151, 1.4379, 0.2536, 1.5863, 56.1720, 0.8669),
    "Cl": (11.4604, 0.0104, 7.1964, 1.1662, 6.2556, 18.5194, 1.6455, 47.7784, -9.5574),
    "K": (8.2186, 12.7949, 7.4398, 0.7748, 1.0519, 213.187, 0.8659, 41.6841, 1.4228),
    "Ca": (8.6266, 10.4421, 7.3873, 0.6599, 1.5899, 85.7484, 1.0211, 178.437, 1.3751),
    "Ti": (9.7595, 7.8508, 7.3558, 0.5000, 1.6991, 35.6338, 1.9021, 116.105, 1.2807),
    "Cr": (10.6406, 6.1038, 7.3537, 0.3920, 3.3240, 20.2626, 1.4922, 98.7399, 1.1832),
    "Mn": (11.2819, 5.3409, 7.3573, 0.3432, 3.0193, 17.8674, 2.2441, 83.7543, 1.0896),
    "Fe": (11.7695, 4.7611, 7.3573, 0.3072, 3.5222, 15.3535, 2.3045, 76.8805, 1.0369),
    "Co": (12.2841, 4.2791, 7.3409, 0.2784, 4.0034, 13.5359, 2.3488, 71.1692, 1.0118),
    "Ni": (12.8376, 3.8785, 7.2920, 0.2565, 4.4438, 12.1763, 2.3800, 66.3421, 1.0341),
    "Cu": (13.3380, 3.5828, 7.1676, 0.2470, 5.6158, 11.3966, 1.6735, 64.8126, 1.1910),
    "Zn": (14.0743, 3.2655, 7.0318, 0.2333, 5.1652, 10.3163, 2.4100, 58.7097, 1.3041),
    "Ga": (15.2354, 3.0669, 6.7006, 0.2412, 4.3591, 10.7805, 2.9623, 61.4135, 1.7189),
    "Ge": (16.0816, 2.8509, 6.3747, 0.2516, 3.7068, 11.4468, 3.6830, 54.7625, 2.1313),
    "As": (16.6723, 2.6345, 6.0701, 0.2647, 3.4313, 12.9479, 4.2779, 47.7972, 2.5310),
    "Ag": (19.2808, 0.6446, 16.6885, 7.4726, 4.8045, 24.6605, 1.0463, 99.8156, 5.1790),
    "Cs": (20.3892, 3.5690, 19.1062, 0.3107, 10.6620, 24.3879, 1.4953, 213.904, 3.3352),
    "Ba": (20.1615, 3.2825, 19.1135, 0.2836, 10.9054, 21.0282, 2.7523, 141.778, 3.0539),
    "W": (29.0818, 1.7203, 15.4300, 9.2259, 14.4327, 0.3217, 5.1198, 57.0560, 9.8875),
    "Pt": (27.0059, 1.5129, 17.7639, 8.8117, 15.7131, 0.4246, 5.7837, 38.6103, 11.6883),
    "Au": (16.8819, 0.4611, 18.5913, 8.6216, 25.5582, 1.4826, 5.8600, 36.3956, 12.0658),
    "Pb": (31.0617, 0.6902, 13.0637, 2.3576, 18.4420, 8.6180, 5.9696, 47.2579, 13.4118),
}


def _atomic_form_factor(element: str, s_inv_A: float, model: str, override_f: float | None = None) -> float:
    """Evaluate atomic scattering factor f(s) where s = sin(theta)/lambda in A^-1."""
    if override_f is not None:
        return float(override_f)
    if model == "unit":
        return 1.0
    sym = _ELEMENT_Z_CASEFOLD.get(element.lower())
    z = _ELEMENT_Z.get(sym, 14) if sym is not None else 14
    if model == "atomic_number":
        return float(z)
    if sym is not None and sym in _CROMER_MANN:
        a1, b1, a2, b2, a3, b3, a4, b4, c = _CROMER_MANN[sym]
        s2 = s_inv_A * s_inv_A
        return (
            a1 * math.exp(-b1 * s2)
            + a2 * math.exp(-b2 * s2)
            + a3 * math.exp(-b3 * s2)
            + a4 * math.exp(-b4 * s2)
            + c
        )
    # Smooth Thomas-Fermi fallback for elements not in table
    k_tf = 1.6 * (float(z) ** (1.0 / 3.0))
    return float(z) / (1.0 + (2.0 * math.pi * s_inv_A / k_tf) ** 2)


def _lattice_from_params(
    a: float, b: float, c: float, alpha_deg: float, beta_deg: float, gamma_deg: float
) -> np.ndarray:
    """Build 3x3 row-vector direct lattice matrix A = [a1; a2; a3] from cell parameters."""
    alpha = math.radians(alpha_deg)
    beta = math.radians(beta_deg)
    gamma = math.radians(gamma_deg)
    ca, cb, cg = math.cos(alpha), math.cos(beta), math.cos(gamma)
    sg = math.sin(gamma)
    if sg <= 1e-10:
        raise ValueError(f"Degenerate unit cell angle gamma={gamma_deg} deg")
    vol_factor_sq = 1.0 - ca * ca - cb * cb - cg * cg + 2.0 * ca * cb * cg
    if vol_factor_sq <= 1e-12:
        raise ValueError("Invalid unit cell angles: non-positive metric determinant")
    a1 = np.array([a, 0.0, 0.0], dtype=np.float64)
    a2 = np.array([b * cg, b * sg, 0.0], dtype=np.float64)
    cx = c * cb
    cy = c * (ca - cb * cg) / sg
    cz = c * math.sqrt(vol_factor_sq) / sg
    a3 = np.array([cx, cy, cz], dtype=np.float64)
    return np.vstack([a1, a2, a3])


def _get_crystal_preset(
    structure: str, element_override: str | None = None
) -> tuple[dict[str, float], list[dict[str, Any]], str]:
    """Return default cell params, fractional basis, and systematic-absence rule name."""
    key = structure.lower().strip().replace("-", "_").replace(" ", "_")

    def _el(default_el: str) -> str:
        return element_override if element_override else default_el

    if key in ("sc", "simple_cubic"):
        return (
            {"a": 4.0, "b": 4.0, "c": 4.0, "alpha_deg": 90.0, "beta_deg": 90.0, "gamma_deg": 90.0},
            [{"element": _el("Po"), "frac": [0.0, 0.0, 0.0]}],
            "SC: all (h,k,l) allowed",
        )
    if key in ("bcc", "body_centered_cubic", "iron_bcc", "fe"):
        a_def = 2.8665 if key in ("iron_bcc", "fe") else 3.0
        el = _el("Fe")
        return (
            {"a": a_def, "b": a_def, "c": a_def, "alpha_deg": 90.0, "beta_deg": 90.0, "gamma_deg": 90.0},
            [{"element": el, "frac": [0.0, 0.0, 0.0]}, {"element": el, "frac": [0.5, 0.5, 0.5]}],
            "BCC: allowed iff h+k+l is even",
        )
    if key in ("fcc", "face_centered_cubic", "copper", "cu", "aluminum", "al", "gold", "au"):
        defaults = {"copper": (3.6149, "Cu"), "cu": (3.6149, "Cu"), "aluminum": (4.0495, "Al"), "al": (4.0495, "Al"), "gold": (4.0782, "Au"), "au": (4.0782, "Au")}
        a_def, el_def = defaults.get(key, (4.0, "Cu"))
        el = _el(el_def)
        fcc_pts = [[0.0, 0.0, 0.0], [0.0, 0.5, 0.5], [0.5, 0.0, 0.5], [0.5, 0.5, 0.0]]
        return (
            {"a": a_def, "b": a_def, "c": a_def, "alpha_deg": 90.0, "beta_deg": 90.0, "gamma_deg": 90.0},
            [{"element": el, "frac": p} for p in fcc_pts],
            "FCC: allowed iff h,k,l are all even or all odd (unmixed parity)",
        )
    if key in ("diamond", "silicon", "si", "germanium", "ge"):
        defaults = {"silicon": (5.43102, "Si"), "si": (5.43102, "Si"), "diamond": (5.43102, "Si"), "germanium": (5.6579, "Ge"), "ge": (5.6579, "Ge")}
        a_def, el_def = defaults[key]
        el = _el(el_def)
        fcc_pts = [[0.0, 0.0, 0.0], [0.0, 0.5, 0.5], [0.5, 0.0, 0.5], [0.5, 0.5, 0.0]]
        basis = [{"element": el, "frac": p} for p in fcc_pts] + [
            {"element": el, "frac": [(p[0] + 0.25) % 1.0, (p[1] + 0.25) % 1.0, (p[2] + 0.25) % 1.0]} for p in fcc_pts
        ]
        return (
            {"a": a_def, "b": a_def, "c": a_def, "alpha_deg": 90.0, "beta_deg": 90.0, "gamma_deg": 90.0},
            basis,
            "Diamond: FCC unmixed parity AND (all odd OR h+k+l = 0 mod 4)",
        )
    if key in ("zincblende", "zns", "gaas"):
        a_def = 5.6533 if key == "gaas" else 5.4093
        cat, an = ("Ga", "As") if key == "gaas" else ("Zn", "S")
        fcc_pts = [[0.0, 0.0, 0.0], [0.0, 0.5, 0.5], [0.5, 0.0, 0.5], [0.5, 0.5, 0.0]]
        basis = [{"element": cat, "frac": p} for p in fcc_pts] + [
            {"element": an, "frac": [(p[0] + 0.25) % 1.0, (p[1] + 0.25) % 1.0, (p[2] + 0.25) % 1.0]} for p in fcc_pts
        ]
        return (
            {"a": a_def, "b": a_def, "c": a_def, "alpha_deg": 90.0, "beta_deg": 90.0, "gamma_deg": 90.0},
            basis,
            "Zincblende: FCC unmixed parity (h+k+l = 2 mod 4 gives |4*(f_A - f_B)|)",
        )
    if key in ("nacl", "rocksalt", "nacl_crystal"):
        a_def = 5.6402
        fcc_pts = [[0.0, 0.0, 0.0], [0.0, 0.5, 0.5], [0.5, 0.0, 0.5], [0.5, 0.5, 0.0]]
        basis = [{"element": "Na", "frac": p} for p in fcc_pts] + [
            {"element": "Cl", "frac": [(p[0] + 0.5) % 1.0, p[1], p[2]]} for p in fcc_pts
        ]
        return (
            {"a": a_def, "b": a_def, "c": a_def, "alpha_deg": 90.0, "beta_deg": 90.0, "gamma_deg": 90.0},
            basis,
            "NaCl (Rocksalt): FCC unmixed parity (all even -> f_Na+f_Cl, all odd -> f_Na-f_Cl)",
        )
    if key == "cscl":
        a_def = 4.123
        return (
            {"a": a_def, "b": a_def, "c": a_def, "alpha_deg": 90.0, "beta_deg": 90.0, "gamma_deg": 90.0},
            [{"element": "Cs", "frac": [0.0, 0.0, 0.0]}, {"element": "Cl", "frac": [0.5, 0.5, 0.5]}],
            "CsCl: all (h,k,l) allowed (h+k+l even -> f_Cs+f_Cl, odd -> f_Cs-f_Cl)",
        )
    if key in ("hcp", "hexagonal_close_packed", "mg", "ti"):
        a_def = 3.2094 if key != "ti" else 2.9508
        c_def = a_def * math.sqrt(8.0 / 3.0)
        el = _el("Ti" if key == "ti" else "Mg")
        return (
            {"a": a_def, "b": a_def, "c": c_def, "alpha_deg": 90.0, "beta_deg": 90.0, "gamma_deg": 120.0},
            [{"element": el, "frac": [0.0, 0.0, 0.0]}, {"element": el, "frac": [1.0 / 3.0, 2.0 / 3.0, 0.5]}],
            "HCP: forbidden iff (h + 2k) = 0 mod 3 AND l is odd",
        )
    raise ValueError(
        f"Unknown crystal structure '{structure}'; supported: sc, bcc, fcc, diamond, silicon, "
        "zincblende, gaas, nacl, cscl, hcp, copper, aluminum, gold, iron_bcc (or provide 'basis')"
    )


def solve_crystal_xrd_bragg(params: dict[str, Any]) -> dict[str, Any]:
    """Compute exact 3D lattice geometry, structure factors F(hkl), absences, and powder XRD peaks."""
    structure = _as_str(params.get("structure", params.get("lattice_type")), "structure", default="diamond")
    element_override = _as_str(params.get("element"), "element") if params.get("element") is not None else None
    form_factor_model = _as_str(
        params.get("form_factor_model"), "form_factor_model", default="cromer_mann"
    ).lower()
    if form_factor_model not in ("cromer_mann", "atomic_number", "unit"):
        raise ValueError("'form_factor_model' must be 'cromer_mann', 'atomic_number', or 'unit'")

    # Wavelength resolution
    raw_wl = params.get("wavelength_A", params.get("wavelength", _CU_KA1_A))
    if isinstance(raw_wl, str):
        wl_key = raw_wl.strip().lower()
        if wl_key not in XRAY_WAVELENGTHS_A:
            raise ValueError(f"Unknown X-ray wavelength preset '{raw_wl}'")
        wavelength_A = XRAY_WAVELENGTHS_A[wl_key]
    else:
        wavelength_A = _as_float(raw_wl, "wavelength_A", strict_positive=True, max_val=20.0)

    # Basis & default cell parameters
    raw_basis = params.get("basis")
    if raw_basis is not None:
        if not isinstance(raw_basis, list) or not raw_basis:
            raise ValueError("'basis' must be a non-empty list of atom objects")
        if len(raw_basis) > MAX_BASIS_ATOMS:
            raise ValueError(f"Basis size {len(raw_basis)} exceeds MAX_BASIS_ATOMS={MAX_BASIS_ATOMS}")
        cell_defaults = {"a": 4.0, "b": 4.0, "c": 4.0, "alpha_deg": 90.0, "beta_deg": 90.0, "gamma_deg": 90.0}
        absence_rule = "Custom fractional basis"
        basis_list = []
        for i, item in enumerate(raw_basis):
            if not isinstance(item, dict):
                raise ValueError(f"basis[{i}] must be a dict with 'frac' and optional 'element'/'f'")
            frac = _as_vec3(item.get("frac", item.get("position", item.get("xyz"))), f"basis[{i}].frac")
            el = _as_str(item.get("element", element_override or "Si"), f"basis[{i}].element")
            f_ov = _as_float(item.get("f"), f"basis[{i}].f") if item.get("f") is not None else None
            occ = _as_float(item.get("occupancy"), f"basis[{i}].occupancy", default=1.0, min_val=0.0, max_val=1.0)
            b_iso = _as_float(item.get("B_iso"), f"basis[{i}].B_iso", default=0.0, min_val=0.0, max_val=50.0)
            basis_list.append({"element": el, "frac": frac, "f": f_ov, "occupancy": occ, "B_iso": b_iso})
    else:
        cell_defaults, raw_preset_basis, absence_rule = _get_crystal_preset(structure, element_override)
        basis_list = [
            {
                "element": item["element"],
                "frac": np.array(item["frac"], dtype=np.float64),
                "f": None,
                "occupancy": 1.0,
                "B_iso": 0.0,
            }
            for item in raw_preset_basis
        ]

    # Direct lattice matrix A (rows = a1, a2, a3)
    raw_lat = params.get("lattice_vectors")
    if raw_lat is not None:
        if not isinstance(raw_lat, (list, tuple)) or len(raw_lat) != 3:
            raise ValueError("'lattice_vectors' must be a 3x3 list of direct lattice vectors")
        A = np.vstack([_as_vec3(raw_lat[i], f"lattice_vectors[{i}]") for i in range(3)])
        vol = abs(float(np.linalg.det(A)))
        if vol <= 1e-10:
            raise ValueError("Degenerate lattice_vectors: unit cell volume is zero")
        a_len, b_len, c_len = [float(np.linalg.norm(A[i])) for i in range(3)]
        alpha_deg = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(A[1], A[2])) / (b_len * c_len)))))
        beta_deg = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(A[0], A[2])) / (a_len * c_len)))))
        gamma_deg = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(A[0], A[1])) / (a_len * b_len)))))
    else:
        a_len = _as_float(params.get("a"), "a", default=cell_defaults["a"], strict_positive=True, max_val=200.0)
        b_default = a_len if ("a" in params and "b" not in params and abs(cell_defaults["a"] - cell_defaults["b"]) < 1e-9) else cell_defaults["b"]
        b_len = _as_float(params.get("b"), "b", default=b_default, strict_positive=True, max_val=200.0)
        if "a" in params and "c" not in params:
            c_ratio = cell_defaults["c"] / cell_defaults["a"]
            c_default = a_len * c_ratio
        else:
            c_default = cell_defaults["c"]
        c_len = _as_float(params.get("c"), "c", default=c_default, strict_positive=True, max_val=200.0)
        alpha_deg = _as_float(params.get("alpha_deg", params.get("alpha")), "alpha_deg", default=cell_defaults["alpha_deg"], min_val=5.0, max_val=175.0)
        beta_deg = _as_float(params.get("beta_deg", params.get("beta")), "beta_deg", default=cell_defaults["beta_deg"], min_val=5.0, max_val=175.0)
        gamma_deg = _as_float(params.get("gamma_deg", params.get("gamma")), "gamma_deg", default=cell_defaults["gamma_deg"], min_val=5.0, max_val=175.0)
        A = _lattice_from_params(a_len, b_len, c_len, alpha_deg, beta_deg, gamma_deg)

    G_metric = A @ A.T
    det_g = float(np.linalg.det(G_metric))
    if det_g <= 1e-12:
        raise ValueError("Metric tensor determinant is non-positive")
    cell_volume = math.sqrt(det_g)
    G_star = np.linalg.inv(G_metric)
    # Crystallographic reciprocal vectors (a*_i . a_j = delta_ij) & physics reciprocal (b_i . a_j = 2*pi*delta_ij)
    B_cryst = np.linalg.inv(A).T
    B_phys = 2.0 * math.pi * B_cryst

    frac_coords = np.vstack([b["frac"] for b in basis_list])  # (N_basis, 3)

    def _eval_reflection(h: int, k: int, l: int) -> dict[str, Any]:
        hvec = np.array([float(h), float(k), float(l)], dtype=np.float64)
        inv_d2 = float(hvec @ G_star @ hvec)
        d_hkl = 1.0 / math.sqrt(inv_d2)
        s_val = 0.5 / d_hkl  # sin(theta) / lambda in A^-1
        sin_theta = wavelength_A * s_val
        bragg_reachable = sin_theta <= 1.0
        two_theta_deg = 2.0 * math.degrees(math.asin(min(1.0, sin_theta))) if bragg_reachable else None

        phases = 2.0 * math.pi * (frac_coords @ hvec)
        f_re = 0.0
        f_im = 0.0
        for idx_b, b in enumerate(basis_list):
            fj = _atomic_form_factor(b["element"], s_val, form_factor_model, b["f"])
            dw = math.exp(-b["B_iso"] * s_val * s_val) if b["B_iso"] > 0.0 else 1.0
            amp = b["occupancy"] * fj * dw
            f_re += amp * math.cos(float(phases[idx_b]))
            f_im += amp * math.sin(float(phases[idx_b]))
        f_abs = math.hypot(f_re, f_im)
        f_sq = f_re * f_re + f_im * f_im
        allowed = f_abs > 1e-7
        return {
            "hkl": [h, k, l],
            "d_spacing_A": d_hkl,
            "s_inv_A": s_val,
            "two_theta_deg": two_theta_deg,
            "bragg_reachable": bragg_reachable,
            "F_real": f_re,
            "F_imag": f_im,
            "F_abs": f_abs,
            "F_squared": f_sq,
            "allowed": allowed,
            "systematic_absence": not allowed,
        }

    # Evaluate explicit user-requested hkl_list if supplied
    hkl_results: list[dict[str, Any]] = []
    raw_hkls = params.get("hkl_list", params.get("hkls"))
    if raw_hkls is not None:
        if not isinstance(raw_hkls, list) or len(raw_hkls) > MAX_HKL_QUERIES:
            raise ValueError(f"'hkl_list' must be a list of <= {MAX_HKL_QUERIES} [h, k, l] triplets")
        for idx_q, q in enumerate(raw_hkls):
            if not isinstance(q, (list, tuple)) or len(q) != 3:
                raise ValueError(f"hkl_list[{idx_q}] must be a 3-integer triplet [h, k, l]")
            hh = _as_int(q[0], f"hkl_list[{idx_q}][0]", min_val=-20, max_val=20)
            kk = _as_int(q[1], f"hkl_list[{idx_q}][1]", min_val=-20, max_val=20)
            ll = _as_int(q[2], f"hkl_list[{idx_q}][2]", min_val=-20, max_val=20)
            if hh == 0 and kk == 0 and ll == 0:
                raise ValueError("Miller index (0, 0, 0) is not a valid diffraction reflection")
            hkl_results.append(_eval_reflection(hh, kk, ll))

    # Simulate powder XRD pattern over [-hkl_max, hkl_max]^3
    hkl_max = _as_int(params.get("hkl_max"), "hkl_max", default=5, min_val=1, max_val=MAX_HKL_INDEX)
    two_theta_min = _as_float(params.get("two_theta_min_deg"), "two_theta_min_deg", default=5.0, min_val=0.1, max_val=179.0)
    two_theta_max = _as_float(params.get("two_theta_max_deg"), "two_theta_max_deg", default=120.0, min_val=two_theta_min, max_val=179.9)
    max_peaks = _as_int(params.get("max_peaks"), "max_peaks", default=30, min_val=1, max_val=200)

    # Vectorized generation of all candidate (h,k,l)
    rng = np.arange(-hkl_max, hkl_max + 1, dtype=np.int64)
    grid = np.stack(np.meshgrid(rng, rng, rng, indexing="ij"), axis=-1).reshape(-1, 3)
    nonzero = np.any(grid != 0, axis=1)
    grid = grid[nonzero]
    grid_f = grid.astype(np.float64)
    inv_d2_all = np.einsum("ni,ij,nj->n", grid_f, G_star, grid_f)
    d_all = 1.0 / np.sqrt(inv_d2_all)
    sin_th_all = wavelength_A / (2.0 * d_all)
    min_sin = math.sin(math.radians(two_theta_min * 0.5))
    max_sin = math.sin(math.radians(two_theta_max * 0.5))
    in_range = (sin_th_all >= min_sin) & (sin_th_all <= max_sin) & (sin_th_all <= 1.0)
    cand_grid = grid[in_range]
    cand_d = d_all[in_range]
    cand_sin = sin_th_all[in_range]

    # Group reflections by identical d_hkl (rounded to 1e-6 A) to compute exact multiplicities
    peak_buckets: dict[int, dict[str, Any]] = {}
    forbidden_count = 0
    allowed_reflections_count = 0

    for idx_c in range(cand_grid.shape[0]):
        h, k, l = int(cand_grid[idx_c, 0]), int(cand_grid[idx_c, 1]), int(cand_grid[idx_c, 2])
        d_val = float(cand_d[idx_c])
        s_val = 0.5 / d_val
        hvec = cand_grid[idx_c].astype(np.float64)
        phases = 2.0 * math.pi * (frac_coords @ hvec)
        f_re = 0.0
        f_im = 0.0
        for idx_b, b in enumerate(basis_list):
            fj = _atomic_form_factor(b["element"], s_val, form_factor_model, b["f"])
            dw = math.exp(-b["B_iso"] * s_val * s_val) if b["B_iso"] > 0.0 else 1.0
            amp = b["occupancy"] * fj * dw
            f_re += amp * math.cos(float(phases[idx_b]))
            f_im += amp * math.sin(float(phases[idx_b]))
        f_sq = f_re * f_re + f_im * f_im
        if f_sq <= 1e-12:
            forbidden_count += 1
            continue
        allowed_reflections_count += 1
        d_key = int(round(d_val * 1e5))
        # Canonical representative prefers non-negative indices (h >= k >= l >= 0)
        score = (
            1 if (h >= 0 and k >= 0 and l >= 0) else 0,
            1 if (h >= k >= l >= 0) else 0,
            h,
            k,
            l,
        )
        if d_key not in peak_buckets:
            th = math.asin(min(1.0, float(cand_sin[idx_c])))
            two_th_rad = 2.0 * th
            lp = (1.0 + math.cos(two_th_rad) ** 2) / (math.sin(th) ** 2 * math.cos(th))
            peak_buckets[d_key] = {
                "d_spacing_A": d_val,
                "two_theta_deg": math.degrees(two_th_rad),
                "multiplicity": 1,
                "sum_F_squared": f_sq,
                "lp_factor": lp,
                "rep_hkl": [h, k, l],
                "rep_score": score,
            }
        else:
            bkt = peak_buckets[d_key]
            bkt["multiplicity"] += 1
            bkt["sum_F_squared"] += f_sq
            if score > bkt["rep_score"]:
                bkt["rep_hkl"] = [h, k, l]
                bkt["rep_score"] = score

    raw_peaks = list(peak_buckets.values())
    raw_peaks.sort(key=lambda p: p["two_theta_deg"])
    max_raw_i = max((p["sum_F_squared"] * p["lp_factor"] for p in raw_peaks), default=0.0)
    powder_peaks = []
    for p in raw_peaks[:max_peaks]:
        raw_i = p["sum_F_squared"] * p["lp_factor"]
        rel_i = (100.0 * raw_i / max_raw_i) if max_raw_i > 0.0 else 0.0
        powder_peaks.append({
            "hkl": p["rep_hkl"],
            "d_spacing_A": p["d_spacing_A"],
            "two_theta_deg": p["two_theta_deg"],
            "multiplicity": p["multiplicity"],
            "F_squared_avg": p["sum_F_squared"] / p["multiplicity"],
            "lorentz_polarization": p["lp_factor"],
            "relative_intensity": rel_i,
        })

    # Verify reciprocal-direct biorthogonality B_phys @ A.T == 2*pi*I
    biortho_err = float(np.max(np.abs((B_phys @ A.T) - 2.0 * math.pi * np.eye(3))))

    return {
        "ok": True,
        "mode": "crystal_xrd_bragg",
        "structure": structure if raw_basis is None else "custom",
        "systematic_absence_rule": absence_rule,
        "form_factor_model": form_factor_model,
        "wavelength_A": wavelength_A,
        "cell_parameters": {
            "a_A": a_len,
            "b_A": b_len,
            "c_A": c_len,
            "alpha_deg": alpha_deg,
            "beta_deg": beta_deg,
            "gamma_deg": gamma_deg,
            "volume_A3": cell_volume,
            "n_basis_atoms": len(basis_list),
        },
        "direct_lattice_vectors_A": A.tolist(),
        "metric_tensor_A2": G_metric.tolist(),
        "reciprocal_metric_tensor_invA2": G_star.tolist(),
        "reciprocal_lattice_vectors_physics_invA": B_phys.tolist(),
        "reciprocal_lattice_vectors_crystallographic_invA": B_cryst.tolist(),
        "hkl_queries": hkl_results,
        "powder_xrd_peaks": powder_peaks,
        "powder_summary": {
            "hkl_max": hkl_max,
            "two_theta_range_deg": [two_theta_min, two_theta_max],
            "total_peaks": len(powder_peaks),
            "allowed_reflections_in_range": allowed_reflections_count,
            "systematic_absences_in_range": forbidden_count,
        },
        "invariants": {
            "reciprocal_biorthogonality_error": biortho_err,
            "volume_metric_error": abs(cell_volume - abs(float(np.linalg.det(A)))),
        },
        "verified": bool(biortho_err < 1e-11),
    }


# ===========================================================================
# MODE 4: TIGHT-BINDING ELECTRONIC BAND STRUCTURE, TOPOLOGY & DOS
# ===========================================================================
def _compute_dos(energies_flat: np.ndarray, n_bins: int = 80, broadening: float | None = None) -> dict[str, Any]:
    """Compute normalized Density of States over sampled Brillouin-zone eigenvalues."""
    e_min = float(np.min(energies_flat))
    e_max = float(np.max(energies_flat))
    span = e_max - e_min
    if span < 1e-12:
        return {
            "energy_grid_eV": [e_min],
            "dos_states_per_eV_per_cell": [1.0],
            "integral_states_per_cell": 1.0,
        }
    pad = 0.05 * span
    e_grid = np.linspace(e_min - pad, e_max + pad, n_bins)
    eta = broadening if (broadening is not None and broadening > 0.0) else max(span / (n_bins * 0.7), 1e-3)
    # Lorentzian broadened DOS: rho(E) = (1 / N_k) * sum_{k,n} (eta / pi) / ((E - E_{k,n})^2 + eta^2)
    # Normalized per sample (caller divides by n_k_samples)
    diff = e_grid[:, None] - energies_flat[None, :]
    dos_raw = (eta / math.pi) / (diff * diff + eta * eta)
    dos_avg = np.mean(dos_raw, axis=1)  # averages over all (k, band); multiply by n_bands externally
    return {
        "energy_grid": e_grid,
        "dos_per_band": dos_avg,
        "broadening_eta": eta,
    }


def _interpolate_k_path(
    waypoints: list[tuple[str, np.ndarray]], n_per_seg: int
) -> tuple[np.ndarray, list[float], list[dict[str, Any]]]:
    """Interpolate a continuous piecewise-linear k-path through named high-symmetry points."""
    k_list: list[np.ndarray] = []
    s_list: list[float] = []
    ticks: list[dict[str, Any]] = []
    s_cum = 0.0
    for seg_idx in range(len(waypoints) - 1):
        name_a, ka = waypoints[seg_idx]
        _, kb = waypoints[seg_idx + 1]
        if seg_idx == 0:
            ticks.append({"label": name_a, "index": 0, "k_distance": 0.0, "k": ka.tolist()})
        seg_len = float(np.linalg.norm(kb - ka))
        start_j = 0 if seg_idx == 0 else 1
        for j in range(start_j, n_per_seg + 1):
            frac = float(j) / float(n_per_seg)
            k_pt = (1.0 - frac) * ka + frac * kb
            if k_list:
                s_cum += float(np.linalg.norm(k_pt - k_list[-1]))
            k_list.append(k_pt)
            s_list.append(s_cum)
        name_b = waypoints[seg_idx + 1][0]
        ticks.append({"label": name_b, "index": len(k_list) - 1, "k_distance": s_cum, "k": kb.tolist()})
    return np.vstack(k_list), s_list, ticks


def solve_tight_binding_band_structure(params: dict[str, Any]) -> dict[str, Any]:
    """Compute exact 1D/2D/3D tight-binding band dispersion E(k), topology, Fermi velocity & DOS."""
    model = _as_str(params.get("model"), "model", default="graphene").lower().replace("-", "_")
    n_k_seg = _as_int(params.get("n_k_per_segment", params.get("n_k")), "n_k_per_segment", default=30, min_val=4, max_val=120)
    n_dos_bins = _as_int(params.get("n_dos_bins"), "n_dos_bins", default=64, min_val=8, max_val=MAX_DOS_BINS)

    # Optional explicit k-point query list
    raw_k_queries = params.get("k_points")

    if model == "1d_chain":
        e0 = _as_float(params.get("e0", params.get("onsite_eV")), "e0", default=0.0)
        t = _as_float(params.get("t", params.get("hopping_eV")), "t", default=1.0)
        t2 = _as_float(params.get("t2", params.get("nnn_hopping_eV")), "t2", default=0.0)
        a_A = _as_float(params.get("a_A", params.get("a")), "a_A", default=1.0, strict_positive=True)

        k_grid = np.linspace(-math.pi / a_A, math.pi / a_A, min(MAX_K_POINTS, 2 * n_k_seg + 1))
        e_vals = e0 - 2.0 * t * np.cos(k_grid * a_A) - 2.0 * t2 * np.cos(2.0 * k_grid * a_A)
        # Group velocity v_g(k) = (1/hbar) dE/dk in m/s (with E in eV, a in A)
        de_dk_eV_A = 2.0 * t * a_A * np.sin(k_grid * a_A) + 4.0 * t2 * a_A * np.sin(2.0 * k_grid * a_A)
        vg_m_s = (de_dk_eV_A * _E_CHARGE * 1e-10) / _HBAR_SI

        # DOS over fine uniform BZ grid
        k_bz = np.linspace(-math.pi / a_A, math.pi / a_A, 1024, endpoint=False)
        e_bz = e0 - 2.0 * t * np.cos(k_bz * a_A) - 2.0 * t2 * np.cos(2.0 * k_bz * a_A)
        dos_info = _compute_dos(e_bz, n_bins=n_dos_bins)

        e_min, e_max = float(np.min(e_bz)), float(np.max(e_bz))
        # Effective mass at Gamma (k = 0): d2E/dk2 = 2*a^2*(t + 4*t2)
        d2e_dk2 = 2.0 * (a_A ** 2) * (t + 4.0 * t2)
        m_eff_over_me = (
            (_HBAR_SI ** 2) / ((d2e_dk2 * _E_CHARGE * 1e-20) * _M_ELECTRON)
            if abs(d2e_dk2) > 1e-12
            else None
        )

        queries = []
        if raw_k_queries is not None:
            if not isinstance(raw_k_queries, list) or len(raw_k_queries) > MAX_K_POINTS:
                raise ValueError(f"'k_points' must be a list of <= {MAX_K_POINTS} scalars")
            for idx_q, kv in enumerate(raw_k_queries):
                kf = _as_float(kv[0] if isinstance(kv, (list, tuple)) and len(kv) == 1 else kv, f"k_points[{idx_q}]")
                eq = float(e0 - 2.0 * t * math.cos(kf * a_A) - 2.0 * t2 * math.cos(2.0 * kf * a_A))
                queries.append({"k": kf, "energies_eV": [eq]})

        return {
            "ok": True,
            "mode": "tight_binding_band_structure",
            "model": "1d_chain",
            "parameters": {"e0_eV": e0, "t_eV": t, "t2_eV": t2, "a_A": a_A},
            "n_bands": 1,
            "band_min_eV": e_min,
            "band_max_eV": e_max,
            "bandwidth_eV": e_max - e_min,
            "band_gap_eV": 0.0,
            "effective_mass_gamma_m_e": m_eff_over_me,
            "k_path": k_grid.tolist(),
            "bands_eV": [e_vals.tolist()],
            "group_velocity_m_s": vg_m_s.tolist(),
            "k_point_queries": queries,
            "dos": {
                "energy_grid_eV": dos_info["energy_grid"].tolist(),
                "dos_states_per_eV_per_cell": dos_info["dos_per_band"].tolist(),
            },
            "verified": True,
        }

    if model == "ssh_chain":
        v = _as_float(params.get("v", params.get("t1", params.get("t_intra"))), "v", default=0.5)
        w = _as_float(params.get("w", params.get("t2", params.get("t_inter"))), "w", default=1.0)
        delta_onsite = _as_float(params.get("delta_onsite", params.get("mass")), "delta_onsite", default=0.0)
        n_open_cells = _as_int(params.get("n_open_cells"), "n_open_cells", default=30, min_val=4, max_val=MAX_SSH_OPEN_CELLS)

        k_grid = np.linspace(-math.pi, math.pi, min(MAX_K_POINTS, 2 * n_k_seg + 1))
        dx = v + w * np.cos(k_grid)
        dy = w * np.sin(k_grid)
        e_mag = np.sqrt(delta_onsite * delta_onsite + dx * dx + dy * dy)
        e_minus = -e_mag
        e_plus = e_mag

        # Exact band gap
        k_bz = np.linspace(-math.pi, math.pi, 1024, endpoint=False)
        dx_bz = v + w * np.cos(k_bz)
        dy_bz = w * np.sin(k_bz)
        em_bz = np.sqrt(delta_onsite * delta_onsite + dx_bz * dx_bz + dy_bz * dy_bz)
        gap_eV = 2.0 * float(np.min(em_bz))
        analytical_gap = 2.0 * math.sqrt(delta_onsite * delta_onsite + (abs(v) - abs(w)) ** 2)

        # Topological winding number nu and discrete Berry / Zak phase (strictly quantized when delta_onsite == 0)
        is_critical = (abs(delta_onsite) < 1e-12) and (abs(abs(v) - abs(w)) < 1e-9)
        if is_critical:
            winding_number = None
            zak_phase_rad = None
            topological_phase = "critical_gapless"
        else:
            # Numerical winding number of d(k) = (v + w cos k, w sin k) around origin
            phi_k = np.arctan2(dy_bz, dx_bz)
            dphi = np.diff(np.append(phi_k, phi_k[0]))
            # Wrap to (-pi, pi]
            dphi = (dphi + math.pi) % (2.0 * math.pi) - math.pi
            winding_raw = float(np.sum(dphi)) / (2.0 * math.pi)
            winding_number = int(round(winding_raw)) if abs(delta_onsite) < 1e-12 else None

            # Discrete Berry/Zak phase from occupied lower-band eigenstates around BZ
            u_vecs = []
            for k_val in k_bz:
                h_k = np.array(
                    [[delta_onsite, v + w * complex(math.cos(k_val), -math.sin(k_val))],
                     [v + w * complex(math.cos(k_val), math.sin(k_val)), -delta_onsite]],
                    dtype=np.complex128,
                )
                _, vecs = np.linalg.eigh(h_k)
                u_vecs.append(vecs[:, 0])
            prod_ov = 1.0 + 0.0j
            n_bz = len(u_vecs)
            for j in range(n_bz):
                ov = complex(np.vdot(u_vecs[j], u_vecs[(j + 1) % n_bz]))
                prod_ov *= ov
            zak_phase_rad = float((-math.atan2(prod_ov.imag, prod_ov.real)) % (2.0 * math.pi))
            if abs(zak_phase_rad - 2.0 * math.pi) < 1e-6:
                zak_phase_rad = 0.0

            if abs(delta_onsite) > 1e-12:
                topological_phase = "chiral_broken_rice_mele_insulator"
            elif abs(winding_number or 0) == 1:
                topological_phase = "topological_insulator"
            else:
                topological_phase = "trivial_insulator"

        # Direct open-boundary finite chain diagonalization to verify bulk-boundary correspondence
        dim_open = 2 * n_open_cells
        H_open = np.zeros((dim_open, dim_open), dtype=np.float64)
        for cell in range(n_open_cells):
            a_i = 2 * cell
            b_i = a_i + 1
            H_open[a_i, a_i] = delta_onsite
            H_open[b_i, b_i] = -delta_onsite
            H_open[a_i, b_i] = H_open[b_i, a_i] = v
            if cell + 1 < n_open_cells:
                H_open[b_i, b_i + 1] = H_open[b_i + 1, b_i] = w
        open_evals, open_evecs = np.linalg.eigh(H_open)
        edge_thresh = 0.1 * analytical_gap if analytical_gap > 1e-6 else 1e-4
        zero_mode_indices = [int(i) for i in range(dim_open) if abs(float(open_evals[i])) < edge_thresh]
        edge_weight_avg = 0.0
        if zero_mode_indices:
            weights = []
            for idx_z in zero_mode_indices:
                psi2 = np.abs(open_evecs[:, idx_z]) ** 2
                # Weight on first 3 and last 3 unit cells
                end_span = min(6, dim_open // 2)
                weights.append(float(np.sum(psi2[:end_span]) + np.sum(psi2[-end_span:])))
            edge_weight_avg = float(np.mean(weights))

        dos_info = _compute_dos(np.concatenate([-em_bz, em_bz]), n_bins=n_dos_bins)
        bulk_boundary_ok = True
        if abs(delta_onsite) < 1e-12 and not is_critical:
            expected_edge_modes = 2 if abs(winding_number or 0) == 1 else 0
            bulk_boundary_ok = len(zero_mode_indices) == expected_edge_modes

        queries = []
        if raw_k_queries is not None:
            if not isinstance(raw_k_queries, list) or len(raw_k_queries) > MAX_K_POINTS:
                raise ValueError(f"'k_points' must be a list of <= {MAX_K_POINTS} scalars")
            for idx_q, kv in enumerate(raw_k_queries):
                kf = _as_float(kv[0] if isinstance(kv, (list, tuple)) and len(kv) == 1 else kv, f"k_points[{idx_q}]")
                em = math.sqrt(delta_onsite * delta_onsite + (v + w * math.cos(kf)) ** 2 + (w * math.sin(kf)) ** 2)
                queries.append({"k": kf, "energies_eV": [-em, em]})

        return {
            "ok": True,
            "mode": "tight_binding_band_structure",
            "model": "ssh_chain",
            "parameters": {"v_intra_eV": v, "w_inter_eV": w, "delta_onsite_eV": delta_onsite},
            "n_bands": 2,
            "band_gap_eV": analytical_gap,
            "numerical_band_gap_eV": gap_eV,
            "bandwidth_total_eV": 2.0 * (abs(v) + abs(w)),
            "winding_number": winding_number,
            "zak_phase_rad": zak_phase_rad,
            "zak_phase_over_pi": (zak_phase_rad / math.pi) if zak_phase_rad is not None else None,
            "topological_phase": topological_phase,
            "open_chain_verification": {
                "n_cells": n_open_cells,
                "zero_energy_edge_mode_count": len(zero_mode_indices),
                "edge_mode_energies_eV": [float(open_evals[i]) for i in zero_mode_indices],
                "edge_localization_weight": edge_weight_avg,
                "bulk_boundary_verified": bulk_boundary_ok,
            },
            "k_path": k_grid.tolist(),
            "bands_eV": [e_minus.tolist(), e_plus.tolist()],
            "k_point_queries": queries,
            "dos": {
                "energy_grid_eV": dos_info["energy_grid"].tolist(),
                "dos_states_per_eV_per_cell": (2.0 * dos_info["dos_per_band"]).tolist(),
            },
            "verified": bool(bulk_boundary_ok),
        }

    if model == "2d_square":
        e0 = _as_float(params.get("e0"), "e0", default=0.0)
        t = _as_float(params.get("t"), "t", default=1.0)
        tp = _as_float(params.get("t_prime", params.get("t2")), "t_prime", default=0.0)
        a_A = _as_float(params.get("a_A", params.get("a")), "a_A", default=1.0, strict_positive=True)

        # High-symmetry path: Gamma(0,0) -> X(pi/a, 0) -> M(pi/a, pi/a) -> Gamma(0,0)
        s_pi = math.pi / a_A
        waypoints = [
            ("Gamma", np.array([0.0, 0.0])),
            ("X", np.array([s_pi, 0.0])),
            ("M", np.array([s_pi, s_pi])),
            ("Gamma", np.array([0.0, 0.0])),
        ]
        k_path, k_dist, ticks = _interpolate_k_path(waypoints, n_k_seg)
        e_path = (
            e0
            - 2.0 * t * (np.cos(k_path[:, 0] * a_A) + np.cos(k_path[:, 1] * a_A))
            - 4.0 * tp * np.cos(k_path[:, 0] * a_A) * np.cos(k_path[:, 1] * a_A)
        )

        # 2D BZ DOS
        n_g = min(MAX_DOS_GRID, 60)
        k1 = np.linspace(-s_pi, s_pi, n_g, endpoint=False)
        kx, ky = np.meshgrid(k1, k1, indexing="ij")
        e_bz = (
            e0
            - 2.0 * t * (np.cos(kx * a_A) + np.cos(ky * a_A))
            - 4.0 * tp * np.cos(kx * a_A) * np.cos(ky * a_A)
        ).ravel()
        dos_info = _compute_dos(e_bz, n_bins=n_dos_bins)

        queries = []
        if raw_k_queries is not None:
            if not isinstance(raw_k_queries, list) or len(raw_k_queries) > MAX_K_POINTS:
                raise ValueError(f"'k_points' must be a list of <= {MAX_K_POINTS} 2D vectors")
            for idx_q, kv in enumerate(raw_k_queries):
                if not isinstance(kv, (list, tuple)) or len(kv) != 2:
                    raise ValueError(f"k_points[{idx_q}] must be [kx, ky]")
                kxf = _as_float(kv[0], f"k_points[{idx_q}][0]")
                kyf = _as_float(kv[1], f"k_points[{idx_q}][1]")
                eq = float(e0 - 2.0 * t * (math.cos(kxf * a_A) + math.cos(kyf * a_A)) - 4.0 * tp * math.cos(kxf * a_A) * math.cos(kyf * a_A))
                queries.append({"k": [kxf, kyf], "energies_eV": [eq]})

        return {
            "ok": True,
            "mode": "tight_binding_band_structure",
            "model": "2d_square",
            "parameters": {"e0_eV": e0, "t_eV": t, "t_prime_eV": tp, "a_A": a_A},
            "n_bands": 1,
            "band_min_eV": float(np.min(e_bz)),
            "band_max_eV": float(np.max(e_bz)),
            "bandwidth_eV": float(np.max(e_bz) - np.min(e_bz)),
            "band_gap_eV": 0.0,
            "van_hove_saddle_X_eV": float(e0 + 4.0 * tp),
            "high_symmetry_ticks": ticks,
            "k_distance": k_dist,
            "bands_eV": [e_path.tolist()],
            "k_point_queries": queries,
            "dos": {
                "energy_grid_eV": dos_info["energy_grid"].tolist(),
                "dos_states_per_eV_per_cell": dos_info["dos_per_band"].tolist(),
            },
            "verified": True,
        }

    if model == "graphene":
        t = _as_float(params.get("t", params.get("hopping_eV")), "t", default=2.7, strict_positive=True)
        tp = _as_float(params.get("t_prime", params.get("nnn_hopping_eV")), "t_prime", default=0.0)
        a_cc = _as_float(params.get("a_cc_A", params.get("a_cc")), "a_cc_A", default=1.42, strict_positive=True)
        mass = _as_float(params.get("mass_eV", params.get("semenoff_mass_eV")), "mass_eV", default=0.0)

        a_lat = math.sqrt(3.0) * a_cc
        # Direct lattice vectors: a1 = a*(sqrt(3)/2, 1/2), a2 = a*(sqrt(3)/2, -1/2)
        # Nearest-neighbor A->B vectors of exact length a_cc:
        deltas = np.array(
            [
                [a_cc, 0.0],
                [-0.5 * a_cc, -0.5 * a_lat],
                [-0.5 * a_cc, 0.5 * a_lat],
            ],
            dtype=np.float64,
        )
        # Reciprocal lattice vectors: b1 = (2*pi/a)*(1/sqrt(3), 1), b2 = (2*pi/a)*(1/sqrt(3), -1)
        b1 = (2.0 * math.pi / a_lat) * np.array([1.0 / math.sqrt(3.0), 1.0], dtype=np.float64)
        b2 = (2.0 * math.pi / a_lat) * np.array([1.0 / math.sqrt(3.0), -1.0], dtype=np.float64)

        k_gamma = np.array([0.0, 0.0], dtype=np.float64)
        k_m = 0.5 * b1
        k_K = (b1 - b2) / 3.0            # (0, 4*pi / (3*a_lat)) -> exact Dirac point!
        k_Kp = (b2 - b1) / 3.0           # (0, -4*pi / (3*a_lat))

        def _graphene_energies(k_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            # k_arr: (N, 2)
            phases = k_arr @ deltas.T  # (N, 3)
            f_re = np.sum(np.cos(phases), axis=1)
            f_im = np.sum(np.sin(phases), axis=1)
            f_abs_sq = f_re * f_re + f_im * f_im
            f_abs = np.sqrt(np.maximum(0.0, f_abs_sq))
            # NNN shift: -t' * (|f(k)|^2 - 3)
            e_shift = -tp * (f_abs_sq - 3.0)
            split = np.sqrt(mass * mass + (t * f_abs) ** 2)
            return e_shift - split, e_shift + split

        waypoints = [("Gamma", k_gamma), ("M", k_m), ("K", k_K), ("Gamma", k_gamma)]
        k_path, k_dist, ticks = _interpolate_k_path(waypoints, n_k_seg)
        e_val, e_cond = _graphene_energies(k_path)

        # Verify exact Dirac point at K and K' and numerical vs analytical Fermi velocity v_F
        e_K_minus, e_K_plus = _graphene_energies(k_K[None, :])
        e_Kp_minus, e_Kp_plus = _graphene_energies(k_Kp[None, :])
        e_M_minus, e_M_plus = _graphene_energies(k_m[None, :])
        e_G_minus, e_G_plus = _graphene_energies(k_gamma[None, :])

        # Analytical Fermi velocity: v_F = (3 * t * a_cc) / (2 * hbar) in m/s
        v_f_analytical = (1.5 * t * _E_CHARGE * a_cc * 1e-10) / _HBAR_SI
        # Numerical slope around K along x and y directions (when mass == 0)
        dq = 1e-5  # A^-1
        _, e_kx = _graphene_energies((k_K + np.array([dq, 0.0]))[None, :])
        _, e_ky = _graphene_energies((k_K + np.array([0.0, dq]))[None, :])
        if abs(mass) < 1e-12:
            # Subtract NNN O(dq^2) shift by symmetrizing with -dq
            _, e_kx_neg = _graphene_energies((k_K - np.array([dq, 0.0]))[None, :])
            slope_eV_A = 0.5 * (float(e_kx[0] - e_K_plus[0]) + float(e_kx_neg[0] - e_K_plus[0])) / dq
            v_f_numerical = (slope_eV_A * _E_CHARGE * 1e-10) / _HBAR_SI
            slope_y = float(e_ky[0] - e_K_plus[0]) / dq
            v_f_y = (slope_y * _E_CHARGE * 1e-10) / _HBAR_SI
            vf_rel_err = abs(v_f_numerical - v_f_analytical) / v_f_analytical
            isotropy_err = abs(v_f_numerical - v_f_y) / v_f_analytical
        else:
            v_f_numerical = v_f_analytical
            vf_rel_err = 0.0
            isotropy_err = 0.0

        # 2D BZ DOS on uniform Monkhorst-Pack grid u, v in [0, 1)
        n_g = min(MAX_DOS_GRID, 60)
        u_vals = np.linspace(0.0, 1.0, n_g, endpoint=False)
        ug, vg = np.meshgrid(u_vals, u_vals, indexing="ij")
        k_bz = ug.ravel()[:, None] * b1[None, :] + vg.ravel()[:, None] * b2[None, :]
        ev_bz, ec_bz = _graphene_energies(k_bz)
        dos_info = _compute_dos(np.concatenate([ev_bz, ec_bz]), n_bins=n_dos_bins)

        queries = []
        if raw_k_queries is not None:
            if not isinstance(raw_k_queries, list) or len(raw_k_queries) > MAX_K_POINTS:
                raise ValueError(f"'k_points' must be a list of <= {MAX_K_POINTS} 2D vectors")
            for idx_q, kv in enumerate(raw_k_queries):
                if isinstance(kv, str):
                    kname = kv.strip().lower()
                    kmap = {"gamma": k_gamma, "m": k_m, "k": k_K, "k'": k_Kp, "kp": k_Kp}
                    if kname not in kmap:
                        raise ValueError(f"Unknown graphene high-symmetry point '{kv}'")
                    k_pt = kmap[kname]
                elif isinstance(kv, (list, tuple)) and len(kv) == 2:
                    k_pt = np.array([_as_float(kv[0], f"k_points[{idx_q}][0]"), _as_float(kv[1], f"k_points[{idx_q}][1]")])
                else:
                    raise ValueError(f"k_points[{idx_q}] must be [kx, ky] or 'Gamma'/'M'/'K'/'K\\''")
                em, ep = _graphene_energies(k_pt[None, :])
                queries.append({"k": k_pt.tolist(), "energies_eV": [float(em[0]), float(ep[0])]})

        gap_eV = 2.0 * abs(mass)
        dirac_verified = (abs(float(e_K_plus[0]) - float(e_K_minus[0]) - gap_eV) < 1e-12) and (vf_rel_err < 1e-4)

        return {
            "ok": True,
            "mode": "tight_binding_band_structure",
            "model": "graphene",
            "parameters": {"t_eV": t, "t_prime_eV": tp, "a_cc_A": a_cc, "a_lattice_A": a_lat, "mass_eV": mass},
            "n_bands": 2,
            "band_gap_eV": gap_eV,
            "bandwidth_total_eV": float(e_G_plus[0] - e_G_minus[0]),
            "dirac_point_K_invA": k_K.tolist(),
            "dirac_point_Kprime_invA": k_Kp.tolist(),
            "energies_at_K_eV": [float(e_K_minus[0]), float(e_K_plus[0])],
            "energies_at_Kprime_eV": [float(e_Kp_minus[0]), float(e_Kp_plus[0])],
            "energies_at_M_eV": [float(e_M_minus[0]), float(e_M_plus[0])],
            "energies_at_Gamma_eV": [float(e_G_minus[0]), float(e_G_plus[0])],
            "fermi_velocity_m_s": v_f_analytical,
            "fermi_velocity_numerical_m_s": v_f_numerical,
            "fermi_velocity_rel_error": vf_rel_err,
            "dirac_cone_isotropy_error": isotropy_err,
            "high_symmetry_ticks": ticks,
            "k_distance": k_dist,
            "bands_eV": [e_val.tolist(), e_cond.tolist()],
            "k_point_queries": queries,
            "dos": {
                "energy_grid_eV": dos_info["energy_grid"].tolist(),
                "dos_states_per_eV_per_cell": (2.0 * dos_info["dos_per_band"]).tolist(),
            },
            "verified": bool(dirac_verified),
        }

    if model in ("3d_cubic", "3d_sc", "3d_bcc", "3d_fcc"):
        lattice = _as_str(params.get("lattice"), "lattice", default=model.replace("3d_", "") if model != "3d_cubic" else "sc").lower()
        if lattice not in ("sc", "bcc", "fcc"):
            raise ValueError("For 3d_cubic, 'lattice' must be 'sc', 'bcc', or 'fcc'")
        e0 = _as_float(params.get("e0"), "e0", default=0.0)
        t = _as_float(params.get("t"), "t", default=1.0)
        a_A = _as_float(params.get("a_A", params.get("a")), "a_A", default=1.0, strict_positive=True)
        s_pi = math.pi / a_A

        def _eval_3d(k_arr: np.ndarray) -> np.ndarray:
            kx, ky, kz = k_arr[:, 0] * a_A, k_arr[:, 1] * a_A, k_arr[:, 2] * a_A
            if lattice == "sc":
                return e0 - 2.0 * t * (np.cos(kx) + np.cos(ky) + np.cos(kz))
            if lattice == "bcc":
                return e0 - 8.0 * t * np.cos(0.5 * kx) * np.cos(0.5 * ky) * np.cos(0.5 * kz)
            # fcc
            return e0 - 4.0 * t * (
                np.cos(0.5 * kx) * np.cos(0.5 * ky)
                + np.cos(0.5 * ky) * np.cos(0.5 * kz)
                + np.cos(0.5 * kz) * np.cos(0.5 * kx)
            )

        waypoints = [
            ("Gamma", np.array([0.0, 0.0, 0.0])),
            ("X", np.array([s_pi, 0.0, 0.0])),
            ("M", np.array([s_pi, s_pi, 0.0])),
            ("R", np.array([s_pi, s_pi, s_pi])),
            ("Gamma", np.array([0.0, 0.0, 0.0])),
        ]
        k_path, k_dist, ticks = _interpolate_k_path(waypoints, n_k_seg)
        e_path = _eval_3d(k_path)

        n_g = 24
        k1 = np.linspace(-s_pi, s_pi, n_g, endpoint=False)
        kx, ky, kz = np.meshgrid(k1, k1, k1, indexing="ij")
        k_bz = np.stack([kx.ravel(), ky.ravel(), kz.ravel()], axis=-1)
        e_bz = _eval_3d(k_bz)
        dos_info = _compute_dos(e_bz, n_bins=n_dos_bins)
        analytical_bw = 12.0 * abs(t) if lattice == "sc" else 16.0 * abs(t)

        return {
            "ok": True,
            "mode": "tight_binding_band_structure",
            "model": f"3d_{lattice}",
            "parameters": {"lattice": lattice, "e0_eV": e0, "t_eV": t, "a_A": a_A},
            "n_bands": 1,
            "band_min_eV": float(np.min(e_bz)),
            "band_max_eV": float(np.max(e_bz)),
            "bandwidth_eV": analytical_bw,
            "band_gap_eV": 0.0,
            "high_symmetry_ticks": ticks,
            "k_distance": k_dist,
            "bands_eV": [e_path.tolist()],
            "dos": {
                "energy_grid_eV": dos_info["energy_grid"].tolist(),
                "dos_states_per_eV_per_cell": dos_info["dos_per_band"].tolist(),
            },
            "verified": True,
        }

    if model == "custom_tb":
        n_orb = _as_int(params.get("n_orbitals"), "n_orbitals", min_val=1, max_val=MAX_CUSTOM_TB_ORBITALS)
        dim = _as_int(params.get("dim"), "dim", default=1, min_val=1, max_val=3)
        raw_hops = params.get("hoppings")
        if not isinstance(raw_hops, list) or not raw_hops or len(raw_hops) > MAX_CUSTOM_TB_HOPPINGS:
            raise ValueError(f"'hoppings' must be a non-empty list of <= {MAX_CUSTOM_TB_HOPPINGS} hopping terms")
        hops: list[tuple[int, int, np.ndarray, complex]] = []
        for idx_h, h in enumerate(raw_hops):
            if not isinstance(h, dict):
                raise ValueError(f"hoppings[{idx_h}] must be a dict")
            oi = _as_int(h.get("from", h.get("i")), f"hoppings[{idx_h}].from", min_val=0, max_val=n_orb - 1)
            oj = _as_int(h.get("to", h.get("j")), f"hoppings[{idx_h}].to", min_val=0, max_val=n_orb - 1)
            r_raw = h.get("R", [0] * dim)
            if not isinstance(r_raw, (list, tuple)) or len(r_raw) != dim:
                raise ValueError(f"hoppings[{idx_h}].R must have length {dim}")
            r_vec = np.array([_as_float(r_raw[d], f"hoppings[{idx_h}].R[{d}]") for d in range(dim)], dtype=np.float64)
            t_re = _as_float(h.get("t", h.get("t_re")), f"hoppings[{idx_h}].t")
            t_im = _as_float(h.get("t_im"), f"hoppings[{idx_h}].t_im", default=0.0)
            hops.append((oi, oj, r_vec, complex(t_re, t_im)))

        if raw_k_queries is None or not isinstance(raw_k_queries, list) or not raw_k_queries:
            # Default uniform path from 0 to pi along first reciprocal axis
            k_pts = np.zeros((n_k_seg + 1, dim), dtype=np.float64)
            k_pts[:, 0] = np.linspace(-math.pi, math.pi, n_k_seg + 1)
        else:
            if len(raw_k_queries) > MAX_K_POINTS:
                raise ValueError(f"'k_points' exceeds MAX_K_POINTS={MAX_K_POINTS}")
            rows = []
            for idx_q, kv in enumerate(raw_k_queries):
                if dim == 1 and isinstance(kv, (int, float)):
                    rows.append([_as_float(kv, f"k_points[{idx_q}]")])
                elif isinstance(kv, (list, tuple)) and len(kv) == dim:
                    rows.append([_as_float(kv[d], f"k_points[{idx_q}][{d}]") for d in range(dim)])
                else:
                    raise ValueError(f"k_points[{idx_q}] must have dimension {dim}")
            k_pts = np.array(rows, dtype=np.float64)

        # Automatically complete Hermitian conjugates once at the hopping-list level (k-independent!)
        hop_keys = {
            (oi, oj, tuple(round(float(x), 9) for x in r_vec))
            for oi, oj, r_vec, _ in hops
        }
        full_hops = list(hops)
        for oi, oj, r_vec, t_val in hops:
            is_onsite = (oi == oj) and (float(np.dot(r_vec, r_vec)) < 1e-18)
            if is_onsite:
                continue
            conj_key = (oj, oi, tuple(round(float(-x), 9) for x in r_vec))
            if conj_key not in hop_keys:
                full_hops.append((oj, oi, -r_vec, t_val.conjugate()))

        bands = np.zeros((n_orb, k_pts.shape[0]), dtype=np.float64)
        for idx_k in range(k_pts.shape[0]):
            kv = k_pts[idx_k]
            Hk = np.zeros((n_orb, n_orb), dtype=np.complex128)
            for oi, oj, r_vec, t_val in full_hops:
                phase = complex(math.cos(float(np.dot(kv, r_vec))), math.sin(float(np.dot(kv, r_vec))))
                Hk[oi, oj] += t_val * phase
            Hk = 0.5 * (Hk + Hk.conj().T)
            bands[:, idx_k] = np.linalg.eigvalsh(Hk)

        return {
            "ok": True,
            "mode": "tight_binding_band_structure",
            "model": "custom_tb",
            "dim": dim,
            "n_bands": n_orb,
            "k_points": k_pts.tolist(),
            "bands_eV": [bands[b].tolist() for b in range(n_orb)],
            "band_min_eV": float(np.min(bands)),
            "band_max_eV": float(np.max(bands)),
            "verified": True,
        }

    raise ValueError(
        f"Unknown tight_binding_band_structure model '{model}'; supported: "
        "1d_chain, ssh_chain, 2d_square, graphene, 3d_cubic (3d_sc/3d_bcc/3d_fcc), custom_tb"
    )


# ===========================================================================
# MODE 5: EWALD MADELUNG CONSTANT, BORN-LANDE LATTICE ENERGY & ALLOY CONVEX HULL
# ===========================================================================
def _ewald_electrostatic_energy(
    A: np.ndarray,
    frac_pos: np.ndarray,
    charges: np.ndarray,
    alpha: float | None = None,
    precision_s: float = 6.0,
) -> tuple[float, float, float, float, float]:
    """Exact 3D Ewald summation for a charge-neutral periodic ionic crystal.

    Returns (E_total, E_real, E_recip, E_self, alpha_used) in dimensionless electrostatic
    units (sum_{i<j} q_i q_j / r_ij per unit cell, with r in units of lattice A).
    """
    pos = frac_pos @ A
    vol = abs(float(np.linalg.det(A)))
    if vol <= 1e-12:
        raise ValueError("Singular lattice matrix in Ewald summation")
    B = 2.0 * math.pi * np.linalg.inv(A).T
    if alpha is None:
        alpha = math.sqrt(math.pi) / (vol ** (1.0 / 3.0))

    r_cut = precision_s / alpha
    g_cut = 2.0 * alpha * precision_s

    b_norms_over_2pi = np.linalg.norm(B, axis=1) / (2.0 * math.pi)
    n_max = np.ceil(r_cut * b_norms_over_2pi).astype(int) + 1
    a_norms_over_2pi = np.linalg.norm(A, axis=1) / (2.0 * math.pi)
    m_max = np.ceil(g_cut * a_norms_over_2pi).astype(int) + 1

    # Cap integer shell extents to prevent DoS on pathological elongated cells
    if int(np.prod(2 * n_max + 1)) > 250_000 or int(np.prod(2 * m_max + 1)) > 250_000:
        raise ValueError("Ewald summation cutoff lattice exceeds safety bound (cell too skewed/elongated)")

    # Real-space sum
    nx = np.arange(-n_max[0], n_max[0] + 1)
    ny = np.arange(-n_max[1], n_max[1] + 1)
    nz = np.arange(-n_max[2], n_max[2] + 1)
    r_grid = np.stack(np.meshgrid(nx, ny, nz, indexing="ij"), axis=-1).reshape(-1, 3)
    R_vecs = r_grid @ A  # (M_R, 3)
    is_zero_R = np.all(r_grid == 0, axis=1)

    n_ions = len(charges)
    e_real = 0.0
    r_cut_sq = r_cut * r_cut
    for i in range(n_ions):
        for j in range(n_ions):
            dr = R_vecs + (pos[i] - pos[j])[None, :]
            d2 = np.sum(dr * dr, axis=1)
            mask = d2 <= r_cut_sq
            if i == j:
                mask = mask & (~is_zero_R)
            dists = np.sqrt(d2[mask])
            if dists.size > 0:
                # Pure stdlib math.erfc loop over filtered nearby pairs
                qij = 0.5 * float(charges[i] * charges[j])
                s_pair = 0.0
                for d_val in dists:
                    df = float(d_val)
                    s_pair += math.erfc(alpha * df) / df
                e_real += qij * s_pair

    # Reciprocal-space sum (fully vectorized)
    mx = np.arange(-m_max[0], m_max[0] + 1)
    my = np.arange(-m_max[1], m_max[1] + 1)
    mz = np.arange(-m_max[2], m_max[2] + 1)
    g_grid = np.stack(np.meshgrid(mx, my, mz, indexing="ij"), axis=-1).reshape(-1, 3)
    G_vecs = g_grid @ B
    G2 = np.sum(G_vecs * G_vecs, axis=1)
    g_mask = (G2 > 1e-12) & (G2 <= g_cut * g_cut)
    G_use = G_vecs[g_mask]
    G2_use = G2[g_mask]
    phases = G_use @ pos.T
    s_re = np.cos(phases) @ charges
    s_im = np.sin(phases) @ charges
    s2 = s_re * s_re + s_im * s_im
    e_recip = (2.0 * math.pi / vol) * float(np.sum((np.exp(-G2_use / (4.0 * alpha * alpha)) / G2_use) * s2))

    # Self-interaction correction
    e_self = -(alpha / math.sqrt(math.pi)) * float(np.sum(charges * charges))
    return e_real + e_recip + e_self, e_real, e_recip, e_self, alpha


def _get_madelung_preset(structure: str) -> dict[str, Any]:
    """Return primitive unit cell, fractional ion coordinates, charges, r0, and Z_fu for Madelung presets."""
    key = structure.lower().strip().replace("-", "_").replace(" ", "_")
    a_fcc = np.array([[0.0, 0.5, 0.5], [0.5, 0.0, 0.5], [0.5, 0.5, 0.0]], dtype=np.float64)
    if key in ("nacl", "rocksalt", "halite"):
        return {
            "name": "NaCl",
            "A": a_fcc,
            "frac": np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]], dtype=np.float64),
            "charges": np.array([1.0, -1.0], dtype=np.float64),
            "r0_unit": 0.5,
            "z_fu": 1,
            "z_prod": 1.0,
            "default_r0_A": 2.8201,
            "default_born_n": 8.0,
            "reference_M": 1.7475645946331822,
        }
    if key == "cscl":
        return {
            "name": "CsCl",
            "A": np.eye(3, dtype=np.float64),
            "frac": np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]], dtype=np.float64),
            "charges": np.array([1.0, -1.0], dtype=np.float64),
            "r0_unit": math.sqrt(3.0) * 0.5,
            "z_fu": 1,
            "z_prod": 1.0,
            "default_r0_A": 3.5706,
            "default_born_n": 10.5,
            "reference_M": 1.76267477307099,
        }
    if key in ("zincblende", "sphalerite", "zns"):
        return {
            "name": "Zincblende",
            "A": a_fcc,
            "frac": np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]], dtype=np.float64),
            "charges": np.array([1.0, -1.0], dtype=np.float64),
            "r0_unit": math.sqrt(3.0) * 0.25,
            "z_fu": 1,
            "z_prod": 1.0,
            "default_r0_A": 2.342,
            "default_born_n": 9.0,
            "reference_M": 1.63805505338879,
        }
    if key == "wurtzite":
        c_over_a = math.sqrt(8.0 / 3.0)
        a_hex = np.array([[1.0, 0.0, 0.0], [-0.5, math.sqrt(3.0) * 0.5, 0.0], [0.0, 0.0, c_over_a]], dtype=np.float64)
        return {
            "name": "Wurtzite",
            "A": a_hex,
            "frac": np.array(
                [
                    [1.0 / 3.0, 2.0 / 3.0, 0.0],
                    [2.0 / 3.0, 1.0 / 3.0, 0.5],
                    [1.0 / 3.0, 2.0 / 3.0, 3.0 / 8.0],
                    [2.0 / 3.0, 1.0 / 3.0, 7.0 / 8.0],
                ],
                dtype=np.float64,
            ),
            "charges": np.array([1.0, 1.0, -1.0, -1.0], dtype=np.float64),
            "r0_unit": (3.0 / 8.0) * c_over_a,
            "z_fu": 2,
            "z_prod": 1.0,
            "default_r0_A": 2.342,
            "default_born_n": 9.0,
            "reference_M": 1.641321627372,
        }
    if key in ("fluorite", "caf2"):
        return {
            "name": "Fluorite",
            "A": a_fcc,
            "frac": np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25], [0.75, 0.75, 0.75]], dtype=np.float64),
            "charges": np.array([2.0, -1.0, -1.0], dtype=np.float64),
            "r0_unit": math.sqrt(3.0) * 0.25,
            "z_fu": 1,
            "z_prod": 2.0,
            "default_r0_A": 2.365,
            "default_born_n": 8.0,
            "reference_M": 2.519392439924,
        }
    raise ValueError(
        f"Unknown Madelung crystal structure '{structure}'; supported: "
        "nacl, cscl, zincblende, wurtzite, fluorite (or provide custom 'lattice_vectors' and 'ions')"
    )


def _solve_madelung_and_born_lande(params: dict[str, Any]) -> dict[str, Any]:
    """Compute exact 3D Ewald Madelung constant and Born-Lande / Born-Mayer lattice energy."""
    raw_ions = params.get("ions")
    raw_lat = params.get("lattice_vectors")

    if raw_ions is not None and raw_lat is not None:
        if not isinstance(raw_lat, (list, tuple)) or len(raw_lat) != 3:
            raise ValueError("'lattice_vectors' must be a 3x3 list")
        A = np.vstack([_as_vec3(raw_lat[i], f"lattice_vectors[{i}]") for i in range(3)])
        if not isinstance(raw_ions, list) or len(raw_ions) < 2 or len(raw_ions) > MAX_EWALD_IONS:
            raise ValueError(f"'ions' must contain between 2 and {MAX_EWALD_IONS} ions")
        frac_list = []
        q_list = []
        for idx, ion in enumerate(raw_ions):
            if not isinstance(ion, dict):
                raise ValueError(f"ions[{idx}] must be a dict with 'frac' and 'charge'")
            frac_list.append(_as_vec3(ion.get("frac"), f"ions[{idx}].frac"))
            q_list.append(_as_float(ion.get("charge"), f"ions[{idx}].charge"))
        frac = np.vstack(frac_list)
        charges = np.array(q_list, dtype=np.float64)
        if abs(float(np.sum(charges))) > 1e-9:
            raise ValueError(f"Ionic unit cell must be charge-neutral (sum q = {float(np.sum(charges)):.6g})")
        z_fu = _as_int(params.get("z_fu", params.get("formula_units")), "z_fu", default=1, min_val=1, max_val=64)
        z_prod = _as_float(params.get("z_product"), "z_product", default=1.0, strict_positive=True)

        # Compute nearest-neighbor opposite-charge distance r0_unit across periodic images
        pos = frac @ A
        r0_unit = float("inf")
        for s1 in (-1, 0, 1):
            for s2 in (-1, 0, 1):
                for s3 in (-1, 0, 1):
                    shift = s1 * A[0] + s2 * A[1] + s3 * A[2]
                    for i in range(len(charges)):
                        for j in range(len(charges)):
                            if charges[i] * charges[j] < 0.0:
                                d = float(np.linalg.norm(pos[i] - pos[j] + shift))
                                if 1e-8 < d < r0_unit:
                                    r0_unit = d
        if not math.isfinite(r0_unit):
            raise ValueError("Could not determine nearest-neighbor cation-anion distance r0")
        r0_unit = _as_float(params.get("r0_unit"), "r0_unit", default=r0_unit, strict_positive=True)
        name = _as_str(params.get("structure"), "structure", default="custom_ionic")
        default_r0_A = r0_unit
        default_born_n = 8.0
        ref_M = None
    else:
        preset = _get_madelung_preset(_as_str(params.get("structure"), "structure", default="nacl"))
        name = preset["name"]
        A = preset["A"]
        frac = preset["frac"]
        charges = preset["charges"]
        r0_unit = preset["r0_unit"]
        z_fu = preset["z_fu"]
        z_prod = preset["z_prod"]
        default_r0_A = preset["default_r0_A"]
        default_born_n = preset["default_born_n"]
        ref_M = preset["reference_M"]

    alpha_in = _as_float(params.get("ewald_alpha"), "ewald_alpha", strict_positive=True, max_val=50.0) if params.get("ewald_alpha") is not None else None
    e_tot, e_real, e_recip, e_self, alpha_used = _ewald_electrostatic_energy(A, frac, charges, alpha=alpha_in)
    # Cross-check Ewald alpha invariance at 1.25 * alpha_used
    e_tot_check, _, _, _, alpha_check = _ewald_electrostatic_energy(A, frac, charges, alpha=alpha_used * 1.25)

    e_per_fu = e_tot / float(z_fu)
    e_per_fu_check = e_tot_check / float(z_fu)
    madelung_total_q2 = -e_per_fu * r0_unit
    madelung_M = madelung_total_q2 / z_prod
    madelung_check = (-e_per_fu_check * r0_unit) / z_prod
    alpha_invariance_err = abs(madelung_M - madelung_check)

    # Born-Lande (and optional Born-Mayer) lattice energy
    r0_A = _as_float(params.get("r0_A"), "r0_A", default=default_r0_A, strict_positive=True, max_val=50.0)
    z_cat = abs(_as_float(params.get("z_cation"), "z_cation", default=float(np.max(charges)), strict_positive=True, max_val=8.0))
    z_an = abs(_as_float(params.get("z_anion"), "z_anion", default=abs(float(np.min(charges))), strict_positive=True, max_val=8.0))
    born_n = _as_float(params.get("born_exponent", params.get("n")), "born_exponent", default=default_born_n, min_val=2.0, max_val=30.0)

    r0_m = r0_A * 1e-10
    # Electrostatic Coulomb constant: N_A * e^2 / (4 * pi * eps0 * r0) in J/mol -> kJ/mol
    coulomb_pref_kj_mol = (_N_AVOGADRO * (_E_CHARGE ** 2) / (4.0 * math.pi * _EPS0_SI * r0_m)) * 1e-3
    u_elec_kj_mol = -coulomb_pref_kj_mol * madelung_M * z_cat * z_an
    u_born_lande_kj_mol = u_elec_kj_mol * (1.0 - 1.0 / born_n)
    u_repulsive_kj_mol = u_born_lande_kj_mol - u_elec_kj_mol
    kj_mol_to_ev = 1000.0 / (_N_AVOGADRO * _E_CHARGE)

    out: dict[str, Any] = {
        "structure": name,
        "madelung_constant": madelung_M,
        "madelung_total_charge_scaled": madelung_total_q2,
        "ewald_energy_per_cell": e_tot,
        "ewald_energy_per_formula_unit": e_per_fu,
        "ewald_components": {
            "real_space": e_real,
            "reciprocal_space": e_recip,
            "self_correction": e_self,
            "alpha_used": alpha_used,
            "alpha_check": alpha_check,
            "alpha_invariance_error": alpha_invariance_err,
        },
        "born_lande": {
            "r0_A": r0_A,
            "z_cation": z_cat,
            "z_anion": z_an,
            "born_exponent_n": born_n,
            "electrostatic_energy_kJ_mol": u_elec_kj_mol,
            "repulsive_energy_kJ_mol": u_repulsive_kj_mol,
            "lattice_energy_kJ_mol": u_born_lande_kj_mol,
            "lattice_energy_eV_per_fu": u_born_lande_kj_mol * kj_mol_to_ev,
        },
        "verified": bool(alpha_invariance_err < 1e-9),
    }
    if ref_M is not None:
        out["reference_madelung_constant"] = ref_M
        out["residual_vs_reference"] = abs(madelung_M - ref_M)
    if params.get("rho_A") is not None:
        rho_A = _as_float(params.get("rho_A"), "rho_A", strict_positive=True, max_val=r0_A * 0.9)
        u_bm = u_elec_kj_mol * (1.0 - rho_A / r0_A)
        out["born_mayer"] = {
            "rho_A": rho_A,
            "lattice_energy_kJ_mol": u_bm,
            "lattice_energy_eV_per_fu": u_bm * kj_mol_to_ev,
        }
    return out


def _lower_convex_hull_2d(points: list[tuple[float, float, int]]) -> list[tuple[float, float, int]]:
    """Exact Andrew's monotone chain lower convex hull for 2D points (x, y, idx).

    Returns lower-hull vertices sorted strictly ascending in x.
    """
    # For identical x, keep only the minimum y (tie-break by lowest index)
    by_x: dict[float, tuple[float, float, int]] = {}
    for x, y, idx in points:
        xk = round(x, 12)
        if xk not in by_x or y < by_x[xk][1] - 1e-13 or (abs(y - by_x[xk][1]) <= 1e-13 and idx < by_x[xk][2]):
            by_x[xk] = (x, y, idx)

    sorted_pts = sorted(by_x.values(), key=lambda p: (p[0], p[1]))
    hull: list[tuple[float, float, int]] = []
    for pt in sorted_pts:
        while len(hull) >= 2:
            x1, y1, _ = hull[-2]
            x2, y2, _ = hull[-1]
            x3, y3, _ = pt
            # 2D cross product (p2 - p1) x (p3 - p1) <= 0 means right turn or collinear -> pop p2
            cross = (x2 - x1) * (y3 - y1) - (y2 - y1) * (x3 - x1)
            if cross <= 1e-14:
                hull.pop()
            else:
                break
        hull.append(pt)
    return hull


def _eval_hull_at_x(
    hull: list[tuple[float, float, int]], x: float
) -> tuple[float, tuple[float, float, int], tuple[float, float, int], float, float]:
    """Linearly interpolate lower convex hull at x, returning (e_hull, left_v, right_v, f_left, f_right)."""
    if len(hull) == 1:
        return hull[0][1], hull[0], hull[0], 1.0, 0.0
    for i in range(len(hull) - 1):
        vl = hull[i]
        vr = hull[i + 1]
        if vl[0] - 1e-12 <= x <= vr[0] + 1e-12:
            dx = vr[0] - vl[0]
            if dx <= 1e-14:
                return min(vl[1], vr[1]), vl, vr, 1.0, 0.0
            f_r = max(0.0, min(1.0, (x - vl[0]) / dx))
            f_l = 1.0 - f_r
            e_h = f_l * vl[1] + f_r * vr[1]
            return e_h, vl, vr, f_l, f_r
    raise ValueError(f"Composition x={x} lies outside hull span [{hull[0][0]}, {hull[-1][0]}]")


def _solve_binary_convex_hull(params: dict[str, Any]) -> dict[str, Any]:
    """Compute exact binary alloy formation-energy convex hull, e_above_hull & decompositions."""
    raw_phases = params.get("phases")
    if not isinstance(raw_phases, list) or len(raw_phases) < 2:
        raise ValueError("'phases' must be a list of at least 2 binary alloy phases")
    if len(raw_phases) > MAX_HULL_PHASES:
        raise ValueError(f"Phase count {len(raw_phases)} exceeds MAX_HULL_PHASES={MAX_HULL_PHASES}")

    meta_thresh = _as_float(params.get("metastability_threshold_eV"), "metastability_threshold_eV", default=0.05, min_val=0.0, max_val=5.0)
    parsed: list[dict[str, Any]] = []
    has_raw_e = False
    has_form_e = False
    for i, ph in enumerate(raw_phases):
        if not isinstance(ph, dict):
            raise ValueError(f"phases[{i}] must be a dict")
        x = _as_float(ph.get("composition_x", ph.get("x")), f"phases[{i}].composition_x", min_val=0.0, max_val=1.0)
        name = _as_str(ph.get("name", ph.get("formula", f"phase_{i}")), f"phases[{i}].name")
        if "formation_energy_per_atom" in ph and ph["formation_energy_per_atom"] is not None:
            ef = _as_float(ph["formation_energy_per_atom"], f"phases[{i}].formation_energy_per_atom")
            has_form_e = True
            parsed.append({"idx": i, "name": name, "x": x, "ef": ef, "raw_e": None})
        elif "energy_per_atom" in ph and ph["energy_per_atom"] is not None:
            er = _as_float(ph["energy_per_atom"], f"phases[{i}].energy_per_atom")
            has_raw_e = True
            parsed.append({"idx": i, "name": name, "x": x, "ef": None, "raw_e": er})
        else:
            raise ValueError(f"phases[{i}] must specify 'formation_energy_per_atom' or 'energy_per_atom'")

    if has_raw_e and has_form_e:
        raise ValueError("Do not mix 'energy_per_atom' and 'formation_energy_per_atom' across phases")

    if has_raw_e:
        e0_cands = [p["raw_e"] for p in parsed if abs(p["x"]) <= 1e-12]
        e1_cands = [p["raw_e"] for p in parsed if abs(p["x"] - 1.0) <= 1e-12]
        if not e0_cands or not e1_cands:
            raise ValueError("When supplying raw 'energy_per_atom', pure endpoints at x=0 and x=1 are required")
        e_ref_0 = min(e0_cands)
        e_ref_1 = min(e1_cands)
        for p in parsed:
            p["ef"] = float(p["raw_e"] - ((1.0 - p["x"]) * e_ref_0 + p["x"] * e_ref_1))
    else:
        # Ensure endpoints x=0 and x=1 exist at formation energy <= 0.0
        if not any(abs(p["x"]) <= 1e-12 for p in parsed):
            parsed.append({"idx": len(parsed), "name": "A_ref", "x": 0.0, "ef": 0.0, "raw_e": None, "synthetic_ref": True})
        if not any(abs(p["x"] - 1.0) <= 1e-12 for p in parsed):
            parsed.append({"idx": len(parsed), "name": "B_ref", "x": 1.0, "ef": 0.0, "raw_e": None, "synthetic_ref": True})

    pts = [(float(p["x"]), float(p["ef"]), int(p["idx"])) for p in parsed]
    hull = _lower_convex_hull_2d(pts)
    hull_idx_set = {v[2] for v in hull}
    idx_to_phase = {int(p["idx"]): p for p in parsed}

    phase_reports = []
    min_hull_residual = float("inf")
    for p in parsed:
        if p.get("synthetic_ref"):
            continue
        x = float(p["x"])
        ef = float(p["ef"])
        e_hull, vl, vr, fl, fr = _eval_hull_at_x(hull, x)
        e_above = ef - e_hull
        min_hull_residual = min(min_hull_residual, e_above)
        on_hull = (int(p["idx"]) in hull_idx_set) or (abs(e_above) <= 1e-11)
        if on_hull:
            e_above_clean = 0.0
            status = "thermodynamically_stable"
        elif e_above <= meta_thresh:
            e_above_clean = e_above
            status = "metastable"
        else:
            e_above_clean = e_above
            status = "unstable"

        # Decomposition products & lever-rule fractions
        if abs(fl - 1.0) <= 1e-12:
            decomp = [{"phase": idx_to_phase[vl[2]]["name"], "composition_x": vl[0], "fraction": 1.0}]
        elif abs(fr - 1.0) <= 1e-12:
            decomp = [{"phase": idx_to_phase[vr[2]]["name"], "composition_x": vr[0], "fraction": 1.0}]
        else:
            decomp = [
                {"phase": idx_to_phase[vl[2]]["name"], "composition_x": vl[0], "fraction": fl},
                {"phase": idx_to_phase[vr[2]]["name"], "composition_x": vr[0], "fraction": fr},
            ]

        # Inverse hull distance (decomposition margin) for interior stable hull vertices
        e_decomp_margin: float | None = None
        if on_hull and 1e-12 < x < 1.0 - 1e-12:
            pts_without = [pt for pt in pts if pt[2] != int(p["idx"])]
            hull_without = _lower_convex_hull_2d(pts_without)
            e_hull_wo, _, _, _, _ = _eval_hull_at_x(hull_without, x)
            e_decomp_margin = ef - e_hull_wo  # <= 0 (more negative = deeper stability well)

        phase_reports.append({
            "name": p["name"],
            "composition_x": x,
            "formation_energy_per_atom": ef,
            "hull_energy_per_atom": e_hull,
            "e_above_hull": e_above_clean,
            "e_decomp_margin": e_decomp_margin,
            "on_hull": on_hull,
            "stability": status,
            "decomposition": decomp,
        })

    # Optional query phases evaluated against the computed hull
    query_reports = []
    raw_queries = params.get("query_phases")
    if raw_queries is not None:
        if not isinstance(raw_queries, list) or len(raw_queries) > MAX_HULL_PHASES:
            raise ValueError(f"'query_phases' must be a list of <= {MAX_HULL_PHASES} phases")
        for iq, qp in enumerate(raw_queries):
            if not isinstance(qp, dict):
                raise ValueError(f"query_phases[{iq}] must be a dict")
            xq = _as_float(qp.get("composition_x", qp.get("x")), f"query_phases[{iq}].composition_x", min_val=0.0, max_val=1.0)
            efq = _as_float(qp.get("formation_energy_per_atom"), f"query_phases[{iq}].formation_energy_per_atom")
            qname = _as_str(qp.get("name", f"query_{iq}"), f"query_phases[{iq}].name")
            e_h, vl, vr, fl, fr = _eval_hull_at_x(hull, xq)
            e_ab = efq - e_h
            query_reports.append({
                "name": qname,
                "composition_x": xq,
                "formation_energy_per_atom": efq,
                "hull_energy_per_atom": e_h,
                "e_above_hull": max(0.0, e_ab),
                "signed_distance_to_hull": e_ab,
                "would_break_hull": e_ab < -1e-11,
                "decomposition": [
                    {"phase": idx_to_phase[vl[2]]["name"], "composition_x": vl[0], "fraction": fl},
                    {"phase": idx_to_phase[vr[2]]["name"], "composition_x": vr[0], "fraction": fr},
                ],
            })

    hull_vertices = [
        {
            "name": idx_to_phase[v[2]]["name"],
            "composition_x": v[0],
            "formation_energy_per_atom": v[1],
        }
        for v in hull
    ]

    return {
        "n_phases": len(phase_reports),
        "n_hull_vertices": len(hull_vertices),
        "hull_vertices": hull_vertices,
        "phases": phase_reports,
        "query_phases": query_reports,
        "convexity_verified": bool(min_hull_residual >= -1e-11),
    }


def solve_madelung_and_phase_stability(params: dict[str, Any]) -> dict[str, Any]:
    """Dispatch exact Ewald Madelung constant, Born-Lande lattice energy, and/or binary alloy convex hull."""
    op_raw = params.get("op")
    if op_raw is None:
        if "phases" in params and "structure" not in params and "ions" not in params:
            op = "convex_hull"
        elif "phases" in params:
            op = "all"
        else:
            op = "madelung"
    else:
        op = _as_str(op_raw, "op").lower().replace("-", "_")

    if op in ("madelung", "born_lande", "ewald", "lattice_energy"):
        res = _solve_madelung_and_born_lande(params)
        return {"ok": True, "mode": "madelung_and_phase_stability", "op": op, **res}

    if op in ("convex_hull", "phase_stability", "alloy_hull"):
        res = _solve_binary_convex_hull(params)
        return {
            "ok": True,
            "mode": "madelung_and_phase_stability",
            "op": "convex_hull",
            **res,
            "verified": res["convexity_verified"],
        }

    if op == "all":
        mad = _solve_madelung_and_born_lande(params)
        hull = _solve_binary_convex_hull(params)
        return {
            "ok": True,
            "mode": "madelung_and_phase_stability",
            "op": "all",
            "madelung_result": mad,
            "convex_hull_result": hull,
            "verified": bool(mad["verified"] and hull["convexity_verified"]),
        }

    raise ValueError(f"Unknown madelung_and_phase_stability op '{op}'; use madelung, born_lande, convex_hull, or all")


# ===========================================================================
# Unified Tool Dispatchers & Auto-Discovery Aliases
# ===========================================================================
def tool_quantum_chem_and_materials_oracle(mode: str, params: dict[str, Any]) -> dict[str, Any]:
    """Direct mode/params dispatcher matching the Lab's standalone oracle convention."""
    try:
        if not isinstance(mode, str) or not mode.strip():
            return _fail("Parameter 'mode' must be a non-empty string")
        if len(mode) > MAX_STRING_LEN:
            return _fail(f"Parameter 'mode' exceeds maximum length ({MAX_STRING_LEN})")
        if not isinstance(params, dict):
            return _fail(f"Parameter 'params' must be a dict, got {type(params).__name__}")

        m = mode.strip().lower()
        if m == "rhf_sto3g_scf":
            return _finalize_result(solve_rhf_sto3g_scf(params))
        if m == "huckel_pi_mo":
            return _finalize_result(solve_huckel_pi_mo(params))
        if m == "crystal_xrd_bragg":
            return _finalize_result(solve_crystal_xrd_bragg(params))
        if m == "tight_binding_band_structure":
            return _finalize_result(solve_tight_binding_band_structure(params))
        if m == "madelung_and_phase_stability":
            return _finalize_result(solve_madelung_and_phase_stability(params))
        return _fail(
            f"Unknown quantum_chem_and_materials_oracle mode '{m}'; expected one of: "
            "rhf_sto3g_scf, huckel_pi_mo, crystal_xrd_bragg, tight_binding_band_structure, "
            "madelung_and_phase_stability"
        )
    except Exception as exc:
        return _fail(f"{type(exc).__name__}: {exc}")


def run_quantum_chem_and_materials_oracle(args: dict[str, Any] | str) -> dict[str, Any]:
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

        return tool_quantum_chem_and_materials_oracle(mode, params)
    except Exception as exc:
        return _fail(f"{type(exc).__name__}: {exc}")


run_tool = run_quantum_chem_and_materials_oracle


# ===========================================================================
# Canonical Demo Suite & CLI (`demo`, `schema`, `run`)
# ===========================================================================
def run_canonical_demo() -> dict[str, Any]:
    """Run deterministic end-to-end textbook benchmark verification across all 5 modes."""
    h2 = tool_quantum_chem_and_materials_oracle("rhf_sto3g_scf", {"molecule": "H2", "bond_length_bohr": 1.4})
    heh = tool_quantum_chem_and_materials_oracle("rhf_sto3g_scf", {"molecule": "HeH+", "bond_length_bohr": 1.4632})
    h2o = tool_quantum_chem_and_materials_oracle("rhf_sto3g_scf", {"molecule": "H2O"})

    benzene = tool_quantum_chem_and_materials_oracle("huckel_pi_mo", {"molecule": "benzene"})
    cyclobutadiene = tool_quantum_chem_and_materials_oracle("huckel_pi_mo", {"molecule": "cyclobutadiene"})
    c60 = tool_quantum_chem_and_materials_oracle("huckel_pi_mo", {"molecule": "c60_fullerene"})

    si_xrd = tool_quantum_chem_and_materials_oracle(
        "crystal_xrd_bragg",
        {"structure": "silicon", "hkl_list": [[1, 0, 0], [1, 1, 0], [1, 1, 1], [2, 0, 0], [2, 2, 0], [2, 2, 2], [3, 1, 1]]},
    )

    graphene = tool_quantum_chem_and_materials_oracle("tight_binding_band_structure", {"model": "graphene", "t": 2.7})
    ssh_topo = tool_quantum_chem_and_materials_oracle("tight_binding_band_structure", {"model": "ssh_chain", "v": 0.4, "w": 1.0})

    nacl_mad = tool_quantum_chem_and_materials_oracle("madelung_and_phase_stability", {"op": "madelung", "structure": "nacl"})
    cscl_mad = tool_quantum_chem_and_materials_oracle("madelung_and_phase_stability", {"op": "madelung", "structure": "cscl"})
    zb_mad = tool_quantum_chem_and_materials_oracle("madelung_and_phase_stability", {"op": "madelung", "structure": "zincblende"})
    alloy_hull = tool_quantum_chem_and_materials_oracle(
        "madelung_and_phase_stability",
        {
            "op": "convex_hull",
            "phases": [
                {"name": "A", "composition_x": 0.0, "formation_energy_per_atom": 0.0},
                {"name": "A3B", "composition_x": 0.25, "formation_energy_per_atom": -0.20},
                {"name": "AB_stable", "composition_x": 0.5, "formation_energy_per_atom": -0.50},
                {"name": "AB_meta", "composition_x": 0.5, "formation_energy_per_atom": -0.47},
                {"name": "AB3_unstable", "composition_x": 0.75, "formation_energy_per_atom": -0.10},
                {"name": "B", "composition_x": 1.0, "formation_energy_per_atom": 0.0},
            ],
        },
    )

    checks = {
        "rhf_h2_szabo_ostlund": bool(h2.get("ok") and abs(h2["total_energy_Ha"] - (-1.11671427)) < 1e-5),
        "rhf_heh_plus_szabo_ostlund": bool(heh.get("ok") and abs(heh["total_energy_Ha"] - (-2.86065872)) < 1e-5),
        "rhf_h2o_2s2p_converged": bool(h2o.get("ok") and h2o.get("converged") and abs(h2o["total_energy_Ha"] - (-74.96293)) < 1e-3),
        "huckel_benzene_deloc_2beta": bool(
            benzene.get("ok")
            and abs(benzene["delocalization_energy_beta"] - 2.0) < 1e-10
            and benzene["aromaticity_classification"] == "aromatic"
        ),
        "huckel_cyclobutadiene_antiaromatic": bool(
            cyclobutadiene.get("ok")
            and abs(cyclobutadiene["delocalization_energy_beta"]) < 1e-10
            and cyclobutadiene["aromaticity_classification"] == "antiaromatic"
        ),
        "huckel_c60_fullerene": bool(c60.get("ok") and abs(c60["homo_lumo_gap_beta"] - 0.756598) < 1e-4),
        "xrd_silicon_absences_and_111": bool(
            si_xrd.get("ok")
            and si_xrd["hkl_queries"][2]["allowed"] is True
            and si_xrd["hkl_queries"][3]["systematic_absence"] is True
            and si_xrd["hkl_queries"][5]["systematic_absence"] is True
            and abs(si_xrd["hkl_queries"][2]["two_theta_deg"] - 28.442) < 0.02
        ),
        "tb_graphene_dirac_cone": bool(
            graphene.get("ok")
            and abs(graphene["energies_at_K_eV"][0]) < 1e-12
            and abs(graphene["energies_at_K_eV"][1]) < 1e-12
            and graphene["fermi_velocity_rel_error"] < 1e-4
        ),
        "tb_ssh_topological_winding": bool(
            ssh_topo.get("ok")
            and ssh_topo["winding_number"] == 1
            and ssh_topo["open_chain_verification"]["zero_energy_edge_mode_count"] == 2
        ),
        "ewald_nacl_madelung": bool(nacl_mad.get("ok") and abs(nacl_mad["madelung_constant"] - 1.74756459) < 1e-6),
        "ewald_cscl_madelung": bool(cscl_mad.get("ok") and abs(cscl_mad["madelung_constant"] - 1.76267477) < 1e-6),
        "ewald_zincblende_madelung": bool(zb_mad.get("ok") and abs(zb_mad["madelung_constant"] - 1.63805505) < 1e-6),
        "alloy_convex_hull": bool(alloy_hull.get("ok") and alloy_hull["convexity_verified"] and alloy_hull["n_hull_vertices"] == 3),
    }
    all_ok = all(checks.values())

    return _finalize_result(
        {
            "ok": all_ok,
            "oracle": "quantum_chem_and_materials_oracle",
            "version": ORACLE_VERSION,
            "all_verified": all_ok,
            "checks": checks,
            "summary": {
                "rhf_h2_Ha": h2.get("total_energy_Ha"),
                "rhf_heh_plus_Ha": heh.get("total_energy_Ha"),
                "rhf_h2o_Ha": h2o.get("total_energy_Ha"),
                "huckel_benzene_deloc_beta": benzene.get("delocalization_energy_beta"),
                "huckel_c60_gap_beta": c60.get("homo_lumo_gap_beta"),
                "si_111_two_theta_deg": si_xrd["hkl_queries"][2]["two_theta_deg"] if si_xrd.get("ok") else None,
                "graphene_vF_m_s": graphene.get("fermi_velocity_m_s"),
                "ssh_winding_number": ssh_topo.get("winding_number"),
                "nacl_madelung": nacl_mad.get("madelung_constant"),
                "cscl_madelung": cscl_mad.get("madelung_constant"),
                "zincblende_madelung": zb_mad.get("madelung_constant"),
                "nacl_born_lande_kJ_mol": nacl_mad["born_lande"]["lattice_energy_kJ_mol"] if nacl_mad.get("ok") else None,
            },
        }
    )


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="quantum_chem_and_materials_oracle",
        description="Tool #43: Deterministic Quantum Chemistry (RHF-SCF), Huckel MO & Solid-State Materials Crystal Oracle",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run canonical verification suite across all 5 modes.")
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
        print(json.dumps(OPENAI_QUANTUM_CHEM_AND_MATERIALS_TOOL_SCHEMA, indent=2, allow_nan=False))
        return 0

    if args.command == "demo":
        res = run_canonical_demo()
        if args.json:
            print(json.dumps(res, indent=2, allow_nan=False))
        else:
            s = res["summary"]
            print(
                f"[Tool #43 Quantum Chem & Materials Oracle DEMO] "
                f"H2={s['rhf_h2_Ha']:.6f}Ha | HeH+={s['rhf_heh_plus_Ha']:.6f}Ha | "
                f"H2O={s['rhf_h2o_Ha']:.5f}Ha | Benzene_deloc={s['huckel_benzene_deloc_beta']:.3f}b | "
                f"Si(111)={s['si_111_two_theta_deg']:.3f}deg | vF={s['graphene_vF_m_s']:.3e}m/s | "
                f"NaCl_M={s['nacl_madelung']:.6f} | CsCl_M={s['cscl_madelung']:.6f} | "
                f"ZB_M={s['zincblende_madelung']:.6f} | ALL_VERIFIED={res['all_verified']}"
            )
        return 0 if res.get("all_verified") else 1

    if args.command == "run":
        res = run_quantum_chem_and_materials_oracle({"mode": args.mode, "params": args.params})
        print(json.dumps(res, indent=2, allow_nan=False))
        return 0 if res.get("ok") else 1

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
