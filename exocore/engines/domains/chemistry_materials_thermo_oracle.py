#!/usr/bin/env python3
"""Tool #23: Deterministic Chemistry, Stoichiometry, Thermodynamics & Solid-State Materials Oracle.

100% deterministic, zero-fabrication chemistry, thermodynamics & materials-science
verification engine built purely on Python stdlib + NumPy (ZERO SciPy or RDKit
dependency, ZERO eval/exec, strict resource/iteration caps, guaranteed finite
JSON-serializable responses without NaN/Inf).

Modes:
  1. `stoichiometry_and_balancer`:
     - Complete 118-element IUPAC atomic weight & atomic number table (Z = 1..118).
     - Recursive-descent chemical formula parser supporting arbitrarily nested
       parentheses/brackets/braces (`Ca3(PO4)2`, `K4[Fe(CN)6]`), hydrates/adducts
       (`CuSO4.5H2O`, `CuSO4·5H2O`, `FeSO4.(NH4)2SO4.6H2O`), phase tags, and
       ionic charges (`MnO4-`, `Fe2+`, `Cr2O7^2-`, `Cr2O7^{2-}`, `[Fe(CN)6]4-`, `e-`).
     - Exact Chemical & Redox Equation Balancer via exact `fractions.Fraction`
       Reduced Row Echelon Form (RREF) integer nullspace over element + charge
       conservation equations, normalized to smallest positive coprime integers
       with mandatory zero-residual atom & charge verification.
     - Exact Molar Mass, Elemental Mass %, Empirical Formula, Limiting Reagent,
       Excess Remaining, Theoretical Yield, Percent Yield, and Mass-Conservation audit.

  2. `equilibrium_electrochem_thermo`:
     - Exact Multi-Protic Acid-Base & Buffer pH Solver via monotonic bisection on
       the exact electroneutrality charge-balance equation with log-sum-exp
       ionization fractions (handles strong acids/bases, arbitrary polyprotic weak
       acids/bases e.g. H3PO4, buffers, amphiprotic salts, mixtures, and exact
       water autoionization Kw = 1e-14 down to ultra-dilute 1e-8 M HCl) plus exact
       analytical Van Slyke buffer capacity and charge-balance residual audit.
     - Exact Electrochemistry & Gibbs Thermodynamics (CODATA 2022 R, F):
       dG° = dH° - T*dS° = -RT ln K = -nFE°, Nernst potential E = E° - (RT/nF) ln Q,
       forward & inverse Van't Hoff K(T2) <-> (K(T1), dH°), optional Kirchhoff dCp,
       and thermodynamic consistency cross-check.
     - Exact Peng-Robinson (1976 / optional 1978) Real-Gas Equation of State cubic
       root solver (analytical Cardano/trigonometric + Newton polishing): vapor &
       liquid compressibility factors Z, spinodal classification, exact fugacity
       coefficient phi, molar volume, departure enthalpy/entropy/Gibbs, and
       minimum-fugacity phase stability determination.

  3. `crystallography_solid_state`:
     - General triclinic/monoclinic/orthorhombic/tetragonal/hexagonal/cubic
       unit-cell metric tensor G, cell volume V = sqrt(det G), direct & reciprocal
       lattice bases (both 2*pi physics and crystallographic conventions), exact
       interplanar spacing d_hkl, XRD Bragg angle 2*theta (Cu K-alpha 1.5406 A
       default or custom wavelength), and exact complex Structure Factor F_hkl
       identifying systematic absences for SC, BCC, FCC, Diamond, HCP, or custom
       fractional basis (plus optional powder XRD reflection generation).
     - 3D Free-Electron Sommerfeld model: Fermi wavevector k_F, Fermi energy E_F
       (J & eV), Fermi velocity v_F, Fermi temperature T_F, DOS g(E_F), Wigner-Seitz
       radius r_s, bulk plasmon energy, and Sommerfeld gamma.
     - High-accuracy numerical Debye molar heat capacity C_V(T) & vibrational
       internal energy via composite 32-point Gauss-Legendre quadrature (pure
       NumPy), verifying exact Dulong-Petit 3nR high-T limit and T^3 low-T law.
"""
from __future__ import annotations

import json
import math
import re
from fractions import Fraction
from functools import reduce
from typing import Any

import numpy as np


# ---------------------------------------------------------------------------
# Strict Resource & Safety Caps
# ---------------------------------------------------------------------------
_MAX_FORMULA_LEN = 512
_MAX_NESTING_DEPTH = 20
_MAX_ATOM_COUNT = 10_000_000
_MAX_EQUATION_LEN = 4_096
_MAX_SPECIES_COUNT = 64
_MAX_ACID_BASE_SPECIES = 64
_MAX_POLYPROTIC_PROTONS = 16
_MAX_BASIS_ATOMS = 512
_MAX_HKL_QUERIES = 1_024
_MAX_POWDER_HKL = 10
_MAX_TEMP_POINTS = 1_000


# ---------------------------------------------------------------------------
# Strict CODATA 2022 Physical Constants (SI)
# ---------------------------------------------------------------------------
CODATA: dict[str, float] = {
    "c": 299_792_458.0,                          # m/s (exact)
    "h": 6.62607015e-34,                         # J*s (exact)
    "hbar": 6.62607015e-34 / (2.0 * math.pi),    # J*s
    "e": 1.602176634e-19,                        # C (exact)
    "k_B": 1.380649e-23,                         # J/K (exact)
    "N_A": 6.02214076e23,                        # 1/mol (exact)
    "eps0": 8.8541878188e-12,                    # F/m (CODATA 2022)
    "m_e": 9.1093837139e-31,                     # kg (CODATA 2022)
    "u_amu": 1.66053906892e-27,                  # kg (CODATA 2022)
    "a0_bohr": 5.29177210544e-11,                # m (CODATA 2022)
}
CODATA["R"] = CODATA["N_A"] * CODATA["k_B"]      # 8.31446261815324 J/(mol*K) exact
CODATA["F"] = CODATA["N_A"] * CODATA["e"]        # 96485.3321233100184 C/mol exact
CODATA["m_e_g_mol"] = CODATA["m_e"] * CODATA["N_A"] * 1000.0  # ~5.48579909e-4 g/mol
CODATA["Cu_Ka1_A"] = 1.5406                      # Angstrom (default XRD Cu K-alpha1)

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

# Exact Peng-Robinson (1976) critical constants from (dP/dv)_Tc = (d^2P/dv^2)_Tc = 0
_PR_OMEGA_A: float = 0.45723552892138225
_PR_OMEGA_B: float = 0.07779607390388849
_PR_Z_C: float = 0.30740130869870408


# ---------------------------------------------------------------------------
# Complete 118-Element IUPAC Standard Atomic Weight & Atomic Number Table
# Symbol -> (atomic_number, name, standard_atomic_weight_g_mol)
# ---------------------------------------------------------------------------
_ELEMENT_ROWS: tuple[tuple[str, int, str, float], ...] = (
    ("H", 1, "Hydrogen", 1.008),
    ("He", 2, "Helium", 4.002602),
    ("Li", 3, "Lithium", 6.94),
    ("Be", 4, "Beryllium", 9.0121831),
    ("B", 5, "Boron", 10.81),
    ("C", 6, "Carbon", 12.011),
    ("N", 7, "Nitrogen", 14.007),
    ("O", 8, "Oxygen", 15.999),
    ("F", 9, "Fluorine", 18.998403162),
    ("Ne", 10, "Neon", 20.1797),
    ("Na", 11, "Sodium", 22.98976928),
    ("Mg", 12, "Magnesium", 24.305),
    ("Al", 13, "Aluminium", 26.9815384),
    ("Si", 14, "Silicon", 28.085),
    ("P", 15, "Phosphorus", 30.973761998),
    ("S", 16, "Sulfur", 32.06),
    ("Cl", 17, "Chlorine", 35.45),
    ("Ar", 18, "Argon", 39.948),
    ("K", 19, "Potassium", 39.0983),
    ("Ca", 20, "Calcium", 40.078),
    ("Sc", 21, "Scandium", 44.955907),
    ("Ti", 22, "Titanium", 47.867),
    ("V", 23, "Vanadium", 50.9415),
    ("Cr", 24, "Chromium", 51.9961),
    ("Mn", 25, "Manganese", 54.938043),
    ("Fe", 26, "Iron", 55.845),
    ("Co", 27, "Cobalt", 58.933194),
    ("Ni", 28, "Nickel", 58.6934),
    ("Cu", 29, "Copper", 63.546),
    ("Zn", 30, "Zinc", 65.38),
    ("Ga", 31, "Gallium", 69.723),
    ("Ge", 32, "Germanium", 72.630),
    ("As", 33, "Arsenic", 74.921595),
    ("Se", 34, "Selenium", 78.971),
    ("Br", 35, "Bromine", 79.904),
    ("Kr", 36, "Krypton", 83.798),
    ("Rb", 37, "Rubidium", 85.4678),
    ("Sr", 38, "Strontium", 87.62),
    ("Y", 39, "Yttrium", 88.905838),
    ("Zr", 40, "Zirconium", 91.224),
    ("Nb", 41, "Niobium", 92.90637),
    ("Mo", 42, "Molybdenum", 95.95),
    ("Tc", 43, "Technetium", 98.0),
    ("Ru", 44, "Ruthenium", 101.07),
    ("Rh", 45, "Rhodium", 102.90549),
    ("Pd", 46, "Palladium", 106.42),
    ("Ag", 47, "Silver", 107.8682),
    ("Cd", 48, "Cadmium", 112.414),
    ("In", 49, "Indium", 114.818),
    ("Sn", 50, "Tin", 118.710),
    ("Sb", 51, "Antimony", 121.760),
    ("Te", 52, "Tellurium", 127.60),
    ("I", 53, "Iodine", 126.90447),
    ("Xe", 54, "Xenon", 131.293),
    ("Cs", 55, "Cesium", 132.90545196),
    ("Ba", 56, "Barium", 137.327),
    ("La", 57, "Lanthanum", 138.90547),
    ("Ce", 58, "Cerium", 140.116),
    ("Pr", 59, "Praseodymium", 140.90766),
    ("Nd", 60, "Neodymium", 144.242),
    ("Pm", 61, "Promethium", 145.0),
    ("Sm", 62, "Samarium", 150.36),
    ("Eu", 63, "Europium", 151.964),
    ("Gd", 64, "Gadolinium", 157.25),
    ("Tb", 65, "Terbium", 158.925354),
    ("Dy", 66, "Dysprosium", 162.500),
    ("Ho", 67, "Holmium", 164.930329),
    ("Er", 68, "Erbium", 167.259),
    ("Tm", 69, "Thulium", 168.934219),
    ("Yb", 70, "Ytterbium", 173.045),
    ("Lu", 71, "Lutetium", 174.9668),
    ("Hf", 72, "Hafnium", 178.486),
    ("Ta", 73, "Tantalum", 180.94788),
    ("W", 74, "Tungsten", 183.84),
    ("Re", 75, "Rhenium", 186.207),
    ("Os", 76, "Osmium", 190.23),
    ("Ir", 77, "Iridium", 192.217),
    ("Pt", 78, "Platinum", 195.084),
    ("Au", 79, "Gold", 196.966570),
    ("Hg", 80, "Mercury", 200.592),
    ("Tl", 81, "Thallium", 204.38),
    ("Pb", 82, "Lead", 207.2),
    ("Bi", 83, "Bismuth", 208.98040),
    ("Po", 84, "Polonium", 209.0),
    ("At", 85, "Astatine", 210.0),
    ("Rn", 86, "Radon", 222.0),
    ("Fr", 87, "Francium", 223.0),
    ("Ra", 88, "Radium", 226.0),
    ("Ac", 89, "Actinium", 227.0),
    ("Th", 90, "Thorium", 232.0377),
    ("Pa", 91, "Protactinium", 231.03588),
    ("U", 92, "Uranium", 238.02891),
    ("Np", 93, "Neptunium", 237.0),
    ("Pu", 94, "Plutonium", 244.0),
    ("Am", 95, "Americium", 243.0),
    ("Cm", 96, "Curium", 247.0),
    ("Bk", 97, "Berkelium", 247.0),
    ("Cf", 98, "Californium", 251.0),
    ("Es", 99, "Einsteinium", 252.0),
    ("Fm", 100, "Fermium", 257.0),
    ("Md", 101, "Mendelevium", 258.0),
    ("No", 102, "Nobelium", 259.0),
    ("Lr", 103, "Lawrencium", 266.0),
    ("Rf", 104, "Rutherfordium", 267.0),
    ("Db", 105, "Dubnium", 268.0),
    ("Sg", 106, "Seaborgium", 269.0),
    ("Bh", 107, "Bohrium", 270.0),
    ("Hs", 108, "Hassium", 277.0),
    ("Mt", 109, "Meitnerium", 278.0),
    ("Ds", 110, "Darmstadtium", 281.0),
    ("Rg", 111, "Roentgenium", 282.0),
    ("Cn", 112, "Copernicium", 285.0),
    ("Nh", 113, "Nihonium", 286.0),
    ("Fl", 114, "Flerovium", 289.0),
    ("Mc", 115, "Moscovium", 290.0),
    ("Lv", 116, "Livermorium", 293.0),
    ("Ts", 117, "Tennessine", 294.0),
    ("Og", 118, "Oganesson", 294.0),
)

ELEMENTS: dict[str, dict[str, Any]] = {
    sym: {"symbol": sym, "atomic_number": z, "name": name, "atomic_weight": aw}
    for sym, z, name, aw in _ELEMENT_ROWS
}
ATOMIC_NUMBER_TO_SYMBOL: dict[int, str] = {
    z: sym for sym, z, _, _ in _ELEMENT_ROWS
}

# Built-in reference critical constants for Peng-Robinson EOS (NIST / Reid-Prausnitz-Poling)
PR_SUBSTANCES: dict[str, dict[str, float]] = {
    "ch4": {"Tc_K": 190.564, "Pc_Pa": 4.5992e6, "omega": 0.01142},
    "methane": {"Tc_K": 190.564, "Pc_Pa": 4.5992e6, "omega": 0.01142},
    "co2": {"Tc_K": 304.1282, "Pc_Pa": 7.3773e6, "omega": 0.22394},
    "n2": {"Tc_K": 126.192, "Pc_Pa": 3.3958e6, "omega": 0.03720},
    "nitrogen": {"Tc_K": 126.192, "Pc_Pa": 3.3958e6, "omega": 0.03720},
    "o2": {"Tc_K": 154.581, "Pc_Pa": 5.0430e6, "omega": 0.02220},
    "oxygen": {"Tc_K": 154.581, "Pc_Pa": 5.0430e6, "omega": 0.02220},
    "h2o": {"Tc_K": 647.096, "Pc_Pa": 22.064e6, "omega": 0.3443},
    "water": {"Tc_K": 647.096, "Pc_Pa": 22.064e6, "omega": 0.3443},
    "c2h6": {"Tc_K": 305.322, "Pc_Pa": 4.8722e6, "omega": 0.09950},
    "ethane": {"Tc_K": 305.322, "Pc_Pa": 4.8722e6, "omega": 0.09950},
    "c3h8": {"Tc_K": 369.825, "Pc_Pa": 4.24766e6, "omega": 0.15229},
    "propane": {"Tc_K": 369.825, "Pc_Pa": 4.24766e6, "omega": 0.15229},
    "n-butane": {"Tc_K": 425.125, "Pc_Pa": 3.796e6, "omega": 0.20016},
    "c4h10": {"Tc_K": 425.125, "Pc_Pa": 3.796e6, "omega": 0.20016},
    "nh3": {"Tc_K": 405.40, "Pc_Pa": 11.333e6, "omega": 0.25601},
    "ammonia": {"Tc_K": 405.40, "Pc_Pa": 11.333e6, "omega": 0.25601},
    "ar": {"Tc_K": 150.687, "Pc_Pa": 4.863e6, "omega": -0.00219},
    "argon": {"Tc_K": 150.687, "Pc_Pa": 4.863e6, "omega": -0.00219},
}

# Built-in textbook acid/base dissociation constants at 25 C (298.15 K)
ACID_BASE_PRESETS: dict[str, dict[str, Any]] = {
    "acetic_acid": {"kind": "weak_acid", "name": "CH3COOH", "pkas": [4.756]},
    "ch3cooh": {"kind": "weak_acid", "name": "CH3COOH", "pkas": [4.756]},
    "formic_acid": {"kind": "weak_acid", "name": "HCOOH", "pkas": [3.745]},
    "hf": {"kind": "weak_acid", "name": "HF", "pkas": [3.17]},
    "hcn": {"kind": "weak_acid", "name": "HCN", "pkas": [9.21]},
    "carbonic_acid": {"kind": "weak_acid", "name": "H2CO3", "pkas": [6.35, 10.33]},
    "h2co3": {"kind": "weak_acid", "name": "H2CO3", "pkas": [6.35, 10.33]},
    "oxalic_acid": {"kind": "weak_acid", "name": "H2C2O4", "pkas": [1.25, 4.27]},
    "phosphoric_acid": {"kind": "weak_acid", "name": "H3PO4", "pkas": [2.148, 7.199, 12.35]},
    "h3po4": {"kind": "weak_acid", "name": "H3PO4", "pkas": [2.148, 7.199, 12.35]},
    "citric_acid": {"kind": "weak_acid", "name": "H3Cit", "pkas": [3.128, 4.761, 6.396]},
    "ammonia": {"kind": "weak_base", "name": "NH3", "pkbs": [4.75]},
    "nh3": {"kind": "weak_base", "name": "NH3", "pkbs": [4.75]},
    "methylamine": {"kind": "weak_base", "name": "CH3NH2", "pkbs": [3.36]},
    "pyridine": {"kind": "weak_base", "name": "C5H5N", "pkbs": [8.77]},
}


# ---------------------------------------------------------------------------
# OpenAI Function-Calling Tool Schema
# ---------------------------------------------------------------------------
CHEM_MATERIALS_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "chemistry_materials_thermo_oracle",
        "description": (
            "100% deterministic Chemistry, Stoichiometry, Thermodynamics & Solid-State Materials "
            "Oracle (pure Python stdlib + NumPy, zero SciPy/RDKit). Modes: "
            "`stoichiometry_and_balancer` (118-element IUPAC table, recursive-descent formula parser "
            "for nested parentheses/brackets, hydrates like CuSO4.5H2O & ions like MnO4-/Fe2+/Cr2O7^2-/e-; "
            "exact Fraction RREF nullspace chemical & redox equation balancer with zero-residual atom+charge "
            "verification; molar mass, elemental mass %, limiting reagent, excess remaining & theoretical/percent yield), "
            "`equilibrium_electrochem_thermo` (exact multi-protic acid-base & buffer pH solver via monotonic "
            "bisection on exact electroneutrality with Kw water autoionization down to ultra-dilute 1e-8 M HCl; "
            "exact CODATA 2022 Gibbs/Nernst/Van't Hoff electrochemistry & thermodynamics; exact Peng-Robinson "
            "real-gas EOS cubic root solver for liquid/vapor Z compressibility & fugacity coefficient phi), "
            "`crystallography_solid_state` (general triclinic-to-cubic metric tensor G, cell volume V=sqrt(det G), "
            "reciprocal lattice basis b1/b2/b3, exact d_hkl, XRD Bragg 2*theta, exact complex Structure Factor F_hkl "
            "& systematic absences for SC/BCC/FCC/Diamond/HCP/custom basis; 3D free-electron Fermi energy E_F, "
            "v_F, T_F; high-accuracy Gauss-Legendre numerical Debye molar heat capacity C_V(T))."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "mode": {
                    "type": "string",
                    "enum": [
                        "stoichiometry_and_balancer",
                        "equilibrium_electrochem_thermo",
                        "crystallography_solid_state",
                    ],
                    "description": "Chemistry / materials / thermodynamics verification mode.",
                },
                "params": {
                    "type": "object",
                    "description": (
                        "Mode-specific structured parameters. "
                        "stoichiometry_and_balancer -> op in {formula_analysis, balance_equation, limiting_reagent, element_info}; "
                        "equilibrium_electrochem_thermo -> op in {acid_base_ph, electrochem_gibbs, peng_robinson}; "
                        "crystallography_solid_state -> op in {crystallography, fermi_gas, debye_heat_capacity}."
                    ),
                },
            },
            "required": ["mode", "params"],
        },
    },
}


# ---------------------------------------------------------------------------
# Shared Validation & JSON Safety Helpers
# ---------------------------------------------------------------------------
def _as_finite_float(val: Any, name: str) -> float:
    if isinstance(val, bool) or val is None:
        raise ValueError(f"Parameter '{name}' must be a finite number, got {type(val).__name__}")
    x = float(val)
    if not math.isfinite(x):
        raise ValueError(f"Parameter '{name}' must be finite, got {val}")
    return x


def _as_positive_float(val: Any, name: str) -> float:
    x = _as_finite_float(val, name)
    if x <= 0.0:
        raise ValueError(f"Parameter '{name}' must be strictly positive, got {x}")
    return x


def _as_nonneg_float(val: Any, name: str) -> float:
    x = _as_finite_float(val, name)
    if x < 0.0:
        raise ValueError(f"Parameter '{name}' must be non-negative, got {x}")
    return x


def _as_strict_int(val: Any, name: str) -> int:
    if isinstance(val, bool):
        raise ValueError(f"Parameter '{name}' must be an integer, not bool")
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


def _to_json_safe(obj: Any) -> Any:
    """Recursively convert NumPy/Fraction/complex values into finite JSON-safe Python types."""
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _to_json_safe(obj.tolist())
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, Fraction):
        return float(obj)
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        if not math.isfinite(f):
            return None
        return 0.0 if f == 0.0 else f
    if isinstance(obj, (np.complexfloating, complex)):
        re_v = float(obj.real)
        im_v = float(obj.imag)
        return [
            None if not math.isfinite(re_v) else (0.0 if re_v == 0.0 else re_v),
            None if not math.isfinite(im_v) else (0.0 if im_v == 0.0 else im_v),
        ]
    return obj


# ===========================================================================
# MODE 1: STOICHIOMETRY, FORMULA PARSER & EXACT REDOX EQUATION BALANCER
# ===========================================================================
_PHASE_TAG_RE = re.compile(r"\((?:aq|s|l|g)\)$")
_HYDRATE_SPLIT_RE = re.compile(r"[.·•⋅*]")
_OPEN_TO_CLOSE = {"(": ")", "[": "]", "{": "}"}
_CLOSE_BRACKETS = frozenset(_OPEN_TO_CLOSE.values())

_CHARGE_CARET_RE = re.compile(r"\^\{?([+-]?\d+|\d+[+-]|[+-])\}?$")
_CHARGE_SIGN_DIGITS_RE = re.compile(r"([+-])(\d+)$")
_CHARGE_PAREN_RE = re.compile(r"\((?:(\d+)([+-])|([+-])(\d+)|([+-]))\)$")
_CHARGE_REPEAT_RE = re.compile(r"(\+{2,}|-{2,})$")
_CHARGE_AFTER_BRACKET_RE = re.compile(r"([)\]}])(\d+)([+-])$")
_CHARGE_SINGLE_ELEM_RE = re.compile(r"^([A-Z][a-z]?)(\d+)([+-])$")
_CHARGE_TRAILING_SIGN_RE = re.compile(r"([+-])$")


def _extract_charge_and_body(raw_formula: str) -> tuple[str, int, str | None, bool]:
    """Extract (body, charge, phase_tag, is_electron) from a chemical species string."""
    s = raw_formula.strip()
    if not s:
        raise ValueError("Chemical formula cannot be empty")
    if len(s) > _MAX_FORMULA_LEN:
        raise ValueError(f"Chemical formula exceeds max length {_MAX_FORMULA_LEN}")

    # Normalize Unicode minus/plus signs
    s = s.replace("\u2212", "-").replace("\u2013", "-").replace("\u207a", "+").replace("\u207b", "-")
    # Strip internal spaces inside a single formula token (e.g. "CuSO4 · 5 H2O")
    s = re.sub(r"\s+", "", s)

    phase_tag: str | None = None
    m_phase = _PHASE_TAG_RE.search(s)
    if m_phase:
        phase_tag = m_phase.group(0)[1:-1]
        s = s[: m_phase.start()]
        if not s:
            raise ValueError(f"Formula '{raw_formula}' contains only a phase tag")

    # Explicit free electron / positron
    if s in ("e-", "e^-", "e^{-}", "e(-)", "e1-", "e^1-"):
        return ("", -1, phase_tag, True)
    if s in ("e+", "e^+", "e^{+}", "e(+)", "e1+", "e^1+"):
        return ("", 1, phase_tag, True)

    charge = 0

    # Priority 1: Explicit caret charge (^2-, ^{2-}, ^-2, ^+, ^-)
    m = _CHARGE_CARET_RE.search(s)
    if m:
        tok = m.group(1)
        s = s[: m.start()]
        if tok == "+":
            charge = 1
        elif tok == "-":
            charge = -1
        elif tok[-1] in "+-":
            mag = int(tok[:-1])
            if mag <= 0 or mag > 20:
                raise ValueError(f"Invalid charge magnitude in '{raw_formula}'")
            charge = mag if tok[-1] == "+" else -mag
        elif tok[0] in "+-":
            mag = int(tok[1:])
            if mag <= 0 or mag > 20:
                raise ValueError(f"Invalid charge magnitude in '{raw_formula}'")
            charge = mag if tok[0] == "+" else -mag
        else:
            raise ValueError(f"Ambiguous caret suffix '^{tok}' without +/- sign in '{raw_formula}'")
        return (s, charge, phase_tag, False)

    # Priority 2: Explicit sign-before-digits at tail (Fe+2, Cr2O7-2, SO4-2)
    m = _CHARGE_SIGN_DIGITS_RE.search(s)
    if m:
        sign_ch, digits = m.group(1), m.group(2)
        mag = int(digits)
        if mag <= 0 or mag > 20:
            raise ValueError(f"Invalid charge magnitude in '{raw_formula}'")
        charge = mag if sign_ch == "+" else -mag
        s = s[: m.start()]
        return (s, charge, phase_tag, False)

    # Priority 3: Parenthesized charge at tail (Fe(2+), SO4(2-), MnO4(-))
    m = _CHARGE_PAREN_RE.search(s)
    if m:
        if m.group(1) and m.group(2):
            mag = int(m.group(1))
            charge = mag if m.group(2) == "+" else -mag
        elif m.group(3) and m.group(4):
            mag = int(m.group(4))
            charge = mag if m.group(3) == "+" else -mag
        else:
            charge = 1 if m.group(5) == "+" else -1
        if abs(charge) == 0 or abs(charge) > 20:
            raise ValueError(f"Invalid parenthesized charge in '{raw_formula}'")
        s = s[: m.start()]
        return (s, charge, phase_tag, False)

    # Priority 4: Repeated signs at tail (Fe++, Fe+++, SO4--)
    m = _CHARGE_REPEAT_RE.search(s)
    if m:
        signs = m.group(1)
        charge = len(signs) if signs[0] == "+" else -len(signs)
        s = s[: m.start()]
        return (s, charge, phase_tag, False)

    # Priority 5: Closing bracket followed by <digits><sign> ([Fe(CN)6]4-, [Co(NH3)6]3+)
    m = _CHARGE_AFTER_BRACKET_RE.search(s)
    if m:
        mag = int(m.group(2))
        if mag <= 0 or mag > 20:
            raise ValueError(f"Invalid complex ion charge in '{raw_formula}'")
        charge = mag if m.group(3) == "+" else -mag
        s = s[: m.start() + 1]  # keep closing bracket
        return (s, charge, phase_tag, False)

    # Priority 6: Single element followed by <digits><sign> (Fe2+, Mn2+, Fe3+, O2-, S2-)
    m = _CHARGE_SINGLE_ELEM_RE.match(s)
    if m and m.group(1) in ELEMENTS:
        mag = int(m.group(2))
        if mag <= 0 or mag > 20:
            raise ValueError(f"Invalid monatomic ion charge in '{raw_formula}'")
        charge = mag if m.group(3) == "+" else -mag
        return (m.group(1), charge, phase_tag, False)

    # Priority 7: Single trailing + or - (MnO4-, H+, OH-, NH4+, Cl-, CH3COO-)
    m = _CHARGE_TRAILING_SIGN_RE.search(s)
    if m:
        charge = 1 if m.group(1) == "+" else -1
        s = s[: m.start()]
        return (s, charge, phase_tag, False)

    return (s, 0, phase_tag, False)


class _FormulaParser:
    """Strict recursive-descent parser for a single neutral/moiety chemical formula."""

    def __init__(self, text: str) -> None:
        self.text = text
        self.n = len(text)
        self.pos = 0

    def parse_moiety(self) -> dict[str, int]:
        leading = 1
        if self.pos < self.n and self.text[self.pos].isdigit():
            leading = self._read_positive_int("leading hydrate/adduct multiplier")
            if self.pos >= self.n:
                raise ValueError(f"Expected chemical formula after multiplier in '{self.text}'")
        counts = self._parse_group(expected_close=None, depth=0)
        if self.pos != self.n:
            raise ValueError(
                f"Unexpected trailing character '{self.text[self.pos]}' at index {self.pos} in '{self.text}'"
            )
        if not counts:
            raise ValueError(f"Empty chemical formula segment '{self.text}'")
        if leading != 1:
            for k in list(counts):
                counts[k] *= leading
                if counts[k] > _MAX_ATOM_COUNT:
                    raise ValueError("Atom count overflow")
        return counts

    def _read_positive_int(self, context: str) -> int:
        start = self.pos
        while self.pos < self.n and self.text[self.pos].isdigit():
            self.pos += 1
        val = int(self.text[start : self.pos], 10)
        if val <= 0 or val > _MAX_ATOM_COUNT:
            raise ValueError(f"Invalid {context} '{val}' in '{self.text}'")
        return val

    def _parse_group(self, expected_close: str | None, depth: int) -> dict[str, int]:
        if depth > _MAX_NESTING_DEPTH:
            raise ValueError(f"Bracket nesting exceeds limit {_MAX_NESTING_DEPTH} in '{self.text}'")
        counts: dict[str, int] = {}
        while self.pos < self.n:
            ch = self.text[self.pos]
            if ch in _OPEN_TO_CLOSE:
                self.pos += 1
                sub = self._parse_group(expected_close=_OPEN_TO_CLOSE[ch], depth=depth + 1)
                if not sub:
                    raise ValueError(f"Empty bracketed group in '{self.text}'")
                mult = 1
                if self.pos < self.n and self.text[self.pos].isdigit():
                    mult = self._read_positive_int("group subscript")
                for elem, cnt in sub.items():
                    new_cnt = counts.get(elem, 0) + cnt * mult
                    if new_cnt > _MAX_ATOM_COUNT:
                        raise ValueError("Atom count overflow")
                    counts[elem] = new_cnt
            elif ch in _CLOSE_BRACKETS:
                if expected_close is None or ch != expected_close:
                    raise ValueError(
                        f"Mismatched closing bracket '{ch}' at index {self.pos} in '{self.text}'"
                    )
                self.pos += 1
                return counts
            elif "A" <= ch <= "Z":
                start = self.pos
                self.pos += 1
                if self.pos < self.n and "a" <= self.text[self.pos] <= "z":
                    self.pos += 1
                sym = self.text[start : self.pos]
                if sym not in ELEMENTS:
                    raise ValueError(f"Unknown chemical element symbol '{sym}' in '{self.text}'")
                mult = 1
                if self.pos < self.n and self.text[self.pos].isdigit():
                    mult = self._read_positive_int("element subscript")
                new_cnt = counts.get(sym, 0) + mult
                if new_cnt > _MAX_ATOM_COUNT:
                    raise ValueError("Atom count overflow")
                counts[sym] = new_cnt
            else:
                raise ValueError(
                    f"Unexpected character '{ch}' at index {self.pos} in '{self.text}'"
                )

        if expected_close is not None:
            raise ValueError(f"Unclosed bracket expecting '{expected_close}' in '{self.text}'")
        return counts


def parse_chemical_formula(formula: str) -> dict[str, Any]:
    """Parse chemical formula (nested groups, hydrates, ions, e-) using IUPAC 118-element table."""
    if not isinstance(formula, str):
        raise ValueError(f"Formula must be a string, got {type(formula).__name__}")
    body, charge, phase_tag, is_electron = _extract_charge_and_body(formula)

    if is_electron:
        molar_mass = CODATA["m_e_g_mol"]
        return {
            "formula": formula.strip(),
            "elements": {},
            "charge": charge,
            "phase": phase_tag,
            "is_electron": True,
            "total_atoms": 0,
            "molar_mass_g_mol": molar_mass,
            "element_details": {},
            "mass_percent": {},
            "empirical_formula": "e-" if charge < 0 else "e+",
            "hydrate_moieties": [],
        }

    if not body:
        raise ValueError(f"Formula '{formula}' has no chemical composition")

    parts = _HYDRATE_SPLIT_RE.split(body)
    if any(not p for p in parts):
        raise ValueError(f"Empty hydrate/adduct segment in formula '{formula}'")

    total_elements: dict[str, int] = {}
    moieties: list[dict[str, Any]] = []
    for part in parts:
        parser = _FormulaParser(part)
        part_counts = parser.parse_moiety()
        moieties.append({"segment": part, "elements": part_counts})
        for elem, cnt in part_counts.items():
            total_elements[elem] = total_elements.get(elem, 0) + cnt
            if total_elements[elem] > _MAX_ATOM_COUNT:
                raise ValueError("Atom count overflow across hydrate segments")

    # Sort elements in Hill order (C, H, then alphabetical; or alphabetical if no C)
    if "C" in total_elements:
        ordered_syms = (["C"] + (["H"] if "H" in total_elements else [])
                        + sorted(e for e in total_elements if e not in ("C", "H")))
    else:
        ordered_syms = sorted(total_elements)
    ordered_elements = {e: total_elements[e] for e in ordered_syms}

    # Exact molar mass (adjusting for electron mass if charged is negligible for standard
    # atomic weights, which are defined for neutral atoms; keep standard IUPAC atomic sum)
    molar_mass = sum(ELEMENTS[e]["atomic_weight"] * cnt for e, cnt in ordered_elements.items())

    element_details: dict[str, dict[str, Any]] = {}
    mass_percent: dict[str, float] = {}
    for e, cnt in ordered_elements.items():
        info = ELEMENTS[e]
        contrib = info["atomic_weight"] * cnt
        pct = 100.0 * contrib / molar_mass if molar_mass > 0.0 else 0.0
        mass_percent[e] = pct
        element_details[e] = {
            "atomic_number": info["atomic_number"],
            "name": info["name"],
            "count": cnt,
            "atomic_weight_g_mol": info["atomic_weight"],
            "mass_contribution_g_mol": contrib,
            "mass_percent": pct,
        }

    # Empirical formula (GCD reduction of subscripts)
    g = reduce(math.gcd, ordered_elements.values())
    emp_parts = [f"{e}{'' if ordered_elements[e] // g == 1 else ordered_elements[e] // g}" for e in ordered_syms]
    empirical_formula = "".join(emp_parts)

    return {
        "formula": formula.strip(),
        "elements": ordered_elements,
        "charge": charge,
        "phase": phase_tag,
        "is_electron": False,
        "total_atoms": int(sum(ordered_elements.values())),
        "molar_mass_g_mol": molar_mass,
        "element_details": element_details,
        "mass_percent": mass_percent,
        "mass_percent_sum": sum(mass_percent.values()),
        "empirical_formula": empirical_formula,
        "hydrate_moieties": moieties,
    }


def _split_reaction_side(side_str: str) -> list[str]:
    """Split one side of a chemical equation into species tokens, preserving ionic '+' charges."""
    s = side_str.strip()
    if not s:
        raise ValueError("Empty side in chemical equation")
    s = s.replace("\u2212", "-").replace("\u2013", "-")

    species: list[str] = []
    buf: list[str] = []
    depth = 0
    n = len(s)
    i = 0

    while i < n:
        ch = s[i]
        if ch in "([{":
            depth += 1
            buf.append(ch)
            i += 1
            continue
        if ch in ")]}":
            depth = max(0, depth - 1)
            buf.append(ch)
            i += 1
            continue

        if ch == "+" and depth == 0:
            # Determine if '+' is a species separator vs an ionic charge sign.
            prev_nonspace = ""
            for c in reversed(buf):
                if not c.isspace():
                    prev_nonspace = c
                    break
            preceded_by_ws = bool(buf) and buf[-1].isspace()

            # Look ahead past optional whitespace
            j = i + 1
            while j < n and s[j].isspace():
                j += 1
            rest = s[j:]

            # Never a separator if nothing follows, or right after '^', or followed by another '+',
            # or followed by a phase tag like (aq)/(s)/(l)/(g).
            is_phase_ahead = bool(re.match(r"^\((?:aq|s|l|g)\)(?:\s|$|\+)", rest))
            starts_new_species = False
            if rest and not is_phase_ahead and prev_nonspace != "^":
                if rest[0] == "+":
                    # e.g., "Fe2+ + H+" or "Fe2++H+" -> first '+' is charge, NOT separator
                    starts_new_species = False
                elif re.match(r"^(?:[A-Z]|[\(\[\{]|e[-^]|\d+\s*(?:[A-Z\(\[\{]|e[-^]))", rest):
                    # Looks like start of a new species (with optional leading coeff)
                    # Check it's not a charge like "Fe+2" (where digit is followed by ws/end/+)
                    starts_new_species = True
                elif preceded_by_ws and not re.match(r"^\d+(?:\s|$|\+)", rest):
                    starts_new_species = True

            if starts_new_species and prev_nonspace:
                tok = "".join(buf).strip()
                if not tok:
                    raise ValueError(f"Empty species before '+' in '{side_str}'")
                species.append(tok)
                buf = []
                i += 1
                continue

        buf.append(ch)
        i += 1

    last_tok = "".join(buf).strip()
    if not last_tok:
        raise ValueError(f"Trailing '+' with missing species in '{side_str}'")
    species.append(last_tok)
    return species


def _strip_leading_stoich_coeff(species_tok: str) -> str:
    """Strip an optional leading integer stoichiometric coefficient like '2 H2O' or '2H2O'."""
    s = species_tok.strip()
    m = re.match(r"^(\d+)\s+(.+)$", s)
    if m:
        return m.group(2).strip()
    m2 = re.match(r"^(\d+)([A-Z\(\[\{].*|e[-^].*)$", s)
    if m2:
        return m2.group(2).strip()
    return s


def _split_equation_sides(equation: str) -> tuple[list[str], list[str]]:
    if not isinstance(equation, str) or not equation.strip():
        raise ValueError("Equation must be a non-empty string")
    if len(equation) > _MAX_EQUATION_LEN:
        raise ValueError(f"Equation exceeds max length {_MAX_EQUATION_LEN}")

    # Split on standard reaction arrows (ordered longest first)
    arrow_re = re.compile(r"<=>|<->|-->|==>|->|=>|⟶|→|⇌|=")
    matches = list(arrow_re.finditer(equation))
    if len(matches) != 1:
        raise ValueError(
            f"Equation must contain exactly one reaction arrow ('->', '=', '=>', '→', '⇌'), found {len(matches)}"
        )
    m = matches[0]
    lhs_raw = equation[: m.start()].strip()
    rhs_raw = equation[m.end() :].strip()
    if not lhs_raw or not rhs_raw:
        raise ValueError("Both reactant and product sides of equation must be non-empty")

    reactants = [_strip_leading_stoich_coeff(t) for t in _split_reaction_side(lhs_raw)]
    products = [_strip_leading_stoich_coeff(t) for t in _split_reaction_side(rhs_raw)]
    return reactants, products


def _rref_fraction(matrix: list[list[Fraction]]) -> tuple[list[list[Fraction]], list[int]]:
    """Exact Reduced Row Echelon Form over Q using Python's fractions.Fraction."""
    if not matrix or not matrix[0]:
        return [], []
    m = len(matrix)
    n = len(matrix[0])
    A = [row[:] for row in matrix]
    pivot_cols: list[int] = []
    r = 0
    for c in range(n):
        if r >= m:
            break
        piv = None
        for i in range(r, m):
            if A[i][c] != 0:
                piv = i
                break
        if piv is None:
            continue
        if piv != r:
            A[r], A[piv] = A[piv], A[r]
        pv = A[r][c]
        if pv != 1:
            A[r] = [v / pv for v in A[r]]
        for i in range(m):
            if i != r and A[i][c] != 0:
                factor = A[i][c]
                A[i] = [A[i][j] - factor * A[r][j] for j in range(n)]
        pivot_cols.append(c)
        r += 1
    return A, pivot_cols


def _nullspace_basis_exact(matrix: list[list[Fraction]]) -> list[list[int]]:
    """Compute exact primitive integer nullspace basis vectors of a Fraction matrix."""
    if not matrix or not matrix[0]:
        return []
    n_cols = len(matrix[0])
    rref, pivot_cols = _rref_fraction(matrix)
    pivot_set = set(pivot_cols)
    free_cols = [c for c in range(n_cols) if c not in pivot_set]

    basis: list[list[int]] = []
    for fc in free_cols:
        vec = [Fraction(0)] * n_cols
        vec[fc] = Fraction(1)
        for row_idx, pc in enumerate(pivot_cols):
            vec[pc] = -rref[row_idx][fc]

        # Clear denominators using exact LCM
        lcm_den = 1
        for v in vec:
            lcm_den = math.lcm(lcm_den, v.denominator)
        int_vec = [int(v * lcm_den) for v in vec]

        # Reduce by GCD
        nonzero = [abs(x) for x in int_vec if x != 0]
        g = reduce(math.gcd, nonzero) if nonzero else 1
        int_vec = [x // g for x in int_vec]

        # Canonical sign: first nonzero entry positive
        for x in int_vec:
            if x != 0:
                if x < 0:
                    int_vec = [-y for y in int_vec]
                break
        basis.append(int_vec)
    return basis


def _format_balanced_side(species: list[str], coeffs: list[int]) -> str:
    parts = [f"{c} {sp}" if c != 1 else sp for sp, c in zip(species, coeffs)]
    return " + ".join(parts)


def balance_chemical_equation(
    equation: str | None = None,
    reactants: list[str] | None = None,
    products: list[str] | None = None,
) -> dict[str, Any]:
    """Balance any chemical or ionic redox equation via exact Fraction RREF nullspace."""
    if equation is not None:
        r_list, p_list = _split_equation_sides(equation)
    elif reactants is not None and products is not None:
        if not isinstance(reactants, list) or not isinstance(products, list):
            raise ValueError("'reactants' and 'products' must be lists of formula strings")
        r_list = [_strip_leading_stoich_coeff(str(x)) for x in reactants]
        p_list = [_strip_leading_stoich_coeff(str(x)) for x in products]
    else:
        raise ValueError("Provide either 'equation' string or both 'reactants' and 'products' lists")

    if not r_list or not p_list:
        raise ValueError("Both reactants and products must be non-empty")
    n_r, n_p = len(r_list), len(p_list)
    n_tot = n_r + n_p
    if n_tot > _MAX_SPECIES_COUNT:
        raise ValueError(f"Total species count {n_tot} exceeds limit {_MAX_SPECIES_COUNT}")

    parsed_r = [parse_chemical_formula(sp) for sp in r_list]
    parsed_p = [parse_chemical_formula(sp) for sp in p_list]

    # Guard against duplicate species on the same side
    r_keys = [(tuple(sorted(d["elements"].items())), d["charge"]) for d in parsed_r]
    p_keys = [(tuple(sorted(d["elements"].items())), d["charge"]) for d in parsed_p]
    if len(set(r_keys)) != len(r_keys):
        raise ValueError("Duplicate chemical species on reactant side")
    if len(set(p_keys)) != len(p_keys):
        raise ValueError("Duplicate chemical species on product side")

    all_elems = sorted(
        {e for d in (parsed_r + parsed_p) for e in d["elements"]}
    )
    has_charge = any(d["charge"] != 0 for d in (parsed_r + parsed_p))

    # Build exact Fraction conservation matrix M * c = 0
    rows: list[list[Fraction]] = []
    for elem in all_elems:
        row = [Fraction(d["elements"].get(elem, 0)) for d in parsed_r] + [
            Fraction(-d["elements"].get(elem, 0)) for d in parsed_p
        ]
        rows.append(row)
    if has_charge:
        charge_row = [Fraction(d["charge"]) for d in parsed_r] + [
            Fraction(-d["charge"]) for d in parsed_p
        ]
        rows.append(charge_row)

    if not rows:
        raise ValueError("Equation contains no elements or charges to balance")

    basis = _nullspace_basis_exact(rows)
    null_dim = len(basis)
    if null_dim == 0:
        return {
            "ok": False,
            "error": (
                "Equation cannot be balanced (trivial nullspace: check for missing/unmatched "
                "elements or unbalanced charge states)"
            ),
            "reactants": r_list,
            "products": p_list,
        }

    if null_dim == 1:
        coeffs = basis[0]
        if all(c < 0 for c in coeffs):
            coeffs = [-c for c in coeffs]
        if not all(c > 0 for c in coeffs):
            bad = [
                f"{sp} (coeff={c})"
                for sp, c in zip(r_list + p_list, coeffs)
                if c <= 0
            ]
            return {
                "ok": False,
                "error": (
                    "Equation has no strictly positive stoichiometric solution; "
                    f"non-positive coefficients for: {', '.join(bad)}"
                ),
                "nullspace_basis": basis,
                "reactants": r_list,
                "products": p_list,
            }
        unique = True
    else:
        # Multi-dimensional nullspace: try simple positive integer combination of basis vectors
        unique = False
        coeffs = None
        # Attempt small positive combinations or sum of oriented basis vectors
        oriented = [v if sum(v) >= 0 else [-x for x in v] for v in basis]
        cand = [sum(v[i] for v in oriented) for i in range(n_tot)]
        if all(c > 0 for c in cand):
            g = reduce(math.gcd, cand)
            coeffs = [c // g for c in cand]
        elif null_dim == 2:
            # Search small integer pairs (a, b) for an all-positive solution
            found = None
            for a in range(-10, 11):
                for b in range(-10, 11):
                    if a == 0 and b == 0:
                        continue
                    trial = [a * basis[0][i] + b * basis[1][i] for i in range(n_tot)]
                    if all(c > 0 for c in trial):
                        g = reduce(math.gcd, trial)
                        found = [c // g for c in trial]
                        break
                if found is not None:
                    break
            coeffs = found
        if coeffs is None:
            return {
                "ok": False,
                "error": (
                    f"Underdetermined equation (nullspace dimension {null_dim}) with no simple "
                    "positive integer solution found"
                ),
                "unique": False,
                "nullspace_dimension": null_dim,
                "nullspace_basis": basis,
                "reactants": r_list,
                "products": p_list,
            }

    r_coeffs = coeffs[:n_r]
    p_coeffs = coeffs[n_r:]
    overall_gcd = reduce(math.gcd, coeffs)

    # Mandatory independent exact atom + charge conservation audit
    elem_balance: dict[str, dict[str, int]] = {}
    atoms_balanced = True
    for elem in all_elems:
        lhs_cnt = sum(c * d["elements"].get(elem, 0) for c, d in zip(r_coeffs, parsed_r))
        rhs_cnt = sum(c * d["elements"].get(elem, 0) for c, d in zip(p_coeffs, parsed_p))
        resid = lhs_cnt - rhs_cnt
        if resid != 0:
            atoms_balanced = False
        elem_balance[elem] = {"lhs": lhs_cnt, "rhs": rhs_cnt, "residual": resid}

    lhs_charge = sum(c * d["charge"] for c, d in zip(r_coeffs, parsed_r))
    rhs_charge = sum(c * d["charge"] for c, d in zip(p_coeffs, parsed_p))
    charge_resid = lhs_charge - rhs_charge
    charge_balanced = charge_resid == 0

    balanced_str = f"{_format_balanced_side(r_list, r_coeffs)} -> {_format_balanced_side(p_list, p_coeffs)}"

    return {
        "ok": bool(atoms_balanced and charge_balanced and overall_gcd == 1),
        "balanced_equation": balanced_str,
        "reactants": r_list,
        "products": p_list,
        "reactant_coefficients": r_coeffs,
        "product_coefficients": p_coeffs,
        "coefficients": coeffs,
        "reactant_stoichiometry": {sp: c for sp, c in zip(r_list, r_coeffs)},
        "product_stoichiometry": {sp: c for sp, c in zip(p_list, p_coeffs)},
        "unique": unique,
        "nullspace_dimension": null_dim,
        "nullspace_basis": basis,
        "is_ionic_or_redox": has_charge,
        "verification": {
            "atoms_balanced": atoms_balanced,
            "charge_balanced": charge_balanced,
            "all_positive": all(c > 0 for c in coeffs),
            "gcd": overall_gcd,
            "element_balance": elem_balance,
            "charge_balance": {
                "lhs": lhs_charge,
                "rhs": rhs_charge,
                "residual": charge_resid,
            },
        },
        "molar_masses_g_mol": {
            **{sp: d["molar_mass_g_mol"] for sp, d in zip(r_list, parsed_r)},
            **{sp: d["molar_mass_g_mol"] for sp, d in zip(p_list, parsed_p)},
        },
    }


def _extract_moles_and_mass(spec: Any, molar_mass: float, label: str) -> tuple[float, float]:
    """Convert a reactant/product amount spec ({mass_g} | {moles} | {volume_L/volume_mL, molarity_M}) to (moles, mass_g)."""
    if isinstance(spec, (int, float)) and not isinstance(spec, bool):
        mass_g = _as_nonneg_float(spec, f"{label}.mass_g")
        moles = mass_g / molar_mass if molar_mass > 0.0 else 0.0
        return moles, mass_g
    if not isinstance(spec, dict):
        raise ValueError(f"Amount specification for '{label}' must be a dict or mass_g number")

    if "moles" in spec and spec["moles"] is not None:
        moles = _as_nonneg_float(spec["moles"], f"{label}.moles")
        return moles, moles * molar_mass
    if "mass_g" in spec and spec["mass_g"] is not None:
        mass_g = _as_nonneg_float(spec["mass_g"], f"{label}.mass_g")
        if molar_mass <= 0.0:
            raise ValueError(f"Cannot convert mass_g to moles for massless species '{label}'")
        return mass_g / molar_mass, mass_g
    if "mass_kg" in spec and spec["mass_kg"] is not None:
        mass_g = _as_nonneg_float(spec["mass_kg"], f"{label}.mass_kg") * 1000.0
        return mass_g / molar_mass, mass_g
    if "molarity_M" in spec and spec["molarity_M"] is not None:
        M = _as_nonneg_float(spec["molarity_M"], f"{label}.molarity_M")
        if "volume_L" in spec and spec["volume_L"] is not None:
            V_L = _as_nonneg_float(spec["volume_L"], f"{label}.volume_L")
        elif "volume_mL" in spec and spec["volume_mL"] is not None:
            V_L = _as_nonneg_float(spec["volume_mL"], f"{label}.volume_mL") / 1000.0
        else:
            raise ValueError(f"Provide 'volume_L' or 'volume_mL' with 'molarity_M' for '{label}'")
        moles = M * V_L
        return moles, moles * molar_mass
    raise ValueError(
        f"Amount spec for '{label}' must contain 'mass_g', 'mass_kg', 'moles', or ('molarity_M' + 'volume_L'/'volume_mL')"
    )


def _solve_limiting_reagent(params: dict[str, Any]) -> dict[str, Any]:
    bal = balance_chemical_equation(
        equation=params.get("equation"),
        reactants=params.get("reactants"),
        products=params.get("products"),
    )
    if not bal.get("ok"):
        return bal

    raw_amounts = params.get("reactant_amounts", params.get("amounts"))
    if raw_amounts is None:
        raise ValueError("Missing required parameter 'reactant_amounts'")

    # Normalize reactant_amounts into dict[formula_str, spec]
    amounts_map: dict[str, Any] = {}
    if isinstance(raw_amounts, dict):
        for k, v in raw_amounts.items():
            amounts_map[str(k).strip()] = v
    elif isinstance(raw_amounts, list):
        for item in raw_amounts:
            if not isinstance(item, dict) or "formula" not in item:
                raise ValueError("Each entry in list 'reactant_amounts' must be a dict with 'formula'")
            amounts_map[str(item["formula"]).strip()] = item
    else:
        raise ValueError("'reactant_amounts' must be a dict or list of dicts")

    r_list: list[str] = bal["reactants"]
    p_list: list[str] = bal["products"]
    r_coeffs: list[int] = bal["reactant_coefficients"]
    p_coeffs: list[int] = bal["product_coefficients"]
    molar_masses: dict[str, float] = bal["molar_masses_g_mol"]

    # Match reactant names either literally or by canonical (elements, charge) signature
    def _sig(formula_s: str) -> tuple[tuple[tuple[str, int], ...], int]:
        d = parse_chemical_formula(formula_s)
        return (tuple(sorted(d["elements"].items())), int(d["charge"]))

    r_sig_to_name = {_sig(sp): sp for sp in r_list}
    p_sig_to_name = {_sig(sp): sp for sp in p_list}

    matched_reactants: dict[str, tuple[float, float]] = {}
    for raw_k, spec in amounts_map.items():
        if raw_k in molar_masses and raw_k in r_list:
            canonical = raw_k
        else:
            sg = _sig(raw_k)
            if sg not in r_sig_to_name:
                raise ValueError(f"Reactant '{raw_k}' in reactant_amounts is not in equation reactants {r_list}")
            canonical = r_sig_to_name[sg]
        matched_reactants[canonical] = _extract_moles_and_mass(spec, molar_masses[canonical], canonical)

    if not matched_reactants:
        raise ValueError("At least one reactant amount must be specified")

    # Compute reaction extent xi_i = n_i0 / nu_i for every provided reactant
    extents: dict[str, float] = {}
    for sp, nu in zip(r_list, r_coeffs):
        if sp in matched_reactants:
            n0, _ = matched_reactants[sp]
            extents[sp] = n0 / float(nu)

    xi_max = min(extents.values())
    tol = 1e-12 * max(1.0, xi_max)
    limiting = [sp for sp, xi in extents.items() if abs(xi - xi_max) <= tol]

    reactant_report: dict[str, dict[str, Any]] = {}
    total_mass_consumed = 0.0
    for sp, nu in zip(r_list, r_coeffs):
        M = molar_masses[sp]
        moles_consumed = nu * xi_max
        mass_consumed = moles_consumed * M
        total_mass_consumed += mass_consumed
        if sp in matched_reactants:
            n0, m0 = matched_reactants[sp]
            excess_moles = max(0.0, n0 - moles_consumed)
            if excess_moles <= 1e-13 * max(1.0, n0):
                excess_moles = 0.0
            excess_mass = excess_moles * M
            reactant_report[sp] = {
                "stoich_coeff": nu,
                "molar_mass_g_mol": M,
                "initial_moles": n0,
                "initial_mass_g": m0,
                "moles_consumed": moles_consumed,
                "mass_consumed_g": mass_consumed,
                "excess_moles_remaining": excess_moles,
                "excess_mass_remaining_g": excess_mass,
                "is_limiting": sp in limiting,
                "assumed_in_excess": False,
            }
        else:
            reactant_report[sp] = {
                "stoich_coeff": nu,
                "molar_mass_g_mol": M,
                "initial_moles": None,
                "initial_mass_g": None,
                "moles_consumed": moles_consumed,
                "mass_consumed_g": mass_consumed,
                "excess_moles_remaining": None,
                "excess_mass_remaining_g": None,
                "is_limiting": False,
                "assumed_in_excess": True,
            }

    # Parse optional actual_yield input
    actual_yield_map: dict[str, tuple[float, float]] = {}
    raw_actual = params.get("actual_yield")
    if isinstance(raw_actual, dict):
        if "formula" in raw_actual:
            fk = str(raw_actual["formula"]).strip()
            canonical_p = fk if fk in p_list else p_sig_to_name.get(_sig(fk), "")
            if not canonical_p:
                raise ValueError(f"Actual yield species '{fk}' is not in equation products {p_list}")
            actual_yield_map[canonical_p] = _extract_moles_and_mass(
                raw_actual, molar_masses[canonical_p], canonical_p
            )
        else:
            for fk, spec in raw_actual.items():
                fks = str(fk).strip()
                canonical_p = fks if fks in p_list else p_sig_to_name.get(_sig(fks), "")
                if not canonical_p:
                    raise ValueError(f"Actual yield species '{fks}' is not in equation products {p_list}")
                actual_yield_map[canonical_p] = _extract_moles_and_mass(
                    spec, molar_masses[canonical_p], canonical_p
                )
    elif "actual_yield_g" in params and params["actual_yield_g"] is not None:
        target = str(params.get("target_product", p_list[0])).strip()
        canonical_p = target if target in p_list else p_sig_to_name.get(_sig(target), "")
        if not canonical_p:
            raise ValueError(f"Target product '{target}' is not in equation products {p_list}")
        actual_yield_map[canonical_p] = _extract_moles_and_mass(
            {"mass_g": params["actual_yield_g"]}, molar_masses[canonical_p], canonical_p
        )

    product_report: dict[str, dict[str, Any]] = {}
    total_mass_produced = 0.0
    for sp, nu in zip(p_list, p_coeffs):
        M = molar_masses[sp]
        theo_moles = nu * xi_max
        theo_mass = theo_moles * M
        total_mass_produced += theo_mass
        entry: dict[str, Any] = {
            "stoich_coeff": nu,
            "molar_mass_g_mol": M,
            "theoretical_yield_moles": theo_moles,
            "theoretical_yield_mass_g": theo_mass,
        }
        if sp in actual_yield_map:
            act_moles, act_mass = actual_yield_map[sp]
            pct = (100.0 * act_moles / theo_moles) if theo_moles > 0.0 else None
            entry["actual_yield_moles"] = act_moles
            entry["actual_yield_mass_g"] = act_mass
            entry["percent_yield"] = pct
            if pct is not None and pct > 100.0 + 1e-9:
                entry["warning"] = "Actual yield exceeds theoretical yield (>100%); check purity or measurement"
        product_report[sp] = entry

    mass_resid = abs(total_mass_consumed - total_mass_produced)
    return {
        "ok": True,
        "balanced_equation": bal["balanced_equation"],
        "verification": bal["verification"],
        "reaction_extent_mol": xi_max,
        "limiting_reagents": limiting,
        "limiting_reagent": limiting[0] if len(limiting) == 1 else limiting,
        "stoichiometric_equivalence_tie": len(limiting) > 1,
        "reactants": reactant_report,
        "products": product_report,
        "mass_conservation": {
            "total_reactant_mass_consumed_g": total_mass_consumed,
            "total_product_theoretical_mass_g": total_mass_produced,
            "residual_g": mass_resid,
            "conserved": mass_resid <= 1e-9 * max(1.0, total_mass_consumed),
        },
    }


def solve_stoichiometry_and_balancer(params: dict[str, Any]) -> dict[str, Any]:
    op = str(params.get("op", "")).lower().strip()
    if not op:
        if "reactant_amounts" in params or "amounts" in params:
            op = "limiting_reagent"
        elif "equation" in params or ("reactants" in params and "products" in params):
            op = "balance_equation"
        elif "formula" in params:
            op = "formula_analysis"
        elif "element" in params or "symbol" in params or "atomic_number" in params:
            op = "element_info"

    if op in ("formula_analysis", "formula", "parse_formula", "molar_mass", "composition"):
        formula = params.get("formula")
        if not isinstance(formula, str) or not formula.strip():
            return {"ok": False, "error": "Missing required string parameter 'formula'"}
        res = parse_chemical_formula(formula)
        return {"ok": True, **res}

    if op in ("balance_equation", "balance", "redox", "balance_redox"):
        return balance_chemical_equation(
            equation=params.get("equation"),
            reactants=params.get("reactants"),
            products=params.get("products"),
        )

    if op in ("limiting_reagent", "stoichiometry", "yield", "theoretical_yield"):
        return _solve_limiting_reagent(params)

    if op in ("element_info", "element", "periodic_table"):
        if "atomic_number" in params and params["atomic_number"] is not None:
            z = _as_strict_int(params["atomic_number"], "atomic_number")
            if z not in ATOMIC_NUMBER_TO_SYMBOL:
                return {"ok": False, "error": f"Atomic number Z={z} out of IUPAC range 1..118"}
            sym = ATOMIC_NUMBER_TO_SYMBOL[z]
            return {"ok": True, "element": dict(ELEMENTS[sym]), "total_elements_in_table": len(ELEMENTS)}
        sym_raw = str(params.get("symbol", params.get("element", ""))).strip()
        if sym_raw in ELEMENTS:
            return {"ok": True, "element": dict(ELEMENTS[sym_raw]), "total_elements_in_table": len(ELEMENTS)}
        # Case-insensitive lookup by symbol or name
        low = sym_raw.lower()
        for sym, info in ELEMENTS.items():
            if sym.lower() == low or info["name"].lower() == low:
                return {"ok": True, "element": dict(info), "total_elements_in_table": len(ELEMENTS)}
        return {"ok": False, "error": f"Unknown IUPAC element '{sym_raw}'"}

    return {
        "ok": False,
        "error": (
            f"Unknown stoichiometry_and_balancer op '{op}'; use formula_analysis, "
            "balance_equation, limiting_reagent, or element_info"
        ),
    }


# ===========================================================================
# MODE 2: EQUILIBRIUM, ELECTROCHEMISTRY & REAL-GAS THERMODYNAMICS
# ===========================================================================
def _log_sum_exp(vals: list[float]) -> float:
    m = max(vals)
    return m + math.log(sum(math.exp(v - m) for v in vals))


def _polyprotic_alphas(ln_h: float, ln_betas: list[float]) -> list[float]:
    """Compute exact ionization fractions alpha_0..alpha_n in log-space (overflow-free)."""
    n = len(ln_betas) - 1
    log_w = [ln_betas[k] + (n - k) * ln_h for k in range(n + 1)]
    lse = _log_sum_exp(log_w)
    return [math.exp(lw - lse) for lw in log_w]


def _extract_k_list(entry: dict[str, Any], is_base: bool) -> list[float]:
    """Extract stepwise Ka (or Kb) list from flexible keys (ka/pka/kas/pkas or kb/pkb/kbs/pkbs)."""
    if is_base:
        k_single, pk_single, k_list_key, pk_list_key = "kb", "pkb", "kbs", "pkbs"
    else:
        k_single, pk_single, k_list_key, pk_list_key = "ka", "pka", "kas", "pkas"

    ks: list[float] = []
    if k_list_key in entry and entry[k_list_key] is not None:
        raw = entry[k_list_key]
        if not isinstance(raw, list) or not raw:
            raise ValueError(f"'{k_list_key}' must be a non-empty list")
        ks = [_as_positive_float(v, f"{k_list_key}[{i}]") for i, v in enumerate(raw)]
    elif pk_list_key in entry and entry[pk_list_key] is not None:
        raw = entry[pk_list_key]
        if not isinstance(raw, list) or not raw:
            raise ValueError(f"'{pk_list_key}' must be a non-empty list")
        ks = [10.0 ** (-_as_finite_float(v, f"{pk_list_key}[{i}]")) for i, v in enumerate(raw)]
    elif k_single in entry and entry[k_single] is not None:
        val = entry[k_single]
        if isinstance(val, list):
            ks = [_as_positive_float(v, f"{k_single}[{i}]") for i, v in enumerate(val)]
        else:
            ks = [_as_positive_float(val, k_single)]
    elif pk_single in entry and entry[pk_single] is not None:
        val = entry[pk_single]
        if isinstance(val, list):
            ks = [10.0 ** (-_as_finite_float(v, f"{pk_single}[{i}]")) for i, v in enumerate(val)]
        else:
            ks = [10.0 ** (-_as_finite_float(val, pk_single))]
    else:
        # Try preset lookup by name
        nm = str(entry.get("preset", entry.get("name", ""))).lower().strip()
        if nm in ACID_BASE_PRESETS:
            preset = ACID_BASE_PRESETS[nm]
            if is_base and "pkbs" in preset:
                ks = [10.0 ** (-pk) for pk in preset["pkbs"]]
            elif not is_base and "pkas" in preset:
                ks = [10.0 ** (-pk) for pk in preset["pkas"]]
        if not ks:
            raise ValueError(
                f"Weak {'base' if is_base else 'acid'} entry '{entry.get('name', '?')}' "
                f"requires '{k_single}', '{pk_single}', '{k_list_key}', or '{pk_list_key}'"
            )

    if len(ks) > _MAX_POLYPROTIC_PROTONS:
        raise ValueError(f"Number of dissociation steps exceeds cap {_MAX_POLYPROTIC_PROTONS}")
    return ks


def _solve_acid_base_ph(params: dict[str, Any]) -> dict[str, Any]:
    """Exact multi-protic acid-base & buffer pH solver via exact electroneutrality bisection."""
    Kw = _as_positive_float(params.get("Kw", params.get("kw", 1.0e-14)), "Kw")
    strong_acid_M = _as_nonneg_float(params.get("strong_acid_M", 0.0), "strong_acid_M")
    strong_base_M = _as_nonneg_float(params.get("strong_base_M", 0.0), "strong_base_M")
    inert_charge_M = _as_finite_float(params.get("inert_charge_M", 0.0), "inert_charge_M")

    # Net spectator charge: positive for strong-base cations (Na+, K+), negative for strong-acid anions (Cl-)
    c_inert_net = strong_base_M - strong_acid_M + inert_charge_M

    # Each weak family is normalized into its fully-protonated conjugate acid form H_n A^{z0}
    # with stepwise Ka_1, ..., Ka_n and analytical total concentration C.
    families: list[dict[str, Any]] = []

    def _add_weak_acid_family(entry: dict[str, Any], idx: int) -> None:
        nonlocal c_inert_net
        C = _as_nonneg_float(
            entry.get("concentration_M", entry.get("C", entry.get("c_M", 0.0))),
            f"acids[{idx}].concentration_M",
        )
        if C == 0.0:
            return
        name = str(entry.get("name", f"H_nA_{idx}")).strip() or f"H_nA_{idx}"
        kas = _extract_k_list(entry, is_base=False)
        n = len(kas)
        z0 = _as_strict_int(entry.get("charge_fully_protonated", entry.get("z0", 0)), "charge_fully_protonated")
        # salt_equivalents (or deprotonation): e.g., 1 for NaHA / CH3COONa, 2 for Na2HPO4, 3 for Na3PO4
        salt_eq = _as_finite_float(
            entry.get("salt_equivalents", entry.get("deprotonation", 0.0)),
            "salt_equivalents",
        )
        if salt_eq < 0.0 or salt_eq > n:
            raise ValueError(f"salt_equivalents {salt_eq} must be in [0, {n}] for '{name}'")
        c_inert_net += salt_eq * C

        # Conjugate base concentration shorthand: e.g. buffer with both acid_M and conjugate_base_M
        ln_betas = [0.0]
        acc = 0.0
        for ka in kas:
            acc += math.log(ka)
            ln_betas.append(acc)
        families.append({
            "name": name,
            "kind": "weak_acid",
            "concentration_M": C,
            "n_protons": n,
            "z0": z0,
            "kas": kas,
            "ln_betas": ln_betas,
            "salt_equivalents": salt_eq,
        })

    def _add_weak_base_family(entry: dict[str, Any], idx: int) -> None:
        nonlocal c_inert_net
        C = _as_nonneg_float(
            entry.get("concentration_M", entry.get("C", entry.get("c_M", 0.0))),
            f"bases[{idx}].concentration_M",
        )
        if C == 0.0:
            return
        name = str(entry.get("name", f"B_{idx}")).strip() or f"B_{idx}"
        kbs = _extract_k_list(entry, is_base=True)
        n = len(kbs)
        # Convert stepwise Kb_1..Kb_n of neutral base B into stepwise Ka_1..Ka_n of H_nB^{n+}:
        # Ka_k = Kw / Kb_{n - k + 1}
        kas = [Kw / kbs[n - 1 - k] for k in range(n)]
        z0 = _as_strict_int(entry.get("charge_fully_protonated", n), "charge_fully_protonated")
        # acid_salt_equivalents: e.g., 1 for NH4Cl (adds 1 Cl- spectator anion per mole)
        acid_salt_eq = _as_finite_float(
            entry.get("acid_salt_equivalents", entry.get("protonation", 0.0)),
            "acid_salt_equivalents",
        )
        if acid_salt_eq < 0.0 or acid_salt_eq > n:
            raise ValueError(f"acid_salt_equivalents {acid_salt_eq} must be in [0, {n}] for '{name}'")
        c_inert_net -= acid_salt_eq * C

        ln_betas = [0.0]
        acc = 0.0
        for ka in kas:
            acc += math.log(ka)
            ln_betas.append(acc)
        families.append({
            "name": name,
            "kind": "weak_base",
            "concentration_M": C,
            "n_protons": n,
            "z0": z0,
            "kas": kas,
            "kbs": kbs,
            "ln_betas": ln_betas,
            "acid_salt_equivalents": acid_salt_eq,
        })

    # Optional single-acid/base convenience parameters at top level
    if "acid_M" in params and ("ka" in params or "pka" in params or "kas" in params or "pkas" in params or "preset" in params):
        _add_weak_acid_family(
            {
                "name": params.get("name", params.get("preset", "HA")),
                "concentration_M": params["acid_M"],
                **{k: params[k] for k in ("ka", "pka", "kas", "pkas", "preset", "salt_equivalents", "charge_fully_protonated") if k in params},
            },
            0,
        )
        if "conjugate_base_M" in params and params["conjugate_base_M"] is not None:
            _add_weak_acid_family(
                {
                    "name": f"{params.get('name', 'HA')}_conj_base",
                    "concentration_M": params["conjugate_base_M"],
                    "salt_equivalents": params.get("conjugate_base_deprotonation", 1),
                    **{k: params[k] for k in ("ka", "pka", "kas", "pkas", "preset", "charge_fully_protonated") if k in params},
                },
                1,
            )

    if "base_M" in params and ("kb" in params or "pkb" in params or "kbs" in params or "pkbs" in params or "preset" in params):
        _add_weak_base_family(
            {
                "name": params.get("name", params.get("preset", "B")),
                "concentration_M": params["base_M"],
                **{k: params[k] for k in ("kb", "pkb", "kbs", "pkbs", "preset", "acid_salt_equivalents") if k in params},
            },
            0,
        )

    for i, a in enumerate(params.get("acids", []) or []):
        if not isinstance(a, dict):
            raise ValueError(f"acids[{i}] must be a dict")
        _add_weak_acid_family(a, i)

    for i, b in enumerate(params.get("bases", []) or []):
        if not isinstance(b, dict):
            raise ValueError(f"bases[{i}] must be a dict")
        _add_weak_base_family(b, i)

    for i, sp in enumerate(params.get("species", []) or []):
        if not isinstance(sp, dict):
            raise ValueError(f"species[{i}] must be a dict")
        kind = str(sp.get("kind", sp.get("type", ""))).lower().strip()
        C = _as_nonneg_float(sp.get("concentration_M", sp.get("C", 0.0)), f"species[{i}].concentration_M")
        if kind == "strong_acid":
            eq = _as_positive_float(sp.get("equivalents", sp.get("protons", 1.0)), f"species[{i}].equivalents")
            c_inert_net -= eq * C
        elif kind == "strong_base":
            eq = _as_positive_float(sp.get("equivalents", sp.get("hydroxides", 1.0)), f"species[{i}].equivalents")
            c_inert_net += eq * C
        elif kind in ("weak_acid", "acid", "polyprotic_acid", "salt", "conjugate_base", "amphiprotic_salt"):
            if kind == "conjugate_base" and "salt_equivalents" not in sp and "deprotonation" not in sp:
                sp = {**sp, "salt_equivalents": 1}
            _add_weak_acid_family(sp, i)
        elif kind in ("weak_base", "base", "conjugate_acid"):
            if kind == "conjugate_acid" and "acid_salt_equivalents" not in sp and "protonation" not in sp:
                sp = {**sp, "acid_salt_equivalents": 1}
            _add_weak_base_family(sp, i)
        else:
            raise ValueError(
                f"Unknown species kind '{kind}'; use strong_acid, strong_base, weak_acid, weak_base, conjugate_base, or conjugate_acid"
            )

    if len(families) > _MAX_ACID_BASE_SPECIES:
        raise ValueError(f"Number of weak acid/base families exceeds limit {_MAX_ACID_BASE_SPECIES}")

    # Net charge balance function Q(pH): strictly DECREASING in pH!
    # Q(h) = [H+] - [OH-] + c_inert_net + sum_j C_j * sum_k (z0_j - k) * alpha_{j,k}(h)
    ln10 = math.log(10.0)

    def net_charge(ph: float) -> float:
        ln_h = -ph * ln10
        h = math.exp(ln_h)
        oh = Kw / h
        q = h - oh + c_inert_net
        for fam in families:
            alphas = _polyprotic_alphas(ln_h, fam["ln_betas"])
            z0 = fam["z0"]
            avg_q = sum((z0 - k) * a for k, a in enumerate(alphas))
            q += fam["concentration_M"] * avg_q
        return q

    # Bracket root reliably (expanding automatically if extreme concentration/Kw)
    lo, hi = -3.0, 17.0
    for _ in range(20):
        if net_charge(lo) > 0.0:
            break
        lo -= 4.0
    for _ in range(20):
        if net_charge(hi) < 0.0:
            break
        hi += 4.0

    q_lo = net_charge(lo)
    q_hi = net_charge(hi)
    if not (q_lo >= 0.0 and q_hi <= 0.0):
        return {
            "ok": False,
            "error": f"Failed to bracket electroneutrality root: Q({lo})={q_lo}, Q({hi})={q_hi}",
        }

    # Monotonic bisection to full IEEE-754 double precision
    for _ in range(120):
        mid = 0.5 * (lo + hi)
        if hi - lo <= 1e-15 * max(1.0, abs(mid)):
            break
        q_mid = net_charge(mid)
        if q_mid == 0.0:
            lo = hi = mid
            break
        if q_mid > 0.0:
            lo = mid
        else:
            hi = mid

    ph = 0.5 * (lo + hi)
    ln_h = -ph * ln10
    h_conc = math.exp(ln_h)
    oh_conc = Kw / h_conc
    pkw = -math.log10(Kw)
    poh = pkw - ph

    # Compute full speciation, Van Slyke buffer capacity, and independent charge-balance audit
    pos_charge = h_conc + (c_inert_net if c_inert_net > 0.0 else 0.0)
    neg_charge = oh_conc + (-c_inert_net if c_inert_net < 0.0 else 0.0)
    buffer_cap_inner = h_conc + oh_conc
    speciation: list[dict[str, Any]] = []
    max_mass_err = 0.0

    for fam in families:
        alphas = _polyprotic_alphas(ln_h, fam["ln_betas"])
        C = fam["concentration_M"]
        z0 = fam["z0"]
        concs = [C * a for a in alphas]
        max_mass_err = max(max_mass_err, abs(sum(concs) - C))
        k_bar = sum(k * a for k, a in enumerate(alphas))
        k_var = sum(((k - k_bar) ** 2) * a for k, a in enumerate(alphas))
        buffer_cap_inner += C * k_var

        species_breakdown = []
        for k, (a, conc) in enumerate(zip(alphas, concs)):
            chg = z0 - k
            if chg > 0:
                pos_charge += chg * conc
            elif chg < 0:
                neg_charge += (-chg) * conc
            species_breakdown.append({
                "protons_lost": k,
                "charge": chg,
                "alpha": a,
                "concentration_M": conc,
            })

        speciation.append({
            "name": fam["name"],
            "kind": fam["kind"],
            "total_concentration_M": C,
            "average_protons_lost": k_bar,
            "forms": species_breakdown,
        })

    buffer_capacity = ln10 * buffer_cap_inner
    charge_resid = pos_charge - neg_charge
    charge_scale = max(pos_charge, neg_charge, 1e-30)
    rel_charge_err = abs(charge_resid) / charge_scale

    return {
        "ok": True,
        "pH": ph,
        "pOH": poh,
        "H_plus_M": h_conc,
        "OH_minus_M": oh_conc,
        "Kw": Kw,
        "pKw": pkw,
        "buffer_capacity_M_per_pH": buffer_capacity,
        "net_spectator_charge_M": c_inert_net,
        "speciation": speciation,
        "verification": {
            "positive_charge_M": pos_charge,
            "negative_charge_M": neg_charge,
            "charge_balance_residual_M": charge_resid,
            "relative_charge_error": rel_charge_err,
            "electroneutrality_satisfied": rel_charge_err < 1e-11,
            "mass_balance_max_error_M": max_mass_err,
        },
    }


def _safe_exp_k(ln_k: float) -> float | None:
    if abs(ln_k) > 700.0:
        return None
    return math.exp(ln_k)


def _solve_electrochem_gibbs(params: dict[str, Any]) -> dict[str, Any]:
    """Exact Gibbs free energy, equilibrium K, Nernst potential, and Van't Hoff solver."""
    R = CODATA["R"]
    F = CODATA["F"]
    T = _as_positive_float(params.get("T_K", params.get("T", 298.15)), "T_K")

    # Parse enthalpy & entropy in SI (J/mol, J/(mol*K))
    dH_J: float | None = None
    if "delta_H_J_mol" in params and params["delta_H_J_mol"] is not None:
        dH_J = _as_finite_float(params["delta_H_J_mol"], "delta_H_J_mol")
    elif "delta_H_kJ_mol" in params and params["delta_H_kJ_mol"] is not None:
        dH_J = _as_finite_float(params["delta_H_kJ_mol"], "delta_H_kJ_mol") * 1000.0

    dS_J_K: float | None = None
    if "delta_S_J_mol_K" in params and params["delta_S_J_mol_K"] is not None:
        dS_J_K = _as_finite_float(params["delta_S_J_mol_K"], "delta_S_J_mol_K")
    elif "delta_S_kJ_mol_K" in params and params["delta_S_kJ_mol_K"] is not None:
        dS_J_K = _as_finite_float(params["delta_S_kJ_mol_K"], "delta_S_kJ_mol_K") * 1000.0

    dG0_J: float | None = None
    if "delta_G0_J_mol" in params and params["delta_G0_J_mol"] is not None:
        dG0_J = _as_finite_float(params["delta_G0_J_mol"], "delta_G0_J_mol")
    elif "delta_G0_kJ_mol" in params and params["delta_G0_kJ_mol"] is not None:
        dG0_J = _as_finite_float(params["delta_G0_kJ_mol"], "delta_G0_kJ_mol") * 1000.0
    elif "delta_G_kJ_mol" in params and params["delta_G_kJ_mol"] is not None:
        dG0_J = _as_finite_float(params["delta_G_kJ_mol"], "delta_G_kJ_mol") * 1000.0

    n_e: float | None = None
    if "n_electrons" in params and params["n_electrons"] is not None:
        n_e = _as_positive_float(params["n_electrons"], "n_electrons")
    elif "n" in params and params["n"] is not None:
        n_e = _as_positive_float(params["n"], "n")

    E0_V: float | None = None
    if "E0_V" in params and params["E0_V"] is not None:
        E0_V = _as_finite_float(params["E0_V"], "E0_V")
    elif "E_cathode_V" in params and "E_anode_V" in params:
        E0_V = _as_finite_float(params["E_cathode_V"], "E_cathode_V") - _as_finite_float(
            params["E_anode_V"], "E_anode_V"
        )

    ln_K: float | None = None
    if "K" in params and params["K"] is not None:
        K_in = _as_positive_float(params["K"], "K")
        ln_K = math.log(K_in)
    elif "ln_K" in params and params["ln_K"] is not None:
        ln_K = _as_finite_float(params["ln_K"], "ln_K")
    elif "log10_K" in params and params["log10_K"] is not None:
        ln_K = _as_finite_float(params["log10_K"], "log10_K") * math.log(10.0)

    Q: float | None = None
    if "Q" in params and params["Q"] is not None:
        Q = _as_positive_float(params["Q"], "Q")

    # Van't Hoff calculation (forward or inverse)
    vant_hoff_res: dict[str, Any] | None = None
    has_vh = ("T1_K" in params or "T2_K" in params)
    if has_vh:
        if "T2_K" not in params or params["T2_K"] is None:
            raise ValueError("Van't Hoff calculation requires 'T2_K'")
        T1 = _as_positive_float(params.get("T1_K", T), "T1_K")
        T2 = _as_positive_float(params["T2_K"], "T2_K")
        if abs(T1 - T2) == 0.0 and "K2" in params:
            raise ValueError("Inverse Van't Hoff requires T1_K != T2_K")

        ln_K1: float | None = None
        if "K1" in params and params["K1"] is not None:
            ln_K1 = math.log(_as_positive_float(params["K1"], "K1"))
        elif "ln_K1" in params and params["ln_K1"] is not None:
            ln_K1 = _as_finite_float(params["ln_K1"], "ln_K1")
        elif ln_K is not None:
            ln_K1 = ln_K

        ln_K2: float | None = None
        if "K2" in params and params["K2"] is not None:
            ln_K2 = math.log(_as_positive_float(params["K2"], "K2"))
        elif "ln_K2" in params and params["ln_K2"] is not None:
            ln_K2 = _as_finite_float(params["ln_K2"], "ln_K2")

        dCp_J_K: float = 0.0
        if "delta_Cp_J_mol_K" in params and params["delta_Cp_J_mol_K"] is not None:
            dCp_J_K = _as_finite_float(params["delta_Cp_J_mol_K"], "delta_Cp_J_mol_K")

        if ln_K1 is not None and dH_J is not None and ln_K2 is None:
            # Forward Van't Hoff (with optional exact Kirchhoff dCp correction)
            # ln(K2/K1) = -(dH1 - dCp*T1)/R * (1/T2 - 1/T1) + (dCp/R) * ln(T2/T1)
            inv_diff = (1.0 / T2) - (1.0 / T1)
            delta_ln_k = -((dH_J - dCp_J_K * T1) / R) * inv_diff + (dCp_J_K / R) * math.log(T2 / T1)
            ln_K2 = ln_K1 + delta_ln_k
            dG1_J = -R * T1 * ln_K1
            dG2_J = -R * T2 * ln_K2
            vant_hoff_res = {
                "direction": "forward",
                "T1_K": T1,
                "T2_K": T2,
                "delta_H_J_mol": dH_J,
                "delta_H_kJ_mol": dH_J / 1000.0,
                "delta_Cp_J_mol_K": dCp_J_K,
                "ln_K1": ln_K1,
                "K1": _safe_exp_k(ln_K1),
                "ln_K2": ln_K2,
                "log10_K2": ln_K2 / math.log(10.0),
                "K2": _safe_exp_k(ln_K2),
                "K2_over_K1": _safe_exp_k(delta_ln_k),
                "delta_G0_T1_kJ_mol": dG1_J / 1000.0,
                "delta_G0_T2_kJ_mol": dG2_J / 1000.0,
            }
            if ln_K is None:
                ln_K = ln_K1
                T = T1
        elif ln_K1 is not None and ln_K2 is not None:
            # Inverse Van't Hoff (constant dH approximation)
            inv_diff = (1.0 / T2) - (1.0 / T1)
            dH_inferred = -R * (ln_K2 - ln_K1) / inv_diff
            dS_inferred = R * ln_K1 + dH_inferred / T1
            vant_hoff_res = {
                "direction": "inverse",
                "T1_K": T1,
                "T2_K": T2,
                "K1": _safe_exp_k(ln_K1),
                "K2": _safe_exp_k(ln_K2),
                "delta_H_J_mol": dH_inferred,
                "delta_H_kJ_mol": dH_inferred / 1000.0,
                "delta_S_J_mol_K": dS_inferred,
            }
            if dH_J is None:
                dH_J = dH_inferred
            if dS_J_K is None:
                dS_J_K = dS_inferred
            if ln_K is None:
                ln_K = ln_K1
                T = T1
        else:
            raise ValueError(
                "Van't Hoff requires either (T1_K, T2_K, K1/ln_K1, delta_H) or (T1_K, T2_K, K1, K2)"
            )

    # Deduce all mutually linked standard thermodynamic / electrochemical values
    consistency_checks: dict[str, float] = {}
    dG0_from_HS = (dH_J - T * dS_J_K) if (dH_J is not None and dS_J_K is not None) else None
    dG0_from_K = (-R * T * ln_K) if (ln_K is not None) else None
    dG0_from_E0 = (-n_e * F * E0_V) if (n_e is not None and E0_V is not None) else None

    if dG0_J is None:
        if dG0_from_HS is not None:
            dG0_J = dG0_from_HS
        elif dG0_from_E0 is not None:
            dG0_J = dG0_from_E0
        elif dG0_from_K is not None:
            dG0_J = dG0_from_K

    # Record cross-consistency discrepancies if multiple independent sources were supplied
    if dG0_J is not None:
        if dG0_from_HS is not None:
            consistency_checks["delta_G0_vs_H_minus_TS_J_mol"] = abs(dG0_J - dG0_from_HS)
        if dG0_from_K is not None:
            consistency_checks["delta_G0_vs_minus_RTlnK_J_mol"] = abs(dG0_J - dG0_from_K)
        if dG0_from_E0 is not None:
            consistency_checks["delta_G0_vs_minus_nFE0_J_mol"] = abs(dG0_J - dG0_from_E0)

        if ln_K is None:
            ln_K = -dG0_J / (R * T)
        if E0_V is None and n_e is not None:
            E0_V = -dG0_J / (n_e * F)
        if dH_J is not None and dS_J_K is None:
            dS_J_K = (dH_J - dG0_J) / T
        if dS_J_K is not None and dH_J is None:
            dH_J = dG0_J + T * dS_J_K

    if dG0_J is None and vant_hoff_res is None:
        return {
            "ok": False,
            "error": (
                "Insufficient thermodynamic inputs: provide (delta_H & delta_S), delta_G0, "
                "K/ln_K, (E0_V & n_electrons), or Van't Hoff parameters"
            ),
        }

    # Non-standard Gibbs energy & Nernst potential
    dG_J: float | None = None
    E_V: float | None = None
    nernst_slope_V_per_decade: float | None = None
    if n_e is not None:
        nernst_slope_V_per_decade = (R * T * math.log(10.0)) / (n_e * F)

    if Q is not None:
        ln_Q = math.log(Q)
        if dG0_J is not None:
            dG_J = dG0_J + R * T * ln_Q
        if E0_V is not None and n_e is not None:
            E_V = E0_V - (R * T / (n_e * F)) * ln_Q
            if dG_J is not None:
                consistency_checks["delta_G_vs_minus_nFE_J_mol"] = abs(dG_J - (-n_e * F * E_V))

    # Spontaneity classification
    eval_dg = dG_J if dG_J is not None else dG0_J
    spontaneity = None
    if eval_dg is not None:
        if eval_dg < -1e-9:
            spontaneity = "spontaneous_forward"
        elif eval_dg > 1e-9:
            spontaneity = "non_spontaneous_forward"
        else:
            spontaneity = "at_equilibrium"

    out: dict[str, Any] = {
        "ok": True,
        "T_K": T,
        "constants": {"R_J_mol_K": R, "F_C_mol": F},
        "delta_H_J_mol": dH_J,
        "delta_H_kJ_mol": (dH_J / 1000.0) if dH_J is not None else None,
        "delta_S_J_mol_K": dS_J_K,
        "delta_G0_J_mol": dG0_J,
        "delta_G0_kJ_mol": (dG0_J / 1000.0) if dG0_J is not None else None,
        "ln_K": ln_K,
        "log10_K": (ln_K / math.log(10.0)) if ln_K is not None else None,
        "K": _safe_exp_k(ln_K) if ln_K is not None else None,
        "n_electrons": n_e,
        "E0_V": E0_V,
        "nernst_slope_V_per_decade": nernst_slope_V_per_decade,
        "Q": Q,
        "delta_G_J_mol": dG_J,
        "delta_G_kJ_mol": (dG_J / 1000.0) if dG_J is not None else None,
        "E_V": E_V,
        "spontaneity": spontaneity,
        "vant_hoff": vant_hoff_res,
        "consistency_residuals": consistency_checks,
    }
    return out


def _cbrt(x: float) -> float:
    return math.copysign(abs(x) ** (1.0 / 3.0), x)


def _solve_monic_cubic_real_roots(c2: float, c1: float, c0: float) -> list[float]:
    """Exact real roots of Z^3 + c2*Z^2 + c1*Z + c0 = 0 via Cardano/trig + Newton polishing."""
    shift = c2 / 3.0
    p = c1 - (c2 * c2) / 3.0
    q = (2.0 * c2 * c2 * c2) / 27.0 - (c2 * c1) / 3.0 + c0

    half_q = 0.5 * q
    third_p = p / 3.0
    disc = half_q * half_q + third_p * third_p * third_p

    # Detect exact or numerically-exact triple root (e.g. Peng-Robinson critical point)
    if abs(p) <= 1e-13 and abs(q) <= 1e-14:
        return [-shift, -shift, -shift]

    if disc > 1e-28:
        sqrt_disc = math.sqrt(disc)
        y1 = _cbrt(-half_q + sqrt_disc) + _cbrt(-half_q - sqrt_disc)
        roots = [y1 - shift]
    elif disc < -1e-28:
        r_amp = 2.0 * math.sqrt(-third_p)
        denom = math.sqrt(-(third_p ** 3))
        cos_phi = max(-1.0, min(1.0, -half_q / denom))
        phi = math.acos(cos_phi)
        roots = [
            r_amp * math.cos((phi + 2.0 * math.pi * k) / 3.0) - shift
            for k in range(3)
        ]
    else:
        if abs(p) <= 1e-24 and abs(q) <= 1e-24:
            roots = [-shift, -shift, -shift]
        else:
            u = _cbrt(-half_q)
            roots = [2.0 * u - shift, -u - shift, -u - shift]

    # Polish simple roots with Newton-Raphson; avoid destabilizing multiple roots
    polished: list[float] = []
    for r in roots:
        z = r
        for _ in range(15):
            f = ((z + c2) * z + c1) * z + c0
            df = (3.0 * z + 2.0 * c2) * z + c1
            if abs(f) <= 1e-15 * max(1.0, abs(z) ** 3):
                break
            if abs(df) <= 1e-12:
                break
            step = f / df
            z -= step
            if abs(step) <= 1e-15 * max(1.0, abs(z)):
                break
        polished.append(z)

    polished.sort()
    return polished


def _extract_pressure_pa(params: dict[str, Any], prefix: str) -> float:
    for suffix, mult in (
        ("_Pa", 1.0),
        ("_kPa", 1.0e3),
        ("_bar", 1.0e5),
        ("_atm", 101_325.0),
        ("_MPa", 1.0e6),
    ):
        key = f"{prefix}{suffix}"
        if key in params and params[key] is not None:
            return _as_positive_float(params[key], key) * mult
    if prefix in params and params[prefix] is not None:
        return _as_positive_float(params[prefix], prefix)
    raise ValueError(f"Missing required pressure parameter '{prefix}_Pa' (or _bar, _atm, _MPa, _kPa)")


def _solve_peng_robinson(params: dict[str, Any]) -> dict[str, Any]:
    """Exact Peng-Robinson (1976) real-gas EOS cubic root, fugacity & departure solver."""
    R = CODATA["R"]
    T = _as_positive_float(params.get("T_K", params.get("T")), "T_K")
    P = _extract_pressure_pa(params, "P")

    substance = str(params.get("substance", "")).lower().strip()
    if substance and substance in PR_SUBSTANCES:
        ref = PR_SUBSTANCES[substance]
        Tc = _as_positive_float(params.get("Tc_K", ref["Tc_K"]), "Tc_K")
        if any(k in params for k in ("Pc_Pa", "Pc_bar", "Pc_atm", "Pc_MPa", "Pc_kPa", "Pc")):
            Pc = _extract_pressure_pa(params, "Pc")
        else:
            Pc = ref["Pc_Pa"]
        omega = _as_finite_float(params.get("omega", ref["omega"]), "omega")
    else:
        Tc = _as_positive_float(params.get("Tc_K", params.get("Tc")), "Tc_K")
        Pc = _extract_pressure_pa(params, "Pc")
        omega = _as_finite_float(params.get("omega"), "omega")

    Tr = T / Tc
    Pr = P / Pc
    use_pr78 = bool(params.get("pr78", False))
    if use_pr78 and omega > 0.491:
        kappa = 0.379642 + 1.48503 * omega - 0.164423 * (omega ** 2) + 0.016666 * (omega ** 3)
    else:
        kappa = 0.37464 + 1.54226 * omega - 0.26992 * (omega ** 2)

    m_term = 1.0 + kappa * (1.0 - math.sqrt(Tr))
    alpha = m_term * m_term

    a_c = _PR_OMEGA_A * (R * R * Tc * Tc) / Pc
    a_T = a_c * alpha
    da_dT = -(a_c * kappa * m_term) / math.sqrt(T * Tc)
    b = _PR_OMEGA_B * (R * Tc) / Pc

    # Exact reduced-property form avoids 10^12 scaling cancellation and is exact at (Tc, Pc)
    A = _PR_OMEGA_A * alpha * Pr / (Tr * Tr)
    B = _PR_OMEGA_B * Pr / Tr

    # Cubic: Z^3 - (1 - B)*Z^2 + (A - 3*B^2 - 2*B)*Z - (A*B - B^2 - B^3) = 0
    c2 = -(1.0 - B)
    c1 = A - 3.0 * B * B - 2.0 * B
    c0 = -(A * B - B * B - B * B * B)

    all_roots = _solve_monic_cubic_real_roots(c2, c1, c0)
    # Deduplicate numerically identical roots only for classification count while preserving all 3
    phys_roots = [z for z in all_roots if z > B + 1e-14]
    if not phys_roots:
        return {"ok": False, "error": f"No physical Peng-Robinson root Z > B={B} found"}

    sqrt2 = math.sqrt(2.0)

    def _eval_phase(z: float, phase_label: str) -> dict[str, Any]:
        residual = abs(((z + c2) * z + c1) * z + c0)
        # Use log1p to prevent catastrophic cancellation in the low-pressure ideal-gas limit
        ln_term = math.log1p((2.0 * sqrt2 * B) / (z + (1.0 - sqrt2) * B))
        ln_phi = (z - 1.0) - math.log(z - B) - (A / (2.0 * sqrt2 * B)) * ln_term
        phi = math.exp(ln_phi) if abs(ln_phi) < 700.0 else None
        v_m3_mol = z * R * T / P
        h_dep_rt = (z - 1.0) + ((T * da_dT - a_T) / (2.0 * sqrt2 * b * R * T)) * ln_term
        s_dep_r = math.log(z - B) + (da_dT / (2.0 * sqrt2 * b * R)) * ln_term
        g_dep_rt = h_dep_rt - s_dep_r
        return {
            "phase": phase_label,
            "Z": z,
            "ln_phi": ln_phi,
            "fugacity_coefficient_phi": phi,
            "fugacity_Pa": (phi * P) if phi is not None else None,
            "molar_volume_m3_mol": v_m3_mol,
            "molar_volume_L_mol": v_m3_mol * 1000.0,
            "molar_density_mol_m3": 1.0 / v_m3_mol,
            "H_departure_over_RT": h_dep_rt,
            "S_departure_over_R": s_dep_r,
            "G_departure_over_RT": g_dep_rt,
            "thermo_identity_residual": abs(g_dep_rt - ln_phi),
            "cubic_residual": residual,
        }

    # Check whether 3 distinct physical roots exist (two-phase region / metastable loop)
    distinct_phys: list[float] = []
    for z in phys_roots:
        if not distinct_phys or abs(z - distinct_phys[-1]) > 1e-9:
            distinct_phys.append(z)

    liquid_info: dict[str, Any] | None = None
    vapor_info: dict[str, Any] | None = None
    unstable_mid_Z: float | None = None

    if len(distinct_phys) == 3:
        liquid_info = _eval_phase(distinct_phys[0], "liquid")
        unstable_mid_Z = distinct_phys[1]
        vapor_info = _eval_phase(distinct_phys[2], "vapor")
        # Thermodynamically stable phase has lower Gibbs energy (lower ln_phi)
        if abs(liquid_info["ln_phi"] - vapor_info["ln_phi"]) < 1e-7:
            stable = liquid_info
            stable_name = "vapor_liquid_coexistence"
        elif liquid_info["ln_phi"] < vapor_info["ln_phi"]:
            stable = liquid_info
            stable_name = "liquid"
        else:
            stable = vapor_info
            stable_name = "vapor"
    else:
        z_single = distinct_phys[-1]
        if Tr >= 1.0 and Pr >= 1.0:
            label = "supercritical"
        elif Tr < 1.0 and z_single < _PR_Z_C:
            label = "liquid"
        else:
            label = "vapor"
        stable = _eval_phase(z_single, label)
        stable_name = label
        if label == "liquid":
            liquid_info = stable
        elif label == "vapor":
            vapor_info = stable

    return {
        "ok": True,
        "eos": "Peng-Robinson-1978" if use_pr78 else "Peng-Robinson-1976",
        "T_K": T,
        "P_Pa": P,
        "Tc_K": Tc,
        "Pc_Pa": Pc,
        "omega": omega,
        "Tr": Tr,
        "Pr": Pr,
        "parameters": {
            "kappa": kappa,
            "alpha": alpha,
            "a_Pa_m6_mol2": a_T,
            "b_m3_mol": b,
            "A": A,
            "B": B,
        },
        "cubic_coefficients": {"c3": 1.0, "c2": c2, "c1": c1, "c0": c0},
        "all_real_roots_Z": all_roots,
        "physical_roots_Z": distinct_phys,
        "has_liquid_and_vapor_roots": len(distinct_phys) == 3,
        "unstable_spinodal_root_Z": unstable_mid_Z,
        "stable_phase": stable_name,
        "stable": stable,
        "liquid": liquid_info,
        "vapor": vapor_info,
        "Z_liquid": liquid_info["Z"] if liquid_info is not None else None,
        "Z_vapor": vapor_info["Z"] if vapor_info is not None else None,
        "phi_liquid": liquid_info["fugacity_coefficient_phi"] if liquid_info is not None else None,
        "phi_vapor": vapor_info["fugacity_coefficient_phi"] if vapor_info is not None else None,
    }


def solve_equilibrium_electrochem_thermo(params: dict[str, Any]) -> dict[str, Any]:
    op = str(params.get("op", "")).lower().strip()
    if not op:
        if any(k in params for k in ("strong_acid_M", "strong_base_M", "acids", "bases", "species", "acid_M", "base_M", "Kw")):
            op = "acid_base_ph"
        elif any(k in params for k in ("Tc_K", "Tc", "omega", "substance")):
            op = "peng_robinson"
        else:
            op = "electrochem_gibbs"

    if op in ("acid_base_ph", "ph", "buffer_ph", "polyprotic_ph", "equilibria", "acid_base"):
        return _solve_acid_base_ph(params)
    if op in ("electrochem_gibbs", "gibbs", "nernst", "electrochemistry", "vant_hoff", "thermo"):
        return _solve_electrochem_gibbs(params)
    if op in ("peng_robinson", "pr_eos", "real_gas", "eos"):
        return _solve_peng_robinson(params)
    return {
        "ok": False,
        "error": (
            f"Unknown equilibrium_electrochem_thermo op '{op}'; "
            "use acid_base_ph, electrochem_gibbs, or peng_robinson"
        ),
    }


# ===========================================================================
# MODE 3: CRYSTALLOGRAPHY, XRD, FERMI GAS & DEBYE SOLID-STATE THERMAL MODEL
# ===========================================================================
_CRYSTAL_PROTOTYPES: dict[str, list[tuple[float, float, float]]] = {
    "sc": [(0.0, 0.0, 0.0)],
    "bcc": [(0.0, 0.0, 0.0), (0.5, 0.5, 0.5)],
    "fcc": [
        (0.0, 0.0, 0.0),
        (0.0, 0.5, 0.5),
        (0.5, 0.0, 0.5),
        (0.5, 0.5, 0.0),
    ],
    "diamond": [
        (0.0, 0.0, 0.0),
        (0.0, 0.5, 0.5),
        (0.5, 0.0, 0.5),
        (0.5, 0.5, 0.0),
        (0.25, 0.25, 0.25),
        (0.25, 0.75, 0.75),
        (0.75, 0.25, 0.75),
        (0.75, 0.75, 0.25),
    ],
    "hcp": [
        (0.0, 0.0, 0.0),
        (1.0 / 3.0, 2.0 / 3.0, 0.5),
    ],
}


def _classify_crystal_system(
    a: float, b: float, c: float, alpha: float, beta: float, gamma: float, tol: float = 1e-6
) -> str:
    eq_ab = abs(a - b) <= tol * max(a, b)
    eq_bc = abs(b - c) <= tol * max(b, c)
    eq_ac = abs(a - c) <= tol * max(a, c)
    a90 = abs(alpha - 90.0) <= tol
    b90 = abs(beta - 90.0) <= tol
    g90 = abs(gamma - 90.0) <= tol
    g120 = abs(gamma - 120.0) <= tol

    if eq_ab and eq_bc and a90 and b90 and g90:
        return "cubic"
    if eq_ab and a90 and b90 and g120:
        return "hexagonal"
    if eq_ab and eq_bc and abs(alpha - beta) <= tol and abs(beta - gamma) <= tol and not a90:
        return "trigonal_rhombohedral"
    if eq_ab and not eq_bc and a90 and b90 and g90:
        return "tetragonal"
    if a90 and b90 and g90:
        return "orthorhombic"
    if (a90 and g90 and not b90) or (a90 and b90 and not g90) or (b90 and g90 and not a90):
        return "monoclinic"
    return "triclinic"


def _parse_wavelength_angstrom(params: dict[str, Any]) -> float:
    raw = params.get("wavelength_angstrom", params.get("wavelength_A", params.get("lambda_A", CODATA["Cu_Ka1_A"])))
    if isinstance(raw, str):
        key = raw.lower().strip().replace("-", "_").replace(" ", "_")
        if key in XRAY_WAVELENGTHS_A:
            return XRAY_WAVELENGTHS_A[key]
        return _as_positive_float(raw, "wavelength_angstrom")
    return _as_positive_float(raw, "wavelength_angstrom")


def _parse_fractional_basis(params: dict[str, Any], lattice_type: str) -> list[dict[str, Any]]:
    raw_basis = params.get("basis")
    if raw_basis is not None:
        if not isinstance(raw_basis, list) or not raw_basis:
            raise ValueError("'basis' must be a non-empty list of fractional coordinates or atom dicts")
        if len(raw_basis) > _MAX_BASIS_ATOMS:
            raise ValueError(f"Basis atom count {len(raw_basis)} exceeds limit {_MAX_BASIS_ATOMS}")
        parsed: list[dict[str, Any]] = []
        for i, item in enumerate(raw_basis):
            if isinstance(item, (list, tuple)) and len(item) == 3:
                coords = [_as_finite_float(v, f"basis[{i}][{j}]") for j, v in enumerate(item)]
                parsed.append({"frac": coords, "f": 1.0, "species": "atom"})
            elif isinstance(item, dict):
                frac = item.get("frac", item.get("coords", item.get("position")))
                if not isinstance(frac, (list, tuple)) or len(frac) != 3:
                    raise ValueError(f"basis[{i}] requires 3-element fractional coordinate list 'frac'")
                coords = [_as_finite_float(v, f"basis[{i}].frac[{j}]") for j, v in enumerate(frac)]
                sp = str(item.get("species", item.get("element", "atom")))
                if "f" in item and item["f"] is not None:
                    f_val = _as_finite_float(item["f"], f"basis[{i}].f")
                elif sp in ELEMENTS and bool(params.get("use_atomic_number_f", False)):
                    f_val = float(ELEMENTS[sp]["atomic_number"])
                else:
                    f_val = 1.0
                parsed.append({"frac": coords, "f": f_val, "species": sp})
            else:
                raise ValueError(f"Unsupported basis[{i}] format: expected [x, y, z] or dict")
        return parsed

    lt = lattice_type.lower().strip()
    if lt in _CRYSTAL_PROTOTYPES:
        return [{"frac": list(pt), "f": 1.0, "species": "atom"} for pt in _CRYSTAL_PROTOTYPES[lt]]
    # Default to primitive single atom at origin
    return [{"frac": [0.0, 0.0, 0.0], "f": 1.0, "species": "atom"}]


def _solve_crystallography(params: dict[str, Any]) -> dict[str, Any]:
    """General triclinic-to-cubic metric tensor, reciprocal lattice, d_hkl, XRD 2*theta & F_hkl."""
    lattice_type = str(params.get("lattice_type", params.get("structure", "custom"))).strip()
    lt_low = lattice_type.lower()

    a = _as_positive_float(params.get("a"), "a")
    if "b" in params and params["b"] is not None:
        b = _as_positive_float(params["b"], "b")
    else:
        b = a

    if "c" in params and params["c"] is not None:
        c = _as_positive_float(params["c"], "c")
    elif lt_low == "hcp":
        c = a * math.sqrt(8.0 / 3.0)  # ideal HCP c/a ratio
    else:
        c = a

    default_gamma = 120.0 if lt_low in ("hcp", "hexagonal") else 90.0
    alpha = _as_positive_float(params.get("alpha", params.get("alpha_deg", 90.0)), "alpha")
    beta = _as_positive_float(params.get("beta", params.get("beta_deg", 90.0)), "beta")
    gamma = _as_positive_float(params.get("gamma", params.get("gamma_deg", default_gamma)), "gamma")

    for nm, ang in (("alpha", alpha), ("beta", beta), ("gamma", gamma)):
        if ang <= 0.0 or ang >= 180.0:
            raise ValueError(f"Unit cell angle '{nm}' must be strictly in (0, 180) deg, got {ang}")

    ca = math.cos(math.radians(alpha))
    cb = math.cos(math.radians(beta))
    cg = math.cos(math.radians(gamma))
    sg = math.sin(math.radians(gamma))

    # Metric tensor G
    G = np.array(
        [
            [a * a, a * b * cg, a * c * cb],
            [a * b * cg, b * b, b * c * ca],
            [a * c * cb, b * c * ca, c * c],
        ],
        dtype=np.float64,
    )
    eigvals = np.linalg.eigvalsh(G)
    det_G = float(np.linalg.det(G))
    if det_G <= 1e-18 or float(eigvals[0]) <= 1e-18:
        raise ValueError(
            f"Invalid unit cell angles ({alpha}, {beta}, {gamma} deg): metric tensor G is not positive-definite"
        )

    volume = math.sqrt(det_G)
    G_inv = np.linalg.inv(G)

    # Direct Cartesian basis (rows a1, a2, a3)
    a1 = np.array([a, 0.0, 0.0], dtype=np.float64)
    a2 = np.array([b * cg, b * sg, 0.0], dtype=np.float64)
    c_y = c * (ca - cb * cg) / sg
    c_z = volume / (a * b * sg)
    a3 = np.array([c * cb, c_y, c_z], dtype=np.float64)
    A_mat = np.vstack([a1, a2, a3])  # rows = a1, a2, a3; A @ A.T == G

    # Reciprocal lattice basis:
    # Crystallographic (a_i . b*_j = delta_ij): rows of B_cryst = (A^{-1})^T
    # Physics (a_i . b_j = 2*pi*delta_ij): B_phys = 2*pi * B_cryst
    B_cryst = np.linalg.inv(A_mat).T
    B_phys = (2.0 * math.pi) * B_cryst

    # Verify exact duality A @ B_phys.T = 2*pi * I
    duality_err = float(np.max(np.abs(A_mat @ B_phys.T - (2.0 * math.pi) * np.eye(3))))
    metric_err = float(np.max(np.abs(A_mat @ A_mat.T - G)))

    # Reciprocal lattice parameters (crystallographic convention, A^-1 & deg)
    a_star = float(np.linalg.norm(B_cryst[0]))
    b_star = float(np.linalg.norm(B_cryst[1]))
    c_star = float(np.linalg.norm(B_cryst[2]))
    alpha_star = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(B_cryst[1], B_cryst[2])) / (b_star * c_star)))))
    beta_star = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(B_cryst[0], B_cryst[2])) / (a_star * c_star)))))
    gamma_star = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(B_cryst[0], B_cryst[1])) / (a_star * b_star)))))

    wavelength_A = _parse_wavelength_angstrom(params)
    order_n = _as_strict_int(params.get("diffraction_order", params.get("order", 1)), "diffraction_order")
    if order_n <= 0:
        raise ValueError("diffraction_order must be a positive integer")

    basis = _parse_fractional_basis(params, lattice_type)
    frac_arr = np.array([atom["frac"] for atom in basis], dtype=np.float64)  # (N, 3)
    f_arr = np.array([atom["f"] for atom in basis], dtype=np.float64)        # (N,)

    def _eval_hkl(h: int, k: int, l: int) -> dict[str, Any]:
        if h == 0 and k == 0 and l == 0:
            raise ValueError("Miller indices (h, k, l) cannot be (0, 0, 0)")
        hvec = np.array([float(h), float(k), float(l)], dtype=np.float64)
        inv_d2 = float(hvec @ G_inv @ hvec)
        d_hkl = 1.0 / math.sqrt(inv_d2)
        g_cryst = hvec @ B_cryst
        g_phys = hvec @ B_phys
        sin_theta = (order_n * wavelength_A) / (2.0 * d_hkl)
        if sin_theta <= 1.0 + 1e-12:
            sin_clamped = min(1.0, sin_theta)
            theta_deg = math.degrees(math.asin(sin_clamped))
            two_theta_deg: float | None = 2.0 * theta_deg
            observable = True
        else:
            theta_deg = None
            two_theta_deg = None
            observable = False

        phases = 2.0 * math.pi * (frac_arr @ hvec)
        F_complex = complex(np.sum(f_arr * np.exp(1j * phases)))
        F_abs = abs(F_complex)
        if F_abs < 1e-11:
            F_complex = 0.0 + 0.0j
            F_abs = 0.0
        allowed = F_abs > 1e-10

        return {
            "hkl": [h, k, l],
            "d_spacing_A": d_hkl,
            "q_cryst_inv_A": 1.0 / d_hkl,
            "G_mag_inv_A": float(np.linalg.norm(g_phys)),
            "G_vec_inv_A": g_phys.tolist(),
            "g_cryst_vec_inv_A": g_cryst.tolist(),
            "sin_theta": sin_theta,
            "theta_deg": theta_deg,
            "two_theta_deg": two_theta_deg,
            "observable_xrd": observable,
            "F_hkl_complex": [F_complex.real, F_complex.imag],
            "F_hkl_abs": F_abs,
            "F_hkl_squared": F_abs * F_abs,
            "allowed": allowed,
            "systematic_absence": not allowed,
        }

    # Build queried reflection list
    reflections: list[dict[str, Any]] = []
    if "hkl" in params and params["hkl"] is not None:
        hkl_raw = params["hkl"]
        if not isinstance(hkl_raw, (list, tuple)) or len(hkl_raw) != 3:
            raise ValueError("'hkl' must be a 3-integer list [h, k, l]")
        h, k, l = (_as_strict_int(hkl_raw[0], "h"), _as_strict_int(hkl_raw[1], "k"), _as_strict_int(hkl_raw[2], "l"))
        reflections.append(_eval_hkl(h, k, l))

    if "hkl_list" in params and params["hkl_list"] is not None:
        hl = params["hkl_list"]
        if not isinstance(hl, list) or len(hl) > _MAX_HKL_QUERIES:
            raise ValueError(f"'hkl_list' must be a list of <= {_MAX_HKL_QUERIES} [h, k, l] triples")
        for idx, triple in enumerate(hl):
            if not isinstance(triple, (list, tuple)) or len(triple) != 3:
                raise ValueError(f"hkl_list[{idx}] must be a 3-integer list [h, k, l]")
            h = _as_strict_int(triple[0], f"hkl_list[{idx}][0]")
            k = _as_strict_int(triple[1], f"hkl_list[{idx}][1]")
            l = _as_strict_int(triple[2], f"hkl_list[{idx}][2]")
            reflections.append(_eval_hkl(h, k, l))

    # Optional powder XRD peak generation
    powder_peaks: list[dict[str, Any]] | None = None
    if bool(params.get("powder_xrd", False)) or ("max_hkl" in params and params["max_hkl"] is not None):
        max_idx = _as_strict_int(params.get("max_hkl", 4), "max_hkl")
        if max_idx < 1 or max_idx > _MAX_POWDER_HKL:
            raise ValueError(f"max_hkl must be in 1..{_MAX_POWDER_HKL}, got {max_idx}")
        two_theta_max = _as_positive_float(params.get("two_theta_max_deg", 160.0), "two_theta_max_deg")
        grouped: dict[tuple[int, int], dict[str, Any]] = {}
        is_cubic = _classify_crystal_system(a, b, c, alpha, beta, gamma) == "cubic"
        for h in range(-max_idx, max_idx + 1):
            for k in range(-max_idx, max_idx + 1):
                for l in range(-max_idx, max_idx + 1):
                    if h == 0 and k == 0 and l == 0:
                        continue
                    r = _eval_hkl(h, k, l)
                    if not r["allowed"] or not r["observable_xrd"]:
                        continue
                    if r["two_theta_deg"] is None or r["two_theta_deg"] > two_theta_max:
                        continue
                    key_d = (int(round(r["d_spacing_A"] * 1e6)), int(round(r["F_hkl_squared"] * 1e5)))
                    if key_d not in grouped:
                        grouped[key_d] = {
                            "representative_hkl": sorted([abs(h), abs(k), abs(l)], reverse=True)
                            if is_cubic
                            else [h, k, l],
                            "d_spacing_A": r["d_spacing_A"],
                            "two_theta_deg": r["two_theta_deg"],
                            "F_hkl_abs": r["F_hkl_abs"],
                            "F_hkl_squared": r["F_hkl_squared"],
                            "multiplicity": 1,
                        }
                    else:
                        grouped[key_d]["multiplicity"] += 1
        powder_peaks = sorted(grouped.values(), key=lambda x: x["two_theta_deg"])

    # Optional crystal density calculation if molar_mass_g_mol & Z_formula_units provided
    density_g_cm3: float | None = None
    if "molar_mass_g_mol" in params and params["molar_mass_g_mol"] is not None:
        M = _as_positive_float(params["molar_mass_g_mol"], "molar_mass_g_mol")
        Z_fu = _as_positive_float(params.get("Z_formula_units", len(basis)), "Z_formula_units")
        vol_cm3 = volume * 1.0e-24
        density_g_cm3 = (Z_fu * M) / (CODATA["N_A"] * vol_cm3)

    out: dict[str, Any] = {
        "ok": True,
        "lattice_type": lattice_type,
        "crystal_system": _classify_crystal_system(a, b, c, alpha, beta, gamma),
        "cell_parameters": {
            "a_A": a,
            "b_A": b,
            "c_A": c,
            "alpha_deg": alpha,
            "beta_deg": beta,
            "gamma_deg": gamma,
        },
        "metric_tensor_G_A2": G.tolist(),
        "reciprocal_metric_tensor_G_inv_A_m2": G_inv.tolist(),
        "det_G_A6": det_G,
        "cell_volume_A3": volume,
        "direct_basis_A": A_mat.tolist(),
        "reciprocal_basis_physics_2pi_inv_A": B_phys.tolist(),
        "reciprocal_basis_cryst_inv_A": B_cryst.tolist(),
        "reciprocal_parameters_cryst": {
            "a_star_inv_A": a_star,
            "b_star_inv_A": b_star,
            "c_star_inv_A": c_star,
            "alpha_star_deg": alpha_star,
            "beta_star_deg": beta_star,
            "gamma_star_deg": gamma_star,
        },
        "wavelength_A": wavelength_A,
        "diffraction_order": order_n,
        "basis_atom_count": len(basis),
        "density_g_cm3": density_g_cm3,
        "reflections": reflections,
        "verification": {
            "metric_tensor_max_error": metric_err,
            "reciprocal_duality_2pi_max_error": duality_err,
            "positive_definite": True,
        },
    }
    if len(reflections) == 1:
        out["reflection"] = reflections[0]
    if powder_peaks is not None:
        out["powder_xrd_peaks"] = powder_peaks
    return out


def _solve_fermi_gas(params: dict[str, Any]) -> dict[str, Any]:
    """Exact 3D free-electron Sommerfeld model (E_F, v_F, T_F, k_F, g(E_F), r_s, omega_p)."""
    hbar = CODATA["hbar"]
    k_B = CODATA["k_B"]
    e_chg = CODATA["e"]
    eps0 = CODATA["eps0"]
    m_e = CODATA["m_e"]
    N_A = CODATA["N_A"]
    c_light = CODATA["c"]
    a0 = CODATA["a0_bohr"]

    m_eff_ratio = _as_positive_float(params.get("m_eff_ratio", 1.0), "m_eff_ratio")
    m_star = m_eff_ratio * m_e

    if "n_m3" in params and params["n_m3"] is not None:
        n_m3 = _as_positive_float(params["n_m3"], "n_m3")
    elif "n_cm3" in params and params["n_cm3"] is not None:
        n_m3 = _as_positive_float(params["n_cm3"], "n_cm3") * 1.0e6
    elif "cell_volume_A3" in params and "valence_electrons_per_cell" in params:
        vol_m3 = _as_positive_float(params["cell_volume_A3"], "cell_volume_A3") * 1.0e-30
        z_cell = _as_positive_float(params["valence_electrons_per_cell"], "valence_electrons_per_cell")
        n_m3 = z_cell / vol_m3
    elif "density_g_cm3" in params and "molar_mass_g_mol" in params:
        rho_g_cm3 = _as_positive_float(params["density_g_cm3"], "density_g_cm3")
        M = _as_positive_float(params["molar_mass_g_mol"], "molar_mass_g_mol")
        valence = _as_positive_float(params.get("valence", 1.0), "valence")
        n_cm3 = valence * (rho_g_cm3 * N_A / M)
        n_m3 = n_cm3 * 1.0e6
    else:
        raise ValueError(
            "Provide 'n_m3', 'n_cm3', ('cell_volume_A3' + 'valence_electrons_per_cell'), "
            "or ('density_g_cm3' + 'molar_mass_g_mol' [+ 'valence'])"
        )

    k_F = (3.0 * math.pi * math.pi * n_m3) ** (1.0 / 3.0)
    E_F_J = (hbar * hbar * k_F * k_F) / (2.0 * m_star)
    E_F_eV = E_F_J / e_chg
    v_F = (hbar * k_F) / m_star
    T_F = E_F_J / k_B
    p_F = hbar * k_F
    dos_EF_J_m3 = (3.0 * n_m3) / (2.0 * E_F_J)
    dos_EF_eV_cm3 = dos_EF_J_m3 * e_chg * 1.0e-6
    r_s_m = (3.0 / (4.0 * math.pi * n_m3)) ** (1.0 / 3.0)
    omega_p = math.sqrt((n_m3 * e_chg * e_chg) / (eps0 * m_star))
    plasmon_eV = (hbar * omega_p) / e_chg
    # Electronic molar heat capacity coefficient gamma = (pi^2 / 2) * R / T_F (per mole of free electrons)
    gamma_J_mol_K2 = (0.5 * math.pi * math.pi * CODATA["R"]) / T_F

    return {
        "ok": True,
        "n_m3": n_m3,
        "n_cm3": n_m3 * 1.0e-6,
        "m_eff_ratio": m_eff_ratio,
        "k_F_inv_m": k_F,
        "k_F_inv_A": k_F * 1.0e-10,
        "p_F_kg_m_s": p_F,
        "E_F_J": E_F_J,
        "E_F_eV": E_F_eV,
        "v_F_m_s": v_F,
        "v_F_over_c": v_F / c_light,
        "T_F_K": T_F,
        "dos_at_EF_J_inv_m3": dos_EF_J_m3,
        "dos_at_EF_eV_inv_cm3": dos_EF_eV_cm3,
        "wigner_seitz_r_s_A": r_s_m * 1.0e10,
        "wigner_seitz_r_s_bohr": r_s_m / a0,
        "plasma_freq_rad_s": omega_p,
        "plasmon_energy_eV": plasmon_eV,
        "sommerfeld_gamma_mJ_mol_K2": gamma_J_mol_K2 * 1000.0,
    }


# Precomputed 32-point Gauss-Legendre nodes/weights on [-1, 1] (pure NumPy, zero SciPy)
_GL32_X, _GL32_W = np.polynomial.legendre.leggauss(32)
_DEBYE_BREAKPOINTS: tuple[float, ...] = (0.5, 1.5, 3.0, 6.0, 12.0, 24.0, 42.0, 65.0)


def _debye_cv_integrand(x: np.ndarray) -> np.ndarray:
    """Overflow-free Debye heat-capacity integrand x^4 * exp(x) / (exp(x) - 1)^2."""
    out = np.empty_like(x, dtype=np.float64)
    small = x < 1.0e-4
    if np.any(small):
        xs = x[small]
        x2 = xs * xs
        out[small] = x2 * (1.0 - x2 / 12.0 + (x2 * x2) / 240.0 - (x2 * x2 * x2) / 6048.0)
    if np.any(~small):
        xl = x[~small]
        emx = np.exp(-xl)
        one_minus = -np.expm1(-xl)
        out[~small] = (xl ** 4) * emx / (one_minus * one_minus)
    return out


def _debye_energy_integrand(x: np.ndarray) -> np.ndarray:
    """Overflow-free Debye internal-energy integrand x^3 / (exp(x) - 1)."""
    out = np.empty_like(x, dtype=np.float64)
    small = x < 1.0e-4
    if np.any(small):
        xs = x[small]
        out[small] = (xs * xs) * (1.0 - 0.5 * xs + (xs * xs) / 12.0 - (xs ** 4) / 720.0)
    if np.any(~small):
        xl = x[~small]
        emx = np.exp(-xl)
        one_minus = -np.expm1(-xl)
        out[~small] = (xl ** 3) * emx / one_minus
    return out


def _composite_gl_integrate(func: Any, upper: float) -> float:
    """Composite 32-point Gauss-Legendre integration on [0, upper] with adaptive breakpoints."""
    if upper <= 0.0:
        return 0.0
    eff_upper = min(upper, 65.0)
    edges = [0.0]
    for bp in _DEBYE_BREAKPOINTS:
        if bp < eff_upper:
            edges.append(bp)
        else:
            break
    edges.append(eff_upper)

    total = 0.0
    for a, b in zip(edges[:-1], edges[1:]):
        half = 0.5 * (b - a)
        mid = 0.5 * (a + b)
        pts = mid + half * _GL32_X
        total += half * float(np.dot(_GL32_W, func(pts)))
    return total


def _eval_debye_point(T: float, theta_D: float, n_atoms: float) -> dict[str, Any]:
    R = CODATA["R"]
    dp_limit = 3.0 * n_atoms * R
    inf_cv_integral = (4.0 * (math.pi ** 4)) / 15.0

    if T == 0.0:
        return {
            "T_K": 0.0,
            "T_over_theta_D": 0.0,
            "x_D": None,
            "Cv_J_mol_K": 0.0,
            "Cv_over_3nR": 0.0,
            "dulong_petit_limit_J_mol_K": dp_limit,
            "low_T_asymptotic_Cv_J_mol_K": 0.0,
            "low_T_ratio_to_asymptotic": 1.0,
            "vibrational_energy_U_minus_U0_J_mol": 0.0,
            "debye_integral_value": inf_cv_integral,
            "debye_integral_inf_limit": inf_cv_integral,
        }

    t_ratio = T / theta_D
    x_D = theta_D / T
    if x_D >= 65.0:
        cv_int = inf_cv_integral
        u_int = (math.pi ** 4) / 15.0
    else:
        cv_int = _composite_gl_integrate(_debye_cv_integrand, x_D)
        u_int = _composite_gl_integrate(_debye_energy_integrand, x_D)

    cv = 9.0 * n_atoms * R * (t_ratio ** 3) * cv_int
    low_t_asymp = (12.0 * (math.pi ** 4) / 5.0) * n_atoms * R * (t_ratio ** 3)
    u_vib = 9.0 * n_atoms * R * T * (t_ratio ** 3) * u_int

    return {
        "T_K": T,
        "T_over_theta_D": t_ratio,
        "x_D": x_D,
        "Cv_J_mol_K": cv,
        "Cv_over_3nR": cv / dp_limit,
        "dulong_petit_limit_J_mol_K": dp_limit,
        "low_T_asymptotic_Cv_J_mol_K": low_t_asymp,
        "low_T_ratio_to_asymptotic": (cv / low_t_asymp) if low_t_asymp > 0.0 else None,
        "vibrational_energy_U_minus_U0_J_mol": u_vib,
        "debye_integral_value": cv_int,
        "debye_integral_inf_limit": inf_cv_integral,
    }


def _solve_debye_heat_capacity(params: dict[str, Any]) -> dict[str, Any]:
    theta_D = _as_positive_float(
        params.get("theta_D_K", params.get("debye_temperature_K", params.get("theta_D"))),
        "theta_D_K",
    )
    n_atoms = _as_positive_float(params.get("atoms_per_formula_unit", params.get("n_atoms", 1.0)), "atoms_per_formula_unit")

    if "temperatures_K" in params and params["temperatures_K"] is not None:
        raw_temps = params["temperatures_K"]
        if not isinstance(raw_temps, list) or not raw_temps or len(raw_temps) > _MAX_TEMP_POINTS:
            raise ValueError(f"'temperatures_K' must be a non-empty list of <= {_MAX_TEMP_POINTS} temperatures")
        temps = [_as_nonneg_float(t, f"temperatures_K[{i}]") for i, t in enumerate(raw_temps)]
        points = [_eval_debye_point(t, theta_D, n_atoms) for t in temps]
        return {
            "ok": True,
            "theta_D_K": theta_D,
            "atoms_per_formula_unit": n_atoms,
            "dulong_petit_limit_J_mol_K": 3.0 * n_atoms * CODATA["R"],
            "quadrature": "composite_gauss_legendre_32pt",
            "points": points,
        }

    T = _as_nonneg_float(params.get("T_K", params.get("T")), "T_K")
    pt = _eval_debye_point(T, theta_D, n_atoms)
    return {
        "ok": True,
        "theta_D_K": theta_D,
        "atoms_per_formula_unit": n_atoms,
        "quadrature": "composite_gauss_legendre_32pt",
        **pt,
    }


def solve_crystallography_solid_state(params: dict[str, Any]) -> dict[str, Any]:
    op = str(params.get("op", "")).lower().strip()
    if not op:
        if any(k in params for k in ("theta_D_K", "debye_temperature_K", "theta_D")):
            op = "debye_heat_capacity"
        elif any(k in params for k in ("n_m3", "n_cm3", "valence_electrons_per_cell")):
            op = "fermi_gas"
        else:
            op = "crystallography"

    if op in ("crystallography", "xrd", "lattice", "structure_factor", "bragg"):
        return _solve_crystallography(params)
    if op in ("fermi_gas", "free_electron", "sommerfeld", "fermi"):
        return _solve_fermi_gas(params)
    if op in ("debye_heat_capacity", "debye", "heat_capacity", "thermal"):
        return _solve_debye_heat_capacity(params)
    return {
        "ok": False,
        "error": (
            f"Unknown crystallography_solid_state op '{op}'; "
            "use crystallography, fermi_gas, or debye_heat_capacity"
        ),
    }


# ---------------------------------------------------------------------------
# Unified Dispatchers
# ---------------------------------------------------------------------------
def tool_chemistry_materials_thermo_oracle(mode: str, params: dict[str, Any]) -> dict[str, Any]:
    """Direct mode/params dispatcher matching the Lab's standalone oracle convention."""
    try:
        if not isinstance(params, dict):
            return {"ok": False, "error": "params must be a dictionary"}
        m = str(mode or "").lower().strip()
        if m == "stoichiometry_and_balancer":
            return _to_json_safe(solve_stoichiometry_and_balancer(params))
        if m == "equilibrium_electrochem_thermo":
            return _to_json_safe(solve_equilibrium_electrochem_thermo(params))
        if m == "crystallography_solid_state":
            return _to_json_safe(solve_crystallography_solid_state(params))
        return {
            "ok": False,
            "error": (
                f"Unknown chemistry_materials_thermo_oracle mode '{mode}'; expected one of: "
                "stoichiometry_and_balancer, equilibrium_electrochem_thermo, crystallography_solid_state"
            ),
        }
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def run_chemistry_materials_thermo_oracle(args: dict[str, Any] | str) -> dict[str, Any]:
    """OpenAI tool-call dispatcher accepting {'mode': ..., 'params': ...} or JSON string."""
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

        return tool_chemistry_materials_thermo_oracle(mode, params)
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
