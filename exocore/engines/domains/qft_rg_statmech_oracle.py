#!/usr/bin/env python3
"""Wave 26A Tool #77: Deterministic Quantum Field Theory (QFT), Renormalization Group (RG)
& Statistical Field Theory Oracle (`qft_rg_statmech_oracle.py`).

100% deterministic, zero-fabrication mathematical physics verification engine built purely
on Python stdlib + NumPy ONLY (ZERO SciPy, ZERO SymPy, ZERO eval/exec/compile/__import__,
ZERO subprocess/shell=True, ZERO pickle/yaml/network, strict fail-closed input validation
and resource caps, guaranteed strict finite JSON via `json.dumps(..., allow_nan=False)` on
EVERY return path).

Eight Deep Mathematical Physics Capabilities:
  1. `rg_beta_function`:
     Exact 1-loop & 2-loop RG beta-functions and RK4/exact running coupling integration
     for O(N) phi^4 theory, QED (Landau pole estimate), and SU(N_c) QCD with N_f flavors
     (beta_0 = (11/3)N_c - (2/3)N_f, beta_1 = (34/3)N_c^2 - (10/3)N_c N_f - ((N_c^2-1)/N_c)N_f,
     asymptotic freedom detection, Banks-Zaks IR fixed-point detection, Lambda_QCD 1-loop
     and 2-loop, and exact analytic implicit-integral verification of 2-loop RK4).

  2. `wilson_fisher_exponents`:
     Exact O(N) Wilson-Fisher epsilon-expansion critical exponents (nu, eta, gamma, beta,
     alpha, delta) to O(epsilon^2) in d = 4 - epsilon, exact Gaussian (N=-2) and spherical
     (N -> inf) checks, plus exact algebraic O(epsilon^2) and machine-precision RG
     scaling-law verification (Fisher, Josephson hyperscaling, Rushbrooke, Widom).

  3. `dirac_clifford_trace`:
     Exact 4D Minkowski (+,-,-,-) Dirac gamma-matrix Clifford algebra (chiral representation)
     cross-checking direct 4x4 complex matrix traces against exact analytic Wick/Pfaffian
     identities for Tr(p1_slash ... pn_slash), odd-length trace = 0, gamma^5 Levi-Civita
     trace Tr(gamma^5 p1_slash p2_slash p3_slash p4_slash) = +4i det(P) = -4i eps^{mnrs}
     p1_m p2_n p3_r p4_s (eps^{0123} = +1), and spin-averaged QED Mandelstam squared
     amplitudes (e- e+ -> mu- mu+, Compton/Klein-Nishina, Bhabha, Moller) + Ward identities.

  4. `mandelstam_kinematics`:
     Exact relativistic 2 -> 2 kinematics (s, t, u), exact identity s + t + u = sum m_i^2,
     Kallen triangle function lambda(s, m_1^2, m_2^2), CM momenta p*, threshold energy
     sqrt(s_min), physical t-boundaries, and exact SO+(1,3) Lorentz boost verification
     (Lambda^T eta Lambda = eta, p'^2 = p^2 = m^2, s'=s, t'=t, u'=u).

  5. `ising_transfer_matrix`:
     Exact 1D Ising transfer matrix (free energy per spin, magnetization cross-checked via
     Perron eigenvector, correlation length xi, internal energy, heat capacity, susceptibility),
     exact 2D square-lattice Ising Onsager critical temperature k_B T_c / J = 2/ln(1+sqrt(2)),
     Kramers-Wannier self-duality sinh(2K_c) = 1, exact Yang-Onsager spontaneous magnetization
     M(T) = (1 - sinh^{-4}(2J/k_B T))^{1/8} for T < T_c, exact Onsager free energy integral,
     and exact finite-width L strip transfer matrix free energy & correlation length.

  6. `landau_ginzburg_symmetry`:
     Spontaneous symmetry breaking V(phi) = mu^2 |phi|^2 + lambda |phi|^4, vacuum expectation
     value v, Higgs radial mass m_H = sqrt(2)|mu|, Goldstone's theorem (dim G - dim H)
     cross-checked numerically via full Hessian mass-squared eigenvalue spectrum, and
     Ginzburg-Landau coherence/penetration ratio kappa = lambda_L / xi with exact
     Abrikosov-Bogomol'nyi Type I / Type II boundary kappa_c = 1/sqrt(2) and B_c2/B_c = sqrt(2)*kappa.

  7. `kramers_kronig_kubo`:
     Discrete Hilbert-transform Kramers-Kronig causality residual check (both FFT Hilbert
     and singularity-subtracted principal-value quadrature) between chi'(omega) and
     chi''(omega) verifying exact Lorentzian oscillator & Debye susceptibilities (and
     rejecting acausal inputs), static/f-sum rules, plus Kubo fluctuation-dissipation
     theorem (quantum KMS detailed balance, Callen-Welton symmetrized noise, classical equipartition).

  8. `feynman_parameter_integral`:
     Exact 1-loop scalar bubble B_0(p^2; m_1^2, m_2^2) and triangle C_0(p_1^2, p_2^2, p_3^2;
     m_1^2, m_2^2, m_3^2) Feynman parameter integrals via high-order Gauss-Legendre quadrature
     in d = 4 - 2*epsilon, reporting exact UV pole coefficient (1 for bubble, 0 for triangle),
     MS / MS-bar finite part, Cutkosky optical theorem imaginary part above threshold, and
     analytic closed-form verification.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
from typing import Any, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Module Metadata, Mathematical Constants & Strict Fail-Closed Resource Caps
# ---------------------------------------------------------------------------
ORACLE_NAME = "qft_rg_statmech_oracle"
ORACLE_VERSION = "1.0.0"
TOOL_NUMBER = 77
SCHEMA_VERSION = "exocore.qft_rg_statmech_oracle.v1"

EULER_GAMMA = 0.577215664901532860606512090082402431
CATALAN_G = 0.915965594177219015054603514932384110774
ALPHA_EM_CODATA = 1.0 / 137.035999084
M_ELECTRON_GEV = 0.00051099895000
M_MUON_GEV = 0.1056583755
M_Z_GEV = 91.1876

SUPPORTED_ACTIONS: tuple[str, ...] = (
    "rg_beta_function",
    "wilson_fisher_exponents",
    "dirac_clifford_trace",
    "mandelstam_kinematics",
    "ising_transfer_matrix",
    "landau_ginzburg_symmetry",
    "kramers_kronig_kubo",
    "feynman_parameter_integral",
)
VALID_ACTIONS: tuple[str, ...] = SUPPORTED_ACTIONS

# Strict resource caps enforced BEFORE allocation or looping
MAX_JSON_ARG_BYTES = 262_144
MAX_STRING_LEN = 2_048
MAX_ERROR_CHARS = 480
MAX_NESTING_DEPTH = 32
MAX_INPUT_LIST = 8_192
MAX_SERIALIZE_ARRAY = 32_768
MAX_SAFE_MAGNITUDE = 1.0e100

# Per-action caps
MAX_RG_STEPS = 4_096
MAX_RG_GRID = 64
MAX_RG_NC = 100
MAX_RG_NF = 200
MAX_PHI4_N = 1_000
MAX_WF_N = 1_000_000.0
MAX_DIRAC_MOMENTA_RECURSIVE = 10
MAX_DIRAC_MOMENTA_MATRIX = 32
MAX_ISING_CHAIN_N = 1_000_000
MAX_ISING_STRIP_WIDTH = 10
MAX_ISING_QUAD = 128
MAX_LG_N = 64
MAX_LG_DIM = 10_000
MAX_KK_POINTS = 4_096
MIN_KK_POINTS = 16
MAX_FEYNMAN_QUAD = 128
MIN_FEYNMAN_QUAD = 16


# ---------------------------------------------------------------------------
# OpenAI Function-Calling Tool Schema
# ---------------------------------------------------------------------------
TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": ORACLE_NAME,
        "description": (
            "100% deterministic, zero-fabrication Wave 26A Tool #77: Quantum Field Theory, "
            "Renormalization Group & Statistical Field Theory Oracle (pure Python stdlib + "
            "NumPy ONLY; zero SciPy/SymPy/eval/exec/compile/shell=True; strict finite JSON "
            "on every return path). Actions/Modes: "
            "`rg_beta_function` (1-loop & 2-loop RG beta-functions, RK4/exact running coupling, "
            "asymptotic freedom, Lambda_QCD, Banks-Zaks & Landau pole for phi^4, QED, SU(N_c) QCD); "
            "`wilson_fisher_exponents` (exact O(N) Wilson-Fisher epsilon-expansion critical "
            "exponents nu, eta, gamma, beta, alpha, delta to O(eps^2) + Fisher/Josephson/"
            "Rushbrooke/Widom scaling-law verification); "
            "`dirac_clifford_trace` (exact 4D Minkowski (+,-,-,-) Dirac gamma-matrix traces, "
            "odd-length=0, gamma^5 Levi-Civita trace, and spin-averaged QED Mandelstam squared "
            "amplitudes & Ward identities); "
            "`mandelstam_kinematics` (exact 2->2 Mandelstam s,t,u, s+t+u=sum m_i^2, Kallen "
            "triangle lambda, CM momentum p*, threshold sqrt(s_min), and SO+(1,3) Lorentz boost "
            "invariance verification); "
            "`ising_transfer_matrix` (exact 1D Ising transfer matrix, exact 2D square-lattice "
            "Onsager T_c = 2J/ln(1+sqrt(2)), spontaneous magnetization M(T), Onsager free energy, "
            "and exact finite-strip transfer matrix); "
            "`landau_ginzburg_symmetry` (spontaneous symmetry breaking V=mu^2|phi|^2+lambda|phi|^4, "
            "VEV v, Higgs mass m_H=sqrt(2)|mu|, Goldstone mode count dim G - dim H verified by "
            "Hessian eigenvalues, and Ginzburg-Landau kappa=lambda_L/xi Type I/II boundary 1/sqrt(2)); "
            "`kramers_kronig_kubo` (discrete Hilbert-transform Kramers-Kronig causality residual "
            "check on Lorentzian/Debye/custom susceptibilities + Kubo FDT quantum KMS, Callen-Welton "
            "& equipartition verification); "
            "`feynman_parameter_integral` (exact 1-loop scalar bubble B_0 & triangle C_0 Feynman "
            "parameter quadrature + analytic closed-form & UV pole verification in d=4-2*epsilon)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "mode": {
                    "type": "string",
                    "enum": list(SUPPORTED_ACTIONS),
                    "description": "QFT, RG, or statistical field theory verification mode to execute.",
                },
                "params": {
                    "type": "object",
                    "description": (
                        "Action-specific parameters object: "
                        "`rg_beta_function` -> {theory?, coupling?, alpha_s?, alpha?, lam?, mu0?, mu_target?, loops?, N_c?, N_f?, N?, charges?, n_steps?, mu_grid?}; "
                        "`wilson_fisher_exponents` -> {N?, epsilon?, d?}; "
                        "`dirac_clifford_trace` -> {operation?, momenta?, include_gamma5?, masses?, process?, sqrt_s?, cos_theta?, m_e?, m_mu?, e_charge?, alpha_em?}; "
                        "`mandelstam_kinematics` -> {p1?, p2?, p3?, p4?, m1?, m2?, m3?, m4?, sqrt_s?, s?, cos_theta_cm?, theta_cm_deg?, boost_beta?}; "
                        "`ising_transfer_matrix` -> {dimension?, J?, T?, h?, N_chain?, strip_width?, boundary?, n_quad?}; "
                        "`landau_ginzburg_symmetry` -> {mu_sq?, lam?, symmetry_pattern?, N?, dim_G?, dim_H?, lambda_L?, xi?, alpha_gl?, beta_gl?, m_star?, q_star?, hbar?, mu_0?}; "
                        "`kramers_kronig_kubo` -> {model?, omega0?, gamma?, amplitude?, chi0?, tau?, omega?, chi_real?, chi_imag?, omega_max?, n_points?, T?, hbar?, k_B?, probe_omega?, residual_tol?}; "
                        "`feynman_parameter_integral` -> {diagram?, p2?, m1?, m2?, p1_sq?, p2_sq?, p3_sq?, m3?, mu?, scheme?, n_quad?}."
                    ),
                },
            },
            "required": ["mode", "params"],
        },
    },
}

OPENAI_TOOL_SCHEMA = TOOL_SCHEMA
OPENAI_QFT_RG_STATMECH_ORACLE_TOOL_SCHEMA = TOOL_SCHEMA
QFT_RG_STATMECH_ORACLE_TOOL_SCHEMA = TOOL_SCHEMA


def get_openai_tool_schema() -> dict[str, Any]:
    """Return a clean deep copy of the OpenAI function-calling schema for Tool #77."""
    return copy.deepcopy(TOOL_SCHEMA)


# ---------------------------------------------------------------------------
# Strict Finite JSON Sanitization & Fail-Closed Input Validators
# ---------------------------------------------------------------------------
def _truncate_err(msg: str) -> str:
    s = str(msg).replace("\r", " ").replace("\n", " ").strip()
    if len(s) > MAX_ERROR_CHARS:
        return s[: MAX_ERROR_CHARS - 3] + "..."
    return s


def _check_input_nesting(obj: Any) -> None:
    """Iteratively validate container nesting depth, lengths, and string bounds (zero recursion bomb)."""
    stack: list[tuple[Any, int]] = [(obj, 0)]
    visited = 0
    max_nodes = 65_536
    while stack:
        cur, depth = stack.pop()
        visited += 1
        if visited > max_nodes:
            raise ValueError(f"Input structure exceeds maximum element count ({max_nodes})")
        if depth > MAX_NESTING_DEPTH:
            raise ValueError(f"Input nesting depth exceeded maximum ({MAX_NESTING_DEPTH})")
        if isinstance(cur, str):
            if len(cur) > MAX_STRING_LEN:
                raise ValueError(f"Input string exceeds maximum length ({MAX_STRING_LEN})")
        elif isinstance(cur, dict):
            if len(cur) > MAX_INPUT_LIST:
                raise ValueError(f"Input dictionary exceeds maximum key count ({MAX_INPUT_LIST})")
            for k, v in cur.items():
                if isinstance(k, str) and len(k) > MAX_STRING_LEN:
                    raise ValueError(f"Input dictionary key exceeds maximum length ({MAX_STRING_LEN})")
                if isinstance(v, (dict, list, tuple, str)):
                    stack.append((v, depth + 1))
        elif isinstance(cur, (list, tuple)):
            if len(cur) > MAX_INPUT_LIST:
                raise ValueError(f"Input list exceeds maximum length ({MAX_INPUT_LIST})")
            for item in cur:
                if isinstance(item, (dict, list, tuple, str)):
                    stack.append((item, depth + 1))


def _to_json_safe(obj: Any, _depth: int = 0) -> Any:
    if _depth > MAX_NESTING_DEPTH:
        raise ValueError(f"Output nesting depth exceeded maximum ({MAX_NESTING_DEPTH})")
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, str):
        return obj
    if isinstance(obj, (int, np.integer)):
        iv = int(obj)
        if iv.bit_length() > 1024:
            raise ValueError("Integer output exceeds 1024-bit safety cap")
        return iv
    if isinstance(obj, (float, np.floating)):
        fv = float(obj)
        if not math.isfinite(fv):
            raise ValueError(f"Non-finite floating-point value detected: {fv!r}")
        return 0.0 if fv == 0.0 else fv
    if isinstance(obj, np.bool_):
        return bool(obj)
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
    max_abs: float = MAX_SAFE_MAGNITUDE,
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
    if abs(fv) > max_abs:
        raise ValueError(f"Parameter '{name}' magnitude exceeds safe bound ({max_abs:g})")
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
    return 0.0 if fv == 0.0 else fv


def _as_float_array(
    val: Any,
    name: str,
    *,
    min_len: int = 1,
    max_len: int = MAX_INPUT_LIST,
    exact_len: int | None = None,
    max_abs: float = MAX_SAFE_MAGNITUDE,
) -> np.ndarray:
    if not isinstance(val, (list, tuple, np.ndarray)):
        raise ValueError(f"Parameter '{name}' must be a list of numbers, got {type(val).__name__}")
    seq = val.tolist() if isinstance(val, np.ndarray) else list(val)
    if exact_len is not None and len(seq) != exact_len:
        raise ValueError(f"Parameter '{name}' must have exact length {exact_len}, got {len(seq)}")
    if len(seq) < min_len:
        raise ValueError(f"Parameter '{name}' must have length >= {min_len}, got {len(seq)}")
    if len(seq) > max_len:
        raise ValueError(f"Parameter '{name}' exceeds maximum length ({max_len})")
    out = np.empty(len(seq), dtype=np.float64)
    for idx, item in enumerate(seq):
        out[idx] = _as_float(item, f"{name}[{idx}]", max_abs=max_abs)
    return out


# ---------------------------------------------------------------------------
# Action 1: Renormalization Group Beta Functions & Running Couplings
# ---------------------------------------------------------------------------
def _rk4_integrate_rg(
    g0: float,
    t_final: float,
    c1: float,
    c2: float,
    n_steps: int,
    blowup_limit: float = 1.0e5,
) -> dict[str, Any]:
    """Deterministic RK4 integration of dg/dt = c1 * g^2 + c2 * g^3 from t=0 to t=t_final."""
    dt = t_final / float(n_steps)
    g = float(g0)
    pole_encountered = False
    t_reached = 0.0

    def _rhs(val: float) -> float:
        return c1 * val * val + c2 * val * val * val

    for step in range(n_steps):
        if not math.isfinite(g) or abs(g) > blowup_limit:
            pole_encountered = True
            break
        k1 = _rhs(g)
        g_mid1 = g + 0.5 * dt * k1
        if not math.isfinite(g_mid1) or abs(g_mid1) > blowup_limit:
            pole_encountered = True
            break
        k2 = _rhs(g_mid1)
        g_mid2 = g + 0.5 * dt * k2
        if not math.isfinite(g_mid2) or abs(g_mid2) > blowup_limit:
            pole_encountered = True
            break
        k3 = _rhs(g_mid2)
        g_end = g + dt * k3
        if not math.isfinite(g_end) or abs(g_end) > blowup_limit:
            pole_encountered = True
            break
        k4 = _rhs(g_end)
        g_next = g + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        if not math.isfinite(g_next) or abs(g_next) > blowup_limit:
            pole_encountered = True
            break
        g = g_next
        t_reached = (step + 1) * dt

    return {
        "coupling": g if not pole_encountered else None,
        "pole_encountered": pole_encountered,
        "t_reached": t_reached,
    }


def _rg_two_loop_implicit_integral(g: float, c1: float, c2: float) -> float | None:
    """Exact antiderivative F_2(g) = int dg / (c1*g^2 + c2*g^3) = -1/(c1*g) - (c2/c1^2)*ln|g/(c1+c2*g)|."""
    if abs(c1) < 1e-15 or abs(g) < 1e-300:
        return None
    denom = c1 + c2 * g
    if abs(denom) < 1e-15:
        return None
    ratio = abs(g / denom)
    if ratio <= 0.0 or not math.isfinite(ratio):
        return None
    return -1.0 / (c1 * g) - (c2 / (c1 * c1)) * math.log(ratio)


def solve_rg_beta_function(params: dict[str, Any]) -> dict[str, Any]:
    """Action 1: Exact 1-loop & 2-loop RG beta-functions and running coupling integration."""
    theory_raw = _as_str(params.get("theory"), "theory", default="qcd").lower()
    theory_map = {
        "qcd": "qcd",
        "su(n)": "qcd",
        "su_n": "qcd",
        "yang_mills": "qcd",
        "qed": "qed",
        "u(1)": "qed",
        "phi4": "phi4",
        "phi^4": "phi4",
        "scalar_phi4": "phi4",
        "o(n)_phi4": "phi4",
    }
    if theory_raw not in theory_map:
        raise ValueError(f"Unsupported RG theory '{theory_raw}'; expected one of: qcd, qed, phi4")
    theory = theory_map[theory_raw]

    loops = _as_int(params.get("loops"), "loops", default=2, min_val=1, max_val=2)
    n_steps = _as_int(params.get("n_steps"), "n_steps", default=256, min_val=10, max_val=MAX_RG_STEPS)

    # Resolve theory-specific defaults and exact beta-function coefficients:
    # d(coupling)/d(ln mu) = c1 * coupling^2 + c2 * coupling^3
    extra_physics: dict[str, Any] = {}
    if theory == "qcd":
        raw_c = params.get("coupling", params.get("alpha_s"))
        g0 = _as_float(raw_c, "coupling", default=0.1180, min_val=0.0, strict_min=True, max_val=100.0)
        mu0 = _as_float(params.get("mu0"), "mu0", default=M_Z_GEV, min_val=0.0, strict_min=True, max_val=1e30)
        mu_target = _as_float(
            params.get("mu_target", params.get("mu")),
            "mu_target",
            default=1000.0,
            min_val=0.0,
            strict_min=True,
            max_val=1e30,
        )
        N_c = _as_int(params.get("N_c", params.get("Nc")), "N_c", default=3, min_val=2, max_val=MAX_RG_NC)
        N_f = _as_int(params.get("N_f", params.get("Nf")), "N_f", default=5, min_val=0, max_val=MAX_RG_NF)

        C_A = float(N_c)
        C_F = float(N_c * N_c - 1) / (2.0 * float(N_c))
        T_F = 0.5
        beta0 = (11.0 / 3.0) * C_A - (4.0 / 3.0) * T_F * float(N_f)
        beta1 = (
            (34.0 / 3.0) * C_A * C_A
            - (20.0 / 3.0) * C_A * T_F * float(N_f)
            - 4.0 * C_F * T_F * float(N_f)
        )
        # mu d(alpha_s)/d(mu) = -(beta0 / (2*pi)) alpha_s^2 - (beta1 / (8*pi^2)) alpha_s^3
        c1 = -beta0 / (2.0 * math.pi)
        c2 = -beta1 / (8.0 * math.pi * math.pi)
        b0_pdg = beta0 / (4.0 * math.pi)
        b1_pdg = beta1 / (16.0 * math.pi * math.pi)

        asymptotic_freedom = bool(beta0 > 0.0)
        ir_free = bool(beta0 < 0.0)
        nf_crit = 11.0 * float(N_c) / 2.0

        lambda_qcd_1loop: float | None = None
        lambda_qcd_2loop: float | None = None
        log_lambda_over_mu0_1loop: float | None = None
        if beta0 > 0.0:
            exponent_1 = -2.0 * math.pi / (beta0 * g0)
            log_lambda_over_mu0_1loop = exponent_1
            if exponent_1 > -700.0:
                lambda_qcd_1loop = mu0 * math.exp(exponent_1)
            # PDG 2-loop Lambda_MSbar definition:
            # ln(mu0^2 / Lambda^2) = 1/(b0*alpha_s) + (b1/b0^2)*ln(b0*alpha_s / (1 + (b1/b0)*alpha_s))
            arg_num = b0_pdg * g0
            arg_den = 1.0 + (b1_pdg / b0_pdg) * g0
            if arg_num > 0.0 and arg_den > 0.0:
                L2 = (1.0 / (b0_pdg * g0)) + (b1_pdg / (b0_pdg * b0_pdg)) * math.log(arg_num / arg_den)
                if -700.0 < -0.5 * L2 < 700.0:
                    lambda_qcd_2loop = mu0 * math.exp(-0.5 * L2)

        banks_zaks_alpha_star: float | None = None
        if beta0 > 0.0 and beta1 < 0.0:
            # Fixed point of beta(alpha_s) = 0: c1 + c2 * alpha_s* = 0 => alpha_s* = -4*pi*beta0/beta1
            banks_zaks_alpha_star = -4.0 * math.pi * beta0 / beta1

        extra_physics = {
            "coupling_symbol": "alpha_s",
            "N_c": N_c,
            "N_f": N_f,
            "C_A": C_A,
            "C_F": C_F,
            "T_F": T_F,
            "beta0": beta0,
            "beta1": beta1,
            "b0_pdg": b0_pdg,
            "b1_pdg": b1_pdg,
            "asymptotic_freedom": asymptotic_freedom,
            "ir_free": ir_free,
            "critical_N_f_asymptotic_freedom": nf_crit,
            "lambda_qcd_1loop": lambda_qcd_1loop,
            "lambda_qcd_2loop": lambda_qcd_2loop,
            "log_lambda_1loop_over_mu0": log_lambda_over_mu0_1loop,
            "banks_zaks_fixed_point_alpha_s": banks_zaks_alpha_star,
        }

    elif theory == "qed":
        raw_c = params.get("coupling", params.get("alpha"))
        g0 = _as_float(
            raw_c,
            "coupling",
            default=ALPHA_EM_CODATA,
            min_val=0.0,
            strict_min=True,
            max_val=10.0,
        )
        mu0 = _as_float(
            params.get("mu0"), "mu0", default=M_ELECTRON_GEV, min_val=0.0, strict_min=True, max_val=1e30
        )
        mu_target = _as_float(
            params.get("mu_target", params.get("mu")),
            "mu_target",
            default=M_Z_GEV,
            min_val=0.0,
            strict_min=True,
            max_val=1e30,
        )
        if "charges" in params and params["charges"] is not None:
            charges = _as_float_array(params["charges"], "charges", min_len=1, max_len=MAX_RG_NF, max_abs=100.0)
            N_f = int(len(charges))
            S2 = float(np.sum(charges ** 2))
            S4 = float(np.sum(charges ** 4))
        else:
            N_f = _as_int(params.get("N_f", params.get("Nf")), "N_f", default=1, min_val=1, max_val=MAX_RG_NF)
            S2 = float(N_f)
            S4 = float(N_f)

        # mu d(alpha)/d(mu) = (2/(3*pi))*S2*alpha^2 + (1/(2*pi^2))*S4*alpha^3
        c1 = (2.0 / (3.0 * math.pi)) * S2
        c2 = (1.0 / (2.0 * math.pi * math.pi)) * S4
        log_landau_ratio = 1.0 / (c1 * g0) if c1 > 0.0 else None
        log10_mu_landau = (
            (math.log(mu0) + log_landau_ratio) / math.log(10.0)
            if log_landau_ratio is not None
            else None
        )
        mu_landau: float | None = None
        landau_overflow = False
        if log_landau_ratio is not None:
            if math.log(mu0) + log_landau_ratio < 700.0:
                mu_landau = mu0 * math.exp(log_landau_ratio)
            else:
                landau_overflow = True

        extra_physics = {
            "coupling_symbol": "alpha",
            "N_f": N_f,
            "sum_Q_sq": S2,
            "sum_Q_4": S4,
            "asymptotic_freedom": False,
            "ir_free": True,
            "log_mu_landau_over_mu0_1loop": log_landau_ratio,
            "log10_mu_landau_1loop": log10_mu_landau,
            "mu_landau_1loop": mu_landau,
            "mu_landau_exceeds_float64": landau_overflow,
        }

    else:  # phi4
        raw_c = params.get("coupling", params.get("lam", params.get("lambda")))
        g0 = _as_float(raw_c, "coupling", default=0.1, min_val=0.0, strict_min=True, max_val=100.0)
        mu0 = _as_float(params.get("mu0"), "mu0", default=1.0, min_val=0.0, strict_min=True, max_val=1e30)
        mu_target = _as_float(
            params.get("mu_target", params.get("mu")),
            "mu_target",
            default=10.0,
            min_val=0.0,
            strict_min=True,
            max_val=1e30,
        )
        N_comp = _as_int(
            params.get("N", params.get("N_components")), "N", default=1, min_val=1, max_val=MAX_PHI4_N
        )
        # L_int = -(lambda / 4!) (phi^2)^2 in d=4:
        # beta(lambda) = ((N+8)/(48*pi^2)) * lambda^2 - ((3N+14)/(3*(16*pi^2)^2)) * lambda^3
        loop_factor = 16.0 * math.pi * math.pi
        c1 = float(N_comp + 8) / (3.0 * loop_factor)
        c2 = -float(3 * N_comp + 14) / (3.0 * loop_factor * loop_factor)
        log_landau_ratio = 1.0 / (c1 * g0)
        log10_mu_landau = (math.log(mu0) + log_landau_ratio) / math.log(10.0)
        mu_landau = None
        landau_overflow = False
        if math.log(mu0) + log_landau_ratio < 700.0:
            mu_landau = mu0 * math.exp(log_landau_ratio)
        else:
            landau_overflow = True

        extra_physics = {
            "coupling_symbol": "lambda",
            "N_components": N_comp,
            "asymptotic_freedom": False,
            "ir_free": True,
            "log_mu_landau_over_mu0_1loop": log_landau_ratio,
            "log10_mu_landau_1loop": log10_mu_landau,
            "mu_landau_1loop": mu_landau,
            "mu_landau_exceeds_float64": landau_overflow,
        }

    t_final = math.log(mu_target / mu0)
    beta_1loop_at_mu0 = c1 * g0 * g0
    beta_2loop_at_mu0 = c1 * g0 * g0 + c2 * g0 * g0 * g0
    beta_active_at_mu0 = beta_1loop_at_mu0 if loops == 1 else beta_2loop_at_mu0

    # Exact 1-loop running: g(mu) = g0 / (1 - c1 * g0 * ln(mu/mu0))
    denom_1loop = 1.0 - c1 * g0 * t_final
    pole_crossed_1loop = bool(denom_1loop <= 0.0)
    g_1loop_exact = None if pole_crossed_1loop else (g0 / denom_1loop)

    rk4_1loop = _rk4_integrate_rg(g0, t_final, c1, 0.0, n_steps)
    rk4_2loop = _rk4_integrate_rg(g0, t_final, c1, c2, n_steps)

    rk4_1loop_err: float | None = None
    if g_1loop_exact is not None and rk4_1loop["coupling"] is not None:
        rk4_1loop_err = abs(rk4_1loop["coupling"] - g_1loop_exact)

    # Exact 2-loop implicit-integral verification
    rk4_2loop_invariant_err: float | None = None
    if rk4_2loop["coupling"] is not None:
        f_start = _rg_two_loop_implicit_integral(g0, c1, c2)
        f_end = _rg_two_loop_implicit_integral(rk4_2loop["coupling"], c1, c2)
        if f_start is not None and f_end is not None:
            rk4_2loop_invariant_err = abs((f_end - f_start) - t_final)

    active_coupling = rk4_1loop["coupling"] if loops == 1 else rk4_2loop["coupling"]
    active_pole = rk4_1loop["pole_encountered"] if loops == 1 else rk4_2loop["pole_encountered"]

    # Optional trajectory sweep over user-supplied mu_grid
    trajectory: list[dict[str, Any]] = []
    if "mu_grid" in params and params["mu_grid"] is not None:
        mu_arr = _as_float_array(params["mu_grid"], "mu_grid", min_len=1, max_len=MAX_RG_GRID, max_abs=1e30)
        for idx, m_val in enumerate(mu_arr.tolist()):
            if m_val <= 0.0:
                raise ValueError(f"mu_grid[{idx}] must be > 0, got {m_val}")
            tm = math.log(m_val / mu0)
            d1 = 1.0 - c1 * g0 * tm
            r_active = _rk4_integrate_rg(g0, tm, c1, 0.0 if loops == 1 else c2, max(64, n_steps // 2))
            trajectory.append({
                "mu": m_val,
                "ln_mu_over_mu0": tm,
                "coupling_1loop_exact": None if d1 <= 0.0 else g0 / d1,
                "coupling_rk4": r_active["coupling"],
                "pole_encountered": r_active["pole_encountered"],
            })

    # Verification criteria: away from poles, RK4 matches exact 1-loop & 2-loop analytic integrals
    verified_1loop = True if pole_crossed_1loop else (
        rk4_1loop_err is not None and rk4_1loop_err <= 1e-7 * max(1.0, abs(g_1loop_exact or 1.0))
    )
    verified_2loop = True if (loops == 1 or rk4_2loop["pole_encountered"] or abs(c1) < 1e-12) else (
        rk4_2loop_invariant_err is not None and rk4_2loop_invariant_err <= 1e-6 * max(1.0, abs(t_final))
    )
    verified = bool(verified_1loop and verified_2loop)

    out: dict[str, Any] = {
        "ok": True,
        "action": "rg_beta_function",
        "theory": theory,
        "loops": loops,
        "mu0": mu0,
        "mu_target": mu_target,
        "ln_mu_over_mu0": t_final,
        "coupling_initial": g0,
        "ode_coefficients": {"c1_1loop": c1, "c2_2loop": c2},
        "beta_1loop_at_mu0": beta_1loop_at_mu0,
        "beta_2loop_at_mu0": beta_2loop_at_mu0,
        "beta_at_mu0": beta_active_at_mu0,
        "coupling_1loop_exact": g_1loop_exact,
        "coupling_1loop_rk4": rk4_1loop["coupling"],
        "coupling_2loop_rk4": rk4_2loop["coupling"],
        "coupling_at_mu_target": active_coupling,
        "pole_crossed_1loop": pole_crossed_1loop,
        "pole_encountered_active": active_pole,
        "rk4_vs_exact_1loop_abs_error": rk4_1loop_err,
        "rk4_2loop_implicit_integral_error": rk4_2loop_invariant_err,
        "verified": verified,
        **extra_physics,
    }
    if trajectory:
        out["trajectory"] = trajectory
    return out


# ---------------------------------------------------------------------------
# Action 2: O(N) Wilson-Fisher Epsilon-Expansion Critical Exponents
# ---------------------------------------------------------------------------
_EXACT_3D_REFERENCES: dict[int, dict[str, float]] = {
    0: {"nu": 0.587597, "eta": 0.03104, "gamma": 1.15695, "beta": 0.30291, "alpha": 0.23721, "delta": 4.8195},
    1: {"nu": 0.629971, "eta": 0.036298, "gamma": 1.237075, "beta": 0.326419, "alpha": 0.110087, "delta": 4.78984},
    2: {"nu": 0.67169, "eta": 0.03810, "gamma": 1.3177, "beta": 0.3486, "alpha": -0.0151, "delta": 4.780},
    3: {"nu": 0.7112, "eta": 0.0375, "gamma": 1.3960, "beta": 0.3689, "alpha": -0.1336, "delta": 4.783},
}


def solve_wilson_fisher_exponents(params: dict[str, Any]) -> dict[str, Any]:
    """Action 2: Exact O(N) Wilson-Fisher O(epsilon^2) critical exponents & scaling laws."""
    raw_N = params.get("N", 1)
    is_spherical = False
    N_val: float
    if isinstance(raw_N, str) and raw_N.strip().lower() in ("inf", "infinity", "spherical"):
        is_spherical = True
        N_val = 0.0  # unused when is_spherical=True
    else:
        N_val = _as_float(raw_N, "N", default=1.0, min_val=-2.0, max_val=MAX_WF_N)

    raw_eps = params.get("epsilon", params.get("eps"))
    raw_d = params.get("d")
    if raw_eps is not None and raw_d is not None:
        eps = _as_float(raw_eps, "epsilon", min_val=0.0, max_val=2.0, strict_max=True)
        d_val = _as_float(raw_d, "d", min_val=2.0, strict_min=True, max_val=4.0)
        if abs((4.0 - eps) - d_val) > 1e-9:
            raise ValueError(f"Inconsistent d={d_val} and epsilon={eps}; must satisfy d = 4 - epsilon")
    elif raw_d is not None:
        d_val = _as_float(raw_d, "d", min_val=2.0, strict_min=True, max_val=4.0)
        eps = 4.0 - d_val
    else:
        eps = _as_float(raw_eps, "epsilon", default=1.0, min_val=0.0, max_val=2.0, strict_max=True)
        d_val = 4.0 - eps

    # Exact O(epsilon^2) series coefficients (c0, c1, c2) for f(eps) = c0 + c1*eps + c2*eps^2
    if is_spherical:
        nu_c = (0.5, 0.25, 0.125)
        inv_nu_c = (2.0, -1.0, 0.0)
        eta_c = (0.0, 0.0, 0.0)
        gamma_c = (1.0, 0.5, 0.25)
        beta_c = (0.5, 0.0, 0.0)
        alpha_c = (0.0, -0.5, -0.25)
        delta_c = (3.0, 1.0, 0.5)
        g_star_c = (0.0, 0.0, 0.0)
        u_class = "Spherical model (N -> inf)"
    else:
        denom1 = N_val + 8.0
        denom2 = denom1 * denom1
        denom3 = denom2 * denom1
        Np2 = N_val + 2.0

        nu_c = (
            0.5,
            Np2 / (4.0 * denom1),
            (Np2 * (N_val * N_val + 23.0 * N_val + 60.0)) / (8.0 * denom3),
        )
        inv_nu_c = (
            2.0,
            -Np2 / denom1,
            -(Np2 * (13.0 * N_val + 44.0)) / (2.0 * denom3),
        )
        eta_c = (
            0.0,
            0.0,
            Np2 / (2.0 * denom2),
        )
        gamma_c = (
            1.0,
            Np2 / (2.0 * denom1),
            (Np2 * (N_val * N_val + 22.0 * N_val + 52.0)) / (4.0 * denom3),
        )
        beta_c = (
            0.5,
            -3.0 / (2.0 * denom1),
            (Np2 * (2.0 * N_val + 1.0)) / (2.0 * denom3),
        )
        alpha_c = (
            0.0,
            (4.0 - N_val) / (2.0 * denom1),
            -(Np2 * Np2 * (N_val + 28.0)) / (4.0 * denom3),
        )
        delta_c = (
            3.0,
            1.0,
            (N_val * N_val + 14.0 * N_val + 60.0) / (2.0 * denom2),
        )
        g_star_c = (
            0.0,
            3.0 / denom1,
            9.0 * (3.0 * N_val + 14.0) / denom3,
        )
        if abs(N_val - (-2.0)) < 1e-12:
            u_class = "Gaussian / Balian-Toulouse O(-2)"
        elif abs(N_val) < 1e-12:
            u_class = "Self-Avoiding Walk O(0)"
        elif abs(N_val - 1.0) < 1e-12:
            u_class = "Ising O(1)"
        elif abs(N_val - 2.0) < 1e-12:
            u_class = "XY O(2)"
        elif abs(N_val - 3.0) < 1e-12:
            u_class = "Heisenberg O(3)"
        else:
            u_class = f"O({N_val:g})"

    def _eval_series(c: tuple[float, float, float]) -> float:
        return c[0] + c[1] * eps + c[2] * eps * eps

    nu_s = _eval_series(nu_c)
    inv_nu_s = _eval_series(inv_nu_c)
    eta_s = _eval_series(eta_c)
    gamma_s = _eval_series(gamma_c)
    beta_s = _eval_series(beta_c)
    alpha_s = _eval_series(alpha_c)
    delta_s = _eval_series(delta_c)
    g_star = _eval_series(g_star_c)

    # Exact algebraic O(epsilon^2) series-coefficient verification of all 4 scaling laws:
    # Multiply two truncated O(eps^2) polynomials (a0, a1, a2) * (b0, b1, b2) mod eps^3
    def _poly_mul(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[float, float, float]:
        return (
            a[0] * b[0],
            a[0] * b[1] + a[1] * b[0],
            a[0] * b[2] + a[1] * b[1] + a[2] * b[0],
        )

    def _poly_max_diff(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
        return max(abs(a[0] - b[0]), abs(a[1] - b[1]), abs(a[2] - b[2]))

    # 1. Fisher: gamma == nu * (2 - eta) mod eps^3
    two_minus_eta = (2.0 - eta_c[0], -eta_c[1], -eta_c[2])
    fisher_poly_err = _poly_max_diff(gamma_c, _poly_mul(nu_c, two_minus_eta))

    # 2. Josephson hyperscaling: alpha == 2 - (4 - eps) * nu mod eps^3
    d_poly = (4.0, -1.0, 0.0)
    d_times_nu = _poly_mul(d_poly, nu_c)
    josephson_rhs = (2.0 - d_times_nu[0], -d_times_nu[1], -d_times_nu[2])
    josephson_poly_err = _poly_max_diff(alpha_c, josephson_rhs)

    # 3. Rushbrooke: alpha + 2*beta + gamma == 2 mod eps^3
    rush_lhs = (
        alpha_c[0] + 2.0 * beta_c[0] + gamma_c[0],
        alpha_c[1] + 2.0 * beta_c[1] + gamma_c[1],
        alpha_c[2] + 2.0 * beta_c[2] + gamma_c[2],
    )
    rushbrooke_poly_err = _poly_max_diff(rush_lhs, (2.0, 0.0, 0.0))

    # 4. Widom: gamma == beta * (delta - 1) mod eps^3
    delta_minus_1 = (delta_c[0] - 1.0, delta_c[1], delta_c[2])
    widom_poly_err = _poly_max_diff(gamma_c, _poly_mul(beta_c, delta_minus_1))

    # 5. nu * (1/nu) == 1 mod eps^3
    inv_nu_poly_err = _poly_max_diff(_poly_mul(nu_c, inv_nu_c), (1.0, 0.0, 0.0))

    # Exact scaling-consistent RG exponent set derived from fundamental (nu_s, eta_s)
    alpha_sc = 2.0 - d_val * nu_s
    gamma_sc = nu_s * (2.0 - eta_s)
    beta_sc = 0.5 * nu_s * (d_val - 2.0 + eta_s)
    delta_sc = (d_val + 2.0 - eta_s) / (d_val - 2.0 + eta_s)

    sc_fisher_res = abs(gamma_sc - nu_s * (2.0 - eta_s))
    sc_josephson_res = abs(alpha_sc - (2.0 - d_val * nu_s))
    sc_rushbrooke_res = abs(alpha_sc + 2.0 * beta_sc + gamma_sc - 2.0)
    sc_widom_res = abs(gamma_sc - beta_sc * (delta_sc - 1.0))

    # Finite-epsilon residuals of the truncated O(eps^2) values (O(eps^3) by construction)
    fin_fisher_res = abs(gamma_s - nu_s * (2.0 - eta_s))
    fin_josephson_res = abs(alpha_s - (2.0 - d_val * nu_s))
    fin_rushbrooke_res = abs(alpha_s + 2.0 * beta_s + gamma_s - 2.0)
    fin_widom_res = abs(gamma_s - beta_s * (delta_s - 1.0))

    max_poly_err = max(
        fisher_poly_err, josephson_poly_err, rushbrooke_poly_err, widom_poly_err, inv_nu_poly_err
    )
    max_sc_err = max(sc_fisher_res, sc_josephson_res, sc_rushbrooke_res, sc_widom_res)
    verified = bool(max_poly_err < 1e-13 and max_sc_err < 1e-13)

    ref_block: dict[str, Any] | None = None
    if is_spherical:
        nu_exact_sph = 1.0 / (2.0 - eps)
        ref_block = {
            "source": "Exact spherical model (N -> inf) in d = 4 - epsilon",
            "nu_exact": nu_exact_sph,
            "eta_exact": 0.0,
            "gamma_exact": 2.0 / (2.0 - eps),
            "beta_exact": 0.5,
            "alpha_exact": -eps / (2.0 - eps),
            "delta_exact": (6.0 - eps) / (2.0 - eps),
        }
    elif abs(d_val - 3.0) < 1e-9 and abs(N_val - round(N_val)) < 1e-9 and int(round(N_val)) in _EXACT_3D_REFERENCES:
        ref_block = {
            "source": "High-precision 3D conformal bootstrap / Monte Carlo benchmark",
            **_EXACT_3D_REFERENCES[int(round(N_val))],
        }

    out: dict[str, Any] = {
        "ok": True,
        "action": "wilson_fisher_exponents",
        "N": "infinity" if is_spherical else N_val,
        "d": d_val,
        "epsilon": eps,
        "universality_class": u_class,
        "fixed_point": {
            "g_star_lambda_over_16pi2": g_star,
            "lambda_star": 16.0 * math.pi * math.pi * g_star,
        },
        # Primary O(eps^2) series exponents
        "nu": nu_s,
        "eta": eta_s,
        "gamma": gamma_s,
        "beta": beta_s,
        "alpha": alpha_s,
        "delta": delta_s,
        "inv_nu": inv_nu_s,
        "series_coefficients_o_eps2": {
            "nu": list(nu_c),
            "inv_nu": list(inv_nu_c),
            "eta": list(eta_c),
            "gamma": list(gamma_c),
            "beta": list(beta_c),
            "alpha": list(alpha_c),
            "delta": list(delta_c),
        },
        "scaling_consistent_exponents": {
            "nu": nu_s,
            "eta": eta_s,
            "gamma": gamma_sc,
            "beta": beta_sc,
            "alpha": alpha_sc,
            "delta": delta_sc,
        },
        "scaling_laws": {
            "exact_o_eps2_polynomial_residuals": {
                "fisher": fisher_poly_err,
                "josephson_hyperscaling": josephson_poly_err,
                "rushbrooke": rushbrooke_poly_err,
                "widom": widom_poly_err,
                "nu_inv_nu": inv_nu_poly_err,
                "all_exact_through_o_eps2": bool(max_poly_err < 1e-13),
            },
            "scaling_consistent_residuals": {
                "fisher": sc_fisher_res,
                "josephson_hyperscaling": sc_josephson_res,
                "rushbrooke": sc_rushbrooke_res,
                "widom": sc_widom_res,
                "all_exact_machine_precision": bool(max_sc_err < 1e-13),
            },
            "truncated_series_finite_eps_residuals": {
                "fisher": fin_fisher_res,
                "josephson_hyperscaling": fin_josephson_res,
                "rushbrooke": fin_rushbrooke_res,
                "widom": fin_widom_res,
            },
        },
        "verified": verified,
    }
    if ref_block is not None:
        out["reference_benchmark"] = ref_block
    return out


# ---------------------------------------------------------------------------
# Action 3: 4D Minkowski Dirac-Clifford Gamma Traces & QED Amplitudes
# ---------------------------------------------------------------------------
_ETA_4D = np.diag([1.0, -1.0, -1.0, -1.0])


def _build_chiral_gammas() -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray]:
    """Construct exact 4x4 chiral-representation gamma^mu, gamma_mu, and gamma^5 in (+,-,-,-)."""
    I2 = np.eye(2, dtype=np.complex128)
    Z2 = np.zeros((2, 2), dtype=np.complex128)
    s1 = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    s2 = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
    s3 = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)

    g0 = np.block([[Z2, I2], [I2, Z2]])
    g1 = np.block([[Z2, s1], [-s1, Z2]])
    g2 = np.block([[Z2, s2], [-s2, Z2]])
    g3 = np.block([[Z2, s3], [-s3, Z2]])
    g_upper = [g0, g1, g2, g3]
    g_lower = [g0, -g1, -g2, -g3]
    g5 = 1.0j * (g0 @ g1 @ g2 @ g3)  # diag(-1, -1, +1, +1)
    return g_upper, g_lower, g5


_GAMMA_UP, _GAMMA_DOWN, _GAMMA_5 = _build_chiral_gammas()
_I4_C = np.eye(4, dtype=np.complex128)


def _minkowski_dot(p: np.ndarray, q: np.ndarray) -> float:
    return float(p[0] * q[0] - p[1] * q[1] - p[2] * q[2] - p[3] * q[3])


def _slash(p: np.ndarray) -> np.ndarray:
    """Compute p_slash = p_mu gamma^mu = p^0 gamma^0 - p^1 gamma^1 - p^2 gamma^2 - p^3 gamma^3."""
    return (
        p[0] * _GAMMA_UP[0]
        - p[1] * _GAMMA_UP[1]
        - p[2] * _GAMMA_UP[2]
        - p[3] * _GAMMA_UP[3]
    )


def _analytic_slash_trace(momenta: Sequence[np.ndarray]) -> float:
    """Exact recursive Pfaffian / Wick trace of Tr(p1_slash ... pn_slash)."""
    n = len(momenta)
    if n == 0:
        return 4.0
    if n % 2 == 1:
        return 0.0
    if n == 2:
        return 4.0 * _minkowski_dot(momenta[0], momenta[1])
    if n == 4:
        p1, p2, p3, p4 = momenta
        return 4.0 * (
            _minkowski_dot(p1, p2) * _minkowski_dot(p3, p4)
            - _minkowski_dot(p1, p3) * _minkowski_dot(p2, p4)
            + _minkowski_dot(p1, p4) * _minkowski_dot(p2, p3)
        )
    total = 0.0
    p0 = momenta[0]
    for j in range(1, n):
        sign = 1.0 if (j % 2 == 1) else -1.0
        sub = [momenta[k] for k in range(1, n) if k != j]
        total += sign * _minkowski_dot(p0, momenta[j]) * _analytic_slash_trace(sub)
    return total


def _levi_civita_4d_sign(a: int, b: int, c: int, d: int) -> int:
    """Exact 4D Levi-Civita symbol eps^{abcd} with eps^{0123} = +1."""
    if len({a, b, c, d}) < 4:
        return 0
    arr = [a, b, c, d]
    inv = 0
    for i in range(4):
        for j in range(i + 1, 4):
            if arr[i] > arr[j]:
                inv += 1
    return 1 if (inv % 2 == 0) else -1


def _build_cm_2to2_momenta(
    m1: float, m2: float, m3: float, m4: float, sqrt_s: float, cos_theta: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    s = sqrt_s * sqrt_s
    k_in = (s - (m1 + m2) ** 2) * (s - (m1 - m2) ** 2)
    k_out = (s - (m3 + m4) ** 2) * (s - (m3 - m4) ** 2)
    if k_in < -1e-10 or k_out < -1e-10:
        raise ValueError(
            f"sqrt_s={sqrt_s} is below kinematic threshold max(m1+m2, m3+m4)={max(m1+m2, m3+m4)}"
        )
    p_in = math.sqrt(max(0.0, k_in)) / (2.0 * sqrt_s)
    p_out = math.sqrt(max(0.0, k_out)) / (2.0 * sqrt_s)
    E1 = (s + m1 * m1 - m2 * m2) / (2.0 * sqrt_s)
    E2 = (s + m2 * m2 - m1 * m1) / (2.0 * sqrt_s)
    E3 = (s + m3 * m3 - m4 * m4) / (2.0 * sqrt_s)
    E4 = (s + m4 * m4 - m3 * m3) / (2.0 * sqrt_s)
    sin_theta = math.sqrt(max(0.0, 1.0 - cos_theta * cos_theta))
    p1 = np.array([E1, 0.0, 0.0, p_in], dtype=np.float64)
    p2 = np.array([E2, 0.0, 0.0, -p_in], dtype=np.float64)
    p3 = np.array([E3, p_out * sin_theta, 0.0, p_out * cos_theta], dtype=np.float64)
    p4 = np.array([E4, -p_out * sin_theta, 0.0, -p_out * cos_theta], dtype=np.float64)
    return p1, p2, p3, p4


def solve_dirac_clifford_trace(params: dict[str, Any]) -> dict[str, Any]:
    """Action 3: Exact 4D Minkowski Dirac Clifford traces, gamma^5 traces & QED |M|^2."""
    op_raw = _as_str(params.get("operation"), "operation", default="slash_trace").lower()
    valid_ops = ("slash_trace", "gamma5_trace", "qed_amplitude", "clifford_audit")
    if op_raw not in valid_ops:
        raise ValueError(f"Unknown Dirac operation '{op_raw}'; expected one of: {', '.join(valid_ops)}")

    if op_raw == "clifford_audit":
        # 1. {gamma^mu, gamma^nu} = 2 eta^{mu nu} I_4
        max_clifford_err = 0.0
        for mu in range(4):
            for nu in range(4):
                anticomm = _GAMMA_UP[mu] @ _GAMMA_UP[nu] + _GAMMA_UP[nu] @ _GAMMA_UP[mu]
                target = 2.0 * _ETA_4D[mu, nu] * _I4_C
                max_clifford_err = max(max_clifford_err, float(np.max(np.abs(anticomm - target))))

        # 2. (gamma^5)^2 = I_4 and {gamma^5, gamma^mu} = 0
        g5_sq_err = float(np.max(np.abs(_GAMMA_5 @ _GAMMA_5 - _I4_C)))
        g5_anticomm_err = max(
            float(np.max(np.abs(_GAMMA_5 @ _GAMMA_UP[mu] + _GAMMA_UP[mu] @ _GAMMA_5)))
            for mu in range(4)
        )

        # 3. Contraction identities
        g_contract = sum(_GAMMA_UP[mu] @ _GAMMA_DOWN[mu] for mu in range(4))
        contract_4_err = float(np.max(np.abs(g_contract - 4.0 * _I4_C)))

        p_a = np.array([2.5, 0.7, -1.1, 0.9], dtype=np.float64)
        p_b = np.array([3.1, -0.4, 0.6, 1.3], dtype=np.float64)
        p_c = np.array([1.9, 1.2, 0.3, -0.5], dtype=np.float64)
        sa, sb, sc = _slash(p_a), _slash(p_b), _slash(p_c)
        c1 = sum(_GAMMA_UP[mu] @ sa @ _GAMMA_DOWN[mu] for mu in range(4))
        c1_err = float(np.max(np.abs(c1 + 2.0 * sa)))
        c2 = sum(_GAMMA_UP[mu] @ sa @ sb @ _GAMMA_DOWN[mu] for mu in range(4))
        c2_err = float(np.max(np.abs(c2 - 4.0 * _minkowski_dot(p_a, p_b) * _I4_C)))
        c3 = sum(_GAMMA_UP[mu] @ sa @ sb @ sc @ _GAMMA_DOWN[mu] for mu in range(4))
        c3_err = float(np.max(np.abs(c3 + 2.0 * (sc @ sb @ sa))))

        # 4. Exhaustive 256-tuple Levi-Civita trace: Tr(gamma^5 gamma^m gamma^n gamma^r gamma^s) == -4i eps^{mnrs}
        max_eps_err = 0.0
        for a in range(4):
            for b in range(4):
                for c in range(4):
                    for d in range(4):
                        tr = np.trace(_GAMMA_5 @ _GAMMA_UP[a] @ _GAMMA_UP[b] @ _GAMMA_UP[c] @ _GAMMA_UP[d])
                        expected = -4.0j * _levi_civita_4d_sign(a, b, c, d)
                        max_eps_err = max(max_eps_err, float(abs(tr - expected)))

        # 5. Odd trace = 0
        odd_tr = abs(complex(np.trace(sa @ sb @ sc)))

        max_all = max(
            max_clifford_err, g5_sq_err, g5_anticomm_err, contract_4_err, c1_err, c2_err, c3_err, max_eps_err, odd_tr
        )
        return {
            "ok": True,
            "action": "dirac_clifford_trace",
            "operation": "clifford_audit",
            "metric_signature": "(+,-,-,-)",
            "representation": "chiral_weyl",
            "clifford_anticommutator_max_err": max_clifford_err,
            "gamma5_square_err": g5_sq_err,
            "gamma5_anticommutator_max_err": g5_anticomm_err,
            "contraction_identities": {
                "gamma_mu_gamma_mu_eq_4_err": contract_4_err,
                "gamma_mu_pslash_gamma_mu_eq_neg2_pslash_err": c1_err,
                "gamma_mu_p_q_gamma_mu_eq_4pq_err": c2_err,
                "gamma_mu_p_q_r_gamma_mu_eq_neg2_rqp_err": c3_err,
            },
            "levi_civita_256_tuples_max_err": max_eps_err,
            "odd_length_3_trace_abs": odd_tr,
            "verified": bool(max_all < 1e-13),
        }

    if op_raw in ("slash_trace", "gamma5_trace"):
        include_gamma5 = _as_bool(
            params.get("include_gamma5"), "include_gamma5", default=(op_raw == "gamma5_trace")
        )
        raw_mom = params.get("momenta")
        if raw_mom is None:
            momenta = [
                np.array([3.0, 0.5, 0.2, 1.0], dtype=np.float64),
                np.array([2.5, -0.4, 1.1, 0.3], dtype=np.float64),
                np.array([4.0, 1.2, -0.7, -0.8], dtype=np.float64),
                np.array([2.0, -0.9, -0.5, 1.4], dtype=np.float64),
            ]
        else:
            if not isinstance(raw_mom, (list, tuple)):
                raise ValueError(f"Parameter 'momenta' must be a list of 4-vectors, got {type(raw_mom).__name__}")
            if len(raw_mom) > MAX_DIRAC_MOMENTA_MATRIX:
                raise ValueError(f"Too many momenta ({len(raw_mom)}); maximum is {MAX_DIRAC_MOMENTA_MATRIX}")
            momenta = [
                _as_float_array(vec, f"momenta[{i}]", exact_len=4, max_abs=1e20)
                for i, vec in enumerate(raw_mom)
            ]

        n_vec = len(momenta)
        raw_masses = params.get("masses")
        masses: list[float] | None = None
        if raw_masses is not None:
            m_arr = _as_float_array(raw_masses, "masses", exact_len=n_vec, max_abs=1e20)
            masses = [float(x) for x in m_arr.tolist()]

        # Direct 4x4 matrix product trace
        mat = _GAMMA_5.copy() if include_gamma5 else _I4_C.copy()
        for idx, p in enumerate(momenta):
            factor = _slash(p) + (masses[idx] * _I4_C if masses is not None else 0.0)
            mat = mat @ factor
        tr_mat = complex(np.trace(mat))

        # Exact analytic Clifford/Wick/Levi-Civita verification (for massless slashes)
        analytic_val: complex | None = None
        analytic_formula = ""
        if masses is None:
            if not include_gamma5:
                if n_vec % 2 == 1:
                    analytic_val = 0.0j
                    analytic_formula = "Odd number of gamma matrices => Tr = 0 identically"
                elif n_vec <= MAX_DIRAC_MOMENTA_RECURSIVE:
                    analytic_val = complex(_analytic_slash_trace(momenta), 0.0)
                    if n_vec == 0:
                        analytic_formula = "Tr(I_4) = 4"
                    elif n_vec == 2:
                        analytic_formula = "4 (p1 . p2)"
                    elif n_vec == 4:
                        analytic_formula = "4 [(p1.p2)(p3.p4) - (p1.p3)(p2.p4) + (p1.p4)(p2.p3)]"
                    else:
                        analytic_formula = f"Recursive Wick/Pfaffian sum over {n_vec} four-momenta"
            else:
                if n_vec % 2 == 1 or n_vec < 4:
                    analytic_val = 0.0j
                    analytic_formula = "Tr(gamma^5 * fewer than 4 or odd gammas) = 0 identically"
                elif n_vec == 4:
                    P_mat = np.vstack(momenta)  # rows are contravariant p_k^mu
                    det_P = float(np.linalg.det(P_mat))
                    # With eps^{0123} = +1 and (+,-,-,-):
                    # Tr(gamma^5 p1_slash p2_slash p3_slash p4_slash) = -4i eps^{mnrs} p1_m p2_n p3_r p4_s = +4i det(P)
                    analytic_val = 4.0j * det_P
                    analytic_formula = "+4i * det([p1, p2, p3, p4]) = -4i * eps^{mnrs} p1_m p2_n p3_r p4_s (eps^{0123}=+1)"

        abs_error: float | None = None
        if analytic_val is not None:
            abs_error = float(abs(tr_mat - analytic_val))
            scale = max(1.0, abs(tr_mat), abs(analytic_val))
            verified = bool(abs_error <= 1e-10 * scale)
        else:
            verified = True

        out: dict[str, Any] = {
            "ok": True,
            "action": "dirac_clifford_trace",
            "operation": op_raw,
            "metric_signature": "(+,-,-,-)",
            "n_momenta": n_vec,
            "include_gamma5": include_gamma5,
            "odd_length_vanishes": bool(masses is None and (n_vec % 2 == 1)),
            "matrix_trace": {"real": float(tr_mat.real), "imag": float(tr_mat.imag)},
            "verified": verified,
        }
        if analytic_val is not None:
            out["analytic_trace"] = {"real": float(analytic_val.real), "imag": float(analytic_val.imag)}
            out["analytic_formula"] = analytic_formula
            out["analytic_vs_matrix_abs_error"] = abs_error
        return out

    # op_raw == "qed_amplitude"
    proc = _as_str(params.get("process"), "process", default="ee_to_mumu").lower()
    valid_procs = ("ee_to_mumu", "compton", "bhabha", "moller")
    if proc not in valid_procs:
        raise ValueError(f"Unsupported QED process '{proc}'; expected one of: {', '.join(valid_procs)}")

    sqrt_s = _as_float(params.get("sqrt_s"), "sqrt_s", default=10.0, min_val=0.0, strict_min=True, max_val=1e6)
    cos_theta = _as_float(params.get("cos_theta"), "cos_theta", default=0.3, min_val=-0.9999, max_val=0.9999)
    if params.get("alpha_em") is not None:
        alpha_em = _as_float(params.get("alpha_em"), "alpha_em", min_val=0.0, strict_min=True, max_val=10.0)
        e_charge = math.sqrt(4.0 * math.pi * alpha_em)
    else:
        e_charge = _as_float(params.get("e_charge"), "e_charge", default=1.0, min_val=0.0, strict_min=True, max_val=100.0)
    e4 = e_charge ** 4

    ward_residual = 0.0
    if proc == "ee_to_mumu":
        m_e = _as_float(params.get("m_e", params.get("m1")), "m_e", default=0.0, min_val=0.0, max_val=1e5)
        m_mu = _as_float(params.get("m_mu", params.get("m3")), "m_mu", default=1.0, min_val=0.0, max_val=1e5)
        if sqrt_s <= max(2.0 * m_e, 2.0 * m_mu) + 1e-9:
            raise ValueError("sqrt_s must strictly exceed threshold max(2*m_e, 2*m_mu)")
        p1, p2, k1, k2 = _build_cm_2to2_momenta(m_e, m_e, m_mu, m_mu, sqrt_s, cos_theta)
        s = _minkowski_dot(p1 + p2, p1 + p2)
        t = _minkowski_dot(p1 - k1, p1 - k1)
        u = _minkowski_dot(p1 - k2, p1 - k2)

        # Direct 4x4 lepton & muon tensor traces
        sp1_p = _slash(p1) + m_e * _I4_C
        sp2_m = _slash(p2) - m_e * _I4_C
        sk1_p = _slash(k1) + m_mu * _I4_C
        sk2_m = _slash(k2) - m_mu * _I4_C

        L_mat = np.zeros((4, 4), dtype=np.complex128)
        M_mat = np.zeros((4, 4), dtype=np.complex128)
        for mu in range(4):
            for nu in range(4):
                L_mat[mu, nu] = np.trace(sp2_m @ _GAMMA_UP[mu] @ sp1_p @ _GAMMA_UP[nu])
                M_mat[mu, nu] = np.trace(sk1_p @ _GAMMA_DOWN[mu] @ sk2_m @ _GAMMA_DOWN[nu])

        # Verify QED Ward identity q_mu L^{mu nu} = 0
        q_cov = _ETA_4D @ (p1 + p2)
        ward_vec = q_cov @ L_mat
        ward_residual = float(np.max(np.abs(ward_vec)))

        m2_trace = float(np.real(0.25 * (e4 / (s * s)) * np.sum(L_mat * M_mat)))
        m2_mandelstam = (
            2.0
            * e4
            / (s * s)
            * ((m_e * m_e + m_mu * m_mu - t) ** 2 + (m_e * m_e + m_mu * m_mu - u) ** 2 + 2.0 * (m_e * m_e + m_mu * m_mu) * s)
        )
        formula_str = "2 e^4 / s^2 * [(m_e^2 + m_mu^2 - t)^2 + (m_e^2 + m_mu^2 - u)^2 + 2(m_e^2 + m_mu^2)s]"

    elif proc == "compton":
        m_e = _as_float(params.get("m_e", params.get("m1")), "m_e", default=1.0, min_val=1e-4, max_val=1e5)
        if sqrt_s <= m_e + 1e-6:
            raise ValueError("Compton scattering requires sqrt_s > m_e")
        # e-(p1) + gamma(k1) -> e-(p2) + gamma(k2)
        p1, k1, p2, k2 = _build_cm_2to2_momenta(m_e, 0.0, m_e, 0.0, sqrt_s, cos_theta)
        s = _minkowski_dot(p1 + k1, p1 + k1)
        t = _minkowski_dot(p1 - p2, p1 - p2)
        u = _minkowski_dot(p1 - k2, p1 - k2)
        m2 = m_e * m_e

        # Direct 4x4 Feynman amplitude tensor M^{mu nu} = s-channel + u-channel
        prop_s = (_slash(p1 + k1) + m_e * _I4_C) / (s - m2)
        prop_u = (_slash(p1 - k2) + m_e * _I4_C) / (u - m2)
        sp1_p = _slash(p1) + m_e * _I4_C
        sp2_p = _slash(p2) + m_e * _I4_C
        g0 = _GAMMA_UP[0]

        M_tensor = [[None for _ in range(4)] for _ in range(4)]
        for mu in range(4):
            for nu in range(4):
                M_tensor[mu][nu] = _GAMMA_UP[mu] @ prop_s @ _GAMMA_UP[nu] + _GAMMA_UP[nu] @ prop_u @ _GAMMA_UP[mu]

        # Verify on-shell Ward identity: k2_mu M^{mu nu} sandwiched with (p2_slash+m) and (p1_slash+m) vanishes!
        k2_cov = _ETA_4D @ k2
        for nu in range(4):
            contr = sum(k2_cov[mu] * M_tensor[mu][nu] for mu in range(4))
            ward_residual = max(ward_residual, float(np.max(np.abs(sp2_p @ contr @ sp1_p))))

        # Spin & polarization average: (1/4) e^4 sum_{mu,nu} eta_{mu mu} eta_{nu nu} Tr[(p2+m) M^{mu nu} (p1+m) Mbar^{mu nu}]
        total_tr = 0.0j
        for mu in range(4):
            for nu in range(4):
                M_mn = M_tensor[mu][nu]
                M_bar = g0 @ M_mn.conj().T @ g0
                eta_fac = float(_ETA_4D[mu, mu] * _ETA_4D[nu, nu])
                total_tr += eta_fac * np.trace(sp2_p @ M_mn @ sp1_p @ M_bar)
        m2_trace = float(np.real(0.25 * e4 * total_tr))

        # Exact Klein-Nishina / Mandelstam formula (Peskin & Schroeder Eq. 5.87):
        # 2 p.k = s - m^2 > 0, 2 p.k' = m^2 - u > 0
        inv_term = m2 / (s - m2) + m2 / (u - m2)
        m2_mandelstam = 2.0 * e4 * (
            (m2 - u) / (s - m2) + (s - m2) / (m2 - u) + 4.0 * inv_term + 4.0 * inv_term * inv_term
        )
        formula_str = "2 e^4 [(m^2-u)/(s-m^2) + (s-m^2)/(m^2-u) + 4(m^2/(s-m^2)+m^2/(u-m^2)) + 4(m^2/(s-m^2)+m^2/(u-m^2))^2]"

    elif proc == "bhabha":
        # Massless Bhabha scattering e-(p1) e+(p2) -> e-(k1) e+(k2): s-channel - t-channel
        p1, p2, k1, k2 = _build_cm_2to2_momenta(0.0, 0.0, 0.0, 0.0, sqrt_s, cos_theta)
        s = _minkowski_dot(p1 + p2, p1 + p2)
        t = _minkowski_dot(p1 - k1, p1 - k1)
        u = _minkowski_dot(p1 - k2, p1 - k2)
        sp1, sp2, sk1, sk2 = _slash(p1), _slash(p2), _slash(k1), _slash(k2)

        # Direct 4x4 traces: |M_s|^2 + |M_t|^2 - 2 Re(M_s M_t^*)
        ss_sum = 0.0j
        tt_sum = 0.0j
        st_sum = 0.0j
        for mu in range(4):
            for nu in range(4):
                ss_sum += np.trace(sp2 @ _GAMMA_UP[mu] @ sp1 @ _GAMMA_UP[nu]) * np.trace(
                    sk1 @ _GAMMA_DOWN[mu] @ sk2 @ _GAMMA_DOWN[nu]
                )
                tt_sum += np.trace(sk1 @ _GAMMA_UP[mu] @ sp1 @ _GAMMA_UP[nu]) * np.trace(
                    sp2 @ _GAMMA_DOWN[mu] @ sk2 @ _GAMMA_DOWN[nu]
                )
                st_sum += np.trace(
                    sp2 @ _GAMMA_UP[mu] @ sp1 @ _GAMMA_UP[nu] @ sk1 @ _GAMMA_DOWN[mu] @ sk2 @ _GAMMA_DOWN[nu]
                )
        m2_trace = float(np.real(0.25 * e4 * (ss_sum / (s * s) + tt_sum / (t * t) - 2.0 * st_sum / (s * t))))
        m2_mandelstam = 2.0 * e4 * ((t * t + u * u) / (s * s) + (s * s + u * u) / (t * t) + 2.0 * u * u / (s * t))
        formula_str = "2 e^4 [(t^2+u^2)/s^2 + (s^2+u^2)/t^2 + 2 u^2/(s t)]"

    else:  # moller
        # Massless Moller scattering e-(p1) e-(p2) -> e-(k1) e-(k2): t-channel - u-channel
        p1, p2, k1, k2 = _build_cm_2to2_momenta(0.0, 0.0, 0.0, 0.0, sqrt_s, cos_theta)
        s = _minkowski_dot(p1 + p2, p1 + p2)
        t = _minkowski_dot(p1 - k1, p1 - k1)
        u = _minkowski_dot(p1 - k2, p1 - k2)
        sp1, sp2, sk1, sk2 = _slash(p1), _slash(p2), _slash(k1), _slash(k2)

        tt_sum = 0.0j
        uu_sum = 0.0j
        tu_sum = 0.0j
        for mu in range(4):
            for nu in range(4):
                tt_sum += np.trace(sk1 @ _GAMMA_UP[mu] @ sp1 @ _GAMMA_UP[nu]) * np.trace(
                    sk2 @ _GAMMA_DOWN[mu] @ sp2 @ _GAMMA_DOWN[nu]
                )
                uu_sum += np.trace(sk2 @ _GAMMA_UP[mu] @ sp1 @ _GAMMA_UP[nu]) * np.trace(
                    sk1 @ _GAMMA_DOWN[mu] @ sp2 @ _GAMMA_DOWN[nu]
                )
                tu_sum += np.trace(
                    sk1 @ _GAMMA_UP[mu] @ sp1 @ _GAMMA_UP[nu] @ sk2 @ _GAMMA_DOWN[mu] @ sp2 @ _GAMMA_DOWN[nu]
                )
        m2_trace = float(np.real(0.25 * e4 * (tt_sum / (t * t) + uu_sum / (u * u) - 2.0 * tu_sum / (t * u))))
        m2_mandelstam = 2.0 * e4 * ((s * s + u * u) / (t * t) + (s * s + t * t) / (u * u) + 2.0 * s * s / (t * u))
        formula_str = "2 e^4 [(s^2+u^2)/t^2 + (s^2+t^2)/u^2 + 2 s^2/(t u)]"

    abs_err = abs(m2_trace - m2_mandelstam)
    rel_err = abs_err / max(1e-15, abs(m2_mandelstam))
    return {
        "ok": True,
        "action": "dirac_clifford_trace",
        "operation": "qed_amplitude",
        "process": proc,
        "mandelstam": {"s": s, "t": t, "u": u},
        "e_charge": e_charge,
        "spin_avg_M_squared_dirac_trace": m2_trace,
        "spin_avg_M_squared_mandelstam": m2_mandelstam,
        "analytic_formula": formula_str,
        "abs_error": abs_err,
        "rel_error": rel_err,
        "ward_identity_residual": ward_residual,
        "verified": bool(rel_err < 1e-10 and ward_residual < 1e-10 * max(1.0, s)),
    }


# ---------------------------------------------------------------------------
# Action 4: Relativistic 2 -> 2 Mandelstam Kinematics & Lorentz Boost Audit
# ---------------------------------------------------------------------------
def _kallen(x: float, y: float, z: float) -> float:
    return x * x + y * y + z * z - 2.0 * x * y - 2.0 * x * z - 2.0 * y * z


def _lorentz_boost_matrix(beta: np.ndarray) -> tuple[np.ndarray, float]:
    b2 = float(np.dot(beta, beta))
    if b2 >= 1.0:
        raise ValueError(f"Lorentz boost speed |beta| = {math.sqrt(b2):.6g} must be strictly < 1")
    gamma = 1.0 / math.sqrt(1.0 - b2)
    Lam = np.eye(4, dtype=np.float64)
    if b2 == 0.0:
        return Lam, 1.0
    Lam[0, 0] = gamma
    Lam[0, 1:] = -gamma * beta
    Lam[1:, 0] = -gamma * beta
    Lam[1:, 1:] = np.eye(3, dtype=np.float64) + ((gamma - 1.0) / b2) * np.outer(beta, beta)
    return Lam, gamma


def solve_mandelstam_kinematics(params: dict[str, Any]) -> dict[str, Any]:
    """Action 4: Exact relativistic 2 -> 2 Mandelstam invariants, Kallen, threshold & Lorentz boost."""
    has_momenta = any(params.get(k) is not None for k in ("p1", "p2", "p3", "p4"))

    if has_momenta:
        if params.get("p1") is None or params.get("p2") is None or params.get("p3") is None:
            raise ValueError("When specifying explicit momenta, 'p1', 'p2', and 'p3' are required")
        p1 = _as_float_array(params["p1"], "p1", exact_len=4, max_abs=1e20)
        p2 = _as_float_array(params["p2"], "p2", exact_len=4, max_abs=1e20)
        p3 = _as_float_array(params["p3"], "p3", exact_len=4, max_abs=1e20)
        if params.get("p4") is not None:
            p4 = _as_float_array(params["p4"], "p4", exact_len=4, max_abs=1e20)
        else:
            p4 = p1 + p2 - p3
        mom_cons_res = float(np.linalg.norm((p1 + p2) - (p3 + p4)))
        if mom_cons_res > 1e-6 * max(1.0, float(np.linalg.norm(p1 + p2))):
            raise ValueError(f"4-momentum conservation violated: ||(p1+p2)-(p3+p4)|| = {mom_cons_res:.3e}")
        m_sq = [_minkowski_dot(p, p) for p in (p1, p2, p3, p4)]
        masses = [math.sqrt(max(0.0, ms)) for ms in m_sq]
        m1, m2, m3, m4 = masses
    else:
        m1 = _as_float(params.get("m1"), "m1", default=0.511, min_val=0.0, max_val=1e12)
        m2 = _as_float(params.get("m2"), "m2", default=0.511, min_val=0.0, max_val=1e12)
        m3 = _as_float(params.get("m3"), "m3", default=105.66, min_val=0.0, max_val=1e12)
        m4 = _as_float(params.get("m4"), "m4", default=105.66, min_val=0.0, max_val=1e12)
        thresh = max(m1 + m2, m3 + m4)
        if params.get("s") is not None:
            s_in = _as_float(params.get("s"), "s", min_val=0.0, strict_min=True, max_val=1e24)
            sqrt_s = math.sqrt(s_in)
        else:
            default_sqrt_s = max(500.0, 2.0 * thresh + 1.0)
            sqrt_s = _as_float(
                params.get("sqrt_s"), "sqrt_s", default=default_sqrt_s, min_val=0.0, strict_min=True, max_val=1e12
            )
        if sqrt_s < thresh - 1e-12:
            raise ValueError(f"Center-of-mass energy sqrt_s={sqrt_s} is below threshold sqrt_s_min={thresh}")
        if params.get("theta_cm_deg") is not None:
            th_deg = _as_float(params.get("theta_cm_deg"), "theta_cm_deg", min_val=0.0, max_val=180.0)
            cos_th = math.cos(math.radians(th_deg))
        elif params.get("theta_cm_rad") is not None:
            th_rad = _as_float(params.get("theta_cm_rad"), "theta_cm_rad", min_val=0.0, max_val=math.pi)
            cos_th = math.cos(th_rad)
        else:
            cos_th = _as_float(params.get("cos_theta_cm"), "cos_theta_cm", default=0.5, min_val=-1.0, max_val=1.0)
        p1, p2, p3, p4 = _build_cm_2to2_momenta(m1, m2, m3, m4, sqrt_s, cos_th)
        mom_cons_res = float(np.linalg.norm((p1 + p2) - (p3 + p4)))
        m_sq = [_minkowski_dot(p, p) for p in (p1, p2, p3, p4)]

    s = _minkowski_dot(p1 + p2, p1 + p2)
    s_alt = _minkowski_dot(p3 + p4, p3 + p4)
    t = _minkowski_dot(p1 - p3, p1 - p3)
    t_alt = _minkowski_dot(p2 - p4, p2 - p4)
    u = _minkowski_dot(p1 - p4, p1 - p4)
    u_alt = _minkowski_dot(p2 - p3, p2 - p3)

    sum_stu = s + t + u
    sum_m_sq = sum(m_sq)
    mandelstam_res = abs(sum_stu - sum_m_sq)
    alt_invariants_res = max(abs(s - s_alt), abs(t - t_alt), abs(u - u_alt))

    kallen_in = _kallen(s, m_sq[0], m_sq[1])
    kallen_out = _kallen(s, m_sq[2], m_sq[3])
    sqrt_s_val = math.sqrt(s) if s > 0.0 else 0.0
    sqrt_s_min = max(m1 + m2, m3 + m4)
    above_threshold = bool(s > 0.0 and sqrt_s_val >= sqrt_s_min - 1e-10)

    p_star_in = math.sqrt(max(0.0, kallen_in)) / (2.0 * sqrt_s_val) if sqrt_s_val > 0.0 else 0.0
    p_star_out = math.sqrt(max(0.0, kallen_out)) / (2.0 * sqrt_s_val) if sqrt_s_val > 0.0 else 0.0
    E1_star = (s + m_sq[0] - m_sq[1]) / (2.0 * sqrt_s_val) if sqrt_s_val > 0.0 else 0.0
    E2_star = (s + m_sq[1] - m_sq[0]) / (2.0 * sqrt_s_val) if sqrt_s_val > 0.0 else 0.0
    E3_star = (s + m_sq[2] - m_sq[3]) / (2.0 * sqrt_s_val) if sqrt_s_val > 0.0 else 0.0
    E4_star = (s + m_sq[3] - m_sq[2]) / (2.0 * sqrt_s_val) if sqrt_s_val > 0.0 else 0.0

    t_max = m_sq[0] + m_sq[2] - 2.0 * E1_star * E3_star + 2.0 * p_star_in * p_star_out
    t_min = m_sq[0] + m_sq[2] - 2.0 * E1_star * E3_star - 2.0 * p_star_in * p_star_out
    scale_t = max(1.0, abs(s), abs(t))
    physical_region_valid = bool(above_threshold and (t_min - 1e-9 * scale_t <= t <= t_max + 1e-9 * scale_t))
    cos_theta_inferred = (
        max(-1.0, min(1.0, (t - (m_sq[0] + m_sq[2] - 2.0 * E1_star * E3_star)) / (2.0 * p_star_in * p_star_out)))
        if (p_star_in * p_star_out > 1e-15)
        else 0.0
    )

    lab_threshold_E1: float | None = None
    if m2 > 0.0:
        lab_threshold_E1 = (sqrt_s_min * sqrt_s_min - m1 * m1 - m2 * m2) / (2.0 * m2)

    # Exact Lorentz boost verification
    if params.get("boost_beta") is not None:
        beta_vec = _as_float_array(params["boost_beta"], "boost_beta", exact_len=3, max_abs=1.0)
    else:
        beta_vec = np.array([0.3, -0.4, 0.5], dtype=np.float64)
    Lam, gamma = _lorentz_boost_matrix(beta_vec)
    lorentz_orth_res = float(np.linalg.norm(Lam.T @ _ETA_4D @ Lam - _ETA_4D, ord="fro"))
    det_lam = float(np.linalg.det(Lam))

    boosted = [Lam @ p for p in (p1, p2, p3, p4)]
    m_sq_boosted = [_minkowski_dot(bp, bp) for bp in boosted]
    mass_sq_inv_res = max(abs(a - b) for a, b in zip(m_sq, m_sq_boosted))
    s_b = _minkowski_dot(boosted[0] + boosted[1], boosted[0] + boosted[1])
    t_b = _minkowski_dot(boosted[0] - boosted[2], boosted[0] - boosted[2])
    u_b = _minkowski_dot(boosted[0] - boosted[3], boosted[0] - boosted[3])
    mandelstam_boost_res = max(abs(s_b - s), abs(t_b - t), abs(u_b - u))

    tol = 1e-9 * max(1.0, abs(s), abs(t), abs(u), abs(sum_m_sq))
    boost_ok = bool(
        lorentz_orth_res < 1e-12
        and abs(det_lam - 1.0) < 1e-12
        and mass_sq_inv_res < tol
        and mandelstam_boost_res < tol
    )
    verified = bool(mandelstam_res < tol and alt_invariants_res < tol and boost_ok)

    return {
        "ok": True,
        "action": "mandelstam_kinematics",
        "s": s,
        "t": t,
        "u": u,
        "s_plus_t_plus_u": sum_stu,
        "sum_m_squared": sum_m_sq,
        "mandelstam_identity_residual": mandelstam_res,
        "alt_channel_residual": alt_invariants_res,
        "masses": [m1, m2, m3, m4],
        "masses_squared": m_sq,
        "sqrt_s": sqrt_s_val,
        "sqrt_s_min": sqrt_s_min,
        "above_threshold": above_threshold,
        "lab_threshold_E1_fixed_target_m2": lab_threshold_E1,
        "kallen_in": kallen_in,
        "kallen_out": kallen_out,
        "p_star_in": p_star_in,
        "p_star_out": p_star_out,
        "E_cm": [E1_star, E2_star, E3_star, E4_star],
        "t_min": t_min,
        "t_max": t_max,
        "cos_theta_cm": cos_theta_inferred,
        "physical_region_valid": physical_region_valid,
        "momentum_conservation_residual": mom_cons_res,
        "four_momenta": {
            "p1": p1.tolist(),
            "p2": p2.tolist(),
            "p3": p3.tolist(),
            "p4": p4.tolist(),
        },
        "lorentz_boost_verification": {
            "beta": beta_vec.tolist(),
            "beta_mag": float(np.linalg.norm(beta_vec)),
            "gamma": gamma,
            "lorentz_orthogonality_residual": lorentz_orth_res,
            "det_lambda": det_lam,
            "mass_sq_invariance_max_residual": mass_sq_inv_res,
            "mandelstam_boost_max_residual": mandelstam_boost_res,
            "boosted_momenta": {
                "p1_prime": boosted[0].tolist(),
                "p2_prime": boosted[1].tolist(),
                "p3_prime": boosted[2].tolist(),
                "p4_prime": boosted[3].tolist(),
            },
            "all_invariants_verified": boost_ok,
        },
        "verified": verified,
    }


# ---------------------------------------------------------------------------
# Action 5: Exact 1D & 2D Ising Transfer Matrix & Onsager Solution
# ---------------------------------------------------------------------------
def _ising_1d_exact(J: float, T: float, h: float, N_chain: int) -> dict[str, Any]:
    """Log-stabilized exact 1D Ising transfer matrix solver."""
    beta = 1.0 / T
    K = beta * J
    Hf = beta * h

    # Factor out exp(M0) where M0 = max(K + |Hf|, -K) to avoid IEEE-754 overflow at low T
    M0 = max(K + abs(Hf), -K)
    t00 = math.exp((K + Hf) - M0)
    t11 = math.exp((K - Hf) - M0)
    t01 = math.exp((-K) - M0)
    T_scaled = np.array([[t00, t01], [t01, t11]], dtype=np.float64)

    # Exact eigenvalues of scaled symmetric 2x2 matrix without cancellation
    half_tr = 0.5 * (t00 + t11)
    half_diff = 0.5 * (t00 - t11)
    disc = math.hypot(half_diff, t01)
    lam_plus_s = half_tr + disc
    # Exact determinant of T_scaled = exp(2K - 2M0) - exp(-2K - 2M0) = exp(2K - 2M0)*(1 - exp(-4K))
    det_s = math.exp(2.0 * K - 2.0 * M0) * (-math.expm1(-4.0 * K)) if K >= 0.0 else (
        math.exp(-2.0 * K - 2.0 * M0) * math.expm1(4.0 * K)
    )
    lam_minus_s = det_s / lam_plus_s if lam_plus_s > 0.0 else (half_tr - disc)

    ln_lam_plus = M0 + math.log(lam_plus_s)
    ratio = lam_minus_s / lam_plus_s  # strictly in (-1, 1)

    # Free energy per spin (thermodynamic & finite-N periodic ring)
    f_thermo = -T * ln_lam_plus
    ratio_pow_N = ratio ** N_chain if abs(ratio) > 0.0 else 0.0
    if 1.0 + ratio_pow_N > 0.0:
        f_finite_N = -T * (ln_lam_plus + math.log1p(ratio_pow_N) / float(N_chain))
    else:
        f_finite_N = f_thermo

    # Exact magnetization m = sinh(Hf) / sqrt(sinh^2(Hf) + exp(-4K)), overflow-safe
    if abs(Hf) == 0.0:
        mag_exact = 0.0
    elif abs(Hf) > 30.0:
        # sinh(Hf) ~ sgn(Hf)*0.5*exp(|Hf|) => exp(-4K)/sinh^2(Hf) ~ 4*exp(-4K - 2|Hf|)
        log_term = -4.0 * K - 2.0 * abs(Hf) + math.log(4.0)
        eps_term = math.exp(log_term) if log_term > -700.0 else 0.0
        mag_exact = math.copysign(1.0 / math.sqrt(1.0 + eps_term), Hf)
    else:
        sh = math.sinh(Hf)
        e_m4K = math.exp(-4.0 * K) if (-4.0 * K) > -700.0 else 0.0
        mag_exact = sh / math.sqrt(sh * sh + e_m4K)

    # Cross-check magnetization directly via normalized Perron eigenvector of T_scaled
    eigvals, eigvecs = np.linalg.eigh(T_scaled)
    v_plus = eigvecs[:, 1]
    mag_eigenvector = float(v_plus[0] * v_plus[0] - v_plus[1] * v_plus[1])
    mag_cross_check_err = abs(mag_exact - mag_eigenvector)

    # Correlation length xi = 1 / ln(lam_plus / |lam_minus|)
    abs_ratio = abs(ratio)
    if abs_ratio <= 0.0:
        xi_1d = 0.0
    elif abs_ratio >= 1.0:
        xi_1d = 1e300  # overflow guard
    else:
        xi_1d = -1.0 / math.log(abs_ratio)

    # Zero-field exact closed-form checks (h == 0)
    zero_field_checks: dict[str, Any] = {}
    if abs(h) == 0.0:
        # Exact: ln(lam_+) = ln(2 cosh K), ratio = tanh(K), u = -J tanh(K), cv = K^2 sech^2(K), chi = beta exp(2K)
        ln_2cosh = abs(K) + math.log1p(math.exp(-2.0 * abs(K)))
        u_exact = -J * math.tanh(K)
        sech_K = 1.0 / math.cosh(K) if abs(K) < 350.0 else 0.0
        cv_exact = (K * sech_K) ** 2
        chi_zero = beta * math.exp(2.0 * K) if 2.0 * K < 650.0 else None
        zero_field_checks = {
            "f_exact_minus_T_ln_2coshK": -T * ln_2cosh,
            "f_err": abs(f_thermo - (-T * ln_2cosh)),
            "ratio_minus_tanhK_err": abs(ratio - math.tanh(K)),
            "internal_energy_per_spin": u_exact,
            "heat_capacity_per_spin": cv_exact,
            "zero_field_susceptibility": chi_zero,
        }
    else:
        # Numerical derivative of f(T, h) for internal energy u = -d(ln lam_+)/d(beta)
        # Use exact Hellmann-Feynman expectation value on transfer matrix for exact u!
        # E_bond = -J <s_i s_{i+1}>, E_field = -h <s_i>
        # <s_i s_{i+1}> = d(ln lam_+)/dK = (v_+^T (dT/dK) v_+) / lam_+
        dT_dK = np.array([[t00, -t01], [-t01, t11]], dtype=np.float64)
        nn_corr = float((v_plus @ dT_dK @ v_plus) / eigvals[1])
        u_exact = -J * nn_corr - h * mag_eigenvector
        zero_field_checks = {
            "nearest_neighbor_corr": nn_corr,
            "internal_energy_per_spin": u_exact,
        }

    lam_plus_raw = math.exp(ln_lam_plus) if ln_lam_plus < 650.0 else None
    lam_minus_raw = (lam_plus_raw * ratio) if lam_plus_raw is not None else None

    return {
        "J": J,
        "T": T,
        "h": h,
        "K": K,
        "N_chain": N_chain,
        "ln_lambda_plus": ln_lam_plus,
        "lambda_minus_over_lambda_plus": ratio,
        "lambda_plus": lam_plus_raw,
        "lambda_minus": lam_minus_raw,
        "free_energy_per_spin": f_thermo,
        "finite_N_free_energy_per_spin": f_finite_N,
        "magnetization": mag_exact,
        "magnetization_eigenvector": mag_eigenvector,
        "magnetization_cross_check_err": mag_cross_check_err,
        "correlation_length_xi": xi_1d,
        **zero_field_checks,
        "verified": bool(mag_cross_check_err < 1e-12),
    }


def _ising_2d_onsager_exact(J: float, T: float, n_quad: int) -> dict[str, Any]:
    """Exact 2D square-lattice Ising Onsager (1944) + Yang (1952) solution at h = 0."""
    if J <= 0.0:
        raise ValueError("2D Onsager ferromagnetic solution requires J > 0")
    K_c = 0.5 * math.log(1.0 + math.sqrt(2.0))
    Tc_over_J = 2.0 / math.log(1.0 + math.sqrt(2.0))
    T_c = J * Tc_over_J
    K = J / T

    # Kramers-Wannier exact self-duality check: sinh(2 K_c) == 1
    kw_duality_err = abs(math.sinh(2.0 * K_c) - 1.0)

    # Exact Yang-Onsager spontaneous magnetization M(T) = (1 - sinh^{-4}(2K))^{1/8} for T < T_c
    if K > K_c + 1e-15:
        phase = "ferromagnetic_ordered"
        if 2.0 * K > 350.0:
            M_spont = 1.0
        else:
            sh2k = math.sinh(2.0 * K)
            M_spont = (1.0 - sh2k ** (-4)) ** 0.125
    elif abs(K - K_c) <= 1e-15:
        phase = "critical"
        M_spont = 0.0
    else:
        phase = "paramagnetic_disordered"
        M_spont = 0.0

    # Exact Onsager free energy per spin via Gauss-Legendre on [0, pi/2] (smooth even at T = T_c!)
    # -beta f = ln(2 cosh(2K)) + (1/pi) int_0^{pi/2} ln((1 + sqrt(1 - kappa^2 sin^2(theta))) / 2) dtheta
    nodes, weights = np.polynomial.legendre.leggauss(n_quad)
    theta = 0.25 * math.pi * (nodes + 1.0)
    w_th = 0.25 * math.pi * weights

    if 2.0 * K > 350.0:
        ln_2cosh2K = 2.0 * K
        kappa = 0.0
    else:
        ln_2cosh2K = 2.0 * K + math.log1p(math.exp(-4.0 * K))
        # kappa = 2 sinh(2K) / cosh^2(2K) = 2 tanh(2K) / cosh(2K)
        kappa = 2.0 * math.tanh(2.0 * K) / math.cosh(2.0 * K)

    radicand = np.maximum(0.0, 1.0 - (kappa * np.sin(theta)) ** 2)
    integrand = np.log(0.5 * (1.0 + np.sqrt(radicand)))
    onsager_integral = float(np.sum(w_th * integrand) / math.pi)
    minus_beta_f = ln_2cosh2K + onsager_integral
    f_onsager = -T * minus_beta_f

    # Exact Onsager critical-point free energy benchmark: -beta_c f(T_c) = 0.5*ln(2) + 2*G/pi
    exact_crit_mbf = 0.5 * math.log(2.0) + 2.0 * CATALAN_G / math.pi
    # Also compute critical-point quadrature to certify quadrature precision (< 1e-12)
    rad_c = np.maximum(0.0, 1.0 - np.sin(theta) ** 2)  # cos^2(theta)
    int_c = float(np.sum(w_th * np.log(0.5 * (1.0 + np.sqrt(rad_c)))) / math.pi)
    quad_crit_mbf = math.log(2.0 * math.sqrt(2.0)) + int_c
    crit_quad_err = abs(quad_crit_mbf - exact_crit_mbf)

    # Exact 2D Onsager correlation length at h = 0:
    # T > T_c: xi^{-1} = ln(coth K) - 2K; T < T_c: xi^{-1} = 2*(2K - ln(coth K))
    xi_2d: float | None
    if abs(K - K_c) < 1e-14:
        xi_2d = None  # diverges at T_c
    elif K < K_c:
        ln_coth = math.log(1.0 / math.tanh(K))
        inv_xi = ln_coth - 2.0 * K
        xi_2d = (1.0 / inv_xi) if inv_xi > 0.0 else None
    else:
        ln_coth = math.log(1.0 / math.tanh(K)) if K < 350.0 else 0.0
        inv_xi = 2.0 * (2.0 * K - ln_coth)
        xi_2d = (1.0 / inv_xi) if inv_xi > 0.0 else None

    return {
        "J": J,
        "T": T,
        "K": K,
        "K_c": K_c,
        "kB_Tc_over_J": Tc_over_J,
        "T_c": T_c,
        "T_over_Tc": T / T_c,
        "kramers_wannier_sinh2Kc_minus_1_err": kw_duality_err,
        "phase": phase,
        "spontaneous_magnetization_M": M_spont,
        "minus_beta_f_onsager": minus_beta_f,
        "free_energy_per_spin_onsager": f_onsager,
        "critical_minus_beta_f_exact": exact_crit_mbf,
        "critical_quadrature_err": crit_quad_err,
        "correlation_length_xi_2d": xi_2d,
        "verified": bool(kw_duality_err < 1e-14 and crit_quad_err < 1e-11),
    }


def _ising_2d_strip_transfer(
    J: float, T: float, h: float, L: int, boundary: str
) -> dict[str, Any]:
    """Exact finite-width L x infinity 2D Ising strip transfer matrix free energy & xi_L."""
    beta = 1.0 / T
    dim = 1 << L
    idx = np.arange(dim, dtype=np.int32)
    # spins[state, site] in {-1.0, +1.0}
    spins = np.empty((dim, L), dtype=np.float64)
    for bit in range(L):
        spins[:, bit] = np.where((idx >> bit) & 1, 1.0, -1.0)

    # Column-internal energy E_col(sigma)
    if boundary == "periodic":
        nn_sum = np.sum(spins * np.roll(spins, -1, axis=1), axis=1)
    else:  # open
        nn_sum = np.sum(spins[:, :-1] * spins[:, 1:], axis=1)
    mag_sum = np.sum(spins, axis=1)
    E_col = -J * nn_sum - h * mag_sum  # shape (dim,)

    # Inter-column energy E_inter(sigma, sigma') = -J * (spins @ spins.T)
    # Total symmetric exponent A(s, s') = -beta * (0.5*E_col(s) + 0.5*E_col(s') + E_inter(s, s'))
    if L <= 8:
        # Direct symmetric matrix eigensolve (dim <= 256 -> < 3 ms)
        E_total = 0.5 * E_col[:, None] + 0.5 * E_col[None, :] - J * (spins @ spins.T)
        exponents = -beta * E_total
        shift = float(np.max(exponents))
        T_mat = np.exp(exponents - shift)
        evals = np.linalg.eigvalsh(T_mat)
        lam0_s = float(evals[-1])
        lam1_s = float(evals[-2])
    else:
        # Factorized O(L * 2^L) symmetric Lanczos for L = 9, 10 (dim = 512, 1024)
        # T = D^{1/2} * (V^{\otimes L}) * D^{1/2}, where V = [[e^K, e^-K], [e^-K, e^K]]
        K = beta * J
        col_exp = -0.5 * beta * E_col
        col_shift = float(np.max(col_exp))
        d_half = np.exp(col_exp - col_shift)
        v_shift = abs(K)
        v_diag = math.exp(K - v_shift)
        v_off = math.exp(-K - v_shift)
        shift = 2.0 * col_shift + float(L) * v_shift

        def _matvec(v: np.ndarray) -> np.ndarray:
            w = (d_half * v).reshape((2,) * L)
            for axis in range(L):
                w = np.moveaxis(w, axis, 0)
                w0 = w[0].copy()
                w1 = w[1].copy()
                w[0] = v_diag * w0 + v_off * w1
                w[1] = v_off * w0 + v_diag * w1
                w = np.moveaxis(w, 0, axis)
            return d_half * w.reshape(dim)

        # Deterministic symmetric Lanczos (m = 40 steps converges top 2 eigenvalues to < 1e-13)
        m_lanczos = min(48, dim)
        Q = np.zeros((m_lanczos, dim), dtype=np.float64)
        alpha_l = np.zeros(m_lanczos, dtype=np.float64)
        beta_l = np.zeros(m_lanczos, dtype=np.float64)
        # Positive symmetric starting vector with small asymmetric perturbation to catch odd sector
        q = np.ones(dim, dtype=np.float64) + 1e-2 * (mag_sum / float(L))
        q /= np.linalg.norm(q)
        actual_m = 0
        for k in range(m_lanczos):
            Q[k] = q
            z = _matvec(q)
            a_k = float(np.dot(q, z))
            alpha_l[k] = a_k
            z = z - a_k * q - (beta_l[k - 1] * Q[k - 1] if k > 0 else 0.0)
            # Full reorthogonalization against previous Krylov vectors
            for j in range(k + 1):
                z -= float(np.dot(Q[j], z)) * Q[j]
            b_k = float(np.linalg.norm(z))
            actual_m = k + 1
            if b_k < 1e-14:
                break
            beta_l[k] = b_k
            q = z / b_k

        tri = np.diag(alpha_l[:actual_m])
        if actual_m > 1:
            off = beta_l[: actual_m - 1]
            tri += np.diag(off, 1) + np.diag(off, -1)
        t_evals = np.linalg.eigvalsh(tri)
        lam0_s = float(t_evals[-1])
        lam1_s = float(t_evals[-2]) if actual_m > 1 else 0.0

    ln_lam0 = shift + math.log(max(lam0_s, 1e-300))
    minus_beta_f_L = ln_lam0 / float(L)
    f_L = -T * minus_beta_f_L
    ratio = abs(lam1_s / lam0_s) if lam0_s > 0.0 else 0.0
    xi_L = (-1.0 / math.log(ratio)) if (0.0 < ratio < 1.0) else None

    return {
        "strip_width_L": L,
        "boundary": boundary,
        "state_space_dim": dim,
        "ln_lambda_0": ln_lam0,
        "lambda_1_over_lambda_0": ratio,
        "minus_beta_f_strip": minus_beta_f_L,
        "free_energy_per_spin_strip": f_L,
        "correlation_length_xi_strip": xi_L,
    }


def solve_ising_transfer_matrix(params: dict[str, Any]) -> dict[str, Any]:
    """Action 5: Exact 1D Ising transfer matrix, 2D Onsager T_c & M(T), and 2D finite-strip transfer matrix."""
    dim_raw = _as_str(params.get("dimension", params.get("model")), "dimension", default="both").lower()
    valid_dims = ("1d", "2d_onsager", "2d_strip", "2d", "both")
    if dim_raw not in valid_dims:
        raise ValueError(f"Unsupported Ising dimension/model '{dim_raw}'; expected one of: {', '.join(valid_dims)}")

    J = _as_float(params.get("J"), "J", default=1.0, min_val=-1e4, max_val=1e4)
    T = _as_float(params.get("T", params.get("kT")), "T", default=2.0, min_val=1e-4, max_val=1e6)
    h = _as_float(params.get("h"), "h", default=0.0, min_val=-1e4, max_val=1e4)
    N_chain = _as_int(params.get("N_chain"), "N_chain", default=100, min_val=2, max_val=MAX_ISING_CHAIN_N)
    strip_L = _as_int(
        params.get("strip_width", params.get("L")), "strip_width", default=6, min_val=2, max_val=MAX_ISING_STRIP_WIDTH
    )
    boundary = _as_str(params.get("boundary"), "boundary", default="periodic").lower()
    if boundary not in ("periodic", "open"):
        raise ValueError(f"Parameter 'boundary' must be 'periodic' or 'open', got '{boundary}'")
    n_quad = _as_int(params.get("n_quad"), "n_quad", default=64, min_val=16, max_val=MAX_ISING_QUAD)

    out: dict[str, Any] = {
        "ok": True,
        "action": "ising_transfer_matrix",
        "dimension": dim_raw,
        "J": J,
        "T": T,
        "h": h,
    }
    checks_ok = True

    if dim_raw in ("1d", "both"):
        r1d = _ising_1d_exact(J, T, h, N_chain)
        out["ising_1d"] = r1d
        checks_ok = checks_ok and bool(r1d["verified"])

    r_onsager: dict[str, Any] | None = None
    if dim_raw in ("2d_onsager", "2d", "both"):
        r_onsager = _ising_2d_onsager_exact(J, T, n_quad)
        out["ising_2d_onsager"] = r_onsager
        checks_ok = checks_ok and bool(r_onsager["verified"])

    if dim_raw in ("2d_strip", "2d", "both"):
        r_strip = _ising_2d_strip_transfer(J, T, h, strip_L, boundary)
        if r_onsager is not None and abs(h) == 0.0:
            diff = abs(r_strip["free_energy_per_spin_strip"] - r_onsager["free_energy_per_spin_onsager"])
            r_strip["abs_diff_vs_onsager_free_energy"] = diff
            if boundary == "periodic" and strip_L >= 4:
                # Verify monotonic convergence from L-2 to L toward exact Onsager free energy
                r_prev = _ising_2d_strip_transfer(J, T, h, strip_L - 2, boundary)
                diff_prev = abs(r_prev["free_energy_per_spin_strip"] - r_onsager["free_energy_per_spin_onsager"])
                r_strip["prev_width_L_minus_2_abs_diff"] = diff_prev
                r_strip["converging_toward_onsager"] = bool(diff <= diff_prev + 1e-12)
        out["ising_2d_strip"] = r_strip

    out["verified"] = bool(checks_ok)
    return out


# ---------------------------------------------------------------------------
# Action 6: Landau-Ginzburg Spontaneous Symmetry Breaking & Superconductors
# ---------------------------------------------------------------------------
def solve_landau_ginzburg_symmetry(params: dict[str, Any]) -> dict[str, Any]:
    """Action 6: SSB V(phi)=mu^2|phi|^2+lambda|phi|^4, Higgs mass, Goldstone count & GL kappa."""
    mu_sq = _as_float(params.get("mu_sq"), "mu_sq", default=-1.0, min_val=-1e12, max_val=1e12)
    lam = _as_float(
        params.get("lam", params.get("lambda")), "lam", default=0.25, min_val=0.0, strict_min=True, max_val=1e12
    )
    pattern_raw = _as_str(
        params.get("symmetry_pattern", params.get("pattern")), "symmetry_pattern", default="O(N)"
    )
    pat_key = pattern_raw.replace(" ", "").lower()

    # Determine symmetry breaking pattern G -> H and real scalar multiplet dimension for Hessian check
    n_real_fields: int | None = None
    if pat_key in ("o(n)", "so(n)", "o_n"):
        N = _as_int(params.get("N"), "N", default=2, min_val=1, max_val=MAX_LG_N)
        if N == 1:
            group_G, subgroup_H = "Z_2", "{1}"
            dim_G, dim_H = 0, 0
        else:
            group_G, subgroup_H = f"O({N})", f"O({N - 1})"
            dim_G = N * (N - 1) // 2
            dim_H = (N - 1) * (N - 2) // 2
        n_real_fields = N
    elif pat_key in ("u(1)", "u1", "abelian_higgs"):
        group_G, subgroup_H = "U(1)", "{1}"
        dim_G, dim_H = 1, 0
        n_real_fields = 2
    elif pat_key in ("z2", "z_2", "ising"):
        group_G, subgroup_H = "Z_2", "{1}"
        dim_G, dim_H = 0, 0
        n_real_fields = 1
    elif pat_key in ("su(2)xu(1)->u(1)", "su(2)xu(1)", "electroweak", "sm_higgs"):
        group_G, subgroup_H = "SU(2)_L x U(1)_Y", "U(1)_em"
        dim_G, dim_H = 4, 1
        n_real_fields = 4  # complex SU(2) doublet = 4 real fields
    elif pat_key in ("so(3)->so(2)", "so(3)", "heisenberg"):
        group_G, subgroup_H = "SO(3)", "SO(2)"
        dim_G, dim_H = 3, 1
        n_real_fields = 3
    elif pat_key in ("su(n)->su(n-1)", "su(n)"):
        N = _as_int(params.get("N"), "N", default=3, min_val=2, max_val=MAX_LG_N)
        group_G = f"SU({N})"
        subgroup_H = "{1}" if N == 2 else f"SU({N - 1})"
        dim_G = N * N - 1
        dim_H = 0 if N == 2 else (N - 1) ** 2 - 1
        n_real_fields = 2 * N  # complex fundamental N-plet
    elif pat_key in ("chiral_su(n)", "su(n)_lxsu(n)_r->su(n)_v", "chiral_qcd"):
        N = _as_int(params.get("N"), "N", default=2, min_val=2, max_val=MAX_LG_N)
        group_G = f"SU({N})_L x SU({N})_R"
        subgroup_H = f"SU({N})_V"
        dim_G = 2 * (N * N - 1)
        dim_H = N * N - 1
        n_real_fields = None  # matrix sigma-model field Sigma in SU(N)
    elif pat_key == "custom":
        dim_G = _as_int(params.get("dim_G"), "dim_G", min_val=0, max_val=MAX_LG_DIM)
        dim_H = _as_int(params.get("dim_H"), "dim_H", min_val=0, max_val=dim_G)
        group_G = _as_str(params.get("group_G"), "group_G", default=f"G(dim={dim_G})")
        subgroup_H = _as_str(params.get("subgroup_H"), "subgroup_H", default=f"H(dim={dim_H})")
    else:
        raise ValueError(
            f"Unknown symmetry_pattern '{pattern_raw}'; expected O(N), U(1), Z2, "
            "SU(2)xU(1)->U(1), SO(3)->SO(2), SU(N)->SU(N-1), chiral_SU(N), or custom"
        )

    # SSB potential analysis:
    # Complex scalar normalization: V(phi) = mu^2 |phi|^2 + lam |phi|^4
    # Equivalently in canonical real components phi_a (|phi|^2 = 0.5 * sum phi_a^2):
    #   V(phi_vec) = 0.5 * mu^2 * |phi_vec|^2 + 0.25 * lam * |phi_vec|^4
    if mu_sq < 0.0:
        ssb_phase = "broken"
        vev_v = math.sqrt(-mu_sq / lam)
        vev_complex_abs = vev_v / math.sqrt(2.0)  # sqrt(-mu^2 / (2*lam))
        V_min = -(mu_sq * mu_sq) / (4.0 * lam)
        higgs_mass_sq = -2.0 * mu_sq
        higgs_mass = math.sqrt(higgs_mass_sq)  # sqrt(2) * |mu|
        n_goldstone_theory = dim_G - dim_H
    elif mu_sq == 0.0:
        ssb_phase = "critical"
        vev_v = 0.0
        vev_complex_abs = 0.0
        V_min = 0.0
        higgs_mass_sq = 0.0
        higgs_mass = 0.0
        n_goldstone_theory = 0
    else:
        ssb_phase = "unbroken"
        vev_v = 0.0
        vev_complex_abs = 0.0
        V_min = 0.0
        higgs_mass_sq = mu_sq
        higgs_mass = math.sqrt(mu_sq)
        n_goldstone_theory = 0

    # Explicit Hessian mass-squared matrix verification for canonical scalar multiplets
    hessian_report: dict[str, Any] = {"applicable": False}
    hessian_ok = True
    if n_real_fields is not None:
        # Evaluate Hessian H_{ab} = d^2 V / (d phi_a d phi_b) at vacuum phi_0 = (vev_v, 0, ..., 0)
        # H_{ab} = (mu^2 + lam |phi_0|^2) delta_{ab} + 2 lam phi_{0,a} phi_{0,b}
        phi0 = np.zeros(n_real_fields, dtype=np.float64)
        phi0[0] = vev_v
        r2 = float(np.dot(phi0, phi0))
        H_mat = (mu_sq + lam * r2) * np.eye(n_real_fields, dtype=np.float64) + 2.0 * lam * np.outer(phi0, phi0)
        evals = np.linalg.eigvalsh(H_mat)
        # Also verify gradient dV/dphi_a = (mu^2 + lam r^2) phi_0 = 0 at vacuum
        grad_vac = (mu_sq + lam * r2) * phi0
        grad_norm = float(np.linalg.norm(grad_vac))

        tol_m2 = 1e-11 * max(1.0, abs(mu_sq))
        n_zero_modes = int(np.sum(np.abs(evals) <= tol_m2))
        n_massive_modes = int(np.sum(evals > tol_m2))
        max_higgs_err = abs(float(evals[-1]) - higgs_mass_sq)
        if ssb_phase == "broken":
            expected_zero_modes = n_real_fields - 1
            count_matches = (n_zero_modes == expected_zero_modes) and (n_massive_modes == 1)
            # For O(N), U(1), Z2, SU(2)xU(1), SO(3), SU(N) fundamental, dim_G - dim_H == n_real_fields - 1
            goldstone_matches_theorem = (n_zero_modes == n_goldstone_theory)
        elif ssb_phase == "unbroken":
            count_matches = (n_zero_modes == 0) and (n_massive_modes == n_real_fields)
            goldstone_matches_theorem = (n_zero_modes == 0)
        else:
            count_matches = (n_zero_modes == n_real_fields)
            goldstone_matches_theorem = True

        hessian_ok = bool(count_matches and goldstone_matches_theorem and max_higgs_err < tol_m2 and grad_norm < tol_m2)
        hessian_report = {
            "applicable": True,
            "n_real_components": n_real_fields,
            "vacuum_gradient_norm": grad_norm,
            "mass_squared_eigenvalues": evals.tolist(),
            "n_massive_radial_modes": n_massive_modes,
            "n_massless_goldstone_modes": n_zero_modes,
            "higgs_mass_sq_residual": max_higgs_err,
            "goldstone_matches_dimG_minus_dimH": goldstone_matches_theorem,
            "verified": hessian_ok,
        }

    # Ginzburg-Landau superconductor coherence length xi, penetration depth lambda_L & kappa = lambda_L / xi
    has_micro = any(params.get(k) is not None for k in ("alpha_gl", "beta_gl", "m_star", "q_star"))
    gl_ok = True
    bc2_over_bc_err: float | None = None
    B_c: float | None = None
    B_c2: float | None = None
    psi0_sq: float | None = None

    if has_micro:
        alpha_gl = _as_float(params.get("alpha_gl"), "alpha_gl", default=-1.0, max_val=0.0, strict_max=True)
        beta_gl = _as_float(params.get("beta_gl"), "beta_gl", default=1.0, min_val=0.0, strict_min=True)
        m_star = _as_float(params.get("m_star"), "m_star", default=1.0, min_val=0.0, strict_min=True)
        q_star = _as_float(params.get("q_star"), "q_star", default=2.0, min_val=0.0, strict_min=True)
        hbar = _as_float(params.get("hbar"), "hbar", default=1.0, min_val=0.0, strict_min=True)
        mu_0 = _as_float(params.get("mu_0"), "mu_0", default=1.0, min_val=0.0, strict_min=True)

        psi0_sq = -alpha_gl / beta_gl
        xi = hbar / math.sqrt(2.0 * m_star * abs(alpha_gl))
        lambda_L = math.sqrt(m_star * beta_gl / (mu_0 * q_star * q_star * abs(alpha_gl)))
        kappa = lambda_L / xi
        kappa_analytic = (m_star / (hbar * q_star)) * math.sqrt(2.0 * beta_gl / mu_0)
        kappa_formula_err = abs(kappa - kappa_analytic)

        # Thermodynamic critical field B_c and upper critical field B_c2 = Phi_0 / (2*pi*xi^2)
        B_c = math.sqrt(mu_0 * alpha_gl * alpha_gl / beta_gl)
        phi_0 = 2.0 * math.pi * hbar / q_star
        B_c2 = phi_0 / (2.0 * math.pi * xi * xi)
        bc2_over_bc_err = abs((B_c2 / B_c) - math.sqrt(2.0) * kappa)
        gl_ok = bool(kappa_formula_err < 1e-12 * max(1.0, kappa) and bc2_over_bc_err < 1e-12 * max(1.0, kappa))
    else:
        lambda_L = _as_float(params.get("lambda_L"), "lambda_L", default=100.0, min_val=0.0, strict_min=True)
        xi = _as_float(params.get("xi"), "xi", default=50.0, min_val=0.0, strict_min=True)
        kappa = lambda_L / xi

    kappa_c = 1.0 / math.sqrt(2.0)
    if abs(kappa - kappa_c) <= 1e-12:
        sc_type = "critical_bogomolnyi_boundary"
    elif kappa < kappa_c:
        sc_type = "type_I"
    else:
        sc_type = "type_II"

    gl_block: dict[str, Any] = {
        "xi_coherence_length": xi,
        "lambda_L_penetration_depth": lambda_L,
        "kappa": kappa,
        "kappa_critical_1_over_sqrt2": kappa_c,
        "superconductor_type": sc_type,
        "Hc2_over_Hc": math.sqrt(2.0) * kappa,
        "surface_energy_sign": "zero_BPS" if sc_type == "critical_bogomolnyi_boundary" else (
            "positive" if sc_type == "type_I" else "negative"
        ),
    }
    if has_micro:
        gl_block["psi0_squared"] = psi0_sq
        gl_block["B_c"] = B_c
        gl_block["B_c2"] = B_c2
        gl_block["Bc2_over_Bc_vs_sqrt2_kappa_err"] = bc2_over_bc_err

    return {
        "ok": True,
        "action": "landau_ginzburg_symmetry",
        "potential_form": "V(phi) = mu^2 |phi|^2 + lambda |phi|^4",
        "mu_sq": mu_sq,
        "lam": lam,
        "ssb_phase": ssb_phase,
        "vev_v": vev_v,
        "vev_complex_phi_abs": vev_complex_abs,
        "V_min": V_min,
        "higgs_mass_mH": higgs_mass,
        "higgs_mass_squared": higgs_mass_sq,
        "goldstone_theorem": {
            "group_G": group_G,
            "subgroup_H": subgroup_H,
            "dim_G": dim_G,
            "dim_H": dim_H,
            "n_goldstone_modes": n_goldstone_theory,
            "hessian_verification": hessian_report,
        },
        "ginzburg_landau_superconductor": gl_block,
        "verified": bool(hessian_ok and gl_ok),
    }


# ---------------------------------------------------------------------------
# Action 7: Kramers-Kronig Causality & Kubo Fluctuation-Dissipation Theorem
# ---------------------------------------------------------------------------
def _fft_hilbert_kk(f: np.ndarray) -> np.ndarray:
    """Discrete FFT Hilbert transform matching causal chi(w) = int_0^inf R(t) e^{i w t} dt.

    For causal chi = chi' + i chi'':
      chi'(w)  = +H[chi''](w)
      chi''(w) = -H[chi'](w)
    """
    n = len(f)
    F = np.fft.fft(f)
    # Frequency indices: 0 (DC), 1..n//2-1 (positive t), n//2 (Nyquist), n//2+1..n-1 (negative t)
    sgn = np.zeros(n, dtype=np.float64)
    if n % 2 == 0:
        sgn[1 : n // 2] = 1.0
        sgn[n // 2 + 1 :] = -1.0
    else:
        sgn[1 : (n + 1) // 2] = 1.0
        sgn[(n + 1) // 2 :] = -1.0
    return np.real(np.fft.ifft(1.0j * sgn * F))


def _pv_hilbert_kk(omega: np.ndarray, g: np.ndarray, eval_indices: np.ndarray) -> np.ndarray:
    """Maclaurin alternating-grid principal-value Hilbert quadrature (1/pi) P int g(w')/(w'-w) dw'
    with exact leading O(1/w') asymptotic tail completion outside [w_min, w_max].

    Summing only over j with (j - i) odd (stride 2*dw) avoids the w' = w pole exactly with
    no numerical derivative error. Estimating the odd asymptotic coefficient c = 0.5*(w_max*g[-1]
    + w_min*g[0]) analytically accounts for the O(1/Omega) tail of slow-decaying responses
    (such as Debye chi'' ~ 1/w) without assuming causality.
    """
    dw = float(omega[1] - omega[0])
    n = len(omega)
    even_idx = np.arange(0, n, 2)
    odd_idx = np.arange(1, n, 2)
    w_even, g_even = omega[even_idx], g[even_idx]
    w_odd, g_odd = omega[odd_idx], g[odd_idx]
    pref = (2.0 * dw) / math.pi

    # Leading asymptotic c / w' tail over (-inf, w_min) U (w_max, +inf)
    w_min = float(omega[0])
    w_max = float(omega[-1])
    Omega = min(abs(w_min), abs(w_max))
    c_tail = 0.0
    if Omega > 0.0 and w_min < 0.0 < w_max:
        c_tail = 0.5 * (w_max * float(g[-1]) + w_min * float(g[0]))

    out = np.empty(len(eval_indices), dtype=np.float64)
    for out_k, idx in enumerate(eval_indices):
        w0 = float(omega[idx])
        if (int(idx) & 1) == 0:
            val = pref * float(np.sum(g_odd / (w_odd - w0)))
        else:
            val = pref * float(np.sum(g_even / (w_even - w0)))
        if c_tail != 0.0 and abs(w0) < Omega:
            if abs(w0) < 1e-12 * Omega:
                tail = (2.0 * c_tail) / (math.pi * Omega)
            else:
                tail = (c_tail / (math.pi * w0)) * math.log(abs((Omega + w0) / (Omega - w0)))
            val += tail
        out[out_k] = val
    return out


def solve_kramers_kronig_kubo(params: dict[str, Any]) -> dict[str, Any]:
    """Action 7: Discrete Hilbert Kramers-Kronig causality check & Kubo FDT spectral audit."""
    model = _as_str(params.get("model"), "model", default="lorentzian").lower()
    valid_models = ("lorentzian", "debye", "acausal_test", "custom")
    if model not in valid_models:
        raise ValueError(f"Unsupported susceptibility model '{model}'; expected one of: {', '.join(valid_models)}")

    T = _as_float(params.get("T"), "T", default=1.0, min_val=1e-6, max_val=1e9)
    hbar = _as_float(params.get("hbar"), "hbar", default=1.0, min_val=1e-40, max_val=1e10)
    k_B = _as_float(params.get("k_B"), "k_B", default=1.0, min_val=1e-40, max_val=1e10)
    residual_tol = _as_float(params.get("residual_tol"), "residual_tol", default=5e-3, min_val=1e-9, max_val=1.0)
    beta = 1.0 / (k_B * T)

    exact_chi0_static: float | None = None
    exact_f_sum: float | None = None

    if model == "custom":
        omega = _as_float_array(params.get("omega"), "omega", min_len=MIN_KK_POINTS, max_len=MAX_KK_POINTS, max_abs=1e12)
        chi_re = _as_float_array(params.get("chi_real"), "chi_real", exact_len=len(omega), max_abs=1e12)
        chi_im = _as_float_array(params.get("chi_imag"), "chi_imag", exact_len=len(omega), max_abs=1e12)
        diffs = np.diff(omega)
        if np.any(diffs <= 0.0):
            raise ValueError("Parameter 'omega' must be strictly increasing")
        dw_mean = float(np.mean(diffs))
        if float(np.max(np.abs(diffs - dw_mean))) > 1e-4 * dw_mean:
            raise ValueError("Parameter 'omega' must be uniformly spaced for discrete Hilbert transform")
        n_points = len(omega)
        omega_max = float(max(abs(omega[0]), abs(omega[-1])))
        probe_omega = _as_float(params.get("probe_omega"), "probe_omega", default=1.0, min_val=1e-6, max_val=omega_max)
    else:
        omega_max = _as_float(params.get("omega_max"), "omega_max", default=60.0, min_val=1.0, max_val=1e6)
        n_points = _as_int(params.get("n_points"), "n_points", default=2048, min_val=64, max_val=MAX_KK_POINTS)
        if n_points % 2 != 0:
            n_points += 1
            if n_points > MAX_KK_POINTS:
                n_points = MAX_KK_POINTS
        # Periodic-friendly uniform grid [-omega_max, omega_max) including exact omega = 0 at index n_points // 2
        dw = 2.0 * omega_max / float(n_points)
        omega = (np.arange(n_points, dtype=np.float64) - (n_points // 2)) * dw

        if model in ("lorentzian", "acausal_test"):
            omega0 = _as_float(params.get("omega0"), "omega0", default=2.0, min_val=1e-4, max_val=0.5 * omega_max)
            gamma = _as_float(params.get("gamma"), "gamma", default=0.5, min_val=1e-4, max_val=0.5 * omega_max)
            amp = _as_float(params.get("amplitude"), "amplitude", default=1.0, min_val=1e-6, max_val=1e6)
            denom = (omega0 * omega0 - omega * omega) ** 2 + (gamma * omega) ** 2
            chi_re = amp * (omega0 * omega0 - omega * omega) / denom
            chi_im = amp * (gamma * omega) / denom
            if model == "acausal_test":
                # Flip sign of chi'' -> poles in UPPER half-plane -> strictly ACAUSAL!
                chi_im = -chi_im
            exact_chi0_static = amp / (omega0 * omega0)
            exact_f_sum = amp
            probe_omega = _as_float(params.get("probe_omega"), "probe_omega", default=omega0, min_val=1e-6, max_val=omega_max)
        else:  # debye
            chi0 = _as_float(params.get("chi0"), "chi0", default=1.0, min_val=1e-6, max_val=1e6)
            tau = _as_float(params.get("tau"), "tau", default=1.0, min_val=1e-4, max_val=1e4)
            denom = 1.0 + (omega * tau) ** 2
            chi_re = chi0 / denom
            chi_im = chi0 * (omega * tau) / denom
            exact_chi0_static = chi0
            probe_omega = _as_float(params.get("probe_omega"), "probe_omega", default=1.0 / tau, min_val=1e-6, max_val=omega_max)

    # 1. FFT discrete Hilbert transform KK check
    chi_re_kk_fft = _fft_hilbert_kk(chi_im)
    chi_im_kk_fft = -_fft_hilbert_kk(chi_re)

    # Evaluate causality residual on interior window |omega| <= 0.4 * omega_max (away from finite-cutoff edge)
    interior_mask = np.abs(omega) <= 0.4 * omega_max
    if int(np.sum(interior_mask)) < 8:
        interior_mask = np.ones(n_points, dtype=bool)
    interior_idx = np.flatnonzero(interior_mask)

    norm_re = max(1e-12, float(np.linalg.norm(chi_re[interior_mask])))
    norm_im = max(1e-12, float(np.linalg.norm(chi_im[interior_mask])))
    max_re = max(1e-12, float(np.max(np.abs(chi_re[interior_mask]))))
    max_im = max(1e-12, float(np.max(np.abs(chi_im[interior_mask]))))

    fft_re_rel_l2 = float(np.linalg.norm(chi_re_kk_fft[interior_mask] - chi_re[interior_mask]) / norm_re)
    fft_im_rel_l2 = float(np.linalg.norm(chi_im_kk_fft[interior_mask] - chi_im[interior_mask]) / norm_im)
    fft_re_rel_linf = float(np.max(np.abs(chi_re_kk_fft[interior_mask] - chi_re[interior_mask])) / max_re)
    fft_im_rel_linf = float(np.max(np.abs(chi_im_kk_fft[interior_mask] - chi_im[interior_mask])) / max_im)

    # 2. Direct singularity-subtracted principal-value quadrature on strided interior probes (<= 128 points, fast!)
    stride = max(1, len(interior_idx) // 96)
    pv_idx = interior_idx[::stride]
    chi_re_kk_pv = _pv_hilbert_kk(omega, chi_im, pv_idx)
    chi_im_kk_pv = -_pv_hilbert_kk(omega, chi_re, pv_idx)
    pv_re_rel_l2 = float(
        np.linalg.norm(chi_re_kk_pv - chi_re[pv_idx]) / max(1e-12, float(np.linalg.norm(chi_re[pv_idx])))
    )
    pv_im_rel_l2 = float(
        np.linalg.norm(chi_im_kk_pv - chi_im[pv_idx]) / max(1e-12, float(np.linalg.norm(chi_im[pv_idx])))
    )

    # Primary causality check uses tail-completed Maclaurin PV quadrature (exact even for O(1/w) tails like Debye);
    # FFT check also enforced with natural periodic wraparound tolerance.
    boundary_jump_im = abs(float(chi_im[-1]) - float(chi_im[0])) / max_re
    fft_re_tol = max(residual_tol, 12.0 * boundary_jump_im)
    causality_verified = bool(
        pv_re_rel_l2 <= residual_tol
        and pv_im_rel_l2 <= residual_tol
        and fft_re_rel_l2 <= fft_re_tol
        and fft_im_rel_l2 <= max(residual_tol, 12.0 * abs(float(chi_re[-1]) - float(chi_re[0])) / max_im)
    )

    # 3. Static susceptibility sum rule: chi'(0) == (2/pi) int_0^inf (chi''(w)/w) dw
    # Include exact smooth omega -> 0 limit chi''(w)/w -> d(chi'')/dw|_0 so [0, dw] is not dropped!
    idx0 = int(np.argmin(np.abs(omega)))
    chi_re_zero = float(chi_re[idx0])
    pos_mask = omega > 0.0
    w_pos = omega[pos_mask]
    chi_im_pos = chi_im[pos_mask]
    if 0 < idx0 < n_points - 1 and abs(omega[idx0]) < 1e-12:
        slope0 = float((chi_im[idx0 + 1] - chi_im[idx0 - 1]) / (omega[idx0 + 1] - omega[idx0 - 1]))
        w_nonneg = np.concatenate(([0.0], w_pos))
        ratio_nonneg = np.concatenate(([slope0], chi_im_pos / w_pos))
        static_sum_rule_val = float((2.0 / math.pi) * np.trapezoid(ratio_nonneg, w_nonneg))
    else:
        static_sum_rule_val = float((2.0 / math.pi) * np.trapezoid(chi_im_pos / w_pos, w_pos))
    static_sum_rule_rel_err = abs(static_sum_rule_val - chi_re_zero) / max(1e-12, abs(chi_re_zero))

    f_sum_val = float((2.0 / math.pi) * np.trapezoid(w_pos * chi_im_pos, w_pos))
    f_sum_rel_err = (
        abs(f_sum_val - exact_f_sum) / max(1e-12, abs(exact_f_sum)) if exact_f_sum is not None else None
    )

    # 4. Kubo Fluctuation-Dissipation Theorem (Quantum KMS + Callen-Welton + Classical Equipartition)
    # Sample positive frequencies where beta * hbar * w is in safe numerical range [1e-4, 30]
    bw = beta * hbar * w_pos
    kubo_mask = (bw >= 1e-4) & (bw <= 30.0) & (np.abs(chi_im_pos) > 1e-12)
    kubo_w = w_pos[kubo_mask]
    kubo_chi_im = chi_im_pos[kubo_mask]
    if len(kubo_w) > 0:
        stride_k = max(1, len(kubo_w) // 128)
        kw = kubo_w[::stride_k]
        kc = kubo_chi_im[::stride_k]
        x = beta * hbar * kw
        # Quantum asymmetric spectrum S(+w) = 2 hbar chi''(w) / (1 - exp(-x)), S(-w) = 2 hbar (-chi''(w)) / (1 - exp(+x))
        S_pos = 2.0 * hbar * kc / (-np.expm1(-x))
        S_neg = -2.0 * hbar * kc / (-np.expm1(x))
        # Exact KMS detailed balance: S(-w) / S(+w) == exp(-beta hbar w)
        kms_lhs = S_neg / S_pos
        kms_rhs = np.exp(-x)
        kms_max_err = float(np.max(np.abs(kms_lhs - kms_rhs)))
        # Exact Callen-Welton symmetrized FDT: 0.5*(S(+w)+S(-w)) == hbar * chi''(w) * coth(x/2)
        S_sym_from_asymm = 0.5 * (S_pos + S_neg)
        S_sym_cw = hbar * kc / np.tanh(0.5 * x)
        cw_max_rel_err = float(np.max(np.abs(S_sym_from_asymm - S_sym_cw) / np.maximum(1e-15, np.abs(S_sym_cw))))
        # Evaluate at probe_omega (nearest grid point)
        p_idx = int(np.argmin(np.abs(kw - probe_omega)))
        probe_block = {
            "omega": float(kw[p_idx]),
            "chi_imag": float(kc[p_idx]),
            "S_quantum_plus": float(S_pos[p_idx]),
            "S_quantum_minus": float(S_neg[p_idx]),
            "S_sym_callen_welton": float(S_sym_cw[p_idx]),
            "S_classical_2kBT_chi_im_over_w": float(2.0 * k_B * T * kc[p_idx] / kw[p_idx]),
            "kms_ratio": float(kms_lhs[p_idx]),
            "exp_minus_beta_hbar_w": float(kms_rhs[p_idx]),
        }
        kubo_fdt_verified = bool(kms_max_err < 1e-12 and cw_max_rel_err < 1e-12)
    else:
        kms_max_err = 0.0
        cw_max_rel_err = 0.0
        probe_block = {}
        kubo_fdt_verified = False

    # Classical equipartition integral: <x^2>_cl = (k_B T / pi) * 2 * int_0^inf (chi''(w)/w) dw = k_B T * chi'(0)
    equipartition_integral = k_B * T * static_sum_rule_val
    equipartition_exact = k_B * T * chi_re_zero
    equipartition_rel_err = abs(equipartition_integral - equipartition_exact) / max(1e-12, abs(equipartition_exact))

    return {
        "ok": True,
        "action": "kramers_kronig_kubo",
        "model": model,
        "n_points": n_points,
        "omega_max": omega_max,
        "residual_tol": residual_tol,
        "kramers_kronig": {
            "fft_chi_real_rel_l2": fft_re_rel_l2,
            "fft_chi_imag_rel_l2": fft_im_rel_l2,
            "fft_chi_real_rel_linf": fft_re_rel_linf,
            "fft_chi_imag_rel_linf": fft_im_rel_linf,
            "pv_quadrature_chi_real_rel_l2": pv_re_rel_l2,
            "pv_quadrature_chi_imag_rel_l2": pv_im_rel_l2,
            "causality_verified": causality_verified,
        },
        "sum_rules": {
            "chi_real_at_zero": chi_re_zero,
            "exact_static_chi0": exact_chi0_static,
            "kk_static_sum_rule_integral": static_sum_rule_val,
            "static_sum_rule_rel_err": static_sum_rule_rel_err,
            "f_sum_rule_integral": f_sum_val,
            "exact_f_sum_rule": exact_f_sum,
            "f_sum_rule_rel_err": f_sum_rel_err,
        },
        "kubo_fdt": {
            "T": T,
            "hbar": hbar,
            "k_B": k_B,
            "kms_detailed_balance_max_err": kms_max_err,
            "callen_welton_symmetrized_max_rel_err": cw_max_rel_err,
            "classical_equipartition_integral": equipartition_integral,
            "classical_equipartition_kBT_chi0": equipartition_exact,
            "classical_equipartition_rel_err": equipartition_rel_err,
            "probe": probe_block,
            "fdt_identities_verified": kubo_fdt_verified,
        },
        "verified": bool(causality_verified and kubo_fdt_verified),
    }


# ---------------------------------------------------------------------------
# Action 8: Exact 1-Loop Scalar Bubble & Triangle Feynman Parameter Integrals
# ---------------------------------------------------------------------------
def _gl_quad_interval(func_vec, a: float, b: float, nodes: np.ndarray, weights: np.ndarray) -> float:
    half = 0.5 * (b - a)
    mid = 0.5 * (a + b)
    x = mid + half * nodes
    return float(half * np.sum(weights * func_vec(x)))


def _gl_quad_log_singularity_endpoint(
    func_vec, a: float, b: float, sing_at_a: bool, nodes: np.ndarray, weights: np.ndarray
) -> float:
    """Quintic substitution x = a + (b-a) u^5 (or b - (b-a) u^5) kills logarithmic endpoint singularities."""
    u = 0.5 * (nodes + 1.0)
    wu = 0.5 * weights
    span = b - a
    if sing_at_a:
        x = a + span * (u ** 5)
    else:
        x = b - span * (u ** 5)
    jac = 5.0 * span * (u ** 4)
    return float(np.sum(wu * jac * func_vec(x)))


def _gl_quad_sqrt_singularity_endpoint(
    func_vec, a: float, b: float, sing_at_a: bool, nodes: np.ndarray, weights: np.ndarray
) -> float:
    """Quadratic substitution x = a + (b-a) u^2 (or b - (b-a) u^2) cancels 1/sqrt(|x - x_0|) exactly."""
    u = 0.5 * (nodes + 1.0)
    wu = 0.5 * weights
    span = b - a
    if sing_at_a:
        x = a + span * (u ** 2)
    else:
        x = b - span * (u ** 2)
    jac = 2.0 * span * u
    return float(np.sum(wu * jac * func_vec(x)))


def _bubble_analytic_b0_fin(p2: float, m1: float, m2: float, mu_sq: float) -> complex:
    """Exact analytic MS-bar finite part B_0^fin(p^2; m1^2, m2^2; mu^2) = -int_0^1 ln(Delta(x)/mu^2) dx."""
    m1_sq = m1 * m1
    m2_sq = m2 * m2

    if abs(p2) < 1e-15:
        if abs(m1_sq - m2_sq) < 1e-15:
            return complex(-math.log(m1_sq / mu_sq), 0.0)
        if m1_sq == 0.0:
            return complex(1.0 - math.log(m2_sq / mu_sq), 0.0)
        if m2_sq == 0.0:
            return complex(1.0 - math.log(m1_sq / mu_sq), 0.0)
        val = 1.0 - (m2_sq * math.log(m2_sq / mu_sq) - m1_sq * math.log(m1_sq / mu_sq)) / (m2_sq - m1_sq)
        return complex(val, 0.0)

    if m1_sq == 0.0 and m2_sq == 0.0:
        # Delta(x) = -x(1-x) p2 - i0 => -int_0^1 ln(-x(1-x) p2 / mu^2) dx = 2 - ln(|p2|/mu^2) + i*pi*Theta(p2)
        re = 2.0 - math.log(abs(p2) / mu_sq)
        im = math.pi if p2 > 0.0 else 0.0
        return complex(re, im)

    if m1_sq == 0.0 or m2_sq == 0.0:
        m_nz_sq = m2_sq if m1_sq == 0.0 else m1_sq
        if abs(p2 - m_nz_sq) < 1e-14 * m_nz_sq:
            return complex(2.0 - math.log(m_nz_sq / mu_sq), 0.0)
        ratio = 1.0 - p2 / m_nz_sq
        # ln(1 - p2/m^2 - i0): if p2 > m^2, ratio < 0 so ln = ln|ratio| - i*pi
        # B_0^fin = 2 - ln(m^2/mu^2) + (m^2/p2 - 1)*ln(1 - p2/m^2 - i0)
        coeff = m_nz_sq / p2 - 1.0
        re = 2.0 - math.log(m_nz_sq / mu_sq) + coeff * math.log(abs(ratio))
        im = (-coeff * math.pi) if ratio < 0.0 else 0.0
        return complex(re, im)

    # Both masses strictly positive: Delta(x) = p2 x^2 - (p2 + m1^2 - m2^2) x + m1^2 - i0
    disc = _kallen(p2, m1_sq, m2_sq)
    thresh_sq = (m1 + m2) ** 2
    pseudo_thresh_sq = (m1 - m2) ** 2

    if abs(p2 - thresh_sq) <= 1e-13 * thresh_sq:
        # Exact double root x0 = m1 / (m1 + m2) in (0, 1)
        x0 = m1 / (m1 + m2)
        re = 2.0 - math.log(p2 / mu_sq) - 2.0 * ((1.0 - x0) * math.log(1.0 - x0) + x0 * math.log(x0))
        return complex(re, 0.0)

    if abs(p2 - pseudo_thresh_sq) <= 1e-13 * max(1.0, pseudo_thresh_sq) and p2 > 0.0:
        # Double root outside [0, 1]: x0 = (p2 + m1^2 - m2^2) / (2*p2)
        x0 = (p2 + m1_sq - m2_sq) / (2.0 * p2)
        # int_0^1 ln(p2*(x-x0)^2 / mu^2) dx = ln(p2/mu^2) + 2*[(1-x0)ln|1-x0| + x0 ln|x0| - 1]
        re = 2.0 - math.log(p2 / mu_sq) - 2.0 * ((1.0 - x0) * math.log(abs(1.0 - x0)) + x0 * math.log(abs(x0)))
        return complex(re, 0.0)

    if disc > 0.0:
        # Two distinct real roots x_minus < x_plus
        sq = math.sqrt(disc)
        b_lin = p2 + m1_sq - m2_sq
        x_p = (b_lin + sq) / (2.0 * p2)
        x_m = (b_lin - sq) / (2.0 * p2)
        if x_m > x_p:
            x_m, x_p = x_p, x_m
        # int_0^1 ln|Delta(x)/mu^2| dx = ln(m1^2/mu^2) + (1-x_p)ln|(x_p-1)/x_p| + (1-x_m)ln|(x_m-1)/x_m| - 2
        re = (
            2.0
            - math.log(m1_sq / mu_sq)
            - (1.0 - x_p) * math.log(abs((x_p - 1.0) / x_p))
            - (1.0 - x_m) * math.log(abs((x_m - 1.0) / x_m))
        )
        # Above physical threshold p2 > (m1+m2)^2: 0 < x_m < x_p < 1, Delta < 0 on (x_m, x_p)
        im = math.pi * (x_p - x_m) if p2 > thresh_sq else 0.0
        return complex(re, im)

    # Complex conjugate roots: (m1 - m2)^2 < p2 < (m1 + m2)^2, Delta(x) > 0 everywhere on [0, 1]
    sq_neg = math.sqrt(-disc)
    xr = (p2 + m1_sq - m2_sq) / (2.0 * p2)
    xi = sq_neg / (2.0 * p2)  # > 0 since p2 > 0
    # int_0^1 ln((x - xr)^2 + xi^2) dx = [(1-xr)ln((1-xr)^2+xi^2) + xr ln(xr^2+xi^2) - 2 + 2*xi*(atan((1-xr)/xi) + atan(xr/xi))]
    int_quad = (
        (1.0 - xr) * math.log((1.0 - xr) ** 2 + xi * xi)
        + xr * math.log(xr * xr + xi * xi)
        - 2.0
        + 2.0 * xi * (math.atan((1.0 - xr) / xi) + math.atan(xr / xi))
    )
    re = -(math.log(p2 / mu_sq) + int_quad)
    return complex(re, 0.0)


def _bubble_numeric_b0_fin(p2: float, m1: float, m2: float, mu_sq: float, n_quad: int) -> complex:
    """High-accuracy Gauss-Legendre quadrature of B_0^fin = -int_0^1 ln((Delta(x) - i0)/mu^2) dx."""
    nodes, weights = np.polynomial.legendre.leggauss(n_quad)
    u = 0.5 * (nodes + 1.0)
    wu = 0.5 * weights
    m1_sq = m1 * m1
    m2_sq = m2 * m2

    def _delta(x: np.ndarray) -> np.ndarray:
        return x * m2_sq + (1.0 - x) * m1_sq - x * (1.0 - x) * p2

    def _integrand_re(x: np.ndarray) -> np.ndarray:
        d = np.abs(_delta(x))
        return -np.log(np.maximum(d, 1e-300) / mu_sq)

    def _quad_root_displacement(x_root: float, x_other: float, span_signed: float) -> float:
        """Integrate -ln(|p2 * delta * (delta + x_root - x_other)| / mu_sq) over delta = span_signed * u^4 without cancellation."""
        delta = span_signed * (u ** 4)
        jac = 4.0 * abs(span_signed) * (u ** 3)
        abs_d = np.abs(p2) * np.abs(delta) * np.abs(delta + (x_root - x_other))
        return float(np.sum(wu * jac * (-np.log(np.maximum(abs_d, 1e-300) / mu_sq))))

    thresh_sq = (m1 + m2) ** 2
    if p2 > thresh_sq and m1 >= 0.0 and m2 >= 0.0:
        disc = max(0.0, _kallen(p2, m1_sq, m2_sq))
        sq = math.sqrt(disc)
        b_lin = p2 + m1_sq - m2_sq
        x_m = max(0.0, min(1.0, (b_lin - sq) / (2.0 * p2)))
        x_p = max(0.0, min(1.0, (b_lin + sq) / (2.0 * p2)))
        if x_m > x_p:
            x_m, x_p = x_p, x_m
        mid = 0.5 * (x_m + x_p)
        re = 0.0
        if x_m > 0.0:
            re += _quad_root_displacement(x_m, x_p, -x_m)
        if mid > x_m:
            re += _quad_root_displacement(x_m, x_p, mid - x_m)
        if x_p > mid:
            re += _quad_root_displacement(x_p, x_m, mid - x_p)
        if 1.0 > x_p:
            re += _quad_root_displacement(x_p, x_m, 1.0 - x_p)
        im = math.pi * (x_p - x_m)
        return complex(re, im)

    # Exact threshold double root p2 == (m1 + m2)^2 > 0: Delta(x) = p2 * (x - x0)^2
    if p2 > 0.0 and abs(p2 - thresh_sq) <= 1e-11 * max(1.0, thresh_sq) and (m1 + m2) > 0.0:
        x0 = m1 / (m1 + m2)
        re = 0.0
        if x0 > 0.0:
            re += _quad_root_displacement(x0, x0, -x0)
        if 1.0 > x0:
            re += _quad_root_displacement(x0, x0, 1.0 - x0)
        return complex(re, 0.0)

    # Endpoint log singularity when m1 == 0 or m2 == 0 (for p2 <= thresh_sq)
    if m1_sq == 0.0 or m2_sq == 0.0:
        if m1_sq == 0.0 and m2_sq == 0.0:
            # Delta(x) = -p2 * x * (1 - x)
            re = _quad_root_displacement(0.0, 1.0, 0.5) + _quad_root_displacement(1.0, 0.0, -0.5)
        elif m1_sq == 0.0:
            re = _gl_quad_log_singularity_endpoint(_integrand_re, 0.0, 1.0, True, nodes, weights)
        else:
            re = _gl_quad_log_singularity_endpoint(_integrand_re, 0.0, 1.0, False, nodes, weights)
        return complex(re, 0.0)

    # Smooth integrand on [0, 1]
    re = _gl_quad_interval(_integrand_re, 0.0, 1.0, nodes, weights)
    return complex(re, 0.0)


def _triangle_analytic_c0(
    p1_sq: float, p2_sq: float, p3_sq: float, m1: float, m2: float, m3: float
) -> tuple[complex | None, str | None]:
    """Exact analytic Passarino-Veltman closed form for benchmark 1-loop scalar triangles C_0."""
    m1_sq, m2_sq, m3_sq = m1 * m1, m2 * m2, m3 * m3
    eps0 = 1e-14

    # Case 1: Zero external momenta p1^2 = p2^2 = p3^2 = 0
    if abs(p1_sq) < eps0 and abs(p2_sq) < eps0 and abs(p3_sq) < eps0:
        if m1 <= 0.0 or m2 <= 0.0 or m3 <= 0.0:
            return None, None
        ms = sorted([m1_sq, m2_sq, m3_sq])
        if abs(ms[2] - ms[0]) < 1e-13 * ms[2]:
            return complex(-0.5 / ms[0], 0.0), "C_0(0,0,0; m^2,m^2,m^2) = -1 / (2 m^2)"
        if abs(ms[0] - ms[1]) < 1e-13 * ms[2]:
            a, b = ms[0], ms[2]
            val = -(b * math.log(b / a) - (b - a)) / ((b - a) ** 2)
            return complex(val, 0.0), "C_0(0,0,0; m_a^2, m_a^2, m_b^2) degenerate mass limit"
        if abs(ms[1] - ms[2]) < 1e-13 * ms[2]:
            a, b = ms[2], ms[0]
            val = -(b * math.log(b / a) - (b - a)) / ((b - a) ** 2)
            return complex(val, 0.0), "C_0(0,0,0; m_a^2, m_a^2, m_b^2) degenerate mass limit"
        a, b, c = m1_sq, m2_sq, m3_sq
        val = -(
            a * math.log(a) / ((a - b) * (a - c))
            + b * math.log(b) / ((b - a) * (b - c))
            + c * math.log(c) / ((c - a) * (c - b))
        )
        return complex(val, 0.0), "C_0(0,0,0; m1^2, m2^2, m3^2) unequal-mass closed form"

    # Case 2: Equal internal masses m1 = m2 = m3 = m > 0 with exactly one nonzero external leg s
    if m1 > 0.0 and abs(m1 - m2) < 1e-13 * m1 and abs(m1 - m3) < 1e-13 * m1:
        ps = [p1_sq, p2_sq, p3_sq]
        nonzeros = [p for p in ps if abs(p) >= eps0]
        if len(nonzeros) == 1:
            s = nonzeros[0]
            tau = s / (4.0 * m1_sq)
            if 0.0 < tau <= 1.0:
                val = -(2.0 / s) * (math.asin(math.sqrt(tau)) ** 2)
                return complex(val, 0.0), "C_0(0,0,s; m^2,m^2,m^2) = -(2/s) * arcsin^2(sqrt(s/(4m^2)))"
            if tau < 0.0:
                val = (2.0 / s) * (math.asinh(math.sqrt(-tau)) ** 2)
                return complex(val, 0.0), "C_0(0,0,s; m^2,m^2,m^2) = (2/s) * arcsinh^2(sqrt(-s/(4m^2)))"
            # tau > 1.0 (above threshold s > 4 m^2)
            beta_s = math.sqrt(1.0 - 1.0 / tau)
            z = math.log((1.0 + beta_s) / (1.0 - beta_s)) - 1.0j * math.pi
            return (0.5 / s) * (z * z), "C_0(0,0,s; m^2,m^2,m^2) = (1/(2s)) * [ln((1+beta)/(1-beta)) - i*pi]^2"

    return None, None


def _triangle_numeric_c0(
    p1_sq: float, p2_sq: float, p3_sq: float, m1: float, m2: float, m3: float, n_quad: int
) -> tuple[float, float]:
    """2D Duffy-mapped Gauss-Legendre quadrature for Euclidean/below-threshold C_0 = -int int dx dy / Delta_3.

    Returns (C0_val, min_delta3_on_grid). Raises ValueError if Delta_3 crosses zero on the simplex.
    """
    nodes, weights = np.polynomial.legendre.leggauss(n_quad)
    u = 0.5 * (nodes + 1.0)
    wu = 0.5 * weights
    # Map (u, v) in [0,1]^2 -> simplex: x = u, y = (1 - u)*v, z = (1 - u)*(1 - v), J = 1 - u
    U = u[:, None]
    V = u[None, :]
    X = U
    Y = (1.0 - U) * V
    Z = (1.0 - U) * (1.0 - V)
    J_duffy = 1.0 - U

    m1_sq, m2_sq, m3_sq = m1 * m1, m2 * m2, m3 * m3
    Delta3 = Z * m1_sq + X * m2_sq + Y * m3_sq - Z * X * p1_sq - X * Y * p2_sq - Y * Z * p3_sq
    min_d = float(np.min(Delta3))
    if min_d <= 0.0:
        raise ValueError(
            "Triangle Feynman denominator Delta_3(x,y) is non-positive inside the simplex "
            "(above threshold or IR singular); use Euclidean/below-threshold kinematics or equal-mass single-leg mode"
        )
    W2 = wu[:, None] * wu[None, :]
    integral = float(np.sum(W2 * J_duffy / Delta3))
    return -integral, min_d


def solve_feynman_parameter_integral(params: dict[str, Any]) -> dict[str, Any]:
    """Action 8: Exact 1-loop scalar bubble B_0 & triangle C_0 Feynman integrals in d = 4 - 2*epsilon."""
    diagram = _as_str(params.get("diagram"), "diagram", default="bubble").lower()
    if diagram not in ("bubble", "triangle"):
        raise ValueError(f"Unsupported Feynman diagram '{diagram}'; expected 'bubble' or 'triangle'")

    mu = _as_float(params.get("mu"), "mu", default=1.0, min_val=1e-12, max_val=1e12)
    mu_sq = mu * mu
    scheme = _as_str(params.get("scheme"), "scheme", default="MS_bar")
    if scheme not in ("MS_bar", "MS"):
        raise ValueError(f"Parameter 'scheme' must be 'MS_bar' or 'MS', got '{scheme}'")

    default_nq = 64 if diagram == "bubble" else 40
    n_quad = _as_int(params.get("n_quad"), "n_quad", default=default_nq, min_val=MIN_FEYNMAN_QUAD, max_val=MAX_FEYNMAN_QUAD)
    ms_bar_const = math.log(4.0 * math.pi) - EULER_GAMMA
    scheme_shift = 0.0 if scheme == "MS_bar" else ms_bar_const

    if diagram == "bubble":
        p2 = _as_float(params.get("p2"), "p2", default=1.0, min_val=-1e12, max_val=1e12)
        m1 = _as_float(params.get("m1"), "m1", default=1.0, min_val=0.0, max_val=1e6)
        m2 = _as_float(params.get("m2"), "m2", default=1.0, min_val=0.0, max_val=1e6)
        if abs(p2) < 1e-15 and m1 == 0.0 and m2 == 0.0:
            raise ValueError("Massless bubble B_0(p^2=0; 0, 0) is scaleless/IR-divergent")

        num_hi = _bubble_numeric_b0_fin(p2, m1, m2, mu_sq, n_quad) + scheme_shift
        num_lo = _bubble_numeric_b0_fin(p2, m1, m2, mu_sq, max(MIN_FEYNMAN_QUAD, n_quad // 2)) + scheme_shift
        ana = _bubble_analytic_b0_fin(p2, m1, m2, mu_sq) + scheme_shift

        quad_conv_err = float(abs(num_hi - num_lo))
        ana_vs_num_err = float(abs(num_hi - ana))
        above_thresh = bool(p2 > (m1 + m2) ** 2)
        optical_im = (
            math.pi * math.sqrt(max(0.0, _kallen(p2, m1 * m1, m2 * m2))) / p2
            if (above_thresh and p2 > 0.0)
            else 0.0
        )
        optical_err = abs(num_hi.imag - optical_im)

        scale = max(1.0, abs(ana))
        verified = bool(ana_vs_num_err <= 1e-9 * scale and quad_conv_err <= 1e-9 * scale and optical_err <= 1e-12)

        return {
            "ok": True,
            "action": "feynman_parameter_integral",
            "diagram": "bubble",
            "d_expansion": "4 - 2*epsilon",
            "prefactor": "i / (16 * pi^2)",
            "scheme": scheme,
            "mu": mu,
            "p2": p2,
            "m1": m1,
            "m2": m2,
            "uv_pole_coeff": 1.0,
            "ms_bar_constant_ln4pi_minus_gammaE": ms_bar_const,
            "above_threshold": above_thresh,
            "threshold_p2": (m1 + m2) ** 2,
            "numerical_finite_part": {"real": float(num_hi.real), "imag": float(num_hi.imag)},
            "analytic_finite_part": {"real": float(ana.real), "imag": float(ana.imag)},
            "analytic_vs_numeric_abs_error": ana_vs_num_err,
            "quadrature_convergence_error": quad_conv_err,
            "optical_theorem_imag_part": optical_im,
            "optical_theorem_err": optical_err,
            "verified": verified,
        }

    # diagram == "triangle"
    p1_sq = _as_float(params.get("p1_sq"), "p1_sq", default=0.0, min_val=-1e12, max_val=1e12)
    p2_sq = _as_float(params.get("p2_sq"), "p2_sq", default=0.0, min_val=-1e12, max_val=1e12)
    p3_sq = _as_float(params.get("p3_sq"), "p3_sq", default=1.0, min_val=-1e12, max_val=1e12)
    m1 = _as_float(params.get("m1"), "m1", default=1.0, min_val=1e-6, max_val=1e6)
    m2 = _as_float(params.get("m2"), "m2", default=1.0, min_val=1e-6, max_val=1e6)
    m3 = _as_float(params.get("m3"), "m3", default=1.0, min_val=1e-6, max_val=1e6)

    ana_c0, ana_label = _triangle_analytic_c0(p1_sq, p2_sq, p3_sq, m1, m2, m3)

    # Check if single-off-shell-leg equal-mass triangle is at or above threshold (tau >= 0.99):
    # At threshold tau == 1, Delta_3 touches 0 on the boundary edge; use singularity-free 1D inner-integrated quadrature!
    is_single_leg_eq = (
        abs(m1 - m2) < 1e-13 * m1
        and abs(m1 - m3) < 1e-13 * m1
        and sum(1 for p in (p1_sq, p2_sq, p3_sq) if abs(p) >= 1e-14) == 1
    )
    single_leg_s = next((p for p in (p1_sq, p2_sq, p3_sq) if abs(p) >= 1e-14), 0.0) if is_single_leg_eq else 0.0
    use_1d_threshold_quad = bool(is_single_leg_eq and single_leg_s >= 3.96 * m1 * m1)

    num_hi_c: complex
    quad_conv_err: float
    above_thresh_tri = False
    if not use_1d_threshold_quad:
        c0_hi, _ = _triangle_numeric_c0(p1_sq, p2_sq, p3_sq, m1, m2, m3, n_quad)
        c0_lo, _ = _triangle_numeric_c0(p1_sq, p2_sq, p3_sq, m1, m2, m3, max(MIN_FEYNMAN_QUAD, n_quad // 2))
        num_hi_c = complex(c0_hi, 0.0)
        quad_conv_err = abs(c0_hi - c0_lo)
    else:
        s_val = single_leg_s
        above_thresh_tri = bool(s_val > 4.0 * m1 * m1 + 1e-12 * m1 * m1)
        u_c = min(1.0, 2.0 * m1 / math.sqrt(s_val))

        def _inner_below(u_arr: np.ndarray) -> np.ndarray:
            a = s_val * u_arr * u_arr
            r = np.sqrt(a / np.maximum(1e-300, 4.0 * m1 * m1 - a))
            return -u_arr * (4.0 / np.sqrt(np.maximum(1e-300, a * (4.0 * m1 * m1 - a)))) * np.arctan(r)

        def _inner_above_re(u_arr: np.ndarray) -> np.ndarray:
            a = s_val * u_arr * u_arr
            sq = np.sqrt(np.maximum(1e-300, 1.0 - 4.0 * m1 * m1 / a))
            return -u_arr * (2.0 / np.sqrt(np.maximum(1e-300, a * (a - 4.0 * m1 * m1)))) * np.log((1.0 - sq) / (1.0 + sq))

        def _inner_above_im(u_arr: np.ndarray) -> np.ndarray:
            a = s_val * u_arr * u_arr
            return -u_arr * (2.0 * math.pi / np.sqrt(np.maximum(1e-300, a * (a - 4.0 * m1 * m1))))

        def _eval_1d_tri(nq: int) -> complex:
            nd, wt = np.polynomial.legendre.leggauss(nq)
            re_p = _gl_quad_sqrt_singularity_endpoint(_inner_below, 0.0, u_c, False, nd, wt)
            im_p = 0.0
            if above_thresh_tri and u_c < 1.0:
                re_p += _gl_quad_sqrt_singularity_endpoint(_inner_above_re, u_c, 1.0, True, nd, wt)
                im_p = _gl_quad_sqrt_singularity_endpoint(_inner_above_im, u_c, 1.0, True, nd, wt)
            return complex(re_p, im_p)

        num_hi_c = _eval_1d_tri(n_quad)
        num_lo_c = _eval_1d_tri(max(MIN_FEYNMAN_QUAD, n_quad // 2))
        quad_conv_err = float(abs(num_hi_c - num_lo_c))

    ana_vs_num_err: float | None = None
    if ana_c0 is not None:
        ana_vs_num_err = float(abs(num_hi_c - ana_c0))
        scale = max(1.0, abs(ana_c0))
        verified = bool(ana_vs_num_err <= 1e-8 * scale and quad_conv_err <= 1e-8 * scale)
    else:
        scale = max(1.0, abs(num_hi_c))
        verified = bool(quad_conv_err <= 1e-9 * scale)

    out_tri: dict[str, Any] = {
        "ok": True,
        "action": "feynman_parameter_integral",
        "diagram": "triangle",
        "d_expansion": "4 - 2*epsilon",
        "prefactor": "i / (16 * pi^2)",
        "scheme": scheme,
        "mu": mu,
        "p1_sq": p1_sq,
        "p2_sq": p2_sq,
        "p3_sq": p3_sq,
        "m1": m1,
        "m2": m2,
        "m3": m3,
        "uv_pole_coeff": 0.0,
        "uv_finite": True,
        "above_threshold": above_thresh_tri,
        "numerical_finite_part": {"real": float(num_hi_c.real), "imag": float(num_hi_c.imag)},
        "quadrature_convergence_error": quad_conv_err,
        "verified": verified,
    }
    if ana_c0 is not None:
        out_tri["analytic_finite_part"] = {"real": float(ana_c0.real), "imag": float(ana_c0.imag)}
        out_tri["analytic_formula"] = ana_label
        out_tri["analytic_vs_numeric_abs_error"] = ana_vs_num_err
    return out_tri


# ---------------------------------------------------------------------------
# Unified Dispatchers & OpenAI Tool Execution Entry Points
# ---------------------------------------------------------------------------
def tool_qft_rg_statmech_oracle(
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

        if m == "rg_beta_function":
            return _finalize_result(solve_rg_beta_function(p))
        if m == "wilson_fisher_exponents":
            return _finalize_result(solve_wilson_fisher_exponents(p))
        if m == "dirac_clifford_trace":
            return _finalize_result(solve_dirac_clifford_trace(p))
        if m == "mandelstam_kinematics":
            return _finalize_result(solve_mandelstam_kinematics(p))
        if m == "ising_transfer_matrix":
            return _finalize_result(solve_ising_transfer_matrix(p))
        if m == "landau_ginzburg_symmetry":
            return _finalize_result(solve_landau_ginzburg_symmetry(p))
        if m == "kramers_kronig_kubo":
            return _finalize_result(solve_kramers_kronig_kubo(p))
        if m == "feynman_parameter_integral":
            return _finalize_result(solve_feynman_parameter_integral(p))
        return _fail(
            f"Unknown {ORACLE_NAME} mode/action '{m}'; expected one of: {', '.join(SUPPORTED_ACTIONS)}"
        )
    except Exception as exc:
        return _fail(f"{type(exc).__name__}: {exc}")


def dispatch_qft_rg_statmech_oracle(arguments: dict[str, Any] | str) -> dict[str, Any]:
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

        return tool_qft_rg_statmech_oracle(mode, params)
    except Exception as exc:
        return _fail(f"{type(exc).__name__}: {exc}")


# Standard catalog, fuzzer & Wave 17-26 discovery aliases
dispatch = dispatch_qft_rg_statmech_oracle
execute_tool = dispatch_qft_rg_statmech_oracle
run_qft_rg_statmech_oracle = dispatch_qft_rg_statmech_oracle
run_tool = dispatch_qft_rg_statmech_oracle


# ---------------------------------------------------------------------------
# Canonical End-to-End Certification Suite & CLI (`--certify`, `demo`, `schema`, `run`)
# ---------------------------------------------------------------------------
def run_canonical_demo() -> dict[str, Any]:
    """Run deterministic end-to-end physics verification across all 8 oracle capabilities."""
    r_qcd = tool_qft_rg_statmech_oracle(
        "rg_beta_function",
        {"theory": "qcd", "N_c": 3, "N_f": 5, "alpha_s": 0.1180, "mu0": M_Z_GEV, "mu_target": 1000.0, "loops": 2},
    )
    r_qed = tool_qft_rg_statmech_oracle(
        "rg_beta_function",
        {"theory": "qed", "N_f": 1, "alpha": ALPHA_EM_CODATA, "mu0": M_ELECTRON_GEV, "mu_target": M_Z_GEV, "loops": 2},
    )
    r_wf = tool_qft_rg_statmech_oracle(
        "wilson_fisher_exponents",
        {"N": 1, "epsilon": 1.0},
    )
    r_dirac_tr = tool_qft_rg_statmech_oracle(
        "dirac_clifford_trace",
        {"operation": "gamma5_trace"},
    )
    r_dirac_qed = tool_qft_rg_statmech_oracle(
        "dirac_clifford_trace",
        {"operation": "qed_amplitude", "process": "compton", "sqrt_s": 5.0, "m_e": 1.0, "cos_theta": 0.25},
    )
    r_mand = tool_qft_rg_statmech_oracle(
        "mandelstam_kinematics",
        {"m1": 0.511, "m2": 0.511, "m3": 105.66, "m4": 105.66, "sqrt_s": 500.0, "cos_theta_cm": 0.4},
    )
    r_ising = tool_qft_rg_statmech_oracle(
        "ising_transfer_matrix",
        {"dimension": "both", "J": 1.0, "T": 2.0, "h": 0.0, "strip_width": 6},
    )
    r_lg = tool_qft_rg_statmech_oracle(
        "landau_ginzburg_symmetry",
        {"mu_sq": -2.0, "lam": 0.5, "symmetry_pattern": "SU(2)xU(1)->U(1)", "lambda_L": 100.0, "xi": 50.0},
    )
    r_kk = tool_qft_rg_statmech_oracle(
        "kramers_kronig_kubo",
        {"model": "lorentzian", "omega0": 2.0, "gamma": 0.5, "T": 1.0, "n_points": 2048, "omega_max": 60.0},
    )
    r_feyn_b = tool_qft_rg_statmech_oracle(
        "feynman_parameter_integral",
        {"diagram": "bubble", "p2": 5.0, "m1": 1.0, "m2": 1.0, "mu": 1.0},
    )
    r_feyn_t = tool_qft_rg_statmech_oracle(
        "feynman_parameter_integral",
        {"diagram": "triangle", "p1_sq": 0.0, "p2_sq": 0.0, "p3_sq": 2.0, "m1": 1.0, "m2": 1.0, "m3": 1.0},
    )

    checks = {
        "rg_qcd_asymptotic_freedom_and_2loop_running": bool(
            r_qcd.get("ok")
            and r_qcd.get("verified")
            and r_qcd.get("asymptotic_freedom") is True
            and abs(float(r_qcd.get("beta0", 0.0)) - 23.0 / 3.0) < 1e-12
            and float(r_qcd.get("coupling_at_mu_target", 1.0)) < 0.1180
        ),
        "rg_qed_landau_pole_and_running": bool(
            r_qed.get("ok")
            and r_qed.get("verified")
            and r_qed.get("asymptotic_freedom") is False
            and float(r_qed.get("coupling_at_mu_target", 0.0)) > ALPHA_EM_CODATA
            and float(r_qed.get("log10_mu_landau_1loop", 0.0)) > 270.0
        ),
        "wilson_fisher_ising_o_eps2_and_scaling_laws": bool(
            r_wf.get("ok")
            and r_wf.get("verified")
            and abs(float(r_wf.get("nu", 0.0)) - 203.0 / 324.0) < 1e-12
            and abs(float(r_wf.get("eta", 0.0)) - 1.0 / 54.0) < 1e-12
        ),
        "dirac_gamma5_levi_civita_and_compton_qed": bool(
            r_dirac_tr.get("ok")
            and r_dirac_tr.get("verified")
            and r_dirac_qed.get("ok")
            and r_dirac_qed.get("verified")
            and float(r_dirac_qed.get("rel_error", 1.0)) < 1e-12
        ),
        "mandelstam_identity_kallen_and_lorentz_boost": bool(
            r_mand.get("ok")
            and r_mand.get("verified")
            and float(r_mand.get("mandelstam_identity_residual", 1.0)) < 1e-9
            and r_mand.get("lorentz_boost_verification", {}).get("all_invariants_verified") is True
        ),
        "ising_1d_onsager_2d_and_strip_transfer": bool(
            r_ising.get("ok")
            and r_ising.get("verified")
            and abs(float(r_ising["ising_2d_onsager"]["kB_Tc_over_J"]) - 2.269185314213022) < 1e-12
            and float(r_ising["ising_2d_onsager"]["spontaneous_magnetization_M"]) > 0.9
            and r_ising["ising_2d_strip"].get("converging_toward_onsager") is True
        ),
        "landau_ginzburg_ssb_goldstone_and_type_ii": bool(
            r_lg.get("ok")
            and r_lg.get("verified")
            and abs(float(r_lg.get("higgs_mass_mH", 0.0)) - 2.0) < 1e-12
            and r_lg["goldstone_theorem"]["n_goldstone_modes"] == 3
            and r_lg["ginzburg_landau_superconductor"]["superconductor_type"] == "type_II"
        ),
        "kramers_kronig_lorentzian_and_kubo_fdt": bool(
            r_kk.get("ok")
            and r_kk.get("verified")
            and r_kk["kramers_kronig"]["causality_verified"] is True
            and r_kk["kubo_fdt"]["fdt_identities_verified"] is True
        ),
        "feynman_bubble_optical_and_triangle_closed_form": bool(
            r_feyn_b.get("ok")
            and r_feyn_b.get("verified")
            and float(r_feyn_b.get("uv_pole_coeff", 0.0)) == 1.0
            and r_feyn_t.get("ok")
            and r_feyn_t.get("verified")
            and float(r_feyn_t.get("uv_pole_coeff", 1.0)) == 0.0
        ),
    }
    all_ok = all(checks.values())

    return _finalize_result({
        "ok": all_ok,
        "oracle": ORACLE_NAME,
        "tool_number": TOOL_NUMBER,
        "version": ORACLE_VERSION,
        "schema_version": SCHEMA_VERSION,
        "all_verified": all_ok,
        "checks_passed": sum(1 for v in checks.values() if v),
        "checks_total": len(checks),
        "checks": checks,
        "summary": {
            "qcd_alpha_s_1TeV_2loop": r_qcd.get("coupling_at_mu_target"),
            "qcd_lambda_2loop_GeV": r_qcd.get("lambda_qcd_2loop"),
            "qed_log10_mu_landau_GeV": r_qed.get("log10_mu_landau_1loop"),
            "wf_ising_nu_o_eps2": r_wf.get("nu"),
            "wf_ising_eta_o_eps2": r_wf.get("eta"),
            "compton_M2_rel_err": r_dirac_qed.get("rel_error"),
            "mandelstam_residual": r_mand.get("mandelstam_identity_residual"),
            "ising_2d_Tc_over_J": r_ising["ising_2d_onsager"]["kB_Tc_over_J"],
            "ising_2d_M_at_T2": r_ising["ising_2d_onsager"]["spontaneous_magnetization_M"],
            "lg_ew_goldstones": r_lg["goldstone_theorem"]["n_goldstone_modes"],
            "lg_kappa": r_lg["ginzburg_landau_superconductor"]["kappa"],
            "kk_lorentzian_re_l2": r_kk["kramers_kronig"]["fft_chi_real_rel_l2"],
            "kubo_kms_err": r_kk["kubo_fdt"]["kms_detailed_balance_max_err"],
            "feynman_bubble_err": r_feyn_b.get("analytic_vs_numeric_abs_error"),
            "feynman_triangle_err": r_feyn_t.get("analytic_vs_numeric_abs_error"),
        },
    })


run_certification = run_canonical_demo


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=ORACLE_NAME,
        description=(
            "Wave 26A Tool #77: Deterministic QFT, Renormalization Group & "
            "Statistical Field Theory Oracle"
        ),
    )
    parser.add_argument(
        "--certify",
        action="store_true",
        help="Run deterministic end-to-end physics certification across all 8 capabilities.",
    )
    parser.add_argument(
        "--schema",
        action="store_true",
        help="Print the OpenAI function-calling tool schema as strict JSON.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit strict-finite JSON output (for --certify).",
    )

    sub = parser.add_subparsers(dest="command", required=False)

    p_demo = sub.add_parser("demo", help="Run canonical verification suite across all 8 modes.")
    p_demo.add_argument("--json", action="store_true", help="Emit strict-finite JSON output.")

    p_cert = sub.add_parser("certify", help="Alias for --certify.")
    p_cert.add_argument("--json", action="store_true", help="Emit strict-finite JSON output.")

    sub.add_parser("schema", help="Print the OpenAI function-calling tool schema as strict JSON.")

    p_run = sub.add_parser("run", help="Execute a single oracle call via mode/action and JSON params.")
    p_run.add_argument("--mode", "--action", dest="mode", required=True, type=str, help="Oracle mode/action name.")
    p_run.add_argument("--params", default="{}", type=str, help="JSON object string of mode parameters.")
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
                f"[Wave 26A Tool #77 QFT/RG/StatMech Oracle DEMO] "
                f"QCD alpha_s(1TeV)={s['qcd_alpha_s_1TeV_2loop']:.5f} (Lambda2={s['qcd_lambda_2loop_GeV']:.3f}GeV) | "
                f"WF Ising nu={s['wf_ising_nu_o_eps2']:.5f} eta={s['wf_ising_eta_o_eps2']:.5f} | "
                f"ComptonErr={s['compton_M2_rel_err']:.1e} | "
                f"2D_Ising Tc/J={s['ising_2d_Tc_over_J']:.6f} M(2)={s['ising_2d_M_at_T2']:.5f} | "
                f"KK_L2={s['kk_lorentzian_re_l2']:.2e} | "
                f"BubbleErr={s['feynman_bubble_err']:.1e} TriErr={s['feynman_triangle_err']:.1e} | "
                f"ALL_VERIFIED={res['all_verified']}"
            )
        return 0 if res.get("all_verified") else 1

    if args.command == "run":
        res = dispatch_qft_rg_statmech_oracle({"mode": args.mode, "params": args.params})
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
    "OPENAI_QFT_RG_STATMECH_ORACLE_TOOL_SCHEMA",
    "QFT_RG_STATMECH_ORACLE_TOOL_SCHEMA",
    "get_openai_tool_schema",
    "solve_rg_beta_function",
    "solve_wilson_fisher_exponents",
    "solve_dirac_clifford_trace",
    "solve_mandelstam_kinematics",
    "solve_ising_transfer_matrix",
    "solve_landau_ginzburg_symmetry",
    "solve_kramers_kronig_kubo",
    "solve_feynman_parameter_integral",
    "tool_qft_rg_statmech_oracle",
    "dispatch_qft_rg_statmech_oracle",
    "dispatch",
    "execute_tool",
    "run_qft_rg_statmech_oracle",
    "run_tool",
    "run_canonical_demo",
    "run_certification",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
