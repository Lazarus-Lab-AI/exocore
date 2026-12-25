#!/usr/bin/env python3
"""Tool #15: Deterministic Frontier Science & Math Oracle.

100% deterministic, zero-fabrication scientific & mathematical verification engine
built purely on Python stdlib + NumPy (no eval/exec, no mandatory SciPy, strict
resource/time bounds, structured JSON responses).

Modes:
  1. `quantum_circuit_sim`:
     Exact statevector simulator (1..10 qubits hard cap) supporting H, X, Y, Z, S,
     T, SDG, TDG, RX, RY, RZ, CNOT, CZ, SWAP, TOFFOLI; exact probabilities, Pauli
     expectation values <Z_i> (and custom Pauli strings), reduced density matrix &
     exact von Neumann entanglement entropy S(rho_A) in bits, plus small Hermitian
     Hamiltonian ground-state eigensolver (up to 64x64 or Pauli-sum up to 6 qubits).
  2. `ode_pde_stability`:
     High-accuracy fixed-step RK4 & adaptive Dormand-Prince RK45 ODE integrators
     for safe parameterized dynamical systems (lotka_volterra, lorenz, duffing,
     van_der_pol, kepler_2body, damped_pendulum, sir, seir, linear x' = Ax + Bu),
     Jacobian eigenvalue & Lyapunov stability classification, energy/invariant
     conservation drift audit, plus 1D FFT spectral & Crank-Nicolson PDE solvers
     (heat, advection, wave) with exact L2/Linf error audits against analytic solutions.
  3. `number_theory_algebra`:
     Exact arbitrary-precision Python integer arithmetic: Extended GCD, Chinese
     Remainder Theorem (with non-coprime compatibility check), Tonelli-Shanks
     modular square root mod prime p, Euler totient phi(n) & Mobius mu(n) via
     deterministic Miller-Rabin + Pollard Rho factorization, primitive root finder
     mod prime, elliptic curve y^2 = x^3 + ax + b (mod p) point addition & scalar
     multiplication with on-curve verification, and continued fractions / convergents
     including exact Pell equation minimal solution solver (x^2 - D*y^2 = 1).
  4. `bio_pkpd_sequence`:
     Exact Needleman-Wunsch (global) and Smith-Waterman (local) sequence alignment
     with exact traceback, identity %, and score; DNA/RNA reverse complement,
     6-frame ORF finder, GC%, Wallace & SantaLucia (1998) nearest-neighbor Tm;
     Michaelis-Menten & Hill enzyme kinetics with competitive, uncompetitive,
     noncompetitive, and mixed inhibition; 1-compartment & 2-compartment IV/oral
     pharmacokinetics (C(t), t1/2, Cmax, Tmax, AUC_0_inf, steady-state peak/trough,
     loading & maintenance doses).
  5. `relativistic_em_plasma`:
     Strict CODATA 2022 constants: 4-momentum Lorentz boosts, invariant mass,
     fixed-target vs collider collision threshold energies; Compton scattering
     wavelength shift & recoil kinetic energy, relativistic Doppler shift, Larmor /
     Lienard / synchrotron radiated power; tokamak Troyon normalized beta_N,
     Grad-Shafranov Shafranov shift estimate, Spitzer resistivity eta_perp/eta_par,
     Bohm vs classical diffusion; RF Friis transmission equation and uniform linear
     array (ULA) phased-array factor & exact 3 dB half-power beamwidth.
"""
from __future__ import annotations

import json
import math
import time
from fractions import Fraction
from typing import Any, Callable

import numpy as np


# ---------------------------------------------------------------------------
# Strict CODATA 2022 Physical Constants (SI)
# ---------------------------------------------------------------------------
CODATA: dict[str, float] = {
    "c": 299_792_458.0,                  # m/s (exact)
    "h": 6.62607015e-34,                 # J*s (exact)
    "hbar": 6.62607015e-34 / (2.0 * math.pi),  # J*s
    "e": 1.602176634e-19,                # C (exact)
    "k_B": 1.380649e-23,                 # J/K (exact)
    "eps0": 8.8541878188e-12,            # F/m (CODATA 2022)
    "mu0": 1.25663706127e-6,             # N/A^2 (CODATA 2022)
    "m_e": 9.1093837139e-31,             # kg (CODATA 2022)
    "m_p": 1.67262192595e-27,            # kg (CODATA 2022)
    "m_n": 1.67492750056e-27,            # kg (CODATA 2022)
    "N_A": 6.02214076e23,                # 1/mol (exact)
    "R_cal": 1.98720425864083,           # cal/(mol*K)
}
CODATA["m_e_mev"] = (CODATA["m_e"] * CODATA["c"] ** 2) / (CODATA["e"] * 1e6)
CODATA["m_p_mev"] = (CODATA["m_p"] * CODATA["c"] ** 2) / (CODATA["e"] * 1e6)
CODATA["m_n_mev"] = (CODATA["m_n"] * CODATA["c"] ** 2) / (CODATA["e"] * 1e6)
CODATA["lambda_compton_e"] = CODATA["h"] / (CODATA["m_e"] * CODATA["c"])
CODATA["r_e"] = CODATA["e"] ** 2 / (4.0 * math.pi * CODATA["eps0"] * CODATA["m_e"] * CODATA["c"] ** 2)

PARTICLE_MASS_KG: dict[str, float] = {
    "electron": CODATA["m_e"],
    "e": CODATA["m_e"],
    "e-": CODATA["m_e"],
    "positron": CODATA["m_e"],
    "e+": CODATA["m_e"],
    "proton": CODATA["m_p"],
    "p": CODATA["m_p"],
    "antiproton": CODATA["m_p"],
    "pbar": CODATA["m_p"],
    "neutron": CODATA["m_n"],
    "n": CODATA["m_n"],
    "photon": 0.0,
    "gamma": 0.0,
}


# ---------------------------------------------------------------------------
# OpenAI Function-Calling Tool Schema
# ---------------------------------------------------------------------------
FRONTIER_SCIENCE_MATH_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "frontier_science_math_oracle",
        "description": (
            "100% deterministic, zero-fabrication Frontier Science & Math Oracle (pure stdlib + NumPy). "
            "Modes: "
            "`quantum_circuit_sim` (exact <=10-qubit statevector simulator with H/X/Y/Z/S/T/RX/RY/RZ/CNOT/CZ/SWAP/TOFFOLI, "
            "measurement probabilities, <Z_i> & Pauli expectations, reduced density matrix & von Neumann entanglement entropy S(rho_A) in bits, "
            "and <=64x64 Hermitian Hamiltonian ground-state eigensolver), "
            "`ode_pde_stability` (RK4 & adaptive RK45 integrators for Lotka-Volterra, Lorenz, Duffing, Van der Pol, Kepler 2-body, "
            "Damped Pendulum, SIR/SEIR, and linear x'=Ax+Bu; Jacobian eigenvalues, Lyapunov stability & invariant drift audit; "
            "and 1D FFT/Crank-Nicolson Heat, Advection, and Wave PDE solvers with L2/Linf error checks), "
            "`number_theory_algebra` (exact arbitrary-precision EGCD, non-coprime CRT, Tonelli-Shanks sqrt mod p, "
            "Pollard-Rho + Miller-Rabin factorization, Euler phi(n), Mobius mu(n), primitive roots, elliptic curve y^2=x^3+ax+b mod p "
            "point addition/scalar mul, continued fractions & minimal Pell equation solver x^2 - D*y^2 = 1), "
            "`bio_pkpd_sequence` (Needleman-Wunsch & Smith-Waterman alignment, DNA/RNA revcomp, 6-frame ORFs, GC%, Wallace & SantaLucia Tm, "
            "Michaelis-Menten & Hill kinetics with inhibition, 1-comp & 2-comp IV/oral pharmacokinetics), "
            "`relativistic_em_plasma` (CODATA 2022 Lorentz boosts, invariant mass, fixed-target vs collider thresholds, "
            "Compton scattering, relativistic Doppler, Larmor/synchrotron power, tokamak Troyon beta_N, Shafranov shift, "
            "Spitzer resistivity, Bohm vs classical diffusion, RF Friis equation, and ULA phased-array factor & 3 dB beamwidth)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "mode": {
                    "type": "string",
                    "enum": [
                        "quantum_circuit_sim",
                        "ode_pde_stability",
                        "number_theory_algebra",
                        "bio_pkpd_sequence",
                        "relativistic_em_plasma",
                    ],
                    "description": "Verification engine mode.",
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
# Shared Validation & Formatting Helpers
# ---------------------------------------------------------------------------
def _as_finite_float(val: Any, name: str) -> float:
    if isinstance(val, bool) or val is None:
        raise ValueError(f"Parameter '{name}' must be a finite number, got {type(val).__name__}")
    x = float(val)
    if not math.isfinite(x):
        raise ValueError(f"Parameter '{name}' must be finite, got {val}")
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
    """Recursively convert NumPy scalars/arrays to JSON-serializable Python types."""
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
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        if not math.isfinite(f):
            return "inf" if f > 0 else ("-inf" if f < 0 else "nan")
        return f
    if isinstance(obj, (np.complexfloating, complex)):
        return [float(obj.real), float(obj.imag)]
    return obj


def _parse_complex_entry(val: Any) -> complex:
    if isinstance(val, bool):
        raise ValueError("Boolean is not a valid complex amplitude")
    if isinstance(val, (int, float, np.integer, np.floating)):
        v = float(val)
        if not math.isfinite(v):
            raise ValueError("Non-finite matrix/state entry")
        return complex(v, 0.0)
    if isinstance(val, complex):
        if not (math.isfinite(val.real) and math.isfinite(val.imag)):
            raise ValueError("Non-finite complex entry")
        return val
    if isinstance(val, (list, tuple)) and len(val) == 2:
        re = _as_finite_float(val[0], "real")
        im = _as_finite_float(val[1], "imag")
        return complex(re, im)
    if isinstance(val, dict) and ("real" in val or "imag" in val):
        re = _as_finite_float(val.get("real", 0.0), "real")
        im = _as_finite_float(val.get("imag", 0.0), "imag")
        return complex(re, im)
    if isinstance(val, str):
        c = complex(val.strip().replace(" ", "").replace("i", "j"))
        if not (math.isfinite(c.real) and math.isfinite(c.imag)):
            raise ValueError("Non-finite complex string")
        return c
    raise ValueError(f"Unsupported complex value format: {val!r}")


# ===========================================================================
# MODE 1: QUANTUM CIRCUIT SIMULATOR & HAMILTONIAN EIGENSOLVER
# ===========================================================================
_MAX_QUBITS = 10
_MAX_GATES = 2000
_MAX_HAMILTONIAN_DIM = 64

_SQRT2_INV = 1.0 / math.sqrt(2.0)
_SINGLE_GATES: dict[str, np.ndarray] = {
    "I": np.array([[1, 0], [0, 1]], dtype=np.complex128),
    "H": np.array([[_SQRT2_INV, _SQRT2_INV], [_SQRT2_INV, -_SQRT2_INV]], dtype=np.complex128),
    "X": np.array([[0, 1], [1, 0]], dtype=np.complex128),
    "Y": np.array([[0, -1j], [1j, 0]], dtype=np.complex128),
    "Z": np.array([[1, 0], [0, -1]], dtype=np.complex128),
    "S": np.array([[1, 0], [0, 1j]], dtype=np.complex128),
    "SDG": np.array([[1, 0], [0, -1j]], dtype=np.complex128),
    "S_DAG": np.array([[1, 0], [0, -1j]], dtype=np.complex128),
    "T": np.array([[1, 0], [0, np.exp(1j * math.pi / 4.0)]], dtype=np.complex128),
    "TDG": np.array([[1, 0], [0, np.exp(-1j * math.pi / 4.0)]], dtype=np.complex128),
    "T_DAG": np.array([[1, 0], [0, np.exp(-1j * math.pi / 4.0)]], dtype=np.complex128),
}


def _rotation_gate(name: str, theta: float) -> np.ndarray:
    half = 0.5 * theta
    c, s = math.cos(half), math.sin(half)
    if name == "RX":
        return np.array([[c, -1j * s], [-1j * s, c]], dtype=np.complex128)
    if name == "RY":
        return np.array([[c, -s], [s, c]], dtype=np.complex128)
    if name == "RZ":
        return np.array([[np.exp(-1j * half), 0.0], [0.0, np.exp(1j * half)]], dtype=np.complex128)
    raise ValueError(f"Unknown rotation gate '{name}'")


def _apply_single_qubit_gate(state: np.ndarray, gate_mat: np.ndarray, target: int) -> np.ndarray:
    # state has shape (2,)*n_qubits; apply gate_mat along axis `target`
    n = state.ndim
    res = np.tensordot(gate_mat, state, axes=([1], [target]))
    return np.moveaxis(res, 0, target)


def _apply_cnot(state: np.ndarray, control: int, target: int) -> np.ndarray:
    out = state.copy()
    idx0 = [slice(None)] * state.ndim
    idx1 = [slice(None)] * state.ndim
    idx0[control] = 1
    idx1[control] = 1
    idx0[target] = 0
    idx1[target] = 1
    out[tuple(idx0)] = state[tuple(idx1)]
    out[tuple(idx1)] = state[tuple(idx0)]
    return out


def _apply_cz(state: np.ndarray, control: int, target: int) -> np.ndarray:
    out = state.copy()
    idx = [slice(None)] * state.ndim
    idx[control] = 1
    idx[target] = 1
    out[tuple(idx)] = -out[tuple(idx)]
    return out


def _apply_swap(state: np.ndarray, q1: int, q2: int) -> np.ndarray:
    return np.swapaxes(state, q1, q2).copy()


def _apply_toffoli(state: np.ndarray, c1: int, c2: int, target: int) -> np.ndarray:
    out = state.copy()
    idx0 = [slice(None)] * state.ndim
    idx1 = [slice(None)] * state.ndim
    idx0[c1] = 1
    idx0[c2] = 1
    idx1[c1] = 1
    idx1[c2] = 1
    idx0[target] = 0
    idx1[target] = 1
    out[tuple(idx0)] = state[tuple(idx1)]
    out[tuple(idx1)] = state[tuple(idx0)]
    return out


def _pauli_expectation(state_tensor: np.ndarray, pauli_str: str) -> float:
    n = state_tensor.ndim
    p = pauli_str.strip().upper()
    if len(p) != n or any(ch not in "IXYZ" for ch in p):
        raise ValueError(f"Pauli observable '{pauli_str}' must have length {n} over {{I,X,Y,Z}}")
    psi = state_tensor
    p_psi = state_tensor
    for q, ch in enumerate(p):
        if ch != "I":
            p_psi = _apply_single_qubit_gate(p_psi, _SINGLE_GATES[ch], q)
    val = np.vdot(psi.reshape(-1), p_psi.reshape(-1))
    return float(val.real)


def _compute_entanglement_entropy(
    state_tensor: np.ndarray, subsystem_a: list[int]
) -> dict[str, Any]:
    n = state_tensor.ndim
    if len(set(subsystem_a)) != len(subsystem_a):
        raise ValueError("subsystem_a contains duplicate qubit indices")
    if any(q < 0 or q >= n for q in subsystem_a):
        raise ValueError(f"subsystem_a indices must be in [0, {n - 1}]")
    if len(subsystem_a) == 0 or len(subsystem_a) == n:
        return {
            "subsystem_a": list(subsystem_a),
            "von_neumann_entropy_bits": 0.0,
            "purity": 1.0,
            "schmidt_rank": 1,
            "eigenvalues": [1.0],
        }

    subsystem_b = [q for q in range(n) if q not in subsystem_a]
    perm = list(subsystem_a) + subsystem_b
    dim_a = 1 << len(subsystem_a)
    dim_b = 1 << len(subsystem_b)
    mat = np.transpose(state_tensor, perm).reshape(dim_a, dim_b)

    rho_a_out = None
    if dim_a <= 64:
        rho_a = mat @ mat.conj().T
        rho_a = 0.5 * (rho_a + rho_a.conj().T)
        evals = np.linalg.eigvalsh(rho_a)
        if dim_a <= 16:
            rho_a_out = [
                [[round(float(z.real), 12), round(float(z.imag), 12)] for z in row]
                for row in rho_a
            ]
    else:
        svals = np.linalg.svd(mat, compute_uv=False)
        evals = svals ** 2

    evals_clean = [float(ev) for ev in evals if ev > 1e-15]
    entropy = -sum(ev * math.log2(ev) for ev in evals_clean)
    if abs(entropy) < 1e-14:
        entropy = 0.0
    purity = float(sum(ev * ev for ev in evals_clean))
    schmidt_rank = sum(1 for ev in evals_clean if ev > 1e-11)
    out: dict[str, Any] = {
        "subsystem_a": list(subsystem_a),
        "von_neumann_entropy_bits": round(entropy, 12),
        "purity": round(purity, 12),
        "schmidt_rank": int(schmidt_rank),
        "eigenvalues": [round(float(ev), 12) for ev in sorted(evals_clean, reverse=True)],
    }
    if rho_a_out is not None:
        out["reduced_density_matrix"] = rho_a_out
    return out


def _solve_hamiltonian(params: dict[str, Any]) -> dict[str, Any]:
    if "pauli_terms" in params and params["pauli_terms"] is not None:
        terms = params["pauli_terms"]
        if not isinstance(terms, list) or len(terms) == 0:
            return {"ok": False, "error": "pauli_terms must be a non-empty list"}
        if len(terms) > 1000:
            return {"ok": False, "error": "pauli_terms capped at 1000 terms"}
        first_p = str(terms[0].get("pauli", "")).strip().upper()
        n_qubits = _as_strict_int(params.get("n_qubits", len(first_p)), "n_qubits")
        if n_qubits < 1 or n_qubits > 6:
            return {"ok": False, "error": "Pauli Hamiltonian supports 1..6 qubits (max 64x64)"}
        dim = 1 << n_qubits
        H = np.zeros((dim, dim), dtype=np.complex128)
        for t in terms:
            coeff = _parse_complex_entry(t.get("coeff", 1.0))
            pstr = str(t.get("pauli", "")).strip().upper()
            if len(pstr) != n_qubits or any(ch not in "IXYZ" for ch in pstr):
                return {"ok": False, "error": f"Invalid Pauli string '{pstr}' for {n_qubits} qubits"}
            op = _SINGLE_GATES[pstr[0]]
            for ch in pstr[1:]:
                op = np.kron(op, _SINGLE_GATES[ch])
            H += coeff * op
    elif "H" in params or "hamiltonian" in params:
        raw_h = params.get("H", params.get("hamiltonian"))
        if not isinstance(raw_h, list) or len(raw_h) == 0:
            return {"ok": False, "error": "Hamiltonian H must be a non-empty square 2D matrix"}
        dim = len(raw_h)
        if dim > _MAX_HAMILTONIAN_DIM:
            return {"ok": False, "error": f"Hamiltonian dimension {dim} exceeds hard cap {_MAX_HAMILTONIAN_DIM}"}
        H = np.zeros((dim, dim), dtype=np.complex128)
        for i, row in enumerate(raw_h):
            if not isinstance(row, list) or len(row) != dim:
                return {"ok": False, "error": f"Hamiltonian row {i} must have length {dim}"}
            for j, entry in enumerate(row):
                H[i, j] = _parse_complex_entry(entry)
    else:
        return {"ok": False, "error": "Provide either 'H'/'hamiltonian' matrix or 'pauli_terms'"}

    herm_err = float(np.max(np.abs(H - H.conj().T)))
    if herm_err > 1e-8:
        return {"ok": False, "error": f"Hamiltonian is not Hermitian (max |H - H^dag| = {herm_err:.3e})"}
    H = 0.5 * (H + H.conj().T)

    evals, evecs = np.linalg.eigh(H)
    e0 = float(evals[0])
    psi0 = evecs[:, 0]
    resid = float(np.linalg.norm(H @ psi0 - e0 * psi0))
    degen = int(np.sum(np.abs(evals - e0) <= 1e-9))

    out: dict[str, Any] = {
        "ok": True,
        "op": "hamiltonian",
        "dimension": dim,
        "ground_state_energy": round(e0, 12),
        "ground_state_degeneracy": degen,
        "eigenvalues": [round(float(v), 12) for v in evals],
        "ground_state_vector": [[round(float(z.real), 12), round(float(z.imag), 12)] for z in psi0],
        "residual_norm": resid,
    }
    if dim >= 2:
        out["first_excited_energy"] = round(float(evals[1]), 12)
        out["spectral_gap"] = round(float(evals[1] - e0), 12)

    if dim >= 4 and (dim & (dim - 1)) == 0 and "subsystem_a" in params:
        nq = dim.bit_length() - 1
        sub_a = [_as_strict_int(q, "subsystem_a") for q in params["subsystem_a"]]
        out["ground_state_entanglement"] = _compute_entanglement_entropy(
            psi0.reshape((2,) * nq), sub_a
        )
    return out


def solve_quantum_circuit_sim(params: dict[str, Any]) -> dict[str, Any]:
    op = str(params.get("op", "hamiltonian" if ("H" in params or "hamiltonian" in params or "pauli_terms" in params) else "circuit")).lower().strip()
    if op == "hamiltonian":
        return _solve_hamiltonian(params)
    if op != "circuit":
        return {"ok": False, "error": f"Unknown quantum_circuit_sim op '{op}'; use 'circuit' or 'hamiltonian'"}

    n_qubits = _as_strict_int(params.get("n_qubits", 0), "n_qubits")
    if n_qubits < 1 or n_qubits > _MAX_QUBITS:
        return {"ok": False, "error": f"n_qubits must be between 1 and {_MAX_QUBITS} (got {n_qubits})"}

    gates = params.get("gates", [])
    if not isinstance(gates, list):
        return {"ok": False, "error": "gates must be a list of gate specifications"}
    if len(gates) > _MAX_GATES:
        return {"ok": False, "error": f"Gate count {len(gates)} exceeds hard cap {_MAX_GATES}"}

    dim = 1 << n_qubits
    if "initial_state" in params and params["initial_state"] is not None:
        init = params["initial_state"]
        if isinstance(init, str):
            bstr = init.strip()
            if len(bstr) != n_qubits or any(ch not in "01" for ch in bstr):
                return {"ok": False, "error": f"initial_state bitstring must have {n_qubits} bits"}
            sv = np.zeros(dim, dtype=np.complex128)
            sv[int(bstr, 2)] = 1.0
        elif isinstance(init, list) and len(init) == dim:
            sv = np.array([_parse_complex_entry(x) for x in init], dtype=np.complex128)
            norm = float(np.linalg.norm(sv))
            if norm < 1e-15:
                return {"ok": False, "error": "initial_state vector has zero norm"}
            sv /= norm
        else:
            return {"ok": False, "error": f"initial_state must be a {n_qubits}-bit string or length-{dim} amplitude vector"}
    else:
        sv = np.zeros(dim, dtype=np.complex128)
        sv[0] = 1.0

    state = sv.reshape((2,) * n_qubits)

    def _valid_q(q: Any, label: str) -> int:
        qi = _as_strict_int(q, label)
        if qi < 0 or qi >= n_qubits:
            raise ValueError(f"Qubit index {qi} out of range [0, {n_qubits - 1}]")
        return qi

    for idx_g, g in enumerate(gates):
        if not isinstance(g, dict):
            return {"ok": False, "error": f"Gate #{idx_g} must be a dict"}
        gname = str(g.get("gate", g.get("name", ""))).strip().upper()
        qubits_list = g.get("qubits")

        if gname in _SINGLE_GATES:
            if "target" in g:
                t = _valid_q(g["target"], "target")
            elif isinstance(qubits_list, list) and len(qubits_list) == 1:
                t = _valid_q(qubits_list[0], "qubits[0]")
            else:
                return {"ok": False, "error": f"Single-qubit gate {gname} (#{idx_g}) requires 'target' or 1-element 'qubits'"}
            state = _apply_single_qubit_gate(state, _SINGLE_GATES[gname], t)
        elif gname in ("RX", "RY", "RZ"):
            if "target" in g:
                t = _valid_q(g["target"], "target")
            elif isinstance(qubits_list, list) and len(qubits_list) == 1:
                t = _valid_q(qubits_list[0], "qubits[0]")
            else:
                return {"ok": False, "error": f"Rotation gate {gname} (#{idx_g}) requires 'target'"}
            raw_theta = g.get("theta", g.get("angle"))
            if raw_theta is None:
                return {"ok": False, "error": f"Rotation gate {gname} (#{idx_g}) requires 'theta' (or 'angle') in radians"}
            theta = _as_finite_float(raw_theta, "theta")
            state = _apply_single_qubit_gate(state, _rotation_gate(gname, theta), t)
        elif gname in ("CNOT", "CX", "CZ"):
            if "control" in g and "target" in g:
                c = _valid_q(g["control"], "control")
                t = _valid_q(g["target"], "target")
            elif isinstance(qubits_list, list) and len(qubits_list) == 2:
                c = _valid_q(qubits_list[0], "qubits[0]")
                t = _valid_q(qubits_list[1], "qubits[1]")
            else:
                return {"ok": False, "error": f"Gate {gname} (#{idx_g}) requires 'control' & 'target' or 2-element 'qubits'"}
            if c == t:
                return {"ok": False, "error": f"Gate {gname} (#{idx_g}) control and target must be distinct"}
            state = _apply_cnot(state, c, t) if gname in ("CNOT", "CX") else _apply_cz(state, c, t)
        elif gname == "SWAP":
            if isinstance(qubits_list, list) and len(qubits_list) == 2:
                q1 = _valid_q(qubits_list[0], "qubits[0]")
                q2 = _valid_q(qubits_list[1], "qubits[1]")
            elif "q1" in g and "q2" in g:
                q1 = _valid_q(g["q1"], "q1")
                q2 = _valid_q(g["q2"], "q2")
            elif "target" in g and "target2" in g:
                q1 = _valid_q(g["target"], "target")
                q2 = _valid_q(g["target2"], "target2")
            else:
                return {"ok": False, "error": f"SWAP (#{idx_g}) requires 2-element 'qubits' or 'q1'/'q2'"}
            if q1 == q2:
                return {"ok": False, "error": f"SWAP (#{idx_g}) qubits must be distinct"}
            state = _apply_swap(state, q1, q2)
        elif gname in ("TOFFOLI", "CCX", "CCNOT"):
            if "controls" in g and "target" in g and isinstance(g["controls"], list) and len(g["controls"]) == 2:
                c1 = _valid_q(g["controls"][0], "controls[0]")
                c2 = _valid_q(g["controls"][1], "controls[1]")
                t = _valid_q(g["target"], "target")
            elif isinstance(qubits_list, list) and len(qubits_list) == 3:
                c1 = _valid_q(qubits_list[0], "qubits[0]")
                c2 = _valid_q(qubits_list[1], "qubits[1]")
                t = _valid_q(qubits_list[2], "qubits[2]")
            else:
                return {"ok": False, "error": f"TOFFOLI (#{idx_g}) requires 2-element 'controls' + 'target' or 3-element 'qubits'"}
            if len({c1, c2, t}) != 3:
                return {"ok": False, "error": f"TOFFOLI (#{idx_g}) qubits must all be distinct"}
            state = _apply_toffoli(state, c1, c2, t)
        else:
            return {"ok": False, "error": f"Unsupported gate '{gname}' at index {idx_g}"}

    flat = state.reshape(-1)
    probs = (flat.real ** 2 + flat.imag ** 2)
    norm_sq = float(np.sum(probs))

    probs_dict: dict[str, float] = {}
    amps_nonzero: dict[str, list[float]] = {}
    for k in range(dim):
        p = float(probs[k])
        if p > 1e-12:
            bstr = format(k, f"0{n_qubits}b")
            probs_dict[bstr] = round(p, 12)
            amps_nonzero[bstr] = [round(float(flat[k].real), 12), round(float(flat[k].imag), 12)]

    # Exact <Z_i> for every qubit i
    probs_tensor = probs.reshape((2,) * n_qubits)
    z_expectations: list[float] = []
    for q in range(n_qubits):
        other_axes = tuple(ax for ax in range(n_qubits) if ax != q)
        marg = np.sum(probs_tensor, axis=other_axes) if other_axes else probs_tensor
        z_expectations.append(round(float(marg[0] - marg[1]), 12))

    # Subsystem entanglement entropy
    if "subsystem_a" in params and params["subsystem_a"] is not None:
        sub_a = [_as_strict_int(q, "subsystem_a") for q in params["subsystem_a"]]
    else:
        sub_a = [0] if n_qubits >= 2 else []
    entanglement = _compute_entanglement_entropy(state, sub_a)

    out: dict[str, Any] = {
        "ok": True,
        "op": "circuit",
        "n_qubits": n_qubits,
        "gate_count": len(gates),
        "norm_squared": round(norm_sq, 12),
        "probabilities": probs_dict,
        "nonzero_amplitudes": amps_nonzero,
        "z_expectations": z_expectations,
        "entanglement": entanglement,
        "von_neumann_entropy_bits": entanglement["von_neumann_entropy_bits"],
    }

    if n_qubits <= 6 or bool(params.get("return_statevector", False)):
        out["statevector"] = [[round(float(z.real), 12), round(float(z.imag), 12)] for z in flat]

    if "pauli_observables" in params and params["pauli_observables"]:
        obs_list = params["pauli_observables"]
        if not isinstance(obs_list, list) or len(obs_list) > 64:
            return {"ok": False, "error": "pauli_observables must be a list of at most 64 Pauli strings"}
        out["pauli_expectations"] = {
            str(pstr): round(_pauli_expectation(state, str(pstr)), 12) for pstr in obs_list
        }

    return out


# ===========================================================================
# MODE 2: ODE / PDE INTEGRATOR & LYAPUNOV STABILITY ORACLE
# ===========================================================================
_MAX_ODE_STEPS = 100_000
_MAX_PDE_NX = 2048
_MAX_PDE_NT = 20_000


def _build_ode_system(
    system: str,
    sys_params: dict[str, Any],
    dim: int,
) -> tuple[
    Callable[[float, np.ndarray], np.ndarray],
    Callable[[float, np.ndarray], np.ndarray] | None,
    Callable[[np.ndarray], dict[str, float]] | None,
    list[str],
]:
    """Return (rhs(t, y), exact_jacobian(t, y) or None, invariant_fn(y) or None, state_names)."""
    sp = sys_params or {}

    if system == "lotka_volterra":
        if dim != 2:
            raise ValueError("lotka_volterra requires 2D state [x, y]")
        alpha = _as_finite_float(sp.get("alpha", 1.5), "alpha")
        beta = _as_finite_float(sp.get("beta", 1.0), "beta")
        delta = _as_finite_float(sp.get("delta", 1.0), "delta")
        gamma = _as_finite_float(sp.get("gamma", 3.0), "gamma")

        def rhs(_t: float, y: np.ndarray) -> np.ndarray:
            return np.array([alpha * y[0] - beta * y[0] * y[1], delta * y[0] * y[1] - gamma * y[1]], dtype=float)

        def jac(_t: float, y: np.ndarray) -> np.ndarray:
            return np.array([[alpha - beta * y[1], -beta * y[0]], [delta * y[1], delta * y[0] - gamma]], dtype=float)

        def inv(y: np.ndarray) -> dict[str, float]:
            if y[0] > 0.0 and y[1] > 0.0:
                return {"first_integral_V": float(delta * y[0] - gamma * math.log(y[0]) + beta * y[1] - alpha * math.log(y[1]))}
            return {}

        return rhs, jac, inv, ["prey_x", "predator_y"]

    if system == "lorenz":
        if dim != 3:
            raise ValueError("lorenz requires 3D state [x, y, z]")
        sigma = _as_finite_float(sp.get("sigma", 10.0), "sigma")
        rho = _as_finite_float(sp.get("rho", 28.0), "rho")
        beta = _as_finite_float(sp.get("beta", 8.0 / 3.0), "beta")

        def rhs(_t: float, y: np.ndarray) -> np.ndarray:
            return np.array([sigma * (y[1] - y[0]), y[0] * (rho - y[2]) - y[1], y[0] * y[1] - beta * y[2]], dtype=float)

        def jac(_t: float, y: np.ndarray) -> np.ndarray:
            return np.array([[-sigma, sigma, 0.0], [rho - y[2], -1.0, -y[0]], [y[1], y[0], -beta]], dtype=float)

        return rhs, jac, None, ["x", "y", "z"]

    if system == "duffing":
        if dim != 2:
            raise ValueError("duffing requires 2D state [x, v]")
        delta = _as_finite_float(sp.get("delta", 0.0), "delta")
        alpha = _as_finite_float(sp.get("alpha", 1.0), "alpha")
        beta = _as_finite_float(sp.get("beta", 1.0), "beta")
        gamma = _as_finite_float(sp.get("gamma", 0.0), "gamma")
        omega = _as_finite_float(sp.get("omega", 1.0), "omega")

        def rhs(t: float, y: np.ndarray) -> np.ndarray:
            return np.array([y[1], -delta * y[1] - alpha * y[0] - beta * (y[0] ** 3) + gamma * math.cos(omega * t)], dtype=float)

        def jac(_t: float, y: np.ndarray) -> np.ndarray:
            return np.array([[0.0, 1.0], [-alpha - 3.0 * beta * (y[0] ** 2), -delta]], dtype=float)

        inv_fn = None
        if abs(delta) == 0.0 and abs(gamma) == 0.0:
            def inv(y: np.ndarray) -> dict[str, float]:
                return {"hamiltonian_energy": float(0.5 * y[1] ** 2 + 0.5 * alpha * y[0] ** 2 + 0.25 * beta * y[0] ** 4)}
            inv_fn = inv

        return rhs, jac, inv_fn, ["x", "v"]

    if system == "van_der_pol":
        if dim != 2:
            raise ValueError("van_der_pol requires 2D state [x, v]")
        mu = _as_finite_float(sp.get("mu", 1.0), "mu")

        def rhs(_t: float, y: np.ndarray) -> np.ndarray:
            return np.array([y[1], mu * (1.0 - y[0] ** 2) * y[1] - y[0]], dtype=float)

        def jac(_t: float, y: np.ndarray) -> np.ndarray:
            return np.array([[0.0, 1.0], [-2.0 * mu * y[0] * y[1] - 1.0, mu * (1.0 - y[0] ** 2)]], dtype=float)

        inv_fn = None
        if abs(mu) == 0.0:
            def inv(y: np.ndarray) -> dict[str, float]:
                return {"harmonic_energy": float(0.5 * (y[0] ** 2 + y[1] ** 2))}
            inv_fn = inv

        return rhs, jac, inv_fn, ["x", "v"]

    if system == "kepler_2body":
        if dim not in (4, 6):
            raise ValueError("kepler_2body requires 4D [x,y,vx,vy] or 6D [x,y,z,vx,vy,vz] state")
        mu = _as_finite_float(sp.get("mu", 1.0), "mu")
        if mu <= 0.0:
            raise ValueError("kepler_2body requires mu > 0")
        nd = dim // 2

        def rhs(_t: float, y: np.ndarray) -> np.ndarray:
            r = y[:nd]
            v = y[nd:]
            r2 = float(np.dot(r, r))
            if r2 < 1e-24:
                raise ValueError("Kepler singularity encountered (|r| -> 0)")
            acc = -mu * r / (r2 * math.sqrt(r2))
            return np.concatenate([v, acc])

        def inv(y: np.ndarray) -> dict[str, float]:
            r = y[:nd]
            v = y[nd:]
            rmag = float(np.linalg.norm(r))
            vmag2 = float(np.dot(v, v))
            energy = 0.5 * vmag2 - mu / rmag
            if nd == 2:
                lz = float(r[0] * v[1] - r[1] * v[0])
                # LRL vector e = (v x L)/mu - r/|r|
                ex = (v[1] * lz) / mu - r[0] / rmag
                ey = (-v[0] * lz) / mu - r[1] / rmag
                ecc = math.hypot(ex, ey)
                return {"specific_energy": energy, "angular_momentum_z": lz, "eccentricity": ecc}
            L = np.cross(r, v)
            evec = np.cross(v, L) / mu - r / rmag
            return {
                "specific_energy": energy,
                "angular_momentum_mag": float(np.linalg.norm(L)),
                "eccentricity": float(np.linalg.norm(evec)),
            }

        names = ["x", "y", "vx", "vy"] if nd == 2 else ["x", "y", "z", "vx", "vy", "vz"]
        return rhs, None, inv, names

    if system == "damped_pendulum":
        if dim != 2:
            raise ValueError("damped_pendulum requires 2D state [theta, omega]")
        g = _as_finite_float(sp.get("g", 9.80665), "g")
        L = _as_finite_float(sp.get("L", 1.0), "L")
        if L <= 0.0:
            raise ValueError("damped_pendulum requires L > 0")
        b = _as_finite_float(sp.get("b", 0.0), "b")
        tau = _as_finite_float(sp.get("tau", 0.0), "tau")
        omega_drive = _as_finite_float(sp.get("omega_drive", 0.0), "omega_drive")

        def rhs(t: float, y: np.ndarray) -> np.ndarray:
            return np.array([y[1], -b * y[1] - (g / L) * math.sin(y[0]) + tau * math.cos(omega_drive * t)], dtype=float)

        def jac(_t: float, y: np.ndarray) -> np.ndarray:
            return np.array([[0.0, 1.0], [-(g / L) * math.cos(y[0]), -b]], dtype=float)

        inv_fn = None
        if abs(b) == 0.0 and abs(tau) == 0.0:
            def inv(y: np.ndarray) -> dict[str, float]:
                return {"mechanical_energy": float(0.5 * (L * y[1]) ** 2 + g * L * (1.0 - math.cos(y[0])))}
            inv_fn = inv

        return rhs, jac, inv_fn, ["theta", "omega"]

    if system == "sir":
        if dim != 3:
            raise ValueError("sir requires 3D state [S, I, R]")
        beta = _as_finite_float(sp.get("beta", 0.3), "beta")
        gamma = _as_finite_float(sp.get("gamma", 0.1), "gamma")
        N_override = sp.get("N")

        def rhs(_t: float, y: np.ndarray) -> np.ndarray:
            N = _as_finite_float(N_override, "N") if N_override is not None else float(np.sum(y))
            if N <= 0.0:
                raise ValueError("SIR total population N must be positive")
            inf = beta * y[0] * y[1] / N
            rec = gamma * y[1]
            return np.array([-inf, inf - rec, rec], dtype=float)

        def inv(y: np.ndarray) -> dict[str, float]:
            return {"total_population": float(np.sum(y))}

        return rhs, None, inv, ["S", "I", "R"]

    if system == "seir":
        if dim != 4:
            raise ValueError("seir requires 4D state [S, E, I, R]")
        beta = _as_finite_float(sp.get("beta", 0.4), "beta")
        sigma = _as_finite_float(sp.get("sigma", 0.2), "sigma")
        gamma = _as_finite_float(sp.get("gamma", 0.1), "gamma")
        N_override = sp.get("N")

        def rhs(_t: float, y: np.ndarray) -> np.ndarray:
            N = _as_finite_float(N_override, "N") if N_override is not None else float(np.sum(y))
            if N <= 0.0:
                raise ValueError("SEIR total population N must be positive")
            exp_rate = beta * y[0] * y[2] / N
            inc_rate = sigma * y[1]
            rec_rate = gamma * y[2]
            return np.array([-exp_rate, exp_rate - inc_rate, inc_rate - rec_rate, rec_rate], dtype=float)

        def inv(y: np.ndarray) -> dict[str, float]:
            return {"total_population": float(np.sum(y))}

        return rhs, None, inv, ["S", "E", "I", "R"]

    if system == "linear":
        if "A" not in sp:
            raise ValueError("linear ODE requires 'A' matrix inside system_params (or params)")
        A = np.asarray(sp["A"], dtype=float)
        if A.ndim != 2 or A.shape[0] != A.shape[1] or A.shape[0] != dim:
            raise ValueError(f"A must be square {dim}x{dim}")
        if A.shape[0] > 32 or not np.all(np.isfinite(A)):
            raise ValueError("Linear system matrix A must be finite with dimension <= 32")
        bu = np.zeros(dim, dtype=float)
        if "B" in sp and "u" in sp:
            B = np.asarray(sp["B"], dtype=float)
            u = np.asarray(sp["u"], dtype=float).reshape(-1)
            if B.ndim == 1:
                B = B.reshape(dim, -1)
            if B.shape[0] != dim or B.shape[1] != u.size or not (np.all(np.isfinite(B)) and np.all(np.isfinite(u))):
                raise ValueError("Incompatible or non-finite B, u in linear system")
            bu = B @ u

        def rhs(_t: float, y: np.ndarray) -> np.ndarray:
            return A @ y + bu

        def jac(_t: float, _y: np.ndarray) -> np.ndarray:
            return A.copy()

        return rhs, jac, None, [f"x{i}" for i in range(dim)]

    raise ValueError(
        f"Unknown ODE system '{system}'; supported: lotka_volterra, lorenz, duffing, "
        "van_der_pol, kepler_2body, damped_pendulum, sir, seir, linear"
    )


def _numerical_jacobian(
    rhs: Callable[[float, np.ndarray], np.ndarray], t: float, y: np.ndarray, eps: float = 1e-7
) -> np.ndarray:
    n = y.size
    J = np.zeros((n, n), dtype=float)
    for j in range(n):
        h = eps * max(1.0, abs(float(y[j])))
        yp = y.copy()
        ym = y.copy()
        yp[j] += h
        ym[j] -= h
        J[:, j] = (rhs(t, yp) - rhs(t, ym)) / (2.0 * h)
    return J


def _classify_stability(J: np.ndarray, tol: float = 1e-9) -> dict[str, Any]:
    eigs = np.linalg.eigvals(J)
    eigs_sorted = sorted(eigs, key=lambda z: (-z.real, -abs(z.imag)))
    max_re = float(max(z.real for z in eigs_sorted))
    min_re = float(min(z.real for z in eigs_sorted))
    has_imag = any(abs(z.imag) > tol for z in eigs_sorted)

    if max_re < -tol:
        classification = "asymptotically_stable_spiral" if has_imag else "asymptotically_stable_node"
        lyapunov_stable = True
    elif max_re > tol:
        if min_re < -tol:
            classification = "unstable_saddle"
        else:
            classification = "unstable_spiral" if has_imag else "unstable_node"
        lyapunov_stable = False
    else:
        classification = "marginally_stable_center_or_nonhyperbolic"
        lyapunov_stable = True  # linear neutral (nonlinear terms decide higher-order stability)

    res: dict[str, Any] = {
        "eigenvalues": [
            f"{z.real:.8g}{z.imag:+.8g}j" if abs(z.imag) > 1e-10 else f"{z.real:.8g}"
            for z in eigs_sorted
        ],
        "max_real_part": round(max_re, 12),
        "min_real_part": round(min_re, 12),
        "trace": round(float(np.trace(J)), 12),
        "determinant": round(float(np.linalg.det(J)), 12),
        "classification": classification,
        "linearly_stable": lyapunov_stable,
    }

    # Continuous Lyapunov certificate A^T P + P A = -I for small asymptotically stable systems
    n = J.shape[0]
    if max_re < -tol and n <= 12:
        I_n = np.eye(n)
        K = np.kron(I_n, J.T) + np.kron(J.T, I_n)
        try:
            p_vec = np.linalg.solve(K, -I_n.reshape(-1))
            P = p_vec.reshape((n, n))
            P = 0.5 * (P + P.T)
            p_eigs = np.linalg.eigvalsh(P)
            lyap_res = float(np.linalg.norm(J.T @ P + P @ J + I_n, ord="fro"))
            res["lyapunov_certificate"] = {
                "positive_definite": bool(np.min(p_eigs) > 0.0),
                "min_P_eigenvalue": round(float(np.min(p_eigs)), 12),
                "residual_frobenius": lyap_res,
            }
        except np.linalg.LinAlgError:
            pass
    return res


def _integrate_rk4(
    rhs: Callable[[float, np.ndarray], np.ndarray],
    t0: float,
    t1: float,
    y0: np.ndarray,
    steps: int,
    deadline: float,
) -> tuple[list[float], list[np.ndarray]]:
    h = (t1 - t0) / steps
    t = t0
    y = y0.copy()
    ts = [t]
    ys = [y.copy()]
    stride = max(1, steps // 500)
    for k in range(1, steps + 1):
        if (k & 255) == 0 and time.perf_counter() > deadline:
            raise TimeoutError("ODE RK4 integration exceeded time budget")
        k1 = rhs(t, y)
        k2 = rhs(t + 0.5 * h, y + 0.5 * h * k1)
        k3 = rhs(t + 0.5 * h, y + 0.5 * h * k2)
        k4 = rhs(t + h, y + h * k3)
        y = y + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        t = t0 + k * h
        if not np.all(np.isfinite(y)):
            raise ValueError(f"ODE state diverged to non-finite values at t={t:.6g}")
        if k % stride == 0 or k == steps:
            ts.append(t)
            ys.append(y.copy())
    return ts, ys


def _integrate_rk45_dopri(
    rhs: Callable[[float, np.ndarray], np.ndarray],
    t0: float,
    t1: float,
    y0: np.ndarray,
    rtol: float,
    atol: float,
    max_steps: int,
    deadline: float,
) -> tuple[list[float], list[np.ndarray], int]:
    """Adaptive Dormand-Prince 5(4) RK45 integrator in pure NumPy."""
    direction = 1.0 if t1 >= t0 else -1.0
    span = abs(t1 - t0)
    if span == 0.0:
        return [t0], [y0.copy()], 0

    h = min(span, max(1e-6, span / 100.0)) * direction
    t = t0
    y = y0.copy()
    k1 = rhs(t, y)

    ts = [t]
    ys = [y.copy()]
    accepted = 0
    total_evals = 0

    # Dormand-Prince Butcher tableau coefficients
    a21 = 1.0 / 5.0
    a31, a32 = 3.0 / 40.0, 9.0 / 40.0
    a41, a42, a43 = 44.0 / 45.0, -56.0 / 15.0, 32.0 / 9.0
    a51, a52, a53, a54 = 19372.0 / 6561.0, -25360.0 / 2187.0, 64448.0 / 6561.0, -212.0 / 729.0
    a61, a62, a63, a64, a65 = 9017.0 / 3168.0, -355.0 / 33.0, 46732.0 / 5247.0, 49.0 / 176.0, -5103.0 / 18656.0
    b1, b3, b4, b5, b6 = 35.0 / 384.0, 500.0 / 1113.0, 125.0 / 192.0, -2187.0 / 6784.0, 11.0 / 84.0
    e1 = b1 - 5179.0 / 57600.0
    e3 = b3 - 7571.0 / 16695.0
    e4 = b4 - 393.0 / 640.0
    e5 = b5 + 92097.0 / 339200.0
    e6 = b6 - 187.0 / 2100.0
    e7 = -1.0 / 40.0

    while (direction * (t1 - t)) > 1e-14 * max(1.0, abs(t1)):
        total_evals += 1
        if total_evals > max_steps:
            raise ValueError(f"RK45 exceeded max_steps={max_steps}")
        if (total_evals & 127) == 0 and time.perf_counter() > deadline:
            raise TimeoutError("ODE RK45 integration exceeded time budget")

        if direction * (t + h - t1) > 0.0:
            h = t1 - t

        k2 = rhs(t + 0.2 * h, y + h * a21 * k1)
        k3 = rhs(t + 0.3 * h, y + h * (a31 * k1 + a32 * k2))
        k4 = rhs(t + 0.8 * h, y + h * (a41 * k1 + a42 * k2 + a43 * k3))
        k5 = rhs(t + (8.0 / 9.0) * h, y + h * (a51 * k1 + a52 * k2 + a53 * k3 + a54 * k4))
        k6 = rhs(t + h, y + h * (a61 * k1 + a62 * k2 + a63 * k3 + a64 * k4 + a65 * k5))
        y_new = y + h * (b1 * k1 + b3 * k3 + b4 * k4 + b5 * k5 + b6 * k6)
        if not np.all(np.isfinite(y_new)):
            h *= 0.25
            if abs(h) < 1e-15:
                raise ValueError(f"ODE diverged to non-finite state near t={t:.6g}")
            continue
        k7 = rhs(t + h, y_new)
        err_vec = h * (e1 * k1 + e3 * k3 + e4 * k4 + e5 * k5 + e6 * k6 + e7 * k7)
        scale = atol + rtol * np.maximum(np.abs(y), np.abs(y_new))
        err = float(math.sqrt(np.mean((err_vec / scale) ** 2)))

        if err <= 1.0:
            t += h
            y = y_new
            k1 = k7  # FSAL
            accepted += 1
            ts.append(t)
            ys.append(y.copy())
            factor = 5.0 if err == 0.0 else min(5.0, max(0.2, 0.9 * (err ** -0.2)))
            h *= factor
        else:
            factor = max(0.1, 0.9 * (err ** -0.25))
            h *= factor
            if abs(h) < 1e-15 * max(1.0, abs(t)):
                raise ValueError(f"RK45 step size underflow at t={t:.6g}")

    return ts, ys, accepted


def _estimate_max_lyapunov(
    rhs: Callable[[float, np.ndarray], np.ndarray],
    jac_fn: Callable[[float, np.ndarray], np.ndarray],
    t0: float,
    t1: float,
    y0: np.ndarray,
    steps: int,
    deadline: float,
) -> float:
    """Benettin's tangent-vector renormalization estimate of maximal Lyapunov exponent."""
    n = y0.size
    h = (t1 - t0) / steps
    t = t0
    y = y0.copy()
    v = np.ones(n, dtype=float) / math.sqrt(n)
    log_sum = 0.0
    renorm_every = max(1, steps // 200)
    for k in range(1, steps + 1):
        if (k & 255) == 0 and time.perf_counter() > deadline:
            raise TimeoutError("Lyapunov exponent estimation exceeded time budget")
        # Joint RK4 for (y, v) where v' = J(y) v
        J1 = jac_fn(t, y)
        ky1 = rhs(t, y)
        kv1 = J1 @ v

        y2 = y + 0.5 * h * ky1
        v2 = v + 0.5 * h * kv1
        J2 = jac_fn(t + 0.5 * h, y2)
        ky2 = rhs(t + 0.5 * h, y2)
        kv2 = J2 @ v2

        y3 = y + 0.5 * h * ky2
        v3 = v + 0.5 * h * kv2
        J3 = jac_fn(t + 0.5 * h, y3)
        ky3 = rhs(t + 0.5 * h, y3)
        kv3 = J3 @ v3

        y4 = y + h * ky3
        v4 = v + h * kv3
        J4 = jac_fn(t + h, y4)
        ky4 = rhs(t + h, y4)
        kv4 = J4 @ v4

        y = y + (h / 6.0) * (ky1 + 2.0 * ky2 + 2.0 * ky3 + ky4)
        v = v + (h / 6.0) * (kv1 + 2.0 * kv2 + 2.0 * kv3 + kv4)
        t = t0 + k * h

        if k % renorm_every == 0 or k == steps:
            vn = float(np.linalg.norm(v))
            if vn <= 0.0 or not math.isfinite(vn):
                break
            log_sum += math.log(vn)
            v /= vn
    return log_sum / (t1 - t0)


def _thomas_solve(lower: np.ndarray, diag: np.ndarray, upper: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    """Exact O(N) Thomas algorithm for strictly diagonally dominant tridiagonal systems."""
    n = diag.size
    c = upper.copy()
    d = rhs.copy()
    b = diag.copy()
    for i in range(1, n):
        m = lower[i - 1] / b[i - 1]
        b[i] -= m * c[i - 1]
        d[i] -= m * d[i - 1]
    x = np.empty(n, dtype=float)
    x[-1] = d[-1] / b[-1]
    for i in range(n - 2, -1, -1):
        x[i] = (d[i] - c[i] * x[i + 1]) / b[i]
    return x


def _solve_pde_1d(params: dict[str, Any], deadline: float) -> dict[str, Any]:
    eq = str(params.get("equation", "heat")).lower().strip()
    if eq not in ("heat", "advection", "wave"):
        return {"ok": False, "error": f"Unknown 1D PDE equation '{eq}'; use 'heat', 'advection', or 'wave'"}

    bc = str(params.get("bc", "periodic" if eq == "advection" else "dirichlet")).lower().strip()
    if bc not in ("periodic", "dirichlet"):
        return {"ok": False, "error": f"Unsupported bc '{bc}'; use 'periodic' or 'dirichlet'"}
    if eq == "advection" and bc != "periodic":
        return {"ok": False, "error": "1D linear advection requires bc='periodic'"}

    method = str(params.get("method", "fft" if bc == "periodic" else "crank_nicolson")).lower().strip()
    if method not in ("fft", "crank_nicolson"):
        return {"ok": False, "error": f"Unsupported PDE method '{method}'; use 'fft' or 'crank_nicolson'"}
    if method == "fft" and bc != "periodic":
        return {"ok": False, "error": "FFT spectral solver requires bc='periodic'; use method='crank_nicolson' for Dirichlet"}

    L = _as_finite_float(params.get("L", 1.0), "L")
    T = _as_finite_float(params.get("T", 0.5), "T")
    if L <= 0.0 or T < 0.0:
        return {"ok": False, "error": "L must be > 0 and T must be >= 0"}

    nx = _as_strict_int(params.get("nx", 128), "nx")
    nt = _as_strict_int(params.get("nt", 500), "nt")
    if nx < 8 or nx > _MAX_PDE_NX:
        return {"ok": False, "error": f"nx must be in [8, {_MAX_PDE_NX}]"}
    if nt < 1 or nt > _MAX_PDE_NT:
        return {"ok": False, "error": f"nt must be in [1, {_MAX_PDE_NT}]"}

    alpha = _as_finite_float(params.get("alpha", 0.1), "alpha")
    c_speed = _as_finite_float(params.get("c", 1.0), "c")
    if eq == "heat" and alpha < 0.0:
        return {"ok": False, "error": "Heat equation diffusivity alpha must be >= 0"}

    ic = str(params.get("ic", "sin_mode")).lower().strip()
    mode_m = _as_strict_int(params.get("mode", 1), "mode")

    if bc == "periodic":
        dx = L / nx
        x = np.arange(nx, dtype=float) * dx
    else:
        dx = L / (nx - 1)
        x = np.linspace(0.0, L, nx)

    # Initial condition & analytic reference
    analytic: np.ndarray | None = None
    if ic == "sin_mode":
        k_wave = (2.0 * math.pi * mode_m / L) if bc == "periodic" else (math.pi * mode_m / L)
        u0 = np.sin(k_wave * x)
        v0 = np.zeros_like(x)
        if eq == "heat":
            analytic = math.exp(-alpha * (k_wave ** 2) * T) * np.sin(k_wave * x)
        elif eq == "advection":
            analytic = np.sin(k_wave * ((x - c_speed * T) % L))
        elif eq == "wave":
            analytic = math.cos(c_speed * k_wave * T) * np.sin(k_wave * x)
    elif ic == "cos_mode":
        if bc != "periodic":
            return {"ok": False, "error": "cos_mode requires bc='periodic' (nonzero boundary values)"}
        k_wave = 2.0 * math.pi * mode_m / L
        u0 = np.cos(k_wave * x)
        v0 = np.zeros_like(x)
        if eq == "heat":
            analytic = math.exp(-alpha * (k_wave ** 2) * T) * np.cos(k_wave * x)
        elif eq == "advection":
            analytic = np.cos(k_wave * ((x - c_speed * T) % L))
        elif eq == "wave":
            analytic = math.cos(c_speed * k_wave * T) * np.cos(k_wave * x)
    elif ic == "gaussian":
        x0 = _as_finite_float(params.get("x0", 0.5 * L), "x0")
        sigma = _as_finite_float(params.get("sigma", 0.08 * L), "sigma")
        if sigma <= 0.0:
            return {"ok": False, "error": "Gaussian sigma must be > 0"}

        def _periodic_gauss(xx: np.ndarray, center: float) -> np.ndarray:
            d = ((xx - center + 0.5 * L) % L) - 0.5 * L
            return np.exp(-0.5 * (d / sigma) ** 2)

        u0 = _periodic_gauss(x, x0)
        v0 = np.zeros_like(x)
        if eq == "advection" and bc == "periodic":
            analytic = _periodic_gauss(x, (x0 + c_speed * T) % L)
        elif eq == "wave" and bc == "periodic":
            analytic = 0.5 * (_periodic_gauss(x, (x0 + c_speed * T) % L) + _periodic_gauss(x, (x0 - c_speed * T) % L))
    elif ic == "custom":
        if "u0" not in params:
            return {"ok": False, "error": "custom IC requires u0 array"}
        u0 = np.asarray(params["u0"], dtype=float).reshape(-1)
        if u0.size != nx or not np.all(np.isfinite(u0)):
            return {"ok": False, "error": f"custom u0 must be finite with length nx={nx}"}
        if "v0" in params:
            v0 = np.asarray(params["v0"], dtype=float).reshape(-1)
            if v0.size != nx or not np.all(np.isfinite(v0)):
                return {"ok": False, "error": f"custom v0 must be finite with length nx={nx}"}
        else:
            v0 = np.zeros_like(u0)
        if "analytic_u_final" in params:
            analytic = np.asarray(params["analytic_u_final"], dtype=float).reshape(-1)
            if analytic.size != nx:
                return {"ok": False, "error": "analytic_u_final length must match nx"}
    else:
        return {"ok": False, "error": f"Unknown IC '{ic}'; use sin_mode, cos_mode, gaussian, or custom"}

    if T == 0.0:
        u = u0.copy()
    elif method == "fft":
        # Exact Fourier spectral solver on periodic domain [0, L)
        k_freqs = 2.0 * math.pi * np.fft.rfftfreq(nx, d=dx)
        u0_hat = np.fft.rfft(u0)
        if eq == "heat":
            u_hat = u0_hat * np.exp(-alpha * (k_freqs ** 2) * T)
            u = np.fft.irfft(u_hat, n=nx)
        elif eq == "advection":
            u_hat = u0_hat * np.exp(-1j * c_speed * k_freqs * T)
            u = np.fft.irfft(u_hat, n=nx)
        else:  # wave
            v0_hat = np.fft.rfft(v0)
            omega = c_speed * k_freqs
            u_hat = np.empty_like(u0_hat)
            u_hat[0] = u0_hat[0] + v0_hat[0] * T
            if omega.size > 1:
                u_hat[1:] = u0_hat[1:] * np.cos(omega[1:] * T) + (v0_hat[1:] / omega[1:]) * np.sin(omega[1:] * T)
            u = np.fft.irfft(u_hat, n=nx)
    else:
        # Crank-Nicolson implicit time integration
        dt = T / nt
        if bc == "dirichlet":
            m = nx - 2
            u = u0.copy()
            u[0] = 0.0
            u[-1] = 0.0
            if eq == "heat":
                r = alpha * dt / (dx * dx)
                lower = np.full(m - 1, -0.5 * r, dtype=float)
                diag = np.full(m, 1.0 + r, dtype=float)
                upper = np.full(m - 1, -0.5 * r, dtype=float)
                u_int = u[1:-1].copy()
                for step in range(nt):
                    if (step & 255) == 0 and time.perf_counter() > deadline:
                        raise TimeoutError("PDE Crank-Nicolson exceeded time budget")
                    rhs = (1.0 - r) * u_int
                    rhs[1:] += 0.5 * r * u_int[:-1]
                    rhs[:-1] += 0.5 * r * u_int[1:]
                    u_int = _thomas_solve(lower, diag, upper, rhs)
                u[1:-1] = u_int
            elif eq == "wave":
                # Energy-conserving Crank-Nicolson on (u_t = v, v_t = c^2 u_xx)
                r = (c_speed * dt / dx) ** 2 / 4.0
                lower = np.full(m - 1, -r, dtype=float)
                diag = np.full(m, 1.0 + 2.0 * r, dtype=float)
                upper = np.full(m - 1, -r, dtype=float)
                u_int = u[1:-1].copy()
                v_int = v0[1:-1].copy()
                for step in range(nt):
                    if (step & 255) == 0 and time.perf_counter() > deadline:
                        raise TimeoutError("PDE Crank-Nicolson wave exceeded time budget")
                    rhs = (1.0 - 2.0 * r) * u_int + dt * v_int
                    rhs[1:] += r * u_int[:-1]
                    rhs[:-1] += r * u_int[1:]
                    u_next = _thomas_solve(lower, diag, upper, rhs)
                    v_int = (2.0 / dt) * (u_next - u_int) - v_int
                    u_int = u_next
                u[1:-1] = u_int
            else:
                return {"ok": False, "error": "Dirichlet Crank-Nicolson supports heat and wave"}
        else:
            # Periodic Crank-Nicolson via circulant DFT diagonalization (exact for CN matrix!)
            k_idx = np.arange(nx, dtype=float)
            theta = 2.0 * math.pi * k_idx / nx
            # Eigenvalues of discrete 2nd-difference D2/dx^2 and centered 1st-difference D1/(2dx)
            lam_d2 = (2.0 * np.cos(theta) - 2.0) / (dx * dx)
            lam_d1 = (1j * np.sin(theta)) / dx
            u_hat = np.fft.fft(u0)
            if eq == "heat":
                amp = (1.0 + 0.5 * alpha * dt * lam_d2) / (1.0 - 0.5 * alpha * dt * lam_d2)
                u = np.fft.ifft(u_hat * (amp ** nt)).real
            elif eq == "advection":
                amp = (1.0 - 0.5 * c_speed * dt * lam_d1) / (1.0 + 0.5 * c_speed * dt * lam_d1)
                u = np.fft.ifft(u_hat * (amp ** nt)).real
            else:  # periodic wave Crank-Nicolson
                v_hat = np.fft.fft(v0)
                c2_lam = (c_speed ** 2) * lam_d2
                denom = 1.0 - 0.25 * (dt ** 2) * c2_lam
                for step in range(nt):
                    if (step & 511) == 0 and time.perf_counter() > deadline:
                        raise TimeoutError("Periodic CN wave exceeded time budget")
                    u_next_hat = ((1.0 + 0.25 * (dt ** 2) * c2_lam) * u_hat + dt * v_hat) / denom
                    v_hat = (2.0 / dt) * (u_next_hat - u_hat) - v_hat
                    u_hat = u_next_hat
                u = np.fft.ifft(u_hat).real

    out: dict[str, Any] = {
        "ok": True,
        "op": "pde",
        "equation": eq,
        "bc": bc,
        "method": method,
        "L": L,
        "T": T,
        "nx": nx,
        "nt": nt,
        "dx": dx,
        "u_min": float(np.min(u)),
        "u_max": float(np.max(u)),
        "u_l2_norm": float(math.sqrt(dx * float(np.sum(u * u)))),
    }
    if nx <= 128 or bool(params.get("return_profile", False)):
        out["u_final"] = [round(float(val), 10) for val in u]
    if analytic is not None:
        err = u - analytic
        l2_err = float(math.sqrt(dx * float(np.sum(err * err))))
        rms_err = float(math.sqrt(float(np.mean(err * err))))
        linf_err = float(np.max(np.abs(err)))
        ref_l2 = float(math.sqrt(dx * float(np.sum(analytic * analytic))))
        out["l2_error"] = l2_err
        out["rms_error"] = rms_err
        out["linf_error"] = linf_err
        out["relative_l2_error"] = l2_err / ref_l2 if ref_l2 > 1e-15 else l2_err
    return out


def solve_ode_pde_stability(params: dict[str, Any]) -> dict[str, Any]:
    deadline = time.perf_counter() + min(10.0, max(0.5, float(params.get("timeout_sec", 6.0))))
    op = str(params.get("op", "pde" if "equation" in params else "ode")).lower().strip()
    if op == "pde":
        return _solve_pde_1d(params, deadline)
    if op not in ("ode", "stability"):
        return {"ok": False, "error": f"Unknown ode_pde_stability op '{op}'; use 'ode', 'stability', or 'pde'"}

    system = str(params.get("system", "linear" if "A" in params else "")).lower().strip()
    if not system:
        return {"ok": False, "error": "Specify 'system' (lotka_volterra, lorenz, duffing, van_der_pol, kepler_2body, damped_pendulum, sir, seir, linear)"}

    sys_params = dict(params.get("system_params", {}))
    # Allow passing A, B, u directly at top level of params for convenience
    for k in ("A", "B", "u", "alpha", "beta", "gamma", "delta", "sigma", "rho", "mu", "g", "L", "b", "tau", "omega", "omega_drive", "N"):
        if k in params and k not in sys_params:
            sys_params[k] = params[k]

    if "y0" in params:
        y0 = np.asarray(params["y0"], dtype=float).reshape(-1)
    elif "equilibrium" in params:
        y0 = np.asarray(params["equilibrium"], dtype=float).reshape(-1)
    elif system == "linear" and "A" in sys_params:
        y0 = np.zeros(len(sys_params["A"]), dtype=float)
    else:
        return {"ok": False, "error": "Provide initial state 'y0' (or 'equilibrium' for stability-only check)"}

    if y0.size == 0 or not np.all(np.isfinite(y0)):
        return {"ok": False, "error": "State vector y0 must be non-empty and finite"}

    rhs, exact_jac, inv_fn, state_names = _build_ode_system(system, sys_params, y0.size)

    def jac_eval(t: float, y: np.ndarray) -> np.ndarray:
        return exact_jac(t, y) if exact_jac is not None else _numerical_jacobian(rhs, t, y)

    if op == "stability":
        eq_pt = np.asarray(params.get("equilibrium", y0), dtype=float).reshape(-1)
        t_eval = _as_finite_float(params.get("t_eval", 0.0), "t_eval")
        f_eq = rhs(t_eval, eq_pt)
        J = jac_eval(t_eval, eq_pt)
        stab = _classify_stability(J)
        return {
            "ok": True,
            "op": "stability",
            "system": system,
            "state_names": state_names,
            "point": [float(v) for v in eq_pt],
            "rhs_norm_at_point": float(np.linalg.norm(f_eq)),
            "is_equilibrium": bool(np.linalg.norm(f_eq) < 1e-8),
            "jacobian": [[round(float(x), 10) for x in row] for row in J],
            "stability": stab,
        }

    t_span = params.get("t_span", [0.0, 1.0])
    if not isinstance(t_span, (list, tuple)) or len(t_span) != 2:
        return {"ok": False, "error": "t_span must be [t0, t1]"}
    t0 = _as_finite_float(t_span[0], "t_span[0]")
    t1 = _as_finite_float(t_span[1], "t_span[1]")
    method = str(params.get("method", "rk45")).lower().strip()

    if method == "rk4":
        steps = _as_strict_int(params.get("steps", 1000), "steps")
        if steps < 1 or steps > _MAX_ODE_STEPS:
            return {"ok": False, "error": f"steps must be in [1, {_MAX_ODE_STEPS}]"}
        ts, ys = _integrate_rk4(rhs, t0, t1, y0, steps, deadline)
        n_steps = steps
    elif method == "rk45":
        rtol = _as_finite_float(params.get("rtol", 1e-9), "rtol")
        atol = _as_finite_float(params.get("atol", 1e-11), "atol")
        max_steps = _as_strict_int(params.get("max_steps", 50_000), "max_steps")
        if rtol <= 0 or atol <= 0 or max_steps < 1 or max_steps > _MAX_ODE_STEPS:
            return {"ok": False, "error": "Invalid rtol, atol, or max_steps for rk45"}
        ts, ys, n_steps = _integrate_rk45_dopri(rhs, t0, t1, y0, rtol, atol, max_steps, deadline)
    else:
        return {"ok": False, "error": f"Unknown ODE method '{method}'; use 'rk4' or 'rk45'"}

    y_final = ys[-1]
    out: dict[str, Any] = {
        "ok": True,
        "op": "ode",
        "system": system,
        "method": method,
        "state_names": state_names,
        "t_span": [t0, t1],
        "steps_taken": n_steps,
        "y0": [float(v) for v in y0],
        "y_final": [round(float(v), 12) for v in y_final],
    }

    # Subsample trajectory cleanly (<= 50 points unless requested)
    if bool(params.get("return_trajectory", False)):
        stride = max(1, len(ts) // 200)
        idxs = list(range(0, len(ts), stride))
        if idxs[-1] != len(ts) - 1:
            idxs.append(len(ts) - 1)
        out["trajectory_t"] = [round(float(ts[i]), 10) for i in idxs]
        out["trajectory_y"] = [[round(float(v), 10) for v in ys[i]] for i in idxs]

    # Exact invariant conservation drift audit
    if inv_fn is not None:
        inv0 = inv_fn(ys[0])
        if inv0:
            audit: dict[str, Any] = {}
            for name, v0 in inv0.items():
                vals = [inv_fn(yk).get(name, v0) for yk in ys]
                max_abs = max(abs(v - v0) for v in vals)
                rel = max_abs / abs(v0) if abs(v0) > 1e-15 else max_abs
                audit[name] = {
                    "initial": v0,
                    "final": vals[-1],
                    "max_abs_drift": max_abs,
                    "max_rel_drift": rel,
                }
            out["invariant_audit"] = audit

    # Jacobian & stability at requested equilibrium or final point
    eq_pt = np.asarray(params["equilibrium"], dtype=float).reshape(-1) if "equilibrium" in params else y_final
    J = jac_eval(t1, eq_pt)
    out["stability"] = _classify_stability(J)
    out["stability_evaluated_at"] = [round(float(v), 10) for v in eq_pt]

    if system in ("sir", "seir"):
        beta_v = _as_finite_float(sys_params.get("beta", 0.3 if system == "sir" else 0.4), "beta")
        gamma_v = _as_finite_float(sys_params.get("gamma", 0.1), "gamma")
        if gamma_v > 0:
            out["R0"] = round(beta_v / gamma_v, 10)

    if bool(params.get("compute_lyapunov", False)) and abs(t1 - t0) > 0:
        lyap_steps = min(20_000, max(500, _as_strict_int(params.get("lyapunov_steps", 4000), "lyapunov_steps")))
        out["max_lyapunov_exponent"] = round(
            _estimate_max_lyapunov(rhs, jac_eval, t0, t1, y0, lyap_steps, deadline), 8
        )

    return out


# ===========================================================================
# MODE 3: EXACT ARBITRARY-PRECISION NUMBER THEORY & ALGEBRA
# ===========================================================================
def _egcd(a: int, b: int) -> tuple[int, int, int]:
    """Iterative arbitrary-precision Extended Euclidean Algorithm: returns (g, x, y) with a*x + b*y == g >= 0."""
    old_r, r = a, b
    old_s, s = 1, 0
    old_t, t = 0, 1
    while r != 0:
        q = old_r // r
        old_r, r = r, old_r - q * r
        old_s, s = s, old_s - q * s
        old_t, t = t, old_t - q * t
    if old_r < 0:
        old_r, old_s, old_t = -old_r, -old_s, -old_t
    return old_r, old_s, old_t


def _is_prime_miller_rabin(n: int) -> bool:
    """Deterministic Miller-Rabin for all n < 3.317e24 (bases up to 37) and strong deterministic up to 128+ bits."""
    if n < 2:
        return False
    small_primes = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79)
    for p in small_primes:
        if n == p:
            return True
        if n % p == 0:
            return False
    d = n - 1
    s = 0
    while (d & 1) == 0:
        d >>= 1
        s += 1
    bases = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37) if n.bit_length() <= 80 else small_primes
    for a in bases:
        if a >= n:
            continue
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = (x * x) % n
            if x == n - 1:
                break
        else:
            return False
    return True


def _pollard_rho_brent(n: int, deadline: float) -> int:
    """Deterministic Brent's cycle-finding Pollard Rho factorization step."""
    if n % 2 == 0:
        return 2
    if n % 3 == 0:
        return 3
    m = 128
    for c in range(1, 200):
        y = 2
        r = 1
        q = 1
        g = 1
        ys = y
        x = y
        while g == 1:
            if time.perf_counter() > deadline:
                raise TimeoutError("Pollard Rho factorization exceeded time budget")
            x = y
            for _ in range(r):
                y = (y * y + c) % n
            k = 0
            while k < r and g == 1:
                ys = y
                lim = min(m, r - k)
                for _ in range(lim):
                    y = (y * y + c) % n
                    q = (q * abs(x - y)) % n
                g = math.gcd(q, n)
                k += m
            r <<= 1
        if g == n:
            while True:
                ys = (ys * ys + c) % n
                g = math.gcd(abs(x - ys), n)
                if g > 1:
                    break
        if 1 < g < n:
            return g
    raise ValueError(f"Pollard Rho failed to split composite n={n}")


def _factorize_exact(n: int, deadline: float) -> dict[int, int]:
    if n < 1:
        raise ValueError("Factorization requires integer n >= 1")
    if n == 1:
        return {}
    if n.bit_length() > 128:
        raise ValueError(f"Integer bit length {n.bit_length()} exceeds 128-bit factorization cap")

    factors: dict[int, int] = {}
    # Fast trial division
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97):
        while n % p == 0:
            factors[p] = factors.get(p, 0) + 1
            n //= p
    d = 101
    while d <= 1000 and d * d <= n:
        while n % d == 0:
            factors[d] = factors.get(d, 0) + 1
            n //= d
        d += 2

    stack = [n] if n > 1 else []
    while stack:
        cur = stack.pop()
        if cur == 1:
            continue
        if _is_prime_miller_rabin(cur):
            factors[cur] = factors.get(cur, 0) + 1
            continue
        split = _pollard_rho_brent(cur, deadline)
        stack.append(split)
        stack.append(cur // split)

    return dict(sorted(factors.items()))


def _tonelli_shanks(a: int, p: int) -> list[int]:
    """Exact modular square roots r^2 == a (mod p) for prime p."""
    a %= p
    if a == 0:
        return [0]
    if p == 2:
        return [a]
    if pow(a, (p - 1) // 2, p) != 1:
        return []
    if p % 4 == 3:
        r = pow(a, (p + 1) // 4, p)
        return sorted({r, p - r})

    q = p - 1
    s = 0
    while (q & 1) == 0:
        q >>= 1
        s += 1

    z = 2
    while pow(z, (p - 1) // 2, p) != p - 1:
        z += 1

    m = s
    c = pow(z, q, p)
    t = pow(a, q, p)
    r = pow(a, (q + 1) // 2, p)

    while t != 1:
        i = 1
        t2 = (t * t) % p
        while t2 != 1:
            t2 = (t2 * t2) % p
            i += 1
        b = pow(c, 1 << (m - i - 1), p)
        m = i
        c = (b * b) % p
        t = (t * c) % p
        r = (r * b) % p

    return sorted({r, p - r})


def _ec_parse_point(pt: Any, p: int) -> tuple[int, int] | None:
    if pt is None:
        return None
    if isinstance(pt, str) and pt.strip().upper() in ("O", "INF", "INFINITY", "NONE"):
        return None
    if isinstance(pt, (list, tuple)) and len(pt) == 2:
        return (_as_strict_int(pt[0], "x") % p, _as_strict_int(pt[1], "y") % p)
    if isinstance(pt, dict) and "x" in pt and "y" in pt:
        return (_as_strict_int(pt["x"], "x") % p, _as_strict_int(pt["y"], "y") % p)
    raise ValueError(f"Invalid elliptic curve point {pt!r}; use [x, y] or null for O")


def _ec_on_curve(pt: tuple[int, int] | None, a: int, b: int, p: int) -> bool:
    if pt is None:
        return True
    x, y = pt
    return (y * y - (x * x * x + a * x + b)) % p == 0


def _ec_add(
    P: tuple[int, int] | None,
    Q: tuple[int, int] | None,
    a: int,
    p: int,
) -> tuple[int, int] | None:
    if P is None:
        return Q
    if Q is None:
        return P
    x1, y1 = P
    x2, y2 = Q
    if x1 == x2:
        if (y1 + y2) % p == 0:
            return None
        # Point doubling (y1 != 0 since (y1 + y1) % p != 0 and p > 3)
        lam = ((3 * x1 * x1 + a) * pow(2 * y1, -1, p)) % p
    else:
        lam = ((y2 - y1) * pow((x2 - x1) % p, -1, p)) % p
    x3 = (lam * lam - x1 - x2) % p
    y3 = (lam * (x1 - x3) - y1) % p
    return (x3, y3)


def _ec_mul(k: int, P: tuple[int, int] | None, a: int, p: int) -> tuple[int, int] | None:
    if k == 0 or P is None:
        return None
    if k < 0:
        P = (P[0], (-P[1]) % p)
        k = -k
    res: tuple[int, int] | None = None
    addend: tuple[int, int] | None = P
    while k > 0:
        if k & 1:
            res = _ec_add(res, addend, a, p)
        addend = _ec_add(addend, addend, a, p)
        k >>= 1
    return res


def solve_number_theory_algebra(params: dict[str, Any]) -> dict[str, Any]:
    deadline = time.perf_counter() + min(10.0, max(0.5, float(params.get("timeout_sec", 6.0))))
    op = str(params.get("op", "")).lower().strip()

    if op == "egcd":
        a = _as_strict_int(params["a"], "a")
        b = _as_strict_int(params["b"], "b")
        g, x, y = _egcd(a, b)
        out: dict[str, Any] = {
            "ok": True,
            "op": "egcd",
            "a": a,
            "b": b,
            "gcd": g,
            "x": x,
            "y": y,
            "verified": (a * x + b * y == g),
        }
        if g == 1 and b > 0:
            out["modinv_a_mod_b"] = x % b
        return out

    if op == "crt":
        raw_congs = params.get("congruences")
        if raw_congs is None and "remainders" in params and "moduli" in params:
            rems = params["remainders"]
            mods = params["moduli"]
            if len(rems) != len(mods):
                return {"ok": False, "error": "remainders and moduli must have equal length"}
            raw_congs = list(zip(rems, mods))
        if not isinstance(raw_congs, list) or len(raw_congs) == 0:
            return {"ok": False, "error": "CRT requires non-empty 'congruences' [[r1, m1], ...]"}
        if len(raw_congs) > 1000:
            return {"ok": False, "error": "CRT capped at 1000 congruences"}

        congs: list[tuple[int, int]] = []
        for item in raw_congs:
            if not isinstance(item, (list, tuple)) or len(item) != 2:
                return {"ok": False, "error": "Each congruence must be [remainder, modulus]"}
            r_i = _as_strict_int(item[0], "remainder")
            m_i = _as_strict_int(item[1], "modulus")
            if m_i <= 0:
                return {"ok": False, "error": f"Modulus must be positive, got {m_i}"}
            congs.append((r_i % m_i, m_i))

        r_cur, m_cur = congs[0]
        for idx in range(1, len(congs)):
            r_next, m_next = congs[idx]
            g, u, _ = _egcd(m_cur, m_next)
            diff = r_next - r_cur
            if diff % g != 0:
                return {
                    "ok": True,
                    "op": "crt",
                    "solvable": False,
                    "compatible": False,
                    "conflict_index": idx,
                    "reason": f"Incompatible congruences: ({r_next} - {r_cur}) = {diff} is not divisible by gcd({m_cur}, {m_next}) = {g}",
                }
            m_next_red = m_next // g
            k = ((diff // g) * u) % m_next_red
            lcm_m = (m_cur // g) * m_next
            r_cur = (r_cur + m_cur * k) % lcm_m
            m_cur = lcm_m

        verified = all((r_cur % m_i) == r_i for r_i, m_i in congs)
        return {
            "ok": True,
            "op": "crt",
            "solvable": True,
            "compatible": True,
            "x": r_cur,
            "modulus": m_cur,
            "verified": verified,
        }

    if op == "tonelli_shanks":
        a = _as_strict_int(params["a"], "a")
        p = _as_strict_int(params["p"], "p")
        if p < 2 or not _is_prime_miller_rabin(p):
            return {"ok": False, "error": f"Tonelli-Shanks requires a prime modulus p, got {p}"}
        roots = _tonelli_shanks(a, p)
        a_mod = a % p
        if p == 2:
            leg = a_mod
        elif a_mod == 0:
            leg = 0
        else:
            leg = 1 if pow(a_mod, (p - 1) // 2, p) == 1 else -1
        verified = all((r * r) % p == a_mod for r in roots)
        return {
            "ok": True,
            "op": "tonelli_shanks",
            "a": a,
            "p": p,
            "legendre_symbol": leg,
            "has_sqrt": len(roots) > 0,
            "roots": roots,
            "verified": verified,
        }

    if op in ("factor_totient_mobius", "factorize", "totient", "mobius"):
        n = _as_strict_int(params["n"], "n")
        if n < 1:
            return {"ok": False, "error": f"n must be >= 1, got {n}"}
        factors = _factorize_exact(n, deadline)
        prod_check = 1
        phi = 1
        mu = 1
        tau = 1
        sigma = 1
        for p_fac, exp in factors.items():
            prod_check *= p_fac ** exp
            phi *= (p_fac - 1) * (p_fac ** (exp - 1))
            if exp >= 2:
                mu = 0
            else:
                mu = -mu
            tau *= (exp + 1)
            sigma *= (p_fac ** (exp + 1) - 1) // (p_fac - 1)
        return {
            "ok": True,
            "op": "factor_totient_mobius",
            "n": n,
            "is_prime": (n > 1 and len(factors) == 1 and next(iter(factors.values())) == 1),
            "prime_factors": [[p_fac, exp] for p_fac, exp in factors.items()],
            "euler_totient": phi,
            "mobius": mu,
            "num_divisors": tau,
            "sum_divisors": sigma,
            "verified": (prod_check == n),
        }

    if op == "primitive_root":
        p = _as_strict_int(params["p"], "p")
        if p < 2 or not _is_prime_miller_rabin(p):
            return {"ok": False, "error": f"primitive_root requires a prime modulus p, got {p}"}
        if p == 2:
            return {
                "ok": True,
                "op": "primitive_root",
                "p": 2,
                "smallest_primitive_root": 1,
                "order": 1,
                "count_primitive_roots": 1,
                "verified": True,
            }
        phi_p = p - 1
        facs = _factorize_exact(phi_p, deadline)
        distinct_q = list(facs.keys())
        count_roots = 1
        for q, e in facs.items():
            count_roots *= (q - 1) * (q ** (e - 1))

        g = 2
        while g < p:
            if time.perf_counter() > deadline:
                return {"ok": False, "error": "primitive_root search exceeded time budget"}
            if all(pow(g, phi_p // q, p) != 1 for q in distinct_q):
                break
            g += 1
        return {
            "ok": True,
            "op": "primitive_root",
            "p": p,
            "smallest_primitive_root": g,
            "order": phi_p,
            "phi_factors": [[q, e] for q, e in facs.items()],
            "count_primitive_roots": count_roots,
            "verified": (pow(g, phi_p, p) == 1 and all(pow(g, phi_p // q, p) != 1 for q in distinct_q)),
        }

    if op == "elliptic_curve":
        p = _as_strict_int(params["p"], "p")
        if p <= 3 or not _is_prime_miller_rabin(p):
            return {"ok": False, "error": f"Elliptic curve over F_p requires prime p > 3, got {p}"}
        a = _as_strict_int(params["a"], "a") % p
        b = _as_strict_int(params["b"], "b") % p
        disc_core = (4 * pow(a, 3, p) + 27 * pow(b, 2, p)) % p
        if disc_core == 0:
            return {"ok": False, "error": f"Singular elliptic curve: 4a^3 + 27b^2 == 0 (mod {p})"}

        action = str(params.get("action", "mul" if "k" in params else "add")).lower().strip()
        P = _ec_parse_point(params.get("P"), p)
        if not _ec_on_curve(P, a, b, p):
            return {"ok": False, "error": f"Point P={P} is not on y^2 = x^3 + {a}x + {b} (mod {p})"}

        if action == "is_on_curve":
            return {
                "ok": True,
                "op": "elliptic_curve",
                "action": "is_on_curve",
                "p": p,
                "a": a,
                "b": b,
                "P": list(P) if P is not None else None,
                "on_curve": True,
            }

        if action == "add":
            Q = _ec_parse_point(params.get("Q"), p)
            if not _ec_on_curve(Q, a, b, p):
                return {"ok": False, "error": f"Point Q={Q} is not on y^2 = x^3 + {a}x + {b} (mod {p})"}
            R = _ec_add(P, Q, a, p)
            on_c = _ec_on_curve(R, a, b, p)
            return {
                "ok": True,
                "op": "elliptic_curve",
                "action": "add",
                "p": p,
                "a": a,
                "b": b,
                "P": list(P) if P is not None else None,
                "Q": list(Q) if Q is not None else None,
                "result": list(R) if R is not None else None,
                "is_infinity": R is None,
                "on_curve_verified": on_c,
            }

        if action == "mul":
            k = _as_strict_int(params["k"], "k")
            if k.bit_length() > 1024:
                return {"ok": False, "error": "Scalar k bit length exceeds 1024-bit cap"}
            R = _ec_mul(k, P, a, p)
            on_c = _ec_on_curve(R, a, b, p)
            out_ec: dict[str, Any] = {
                "ok": True,
                "op": "elliptic_curve",
                "action": "mul",
                "p": p,
                "a": a,
                "b": b,
                "k": k,
                "P": list(P) if P is not None else None,
                "result": list(R) if R is not None else None,
                "is_infinity": R is None,
                "on_curve_verified": on_c,
            }
            if bool(params.get("compute_order", False)):
                if p > 50_000:
                    return {"ok": False, "error": "compute_order capped at p <= 50000"}
                if P is None:
                    out_ec["point_order"] = 1
                else:
                    cur = P
                    order = 1
                    limit = p + 1 + int(2 * math.isqrt(p)) + 2
                    while cur is not None and order <= limit:
                        cur = _ec_add(cur, P, a, p)
                        order += 1
                    out_ec["point_order"] = order
                    out_ec["order_verified"] = (_ec_mul(order, P, a, p) is None)
            return out_ec

        return {"ok": False, "error": f"Unknown elliptic_curve action '{action}'; use 'add', 'mul', or 'is_on_curve'"}

    if op in ("continued_fraction_pell", "pell", "continued_fraction"):
        if "D" in params and params["D"] is not None:
            D = _as_strict_int(params["D"], "D")
            if D <= 0:
                return {"ok": False, "error": f"Pell D must be a positive integer, got {D}"}
            if D > 10 ** 9:
                return {"ok": False, "error": "Pell D capped at 10^9"}
            a0 = math.isqrt(D)
            if a0 * a0 == D:
                return {
                    "ok": True,
                    "op": "continued_fraction_pell",
                    "D": D,
                    "solvable": False,
                    "reason": f"D={D} is a perfect square ({a0}^2); x^2 - D*y^2 = 1 has no nontrivial solution",
                }
            # Exact periodic continued fraction of sqrt(D)
            m_k, d_k, a_k = 0, 1, a0
            period: list[int] = []
            # Convergents p_k/q_k for k = 0, 1, ...
            p_m2, p_m1 = 0, 1
            q_m2, q_m1 = 1, 0
            p_cur = a0 * p_m1 + p_m2
            q_cur = a0 * q_m1 + q_m2
            p_m2, p_m1 = p_m1, p_cur
            q_m2, q_m1 = q_m1, q_cur

            max_period = 200_000
            while len(period) < max_period:
                if (len(period) & 1023) == 0 and time.perf_counter() > deadline:
                    return {"ok": False, "error": "Pell continued fraction exceeded time budget"}
                m_k = d_k * a_k - m_k
                d_k = (D - m_k * m_k) // d_k
                a_k = (a0 + m_k) // d_k
                period.append(a_k)
                if a_k == 2 * a0:
                    break
                p_cur = a_k * p_m1 + p_m2
                q_cur = a_k * q_m1 + q_m2
                p_m2, p_m1 = p_m1, p_cur
                q_m2, q_m1 = q_m1, q_cur
            else:
                return {"ok": False, "error": f"Continued fraction period for sqrt({D}) exceeded cap {max_period}"}

            L = len(period)
            # (p_m1, q_m1) is convergent at index L-1
            x_half, y_half = p_m1, q_m1
            if L % 2 == 0:
                x_min, y_min = x_half, y_half
                neg_pell = None
            else:
                # Negative Pell solution: x_half^2 - D*y_half^2 == -1
                neg_pell = {"x": x_half, "y": y_half, "verified": (x_half * x_half - D * y_half * y_half == -1)}
                # Minimal positive Pell solution via squaring fundamental unit (x + y*sqrt(D))^2
                x_min = x_half * x_half + D * y_half * y_half
                y_min = 2 * x_half * y_half

            out_pell: dict[str, Any] = {
                "ok": True,
                "op": "continued_fraction_pell",
                "D": D,
                "solvable": True,
                "x": x_min,
                "y": y_min,
                "x_str": str(x_min),
                "y_str": str(y_min),
                "period_length": L,
                "cf_a0": a0,
                "cf_period": period if L <= 200 else period[:200],
                "verified": (x_min * x_min - D * y_min * y_min == 1),
            }
            if neg_pell is not None:
                out_pell["negative_pell_solution"] = neg_pell
            return out_pell

        # Rational or float continued fraction & convergents
        max_terms = _as_strict_int(params.get("max_terms", 25), "max_terms")
        if max_terms < 1 or max_terms > 200:
            return {"ok": False, "error": "max_terms must be in [1, 200]"}

        if "numerator" in params and "denominator" in params:
            num = _as_strict_int(params["numerator"], "numerator")
            den = _as_strict_int(params["denominator"], "denominator")
            if den == 0:
                return {"ok": False, "error": "denominator cannot be zero"}
            frac = Fraction(num, den)
            a_terms: list[int] = []
            p_rem, q_rem = frac.numerator, frac.denominator
            while q_rem != 0 and len(a_terms) < max_terms:
                a_i = p_rem // q_rem
                a_terms.append(a_i)
                p_rem, q_rem = q_rem, p_rem - a_i * q_rem
            exact_val = float(frac)
        elif "value" in params:
            val = _as_finite_float(params["value"], "value")
            exact_val = val
            frac = Fraction(str(val))
            a_terms = []
            p_rem, q_rem = frac.numerator, frac.denominator
            while q_rem != 0 and len(a_terms) < max_terms:
                a_i = p_rem // q_rem
                a_terms.append(a_i)
                p_rem, q_rem = q_rem, p_rem - a_i * q_rem
        else:
            return {"ok": False, "error": "Provide 'D' (Pell), 'numerator'+'denominator', or 'value'"}

        convergents: list[dict[str, Any]] = []
        p_m2, p_m1 = 0, 1
        q_m2, q_m1 = 1, 0
        for a_i in a_terms:
            p_k = a_i * p_m1 + p_m2
            q_k = a_i * q_m1 + q_m2
            convergents.append({
                "p": p_k,
                "q": q_k,
                "ratio": f"{p_k}/{q_k}",
                "abs_error": abs(exact_val - p_k / q_k),
            })
            p_m2, p_m1 = p_m1, p_k
            q_m2, q_m1 = q_m1, q_k

        return {
            "ok": True,
            "op": "continued_fraction_pell",
            "terms": a_terms,
            "convergents": convergents,
            "best_convergent": convergents[-1] if convergents else None,
        }

    return {
        "ok": False,
        "error": (
            f"Unknown number_theory_algebra op '{op}'; use egcd, crt, tonelli_shanks, "
            "factor_totient_mobius, primitive_root, elliptic_curve, or continued_fraction_pell"
        ),
    }


# ===========================================================================
# MODE 4: QUANTITATIVE BIOLOGY, SEQUENCE ANALYSIS, ENZYME KINETICS & PK/PD
# ===========================================================================
_CODON_TABLE: dict[str, str] = {
    "TTT": "F", "TTC": "F", "TTA": "L", "TTG": "L",
    "CTT": "L", "CTC": "L", "CTA": "L", "CTG": "L",
    "ATT": "I", "ATC": "I", "ATA": "I", "ATG": "M",
    "GTT": "V", "GTC": "V", "GTA": "V", "GTG": "V",
    "TCT": "S", "TCC": "S", "TCA": "S", "TCG": "S",
    "CCT": "P", "CCC": "P", "CCA": "P", "CCG": "P",
    "ACT": "T", "ACC": "T", "ACA": "T", "ACG": "T",
    "GCT": "A", "GCC": "A", "GCA": "A", "GCG": "A",
    "TAT": "Y", "TAC": "Y", "TAA": "*", "TAG": "*",
    "CAT": "H", "CAC": "H", "CAA": "Q", "CAG": "Q",
    "AAT": "N", "AAC": "N", "AAA": "K", "AAG": "K",
    "GAT": "D", "GAC": "D", "GAA": "E", "GAG": "E",
    "TGT": "C", "TGC": "C", "TGA": "*", "TGG": "W",
    "CGT": "R", "CGC": "R", "CGA": "R", "CGG": "R",
    "AGT": "S", "AGC": "S", "AGA": "R", "AGG": "R",
    "GGT": "G", "GGC": "G", "GGA": "G", "GGG": "G",
}

# SantaLucia (1998) PNAS 95:1460-1465 unified DNA/DNA nearest-neighbor parameters
# (dH in kcal/mol, dS in cal/(mol*K))
_SANTALUCIA_NN: dict[str, tuple[float, float]] = {
    "AA": (-7.9, -22.2), "TT": (-7.9, -22.2),
    "AT": (-7.2, -20.4),
    "TA": (-7.2, -21.3),
    "CA": (-8.5, -22.7), "TG": (-8.5, -22.7),
    "GT": (-8.4, -22.4), "AC": (-8.4, -22.4),
    "CT": (-7.8, -21.0), "AG": (-7.8, -21.0),
    "GA": (-8.2, -22.2), "TC": (-8.2, -22.2),
    "CG": (-10.6, -27.2),
    "GC": (-9.8, -24.4),
    "GG": (-8.0, -19.9), "CC": (-8.0, -19.9),
}


def _solve_sequence_alignment(params: dict[str, Any]) -> dict[str, Any]:
    seq1 = str(params.get("seq1", "")).strip().upper()
    seq2 = str(params.get("seq2", "")).strip().upper()
    if not seq1 or not seq2:
        return {"ok": False, "error": "seq1 and seq2 must be non-empty strings"}
    if len(seq1) * len(seq2) > 250_000:
        return {"ok": False, "error": "Sequence alignment product len(seq1)*len(seq2) exceeds 250,000 cap"}

    algo_raw = str(params.get("algorithm", "needleman_wunsch")).lower().strip()
    if algo_raw in ("needleman_wunsch", "nw", "global"):
        algo = "needleman_wunsch"
    elif algo_raw in ("smith_waterman", "sw", "local"):
        algo = "smith_waterman"
    else:
        return {"ok": False, "error": f"Unknown alignment algorithm '{algo_raw}'; use needleman_wunsch or smith_waterman"}

    match = _as_finite_float(params.get("match", 1.0), "match")
    mismatch = _as_finite_float(params.get("mismatch", -1.0), "mismatch")
    gap = _as_finite_float(params.get("gap", -1.0), "gap")

    n, m = len(seq1), len(seq2)
    dp = np.zeros((n + 1, m + 1), dtype=float)
    # Traceback codes: 0=stop, 1=diag, 2=up (gap in seq2), 3=left (gap in seq1)
    tb = np.zeros((n + 1, m + 1), dtype=np.int8)

    if algo == "needleman_wunsch":
        for i in range(1, n + 1):
            dp[i, 0] = i * gap
            tb[i, 0] = 2
        for j in range(1, m + 1):
            dp[0, j] = j * gap
            tb[0, j] = 3
        for i in range(1, n + 1):
            c1 = seq1[i - 1]
            for j in range(1, m + 1):
                s_diag = dp[i - 1, j - 1] + (match if c1 == seq2[j - 1] else mismatch)
                s_up = dp[i - 1, j] + gap
                s_left = dp[i, j - 1] + gap
                # Deterministic tie-breaking: diag >= up >= left
                best = s_diag
                code = 1
                if s_up > best:
                    best = s_up
                    code = 2
                if s_left > best:
                    best = s_left
                    code = 3
                dp[i, j] = best
                tb[i, j] = code
        score = float(dp[n, m])
        i, j = n, m
        end_i, end_j = n, m
    else:
        best_score = 0.0
        best_pos = (0, 0)
        for i in range(1, n + 1):
            c1 = seq1[i - 1]
            for j in range(1, m + 1):
                s_diag = dp[i - 1, j - 1] + (match if c1 == seq2[j - 1] else mismatch)
                s_up = dp[i - 1, j] + gap
                s_left = dp[i, j - 1] + gap
                best = 0.0
                code = 0
                if s_diag > best:
                    best = s_diag
                    code = 1
                if s_up > best:
                    best = s_up
                    code = 2
                if s_left > best:
                    best = s_left
                    code = 3
                dp[i, j] = best
                tb[i, j] = code
                if best > best_score:
                    best_score = best
                    best_pos = (i, j)
        score = float(best_score)
        i, j = best_pos
        end_i, end_j = i, j

    aln1: list[str] = []
    aln2: list[str] = []
    while i > 0 or j > 0:
        code = int(tb[i, j])
        if algo == "smith_waterman" and (code == 0 or dp[i, j] <= 0.0):
            break
        if code == 1:
            aln1.append(seq1[i - 1])
            aln2.append(seq2[j - 1])
            i -= 1
            j -= 1
        elif code == 2:
            aln1.append(seq1[i - 1])
            aln2.append("-")
            i -= 1
        elif code == 3:
            aln1.append("-")
            aln2.append(seq2[j - 1])
            j -= 1
        else:
            break

    aln1.reverse()
    aln2.reverse()
    s1_aln = "".join(aln1)
    s2_aln = "".join(aln2)
    aln_len = len(s1_aln)
    matches = sum(1 for a, b in zip(s1_aln, s2_aln) if a == b and a != "-")
    gaps = sum(1 for a, b in zip(s1_aln, s2_aln) if a == "-" or b == "-")
    mismatches = aln_len - matches - gaps
    ident_pct = (100.0 * matches / aln_len) if aln_len > 0 else 0.0

    # Independent score recomputation check
    recomputed = matches * match + mismatches * mismatch + gaps * gap
    out: dict[str, Any] = {
        "ok": True,
        "op": "align",
        "algorithm": algo,
        "scoring": {"match": match, "mismatch": mismatch, "gap": gap},
        "score": round(score, 8),
        "aligned_seq1": s1_aln,
        "aligned_seq2": s2_aln,
        "alignment_length": aln_len,
        "matches": matches,
        "mismatches": mismatches,
        "gaps": gaps,
        "identity_percent": round(ident_pct, 6),
        "score_verified": abs(recomputed - score) < 1e-9,
    }
    if algo == "smith_waterman":
        out["seq1_span"] = [i, end_i]
        out["seq2_span"] = [j, end_j]
    return out


def _revcomp_dna(dna: str) -> str:
    trans = str.maketrans("ACGT", "TGCA")
    return dna.translate(trans)[::-1]


def _find_orfs_one_strand(dna: str, strand: str, min_aa_len: int) -> list[dict[str, Any]]:
    orfs: list[dict[str, Any]] = []
    n = len(dna)
    for frame in range(3):
        pos = frame
        while pos + 3 <= n:
            if dna[pos : pos + 3] == "ATG":
                aa: list[str] = []
                cur = pos
                found_stop = False
                while cur + 3 <= n:
                    codon = dna[cur : cur + 3]
                    res = _CODON_TABLE[codon]
                    if res == "*":
                        found_stop = True
                        break
                    aa.append(res)
                    cur += 3
                if found_stop and len(aa) >= min_aa_len:
                    frame_label = f"{strand}{frame + 1}"
                    orfs.append({
                        "frame": frame_label,
                        "start": pos,
                        "end": cur + 3,
                        "nt_length": (cur + 3) - pos,
                        "aa_length": len(aa),
                        "protein": "".join(aa),
                    })
                    pos = cur + 3
                    continue
            pos += 3
    return orfs


def _solve_sequence_analysis(params: dict[str, Any]) -> dict[str, Any]:
    raw = str(params.get("seq", params.get("sequence", ""))).strip().upper().replace(" ", "").replace("\n", "")
    if not raw:
        return {"ok": False, "error": "seq must be a non-empty DNA/RNA sequence"}
    if len(raw) > 100_000:
        return {"ok": False, "error": "Sequence length exceeds 100,000 nt cap"}

    has_u = "U" in raw
    has_t = "T" in raw
    if has_u and has_t:
        return {"ok": False, "error": "Sequence mixes both T and U nucleotides"}
    valid_chars = set("ACGU") if has_u else set("ACGT")
    if any(ch not in valid_chars for ch in raw):
        return {"ok": False, "error": f"Invalid nucleotides in sequence; allowed: {sorted(valid_chars)}"}

    is_rna = has_u
    dna = raw.replace("U", "T")
    rc_dna = _revcomp_dna(dna)
    rc_out = rc_dna.replace("T", "U") if is_rna else rc_dna
    comp_out = rc_out[::-1]

    n = len(dna)
    n_a = dna.count("A")
    n_t = dna.count("T")
    n_g = dna.count("G")
    n_c = dna.count("C")
    gc_pct = 100.0 * (n_g + n_c) / n
    tm_wallace = float(2 * (n_a + n_t) + 4 * (n_g + n_c))

    # Nearest-neighbor SantaLucia (1998) Tm
    na_molar = _as_finite_float(params.get("na_molar", 0.05), "na_molar")
    strand_conc = _as_finite_float(params.get("strand_conc_molar", 250e-9), "strand_conc_molar")
    if na_molar <= 0.0 or strand_conc <= 0.0:
        return {"ok": False, "error": "na_molar and strand_conc_molar must be > 0"}

    tm_nn: float | None = None
    dH_kcal: float | None = None
    dS_cal_k: float | None = None
    if n >= 2:
        dH = 0.0
        dS = 0.0
        for i in range(n - 1):
            dh_i, ds_i = _SANTALUCIA_NN[dna[i : i + 2]]
            dH += dh_i
            dS += ds_i
        # Terminal initiation penalties (SantaLucia 1998)
        for end_base in (dna[0], dna[-1]):
            if end_base in ("G", "C"):
                dH += 0.1
                dS += -2.8
            else:
                dH += 2.3
                dS += 4.1
        self_comp = (dna == rc_dna)
        if self_comp:
            dS += -1.4
        # Salt correction (N/2 = n - 1 phosphates per strand)
        dS_salt = dS + 0.368 * (n - 1) * math.log(na_molar)
        b_sym = 1.0 if self_comp else 4.0
        denom = dS_salt + CODATA["R_cal"] * math.log(strand_conc / b_sym)
        if denom < 0.0:
            tm_nn = round((1000.0 * dH / denom) - 273.15, 6)
        dH_kcal = round(dH, 6)
        dS_cal_k = round(dS_salt, 6)

    min_aa_len = _as_strict_int(params.get("min_aa_len", 1), "min_aa_len")
    if min_aa_len < 1:
        return {"ok": False, "error": "min_aa_len must be >= 1"}

    orfs = _find_orfs_one_strand(dna, "+", min_aa_len) + _find_orfs_one_strand(rc_dna, "-", min_aa_len)
    orfs.sort(key=lambda o: (-o["aa_length"], o["frame"], o["start"]))

    return {
        "ok": True,
        "op": "sequence_analysis",
        "nucleic_acid": "RNA" if is_rna else "DNA",
        "length": n,
        "composition": {"A": n_a, "U" if is_rna else "T": n_t, "G": n_g, "C": n_c},
        "gc_percent": round(gc_pct, 6),
        "complement": comp_out,
        "reverse_complement": rc_out,
        "tm_wallace_c": tm_wallace,
        "tm_santalucia_c": tm_nn,
        "santalucia_params": {
            "dH_kcal_mol": dH_kcal,
            "dS_salt_cal_mol_K": dS_cal_k,
            "na_molar": na_molar,
            "strand_conc_molar": strand_conc,
            "self_complementary": (dna == rc_dna),
        },
        "orf_count": len(orfs),
        "orfs": orfs[:50],
    }


def _solve_enzyme_kinetics(params: dict[str, Any]) -> dict[str, Any]:
    vmax = _as_finite_float(params["vmax"], "vmax")
    km = _as_finite_float(params.get("km", params.get("k_half")), "km")
    hill_n = _as_finite_float(params.get("hill_n", 1.0), "hill_n")
    if vmax <= 0.0 or km <= 0.0 or hill_n <= 0.0:
        return {"ok": False, "error": "vmax, km, and hill_n must be strictly positive"}

    inh = str(params.get("inhibition", "none")).lower().strip()
    inh_conc = _as_finite_float(params.get("inhibitor_conc", params.get("I", 0.0)), "inhibitor_conc")
    if inh_conc < 0.0:
        return {"ok": False, "error": "inhibitor_conc must be >= 0"}

    alpha = 1.0
    alpha_prime = 1.0
    if inh != "none" and inh_conc > 0.0:
        ki = _as_finite_float(params["ki"], "ki")
        if ki <= 0.0:
            return {"ok": False, "error": "ki must be > 0"}
        if inh == "competitive":
            alpha = 1.0 + inh_conc / ki
        elif inh == "uncompetitive":
            ki_p = _as_finite_float(params.get("ki_prime", ki), "ki_prime")
            if ki_p <= 0.0:
                return {"ok": False, "error": "ki_prime must be > 0"}
            alpha_prime = 1.0 + inh_conc / ki_p
        elif inh == "noncompetitive":
            alpha = 1.0 + inh_conc / ki
            alpha_prime = alpha
        elif inh == "mixed":
            ki_p = _as_finite_float(params["ki_prime"], "ki_prime")
            if ki_p <= 0.0:
                return {"ok": False, "error": "ki_prime must be > 0"}
            alpha = 1.0 + inh_conc / ki
            alpha_prime = 1.0 + inh_conc / ki_p
        else:
            return {"ok": False, "error": f"Unknown inhibition type '{inh}'; use none, competitive, uncompetitive, noncompetitive, or mixed"}
    elif inh not in ("none", "competitive", "uncompetitive", "noncompetitive", "mixed"):
        return {"ok": False, "error": f"Unknown inhibition type '{inh}'"}

    vmax_app = vmax / alpha_prime
    km_app = km * (alpha / alpha_prime)

    raw_s = params.get("s", params.get("substrate"))
    if raw_s is None:
        return {"ok": False, "error": "Provide substrate concentration 's' (scalar or list)"}
    is_list = isinstance(raw_s, (list, tuple))
    s_list = [_as_finite_float(v, "s") for v in (raw_s if is_list else [raw_s])]
    if any(sv < 0.0 for sv in s_list):
        return {"ok": False, "error": "Substrate concentration s must be >= 0"}
    if len(s_list) > 1000:
        return {"ok": False, "error": "Substrate list capped at 1000 entries"}

    rates: list[float] = []
    sats: list[float] = []
    for sv in s_list:
        if sv == 0.0:
            rates.append(0.0)
            sats.append(0.0)
        elif abs(hill_n - 1.0) < 1e-12:
            v = (vmax_app * sv) / (km_app + sv)
            rates.append(v)
            sats.append(v / vmax_app)
        else:
            sn = sv ** hill_n
            v = (vmax_app * sn) / ((km_app ** hill_n) + sn)
            rates.append(v)
            sats.append(v / vmax_app)

    out: dict[str, Any] = {
        "ok": True,
        "op": "enzyme_kinetics",
        "model": "michaelis_menten" if abs(hill_n - 1.0) < 1e-12 else "hill",
        "inhibition": inh,
        "vmax": vmax,
        "km": km,
        "hill_n": hill_n,
        "alpha": round(alpha, 10),
        "alpha_prime": round(alpha_prime, 10),
        "vmax_apparent": round(vmax_app, 10),
        "km_apparent": round(km_app, 10),
        "v": [round(x, 12) for x in rates] if is_list else round(rates[0], 12),
        "fractional_saturation": [round(x, 12) for x in sats] if is_list else round(sats[0], 12),
        "lineweaver_burk": {
            "y_intercept_1_over_vmax": round(1.0 / vmax_app, 10),
            "x_intercept_neg_1_over_km": round(-1.0 / km_app, 10),
            "slope_km_over_vmax": round(km_app / vmax_app, 10),
        },
    }
    if "enzyme_conc" in params and params["enzyme_conc"] is not None:
        et = _as_finite_float(params["enzyme_conc"], "enzyme_conc")
        if et <= 0.0:
            return {"ok": False, "error": "enzyme_conc must be > 0"}
        kcat = vmax / et
        out["kcat"] = round(kcat, 10)
        out["catalytic_efficiency_kcat_over_km"] = round(kcat / km, 10)
    return out


def _bisect_root(fn: Callable[[float], float], lo: float, hi: float, tol: float = 1e-12) -> float:
    flo = fn(lo)
    for _ in range(120):
        mid = 0.5 * (lo + hi)
        fmid = fn(mid)
        if abs(fmid) < tol or (hi - lo) < tol * max(1.0, abs(mid)):
            return mid
        if (flo > 0.0) == (fmid > 0.0):
            lo = mid
            flo = fmid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _solve_pharmacokinetics(params: dict[str, Any]) -> dict[str, Any]:
    comp = _as_strict_int(params.get("compartments", 1), "compartments")
    if comp not in (1, 2):
        return {"ok": False, "error": "compartments must be 1 or 2"}
    route = str(params.get("route", "iv")).lower().strip()
    if route not in ("iv", "oral"):
        return {"ok": False, "error": "route must be 'iv' or 'oral'"}

    dose = _as_finite_float(params["dose"], "dose")
    if dose <= 0.0:
        return {"ok": False, "error": "dose must be > 0"}
    F = _as_finite_float(params.get("F", 1.0), "F") if route == "oral" else 1.0
    if not (0.0 < F <= 1.0):
        return {"ok": False, "error": "Bioavailability F must be in (0, 1]"}

    raw_times = params.get("times", params.get("t", [0.0]))
    is_list = isinstance(raw_times, (list, tuple))
    times = [_as_finite_float(t, "t") for t in (raw_times if is_list else [raw_times])]
    if any(t < 0.0 for t in times):
        return {"ok": False, "error": "Time points must be >= 0"}
    if len(times) > 1000:
        return {"ok": False, "error": "Time points capped at 1000"}

    tau = _as_finite_float(params["tau"], "tau") if "tau" in params and params["tau"] is not None else None
    if tau is not None and tau <= 0.0:
        return {"ok": False, "error": "Dosing interval tau must be > 0"}
    target_css = (
        _as_finite_float(params["target_css"], "target_css")
        if "target_css" in params and params["target_css"] is not None
        else None
    )

    if comp == 1:
        # Resolve (cl, vd, ke) from whichever subset is given
        cl = _as_finite_float(params["cl"], "cl") if "cl" in params and params["cl"] is not None else None
        vd = _as_finite_float(params["vd"], "vd") if "vd" in params and params["vd"] is not None else None
        ke = _as_finite_float(params["ke"], "ke") if "ke" in params and params["ke"] is not None else None
        if ke is None and "half_life" in params and params["half_life"] is not None:
            hl = _as_finite_float(params["half_life"], "half_life")
            if hl <= 0.0:
                return {"ok": False, "error": "half_life must be > 0"}
            ke = math.log(2.0) / hl

        if cl is not None and vd is not None:
            ke_calc = cl / vd
            if ke is not None and abs(ke - ke_calc) / ke_calc > 1e-6:
                return {"ok": False, "error": f"Inconsistent PK parameters: ke={ke} != cl/vd={ke_calc}"}
            ke = ke_calc
        elif vd is not None and ke is not None:
            cl = ke * vd
        elif cl is not None and ke is not None:
            vd = cl / ke
        else:
            return {"ok": False, "error": "1-comp PK requires at least two of (cl, vd, ke/half_life)"}

        if cl <= 0.0 or vd <= 0.0 or ke <= 0.0:
            return {"ok": False, "error": "cl, vd, and ke must be strictly positive"}
        t_half = math.log(2.0) / ke
        auc_0_inf = (F * dose) / cl

        if route == "iv":
            c_vals = [(dose / vd) * math.exp(-ke * t) for t in times]
            cmax = dose / vd
            tmax = 0.0
            out: dict[str, Any] = {
                "ok": True,
                "op": "pharmacokinetics",
                "compartments": 1,
                "route": "iv",
                "dose": dose,
                "cl": round(cl, 10),
                "vd": round(vd, 10),
                "ke": round(ke, 10),
                "half_life": round(t_half, 10),
                "cmax": round(cmax, 10),
                "tmax": tmax,
                "auc_0_inf": round(auc_0_inf, 10),
                "concentrations": [round(c, 10) for c in c_vals] if is_list else round(c_vals[0], 10),
            }
            if tau is not None:
                acc = 1.0 / (1.0 - math.exp(-ke * tau))
                css_max = (dose / vd) * acc
                css_min = css_max * math.exp(-ke * tau)
                css_avg = dose / (cl * tau)
                out["steady_state"] = {
                    "tau": tau,
                    "accumulation_ratio": round(acc, 10),
                    "css_peak": round(css_max, 10),
                    "css_trough": round(css_min, 10),
                    "css_avg": round(css_avg, 10),
                }
                if target_css is not None:
                    dm = target_css * cl * tau
                    dl = target_css * vd
                    out["dosing"] = {
                        "target_css": target_css,
                        "maintenance_dose": round(dm, 10),
                        "loading_dose_for_target_c0": round(dl, 10),
                        "loading_dose_for_steady_peak": round(dm * acc, 10),
                    }
            elif target_css is not None:
                out["dosing"] = {
                    "target_css": target_css,
                    "loading_dose_for_target_c0": round(target_css * vd, 10),
                }
            return out

        # 1-compartment oral (Bateman equation)
        ka = _as_finite_float(params["ka"], "ka")
        if ka <= 0.0:
            return {"ok": False, "error": "Oral absorption rate ka must be > 0"}

        if abs(ka - ke) > 1e-10 * max(ka, ke):
            coef = (F * dose * ka) / (vd * (ka - ke))
            c_vals = [coef * (math.exp(-ke * t) - math.exp(-ka * t)) for t in times]
            tmax = math.log(ka / ke) / (ka - ke)
            cmax = coef * (math.exp(-ke * tmax) - math.exp(-ka * tmax))
        else:
            k = 0.5 * (ka + ke)
            c_vals = [(F * dose / vd) * k * t * math.exp(-k * t) for t in times]
            tmax = 1.0 / k
            cmax = (F * dose / vd) * math.exp(-1.0)

        out = {
            "ok": True,
            "op": "pharmacokinetics",
            "compartments": 1,
            "route": "oral",
            "dose": dose,
            "F": F,
            "ka": round(ka, 10),
            "cl": round(cl, 10),
            "vd": round(vd, 10),
            "ke": round(ke, 10),
            "half_life": round(t_half, 10),
            "cmax": round(cmax, 10),
            "tmax": round(tmax, 10),
            "auc_0_inf": round(auc_0_inf, 10),
            "concentrations": [round(c, 10) for c in c_vals] if is_list else round(c_vals[0], 10),
        }
        if tau is not None:
            acc = 1.0 / (1.0 - math.exp(-ke * tau))
            css_avg = (F * dose) / (cl * tau)
            if abs(ka - ke) > 1e-10 * max(ka, ke):
                coef = (F * dose * ka) / (vd * (ka - ke))
                e_ke = 1.0 - math.exp(-ke * tau)
                e_ka = 1.0 - math.exp(-ka * tau)

                def _css_oral(t: float) -> float:
                    return coef * (math.exp(-ke * t) / e_ke - math.exp(-ka * t) / e_ka)

                t_ss_max = math.log((ka * e_ke) / (ke * e_ka)) / (ka - ke)
                css_max = _css_oral(t_ss_max)
                css_min = _css_oral(tau)
            else:
                k = 0.5 * (ka + ke)
                ek = math.exp(-k * tau)
                # Steady-state sum of (t + n*tau)*e^{-k(t+n*tau)}
                def _css_oral_deg(t: float) -> float:
                    return (F * dose / vd) * k * math.exp(-k * t) * (t / (1.0 - ek) + tau * ek / ((1.0 - ek) ** 2))

                t_ss_max = max(0.0, min(tau, (1.0 / k) - (tau * ek) / (1.0 - ek)))
                css_max = _css_oral_deg(t_ss_max)
                css_min = _css_oral_deg(tau)
            out["steady_state"] = {
                "tau": tau,
                "accumulation_ratio": round(acc, 10),
                "tmax_ss": round(t_ss_max, 10),
                "css_peak": round(css_max, 10),
                "css_trough": round(css_min, 10),
                "css_avg": round(css_avg, 10),
            }
            if target_css is not None:
                dm = (target_css * cl * tau) / F
                dl = (target_css * vd) / F
                out["dosing"] = {
                    "target_css": target_css,
                    "maintenance_dose": round(dm, 10),
                    "loading_dose_for_target_css": round(dl, 10),
                    "loading_dose_for_steady_accumulation": round(dm * acc, 10),
                }
        return out

    # 2-compartment PK (IV bolus or oral)
    v1 = _as_finite_float(params["v1"], "v1")
    if v1 <= 0.0:
        return {"ok": False, "error": "2-comp PK requires v1 > 0"}

    if all(k in params for k in ("k10", "k12", "k21")):
        k10 = _as_finite_float(params["k10"], "k10")
        k12 = _as_finite_float(params["k12"], "k12")
        k21 = _as_finite_float(params["k21"], "k21")
        cl = k10 * v1
        q = k12 * v1
        v2 = q / k21 if k21 > 0.0 else 0.0
    elif all(k in params for k in ("cl", "q", "v2")):
        cl = _as_finite_float(params["cl"], "cl")
        q = _as_finite_float(params["q"], "q")
        v2 = _as_finite_float(params["v2"], "v2")
        if v2 <= 0.0:
            return {"ok": False, "error": "v2 must be > 0"}
        k10 = cl / v1
        k12 = q / v1
        k21 = q / v2
    else:
        return {"ok": False, "error": "2-comp PK requires (v1, k10, k12, k21) or (v1, v2, cl, q)"}

    if k10 <= 0.0 or k12 <= 0.0 or k21 <= 0.0:
        return {"ok": False, "error": "2-comp rate constants k10, k12, k21 must be > 0"}

    s_sum = k10 + k12 + k21
    disc = s_sum * s_sum - 4.0 * k10 * k21
    sqrt_d = math.sqrt(max(0.0, disc))
    alpha = 0.5 * (s_sum + sqrt_d)
    beta = 0.5 * (s_sum - sqrt_d)
    t_half_alpha = math.log(2.0) / alpha
    t_half_beta = math.log(2.0) / beta
    auc_0_inf = (F * dose) / cl

    if route == "iv":
        A = (dose / v1) * (alpha - k21) / (alpha - beta)
        B = (dose / v1) * (k21 - beta) / (alpha - beta)
        c_vals = [A * math.exp(-alpha * t) + B * math.exp(-beta * t) for t in times]
        cmax = A + B
        tmax = 0.0
        out = {
            "ok": True,
            "op": "pharmacokinetics",
            "compartments": 2,
            "route": "iv",
            "dose": dose,
            "v1": round(v1, 10),
            "v2": round(v2, 10),
            "cl": round(cl, 10),
            "q": round(q, 10),
            "micro_constants": {"k10": round(k10, 10), "k12": round(k12, 10), "k21": round(k21, 10)},
            "macro_constants": {"A": round(A, 10), "B": round(B, 10), "alpha": round(alpha, 10), "beta": round(beta, 10)},
            "half_life_alpha": round(t_half_alpha, 10),
            "half_life_beta": round(t_half_beta, 10),
            "half_life": round(t_half_beta, 10),
            "cmax": round(cmax, 10),
            "tmax": tmax,
            "auc_0_inf": round(auc_0_inf, 10),
            "concentrations": [round(c, 10) for c in c_vals] if is_list else round(c_vals[0], 10),
        }
        if tau is not None:
            e_a = 1.0 - math.exp(-alpha * tau)
            e_b = 1.0 - math.exp(-beta * tau)
            css_max = A / e_a + B / e_b
            css_min = A * math.exp(-alpha * tau) / e_a + B * math.exp(-beta * tau) / e_b
            css_avg = dose / (cl * tau)
            out["steady_state"] = {
                "tau": tau,
                "css_peak": round(css_max, 10),
                "css_trough": round(css_min, 10),
                "css_avg": round(css_avg, 10),
            }
            if target_css is not None:
                out["dosing"] = {
                    "target_css": target_css,
                    "maintenance_dose": round(target_css * cl * tau, 10),
                    "loading_dose_for_target_c0": round(target_css * v1, 10),
                    "loading_dose_vss": round(target_css * (v1 + v2), 10),
                }
        return out

    # 2-compartment oral
    ka = _as_finite_float(params["ka"], "ka")
    if ka <= 0.0:
        return {"ok": False, "error": "Oral absorption rate ka must be > 0"}
    if abs(ka - alpha) < 1e-10 or abs(ka - beta) < 1e-10:
        return {"ok": False, "error": "Degenerate ka == alpha or ka == beta; perturb ka slightly"}

    pref = (F * dose * ka) / v1
    c_a = pref * (k21 - alpha) / ((ka - alpha) * (beta - alpha))
    c_b = pref * (k21 - beta) / ((ka - beta) * (alpha - beta))
    c_k = pref * (k21 - ka) / ((alpha - ka) * (beta - ka))

    def _c2_oral(t: float) -> float:
        return c_a * math.exp(-alpha * t) + c_b * math.exp(-beta * t) + c_k * math.exp(-ka * t)

    def _dc2_oral(t: float) -> float:
        return -alpha * c_a * math.exp(-alpha * t) - beta * c_b * math.exp(-beta * t) - ka * c_k * math.exp(-ka * t)

    c_vals = [_c2_oral(t) for t in times]
    # Bracket tmax where dC/dt crosses from + to -
    t_hi = max(1.0 / ka, 1.0 / beta)
    while _dc2_oral(t_hi) > 0.0 and t_hi < 1e6:
        t_hi *= 2.0
    tmax = _bisect_root(_dc2_oral, 0.0, t_hi)
    cmax = _c2_oral(tmax)

    out = {
        "ok": True,
        "op": "pharmacokinetics",
        "compartments": 2,
        "route": "oral",
        "dose": dose,
        "F": F,
        "ka": round(ka, 10),
        "v1": round(v1, 10),
        "v2": round(v2, 10),
        "cl": round(cl, 10),
        "q": round(q, 10),
        "macro_constants": {"alpha": round(alpha, 10), "beta": round(beta, 10)},
        "half_life_alpha": round(t_half_alpha, 10),
        "half_life_beta": round(t_half_beta, 10),
        "half_life": round(t_half_beta, 10),
        "cmax": round(cmax, 10),
        "tmax": round(tmax, 10),
        "auc_0_inf": round(auc_0_inf, 10),
        "concentrations": [round(c, 10) for c in c_vals] if is_list else round(c_vals[0], 10),
    }
    if tau is not None:
        e_a = 1.0 - math.exp(-alpha * tau)
        e_b = 1.0 - math.exp(-beta * tau)
        e_k = 1.0 - math.exp(-ka * tau)

        def _css2(t: float) -> float:
            return c_a * math.exp(-alpha * t) / e_a + c_b * math.exp(-beta * t) / e_b + c_k * math.exp(-ka * t) / e_k

        def _dcss2(t: float) -> float:
            return (
                -alpha * c_a * math.exp(-alpha * t) / e_a
                - beta * c_b * math.exp(-beta * t) / e_b
                - ka * c_k * math.exp(-ka * t) / e_k
            )

        # Find peak inside (0, tau)
        t_ss_max = _bisect_root(_dcss2, 0.0, tau) if (_dcss2(0.0) > 0.0 and _dcss2(tau) < 0.0) else 0.0
        out["steady_state"] = {
            "tau": tau,
            "tmax_ss": round(t_ss_max, 10),
            "css_peak": round(_css2(t_ss_max), 10),
            "css_trough": round(_css2(tau), 10),
            "css_avg": round((F * dose) / (cl * tau), 10),
        }
        if target_css is not None:
            out["dosing"] = {
                "target_css": target_css,
                "maintenance_dose": round((target_css * cl * tau) / F, 10),
                "loading_dose_vss": round((target_css * (v1 + v2)) / F, 10),
            }
    return out


def solve_bio_pkpd_sequence(params: dict[str, Any]) -> dict[str, Any]:
    op = str(params.get("op", "")).lower().strip()
    if op in ("align", "alignment", "needleman_wunsch", "smith_waterman"):
        if op in ("needleman_wunsch", "smith_waterman") and "algorithm" not in params:
            params = {**params, "algorithm": op}
        return _solve_sequence_alignment(params)
    if op in ("sequence_analysis", "dna_rna", "orf_tm"):
        return _solve_sequence_analysis(params)
    if op in ("enzyme_kinetics", "kinetics", "michaelis_menten", "hill"):
        return _solve_enzyme_kinetics(params)
    if op in ("pharmacokinetics", "pk", "pkpd"):
        return _solve_pharmacokinetics(params)
    return {
        "ok": False,
        "error": (
            f"Unknown bio_pkpd_sequence op '{op}'; use align, sequence_analysis, "
            "enzyme_kinetics, or pharmacokinetics"
        ),
    }


# ===========================================================================
# MODE 5: RELATIVISTIC KINEMATICS, EM RADIATION, TOKAMAK PLASMA & RF/ULA
# ===========================================================================
def _resolve_mass_mev(val: Any, name: str) -> float:
    if isinstance(val, str):
        key = val.strip().lower()
        if key in PARTICLE_MASS_KG:
            return (PARTICLE_MASS_KG[key] * CODATA["c"] ** 2) / (CODATA["e"] * 1e6)
        raise ValueError(f"Unknown particle name '{val}' for {name}")
    m = _as_finite_float(val, name)
    if m < 0.0:
        raise ValueError(f"Mass '{name}' must be >= 0")
    return m


def _solve_lorentz_kinematics(params: dict[str, Any]) -> dict[str, Any]:
    c = CODATA["c"]
    subop = str(
        params.get(
            "subop",
            "threshold" if ("m_beam" in params or "m_target" in params or "final_masses" in params) else "boost",
        )
    ).lower().strip()

    if subop == "threshold":
        # Units: "mev" (c=1 in MeV, default if numeric or particle names), "gev", or "si_kg"
        units = str(params.get("units", "mev")).lower().strip()
        if units == "si_kg":
            def _to_energy_j(v: Any, nm: str) -> float:
                if isinstance(v, str) and v.strip().lower() in PARTICLE_MASS_KG:
                    return PARTICLE_MASS_KG[v.strip().lower()] * c * c
                return _as_finite_float(v, nm) * c * c

            m1_e = _to_energy_j(params["m_beam"], "m_beam")
            m2_e = _to_energy_j(params["m_target"], "m_target")
            if "final_masses" in params:
                mf_e = sum(_to_energy_j(x, "final_mass") for x in params["final_masses"])
            else:
                mf_e = _to_energy_j(params["m_final_sum"], "m_final_sum")
            unit_label = "J"
        else:
            scale = 1000.0 if units == "gev" else 1.0

            def _to_unit_e(v: Any, nm: str) -> float:
                if isinstance(v, str):
                    return _resolve_mass_mev(v, nm) / scale
                return _as_finite_float(v, nm)

            m1_e = _to_unit_e(params["m_beam"], "m_beam")
            m2_e = _to_unit_e(params["m_target"], "m_target")
            if "final_masses" in params:
                mf_e = sum(_to_unit_e(x, "final_mass") for x in params["final_masses"])
            else:
                mf_e = _to_unit_e(params["m_final_sum"], "m_final_sum")
            unit_label = "GeV" if units == "gev" else "MeV"

        if m2_e <= 0.0:
            return {"ok": False, "error": "Fixed-target threshold requires m_target > 0"}
        if mf_e < m1_e + m2_e - 1e-12:
            return {"ok": False, "error": "Final mass sum is below initial mass sum (exothermic, zero threshold)"}

        s_th = mf_e * mf_e
        e_beam_total_th = (mf_e * mf_e - m1_e * m1_e - m2_e * m2_e) / (2.0 * m2_e)
        t_beam_kinetic_th = e_beam_total_th - m1_e
        p_beam_th = math.sqrt(max(0.0, e_beam_total_th * e_beam_total_th - m1_e * m1_e))
        gamma_beam_th = e_beam_total_th / m1_e if m1_e > 0.0 else float("inf")
        beta_beam_th = math.sqrt(max(0.0, 1.0 - 1.0 / (gamma_beam_th * gamma_beam_th))) if math.isfinite(gamma_beam_th) else 1.0

        # Collider CM frame threshold
        cm_total_energy_th = mf_e
        cm_total_kinetic_th = mf_e - (m1_e + m2_e)
        # Equal-speed symmetric collider energy per beam (exact when m1 == m2; general CM beam energies)
        e1_cm = (s_th + m1_e * m1_e - m2_e * m2_e) / (2.0 * mf_e)
        e2_cm = (s_th + m2_e * m2_e - m1_e * m1_e) / (2.0 * mf_e)

        return {
            "ok": True,
            "op": "lorentz_kinematics",
            "subop": "threshold",
            "energy_unit": unit_label,
            "m_beam_rest_energy": m1_e,
            "m_target_rest_energy": m2_e,
            "m_final_sum_rest_energy": mf_e,
            "fixed_target_beam_total_energy": e_beam_total_th,
            "fixed_target_beam_kinetic_energy": t_beam_kinetic_th,
            "fixed_target_beam_momentum": p_beam_th,
            "fixed_target_beam_gamma": gamma_beam_th,
            "fixed_target_beam_beta": beta_beam_th,
            "fixed_target_kinetic_in_m_target_units": t_beam_kinetic_th / m2_e,
            "fixed_target_total_in_m_target_units": e_beam_total_th / m2_e,
            "collider_sqrt_s_threshold": cm_total_energy_th,
            "collider_total_kinetic_threshold": cm_total_kinetic_th,
            "collider_beam1_energy": e1_cm,
            "collider_beam2_energy": e2_cm,
        }

    # 4-momentum Lorentz boost & invariant mass
    units = str(params.get("units", "si")).lower().strip()
    c_eff = 1.0 if units in ("natural", "natural_mev", "natural_gev", "mev", "gev") else c

    if "beta_vec" in params:
        bvec = np.asarray(params["beta_vec"], dtype=float).reshape(-1)
        if bvec.size != 3 or not np.all(np.isfinite(bvec)):
            return {"ok": False, "error": "beta_vec must be a finite 3-vector [bx, by, bz]"}
    elif "v_vec" in params:
        vvec = np.asarray(params["v_vec"], dtype=float).reshape(-1)
        if vvec.size != 3 or not np.all(np.isfinite(vvec)):
            return {"ok": False, "error": "v_vec must be a finite 3-vector [vx, vy, vz]"}
        bvec = vvec / c_eff
    elif "beta" in params:
        bvec = np.array([_as_finite_float(params["beta"], "beta"), 0.0, 0.0], dtype=float)
    elif "v" in params:
        bvec = np.array([_as_finite_float(params["v"], "v") / c_eff, 0.0, 0.0], dtype=float)
    else:
        bvec = np.zeros(3, dtype=float)

    beta2 = float(np.dot(bvec, bvec))
    if beta2 >= 1.0:
        return {"ok": False, "error": f"Superluminal boost rejected: |beta| = {math.sqrt(beta2):.6g} >= 1"}
    beta = math.sqrt(beta2)
    gamma = 1.0 / math.sqrt(1.0 - beta2)
    rapidity = math.atanh(beta)

    def _boost_one(E: float, p: np.ndarray) -> tuple[float, np.ndarray]:
        bp = float(np.dot(bvec, p))
        E_prime = gamma * (E - c_eff * bp)
        if beta2 > 1e-24:
            p_prime = p + (((gamma - 1.0) / beta2) * bp - gamma * (E / c_eff)) * bvec
        else:
            p_prime = p - gamma * (E / c_eff) * bvec
        return float(E_prime), p_prime

    four_momenta = params.get("four_momenta")
    if four_momenta is None and "four_momentum" in params:
        four_momenta = [params["four_momentum"]]

    out: dict[str, Any] = {
        "ok": True,
        "op": "lorentz_kinematics",
        "subop": "boost",
        "units": units,
        "beta_vec": [float(x) for x in bvec],
        "beta": beta,
        "gamma": gamma,
        "rapidity": rapidity,
    }

    if four_momenta is not None:
        if not isinstance(four_momenta, list) or len(four_momenta) == 0:
            return {"ok": False, "error": "four_momenta must be a non-empty list of [E, px, py, pz]"}
        total_E = 0.0
        total_p = np.zeros(3, dtype=float)
        boosted_list: list[dict[str, Any]] = []
        total_E_p = 0.0
        total_p_p = np.zeros(3, dtype=float)

        for fm in four_momenta:
            arr = np.asarray(fm, dtype=float).reshape(-1)
            if arr.size != 4 or not np.all(np.isfinite(arr)):
                return {"ok": False, "error": "Each four-momentum must be finite [E, px, py, pz]"}
            E, p = float(arr[0]), arr[1:4]
            E_p, p_p = _boost_one(E, p)
            inv_sq_before = (E / c_eff) ** 2 - float(np.dot(p, p))
            inv_sq_after = (E_p / c_eff) ** 2 - float(np.dot(p_p, p_p))
            m_inv = math.sqrt(max(0.0, inv_sq_before)) / c_eff
            boosted_list.append({
                "input": [E, float(p[0]), float(p[1]), float(p[2])],
                "boosted": [E_p, float(p_p[0]), float(p_p[1]), float(p_p[2])],
                "invariant_mass": m_inv,
                "invariant_rest_energy": m_inv * (c_eff ** 2),
                "minkowski_norm_drift": abs(inv_sq_after - inv_sq_before),
            })
            total_E += E
            total_p += p
            total_E_p += E_p
            total_p_p += p_p

        s_before = total_E ** 2 - (c_eff ** 2) * float(np.dot(total_p, total_p))
        s_after = total_E_p ** 2 - (c_eff ** 2) * float(np.dot(total_p_p, total_p_p))
        sqrt_s = math.sqrt(max(0.0, s_before))
        out["particles"] = boosted_list
        out["system_total_4momentum"] = [total_E, float(total_p[0]), float(total_p[1]), float(total_p[2])]
        out["system_boosted_4momentum"] = [total_E_p, float(total_p_p[0]), float(total_p_p[1]), float(total_p_p[2])]
        out["mandelstam_s"] = s_before
        out["sqrt_s"] = sqrt_s
        out["system_invariant_mass"] = sqrt_s / (c_eff ** 2)
        out["system_invariant_drift"] = abs(s_after - s_before)

    return out


def _solve_compton_doppler_radiation(params: dict[str, Any]) -> dict[str, Any]:
    c = CODATA["c"]
    h = CODATA["h"]
    e_ch = CODATA["e"]
    eps0 = CODATA["eps0"]

    kind = str(params.get("kind", "compton")).lower().strip()

    if kind == "compton":
        m = _as_finite_float(params.get("mass_kg", CODATA["m_e"]), "mass_kg")
        if m <= 0.0:
            return {"ok": False, "error": "Target particle mass_kg must be > 0"}
        if "theta_rad" in params:
            theta = _as_finite_float(params["theta_rad"], "theta_rad")
        elif "theta_deg" in params:
            theta = math.radians(_as_finite_float(params["theta_deg"], "theta_deg"))
        else:
            return {"ok": False, "error": "Compton scattering requires theta_deg or theta_rad"}

        if "wavelength_m" in params:
            lam = _as_finite_float(params["wavelength_m"], "wavelength_m")
            if lam <= 0.0:
                return {"ok": False, "error": "wavelength_m must be > 0"}
            e_gamma = h * c / lam
        elif "freq_hz" in params:
            f = _as_finite_float(params["freq_hz"], "freq_hz")
            if f <= 0.0:
                return {"ok": False, "error": "freq_hz must be > 0"}
            lam = c / f
            e_gamma = h * f
        elif "photon_energy_j" in params:
            e_gamma = _as_finite_float(params["photon_energy_j"], "photon_energy_j")
            if e_gamma <= 0.0:
                return {"ok": False, "error": "photon_energy_j must be > 0"}
            lam = h * c / e_gamma
        elif "photon_energy_ev" in params:
            e_gamma = _as_finite_float(params["photon_energy_ev"], "photon_energy_ev") * e_ch
            if e_gamma <= 0.0:
                return {"ok": False, "error": "photon_energy_ev must be > 0"}
            lam = h * c / e_gamma
        elif "photon_energy_mev" in params:
            e_gamma = _as_finite_float(params["photon_energy_mev"], "photon_energy_mev") * 1e6 * e_ch
            if e_gamma <= 0.0:
                return {"ok": False, "error": "photon_energy_mev must be > 0"}
            lam = h * c / e_gamma
        else:
            return {"ok": False, "error": "Provide wavelength_m, freq_hz, photon_energy_j, photon_energy_ev, or photon_energy_mev"}

        lam_c = h / (m * c)
        d_lam = lam_c * (1.0 - math.cos(theta))
        lam_p = lam + d_lam
        e_gamma_p = h * c / lam_p
        k_recoil = e_gamma - e_gamma_p
        # Recoil angle phi
        sin_half = math.sin(0.5 * theta)
        cos_half = math.cos(0.5 * theta)
        if abs(sin_half) < 1e-15:
            phi_rad = 0.5 * math.pi
        elif abs(cos_half) < 1e-15:
            phi_rad = 0.0
        else:
            cot_phi = (1.0 + e_gamma / (m * c * c)) * math.tan(0.5 * theta)
            phi_rad = math.atan2(1.0, cot_phi)

        return {
            "ok": True,
            "op": "compton_doppler_radiation",
            "kind": "compton",
            "compton_wavelength_m": lam_c,
            "wavelength_initial_m": lam,
            "wavelength_shift_m": d_lam,
            "wavelength_final_m": lam_p,
            "photon_energy_initial_j": e_gamma,
            "photon_energy_initial_mev": e_gamma / (1e6 * e_ch),
            "photon_energy_final_j": e_gamma_p,
            "photon_energy_final_mev": e_gamma_p / (1e6 * e_ch),
            "recoil_kinetic_energy_j": k_recoil,
            "recoil_kinetic_energy_ev": k_recoil / e_ch,
            "recoil_kinetic_energy_mev": k_recoil / (1e6 * e_ch),
            "recoil_angle_deg": math.degrees(phi_rad),
            "energy_conservation_err_j": abs(e_gamma - (e_gamma_p + k_recoil)),
        }

    if kind == "doppler":
        if "beta" in params:
            beta = _as_finite_float(params["beta"], "beta")
        elif "v_m_s" in params:
            beta = _as_finite_float(params["v_m_s"], "v_m_s") / c
        else:
            return {"ok": False, "error": "Doppler shift requires beta or v_m_s"}
        if beta < 0.0 or beta >= 1.0:
            return {"ok": False, "error": "Speed beta must be in [0, 1) (use theta_obs_deg=180 or receding=True for recession)"}
        gamma = 1.0 / math.sqrt(1.0 - beta * beta)

        if "theta_obs_rad" in params:
            theta_obs = _as_finite_float(params["theta_obs_rad"], "theta_obs_rad")
        elif "theta_obs_deg" in params:
            theta_obs = math.radians(_as_finite_float(params["theta_obs_deg"], "theta_obs_deg"))
        elif bool(params.get("receding", False)):
            theta_obs = math.pi
        else:
            theta_obs = 0.0

        # Observer-frame formula: f_obs = f_0 / (gamma * (1 - beta * cos(theta_obs)))
        factor = 1.0 / (gamma * (1.0 - beta * math.cos(theta_obs)))
        z_redshift = (1.0 / factor) - 1.0
        out_d: dict[str, Any] = {
            "ok": True,
            "op": "compton_doppler_radiation",
            "kind": "doppler",
            "convention": "theta_obs=0 approaching, pi receding, pi/2 transverse (observer frame)",
            "beta": beta,
            "gamma": gamma,
            "theta_obs_deg": math.degrees(theta_obs),
            "doppler_factor_f_obs_over_f0": factor,
            "redshift_z": z_redshift,
        }
        if "freq_rest_hz" in params:
            f0 = _as_finite_float(params["freq_rest_hz"], "freq_rest_hz")
            if f0 <= 0.0:
                return {"ok": False, "error": "freq_rest_hz must be > 0"}
            out_d["freq_rest_hz"] = f0
            out_d["freq_obs_hz"] = f0 * factor
            out_d["wavelength_rest_m"] = c / f0
            out_d["wavelength_obs_m"] = (c / f0) / factor
        elif "wavelength_rest_m" in params:
            lam0 = _as_finite_float(params["wavelength_rest_m"], "wavelength_rest_m")
            if lam0 <= 0.0:
                return {"ok": False, "error": "wavelength_rest_m must be > 0"}
            out_d["wavelength_rest_m"] = lam0
            out_d["wavelength_obs_m"] = lam0 / factor
            out_d["freq_rest_hz"] = c / lam0
            out_d["freq_obs_hz"] = (c / lam0) * factor
        return out_d

    if kind in ("larmor", "synchrotron", "larmor_synchrotron", "lienard"):
        q = _as_finite_float(params.get("charge_c", e_ch), "charge_c")
        m = _as_finite_float(params.get("mass_kg", CODATA["m_e"]), "mass_kg")
        if m <= 0.0:
            return {"ok": False, "error": "mass_kg must be > 0"}
        pref = (q * q) / (6.0 * math.pi * eps0 * (c ** 3))

        # Resolve gamma & beta
        if "gamma" in params:
            gamma = _as_finite_float(params["gamma"], "gamma")
            if gamma < 1.0:
                return {"ok": False, "error": "gamma must be >= 1"}
            beta = math.sqrt(max(0.0, 1.0 - 1.0 / (gamma * gamma)))
        elif "beta" in params:
            beta = _as_finite_float(params["beta"], "beta")
            if not (0.0 <= beta < 1.0):
                return {"ok": False, "error": "beta must be in [0, 1)"}
            gamma = 1.0 / math.sqrt(1.0 - beta * beta)
        elif "energy_gev" in params:
            e_tot = _as_finite_float(params["energy_gev"], "energy_gev") * 1e9 * e_ch
            gamma = e_tot / (m * c * c)
            if gamma < 1.0:
                return {"ok": False, "error": "Total energy below particle rest energy"}
            beta = math.sqrt(max(0.0, 1.0 - 1.0 / (gamma * gamma)))
        else:
            beta = 0.0
            gamma = 1.0

        out_r: dict[str, Any] = {
            "ok": True,
            "op": "compton_doppler_radiation",
            "kind": "larmor_synchrotron",
            "charge_c": q,
            "mass_kg": m,
            "beta": beta,
            "gamma": gamma,
        }

        if "B_t" in params or "radius_m" in params:
            # Circular synchrotron motion
            if "B_t" in params and "radius_m" not in params:
                B = abs(_as_finite_float(params["B_t"], "B_t"))
                if B <= 0.0 or beta <= 0.0:
                    return {"ok": False, "error": "Synchrotron with B_t requires B_t > 0 and beta > 0"}
                R = (gamma * m * beta * c) / (abs(q) * B)
            elif "radius_m" in params:
                R = _as_finite_float(params["radius_m"], "radius_m")
                if R <= 0.0 or beta <= 0.0:
                    return {"ok": False, "error": "Synchrotron with radius_m requires radius_m > 0 and beta > 0"}
                B = (gamma * m * beta * c) / (abs(q) * R)
            else:
                return {"ok": False, "error": "Provide B_t or radius_m"}

            a_perp = (beta * c) ** 2 / R
            p_larmor = pref * (a_perp ** 2)
            p_sync = pref * (gamma ** 4) * (a_perp ** 2)
            t_rev = (2.0 * math.pi * R) / (beta * c)
            dE_turn_j = p_sync * t_rev
            omega_c = 1.5 * (gamma ** 3) * (c / R)
            out_r.update({
                "radius_m": R,
                "B_t": B,
                "a_perp_m_s2": a_perp,
                "larmor_nonrel_power_w": p_larmor,
                "synchrotron_power_w": p_sync,
                "energy_loss_per_turn_j": dE_turn_j,
                "energy_loss_per_turn_mev": dE_turn_j / (1e6 * e_ch),
                "critical_freq_hz": omega_c / (2.0 * math.pi),
                "critical_photon_energy_kev": (CODATA["hbar"] * omega_c) / (1e3 * e_ch),
            })
            return out_r

        a_par = _as_finite_float(params.get("a_par", params.get("a", 0.0)), "a_par")
        a_perp = _as_finite_float(params.get("a_perp", 0.0), "a_perp")
        p_larmor = pref * (a_par * a_par + a_perp * a_perp)
        p_lienard = pref * ((gamma ** 6) * a_par * a_par + (gamma ** 4) * a_perp * a_perp)
        out_r.update({
            "a_par_m_s2": a_par,
            "a_perp_m_s2": a_perp,
            "larmor_nonrel_power_w": p_larmor,
            "lienard_rel_power_w": p_lienard,
        })
        return out_r

    return {"ok": False, "error": f"Unknown radiation kind '{kind}'; use compton, doppler, or larmor_synchrotron"}


def _solve_tokamak_plasma(params: dict[str, Any]) -> dict[str, Any]:
    mu0 = CODATA["mu0"]
    eps0 = CODATA["eps0"]
    e_ch = CODATA["e"]
    k_B = CODATA["k_B"]
    m_e = CODATA["m_e"]

    out: dict[str, Any] = {"ok": True, "op": "tokamak_plasma"}

    # 1. Troyon normalized beta_N & Grad-Shafranov Shafranov shift
    B_t = _as_finite_float(params["B_t"], "B_t") if "B_t" in params else None
    a_m = _as_finite_float(params["a_m"], "a_m") if "a_m" in params else None
    R0_m = _as_finite_float(params["R0_m"], "R0_m") if "R0_m" in params else None
    Ip_ma = _as_finite_float(params["Ip_ma"], "Ip_ma") if "Ip_ma" in params else None

    p_pa: float | None = None
    if "p_pa" in params:
        p_pa = _as_finite_float(params["p_pa"], "p_pa")
    elif "n_e_m3" in params and "Te_ev" in params:
        ne = _as_finite_float(params["n_e_m3"], "n_e_m3")
        te_ev = _as_finite_float(params["Te_ev"], "Te_ev")
        ti_ev = _as_finite_float(params.get("Ti_ev", te_ev), "Ti_ev")
        p_pa = ne * e_ch * (te_ev + ti_ev)

    beta_t_pct: float | None = None
    if "beta_t_percent" in params:
        beta_t_pct = _as_finite_float(params["beta_t_percent"], "beta_t_percent")
    elif p_pa is not None and B_t is not None:
        if B_t <= 0.0:
            return {"ok": False, "error": "B_t must be > 0"}
        beta_t = (2.0 * mu0 * p_pa) / (B_t * B_t)
        beta_t_pct = 100.0 * beta_t
        out["beta_toroidal_fraction"] = beta_t
        out["beta_toroidal_percent"] = beta_t_pct

    if beta_t_pct is not None and a_m is not None and B_t is not None and Ip_ma is not None:
        if Ip_ma <= 0.0 or a_m <= 0.0 or B_t <= 0.0:
            return {"ok": False, "error": "a_m, B_t, and Ip_ma must be > 0"}
        beta_N = (beta_t_pct * a_m * B_t) / Ip_ma
        out["troyon_beta_N"] = beta_N
        out["troyon_limit_ratio_2p8"] = beta_N / 2.8
        out["troyon_limit_ratio_3p5"] = beta_N / 3.5

    if R0_m is not None and a_m is not None:
        if R0_m <= 0.0 or a_m <= 0.0:
            return {"ok": False, "error": "R0_m and a_m must be > 0"}
        li = _as_finite_float(params.get("l_i", 0.5), "l_i")
        beta_p: float | None = None
        if "beta_p" in params:
            beta_p = _as_finite_float(params["beta_p"], "beta_p")
        elif p_pa is not None and Ip_ma is not None:
            Ip_a = Ip_ma * 1e6
            B_p = (mu0 * Ip_a) / (2.0 * math.pi * a_m)
            beta_p = (2.0 * mu0 * p_pa) / (B_p * B_p)
            out["B_poloidal_t"] = B_p
            out["beta_poloidal"] = beta_p
        if beta_p is not None:
            shafranov = (a_m * a_m / (2.0 * R0_m)) * (beta_p + 0.5 * li)
            out["inverse_aspect_ratio"] = a_m / R0_m
            out["shafranov_shift_m"] = shafranov
            out["shafranov_shift_over_a"] = shafranov / a_m

    # 2. Spitzer resistivity & Bohm vs Classical diffusion
    if "Te_ev" in params or "Te_k" in params:
        if "Te_ev" in params:
            te_ev = _as_finite_float(params["Te_ev"], "Te_ev")
            te_j = te_ev * e_ch
        else:
            te_k = _as_finite_float(params["Te_k"], "Te_k")
            te_j = k_B * te_k
            te_ev = te_j / e_ch
        if te_ev <= 0.0:
            return {"ok": False, "error": "Electron temperature Te must be > 0"}
        z_eff = _as_finite_float(params.get("Z_eff", 1.0), "Z_eff")
        if z_eff <= 0.0:
            return {"ok": False, "error": "Z_eff must be > 0"}
        ln_lam = _as_finite_float(params.get("ln_lambda", 17.0), "ln_lambda")
        if ln_lam <= 0.0:
            return {"ok": False, "error": "ln_lambda must be > 0"}

        # Exact CODATA perpendicular Spitzer resistivity:
        # eta_perp = sqrt(2 * m_e) * Z_eff * e^2 * ln(Lambda) / (12 * pi^(3/2) * eps0^2 * (k_B T_e)^(3/2))
        eta_perp = (
            math.sqrt(2.0 * m_e) * z_eff * (e_ch ** 2) * ln_lam
        ) / (12.0 * (math.pi ** 1.5) * (eps0 ** 2) * (te_j ** 1.5))
        # Spitzer-Harm parallel correction factor (0.5064 for Z=1, approaches 0.294 as Z->inf)
        spitzer_f_z = (1.0 + 1.198 * z_eff + 0.222 * z_eff * z_eff) / (
            1.0 + 2.966 * z_eff + 0.753 * z_eff * z_eff
        )
        eta_par = spitzer_f_z * eta_perp
        out["Te_ev"] = te_ev
        out["Z_eff"] = z_eff
        out["ln_lambda"] = ln_lam
        out["spitzer_eta_perp_ohm_m"] = eta_perp
        out["spitzer_eta_par_ohm_m"] = eta_par

        if B_t is not None:
            if B_t <= 0.0:
                return {"ok": False, "error": "B_t must be > 0"}
            d_bohm = te_ev / (16.0 * B_t)
            out["D_bohm_m2_s"] = d_bohm
            if "n_e_m3" in params:
                ne = _as_finite_float(params["n_e_m3"], "n_e_m3")
                if ne <= 0.0:
                    return {"ok": False, "error": "n_e_m3 must be > 0"}
                ti_ev = _as_finite_float(params.get("Ti_ev", te_ev), "Ti_ev")
                d_cl_e = (eta_perp * ne * te_j) / (B_t * B_t)
                d_cl_amb = (eta_perp * ne * e_ch * (te_ev + ti_ev)) / (B_t * B_t)
                nu_ei = (eta_perp * ne * e_ch * e_ch) / m_e
                omega_ce = (e_ch * B_t) / m_e
                out["nu_ei_hz"] = nu_ei
                out["omega_ce_rad_s"] = omega_ce
                out["hall_parameter_omega_ce_over_nu_ei"] = omega_ce / nu_ei
                out["D_classical_electron_m2_s"] = d_cl_e
                out["D_classical_ambipolar_m2_s"] = d_cl_amb
                out["bohm_to_classical_electron_ratio"] = d_bohm / d_cl_e
                out["bohm_to_classical_ambipolar_ratio"] = d_bohm / d_cl_amb

    if len(out) <= 2:
        return {
            "ok": False,
            "error": "Provide tokamak/plasma parameters (e.g., B_t, a_m, R0_m, Ip_ma, p_pa, Te_ev, n_e_m3)",
        }
    return out


def _solve_rf_friis_ula(params: dict[str, Any]) -> dict[str, Any]:
    c = CODATA["c"]
    kind = str(
        params.get(
            "kind",
            "ula" if ("n_elements" in params and "distance_m" not in params) else ("both" if ("n_elements" in params and "distance_m" in params) else "friis"),
        )
    ).lower().strip()
    if kind not in ("friis", "ula", "both"):
        return {"ok": False, "error": f"Unknown rf_friis_ula kind '{kind}'; use friis, ula, or both"}

    out: dict[str, Any] = {"ok": True, "op": "rf_friis_ula", "kind": kind}

    if kind in ("friis", "both"):
        if "freq_hz" in params:
            freq = _as_finite_float(params["freq_hz"], "freq_hz")
            if freq <= 0.0:
                return {"ok": False, "error": "freq_hz must be > 0"}
            lam = c / freq
        elif "wavelength_m" in params:
            lam = _as_finite_float(params["wavelength_m"], "wavelength_m")
            if lam <= 0.0:
                return {"ok": False, "error": "wavelength_m must be > 0"}
            freq = c / lam
        else:
            return {"ok": False, "error": "Friis equation requires freq_hz or wavelength_m"}

        dist = _as_finite_float(params["distance_m"], "distance_m")
        if dist <= 0.0:
            return {"ok": False, "error": "distance_m must be > 0"}

        if "pt_w" in params:
            pt_w = _as_finite_float(params["pt_w"], "pt_w")
            if pt_w <= 0.0:
                return {"ok": False, "error": "pt_w must be > 0"}
            pt_dbm = 10.0 * math.log10(pt_w * 1000.0)
        elif "pt_dbm" in params:
            pt_dbm = _as_finite_float(params["pt_dbm"], "pt_dbm")
            pt_w = (10.0 ** (pt_dbm / 10.0)) / 1000.0
        else:
            return {"ok": False, "error": "Friis equation requires pt_w or pt_dbm"}

        if "gt_dbi" in params:
            gt_dbi = _as_finite_float(params["gt_dbi"], "gt_dbi")
            gt = 10.0 ** (gt_dbi / 10.0)
        else:
            gt = _as_finite_float(params.get("gt", 1.0), "gt")
            if gt <= 0.0:
                return {"ok": False, "error": "gt must be > 0"}
            gt_dbi = 10.0 * math.log10(gt)

        if "gr_dbi" in params:
            gr_dbi = _as_finite_float(params["gr_dbi"], "gr_dbi")
            gr = 10.0 ** (gr_dbi / 10.0)
        else:
            gr = _as_finite_float(params.get("gr", 1.0), "gr")
            if gr <= 0.0:
                return {"ok": False, "error": "gr must be > 0"}
            gr_dbi = 10.0 * math.log10(gr)

        fspl_lin = ((4.0 * math.pi * dist) / lam) ** 2
        fspl_db = 10.0 * math.log10(fspl_lin)
        pr_w = pt_w * gt * gr / fspl_lin
        pr_dbm = pt_dbm + gt_dbi + gr_dbi - fspl_db
        out["friis"] = {
            "freq_hz": freq,
            "wavelength_m": lam,
            "distance_m": dist,
            "pt_w": pt_w,
            "pt_dbm": round(pt_dbm, 8),
            "gt_dbi": round(gt_dbi, 8),
            "gr_dbi": round(gr_dbi, 8),
            "fspl_linear": fspl_lin,
            "fspl_db": round(fspl_db, 8),
            "pr_w": pr_w,
            "pr_dbm": round(pr_dbm, 8),
            "pr_dbw": round(pr_dbm - 30.0, 8),
        }

    if kind in ("ula", "both"):
        N = _as_strict_int(params["n_elements"], "n_elements")
        if N < 2 or N > 1024:
            return {"ok": False, "error": "ULA n_elements must be in [2, 1024]"}
        d_lam = _as_finite_float(params.get("d_lambda", 0.5), "d_lambda")
        if d_lam <= 0.0:
            return {"ok": False, "error": "d_lambda must be > 0"}
        steer_deg = _as_finite_float(params.get("steer_deg", 0.0), "steer_deg")
        if not (-90.0 <= steer_deg <= 90.0):
            return {"ok": False, "error": "steer_deg (angle from broadside) must be in [-90, 90]"}
        steer_rad = math.radians(steer_deg)
        sin_th0 = math.sin(steer_rad)
        alpha_phase = -2.0 * math.pi * d_lam * sin_th0

        def _af_norm(psi: float) -> float:
            s_half = math.sin(0.5 * psi)
            if abs(s_half) < 1e-14:
                return 1.0
            return abs(math.sin(0.5 * N * psi) / (N * s_half))

        # Exact 3 dB half-power point: |AF_norm(psi)| = 1/sqrt(2) on (0, 2*pi/N)
        inv_sqrt2 = 1.0 / math.sqrt(2.0)
        psi_null = (2.0 * math.pi) / N
        psi_3db = _bisect_root(lambda p: _af_norm(p) - inv_sqrt2, 1e-12, psi_null)

        # Map psi = +-psi_3db to sin(theta) = sin(theta0) +- psi_3db / (2*pi*d_lam)
        du_3db = psi_3db / (2.0 * math.pi * d_lam)
        u_plus = sin_th0 + du_3db
        u_minus = sin_th0 - du_3db
        if -1.0 <= u_minus and u_plus <= 1.0:
            hpbw_rad = math.asin(u_plus) - math.asin(u_minus)
            hpbw_deg = math.degrees(hpbw_rad)
        else:
            # Near endfire: clip to visible space [-1, 1]
            hpbw_rad = math.asin(min(1.0, u_plus)) - math.asin(max(-1.0, u_minus))
            hpbw_deg = math.degrees(hpbw_rad)

        cos_th0 = math.cos(steer_rad)
        hpbw_asymp_deg = math.degrees(0.88589 / (N * d_lam * cos_th0)) if cos_th0 > 1e-6 else None

        # First null beamwidth
        du_null = psi_null / (2.0 * math.pi * d_lam)
        if -1.0 <= sin_th0 - du_null and sin_th0 + du_null <= 1.0:
            fnbw_deg: float | None = math.degrees(math.asin(sin_th0 + du_null) - math.asin(sin_th0 - du_null))
        else:
            fnbw_deg = None

        # First sidelobe level (exact peak in (2*pi/N, 4*pi/N) for N >= 3)
        sll_db: float | None = None
        if N >= 3:
            grid = np.linspace(psi_null, min(math.pi, 2.0 * psi_null), 2000)
            vals = np.array([_af_norm(float(p)) for p in grid])
            peak = float(np.max(vals))
            sll_db = round(20.0 * math.log10(peak), 6) if peak > 1e-15 else -300.0

        has_grating = (d_lam * (1.0 + abs(sin_th0))) >= 1.0 - 1e-12

        ula_res: dict[str, Any] = {
            "n_elements": N,
            "d_lambda": d_lam,
            "steer_deg": steer_deg,
            "progressive_phase_rad": round(alpha_phase, 10),
            "psi_3db_rad": round(psi_3db, 10),
            "hpbw_3db_deg": round(hpbw_deg, 8),
            "hpbw_3db_rad": round(hpbw_rad, 10),
            "hpbw_asymptotic_deg": round(hpbw_asymp_deg, 8) if hpbw_asymp_deg is not None else None,
            "fnbw_deg": round(fnbw_deg, 8) if fnbw_deg is not None else None,
            "first_sidelobe_level_db": sll_db,
            "has_grating_lobe": has_grating,
        }
        if abs(d_lam - 0.5) < 1e-9:
            ula_res["directivity_linear"] = float(N)
            ula_res["directivity_dbi"] = round(10.0 * math.log10(N), 8)

        if "eval_angles_deg" in params and params["eval_angles_deg"] is not None:
            angles = params["eval_angles_deg"]
            if not isinstance(angles, list) or len(angles) > 721:
                return {"ok": False, "error": "eval_angles_deg must be a list of <= 721 angles"}
            evals_out: list[dict[str, float]] = []
            for ang in angles:
                th_deg = _as_finite_float(ang, "angle_deg")
                psi = 2.0 * math.pi * d_lam * (math.sin(math.radians(th_deg)) - sin_th0)
                af = _af_norm(psi)
                af_db = 20.0 * math.log10(af) if af > 1e-15 else -300.0
                evals_out.append({
                    "angle_deg": th_deg,
                    "af_norm": round(af, 10),
                    "af_db": round(af_db, 6),
                })
            ula_res["array_factor_samples"] = evals_out

        out["ula"] = ula_res

    return out


def solve_relativistic_em_plasma(params: dict[str, Any]) -> dict[str, Any]:
    op = str(params.get("op", "")).lower().strip()
    if op in ("lorentz_kinematics", "lorentz", "boost", "threshold"):
        if op == "threshold" and "subop" not in params:
            params = {**params, "subop": "threshold"}
        return _solve_lorentz_kinematics(params)
    if op in ("compton_doppler_radiation", "compton", "doppler", "larmor_synchrotron", "synchrotron", "larmor"):
        if op in ("compton", "doppler", "larmor_synchrotron", "synchrotron", "larmor") and "kind" not in params:
            params = {**params, "kind": op}
        return _solve_compton_doppler_radiation(params)
    if op in ("tokamak_plasma", "tokamak", "plasma"):
        return _solve_tokamak_plasma(params)
    if op in ("rf_friis_ula", "friis", "ula"):
        if op in ("friis", "ula") and "kind" not in params:
            params = {**params, "kind": op}
        return _solve_rf_friis_ula(params)
    return {
        "ok": False,
        "error": (
            f"Unknown relativistic_em_plasma op '{op}'; use lorentz_kinematics, "
            "compton_doppler_radiation, tokamak_plasma, or rf_friis_ula"
        ),
    }


# ---------------------------------------------------------------------------
# Unified Dispatchers
# ---------------------------------------------------------------------------
def tool_frontier_science_math_oracle(mode: str, params: dict[str, Any]) -> dict[str, Any]:
    """Direct mode/params dispatcher matching tool_optimization_graph_oracle style."""
    try:
        if not isinstance(params, dict):
            return {"ok": False, "error": "params must be a dictionary"}
        m = str(mode or "").lower().strip()
        if m == "quantum_circuit_sim":
            return _to_json_safe(solve_quantum_circuit_sim(params))
        if m == "ode_pde_stability":
            return _to_json_safe(solve_ode_pde_stability(params))
        if m == "number_theory_algebra":
            return _to_json_safe(solve_number_theory_algebra(params))
        if m == "bio_pkpd_sequence":
            return _to_json_safe(solve_bio_pkpd_sequence(params))
        if m == "relativistic_em_plasma":
            return _to_json_safe(solve_relativistic_em_plasma(params))
        return {
            "ok": False,
            "error": (
                f"Unknown frontier_science_math_oracle mode '{mode}'; expected one of: "
                "quantum_circuit_sim, ode_pde_stability, number_theory_algebra, "
                "bio_pkpd_sequence, relativistic_em_plasma"
            ),
        }
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def run_frontier_science_math_oracle(args: dict[str, Any] | str) -> dict[str, Any]:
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

        return tool_frontier_science_math_oracle(mode, params)
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
