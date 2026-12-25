#!/usr/bin/env python3
"""Tool #50: Deterministic Quantum Circuit Simulator, Stabilizer QEC & Entanglement/Noise Channel Oracle.

100% deterministic, zero-fabrication quantum information & quantum error-correction
verification engine built purely on Python stdlib + NumPy (ZERO SciPy, ZERO SymPy,
ZERO Qiskit/PennyLane, ZERO eval/exec/compile/__import__, ZERO subprocess/shell=True,
strict qubit cap <= 12 and QAOA vertex cap <= 10 so every call runs in milliseconds,
guaranteed strict finite JSON via `json.dumps(..., allow_nan=False)` on EVERY return path).

Domains / Modes:
  1. `simulate_statevector`:
     Exact tensor-contraction statevector simulation for 1..12 qubits supporting
     `I, H, X, Y, Z, S, Sdg, T, Tdg, SX, Rx, Ry, Rz, P, U3, CNOT/CX, CZ, CY, SWAP,
     CP/CPhase, RZZ, CCX/Toffoli, CCZ` gates; returns exact computational-basis
     measurement probabilities, single-qubit Bloch vectors, arbitrary Pauli-string &
     Pauli-Hamiltonian expectation values <P>, pure-state fidelity vs target state,
     exact ASAP circuit depth, exact T-count, and exact T-depth.

  2. `entanglement_and_reduced_dm`:
     Exact bipartite partial trace rho_A = Tr_B(|psi><psi|) (or Tr_B(rho) for mixed
     density matrices), Schmidt singular values & Schmidt rank, von Neumann entanglement
     entropy S(rho_A) in bits and nats, purity Tr(rho_A^2), linear & Renyi-2 entropies,
     exact 2-qubit Wootters concurrence, Entanglement of Formation, Peres-Horodecki PPT
     negativity, and exact CHSH Bell inequality expectation (both for specified/canonical
     measurement settings and exact Horodecki analytical maximum 2*sqrt(u1+u2)).

  3. `stabilizer_qec_audit`:
     Exact GF(2) symplectic stabilizer code engine supporting built-in canonical codes
     (`[[5,1,3]]` Laflamme five-qubit, `[[7,1,3]]` Steane, `[[9,1,3]]` Shor degenerate,
     `[[3,1,1]]` bit-flip/phase-flip, `[[4,2,2]]` error-detecting) and custom Pauli
     stabilizer generators (up to 12 qubits). Verifies pairwise commutativity and sign
     consistency (-I not in S), computes exact GF(2) rank & code parameters `[[n, k, d]]`,
     extracts canonical symplectic logical operators (X_bar, Z_bar), computes exact code
     distance d, builds the complete single-qubit Pauli error syndrome lookup table, and
     verifies exact degeneracy-aware recovery (R * E in S) for all 3n single-qubit X/Y/Z
     errors plus arbitrary custom errors/syndromes.

  4. `noisy_kraus_channel`:
     Exact density-matrix Kraus evolution rho' = sum_k E_k rho E_k^dagger (1..7 qubits)
     for Depolarizing (`mixing` & `pauli_error` conventions), Amplitude Damping (T1),
     Phase Damping / Dephasing (T2 / T_phi), combined Thermal Relaxation (T1 + T2 with
     strict physical bound T2 <= 2*T1), Bit Flip, Phase Flip, Bit-Phase Flip, and custom
     Kraus operators. Verifies exact CPTP completeness ||sum E_k^dagger E_k - I||_F,
     output trace, Hermiticity, positive semidefiniteness, exact Uhlmann-Jozsa fidelity,
     trace distance, purity, von Neumann entropy, l1-coherence, and multi-step / time-grid
     decoherence decay curves.

  5. `qaoa_ising_expectation`:
     Exact QAOA / Ising Hamiltonian expectation <psi(gamma, beta)|H_C|psi(gamma, beta)>
     on arbitrary weighted graphs (2..10 vertices, 1..20 QAOA layers) for both Max-Cut
     and general transverse/longitudinal Ising models, comparing against exact exhaustive
     ground-state / Max-Cut optima, exact approximation ratio, random-guess baseline,
     optimal-state overlap probability, and optional deterministic derivative-free QAOA
     parameter optimization.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
from typing import Any, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Strict Constants, Resource Caps & Pauli Lookup Tables
# ---------------------------------------------------------------------------
ORACLE_VERSION = "1.0.0"

# Strict fail-closed resource caps (enforced BEFORE allocation or looping)
MAX_QUBITS = 12
MIN_QUBITS = 1
MAX_DM_QUBITS = 7
MAX_QAOA_VERTICES = 10
MIN_QAOA_VERTICES = 2
MAX_QAOA_LAYERS = 20
MAX_QAOA_OPT_EVALS = 240
MAX_GATES = 1024
MAX_OBSERVABLES = 128
MAX_STABILIZER_GENERATORS = 24
MAX_TEST_ERRORS = 128
MAX_DECAY_STEPS = 64
MAX_KRAUS_OPS = 64
MAX_PROB_ENTRIES = 512
MAX_STRING_LEN = 256
MAX_INPUT_STR_LEN = 4096
MAX_NESTING_DEPTH = 24
MAX_INPUT_NODES = 16_384
MAX_JSON_ARG_BYTES = 131_072
MAX_ERROR_CHARS = 480
MAX_SCALAR_ABS = 1e9

# Fundamental 2x2 gate matrices (complex128)
_SQRT2_INV = 1.0 / math.sqrt(2.0)
_I2 = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.complex128)
_X2 = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
_Y2 = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
_Z2 = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
_H2 = np.array([[_SQRT2_INV, _SQRT2_INV], [_SQRT2_INV, -_SQRT2_INV]], dtype=np.complex128)
_S2 = np.array([[1.0, 0.0], [0.0, 1.0j]], dtype=np.complex128)
_SDG2 = np.array([[1.0, 0.0], [0.0, -1.0j]], dtype=np.complex128)
_T2 = np.array([[1.0, 0.0], [0.0, complex(math.cos(math.pi / 4.0), math.sin(math.pi / 4.0))]], dtype=np.complex128)
_TDG2 = np.array([[1.0, 0.0], [0.0, complex(math.cos(math.pi / 4.0), -math.sin(math.pi / 4.0))]], dtype=np.complex128)
_SX2 = np.array([[0.5 + 0.5j, 0.5 - 0.5j], [0.5 - 0.5j, 0.5 + 0.5j]], dtype=np.complex128)
_YY4 = np.kron(_Y2, _Y2)

_PAULI_MATS: dict[str, np.ndarray] = {"I": _I2, "X": _X2, "Y": _Y2, "Z": _Z2}

_FIXED_1Q_GATES: dict[str, np.ndarray] = {
    "I": _I2,
    "H": _H2,
    "X": _X2,
    "Y": _Y2,
    "Z": _Z2,
    "S": _S2,
    "SDG": _SDG2,
    "T": _T2,
    "TDG": _TDG2,
    "SX": _SX2,
}

_CLIFFORD_CANONICAL_GATES: frozenset[str] = frozenset({
    "I", "H", "X", "Y", "Z", "S", "SDG", "SX", "CNOT", "CZ", "CY", "SWAP",
})

# Precomputed popcount lookup table for all 12-bit integers [0, 4095]
_POPCOUNT_12 = np.array([bin(i).count("1") for i in range(1 << MAX_QUBITS)], dtype=np.uint8)

# Single-qubit Pauli multiplication phase power of i (mod 4):
# Indexed by (p1, p2) where I=0 (0,0), X=1 (1,0), Z=2 (0,1), Y=3 (1,1)
# X*Y = iZ (+1), Y*X = -iZ (3), Y*Z = iX (+1), Z*Y = -iX (3), Z*X = iY (+1), X*Z = -iY (3)
_PAULI_PHASE_MOD4: dict[tuple[int, int], int] = {
    (1, 3): 1, (3, 1): 3,
    (3, 2): 1, (2, 3): 3,
    (2, 1): 1, (1, 2): 3,
}

# Canonical Stabilizer QEC Code Library
_STABILIZER_CODE_PRESETS: dict[str, dict[str, Any]] = {
    "five_qubit": {
        "name": "[[5,1,3]] Laflamme Five-Qubit Perfect Code",
        "generators": ["XZZXI", "IXZZX", "XIXZZ", "ZXIXZ"],
    },
    "steane": {
        "name": "[[7,1,3]] Steane CSS Code",
        "generators": [
            "IIIXXXX",
            "IXXIIXX",
            "XIXIXIX",
            "IIIZZZZ",
            "IZZIIZZ",
            "ZIZIZIZ",
        ],
    },
    "shor": {
        "name": "[[9,1,3]] Shor Nine-Qubit Degenerate Code",
        "generators": [
            "ZZIIIIIII",
            "IZZIIIIII",
            "IIIZZIIII",
            "IIIIZZIII",
            "IIIIIIZZI",
            "IIIIIIIZZ",
            "XXXXXXIII",
            "IIIXXXXXX",
        ],
    },
    "bit_flip_3": {
        "name": "[[3,1,1]] Three-Qubit Bit-Flip Repetition Code",
        "generators": ["ZZI", "IZZ"],
    },
    "phase_flip_3": {
        "name": "[[3,1,1]] Three-Qubit Phase-Flip Repetition Code",
        "generators": ["XXI", "IXX"],
    },
    "four_qubit_detect": {
        "name": "[[4,2,2]] Four-Qubit Error-Detecting Code",
        "generators": ["XXXX", "ZZZZ"],
    },
}

_STABILIZER_CODE_ALIASES: dict[str, str] = {
    "five_qubit": "five_qubit",
    "5_1_3": "five_qubit",
    "[[5,1,3]]": "five_qubit",
    "513": "five_qubit",
    "laflamme": "five_qubit",
    "steane": "steane",
    "7_1_3": "steane",
    "[[7,1,3]]": "steane",
    "713": "steane",
    "shor": "shor",
    "9_1_3": "shor",
    "[[9,1,3]]": "shor",
    "913": "shor",
    "bit_flip_3": "bit_flip_3",
    "bit_flip": "bit_flip_3",
    "3_1_1": "bit_flip_3",
    "[[3,1,1]]": "bit_flip_3",
    "phase_flip_3": "phase_flip_3",
    "phase_flip": "phase_flip_3",
    "four_qubit_detect": "four_qubit_detect",
    "4_2_2": "four_qubit_detect",
    "[[4,2,2]]": "four_qubit_detect",
    "422": "four_qubit_detect",
}

# Canonical QAOA Graph Presets (all <= 10 vertices)
_QAOA_GRAPH_PRESETS: dict[str, tuple[int, list[tuple[int, int, float]]]] = {
    "edge": (2, [(0, 1, 1.0)]),
    "k2": (2, [(0, 1, 1.0)]),
    "triangle": (3, [(0, 1, 1.0), (1, 2, 1.0), (0, 2, 1.0)]),
    "k3": (3, [(0, 1, 1.0), (1, 2, 1.0), (0, 2, 1.0)]),
    "square": (4, [(0, 1, 1.0), (1, 2, 1.0), (2, 3, 1.0), (3, 0, 1.0)]),
    "c4": (4, [(0, 1, 1.0), (1, 2, 1.0), (2, 3, 1.0), (3, 0, 1.0)]),
    "k4": (4, [(0, 1, 1.0), (0, 2, 1.0), (0, 3, 1.0), (1, 2, 1.0), (1, 3, 1.0), (2, 3, 1.0)]),
    "path_4": (4, [(0, 1, 1.0), (1, 2, 1.0), (2, 3, 1.0)]),
    "pentagon": (5, [(0, 1, 1.0), (1, 2, 1.0), (2, 3, 1.0), (3, 4, 1.0), (4, 0, 1.0)]),
    "c5": (5, [(0, 1, 1.0), (1, 2, 1.0), (2, 3, 1.0), (3, 4, 1.0), (4, 0, 1.0)]),
    "bowtie": (5, [(0, 1, 1.0), (1, 2, 1.0), (0, 2, 1.0), (2, 3, 1.0), (3, 4, 1.0), (2, 4, 1.0)]),
    "petersen": (
        10,
        [
            (0, 1, 1.0), (1, 2, 1.0), (2, 3, 1.0), (3, 4, 1.0), (4, 0, 1.0),
            (0, 5, 1.0), (1, 6, 1.0), (2, 7, 1.0), (3, 8, 1.0), (4, 9, 1.0),
            (5, 7, 1.0), (7, 9, 1.0), (9, 6, 1.0), (6, 8, 1.0), (8, 5, 1.0),
        ],
    ),
}


# ---------------------------------------------------------------------------
# OpenAI Function-Calling Tool Schema
# ---------------------------------------------------------------------------
OPENAI_QUANTUM_CIRCUITS_AND_QEC_ORACLE_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "quantum_circuits_and_qec_oracle",
        "description": (
            "100% deterministic, zero-fabrication Quantum Circuit Simulator, Stabilizer QEC & "
            "Entanglement/Noise Channel Oracle (pure Python stdlib + NumPy; zero SciPy/SymPy/"
            "Qiskit, zero eval/exec/shell=True, strict caps <=12 qubits, <=7 density-matrix "
            "qubits, <=10 QAOA vertices, guaranteed strict-finite JSON on every return path). "
            "Modes: "
            "`simulate_statevector` (exact 1..12-qubit statevector simulation with H, X, Y, Z, "
            "S, Sdg, T, Tdg, SX, Rx, Ry, Rz, P, U3, CNOT, CZ, CY, SWAP, CP, RZZ, CCX/Toffoli, "
            "CCZ; exact probabilities, Pauli expectations <P>, fidelity vs target, depth & T-count), "
            "`entanglement_and_reduced_dm` (exact partial trace rho_A=Tr_B(|psi><psi|), Schmidt "
            "singular values, von Neumann entropy in bits/nats, purity Tr(rho_A^2), 2-qubit "
            "Wootters concurrence, PPT negativity, and CHSH Bell inequality expectation + "
            "Horodecki maximum), "
            "`stabilizer_qec_audit` (exact GF(2) symplectic stabilizer engine for [[5,1,3]], "
            "[[7,1,3]] Steane, [[9,1,3]] Shor, or custom Pauli generators <=12 qubits: "
            "commutativity, exact [[n,k,d]] parameters, canonical logical operators, full "
            "single-qubit X/Y/Z syndrome lookup table, and degeneracy-aware recovery decoding), "
            "`noisy_kraus_channel` (exact density-matrix Kraus evolution rho'=sum E_k rho E_k^dag "
            "for Depolarizing, Amplitude Damping T1, Phase Damping T2, Thermal Relaxation T1+T2, "
            "Bit/Phase Flip, or custom Kraus ops with CPTP completeness, PSD, Uhlmann fidelity & "
            "decoherence decay curves), "
            "`qaoa_ising_expectation` (exact QAOA/Ising expectation <psi(gamma,beta)|H_C|psi> on "
            "weighted graphs <=10 vertices with exact ground-state / Max-Cut approximation ratio "
            "and optional deterministic parameter optimization)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "mode": {
                    "type": "string",
                    "enum": [
                        "simulate_statevector",
                        "entanglement_and_reduced_dm",
                        "stabilizer_qec_audit",
                        "noisy_kraus_channel",
                        "qaoa_ising_expectation",
                    ],
                    "description": "Quantum circuit, entanglement, stabilizer QEC, Kraus noise, or QAOA mode.",
                },
                "params": {
                    "type": "object",
                    "description": (
                        "Mode-specific structured parameters. "
                        "`simulate_statevector`: num_qubits (1..12), gates, initial_state, "
                        "pauli_observables, hamiltonian_terms, target_state. "
                        "`entanglement_and_reduced_dm`: num_qubits/gates/statevector/preset/density_matrix, "
                        "subsystem_a, pair, chsh_angles/chsh_vectors. "
                        "`stabilizer_qec_audit`: code (`five_qubit`/`steane`/`shor`/etc.) or generators, "
                        "test_error/test_errors/syndrome. "
                        "`noisy_kraus_channel`: channel (`depolarizing`/`amplitude_damping`/`phase_damping`/"
                        "`thermal_relaxation`/`bit_flip`/`phase_flip`/`bit_phase_flip`/`custom_kraus`), "
                        "p/gamma/lam/t/T1/T2, num_qubits (1..7), gates/statevector/density_matrix/preset, "
                        "target_qubits, decay_steps/time_points. "
                        "`qaoa_ising_expectation`: problem_type (`maxcut`/`ising`), num_vertices (2..10), "
                        "edges/graph_preset/couplings/fields, gammas, betas, optimize."
                    ),
                },
            },
            "required": ["mode", "params"],
        },
    },
}

QUANTUM_CIRCUITS_AND_QEC_ORACLE_TOOL_SCHEMA = OPENAI_QUANTUM_CIRCUITS_AND_QEC_ORACLE_TOOL_SCHEMA
TOOL_SCHEMA = OPENAI_QUANTUM_CIRCUITS_AND_QEC_ORACLE_TOOL_SCHEMA


# ---------------------------------------------------------------------------
# Fail-Closed Validation, Tree Guard & Strict Finite JSON Helpers
# ---------------------------------------------------------------------------
def _truncate_err(msg: str) -> str:
    clean = str(msg).replace("\r", " ").replace("\n", " ").strip()
    if len(clean) > MAX_ERROR_CHARS:
        return clean[:MAX_ERROR_CHARS] + "..."
    return clean


def _to_json_safe(obj: Any, _depth: int = 0) -> Any:
    """Recursively convert NumPy/Python values into strictly finite JSON-native primitives."""
    if _depth > MAX_NESTING_DEPTH:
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
    if isinstance(obj, (complex, np.complexfloating)):
        re_v = float(obj.real)
        im_v = float(obj.imag)
        if not (math.isfinite(re_v) and math.isfinite(im_v)):
            raise ValueError(f"Non-finite complex value detected: {obj!r}")
        return [0.0 if re_v == 0.0 else re_v, 0.0 if im_v == 0.0 else im_v]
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
    """Guarantee strictly finite JSON serializability (`json.dumps(..., allow_nan=False)`) on EVERY path."""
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


def _validate_input_tree(root: Any) -> None:
    """Iterative (stack-based, recursion-safe) pre-validator rejecting deep nesting, oversized
    strings, excessive node counts, or non-finite floats anywhere in input params."""
    stack: list[tuple[Any, int]] = [(root, 0)]
    nodes = 0
    while stack:
        cur, depth = stack.pop()
        nodes += 1
        if nodes > MAX_INPUT_NODES:
            raise ValueError(f"Input payload exceeds maximum node budget ({MAX_INPUT_NODES})")
        if depth > MAX_NESTING_DEPTH:
            raise ValueError(f"Input payload exceeds maximum nesting depth ({MAX_NESTING_DEPTH})")
        if isinstance(cur, float):
            if not math.isfinite(cur):
                raise ValueError(f"Non-finite floating-point value in input: {cur!r}")
        elif isinstance(cur, np.floating):
            if not math.isfinite(float(cur)):
                raise ValueError(f"Non-finite floating-point value in input: {cur!r}")
        elif isinstance(cur, str):
            if len(cur) > MAX_INPUT_STR_LEN:
                raise ValueError(f"Input string exceeds maximum length ({MAX_INPUT_STR_LEN})")
        elif isinstance(cur, dict):
            if len(cur) > 2048:
                raise ValueError("Input dict exceeds maximum key count (2048)")
            for k, v in cur.items():
                if not isinstance(k, str) or len(k) > MAX_STRING_LEN:
                    raise ValueError("Input dictionary key must be a bounded string")
                stack.append((v, depth + 1))
        elif isinstance(cur, (list, tuple)):
            if len(cur) > 4096:
                raise ValueError("Input sequence exceeds maximum length (4096)")
            for item in cur:
                stack.append((item, depth + 1))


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
        raise ValueError(f"Parameter '{name}' exceeds resource cap <= {max_val}, got {iv}")
    return iv


def _as_float(
    val: Any,
    name: str,
    *,
    default: float | None = None,
    min_val: float | None = None,
    max_val: float | None = None,
    strictly_positive: bool = False,
    non_negative: bool = False,
) -> float:
    if val is None:
        if default is not None:
            return default
        raise ValueError(f"Missing required numeric parameter '{name}'")
    if isinstance(val, bool):
        raise ValueError(f"Parameter '{name}' must be a finite number, not bool")
    if not isinstance(val, (int, float, np.integer, np.floating)):
        raise ValueError(f"Parameter '{name}' must be a finite number, got {type(val).__name__}")
    fv = float(val)
    if not math.isfinite(fv):
        raise ValueError(f"Parameter '{name}' must be finite (got {val!r})")
    if abs(fv) > MAX_SCALAR_ABS and (max_val is None or abs(fv) > max(abs(max_val), MAX_SCALAR_ABS)):
        raise ValueError(f"Parameter '{name}' magnitude exceeds safe numerical bound ({MAX_SCALAR_ABS:g})")
    if strictly_positive and fv <= 0.0:
        raise ValueError(f"Parameter '{name}' must be strictly > 0, got {fv}")
    if non_negative and fv < 0.0:
        raise ValueError(f"Parameter '{name}' must be >= 0, got {fv}")
    if min_val is not None and fv < min_val:
        raise ValueError(f"Parameter '{name}' must be >= {min_val}, got {fv}")
    if max_val is not None and fv > max_val:
        raise ValueError(f"Parameter '{name}' must be <= {max_val}, got {fv}")
    return fv


def _pick(params: dict[str, Any], *keys: str, default: Any = None) -> Any:
    for key in keys:
        if key in params and params[key] is not None:
            return params[key]
    return default


def _parse_complex(val: Any, name: str) -> complex:
    if isinstance(val, bool):
        raise ValueError(f"Complex amplitude '{name}' cannot be bool")
    if isinstance(val, (int, float, np.integer, np.floating)):
        fv = float(val)
        if not math.isfinite(fv) or abs(fv) > MAX_SCALAR_ABS:
            raise ValueError(f"Complex amplitude '{name}' must be finite and bounded")
        return complex(fv, 0.0)
    if isinstance(val, (complex, np.complexfloating)):
        re_v, im_v = float(val.real), float(val.imag)
        if not (math.isfinite(re_v) and math.isfinite(im_v)) or max(abs(re_v), abs(im_v)) > MAX_SCALAR_ABS:
            raise ValueError(f"Complex amplitude '{name}' must be finite and bounded")
        return complex(re_v, im_v)
    if isinstance(val, (list, tuple)) and len(val) == 2:
        re_v = _as_float(val[0], f"{name}[0]")
        im_v = _as_float(val[1], f"{name}[1]")
        return complex(re_v, im_v)
    if isinstance(val, dict):
        re_raw = _pick(val, "re", "real")
        im_raw = _pick(val, "im", "imag", default=0.0)
        if re_raw is None:
            raise ValueError(f"Complex dict '{name}' must include 're' or 'real'")
        re_v = _as_float(re_raw, f"{name}.re")
        im_v = _as_float(im_raw, f"{name}.im")
        return complex(re_v, im_v)
    raise ValueError(f"Invalid complex value for '{name}': expected number, [re, im], or {{re, im}}")


def _validate_common_hazard_keys(params: dict[str, Any], *, max_qubits: int = MAX_QUBITS) -> None:
    """Reject adversarial resource-exhaustion and bool-as-int hazard keys BEFORE work begins."""
    for key, cap in (
        ("num_qubits", max_qubits),
        ("n_qubits", max_qubits),
        ("n", max_qubits),
        ("num_vertices", MAX_QAOA_VERTICES),
        ("steps", MAX_DECAY_STEPS),
        ("decay_steps", MAX_DECAY_STEPS),
        ("layers", MAX_QAOA_LAYERS),
        ("num_layers", MAX_QAOA_LAYERS),
        ("depth", MAX_GATES),
        ("top_k", MAX_PROB_ENTRIES),
        ("dim", 1 << max_qubits),
        ("max_iters", MAX_QAOA_OPT_EVALS),
        ("max_evals", MAX_QAOA_OPT_EVALS),
    ):
        if key in params and params[key] is not None:
            _as_int(params[key], key, min_val=1, max_val=cap)
    # Guard `qubits` when supplied as an integer (also allow list of qubit indices where valid)
    if "qubits" in params and params["qubits"] is not None:
        qv = params["qubits"]
        if isinstance(qv, bool):
            raise ValueError("Parameter 'qubits' cannot be a boolean")
        if isinstance(qv, (int, float, np.integer, np.floating)):
            _as_int(qv, "qubits", min_val=1, max_val=max_qubits)
    # Guard `vertices` when supplied as an integer or invalid scalar
    if "vertices" in params and params["vertices"] is not None:
        vv = params["vertices"]
        if isinstance(vv, bool):
            raise ValueError("Parameter 'vertices' cannot be a boolean")
        if isinstance(vv, (int, float, np.integer, np.floating)):
            _as_int(vv, "vertices", min_val=MIN_QAOA_VERTICES, max_val=MAX_QAOA_VERTICES)
    # Guard commonly injected bool-as-int fuzzer keys
    for bool_banned in ("q", "k", "f", "threshold", "timeout", "timeout_sec", "repeats", "warmup"):
        if bool_banned in params and isinstance(params[bool_banned], bool):
            raise ValueError(f"Parameter '{bool_banned}' cannot be a boolean")
    if "op" in params and params["op"] is not None and not isinstance(params["op"], str):
        raise ValueError(f"Parameter 'op' must be a string, got {type(params['op']).__name__}")


def _serialize_complex_matrix(mat: np.ndarray) -> list[list[list[float]]]:
    rows, cols = mat.shape
    out: list[list[list[float]]] = []
    for r in range(rows):
        row_out: list[list[float]] = []
        for c in range(cols):
            z = mat[r, c]
            re_v = float(z.real)
            im_v = float(z.imag)
            row_out.append([0.0 if abs(re_v) < 1e-16 else re_v, 0.0 if abs(im_v) < 1e-16 else im_v])
        out.append(row_out)
    return out


def _serialize_statevector(psi: np.ndarray) -> list[list[float]]:
    out: list[list[float]] = []
    for z in psi:
        re_v = float(z.real)
        im_v = float(z.imag)
        out.append([0.0 if abs(re_v) < 1e-16 else re_v, 0.0 if abs(im_v) < 1e-16 else im_v])
    return out


# ---------------------------------------------------------------------------
# Core Quantum State, Gate & Operator Primitives (Pure NumPy, O(2^n))
# ---------------------------------------------------------------------------
def _rx_mat(theta: float) -> np.ndarray:
    c = math.cos(0.5 * theta)
    s = math.sin(0.5 * theta)
    return np.array([[c, -1.0j * s], [-1.0j * s, c]], dtype=np.complex128)


def _ry_mat(theta: float) -> np.ndarray:
    c = math.cos(0.5 * theta)
    s = math.sin(0.5 * theta)
    return np.array([[c, -s], [s, c]], dtype=np.complex128)


def _rz_mat(theta: float) -> np.ndarray:
    half = 0.5 * theta
    return np.array(
        [[complex(math.cos(half), -math.sin(half)), 0.0], [0.0, complex(math.cos(half), math.sin(half))]],
        dtype=np.complex128,
    )


def _phase_mat(phi: float) -> np.ndarray:
    return np.array([[1.0, 0.0], [0.0, complex(math.cos(phi), math.sin(phi))]], dtype=np.complex128)


def _u3_mat(theta: float, phi: float, lam: float) -> np.ndarray:
    c = math.cos(0.5 * theta)
    s = math.sin(0.5 * theta)
    e_lam = complex(math.cos(lam), math.sin(lam))
    e_phi = complex(math.cos(phi), math.sin(phi))
    e_pl = complex(math.cos(phi + lam), math.sin(phi + lam))
    return np.array([[c, -e_lam * s], [e_phi * s, e_pl * c]], dtype=np.complex128)


def _apply_1q_state(psi_t: np.ndarray, mat: np.ndarray, target: int) -> np.ndarray:
    """Apply 2x2 unitary `mat` to qubit axis `target` of shape-(2,)*n state tensor."""
    res = np.tensordot(mat, psi_t, axes=([1], [target]))
    return np.moveaxis(res, 0, target)


def _apply_cnot_state(psi_t: np.ndarray, control: int, target: int) -> np.ndarray:
    out = psi_t.copy()
    n = out.ndim
    idx0: list[Any] = [slice(None)] * n
    idx1: list[Any] = [slice(None)] * n
    idx0[control] = 1
    idx1[control] = 1
    idx0[target] = 0
    idx1[target] = 1
    t0 = tuple(idx0)
    t1 = tuple(idx1)
    tmp = out[t0].copy()
    out[t0] = out[t1]
    out[t1] = tmp
    return out


def _apply_cz_state(psi_t: np.ndarray, control: int, target: int) -> np.ndarray:
    out = psi_t.copy()
    idx: list[Any] = [slice(None)] * out.ndim
    idx[control] = 1
    idx[target] = 1
    out[tuple(idx)] *= -1.0
    return out


def _apply_cy_state(psi_t: np.ndarray, control: int, target: int) -> np.ndarray:
    out = psi_t.copy()
    n = out.ndim
    idx0: list[Any] = [slice(None)] * n
    idx1: list[Any] = [slice(None)] * n
    idx0[control] = 1
    idx1[control] = 1
    idx0[target] = 0
    idx1[target] = 1
    t0, t1 = tuple(idx0), tuple(idx1)
    a0 = out[t0].copy()
    a1 = out[t1].copy()
    out[t0] = -1.0j * a1
    out[t1] = 1.0j * a0
    return out


def _apply_cp_state(psi_t: np.ndarray, control: int, target: int, phi: float) -> np.ndarray:
    out = psi_t.copy()
    idx: list[Any] = [slice(None)] * out.ndim
    idx[control] = 1
    idx[target] = 1
    out[tuple(idx)] *= complex(math.cos(phi), math.sin(phi))
    return out


def _apply_swap_state(psi_t: np.ndarray, q0: int, q1: int) -> np.ndarray:
    return np.ascontiguousarray(np.swapaxes(psi_t, q0, q1))


def _apply_rzz_state(psi_t: np.ndarray, q0: int, q1: int, theta: float) -> np.ndarray:
    """Apply exp(-i * (theta/2) * Z_q0 Z_q1)."""
    out = psi_t.copy()
    n = out.ndim
    p_same = complex(math.cos(0.5 * theta), -math.sin(0.5 * theta))
    p_diff = complex(math.cos(0.5 * theta), math.sin(0.5 * theta))
    for b0 in (0, 1):
        for b1 in (0, 1):
            idx: list[Any] = [slice(None)] * n
            idx[q0] = b0
            idx[q1] = b1
            out[tuple(idx)] *= p_same if b0 == b1 else p_diff
    return out


def _apply_ccx_state(psi_t: np.ndarray, c0: int, c1: int, target: int) -> np.ndarray:
    out = psi_t.copy()
    n = out.ndim
    idx0: list[Any] = [slice(None)] * n
    idx1: list[Any] = [slice(None)] * n
    idx0[c0] = 1
    idx0[c1] = 1
    idx0[target] = 0
    idx1[c0] = 1
    idx1[c1] = 1
    idx1[target] = 1
    t0, t1 = tuple(idx0), tuple(idx1)
    tmp = out[t0].copy()
    out[t0] = out[t1]
    out[t1] = tmp
    return out


def _apply_ccz_state(psi_t: np.ndarray, q0: int, q1: int, q2: int) -> np.ndarray:
    out = psi_t.copy()
    idx: list[Any] = [slice(None)] * out.ndim
    idx[q0] = 1
    idx[q1] = 1
    idx[q2] = 1
    out[tuple(idx)] *= -1.0
    return out


def _canonical_gate_name(raw: str) -> str:
    s = raw.strip().upper().replace("-", "_").replace(" ", "_")
    alias_map = {
        "ID": "I",
        "IDENTITY": "I",
        "HADAMARD": "H",
        "PAULI_X": "X",
        "NOT": "X",
        "PAULI_Y": "Y",
        "PAULI_Z": "Z",
        "S_DG": "SDG",
        "S_DAG": "SDG",
        "SDAG": "SDG",
        "S_DAGGER": "SDG",
        "T_DG": "TDG",
        "T_DAG": "TDG",
        "TDAG": "TDG",
        "T_DAGGER": "TDG",
        "SQRTX": "SX",
        "SQRT_X": "SX",
        "PHASE": "P",
        "U": "U3",
        "CX": "CNOT",
        "CPHASE": "CP",
        "CRZ_PHASE": "CP",
        "TOFFOLI": "CCX",
        "CCNOT": "CCX",
    }
    return alias_map.get(s, s)


def _extract_distinct_qubits(qubits: Sequence[int], n: int, expected: int, gate_name: str, idx: int) -> list[int]:
    if len(qubits) != expected:
        raise ValueError(f"Gate #{idx} ({gate_name}) requires exactly {expected} qubit(s), got {len(qubits)}")
    out: list[int] = []
    for q in qubits:
        qi = _as_int(q, f"gates[{idx}].qubit", min_val=0, max_val=n - 1)
        out.append(qi)
    if len(set(out)) != expected:
        raise ValueError(f"Gate #{idx} ({gate_name}) qubits must be distinct, got {out}")
    return out


def _parse_gate_spec(gate_spec: Any, n: int, idx: int) -> tuple[str, list[int], list[float]]:
    """Parse a gate dict into `(canonical_name, qubits, angles)`."""
    if not isinstance(gate_spec, dict):
        raise ValueError(f"gates[{idx}] must be an object/dict, got {type(gate_spec).__name__}")
    raw_name = _pick(gate_spec, "gate", "name", "op", "type")
    gname = _canonical_gate_name(_as_str(raw_name, f"gates[{idx}].gate"))

    raw_params = gate_spec.get("params")
    if raw_params is not None and not isinstance(raw_params, (list, tuple)):
        raise ValueError(f"gates[{idx}].params must be a list of numbers")

    # 1-qubit fixed gates
    if gname in _FIXED_1Q_GATES:
        if "qubits" in gate_spec and gate_spec["qubits"] is not None:
            qlist = gate_spec["qubits"]
            if not isinstance(qlist, (list, tuple)):
                raise ValueError(f"gates[{idx}].qubits must be a list")
            qs = _extract_distinct_qubits(qlist, n, 1, gname, idx)
        else:
            q = _pick(gate_spec, "target", "qubit", "q")
            if q is None:
                raise ValueError(f"gates[{idx}] ({gname}) missing target/qubit index")
            qs = _extract_distinct_qubits([q], n, 1, gname, idx)
        return gname, qs, []

    # 1-qubit single-angle gates
    if gname in ("RX", "RY", "RZ", "P"):
        if "qubits" in gate_spec and gate_spec["qubits"] is not None:
            qlist = gate_spec["qubits"]
            if not isinstance(qlist, (list, tuple)):
                raise ValueError(f"gates[{idx}].qubits must be a list")
            qs = _extract_distinct_qubits(qlist, n, 1, gname, idx)
        else:
            q = _pick(gate_spec, "target", "qubit", "q")
            if q is None:
                raise ValueError(f"gates[{idx}] ({gname}) missing target/qubit index")
            qs = _extract_distinct_qubits([q], n, 1, gname, idx)
        ang_raw = _pick(gate_spec, "theta", "angle", "phi")
        if ang_raw is None and raw_params is not None and len(raw_params) == 1:
            ang_raw = raw_params[0]
        ang = _as_float(ang_raw, f"gates[{idx}].theta")
        return gname, qs, [ang]

    # U3(theta, phi, lam)
    if gname == "U3":
        if "qubits" in gate_spec and gate_spec["qubits"] is not None:
            qlist = gate_spec["qubits"]
            if not isinstance(qlist, (list, tuple)):
                raise ValueError(f"gates[{idx}].qubits must be a list")
            qs = _extract_distinct_qubits(qlist, n, 1, gname, idx)
        else:
            q = _pick(gate_spec, "target", "qubit", "q")
            if q is None:
                raise ValueError(f"gates[{idx}] (U3) missing target/qubit index")
            qs = _extract_distinct_qubits([q], n, 1, gname, idx)
        if raw_params is not None:
            if len(raw_params) != 3:
                raise ValueError(f"gates[{idx}] (U3) params must have 3 angles [theta, phi, lam]")
            theta = _as_float(raw_params[0], f"gates[{idx}].params[0]")
            phi = _as_float(raw_params[1], f"gates[{idx}].params[1]")
            lam = _as_float(raw_params[2], f"gates[{idx}].params[2]")
        else:
            theta = _as_float(_pick(gate_spec, "theta"), f"gates[{idx}].theta")
            phi = _as_float(_pick(gate_spec, "phi", default=0.0), f"gates[{idx}].phi")
            lam = _as_float(_pick(gate_spec, "lam", "lambda", "lambd", default=0.0), f"gates[{idx}].lam")
        return gname, qs, [theta, phi, lam]

    # 2-qubit gates
    if gname in ("CNOT", "CZ", "CY", "SWAP", "CP", "RZZ"):
        if "qubits" in gate_spec and gate_spec["qubits"] is not None:
            qlist = gate_spec["qubits"]
            if not isinstance(qlist, (list, tuple)):
                raise ValueError(f"gates[{idx}].qubits must be a list")
            qs = _extract_distinct_qubits(qlist, n, 2, gname, idx)
        else:
            c = _pick(gate_spec, "control", "q0", "q1", "src")
            t = _pick(gate_spec, "target", "q2", "dst")
            if c is None or t is None:
                if "q0" in gate_spec and "q1" in gate_spec:
                    c, t = gate_spec["q0"], gate_spec["q1"]
                else:
                    raise ValueError(f"gates[{idx}] ({gname}) requires 'control'/'target' or 'qubits': [q0, q1]")
            qs = _extract_distinct_qubits([c, t], n, 2, gname, idx)
        angles: list[float] = []
        if gname in ("CP", "RZZ"):
            ang_raw = _pick(gate_spec, "theta", "phi", "angle")
            if ang_raw is None and raw_params is not None and len(raw_params) == 1:
                ang_raw = raw_params[0]
            angles = [_as_float(ang_raw, f"gates[{idx}].theta")]
        return gname, qs, angles

    # 3-qubit gates
    if gname in ("CCX", "CCZ"):
        if "qubits" in gate_spec and gate_spec["qubits"] is not None:
            qlist = gate_spec["qubits"]
            if not isinstance(qlist, (list, tuple)):
                raise ValueError(f"gates[{idx}].qubits must be a list")
            qs = _extract_distinct_qubits(qlist, n, 3, gname, idx)
        elif "controls" in gate_spec and gate_spec["controls"] is not None:
            ctrls = gate_spec["controls"]
            if not isinstance(ctrls, (list, tuple)) or len(ctrls) != 2:
                raise ValueError(f"gates[{idx}] ({gname}) 'controls' must be a list of 2 distinct qubits")
            t = _pick(gate_spec, "target", "q2")
            if t is None:
                raise ValueError(f"gates[{idx}] ({gname}) missing 'target'")
            qs = _extract_distinct_qubits([ctrls[0], ctrls[1], t], n, 3, gname, idx)
        else:
            c0 = _pick(gate_spec, "control1", "control0", "c0", "c1")
            c1 = _pick(gate_spec, "control2", "c2")
            t = _pick(gate_spec, "target", "t")
            if c0 is None or c1 is None or t is None:
                raise ValueError(
                    f"gates[{idx}] ({gname}) requires 'controls': [c0, c1] + 'target', or 'qubits': [c0, c1, t]"
                )
            qs = _extract_distinct_qubits([c0, c1, t], n, 3, gname, idx)
        return gname, qs, []

    raise ValueError(
        f"Unsupported gate '{gname}' at gates[{idx}]; supported gates: "
        "I, H, X, Y, Z, S, Sdg, T, Tdg, SX, Rx, Ry, Rz, P, U3, CNOT, CZ, CY, SWAP, CP, RZZ, CCX/Toffoli, CCZ"
    )


def _preset_statevector(preset: str, num_qubits: int | None) -> tuple[np.ndarray, int]:
    key = preset.strip().lower().replace("-", "_").replace(" ", "_")
    if key in ("bell", "bell_phi_plus", "phi_plus", "phi+"):
        n = 2 if num_qubits is None else num_qubits
        if n != 2:
            raise ValueError(f"Preset '{preset}' requires num_qubits == 2, got {n}")
        psi = np.zeros(4, dtype=np.complex128)
        psi[0] = _SQRT2_INV
        psi[3] = _SQRT2_INV
        return psi, 2
    if key in ("bell_phi_minus", "phi_minus", "phi-"):
        n = 2 if num_qubits is None else num_qubits
        if n != 2:
            raise ValueError(f"Preset '{preset}' requires num_qubits == 2, got {n}")
        psi = np.zeros(4, dtype=np.complex128)
        psi[0] = _SQRT2_INV
        psi[3] = -_SQRT2_INV
        return psi, 2
    if key in ("bell_psi_plus", "psi_plus", "psi+"):
        n = 2 if num_qubits is None else num_qubits
        if n != 2:
            raise ValueError(f"Preset '{preset}' requires num_qubits == 2, got {n}")
        psi = np.zeros(4, dtype=np.complex128)
        psi[1] = _SQRT2_INV
        psi[2] = _SQRT2_INV
        return psi, 2
    if key in ("bell_psi_minus", "psi_minus", "psi-", "singlet"):
        n = 2 if num_qubits is None else num_qubits
        if n != 2:
            raise ValueError(f"Preset '{preset}' requires num_qubits == 2, got {n}")
        psi = np.zeros(4, dtype=np.complex128)
        psi[1] = _SQRT2_INV
        psi[2] = -_SQRT2_INV
        return psi, 2
    if key == "ghz":
        n = 3 if num_qubits is None else num_qubits
        if n < 2 or n > MAX_QUBITS:
            raise ValueError(f"Preset 'ghz' requires 2 <= num_qubits <= {MAX_QUBITS}, got {n}")
        psi = np.zeros(1 << n, dtype=np.complex128)
        psi[0] = _SQRT2_INV
        psi[-1] = _SQRT2_INV
        return psi, n
    if key in ("w", "w_state"):
        n = 3 if num_qubits is None else num_qubits
        if n < 2 or n > MAX_QUBITS:
            raise ValueError(f"Preset 'w_state' requires 2 <= num_qubits <= {MAX_QUBITS}, got {n}")
        psi = np.zeros(1 << n, dtype=np.complex128)
        amp = 1.0 / math.sqrt(float(n))
        for q in range(n):
            psi[1 << (n - 1 - q)] = amp
        return psi, n
    if key in ("zero", "0", "product_zero", "ground"):
        n = 1 if num_qubits is None else num_qubits
        psi = np.zeros(1 << n, dtype=np.complex128)
        psi[0] = 1.0
        return psi, n
    if key in ("one", "1", "excited"):
        n = 1 if num_qubits is None else num_qubits
        psi = np.zeros(1 << n, dtype=np.complex128)
        psi[-1] = 1.0
        return psi, n
    if key in ("plus", "+", "product_plus", "uniform"):
        n = 1 if num_qubits is None else num_qubits
        psi = np.full(1 << n, 1.0 / math.sqrt(float(1 << n)), dtype=np.complex128)
        return psi, n
    if key in ("minus", "-"):
        n = 1 if num_qubits is None else num_qubits
        psi_1 = np.array([_SQRT2_INV, -_SQRT2_INV], dtype=np.complex128)
        psi = psi_1
        for _ in range(n - 1):
            psi = np.kron(psi, psi_1)
        return psi, n
    if key in ("plus_i", "+i", "i"):
        n = 1 if num_qubits is None else num_qubits
        psi_1 = np.array([_SQRT2_INV, 1.0j * _SQRT2_INV], dtype=np.complex128)
        psi = psi_1
        for _ in range(n - 1):
            psi = np.kron(psi, psi_1)
        return psi, n
    if key in ("minus_i", "-i"):
        n = 1 if num_qubits is None else num_qubits
        psi_1 = np.array([_SQRT2_INV, -1.0j * _SQRT2_INV], dtype=np.complex128)
        psi = psi_1
        for _ in range(n - 1):
            psi = np.kron(psi, psi_1)
        return psi, n
    raise ValueError(
        f"Unknown state preset '{preset}'; supported: zero, one, plus, minus, plus_i, minus_i, "
        "bell_phi_plus, bell_phi_minus, bell_psi_plus, bell_psi_minus, ghz, w_state"
    )


def _parse_statevector(
    val: Any,
    num_qubits: int | None,
    name: str,
    *,
    max_qubits: int = MAX_QUBITS,
) -> tuple[np.ndarray, int]:
    """Parse a bitstring, preset name, or explicit complex amplitude vector into a unit statevector."""
    if isinstance(val, str):
        s = val.strip()
        if not s:
            raise ValueError(f"Parameter '{name}' cannot be empty")
        if all(ch in ("0", "1") for ch in s):
            n = len(s)
            if n < MIN_QUBITS or n > max_qubits:
                raise ValueError(f"Bitstring '{name}' length {n} outside [1, {max_qubits}]")
            if num_qubits is not None and num_qubits != n:
                raise ValueError(f"Bitstring '{name}' length {n} does not match num_qubits={num_qubits}")
            psi = np.zeros(1 << n, dtype=np.complex128)
            psi[int(s, 2)] = 1.0
            return psi, n
        return _preset_statevector(s, num_qubits)

    if not isinstance(val, (list, tuple)):
        raise ValueError(f"Parameter '{name}' must be a bitstring, preset string, or amplitude list")
    dim = len(val)
    if dim < 2 or (dim & (dim - 1)) != 0:
        raise ValueError(f"Statevector '{name}' length must be a power of 2 >= 2, got {dim}")
    n = int(round(math.log2(dim)))
    if n < MIN_QUBITS or n > max_qubits:
        raise ValueError(f"Statevector '{name}' qubit count {n} exceeds cap <= {max_qubits}")
    if num_qubits is not None and num_qubits != n:
        raise ValueError(f"Statevector '{name}' has {n} qubits (len={dim}), expected num_qubits={num_qubits}")

    psi = np.empty(dim, dtype=np.complex128)
    for i, item in enumerate(val):
        psi[i] = _parse_complex(item, f"{name}[{i}]")
    norm = float(np.linalg.norm(psi))
    if not math.isfinite(norm) or norm < 1e-12:
        raise ValueError(f"Statevector '{name}' has zero or non-finite norm")
    if abs(norm - 1.0) > 1e-5:
        raise ValueError(f"Statevector '{name}' must be normalized (||psi||_2={norm:.8g}, expected 1.0)")
    psi = psi / norm
    return psi, n


def _parse_density_matrix(val: Any, num_qubits: int | None, name: str) -> tuple[np.ndarray, int]:
    """Parse and strictly validate a Hermitian PSD trace-1 density matrix (1..MAX_DM_QUBITS)."""
    if not isinstance(val, (list, tuple)) or len(val) < 2:
        raise ValueError(f"Parameter '{name}' must be a 2D square matrix of size 2^n x 2^n")
    dim = len(val)
    if (dim & (dim - 1)) != 0:
        raise ValueError(f"Density matrix '{name}' dimension must be a power of 2, got {dim}")
    n = int(round(math.log2(dim)))
    if n < MIN_QUBITS or n > MAX_DM_QUBITS:
        raise ValueError(f"Density matrix '{name}' qubit count {n} exceeds cap <= {MAX_DM_QUBITS}")
    if num_qubits is not None and num_qubits != n:
        raise ValueError(f"Density matrix '{name}' has {n} qubits (dim={dim}), expected num_qubits={num_qubits}")

    rho = np.empty((dim, dim), dtype=np.complex128)
    for r, row in enumerate(val):
        if not isinstance(row, (list, tuple)) or len(row) != dim:
            raise ValueError(f"Density matrix '{name}' row {r} must have length {dim}")
        for c, entry in enumerate(row):
            rho[r, c] = _parse_complex(entry, f"{name}[{r}][{c}]")

    herm_err = float(np.linalg.norm(rho - rho.conj().T, ord="fro"))
    if herm_err > 1e-6:
        raise ValueError(f"Density matrix '{name}' is not Hermitian (||rho - rho^dag||_F={herm_err:.3e})")
    rho = 0.5 * (rho + rho.conj().T)

    tr = complex(np.trace(rho))
    if abs(tr.imag) > 1e-8 or abs(tr.real - 1.0) > 1e-5:
        raise ValueError(f"Density matrix '{name}' must have trace 1 (got {tr.real:.8g}+{tr.imag:.2e}j)")

    evals = np.linalg.eigvalsh(rho)
    min_ev = float(evals[0])
    if min_ev < -1e-6:
        raise ValueError(f"Density matrix '{name}' is not positive semidefinite (min eigenvalue={min_ev:.3e})")
    return rho, n


def _simulate_circuit_core(
    num_qubits: int,
    gates_raw: Any,
    initial_psi: np.ndarray | None = None,
) -> dict[str, Any]:
    """Run exact O(2^n) tensor statevector circuit simulation and compute circuit metrics."""
    if gates_raw is None:
        gates_list: list[Any] = []
    elif isinstance(gates_raw, (list, tuple)):
        gates_list = list(gates_raw)
    else:
        raise ValueError(f"Parameter 'gates' must be a list of gate objects, got {type(gates_raw).__name__}")
    if len(gates_list) > MAX_GATES:
        raise ValueError(f"Circuit exceeds maximum gate count ({MAX_GATES}), got {len(gates_list)}")

    if initial_psi is None:
        psi = np.zeros(1 << num_qubits, dtype=np.complex128)
        psi[0] = 1.0
    else:
        psi = initial_psi.astype(np.complex128, copy=True)

    psi_t = psi.reshape((2,) * num_qubits)

    avail_layer = [0] * num_qubits
    t_layer = [0] * num_qubits
    gate_counts: dict[str, int] = {}
    t_count = 0
    toffoli_count = 0
    two_q_count = 0
    three_q_count = 0
    is_clifford = True

    for idx, gspec in enumerate(gates_list):
        gname, qs, angles = _parse_gate_spec(gspec, num_qubits, idx)
        gate_counts[gname] = gate_counts.get(gname, 0) + 1
        if gname not in _CLIFFORD_CANONICAL_GATES:
            is_clifford = False

        # ASAP depth schedule
        layer = 1 + max(avail_layer[q] for q in qs)
        for q in qs:
            avail_layer[q] = layer

        # Exact T-depth DAG tracking
        sync_t = max(t_layer[q] for q in qs)
        if gname in ("T", "TDG"):
            t_count += 1
            t_layer[qs[0]] = sync_t + 1
        else:
            for q in qs:
                t_layer[q] = sync_t

        # Exact unitary state evolution
        if gname in _FIXED_1Q_GATES:
            if gname != "I":
                psi_t = _apply_1q_state(psi_t, _FIXED_1Q_GATES[gname], qs[0])
        elif gname == "RX":
            psi_t = _apply_1q_state(psi_t, _rx_mat(angles[0]), qs[0])
        elif gname == "RY":
            psi_t = _apply_1q_state(psi_t, _ry_mat(angles[0]), qs[0])
        elif gname == "RZ":
            psi_t = _apply_1q_state(psi_t, _rz_mat(angles[0]), qs[0])
        elif gname == "P":
            psi_t = _apply_1q_state(psi_t, _phase_mat(angles[0]), qs[0])
        elif gname == "U3":
            psi_t = _apply_1q_state(psi_t, _u3_mat(angles[0], angles[1], angles[2]), qs[0])
        elif gname == "CNOT":
            two_q_count += 1
            psi_t = _apply_cnot_state(psi_t, qs[0], qs[1])
        elif gname == "CZ":
            two_q_count += 1
            psi_t = _apply_cz_state(psi_t, qs[0], qs[1])
        elif gname == "CY":
            two_q_count += 1
            psi_t = _apply_cy_state(psi_t, qs[0], qs[1])
        elif gname == "SWAP":
            two_q_count += 1
            psi_t = _apply_swap_state(psi_t, qs[0], qs[1])
        elif gname == "CP":
            two_q_count += 1
            psi_t = _apply_cp_state(psi_t, qs[0], qs[1], angles[0])
        elif gname == "RZZ":
            two_q_count += 1
            psi_t = _apply_rzz_state(psi_t, qs[0], qs[1], angles[0])
        elif gname == "CCX":
            three_q_count += 1
            toffoli_count += 1
            psi_t = _apply_ccx_state(psi_t, qs[0], qs[1], qs[2])
        elif gname == "CCZ":
            three_q_count += 1
            toffoli_count += 1
            psi_t = _apply_ccz_state(psi_t, qs[0], qs[1], qs[2])

    psi_out = psi_t.reshape(-1)
    return {
        "psi": psi_out,
        "gate_count": len(gates_list),
        "circuit_depth": max(avail_layer) if gates_list else 0,
        "t_count": t_count,
        "t_depth": max(t_layer) if t_count > 0 else 0,
        "toffoli_count": toffoli_count,
        "clifford_plus_t_estimated_t_count": t_count + 7 * toffoli_count,
        "two_qubit_gate_count": two_q_count,
        "three_qubit_gate_count": three_q_count,
        "is_clifford_circuit": is_clifford,
        "gate_counts_by_type": gate_counts,
    }


def _parse_pauli_observable(spec: str, num_qubits: int) -> tuple[float, list[str]]:
    """Parse dense (`+XZZI`, `ZZ`) or sparse (`Z0 Z2`, `-X1 Y3`, `I`) Pauli string into `(sign, ops)`."""
    s = _as_str(spec, "pauli_observable")
    if not s:
        raise ValueError("Pauli observable string cannot be empty")
    sign = 1.0
    if s[0] == "+":
        s = s[1:].strip()
    elif s[0] == "-":
        sign = -1.0
        s = s[1:].strip()
    if not s:
        raise ValueError(f"Invalid Pauli observable '{spec}'")

    # Dense format: exact length == num_qubits and all chars in IXYZ
    upper = s.upper()
    if len(upper) == num_qubits and all(ch in "IXYZ" for ch in upper):
        return sign, list(upper)

    # Sparse format: e.g. "Z0 Z1", "X0*Y2", "I"
    if upper == "I":
        return sign, ["I"] * num_qubits

    tokens = upper.replace("*", " ").split()
    ops = ["I"] * num_qubits
    seen_qubits: set[int] = set()
    for tok in tokens:
        if tok == "I":
            continue
        if len(tok) < 2 or tok[0] not in "IXYZ" or not tok[1:].isdigit():
            raise ValueError(
                f"Invalid Pauli observable '{spec}' for {num_qubits} qubits; use dense string of "
                f"length {num_qubits} (e.g. 'ZZ') or sparse terms (e.g. 'Z0 Z1')"
            )
        q = int(tok[1:])
        if q < 0 or q >= num_qubits:
            raise ValueError(f"Qubit index {q} in Pauli observable '{spec}' out of range [0, {num_qubits - 1}]")
        if q in seen_qubits:
            raise ValueError(f"Duplicate qubit index {q} in Pauli observable '{spec}'")
        seen_qubits.add(q)
        ops[q] = tok[0]
    return sign, ops


def _apply_pauli_ops_to_state(psi: np.ndarray, ops: Sequence[str]) -> np.ndarray:
    """Apply tensor product Pauli string `ops` to statevector `psi` in O(2^n)."""
    n = len(ops)
    cur = psi.reshape((2,) * n)
    for q, p in enumerate(ops):
        if p != "I":
            cur = _apply_1q_state(cur, _PAULI_MATS[p], q)
    return cur.reshape(-1)


def _pauli_expectation_state(psi: np.ndarray, sign: float, ops: Sequence[str]) -> float:
    p_psi = _apply_pauli_ops_to_state(psi, ops)
    val = complex(np.vdot(psi, p_psi)) * sign
    if abs(val.imag) > 1e-8:
        raise ValueError(f"Hermiticity violation in Pauli expectation: imag={val.imag:.3e}")
    return float(val.real)


# ===========================================================================
# MODE 1: Exact Statevector Simulator (`simulate_statevector`)
# ===========================================================================
def solve_simulate_statevector(params: dict[str, Any]) -> dict[str, Any]:
    _validate_common_hazard_keys(params, max_qubits=MAX_QUBITS)

    raw_n = _pick(params, "num_qubits", "n_qubits", "n")
    raw_init = _pick(params, "initial_state", "init_state", "statevector")
    raw_preset = params.get("preset")

    initial_psi: np.ndarray | None = None
    inferred_n: int | None = None

    if raw_n is not None:
        inferred_n = _as_int(raw_n, "num_qubits", min_val=MIN_QUBITS, max_val=MAX_QUBITS)

    if raw_init is not None:
        initial_psi, inferred_n = _parse_statevector(raw_init, inferred_n, "initial_state", max_qubits=MAX_QUBITS)
    elif raw_preset is not None:
        initial_psi, inferred_n = _preset_statevector(_as_str(raw_preset, "preset"), inferred_n)

    if inferred_n is None:
        raise ValueError("Missing required integer parameter 'num_qubits' (1..12)")
    num_qubits = inferred_n

    gates_raw = _pick(params, "gates", "circuit", default=[])
    sim = _simulate_circuit_core(num_qubits, gates_raw, initial_psi=initial_psi)
    psi = sim["psi"]

    norm = float(np.linalg.norm(psi))
    norm_err = abs(norm - 1.0)
    probs_arr = np.abs(psi) ** 2
    prob_sum = float(np.sum(probs_arr))

    # Shannon entropy of computational basis measurement distribution
    nz_probs = probs_arr[probs_arr > 1e-15]
    shannon_entropy = float(-np.sum(nz_probs * np.log2(nz_probs))) if nz_probs.size > 0 else 0.0

    # Compact, exact probabilities dict (all non-negligible outcomes up to MAX_PROB_ENTRIES)
    nz_indices = np.flatnonzero(probs_arr > 1e-15)
    probabilities_truncated = False
    if nz_indices.size > MAX_PROB_ENTRIES:
        order = np.argsort(probs_arr[nz_indices])[::-1][:MAX_PROB_ENTRIES]
        selected_indices = nz_indices[order]
        probabilities_truncated = True
    else:
        selected_indices = nz_indices

    probabilities: dict[str, float] = {
        format(int(idx), f"0{num_qubits}b"): float(probs_arr[int(idx)])
        for idx in selected_indices
    }
    best_idx = int(np.argmax(probs_arr))
    most_probable_bitstring = format(best_idx, f"0{num_qubits}b")
    max_probability = float(probs_arr[best_idx])

    # Single-qubit Bloch expectations <X_q>, <Y_q>, <Z_q>
    single_qubit_bloch: list[dict[str, float]] = []
    for q in range(num_qubits):
        ops_x = ["I"] * num_qubits
        ops_x[q] = "X"
        ops_y = ["I"] * num_qubits
        ops_y[q] = "Y"
        ops_z = ["I"] * num_qubits
        ops_z[q] = "Z"
        single_qubit_bloch.append({
            "qubit": q,
            "X": _pauli_expectation_state(psi, 1.0, ops_x),
            "Y": _pauli_expectation_state(psi, 1.0, ops_y),
            "Z": _pauli_expectation_state(psi, 1.0, ops_z),
        })

    # Requested Pauli string expectations
    pauli_expectations: dict[str, float] = {}
    raw_obs = _pick(params, "pauli_observables", "observables")
    if raw_obs is not None:
        if not isinstance(raw_obs, (list, tuple)):
            raise ValueError("Parameter 'pauli_observables' must be a list of Pauli strings")
        if len(raw_obs) > MAX_OBSERVABLES:
            raise ValueError(f"pauli_observables exceeds cap <= {MAX_OBSERVABLES}")
        for obs in raw_obs:
            obs_str = _as_str(obs, "pauli_observable")
            sign, ops = _parse_pauli_observable(obs_str, num_qubits)
            pauli_expectations[obs_str] = _pauli_expectation_state(psi, sign, ops)

    # Optional weighted Pauli Hamiltonian expectation & variance
    hamiltonian_result: dict[str, Any] | None = None
    raw_ham = params.get("hamiltonian_terms")
    if raw_ham is not None:
        if not isinstance(raw_ham, (list, tuple)) or len(raw_ham) == 0:
            raise ValueError("Parameter 'hamiltonian_terms' must be a non-empty list of {pauli, coeff} objects")
        if len(raw_ham) > MAX_OBSERVABLES:
            raise ValueError(f"hamiltonian_terms exceeds cap <= {MAX_OBSERVABLES}")
        h_psi = np.zeros_like(psi)
        term_breakdown: list[dict[str, Any]] = []
        for idx_t, term in enumerate(raw_ham):
            if not isinstance(term, dict):
                raise ValueError(f"hamiltonian_terms[{idx_t}] must be an object")
            p_str = _as_str(_pick(term, "pauli", "op", "term"), f"hamiltonian_terms[{idx_t}].pauli")
            coeff = _as_float(_pick(term, "coeff", "weight", default=1.0), f"hamiltonian_terms[{idx_t}].coeff")
            sign, ops = _parse_pauli_observable(p_str, num_qubits)
            t_psi = _apply_pauli_ops_to_state(psi, ops) * (sign * coeff)
            h_psi += t_psi
            ev = float(np.vdot(psi, t_psi).real)
            term_breakdown.append({"pauli": p_str, "coeff": coeff, "contribution": ev})
        h_exp = float(np.vdot(psi, h_psi).real)
        h2_exp = float(np.vdot(h_psi, h_psi).real)
        h_var = float(max(0.0, h2_exp - h_exp * h_exp))
        hamiltonian_result = {
            "expectation_value": h_exp,
            "variance": h_var,
            "std_dev": math.sqrt(h_var),
            "terms": term_breakdown,
        }

    # Optional state fidelity vs target_state or target_gates
    fidelity_info: dict[str, Any] | None = None
    raw_target = params.get("target_state")
    raw_target_gates = params.get("target_gates")
    if raw_target is not None or raw_target_gates is not None:
        if raw_target is not None:
            target_psi, _ = _parse_statevector(raw_target, num_qubits, "target_state", max_qubits=MAX_QUBITS)
        else:
            t_sim = _simulate_circuit_core(num_qubits, raw_target_gates)
            target_psi = t_sim["psi"]
        overlap = complex(np.vdot(target_psi, psi))
        fid = float(min(1.0, max(0.0, abs(overlap) ** 2)))
        fidelity_info = {
            "state_fidelity": fid,
            "overlap_amplitude": [float(overlap.real), float(overlap.imag)],
            "trace_distance": math.sqrt(max(0.0, 1.0 - fid)),
        }

    include_sv = _as_bool(params.get("include_statevector"), "include_statevector", default=(num_qubits <= 6))
    if include_sv and num_qubits > 8:
        raise ValueError("include_statevector=True is capped at num_qubits <= 8 to prevent oversized JSON")

    result: dict[str, Any] = {
        "ok": True,
        "mode": "simulate_statevector",
        "num_qubits": num_qubits,
        "hilbert_dim": 1 << num_qubits,
        "bit_order": "big_endian_q0_msb",
        "gate_count": sim["gate_count"],
        "circuit_depth": sim["circuit_depth"],
        "t_count": sim["t_count"],
        "t_depth": sim["t_depth"],
        "toffoli_count": sim["toffoli_count"],
        "clifford_plus_t_estimated_t_count": sim["clifford_plus_t_estimated_t_count"],
        "two_qubit_gate_count": sim["two_qubit_gate_count"],
        "three_qubit_gate_count": sim["three_qubit_gate_count"],
        "is_clifford_circuit": sim["is_clifford_circuit"],
        "gate_counts_by_type": sim["gate_counts_by_type"],
        "state_norm": norm,
        "norm_error": norm_err,
        "total_probability_sum": prob_sum,
        "num_nonzero_outcomes": int(nz_indices.size),
        "most_probable_bitstring": most_probable_bitstring,
        "max_probability": max_probability,
        "shannon_entropy_bits": shannon_entropy,
        "probabilities": probabilities,
        "probabilities_truncated": probabilities_truncated,
        "single_qubit_pauli_expectations": single_qubit_bloch,
        "pauli_expectations": pauli_expectations,
        "unitary_norm_verified": bool(norm_err < 1e-11 and abs(prob_sum - 1.0) < 1e-11),
    }
    if include_sv:
        result["statevector"] = _serialize_statevector(psi)
    if hamiltonian_result is not None:
        result["hamiltonian"] = hamiltonian_result
    if fidelity_info is not None:
        result["target_comparison"] = fidelity_info
        result["state_fidelity"] = fidelity_info["state_fidelity"]
    return result


# ===========================================================================
# MODE 2: Exact Partial Trace, Entanglement & CHSH (`entanglement_and_reduced_dm`)
# ===========================================================================
def _binary_entropy_bits(x: float) -> float:
    xc = min(1.0, max(0.0, x))
    if xc <= 1e-15 or 1.0 - xc <= 1e-15:
        return 0.0
    return float(-xc * math.log2(xc) - (1.0 - xc) * math.log2(1.0 - xc))


def _partial_trace_dm(rho: np.ndarray, num_qubits: int, keep: list[int]) -> np.ndarray:
    """Exact partial trace of n-qubit density matrix `rho`, keeping subsystem `keep`."""
    keep_set = set(keep)
    trace_out = [q for q in range(num_qubits) if q not in keep_set]
    if not trace_out:
        perm = keep + [num_qubits + q for q in keep]
        t = rho.reshape((2,) * (2 * num_qubits)).transpose(perm)
        dim = 1 << len(keep)
        return t.reshape(dim, dim)
    d_keep = 1 << len(keep)
    d_out = 1 << len(trace_out)
    perm = keep + trace_out + [num_qubits + q for q in keep] + [num_qubits + q for q in trace_out]
    rho_4d = rho.reshape((2,) * (2 * num_qubits)).transpose(perm).reshape(d_keep, d_out, d_keep, d_out)
    reduced = np.einsum("abcb->ac", rho_4d)
    return 0.5 * (reduced + reduced.conj().T)


def _partial_trace_pure(psi: np.ndarray, num_qubits: int, keep: list[int]) -> np.ndarray:
    """Exact partial trace rho_A = Tr_B(|psi><psi|) for pure state `psi`."""
    keep_set = set(keep)
    trace_out = [q for q in range(num_qubits) if q not in keep_set]
    perm = keep + trace_out
    mat = psi.reshape((2,) * num_qubits).transpose(perm).reshape(1 << len(keep), 1 << len(trace_out))
    reduced = mat @ mat.conj().T
    return 0.5 * (reduced + reduced.conj().T)


def _wootters_concurrence_and_ppt(rho2: np.ndarray) -> dict[str, Any]:
    """Exact 2-qubit Wootters concurrence, Entanglement of Formation & Peres-Horodecki PPT negativity."""
    rho = 0.5 * (rho2 + rho2.conj().T)
    evals, evecs = np.linalg.eigh(rho)
    evals_clamped = np.maximum(0.0, evals)
    sqrt_rho = (evecs * np.sqrt(evals_clamped)) @ evecs.conj().T

    rho_tilde = _YY4 @ rho.conj() @ _YY4
    r2 = sqrt_rho @ rho_tilde @ sqrt_rho
    r2 = 0.5 * (r2 + r2.conj().T)
    r2_evals = np.maximum(0.0, np.linalg.eigvalsh(r2))
    lam = np.sort(np.sqrt(r2_evals))[::-1]

    concurrence = float(max(0.0, min(1.0, lam[0] - lam[1] - lam[2] - lam[3])))
    eof_arg = 0.5 * (1.0 + math.sqrt(max(0.0, 1.0 - concurrence * concurrence)))
    eof = _binary_entropy_bits(eof_arg)

    # Peres-Horodecki Partial Transpose (transpose qubit 1)
    rho_tb = rho.reshape(2, 2, 2, 2).transpose(0, 3, 2, 1).reshape(4, 4)
    rho_tb = 0.5 * (rho_tb + rho_tb.conj().T)
    pt_evals = np.linalg.eigvalsh(rho_tb)
    negativity = float(np.sum(np.abs(pt_evals[pt_evals < 0.0])))
    log_negativity = float(math.log2(max(1.0, 2.0 * negativity + 1.0)))

    return {
        "wootters_lambdas": [float(x) for x in lam],
        "concurrence": concurrence,
        "entanglement_of_formation_bits": eof,
        "ppt_min_eigenvalue": float(pt_evals[0]),
        "ppt_negativity": negativity,
        "log_negativity_bits": log_negativity,
        "is_npt_entangled": bool(pt_evals[0] < -1e-9),
    }


def _bloch_observable(vec: Sequence[float], name: str) -> np.ndarray:
    if not isinstance(vec, (list, tuple)) or len(vec) != 3:
        raise ValueError(f"CHSH Bloch vector '{name}' must be a 3-element list [nx, ny, nz]")
    nx = _as_float(vec[0], f"{name}[0]")
    ny = _as_float(vec[1], f"{name}[1]")
    nz = _as_float(vec[2], f"{name}[2]")
    norm = math.sqrt(nx * nx + ny * ny + nz * nz)
    if norm < 1e-12:
        raise ValueError(f"CHSH Bloch vector '{name}' must be non-zero")
    nx, ny, nz = nx / norm, ny / norm, nz / norm
    return nx * _X2 + ny * _Y2 + nz * _Z2


def _xz_observable(angle: float) -> np.ndarray:
    return math.cos(angle) * _Z2 + math.sin(angle) * _X2


def _chsh_analysis(rho2: np.ndarray, params: dict[str, Any]) -> dict[str, Any]:
    """Exact CHSH Bell inequality expectation + Horodecki analytical maximum 2*sqrt(u1+u2)."""
    rho = 0.5 * (rho2 + rho2.conj().T)

    # 3x3 correlation tensor T_ij = Tr(rho * (sigma_i x sigma_j))
    paulis = (_X2, _Y2, _Z2)
    t_mat = np.zeros((3, 3), dtype=np.float64)
    for i in range(3):
        for j in range(3):
            op = np.kron(paulis[i], paulis[j])
            t_mat[i, j] = float(np.trace(rho @ op).real)
    tt_evals = np.sort(np.maximum(0.0, np.linalg.eigvalsh(t_mat.T @ t_mat)))[::-1]
    horodecki_max = float(2.0 * math.sqrt(tt_evals[0] + tt_evals[1]))

    # Measurement observables for Alice (A0, A1) and Bob (B0, B1)
    raw_vecs = params.get("chsh_vectors")
    raw_angles = params.get("chsh_angles")
    if raw_vecs is not None:
        if not isinstance(raw_vecs, dict):
            raise ValueError("Parameter 'chsh_vectors' must be a dict with keys a0, a1, b0, b1")
        a0_op = _bloch_observable(raw_vecs.get("a0"), "chsh_vectors.a0")
        a1_op = _bloch_observable(raw_vecs.get("a1"), "chsh_vectors.a1")
        b0_op = _bloch_observable(raw_vecs.get("b0"), "chsh_vectors.b0")
        b1_op = _bloch_observable(raw_vecs.get("b1"), "chsh_vectors.b1")
        settings_desc: dict[str, Any] = {"type": "bloch_vectors"}
    else:
        if raw_angles is not None and not isinstance(raw_angles, dict):
            raise ValueError("Parameter 'chsh_angles' must be a dict with angles a0, a1, b0, b1")
        ang = raw_angles if isinstance(raw_angles, dict) else {}
        a0 = _as_float(ang.get("a0"), "chsh_angles.a0", default=0.0)
        a1 = _as_float(ang.get("a1"), "chsh_angles.a1", default=0.5 * math.pi)
        b0 = _as_float(ang.get("b0"), "chsh_angles.b0", default=0.25 * math.pi)
        b1 = _as_float(ang.get("b1"), "chsh_angles.b1", default=-0.25 * math.pi)
        a0_op = _xz_observable(a0)
        a1_op = _xz_observable(a1)
        b0_op = _xz_observable(b0)
        b1_op = _xz_observable(b1)
        settings_desc = {"type": "xz_angles_rad", "a0": a0, "a1": a1, "b0": b0, "b1": b1}

    e00 = float(np.trace(rho @ np.kron(a0_op, b0_op)).real)
    e01 = float(np.trace(rho @ np.kron(a0_op, b1_op)).real)
    e10 = float(np.trace(rho @ np.kron(a1_op, b0_op)).real)
    e11 = float(np.trace(rho @ np.kron(a1_op, b1_op)).real)
    chsh_s = e00 + e01 + e10 - e11
    tsirelson = 2.0 * math.sqrt(2.0)

    return {
        "chsh_value": chsh_s,
        "chsh_abs_value": abs(chsh_s),
        "correlators": {"E_a0_b0": e00, "E_a0_b1": e01, "E_a1_b0": e10, "E_a1_b1": e11},
        "settings": settings_desc,
        "horodecki_max_chsh": horodecki_max,
        "correlation_tensor_singular_values_sq": [float(x) for x in tt_evals],
        "classical_lhv_bound": 2.0,
        "tsirelson_quantum_bound": tsirelson,
        "violates_bell_inequality": bool(abs(chsh_s) > 2.0 + 1e-9),
        "horodecki_violates_bell": bool(horodecki_max > 2.0 + 1e-9),
    }


def solve_entanglement_and_reduced_dm(params: dict[str, Any]) -> dict[str, Any]:
    _validate_common_hazard_keys(params, max_qubits=MAX_QUBITS)

    raw_dm = params.get("density_matrix")
    raw_werner = params.get("werner_p")
    raw_sv = _pick(params, "statevector", "initial_state")
    raw_preset = params.get("preset")
    raw_gates = _pick(params, "gates", "circuit")
    raw_n = _pick(params, "num_qubits", "n_qubits", "n")
    inferred_n = _as_int(raw_n, "num_qubits", min_val=MIN_QUBITS, max_val=MAX_QUBITS) if raw_n is not None else None

    is_pure = True
    psi: np.ndarray | None = None
    rho_full: np.ndarray | None = None

    if raw_werner is not None:
        p_w = _as_float(raw_werner, "werner_p", min_val=0.0, max_val=1.0)
        if inferred_n is not None and inferred_n != 2:
            raise ValueError("Werner state requires num_qubits == 2")
        singlet, _ = _preset_statevector("bell_psi_minus", 2)
        rho_full = p_w * np.outer(singlet, singlet.conj()) + (1.0 - p_w) * 0.25 * np.eye(4, dtype=np.complex128)
        num_qubits = 2
        is_pure = False
    elif raw_dm is not None:
        rho_full, num_qubits = _parse_density_matrix(raw_dm, inferred_n, "density_matrix")
        is_pure = False
    else:
        init_psi: np.ndarray | None = None
        if raw_sv is not None:
            init_psi, inferred_n = _parse_statevector(raw_sv, inferred_n, "statevector", max_qubits=MAX_QUBITS)
        elif raw_preset is not None:
            init_psi, inferred_n = _preset_statevector(_as_str(raw_preset, "preset"), inferred_n)
        if inferred_n is None:
            raise ValueError(
                "Must supply 'num_qubits' with 'gates', or 'statevector', 'preset', 'density_matrix', or 'werner_p'"
            )
        num_qubits = inferred_n
        if raw_gates is not None:
            sim = _simulate_circuit_core(num_qubits, raw_gates, initial_psi=init_psi)
            psi = sim["psi"]
        elif init_psi is not None:
            psi = init_psi
        else:
            psi = np.zeros(1 << num_qubits, dtype=np.complex128)
            psi[0] = 1.0

    # Subsystem partition A vs B
    raw_sub_a = _pick(params, "subsystem_a", "keep_qubits")
    if raw_sub_a is None:
        subsystem_a = [0]
    else:
        if not isinstance(raw_sub_a, (list, tuple)) or len(raw_sub_a) == 0:
            raise ValueError("Parameter 'subsystem_a' must be a non-empty list of qubit indices")
        subsystem_a = [
            _as_int(q, f"subsystem_a[{i}]", min_val=0, max_val=num_qubits - 1)
            for i, q in enumerate(raw_sub_a)
        ]
        if len(set(subsystem_a)) != len(subsystem_a):
            raise ValueError(f"Parameter 'subsystem_a' contains duplicate qubits: {subsystem_a}")
    sub_a_set = set(subsystem_a)
    subsystem_b = [q for q in range(num_qubits) if q not in sub_a_set]

    schmidt_values: list[float] | None = None
    schmidt_probabilities: list[float] | None = None
    schmidt_rank: int | None = None
    rho_a: np.ndarray | None = None

    if is_pure and psi is not None:
        if len(subsystem_b) == 0:
            probs = np.array([1.0], dtype=np.float64)
            schmidt_values = [1.0]
            schmidt_probabilities = [1.0]
            schmidt_rank = 1
            if len(subsystem_a) <= 6:
                rho_a = _partial_trace_pure(psi, num_qubits, subsystem_a)
        else:
            perm = subsystem_a + subsystem_b
            mat = psi.reshape((2,) * num_qubits).transpose(perm).reshape(1 << len(subsystem_a), 1 << len(subsystem_b))
            svals = np.linalg.svd(mat, compute_uv=False)
            probs = svals * svals
            nz_s = svals[svals > 1e-12]
            schmidt_values = [float(x) for x in nz_s]
            schmidt_probabilities = [float(x * x) for x in nz_s]
            schmidt_rank = int(np.sum(svals > 1e-9))
            if len(subsystem_a) <= 6:
                rho_a = 0.5 * (mat @ mat.conj().T + (mat @ mat.conj().T).conj().T)
    else:
        assert rho_full is not None
        rho_a = _partial_trace_dm(rho_full, num_qubits, subsystem_a)
        evals = np.sort(np.maximum(0.0, np.linalg.eigvalsh(rho_a)))[::-1]
        probs = evals

    nz_p = probs[probs > 1e-15]
    vn_bits = float(-np.sum(nz_p * np.log2(nz_p))) if nz_p.size > 0 else 0.0
    vn_nats = float(-np.sum(nz_p * np.log(nz_p))) if nz_p.size > 0 else 0.0
    purity = float(np.sum(probs * probs))
    linear_entropy = float(max(0.0, 1.0 - purity))
    renyi2_bits = float(-math.log2(max(1e-15, purity)))

    max_cut_bits = min(len(subsystem_a), len(subsystem_b))
    normalized_ent = (vn_bits / float(max_cut_bits)) if max_cut_bits > 0 else 0.0

    # Reduced DM physical checks when materialized
    rdm_trace = 1.0
    rdm_herm_err = 0.0
    rdm_min_ev = 0.0
    if rho_a is not None:
        rdm_trace = float(np.trace(rho_a).real)
        rdm_herm_err = float(np.linalg.norm(rho_a - rho_a.conj().T, ord="fro"))
        rdm_min_ev = float(np.linalg.eigvalsh(rho_a)[0])

    # Optional 2-qubit Wootters concurrence + PPT + CHSH analysis
    raw_pair = _pick(params, "pair", "concurrence_pair", "chsh_pair")
    two_qubit_pair: list[int] | None = None
    if raw_pair is not None:
        if not isinstance(raw_pair, (list, tuple)) or len(raw_pair) != 2:
            raise ValueError("Parameter 'pair' must be a list of 2 distinct qubit indices")
        two_qubit_pair = _extract_distinct_qubits(raw_pair, num_qubits, 2, "pair", 0)
    elif num_qubits == 2:
        two_qubit_pair = [0, 1]

    concurrence_info: dict[str, Any] | None = None
    chsh_info: dict[str, Any] | None = None
    if two_qubit_pair is not None:
        if is_pure and psi is not None:
            rho_pair = _partial_trace_pure(psi, num_qubits, two_qubit_pair)
        else:
            assert rho_full is not None
            rho_pair = _partial_trace_dm(rho_full, num_qubits, two_qubit_pair)
        concurrence_info = _wootters_concurrence_and_ppt(rho_pair)
        chsh_info = _chsh_analysis(rho_pair, params)

    is_entangled = bool(
        (schmidt_rank is not None and schmidt_rank > 1)
        or (concurrence_info is not None and concurrence_info["concurrence"] > 1e-9)
    )

    include_rdm = _as_bool(
        params.get("include_reduced_dm"),
        "include_reduced_dm",
        default=(rho_a is not None and len(subsystem_a) <= 4),
    )
    if include_rdm and (rho_a is None or len(subsystem_a) > 5):
        raise ValueError("include_reduced_dm=True is capped at |subsystem_a| <= 5 to keep JSON compact")

    result: dict[str, Any] = {
        "ok": True,
        "mode": "entanglement_and_reduced_dm",
        "num_qubits": num_qubits,
        "input_is_pure": is_pure,
        "subsystem_a": subsystem_a,
        "subsystem_b": subsystem_b,
        "reduced_dm_dim": 1 << len(subsystem_a),
        "von_neumann_entropy_bits": vn_bits,
        "von_neumann_entropy_nats": vn_nats,
        "max_possible_entropy_bits": float(max_cut_bits),
        "normalized_entanglement": normalized_ent,
        "purity": purity,
        "linear_entropy": linear_entropy,
        "renyi2_entropy_bits": renyi2_bits,
        "reduced_dm_trace": rdm_trace,
        "reduced_dm_hermiticity_error": rdm_herm_err,
        "reduced_dm_min_eigenvalue": rdm_min_ev,
        "reduced_dm_verified": bool(
            abs(rdm_trace - 1.0) < 1e-11 and rdm_herm_err < 1e-11 and rdm_min_ev >= -1e-11
        ),
        "is_entangled": is_entangled,
    }
    if schmidt_values is not None:
        result["schmidt_values"] = schmidt_values
        result["schmidt_probabilities"] = schmidt_probabilities
        result["schmidt_rank"] = schmidt_rank
    if include_rdm and rho_a is not None:
        result["reduced_density_matrix"] = _serialize_complex_matrix(rho_a)
    if concurrence_info is not None:
        result["two_qubit_pair"] = two_qubit_pair
        result["wootters_concurrence"] = concurrence_info["concurrence"]
        result["two_qubit_entanglement"] = concurrence_info
    if chsh_info is not None:
        result["chsh_value"] = chsh_info["chsh_value"]
        result["horodecki_max_chsh"] = chsh_info["horodecki_max_chsh"]
        result["chsh_bell_analysis"] = chsh_info
    return result


# ===========================================================================
# MODE 3: Exact GF(2) Symplectic Stabilizer QEC Engine (`stabilizer_qec_audit`)
# ===========================================================================
def _pauli_str_to_xz(spec: str, expected_n: int | None = None) -> tuple[int, np.ndarray, np.ndarray]:
    """Parse signed Pauli string (e.g. `+XZZXI`, `-ZZI`, `XZZXI`) into `(phase_mod4, x_vec, z_vec)`."""
    s = _as_str(spec, "stabilizer_generator")
    if not s:
        raise ValueError("Stabilizer Pauli string cannot be empty")
    phase_mod4 = 0
    if s[0] == "+":
        s = s[1:].strip()
    elif s[0] == "-":
        phase_mod4 = 2
        s = s[1:].strip()
    if not s:
        raise ValueError(f"Invalid Pauli string '{spec}'")
    # Reject explicit imaginary phase prefixes such as 'iXZZXI', '+iZZ', '-iYY', 'i*XX', or '1j*ZZ'
    if (
        "j" in s.lower()
        or s.startswith("i*")
        or s.startswith("i ")
        or (len(s) > 1 and s[0] == "i" and s[1:].isupper())
    ):
        raise ValueError(f"Stabilizer generator '{spec}' cannot have imaginary phase (must be Hermitian)")

    upper = s.upper()
    n = len(upper)
    if n < MIN_QUBITS or n > MAX_QUBITS:
        raise ValueError(f"Stabilizer generator length {n} outside allowed qubit cap [1, {MAX_QUBITS}]")
    if expected_n is not None and n != expected_n:
        raise ValueError(f"Inconsistent stabilizer length: expected {expected_n}, got {n} in '{spec}'")

    x = np.zeros(n, dtype=np.uint8)
    z = np.zeros(n, dtype=np.uint8)
    for j, ch in enumerate(upper):
        if ch == "I":
            pass
        elif ch == "X":
            x[j] = 1
        elif ch == "Z":
            z[j] = 1
        elif ch == "Y":
            x[j] = 1
            z[j] = 1
        else:
            raise ValueError(f"Invalid Pauli character '{ch}' in '{spec}'; expected only I, X, Y, Z")
    return phase_mod4, x, z


def _xz_to_pauli_str(x: np.ndarray, z: np.ndarray) -> str:
    chars: list[str] = []
    for xi, zi in zip(x, z):
        code = (int(xi) & 1) | ((int(zi) & 1) << 1)
        chars.append(("I", "X", "Z", "Y")[code])
    return "".join(chars)


def _masks_to_pauli_str(x_mask: int, z_mask: int, n: int) -> str:
    chars: list[str] = []
    for q in range(n):
        bit = 1 << (n - 1 - q)
        code = (1 if (x_mask & bit) else 0) | (2 if (z_mask & bit) else 0)
        chars.append(("I", "X", "Z", "Y")[code])
    return "".join(chars)


def _xz_to_masks(x: np.ndarray, z: np.ndarray) -> tuple[int, int]:
    n = len(x)
    xm = 0
    zm = 0
    for q in range(n):
        bit = 1 << (n - 1 - q)
        if x[q] & 1:
            xm |= bit
        if z[q] & 1:
            zm |= bit
    return xm, zm


def _pauli_multiply_phase(p1: int, x1: np.ndarray, z1: np.ndarray, p2: int, x2: np.ndarray, z2: np.ndarray) -> int:
    """Exact phase power of i (mod 4) when multiplying signed Paulis (i^p1 P1) * (i^p2 P2)."""
    acc = (p1 + p2) & 3
    for j in range(len(x1)):
        c1 = (int(x1[j]) & 1) | ((int(z1[j]) & 1) << 1)
        c2 = (int(x2[j]) & 1) | ((int(z2[j]) & 1) << 1)
        acc = (acc + _PAULI_PHASE_MOD4.get((c1, c2), 0)) & 3
    return acc


def _symplectic_inner(u: np.ndarray, v: np.ndarray, n: int) -> int:
    return int((np.dot(u[:n], v[n:]) + np.dot(u[n:], v[:n])) & 1)


def _gf2_rref(mat: np.ndarray) -> tuple[np.ndarray, list[int], list[int]]:
    """Exact Reduced Row Echelon Form over GF(2). Returns `(rref, pivot_cols, independent_orig_rows)`."""
    a = (mat.copy() & 1).astype(np.uint8)
    nrows, ncols = a.shape
    row_order = list(range(nrows))
    pivots: list[int] = []
    indep_rows: list[int] = []
    r = 0
    for c in range(ncols):
        if r >= nrows:
            break
        piv = None
        for i in range(r, nrows):
            if a[i, c] == 1:
                piv = i
                break
        if piv is None:
            continue
        if piv != r:
            a[[r, piv]] = a[[piv, r]]
            row_order[r], row_order[piv] = row_order[piv], row_order[r]
        for i in range(nrows):
            if i != r and a[i, c] == 1:
                a[i] ^= a[r]
        pivots.append(c)
        indep_rows.append(row_order[r])
        r += 1
    return a[:r], pivots, indep_rows


def _gf2_in_rowspace(rref: np.ndarray, pivots: Sequence[int], vec: np.ndarray) -> bool:
    v = (vec.copy() & 1).astype(np.uint8)
    for row_idx, pcol in enumerate(pivots):
        if v[pcol] == 1:
            v ^= rref[row_idx]
    return not bool(np.any(v))


def _gf2_nullspace(mat: np.ndarray) -> np.ndarray:
    """Exact basis for {v in GF(2)^ncols : mat @ v = 0 mod 2}."""
    rref, pivots, _ = _gf2_rref(mat)
    ncols = mat.shape[1]
    piv_set = set(pivots)
    free_cols = [c for c in range(ncols) if c not in piv_set]
    basis = np.zeros((len(free_cols), ncols), dtype=np.uint8)
    for idx, fc in enumerate(free_cols):
        basis[idx, fc] = 1
        for row_idx, pc in enumerate(pivots):
            if rref[row_idx, fc] == 1:
                basis[idx, pc] = 1
    return basis


def _check_stabilizer_sign_consistency(phases: list[int], h_mat: np.ndarray, n: int) -> bool:
    """Verify via signed GF(2) elimination that -I is NOT generated by commuting stabilizers."""
    m = h_mat.shape[0]
    rows = [(phases[i], h_mat[i, :n].copy(), h_mat[i, n:].copy()) for i in range(m)]
    r = 0
    for c in range(2 * n):
        piv = None
        for i in range(r, m):
            bit = rows[i][1][c] if c < n else rows[i][2][c - n]
            if bit == 1:
                piv = i
                break
        if piv is None:
            continue
        if piv != r:
            rows[r], rows[piv] = rows[piv], rows[r]
        pr, xr, zr = rows[r]
        for i in range(m):
            if i == r:
                continue
            bit = rows[i][1][c] if c < n else rows[i][2][c - n]
            if bit == 1:
                pi, xi, zi = rows[i]
                new_p = _pauli_multiply_phase(pi, xi, zi, pr, xr, zr)
                rows[i] = (new_p, xi ^ xr, zi ^ zr)
        r += 1
    for i in range(r, m):
        pi, xi, zi = rows[i]
        if not np.any(xi) and not np.any(zi) and (pi & 3) != 0:
            return False
    return True


def _extract_canonical_logical_ops(
    stab_rref: np.ndarray,
    stab_pivots: list[int],
    n: int,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Compute canonical symplectic logical pairs (X_bar_j, Z_bar_j) for j=0..k-1."""
    # Centralizer H_omega = [H_Z | H_X]
    h_omega = np.hstack([stab_rref[:, n:], stab_rref[:, :n]])
    null_basis = _gf2_nullspace(h_omega)

    # Quotient out stabilizer rowspace S
    cur_rref = stab_rref.copy()
    cur_pivs = list(stab_pivots)
    pool: list[np.ndarray] = []
    for vec in null_basis:
        if not _gf2_in_rowspace(cur_rref, cur_pivs, vec):
            pool.append(vec.copy())
            cur_rref, cur_pivs, _ = _gf2_rref(np.vstack([cur_rref, vec]))

    # Symplectic Gram-Schmidt over GF(2)
    logical_x: list[np.ndarray] = []
    logical_z: list[np.ndarray] = []
    rem = list(pool)
    while rem:
        u = rem.pop(0)
        partner_idx = None
        for idx, v in enumerate(rem):
            if _symplectic_inner(u, v, n) == 1:
                partner_idx = idx
                break
        if partner_idx is None:
            raise RuntimeError("Symplectic pairing failed on N(S)/S")
        v = rem.pop(partner_idx)
        logical_x.append(u)
        logical_z.append(v)
        new_rem: list[np.ndarray] = []
        for w in rem:
            w2 = w.copy()
            if _symplectic_inner(w2, v, n) == 1:
                w2 ^= u
            if _symplectic_inner(w2, u, n) == 1:
                w2 ^= v
            new_rem.append(w2)
        rem = new_rem
    return logical_x, logical_z


def _enumerate_group_masks(basis_vecs: Sequence[np.ndarray], n: int) -> tuple[np.ndarray, np.ndarray]:
    """Enumerate all 2^len(basis_vecs) binary combinations as `(x_masks, z_masks)` uint16 arrays."""
    xs = np.array([0], dtype=np.uint16)
    zs = np.array([0], dtype=np.uint16)
    for vec in basis_vecs:
        xm, zm = _xz_to_masks(vec[:n], vec[n:])
        xs = np.concatenate([xs, xs ^ np.uint16(xm)])
        zs = np.concatenate([zs, zs ^ np.uint16(zm)])
    return xs, zs


def _exact_code_distance(
    stab_rref: np.ndarray,
    logical_x: list[np.ndarray],
    logical_z: list[np.ndarray],
    n: int,
) -> tuple[int, str, int | None]:
    """Compute 100% exact stabilizer code distance d, a minimum-weight witness Pauli, and min stabilizer weight."""
    r = stab_rref.shape[0]
    k = len(logical_x)

    # Enumerate all 2^r stabilizers (r <= n <= 12 -> at most 4096 elements, < 0.05 ms!)
    stab_xs, stab_zs = _enumerate_group_masks([stab_rref[i] for i in range(r)], n)
    stab_union = stab_xs | stab_zs
    if stab_union.size > 1:
        min_stab_w = int(np.min(_POPCOUNT_12[stab_union[1:]]))
    else:
        min_stab_w = None

    if k == 0:
        if stab_union.size <= 1:
            return 0, "I" * n, None
        nz_weights = _POPCOUNT_12[stab_union[1:]]
        best_pos = int(np.argmin(nz_weights)) + 1
        return int(nz_weights[best_pos - 1]), _masks_to_pauli_str(int(stab_xs[best_pos]), int(stab_zs[best_pos]), n), min_stab_w

    # Method A: Vectorized exact coset enumeration whenever |N(S)| = 2^(r + 2k) <= 65536
    if r + 2 * k <= 16:
        log_basis = logical_x + logical_z
        log_xs, log_zs = _enumerate_group_masks(log_basis, n)
        # Skip index 0 (identity coset = S)
        nz_log_xs = log_xs[1:]
        nz_log_zs = log_zs[1:]
        all_x = stab_xs[:, None] ^ nz_log_xs[None, :]
        all_z = stab_zs[:, None] ^ nz_log_zs[None, :]
        weights = _POPCOUNT_12[all_x | all_z]
        flat_idx = int(np.argmin(weights))
        si, li = divmod(flat_idx, nz_log_xs.size)
        d = int(weights[si, li])
        witness = _masks_to_pauli_str(int(all_x[si, li]), int(all_z[si, li]), n)
        return d, witness, min_stab_w

    # Method B: Exact weight-ordered search over centralizer N(S) \ S (for r <= 7, Quantum Singleton => d <= 4)
    stab_set = set(zip(stab_xs.tolist(), stab_zs.tolist()))
    gen_masks = [_xz_to_masks(stab_rref[i, :n], stab_rref[i, n:]) for i in range(r)]
    max_singleton_d = 1 + (r // 2)
    for w in range(1, min(n, max_singleton_d + 1) + 1):
        for positions in itertools.combinations(range(n), w):
            for paulis in itertools.product((1, 2, 3), repeat=w):
                xm = 0
                zm = 0
                for q, pcode in zip(positions, paulis):
                    bit = 1 << (n - 1 - q)
                    if pcode & 1:
                        xm |= bit
                    if pcode & 2:
                        zm |= bit
                # Commutes with all stabilizer generators?
                commutes = True
                for gxm, gzm in gen_masks:
                    if ((int(_POPCOUNT_12[gxm & zm]) + int(_POPCOUNT_12[gzm & xm])) & 1) != 0:
                        commutes = False
                        break
                if commutes and (xm, zm) not in stab_set:
                    return w, _masks_to_pauli_str(xm, zm, n), min_stab_w

    # Fallback (should never be reached because Quantum Singleton bound guarantees witness <= max_singleton_d)
    w_vec = logical_x[0]
    xm, zm = _xz_to_masks(w_vec[:n], w_vec[n:])
    return int(_POPCOUNT_12[xm | zm]), _masks_to_pauli_str(xm, zm, n), min_stab_w


def _parse_error_spec(spec: Any, n: int) -> tuple[np.ndarray, np.ndarray, str]:
    """Parse Pauli error as dense string (`IIYIIII`), sparse (`Y2`, `X0 Z3`), or `{pauli, qubit}`."""
    if isinstance(spec, dict):
        p = _as_str(_pick(spec, "pauli", "op", "error"), "test_error.pauli").upper()
        if p not in ("I", "X", "Y", "Z"):
            raise ValueError(f"Invalid error Pauli '{p}'; expected I, X, Y, or Z")
        q = _as_int(_pick(spec, "qubit", "target", "index"), "test_error.qubit", min_val=0, max_val=n - 1)
        x = np.zeros(n, dtype=np.uint8)
        z = np.zeros(n, dtype=np.uint8)
        if p in ("X", "Y"):
            x[q] = 1
        if p in ("Z", "Y"):
            z[q] = 1
        return x, z, _xz_to_pauli_str(x, z)

    s = _as_str(spec, "test_error")
    _, ops = _parse_pauli_observable(s, n)
    x = np.zeros(n, dtype=np.uint8)
    z = np.zeros(n, dtype=np.uint8)
    for q, ch in enumerate(ops):
        if ch in ("X", "Y"):
            x[q] = 1
        if ch in ("Z", "Y"):
            z[q] = 1
    return x, z, "".join(ops)


def _syndrome_str(h_x: np.ndarray, h_z: np.ndarray, e_x: np.ndarray, e_z: np.ndarray) -> str:
    syn = (h_z @ e_x + h_x @ e_z) & 1
    return "".join("1" if int(b) else "0" for b in syn)


def _decode_syndrome_min_weight(
    syn_bits: str,
    n: int,
    h_x: np.ndarray,
    h_z: np.ndarray,
    w1_table: dict[str, tuple[np.ndarray, np.ndarray, str]],
) -> tuple[np.ndarray, np.ndarray, str, int, bool]:
    """Exact minimum-weight syndrome decoder (checks weight 0, weight 1, then weight 2)."""
    if all(ch == "0" for ch in syn_bits):
        return np.zeros(n, dtype=np.uint8), np.zeros(n, dtype=np.uint8), "I" * n, 0, True
    if syn_bits in w1_table:
        rx, rz, rstr = w1_table[syn_bits]
        return rx.copy(), rz.copy(), rstr, 1, True

    # Exact weight-2 search (for n <= 12: at most C(12,2)*9 = 594 candidates -> < 0.5 ms!)
    target = np.array([1 if ch == "1" else 0 for ch in syn_bits], dtype=np.uint8)
    for q1, q2 in itertools.combinations(range(n), 2):
        for p1 in (1, 2, 3):
            for p2 in (1, 2, 3):
                ex = np.zeros(n, dtype=np.uint8)
                ez = np.zeros(n, dtype=np.uint8)
                if p1 & 1:
                    ex[q1] = 1
                if p1 & 2:
                    ez[q1] = 1
                if p2 & 1:
                    ex[q2] = 1
                if p2 & 2:
                    ez[q2] = 1
                syn = (h_z @ ex + h_x @ ez) & 1
                if np.array_equal(syn, target):
                    return ex, ez, _xz_to_pauli_str(ex, ez), 2, True

    # Fallback: solve linear system H_omega * v = target over GF(2) for an exact Pauli with that syndrome
    h_omega = np.hstack([h_z, h_x])
    aug = np.hstack([h_omega, target.reshape(-1, 1)])
    rref_aug, pivs, _ = _gf2_rref(aug)
    ncols = 2 * n
    if ncols in pivs:
        return np.zeros(n, dtype=np.uint8), np.zeros(n, dtype=np.uint8), "I" * n, -1, False
    sol = np.zeros(ncols, dtype=np.uint8)
    for row_idx, pcol in enumerate(pivs):
        sol[pcol] = rref_aug[row_idx, ncols]
    rx, rz = sol[:n], sol[n:]
    wt = int(np.sum((rx | rz) > 0))
    return rx, rz, _xz_to_pauli_str(rx, rz), wt, True


def solve_stabilizer_qec_audit(params: dict[str, Any]) -> dict[str, Any]:
    _validate_common_hazard_keys(params, max_qubits=MAX_QUBITS)

    raw_gens = _pick(params, "generators", "stabilizers")
    raw_code = _pick(params, "code", "preset", "code_name")

    code_label = "Custom Stabilizer Code"
    if raw_gens is not None:
        if not isinstance(raw_gens, (list, tuple)) or len(raw_gens) == 0:
            raise ValueError("Parameter 'generators' must be a non-empty list of Pauli strings")
        if len(raw_gens) > MAX_STABILIZER_GENERATORS:
            raise ValueError(f"Number of stabilizer generators exceeds cap <= {MAX_STABILIZER_GENERATORS}")
        gen_strings = [_as_str(g, f"generators[{i}]") for i, g in enumerate(raw_gens)]
    elif raw_code is not None:
        key = _STABILIZER_CODE_ALIASES.get(_as_str(raw_code, "code").lower())
        if key is None:
            raise ValueError(
                f"Unknown stabilizer code '{raw_code}'; supported presets: "
                "five_qubit ([[5,1,3]]), steane ([[7,1,3]]), shor ([[9,1,3]]), "
                "bit_flip_3 ([[3,1,1]]), phase_flip_3, four_qubit_detect ([[4,2,2]])"
            )
        preset_info = _STABILIZER_CODE_PRESETS[key]
        code_label = preset_info["name"]
        gen_strings = list(preset_info["generators"])
    else:
        raise ValueError("Must provide either 'code' preset (e.g. 'five_qubit', 'steane', 'shor') or 'generators'")

    # Parse generators into binary symplectic check matrix H = [H_X | H_Z]
    phases: list[int] = []
    xs: list[np.ndarray] = []
    zs: list[np.ndarray] = []
    n: int | None = None
    for g in gen_strings:
        ph, xv, zv = _pauli_str_to_xz(g, expected_n=n)
        n = len(xv)
        phases.append(ph)
        xs.append(xv)
        zs.append(zv)
    assert n is not None
    m = len(gen_strings)

    # Check if caller also passed num_qubits/n and verify consistency
    raw_n_opt = _pick(params, "num_qubits", "n_qubits", "n")
    if raw_n_opt is not None:
        req_n = _as_int(raw_n_opt, "num_qubits", min_val=MIN_QUBITS, max_val=MAX_QUBITS)
        if req_n != n:
            raise ValueError(f"num_qubits={req_n} does not match generator length n={n}")

    h_x = np.vstack(xs).astype(np.uint8)
    h_z = np.vstack(zs).astype(np.uint8)
    h_mat = np.hstack([h_x, h_z])

    # 1. Exact pairwise commutativity check via symplectic Gram matrix G = H_X H_Z^T + H_Z H_X^T mod 2
    symp_gram = (h_x @ h_z.T + h_z @ h_x.T) & 1
    anticommuting_pairs: list[list[int]] = []
    for i in range(m):
        for j in range(i + 1, m):
            if int(symp_gram[i, j]) == 1:
                anticommuting_pairs.append([i, j])
    commuting = len(anticommuting_pairs) == 0

    if not commuting:
        return {
            "ok": True,
            "mode": "stabilizer_qec_audit",
            "code_name": code_label,
            "n": n,
            "num_generators": m,
            "generators": gen_strings,
            "commuting": False,
            "anticommuting_pairs": anticommuting_pairs,
            "valid_stabilizer_code": False,
            "reason": "Stabilizer generators do not pairwise commute.",
        }

    # 2. Sign consistency (-I not in S) and GF(2) RREF rank
    sign_consistent = _check_stabilizer_sign_consistency(phases, h_mat, n)
    stab_rref, stab_pivots, indep_rows = _gf2_rref(h_mat)
    rank = int(stab_rref.shape[0])
    redundant_indices = [i for i in range(m) if i not in set(indep_rows)]
    k = n - rank

    if not sign_consistent:
        return {
            "ok": True,
            "mode": "stabilizer_qec_audit",
            "code_name": code_label,
            "n": n,
            "k": k,
            "rank": rank,
            "num_generators": m,
            "generators": gen_strings,
            "commuting": True,
            "contains_minus_identity": True,
            "valid_stabilizer_code": False,
            "reason": "Stabilizer group generates -I (inconsistent generator signs); codespace is trivial.",
        }

    # 3. Canonical logical operators & exact code distance d
    logical_x, logical_z = _extract_canonical_logical_ops(stab_rref, stab_pivots, n)
    d, min_weight_witness, min_stab_weight = _exact_code_distance(stab_rref, logical_x, logical_z, n)

    logical_x_strs = [_xz_to_pauli_str(v[:n], v[n:]) for v in logical_x]
    logical_z_strs = [_xz_to_pauli_str(v[:n], v[n:]) for v in logical_z]

    # Verify canonical logical commutation relations
    logical_algebra_verified = True
    for i in range(k):
        for j in range(k):
            if _symplectic_inner(logical_x[i], logical_z[j], n) != (1 if i == j else 0):
                logical_algebra_verified = False
            if _symplectic_inner(logical_x[i], logical_x[j], n) != 0:
                logical_algebra_verified = False
            if _symplectic_inner(logical_z[i], logical_z[j], n) != 0:
                logical_algebra_verified = False
        # Must commute with all stabilizers
        if _syndrome_str(h_x, h_z, logical_x[i][:n], logical_x[i][n:]) != "0" * m:
            logical_algebra_verified = False
        if _syndrome_str(h_x, h_z, logical_z[i][:n], logical_z[i][n:]) != "0" * m:
            logical_algebra_verified = False

    # CSS & degeneracy diagnostics
    is_css = all(
        (not np.any(h_x[i]) or not np.any(h_z[i]))
        for i in range(m)
    )
    is_degenerate = bool(k > 0 and min_stab_weight is not None and min_stab_weight < d)
    t_correctable = (d - 1) // 2 if d >= 1 else 0
    singleton_lhs = n - k
    singleton_rhs = 2 * max(0, d - 1)
    hamming_lhs = sum(math.comb(n, w) * (3 ** w) for w in range(t_correctable + 1))
    hamming_rhs = 1 << (n - k)

    # 4. Complete single-qubit Pauli error syndrome lookup table & exact degeneracy-aware recovery audit
    syndrome_buckets: dict[str, list[tuple[str, str, np.ndarray, np.ndarray]]] = {}
    w1_decoder_map: dict[str, tuple[np.ndarray, np.ndarray, str]] = {}
    all_1q_errors: list[tuple[str, str, np.ndarray, np.ndarray, str]] = []

    zero_syn = "0" * m
    for q in range(n):
        for p_label, px, pz in (("X", 1, 0), ("Y", 1, 1), ("Z", 0, 1)):
            ex = np.zeros(n, dtype=np.uint8)
            ez = np.zeros(n, dtype=np.uint8)
            ex[q] = px
            ez[q] = pz
            p_str = _xz_to_pauli_str(ex, ez)
            short_label = f"{p_label}{q}"
            syn = _syndrome_str(h_x, h_z, ex, ez)
            all_1q_errors.append((short_label, p_str, ex, ez, syn))
            syndrome_buckets.setdefault(syn, []).append((short_label, p_str, ex, ez))
            if syn != zero_syn and syn not in w1_decoder_map:
                w1_decoder_map[syn] = (ex, ez, p_str)

    syndrome_lookup_table: dict[str, dict[str, Any]] = {}
    for syn, items in sorted(syndrome_buckets.items()):
        if syn == zero_syn:
            rec_x = np.zeros(n, dtype=np.uint8)
            rec_z = np.zeros(n, dtype=np.uint8)
            rec_str = "I" * n
        else:
            _, rec_str, rec_x, rec_z = items[0]
        rec_vec = np.concatenate([rec_x, rec_z])
        all_equiv = all(
            _gf2_in_rowspace(stab_rref, stab_pivots, rec_vec ^ np.concatenate([ex, ez]))
            for _, _, ex, ez in items
        )
        syndrome_lookup_table[syn] = {
            "recovery_pauli": rec_str,
            "matching_single_qubit_errors": [lbl for lbl, _, _, _ in items],
            "matching_error_paulis": [ps for _, ps, _, _ in items],
            "bucket_size": len(items),
            "is_degenerate_syndrome": bool(len(items) > 1 and all_equiv),
            "unambiguously_correctable": bool(all_equiv),
        }

    single_qubit_audit: list[dict[str, Any]] = []
    recovered_count = 0
    for short_label, p_str, ex, ez, syn in all_1q_errors:
        if syn == zero_syn:
            rx = np.zeros(n, dtype=np.uint8)
            rz = np.zeros(n, dtype=np.uint8)
            r_str = "I" * n
        else:
            rx, rz, r_str = w1_decoder_map[syn]
        res_x = rx ^ ex
        res_z = rz ^ ez
        res_vec = np.concatenate([res_x, res_z])
        is_exact_identity = not bool(np.any(res_vec))
        is_in_stab = _gf2_in_rowspace(stab_rref, stab_pivots, res_vec)
        if is_in_stab:
            recovered_count += 1
        single_qubit_audit.append({
            "error_label": short_label,
            "error_pauli": p_str,
            "syndrome": syn,
            "recovery_pauli": r_str,
            "residual_pauli": _xz_to_pauli_str(res_x, res_z),
            "exact_recovery": bool(is_in_stab),
            "degenerate_stabilizer_residual": bool(is_in_stab and not is_exact_identity),
        })

    total_1q = 3 * n
    recovery_rate = float(recovered_count) / float(total_1q)

    # 5. Interactive test_error / test_errors / syndrome decoding
    decoded_queries: list[dict[str, Any]] = []
    raw_single_err = params.get("test_error")
    raw_multi_err = params.get("test_errors")
    err_specs: list[Any] = []
    if raw_single_err is not None:
        err_specs.append(raw_single_err)
    if raw_multi_err is not None:
        if not isinstance(raw_multi_err, (list, tuple)):
            raise ValueError("Parameter 'test_errors' must be a list of Pauli error specs")
        if len(raw_multi_err) > MAX_TEST_ERRORS:
            raise ValueError(f"test_errors exceeds cap <= {MAX_TEST_ERRORS}")
        err_specs.extend(raw_multi_err)

    for espec in err_specs:
        ex, ez, estr = _parse_error_spec(espec, n)
        syn = _syndrome_str(h_x, h_z, ex, ez)
        rx, rz, rstr, rwt, found = _decode_syndrome_min_weight(syn, n, h_x, h_z, w1_decoder_map)
        res_x = rx ^ ex
        res_z = rz ^ ez
        res_vec = np.concatenate([res_x, res_z])
        in_stab = bool(found and _gf2_in_rowspace(stab_rref, stab_pivots, res_vec))
        commutes_all = _syndrome_str(h_x, h_z, res_x, res_z) == zero_syn
        decoded_queries.append({
            "error_pauli": estr,
            "error_weight": int(np.sum((ex | ez) > 0)),
            "syndrome": syn,
            "recovery_pauli": rstr,
            "recovery_weight": rwt,
            "residual_pauli": _xz_to_pauli_str(res_x, res_z),
            "exact_logical_recovery": in_stab,
            "logical_error_induced": bool(found and commutes_all and not in_stab),
        })

    syndrome_decode_result: dict[str, Any] | None = None
    raw_syn = params.get("syndrome")
    if raw_syn is not None:
        if isinstance(raw_syn, str):
            syn_str = raw_syn.strip()
            if len(syn_str) != m or any(ch not in ("0", "1") for ch in syn_str):
                raise ValueError(f"Parameter 'syndrome' must be a {m}-bit binary string of 0/1, got '{raw_syn}'")
        elif isinstance(raw_syn, (list, tuple)):
            if len(raw_syn) != m:
                raise ValueError(f"Parameter 'syndrome' list must have length {m}, got {len(raw_syn)}")
            bits = [_as_int(b, f"syndrome[{i}]", min_val=0, max_val=1) for i, b in enumerate(raw_syn)]
            syn_str = "".join(str(b) for b in bits)
        else:
            raise ValueError("Parameter 'syndrome' must be a binary string or list of 0/1 ints")
        rx, rz, rstr, rwt, found = _decode_syndrome_min_weight(syn_str, n, h_x, h_z, w1_decoder_map)
        syndrome_decode_result = {
            "syndrome": syn_str,
            "solvable": found,
            "recovery_pauli": rstr if found else None,
            "recovery_weight": rwt if found else None,
            "verified_syndrome": _syndrome_str(h_x, h_z, rx, rz) if found else None,
        }

    result: dict[str, Any] = {
        "ok": True,
        "mode": "stabilizer_qec_audit",
        "code_name": code_label,
        "code_parameters": f"[[{n},{k},{d}]]",
        "n": n,
        "k": k,
        "d": d,
        "rank": rank,
        "num_generators": m,
        "redundant_generator_indices": redundant_indices,
        "generators": gen_strings,
        "commuting": True,
        "contains_minus_identity": False,
        "valid_stabilizer_code": True,
        "is_css_code": is_css,
        "is_degenerate_code": is_degenerate,
        "min_stabilizer_weight": min_stab_weight,
        "min_weight_logical_witness": min_weight_witness,
        "guaranteed_correctable_weight_t": t_correctable,
        "logical_x": logical_x_strs,
        "logical_z": logical_z_strs,
        "logical_algebra_verified": logical_algebra_verified,
        "quantum_singleton_bound": {
            "n_minus_k": singleton_lhs,
            "two_d_minus_1": singleton_rhs,
            "satisfied": bool(k == 0 or singleton_lhs >= singleton_rhs),
        },
        "quantum_hamming_bound": {
            "volume_sum": hamming_lhs,
            "syndrome_space_2_pow_n_minus_k": hamming_rhs,
            "is_perfect_code": bool(not is_degenerate and k > 0 and hamming_lhs == hamming_rhs),
        },
        "unique_nonzero_single_qubit_syndromes": len(w1_decoder_map),
        "single_qubit_errors_total": total_1q,
        "single_qubit_errors_recovered": recovered_count,
        "single_qubit_recovery_rate": recovery_rate,
        "all_single_qubit_errors_correctable": bool(recovered_count == total_1q),
        "syndrome_lookup_table": syndrome_lookup_table,
        "single_qubit_decoding_audit": single_qubit_audit,
    }
    if decoded_queries:
        result["decoded_errors"] = decoded_queries
    if syndrome_decode_result is not None:
        result["syndrome_decode"] = syndrome_decode_result
    return result


# ===========================================================================
# MODE 4: Exact Density-Matrix Kraus Noise Channels (`noisy_kraus_channel`)
# ===========================================================================
def _build_single_qubit_kraus(channel_name: str, params: dict[str, Any]) -> tuple[list[np.ndarray], dict[str, Any]]:
    ch = channel_name.strip().lower().replace("-", "_").replace(" ", "_")

    if ch == "depolarizing":
        p = _as_float(_pick(params, "p", "prob", "probability", default=0.1), "p", min_val=0.0, max_val=1.0)
        conv = _as_str(params.get("convention"), "convention", default="mixing").lower()
        if conv in ("mixing", "nielsen_chuang", "nielsen_chuang_mixing"):
            w0 = max(0.0, 1.0 - 0.75 * p)
            wp = 0.25 * p
            ops = [
                math.sqrt(w0) * _I2,
                math.sqrt(wp) * _X2,
                math.sqrt(wp) * _Y2,
                math.sqrt(wp) * _Z2,
            ]
            meta = {
                "channel": "depolarizing",
                "convention": "mixing",
                "p": p,
                "formula": "rho' = (1 - p)*rho + p*(I/2) = (1 - 3p/4)*rho + (p/4)*(X rho X + Y rho Y + Z rho Z)",
            }
            return ops, meta
        if conv in ("pauli_error", "pauli", "qiskit"):
            w0 = max(0.0, 1.0 - p)
            wp = p / 3.0
            ops = [
                math.sqrt(w0) * _I2,
                math.sqrt(wp) * _X2,
                math.sqrt(wp) * _Y2,
                math.sqrt(wp) * _Z2,
            ]
            meta = {
                "channel": "depolarizing",
                "convention": "pauli_error",
                "p": p,
                "formula": "rho' = (1 - p)*rho + (p/3)*(X rho X + Y rho Y + Z rho Z)",
            }
            return ops, meta
        raise ValueError(f"Unknown depolarizing convention '{conv}'; expected 'mixing' or 'pauli_error'")

    if ch in ("amplitude_damping", "t1", "ad"):
        raw_t = params.get("t")
        raw_t1 = _pick(params, "T1", "t1")
        if raw_t is not None or raw_t1 is not None:
            t_val = _as_float(raw_t, "t", non_negative=True)
            t1_val = _as_float(raw_t1, "T1", strictly_positive=True)
            gamma = float(-math.expm1(-t_val / t1_val)) if (t_val / t1_val) < 700.0 else 1.0
            meta: dict[str, Any] = {"channel": "amplitude_damping", "gamma": gamma, "t": t_val, "T1": t1_val}
        else:
            gamma = _as_float(_pick(params, "gamma", "p", default=0.1), "gamma", min_val=0.0, max_val=1.0)
            meta = {"channel": "amplitude_damping", "gamma": gamma}
        e0 = np.array([[1.0, 0.0], [0.0, math.sqrt(max(0.0, 1.0 - gamma))]], dtype=np.complex128)
        e1 = np.array([[0.0, math.sqrt(gamma)], [0.0, 0.0]], dtype=np.complex128)
        return [e0, e1], meta

    if ch in ("phase_damping", "dephasing", "t2", "pd"):
        raw_t = params.get("t")
        raw_t2 = _pick(params, "T2", "t2", "T_phi", "t_phi")
        if raw_t is not None or raw_t2 is not None:
            t_val = _as_float(raw_t, "t", non_negative=True)
            t2_val = _as_float(raw_t2, "T2", strictly_positive=True)
            lam = float(-math.expm1(-2.0 * t_val / t2_val)) if (2.0 * t_val / t2_val) < 700.0 else 1.0
            meta = {"channel": "phase_damping", "lam": lam, "t": t_val, "T2": t2_val}
        else:
            lam = _as_float(_pick(params, "lam", "lambda", "gamma", "p", default=0.1), "lam", min_val=0.0, max_val=1.0)
            meta = {"channel": "phase_damping", "lam": lam}
        e0 = np.array([[1.0, 0.0], [0.0, math.sqrt(max(0.0, 1.0 - lam))]], dtype=np.complex128)
        e1 = np.array([[0.0, 0.0], [0.0, math.sqrt(lam)]], dtype=np.complex128)
        return [e0, e1], meta

    if ch in ("thermal_relaxation", "t1_t2"):
        t_val = _as_float(params.get("t"), "t", non_negative=True)
        t1_val = _as_float(_pick(params, "T1", "t1"), "T1", strictly_positive=True)
        t2_val = _as_float(_pick(params, "T2", "t2"), "T2", strictly_positive=True)
        if t2_val > 2.0 * t1_val + 1e-12:
            raise ValueError(
                f"Unphysical relaxation times: T2={t2_val} exceeds quantum CPTP bound 2*T1={2.0 * t1_val}"
            )
        gamma = float(-math.expm1(-t_val / t1_val)) if (t_val / t1_val) < 700.0 else 1.0
        rate_phi = max(0.0, (1.0 / t2_val) - (0.5 / t1_val))
        lam_phi = float(-math.expm1(-2.0 * t_val * rate_phi)) if (2.0 * t_val * rate_phi) < 700.0 else 1.0
        ad_ops = [
            np.array([[1.0, 0.0], [0.0, math.sqrt(max(0.0, 1.0 - gamma))]], dtype=np.complex128),
            np.array([[0.0, math.sqrt(gamma)], [0.0, 0.0]], dtype=np.complex128),
        ]
        pd_ops = [
            np.array([[1.0, 0.0], [0.0, math.sqrt(max(0.0, 1.0 - lam_phi))]], dtype=np.complex128),
            np.array([[0.0, 0.0], [0.0, math.sqrt(lam_phi)]], dtype=np.complex128),
        ]
        # Exact composed Kraus operators E_{ab} = E^(pd)_a @ E^(ad)_b (discard exact zero matrix)
        ops = []
        for ep in pd_ops:
            for ea in ad_ops:
                prod = ep @ ea
                if float(np.linalg.norm(prod, ord="fro")) > 1e-15:
                    ops.append(prod)
        meta = {
            "channel": "thermal_relaxation",
            "t": t_val,
            "T1": t1_val,
            "T2": t2_val,
            "gamma_T1": gamma,
            "lam_Tphi": lam_phi,
        }
        return ops, meta

    if ch == "bit_flip":
        p = _as_float(_pick(params, "p", "prob", "probability", default=0.1), "p", min_val=0.0, max_val=1.0)
        return [math.sqrt(max(0.0, 1.0 - p)) * _I2, math.sqrt(p) * _X2], {"channel": "bit_flip", "p": p}

    if ch == "phase_flip":
        p = _as_float(_pick(params, "p", "prob", "probability", default=0.1), "p", min_val=0.0, max_val=1.0)
        return [math.sqrt(max(0.0, 1.0 - p)) * _I2, math.sqrt(p) * _Z2], {"channel": "phase_flip", "p": p}

    if ch == "bit_phase_flip":
        p = _as_float(_pick(params, "p", "prob", "probability", default=0.1), "p", min_val=0.0, max_val=1.0)
        return [math.sqrt(max(0.0, 1.0 - p)) * _I2, math.sqrt(p) * _Y2], {"channel": "bit_phase_flip", "p": p}

    raise ValueError(
        f"Unknown Kraus channel '{channel_name}'; supported: depolarizing, amplitude_damping, "
        "phase_damping, thermal_relaxation, bit_flip, phase_flip, bit_phase_flip, custom_kraus"
    )


def _apply_1q_kraus_to_dm(rho: np.ndarray, num_qubits: int, kraus_ops: Sequence[np.ndarray], target: int) -> np.ndarray:
    """Apply single-qubit Kraus channel {E_k} to qubit `target` of n-qubit density matrix `rho`."""
    rho_t = rho.reshape((2,) * (2 * num_qubits))
    out_t = np.zeros_like(rho_t)
    for ek in kraus_ops:
        tmp = np.tensordot(ek, rho_t, axes=([1], [target]))
        tmp = np.moveaxis(tmp, 0, target)
        tmp = np.tensordot(ek.conj(), tmp, axes=([1], [num_qubits + target]))
        tmp = np.moveaxis(tmp, 0, num_qubits + target)
        out_t += tmp
    out = out_t.reshape(1 << num_qubits, 1 << num_qubits)
    return 0.5 * (out + out.conj().T)


def _uhlmann_fidelity(rho_a: np.ndarray, rho_b: np.ndarray) -> float:
    """Exact Uhlmann-Jozsa quantum state fidelity F(rho_a, rho_b) = (Tr sqrt(sqrt(rho_a) rho_b sqrt(rho_a)))^2."""
    ra = 0.5 * (rho_a + rho_a.conj().T)
    rb = 0.5 * (rho_b + rho_b.conj().T)
    evals, evecs = np.linalg.eigh(ra)
    sqrt_ra = (evecs * np.sqrt(np.maximum(0.0, evals))) @ evecs.conj().T
    m = sqrt_ra @ rb @ sqrt_ra
    m = 0.5 * (m + m.conj().T)
    m_evals = np.maximum(0.0, np.linalg.eigvalsh(m))
    f_sqrt = float(np.sum(np.sqrt(m_evals)))
    return float(min(1.0, max(0.0, f_sqrt * f_sqrt)))


def _dm_metrics(rho: np.ndarray, ref_rho: np.ndarray) -> dict[str, Any]:
    r = 0.5 * (rho + rho.conj().T)
    evals = np.linalg.eigvalsh(r)
    min_ev = float(evals[0])
    pos_ev = evals[evals > 1e-15]
    vn_bits = float(-np.sum(pos_ev * np.log2(pos_ev))) if pos_ev.size > 0 else 0.0
    purity = float(np.sum(evals * evals))
    off_diag = r - np.diag(np.diag(r))
    l1_coh = float(np.sum(np.abs(off_diag)))
    fid = _uhlmann_fidelity(ref_rho, r)
    diff = ref_rho - r
    diff = 0.5 * (diff + diff.conj().T)
    trace_dist = float(0.5 * np.sum(np.abs(np.linalg.eigvalsh(diff))))
    return {
        "trace": float(np.trace(r).real),
        "min_eigenvalue": min_ev,
        "purity": purity,
        "von_neumann_entropy_bits": vn_bits,
        "l1_coherence": l1_coh,
        "fidelity": fid,
        "trace_distance": trace_dist,
    }


def _parse_custom_kraus_ops(raw_ops: Any, expected_dim: int) -> list[np.ndarray]:
    if not isinstance(raw_ops, (list, tuple)) or len(raw_ops) == 0:
        raise ValueError("Parameter 'kraus_operators' must be a non-empty list of square matrices")
    if len(raw_ops) > MAX_KRAUS_OPS:
        raise ValueError(f"kraus_operators exceeds cap <= {MAX_KRAUS_OPS}")
    ops: list[np.ndarray] = []
    for k_idx, mat_raw in enumerate(raw_ops):
        if not isinstance(mat_raw, (list, tuple)) or len(mat_raw) != expected_dim:
            raise ValueError(f"kraus_operators[{k_idx}] must be {expected_dim}x{expected_dim}")
        mat = np.empty((expected_dim, expected_dim), dtype=np.complex128)
        for r, row in enumerate(mat_raw):
            if not isinstance(row, (list, tuple)) or len(row) != expected_dim:
                raise ValueError(f"kraus_operators[{k_idx}] row {r} must have length {expected_dim}")
            for c, entry in enumerate(row):
                mat[r, c] = _parse_complex(entry, f"kraus_operators[{k_idx}][{r}][{c}]")
        ops.append(mat)
    return ops


def solve_noisy_kraus_channel(params: dict[str, Any]) -> dict[str, Any]:
    _validate_common_hazard_keys(params, max_qubits=MAX_DM_QUBITS)

    raw_dm = params.get("density_matrix")
    raw_sv = _pick(params, "statevector", "initial_state")
    raw_preset = params.get("preset")
    raw_gates = _pick(params, "gates", "circuit")
    raw_n = _pick(params, "num_qubits", "n_qubits", "n")
    inferred_n = _as_int(raw_n, "num_qubits", min_val=MIN_QUBITS, max_val=MAX_DM_QUBITS) if raw_n is not None else None

    if raw_dm is not None:
        rho0, num_qubits = _parse_density_matrix(raw_dm, inferred_n, "density_matrix")
    else:
        init_psi: np.ndarray | None = None
        is_max_mixed = False
        if raw_sv is not None:
            init_psi, inferred_n = _parse_statevector(raw_sv, inferred_n, "statevector", max_qubits=MAX_DM_QUBITS)
        elif raw_preset is not None:
            preset_str = _as_str(raw_preset, "preset")
            if preset_str.lower() in ("maximally_mixed", "mixed"):
                is_max_mixed = True
                n_m = 1 if inferred_n is None else inferred_n
                rho0 = np.eye(1 << n_m, dtype=np.complex128) / float(1 << n_m)
                num_qubits = n_m
            else:
                init_psi, inferred_n = _preset_statevector(preset_str, inferred_n)
        if not is_max_mixed:
            if inferred_n is None:
                num_qubits = 1
                if raw_gates is None and init_psi is None:
                    init_psi, _ = _preset_statevector("plus", 1)
            else:
                num_qubits = inferred_n
            if raw_gates is not None:
                sim = _simulate_circuit_core(num_qubits, raw_gates, initial_psi=init_psi)
                psi0 = sim["psi"]
            elif init_psi is not None:
                psi0 = init_psi
            else:
                psi0 = np.zeros(1 << num_qubits, dtype=np.complex128)
                psi0[0] = 1.0
            rho0 = np.outer(psi0, psi0.conj())

    # Optional reference/target state for fidelity
    raw_target_dm = params.get("target_density_matrix")
    raw_target_sv = params.get("target_state")
    if raw_target_dm is not None:
        ref_rho, _ = _parse_density_matrix(raw_target_dm, num_qubits, "target_density_matrix")
    elif raw_target_sv is not None:
        t_psi, _ = _parse_statevector(raw_target_sv, num_qubits, "target_state", max_qubits=MAX_DM_QUBITS)
        ref_rho = np.outer(t_psi, t_psi.conj())
    else:
        ref_rho = rho0

    channel_name = _as_str(_pick(params, "channel", "op", default="depolarizing"), "channel")
    ch_key = channel_name.lower().replace("-", "_").replace(" ", "_")

    # Target qubits (for single-qubit channels)
    raw_targets = _pick(params, "target_qubits", "qubits")
    if raw_targets is None or isinstance(raw_targets, (int, np.integer)):
        target_qubits = list(range(num_qubits))
    else:
        if not isinstance(raw_targets, (list, tuple)) or len(raw_targets) == 0:
            raise ValueError("Parameter 'target_qubits' must be a non-empty list of qubit indices")
        target_qubits = [
            _as_int(q, f"target_qubits[{i}]", min_val=0, max_val=num_qubits - 1)
            for i, q in enumerate(raw_targets)
        ]
        if len(set(target_qubits)) != len(target_qubits):
            raise ValueError(f"Parameter 'target_qubits' contains duplicates: {target_qubits}")

    if ch_key == "custom_kraus":
        dim = 1 << num_qubits
        kraus_ops = _parse_custom_kraus_ops(params.get("kraus_operators"), dim)
        completeness = sum((ek.conj().T @ ek for ek in kraus_ops), np.zeros((dim, dim), dtype=np.complex128))
        completeness_err = float(np.linalg.norm(completeness - np.eye(dim, dtype=np.complex128), ord="fro"))
        if completeness_err > 1e-6:
            raise ValueError(
                f"Custom Kraus operators are not trace-preserving (||sum E_k^dag E_k - I||_F={completeness_err:.3e})"
            )
        rho_out = sum((ek @ rho0 @ ek.conj().T for ek in kraus_ops), np.zeros_like(rho0))
        rho_out = 0.5 * (rho_out + rho_out.conj().T)
        channel_meta: dict[str, Any] = {"channel": "custom_kraus", "num_kraus_ops": len(kraus_ops)}
        is_1q_channel = False
    else:
        kraus_ops, channel_meta = _build_single_qubit_kraus(channel_name, params)
        completeness = sum((ek.conj().T @ ek for ek in kraus_ops), np.zeros((2, 2), dtype=np.complex128))
        completeness_err = float(np.linalg.norm(completeness - _I2, ord="fro"))
        rho_out = rho0.copy()
        for q in target_qubits:
            rho_out = _apply_1q_kraus_to_dm(rho_out, num_qubits, kraus_ops, q)
        channel_meta["num_kraus_ops"] = len(kraus_ops)
        is_1q_channel = True

    herm_err = float(np.linalg.norm(rho_out - rho_out.conj().T, ord="fro"))
    init_m = _dm_metrics(rho0, ref_rho)
    final_m = _dm_metrics(rho_out, ref_rho)

    # Optional multi-step repeated channel decay curve
    trajectory: list[dict[str, Any]] | None = None
    raw_decay_steps = _pick(params, "decay_steps", "steps")
    raw_time_points = params.get("time_points")

    if raw_time_points is not None:
        if not is_1q_channel or ch_key not in ("amplitude_damping", "phase_damping", "dephasing", "t1", "t2", "ad", "pd", "thermal_relaxation", "t1_t2"):
            raise ValueError("Parameter 'time_points' requires a time-parameterized relaxation/dephasing channel")
        if not isinstance(raw_time_points, (list, tuple)) or len(raw_time_points) == 0:
            raise ValueError("Parameter 'time_points' must be a non-empty list of non-negative times")
        if len(raw_time_points) > MAX_DECAY_STEPS:
            raise ValueError(f"time_points exceeds cap <= {MAX_DECAY_STEPS}")
        trajectory = []
        for idx_t, t_raw in enumerate(raw_time_points):
            tv = _as_float(t_raw, f"time_points[{idx_t}]", non_negative=True)
            step_params = dict(params)
            step_params["t"] = tv
            step_ops, _ = _build_single_qubit_kraus(channel_name, step_params)
            r_cur = rho0.copy()
            for q in target_qubits:
                r_cur = _apply_1q_kraus_to_dm(r_cur, num_qubits, step_ops, q)
            sm = _dm_metrics(r_cur, ref_rho)
            point: dict[str, Any] = {
                "t": tv,
                "fidelity": sm["fidelity"],
                "purity": sm["purity"],
                "l1_coherence": sm["l1_coherence"],
                "von_neumann_entropy_bits": sm["von_neumann_entropy_bits"],
            }
            if num_qubits == 1:
                point["excited_population"] = float(r_cur[1, 1].real)
            trajectory.append(point)
    elif raw_decay_steps is not None:
        n_steps = _as_int(raw_decay_steps, "decay_steps", min_val=1, max_val=MAX_DECAY_STEPS)
        trajectory = [
            {
                "step": 0,
                "fidelity": init_m["fidelity"],
                "purity": init_m["purity"],
                "l1_coherence": init_m["l1_coherence"],
                "von_neumann_entropy_bits": init_m["von_neumann_entropy_bits"],
            }
        ]
        r_cur = rho0.copy()
        for step in range(1, n_steps + 1):
            if is_1q_channel:
                for q in target_qubits:
                    r_cur = _apply_1q_kraus_to_dm(r_cur, num_qubits, kraus_ops, q)
            else:
                r_cur = sum((ek @ r_cur @ ek.conj().T for ek in kraus_ops), np.zeros_like(r_cur))
                r_cur = 0.5 * (r_cur + r_cur.conj().T)
            sm = _dm_metrics(r_cur, ref_rho)
            trajectory.append({
                "step": step,
                "fidelity": sm["fidelity"],
                "purity": sm["purity"],
                "l1_coherence": sm["l1_coherence"],
                "von_neumann_entropy_bits": sm["von_neumann_entropy_bits"],
            })

    trace_preserving = bool(completeness_err < 1e-10)
    psd_ok = bool(final_m["min_eigenvalue"] >= -1e-11)
    cptp_verified = bool(
        trace_preserving and abs(final_m["trace"] - 1.0) < 1e-11 and herm_err < 1e-11 and psd_ok
    )

    include_dm = _as_bool(params.get("include_density_matrix"), "include_density_matrix", default=(num_qubits <= 3))
    if include_dm and num_qubits > 4:
        raise ValueError("include_density_matrix=True is capped at num_qubits <= 4 to keep JSON compact")

    result: dict[str, Any] = {
        "ok": True,
        "mode": "noisy_kraus_channel",
        "num_qubits": num_qubits,
        "target_qubits": target_qubits,
        "channel_info": channel_meta,
        "kraus_completeness_error": completeness_err,
        "trace_preserving": trace_preserving,
        "output_trace": final_m["trace"],
        "hermiticity_error": herm_err,
        "min_eigenvalue": final_m["min_eigenvalue"],
        "positive_semidefinite": psd_ok,
        "cptp_verified": cptp_verified,
        "state_fidelity": final_m["fidelity"],
        "trace_distance": final_m["trace_distance"],
        "initial_purity": init_m["purity"],
        "final_purity": final_m["purity"],
        "purity_loss": float(init_m["purity"] - final_m["purity"]),
        "initial_von_neumann_entropy_bits": init_m["von_neumann_entropy_bits"],
        "final_von_neumann_entropy_bits": final_m["von_neumann_entropy_bits"],
        "initial_l1_coherence": init_m["l1_coherence"],
        "final_l1_coherence": final_m["l1_coherence"],
    }
    if num_qubits == 1:
        b0 = [float(np.trace(rho0 @ _X2).real), float(np.trace(rho0 @ _Y2).real), float(np.trace(rho0 @ _Z2).real)]
        b1 = [float(np.trace(rho_out @ _X2).real), float(np.trace(rho_out @ _Y2).real), float(np.trace(rho_out @ _Z2).real)]
        result["initial_bloch_vector"] = b0
        result["final_bloch_vector"] = b1
        result["initial_bloch_radius"] = math.sqrt(sum(c * c for c in b0))
        result["final_bloch_radius"] = math.sqrt(sum(c * c for c in b1))
        result["initial_excited_population"] = float(rho0[1, 1].real)
        result["final_excited_population"] = float(rho_out[1, 1].real)
    if include_dm:
        result["final_density_matrix"] = _serialize_complex_matrix(rho_out)
    if trajectory is not None:
        result["decoherence_trajectory"] = trajectory
    return result


# ===========================================================================
# MODE 5: Exact QAOA / Ising Expectation Engine (`qaoa_ising_expectation`)
# ===========================================================================
def _parse_weighted_edges(raw_edges: Any, num_vertices: int | None) -> tuple[int, list[tuple[int, int, float]]]:
    if not isinstance(raw_edges, (list, tuple)) or len(raw_edges) == 0:
        raise ValueError("Parameter 'edges' must be a non-empty list of [u, v] or [u, v, weight] entries")
    if len(raw_edges) > 256:
        raise ValueError("Edge count exceeds safety cap <= 256")
    edges: list[tuple[int, int, float]] = []
    max_v = -1
    for idx, edge in enumerate(raw_edges):
        if isinstance(edge, dict):
            u = _as_int(_pick(edge, "u", "src", "i"), f"edges[{idx}].u", min_val=0, max_val=MAX_QAOA_VERTICES - 1)
            v = _as_int(_pick(edge, "v", "dst", "j"), f"edges[{idx}].v", min_val=0, max_val=MAX_QAOA_VERTICES - 1)
            w = _as_float(_pick(edge, "weight", "w", "J", default=1.0), f"edges[{idx}].weight")
        elif isinstance(edge, (list, tuple)) and len(edge) in (2, 3):
            u = _as_int(edge[0], f"edges[{idx}][0]", min_val=0, max_val=MAX_QAOA_VERTICES - 1)
            v = _as_int(edge[1], f"edges[{idx}][1]", min_val=0, max_val=MAX_QAOA_VERTICES - 1)
            w = _as_float(edge[2], f"edges[{idx}][2]") if len(edge) == 3 else 1.0
        else:
            raise ValueError(f"edges[{idx}] must be [u, v], [u, v, weight], or {{u, v, weight}}")
        if u == v:
            raise ValueError(f"Self-loop edge ({u}, {v}) at edges[{idx}] is not allowed")
        max_v = max(max_v, u, v)
        edges.append((u, v, w))

    n = (max_v + 1) if num_vertices is None else num_vertices
    if n < MIN_QAOA_VERTICES or n > MAX_QAOA_VERTICES:
        raise ValueError(f"num_vertices={n} outside allowed range [{MIN_QAOA_VERTICES}, {MAX_QAOA_VERTICES}]")
    if max_v >= n:
        raise ValueError(f"Edge references vertex {max_v}, which exceeds num_vertices={n}")
    return n, edges


def _qaoa_statevector_and_expectation(
    n: int,
    diag_cost: np.ndarray,
    gammas: Sequence[float],
    betas: Sequence[float],
) -> tuple[np.ndarray, float, float]:
    """Exact O(p * n * 2^n) QAOA statevector evolution and expectation <H_C>."""
    dim = 1 << n
    psi = np.full(dim, 1.0 / math.sqrt(float(dim)), dtype=np.complex128)
    for gamma, beta in zip(gammas, betas):
        # Cost phase unitary: exp(-i * gamma * H_C)
        psi = psi * np.exp(-1.0j * gamma * diag_cost)
        # Mixer unitary: prod_j exp(-i * beta * X_j) = prod_j Rx(2 * beta)
        rx_2b = _rx_mat(2.0 * beta)
        psi_t = psi.reshape((2,) * n)
        for q in range(n):
            psi_t = _apply_1q_state(psi_t, rx_2b, q)
        psi = psi_t.reshape(dim)
    probs = np.abs(psi) ** 2
    prob_sum = float(np.sum(probs))
    probs_norm = probs / prob_sum if prob_sum > 0.0 else probs
    exp_val = float(np.dot(probs_norm, diag_cost))
    var_val = float(max(0.0, np.dot(probs_norm, (diag_cost - exp_val) ** 2)))
    return psi, exp_val, var_val


def _deterministic_nelder_mead(
    obj_fn: Any,
    x0: np.ndarray,
    *,
    step_scale: float = 0.25,
    max_evals: int = MAX_QAOA_OPT_EVALS,
) -> tuple[np.ndarray, float, int]:
    """Pure-NumPy deterministic Nelder-Mead minimization with strict evaluation budget."""
    d = len(x0)
    simplex = np.tile(x0.astype(np.float64), (d + 1, 1))
    for i in range(d):
        simplex[i + 1, i] += step_scale

    vals = np.array([float(obj_fn(simplex[i])) for i in range(d + 1)], dtype=np.float64)
    evals = d + 1

    while evals < max_evals:
        order = np.argsort(vals)
        simplex = simplex[order]
        vals = vals[order]
        if float(vals[-1] - vals[0]) < 1e-12 and float(np.max(np.abs(simplex - simplex[0]))) < 1e-9:
            break
        centroid = np.mean(simplex[:-1], axis=0)

        # Reflection
        xr = centroid + 1.0 * (centroid - simplex[-1])
        fr = float(obj_fn(xr))
        evals += 1
        if vals[0] <= fr < vals[-2]:
            simplex[-1], vals[-1] = xr, fr
            continue
        if fr < vals[0]:
            if evals < max_evals:
                xe = centroid + 2.0 * (xr - centroid)
                fe = float(obj_fn(xe))
                evals += 1
                if fe < fr:
                    simplex[-1], vals[-1] = xe, fe
                    continue
            simplex[-1], vals[-1] = xr, fr
            continue

        # Contraction
        if evals >= max_evals:
            break
        if fr < vals[-1]:
            xc = centroid + 0.5 * (xr - centroid)
            fc = float(obj_fn(xc))
            evals += 1
            if fc <= fr:
                simplex[-1], vals[-1] = xc, fc
                continue
        else:
            xc = centroid - 0.5 * (centroid - simplex[-1])
            fc = float(obj_fn(xc))
            evals += 1
            if fc < vals[-1]:
                simplex[-1], vals[-1] = xc, fc
                continue

        # Shrink
        for i in range(1, d + 1):
            if evals >= max_evals:
                break
            simplex[i] = simplex[0] + 0.5 * (simplex[i] - simplex[0])
            vals[i] = float(obj_fn(simplex[i]))
            evals += 1

    best = int(np.argmin(vals))
    return simplex[best].copy(), float(vals[best]), evals


def solve_qaoa_ising_expectation(params: dict[str, Any]) -> dict[str, Any]:
    _validate_common_hazard_keys(params, max_qubits=MAX_QAOA_VERTICES)

    problem_type = _as_str(_pick(params, "problem_type", "op", default="maxcut"), "problem_type").lower()
    if problem_type not in ("maxcut", "ising"):
        raise ValueError(f"Unknown problem_type '{problem_type}'; expected 'maxcut' or 'ising'")

    raw_n = _pick(params, "num_vertices", "num_qubits", "n_qubits", "n")
    inferred_n = (
        _as_int(raw_n, "num_vertices", min_val=MIN_QAOA_VERTICES, max_val=MAX_QAOA_VERTICES)
        if raw_n is not None
        else None
    )

    raw_preset = _pick(params, "graph_preset", "preset")
    raw_edges = _pick(params, "edges", "couplings", "J")
    raw_fields = _pick(params, "fields", "h")
    c0 = _as_float(_pick(params, "offset", "c0", default=0.0), "offset")

    edges: list[tuple[int, int, float]] = []
    if raw_edges is not None:
        n, edges = _parse_weighted_edges(raw_edges, inferred_n)
    elif raw_preset is not None:
        pkey = _as_str(raw_preset, "graph_preset").lower().replace("-", "_").replace(" ", "_")
        if pkey not in _QAOA_GRAPH_PRESETS:
            raise ValueError(
                f"Unknown graph_preset '{raw_preset}'; supported: {', '.join(sorted(_QAOA_GRAPH_PRESETS))}"
            )
        pn, pedges = _QAOA_GRAPH_PRESETS[pkey]
        if inferred_n is not None and inferred_n != pn:
            raise ValueError(f"graph_preset '{raw_preset}' has {pn} vertices, got num_vertices={inferred_n}")
        n, edges = pn, list(pedges)
    elif problem_type == "ising" and raw_fields is not None:
        if not isinstance(raw_fields, (list, tuple)):
            raise ValueError("Parameter 'fields' must be a list of numbers")
        n = len(raw_fields) if inferred_n is None else inferred_n
        if n < MIN_QAOA_VERTICES or n > MAX_QAOA_VERTICES:
            raise ValueError(f"num_vertices={n} outside [{MIN_QAOA_VERTICES}, {MAX_QAOA_VERTICES}]")
    else:
        raise ValueError("Must provide 'edges' (or 'couplings') or 'graph_preset' (e.g. 'triangle', 'square', 'petersen')")

    fields = np.zeros(n, dtype=np.float64)
    if raw_fields is not None:
        if not isinstance(raw_fields, (list, tuple)) or len(raw_fields) != n:
            raise ValueError(f"Parameter 'fields' must be a list of length num_vertices={n}")
        for i, hv in enumerate(raw_fields):
            fields[i] = _as_float(hv, f"fields[{i}]")

    # Build exact diagonal cost spectrum H_C(z) over all 2^n bitstrings
    dim = 1 << n
    idx = np.arange(dim, dtype=np.int32)
    diag_cost = np.full(dim, c0, dtype=np.float64)

    if problem_type == "maxcut":
        for u, v, w in edges:
            bu = (idx >> (n - 1 - u)) & 1
            bv = (idx >> (n - 1 - v)) & 1
            diag_cost += w * (bu != bv).astype(np.float64)
    else:
        for u, v, j_uv in edges:
            su = 1.0 - 2.0 * ((idx >> (n - 1 - u)) & 1).astype(np.float64)
            sv = 1.0 - 2.0 * ((idx >> (n - 1 - v)) & 1).astype(np.float64)
            diag_cost += j_uv * su * sv
        for u in range(n):
            if fields[u] != 0.0:
                su = 1.0 - 2.0 * ((idx >> (n - 1 - u)) & 1).astype(np.float64)
                diag_cost += fields[u] * su

    exact_min = float(np.min(diag_cost))
    exact_max = float(np.max(diag_cost))
    rand_exp = float(np.mean(diag_cost))

    min_mask = np.isclose(diag_cost, exact_min, atol=1e-12)
    max_mask = np.isclose(diag_cost, exact_max, atol=1e-12)
    min_indices = np.flatnonzero(min_mask)
    max_indices = np.flatnonzero(max_mask)

    # Parse (gammas, betas) or run deterministic optimization
    optimize_flag = _as_bool(params.get("optimize"), "optimize", default=False)
    raw_gammas = params.get("gammas")
    raw_betas = params.get("betas")
    if raw_gammas is None and "gamma" in params and params["gamma"] is not None:
        raw_gammas = [params["gamma"]]
    if raw_betas is None and "beta" in params and params["beta"] is not None:
        raw_betas = [params["beta"]]

    opt_info: dict[str, Any] | None = None
    if raw_gammas is not None or raw_betas is not None:
        if raw_gammas is None or raw_betas is None:
            raise ValueError("Both 'gammas' and 'betas' must be supplied together")
        if not isinstance(raw_gammas, (list, tuple)) or not isinstance(raw_betas, (list, tuple)):
            raise ValueError("'gammas' and 'betas' must be lists of finite floats")
        if len(raw_gammas) == 0 or len(raw_gammas) != len(raw_betas):
            raise ValueError("'gammas' and 'betas' must be non-empty lists of equal length")
        if len(raw_gammas) > MAX_QAOA_LAYERS:
            raise ValueError(f"QAOA layer depth p={len(raw_gammas)} exceeds cap <= {MAX_QAOA_LAYERS}")
        gammas = [_as_float(g, f"gammas[{i}]") for i, g in enumerate(raw_gammas)]
        betas = [_as_float(b, f"betas[{i}]") for i, b in enumerate(raw_betas)]
        p_layers = len(gammas)
    else:
        p_layers = _as_int(_pick(params, "p", "layers", "num_layers", default=1), "p", min_val=1, max_val=MAX_QAOA_LAYERS)
        optimize_flag = True
        gammas = [0.4 * (k + 1) / p_layers for k in range(p_layers)]
        betas = [0.3 * (p_layers - k) / p_layers for k in range(p_layers)]

    if optimize_flag:
        sign_obj = -1.0 if problem_type == "maxcut" else 1.0

        def _obj(vec: np.ndarray) -> float:
            gs = vec[:p_layers]
            bs = vec[p_layers:]
            _, ev, _ = _qaoa_statevector_and_expectation(n, diag_cost, gs, bs)
            return sign_obj * ev

        # Deterministic coarse seed search for p=1 before Nelder-Mead refinement
        best_x = np.array(gammas + betas, dtype=np.float64)
        best_f = _obj(best_x)
        used_evals = 1
        if p_layers == 1:
            g_grid = np.linspace(0.15, math.pi - 0.15, 7)
            b_grid = np.linspace(0.1, 0.5 * math.pi - 0.1, 7)
            for gv in g_grid:
                for bv in b_grid:
                    cand = np.array([float(gv), float(bv)], dtype=np.float64)
                    fv = _obj(cand)
                    used_evals += 1
                    if fv < best_f:
                        best_f = fv
                        best_x = cand
        rem_budget = max(20, MAX_QAOA_OPT_EVALS - used_evals)
        opt_x, _, nm_evals = _deterministic_nelder_mead(_obj, best_x, step_scale=0.2, max_evals=rem_budget)
        gammas = [float(v) for v in opt_x[:p_layers]]
        betas = [float(v) for v in opt_x[p_layers:]]
        opt_info = {
            "optimized": True,
            "total_evaluations": used_evals + nm_evals,
            "optimized_gammas": gammas,
            "optimized_betas": betas,
        }

    psi, exp_val, var_val = _qaoa_statevector_and_expectation(n, diag_cost, gammas, betas)
    norm = float(np.linalg.norm(psi))
    if exp_val > exact_max and exp_val - exact_max < 1e-11:
        exp_val = exact_max
    elif exp_val < exact_min and exact_min - exp_val < 1e-11:
        exp_val = exact_min
    probs = np.abs(psi) ** 2
    probs = probs / float(np.sum(probs))

    ground_prob = float(np.sum(probs[min_mask]))
    max_prob = float(np.sum(probs[max_mask]))

    # Top 8 highest-probability computational basis states
    top_k = min(8, dim)
    top_order = np.argsort(probs)[::-1][:top_k]
    top_bitstrings = [
        {
            "bitstring": format(int(i), f"0{n}b"),
            "probability": float(probs[int(i)]),
            "cost": float(diag_cost[int(i)]),
        }
        for i in top_order
    ]

    result: dict[str, Any] = {
        "ok": True,
        "mode": "qaoa_ising_expectation",
        "problem_type": problem_type,
        "num_vertices": n,
        "num_edges": len(edges),
        "p_layers": p_layers,
        "gammas": gammas,
        "betas": betas,
        "state_norm": norm,
        "expectation_value": exp_val,
        "variance": var_val,
        "std_dev": math.sqrt(var_val),
        "random_uniform_expectation": rand_exp,
        "exact_min_energy": exact_min,
        "exact_max_energy": exact_max,
        "ground_state_energy": exact_min,
        "ground_state_overlap_probability": ground_prob,
        "ground_state_bitstrings": [format(int(i), f"0{n}b") for i in min_indices[:16]],
        "ground_state_degeneracy": int(min_indices.size),
        "top_bitstrings": top_bitstrings,
        "unitary_norm_verified": bool(abs(norm - 1.0) < 1e-11),
    }

    if problem_type == "maxcut":
        if exact_max > 0.0:
            approx_ratio = exp_val / exact_max
        elif abs(exact_max) < 1e-15 and abs(exp_val) < 1e-12:
            approx_ratio = 1.0
        else:
            approx_ratio = 0.0
        denom_gain = exact_max - rand_exp
        gain_over_rand = ((exp_val - rand_exp) / denom_gain) if abs(denom_gain) > 1e-12 else 1.0
        result["exact_max_cut_value"] = exact_max
        result["approximation_ratio"] = approx_ratio
        result["random_approximation_ratio"] = (rand_exp / exact_max) if exact_max > 0.0 else 0.0
        result["normalized_gain_over_random"] = gain_over_rand
        result["beats_random_guess"] = bool(exp_val > rand_exp + 1e-12)
        result["optimal_cut_overlap_probability"] = max_prob
        result["optimal_cut_bitstrings"] = [format(int(i), f"0{n}b") for i in max_indices[:16]]
        result["optimal_cut_degeneracy"] = int(max_indices.size)
    else:
        gap = exp_val - exact_min
        span = exact_max - exact_min
        norm_ratio = ((exact_max - exp_val) / span) if span > 1e-12 else 1.0
        result["energy_gap_to_ground"] = gap
        result["normalized_ground_approximation_ratio"] = norm_ratio
        result["beats_random_guess"] = bool(exp_val < rand_exp - 1e-12)

    if opt_info is not None:
        result["optimization"] = opt_info
    return result


# ===========================================================================
# Unified Fail-Closed Dispatchers & Aliases
# ===========================================================================
def tool_quantum_circuits_and_qec_oracle(mode: str, params: dict[str, Any]) -> dict[str, Any]:
    """Direct `(mode, params)` dispatcher returning strictly finite JSON-verified dicts."""
    try:
        if not isinstance(mode, str):
            return _fail(f"Parameter 'mode' must be a string, got {type(mode).__name__}")
        if len(mode) > MAX_STRING_LEN:
            return _fail(f"Parameter 'mode' exceeds maximum length ({MAX_STRING_LEN})")
        if not isinstance(params, dict):
            return _fail(f"Parameter 'params' must be a dictionary, got {type(params).__name__}")

        _validate_input_tree(params)

        m = mode.lower().strip()
        if m == "simulate_statevector":
            return _finalize_result(solve_simulate_statevector(params))
        if m == "entanglement_and_reduced_dm":
            return _finalize_result(solve_entanglement_and_reduced_dm(params))
        if m == "stabilizer_qec_audit":
            return _finalize_result(solve_stabilizer_qec_audit(params))
        if m == "noisy_kraus_channel":
            return _finalize_result(solve_noisy_kraus_channel(params))
        if m == "qaoa_ising_expectation":
            return _finalize_result(solve_qaoa_ising_expectation(params))
        return _fail(
            f"Unknown quantum_circuits_and_qec_oracle mode '{m}'; expected one of: "
            "simulate_statevector, entanglement_and_reduced_dm, stabilizer_qec_audit, "
            "noisy_kraus_channel, qaoa_ising_expectation"
        )
    except Exception as exc:
        return _fail(f"{type(exc).__name__}: {exc}")


def run_quantum_circuits_and_qec_oracle(args: dict[str, Any] | str) -> dict[str, Any]:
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

        return tool_quantum_circuits_and_qec_oracle(mode, params)
    except Exception as exc:
        return _fail(f"{type(exc).__name__}: {exc}")


run_tool = run_quantum_circuits_and_qec_oracle


# ===========================================================================
# Canonical Demo Suite & CLI (`demo`, `schema`, `run`)
# ===========================================================================
def run_canonical_demo() -> dict[str, Any]:
    """Run deterministic end-to-end verification benchmarks across all 5 quantum oracle modes."""
    bell_sim = tool_quantum_circuits_and_qec_oracle(
        "simulate_statevector",
        {
            "num_qubits": 2,
            "gates": [{"gate": "H", "target": 0}, {"gate": "CNOT", "control": 0, "target": 1}],
            "pauli_observables": ["ZZ", "XX", "YY"],
            "target_state": "bell_phi_plus",
        },
    )
    bell_ent = tool_quantum_circuits_and_qec_oracle(
        "entanglement_and_reduced_dm",
        {
            "num_qubits": 2,
            "gates": [{"gate": "H", "target": 0}, {"gate": "CNOT", "control": 0, "target": 1}],
            "subsystem_a": [0],
        },
    )
    ghz_ent = tool_quantum_circuits_and_qec_oracle(
        "entanglement_and_reduced_dm",
        {"preset": "ghz", "num_qubits": 4, "subsystem_a": [0, 1]},
    )
    qec_513 = tool_quantum_circuits_and_qec_oracle("stabilizer_qec_audit", {"code": "five_qubit"})
    qec_713 = tool_quantum_circuits_and_qec_oracle("stabilizer_qec_audit", {"code": "steane"})
    qec_913 = tool_quantum_circuits_and_qec_oracle("stabilizer_qec_audit", {"code": "shor"})
    kraus_ad = tool_quantum_circuits_and_qec_oracle(
        "noisy_kraus_channel",
        {"channel": "amplitude_damping", "preset": "one", "t": 1.0, "T1": 1.0},
    )
    qaoa_tri = tool_quantum_circuits_and_qec_oracle(
        "qaoa_ising_expectation",
        {"graph_preset": "triangle", "p": 1, "optimize": True},
    )

    tsirelson = 2.0 * math.sqrt(2.0)
    checks = {
        "bell_statevector_exact": bool(
            bell_sim.get("ok")
            and abs(bell_sim.get("state_fidelity", 0.0) - 1.0) < 1e-12
            and abs(bell_sim.get("pauli_expectations", {}).get("ZZ", 0.0) - 1.0) < 1e-12
            and abs(bell_sim.get("pauli_expectations", {}).get("XX", 0.0) - 1.0) < 1e-12
            and abs(bell_sim.get("pauli_expectations", {}).get("YY", 0.0) + 1.0) < 1e-12
        ),
        "bell_entanglement_and_chsh_tsirelson": bool(
            bell_ent.get("ok")
            and abs(bell_ent.get("von_neumann_entropy_bits", 0.0) - 1.0) < 1e-12
            and abs(bell_ent.get("wootters_concurrence", 0.0) - 1.0) < 1e-12
            and abs(bell_ent.get("chsh_value", 0.0) - tsirelson) < 1e-12
        ),
        "ghz4_entanglement_1bit": bool(
            ghz_ent.get("ok")
            and abs(ghz_ent.get("von_neumann_entropy_bits", 0.0) - 1.0) < 1e-12
            and abs(ghz_ent.get("purity", 0.0) - 0.5) < 1e-12
        ),
        "qec_513_perfect_recovery": bool(
            qec_513.get("ok")
            and qec_513.get("code_parameters") == "[[5,1,3]]"
            and qec_513.get("single_qubit_recovery_rate") == 1.0
        ),
        "qec_713_steane_recovery": bool(
            qec_713.get("ok")
            and qec_713.get("code_parameters") == "[[7,1,3]]"
            and qec_713.get("single_qubit_recovery_rate") == 1.0
        ),
        "qec_913_shor_degenerate_recovery": bool(
            qec_913.get("ok")
            and qec_913.get("code_parameters") == "[[9,1,3]]"
            and qec_913.get("is_degenerate_code") is True
            and qec_913.get("single_qubit_recovery_rate") == 1.0
        ),
        "kraus_t1_cptp_exact": bool(
            kraus_ad.get("ok")
            and kraus_ad.get("cptp_verified") is True
            and abs(kraus_ad.get("final_excited_population", 0.0) - math.exp(-1.0)) < 1e-12
        ),
        "qaoa_triangle_optimal_ratio": bool(
            qaoa_tri.get("ok")
            and abs(qaoa_tri.get("exact_max_cut_value", 0.0) - 2.0) < 1e-12
            and qaoa_tri.get("approximation_ratio", 0.0) > 0.9999
        ),
    }
    all_ok = all(checks.values())
    return _finalize_result({
        "ok": all_ok,
        "oracle": "quantum_circuits_and_qec_oracle",
        "version": ORACLE_VERSION,
        "all_verified": all_ok,
        "checks": checks,
        "summary": {
            "bell_entropy_bits": bell_ent.get("von_neumann_entropy_bits"),
            "bell_concurrence": bell_ent.get("wootters_concurrence"),
            "bell_chsh_value": bell_ent.get("chsh_value"),
            "ghz4_entropy_bits": ghz_ent.get("von_neumann_entropy_bits"),
            "qec_513_params": qec_513.get("code_parameters"),
            "qec_513_recovery_rate": qec_513.get("single_qubit_recovery_rate"),
            "qec_713_params": qec_713.get("code_parameters"),
            "qec_713_recovery_rate": qec_713.get("single_qubit_recovery_rate"),
            "qec_913_params": qec_913.get("code_parameters"),
            "qec_913_recovery_rate": qec_913.get("single_qubit_recovery_rate"),
            "kraus_t1_fidelity": kraus_ad.get("state_fidelity"),
            "kraus_completeness_error": kraus_ad.get("kraus_completeness_error"),
            "qaoa_triangle_expectation": qaoa_tri.get("expectation_value"),
            "qaoa_triangle_approx_ratio": qaoa_tri.get("approximation_ratio"),
        },
    })


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="quantum_circuits_and_qec_oracle",
        description="Tool #50: Deterministic Quantum Circuit Simulator, Stabilizer QEC & Entanglement/Noise Oracle",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run canonical verification benchmarks across all 5 modes.")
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
        print(json.dumps(OPENAI_QUANTUM_CIRCUITS_AND_QEC_ORACLE_TOOL_SCHEMA, indent=2, allow_nan=False))
        return 0

    if args.command == "demo":
        res = run_canonical_demo()
        if args.json:
            print(json.dumps(res, indent=2, allow_nan=False))
        else:
            s = res["summary"]
            print(
                f"[Tool #50 Quantum Circuits & QEC Oracle DEMO] "
                f"Bell S={s['bell_entropy_bits']:.4f}b C={s['bell_concurrence']:.4f} CHSH={s['bell_chsh_value']:.4f} | "
                f"GHZ4 S={s['ghz4_entropy_bits']:.4f}b | "
                f"QEC 513={s['qec_513_params']}({s['qec_513_recovery_rate']*100:.0f}%) "
                f"713={s['qec_713_params']}({s['qec_713_recovery_rate']*100:.0f}%) "
                f"913={s['qec_913_params']}({s['qec_913_recovery_rate']*100:.0f}%) | "
                f"T1_F={s['kraus_t1_fidelity']:.4f} | "
                f"QAOA_K3={s['qaoa_triangle_expectation']:.4f} (ratio={s['qaoa_triangle_approx_ratio']:.4f}) | "
                f"ALL_VERIFIED={res['all_verified']}"
            )
        return 0 if res.get("all_verified") else 1

    if args.command == "run":
        res = run_quantum_circuits_and_qec_oracle({"mode": args.mode, "params": args.params})
        print(json.dumps(res, indent=2, allow_nan=False))
        return 0 if res.get("ok") else 1

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
