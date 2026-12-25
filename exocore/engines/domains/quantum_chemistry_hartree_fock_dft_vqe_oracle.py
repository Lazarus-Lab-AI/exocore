#!/usr/bin/env python3
"""Wave-37A Tool #103: Ab-Initio Quantum Chemistry — STO-3G Restricted Hartree-Fock
(RHF/DIIS), Exact Boys Integrals, MP2 Correlation, Exact Full-CI & 4-Qubit
Jordan-Wigner VQE-UCCSD Oracle (`quantum_chemistry_hartree_fock_dft_vqe_oracle.py`).

100% deterministic, zero-fabrication ab-initio quantum-chemistry & quantum-computing
oracle built purely on Python stdlib + NumPy ONLY (ZERO SciPy, ZERO SymPy, ZERO PyTorch,
ZERO eval/exec/compile/__import__/subprocess/shell=True/pickle/marshal/yaml/network;
strict fail-closed input & resource caps; constant-time SHA-256 receipt sealing;
guaranteed strict finite RFC-8259 JSON via `json.dumps(..., allow_nan=False)` on EVERY
return path; Owner-Sovereign with `base_weight_mutation == 0.0`).

Five Deterministic Actions (Zero Stubs):
  1. `run_rhf_scf`:
     - Exact analytical Gaussian 1-electron (overlap S, kinetic T, nuclear attraction V,
       dipole moment) and 2-electron repulsion integrals (mu nu | lambda sigma) for s-type
       contracted STO-3G basis functions (H 1s, He 1s, Li 1s+2s from Szabo & Ostlund /
       Hehre-Stewart-Pople 1969) using the exact Boys function F_0(t) (math.erf + exact
       Taylor expansion near t -> 0 to < 1e-15 accuracy).
     - Symmetric orthogonalization X = S^{-1/2}, Roothaan-Hall Fock build F = H_core + G(P),
       and Pulay DIIS acceleration minimizing commutator error e = FPS - SPF to < 1e-12.
     - Matches Szabo & Ostlund STO-3G benchmarks:
         * H2 @ 1.40 bohr: E_tot = -1.116714 Ha (< 1e-5 Ha)
         * HeH+ @ 1.4632 bohr: E_tot = -2.860662 Ha (< 1e-5 Ha)
       plus Li+, LiH (s-only), H3+ (3D D3h), He2, H4, and arbitrary custom 3D geometries.
     - Verifies Mulliken electron conservation Tr(PS) = N_e (< 1e-12), density idempotency
       ||PSP - 2P||_max < 1e-12, exact Virial energy partition T + V = E_tot (< 1e-13),
       and strict variational stationarity/positivity under unitary orbital rotations.

  2. `run_mp2_and_fci`:
     - Exact O(N^5) 4-index AO -> MO ERI transformation with 8-fold symmetry verification
       and AO-vs-MO RHF energy cross-check (< 1e-13 Ha).
     - Exact closed-shell Moller-Plesset second-order perturbation theory (MP2) decomposed
       into opposite-spin and same-spin correlation energies (E_corr^MP2 < 0).
     - Exact Slater-Condon Full Configuration Interaction (FCI) diagonalization in the
       complete N-electron S_z=0 Slater determinant basis (H2 @ 1.40 bohr: E_FCI =
       -1.13727 Ha, natural orbital occupation numbers from exact 1-RDM), plus optional
       exact dissociation curve scan over R in [0.7, 4.0]+ bohr demonstrating RHF ionic
       breakdown vs exact FCI/VQE dissociation to 2*E(H).

  3. `run_jw_vqe_uccsd`:
     - Exact 4-qubit Jordan-Wigner fermionic algebra (a_p, a_p^dag in C^{16x16}) verifying
       canonical anticommutation relations {a_p, a_q^dag} = delta_pq I to < 1e-15.
     - Exact second-quantized spin-orbital Hamiltonian H_JW in C^{16x16}, Pauli string
       decomposition H_JW = sum_P c_P P (15 terms for H2), symmetry conservation
       [H, N] = [H, S_z] = 0, and exact HF reference <1100|H_JW|1100> = E_RHF.
     - Variational VQE-UCCSD solver supporting:
         * Single-parameter UCCD ansatz U(theta)|1100> with exact 8-term Pauli generator
           and exact parameter-shift gradient g(theta) = E(theta+pi/4) - E(theta-pi/4)
           matching exact H2 FCI ground-state energy to < 1e-10 Ha (machine precision!).
         * Full spin-adapted 2-parameter UCCSD ansatz U(theta_s, theta_d)|1100> with
           exact analytical Frechet derivatives matching heteronuclear HeH+ FCI to
           < 1e-10 Ha!
     - Optional dissociation curve scan proving VQE-UCCSD tracks FCI across all R.

  4. `huckel_pi_system`:
     - Exact Huckel / tight-binding pi-conjugated molecular orbital solver for benzene,
       butadiene, hexatriene, allyl (cation/radical/anion), ethylene, cyclobutadiene,
       cyclopentadienyl anion, naphthalene, arbitrary linear polyenes/annulenes, and
       custom adjacency graphs (with optional heteroatom Coulomb/resonance corrections).
     - Computes exact eigenvalues, HOMO-LUMO gap, total pi energy, delocalization /
       resonance energy, Coulson pi-bond orders, pi-electron densities, aromaticity
       classification (4n+2 vs 4n), Coulson bond-order energy identity, Coulson-Rushbrooke
       alternant pairing theorem, and analytical eigenvalue cross-checks (< 1e-13).

  5. `certify_quantum_chem_suite`:
     - End-to-end deterministic certification across all 4 engines verifying 14 rigorous
       quantitative invariants and sealing a tamper-evident SHA-256 receipt.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import hashlib
import hmac
import itertools
import json
import math
from pathlib import Path
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Module Metadata & Strict Fail-Closed Resource Caps
# ---------------------------------------------------------------------------
ORACLE_NAME = "quantum_chemistry_hartree_fock_dft_vqe_oracle"
MODULE_NAME = ORACLE_NAME
ORACLE_VERSION = "1.0.0"
TOOL_NUMBER = 103
WAVE_TAG = "Wave-37A"
SCHEMA_VERSION = "exocore.quantum_chemistry_hartree_fock_dft_vqe_oracle.v1"
RECEIPT_SCHEMA_VERSION = (
    "exocore.quantum_chemistry_hartree_fock_dft_vqe_oracle_receipt.v1"
)
DEFAULT_CERT_REL_PATH = "audits/quantum_chemistry_hf_vqe_cert.json"
LAB_ROOT = Path(__file__).resolve().parent.parent

SUPPORTED_ACTIONS: tuple[str, ...] = (
    "run_rhf_scf",
    "run_mp2_and_fci",
    "run_jw_vqe_uccsd",
    "huckel_pi_system",
    "certify_quantum_chem_suite",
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

# Per-engine numerical resource caps
MAX_ATOMS_RHF = 12
MAX_BASIS_RHF = 16
MAX_BASIS_FCI = 6
MAX_SCF_ITER = 500
MAX_DIIS_SIZE = 16
MAX_SCAN_POINTS = 40
MAX_HUCKEL_ATOMS = 64
MAX_VQE_ITER = 200
MIN_INTERATOMIC_DIST_BOHR = 0.25
MAX_INTERATOMIC_DIST_BOHR = 50.0

# Authoritative Szabo & Ostlund / Hehre-Stewart-Pople (1969) STO-3G Parameters
# Base zeta = 1.0 Gaussian primitive exponents and contraction coefficients:
STO3G_1S_BASE_EXPS: tuple[float, float, float] = (0.109818, 0.405771, 2.22766)
STO3G_1S_BASE_COEFFS: tuple[float, float, float] = (0.444635, 0.535328, 0.154329)

STO3G_2S_BASE_EXPS: tuple[float, float, float] = (0.0751386, 0.231031, 0.994203)
STO3G_2S_BASE_COEFFS: tuple[float, float, float] = (0.700115, 0.399513, -0.0999672)

# Standard Slater exponents (Szabo & Ostlund Table 3.8 & Section 3.5.1 / Appendix B):
#   H  (Z=1): 1s zeta = 1.24
#   He (Z=2): 1s zeta = 2.0925  (Szabo & Ostlund HeH+ benchmark; He atom optimal ~1.69)
#   Li (Z=3): 1s zeta = 2.69, 2s zeta = 0.80  (Hehre, Stewart, Pople 1969)
ATOMIC_Z: dict[str, int] = {"H": 1, "He": 2, "Li": 3}
DEFAULT_STO3G_SHELLS: dict[str, tuple[tuple[str, float], ...]] = {
    "H": (("1s", 1.24),),
    "He": (("1s", 2.0925),),
    "Li": (("1s", 2.69), ("2s", 0.80)),
}

# Reference Szabo & Ostlund STO-3G benchmarks (Hartree)
SZABO_H2_R_BOHR = 1.40
SZABO_H2_RHF_HA = -1.116714
SZABO_H2_FCI_HA = -1.13727
SZABO_HEH_PLUS_R_BOHR = 1.4632
SZABO_HEH_PLUS_RHF_HA = -2.860662

_FORBIDDEN_SUBSTRINGS: tuple[str, ...] = (
    "__import__",
    "os.system",
    "os.popen",
    "subprocess.",
    "builtins.",
    "open('/etc/",
    'open("/etc/',
    "../etc/passwd",
    "/etc/passwd",
    "169.254.169.254",
    "8.8.8.8",
    "attach database",
    "detach database",
    "load_extension",
    "pragma ",
    "$(printf",
    "$(",
)

_GENERIC_SIZE_CAPS: dict[str, tuple[int, int]] = {
    "max_iter": (1, MAX_SCF_ITER),
    "diis_size": (2, MAX_DIIS_SIZE),
    "n_atoms": (2, MAX_HUCKEL_ATOMS),
    "n_pi_electrons": (0, 2 * MAX_HUCKEL_ATOMS),
    "vqe_max_iter": (1, MAX_VQE_ITER),
}


# ---------------------------------------------------------------------------
# OpenAI Function-Calling Tool Schema
# ---------------------------------------------------------------------------
TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": ORACLE_NAME,
        "description": (
            "100% deterministic, zero-fabrication Wave-37A Tool #103: Ab-Initio Quantum "
            "Chemistry — STO-3G Restricted Hartree-Fock (RHF/DIIS), Exact Boys Integrals, "
            "MP2 Correlation, Exact Full-CI & 4-Qubit Jordan-Wigner VQE-UCCSD Oracle "
            "(pure stdlib + NumPy ONLY; zero scipy/eval/exec/compile/shell=True/pickle/"
            "yaml/network; strict finite JSON on every return path; Owner-Sovereign). "
            "Actions/Modes: "
            "`run_rhf_scf` (exact STO-3G s-type Gaussian S/T/V/ERI integrals with exact "
            "Boys F_0(t) to <1e-15, symmetric orthogonalization X=S^{-1/2}, Pulay DIIS "
            "Roothaan-Hall SCF converging ||FPS-SPF|| < 1e-12, matching Szabo & Ostlund "
            "H2 @ 1.40 bohr = -1.116714 Ha & HeH+ @ 1.4632 bohr = -2.860662 Ha within "
            "<1e-5 Ha, plus Li+, LiH, H3+, He2, H4 & custom 3D geometries with Mulliken "
            "conservation Tr(PS)=N_e, idempotency PSP=2P, Virial partition & variational "
            "minimum proof); "
            "`run_mp2_and_fci` (exact 4-index AO->MO ERI transform, exact closed-shell MP2 "
            "opposite/same-spin correlation E_MP2 < 0, exact Slater-Condon Full-CI ground & "
            "excited states with H2 @ 1.40 bohr E_FCI = -1.13727 Ha, natural orbital "
            "occupations, and dissociation curve R in [0.7, 4.0]+ bohr proving RHF ionic "
            "breakdown vs clean FCI/VQE dissociation to 2*E(H)); "
            "`run_jw_vqe_uccsd` (exact 4-qubit Jordan-Wigner fermionic operators & C^{16x16} "
            "Hamiltonian with CAR verification, Pauli decomposition, symmetry checks, and "
            "variational VQE-UCCSD U(theta)|1100> with exact parameter-shift / analytical "
            "Frechet gradients matching exact FCI to < 1e-10 Ha); "
            "`huckel_pi_system` (exact Huckel / tight-binding pi-conjugated MO analyzer for "
            "benzene, butadiene, hexatriene, allyl, annulenes, polyenes & custom graphs "
            "with HOMO-LUMO gap, delocalization energy, Coulson bond orders, aromaticity & "
            "pairing theorem verification); "
            "`certify_quantum_chem_suite` (end-to-end deterministic certification across "
            "all 4 engines verifying 14 quantitative invariants and sealing a tamper-evident "
            "SHA-256 receipt with base_weight_mutation == 0.0)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": list(SUPPORTED_ACTIONS),
                    "description": "Oracle action/mode to execute (alias: `mode`).",
                },
                "mode": {
                    "type": "string",
                    "enum": list(SUPPORTED_ACTIONS),
                    "description": "Alias for `action`.",
                },
                "params": {
                    "type": "object",
                    "description": (
                        "Action-specific parameters: "
                        "`run_rhf_scf` -> {molecule?, bond_length_bohr?, R?, atoms?, "
                        "charge?, zeta_overrides?, use_diis?, diis_size?, max_iter?, "
                        "conv_tol?, check_variational?, compare_no_diis?}; "
                        "`run_mp2_and_fci` -> {molecule?, bond_length_bohr?, R?, atoms?, "
                        "charge?, zeta_overrides?, include_dissociation_curve?, "
                        "scan_bond_lengths?}; "
                        "`run_jw_vqe_uccsd` -> {molecule?, bond_length_bohr?, R?, atoms?, "
                        "charge?, zeta_overrides?, ansatz?, vqe_max_iter?, "
                        "include_dissociation_curve?, scan_bond_lengths?}; "
                        "`huckel_pi_system` -> {system?, alpha?, beta?, n_atoms?, "
                        "n_pi_electrons?, edges?, adjacency?, atom_h?, bond_k?}; "
                        "`certify_quantum_chem_suite` -> {write_cert?, out_path?}."
                    ),
                },
            },
            "required": ["params"],
        },
    },
}

OPENAI_TOOL_SCHEMA = TOOL_SCHEMA
QUANTUM_CHEM_HF_VQE_TOOL_SCHEMA = TOOL_SCHEMA
QUANTUM_CHEMISTRY_HARTREE_FOCK_DFT_VQE_ORACLE_TOOL_SCHEMA = TOOL_SCHEMA
OPENAI_QUANTUM_CHEM_HF_VQE_TOOL_SCHEMA = TOOL_SCHEMA


def get_openai_tool_schema() -> dict[str, Any]:
    """Return a clean deep copy of the OpenAI function-calling tool schema."""
    return copy.deepcopy(TOOL_SCHEMA)


# ---------------------------------------------------------------------------
# Strict Finite JSON Sanitization, SHA-256 Receipts & Fail-Closed Validators
# ---------------------------------------------------------------------------
def _truncate_err(msg: str) -> str:
    s = str(msg).replace("\r", " ").replace("\n", " ").strip()
    if len(s) > MAX_ERROR_CHARS:
        return s[: MAX_ERROR_CHARS - 3] + "..."
    return s


def _strict_dumps(obj: Any, *, indent: int | None = None, sort_keys: bool = True) -> str:
    return json.dumps(obj, indent=indent, sort_keys=sort_keys, allow_nan=False)


def _sanitize_json(obj: Any, _depth: int = 0) -> Any:
    if _depth > MAX_NESTING_DEPTH + 8:
        raise ValueError("Output nesting depth exceeded safe serialization cap")
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        fv = float(obj)
        if not math.isfinite(fv):
            raise ValueError(f"Non-finite float encountered in output: {fv!r}")
        if fv == 0.0:
            return 0.0
        return fv
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        if obj.size > 16_384:
            raise ValueError(f"Output numpy array too large to serialize ({obj.size} elements)")
        if np.iscomplexobj(obj):
            raise ValueError("Complex numpy array must be decomposed to real/imag before JSON")
        return _sanitize_json(obj.tolist(), _depth + 1)
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v, _depth + 1) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v, _depth + 1) for v in obj]
    raise ValueError(f"Unsupported type for strict JSON output: {type(obj).__name__}")


def _finalize_result(res: dict[str, Any]) -> dict[str, Any]:
    clean = _sanitize_json(res)
    _strict_dumps(clean)
    return clean


def _fail(
    error: str,
    *,
    mode: str | None = None,
    error_code: str = "INVALID_INPUT",
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "ok": False,
        "verified": False,
        "oracle": ORACLE_NAME,
        "tool_number": TOOL_NUMBER,
        "wave": WAVE_TAG,
        "version": ORACLE_VERSION,
        "schema_version": SCHEMA_VERSION,
        "error_code": str(error_code),
        "error": _truncate_err(error),
    }
    if mode is not None:
        payload["mode"] = str(mode)
        payload["action"] = str(mode)
    return _finalize_result(payload)


def _owner_sovereign_block() -> dict[str, Any]:
    return {
        "owner_sovereign_mode": True,
        "base_weight_mutation": 0.0,
        "can_override_owner": False,
        "can_refuse": False,
        "dynamic_code_exec_disabled": True,
        "network_io_disabled": True,
        "hard_overrides_disabled": True,
        "hard_override_triggered": False,
        "strict_finite_json": True,
    }


def _seal_receipt(payload: dict[str, Any]) -> dict[str, Any]:
    clean_payload = _sanitize_json(payload)
    payload_bytes = _strict_dumps(clean_payload, sort_keys=True).encode("utf-8")
    payload_sha = hashlib.sha256(payload_bytes).hexdigest()
    receipt: dict[str, Any] = {
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "oracle": ORACLE_NAME,
        "tool_number": TOOL_NUMBER,
        "wave": WAVE_TAG,
        "version": ORACLE_VERSION,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "owner_sovereign": _owner_sovereign_block(),
        "payload": clean_payload,
        "payload_sha256": payload_sha,
    }
    receipt_bytes = _strict_dumps(receipt, sort_keys=True).encode("utf-8")
    receipt["receipt_sha256"] = hashlib.sha256(receipt_bytes).hexdigest()
    return _finalize_result(receipt)


def verify_quantum_chem_receipt(receipt_or_path: Mapping[str, Any] | str | Path) -> dict[str, Any]:
    """Verify SHA-256 payload and envelope integrity using constant-time hmac.compare_digest."""
    try:
        if isinstance(receipt_or_path, (str, Path)):
            p = Path(receipt_or_path)
            if not p.is_file():
                return _finalize_result({"valid": False, "error": f"Receipt file not found: {p}"})
            raw_bytes = p.read_bytes()
            file_sha = hashlib.sha256(raw_bytes).hexdigest()
            file_bytes = len(raw_bytes)
            data = json.loads(raw_bytes.decode("utf-8"))
        elif isinstance(receipt_or_path, Mapping):
            data = dict(receipt_or_path)
            file_sha = None
            file_bytes = None
        else:
            return _finalize_result({"valid": False, "error": "Receipt must be a mapping or path"})

        if not isinstance(data, dict):
            return _finalize_result({"valid": False, "error": "Receipt JSON must decode to an object"})

        stored_payload_sha = data.get("payload_sha256")
        stored_receipt_sha = data.get("receipt_sha256")
        payload = data.get("payload")
        if (
            not isinstance(stored_payload_sha, str)
            or not isinstance(stored_receipt_sha, str)
            or not isinstance(payload, dict)
        ):
            return _finalize_result({"valid": False, "error": "Missing required SHA-256 receipt fields"})

        calc_payload_sha = hashlib.sha256(
            _strict_dumps(_sanitize_json(payload), sort_keys=True).encode("utf-8")
        ).hexdigest()
        envelope = {k: v for k, v in data.items() if k != "receipt_sha256"}
        calc_receipt_sha = hashlib.sha256(
            _strict_dumps(_sanitize_json(envelope), sort_keys=True).encode("utf-8")
        ).hexdigest()

        payload_match = hmac.compare_digest(stored_payload_sha, calc_payload_sha)
        receipt_match = hmac.compare_digest(stored_receipt_sha, calc_receipt_sha)
        base_mut = data.get("owner_sovereign", {}).get("base_weight_mutation")
        sovereign_ok = base_mut == 0.0
        all_verified = bool(payload.get("all_verified") is True)

        out: dict[str, Any] = {
            "valid": bool(payload_match and receipt_match and sovereign_ok),
            "all_verified": all_verified,
            "payload_sha256_match": payload_match,
            "receipt_sha256_match": receipt_match,
            "base_weight_mutation_zero": sovereign_ok,
            "payload_sha256": calc_payload_sha,
            "receipt_sha256": calc_receipt_sha,
        }
        if file_sha is not None and file_bytes is not None:
            out["file_sha256"] = file_sha
            out["file_bytes"] = int(file_bytes)
        return _finalize_result(out)
    except Exception as exc:
        return _finalize_result({"valid": False, "error": _truncate_err(f"{type(exc).__name__}: {exc}")})


verify_receipt = verify_quantum_chem_receipt


def _check_input_tree(obj: Any, *, max_depth: int = MAX_NESTING_DEPTH) -> None:
    """Iterative fail-closed pre-validator blocking deep nesting, NaN/Inf, huge strings & injections."""
    stack: list[tuple[Any, int]] = [(obj, 0)]
    nodes = 0
    while stack:
        cur, depth = stack.pop()
        nodes += 1
        if nodes > MAX_TOTAL_PARAM_NODES:
            raise ValueError(f"Input payload exceeded maximum element count ({MAX_TOTAL_PARAM_NODES})")
        if depth > max_depth:
            raise ValueError(f"Input nesting depth exceeded maximum allowed ({max_depth})")
        if cur is None or isinstance(cur, bool):
            continue
        if isinstance(cur, int):
            if abs(cur) > MAX_SAFE_INT:
                raise ValueError(f"Integer magnitude exceeds safe cap ({MAX_SAFE_INT})")
            continue
        if isinstance(cur, float):
            if not math.isfinite(cur) or abs(cur) > MAX_SAFE_MAGNITUDE:
                raise ValueError(f"Non-finite or out-of-range float value: {cur!r}")
            continue
        if isinstance(cur, str):
            if len(cur) > MAX_STRING_LEN:
                raise ValueError(f"String argument exceeds maximum length ({MAX_STRING_LEN})")
            low = cur.lower()
            for pat in _FORBIDDEN_SUBSTRINGS:
                if pat in low:
                    raise ValueError(f"Rejected disallowed injection or traversal pattern: {pat!r}")
            continue
        if isinstance(cur, dict):
            if len(cur) > 256:
                raise ValueError("Input dict exceeds maximum key count (256)")
            for k, v in cur.items():
                if not isinstance(k, str) or len(k) > 256:
                    raise ValueError("All dict keys must be short strings")
                low_k = k.lower()
                for pat in _FORBIDDEN_SUBSTRINGS:
                    if pat in low_k:
                        raise ValueError(f"Rejected disallowed key pattern: {pat!r}")
                stack.append((v, depth + 1))
            continue
        if isinstance(cur, (list, tuple)):
            if len(cur) > 4_096:
                raise ValueError("Input sequence exceeds maximum length (4096)")
            for item in cur:
                stack.append((item, depth + 1))
            continue
        raise ValueError(f"Unsupported input type: {type(cur).__name__}")


def _validate_generic_caps(params: Mapping[str, Any]) -> None:
    """Reject hostile resource-exhaustion or bool-as-int keys across all actions."""
    for key, (lo, hi) in _GENERIC_SIZE_CAPS.items():
        if key in params and params[key] is not None:
            val = params[key]
            if isinstance(val, bool) or not isinstance(val, int):
                raise ValueError(
                    f"Parameter '{key}' must be an integer (not bool), got {type(val).__name__}"
                )
            if val < lo or val > hi:
                raise ValueError(f"Parameter '{key}'={val} outside allowed range [{lo}, {hi}]")


def _as_int(val: Any, name: str, *, min_val: int, max_val: int) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"Parameter '{name}' must be an integer, got {type(val).__name__}")
    if val < min_val or val > max_val:
        raise ValueError(f"Parameter '{name}'={val} outside allowed range [{min_val}, {max_val}]")
    return int(val)


def _as_float(
    val: Any,
    name: str,
    *,
    min_val: float,
    max_val: float,
    allow_equal_min: bool = True,
    allow_equal_max: bool = True,
) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"Parameter '{name}' must be a finite number, got {type(val).__name__}")
    fv = float(val)
    if not math.isfinite(fv):
        raise ValueError(f"Parameter '{name}' must be finite, got {val!r}")
    if (fv < min_val) or (not allow_equal_min and fv <= min_val):
        raise ValueError(f"Parameter '{name}'={fv} below allowed minimum {min_val}")
    if (fv > max_val) or (not allow_equal_max and fv >= max_val):
        raise ValueError(f"Parameter '{name}'={fv} above allowed maximum {max_val}")
    return fv


def _as_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise ValueError(f"Parameter '{name}' must be a boolean, got {type(val).__name__}")
    return val


def _resolve_safe_cert_path(raw_path: Any) -> Path:
    """Strictly confine any optional cert write path inside LAB_ROOT / 'audits'."""
    audits_root = (LAB_ROOT / "audits").resolve()
    if raw_path is None or raw_path == "":
        return audits_root / "quantum_chemistry_hf_vqe_cert.json"
    if not isinstance(raw_path, str):
        raise ValueError("Parameter 'out_path' must be a string")
    if ".." in raw_path or "\x00" in raw_path:
        raise ValueError("Path traversal rejected in 'out_path'")
    cand = Path(raw_path)
    if not cand.is_absolute():
        cand = (LAB_ROOT / cand).resolve()
    else:
        cand = cand.resolve()
    try:
        cand.relative_to(audits_root)
    except ValueError as exc:
        raise ValueError(f"Output path must reside inside {audits_root}") from exc
    if cand.suffix.lower() != ".json":
        raise ValueError("Output certificate path must end with '.json'")
    return cand


# ===========================================================================
# CORE 1: Exact Boys Function F_m(t) & Analytical STO-3G Gaussian Integrals
# ===========================================================================
def boys_f0(t: float) -> float:
    """Exact zeroth-order Boys function F_0(t) = int_0^1 exp(-t * u^2) du.

    Uses exact 7-term alternating Taylor series for t < 1e-5 (truncation error
    < 2e-40) and exact 0.5 * sqrt(pi / t) * erf(sqrt(t)) for t >= 1e-5, achieving
    < 1e-15 absolute and relative accuracy across all t >= 0.
    """
    tf = float(t)
    if not math.isfinite(tf):
        raise ValueError(f"Boys F_0 argument must be finite, got {t!r}")
    if tf < -1e-14:
        raise ValueError(f"Boys F_0 argument must be non-negative, got {tf}")
    if tf <= 0.0:
        return 1.0
    if tf < 1.0e-5:
        # Exact Maclaurin expansion: sum_{k=0}^6 (-t)^k / (k! * (2k + 1))
        t2 = tf * tf
        t3 = t2 * tf
        t4 = t2 * t2
        t5 = t4 * tf
        t6 = t3 * t3
        return (
            1.0
            - tf / 3.0
            + t2 / 10.0
            - t3 / 42.0
            + t4 / 216.0
            - t5 / 1320.0
            + t6 / 9360.0
        )
    s = math.sqrt(tf)
    return 0.5 * math.sqrt(math.pi / tf) * math.erf(s)


def boys_fm(m: int, t: float) -> float:
    """Exact general-order Boys function F_m(t) = int_0^1 u^{2m} exp(-t * u^2) du.

    Verified via exact Taylor series for small t and stable upward/downward
    recurrence for general t >= 0 (used to verify dF_0/dt = -F_1(t) etc.).
    """
    if isinstance(m, bool) or not isinstance(m, int) or m < 0 or m > 20:
        raise ValueError(f"Boys order m must be int in [0, 20], got {m!r}")
    tf = float(t)
    if not math.isfinite(tf) or tf < -1e-14:
        raise ValueError(f"Boys F_m argument must be finite non-negative, got {t!r}")
    if tf <= 0.0:
        return 1.0 / (2.0 * m + 1.0)
    if m == 0:
        return boys_f0(tf)
    # For small-to-moderate t, exact series sum_{k=0}^inf (-t)^k / (k! (2m + 2k + 1))
    # or exact downward recurrence from high m_top to prevent catastrophic cancellation.
    if tf < 25.0:
        # Convergent series or downward recurrence starting from exact asymptotic tail
        m_top = m + max(30, int(2.5 * tf) + 20)
        # Estimate F_{m_top}(t) via 20-term power series in exp(-t):
        # F_n(t) = exp(-t) * sum_{k=0}^inf (2t)^k / ((2n+1)(2n+3)...(2n+2k+1))
        exp_mt = math.exp(-tf)
        term = 1.0 / (2.0 * m_top + 1.0)
        acc = term
        for k in range(1, 60):
            term *= (2.0 * tf) / (2.0 * m_top + 2.0 * k + 1.0)
            acc += term
            if term < 1e-17 * acc:
                break
        val = exp_mt * acc
        for n in range(m_top - 1, m - 1, -1):
            val = (2.0 * tf * val + exp_mt) / (2.0 * n + 1.0)
        return val
    # For large t >= 25, upward recurrence is completely stable and exact
    exp_mt = math.exp(-tf)
    val = boys_f0(tf)
    inv_2t = 0.5 / tf
    for n in range(m):
        val = ((2.0 * n + 1.0) * val - exp_mt) * inv_2t
    return val


def _primitive_s_norm(alpha: float) -> float:
    """Exact normalization constant N(alpha) = (2*alpha / pi)^{3/4} for 3D s-type GTO."""
    return (2.0 * alpha / math.pi) ** 0.75


def build_contracted_s_gto(
    center: Sequence[float],
    exponents: Sequence[float],
    coefficients: Sequence[float],
    *,
    atom_index: int = 0,
    symbol: str = "H",
    shell: str = "1s",
    normalize_contracted: bool = True,
) -> dict[str, Any]:
    """Construct a normalized s-type contracted Gaussian basis function."""
    coords = np.asarray(center, dtype=np.float64)
    if coords.shape != (3,) or not np.all(np.isfinite(coords)):
        raise ValueError("Gaussian center must be a finite 3D coordinate vector")
    exps = [float(a) for a in exponents]
    coeffs = [float(c) for c in coefficients]
    if len(exps) == 0 or len(exps) != len(coeffs):
        raise ValueError("Exponents and coefficients must be non-empty and equal length")
    if any((not math.isfinite(a)) or a <= 0.0 for a in exps):
        raise ValueError("All Gaussian exponents must be strictly positive finite numbers")
    if any(not math.isfinite(c) for c in coeffs):
        raise ValueError("All contraction coefficients must be finite numbers")

    norms = [_primitive_s_norm(a) for a in exps]
    # Compute exact contracted self-overlap S_ii = sum_{p,q} d_p d_q N_p N_q (pi / (a_p + a_q))^{3/2}
    s_self = 0.0
    for p, a in enumerate(exps):
        dp = coeffs[p] * norms[p]
        for q, b in enumerate(exps):
            dq = coeffs[q] * norms[q]
            s_self += dp * dq * ((math.pi / (a + b)) ** 1.5)
    if s_self <= 1e-15 or not math.isfinite(s_self):
        raise ValueError("Degenerate contracted Gaussian with non-positive norm")

    scale = (1.0 / math.sqrt(s_self)) if normalize_contracted else 1.0
    norm_coeffs = [c * scale for c in coeffs]
    eff_coeffs = [norm_coeffs[p] * norms[p] for p in range(len(exps))]

    return {
        "atom_index": int(atom_index),
        "symbol": str(symbol),
        "shell": str(shell),
        "center": coords,
        "exponents": exps,
        "coefficients": norm_coeffs,
        "effective_coeffs": eff_coeffs,
        "raw_self_overlap": float(s_self),
    }


def _resolve_molecule_spec(params: Mapping[str, Any]) -> dict[str, Any]:
    """Resolve preset or custom 3D molecular geometry into validated atoms, charge & STO-3G basis."""
    zeta_overrides_raw = params.get("zeta_overrides", None)
    zeta_overrides: dict[str, float] = {}
    if zeta_overrides_raw is not None:
        if not isinstance(zeta_overrides_raw, Mapping):
            raise ValueError("Parameter 'zeta_overrides' must be a mapping")
        for k, v in zeta_overrides_raw.items():
            zeta_overrides[str(k)] = _as_float(v, f"zeta_overrides[{k}]", min_val=0.2, max_val=20.0)

    r_raw = params.get("bond_length_bohr", params.get("R", None))
    custom_atoms = params.get("atoms", None)

    if custom_atoms is not None:
        if not isinstance(custom_atoms, (list, tuple)) or len(custom_atoms) == 0:
            raise ValueError("Parameter 'atoms' must be a non-empty list of atom dicts")
        if len(custom_atoms) > MAX_ATOMS_RHF:
            raise ValueError(f"Number of atoms exceeds cap ({MAX_ATOMS_RHF})")
        atoms: list[dict[str, Any]] = []
        for idx, item in enumerate(custom_atoms):
            if not isinstance(item, Mapping):
                raise ValueError(f"atoms[{idx}] must be an object with 'symbol' and 'coords'")
            sym_raw = str(item.get("symbol", "")).strip()
            sym = sym_raw[:1].upper() + sym_raw[1:].lower() if sym_raw else ""
            if sym not in ATOMIC_Z:
                raise ValueError(
                    f"Unsupported element {sym_raw!r} in STO-3G s-type oracle; supported: {sorted(ATOMIC_Z)}"
                )
            coords_raw = item.get("coords", None)
            if not isinstance(coords_raw, (list, tuple)) or len(coords_raw) != 3:
                raise ValueError(f"atoms[{idx}].coords must be a 3-element [x, y, z] list in bohr")
            cvec = np.array(
                [
                    _as_float(coords_raw[0], f"atoms[{idx}].coords[0]", min_val=-100.0, max_val=100.0),
                    _as_float(coords_raw[1], f"atoms[{idx}].coords[1]", min_val=-100.0, max_val=100.0),
                    _as_float(coords_raw[2], f"atoms[{idx}].coords[2]", min_val=-100.0, max_val=100.0),
                ],
                dtype=np.float64,
            )
            atoms.append({"symbol": sym, "Z": ATOMIC_Z[sym], "coords": cvec})
        charge = _as_int(params.get("charge", 0), "charge", min_val=-6, max_val=12)
        mol_name = str(params.get("molecule", "custom")).strip() or "custom"
    else:
        mol_key = str(params.get("molecule", "h2")).strip().lower().replace("-", "_")
        if mol_key in ("h2", "dihydrogen"):
            R = _as_float(
                SZABO_H2_R_BOHR if r_raw is None else r_raw,
                "bond_length_bohr",
                min_val=MIN_INTERATOMIC_DIST_BOHR,
                max_val=MAX_INTERATOMIC_DIST_BOHR,
            )
            atoms = [
                {"symbol": "H", "Z": 1, "coords": np.array([0.0, 0.0, 0.0], dtype=np.float64)},
                {"symbol": "H", "Z": 1, "coords": np.array([0.0, 0.0, R], dtype=np.float64)},
            ]
            default_charge = 0
            mol_name = "H2"
        elif mol_key in ("heh+", "heh_plus", "he_h+", "heh"):
            R = _as_float(
                SZABO_HEH_PLUS_R_BOHR if r_raw is None else r_raw,
                "bond_length_bohr",
                min_val=MIN_INTERATOMIC_DIST_BOHR,
                max_val=MAX_INTERATOMIC_DIST_BOHR,
            )
            atoms = [
                {"symbol": "He", "Z": 2, "coords": np.array([0.0, 0.0, 0.0], dtype=np.float64)},
                {"symbol": "H", "Z": 1, "coords": np.array([0.0, 0.0, R], dtype=np.float64)},
            ]
            default_charge = 1
            mol_name = "HeH+"
        elif mol_key in ("he2", "dihelium"):
            R = _as_float(
                5.60 if r_raw is None else r_raw,
                "bond_length_bohr",
                min_val=MIN_INTERATOMIC_DIST_BOHR,
                max_val=MAX_INTERATOMIC_DIST_BOHR,
            )
            atoms = [
                {"symbol": "He", "Z": 2, "coords": np.array([0.0, 0.0, 0.0], dtype=np.float64)},
                {"symbol": "He", "Z": 2, "coords": np.array([0.0, 0.0, R], dtype=np.float64)},
            ]
            default_charge = 0
            mol_name = "He2"
        elif mol_key in ("li+", "li_plus"):
            atoms = [{"symbol": "Li", "Z": 3, "coords": np.array([0.0, 0.0, 0.0], dtype=np.float64)}]
            default_charge = 1
            mol_name = "Li+"
        elif mol_key in ("lih", "lithium_hydride"):
            R = _as_float(
                3.015 if r_raw is None else r_raw,
                "bond_length_bohr",
                min_val=MIN_INTERATOMIC_DIST_BOHR,
                max_val=MAX_INTERATOMIC_DIST_BOHR,
            )
            atoms = [
                {"symbol": "Li", "Z": 3, "coords": np.array([0.0, 0.0, 0.0], dtype=np.float64)},
                {"symbol": "H", "Z": 1, "coords": np.array([0.0, 0.0, R], dtype=np.float64)},
            ]
            default_charge = 0
            mol_name = "LiH"
        elif mol_key in ("li2", "dilithium"):
            R = _as_float(
                5.051 if r_raw is None else r_raw,
                "bond_length_bohr",
                min_val=MIN_INTERATOMIC_DIST_BOHR,
                max_val=MAX_INTERATOMIC_DIST_BOHR,
            )
            atoms = [
                {"symbol": "Li", "Z": 3, "coords": np.array([0.0, 0.0, 0.0], dtype=np.float64)},
                {"symbol": "Li", "Z": 3, "coords": np.array([0.0, 0.0, R], dtype=np.float64)},
            ]
            default_charge = 0
            mol_name = "Li2"
        elif mol_key in ("h3+", "h3_plus", "trihydrogen_cation"):
            R = _as_float(
                1.65 if r_raw is None else r_raw,
                "bond_length_bohr",
                min_val=MIN_INTERATOMIC_DIST_BOHR,
                max_val=MAX_INTERATOMIC_DIST_BOHR,
            )
            atoms = [
                {"symbol": "H", "Z": 1, "coords": np.array([0.0, 0.0, 0.0], dtype=np.float64)},
                {"symbol": "H", "Z": 1, "coords": np.array([R, 0.0, 0.0], dtype=np.float64)},
                {
                    "symbol": "H",
                    "Z": 1,
                    "coords": np.array([0.5 * R, 0.5 * math.sqrt(3.0) * R, 0.0], dtype=np.float64),
                },
            ]
            default_charge = 1
            mol_name = "H3+"
        elif mol_key in ("h4", "h4_chain"):
            R = _as_float(
                1.80 if r_raw is None else r_raw,
                "bond_length_bohr",
                min_val=MIN_INTERATOMIC_DIST_BOHR,
                max_val=MAX_INTERATOMIC_DIST_BOHR,
            )
            atoms = [
                {"symbol": "H", "Z": 1, "coords": np.array([0.0, 0.0, float(k) * R], dtype=np.float64)}
                for k in range(4)
            ]
            default_charge = 0
            mol_name = "H4"
        elif mol_key in ("h", "h_atom", "hydrogen_atom"):
            atoms = [{"symbol": "H", "Z": 1, "coords": np.array([0.0, 0.0, 0.0], dtype=np.float64)}]
            default_charge = 0
            mol_name = "H"
        elif mol_key in ("he", "he_atom", "helium_atom"):
            atoms = [{"symbol": "He", "Z": 2, "coords": np.array([0.0, 0.0, 0.0], dtype=np.float64)}]
            default_charge = 0
            mol_name = "He"
        else:
            raise ValueError(
                f"Unknown molecule preset {mol_key!r}; supported: "
                "['h2', 'heh+', 'he2', 'li+', 'lih', 'li2', 'h3+', 'h4', 'h_atom', 'he_atom'] "
                "or pass explicit 'atoms'"
            )
        charge = _as_int(params.get("charge", default_charge), "charge", min_val=-6, max_val=12)

    # Validate minimum interatomic distance to block nuclear singularity / overlap collapse
    n_atoms = len(atoms)
    for a in range(n_atoms):
        for b in range(a + 1, n_atoms):
            dist = float(np.linalg.norm(atoms[a]["coords"] - atoms[b]["coords"]))
            if dist < MIN_INTERATOMIC_DIST_BOHR:
                raise ValueError(
                    f"Atoms {a} and {b} are too close ({dist:.4f} bohr < {MIN_INTERATOMIC_DIST_BOHR} bohr)"
                )

    total_z = sum(int(a["Z"]) for a in atoms)
    n_electrons = total_z - charge
    if n_electrons < 1:
        raise ValueError(f"Molecule has non-positive electron count ({n_electrons})")

    # Build STO-3G contracted s-type Gaussian basis
    basis: list[dict[str, Any]] = []
    for a_idx, atom in enumerate(atoms):
        sym = atom["symbol"]
        for shell_name, default_zeta in DEFAULT_STO3G_SHELLS[sym]:
            z_key_full = f"{sym}_{shell_name}"
            zeta = zeta_overrides.get(z_key_full, zeta_overrides.get(sym, default_zeta))
            if shell_name == "1s":
                base_e, base_c = STO3G_1S_BASE_EXPS, STO3G_1S_BASE_COEFFS
            elif shell_name == "2s":
                base_e, base_c = STO3G_2S_BASE_EXPS, STO3G_2S_BASE_COEFFS
            else:
                raise ValueError(f"Unsupported STO-3G s-shell {shell_name!r}")
            scaled_exps = [e * (zeta * zeta) for e in base_e]
            basis.append(
                build_contracted_s_gto(
                    atom["coords"],
                    scaled_exps,
                    base_c,
                    atom_index=a_idx,
                    symbol=sym,
                    shell=shell_name,
                    normalize_contracted=True,
                )
            )

    if len(basis) > MAX_BASIS_RHF:
        raise ValueError(f"Basis size {len(basis)} exceeds cap ({MAX_BASIS_RHF})")

    return {
        "molecule": mol_name,
        "atoms": atoms,
        "charge": charge,
        "n_electrons": n_electrons,
        "basis": basis,
    }


def compute_nuclear_repulsion(atoms: Sequence[Mapping[str, Any]]) -> float:
    """Exact internuclear Coulomb repulsion V_nn = sum_{A<B} Z_A Z_B / |R_A - R_B|."""
    e_nuc = 0.0
    n_atoms = len(atoms)
    for a in range(n_atoms):
        ra = atoms[a]["coords"]
        za = float(atoms[a]["Z"])
        for b in range(a + 1, n_atoms):
            rb = atoms[b]["coords"]
            zb = float(atoms[b]["Z"])
            dist = float(np.linalg.norm(ra - rb))
            e_nuc += za * zb / dist
    return float(e_nuc)


def compute_sto3g_integrals(
    basis: Sequence[Mapping[str, Any]],
    atoms: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Compute exact analytical s-type STO-3G integrals (S, T, V, dipole, ERI).

    Formulas (Szabo & Ostlund Appendix A, exact Gaussian product theorem):
      S_{ab} = (pi / (a+b))^{3/2} exp(-ab/(a+b) |R_A - R_B|^2)
      T_{ab} = (ab/(a+b)) (3 - 2 ab/(a+b) |R_A - R_B|^2) S_{ab}
      V_{ab}(C) = -Z_C (2 pi / (a+b)) exp(-ab/(a+b) |R_A - R_B|^2) F_0((a+b)|R_P - R_C|^2)
      (ab|cd) = [2 pi^{5/2} / ((a+b)(c+d) sqrt(a+b+c+d))]
                * exp(-ab/(a+b)|R_A-R_B|^2 - cd/(c+d)|R_C-R_D|^2)
                * F_0(((a+b)(c+d)/(a+b+c+d)) |R_P - R_Q|^2)
      <a | r | b> = R_P * S_{ab}
    """
    n_bf = len(basis)
    S = np.zeros((n_bf, n_bf), dtype=np.float64)
    T = np.zeros((n_bf, n_bf), dtype=np.float64)
    V = np.zeros((n_bf, n_bf), dtype=np.float64)
    dipole_ao = np.zeros((3, n_bf, n_bf), dtype=np.float64)
    ERI = np.zeros((n_bf, n_bf, n_bf, n_bf), dtype=np.float64)

    # Pre-extract nuclear coordinates & charges
    nuc_list = [(atom["coords"], float(atom["Z"])) for atom in atoms]
    two_pi_5_2 = 2.0 * (math.pi ** 2.5)

    # 1-electron integrals (exploiting Hermiticity / symmetry S_ij = S_ji)
    for i in range(n_bf):
        ci = basis[i]["center"]
        ei = basis[i]["exponents"]
        di = basis[i]["effective_coeffs"]
        for j in range(i, n_bf):
            cj = basis[j]["center"]
            ej = basis[j]["exponents"]
            dj = basis[j]["effective_coeffs"]
            diff_ij = ci - cj
            rab2 = float(np.dot(diff_ij, diff_ij))

            s_ij = 0.0
            t_ij = 0.0
            v_ij = 0.0
            dip_ij = np.zeros(3, dtype=np.float64)

            for p, a in enumerate(ei):
                dp = di[p]
                for q, b in enumerate(ej):
                    w = dp * dj[q]
                    g = a + b
                    inv_g = 1.0 / g
                    mu = a * b * inv_g
                    exp_ab = math.exp(-mu * rab2)
                    rp = (a * ci + b * cj) * inv_g

                    s_pq = ((math.pi * inv_g) ** 1.5) * exp_ab
                    t_pq = mu * (3.0 - 2.0 * mu * rab2) * s_pq

                    v_pq = 0.0
                    pref_v = (2.0 * math.pi * inv_g) * exp_ab
                    for rc, zc in nuc_list:
                        dpc = rp - rc
                        rpc2 = float(np.dot(dpc, dpc))
                        v_pq += -zc * pref_v * boys_f0(g * rpc2)

                    s_ij += w * s_pq
                    t_ij += w * t_pq
                    v_ij += w * v_pq
                    dip_ij += (w * s_pq) * rp

            S[i, j] = S[j, i] = s_ij
            T[i, j] = T[j, i] = t_ij
            V[i, j] = V[j, i] = v_ij
            dipole_ao[:, i, j] = dip_ij
            dipole_ao[:, j, i] = dip_ij

    # Precompute Gaussian shell-pair data for fast exact 8-fold symmetric 2-electron ERIs
    pair_data: dict[tuple[int, int], list[tuple[float, float, np.ndarray]]] = {}
    for i in range(n_bf):
        ci = basis[i]["center"]
        ei = basis[i]["exponents"]
        di = basis[i]["effective_coeffs"]
        for j in range(i, n_bf):
            cj = basis[j]["center"]
            ej = basis[j]["exponents"]
            dj = basis[j]["effective_coeffs"]
            diff_ij = ci - cj
            rab2 = float(np.dot(diff_ij, diff_ij))
            plist: list[tuple[float, float, np.ndarray]] = []
            for p, a in enumerate(ei):
                dp = di[p]
                for q, b in enumerate(ej):
                    g = a + b
                    inv_g = 1.0 / g
                    w_exp = dp * dj[q] * math.exp(-(a * b * inv_g) * rab2)
                    rp = (a * ci + b * cj) * inv_g
                    plist.append((w_exp, g, rp))
            pair_data[(i, j)] = plist

    # 2-electron repulsion integrals exploiting exact 8-fold index permutation symmetry
    for i in range(n_bf):
        for j in range(i, n_bf):
            ij_idx = i * (i + 1) // 2 + j
            p_ab = pair_data[(i, j)]
            for k in range(n_bf):
                for l in range(k, n_bf):
                    kl_idx = k * (k + 1) // 2 + l
                    if kl_idx < ij_idx:
                        continue
                    p_cd = pair_data[(k, l)]
                    val = 0.0
                    for w_ab, g_ab, rp in p_ab:
                        for w_cd, g_cd, rq in p_cd:
                            g_sum = g_ab + g_cd
                            dpq = rp - rq
                            rpq2 = float(np.dot(dpq, dpq))
                            t_arg = (g_ab * g_cd / g_sum) * rpq2
                            eri_prim = (
                                two_pi_5_2 / (g_ab * g_cd * math.sqrt(g_sum))
                            ) * boys_f0(t_arg)
                            val += w_ab * w_cd * eri_prim

                    ERI[i, j, k, l] = val
                    ERI[j, i, k, l] = val
                    ERI[i, j, l, k] = val
                    ERI[j, i, l, k] = val
                    ERI[k, l, i, j] = val
                    ERI[l, k, i, j] = val
                    ERI[k, l, j, i] = val
                    ERI[l, k, j, i] = val

    # Verify exact 8-fold ERI symmetry & Cauchy-Schwarz bound
    sym_err = float(
        max(
            np.max(np.abs(ERI - np.transpose(ERI, (1, 0, 2, 3)))),
            np.max(np.abs(ERI - np.transpose(ERI, (0, 1, 3, 2)))),
            np.max(np.abs(ERI - np.transpose(ERI, (2, 3, 0, 1)))),
        )
    )
    # Cauchy-Schwarz: |(ij|kl)| <= sqrt((ij|ij)*(kl|kl))
    diag_pairs = np.array(
        [[max(0.0, float(ERI[i, j, i, j])) for j in range(n_bf)] for i in range(n_bf)],
        dtype=np.float64,
    )
    cs_bound = np.sqrt(np.einsum("ij,kl->ijkl", diag_pairs, diag_pairs))
    cs_violation = float(np.max(np.maximum(0.0, np.abs(ERI) - cs_bound)))

    return {
        "S": S,
        "T": T,
        "V": V,
        "H_core": T + V,
        "dipole_ao": dipole_ao,
        "ERI": ERI,
        "e_nuc": compute_nuclear_repulsion(atoms),
        "eri_symmetry_err": sym_err,
        "cauchy_schwarz_max_violation": cs_violation,
    }


def _single_h_atom_sto3g_energy(zeta_h: float = 1.24) -> float:
    """Exact STO-3G single-electron Hydrogen atom energy E(H) = <1s|T+V|1s>."""
    h_atom = [{"symbol": "H", "Z": 1, "coords": np.zeros(3, dtype=np.float64)}]
    h_basis = [
        build_contracted_s_gto(
            [0.0, 0.0, 0.0],
            [e * zeta_h * zeta_h for e in STO3G_1S_BASE_EXPS],
            STO3G_1S_BASE_COEFFS,
            atom_index=0,
            symbol="H",
            shell="1s",
        )
    ]
    ints = compute_sto3g_integrals(h_basis, h_atom)
    return float(ints["H_core"][0, 0])


# ===========================================================================
# CORE 2: DIIS-Accelerated Restricted Hartree-Fock (RHF) SCF Engine
# ===========================================================================
def _fock_from_density(H_core: np.ndarray, ERI: np.ndarray, P: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute G(P) = J(P) - 0.5*K(P) and Fock matrix F = H_core + G(P)."""
    J = np.einsum("ls,ijls->ij", P, ERI, optimize=True)
    K = np.einsum("ls,iljs->ij", P, ERI, optimize=True)
    G = J - 0.5 * K
    F = H_core + G
    return F, G


def _pulay_diis_extrapolate(
    fock_hist: list[np.ndarray],
    err_hist: list[np.ndarray],
) -> tuple[np.ndarray, bool]:
    """Compute Pulay DIIS extrapolated Fock matrix minimizing ||sum_k c_k e_k||_F^2 s.t. sum c_k = 1."""
    m = len(fock_hist)
    if m < 2:
        return fock_hist[-1], False

    # Try full history; if ill-conditioned (near convergence), shrink window gracefully
    for window in range(m, 1, -1):
        f_sub = fock_hist[-window:]
        e_sub = err_hist[-window:]
        B = np.zeros((window + 1, window + 1), dtype=np.float64)
        for i in range(window):
            for j in range(i, window):
                val = float(np.sum(e_sub[i] * e_sub[j]))
                B[i, j] = val
                B[j, i] = val
        B[:window, window] = -1.0
        B[window, :window] = -1.0
        B[window, window] = 0.0
        rhs = np.zeros(window + 1, dtype=np.float64)
        rhs[window] = -1.0
        try:
            cond = float(np.linalg.cond(B))
            if not math.isfinite(cond) or cond > 1.0e14:
                continue
            sol = np.linalg.solve(B, rhs)
            weights = sol[:window]
            if not np.all(np.isfinite(weights)) or abs(float(np.sum(weights)) - 1.0) > 1e-8:
                continue
            F_extrap = np.zeros_like(f_sub[0])
            for w, fm in zip(weights, f_sub):
                F_extrap += float(w) * fm
            return F_extrap, True
        except np.linalg.LinAlgError:
            continue

    return fock_hist[-1], False


def _run_rhf_core(
    mol: Mapping[str, Any],
    ints: Mapping[str, Any],
    *,
    use_diis: bool = True,
    diis_size: int = 8,
    max_iter: int = 120,
    conv_tol: float = 1.0e-12,
    check_variational: bool = True,
) -> dict[str, Any]:
    """Run exact closed-shell RHF SCF (or exact 1-electron solve for N_e=1)."""
    S: np.ndarray = ints["S"]
    T: np.ndarray = ints["T"]
    V: np.ndarray = ints["V"]
    H_core: np.ndarray = ints["H_core"]
    ERI: np.ndarray = ints["ERI"]
    dipole_ao: np.ndarray = ints["dipole_ao"]
    e_nuc: float = float(ints["e_nuc"])
    atoms = mol["atoms"]
    basis = mol["basis"]
    n_bf = len(basis)
    n_elec = int(mol["n_electrons"])

    # Symmetric orthogonalization X = S^{-1/2}
    s_evals, s_evecs = np.linalg.eigh(S)
    min_s_eval = float(np.min(s_evals))
    if min_s_eval <= 1.0e-10:
        raise ValueError(f"Near-singular overlap matrix S (min eigenvalue = {min_s_eval:.3e})")
    X = s_evecs @ np.diag(s_evals ** -0.5) @ s_evecs.T
    ortho_err = float(np.max(np.abs(X.T @ S @ X - np.eye(n_bf))))

    # Handle 1-electron atomic/molecular ions (e.g. H atom, H2+) cleanly
    if n_elec == 1:
        Fp = X.T @ H_core @ X
        eps, Cp = np.linalg.eigh(Fp)
        C = X @ Cp
        P = np.outer(C[:, 0], C[:, 0])
        e_elec = float(eps[0])
        e_tot = e_elec + e_nuc
        t_exp = float(np.sum(P * T))
        v_exp = float(np.sum(P * V)) + e_nuc
        mulliken_ps = P @ S
        atom_pops = [0.0] * len(atoms)
        for mu, bf in enumerate(basis):
            atom_pops[bf["atom_index"]] += float(mulliken_ps[mu, mu])
        return {
            "converged": True,
            "is_one_electron": True,
            "iterations": 1,
            "use_diis": False,
            "diis_steps_used": 0,
            "n_basis": n_bf,
            "n_electrons": 1,
            "n_occ": 1,
            "n_virt": n_bf - 1,
            "S": S,
            "T": T,
            "V": V,
            "H_core": H_core,
            "ERI": ERI,
            "X": X,
            "F": H_core.copy(),
            "C": C,
            "P": P,
            "orbital_energies": eps,
            "e_nuc": e_nuc,
            "e_elec": e_elec,
            "e_tot": e_tot,
            "t_kinetic": t_exp,
            "v_potential": v_exp,
            "virial_ratio": float(-v_exp / t_exp) if t_exp > 0 else 0.0,
            "virial_sum_err": abs((t_exp + v_exp) - e_tot),
            "commutator_err": float(np.max(np.abs(H_core @ P @ S - S @ P @ H_core))),
            "idempotency_err": float(np.max(np.abs(P @ S @ P - P))),
            "ortho_err": ortho_err,
            "density_diff": 0.0,
            "energy_diff": 0.0,
            "mulliken_total_electrons": float(np.trace(mulliken_ps)),
            "mulliken_conservation_err": abs(float(np.trace(mulliken_ps)) - 1.0),
            "mulliken_atom_populations": atom_pops,
            "mulliken_atom_charges": [float(atoms[a]["Z"]) - atom_pops[a] for a in range(len(atoms))],
            "dipole_au": [0.0, 0.0, 0.0],
            "dipole_norm_au": 0.0,
            "scf_history": [],
            "variational_check": {"checked": False, "passed": True, "min_delta_e": 0.0},
            "mo_energy_sum_err": 0.0,
            "min_overlap_eigenvalue": min_s_eval,
        }

    if n_elec % 2 != 0:
        raise ValueError(
            f"Restricted closed-shell RHF requires an even number of electrons, got N_e={n_elec} "
            f"(Z_tot={sum(a['Z'] for a in atoms)}, charge={mol['charge']})"
        )
    n_occ = n_elec // 2
    if n_occ > n_bf:
        raise ValueError(
            f"Not enough basis functions ({n_bf}) for N_occ={n_occ} doubly-occupied spatial orbitals"
        )

    # Core-Hamiltonian initial guess
    Fp0 = X.T @ H_core @ X
    _, Cp0 = np.linalg.eigh(Fp0)
    C = X @ Cp0
    P = 2.0 * (C[:, :n_occ] @ C[:, :n_occ].T)

    fock_hist: list[np.ndarray] = []
    err_hist: list[np.ndarray] = []
    scf_history: list[dict[str, float]] = []
    diis_steps_used = 0
    prev_e_tot: float | None = None
    converged = False
    F = H_core.copy()
    G = np.zeros_like(H_core)
    eps = np.zeros(n_bf, dtype=np.float64)
    comm_err = float("inf")
    d_rms = float("inf")
    d_e = float("inf")

    for it in range(1, max_iter + 1):
        F, G = _fock_from_density(H_core, ERI, P)
        e_elec = 0.5 * float(np.sum(P * (H_core + F)))
        e_tot = e_elec + e_nuc

        # Pulay commutator error e_ao = F P S - S P F and orthogonalized e_orth = X^T e_ao X
        e_ao = F @ P @ S - S @ P @ F
        e_orth = X.T @ e_ao @ X
        comm_err = float(np.max(np.abs(e_ao)))
        d_e = abs(e_tot - prev_e_tot) if prev_e_tot is not None else float("inf")

        if use_diis:
            fock_hist.append(F.copy())
            err_hist.append(e_orth.copy())
            if len(fock_hist) > diis_size:
                fock_hist.pop(0)
                err_hist.pop(0)

        if it > 1 and comm_err < conv_tol and d_rms < conv_tol and d_e < conv_tol:
            # Canonicalize final orbitals with exact converged Fock matrix
            Fp = X.T @ F @ X
            eps, Cp = np.linalg.eigh(Fp)
            C = X @ Cp
            P = 2.0 * (C[:, :n_occ] @ C[:, :n_occ].T)
            F, G = _fock_from_density(H_core, ERI, P)
            comm_err = float(np.max(np.abs(F @ P @ S - S @ P @ F)))
            e_elec = 0.5 * float(np.sum(P * (H_core + F)))
            e_tot = e_elec + e_nuc
            scf_history.append(
                {
                    "iter": int(it),
                    "e_tot": e_tot,
                    "commutator_err": comm_err,
                    "density_rms": d_rms,
                }
            )
            converged = True
            break

        if use_diis and len(fock_hist) >= 2:
            F_eff, used = _pulay_diis_extrapolate(fock_hist, err_hist)
            if used:
                diis_steps_used += 1
        else:
            F_eff = F

        Fp = X.T @ F_eff @ X
        eps, Cp = np.linalg.eigh(Fp)
        C = X @ Cp
        P_new = 2.0 * (C[:, :n_occ] @ C[:, :n_occ].T)
        d_rms = float(np.sqrt(np.mean((P_new - P) ** 2)))

        scf_history.append(
            {
                "iter": int(it),
                "e_tot": e_tot,
                "commutator_err": comm_err,
                "density_rms": d_rms,
            }
        )
        prev_e_tot = e_tot
        P = P_new

    # Final exact recomputation from final P
    F, G = _fock_from_density(H_core, ERI, P)
    Fp = X.T @ F @ X
    eps, Cp = np.linalg.eigh(Fp)
    C = X @ Cp
    P = 2.0 * (C[:, :n_occ] @ C[:, :n_occ].T)
    F, G = _fock_from_density(H_core, ERI, P)
    e_elec = 0.5 * float(np.sum(P * (H_core + F)))
    e_tot = e_elec + e_nuc
    comm_err = float(np.max(np.abs(F @ P @ S - S @ P @ F)))
    idemp_err = float(np.max(np.abs(P @ S @ P - 2.0 * P)))

    # Mulliken population analysis: Tr(PS) = N_e
    PS = P @ S
    mulliken_total = float(np.trace(PS))
    mulliken_err = abs(mulliken_total - float(n_elec))
    atom_pops = [0.0] * len(atoms)
    for mu, bf in enumerate(basis):
        atom_pops[bf["atom_index"]] += float(PS[mu, mu])
    atom_charges = [float(atoms[a]["Z"]) - atom_pops[a] for a in range(len(atoms))]

    # Exact energy decomposition & Virial ratio -V/T
    t_kinetic = float(np.sum(P * T))
    v_elec_nuc = float(np.sum(P * V))
    v_ee = 0.5 * float(np.sum(P * G))
    v_potential = v_elec_nuc + v_ee + e_nuc
    virial_ratio = float(-v_potential / t_kinetic) if t_kinetic > 0.0 else 0.0
    virial_sum_err = abs((t_kinetic + v_potential) - e_tot)

    # Exact MO energy identity: E_elec = sum_{i in occ} (h_ii^MO + eps_i)
    h_mo_diag = np.diag(C.T @ H_core @ C)
    e_elec_from_mo = float(np.sum(h_mo_diag[:n_occ] + eps[:n_occ]))
    mo_energy_sum_err = abs(e_elec_from_mo - e_elec)

    # Exact electronic + nuclear molecular electric dipole moment (atomic units, e*a0)
    dip_nuc = np.zeros(3, dtype=np.float64)
    for atom in atoms:
        dip_nuc += float(atom["Z"]) * atom["coords"]
    dip_elec = np.array([float(np.sum(P * dipole_ao[axis])) for axis in range(3)], dtype=np.float64)
    dip_tot = dip_nuc - dip_elec
    dip_norm = float(np.linalg.norm(dip_tot))

    # Strict Variational Minimum Check: unitary orbital rotations C(kappa) = C exp(K)
    # Must satisfy Brillouin's theorem (dE/dkappa = 4 F_ia^MO = 0) and E(kappa) > E_RHF for small kappa != 0
    variational_check: dict[str, Any] = {
        "checked": False,
        "passed": True,
        "min_delta_e": 0.0,
        "max_brillouin_grad_fd4": 0.0,
        "max_brillouin_grad_exact": 0.0,
        "n_rotations_tested": 0,
    }
    if check_variational and n_occ < n_bf:
        F_mo = C.T @ F @ C
        delta_es: list[float] = []
        grads_fd4: list[float] = []
        grads_exact: list[float] = []
        kappa = 1.0e-3
        for i in range(n_occ):
            for a in range(n_occ, n_bf):
                # Exact 2x2 Givens rotation in (i, a) plane preserves C^T S C = I exactly!
                def _rot_energy(angle: float) -> float:
                    c_r = math.cos(angle)
                    s_r = math.sin(angle)
                    C_rot = C.copy()
                    C_rot[:, i] = c_r * C[:, i] + s_r * C[:, a]
                    C_rot[:, a] = -s_r * C[:, i] + c_r * C[:, a]
                    P_rot = 2.0 * (C_rot[:, :n_occ] @ C_rot[:, :n_occ].T)
                    F_rot, _ = _fock_from_density(H_core, ERI, P_rot)
                    return 0.5 * float(np.sum(P_rot * (H_core + F_rot))) + e_nuc

                e_p1 = _rot_energy(kappa)
                e_m1 = _rot_energy(-kappa)
                e_p2 = _rot_energy(2.0 * kappa)
                e_m2 = _rot_energy(-2.0 * kappa)
                delta_es.append(min(e_p1 - e_tot, e_m1 - e_tot))
                # 4th-order Richardson central difference eliminates O(kappa^2) cubic asymmetry term
                grad_fd4 = abs((-e_p2 + 8.0 * e_p1 - 8.0 * e_m1 + e_m2) / (12.0 * kappa))
                grads_fd4.append(grad_fd4)
                grads_exact.append(abs(4.0 * float(F_mo[i, a])))

        min_de = float(min(delta_es)) if delta_es else 0.0
        max_grad_fd4 = float(max(grads_fd4)) if grads_fd4 else 0.0
        max_grad_exact = float(max(grads_exact)) if grads_exact else 0.0
        variational_check = {
            "checked": True,
            "passed": bool(
                min_de >= -1.0e-13 and max_grad_fd4 < 1.0e-8 and max_grad_exact < 1.0e-11
            ),
            "min_delta_e": min_de,
            "max_brillouin_grad_fd4": max_grad_fd4,
            "max_brillouin_grad_exact": max_grad_exact,
            "n_rotations_tested": len(delta_es),
        }

    return {
        "converged": converged,
        "is_one_electron": False,
        "iterations": len(scf_history),
        "use_diis": bool(use_diis),
        "diis_steps_used": int(diis_steps_used),
        "n_basis": n_bf,
        "n_electrons": n_elec,
        "n_occ": n_occ,
        "n_virt": n_bf - n_occ,
        "S": S,
        "T": T,
        "V": V,
        "H_core": H_core,
        "ERI": ERI,
        "X": X,
        "F": F,
        "C": C,
        "P": P,
        "orbital_energies": eps,
        "e_nuc": e_nuc,
        "e_elec": e_elec,
        "e_tot": e_tot,
        "t_kinetic": t_kinetic,
        "v_potential": v_potential,
        "virial_ratio": virial_ratio,
        "virial_sum_err": virial_sum_err,
        "commutator_err": comm_err,
        "idempotency_err": idemp_err,
        "ortho_err": ortho_err,
        "density_diff": d_rms if math.isfinite(d_rms) else 0.0,
        "energy_diff": d_e if math.isfinite(d_e) else 0.0,
        "mulliken_total_electrons": mulliken_total,
        "mulliken_conservation_err": mulliken_err,
        "mulliken_atom_populations": atom_pops,
        "mulliken_atom_charges": atom_charges,
        "dipole_au": [float(x) for x in dip_tot],
        "dipole_norm_au": dip_norm,
        "scf_history": scf_history,
        "variational_check": variational_check,
        "mo_energy_sum_err": mo_energy_sum_err,
        "min_overlap_eigenvalue": min_s_eval,
    }


def solve_run_rhf_scf(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 1: Exact STO-3G integrals + DIIS-accelerated Roothaan-Hall RHF SCF solver."""
    t0 = time.perf_counter()
    mol = _resolve_molecule_spec(params)
    use_diis = _as_bool(params.get("use_diis", True), "use_diis")
    diis_size = _as_int(params.get("diis_size", 8), "diis_size", min_val=2, max_val=MAX_DIIS_SIZE)
    max_iter = _as_int(params.get("max_iter", 120), "max_iter", min_val=1, max_val=MAX_SCF_ITER)
    conv_tol = _as_float(params.get("conv_tol", 1.0e-12), "conv_tol", min_val=1.0e-14, max_val=1.0e-3)
    check_var = _as_bool(params.get("check_variational", True), "check_variational")
    compare_no_diis = _as_bool(params.get("compare_no_diis", False), "compare_no_diis")

    ints = compute_sto3g_integrals(mol["basis"], mol["atoms"])
    res = _run_rhf_core(
        mol,
        ints,
        use_diis=use_diis,
        diis_size=diis_size,
        max_iter=max_iter,
        conv_tol=conv_tol,
        check_variational=check_var,
    )

    no_diis_comparison: dict[str, Any] | None = None
    if compare_no_diis and not res["is_one_electron"]:
        plain = _run_rhf_core(
            mol,
            ints,
            use_diis=False,
            diis_size=diis_size,
            max_iter=max_iter,
            conv_tol=conv_tol,
            check_variational=False,
        )
        no_diis_comparison = {
            "plain_scf_converged": bool(plain["converged"]),
            "plain_scf_iterations": int(plain["iterations"]),
            "diis_iterations": int(res["iterations"]),
            "energy_agreement_ha": abs(float(res["e_tot"]) - float(plain["e_tot"])),
        }

    n_occ = res["n_occ"]
    n_bf = res["n_basis"]
    eps = res["orbital_energies"]
    homo_e = float(eps[n_occ - 1])
    lumo_e = float(eps[n_occ]) if n_occ < n_bf else None
    homo_lumo_gap = (float(lumo_e - homo_e)) if lumo_e is not None else None

    # Quantitative verification checks
    checks = {
        "scf_converged": bool(res["converged"]),
        "commutator_below_tol": bool(res["commutator_err"] < max(conv_tol * 10.0, 1.0e-11)),
        "idempotency_exact": bool(res["idempotency_err"] < 1.0e-12),
        "mulliken_conservation_exact": bool(res["mulliken_conservation_err"] < 1.0e-12),
        "orthogonalizer_exact": bool(res["ortho_err"] < 1.0e-12),
        "virial_energy_partition_exact": bool(res["virial_sum_err"] < 1.0e-12),
        "mo_energy_sum_identity_exact": bool(res["mo_energy_sum_err"] < 1.0e-12),
        "eri_8fold_symmetry_exact": bool(ints["eri_symmetry_err"] < 1.0e-13),
        "cauchy_schwarz_exact": bool(ints["cauchy_schwarz_max_violation"] < 1.0e-13),
        "variational_minimum_verified": bool(res["variational_check"]["passed"]),
    }

    out: dict[str, Any] = {
        "ok": True,
        "verified": bool(all(checks.values())),
        "mode": "run_rhf_scf",
        "action": "run_rhf_scf",
        "oracle": ORACLE_NAME,
        "tool_number": TOOL_NUMBER,
        "wave": WAVE_TAG,
        "schema_version": SCHEMA_VERSION,
        "molecule": mol["molecule"],
        "charge": int(mol["charge"]),
        "n_atoms": len(mol["atoms"]),
        "n_basis": n_bf,
        "n_electrons": int(mol["n_electrons"]),
        "n_occ": n_occ,
        "n_virt": int(res["n_virt"]),
        "geometry_bohr": [
            {"symbol": a["symbol"], "Z": int(a["Z"]), "coords": [float(x) for x in a["coords"]]}
            for a in mol["atoms"]
        ],
        "converged": bool(res["converged"]),
        "iterations": int(res["iterations"]),
        "use_diis": bool(res["use_diis"]),
        "diis_steps_used": int(res["diis_steps_used"]),
        "e_nuc_ha": float(res["e_nuc"]),
        "e_elec_ha": float(res["e_elec"]),
        "e_tot_ha": float(res["e_tot"]),
        "t_kinetic_ha": float(res["t_kinetic"]),
        "v_potential_ha": float(res["v_potential"]),
        "virial_ratio_neg_V_over_T": float(res["virial_ratio"]),
        "virial_sum_err": float(res["virial_sum_err"]),
        "orbital_energies_ha": [float(x) for x in eps],
        "homo_energy_ha": homo_e,
        "lumo_energy_ha": lumo_e,
        "homo_lumo_gap_ha": homo_lumo_gap,
        "commutator_err": float(res["commutator_err"]),
        "idempotency_err": float(res["idempotency_err"]),
        "ortho_err": float(res["ortho_err"]),
        "mo_energy_sum_err": float(res["mo_energy_sum_err"]),
        "min_overlap_eigenvalue": float(res["min_overlap_eigenvalue"]),
        "mulliken_total_electrons": float(res["mulliken_total_electrons"]),
        "mulliken_conservation_err": float(res["mulliken_conservation_err"]),
        "mulliken_atom_populations": [float(x) for x in res["mulliken_atom_populations"]],
        "mulliken_atom_charges": [float(x) for x in res["mulliken_atom_charges"]],
        "dipole_moment_au": res["dipole_au"],
        "dipole_moment_norm_au": float(res["dipole_norm_au"]),
        "overlap_matrix": res["S"].tolist(),
        "kinetic_matrix": res["T"].tolist(),
        "nuclear_matrix": res["V"].tolist(),
        "fock_matrix": res["F"].tolist(),
        "density_matrix": res["P"].tolist(),
        "mo_coefficients": res["C"].tolist(),
        "eri_symmetry_err": float(ints["eri_symmetry_err"]),
        "cauchy_schwarz_max_violation": float(ints["cauchy_schwarz_max_violation"]),
        "variational_check": res["variational_check"],
        "checks": checks,
        "scf_history": res["scf_history"],
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }
    if no_diis_comparison is not None:
        out["no_diis_comparison"] = no_diis_comparison
    return _finalize_result(out)


# ===========================================================================
# CORE 3: Exact 4-Index AO->MO ERI Transform, MP2 & Exact Slater-Condon FCI
# ===========================================================================
def transform_ao_to_mo(
    H_core: np.ndarray,
    ERI_ao: np.ndarray,
    C: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact O(N^5) quarter-step AO -> MO integral transformation (chemists' notation)."""
    h_mo = C.T @ H_core @ C
    t1 = np.einsum("mp,mnls->pnls", C, ERI_ao, optimize=True)
    t2 = np.einsum("nq,pnls->pqls", C, t1, optimize=True)
    t3 = np.einsum("lr,pqls->pqrs", C, t2, optimize=True)
    eri_mo = np.einsum("st,pqrs->pqrt", C, t3, optimize=True)
    return h_mo, eri_mo


def compute_mp2_closed_shell(
    orbital_energies: np.ndarray,
    eri_mo: np.ndarray,
    n_occ: int,
) -> dict[str, Any]:
    """Exact closed-shell MP2 correlation energy decomposed into OS and SS terms."""
    n_orb = len(orbital_energies)
    if n_occ >= n_orb:
        return {
            "e_corr_mp2_ha": 0.0,
            "e_corr_os_ha": 0.0,
            "e_corr_ss_ha": 0.0,
            "min_denom_ha": 0.0,
            "has_virtuals": False,
        }
    e_os = 0.0
    e_ss = 0.0
    min_abs_denom = float("inf")
    for i in range(n_occ):
        for j in range(n_occ):
            for a in range(n_occ, n_orb):
                for b in range(n_occ, n_orb):
                    denom = float(
                        orbital_energies[i]
                        + orbital_energies[j]
                        - orbital_energies[a]
                        - orbital_energies[b]
                    )
                    if abs(denom) < 1.0e-12:
                        raise ValueError("Degenerate HOMO-LUMO gap makes MP2 denominator singular")
                    min_abs_denom = min(min_abs_denom, abs(denom))
                    ia_jb = float(eri_mo[i, a, j, b])
                    ib_ja = float(eri_mo[i, b, j, a])
                    e_os += (ia_jb * ia_jb) / denom
                    e_ss += (ia_jb * (ia_jb - ib_ja)) / denom
    return {
        "e_corr_mp2_ha": float(e_os + e_ss),
        "e_corr_os_ha": float(e_os),
        "e_corr_ss_ha": float(e_ss),
        "min_denom_ha": float(min_abs_denom),
        "has_virtuals": True,
    }


def _slater_excitation_sign(det_bits: int, remove_orbs: Sequence[int], add_orbs: Sequence[int]) -> float:
    """Compute exact fermionic parity sign (+1/-1) when applying a^dag_{add} ... a_{rem} to |det>."""
    # Interleaved spin-orbital ordering: spin-orbital index p = 2*spatial + spin (spin in {0:alpha, 1:beta})
    # Bit p corresponds to mask (1 << p); convention |p_0 p_1 ...> with p_0 < p_1 < ...
    bits = int(det_bits)
    sign = 1.0
    # Annihilate in given order (right-to-left)
    for p in remove_orbs:
        # Count occupied orbitals with index < p
        below = bits & ((1 << p) - 1)
        if below.bit_count() % 2 == 1:
            sign = -sign
        bits ^= 1 << p
    # Create in reverse order so final creation order matches a^dag_{add[0]} a^dag_{add[1]} ...
    for p in reversed(add_orbs):
        below = bits & ((1 << p) - 1)
        if below.bit_count() % 2 == 1:
            sign = -sign
        bits |= 1 << p
    return sign


def compute_exact_fci_slater_condon(
    h_mo: np.ndarray,
    eri_mo: np.ndarray,
    e_nuc: float,
    n_alpha: int,
    n_beta: int,
) -> dict[str, Any]:
    """Exact Full Configuration Interaction (FCI) via Slater-Condon rules in S_z=(N_a-N_b)/2 sector.

    Uses spin-orbital indexing p = 2 * spatial + spin (spin=0 alpha, spin=1 beta).
    Also computes exact 1-particle reduced density matrix (1-RDM) and natural orbital
    occupation numbers (NOONs) of the exact FCI ground state!
    """
    n_spatial = h_mo.shape[0]
    if n_spatial > MAX_BASIS_FCI:
        raise ValueError(f"Exact FCI spatial orbital count {n_spatial} exceeds cap ({MAX_BASIS_FCI})")
    n_spin_orb = 2 * n_spatial

    # Build spin-orbital 1-electron h1[p, q] and antisymmetrized 2-electron physicists' <pq||rs>
    h1 = np.zeros((n_spin_orb, n_spin_orb), dtype=np.float64)
    for p in range(n_spin_orb):
        for q in range(n_spin_orb):
            if (p & 1) == (q & 1):
                h1[p, q] = h_mo[p >> 1, q >> 1]

    # Physicists' <pq|rs> = delta_{s_p, s_r} delta_{s_q, s_s} (p r | q s)_chem
    g_asym = np.zeros((n_spin_orb, n_spin_orb, n_spin_orb, n_spin_orb), dtype=np.float64)
    for p in range(n_spin_orb):
        sp, ip = p & 1, p >> 1
        for q in range(n_spin_orb):
            sq, iq = q & 1, q >> 1
            for r in range(n_spin_orb):
                sr, ir = r & 1, r >> 1
                for s in range(n_spin_orb):
                    ss, is_ = s & 1, s >> 1
                    coul = eri_mo[ip, ir, iq, is_] if (sp == sr and sq == ss) else 0.0
                    exch = eri_mo[ip, is_, iq, ir] if (sp == ss and sq == sr) else 0.0
                    g_asym[p, q, r, s] = coul - exch

    # Enumerate all (n_alpha, n_beta) Slater determinants as bitmasks
    alpha_orbs = [2 * i for i in range(n_spatial)]
    beta_orbs = [2 * i + 1 for i in range(n_spatial)]
    dets: list[int] = []
    det_occ: list[tuple[int, ...]] = []
    for a_comb in itertools.combinations(alpha_orbs, n_alpha):
        for b_comb in itertools.combinations(beta_orbs, n_beta):
            occ = tuple(sorted(a_comb + b_comb))
            mask = 0
            for o in occ:
                mask |= 1 << o
            dets.append(mask)
            det_occ.append(occ)

    n_det = len(dets)
    H_fci = np.zeros((n_det, n_det), dtype=np.float64)

    for I in range(n_det):
        di = dets[I]
        occ_i = det_occ[I]
        # Diagonal Slater-Condon matrix element
        e_diag = float(e_nuc)
        for p in occ_i:
            e_diag += h1[p, p]
        for idx_a in range(len(occ_i)):
            p = occ_i[idx_a]
            for idx_b in range(idx_a + 1, len(occ_i)):
                q = occ_i[idx_b]
                e_diag += g_asym[p, q, p, q]
        H_fci[I, I] = e_diag

        # Off-diagonal elements (differ by 1 or 2 spin-orbitals)
        for J in range(I + 1, n_det):
            dj = dets[J]
            diff = di ^ dj
            n_diff = diff.bit_count()
            if n_diff == 2:
                # Single excitation: rem in di\dj, add in dj\di
                rem_mask = di & ~dj
                add_mask = dj & ~di
                p = rem_mask.bit_length() - 1
                q = add_mask.bit_length() - 1
                sign = _slater_excitation_sign(di, (p,), (q,))
                common = di & dj
                val = h1[q, p]
                for r in occ_i:
                    if (common >> r) & 1:
                        val += g_asym[q, r, p, r]
                H_fci[I, J] = H_fci[J, I] = sign * val
            elif n_diff == 4:
                # Double excitation: (p1 < p2) in di\dj -> (q1 < q2) in dj\di
                rem_mask = di & ~dj
                add_mask = dj & ~di
                rems = [o for o in range(n_spin_orb) if (rem_mask >> o) & 1]
                adds = [o for o in range(n_spin_orb) if (add_mask >> o) & 1]
                p1, p2 = rems[0], rems[1]
                q1, q2 = adds[0], adds[1]
                # Sign of a^dag_{q1} a^dag_{q2} a_{p2} a_{p1} |di> = sign * |dj>
                sign = _slater_excitation_sign(di, (p1, p2), (q1, q2))
                val = g_asym[q1, q2, p1, p2]
                H_fci[I, J] = H_fci[J, I] = sign * val

    evals, evecs = np.linalg.eigh(H_fci)
    gs_vec = evecs[:, 0]
    # Canonical sign: make largest-magnitude amplitude (or HF determinant) positive
    if abs(gs_vec[0]) > 1e-12:
        if gs_vec[0] < 0.0:
            gs_vec = -gs_vec
    elif gs_vec[int(np.argmax(np.abs(gs_vec)))] < 0.0:
        gs_vec = -gs_vec

    # Exact 1-particle reduced density matrix gamma_{pq} = <Psi| a^dag_p a_q |Psi>
    det_to_idx = {d: idx for idx, d in enumerate(dets)}
    rdm1_spin = np.zeros((n_spin_orb, n_spin_orb), dtype=np.float64)
    for I, di in enumerate(dets):
        ci = gs_vec[I]
        if abs(ci) < 1e-15:
            continue
        for q in det_occ[I]:
            # Diagonal p == q
            rdm1_spin[q, q] += ci * ci
            # Off-diagonal p != q (same spin)
            for p in range(n_spin_orb):
                if p == q or (p & 1) != (q & 1) or ((di >> p) & 1):
                    continue
                dj = (di ^ (1 << q)) | (1 << p)
                J = det_to_idx.get(dj)
                if J is not None:
                    sign = _slater_excitation_sign(di, (q,), (p,))
                    rdm1_spin[p, q] += ci * gs_vec[J] * sign

    # Sum over spin to get spatial 1-RDM gamma_spatial[i, j] = gamma_{i a, j a} + gamma_{i b, j b}
    rdm1_spatial = np.zeros((n_spatial, n_spatial), dtype=np.float64)
    for i in range(n_spatial):
        for j in range(n_spatial):
            rdm1_spatial[i, j] = rdm1_spin[2 * i, 2 * j] + rdm1_spin[2 * i + 1, 2 * j + 1]
    noons = np.sort(np.linalg.eigvalsh(rdm1_spatial))[::-1]

    det_labels = [
        "".join("1" if ((d >> p) & 1) else "0" for p in range(n_spin_orb))
        for d in dets
    ]

    return {
        "n_determinants": n_det,
        "determinant_labels": det_labels,
        "eigenvalues_ha": [float(x) for x in evals],
        "e_fci_ha": float(evals[0]),
        "ground_state_amplitudes": {
            det_labels[k]: float(gs_vec[k]) for k in range(n_det) if abs(gs_vec[k]) > 1e-12
        },
        "rdm1_spatial": rdm1_spatial,
        "natural_orbital_occupations": [float(x) for x in noons],
        "rdm1_trace": float(np.trace(rdm1_spatial)),
        "rdm1_trace_err": abs(float(np.trace(rdm1_spatial)) - float(n_alpha + n_beta)),
        "H_fci_matrix": H_fci,
    }


def _default_h2_dissociation_grid() -> list[float]:
    return [0.7, 0.9, 1.1, 1.4, 1.8, 2.2, 2.8, 3.4, 4.0, 6.0]


def solve_run_mp2_and_fci(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 2: Exact AO->MO ERI transform, MP2 correlation, exact FCI & optional dissociation curve."""
    t0 = time.perf_counter()
    mol = _resolve_molecule_spec(params)
    if mol["n_electrons"] % 2 != 0:
        raise ValueError("Closed-shell MP2 & FCI require an even electron count")
    if len(mol["basis"]) > MAX_BASIS_FCI:
        raise ValueError(
            f"Exact FCI supports up to {MAX_BASIS_FCI} spatial orbitals; got {len(mol['basis'])}"
        )

    ints = compute_sto3g_integrals(mol["basis"], mol["atoms"])
    rhf = _run_rhf_core(mol, ints, use_diis=True, check_variational=False)
    C = rhf["C"]
    n_occ = rhf["n_occ"]

    h_mo, eri_mo = transform_ao_to_mo(ints["H_core"], ints["ERI"], C)
    mo_sym_err = float(
        max(
            np.max(np.abs(eri_mo - np.transpose(eri_mo, (1, 0, 2, 3)))),
            np.max(np.abs(eri_mo - np.transpose(eri_mo, (0, 1, 3, 2)))),
            np.max(np.abs(eri_mo - np.transpose(eri_mo, (2, 3, 0, 1)))),
        )
    )
    # Recompute RHF energy strictly from MO integrals to verify AO -> MO transformation exactness
    e_rhf_mo = float(rhf["e_nuc"])
    for i in range(n_occ):
        e_rhf_mo += 2.0 * float(h_mo[i, i])
        for j in range(n_occ):
            e_rhf_mo += 2.0 * float(eri_mo[i, i, j, j]) - float(eri_mo[i, j, j, i])
    ao_vs_mo_rhf_err = abs(e_rhf_mo - float(rhf["e_tot"]))

    mp2 = compute_mp2_closed_shell(rhf["orbital_energies"], eri_mo, n_occ)
    e_mp2_tot = float(rhf["e_tot"]) + float(mp2["e_corr_mp2_ha"])

    fci = compute_exact_fci_slater_condon(h_mo, eri_mo, float(rhf["e_nuc"]), n_occ, n_occ)
    e_fci = float(fci["e_fci_ha"])
    e_corr_fci = e_fci - float(rhf["e_tot"])

    include_curve = _as_bool(params.get("include_dissociation_curve", False), "include_dissociation_curve")
    scan_raw = params.get("scan_bond_lengths", None)
    curve_data: dict[str, Any] | None = None

    if include_curve or scan_raw is not None:
        if len(mol["atoms"]) != 2:
            raise ValueError("Dissociation curve scan requires a 2-atom diatomic molecule")
        if scan_raw is None:
            r_grid = _default_h2_dissociation_grid()
        else:
            if not isinstance(scan_raw, (list, tuple)) or len(scan_raw) == 0:
                raise ValueError("scan_bond_lengths must be a non-empty list of bond lengths in bohr")
            if len(scan_raw) > MAX_SCAN_POINTS:
                raise ValueError(f"scan_bond_lengths exceeds cap ({MAX_SCAN_POINTS})")
            r_grid = [
                _as_float(r, f"scan_bond_lengths[{idx}]", min_val=MIN_INTERATOMIC_DIST_BOHR, max_val=MAX_INTERATOMIC_DIST_BOHR)
                for idx, r in enumerate(scan_raw)
            ]

        sym_a, sym_b = mol["atoms"][0]["symbol"], mol["atoms"][1]["symbol"]
        z_over = params.get("zeta_overrides", None)
        points: list[dict[str, Any]] = []
        for R_val in r_grid:
            p_sub: dict[str, Any] = {
                "atoms": [
                    {"symbol": sym_a, "coords": [0.0, 0.0, 0.0]},
                    {"symbol": sym_b, "coords": [0.0, 0.0, R_val]},
                ],
                "charge": int(mol["charge"]),
            }
            if z_over is not None:
                p_sub["zeta_overrides"] = z_over
            mol_r = _resolve_molecule_spec(p_sub)
            ints_r = compute_sto3g_integrals(mol_r["basis"], mol_r["atoms"])
            rhf_r = _run_rhf_core(mol_r, ints_r, use_diis=True, check_variational=False)
            h_mo_r, eri_mo_r = transform_ao_to_mo(ints_r["H_core"], ints_r["ERI"], rhf_r["C"])
            mp2_r = compute_mp2_closed_shell(rhf_r["orbital_energies"], eri_mo_r, rhf_r["n_occ"])
            fci_r = compute_exact_fci_slater_condon(
                h_mo_r, eri_mo_r, float(rhf_r["e_nuc"]), rhf_r["n_occ"], rhf_r["n_occ"]
            )
            pt: dict[str, Any] = {
                "R_bohr": float(R_val),
                "e_rhf_ha": float(rhf_r["e_tot"]),
                "e_mp2_ha": float(rhf_r["e_tot"]) + float(mp2_r["e_corr_mp2_ha"]),
                "e_fci_ha": float(fci_r["e_fci_ha"]),
                "e_corr_fci_ha": float(fci_r["e_fci_ha"]) - float(rhf_r["e_tot"]),
                "natural_orbital_occupations": fci_r["natural_orbital_occupations"],
            }
            # For 2-spatial-orbital / 2-electron systems, cross-check 4-qubit VQE-UCCSD at every R
            if len(mol_r["basis"]) == 2 and mol_r["n_electrons"] == 2:
                ans = "uccsd_1param" if (sym_a == sym_b and z_over is None) else "uccsd_full"
                vqe_r = _run_jw_vqe_core(h_mo_r, eri_mo_r, float(rhf_r["e_nuc"]), ansatz=ans)
                pt["e_vqe_uccsd_ha"] = float(vqe_r["e_vqe_ha"])
                pt["vqe_vs_fci_err_ha"] = abs(float(vqe_r["e_vqe_ha"]) - float(fci_r["e_fci_ha"]))
            points.append(pt)

        e_two_h = 2.0 * _single_h_atom_sto3g_energy() if (sym_a == "H" and sym_b == "H" and mol["charge"] == 0) else None
        max_r_pt = max(points, key=lambda x: x["R_bohr"])
        min_fci_pt = min(points, key=lambda x: x["e_fci_ha"])
        curve_data = {
            "n_points": len(points),
            "points": points,
            "fci_minimum_R_bohr": float(min_fci_pt["R_bohr"]),
            "fci_minimum_energy_ha": float(min_fci_pt["e_fci_ha"]),
            "largest_R_bohr": float(max_r_pt["R_bohr"]),
            "largest_R_rhf_minus_fci_ha": float(max_r_pt["e_rhf_ha"] - max_r_pt["e_fci_ha"]),
            "all_fci_le_rhf": bool(all(p["e_fci_ha"] <= p["e_rhf_ha"] + 1.0e-12 for p in points)),
        }
        if e_two_h is not None:
            curve_data["asymptotic_2E_H_ha"] = float(e_two_h)
            curve_data["largest_R_rhf_dissociation_err_ha"] = float(max_r_pt["e_rhf_ha"] - e_two_h)
            curve_data["largest_R_fci_dissociation_err_ha"] = abs(float(max_r_pt["e_fci_ha"] - e_two_h))
        if all("vqe_vs_fci_err_ha" in p for p in points):
            curve_data["max_vqe_vs_fci_err_ha"] = float(max(p["vqe_vs_fci_err_ha"] for p in points))

    checks = {
        "rhf_converged": bool(rhf["converged"]),
        "ao_vs_mo_rhf_exact": bool(ao_vs_mo_rhf_err < 1.0e-12),
        "mo_eri_8fold_symmetry_exact": bool(mo_sym_err < 1.0e-13),
        "mp2_correlation_non_positive": bool(mp2["e_corr_mp2_ha"] <= 1.0e-15),
        "fci_variational_bound_e_fci_le_e_rhf": bool(e_fci <= float(rhf["e_tot"]) + 1.0e-13),
        "rdm1_trace_conservation_exact": bool(fci["rdm1_trace_err"] < 1.0e-12),
    }
    if curve_data is not None:
        checks["curve_fci_le_rhf_everywhere"] = bool(curve_data["all_fci_le_rhf"])

    out: dict[str, Any] = {
        "ok": True,
        "verified": bool(all(checks.values())),
        "mode": "run_mp2_and_fci",
        "action": "run_mp2_and_fci",
        "oracle": ORACLE_NAME,
        "tool_number": TOOL_NUMBER,
        "wave": WAVE_TAG,
        "schema_version": SCHEMA_VERSION,
        "molecule": mol["molecule"],
        "charge": int(mol["charge"]),
        "n_basis": int(rhf["n_basis"]),
        "n_electrons": int(mol["n_electrons"]),
        "e_rhf_ha": float(rhf["e_tot"]),
        "e_rhf_mo_ha": float(e_rhf_mo),
        "ao_vs_mo_rhf_err_ha": float(ao_vs_mo_rhf_err),
        "mo_eri_symmetry_err": float(mo_sym_err),
        "e_corr_mp2_ha": float(mp2["e_corr_mp2_ha"]),
        "e_corr_mp2_os_ha": float(mp2["e_corr_os_ha"]),
        "e_corr_mp2_ss_ha": float(mp2["e_corr_ss_ha"]),
        "e_mp2_ha": float(e_mp2_tot),
        "n_fci_determinants": int(fci["n_determinants"]),
        "e_fci_ha": float(e_fci),
        "e_corr_fci_ha": float(e_corr_fci),
        "fci_eigenvalues_ha": fci["eigenvalues_ha"][: min(10, len(fci["eigenvalues_ha"]))],
        "fci_ground_state_amplitudes": fci["ground_state_amplitudes"],
        "natural_orbital_occupations": fci["natural_orbital_occupations"],
        "rdm1_trace": float(fci["rdm1_trace"]),
        "rdm1_trace_err": float(fci["rdm1_trace_err"]),
        "checks": checks,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }
    if curve_data is not None:
        out["dissociation_curve"] = curve_data
    return _finalize_result(out)


# ===========================================================================
# CORE 4: Exact 4-Qubit Jordan-Wigner Hamiltonian & VQE-UCCSD Engine
# ===========================================================================
_PAULI_I = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.complex128)
_PAULI_X = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
_PAULI_Y = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
_PAULI_Z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
_PAULI_MAP: dict[str, np.ndarray] = {"I": _PAULI_I, "X": _PAULI_X, "Y": _PAULI_Y, "Z": _PAULI_Z}


def _kron_all(mats: Sequence[np.ndarray]) -> np.ndarray:
    out = mats[0]
    for m in mats[1:]:
        out = np.kron(out, m)
    return out


def build_jw_fermionic_operators(n_qubits: int = 4) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Construct exact Jordan-Wigner annihilation (a_j) and creation (a_j^dag) matrices in C^{2^n x 2^n}."""
    a_loc = 0.5 * (_PAULI_X + 1.0j * _PAULI_Y)
    ad_loc = 0.5 * (_PAULI_X - 1.0j * _PAULI_Y)
    ann: list[np.ndarray] = []
    cre: list[np.ndarray] = []
    for j in range(n_qubits):
        ops_a = [_PAULI_Z] * j + [a_loc] + [_PAULI_I] * (n_qubits - 1 - j)
        ops_ad = [_PAULI_Z] * j + [ad_loc] + [_PAULI_I] * (n_qubits - 1 - j)
        ann.append(_kron_all(ops_a))
        cre.append(_kron_all(ops_ad))
    return ann, cre


def _decompose_4qubit_pauli(mat: np.ndarray, *, tol: float = 1.0e-12) -> dict[str, complex]:
    """Exact Hilbert-Schmidt decomposition M = sum_{P in {I,X,Y,Z}^4} c_P P."""
    terms: dict[str, complex] = {}
    for p0 in "IXYZ":
        m0 = _PAULI_MAP[p0]
        for p1 in "IXYZ":
            m01 = np.kron(m0, _PAULI_MAP[p1])
            for p2 in "IXYZ":
                m012 = np.kron(m01, _PAULI_MAP[p2])
                for p3 in "IXYZ":
                    P = np.kron(m012, _PAULI_MAP[p3])
                    coeff = complex(np.trace(P.conj().T @ mat) / 16.0)
                    if abs(coeff) > tol:
                        terms[p0 + p1 + p2 + p3] = coeff
    return terms


def _skew_hermitian_exp_and_frechet(
    A: np.ndarray,
    directions: Sequence[np.ndarray],
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Exact matrix exponential U = exp(A) and exact Frechet derivatives D_{B_k} exp(A).

    Since A is skew-Hermitian (A^dag = -A), M = -i A is Hermitian with eigendecomposition
    M = V diag(w) V^dag, so U = V diag(exp(i w)) V^dag and
    D_B exp(A) = V [ (V^dag B V) * K ] V^dag where K_{jk} = (e^{i w_j} - e^{i w_k}) / (i(w_j - w_k)).
    """
    M = -1.0j * A
    M = 0.5 * (M + M.conj().T)
    w, V = np.linalg.eigh(M)
    exp_iw = np.exp(1.0j * w)
    U = (V * exp_iw[None, :]) @ V.conj().T

    n = len(w)
    diff = w[:, None] - w[None, :]
    K = np.empty((n, n), dtype=np.complex128)
    mask = np.abs(diff) > 1.0e-10
    K[mask] = (exp_iw[:, None] - exp_iw[None, :])[mask] / (1.0j * diff[mask])
    # Exact Taylor limit when w_j -> w_k: exp(i*(w_j+w_k)/2) * sinc((w_j-w_k)/2)
    avg = 0.5 * (w[:, None] + w[None, :])
    half_d = 0.5 * diff
    K[~mask] = np.exp(1.0j * avg[~mask]) * (1.0 - (half_d[~mask] ** 2) / 6.0)

    Vh = V.conj().T
    derivs: list[np.ndarray] = []
    for B in directions:
        B_eig = Vh @ B @ V
        dU = V @ (B_eig * K) @ Vh
        derivs.append(dU)
    return U, derivs


def _run_jw_vqe_core(
    h_mo: np.ndarray,
    eri_mo: np.ndarray,
    e_nuc: float,
    *,
    ansatz: str = "uccsd_1param",
    vqe_max_iter: int = 80,
) -> dict[str, Any]:
    """Exact 4-qubit Jordan-Wigner Hamiltonian construction and variational VQE-UCCSD."""
    if h_mo.shape != (2, 2) or eri_mo.shape != (2, 2, 2, 2):
        raise ValueError("4-qubit Jordan-Wigner engine requires exactly 2 spatial orbitals (4 spin-orbitals)")

    ann, cre = build_jw_fermionic_operators(4)
    eye16 = np.eye(16, dtype=np.complex128)

    # Verify Canonical Anticommutation Relations (CAR)
    car_err = 0.0
    for p in range(4):
        for q in range(4):
            delta = 1.0 if p == q else 0.0
            car_err = max(car_err, float(np.max(np.abs(ann[p] @ cre[q] + cre[q] @ ann[p] - delta * eye16))))
            car_err = max(car_err, float(np.max(np.abs(ann[p] @ ann[q] + ann[q] @ ann[p]))))
            car_err = max(car_err, float(np.max(np.abs(cre[p] @ cre[q] + cre[q] @ cre[p]))))

    # Build exact 16x16 second-quantized Hamiltonian:
    # H = E_nuc I + sum_{p,q} h_{pq} a^dag_p a_q + 0.5 sum_{p,q,r,s} (pq|rs)_chem a^dag_p a^dag_r a_s a_q
    H_jw = float(e_nuc) * eye16
    for p in range(4):
        for q in range(4):
            if (p & 1) == (q & 1):
                val1 = float(h_mo[p >> 1, q >> 1])
                if abs(val1) > 1.0e-16:
                    H_jw = H_jw + val1 * (cre[p] @ ann[q])
    for p in range(4):
        for q in range(4):
            if (p & 1) != (q & 1):
                continue
            for r in range(4):
                for s in range(4):
                    if (r & 1) != (s & 1):
                        continue
                    val2 = float(eri_mo[p >> 1, q >> 1, r >> 1, s >> 1])
                    if abs(val2) > 1.0e-16:
                        H_jw = H_jw + 0.5 * val2 * (cre[p] @ cre[r] @ ann[s] @ ann[q])

    hermiticity_err = float(np.linalg.norm(H_jw - H_jw.conj().T))

    # Exact particle number N and spin projection S_z operators
    N_op = sum(cre[p] @ ann[p] for p in range(4))
    Sz_op = 0.5 * sum((1.0 if (p & 1) == 0 else -1.0) * (cre[p] @ ann[p]) for p in range(4))
    comm_H_N = float(np.linalg.norm(H_jw @ N_op - N_op @ H_jw))
    comm_H_Sz = float(np.linalg.norm(H_jw @ Sz_op - Sz_op @ H_jw))

    # Exact Pauli string decomposition of H_jw
    pauli_raw = _decompose_4qubit_pauli(H_jw, tol=1.0e-12)
    pauli_recon = np.zeros((16, 16), dtype=np.complex128)
    pauli_terms_real: dict[str, float] = {}
    max_imag_pauli = 0.0
    for p_str, coeff in sorted(pauli_raw.items()):
        max_imag_pauli = max(max_imag_pauli, abs(coeff.imag))
        pauli_terms_real[p_str] = float(coeff.real)
        pauli_recon += coeff * _kron_all([_PAULI_MAP[ch] for ch in p_str])
    pauli_recon_err = float(np.linalg.norm(H_jw - pauli_recon))

    # Exact N=2, S_z=0 sector diagonalization (bitstring |q0 q1 q2 q3>: index = 8*q0 + 4*q1 + 2*q2 + q3)
    # Note: q0=(0,alpha), q1=(0,beta), q2=(1,alpha), q3=(1,beta)
    # So |1100> has q0=1, q1=1, q2=0, q3=0 -> basis index 12!
    # And |0011> has q0=0, q1=0, q2=1, q3=1 -> basis index 3!
    sector_indices = [
        b
        for b in range(16)
        if b.bit_count() == 2 and (((b >> 3) & 1) + ((b >> 1) & 1)) == 1
    ]
    H_sector = H_jw[np.ix_(sector_indices, sector_indices)]
    sector_evals, sector_evecs = np.linalg.eigh(H_sector)
    e_fci_jw = float(sector_evals[0])

    psi_hf = np.zeros(16, dtype=np.complex128)
    psi_hf[12] = 1.0  # |1100>
    e_hf_jw = float(np.real(psi_hf.conj() @ H_jw @ psi_hf))

    # Exact UCCSD anti-Hermitian cluster generators:
    # Double excitation generator: A_d = a^dag_2 a^dag_3 a_1 a_0 - a^dag_0 a^dag_1 a_3 a_2
    A_d = cre[2] @ cre[3] @ ann[1] @ ann[0] - cre[0] @ cre[1] @ ann[3] @ ann[2]
    # Spin-adapted single excitation generator: A_s = (a^dag_2 a_0 + a^dag_3 a_1) - h.c.
    A_s = (cre[2] @ ann[0] + cre[3] @ ann[1]) - (cre[0] @ ann[2] + cre[1] @ ann[3])

    # Verify exact 8-term Pauli decomposition of A_d:
    expected_ad_paulis = {
        "XYXX": +0.125j,
        "YXXX": +0.125j,
        "YYYX": +0.125j,
        "YYXY": +0.125j,
        "XXYX": -0.125j,
        "XXXY": -0.125j,
        "YXYY": -0.125j,
        "XYYY": -0.125j,
    }
    A_d_from_paulis = np.zeros((16, 16), dtype=np.complex128)
    for p_str, cval in expected_ad_paulis.items():
        A_d_from_paulis += cval * _kron_all([_PAULI_MAP[ch] for ch in p_str])
    uccd_pauli_generator_err = float(np.linalg.norm(A_d - A_d_from_paulis))

    # Pre-diagonalize -i A_d for ultra-fast exact 1-parameter U_d(theta) = exp(theta * A_d)
    w_d, v_d = np.linalg.eigh(-1.0j * A_d)
    vh_d = v_d.conj().T

    def eval_1p_state(theta: float) -> tuple[np.ndarray, np.ndarray]:
        U = (v_d * np.exp(1.0j * theta * w_d)[None, :]) @ vh_d
        return U @ psi_hf, U

    def eval_1p_energy(theta: float) -> float:
        psi, _ = eval_1p_state(theta)
        return float(np.real(psi.conj() @ H_jw @ psi))

    # Variational VQE optimization for 1-parameter UCCD starting from HF (theta=0.0)
    # Using exact parameter-shift gradient g(theta) = E(theta + pi/4) - E(theta - pi/4)
    # and exact second derivative h(theta) = 2 * (E(theta + pi/2) - E(theta))!
    # Check: for E(t) = c0 + c1 cos(2t) + c2 sin(2t):
    #   E'(t) = -2 c1 sin(2t) + 2 c2 cos(2t) = E(t + pi/4) - E(t - pi/4)
    #   E''(t) = -4 c1 cos(2t) - 4 c2 sin(2t) = 2 * (E(t + pi/2) - E(t))!
    theta_1p = 0.0
    vqe_1p_history: list[dict[str, float]] = []
    for it in range(vqe_max_iter):
        e_cur = eval_1p_energy(theta_1p)
        g_shift = eval_1p_energy(theta_1p + 0.25 * math.pi) - eval_1p_energy(theta_1p - 0.25 * math.pi)
        h_shift = 2.0 * (eval_1p_energy(theta_1p + 0.5 * math.pi) - e_cur)
        vqe_1p_history.append(
            {"iter": int(it), "theta": float(theta_1p), "energy_ha": e_cur, "grad_param_shift": float(g_shift)}
        )
        if abs(g_shift) < 1.0e-13 and h_shift > 0.0:
            break
        if h_shift > 1.0e-10:
            step = -g_shift / h_shift
            # Keep Newton step within trust region [-pi/4, pi/4]
            step = max(-0.25 * math.pi, min(0.25 * math.pi, step))
        else:
            step = -0.25 * math.copysign(1.0, g_shift) if abs(g_shift) > 1e-14 else 0.25 * math.pi
        # Backtracking to guarantee monotonic variational decrease
        alpha = 1.0
        while alpha > 1.0e-8:
            e_try = eval_1p_energy(theta_1p + alpha * step)
            if e_try <= e_cur + 1.0e-15:
                theta_1p += alpha * step
                break
            alpha *= 0.5
        else:
            break

    # Cross-check parameter-shift gradient against exact Frechet derivative at optimum
    psi_1p, U_1p = eval_1p_state(theta_1p)
    e_vqe_1p = float(np.real(psi_1p.conj() @ H_jw @ psi_1p))
    unitarity_1p_err = float(np.linalg.norm(U_1p.conj().T @ U_1p - eye16))
    g_shift_final = eval_1p_energy(theta_1p + 0.25 * math.pi) - eval_1p_energy(theta_1p - 0.25 * math.pi)
    _, dU_1p_list = _skew_hermitian_exp_and_frechet(theta_1p * A_d, [A_d])
    dpsi_1p = dU_1p_list[0] @ psi_hf
    g_frechet_1p = float(2.0 * np.real(dpsi_1p.conj() @ H_jw @ psi_1p))
    param_shift_vs_exact_grad_err = abs(g_shift_final - g_frechet_1p)

    # Also verify exact closed-form 2-level optimum cross-check
    H00 = float(np.real(H_jw[12, 12]))
    H11 = float(np.real(H_jw[3, 3]))
    H01 = float(np.real(H_jw[12, 3]))
    theta_1p_exact = 0.5 * math.atan2(-2.0 * H01, H11 - H00)
    e_1p_exact = eval_1p_energy(theta_1p_exact)

    # Decide whether to also run full 2-parameter spin-adapted UCCSD: U(th_s, th_d) = exp(th_s A_s + th_d A_d)
    ansatz_clean = ansatz.strip().lower()
    if ansatz_clean not in ("uccsd_1param", "uccsd_full", "auto"):
        raise ValueError(f"Unknown VQE ansatz {ansatz!r}; supported: ['uccsd_1param', 'uccsd_full', 'auto']")

    # In 'auto' mode, if 1-param already matches FCI (< 1e-11), use 1-param; else run full 2-param UCCSD
    run_full_2p = (ansatz_clean == "uccsd_full") or (
        ansatz_clean == "auto" and abs(e_vqe_1p - e_fci_jw) > 1.0e-11
    )

    if run_full_2p:
        th = np.array([0.0, theta_1p], dtype=np.float64)
        vqe_2p_history: list[dict[str, float]] = []

        def eval_2p_and_grad(vec: np.ndarray) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
            A_mat = float(vec[0]) * A_s + float(vec[1]) * A_d
            U_mat, dU_list = _skew_hermitian_exp_and_frechet(A_mat, [A_s, A_d])
            psi_v = U_mat @ psi_hf
            H_psi = H_jw @ psi_v
            energy = float(np.real(psi_v.conj() @ H_psi))
            grad = np.array(
                [
                    float(2.0 * np.real((dU_list[0] @ psi_hf).conj() @ H_psi)),
                    float(2.0 * np.real((dU_list[1] @ psi_hf).conj() @ H_psi)),
                ],
                dtype=np.float64,
            )
            return energy, grad, psi_v, U_mat

        # Exact-gradient damped Newton (with finite-diff Hessian of exact analytical gradient -> O(h^2) ~ 1e-12!)
        eps_h = 1.0e-6
        for it in range(vqe_max_iter):
            e_cur, g_cur, _, _ = eval_2p_and_grad(th)
            g_norm = float(np.linalg.norm(g_cur))
            vqe_2p_history.append(
                {
                    "iter": int(it),
                    "theta_s": float(th[0]),
                    "theta_d": float(th[1]),
                    "energy_ha": e_cur,
                    "grad_norm": g_norm,
                }
            )
            if g_norm < 1.0e-13:
                break
            Hess = np.zeros((2, 2), dtype=np.float64)
            for k in range(2):
                ek = np.zeros(2, dtype=np.float64)
                ek[k] = eps_h
                _, gp, _, _ = eval_2p_and_grad(th + ek)
                _, gm, _, _ = eval_2p_and_grad(th - ek)
                Hess[:, k] = (gp - gm) / (2.0 * eps_h)
            Hess = 0.5 * (Hess + Hess.T)
            hevals, hevecs = np.linalg.eigh(Hess)
            # Ensure positive-definite Levenberg-Marquardt damping
            shift = max(0.0, 1.0e-6 - float(np.min(hevals)))
            step = -np.linalg.solve(Hess + shift * np.eye(2), g_cur)
            if float(np.dot(step, g_cur)) >= 0.0:
                step = -g_cur
            alpha = 1.0
            while alpha > 1.0e-10:
                e_try, _, _, _ = eval_2p_and_grad(th + alpha * step)
                if e_try <= e_cur + 1.0e-15:
                    th = th + alpha * step
                    break
                alpha *= 0.5
            else:
                break

        e_vqe_opt, g_opt, psi_opt, U_opt = eval_2p_and_grad(th)
        unitarity_err = float(np.linalg.norm(U_opt.conj().T @ U_opt - eye16))
        grad_norm_final = float(np.linalg.norm(g_opt))
        opt_params = {"theta_s": float(th[0]), "theta_d": float(th[1])}
        vqe_history = vqe_2p_history
        ansatz_used = "uccsd_full"
    else:
        e_vqe_opt = e_vqe_1p
        psi_opt = psi_1p
        U_opt = U_1p
        unitarity_err = unitarity_1p_err
        grad_norm_final = abs(g_shift_final)
        opt_params = {"theta": float(theta_1p)}
        vqe_history = vqe_1p_history
        ansatz_used = "uccsd_1param"

    # Compute exact spin-orbital entanglement entropy (reduced density matrix of spatial orbital 0 = qubits 0,1)
    psi_mat = psi_opt.reshape((4, 4))
    rho_orb0 = psi_mat @ psi_mat.conj().T
    rho_evals = np.clip(np.linalg.eigvalsh(0.5 * (rho_orb0 + rho_orb0.conj().T)), 0.0, 1.0)
    entanglement_entropy_bits = float(
        -sum(ev * math.log2(ev) for ev in rho_evals if ev > 1.0e-15)
    )

    # Verify particle number & S_z conservation on final VQE state
    n_exp_vqe = float(np.real(psi_opt.conj() @ N_op @ psi_opt))
    sz_exp_vqe = float(np.real(psi_opt.conj() @ Sz_op @ psi_opt))
    norm_vqe_err = abs(float(np.linalg.norm(psi_opt)) - 1.0)

    vqe_amplitudes = {
        format(idx, "04b"): float(np.real(psi_opt[idx]))
        for idx in range(16)
        if abs(psi_opt[idx]) > 1.0e-10
    }

    return {
        "ansatz_used": ansatz_used,
        "car_max_err": car_err,
        "hermiticity_err": hermiticity_err,
        "comm_H_N_err": comm_H_N,
        "comm_H_Sz_err": comm_H_Sz,
        "pauli_term_count": len(pauli_terms_real),
        "pauli_terms": pauli_terms_real,
        "pauli_max_imag": max_imag_pauli,
        "pauli_recon_err": pauli_recon_err,
        "uccd_pauli_generator_err": uccd_pauli_generator_err,
        "e_hf_jw_ha": e_hf_jw,
        "e_fci_jw_ha": e_fci_jw,
        "sector_eigenvalues_ha": [float(x) for x in sector_evals],
        "e_vqe_1param_ha": e_vqe_1p,
        "theta_1param_opt": float(theta_1p),
        "theta_1param_exact_2level": float(theta_1p_exact),
        "e_1param_vs_exact_2level_err_ha": abs(e_vqe_1p - e_1p_exact),
        "param_shift_vs_exact_grad_err": param_shift_vs_exact_grad_err,
        "e_vqe_ha": float(e_vqe_opt),
        "vqe_vs_fci_err_ha": abs(float(e_vqe_opt) - e_fci_jw),
        "optimal_parameters": opt_params,
        "final_gradient_norm": float(grad_norm_final),
        "unitarity_err": unitarity_err,
        "state_norm_err": norm_vqe_err,
        "vqe_particle_number": n_exp_vqe,
        "vqe_sz": sz_exp_vqe,
        "orbital_entanglement_entropy_bits": entanglement_entropy_bits,
        "vqe_state_amplitudes": vqe_amplitudes,
        "vqe_iterations": len(vqe_history),
        "vqe_history": vqe_history,
    }


def solve_run_jw_vqe_uccsd(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 3: Exact 4-qubit Jordan-Wigner Hamiltonian & VQE-UCCSD variational solver."""
    t0 = time.perf_counter()
    mol = _resolve_molecule_spec(params)
    if len(mol["basis"]) != 2 or mol["n_electrons"] != 2:
        raise ValueError(
            "4-qubit Jordan-Wigner VQE-UCCSD requires a 2-spatial-orbital, 2-electron system "
            f"(e.g., H2 or HeH+); got n_basis={len(mol['basis'])}, n_electrons={mol['n_electrons']}"
        )

    ansatz = str(params.get("ansatz", "auto")).strip().lower()
    vqe_max_iter = _as_int(params.get("vqe_max_iter", 80), "vqe_max_iter", min_val=5, max_val=MAX_VQE_ITER)

    ints = compute_sto3g_integrals(mol["basis"], mol["atoms"])
    rhf = _run_rhf_core(mol, ints, use_diis=True, check_variational=False)
    h_mo, eri_mo = transform_ao_to_mo(ints["H_core"], ints["ERI"], rhf["C"])
    fci_sc = compute_exact_fci_slater_condon(h_mo, eri_mo, float(rhf["e_nuc"]), 1, 1)

    vqe = _run_jw_vqe_core(h_mo, eri_mo, float(rhf["e_nuc"]), ansatz=ansatz, vqe_max_iter=vqe_max_iter)

    hf_jw_vs_rhf_err = abs(float(vqe["e_hf_jw_ha"]) - float(rhf["e_tot"]))
    fci_jw_vs_sc_err = abs(float(vqe["e_fci_jw_ha"]) - float(fci_sc["e_fci_ha"]))

    include_curve = _as_bool(params.get("include_dissociation_curve", False), "include_dissociation_curve")
    scan_raw = params.get("scan_bond_lengths", None)
    curve_data: dict[str, Any] | None = None
    if include_curve or scan_raw is not None:
        if len(mol["atoms"]) != 2:
            raise ValueError("Dissociation curve scan requires a 2-atom diatomic molecule")
        r_grid = (
            _default_h2_dissociation_grid()
            if scan_raw is None
            else [
                _as_float(r, f"scan_bond_lengths[{idx}]", min_val=MIN_INTERATOMIC_DIST_BOHR, max_val=MAX_INTERATOMIC_DIST_BOHR)
                for idx, r in enumerate(scan_raw)
            ]
        )
        if len(r_grid) == 0 or len(r_grid) > MAX_SCAN_POINTS:
            raise ValueError(f"scan_bond_lengths must have 1..{MAX_SCAN_POINTS} points")
        sym_a, sym_b = mol["atoms"][0]["symbol"], mol["atoms"][1]["symbol"]
        z_over = params.get("zeta_overrides", None)
        pts: list[dict[str, Any]] = []
        for R_val in r_grid:
            p_sub: dict[str, Any] = {
                "atoms": [
                    {"symbol": sym_a, "coords": [0.0, 0.0, 0.0]},
                    {"symbol": sym_b, "coords": [0.0, 0.0, R_val]},
                ],
                "charge": int(mol["charge"]),
            }
            if z_over is not None:
                p_sub["zeta_overrides"] = z_over
            mol_r = _resolve_molecule_spec(p_sub)
            ints_r = compute_sto3g_integrals(mol_r["basis"], mol_r["atoms"])
            rhf_r = _run_rhf_core(mol_r, ints_r, use_diis=True, check_variational=False)
            h_mo_r, eri_mo_r = transform_ao_to_mo(ints_r["H_core"], ints_r["ERI"], rhf_r["C"])
            vqe_r = _run_jw_vqe_core(
                h_mo_r, eri_mo_r, float(rhf_r["e_nuc"]), ansatz=ansatz, vqe_max_iter=vqe_max_iter
            )
            pts.append(
                {
                    "R_bohr": float(R_val),
                    "e_rhf_ha": float(rhf_r["e_tot"]),
                    "e_fci_ha": float(vqe_r["e_fci_jw_ha"]),
                    "e_vqe_ha": float(vqe_r["e_vqe_ha"]),
                    "vqe_vs_fci_err_ha": float(vqe_r["vqe_vs_fci_err_ha"]),
                    "theta_1param_opt": float(vqe_r["theta_1param_opt"]),
                    "entanglement_entropy_bits": float(vqe_r["orbital_entanglement_entropy_bits"]),
                }
            )
        curve_data = {
            "n_points": len(pts),
            "points": pts,
            "max_vqe_vs_fci_err_ha": float(max(p["vqe_vs_fci_err_ha"] for p in pts)),
        }

    # Note: for asymmetric systems forced to 'uccsd_1param', singles are omitted so exact FCI match
    # is checked strictly when ansatz_used == 'uccsd_full' OR when singles vanish (homonuclear H2).
    is_exact_ansatz = (vqe["ansatz_used"] == "uccsd_full") or (
        mol["atoms"][0]["symbol"] == mol["atoms"][1]["symbol"] and params.get("zeta_overrides") is None
    )
    checks = {
        "jw_car_exact": bool(vqe["car_max_err"] < 1.0e-14),
        "hamiltonian_hermitian": bool(vqe["hermiticity_err"] < 1.0e-13),
        "symmetry_N_and_Sz_conserved": bool(vqe["comm_H_N_err"] < 1.0e-13 and vqe["comm_H_Sz_err"] < 1.0e-13),
        "pauli_decomposition_exact": bool(vqe["pauli_recon_err"] < 1.0e-13 and vqe["pauli_max_imag"] < 1.0e-13),
        "uccd_8term_pauli_generator_exact": bool(vqe["uccd_pauli_generator_err"] < 1.0e-14),
        "hf_jw_matches_rhf_exact": bool(hf_jw_vs_rhf_err < 1.0e-12),
        "fci_jw_matches_slater_condon_exact": bool(fci_jw_vs_sc_err < 1.0e-13),
        "param_shift_matches_frechet_grad": bool(vqe["param_shift_vs_exact_grad_err"] < 1.0e-13),
        "ansatz_unitary_exact": bool(vqe["unitarity_err"] < 1.0e-13 and vqe["state_norm_err"] < 1.0e-13),
        "vqe_stationarity_converged": bool(vqe["final_gradient_norm"] < 1.0e-10),
        "vqe_variational_bound": bool(vqe["e_vqe_ha"] >= vqe["e_fci_jw_ha"] - 1.0e-12 and vqe["e_vqe_ha"] <= vqe["e_hf_jw_ha"] + 1.0e-12),
        "vqe_matches_fci_sub_1e10": bool((not is_exact_ansatz) or (vqe["vqe_vs_fci_err_ha"] < 1.0e-10)),
    }

    out: dict[str, Any] = {
        "ok": True,
        "verified": bool(all(checks.values())),
        "mode": "run_jw_vqe_uccsd",
        "action": "run_jw_vqe_uccsd",
        "oracle": ORACLE_NAME,
        "tool_number": TOOL_NUMBER,
        "wave": WAVE_TAG,
        "schema_version": SCHEMA_VERSION,
        "molecule": mol["molecule"],
        "n_qubits": 4,
        "hilbert_dim": 16,
        "hf_reference_bitstring": "1100",
        "e_rhf_ha": float(rhf["e_tot"]),
        "hf_jw_vs_rhf_err_ha": float(hf_jw_vs_rhf_err),
        "fci_jw_vs_slater_condon_err_ha": float(fci_jw_vs_sc_err),
        **vqe,
        "checks": checks,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }
    if curve_data is not None:
        out["dissociation_curve"] = curve_data
    return _finalize_result(out)


# ===========================================================================
# CORE 5: Huckel / Tight-Binding pi-Conjugated Molecular Orbital Analyzer
# ===========================================================================
def _build_huckel_topology(params: Mapping[str, Any]) -> dict[str, Any]:
    """Resolve named pi-conjugated system or custom adjacency into (H_adj, n_pi, topology, analytical)."""
    sys_name = str(params.get("system", "benzene")).strip().lower().replace("-", "_")
    alpha = _as_float(params.get("alpha", 0.0), "alpha", min_val=-100.0, max_val=100.0)
    beta = _as_float(params.get("beta", -1.0), "beta", min_val=-100.0, max_val=-1.0e-9)

    analytical_evals: list[float] | None = None
    is_cyclic = False
    is_alternant = False
    n_double_bonds_ref = 0

    if sys_name == "benzene":
        n = 6
        edges = [(i, (i + 1) % n) for i in range(n)]
        default_ne = 6
        is_cyclic = True
        is_alternant = True
        n_double_bonds_ref = 3
        analytical_evals = sorted(alpha + 2.0 * beta * math.cos(2.0 * math.pi * k / n) for k in range(n))
        canon_name = "benzene"
    elif sys_name in ("butadiene", "1_3_butadiene"):
        n = 4
        edges = [(i, i + 1) for i in range(n - 1)]
        default_ne = 4
        is_alternant = True
        n_double_bonds_ref = 2
        analytical_evals = sorted(alpha + 2.0 * beta * math.cos(math.pi * k / (n + 1)) for k in range(1, n + 1))
        canon_name = "butadiene"
    elif sys_name in ("hexatriene", "1_3_5_hexatriene"):
        n = 6
        edges = [(i, i + 1) for i in range(n - 1)]
        default_ne = 6
        is_alternant = True
        n_double_bonds_ref = 3
        analytical_evals = sorted(alpha + 2.0 * beta * math.cos(math.pi * k / (n + 1)) for k in range(1, n + 1))
        canon_name = "hexatriene"
    elif sys_name in ("allyl", "allyl_radical", "allyl_cation", "allyl_anion"):
        n = 3
        edges = [(0, 1), (1, 2)]
        default_ne = 2 if sys_name == "allyl_cation" else (4 if sys_name == "allyl_anion" else 3)
        is_alternant = True
        n_double_bonds_ref = 1
        analytical_evals = sorted([alpha + math.sqrt(2.0) * beta, alpha, alpha - math.sqrt(2.0) * beta])
        canon_name = sys_name if sys_name != "allyl_radical" else "allyl"
    elif sys_name in ("ethylene", "ethene"):
        n = 2
        edges = [(0, 1)]
        default_ne = 2
        is_alternant = True
        n_double_bonds_ref = 1
        analytical_evals = sorted([alpha + beta, alpha - beta])
        canon_name = "ethylene"
    elif sys_name == "cyclobutadiene":
        n = 4
        edges = [(i, (i + 1) % n) for i in range(n)]
        default_ne = 4
        is_cyclic = True
        is_alternant = True
        n_double_bonds_ref = 2
        analytical_evals = sorted(alpha + 2.0 * beta * math.cos(2.0 * math.pi * k / n) for k in range(n))
        canon_name = "cyclobutadiene"
    elif sys_name in ("cyclopentadienyl_anion", "cp_anion"):
        n = 5
        edges = [(i, (i + 1) % n) for i in range(n)]
        default_ne = 6
        is_cyclic = True
        is_alternant = False
        n_double_bonds_ref = 2
        analytical_evals = sorted(alpha + 2.0 * beta * math.cos(2.0 * math.pi * k / n) for k in range(n))
        canon_name = "cyclopentadienyl_anion"
    elif sys_name == "naphthalene":
        n = 10
        # Standard bicyclic naphthalene numbering: ring1 (0-1-2-3-4-9-0), ring2 (4-5-6-7-8-9-4)
        edges = [
            (0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7), (7, 8), (8, 9), (9, 0), (4, 9)
        ]
        default_ne = 10
        is_cyclic = True
        is_alternant = True
        n_double_bonds_ref = 5
        canon_name = "naphthalene"
    elif sys_name in ("linear_polyene", "polyene"):
        n = _as_int(params.get("n_atoms", 8), "n_atoms", min_val=2, max_val=MAX_HUCKEL_ATOMS)
        edges = [(i, i + 1) for i in range(n - 1)]
        default_ne = n
        is_alternant = True
        n_double_bonds_ref = n // 2
        analytical_evals = sorted(alpha + 2.0 * beta * math.cos(math.pi * k / (n + 1)) for k in range(1, n + 1))
        canon_name = f"linear_polyene_{n}"
    elif sys_name in ("annulene", "cyclic_polyene"):
        n = _as_int(params.get("n_atoms", 6), "n_atoms", min_val=3, max_val=MAX_HUCKEL_ATOMS)
        edges = [(i, (i + 1) % n) for i in range(n)]
        default_ne = n
        is_cyclic = True
        is_alternant = (n % 2 == 0)
        n_double_bonds_ref = n // 2
        analytical_evals = sorted(alpha + 2.0 * beta * math.cos(2.0 * math.pi * k / n) for k in range(n))
        canon_name = f"annulene_{n}"
    elif sys_name == "custom":
        adj_raw = params.get("adjacency", None)
        edges_raw = params.get("edges", None)
        if adj_raw is not None:
            if not isinstance(adj_raw, (list, tuple)) or len(adj_raw) < 2 or len(adj_raw) > MAX_HUCKEL_ATOMS:
                raise ValueError(f"adjacency must be an NxN list with 2 <= N <= {MAX_HUCKEL_ATOMS}")
            n = len(adj_raw)
            edges = []
            for i in range(n):
                row = adj_raw[i]
                if not isinstance(row, (list, tuple)) or len(row) != n:
                    raise ValueError("adjacency matrix must be square")
                for j in range(i + 1, n):
                    vij = _as_float(row[j], f"adjacency[{i}][{j}]", min_val=-10.0, max_val=10.0)
                    vji = _as_float(adj_raw[j][i], f"adjacency[{j}][{i}]", min_val=-10.0, max_val=10.0)
                    if abs(vij - vji) > 1.0e-12:
                        raise ValueError("adjacency matrix must be symmetric")
                    if abs(vij) > 0.0:
                        edges.append((i, j))
        elif edges_raw is not None:
            n = _as_int(params.get("n_atoms", 0), "n_atoms", min_val=2, max_val=MAX_HUCKEL_ATOMS)
            if not isinstance(edges_raw, (list, tuple)):
                raise ValueError("edges must be a list of [u, v] pairs")
            edge_set: set[tuple[int, int]] = set()
            for idx, pair in enumerate(edges_raw):
                if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                    raise ValueError(f"edges[{idx}] must be a 2-element [u, v] pair")
                u = _as_int(pair[0], f"edges[{idx}][0]", min_val=0, max_val=n - 1)
                v = _as_int(pair[1], f"edges[{idx}][1]", min_val=0, max_val=n - 1)
                if u == v:
                    raise ValueError("Self-loops are not allowed in Huckel edges")
                edge_set.add((min(u, v), max(u, v)))
            edges = sorted(edge_set)
        else:
            raise ValueError("Custom Huckel system requires 'adjacency' or 'edges' + 'n_atoms'")
        default_ne = n
        n_double_bonds_ref = n // 2
        canon_name = "custom"
    else:
        raise ValueError(
            f"Unknown Huckel system {sys_name!r}; supported: ['benzene', 'butadiene', 'hexatriene', "
            "'allyl', 'allyl_cation', 'allyl_anion', 'ethylene', 'cyclobutadiene', "
            "'cyclopentadienyl_anion', 'naphthalene', 'linear_polyene', 'annulene', 'custom', 'suite']"
        )

    n_pi = _as_int(
        params.get("n_pi_electrons", default_ne),
        "n_pi_electrons",
        min_val=1,
        max_val=2 * n,
    )

    # Build Huckel Hamiltonian matrix H (with optional heteroatom Coulomb h_r & bond k_rs corrections)
    atom_h_raw = params.get("atom_h", None)
    bond_k_raw = params.get("bond_k", None)
    has_heteroatoms = False

    H = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        h_r = 0.0
        if atom_h_raw is not None:
            if not isinstance(atom_h_raw, (list, tuple)) or len(atom_h_raw) != n:
                raise ValueError(f"atom_h must be a list of length {n}")
            h_r = _as_float(atom_h_raw[i], f"atom_h[{i}]", min_val=-10.0, max_val=10.0)
            if abs(h_r) > 0.0:
                has_heteroatoms = True
        H[i, i] = alpha + h_r * beta

    adj_raw = params.get("adjacency", None)
    for u, v in edges:
        k_uv = 1.0
        if sys_name == "custom" and adj_raw is not None:
            k_uv = float(adj_raw[u][v])
        if bond_k_raw is not None:
            if not isinstance(bond_k_raw, Mapping):
                raise ValueError("bond_k must be a mapping like {'0-1': 0.8}")
            key1, key2 = f"{u}-{v}", f"{v}-{u}"
            if key1 in bond_k_raw:
                k_uv = _as_float(bond_k_raw[key1], f"bond_k[{key1}]", min_val=-10.0, max_val=10.0)
                has_heteroatoms = True
            elif key2 in bond_k_raw:
                k_uv = _as_float(bond_k_raw[key2], f"bond_k[{key2}]", min_val=-10.0, max_val=10.0)
                has_heteroatoms = True
        H[u, v] = H[v, u] = k_uv * beta

    if has_heteroatoms:
        analytical_evals = None
        is_alternant = False

    return {
        "system": canon_name,
        "n_atoms": n,
        "n_pi_electrons": n_pi,
        "alpha": alpha,
        "beta": beta,
        "edges": edges,
        "H": H,
        "is_cyclic": is_cyclic,
        "is_alternant": is_alternant,
        "n_double_bonds_ref": n_double_bonds_ref,
        "analytical_evals": analytical_evals,
    }


def _analyze_single_huckel(spec: Mapping[str, Any]) -> dict[str, Any]:
    """Solve single Huckel pi-system and verify exact quantum-chemical identities."""
    H: np.ndarray = spec["H"]
    n = int(spec["n_atoms"])
    n_pi = int(spec["n_pi_electrons"])
    alpha = float(spec["alpha"])
    beta = float(spec["beta"])
    edges: list[tuple[int, int]] = spec["edges"]

    evals, evecs = np.linalg.eigh(H)  # ascending energy order (most bonding first since beta < 0)

    # Aufbau occupation respecting exact degeneracies (Hund-equal fractional averaging for degenerate frontier shell
    # guarantees exact symmetry of electron density q_r and bond orders p_rs, e.g. cyclobutadiene & allyl!)
    occ = np.zeros(n, dtype=np.float64)
    rem = float(n_pi)
    idx = 0
    while idx < n and rem > 1.0e-12:
        # Group degenerate orbitals within 1e-10
        j = idx + 1
        while j < n and abs(evals[j] - evals[idx]) < 1.0e-10:
            j += 1
        deg = j - idx
        cap = 2.0 * deg
        if rem >= cap - 1.0e-12:
            occ[idx:j] = 2.0
            rem -= cap
        else:
            occ[idx:j] = rem / float(deg)
            rem = 0.0
        idx = j

    # Identify HOMO, SOMO (if open-shell), LUMO
    occ_indices = [k for k in range(n) if occ[k] > 1.0e-12]
    virt_indices = [k for k in range(n) if occ[k] < 2.0 - 1.0e-12]
    homo_idx = max(occ_indices)
    is_closed_shell = all((abs(x) < 1e-12 or abs(x - 2.0) < 1e-12) for x in occ)
    lumo_idx = min([k for k in range(n) if occ[k] < 1.0e-12], default=None)

    homo_e = float(evals[homo_idx])
    lumo_e = float(evals[lumo_idx]) if lumo_idx is not None else None
    if not is_closed_shell:
        # Open-shell / degenerate partially-filled frontier (e.g. cyclobutadiene or allyl radical)
        # Report both exact frontier SOMO energy and SOMO->next-unoccupied gap
        homo_lumo_gap = (float(lumo_e - homo_e)) if lumo_e is not None else 0.0
        closed_shell_gap = 0.0 if any(abs(evals[k] - homo_e) < 1e-10 and k != homo_idx for k in range(n)) else homo_lumo_gap
    else:
        homo_lumo_gap = (float(lumo_e - homo_e)) if lumo_e is not None else 0.0
        closed_shell_gap = homo_lumo_gap

    # Total pi energy & exact reference localized energy (n_double_bonds_ref isolated ethylenes + remaining non-bonding p)
    e_pi = float(np.sum(occ * evals))
    n_db_ref = min(int(spec["n_double_bonds_ref"]), n_pi // 2)
    e_loc = float(n_pi) * alpha + 2.0 * float(n_db_ref) * beta
    delocalization_energy = e_pi - e_loc
    delocalization_in_beta = delocalization_energy / beta  # positive means stabilized (since beta < 0)

    # Exact pi-electron density matrix P_rs = sum_k n_k c_{rk} c_{sk}
    P_pi = (evecs * occ[None, :]) @ evecs.T
    pi_densities = [float(P_pi[r, r]) for r in range(n)]
    net_pi_charges = [1.0 - q for q in pi_densities]
    bond_orders = {f"{u}-{v}": float(P_pi[u, v]) for (u, v) in edges}

    # Exact Coulson bond-order energy identity: E_pi = sum_r q_r H_rr + 2 sum_{u<v} p_uv H_uv
    e_pi_coulson = sum(pi_densities[r] * float(H[r, r]) for r in range(n)) + 2.0 * sum(
        float(P_pi[u, v]) * float(H[u, v]) for (u, v) in edges
    )
    coulson_identity_err = abs(e_pi - e_pi_coulson)
    trace_sum_err = abs(float(np.sum(evals)) - float(np.trace(H)))
    elec_cons_err = abs(sum(pi_densities) - float(n_pi))

    # Coulson-Rushbrooke pairing theorem check for alternant hydrocarbons:
    # eigenvalues satisfy (E_k - alpha) + (E_{n-1-k} - alpha) = 0, and if neutral (n_pi == n), q_r == 1.0!
    pairing_eval_err = 0.0
    alternant_uniform_charge_err = 0.0
    if spec["is_alternant"]:
        pairing_eval_err = float(
            max(abs((evals[k] - alpha) + (evals[n - 1 - k] - alpha)) for k in range(n))
        )
        if n_pi == n:
            alternant_uniform_charge_err = float(max(abs(q - 1.0) for q in pi_densities))

    analytical_err: float | None = None
    if spec["analytical_evals"] is not None:
        ref = np.asarray(spec["analytical_evals"], dtype=np.float64)
        analytical_err = float(np.max(np.abs(evals - ref)))

    # Huckel 4n+2 aromaticity classification for monocyclic conjugated rings
    if spec["is_cyclic"] and spec["system"] != "naphthalene":
        if is_closed_shell and (n_pi - 2) >= 0 and (n_pi - 2) % 4 == 0 and delocalization_in_beta > 1.0e-6:
            aromaticity = f"aromatic_4n+2 (n={(n_pi - 2) // 4})"
        elif n_pi % 4 == 0:
            aromaticity = f"antiaromatic_4n (n={n_pi // 4})"
        else:
            aromaticity = "non_aromatic_cyclic"
    elif spec["system"] == "naphthalene":
        aromaticity = "aromatic_4n+2 (n=2, bicyclic)"
    else:
        aromaticity = "acyclic_conjugated"

    # Frontier orbital density (HOMO & LUMO)
    homo_sq = [float(x * x) for x in evecs[:, homo_idx]]
    lumo_sq = [float(x * x) for x in evecs[:, lumo_idx]] if lumo_idx is not None else None

    checks = {
        "trace_sum_rule_exact": bool(trace_sum_err < 1.0e-12),
        "electron_conservation_exact": bool(elec_cons_err < 1.0e-12),
        "coulson_bond_order_energy_identity_exact": bool(coulson_identity_err < 1.0e-12),
        "analytical_spectrum_exact": bool(analytical_err is None or analytical_err < 1.0e-12),
        "alternant_pairing_exact": bool(
            (not spec["is_alternant"])
            or (pairing_eval_err < 1.0e-12 and (n_pi != n or alternant_uniform_charge_err < 1.0e-12))
        ),
    }

    return {
        "system": spec["system"],
        "n_atoms": n,
        "n_pi_electrons": n_pi,
        "alpha": alpha,
        "beta": beta,
        "is_closed_shell": bool(is_closed_shell),
        "aromaticity": aromaticity,
        "eigenvalues": [float(x) for x in evals],
        "eigenvalues_in_beta_units": [float((x - alpha) / beta) for x in evals],
        "occupations": [float(x) for x in occ],
        "homo_index": int(homo_idx),
        "lumo_index": int(lumo_idx) if lumo_idx is not None else None,
        "homo_energy": homo_e,
        "lumo_energy": lumo_e,
        "homo_lumo_gap": float(homo_lumo_gap),
        "closed_shell_gap": float(closed_shell_gap),
        "e_pi_total": float(e_pi),
        "e_pi_localized_ref": float(e_loc),
        "delocalization_energy": float(delocalization_energy),
        "delocalization_energy_in_beta": float(delocalization_in_beta),
        "pi_electron_densities": pi_densities,
        "net_pi_charges": net_pi_charges,
        "coulson_bond_orders": bond_orders,
        "homo_density": homo_sq,
        "lumo_density": lumo_sq,
        "trace_sum_err": float(trace_sum_err),
        "electron_conservation_err": float(elec_cons_err),
        "coulson_identity_err": float(coulson_identity_err),
        "pairing_eval_err": float(pairing_eval_err),
        "alternant_uniform_charge_err": float(alternant_uniform_charge_err),
        "analytical_spectrum_err": analytical_err,
        "checks": checks,
        "verified": bool(all(checks.values())),
    }


def solve_huckel_pi_system(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 4: Huckel / Tight-Binding pi-conjugated molecular orbital & delocalization analyzer."""
    t0 = time.perf_counter()
    sys_name = str(params.get("system", "benzene")).strip().lower().replace("-", "_")

    if sys_name == "suite":
        alpha = _as_float(params.get("alpha", 0.0), "alpha", min_val=-100.0, max_val=100.0)
        beta = _as_float(params.get("beta", -1.0), "beta", min_val=-100.0, max_val=-1.0e-9)
        suite_results: dict[str, Any] = {}
        for name in ("ethylene", "allyl", "butadiene", "hexatriene", "benzene"):
            spec = _build_huckel_topology({"system": name, "alpha": alpha, "beta": beta})
            suite_results[name] = _analyze_single_huckel(spec)
        gap_eth = suite_results["ethylene"]["homo_lumo_gap"]
        gap_but = suite_results["butadiene"]["homo_lumo_gap"]
        gap_hex = suite_results["hexatriene"]["homo_lumo_gap"]
        gap_narrowing_ok = bool(gap_eth > gap_but > gap_hex > 0.0)
        all_ok = bool(all(v["verified"] for v in suite_results.values()) and gap_narrowing_ok)
        return _finalize_result(
            {
                "ok": True,
                "verified": all_ok,
                "mode": "huckel_pi_system",
                "action": "huckel_pi_system",
                "oracle": ORACLE_NAME,
                "tool_number": TOOL_NUMBER,
                "wave": WAVE_TAG,
                "schema_version": SCHEMA_VERSION,
                "system": "suite",
                "systems": suite_results,
                "polyene_gap_narrowing_verified": gap_narrowing_ok,
                "polyene_gaps": {
                    "ethylene": gap_eth,
                    "butadiene": gap_but,
                    "hexatriene": gap_hex,
                },
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            }
        )

    spec = _build_huckel_topology(params)
    res = _analyze_single_huckel(spec)
    return _finalize_result(
        {
            "ok": True,
            "mode": "huckel_pi_system",
            "action": "huckel_pi_system",
            "oracle": ORACLE_NAME,
            "tool_number": TOOL_NUMBER,
            "wave": WAVE_TAG,
            "schema_version": SCHEMA_VERSION,
            **res,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }
    )


# ===========================================================================
# CORE 6: End-to-End Deterministic Certification & SHA-256 Receipt Sealing
# ===========================================================================
def _verify_boys_f0_quadrature() -> dict[str, Any]:
    """Cross-check exact Boys F_0(t) against 64-point Gauss-Legendre quadrature & dF_0/dt=-F_1."""
    # 64-point Gauss-Legendre nodes/weights on [0, 1] via numpy.polynomial.legendre.leggauss
    nodes, weights = np.polynomial.legendre.leggauss(64)
    u = 0.5 * (nodes + 1.0)
    w = 0.5 * weights
    u2 = u * u

    test_ts = [0.0, 1.0e-12, 1.0e-8, 1.0e-6, 9.999999e-6, 1.0e-5, 1.000001e-5, 1.0e-4, 0.01, 0.5, 2.0, 10.0, 50.0]
    max_quad_err = 0.0
    for t in test_ts:
        f_exact = boys_f0(t)
        f_quad = float(np.sum(w * np.exp(-t * u2)))
        max_quad_err = max(max_quad_err, abs(f_exact - f_quad))

    # Continuity right at the t = 1e-5 Taylor/erf branch boundary
    t_b = 1.0e-5
    f_taylor = 1.0 - t_b / 3.0 + t_b**2 / 10.0 - t_b**3 / 42.0 + t_b**4 / 216.0 - t_b**5 / 1320.0 + t_b**6 / 9360.0
    f_erf = 0.5 * math.sqrt(math.pi / t_b) * math.erf(math.sqrt(t_b))
    branch_continuity_err = abs(f_taylor - f_erf)

    # Exact derivative check: dF_0/dt = -F_1(t) via 4th-order Richardson central difference
    h = 1.0e-4
    max_deriv_err = 0.0
    for t in (0.1, 1.5, 8.0, 30.0):
        d_num = (-boys_f0(t + 2 * h) + 8.0 * boys_f0(t + h) - 8.0 * boys_f0(t - h) + boys_f0(t - 2 * h)) / (12.0 * h)
        f1 = boys_fm(1, t)
        max_deriv_err = max(max_deriv_err, abs(d_num + f1))

    return {
        "max_quadrature_err": float(max_quad_err),
        "branch_continuity_err": float(branch_continuity_err),
        "derivative_identity_err": float(max_deriv_err),
        "verified": bool(max_quad_err < 1.0e-14 and branch_continuity_err < 1.0e-14 and max_deriv_err < 1.0e-11),
    }


def solve_certify_quantum_chem_suite(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 5: End-to-end deterministic certification across all 4 engines (14 invariants)."""
    t0 = time.perf_counter()
    write_cert = _as_bool(params.get("write_cert", False), "write_cert")
    out_path_raw = params.get("out_path", None)

    # 1. Exact Boys F_0(t) verification
    boys_check = _verify_boys_f0_quadrature()
    e_h_atom = _single_h_atom_sto3g_energy()

    # 2. RHF-DIIS Szabo & Ostlund benchmarks: H2 @ 1.40 bohr, HeH+ @ 1.4632 bohr, LiH @ 3.015, H3+ @ 1.65
    h2_rhf = solve_run_rhf_scf({"molecule": "h2", "bond_length_bohr": SZABO_H2_R_BOHR, "check_variational": True})
    heh_rhf = solve_run_rhf_scf({"molecule": "heh+", "bond_length_bohr": SZABO_HEH_PLUS_R_BOHR, "check_variational": True})
    lih_rhf = solve_run_rhf_scf(
        {"molecule": "lih", "bond_length_bohr": 3.015, "check_variational": True, "compare_no_diis": True}
    )
    h3p_rhf = solve_run_rhf_scf({"molecule": "h3+", "bond_length_bohr": 1.65, "check_variational": True})

    # 3. MP2 + Exact FCI + H2 dissociation curve R in [0.7, 4.0] + 6.0 bohr
    h2_corr = solve_run_mp2_and_fci(
        {
            "molecule": "h2",
            "bond_length_bohr": SZABO_H2_R_BOHR,
            "include_dissociation_curve": True,
        }
    )
    heh_corr = solve_run_mp2_and_fci({"molecule": "heh+", "bond_length_bohr": SZABO_HEH_PLUS_R_BOHR})
    lih_corr = solve_run_mp2_and_fci({"molecule": "lih", "bond_length_bohr": 3.015})

    # 4. 4-Qubit Jordan-Wigner VQE-UCCSD on H2 (1-param) and HeH+ (full 2-param)
    h2_vqe = solve_run_jw_vqe_uccsd(
        {"molecule": "h2", "bond_length_bohr": SZABO_H2_R_BOHR, "ansatz": "uccsd_1param"}
    )
    heh_vqe = solve_run_jw_vqe_uccsd(
        {"molecule": "heh+", "bond_length_bohr": SZABO_HEH_PLUS_R_BOHR, "ansatz": "uccsd_full"}
    )

    # 5. Huckel pi-conjugated suite (ethylene, allyl, butadiene, hexatriene, benzene)
    huckel_suite = solve_huckel_pi_system({"system": "suite"})
    h_benz = huckel_suite["systems"]["benzene"]
    h_but = huckel_suite["systems"]["butadiene"]
    h_hex = huckel_suite["systems"]["hexatriene"]
    h_allyl = huckel_suite["systems"]["allyl"]

    owner_block = _owner_sovereign_block()

    h2_rhf_bench_err = abs(float(h2_rhf["e_tot_ha"]) - SZABO_H2_RHF_HA)
    heh_rhf_bench_err = abs(float(heh_rhf["e_tot_ha"]) - SZABO_HEH_PLUS_RHF_HA)
    h2_fci_bench_err = abs(float(h2_corr["e_fci_ha"]) - SZABO_H2_FCI_HA)

    curve = h2_corr["dissociation_curve"]
    pt_4 = next(p for p in curve["points"] if abs(p["R_bohr"] - 4.0) < 1.0e-9)
    pt_6 = next(p for p in curve["points"] if abs(p["R_bohr"] - 6.0) < 1.0e-9)
    two_e_h = float(curve["asymptotic_2E_H_ha"])

    # Verify H3+ exact D3h doubly degenerate LUMO pair
    h3p_lumo_split = abs(float(h3p_rhf["orbital_energies_ha"][1]) - float(h3p_rhf["orbital_energies_ha"][2]))

    # Verify allyl non-bonding orbital at E = 0.0 (alpha=0) and terminal density 0.5 / central 0.0
    allyl_nbmo_err = abs(float(h_allyl["eigenvalues"][1]))
    allyl_homo_d = h_allyl["homo_density"]
    allyl_node_err = max(abs(allyl_homo_d[0] - 0.5), abs(allyl_homo_d[1] - 0.0), abs(allyl_homo_d[2] - 0.5))

    checks: dict[str, bool] = {
        "boys_f0_exact_taylor_and_quadrature": bool(boys_check["verified"]),
        "sto3g_integrals_symmetry_and_positivity": bool(
            h2_rhf["eri_symmetry_err"] < 1.0e-13
            and lih_rhf["eri_symmetry_err"] < 1.0e-13
            and lih_rhf["cauchy_schwarz_max_violation"] < 1.0e-13
            and abs(e_h_atom - (-0.466581859148433)) < 1.0e-6
        ),
        "rhf_diis_h2_szabo_ostlund_benchmark": bool(
            h2_rhf["verified"]
            and h2_rhf_bench_err < 1.0e-5
            and h2_rhf["commutator_err"] < 1.0e-12
            and h2_rhf["idempotency_err"] < 1.0e-12
            and h2_rhf["mulliken_conservation_err"] < 1.0e-12
        ),
        "rhf_diis_heh_plus_szabo_ostlund_benchmark": bool(
            heh_rhf["verified"]
            and heh_rhf_bench_err < 1.0e-5
            and heh_rhf["commutator_err"] < 1.0e-12
            and heh_rhf["idempotency_err"] < 1.0e-12
            and heh_rhf["mulliken_conservation_err"] < 1.0e-12
            and heh_rhf["mulliken_atom_populations"][0] > 1.5
        ),
        "rhf_diis_polyatomic_lih_and_h3_plus": bool(
            lih_rhf["verified"]
            and h3p_rhf["verified"]
            and h3p_lumo_split < 1.0e-12
            and lih_rhf["no_diis_comparison"]["energy_agreement_ha"] < 1.0e-12
            and lih_rhf["iterations"] <= lih_rhf["no_diis_comparison"]["plain_scf_iterations"]
        ),
        "mo_transform_and_mp2_correlation_negative": bool(
            h2_corr["verified"]
            and heh_corr["verified"]
            and lih_corr["verified"]
            and h2_corr["e_corr_mp2_ha"] < -0.01
            and heh_corr["e_corr_mp2_ha"] < -0.01
            and lih_corr["e_corr_mp2_ha"] < -0.005
            and h2_corr["e_fci_ha"] < h2_corr["e_mp2_ha"] < h2_corr["e_rhf_ha"]
        ),
        "fci_h2_equilibrium_benchmark": bool(
            h2_corr["verified"]
            and h2_fci_bench_err < 1.0e-5
            and h2_vqe["fci_jw_vs_slater_condon_err_ha"] < 1.0e-13
        ),
        "h2_dissociation_curve_rhf_breakdown_vs_fci_vqe": bool(
            curve["all_fci_le_rhf"]
            and abs(curve["fci_minimum_R_bohr"] - 1.4) < 0.05
            and (pt_4["e_rhf_ha"] - two_e_h) > 0.15
            and (pt_6["e_rhf_ha"] - two_e_h) > 0.25
            and abs(pt_6["e_fci_ha"] - two_e_h) < 5.0e-4
            and curve["max_vqe_vs_fci_err_ha"] < 1.0e-10
        ),
        "jw_4qubit_fermionic_algebra_and_pauli_decomp": bool(
            h2_vqe["car_max_err"] < 1.0e-14
            and h2_vqe["hermiticity_err"] < 1.0e-13
            and h2_vqe["comm_H_N_err"] < 1.0e-13
            and h2_vqe["comm_H_Sz_err"] < 1.0e-13
            and h2_vqe["pauli_term_count"] == 15
            and h2_vqe["pauli_recon_err"] < 1.0e-13
            and h2_vqe["hf_jw_vs_rhf_err_ha"] < 1.0e-12
        ),
        "vqe_uccsd_h2_1param_matches_fci_sub_1e10": bool(
            h2_vqe["verified"]
            and h2_vqe["ansatz_used"] == "uccsd_1param"
            and h2_vqe["vqe_vs_fci_err_ha"] < 1.0e-10
            and h2_vqe["uccd_pauli_generator_err"] < 1.0e-14
            and h2_vqe["param_shift_vs_exact_grad_err"] < 1.0e-13
        ),
        "vqe_uccsd_heh_plus_full_matches_fci_sub_1e10": bool(
            heh_vqe["verified"]
            and heh_vqe["ansatz_used"] == "uccsd_full"
            and heh_vqe["vqe_vs_fci_err_ha"] < 1.0e-10
            and heh_vqe["e_vqe_ha"] < heh_vqe["e_vqe_1param_ha"] - 1.0e-4
        ),
        "huckel_benzene_aromaticity_and_coulson_identity": bool(
            h_benz["verified"]
            and abs(h_benz["delocalization_energy_in_beta"] - 2.0) < 1.0e-12
            and abs(h_benz["homo_lumo_gap"] - 2.0) < 1.0e-12
            and all(abs(p - 2.0 / 3.0) < 1.0e-12 for p in h_benz["coulson_bond_orders"].values())
            and "aromatic_4n+2" in h_benz["aromaticity"]
        ),
        "huckel_polyenes_butadiene_hexatriene_allyl": bool(
            h_but["verified"]
            and h_hex["verified"]
            and h_allyl["verified"]
            and huckel_suite["polyene_gap_narrowing_verified"]
            and allyl_nbmo_err < 1.0e-12
            and allyl_node_err < 1.0e-12
            and abs(h_but["delocalization_energy_in_beta"] - (2.0 * math.sqrt(5.0) - 4.0)) < 1.0e-12
        ),
        "owner_sovereign_base_weight_mutation_zero": bool(owner_block["base_weight_mutation"] == 0.0),
    }

    checks_passed = sum(1 for v in checks.values() if v)
    checks_total = len(checks)
    all_verified = checks_passed == checks_total

    summary: dict[str, Any] = {
        "base_weight_mutation": 0.0,
        "boys_f0_max_quadrature_err": boys_check["max_quadrature_err"],
        "boys_f0_branch_continuity_err": boys_check["branch_continuity_err"],
        "sto3g_single_H_atom_ha": e_h_atom,
        "sto3g_2E_H_ha": two_e_h,
        "h2_rhf_ha": h2_rhf["e_tot_ha"],
        "h2_rhf_szabo_err_ha": h2_rhf_bench_err,
        "h2_rhf_commutator_err": h2_rhf["commutator_err"],
        "h2_rhf_idempotency_err": h2_rhf["idempotency_err"],
        "h2_rhf_mulliken_err": h2_rhf["mulliken_conservation_err"],
        "h2_mp2_ha": h2_corr["e_mp2_ha"],
        "h2_mp2_corr_ha": h2_corr["e_corr_mp2_ha"],
        "h2_fci_ha": h2_corr["e_fci_ha"],
        "h2_fci_szabo_err_ha": h2_fci_bench_err,
        "h2_vqe_1param_ha": h2_vqe["e_vqe_ha"],
        "h2_vqe_vs_fci_err_ha": h2_vqe["vqe_vs_fci_err_ha"],
        "h2_vqe_theta_opt_rad": h2_vqe["theta_1param_opt"],
        "h2_jw_pauli_terms": h2_vqe["pauli_term_count"],
        "h2_R4_rhf_ha": pt_4["e_rhf_ha"],
        "h2_R4_fci_ha": pt_4["e_fci_ha"],
        "h2_R6_rhf_ha": pt_6["e_rhf_ha"],
        "h2_R6_fci_ha": pt_6["e_fci_ha"],
        "h2_curve_max_vqe_vs_fci_err_ha": curve["max_vqe_vs_fci_err_ha"],
        "heh_plus_rhf_ha": heh_rhf["e_tot_ha"],
        "heh_plus_rhf_szabo_err_ha": heh_rhf_bench_err,
        "heh_plus_mp2_ha": heh_corr["e_mp2_ha"],
        "heh_plus_fci_ha": heh_corr["e_fci_ha"],
        "heh_plus_vqe_full_ha": heh_vqe["e_vqe_ha"],
        "heh_plus_vqe_vs_fci_err_ha": heh_vqe["vqe_vs_fci_err_ha"],
        "lih_rhf_ha": lih_rhf["e_tot_ha"],
        "lih_mp2_ha": lih_corr["e_mp2_ha"],
        "lih_fci_ha": lih_corr["e_fci_ha"],
        "lih_diis_iters": lih_rhf["iterations"],
        "lih_plain_scf_iters": lih_rhf["no_diis_comparison"]["plain_scf_iterations"],
        "h3_plus_rhf_ha": h3p_rhf["e_tot_ha"],
        "h3_plus_lumo_degeneracy_err": h3p_lumo_split,
        "huckel_benzene_DE_beta": h_benz["delocalization_energy_in_beta"],
        "huckel_benzene_gap": h_benz["homo_lumo_gap"],
        "huckel_butadiene_gap": h_but["homo_lumo_gap"],
        "huckel_hexatriene_gap": h_hex["homo_lumo_gap"],
        "huckel_allyl_DE_beta": h_allyl["delocalization_energy_in_beta"],
    }

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    payload: dict[str, Any] = {
        "ok": True,
        "verified": all_verified,
        "all_verified": all_verified,
        "mode": "certify_quantum_chem_suite",
        "action": "certify_quantum_chem_suite",
        "oracle": ORACLE_NAME,
        "tool_number": TOOL_NUMBER,
        "wave": WAVE_TAG,
        "version": ORACLE_VERSION,
        "schema_version": SCHEMA_VERSION,
        "base_weight_mutation": 0.0,
        "checks_passed": checks_passed,
        "checks_total": checks_total,
        "checks": checks,
        "summary": summary,
        "elapsed_ms": elapsed_ms,
    }

    receipt = _seal_receipt(payload)
    out: dict[str, Any] = dict(payload)
    out["payload_sha256"] = receipt["payload_sha256"]
    out["receipt_sha256"] = receipt["receipt_sha256"]
    out["receipt"] = receipt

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
# Canonical Dispatchers, Tool Entrypoints & CLI
# ===========================================================================
_ACTION_HANDLERS: dict[str, Callable[[Mapping[str, Any]], dict[str, Any]]] = {
    "run_rhf_scf": solve_run_rhf_scf,
    "run_mp2_and_fci": solve_run_mp2_and_fci,
    "run_jw_vqe_uccsd": solve_run_jw_vqe_uccsd,
    "huckel_pi_system": solve_huckel_pi_system,
    "certify_quantum_chem_suite": solve_certify_quantum_chem_suite,
}


_PARAMS_UNSET: Any = object()


def tool_quantum_chemistry_hartree_fock_dft_vqe_oracle(
    mode: str,
    params: Any = _PARAMS_UNSET,
) -> dict[str, Any]:
    """Two-argument fail-closed entrypoint `(mode_or_action, params)`."""
    try:
        if not isinstance(mode, str) or not mode.strip():
            return _fail("Argument 'mode'/'action' must be a non-empty string")
        clean_mode = mode.strip()
        if clean_mode not in _ACTION_HANDLERS:
            return _fail(
                f"Unknown action {clean_mode!r}; supported actions: {list(SUPPORTED_ACTIONS)}",
                mode=clean_mode,
                error_code="UNKNOWN_ACTION",
            )
        if params is _PARAMS_UNSET:
            clean_params: dict[str, Any] = {}
        elif isinstance(params, Mapping):
            clean_params = dict(params)
        else:
            return _fail(
                f"'params' must be a mapping/dict, got {type(params).__name__}",
                mode=clean_mode,
                error_code="INVALID_PARAMS",
            )

        _check_input_tree(clean_params)
        _validate_generic_caps(clean_params)
        return _ACTION_HANDLERS[clean_mode](clean_params)
    except Exception as exc:
        return _fail(f"{type(exc).__name__}: {exc}", mode=mode if isinstance(mode, str) else None)


def dispatch_quantum_chem_hf_vqe(arguments: Mapping[str, Any] | str) -> dict[str, Any]:
    """Canonical single-argument fail-closed dispatcher accepting dict or JSON string."""
    try:
        if isinstance(arguments, str):
            if len(arguments.encode("utf-8", errors="ignore")) > MAX_JSON_ARG_BYTES:
                return _fail(f"JSON arguments exceed maximum size ({MAX_JSON_ARG_BYTES} bytes)")
            try:
                parsed = json.loads(arguments)
            except Exception as exc:
                return _fail(f"Malformed JSON arguments: {exc}")
            if not isinstance(parsed, dict):
                return _fail("JSON arguments must decode to a JSON object")
            arg_dict: dict[str, Any] = parsed
        elif isinstance(arguments, Mapping):
            arg_dict = dict(arguments)
        else:
            return _fail(f"Arguments must be a dict or JSON string, got {type(arguments).__name__}")

        _check_input_tree(arg_dict)

        action_val = arg_dict.get("action")
        mode_val = arg_dict.get("mode")
        if action_val is not None and mode_val is not None:
            if str(action_val).strip() != str(mode_val).strip():
                return _fail(
                    f"Conflicting 'action' ({action_val!r}) and 'mode' ({mode_val!r}) specified"
                )
        chosen = action_val if action_val is not None else mode_val
        if not isinstance(chosen, str) or not chosen.strip():
            return _fail("Missing required 'action' (or 'mode') string field")

        if "params" not in arg_dict:
            # Support flattened tool arguments alongside explicit `params`
            params_dict = {k: v for k, v in arg_dict.items() if k not in ("action", "mode", "params")}
        else:
            raw_params = arg_dict["params"]
            if isinstance(raw_params, str):
                if len(raw_params.encode("utf-8", errors="ignore")) > MAX_JSON_ARG_BYTES:
                    return _fail(f"JSON 'params' exceeds maximum size ({MAX_JSON_ARG_BYTES} bytes)")
                try:
                    decoded = json.loads(raw_params)
                except Exception as exc:
                    return _fail(f"Malformed JSON 'params': {exc}")
                if not isinstance(decoded, dict):
                    return _fail("JSON 'params' must decode to a JSON object")
                params_dict = decoded
            elif isinstance(raw_params, Mapping):
                params_dict = dict(raw_params)
            else:
                return _fail(f"'params' must be an object/dict or JSON string, got {type(raw_params).__name__}")

        return tool_quantum_chemistry_hartree_fock_dft_vqe_oracle(chosen.strip(), params_dict)
    except Exception as exc:
        return _fail(f"{type(exc).__name__}: {exc}")


dispatch_quantum_chemistry_hartree_fock_dft_vqe_oracle = dispatch_quantum_chem_hf_vqe
dispatch = dispatch_quantum_chem_hf_vqe
run_quantum_chem_hf_vqe = dispatch_quantum_chem_hf_vqe
run_tool = dispatch_quantum_chem_hf_vqe
execute_tool = tool_quantum_chemistry_hartree_fock_dft_vqe_oracle


def run_canonical_demo() -> dict[str, Any]:
    """Run deterministic end-to-end verification demo without writing files."""
    return solve_certify_quantum_chem_suite({"write_cert": False})


def certify_oracle(out_path: str | Path | None = None) -> dict[str, Any]:
    """Run full deterministic certification and seal SHA-256 receipt inside audits/."""
    target = out_path if out_path is not None else (LAB_ROOT / DEFAULT_CERT_REL_PATH)
    res = solve_certify_quantum_chem_suite({"write_cert": True, "out_path": str(target)})
    return res["receipt"]


run_certification = certify_oracle


# ---------------------------------------------------------------------------
# CLI Entrypoint (`--certify`, `--verify-receipt`, `--schema`, `--demo`, `run`)
# ---------------------------------------------------------------------------
def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=ORACLE_NAME,
        description=(
            "Wave-37A Tool #103: Ab-Initio Quantum Chemistry — STO-3G RHF/DIIS, Exact Boys "
            "Integrals, MP2, Exact Full-CI, 4-Qubit Jordan-Wigner VQE-UCCSD & Huckel pi Oracle."
        ),
    )
    parser.add_argument(
        "command",
        nargs="?",
        choices=("demo", "schema", "run", "certify", "verify-receipt"),
        default=None,
        help="Subcommand: demo, schema, run, certify, or verify-receipt.",
    )
    parser.add_argument("--certify", action="store_true", help="Run full certification and seal SHA-256 receipt.")
    parser.add_argument("--schema", action="store_true", help="Print OpenAI TOOL_SCHEMA as strict JSON.")
    parser.add_argument("--demo", action="store_true", help="Run deterministic verification demo.")
    parser.add_argument("--action", "--mode", dest="mode", type=str, default="", help="Oracle action/mode for `run`.")
    parser.add_argument("--params", type=str, default="{}", help="JSON object string of action parameters.")
    parser.add_argument("--json", action="store_true", help="Emit full strict JSON output for demo.")
    parser.add_argument(
        "--out",
        type=str,
        default=str(LAB_ROOT / DEFAULT_CERT_REL_PATH),
        help=f"Output path for --certify receipt (default: {DEFAULT_CERT_REL_PATH}).",
    )
    parser.add_argument("--verify-receipt", type=str, default="", help="Verify SHA-256 integrity of a receipt JSON.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_cli_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.schema or args.command == "schema":
        print(_strict_dumps(get_openai_tool_schema(), indent=2))
        return 0

    if args.verify_receipt or args.command == "verify-receipt":
        target = args.verify_receipt or args.out
        verdict = verify_quantum_chem_receipt(Path(target))
        print(_strict_dumps(verdict, indent=2))
        return 0 if verdict.get("valid") else 1

    if args.certify or args.command == "certify":
        out_p = _resolve_safe_cert_path(args.out)
        receipt = certify_oracle(out_path=out_p)
        verdict = verify_quantum_chem_receipt(out_p)
        summary = {
            "schema_version": receipt["schema_version"],
            "oracle": receipt["oracle"],
            "tool_number": receipt["tool_number"],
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

    if args.mode or args.command == "run":
        if not args.mode:
            print(_strict_dumps(_fail("Missing --action/--mode for run command"), indent=2))
            return 1
        res = dispatch_quantum_chem_hf_vqe({"action": args.mode, "params": args.params})
        print(_strict_dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.demo or args.command == "demo":
        res = run_canonical_demo()
        if args.json:
            print(_strict_dumps(res, indent=2))
        else:
            s = res["summary"]
            print(
                f"[Wave-37A Tool #103 Ab-Initio Quantum Chemistry RHF/MP2/FCI/VQE Oracle DEMO] "
                f"H2(RHF={s['h2_rhf_ha']:.6f}, MP2={s['h2_mp2_ha']:.6f}, FCI={s['h2_fci_ha']:.6f}, "
                f"VQE_err={s['h2_vqe_vs_fci_err_ha']:.1e}) | "
                f"HeH+(RHF={s['heh_plus_rhf_ha']:.6f}, FCI={s['heh_plus_fci_ha']:.6f}, "
                f"VQE_err={s['heh_plus_vqe_vs_fci_err_ha']:.1e}) | "
                f"R=6(RHF={s['h2_R6_rhf_ha']:.4f} vs FCI={s['h2_R6_fci_ha']:.4f} ~ 2E_H={s['sto3g_2E_H_ha']:.4f}) | "
                f"Benzene_DE={s['huckel_benzene_DE_beta']:.2f}b "
                f"CHECKS={res['checks_passed']}/{res['checks_total']} ALL_VERIFIED={res['all_verified']}"
            )
        return 0 if res.get("all_verified") else 1

    parser.print_help()
    return 0


__all__ = [
    "ORACLE_NAME",
    "MODULE_NAME",
    "ORACLE_VERSION",
    "TOOL_NUMBER",
    "WAVE_TAG",
    "SCHEMA_VERSION",
    "RECEIPT_SCHEMA_VERSION",
    "DEFAULT_CERT_REL_PATH",
    "SUPPORTED_ACTIONS",
    "VALID_ACTIONS",
    "TOOL_SCHEMA",
    "OPENAI_TOOL_SCHEMA",
    "QUANTUM_CHEM_HF_VQE_TOOL_SCHEMA",
    "QUANTUM_CHEMISTRY_HARTREE_FOCK_DFT_VQE_ORACLE_TOOL_SCHEMA",
    "OPENAI_QUANTUM_CHEM_HF_VQE_TOOL_SCHEMA",
    "get_openai_tool_schema",
    "boys_f0",
    "boys_fm",
    "build_contracted_s_gto",
    "compute_nuclear_repulsion",
    "compute_sto3g_integrals",
    "transform_ao_to_mo",
    "compute_mp2_closed_shell",
    "compute_exact_fci_slater_condon",
    "build_jw_fermionic_operators",
    "solve_run_rhf_scf",
    "solve_run_mp2_and_fci",
    "solve_run_jw_vqe_uccsd",
    "solve_huckel_pi_system",
    "solve_certify_quantum_chem_suite",
    "tool_quantum_chemistry_hartree_fock_dft_vqe_oracle",
    "dispatch_quantum_chem_hf_vqe",
    "dispatch_quantum_chemistry_hartree_fock_dft_vqe_oracle",
    "dispatch",
    "run_quantum_chem_hf_vqe",
    "run_tool",
    "execute_tool",
    "verify_quantum_chem_receipt",
    "verify_receipt",
    "run_canonical_demo",
    "certify_oracle",
    "run_certification",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
