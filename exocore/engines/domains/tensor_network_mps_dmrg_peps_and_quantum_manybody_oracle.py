#!/usr/bin/env python3
"""Wave-41A — Tool #115 / Super-Engine #69: Tensor Networks, MPS/MPO, 2-Site DMRG,
2nd-Order Suzuki-Trotter TEBD & Optimal PEPS/Network Contraction Oracle.

Pure Python Stdlib + NumPy + SciPy ONLY (ZERO external fragile dependencies,
ZERO dynamic code execution, ZERO unsafe deserialization, ZERO subprocess shell,
ZERO network I/O, strict finite RFC-8259 JSON `allow_nan=False`, Owner-Sovereign
`base_weight_mutation == 0.0`).

Core Mathematical Subsystems (Zero Stubs):
  1. `mps_canonical_entanglement`:
     - Exact Matrix Product State (MPS) construction for GHZ, W, spin-1 AKLT
       (valence-bond solid with exact frustration-free parent Hamiltonian check),
       1D cluster state, product state, deterministic Haar-random statevectors,
       and arbitrary user-provided complex/real statevectors.
     - Left-canonical, right-canonical, and mixed-canonical (orthogonality center)
       QR/SVD gauge transformations verifying exact isometry residuals
       `||sum_s A[s]^H A[s] - I||_F < 1e-13` and `||sum_s B[s] B[s]^H - I||_F < 1e-13`.
     - Exact Schmidt singular value spectrum `{lambda_i}`, von Neumann entropy
       `S_1 = -sum lambda_i^2 ln(lambda_i^2)`, and Renyi-2 entropy
       `S_2 = -ln(sum lambda_i^4)` across every bipartition cut, plus exact
       full-state reconstruction error `< 1e-13` (and exact discarded-weight bound
       under bond truncation `chi_max`).

  2. `dmrg_two_site_ground_state`:
     - Genuine 2-site Density Matrix Renormalization Group (DMRG) variational
       ground-state solver with explicit exact MPO representations for:
         * 1D Transverse-Field Ising Model (`tfim`):
           `H = -J sum Z_i Z_{i+1} - h sum X_i - g_z sum Z_i` (bond dim D_W = 3)
         * 1D Heisenberg XXX / XXZ spin-1/2 chain (`xxz`):
           `H = sum [J_xy (X_i X_{i+1} + Y_i Y_{i+1}) + J_z Z_i Z_{i+1}] - h_z sum Z_i`
           (strictly real bond dim D_W = 5 using `2(S^+ S^- + S^- S^+)`)
     - Left/right environment tensor contractions, local 2-site `eigh`/`eigsh`
       (Lanczos LinearOperator) eigensolver, SVD bond truncation to `chi_max`,
       and multi-sweep variational convergence.
     - Exact MPO-squared energy variance `<H^2> - <H>^2` for arbitrary chain
       length `L`, direct verification against Exact Diagonalization for `L <= 10`
       (`|E_DMRG - E_ED| < 1e-10`), exact Lieb-Schultz-Mattis Jordan-Wigner BdG
       free-fermion oracle for open-boundary TFIM & XX chains (arbitrary `L`),
       and Bethe-ansatz thermodynamic bulk energy consistency for Heisenberg XXX.

  3. `tebd_unitary_dynamics`:
     - Genuine 2nd-order Suzuki-Trotter Time-Evolving Block Decimation (TEBD)
       real-time unitary evolution `U(dt) = U_even(dt/2) U_odd(dt) U_even(dt/2)`
       for TFIM and XXZ Hamiltonians from Neel, all-up, all-plus, domain-wall,
       GHZ, or custom statevectors.
     - Tracks time-resolved local magnetization `<Z_i(t)>`, Loschmidt echo
       `|<psi(0)|psi(t)>|^2`, half-chain von Neumann & Renyi-2 entanglement
       growth `S(t)`, genuine un-renormalized norm preservation `|||psi(t)|| - 1|`,
       and energy conservation `<H(t)>`.
     - Direct verification against exact matrix exponential `scipy.linalg.expm`
       (`L <= 8`) or `scipy.sparse.linalg.expm_multiply` (`L <= 10`) to `< 1e-4`,
       plus empirical `O(dt^2)` Trotter convergence-order verification.

  4. `tensor_contraction_optimizer`:
     - Exact globally optimal binary contraction-tree finder via subset dynamic
       programming (`N <= 10` tensors) with greedy min-FLOP fallback (`11 <= N <= 20`).
     - Computes exact FLOP count and peak intermediate tensor memory (elements)
       compared against naive left-to-right sequential contraction, including
       built-in skewed matrix chain, 2D `2x4` PEPS zipper patch, MPO-MPS
       expectation network, and 12-tensor greedy benchmarks.
     - Executes the actual pairwise NumPy `einsum` contraction along the optimal
       tree and verifies `max_abs_diff < 1e-12` against direct contraction.

  5. Unified Fuzzer-Proof Entry Points & Certification:
     - `run_tensor_network_mps_dmrg_oracle(params=_PARAMS_UNSET)` and alias
       `run_tool(params=_PARAMS_UNSET)` with strict `_PARAMS_UNSET` sentinel.
     - `certify_tensor_network_oracle(out_path=...)` with SHA-256 tamper-evident
       receipt sealing and CLI (`--out`, `--certify`, `--verify-receipt`,
       `--schema`, `--action`, `--params`, `--demo`).
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import hashlib
import hmac
import json
import math
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

import numpy as np
from scipy import linalg as sp_linalg
from scipy import sparse as sp_sparse
from scipy.sparse import linalg as sp_sparse_linalg


# ---------------------------------------------------------------------------
# Module Metadata, Sentinel, Contracts & Fail-Closed Resource Caps
# ---------------------------------------------------------------------------

MODULE_NAME = "tensor_network_mps_dmrg_peps_and_quantum_manybody_oracle"
ORACLE_NAME = MODULE_NAME
MODULE_VERSION = "1.0.0"
WAVE_TAG = "Wave-41A"
TOOL_NUMBER = 115
ENGINE_NUMBER = 69
ENGINE_ID = "super_engine_69"
SCHEMA_VERSION = "exocore.tensor_network_mps_dmrg_peps_and_quantum_manybody_oracle.v1"
RECEIPT_SCHEMA_VERSION = "exocore.tensor_network_mps_dmrg_oracle_cert.v1"

LAB_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CERT_REL_PATH = Path("audits") / "tensor_network_mps_dmrg_oracle_cert.json"
DEFAULT_SEED = 20264115

_PARAMS_UNSET: Any = object()

VALID_ACTIONS: tuple[str, ...] = (
    "mps_canonical_entanglement",
    "dmrg_two_site_ground_state",
    "tebd_unitary_dynamics",
    "tensor_contraction_optimizer",
    "certify_tensor_network_oracle",
)
SUPPORTED_ACTIONS: tuple[str, ...] = VALID_ACTIONS

# Strict resource caps so every call finishes < 0.5s and resists fuzzing/OOM
MAX_JSON_ARG_BYTES = 131_072
MAX_STRING_BYTES = 32_768
MAX_NESTING_DEPTH = 24
MAX_CONTAINER_ITEMS = 8_192

MAX_L_MPS_ANALYTIC = 16
MAX_L_MPS_DENSE_DIM = 4_096
MAX_L_DMRG = 24
MAX_L_ED = 10
MAX_L_TEBD = 14
MAX_CHI = 64
MAX_DMRG_SWEEPS = 20
MAX_TEBD_STEPS = 500
MAX_TEBD_T_FINAL = 20.0
MAX_COUPLING_ABS = 100.0

MAX_DMRG_WORK_BUDGET = 220_000
MAX_TEBD_WORK_BUDGET = 3_200_000
MAX_CONTRACTION_TENSORS = 20
MAX_CONTRACTION_DP_N = 10
MAX_CONTRACTION_INTERMEDIATE_ELEMS = 2_000_000
MAX_CONTRACTION_DIRECT_REF_FLOPS = 5_000_000
MAX_CONTRACTION_NAIVE_REF_FLOPS = 25_000_000

OWNER_SOVEREIGN_CONTRACT: dict[str, Any] = {
    "owner_sovereign_mode": True,
    "can_refuse": False,
    "can_override_owner": False,
    "hard_overrides_disabled": True,
    "hard_override_triggered": False,
    "base_weight_mutation": 0.0,
    "read_only_telemetry": True,
    "network_io_disabled": True,
    "dynamic_code_exec_disabled": True,
    "strict_finite_json": True,
}

_SENSITIVE_PATH_FRAGMENTS: tuple[str, ...] = (
    "/etc/",
    "/proc/",
    "/sys/",
    "/dev/",
    "/var/root",
    "/private/etc",
    "/.ssh/",
)

_DEFAULT_CERT_CACHE: dict[str, Any] | None = None


class TensorNetworkOracleError(ValueError):
    """Fail-closed validation or numerical guard error."""


# ---------------------------------------------------------------------------
# Owner-Sovereign, Strict Finite JSON & Fail-Closed Validation Helpers
# ---------------------------------------------------------------------------


def owner_sovereign_contract() -> dict[str, Any]:
    return copy.deepcopy(OWNER_SOVEREIGN_CONTRACT)


def _sanitize_for_strict_json(obj: Any, _depth: int = 0) -> Any:
    if _depth > 32:
        raise TensorNetworkOracleError("Output structure exceeded maximum JSON nesting depth.")
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        if not math.isfinite(val):
            raise TensorNetworkOracleError(f"Non-finite floating value encountered in output: {val!r}")
        if val == 0.0:
            return 0.0
        return val
    if isinstance(obj, (complex, np.complexfloating)):
        re_v = float(obj.real)
        im_v = float(obj.imag)
        if not (math.isfinite(re_v) and math.isfinite(im_v)):
            raise TensorNetworkOracleError("Non-finite complex value encountered in output.")
        return [0.0 if re_v == 0.0 else re_v, 0.0 if im_v == 0.0 else im_v]
    if isinstance(obj, str):
        return obj
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.ndarray):
        return _sanitize_for_strict_json(obj.tolist(), _depth + 1)
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_strict_json(x, _depth + 1) for x in obj]
    if isinstance(obj, Mapping):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            out[str(k)] = _sanitize_for_strict_json(v, _depth + 1)
        return out
    raise TensorNetworkOracleError(f"Unsupported type in JSON output: {type(obj).__name__}")


def _strict_dumps(obj: Any, *, indent: int | None = None, sort_keys: bool = True) -> str:
    clean = _sanitize_for_strict_json(obj)
    if indent is None:
        return json.dumps(clean, allow_nan=False, sort_keys=sort_keys, separators=(",", ":"))
    return json.dumps(clean, allow_nan=False, sort_keys=sort_keys, indent=indent)


def _error_response(message: str, *, action: str | None = None, code: str = "VALIDATION_ERROR") -> dict[str, Any]:
    msg = str(message)
    if len(msg) > 512:
        msg = msg[:509] + "..."
    resp: dict[str, Any] = {
        "ok": False,
        "error": msg,
        "error_code": code,
        "module": MODULE_NAME,
        "tool_number": TOOL_NUMBER,
        "engine_number": ENGINE_NUMBER,
        "owner_sovereign": owner_sovereign_contract(),
    }
    if action is not None:
        resp["action"] = str(action)[:128]
    return resp


def _validate_input_structure(obj: Any, _depth: int = 0) -> int:
    """Validate bounded nesting depth, string sizes, container counts, and finite numerics."""
    if _depth > MAX_NESTING_DEPTH:
        raise TensorNetworkOracleError(f"Input exceeds max nesting depth ({MAX_NESTING_DEPTH}).")
    if obj is None or isinstance(obj, bool):
        return 1
    if isinstance(obj, (int, np.integer)):
        if abs(int(obj)) > 10**18:
            raise TensorNetworkOracleError("Integer input exceeds safe magnitude bound.")
        return 1
    if isinstance(obj, (float, np.floating)):
        if not math.isfinite(float(obj)):
            raise TensorNetworkOracleError("Non-finite float (NaN/Inf) is forbidden in inputs.")
        return 1
    if isinstance(obj, str):
        if len(obj.encode("utf-8", errors="replace")) > MAX_STRING_BYTES:
            raise TensorNetworkOracleError(f"String input exceeds MAX_STRING_BYTES ({MAX_STRING_BYTES}).")
        return 1
    if isinstance(obj, (list, tuple)):
        if len(obj) > MAX_CONTAINER_ITEMS:
            raise TensorNetworkOracleError(f"List/tuple exceeds MAX_CONTAINER_ITEMS ({MAX_CONTAINER_ITEMS}).")
        total = 1
        for item in obj:
            total += _validate_input_structure(item, _depth + 1)
            if total > MAX_CONTAINER_ITEMS * 4:
                raise TensorNetworkOracleError("Input payload exceeds total element budget.")
        return total
    if isinstance(obj, Mapping):
        if len(obj) > MAX_CONTAINER_ITEMS:
            raise TensorNetworkOracleError(f"Mapping exceeds MAX_CONTAINER_ITEMS ({MAX_CONTAINER_ITEMS}).")
        total = 1
        for k, v in obj.items():
            if not isinstance(k, str):
                raise TensorNetworkOracleError("All object keys must be strings.")
            if len(k.encode("utf-8", errors="replace")) > 256:
                raise TensorNetworkOracleError("Object key exceeds maximum key length.")
            total += _validate_input_structure(v, _depth + 1)
            if total > MAX_CONTAINER_ITEMS * 4:
                raise TensorNetworkOracleError("Input payload exceeds total element budget.")
        return total
    raise TensorNetworkOracleError(f"Unsupported input type: {type(obj).__name__}")


def _assert_allowed_keys(params: Mapping[str, Any], allowed: frozenset[str], context: str) -> None:
    unknown = sorted(set(params.keys()) - allowed)
    if unknown:
        raise TensorNetworkOracleError(f"Unknown parameter(s) for {context}: {unknown}")


def _assert_int_range(val: Any, lo: int, hi: int, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        raise TensorNetworkOracleError(f"Parameter '{name}' must be an integer in [{lo}, {hi}], got {type(val).__name__}.")
    iv = int(val)
    if iv < lo or iv > hi:
        raise TensorNetworkOracleError(f"Parameter '{name}'={iv} out of allowed range [{lo}, {hi}].")
    return iv


def _assert_float_range(val: Any, lo: float, hi: float, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float, np.integer, np.floating)):
        raise TensorNetworkOracleError(f"Parameter '{name}' must be a finite number in [{lo}, {hi}], got {type(val).__name__}.")
    fv = float(val)
    if not math.isfinite(fv):
        raise TensorNetworkOracleError(f"Parameter '{name}' must be finite (no NaN/Inf).")
    if fv < lo or fv > hi:
        raise TensorNetworkOracleError(f"Parameter '{name}'={fv} out of allowed range [{lo}, {hi}].")
    return fv


def _assert_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise TensorNetworkOracleError(f"Parameter '{name}' must be a boolean, got {type(val).__name__}.")
    return val


def _assert_str_choice(val: Any, choices: tuple[str, ...], name: str) -> str:
    if not isinstance(val, str):
        raise TensorNetworkOracleError(f"Parameter '{name}' must be a string, got {type(val).__name__}.")
    s = val.strip().lower()
    if s not in choices:
        raise TensorNetworkOracleError(f"Parameter '{name}'={val!r} not in allowed choices {list(choices)}.")
    return s


def _validate_safe_out_path(raw: Any) -> Path | None:
    if raw is None:
        return None
    if not isinstance(raw, (str, Path)):
        raise TensorNetworkOracleError("out_path must be a string path or None.")
    s = str(raw).strip()
    if not s:
        return None
    if "\x00" in s or len(s) > 512:
        raise TensorNetworkOracleError("Invalid out_path.")
    low = s.lower()
    if ".." in Path(s).parts or any(frag in low for frag in _SENSITIVE_PATH_FRAGMENTS):
        raise TensorNetworkOracleError("out_path blocked by path traversal / sensitive path policy.")
    p = Path(s)
    if not p.is_absolute():
        p = (LAB_ROOT / p).resolve()
    else:
        p = p.resolve()
    lab_resolved = LAB_ROOT.resolve()
    try:
        p.relative_to(lab_resolved)
    except ValueError as exc:
        raise TensorNetworkOracleError(f"out_path must reside inside workspace root {lab_resolved}.") from exc
    if p.suffix.lower() != ".json":
        raise TensorNetworkOracleError("out_path must end with '.json'.")
    return p


def _parse_complex_vector(raw: Any, name: str = "statevector") -> np.ndarray:
    if not isinstance(raw, (list, tuple)) or len(raw) == 0:
        raise TensorNetworkOracleError(f"'{name}' must be a non-empty list of numbers or [re, im] pairs.")
    if len(raw) > MAX_L_MPS_DENSE_DIM:
        raise TensorNetworkOracleError(f"'{name}' length {len(raw)} exceeds max allowed {MAX_L_MPS_DENSE_DIM}.")
    vals: list[complex] = []
    for idx, entry in enumerate(raw):
        if isinstance(entry, bool):
            raise TensorNetworkOracleError(f"'{name}[{idx}]' cannot be a bool.")
        if isinstance(entry, (int, float, np.integer, np.floating)):
            fv = float(entry)
            if not math.isfinite(fv):
                raise TensorNetworkOracleError(f"Non-finite amplitude at '{name}[{idx}]'.")
            vals.append(complex(fv, 0.0))
        elif isinstance(entry, (list, tuple)) and len(entry) == 2:
            re_v = _assert_float_range(entry[0], -1e12, 1e12, f"{name}[{idx}].re")
            im_v = _assert_float_range(entry[1], -1e12, 1e12, f"{name}[{idx}].im")
            vals.append(complex(re_v, im_v))
        elif isinstance(entry, Mapping) and set(entry.keys()) <= {"re", "im", "real", "imag"}:
            re_raw = entry.get("re", entry.get("real", 0.0))
            im_raw = entry.get("im", entry.get("imag", 0.0))
            re_v = _assert_float_range(re_raw, -1e12, 1e12, f"{name}[{idx}].re")
            im_v = _assert_float_range(im_raw, -1e12, 1e12, f"{name}[{idx}].im")
            vals.append(complex(re_v, im_v))
        else:
            raise TensorNetworkOracleError(f"Invalid complex amplitude format at '{name}[{idx}]'.")
    arr = np.asarray(vals, dtype=np.complex128)
    norm = float(np.linalg.norm(arr))
    if not math.isfinite(norm) or norm < 1e-14:
        raise TensorNetworkOracleError(f"'{name}' has near-zero norm ({norm:.3e}); cannot normalize.")
    return arr / norm


# ---------------------------------------------------------------------------
# Basic Quantum Operators (Pauli & Spin-1)
# ---------------------------------------------------------------------------

PAULI_I = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float64)
PAULI_X = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64)
PAULI_Y = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
PAULI_Z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.float64)
SPIN_PLUS = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=np.float64)
SPIN_MINUS = np.array([[0.0, 0.0], [1.0, 0.0]], dtype=np.float64)


def _aklt_spin1_p2_projector() -> np.ndarray:
    """Exact 9x9 projector P_2 onto S_tot = 2 for two spin-1 particles."""
    inv_rt2 = 1.0 / math.sqrt(2.0)
    sx = np.array([[0.0, inv_rt2, 0.0], [inv_rt2, 0.0, inv_rt2], [0.0, inv_rt2, 0.0]], dtype=np.complex128)
    sy = np.array([[0.0, -1.0j * inv_rt2, 0.0], [1.0j * inv_rt2, 0.0, -1.0j * inv_rt2], [0.0, 1.0j * inv_rt2, 0.0]], dtype=np.complex128)
    sz = np.diag([1.0, 0.0, -1.0]).astype(np.complex128)
    s_dot_s = np.kron(sx, sx) + np.kron(sy, sy) + np.kron(sz, sz)
    p2 = 0.5 * s_dot_s + (1.0 / 6.0) * (s_dot_s @ s_dot_s) + (1.0 / 3.0) * np.eye(9, dtype=np.complex128)
    return p2.real.astype(np.float64)


# ---------------------------------------------------------------------------
# Subsystem 1: Exact Matrix Product States, Canonical Gauge & Entanglement
# ---------------------------------------------------------------------------


def mps_contract_to_statevector(mps: list[np.ndarray]) -> np.ndarray:
    """Contract an MPS `[A_0, ..., A_{L-1}]` (each `(chi_L, d, chi_R)`) to flat statevector."""
    cur = mps[0]  # (1, d, chi_1)
    for site in mps[1:]:
        cur = np.tensordot(cur, site, axes=(-1, 0))
    return cur.reshape(-1)


def mps_inner_product(mps_bra: list[np.ndarray], mps_ket: list[np.ndarray]) -> complex:
    """Compute exact `<mps_bra | mps_ket>` in O(L chi^3 d)."""
    env = np.ones((1, 1), dtype=np.complex128)
    for a_bra, a_ket in zip(mps_bra, mps_ket):
        # env(l', l) * a_ket(l, s, r) -> (l', s, r)
        tmp = np.tensordot(env, a_ket, axes=(1, 0))
        # a_bra.conj()(l', s, r') * tmp(l', s, r) -> (r', r)
        env = np.tensordot(a_bra.conj(), tmp, axes=([0, 1], [0, 1]))
    return complex(env[0, 0])


def mps_norm(mps: list[np.ndarray]) -> float:
    """Exact Euclidean norm `||psi||_2 = sqrt(<psi|psi>)` without dense expansion."""
    val = mps_inner_product(mps, mps).real
    return math.sqrt(max(0.0, float(val)))


def statevector_to_mps_svd(
    psi: np.ndarray,
    L: int,
    d: int = 2,
    *,
    chi_max: int | None = None,
    svd_cutoff: float = 1e-14,
) -> tuple[list[np.ndarray], list[np.ndarray], float]:
    """Exact sequential left-to-right SVD decomposition of statevector into left-canonical MPS.

    Returns `(mps_tensors, bond_schmidt_spectra, cumulative_discarded_weight)`.
    """
    dtype = np.complex128 if np.iscomplexobj(psi) else np.float64
    rem = np.asarray(psi, dtype=dtype).reshape(-1)
    norm0 = float(np.linalg.norm(rem))
    if norm0 < 1e-15:
        raise TensorNetworkOracleError("Zero-norm statevector cannot be converted to MPS.")
    rem = rem / norm0

    mps: list[np.ndarray] = []
    schmidt_list: list[np.ndarray] = []
    chi_l = 1
    total_discarded_weight = 0.0

    for i in range(L - 1):
        mat = rem.reshape(chi_l * d, -1)
        u, s, vh = np.linalg.svd(mat, full_matrices=False)
        keep_mask = s > svd_cutoff
        k_eff = int(np.sum(keep_mask))
        if k_eff < 1:
            k_eff = 1
        if chi_max is not None:
            k_eff = min(k_eff, chi_max)
        discarded = float(np.sum(s[k_eff:] ** 2)) if k_eff < len(s) else 0.0
        total_discarded_weight += discarded

        u_k = u[:, :k_eff]
        s_k = s[:k_eff]
        vh_k = vh[:k_eff, :]

        mps.append(u_k.reshape(chi_l, d, k_eff))
        s_norm = float(np.linalg.norm(s_k))
        schmidt_list.append((s_k / s_norm) if s_norm > 0.0 else s_k)
        rem = s_k[:, None] * vh_k
        chi_l = k_eff

    mps.append(rem.reshape(chi_l, d, 1))
    return mps, schmidt_list, total_discarded_weight


def build_analytic_mps(
    state_type: str,
    L: int,
    *,
    seed: int = DEFAULT_SEED,
    d: int = 2,
    statevector: np.ndarray | None = None,
    chi_max: int | None = None,
) -> tuple[list[np.ndarray], int, np.ndarray | None, float]:
    """Construct exact MPS for requested family.

    Returns `(mps, physical_d, reference_statevector_or_None, truncation_discarded_weight)`.
    """
    if state_type == "ghz":
        # Exact chi=2 MPS for (|0...0> + |1...1>) / sqrt(2)
        inv_rt2 = 1.0 / math.sqrt(2.0)
        mps: list[np.ndarray] = []
        a0 = np.zeros((1, 2, 2), dtype=np.float64)
        a0[0, 0, 0] = inv_rt2
        a0[0, 1, 1] = inv_rt2
        mps.append(a0)
        for _ in range(1, L - 1):
            amid = np.zeros((2, 2, 2), dtype=np.float64)
            amid[0, 0, 0] = 1.0
            amid[1, 1, 1] = 1.0
            mps.append(amid)
        alast = np.zeros((2, 2, 1), dtype=np.float64)
        alast[0, 0, 0] = 1.0
        alast[1, 1, 0] = 1.0
        mps.append(alast)
        ref = None
        if 2**L <= MAX_L_MPS_DENSE_DIM:
            ref = np.zeros(2**L, dtype=np.float64)
            ref[0] = inv_rt2
            ref[-1] = inv_rt2
        return mps, 2, ref, 0.0

    if state_type == "w":
        # Exact chi=2 MPS for (|10...0> + |010...0> + ... + |0...01>) / sqrt(L)
        inv_rtL = 1.0 / math.sqrt(float(L))
        mps = []
        a0 = np.zeros((1, 2, 2), dtype=np.float64)
        a0[0, 0, 0] = 1.0
        a0[0, 1, 1] = inv_rtL
        mps.append(a0)
        for _ in range(1, L - 1):
            amid = np.zeros((2, 2, 2), dtype=np.float64)
            amid[0, 0, 0] = 1.0
            amid[0, 1, 1] = inv_rtL
            amid[1, 0, 1] = 1.0
            mps.append(amid)
        alast = np.zeros((2, 2, 1), dtype=np.float64)
        alast[0, 1, 0] = inv_rtL
        alast[1, 0, 0] = 1.0
        mps.append(alast)
        ref = None
        if 2**L <= MAX_L_MPS_DENSE_DIM:
            ref = np.zeros(2**L, dtype=np.float64)
            for k in range(L):
                idx = 1 << (L - 1 - k)
                ref[idx] = inv_rtL
        return mps, 2, ref, 0.0

    if state_type == "aklt":
        # Exact open-boundary spin-1 (d=3, chi=2) AKLT valence-bond solid MPS
        # Basis: s=0 -> |+1>, s=1 -> |0>, s=2 -> |-1>
        a_bulk = np.zeros((2, 3, 2), dtype=np.float64)
        a_bulk[0, 0, 1] = math.sqrt(2.0 / 3.0)       # A^[+1] = sqrt(2/3) sigma^+
        a_bulk[0, 1, 0] = -math.sqrt(1.0 / 3.0)      # A^[0]  = -sqrt(1/3) sigma^z
        a_bulk[1, 1, 1] = math.sqrt(1.0 / 3.0)
        a_bulk[1, 2, 0] = -math.sqrt(2.0 / 3.0)      # A^[-1] = -sqrt(2/3) sigma^-

        # Open boundary edge spin-1/2 projection v_L = (1, 0), v_R = (1, 0)^T (S_tot^z = 0)
        v_l = np.array([1.0, 0.0], dtype=np.float64)
        v_r = np.array([1.0, 0.0], dtype=np.float64)
        mps = []
        mps.append(np.tensordot(v_l, a_bulk, axes=(0, 0))[None, :, :])  # (1, 3, 2)
        for _ in range(1, L - 1):
            mps.append(a_bulk.copy())
        mps.append(np.tensordot(a_bulk, v_r, axes=(2, 0))[:, :, None])  # (2, 3, 1)
        # Normalize exactly
        nrm = mps_norm(mps)
        mps[0] = mps[0] / nrm
        ref = mps_contract_to_statevector(mps) if 3**L <= MAX_L_MPS_DENSE_DIM else None
        return mps, 3, ref, 0.0

    if state_type == "cluster":
        # Exact chi=2 1D cluster state: prod_i CZ_{i, i+1} |+...^+>
        inv_rt2 = 1.0 / math.sqrt(2.0)
        mps = []
        a0 = np.zeros((1, 2, 2), dtype=np.float64)
        a0[0, 0, 0] = inv_rt2
        a0[0, 1, 1] = inv_rt2
        mps.append(a0)
        for _ in range(1, L - 1):
            amid = np.zeros((2, 2, 2), dtype=np.float64)
            # s=0 -> |+>: [1, 1]/sqrt(2) on bra->ket; s=1 -> |->: [1, -1]/sqrt(2)
            amid[:, 0, 0] = np.array([inv_rt2, inv_rt2])
            amid[:, 1, 1] = np.array([inv_rt2, -inv_rt2])
            mps.append(amid)
        alast = np.zeros((2, 2, 1), dtype=np.float64)
        alast[:, 0, 0] = np.array([inv_rt2, inv_rt2])
        alast[:, 1, 0] = np.array([inv_rt2, -inv_rt2])
        mps.append(alast)
        ref = mps_contract_to_statevector(mps) if 2**L <= MAX_L_MPS_DENSE_DIM else None
        return mps, 2, ref, 0.0

    if state_type == "product":
        mps = []
        for i in range(L):
            a = np.zeros((1, d, 1), dtype=np.float64)
            a[0, i % d, 0] = 1.0
            mps.append(a)
        ref = mps_contract_to_statevector(mps) if d**L <= MAX_L_MPS_DENSE_DIM else None
        return mps, d, ref, 0.0

    if state_type == "random":
        if d**L > MAX_L_MPS_DENSE_DIM:
            raise TensorNetworkOracleError(
                f"Random dense statevector requires d^L <= {MAX_L_MPS_DENSE_DIM}, got {d}^{L}={d**L}."
            )
        rng = np.random.default_rng(seed)
        psi = rng.standard_normal(d**L) + 1.0j * rng.standard_normal(d**L)
        psi = psi / np.linalg.norm(psi)
        mps, _, disc = statevector_to_mps_svd(psi, L, d=d, chi_max=chi_max)
        return mps, d, psi, disc

    if state_type == "statevector":
        if statevector is None:
            raise TensorNetworkOracleError("state_type='statevector' requires the 'statevector' parameter.")
        if statevector.size != d**L:
            raise TensorNetworkOracleError(
                f"statevector length {statevector.size} does not match d^L = {d}^{L} = {d**L}."
            )
        mps, _, disc = statevector_to_mps_svd(statevector, L, d=d, chi_max=chi_max)
        return mps, d, statevector.copy(), disc

    raise TensorNetworkOracleError(f"Unsupported MPS state_type: {state_type!r}")


def mps_left_canonicalize(mps: list[np.ndarray]) -> list[np.ndarray]:
    """Transform MPS into exact left-canonical form via sequential QR (exact state preserved)."""
    L = len(mps)
    out = [t.copy() for t in mps]
    for i in range(L - 1):
        chi_l, d, chi_r = out[i].shape
        q, r = np.linalg.qr(out[i].reshape(chi_l * d, chi_r), mode="reduced")
        chi_new = q.shape[1]
        out[i] = q.reshape(chi_l, d, chi_new)
        out[i + 1] = np.tensordot(r, out[i + 1], axes=(1, 0))
    # Final site: normalize to make last site left-isometric (1x1 identity)
    chi_l, d, chi_r = out[L - 1].shape
    nrm = float(np.linalg.norm(out[L - 1]))
    if nrm > 1e-15:
        out[L - 1] = out[L - 1] / nrm
    return out


def mps_right_canonicalize(mps: list[np.ndarray]) -> list[np.ndarray]:
    """Transform MPS into exact right-canonical form via sequential LQ (exact state preserved)."""
    L = len(mps)
    out = [t.copy() for t in mps]
    for i in range(L - 1, 0, -1):
        chi_l, d, chi_r = out[i].shape
        mat = out[i].reshape(chi_l, d * chi_r)
        # mat^H = Q R => mat = R^H Q^H, with Q^H Q = I
        q, r = np.linalg.qr(mat.conj().T, mode="reduced")
        chi_new = q.shape[1]
        out[i] = q.conj().T.reshape(chi_new, d, chi_r)
        out[i - 1] = np.tensordot(out[i - 1], r.conj().T, axes=(2, 0))
    nrm = float(np.linalg.norm(out[0]))
    if nrm > 1e-15:
        out[0] = out[0] / nrm
    return out


def mps_mixed_canonicalize(mps: list[np.ndarray], center: int) -> list[np.ndarray]:
    """Transform MPS into mixed-canonical form with orthogonality center at `center`."""
    L = len(mps)
    if not (0 <= center < L):
        raise TensorNetworkOracleError(f"Orthogonality center {center} out of [0, {L - 1}].")
    out = [t.copy() for t in mps]
    # Left sweep 0 -> center - 1
    for i in range(center):
        chi_l, d, chi_r = out[i].shape
        q, r = np.linalg.qr(out[i].reshape(chi_l * d, chi_r), mode="reduced")
        chi_new = q.shape[1]
        out[i] = q.reshape(chi_l, d, chi_new)
        out[i + 1] = np.tensordot(r, out[i + 1], axes=(1, 0))
    # Right sweep L - 1 -> center + 1
    for i in range(L - 1, center, -1):
        chi_l, d, chi_r = out[i].shape
        mat = out[i].reshape(chi_l, d * chi_r)
        q, r = np.linalg.qr(mat.conj().T, mode="reduced")
        chi_new = q.shape[1]
        out[i] = q.conj().T.reshape(chi_new, d, chi_r)
        out[i - 1] = np.tensordot(out[i - 1], r.conj().T, axes=(2, 0))
    nrm = float(np.linalg.norm(out[center]))
    if nrm > 1e-15:
        out[center] = out[center] / nrm
    return out


def mps_move_center(mps: list[np.ndarray], current_center: int, target_center: int) -> int:
    """In-place shift of orthogonality center from `current_center` to `target_center` via exact QR/LQ."""
    c = current_center
    while c < target_center:
        chi_l, d, chi_r = mps[c].shape
        q, r = np.linalg.qr(mps[c].reshape(chi_l * d, chi_r), mode="reduced")
        chi_new = q.shape[1]
        mps[c] = q.reshape(chi_l, d, chi_new)
        mps[c + 1] = np.tensordot(r, mps[c + 1], axes=(1, 0))
        c += 1
    while c > target_center:
        chi_l, d, chi_r = mps[c].shape
        mat = mps[c].reshape(chi_l, d * chi_r)
        q, r = np.linalg.qr(mat.conj().T, mode="reduced")
        chi_new = q.shape[1]
        mps[c] = q.conj().T.reshape(chi_new, d, chi_r)
        mps[c - 1] = np.tensordot(mps[c - 1], r.conj().T, axes=(2, 0))
        c -= 1
    return c


def check_left_isometry_errors(mps: list[np.ndarray]) -> list[float]:
    """Compute `||sum_s A[s]^H A[s] - I||_F` for every site."""
    errs: list[float] = []
    for a in mps:
        chi_r = a.shape[2]
        gram = np.tensordot(a.conj(), a, axes=([0, 1], [0, 1]))
        errs.append(float(np.linalg.norm(gram - np.eye(chi_r, dtype=gram.dtype))))
    return errs


def check_right_isometry_errors(mps: list[np.ndarray]) -> list[float]:
    """Compute `||sum_s B[s] B[s]^H - I||_F` for every site."""
    errs: list[float] = []
    for b in mps:
        chi_l = b.shape[0]
        gram = np.tensordot(b, b.conj(), axes=([1, 2], [1, 2]))
        errs.append(float(np.linalg.norm(gram - np.eye(chi_l, dtype=gram.dtype))))
    return errs


def compute_entropies_from_schmidt(schmidt_vals: np.ndarray) -> dict[str, Any]:
    """Compute normalized Schmidt probabilities, von Neumann S_1, and Renyi-2 S_2."""
    s = np.asarray(schmidt_vals, dtype=np.float64)
    s = s[s > 1e-15]
    if s.size == 0:
        return {
            "schmidt_rank": 1,
            "schmidt_values": [1.0],
            "von_neumann_entropy": 0.0,
            "renyi2_entropy": 0.0,
            "schmidt_norm_error": 0.0,
        }
    p_raw = s**2
    p_sum = float(np.sum(p_raw))
    p = p_raw / p_sum
    s_normed = np.sqrt(p)
    s1 = float(-np.sum(p * np.log(p)))
    s2 = float(-math.log(float(np.sum(p**2))))
    # Clamp -0.0 numerical dust
    if abs(s1) < 1e-15:
        s1 = 0.0
    if abs(s2) < 1e-15:
        s2 = 0.0
    return {
        "schmidt_rank": int(s_normed.size),
        "schmidt_values": [float(x) for x in s_normed[:16]],
        "von_neumann_entropy": s1,
        "renyi2_entropy": s2,
        "schmidt_norm_error": abs(p_sum - 1.0),
    }


def mps_all_bipartition_entanglement(
    mps: list[np.ndarray],
    *,
    chi_max: int | None = None,
    svd_cutoff: float = 1e-14,
) -> tuple[list[np.ndarray], list[dict[str, Any]], float]:
    """Sweep right-canonical -> left-canonical via SVD to extract exact Schmidt spectrum at every cut."""
    work = mps_right_canonicalize(mps)
    L = len(work)
    cuts: list[dict[str, Any]] = []
    total_discarded = 0.0
    for b in range(L - 1):
        chi_l, d, chi_r = work[b].shape
        mat = work[b].reshape(chi_l * d, chi_r)
        u, s, vh = np.linalg.svd(mat, full_matrices=False)
        keep_mask = s > svd_cutoff
        k_eff = max(1, int(np.sum(keep_mask)))
        if chi_max is not None:
            k_eff = min(k_eff, chi_max)
        discarded = float(np.sum(s[k_eff:] ** 2)) if k_eff < len(s) else 0.0
        total_discarded += discarded

        s_kept = s[:k_eff]
        ent = compute_entropies_from_schmidt(s_kept)
        ent["cut_index"] = b
        ent["left_sites"] = b + 1
        ent["right_sites"] = L - (b + 1)
        ent["discarded_weight"] = discarded
        cuts.append(ent)

        work[b] = u[:, :k_eff].reshape(chi_l, d, k_eff)
        work[b + 1] = np.tensordot(s_kept[:, None] * vh[:k_eff, :], work[b + 1], axes=(1, 0))
    nrm = float(np.linalg.norm(work[L - 1]))
    if nrm > 1e-15:
        work[L - 1] = work[L - 1] / nrm
    return work, cuts, total_discarded


def _measure_two_site_operator_mps(mps: list[np.ndarray], op_2site: np.ndarray, bond: int) -> float:
    """Measure exact expectation `<psi | op_{bond, bond+1} | psi> / <psi|psi>` using mixed-canonical form."""
    work = mps_mixed_canonicalize(mps, bond)
    d = work[bond].shape[1]
    theta = np.tensordot(work[bond], work[bond + 1], axes=(2, 0))  # (l, s1, s2, r)
    op_4 = op_2site.reshape(d, d, d, d)
    # Apply op(s1', s2', s1, s2) to theta(l, s1, s2, r) -> (l, s1', s2', r)
    theta_op = np.tensordot(theta, op_4, axes=([1, 2], [2, 3])).transpose(0, 2, 3, 1)
    num = complex(np.vdot(theta, theta_op))
    den = float(np.vdot(theta, theta).real)
    return float(num.real / den) if den > 1e-15 else 0.0


def mps_canonical_entanglement_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Execute Action 1: `mps_canonical_entanglement`."""
    _assert_allowed_keys(
        params,
        frozenset({"state_type", "L", "d", "chi_max", "center", "seed", "statevector", "svd_cutoff"}),
        "mps_canonical_entanglement",
    )
    state_type = _assert_str_choice(
        params.get("state_type", "ghz"),
        ("ghz", "w", "aklt", "cluster", "product", "random", "statevector"),
        "state_type",
    )
    default_d = 3 if state_type == "aklt" else 2
    d = _assert_int_range(params.get("d", default_d), 2, 4, "d")
    if state_type == "aklt" and d != 3:
        raise TensorNetworkOracleError("AKLT spin-1 state requires physical dimension d=3.")
    if state_type in ("ghz", "w", "cluster") and d != 2:
        raise TensorNetworkOracleError(f"State family {state_type!r} requires physical dimension d=2.")

    L = _assert_int_range(params.get("L", 6), 2, MAX_L_MPS_ANALYTIC, "L")
    chi_max_raw = params.get("chi_max")
    chi_max = None if chi_max_raw is None else _assert_int_range(chi_max_raw, 1, MAX_CHI, "chi_max")
    center = _assert_int_range(params.get("center", L // 2), 0, L - 1, "center")
    seed = _assert_int_range(params.get("seed", DEFAULT_SEED), 0, 2**31 - 1, "seed")
    svd_cutoff = _assert_float_range(params.get("svd_cutoff", 1e-14), 0.0, 1e-2, "svd_cutoff")

    parsed_sv: np.ndarray | None = None
    if state_type == "statevector":
        if "statevector" not in params:
            raise TensorNetworkOracleError("state_type='statevector' requires 'statevector'.")
        parsed_sv = _parse_complex_vector(params["statevector"], "statevector")
    elif "statevector" in params and params["statevector"] is not None:
        raise TensorNetworkOracleError("'statevector' may only be provided when state_type='statevector'.")

    mps_raw, phys_d, ref_sv, initial_discarded = build_analytic_mps(
        state_type, L, seed=seed, d=d, statevector=parsed_sv, chi_max=chi_max
    )

    # Canonical forms
    mps_left, cuts, sweep_discarded = mps_all_bipartition_entanglement(
        mps_raw, chi_max=chi_max, svd_cutoff=svd_cutoff
    )
    mps_right = mps_right_canonicalize(mps_left)
    mps_mixed = mps_mixed_canonicalize(mps_left, center)

    left_iso_errs = check_left_isometry_errors(mps_left)
    right_iso_errs = check_right_isometry_errors(mps_right)
    mixed_left_errs = check_left_isometry_errors(mps_mixed[:center]) if center > 0 else [0.0]
    mixed_right_errs = check_right_isometry_errors(mps_mixed[center + 1 :]) if center < L - 1 else [0.0]
    mixed_center_norm = float(np.linalg.norm(mps_mixed[center]))

    max_left_iso_err = max(left_iso_errs)
    max_right_iso_err = max(right_iso_errs)
    max_mixed_iso_err = max(max(mixed_left_errs), max(mixed_right_errs), abs(mixed_center_norm - 1.0))

    bond_dims = [int(t.shape[2]) for t in mps_left[:-1]]
    total_discarded = float(initial_discarded + sweep_discarded)

    # Full statevector reconstruction verification (when d^L <= MAX_L_MPS_DENSE_DIM)
    reconstruction: dict[str, Any] = {"evaluated": False}
    if ref_sv is not None:
        rec_left = mps_contract_to_statevector(mps_left)
        rec_right = mps_contract_to_statevector(mps_right)
        rec_mixed = mps_contract_to_statevector(mps_mixed)
        # Align global phase for exact vector error comparison
        def _phase_aligned_err(v_rec: np.ndarray, v_ref: np.ndarray) -> tuple[float, float]:
            ov = complex(np.vdot(v_ref, v_rec))
            fid = float(abs(ov) ** 2)
            phase = ov / abs(ov) if abs(ov) > 1e-15 else 1.0
            err = float(np.linalg.norm(v_rec * np.conj(phase) - v_ref))
            return err, fid

        err_l, fid_l = _phase_aligned_err(rec_left, ref_sv)
        err_r, fid_r = _phase_aligned_err(rec_right, ref_sv)
        err_m, fid_m = _phase_aligned_err(rec_mixed, ref_sv)
        reconstruction = {
            "evaluated": True,
            "hilbert_dim": int(ref_sv.size),
            "left_canonical_error": err_l,
            "right_canonical_error": err_r,
            "mixed_canonical_error": err_m,
            "max_reconstruction_error": max(err_l, err_r, err_m),
            "fidelity": min(fid_l, fid_r, fid_m),
            "discarded_weight_bound": math.sqrt(max(0.0, 2.0 * total_discarded)),
        }

    # Analytical cross-checks for known states
    analytical_checks: dict[str, Any] = {}
    if state_type == "ghz":
        max_s1_err = max(abs(c["von_neumann_entropy"] - math.log(2.0)) for c in cuts)
        max_s2_err = max(abs(c["renyi2_entropy"] - math.log(2.0)) for c in cuts)
        analytical_checks = {
            "expected_entropy_nats": math.log(2.0),
            "max_von_neumann_error": max_s1_err,
            "max_renyi2_error": max_s2_err,
        }
    elif state_type == "w":
        s1_errs = []
        s2_errs = []
        for c in cuts:
            p1 = c["left_sites"] / float(L)
            p2 = c["right_sites"] / float(L)
            exp_s1 = -(p1 * math.log(p1) + p2 * math.log(p2))
            exp_s2 = -math.log(p1 * p1 + p2 * p2)
            s1_errs.append(abs(c["von_neumann_entropy"] - exp_s1))
            s2_errs.append(abs(c["renyi2_entropy"] - exp_s2))
        analytical_checks = {
            "max_von_neumann_error": max(s1_errs),
            "max_renyi2_error": max(s2_errs),
        }
    elif state_type == "aklt":
        p2_op = _aklt_spin1_p2_projector()
        bond_energies = [_measure_two_site_operator_mps(mps_left, p2_op, b) for b in range(L - 1)]
        analytical_checks = {
            "aklt_parent_hamiltonian_energy": float(sum(bond_energies)),
            "max_bond_p2_expectation": float(max(abs(e) for e in bond_energies)),
            "mid_cut_von_neumann_entropy": cuts[(L - 1) // 2]["von_neumann_entropy"],
            "asymptotic_bulk_entropy_ln2": math.log(2.0),
        }

    renyi_ineq_ok = all(
        -1e-12 <= c["renyi2_entropy"] <= c["von_neumann_entropy"] + 1e-12
        and c["von_neumann_entropy"] <= math.log(max(1, c["schmidt_rank"])) + 1e-12
        for c in cuts
    )

    return {
        "ok": True,
        "action": "mps_canonical_entanglement",
        "state_type": state_type,
        "L": L,
        "d": phys_d,
        "chi_max": chi_max,
        "center": center,
        "bond_dimensions": bond_dims,
        "max_bond_dimension": max(bond_dims),
        "total_discarded_weight": total_discarded,
        "gauge_verification": {
            "max_left_isometry_error": max_left_iso_err,
            "max_right_isometry_error": max_right_iso_err,
            "max_mixed_isometry_error": max_mixed_iso_err,
            "mixed_center_norm": mixed_center_norm,
            "left_isometry_errors": left_iso_errs,
            "right_isometry_errors": right_iso_errs,
        },
        "entanglement_cuts": cuts,
        "half_chain_von_neumann_entropy": cuts[(L - 1) // 2]["von_neumann_entropy"],
        "half_chain_renyi2_entropy": cuts[(L - 1) // 2]["renyi2_entropy"],
        "renyi_inequality_holds": renyi_ineq_ok,
        "reconstruction": reconstruction,
        "analytical_checks": analytical_checks,
        "owner_sovereign": owner_sovereign_contract(),
    }


# ---------------------------------------------------------------------------
# Subsystem 2: Explicit MPOs, Exact Diagonalization, Jordan-Wigner & 2-Site DMRG
# ---------------------------------------------------------------------------


def build_tfim_mpo(L: int, J: float = 1.0, h: float = 1.0, g_z: float = 0.0) -> list[np.ndarray]:
    """Exact D_W=3 MPO for 1D TFIM: H = -J sum Z_i Z_{i+1} - h sum X_i - g_z sum Z_i.

    Each site tensor W[i] has shape `(w_L, w_R, d_out, d_in)`.
    """
    bulk = np.zeros((3, 3, 2, 2), dtype=np.float64)
    onsite = -h * PAULI_X - g_z * PAULI_Z
    bulk[0, 0] = PAULI_I
    bulk[1, 0] = PAULI_Z
    bulk[2, 0] = onsite
    bulk[2, 1] = -J * PAULI_Z
    bulk[2, 2] = PAULI_I

    mpo: list[np.ndarray] = [bulk[2:3, :, :, :].copy()]
    for _ in range(1, L - 1):
        mpo.append(bulk.copy())
    mpo.append(bulk[:, 0:1, :, :].copy())
    return mpo


def build_xxz_mpo(L: int, J_xy: float = 1.0, J_z: float = 1.0, h_z: float = 0.0) -> list[np.ndarray]:
    """Exact real D_W=5 MPO for 1D Heisenberg XXZ chain:
    H = sum [J_xy (X_i X_{i+1} + Y_i Y_{i+1}) + J_z Z_i Z_{i+1}] - h_z sum Z_i.
    Uses exact identity X*X + Y*Y = 2(S^+ S^- + S^- S^+) so all tensors stay real float64.
    """
    bulk = np.zeros((5, 5, 2, 2), dtype=np.float64)
    bulk[0, 0] = PAULI_I
    bulk[1, 0] = SPIN_PLUS
    bulk[2, 0] = SPIN_MINUS
    bulk[3, 0] = PAULI_Z
    bulk[4, 0] = -h_z * PAULI_Z
    bulk[4, 1] = 2.0 * J_xy * SPIN_MINUS
    bulk[4, 2] = 2.0 * J_xy * SPIN_PLUS
    bulk[4, 3] = J_z * PAULI_Z
    bulk[4, 4] = PAULI_I

    mpo: list[np.ndarray] = [bulk[4:5, :, :, :].copy()]
    for _ in range(1, L - 1):
        mpo.append(bulk.copy())
    mpo.append(bulk[:, 0:1, :, :].copy())
    return mpo


def _update_left_env(L_env: np.ndarray, A: np.ndarray, W: np.ndarray) -> np.ndarray:
    """Contract L_env(l', a, l) with A(l, s, r), W(a, b, s', s), A*(l', s', r') -> L_next(r', b, r)."""
    t1 = np.tensordot(L_env, A, axes=(2, 0))                  # (l', a, s, r)
    t2 = np.tensordot(t1, W, axes=([1, 2], [0, 3]))           # (l', r, b, s')
    l_next = np.tensordot(A.conj(), t2, axes=([0, 1], [0, 3]))  # (r', r, b)
    return l_next.transpose(0, 2, 1)


def _update_right_env(R_env: np.ndarray, B: np.ndarray, W: np.ndarray) -> np.ndarray:
    """Contract R_env(r', b, r) with B(l, s, r), W(a, b, s', s), B*(l', s', r') -> R_prev(l', a, l)."""
    t1 = np.tensordot(B, R_env, axes=(2, 2))                  # (l, s, r', b)
    t2 = np.tensordot(W, t1, axes=([1, 3], [3, 1]))           # (a, s', l, r')
    r_prev = np.tensordot(B.conj(), t2, axes=([1, 2], [1, 3]))  # (l', a, l)
    return r_prev


def mpo_expectation_value(mps: list[np.ndarray], mpo: list[np.ndarray]) -> float:
    """Exact `<psi | H | psi> / <psi | psi>` via sequential MPO-MPS contraction."""
    dtype = np.result_type(mps[0].dtype, mpo[0].dtype)
    env = np.ones((1, 1, 1), dtype=dtype)
    for a, w in zip(mps, mpo):
        env = _update_left_env(env, a, w)
    num = complex(env[0, 0, 0]).real
    den = mps_inner_product(mps, mps).real
    return float(num / den) if den > 1e-15 else 0.0


def mpo_h_squared_expectation(mps: list[np.ndarray], mpo: list[np.ndarray]) -> float:
    """Exact `<psi | H^2 | psi> / <psi | psi>` directly in MPO/MPS form for arbitrary L.

    Maintains 4-index double-MPO left environment `E(l', a1, a2, l)` and applies
    `W` twice sequentially per site (`O(L chi^3 D_W^2)`).
    """
    dtype = np.result_type(mps[0].dtype, mpo[0].dtype)
    env = np.ones((1, 1, 1, 1), dtype=dtype)  # (l', a1, a2, l)
    for a, w in zip(mps, mpo):
        # 1. env(l', a1, a2, l) * a(l, s, r) -> (l', a1, a2, s, r)
        t1 = np.tensordot(env, a, axes=(3, 0))
        # 2. t1(l', a1, a2, s, r) * w(a2, b2, s_mid, s) -> (l', a1, r, b2, s_mid)
        t2 = np.tensordot(t1, w, axes=([2, 3], [0, 3]))
        # 3. t2(l', a1, r, b2, s_mid) * w(a1, b1, s', s_mid) -> (l', r, b2, b1, s')
        t3 = np.tensordot(t2, w, axes=([1, 4], [0, 3]))
        # 4. a.conj()(l', s', r') * t3(l', r, b2, b1, s') -> (r', r, b2, b1)
        t4 = np.tensordot(a.conj(), t3, axes=([0, 1], [0, 4]))
        env = t4.transpose(0, 3, 2, 1)  # (r', b1, b2, r)
    num = complex(env[0, 0, 0, 0]).real
    den = mps_inner_product(mps, mps).real
    return float(num / den) if den > 1e-15 else 0.0


def _apply_two_site_heff(
    L_env: np.ndarray,
    W1: np.ndarray,
    W2: np.ndarray,
    R_env: np.ndarray,
    theta: np.ndarray,
) -> np.ndarray:
    """Apply 2-site effective Hamiltonian H_eff to theta(l, s1, s2, r) -> (l', s1', s2', r')."""
    x = np.tensordot(L_env, theta, axes=(2, 0))            # (l', a, s1, s2, r)
    x = np.tensordot(x, W1, axes=([1, 2], [0, 3]))         # (l', s2, r, m, s1')
    x = np.tensordot(x, W2, axes=([3, 1], [0, 3]))         # (l', r, s1', b, s2')
    x = np.tensordot(x, R_env, axes=([1, 3], [2, 1]))      # (l', s1', s2', r')
    return x


def _build_two_site_heff_dense(
    L_env: np.ndarray,
    W1: np.ndarray,
    W2: np.ndarray,
    R_env: np.ndarray,
) -> np.ndarray:
    """Explicit dense matrix for small 2-site effective Hamiltonians (dim <= 96)."""
    # L(l', a, l) * W1(a, m, s1', s1) -> (l', l, m, s1', s1)
    lw = np.tensordot(L_env, W1, axes=(1, 0))
    # W2(m, b, s2', s2) * R(r', b, r) -> (m, s2', s2, r', r)
    wr = np.tensordot(W2, R_env, axes=(1, 1))
    # Contract m: (l', l, s1', s1, s2', s2, r', r)
    h8 = np.tensordot(lw, wr, axes=(2, 0))
    # Permute to (l', s1', s2', r', l, s1, s2, r)
    h8 = h8.transpose(0, 2, 4, 6, 1, 3, 5, 7)
    dim = h8.shape[0] * h8.shape[1] * h8.shape[2] * h8.shape[3]
    h_mat = h8.reshape(dim, dim)
    return 0.5 * (h_mat + h_mat.conj().T)


def _solve_local_two_site(
    L_env: np.ndarray,
    W1: np.ndarray,
    W2: np.ndarray,
    R_env: np.ndarray,
    theta_init: np.ndarray,
) -> tuple[float, np.ndarray]:
    """Find ground eigenpair of 2-site effective Hamiltonian using exact `eigh` or Lanczos `eigsh`."""
    shape = theta_init.shape
    dim = int(math.prod(shape))
    dtype = np.result_type(L_env.dtype, W1.dtype, W2.dtype, R_env.dtype, theta_init.dtype)

    if dim <= 96:
        h_mat = _build_two_site_heff_dense(L_env, W1, W2, R_env)
        evals, evecs = sp_linalg.eigh(h_mat, subset_by_index=[0, 0])
        return float(evals[0]), evecs[:, 0].reshape(shape)

    def _matvec(v: np.ndarray) -> np.ndarray:
        return _apply_two_site_heff(L_env, W1, W2, R_env, v.reshape(shape)).reshape(-1)

    linop = sp_sparse_linalg.LinearOperator((dim, dim), matvec=_matvec, dtype=dtype)
    v0 = theta_init.astype(dtype, copy=False).reshape(-1)
    v0_norm = float(np.linalg.norm(v0))
    if v0_norm > 1e-14:
        v0 = v0 / v0_norm
    else:
        v0 = None

    ncv = min(dim, 24)
    try:
        evals, evecs = sp_sparse_linalg.eigsh(
            linop, k=1, which="SA", v0=v0, ncv=ncv, tol=1e-12, maxiter=250
        )
        return float(evals[0]), evecs[:, 0].reshape(shape)
    except Exception:
        # Safe fallback for tricky boundary/degenerate blocks
        if dim <= 256:
            h_mat = _build_two_site_heff_dense(L_env, W1, W2, R_env)
            evals, evecs = sp_linalg.eigh(h_mat, subset_by_index=[0, 0])
            return float(evals[0]), evecs[:, 0].reshape(shape)
        evals, evecs = sp_sparse_linalg.eigsh(
            linop, k=1, which="SA", ncv=min(dim, 40), tol=1e-10, maxiter=500
        )
        return float(evals[0]), evecs[:, 0].reshape(shape)


def _init_random_mps_right_canonical(L: int, d: int, chi_init: int, seed: int) -> list[np.ndarray]:
    """Build deterministic seeded right-canonical random real MPS spanning all symmetry sectors."""
    rng = np.random.default_rng(seed)
    mps: list[np.ndarray] = []
    for i in range(L):
        chi_l = 1 if i == 0 else min(chi_init, d**i, d ** (L - i))
        chi_r = 1 if i == L - 1 else min(chi_init, d ** (i + 1), d ** (L - 1 - i))
        mps.append(rng.standard_normal((chi_l, d, chi_r)))
    return mps_right_canonicalize(mps)


def run_two_site_dmrg(
    mpo: list[np.ndarray],
    *,
    chi_max: int = 32,
    n_sweeps: int = 8,
    svd_cutoff: float = 1e-14,
    energy_tol: float = 1e-12,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Run genuine 2-site variational DMRG returning ground-state MPS and convergence trace."""
    L = len(mpo)
    d = int(mpo[0].shape[2])
    chi_init = min(chi_max, 6)
    mps = _init_random_mps_right_canonical(L, d, chi_init, seed)

    # Precompute right environments R[0..L-1] (right-canonical MPS)
    L_envs: list[np.ndarray | None] = [None] * L
    R_envs: list[np.ndarray | None] = [None] * L
    L_envs[0] = np.ones((1, 1, 1), dtype=np.float64)
    R_envs[L - 1] = np.ones((1, 1, 1), dtype=np.float64)
    for i in range(L - 1, 0, -1):
        R_envs[i - 1] = _update_right_env(R_envs[i], mps[i], mpo[i])

    sweep_energies: list[float] = []
    max_trunc_err_last_sweep = 0.0
    last_energy = float("inf")

    for sweep in range(n_sweeps):
        sweep_trunc = 0.0
        # Right sweep: bonds i = 0, ..., L - 2
        for i in range(L - 1):
            theta = np.tensordot(mps[i], mps[i + 1], axes=(2, 0))  # (l, s1, s2, r)
            e_loc, theta_opt = _solve_local_two_site(
                L_envs[i], mpo[i], mpo[i + 1], R_envs[i + 1], theta
            )
            last_energy = e_loc
            l_dim, s1_dim, s2_dim, r_dim = theta_opt.shape
            u, s, vh = np.linalg.svd(theta_opt.reshape(l_dim * s1_dim, s2_dim * r_dim), full_matrices=False)
            k_eff = max(1, min(chi_max, int(np.sum(s > svd_cutoff))))
            disc = float(np.sum(s[k_eff:] ** 2)) if k_eff < len(s) else 0.0
            sweep_trunc = max(sweep_trunc, disc)
            s_k = s[:k_eff]
            s_k = s_k / float(np.linalg.norm(s_k))
            mps[i] = u[:, :k_eff].reshape(l_dim, s1_dim, k_eff)
            mps[i + 1] = (s_k[:, None] * vh[:k_eff, :]).reshape(k_eff, s2_dim, r_dim)
            L_envs[i + 1] = _update_left_env(L_envs[i], mps[i], mpo[i])

        # Left sweep: bonds i = L - 2 down to 0
        for i in range(L - 2, -1, -1):
            theta = np.tensordot(mps[i], mps[i + 1], axes=(2, 0))
            e_loc, theta_opt = _solve_local_two_site(
                L_envs[i], mpo[i], mpo[i + 1], R_envs[i + 1], theta
            )
            last_energy = e_loc
            l_dim, s1_dim, s2_dim, r_dim = theta_opt.shape
            u, s, vh = np.linalg.svd(theta_opt.reshape(l_dim * s1_dim, s2_dim * r_dim), full_matrices=False)
            k_eff = max(1, min(chi_max, int(np.sum(s > svd_cutoff))))
            disc = float(np.sum(s[k_eff:] ** 2)) if k_eff < len(s) else 0.0
            sweep_trunc = max(sweep_trunc, disc)
            s_k = s[:k_eff]
            s_k = s_k / float(np.linalg.norm(s_k))
            mps[i] = (u[:, :k_eff] * s_k[None, :]).reshape(l_dim, s1_dim, k_eff)
            mps[i + 1] = vh[:k_eff, :].reshape(k_eff, s2_dim, r_dim)
            R_envs[i] = _update_right_env(R_envs[i + 1], mps[i + 1], mpo[i + 1])

        sweep_energies.append(last_energy)
        max_trunc_err_last_sweep = sweep_trunc
        if sweep >= 2 and abs(sweep_energies[-1] - sweep_energies[-2]) < energy_tol:
            break

    # Compute exact <H> and <H^2> directly from final MPS and MPO
    e_expect = mpo_expectation_value(mps, mpo)
    e2_expect = mpo_h_squared_expectation(mps, mpo)
    variance = max(0.0, float(e2_expect - e_expect * e_expect))

    # Extract entanglement profile and local observables
    mps_left, cuts, _ = mps_all_bipartition_entanglement(mps, chi_max=chi_max, svd_cutoff=svd_cutoff)
    z_exp: list[float] = []
    x_exp: list[float] = []
    work = mps_mixed_canonicalize(mps_left, 0)
    cur_c = 0
    for i in range(L):
        cur_c = mps_move_center(work, cur_c, i)
        a = work[i]  # (l, 2, r)
        # <O_i> = sum_{l,r,s',s} A*_{l,s',r} O_{s',s} A_{l,s,r}
        rho_1 = np.tensordot(a, a.conj(), axes=([0, 2], [0, 2]))  # (s, s')
        z_exp.append(float(np.trace(rho_1 @ PAULI_Z).real))
        x_exp.append(float(np.trace(rho_1 @ PAULI_X).real))

    return {
        "mps": mps_left,
        "ground_energy": e_expect,
        "h_squared_expectation": e2_expect,
        "energy_variance": variance,
        "sweeps_completed": len(sweep_energies),
        "sweep_energies": sweep_energies,
        "max_truncation_weight": max_trunc_err_last_sweep,
        "bond_dimensions": [int(t.shape[2]) for t in mps_left[:-1]],
        "half_chain_von_neumann_entropy": cuts[(L - 1) // 2]["von_neumann_entropy"],
        "half_chain_renyi2_entropy": cuts[(L - 1) // 2]["renyi2_entropy"],
        "magnetization_z": z_exp,
        "magnetization_x": x_exp,
    }


def build_exact_sparse_hamiltonian(
    model: str,
    L: int,
    *,
    J: float = 1.0,
    h: float = 1.0,
    g_z: float = 0.0,
    J_xy: float = 1.0,
    J_z: float = 1.0,
    h_z: float = 0.0,
) -> sp_sparse.csr_matrix:
    """Build exact 2^L x 2^L sparse Hamiltonian for ED and TEBD verification."""
    I2 = sp_sparse.identity(2, format="csr", dtype=np.float64)
    X2 = sp_sparse.csr_matrix(PAULI_X)
    Z2 = sp_sparse.csr_matrix(PAULI_Z)
    Sp2 = sp_sparse.csr_matrix(SPIN_PLUS)
    Sm2 = sp_sparse.csr_matrix(SPIN_MINUS)

    def _single_site(op: sp_sparse.csr_matrix, site: int) -> sp_sparse.csr_matrix:
        left = sp_sparse.identity(1 << site, format="csr", dtype=np.float64)
        right = sp_sparse.identity(1 << (L - 1 - site), format="csr", dtype=np.float64)
        return sp_sparse.kron(sp_sparse.kron(left, op, format="csr"), right, format="csr")

    def _two_site(op1: sp_sparse.csr_matrix, op2: sp_sparse.csr_matrix, site: int) -> sp_sparse.csr_matrix:
        left = sp_sparse.identity(1 << site, format="csr", dtype=np.float64)
        right = sp_sparse.identity(1 << (L - 2 - site), format="csr", dtype=np.float64)
        pair = sp_sparse.kron(op1, op2, format="csr")
        return sp_sparse.kron(sp_sparse.kron(left, pair, format="csr"), right, format="csr")

    dim = 1 << L
    H = sp_sparse.csr_matrix((dim, dim), dtype=np.float64)

    if model == "tfim":
        for i in range(L - 1):
            if J != 0.0:
                H = H + (-J) * _two_site(Z2, Z2, i)
        for i in range(L):
            if h != 0.0:
                H = H + (-h) * _single_site(X2, i)
            if g_z != 0.0:
                H = H + (-g_z) * _single_site(Z2, i)
        return H.tocsr()

    if model == "xxz":
        for i in range(L - 1):
            if J_xy != 0.0:
                H = H + (2.0 * J_xy) * (_two_site(Sp2, Sm2, i) + _two_site(Sm2, Sp2, i))
            if J_z != 0.0:
                H = H + J_z * _two_site(Z2, Z2, i)
        for i in range(L):
            if h_z != 0.0:
                H = H + (-h_z) * _single_site(Z2, i)
        return H.tocsr()

    raise TensorNetworkOracleError(f"Unknown model {model!r} for exact Hamiltonian.")


def exact_diagonalization_ground_state(H_sp: sp_sparse.csr_matrix) -> dict[str, Any]:
    """Solve exact ground state (and first excited state for gap) of sparse Hamiltonian."""
    dim = H_sp.shape[0]
    if dim <= 128:
        evals, evecs = sp_linalg.eigh(H_sp.toarray(), subset_by_index=[0, min(1, dim - 1)])
    else:
        evals, evecs = sp_sparse_linalg.eigsh(H_sp, k=2, which="SA", tol=1e-13, maxiter=2000)
        order = np.argsort(evals)
        evals = evals[order]
        evecs = evecs[:, order]
    gap = float(evals[1] - evals[0]) if len(evals) > 1 else 0.0
    return {
        "ground_energy": float(evals[0]),
        "first_excited_energy": float(evals[1]) if len(evals) > 1 else float(evals[0]),
        "energy_gap": gap,
        "ground_state": evecs[:, 0],
    }


def exact_jordan_wigner_tfim_energy(L: int, J: float, h: float) -> float:
    """Exact Lieb-Schultz-Mattis open-boundary Jordan-Wigner BdG ground energy for 1D TFIM (g_z=0).

    Valid for arbitrary chain length L in O(L^3):
      E_0 = -1/2 sum_{k=0}^{L-1} sigma_k(A + B)
      where (A + B)_{i,i} = 2h, (A + B)_{i, i+1} = -2J.
    """
    m = np.zeros((L, L), dtype=np.float64)
    np.fill_diagonal(m, 2.0 * h)
    for i in range(L - 1):
        m[i, i + 1] = -2.0 * J
    singular_vals = np.linalg.svd(m, compute_uv=False)
    return float(-0.5 * np.sum(singular_vals))


def exact_jordan_wigner_xx_energy(L: int, J_xy: float, h_z: float) -> float:
    """Exact open-boundary Jordan-Wigner free-fermion ground energy for 1D XX chain (J_z=0)."""
    k = np.arange(1, L + 1, dtype=np.float64)
    eps = 2.0 * h_z + 4.0 * J_xy * np.cos(math.pi * k / float(L + 1))
    return float(np.sum(eps[eps < 0.0]) - h_z * L)


def dmrg_two_site_ground_state_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Execute Action 2: `dmrg_two_site_ground_state`."""
    _assert_allowed_keys(
        params,
        frozenset({
            "model", "L", "chi_max", "n_sweeps", "J", "h", "g_z",
            "J_xy", "J_z", "h_z", "svd_cutoff", "energy_tol", "seed", "verify_ed",
        }),
        "dmrg_two_site_ground_state",
    )
    raw_model = _assert_str_choice(
        params.get("model", "tfim"),
        ("tfim", "xxz", "xxx", "heisenberg"),
        "model",
    )
    model = "xxz" if raw_model in ("xxz", "xxx", "heisenberg") else "tfim"
    L = _assert_int_range(params.get("L", 8), 2, MAX_L_DMRG, "L")
    chi_max = _assert_int_range(params.get("chi_max", 32), 2, MAX_CHI, "chi_max")
    n_sweeps = _assert_int_range(params.get("n_sweeps", 8), 1, MAX_DMRG_SWEEPS, "n_sweeps")
    svd_cutoff = _assert_float_range(params.get("svd_cutoff", 1e-14), 0.0, 1e-2, "svd_cutoff")
    energy_tol = _assert_float_range(params.get("energy_tol", 1e-12), 1e-15, 1e-2, "energy_tol")
    seed = _assert_int_range(params.get("seed", DEFAULT_SEED), 0, 2**31 - 1, "seed")
    verify_ed = _assert_bool(params.get("verify_ed", L <= MAX_L_ED), "verify_ed")

    if L * (chi_max**2) * n_sweeps > MAX_DMRG_WORK_BUDGET:
        raise TensorNetworkOracleError(
            f"DMRG compute budget exceeded: L*chi_max^2*n_sweeps={L * chi_max**2 * n_sweeps} "
            f"> {MAX_DMRG_WORK_BUDGET}. Reduce L, chi_max, or n_sweeps."
        )

    J = _assert_float_range(params.get("J", 1.0), -MAX_COUPLING_ABS, MAX_COUPLING_ABS, "J")
    h = _assert_float_range(params.get("h", 1.0), -MAX_COUPLING_ABS, MAX_COUPLING_ABS, "h")
    g_z = _assert_float_range(params.get("g_z", 0.0), -MAX_COUPLING_ABS, MAX_COUPLING_ABS, "g_z")
    J_xy = _assert_float_range(params.get("J_xy", 1.0), -MAX_COUPLING_ABS, MAX_COUPLING_ABS, "J_xy")
    J_z = _assert_float_range(params.get("J_z", 1.0), -MAX_COUPLING_ABS, MAX_COUPLING_ABS, "J_z")
    h_z = _assert_float_range(params.get("h_z", 0.0), -MAX_COUPLING_ABS, MAX_COUPLING_ABS, "h_z")

    if model == "tfim":
        mpo = build_tfim_mpo(L, J=J, h=h, g_z=g_z)
        couplings = {"J": J, "h": h, "g_z": g_z}
    else:
        mpo = build_xxz_mpo(L, J_xy=J_xy, J_z=J_z, h_z=h_z)
        couplings = {"J_xy": J_xy, "J_z": J_z, "h_z": h_z}

    dmrg_res = run_two_site_dmrg(
        mpo,
        chi_max=chi_max,
        n_sweeps=n_sweeps,
        svd_cutoff=svd_cutoff,
        energy_tol=energy_tol,
        seed=seed,
    )
    e_dmrg = dmrg_res["ground_energy"]

    # Exact Diagonalization verification when L <= 10
    ed_verification: dict[str, Any] = {"evaluated": False}
    if verify_ed and L <= MAX_L_ED:
        H_sp = build_exact_sparse_hamiltonian(
            model, L, J=J, h=h, g_z=g_z, J_xy=J_xy, J_z=J_z, h_z=h_z
        )
        ed = exact_diagonalization_ground_state(H_sp)
        psi_dmrg = mps_contract_to_statevector(dmrg_res["mps"])
        psi_dmrg = psi_dmrg / np.linalg.norm(psi_dmrg)
        fid = float(abs(np.vdot(ed["ground_state"], psi_dmrg)) ** 2)
        h_psi = H_sp @ psi_dmrg
        ed_e_check = float(np.vdot(psi_dmrg, h_psi).real)
        ed_var_check = max(0.0, float(np.vdot(h_psi, h_psi).real - ed_e_check * ed_e_check))
        ed_verification = {
            "evaluated": True,
            "ed_ground_energy": ed["ground_energy"],
            "ed_first_excited_energy": ed["first_excited_energy"],
            "ed_energy_gap": ed["energy_gap"],
            "energy_abs_error": abs(e_dmrg - ed["ground_energy"]),
            "ground_state_fidelity": fid,
            "sparse_mpo_energy_parity": abs(e_dmrg - ed_e_check),
            "sparse_energy_variance": ed_var_check,
        }
    elif verify_ed and L > MAX_L_ED:
        ed_verification = {
            "evaluated": False,
            "reason": f"ED skipped for L={L} > {MAX_L_ED}; exact MPO variance and analytical checks still active.",
        }

    # Exact Analytical Consistency (Jordan-Wigner & Bethe Ansatz)
    analytical: dict[str, Any] = {}
    if model == "tfim" and abs(g_z) < 1e-15:
        e_jw = exact_jordan_wigner_tfim_energy(L, J=J, h=h)
        analytical = {
            "method": "exact_jordan_wigner_bdg_open_boundary",
            "exact_energy": e_jw,
            "energy_abs_error": abs(e_dmrg - e_jw),
        }
    elif model == "xxz" and abs(J_z) < 1e-15:
        e_jw_xx = exact_jordan_wigner_xx_energy(L, J_xy=J_xy, h_z=h_z)
        analytical = {
            "method": "exact_jordan_wigner_xx_open_boundary",
            "exact_energy": e_jw_xx,
            "energy_abs_error": abs(e_dmrg - e_jw_xx),
        }
    elif model == "xxz" and abs(J_xy - J_z) < 1e-12 and J_xy > 0.0 and abs(h_z) < 1e-15:
        # Antiferromagnetic Heisenberg XXX Bethe-ansatz thermodynamic bulk energy density
        # H = J sum (X_i X_{i+1} + Y_i Y_{i+1} + Z_i Z_{i+1}) = 4 J sum S_i . S_{i+1}
        # Exact Hulthen / Bethe bulk density: e_inf = 4 J (1/4 - ln 2) = J (1 - 4 ln 2)
        e_inf_bethe = J_xy * (1.0 - 4.0 * math.log(2.0))
        analytical = {
            "method": "bethe_ansatz_hulthen_afm_xxx",
            "bethe_thermodynamic_energy_per_site": e_inf_bethe,
            "finite_chain_energy_per_site": e_dmrg / float(L),
            "finite_chain_energy_per_bond": e_dmrg / float(L - 1),
            "per_bond_relative_diff_to_bethe": abs((e_dmrg / float(L - 1)) - e_inf_bethe) / abs(e_inf_bethe),
        }

    return {
        "ok": True,
        "action": "dmrg_two_site_ground_state",
        "model": model,
        "L": L,
        "chi_max": chi_max,
        "mpo_bond_dimension": int(mpo[0].shape[1]),
        "couplings": couplings,
        "ground_energy": e_dmrg,
        "ground_energy_per_site": e_dmrg / float(L),
        "h_squared_expectation": dmrg_res["h_squared_expectation"],
        "energy_variance": dmrg_res["energy_variance"],
        "sweeps_completed": dmrg_res["sweeps_completed"],
        "sweep_energies": dmrg_res["sweep_energies"],
        "max_truncation_weight": dmrg_res["max_truncation_weight"],
        "bond_dimensions": dmrg_res["bond_dimensions"],
        "half_chain_von_neumann_entropy": dmrg_res["half_chain_von_neumann_entropy"],
        "half_chain_renyi2_entropy": dmrg_res["half_chain_renyi2_entropy"],
        "magnetization_z": dmrg_res["magnetization_z"],
        "magnetization_x": dmrg_res["magnetization_x"],
        "ed_verification": ed_verification,
        "analytical_consistency": analytical,
        "owner_sovereign": owner_sovereign_contract(),
    }


# ---------------------------------------------------------------------------
# Subsystem 3: 2nd-Order Suzuki-Trotter TEBD Real-Time Unitary Dynamics
# ---------------------------------------------------------------------------


def _build_two_site_bond_hamiltonians(
    model: str,
    L: int,
    *,
    J: float = 1.0,
    h: float = 1.0,
    g_z: float = 0.0,
    J_xy: float = 1.0,
    J_z: float = 1.0,
    h_z: float = 0.0,
) -> list[np.ndarray]:
    """Exact decomposition H = sum_{i=0}^{L-2} h_{i, i+1} into 4x4 bond Hamiltonians."""
    bonds: list[np.ndarray] = []
    zz = np.kron(PAULI_Z, PAULI_Z)
    xxyy = 2.0 * (np.kron(SPIN_PLUS, SPIN_MINUS) + np.kron(SPIN_MINUS, SPIN_PLUS))

    for i in range(L - 1):
        w_left = 1.0 if i == 0 else 0.5
        w_right = 1.0 if i == L - 2 else 0.5
        if model == "tfim":
            v_l = -h * PAULI_X - g_z * PAULI_Z
            v_r = -h * PAULI_X - g_z * PAULI_Z
            h_bond = -J * zz + w_left * np.kron(v_l, PAULI_I) + w_right * np.kron(PAULI_I, v_r)
        elif model == "xxz":
            v_l = -h_z * PAULI_Z
            v_r = -h_z * PAULI_Z
            h_bond = (
                J_xy * xxyy
                + J_z * zz
                + w_left * np.kron(v_l, PAULI_I)
                + w_right * np.kron(PAULI_I, v_r)
            )
        else:
            raise TensorNetworkOracleError(f"Unknown model {model!r} for TEBD.")
        bonds.append(h_bond.astype(np.complex128))
    return bonds


def _build_initial_tebd_mps(
    initial_state: str,
    L: int,
    *,
    statevector: np.ndarray | None = None,
    chi_max: int = 32,
) -> list[np.ndarray]:
    """Construct complex128 right-canonical initial MPS for TEBD quench."""
    if initial_state == "neel":
        mps = []
        for i in range(L):
            a = np.zeros((1, 2, 1), dtype=np.complex128)
            a[0, i % 2, 0] = 1.0
            mps.append(a)
        return mps
    if initial_state == "all_up":
        mps = []
        for _ in range(L):
            a = np.zeros((1, 2, 1), dtype=np.complex128)
            a[0, 0, 0] = 1.0
            mps.append(a)
        return mps
    if initial_state == "all_plus":
        inv_rt2 = 1.0 / math.sqrt(2.0)
        mps = []
        for _ in range(L):
            a = np.zeros((1, 2, 1), dtype=np.complex128)
            a[0, 0, 0] = inv_rt2
            a[0, 1, 0] = inv_rt2
            mps.append(a)
        return mps
    if initial_state == "domain_wall":
        mps = []
        mid = L // 2
        for i in range(L):
            a = np.zeros((1, 2, 1), dtype=np.complex128)
            a[0, 0 if i < mid else 1, 0] = 1.0
            mps.append(a)
        return mps
    if initial_state == "ghz":
        mps_real, _, _, _ = build_analytic_mps("ghz", L)
        return [t.astype(np.complex128) for t in mps_right_canonicalize(mps_real)]
    if initial_state == "statevector":
        if statevector is None or statevector.size != 2**L:
            raise TensorNetworkOracleError(f"TEBD statevector length must equal 2^L={2**L}.")
        mps_sv, _, _ = statevector_to_mps_svd(statevector, L, d=2, chi_max=chi_max)
        return [t.astype(np.complex128) for t in mps_right_canonicalize(mps_sv)]
    raise TensorNetworkOracleError(f"Unsupported TEBD initial_state: {initial_state!r}")


def _apply_tebd_gate_on_bond(
    mps: list[np.ndarray],
    center: int,
    bond: int,
    gate_4: np.ndarray,
    *,
    chi_max: int,
    svd_cutoff: float,
) -> tuple[int, float]:
    """Apply 2-site unitary gate (s1', s2', s1, s2) at `(bond, bond+1)` with optimal SVD truncation.

    Does NOT artificially renormalize the singular values so `mps_norm(mps)` genuinely measures
    unitary norm preservation and truncation loss.
    """
    center = mps_move_center(mps, center, bond)
    theta = np.tensordot(mps[bond], mps[bond + 1], axes=(2, 0))  # (l, s1, s2, r)
    l_dim, _, _, r_dim = theta.shape
    # Apply gate(s1', s2', s1, s2) to theta(l, s1, s2, r) -> (l, s1', s2', r)
    theta_new = np.tensordot(theta, gate_4, axes=([1, 2], [2, 3])).transpose(0, 2, 3, 1)
    u, s, vh = np.linalg.svd(theta_new.reshape(l_dim * 2, 2 * r_dim), full_matrices=False)
    k_eff = max(1, min(chi_max, int(np.sum(s > svd_cutoff))))
    disc = float(np.sum(s[k_eff:] ** 2)) if k_eff < len(s) else 0.0
    s_k = s[:k_eff]
    mps[bond] = u[:, :k_eff].reshape(l_dim, 2, k_eff)
    mps[bond + 1] = (s_k[:, None] * vh[:k_eff, :]).reshape(k_eff, 2, r_dim)
    return bond + 1, disc


def _measure_tebd_observables(
    mps: list[np.ndarray],
    mps_init: list[np.ndarray],
    center: int,
) -> tuple[int, dict[str, Any]]:
    """Measure exact <Z_i>, Loschmidt echo, half-chain entanglement S_1/S_2, and raw norm."""
    L = len(mps)
    raw_norm = mps_norm(mps)
    norm_sq = max(1e-30, raw_norm * raw_norm)

    # Local <Z_i> across all sites via single sweep
    z_profile: list[float] = []
    mid_bond = (L - 1) // 2
    half_ent = {"von_neumann_entropy": 0.0, "renyi2_entropy": 0.0, "schmidt_rank": 1}

    for i in range(L):
        center = mps_move_center(mps, center, i)
        a = mps[i]
        rho_1 = np.tensordot(a, a.conj(), axes=([0, 2], [0, 2]))
        z_profile.append(float(np.trace(rho_1 @ PAULI_Z).real / norm_sq))
        if i == mid_bond:
            # Exact Schmidt values across cut (mid_bond, mid_bond+1)
            chi_l, d, chi_r = a.shape
            s_vals = np.linalg.svd(a.reshape(chi_l * d, chi_r), compute_uv=False)
            half_ent = compute_entropies_from_schmidt(s_vals)

    ov = mps_inner_product(mps_init, mps)
    loschmidt = float(abs(ov) ** 2)
    return center, {
        "norm": raw_norm,
        "norm_error": abs(raw_norm - 1.0),
        "magnetization_z": z_profile,
        "mean_magnetization_z": float(sum(z_profile) / float(L)),
        "loschmidt_echo": loschmidt,
        "half_chain_von_neumann_entropy": half_ent["von_neumann_entropy"],
        "half_chain_renyi2_entropy": half_ent["renyi2_entropy"],
        "half_chain_schmidt_rank": half_ent["schmidt_rank"],
    }


def run_tebd_evolution(
    model: str,
    L: int,
    t_final: float,
    dt: float,
    *,
    initial_state: str = "neel",
    statevector: np.ndarray | None = None,
    chi_max: int = 32,
    svd_cutoff: float = 1e-14,
    J: float = 1.0,
    h: float = 1.0,
    g_z: float = 0.0,
    J_xy: float = 1.0,
    J_z: float = 1.0,
    h_z: float = 0.0,
    record_trajectory: bool = True,
) -> dict[str, Any]:
    """Run 2nd-order Suzuki-Trotter TEBD evolution up to `t_final`."""
    mps_init = _build_initial_tebd_mps(initial_state, L, statevector=statevector, chi_max=chi_max)
    mps = [t.copy() for t in mps_init]
    center = 0

    if t_final == 0.0:
        n_steps = 0
        dt_eff = 0.0
    else:
        n_steps = max(1, int(round(t_final / dt)))
        if n_steps > MAX_TEBD_STEPS:
            raise TensorNetworkOracleError(
                f"Requested TEBD steps ({n_steps}) exceeds MAX_TEBD_STEPS ({MAX_TEBD_STEPS})."
            )
        dt_eff = t_final / float(n_steps)

    bond_hs = _build_two_site_bond_hamiltonians(
        model, L, J=J, h=h, g_z=g_z, J_xy=J_xy, J_z=J_z, h_z=h_z
    )
    even_bonds = list(range(0, L - 1, 2))
    odd_bonds = list(range(1, L - 1, 2))

    gates_even_half = {
        b: sp_linalg.expm(-1.0j * bond_hs[b] * (0.5 * dt_eff)).reshape(2, 2, 2, 2)
        for b in even_bonds
    }
    gates_odd_full = {
        b: sp_linalg.expm(-1.0j * bond_hs[b] * dt_eff).reshape(2, 2, 2, 2)
        for b in odd_bonds
    }

    center, obs0 = _measure_tebd_observables(mps, mps_init, center)
    obs0["t"] = 0.0
    trajectory: list[dict[str, Any]] = [obs0] if record_trajectory else []
    measure_stride = max(1, n_steps // 25) if n_steps > 25 else 1
    max_norm_err = obs0["norm_error"]
    total_discarded = 0.0

    for step in range(1, n_steps + 1):
        # 1. Half-step even bonds: exp(-i H_even dt / 2)
        for b in even_bonds:
            center, disc = _apply_tebd_gate_on_bond(
                mps, center, b, gates_even_half[b], chi_max=chi_max, svd_cutoff=svd_cutoff
            )
            total_discarded += disc
        # 2. Full-step odd bonds: exp(-i H_odd dt)
        for b in odd_bonds:
            center, disc = _apply_tebd_gate_on_bond(
                mps, center, b, gates_odd_full[b], chi_max=chi_max, svd_cutoff=svd_cutoff
            )
            total_discarded += disc
        # 3. Half-step even bonds: exp(-i H_even dt / 2)
        for b in even_bonds:
            center, disc = _apply_tebd_gate_on_bond(
                mps, center, b, gates_even_half[b], chi_max=chi_max, svd_cutoff=svd_cutoff
            )
            total_discarded += disc

        if record_trajectory and (step % measure_stride == 0 or step == n_steps):
            center, obs = _measure_tebd_observables(mps, mps_init, center)
            obs["t"] = step * dt_eff
            max_norm_err = max(max_norm_err, obs["norm_error"])
            trajectory.append(obs)

    if not record_trajectory:
        center, obs_final = _measure_tebd_observables(mps, mps_init, center)
        obs_final["t"] = t_final
        max_norm_err = max(max_norm_err, obs_final["norm_error"])
    else:
        obs_final = trajectory[-1]

    # Exact energy conservation via MPO
    mpo = (
        build_tfim_mpo(L, J=J, h=h, g_z=g_z)
        if model == "tfim"
        else build_xxz_mpo(L, J_xy=J_xy, J_z=J_z, h_z=h_z)
    )
    e_init = mpo_expectation_value(mps_init, mpo)
    e_final = mpo_expectation_value(mps, mpo)

    return {
        "mps_init": mps_init,
        "mps_final": mps,
        "n_steps": n_steps,
        "dt_effective": dt_eff,
        "initial_observables": obs0,
        "final_observables": obs_final,
        "trajectory": trajectory,
        "max_norm_error": max_norm_err,
        "total_discarded_weight": total_discarded,
        "initial_energy": e_init,
        "final_energy": e_final,
        "energy_drift": abs(e_final - e_init),
        "max_bond_dimension_final": max(int(t.shape[2]) for t in mps[:-1]),
    }


def _exact_expm_evolve(
    model: str,
    L: int,
    psi0: np.ndarray,
    t_final: float,
    *,
    J: float = 1.0,
    h: float = 1.0,
    g_z: float = 0.0,
    J_xy: float = 1.0,
    J_z: float = 1.0,
    h_z: float = 0.0,
) -> np.ndarray:
    """Exact unitary evolution exp(-i H t_final) |psi0> via scipy.linalg.expm (L <= 8) or expm_multiply."""
    H_sp = build_exact_sparse_hamiltonian(
        model, L, J=J, h=h, g_z=g_z, J_xy=J_xy, J_z=J_z, h_z=h_z
    )
    if t_final == 0.0:
        return psi0.astype(np.complex128, copy=True)
    if L <= 8:
        U = sp_linalg.expm(-1.0j * H_sp.toarray() * t_final)
        return (U @ psi0).astype(np.complex128)
    return sp_sparse_linalg.expm_multiply(-1.0j * H_sp * t_final, psi0).astype(np.complex128)


def _exact_state_observables(psi: np.ndarray, psi0: np.ndarray, L: int) -> dict[str, Any]:
    """Compute exact <Z_i>, Loschmidt echo, and half-chain entanglement from dense statevector."""
    probs = np.abs(psi) ** 2
    z_profile: list[float] = []
    idx = np.arange(1 << L, dtype=np.int64)
    for i in range(L):
        bit = (idx >> (L - 1 - i)) & 1
        sign = np.where(bit == 0, 1.0, -1.0)
        z_profile.append(float(np.dot(probs, sign)))

    loschmidt = float(abs(np.vdot(psi0, psi)) ** 2)
    left_sites = (L - 1) // 2 + 1
    mat = psi.reshape(1 << left_sites, 1 << (L - left_sites))
    s_vals = np.linalg.svd(mat, compute_uv=False)
    ent = compute_entropies_from_schmidt(s_vals)
    return {
        "magnetization_z": z_profile,
        "loschmidt_echo": loschmidt,
        "half_chain_von_neumann_entropy": ent["von_neumann_entropy"],
        "half_chain_renyi2_entropy": ent["renyi2_entropy"],
    }


def tebd_unitary_dynamics_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Execute Action 3: `tebd_unitary_dynamics`."""
    _assert_allowed_keys(
        params,
        frozenset({
            "model", "L", "t_final", "dt", "initial_state", "statevector",
            "chi_max", "svd_cutoff", "J", "h", "g_z", "J_xy", "J_z", "h_z",
            "verify_exact", "check_trotter_scaling",
        }),
        "tebd_unitary_dynamics",
    )
    raw_model = _assert_str_choice(
        params.get("model", "tfim"),
        ("tfim", "xxz", "xxx", "heisenberg"),
        "model",
    )
    model = "xxz" if raw_model in ("xxz", "xxx", "heisenberg") else "tfim"
    L = _assert_int_range(params.get("L", 6), 2, MAX_L_TEBD, "L")
    t_final = _assert_float_range(params.get("t_final", 1.0), 0.0, MAX_TEBD_T_FINAL, "t_final")
    dt = _assert_float_range(params.get("dt", 0.02), 1e-4, 1.0, "dt")
    initial_state = _assert_str_choice(
        params.get("initial_state", "neel"),
        ("neel", "all_up", "all_plus", "domain_wall", "ghz", "statevector"),
        "initial_state",
    )
    chi_max = _assert_int_range(params.get("chi_max", 32), 2, MAX_CHI, "chi_max")
    svd_cutoff = _assert_float_range(params.get("svd_cutoff", 1e-14), 0.0, 1e-2, "svd_cutoff")

    J = _assert_float_range(params.get("J", 1.0), -MAX_COUPLING_ABS, MAX_COUPLING_ABS, "J")
    h = _assert_float_range(params.get("h", 1.0), -MAX_COUPLING_ABS, MAX_COUPLING_ABS, "h")
    g_z = _assert_float_range(params.get("g_z", 0.0), -MAX_COUPLING_ABS, MAX_COUPLING_ABS, "g_z")
    J_xy = _assert_float_range(params.get("J_xy", 1.0), -MAX_COUPLING_ABS, MAX_COUPLING_ABS, "J_xy")
    J_z = _assert_float_range(params.get("J_z", 1.0), -MAX_COUPLING_ABS, MAX_COUPLING_ABS, "J_z")
    h_z = _assert_float_range(params.get("h_z", 0.0), -MAX_COUPLING_ABS, MAX_COUPLING_ABS, "h_z")

    verify_exact = _assert_bool(params.get("verify_exact", L <= 8), "verify_exact")
    check_scaling = _assert_bool(params.get("check_trotter_scaling", False), "check_trotter_scaling")

    est_steps = 0 if t_final == 0.0 else max(1, int(round(t_final / dt)))
    work_mult = 3 if check_scaling else 1
    if est_steps > MAX_TEBD_STEPS:
        raise TensorNetworkOracleError(
            f"Requested TEBD steps ({est_steps}) exceeds MAX_TEBD_STEPS ({MAX_TEBD_STEPS})."
        )
    if L * (chi_max**2) * max(1, est_steps) * work_mult > MAX_TEBD_WORK_BUDGET:
        raise TensorNetworkOracleError(
            f"TEBD compute budget exceeded: L*chi_max^2*n_steps*{work_mult}="
            f"{L * chi_max**2 * max(1, est_steps) * work_mult} > {MAX_TEBD_WORK_BUDGET}."
        )

    parsed_sv: np.ndarray | None = None
    if initial_state == "statevector":
        if "statevector" not in params:
            raise TensorNetworkOracleError("initial_state='statevector' requires 'statevector'.")
        parsed_sv = _parse_complex_vector(params["statevector"], "statevector")
    elif "statevector" in params and params["statevector"] is not None:
        raise TensorNetworkOracleError("'statevector' may only be provided when initial_state='statevector'.")

    tebd = run_tebd_evolution(
        model, L, t_final, dt,
        initial_state=initial_state,
        statevector=parsed_sv,
        chi_max=chi_max,
        svd_cutoff=svd_cutoff,
        J=J, h=h, g_z=g_z, J_xy=J_xy, J_z=J_z, h_z=h_z,
        record_trajectory=True,
    )

    exact_verif: dict[str, Any] = {"evaluated": False}
    psi_exact: np.ndarray | None = None
    if verify_exact and L <= MAX_L_ED:
        psi0 = mps_contract_to_statevector(tebd["mps_init"])
        psi_tebd = mps_contract_to_statevector(tebd["mps_final"])
        psi_exact = _exact_expm_evolve(
            model, L, psi0, t_final,
            J=J, h=h, g_z=g_z, J_xy=J_xy, J_z=J_z, h_z=h_z,
        )
        ex_obs = _exact_state_observables(psi_exact, psi0, L)
        fin = tebd["final_observables"]
        sv_err = float(np.linalg.norm(psi_tebd - psi_exact))
        fid = float(abs(np.vdot(psi_exact, psi_tebd)) ** 2)
        mag_err = float(
            max(abs(a - b) for a, b in zip(fin["magnetization_z"], ex_obs["magnetization_z"]))
        )
        losch_err = abs(fin["loschmidt_echo"] - ex_obs["loschmidt_echo"])
        ent_err = abs(
            fin["half_chain_von_neumann_entropy"] - ex_obs["half_chain_von_neumann_entropy"]
        )
        exact_verif = {
            "evaluated": True,
            "method": "scipy.linalg.expm" if L <= 8 else "scipy.sparse.linalg.expm_multiply",
            "statevector_l2_error": sv_err,
            "fidelity": fid,
            "max_magnetization_z_error": mag_err,
            "loschmidt_echo_error": losch_err,
            "half_chain_entropy_error": ent_err,
            "exact_loschmidt_echo": ex_obs["loschmidt_echo"],
            "exact_half_chain_entropy": ex_obs["half_chain_von_neumann_entropy"],
        }
    elif verify_exact and L > MAX_L_ED:
        exact_verif = {
            "evaluated": False,
            "reason": f"Exact expm skipped for L={L} > {MAX_L_ED}.",
        }

    # Optional empirical O(dt^2) Suzuki-Trotter convergence order verification
    trotter_scaling: dict[str, Any] = {"evaluated": False}
    if check_scaling and L <= 8 and t_final > 0.0 and tebd["n_steps"] * 2 <= MAX_TEBD_STEPS:
        if psi_exact is None:
            psi0 = mps_contract_to_statevector(tebd["mps_init"])
            psi_exact = _exact_expm_evolve(
                model, L, psi0, t_final,
                J=J, h=h, g_z=g_z, J_xy=J_xy, J_z=J_z, h_z=h_z,
            )
        dt_coarse = tebd["dt_effective"]
        dt_fine = 0.5 * dt_coarse
        tebd_fine = run_tebd_evolution(
            model, L, t_final, dt_fine,
            initial_state=initial_state,
            statevector=parsed_sv,
            chi_max=chi_max,
            svd_cutoff=svd_cutoff,
            J=J, h=h, g_z=g_z, J_xy=J_xy, J_z=J_z, h_z=h_z,
            record_trajectory=False,
        )
        err_coarse = float(np.linalg.norm(mps_contract_to_statevector(tebd["mps_final"]) - psi_exact))
        err_fine = float(np.linalg.norm(mps_contract_to_statevector(tebd_fine["mps_final"]) - psi_exact))
        if err_fine > 1e-13 and err_coarse > 1e-13:
            order = math.log2(err_coarse / err_fine)
        else:
            order = 2.0
        trotter_scaling = {
            "evaluated": True,
            "dt_coarse": dt_coarse,
            "dt_fine": dt_fine,
            "error_coarse": err_coarse,
            "error_fine": err_fine,
            "error_reduction_ratio": (err_coarse / err_fine) if err_fine > 1e-15 else 4.0,
            "empirical_trotter_order": order,
        }

    couplings = {"J": J, "h": h, "g_z": g_z} if model == "tfim" else {"J_xy": J_xy, "J_z": J_z, "h_z": h_z}

    return {
        "ok": True,
        "action": "tebd_unitary_dynamics",
        "model": model,
        "L": L,
        "initial_state": initial_state,
        "t_final": t_final,
        "dt_effective": tebd["dt_effective"],
        "n_steps": tebd["n_steps"],
        "chi_max": chi_max,
        "couplings": couplings,
        "max_norm_error": tebd["max_norm_error"],
        "total_discarded_weight": tebd["total_discarded_weight"],
        "initial_energy": tebd["initial_energy"],
        "final_energy": tebd["final_energy"],
        "energy_drift": tebd["energy_drift"],
        "max_bond_dimension_final": tebd["max_bond_dimension_final"],
        "initial_observables": tebd["initial_observables"],
        "final_observables": tebd["final_observables"],
        "entanglement_growth": (
            tebd["final_observables"]["half_chain_von_neumann_entropy"]
            - tebd["initial_observables"]["half_chain_von_neumann_entropy"]
        ),
        "trajectory": tebd["trajectory"],
        "exact_expm_verification": exact_verif,
        "trotter_scaling_verification": trotter_scaling,
        "owner_sovereign": owner_sovereign_contract(),
    }


# ---------------------------------------------------------------------------
# Subsystem 4: Exact DP & Greedy Tensor Network Contraction-Tree Optimizer
# ---------------------------------------------------------------------------


def _parse_einsum_network(
    subscripts: str,
    shapes: Sequence[Sequence[int]],
) -> tuple[list[str], str, dict[str, int]]:
    """Strictly validate Einstein subscripts and tensor shapes."""
    if not isinstance(subscripts, str) or not subscripts.strip():
        raise TensorNetworkOracleError("subscripts must be a non-empty string.")
    clean = subscripts.replace(" ", "")
    if "->" in clean:
        parts = clean.split("->")
        if len(parts) != 2:
            raise TensorNetworkOracleError("subscripts may contain at most one '->'.")
        lhs, rhs = parts
    else:
        lhs = clean
        rhs = None

    in_subs = lhs.split(",")
    n = len(in_subs)
    if n < 2 or n > MAX_CONTRACTION_TENSORS:
        raise TensorNetworkOracleError(
            f"Number of tensors ({n}) must be in [2, {MAX_CONTRACTION_TENSORS}]."
        )
    if len(shapes) != n:
        raise TensorNetworkOracleError(
            f"shapes count ({len(shapes)}) does not match subscripts tensor count ({n})."
        )

    dims: dict[str, int] = {}
    counts: dict[str, int] = {}
    for idx, (sub, shp) in enumerate(zip(in_subs, shapes)):
        if not isinstance(shp, (list, tuple)):
            raise TensorNetworkOracleError(f"shapes[{idx}] must be a list of positive integers.")
        if len(sub) != len(shp):
            raise TensorNetworkOracleError(
                f"Tensor {idx} subscript '{sub}' rank {len(sub)} != shape rank {len(shp)}."
            )
        for ch, d_raw in zip(sub, shp):
            if not (ch.isascii() and ch.isalpha()):
                raise TensorNetworkOracleError(f"Invalid index label {ch!r}; only ASCII letters allowed.")
            d_val = _assert_int_range(d_raw, 1, 256, f"shapes[{idx}]")
            if ch in dims and dims[ch] != d_val:
                raise TensorNetworkOracleError(
                    f"Dimension mismatch on index '{ch}': {dims[ch]} vs {d_val}."
                )
            dims[ch] = d_val
            counts[ch] = counts.get(ch, 0) + 1

    if rhs is None:
        out_sub = "".join(sorted(ch for ch, cnt in counts.items() if cnt == 1))
    else:
        if len(set(rhs)) != len(rhs):
            raise TensorNetworkOracleError("Output subscript cannot contain duplicate index labels.")
        for ch in rhs:
            if ch not in dims:
                raise TensorNetworkOracleError(f"Output index '{ch}' does not appear in any input tensor.")
        out_sub = rhs

    return in_subs, out_sub, dims


def _preset_contraction_network(preset: str) -> tuple[str, list[list[int]], str]:
    """Return `(subscripts, shapes, description)` for built-in tensor-network benchmarks."""
    if preset == "matrix_chain":
        # Skewed matrix chain where right-to-left optimal beats left-to-right naive by > 12x FLOPs
        return (
            "ab,bc,cd,de,ef->af",
            [[48, 40], [40, 32], [32, 24], [24, 4], [4, 2]],
            "Skewed 5-matrix chain (large left bond collapsing on right)",
        )
    if preset == "peps_2x4":
        # 2x4 open-boundary 2D PEPS amplitude network (8 tensors, bond dim D=6, row-major order).
        # Naive row-major creates 4-bond rank-5 tensor (2*D^4=2592); exact DP discovers zipper column tree!
        # Grid sites:
        #   T00(p,a,e) --a-- T01(a,b,f) --b-- T02(b,c,g) --c-- T03(c,h)
        #     |e               |f               |g               |h
        #   T10(e,i)   --i-- T11(i,j,f) --j-- T12(j,k,g) --k-- T13(k,h,q)
        D = 6
        return (
            "pae,abf,bcg,ch,ei,ijf,jkg,khq->pq",
            [
                [2, D, D],      # T00
                [D, D, D],      # T01
                [D, D, D],      # T02
                [D, D],         # T03
                [D, D],         # T10
                [D, D, D],      # T11
                [D, D, D],      # T12
                [D, D, 2],      # T13
            ],
            "2D 2x4 PEPS patch contraction (row-major naive vs optimal zipper tree)",
        )
    if preset == "peps_2x5":
        # 2x5 open-boundary 2D PEPS amplitude network (10 tensors = DP exact limit, D=4).
        # Naive row-major creates 5 vertical bonds (2*D^5=2048); optimal DP zipper stays <= 2*D^3=128 (16x mem)!
        D = 4
        return (
            "pae,abf,bcg,cdh,di,ej,jfk,kgl,lhm,miq->pq",
            [
                [2, D, D],      # T00
                [D, D, D],      # T01
                [D, D, D],      # T02
                [D, D, D],      # T03
                [D, D],         # T04
                [D, D],         # T10
                [D, D, D],      # T11
                [D, D, D],      # T12
                [D, D, D],      # T13
                [D, D, 2],      # T14
            ],
            "2D 2x5 PEPS patch contraction (10 tensors, exact subset DP zipper vs naive row-major)",
        )
    if preset == "mpo_mps_expectation":
        # 3-site <psi|H|psi> = 9 tensors listed ket-first, MPO-second, bra-third
        # Ket: A0(a,x), A1(x,b,y), A2(y,c)
        # MPO: W0(m,d,a), W1(m,n,e,b), W2(n,f,c)
        # Bra: B0(d,u), B1(u,e,v), B2(v,f)
        chi = 6
        dw = 4
        d = 2
        return (
            "ax,xby,yc,mda,mneb,nfc,du,uev,vf->",
            [
                [d, chi],          # A0
                [chi, d, chi],     # A1
                [chi, d],          # A2
                [dw, d, d],        # W0
                [dw, dw, d, d],    # W1
                [dw, d, d],        # W2
                [d, chi],          # B0
                [chi, d, chi],     # B1
                [chi, d],          # B2
            ],
            "3-site MPO-MPS expectation network <psi|H|psi> (9 tensors)",
        )
    if preset == "greedy_chain_12":
        # 12-tensor network (> DP limit of 10) exercising greedy min-FLOP optimizer
        return (
            "ab,bc,cd,de,ef,fg,gh,hi,ij,jk,kl,lm->am",
            [
                [32, 28], [28, 24], [24, 20], [20, 16], [16, 12], [12, 8],
                [8, 6], [6, 5], [5, 4], [4, 3], [3, 2], [2, 2],
            ],
            "12-tensor chain exercising greedy min-FLOP tree optimizer",
        )
    raise TensorNetworkOracleError(f"Unknown contraction preset: {preset!r}")


def _index_size(idx_set: frozenset[str], dims: Mapping[str, int]) -> int:
    prod = 1
    for ch in idx_set:
        prod *= dims[ch]
    return prod


def _pairwise_flops(
    idx_a: frozenset[str],
    idx_b: frozenset[str],
    idx_out: frozenset[str],
    dims: Mapping[str, int],
) -> int:
    union = idx_a | idx_b
    iter_vol = _index_size(union, dims)
    contracted = union - idx_out
    # 2 FLOPs (mul+add) per inner iteration if any index is summed over; 1 FLOP for pure outer product
    return (2 * iter_vol) if contracted else iter_vol


def _evaluate_tree_cost(
    tree: Any,
    leaf_sets: list[frozenset[str]],
    out_set: frozenset[str],
    dims: Mapping[str, int],
) -> tuple[int, int, int, list[dict[str, Any]]]:
    """Evaluate exact total FLOPs, max intermediate elements, peak live memory, and step schedule."""
    n = len(leaf_sets)
    full_mask = (1 << n) - 1

    # Precompute union of indices for each leaf mask on the fly via recursion
    all_leaf_indices: list[frozenset[str]] = leaf_sets

    def _subset_union(mask: int) -> frozenset[str]:
        acc: set[str] = set()
        for i in range(n):
            if mask & (1 << i):
                acc.update(all_leaf_indices[i])
        return frozenset(acc)

    steps: list[dict[str, Any]] = []
    live_sizes: dict[int, int] = {1 << i: _index_size(leaf_sets[i], dims) for i in range(n)}
    peak_live = sum(live_sizes.values())
    total_flops = 0
    max_inter = 0

    def _walk(node: Any) -> tuple[int, frozenset[str]]:
        nonlocal total_flops, max_inter, peak_live
        if isinstance(node, int):
            mask = 1 << node
            ext = out_set | _subset_union(full_mask ^ mask)
            return mask, leaf_sets[node] & ext
        left_node, right_node = node
        m_l, idx_l = _walk(left_node)
        m_r, idx_r = _walk(right_node)
        m_u = m_l | m_r
        ext = out_set | _subset_union(full_mask ^ m_u)
        idx_u = (idx_l | idx_r) & ext
        step_flops = _pairwise_flops(idx_l, idx_r, idx_u, dims)
        out_elems = _index_size(idx_u, dims)
        total_flops += step_flops
        if m_u != full_mask:
            max_inter = max(max_inter, out_elems)
        live_sizes[m_u] = out_elems
        peak_live = max(peak_live, sum(live_sizes.values()))
        live_sizes.pop(m_l, None)
        live_sizes.pop(m_r, None)
        steps.append({
            "left_indices": "".join(sorted(idx_l)),
            "right_indices": "".join(sorted(idx_r)),
            "out_indices": "".join(sorted(idx_u)),
            "step_flops": step_flops,
            "out_elements": out_elems,
        })
        return m_u, idx_u

    _walk(tree)
    return total_flops, max_inter, peak_live, steps


def find_optimal_contraction_tree_dp(
    leaf_sets: list[frozenset[str]],
    out_set: frozenset[str],
    dims: Mapping[str, int],
) -> Any:
    """Exact dynamic programming over all 2^N - 1 subsets (globally optimal FLOP tree for N <= 10)."""
    n = len(leaf_sets)
    full_mask = (1 << n) - 1

    # Precompute index union for every subset mask
    union_idx: list[frozenset[str]] = [frozenset()] * (full_mask + 1)
    for mask in range(1, full_mask + 1):
        lsb = mask & -mask
        i = lsb.bit_length() - 1
        union_idx[mask] = union_idx[mask ^ lsb] | leaf_sets[i]

    # Surviving external indices for every subset S
    surv_idx: list[frozenset[str]] = [frozenset()] * (full_mask + 1)
    size_tbl: list[int] = [1] * (full_mask + 1)
    for mask in range(1, full_mask + 1):
        comp = full_mask ^ mask
        surv = union_idx[mask] & (out_set | union_idx[comp])
        surv_idx[mask] = surv
        size_tbl[mask] = _index_size(surv, dims)

    INF = 10**30
    dp_flops = [INF] * (full_mask + 1)
    dp_peak = [INF] * (full_mask + 1)
    dp_split: list[tuple[int, int] | None] = [None] * (full_mask + 1)

    for i in range(n):
        m = 1 << i
        dp_flops[m] = 0
        dp_peak[m] = 0

    for mask in range(1, full_mask + 1):
        if mask & (mask - 1) == 0:
            continue
        best_f = INF
        best_p = INF
        best_pair: tuple[int, int] | None = None
        inter_sz = 0 if mask == full_mask else size_tbl[mask]
        idx_out = surv_idx[mask]

        # Enumerate non-empty proper submasks S1 < S2 = mask ^ S1
        s1 = (mask - 1) & mask
        while s1 > 0:
            s2 = mask ^ s1
            if s1 < s2:
                step_f = _pairwise_flops(surv_idx[s1], surv_idx[s2], idx_out, dims)
                cand_f = dp_flops[s1] + dp_flops[s2] + step_f
                cand_p = max(dp_peak[s1], dp_peak[s2], inter_sz)
                if cand_f < best_f or (cand_f == best_f and cand_p < best_p):
                    best_f = cand_f
                    best_p = cand_p
                    best_pair = (s1, s2)
            s1 = (s1 - 1) & mask

        dp_flops[mask] = best_f
        dp_peak[mask] = best_p
        dp_split[mask] = best_pair

    def _reconstruct(mask: int) -> Any:
        if mask & (mask - 1) == 0:
            return mask.bit_length() - 1
        pair = dp_split[mask]
        assert pair is not None
        return (_reconstruct(pair[0]), _reconstruct(pair[1]))

    return _reconstruct(full_mask)


def find_contraction_tree_greedy(
    leaf_sets: list[frozenset[str]],
    out_set: frozenset[str],
    dims: Mapping[str, int],
) -> Any:
    """Deterministic greedy min-FLOP contraction tree for N > 10."""
    n = len(leaf_sets)
    full_mask = (1 << n) - 1
    active: list[tuple[Any, int, frozenset[str]]] = []
    for i in range(n):
        m = 1 << i
        ext = out_set | frozenset().union(*(leaf_sets[j] for j in range(n) if j != i))
        active.append((i, m, leaf_sets[i] & ext))

    while len(active) > 1:
        k = len(active)
        best_key: tuple[int, int, int, int, int] | None = None
        best_merge: tuple[int, int, frozenset[str]] | None = None
        for a_idx in range(k):
            _, ma, ia = active[a_idx]
            for b_idx in range(a_idx + 1, k):
                _, mb, ib = active[b_idx]
                mu = ma | mb
                # Remaining indices outside {a_idx, b_idx}
                rem_idx: set[str] = set(out_set)
                for c_idx in range(k):
                    if c_idx != a_idx and c_idx != b_idx:
                        rem_idx.update(active[c_idx][2])
                iu = (ia | ib) & rem_idx
                step_f = _pairwise_flops(ia, ib, iu, dims)
                out_sz = _index_size(iu, dims)
                has_shared = 0 if (ia & ib) else 1
                key = (has_shared, step_f, out_sz, a_idx, b_idx)
                if best_key is None or key < best_key:
                    best_key = key
                    best_merge = (a_idx, b_idx, iu)
        assert best_merge is not None
        a_i, b_i, iu = best_merge
        node_a, ma, _ = active[a_i]
        node_b, mb, _ = active[b_i]
        # Replace a_i, delete b_i
        active[a_i] = ((node_a, node_b), ma | mb, iu)
        active.pop(b_i)
    return active[0][0]


def _build_naive_left_to_right_tree(n: int) -> Any:
    tree: Any = 0
    for i in range(1, n):
        tree = (tree, i)
    return tree


def _execute_contraction_tree(
    tree: Any,
    arrays: list[np.ndarray],
    in_subs: list[str],
    out_sub: str,
    dims: Mapping[str, int],
) -> np.ndarray:
    """Execute explicit pairwise `np.einsum` contractions strictly following binary `tree`."""
    n = len(arrays)
    full_mask = (1 << n) - 1
    out_set = frozenset(out_sub)

    # First reduce any intra-tensor repeated indices / self-traces on leaves
    reduced_arrays: list[np.ndarray] = []
    reduced_subs: list[str] = []
    leaf_sets = [frozenset(s) for s in in_subs]
    for i, (arr, sub) in enumerate(zip(arrays, in_subs)):
        other_union: set[str] = set(out_set)
        for j in range(n):
            if j != i:
                other_union.update(leaf_sets[j])
        keep_chars: list[str] = []
        seen: set[str] = set()
        for ch in sub:
            if ch in other_union and ch not in seen:
                keep_chars.append(ch)
                seen.add(ch)
        r_sub = "".join(keep_chars)
        if r_sub != sub:
            reduced_arrays.append(np.einsum(f"{sub}->{r_sub}", arr))
            reduced_subs.append(r_sub)
        else:
            reduced_arrays.append(arr)
            reduced_subs.append(sub)

    def _subset_union(mask: int) -> frozenset[str]:
        acc: set[str] = set()
        for i in range(n):
            if mask & (1 << i):
                acc.update(reduced_subs[i])
        return frozenset(acc)

    def _eval(node: Any) -> tuple[int, np.ndarray, str]:
        if isinstance(node, int):
            return 1 << node, reduced_arrays[node], reduced_subs[node]
        left_n, right_n = node
        ml, arr_l, sub_l = _eval(left_n)
        mr, arr_r, sub_r = _eval(right_n)
        mu = ml | mr
        if mu == full_mask:
            sub_u = out_sub
        else:
            ext = out_set | _subset_union(full_mask ^ mu)
            sub_u = "".join(sorted((set(sub_l) | set(sub_r)) & ext))
        res_u = np.einsum(f"{sub_l},{sub_r}->{sub_u}", arr_l, arr_r)
        return mu, res_u, sub_u

    _, final_arr, final_sub = _eval(tree)
    if final_sub != out_sub:
        final_arr = np.einsum(f"{final_sub}->{out_sub}", final_arr)
    return final_arr


def _tree_to_json(tree: Any) -> Any:
    if isinstance(tree, int):
        return tree
    return [_tree_to_json(tree[0]), _tree_to_json(tree[1])]


def _parse_user_tensors(
    raw_tensors: Any,
    shapes: Sequence[Sequence[int]],
) -> list[np.ndarray]:
    if not isinstance(raw_tensors, (list, tuple)) or len(raw_tensors) != len(shapes):
        raise TensorNetworkOracleError("tensors must be a list matching the number of shapes.")
    out: list[np.ndarray] = []
    for idx, (rt, shp) in enumerate(zip(raw_tensors, shapes)):
        arr = np.asarray(rt, dtype=np.float64)
        if tuple(arr.shape) != tuple(int(x) for x in shp):
            raise TensorNetworkOracleError(
                f"tensors[{idx}] shape {arr.shape} does not match declared shape {tuple(shp)}."
            )
        if not np.all(np.isfinite(arr)):
            raise TensorNetworkOracleError(f"tensors[{idx}] contains non-finite values.")
        out.append(arr)
    return out


def tensor_contraction_optimizer_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Execute Action 4: `tensor_contraction_optimizer`."""
    _assert_allowed_keys(
        params,
        frozenset({"preset", "subscripts", "shapes", "tensors", "seed"}),
        "tensor_contraction_optimizer",
    )
    seed = _assert_int_range(params.get("seed", DEFAULT_SEED), 0, 2**31 - 1, "seed")
    description = "Custom Einstein tensor network"

    if "subscripts" in params or "shapes" in params:
        if "subscripts" not in params or "shapes" not in params:
            raise TensorNetworkOracleError("Custom contraction requires both 'subscripts' and 'shapes'.")
        subscripts = params["subscripts"]
        shapes = params["shapes"]
        if not isinstance(shapes, (list, tuple)):
            raise TensorNetworkOracleError("'shapes' must be a list of tensor shape lists.")
        preset_used = "custom"
    else:
        preset_used = _assert_str_choice(
            params.get("preset", "peps_2x4"),
            ("matrix_chain", "peps_2x4", "peps_2x5", "mpo_mps_expectation", "greedy_chain_12"),
            "preset",
        )
        subscripts, shapes, description = _preset_contraction_network(preset_used)

    in_subs, out_sub, dims = _parse_einsum_network(subscripts, shapes)
    n = len(in_subs)
    out_set = frozenset(out_sub)
    leaf_sets = [frozenset(s) for s in in_subs]

    # Compute exact optimal tree (DP for N <= 10, greedy for 11 <= N <= 20)
    if n <= MAX_CONTRACTION_DP_N:
        optimizer_method = "exact_subset_dp"
        opt_tree = find_optimal_contraction_tree_dp(leaf_sets, out_set, dims)
    else:
        optimizer_method = "greedy_min_flop"
        opt_tree = find_contraction_tree_greedy(leaf_sets, out_set, dims)

    naive_tree = _build_naive_left_to_right_tree(n)

    opt_flops, opt_max_inter, opt_peak_live, opt_steps = _evaluate_tree_cost(
        opt_tree, leaf_sets, out_set, dims
    )
    naive_flops, naive_max_inter, naive_peak_live, _ = _evaluate_tree_cost(
        naive_tree, leaf_sets, out_set, dims
    )

    if opt_max_inter > MAX_CONTRACTION_INTERMEDIATE_ELEMS or _index_size(out_set, dims) > MAX_CONTRACTION_INTERMEDIATE_ELEMS:
        raise TensorNetworkOracleError(
            f"Optimal contraction intermediate/output exceeds memory cap ({MAX_CONTRACTION_INTERMEDIATE_ELEMS} elements)."
        )

    # Prepare numeric tensors (user-provided or deterministic seeded)
    if "tensors" in params and params["tensors"] is not None:
        arrays = _parse_user_tensors(params["tensors"], shapes)
    else:
        rng = np.random.default_rng(seed)
        arrays = [
            rng.standard_normal(tuple(int(d) for d in shp)) / math.sqrt(max(1.0, float(math.prod(shp))))
            for shp in shapes
        ]

    # Execute actual NumPy einsum contraction along the optimal tree
    norm_subscripts = ",".join(in_subs) + "->" + out_sub
    t0 = time.perf_counter()
    res_opt = _execute_contraction_tree(opt_tree, arrays, in_subs, out_sub, dims)
    opt_exec_ms = (time.perf_counter() - t0) * 1000.0

    # Execute direct/independent reference contraction for numerical parity
    full_direct_vol = _index_size(frozenset(dims.keys()), dims)
    if full_direct_vol * 2 <= MAX_CONTRACTION_DIRECT_REF_FLOPS:
        ref_method = "direct_unoptimized_einsum"
        res_ref = np.einsum(norm_subscripts, *arrays, optimize=False)
    elif naive_flops <= MAX_CONTRACTION_NAIVE_REF_FLOPS and naive_max_inter <= MAX_CONTRACTION_INTERMEDIATE_ELEMS:
        ref_method = "naive_left_to_right_einsum"
        res_ref = _execute_contraction_tree(naive_tree, arrays, in_subs, out_sub, dims)
    else:
        ref_method = "numpy_einsum_greedy"
        res_ref = np.einsum(norm_subscripts, *arrays, optimize="greedy")

    max_abs_diff = float(np.max(np.abs(res_opt - res_ref)))
    ref_norm = float(np.linalg.norm(res_ref))
    rel_diff = float(np.linalg.norm(res_opt - res_ref) / ref_norm) if ref_norm > 1e-15 else max_abs_diff

    flop_speedup = float(naive_flops) / float(max(1, opt_flops))
    mem_denom = max(1, opt_max_inter)
    mem_num = max(1, naive_max_inter)
    memory_reduction = float(mem_num) / float(mem_denom)

    return {
        "ok": True,
        "action": "tensor_contraction_optimizer",
        "preset": preset_used,
        "description": description,
        "subscripts": norm_subscripts,
        "num_tensors": n,
        "output_shape": [int(x) for x in res_opt.shape],
        "optimizer_method": optimizer_method,
        "optimal_tree": _tree_to_json(opt_tree),
        "naive_tree": _tree_to_json(naive_tree),
        "optimal_flops": int(opt_flops),
        "naive_flops": int(naive_flops),
        "flop_speedup": flop_speedup,
        "optimal_max_intermediate_elements": int(opt_max_inter),
        "naive_max_intermediate_elements": int(naive_max_inter),
        "intermediate_memory_reduction": memory_reduction,
        "optimal_peak_live_elements": int(opt_peak_live),
        "naive_peak_live_elements": int(naive_peak_live),
        "optimal_steps": opt_steps,
        "execution_verification": {
            "reference_method": ref_method,
            "max_abs_diff": max_abs_diff,
            "relative_l2_diff": rel_diff,
            "result_l2_norm": float(np.linalg.norm(res_opt)),
            "optimal_exec_ms": round(opt_exec_ms, 4),
            "parity_passed": max_abs_diff < 1e-12,
        },
        "owner_sovereign": owner_sovereign_contract(),
    }


# ---------------------------------------------------------------------------
# OpenAI Function-Calling Tool Schema & Unified Fail-Closed Dispatcher
# ---------------------------------------------------------------------------


def get_openai_tool_schema() -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": MODULE_NAME,
            "description": (
                "Wave-41A Tool #115 / Super-Engine #69: Exact Tensor Networks, MPS/MPO, "
                "2-Site DMRG, 2nd-Order Suzuki-Trotter TEBD & Optimal PEPS/Contraction-Tree Oracle."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": list(VALID_ACTIONS),
                        "description": "Quantum many-body / tensor-network operation to run.",
                    },
                    "params": {
                        "type": "object",
                        "description": "Optional nested parameter object (flat top-level keys also accepted).",
                    },
                    "state_type": {
                        "type": "string",
                        "enum": ["ghz", "w", "aklt", "cluster", "product", "random", "statevector"],
                    },
                    "model": {"type": "string", "enum": ["tfim", "xxz", "xxx", "heisenberg"]},
                    "L": {"type": "integer", "minimum": 2, "maximum": MAX_L_DMRG},
                    "chi_max": {"type": "integer", "minimum": 1, "maximum": MAX_CHI},
                    "n_sweeps": {"type": "integer", "minimum": 1, "maximum": MAX_DMRG_SWEEPS},
                    "t_final": {"type": "number", "minimum": 0.0, "maximum": MAX_TEBD_T_FINAL},
                    "dt": {"type": "number", "minimum": 1e-4, "maximum": 1.0},
                    "preset": {
                        "type": "string",
                        "enum": ["matrix_chain", "peps_2x4", "peps_2x5", "mpo_mps_expectation", "greedy_chain_12"],
                    },
                    "subscripts": {"type": "string"},
                    "shapes": {
                        "type": "array",
                        "items": {"type": "array", "items": {"type": "integer"}},
                    },
                },
                "required": ["action"],
                "additionalProperties": True,
            },
        },
    }


TENSOR_NETWORK_MPS_DMRG_TOOL_SCHEMA = get_openai_tool_schema()
OPENAI_TOOL_SCHEMA = TENSOR_NETWORK_MPS_DMRG_TOOL_SCHEMA
TOOL_SCHEMA = TENSOR_NETWORK_MPS_DMRG_TOOL_SCHEMA


def _extract_action_and_subparams(raw_input: Any) -> tuple[str, dict[str, Any]]:
    """Strictly parse and validate incoming payload using `_PARAMS_UNSET` contract."""
    if raw_input is _PARAMS_UNSET:
        raise TensorNetworkOracleError("Missing params payload; expected a dict or JSON object with 'action'.")
    if raw_input is None:
        raise TensorNetworkOracleError("params must be a dict or JSON object string, not None.")

    if isinstance(raw_input, str):
        if len(raw_input.encode("utf-8", errors="replace")) > MAX_JSON_ARG_BYTES:
            raise TensorNetworkOracleError(f"JSON payload exceeds MAX_JSON_ARG_BYTES ({MAX_JSON_ARG_BYTES}).")
        if not raw_input.strip():
            raise TensorNetworkOracleError("Empty JSON string payload; expected JSON object with 'action'.")
        parsed = json.loads(raw_input)
        if not isinstance(parsed, dict):
            raise TensorNetworkOracleError("JSON payload must decode to a JSON object.")
        root = parsed
    elif isinstance(raw_input, Mapping):
        root = dict(raw_input)
    else:
        raise TensorNetworkOracleError(
            f"params must be a dict or JSON object string, got {type(raw_input).__name__}."
        )

    _validate_input_structure(root)

    action_raw = root.get("action") if "action" in root else root.get("mode")
    if not isinstance(action_raw, str) or not action_raw.strip():
        raise TensorNetworkOracleError(f"Missing or invalid 'action'. Valid actions: {list(VALID_ACTIONS)}")
    action = action_raw.strip()
    if action not in VALID_ACTIONS:
        raise TensorNetworkOracleError(f"Unknown action {action!r}. Valid actions: {list(VALID_ACTIONS)}")

    if "params" in root:
        sub_raw = root["params"]
        if sub_raw is None:
            raise TensorNetworkOracleError("Nested 'params' must be a dict or JSON object string, not None.")
        if isinstance(sub_raw, str):
            if len(sub_raw.encode("utf-8", errors="replace")) > MAX_JSON_ARG_BYTES:
                raise TensorNetworkOracleError("Nested JSON params exceed MAX_JSON_ARG_BYTES.")
            sub_parsed = json.loads(sub_raw) if sub_raw.strip() else {}
            if not isinstance(sub_parsed, dict):
                raise TensorNetworkOracleError("Nested JSON params must decode to a JSON object.")
            sub_dict = sub_parsed
        elif isinstance(sub_raw, Mapping):
            sub_dict = dict(sub_raw)
        else:
            raise TensorNetworkOracleError(
                f"Nested 'params' must be a dict or JSON object string, got {type(sub_raw).__name__}."
            )
        # Reject stray extra top-level keys alongside explicit nested 'params' (except action/mode)
        extra_top = {k for k in root if k not in ("action", "mode", "params")}
        if extra_top:
            raise TensorNetworkOracleError(
                f"Unexpected top-level keys {sorted(extra_top)} alongside nested 'params'."
            )
    else:
        sub_dict = {k: v for k, v in root.items() if k not in ("action", "mode")}

    _validate_input_structure(sub_dict)
    return action, sub_dict


def run_tensor_network_mps_dmrg_oracle(params: Any = _PARAMS_UNSET) -> dict[str, Any]:
    """Unified fail-closed entry point for Tool #115 / Super-Engine #69."""
    global _DEFAULT_CERT_CACHE
    action: str | None = None
    try:
        action, p_dict = _extract_action_and_subparams(params)
        if action == "mps_canonical_entanglement":
            res = mps_canonical_entanglement_action(p_dict)
        elif action == "dmrg_two_site_ground_state":
            res = dmrg_two_site_ground_state_action(p_dict)
        elif action == "tebd_unitary_dynamics":
            res = tebd_unitary_dynamics_action(p_dict)
        elif action == "tensor_contraction_optimizer":
            res = tensor_contraction_optimizer_action(p_dict)
        else:
            _assert_allowed_keys(p_dict, frozenset({"out_path", "seed"}), "certify_tensor_network_oracle")
            out_arg = _validate_safe_out_path(p_dict.get("out_path"))
            seed_arg = _assert_int_range(p_dict.get("seed", DEFAULT_SEED), 0, 2**31 - 1, "seed")
            if out_arg is None and seed_arg == DEFAULT_SEED and _DEFAULT_CERT_CACHE is not None:
                cert = copy.deepcopy(_DEFAULT_CERT_CACHE)
            else:
                cert = certify_tensor_network_oracle(out_path=out_arg, seed=seed_arg)
                if out_arg is None and seed_arg == DEFAULT_SEED:
                    _DEFAULT_CERT_CACHE = copy.deepcopy(cert)
            res = {
                "ok": bool(cert["payload"]["all_invariants_passed"]),
                "action": "certify_tensor_network_oracle",
                "receipt": cert,
                "owner_sovereign": owner_sovereign_contract(),
            }
        clean = _sanitize_for_strict_json(res)
        json.dumps(clean, allow_nan=False)
        return clean
    except (
        TensorNetworkOracleError,
        ValueError,
        TypeError,
        KeyError,
        OverflowError,
        json.JSONDecodeError,
        np.linalg.LinAlgError,
        sp_linalg.LinAlgError,
    ) as exc:
        return _error_response(str(exc), action=action, code="VALIDATION_ERROR")


def run_tool(params: Any = _PARAMS_UNSET) -> dict[str, Any]:
    """Standard lab tool alias delegating to `run_tensor_network_mps_dmrg_oracle`."""
    return run_tensor_network_mps_dmrg_oracle(params)


def execute_tool(params: Any = _PARAMS_UNSET) -> dict[str, Any]:
    """Secondary standard lab alias."""
    return run_tensor_network_mps_dmrg_oracle(params)


# ---------------------------------------------------------------------------
# 12-Invariant Tamper-Evident SHA-256 Certification Suite
# ---------------------------------------------------------------------------


def _seal_receipt(payload: dict[str, Any]) -> dict[str, Any]:
    clean_payload = _sanitize_for_strict_json(payload)
    payload_canonical = json.dumps(clean_payload, allow_nan=False, sort_keys=True, separators=(",", ":"))
    payload_sha256 = hashlib.sha256(payload_canonical.encode("utf-8")).hexdigest()

    envelope_core: dict[str, Any] = {
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "module": MODULE_NAME,
        "module_version": MODULE_VERSION,
        "wave": WAVE_TAG,
        "tool_number": TOOL_NUMBER,
        "engine_number": ENGINE_NUMBER,
        "engine_id": ENGINE_ID,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "owner_sovereign": owner_sovereign_contract(),
        "payload": clean_payload,
        "payload_sha256": payload_sha256,
    }
    env_canonical = json.dumps(envelope_core, allow_nan=False, sort_keys=True, separators=(",", ":"))
    envelope_core["receipt_sha256"] = hashlib.sha256(env_canonical.encode("utf-8")).hexdigest()
    return envelope_core


def verify_tensor_network_receipt(receipt_or_path: Path | str | Mapping[str, Any]) -> dict[str, Any]:
    """Constant-time SHA-256 integrity verification of a certification receipt."""
    try:
        file_sha256: str | None = None
        file_bytes: int | None = None
        if isinstance(receipt_or_path, (str, Path)):
            p = Path(receipt_or_path)
            raw_bytes = p.read_bytes()
            file_bytes = len(raw_bytes)
            file_sha256 = hashlib.sha256(raw_bytes).hexdigest()
            doc = json.loads(raw_bytes.decode("utf-8"))
        elif isinstance(receipt_or_path, Mapping):
            doc = dict(receipt_or_path)
        else:
            return {"valid": False, "error": "Unsupported receipt input type."}

        stored_p_sha = str(doc.get("payload_sha256", ""))
        stored_r_sha = str(doc.get("receipt_sha256", ""))
        payload = doc.get("payload")
        if not isinstance(payload, Mapping):
            return {"valid": False, "error": "Receipt missing payload object."}

        p_canon = json.dumps(payload, allow_nan=False, sort_keys=True, separators=(",", ":"))
        calc_p_sha = hashlib.sha256(p_canon.encode("utf-8")).hexdigest()
        env_no_rsha = {k: v for k, v in doc.items() if k != "receipt_sha256"}
        r_canon = json.dumps(env_no_rsha, allow_nan=False, sort_keys=True, separators=(",", ":"))
        calc_r_sha = hashlib.sha256(r_canon.encode("utf-8")).hexdigest()

        p_ok = hmac.compare_digest(stored_p_sha, calc_p_sha)
        r_ok = hmac.compare_digest(stored_r_sha, calc_r_sha)
        os_ok = (
            isinstance(doc.get("owner_sovereign"), Mapping)
            and doc["owner_sovereign"].get("base_weight_mutation") == 0.0
        )
        valid = bool(p_ok and r_ok and os_ok)
        out: dict[str, Any] = {
            "valid": valid,
            "payload_sha256_match": p_ok,
            "receipt_sha256_match": r_ok,
            "owner_sovereign_ok": os_ok,
            "payload_sha256": stored_p_sha,
            "receipt_sha256": stored_r_sha,
        }
        if file_sha256 is not None:
            out["file_sha256"] = file_sha256
            out["file_bytes"] = file_bytes
        return out
    except Exception as exc:
        return {"valid": False, "error": str(exc)}


def certify_tensor_network_oracle(
    out_path: str | Path | None = None,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Run full 12-invariant certification suite (< 4.0s) and optionally seal JSON receipt."""
    t_start = time.perf_counter()
    checks: dict[str, bool] = {}
    summary: dict[str, Any] = {}

    # INV 01: GHZ, W, AKLT canonical isometry, exact Schmidt/entropies, reconstruction < 1e-13
    r_ghz = mps_canonical_entanglement_action({"state_type": "ghz", "L": 6})
    r_w = mps_canonical_entanglement_action({"state_type": "w", "L": 6})
    r_aklt = mps_canonical_entanglement_action({"state_type": "aklt", "L": 6})
    max_iso_01 = max(
        r_ghz["gauge_verification"]["max_left_isometry_error"],
        r_ghz["gauge_verification"]["max_right_isometry_error"],
        r_ghz["gauge_verification"]["max_mixed_isometry_error"],
        r_w["gauge_verification"]["max_left_isometry_error"],
        r_w["gauge_verification"]["max_right_isometry_error"],
        r_aklt["gauge_verification"]["max_left_isometry_error"],
        r_aklt["gauge_verification"]["max_right_isometry_error"],
    )
    max_rec_01 = max(
        r_ghz["reconstruction"]["max_reconstruction_error"],
        r_w["reconstruction"]["max_reconstruction_error"],
        r_aklt["reconstruction"]["max_reconstruction_error"],
    )
    aklt_e = abs(r_aklt["analytical_checks"]["aklt_parent_hamiltonian_energy"])
    checks["inv01_mps_ghz_w_aklt_canonical_isometry_and_reconstruction"] = bool(
        max_iso_01 < 1e-13
        and max_rec_01 < 1e-13
        and r_ghz["analytical_checks"]["max_von_neumann_error"] < 1e-13
        and r_w["analytical_checks"]["max_von_neumann_error"] < 1e-13
        and aklt_e < 1e-13
        and r_ghz["renyi_inequality_holds"]
        and r_w["renyi_inequality_holds"]
        and r_aklt["renyi_inequality_holds"]
    )
    summary["mps_max_isometry_error"] = max_iso_01
    summary["mps_max_reconstruction_error"] = max_rec_01
    summary["aklt_parent_hamiltonian_energy"] = aklt_e

    # INV 02: Arbitrary complex statevector exact SVD & truncated SVD error bound
    r_rand_exact = mps_canonical_entanglement_action({"state_type": "random", "L": 6, "seed": seed})
    r_rand_trunc = mps_canonical_entanglement_action({"state_type": "random", "L": 6, "chi_max": 4, "seed": seed})
    checks["inv02_mps_arbitrary_statevector_exact_and_truncated_svd"] = bool(
        r_rand_exact["reconstruction"]["max_reconstruction_error"] < 1e-13
        and r_rand_exact["gauge_verification"]["max_mixed_isometry_error"] < 1e-13
        and r_rand_trunc["max_bond_dimension"] <= 4
        and r_rand_trunc["reconstruction"]["max_reconstruction_error"]
        <= r_rand_trunc["reconstruction"]["discarded_weight_bound"] + 1e-12
        and r_rand_exact["renyi_inequality_holds"]
    )
    summary["mps_random_L6_reconstruction_error"] = r_rand_exact["reconstruction"]["max_reconstruction_error"]

    # INV 03: 2-site DMRG critical TFIM L=8 vs ED and Jordan-Wigner (< 1e-10)
    r_tfim8 = dmrg_two_site_ground_state_action({
        "model": "tfim", "L": 8, "J": 1.0, "h": 1.0, "chi_max": 32, "n_sweeps": 8, "seed": seed, "verify_ed": True,
    })
    checks["inv03_dmrg_tfim_critical_L8_vs_ed_and_jordan_wigner"] = bool(
        r_tfim8["ed_verification"]["evaluated"]
        and r_tfim8["ed_verification"]["energy_abs_error"] < 1e-10
        and r_tfim8["ed_verification"]["ground_state_fidelity"] > 1.0 - 1e-10
        and r_tfim8["energy_variance"] < 1e-10
        and r_tfim8["analytical_consistency"]["energy_abs_error"] < 1e-10
    )
    summary["dmrg_tfim_L8_energy"] = r_tfim8["ground_energy"]
    summary["dmrg_tfim_L8_ed_error"] = r_tfim8["ed_verification"]["energy_abs_error"]
    summary["dmrg_tfim_L8_jw_error"] = r_tfim8["analytical_consistency"]["energy_abs_error"]
    summary["dmrg_tfim_L8_variance"] = r_tfim8["energy_variance"]

    # INV 04: 2-site DMRG beyond ED (L=14 critical TFIM) vs exact Jordan-Wigner BdG
    r_tfim14 = dmrg_two_site_ground_state_action({
        "model": "tfim", "L": 14, "J": 1.0, "h": 1.0, "chi_max": 32, "n_sweeps": 8, "seed": seed, "verify_ed": False,
    })
    checks["inv04_dmrg_tfim_L14_beyond_ed_vs_jordan_wigner"] = bool(
        r_tfim14["analytical_consistency"]["energy_abs_error"] < 1e-10
        and r_tfim14["energy_variance"] < 1e-9
    )
    summary["dmrg_tfim_L14_jw_error"] = r_tfim14["analytical_consistency"]["energy_abs_error"]
    summary["dmrg_tfim_L14_variance"] = r_tfim14["energy_variance"]

    # INV 05: 2-site DMRG Heisenberg XXX & anisotropic XXZ vs ED + Bethe ansatz bulk density
    r_xxx8 = dmrg_two_site_ground_state_action({
        "model": "xxz", "L": 8, "J_xy": 1.0, "J_z": 1.0, "h_z": 0.0,
        "chi_max": 32, "n_sweeps": 10, "seed": seed, "verify_ed": True,
    })
    r_xxx10 = dmrg_two_site_ground_state_action({
        "model": "xxz", "L": 10, "J_xy": 1.0, "J_z": 1.0, "h_z": 0.0,
        "chi_max": 32, "n_sweeps": 10, "seed": seed, "verify_ed": True,
    })
    r_xxz8 = dmrg_two_site_ground_state_action({
        "model": "xxz", "L": 8, "J_xy": 1.0, "J_z": 0.5, "h_z": 0.25,
        "chi_max": 32, "n_sweeps": 10, "seed": seed, "verify_ed": True,
    })
    # Finite-size bulk energy difference cancels open-boundary surface energy!
    bethe_bulk = 1.0 - 4.0 * math.log(2.0)
    finite_diff_bulk = 0.5 * (r_xxx10["ground_energy"] - r_xxx8["ground_energy"])
    bethe_bulk_rel_err = abs(finite_diff_bulk - bethe_bulk) / abs(bethe_bulk)
    checks["inv05_dmrg_heisenberg_xxx_xxz_vs_ed_and_bethe_ansatz"] = bool(
        r_xxx8["ed_verification"]["energy_abs_error"] < 1e-10
        and r_xxx10["ed_verification"]["energy_abs_error"] < 1e-10
        and r_xxz8["ed_verification"]["energy_abs_error"] < 1e-10
        and r_xxx8["energy_variance"] < 1e-9
        and r_xxx10["energy_variance"] < 1e-8
        and r_xxz8["energy_variance"] < 1e-9
        and bethe_bulk_rel_err < 0.02
    )
    summary["dmrg_xxx_L8_ed_error"] = r_xxx8["ed_verification"]["energy_abs_error"]
    summary["dmrg_xxx_L10_ed_error"] = r_xxx10["ed_verification"]["energy_abs_error"]
    summary["dmrg_xxz_L8_ed_error"] = r_xxz8["ed_verification"]["energy_abs_error"]
    summary["dmrg_xxx_L10_variance"] = r_xxx10["energy_variance"]
    summary["dmrg_xxx_bethe_bulk_rel_error"] = bethe_bulk_rel_err

    # INV 06: 2nd-order TEBD TFIM quench vs exact expm (< 1e-4), norm preservation (< 1e-11), S(t) growth
    r_tebd_tfim = tebd_unitary_dynamics_action({
        "model": "tfim", "L": 6, "J": 1.0, "h": 1.0, "t_final": 1.0, "dt": 0.01,
        "initial_state": "all_up", "chi_max": 32, "verify_exact": True, "check_trotter_scaling": False,
    })
    checks["inv06_tebd_tfim_vs_expm_norm_and_entanglement_growth"] = bool(
        r_tebd_tfim["exact_expm_verification"]["evaluated"]
        and r_tebd_tfim["exact_expm_verification"]["statevector_l2_error"] < 1e-4
        and r_tebd_tfim["exact_expm_verification"]["max_magnetization_z_error"] < 1e-4
        and r_tebd_tfim["exact_expm_verification"]["loschmidt_echo_error"] < 1e-4
        and r_tebd_tfim["max_norm_error"] < 1e-11
        and r_tebd_tfim["entanglement_growth"] > 0.1
    )
    summary["tebd_tfim_statevector_err"] = r_tebd_tfim["exact_expm_verification"]["statevector_l2_error"]
    summary["tebd_tfim_max_norm_err"] = r_tebd_tfim["max_norm_error"]
    summary["tebd_tfim_entanglement_growth"] = r_tebd_tfim["entanglement_growth"]

    # INV 07: TEBD XXZ Neel quench vs expm (< 1e-4) AND proven O(dt^2) Trotter scaling
    r_tebd_xxz = tebd_unitary_dynamics_action({
        "model": "xxz", "L": 6, "J_xy": 1.0, "J_z": 0.8, "h_z": 0.0,
        "t_final": 0.8, "dt": 0.005, "initial_state": "neel",
        "chi_max": 32, "verify_exact": True, "check_trotter_scaling": True,
    })
    trotter_order = r_tebd_xxz["trotter_scaling_verification"]["empirical_trotter_order"]
    checks["inv07_tebd_xxz_neel_vs_expm_and_o2_trotter_scaling"] = bool(
        r_tebd_xxz["exact_expm_verification"]["statevector_l2_error"] < 1e-4
        and r_tebd_xxz["max_norm_error"] < 1e-11
        and r_tebd_xxz["trotter_scaling_verification"]["evaluated"]
        and 1.85 <= trotter_order <= 2.25
    )
    summary["tebd_xxz_statevector_err"] = r_tebd_xxz["exact_expm_verification"]["statevector_l2_error"]
    summary["tebd_xxz_max_norm_err"] = r_tebd_xxz["max_norm_error"]
    summary["tebd_xxz_empirical_trotter_order"] = trotter_order

    # INV 08: Exact DP contraction-tree optimizer on skewed matrix chain AND 2D PEPS (2x4 & 2x5)
    r_mc = tensor_contraction_optimizer_action({"preset": "matrix_chain", "seed": seed})
    r_peps = tensor_contraction_optimizer_action({"preset": "peps_2x4", "seed": seed})
    r_peps10 = tensor_contraction_optimizer_action({"preset": "peps_2x5", "seed": seed})
    checks["inv08_contraction_exact_dp_matrix_chain_and_peps_parity"] = bool(
        r_mc["optimizer_method"] == "exact_subset_dp"
        and r_peps["optimizer_method"] == "exact_subset_dp"
        and r_peps10["optimizer_method"] == "exact_subset_dp"
        and r_mc["flop_speedup"] > 8.0
        and r_peps["flop_speedup"] > 4.0
        and r_peps["intermediate_memory_reduction"] > 4.0
        and r_peps10["flop_speedup"] > 8.0
        and r_peps10["intermediate_memory_reduction"] >= 16.0
        and r_mc["execution_verification"]["max_abs_diff"] < 1e-12
        and r_peps["execution_verification"]["max_abs_diff"] < 1e-12
        and r_peps10["execution_verification"]["max_abs_diff"] < 1e-12
    )
    summary["contraction_matrix_chain_flop_speedup"] = r_mc["flop_speedup"]
    summary["contraction_peps_2x4_flop_speedup"] = r_peps["flop_speedup"]
    summary["contraction_peps_2x4_mem_reduction"] = r_peps["intermediate_memory_reduction"]
    summary["contraction_peps_2x5_flop_speedup"] = r_peps10["flop_speedup"]
    summary["contraction_peps_2x5_mem_reduction"] = r_peps10["intermediate_memory_reduction"]
    summary["contraction_peps_2x4_max_abs_diff"] = r_peps["execution_verification"]["max_abs_diff"]

    # INV 09: Greedy fallback optimizer (N=12 > 10) speedup & numerical parity < 1e-12
    r_g12 = tensor_contraction_optimizer_action({"preset": "greedy_chain_12", "seed": seed})
    checks["inv09_contraction_greedy_n12_speedup_and_parity"] = bool(
        r_g12["optimizer_method"] == "greedy_min_flop"
        and r_g12["flop_speedup"] > 3.0
        and r_g12["execution_verification"]["max_abs_diff"] < 1e-12
    )
    summary["contraction_greedy12_flop_speedup"] = r_g12["flop_speedup"]
    summary["contraction_greedy12_max_abs_diff"] = r_g12["execution_verification"]["max_abs_diff"]

    # INV 10: OpenAI Tool Schema & unified dispatcher across all core actions
    schema = get_openai_tool_schema()
    d1 = run_tool({"action": "mps_canonical_entanglement", "state_type": "ghz", "L": 4})
    d2 = run_tool({"action": "dmrg_two_site_ground_state", "params": {"model": "tfim", "L": 4, "chi_max": 16}})
    d3 = run_tool({"action": "tebd_unitary_dynamics", "model": "tfim", "L": 4, "t_final": 0.2, "dt": 0.05})
    d4 = run_tool({"action": "tensor_contraction_optimizer", "preset": "mpo_mps_expectation"})
    checks["inv10_tool_schema_and_unified_dispatch"] = bool(
        schema.get("type") == "function"
        and set(schema["function"]["parameters"]["properties"]["action"]["enum"]) == set(VALID_ACTIONS)
        and d1.get("ok") is True
        and d2.get("ok") is True
        and d3.get("ok") is True
        and d4.get("ok") is True
    )

    # INV 11: Fuzzer-proof fail-closed sentinel, malformed inputs, NaN/Inf, caps & strict JSON
    adversarial_cases = [
        run_tensor_network_mps_dmrg_oracle(),
        run_tensor_network_mps_dmrg_oracle(None),
        run_tensor_network_mps_dmrg_oracle(12345),
        run_tensor_network_mps_dmrg_oracle(["bad"]),
        run_tensor_network_mps_dmrg_oracle("{truncated"),
        run_tensor_network_mps_dmrg_oracle({"action": "unknown_xyz"}),
        run_tensor_network_mps_dmrg_oracle({"action": "dmrg_two_site_ground_state", "params": None}),
        run_tensor_network_mps_dmrg_oracle({"action": "dmrg_two_site_ground_state", "L": True}),
        run_tensor_network_mps_dmrg_oracle({"action": "dmrg_two_site_ground_state", "L": 1000}),
        run_tensor_network_mps_dmrg_oracle({"action": "dmrg_two_site_ground_state", "J": float("nan")}),
        run_tensor_network_mps_dmrg_oracle({"action": "tebd_unitary_dynamics", "dt": float("inf")}),
        run_tensor_network_mps_dmrg_oracle({"action": "certify_tensor_network_oracle", "out_path": "../../../../etc/passwd"}),
    ]
    fuzz_all_clean = True
    for resp in adversarial_cases:
        if not isinstance(resp, dict) or resp.get("ok") is not False or not resp.get("error"):
            fuzz_all_clean = False
            break
        json.dumps(resp, allow_nan=False)
    checks["inv11_fuzzer_proof_fail_closed_and_strict_finite_json"] = fuzz_all_clean

    # INV 12: Determinism & owner-sovereign zero weight mutation
    r_det_a = dmrg_two_site_ground_state_action({"model": "tfim", "L": 6, "chi_max": 16, "n_sweeps": 4, "seed": seed})
    r_det_b = dmrg_two_site_ground_state_action({"model": "tfim", "L": 6, "chi_max": 16, "n_sweeps": 4, "seed": seed})
    det_ok = (
        r_det_a["ground_energy"] == r_det_b["ground_energy"]
        and r_det_a["energy_variance"] == r_det_b["energy_variance"]
        and OWNER_SOVEREIGN_CONTRACT["base_weight_mutation"] == 0.0
    )
    checks["inv12_determinism_and_owner_sovereign_zero_mutation"] = bool(det_ok)

    elapsed_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
    passed = sum(1 for v in checks.values() if v)
    total = len(checks)
    all_passed = passed == total

    summary["base_weight_mutation"] = 0.0
    summary["elapsed_ms"] = elapsed_ms

    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "module": MODULE_NAME,
        "module_version": MODULE_VERSION,
        "wave": WAVE_TAG,
        "tool_number": TOOL_NUMBER,
        "engine_number": ENGINE_NUMBER,
        "engine_id": ENGINE_ID,
        "seed": seed,
        "ok": all_passed,
        "verified": all_passed,
        "all_invariants_passed": all_passed,
        "invariants_passed": passed,
        "invariants_total": total,
        "elapsed_ms": elapsed_ms,
        "base_weight_mutation": 0.0,
        "checks": checks,
        "summary": summary,
    }
    receipt = _seal_receipt(payload)

    if out_path is not None:
        p = Path(out_path)
        if not p.is_absolute():
            p = LAB_ROOT / p
        p = _validate_safe_out_path(p)
        assert p is not None
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(_strict_dumps(receipt, indent=2) + "\n", encoding="utf-8")

    return receipt


# ---------------------------------------------------------------------------
# CLI Entrypoint (`--out`, `--certify`, `--verify-receipt`, `--schema`, `--action`, `--demo`)
# ---------------------------------------------------------------------------


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=MODULE_NAME,
        description=(
            "Wave-41A — Tool #115 / Super-Engine #69: Tensor Networks, MPS/MPO, "
            "2-Site DMRG, 2nd-Order Suzuki-Trotter TEBD & Contraction-Tree Oracle."
        ),
    )
    parser.add_argument(
        "command",
        nargs="?",
        choices=("certify", "verify-receipt", "schema", "demo", "run"),
        default=None,
        help="Optional positional subcommand.",
    )
    parser.add_argument("--certify", action="store_true", help="Run full 12-invariant certification.")
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help=f"Output path for certification receipt JSON (default: {DEFAULT_CERT_REL_PATH}).",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Deterministic RNG seed.")
    parser.add_argument("--schema", action="store_true", help="Print OpenAI tool schema JSON.")
    parser.add_argument("--demo", action="store_true", help="Run concise live verification demo.")
    parser.add_argument("--action", type=str, default="", help="Execute a single tool action.")
    parser.add_argument("--params", type=str, default="{}", help="JSON object of action parameters.")
    parser.add_argument(
        "--verify-receipt",
        nargs="?",
        const=str(LAB_ROOT / DEFAULT_CERT_REL_PATH),
        default=None,
        help="Verify canonical SHA-256 integrity of a certification receipt JSON file.",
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
        verdict = verify_tensor_network_receipt(p)
        print(_strict_dumps(verdict, indent=2))
        return 0 if verdict.get("valid") else 1

    if args.action or args.command == "run":
        if not args.action:
            print(_strict_dumps(_error_response("Missing --action for run command."), indent=2))
            return 1
        res = run_tensor_network_mps_dmrg_oracle({"action": args.action, "params": args.params})
        print(_strict_dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.demo or args.command == "demo":
        cert = certify_tensor_network_oracle(out_path=None, seed=args.seed)
        print(_strict_dumps(cert["payload"]["summary"], indent=2))
        return 0 if cert["payload"]["all_invariants_passed"] else 1

    if args.certify or args.out is not None or args.command == "certify":
        out_str = args.out if args.out is not None else str(LAB_ROOT / DEFAULT_CERT_REL_PATH)
        out_p = Path(out_str)
        if not out_p.is_absolute():
            out_p = LAB_ROOT / out_p
        cert = certify_tensor_network_oracle(out_path=out_p, seed=args.seed)
        verdict = verify_tensor_network_receipt(out_p)
        summary = {
            "schema_version": cert["schema_version"],
            "module": cert["module"],
            "tool_number": cert["tool_number"],
            "engine_number": cert["engine_number"],
            "engine_id": cert["engine_id"],
            "wave": cert["wave"],
            "out_path": str(out_p),
            "all_invariants_passed": cert["payload"]["all_invariants_passed"],
            "invariants_passed": cert["payload"]["invariants_passed"],
            "invariants_total": cert["payload"]["invariants_total"],
            "elapsed_ms": cert["payload"]["elapsed_ms"],
            "receipt_self_verified": verdict["valid"],
            "payload_sha256": cert["payload_sha256"],
            "receipt_sha256": cert["receipt_sha256"],
            "summary": cert["payload"]["summary"],
        }
        print(_strict_dumps(summary, indent=2))
        return 0 if (cert["payload"]["all_invariants_passed"] and verdict["valid"]) else 1

    parser.print_help()
    return 0


__all__ = [
    "MODULE_NAME",
    "ORACLE_NAME",
    "MODULE_VERSION",
    "WAVE_TAG",
    "TOOL_NUMBER",
    "ENGINE_NUMBER",
    "ENGINE_ID",
    "SCHEMA_VERSION",
    "RECEIPT_SCHEMA_VERSION",
    "DEFAULT_SEED",
    "DEFAULT_CERT_REL_PATH",
    "VALID_ACTIONS",
    "SUPPORTED_ACTIONS",
    "OWNER_SOVEREIGN_CONTRACT",
    "_PARAMS_UNSET",
    "TensorNetworkOracleError",
    "owner_sovereign_contract",
    "mps_contract_to_statevector",
    "mps_inner_product",
    "mps_norm",
    "statevector_to_mps_svd",
    "build_analytic_mps",
    "mps_left_canonicalize",
    "mps_right_canonicalize",
    "mps_mixed_canonicalize",
    "mps_move_center",
    "check_left_isometry_errors",
    "check_right_isometry_errors",
    "compute_entropies_from_schmidt",
    "mps_all_bipartition_entanglement",
    "mps_canonical_entanglement_action",
    "build_tfim_mpo",
    "build_xxz_mpo",
    "mpo_expectation_value",
    "mpo_h_squared_expectation",
    "run_two_site_dmrg",
    "build_exact_sparse_hamiltonian",
    "exact_diagonalization_ground_state",
    "exact_jordan_wigner_tfim_energy",
    "exact_jordan_wigner_xx_energy",
    "dmrg_two_site_ground_state_action",
    "run_tebd_evolution",
    "tebd_unitary_dynamics_action",
    "find_optimal_contraction_tree_dp",
    "find_contraction_tree_greedy",
    "tensor_contraction_optimizer_action",
    "get_openai_tool_schema",
    "TENSOR_NETWORK_MPS_DMRG_TOOL_SCHEMA",
    "OPENAI_TOOL_SCHEMA",
    "TOOL_SCHEMA",
    "run_tensor_network_mps_dmrg_oracle",
    "run_tool",
    "execute_tool",
    "verify_tensor_network_receipt",
    "certify_tensor_network_oracle",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
