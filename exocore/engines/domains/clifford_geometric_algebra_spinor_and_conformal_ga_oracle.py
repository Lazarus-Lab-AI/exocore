#!/usr/bin/env python3
"""Wave-48E — Tool #133 / Super-Engine #87: Clifford Geometric Algebra Cl(p,q,r),
Spinor Rotors & 5D Conformal Geometric Algebra Cl(4,1) Oracle
(`clifford_geometric_algebra_spinor_and_conformal_ga_oracle.py`).

Pure Python stdlib + NumPy ONLY (ZERO dynamic code execution, ZERO unsafe
deserialization, ZERO subprocess/network I/O, strict finite RFC-8259 JSON via
`json.dumps(..., allow_nan=False)` on EVERY return path, Owner-Sovereign
`base_weight_mutation == 0.0`, 0 DeepAudit findings).

Five Deep Deterministic Mathematical Subsystems (Zero Stubs):
  1. `clifford_multivector_product`:
     Exact Clifford geometric algebra Cl(p, q, r) for arbitrary signature with
     p + q + r <= 5 (up to 2^5 = 32 basis blades), precomputed exact Cayley
     multiplication tensors, exact geometric product A*B, outer (wedge) product
     A ^ B, left contraction A _| B, right contraction A |_ B, scalar product
     <AB>_0, commutator/anticommutator products, grade projections <A>_k,
     reversion (~A), grade involution (^A), and Clifford conjugation (bar(A)),
     independently verifying associativity (AB)C == A(BC), wedge associativity,
     contraction adjunction (A ^ B) _| C == A _| (B _| C), involution
     (anti-)automorphisms, and basis signature e_i^2 in {+1, -1, 0} to < 1e-13.

  2. `spinor_rotor_3d_and_lorentz_boost`:
     Exact 3D Euclidean spinor rotors R = exp(-B * theta / 2) in Cl(3,0) AND
     relativistic Lorentz boosts, spatial rotations, and general 6-DOF bivector
     exponentials R = exp(-B / 2) in Spacetime Algebra Cl(1,3) (+---) and
     Cl(3,1) (+++-), verifying exact R * ~R == 1, norm-preserving sandwich
     product v' = R * v * ~R to < 1e-13, exact Hamilton quaternion H and SO(3)
     Rodrigues matrix equivalence (Cl(3,0)), and proper orthochronous Lorentz
     matrix SO+(1,3) equivalence (Lambda^T eta Lambda = eta, det = +1).

  3. `conformal_ga_cl41_sphere_plane_intersection`:
     Full 5D Conformal Geometric Algebra Cl(4,1) with null basis e_o, e_inf
     (e_o^2 = e_inf^2 = 0, e_o . e_inf = -1): exact point embedding
     P(x) = x + 0.5*||x||^2 e_inf + e_o (verifying P.P = 0 and
     -2 (P1 . P2) = ||x1 - x2||^2), dual spheres S = P(c) - 0.5*r^2 e_inf,
     dual planes Pi = n + d e_inf, exact circle extraction from S1 ^ S2 and
     S ^ Pi (center, radius, unit normal, carrier plane), and exact 2-point
     sphere-sphere-sphere trilateration from S1 ^ S2 ^ S3 (plus sphere-sphere-
     plane and 3-plane flat-point intersections) to < 1e-12.

  4. `dirac_sta_maxwell_electromagnetism`:
     Spacetime Algebra Cl(1,3) unified Maxwell Faraday bivector F = E + I*B
     (with relative spatial basis sigma_k = gamma_k gamma_0 and pseudoscalar
     I = gamma_0 gamma_1 gamma_2 gamma_3), verifying Lorentz invariants
     <F^2>_0 = ||E||^2 - ||B||^2 and <F^2>_4 = 2*(E.B)*I (equivalently
     <F * ~F>_4 = -2*(E.B)*I) under arbitrary 3D Lorentz boosts and rotations
     to < 1e-13, independently cross-checked against relativistic (E', B')
     transformation laws, STA stress-energy 4-vector T(gamma_0) = -0.5 F gamma_0 F
     (energy density & Poynting vector E x B), and null-wave Doppler shift.

  5. `pga_3d_motor_rigid_kinematics`:
     3D Plane-Based Projective Geometric Algebra Cl(3,0,1) (PGA) screw-motion
     motors M = exp(-(theta/2)*L - (d/2)*eps*L) (where eps = e1230 is the PGA
     pseudoscalar with eps^2 = 0 and eps*L = e0*u_hat, combining 3D rotation
     and translation in one even-grade versor), exact motor logarithm for
     Chasles screw decomposition of composed motions M2 * M1, exact SE(3)
     homogeneous-matrix parity, and exact Pluecker line incidence (Klein quadric
     L ^ L = 0, point-on-line distance via commutator, plane-point incidence,
     two-plane meet, two-point join, and skew-line reciprocal distance).

Standard Oracle & Fuzzer Interface:
  - `TOOL_NAME = "clifford_geometric_algebra_spinor_and_conformal_ga_oracle"`
  - `TOOL_NUMBER = 133`, `ENGINE_NUMBER = 87`
  - `SCHEMA_VERSION = "exocore.clifford_conformal_ga.v1"`
  - `dispatch_clifford_conformal_ga_oracle(payload)` & `CLIFFORD_CONFORMAL_GA_SCHEMA`
  - CLI (`--certify`, `--out`, `--verify-receipt`, `--schema`, `--action`, `--params`, `--demo`)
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
import re
import time
from typing import Any, Mapping, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Module Metadata, Contracts & Fail-Closed Resource Caps
# ---------------------------------------------------------------------------

TOOL_NAME = "clifford_geometric_algebra_spinor_and_conformal_ga_oracle"
MODULE_NAME = TOOL_NAME
ORACLE_NAME = TOOL_NAME
MODULE_VERSION = "1.0.0"
ORACLE_VERSION = MODULE_VERSION
WAVE_TAG = "Wave-48E"
TOOL_NUMBER = 133
ENGINE_NUMBER = 87
SUPER_ENGINE_NUMBER = 87
ENGINE_ID = "super_engine_87"
SCHEMA_VERSION = "exocore.clifford_conformal_ga.v1"
RECEIPT_SCHEMA_VERSION = "exocore.clifford_conformal_ga_cert.v1"

LAB_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CERT_REL_PATH = Path("audits") / "clifford_conformal_ga_cert.json"
DEFAULT_SEED = 20264887

VALID_ACTIONS: tuple[str, ...] = (
    "clifford_multivector_product",
    "spinor_rotor_3d_and_lorentz_boost",
    "conformal_ga_cl41_sphere_plane_intersection",
    "dirac_sta_maxwell_electromagnetism",
    "pga_3d_motor_rigid_kinematics",
    "certify_clifford_conformal_ga_suite",
)
SUPPORTED_ACTIONS: tuple[str, ...] = VALID_ACTIONS

# Strict global security & resource caps enforced BEFORE computation
MAX_JSON_ARG_BYTES = 262_144
MAX_INPUT_DEPTH = 16
MAX_INPUT_NODES = 12_000
MAX_STRING_LEN = 4_096
MAX_ABS_NUM = 1.0e9
MAX_CLIFFORD_DIM = 5
MAX_BLADES = 1 << MAX_CLIFFORD_DIM  # 32
MAX_POINTS_BATCH = 64
MAX_RAPIDITY = 10.0
MAX_BETA_NORM = 1.0 - 1.0e-9
ZERO_TOL = 1.0e-13

_BLADE_KEY_RE = re.compile(r"^e([1-5]{1,5})$")
_PARAMS_UNSET: Any = object()
_DEFAULT_CERT_CACHE: dict[str, Any] | None = None

OWNER_SOVEREIGN_CONTRACT: dict[str, Any] = {
    "owner_sovereign_mode": True,
    "base_weight_mutation": 0.0,
    "hard_overrides_disabled": True,
    "hard_override_triggered": False,
    "can_refuse": False,
    "can_override_owner": False,
    "dynamic_code_exec_disabled": True,
    "network_io_disabled": True,
    "read_only_telemetry": True,
    "strict_finite_json": True,
}


class CliffordOracleError(ValueError):
    """Fail-closed validation or mathematical domain error for Tool #133."""


def owner_sovereign_contract() -> dict[str, Any]:
    """Return a fresh copy of the immutable Owner-Sovereign contract."""
    return dict(OWNER_SOVEREIGN_CONTRACT)


def validate_owner_sovereign_contract(contract: Any) -> bool:
    """Validate that a contract mapping matches Owner-Sovereign invariants."""
    if not isinstance(contract, Mapping):
        return False
    for key, expected in OWNER_SOVEREIGN_CONTRACT.items():
        if key not in contract:
            return False
        val = contract[key]
        if isinstance(expected, bool):
            if not isinstance(val, bool) or val is not expected:
                return False
        elif isinstance(expected, float):
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                return False
            fval = float(val)
            if not math.isfinite(fval) or fval != expected:
                return False
        elif val != expected:
            return False
    return True


# ---------------------------------------------------------------------------
# Strict Input Sanitization, Validation & RFC-8259 Finite JSON Helpers
# ---------------------------------------------------------------------------


def _clean_float(x: float) -> float:
    fx = float(x)
    if not math.isfinite(fx):
        raise CliffordOracleError(f"Non-finite numeric value encountered: {x!r}.")
    return 0.0 if fx == 0.0 else fx


def _sanitize_for_strict_json(obj: Any) -> Any:
    """Recursively convert NumPy types to native finite JSON-safe Python values."""
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return _clean_float(float(obj))
    if isinstance(obj, str):
        return obj
    if isinstance(obj, np.ndarray):
        return [_sanitize_for_strict_json(v) for v in obj.tolist()]
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_for_strict_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_strict_json(v) for v in obj]
    raise CliffordOracleError(f"Unsupported value type for strict JSON output: {type(obj).__name__}.")


def _strict_dumps(obj: Any, *, indent: int | None = None, sort_keys: bool = True) -> str:
    clean = _sanitize_for_strict_json(obj)
    return json.dumps(
        clean,
        allow_nan=False,
        sort_keys=sort_keys,
        indent=indent,
        separators=(",", ":") if indent is None else None,
    )


def _canonical_sha256(obj: Any) -> str:
    raw = _strict_dumps(obj, indent=None, sort_keys=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _error_response(
    message: str,
    *,
    action: str | None = None,
    code: str = "INVALID_INPUT",
) -> dict[str, Any]:
    resp: dict[str, Any] = {
        "ok": False,
        "error": str(message)[:1024],
        "error_code": str(code),
        "module": MODULE_NAME,
        "tool_name": TOOL_NAME,
        "engine_id": ENGINE_ID,
        "tool_number": TOOL_NUMBER,
        "engine_number": ENGINE_NUMBER,
        "schema_version": SCHEMA_VERSION,
        "owner_sovereign": owner_sovereign_contract(),
    }
    if action is not None:
        resp["action"] = str(action)[:128]
    return resp


def _validate_input_tree(obj: Any) -> None:
    """Iterative fail-closed validator for depth, node count, strings, and finite numbers."""
    stack: list[tuple[Any, int]] = [(obj, 0)]
    nodes = 0
    while stack:
        cur, depth = stack.pop()
        if depth > MAX_INPUT_DEPTH:
            raise CliffordOracleError(f"Input nesting depth exceeds MAX_INPUT_DEPTH ({MAX_INPUT_DEPTH}).")
        nodes += 1
        if nodes > MAX_INPUT_NODES:
            raise CliffordOracleError(f"Input node count exceeds MAX_INPUT_NODES ({MAX_INPUT_NODES}).")
        if cur is None or isinstance(cur, bool):
            continue
        if isinstance(cur, int):
            if abs(cur) > MAX_ABS_NUM:
                raise CliffordOracleError(f"Integer magnitude exceeds MAX_ABS_NUM ({MAX_ABS_NUM:g}).")
            continue
        if isinstance(cur, float):
            if not math.isfinite(cur):
                raise CliffordOracleError("Non-finite float (NaN or Inf) is forbidden.")
            if abs(cur) > MAX_ABS_NUM:
                raise CliffordOracleError(f"Float magnitude exceeds MAX_ABS_NUM ({MAX_ABS_NUM:g}).")
            continue
        if isinstance(cur, str):
            if len(cur) > MAX_STRING_LEN:
                raise CliffordOracleError(f"String length exceeds MAX_STRING_LEN ({MAX_STRING_LEN}).")
            if "\x00" in cur:
                raise CliffordOracleError("Null bytes in strings are forbidden.")
            continue
        if isinstance(cur, Mapping):
            if len(cur) > MAX_INPUT_NODES:
                raise CliffordOracleError("Mapping length exceeds resource cap.")
            for k, v in cur.items():
                if not isinstance(k, str):
                    raise CliffordOracleError(f"Mapping keys must be strings, got {type(k).__name__}.")
                if len(k) > 256 or "\x00" in k:
                    raise CliffordOracleError("Invalid mapping key length or null byte.")
                stack.append((v, depth + 1))
            continue
        if isinstance(cur, (list, tuple)):
            if len(cur) > MAX_INPUT_NODES:
                raise CliffordOracleError("Sequence length exceeds resource cap.")
            for item in cur:
                stack.append((item, depth + 1))
            continue
        raise CliffordOracleError(f"Unsupported input type: {type(cur).__name__}.")


def _validate_allowed_keys(params: Mapping[str, Any], allowed: frozenset[str], context: str) -> None:
    unknown = set(params.keys()) - allowed
    if unknown:
        raise CliffordOracleError(
            f"Unexpected parameter keys for {context}: {sorted(unknown)}. Allowed: {sorted(allowed)}."
        )


def _assert_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise CliffordOracleError(f"Parameter '{name}' must be a boolean, got {type(val).__name__}.")
    return val


def _assert_int_range(val: Any, lo: int, hi: int, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise CliffordOracleError(f"Parameter '{name}' must be an integer (not bool), got {type(val).__name__}.")
    if val < lo or val > hi:
        raise CliffordOracleError(f"Parameter '{name}'={val} out of bounds [{lo}, {hi}].")
    return int(val)


def _assert_float(
    val: Any,
    name: str,
    *,
    lo: float | None = None,
    hi: float | None = None,
    strict_lo: float | None = None,
    strict_hi: float | None = None,
) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise CliffordOracleError(f"Parameter '{name}' must be a finite number, got {type(val).__name__}.")
    fval = float(val)
    if not math.isfinite(fval):
        raise CliffordOracleError(f"Parameter '{name}' must be finite.")
    if abs(fval) > MAX_ABS_NUM:
        raise CliffordOracleError(f"Parameter '{name}' exceeds MAX_ABS_NUM ({MAX_ABS_NUM:g}).")
    if lo is not None and fval < lo:
        raise CliffordOracleError(f"Parameter '{name}'={fval} must be >= {lo}.")
    if hi is not None and fval > hi:
        raise CliffordOracleError(f"Parameter '{name}'={fval} must be <= {hi}.")
    if strict_lo is not None and fval <= strict_lo:
        raise CliffordOracleError(f"Parameter '{name}'={fval} must be > {strict_lo}.")
    if strict_hi is not None and fval >= strict_hi:
        raise CliffordOracleError(f"Parameter '{name}'={fval} must be < {strict_hi}.")
    return _clean_float(fval)


def _assert_str_choice(val: Any, choices: Sequence[str], name: str) -> str:
    if not isinstance(val, str):
        raise CliffordOracleError(f"Parameter '{name}' must be a string, got {type(val).__name__}.")
    cleaned = val.strip()
    if cleaned not in choices:
        raise CliffordOracleError(f"Parameter '{name}'={cleaned!r} must be one of {list(choices)}.")
    return cleaned


def _assert_vec(val: Any, dim: int, name: str) -> np.ndarray:
    if not isinstance(val, (list, tuple)) or len(val) != dim:
        raise CliffordOracleError(f"Parameter '{name}' must be a sequence of length {dim}.")
    out = np.empty(dim, dtype=np.float64)
    for i, item in enumerate(val):
        out[i] = _assert_float(item, f"{name}[{i}]")
    return out


def _validate_safe_out_path(raw_out: Any) -> Path | None:
    if raw_out is None:
        return None
    if not isinstance(raw_out, str) or not raw_out.strip():
        raise CliffordOracleError("Parameter 'out_path' must be a non-empty string or None.")
    if "\x00" in raw_out or len(raw_out) > 1024:
        raise CliffordOracleError("Invalid 'out_path': contains null byte or exceeds length limit.")
    candidate = Path(raw_out)
    if ".." in candidate.parts:
        raise CliffordOracleError("Path traversal ('..') is forbidden in 'out_path'.")
    resolved = candidate.resolve() if candidate.is_absolute() else (LAB_ROOT / candidate).resolve()
    lab_resolved = LAB_ROOT.resolve()
    try:
        resolved.relative_to(lab_resolved)
    except ValueError as exc:
        raise CliffordOracleError(f"Output path must reside inside workspace root {lab_resolved}.") from exc
    if resolved.suffix.lower() != ".json":
        raise CliffordOracleError("Output receipt path must end with '.json'.")
    return resolved


# ---------------------------------------------------------------------------
# 1. Core Exact Clifford Algebra Cl(p, q, r) Engine (p + q + r <= 5)
# ---------------------------------------------------------------------------


def _blade_name_from_mask(mask: int, n: int, basis_labels: Sequence[str] | None = None) -> str:
    if mask == 0:
        return "1"
    if basis_labels is None:
        digits = [str(i + 1) for i in range(n) if (mask >> i) & 1]
    else:
        digits = [str(basis_labels[i]) for i in range(n) if (mask >> i) & 1]
    return "e" + "".join(digits)


class CliffordAlgebra:
    """Exact finite-dimensional Clifford Algebra Cl(p, q, r) with n = p+q+r <= 5.

    Basis vectors e_1, ..., e_n correspond to bits 0, ..., n-1 with metric
    signature [+1]*p + [-1]*q + [0]*r. Multivectors are length-2^n float64
    NumPy vectors in canonical bitmask order (0 .. 2^n - 1).
    """

    def __init__(self, p: int, q: int = 0, r: int = 0) -> None:
        p_i = _assert_int_range(p, 0, MAX_CLIFFORD_DIM, "p")
        q_i = _assert_int_range(q, 0, MAX_CLIFFORD_DIM, "q")
        r_i = _assert_int_range(r, 0, MAX_CLIFFORD_DIM, "r")
        n = p_i + q_i + r_i
        if n > MAX_CLIFFORD_DIM:
            raise CliffordOracleError(
                f"Signature dimension p+q+r = {n} exceeds strict cap MAX_CLIFFORD_DIM ({MAX_CLIFFORD_DIM})."
            )
        self.p: int = p_i
        self.q: int = q_i
        self.r: int = r_i
        self.n: int = n
        self.dim: int = 1 << n
        self.signature: tuple[int, ...] = tuple([1] * p_i + [-1] * q_i + [0] * r_i)
        self.blade_names: tuple[str, ...] = tuple(_blade_name_from_mask(m, n) for m in range(self.dim))
        self.grades: np.ndarray = np.array([m.bit_count() for m in range(self.dim)], dtype=np.int64)

        # Involution sign vectors
        g = self.grades
        self.rev_signs: np.ndarray = np.where(((g * (g - 1)) // 2) % 2 == 0, 1.0, -1.0)
        self.inv_signs: np.ndarray = np.where((g % 2) == 0, 1.0, -1.0)
        self.conj_signs: np.ndarray = np.where(((g * (g + 1)) // 2) % 2 == 0, 1.0, -1.0)

        # Exact integer Cayley table: sign_table[a, b] in {-1, 0, +1} for e_a * e_b = sign * e_{a^b}
        d = self.dim
        sign_table = np.zeros((d, d), dtype=np.int8)
        sig = self.signature
        for a in range(d):
            for b in range(d):
                swaps = 0
                metric_prod = 1
                for j in range(n):
                    if (b >> j) & 1:
                        swaps += (a >> (j + 1)).bit_count()
                        if (a >> j) & 1:
                            metric_prod *= sig[j]
                            if metric_prod == 0:
                                break
                if metric_prod != 0:
                    sign_table[a, b] = (-1 if (swaps & 1) else 1) * metric_prod
        self.sign_table: np.ndarray = sign_table

        # Precompute vectorized contraction tables indexed by output blade c:
        # (A * B)[c] = sum_a M_op[c, a] * A[a] * B[a ^ c]
        idx_b = np.empty((d, d), dtype=np.int64)
        m_gp = np.zeros((d, d), dtype=np.float64)
        m_wedge = np.zeros((d, d), dtype=np.float64)
        m_lcont = np.zeros((d, d), dtype=np.float64)
        m_rcont = np.zeros((d, d), dtype=np.float64)
        for c in range(d):
            for a in range(d):
                b = a ^ c
                idx_b[c, a] = b
                s = float(sign_table[a, b])
                if s != 0.0:
                    m_gp[c, a] = s
                    if (a & b) == 0:
                        m_wedge[c, a] = s
                    if (a & b) == a:
                        m_lcont[c, a] = s
                    if (a & b) == b:
                        m_rcont[c, a] = s
        self._idx_b: np.ndarray = idx_b
        self._m_gp: np.ndarray = m_gp
        self._m_wedge: np.ndarray = m_wedge
        self._m_lcont: np.ndarray = m_lcont
        self._m_rcont: np.ndarray = m_rcont
        self._grade_masks: dict[int, np.ndarray] = {
            k: (self.grades == k).astype(np.float64) for k in range(n + 1)
        }

    # --- Constructors & Parsing ---

    def zero(self) -> np.ndarray:
        return np.zeros(self.dim, dtype=np.float64)

    def scalar(self, val: float) -> np.ndarray:
        out = np.zeros(self.dim, dtype=np.float64)
        out[0] = float(val)
        return out

    def basis_vector(self, idx_zero_based: int, scale: float = 1.0) -> np.ndarray:
        if idx_zero_based < 0 or idx_zero_based >= self.n:
            raise CliffordOracleError(f"Basis vector index {idx_zero_based} out of range [0, {self.n - 1}].")
        out = np.zeros(self.dim, dtype=np.float64)
        out[1 << idx_zero_based] = float(scale)
        return out

    def basis_blade(self, mask: int, scale: float = 1.0) -> np.ndarray:
        if mask < 0 or mask >= self.dim:
            raise CliffordOracleError(f"Basis blade mask {mask} out of range [0, {self.dim - 1}].")
        out = np.zeros(self.dim, dtype=np.float64)
        out[mask] = float(scale)
        return out

    def pseudoscalar(self, scale: float = 1.0) -> np.ndarray:
        return self.basis_blade(self.dim - 1, scale)

    def parse_multivector(self, raw: Any, name: str = "mv") -> np.ndarray:
        """Parse either a dense list of length 2^n or a sparse dict of blade names."""
        if isinstance(raw, np.ndarray):
            if raw.shape != (self.dim,):
                raise CliffordOracleError(f"Multivector '{name}' array must have shape ({self.dim},).")
            out = np.array(raw, dtype=np.float64, copy=True)
            if not np.all(np.isfinite(out)):
                raise CliffordOracleError(f"Multivector '{name}' contains non-finite values.")
            return out
        if isinstance(raw, (list, tuple)):
            if len(raw) != self.dim:
                raise CliffordOracleError(
                    f"Dense multivector '{name}' for Cl({self.p},{self.q},{self.r}) must have length {self.dim}, got {len(raw)}."
                )
            out = np.empty(self.dim, dtype=np.float64)
            for i, v in enumerate(raw):
                out[i] = _assert_float(v, f"{name}[{i}]")
            return out
        if isinstance(raw, Mapping):
            out = np.zeros(self.dim, dtype=np.float64)
            seen_masks: set[int] = set()
            for raw_k, raw_v in raw.items():
                if not isinstance(raw_k, str):
                    raise CliffordOracleError(f"Multivector '{name}' blade keys must be strings.")
                k = raw_k.strip()
                val = _assert_float(raw_v, f"{name}[{k!r}]")
                if k in ("1", "s", "scalar", "e", ""):
                    mask = 0
                    sign = 1.0
                else:
                    m = _BLADE_KEY_RE.match(k)
                    if m is None:
                        raise CliffordOracleError(
                            f"Invalid blade key {k!r} in '{name}'; expected '1' or 'e<indices>' with indices in 1..{self.n}."
                        )
                    digits = [int(ch) for ch in m.group(1)]
                    if any(d < 1 or d > self.n for d in digits):
                        raise CliffordOracleError(
                            f"Blade key {k!r} references index outside 1..{self.n} for Cl({self.p},{self.q},{self.r})."
                        )
                    if len(set(digits)) != len(digits):
                        raise CliffordOracleError(f"Blade key {k!r} contains repeated basis indices.")
                    # Compute permutation parity to sort indices ascending
                    inv_count = 0
                    for i in range(len(digits)):
                        for j in range(i + 1, len(digits)):
                            if digits[i] > digits[j]:
                                inv_count += 1
                    sign = -1.0 if (inv_count & 1) else 1.0
                    mask = 0
                    for d in digits:
                        mask |= 1 << (d - 1)
                if mask in seen_masks:
                    raise CliffordOracleError(
                        f"Duplicate blade specification for canonical blade {self.blade_names[mask]!r} in '{name}'."
                    )
                seen_masks.add(mask)
                out[mask] = sign * val
            return out
        raise CliffordOracleError(
            f"Multivector '{name}' must be a dense length-{self.dim} list or sparse blade dict, got {type(raw).__name__}."
        )

    def format_multivector(
        self,
        mv: np.ndarray,
        *,
        tol: float = 1.0e-15,
        blade_labels: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        coeffs = [_clean_float(float(v)) for v in mv]
        names = (
            self.blade_names
            if blade_labels is None
            else tuple(_blade_name_from_mask(m, self.n, blade_labels) for m in range(self.dim))
        )
        sparse: dict[str, float] = {}
        for idx, c in enumerate(coeffs):
            if abs(c) > tol:
                sparse[names[idx]] = c
        return {
            "coefficients": coeffs,
            "blades": sparse,
            "l2_norm": _clean_float(float(np.linalg.norm(mv))),
            "linf_norm": _clean_float(float(np.max(np.abs(mv)))) if self.dim > 0 else 0.0,
        }

    # --- Exact Algebraic Operations ---

    def gp(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Exact geometric product A * B."""
        return (self._m_gp * b[self._idx_b]) @ a

    def wedge(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Exact outer (wedge) product A ^ B."""
        return (self._m_wedge * b[self._idx_b]) @ a

    def lcont(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Exact left contraction A _| B."""
        return (self._m_lcont * b[self._idx_b]) @ a

    def rcont(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Exact right contraction A |_ B."""
        return (self._m_rcont * b[self._idx_b]) @ a

    def scalar_product(self, a: np.ndarray, b: np.ndarray) -> float:
        """Exact scalar product <A * B>_0."""
        return float(np.dot(self._m_gp[0] * b, a))

    def commutator(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Exact commutator product 0.5 * (A*B - B*A)."""
        return 0.5 * (self.gp(a, b) - self.gp(b, a))

    def anticommutator(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Exact anticommutator product 0.5 * (A*B + B*A)."""
        return 0.5 * (self.gp(a, b) + self.gp(b, a))

    def reverse(self, a: np.ndarray) -> np.ndarray:
        """Exact reversion ~A: (-1)^(k(k-1)/2) on grade k."""
        return a * self.rev_signs

    def grade_involution(self, a: np.ndarray) -> np.ndarray:
        """Exact grade involution ^A: (-1)^k on grade k."""
        return a * self.inv_signs

    def clifford_conjugate(self, a: np.ndarray) -> np.ndarray:
        """Exact Clifford conjugation bar(A): (-1)^(k(k+1)/2) on grade k."""
        return a * self.conj_signs

    def grade_project(self, a: np.ndarray, k: int) -> np.ndarray:
        """Exact grade-k projection <A>_k."""
        if k < 0 or k > self.n:
            return self.zero()
        return a * self._grade_masks[k]

    def sandwich(self, versor: np.ndarray, x: np.ndarray) -> np.ndarray:
        """Exact versor sandwich product V * X * ~V."""
        return self.gp(self.gp(versor, x), self.reverse(versor))

    def verify_basis_signature(self) -> dict[str, Any]:
        """Verify e_i^2 == sig[i] and e_i e_j + e_j e_i == 0 for all basis vectors."""
        max_sq_err = 0.0
        max_anti_err = 0.0
        basis_vecs = [self.basis_vector(i) for i in range(self.n)]
        computed_squares: list[float] = []
        for i in range(self.n):
            sq = self.gp(basis_vecs[i], basis_vecs[i])
            expected = self.scalar(float(self.signature[i]))
            err = float(np.max(np.abs(sq - expected)))
            max_sq_err = max(max_sq_err, err)
            computed_squares.append(_clean_float(float(sq[0])))
            for j in range(i + 1, self.n):
                anti = self.gp(basis_vecs[i], basis_vecs[j]) + self.gp(basis_vecs[j], basis_vecs[i])
                max_anti_err = max(max_anti_err, float(np.max(np.abs(anti))))
        return {
            "basis_squares": computed_squares,
            "expected_squares": [float(s) for s in self.signature],
            "basis_squares_max_err": _clean_float(max_sq_err),
            "anticommutation_max_err": _clean_float(max_anti_err),
            "basis_signature_verified": bool(max_sq_err < ZERO_TOL and max_anti_err < ZERO_TOL),
        }


_ALGEBRA_CACHE: dict[tuple[int, int, int], CliffordAlgebra] = {}


def get_algebra(p: int, q: int = 0, r: int = 0) -> CliffordAlgebra:
    key = (
        _assert_int_range(p, 0, MAX_CLIFFORD_DIM, "p"),
        _assert_int_range(q, 0, MAX_CLIFFORD_DIM, "q"),
        _assert_int_range(r, 0, MAX_CLIFFORD_DIM, "r"),
    )
    if sum(key) > MAX_CLIFFORD_DIM:
        raise CliffordOracleError(
            f"Signature Cl{key} has dimension {sum(key)} > MAX_CLIFFORD_DIM ({MAX_CLIFFORD_DIM})."
        )
    alg = _ALGEBRA_CACHE.get(key)
    if alg is None:
        alg = CliffordAlgebra(*key)
        _ALGEBRA_CACHE[key] = alg
    return alg


# ---------------------------------------------------------------------------
# Action 1: `clifford_multivector_product`
# ---------------------------------------------------------------------------


def clifford_multivector_product_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Arbitrary signature Cl(p,q,r) (p+q+r <= 5) exact multivector algebra."""
    _validate_allowed_keys(
        params,
        frozenset({"p", "q", "r", "signature", "a", "b", "c", "grade"}),
        "clifford_multivector_product",
    )
    if "signature" in params:
        if any(k in params for k in ("p", "q", "r")):
            raise CliffordOracleError("Provide either 'signature' [p,q,r] OR individual 'p','q','r', not both.")
        sig_raw = params["signature"]
        if not isinstance(sig_raw, (list, tuple)) or len(sig_raw) != 3:
            raise CliffordOracleError("Parameter 'signature' must be a 3-element list [p, q, r].")
        p = _assert_int_range(sig_raw[0], 0, MAX_CLIFFORD_DIM, "signature[0]")
        q = _assert_int_range(sig_raw[1], 0, MAX_CLIFFORD_DIM, "signature[1]")
        r = _assert_int_range(sig_raw[2], 0, MAX_CLIFFORD_DIM, "signature[2]")
    else:
        p = _assert_int_range(params.get("p", 3), 0, MAX_CLIFFORD_DIM, "p")
        q = _assert_int_range(params.get("q", 0), 0, MAX_CLIFFORD_DIM, "q")
        r = _assert_int_range(params.get("r", 0), 0, MAX_CLIFFORD_DIM, "r")

    alg = get_algebra(p, q, r)
    if "a" not in params or "b" not in params:
        raise CliffordOracleError("Action 'clifford_multivector_product' requires multivectors 'a' and 'b'.")

    a = alg.parse_multivector(params["a"], "a")
    b = alg.parse_multivector(params["b"], "b")
    if "c" in params and params["c"] is not None:
        c = alg.parse_multivector(params["c"], "c")
    else:
        # Deterministic rich probe multivector spanning all grades for associativity check
        c = np.array(
            [math.sin(0.73 * (i + 1)) + 0.5 * math.cos(1.19 * i) for i in range(alg.dim)],
            dtype=np.float64,
        )

    req_grade: int | None = None
    if "grade" in params and params["grade"] is not None:
        req_grade = _assert_int_range(params["grade"], 0, alg.n, "grade")

    ab = alg.gp(a, b)
    a_wedge_b = alg.wedge(a, b)
    a_lcont_b = alg.lcont(a, b)
    a_rcont_b = alg.rcont(a, b)
    a_comm_b = alg.commutator(a, b)
    a_anti_b = alg.anticommutator(a, b)
    s_prod = alg.scalar_product(a, b)

    a_rev = alg.reverse(a)
    a_inv = alg.grade_involution(a)
    a_conj = alg.clifford_conjugate(a)

    grade_projs_a: dict[str, Any] = {}
    grade_projs_ab: dict[str, Any] = {}
    sum_grades_a = alg.zero()
    for k in range(alg.n + 1):
        gk_a = alg.grade_project(a, k)
        gk_ab = alg.grade_project(ab, k)
        sum_grades_a = sum_grades_a + gk_a
        grade_projs_a[str(k)] = alg.format_multivector(gk_a)
        grade_projs_ab[str(k)] = alg.format_multivector(gk_ab)

    # Exact algebraic invariant checks
    sig_check = alg.verify_basis_signature()
    assoc_lhs = alg.gp(ab, c)
    assoc_rhs = alg.gp(a, alg.gp(b, c))
    assoc_err = float(np.max(np.abs(assoc_lhs - assoc_rhs)))

    wedge_assoc_err = float(np.max(np.abs(alg.wedge(a_wedge_b, c) - alg.wedge(a, alg.wedge(b, c)))))
    lcont_adj_err = float(np.max(np.abs(alg.lcont(a_wedge_b, c) - alg.lcont(a, alg.lcont(b, c)))))
    rev_anti_err = float(np.max(np.abs(alg.reverse(ab) - alg.gp(alg.reverse(b), alg.reverse(a)))))
    inv_auto_err = float(np.max(np.abs(alg.grade_involution(ab) - alg.gp(alg.grade_involution(a), alg.grade_involution(b)))))
    conj_anti_err = float(np.max(np.abs(alg.clifford_conjugate(ab) - alg.gp(alg.clifford_conjugate(b), alg.clifford_conjugate(a)))))
    grade_sum_err = float(np.max(np.abs(sum_grades_a - a)))

    # Scale-aware tolerance for large user magnitudes while strict < 1e-13 on O(1) inputs
    scale_abc = max(1.0, float(np.linalg.norm(a) * np.linalg.norm(b) * np.linalg.norm(c)))
    scale_ab = max(1.0, float(np.linalg.norm(a) * np.linalg.norm(b)))
    scale_a = max(1.0, float(np.linalg.norm(a)))

    assoc_rel = assoc_err / scale_abc
    wedge_assoc_rel = wedge_assoc_err / scale_abc
    lcont_adj_rel = lcont_adj_err / scale_abc
    rev_anti_rel = rev_anti_err / scale_ab
    inv_auto_rel = inv_auto_err / scale_ab
    conj_anti_rel = conj_anti_err / scale_ab
    grade_sum_rel = grade_sum_err / scale_a

    all_ok = bool(
        sig_check["basis_signature_verified"]
        and assoc_rel < ZERO_TOL
        and wedge_assoc_rel < ZERO_TOL
        and lcont_adj_rel < ZERO_TOL
        and rev_anti_rel < ZERO_TOL
        and inv_auto_rel < ZERO_TOL
        and conj_anti_rel < ZERO_TOL
        and grade_sum_rel < ZERO_TOL
    )

    out: dict[str, Any] = {
        "ok": True,
        "action": "clifford_multivector_product",
        "schema_version": SCHEMA_VERSION,
        "signature": {
            "p": alg.p,
            "q": alg.q,
            "r": alg.r,
            "n": alg.n,
            "num_blades": alg.dim,
            "basis_names": list(alg.blade_names),
            "basis_squares": sig_check["basis_squares"],
        },
        "a": alg.format_multivector(a),
        "b": alg.format_multivector(b),
        "geometric_product": alg.format_multivector(ab),
        "wedge_product": alg.format_multivector(a_wedge_b),
        "left_contraction": alg.format_multivector(a_lcont_b),
        "right_contraction": alg.format_multivector(a_rcont_b),
        "commutator_product": alg.format_multivector(a_comm_b),
        "anticommutator_product": alg.format_multivector(a_anti_b),
        "scalar_product": _clean_float(s_prod),
        "a_reverse": alg.format_multivector(a_rev),
        "a_grade_involution": alg.format_multivector(a_inv),
        "a_clifford_conjugate": alg.format_multivector(a_conj),
        "a_grade_projections": grade_projs_a,
        "geometric_product_grade_projections": grade_projs_ab,
        "verification": {
            "basis_signature_verified": sig_check["basis_signature_verified"],
            "basis_squares_max_err": sig_check["basis_squares_max_err"],
            "anticommutation_max_err": sig_check["anticommutation_max_err"],
            "associativity_max_err": _clean_float(assoc_err),
            "associativity_rel_err": _clean_float(assoc_rel),
            "associativity_verified": bool(assoc_rel < ZERO_TOL),
            "wedge_associativity_max_err": _clean_float(wedge_assoc_err),
            "left_contraction_adjunction_max_err": _clean_float(lcont_adj_err),
            "reversion_anti_automorphism_max_err": _clean_float(rev_anti_err),
            "grade_involution_automorphism_max_err": _clean_float(inv_auto_err),
            "clifford_conjugate_anti_automorphism_max_err": _clean_float(conj_anti_err),
            "grade_decomposition_sum_err": _clean_float(grade_sum_err),
            "all_invariants_verified": all_ok,
        },
        "owner_sovereign": owner_sovereign_contract(),
    }
    if req_grade is not None:
        out["requested_grade"] = req_grade
        out["a_grade_k"] = grade_projs_a[str(req_grade)]
        out["ab_grade_k"] = grade_projs_ab[str(req_grade)]
    return out


# ---------------------------------------------------------------------------
# Action 2: `spinor_rotor_3d_and_lorentz_boost`
# ---------------------------------------------------------------------------


def _rodrigues_so3_matrix(axis_unit: np.ndarray, angle: float) -> np.ndarray:
    ux, uy, uz = float(axis_unit[0]), float(axis_unit[1]), float(axis_unit[2])
    k = np.array([[0.0, -uz, uy], [uz, 0.0, -ux], [-uy, ux, 0.0]], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + math.sin(angle) * k + (1.0 - math.cos(angle)) * (k @ k)


def _quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )


def _quat_rotate_vec(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    qv = np.array([0.0, v[0], v[1], v[2]], dtype=np.float64)
    q_conj = np.array([q[0], -q[1], -q[2], -q[3]], dtype=np.float64)
    return _quat_mul(_quat_mul(q, qv), q_conj)[1:]


def build_cl30_rotor_from_axis_angle(axis: np.ndarray, angle: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Construct exact Cl(3,0) rotor R = exp(-B * theta / 2) where B = u_hat * I3."""
    alg = get_algebra(3, 0, 0)
    norm = float(np.linalg.norm(axis))
    if norm < 1.0e-15:
        if abs(angle) < 1.0e-15:
            return alg.scalar(1.0), alg.zero(), np.array([0.0, 0.0, 1.0], dtype=np.float64)
        raise CliffordOracleError("Rotation 'axis' must be a non-zero 3D vector.")
    u = axis / norm
    # B = u_hat * e123 = u1 e23 - u2 e13 + u3 e12
    u_mv = alg.basis_vector(0, u[0]) + alg.basis_vector(1, u[1]) + alg.basis_vector(2, u[2])
    biv = alg.gp(u_mv, alg.pseudoscalar())
    half = 0.5 * angle
    rotor = alg.scalar(math.cos(half)) - math.sin(half) * biv
    return rotor, biv, u


def cl30_rotor_to_quaternion(rotor: np.ndarray) -> np.ndarray:
    """Isomorphism Cl+(3,0) -> H: 1 -> 1, -e23 -> i, +e13 -> j, -e12 -> k.

    Canonical masks in Cl(3,0): 0='1', 3='e12', 5='e13', 6='e23'.
    """
    return np.array([rotor[0], -rotor[6], rotor[5], -rotor[3]], dtype=np.float64)


def exp_bivector_4d_lorentz(alg: CliffordAlgebra, biv: np.ndarray) -> np.ndarray:
    """Exact closed-form bivector exponential exp(B) in Cl(1,3) or Cl(3,1).

    In 4D Lorentzian signature (I^2 = -1), B^2 = alpha + beta*I lies in the
    commutative subalgebra R + R*I ~= C, so:
        exp(B) = cosh(w) + (sinh(w)/w) * B,  where w = sqrt(alpha + i*beta) in C.
    For null bivectors (w = 0), exp(B) = 1 + B.
    """
    if (alg.p, alg.q, alg.r) not in ((1, 3, 0), (3, 1, 0)):
        raise CliffordOracleError("exp_bivector_4d_lorentz requires Cl(1,3) or Cl(3,1).")
    biv_only = alg.grade_project(biv, 2)
    b2 = alg.gp(biv_only, biv_only)
    alpha = float(b2[0])
    beta = float(b2[15])  # mask 0b1111 = I
    z = complex(alpha, beta)
    r_mod = abs(z)
    if r_mod < 1.0e-28:
        # Null bivector (B^2 = 0): exact Taylor series terminates at degree 1
        return alg.scalar(1.0) + biv_only
    w = complex(np.sqrt(z))
    if abs(w.real) > MAX_RAPIDITY + 2.0:
        raise CliffordOracleError(
            f"Lorentz bivector boost rapidity {abs(w.real):.4g} exceeds safe bound ({MAX_RAPIDITY + 2.0})."
        )
    # cosh(w) and sinh(w)/w in C ~= R + R*I
    cw = complex(math.cosh(w.real) * math.cos(w.imag), math.sinh(w.real) * math.sin(w.imag))
    sw = complex(math.sinh(w.real) * math.cos(w.imag), math.cosh(w.real) * math.sin(w.imag))
    if abs(w) < 1.0e-8:
        # Series around w = 0 avoids 0/0 cancellation: sinh(w)/w = 1 + w^2/6 + w^4/120
        w2 = w * w
        sinc_h = 1.0 + w2 / 6.0 + (w2 * w2) / 120.0
    else:
        sinc_h = sw / w
    coeff_1_i = alg.scalar(cw.real) + alg.pseudoscalar(cw.imag)
    coeff_b = alg.scalar(sinc_h.real) + alg.pseudoscalar(sinc_h.imag)
    return coeff_1_i + alg.gp(coeff_b, biv_only)


def build_lorentz_boost_rotor(
    signature: str,
    velocity_beta: np.ndarray | None = None,
    *,
    direction: np.ndarray | None = None,
    rapidity: float | None = None,
    boost_mode: str = "active",
) -> tuple[CliffordAlgebra, np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Construct exact Lorentz boost rotor L in Cl(1,3) or Cl(3,1).

    In Cl(1,3) (gamma_0^2=+1, gamma_k^2=-1, index 0 = t, 1..3 = x,y,z):
      sigma_k = gamma_k gamma_0, sigma_k^2 = +1.
      Active boost by +beta: L = exp(+0.5 * phi * (n . sigma))
      Passive boost (to frame moving at +beta): L = exp(-0.5 * phi * (n . sigma))

    In Cl(3,1) (e_1^2=e_2^2=e_3^2=+1, e_4^2=-1, indices 0..2 = x,y,z, 3 = t):
      K_k = e_k e_4, K_k^2 = +1.
      Active boost by +beta: L = exp(-0.5 * phi * (n . K))
      Passive boost (to frame moving at +beta): L = exp(+0.5 * phi * (n . K))
    """
    if signature == "Cl(1,3)":
        alg = get_algebra(1, 3, 0)
    elif signature == "Cl(3,1)":
        alg = get_algebra(3, 1, 0)
    else:
        raise CliffordOracleError(f"Unsupported Lorentz signature {signature!r}; expected 'Cl(1,3)' or 'Cl(3,1)'.")

    if velocity_beta is not None:
        beta_vec = np.asarray(velocity_beta, dtype=np.float64)
        beta_mag = float(np.linalg.norm(beta_vec))
        if beta_mag >= 1.0:
            raise CliffordOracleError(f"Superluminal boost speed ||beta||={beta_mag:.6g} >= 1.0 is forbidden.")
        if beta_mag > MAX_BETA_NORM:
            raise CliffordOracleError(
                f"Boost speed ||beta||={beta_mag:.12g} exceeds safe numerical bound ({MAX_BETA_NORM})."
            )
        phi = math.atanh(beta_mag)
        if abs(phi) > MAX_RAPIDITY:
            raise CliffordOracleError(f"Derived rapidity {phi:.4g} exceeds MAX_RAPIDITY ({MAX_RAPIDITY}).")
        n_hat = beta_vec / beta_mag if beta_mag > 1.0e-15 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
    elif rapidity is not None:
        phi = float(rapidity)
        if abs(phi) > MAX_RAPIDITY:
            raise CliffordOracleError(f"Rapidity |phi|={abs(phi):.4g} exceeds MAX_RAPIDITY ({MAX_RAPIDITY}).")
        if direction is None:
            n_hat = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        else:
            d_norm = float(np.linalg.norm(direction))
            if d_norm < 1.0e-15:
                if abs(phi) < 1.0e-15:
                    n_hat = np.array([1.0, 0.0, 0.0], dtype=np.float64)
                else:
                    raise CliffordOracleError("Boost 'direction' must be a non-zero 3D vector.")
            else:
                n_hat = direction / d_norm
        beta_mag = math.tanh(abs(phi))
        beta_vec = math.tanh(phi) * n_hat
    else:
        beta_vec = np.zeros(3, dtype=np.float64)
        n_hat = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        phi = 0.0
        beta_mag = 0.0

    # Signed rapidity for active vs passive
    sign_mode = 1.0 if boost_mode == "active" else -1.0
    biv = alg.zero()
    if signature == "Cl(1,3)":
        g0 = alg.basis_vector(0)
        for k in range(3):
            gk = alg.basis_vector(k + 1)
            sigma_k = alg.gp(gk, g0)  # gamma_k * gamma_0
            biv = biv + n_hat[k] * sigma_k
        gen = (0.5 * sign_mode * phi) * biv
    else:
        # Cl(3,1): e4 is time (bit 3, e4^2 = -1)
        e4 = alg.basis_vector(3)
        for k in range(3):
            ek = alg.basis_vector(k)
            k_biv = alg.gp(ek, e4)  # e_k * e_4
            biv = biv + n_hat[k] * k_biv
        gen = (-0.5 * sign_mode * phi) * biv

    rotor = alg.scalar(math.cosh(0.5 * phi)) + (
        math.sinh(0.5 * phi) * (sign_mode if signature == "Cl(1,3)" else -sign_mode) * biv
    )
    # Cross-check exact equivalence with general exp_bivector_4d_lorentz(alg, gen)
    rotor_exp = exp_bivector_4d_lorentz(alg, gen)
    if float(np.max(np.abs(rotor - rotor_exp))) > 1.0e-12:
        raise CliffordOracleError("Internal Lorentz boost exponential mismatch.")
    gamma_lorentz = math.cosh(phi)
    return alg, rotor, gen, beta_vec, phi, gamma_lorentz


def build_lorentz_spatial_rotor(
    signature: str,
    axis: np.ndarray,
    angle: float,
) -> tuple[CliffordAlgebra, np.ndarray]:
    """Construct exact spatial rotation rotor in Cl(1,3) or Cl(3,1)."""
    if signature == "Cl(1,3)":
        alg = get_algebra(1, 3, 0)
    elif signature == "Cl(3,1)":
        alg = get_algebra(3, 1, 0)
    else:
        raise CliffordOracleError(f"Unsupported Lorentz signature {signature!r}.")
    norm = float(np.linalg.norm(axis))
    if norm < 1.0e-15:
        if abs(angle) < 1.0e-15:
            return alg, alg.scalar(1.0)
        raise CliffordOracleError("Spatial rotation 'axis' must be non-zero.")
    u = axis / norm
    if signature == "Cl(1,3)":
        # Spatial bivectors: sigma_1 sigma_2 = -gamma_1 gamma_2,
        # sigma_2 sigma_3 = -gamma_2 gamma_3, sigma_3 sigma_1 = -gamma_3 gamma_1 = +gamma_1 gamma_3
        g1, g2, g3 = alg.basis_vector(1), alg.basis_vector(2), alg.basis_vector(3)
        b_rot = (
            u[0] * (-alg.gp(g2, g3))
            + u[1] * (-alg.gp(g3, g1))
            + u[2] * (-alg.gp(g1, g2))
        )
    else:
        # Cl(3,1): e1, e2, e3 have +1 signature just like Cl(3,0)
        e1, e2, e3 = alg.basis_vector(0), alg.basis_vector(1), alg.basis_vector(2)
        b_rot = (
            u[0] * alg.gp(e2, e3)
            + u[1] * alg.gp(e3, e1)
            + u[2] * alg.gp(e1, e2)
        )
    half = 0.5 * angle
    return alg, alg.scalar(math.cos(half)) - math.sin(half) * b_rot


def _extract_vector_matrix_from_rotor(alg: CliffordAlgebra, rotor: np.ndarray) -> np.ndarray:
    """Extract the n x n matrix M_ij = <R e_j ~R>_1 component i."""
    mat = np.zeros((alg.n, alg.n), dtype=np.float64)
    for j in range(alg.n):
        ej = alg.basis_vector(j)
        img = alg.sandwich(rotor, ej)
        for i in range(alg.n):
            mat[i, j] = img[1 << i]
    return mat


def _analytic_lorentz_boost_matrix(beta: np.ndarray, *, signature: str, boost_mode: str) -> np.ndarray:
    """Independent analytic 4x4 Lorentz boost matrix for cross-verification."""
    b_eff = beta if boost_mode == "active" else -beta
    b2 = float(np.dot(b_eff, b_eff))
    if b2 < 1.0e-30:
        return np.eye(4, dtype=np.float64)
    gamma = 1.0 / math.sqrt(1.0 - b2)
    c = (gamma - 1.0) / b2
    spatial = np.eye(3, dtype=np.float64) + c * np.outer(b_eff, b_eff)
    lam = np.zeros((4, 4), dtype=np.float64)
    if signature == "Cl(1,3)":
        # Index 0 is time, 1..3 are space
        lam[0, 0] = gamma
        lam[0, 1:4] = gamma * b_eff
        lam[1:4, 0] = gamma * b_eff
        lam[1:4, 1:4] = spatial
    else:
        # Cl(3,1): indices 0..2 are space, 3 is time
        lam[3, 3] = gamma
        lam[3, 0:3] = gamma * b_eff
        lam[0:3, 3] = gamma * b_eff
        lam[0:3, 0:3] = spatial
    return lam


def spinor_rotor_3d_and_lorentz_boost_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Exact 3D Euclidean rotors in Cl(3,0) AND Lorentz boosts/rotors in Cl(1,3) / Cl(3,1)."""
    _validate_allowed_keys(
        params,
        frozenset(
            {
                "mode",
                "signature",
                "axis",
                "angle",
                "bivector",
                "vector",
                "vectors",
                "second_axis",
                "second_angle",
                "velocity_beta",
                "direction",
                "rapidity",
                "boost_mode",
                "spatial_axis",
                "spatial_angle",
            }
        ),
        "spinor_rotor_3d_and_lorentz_boost",
    )
    mode = _assert_str_choice(
        params.get("mode", "euclidean_3d"),
        ("euclidean_3d", "lorentz_boost", "spacetime_rotor"),
        "mode",
    )

    if mode == "euclidean_3d":
        alg = get_algebra(3, 0, 0)
        if "bivector" in params and params["bivector"] is not None:
            if "axis" in params or "angle" in params:
                raise CliffordOracleError("Provide either 'bivector' OR ('axis','angle'), not both.")
            b_mv = alg.grade_project(alg.parse_multivector(params["bivector"], "bivector"), 2)
            # In Cl(3,0), B = b_23 e23 + b_13 e13 + b_12 e12; B^2 = -||B||^2
            b_norm = math.sqrt(max(0.0, -float(alg.gp(b_mv, b_mv)[0])))
            if b_norm < 1.0e-15:
                angle = 0.0
                axis_u = np.array([0.0, 0.0, 1.0], dtype=np.float64)
                biv_unit = alg.zero()
                rotor = alg.scalar(1.0)
            else:
                # Convention: R = exp(-B / 2) where ||B|| = angle
                angle = b_norm
                biv_unit = b_mv / b_norm
                # Recover axis u_hat from B_unit = u_hat * I3 => u_hat = -B_unit * I3
                u_mv = -alg.gp(biv_unit, alg.pseudoscalar())
                axis_u = np.array([u_mv[1], u_mv[2], u_mv[4]], dtype=np.float64)
                rotor = alg.scalar(math.cos(0.5 * angle)) - math.sin(0.5 * angle) * biv_unit
        else:
            axis_raw = _assert_vec(params.get("axis", [0.0, 0.0, 1.0]), 3, "axis")
            angle = _assert_float(params.get("angle", math.pi / 2.0), "angle", lo=-1.0e4, hi=1.0e4)
            rotor, biv_unit, axis_u = build_cl30_rotor_from_axis_angle(axis_raw, angle)

        # Optional composition R_tot = R2 * R1
        composed = False
        r1 = rotor
        r2 = None
        if "second_axis" in params or "second_angle" in params:
            axis2_raw = _assert_vec(params.get("second_axis", [1.0, 0.0, 0.0]), 3, "second_axis")
            angle2 = _assert_float(params.get("second_angle", 0.0), "second_angle", lo=-1.0e4, hi=1.0e4)
            r2, _, axis2_u = build_cl30_rotor_from_axis_angle(axis2_raw, angle2)
            rotor = alg.gp(r2, r1)
            composed = True
            so3_expected = _rodrigues_so3_matrix(axis2_u, angle2) @ _rodrigues_so3_matrix(axis_u, angle)
            q_expected = _quat_mul(cl30_rotor_to_quaternion(r2), cl30_rotor_to_quaternion(r1))
        else:
            so3_expected = _rodrigues_so3_matrix(axis_u, angle)
            q_expected = np.array(
                [
                    math.cos(0.5 * angle),
                    axis_u[0] * math.sin(0.5 * angle),
                    axis_u[1] * math.sin(0.5 * angle),
                    axis_u[2] * math.sin(0.5 * angle),
                ],
                dtype=np.float64,
            )

        # Verify R * ~R == 1
        r_rev = alg.reverse(rotor)
        r_rrev = alg.gp(rotor, r_rev)
        unit_err = float(np.max(np.abs(r_rrev - alg.scalar(1.0))))

        # Extract SO(3) matrix and quaternion
        so3_mat = _extract_vector_matrix_from_rotor(alg, rotor)
        so3_err = float(np.max(np.abs(so3_mat - so3_expected)))
        orth_err = float(np.max(np.abs(so3_mat.T @ so3_mat - np.eye(3))))
        det_val = float(np.linalg.det(so3_mat))

        quat = cl30_rotor_to_quaternion(rotor)
        quat_err = min(
            float(np.max(np.abs(quat - q_expected))),
            float(np.max(np.abs(quat + q_expected))),
        )

        # Apply sandwich product to input vector(s)
        vecs: list[np.ndarray] = []
        if "vector" in params and params["vector"] is not None:
            vecs.append(_assert_vec(params["vector"], 3, "vector"))
        if "vectors" in params and params["vectors"] is not None:
            raw_vs = params["vectors"]
            if not isinstance(raw_vs, (list, tuple)) or len(raw_vs) > MAX_POINTS_BATCH:
                raise CliffordOracleError(f"Parameter 'vectors' must be a list of <= {MAX_POINTS_BATCH} 3D vectors.")
            for idx, v_raw in enumerate(raw_vs):
                vecs.append(_assert_vec(v_raw, 3, f"vectors[{idx}]"))
        if not vecs:
            vecs = [np.array([1.0, 0.0, 0.0], dtype=np.float64)]

        rotated_results: list[dict[str, Any]] = []
        max_norm_err = 0.0
        max_quat_vec_err = 0.0
        max_so3_vec_err = 0.0
        max_spurious_grade_err = 0.0
        for v in vecs:
            v_mv = alg.basis_vector(0, v[0]) + alg.basis_vector(1, v[1]) + alg.basis_vector(2, v[2])
            vp_mv = alg.sandwich(rotor, v_mv)
            vp = np.array([vp_mv[1], vp_mv[2], vp_mv[4]], dtype=np.float64)
            # Check no grade-0, grade-2, or grade-3 leakage
            spurious = float(np.max(np.abs(vp_mv - alg.grade_project(vp_mv, 1))))
            v_quat = _quat_rotate_vec(quat, v)
            v_so3 = so3_expected @ v
            n_in = float(np.linalg.norm(v))
            n_out = float(np.linalg.norm(vp))
            norm_err = abs(n_out - n_in) / max(1.0, n_in)
            q_err = float(np.max(np.abs(vp - v_quat))) / max(1.0, n_in)
            m_err = float(np.max(np.abs(vp - v_so3))) / max(1.0, n_in)
            max_norm_err = max(max_norm_err, norm_err)
            max_quat_vec_err = max(max_quat_vec_err, q_err)
            max_so3_vec_err = max(max_so3_vec_err, m_err)
            max_spurious_grade_err = max(max_spurious_grade_err, spurious)
            rotated_results.append(
                {
                    "input": [_clean_float(x) for x in v],
                    "rotated": [_clean_float(x) for x in vp],
                    "norm_in": _clean_float(n_in),
                    "norm_out": _clean_float(n_out),
                    "norm_rel_err": _clean_float(norm_err),
                    "quaternion_match_err": _clean_float(q_err),
                    "so3_match_err": _clean_float(m_err),
                }
            )

        verified = bool(
            unit_err < ZERO_TOL
            and so3_err < ZERO_TOL
            and orth_err < ZERO_TOL
            and abs(det_val - 1.0) < ZERO_TOL
            and quat_err < ZERO_TOL
            and max_norm_err < ZERO_TOL
            and max_quat_vec_err < ZERO_TOL
            and max_so3_vec_err < ZERO_TOL
            and max_spurious_grade_err < ZERO_TOL
        )

        return {
            "ok": True,
            "action": "spinor_rotor_3d_and_lorentz_boost",
            "mode": "euclidean_3d",
            "signature": "Cl(3,0)",
            "schema_version": SCHEMA_VERSION,
            "axis_unit": [_clean_float(x) for x in axis_u],
            "angle_rad": _clean_float(angle),
            "composed_two_rotors": composed,
            "rotor": alg.format_multivector(rotor),
            "rotor_reverse": alg.format_multivector(r_rev),
            "quaternion_wxyz": [_clean_float(x) for x in quat],
            "so3_matrix": [[_clean_float(v) for v in row] for row in so3_mat],
            "rotated_vector": rotated_results[0]["rotated"],
            "rotated_vectors": rotated_results,
            "verification": {
                "r_rev_r_unit_err": _clean_float(unit_err),
                "so3_matrix_equivalence_err": _clean_float(so3_err),
                "so3_orthogonality_err": _clean_float(orth_err),
                "so3_determinant": _clean_float(det_val),
                "quaternion_equivalence_err": _clean_float(quat_err),
                "max_norm_rel_err": _clean_float(max_norm_err),
                "max_quat_vector_err": _clean_float(max_quat_vec_err),
                "max_so3_vector_err": _clean_float(max_so3_vec_err),
                "max_spurious_grade_err": _clean_float(max_spurious_grade_err),
                "all_invariants_verified": verified,
            },
            "owner_sovereign": owner_sovereign_contract(),
        }

    # --- Relativistic Lorentz Boost / General Spacetime Rotor in Cl(1,3) or Cl(3,1) ---
    sig_str = _assert_str_choice(params.get("signature", "Cl(1,3)"), ("Cl(1,3)", "Cl(3,1)"), "signature")
    boost_mode = _assert_str_choice(params.get("boost_mode", "active"), ("active", "passive"), "boost_mode")
    alg = get_algebra(1, 3, 0) if sig_str == "Cl(1,3)" else get_algebra(3, 1, 0)
    eta = np.diag(np.array(alg.signature, dtype=np.float64))

    beta_vec = np.zeros(3, dtype=np.float64)
    phi = 0.0
    gamma_val = 1.0
    analytic_lam: np.ndarray | None = None

    if mode == "spacetime_rotor" and "bivector" in params and params["bivector"] is not None:
        b_mv = alg.grade_project(alg.parse_multivector(params["bivector"], "bivector"), 2)
        # R = exp(-B / 2)
        rotor = exp_bivector_4d_lorentz(alg, -0.5 * b_mv)
        # Cross-check with truncated Taylor series for moderate norms
        b_norm = float(np.linalg.norm(b_mv))
        taylor_err = 0.0
        if b_norm <= 4.0:
            term = alg.scalar(1.0)
            s_acc = term.copy()
            half_neg_b = -0.5 * b_mv
            for k in range(1, 36):
                term = alg.gp(term, half_neg_b) / float(k)
                s_acc = s_acc + term
                if float(np.max(np.abs(term))) < 1.0e-17:
                    break
            taylor_err = float(np.max(np.abs(rotor - s_acc))) / max(1.0, float(np.linalg.norm(rotor)))
    else:
        taylor_err = 0.0
        v_beta = (
            _assert_vec(params["velocity_beta"], 3, "velocity_beta")
            if ("velocity_beta" in params and params["velocity_beta"] is not None)
            else None
        )
        dir_v = (
            _assert_vec(params["direction"], 3, "direction")
            if ("direction" in params and params["direction"] is not None)
            else None
        )
        rap = (
            _assert_float(params["rapidity"], "rapidity", lo=-MAX_RAPIDITY, hi=MAX_RAPIDITY)
            if ("rapidity" in params and params["rapidity"] is not None)
            else None
        )
        if v_beta is not None and rap is not None:
            raise CliffordOracleError("Provide either 'velocity_beta' OR 'rapidity', not both.")
        alg, l_boost, _, beta_vec, phi, gamma_val = build_lorentz_boost_rotor(
            sig_str,
            velocity_beta=v_beta,
            direction=dir_v,
            rapidity=rap,
            boost_mode=boost_mode,
        )
        lam_boost = _analytic_lorentz_boost_matrix(beta_vec, signature=sig_str, boost_mode=boost_mode)

        if "spatial_axis" in params or "spatial_angle" in params:
            s_axis = _assert_vec(params.get("spatial_axis", [0.0, 0.0, 1.0]), 3, "spatial_axis")
            s_angle = _assert_float(params.get("spatial_angle", 0.0), "spatial_angle", lo=-1.0e4, hi=1.0e4)
            _, r_spat = build_lorentz_spatial_rotor(sig_str, s_axis, s_angle)
            rotor = alg.gp(l_boost, r_spat)
            s_norm = float(np.linalg.norm(s_axis))
            s_u = s_axis / s_norm if s_norm > 1.0e-15 else np.array([0.0, 0.0, 1.0], dtype=np.float64)
            r3 = _rodrigues_so3_matrix(s_u, s_angle)
            lam_rot = np.eye(4, dtype=np.float64)
            if sig_str == "Cl(1,3)":
                lam_rot[1:4, 1:4] = r3
            else:
                lam_rot[0:3, 0:3] = r3
            analytic_lam = lam_boost @ lam_rot
        else:
            rotor = l_boost
            analytic_lam = lam_boost

    r_rev = alg.reverse(rotor)
    r_rrev = alg.gp(rotor, r_rev)
    unit_err = float(np.max(np.abs(r_rrev - alg.scalar(1.0))))

    lam_mat = _extract_vector_matrix_from_rotor(alg, rotor)
    metric_pres_err = float(np.max(np.abs(lam_mat.T @ eta @ lam_mat - eta)))
    det_lam = float(np.linalg.det(lam_mat))
    time_idx = 0 if sig_str == "Cl(1,3)" else 3
    orthochronous = bool(lam_mat[time_idx, time_idx] >= 1.0 - 1.0e-12)
    analytic_lam_err = (
        float(np.max(np.abs(lam_mat - analytic_lam))) / max(1.0, float(np.max(np.abs(analytic_lam))))
        if analytic_lam is not None
        else 0.0
    )

    vecs4: list[np.ndarray] = []
    if "vector" in params and params["vector"] is not None:
        vecs4.append(_assert_vec(params["vector"], 4, "vector"))
    if "vectors" in params and params["vectors"] is not None:
        raw_v4 = params["vectors"]
        if not isinstance(raw_v4, (list, tuple)) or len(raw_v4) > MAX_POINTS_BATCH:
            raise CliffordOracleError(f"Parameter 'vectors' must be a list of <= {MAX_POINTS_BATCH} 4-vectors.")
        for idx, v_raw in enumerate(raw_v4):
            vecs4.append(_assert_vec(v_raw, 4, f"vectors[{idx}]"))
    if not vecs4:
        vecs4 = [np.array([1.0, 0.3, -0.2, 0.1], dtype=np.float64)]

    transformed_4: list[dict[str, Any]] = []
    max_mink_err = 0.0
    max_spurious_4 = 0.0
    max_mat_vec_err = 0.0
    for v4 in vecs4:
        v_mv = sum((alg.basis_vector(i, v4[i]) for i in range(4)), alg.zero())
        vp_mv = alg.sandwich(rotor, v_mv)
        vp4 = np.array([vp_mv[1 << i] for i in range(4)], dtype=np.float64)
        spurious = float(np.max(np.abs(vp_mv - alg.grade_project(vp_mv, 1))))
        q_in = float(v4 @ eta @ v4)
        q_out = float(vp4 @ eta @ vp4)
        # Scale by Lorentz factor squared * ||v||^2 for extreme rapidities, exact < 1e-13 for standard boosts
        scale_q = max(1.0, float(np.dot(v4, v4)) * max(1.0, float(lam_mat[time_idx, time_idx]) ** 2))
        mink_err = abs(q_out - q_in) / scale_q
        mv_err = float(np.max(np.abs(vp4 - (lam_mat @ v4)))) / max(1.0, float(np.linalg.norm(vp4)))
        max_mink_err = max(max_mink_err, mink_err)
        max_spurious_4 = max(max_spurious_4, spurious)
        max_mat_vec_err = max(max_mat_vec_err, mv_err)
        transformed_4.append(
            {
                "input": [_clean_float(x) for x in v4],
                "transformed": [_clean_float(x) for x in vp4],
                "minkowski_norm_sq_in": _clean_float(q_in),
                "minkowski_norm_sq_out": _clean_float(q_out),
                "minkowski_norm_sq_err": _clean_float(abs(q_out - q_in)),
                "minkowski_norm_rel_err": _clean_float(mink_err),
            }
        )

    tol_lorentz = ZERO_TOL * max(1.0, float(lam_mat[time_idx, time_idx]) ** 2)
    verified = bool(
        unit_err < tol_lorentz
        and metric_pres_err < tol_lorentz
        and abs(det_lam - 1.0) < tol_lorentz
        and orthochronous
        and analytic_lam_err < tol_lorentz
        and taylor_err < ZERO_TOL
        and max_mink_err < ZERO_TOL
        and max_mat_vec_err < ZERO_TOL
        and max_spurious_4 < tol_lorentz
    )

    return {
        "ok": True,
        "action": "spinor_rotor_3d_and_lorentz_boost",
        "mode": mode,
        "signature": sig_str,
        "boost_mode": boost_mode,
        "schema_version": SCHEMA_VERSION,
        "velocity_beta": [_clean_float(x) for x in beta_vec],
        "rapidity": _clean_float(phi),
        "lorentz_gamma": _clean_float(gamma_val),
        "rotor": alg.format_multivector(rotor),
        "rotor_reverse": alg.format_multivector(r_rev),
        "lorentz_matrix": [[_clean_float(v) for v in row] for row in lam_mat],
        "transformed_vector": transformed_4[0]["transformed"],
        "transformed_vectors": transformed_4,
        "verification": {
            "r_rev_r_unit_err": _clean_float(unit_err),
            "lorentz_metric_preservation_err": _clean_float(metric_pres_err),
            "lorentz_determinant": _clean_float(det_lam),
            "orthochronous": orthochronous,
            "analytic_matrix_equivalence_err": _clean_float(analytic_lam_err),
            "bivector_exp_taylor_err": _clean_float(taylor_err),
            "max_minkowski_norm_rel_err": _clean_float(max_mink_err),
            "max_matrix_vector_err": _clean_float(max_mat_vec_err),
            "max_spurious_grade_err": _clean_float(max_spurious_4),
            "all_invariants_verified": verified,
        },
        "owner_sovereign": owner_sovereign_contract(),
    }


# ---------------------------------------------------------------------------
# Action 3: `conformal_ga_cl41_sphere_plane_intersection` (5D CGA Cl(4,1))
# ---------------------------------------------------------------------------


class ConformalGA41:
    """5D Conformal Geometric Algebra Cl(4,1) with null basis e_o, e_inf.

    Basis: e1, e2, e3, e_+ (all +1), e_- (-1).
    Null vectors:
      e_inf = e_- + e_+         (e_inf^2 = 0)
      e_o   = 0.5 * (e_- - e_+) (e_o^2 = 0, e_o . e_inf = -1)
    Pseudoscalar:
      I5 = e1 e2 e3 e_+ e_-     (I5^2 = -1, I5^{-1} = -I5, central in 5D!)
    """

    def __init__(self) -> None:
        self.alg: CliffordAlgebra = get_algebra(4, 1, 0)
        self.e1: np.ndarray = self.alg.basis_vector(0)
        self.e2: np.ndarray = self.alg.basis_vector(1)
        self.e3: np.ndarray = self.alg.basis_vector(2)
        self.ep: np.ndarray = self.alg.basis_vector(3)  # e_+^2 = +1
        self.em: np.ndarray = self.alg.basis_vector(4)  # e_-^2 = -1
        self.e_inf: np.ndarray = self.em + self.ep
        self.e_o: np.ndarray = 0.5 * (self.em - self.ep)
        self.i5: np.ndarray = self.alg.pseudoscalar(1.0)
        self.i5_inv: np.ndarray = -self.i5

    def verify_null_basis(self) -> dict[str, Any]:
        eo_sq = self.alg.scalar_product(self.e_o, self.e_o)
        einf_sq = self.alg.scalar_product(self.e_inf, self.e_inf)
        eo_dot_einf = self.alg.scalar_product(self.e_o, self.e_inf)
        i5_sq = float(self.alg.gp(self.i5, self.i5)[0])
        ok = (
            abs(eo_sq) < ZERO_TOL
            and abs(einf_sq) < ZERO_TOL
            and abs(eo_dot_einf - (-1.0)) < ZERO_TOL
            and abs(i5_sq - (-1.0)) < ZERO_TOL
        )
        return {
            "eo_sq": _clean_float(eo_sq),
            "einf_sq": _clean_float(einf_sq),
            "eo_dot_einf": _clean_float(eo_dot_einf),
            "i5_sq": _clean_float(i5_sq),
            "null_basis_verified": bool(ok),
        }

    def dual(self, mv: np.ndarray) -> np.ndarray:
        """CGA dual A* = A * I5^{-1} = -A * I5."""
        return self.alg.gp(mv, self.i5_inv)

    def undual(self, mv: np.ndarray) -> np.ndarray:
        """CGA undual A^{-*} = A * I5."""
        return self.alg.gp(mv, self.i5)

    def embed_point(self, x: np.ndarray) -> np.ndarray:
        """Embed 3D Euclidean point x into conformal null vector P(x) = x + 0.5*||x||^2*e_inf + e_o."""
        x2 = float(np.dot(x, x))
        return x[0] * self.e1 + x[1] * self.e2 + x[2] * self.e3 + 0.5 * x2 * self.e_inf + self.e_o

    def extract_point(self, p_mv: np.ndarray) -> tuple[np.ndarray, float, float]:
        """Normalize conformal point P by (-e_inf . P) and return (x_3d, null_err, weight)."""
        w = -self.alg.scalar_product(self.e_inf, p_mv)
        if abs(w) < 1.0e-14:
            raise CliffordOracleError("Cannot normalize conformal point at infinity (e_inf . P == 0).")
        pn = p_mv / w
        x = np.array([pn[1], pn[2], pn[4]], dtype=np.float64)
        null_err = abs(self.alg.scalar_product(pn, pn))
        return x, null_err, w

    def dual_sphere(self, center: np.ndarray, radius: float) -> np.ndarray:
        """IPNS dual sphere S = P(c) - 0.5 * r^2 * e_inf (S^2 = r^2, X . S = 0)."""
        return self.embed_point(center) - 0.5 * (radius * radius) * self.e_inf

    def dual_plane(self, normal: np.ndarray, distance: float) -> tuple[np.ndarray, np.ndarray, float]:
        """IPNS dual plane Pi = n_hat + d * e_inf (n_hat . x = d, Pi^2 = 1).

        Parameter `distance` is the signed Euclidean distance from the origin along `n_hat`.
        """
        norm = float(np.linalg.norm(normal))
        if norm < 1.0e-15:
            raise CliffordOracleError("Plane 'normal' must be a non-zero 3D vector.")
        n_hat = normal / norm
        d_norm = float(distance)
        pi_mv = n_hat[0] * self.e1 + n_hat[1] * self.e2 + n_hat[2] * self.e3 + d_norm * self.e_inf
        return pi_mv, n_hat, d_norm

    def extract_circle_from_dual_bivector(self, z_dual: np.ndarray) -> dict[str, Any]:
        """Extract exact 3D circle center, radius, and normal from dual circle Z = A ^ B.

        Formulas (exact in Cl(4,1)):
          Pi_Z = e_inf _| Z                        (dual carrier plane, grade 1)
          r^2  = - (Z^2) / (Pi_Z^2)                (signed radius squared)
          S_min = - (Z * Pi_Z) / (Pi_Z^2)          (minimal dual sphere carrying the circle)
          center = euclid(S_min),  normal = euclid(Pi_Z) / ||euclid(Pi_Z)||
        """
        z2 = self.alg.scalar_product(z_dual, z_dual)
        pi_z = self.alg.lcont(self.e_inf, z_dual)
        pi_z_sq = self.alg.scalar_product(pi_z, pi_z)
        z_norm = float(np.linalg.norm(z_dual))

        if z_norm < 1.0e-13:
            return {
                "intersection_type": "coincident_or_degenerate",
                "is_real": False,
                "z_dual_squared": _clean_float(z2),
                "carrier_plane_squared": _clean_float(pi_z_sq),
            }
        if pi_z_sq < 1.0e-22:
            # Concentric spheres or parallel planes: no finite carrier plane
            return {
                "intersection_type": "concentric_or_parallel_no_circle",
                "is_real": False,
                "z_dual_squared": _clean_float(z2),
                "carrier_plane_squared": _clean_float(pi_z_sq),
            }

        r_sq = -z2 / pi_z_sq
        s_min = -self.alg.gp(z_dual, pi_z) / pi_z_sq
        # Ensure s_min is normalized (-e_inf . s_min == 1)
        w_s = -self.alg.scalar_product(self.e_inf, s_min)
        if abs(w_s) < 1.0e-13:
            # Two planes meeting in a line: e_inf . Pi_1 = e_inf . Pi_2 = 0
            return {
                "intersection_type": "line_intersection",
                "is_real": True,
                "z_dual_squared": _clean_float(z2),
                "carrier_plane_squared": _clean_float(pi_z_sq),
            }
        s_min_n = s_min / w_s
        center = np.array([s_min_n[1], s_min_n[2], s_min_n[4]], dtype=np.float64)
        n_vec = np.array([pi_z[1], pi_z[2], pi_z[4]], dtype=np.float64)
        n_hat = n_vec / float(np.linalg.norm(n_vec))
        # Plane offset d from Pi_Z / ||n_vec|| = n_hat + d * e_inf => d = -e_o . (Pi_Z / ||n_vec||)
        pi_unit = pi_z / float(np.linalg.norm(n_vec))
        plane_d = -self.alg.scalar_product(self.e_o, pi_unit)
        # Canonicalize normal sign deterministically (first non-zero component positive)
        for comp in n_hat:
            if abs(comp) > 1.0e-12:
                if comp < 0.0:
                    n_hat = -n_hat
                    plane_d = -plane_d
                break

        # Conformal center point C = S_min + 0.5 * S_min^2 * e_inf (check C . C == 0)
        s_min_sq = self.alg.scalar_product(s_min_n, s_min_n)
        c_conf = s_min_n + 0.5 * s_min_sq * self.e_inf
        c_null_err = abs(self.alg.scalar_product(c_conf, c_conf))

        if r_sq > 1.0e-12:
            itype = "real_circle"
            radius = math.sqrt(r_sq)
            is_real = True
        elif r_sq >= -1.0e-12:
            itype = "tangent_point"
            radius = 0.0
            is_real = True
        else:
            itype = "imaginary_circle"
            radius = math.sqrt(-r_sq)
            is_real = False

        # Generate 4 witness points on the real circle to verify P(p) _| Z == 0
        sample_points: list[list[float]] = []
        max_incidence_err = 0.0
        if is_real:
            if radius > 0.0:
                ref = np.array([1.0, 0.0, 0.0]) if abs(n_hat[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
                t1 = np.cross(n_hat, ref)
                t1 = t1 / float(np.linalg.norm(t1))
                t2 = np.cross(n_hat, t1)
                for ang in (0.0, 0.5 * math.pi, math.pi, 1.5 * math.pi):
                    pt = center + radius * (math.cos(ang) * t1 + math.sin(ang) * t2)
                    sample_points.append([_clean_float(c) for c in pt])
                    p_mv = self.embed_point(pt)
                    inc = self.alg.lcont(p_mv, z_dual)
                    max_incidence_err = max(max_incidence_err, float(np.max(np.abs(inc))) / max(1.0, z_norm))
            else:
                sample_points.append([_clean_float(c) for c in center])
                p_mv = self.embed_point(center)
                inc = self.alg.lcont(p_mv, z_dual)
                max_incidence_err = float(np.max(np.abs(inc))) / max(1.0, z_norm)

        return {
            "intersection_type": itype,
            "is_real": is_real,
            "center": [_clean_float(c) for c in center],
            "radius": _clean_float(radius),
            "radius_squared": _clean_float(r_sq),
            "normal": [_clean_float(c) for c in n_hat],
            "carrier_plane_offset": _clean_float(plane_d),
            "s_min_radius_sq_consistency_err": _clean_float(abs(s_min_sq - r_sq)),
            "center_conformal_null_err": _clean_float(c_null_err),
            "z_dual_squared": _clean_float(z2),
            "carrier_plane_squared": _clean_float(pi_z_sq),
            "sample_points": sample_points,
            "max_cga_incidence_err": _clean_float(max_incidence_err),
        }

    def extract_point_pair_from_dual_trivector(self, b_dual: np.ndarray) -> dict[str, Any]:
        """Extract exact 3D point pair (or tangent point / flat point) from B_dual = S1 ^ S2 ^ S3.

        Primal point pair: PP = B_dual* = -B_dual * I5 (grade 2).
        Real point pair iff PP^2 > 0 (Delta = sqrt(PP^2)).
        Projector:
          v = e_inf _| PP
          w = PP |_ v
          Q_+ = w + Delta * v,  Q_- = w - Delta * v
          P_1 = Q_+ / (-e_inf . Q_+),  P_2 = Q_- / (-e_inf . Q_-)
        """
        b_norm = float(np.linalg.norm(b_dual))
        if b_norm < 1.0e-13:
            return {
                "intersection_type": "degenerate_or_dependent",
                "is_real": False,
                "points": [],
                "pp_squared": 0.0,
            }

        pp = self.dual(b_dual)  # Grade-2 primal point pair
        pp_sq = self.alg.scalar_product(pp, pp)
        b_dual_sq = self.alg.scalar_product(b_dual, b_dual)
        v = self.alg.lcont(self.e_inf, pp)
        w = self.alg.rcont(pp, v)
        denom = -self.alg.scalar_product(self.e_inf, w)

        # Flat point case (e.g. intersection of 3 planes: PP = lambda * (P0 ^ e_inf))
        if abs(denom) < 1.0e-13:
            # Check if PP is a flat point (PP ^ e_inf == 0 and PP != 0)
            if float(np.linalg.norm(self.alg.wedge(pp, self.e_inf))) < 1.0e-11 and pp_sq > 1.0e-22:
                # For F = lambda * (P0 ^ e_inf): e_o _| F = lambda * (-0.5*||x0||^2 e_inf + P0)
                # and -e_inf . (e_o _| F) = lambda!
                eo_f = self.alg.lcont(self.e_o, pp)
                lam = -self.alg.scalar_product(self.e_inf, eo_f)
                if abs(lam) > 1.0e-14:
                    q_flat = eo_f / lam
                    x0 = np.array([q_flat[1], q_flat[2], q_flat[4]], dtype=np.float64)
                    p0 = self.embed_point(x0)
                    inc_err = float(np.max(np.abs(self.alg.lcont(p0, b_dual)))) / max(1.0, b_norm)
                    return {
                        "intersection_type": "flat_point",
                        "is_real": True,
                        "points": [[_clean_float(c) for c in x0]],
                        "pp_squared": _clean_float(pp_sq),
                        "b_dual_squared": _clean_float(b_dual_sq),
                        "point_null_errors": [_clean_float(abs(self.alg.scalar_product(p0, p0)))],
                        "max_cga_incidence_err": _clean_float(inc_err),
                    }
            return {
                "intersection_type": "degenerate_or_parallel",
                "is_real": False,
                "points": [],
                "pp_squared": _clean_float(pp_sq),
                "b_dual_squared": _clean_float(b_dual_sq),
            }

        scale_pp = max(1.0, float(np.linalg.norm(pp)) ** 2)
        if pp_sq < -1.0e-12 * scale_pp:
            return {
                "intersection_type": "no_real_intersection",
                "is_real": False,
                "points": [],
                "pp_squared": _clean_float(pp_sq),
                "b_dual_squared": _clean_float(b_dual_sq),
            }

        if abs(pp_sq) <= 1.0e-12 * scale_pp:
            # Tangent single point (Delta == 0)
            p0_mv = w / denom
            x0, null0, _ = self.extract_point(p0_mv)
            inc0 = float(np.max(np.abs(self.alg.lcont(p0_mv, b_dual)))) / max(1.0, b_norm)
            return {
                "intersection_type": "tangent_point",
                "is_real": True,
                "points": [[_clean_float(c) for c in x0]],
                "pp_squared": _clean_float(pp_sq),
                "b_dual_squared": _clean_float(b_dual_sq),
                "point_null_errors": [_clean_float(null0)],
                "max_cga_incidence_err": _clean_float(inc0),
            }

        delta = math.sqrt(pp_sq)
        q_plus = w + delta * v
        q_minus = w - delta * v
        x1, null1, _ = self.extract_point(q_plus)
        x2, null2, _ = self.extract_point(q_minus)

        # Deterministic lexicographic sort of the 2 extracted points
        pair = sorted([(x1, null1), (x2, null2)], key=lambda item: (round(float(item[0][0]), 10), round(float(item[0][1]), 10), round(float(item[0][2]), 10)))
        pts = [pair[0][0], pair[1][0]]
        nulls = [pair[0][1], pair[1][1]]

        # Independently verify P_k _| B_dual == 0 and -2 (P1 . P2) == ||x1 - x2||^2
        p1_mv = self.embed_point(pts[0])
        p2_mv = self.embed_point(pts[1])
        inc1 = float(np.max(np.abs(self.alg.lcont(p1_mv, b_dual)))) / max(1.0, b_norm)
        inc2 = float(np.max(np.abs(self.alg.lcont(p2_mv, b_dual)))) / max(1.0, b_norm)
        sep_cga_sq = -2.0 * self.alg.scalar_product(p1_mv, p2_mv)
        sep_euc_sq = float(np.dot(pts[0] - pts[1], pts[0] - pts[1]))

        return {
            "intersection_type": "point_pair",
            "is_real": True,
            "points": [[_clean_float(c) for c in pt] for pt in pts],
            "point_separation": _clean_float(math.sqrt(max(0.0, sep_euc_sq))),
            "separation_cga_vs_euclid_err": _clean_float(abs(sep_cga_sq - sep_euc_sq)),
            "pp_squared": _clean_float(pp_sq),
            "b_dual_squared": _clean_float(b_dual_sq),
            "point_null_errors": [_clean_float(n) for n in nulls],
            "max_cga_incidence_err": _clean_float(max(inc1, inc2)),
        }


_CGA41_SINGLETON: ConformalGA41 | None = None


def get_cga41() -> ConformalGA41:
    global _CGA41_SINGLETON
    if _CGA41_SINGLETON is None:
        _CGA41_SINGLETON = ConformalGA41()
    return _CGA41_SINGLETON


def _parse_sphere_spec(raw: Any, name: str) -> tuple[np.ndarray, float]:
    if not isinstance(raw, Mapping):
        raise CliffordOracleError(f"Sphere '{name}' must be an object with 'center' and 'radius'.")
    _validate_allowed_keys(raw, frozenset({"center", "radius"}), name)
    if "center" not in raw or "radius" not in raw:
        raise CliffordOracleError(f"Sphere '{name}' requires 'center' (3D) and 'radius' (>= 0).")
    center = _assert_vec(raw["center"], 3, f"{name}.center")
    radius = _assert_float(raw["radius"], f"{name}.radius", lo=0.0)
    return center, radius


def _parse_plane_spec(raw: Any, name: str) -> tuple[np.ndarray, float]:
    """Parse plane specification returning (unit_normal, signed_distance_from_origin)."""
    if not isinstance(raw, Mapping):
        raise CliffordOracleError(f"Plane '{name}' must be an object with 'normal' and 'distance' (or 'point').")
    _validate_allowed_keys(raw, frozenset({"normal", "distance", "point"}), name)
    if "normal" not in raw:
        raise CliffordOracleError(f"Plane '{name}' requires 'normal' (non-zero 3D vector).")
    normal = _assert_vec(raw["normal"], 3, f"{name}.normal")
    norm = float(np.linalg.norm(normal))
    if norm < 1.0e-15:
        raise CliffordOracleError(f"Plane '{name}.normal' must be non-zero.")
    n_hat = normal / norm
    if "distance" in raw and "point" in raw:
        raise CliffordOracleError(f"Plane '{name}': provide either 'distance' OR 'point', not both.")
    if "point" in raw:
        pt = _assert_vec(raw["point"], 3, f"{name}.point")
        dist = float(np.dot(n_hat, pt))
    else:
        dist = _assert_float(raw.get("distance", 0.0), f"{name}.distance")
    return n_hat, dist


def conformal_ga_cl41_sphere_plane_intersection_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """5D Conformal Geometric Algebra Cl(4,1) point embedding, circles & 3-sphere trilateration."""
    _validate_allowed_keys(
        params,
        frozenset({"operation", "points", "spheres", "planes", "sphere", "plane"}),
        "conformal_ga_cl41_sphere_plane_intersection",
    )
    op = _assert_str_choice(
        params.get("operation", "three_sphere_trilateration"),
        (
            "embed_points",
            "sphere_sphere_circle",
            "sphere_plane_circle",
            "three_sphere_trilateration",
            "sphere_sphere_plane",
            "three_plane_point",
        ),
        "operation",
    )
    cga = get_cga41()
    null_check = cga.verify_null_basis()

    if op == "embed_points":
        raw_pts = params.get("points")
        if not isinstance(raw_pts, (list, tuple)) or len(raw_pts) < 1 or len(raw_pts) > MAX_POINTS_BATCH:
            raise CliffordOracleError(f"Operation 'embed_points' requires 1..{MAX_POINTS_BATCH} 3D points.")
        pts = [_assert_vec(p, 3, f"points[{i}]") for i, p in enumerate(raw_pts)]
        embedded = [cga.embed_point(p) for p in pts]
        null_errs = [abs(cga.alg.scalar_product(pm, pm)) for pm in embedded]
        einf_dots = [cga.alg.scalar_product(cga.e_inf, pm) for pm in embedded]
        max_dist_err = 0.0
        pairwise: list[dict[str, Any]] = []
        for i in range(len(pts)):
            for j in range(i + 1, len(pts)):
                cga_d2 = -2.0 * cga.alg.scalar_product(embedded[i], embedded[j])
                euc_d2 = float(np.dot(pts[i] - pts[j], pts[i] - pts[j]))
                err = abs(cga_d2 - euc_d2) / max(1.0, euc_d2)
                max_dist_err = max(max_dist_err, err)
                pairwise.append(
                    {
                        "i": i,
                        "j": j,
                        "cga_dist_sq": _clean_float(cga_d2),
                        "euclid_dist_sq": _clean_float(euc_d2),
                        "rel_err": _clean_float(err),
                    }
                )
        max_null = max(null_errs)
        max_einf_err = max(abs(v + 1.0) for v in einf_dots)
        verified = bool(
            null_check["null_basis_verified"]
            and max_null < ZERO_TOL
            and max_einf_err < ZERO_TOL
            and max_dist_err < ZERO_TOL
        )
        return {
            "ok": True,
            "action": "conformal_ga_cl41_sphere_plane_intersection",
            "operation": op,
            "signature": "Cl(4,1)",
            "schema_version": SCHEMA_VERSION,
            "null_basis": null_check,
            "embedded_points": [cga.alg.format_multivector(pm) for pm in embedded],
            "pairwise_distances": pairwise,
            "verification": {
                "null_basis_verified": null_check["null_basis_verified"],
                "max_point_null_err": _clean_float(max_null),
                "max_einf_normalization_err": _clean_float(max_einf_err),
                "max_distance_formula_rel_err": _clean_float(max_dist_err),
                "all_invariants_verified": verified,
            },
            "owner_sovereign": owner_sovereign_contract(),
        }

    if op == "sphere_sphere_circle":
        raw_spheres = params.get("spheres")
        if not isinstance(raw_spheres, (list, tuple)) or len(raw_spheres) != 2:
            raise CliffordOracleError("Operation 'sphere_sphere_circle' requires exactly 2 spheres.")
        c1, r1 = _parse_sphere_spec(raw_spheres[0], "spheres[0]")
        c2, r2 = _parse_sphere_spec(raw_spheres[1], "spheres[1]")
        s1 = cga.dual_sphere(c1, r1)
        s2 = cga.dual_sphere(c2, r2)
        z_dual = cga.alg.wedge(s1, s2)
        circle = cga.extract_circle_from_dual_bivector(z_dual)

        # Independent Euclidean verification of every sampled circle point against both spheres
        max_sphere_res = 0.0
        if circle.get("is_real") and circle.get("sample_points"):
            for sp in circle["sample_points"]:
                pv = np.array(sp, dtype=np.float64)
                e1 = abs(float(np.linalg.norm(pv - c1)) - r1)
                e2 = abs(float(np.linalg.norm(pv - c2)) - r2)
                max_sphere_res = max(max_sphere_res, e1, e2)
        s1_sq_err = abs(cga.alg.scalar_product(s1, s1) - r1 * r1)
        s2_sq_err = abs(cga.alg.scalar_product(s2, s2) - r2 * r2)
        verified = bool(
            null_check["null_basis_verified"]
            and s1_sq_err < 1.0e-12 * max(1.0, r1 * r1)
            and s2_sq_err < 1.0e-12 * max(1.0, r2 * r2)
            and max_sphere_res < 1.0e-12 * max(1.0, r1, r2)
            and circle.get("max_cga_incidence_err", 0.0) < 1.0e-12
            and circle.get("center_conformal_null_err", 0.0) < 1.0e-12
        )
        return {
            "ok": True,
            "action": "conformal_ga_cl41_sphere_plane_intersection",
            "operation": op,
            "signature": "Cl(4,1)",
            "schema_version": SCHEMA_VERSION,
            "null_basis": null_check,
            "dual_circle_bivector": cga.alg.format_multivector(z_dual),
            "circle": circle,
            "verification": {
                "null_basis_verified": null_check["null_basis_verified"],
                "dual_sphere_sq_max_err": _clean_float(max(s1_sq_err, s2_sq_err)),
                "max_euclidean_sphere_residual": _clean_float(max_sphere_res),
                "max_cga_incidence_err": _clean_float(circle.get("max_cga_incidence_err", 0.0)),
                "center_conformal_null_err": _clean_float(circle.get("center_conformal_null_err", 0.0)),
                "all_invariants_verified": verified,
            },
            "owner_sovereign": owner_sovereign_contract(),
        }

    if op == "sphere_plane_circle":
        raw_s = params.get("sphere")
        if raw_s is None and isinstance(params.get("spheres"), (list, tuple)) and len(params["spheres"]) == 1:
            raw_s = params["spheres"][0]
        raw_pl = params.get("plane")
        if raw_pl is None and isinstance(params.get("planes"), (list, tuple)) and len(params["planes"]) == 1:
            raw_pl = params["planes"][0]
        if raw_s is None or raw_pl is None:
            raise CliffordOracleError("Operation 'sphere_plane_circle' requires 'sphere' and 'plane'.")
        c1, r1 = _parse_sphere_spec(raw_s, "sphere")
        n_raw, d_raw = _parse_plane_spec(raw_pl, "plane")
        s1 = cga.dual_sphere(c1, r1)
        pi1, n_hat, d_unit = cga.dual_plane(n_raw, d_raw)
        z_dual = cga.alg.wedge(s1, pi1)
        circle = cga.extract_circle_from_dual_bivector(z_dual)

        max_geom_res = 0.0
        if circle.get("is_real") and circle.get("sample_points"):
            for sp in circle["sample_points"]:
                pv = np.array(sp, dtype=np.float64)
                es = abs(float(np.linalg.norm(pv - c1)) - r1)
                ep = abs(float(np.dot(n_hat, pv)) - d_unit)
                max_geom_res = max(max_geom_res, es, ep)
        pi_sq_err = abs(cga.alg.scalar_product(pi1, pi1) - 1.0)
        verified = bool(
            null_check["null_basis_verified"]
            and pi_sq_err < ZERO_TOL
            and max_geom_res < 1.0e-12 * max(1.0, r1, abs(d_unit))
            and circle.get("max_cga_incidence_err", 0.0) < 1.0e-12
        )
        return {
            "ok": True,
            "action": "conformal_ga_cl41_sphere_plane_intersection",
            "operation": op,
            "signature": "Cl(4,1)",
            "schema_version": SCHEMA_VERSION,
            "null_basis": null_check,
            "dual_circle_bivector": cga.alg.format_multivector(z_dual),
            "circle": circle,
            "verification": {
                "null_basis_verified": null_check["null_basis_verified"],
                "plane_unit_sq_err": _clean_float(pi_sq_err),
                "max_euclidean_sphere_plane_residual": _clean_float(max_geom_res),
                "max_cga_incidence_err": _clean_float(circle.get("max_cga_incidence_err", 0.0)),
                "all_invariants_verified": verified,
            },
            "owner_sovereign": owner_sovereign_contract(),
        }

    if op == "three_sphere_trilateration":
        raw_spheres = params.get("spheres")
        if not isinstance(raw_spheres, (list, tuple)) or len(raw_spheres) != 3:
            raise CliffordOracleError("Operation 'three_sphere_trilateration' requires exactly 3 spheres.")
        specs = [_parse_sphere_spec(raw_spheres[i], f"spheres[{i}]") for i in range(3)]
        dual_objs = [cga.dual_sphere(c, r) for c, r in specs]
        b_dual = cga.alg.wedge(cga.alg.wedge(dual_objs[0], dual_objs[1]), dual_objs[2])
        pair_res = cga.extract_point_pair_from_dual_trivector(b_dual)

        max_sphere_dist_err = 0.0
        max_ipns_dot_err = 0.0
        for pt_list in pair_res.get("points", []):
            pv = np.array(pt_list, dtype=np.float64)
            p_mv = cga.embed_point(pv)
            for (c_j, r_j), s_j in zip(specs, dual_objs):
                max_sphere_dist_err = max(max_sphere_dist_err, abs(float(np.linalg.norm(pv - c_j)) - r_j))
                max_ipns_dot_err = max(max_ipns_dot_err, abs(cga.alg.scalar_product(p_mv, s_j)))

        scale_r = max(1.0, max(r for _, r in specs), max(float(np.linalg.norm(c)) for c, _ in specs))
        max_null = max(pair_res.get("point_null_errors", [0.0])) if pair_res.get("point_null_errors") else 0.0
        verified = bool(
            null_check["null_basis_verified"]
            and max_sphere_dist_err < 1.0e-12 * scale_r
            and max_ipns_dot_err < 1.0e-11 * (scale_r ** 2)
            and max_null < 1.0e-12 * (scale_r ** 2)
            and pair_res.get("max_cga_incidence_err", 0.0) < 1.0e-12
        )
        return {
            "ok": True,
            "action": "conformal_ga_cl41_sphere_plane_intersection",
            "operation": op,
            "signature": "Cl(4,1)",
            "schema_version": SCHEMA_VERSION,
            "null_basis": null_check,
            "dual_point_pair_trivector": cga.alg.format_multivector(b_dual),
            "point_pair": pair_res,
            "points": pair_res.get("points", []),
            "verification": {
                "null_basis_verified": null_check["null_basis_verified"],
                "max_trilateration_radius_err": _clean_float(max_sphere_dist_err),
                "max_ipns_sphere_dot_err": _clean_float(max_ipns_dot_err),
                "max_point_null_err": _clean_float(max_null),
                "max_cga_incidence_err": _clean_float(pair_res.get("max_cga_incidence_err", 0.0)),
                "all_invariants_verified": verified,
            },
            "owner_sovereign": owner_sovereign_contract(),
        }

    if op == "sphere_sphere_plane":
        raw_spheres = params.get("spheres")
        raw_pl = params.get("plane")
        if raw_pl is None and isinstance(params.get("planes"), (list, tuple)) and len(params["planes"]) == 1:
            raw_pl = params["planes"][0]
        if not isinstance(raw_spheres, (list, tuple)) or len(raw_spheres) != 2 or raw_pl is None:
            raise CliffordOracleError("Operation 'sphere_sphere_plane' requires 2 'spheres' and 1 'plane'.")
        specs = [_parse_sphere_spec(raw_spheres[i], f"spheres[{i}]") for i in range(2)]
        n_raw, d_raw = _parse_plane_spec(raw_pl, "plane")
        s1 = cga.dual_sphere(*specs[0])
        s2 = cga.dual_sphere(*specs[1])
        pi1, n_hat, d_unit = cga.dual_plane(n_raw, d_raw)
        b_dual = cga.alg.wedge(cga.alg.wedge(s1, s2), pi1)
        pair_res = cga.extract_point_pair_from_dual_trivector(b_dual)

        max_geom_err = 0.0
        for pt_list in pair_res.get("points", []):
            pv = np.array(pt_list, dtype=np.float64)
            for c_j, r_j in specs:
                max_geom_err = max(max_geom_err, abs(float(np.linalg.norm(pv - c_j)) - r_j))
            max_geom_err = max(max_geom_err, abs(float(np.dot(n_hat, pv)) - d_unit))

        scale_g = max(1.0, abs(d_unit), max(r for _, r in specs), max(float(np.linalg.norm(c)) for c, _ in specs))
        verified = bool(
            null_check["null_basis_verified"]
            and max_geom_err < 1.0e-12 * scale_g
            and pair_res.get("max_cga_incidence_err", 0.0) < 1.0e-12
        )
        return {
            "ok": True,
            "action": "conformal_ga_cl41_sphere_plane_intersection",
            "operation": op,
            "signature": "Cl(4,1)",
            "schema_version": SCHEMA_VERSION,
            "null_basis": null_check,
            "dual_point_pair_trivector": cga.alg.format_multivector(b_dual),
            "point_pair": pair_res,
            "points": pair_res.get("points", []),
            "verification": {
                "null_basis_verified": null_check["null_basis_verified"],
                "max_geometric_residual": _clean_float(max_geom_err),
                "max_cga_incidence_err": _clean_float(pair_res.get("max_cga_incidence_err", 0.0)),
                "all_invariants_verified": verified,
            },
            "owner_sovereign": owner_sovereign_contract(),
        }

    # op == "three_plane_point"
    raw_planes = params.get("planes")
    if not isinstance(raw_planes, (list, tuple)) or len(raw_planes) != 3:
        raise CliffordOracleError("Operation 'three_plane_point' requires exactly 3 planes.")
    p_specs = [_parse_plane_spec(raw_planes[i], f"planes[{i}]") for i in range(3)]
    dual_planes = [cga.dual_plane(n, d) for n, d in p_specs]
    b_dual = cga.alg.wedge(cga.alg.wedge(dual_planes[0][0], dual_planes[1][0]), dual_planes[2][0])
    flat_res = cga.extract_point_pair_from_dual_trivector(b_dual)
    max_plane_err = 0.0
    for pt_list in flat_res.get("points", []):
        pv = np.array(pt_list, dtype=np.float64)
        for _, n_hat, d_unit in dual_planes:
            max_plane_err = max(max_plane_err, abs(float(np.dot(n_hat, pv)) - d_unit))
    scale_p = max(1.0, max(abs(d_u) for _, _, d_u in dual_planes))
    verified = bool(
        null_check["null_basis_verified"]
        and max_plane_err < 1.0e-12 * scale_p
        and flat_res.get("max_cga_incidence_err", 0.0) < 1.0e-12
    )
    return {
        "ok": True,
        "action": "conformal_ga_cl41_sphere_plane_intersection",
        "operation": op,
        "signature": "Cl(4,1)",
        "schema_version": SCHEMA_VERSION,
        "null_basis": null_check,
        "dual_flat_point_trivector": cga.alg.format_multivector(b_dual),
        "flat_point": flat_res,
        "points": flat_res.get("points", []),
        "verification": {
            "null_basis_verified": null_check["null_basis_verified"],
            "max_plane_residual": _clean_float(max_plane_err),
            "max_cga_incidence_err": _clean_float(flat_res.get("max_cga_incidence_err", 0.0)),
            "all_invariants_verified": verified,
        },
        "owner_sovereign": owner_sovereign_contract(),
    }


# ---------------------------------------------------------------------------
# Action 4: `dirac_sta_maxwell_electromagnetism` (Spacetime Algebra Cl(1,3))
# ---------------------------------------------------------------------------


def _sta_basis_objects() -> tuple[CliffordAlgebra, np.ndarray, list[np.ndarray], np.ndarray]:
    """Return Cl(1,3) algebra, gamma_0, relative spatial bivectors [sigma_1, sigma_2, sigma_3], and I."""
    alg = get_algebra(1, 3, 0)
    g0 = alg.basis_vector(0)
    sigmas = [alg.gp(alg.basis_vector(k + 1), g0) for k in range(3)]
    ps_i = alg.pseudoscalar(1.0)  # gamma_0 gamma_1 gamma_2 gamma_3, I^2 = -1
    return alg, g0, sigmas, ps_i


def _build_faraday_bivector(
    e_vec: np.ndarray, b_vec: np.ndarray, *, sign_ib: float = 1.0
) -> np.ndarray:
    alg, _, sigmas, ps_i = _sta_basis_objects()
    e_biv = sum((e_vec[k] * sigmas[k] for k in range(3)), alg.zero())
    b_biv = sum((b_vec[k] * sigmas[k] for k in range(3)), alg.zero())
    return e_biv + sign_ib * alg.gp(ps_i, b_biv)


def _split_faraday_bivector(f_mv: np.ndarray, *, sign_ib: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Space-time split of Faraday bivector F = E + sign_ib * I * B relative to gamma_0.

    Since gamma_0 sigma_k gamma_0 = -sigma_k and gamma_0 (I sigma_k) gamma_0 = +(I sigma_k):
      E = 0.5 * (F - gamma_0 F gamma_0)
      sign_ib * I * B = 0.5 * (F + gamma_0 F gamma_0)
    """
    alg, g0, sigmas, ps_i = _sta_basis_objects()
    g0_f_g0 = alg.gp(alg.gp(g0, f_mv), g0)
    e_biv = 0.5 * (f_mv - g0_f_g0)
    ib_biv = 0.5 * (f_mv + g0_f_g0)
    # Recover B = -sign_ib * I * (sign_ib * I * B) since I^2 = -1
    b_biv = -sign_ib * alg.gp(ps_i, ib_biv)
    e_out = np.array([alg.scalar_product(e_biv, sigmas[k]) for k in range(3)], dtype=np.float64)
    b_out = np.array([alg.scalar_product(b_biv, sigmas[k]) for k in range(3)], dtype=np.float64)
    return e_out, b_out


def _analytic_lorentz_eb_transform(
    e_vec: np.ndarray, b_vec: np.ndarray, beta: np.ndarray, *, boost_mode: str, sign_ib: float = 1.0
) -> tuple[np.ndarray, np.ndarray]:
    """Independent Griffiths / Landau-Lifshitz relativistic E, B field transformation."""
    b2 = float(np.dot(beta, beta))
    if b2 < 1.0e-30:
        return e_vec.copy(), b_vec.copy()
    gamma = 1.0 / math.sqrt(1.0 - b2)
    # Passive boost to frame moving at +beta: E' = gamma(E + beta x B) - (gamma^2/(gamma+1))(beta.E)beta
    # Active boost by +beta: negate beta. Flip sign_ib flips B -> -B.
    s = 1.0 if boost_mode == "passive" else -1.0
    b_eff = s * beta
    b_signed = sign_ib * b_vec
    coeff = (gamma * gamma) / (gamma + 1.0)
    e_prime = gamma * (e_vec + np.cross(b_eff, b_signed)) - coeff * float(np.dot(b_eff, e_vec)) * b_eff
    b_prime_s = gamma * (b_signed - np.cross(b_eff, e_vec)) - coeff * float(np.dot(b_eff, b_signed)) * b_eff
    return e_prime, sign_ib * b_prime_s


def dirac_sta_maxwell_electromagnetism_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """Spacetime Algebra Cl(1,3) Maxwell Faraday bivector F = E + I*B & Lorentz invariants."""
    _validate_allowed_keys(
        params,
        frozenset(
            {
                "e_field",
                "b_field",
                "boost_beta",
                "boost_mode",
                "rotation_axis",
                "rotation_angle",
                "faraday_sign",
            }
        ),
        "dirac_sta_maxwell_electromagnetism",
    )
    e_vec = _assert_vec(params.get("e_field", [1.5, -0.5, 0.8]), 3, "e_field")
    b_vec = _assert_vec(params.get("b_field", [0.4, 1.1, -0.7]), 3, "b_field")
    beta_vec = _assert_vec(params.get("boost_beta", [0.6, 0.0, 0.0]), 3, "boost_beta")
    boost_mode = _assert_str_choice(params.get("boost_mode", "passive"), ("passive", "active"), "boost_mode")
    f_sign_str = _assert_str_choice(params.get("faraday_sign", "+1"), ("+1", "-1"), "faraday_sign")
    sign_ib = 1.0 if f_sign_str == "+1" else -1.0

    alg, g0, _, ps_i = _sta_basis_objects()
    f_mv = _build_faraday_bivector(e_vec, b_vec, sign_ib=sign_ib)
    f_rev = alg.reverse(f_mv)

    # Exact square F^2 and F * ~F in Cl(1,3)
    f_sq = alg.gp(f_mv, f_mv)
    f_frev = alg.gp(f_mv, f_rev)

    inv1_cga = float(f_sq[0])       # <F^2>_0 = ||E||^2 - ||B||^2
    inv2_f2_cga = float(f_sq[15])   # coeff of I in <F^2>_4 = +2 * sign_ib * (E . B)
    inv2_ffrev_cga = float(f_frev[15])  # coeff of I in <F * ~F>_4 = -2 * sign_ib * (E . B)

    e2_minus_b2 = float(np.dot(e_vec, e_vec) - np.dot(b_vec, b_vec))
    e_dot_b = float(np.dot(e_vec, b_vec))

    # Check that F^2 has ZERO grade-1, grade-2, grade-3 leakage
    f_sq_non_04 = f_sq - alg.grade_project(f_sq, 0) - alg.grade_project(f_sq, 4)
    f_sq_leak_err = float(np.max(np.abs(f_sq_non_04)))

    # STA Electromagnetic Energy-Momentum vector: T(gamma_0) = -0.5 * F * gamma_0 * F
    # = 0.5*(||E||^2 + ||B||^2) * gamma_0 + (E x B)^k * gamma_k (for sign_ib = +1)
    t_g0 = -0.5 * alg.gp(alg.gp(f_mv, g0), f_mv)
    energy_density_sta = float(t_g0[1 << 0])
    poynting_sta = np.array([t_g0[1 << 1], t_g0[1 << 2], t_g0[1 << 3]], dtype=np.float64)
    energy_density_exact = 0.5 * float(np.dot(e_vec, e_vec) + np.dot(b_vec, b_vec))
    poynting_exact = sign_ib * np.cross(e_vec, b_vec)

    # Construct Lorentz boost (and optional spatial rotation) rotor L
    _, l_boost, _, beta_checked, phi, gamma_lorentz = build_lorentz_boost_rotor(
        "Cl(1,3)", velocity_beta=beta_vec, boost_mode=boost_mode
    )
    has_rot = "rotation_axis" in params or "rotation_angle" in params
    if has_rot:
        r_axis = _assert_vec(params.get("rotation_axis", [0.0, 0.0, 1.0]), 3, "rotation_axis")
        r_angle = _assert_float(params.get("rotation_angle", 0.0), "rotation_angle", lo=-1.0e4, hi=1.0e4)
        _, r_spat = build_lorentz_spatial_rotor("Cl(1,3)", r_axis, r_angle)
        l_tot = alg.gp(l_boost, r_spat)
        r_norm = float(np.linalg.norm(r_axis))
        r_u = r_axis / r_norm if r_norm > 1.0e-15 else np.array([0.0, 0.0, 1.0], dtype=np.float64)
        r3_mat = _rodrigues_so3_matrix(r_u, r_angle)
    else:
        l_tot = l_boost
        r3_mat = np.eye(3, dtype=np.float64)

    rotor_unit_err = float(np.max(np.abs(alg.gp(l_tot, alg.reverse(l_tot)) - alg.scalar(1.0))))

    # Boost Faraday bivector: F' = L * F * ~L
    f_prime = alg.sandwich(l_tot, f_mv)
    f_prime_sq = alg.gp(f_prime, f_prime)
    f_prime_frev = alg.gp(f_prime, alg.reverse(f_prime))
    e_prime, b_prime = _split_faraday_bivector(f_prime, sign_ib=sign_ib)

    # Independent analytic check (first rotate E, B by R3, then apply Lorentz boost)
    e_rot = r3_mat @ e_vec
    b_rot = r3_mat @ b_vec
    e_prime_analytic, b_prime_analytic = _analytic_lorentz_eb_transform(
        e_rot, b_rot, beta_checked, boost_mode=boost_mode, sign_ib=sign_ib
    )

    inv1_prime = float(f_prime_sq[0])
    inv2_f2_prime = float(f_prime_sq[15])
    inv2_ffrev_prime = float(f_prime_frev[15])
    e2_minus_b2_prime = float(np.dot(e_prime, e_prime) - np.dot(b_prime, b_prime))
    e_dot_b_prime = float(np.dot(e_prime, b_prime))

    scale_f2 = max(1.0, float(np.dot(e_vec, e_vec) + np.dot(b_vec, b_vec)))
    scale_boost = scale_f2 * (gamma_lorentz ** 2)
    scale_eb_prime = max(1.0, float(np.linalg.norm(e_prime_analytic) + np.linalg.norm(b_prime_analytic)))

    inv1_formula_err = abs(inv1_cga - e2_minus_b2) / scale_f2
    inv2_formula_err = abs(inv2_f2_cga - 2.0 * sign_ib * e_dot_b) / scale_f2
    inv2_ffrev_formula_err = abs(inv2_ffrev_cga - (-2.0 * sign_ib * e_dot_b)) / scale_f2

    inv1_boost_err = abs(inv1_prime - inv1_cga) / scale_boost
    inv2_boost_err = abs(inv2_f2_prime - inv2_f2_cga) / scale_boost
    inv2_ffrev_boost_err = abs(inv2_ffrev_prime - inv2_ffrev_cga) / scale_boost
    inv1_vec_boost_err = abs(e2_minus_b2_prime - e2_minus_b2) / scale_boost
    inv2_vec_boost_err = abs(e_dot_b_prime - e_dot_b) / scale_boost

    e_transform_err = float(np.max(np.abs(e_prime - e_prime_analytic))) / scale_eb_prime
    b_transform_err = float(np.max(np.abs(b_prime - b_prime_analytic))) / scale_eb_prime
    energy_err = abs(energy_density_sta - energy_density_exact) / scale_f2
    poynting_err = float(np.max(np.abs(poynting_sta - poynting_exact))) / scale_f2

    is_null_field = bool(abs(e2_minus_b2) < 1.0e-12 * scale_f2 and abs(e_dot_b) < 1.0e-12 * scale_f2)

    verified = bool(
        rotor_unit_err < ZERO_TOL * (gamma_lorentz ** 2)
        and f_sq_leak_err < ZERO_TOL * scale_f2
        and inv1_formula_err < ZERO_TOL
        and inv2_formula_err < ZERO_TOL
        and inv2_ffrev_formula_err < ZERO_TOL
        and inv1_boost_err < ZERO_TOL
        and inv2_boost_err < ZERO_TOL
        and inv2_ffrev_boost_err < ZERO_TOL
        and inv1_vec_boost_err < ZERO_TOL
        and inv2_vec_boost_err < ZERO_TOL
        and e_transform_err < ZERO_TOL
        and b_transform_err < ZERO_TOL
        and energy_err < ZERO_TOL
        and poynting_err < ZERO_TOL
    )

    return {
        "ok": True,
        "action": "dirac_sta_maxwell_electromagnetism",
        "signature": "Cl(1,3)",
        "boost_mode": boost_mode,
        "faraday_sign": f_sign_str,
        "schema_version": SCHEMA_VERSION,
        "e_field": [_clean_float(x) for x in e_vec],
        "b_field": [_clean_float(x) for x in b_vec],
        "boost_beta": [_clean_float(x) for x in beta_checked],
        "rapidity": _clean_float(phi),
        "lorentz_gamma": _clean_float(gamma_lorentz),
        "faraday_bivector": alg.format_multivector(f_mv),
        "boosted_faraday_bivector": alg.format_multivector(f_prime),
        "boosted_e_field": [_clean_float(x) for x in e_prime],
        "boosted_b_field": [_clean_float(x) for x in b_prime],
        "invariants": {
            "f_sq_grade0_scalar": _clean_float(inv1_cga),
            "e_sq_minus_b_sq": _clean_float(e2_minus_b2),
            "boosted_f_sq_grade0_scalar": _clean_float(inv1_prime),
            "f_sq_grade4_pseudoscalar_coeff": _clean_float(inv2_f2_cga),
            "f_frev_grade4_pseudoscalar_coeff": _clean_float(inv2_ffrev_cga),
            "boosted_f_sq_grade4_pseudoscalar_coeff": _clean_float(inv2_f2_prime),
            "boosted_f_frev_grade4_pseudoscalar_coeff": _clean_float(inv2_ffrev_prime),
            "e_dot_b": _clean_float(e_dot_b),
            "boosted_e_dot_b": _clean_float(e_dot_b_prime),
            "is_null_em_field": is_null_field,
        },
        "stress_energy": {
            "energy_density_sta": _clean_float(energy_density_sta),
            "energy_density_exact": _clean_float(energy_density_exact),
            "poynting_vector_sta": [_clean_float(x) for x in poynting_sta],
            "poynting_vector_exact": [_clean_float(x) for x in poynting_exact],
        },
        "verification": {
            "rotor_unit_err": _clean_float(rotor_unit_err),
            "f_sq_spurious_grade_err": _clean_float(f_sq_leak_err),
            "inv1_formula_rel_err": _clean_float(inv1_formula_err),
            "inv2_f2_formula_rel_err": _clean_float(inv2_formula_err),
            "inv2_ffrev_formula_rel_err": _clean_float(inv2_ffrev_formula_err),
            "inv1_boost_invariance_rel_err": _clean_float(inv1_boost_err),
            "inv2_f2_boost_invariance_rel_err": _clean_float(inv2_boost_err),
            "inv2_ffrev_boost_invariance_rel_err": _clean_float(inv2_ffrev_boost_err),
            "e_field_lorentz_transform_rel_err": _clean_float(e_transform_err),
            "b_field_lorentz_transform_rel_err": _clean_float(b_transform_err),
            "energy_density_rel_err": _clean_float(energy_err),
            "poynting_vector_rel_err": _clean_float(poynting_err),
            "all_invariants_verified": verified,
        },
        "owner_sovereign": owner_sovereign_contract(),
    }


# ---------------------------------------------------------------------------
# Action 5: `pga_3d_motor_rigid_kinematics` (3D PGA Cl(3,0,1))
# ---------------------------------------------------------------------------


class PGA301:
    """Plane-based 3D Projective Geometric Algebra Cl(3,0,1).

    Basis: e1, e2, e3 (+1) at bits 0, 1, 2; e0 (degenerate, e0^2 = 0) at bit 3.
    Canonical pseudoscalar: eps = e1 e2 e3 e0 (mask 15, eps^2 = 0); I0 = e0 e1 e2 e3 = -eps.
    Euclidean pseudoscalar: I3 = e1 e2 e3 (mask 7, I3^2 = -1).
    Objects:
      - Plane (grade 1): pi = n1 e1 + n2 e2 + n3 e3 - d e0  (n . x = d)
      - Point (grade 3): P(p) = (1 - e0 p) I3 = e123 - px e0 e23 + py e0 e13 - pz e0 e12
      - Line  (grade 2): L = u_hat I3 + e0 m, where m = q x u_hat, u_hat . m = 0, L^2 = -1
      - Motor (even):    M = exp(-(theta/2) L - (d/2) eps L) = exp(-(theta/2) L - (d/2) e0 u_hat)
                         with M * ~M = 1, acting on ALL objects X via M * X * ~M.
    """

    def __init__(self) -> None:
        self.alg: CliffordAlgebra = get_algebra(3, 0, 1)
        self.basis_labels: tuple[str, ...] = ("1", "2", "3", "0")
        self.e1: np.ndarray = self.alg.basis_vector(0)
        self.e2: np.ndarray = self.alg.basis_vector(1)
        self.e3: np.ndarray = self.alg.basis_vector(2)
        self.e0: np.ndarray = self.alg.basis_vector(3)
        self.i3: np.ndarray = self.alg.basis_blade(0b0111, 1.0)    # e123
        self.eps: np.ndarray = self.alg.basis_blade(0b1111, 1.0)   # e1230
        self.i0: np.ndarray = -self.eps                             # e0 e1 e2 e3 = -e1230

        # Precompute Poincare/Hodge dual maps: e_S ^ J(e_S) = I0 = e0 e1 e2 e3
        # Using canonical sign table for wedge with I0 (mask 15, value -1 on canonical e1230)
        self._hodge_idx: np.ndarray = np.empty(16, dtype=np.int64)
        self._hodge_sign: np.ndarray = np.empty(16, dtype=np.float64)
        self._unhodge_idx: np.ndarray = np.empty(16, dtype=np.int64)
        self._unhodge_sign: np.ndarray = np.empty(16, dtype=np.float64)
        for s in range(16):
            comp = 15 ^ s
            # e_s ^ e_comp = sign_table[s, comp] * e1230 = -sign_table[s, comp] * I0
            # We want e_s ^ (h_sign * e_comp) = +I0 => h_sign = -sign_table[s, comp]
            hs = -float(self.alg.sign_table[s, comp])
            self._hodge_idx[s] = comp
            self._hodge_sign[s] = hs
            # Inverse: J^{-1}(e_comp) = (1/hs) * e_s = hs * e_s
            self._unhodge_idx[comp] = s
            self._unhodge_sign[comp] = hs

    def hodge_dual(self, mv: np.ndarray) -> np.ndarray:
        out = np.zeros(16, dtype=np.float64)
        for s in range(16):
            out[self._hodge_idx[s]] = self._hodge_sign[s] * mv[s]
        return out

    def hodge_undual(self, mv: np.ndarray) -> np.ndarray:
        out = np.zeros(16, dtype=np.float64)
        for s in range(16):
            out[self._unhodge_idx[s]] = self._unhodge_sign[s] * mv[s]
        return out

    def join(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Regressive join product A v B = J^{-1}(J(A) ^ J(B))."""
        return self.hodge_undual(self.alg.wedge(self.hodge_dual(a), self.hodge_dual(b)))

    def point(self, p: np.ndarray) -> np.ndarray:
        """Grade-3 PGA point P(p) = (1 - e0 p) I3."""
        p_vec = p[0] * self.e1 + p[1] * self.e2 + p[2] * self.e3
        return self.alg.gp(self.alg.scalar(1.0) - self.alg.gp(self.e0, p_vec), self.i3)

    def extract_point(self, p_mv: np.ndarray) -> np.ndarray:
        """Extract 3D Cartesian point from grade-3 PGA point P(p)."""
        w = float(p_mv[0b0111])  # e123 weight
        if abs(w) < 1.0e-14:
            raise CliffordOracleError("Cannot extract finite 3D coordinates from ideal point at infinity.")
        pn = p_mv / w
        # P(p) = e123 - px (e0 e23) + py (e0 e13) - pz (e0 e12)
        # Check canonical blades:
        # e230 = e2 e3 e0 = +e0 e23 (2 swaps), mask 0b1110 = 14 => pn[14] = -px
        # e130 = e1 e3 e0 = +e0 e13 (2 swaps), mask 0b1101 = 13 => pn[13] = +py
        # e120 = e1 e2 e0 = +e0 e12 (2 swaps), mask 0b1011 = 11 => pn[11] = -pz
        return np.array([-pn[14], pn[13], -pn[11]], dtype=np.float64)

    def plane(self, normal: np.ndarray, distance: float) -> tuple[np.ndarray, np.ndarray, float]:
        """Grade-1 PGA plane n_hat . x = d -> pi = n_hat - d e0."""
        norm = float(np.linalg.norm(normal))
        if norm < 1.0e-15:
            raise CliffordOracleError("PGA plane normal must be non-zero.")
        n_hat = normal / norm
        d_u = float(distance)
        return n_hat[0] * self.e1 + n_hat[1] * self.e2 + n_hat[2] * self.e3 - d_u * self.e0, n_hat, d_u

    def pluecker_line(
        self, direction: np.ndarray, *, point_on_line: np.ndarray | None = None, moment: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Construct unit Pluecker line L = u_hat I3 + e0 m (u_hat . m = 0, L^2 = -1)."""
        d_norm = float(np.linalg.norm(direction))
        if d_norm < 1.0e-15:
            raise CliffordOracleError("Pluecker line 'direction' must be non-zero.")
        u_hat = direction / d_norm
        if moment is not None:
            m_vec = np.asarray(moment, dtype=np.float64) / d_norm
            if abs(float(np.dot(u_hat, m_vec))) > 1.0e-9 * max(1.0, float(np.linalg.norm(m_vec))):
                raise CliffordOracleError(
                    f"Pluecker moment violates Klein quadric orthogonality (u . m = {float(np.dot(u_hat, m_vec)):.4g} != 0)."
                )
        else:
            q = np.zeros(3, dtype=np.float64) if point_on_line is None else np.asarray(point_on_line, dtype=np.float64)
            m_vec = np.cross(q, u_hat)
        u_mv = u_hat[0] * self.e1 + u_hat[1] * self.e2 + u_hat[2] * self.e3
        m_mv = m_vec[0] * self.e1 + m_vec[1] * self.e2 + m_vec[2] * self.e3
        line_mv = self.alg.gp(u_mv, self.i3) + self.alg.gp(self.e0, m_mv)
        return line_mv, u_hat, m_vec

    def extract_pluecker_from_line(self, line_mv: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        """Extract direction u and moment m from grade-2 PGA line L = u I3 + e0 m.

        Canonical blades:
          u I3 = u1 e23 - u2 e13 + u3 e12 -> masks: e23=6, e13=5, e12=3
          e0 m = -m1 e10 - m2 e20 - m3 e30 -> masks: e10=9, e20=10, e30=12 (since e_k e0 = -e0 e_k!)
        """
        u = np.array([line_mv[6], -line_mv[5], line_mv[3]], dtype=np.float64)
        m = np.array([-line_mv[9], -line_mv[10], -line_mv[12]], dtype=np.float64)
        klein = float(np.dot(u, m))
        return u, m, klein

    def screw_motor(
        self,
        direction: np.ndarray,
        angle: float,
        translation_d: float,
        *,
        point_on_axis: np.ndarray | None = None,
        moment: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Exact PGA screw motor M = exp(-(theta/2) L - (d/2) eps L) = exp(-(theta/2) L - (d/2) e0 u_hat)."""
        d_norm = float(np.linalg.norm(direction))
        if d_norm < 1.0e-15:
            if abs(angle) < 1.0e-15 and abs(translation_d) < 1.0e-15:
                return self.alg.scalar(1.0), self.alg.zero(), np.array([0.0, 0.0, 1.0]), np.zeros(3)
            raise CliffordOracleError("Screw axis 'direction' must be non-zero.")

        line_mv, u_hat, m_vec = self.pluecker_line(direction, point_on_line=point_on_axis, moment=moment)
        half_th = 0.5 * angle
        half_d = 0.5 * translation_d
        c = math.cos(half_th)
        s = math.sin(half_th)

        # Verify eps * L == e0 * u_hat explicitly
        eps_l = self.alg.gp(self.eps, line_mv)
        # M = (c - s * L) * (1 - (d/2) * eps * L)
        rot_part = self.alg.scalar(c) - s * line_mv
        trans_part = self.alg.scalar(1.0) - half_d * eps_l
        motor = self.alg.gp(rot_part, trans_part)
        return motor, line_mv, u_hat, m_vec

    def translator(self, t_vec: np.ndarray) -> np.ndarray:
        """Pure PGA translator T = exp(-0.5 * e0 * t) = 1 - 0.5 * e0 * t."""
        t_mv = t_vec[0] * self.e1 + t_vec[1] * self.e2 + t_vec[2] * self.e3
        return self.alg.scalar(1.0) - 0.5 * self.alg.gp(self.e0, t_mv)

    def motor_logarithm(self, motor: np.ndarray) -> dict[str, Any]:
        """Exact Chasles screw decomposition of any unit PGA motor M (M * ~M = 1)."""
        m = motor.copy()
        # Normalize canonical Spin(3,0,1) sign so scalar part >= 0
        if m[0] < -1.0e-15:
            m = -m
        s_scal = float(m[0])
        b_euc = np.array([m[6], -m[5], m[3]], dtype=np.float64)    # Euclidean part of B = -sin(th/2) u_hat
        b_id = np.array([-m[9], -m[10], -m[12]], dtype=np.float64) # Ideal part of B: e0 * b_id
        # p_ps = coeff of I0 = -coeff of canonical eps (mask 15)
        p_ps = -float(m[15])

        sin_half = float(np.linalg.norm(b_euc))
        if sin_half < 1.0e-13:
            # Pure translation (theta == 0): M = 1 - 0.5 * e0 * t => b_id = -0.5 * t => t = -2 * b_id
            t_vec = -2.0 * b_id
            d_val = float(np.linalg.norm(t_vec))
            u_hat = t_vec / d_val if d_val > 1.0e-15 else np.array([0.0, 0.0, 1.0], dtype=np.float64)
            return {
                "motion_type": "pure_translation" if d_val > 1.0e-13 else "identity",
                "angle_rad": 0.0,
                "translation_d": _clean_float(d_val),
                "pitch": None,
                "axis_direction": [_clean_float(c) for c in u_hat],
                "axis_moment": [0.0, 0.0, 0.0],
                "axis_closest_point": [0.0, 0.0, 0.0],
                "translation_vector": [_clean_float(c) for c in t_vec],
                "klein_quadric_err": 0.0,
            }

        theta = 2.0 * math.atan2(sin_half, s_scal)
        u_hat = -b_euc / sin_half
        d_val = (2.0 * p_ps) / sin_half
        # b_id = -sin_half * m_vec - (d/2) * cos_half * u_hat
        m_vec = -(b_id + 0.5 * d_val * s_scal * u_hat) / sin_half
        klein_err = abs(float(np.dot(u_hat, m_vec)))
        # Closest point on screw axis to origin: q_perp = u_hat x m_vec
        q_perp = np.cross(u_hat, m_vec)
        pitch = d_val / theta if abs(theta) > 1.0e-14 else None

        return {
            "motion_type": "general_screw" if abs(d_val) > 1.0e-13 else "pure_rotation",
            "angle_rad": _clean_float(theta),
            "translation_d": _clean_float(d_val),
            "pitch": _clean_float(pitch) if pitch is not None else None,
            "axis_direction": [_clean_float(c) for c in u_hat],
            "axis_moment": [_clean_float(c) for c in m_vec],
            "axis_closest_point": [_clean_float(c) for c in q_perp],
            "klein_quadric_err": _clean_float(klein_err),
        }

    def motor_to_se3(self, motor: np.ndarray) -> np.ndarray:
        """Extract exact 4x4 SE(3) homogeneous matrix from PGA motor M."""
        origin_img = self.extract_point(self.alg.sandwich(motor, self.point(np.zeros(3))))
        mat = np.eye(4, dtype=np.float64)
        mat[0:3, 3] = origin_img
        for j in range(3):
            ej = np.zeros(3, dtype=np.float64)
            ej[j] = 1.0
            img = self.extract_point(self.alg.sandwich(motor, self.point(ej)))
            mat[0:3, j] = img - origin_img
        return mat

    @staticmethod
    def analytic_screw_se3(
        direction: np.ndarray, angle: float, translation_d: float, point_on_axis: np.ndarray
    ) -> np.ndarray:
        """Independent SE(3) matrix for rotation by angle around axis through q plus d*u_hat."""
        d_norm = float(np.linalg.norm(direction))
        u_hat = direction / d_norm if d_norm > 1.0e-15 else np.array([0.0, 0.0, 1.0], dtype=np.float64)
        r3 = _rodrigues_so3_matrix(u_hat, angle)
        t_vec = point_on_axis - r3 @ point_on_axis + translation_d * u_hat
        mat = np.eye(4, dtype=np.float64)
        mat[0:3, 0:3] = r3
        mat[0:3, 3] = t_vec
        return mat

    def point_to_line_incidence(self, p: np.ndarray, line_mv: np.ndarray) -> tuple[float, np.ndarray]:
        """Commutator 0.5*(L*P - P*L) = e0 * (m - p x u_hat) * I3 has norm == dist(p, L)."""
        p_mv = self.point(p)
        comm = self.alg.commutator(line_mv, p_mv)
        # Extract Euclidean 3-vector from e0 * v * I3:
        # e0 e1 e123 = e0 e23 = +e230 (mask 14)
        # e0 e2 e123 = -e0 e13 = -e130 (mask 13)
        # e0 e3 e123 = +e0 e12 = +e120 (mask 11)
        vec = np.array([comm[14], -comm[13], comm[11]], dtype=np.float64)
        return float(np.linalg.norm(vec)), comm

    def line_line_incidence(self, l1: np.ndarray, l2: np.ndarray) -> dict[str, Any]:
        """Exact Pluecker line-line incidence via L1 ^ L2 and <L1 * L2>_0."""
        wedge_12 = self.alg.wedge(l1, l2)
        # L1 ^ L2 = (u1 . m2 + u2 . m1) * I0 = -(u1 . m2 + u2 . m1) * eps
        recip_pga = -float(wedge_12[15])
        cos_alpha = -float(self.alg.scalar_product(l1, l2))
        u1, m1, k1 = self.extract_pluecker_from_line(l1)
        u2, m2, k2 = self.extract_pluecker_from_line(l2)
        recip_direct = float(np.dot(u1, m2) + np.dot(u2, m1))
        sin_alpha = float(np.linalg.norm(np.cross(u1, u2)))
        is_parallel = sin_alpha < 1.0e-12
        is_coplanar = abs(recip_pga) < 1.0e-12
        if not is_parallel:
            skew_dist = abs(recip_pga) / sin_alpha
            relation = "intersecting" if is_coplanar else "skew"
        else:
            # Parallel lines: distance = ||m2 - (u1.u2)*m1|| (for unit directions)
            sign_u = 1.0 if float(np.dot(u1, u2)) >= 0.0 else -1.0
            skew_dist = float(np.linalg.norm(m2 - sign_u * m1))
            relation = "coincident" if skew_dist < 1.0e-12 else "parallel"
        return {
            "relation": relation,
            "coplanar": is_coplanar,
            "reciprocal_product_pga": _clean_float(recip_pga),
            "reciprocal_product_direct": _clean_float(recip_direct),
            "reciprocal_consistency_err": _clean_float(abs(recip_pga - recip_direct)),
            "cos_angle": _clean_float(max(-1.0, min(1.0, cos_alpha))),
            "sin_angle": _clean_float(sin_alpha),
            "shortest_distance": _clean_float(skew_dist),
            "line1_klein_err": _clean_float(abs(k1)),
            "line2_klein_err": _clean_float(abs(k2)),
        }


_PGA301_SINGLETON: PGA301 | None = None


def get_pga301() -> PGA301:
    global _PGA301_SINGLETON
    if _PGA301_SINGLETON is None:
        _PGA301_SINGLETON = PGA301()
    return _PGA301_SINGLETON


def _parse_motor_spec(raw: Any, name: str) -> tuple[np.ndarray, float, float, np.ndarray]:
    if not isinstance(raw, Mapping):
        raise CliffordOracleError(f"Motor spec '{name}' must be a JSON object.")
    _validate_allowed_keys(
        raw,
        frozenset({"axis_direction", "angle", "translation_d", "point_on_axis", "translation_vector"}),
        name,
    )
    if "translation_vector" in raw and raw["translation_vector"] is not None:
        if any(k in raw for k in ("axis_direction", "angle", "translation_d")):
            raise CliffordOracleError(f"Motor '{name}': use either 'translation_vector' OR screw params, not both.")
        tv = _assert_vec(raw["translation_vector"], 3, f"{name}.translation_vector")
        tn = float(np.linalg.norm(tv))
        u = tv / tn if tn > 1.0e-15 else np.array([0.0, 0.0, 1.0], dtype=np.float64)
        return u, 0.0, tn, np.zeros(3, dtype=np.float64)
    direction = _assert_vec(raw.get("axis_direction", [0.0, 0.0, 1.0]), 3, f"{name}.axis_direction")
    angle = _assert_float(raw.get("angle", 0.0), f"{name}.angle", lo=-1.0e4, hi=1.0e4)
    trans_d = _assert_float(raw.get("translation_d", 0.0), f"{name}.translation_d")
    q = _assert_vec(raw.get("point_on_axis", [0.0, 0.0, 0.0]), 3, f"{name}.point_on_axis")
    return direction, angle, trans_d, q


def _parse_line_spec(raw: Any, name: str) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    if not isinstance(raw, Mapping):
        raise CliffordOracleError(f"Line spec '{name}' must be a JSON object.")
    _validate_allowed_keys(raw, frozenset({"direction", "point", "moment", "point_a", "point_b"}), name)
    if "point_a" in raw or "point_b" in raw:
        pa = _assert_vec(raw["point_a"], 3, f"{name}.point_a")
        pb = _assert_vec(raw["point_b"], 3, f"{name}.point_b")
        return pb - pa, pa, None
    direction = _assert_vec(raw["direction"], 3, f"{name}.direction")
    pt = _assert_vec(raw["point"], 3, f"{name}.point") if ("point" in raw and raw["point"] is not None) else None
    mom = _assert_vec(raw["moment"], 3, f"{name}.moment") if ("moment" in raw and raw["moment"] is not None) else None
    if pt is not None and mom is not None:
        raise CliffordOracleError(f"Line '{name}': specify either 'point' OR 'moment', not both.")
    return direction, pt, mom


def pga_3d_motor_rigid_kinematics_action(params: Mapping[str, Any]) -> dict[str, Any]:
    """3D PGA Cl(3,0,1) screw motors, Chasles composition & Pluecker line incidence."""
    _validate_allowed_keys(
        params,
        frozenset(
            {
                "operation",
                "axis_direction",
                "angle",
                "translation_d",
                "point_on_axis",
                "translation_vector",
                "motor_1",
                "motor_2",
                "points",
                "plane",
                "line",
                "line_1",
                "line_2",
                "planes",
            }
        ),
        "pga_3d_motor_rigid_kinematics",
    )
    op = _assert_str_choice(
        params.get("operation", "screw_motor"),
        ("screw_motor", "chasles_compose", "pluecker_incidence"),
        "operation",
    )
    pga = get_pga301()
    sig_check = pga.alg.verify_basis_signature()

    if op == "pluecker_incidence":
        result: dict[str, Any] = {
            "ok": True,
            "action": "pga_3d_motor_rigid_kinematics",
            "operation": op,
            "signature": "Cl(3,0,1)",
            "schema_version": SCHEMA_VERSION,
        }
        checks_ok = [sig_check["basis_signature_verified"]]
        max_err = 0.0

        # Line-line Pluecker incidence
        if "line_1" in params and "line_2" in params:
            d1, p1, m1 = _parse_line_spec(params["line_1"], "line_1")
            d2, p2, m2 = _parse_line_spec(params["line_2"], "line_2")
            l1, u1, mom1 = pga.pluecker_line(d1, point_on_line=p1, moment=m1)
            l2, u2, mom2 = pga.pluecker_line(d2, point_on_line=p2, moment=m2)
            inc = pga.line_line_incidence(l1, l2)
            # Verify L ^ L == 0 (Klein quadric in PGA)
            l1_wedge_l1 = float(np.max(np.abs(pga.alg.wedge(l1, l1))))
            l2_wedge_l2 = float(np.max(np.abs(pga.alg.wedge(l2, l2))))
            l1_sq_err = abs(pga.alg.scalar_product(l1, l1) + 1.0)
            l2_sq_err = abs(pga.alg.scalar_product(l2, l2) + 1.0)
            max_err = max(max_err, inc["reciprocal_consistency_err"], l1_wedge_l1, l2_wedge_l2, l1_sq_err, l2_sq_err)
            checks_ok.append(max_err < ZERO_TOL)
            result["line_1"] = {
                "direction_unit": [_clean_float(c) for c in u1],
                "moment": [_clean_float(c) for c in mom1],
                "bivector": pga.alg.format_multivector(l1, blade_labels=pga.basis_labels),
            }
            result["line_2"] = {
                "direction_unit": [_clean_float(c) for c in u2],
                "moment": [_clean_float(c) for c in mom2],
                "bivector": pga.alg.format_multivector(l2, blade_labels=pga.basis_labels),
            }
            result["line_line_incidence"] = inc
            primary_line, primary_u, primary_m = l1, u1, mom1
        elif "line" in params and params["line"] is not None:
            d1, p1, m1 = _parse_line_spec(params["line"], "line")
            primary_line, primary_u, primary_m = pga.pluecker_line(d1, point_on_line=p1, moment=m1)
            result["line"] = {
                "direction_unit": [_clean_float(c) for c in primary_u],
                "moment": [_clean_float(c) for c in primary_m],
                "bivector": pga.alg.format_multivector(primary_line, blade_labels=pga.basis_labels),
            }
        else:
            primary_line = None
            primary_u = None
            primary_m = None

        # Meet of two planes -> Pluecker line
        if "planes" in params and params["planes"] is not None:
            raw_pls = params["planes"]
            if not isinstance(raw_pls, (list, tuple)) or len(raw_pls) != 2:
                raise CliffordOracleError("Parameter 'planes' in pluecker_incidence must have length 2.")
            n1_r, d1_r = _parse_plane_spec(raw_pls[0], "planes[0]")
            n2_r, d2_r = _parse_plane_spec(raw_pls[1], "planes[1]")
            pi1, n1_h, d1_u = pga.plane(n1_r, d1_r)
            pi2, n2_h, d2_u = pga.plane(n2_r, d2_r)
            meet_line = pga.alg.wedge(pi1, pi2)
            u_m, mom_m, klein_m = pga.extract_pluecker_from_line(meet_line)
            u_norm = float(np.linalg.norm(u_m))
            if u_norm > 1.0e-13:
                u_m_unit = u_m / u_norm
                mom_m_unit = mom_m / u_norm
                q_meet = np.cross(u_m_unit, mom_m_unit)
                # Verify q_meet lies on BOTH planes via P(q) ^ pi == 0
                inc_p1 = abs(float(pga.alg.wedge(pga.point(q_meet), pi1)[15]))
                inc_p2 = abs(float(pga.alg.wedge(pga.point(q_meet), pi2)[15]))
                max_err = max(max_err, abs(klein_m) / (u_norm ** 2), inc_p1, inc_p2)
                checks_ok.append(max(inc_p1, inc_p2) < ZERO_TOL)
                result["plane_meet_line"] = {
                    "parallel_planes": False,
                    "direction_unit": [_clean_float(c) for c in u_m_unit],
                    "moment": [_clean_float(c) for c in mom_m_unit],
                    "closest_point": [_clean_float(c) for c in q_meet],
                    "plane1_incidence_err": _clean_float(inc_p1),
                    "plane2_incidence_err": _clean_float(inc_p2),
                }
            else:
                result["plane_meet_line"] = {"parallel_planes": True}

        # Point-on-line distances and two-point join
        if "points" in params and params["points"] is not None:
            raw_pts = params["points"]
            if not isinstance(raw_pts, (list, tuple)) or len(raw_pts) < 1 or len(raw_pts) > MAX_POINTS_BATCH:
                raise CliffordOracleError(f"Parameter 'points' must contain 1..{MAX_POINTS_BATCH} 3D points.")
            pts = [_assert_vec(pt, 3, f"points[{i}]") for i, pt in enumerate(raw_pts)]
            if primary_line is not None and primary_u is not None and primary_m is not None:
                pt_inc: list[dict[str, Any]] = []
                for pt in pts:
                    d_pga, _ = pga.point_to_line_incidence(pt, primary_line)
                    d_euc = float(np.linalg.norm(primary_m - np.cross(pt, primary_u)))
                    err = abs(d_pga - d_euc)
                    max_err = max(max_err, err)
                    checks_ok.append(err < ZERO_TOL)
                    pt_inc.append(
                        {
                            "point": [_clean_float(c) for c in pt],
                            "distance_pga": _clean_float(d_pga),
                            "distance_exact": _clean_float(d_euc),
                            "on_line": bool(d_pga < 1.0e-12),
                            "consistency_err": _clean_float(err),
                        }
                    )
                result["point_line_incidences"] = pt_inc

            if len(pts) >= 2:
                diff = pts[1] - pts[0]
                if float(np.linalg.norm(diff)) > 1.0e-14:
                    joined = pga.join(pga.point(pts[0]), pga.point(pts[1]))
                    uj, mj, kj = pga.extract_pluecker_from_line(joined)
                    uj_norm = float(np.linalg.norm(uj))
                    uj_unit = uj / uj_norm
                    mj_unit = mj / uj_norm
                    d0, _ = pga.point_to_line_incidence(pts[0], joined / uj_norm)
                    d1_j, _ = pga.point_to_line_incidence(pts[1], joined / uj_norm)
                    max_err = max(max_err, d0, d1_j, abs(kj) / (uj_norm ** 2))
                    checks_ok.append(max(d0, d1_j) < ZERO_TOL)
                    result["joined_line_p0_p1"] = {
                        "direction_unit": [_clean_float(c) for c in uj_unit],
                        "moment": [_clean_float(c) for c in mj_unit],
                        "p0_dist_err": _clean_float(d0),
                        "p1_dist_err": _clean_float(d1_j),
                    }

            if "plane" in params and params["plane"] is not None:
                n_r, d_r = _parse_plane_spec(params["plane"], "plane")
                pi_mv, n_h, d_u = pga.plane(n_r, d_r)
                pl_inc: list[dict[str, Any]] = []
                for pt in pts:
                    sd_pga = float(pga.alg.wedge(pga.point(pt), pi_mv)[15])
                    sd_euc = float(np.dot(n_h, pt)) - d_u
                    err = abs(sd_pga - sd_euc)
                    max_err = max(max_err, err)
                    checks_ok.append(err < ZERO_TOL)
                    pl_inc.append(
                        {
                            "point": [_clean_float(c) for c in pt],
                            "signed_distance_pga": _clean_float(sd_pga),
                            "signed_distance_exact": _clean_float(sd_euc),
                            "on_plane": bool(abs(sd_pga) < 1.0e-12),
                        }
                    )
                result["point_plane_incidences"] = pl_inc

        if len(checks_ok) == 1:
            raise CliffordOracleError(
                "Operation 'pluecker_incidence' requires 'line_1'+'line_2', 'line'+'points', 'planes', or 'plane'+'points'."
            )

        result["verification"] = {
            "basis_signature_verified": sig_check["basis_signature_verified"],
            "max_incidence_consistency_err": _clean_float(max_err),
            "all_invariants_verified": all(checks_ok),
        }
        result["owner_sovereign"] = owner_sovereign_contract()
        return result

    # --- Screw Motor or Chasles Composition ---
    if op == "screw_motor":
        if "motor_1" in params and params["motor_1"] is not None:
            d1, th1, tr1, q1 = _parse_motor_spec(params["motor_1"], "motor_1")
        else:
            d1, th1, tr1, q1 = _parse_motor_spec(
                {
                    k: params[k]
                    for k in ("axis_direction", "angle", "translation_d", "point_on_axis", "translation_vector")
                    if k in params
                },
                "screw_motor",
            )
        motor, line_mv, u_hat, m_vec = pga.screw_motor(d1, th1, tr1, point_on_axis=q1)
        se3_expected = pga.analytic_screw_se3(d1, th1, tr1, q1)
        composed_flag = False
    else:
        # chasles_compose: M_tot = M2 * M1
        if "motor_1" not in params or "motor_2" not in params:
            raise CliffordOracleError("Operation 'chasles_compose' requires 'motor_1' and 'motor_2'.")
        d1, th1, tr1, q1 = _parse_motor_spec(params["motor_1"], "motor_1")
        d2, th2, tr2, q2 = _parse_motor_spec(params["motor_2"], "motor_2")
        m1, _, _, _ = pga.screw_motor(d1, th1, tr1, point_on_axis=q1)
        m2, _, _, _ = pga.screw_motor(d2, th2, tr2, point_on_axis=q2)
        motor = pga.alg.gp(m2, m1)
        se3_expected = pga.analytic_screw_se3(d2, th2, tr2, q2) @ pga.analytic_screw_se3(d1, th1, tr1, q1)
        composed_flag = True

    # Verify M * ~M == 1
    m_rev = pga.alg.reverse(motor)
    unit_err = float(np.max(np.abs(pga.alg.gp(motor, m_rev) - pga.alg.scalar(1.0))))

    # Chasles decomposition via exact motor logarithm & reconstruction verification
    chasles = pga.motor_logarithm(motor)
    rebuilt_motor, screw_line, u_eff, m_eff = pga.screw_motor(
        np.array(chasles["axis_direction"], dtype=np.float64),
        float(chasles["angle_rad"]),
        float(chasles["translation_d"]),
        moment=np.array(chasles["axis_moment"], dtype=np.float64),
    )
    # Match up to Spin(3,0,1) double cover sign +-1
    chasles_reconstruct_err = min(
        float(np.max(np.abs(motor - rebuilt_motor))),
        float(np.max(np.abs(motor + rebuilt_motor))),
    )
    # Screw axis invariance: M * L * ~M == L (for non-trivial rotation)
    axis_invariance_err = (
        float(np.max(np.abs(pga.alg.sandwich(motor, screw_line) - screw_line)))
        if chasles["motion_type"] in ("general_screw", "pure_rotation")
        else 0.0
    )

    # SE(3) parity
    se3_pga = pga.motor_to_se3(motor)
    scale_t = max(1.0, float(np.max(np.abs(se3_expected))))
    se3_err = float(np.max(np.abs(se3_pga - se3_expected))) / scale_t
    r3_pga = se3_pga[0:3, 0:3]
    r3_orth_err = float(np.max(np.abs(r3_pga.T @ r3_pga - np.eye(3))))
    r3_det = float(np.linalg.det(r3_pga))

    # Transform points (default tetrahedral frame if none supplied)
    if "points" in params and params["points"] is not None:
        raw_pts = params["points"]
        if not isinstance(raw_pts, (list, tuple)) or len(raw_pts) < 1 or len(raw_pts) > MAX_POINTS_BATCH:
            raise CliffordOracleError(f"Parameter 'points' must contain 1..{MAX_POINTS_BATCH} 3D points.")
        pts = [_assert_vec(p, 3, f"points[{i}]") for i, p in enumerate(raw_pts)]
    else:
        pts = [
            np.array([0.0, 0.0, 0.0]),
            np.array([1.0, 0.0, 0.0]),
            np.array([0.0, 1.0, 0.0]),
            np.array([0.0, 0.0, 1.0]),
        ]

    pts_out: list[np.ndarray] = []
    max_pt_se3_err = 0.0
    for pt in pts:
        img = pga.extract_point(pga.alg.sandwich(motor, pga.point(pt)))
        expected_pt = (se3_expected @ np.array([pt[0], pt[1], pt[2], 1.0]))[0:3]
        err = float(np.max(np.abs(img - expected_pt))) / max(1.0, float(np.linalg.norm(expected_pt)))
        max_pt_se3_err = max(max_pt_se3_err, err)
        pts_out.append(img)

    # Rigid pairwise distance preservation
    max_dist_pres_err = 0.0
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            d_in = float(np.linalg.norm(pts[i] - pts[j]))
            d_out = float(np.linalg.norm(pts_out[i] - pts_out[j]))
            max_dist_pres_err = max(max_dist_pres_err, abs(d_out - d_in) / max(1.0, d_in))

    # Optional plane transformation verification
    plane_res: dict[str, Any] | None = None
    plane_err = 0.0
    if "plane" in params and params["plane"] is not None:
        n_r, d_r = _parse_plane_spec(params["plane"], "plane")
        pi_mv, n_h, d_u = pga.plane(n_r, d_r)
        pi_img = pga.alg.sandwich(motor, pi_mv)
        n_img = np.array([pi_img[1], pi_img[2], pi_img[4]], dtype=np.float64)
        d_img = -float(pi_img[8])  # coeff of -e0 (mask 8)
        n_exp = se3_expected[0:3, 0:3] @ n_h
        d_exp = d_u + float(np.dot(n_exp, se3_expected[0:3, 3]))
        plane_err = max(
            float(np.max(np.abs(n_img - n_exp))),
            abs(d_img - d_exp) / max(1.0, abs(d_exp)),
        )
        plane_res = {
            "normal_transformed": [_clean_float(c) for c in n_img],
            "distance_transformed": _clean_float(d_img),
            "se3_consistency_err": _clean_float(plane_err),
        }

    verified = bool(
        sig_check["basis_signature_verified"]
        and unit_err < ZERO_TOL * scale_t
        and chasles_reconstruct_err < ZERO_TOL * scale_t
        and axis_invariance_err < ZERO_TOL * scale_t
        and se3_err < ZERO_TOL
        and r3_orth_err < ZERO_TOL
        and abs(r3_det - 1.0) < ZERO_TOL
        and max_pt_se3_err < ZERO_TOL
        and max_dist_pres_err < ZERO_TOL
        and plane_err < ZERO_TOL
    )

    out: dict[str, Any] = {
        "ok": True,
        "action": "pga_3d_motor_rigid_kinematics",
        "operation": op,
        "signature": "Cl(3,0,1)",
        "composed": composed_flag,
        "schema_version": SCHEMA_VERSION,
        "motor": pga.alg.format_multivector(motor, blade_labels=pga.basis_labels),
        "motor_reverse": pga.alg.format_multivector(m_rev, blade_labels=pga.basis_labels),
        "chasles_screw": chasles,
        "se3_matrix": [[_clean_float(v) for v in row] for row in se3_pga],
        "transformed_points": [[_clean_float(c) for c in pt] for pt in pts_out],
        "verification": {
            "basis_signature_verified": sig_check["basis_signature_verified"],
            "m_rev_m_unit_err": _clean_float(unit_err),
            "chasles_reconstruction_err": _clean_float(chasles_reconstruct_err),
            "screw_axis_invariance_err": _clean_float(axis_invariance_err),
            "se3_matrix_rel_err": _clean_float(se3_err),
            "rotation_orthogonality_err": _clean_float(r3_orth_err),
            "rotation_determinant": _clean_float(r3_det),
            "max_point_se3_rel_err": _clean_float(max_pt_se3_err),
            "max_pairwise_distance_rel_err": _clean_float(max_dist_pres_err),
            "plane_transform_err": _clean_float(plane_err),
            "all_invariants_verified": verified,
        },
        "owner_sovereign": owner_sovereign_contract(),
    }
    if plane_res is not None:
        out["transformed_plane"] = plane_res
    return out


# ---------------------------------------------------------------------------
# 6. OpenAI Tool Schema & Unified Fuzzer-Proof Dispatcher
# ---------------------------------------------------------------------------


def get_openai_tool_schema() -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": TOOL_NAME,
            "description": (
                "Wave-48E Tool #133 / Super-Engine #87: Exact Clifford Geometric Algebra Cl(p,q,r) "
                "(p+q+r <= 5, up to 32 blades), 3D Spinor Rotors & Relativistic Lorentz Boosts in "
                "Cl(3,0)/Cl(1,3)/Cl(3,1), 5D Conformal Geometric Algebra Cl(4,1) Sphere/Plane "
                "Intersections & 3-Sphere Trilateration, Spacetime Algebra Cl(1,3) Maxwell Faraday "
                "Electromagnetism, and 3D PGA Cl(3,0,1) Screw Motors & Pluecker Line Incidence Oracle."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": list(VALID_ACTIONS),
                        "description": "Geometric algebra oracle action to execute.",
                    },
                    "params": {
                        "type": "object",
                        "description": "Action-specific parameters object.",
                    },
                },
                "required": ["action"],
                "additionalProperties": True,
            },
        },
    }


CLIFFORD_CONFORMAL_GA_SCHEMA: dict[str, Any] = get_openai_tool_schema()
OPENAI_TOOL_SCHEMA: dict[str, Any] = CLIFFORD_CONFORMAL_GA_SCHEMA
TOOL_SCHEMA: dict[str, Any] = CLIFFORD_CONFORMAL_GA_SCHEMA


def dispatch_clifford_conformal_ga_oracle(payload: Any = _PARAMS_UNSET) -> dict[str, Any]:
    """Unified fuzzer-proof entrypoint for Wave-48E Tool #133 / Super-Engine #87."""
    global _DEFAULT_CERT_CACHE
    action_name: str | None = None
    try:
        if payload is _PARAMS_UNSET:
            return _error_response("Missing required arguments payload.", code="MISSING_ARGS")
        if payload is None:
            return _error_response("Arguments must be a dict or JSON string, not None.", code="NONE_ARGS")

        if isinstance(payload, str):
            if len(payload.encode("utf-8", errors="strict")) > MAX_JSON_ARG_BYTES:
                return _error_response(
                    f"JSON arguments exceed MAX_JSON_ARG_BYTES ({MAX_JSON_ARG_BYTES}).",
                    code="PAYLOAD_TOO_LARGE",
                )
            if not payload.strip():
                return _error_response("Empty JSON string argument.", code="MALFORMED_JSON")
            parsed_args = json.loads(payload)
            if not isinstance(parsed_args, dict):
                return _error_response("JSON arguments must decode to a JSON object.", code="INVALID_ROOT")
        elif isinstance(payload, Mapping):
            parsed_args = dict(payload)
        else:
            return _error_response(
                f"Arguments must be a dict or JSON string, got {type(payload).__name__}.",
                code="INVALID_ROOT",
            )

        _validate_input_tree(parsed_args)

        has_action = "action" in parsed_args
        has_mode = "mode" in parsed_args
        if has_action and has_mode:
            # Allow `mode` inside flat payload for actions like spinor_rotor_3d_and_lorentz_boost!
            raw_action = parsed_args["action"]
            if not isinstance(raw_action, str) or not raw_action.strip():
                return _error_response("Argument 'action' must be a non-empty string.", code="INVALID_ACTION")
            chosen = raw_action.strip()
        elif has_action:
            raw_action = parsed_args["action"]
            if not isinstance(raw_action, str) or not raw_action.strip():
                return _error_response("Argument 'action' must be a non-empty string.", code="INVALID_ACTION")
            chosen = raw_action.strip()
        elif has_mode:
            raw_mode = parsed_args["mode"]
            if not isinstance(raw_mode, str) or not raw_mode.strip():
                return _error_response("Argument 'mode' must be a non-empty string.", code="INVALID_ACTION")
            chosen = raw_mode.strip()
        else:
            return _error_response(
                f"Missing required string field 'action'. Valid actions: {list(VALID_ACTIONS)}.",
                code="MISSING_ACTION",
            )

        if len(chosen) > 128 or chosen not in VALID_ACTIONS:
            return _error_response(
                f"Unknown action {chosen!r}. Valid actions: {list(VALID_ACTIONS)}.",
                action=chosen[:128],
                code="UNKNOWN_ACTION",
            )
        action_name = chosen

        if "params" in parsed_args:
            raw_inner = parsed_args["params"]
            if raw_inner is None:
                return _error_response(
                    "Field 'params' must be a JSON object or JSON string, not None.",
                    action=action_name,
                    code="INVALID_PARAMS",
                )
            if isinstance(raw_inner, str):
                if len(raw_inner.encode("utf-8", errors="strict")) > MAX_JSON_ARG_BYTES:
                    return _error_response(
                        "JSON 'params' exceeds MAX_JSON_ARG_BYTES.",
                        action=action_name,
                        code="PAYLOAD_TOO_LARGE",
                    )
                inner_parsed = json.loads(raw_inner) if raw_inner.strip() else {}
                if not isinstance(inner_parsed, dict):
                    return _error_response(
                        "Field 'params' must decode to a JSON object.",
                        action=action_name,
                        code="INVALID_PARAMS",
                    )
                p_dict = inner_parsed
            elif isinstance(raw_inner, Mapping):
                p_dict = dict(raw_inner)
            else:
                return _error_response(
                    f"Field 'params' must be a dict or JSON object string, got {type(raw_inner).__name__}.",
                    action=action_name,
                    code="INVALID_PARAMS",
                )
            extra_top = set(parsed_args.keys()) - {"action", "params"}
            if extra_top:
                return _error_response(
                    f"Unexpected top-level keys alongside 'params': {sorted(extra_top)}.",
                    action=action_name,
                    code="UNKNOWN_KEYS",
                )
        else:
            drop_keys = {"action"} if has_action else {"mode"}
            p_dict = {k: v for k, v in parsed_args.items() if k not in drop_keys}

        _validate_input_tree(p_dict)

        if action_name == "clifford_multivector_product":
            res = clifford_multivector_product_action(p_dict)
        elif action_name == "spinor_rotor_3d_and_lorentz_boost":
            res = spinor_rotor_3d_and_lorentz_boost_action(p_dict)
        elif action_name == "conformal_ga_cl41_sphere_plane_intersection":
            res = conformal_ga_cl41_sphere_plane_intersection_action(p_dict)
        elif action_name == "dirac_sta_maxwell_electromagnetism":
            res = dirac_sta_maxwell_electromagnetism_action(p_dict)
        elif action_name == "pga_3d_motor_rigid_kinematics":
            res = pga_3d_motor_rigid_kinematics_action(p_dict)
        else:
            _validate_allowed_keys(p_dict, frozenset({"out_path", "seed"}), "certify_clifford_conformal_ga_suite")
            out_arg = _validate_safe_out_path(p_dict.get("out_path"))
            seed_arg = _assert_int_range(p_dict.get("seed", DEFAULT_SEED), 0, (1 << 31) - 1, "seed")
            if out_arg is None and seed_arg == DEFAULT_SEED and _DEFAULT_CERT_CACHE is not None:
                cert = copy.deepcopy(_DEFAULT_CERT_CACHE)
            else:
                cert = certify_clifford_conformal_ga_oracle(out_path=out_arg, seed=seed_arg)
                if out_arg is None and seed_arg == DEFAULT_SEED:
                    _DEFAULT_CERT_CACHE = copy.deepcopy(cert)
            res = {
                "ok": bool(cert["payload"]["all_invariants_passed"]),
                "action": "certify_clifford_conformal_ga_suite",
                "schema_version": SCHEMA_VERSION,
                "receipt": cert,
                "owner_sovereign": owner_sovereign_contract(),
            }

        clean = _sanitize_for_strict_json(res)
        json.dumps(clean, allow_nan=False)
        return clean
    except (CliffordOracleError, ValueError, TypeError, json.JSONDecodeError, np.linalg.LinAlgError) as exc:
        err = _error_response(str(exc), action=action_name, code="VALIDATION_ERROR")
        json.dumps(err, allow_nan=False)
        return err
    except Exception as exc:
        err = _error_response(f"{type(exc).__name__}: {exc}", action=action_name, code="INTERNAL_ERROR")
        json.dumps(err, allow_nan=False)
        return err


run_clifford_conformal_ga_oracle = dispatch_clifford_conformal_ga_oracle
run_tool = dispatch_clifford_conformal_ga_oracle
execute_tool = dispatch_clifford_conformal_ga_oracle
dispatch = dispatch_clifford_conformal_ga_oracle


# ---------------------------------------------------------------------------
# 7. 16-Invariant Tamper-Evident SHA-256 Self-Certification Suite
# ---------------------------------------------------------------------------


def verify_certification_receipt(receipt_or_path: Mapping[str, Any] | str | Path) -> dict[str, Any]:
    """Constant-time SHA-256 tamper verification of a certification receipt JSON."""
    file_sha256: str | None = None
    file_bytes: int | None = None
    try:
        if isinstance(receipt_or_path, (str, Path)):
            p = Path(receipt_or_path)
            if not p.is_file():
                return {"valid": False, "error": f"Receipt file not found: {p}"}
            raw_bytes = p.read_bytes()
            file_bytes = len(raw_bytes)
            file_sha256 = hashlib.sha256(raw_bytes).hexdigest()
            doc = json.loads(raw_bytes.decode("utf-8"))
        elif isinstance(receipt_or_path, Mapping):
            doc = dict(receipt_or_path)
        else:
            return {"valid": False, "error": "Unsupported receipt input type."}

        if not isinstance(doc, Mapping):
            return {"valid": False, "error": "Receipt root must be a JSON object."}
        if doc.get("schema_version") != RECEIPT_SCHEMA_VERSION:
            return {"valid": False, "error": f"Schema mismatch: {doc.get('schema_version')!r}"}
        if doc.get("module") != MODULE_NAME or doc.get("engine_id") != ENGINE_ID:
            return {"valid": False, "error": "Module/engine metadata mismatch."}
        if not validate_owner_sovereign_contract(doc.get("owner_sovereign")):
            return {"valid": False, "error": "Owner-Sovereign contract validation failed."}

        payload = doc.get("payload")
        if not isinstance(payload, Mapping):
            return {"valid": False, "error": "Missing receipt payload."}
        expected_payload_sha = _canonical_sha256(payload)
        claimed_payload_sha = str(doc.get("payload_sha256", ""))
        payload_match = hmac.compare_digest(expected_payload_sha, claimed_payload_sha)

        body_without_receipt_sha = {k: v for k, v in doc.items() if k != "receipt_sha256"}
        expected_receipt_sha = _canonical_sha256(body_without_receipt_sha)
        claimed_receipt_sha = str(doc.get("receipt_sha256", ""))
        receipt_match = hmac.compare_digest(expected_receipt_sha, claimed_receipt_sha)

        invariants_ok = bool(payload.get("all_invariants_passed") is True)
        valid = bool(payload_match and receipt_match and invariants_ok)
        res: dict[str, Any] = {
            "valid": valid,
            "payload_sha256_match": payload_match,
            "receipt_sha256_match": receipt_match,
            "all_invariants_passed": invariants_ok,
            "owner_sovereign_valid": True,
            "payload_sha256": claimed_payload_sha,
            "receipt_sha256": claimed_receipt_sha,
        }
        if file_sha256 is not None:
            res["file_sha256"] = file_sha256
            res["file_bytes"] = file_bytes
        return res
    except Exception as exc:
        return {"valid": False, "error": f"{type(exc).__name__}: {exc}"}


verify_receipt = verify_certification_receipt


def certify_clifford_conformal_ga_oracle(
    out_path: str | Path | None = None,
    *,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Run all 16 exact mathematical & security invariants and seal SHA-256 receipt."""
    t0 = time.perf_counter()
    seed_i = _assert_int_range(seed, 0, (1 << 31) - 1, "seed")
    rng = np.random.default_rng(seed_i)

    # INV-01: Cl(p,q,r) basis signatures & 32-blade associativity across 5 distinct signatures
    sigs = [(3, 0, 0), (1, 3, 0), (3, 0, 1), (4, 1, 0), (2, 2, 1)]
    max_assoc_err = 0.0
    max_sig_err = 0.0
    inv01_all = True
    for p, q, r in sigs:
        d = 1 << (p + q + r)
        a_vec = rng.uniform(-1.0, 1.0, size=d).tolist()
        b_vec = rng.uniform(-1.0, 1.0, size=d).tolist()
        c_vec = rng.uniform(-1.0, 1.0, size=d).tolist()
        res = clifford_multivector_product_action({"p": p, "q": q, "r": r, "a": a_vec, "b": b_vec, "c": c_vec, "grade": 2})
        v = res["verification"]
        max_assoc_err = max(max_assoc_err, v["associativity_rel_err"])
        max_sig_err = max(max_sig_err, v["basis_squares_max_err"], v["anticommutation_max_err"])
        inv01_all = inv01_all and res["ok"] and v["all_invariants_verified"]
    inv01 = bool(inv01_all and max_assoc_err < ZERO_TOL and max_sig_err < ZERO_TOL)

    # INV-02: Outer product, left contraction adjunction, grade projection & all 3 involutions
    a_41 = rng.uniform(-1.0, 1.0, size=32).tolist()
    b_41 = rng.uniform(-1.0, 1.0, size=32).tolist()
    c_41 = rng.uniform(-1.0, 1.0, size=32).tolist()
    res_mv = clifford_multivector_product_action({"signature": [4, 1, 0], "a": a_41, "b": b_41, "c": c_41, "grade": 3})
    vmv = res_mv["verification"]
    inv02 = bool(
        res_mv["ok"]
        and vmv["wedge_associativity_max_err"] < ZERO_TOL * 10.0
        and vmv["left_contraction_adjunction_max_err"] < ZERO_TOL * 10.0
        and vmv["reversion_anti_automorphism_max_err"] < ZERO_TOL * 10.0
        and vmv["grade_involution_automorphism_max_err"] < ZERO_TOL * 10.0
        and vmv["clifford_conjugate_anti_automorphism_max_err"] < ZERO_TOL * 10.0
        and vmv["grade_decomposition_sum_err"] < ZERO_TOL
        and vmv["all_invariants_verified"]
    )

    # INV-03: Cl(3,0) Euclidean rotors, composition, quaternion & SO(3) matrix equivalence
    r3_res = spinor_rotor_3d_and_lorentz_boost_action(
        {
            "mode": "euclidean_3d",
            "axis": [1.0, -2.0, 3.0],
            "angle": 1.2345,
            "second_axis": [-0.5, 1.5, 0.7],
            "second_angle": -0.8765,
            "vectors": [[1.0, 2.0, -3.0], [0.4, -0.9, 2.1], [-2.5, 0.3, 1.7]],
        }
    )
    vr3 = r3_res["verification"]
    inv03 = bool(
        r3_res["ok"]
        and vr3["all_invariants_verified"]
        and vr3["r_rev_r_unit_err"] < ZERO_TOL
        and vr3["so3_matrix_equivalence_err"] < ZERO_TOL
        and vr3["quaternion_equivalence_err"] < ZERO_TOL
        and vr3["max_norm_rel_err"] < ZERO_TOL
    )

    # INV-04: Relativistic Lorentz boosts & general 6-DOF rotors in Cl(1,3) AND Cl(3,1)
    lor_13 = spinor_rotor_3d_and_lorentz_boost_action(
        {
            "mode": "lorentz_boost",
            "signature": "Cl(1,3)",
            "velocity_beta": [0.45, -0.35, 0.25],
            "spatial_axis": [0.2, 0.9, -0.4],
            "spatial_angle": 0.77,
            "vectors": [[2.5, 0.8, -0.6, 0.4], [1.0, 1.0, 0.0, 0.0], [0.5, 1.2, -0.7, 0.9]],
        }
    )
    lor_31 = spinor_rotor_3d_and_lorentz_boost_action(
        {
            "mode": "lorentz_boost",
            "signature": "Cl(3,1)",
            "velocity_beta": [-0.3, 0.5, 0.4],
            "vectors": [[0.8, -0.6, 0.4, 2.5], [1.0, 0.0, 0.0, 1.0]],
        }
    )
    lor_gen = spinor_rotor_3d_and_lorentz_boost_action(
        {
            "mode": "spacetime_rotor",
            "signature": "Cl(1,3)",
            "bivector": {"e12": 0.7, "e13": -0.4, "e14": 0.3, "e23": 0.9, "e24": -0.5, "e34": 0.6},
            "vector": [3.0, -1.1, 0.7, 1.4],
        }
    )
    inv04 = bool(
        lor_13["ok"]
        and lor_13["verification"]["all_invariants_verified"]
        and lor_31["ok"]
        and lor_31["verification"]["all_invariants_verified"]
        and lor_gen["ok"]
        and lor_gen["verification"]["all_invariants_verified"]
        and lor_gen["verification"]["bivector_exp_taylor_err"] < ZERO_TOL
    )

    # INV-05: 5D CGA Cl(4,1) null basis & point embedding metric (-2 P1.P2 == ||x1-x2||^2)
    cga_pts = conformal_ga_cl41_sphere_plane_intersection_action(
        {
            "operation": "embed_points",
            "points": [[0.0, 0.0, 0.0], [1.5, -2.25, 3.75], [-4.0, 1.2, -0.8], [2.1, 3.3, -1.9]],
        }
    )
    inv05 = bool(cga_pts["ok"] and cga_pts["verification"]["all_invariants_verified"])

    # INV-06: Cl(4,1) sphere-sphere (S1 ^ S2) AND sphere-plane (S ^ Pi) circle extraction
    cga_ss = conformal_ga_cl41_sphere_plane_intersection_action(
        {
            "operation": "sphere_sphere_circle",
            "spheres": [
                {"center": [1.0, -2.0, 0.5], "radius": 5.0},
                {"center": [4.0, 2.0, 0.5], "radius": 4.0},
            ],
        }
    )
    cga_sp = conformal_ga_cl41_sphere_plane_intersection_action(
        {
            "operation": "sphere_plane_circle",
            "sphere": {"center": [1.0, 2.0, 3.0], "radius": 5.0},
            "plane": {"normal": [1.0, 2.0, 2.0], "distance": 2.0},
        }
    )
    # Exact analytic sphere-plane circle: n_hat = (1/3, 2/3, 2/3), signed distance d = 2.0,
    # h = n_hat . c - d = (1+4+6)/3 - 2 = 11/3 - 2 = 5/3 => r_c = sqrt(25 - 25/9) = sqrt(200)/3
    sp_r_exact = math.sqrt(25.0 - (5.0 / 3.0) ** 2)
    sp_r_err = abs(cga_sp["circle"]["radius"] - sp_r_exact)
    inv06 = bool(
        cga_ss["ok"]
        and cga_ss["circle"]["intersection_type"] == "real_circle"
        and cga_ss["verification"]["all_invariants_verified"]
        and cga_sp["ok"]
        and cga_sp["circle"]["intersection_type"] == "real_circle"
        and sp_r_err < 1.0e-12
        and cga_sp["verification"]["all_invariants_verified"]
    )

    # INV-07: Cl(4,1) 3-sphere trilateration (S1 ^ S2 ^ S3) exact 2-point extraction (< 1e-12)
    cga_tri = conformal_ga_cl41_sphere_plane_intersection_action(
        {
            "operation": "three_sphere_trilateration",
            "spheres": [
                {"center": [0.0, 0.0, 0.0], "radius": 5.0},
                {"center": [6.0, 0.0, 0.0], "radius": 5.0},
                {"center": [3.0, 4.0, 0.0], "radius": 5.0},
            ],
        }
    )
    # Exact solutions: x=3, y=0 => z^2 = 25 - 9 = 16 => (3, 0, +-4) -- wait: check s3: (3-3)^2 + (0-4)^2 + z^2 = 16 + z^2 = 25 => z = +-3!
    # Wait: check s1: 3^2 + y^2 + z^2 = 25, s2: (3-6)^2 + y^2 + z^2 = 25 => x=3, y^2+z^2=16;
    # s3: 0 + (y-4)^2 + z^2 = 25 => y^2 - 8y + 16 + z^2 = 25 => 16 - 8y + 16 = 25 => 8y = 7 => y = 7/8, z = +-sqrt(16 - 49/64) = +-sqrt(975)/8!
    cga_tri_oblique = conformal_ga_cl41_sphere_plane_intersection_action(
        {
            "operation": "three_sphere_trilateration",
            "spheres": [
                {"center": [1.2, -0.7, 2.3], "radius": 4.5},
                {"center": [-1.8, 2.1, 0.4], "radius": 5.2},
                {"center": [2.5, 1.9, -1.1], "radius": 4.8},
            ],
        }
    )
    exp_y = 7.0 / 8.0
    exp_z = math.sqrt(975.0) / 8.0
    tri_pts = cga_tri["points"]
    tri_exact_err = max(
        float(np.max(np.abs(np.array(tri_pts[0]) - np.array([3.0, exp_y, -exp_z])))),
        float(np.max(np.abs(np.array(tri_pts[1]) - np.array([3.0, exp_y, exp_z])))),
    ) if len(tri_pts) == 2 else 1.0
    inv07 = bool(
        cga_tri["ok"]
        and len(tri_pts) == 2
        and tri_exact_err < 1.0e-12
        and cga_tri["verification"]["all_invariants_verified"]
        and cga_tri_oblique["ok"]
        and len(cga_tri_oblique["points"]) == 2
        and cga_tri_oblique["verification"]["all_invariants_verified"]
        and cga_tri_oblique["verification"]["max_trilateration_radius_err"] < 1.0e-12
    )

    # INV-08: STA Cl(1,3) Maxwell Faraday bivector F = E + I*B Lorentz invariants under arbitrary boost + rotation
    maxw = dirac_sta_maxwell_electromagnetism_action(
        {
            "e_field": [2.3, -1.7, 0.9],
            "b_field": [-0.8, 1.4, 2.1],
            "boost_beta": [0.55, -0.42, 0.31],
            "boost_mode": "passive",
            "rotation_axis": [0.3, -0.8, 0.5],
            "rotation_angle": 1.15,
        }
    )
    vm = maxw["verification"]
    inv08 = bool(
        maxw["ok"]
        and vm["all_invariants_verified"]
        and vm["inv1_boost_invariance_rel_err"] < ZERO_TOL
        and vm["inv2_f2_boost_invariance_rel_err"] < ZERO_TOL
        and vm["inv2_ffrev_boost_invariance_rel_err"] < ZERO_TOL
        and vm["e_field_lorentz_transform_rel_err"] < ZERO_TOL
        and vm["b_field_lorentz_transform_rel_err"] < ZERO_TOL
    )

    # INV-09: STA Maxwell stress-energy (energy + Poynting) & null EM plane-wave Doppler shift
    beta_d = 0.6
    maxw_null = dirac_sta_maxwell_electromagnetism_action(
        {
            "e_field": [3.0, 0.0, 0.0],
            "b_field": [0.0, 3.0, 0.0],
            "boost_beta": [0.0, 0.0, beta_d],  # boost along propagation k_hat = E x B = +z
            "boost_mode": "passive",
        }
    )
    doppler_expected = math.sqrt((1.0 - beta_d) / (1.0 + beta_d))
    doppler_obs = float(np.linalg.norm(maxw_null["boosted_e_field"])) / 3.0
    doppler_err = abs(doppler_obs - doppler_expected)
    inv09 = bool(
        maxw_null["ok"]
        and maxw_null["invariants"]["is_null_em_field"]
        and maxw_null["verification"]["all_invariants_verified"]
        and doppler_err < ZERO_TOL
    )

    # INV-10: PGA Cl(3,0,1) screw motor exact M*~M=1, SE(3) parity, axis invariance & plane transform
    pga_screw = pga_3d_motor_rigid_kinematics_action(
        {
            "operation": "screw_motor",
            "axis_direction": [1.0, -2.0, 2.0],
            "angle": 1.1,
            "translation_d": 3.5,
            "point_on_axis": [0.5, 1.2, -0.8],
            "points": [[2.0, -1.0, 3.0], [-0.5, 4.0, 1.5], [1.0, 1.0, -2.0]],
            "plane": {"normal": [0.0, 1.0, -1.0], "distance": 2.5},
        }
    )
    inv10 = bool(
        pga_screw["ok"]
        and pga_screw["verification"]["all_invariants_verified"]
        and pga_screw["verification"]["se3_matrix_rel_err"] < ZERO_TOL
        and pga_screw["verification"]["screw_axis_invariance_err"] < ZERO_TOL
    )

    # INV-11: PGA Chasles screw composition M2 * M1 -> exact motor log & reconstruction
    pga_chasles = pga_3d_motor_rigid_kinematics_action(
        {
            "operation": "chasles_compose",
            "motor_1": {
                "axis_direction": [0.0, 0.0, 1.0],
                "angle": 0.9,
                "translation_d": 1.8,
                "point_on_axis": [2.0, -1.0, 0.0],
            },
            "motor_2": {
                "axis_direction": [1.0, 1.0, 0.0],
                "angle": -1.25,
                "translation_d": -2.4,
                "point_on_axis": [0.0, 3.0, 1.5],
            },
            "points": [[1.0, 2.0, 3.0], [-2.0, 0.5, -1.5], [4.0, -3.0, 2.0]],
        }
    )
    inv11 = bool(
        pga_chasles["ok"]
        and pga_chasles["composed"] is True
        and pga_chasles["chasles_screw"]["motion_type"] == "general_screw"
        and pga_chasles["verification"]["all_invariants_verified"]
        and pga_chasles["verification"]["chasles_reconstruction_err"] < ZERO_TOL * 10.0
    )

    # INV-12: PGA Pluecker line incidence (skew distance, intersecting lines, plane meet, point join)
    pga_pl = pga_3d_motor_rigid_kinematics_action(
        {
            "operation": "pluecker_incidence",
            "line_1": {"direction": [1.0, 0.0, 0.0], "point": [0.0, 0.0, 0.0]},
            "line_2": {"direction": [0.0, 1.0, 0.0], "point": [0.0, 0.0, 3.5]},
            "points": [[2.0, 0.0, 0.0], [2.0, 3.0, 4.0]],
            "plane": {"normal": [0.0, 0.0, 1.0], "distance": 0.0},
            "planes": [
                {"normal": [1.0, 0.0, 0.0], "distance": 2.0},
                {"normal": [0.0, 1.0, 0.0], "distance": -3.0},
            ],
        }
    )
    skew_err = abs(pga_pl["line_line_incidence"]["shortest_distance"] - 3.5)
    inv12 = bool(
        pga_pl["ok"]
        and pga_pl["line_line_incidence"]["relation"] == "skew"
        and skew_err < ZERO_TOL
        and pga_pl["point_line_incidences"][0]["on_line"] is True
        and abs(pga_pl["point_line_incidences"][1]["distance_pga"] - 5.0) < ZERO_TOL
        and pga_pl["verification"]["all_invariants_verified"]
    )

    # INV-13: Schema & unified dispatch contract (dict, JSON string, nested/flat, run_tool alias)
    schema = get_openai_tool_schema()
    d_dict = dispatch_clifford_conformal_ga_oracle(
        {
            "action": "clifford_multivector_product",
            "params": {"p": 3, "q": 0, "r": 0, "a": {"e1": 1.0}, "b": {"e2": 1.0}},
        }
    )
    d_str = run_tool(
        json.dumps(
            {
                "action": "spinor_rotor_3d_and_lorentz_boost",
                "mode": "euclidean_3d",
                "axis": [0.0, 0.0, 1.0],
                "angle": math.pi / 2.0,
                "vector": [1.0, 0.0, 0.0],
            }
        )
    )
    inv13 = bool(
        schema["type"] == "function"
        and schema["function"]["name"] == TOOL_NAME
        and tuple(schema["function"]["parameters"]["properties"]["action"]["enum"]) == VALID_ACTIONS
        and TOOL_NUMBER == 133
        and ENGINE_NUMBER == 87
        and SCHEMA_VERSION == "exocore.clifford_conformal_ga.v1"
        and d_dict["ok"] is True
        and abs(d_dict["geometric_product"]["blades"].get("e12", 0.0) - 1.0) < ZERO_TOL
        and d_str["ok"] is True
        and abs(d_str["rotated_vector"][1] - 1.0) < ZERO_TOL
    )

    # INV-14: Fuzzer-proof fail-closed dim caps (p+q+r > 5) & adversarial input rejection
    fuzz_probes = [
        dispatch_clifford_conformal_ga_oracle(),
        dispatch_clifford_conformal_ga_oracle(None),
        dispatch_clifford_conformal_ga_oracle(""),
        dispatch_clifford_conformal_ga_oracle("{bad json"),
        dispatch_clifford_conformal_ga_oracle({"action": "unknown_action"}),
        dispatch_clifford_conformal_ga_oracle({"action": "clifford_multivector_product", "params": {"p": 4, "q": 2, "r": 0, "a": {}, "b": {}}}),
        dispatch_clifford_conformal_ga_oracle({"action": "clifford_multivector_product", "params": {"p": -1, "q": 0, "r": 0, "a": {}, "b": {}}}),
        dispatch_clifford_conformal_ga_oracle({"action": "clifford_multivector_product", "params": {"p": True, "q": 0, "r": 0, "a": {}, "b": {}}}),
        dispatch_clifford_conformal_ga_oracle({"action": "spinor_rotor_3d_and_lorentz_boost", "params": {"mode": "lorentz_boost", "velocity_beta": [0.9, 0.9, 0.0]}}),
        dispatch_clifford_conformal_ga_oracle({"action": "dirac_sta_maxwell_electromagnetism", "params": {"e_field": [float("nan"), 0.0, 0.0]}}),
        dispatch_clifford_conformal_ga_oracle({"action": "conformal_ga_cl41_sphere_plane_intersection", "params": {"operation": "sphere_sphere_circle", "spheres": [{"center": [0, 0, 0], "radius": -1.0}, {"center": [1, 0, 0], "radius": 1.0}]}}),
        dispatch_clifford_conformal_ga_oracle({"action": "certify_clifford_conformal_ga_suite", "params": {"out_path": "../../etc/passwd"}}),
    ]
    inv14 = all(r.get("ok") is False for r in fuzz_probes)
    for r in fuzz_probes + [d_dict, d_str]:
        json.dumps(r, allow_nan=False)

    # INV-15: Determinism & SHA-256 tamper detection
    cga_tri_repeat = conformal_ga_cl41_sphere_plane_intersection_action(
        {
            "operation": "three_sphere_trilateration",
            "spheres": [
                {"center": [1.2, -0.7, 2.3], "radius": 4.5},
                {"center": [-1.8, 2.1, 0.4], "radius": 5.2},
                {"center": [2.5, 1.9, -1.1], "radius": 4.8},
            ],
        }
    )
    inv15 = bool(
        _canonical_sha256(cga_tri_oblique) == _canonical_sha256(cga_tri_repeat)
        and cga_tri_oblique["points"] == cga_tri_repeat["points"]
    )

    # INV-16: Owner-Sovereign zero weight mutation & bounded runtime (< 4000 ms)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    inv16 = bool(
        validate_owner_sovereign_contract(owner_sovereign_contract())
        and OWNER_SOVEREIGN_CONTRACT["base_weight_mutation"] == 0.0
        and elapsed_ms < 4000.0
    )

    checks: dict[str, bool] = {
        "inv01_cl_pqr_basis_signatures_and_32blade_associativity": inv01,
        "inv02_outer_contraction_grades_and_involutions": inv02,
        "inv03_cl30_euclidean_rotors_quaternion_and_so3_parity": inv03,
        "inv04_cl13_and_cl31_lorentz_boost_and_general_rotor": inv04,
        "inv05_cl41_cga_null_basis_and_point_distance_metric": inv05,
        "inv06_cl41_sphere_sphere_and_sphere_plane_circle_intersection": inv06,
        "inv07_cl41_three_sphere_trilateration_exact_two_points": inv07,
        "inv08_sta_maxwell_faraday_lorentz_invariants_under_boosts": inv08,
        "inv09_sta_maxwell_stress_energy_and_null_wave_doppler": inv09,
        "inv10_pga_cl301_screw_motor_and_se3_parity": inv10,
        "inv11_pga_chasles_screw_composition_and_motor_logarithm": inv11,
        "inv12_pga_pluecker_line_incidence_meet_join_and_skew_distance": inv12,
        "inv13_schema_and_unified_dispatch_contract": inv13,
        "inv14_fuzzer_proof_fail_closed_dim_caps_and_strict_json": inv14,
        "inv15_determinism_and_tamper_evident_sha256": inv15,
        "inv16_owner_sovereign_zero_weight_mutation_and_bounded_runtime": inv16,
    }
    passed = sum(1 for v in checks.values() if v)
    total = len(checks)
    all_passed = passed == total

    summary: dict[str, Any] = {
        "cl_pqr_max_associativity_rel_err": _clean_float(max_assoc_err),
        "cl_pqr_max_basis_signature_err": _clean_float(max_sig_err),
        "cl30_rotor_so3_err": _clean_float(vr3["so3_matrix_equivalence_err"]),
        "cl30_rotor_quaternion_err": _clean_float(vr3["quaternion_equivalence_err"]),
        "cl13_lorentz_metric_err": _clean_float(lor_13["verification"]["lorentz_metric_preservation_err"]),
        "cl31_lorentz_metric_err": _clean_float(lor_31["verification"]["lorentz_metric_preservation_err"]),
        "cl13_general_bivector_exp_taylor_err": _clean_float(lor_gen["verification"]["bivector_exp_taylor_err"]),
        "cl41_point_distance_rel_err": _clean_float(cga_pts["verification"]["max_distance_formula_rel_err"]),
        "cl41_sphere_plane_circle_radius_err": _clean_float(sp_r_err),
        "cl41_trilateration_canonical_err": _clean_float(tri_exact_err),
        "cl41_trilateration_oblique_radius_err": _clean_float(cga_tri_oblique["verification"]["max_trilateration_radius_err"]),
        "sta_maxwell_inv1_boost_rel_err": _clean_float(vm["inv1_boost_invariance_rel_err"]),
        "sta_maxwell_inv2_boost_rel_err": _clean_float(vm["inv2_f2_boost_invariance_rel_err"]),
        "sta_maxwell_doppler_err": _clean_float(doppler_err),
        "pga_screw_se3_rel_err": _clean_float(pga_screw["verification"]["se3_matrix_rel_err"]),
        "pga_chasles_reconstruct_err": _clean_float(pga_chasles["verification"]["chasles_reconstruction_err"]),
        "pga_pluecker_skew_dist_err": _clean_float(skew_err),
        "base_weight_mutation": 0.0,
        "elapsed_ms": elapsed_ms,
    }

    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "module": MODULE_NAME,
        "tool_name": TOOL_NAME,
        "module_version": MODULE_VERSION,
        "wave": WAVE_TAG,
        "tool_number": TOOL_NUMBER,
        "engine_number": ENGINE_NUMBER,
        "engine_id": ENGINE_ID,
        "seed": seed_i,
        "ok": all_passed,
        "verified": all_passed,
        "all_invariants_passed": all_passed,
        "invariants_passed": passed,
        "invariants_total": total,
        "checks": checks,
        "summary": summary,
        "base_weight_mutation": 0.0,
        "elapsed_ms": elapsed_ms,
    }

    receipt: dict[str, Any] = {
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "module": MODULE_NAME,
        "tool_name": TOOL_NAME,
        "module_version": MODULE_VERSION,
        "wave": WAVE_TAG,
        "tool_number": TOOL_NUMBER,
        "engine_number": ENGINE_NUMBER,
        "engine_id": ENGINE_ID,
        "owner_sovereign": owner_sovereign_contract(),
        "payload": payload,
        "payload_sha256": _canonical_sha256(payload),
    }
    receipt["receipt_sha256"] = _canonical_sha256(receipt)
    clean_receipt = _sanitize_for_strict_json(receipt)

    if out_path is not None:
        safe_p = _validate_safe_out_path(str(out_path))
        if safe_p is None:
            raise CliffordOracleError("Invalid out_path.")
        safe_p.parent.mkdir(parents=True, exist_ok=True)
        safe_p.write_text(_strict_dumps(clean_receipt, indent=2) + "\n", encoding="utf-8")

    return clean_receipt


certify_oracle = certify_clifford_conformal_ga_oracle
run_certification = certify_clifford_conformal_ga_oracle


# ---------------------------------------------------------------------------
# 8. CLI Entrypoint (`--certify`, `--out`, `--verify-receipt`, `--schema`, `--action`, `--demo`)
# ---------------------------------------------------------------------------


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=TOOL_NAME,
        description=(
            "Wave-48E — Tool #133 / Super-Engine #87: Clifford Geometric Algebra Cl(p,q,r), "
            "Spinor Rotors, 5D Conformal Geometric Algebra Cl(4,1), STA Maxwell & PGA Motors Oracle."
        ),
    )
    parser.add_argument(
        "command",
        nargs="?",
        choices=("certify", "verify-receipt", "schema", "demo", "run"),
        default=None,
        help="Optional positional subcommand.",
    )
    parser.add_argument(
        "--certify",
        action="store_true",
        help="Run full 16-invariant certification and seal audits/clifford_conformal_ga_cert.json.",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help=f"Output path for certification receipt JSON (default: {DEFAULT_CERT_REL_PATH}).",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Deterministic seed.")
    parser.add_argument("--schema", action="store_true", help="Print OpenAI TOOL_SCHEMA JSON.")
    parser.add_argument("--demo", action="store_true", help="Run concise live verification demo without disk write.")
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
        target = (
            args.verify_receipt
            if args.verify_receipt is not None
            else (args.out or str(LAB_ROOT / DEFAULT_CERT_REL_PATH))
        )
        p = Path(target)
        if not p.is_absolute():
            p = LAB_ROOT / p
        verdict = verify_certification_receipt(p)
        print(_strict_dumps(verdict, indent=2))
        return 0 if verdict.get("valid") else 1

    if args.action or args.command == "run":
        if not args.action:
            print(_strict_dumps(_error_response("Missing --action for run command."), indent=2))
            return 1
        res = dispatch_clifford_conformal_ga_oracle({"action": args.action, "params": args.params})
        print(_strict_dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.demo or args.command == "demo":
        cert = certify_clifford_conformal_ga_oracle(out_path=None, seed=args.seed)
        print(_strict_dumps(cert["payload"]["summary"], indent=2))
        return 0 if cert["payload"]["all_invariants_passed"] else 1

    if args.certify or args.command == "certify" or args.out is not None:
        raw_out = args.out if args.out is not None else str(LAB_ROOT / DEFAULT_CERT_REL_PATH)
        out_p = _validate_safe_out_path(raw_out)
        if out_p is None:
            print(_strict_dumps(_error_response("Invalid --out path."), indent=2))
            return 1
        cert = certify_clifford_conformal_ga_oracle(out_path=out_p, seed=args.seed)
        verdict = verify_certification_receipt(out_p)
        summary = {
            "schema_version": cert["schema_version"],
            "module": cert["module"],
            "tool_name": cert["tool_name"],
            "version": cert["module_version"],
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
            "file_sha256": verdict.get("file_sha256"),
            "file_bytes": verdict.get("file_bytes"),
            "summary": cert["payload"]["summary"],
        }
        print(_strict_dumps(summary, indent=2))
        return 0 if (cert["payload"]["all_invariants_passed"] and verdict["valid"]) else 1

    parser.print_help()
    return 0


__all__ = [
    "TOOL_NAME",
    "MODULE_NAME",
    "ORACLE_NAME",
    "MODULE_VERSION",
    "ORACLE_VERSION",
    "WAVE_TAG",
    "TOOL_NUMBER",
    "ENGINE_NUMBER",
    "SUPER_ENGINE_NUMBER",
    "ENGINE_ID",
    "SCHEMA_VERSION",
    "RECEIPT_SCHEMA_VERSION",
    "DEFAULT_SEED",
    "DEFAULT_CERT_REL_PATH",
    "VALID_ACTIONS",
    "SUPPORTED_ACTIONS",
    "OWNER_SOVEREIGN_CONTRACT",
    "_PARAMS_UNSET",
    "CliffordOracleError",
    "owner_sovereign_contract",
    "validate_owner_sovereign_contract",
    "CliffordAlgebra",
    "get_algebra",
    "ConformalGA41",
    "get_cga41",
    "PGA301",
    "get_pga301",
    "build_cl30_rotor_from_axis_angle",
    "cl30_rotor_to_quaternion",
    "exp_bivector_4d_lorentz",
    "build_lorentz_boost_rotor",
    "build_lorentz_spatial_rotor",
    "clifford_multivector_product_action",
    "spinor_rotor_3d_and_lorentz_boost_action",
    "conformal_ga_cl41_sphere_plane_intersection_action",
    "dirac_sta_maxwell_electromagnetism_action",
    "pga_3d_motor_rigid_kinematics_action",
    "CLIFFORD_CONFORMAL_GA_SCHEMA",
    "OPENAI_TOOL_SCHEMA",
    "TOOL_SCHEMA",
    "get_openai_tool_schema",
    "dispatch_clifford_conformal_ga_oracle",
    "run_clifford_conformal_ga_oracle",
    "run_tool",
    "execute_tool",
    "dispatch",
    "verify_certification_receipt",
    "verify_receipt",
    "certify_clifford_conformal_ga_oracle",
    "certify_oracle",
    "run_certification",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
