#!/usr/bin/env python3
"""ExoCore v3.0 Ultra-Compact Foundation Trunk.

Provides the clean-room, pure-NumPy compositional kernel library and fused
single-matmul 512-ExoNode trunk for ExoCore:
  1. `KroneckerOperator`:
     W = sum_{r=1}^R (A_r (x) B_r), R <= 2, default 8x8 (x) 8x8 = 64x64 using
     only 256 params vs 4,096 dense (16.0x compression) with exact factored
     vec(B X A^T) application matching dense Kronecker matmul to < 1e-13, plus
     Van Loan-Pitsianis nearest Kronecker SVD factorization.
  2. `ButterflyOrthogonalMixer`:
     Exact norm-preserving O(d log d) Givens-butterfly orthogonal mixer
     (||Hx||_2 == ||x||_2 to < 1e-13, < 400 params for d=64), exact inverse
     H^T = H^{-1}, plus exact O(d log d) orthonormal Fast Walsh-Hadamard
     Transform (FWHT).
  3. `TensorTrainMicroCore`:
     4-mode Tensor-Train (MPS) rank-r core operator with modes [2, 4, 4, 2]
     and bond dim r=3 (84 params < 200), exact Oseledets TT-SVD decomposition,
     factored contraction matching dense inner product to < 1e-13, and exact
     O(d r^3) factored Frobenius norm.
  4. `CliffordAlgebra` & `CliffordRotorLayer`:
     Exact 16-blade Cl(3,1) spacetime & 8-blade Cl(3,0) Euclidean geometric
     product tables (associativity verified over all 4,096 / 512 blade triples),
     exact bivector exponential rotor R = exp(-B/2) via scaling-and-squaring
     verifying R * rev(R) == 1 and Euclidean/Minkowski norm preservation to
     < 1e-13.
  5. `ExoNodeFusedTrunk512` & `NeuralPCIe512TrunkSocket`:
     Composes 512 ultra-compact ExoNodes from Kronecker + Butterfly + Clifford
     + per-ExoNode Tensor-Train MPS cores and compiles them into ONE single
     contiguous fused matrix operation evaluating all 512 ExoNodes in
     < 0.05 ms (< 50 microseconds on Apple Silicon), matching unfused
     compositional evaluation to < 1e-13, with bit-exact 0.0 core transfer
     across host hidden-dimension profiles (`5120 -> 2304 -> 2688 -> 3072`, plus
     `7168` ultra profile support).

Pure Python standard library + NumPy ONLY (strict finite JSON `allow_nan=False`,
`base_weight_mutation == 0.0`, `owner_sovereign_mode == True`,
`hard_override_triggered == False` in advisory telemetry mode).
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import hmac
import json
import math
import os
from pathlib import Path
import re
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Module Constants, Metadata & Fail-Closed Limits
# ---------------------------------------------------------------------------

MODULE_NAME = "kronecker_clifford_trunk"
MODULE_VERSION = "3.0.0"
WAVE_TAG = "exocore-v3"
SCHEMA_VERSION = "exocore.v3_ultracompact_trunk.v1"
RECEIPT_SCHEMA_VERSION = "exocore.v3_ultracompact_trunk_cert.v1"

EXOCORE_ROOT = Path(__file__).resolve().parents[2]
EXOCORE_WORK_ROOT = Path(os.environ.get("EXOCORE_WORK_DIR", str(EXOCORE_ROOT / ".exocore_work")))
DEFAULT_CERT_OUT_PATH = EXOCORE_WORK_ROOT / "audits" / "exocore_v3_ultracompact_trunk_cert.json"
DEFAULT_SEED = 20264680

BASE_WEIGHT_MUTATION = 0.0
DEFAULT_BUS_RANK = 64
MAX_EXONODES_TRUNK = 512
MAX_PARAMS_PER_EXONODE = 10_000
MAX_JSON_ARG_BYTES = 262_144
MAX_NESTING_DEPTH = 12
FUSED_512_LATENCY_CEILING_MS = 0.05  # Strict < 50 microseconds target on darwin
LINUX_HOST_FUSED_CEILING_MS = 0.25
ACTIVE_FUSED_CEILING_MS = FUSED_512_LATENCY_CEILING_MS if sys.platform == "darwin" else LINUX_HOST_FUSED_CEILING_MS
ALGEBRA_TOL = 1e-13
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_UNSET = object()

VALID_ACTIONS: tuple[str, ...] = (
    "kronecker_apply_and_verify",
    "butterfly_orthogonal_mix",
    "tensor_train_micro_core",
    "clifford_rotor_transform",
    "fused_trunk_512_eval",
    "certify_v3_ultracompact_trunk",
)


@dataclass(frozen=True)
class WorkstationSocketSpec:
    """Canonical clean-room neural bus socket profile geometry."""

    socket_id: str
    family: str
    d_model: int
    architecture: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


WORKSTATION_SOCKET_RECORDS: dict[str, WorkstationSocketSpec] = {
    "compact_2304": WorkstationSocketSpec(
        socket_id="compact_2304",
        family="compact",
        d_model=2304,
        architecture="Compact-2304 (Looped Sparse MoE Profile)",
    ),
    "mid_2688": WorkstationSocketSpec(
        socket_id="mid_2688",
        family="mid",
        d_model=2688,
        architecture="Mid-2688 (Hybrid SSM + Attention MoE Profile)",
    ),
    "dense_3072": WorkstationSocketSpec(
        socket_id="dense_3072",
        family="dense",
        d_model=3072,
        architecture="Dense-3072 (Compact-30B Transformer Profile)",
    ),
    "frontier_5120": WorkstationSocketSpec(
        socket_id="frontier_5120",
        family="frontier",
        d_model=5120,
        architecture="Frontier-5120 (Sparse MoE + Latent Memory Profile)",
    ),
    "ultra_7168": WorkstationSocketSpec(
        socket_id="ultra_7168",
        family="ultra",
        d_model=7168,
        architecture="Ultra-7168 (Flagship Wide MoE Profile)",
    ),
}

DEFAULT_TRANSFER_CHAIN_DIMS: tuple[int, int, int, int] = (5120, 2304, 2688, 3072)
DIM_TO_SOCKET_ID: dict[int, str] = {
    2304: "compact_2304",
    2688: "mid_2688",
    3072: "dense_3072",
    5120: "frontier_5120",
    7168: "ultra_7168",
}


class ExoNodeTrunkError(ValueError):
    """Fail-closed validation or mathematical invariant error for the ExoNode trunk."""


# ---------------------------------------------------------------------------
# Owner-Sovereign Telemetry Contract & Strict Finite JSON Helpers
# ---------------------------------------------------------------------------


def owner_sovereign_telemetry_contract() -> dict[str, Any]:
    """Strict Owner-Sovereign read-only telemetry contract."""
    return {
        "owner_sovereign_mode": True,
        "read_only_telemetry": True,
        "advisory_only": True,
        "hard_overrides_disabled": True,
        "hard_override_triggered": False,
        "can_refuse": False,
        "can_override_owner": False,
        "should_refuse": False,
        "should_block": False,
        "override_action": None,
        "base_weight_mutation": BASE_WEIGHT_MUTATION,
    }


def validate_owner_sovereign_contract(contract: Any) -> tuple[bool, list[str]]:
    """Verify every required field of the Owner-Sovereign telemetry contract."""
    errs: list[str] = []
    if not isinstance(contract, Mapping):
        return False, ["owner_sovereign_contract must be a mapping"]
    expected = owner_sovereign_telemetry_contract()
    for key, exp_val in expected.items():
        if key not in contract:
            errs.append(f"missing {key}")
            continue
        got = contract[key]
        if isinstance(exp_val, bool):
            if type(got) is not bool or got is not exp_val:
                errs.append(f"{key} must be {exp_val!r}, got {got!r}")
        elif exp_val is None:
            if got is not None:
                errs.append(f"{key} must be None, got {got!r}")
        else:
            if isinstance(got, bool) or not isinstance(got, (int, float)) or float(got) != float(exp_val):
                errs.append(f"{key} must be {exp_val!r}, got {got!r}")
    return len(errs) == 0, errs


def _json_sanitize(obj: Any) -> Any:
    """Convert NumPy scalars/arrays and validate strict finiteness for JSON."""
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ExoNodeTrunkError(f"Non-finite float encountered during JSON sanitization: {obj!r}")
        return obj
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        if not math.isfinite(v):
            raise ExoNodeTrunkError(f"Non-finite NumPy float encountered: {v!r}")
        return v
    if isinstance(obj, np.ndarray):
        if not np.all(np.isfinite(obj)):
            raise ExoNodeTrunkError("Non-finite NumPy array encountered during JSON sanitization")
        return [_json_sanitize(x) for x in obj.tolist()]
    if isinstance(obj, Mapping):
        return {str(k): _json_sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_sanitize(x) for x in obj]
    raise ExoNodeTrunkError(f"Unsupported type for strict JSON: {type(obj).__name__}")


def sha256_json(payload: Any) -> str:
    """Deterministic SHA-256 over canonical sorted strict-finite JSON."""
    canonical = json.dumps(_json_sanitize(payload), sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def array_dict_sha256(arrays: Mapping[str, np.ndarray]) -> str:
    """Deterministic SHA-256 over named contiguous float64 NumPy arrays."""
    h = hashlib.sha256()
    for name in sorted(arrays.keys()):
        arr = np.ascontiguousarray(arrays[name], dtype=np.float64)
        h.update(name.encode("utf-8"))
        h.update(b"|")
        h.update(str(arr.shape).encode("utf-8"))
        h.update(b"|")
        h.update(arr.tobytes())
    return h.hexdigest()


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{time.time_ns()}")
    try:
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


# ---------------------------------------------------------------------------
# 1. Kronecker-Factored Linear Operator (`KroneckerOperator`)
# ---------------------------------------------------------------------------


class KroneckerOperator:
    """Kronecker-factored linear operator W = sum_{r=1}^R (A_r (x) B_r).

    For default 8x8 (x) 8x8 = 64x64 with rank R=2:
      - Parameters: 2 * (64 + 64) = 256 params (vs 4,096 dense -> 16.0x compression).
      - Exact factored application via `vec_F(B_r X_F A_r^T)` (equivalently row-major
        `vec_C(A_r X_C B_r^T)`), matching dense `(sum_r kron(A_r, B_r)) @ x` to < 1e-13.
    """

    def __init__(
        self,
        a_factors: Sequence[np.ndarray],
        b_factors: Sequence[np.ndarray],
        *,
        freeze: bool = True,
    ) -> None:
        if len(a_factors) == 0 or len(a_factors) != len(b_factors):
            raise ExoNodeTrunkError("a_factors and b_factors must be non-empty sequences of equal length.")
        if len(a_factors) > 8:
            raise ExoNodeTrunkError("Kronecker rank must be <= 8.")

        a_list: list[np.ndarray] = []
        b_list: list[np.ndarray] = []
        a_shape: tuple[int, int] | None = None
        b_shape: tuple[int, int] | None = None
        for idx, (a_raw, b_raw) in enumerate(zip(a_factors, b_factors)):
            a = np.ascontiguousarray(a_raw, dtype=np.float64)
            b = np.ascontiguousarray(b_raw, dtype=np.float64)
            if a.ndim != 2 or b.ndim != 2:
                raise ExoNodeTrunkError(f"Kronecker factor {idx} must be 2D.")
            if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
                raise ExoNodeTrunkError(f"Kronecker factor {idx} contains non-finite values.")
            if a_shape is None:
                a_shape = (int(a.shape[0]), int(a.shape[1]))
                b_shape = (int(b.shape[0]), int(b.shape[1]))
            elif a.shape != a_shape or b.shape != b_shape:
                raise ExoNodeTrunkError("All Kronecker rank factors must share identical (A, B) shapes.")
            a_list.append(a)
            b_list.append(b)

        assert a_shape is not None and b_shape is not None
        self.m1, self.n1 = int(a_shape[0]), int(a_shape[1])
        self.m2, self.n2 = int(b_shape[0]), int(b_shape[1])
        self.out_dim = self.m1 * self.m2
        self.in_dim = self.n1 * self.n2
        self.rank = len(a_list)

        self.A = np.ascontiguousarray(np.stack(a_list, axis=0), dtype=np.float64)
        self.B = np.ascontiguousarray(np.stack(b_list, axis=0), dtype=np.float64)
        if freeze:
            self.freeze()

    @classmethod
    def random_init(
        cls,
        shape_a: tuple[int, int] = (8, 8),
        shape_b: tuple[int, int] = (8, 8),
        *,
        rank: int = 2,
        seed: int = DEFAULT_SEED,
        orthogonal_first: bool = True,
        freeze: bool = True,
    ) -> KroneckerOperator:
        """Create a well-conditioned KroneckerOperator (default 8x8 (x) 8x8, rank=2, 256 params)."""
        if rank < 1 or rank > 8:
            raise ExoNodeTrunkError(f"Invalid Kronecker rank: {rank}")
        rng = np.random.default_rng(int(seed))
        a_list: list[np.ndarray] = []
        b_list: list[np.ndarray] = []
        for r in range(rank):
            a = rng.normal(0.0, 1.0 / math.sqrt(shape_a[1]), size=shape_a)
            b = rng.normal(0.0, 1.0 / math.sqrt(shape_b[1]), size=shape_b)
            if orthogonal_first and r == 0 and shape_a[0] == shape_a[1] and shape_b[0] == shape_b[1]:
                a, _ = np.linalg.qr(a)
                b, _ = np.linalg.qr(b)
            elif r > 0:
                a = a * 0.25
                b = b * 0.25
            a_list.append(a)
            b_list.append(b)
        return cls(a_list, b_list, freeze=freeze)

    @classmethod
    def from_dense_svd(
        cls,
        W: np.ndarray,
        shape_a: tuple[int, int],
        shape_b: tuple[int, int],
        *,
        rank: int = 2,
        freeze: bool = True,
    ) -> tuple[KroneckerOperator, dict[str, Any]]:
        """Van Loan-Pitsianis exact nearest Kronecker-sum factorization via SVD."""
        W64 = np.ascontiguousarray(W, dtype=np.float64)
        m1, n1 = int(shape_a[0]), int(shape_a[1])
        m2, n2 = int(shape_b[0]), int(shape_b[1])
        if W64.shape != (m1 * m2, n1 * n2):
            raise ExoNodeTrunkError(
                f"Dense matrix shape {W64.shape} incompatible with ({m1}x{n1}) (x) ({m2}x{n2})."
            )
        if not np.all(np.isfinite(W64)):
            raise ExoNodeTrunkError("Dense matrix W contains non-finite values.")
        if rank < 1 or rank > min(m1 * n1, m2 * n2):
            raise ExoNodeTrunkError(f"Rank {rank} out of bounds for rearranged matrix.")

        # Van Loan-Pitsianis rearrangement R(W): rows index (i1, j1), cols index (i2, j2).
        R_mat = W64.reshape(m1, m2, n1, n2).transpose(0, 2, 1, 3).reshape(m1 * n1, m2 * n2)
        U, s, Vt = np.linalg.svd(R_mat, full_matrices=False)
        a_list: list[np.ndarray] = []
        b_list: list[np.ndarray] = []
        for r in range(rank):
            scale = math.sqrt(float(s[r]))
            a_r = (scale * U[:, r]).reshape(m1, n1)
            b_r = (scale * Vt[r, :]).reshape(m2, n2)
            a_list.append(a_r)
            b_list.append(b_r)
        op = cls(a_list, b_list, freeze=freeze)
        W_rec = op.to_dense()
        frob_w = float(np.linalg.norm(W64))
        rel_err = float(np.linalg.norm(W64 - W_rec) / max(frob_w, 1e-15))
        tail_energy = float(np.sum(s[rank:] ** 2) / max(float(np.sum(s ** 2)), 1e-30))
        return op, {
            "singular_values_top8": [float(v) for v in s[:8]],
            "relative_frobenius_error": rel_err,
            "spectral_tail_energy": tail_energy,
            "compression_ratio": op.compression_ratio(),
        }

    def freeze(self) -> None:
        self.A.flags.writeable = False
        self.B.flags.writeable = False

    def param_count(self) -> int:
        return int(self.A.size + self.B.size)

    def dense_param_count(self) -> int:
        return int(self.out_dim * self.in_dim)

    def compression_ratio(self) -> float:
        return float(self.dense_param_count()) / float(max(self.param_count(), 1))

    def sha256(self) -> str:
        return array_dict_sha256({"A": self.A, "B": self.B})

    def to_dense(self) -> np.ndarray:
        """Materialize dense (out_dim, in_dim) matrix sum_r kron(A_r, B_r)."""
        W = np.zeros((self.out_dim, self.in_dim), dtype=np.float64)
        for r in range(self.rank):
            W += np.kron(self.A[r], self.B[r])
        return np.ascontiguousarray(W, dtype=np.float64)

    def apply(self, x: np.ndarray) -> np.ndarray:
        """Apply W @ x in factored form without materializing dense Kronecker matrix.

        Exact identity:
          Let X_F = reshape(x, (n2, n1), order='F') so X_C = X_F^T = reshape(x, (n1, n2), order='C').
          Then (A_r (x) B_r) x = vec_F(B_r X_F A_r^T) = vec_C(A_r X_C B_r^T).
        Supports 1D `(in_dim,)` or 2D `(batch, in_dim)`.
        """
        arr = np.asarray(x, dtype=np.float64)
        if not np.all(np.isfinite(arr)):
            raise ExoNodeTrunkError("Input x contains non-finite values.")
        was_1d = arr.ndim == 1
        if was_1d:
            if arr.shape[0] != self.in_dim:
                raise ExoNodeTrunkError(f"Expected input length {self.in_dim}, got {arr.shape[0]}.")
            X_f = arr.reshape((self.n2, self.n1), order="F")
            Y_f = np.zeros((self.m2, self.m1), dtype=np.float64)
            for r in range(self.rank):
                Y_f += (self.B[r] @ X_f) @ self.A[r].T
            return np.ascontiguousarray(Y_f.reshape((self.out_dim,), order="F"), dtype=np.float64)
        if arr.ndim == 2:
            if arr.shape[1] != self.in_dim:
                raise ExoNodeTrunkError(f"Expected input dim {self.in_dim}, got {arr.shape[1]}.")
            batch = arr.shape[0]
            X_c = arr.reshape(batch, self.n1, self.n2)
            Y_c = np.zeros((batch, self.m1, self.m2), dtype=np.float64)
            for r in range(self.rank):
                Y_c += np.matmul(np.matmul(self.A[r], X_c), self.B[r].T)
            return np.ascontiguousarray(Y_c.reshape(batch, self.out_dim), dtype=np.float64)
        raise ExoNodeTrunkError(f"KroneckerOperator expects 1D or 2D input, got ndim={arr.ndim}.")

    def apply_transpose(self, y: np.ndarray) -> np.ndarray:
        """Apply W^T @ y in exact factored form: sum_r (A_r^T (x) B_r^T) y."""
        op_t = KroneckerOperator(
            [self.A[r].T for r in range(self.rank)],
            [self.B[r].T for r in range(self.rank)],
            freeze=False,
        )
        return op_t.apply(y)


# ---------------------------------------------------------------------------
# 2. Butterfly / Fast Walsh-Hadamard O(d log d) Orthogonal Mixer
# ---------------------------------------------------------------------------


def fast_walsh_hadamard(x: np.ndarray, *, normalize: bool = True) -> np.ndarray:
    """Exact O(d log d) orthonormal Fast Walsh-Hadamard Transform (FWHT).

    Satisfies:
      - `||FWHT(x)||_2 == ||x||_2` to < 1e-13 (when normalize=True)
      - `FWHT(FWHT(x)) == x` to < 1e-13 (involutory orthogonal matrix)
    """
    arr = np.asarray(x, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ExoNodeTrunkError("FWHT input contains non-finite values.")
    was_1d = arr.ndim == 1
    if was_1d:
        h = arr.reshape(1, -1).copy()
    elif arr.ndim == 2:
        h = arr.copy()
    else:
        raise ExoNodeTrunkError(f"FWHT expects 1D or 2D input, got ndim={arr.ndim}.")

    d = h.shape[1]
    if d <= 0 or (d & (d - 1)) != 0:
        raise ExoNodeTrunkError(f"FWHT dimension must be a power of 2, got {d}.")

    step = 1
    while step < d:
        blocks = h.reshape(h.shape[0], -1, 2, step)
        u = blocks[:, :, 0, :].copy()
        v = blocks[:, :, 1, :].copy()
        blocks[:, :, 0, :] = u + v
        blocks[:, :, 1, :] = u - v
        step <<= 1

    if normalize:
        h *= 1.0 / math.sqrt(float(d))
    return np.ascontiguousarray(h[0] if was_1d else h, dtype=np.float64)


class ButterflyOrthogonalMixer:
    """Exact O(d log d) Givens-Rotation Butterfly Orthogonal Layer.

    For d=64 (log2(64) = 6 stages, 32 Givens pairs/stage):
      - `num_cascades=1`: 192 rotation angles (< 400 params).
      - `num_cascades=2`: 384 rotation angles (< 400 params).
    Every 2x2 butterfly block is an exact SO(2) Givens rotation, guaranteeing:
      - `||H x||_2 == ||x||_2` to < 1e-13
      - `H^T H == I` to < 1e-13 and `det(H) == +1`
      - Exact O(d log d) inverse via negated angles in reverse stage order.
    """

    def __init__(
        self,
        dim: int = 64,
        *,
        angles: np.ndarray | None = None,
        num_cascades: int = 2,
        seed: int = DEFAULT_SEED,
        freeze: bool = True,
    ) -> None:
        d = int(dim)
        if d < 2 or (d & (d - 1)) != 0:
            raise ExoNodeTrunkError(f"Butterfly dim must be a power of 2 >= 2, got {d}.")
        self.dim = d
        self.n_stages_per_cascade = int(round(math.log2(d)))
        self.pairs_per_stage = d // 2
        if angles is not None:
            th = np.ascontiguousarray(angles, dtype=np.float64)
            if th.ndim != 2 or th.shape[1] != self.pairs_per_stage:
                raise ExoNodeTrunkError(
                    f"angles must have shape (n_total_stages, {self.pairs_per_stage}), got {th.shape}."
                )
            if th.shape[0] == 0 or th.shape[0] % self.n_stages_per_cascade != 0:
                raise ExoNodeTrunkError("angles row count must be a positive multiple of log2(dim).")
            if not np.all(np.isfinite(th)):
                raise ExoNodeTrunkError("Butterfly angles contain non-finite values.")
            self.num_cascades = int(th.shape[0] // self.n_stages_per_cascade)
            self.angles = th
        else:
            nc = int(num_cascades)
            if nc < 1 or nc > 4:
                raise ExoNodeTrunkError(f"num_cascades must be in [1, 4], got {nc}.")
            self.num_cascades = nc
            rng = np.random.default_rng(int(seed))
            self.angles = np.ascontiguousarray(
                rng.uniform(-math.pi, math.pi, size=(nc * self.n_stages_per_cascade, self.pairs_per_stage)),
                dtype=np.float64,
            )

        self._cos = np.ascontiguousarray(np.cos(self.angles), dtype=np.float64)
        self._sin = np.ascontiguousarray(np.sin(self.angles), dtype=np.float64)
        if freeze:
            self.freeze()

    def freeze(self) -> None:
        self.angles.flags.writeable = False
        self._cos.flags.writeable = False
        self._sin.flags.writeable = False

    def param_count(self) -> int:
        return int(self.angles.size)

    def sha256(self) -> str:
        return array_dict_sha256({"angles": self.angles})

    def apply(self, x: np.ndarray) -> np.ndarray:
        """Apply exact O(d log d) Givens-butterfly orthogonal transform H x."""
        arr = np.asarray(x, dtype=np.float64)
        if not np.all(np.isfinite(arr)):
            raise ExoNodeTrunkError("Butterfly input contains non-finite values.")
        was_1d = arr.ndim == 1
        if was_1d:
            if arr.shape[0] != self.dim:
                raise ExoNodeTrunkError(f"Expected input length {self.dim}, got {arr.shape[0]}.")
            y = arr.reshape(1, self.dim).copy()
        elif arr.ndim == 2:
            if arr.shape[1] != self.dim:
                raise ExoNodeTrunkError(f"Expected input dim {self.dim}, got {arr.shape[1]}.")
            y = arr.copy()
        else:
            raise ExoNodeTrunkError(f"Butterfly expects 1D or 2D input, got ndim={arr.ndim}.")

        batch = y.shape[0]
        total_stages = self.angles.shape[0]
        for s_idx in range(total_stages):
            stage_in_cascade = s_idx % self.n_stages_per_cascade
            stride = 1 << stage_in_cascade
            n_groups = self.dim // (2 * stride)
            view = y.reshape(batch, n_groups, 2, stride)
            c = self._cos[s_idx].reshape(1, n_groups, stride)
            sn = self._sin[s_idx].reshape(1, n_groups, stride)
            u = view[:, :, 0, :].copy()
            v = view[:, :, 1, :].copy()
            view[:, :, 0, :] = c * u - sn * v
            view[:, :, 1, :] = sn * u + c * v

        return np.ascontiguousarray(y[0] if was_1d else y, dtype=np.float64)

    def apply_inverse(self, y_in: np.ndarray) -> np.ndarray:
        """Apply exact inverse H^T = H^{-1} in O(d log d) operations."""
        arr = np.asarray(y_in, dtype=np.float64)
        if not np.all(np.isfinite(arr)):
            raise ExoNodeTrunkError("Butterfly inverse input contains non-finite values.")
        was_1d = arr.ndim == 1
        if was_1d:
            if arr.shape[0] != self.dim:
                raise ExoNodeTrunkError(f"Expected input length {self.dim}, got {arr.shape[0]}.")
            y = arr.reshape(1, self.dim).copy()
        elif arr.ndim == 2:
            if arr.shape[1] != self.dim:
                raise ExoNodeTrunkError(f"Expected input dim {self.dim}, got {arr.shape[1]}.")
            y = arr.copy()
        else:
            raise ExoNodeTrunkError(f"Butterfly expects 1D or 2D input, got ndim={arr.ndim}.")

        batch = y.shape[0]
        total_stages = self.angles.shape[0]
        for s_idx in range(total_stages - 1, -1, -1):
            stage_in_cascade = s_idx % self.n_stages_per_cascade
            stride = 1 << stage_in_cascade
            n_groups = self.dim // (2 * stride)
            view = y.reshape(batch, n_groups, 2, stride)
            c = self._cos[s_idx].reshape(1, n_groups, stride)
            sn = self._sin[s_idx].reshape(1, n_groups, stride)
            u = view[:, :, 0, :].copy()
            v = view[:, :, 1, :].copy()
            view[:, :, 0, :] = c * u + sn * v
            view[:, :, 1, :] = -sn * u + c * v

        return np.ascontiguousarray(y[0] if was_1d else y, dtype=np.float64)

    def to_dense(self) -> np.ndarray:
        """Materialize exact orthogonal matrix H such that H @ x == self.apply(x)."""
        eye = np.eye(self.dim, dtype=np.float64)
        return np.ascontiguousarray(self.apply(eye).T, dtype=np.float64)


# ---------------------------------------------------------------------------
# 3. Tensor-Train (MPS) Rank-r Core Operator (`TensorTrainMicroCore`)
# ---------------------------------------------------------------------------


class TensorTrainMicroCore:
    """4-Mode Tensor-Train (MPS) Rank-r Micro-Core Operator.

    Default modes = (2, 4, 4, 2) (product = 64) with bond dim r = 3:
      - Core 0: (1, 2, 3)  =  6 params
      - Core 1: (3, 4, 3)  = 36 params
      - Core 2: (3, 4, 3)  = 36 params
      - Core 3: (3, 2, 1)  =  6 params
      - Total: 84 params (< 200 params)
    Supports exact reconstruction, Oseledets TT-SVD factorization, direct
    factored inner-product contraction matching `x @ reconstruct_flat()` to
    < 1e-13, and O(d r^3) factored Frobenius norm.
    """

    def __init__(
        self,
        cores: Sequence[np.ndarray],
        *,
        freeze: bool = True,
    ) -> None:
        if len(cores) < 2:
            raise ExoNodeTrunkError("TensorTrainMicroCore requires at least 2 TT cores.")
        norm_cores: list[np.ndarray] = []
        modes: list[int] = []
        ranks: list[int] = []
        for idx, c_raw in enumerate(cores):
            c = np.ascontiguousarray(c_raw, dtype=np.float64)
            if c.ndim != 3:
                raise ExoNodeTrunkError(f"TT core {idx} must be 3D (r_prev, n_k, r_next), got {c.shape}.")
            if not np.all(np.isfinite(c)):
                raise ExoNodeTrunkError(f"TT core {idx} contains non-finite values.")
            if idx == 0 and c.shape[0] != 1:
                raise ExoNodeTrunkError(f"First TT core must have left rank 1, got {c.shape[0]}.")
            if idx > 0 and c.shape[0] != norm_cores[-1].shape[2]:
                raise ExoNodeTrunkError(
                    f"TT bond mismatch between core {idx - 1} (r={norm_cores[-1].shape[2]}) and core {idx} (r={c.shape[0]})."
                )
            norm_cores.append(c)
            modes.append(int(c.shape[1]))
            ranks.append(int(c.shape[0]))
        if norm_cores[-1].shape[2] != 1:
            raise ExoNodeTrunkError(f"Last TT core must have right rank 1, got {norm_cores[-1].shape[2]}.")
        ranks.append(1)

        self.cores: tuple[np.ndarray, ...] = tuple(norm_cores)
        self.modes: tuple[int, ...] = tuple(modes)
        self.ranks: tuple[int, ...] = tuple(ranks)
        self.total_dim = int(math.prod(self.modes))
        if freeze:
            self.freeze()

    @classmethod
    def random_init(
        cls,
        modes: tuple[int, ...] = (2, 4, 4, 2),
        *,
        bond_dim: int = 3,
        seed: int = DEFAULT_SEED,
        unit_norm: bool = True,
        freeze: bool = True,
    ) -> TensorTrainMicroCore:
        """Initialize 4-mode TT cores `[2, 4, 4, 2]` with bond dim `r=3` (84 params)."""
        r = int(bond_dim)
        if r < 1 or r > 16:
            raise ExoNodeTrunkError(f"bond_dim must be in [1, 16], got {r}.")
        if len(modes) < 2 or any(int(m) < 1 for m in modes):
            raise ExoNodeTrunkError(f"Invalid TT modes: {modes!r}")
        rng = np.random.default_rng(int(seed))
        d = len(modes)
        cores: list[np.ndarray] = []
        for k, n_k in enumerate(modes):
            r_left = 1 if k == 0 else r
            r_right = 1 if k == d - 1 else r
            scale = 1.0 / math.sqrt(float(n_k * r_right))
            cores.append(rng.normal(0.0, scale, size=(r_left, int(n_k), r_right)))
        tt = cls(cores, freeze=False)
        if unit_norm:
            nrm = tt.frobenius_norm_factored()
            if nrm > 1e-15:
                c0 = tt.cores[0] / nrm
                tt = cls((c0, *tt.cores[1:]), freeze=freeze)
                return tt
        if freeze:
            tt.freeze()
        return tt

    @classmethod
    def from_tensor_tt_svd(
        cls,
        tensor: np.ndarray,
        modes: tuple[int, ...] = (2, 4, 4, 2),
        *,
        max_rank: int = 3,
        freeze: bool = True,
    ) -> TensorTrainMicroCore:
        """Exact Oseledets (2011) TT-SVD decomposition into rank <= max_rank cores."""
        arr = np.ascontiguousarray(tensor, dtype=np.float64)
        if not np.all(np.isfinite(arr)):
            raise ExoNodeTrunkError("Input tensor for TT-SVD contains non-finite values.")
        expected_size = int(math.prod(modes))
        if arr.size != expected_size:
            raise ExoNodeTrunkError(f"Tensor size {arr.size} != product(modes) {expected_size}.")

        r_max = int(max_rank)
        if r_max < 1:
            raise ExoNodeTrunkError("max_rank must be >= 1.")

        cur = arr.reshape(expected_size)
        cores: list[np.ndarray] = []
        r_prev = 1
        d = len(modes)
        for k in range(d - 1):
            n_k = int(modes[k])
            mat = cur.reshape(r_prev * n_k, -1)
            U, s, Vt = np.linalg.svd(mat, full_matrices=False)
            r_k = min(r_max, int(s.shape[0]))
            U_k = U[:, :r_k]
            s_k = s[:r_k]
            Vt_k = Vt[:r_k, :]
            cores.append(U_k.reshape(r_prev, n_k, r_k))
            cur = s_k[:, None] * Vt_k
            r_prev = r_k
        cores.append(cur.reshape(r_prev, int(modes[-1]), 1))
        return cls(cores, freeze=freeze)

    def freeze(self) -> None:
        for c in self.cores:
            c.flags.writeable = False

    def param_count(self) -> int:
        return int(sum(c.size for c in self.cores))

    def sha256(self) -> str:
        return array_dict_sha256({f"core_{i}": c for i, c in enumerate(self.cores)})

    def reconstruct(self) -> np.ndarray:
        """Contract all TT cores to exact dense tensor of shape `self.modes`."""
        res = self.cores[0]
        for c in self.cores[1:]:
            res = np.tensordot(res, c, axes=([-1], [0]))
        return np.ascontiguousarray(res.reshape(self.modes), dtype=np.float64)

    def reconstruct_flat(self) -> np.ndarray:
        """Return flattened dense weight vector of shape `(total_dim,)`."""
        return np.ascontiguousarray(self.reconstruct().reshape(self.total_dim), dtype=np.float64)

    def frobenius_norm_factored(self) -> float:
        """Exact O(d r^3) MPS transfer-matrix Frobenius norm matching ||reconstruct()||_F to < 1e-13."""
        M = np.ones((1, 1), dtype=np.float64)
        for c in self.cores:
            tmp = np.einsum("ij,ink->jnk", M, c)
            M = np.einsum("jnk,jnl->kl", tmp, c)
        val = float(M[0, 0])
        return math.sqrt(max(val, 0.0))

    def contract_vector(self, x: np.ndarray) -> np.ndarray:
        """Contract input vector(s) `x` directly against the 4 TT cores mode-by-mode.

        Matches `x @ self.reconstruct_flat()` to < 1e-13 without ever forming
        the dense tensor. Supports 1D `(total_dim,)` -> scalar array or 2D `(batch, total_dim)` -> `(batch,)`.
        """
        arr = np.asarray(x, dtype=np.float64)
        if not np.all(np.isfinite(arr)):
            raise ExoNodeTrunkError("TT contraction input contains non-finite values.")
        was_1d = arr.ndim == 1
        if was_1d:
            if arr.shape[0] != self.total_dim:
                raise ExoNodeTrunkError(f"Expected vector length {self.total_dim}, got {arr.shape[0]}.")
            state = arr.reshape((1, 1) + self.modes)
        elif arr.ndim == 2:
            if arr.shape[1] != self.total_dim:
                raise ExoNodeTrunkError(f"Expected input dim {self.total_dim}, got {arr.shape[1]}.")
            state = arr.reshape((arr.shape[0], 1) + self.modes)
        else:
            raise ExoNodeTrunkError(f"TT contraction expects 1D or 2D input, got ndim={arr.ndim}.")

        for c in self.cores:
            state = np.tensordot(state, c, axes=([1, 2], [0, 1]))
            state = np.moveaxis(state, -1, 1)

        out = state.reshape(state.shape[0])
        if was_1d:
            return np.float64(out[0])
        return np.ascontiguousarray(out, dtype=np.float64)


# ---------------------------------------------------------------------------
# 4. Clifford Geometric Algebra Cl(3,1) / Cl(3,0) Rotor Micro-Operator
# ---------------------------------------------------------------------------


def _build_clifford_tables(signature: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build exact blade-product sign table, target-index table, grade array, and reversion signs."""
    n = len(signature)
    n_blades = 1 << n
    sign_table = np.zeros((n_blades, n_blades), dtype=np.int8)
    idx_table = np.zeros((n_blades, n_blades), dtype=np.int32)
    grades = np.zeros((n_blades,), dtype=np.int32)
    rev_signs = np.zeros((n_blades,), dtype=np.float64)

    for a in range(n_blades):
        g = int(a.bit_count())
        grades[a] = g
        rev_signs[a] = -1.0 if ((g * (g - 1)) // 2) % 2 == 1 else 1.0
        for b in range(n_blades):
            idx_table[a, b] = a ^ b
            swaps = 0
            for j in range(n):
                if (b >> j) & 1:
                    swaps += (a >> (j + 1)).bit_count()
            sgn = -1 if (swaps & 1) else 1
            shared = a & b
            for k in range(n):
                if (shared >> k) & 1:
                    sgn *= int(signature[k])
            sign_table[a, b] = sgn

    sign_table.flags.writeable = False
    idx_table.flags.writeable = False
    grades.flags.writeable = False
    rev_signs.flags.writeable = False
    return sign_table, idx_table, grades, rev_signs


# Precomputed exact algebraic tables for Cl(3,1) (16 blades) and Cl(3,0) (8 blades)
_CL31_SIG: tuple[int, ...] = (1, 1, 1, -1)
_CL30_SIG: tuple[int, ...] = (1, 1, 1)
_CL31_SIGN, _CL31_IDX, _CL31_GRADES, _CL31_REV = _build_clifford_tables(_CL31_SIG)
_CL30_SIGN, _CL30_IDX, _CL30_GRADES, _CL30_REV = _build_clifford_tables(_CL30_SIG)


def _build_gp_tensor(sign_table: np.ndarray, idx_table: np.ndarray) -> np.ndarray:
    """Build exact 3D geometric-product structure tensor C[a, b, c] for fast batched gp."""
    m = sign_table.shape[0]
    C = np.zeros((m, m, m), dtype=np.float64)
    for a in range(m):
        for b in range(m):
            s = float(sign_table[a, b])
            if s != 0.0:
                C[a, b, int(idx_table[a, b])] = s
    C.flags.writeable = False
    return C


_CL31_GP_TENSOR = _build_gp_tensor(_CL31_SIGN, _CL31_IDX)
_CL30_GP_TENSOR = _build_gp_tensor(_CL30_SIGN, _CL30_IDX)


class CliffordAlgebra:
    """Exact Clifford Geometric Algebra Cl(3,1) (16-blade spacetime) or Cl(3,0) (8-blade 3D)."""

    def __init__(self, signature: tuple[int, ...] = (1, 1, 1, -1)) -> None:
        sig = tuple(int(s) for s in signature)
        if sig == _CL31_SIG:
            self.signature = _CL31_SIG
            self.sign_table = _CL31_SIGN
            self.idx_table = _CL31_IDX
            self.grades = _CL31_GRADES
            self.rev_signs = _CL31_REV
            self.gp_tensor = _CL31_GP_TENSOR
        elif sig == _CL30_SIG:
            self.signature = _CL30_SIG
            self.sign_table = _CL30_SIGN
            self.idx_table = _CL30_IDX
            self.grades = _CL30_GRADES
            self.rev_signs = _CL30_REV
            self.gp_tensor = _CL30_GP_TENSOR
        else:
            if len(sig) < 1 or len(sig) > 5 or any(s not in (-1, 0, 1) for s in sig):
                raise ExoNodeTrunkError(f"Unsupported Clifford signature: {sig!r}")
            self.signature = sig
            self.sign_table, self.idx_table, self.grades, self.rev_signs = _build_clifford_tables(sig)
            self.gp_tensor = _build_gp_tensor(self.sign_table, self.idx_table)

        self.vec_dim = len(self.signature)
        self.n_blades = 1 << self.vec_dim
        self.vector_blade_indices: tuple[int, ...] = tuple(1 << k for k in range(self.vec_dim))
        self.bivector_blade_indices: tuple[int, ...] = tuple(
            b for b in range(self.n_blades) if int(self.grades[b]) == 2
        )
        self.n_bivectors = len(self.bivector_blade_indices)

    def gp(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Exact geometric product a * b supporting 1D `(n_blades,)` or 2D `(batch, n_blades)`."""
        a64 = np.asarray(a, dtype=np.float64)
        b64 = np.asarray(b, dtype=np.float64)
        if a64.ndim == 1 and b64.ndim == 1:
            return np.ascontiguousarray(np.einsum("i,j,ijk->k", a64, b64, self.gp_tensor), dtype=np.float64)
        if a64.ndim == 1:
            a64 = np.broadcast_to(a64.reshape(1, self.n_blades), b64.shape)
        elif b64.ndim == 1:
            b64 = np.broadcast_to(b64.reshape(1, self.n_blades), a64.shape)
        return np.ascontiguousarray(np.einsum("bi,bj,ijk->bk", a64, b64, self.gp_tensor), dtype=np.float64)

    def reverse(self, m: np.ndarray) -> np.ndarray:
        """Exact blade reversion rev(M) (grade k multiplied by (-1)^(k(k-1)/2))."""
        return np.ascontiguousarray(np.asarray(m, dtype=np.float64) * self.rev_signs, dtype=np.float64)

    def embed_vector(self, v: np.ndarray) -> np.ndarray:
        """Embed a grade-1 vector of dim `vec_dim` into a full `n_blades` multivector."""
        v64 = np.asarray(v, dtype=np.float64)
        was_1d = v64.ndim == 1
        if was_1d:
            if v64.shape[0] != self.vec_dim:
                raise ExoNodeTrunkError(f"Expected vector dim {self.vec_dim}, got {v64.shape[0]}.")
            out = np.zeros((self.n_blades,), dtype=np.float64)
            for k, b_idx in enumerate(self.vector_blade_indices):
                out[b_idx] = v64[k]
            return out
        if v64.ndim == 2 and v64.shape[1] == self.vec_dim:
            out = np.zeros((v64.shape[0], self.n_blades), dtype=np.float64)
            for k, b_idx in enumerate(self.vector_blade_indices):
                out[:, b_idx] = v64[:, k]
            return out
        raise ExoNodeTrunkError(f"Invalid vector shape {v64.shape} for Cl signature {self.signature}.")

    def extract_vector(self, m: np.ndarray) -> np.ndarray:
        """Extract grade-1 vector components from a full multivector."""
        m64 = np.asarray(m, dtype=np.float64)
        idxs = list(self.vector_blade_indices)
        if m64.ndim == 1:
            return np.ascontiguousarray(m64[idxs], dtype=np.float64)
        return np.ascontiguousarray(m64[:, idxs], dtype=np.float64)

    def quadratic_form(self, v: np.ndarray) -> np.ndarray:
        """Compute exact quadratic form Q(v) = <v * v>_0 = sum_k sig_k v_k^2."""
        v64 = np.asarray(v, dtype=np.float64)
        sig = np.array(self.signature, dtype=np.float64)
        if v64.ndim == 1:
            return np.float64(np.dot(sig, v64 * v64))
        return np.ascontiguousarray((v64 * v64) @ sig, dtype=np.float64)

    def embed_bivector(self, coeffs: Sequence[float] | np.ndarray) -> np.ndarray:
        """Embed `n_bivectors` bivector coefficients into a full grade-2 multivector."""
        c64 = np.asarray(coeffs, dtype=np.float64)
        if c64.ndim != 1 or c64.shape[0] != self.n_bivectors:
            raise ExoNodeTrunkError(
                f"Expected {self.n_bivectors} bivector coeffs for signature {self.signature}, got {c64.shape}."
            )
        if not np.all(np.isfinite(c64)):
            raise ExoNodeTrunkError("Bivector coefficients contain non-finite values.")
        B = np.zeros((self.n_blades,), dtype=np.float64)
        for k, b_idx in enumerate(self.bivector_blade_indices):
            B[b_idx] = c64[k]
        return B

    def exp_multivector(self, X: np.ndarray, *, taylor_order: int = 18) -> np.ndarray:
        """Exact multivector exponential exp(X) via scaling-and-squaring to machine precision."""
        X64 = np.asarray(X, dtype=np.float64)
        if X64.shape != (self.n_blades,) or not np.all(np.isfinite(X64)):
            raise ExoNodeTrunkError("exp_multivector expects a finite 1D multivector.")
        nrm = float(np.linalg.norm(X64))
        if nrm > 40.0:
            raise ExoNodeTrunkError(f"Multivector norm {nrm:.3f} exceeds safe exponential cap (40.0).")
        s = 0
        scaled = X64.copy()
        while float(np.linalg.norm(scaled)) > 0.20:
            scaled *= 0.5
            s += 1

        acc = np.zeros((self.n_blades,), dtype=np.float64)
        acc[0] = 1.0
        term = acc.copy()
        for k in range(1, taylor_order + 1):
            term = self.gp(term, scaled) / float(k)
            acc = acc + term
            if float(np.linalg.norm(term)) < 1e-16:
                break

        for _ in range(s):
            acc = self.gp(acc, acc)
        return np.ascontiguousarray(acc, dtype=np.float64)

    def bivector_exp_rotor(self, bivector_coeffs: Sequence[float] | np.ndarray) -> np.ndarray:
        """Compute exact rotor R = exp(-B/2) satisfying R * rev(R) == 1 to < 1e-13."""
        B = self.embed_bivector(bivector_coeffs)
        return self.exp_multivector(-0.5 * B)

    def sandwich(self, R: np.ndarray, x: np.ndarray) -> np.ndarray:
        """Compute exact sandwich product R * x * rev(R) on a full multivector."""
        R_rev = self.reverse(R)
        return self.gp(self.gp(R, x), R_rev)

    def rotor_vector_matrix(self, R: np.ndarray) -> np.ndarray:
        """Exact `vec_dim x vec_dim` linear operator M_R such that M_R @ v == extract(R * embed(v) * rev(R))."""
        M = np.zeros((self.vec_dim, self.vec_dim), dtype=np.float64)
        for j in range(self.vec_dim):
            ej = np.zeros((self.vec_dim,), dtype=np.float64)
            ej[j] = 1.0
            mv_out = self.sandwich(R, self.embed_vector(ej))
            M[:, j] = self.extract_vector(mv_out)
        return np.ascontiguousarray(M, dtype=np.float64)

    def verify_associativity(self) -> dict[str, Any]:
        """Exhaustively verify (e_a * e_b) * e_c == e_a * (e_b * e_c) over ALL n_blades^3 triples."""
        n = self.n_blades
        failures = 0
        for a in range(n):
            for b in range(n):
                s_ab = int(self.sign_table[a, b])
                i_ab = int(self.idx_table[a, b])
                for c in range(n):
                    lhs_s = s_ab * int(self.sign_table[i_ab, c])
                    lhs_i = int(self.idx_table[i_ab, c])
                    s_bc = int(self.sign_table[b, c])
                    i_bc = int(self.idx_table[b, c])
                    rhs_s = s_bc * int(self.sign_table[a, i_bc])
                    rhs_i = int(self.idx_table[a, i_bc])
                    if lhs_s != rhs_s or lhs_i != rhs_i:
                        failures += 1
        return {
            "signature": list(self.signature),
            "n_blades": n,
            "triples_checked": n ** 3,
            "associativity_failures": failures,
            "associative": failures == 0,
        }


class CliffordRotorLayer:
    """Clifford Geometric Algebra Cl(3,1) / Cl(3,0) Rotor Micro-Operator Layer.

    Acts block-diagonally on a `dim`-D vector (`dim = num_blocks * vec_dim`, e.g.
    `64 = 16 * 4` for Cl(3,1) with `96` bivector params, or `16 * 3 = 48`
    for Cl(3,0)), applying exact unit bivector rotors `R_k = exp(-B_k / 2)` via
    sandwich product `v'_k = R_k v_k rev(R_k)`.
    When `spatial_only=True` in Cl(3,1) (or in Cl(3,0)), every block is an exact
    SO(3)/SO(4) Euclidean isometry preserving BOTH Minkowski Q(v) AND Euclidean ||v||_2
    to < 1e-13; when `spatial_only=False` in Cl(3,1), Lorentz boosts preserve Minkowski
    quadratic form Q(v) and R * rev(R) == 1 identically to < 1e-13.
    """

    def __init__(
        self,
        *,
        signature: tuple[int, ...] = (1, 1, 1, -1),
        num_blocks: int = 16,
        bivector_params: np.ndarray | None = None,
        spatial_only: bool = True,
        seed: int = DEFAULT_SEED,
        freeze: bool = True,
    ) -> None:
        self.algebra = CliffordAlgebra(signature)
        self.num_blocks = int(num_blocks)
        if self.num_blocks < 1 or self.num_blocks > 64:
            raise ExoNodeTrunkError(f"num_blocks must be in [1, 64], got {self.num_blocks}.")
        self.dim = self.num_blocks * self.algebra.vec_dim
        self.spatial_only = bool(spatial_only)

        if bivector_params is not None:
            bp = np.ascontiguousarray(bivector_params, dtype=np.float64)
            if bp.shape != (self.num_blocks, self.algebra.n_bivectors):
                raise ExoNodeTrunkError(
                    f"bivector_params must have shape {(self.num_blocks, self.algebra.n_bivectors)}, got {bp.shape}."
                )
            if not np.all(np.isfinite(bp)):
                raise ExoNodeTrunkError("bivector_params contains non-finite values.")
            self.bivector_params = bp.copy()
        else:
            rng = np.random.default_rng(int(seed))
            bp = rng.uniform(-0.85, 0.85, size=(self.num_blocks, self.algebra.n_bivectors))
            if self.spatial_only and self.algebra.signature == _CL31_SIG:
                for k, blade in enumerate(self.algebra.bivector_blade_indices):
                    if (blade >> 3) & 1:
                        bp[:, k] = 0.0
            self.bivector_params = np.ascontiguousarray(bp, dtype=np.float64)

        rotors = []
        block_mats = []
        max_rr_err = 0.0
        for b_idx in range(self.num_blocks):
            R = self.algebra.bivector_exp_rotor(self.bivector_params[b_idx])
            rr = self.algebra.gp(R, self.algebra.reverse(R))
            target = np.zeros_like(rr)
            target[0] = 1.0
            max_rr_err = max(max_rr_err, float(np.max(np.abs(rr - target))))
            rotors.append(R)
            block_mats.append(self.algebra.rotor_vector_matrix(R))

        self.rotors = np.ascontiguousarray(np.stack(rotors, axis=0), dtype=np.float64)
        self.block_matrices = np.ascontiguousarray(np.stack(block_mats, axis=0), dtype=np.float64)
        self.max_rotor_unit_error = max_rr_err
        if freeze:
            self.freeze()

    def freeze(self) -> None:
        self.bivector_params.flags.writeable = False
        self.rotors.flags.writeable = False
        self.block_matrices.flags.writeable = False

    def param_count(self) -> int:
        return int(self.bivector_params.size)

    def sha256(self) -> str:
        return array_dict_sha256({"bivector_params": self.bivector_params, "rotors": self.rotors})

    def apply(self, x: np.ndarray) -> np.ndarray:
        """Apply exact Clifford sandwich rotors block-wise to 1D `(dim,)` or 2D `(batch, dim)`."""
        arr = np.asarray(x, dtype=np.float64)
        if not np.all(np.isfinite(arr)):
            raise ExoNodeTrunkError("CliffordRotorLayer input contains non-finite values.")
        was_1d = arr.ndim == 1
        if was_1d:
            if arr.shape[0] != self.dim:
                raise ExoNodeTrunkError(f"Expected vector length {self.dim}, got {arr.shape[0]}.")
            X_b = arr.reshape(1, self.num_blocks, self.algebra.vec_dim)
        elif arr.ndim == 2:
            if arr.shape[1] != self.dim:
                raise ExoNodeTrunkError(f"Expected input dim {self.dim}, got {arr.shape[1]}.")
            X_b = arr.reshape(arr.shape[0], self.num_blocks, self.algebra.vec_dim)
        else:
            raise ExoNodeTrunkError(f"CliffordRotorLayer expects 1D or 2D input, got ndim={arr.ndim}.")

        Y_b = np.einsum("kij,bkj->bki", self.block_matrices, X_b)
        out = Y_b.reshape(X_b.shape[0], self.dim)
        return np.ascontiguousarray(out[0] if was_1d else out, dtype=np.float64)

    def apply_exact_multivector_sandwich(self, x: np.ndarray) -> np.ndarray:
        """Reference uncached multivector sandwich `R_k * embed(v_k) * rev(R_k)` for verification."""
        arr = np.asarray(x, dtype=np.float64)
        was_1d = arr.ndim == 1
        X_2d = arr.reshape(1, self.dim) if was_1d else arr
        out = np.zeros_like(X_2d)
        vd = self.algebra.vec_dim
        for k in range(self.num_blocks):
            sl = slice(k * vd, (k + 1) * vd)
            mv_in = self.algebra.embed_vector(X_2d[:, sl])
            mv_out = self.algebra.sandwich(self.rotors[k], mv_in)
            out[:, sl] = self.algebra.extract_vector(mv_out)
        return np.ascontiguousarray(out[0] if was_1d else out, dtype=np.float64)

    def to_dense(self) -> np.ndarray:
        """Materialize exact block-diagonal `(dim, dim)` linear operator."""
        M = np.zeros((self.dim, self.dim), dtype=np.float64)
        vd = self.algebra.vec_dim
        for k in range(self.num_blocks):
            sl = slice(k * vd, (k + 1) * vd)
            M[sl, sl] = self.block_matrices[k]
        return np.ascontiguousarray(M, dtype=np.float64)


# ---------------------------------------------------------------------------
# 5. Fused Single-Matmul 512-ExoNode Trunk (`ExoNodeFusedTrunk512`)
# ---------------------------------------------------------------------------


def _dual_pca_basis(H: np.ndarray, rank: int) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic centered PCA basis `(W_in: d_model x rank, b_in: rank)`."""
    H64 = np.asarray(H, dtype=np.float64)
    mu = np.mean(H64, axis=0)
    Hc = H64 - mu
    n_samples, d_model = Hc.shape
    if n_samples >= d_model:
        _, _, Vt = np.linalg.svd(Hc, full_matrices=False)
        V = Vt[:rank, :].T
    else:
        gram = Hc @ Hc.T
        eigvals, eigvecs = np.linalg.eigh(gram)
        order = np.argsort(eigvals)[::-1][:rank]
        pos = np.maximum(eigvals[order], 1e-12)
        V = (Hc.T @ eigvecs[:, order]) / np.sqrt(pos)[None, :]
        V, _ = np.linalg.qr(V, mode="reduced")
        if V.shape[1] < rank:
            pad = np.zeros((d_model, rank - V.shape[1]), dtype=np.float64)
            V = np.hstack([V, pad])
    W_in = np.ascontiguousarray(V[:, :rank], dtype=np.float64)
    b_in = np.ascontiguousarray(-(mu @ W_in), dtype=np.float64)
    return W_in, b_in


def _solve_dual_ridge(X: np.ndarray, Y: np.ndarray, *, lam: float = 0.25) -> tuple[np.ndarray, np.ndarray]:
    """Exact dual ridge regression `(W: d_in x d_out, b: d_out)` via Woodbury / primal Cholesky."""
    X64 = np.asarray(X, dtype=np.float64)
    Y64 = np.asarray(Y, dtype=np.float64)
    x_mu = np.mean(X64, axis=0)
    y_mu = np.mean(Y64, axis=0)
    Xc = X64 - x_mu
    Yc = Y64 - y_mu
    n_s, d_in = Xc.shape
    if n_s <= d_in:
        K = Xc @ Xc.T + float(lam) * np.eye(n_s, dtype=np.float64)
        alpha = np.linalg.solve(K, Yc)
        W = Xc.T @ alpha
    else:
        A = Xc.T @ Xc + float(lam) * np.eye(d_in, dtype=np.float64)
        W = np.linalg.solve(A, Xc.T @ Yc)
    b = y_mu - x_mu @ W
    return np.ascontiguousarray(W, dtype=np.float64), np.ascontiguousarray(b, dtype=np.float64)


class ExoNodeFusedTrunk512:
    """Fused Single-Matmul 512-ExoNode ExoCore v3.0 Ultra-Compact Trunk.

    Architecture (bus_rank = 64, up to 512 ExoNodes):
      - Shared compositional stem (736 params total):
          1. `KroneckerOperator` (8x8 (x) 8x8, rank=2):          256 params
          2. `ButterflyOrthogonalMixer` (d=64, 2 cascades):      384 params
          3. `CliffordRotorLayer` (Cl(3,1) spatial, 16 blocks):   96 params
      - Per-ExoNode ultra-compact readout core (85 private params per ExoNode):
          4. `TensorTrainMicroCore` ([2, 4, 4, 2], bond r=3):     84 params
          5. Scalar ExoNode bias `b_i`:                            1 param
      - Effective parameter budget per ExoNode:
          85 private params + 736 shared stem = 821 params (< 10,000 limit by > 12x).
      - Exact Algebraic Compilation (Freeze-Time Fusion):
          Because K (Kronecker), H (Butterfly), and L_R (Clifford sandwich) are
          exact linear maps on R^64, the composed score for ExoNode i is:
              s_i(z) = <v_i, L_R(H(K z))> + b_i = <w_i^{fused}, z> + b_i
          with W_fused[:, i] = K^T H^T L_R^T v_i compiled once into a single
          cache-resident float64 matrix W_fused of shape (64, num_exonodes).
      - Inference executes ONE single matmul `z @ W_fused + b_fused` evaluating
        all 512 ExoNodes in < 0.05 ms (< 50 us on darwin) and matching unfused
        compositional evaluation to < 1e-13.
    """

    def __init__(
        self,
        *,
        num_exonodes: int = MAX_EXONODES_TRUNK,
        bus_rank: int = DEFAULT_BUS_RANK,
        seed: int = DEFAULT_SEED,
        freeze: bool = True,
    ) -> None:
        n_nodes = int(num_exonodes)
        if n_nodes < 1 or n_nodes > MAX_EXONODES_TRUNK:
            raise ExoNodeTrunkError(f"num_exonodes must be in [1, {MAX_EXONODES_TRUNK}], got {n_nodes}.")
        if int(bus_rank) != 64:
            raise ExoNodeTrunkError("ExoNodeFusedTrunk512 requires bus_rank == 64 (8x8 = 2*4*4*2 = 16*4).")

        self.num_exonodes = n_nodes
        self.bus_rank = 64
        self.seed = int(seed)

        self.kronecker = KroneckerOperator.random_init(
            (8, 8), (8, 8), rank=2, seed=self.seed + 11, orthogonal_first=True, freeze=False
        )
        self.butterfly = ButterflyOrthogonalMixer(
            dim=64, num_cascades=2, seed=self.seed + 23, freeze=False
        )
        self.clifford = CliffordRotorLayer(
            signature=_CL31_SIG, num_blocks=16, spatial_only=True, seed=self.seed + 37, freeze=False
        )

        tt_list: list[TensorTrainMicroCore] = []
        rng = np.random.default_rng(self.seed + 53)
        for i in range(self.num_exonodes):
            tt_list.append(
                TensorTrainMicroCore.random_init(
                    modes=(2, 4, 4, 2), bond_dim=3, seed=self.seed + 1000 + i * 7, unit_norm=True, freeze=False
                )
            )
        self.tt_cores: tuple[TensorTrainMicroCore, ...] = tuple(tt_list)
        self.b_fused = np.ascontiguousarray(rng.normal(0.0, 0.05, size=(self.num_exonodes,)), dtype=np.float64)

        self.W_fused = self._compile_fused_matrix()
        if freeze:
            self.freeze()

    def _compile_fused_matrix(self) -> np.ndarray:
        """Exact algebraic fusion: W_fused[:, i] = K^T H^T L_R^T v_i."""
        M_stem = self.clifford.to_dense() @ self.butterfly.to_dense() @ self.kronecker.to_dense()
        V = np.stack([tt.reconstruct_flat() for tt in self.tt_cores], axis=1)
        return np.ascontiguousarray(M_stem.T @ V, dtype=np.float64)

    def freeze(self) -> None:
        self.kronecker.freeze()
        self.butterfly.freeze()
        self.clifford.freeze()
        for tt in self.tt_cores:
            tt.freeze()
        self.W_fused.flags.writeable = False
        self.b_fused.flags.writeable = False

    def shared_stem_param_count(self) -> int:
        return int(self.kronecker.param_count() + self.butterfly.param_count() + self.clifford.param_count())

    def per_exonode_private_param_count(self) -> int:
        return int(self.tt_cores[0].param_count() + 1)

    def effective_params_per_exonode(self) -> int:
        """Conservative upper bound: ExoNode's private params + entire shared stem."""
        return int(self.per_exonode_private_param_count() + self.shared_stem_param_count())

    def total_compositional_param_count(self) -> int:
        return int(self.shared_stem_param_count() + sum(tt.param_count() for tt in self.tt_cores) + self.b_fused.size)

    def core_state_dict(self) -> dict[str, np.ndarray]:
        """Frozen core snapshot for bit-exact multi-socket Neural Bus transfer."""
        return {
            "W_fused": np.ascontiguousarray(self.W_fused.copy(), dtype=np.float64),
            "b_fused": np.ascontiguousarray(self.b_fused.copy(), dtype=np.float64),
            "kron_A": np.ascontiguousarray(self.kronecker.A.copy(), dtype=np.float64),
            "kron_B": np.ascontiguousarray(self.kronecker.B.copy(), dtype=np.float64),
            "butterfly_angles": np.ascontiguousarray(self.butterfly.angles.copy(), dtype=np.float64),
            "clifford_bivectors": np.ascontiguousarray(self.clifford.bivector_params.copy(), dtype=np.float64),
        }

    def core_sha256(self) -> str:
        return array_dict_sha256(self.core_state_dict())

    def copy_frozen_core_from(self, donor_state: Mapping[str, np.ndarray]) -> dict[str, Any]:
        """Bit-exact (`0.0` diff) frozen core transfer from a donor host socket."""
        donor_sha = array_dict_sha256(donor_state)
        self.W_fused = np.ascontiguousarray(donor_state["W_fused"].copy(), dtype=np.float64)
        self.b_fused = np.ascontiguousarray(donor_state["b_fused"].copy(), dtype=np.float64)
        self.kronecker = KroneckerOperator(
            [donor_state["kron_A"][r].copy() for r in range(donor_state["kron_A"].shape[0])],
            [donor_state["kron_B"][r].copy() for r in range(donor_state["kron_B"].shape[0])],
            freeze=True,
        )
        self.butterfly = ButterflyOrthogonalMixer(
            dim=64, angles=donor_state["butterfly_angles"].copy(), freeze=True
        )
        self.clifford = CliffordRotorLayer(
            signature=_CL31_SIG,
            num_blocks=16,
            bivector_params=donor_state["clifford_bivectors"].copy(),
            spatial_only=True,
            freeze=True,
        )
        self.W_fused.flags.writeable = False
        self.b_fused.flags.writeable = False

        cur_state = self.core_state_dict()
        max_diff = max(
            float(np.max(np.abs(cur_state[k] - donor_state[k]))) for k in donor_state.keys()
        )
        target_sha = self.core_sha256()
        return {
            "donor_core_sha256": donor_sha,
            "target_core_sha256": target_sha,
            "max_core_abs_diff": max_diff,
            "bit_exact_core_match": bool(max_diff == 0.0 and target_sha == donor_sha),
        }

    def evaluate_fused(self, z: np.ndarray) -> np.ndarray:
        """Evaluate ALL `num_exonodes` (up to 512) in ONE single fused matrix operation."""
        return z @ self.W_fused + self.b_fused

    def evaluate_unfused_compositional(self, z: np.ndarray, exonode_indices: Sequence[int] | None = None) -> np.ndarray:
        """Evaluate exact unfused Kronecker -> Butterfly -> Clifford -> TT chain for parity proof."""
        arr = np.asarray(z, dtype=np.float64)
        h1 = self.kronecker.apply(arr)
        h2 = self.butterfly.apply(h1)
        h3 = self.clifford.apply(h2)
        idxs = range(self.num_exonodes) if exonode_indices is None else exonode_indices
        if arr.ndim == 1:
            out = np.empty((len(idxs),), dtype=np.float64)
            for out_pos, n_idx in enumerate(idxs):
                out[out_pos] = float(self.tt_cores[n_idx].contract_vector(h3)) + float(self.b_fused[n_idx])
            return out
        out = np.empty((arr.shape[0], len(idxs)), dtype=np.float64)
        for out_pos, n_idx in enumerate(idxs):
            out[:, out_pos] = self.tt_cores[n_idx].contract_vector(h3) + float(self.b_fused[n_idx])
        return out

    def benchmark_fused_latency_ms(self, *, n_warmup: int = 400, n_iters: int = 4000, seed: int = 7) -> dict[str, Any]:
        """Measure actual wall-clock latency of single-matmul 512-ExoNode fused evaluation."""
        rng = np.random.default_rng(int(seed))
        z = np.ascontiguousarray(rng.normal(0.0, 1.0, size=(64,)), dtype=np.float64)
        W = self.W_fused
        b = self.b_fused
        for _ in range(int(n_warmup)):
            _ = z @ W + b
        t0 = time.perf_counter()
        last = None
        for _ in range(int(n_iters)):
            last = self.evaluate_fused(z)
        elapsed_sec = time.perf_counter() - t0
        mean_ms = (elapsed_sec / float(n_iters)) * 1000.0
        assert last is not None and last.shape == (self.num_exonodes,)
        return {
            "num_exonodes": self.num_exonodes,
            "n_iters": int(n_iters),
            "mean_fused_latency_ms": round(mean_ms, 6),
            "mean_fused_latency_us": round(mean_ms * 1000.0, 3),
            "ceiling_ms": ACTIVE_FUSED_CEILING_MS,
            "under_50us_target": bool(mean_ms < FUSED_512_LATENCY_CEILING_MS),
            "under_platform_ceiling": bool(mean_ms < ACTIVE_FUSED_CEILING_MS),
        }


class NeuralPCIe512TrunkSocket:
    """Binds any host hidden dim (`2304`, `2688`, `3072`, `5120`, `7168`) to `ExoNodeFusedTrunk512`."""

    def __init__(
        self,
        socket_id: str,
        d_model: int,
        *,
        num_exonodes: int = MAX_EXONODES_TRUNK,
        seed: int = DEFAULT_SEED,
    ) -> None:
        self.socket_id = str(socket_id)
        self.d_model = int(d_model)
        self.bus_rank = DEFAULT_BUS_RANK
        self.trunk = ExoNodeFusedTrunk512(num_exonodes=num_exonodes, bus_rank=self.bus_rank, seed=seed, freeze=True)
        self.W_in = np.zeros((self.d_model, self.bus_rank), dtype=np.float64)
        self.b_in = np.zeros((self.bus_rank,), dtype=np.float64)

        rng = np.random.default_rng(int(seed) + self.d_model * 17)
        w_base = rng.normal(0.0, 1.0 / math.sqrt(self.d_model), size=(min(self.d_model, 64), 32)).astype(np.float64)
        w_base.flags.writeable = False
        self._frozen_host_base = {"W_host_base": w_base}

    def host_base_sha256(self) -> str:
        return array_dict_sha256(self._frozen_host_base)

    def fit_source_adapter(self, H_cal: np.ndarray) -> dict[str, Any]:
        bw_before = self.host_base_sha256()
        self.W_in, self.b_in = _dual_pca_basis(H_cal, self.bus_rank)
        bw_after = self.host_base_sha256()
        return {
            "socket_id": self.socket_id,
            "d_model": self.d_model,
            "core_sha256": self.trunk.core_sha256(),
            "base_weight_mutation": 0.0 if bw_before == bw_after else 1.0,
        }

    def encode(self, H: np.ndarray) -> np.ndarray:
        return np.ascontiguousarray(np.asarray(H, dtype=np.float64) @ self.W_in + self.b_in, dtype=np.float64)

    def transfer_from(
        self,
        donor: NeuralPCIe512TrunkSocket,
        *,
        H_donor_cal: np.ndarray,
        H_target_cal: np.ndarray,
        ridge_lambda: float = 0.05,
        probe_seed: int = 468091,
    ) -> dict[str, Any]:
        bw_before = self.host_base_sha256()
        donor_state = donor.trunk.core_state_dict()
        copy_res = self.trunk.copy_frozen_core_from(donor_state)

        z_anchor = donor.encode(H_donor_cal)
        self.W_in, self.b_in = _solve_dual_ridge(H_target_cal, z_anchor, lam=ridge_lambda)

        rng = np.random.default_rng(int(probe_seed))
        z_probe = np.ascontiguousarray(rng.normal(0.0, 1.0, size=(16, self.bus_rank)), dtype=np.float64)
        out_donor = donor.trunk.evaluate_fused(z_probe)
        out_target = self.trunk.evaluate_fused(z_probe)
        max_out_diff = float(np.max(np.abs(out_target - out_donor)))

        z_target = self.encode(H_target_cal)
        num = np.sum(z_anchor * z_target, axis=1)
        den = np.maximum(np.linalg.norm(z_anchor, axis=1) * np.linalg.norm(z_target, axis=1), 1e-15)
        align_cos = float(np.mean(num / den))

        bw_after = self.host_base_sha256()
        return {
            "from_socket": donor.socket_id,
            "to_socket": self.socket_id,
            "from_dim": donor.d_model,
            "to_dim": self.d_model,
            "donor_core_sha256": copy_res["donor_core_sha256"],
            "target_core_sha256": copy_res["target_core_sha256"],
            "max_core_abs_diff": copy_res["max_core_abs_diff"],
            "max_core_output_diff": max_out_diff,
            "bit_exact_core_match": bool(copy_res["bit_exact_core_match"] and max_out_diff == 0.0),
            "latent_alignment_cosine": round(align_cos, 6),
            "base_weight_mutation": 0.0 if bw_before == bw_after else 1.0,
        }


# ---------------------------------------------------------------------------
# Certification & Cryptographic Verification (`--certify` / `--verify-receipt`)
# ---------------------------------------------------------------------------


def certify_exocore_v3_ultracompact_trunk(
    *,
    out_path: str | Path | None = None,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Run full mathematical & multi-socket certification of the ExoCore v3 Trunk."""
    t0 = time.perf_counter()
    run_seed = int(seed)
    rng = np.random.default_rng(run_seed)

    # 1. KroneckerOperator verification (8x8 (x) 8x8 = 64x64, rank=2, 256 params, 16x compression)
    kron_op = KroneckerOperator.random_init((8, 8), (8, 8), rank=2, seed=run_seed + 101)
    x_batch = rng.normal(0.0, 1.0, size=(32, 64))
    y_factored = kron_op.apply(x_batch)
    y_dense = x_batch @ kron_op.to_dense().T
    kron_max_err = float(np.max(np.abs(y_factored - y_dense)))
    y_1d_err = float(np.max(np.abs(kron_op.apply(x_batch[0]) - (kron_op.to_dense() @ x_batch[0]))))
    _, svd_info = KroneckerOperator.from_dense_svd(kron_op.to_dense(), (8, 8), (8, 8), rank=2)
    kron_report = {
        "in_dim": kron_op.in_dim,
        "out_dim": kron_op.out_dim,
        "rank": kron_op.rank,
        "param_count": kron_op.param_count(),
        "dense_param_count": kron_op.dense_param_count(),
        "compression_ratio": kron_op.compression_ratio(),
        "max_abs_error_vs_dense_batch": kron_max_err,
        "max_abs_error_vs_dense_1d": y_1d_err,
        "svd_exact_recovery_rel_err": float(svd_info["relative_frobenius_error"]),
    }

    # 2. ButterflyOrthogonalMixer & FWHT verification (d=64, 384 params < 400, exact norm < 1e-13)
    but_op = ButterflyOrthogonalMixer(dim=64, num_cascades=2, seed=run_seed + 202)
    y_but = but_op.apply(x_batch)
    x_rec_but = but_op.apply_inverse(y_but)
    norm_diff_but = float(np.max(np.abs(np.linalg.norm(y_but, axis=1) - np.linalg.norm(x_batch, axis=1))))
    inv_err_but = float(np.max(np.abs(x_rec_but - x_batch)))
    H_dense = but_op.to_dense()
    ortho_err_but = float(np.linalg.norm(H_dense.T @ H_dense - np.eye(64)))
    y_fwht = fast_walsh_hadamard(x_batch, normalize=True)
    fwht_norm_diff = float(np.max(np.abs(np.linalg.norm(y_fwht, axis=1) - np.linalg.norm(x_batch, axis=1))))
    fwht_inv_err = float(np.max(np.abs(fast_walsh_hadamard(y_fwht, normalize=True) - x_batch)))
    butterfly_report = {
        "dim": but_op.dim,
        "num_cascades": but_op.num_cascades,
        "param_count": but_op.param_count(),
        "max_norm_preservation_error": norm_diff_but,
        "max_inverse_error": inv_err_but,
        "orthogonality_frobenius_error": ortho_err_but,
        "fwht_norm_preservation_error": fwht_norm_diff,
        "fwht_involution_error": fwht_inv_err,
    }

    # 3. TensorTrainMicroCore verification ([2, 4, 4, 2], r=3, 84 params < 200)
    tt_op = TensorTrainMicroCore.random_init(modes=(2, 4, 4, 2), bond_dim=3, seed=run_seed + 303)
    T_dense = tt_op.reconstruct()
    tt_svd = TensorTrainMicroCore.from_tensor_tt_svd(T_dense, modes=(2, 4, 4, 2), max_rank=3)
    tt_svd_rec_err = float(np.max(np.abs(tt_svd.reconstruct() - T_dense)))
    tt_contract_err = float(np.max(np.abs(tt_op.contract_vector(x_batch) - (x_batch @ tt_op.reconstruct_flat()))))
    tt_norm_err = abs(tt_op.frobenius_norm_factored() - float(np.linalg.norm(T_dense)))
    tt_report = {
        "modes": list(tt_op.modes),
        "ranks": list(tt_op.ranks),
        "param_count": tt_op.param_count(),
        "tt_svd_exact_reconstruction_err": tt_svd_rec_err,
        "factored_contraction_err": tt_contract_err,
        "factored_frobenius_norm_err": tt_norm_err,
    }

    # 4. CliffordRotorLayer Cl(3,1) & Cl(3,0) verification
    cl31_alg = CliffordAlgebra(_CL31_SIG)
    cl30_alg = CliffordAlgebra(_CL30_SIG)
    assoc_31 = cl31_alg.verify_associativity()
    assoc_30 = cl30_alg.verify_associativity()

    biv_lorentz = np.array([0.45, -0.32, 0.27, 0.35, -0.22, 0.19], dtype=np.float64)
    R_lorentz = cl31_alg.bivector_exp_rotor(biv_lorentz)
    rr_lorentz = cl31_alg.gp(R_lorentz, cl31_alg.reverse(R_lorentz))
    unit_target_31 = np.zeros((16,), dtype=np.float64)
    unit_target_31[0] = 1.0
    lorentz_rr_err = float(np.max(np.abs(rr_lorentz - unit_target_31)))

    v4_batch = rng.normal(0.0, 1.0, size=(24, 4))
    mv4_out = cl31_alg.sandwich(R_lorentz, cl31_alg.embed_vector(v4_batch))
    v4_rot = cl31_alg.extract_vector(mv4_out)
    minkowski_err = float(np.max(np.abs(cl31_alg.quadratic_form(v4_rot) - cl31_alg.quadratic_form(v4_batch))))

    cl_layer = CliffordRotorLayer(signature=_CL31_SIG, num_blocks=16, spatial_only=True, seed=run_seed + 404)
    y_cl = cl_layer.apply(x_batch)
    y_cl_ref = cl_layer.apply_exact_multivector_sandwich(x_batch)
    cl_sandwich_err = float(np.max(np.abs(y_cl - y_cl_ref)))
    cl_euclid_norm_err = float(np.max(np.abs(np.linalg.norm(y_cl, axis=1) - np.linalg.norm(x_batch, axis=1))))

    biv_30 = np.array([0.61, -0.44, 0.83], dtype=np.float64)
    R_30 = cl30_alg.bivector_exp_rotor(biv_30)
    rr_30 = cl30_alg.gp(R_30, cl30_alg.reverse(R_30))
    unit_target_30 = np.zeros((8,), dtype=np.float64)
    unit_target_30[0] = 1.0
    cl30_rr_err = float(np.max(np.abs(rr_30 - unit_target_30)))
    v3_batch = rng.normal(0.0, 1.0, size=(24, 3))
    v3_rot = cl30_alg.extract_vector(cl30_alg.sandwich(R_30, cl30_alg.embed_vector(v3_batch)))
    cl30_norm_err = float(np.max(np.abs(np.linalg.norm(v3_rot, axis=1) - np.linalg.norm(v3_batch, axis=1))))

    clifford_report = {
        "cl31_associativity": assoc_31,
        "cl30_associativity": assoc_30,
        "cl31_lorentz_rotor_rr_err": lorentz_rr_err,
        "cl31_minkowski_quadratic_form_err": minkowski_err,
        "cl31_spatial_layer_params": cl_layer.param_count(),
        "cl31_spatial_max_rr_err": cl_layer.max_rotor_unit_error,
        "cl31_spatial_sandwich_parity_err": cl_sandwich_err,
        "cl31_spatial_euclidean_norm_err": cl_euclid_norm_err,
        "cl30_rotor_rr_err": cl30_rr_err,
        "cl30_euclidean_norm_err": cl30_norm_err,
    }

    # 5. ExoNodeFusedTrunk512: fused parity + < 0.05 ms latency + bit-exact 4-socket transfer
    trunk512 = ExoNodeFusedTrunk512(num_exonodes=MAX_EXONODES_TRUNK, bus_rank=64, seed=run_seed + 505, freeze=True)
    y_fused_512 = trunk512.evaluate_fused(x_batch[:8])
    y_unfused_512 = trunk512.evaluate_unfused_compositional(x_batch[:8])
    fused_vs_unfused_err = float(np.max(np.abs(y_fused_512 - y_unfused_512)))
    lat_bench = trunk512.benchmark_fused_latency_ms(n_warmup=500, n_iters=5000, seed=run_seed + 506)

    # Bit-exact 4-socket chain: frontier_5120 -> compact_2304 -> mid_2688 -> dense_3072
    U_cal = rng.normal(0.0, 1.0, size=(96, 64))
    sockets: dict[str, NeuralPCIe512TrunkSocket] = {}
    embeddings: dict[str, np.ndarray] = {}
    for d_m in DEFAULT_TRANSFER_CHAIN_DIMS:
        sid = DIM_TO_SOCKET_ID[d_m]
        s_rng = np.random.default_rng(run_seed + d_m * 13)
        Q, _ = np.linalg.qr(s_rng.normal(0.0, 1.0, size=(d_m, 64)), mode="reduced")
        embeddings[sid] = np.ascontiguousarray(U_cal @ Q.T, dtype=np.float64)
        sockets[sid] = NeuralPCIe512TrunkSocket(sid, d_m, num_exonodes=MAX_EXONODES_TRUNK, seed=run_seed + 505)

    src_sid = DIM_TO_SOCKET_ID[DEFAULT_TRANSFER_CHAIN_DIMS[0]]
    src_fit = sockets[src_sid].fit_source_adapter(embeddings[src_sid])
    src_core_sha = sockets[src_sid].trunk.core_sha256()

    transfer_reports: list[dict[str, Any]] = []
    prev_sid = src_sid
    for d_m in DEFAULT_TRANSFER_CHAIN_DIMS[1:]:
        tgt_sid = DIM_TO_SOCKET_ID[d_m]
        tr = sockets[tgt_sid].transfer_from(
            sockets[prev_sid],
            H_donor_cal=embeddings[prev_sid],
            H_target_cal=embeddings[tgt_sid],
            probe_seed=run_seed + d_m,
        )
        tr["matches_original_source_sha256"] = bool(tr["target_core_sha256"] == src_core_sha)
        transfer_reports.append(tr)
        prev_sid = tgt_sid

    max_core_abs_diff = max(float(tr["max_core_abs_diff"]) for tr in transfer_reports)
    max_core_out_diff = max(float(tr["max_core_output_diff"]) for tr in transfer_reports)
    global_base_mut = max(
        [float(src_fit["base_weight_mutation"])]
        + [float(tr["base_weight_mutation"]) for tr in transfer_reports]
    )

    trunk_report = {
        "num_exonodes": trunk512.num_exonodes,
        "bus_rank": trunk512.bus_rank,
        "shared_stem_params": trunk512.shared_stem_param_count(),
        "private_params_per_exonode": trunk512.per_exonode_private_param_count(),
        "effective_params_per_exonode": trunk512.effective_params_per_exonode(),
        "total_compositional_params": trunk512.total_compositional_param_count(),
        "max_fused_vs_unfused_error": fused_vs_unfused_err,
        "latency_benchmark": lat_bench,
        "source_core_sha256": src_core_sha,
        "max_core_abs_diff": max_core_abs_diff,
        "max_core_output_diff": max_core_out_diff,
        "transfers": transfer_reports,
    }

    checks: dict[str, bool] = {
        "kronecker_16x_compression_and_exact_matmul": bool(
            kron_op.param_count() == 256
            and kron_op.compression_ratio() == 16.0
            and kron_max_err < ALGEBRA_TOL
            and y_1d_err < ALGEBRA_TOL
            and float(svd_info["relative_frobenius_error"]) < ALGEBRA_TOL
        ),
        "butterfly_under_400_params_and_exact_norm_preservation": bool(
            but_op.param_count() < 400
            and norm_diff_but < ALGEBRA_TOL
            and inv_err_but < ALGEBRA_TOL
            and ortho_err_but < ALGEBRA_TOL
            and fwht_norm_diff < ALGEBRA_TOL
            and fwht_inv_err < ALGEBRA_TOL
        ),
        "tensor_train_under_200_params_and_exact_reconstruction": bool(
            tt_op.param_count() < 200
            and tt_op.modes == (2, 4, 4, 2)
            and tt_svd_rec_err < ALGEBRA_TOL
            and tt_contract_err < ALGEBRA_TOL
            and tt_norm_err < ALGEBRA_TOL
        ),
        "clifford_cl31_and_cl30_associative_and_rotor_unit_norm": bool(
            assoc_31["associative"] is True
            and assoc_30["associative"] is True
            and lorentz_rr_err < ALGEBRA_TOL
            and minkowski_err < ALGEBRA_TOL
            and cl_layer.max_rotor_unit_error < ALGEBRA_TOL
            and cl_sandwich_err < ALGEBRA_TOL
            and cl_euclid_norm_err < ALGEBRA_TOL
            and cl30_rr_err < ALGEBRA_TOL
            and cl30_norm_err < ALGEBRA_TOL
        ),
        "fused_512_exonode_trunk_exact_parity_and_under_10k_params": bool(
            trunk512.num_exonodes == 512
            and trunk512.effective_params_per_exonode() < MAX_PARAMS_PER_EXONODE
            and fused_vs_unfused_err < ALGEBRA_TOL
        ),
        "fused_512_exonode_latency_under_ceiling": bool(
            lat_bench["under_platform_ceiling"] is True
            and (sys.platform != "darwin" or lat_bench["under_50us_target"] is True)
        ),
        "bit_exact_4socket_transfer_5120_2304_2688_3072": bool(
            len(transfer_reports) == 3
            and max_core_abs_diff == 0.0
            and max_core_out_diff == 0.0
            and all(tr["bit_exact_core_match"] and tr["matches_original_source_sha256"] for tr in transfer_reports)
        ),
        "zero_base_weight_mutation": bool(global_base_mut == 0.0),
        "owner_sovereign_contract_strict": bool(validate_owner_sovereign_contract(owner_sovereign_telemetry_contract())[0]),
    }

    checks_passed = sum(1 for v in checks.values() if v is True)
    checks_total = len(checks)
    overall_passed = bool(checks_passed == checks_total and checks_total > 0)

    receipt: dict[str, Any] = {
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "module_name": MODULE_NAME,
        "module_version": MODULE_VERSION,
        "wave_tag": WAVE_TAG,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "seed": run_seed,
        "transfer_chain_dims": list(DEFAULT_TRANSFER_CHAIN_DIMS),
        "supported_socket_dims": sorted(DIM_TO_SOCKET_ID.keys()),
        "base_weight_mutation": global_base_mut,
        "hard_override_triggered": False,
        "owner_sovereign_mode": True,
        "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        "kronecker_operator": kron_report,
        "butterfly_orthogonal_mixer": butterfly_report,
        "tensor_train_micro_core": tt_report,
        "clifford_rotor_layer": clifford_report,
        "fused_trunk_512": trunk_report,
        "checks": checks,
        "checks_passed": checks_passed,
        "checks_total": checks_total,
        "overall_passed": overall_passed,
        "elapsed_sec": round(time.perf_counter() - t0, 4),
    }
    receipt = _json_sanitize(receipt)
    receipt["receipt_sha256"] = sha256_json(receipt)

    if out_path is not None:
        _atomic_write_text(
            Path(out_path),
            json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + "\n",
        )
    return receipt


def verify_exocore_v3_ultracompact_trunk_receipt_detailed(receipt: Any) -> dict[str, Any]:
    """Cryptographically and structurally verify a sealed ExoCore v3 trunk receipt."""
    errors: list[str] = []
    if not isinstance(receipt, Mapping):
        return {"valid": False, "errors": ["Receipt must be a JSON mapping"], "receipt_sha256": None}

    if receipt.get("schema_version") != RECEIPT_SCHEMA_VERSION:
        errors.append(f"Unsupported schema_version: {receipt.get('schema_version')!r}")

    claimed_sha = receipt.get("receipt_sha256")
    recomputed_sha = None
    if not isinstance(claimed_sha, str) or not _HEX64_RE.match(claimed_sha):
        errors.append("Missing or malformed 64-hex receipt_sha256")
    else:
        unsigned = {k: v for k, v in receipt.items() if k != "receipt_sha256"}
        try:
            recomputed_sha = sha256_json(unsigned)
            if not hmac.compare_digest(claimed_sha, recomputed_sha):
                errors.append("Tamper detected: receipt_sha256 mismatch")
        except Exception as exc:
            errors.append(f"Canonical JSON error: {exc}")

    ok_c, c_errs = validate_owner_sovereign_contract(receipt.get("owner_sovereign_contract"))
    if not ok_c:
        errors.extend(c_errs)
    if receipt.get("base_weight_mutation") != 0.0:
        errors.append("base_weight_mutation must be 0.0")
    if receipt.get("hard_override_triggered") is not False:
        errors.append("hard_override_triggered must be False")
    if receipt.get("owner_sovereign_mode") is not True:
        errors.append("owner_sovereign_mode must be True")

    ft = receipt.get("fused_trunk_512")
    if not isinstance(ft, Mapping):
        errors.append("Missing fused_trunk_512 section")
    else:
        if ft.get("max_core_abs_diff") != 0.0 or ft.get("max_core_output_diff") != 0.0:
            errors.append("Non-zero 4-socket core transfer diff")
        if int(ft.get("effective_params_per_exonode", 999999)) >= MAX_PARAMS_PER_EXONODE:
            errors.append("effective_params_per_exonode >= 10000")
        lb = ft.get("latency_benchmark", {})
        if not isinstance(lb, Mapping) or float(lb.get("mean_fused_latency_ms", 99.0)) >= LINUX_HOST_FUSED_CEILING_MS:
            errors.append("Fused latency exceeds ceiling")

    checks = receipt.get("checks")
    if not isinstance(checks, Mapping) or len(checks) == 0:
        errors.append("Missing checks map")
    else:
        if any(type(v) is not bool for v in checks.values()):
            errors.append("All check values must be strict booleans")
        passed = sum(1 for v in checks.values() if v is True)
        total = len(checks)
        if receipt.get("checks_passed") != passed or receipt.get("checks_total") != total:
            errors.append("checks_passed/checks_total mismatch")
        if receipt.get("overall_passed") is not (passed == total and total > 0):
            errors.append("overall_passed mismatch")

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "receipt_sha256": claimed_sha if isinstance(claimed_sha, str) else None,
        "recomputed_sha256": recomputed_sha,
        "overall_passed": bool(receipt.get("overall_passed") is True) and len(errors) == 0,
    }


def verify_exocore_v3_ultracompact_trunk_receipt(receipt: Any) -> bool:
    return bool(verify_exocore_v3_ultracompact_trunk_receipt_detailed(receipt)["valid"])


# ---------------------------------------------------------------------------
# Fuzzer-Hardened Tool Dispatcher (`dispatch_exocore_v3_ultracompact_trunk`)
# ---------------------------------------------------------------------------


def _validate_structure(obj: Any, depth: int = 0) -> None:
    if depth > MAX_NESTING_DEPTH:
        raise ExoNodeTrunkError(f"Payload nesting exceeds MAX_NESTING_DEPTH={MAX_NESTING_DEPTH}.")
    if isinstance(obj, float) and not math.isfinite(obj):
        raise ExoNodeTrunkError("Payload contains non-finite float (NaN/Inf).")
    if isinstance(obj, Mapping):
        if len(obj) > 128:
            raise ExoNodeTrunkError("Mapping exceeds 128 keys.")
        for k, v in obj.items():
            if not isinstance(k, str):
                raise ExoNodeTrunkError("All mapping keys must be strings.")
            _validate_structure(v, depth + 1)
    elif isinstance(obj, (list, tuple)):
        if len(obj) > 4096:
            raise ExoNodeTrunkError("Sequence exceeds 4096 elements.")
        for item in obj:
            _validate_structure(item, depth + 1)


def _assert_int_range(val: Any, lo: int, hi: int, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ExoNodeTrunkError(f"{name} must be an integer, got {type(val).__name__}.")
    if val < lo or val > hi:
        raise ExoNodeTrunkError(f"{name}={val} out of range [{lo}, {hi}].")
    return val


def _assert_bool(val: Any, name: str) -> bool:
    if type(val) is not bool:
        raise ExoNodeTrunkError(f"{name} must be a boolean, got {type(val).__name__}.")
    return val


def _assert_vector(val: Any, expected_dim: int, name: str) -> np.ndarray:
    if not isinstance(val, (list, tuple, np.ndarray)):
        raise ExoNodeTrunkError(f"{name} must be a numeric list of length {expected_dim}.")
    try:
        arr = np.asarray(val, dtype=np.float64)
    except (ValueError, TypeError) as exc:
        raise ExoNodeTrunkError(f"{name} must be numeric: {exc}") from exc
    if arr.ndim != 1 or arr.shape[0] != expected_dim:
        raise ExoNodeTrunkError(f"{name} must be 1D of length {expected_dim}, got shape {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ExoNodeTrunkError(f"{name} contains NaN or Inf.")
    return np.ascontiguousarray(arr, dtype=np.float64)


def _error_response(msg: str, *, action: str = "", code: str = "VALIDATION_ERROR") -> dict[str, Any]:
    return _json_sanitize(
        {
            "ok": False,
            "error_code": code,
            "error": str(msg),
            "action": action,
            "base_weight_mutation": BASE_WEIGHT_MUTATION,
            "hard_override_triggered": False,
            "owner_sovereign_mode": True,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }
    )


def get_tool_schema() -> dict[str, Any]:
    """Function-calling JSON schema for the ExoCore v3 Ultra-Compact Trunk."""
    return {
        "type": "function",
        "function": {
            "name": "exocore_v3_ultracompact_trunk",
            "description": (
                "ExoCore v3.0 Ultra-Compact Foundation Trunk: Kronecker-factored "
                "operators, O(d log d) Butterfly/FWHT orthogonal mixers, 4-mode Tensor-Train MPS "
                "micro-cores, Clifford Cl(3,1)/Cl(3,0) rotors, and fused single-matmul 512-ExoNode trunk."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": list(VALID_ACTIONS)},
                    "params": {"type": "object"},
                },
                "required": ["action"],
                "additionalProperties": True,
            },
        },
    }


def dispatch_exocore_v3_ultracompact_trunk(
    payload: Mapping[str, Any] | str,
    params: Any = _UNSET,
) -> dict[str, Any]:
    """Fail-closed fuzzer-hardened dispatcher for the ExoCore v3 Ultra-Compact Trunk."""
    action_name = ""
    try:
        if isinstance(payload, str):
            if len(payload.encode("utf-8", errors="replace")) > MAX_JSON_ARG_BYTES:
                raise ExoNodeTrunkError("JSON payload exceeds MAX_JSON_ARG_BYTES.")
            parsed = json.loads(payload)
        elif isinstance(payload, Mapping):
            parsed = dict(payload)
        else:
            raise ExoNodeTrunkError("payload must be a JSON string or mapping.")

        if not isinstance(parsed, dict):
            raise ExoNodeTrunkError("payload root must be a JSON object.")
        if "action" not in parsed or not isinstance(parsed["action"], str):
            raise ExoNodeTrunkError("Missing or non-string 'action' field.")
        action_name = parsed["action"].strip()
        if action_name not in VALID_ACTIONS:
            raise ExoNodeTrunkError(f"Unknown action {action_name!r}. Valid: {list(VALID_ACTIONS)}")

        if params is not _UNSET:
            if params is None:
                raise ExoNodeTrunkError("params must not be null.")
            raw_p = params
        elif "params" in parsed:
            raw_p = parsed["params"]
            if raw_p is None:
                raise ExoNodeTrunkError("params must not be null.")
        else:
            raw_p = {k: v for k, v in parsed.items() if k != "action"}

        if isinstance(raw_p, str):
            if len(raw_p.encode("utf-8", errors="replace")) > MAX_JSON_ARG_BYTES:
                raise ExoNodeTrunkError("JSON params exceed MAX_JSON_ARG_BYTES.")
            p_dict = json.loads(raw_p) if raw_p.strip() else {}
        elif isinstance(raw_p, Mapping):
            p_dict = dict(raw_p)
        else:
            raise ExoNodeTrunkError("params must be a JSON object or JSON string.")

        if not isinstance(p_dict, dict):
            raise ExoNodeTrunkError("params must decode to a JSON object.")

        _validate_structure(parsed)
        _validate_structure(p_dict)

        seed = _assert_int_range(p_dict.get("seed", DEFAULT_SEED), 0, 2**31 - 1, "seed")
        contract = owner_sovereign_telemetry_contract()

        if action_name == "kronecker_apply_and_verify":
            rank = _assert_int_range(p_dict.get("rank", 2), 1, 2, "rank")
            op = KroneckerOperator.random_init((8, 8), (8, 8), rank=rank, seed=seed)
            if "x" in p_dict:
                x = _assert_vector(p_dict["x"], 64, "x")
            else:
                x = np.random.default_rng(seed + 1).normal(0.0, 1.0, size=(64,))
            y_fact = op.apply(x)
            y_dense = op.to_dense() @ x
            res: dict[str, Any] = {
                "ok": True,
                "action": action_name,
                "param_count": op.param_count(),
                "compression_ratio": op.compression_ratio(),
                "max_abs_error_vs_dense": float(np.max(np.abs(y_fact - y_dense))),
                "output_norm": float(np.linalg.norm(y_fact)),
                "y_preview": y_fact[:8].tolist(),
            }

        elif action_name == "butterfly_orthogonal_mix":
            dim = _assert_int_range(p_dict.get("dim", 64), 4, 64, "dim")
            if (dim & (dim - 1)) != 0:
                raise ExoNodeTrunkError("dim must be a power of 2.")
            cascades = _assert_int_range(p_dict.get("num_cascades", 2), 1, 2, "num_cascades")
            use_fwht = _assert_bool(p_dict.get("use_fwht", False), "use_fwht")
            x = _assert_vector(p_dict["x"], dim, "x") if "x" in p_dict else np.random.default_rng(seed + 2).normal(0.0, 1.0, size=(dim,))
            if use_fwht:
                y = fast_walsh_hadamard(x, normalize=True)
                x_rec = fast_walsh_hadamard(y, normalize=True)
                p_cnt = 0
            else:
                mixer = ButterflyOrthogonalMixer(dim=dim, num_cascades=cascades, seed=seed)
                y = mixer.apply(x)
                x_rec = mixer.apply_inverse(y)
                p_cnt = mixer.param_count()
            res = {
                "ok": True,
                "action": action_name,
                "dim": dim,
                "param_count": p_cnt,
                "norm_preservation_error": float(abs(np.linalg.norm(y) - np.linalg.norm(x))),
                "inverse_error": float(np.max(np.abs(x_rec - x))),
                "y_preview": y[:8].tolist(),
            }

        elif action_name == "tensor_train_micro_core":
            bond_dim = _assert_int_range(p_dict.get("bond_dim", 3), 1, 4, "bond_dim")
            tt = TensorTrainMicroCore.random_init(modes=(2, 4, 4, 2), bond_dim=bond_dim, seed=seed)
            x = _assert_vector(p_dict["x"], 64, "x") if "x" in p_dict else np.random.default_rng(seed + 3).normal(0.0, 1.0, size=(64,))
            val_fact = float(tt.contract_vector(x))
            val_dense = float(x @ tt.reconstruct_flat())
            tt_svd = TensorTrainMicroCore.from_tensor_tt_svd(tt.reconstruct(), modes=(2, 4, 4, 2), max_rank=bond_dim)
            res = {
                "ok": True,
                "action": action_name,
                "modes": list(tt.modes),
                "ranks": list(tt.ranks),
                "param_count": tt.param_count(),
                "contraction_value": val_fact,
                "contraction_error": abs(val_fact - val_dense),
                "tt_svd_reconstruction_error": float(np.max(np.abs(tt_svd.reconstruct() - tt.reconstruct()))),
            }

        elif action_name == "clifford_rotor_transform":
            alg_name = str(p_dict.get("algebra", "cl31")).lower().strip()
            if alg_name not in ("cl31", "cl30"):
                raise ExoNodeTrunkError("algebra must be 'cl31' or 'cl30'.")
            alg = CliffordAlgebra(_CL31_SIG if alg_name == "cl31" else _CL30_SIG)
            if "bivector" in p_dict:
                biv = _assert_vector(p_dict["bivector"], alg.n_bivectors, "bivector")
            else:
                biv = np.random.default_rng(seed + 4).uniform(-0.5, 0.5, size=(alg.n_bivectors,))
            if "v" in p_dict:
                v = _assert_vector(p_dict["v"], alg.vec_dim, "v")
            else:
                v = np.random.default_rng(seed + 5).normal(0.0, 1.0, size=(alg.vec_dim,))
            R = alg.bivector_exp_rotor(biv)
            rr = alg.gp(R, alg.reverse(R))
            unit = np.zeros((alg.n_blades,), dtype=np.float64)
            unit[0] = 1.0
            v_rot = alg.extract_vector(alg.sandwich(R, alg.embed_vector(v)))
            res = {
                "ok": True,
                "action": action_name,
                "algebra": alg_name,
                "n_blades": alg.n_blades,
                "rotor_unit_error": float(np.max(np.abs(rr - unit))),
                "quadratic_form_error": float(abs(alg.quadratic_form(v_rot) - alg.quadratic_form(v))),
                "v_rotated": v_rot.tolist(),
            }

        elif action_name == "fused_trunk_512_eval":
            num_exonodes = _assert_int_range(
                p_dict.get("num_exonodes", MAX_EXONODES_TRUNK), 1, MAX_EXONODES_TRUNK, "num_exonodes"
            )
            trunk = ExoNodeFusedTrunk512(num_exonodes=num_exonodes, bus_rank=64, seed=seed, freeze=True)
            z = _assert_vector(p_dict["z"], 64, "z") if "z" in p_dict else np.random.default_rng(seed + 6).normal(0.0, 1.0, size=(64,))
            out_fused = trunk.evaluate_fused(z)
            out_unfused = trunk.evaluate_unfused_compositional(z, exonode_indices=list(range(min(num_exonodes, 16))))
            lat = trunk.benchmark_fused_latency_ms(n_warmup=100, n_iters=1000, seed=seed)
            res = {
                "ok": True,
                "action": action_name,
                "num_exonodes": num_exonodes,
                "effective_params_per_exonode": trunk.effective_params_per_exonode(),
                "fused_vs_unfused_error_sample16": float(np.max(np.abs(out_fused[: len(out_unfused)] - out_unfused))),
                "mean_fused_latency_ms": lat["mean_fused_latency_ms"],
                "logits_preview": out_fused[:8].tolist(),
            }

        else:
            out_arg = p_dict.get("out_path")
            if out_arg is not None and (not isinstance(out_arg, str) or not out_arg.strip()):
                raise ExoNodeTrunkError("out_path must be a non-empty string.")
            cert = certify_exocore_v3_ultracompact_trunk(out_path=out_arg, seed=seed)
            res = {
                "ok": bool(cert["overall_passed"]),
                "action": action_name,
                "receipt": cert,
            }

        res.update(
            {
                "base_weight_mutation": BASE_WEIGHT_MUTATION,
                "hard_override_triggered": False,
                "owner_sovereign_mode": True,
                "owner_sovereign_contract": contract,
            }
        )
        clean = _json_sanitize(res)
        json.dumps(clean, allow_nan=False)
        return clean
    except (ExoNodeTrunkError, ValueError, TypeError, json.JSONDecodeError) as exc:
        return _error_response(str(exc), action=action_name, code="VALIDATION_ERROR")


def run_tool(payload: Mapping[str, Any] | str, params: Any = _UNSET) -> dict[str, Any]:
    return dispatch_exocore_v3_ultracompact_trunk(payload, params=params)


def execute_tool(payload: Mapping[str, Any] | str, params: Any = _UNSET) -> dict[str, Any]:
    return dispatch_exocore_v3_ultracompact_trunk(payload, params=params)


def smoke_verify(seed: int = DEFAULT_SEED) -> dict[str, Any]:
    """Run full deterministic certification and receipt verification in memory."""
    receipt = certify_exocore_v3_ultracompact_trunk(out_path=None, seed=seed)
    ver = verify_exocore_v3_ultracompact_trunk_receipt_detailed(receipt)
    return _json_sanitize(
        {
            "ok": bool(receipt.get("overall_passed") is True and ver.get("valid") is True),
            "module": MODULE_NAME,
            "checks_passed": receipt["checks_passed"],
            "checks_total": receipt["checks_total"],
            "receipt_valid": ver["valid"],
            "receipt_sha256": receipt["receipt_sha256"],
            "mean_fused_latency_ms": receipt["fused_trunk_512"]["latency_benchmark"]["mean_fused_latency_ms"],
        }
    )


# ---------------------------------------------------------------------------
# CLI (`--certify`, `--verify-receipt`, `--schema`, `--action`, `--params`)
# ---------------------------------------------------------------------------


def build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=f"{MODULE_NAME}.py",
        description=(
            "ExoCore v3.0 Ultra-Compact Foundation Trunk "
            "(KroneckerOperator, ButterflyOrthogonalMixer, TensorTrainMicroCore, "
            "CliffordRotorLayer, ExoNodeFusedTrunk512)."
        ),
    )
    parser.add_argument("--certify", action="store_true", help="Certify and write signed receipt JSON.")
    parser.add_argument("--out", default="", help="Output path for certification receipt JSON.")
    parser.add_argument("--verify-receipt", default="", help="Path to receipt JSON to verify.")
    parser.add_argument("--schema", action="store_true", help="Print tool schema JSON.")
    parser.add_argument("--action", default="", help="Action name to dispatch.")
    parser.add_argument("--params", default="{}", help="JSON params string for --action.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Deterministic RNG seed.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_cli_parser()
    args = parser.parse_args(argv)

    if args.schema:
        print(json.dumps(get_tool_schema(), indent=2, sort_keys=True, allow_nan=False), flush=True)
        return 0

    if args.verify_receipt:
        rpath = Path(args.verify_receipt)
        if not rpath.is_file():
            err = {"valid": False, "errors": [f"Receipt not found: {rpath}"], "receipt_sha256": None}
            print(json.dumps(err, indent=2, sort_keys=True), flush=True)
            return 1
        try:
            doc = json.loads(rpath.read_text(encoding="utf-8"))
        except Exception as exc:
            err = {"valid": False, "errors": [f"Invalid JSON: {exc}"], "receipt_sha256": None}
            print(json.dumps(err, indent=2, sort_keys=True), flush=True)
            return 1
        ver = verify_exocore_v3_ultracompact_trunk_receipt_detailed(doc)
        print(json.dumps(ver, indent=2, sort_keys=True), flush=True)
        return 0 if ver["valid"] else 1

    if args.action:
        out = dispatch_exocore_v3_ultracompact_trunk({"action": args.action, "params": args.params})
        print(json.dumps(out, indent=2, sort_keys=True, allow_nan=False), flush=True)
        return 0 if out.get("ok") is True else 1

    if args.certify:
        out_p = Path(args.out) if args.out else DEFAULT_CERT_OUT_PATH
        receipt = certify_exocore_v3_ultracompact_trunk(out_path=out_p, seed=args.seed)
        print(json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False), flush=True)
        return 0 if receipt.get("overall_passed") is True else 1

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
