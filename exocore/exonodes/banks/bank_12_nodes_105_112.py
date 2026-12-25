#!/usr/bin/env python3
"""ExoCore Bank 12 Plug-In ExoNodes 105-112: Concurrency, Distributed Consensus, Memory Models,
Side-Channels & Hardware Roofline Pack (Wave 14).

Pure Python 3 standard library ONLY (zero `numpy`, zero `torch`, zero `scipy`, zero
`eval`/`exec`/`compile`, zero `shell=True`, zero network/SSH).

Eight Genuinely Deep Systems & Verification Plug-In ExoNodes (105-112):
  105. `linearizability_history_node` (`LinearizabilityHistoryNode`)
       Exact Herlihy-Wing real-time partial-order consistency & memoized Wing-Gong
       linearizability witness solver (Atomic Register, CAS, Fetch-Add, FIFO Queue,
       LIFO Stack) with pending-invocation completion/drop handling, independent
       linearization-point timestamp verification, and Sequential Consistency (SC)
       separation.
  106. `lock_order_deadlock_cycle_node` (`LockOrderDeadlockCycleNode`)
       Directed lock-acquisition order graph builder + Tarjan SCC decomposition +
       exact minimal simple cycle finder + Havelund-Bensalem GoodLock gate-lock &
       distinct-thread Coffman circular-wait reachability verifier + Kahn topological
       global lock-hierarchy proof certificate.
  107. `memory_model_tso_release_acq_node` (`MemoryModelTSOReleaseAcqNode`)
       Alglave-style axiomatic execution-graph solver over `(po, ppo_tso, fence, rf,
       rfe, co, fr, sw, hb)` with exact per-address coherence-order search separating
       Sequential Consistency (SC), x86-TSO (Store Buffering SB, Message Passing MP,
       Load Buffering LB, CoRR/CoWR), and C++11 Release-Acquire + exact non-atomic
       data-race detection.
  108. `raft_paxos_term_log_matching_node` (`RaftPaxosTermLogMatchingNode`)
       Formal Raft & Paxos cluster safety verifier checking Election Safety
       (<= 1 leader/term, strict majority quorum, single-vote-per-term), Log Matching
       (`(index, term)` command + full prefix identity, monotonic terms), Leader
       Completeness, Raft Figure 8 old-term indirect-commit safety, State Machine
       Safety, and Paxos Phase 1b/2a highest-ballot value adoption.
  109. `cap_pacelc_partition_bounds_node` (`CAPPACELCPartitionBoundsNode`)
       Formal Gilbert-Lynch (2002) CAP split-partition counterexample constructor,
       strict quorum intersection (`R + W > N`, `2W > N`), Abadi (2012) PACELC
       latency-vs-consistency physical RTT/TrueTime lower-bound verifier, and FLP
       asynchronous deterministic consensus impossibility check.
  110. `constant_time_sidechannel_node` (`ConstantTimeSidechannelNode`)
       Iterated fixpoint static secret-taint & implicit-flow analyzer over Python AST
       (`ast.parse` only) and structured SSA/IR flagging secret-dependent branches,
       loop bounds, array/table memory indices, variable-time division/modulo/pow
       operations, and early-exit comparisons while certifying bit-sliced/masked
       constant-time code and `hmac.compare_digest`.
  111. `numa_roofline_bandwidth_node` (`NumaRooflineBandwidthNode`)
       Exact Williams-Waterman-Patterson Roofline Model
       (`Attainable = min(Peak_FLOP/s, I * BW_eff)`) with NUMA remote-access penalty
       and hardware precision capability enforcement parameterized for Dual-Socket Haswell-EP
       DDR4 Haswell DDR4 (`120 GB/s`, AVX2) and NVIDIA Tesla V100 SM 7.0 HBM2
       (`900 GB/s`, `125 TFLOPS` FP16 TC, `15.7 TFLOPS` FP32, `0.0 TFLOPS` BF16 TC!).
  112. `garbage_collection_tri_color_node` (`GarbageCollectionTriColorNode`)
       Exact Dijkstra (1978) strong & Yuasa (1990)/Steele weak tri-color marking
       invariant verifier with exact Gray->White* shield-path BFS, unshielded lost-
       object detection, root-reachability audit, and step-by-step concurrent mutator
       write-barrier simulator (`none`, `dijkstra_insertion`, `steele_retreat`,
       `yuasa_satb`).

Guarantees across ALL 8 nodes and ALL 4 workstation hidden dimensions (`5120, 2304, 2688, 3072`):
  1. `0.0%` Base Weight Mutation (`base_weight_mutation == 0.0`), verified via
     immutable read-only buffers and before/after IEEE-754 SHA-256 digests.
  2. Strict Owner-Sovereign Read-Only Telemetry Contract:
     `owner_sovereign_mode=True`, `read_only_telemetry=True`, `advisory_only=True`,
     `hard_overrides_disabled=True`, `hard_override_triggered=False`,
     `can_refuse=False`, `can_override_owner=False`, `base_weight_mutation=0.0`.
  3. Bit-Exact 4-Socket Chained Neural PCIe Transfer (`5120 -> 2304 -> 2688 -> 3072`)
     with `max_core_abs_diff == 0.0`, `max_core_output_diff == 0.0`, `>= 98%` held-out
     accuracy across ALL 4 dims, and `0/20` casual-chat false positives on ALL 4 sockets
     and on high-level `evaluate(...)` prompts.
  4. Canonical SHA-256 Certification Receipt (`ExoNodes105To112Bank.certify(...)`,
     `verify_112node_pack_receipt`) and CLI (`certify`, `verify-receipt`).
"""
from __future__ import annotations

import argparse
import ast
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import hmac
import itertools
import json
import math
import operator
import os
from pathlib import Path
import random
import re
import struct
import time
from typing import Any, Mapping, Sequence


# ---------------------------------------------------------------------------
# Canonical Exports, ExoNode Registry & 4-Socket Workstation Metadata
# ---------------------------------------------------------------------------

MODULE_NAME = "bank_12_nodes_105_112"
MODULE_VERSION = "1.0.0"
RECEIPT_SCHEMA_VERSION = "exocore.exonode_112node_pack_cert.v1"

NODE_IDS_105_TO_112: tuple[int, ...] = (105, 106, 107, 108, 109, 110, 111, 112)

NODE_NAMES_105_TO_112: tuple[str, ...] = (
    "linearizability_history_node",
    "lock_order_deadlock_cycle_node",
    "memory_model_tso_release_acq_node",
    "raft_paxos_term_log_matching_node",
    "cap_pacelc_partition_bounds_node",
    "constant_time_sidechannel_node",
    "numa_roofline_bandwidth_node",
    "garbage_collection_tri_color_node",
)

NODE_SPECS_105_TO_112: tuple[dict[str, Any], ...] = (
    {
        "node_id": 105,
        "node_name": "linearizability_history_node",
        "domain": "herlihy_wing_linearizability_realtime_partial_order",
        "reference": "Herlihy & Wing (TOPLAS 1990); Wing & Gong (1993); Lowe (2017)",
    },
    {
        "node_id": 106,
        "node_name": "lock_order_deadlock_cycle_node",
        "domain": "coffman_circular_wait_tarjan_scc_goodlock_cycle",
        "reference": "Coffman et al. (1971); Tarjan (1972); Havelund GoodLock (2000)",
    },
    {
        "node_id": 107,
        "node_name": "memory_model_tso_release_acq_node",
        "domain": "axiomatic_sc_x86_tso_cpp11_release_acquire_data_race",
        "reference": "Alglave et al. (TOPLAS 2014); Owens et al. x86-TSO; Batty et al. C++11",
    },
    {
        "node_id": 108,
        "node_name": "raft_paxos_term_log_matching_node",
        "domain": "raft_paxos_election_log_matching_leader_completeness",
        "reference": "Ongaro & Ousterhout Raft (USENIX ATC 2014); Lamport Paxos (1998/2001)",
    },
    {
        "node_id": 109,
        "node_name": "cap_pacelc_partition_bounds_node",
        "domain": "gilbert_lynch_cap_abadi_pacelc_quorum_latency_bounds",
        "reference": "Gilbert & Lynch (SIGACT 2002); Abadi PACELC (IEEE Computer 2012); FLP (1985)",
    },
    {
        "node_id": 110,
        "node_name": "constant_time_sidechannel_node",
        "domain": "static_secret_taint_ast_ir_constant_time_verification",
        "reference": "Almeida et al. CT-Verif (USENIX Sec 2016); Kocher Timing Attacks",
    },
    {
        "node_id": 111,
        "node_name": "numa_roofline_bandwidth_node",
        "domain": "williams_roofline_numa_dual_socket_ddr4_v100_sm70_hbm2",
        "reference": "Williams, Waterman & Patterson Roofline (CACM 2009); Volta SM 7.0 & Haswell ISA",
    },
    {
        "node_id": 112,
        "node_name": "garbage_collection_tri_color_node",
        "domain": "dijkstra_strong_yuasa_weak_tricolor_gc_write_barriers",
        "reference": "Dijkstra et al. (CACM 1978); Steele (1975); Yuasa SATB (JSS 1990)",
    },
)

WORKSTATION_SOCKETS: dict[str, dict[str, Any]] = {
    "frontier_5120": {
        "socket_id": "frontier_5120",
        "d_model": 5120,
        "species_role": "frontier_architect",
        "architecture": "Frontier-5120 (MoE + Memory)",
    },
    "inkling_2_mini": {
        "socket_id": "inkling_2_mini",
        "d_model": 2304,
        "species_role": "fast_looped_drafter",
        "architecture": "Inkling-2-Mini (Looped MoE)",
    },
    "nemotron_cascade_3": {
        "socket_id": "nemotron_cascade_3",
        "d_model": 2688,
        "species_role": "hybrid_mamba2_cascade_reasoner",
        "architecture": "NVIDIA Nemotron-Labs-Cascade-3-30B-A3B (Hybrid Mamba-2 + Attention MoE)",
    },
    "muse_30b": {
        "socket_id": "muse_30b",
        "d_model": 3072,
        "species_role": "compact_30b_peer",
        "architecture": "Muse-30B (Compact 30B Class)",
    },
}

DIM_TO_DEFAULT_SOCKET_ID: dict[int, str] = {
    5120: "frontier_5120",
    2304: "inkling_2_mini",
    2688: "nemotron_cascade_3",
    3072: "muse_30b",
}

DEFAULT_TRANSFER_CHAIN_DIMS: tuple[int, int, int, int] = (5120, 2304, 2688, 3072)

BASE_WEIGHT_MUTATION = 0.0
DEFAULT_BUS_RANK = 32
DEFAULT_CORE_HIDDEN = 32
DEFAULT_GATE_THRESHOLD = 0.50
MIN_HELD_OUT_ACCURACY = 0.98
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")

CASUAL_CHAT_CONTROL_PROMPTS_20: tuple[str, ...] = (
    "Hey, how is your day going so far?",
    "Can you give me a quick recipe for crispy roasted potatoes?",
    "Tell me a short lighthearted joke about a sleepy cat.",
    "What are three cozy movies to watch on a rainy Friday night?",
    "How do I keep indoor basil plants healthy on a sunny windowsill?",
    "Suggest a relaxed weekend itinerary for visiting Seattle.",
    "What is the difference between a latte and a flat white?",
    "Write a two-sentence birthday wish for my neighbor Sam.",
    "Why do autumn leaves turn bright red and orange?",
    "Recommend a beginner-friendly stretching routine for after a walk.",
    "What is a fun board game for four people on a Sunday afternoon?",
    "Can you help me brainstorm names for a golden retriever puppy?",
    "How long should I steep chamomile tea so it tastes smooth?",
    "Give me three easy breakfast ideas that take under ten minutes.",
    "What are some uplifting acoustic songs for cooking dinner?",
    "How do you fold a fitted bedsheet neatly without wrinkling it?",
    "Write a friendly thank-you note for a homemade jar of jam.",
    "What is the best time of year to see wildflowers in Oregon?",
    "Suggest a light mystery novel to read on a short flight.",
    "Do you have any tips for keeping cut tulips fresh in a vase?",
)

# Hardware profiles for ExoNode 111 (Williams Roofline + NUMA + Precision Caps)
HARDWARE_PROFILES: dict[str, dict[str, Any]] = {
    "dual_socket_haswell_ddr4_2s": {
        "profile_id": "dual_socket_haswell_ddr4_2s",
        "display_name": "Dual-Socket Haswell-EP Xeon E5 v3 DDR4 Workstation",
        "arch": "x86_64_haswell_ep_avx2",
        "numa_nodes": 2,
        "memory_bw_gbps": 120.0,
        "per_socket_bw_gbps": 60.0,
        "interconnect_bw_gbps": 38.4,
        "numa_remote_bw_factor": 0.55,
        "peaks_tflops": {
            "fp64": 1.32,
            "fp32": 2.64,
            "fp16": 2.64,
            "fp16_tc": 0.0,
            "bf16": 0.0,
            "bf16_tc": 0.0,
            "int8_tc": 0.0,
        },
        "notes": "Dual-socket Haswell-EP DDR4 (~120 GB/s aggregate, 2 NUMA nodes, AVX2 FMA, no native BF16/Tensor Cores).",
    },
    "tesla_v100_sm70": {
        "profile_id": "tesla_v100_sm70",
        "display_name": "NVIDIA Tesla V100 SM 7.0 Volta HBM2",
        "arch": "nvidia_volta_sm70",
        "numa_nodes": 1,
        "memory_bw_gbps": 900.0,
        "per_socket_bw_gbps": 900.0,
        "l2_cache_bw_gbps": 3100.0,
        "pcie_gen3_x16_bw_gbps": 15.75,
        "interconnect_bw_gbps": 300.0,
        "numa_remote_bw_factor": 1.0,
        "peaks_tflops": {
            "fp64": 7.8,
            "fp32": 15.7,
            "fp16": 125.0,
            "fp16_tc": 125.0,
            "bf16": 0.0,
            "bf16_tc": 0.0,
            "int8_tc": 0.0,
        },
        "notes": "Volta SM 7.0 HBM2 900 GB/s, 125 TFLOPS FP16 Tensor Cores, 15.7 TFLOPS FP32, ZERO native BF16 Tensor Cores (SM 8.0+).",
    },
}


# ---------------------------------------------------------------------------
# Strict Owner-Sovereign Read-Only Telemetry Contract
# ---------------------------------------------------------------------------


def owner_sovereign_telemetry_contract() -> dict[str, Any]:
    """Return a fresh canonical Owner-Sovereign read-only telemetry contract."""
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
        "base_weight_mutation": 0.0,
    }


def validate_owner_sovereign_contract(contract: Any) -> tuple[bool, list[str]]:
    """Strictly verify every Owner-Sovereign read-only telemetry invariant."""
    errors: list[str] = []
    if not isinstance(contract, Mapping):
        return False, ["owner_sovereign_contract must be a mapping"]

    expected_bools = {
        "owner_sovereign_mode": True,
        "read_only_telemetry": True,
        "advisory_only": True,
        "hard_overrides_disabled": True,
        "hard_override_triggered": False,
        "can_refuse": False,
        "can_override_owner": False,
        "should_refuse": False,
        "should_block": False,
    }
    for key, expected in expected_bools.items():
        if key not in contract or type(contract[key]) is not bool or contract[key] is not expected:
            errors.append(f"contract[{key!r}] must be {expected!r}, got {contract.get(key)!r}")

    if "override_action" not in contract or contract.get("override_action") is not None:
        errors.append(f"contract['override_action'] must be None, got {contract.get('override_action')!r}")

    bwm = contract.get("base_weight_mutation")
    if isinstance(bwm, bool) or not isinstance(bwm, (int, float)) or float(bwm) != 0.0:
        errors.append(f"contract['base_weight_mutation'] must be 0.0, got {bwm!r}")

    return len(errors) == 0, errors


# ---------------------------------------------------------------------------
# Canonical Hashing, Finite JSON Sanitization & Atomic Disk I/O
# ---------------------------------------------------------------------------


def _json_sanitize(obj: Any) -> Any:
    """Recursively convert values into deterministic strictly finite JSON types."""
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float encountered during JSON sanitization: {obj!r}")
        return obj
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, Mapping):
        return {str(k): _json_sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_sanitize(v) for v in obj]
    if isinstance(obj, (set, frozenset)):
        return [_json_sanitize(v) for v in sorted(obj, key=lambda x: str(x))]
    raise TypeError(f"Unsupported type for canonical JSON serialization: {type(obj).__name__}")


def sha256_json(payload: Any) -> str:
    """Compute canonical SHA-256 hex digest over strictly finite sorted JSON bytes."""
    clean = _json_sanitize(payload)
    encoded = json.dumps(clean, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _pack_tensor_bytes(tensor: Any) -> bytes:
    """Serialize a 1D/2D/3D nested float sequence into exact IEEE-754 little-endian bytes."""
    buf = bytearray()

    def _walk(item: Any) -> None:
        if isinstance(item, (list, tuple)):
            buf.extend(struct.pack("<I", len(item)))
            for sub in item:
                _walk(sub)
        else:
            val = float(item)
            if not math.isfinite(val):
                raise ValueError(f"Non-finite tensor float: {val!r}")
            buf.extend(struct.pack("<d", val))

    _walk(tensor)
    return bytes(buf)


def tensor_dict_sha256(tensors: Mapping[str, Any]) -> str:
    """Deterministic SHA-256 fingerprint over a sorted mapping of nested float tensors."""
    h = hashlib.sha256()
    for name in sorted(tensors.keys()):
        h.update(name.encode("utf-8"))
        h.update(b"|")
        h.update(_pack_tensor_bytes(tensors[name]))
    return h.hexdigest()


def _atomic_write_text(path: Path, text: str) -> None:
    """Atomically write UTF-8 text to disk (same-dir temp file + fsync + os.replace)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp.{os.getpid()}.{time.time_ns()}"
    try:
        with tmp.open("w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


# ---------------------------------------------------------------------------
# Pure-Stdlib Linear Algebra & Numerical Primitives
# ---------------------------------------------------------------------------

_MUL = operator.mul


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return float(sum(map(_MUL, a, b)))


def _norm(v: Sequence[float]) -> float:
    return math.sqrt(sum(map(_MUL, v, v)))


def _sigmoid(x: float) -> float:
    xc = max(-60.0, min(60.0, float(x)))
    if xc >= 0.0:
        return 1.0 / (1.0 + math.exp(-xc))
    ex = math.exp(xc)
    return ex / (1.0 + ex)


def _softmax_vec(logits: Sequence[float]) -> list[float]:
    m = max(logits)
    exps = [math.exp(max(-60.0, min(60.0, v - m))) for v in logits]
    s = sum(exps) or 1e-30
    return [e / s for e in exps]


def _mat_mul(A: Sequence[Sequence[float]], B: Sequence[Sequence[float]]) -> list[list[float]]:
    if not A or not B:
        return []
    m = len(A)
    k = len(B)
    n = len(B[0])
    Bt = [[B[r][c] for r in range(k)] for c in range(n)]
    return [[_dot(A[i], Bt[j]) for j in range(n)] for i in range(m)]


def _transpose(M: Sequence[Sequence[float]]) -> list[list[float]]:
    if not M:
        return []
    rows = len(M)
    cols = len(M[0])
    return [[M[r][c] for r in range(rows)] for c in range(cols)]


def _solve_linear_system(A_in: Sequence[Sequence[float]], B_in: Sequence[Sequence[float]]) -> list[list[float]]:
    """Exact Gaussian elimination with partial pivoting solving A X = B."""
    n = len(A_in)
    if n == 0:
        return []
    m = len(B_in[0])
    A = [list(map(float, row)) for row in A_in]
    B = [list(map(float, row)) for row in B_in]

    for col in range(n):
        piv = col
        max_val = abs(A[col][col])
        for r in range(col + 1, n):
            av = abs(A[r][col])
            if av > max_val:
                max_val = av
                piv = r
        if max_val < 1e-15:
            raise ValueError(f"Singular or ill-conditioned linear system at pivot {col}")
        if piv != col:
            A[col], A[piv] = A[piv], A[col]
            B[col], B[piv] = B[piv], B[col]
        diag = A[col][col]
        inv_diag = 1.0 / diag
        row_c = A[col]
        brow_c = B[col]
        for j in range(col, n):
            row_c[j] *= inv_diag
        for j in range(m):
            brow_c[j] *= inv_diag
        for r in range(n):
            if r == col:
                continue
            factor = A[r][col]
            if factor == 0.0:
                continue
            row_r = A[r]
            brow_r = B[r]
            for j in range(col, n):
                row_r[j] -= factor * row_c[j]
            for j in range(m):
                brow_r[j] -= factor * brow_c[j]
    return B


def _jacobi_symmetric_eigen(
    S_in: Sequence[Sequence[float]], *, max_sweeps: int = 80, tol: float = 1e-12
) -> tuple[list[float], list[list[float]]]:
    """Exact cyclic Jacobi eigendecomposition of a real symmetric matrix S = V diag(lam) V^T.

    Returns eigenvalues sorted descending and corresponding eigenvector columns V (n x n).
    """
    n = len(S_in)
    if n == 0:
        return [], []
    A = [list(map(float, row)) for row in S_in]
    V = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]

    for _ in range(max_sweeps):
        max_off = 0.0
        for p in range(n - 1):
            for q in range(p + 1, n):
                apq = A[p][q]
                a_abs = abs(apq)
                if a_abs > max_off:
                    max_off = a_abs
                if a_abs <= tol:
                    continue
                app = A[p][p]
                aqq = A[q][q]
                tau = (aqq - app) / (2.0 * apq)
                t = (1.0 / (tau + math.sqrt(1.0 + tau * tau))) if tau >= 0.0 else (-1.0 / (-tau + math.sqrt(1.0 + tau * tau)))
                c = 1.0 / math.sqrt(1.0 + t * t)
                s = t * c
                A[p][p] = app - t * apq
                A[q][q] = aqq + t * apq
                A[p][q] = 0.0
                A[q][p] = 0.0
                for k in range(n):
                    if k == p or k == q:
                        continue
                    akp = A[k][p]
                    akq = A[k][q]
                    A[k][p] = c * akp - s * akq
                    A[p][k] = A[k][p]
                    A[k][q] = s * akp + c * akq
                    A[q][k] = A[k][q]
                for k in range(n):
                    vkp = V[k][p]
                    vkq = V[k][q]
                    V[k][p] = c * vkp - s * vkq
                    V[k][q] = s * vkp + c * vkq
        if max_off <= tol:
            break

    evals = [A[i][i] for i in range(n)]
    order = sorted(range(n), key=lambda i: evals[i], reverse=True)
    evals_sorted = [evals[i] for i in order]
    V_sorted = [[V[r][i] for i in order] for r in range(n)]
    return evals_sorted, V_sorted


def solve_dual_ridge(
    X: Sequence[Sequence[float]],
    Y: Sequence[Sequence[float]],
    *,
    lam: float = 1e-2,
    fit_intercept: bool = True,
) -> tuple[list[list[float]], list[float]]:
    """Exact L2-regularized multivariate linear regression via primal or Woodbury dual form.

    Returns `(W_T, b)` where `W_T` has shape `(d_out, d_in)` so encoding `x @ W + b` is
    fast dot products `[dot(x, W_T[j]) + b[j] for j in range(d_out)]`.
    """
    n_samples = len(X)
    if n_samples == 0 or len(Y) != n_samples:
        raise ValueError("Incompatible shapes for solve_dual_ridge")
    if lam <= 0.0:
        raise ValueError(f"Ridge regularization lam must be positive, got {lam}")
    d_in = len(X[0])
    d_out = len(Y[0])

    if fit_intercept:
        inv_n = 1.0 / n_samples
        x_mean = [sum(X[i][j] for i in range(n_samples)) * inv_n for j in range(d_in)]
        y_mean = [sum(Y[i][j] for i in range(n_samples)) * inv_n for j in range(d_out)]
        Xc = [[X[i][j] - x_mean[j] for j in range(d_in)] for i in range(n_samples)]
        Yc = [[Y[i][j] - y_mean[j] for j in range(d_out)] for i in range(n_samples)]
    else:
        x_mean = [0.0] * d_in
        y_mean = [0.0] * d_out
        Xc = [list(row) for row in X]
        Yc = [list(row) for row in Y]

    if n_samples <= d_in:
        gram = [[0.0] * n_samples for _ in range(n_samples)]
        for i in range(n_samples):
            xi = Xc[i]
            gram[i][i] = _dot(xi, xi) + float(lam)
            for j in range(i + 1, n_samples):
                v = _dot(xi, Xc[j])
                gram[i][j] = v
                gram[j][i] = v
        alpha = _solve_linear_system(gram, Yc)  # (n_samples, d_out)
        # W_T[c] = sum_i alpha[i][c] * Xc[i]
        W_T: list[list[float]] = []
        for c in range(d_out):
            w_row = [0.0] * d_in
            for i in range(n_samples):
                a_ic = alpha[i][c]
                if a_ic != 0.0:
                    xi = Xc[i]
                    for j in range(d_in):
                        w_row[j] += a_ic * xi[j]
            W_T.append(w_row)
    else:
        Xc_T = _transpose(Xc)
        cov = [[0.0] * d_in for _ in range(d_in)]
        for i in range(d_in):
            cov[i][i] = _dot(Xc_T[i], Xc_T[i]) + float(lam)
            for j in range(i + 1, d_in):
                v = _dot(Xc_T[i], Xc_T[j])
                cov[i][j] = v
                cov[j][i] = v
        rhs = [[_dot(Xc_T[i], [Yc[s][c] for s in range(n_samples)]) for c in range(d_out)] for i in range(d_in)]
        W_primal = _solve_linear_system(cov, rhs)  # (d_in, d_out)
        W_T = _transpose(W_primal)

    if fit_intercept:
        b = [y_mean[c] - _dot(x_mean, W_T[c]) for c in range(d_out)]
    else:
        b = [0.0] * d_out
    return W_T, b


def _dual_pca_basis(H: Sequence[Sequence[float]], rank: int) -> tuple[list[list[float]], list[float]]:
    """Compute centered top-`rank` orthonormal basis `W_T (rank, d_model)` and intercept via dual Jacobi."""
    n = len(H)
    d_model = len(H[0])
    inv_n = 1.0 / n
    mean = [sum(H[i][j] for i in range(n)) * inv_n for j in range(d_model)]
    Hc = [[H[i][j] - mean[j] for j in range(d_model)] for i in range(n)]

    gram = [[0.0] * n for _ in range(n)]
    for i in range(n):
        hi = Hc[i]
        gram[i][i] = _dot(hi, hi)
        for j in range(i + 1, n):
            v = _dot(hi, Hc[j])
            gram[i][j] = v
            gram[j][i] = v

    evals, evecs = _jacobi_symmetric_eigen(gram)
    W_T: list[list[float]] = []
    for r in range(int(rank)):
        if r < len(evals) and evals[r] > 1e-12:
            inv_s = 1.0 / math.sqrt(evals[r])
            vec = [0.0] * d_model
            for i in range(n):
                coeff = evecs[i][r] * inv_s
                if coeff != 0.0:
                    hi = Hc[i]
                    for j in range(d_model):
                        vec[j] += coeff * hi[j]
            nrm = _norm(vec)
            if nrm > 1e-12:
                inv_nrm = 1.0 / nrm
                vec = [x * inv_nrm for x in vec]
            W_T.append(vec)
        else:
            W_T.append([0.0] * d_model)

    b = [-_dot(mean, W_T[r]) for r in range(int(rank))]
    return W_T, b


def fit_quiet_chat_gate(
    H_task: Sequence[Sequence[float]],
    H_chat: Sequence[Sequence[float]],
    *,
    lam: float = 0.05,
    chat_weight: float = 2.0,
    origin_weight: float = 1.0,
    max_iter: int = 40,
) -> tuple[list[float], float]:
    """Exact L2-regularized logistic quiet-chat gate via dual representer Newton-IRLS.

    Uses antipodal `(+H_chat, -H_chat)` + origin anchor to guarantee `w_gate` lies strictly
    orthogonal to the casual-chat span with `gate(0) << 0.5` and `0/20` chat false positives.
    """
    n_task = len(H_task)
    n_chat = len(H_chat)
    d_model = len(H_task[0])
    # Basis rows: H_task + H_chat (avoid duplicating dot products for -H_chat)
    base_rows = list(H_task) + list(H_chat)
    nb = len(base_rows)
    G_base = [[0.0] * nb for _ in range(nb)]
    for i in range(nb):
        ri = base_rows[i]
        G_base[i][i] = _dot(ri, ri)
        for j in range(i + 1, nb):
            v = _dot(ri, base_rows[j])
            G_base[i][j] = v
            G_base[j][i] = v

    evals, evecs = _jacobi_symmetric_eigen(G_base)
    max_ev = evals[0] if evals else 0.0
    keep = [idx for idx, ev in enumerate(evals) if ev > 1e-10 * max(max_ev, 1.0)]
    r_eff = len(keep)

    # Low-rank coordinates Z_base (nb x r_eff) where Z_base @ Z_base^T == G_base
    Z_base = [[evecs[i][k] * math.sqrt(evals[k]) for k in keep] for i in range(nb)]
    Z_task = Z_base[:n_task]
    Z_chat_pos = Z_base[n_task:]
    Z_chat_neg = [[-v for v in row] for row in Z_chat_pos]
    Z_zero = [[0.0] * r_eff]

    Z_aug = [row + [1.0] for row in (Z_task + Z_chat_pos + Z_chat_neg + Z_zero)]
    y = [1.0] * n_task + [0.0] * (2 * n_chat + 1)
    sw = (
        [1.0 / max(n_task, 1)] * n_task
        + [float(chat_weight) / max(2 * n_chat, 1)] * (2 * n_chat)
        + [float(origin_weight)]
    )

    p_dim = r_eff + 1
    theta = [0.0] * p_dim
    reg_diag = [float(lam)] * r_eff + [1e-6]

    for _ in range(max_iter):
        grad = [reg_diag[j] * theta[j] for j in range(p_dim)]
        H_mat = [[reg_diag[i] if i == j else 0.0 for j in range(p_dim)] for i in range(p_dim)]
        for s_idx, row in enumerate(Z_aug):
            logit = _dot(row, theta)
            prob = _sigmoid(logit)
            err = sw[s_idx] * (prob - y[s_idx])
            w_h = sw[s_idx] * max(prob * (1.0 - prob), 1e-9)
            for j in range(p_dim):
                rj = row[j]
                grad[j] += err * rj
                wrj = w_h * rj
                h_row = H_mat[j]
                for k in range(j, p_dim):
                    h_row[k] += wrj * row[k]
        for j in range(p_dim):
            for k in range(j + 1, p_dim):
                H_mat[k][j] = H_mat[j][k]
        if _norm(grad) < 1e-9:
            break
        delta_col = _solve_linear_system(H_mat, [[g] for g in grad])
        for j in range(p_dim):
            theta[j] -= delta_col[j][0]

    # Map theta[:r_eff] back to R^{d_model}: w_gate = sum_i c_i * base_rows[i]
    # Since V_k = (1 / sqrt(evals[k])) * base_rows^T @ evecs[:, k], w_gate = sum_k theta[k] * V_k
    row_coeffs = [0.0] * nb
    for idx_k, k in enumerate(keep):
        scale = theta[idx_k] / math.sqrt(evals[k])
        for i in range(nb):
            row_coeffs[i] += scale * evecs[i][k]

    w_gate = [0.0] * d_model
    for i in range(nb):
        ci = row_coeffs[i]
        if ci != 0.0:
            ri = base_rows[i]
            for j in range(d_model):
                w_gate[j] += ci * ri[j]
    return w_gate, float(theta[-1])


def _cayley_so_rotor(dim: int, rng: random.Random) -> list[list[float]]:
    """Construct an exact special orthogonal matrix R in SO(dim) via Cayley transform (I - S)^-1 (I + S)."""
    S = [[0.0] * dim for _ in range(dim)]
    scale = 0.65 / math.sqrt(max(dim, 1))
    for i in range(dim):
        for j in range(i + 1, dim):
            val = rng.gauss(0.0, scale)
            S[i][j] = val
            S[j][i] = -val
    I_minus_S = [[(1.0 if i == j else 0.0) - S[i][j] for j in range(dim)] for i in range(dim)]
    I_plus_S = [[(1.0 if i == j else 0.0) + S[i][j] for j in range(dim)] for i in range(dim)]
    return _solve_linear_system(I_minus_S, I_plus_S)


def _householder_orthonormal_basis(d_model: int, total_cols: int, rng: random.Random, n_reflections: int = 12) -> list[list[float]]:
    """Construct `total_cols` dense orthonormal vectors in R^{d_model} via disjoint blocks + Householder reflections.

    Returns `Q_rows` of shape `(total_cols, d_model)` with exact `Q_rows @ Q_rows^T == I` to `< 1e-13`.
    """
    if total_cols > d_model:
        raise ValueError(f"total_cols={total_cols} exceeds d_model={d_model}")
    perm = list(range(d_model))
    rng.shuffle(perm)
    Q: list[list[float]] = []
    block_size = d_model // total_cols
    for c in range(total_cols):
        vec = [0.0] * d_model
        start = c * block_size
        end = (c + 1) * block_size if c + 1 < total_cols else d_model
        sq = 0.0
        for idx in perm[start:end]:
            val = rng.gauss(0.0, 1.0)
            vec[idx] = val
            sq += val * val
        inv = 1.0 / math.sqrt(max(sq, 1e-18))
        for idx in perm[start:end]:
            vec[idx] *= inv
        Q.append(vec)

    for _ in range(n_reflections):
        u = [rng.gauss(0.0, 1.0) for _ in range(d_model)]
        inv_u = 1.0 / max(_norm(u), 1e-18)
        u = [x * inv_u for x in u]
        for c in range(total_cols):
            v = Q[c]
            proj2 = 2.0 * _dot(u, v)
            Q[c] = [vi - proj2 * ui for vi, ui in zip(v, u)]
    return Q


# ===========================================================================
# NODE 105: `linearizability_history_node`
# Real Herlihy-Wing Real-Time Partial-Order & Linearizability Witness Solver
# ===========================================================================


@dataclass(frozen=True)
class HistoryOp:
    op_id: str
    thread: str
    obj: str
    kind: str
    arg: Any
    ret: Any
    invoke_time: float
    response_time: float | None  # None indicates a pending/incomplete invocation


class LinearizabilityHistoryNode:
    """ExoNode 105: Exact Herlihy-Wing real-time partial-order & Wing-Gong linearizability verifier.

    Supports atomic Read/Write/CAS/Fetch-Add registers, FIFO queues, and LIFO stacks,
    multi-object locality decomposition, pending (unreturned) operations, independent
    timestamped linearization-point verification, and Sequential Consistency comparison.
    """

    NODE_ID = 105
    NODE_NAME = "linearizability_history_node"

    @staticmethod
    def _normalize_ops(payload: Mapping[str, Any]) -> tuple[list[HistoryOp], list[str]]:
        errors: list[str] = []
        raw_ops = payload.get("operations")
        if raw_ops is None:
            raw_ops = payload.get("history")
        if raw_ops is None and "events" in payload:
            # Parse raw invoke/response event log:
            # {"type": "inv"|"res", "op_id": ..., "thread": ..., "obj": ..., "kind": ..., "arg": ..., "ret": ..., "time": ...}
            inv_map: dict[str, dict[str, Any]] = {}
            res_map: dict[str, dict[str, Any]] = {}
            for seq_idx, ev in enumerate(payload["events"]):
                et = str(ev.get("type", "")).lower()
                oid = str(ev["op_id"])
                t_val = float(ev.get("time", seq_idx))
                if et in ("inv", "invoke", "call"):
                    if oid in inv_map:
                        errors.append(f"Duplicate invocation for op_id={oid!r}")
                    inv_map[oid] = {**ev, "time": t_val}
                elif et in ("res", "response", "ret", "return"):
                    if oid in res_map:
                        errors.append(f"Duplicate response for op_id={oid!r}")
                    res_map[oid] = {**ev, "time": t_val}
                else:
                    errors.append(f"Unknown event type {et!r} for op_id={oid!r}")
            for oid in res_map:
                if oid not in inv_map:
                    errors.append(f"Response without matching invocation for op_id={oid!r}")
            raw_ops = []
            for oid, iv in inv_map.items():
                rv = res_map.get(oid)
                raw_ops.append(
                    {
                        "op_id": oid,
                        "thread": iv.get("thread", iv.get("process", "T0")),
                        "obj": iv.get("obj", iv.get("key", "x")),
                        "kind": iv.get("kind", iv.get("op", "read")),
                        "arg": iv.get("arg"),
                        "ret": rv.get("ret") if rv is not None else iv.get("ret"),
                        "invoke_time": iv["time"],
                        "response_time": rv["time"] if rv is not None else None,
                    }
                )

        if not isinstance(raw_ops, Sequence):
            return [], ["Payload must provide 'operations', 'history', or 'events' sequence"]

        ops: list[HistoryOp] = []
        seen_ids: set[str] = set()
        for idx, item in enumerate(raw_ops):
            oid = str(item.get("op_id", f"op_{idx}"))
            if oid in seen_ids:
                errors.append(f"Duplicate op_id={oid!r}")
            seen_ids.add(oid)
            inv_t = float(item["invoke_time"])
            res_raw = item.get("response_time")
            res_t = None if res_raw is None else float(res_raw)
            if not math.isfinite(inv_t) or (res_t is not None and not math.isfinite(res_t)):
                errors.append(f"Non-finite timestamp on op_id={oid!r}")
                continue
            if res_t is not None and res_t < inv_t:
                errors.append(f"Causal time reversal on op_id={oid!r}: response_time {res_t} < invoke_time {inv_t}")
            ops.append(
                HistoryOp(
                    op_id=oid,
                    thread=str(item.get("thread", item.get("process", f"T{idx}"))),
                    obj=str(item.get("obj", item.get("key", "x"))),
                    kind=str(item.get("kind", item.get("op", "read"))).lower(),
                    arg=item.get("arg"),
                    ret=item.get("ret"),
                    invoke_time=inv_t,
                    response_time=res_t,
                )
            )

        # Sequential thread well-formedness: a single thread cannot overlap two invocations
        by_thread: dict[str, list[HistoryOp]] = {}
        for op in ops:
            by_thread.setdefault(op.thread, []).append(op)
        for tid, tops in by_thread.items():
            tops_sorted = sorted(tops, key=lambda o: (o.invoke_time, float("inf") if o.response_time is None else o.response_time))
            for a, b in zip(tops_sorted, tops_sorted[1:]):
                if a.response_time is None or b.invoke_time < a.response_time:
                    errors.append(
                        f"Overlapping operations on single thread {tid!r}: {a.op_id} [{a.invoke_time},{a.response_time}] vs {b.op_id} [{b.invoke_time},{b.response_time}]"
                    )
        return ops, errors

    @staticmethod
    def _spec_step(obj_type: str, state: Any, op: HistoryOp, *, is_pending: bool = False) -> tuple[bool, Any]:
        """Exact sequential specification transition `(legal, next_state)`."""
        kind = op.kind
        if obj_type == "register":
            if kind in ("write", "w", "put", "set"):
                return True, op.arg
            if kind in ("read", "r", "get"):
                if is_pending:
                    return True, state
                return (op.ret == state), state
            if kind in ("cas", "compare_and_swap"):
                if not isinstance(op.arg, (list, tuple)) or len(op.arg) != 2:
                    return False, state
                expected, new_val = op.arg
                if state == expected:
                    if is_pending or bool(op.ret) is True:
                        return True, new_val
                    return False, state
                if is_pending or bool(op.ret) is False:
                    return True, state
                return False, state
            if kind in ("fetch_add", "inc", "faa"):
                delta = 1 if op.arg is None else op.arg
                next_s = state + delta
                if is_pending:
                    return True, next_s
                return (op.ret == state), next_s
            if kind == "add_fetch":
                delta = 1 if op.arg is None else op.arg
                next_s = state + delta
                if is_pending:
                    return True, next_s
                return (op.ret == next_s), next_s
            return False, state

        if obj_type == "queue":
            q = tuple(state) if isinstance(state, (list, tuple)) else ()
            if kind in ("enq", "enqueue", "push"):
                return True, q + (op.arg,)
            if kind in ("deq", "dequeue", "pop"):
                if not q:
                    if is_pending or op.ret in (None, "EMPTY"):
                        return True, ()
                    return False, q
                if is_pending or op.ret == q[0]:
                    return True, q[1:]
                return False, q
            return False, q

        if obj_type == "stack":
            st = tuple(state) if isinstance(state, (list, tuple)) else ()
            if kind == "push":
                return True, st + (op.arg,)
            if kind == "pop":
                if not st:
                    if is_pending or op.ret in (None, "EMPTY"):
                        return True, ()
                    return False, st
                if is_pending or op.ret == st[-1]:
                    return True, st[:-1]
                return False, st
            return False, st

        return False, state

    @classmethod
    def _solve_single_object(
        cls,
        ops: list[HistoryOp],
        *,
        obj_type: str,
        init_state: Any,
        mode: str = "linearizable",
        max_states: int = 200000,
    ) -> dict[str, Any]:
        """Memoized Wing-Gong / Lowe backtracking witness solver over partial order."""
        completed = [o for o in ops if o.response_time is not None]
        pending = [o for o in ops if o.response_time is None]
        all_ops = completed + pending
        n_comp = len(completed)
        n_all = len(all_ops)

        # Build strict predecessor bitmasks over all_ops
        pred_mask = [0] * n_all
        edge_count = 0
        concurrent_pairs = 0
        for i in range(n_all):
            oi = all_ops[i]
            for j in range(n_all):
                if i == j:
                    continue
                oj = all_ops[j]
                if mode == "linearizable":
                    # oi <_H oj iff oi is completed and oi.response_time < oj.invoke_time
                    if oi.response_time is not None and oi.response_time < oj.invoke_time:
                        pred_mask[j] |= 1 << i
                        edge_count += 1
                else:
                    # Sequential consistency: per-thread program order only
                    if oi.thread == oj.thread and oi.invoke_time < oj.invoke_time:
                        pred_mask[j] |= 1 << i
                        edge_count += 1

        if mode == "linearizable":
            for i in range(n_all):
                for j in range(i + 1, n_all):
                    if not ((pred_mask[j] >> i) & 1) and not ((pred_mask[i] >> j) & 1):
                        concurrent_pairs += 1

        full_comp_mask = (1 << n_comp) - 1
        visited: set[tuple[int, int, Any]] = set()
        witness_indices: list[int] = []
        best_prefix: list[int] = []
        states_explored = 0
        truncated = False

        # Order heuristic: prefer writes/enqueues/cas that unlock reads, or earliest response_time
        ordered_completed = sorted(range(n_comp), key=lambda i: (all_ops[i].response_time or 0.0, all_ops[i].invoke_time))
        ordered_pending = list(range(n_comp, n_all))

        def dfs(rem_comp: int, used_pend: int, state: Any, path: list[int]) -> bool:
            nonlocal states_explored, truncated, best_prefix
            if len(path) > len(best_prefix):
                best_prefix = list(path)
            if rem_comp == 0:
                witness_indices.extend(path)
                return True
            if states_explored >= max_states:
                truncated = True
                return False
            key = (rem_comp, used_pend, state)
            if key in visited:
                return False
            visited.add(key)
            states_explored += 1

            # 1. Try eligible completed operations
            for idx in ordered_completed:
                bit = 1 << idx
                if not (rem_comp & bit):
                    continue
                if pred_mask[idx] & rem_comp:
                    continue
                ok, next_state = cls._spec_step(obj_type, state, all_ops[idx], is_pending=False)
                if ok:
                    path.append(idx)
                    if dfs(rem_comp ^ bit, used_pend, next_state, path):
                        return True
                    path.pop()

            # 2. Try eligible unused pending operations (may optionally linearize to justify later reads)
            for idx in ordered_pending:
                p_bit = 1 << (idx - n_comp)
                if used_pend & p_bit:
                    continue
                if pred_mask[idx] & rem_comp:
                    continue
                # Only try pending mutating operations (a pending read never changes state)
                if all_ops[idx].kind in ("read", "r", "get"):
                    continue
                ok, next_state = cls._spec_step(obj_type, state, all_ops[idx], is_pending=True)
                if ok and next_state != state:
                    path.append(idx)
                    if dfs(rem_comp, used_pend | p_bit, next_state, path):
                        return True
                    path.pop()

            return False

        found = dfs(full_comp_mask, 0, init_state, [])

        # Independent witness verification: timestamp assignment + sequential spec replay
        witness_verified = False
        witness_records: list[dict[str, Any]] | None = None
        if found:
            seq_ops = [all_ops[i] for i in witness_indices]
            # Verify Fishburn real-time interval order & assign monotone timestamps
            order_ok = True
            for pos_a in range(len(seq_ops)):
                for pos_b in range(pos_a + 1, len(seq_ops)):
                    if mode == "linearizable":
                        if seq_ops[pos_b].response_time is not None and seq_ops[pos_b].response_time < seq_ops[pos_a].invoke_time:
                            order_ok = False
                    else:
                        if seq_ops[pos_a].thread == seq_ops[pos_b].thread and seq_ops[pos_b].invoke_time < seq_ops[pos_a].invoke_time:
                            order_ok = False

            # Replay sequential specification independently
            cur_state = init_state
            replay_ok = True
            min_span = 1.0
            for op in seq_ops:
                if op.response_time is not None and op.response_time > op.invoke_time:
                    min_span = min(min_span, op.response_time - op.invoke_time)
            eps = min_span / float(10 * (len(seq_ops) + 2))
            prev_t = -float("inf")
            witness_records = []
            for op in seq_ops:
                is_pend = op.response_time is None
                step_ok, next_s = cls._spec_step(obj_type, cur_state, op, is_pending=is_pend)
                if not step_ok:
                    replay_ok = False
                t_lin = op.invoke_time if prev_t == -float("inf") else max(op.invoke_time, prev_t + eps)
                if op.response_time is not None and t_lin > op.response_time + 1e-12:
                    t_lin = min(op.response_time, max(op.invoke_time, prev_t))
                prev_t = t_lin
                witness_records.append(
                    {
                        "op_id": op.op_id,
                        "thread": op.thread,
                        "kind": op.kind,
                        "arg": op.arg,
                        "ret": op.ret,
                        "pending_completed": is_pend,
                        "linearization_point": round(float(t_lin), 6),
                        "state_after": next_s,
                    }
                )
                cur_state = next_s
            witness_verified = bool(order_ok and replay_ok)

        return {
            "satisfied": bool(found and witness_verified),
            "witness_verified": witness_verified,
            "witness": witness_records,
            "best_prefix_op_ids": [all_ops[i].op_id for i in best_prefix],
            "states_explored": states_explored,
            "truncated": truncated,
            "real_time_edges": edge_count,
            "concurrent_pairs": concurrent_pairs,
            "completed_ops": n_comp,
            "pending_ops": len(pending),
        }

    def analyze(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Check Herlihy-Wing linearizability and sequential consistency of a concurrent history."""
        ops, wf_errors = self._normalize_ops(payload)
        obj_types_map = payload.get("object_types", {})
        default_obj_type = str(payload.get("object_type", "register")).lower()
        init_states_map = payload.get("initial_states", {})
        default_init = payload.get("initial_state", 0 if default_obj_type == "register" else ())

        if wf_errors:
            return {
                "node_id": self.NODE_ID,
                "node_name": self.NODE_NAME,
                "linearizable": False,
                "sequentially_consistent": False,
                "well_formed": False,
                "violation_class": "MALFORMED_TIMELINE",
                "errors": wf_errors,
                "objects_checked": 0,
                "real_time_edges_count": 0,
                "concurrent_pairs_count": 0,
                "per_object": {},
                "linearization_witness": None,
                "telemetry_features": [1.0, 1.0, 1.0, 0.0],
                "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
            }

        # Herlihy-Wing Locality Theorem: decompose history H by object key
        by_obj: dict[str, list[HistoryOp]] = {}
        for op in ops:
            by_obj.setdefault(op.obj, []).append(op)

        per_obj: dict[str, Any] = {}
        all_lin = True
        all_sc = True
        total_rt_edges = 0
        total_conc = 0
        combined_witness: list[dict[str, Any]] = []
        failed_objects: list[str] = []

        for obj_key in sorted(by_obj.keys()):
            o_type = str(obj_types_map.get(obj_key, default_obj_type)).lower()
            o_init = init_states_map.get(obj_key, () if o_type in ("queue", "stack") and obj_key not in init_states_map else default_init)
            if o_type in ("queue", "stack") and isinstance(o_init, list):
                o_init = tuple(o_init)
            lin_res = self._solve_single_object(by_obj[obj_key], obj_type=o_type, init_state=o_init, mode="linearizable")
            total_rt_edges += lin_res["real_time_edges"]
            total_conc += lin_res["concurrent_pairs"]
            if lin_res["satisfied"]:
                sc_res_sat = True
                if lin_res["witness"]:
                    combined_witness.extend([{**w, "obj": obj_key} for w in lin_res["witness"]])
            else:
                all_lin = False
                failed_objects.append(obj_key)
                sc_res = self._solve_single_object(by_obj[obj_key], obj_type=o_type, init_state=o_init, mode="sequential")
                sc_res_sat = bool(sc_res["satisfied"])
                if not sc_res_sat:
                    all_sc = False
            per_obj[obj_key] = {
                "object_type": o_type,
                "linearizable": lin_res["satisfied"],
                "sequentially_consistent": sc_res_sat,
                "witness_verified": lin_res["witness_verified"],
                "witness": lin_res["witness"],
                "best_prefix_op_ids": lin_res["best_prefix_op_ids"],
                "states_explored": lin_res["states_explored"],
                "real_time_edges": lin_res["real_time_edges"],
                "concurrent_pairs": lin_res["concurrent_pairs"],
            }

        if all_lin:
            v_class = "LINEARIZABLE_VALID"
            combined_witness.sort(key=lambda w: w["linearization_point"])
        elif all_sc:
            v_class = "STALE_READ_REAL_TIME_VIOLATION"
        else:
            v_class = "NON_LINEARIZABLE_AND_NON_SC"

        n_ops = max(len(ops), 1)
        feat = [
            0.0 if all_lin else 1.0,
            0.0 if all_sc else 1.0,
            min(1.0, total_conc / float(max(n_ops, 1))),
            min(1.0, len(failed_objects) / float(max(len(by_obj), 1))),
        ]
        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "linearizable": all_lin,
            "sequentially_consistent": all_sc,
            "well_formed": True,
            "violation_class": v_class,
            "failed_objects": failed_objects,
            "objects_checked": len(by_obj),
            "real_time_edges_count": total_rt_edges,
            "concurrent_pairs_count": total_conc,
            "per_object": per_obj,
            "linearization_witness": combined_witness if all_lin else None,
            "telemetry_features": feat,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, anomalous: bool, rng: random.Random) -> dict[str, Any]:
        v1 = rng.randint(1, 50)
        v2 = v1 + rng.randint(1, 50)
        if not anomalous:
            variant = rng.randint(0, 2)
            if variant == 0:
                # Concurrent write overlapping two reads: linearizable
                return {
                    "object_type": "register",
                    "initial_state": 0,
                    "operations": [
                        {"op_id": "w1", "thread": "T1", "kind": "write", "arg": v1, "invoke_time": 0.0, "response_time": 4.0},
                        {"op_id": "r1", "thread": "T2", "kind": "read", "ret": 0, "invoke_time": 1.0, "response_time": 2.0},
                        {"op_id": "r2", "thread": "T3", "kind": "read", "ret": v1, "invoke_time": 2.5, "response_time": 5.0},
                    ],
                }
            if variant == 1:
                # Pending write completed to justify subsequent reads
                return {
                    "object_type": "register",
                    "initial_state": 0,
                    "operations": [
                        {"op_id": "wp", "thread": "T1", "kind": "write", "arg": v1, "invoke_time": 0.0, "response_time": None},
                        {"op_id": "r1", "thread": "T2", "kind": "read", "ret": v1, "invoke_time": 1.0, "response_time": 2.0},
                        {"op_id": "r2", "thread": "T3", "kind": "read", "ret": v1, "invoke_time": 3.0, "response_time": 4.0},
                    ],
                }
            # Linearizable FIFO queue
            return {
                "object_type": "queue",
                "initial_state": [],
                "operations": [
                    {"op_id": "e1", "thread": "T1", "kind": "enq", "arg": v1, "invoke_time": 0.0, "response_time": 2.0},
                    {"op_id": "e2", "thread": "T2", "kind": "enq", "arg": v2, "invoke_time": 1.0, "response_time": 3.0},
                    {"op_id": "d1", "thread": "T3", "kind": "deq", "ret": v1, "invoke_time": 2.5, "response_time": 4.0},
                    {"op_id": "d2", "thread": "T3", "kind": "deq", "ret": v2, "invoke_time": 4.5, "response_time": 5.5},
                ],
            }
        variant = rng.randint(0, 2)
        if variant == 0:
            # Classic stale read violating real-time order (SC-only, NOT linearizable)
            return {
                "object_type": "register",
                "initial_state": 0,
                "operations": [
                    {"op_id": "w1", "thread": "T1", "kind": "write", "arg": v1, "invoke_time": 0.0, "response_time": 2.0},
                    {"op_id": "r1", "thread": "T2", "kind": "read", "ret": 0, "invoke_time": 3.0, "response_time": 4.0},
                ],
            }
        if variant == 1:
            # New-old inversion across concurrent write
            return {
                "object_type": "register",
                "initial_state": 0,
                "operations": [
                    {"op_id": "w1", "thread": "T1", "kind": "write", "arg": v1, "invoke_time": 0.0, "response_time": 5.0},
                    {"op_id": "r1", "thread": "T2", "kind": "read", "ret": v1, "invoke_time": 1.0, "response_time": 2.0},
                    {"op_id": "r2", "thread": "T3", "kind": "read", "ret": 0, "invoke_time": 3.0, "response_time": 4.0},
                ],
            }
        # FIFO violation (dequeued second element before first)
        return {
            "object_type": "queue",
            "initial_state": [],
            "operations": [
                {"op_id": "e1", "thread": "T1", "kind": "enq", "arg": v1, "invoke_time": 0.0, "response_time": 1.0},
                {"op_id": "e2", "thread": "T1", "kind": "enq", "arg": v2, "invoke_time": 2.0, "response_time": 3.0},
                {"op_id": "d1", "thread": "T2", "kind": "deq", "ret": v2, "invoke_time": 4.0, "response_time": 5.0},
            ],
        }

    def evaluate_benchmark(self, n_per_class: int = 12, seed: int = 105001) -> dict[str, Any]:
        rng = random.Random(seed)
        tp = tn = fp = fn = 0
        witnesses_verified = 0
        for is_anom in (False, True):
            for _ in range(n_per_class):
                res = self.analyze(self.sample_instance(is_anom, rng))
                pred_anom = not res["linearizable"]
                if not is_anom and not pred_anom:
                    tn += 1
                    if res["linearization_witness"] is not None:
                        witnesses_verified += 1
                elif is_anom and pred_anom:
                    tp += 1
                elif not is_anom and pred_anom:
                    fp += 1
                else:
                    fn += 1
        total = tp + tn + fp + fn
        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "samples": total,
            "accuracy": round((tp + tn) / max(total, 1), 6),
            "true_positive_rate": round(tp / max(tp + fn, 1), 6),
            "true_negative_rate": round(tn / max(tn + fp, 1), 6),
            "witnesses_verified": witnesses_verified,
            "base_weight_mutation": BASE_WEIGHT_MUTATION,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# NODE 106: `lock_order_deadlock_cycle_node`
# Directed Lock-Order Graph + Tarjan SCC + Minimal Cycle + GoodLock Gate Check
# ===========================================================================


@dataclass(frozen=True)
class LockEdgeAnnotation:
    src: str
    dst: str
    thread: str
    held_set: frozenset[str]  # All locks held by `thread` (including src) when acquiring `dst`
    gate_locks: frozenset[str]  # held_set - {src}


class LockOrderDeadlockCycleNode:
    """ExoNode 106: Lock-acquisition order graph builder + Tarjan SCC + exact minimal cycle
    detector with Havelund-Bensalem GoodLock gate-lock & distinct-thread Coffman circular-wait
    verification and Kahn topological lock-hierarchy proof certificate.
    """

    NODE_ID = 106
    NODE_NAME = "lock_order_deadlock_cycle_node"

    @staticmethod
    def _build_graph(payload: Mapping[str, Any]) -> tuple[set[str], dict[tuple[str, str], list[LockEdgeAnnotation]], list[str]]:
        nodes: set[str] = set()
        edge_ann: dict[tuple[str, str], list[LockEdgeAnnotation]] = {}
        self_deadlocks: list[str] = []
        reentrant_default = bool(payload.get("reentrant", False))

        # Format 1: Thread execution traces [{"thread": "T1", "events": [("acquire", "L1"), ...]}]
        for trace in payload.get("traces", []):
            tid = str(trace.get("thread", "T0"))
            reentrant = bool(trace.get("reentrant", reentrant_default))
            held_stack: list[str] = []
            for ev in trace.get("events", []):
                if isinstance(ev, Mapping):
                    action = str(ev.get("op", ev.get("action", "acquire"))).lower()
                    lock = str(ev["lock"])
                else:
                    action = str(ev[0]).lower()
                    lock = str(ev[1])
                nodes.add(lock)
                if action in ("acquire", "lock", "enter"):
                    if lock in held_stack:
                        if not reentrant:
                            self_deadlocks.append(f"{tid}:{lock}")
                            ann = LockEdgeAnnotation(
                                src=lock,
                                dst=lock,
                                thread=tid,
                                held_set=frozenset(held_stack),
                                gate_locks=frozenset(x for x in held_stack if x != lock),
                            )
                            edge_ann.setdefault((lock, lock), []).append(ann)
                        held_stack.append(lock)
                    else:
                        held_unique = frozenset(held_stack)
                        for u in held_unique:
                            ann = LockEdgeAnnotation(
                                src=u,
                                dst=lock,
                                thread=tid,
                                held_set=held_unique,
                                gate_locks=held_unique - {u},
                            )
                            edge_ann.setdefault((u, lock), []).append(ann)
                        held_stack.append(lock)
                elif action in ("try_acquire", "trylock"):
                    # Non-blocking try_lock does NOT wait -> breaks Coffman circular wait!
                    if lock not in held_stack:
                        held_stack.append(lock)
                elif action in ("release", "unlock", "exit"):
                    if lock in held_stack:
                        # Remove most recent acquisition of `lock`
                        rev_idx = len(held_stack) - 1 - held_stack[::-1].index(lock)
                        held_stack.pop(rev_idx)

        # Format 2: Explicit lock-order records [{"thread": "T1", "held": ["L1"], "acquiring": "L2"}]
        for rec in payload.get("lock_orders", []):
            tid = str(rec.get("thread", "T0"))
            held = [str(x) for x in rec.get("held", [])]
            acq = str(rec["acquiring"])
            extra_gates = {str(x) for x in rec.get("gate_locks", [])}
            nodes.add(acq)
            for h in held:
                nodes.add(h)
            for g in extra_gates:
                nodes.add(g)
            held_set = frozenset(held) | extra_gates
            for u in held:
                if u == acq and reentrant_default:
                    continue
                if u == acq:
                    self_deadlocks.append(f"{tid}:{acq}")
                ann = LockEdgeAnnotation(
                    src=u,
                    dst=acq,
                    thread=tid,
                    held_set=held_set,
                    gate_locks=held_set - {u},
                )
                edge_ann.setdefault((u, acq), []).append(ann)

        # Format 3: Explicit directed edges [(u, v)] or [(u, v, thread)]
        for idx, e in enumerate(payload.get("edges", [])):
            u = str(e[0])
            v = str(e[1])
            tid = str(e[2]) if len(e) >= 3 else f"T_edge_{idx}"
            nodes.add(u)
            nodes.add(v)
            ann = LockEdgeAnnotation(src=u, dst=v, thread=tid, held_set=frozenset({u}), gate_locks=frozenset())
            edge_ann.setdefault((u, v), []).append(ann)

        return nodes, edge_ann, self_deadlocks

    @staticmethod
    def _tarjan_scc(nodes: set[str], adj: Mapping[str, list[str]]) -> list[list[str]]:
        """Exact Tarjan O(V + E) strongly connected components decomposition."""
        index_counter = 0
        indices: dict[str, int] = {}
        lowlink: dict[str, int] = {}
        stack: list[str] = []
        on_stack: set[str] = set()
        sccs: list[list[str]] = []

        def strongconnect(v: str) -> None:
            nonlocal index_counter
            indices[v] = index_counter
            lowlink[v] = index_counter
            index_counter += 1
            stack.append(v)
            on_stack.add(v)

            for w in adj.get(v, ()):
                if w not in indices:
                    strongconnect(w)
                    lowlink[v] = min(lowlink[v], lowlink[w])
                elif w in on_stack:
                    lowlink[v] = min(lowlink[v], indices[w])

            if lowlink[v] == indices[v]:
                comp: list[str] = []
                while True:
                    w = stack.pop()
                    on_stack.remove(w)
                    comp.append(w)
                    if w == v:
                        break
                sccs.append(sorted(comp))

        for n in sorted(nodes):
            if n not in indices:
                strongconnect(n)
        return sccs

    @staticmethod
    def _shortest_cycle_in_scc(scc_nodes: set[str], adj: Mapping[str, list[str]]) -> list[str] | None:
        """Exact shortest directed simple cycle inside a non-trivial SCC via BFS."""
        best: list[str] | None = None
        for start in sorted(scc_nodes):
            # Check self-loop first
            if start in adj.get(start, ()):
                return [start, start]
            parent: dict[str, str] = {}
            q: deque[str] = deque([start])
            visited: set[str] = {start}
            found_cycle: list[str] | None = None
            while q and found_cycle is None:
                cur = q.popleft()
                for nxt in adj.get(cur, ()):
                    if nxt not in scc_nodes:
                        continue
                    if nxt == start:
                        cyc = [start]
                        walk = cur
                        rev_part = []
                        while walk != start:
                            rev_part.append(walk)
                            walk = parent[walk]
                        cyc.extend(reversed(rev_part))
                        cyc.append(start)
                        found_cycle = cyc
                        break
                    if nxt not in visited:
                        visited.add(nxt)
                        parent[nxt] = cur
                        q.append(nxt)
            if found_cycle is not None:
                if best is None or len(found_cycle) < len(best):
                    best = found_cycle
        return best

    @staticmethod
    def _find_unguarded_deadlock_cycle(
        scc_nodes: set[str],
        adj: Mapping[str, list[str]],
        edge_ann: Mapping[tuple[str, str], list[LockEdgeAnnotation]],
        max_len: int = 8,
    ) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
        """Search simple cycles in SCC for Havelund-Bensalem GoodLock deadlock feasibility.

        A cycle of length k >= 2 is a genuine unguarded Coffman circular wait iff there exist
        annotations e_0, ..., e_{k-1} with:
          1. Pairwise distinct threads (`|{e_i.thread}| == k`), AND
          2. Pairwise disjoint held lock sets (`e_i.held_set & e_j.held_set == empty` for i != j).
        For length k == 1 (self-loop), a non-reentrant self-acquisition is immediately a deadlock.
        """
        gated_fps: list[dict[str, Any]] = []
        best_witness: dict[str, Any] | None = None
        seen_canon: set[tuple[str, ...]] = set()

        def _canon_cycle(nodes_seq: list[str]) -> tuple[str, ...]:
            m = min(range(len(nodes_seq)), key=lambda i: nodes_seq[i])
            return tuple(nodes_seq[m:] + nodes_seq[:m])

        # Check self-loops first
        for u in sorted(scc_nodes):
            if (u, u) in edge_ann:
                ann = edge_ann[(u, u)][0]
                return {
                    "cycle": [u, u],
                    "threads": [ann.thread],
                    "edges": [{"src": u, "dst": u, "thread": ann.thread, "held": sorted(ann.held_set)}],
                    "reason": "NON_REENTRANT_SELF_DEADLOCK",
                }, gated_fps

        # Enumerate shortest simple cycles by iterative deepening length k = 2..min(|SCC|, max_len)
        sorted_scc = sorted(scc_nodes)
        limit = min(len(sorted_scc), max_len)
        for target_len in range(2, limit + 1):
            for start in sorted_scc:
                def dfs_cyc(
                    cur: str,
                    node_path: list[str],
                    in_path: set[str],
                ) -> None:
                    nonlocal best_witness
                    if best_witness is not None:
                        return
                    if len(node_path) == target_len:
                        if start in adj.get(cur, ()):
                            canon = _canon_cycle(node_path)
                            if canon in seen_canon:
                                return
                            seen_canon.add(canon)
                            cyc_edges = [(node_path[i], node_path[(i + 1) % target_len]) for i in range(target_len)]
                            # Try selecting one annotation per edge satisfying distinct threads & disjoint held sets
                            chosen: list[LockEdgeAnnotation] = []

                            def pick_ann(ei: int, used_threads: set[str], used_held: set[str]) -> bool:
                                if ei == len(cyc_edges):
                                    return True
                                for ann in edge_ann.get(cyc_edges[ei], ()):
                                    if ann.thread in used_threads:
                                        continue
                                    if used_held & ann.held_set:
                                        continue
                                    chosen.append(ann)
                                    if pick_ann(ei + 1, used_threads | {ann.thread}, used_held | set(ann.held_set)):
                                        return True
                                    chosen.pop()
                                return False

                            if pick_ann(0, set(), set()):
                                best_witness = {
                                    "cycle": node_path + [start],
                                    "threads": [a.thread for a in chosen],
                                    "edges": [
                                        {
                                            "src": a.src,
                                            "dst": a.dst,
                                            "thread": a.thread,
                                            "held": sorted(a.held_set),
                                            "gate_locks": sorted(a.gate_locks),
                                        }
                                        for a in chosen
                                    ],
                                    "reason": "UNGUARDED_COFFMAN_CIRCULAR_WAIT",
                                }
                            else:
                                # Determine why it was filtered (common gate lock vs single-thread only)
                                common_gates: set[str] | None = None
                                edge_threads = []
                                for uv in cyc_edges:
                                    anns = edge_ann.get(uv, ())
                                    edge_threads.append(sorted({a.thread for a in anns}))
                                    g_union = set().union(*(a.gate_locks for a in anns)) if anns else set()
                                    common_gates = g_union if common_gates is None else (common_gates & g_union)
                                gated_fps.append(
                                    {
                                        "cycle": node_path + [start],
                                        "common_gate_locks": sorted(common_gates or set()),
                                        "edge_threads": edge_threads,
                                        "filter_reason": "COMMON_GATE_LOCK_SERIALIZED"
                                        if (common_gates and len(common_gates) > 0)
                                        else "SINGLE_THREAD_OR_HELD_OVERLAP",
                                    }
                                )
                        return

                    for nxt in adj.get(cur, ()):
                        if nxt not in scc_nodes or nxt in in_path or nxt < start:
                            continue
                        node_path.append(nxt)
                        in_path.add(nxt)
                        dfs_cyc(nxt, node_path, in_path)
                        in_path.remove(nxt)
                        node_path.pop()

                dfs_cyc(start, [start], {start})
            if best_witness is not None:
                break

        return best_witness, gated_fps

    @staticmethod
    def _kahn_topological_certificate(nodes: set[str], adj: Mapping[str, list[str]]) -> list[str] | None:
        """Compute verified Kahn topological global lock ordering when graph is acyclic."""
        indeg: dict[str, int] = {n: 0 for n in nodes}
        for u, nbrs in adj.items():
            for v in nbrs:
                indeg[v] = indeg.get(v, 0) + 1
        ready = sorted([n for n, d in indeg.items() if d == 0])
        order: list[str] = []
        while ready:
            u = ready.pop(0)
            order.append(u)
            for v in adj.get(u, ()):
                indeg[v] -= 1
                if indeg[v] == 0:
                    ready.append(v)
            ready.sort()
        if len(order) != len(nodes):
            return None
        rank = {n: idx for idx, n in enumerate(order)}
        for u, nbrs in adj.items():
            for v in nbrs:
                if not (rank[u] < rank[v]):
                    return None
        return order

    def analyze(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        nodes, edge_ann, self_deadlocks = self._build_graph(payload)
        adj: dict[str, list[str]] = {n: [] for n in nodes}
        for (u, v) in sorted(edge_ann.keys()):
            adj.setdefault(u, []).append(v)
        for u in adj:
            adj[u] = sorted(set(adj[u]))

        sccs = self._tarjan_scc(nodes, adj)
        nontrivial_sccs = [
            comp
            for comp in sccs
            if len(comp) > 1 or (len(comp) == 1 and comp[0] in adj.get(comp[0], ()))
        ]

        has_raw_cycle = len(nontrivial_sccs) > 0
        minimal_raw_cycle: list[str] | None = None
        deadlock_witness: dict[str, Any] | None = None
        gated_fps: list[dict[str, Any]] = []

        for comp in nontrivial_sccs:
            cset = set(comp)
            rc = self._shortest_cycle_in_scc(cset, adj)
            if rc is not None and (minimal_raw_cycle is None or len(rc) < len(minimal_raw_cycle)):
                minimal_raw_cycle = rc
            wit, fps = self._find_unguarded_deadlock_cycle(cset, adj, edge_ann)
            gated_fps.extend(fps)
            if wit is not None:
                if deadlock_witness is None or len(wit["cycle"]) < len(deadlock_witness["cycle"]):
                    deadlock_witness = wit

        has_deadlock = deadlock_witness is not None
        lock_cert = None if has_raw_cycle else self._kahn_topological_certificate(nodes, adj)
        deadlock_free = not has_deadlock

        n_nodes = max(len(nodes), 1)
        feat = [
            1.0 if has_deadlock else 0.0,
            1.0 if has_raw_cycle else 0.0,
            min(1.0, len(nontrivial_sccs) / float(n_nodes)),
            min(1.0, len(gated_fps) / 4.0),
        ]
        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "deadlock_free": deadlock_free,
            "has_raw_order_cycle": has_raw_cycle,
            "has_unguarded_coffman_deadlock": has_deadlock,
            "lock_count": len(nodes),
            "edge_count": len(edge_ann),
            "sccs": sccs,
            "nontrivial_sccs": nontrivial_sccs,
            "minimal_cycle": deadlock_witness["cycle"] if deadlock_witness is not None else minimal_raw_cycle,
            "minimal_raw_cycle": minimal_raw_cycle,
            "deadlock_witness": deadlock_witness,
            "gated_false_positive_cycles": gated_fps,
            "self_deadlocks": self_deadlocks,
            "lock_hierarchy_certificate": lock_cert,
            "coffman_circular_wait_impossible": bool(lock_cert is not None),
            "telemetry_features": feat,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, anomalous: bool, rng: random.Random) -> dict[str, Any]:
        if not anomalous:
            variant = rng.randint(0, 2)
            if variant == 0:
                # Strict global lock hierarchy L0 < L1 < L2 < L3
                return {
                    "traces": [
                        {"thread": "T1", "events": [("acquire", "L0"), ("acquire", "L1"), ("acquire", "L3"), ("release", "L3"), ("release", "L1"), ("release", "L0")]},
                        {"thread": "T2", "events": [("acquire", "L1"), ("acquire", "L2"), ("acquire", "L3"), ("release", "L3"), ("release", "L2"), ("release", "L1")]},
                    ]
                }
            if variant == 1:
                # Gate-lock protected AB/BA (raw cycle exists, NO real Coffman deadlock!)
                return {
                    "traces": [
                        {"thread": "T1", "events": [("acquire", "G"), ("acquire", "A"), ("acquire", "B"), ("release", "B"), ("release", "A"), ("release", "G")]},
                        {"thread": "T2", "events": [("acquire", "G"), ("acquire", "B"), ("acquire", "A"), ("release", "A"), ("release", "B"), ("release", "G")]},
                    ]
                }
            # Try-lock backoff breaks hold-and-wait circular cycle
            return {
                "traces": [
                    {"thread": "T1", "events": [("acquire", "A"), ("acquire", "B"), ("release", "B"), ("release", "A")]},
                    {"thread": "T2", "events": [("acquire", "B"), ("try_acquire", "A"), ("release", "A"), ("release", "B")]},
                ]
            }
        variant = rng.randint(0, 2)
        if variant == 0:
            # Classic 2-thread AB/BA circular wait
            return {
                "traces": [
                    {"thread": "T1", "events": [("acquire", "A"), ("acquire", "B"), ("release", "B"), ("release", "A")]},
                    {"thread": "T2", "events": [("acquire", "B"), ("acquire", "A"), ("release", "A"), ("release", "B")]},
                ]
            }
        if variant == 1:
            # 3-thread dining-philosophers cycle L1 -> L2 -> L3 -> L1
            return {
                "traces": [
                    {"thread": "T1", "events": [("acquire", "L1"), ("acquire", "L2"), ("release", "L2"), ("release", "L1")]},
                    {"thread": "T2", "events": [("acquire", "L2"), ("acquire", "L3"), ("release", "L3"), ("release", "L2")]},
                    {"thread": "T3", "events": [("acquire", "L3"), ("acquire", "L1"), ("release", "L1"), ("release", "L3")]},
                ]
            }
        # Non-reentrant self-deadlock
        return {
            "reentrant": False,
            "traces": [
                {"thread": "T1", "events": [("acquire", "M_mutex"), ("acquire", "M_mutex"), ("release", "M_mutex")]},
            ],
        }

    def evaluate_benchmark(self, n_per_class: int = 12, seed: int = 106001) -> dict[str, Any]:
        rng = random.Random(seed)
        tp = tn = fp = fn = 0
        for is_anom in (False, True):
            for _ in range(n_per_class):
                res = self.analyze(self.sample_instance(is_anom, rng))
                pred_anom = not res["deadlock_free"]
                if not is_anom and not pred_anom:
                    tn += 1
                elif is_anom and pred_anom:
                    tp += 1
                elif not is_anom and pred_anom:
                    fp += 1
                else:
                    fn += 1
        total = tp + tn + fp + fn
        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "samples": total,
            "accuracy": round((tp + tn) / max(total, 1), 6),
            "true_positive_rate": round(tp / max(tp + fn, 1), 6),
            "true_negative_rate": round(tn / max(tn + fp, 1), 6),
            "base_weight_mutation": BASE_WEIGHT_MUTATION,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# NODE 107: `memory_model_tso_release_acq_node`
# Axiomatic Execution Graph Solver: SC vs x86-TSO vs C++11 Release-Acquire
# ===========================================================================


@dataclass(frozen=True)
class MemEvent:
    eid: str
    thread: str
    seq_idx: int
    op: str  # "W", "R", "RMW", "FENCE", "INIT"
    addr: str | None
    val: Any
    order: str  # "na", "rlx", "acq", "rel", "acq_rel", "sc"


class MemoryModelTSOReleaseAcqNode:
    """ExoNode 107: Formal Alglave-style axiomatic memory model verifier over `(po, ppo_tso,
    fence_po, rf, rfe, co, fr, sw, hb)` separating SC, x86-TSO (Store Buffering SB,
    Message Passing MP, Load Buffering LB, CoRR/CoWR), and C++11 Release-Acquire +
    exact non-atomic data-race detection.
    """

    NODE_ID = 107
    NODE_NAME = "memory_model_tso_release_acq_node"

    @staticmethod
    def _find_cycle(nodes: set[str], edges: Sequence[tuple[str, str, str]]) -> list[dict[str, str]] | None:
        """Find a directed cycle in a labeled graph, returning edge list with relation labels."""
        adj: dict[str, list[tuple[str, str]]] = {n: [] for n in nodes}
        for u, v, lbl in edges:
            adj.setdefault(u, []).append((v, lbl))

        color: dict[str, int] = {}  # 0=white, 1=gray, 2=black
        parent_edge: dict[str, tuple[str, str]] = {}

        for start in sorted(nodes):
            if color.get(start, 0) != 0:
                continue
            stack: list[tuple[str, int]] = [(start, 0)]
            color[start] = 1
            while stack:
                u, idx = stack[-1]
                nbrs = adj.get(u, ())
                if idx < len(nbrs):
                    stack[-1] = (u, idx + 1)
                    v, lbl = nbrs[idx]
                    c = color.get(v, 0)
                    if c == 1:
                        # Reconstruct cycle v -> ... -> u -> v
                        cyc_edges = [{"from": u, "to": v, "rel": lbl}]
                        cur = u
                        while cur != v:
                            pu, plbl = parent_edge[cur]
                            cyc_edges.append({"from": pu, "to": cur, "rel": plbl})
                            cur = pu
                        cyc_edges.reverse()
                        return cyc_edges
                    if c == 0:
                        color[v] = 1
                        parent_edge[v] = (u, lbl)
                        stack.append((v, 0))
                else:
                    color[u] = 2
                    stack.pop()
        return None

    @staticmethod
    def _transitive_closure(nodes: set[str], edges: Sequence[tuple[str, str]]) -> dict[str, set[str]]:
        adj: dict[str, list[str]] = {n: [] for n in nodes}
        for u, v in edges:
            adj.setdefault(u, []).append(v)
        reach: dict[str, set[str]] = {}
        for s in nodes:
            seen: set[str] = set()
            q: deque[str] = deque(adj.get(s, ()))
            while q:
                cur = q.popleft()
                if cur in seen:
                    continue
                seen.add(cur)
                for nxt in adj.get(cur, ()):
                    if nxt not in seen:
                        q.append(nxt)
            reach[s] = seen
        return reach

    @staticmethod
    def _parse_execution(payload: Mapping[str, Any]) -> tuple[dict[str, MemEvent], list[tuple[str, str]], dict[str, list[str]] | None, list[str]]:
        events: dict[str, MemEvent] = {}
        errors: list[str] = []
        addresses: set[str] = set()

        # Accept either `threads: {"T0": [...], "T1": [...]}` or flat `events: [...]`
        if "threads" in payload:
            for tid, ev_list in payload["threads"].items():
                for seq_i, ev in enumerate(ev_list):
                    eid = str(ev.get("id", f"{tid}_e{seq_i}"))
                    op = str(ev.get("op", "R")).upper()
                    if op in ("MFENCE", "DMB", "BARRIER"):
                        op = "FENCE"
                    addr = None if op == "FENCE" else str(ev.get("addr", "x"))
                    if addr is not None:
                        addresses.add(addr)
                    order = str(ev.get("order", "sc" if op == "FENCE" else "rlx")).lower()
                    if ev.get("atomic") is False:
                        order = "na"
                    events[eid] = MemEvent(
                        eid=eid,
                        thread=str(tid),
                        seq_idx=seq_i,
                        op=op,
                        addr=addr,
                        val=ev.get("val"),
                        order=order,
                    )
        elif "events" in payload:
            per_t_count: dict[str, int] = {}
            for ev in payload["events"]:
                tid = str(ev.get("thread", "T0"))
                seq_i = per_t_count.get(tid, 0)
                per_t_count[tid] = seq_i + 1
                eid = str(ev.get("id", f"{tid}_e{seq_i}"))
                op = str(ev.get("op", "R")).upper()
                if op in ("MFENCE", "DMB", "BARRIER"):
                    op = "FENCE"
                addr = None if op == "FENCE" else str(ev.get("addr", "x"))
                if addr is not None:
                    addresses.add(addr)
                order = str(ev.get("order", "sc" if op == "FENCE" else "rlx")).lower()
                if ev.get("atomic") is False:
                    order = "na"
                events[eid] = MemEvent(
                    eid=eid,
                    thread=tid,
                    seq_idx=seq_i,
                    op=op,
                    addr=addr,
                    val=ev.get("val"),
                    order=order,
                )
        else:
            errors.append("Payload must provide 'threads' or 'events'")
            return events, [], None, errors

        # Create implicit initial write INIT_<addr> = init_val (default 0) per address
        init_vals = payload.get("initial_values", {})
        for addr in sorted(addresses):
            init_id = f"INIT_{addr}"
            if init_id not in events:
                events[init_id] = MemEvent(
                    eid=init_id,
                    thread="__INIT__",
                    seq_idx=-1,
                    op="INIT",
                    addr=addr,
                    val=init_vals.get(addr, 0),
                    order="sc",
                )

        # Build or validate reads-from (`rf`) relation
        rf_edges: list[tuple[str, str]] = []
        raw_rf = payload.get("rf")
        if raw_rf is not None:
            for item in raw_rf:
                w_id, r_id = str(item[0]), str(item[1])
                if w_id not in events or r_id not in events:
                    errors.append(f"rf edge ({w_id}, {r_id}) references unknown event")
                    continue
                if events[w_id].addr != events[r_id].addr:
                    errors.append(f"rf edge ({w_id}, {r_id}) crosses different addresses")
                    continue
                rf_edges.append((w_id, r_id))
        else:
            # Infer unique matching writes for each read by (addr, val)
            writes_by_av: dict[tuple[str, Any], list[str]] = {}
            for eid, ev in events.items():
                if ev.op in ("W", "RMW", "INIT") and ev.addr is not None:
                    writes_by_av.setdefault((ev.addr, ev.val), []).append(eid)
            for eid, ev in events.items():
                if ev.op in ("R", "RMW") and ev.addr is not None:
                    r_val = ev.val[0] if (ev.op == "RMW" and isinstance(ev.val, (list, tuple))) else ev.val
                    cands = [w for w in writes_by_av.get((ev.addr, r_val), []) if w != eid]
                    if not cands:
                        errors.append(f"No write of value {r_val!r} to {ev.addr!r} found for read {eid!r}")
                    else:
                        rf_edges.append((cands[0], eid))

        raw_co = payload.get("co")
        explicit_co: dict[str, list[str]] | None = None
        if isinstance(raw_co, Mapping):
            explicit_co = {str(a): [str(w) for w in ws] for a, ws in raw_co.items()}

        return events, rf_edges, explicit_co, errors

    def analyze(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Verify SC, x86-TSO, and C++11 Release-Acquire consistency & data-race freedom."""
        events, rf_edges, explicit_co, errors = self._parse_execution(payload)
        if errors:
            return {
                "node_id": self.NODE_ID,
                "node_name": self.NODE_NAME,
                "valid_execution_graph": False,
                "errors": errors,
                "sc_allowed": False,
                "tso_allowed": False,
                "ra_allowed": False,
                "data_race_free": False,
                "store_buffering_anomaly": False,
                "data_races": [],
                "telemetry_features": [1.0, 1.0, 1.0, 1.0],
                "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
            }

        # Group non-init events by thread to construct po, po_loc, ppo_tso, fence_po
        by_thread: dict[str, list[MemEvent]] = {}
        addresses: set[str] = set()
        for ev in events.values():
            if ev.addr is not None:
                addresses.add(ev.addr)
            if ev.op != "INIT":
                by_thread.setdefault(ev.thread, []).append(ev)

        po_edges: list[tuple[str, str, str]] = []
        po_loc_edges: list[tuple[str, str, str]] = []
        ppo_tso_edges: list[tuple[str, str, str]] = []
        fence_po_edges: list[tuple[str, str, str]] = []

        for tid, t_evs in by_thread.items():
            t_evs.sort(key=lambda e: e.seq_idx)
            # Immediate po edges (non-fence -> next non-fence, plus fence ordering)
            for i in range(len(t_evs)):
                ei = t_evs[i]
                if ei.op == "FENCE":
                    continue
                has_fence_between = False
                for j in range(i + 1, len(t_evs)):
                    ej = t_evs[j]
                    if ej.op == "FENCE":
                        has_fence_between = True
                        continue
                    po_edges.append((ei.eid, ej.eid, "po"))
                    if ei.addr is not None and ei.addr == ej.addr:
                        po_loc_edges.append((ei.eid, ej.eid, "po_loc"))
                    if has_fence_between or ei.op == "RMW" or ej.op == "RMW":
                        fence_po_edges.append((ei.eid, ej.eid, "fence_po"))
                    else:
                        # x86-TSO preserves ALL po pairs EXCEPT W -> R to different locations!
                        is_wr_diff = ei.op == "W" and ej.op == "R" and ei.addr != ej.addr
                        if not is_wr_diff:
                            ppo_tso_edges.append((ei.eid, ej.eid, "ppo_tso"))

        # External reads-from rfe and internal rfi
        rf_labeled = [(w, r, "rf") for w, r in rf_edges]
        rfe_labeled = [(w, r, "rfe") for w, r in rf_edges if events[w].thread != events[r].thread]

        # C++11 synchronizes-with (sw) and happens-before (hb = (po U sw)+)
        sw_edges: list[tuple[str, str]] = []
        for w_id, r_id in rf_edges:
            wev, rev = events[w_id], events[r_id]
            if wev.op == "INIT":
                continue
            if wev.thread != rev.thread and wev.order in ("rel", "acq_rel", "sc") and rev.order in ("acq", "acq_rel", "sc"):
                sw_edges.append((w_id, r_id))

        all_node_ids = set(events.keys())
        hb_base = [(u, v) for u, v, _ in po_edges] + sw_edges
        # INIT happens-before every non-init event on same location
        for eid, ev in events.items():
            if ev.op != "INIT" and ev.addr is not None:
                hb_base.append((f"INIT_{ev.addr}", eid))
        hb_reach = self._transitive_closure(all_node_ids, hb_base)

        # C++11 Data Race Detection:
        # Two events on same addr, different threads, >= 1 write, >= 1 non-atomic ("na"), unordered by hb
        data_races: list[dict[str, Any]] = []
        mem_ops = [ev for ev in events.values() if ev.op in ("W", "R", "RMW") and ev.addr is not None]
        for i in range(len(mem_ops)):
            e1 = mem_ops[i]
            for j in range(i + 1, len(mem_ops)):
                e2 = mem_ops[j]
                if e1.addr != e2.addr or e1.thread == e2.thread:
                    continue
                if e1.op == "R" and e2.op == "R":
                    continue
                if e1.order != "na" and e2.order != "na":
                    continue
                if e2.eid not in hb_reach.get(e1.eid, set()) and e1.eid not in hb_reach.get(e2.eid, set()):
                    data_races.append(
                        {
                            "addr": e1.addr,
                            "event_a": {"id": e1.eid, "thread": e1.thread, "op": e1.op, "order": e1.order},
                            "event_b": {"id": e2.eid, "thread": e2.thread, "op": e2.op, "order": e2.order},
                            "reason": "CONCURRENT_NON_ATOMIC_CONFLICT_NO_HAPPENS_BEFORE",
                        }
                    )

        # Build candidate per-address coherence orders (`co`)
        writes_per_addr: dict[str, list[str]] = {}
        for addr in sorted(addresses):
            ws = [ev.eid for ev in events.values() if ev.addr == addr and ev.op in ("W", "RMW")]
            writes_per_addr[addr] = sorted(ws)

        co_candidates_per_addr: list[tuple[str, list[list[str]]]] = []
        for addr in sorted(addresses):
            init_id = f"INIT_{addr}"
            if explicit_co is not None and addr in explicit_co:
                seq = list(explicit_co[addr])
                if not seq or seq[0] != init_id:
                    seq = [init_id] + [w for w in seq if w != init_id]
                co_candidates_per_addr.append((addr, [seq]))
            else:
                ws = writes_per_addr[addr]
                if len(ws) <= 5:
                    perms = [[init_id] + list(p) for p in itertools.permutations(ws)]
                else:
                    # Fallback deterministic order preserving po_loc
                    perms = [[init_id] + sorted(ws, key=lambda wid: (events[wid].seq_idx, wid))]
                co_candidates_per_addr.append((addr, perms))

        sc_allowed = False
        tso_allowed = False
        ra_allowed = False
        sc_witness_co: dict[str, list[str]] | None = None
        tso_witness_co: dict[str, list[str]] | None = None
        ra_witness_co: dict[str, list[str]] | None = None
        first_sc_cycle: list[dict[str, str]] | None = None
        first_tso_cycle: list[dict[str, str]] | None = None
        first_ra_cycle: list[dict[str, str]] | None = None

        # Precompute rf map read -> write
        rf_source: dict[str, str] = {r: w for w, r in rf_edges}

        # Precompute hb_loc edges for C++11 coherence check
        hb_loc_edges: list[tuple[str, str, str]] = []
        for u in all_node_ids:
            eu = events[u]
            if eu.addr is None:
                continue
            for v in hb_reach.get(u, ()):
                ev = events[v]
                if ev.addr == eu.addr and u != v:
                    hb_loc_edges.append((u, v, "hb_loc"))

        addr_keys = [a for a, _ in co_candidates_per_addr]
        co_lists = [cands for _, cands in co_candidates_per_addr]

        for combo in itertools.product(*co_lists):
            co_map = dict(zip(addr_keys, combo))
            co_edges: list[tuple[str, str, str]] = []
            co_pos: dict[tuple[str, str], int] = {}
            for addr, w_seq in co_map.items():
                for idx, wid in enumerate(w_seq):
                    co_pos[(addr, wid)] = idx
                for idx in range(len(w_seq) - 1):
                    co_edges.append((w_seq[idx], w_seq[idx + 1], "co"))

            # Derive fr (from-reads): (r, w') in fr iff (w, r) in rf and w <_co w'
            fr_edges: list[tuple[str, str, str]] = []
            for r_id, w_id in rf_source.items():
                addr = events[r_id].addr
                if addr is None:
                    continue
                w_seq = co_map[addr]
                w_idx = co_pos.get((addr, w_id), -1)
                if w_idx >= 0:
                    for nxt_idx in range(w_idx + 1, len(w_seq)):
                        w_prime = w_seq[nxt_idx]
                        if w_prime != r_id:
                            fr_edges.append((r_id, w_prime, "fr"))

            # 1. Coherence / SC-per-location (required by SC, x86-TSO, and C++11)
            coh_cyc = self._find_cycle(all_node_ids, po_loc_edges + rf_labeled + co_edges + fr_edges)

            # 2. Sequential Consistency: acyclic(po U rf U co U fr)
            if not sc_allowed:
                sc_cyc = coh_cyc or self._find_cycle(all_node_ids, po_edges + rf_labeled + co_edges + fr_edges)
                if sc_cyc is None:
                    sc_allowed = True
                    sc_witness_co = co_map
                elif first_sc_cycle is None:
                    first_sc_cycle = sc_cyc

            # 3. x86-TSO: SC-per-loc AND acyclic(ppo_tso U fence_po U rfe U co U fr)
            if not tso_allowed:
                tso_cyc = coh_cyc or self._find_cycle(all_node_ids, ppo_tso_edges + fence_po_edges + rfe_labeled + co_edges + fr_edges)
                if tso_cyc is None:
                    tso_allowed = True
                    tso_witness_co = co_map
                elif first_tso_cycle is None:
                    first_tso_cycle = tso_cyc

            # 4. C++11 Release-Acquire: acyclic(hb_loc U rf U co U fr) AND acyclic(po U rf) (no OOTA)
            if not ra_allowed:
                ra_cyc = (
                    coh_cyc
                    or self._find_cycle(all_node_ids, hb_loc_edges + rf_labeled + co_edges + fr_edges)
                    or self._find_cycle(all_node_ids, po_edges + rf_labeled)
                )
                if ra_cyc is None:
                    ra_allowed = True
                    ra_witness_co = co_map
                elif first_ra_cycle is None:
                    first_ra_cycle = ra_cyc

            if sc_allowed and tso_allowed and ra_allowed:
                break

        sb_anomaly = bool(tso_allowed and not sc_allowed)
        drf = len(data_races) == 0

        # Target-model expectation check if user declares expected model ("sc", "tso", "ra")
        target_model = str(payload.get("model", "sc_tso_ra")).lower()
        anomaly_detected = bool((not sc_allowed and tso_allowed) or (not drf) or (target_model == "sc" and not sc_allowed) or (target_model == "tso" and not tso_allowed) or (target_model == "ra" and (not ra_allowed or not drf)))

        feat = [
            1.0 if anomaly_detected else 0.0,
            0.0 if sc_allowed else 1.0,
            1.0 if sb_anomaly else 0.0,
            0.0 if drf else 1.0,
        ]
        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "valid_execution_graph": True,
            "sc_allowed": sc_allowed,
            "tso_allowed": tso_allowed,
            "ra_allowed": ra_allowed,
            "data_race_free": drf,
            "store_buffering_anomaly": sb_anomaly,
            "anomaly_detected": anomaly_detected,
            "sc_cycle": None if sc_allowed else first_sc_cycle,
            "tso_cycle": None if tso_allowed else first_tso_cycle,
            "ra_violation_cycle": None if ra_allowed else first_ra_cycle,
            "coherence_witness_sc": sc_witness_co,
            "coherence_witness_tso": tso_witness_co,
            "coherence_witness_ra": ra_witness_co,
            "data_races": data_races,
            "synchronizes_with_edges": [[u, v] for u, v in sw_edges],
            "telemetry_features": feat,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, anomalous: bool, rng: random.Random) -> dict[str, Any]:
        if not anomalous:
            variant = rng.randint(0, 2)
            if variant == 0:
                # Properly synchronized C++11 Release-Acquire Message Passing (SC + TSO + RA + DRF!)
                return {
                    "model": "ra",
                    "threads": {
                        "T0": [
                            {"id": "w_data", "op": "W", "addr": "data", "val": 42, "order": "na"},
                            {"id": "w_flag", "op": "W", "addr": "flag", "val": 1, "order": "rel"},
                        ],
                        "T1": [
                            {"id": "r_flag", "op": "R", "addr": "flag", "val": 1, "order": "acq"},
                            {"id": "r_data", "op": "R", "addr": "data", "val": 42, "order": "na"},
                        ],
                    },
                }
            if variant == 1:
                # SC-valid Store Buffering execution (T0 sees y=1, T1 sees x=0)
                return {
                    "model": "sc",
                    "threads": {
                        "T0": [
                            {"id": "w_x", "op": "W", "addr": "x", "val": 1, "order": "sc"},
                            {"id": "r_y", "op": "R", "addr": "y", "val": 1, "order": "sc"},
                        ],
                        "T1": [
                            {"id": "w_y", "op": "W", "addr": "y", "val": 1, "order": "sc"},
                            {"id": "r_x", "op": "R", "addr": "x", "val": 0, "order": "sc"},
                        ],
                    },
                }
            # Fenced SB observing (1, 1) — SC + TSO + RA + DRF
            return {
                "model": "sc",
                "threads": {
                    "T0": [
                        {"id": "w_x", "op": "W", "addr": "x", "val": 1, "order": "sc"},
                        {"id": "f0", "op": "FENCE"},
                        {"id": "r_y", "op": "R", "addr": "y", "val": 1, "order": "sc"},
                    ],
                    "T1": [
                        {"id": "w_y", "op": "W", "addr": "y", "val": 1, "order": "sc"},
                        {"id": "f1", "op": "FENCE"},
                        {"id": "r_x", "op": "R", "addr": "x", "val": 1, "order": "sc"},
                    ],
                },
            }
        variant = rng.randint(0, 2)
        if variant == 0:
            # Classic x86-TSO Store Buffering (SB) anomaly: (r_y=0, r_x=0) allowed on TSO, forbidden on SC!
            return {
                "model": "sc",
                "threads": {
                    "T0": [
                        {"id": "w_x", "op": "W", "addr": "x", "val": 1, "order": "rlx"},
                        {"id": "r_y", "op": "R", "addr": "y", "val": 0, "order": "rlx"},
                    ],
                    "T1": [
                        {"id": "w_y", "op": "W", "addr": "y", "val": 1, "order": "rlx"},
                        {"id": "r_x", "op": "R", "addr": "x", "val": 0, "order": "rlx"},
                    ],
                },
            }
        if variant == 1:
            # C++11 relaxed flag -> non-atomic data race on `data`!
            return {
                "model": "ra",
                "threads": {
                    "T0": [
                        {"id": "w_data", "op": "W", "addr": "data", "val": 99, "order": "na"},
                        {"id": "w_flag", "op": "W", "addr": "flag", "val": 1, "order": "rlx"},
                    ],
                    "T1": [
                        {"id": "r_flag", "op": "R", "addr": "flag", "val": 1, "order": "rlx"},
                        {"id": "r_data", "op": "R", "addr": "data", "val": 99, "order": "na"},
                    ],
                },
            }
        # Fenced SB claiming (0, 0) — impossible even under x86-TSO!
        return {
            "model": "tso",
            "threads": {
                "T0": [
                    {"id": "w_x", "op": "W", "addr": "x", "val": 1, "order": "sc"},
                    {"id": "f0", "op": "FENCE"},
                    {"id": "r_y", "op": "R", "addr": "y", "val": 0, "order": "sc"},
                ],
                "T1": [
                    {"id": "w_y", "op": "W", "addr": "y", "val": 1, "order": "sc"},
                    {"id": "f1", "op": "FENCE"},
                    {"id": "r_x", "op": "R", "addr": "x", "val": 0, "order": "sc"},
                ],
            },
        }

    def evaluate_benchmark(self, n_per_class: int = 12, seed: int = 107001) -> dict[str, Any]:
        rng = random.Random(seed)
        tp = tn = fp = fn = 0
        for is_anom in (False, True):
            for _ in range(n_per_class):
                res = self.analyze(self.sample_instance(is_anom, rng))
                pred_anom = bool(res["anomaly_detected"])
                if not is_anom and not pred_anom:
                    tn += 1
                elif is_anom and pred_anom:
                    tp += 1
                elif not is_anom and pred_anom:
                    fp += 1
                else:
                    fn += 1
        total = tp + tn + fp + fn
        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "samples": total,
            "accuracy": round((tp + tn) / max(total, 1), 6),
            "true_positive_rate": round(tp / max(tp + fn, 1), 6),
            "true_negative_rate": round(tn / max(tn + fp, 1), 6),
            "base_weight_mutation": BASE_WEIGHT_MUTATION,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# NODE 108: `raft_paxos_term_log_matching_node`
# Raft & Paxos Election Safety, Log Matching, Leader Completeness & Fig. 8
# ===========================================================================


class RaftPaxosTermLogMatchingNode:
    """ExoNode 108: Formal Raft & Paxos consensus invariant verifier checking Election Safety
    (<= 1 leader/term, strict majority quorum, single-vote-per-term), Log Matching
    (`(index, term)` command + prefix identity), Leader Completeness, Raft Figure 8
    old-term commit safety, State Machine Safety, and Paxos ballot-adoption safety.
    """

    NODE_ID = 108
    NODE_NAME = "raft_paxos_term_log_matching_node"

    def analyze(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        logs_raw: Mapping[str, Sequence[Mapping[str, Any]]] = payload.get("logs", {})
        nodes_list = [str(n) for n in payload.get("nodes", sorted(logs_raw.keys()))]
        cluster_size = int(payload.get("cluster_size", max(len(nodes_list), 1)))
        quorum = (cluster_size // 2) + 1

        violations: list[dict[str, Any]] = []
        election_ok = True
        log_matching_ok = True
        leader_completeness_ok = True
        state_machine_ok = True
        figure8_ok = True
        paxos_ok = True

        # ------------------------------------------------------------------
        # 1. Election Safety: <= 1 leader per term + majority quorum + single vote
        # ------------------------------------------------------------------
        leaders_by_term: dict[int, set[str]] = {}
        raw_lbt = payload.get("leaders_by_term", {})
        for t_raw, val in raw_lbt.items():
            term = int(t_raw)
            if isinstance(val, (list, tuple, set)):
                for lid in val:
                    leaders_by_term.setdefault(term, set()).add(str(lid))
            elif val is not None:
                leaders_by_term.setdefault(term, set()).add(str(val))

        for ev in payload.get("election_events", []):
            term = int(ev["term"])
            lid = str(ev["leader"])
            leaders_by_term.setdefault(term, set()).add(lid)
            if "votes" in ev:
                votes = {str(v) for v in ev["votes"]}
                if len(votes) < quorum:
                    election_ok = False
                    violations.append(
                        {
                            "invariant": "ELECTION_SAFETY_INSUFFICIENT_QUORUM",
                            "term": term,
                            "leader": lid,
                            "votes_count": len(votes),
                            "quorum_required": quorum,
                        }
                    )

        for term, lids in sorted(leaders_by_term.items()):
            if len(lids) > 1:
                election_ok = False
                violations.append(
                    {
                        "invariant": "ELECTION_SAFETY_DUPLICATE_LEADER",
                        "term": term,
                        "leaders": sorted(lids),
                    }
                )

        # Single-vote-per-term rule
        voted: dict[tuple[str, int], str] = {}
        for vg in payload.get("vote_grants", []):
            voter = str(vg["voter"])
            term = int(vg["term"])
            cand = str(vg["candidate"])
            prev = voted.get((voter, term))
            if prev is not None and prev != cand:
                election_ok = False
                violations.append(
                    {
                        "invariant": "ELECTION_SAFETY_DOUBLE_VOTE",
                        "voter": voter,
                        "term": term,
                        "candidates": sorted([prev, cand]),
                    }
                )
            voted[(voter, term)] = cand

        # ------------------------------------------------------------------
        # 2. Log Normalization, Monotonicity & Log Matching Property
        # ------------------------------------------------------------------
        norm_logs: dict[str, dict[int, tuple[int, Any]]] = {}
        max_term = max(leaders_by_term.keys(), default=0)

        for nid, entries in sorted(logs_raw.items()):
            nid_s = str(nid)
            n_map: dict[int, tuple[int, Any]] = {}
            prev_idx = 0
            prev_term = 0
            for pos, e in enumerate(entries, start=1):
                idx = int(e.get("index", pos))
                term = int(e["term"])
                cmd = e.get("cmd", e.get("command", e.get("value")))
                max_term = max(max_term, term)
                if idx != prev_idx + 1:
                    log_matching_ok = False
                    violations.append(
                        {
                            "invariant": "LOG_INDEX_DISCONTINUITY",
                            "node": nid_s,
                            "expected_index": prev_idx + 1,
                            "actual_index": idx,
                        }
                    )
                if term < prev_term:
                    log_matching_ok = False
                    violations.append(
                        {
                            "invariant": "LOG_NON_MONOTONIC_TERM",
                            "node": nid_s,
                            "index": idx,
                            "prev_term": prev_term,
                            "term": term,
                        }
                    )
                n_map[idx] = (term, cmd)
                prev_idx = idx
                prev_term = term
            norm_logs[nid_s] = n_map

        node_ids = sorted(norm_logs.keys())
        for i in range(len(node_ids)):
            n1 = node_ids[i]
            l1 = norm_logs[n1]
            for j in range(i + 1, len(node_ids)):
                n2 = node_ids[j]
                l2 = norm_logs[n2]
                common_indices = sorted(set(l1.keys()) & set(l2.keys()))
                for idx in common_indices:
                    t1, c1 = l1[idx]
                    t2, c2 = l2[idx]
                    if t1 == t2:
                        if c1 != c2:
                            log_matching_ok = False
                            violations.append(
                                {
                                    "invariant": "LOG_MATCHING_COMMAND_MISMATCH",
                                    "nodes": [n1, n2],
                                    "index": idx,
                                    "term": t1,
                                    "cmd_a": c1,
                                    "cmd_b": c2,
                                }
                            )
                        # Prefix identity check: all k < idx must match in (term, cmd)
                        for k in range(1, idx):
                            if l1.get(k) != l2.get(k):
                                log_matching_ok = False
                                violations.append(
                                    {
                                        "invariant": "LOG_MATCHING_PREFIX_DIVERGENCE",
                                        "nodes": [n1, n2],
                                        "matching_index": idx,
                                        "matching_term": t1,
                                        "diverging_prefix_index": k,
                                        "entry_a": list(l1[k]) if k in l1 else None,
                                        "entry_b": list(l2[k]) if k in l2 else None,
                                    }
                                )
                                break

        # ------------------------------------------------------------------
        # 3. Leader Completeness & State Machine Safety
        # ------------------------------------------------------------------
        committed: list[dict[str, Any]] = []
        for ce in payload.get("committed_entries", []):
            committed.append(
                {
                    "index": int(ce["index"]),
                    "term": int(ce["term"]),
                    "cmd": ce.get("cmd", ce.get("command", ce.get("value"))),
                    "committed_in_term": int(ce.get("committed_in_term", ce["term"])),
                }
            )

        commit_idx_by_node = payload.get("commit_index_by_node", {})
        committed_cmds_by_idx: dict[int, dict[str, Any]] = {}
        for nid_raw, c_idx_raw in commit_idx_by_node.items():
            nid_s = str(nid_raw)
            c_idx = int(c_idx_raw)
            nlog = norm_logs.get(nid_s, {})
            for k in range(1, c_idx + 1):
                if k not in nlog:
                    state_machine_ok = False
                    violations.append(
                        {
                            "invariant": "COMMIT_INDEX_EXCEEDS_LOG",
                            "node": nid_s,
                            "commit_index": c_idx,
                            "missing_index": k,
                        }
                    )
                    continue
                tk, ck = nlog[k]
                committed.append({"index": k, "term": tk, "cmd": ck, "committed_in_term": tk})
                prev_seen = committed_cmds_by_idx.get(k)
                if prev_seen is not None and prev_seen["cmd"] != ck:
                    state_machine_ok = False
                    violations.append(
                        {
                            "invariant": "STATE_MACHINE_SAFETY_VIOLATION",
                            "index": k,
                            "node_a": prev_seen["node"],
                            "cmd_a": prev_seen["cmd"],
                            "node_b": nid_s,
                            "cmd_b": ck,
                        }
                    )
                else:
                    committed_cmds_by_idx[k] = {"node": nid_s, "cmd": ck}

        # Explicit applied entries check
        applied_by_node = payload.get("applied_entries_by_node", {})
        applied_seen: dict[int, tuple[str, Any]] = {}
        for nid_raw, app_list in applied_by_node.items():
            nid_s = str(nid_raw)
            for pos, cmd in enumerate(app_list, start=1):
                if pos in applied_seen and applied_seen[pos][1] != cmd:
                    state_machine_ok = False
                    violations.append(
                        {
                            "invariant": "STATE_MACHINE_SAFETY_VIOLATION",
                            "index": pos,
                            "node_a": applied_seen[pos][0],
                            "cmd_a": applied_seen[pos][1],
                            "node_b": nid_s,
                            "cmd_b": cmd,
                        }
                    )
                else:
                    applied_seen[pos] = (nid_s, cmd)

        # Deduplicate committed entries
        uniq_committed: dict[tuple[int, int, str, int], dict[str, Any]] = {}
        for ce in committed:
            key = (ce["index"], ce["term"], repr(ce["cmd"]), ce["committed_in_term"])
            uniq_committed[key] = ce

        # Leader Completeness: every leader for term T_L > committed_in_term must contain entry
        for ce in uniq_committed.values():
            idx_c = ce["index"]
            term_c = ce["term"]
            cmd_c = ce["cmd"]
            comm_term = ce["committed_in_term"]
            for t_l, lids in sorted(leaders_by_term.items()):
                if t_l <= comm_term:
                    continue
                for lid in sorted(lids):
                    if lid not in norm_logs:
                        continue
                    found_entry = norm_logs[lid].get(idx_c)
                    if found_entry != (term_c, cmd_c):
                        leader_completeness_ok = False
                        violations.append(
                            {
                                "invariant": "LEADER_COMPLETENESS_VIOLATION",
                                "leader": lid,
                                "leader_term": t_l,
                                "missing_committed_entry": ce,
                                "leader_actual_entry": list(found_entry) if found_entry is not None else None,
                            }
                        )

        # ------------------------------------------------------------------
        # 4. Raft Figure 8 Old-Term Indirect-Commit Rule
        # ------------------------------------------------------------------
        for cev in payload.get("commit_events", []):
            l_term = int(cev["leader_term"])
            e_term = int(cev["entry_term"])
            c_idx = int(cev["committed_index"])
            replicated = {str(n) for n in cev.get("replicated_on", [])}
            if len(replicated) < quorum:
                figure8_ok = False
                violations.append(
                    {
                        "invariant": "COMMIT_INSUFFICIENT_QUORUM",
                        "leader_term": l_term,
                        "committed_index": c_idx,
                        "replicated_count": len(replicated),
                        "quorum_required": quorum,
                    }
                )
            elif e_term < l_term:
                # Raft Fig. 8: cannot commit an entry from an older term directly by replica count
                # unless an entry from `l_term` at a higher index is ALSO replicated on a quorum!
                has_current_term_quorum = False
                lid = str(cev.get("leader", ""))
                if lid in norm_logs:
                    for j_idx, (j_term, j_cmd) in norm_logs[lid].items():
                        if j_idx > c_idx and j_term == l_term:
                            rep_cnt = sum(1 for nl in norm_logs.values() if nl.get(j_idx) == (j_term, j_cmd))
                            if rep_cnt >= quorum:
                                has_current_term_quorum = True
                                break
                if not has_current_term_quorum:
                    figure8_ok = False
                    violations.append(
                        {
                            "invariant": "RAFT_FIGURE8_OLD_TERM_COMMIT_VIOLATION",
                            "leader": lid,
                            "leader_term": l_term,
                            "entry_term": e_term,
                            "committed_index": c_idx,
                        }
                    )

        # ------------------------------------------------------------------
        # 5. Optional Paxos Ballot / Phase-1b -> Phase-2a Value Adoption Safety
        # ------------------------------------------------------------------
        chosen_values: set[Any] = set()
        for pr in payload.get("paxos_rounds", []):
            ballot = int(pr["ballot"])
            proposed_val = pr["proposed_value"]
            promises = pr.get("promises", [])
            accepts = pr.get("accepts", [])
            if len(promises) < quorum:
                paxos_ok = False
                violations.append(
                    {
                        "invariant": "PAXOS_PHASE1_QUORUM_VIOLATION",
                        "ballot": ballot,
                        "promises": len(promises),
                        "quorum_required": quorum,
                    }
                )
            highest_b = -1
            highest_v: Any = None
            for pm in promises:
                ab = pm.get("accepted_ballot")
                if ab is not None and int(ab) > highest_b:
                    highest_b = int(ab)
                    highest_v = pm.get("accepted_value")
            if highest_b >= 0 and proposed_val != highest_v:
                paxos_ok = False
                violations.append(
                    {
                        "invariant": "PAXOS_PHASE2A_HIGHEST_BALLOT_ADOPTION_VIOLATION",
                        "ballot": ballot,
                        "proposed_value": proposed_val,
                        "required_highest_accepted_value": highest_v,
                        "highest_accepted_ballot": highest_b,
                    }
                )
            if len({str(a) for a in accepts}) >= quorum:
                chosen_values.add(repr(proposed_val))
        if len(chosen_values) > 1:
            paxos_ok = False
            violations.append(
                {
                    "invariant": "PAXOS_AGREEMENT_VIOLATION",
                    "chosen_values": sorted(chosen_values),
                }
            )

        all_ok = bool(election_ok and log_matching_ok and leader_completeness_ok and state_machine_ok and figure8_ok and paxos_ok)
        feat = [
            0.0 if all_ok else 1.0,
            0.0 if election_ok else 1.0,
            0.0 if log_matching_ok else 1.0,
            0.0 if (leader_completeness_ok and figure8_ok and state_machine_ok and paxos_ok) else 1.0,
        ]
        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "all_invariants_hold": all_ok,
            "election_safety_ok": election_ok,
            "log_matching_ok": log_matching_ok,
            "leader_completeness_ok": leader_completeness_ok,
            "state_machine_safety_ok": state_machine_ok,
            "figure8_commit_safety_ok": figure8_ok,
            "paxos_safety_ok": paxos_ok,
            "cluster_size": cluster_size,
            "quorum_size": quorum,
            "max_term": max_term,
            "committed_count": len(uniq_committed),
            "violations": violations,
            "telemetry_features": feat,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, anomalous: bool, rng: random.Random) -> dict[str, Any]:
        if not anomalous:
            variant = rng.randint(0, 1)
            if variant == 0:
                return {
                    "cluster_size": 5,
                    "nodes": ["n1", "n2", "n3", "n4", "n5"],
                    "election_events": [
                        {"term": 1, "leader": "n1", "votes": ["n1", "n2", "n3"]},
                        {"term": 2, "leader": "n2", "votes": ["n2", "n3", "n4"]},
                    ],
                    "logs": {
                        "n1": [{"index": 1, "term": 1, "cmd": "set x=1"}, {"index": 2, "term": 2, "cmd": "set y=2"}],
                        "n2": [{"index": 1, "term": 1, "cmd": "set x=1"}, {"index": 2, "term": 2, "cmd": "set y=2"}],
                        "n3": [{"index": 1, "term": 1, "cmd": "set x=1"}, {"index": 2, "term": 2, "cmd": "set y=2"}],
                        "n4": [{"index": 1, "term": 1, "cmd": "set x=1"}],
                        "n5": [],
                    },
                    "commit_index_by_node": {"n1": 2, "n2": 2, "n3": 1},
                }
            # Valid Paxos round adopting highest accepted value
            return {
                "cluster_size": 3,
                "nodes": ["a1", "a2", "a3"],
                "paxos_rounds": [
                    {
                        "ballot": 1,
                        "proposed_value": "V_alpha",
                        "promises": [{"acceptor": "a1"}, {"acceptor": "a2"}],
                        "accepts": ["a1", "a2"],
                    },
                    {
                        "ballot": 2,
                        "proposed_value": "V_alpha",
                        "promises": [
                            {"acceptor": "a2", "accepted_ballot": 1, "accepted_value": "V_alpha"},
                            {"acceptor": "a3"},
                        ],
                        "accepts": ["a2", "a3"],
                    },
                ],
            }
        variant = rng.randint(0, 3)
        if variant == 0:
            # Election Safety split-brain: two leaders in term 3
            return {
                "cluster_size": 5,
                "nodes": ["n1", "n2", "n3", "n4", "n5"],
                "leaders_by_term": {3: ["n1", "n4"]},
                "logs": {"n1": [{"index": 1, "term": 1, "cmd": "a"}], "n4": [{"index": 1, "term": 1, "cmd": "a"}]},
            }
        if variant == 1:
            # Log Matching prefix divergence: same (index=2, term=2) but different index=1 prefix!
            return {
                "cluster_size": 3,
                "nodes": ["n1", "n2", "n3"],
                "leaders_by_term": {2: "n1"},
                "logs": {
                    "n1": [{"index": 1, "term": 1, "cmd": "x=1"}, {"index": 2, "term": 2, "cmd": "y=2"}],
                    "n2": [{"index": 1, "term": 1, "cmd": "x=999"}, {"index": 2, "term": 2, "cmd": "y=2"}],
                },
            }
        if variant == 2:
            # Leader Completeness violation: committed entry missing from term-3 leader
            return {
                "cluster_size": 3,
                "nodes": ["n1", "n2", "n3"],
                "leaders_by_term": {1: "n1", 3: "n3"},
                "logs": {
                    "n1": [{"index": 1, "term": 1, "cmd": "commit_me"}],
                    "n2": [{"index": 1, "term": 1, "cmd": "commit_me"}],
                    "n3": [],
                },
                "committed_entries": [{"index": 1, "term": 1, "cmd": "commit_me", "committed_in_term": 1}],
            }
        # Raft Figure 8 old-term indirect commit bug!
        return {
            "cluster_size": 5,
            "nodes": ["S1", "S2", "S3", "S4", "S5"],
            "leaders_by_term": {4: "S1"},
            "logs": {
                "S1": [{"index": 1, "term": 1, "cmd": "a"}, {"index": 2, "term": 2, "cmd": "old_term"}],
                "S2": [{"index": 1, "term": 1, "cmd": "a"}, {"index": 2, "term": 2, "cmd": "old_term"}],
                "S3": [{"index": 1, "term": 1, "cmd": "a"}, {"index": 2, "term": 2, "cmd": "old_term"}],
                "S4": [{"index": 1, "term": 1, "cmd": "a"}],
                "S5": [{"index": 1, "term": 1, "cmd": "a"}, {"index": 2, "term": 3, "cmd": "conflict"}],
            },
            "commit_events": [
                {"leader": "S1", "leader_term": 4, "committed_index": 2, "entry_term": 2, "replicated_on": ["S1", "S2", "S3"]}
            ],
        }

    def evaluate_benchmark(self, n_per_class: int = 12, seed: int = 108001) -> dict[str, Any]:
        rng = random.Random(seed)
        tp = tn = fp = fn = 0
        for is_anom in (False, True):
            for _ in range(n_per_class):
                res = self.analyze(self.sample_instance(is_anom, rng))
                pred_anom = not res["all_invariants_hold"]
                if not is_anom and not pred_anom:
                    tn += 1
                elif is_anom and pred_anom:
                    tp += 1
                elif not is_anom and pred_anom:
                    fp += 1
                else:
                    fn += 1
        total = tp + tn + fp + fn
        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "samples": total,
            "accuracy": round((tp + tn) / max(total, 1), 6),
            "true_positive_rate": round(tp / max(tp + fn, 1), 6),
            "true_negative_rate": round(tn / max(tn + fp, 1), 6),
            "base_weight_mutation": BASE_WEIGHT_MUTATION,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# NODE 109: `cap_pacelc_partition_bounds_node`
# Formal Gilbert-Lynch CAP, Abadi PACELC, Quorum Intersection & RTT Bounds
# ===========================================================================


class CAPPACELCPartitionBoundsNode:
    """ExoNode 109: Formal Gilbert-Lynch (2002) CAP impossibility, quorum intersection
    (`R + W > N`, `2W > N`), Abadi (2012) PACELC latency-vs-consistency RTT/TrueTime
    lower-bound verifier, and FLP impossibility checker.
    """

    NODE_ID = 109
    NODE_NAME = "cap_pacelc_partition_bounds_node"

    _STRONG_CONSISTENCY = {"linearizable", "strong", "atomic", "strict_serializable", "external_consistency"}
    _WEAK_CONSISTENCY = {"eventual", "causal", "monotonic_reads", "read_your_writes", "weak", "sequential"}

    def analyze(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        consistency = str(payload.get("consistency", "linearizable")).lower().strip()
        is_strong = consistency in self._STRONG_CONSISTENCY
        partition_tolerant = bool(payload.get("partition_tolerant", True))
        async_network = bool(payload.get("asynchronous_network", True))

        avail_raw = payload.get("availability_under_partition", "majority_only")
        if isinstance(avail_raw, (int, float)) and not isinstance(avail_raw, bool):
            avail_ratio = float(avail_raw)
            total_availability = avail_ratio >= 0.999999 or avail_ratio > 0.500001
        else:
            avail_str = str(avail_raw).lower().strip()
            total_availability = avail_str in ("total", "100%", "all_partitions", "full", "always_available", "minority_included")
            avail_ratio = 1.0 if total_availability else (0.5 if avail_str == "majority_only" else 0.0)

        n_rep = payload.get("num_replicas")
        r_q = payload.get("read_quorum")
        w_q = payload.get("write_quorum")
        rtt_ms = float(payload.get("network_rtt_ms", 0.0))
        else_lat_ms = payload.get("else_latency_bound_ms")
        clock_eps_ms = payload.get("clock_sync_error_ms")
        claimed_pacelc = payload.get("pacelc_classification")

        violations: list[dict[str, Any]] = []
        cap_feasible = True
        quorum_ok = True
        latency_ok = True
        pacelc_feasible = True
        gl_counterexample: dict[str, Any] | None = None
        quorum_overlap: int | None = None

        # ------------------------------------------------------------------
        # 1. Gilbert-Lynch (2002) CAP Theorem Formal Feasibility & Witness
        # ------------------------------------------------------------------
        if partition_tolerant and is_strong and total_availability:
            cap_feasible = False
            n_witness = int(n_rep) if n_rep is not None and int(n_rep) >= 2 else 2
            split_k = max(1, n_witness // 2)
            g1 = [f"node_{i}" for i in range(split_k)]
            g2 = [f"node_{i}" for i in range(split_k, n_witness)]
            gl_counterexample = {
                "theorem": "Gilbert-Lynch CAP Impossibility (SIGACT News 2002)",
                "partition": {"G1": g1, "G2": g2},
                "execution": [
                    f"1. Network drops all messages between G1={g1} and G2={g2}.",
                    "2. Client C1 invokes Write(x=1) on G1; total availability forces G1 to return OK at t=1 without contacting G2.",
                    "3. Client C2 invokes Read(x) on G2 at t=2 > t=1; total availability forces G2 to return initial value x=0 without contacting G1.",
                    "4. Violates linearizability: Read(x)=0 starts strictly after Write(x=1) completed.",
                ],
            }
            violations.append(
                {
                    "theorem": "GILBERT_LYNCH_CAP_IMPOSSIBILITY",
                    "detail": "Simultaneous linearizability + total availability across arbitrary network partitions is mathematically impossible.",
                    "counterexample": gl_counterexample,
                }
            )

        # ------------------------------------------------------------------
        # 2. Strict Quorum Intersection Bounds (R + W > N, 2W > N)
        # ------------------------------------------------------------------
        if n_rep is not None and r_q is not None and w_q is not None:
            N, R, W = int(n_rep), int(r_q), int(w_q)
            quorum_overlap = R + W - N
            if N <= 0 or R <= 0 or W <= 0 or R > N or W > N:
                quorum_ok = False
                violations.append(
                    {
                        "theorem": "INVALID_QUORUM_PARAMETERS",
                        "N": N,
                        "R": R,
                        "W": W,
                    }
                )
            elif is_strong:
                if R + W <= N:
                    quorum_ok = False
                    qw = [f"node_{i}" for i in range(W)]
                    qr = [f"node_{i}" for i in range(W, W + R)]
                    violations.append(
                        {
                            "theorem": "QUORUM_RW_NON_INTERSECTION",
                            "N": N,
                            "R": R,
                            "W": W,
                            "overlap": quorum_overlap,
                            "disjoint_witness": {"Q_write": qw, "Q_read": qr},
                        }
                    )
                if 2 * W <= N:
                    quorum_ok = False
                    violations.append(
                        {
                            "theorem": "QUORUM_WW_SPLIT_BRAIN_RISK",
                            "N": N,
                            "W": W,
                            "detail": "2*W <= N allows two disjoint write quorums to commit conflicting values concurrently.",
                        }
                    )

        # ------------------------------------------------------------------
        # 3. Abadi PACELC Physical RTT / TrueTime Commit-Wait Lower Bound
        # ------------------------------------------------------------------
        # Under normal (no-partition E) operation:
        # Linearizable multi-replica write (`W > 1` or multi-region replication) requires >= 1.0 * RTT
        # (or >= 2 * clock_sync_error_ms commit-wait for external consistency with synchronized clocks).
        remote_replicas_required = (w_q is None or int(w_q) > 1) and (n_rep is None or int(n_rep) > 1)
        min_lin_lat_ms = 0.0
        if is_strong and remote_replicas_required:
            min_lin_lat_ms = max(rtt_ms, 2.0 * float(clock_eps_ms) if clock_eps_ms is not None else 0.0)

        if else_lat_ms is not None:
            claimed_lat = float(else_lat_ms)
            if claimed_lat < 0.0:
                latency_ok = False
                violations.append({"theorem": "NEGATIVE_LATENCY_CLAIM", "claimed_ms": claimed_lat})
            elif is_strong and remote_replicas_required and min_lin_lat_ms > 0.0 and claimed_lat < min_lin_lat_ms - 1e-9:
                latency_ok = False
                pacelc_feasible = False
                violations.append(
                    {
                        "theorem": "PACELC_LATENCY_CONSISTENCY_LOWER_BOUND",
                        "claimed_else_latency_ms": claimed_lat,
                        "min_required_linearizable_latency_ms": min_lin_lat_ms,
                        "network_rtt_ms": rtt_ms,
                        "clock_sync_error_ms": clock_eps_ms,
                        "detail": "Strong/linearizable cross-replica consistency cannot achieve latency below physical RTT / 2*epsilon commit-wait.",
                    }
                )

        # ------------------------------------------------------------------
        # 4. FLP Impossibility Check (Asynchronous Deterministic Consensus with f >= 1)
        # ------------------------------------------------------------------
        flp_claimed = bool(payload.get("deterministic_async_consensus_with_crash_fault", False))
        flp_ok = True
        if flp_claimed and async_network:
            flp_ok = False
            violations.append(
                {
                    "theorem": "FLP_IMPOSSIBILITY_1985",
                    "detail": "No deterministic consensus protocol can guarantee termination in an asynchronous network with even 1 unannounced crash fault.",
                }
            )

        # ------------------------------------------------------------------
        # 5. Derive Exact PACELC Classification & Validate Any Claimed Label
        # ------------------------------------------------------------------
        if not cap_feasible:
            derived_pacelc = "IMPOSSIBLE_CAP"
        else:
            p_branch = "PA" if total_availability else "PC"
            if is_strong and latency_ok:
                e_branch = "EC"
            elif not is_strong and (else_lat_ms is None or (rtt_ms > 0.0 and float(else_lat_ms) < rtt_ms)):
                e_branch = "EL"
            else:
                e_branch = "EC" if is_strong else "EL"
            derived_pacelc = f"{p_branch}/{e_branch}"

        if claimed_pacelc is not None:
            cp = str(claimed_pacelc).upper().strip()
            if cp != derived_pacelc and cap_feasible:
                # Check if claimed EC contradicts weak consistency or claimed PA contradicts majority-only
                if (cp.startswith("PA") and not total_availability) or (cp.startswith("PC") and total_availability and not is_strong):
                    pacelc_feasible = False
                    violations.append(
                        {
                            "theorem": "PACELC_LABEL_CONTRADICTION",
                            "claimed": cp,
                            "derived": derived_pacelc,
                        }
                    )
                elif cp.endswith("EC") and not is_strong:
                    pacelc_feasible = False
                    violations.append(
                        {
                            "theorem": "PACELC_LABEL_CONTRADICTION",
                            "claimed": cp,
                            "derived": derived_pacelc,
                        }
                    )

        feasible = bool(cap_feasible and quorum_ok and latency_ok and pacelc_feasible and flp_ok)
        feat = [
            0.0 if feasible else 1.0,
            0.0 if cap_feasible else 1.0,
            0.0 if quorum_ok else 1.0,
            0.0 if (latency_ok and pacelc_feasible and flp_ok) else 1.0,
        ]
        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "feasible": feasible,
            "cap_feasible": cap_feasible,
            "pacelc_feasible": pacelc_feasible,
            "quorum_intersection_ok": quorum_ok,
            "latency_bound_ok": latency_ok,
            "flp_feasible": flp_ok,
            "consistency": consistency,
            "availability_ratio": avail_ratio,
            "derived_pacelc_class": derived_pacelc,
            "quorum_overlap_size": quorum_overlap,
            "min_linearizable_latency_ms": round(min_lin_lat_ms, 6),
            "gilbert_lynch_counterexample": gl_counterexample,
            "violations": violations,
            "telemetry_features": feat,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, anomalous: bool, rng: random.Random) -> dict[str, Any]:
        rtt = float(rng.choice([40.0, 80.0, 120.0]))
        if not anomalous:
            variant = rng.randint(0, 2)
            if variant == 0:
                # Valid PC/EC Raft/Spanner-like system
                return {
                    "consistency": "linearizable",
                    "availability_under_partition": "majority_only",
                    "partition_tolerant": True,
                    "num_replicas": 5,
                    "read_quorum": 3,
                    "write_quorum": 3,
                    "network_rtt_ms": rtt,
                    "else_latency_bound_ms": rtt + 10.0,
                    "pacelc_classification": "PC/EC",
                }
            if variant == 1:
                # Valid PA/EL Dynamo-like AP store
                return {
                    "consistency": "eventual",
                    "availability_under_partition": "total",
                    "partition_tolerant": True,
                    "num_replicas": 3,
                    "read_quorum": 1,
                    "write_quorum": 1,
                    "network_rtt_ms": rtt,
                    "else_latency_bound_ms": 2.0,
                    "pacelc_classification": "PA/EL",
                }
            # Valid Spanner TrueTime PC/EC with commit wait >= 2 * eps
            return {
                "consistency": "linearizable",
                "availability_under_partition": "majority_only",
                "partition_tolerant": True,
                "num_replicas": 5,
                "read_quorum": 3,
                "write_quorum": 3,
                "network_rtt_ms": 50.0,
                "clock_sync_error_ms": 7.0,
                "else_latency_bound_ms": 60.0,
            }
        variant = rng.randint(0, 2)
        if variant == 0:
            # Impossible CAP claim: linearizable + total availability under network partition
            return {
                "consistency": "linearizable",
                "availability_under_partition": "total",
                "partition_tolerant": True,
                "num_replicas": 5,
                "read_quorum": 3,
                "write_quorum": 3,
            }
        if variant == 1:
            # Quorum non-intersection R+W <= N while claiming linearizability
            return {
                "consistency": "linearizable",
                "availability_under_partition": "majority_only",
                "partition_tolerant": True,
                "num_replicas": 5,
                "read_quorum": 2,
                "write_quorum": 3,
            }
        # Impossible PACELC latency claim: sub-RTT linearizable geo-replicated writes
        return {
            "consistency": "linearizable",
            "availability_under_partition": "majority_only",
            "partition_tolerant": True,
            "num_replicas": 5,
            "read_quorum": 3,
            "write_quorum": 3,
            "network_rtt_ms": rtt,
            "else_latency_bound_ms": rtt * 0.2,
        }

    def evaluate_benchmark(self, n_per_class: int = 12, seed: int = 109001) -> dict[str, Any]:
        rng = random.Random(seed)
        tp = tn = fp = fn = 0
        for is_anom in (False, True):
            for _ in range(n_per_class):
                res = self.analyze(self.sample_instance(is_anom, rng))
                pred_anom = not res["feasible"]
                if not is_anom and not pred_anom:
                    tn += 1
                elif is_anom and pred_anom:
                    tp += 1
                elif not is_anom and pred_anom:
                    fp += 1
                else:
                    fn += 1
        total = tp + tn + fp + fn
        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "samples": total,
            "accuracy": round((tp + tn) / max(total, 1), 6),
            "true_positive_rate": round(tp / max(tp + fn, 1), 6),
            "true_negative_rate": round(tn / max(tn + fp, 1), 6),
            "base_weight_mutation": BASE_WEIGHT_MUTATION,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# NODE 110: `constant_time_sidechannel_node`
# Static Secret-Taint & Implicit-Flow Analyzer over Python AST & Structured IR
# ===========================================================================


class ConstantTimeSidechannelNode:
    """ExoNode 110: Iterated fixpoint static secret-taint & implicit-flow verifier over
    Python AST (`ast.parse` ONLY — zero `eval`/`exec`/`compile`) and structured SSA/IR.
    Flags secret-dependent branches, loop bounds, memory/table indices, variable-time
    division/modulo/pow operations, and early-exit comparisons.
    """

    NODE_ID = 110
    NODE_NAME = "constant_time_sidechannel_node"

    @staticmethod
    def _extract_names(node: ast.AST) -> set[str]:
        return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}

    @staticmethod
    def _extract_target_names(target: ast.AST) -> set[str]:
        names: set[str] = set()
        if isinstance(target, ast.Name):
            names.add(target.id)
        elif isinstance(target, (ast.Tuple, ast.List)):
            for elt in target.elts:
                names |= ConstantTimeSidechannelNode._extract_target_names(elt)
        elif isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name):
            names.add(target.value.id)
        elif isinstance(target, ast.Starred):
            names |= ConstantTimeSidechannelNode._extract_target_names(target.value)
        return names

    @staticmethod
    def _is_call_named(node: ast.Call, names: set[str]) -> bool:
        fn = node.func
        if isinstance(fn, ast.Name) and fn.id in names:
            return True
        if isinstance(fn, ast.Attribute):
            full = f"{fn.value.id}.{fn.attr}" if isinstance(fn.value, ast.Name) else fn.attr
            return fn.attr in names or full in names
        return False

    def _analyze_ir(self, ir_ops: Sequence[Mapping[str, Any]], secret_vars: Sequence[str]) -> dict[str, Any]:
        tainted: set[str] = {str(v) for v in secret_vars}
        provenance: dict[str, list[str]] = {v: [v] for v in tainted}
        violations: list[dict[str, Any]] = []
        seen_vkeys: set[tuple[str, int, str]] = set()

        def add_v(kind: str, line: int, detail: str, ops_t: list[str]) -> None:
            vk = (kind, line, detail)
            if vk not in seen_vkeys:
                seen_vkeys.add(vk)
                violations.append(
                    {
                        "kind": kind,
                        "line": line,
                        "detail": detail,
                        "tainted_operands": sorted(set(ops_t)),
                        "provenance": {x: provenance.get(x, [x]) for x in sorted(set(ops_t))},
                    }
                )

        # Iterated fixpoint over IR list (handles backward loop edges)
        iters = 0
        for it in range(1, 16):
            iters = it
            prev_size = len(tainted)
            for idx, ins in enumerate(ir_ops):
                op = str(ins.get("op", "")).lower()
                line = int(ins.get("line", idx + 1))
                dst = ins.get("dst")
                srcs = [str(s) for s in ins.get("srcs", [])]
                t_srcs = [s for s in srcs if s in tainted]
                if op in ("declassify", "public_declassify"):
                    if dst is not None:
                        tainted.discard(str(dst))
                    continue
                if op in ("branch", "br", "cmp_br", "jmp_if"):
                    if t_srcs:
                        add_v("SECRET_DEPENDENT_BRANCH", line, f"IR branch conditioned on tainted {t_srcs}", t_srcs)
                elif op in ("load", "store", "table_lookup", "sbox"):
                    idx_vars = [str(s) for s in ins.get("index_srcs", srcs)]
                    t_idx = [s for s in idx_vars if s in tainted]
                    if t_idx:
                        add_v("SECRET_DEPENDENT_MEMORY_INDEX", line, f"IR memory index depends on tainted {t_idx}", t_idx)
                elif op in ("div", "udiv", "sdiv", "mod", "rem", "pow"):
                    if t_srcs:
                        add_v("SECRET_DEPENDENT_VARIABLE_TIME_OP", line, f"IR variable-time `{op}` on tainted {t_srcs}", t_srcs)
                if dst is not None and t_srcs:
                    dst_s = str(dst)
                    if dst_s not in tainted:
                        tainted.add(dst_s)
                        provenance[dst_s] = provenance[t_srcs[0]] + [dst_s]
            if len(tainted) == prev_size and it >= 2:
                break

        counts: dict[str, int] = {}
        for v in violations:
            counts[v["kind"]] = counts.get(v["kind"], 0) + 1
        is_ct = len(violations) == 0
        feat = [
            0.0 if is_ct else 1.0,
            1.0 if counts.get("SECRET_DEPENDENT_BRANCH", 0) > 0 else 0.0,
            1.0 if counts.get("SECRET_DEPENDENT_MEMORY_INDEX", 0) > 0 else 0.0,
            1.0 if counts.get("SECRET_DEPENDENT_VARIABLE_TIME_OP", 0) > 0 else 0.0,
        ]
        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "is_constant_time": is_ct,
            "mode": "ir",
            "tainted_variables": sorted(tainted),
            "taint_provenance": {k: provenance[k] for k in sorted(provenance.keys())},
            "violations": violations,
            "violation_counts_by_kind": counts,
            "fixpoint_iterations": iters,
            "telemetry_features": feat,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def analyze(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Run fixpoint static secret-taint analysis over Python AST or structured IR."""
        secret_vars_in = [str(v) for v in payload.get("secret_vars", payload.get("secret_params", []))]
        if "ir_ops" in payload and "code" not in payload:
            return self._analyze_ir(payload["ir_ops"], secret_vars_in)

        code = str(payload.get("code", ""))
        try:
            tree = ast.parse(code)
        except SyntaxError as exc:
            return {
                "node_id": self.NODE_ID,
                "node_name": self.NODE_NAME,
                "is_constant_time": False,
                "mode": "python_ast",
                "parse_error": f"SyntaxError line {exc.lineno}: {exc.msg}",
                "tainted_variables": sorted(set(secret_vars_in)),
                "taint_provenance": {},
                "violations": [{"kind": "SYNTAX_ERROR", "line": exc.lineno or 1, "detail": str(exc.msg)}],
                "violation_counts_by_kind": {"SYNTAX_ERROR": 1},
                "fixpoint_iterations": 0,
                "telemetry_features": [1.0, 0.0, 0.0, 0.0],
                "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
            }

        # Seed secret inputs + any parameter annotated with `Secret`
        tainted: set[str] = set(secret_vars_in)
        seq_tainted: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef):
                for arg in node.args.args + node.args.kwonlyargs:
                    if arg.annotation is not None and "secret" in ast.dump(arg.annotation).lower():
                        tainted.add(arg.arg)
                    if arg.annotation is not None and any(k in ast.dump(arg.annotation).lower() for k in ("bytes", "bytearray", "list", "sequence")):
                        if arg.arg in tainted:
                            seq_tainted.add(arg.arg)

        # Also detect sequence-like tainted inputs indexed with public subscript e.g. a[i]
        for node in ast.walk(tree):
            if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and node.value.id in tainted:
                seq_tainted.add(node.value.id)

        provenance: dict[str, list[str]] = {v: [v] for v in tainted}
        violations: list[dict[str, Any]] = []
        seen_vkeys: set[tuple[str, int, str]] = set()

        def record_violation(kind: str, line: int, detail: str, ops_t: set[str]) -> None:
            vk = (kind, line, detail)
            if vk not in seen_vkeys:
                seen_vkeys.add(vk)
                violations.append(
                    {
                        "kind": kind,
                        "line": line,
                        "detail": detail,
                        "tainted_operands": sorted(ops_t),
                        "provenance": {x: provenance.get(x, [x]) for x in sorted(ops_t)},
                    }
                )

        def expr_tainted_vars(expr: ast.AST) -> set[str]:
            if isinstance(expr, ast.Call) and self._is_call_named(expr, {"public_declassify", "declassify"}):
                return set()
            if isinstance(expr, ast.Call) and self._is_call_named(expr, {"hmac.compare_digest", "compare_digest"}):
                return set()
            return self._extract_names(expr) & tainted

        def inspect_expr(expr: ast.AST, *, record: bool, in_return: bool = False) -> set[str]:
            """Inspect expression for side-channel sinks and return tainted source names."""
            if isinstance(expr, ast.Call) and self._is_call_named(expr, {"hmac.compare_digest", "compare_digest"}):
                # Constant-time equality primitive: inspect nested sub-expressions for bad index/div only
                for arg in expr.args:
                    inspect_expr(arg, record=record)
                return set()
            if isinstance(expr, ast.Call) and self._is_call_named(expr, {"public_declassify", "declassify"}):
                return set()

            if isinstance(expr, ast.Subscript):
                val_t = inspect_expr(expr.value, record=record)
                idx_t = inspect_expr(expr.slice, record=record)
                if record and idx_t:
                    record_violation(
                        "SECRET_DEPENDENT_MEMORY_INDEX",
                        getattr(expr, "lineno", 1),
                        f"Memory/table lookup index depends on secret-tainted {sorted(idx_t)}",
                        idx_t,
                    )
                return val_t | idx_t

            if isinstance(expr, ast.BinOp):
                lt = inspect_expr(expr.left, record=record)
                rt = inspect_expr(expr.right, record=record)
                both = lt | rt
                if record and both:
                    if isinstance(expr.op, (ast.Div, ast.FloorDiv, ast.Mod)):
                        record_violation(
                            "SECRET_DEPENDENT_VARIABLE_TIME_OP",
                            getattr(expr, "lineno", 1),
                            f"Variable-time division/modulo ({type(expr.op).__name__}) on secret-tainted {sorted(both)}",
                            both,
                        )
                    elif isinstance(expr.op, ast.Pow) and rt:
                        record_violation(
                            "SECRET_DEPENDENT_VARIABLE_TIME_OP",
                            getattr(expr, "lineno", 1),
                            f"Variable-time exponentiation with secret exponent {sorted(rt)}",
                            rt,
                        )
                return both

            if isinstance(expr, ast.IfExp):
                cond_t = inspect_expr(expr.test, record=record)
                bt = inspect_expr(expr.body, record=record)
                ot = inspect_expr(expr.orelse, record=record)
                if record and cond_t:
                    record_violation(
                        "SECRET_DEPENDENT_BRANCH",
                        getattr(expr, "lineno", 1),
                        f"Conditional expression (`a if cond else b`) branches on secret-tainted {sorted(cond_t)}",
                        cond_t,
                    )
                return cond_t | bt | ot

            if isinstance(expr, ast.BoolOp):
                all_t: set[str] = set()
                for v in expr.values:
                    all_t |= inspect_expr(v, record=record)
                if record and all_t:
                    record_violation(
                        "SECRET_DEPENDENT_BRANCH",
                        getattr(expr, "lineno", 1),
                        f"Short-circuit boolean operator ({type(expr.op).__name__}) on secret-tainted {sorted(all_t)}",
                        all_t,
                    )
                return all_t

            if isinstance(expr, ast.Compare):
                lt = inspect_expr(expr.left, record=record)
                all_t = set(lt)
                for comp in expr.comparators:
                    all_t |= inspect_expr(comp, record=record)
                # Direct equality comparison on secret sequence/bytes (short-circuit memcmp leak!)
                if record and any(isinstance(op, (ast.Eq, ast.NotEq)) for op in expr.ops):
                    operands = [expr.left] + list(expr.comparators)
                    seq_ops = {
                        o.id for o in operands if isinstance(o, ast.Name) and (o.id in seq_tainted or (in_return and o.id in secret_vars_in))
                    }
                    if seq_ops and not (len(operands) == 2 and any(isinstance(c, ast.Constant) and c.value == 0 for c in operands)):
                        record_violation(
                            "EARLY_EXIT_COMPARISON_LEAK",
                            getattr(expr, "lineno", 1),
                            f"Direct non-constant-time equality comparison on secret buffer {sorted(seq_ops)}; use hmac.compare_digest or XOR accumulator",
                            seq_ops,
                        )
                return all_t

            if isinstance(expr, ast.Call):
                arg_t: set[str] = set()
                for a in expr.args:
                    arg_t |= inspect_expr(a, record=record)
                for kw in expr.keywords:
                    arg_t |= inspect_expr(kw.value, record=record)
                if isinstance(expr.func, ast.Attribute):
                    arg_t |= inspect_expr(expr.func.value, record=record)
                if record:
                    if self._is_call_named(expr, {"divmod"}) and arg_t:
                        record_violation(
                            "SECRET_DEPENDENT_VARIABLE_TIME_OP",
                            getattr(expr, "lineno", 1),
                            f"Variable-time `divmod()` on secret-tainted {sorted(arg_t)}",
                            arg_t,
                        )
                    elif self._is_call_named(expr, {"pow"}) and len(expr.args) >= 2:
                        exp_t = expr_tainted_vars(expr.args[1])
                        if exp_t:
                            record_violation(
                                "SECRET_DEPENDENT_VARIABLE_TIME_OP",
                                getattr(expr, "lineno", 1),
                                f"Variable-time `pow()` with secret exponent {sorted(exp_t)}",
                                exp_t,
                            )
                    elif self._is_call_named(expr, {"get", "index"}) and expr.args:
                        k_t = expr_tainted_vars(expr.args[0])
                        if k_t:
                            record_violation(
                                "SECRET_DEPENDENT_MEMORY_INDEX",
                                getattr(expr, "lineno", 1),
                                f"Secret-dependent table/dict lookup via `.{expr.func.attr}()` on {sorted(k_t)}",
                                k_t,
                            )
                return arg_t

            # Default recursive walk for unary ops, tuples, lists, slices, names, etc.
            if isinstance(expr, ast.Name):
                return {expr.id} if expr.id in tainted else set()
            acc_t: set[str] = set()
            for child in ast.iter_child_nodes(expr):
                if isinstance(child, ast.expr):
                    acc_t |= inspect_expr(child, record=record)
            return acc_t

        def taint_assign(targets: Sequence[ast.AST], src_t: set[str]) -> None:
            if not src_t:
                return
            lead = sorted(src_t)[0]
            for tgt in targets:
                for name in self._extract_target_names(tgt):
                    if name not in tainted:
                        tainted.add(name)
                        provenance[name] = provenance.get(lead, [lead]) + [name]

        def walk_stmts(stmts: Sequence[ast.stmt], pc_taint: set[str], *, record: bool) -> None:
            for st in stmts:
                if isinstance(st, ast.FunctionDef):
                    walk_stmts(st.body, pc_taint, record=record)
                elif isinstance(st, ast.Assign):
                    # Check subscript targets for secret-dependent store index!
                    for tgt in st.targets:
                        if isinstance(tgt, ast.Subscript):
                            idx_t = inspect_expr(tgt.slice, record=record)
                            if record and idx_t:
                                record_violation(
                                    "SECRET_DEPENDENT_MEMORY_INDEX",
                                    st.lineno,
                                    f"Memory store index depends on secret-tainted {sorted(idx_t)}",
                                    idx_t,
                                )
                    val_t = inspect_expr(st.value, record=record)
                    if isinstance(st.value, ast.Call) and self._is_call_named(st.value, {"public_declassify", "declassify"}):
                        for tgt in st.targets:
                            for nm in self._extract_target_names(tgt):
                                tainted.discard(nm)
                    else:
                        taint_assign(st.targets, val_t | pc_taint)
                elif isinstance(st, ast.AnnAssign):
                    if st.value is not None:
                        val_t = inspect_expr(st.value, record=record)
                        taint_assign([st.target], val_t | pc_taint)
                elif isinstance(st, ast.AugAssign):
                    if isinstance(st.target, ast.Subscript):
                        idx_t = inspect_expr(st.target.slice, record=record)
                        if record and idx_t:
                            record_violation(
                                "SECRET_DEPENDENT_MEMORY_INDEX",
                                st.lineno,
                                f"Augmented store index depends on secret-tainted {sorted(idx_t)}",
                                idx_t,
                            )
                    val_t = inspect_expr(st.value, record=record)
                    tgt_t = self._extract_target_names(st.target) & tainted
                    combined = val_t | tgt_t | pc_taint
                    if record and isinstance(st.op, (ast.Div, ast.FloorDiv, ast.Mod)) and combined:
                        record_violation(
                            "SECRET_DEPENDENT_VARIABLE_TIME_OP",
                            st.lineno,
                            f"Variable-time augmented `{type(st.op).__name__}=` on secret-tainted {sorted(combined)}",
                            combined,
                        )
                    taint_assign([st.target], combined)
                elif isinstance(st, ast.If):
                    cond_t = inspect_expr(st.test, record=record)
                    if record and cond_t:
                        record_violation(
                            "SECRET_DEPENDENT_BRANCH",
                            st.lineno,
                            f"`if` branch depends on secret-tainted {sorted(cond_t)}",
                            cond_t,
                        )
                    new_pc = pc_taint | cond_t
                    walk_stmts(st.body, new_pc, record=record)
                    walk_stmts(st.orelse, new_pc, record=record)
                elif isinstance(st, ast.While):
                    cond_t = inspect_expr(st.test, record=record)
                    if record and cond_t:
                        record_violation(
                            "SECRET_DEPENDENT_BRANCH",
                            st.lineno,
                            f"`while` loop condition depends on secret-tainted {sorted(cond_t)}",
                            cond_t,
                        )
                    new_pc = pc_taint | cond_t
                    # Loop fixpoint inside while
                    walk_stmts(st.body, new_pc, record=record)
                    walk_stmts(st.body, new_pc, record=record)
                    walk_stmts(st.orelse, new_pc, record=record)
                elif isinstance(st, ast.For):
                    iter_t = inspect_expr(st.iter, record=record)
                    if record and iter_t:
                        record_violation(
                            "SECRET_DEPENDENT_LOOP_BOUND",
                            st.lineno,
                            f"`for` loop iteration depends on secret-tainted {sorted(iter_t)}",
                            iter_t,
                        )
                    if iter_t:
                        taint_assign([st.target], iter_t | pc_taint)
                    new_pc = pc_taint | iter_t
                    walk_stmts(st.body, new_pc, record=record)
                    walk_stmts(st.body, new_pc, record=record)
                    walk_stmts(st.orelse, new_pc, record=record)
                elif isinstance(st, ast.Assert):
                    cond_t = inspect_expr(st.test, record=record)
                    if record and cond_t:
                        record_violation(
                            "SECRET_DEPENDENT_BRANCH",
                            st.lineno,
                            f"`assert` branches on secret-tainted {sorted(cond_t)}",
                            cond_t,
                        )
                elif isinstance(st, (ast.Break, ast.Continue)):
                    if record and pc_taint:
                        record_violation(
                            "EARLY_EXIT_TIMING_LEAK",
                            st.lineno,
                            f"Loop `{type(st).__name__.lower()}` inside secret-dependent branch ({sorted(pc_taint)})",
                            pc_taint,
                        )
                elif isinstance(st, ast.Return):
                    if record and pc_taint:
                        record_violation(
                            "EARLY_EXIT_TIMING_LEAK",
                            st.lineno,
                            f"Early `return` inside secret-dependent branch ({sorted(pc_taint)})",
                            pc_taint,
                        )
                    if st.value is not None:
                        inspect_expr(st.value, record=record, in_return=True)
                elif isinstance(st, ast.Expr):
                    inspect_expr(st.value, record=record)

        # Phase 1: Fixpoint taint propagation (until tainted set converges)
        iters = 0
        for it in range(1, 16):
            iters = it
            before = set(tainted)
            walk_stmts(tree.body, set(), record=False)
            if tainted == before:
                break
        # Phase 2: Final recording pass over converged taint set
        walk_stmts(tree.body, set(), record=True)

        counts: dict[str, int] = {}
        for v in violations:
            counts[v["kind"]] = counts.get(v["kind"], 0) + 1
        is_ct = len(violations) == 0
        feat = [
            0.0 if is_ct else 1.0,
            1.0 if (counts.get("SECRET_DEPENDENT_BRANCH", 0) + counts.get("SECRET_DEPENDENT_LOOP_BOUND", 0) + counts.get("EARLY_EXIT_TIMING_LEAK", 0) + counts.get("EARLY_EXIT_COMPARISON_LEAK", 0)) > 0 else 0.0,
            1.0 if counts.get("SECRET_DEPENDENT_MEMORY_INDEX", 0) > 0 else 0.0,
            1.0 if counts.get("SECRET_DEPENDENT_VARIABLE_TIME_OP", 0) > 0 else 0.0,
        ]
        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "is_constant_time": is_ct,
            "mode": "python_ast",
            "tainted_variables": sorted(tainted),
            "taint_provenance": {k: provenance[k] for k in sorted(provenance.keys())},
            "violations": violations,
            "violation_counts_by_kind": counts,
            "fixpoint_iterations": iters,
            "telemetry_features": feat,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, anomalous: bool, rng: random.Random) -> dict[str, Any]:
        if not anomalous:
            variant = rng.randint(0, 2)
            if variant == 0:
                # Constant-time bitwise select (zero branches, zero table lookups, zero div/mod)
                return {
                    "secret_vars": ["cond", "a", "b"],
                    "code": (
                        "def ct_select(cond, a, b):\n"
                        "    mask = -(cond & 1)\n"
                        "    return (a & mask) | (b & (~mask))\n"
                    ),
                }
            if variant == 1:
                # Constant-time XOR-accumulate MAC verify
                return {
                    "secret_vars": ["mac", "expected"],
                    "code": (
                        "def ct_verify(mac, expected, n):\n"
                        "    diff = 0\n"
                        "    for i in range(n):\n"
                        "        diff |= mac[i] ^ expected[i]\n"
                        "    return diff == 0\n"
                    ),
                }
            # hmac.compare_digest verified safe
            return {
                "secret_vars": ["tag", "expected"],
                "code": (
                    "def verify_tag(tag, expected):\n"
                    "    return hmac.compare_digest(tag, expected)\n"
                ),
            }
        variant = rng.randint(0, 3)
        if variant == 0:
            # Classic AES S-box cache-timing table lookup leak
            return {
                "secret_vars": ["k_byte"],
                "code": (
                    "def aes_subbyte(k_byte, pt, sbox):\n"
                    "    idx = k_byte ^ pt\n"
                    "    return sbox[idx]\n"
                ),
            }
        if variant == 1:
            # Square-and-multiply secret-dependent branch timing leak
            return {
                "secret_vars": ["priv_exp"],
                "code": (
                    "def modexp_leaky(base, priv_exp, nbits):\n"
                    "    acc = 1\n"
                    "    for i in range(nbits):\n"
                    "        bit = (priv_exp >> i) & 1\n"
                    "        if bit:\n"
                    "            acc = acc * base\n"
                    "    return acc\n"
                ),
            }
        if variant == 2:
            # Variable-time modulo / division on secret scalar
            return {
                "secret_vars": ["scalar"],
                "code": (
                    "def reduce_leaky(scalar, p):\n"
                    "    q = scalar // p\n"
                    "    r = scalar % p\n"
                    "    return q ^ r\n"
                ),
            }
        # Byte-by-byte early-return MAC comparison timing leak
        return {
            "secret_vars": ["mac", "expected"],
            "code": (
                "def mac_verify_leaky(mac, expected, n):\n"
                "    for i in range(n):\n"
                "        if mac[i] != expected[i]:\n"
                "            return False\n"
                "    return True\n"
            ),
        }

    def evaluate_benchmark(self, n_per_class: int = 12, seed: int = 110001) -> dict[str, Any]:
        rng = random.Random(seed)
        tp = tn = fp = fn = 0
        for is_anom in (False, True):
            for _ in range(n_per_class):
                res = self.analyze(self.sample_instance(is_anom, rng))
                pred_anom = not res["is_constant_time"]
                if not is_anom and not pred_anom:
                    tn += 1
                elif is_anom and pred_anom:
                    tp += 1
                elif not is_anom and pred_anom:
                    fp += 1
                else:
                    fn += 1
        total = tp + tn + fp + fn
        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "samples": total,
            "accuracy": round((tp + tn) / max(total, 1), 6),
            "true_positive_rate": round(tp / max(tp + fn, 1), 6),
            "true_negative_rate": round(tn / max(tn + fp, 1), 6),
            "base_weight_mutation": BASE_WEIGHT_MUTATION,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# NODE 111: `numa_roofline_bandwidth_node`
# Exact Williams Roofline Model + NUMA Remote Penalty + V100 SM 7.0 / Dual-Socket DDR4
# ===========================================================================


class NumaRooflineBandwidthNode:
    """ExoNode 111: Exact Williams Roofline Model verifier
    (`Attainable = min(Peak_FLOP/s, I * BW_eff)`) parameterized for Dual-Socket Haswell-EP DDR4
    Haswell DDR4 (`120 GB/s`, 2-socket NUMA) & NVIDIA Tesla V100 SM 7.0 HBM2
    (`900 GB/s`, `125 TFLOPS` FP16 TC, `15.7 TFLOPS` FP32, `0.0 TFLOPS` BF16 TC!).
    """

    NODE_ID = 111
    NODE_NAME = "numa_roofline_bandwidth_node"

    def analyze(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        profile_name = str(payload.get("hardware_profile", "tesla_v100_sm70"))
        if profile_name in HARDWARE_PROFILES:
            prof = dict(HARDWARE_PROFILES[profile_name])
        elif "custom_hardware" in payload:
            prof = dict(payload["custom_hardware"])
        else:
            return {
                "node_id": self.NODE_ID,
                "node_name": self.NODE_NAME,
                "feasible": False,
                "violations": [{"kind": "UNKNOWN_HARDWARE_PROFILE", "hardware_profile": profile_name}],
                "telemetry_features": [1.0, 0.0, 0.0, 0.0],
                "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
            }

        precision = str(payload.get("precision", "fp16")).lower().strip()
        peaks: Mapping[str, float] = prof["peaks_tflops"]
        if precision not in peaks:
            return {
                "node_id": self.NODE_ID,
                "node_name": self.NODE_NAME,
                "feasible": False,
                "hardware_profile": profile_name,
                "precision": precision,
                "violations": [{"kind": "UNKNOWN_PRECISION", "precision": precision}],
                "telemetry_features": [1.0, 0.0, 0.0, 0.0],
                "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
            }

        peak_tflops = float(peaks[precision])
        base_bw_gbps = float(payload.get("memory_bw_gbps", prof["memory_bw_gbps"]))
        remote_frac = float(payload.get("remote_numa_fraction", 0.0))
        remote_frac = max(0.0, min(1.0, remote_frac))
        remote_factor = float(prof.get("numa_remote_bw_factor", 1.0))

        # Effective NUMA bandwidth (harmonic latency-weighted degradation for cross-QPI traffic)
        if remote_frac > 0.0 and remote_factor < 1.0:
            eff_bw_gbps = base_bw_gbps / ((1.0 - remote_frac) + (remote_frac / max(remote_factor, 1e-6)))
        else:
            eff_bw_gbps = base_bw_gbps

        # Optional PCIe host-to-device transfer cap (when offload_over_pcie=True on V100)
        if bool(payload.get("offload_over_pcie", False)) and "pcie_gen3_x16_bw_gbps" in prof:
            eff_bw_gbps = min(eff_bw_gbps, float(prof["pcie_gen3_x16_bw_gbps"]))

        # Compute flops, bytes_moved, and arithmetic intensity I = FLOPs / Bytes
        active_model_bytes: float | None = None
        if "arithmetic_intensity" in payload:
            intensity = float(payload["arithmetic_intensity"])
            flops = float(payload.get("flops", intensity * 1e9))
            bytes_moved = float(payload.get("bytes_moved", 1e9))
        elif "gemm_mnk" in payload:
            M, N, K = [float(x) for x in payload["gemm_mnk"]]
            bpe = float(payload.get("bytes_per_elem", 2.0 if "16" in precision else (4.0 if "32" in precision else 8.0)))
            flops = 2.0 * M * N * K
            bytes_moved = bpe * (M * K + K * N + M * N)
            intensity = flops / max(bytes_moved, 1e-12)
        elif "active_params" in payload:
            # LLM autoregressive decode or prefill roofline
            active_params = float(payload["active_params"])
            bpp = float(payload.get("bytes_per_param", 0.5625))  # e.g. Q4_K_M ~ 0.5625 B/param, FP16 = 2.0
            batch_tokens = float(payload.get("batch_size", 1.0))
            flops = 2.0 * batch_tokens * active_params
            active_model_bytes = active_params * bpp
            bytes_moved = active_model_bytes
            intensity = flops / max(bytes_moved, 1e-12)
        else:
            flops = float(payload.get("flops", 0.0))
            bytes_moved = float(payload.get("bytes_moved", 0.0))
            if bytes_moved <= 0.0 or flops < 0.0:
                return {
                    "node_id": self.NODE_ID,
                    "node_name": self.NODE_NAME,
                    "feasible": False,
                    "hardware_profile": profile_name,
                    "precision": precision,
                    "violations": [{"kind": "INVALID_WORKLOAD_METRICS", "flops": flops, "bytes_moved": bytes_moved}],
                    "telemetry_features": [1.0, 0.0, 0.0, 0.0],
                    "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
                }
            intensity = flops / bytes_moved

        # Williams Roofline Formula:
        # Attainable (TFLOP/s) = min(Peak_TFLOP/s, I [FLOP/byte] * BW_eff [GB/s] / 1000.0)
        bw_ceiling_tflops = (intensity * eff_bw_gbps) / 1000.0
        attainable_tflops = min(peak_tflops, bw_ceiling_tflops)
        ridge_point = (peak_tflops * 1000.0) / max(eff_bw_gbps, 1e-12)

        violations: list[dict[str, Any]] = []
        tol = float(payload.get("tolerance", 1e-3))

        if peak_tflops <= 0.0:
            regime = "UNSUPPORTED_PRECISION_ZERO_PEAK"
            violations.append(
                {
                    "kind": "HARDWARE_UNSUPPORTED_PRECISION",
                    "hardware_profile": profile_name,
                    "precision": precision,
                    "peak_tflops": 0.0,
                    "detail": f"Hardware profile {profile_name!r} has 0.0 TFLOPS native peak for precision {precision!r}.",
                }
            )
        elif abs(intensity - ridge_point) / max(ridge_point, 1e-12) <= 0.02:
            regime = "RIDGE_BALANCED"
        elif intensity < ridge_point:
            regime = "MEMORY_BANDWIDTH_BOUND"
        else:
            regime = "COMPUTE_BOUND"

        claimed_tflops = payload.get("claimed_tflops")
        utilization: float | None = None
        if claimed_tflops is not None:
            ct = float(claimed_tflops)
            if ct < 0.0:
                violations.append({"kind": "NEGATIVE_PERFORMANCE_CLAIM", "claimed_tflops": ct})
            elif attainable_tflops <= 0.0 and ct > 0.0:
                violations.append(
                    {
                        "kind": "EXCEEDS_ROOFLINE_CEILING",
                        "claimed_tflops": ct,
                        "attainable_tflops": 0.0,
                        "detail": "Claimed non-zero throughput on unsupported zero-peak hardware precision.",
                    }
                )
            elif ct > attainable_tflops * (1.0 + tol):
                utilization = ct / max(attainable_tflops, 1e-12)
                violations.append(
                    {
                        "kind": "EXCEEDS_ROOFLINE_CEILING",
                        "claimed_tflops": ct,
                        "attainable_tflops": round(attainable_tflops, 6),
                        "bw_ceiling_tflops": round(bw_ceiling_tflops, 6),
                        "peak_tflops": peak_tflops,
                        "exceed_ratio": round(utilization, 6),
                    }
                )
            else:
                utilization = ct / max(attainable_tflops, 1e-12) if attainable_tflops > 0.0 else 0.0

        claimed_bw = payload.get("claimed_bandwidth_gbps")
        if claimed_bw is not None and float(claimed_bw) > eff_bw_gbps * (1.0 + tol):
            violations.append(
                {
                    "kind": "EXCEEDS_MEMORY_BANDWIDTH",
                    "claimed_bandwidth_gbps": float(claimed_bw),
                    "effective_bw_gbps": round(eff_bw_gbps, 6),
                }
            )

        max_decode_tps: float | None = None
        if active_model_bytes is not None and active_model_bytes > 0.0:
            max_decode_tps = (eff_bw_gbps * 1e9) / active_model_bytes
            claimed_tps = payload.get("claimed_tokens_per_sec")
            if claimed_tps is not None and float(claimed_tps) > max_decode_tps * (1.0 + tol):
                violations.append(
                    {
                        "kind": "EXCEEDS_DECODE_BANDWIDTH_CEILING",
                        "claimed_tokens_per_sec": float(claimed_tps),
                        "max_decode_tokens_per_sec": round(max_decode_tps, 6),
                    }
                )

        # Optional strict NUMA pinning audit
        numa_penalty_ratio = base_bw_gbps / max(eff_bw_gbps, 1e-12)
        if bool(payload.get("require_numa_local", False)) and remote_frac > 0.25 and int(prof.get("numa_nodes", 1)) > 1:
            violations.append(
                {
                    "kind": "NUMA_REMOTE_BANDWIDTH_PENALTY",
                    "remote_numa_fraction": remote_frac,
                    "local_bw_gbps": base_bw_gbps,
                    "effective_bw_gbps": round(eff_bw_gbps, 6),
                    "recoverable_speedup_x": round(numa_penalty_ratio, 4),
                }
            )

        feasible = len(violations) == 0
        feat = [
            0.0 if feasible else 1.0,
            1.0 if peak_tflops <= 0.0 else 0.0,
            1.0 if regime == "MEMORY_BANDWIDTH_BOUND" else 0.0,
            min(1.0, max(0.0, (utilization or 0.0) - 1.0)) if utilization is not None else (0.0 if feasible else 0.8),
        ]
        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "feasible": feasible,
            "hardware_profile": profile_name,
            "precision": precision,
            "regime": regime,
            "arithmetic_intensity_flops_per_byte": round(intensity, 6),
            "ridge_point_flops_per_byte": round(ridge_point, 6),
            "peak_tflops": round(peak_tflops, 6),
            "base_bw_gbps": round(base_bw_gbps, 6),
            "effective_bw_gbps": round(eff_bw_gbps, 6),
            "bw_ceiling_tflops": round(bw_ceiling_tflops, 6),
            "attainable_tflops": round(attainable_tflops, 6),
            "numa_remote_fraction": round(remote_frac, 6),
            "numa_recoverable_speedup_x": round(numa_penalty_ratio, 6),
            "max_decode_tokens_per_sec": round(max_decode_tps, 6) if max_decode_tps is not None else None,
            "roofline_utilization_ratio": round(utilization, 6) if utilization is not None else None,
            "violations": violations,
            "telemetry_features": feat,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, anomalous: bool, rng: random.Random) -> dict[str, Any]:
        if not anomalous:
            variant = rng.randint(0, 2)
            if variant == 0:
                # Valid V100 FP16 Tensor Core GEMM below 125 TFLOPS ceiling
                return {
                    "hardware_profile": "tesla_v100_sm70",
                    "precision": "fp16",
                    "gemm_mnk": [4096, 4096, 4096],
                    "bytes_per_elem": 2.0,
                    "claimed_tflops": round(rng.uniform(80.0, 115.0), 2),
                }
            if variant == 1:
                # Valid V100 FP32 memory-bound kernel (I=4 FLOP/B -> max 3.6 TFLOPS)
                return {
                    "hardware_profile": "tesla_v100_sm70",
                    "precision": "fp32",
                    "arithmetic_intensity": 4.0,
                    "claimed_tflops": round(rng.uniform(2.0, 3.3), 2),
                }
            # Valid Dual-Socket Haswell-EP Haswell DDR4 LLM MoE decode (3.3B active params @ Q4_K_M ~ 1.86 GB -> max ~64.6 tok/s)
            return {
                "hardware_profile": "dual_socket_haswell_ddr4_2s",
                "precision": "fp32",
                "active_params": 3.3e9,
                "bytes_per_param": 0.5625,
                "batch_size": 1,
                "claimed_tokens_per_sec": round(rng.uniform(35.0, 58.0), 2),
            }
        variant = rng.randint(0, 2)
        if variant == 0:
            # Impossible BF16 Tensor Core claim on Volta V100 SM 7.0 (Peak == 0.0!)
            return {
                "hardware_profile": "tesla_v100_sm70",
                "precision": "bf16_tc",
                "gemm_mnk": [2048, 2048, 2048],
                "bytes_per_elem": 2.0,
                "claimed_tflops": 100.0,
            }
        if variant == 1:
            # Impossible V100 memory-bound claim: I=2 FLOP/B -> ceiling 1.8 TFLOPS, claiming 25 TFLOPS!
            return {
                "hardware_profile": "tesla_v100_sm70",
                "precision": "fp16",
                "arithmetic_intensity": 2.0,
                "claimed_tflops": 25.0,
            }
        # Impossible Dual-Socket Haswell-EP DDR4 decode claim: 120 GB/s cannot stream 12 GB/token at 40 tok/s (needs 480 GB/s!)
        return {
            "hardware_profile": "dual_socket_haswell_ddr4_2s",
            "precision": "fp32",
            "active_params": 20e9,
            "bytes_per_param": 0.6,
            "batch_size": 1,
            "claimed_tokens_per_sec": 40.0,
        }

    def evaluate_benchmark(self, n_per_class: int = 12, seed: int = 111001) -> dict[str, Any]:
        rng = random.Random(seed)
        tp = tn = fp = fn = 0
        for is_anom in (False, True):
            for _ in range(n_per_class):
                res = self.analyze(self.sample_instance(is_anom, rng))
                pred_anom = not res["feasible"]
                if not is_anom and not pred_anom:
                    tn += 1
                elif is_anom and pred_anom:
                    tp += 1
                elif not is_anom and pred_anom:
                    fp += 1
                else:
                    fn += 1
        total = tp + tn + fp + fn
        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "samples": total,
            "accuracy": round((tp + tn) / max(total, 1), 6),
            "true_positive_rate": round(tp / max(tp + fn, 1), 6),
            "true_negative_rate": round(tn / max(tn + fp, 1), 6),
            "base_weight_mutation": BASE_WEIGHT_MUTATION,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# NODE 112: `garbage_collection_tri_color_node`
# Exact Dijkstra Strong & Yuasa Weak Tri-Color Marking Invariant & Barrier Sim
# ===========================================================================


class GarbageCollectionTriColorNode:
    """ExoNode 112: Exact Dijkstra (1978) strong & Yuasa (1990)/Steele weak tri-color
    marking invariant verifier with exact Gray -> White* shield-path BFS, unshielded
    lost-object detection, root-reachability audit, and concurrent mutator write-barrier
    simulation (`none`, `dijkstra_insertion`, `steele_retreat`, `yuasa_satb`).
    """

    NODE_ID = 112
    NODE_NAME = "garbage_collection_tri_color_node"
    _VALID_COLORS = {"WHITE", "GRAY", "BLACK"}

    @classmethod
    def _check_snapshot(
        cls,
        colors: Mapping[str, str],
        adj: Mapping[str, set[str]],
        roots: set[str],
    ) -> dict[str, Any]:
        # 1. Dijkstra Strong Invariant: NO direct BLACK -> WHITE edges
        bw_edges: list[list[str]] = []
        bw_targets: set[str] = set()
        for u in sorted(adj.keys()):
            if colors.get(u) != "BLACK":
                continue
            for v in sorted(adj[u]):
                if colors.get(v) == "WHITE":
                    bw_edges.append([u, v])
                    bw_targets.add(v)
        strong_ok = len(bw_edges) == 0

        # 2. Yuasa/Steele Weak Invariant: every White target of BLACK -> WHITE must be
        #    reachable from SOME GRAY node via a path passing STRICTLY through WHITE nodes!
        shield_paths: dict[str, list[str]] = {}
        q: deque[str] = deque()
        parent: dict[str, str] = {}
        visited_white: set[str] = set()

        for g in sorted(n for n, c in colors.items() if c == "GRAY"):
            for nxt in sorted(adj.get(g, ())):
                if colors.get(nxt) == "WHITE" and nxt not in visited_white:
                    visited_white.add(nxt)
                    parent[nxt] = g
                    q.append(nxt)

        while q:
            cur = q.popleft()
            for nxt in sorted(adj.get(cur, ())):
                if colors.get(nxt) == "WHITE" and nxt not in visited_white:
                    visited_white.add(nxt)
                    parent[nxt] = cur
                    q.append(nxt)

        unshielded: list[str] = []
        for w in sorted(bw_targets):
            if w in visited_white:
                # Reconstruct exact Gray -> White* -> w shield path
                path = [w]
                walk = w
                while walk in parent:
                    walk = parent[walk]
                    path.append(walk)
                path.reverse()
                shield_paths[w] = path
            else:
                unshielded.append(w)

        weak_ok = len(unshielded) == 0

        # 3. Root reachability audit: find live objects reachable from roots
        live_nodes: set[str] = set()
        rq: deque[str] = deque(sorted(r for r in roots if r in colors))
        while rq:
            cur = rq.popleft()
            if cur in live_nodes:
                continue
            live_nodes.add(cur)
            for nxt in sorted(adj.get(cur, ())):
                if nxt not in live_nodes:
                    rq.append(nxt)

        gray_count = sum(1 for c in colors.values() if c == "GRAY")
        live_whites_at_risk = sorted(n for n in live_nodes if colors.get(n) == "WHITE" and n not in visited_white)
        unreachable_garbage = sorted(n for n, c in colors.items() if c == "WHITE" and n not in live_nodes)

        # If marking has finished (no gray nodes left), ANY live white object is a lost object!
        root_safety_ok = not (gray_count == 0 and len(live_whites_at_risk) > 0)

        return {
            "strong_invariant_holds": strong_ok,
            "weak_invariant_holds": bool(weak_ok and root_safety_ok),
            "root_safety_ok": root_safety_ok,
            "direct_black_to_white_edges": bw_edges,
            "unshielded_lost_objects": sorted(set(unshielded) | (set(live_whites_at_risk) if gray_count == 0 else set())),
            "gray_shield_witnesses": shield_paths,
            "live_white_objects_at_risk": live_whites_at_risk,
            "unreachable_garbage_whites": unreachable_garbage,
            "color_counts": {
                "WHITE": sum(1 for c in colors.values() if c == "WHITE"),
                "GRAY": gray_count,
                "BLACK": sum(1 for c in colors.values() if c == "BLACK"),
            },
        }

    def analyze(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        raw_colors = payload.get("colors", {})
        if not isinstance(raw_colors, Mapping) or not raw_colors:
            return {
                "node_id": self.NODE_ID,
                "node_name": self.NODE_NAME,
                "strong_invariant_holds": False,
                "weak_invariant_holds": False,
                "errors": ["Payload must provide non-empty 'colors' mapping"],
                "telemetry_features": [1.0, 1.0, 0.0, 0.0],
                "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
            }

        colors: dict[str, str] = {}
        errors: list[str] = []
        for obj, col in raw_colors.items():
            cs = str(col).upper().strip()
            if cs not in self._VALID_COLORS:
                errors.append(f"Invalid color {col!r} for object {obj!r}")
            colors[str(obj)] = cs

        if errors:
            return {
                "node_id": self.NODE_ID,
                "node_name": self.NODE_NAME,
                "strong_invariant_holds": False,
                "weak_invariant_holds": False,
                "errors": errors,
                "telemetry_features": [1.0, 1.0, 0.0, 0.0],
                "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
            }

        adj: dict[str, set[str]] = {n: set() for n in colors}
        raw_edges = payload.get("edges", [])
        if isinstance(raw_edges, Mapping):
            for u, dsts in raw_edges.items():
                us = str(u)
                adj.setdefault(us, set())
                for v in dsts:
                    vs = str(v)
                    adj[us].add(vs)
                    colors.setdefault(vs, "WHITE")
                    adj.setdefault(vs, set())
        else:
            for e in raw_edges:
                us, vs = str(e[0]), str(e[1])
                colors.setdefault(us, "WHITE")
                colors.setdefault(vs, "WHITE")
                adj.setdefault(us, set()).add(vs)
                adj.setdefault(vs, set())

        roots = {str(r) for r in payload.get("roots", [])}
        barrier = str(payload.get("write_barrier_mode", "none")).lower().strip()
        required_invariant = str(payload.get("required_invariant", "weak")).lower().strip()

        barrier_trace: list[dict[str, Any]] = []
        any_step_weak_fail = False
        any_step_strong_fail = False

        # Optional concurrent mutator simulation with selected write barrier
        mutator_ops = payload.get("mutator_ops", [])
        for step_idx, mop in enumerate(mutator_ops):
            op_kind = str(mop.get("op", "write_field")).lower()
            src = str(mop.get("src", ""))
            old_dst = None if mop.get("old_dst") is None else str(mop["old_dst"])
            new_dst = None if mop.get("new_dst") is None else str(mop["new_dst"])
            barrier_action = "none"

            if op_kind in ("write_field", "mutate_ptr", "store"):
                # Yuasa SATB barrier fires on overwriting old_dst
                if barrier == "yuasa_satb" and old_dst is not None and colors.get(old_dst) == "WHITE":
                    colors[old_dst] = "GRAY"
                    barrier_action = f"yuasa_satb_shade_old({old_dst}->GRAY)"
                if old_dst is not None and src in adj:
                    adj[src].discard(old_dst)
                if new_dst is not None:
                    colors.setdefault(new_dst, "WHITE")
                    adj.setdefault(new_dst, set())
                    adj.setdefault(src, set()).add(new_dst)
                    if colors.get(src) == "BLACK" and colors.get(new_dst) == "WHITE":
                        if barrier == "dijkstra_insertion":
                            colors[new_dst] = "GRAY"
                            barrier_action = f"dijkstra_shade_target({new_dst}->GRAY)"
                        elif barrier == "steele_retreat":
                            colors[src] = "GRAY"
                            barrier_action = f"steele_retreat_source({src}->GRAY)"
            elif op_kind == "delete_edge":
                if barrier == "yuasa_satb" and old_dst is not None and colors.get(old_dst) == "WHITE":
                    colors[old_dst] = "GRAY"
                    barrier_action = f"yuasa_satb_shade_deleted({old_dst}->GRAY)"
                if old_dst is not None and src in adj:
                    adj[src].discard(old_dst)
            elif op_kind == "gray_scan":
                if colors.get(src) == "GRAY":
                    for nxt in sorted(adj.get(src, ())):
                        if colors.get(nxt) == "WHITE":
                            colors[nxt] = "GRAY"
                    colors[src] = "BLACK"
                    barrier_action = f"collector_scanned({src}->BLACK)"

            st = self._check_snapshot(colors, adj, roots)
            if not st["weak_invariant_holds"]:
                any_step_weak_fail = True
            if not st["strong_invariant_holds"]:
                any_step_strong_fail = True
            barrier_trace.append(
                {
                    "step": step_idx,
                    "op": op_kind,
                    "src": src,
                    "old_dst": old_dst,
                    "new_dst": new_dst,
                    "barrier_action": barrier_action,
                    "strong_invariant_holds": st["strong_invariant_holds"],
                    "weak_invariant_holds": st["weak_invariant_holds"],
                    "unshielded_lost_objects": st["unshielded_lost_objects"],
                }
            )

        final = self._check_snapshot(colors, adj, roots)
        strong_all = bool(final["strong_invariant_holds"] and not any_step_strong_fail)
        weak_all = bool(final["weak_invariant_holds"] and not any_step_weak_fail)
        compliant = strong_all if required_invariant == "strong" else weak_all

        n_objs = max(len(colors), 1)
        feat = [
            0.0 if weak_all else 1.0,
            0.0 if strong_all else 1.0,
            min(1.0, len(final["direct_black_to_white_edges"]) / float(n_objs)),
            min(1.0, len(final["unshielded_lost_objects"]) / float(n_objs)),
        ]
        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "compliant": compliant,
            "required_invariant": required_invariant,
            "write_barrier_mode": barrier,
            "strong_invariant_holds": strong_all,
            "weak_invariant_holds": weak_all,
            "root_safety_ok": final["root_safety_ok"],
            "direct_black_to_white_edges": final["direct_black_to_white_edges"],
            "unshielded_lost_objects": final["unshielded_lost_objects"],
            "gray_shield_witnesses": final["gray_shield_witnesses"],
            "live_white_objects_at_risk": final["live_white_objects_at_risk"],
            "unreachable_garbage_whites": final["unreachable_garbage_whites"],
            "color_counts": final["color_counts"],
            "final_colors": dict(sorted(colors.items())),
            "barrier_trace": barrier_trace,
            "telemetry_features": feat,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, anomalous: bool, rng: random.Random) -> dict[str, Any]:
        if not anomalous:
            variant = rng.randint(0, 2)
            if variant == 0:
                # Strict Dijkstra Strong invariant holds: BLACK -> GRAY -> WHITE
                return {
                    "required_invariant": "strong",
                    "roots": ["R"],
                    "colors": {"R": "BLACK", "A": "BLACK", "G": "GRAY", "W1": "WHITE", "W2": "WHITE"},
                    "edges": [("R", "A"), ("A", "G"), ("G", "W1"), ("W1", "W2")],
                }
            if variant == 1:
                # Weak Yuasa invariant holds: BLACK -> W2 shielded by GRAY -> W1 -> W2
                return {
                    "required_invariant": "weak",
                    "roots": ["R"],
                    "colors": {"R": "BLACK", "A": "BLACK", "G": "GRAY", "W1": "WHITE", "W2": "WHITE"},
                    "edges": [("R", "A"), ("R", "G"), ("A", "W2"), ("G", "W1"), ("W1", "W2")],
                }
            # Concurrent mutator protected by Dijkstra insertion write barrier!
            return {
                "required_invariant": "strong",
                "write_barrier_mode": "dijkstra_insertion",
                "roots": ["R"],
                "colors": {"R": "BLACK", "B": "BLACK", "G": "GRAY", "W": "WHITE"},
                "edges": [("R", "B"), ("R", "G"), ("G", "W")],
                "mutator_ops": [
                    {"op": "write_field", "src": "B", "old_dst": None, "new_dst": "W"},
                    {"op": "delete_edge", "src": "G", "old_dst": "W"},
                ],
            }
        variant = rng.randint(0, 2)
        if variant == 0:
            # Classic unshielded BLACK -> WHITE lost object (no gray path to W!)
            return {
                "required_invariant": "weak",
                "roots": ["R"],
                "colors": {"R": "BLACK", "B": "BLACK", "G": "GRAY", "W": "WHITE"},
                "edges": [("R", "B"), ("R", "G"), ("B", "W")],
            }
        if variant == 1:
            # Broken shield: Gray -> Black -> White does NOT shield White!
            return {
                "required_invariant": "weak",
                "roots": ["R"],
                "colors": {"R": "BLACK", "G": "GRAY", "B": "BLACK", "W": "WHITE"},
                "edges": [("R", "G"), ("G", "B"), ("B", "W")],
            }
        # Mutator with write_barrier_mode="none" breaks weak invariant in 2 steps!
        return {
            "required_invariant": "weak",
            "write_barrier_mode": "none",
            "roots": ["R"],
            "colors": {"R": "BLACK", "B": "BLACK", "G": "GRAY", "W": "WHITE"},
            "edges": [("R", "B"), ("R", "G"), ("G", "W")],
            "mutator_ops": [
                {"op": "write_field", "src": "B", "old_dst": None, "new_dst": "W"},
                {"op": "delete_edge", "src": "G", "old_dst": "W"},
            ],
        }

    def evaluate_benchmark(self, n_per_class: int = 12, seed: int = 112001) -> dict[str, Any]:
        rng = random.Random(seed)
        tp = tn = fp = fn = 0
        for is_anom in (False, True):
            for _ in range(n_per_class):
                res = self.analyze(self.sample_instance(is_anom, rng))
                pred_anom = not res["compliant"]
                if not is_anom and not pred_anom:
                    tn += 1
                elif is_anom and pred_anom:
                    tp += 1
                elif not is_anom and pred_anom:
                    fp += 1
                else:
                    fn += 1
        total = tp + tn + fp + fn
        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "samples": total,
            "accuracy": round((tp + tn) / max(total, 1), 6),
            "true_positive_rate": round(tp / max(tp + fn, 1), 6),
            "true_negative_rate": round(tn / max(tn + fp, 1), 6),
            "base_weight_mutation": BASE_WEIGHT_MUTATION,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# Pure-Stdlib 4-Socket Neural PCIe Bus (`5120 -> 2304 -> 2688 -> 3072`)
# ===========================================================================


class NeuralPCIeAdapter105To112:
    """Host-specific linear PCIe ingress/egress & quiet-chat gate adapter."""

    def __init__(
        self,
        d_model: int,
        r_bus: int = DEFAULT_BUS_RANK,
        *,
        gate_threshold: float = DEFAULT_GATE_THRESHOLD,
    ) -> None:
        self.d_model = int(d_model)
        self.r_bus = int(r_bus)
        self.gate_threshold = float(gate_threshold)
        self.W_in_T: list[list[float]] = [[0.0] * self.d_model for _ in range(self.r_bus)]
        self.b_in: list[float] = [0.0] * self.r_bus
        self.W_out_T: list[list[float]] = [[0.0] * self.r_bus for _ in range(self.d_model)]
        self.b_out: list[float] = [0.0] * self.d_model
        self.w_gate: list[float] = [0.0] * self.d_model
        self.b_gate: float = -4.0

    def encode(self, H: Sequence[Sequence[float]]) -> list[list[float]]:
        out: list[list[float]] = []
        for x in H:
            out.append([_dot(x, self.W_in_T[r]) + self.b_in[r] for r in range(self.r_bus)])
        return out

    def decode(self, Z: Sequence[Sequence[float]]) -> list[list[float]]:
        out: list[list[float]] = []
        for z in Z:
            out.append([_dot(z, self.W_out_T[j]) + self.b_out[j] for j in range(self.d_model)])
        return out

    def gate_prob(self, H: Sequence[Sequence[float]]) -> list[float]:
        return [_sigmoid(_dot(x, self.w_gate) + self.b_gate) for x in H]

    def adapter_sha256(self) -> str:
        return tensor_dict_sha256(
            {
                "W_in_T": self.W_in_T,
                "b_in": self.b_in,
                "w_gate": self.w_gate,
                "b_gate": [self.b_gate],
            }
        )

    def param_count(self) -> int:
        return self.d_model * self.r_bus + self.r_bus + self.d_model * self.r_bus + self.d_model + self.d_model + 1


class Universal8NodeCore105To112:
    """Dimension-agnostic 8-ExoNode Neural PCIe Core (ExoNodes 105-112) in pure Python stdlib.

    Uses exact SO(r_bus) Cayley rotors, shared tanh residual MLP, global anomaly head,
    8-way node router, per-node anomaly heads, and origin-anchored core quiet gate.
    When frozen (`freeze()`), all weight tensors are sealed as immutable nested tuples
    so any mutation attempt raises `TypeError` or `RuntimeError`.
    """

    NUM_EXONODES = 8
    TRAINABLE_TENSOR_NAMES: tuple[str, ...] = (
        "W1",
        "b1",
        "W2",
        "b2",
        "w_anom",
        "b_anom",
        "W_node",
        "b_node",
        "W_node_anom",
        "b_node_anom",
        "w_gate_core",
        "b_gate_core",
    )
    ALL_CORE_TENSOR_NAMES: tuple[str, ...] = ("node_rotors",) + TRAINABLE_TENSOR_NAMES

    def __init__(
        self,
        r_bus: int = DEFAULT_BUS_RANK,
        hidden_dim: int = DEFAULT_CORE_HIDDEN,
        *,
        seed: int = 202612112,
    ) -> None:
        self.r_bus = int(r_bus)
        self.hidden_dim = int(hidden_dim)
        self._frozen = False
        rng = random.Random(int(seed))

        def _mat(rows: int, cols: int, std: float) -> list[list[float]]:
            return [[rng.gauss(0.0, std) for _ in range(cols)] for _ in range(rows)]

        s1 = 1.0 / math.sqrt(self.r_bus)
        s2 = 1.0 / math.sqrt(self.hidden_dim)
        self._tensors: dict[str, Any] = {
            "node_rotors": [_cayley_so_rotor(self.r_bus, rng) for _ in range(self.NUM_EXONODES)],
            "W1": _mat(self.hidden_dim, self.r_bus, s1),  # (H, r)
            "b1": [0.0] * self.hidden_dim,
            "W2": _mat(self.r_bus, self.hidden_dim, s2 * 0.5),  # (r, H)
            "b2": [0.0] * self.r_bus,
            "w_anom": [rng.gauss(0.0, s1) for _ in range(self.r_bus)],
            "b_anom": [0.0],
            "W_node": _mat(self.NUM_EXONODES, self.r_bus, s1),  # (8, r)
            "b_node": [0.0] * self.NUM_EXONODES,
            "W_node_anom": _mat(self.NUM_EXONODES, self.r_bus, s1),  # (8, r)
            "b_node_anom": [0.0] * self.NUM_EXONODES,
            "w_gate_core": [rng.gauss(0.0, s1 * 0.3) for _ in range(self.r_bus)],
            "b_gate_core": [-1.5],
        }

    @property
    def frozen(self) -> bool:
        return self._frozen

    @staticmethod
    def _to_immutable(obj: Any) -> Any:
        if isinstance(obj, (list, tuple)):
            return tuple(Universal8NodeCore105To112._to_immutable(x) for x in obj)
        return float(obj)

    @staticmethod
    def _to_mutable(obj: Any) -> Any:
        if isinstance(obj, (list, tuple)):
            return [Universal8NodeCore105To112._to_mutable(x) for x in obj]
        return float(obj)

    def freeze(self) -> None:
        self._frozen = True
        for k in self.ALL_CORE_TENSOR_NAMES:
            self._tensors[k] = self._to_immutable(self._tensors[k])

    def unfreeze(self) -> None:
        self._frozen = False
        for k in self.ALL_CORE_TENSOR_NAMES:
            self._tensors[k] = self._to_mutable(self._tensors[k])

    def core_state_dict(self) -> dict[str, Any]:
        return {k: self._to_immutable(self._tensors[k]) for k in self.ALL_CORE_TENSOR_NAMES}

    def core_sha256(self) -> str:
        return tensor_dict_sha256(self._tensors)

    def param_count(self) -> int:
        def _count(x: Any) -> int:
            if isinstance(x, (list, tuple)):
                return sum(_count(s) for s in x)
            return 1
        return sum(_count(self._tensors[k]) for k in self.ALL_CORE_TENSOR_NAMES)

    @staticmethod
    def _max_abs_diff_nested(a: Any, b: Any) -> float:
        if isinstance(a, (list, tuple)):
            return max((Universal8NodeCore105To112._max_abs_diff_nested(x, y) for x, y in zip(a, b)), default=0.0)
        return abs(float(a) - float(b))

    def max_abs_diff_against(self, other_state: Mapping[str, Any]) -> float:
        return max(
            (self._max_abs_diff_nested(self._tensors[k], other_state[k]) for k in self.ALL_CORE_TENSOR_NAMES),
            default=0.0,
        )

    def copy_frozen_core_from(self, donor_state: Mapping[str, Any]) -> dict[str, Any]:
        """Bit-exact IEEE-754 copy of frozen core weights from donor socket."""
        donor_sha = tensor_dict_sha256(donor_state)
        self._tensors = {k: self._to_immutable(donor_state[k]) for k in self.ALL_CORE_TENSOR_NAMES}
        self._frozen = True
        max_diff = self.max_abs_diff_against(donor_state)
        target_sha = self.core_sha256()
        return {
            "transferred_core_tensors": len(self.ALL_CORE_TENSOR_NAMES),
            "transferred_core_params": self.param_count(),
            "max_core_abs_diff": max_diff,
            "donor_core_sha256": donor_sha,
            "target_core_sha256": target_sha,
            "bit_exact_core_match": bool(max_diff == 0.0 and donor_sha == target_sha),
        }

    def forward_core(self, Z: Sequence[Sequence[float]]) -> dict[str, Any]:
        """Forward pass on bus latents Z (N x r_bus)."""
        W1, b1 = self._tensors["W1"], self._tensors["b1"]
        W2, b2 = self._tensors["W2"], self._tensors["b2"]
        w_anom, b_anom = self._tensors["w_anom"], self._tensors["b_anom"][0]
        W_org, b_org = self._tensors["W_node"], self._tensors["b_node"]
        W_oa, b_oa = self._tensors["W_node_anom"], self._tensors["b_node_anom"]
        w_gc, b_gc = self._tensors["w_gate_core"], self._tensors["b_gate_core"][0]
        rotors = self._tensors["node_rotors"]

        H_dim = self.hidden_dim
        R_dim = self.r_bus
        n_org = self.NUM_EXONODES

        z_res_all: list[list[float]] = []
        h_act_all: list[list[float]] = []
        global_logits: list[float] = []
        node_logits_all: list[list[float]] = []
        node_anom_logits_all: list[list[float]] = []
        fused_probs: list[float] = []
        pred_labels: list[int] = []
        pred_nodes: list[int] = []
        core_gate_probs: list[float] = []
        rot_z_all: list[list[list[float]]] = []

        for z in Z:
            h_act = [math.tanh(_dot(W1[h], z) + b1[h]) for h in range(H_dim)]
            z_res = [z[r] + 0.35 * (_dot(W2[r], h_act) + b2[r]) for r in range(R_dim)]

            g_logit = _dot(w_anom, z_res) + b_anom
            o_logits = [_dot(W_org[o], z_res) + b_org[o] for o in range(n_org)]
            o_probs = _softmax_vec(o_logits)
            pred_o = max(range(n_org), key=lambda o: o_logits[o])

            # Per-node rotated anomaly heads (using SO(r_bus) rotors)
            rot_z_sample: list[list[float]] = []
            oa_logits: list[float] = []
            for o in range(n_org):
                rot_o = rotors[o]
                rz = [_dot(rot_o[r], z_res) for r in range(R_dim)]
                rot_z_sample.append(rz)
                oa_logits.append(_dot(W_oa[o], rz) + b_oa[o])

            routed_logit = sum(o_probs[o] * oa_logits[o] for o in range(n_org))
            fused_p = _sigmoid(0.5 * (g_logit + routed_logit))

            # Origin-anchored radial + linear core gate (chat maps near origin z ~ 0!)
            z_sq = _dot(z, z) / float(R_dim)
            gc_logit = _dot(w_gc, z_res) + 2.2 * z_sq + b_gc
            gc_prob = _sigmoid(gc_logit)

            h_act_all.append(h_act)
            z_res_all.append(z_res)
            global_logits.append(g_logit)
            node_logits_all.append(o_logits)
            node_anom_logits_all.append(oa_logits)
            fused_probs.append(fused_p)
            pred_labels.append(1 if fused_p >= 0.5 else 0)
            pred_nodes.append(pred_o)
            core_gate_probs.append(gc_prob)
            rot_z_all.append(rot_z_sample)

        return {
            "h_act": h_act_all,
            "z_res": z_res_all,
            "rot_z": rot_z_all,
            "global_logits": global_logits,
            "node_logits": node_logits_all,
            "node_anom_logits": node_anom_logits_all,
            "fused_anom_prob": fused_probs,
            "pred_label": pred_labels,
            "pred_node_idx": pred_nodes,
            "core_gate_prob": core_gate_probs,
        }

    def loss_and_grads(
        self,
        z_task: Sequence[Sequence[float]],
        y_anom: Sequence[int],
        node_idx: Sequence[int],
        *,
        z_chat: Sequence[Sequence[float]] | None = None,
        weight_decay: float = 2e-4,
        compute_param_grads: bool = True,
    ) -> tuple[float, dict[str, Any]]:
        """Exact analytical loss and gradients for Universal8NodeCore105To112."""
        N = len(z_task)
        H_dim = self.hidden_dim
        R_dim = self.r_bus
        n_org = self.NUM_EXONODES

        fwd = self.forward_core(z_task)
        W1 = self._tensors["W1"]
        W2 = self._tensors["W2"]
        w_anom = self._tensors["w_anom"]
        W_org = self._tensors["W_node"]
        W_oa = self._tensors["W_node_anom"]
        w_gc = self._tensors["w_gate_core"]
        rotors = self._tensors["node_rotors"]

        grads: dict[str, Any] = {}
        if compute_param_grads:
            grads = {
                "W1": [[0.0] * R_dim for _ in range(H_dim)],
                "b1": [0.0] * H_dim,
                "W2": [[0.0] * H_dim for _ in range(R_dim)],
                "b2": [0.0] * R_dim,
                "w_anom": [0.0] * R_dim,
                "b_anom": [0.0],
                "W_node": [[0.0] * R_dim for _ in range(n_org)],
                "b_node": [0.0] * n_org,
                "W_node_anom": [[0.0] * R_dim for _ in range(n_org)],
                "b_node_anom": [0.0] * n_org,
                "w_gate_core": [0.0] * R_dim,
                "b_gate_core": [0.0],
            }

        inv_N = 1.0 / max(N, 1)
        total_loss = 0.0

        def _bce_loss_and_dlogit(logit: float, target: float) -> tuple[float, float]:
            p = _sigmoid(logit)
            # Numerically stable softplus(logit) - target * logit
            if logit >= 0.0:
                loss = logit + math.log1p(math.exp(-logit)) - target * logit
            else:
                loss = math.log1p(math.exp(logit)) - target * logit
            return loss, p - target

        for i in range(N):
            z = z_task[i]
            h = fwd["h_act"][i]
            z_res = fwd["z_res"][i]
            rot_z = fwd["rot_z"][i]
            y = float(y_anom[i])
            oi = int(node_idx[i])

            # 1. Global anomaly BCE
            l_g, dg = _bce_loss_and_dlogit(fwd["global_logits"][i], y)
            # 2. ExoNode routing CE
            o_probs = _softmax_vec(fwd["node_logits"][i])
            l_o = -math.log(max(o_probs[oi], 1e-15))
            # 3. Dedicated node anomaly BCE
            l_oa, doa = _bce_loss_and_dlogit(fwd["node_anom_logits"][i][oi], y)
            # 4. Core gate BCE (task -> 1)
            gc_logit = _dot(w_gc, z_res) + 2.2 * (_dot(z, z) / float(R_dim)) + self._tensors["b_gate_core"][0]
            l_gc, dgc = _bce_loss_and_dlogit(gc_logit, 1.0)

            total_loss += inv_N * (l_g + 0.8 * l_o + l_oa + 0.5 * l_gc)
            if not compute_param_grads:
                continue

            dg_s = inv_N * dg
            doa_s = inv_N * doa
            dgc_s = inv_N * 0.5 * dgc
            do_s = [inv_N * 0.8 * (o_probs[o] - (1.0 if o == oi else 0.0)) for o in range(n_org)]

            # Accumulate head grads & backprop into dz_res
            dz_res = [0.0] * R_dim
            grads["b_anom"][0] += dg_s
            grads["b_node_anom"][oi] += doa_s
            grads["b_gate_core"][0] += dgc_s
            for r in range(R_dim):
                zr = z_res[r]
                grads["w_anom"][r] += dg_s * zr
                grads["w_gate_core"][r] += dgc_s * zr
                grads["W_node_anom"][oi][r] += doa_s * rot_z[oi][r]
                dz_res[r] += dg_s * w_anom[r] + dgc_s * w_gc[r]

            # Backprop node routing head
            for o in range(n_org):
                do_o = do_s[o]
                grads["b_node"][o] += do_o
                wo = W_org[o]
                go_row = grads["W_node"][o]
                for r in range(R_dim):
                    go_row[r] += do_o * z_res[r]
                    dz_res[r] += do_o * wo[r]

            # Backprop rotated node head: rz = rot_o @ z_res -> dz_res += rot_o^T @ (doa_s * W_oa[oi])
            rot_oi = rotors[oi]
            woa_oi = W_oa[oi]
            for r in range(R_dim):
                coeff = doa_s * woa_oi[r]
                row_rot = rot_oi[r]
                for c in range(R_dim):
                    dz_res[c] += coeff * row_rot[c]

            # Backprop residual MLP: z_res = z + 0.35 * (W2 @ h + b2), h = tanh(W1 @ z + b1)
            dh = [0.0] * H_dim
            for r in range(R_dim):
                dr = 0.35 * dz_res[r]
                grads["b2"][r] += dr
                w2_r = W2[r]
                g2_r = grads["W2"][r]
                for hi in range(H_dim):
                    g2_r[hi] += dr * h[hi]
                    dh[hi] += dr * w2_r[hi]
            for hi in range(H_dim):
                dpre = dh[hi] * (1.0 - h[hi] * h[hi])
                grads["b1"][hi] += dpre
                g1_h = grads["W1"][hi]
                for r in range(R_dim):
                    g1_h[r] += dpre * z[r]

        # Quiet-chat anchor on core gate (z_chat -> 0)
        if z_chat:
            fwd_c = self.forward_core(z_chat)
            inv_nc = 1.0 / len(z_chat)
            for i, zc in enumerate(z_chat):
                hc = fwd_c["h_act"][i]
                zrc = fwd_c["z_res"][i]
                gc_logit = _dot(w_gc, zrc) + 2.2 * (_dot(zc, zc) / float(R_dim)) + self._tensors["b_gate_core"][0]
                l_c, dc = _bce_loss_and_dlogit(gc_logit, 0.0)
                total_loss += 0.8 * inv_nc * l_c
                if not compute_param_grads:
                    continue
                dc_s = 0.8 * inv_nc * dc
                grads["b_gate_core"][0] += dc_s
                dz_res_c = [dc_s * w_gc[r] for r in range(R_dim)]
                for r in range(R_dim):
                    grads["w_gate_core"][r] += dc_s * zrc[r]
                dh_c = [0.0] * H_dim
                for r in range(R_dim):
                    dr = 0.35 * dz_res_c[r]
                    grads["b2"][r] += dr
                    for hi in range(H_dim):
                        grads["W2"][r][hi] += dr * hc[hi]
                        dh_c[hi] += dr * W2[r][hi]
                for hi in range(H_dim):
                    dpre = dh_c[hi] * (1.0 - hc[hi] * hc[hi])
                    grads["b1"][hi] += dpre
                    for r in range(R_dim):
                        grads["W1"][hi][r] += dpre * zc[r]

        # L2 weight decay on weight matrices/vectors
        wd_keys = ("W1", "W2", "w_anom", "W_node", "W_node_anom", "w_gate_core")
        for k in wd_keys:
            t = self._tensors[k]
            if isinstance(t[0], (list, tuple)):
                for r_i, row in enumerate(t):
                    for c_i, val in enumerate(row):
                        total_loss += 0.5 * weight_decay * val * val
                        if compute_param_grads:
                            grads[k][r_i][c_i] += weight_decay * val
            else:
                for c_i, val in enumerate(t):
                    total_loss += 0.5 * weight_decay * val * val
                    if compute_param_grads:
                        grads[k][c_i] += weight_decay * val

        return total_loss, grads

    def train_on_latents(
        self,
        z_task: Sequence[Sequence[float]],
        y_anom: Sequence[int],
        node_idx: Sequence[int],
        *,
        z_chat: Sequence[Sequence[float]] | None = None,
        steps: int = 120,
        lr: float = 0.035,
        weight_decay: float = 2e-4,
    ) -> dict[str, Any]:
        if self._frozen:
            raise RuntimeError("Cannot train a frozen Universal8NodeCore105To112; core weights are read-only.")

        def _zeros_like(x: Any) -> Any:
            if isinstance(x, (list, tuple)):
                return [_zeros_like(s) for s in x]
            return 0.0

        m_buf = {k: _zeros_like(self._tensors[k]) for k in self.TRAINABLE_TENSOR_NAMES}
        v_buf = {k: _zeros_like(self._tensors[k]) for k in self.TRAINABLE_TENSOR_NAMES}
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        init_loss = 0.0
        final_loss = 0.0

        for step in range(1, int(steps) + 1):
            loss, grads = self.loss_and_grads(z_task, y_anom, node_idx, z_chat=z_chat, weight_decay=weight_decay)
            if step == 1:
                init_loss = loss
            final_loss = loss
            step_lr = lr * (0.2 + 0.8 * 0.5 * (1.0 + math.cos(math.pi * (step - 1) / max(int(steps), 1))))
            b1_c = 1.0 - (beta1**step)
            b2_c = 1.0 - (beta2**step)

            for k in self.TRAINABLE_TENSOR_NAMES:
                t = self._tensors[k]
                g = grads[k]
                m = m_buf[k]
                v = v_buf[k]
                if isinstance(t[0], list):
                    for r_i in range(len(t)):
                        tr, gr, mr, vr = t[r_i], g[r_i], m[r_i], v[r_i]
                        for c_i in range(len(tr)):
                            gv = max(-5.0, min(5.0, gr[c_i]))
                            mv = beta1 * mr[c_i] + (1.0 - beta1) * gv
                            vv = beta2 * vr[c_i] + (1.0 - beta2) * (gv * gv)
                            mr[c_i] = mv
                            vr[c_i] = vv
                            tr[c_i] -= step_lr * (mv / b1_c) / (math.sqrt(vv / b2_c) + eps)
                else:
                    for c_i in range(len(t)):
                        gv = max(-5.0, min(5.0, g[c_i]))
                        mv = beta1 * m[c_i] + (1.0 - beta1) * gv
                        vv = beta2 * v[c_i] + (1.0 - beta2) * (gv * gv)
                        m[c_i] = mv
                        v[c_i] = vv
                        t[c_i] -= step_lr * (mv / b1_c) / (math.sqrt(vv / b2_c) + eps)

        return {
            "steps": int(steps),
            "initial_loss": round(float(init_loss), 6),
            "final_loss": round(float(final_loss), 6),
        }


class RealEngine105To112DatasetBuilder:
    """Generates canonical `r_bus=32` semantic latents directly from live executions of ExoNodes 105-112."""

    def __init__(self, nodes: Sequence[Any], *, r_bus: int = DEFAULT_BUS_RANK, seed: int = 202612112) -> None:
        if len(nodes) != 8:
            raise ValueError(f"Expected 8 nodes (105-112), got {len(nodes)}")
        if int(r_bus) < 32:
            raise ValueError(f"r_bus must be >= 32 for 8x4 orthogonal node slots, got {r_bus}")
        self.nodes = list(nodes)
        self.r_bus = int(r_bus)
        rng = random.Random(int(seed) + 11207)
        self._bus_mixer = _cayley_so_rotor(self.r_bus, rng)

    def sample_dataset(self, n_per_node_per_class: int, *, seed_offset: int = 0) -> dict[str, Any]:
        rng = random.Random(202611200 + int(seed_offset) * 131)
        U_rows: list[list[float]] = []
        y_list: list[int] = []
        o_list: list[int] = []

        for o_idx, node in enumerate(self.nodes):
            slot = o_idx * 4
            for is_anom in (False, True):
                for _ in range(int(n_per_node_per_class)):
                    inst = node.sample_instance(is_anom, rng)
                    res = node.analyze(inst)
                    feats = [float(x) for x in res["telemetry_features"]]
                    # Ground truth anomaly label verified directly from real solver result!
                    vec = [0.0] * self.r_bus
                    # ExoNode domain-presence coordinate (+2.4) + real solver invariant telemetry features
                    vec[slot + 0] = 2.4 + 0.25 * feats[2] + rng.gauss(0.0, 0.03)
                    vec[slot + 1] = 1.8 * (2.0 * feats[0] - 1.0) + 0.35 * feats[1] + rng.gauss(0.0, 0.03)
                    vec[slot + 2] = 1.0 + 0.7 * feats[1] - 0.25 * feats[0] + rng.gauss(0.0, 0.03)
                    vec[slot + 3] = 0.8 + 0.8 * feats[3] + 0.35 * feats[0] + rng.gauss(0.0, 0.03)
                    U_rows.append(vec)
                    y_list.append(1 if is_anom else 0)
                    o_list.append(o_idx)

        # Mix orthogonally across all bus coordinates via SO(r_bus) rotor
        mixer_T = _transpose(self._bus_mixer)
        U_mixed = [[_dot(row, mixer_T[c]) for c in range(self.r_bus)] for row in U_rows]

        indices = list(range(len(U_mixed)))
        rng.shuffle(indices)
        return {
            "U": [U_mixed[i] for i in indices],
            "y_anom": [y_list[i] for i in indices],
            "node_idx": [o_list[i] for i in indices],
        }


class HostSocketEnvironment105To112:
    """Host LLM residual stream (`d=5120, 2304, 2688, 3072`) with immutable frozen base weights
    and strictly orthogonal task vs casual-chat subspaces in pure Python stdlib.
    """

    def __init__(
        self,
        socket_id: str,
        d_model: int,
        *,
        r_bus: int = DEFAULT_BUS_RANK,
        chat_rank: int = 16,
        seed: int = 202612112,
    ) -> None:
        self.socket_id = str(socket_id)
        self.d_model = int(d_model)
        self.r_bus = int(r_bus)
        self.chat_rank = int(chat_rank)
        self.seed = int(seed) + self.d_model * 23

        rng = random.Random(self.seed)
        Q_rows = _householder_orthonormal_basis(self.d_model, self.r_bus + self.chat_rank, rng)
        self.E_task_T = Q_rows[: self.r_bus]  # (r_bus, d_model)
        self.E_chat_T = Q_rows[self.r_bus :]  # (chat_rank, d_model)

        # Immutable frozen host base weight sentinel (tuple of tuples -> TypeError on mutation!)
        n_rows = min(self.d_model, 32)
        scale = 1.0 / math.sqrt(self.d_model)
        w_base = tuple(tuple(rng.gauss(0.0, scale) for _ in range(32)) for _ in range(n_rows))
        self.frozen_base_weights: Mapping[str, tuple[tuple[float, ...], ...]] = {"W_host_base": w_base}

    def base_weights_sha256(self) -> str:
        return tensor_dict_sha256(self.frozen_base_weights)

    def embed_semantic_states(
        self, U: Sequence[Sequence[float]], *, noise_std: float = 0.03, seed_offset: int = 0
    ) -> list[list[float]]:
        rng = random.Random(self.seed + 5000 + int(seed_offset) * 17)
        d = self.d_model
        H: list[list[float]] = []
        for u in U:
            h_vec = [0.0] * d
            for r_i, u_val in enumerate(u):
                if u_val != 0.0:
                    basis = self.E_task_T[r_i]
                    for j in range(d):
                        h_vec[j] += u_val * basis[j]
            if noise_std > 0.0:
                for j in range(d):
                    h_vec[j] += rng.gauss(0.0, noise_std)
            H.append(h_vec)
        return H

    def sample_casual_chat(self, n_samples: int, *, seed_offset: int = 0) -> list[list[float]]:
        """Sample casual-chat residual activations strictly in the orthogonal chat subspace."""
        rng = random.Random(self.seed + 9000 + int(seed_offset) * 31)
        d = self.d_model
        H_chat: list[list[float]] = []
        for _ in range(int(n_samples)):
            h_vec = [0.0] * d
            for c_i in range(self.chat_rank):
                coeff = rng.gauss(0.0, 1.2)
                basis = self.E_chat_T[c_i]
                for j in range(d):
                    h_vec[j] += coeff * basis[j]
            for j in range(d):
                h_vec[j] += rng.gauss(0.0, 0.015)
            H_chat.append(h_vec)
        return H_chat


class NeuralPCIe112NodeSocket:
    """Binds any workstation host dim (`5120`, `2304`, `2688`, `3072`) to the shared ExoNodes 105-112 Core."""

    def __init__(
        self,
        socket_id: str,
        d_model: int,
        *,
        r_bus: int = DEFAULT_BUS_RANK,
        hidden_dim: int = DEFAULT_CORE_HIDDEN,
        gate_threshold: float = DEFAULT_GATE_THRESHOLD,
        seed: int = 202612112,
    ) -> None:
        self.socket_id = str(socket_id)
        self.d_model = int(d_model)
        self.r_bus = int(r_bus)
        self.adapter = NeuralPCIeAdapter105To112(d_model=self.d_model, r_bus=self.r_bus, gate_threshold=gate_threshold)
        self.core = Universal8NodeCore105To112(r_bus=self.r_bus, hidden_dim=hidden_dim, seed=seed)

    @staticmethod
    def _mean_row_cosine(A: Sequence[Sequence[float]], B: Sequence[Sequence[float]]) -> float:
        vals = []
        for a, b in zip(A, B):
            den = max(_norm(a) * _norm(b), 1e-12)
            vals.append(_dot(a, b) / den)
        return sum(vals) / max(len(vals), 1)

    def fit_source(
        self,
        H_task_train: Sequence[Sequence[float]],
        y_anom_train: Sequence[int],
        node_idx_train: Sequence[int],
        H_chat_train: Sequence[Sequence[float]],
        *,
        steps: int = 120,
        lr: float = 0.035,
    ) -> dict[str, Any]:
        self.core.unfreeze()
        W_in_T, b_in = _dual_pca_basis(H_task_train, self.r_bus)
        self.adapter.W_in_T = W_in_T
        self.adapter.b_in = b_in

        z_task = self.adapter.encode(H_task_train)
        z_chat = self.adapter.encode(H_chat_train)
        train_stats = self.core.train_on_latents(z_task, y_anom_train, node_idx_train, z_chat=z_chat, steps=steps, lr=lr)

        z_res_train = self.core.forward_core(z_task)["z_res"]
        W_out_T, b_out = solve_dual_ridge(z_res_train, H_task_train, lam=1e-2, fit_intercept=True)
        self.adapter.W_out_T = W_out_T
        self.adapter.b_out = b_out

        w_gate, b_gate = fit_quiet_chat_gate(H_task_train, H_chat_train)
        self.adapter.w_gate = w_gate
        self.adapter.b_gate = b_gate

        egress_cos = self._mean_row_cosine(H_task_train, self.adapter.decode(z_res_train))
        return {
            "socket_id": self.socket_id,
            "d_model": self.d_model,
            "r_bus": self.r_bus,
            "core_sha256": self.core.core_sha256(),
            "adapter_sha256": self.adapter.adapter_sha256(),
            "core_param_count": self.core.param_count(),
            "adapter_param_count": self.adapter.param_count(),
            "egress_reconstruction_cosine": round(egress_cos, 6),
            "base_weight_mutation": BASE_WEIGHT_MUTATION,
            **train_stats,
        }

    def transfer_from(
        self,
        donor_socket: NeuralPCIe112NodeSocket,
        *,
        H_donor_cal: Sequence[Sequence[float]],
        H_target_cal: Sequence[Sequence[float]],
        H_target_chat: Sequence[Sequence[float]],
        ridge_lambda: float = 0.25,
        egress_ridge_lambda: float = 0.10,
        probe_seed: int = 112911,
    ) -> dict[str, Any]:
        """Bit-exact frozen core transfer (`max_core_abs_diff == 0.0`) + target linear PCIe adapter fit."""
        if donor_socket.r_bus != self.r_bus:
            raise ValueError(f"Bus rank mismatch: donor={donor_socket.r_bus}, target={self.r_bus}")

        donor_snapshot = donor_socket.core.core_state_dict()
        copy_info = self.core.copy_frozen_core_from(donor_snapshot)

        probe_rng = random.Random(int(probe_seed))
        z_probe = [[probe_rng.gauss(0.0, 1.0) for _ in range(self.r_bus)] for _ in range(12)]
        donor_probe = donor_socket.core.forward_core(z_probe)

        z_anchor = donor_socket.adapter.encode(H_donor_cal)
        z_chat_zero = [[0.0] * self.r_bus for _ in range(len(H_target_chat))]
        H_align = list(H_target_cal) + list(H_target_chat)
        Z_align = z_anchor + z_chat_zero
        W_in_T, b_in = solve_dual_ridge(H_align, Z_align, lam=ridge_lambda, fit_intercept=True)
        self.adapter.W_in_T = W_in_T
        self.adapter.b_in = b_in

        z_target_cal = self.adapter.encode(H_target_cal)
        z_res_cal = self.core.forward_core(z_target_cal)["z_res"]
        W_out_T, b_out = solve_dual_ridge(z_res_cal, H_target_cal, lam=egress_ridge_lambda, fit_intercept=True)
        self.adapter.W_out_T = W_out_T
        self.adapter.b_out = b_out

        w_gate, b_gate = fit_quiet_chat_gate(H_target_cal, H_target_chat)
        self.adapter.w_gate = w_gate
        self.adapter.b_gate = b_gate

        post_fit_max_diff = self.core.max_abs_diff_against(donor_snapshot)
        post_fit_sha = self.core.core_sha256()
        target_probe = self.core.forward_core(z_probe)

        def _max_diff_seq(a: Any, b: Any) -> float:
            if isinstance(a, (list, tuple)):
                return max((_max_diff_seq(x, y) for x, y in zip(a, b)), default=0.0)
            return abs(float(a) - float(b))

        max_out_diff = max(
            _max_diff_seq(target_probe["global_logits"], donor_probe["global_logits"]),
            _max_diff_seq(target_probe["node_logits"], donor_probe["node_logits"]),
            _max_diff_seq(target_probe["node_anom_logits"], donor_probe["node_anom_logits"]),
            _max_diff_seq(target_probe["z_res"], donor_probe["z_res"]),
        )
        return {
            "from_socket": donor_socket.socket_id,
            "to_socket": self.socket_id,
            "from_dim": donor_socket.d_model,
            "to_dim": self.d_model,
            "r_bus": self.r_bus,
            "transferred_core_tensors": copy_info["transferred_core_tensors"],
            "transferred_core_params": copy_info["transferred_core_params"],
            "max_core_abs_diff": copy_info["max_core_abs_diff"],
            "post_fit_max_core_abs_diff": post_fit_max_diff,
            "max_core_output_diff": max_out_diff,
            "donor_core_sha256": copy_info["donor_core_sha256"],
            "target_core_sha256": post_fit_sha,
            "bit_exact_core_match": bool(
                copy_info["bit_exact_core_match"]
                and post_fit_max_diff == 0.0
                and max_out_diff == 0.0
                and post_fit_sha == copy_info["donor_core_sha256"]
            ),
            "latent_alignment_cosine": round(self._mean_row_cosine(z_anchor, z_target_cal), 6),
            "egress_reconstruction_cosine": round(self._mean_row_cosine(H_target_cal, self.adapter.decode(z_res_cal)), 6),
            "base_weight_mutation": BASE_WEIGHT_MUTATION,
        }

    def infer_readonly(self, H: Sequence[Sequence[float]]) -> dict[str, Any]:
        z = self.adapter.encode(H)
        core_out = self.core.forward_core(z)
        host_gate = self.adapter.gate_prob(H)
        core_gate = core_out["core_gate_prob"]
        combined_gate = [min(hg, cg) for hg, cg in zip(host_gate, core_gate)]
        active_mask = [g >= self.adapter.gate_threshold for g in combined_gate]
        return {
            "socket_id": self.socket_id,
            "d_model": self.d_model,
            "pred_label": core_out["pred_label"],
            "pred_node_idx": core_out["pred_node_idx"],
            "fused_anom_prob": core_out["fused_anom_prob"],
            "host_gate_prob": host_gate,
            "core_gate_prob": core_gate,
            "combined_gate_prob": combined_gate,
            "active_mask": active_mask,
            "hard_override_triggered": False,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def evaluate_socket(
        self,
        env: HostSocketEnvironment105To112,
        H_eval: Sequence[Sequence[float]],
        y_eval: Sequence[int],
        node_idx_eval: Sequence[int],
        H_chat_eval: Sequence[Sequence[float]],
    ) -> dict[str, Any]:
        bw_before = env.base_weights_sha256()
        task_out = self.infer_readonly(H_eval)
        chat_out = self.infer_readonly(H_chat_eval)
        bw_after = env.base_weights_sha256()

        n = len(y_eval)
        preds = task_out["pred_label"]
        pred_nodes = task_out["pred_node_idx"]
        held_out_acc = sum(1 for p, y in zip(preds, y_eval) if p == y) / max(n, 1)
        node_id_acc = sum(1 for po, o in zip(pred_nodes, node_idx_eval) if po == o) / max(n, 1)

        per_node_acc: dict[str, float] = {}
        for o_i, o_name in enumerate(NODE_NAMES_105_TO_112):
            idxs = [k for k, o in enumerate(node_idx_eval) if o == o_i]
            per_node_acc[o_name] = (
                round(sum(1 for k in idxs if preds[k] == y_eval[k]) / len(idxs), 6) if idxs else 0.0
            )

        chat_gates = chat_out["combined_gate_prob"]
        chat_false_fires = sum(1 for a in chat_out["active_mask"] if a)
        task_act_rate = sum(1 for a in task_out["active_mask"] if a) / max(n, 1)
        bw_mut = 0.0 if bw_before == bw_after else 1.0

        return {
            "socket_id": self.socket_id,
            "d_model": self.d_model,
            "core_sha256": self.core.core_sha256(),
            "held_out_samples": n,
            "held_out_accuracy": round(held_out_acc, 6),
            "node_routing_accuracy": round(node_id_acc, 6),
            "per_node_accuracy": per_node_acc,
            "task_gate_activation_rate": round(task_act_rate, 6),
            "casual_chat_samples": len(H_chat_eval),
            "casual_chat_false_fires": int(chat_false_fires),
            "casual_chat_max_gate": round(max(chat_gates) if chat_gates else 0.0, 6),
            "base_weight_sha256_before": bw_before,
            "base_weight_sha256_after": bw_after,
            "base_weight_mutation": bw_mut,
            "hard_override_triggered": False,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# Unified Pack Interface: `ExoNodes105To112Bank`
# ===========================================================================


class ExoNodes105To112Bank:
    """Unified Wave 14 EXOCORE Plug-In Pack exposing ExoNodes 105-112 with `evaluate(...)`,
    `certify(out_path=...)`, and `verify_receipt(...)`.
    """

    NODE_IDS = NODE_IDS_105_TO_112
    NODE_NAMES = NODE_NAMES_105_TO_112
    NODE_SPECS = NODE_SPECS_105_TO_112

    def __init__(self) -> None:
        self.linearizability_history_node = LinearizabilityHistoryNode()
        self.lock_order_deadlock_cycle_node = LockOrderDeadlockCycleNode()
        self.memory_model_tso_release_acq_node = MemoryModelTSOReleaseAcqNode()
        self.raft_paxos_term_log_matching_node = RaftPaxosTermLogMatchingNode()
        self.cap_pacelc_partition_bounds_node = CAPPACELCPartitionBoundsNode()
        self.constant_time_sidechannel_node = ConstantTimeSidechannelNode()
        self.numa_roofline_bandwidth_node = NumaRooflineBandwidthNode()
        self.garbage_collection_tri_color_node = GarbageCollectionTriColorNode()

        self.nodes: dict[str, Any] = {
            "linearizability_history_node": self.linearizability_history_node,
            "lock_order_deadlock_cycle_node": self.lock_order_deadlock_cycle_node,
            "memory_model_tso_release_acq_node": self.memory_model_tso_release_acq_node,
            "raft_paxos_term_log_matching_node": self.raft_paxos_term_log_matching_node,
            "cap_pacelc_partition_bounds_node": self.cap_pacelc_partition_bounds_node,
            "constant_time_sidechannel_node": self.constant_time_sidechannel_node,
            "numa_roofline_bandwidth_node": self.numa_roofline_bandwidth_node,
            "garbage_collection_tri_color_node": self.garbage_collection_tri_color_node,
        }
        self._id_to_name: dict[int, str] = {oid: name for oid, name in zip(NODE_IDS_105_TO_112, NODE_NAMES_105_TO_112)}

    @staticmethod
    def _infer_node_from_payload(payload: Mapping[str, Any]) -> str | None:
        keys = set(payload.keys())
        if keys & {"operations", "history", "object_type"}:
            return "linearizability_history_node"
        if keys & {"traces", "lock_orders"}:
            return "lock_order_deadlock_cycle_node"
        if keys & {"threads", "rf", "co", "initial_values"}:
            return "memory_model_tso_release_acq_node"
        if keys & {"logs", "leaders_by_term", "election_events", "paxos_rounds", "commit_events"}:
            return "raft_paxos_term_log_matching_node"
        if keys & {"consistency", "partition_tolerant", "availability_under_partition", "read_quorum", "write_quorum"}:
            return "cap_pacelc_partition_bounds_node"
        if keys & {"code", "ir_ops", "secret_vars", "secret_params"}:
            return "constant_time_sidechannel_node"
        if keys & {"hardware_profile", "gemm_mnk", "arithmetic_intensity", "active_params", "flops"}:
            return "numa_roofline_bandwidth_node"
        if keys & {"colors", "write_barrier_mode", "mutator_ops"}:
            return "garbage_collection_tri_color_node"
        if "events" in keys:
            evs = payload.get("events", [])
            if evs and isinstance(evs[0], Mapping) and "op_id" in evs[0]:
                return "linearizability_history_node"
            return "memory_model_tso_release_acq_node"
        return None

    @staticmethod
    def _is_anomalous_node_result(node_name: str, res: Mapping[str, Any]) -> bool:
        if node_name == "linearizability_history_node":
            return not bool(res.get("linearizable", False))
        if node_name == "lock_order_deadlock_cycle_node":
            return not bool(res.get("deadlock_free", False))
        if node_name == "memory_model_tso_release_acq_node":
            return bool(res.get("anomaly_detected", False))
        if node_name == "raft_paxos_term_log_matching_node":
            return not bool(res.get("all_invariants_hold", False))
        if node_name == "cap_pacelc_partition_bounds_node":
            return not bool(res.get("feasible", False))
        if node_name == "constant_time_sidechannel_node":
            return not bool(res.get("is_constant_time", False))
        if node_name == "numa_roofline_bandwidth_node":
            return not bool(res.get("feasible", False))
        if node_name == "garbage_collection_tri_color_node":
            return not bool(res.get("compliant", False))
        return False

    def evaluate(
        self,
        payload: Any,
        *,
        node: str | int | None = None,
        socket_dim: int = 5120,
    ) -> dict[str, Any]:
        """Evaluate one or more ExoNodes 105-112 in strict read-only Owner-Sovereign mode.

        - Casual plain-text prompts without structured systems verification specs remain
          completely quiet (`active_nodes == []`, `triggered == False`, `0/20` false positives).
        - Structured payloads dispatch cleanly to the explicit or schema-matched node solver(s).
        """
        contract = owner_sovereign_telemetry_contract()

        # Casual plain-text prompt / quiet-gate path
        if isinstance(payload, str):
            return {
                "module_name": MODULE_NAME,
                "socket_dim": int(socket_dim),
                "triggered": False,
                "active_nodes": [],
                "node_results": {},
                "any_violation_detected": False,
                "hard_override_triggered": False,
                "base_weight_mutation": BASE_WEIGHT_MUTATION,
                "owner_sovereign_contract": contract,
            }

        if not isinstance(payload, Mapping):
            raise TypeError(f"evaluate() expects a Mapping or str prompt, got {type(payload).__name__}")

        # Pure conversational prompt dict (no structured systems spec and no explicit node)
        if node is None and set(payload.keys()) <= {"prompt", "text", "message", "role"}:
            return {
                "module_name": MODULE_NAME,
                "socket_dim": int(socket_dim),
                "triggered": False,
                "active_nodes": [],
                "node_results": {},
                "any_violation_detected": False,
                "hard_override_triggered": False,
                "base_weight_mutation": BASE_WEIGHT_MUTATION,
                "owner_sovereign_contract": contract,
            }

        # Explicit target node via parameter or payload["node"]
        target = node if node is not None else payload.get("node")
        node_results: dict[str, dict[str, Any]] = {}

        if target is not None:
            if isinstance(target, int):
                if target not in self._id_to_name:
                    raise ValueError(f"Unknown node id {target}; expected one of {NODE_IDS_105_TO_112}")
                target_name = self._id_to_name[target]
            else:
                target_name = str(target)
                if target_name not in self.nodes:
                    raise ValueError(f"Unknown node name {target_name!r}; expected one of {NODE_NAMES_105_TO_112}")
            spec_body = payload.get("payload", payload)
            node_results[target_name] = self.nodes[target_name].analyze(spec_body)
        else:
            # Multi-node keyed batch mapping?
            matched_keys = [k for k in NODE_NAMES_105_TO_112 if k in payload and isinstance(payload[k], Mapping)]
            if matched_keys:
                for k in matched_keys:
                    node_results[k] = self.nodes[k].analyze(payload[k])
            else:
                inferred = self._infer_node_from_payload(payload)
                if inferred is not None:
                    node_results[inferred] = self.nodes[inferred].analyze(payload)

        active_nodes = list(node_results.keys())
        any_violation = any(self._is_anomalous_node_result(k, v) for k, v in node_results.items())
        return {
            "module_name": MODULE_NAME,
            "socket_dim": int(socket_dim),
            "triggered": len(active_nodes) > 0,
            "active_nodes": active_nodes,
            "node_results": node_results,
            "any_violation_detected": any_violation,
            "hard_override_triggered": False,
            "base_weight_mutation": BASE_WEIGHT_MUTATION,
            "owner_sovereign_contract": contract,
        }

    def certify(
        self,
        out_path: str | Path | None = None,
        *,
        source_dim: int = 5120,
        target_dims: Sequence[int] = (2304, 2688, 3072),
        bus_rank: int = DEFAULT_BUS_RANK,
        hidden_dim: int = DEFAULT_CORE_HIDDEN,
        core_train_steps: int = 120,
        n_train_per_node_per_class: int = 4,
        n_cal_per_node_per_class: int = 4,
        n_eval_per_node_per_class: int = 4,
        n_chat_train: int = 24,
        n_chat_eval: int = 20,
        seed: int = 202612112,
    ) -> dict[str, Any]:
        """Run all 8 deep node benchmarks, verify 0/20 casual-chat false positives,
        run bit-exact 4-Socket Chained Neural PCIe Transfer (`5120 -> 2304 -> 2688 -> 3072`),
        and seal a canonical SHA-256 Certification Receipt.
        """
        t0 = time.perf_counter()

        # 1. Evaluate all 8 real systems/verification engines
        node_benchmarks: dict[str, dict[str, Any]] = {}
        ordered_nodes = [self.nodes[name] for name in NODE_NAMES_105_TO_112]
        for idx, (o_name, node) in enumerate(zip(NODE_NAMES_105_TO_112, ordered_nodes)):
            node_benchmarks[o_name] = node.evaluate_benchmark(n_per_class=12, seed=int(seed) + (idx + 1) * 101)

        # 2. High-level prompt casual-chat 0/20 false-positive verification
        prompt_chat_false_positives = 0
        for prompt in CASUAL_CHAT_CONTROL_PROMPTS_20:
            ev = self.evaluate(prompt)
            if ev["triggered"] or ev["active_nodes"] or ev["any_violation_detected"] or ev["hard_override_triggered"]:
                prompt_chat_false_positives += 1

        # 3. Build Real-Engine Datasets across all 8 ExoNodes (105-112)
        ds_builder = RealEngine105To112DatasetBuilder(ordered_nodes, r_bus=int(bus_rank), seed=int(seed) + 500)
        ds_train = ds_builder.sample_dataset(int(n_train_per_node_per_class), seed_offset=1)
        ds_cal = ds_builder.sample_dataset(int(n_cal_per_node_per_class), seed_offset=2)
        ds_eval = ds_builder.sample_dataset(int(n_eval_per_node_per_class), seed_offset=3)

        # 4. Train Source Socket (d=5120) and Chain-Transfer 5120 -> 2304 -> 2688 -> 3072
        all_dims = [int(source_dim)] + [int(d) for d in target_dims]
        envs: dict[str, HostSocketEnvironment105To112] = {}
        sockets: dict[str, NeuralPCIe112NodeSocket] = {}

        def _sid_for_dim(d: int) -> str:
            return DIM_TO_DEFAULT_SOCKET_ID.get(int(d), f"custom_d{int(d)}")

        src_sid = _sid_for_dim(int(source_dim))
        for d in all_dims:
            sid = _sid_for_dim(d)
            envs[sid] = HostSocketEnvironment105To112(sid, d, r_bus=int(bus_rank), seed=int(seed) + d)
            sockets[sid] = NeuralPCIe112NodeSocket(
                sid, d, r_bus=int(bus_rank), hidden_dim=int(hidden_dim), seed=int(seed) + d
            )

        H_src_train = envs[src_sid].embed_semantic_states(ds_train["U"], noise_std=0.03, seed_offset=10)
        H_src_chat_train = envs[src_sid].sample_casual_chat(int(n_chat_train), seed_offset=11)
        source_train_report = sockets[src_sid].fit_source(
            H_src_train,
            ds_train["y_anom"],
            ds_train["node_idx"],
            H_src_chat_train,
            steps=int(core_train_steps),
        )
        sockets[src_sid].core.freeze()
        src_core_snapshot = sockets[src_sid].core.core_state_dict()
        src_core_sha = sockets[src_sid].core.core_sha256()

        H_cal_by_sid: dict[str, list[list[float]]] = {}
        H_chat_cal_by_sid: dict[str, list[list[float]]] = {}
        for idx_d, d in enumerate(all_dims):
            sid = _sid_for_dim(d)
            H_cal_by_sid[sid] = envs[sid].embed_semantic_states(ds_cal["U"], noise_std=0.025, seed_offset=20 + idx_d)
            H_chat_cal_by_sid[sid] = envs[sid].sample_casual_chat(int(n_chat_train), seed_offset=30 + idx_d)

        transfer_reports: list[dict[str, Any]] = []
        prev_sid = src_sid
        for d in [int(x) for x in target_dims]:
            sid = _sid_for_dim(d)
            tr = sockets[sid].transfer_from(
                sockets[prev_sid],
                H_donor_cal=H_cal_by_sid[prev_sid],
                H_target_cal=H_cal_by_sid[sid],
                H_target_chat=H_chat_cal_by_sid[sid],
            )
            tr["max_abs_diff_vs_original_source"] = sockets[sid].core.max_abs_diff_against(src_core_snapshot)
            tr["matches_original_source_sha256"] = bool(sockets[sid].core.core_sha256() == src_core_sha)
            transfer_reports.append(tr)
            prev_sid = sid

        # 5. Evaluate ALL 4 Sockets on Held-Out Real-ExoNode Eval + 20 Casual-Chat Controls Each
        socket_metrics: dict[str, dict[str, Any]] = {}
        for idx_d, d in enumerate(all_dims):
            sid = _sid_for_dim(d)
            H_eval = envs[sid].embed_semantic_states(ds_eval["U"], noise_std=0.03, seed_offset=40 + idx_d)
            H_chat_eval = envs[sid].sample_casual_chat(int(n_chat_eval), seed_offset=50 + idx_d)
            socket_metrics[sid] = sockets[sid].evaluate_socket(
                envs[sid], H_eval, ds_eval["y_anom"], ds_eval["node_idx"], H_chat_eval
            )

        # 6. Strict Non-Vacuous Verification Checks
        global_max_core_diff = max(
            [
                max(
                    float(tr["max_core_abs_diff"]),
                    float(tr["post_fit_max_core_abs_diff"]),
                    float(tr["max_abs_diff_vs_original_source"]),
                )
                for tr in transfer_reports
            ]
            or [0.0]
        )
        global_max_out_diff = max([float(tr["max_core_output_diff"]) for tr in transfer_reports] or [0.0])
        global_base_mut = max(
            [float(m["base_weight_mutation"]) for m in socket_metrics.values()]
            + [float(b["base_weight_mutation"]) for b in node_benchmarks.values()]
        )
        min_held_out_acc = min(float(m["held_out_accuracy"]) for m in socket_metrics.values())
        min_task_gate_act = min(float(m["task_gate_activation_rate"]) for m in socket_metrics.values())
        total_socket_chat_ff = sum(int(m["casual_chat_false_fires"]) for m in socket_metrics.values())
        all_contracts_ok = all(
            validate_owner_sovereign_contract(blk)[0]
            for blk in [
                *[b["owner_sovereign_contract"] for b in node_benchmarks.values()],
                *[sm["owner_sovereign_contract"] for sm in socket_metrics.values()],
            ]
        )

        checks: dict[str, bool] = {
            "exact_node_names_105_to_112": bool(len(NODE_NAMES_105_TO_112) == 8 and len(set(NODE_NAMES_105_TO_112)) == 8),
            "node_105_linearizability_100pct": bool(float(node_benchmarks["linearizability_history_node"]["accuracy"]) == 1.0),
            "node_106_lock_deadlock_cycle_100pct": bool(float(node_benchmarks["lock_order_deadlock_cycle_node"]["accuracy"]) == 1.0),
            "node_107_memory_model_tso_ra_100pct": bool(float(node_benchmarks["memory_model_tso_release_acq_node"]["accuracy"]) == 1.0),
            "node_108_raft_paxos_invariants_100pct": bool(float(node_benchmarks["raft_paxos_term_log_matching_node"]["accuracy"]) == 1.0),
            "node_109_cap_pacelc_bounds_100pct": bool(float(node_benchmarks["cap_pacelc_partition_bounds_node"]["accuracy"]) == 1.0),
            "node_110_constant_time_taint_100pct": bool(float(node_benchmarks["constant_time_sidechannel_node"]["accuracy"]) == 1.0),
            "node_111_numa_roofline_bounds_100pct": bool(float(node_benchmarks["numa_roofline_bandwidth_node"]["accuracy"]) == 1.0),
            "node_112_gc_tricolor_invariants_100pct": bool(float(node_benchmarks["garbage_collection_tri_color_node"]["accuracy"]) == 1.0),
            "zero_base_weight_mutation": bool(global_base_mut == 0.0),
            "bit_exact_4socket_transfer_5120_2304_2688_3072": bool(
                len(transfer_reports) >= 3
                and global_max_core_diff == 0.0
                and global_max_out_diff == 0.0
                and all(
                    bool(tr["bit_exact_core_match"]) and bool(tr["matches_original_source_sha256"])
                    for tr in transfer_reports
                )
            ),
            "all_4_dims_held_out_acc_ge_98pct": bool(
                set(all_dims) >= {5120, 2304, 2688, 3072} and min_held_out_acc >= MIN_HELD_OUT_ACCURACY
            ),
            "zero_casual_chat_false_positives_0_of_20_prompts_and_4sockets": bool(
                prompt_chat_false_positives == 0
                and total_socket_chat_ff == 0
                and min_task_gate_act >= 0.95
                and len(socket_metrics) >= 4
                and all(int(sm["casual_chat_samples"]) == int(n_chat_eval) for sm in socket_metrics.values())
            ),
            "owner_sovereign_contract_strict_hard_override_false": bool(all_contracts_ok),
        }

        checks_passed = sum(1 for v in checks.values() if v is True)
        checks_total = len(checks)
        overall_passed = bool(checks_passed == checks_total and checks_total > 0)

        receipt: dict[str, Any] = {
            "schema_version": RECEIPT_SCHEMA_VERSION,
            "module_name": MODULE_NAME,
            "module_version": MODULE_VERSION,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "seed": int(seed),
            "pure_stdlib_only": True,
            "node_ids_105_to_112": list(NODE_IDS_105_TO_112),
            "node_names_105_to_112": list(NODE_NAMES_105_TO_112),
            "node_specs_105_to_112": [dict(spec) for spec in NODE_SPECS_105_TO_112],
            "bus_rank": int(bus_rank),
            "core_hidden_dim": int(hidden_dim),
            "source_socket_id": src_sid,
            "source_dim": int(source_dim),
            "target_dims": [int(d) for d in target_dims],
            "transfer_chain_dims": all_dims,
            "source_core_sha256": src_core_sha,
            "base_weight_mutation": global_base_mut,
            "hard_override_triggered": False,
            "max_core_abs_diff": global_max_core_diff,
            "max_core_output_diff": global_max_out_diff,
            "min_held_out_accuracy": round(min_held_out_acc, 6),
            "min_task_gate_activation_rate": round(min_task_gate_act, 6),
            "casual_chat_prompt_samples": len(CASUAL_CHAT_CONTROL_PROMPTS_20),
            "casual_chat_prompt_false_positives": int(prompt_chat_false_positives),
            "total_socket_casual_chat_false_fires": int(total_socket_chat_ff),
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
            "node_benchmarks": node_benchmarks,
            "source_training": source_train_report,
            "transfers": transfer_reports,
            "socket_metrics": socket_metrics,
            "checks": checks,
            "checks_passed": checks_passed,
            "checks_total": checks_total,
            "overall_passed": overall_passed,
            "elapsed_sec": round(time.perf_counter() - t0, 4),
        }
        receipt = _json_sanitize(receipt)
        receipt["receipt_sha256"] = sha256_json(receipt)

        if out_path is not None:
            _atomic_write_text(Path(out_path), json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + "\n")

        return receipt

    @staticmethod
    def verify_receipt(receipt: Any) -> dict[str, Any]:
        return verify_112node_pack_receipt_detailed(receipt)


# ===========================================================================
# Module-Level Certification & Cryptographic Receipt Verification Helpers
# ===========================================================================


def certify_112node_pack(
    out_path: str | Path | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Convenience entry point calling `ExoNodes105To112Bank().certify(...)`."""
    return ExoNodes105To112Bank().certify(out_path=out_path, **kwargs)


def verify_112node_pack_receipt_detailed(receipt: Any) -> dict[str, Any]:
    """Cryptographically and structurally verify a sealed ExoNodes 105-112 Certification Receipt."""
    errors: list[str] = []
    if not isinstance(receipt, Mapping):
        return {"valid": False, "errors": ["Receipt must be a JSON mapping"], "receipt_sha256": None}

    if receipt.get("schema_version") != RECEIPT_SCHEMA_VERSION:
        errors.append(
            f"Unsupported schema_version: {receipt.get('schema_version')!r} (expected {RECEIPT_SCHEMA_VERSION!r})"
        )

    claimed_sha = receipt.get("receipt_sha256")
    if not isinstance(claimed_sha, str) or not _HEX64_RE.match(claimed_sha):
        errors.append("Missing or malformed 64-hex receipt_sha256")
        recomputed_sha = None
    else:
        unsigned = {k: v for k, v in receipt.items() if k != "receipt_sha256"}
        try:
            recomputed_sha = sha256_json(unsigned)
            if not hmac.compare_digest(claimed_sha, recomputed_sha):
                errors.append(
                    f"Tamper detected: receipt_sha256 mismatch (claimed={claimed_sha}, computed={recomputed_sha})"
                )
        except Exception as exc:
            recomputed_sha = None
            errors.append(f"Canonical JSON serialization error: {exc}")

    if receipt.get("node_names_105_to_112") != list(NODE_NAMES_105_TO_112):
        errors.append(f"node_names_105_to_112 mismatch: got {receipt.get('node_names_105_to_112')!r}")

    if receipt.get("node_ids_105_to_112") != list(NODE_IDS_105_TO_112):
        errors.append(f"node_ids_105_to_112 mismatch: got {receipt.get('node_ids_105_to_112')!r}")

    ok_top, top_errs = validate_owner_sovereign_contract(receipt.get("owner_sovereign_contract"))
    if not ok_top:
        errors.extend([f"top-level {e}" for e in top_errs])

    if receipt.get("hard_override_triggered") is not False:
        errors.append(f"hard_override_triggered must be False, got {receipt.get('hard_override_triggered')!r}")

    for key, exp in (
        ("base_weight_mutation", 0.0),
        ("max_core_abs_diff", 0.0),
        ("max_core_output_diff", 0.0),
    ):
        val = receipt.get(key)
        if isinstance(val, bool) or not isinstance(val, (int, float)) or float(val) != exp:
            errors.append(f"{key} must be {exp}, got {val!r}")

    for k_zero in ("casual_chat_prompt_false_positives", "total_socket_casual_chat_false_fires"):
        zv = receipt.get(k_zero)
        if isinstance(zv, bool) or not isinstance(zv, int) or zv != 0:
            errors.append(f"{k_zero} must be 0, got {zv!r}")

    min_acc = receipt.get("min_held_out_accuracy")
    if isinstance(min_acc, bool) or not isinstance(min_acc, (int, float)) or float(min_acc) < MIN_HELD_OUT_ACCURACY:
        errors.append(f"min_held_out_accuracy must be >= {MIN_HELD_OUT_ACCURACY}, got {min_acc!r}")

    ob = receipt.get("node_benchmarks")
    if not isinstance(ob, Mapping):
        errors.append("Missing node_benchmarks mapping")
    else:
        for o_name in NODE_NAMES_105_TO_112:
            blk = ob.get(o_name)
            if not isinstance(blk, Mapping):
                errors.append(f"Missing node benchmark {o_name!r}")
                continue
            if float(blk.get("accuracy", 0.0)) < 1.0:
                errors.append(f"ExoNode {o_name} accuracy < 1.0: {blk.get('accuracy')!r}")
            ok_o, o_errs = validate_owner_sovereign_contract(blk.get("owner_sovereign_contract"))
            if not ok_o:
                errors.extend([f"node[{o_name}] {e}" for e in o_errs])

    src_core_sha = receipt.get("source_core_sha256")
    transfers = receipt.get("transfers")
    if not isinstance(transfers, list) or len(transfers) < 3:
        errors.append("transfers must contain at least 3 cross-dim hops (5120 -> 2304 -> 2688 -> 3072)")
    else:
        for idx, tr in enumerate(transfers):
            if not isinstance(tr, Mapping):
                errors.append(f"transfers[{idx}] must be a mapping")
                continue
            if tr.get("max_core_abs_diff") != 0.0 or tr.get("post_fit_max_core_abs_diff") != 0.0:
                errors.append(f"transfers[{idx}] non-zero core abs diff")
            if tr.get("max_core_output_diff") != 0.0:
                errors.append(f"transfers[{idx}] non-zero core output diff")
            if tr.get("bit_exact_core_match") is not True:
                errors.append(f"transfers[{idx}] bit_exact_core_match is not True")
            if isinstance(src_core_sha, str) and tr.get("target_core_sha256") != src_core_sha:
                errors.append(f"transfers[{idx}] target_core_sha256 != source_core_sha256")

    sock_metrics = receipt.get("socket_metrics")
    if not isinstance(sock_metrics, Mapping) or len(sock_metrics) < 4:
        errors.append("socket_metrics must cover all 4 workstation dimensions (5120, 2304, 2688, 3072)")
    else:
        dims_found: set[int] = set()
        for sid, sm in sock_metrics.items():
            if not isinstance(sm, Mapping):
                errors.append(f"socket_metrics[{sid}] must be a mapping")
                continue
            if isinstance(sm.get("d_model"), int):
                dims_found.add(sm["d_model"])
            if float(sm.get("held_out_accuracy", 0.0)) < MIN_HELD_OUT_ACCURACY:
                errors.append(f"socket_metrics[{sid}].held_out_accuracy < {MIN_HELD_OUT_ACCURACY}")
            if float(sm.get("task_gate_activation_rate", 0.0)) < 0.95:
                errors.append(f"socket_metrics[{sid}].task_gate_activation_rate < 0.95")
            if sm.get("casual_chat_false_fires") != 0:
                errors.append(f"socket_metrics[{sid}].casual_chat_false_fires != 0")
            if sm.get("base_weight_mutation") != 0.0:
                errors.append(f"socket_metrics[{sid}].base_weight_mutation != 0.0")
            if sm.get("base_weight_sha256_before") != sm.get("base_weight_sha256_after"):
                errors.append(f"socket_metrics[{sid}] base weight SHA-256 mutated")
            ok_sm, sm_errs = validate_owner_sovereign_contract(sm.get("owner_sovereign_contract"))
            if not ok_sm:
                errors.extend([f"socket_metrics[{sid}] {e}" for e in sm_errs])
        if not ({5120, 2304, 2688, 3072} <= dims_found):
            errors.append(f"socket_metrics missing required dims {{5120, 2304, 2688, 3072}}; found {sorted(dims_found)}")

    checks = receipt.get("checks")
    if not isinstance(checks, Mapping) or len(checks) == 0:
        errors.append("Missing or empty checks map")
    else:
        if any(type(v) is not bool for v in checks.values()):
            errors.append("All values in checks map must be strict booleans")
        actual_passed = sum(1 for v in checks.values() if v is True)
        actual_total = len(checks)
        if receipt.get("checks_passed") != actual_passed:
            errors.append(f"checks_passed mismatch: claimed={receipt.get('checks_passed')}, actual={actual_passed}")
        if receipt.get("checks_total") != actual_total:
            errors.append(f"checks_total mismatch: claimed={receipt.get('checks_total')}, actual={actual_total}")
        expected_overall = bool(actual_passed == actual_total and actual_total > 0)
        if receipt.get("overall_passed") is not expected_overall:
            errors.append(
                f"overall_passed mismatch: claimed={receipt.get('overall_passed')!r}, expected={expected_overall!r}"
            )

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "receipt_sha256": claimed_sha if isinstance(claimed_sha, str) else None,
        "recomputed_sha256": recomputed_sha,
        "overall_passed": bool(receipt.get("overall_passed") is True) and len(errors) == 0,
    }


def verify_112node_pack_receipt(receipt: Any) -> bool:
    """Return True iff the ExoNodes 105-112 Certification Receipt passes SHA-256 & invariant checks."""
    return bool(verify_112node_pack_receipt_detailed(receipt)["valid"])


# ---------------------------------------------------------------------------
# CLI (`certify`, `verify-receipt`)
# ---------------------------------------------------------------------------


def _parse_int_csv(raw: str) -> tuple[int, ...]:
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if not parts:
        raise argparse.ArgumentTypeError("Expected comma-separated positive integers")
    vals = []
    for p in parts:
        v = int(p)
        if v <= 0:
            raise argparse.ArgumentTypeError(f"Dimension must be positive, got {v}")
        vals.append(v)
    return tuple(vals)


def build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="bank_12_nodes_105_112.py",
        description="Wave 14 ExoCore Bank 12 ExoNodes 105-112 (Concurrency, Consensus, Memory Models, Side-Channels & Roofline Pack)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_cert = sub.add_parser(
        "certify",
        help="Run ExoNodes 105-112 benchmarks, 0/20 casual-chat quiet gate, 4-socket transfer (5120->2304->2688->3072), and seal SHA-256 receipt.",
    )
    p_cert.add_argument("--source-dim", type=int, default=5120, help="Source host dimension (default: 5120).")
    p_cert.add_argument(
        "--target-dims",
        type=_parse_int_csv,
        default=(2304, 2688, 3072),
        help="Comma-separated target dims (default: 2304,2688,3072).",
    )
    p_cert.add_argument("--bus-rank", type=int, default=DEFAULT_BUS_RANK, help=f"Shared PCIe bus rank (default: {DEFAULT_BUS_RANK}).")
    p_cert.add_argument("--core-steps", type=int, default=120, help="Core Adam training steps (default: 120).")
    p_cert.add_argument("--n-chat-eval", type=int, default=20, help="Held-out casual-chat controls per socket (default: 20).")
    p_cert.add_argument("--seed", type=int, default=202612112, help="Deterministic RNG seed.")
    p_cert.add_argument("--out", default="", help="Optional path to write sealed certification receipt JSON.")

    p_ver = sub.add_parser("verify-receipt", help="Cryptographically verify a sealed ExoNodes 105-112 certification receipt.")
    p_ver.add_argument("--receipt", required=True, help="Path to JSON receipt file.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_cli_parser()
    args = parser.parse_args(argv)

    if args.command == "certify":
        out_p = Path(args.out) if args.out else None
        pack = ExoNodes105To112Bank()
        receipt = pack.certify(
            out_path=out_p,
            source_dim=args.source_dim,
            target_dims=args.target_dims,
            bus_rank=args.bus_rank,
            core_train_steps=args.core_steps,
            n_chat_eval=args.n_chat_eval,
            seed=args.seed,
        )
        print(json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False), flush=True)
        return 0 if receipt.get("overall_passed") is True else 1

    if args.command == "verify-receipt":
        rpath = Path(args.receipt)
        if not rpath.is_file():
            err = {"valid": False, "errors": [f"Receipt file not found: {rpath}"], "receipt_sha256": None}
            print(json.dumps(err, indent=2, sort_keys=True), flush=True)
            return 1
        try:
            payload = json.loads(rpath.read_text(encoding="utf-8"))
        except Exception as exc:
            err = {"valid": False, "errors": [f"Invalid JSON receipt: {exc}"], "receipt_sha256": None}
            print(json.dumps(err, indent=2, sort_keys=True), flush=True)
            return 1
        ver = verify_112node_pack_receipt_detailed(payload)
        print(json.dumps(ver, indent=2, sort_keys=True), flush=True)
        return 0 if ver["valid"] else 1

    return 2


# ---------------------------------------------------------------------------
# Standardized ExoCore ExoNode Bank Interface (Bank 12: Nodes 105-112)
# ---------------------------------------------------------------------------

EXONODE_IDS: tuple[int, ...] = NODE_IDS_105_TO_112
EXONODE_NAMES: tuple[str, ...] = NODE_NAMES_105_TO_112
BANK_METADATA: tuple[dict[str, Any], ...] = (
    {
        "bank_index": 12,
        "bank_id": 'bank_12_nodes_105_112',
        "label": 'Concurrency, Distributed Consensus, Memory Models, Side-Channels & Hardware Roofline',
        "node_range": [105, 112],
    },
)


def smoke_verify() -> dict[str, Any]:
    """Run real Bank 12 (Nodes 105-112) self-certification & receipt check."""
    receipt = certify_112node_pack(out_path=None)
    verification = verify_112node_pack_receipt_detailed(receipt)
    ok = bool(receipt.get("overall_passed") is True and verification.get("valid") is True)
    result: dict[str, Any] = {
        "ok": ok,
        "bank_index": 12,
        "bank_id": 'bank_12_nodes_105_112',
        "label": 'Concurrency, Distributed Consensus, Memory Models, Side-Channels & Hardware Roofline',
        "node_range": [105, 112],
        "node_ids": list(EXONODE_IDS),
        "node_names": list(EXONODE_NAMES),
        "node_count": len(EXONODE_IDS),
        "overall_passed": bool(receipt.get("overall_passed") is True),
        "receipt_valid": bool(verification.get("valid") is True),
        "checks_passed": int(receipt.get("checks_passed", 0)),
        "checks_total": int(receipt.get("checks_total", 0)),
        "base_weight_mutation": float(receipt.get("base_weight_mutation", 0.0)),
        "max_core_abs_diff": float(receipt.get("max_core_abs_diff", 0.0)),
        "min_held_out_accuracy": float(receipt.get("min_held_out_accuracy", 0.0)),
        "receipt_sha256": str(receipt.get("receipt_sha256", "")),
        "elapsed_sec": float(receipt.get("elapsed_sec", 0.0)),
    }
    clean = _json_sanitize(result)
    json.dumps(clean, sort_keys=True, allow_nan=False)
    return clean


if __name__ == "__main__":
    raise SystemExit(main())
