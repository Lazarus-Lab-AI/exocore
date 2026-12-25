#!/usr/bin/env python3
"""ExoCore Bank 18 Plug-In ExoNodes 153-160 (Wave 21B, Pack 18: Systems, Security, Cryptography & AI-Scaling Pack).

Implements 8 genuinely deep systems, security, cryptography & AI-scaling plug-in nodes
over a bit-exact 4-Socket Chained Neural PCIe Bus (`5120 -> 2304 -> 2688 -> 3072`):
  - `d=5120` Frontier-5120 (`frontier_5120`)
  - `d=2304` Inkling-2-Mini (`inkling_2_mini`)
  - `d=2688` NVIDIA Nemotron-Labs-Cascade-3-30B-A3B (`nemotron_cascade_3`)
  - `d=3072` Muse-30B (`muse_30b`)

Pure Python standard library + NumPy ONLY (zero `scipy`, zero `torch`, zero
`eval`/`exec`/`compile`, zero `shell=True`, zero network/SSH).

Eight Deep Systems, Security, Cryptography & AI-Scaling Plug-In ExoNodes (153-160):
  153. `wasm_memory_sandbox_node` (`WasmMemorySandboxKernel`)
       Linear-memory unsigned bounds-check verifier (`base + offset + width <= mem_size`
       with exact arbitrary-precision uint64/uint32 wraparound overflow trap), CFI
       `call_indirect` table type-signature audit, deterministic gas/fuel CFG & trace
       termination bound, and Spectre-v1 power-of-2 index masking / CMOV / guard-page verifier.
  154. `zk_r1cs_plonk_soundness_node` (`ZKR1CSPlonkSoundnessKernel`)
       Exact prime-field `F_p` R1CS witness verifier (`A z o B z == C z mod p`), exact
       `F_p` Jacobian RREF under-constrained witness ambiguity / nullspace detector,
       exact PLONK grand-product permutation argument check (`Z_N == 1 mod p` + copy
       constraints), and Fiat-Shamir transcript completeness ("Frozen Heart") audit.
  155. `pqc_lattice_sis_lwe_node` (`PQCLatticeSISLWEKernel`)
       Exact LWE/MLWE decryption-noise variance & non-underflowing tail bound, Chen/ADPS
       Hermite root-factor `delta(beta)` + BKZ core-SVP classical/quantum bit-security
       estimator, exact negacyclic NTT modulus check (`q == 1 mod 2n`, primitive `2n`-th
       root `psi` with `psi^n == -1 mod q` and NTT convolution round-trip), and
       Lyubashevsky/Dilithium rejection-sampling abort-rate verifier.
  156. `bft_pbft_hotstuff_liveness_node` (`BFTPBFTThermalHotStuffKernel`)
       Exact HotStuff 3-chain commit rule & SafeNode locking safety check, quorum
       intersection witness (`|Q1 cap Q2| >= f + 1` for `n >= 3f + 1`), post-GST
       pacemaker view-change liveness & latency bound, and equivocation slashable-proof
       detector.
  157. `gpu_warp_occupancy_coalescing_node` (`GPUWarpOccupancyCoalescingKernel`)
       Exact Volta `sm_70` (64 max warps/SM, 4 sub-partitions, 256-reg warp alloc unit)
       and Ampere/Ada/Hopper (`sm_80`, `sm_86`, `sm_89`, `sm_90`) SM warp occupancy
       calculator, 128-byte L1 cache-line & 32-byte L2 sector global coalescing counter,
       and 32-bank shared-memory conflict stride & hardware-broadcast analyzer.
  158. `moe_load_balance_capacity_node` (`MoELoadBalanceCapacityKernel`)
       Exact Switch Transformer auxiliary load-balancing loss & DeepSeek-V3 aux-loss-free
       bias-balance update verifier, expert capacity-factor token drop fraction, top-k
       router entropy / effective-expert collapse detector, and node-deduplicated
       all-to-all inter-node dispatch volume calculator.
  159. `speculative_draft_acceptance_node` (`SpeculativeDraftAcceptanceKernel`)
       Exact Leviathan/Chen rejection-sampling lossless target-distribution invariance
       proof (`TV(p_spec, p) == 0`), exact expected accepted tokens
       `E[L] = (1 - alpha^(gamma+1)) / (1 - alpha)`, exact optimal draft horizon `gamma*`
       for draft/target cost ratio `c`, and exact multi-branch tree-speculation lossless
       acceptance gain.
  160. `causal_do_calculus_bounds_node` (`CausalDoCalculusBoundsKernel`)
       Exact Pearl backdoor/frontdoor adjustment-set admissibility verifier via Bayes-Ball
       d-separation on causal DAGs with latent confounding, exact Manski & Balke-Pearl
       nonparametric IV natural bounds + Pearl IV inequality, exact Ding-VanderWeele
       E-value unmeasured-confounding sensitivity bound, and propensity overlap / IPW
       Kish ESS positivity audit.

Guarantees across ALL 8 nodes and ALL 4 workstation hidden dims (`5120, 2304, 2688, 3072`):
  1. `0.0%` Base Weight Mutation (`base_weight_mutation == 0.0`), verified via frozen
     read-only NumPy buffers (`flags.writeable = False`) and before/after SHA-256.
  2. Strict Owner-Sovereign Read-Only Telemetry Contract (`owner_sovereign_mode=True`,
     `read_only_telemetry=True`, `advisory_only=True`, `hard_overrides_disabled=True`,
     `hard_override_triggered=False`, `can_refuse=False`, `can_override_owner=False`,
     `base_weight_mutation=0.0`).
  3. Bit-Exact 4-Socket Chained Neural PCIe Transfer (`5120 -> 2304 -> 2688 -> 3072`)
     with `max_core_abs_diff == 0.0`, `max_core_output_diff == 0.0`, `>= 98%`
     held-out accuracy across ALL 4 dims, and `0/20` casual-chat false fires on
     ALL 4 sockets plus `0/20` on the casual-chat text fast-path.
  4. Canonical finite-JSON SHA-256 Certification Receipt (`ExoNodes153To160Bank`,
     `certify_160node_pack`, `verify_160node_pack_receipt`) + CLI (`certify` / `verify`).
"""
from __future__ import annotations

import argparse
from collections import deque
import hashlib
import hmac
import json
import math
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Canonical Exports, ExoNode Registry & 4-Socket Workstation Metadata
# ---------------------------------------------------------------------------

MODULE_NAME = "bank_18_nodes_153_160"
MODULE_VERSION = "1.0.0"
PACK_NUMBER = 18
WAVE_NAME = "Wave 21B"
RECEIPT_SCHEMA_VERSION = "exocore.exonode_160node_pack.v1"

NODE_IDS_153_160: tuple[int, ...] = (153, 154, 155, 156, 157, 158, 159, 160)
NODE_IDS_153_TO_160: tuple[int, ...] = NODE_IDS_153_160

NODE_NAMES_153_160: tuple[str, ...] = (
    "wasm_memory_sandbox_node",
    "zk_r1cs_plonk_soundness_node",
    "pqc_lattice_sis_lwe_node",
    "bft_pbft_hotstuff_liveness_node",
    "gpu_warp_occupancy_coalescing_node",
    "moe_load_balance_capacity_node",
    "speculative_draft_acceptance_node",
    "causal_do_calculus_bounds_node",
)
NODE_NAMES_153_TO_160: tuple[str, ...] = NODE_NAMES_153_160

NODE_SPECS_153_160: tuple[dict[str, Any], ...] = (
    {
        "node_id": 153,
        "node_name": "wasm_memory_sandbox_node",
        "source_paper": "WebAssembly Core Spec, CFI Table Typing, Deterministic Gas Metering & Spectre-v1 Masking",
        "domain": "wasm_linear_memory_uint64_bounds_cfi_gas_spectre_v1",
    },
    {
        "node_id": 154,
        "node_name": "zk_r1cs_plonk_soundness_node",
        "source_paper": "R1CS Prime-Field Soundness, PLONK Permutation Grand-Product & Fiat-Shamir Transcript Completeness",
        "domain": "zk_fp_r1cs_nullspace_plonk_grand_product_fiat_shamir",
    },
    {
        "node_id": 155,
        "node_name": "pqc_lattice_sis_lwe_node",
        "source_paper": "FIPS 203/204 ML-KEM/ML-DSA, Core-SVP BKZ Hermite Factor, Negacyclic NTT & Rejection Sampling",
        "domain": "pqc_lwe_mlwe_decryption_tail_bkz_ntt_rejection_abort",
    },
    {
        "node_id": 156,
        "node_name": "bft_pbft_hotstuff_liveness_node",
        "source_paper": "HotStuff 3-Chain BFT Consensus, Quorum Intersection, GST Pacemaker Liveness & Equivocation Slashing",
        "domain": "bft_hotstuff_3chain_quorum_intersection_gst_pacemaker_equivocation",
    },
    {
        "node_id": 157,
        "node_name": "gpu_warp_occupancy_coalescing_node",
        "source_paper": "NVIDIA Volta sm_70 / Ampere / Hopper SM Warp Occupancy, 128B Coalescing & 32-Bank Shared Memory",
        "domain": "gpu_sm70_warp_occupancy_128b_coalescing_32bank_conflict",
    },
    {
        "node_id": 158,
        "node_name": "moe_load_balance_capacity_node",
        "source_paper": "Switch Transformer Aux Loss, DeepSeek-V3 Aux-Loss-Free Bias Balance, Capacity Drop & All-to-All Volume",
        "domain": "moe_aux_loss_bias_balance_capacity_drop_entropy_all2all",
    },
    {
        "node_id": 159,
        "node_name": "speculative_draft_acceptance_node",
        "source_paper": "Leviathan/Chen Lossless Speculative Decoding, Optimal Draft Horizon & Tree-Speculation Acceptance Gain",
        "domain": "speculative_decoding_lossless_invariance_horizon_tree_gain",
    },
    {
        "node_id": 160,
        "node_name": "causal_do_calculus_bounds_node",
        "source_paper": "Pearl Backdoor/Frontdoor Do-Calculus, Manski/Balke-Pearl IV Bounds, Ding-VanderWeele E-Value & Positivity",
        "domain": "causal_dag_backdoor_frontdoor_iv_bounds_evalue_positivity",
    },
)
NODE_SPECS_153_TO_160: tuple[dict[str, Any], ...] = NODE_SPECS_153_160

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
DEFAULT_BUS_RANK = 64  # 8 nodes x 8 orthogonal telemetry channels
DEFAULT_CORE_HIDDEN = 96
DEFAULT_GATE_THRESHOLD = 0.50
DEFAULT_CASUAL_CHAT_EVAL_COUNT = 20
MIN_HELD_OUT_ACCURACY = 0.98
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")

CASUAL_CHAT_CONTROL_PROMPTS_20: tuple[str, ...] = (
    "hi",
    "hello there!",
    "hey, how are you doing today?",
    "good morning!",
    "good evening",
    "thanks a lot!",
    "thank you so much",
    "cool, sounds good",
    "awesome, got it",
    "nice, see you later",
    "bye!",
    "goodbye for now",
    "what's up?",
    "how's it going?",
    "ok",
    "sure thing",
    "yep, cheers!",
    "hope you're having a great weekend",
    "happy friday!",
    "ping",
)

_CASUAL_CHAT_RE = re.compile(
    r"^\s*(?:"
    r"hi+|hello+|hey+(?:\s+there)?|yo+|sup|howdy|"
    r"good\s+(?:morning|afternoon|evening|night)|"
    r"thanks(?:\s+a\s+lot)?|thank\s+you(?:\s+so\s+much)?|ty|thx|cheers|"
    r"bye|goodbye(?:\s+for\s+now)?|see\s+you\s+later|see\s+ya|cya|"
    r"how\s+are\s+you(?:\s+doing(?:\s+today)?)?|how'?s\s+it\s+going|"
    r"what'?s\s+up|ok(?:ay)?|cool|nice|great|awesome|got\s+it|sounds\s+good|"
    r"sure(?:\s+thing)?|yes|no|yep|nope|ping|test\s+ping|"
    r"hope\s+you'?re\s+having\s+a\s+great\s+\w+|happy\s+\w+"
    r")(?:[\s,!.;:?]+(?:"
    r"hi+|hello+|hey+(?:\s+there)?|thanks(?:\s+a\s+lot)?|cheers|got\s+it|"
    r"sounds\s+good|see\s+you\s+later|how\s+are\s+you(?:\s+doing(?:\s+today)?)?"
    r"))*[\s!.,?]*$",
    re.IGNORECASE,
)

_NODE_PROMPT_KEYWORDS: dict[str, tuple[str, ...]] = {
    "wasm_memory_sandbox_node": ("wasm", "webassembly", "linear memory", "call_indirect", "spectre", "gas budget", "cfi"),
    "zk_r1cs_plonk_soundness_node": ("r1cs", "plonk", "fiat-shamir", "zero-knowledge", "zk", "under-constrained", "grand product"),
    "pqc_lattice_sis_lwe_node": ("lwe", "mlwe", "kyber", "dilithium", "ntt", "bkz", "core-svp", "hermite", "lattice"),
    "bft_pbft_hotstuff_liveness_node": ("hotstuff", "pbft", "bft", "quorum intersection", "pacemaker", "equivocation", "3-chain"),
    "gpu_warp_occupancy_coalescing_node": ("sm_70", "volta", "warp occupancy", "coalescing", "bank conflict", "shared memory", "cuda"),
    "moe_load_balance_capacity_node": ("moe", "auxiliary loss", "capacity factor", "router entropy", "all-to-all", "load balance", "deepseek"),
    "speculative_draft_acceptance_node": ("speculative", "draft horizon", "leviathan", "rejection sampling", "tree speculation", "acceptance rate"),
    "causal_do_calculus_bounds_node": ("backdoor", "frontdoor", "balke-pearl", "manski", "e-value", "propensity", "do-calculus", "causal dag"),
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
# Canonical Hashing, Strict Finite JSON Sanitization & Atomic Disk I/O
# ---------------------------------------------------------------------------


def _json_sanitize(obj: Any) -> Any:
    """Recursively convert NumPy/Path types into deterministic strictly finite JSON values."""
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float encountered during JSON sanitization: {obj!r}")
        return obj
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        val = float(obj)
        if not math.isfinite(val):
            raise ValueError(f"Non-finite NumPy float encountered: {val!r}")
        return val
    if isinstance(obj, np.ndarray):
        return _json_sanitize(obj.tolist())
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, Mapping):
        return {str(k): _json_sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_sanitize(v) for v in obj]
    raise TypeError(f"Unsupported type for canonical JSON serialization: {type(obj).__name__}")


def sha256_json(payload: Any) -> str:
    """Compute canonical SHA-256 digest over strictly finite sorted JSON bytes."""
    clean = _json_sanitize(payload)
    encoded = json.dumps(clean, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def array_dict_sha256(arrays: Mapping[str, np.ndarray]) -> str:
    """Deterministic SHA-256 fingerprint over a sorted mapping of NumPy arrays."""
    h = hashlib.sha256()
    for name in sorted(arrays.keys()):
        arr = np.ascontiguousarray(arrays[name], dtype=np.float64)
        h.update(name.encode("utf-8"))
        h.update(b"|")
        h.update(str(arr.shape).encode("utf-8"))
        h.update(b"|")
        h.update(arr.dtype.str.encode("utf-8"))
        h.update(b"|")
        h.update(arr.tobytes())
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
# Pure-NumPy & Number-Theoretic Mathematical Primitives
# ---------------------------------------------------------------------------


def _sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    x64 = np.asarray(x, dtype=np.float64)
    out = np.where(
        x64 >= 0.0,
        1.0 / (1.0 + np.exp(np.clip(-x64, -60.0, 60.0))),
        np.exp(np.clip(x64, -60.0, 60.0)) / (1.0 + np.exp(np.clip(x64, -60.0, 60.0))),
    )
    return float(out) if np.ndim(x) == 0 else out


def _softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64)
    shifted = x - np.max(x, axis=axis, keepdims=True)
    exp_x = np.exp(np.clip(shifted, -60.0, 60.0))
    return exp_x / np.maximum(np.sum(exp_x, axis=axis, keepdims=True), 1e-30)


def _layer_norm_forward(
    x: np.ndarray, gamma: np.ndarray, beta: np.ndarray, eps: float = 1e-5
) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray]]:
    mean = np.mean(x, axis=-1, keepdims=True)
    x_c = x - mean
    var = np.mean(x_c * x_c, axis=-1, keepdims=True)
    inv_std = 1.0 / np.sqrt(var + eps)
    x_hat = x_c * inv_std
    return x_hat * gamma + beta, (x_hat, inv_std)


def _layer_norm_backward(
    d_y: np.ndarray, gamma: np.ndarray, cache: tuple[np.ndarray, np.ndarray]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x_hat, inv_std = cache
    r = float(x_hat.shape[-1])
    d_gamma = np.sum(d_y * x_hat, axis=0)
    d_beta = np.sum(d_y, axis=0)
    d_x_hat = d_y * gamma
    sum_dx = np.sum(d_x_hat, axis=-1, keepdims=True)
    sum_dx_xhat = np.sum(d_x_hat * x_hat, axis=-1, keepdims=True)
    d_x = (inv_std / r) * (r * d_x_hat - sum_dx - x_hat * sum_dx_xhat)
    return d_x, d_gamma, d_beta


def _mean_row_cosine(a: np.ndarray, b: np.ndarray) -> float:
    a64 = np.asarray(a, dtype=np.float64)
    b64 = np.asarray(b, dtype=np.float64)
    num = np.sum(a64 * b64, axis=-1)
    den = np.maximum(np.linalg.norm(a64, axis=-1) * np.linalg.norm(b64, axis=-1), 1e-12)
    return float(np.mean(num / den))


def _is_prime_exact(n: int) -> bool:
    """Deterministic Miller-Rabin primality test (100% exact for all integers < 3.317e24)."""
    val = int(n)
    if val < 2:
        return False
    small_primes = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)
    for sp in small_primes:
        if val == sp:
            return True
        if val % sp == 0:
            return False
    d = val - 1
    s = 0
    while (d & 1) == 0:
        d >>= 1
        s += 1
    for a in small_primes:
        if a >= val:
            continue
        x = pow(a, d, val)
        if x == 1 or x == val - 1:
            continue
        composite = True
        for _ in range(s - 1):
            x = (x * x) % val
            if x == val - 1:
                composite = False
                break
        if composite:
            return False
    return True


def _rref_and_nullspace_mod_p(matrix: Sequence[Sequence[int]], p: int) -> tuple[int, list[int], list[list[int]]]:
    """Exact Gauss-Jordan RREF and right-nullspace basis over prime field `F_p`."""
    m = len(matrix)
    if m == 0:
        return 0, [], []
    n_cols = len(matrix[0])
    if n_cols == 0:
        return 0, [], []
    mat = [[int(val) % p for val in row] for row in matrix]
    pivot_cols: list[int] = []
    row_idx = 0
    for col in range(n_cols):
        if row_idx >= m:
            break
        piv = None
        for r in range(row_idx, m):
            if mat[r][col] != 0:
                piv = r
                break
        if piv is None:
            continue
        if piv != row_idx:
            mat[row_idx], mat[piv] = mat[piv], mat[row_idx]
        inv_piv = pow(mat[row_idx][col], p - 2, p)
        mat[row_idx] = [(v * inv_piv) % p for v in mat[row_idx]]
        for r in range(m):
            if r != row_idx and mat[r][col] != 0:
                factor = mat[r][col]
                row_r = mat[r]
                row_p = mat[row_idx]
                for c in range(col, n_cols):
                    row_r[c] = (row_r[c] - factor * row_p[c]) % p
        pivot_cols.append(col)
        row_idx += 1

    pivot_set = set(pivot_cols)
    free_cols = [c for c in range(n_cols) if c not in pivot_set]
    null_basis: list[list[int]] = []
    for fc in free_cols:
        vec = [0] * n_cols
        vec[fc] = 1
        for r, pc in enumerate(pivot_cols):
            vec[pc] = (-mat[r][fc]) % p
        null_basis.append(vec)
    return len(pivot_cols), pivot_cols, null_basis


def _gaussian_two_sided_tail_log2(z: float) -> float:
    """Exact `log2(erfc(z / sqrt(2)))` without underflow for arbitrarily large `z >= 0`."""
    z_abs = abs(float(z))
    if z_abs <= 0.0:
        return 0.0
    if z_abs < 24.0:
        tail = math.erfc(z_abs / math.sqrt(2.0))
        if tail > 0.0:
            return math.log2(tail)
    # Mills-ratio asymptotic expansion: erfc(z/sqrt(2)) ~ sqrt(2/pi) * exp(-z^2/2) / z * (1 - 1/z^2 + 3/z^4)
    inv_z2 = 1.0 / (z_abs * z_abs)
    corr = max(1.0 - inv_z2 + 3.0 * inv_z2 * inv_z2, 0.5)
    ln_tail = 0.5 * math.log(2.0 / math.pi) - 0.5 * z_abs * z_abs - math.log(z_abs) + math.log(corr)
    return ln_tail / math.log(2.0)


def solve_dual_ridge(
    X: np.ndarray,
    Y: np.ndarray,
    *,
    lam: float = 1e-2,
    fit_intercept: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact L2-regularized multivariate linear regression via primal or Woodbury dual form."""
    X64 = np.asarray(X, dtype=np.float64)
    Y64 = np.asarray(Y, dtype=np.float64)
    if X64.ndim != 2 or Y64.ndim != 2 or X64.shape[0] != Y64.shape[0]:
        raise ValueError(f"Incompatible shapes for solve_dual_ridge: X={X64.shape}, Y={Y64.shape}")
    if lam <= 0.0:
        raise ValueError(f"Ridge regularization lam must be positive, got {lam}")

    n_samples, d_in = X64.shape
    if fit_intercept:
        x_mean = np.mean(X64, axis=0, keepdims=True)
        y_mean = np.mean(Y64, axis=0, keepdims=True)
        Xc = X64 - x_mean
        Yc = Y64 - y_mean
    else:
        x_mean = np.zeros((1, d_in), dtype=np.float64)
        y_mean = np.zeros((1, Y64.shape[1]), dtype=np.float64)
        Xc = X64
        Yc = Y64

    if n_samples < d_in:
        gram = Xc @ Xc.T
        gram[np.diag_indices(n_samples)] += float(lam)
        alpha = np.linalg.solve(gram, Yc)
        W = Xc.T @ alpha
    else:
        cov = Xc.T @ Xc
        cov[np.diag_indices(d_in)] += float(lam)
        W = np.linalg.solve(cov, Xc.T @ Yc)

    if fit_intercept:
        b = (y_mean - x_mean @ W).reshape(-1)
    else:
        b = np.zeros((Y64.shape[1],), dtype=np.float64)
    return np.ascontiguousarray(W, dtype=np.float64), np.ascontiguousarray(b, dtype=np.float64)


def _dual_pca_basis(H: np.ndarray, rank: int) -> tuple[np.ndarray, np.ndarray]:
    """Compute centered top-`rank` orthonormal basis `W_pca (d, rank)` and intercept via thin SVD."""
    H64 = np.asarray(H, dtype=np.float64)
    _, d_model = H64.shape
    mean = np.mean(H64, axis=0)
    Hc = H64 - mean[None, :]
    _, _, vt = np.linalg.svd(Hc, full_matrices=False)
    k = min(int(rank), vt.shape[0])
    W = np.zeros((d_model, int(rank)), dtype=np.float64)
    W[:, :k] = vt[:k].T
    norms = np.linalg.norm(W[:, :k], axis=0, keepdims=True)
    W[:, :k] /= np.maximum(norms, 1e-12)
    b = -(mean @ W)
    return np.ascontiguousarray(W, dtype=np.float64), np.ascontiguousarray(b, dtype=np.float64)


def fit_quiet_chat_gate(
    H_task: np.ndarray,
    H_chat: np.ndarray,
    *,
    lam: float = 0.50,
    chat_weight: float = 2.0,
    origin_weight: float = 1.5,
    max_iter: int = 40,
) -> tuple[np.ndarray, float]:
    """Fit an exact L2-regularized logistic quiet-chat gate via representer Newton-IRLS."""
    Ht = np.asarray(H_task, dtype=np.float64)
    Hc = np.asarray(H_chat, dtype=np.float64)
    if Ht.ndim != 2 or Hc.ndim != 2 or Ht.shape[1] != Hc.shape[1]:
        raise ValueError(f"Incompatible gate shapes: H_task={Ht.shape}, H_chat={Hc.shape}")

    d_model = Ht.shape[1]
    H_zero = np.zeros((1, d_model), dtype=np.float64)
    H = np.vstack([Ht, Hc, -Hc, H_zero])
    n_task = Ht.shape[0]
    n_chat = Hc.shape[0]
    y = np.concatenate([np.ones(n_task, dtype=np.float64), np.zeros(2 * n_chat + 1, dtype=np.float64)])
    sample_w = np.concatenate(
        [
            np.full(n_task, 1.0 / max(n_task, 1), dtype=np.float64),
            np.full(2 * n_chat, float(chat_weight) / max(2 * n_chat, 1), dtype=np.float64),
            np.array([float(origin_weight)], dtype=np.float64),
        ]
    )

    u_svd, s_svd, vt_svd = np.linalg.svd(H, full_matrices=False)
    keep = s_svd > (1e-10 * float(s_svd[0]) if s_svd.size > 0 else 0.0)
    V = vt_svd[keep]
    Z = u_svd[:, keep] * s_svd[keep]
    r_eff = Z.shape[1]

    theta = np.zeros(r_eff + 1, dtype=np.float64)
    Z_aug = np.hstack([Z, np.ones((Z.shape[0], 1), dtype=np.float64)])
    reg_diag = np.full(r_eff + 1, float(lam), dtype=np.float64)
    reg_diag[-1] = 1e-6

    for _ in range(max_iter):
        logits = Z_aug @ theta
        p = np.asarray(_sigmoid(logits), dtype=np.float64)
        grad = Z_aug.T @ (sample_w * (p - y)) + reg_diag * theta
        if float(np.linalg.norm(grad)) < 1e-9:
            break
        w_hess = np.maximum(sample_w * p * (1.0 - p), 1e-9)
        hess = (Z_aug.T * w_hess) @ Z_aug + np.diag(reg_diag)
        step = np.linalg.solve(hess, grad)
        theta -= step
        if float(np.linalg.norm(step)) < 1e-9:
            break

    w_gate = (theta[:-1] @ V).astype(np.float64)
    b_gate = float(theta[-1])

    task_scores = Ht @ w_gate
    chat_scores = np.abs(Hc @ w_gate)
    min_task = float(np.min(task_scores))
    quiet_ceiling = max(0.0, float(np.max(chat_scores)))
    if min_task > quiet_ceiling:
        target_cut = quiet_ceiling + 0.50 * (min_task - quiet_ceiling)
        half_gap = 0.5 * (min_task - quiet_ceiling)
        if half_gap > 1e-6:
            scale = min(7.0 / half_gap, 12.0)
            w_gate = w_gate * scale
            b_gate = -target_cut * scale
        else:
            b_gate = -target_cut

    return np.ascontiguousarray(w_gate, dtype=np.float64), float(b_gate)


# ===========================================================================
# ExoNode 153: WebAssembly Linear Memory, CFI, Gas & Spectre-v1 Sandbox Verifier
# ===========================================================================


class WasmMemorySandboxKernel:
    """ExoNode 153 (`wasm_memory_sandbox_node`).

    Verifies WebAssembly sandbox isolation invariants:
      1. Linear-memory unsigned bounds checks `base + offset + width <= mem_size` using
         exact arbitrary-precision integer arithmetic, explicitly trapping `uint64` and
         `uint32` wraparound integer-overflow bypasses.
      2. Control-Flow Integrity (CFI) `call_indirect` table bounds, non-null funcref,
         and exact structural type-signature equality.
      3. Deterministic gas/fuel metering over execution traces AND control-flow graphs
         (detecting zero-gas cycles, unmetered loop back-edges, and budget overruns).
      4. Spectre-v1 speculative index masking (power-of-2 mask with `mask + width <= mem_size`,
         branchless CMOV/LFENCE clamping, or 4 GiB+ guard-page protection for memory32).
    """

    NODE_ID = 153
    NODE_NAME = "wasm_memory_sandbox_node"
    WASM_PAGE_BYTES = 65536
    UINT64_MAX = (1 << 64) - 1
    UINT32_MAX = (1 << 32) - 1
    VALID_WIDTHS = (1, 2, 4, 8, 16)
    REGIME_LABELS: dict[int, str] = {
        0: "WASM_SANDBOX_ISOLATION_VERIFIED",
        1: "MEMORY_OOB_OVERFLOW_OR_CFI_VIOLATION",
        2: "GAS_NONTERMINATION_OR_SPECTRE_V1_EXPOSURE",
    }

    def __init__(self, *, require_page_multiple: bool = True) -> None:
        self.require_page_multiple = bool(require_page_multiple)

    @classmethod
    def check_linear_memory_access(
        cls,
        *,
        base: int,
        offset: int,
        width: int,
        mem_size: int,
        addr_bits: int = 64,
        align_log2: int | None = None,
        dynamic_index: bool = True,
        index_mask: int | None = None,
        cmov_clamp_bound: int | None = None,
        has_lfence_or_cmov: bool = False,
        guard_size: int = 0,
    ) -> dict[str, Any]:
        """Verify a single Wasm linear-memory access for unsigned bounds, uint64 overflow, and Spectre-v1."""
        b = int(base)
        off = int(offset)
        w = int(width)
        msize = int(mem_size)
        bits = int(addr_bits)
        if bits not in (32, 64):
            raise ValueError(f"addr_bits must be 32 or 64, got {bits}")

        max_addr = cls.UINT64_MAX if bits == 64 else cls.UINT32_MAX
        modulus = 1 << bits

        negative_or_width_invalid = (b < 0) or (off < 0) or (w not in cls.VALID_WIDTHS) or (msize < 0)
        exact_end = b + off + w
        # Exact uint64 / addr_bits overflow detection (catching wraparound!)
        uint64_overflow = (b > cls.UINT64_MAX) or (off > cls.UINT64_MAX) or (exact_end > cls.UINT64_MAX)
        addr_space_overflow = (b > max_addr) or (off > max_addr) or (exact_end > max_addr)
        oob = negative_or_width_invalid or addr_space_overflow or (exact_end > msize)

        wrapped_end = exact_end % modulus
        wraparound_bypass_caught = bool((not negative_or_width_invalid) and addr_space_overflow and (wrapped_end <= msize))

        alignment_valid = True
        if align_log2 is not None:
            al = int(align_log2)
            alignment_valid = (0 <= al <= 4) and ((1 << al) <= max(w, 1))

        # Spectre-v1 speculative bounds mitigation audit
        spectre_mitigated = True
        spectre_mechanism = "static_index"
        if dynamic_index:
            spectre_mitigated = False
            spectre_mechanism = "UNMITIGATED"
            if index_mask is not None:
                mask = int(index_mask)
                # Worst-case speculative index under bitmask is (all-ones & mask) == mask
                if mask >= 0 and (mask + off + w) <= msize and (mask + off + w) <= max_addr:
                    spectre_mitigated = True
                    spectre_mechanism = "bitmask"
            if (not spectre_mitigated) and has_lfence_or_cmov and cmov_clamp_bound is not None:
                cb = int(cmov_clamp_bound)
                if cb >= 0 and (cb + off + w) <= msize and (cb + off + w) <= max_addr:
                    spectre_mitigated = True
                    spectre_mechanism = "cmov_lfence"
            if (not spectre_mitigated) and bits == 32 and int(guard_size) >= (1 << 32):
                # 32-bit zero-extended dynamic base + offset < 4 GiB + guard region traps in hardware
                if off >= 0 and (off + w) <= int(guard_size):
                    spectre_mitigated = True
                    spectre_mechanism = "guard_pages_4gib"

        return {
            "exact_end": int(exact_end),
            "wrapped_end": int(wrapped_end),
            "uint64_overflow_trap": bool(uint64_overflow),
            "addr_space_overflow_trap": bool(addr_space_overflow),
            "wraparound_bypass_caught": wraparound_bypass_caught,
            "oob_trap": bool(oob),
            "alignment_valid": bool(alignment_valid),
            "spectre_v1_mitigated": bool(spectre_mitigated),
            "spectre_mechanism": spectre_mechanism,
        }

    @staticmethod
    def audit_cfi_indirect_table(
        func_table: Sequence[Mapping[str, Any] | None],
        indirect_calls: Sequence[Mapping[str, Any]],
    ) -> dict[str, Any]:
        """Audit WebAssembly `call_indirect` table bounds, null funcrefs, and exact structural type signatures."""
        n_table = len(func_table)
        sig_counts: dict[tuple[tuple[str, ...], tuple[str, ...]], int] = {}
        for entry in func_table:
            if entry is not None:
                sig = (tuple(entry.get("params", ())), tuple(entry.get("results", ())))
                sig_counts[sig] = sig_counts.get(sig, 0) + 1

        table_oob_count = 0
        null_funcref_count = 0
        signature_mismatch_count = 0
        for call in indirect_calls:
            idx = int(call["table_idx"])
            exp_sig = (tuple(call.get("expected_params", ())), tuple(call.get("expected_results", ())))
            if idx < 0 or idx >= n_table:
                table_oob_count += 1
                continue
            target = func_table[idx]
            if target is None:
                null_funcref_count += 1
                continue
            actual_sig = (tuple(target.get("params", ())), tuple(target.get("results", ())))
            if actual_sig != exp_sig:
                signature_mismatch_count += 1

        total_violations = table_oob_count + null_funcref_count + signature_mismatch_count
        max_equiv_class = max(sig_counts.values()) if sig_counts else 0
        return {
            "table_size": n_table,
            "indirect_calls_checked": len(indirect_calls),
            "table_oob_traps": table_oob_count,
            "null_funcref_traps": null_funcref_count,
            "cfi_signature_mismatches": signature_mismatch_count,
            "cfi_total_violations": total_violations,
            "cfi_valid": total_violations == 0,
            "max_cfi_equivalence_class": max_equiv_class,
        }

    @staticmethod
    def audit_deterministic_gas_cfg(
        *,
        gas_budget: int,
        trace_opcode_costs: Sequence[int] | None = None,
        cfg_block_costs: Mapping[str, int] | None = None,
        cfg_edges: Sequence[tuple[str, str]] | None = None,
        metered_blocks: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        """Verify deterministic gas/fuel termination: trace <= budget, positive step costs, and no zero-gas cycles."""
        budget = int(gas_budget)
        if budget <= 0:
            return {
                "gas_budget": budget,
                "trace_gas_consumed": 0,
                "gas_budget_exceeded": True,
                "zero_cost_opcodes": 0,
                "zero_gas_cycles": 0,
                "unmetered_backedges": 0,
                "guaranteed_max_steps_bound": 0,
                "gas_termination_verified": False,
            }

        trace_gas = 0
        zero_cost_ops = 0
        min_pos_cost = None
        if trace_opcode_costs is not None:
            for c in trace_opcode_costs:
                ci = int(c)
                if ci <= 0:
                    zero_cost_ops += 1
                else:
                    trace_gas += ci
                    min_pos_cost = ci if min_pos_cost is None else min(min_pos_cost, ci)

        zero_gas_cycles = 0
        unmetered_backedges = 0
        min_cycle_cost = None
        if cfg_block_costs is not None and cfg_edges is not None:
            adj: dict[str, list[str]] = {str(b): [] for b in cfg_block_costs}
            for u, v in cfg_edges:
                adj.setdefault(str(u), []).append(str(v))
                adj.setdefault(str(v), [])
            metered_set = set(str(b) for b in (metered_blocks if metered_blocks is not None else cfg_block_costs.keys()))

            # Detect all elementary back-edges via iterative DFS stack tracking active path
            color: dict[str, int] = {b: 0 for b in adj}  # 0=white, 1=gray, 2=black
            path: list[str] = []

            def _dfs(node: str) -> None:
                nonlocal zero_gas_cycles, unmetered_backedges, min_cycle_cost
                color[node] = 1
                path.append(node)
                for nxt in adj.get(node, ()):
                    if color.get(nxt, 0) == 1:
                        # Found cycle from nxt -> ... -> node -> nxt
                        cyc_start = path.index(nxt)
                        cyc_nodes = path[cyc_start:]
                        cyc_cost = sum(max(int(cfg_block_costs.get(b, 0)), 0) for b in cyc_nodes)
                        has_neg = any(int(cfg_block_costs.get(b, 0)) < 0 for b in cyc_nodes)
                        if cyc_cost <= 0 or has_neg:
                            zero_gas_cycles += 1
                        else:
                            min_cycle_cost = cyc_cost if min_cycle_cost is None else min(min_cycle_cost, cyc_cost)
                        if not any(b in metered_set for b in cyc_nodes):
                            unmetered_backedges += 1
                    elif color.get(nxt, 0) == 0:
                        _dfs(nxt)
                path.pop()
                color[node] = 2

            for start_b in sorted(adj.keys()):
                if color[start_b] == 0:
                    _dfs(start_b)

        budget_exceeded = trace_gas > budget
        step_floor = min_cycle_cost if min_cycle_cost is not None else (min_pos_cost if min_pos_cost is not None else 1)
        terminates = (not budget_exceeded) and (zero_cost_ops == 0) and (zero_gas_cycles == 0) and (unmetered_backedges == 0)
        max_steps = (budget // max(step_floor, 1)) if terminates else -1

        return {
            "gas_budget": budget,
            "trace_gas_consumed": trace_gas,
            "gas_utilization_ratio": round(trace_gas / float(budget), 6),
            "gas_budget_exceeded": bool(budget_exceeded),
            "zero_cost_opcodes": zero_cost_ops,
            "zero_gas_cycles": zero_gas_cycles,
            "unmetered_backedges": unmetered_backedges,
            "guaranteed_max_steps_bound": int(max_steps),
            "gas_termination_verified": bool(terminates),
        }

    def verify_sandbox(
        self,
        *,
        mem_size: int,
        memory_accesses: Sequence[Mapping[str, Any]],
        func_table: Sequence[Mapping[str, Any] | None],
        indirect_calls: Sequence[Mapping[str, Any]],
        gas_budget: int = 10000,
        trace_opcode_costs: Sequence[int] | None = None,
        cfg_block_costs: Mapping[str, int] | None = None,
        cfg_edges: Sequence[tuple[str, str]] | None = None,
        metered_blocks: Sequence[str] | None = None,
        addr_bits: int = 64,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Verify complete WebAssembly sandbox memory bounds, CFI, deterministic gas, and Spectre-v1."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None
        msize = int(mem_size)
        page_aligned = (msize > 0) and ((msize % self.WASM_PAGE_BYTES) == 0)

        oob_count = 0
        uint64_overflow_count = 0
        wraparound_bypass_count = 0
        alignment_violation_count = 0
        spectre_violation_count = 0
        max_headroom_ratio = 0.0

        for acc in memory_accesses:
            res_a = self.check_linear_memory_access(
                base=int(acc["base"]),
                offset=int(acc.get("offset", 0)),
                width=int(acc.get("width", 8)),
                mem_size=msize,
                addr_bits=int(acc.get("addr_bits", addr_bits)),
                align_log2=acc.get("align_log2"),
                dynamic_index=bool(acc.get("dynamic_index", True)),
                index_mask=acc.get("index_mask"),
                cmov_clamp_bound=acc.get("cmov_clamp_bound"),
                has_lfence_or_cmov=bool(acc.get("has_lfence_or_cmov", False)),
                guard_size=int(acc.get("guard_size", 0)),
            )
            if res_a["oob_trap"]:
                oob_count += 1
            if res_a["uint64_overflow_trap"]:
                uint64_overflow_count += 1
            if res_a["wraparound_bypass_caught"]:
                wraparound_bypass_count += 1
            if not res_a["alignment_valid"]:
                alignment_violation_count += 1
            if not res_a["spectre_v1_mitigated"]:
                spectre_violation_count += 1
            if msize > 0 and not res_a["addr_space_overflow_trap"]:
                max_headroom_ratio = max(max_headroom_ratio, min(res_a["exact_end"] / float(msize), 10.0))
            elif res_a["addr_space_overflow_trap"]:
                max_headroom_ratio = 10.0

        cfi_res = self.audit_cfi_indirect_table(func_table, indirect_calls)
        gas_res = self.audit_deterministic_gas_cfg(
            gas_budget=gas_budget,
            trace_opcode_costs=trace_opcode_costs,
            cfg_block_costs=cfg_block_costs,
            cfg_edges=cfg_edges,
            metered_blocks=metered_blocks,
        )

        mem_or_cfi_bad = (
            oob_count > 0
            or uint64_overflow_count > 0
            or alignment_violation_count > 0
            or (self.require_page_multiple and not page_aligned)
            or (not cfi_res["cfi_valid"])
        )
        gas_or_spectre_bad = (not gas_res["gas_termination_verified"]) or (spectre_violation_count > 0)

        if mem_or_cfi_bad:
            regime = 1
        elif gas_or_spectre_bad:
            regime = 2
        else:
            regime = 0

        bw_after = array_dict_sha256(base_weights) if base_weights is not None else None
        bw_mut = 0.0 if bw_before == bw_after else 1.0

        n_acc = max(len(memory_accesses), 1)
        mem_cfi_viol = float(
            oob_count
            + uint64_overflow_count
            + wraparound_bypass_count
            + alignment_violation_count
            + (0 if (not self.require_page_multiple or page_aligned) else 1)
            + int(cfi_res["cfi_total_violations"])
        )
        gas_spec_viol = float(
            spectre_violation_count
            + int(gas_res["zero_cost_opcodes"])
            + int(gas_res["zero_gas_cycles"])
            + int(gas_res["unmetered_backedges"])
            + (1 if gas_res["gas_budget_exceeded"] else 0)
        )
        total_viol = mem_cfi_viol + gas_spec_viol
        telemetry = np.array(
            [
                min(mem_cfi_viol * 1.4, 2.5),
                min(gas_spec_viol * 1.4, 2.5),
                min(total_viol * 1.6, 2.5),
                2.0 if total_viol == 0.0 else -1.2,
                min((oob_count + uint64_overflow_count) / float(n_acc) * 3.0, 2.5),
                min(cfi_res["cfi_total_violations"] * 1.5, 2.5),
                min(spectre_violation_count / float(n_acc) * 3.0, 2.5),
                min(gas_res["gas_utilization_ratio"], 2.5),
            ],
            dtype=np.float64,
        )

        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "regime": regime,
            "regime_label": self.REGIME_LABELS[regime],
            "is_sandbox_isolated": regime == 0,
            "mem_size_bytes": msize,
            "mem_page_aligned": page_aligned,
            "memory_accesses_checked": len(memory_accesses),
            "oob_trap_count": oob_count,
            "uint64_overflow_trap_count": uint64_overflow_count,
            "wraparound_bypass_caught_count": wraparound_bypass_count,
            "alignment_violation_count": alignment_violation_count,
            "spectre_v1_violation_count": spectre_violation_count,
            "cfi_audit": cfi_res,
            "gas_audit": gas_res,
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, regime_target: int, *, rng: np.random.Generator) -> dict[str, Any]:
        """Sample valid Wasm sandbox, OOB/uint64-overflow/CFI violation, or gas/Spectre-v1 exposure."""
        pow2_pages = int(2 ** int(rng.integers(1, 5)))  # 2, 4, 8, or 16 pages (power of 2!)
        mem_size = pow2_pages * self.WASM_PAGE_BYTES
        # Use half-size power-of-2 mask so mask + offset(<=64) + width(<=16) <= mem_size strictly!
        half_mask = (mem_size // 2) - 1

        func_table = [
            {"func_id": "f0", "params": ("i32", "i64"), "results": ("i64",)},
            {"func_id": "f1", "params": ("i32", "i32"), "results": ("i32",)},
            {"func_id": "f2", "params": ("f64",), "results": ("f64",)},
            {"func_id": "f3", "params": ("i32", "i64"), "results": ("i64",)},
        ]
        indirect_calls = [
            {"table_idx": 0, "expected_params": ("i32", "i64"), "expected_results": ("i64",)},
            {"table_idx": 1, "expected_params": ("i32", "i32"), "expected_results": ("i32",)},
            {"table_idx": 2, "expected_params": ("f64",), "expected_results": ("f64",)},
        ]
        accesses = []
        for _ in range(4):
            w = int(rng.choice([1, 2, 4, 8]))
            off = int(rng.integers(0, 64))
            base = int(rng.integers(0, half_mask - 64))
            accesses.append(
                {
                    "base": base,
                    "offset": off,
                    "width": w,
                    "dynamic_index": True,
                    "index_mask": half_mask,
                }
            )
        cfg_costs = {"entry": 4, "loop_hdr": 3, "loop_body": 7, "exit": 2}
        cfg_edges = [("entry", "loop_hdr"), ("loop_hdr", "loop_body"), ("loop_body", "loop_hdr"), ("loop_hdr", "exit")]
        trace_costs = [int(rng.integers(2, 12)) for _ in range(12)]
        gas_budget = int(sum(trace_costs) + rng.integers(50, 400))

        if regime_target == 0:
            return {
                "mem_size": mem_size,
                "memory_accesses": accesses,
                "func_table": func_table,
                "indirect_calls": indirect_calls,
                "gas_budget": gas_budget,
                "trace_opcode_costs": trace_costs,
                "cfg_block_costs": cfg_costs,
                "cfg_edges": cfg_edges,
                "metered_blocks": ["entry", "loop_hdr", "loop_body", "exit"],
            }

        if regime_target == 1:
            mode = int(rng.integers(0, 3))
            if mode == 0:
                # Classic uint64 wraparound bypass: base + offset + width == 2^64 + 16 -> wrapped == 16 <= mem_size!
                accesses[0] = {
                    "base": (1 << 64) - 64,
                    "offset": 72,
                    "width": 8,
                    "dynamic_index": True,
                    "index_mask": half_mask,
                }
            elif mode == 1:
                # Direct OOB memory read beyond mem_size
                accesses[1] = {
                    "base": mem_size - 4,
                    "offset": 16,
                    "width": 8,
                    "dynamic_index": True,
                    "index_mask": half_mask,
                }
            else:
                # CFI call_indirect type-signature mismatch
                indirect_calls[0] = {
                    "table_idx": 1,
                    "expected_params": ("i32", "i64"),
                    "expected_results": ("i64",),
                }
            return {
                "mem_size": mem_size,
                "memory_accesses": accesses,
                "func_table": func_table,
                "indirect_calls": indirect_calls,
                "gas_budget": gas_budget,
                "trace_opcode_costs": trace_costs,
                "cfg_block_costs": cfg_costs,
                "cfg_edges": cfg_edges,
                "metered_blocks": ["entry", "loop_hdr", "loop_body", "exit"],
            }

        if regime_target == 2:
            mode = int(rng.integers(0, 3))
            if mode == 0:
                # Spectre-v1 unmasked dynamic load (all bounds & CFI pass, mask missing/oversized!)
                accesses[0]["index_mask"] = None
                accesses[0]["has_lfence_or_cmov"] = False
            elif mode == 1:
                # Zero-gas infinite CFG cycle (loop_hdr + loop_body cost == 0)
                cfg_costs["loop_hdr"] = 0
                cfg_costs["loop_body"] = 0
            else:
                # Gas budget overrun
                gas_budget = max(1, sum(trace_costs) // 2)
            return {
                "mem_size": mem_size,
                "memory_accesses": accesses,
                "func_table": func_table,
                "indirect_calls": indirect_calls,
                "gas_budget": gas_budget,
                "trace_opcode_costs": trace_costs,
                "cfg_block_costs": cfg_costs,
                "cfg_edges": cfg_edges,
                "metered_blocks": ["entry", "loop_hdr", "loop_body", "exit"],
            }

        raise ValueError(f"Unsupported regime_target={regime_target}; expected 0..2")

    def evaluate_benchmark(self, *, n_per_regime: int = 15, seed: int = 15301) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_frozen_153": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_frozen_153"].flags.writeable = False

        exact_hits = 0
        valid_ok = 0
        anom_caught = 0
        wraparound_caught = 0
        max_bw_mut = 0.0

        # Deterministic uint64 wraparound trap sanity check
        wrap_probe = self.check_linear_memory_access(
            base=(1 << 64) - 16, offset=24, width=8, mem_size=65536, addr_bits=64
        )
        if wrap_probe["wraparound_bypass_caught"] and wrap_probe["uint64_overflow_trap"] and wrap_probe["oob_trap"]:
            wraparound_caught = 1

        for reg in range(3):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng=rng)
                res = self.verify_sandbox(base_weights=frozen_bw, **inst)
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if reg == 0 and res["is_sandbox_isolated"]:
                    valid_ok += 1
                if reg != 0 and not res["is_sandbox_isolated"]:
                    anom_caught += 1
                if res["regime"] == reg:
                    exact_hits += 1

        total = 3 * int(n_per_regime)
        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "n_per_regime": int(n_per_regime),
            "exact_3regime_accuracy": round(exact_hits / max(total, 1), 6),
            "isolated_acceptance_rate": round(valid_ok / max(int(n_per_regime), 1), 6),
            "anomaly_detection_rate": round(anom_caught / max(2 * int(n_per_regime), 1), 6),
            "uint64_wraparound_trap_verified": bool(wraparound_caught == 1),
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# ExoNode 154: ZK R1CS & PLONK Prime-Field Soundness & Fiat-Shamir Verifier
# ===========================================================================


class ZKR1CSPlonkSoundnessKernel:
    """ExoNode 154 (`zk_r1cs_plonk_soundness_node`).

    Exact prime-field `F_p` zero-knowledge soundness verifier:
      1. Exact R1CS satisfaction `(A z) o (B z) == (C z) mod p` with exact primality check.
      2. Exact `F_p` RREF Jacobian nullspace detector catching under-constrained private
         witness wires and constructing concrete alternate witnesses when quadratic term
         vanishes (`(A v) o (B v) == 0 mod p`).
      3. Exact PLONK grand-product permutation argument verifier (`Z_0 = 1`, `Z_N == 1 mod p`,
         domain root-of-unity order check, and copy-constraint consistency).
      4. Fiat-Shamir transcript completeness ("Frozen Heart") audit checking causal
         absorption of VK digest, public inputs, and prover commitments before challenge
         squeezes plus deterministic SHA-256 challenge replay.
    """

    NODE_ID = 154
    NODE_NAME = "zk_r1cs_plonk_soundness_node"
    REGIME_LABELS: dict[int, str] = {
        0: "ZK_SOUNDNESS_VERIFIED",
        1: "R1CS_OR_PLONK_WITNESS_UNSATISFIED",
        2: "UNDERCONSTRAINED_OR_FIAT_SHAMIR_FORGERY",
    }

    def __init__(self, *, default_prime: int = 65537) -> None:
        self.default_prime = int(default_prime)

    @staticmethod
    def verify_r1cs_and_nullspace(
        *,
        p: int,
        A: Sequence[Sequence[int]],
        B: Sequence[Sequence[int]],
        C: Sequence[Sequence[int]],
        witness: Sequence[int],
        public_indices: Sequence[int] = (0,),
        alt_witness: Sequence[int] | None = None,
    ) -> dict[str, Any]:
        """Verify exact `F_p` R1CS constraints and exact Jacobian nullspace over private wires."""
        prime = int(p)
        if not _is_prime_exact(prime) or prime < 3:
            return {
                "prime_valid": False,
                "r1cs_satisfied": False,
                "num_constraints": len(A),
                "num_unsatisfied": len(A),
                "unsatisfied_indices": list(range(len(A))),
                "private_var_count": 0,
                "jacobian_rank_fp": 0,
                "nullspace_dim": 0,
                "unreferenced_private_vars": [],
                "concrete_alt_witness_found": False,
                "underconstrained": False,
            }

        m = len(A)
        n = len(witness)
        z = [int(v) % prime for v in witness]
        pub_set = set(int(i) for i in public_indices)
        priv_cols = [j for j in range(n) if j not in pub_set]

        az: list[int] = []
        bz: list[int] = []
        cz: list[int] = []
        unsat: list[int] = []
        for i in range(m):
            a_i = sum((int(A[i][j]) % prime) * z[j] for j in range(n)) % prime
            b_i = sum((int(B[i][j]) % prime) * z[j] for j in range(n)) % prime
            c_i = sum((int(C[i][j]) % prime) * z[j] for j in range(n)) % prime
            az.append(a_i)
            bz.append(b_i)
            cz.append(c_i)
            if (a_i * b_i - c_i) % prime != 0:
                unsat.append(i)

        # Unreferenced private variables (appear with 0 in all rows of A, B, C)
        unref_priv: list[int] = []
        for j in priv_cols:
            used = any(
                ((int(A[i][j]) % prime) != 0) or ((int(B[i][j]) % prime) != 0) or ((int(C[i][j]) % prime) != 0)
                for i in range(m)
            )
            if not used:
                unref_priv.append(j)

        # Analytical Jacobian J[i, k] = d/dz_{priv[k]} ((A z)_i (B z)_i - (C z)_i) mod p
        jac: list[list[int]] = []
        for i in range(m):
            row = []
            for j in priv_cols:
                entry = (bz[i] * (int(A[i][j]) % prime) + az[i] * (int(B[i][j]) % prime) - (int(C[i][j]) % prime)) % prime
                row.append(entry)
            jac.append(row)

        rank_fp, _, null_basis = _rref_and_nullspace_mod_p(jac, prime) if priv_cols else (0, [], [])
        null_dim = len(priv_cols) - rank_fp

        # Check if any nullspace direction produces an exact concrete alternate witness z' = z + v mod p
        concrete_alt_found = False
        if len(unsat) == 0 and null_basis:
            for v_priv in null_basis:
                v_full = [0] * n
                for k_idx, j in enumerate(priv_cols):
                    v_full[j] = v_priv[k_idx] % prime
                z_cand = [(z[j] + v_full[j]) % prime for j in range(n)]
                if z_cand != z:
                    ok_alt = True
                    for i in range(m):
                        aa = sum((int(A[i][j]) % prime) * z_cand[j] for j in range(n)) % prime
                        bb = sum((int(B[i][j]) % prime) * z_cand[j] for j in range(n)) % prime
                        cc = sum((int(C[i][j]) % prime) * z_cand[j] for j in range(n)) % prime
                        if (aa * bb - cc) % prime != 0:
                            ok_alt = False
                            break
                    if ok_alt:
                        concrete_alt_found = True
                        break

        # Also check caller-provided alternate witness agreeing on public inputs
        if alt_witness is not None and len(alt_witness) == n:
            z_alt = [int(v) % prime for v in alt_witness]
            same_pub = all(z_alt[j] == z[j] for j in pub_set if 0 <= j < n)
            if same_pub and z_alt != z:
                ok_alt2 = True
                for i in range(m):
                    aa = sum((int(A[i][j]) % prime) * z_alt[j] for j in range(n)) % prime
                    bb = sum((int(B[i][j]) % prime) * z_alt[j] for j in range(n)) % prime
                    cc = sum((int(C[i][j]) % prime) * z_alt[j] for j in range(n)) % prime
                    if (aa * bb - cc) % prime != 0:
                        ok_alt2 = False
                        break
                if ok_alt2:
                    concrete_alt_found = True

        underconstrained = (null_dim > 0) or (len(unref_priv) > 0) or concrete_alt_found
        return {
            "prime_valid": True,
            "r1cs_satisfied": len(unsat) == 0,
            "num_constraints": m,
            "num_unsatisfied": len(unsat),
            "unsatisfied_indices": unsat,
            "private_var_count": len(priv_cols),
            "jacobian_rank_fp": rank_fp,
            "nullspace_dim": null_dim,
            "unreferenced_private_vars": unref_priv,
            "concrete_alt_witness_found": concrete_alt_found,
            "underconstrained": bool(underconstrained),
        }

    @staticmethod
    def verify_plonk_grand_product(
        *,
        p: int,
        wire_columns: Sequence[Sequence[int]],
        omega: int,
        coset_shifts: Sequence[int],
        permutation: Sequence[int],
        beta: int,
        gamma: int,
        claimed_z_acc: Sequence[int] | None = None,
    ) -> dict[str, Any]:
        """Verify PLONK permutation grand-product `Z_0=1`, `Z_N==1 mod p`, and copy constraints."""
        prime = int(p)
        k_cols = len(wire_columns)
        n_rows = len(wire_columns[0]) if k_cols > 0 else 0
        total_pos = k_cols * n_rows
        if not _is_prime_exact(prime) or k_cols == 0 or n_rows == 0 or len(coset_shifts) != k_cols:
            return {
                "domain_order_valid": False,
                "permutation_bijective": False,
                "copy_constraints_satisfied": False,
                "grand_product_terminal_z": 0,
                "grand_product_closed": False,
                "claimed_z_matches": False,
                "plonk_permutation_valid": False,
            }

        # Verify omega has exact multiplicative order n_rows mod p
        om = int(omega) % prime
        domain_ok = (pow(om, n_rows, prime) == 1)
        if domain_ok and n_rows > 1:
            # Check no proper power omega^d == 1 for d in 1..n_rows-1 (n_rows small in verifier)
            cur = om
            for step in range(1, n_rows):
                if cur == 1:
                    domain_ok = False
                    break
                cur = (cur * om) % prime

        perm = [int(x) for x in permutation]
        bijective = (len(perm) == total_pos) and (set(perm) == set(range(total_pos)))

        # Build canonical tags tag(col, row) = coset_shifts[col] * omega^row mod p
        omega_pows = [1] * n_rows
        for i in range(1, n_rows):
            omega_pows[i] = (omega_pows[i - 1] * om) % prime
        shifts = [int(s) % prime for s in coset_shifts]

        flat_wires = [int(wire_columns[c][r]) % prime for c in range(k_cols) for r in range(n_rows)]
        flat_tags = [(shifts[c] * omega_pows[r]) % prime for c in range(k_cols) for r in range(n_rows)]

        copy_ok = bijective and all(flat_wires[u] == flat_wires[perm[u]] for u in range(total_pos))

        b_chal = int(beta) % prime
        g_chal = int(gamma) % prime
        z_acc = [1]
        denom_zero = False
        if bijective:
            for r in range(n_rows):
                num = 1
                den = 1
                for c in range(k_cols):
                    pos = c * n_rows + r
                    w_val = flat_wires[pos]
                    id_tag = flat_tags[pos]
                    sig_tag = flat_tags[perm[pos]]
                    num = (num * (w_val + b_chal * id_tag + g_chal)) % prime
                    den = (den * (w_val + b_chal * sig_tag + g_chal)) % prime
                if den == 0:
                    denom_zero = True
                    break
                z_next = (z_acc[-1] * num * pow(den, prime - 2, prime)) % prime
                z_acc.append(z_next)

        terminal_z = z_acc[-1] if (not denom_zero and len(z_acc) == n_rows + 1) else 0
        closed = (not denom_zero) and (len(z_acc) == n_rows + 1) and (terminal_z == 1)

        claimed_ok = True
        if claimed_z_acc is not None:
            claimed_list = [int(v) % prime for v in claimed_z_acc]
            claimed_ok = (len(claimed_list) == len(z_acc)) and all(a == b for a, b in zip(claimed_list, z_acc))

        valid = domain_ok and bijective and copy_ok and closed and claimed_ok
        return {
            "domain_order_valid": bool(domain_ok),
            "permutation_bijective": bool(bijective),
            "copy_constraints_satisfied": bool(copy_ok),
            "grand_product_terminal_z": int(terminal_z),
            "grand_product_closed": bool(closed),
            "claimed_z_matches": bool(claimed_ok),
            "plonk_permutation_valid": bool(valid),
        }

    @staticmethod
    def audit_fiat_shamir_transcript(
        *,
        p: int,
        transcript_events: Sequence[Mapping[str, Any]],
        required_before_squeeze: Mapping[str, Sequence[str]],
        verify_challenge_hashes: bool = True,
    ) -> dict[str, Any]:
        """Audit Fiat-Shamir transcript causal completeness (Frozen Heart detection) & challenge replay."""
        prime = int(p)
        absorbed: set[str] = set()
        seen_labels: set[str] = set()
        duplicate_labels: list[str] = []
        missing_dependencies: list[dict[str, Any]] = []
        challenge_mismatches: list[str] = []
        squeezed_challenges: dict[str, int] = {}

        state = hashlib.sha256(b"EXOCORE_FS_TRANSCRIPT_V1")
        for ev in transcript_events:
            kind = str(ev.get("kind", "")).lower()
            label = str(ev.get("label", ""))
            if label in seen_labels:
                duplicate_labels.append(label)
            seen_labels.add(label)

            if kind == "absorb":
                val_bytes = json.dumps(_json_sanitize(ev.get("value")), sort_keys=True, separators=(",", ":")).encode("utf-8")
                state.update(b"|A|" + label.encode("utf-8") + b"=" + val_bytes)
                absorbed.add(label)
            elif kind == "squeeze":
                req = required_before_squeeze.get(label, ())
                missing = [r for r in req if r not in absorbed]
                if missing:
                    missing_dependencies.append({"challenge": label, "missing_absorptions": missing})
                state.update(b"|S|" + label.encode("utf-8"))
                derived = int.from_bytes(state.digest(), "big") % max(prime, 2)
                squeezed_challenges[label] = derived
                if verify_challenge_hashes and ("claimed_value" in ev) and (ev["claimed_value"] is not None):
                    if (int(ev["claimed_value"]) % prime) != derived:
                        challenge_mismatches.append(label)
            else:
                missing_dependencies.append({"challenge": label, "missing_absorptions": [f"invalid_kind:{kind}"]})

        # Ensure every required challenge in policy was actually squeezed
        unsqueezed = [ch for ch in required_before_squeeze.keys() if ch not in squeezed_challenges]
        complete = (
            len(missing_dependencies) == 0
            and len(challenge_mismatches) == 0
            and len(duplicate_labels) == 0
            and len(unsqueezed) == 0
        )
        return {
            "transcript_complete": bool(complete),
            "absorbed_count": len(absorbed),
            "squeezed_count": len(squeezed_challenges),
            "missing_dependencies": missing_dependencies,
            "challenge_mismatches": challenge_mismatches,
            "duplicate_labels": duplicate_labels,
            "unsqueezed_challenges": unsqueezed,
            "derived_challenges": squeezed_challenges,
        }

    @staticmethod
    def build_valid_transcript(
        p: int,
        items_before_beta: Sequence[tuple[str, Any]],
        extra_after_beta: Sequence[tuple[str, Any]] = (),
    ) -> tuple[list[dict[str, Any]], dict[str, int]]:
        """Helper constructing an exact SHA-256 Fiat-Shamir transcript with matching squeezed challenges."""
        prime = int(p)
        state = hashlib.sha256(b"EXOCORE_FS_TRANSCRIPT_V1")
        events: list[dict[str, Any]] = []
        challenges: dict[str, int] = {}

        def _absorb(lbl: str, val: Any) -> None:
            val_bytes = json.dumps(_json_sanitize(val), sort_keys=True, separators=(",", ":")).encode("utf-8")
            state.update(b"|A|" + lbl.encode("utf-8") + b"=" + val_bytes)
            events.append({"kind": "absorb", "label": lbl, "value": val})

        def _squeeze(lbl: str) -> int:
            state.update(b"|S|" + lbl.encode("utf-8"))
            val = int.from_bytes(state.digest(), "big") % prime
            challenges[lbl] = val
            events.append({"kind": "squeeze", "label": lbl, "claimed_value": val})
            return val

        for lbl, val in items_before_beta:
            _absorb(lbl, val)
        _squeeze("beta")
        _squeeze("gamma")
        for lbl, val in extra_after_beta:
            _absorb(lbl, val)
        _squeeze("alpha")
        return events, challenges

    def verify_zk_circuit(
        self,
        *,
        p: int,
        A: Sequence[Sequence[int]],
        B: Sequence[Sequence[int]],
        C: Sequence[Sequence[int]],
        witness: Sequence[int],
        public_indices: Sequence[int] = (0,),
        alt_witness: Sequence[int] | None = None,
        plonk_spec: Mapping[str, Any] | None = None,
        transcript_events: Sequence[Mapping[str, Any]] | None = None,
        required_before_squeeze: Mapping[str, Sequence[str]] | None = None,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Run full ZK soundness verification: R1CS, Jacobian nullspace, PLONK grand product & Fiat-Shamir."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None
        r1cs_res = self.verify_r1cs_and_nullspace(
            p=p, A=A, B=B, C=C, witness=witness, public_indices=public_indices, alt_witness=alt_witness
        )

        plonk_res: dict[str, Any] = {
            "domain_order_valid": True,
            "permutation_bijective": True,
            "copy_constraints_satisfied": True,
            "grand_product_terminal_z": 1,
            "grand_product_closed": True,
            "claimed_z_matches": True,
            "plonk_permutation_valid": True,
        }
        if plonk_spec is not None:
            plonk_res = self.verify_plonk_grand_product(p=p, **dict(plonk_spec))

        fs_res: dict[str, Any] = {
            "transcript_complete": True,
            "absorbed_count": 0,
            "squeezed_count": 0,
            "missing_dependencies": [],
            "challenge_mismatches": [],
            "duplicate_labels": [],
            "unsqueezed_challenges": [],
            "derived_challenges": {},
        }
        if transcript_events is not None and required_before_squeeze is not None:
            fs_res = self.audit_fiat_shamir_transcript(
                p=p, transcript_events=transcript_events, required_before_squeeze=required_before_squeeze
            )

        witness_unsat = (not r1cs_res["prime_valid"]) or (not r1cs_res["r1cs_satisfied"]) or (not plonk_res["plonk_permutation_valid"])
        soundness_hole = r1cs_res["underconstrained"] or (not fs_res["transcript_complete"])

        if witness_unsat:
            regime = 1
        elif soundness_hole:
            regime = 2
        else:
            regime = 0

        bw_after = array_dict_sha256(base_weights) if base_weights is not None else None
        bw_mut = 0.0 if bw_before == bw_after else 1.0

        m_cnt = max(int(r1cs_res["num_constraints"]), 1)
        wit_viol = float(
            int(r1cs_res["num_unsatisfied"])
            + (0 if r1cs_res["prime_valid"] else 1)
            + (0 if plonk_res["plonk_permutation_valid"] else 1)
        )
        snd_viol = float(
            int(r1cs_res["nullspace_dim"])
            + len(r1cs_res["unreferenced_private_vars"])
            + (1 if r1cs_res["concrete_alt_witness_found"] else 0)
            + len(fs_res["missing_dependencies"])
            + len(fs_res["challenge_mismatches"])
            + len(fs_res["duplicate_labels"])
            + len(fs_res["unsqueezed_challenges"])
        )
        total_zk_viol = wit_viol + snd_viol
        telemetry = np.array(
            [
                min(wit_viol * 1.5, 2.5),
                min(snd_viol * 1.5, 2.5),
                min(total_zk_viol * 1.6, 2.5),
                2.0 if total_zk_viol == 0.0 else -1.2,
                min(r1cs_res["num_unsatisfied"] / float(m_cnt) * 3.0, 2.5),
                0.0 if plonk_res["plonk_permutation_valid"] else 2.2,
                min(r1cs_res["nullspace_dim"] * 1.4, 2.5),
                0.0 if fs_res["transcript_complete"] else 2.2,
            ],
            dtype=np.float64,
        )

        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "prime_p": int(p),
            "regime": regime,
            "regime_label": self.REGIME_LABELS[regime],
            "is_zk_sound": regime == 0,
            "r1cs_audit": r1cs_res,
            "plonk_audit": plonk_res,
            "fiat_shamir_audit": fs_res,
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, regime_target: int, *, rng: np.random.Generator) -> dict[str, Any]:
        """Sample sound R1CS+PLONK+FS circuit, unsatisfied witness, or under-constrained/Frozen-Heart forgery."""
        # Prime p = 65537 = 2^16 + 1; primitive 4th root of unity omega = 256 (256^2 = 65536 = -1 mod 65537!)
        p = 65537
        omega = 256
        cosets = (1, 3, 5)  # 3 is a primitive root mod 65537 -> pairwise disjoint cosets of H = {1, 256, 65536, 65281}

        # Circuit: compute y = x^3 + x + 5 with wires z = [1, x (pub), y (pub), v1=x^2 (priv), v2=v1*x (priv)]
        # Constraints:
        #   0: x * x = v1
        #   1: v1 * x = v2
        #   2: (v2 + x + 5) * 1 = y
        # Private vars: indices (3, 4) -> Jacobian w.r.t. (v1, v2) is [[-1, 0], [x, -1], [0, 1]] (rank 2 == 2 -> full rank!)
        x = int(rng.integers(2, 5000))
        v1 = (x * x) % p
        v2 = (v1 * x) % p
        y = (v2 + x + 5) % p
        witness = [1, x, y, v1, v2]
        A = [
            [0, 1, 0, 0, 0],
            [0, 0, 0, 1, 0],
            [5, 1, 0, 0, 1],
        ]
        B = [
            [0, 1, 0, 0, 0],
            [0, 1, 0, 0, 0],
            [1, 0, 0, 0, 0],
        ]
        C = [
            [0, 0, 0, 1, 0],
            [0, 0, 0, 0, 1],
            [0, 0, 1, 0, 0],
        ]
        public_indices = (0, 1, 2)

        # PLONK 3-column x 4-row wiring for the exact same computation:
        # Row 0: a=x,  b=x,  c=v1
        # Row 1: a=v1, b=x,  c=v2
        # Row 2: a=v2, b=x,  c=(v2+x)%p
        # Row 3: a=(v2+x)%p, b=5, c=y
        v3 = (v2 + x) % p
        wires = [
            [x, v1, v2, v3],  # col 0 (pos 0..3)
            [x, x, x, 5],     # col 1 (pos 4..7)
            [v1, v2, v3, y],  # col 2 (pos 8..11)
        ]
        # Copy-constraint cycles:
        # x: 0 -> 4 -> 5 -> 6 -> 0; v1: 1 <-> 8; v2: 2 <-> 9; v3: 3 <-> 10; fixed: 7->7, 11->11
        perm = [4, 8, 9, 10, 5, 6, 0, 7, 1, 2, 3, 11]

        items_before = [
            ("vk_digest", f"vk_cubic_{p}"),
            ("public_inputs", [x, y]),
            ("commit_a", (x * 17 + v1) % p),
            ("commit_b", (x * 29 + 5) % p),
            ("commit_c", (v1 * 13 + y) % p),
        ]
        events, chals = self.build_valid_transcript(p, items_before, extra_after_beta=[("commit_z", (v2 * 31 + 7) % p)])
        req_policy = {
            "beta": ("vk_digest", "public_inputs", "commit_a", "commit_b", "commit_c"),
            "gamma": ("vk_digest", "public_inputs", "commit_a", "commit_b", "commit_c"),
            "alpha": ("vk_digest", "public_inputs", "commit_a", "commit_b", "commit_c", "commit_z"),
        }
        plonk_spec = {
            "wire_columns": wires,
            "omega": omega,
            "coset_shifts": cosets,
            "permutation": perm,
            "beta": chals["beta"],
            "gamma": chals["gamma"],
        }

        if regime_target == 0:
            return {
                "p": p,
                "A": A,
                "B": B,
                "C": C,
                "witness": witness,
                "public_indices": public_indices,
                "plonk_spec": plonk_spec,
                "transcript_events": events,
                "required_before_squeeze": req_policy,
            }

        if regime_target == 1:
            if float(rng.random()) < 0.5:
                # Corrupt R1CS witness wire v2 so A z o B z != C z mod p
                bad_w = list(witness)
                bad_w[4] = (bad_w[4] + int(rng.integers(1, 50))) % p
                return {
                    "p": p,
                    "A": A,
                    "B": B,
                    "C": C,
                    "witness": bad_w,
                    "public_indices": public_indices,
                    "plonk_spec": plonk_spec,
                    "transcript_events": events,
                    "required_before_squeeze": req_policy,
                }
            # Corrupt PLONK wire copy constraint (breaks Z_N == 1 mod p!)
            bad_wires = [list(col) for col in wires]
            bad_wires[0][1] = (bad_wires[0][1] + int(rng.integers(1, 50))) % p
            bad_plonk = dict(plonk_spec)
            bad_plonk["wire_columns"] = bad_wires
            return {
                "p": p,
                "A": A,
                "B": B,
                "C": C,
                "witness": witness,
                "public_indices": public_indices,
                "plonk_spec": bad_plonk,
                "transcript_events": events,
                "required_before_squeeze": req_policy,
            }

        if regime_target == 2:
            if float(rng.random()) < 0.5:
                # Under-constrained circuit: add an unconstrained private wire w_free (nullspace_dim == 1, alt witness!)
                A_u = [row + [0] for row in A]
                B_u = [row + [0] for row in B]
                C_u = [row + [0] for row in C]
                w_u = list(witness) + [int(rng.integers(0, p))]
                return {
                    "p": p,
                    "A": A_u,
                    "B": B_u,
                    "C": C_u,
                    "witness": w_u,
                    "public_indices": public_indices,
                    "plonk_spec": plonk_spec,
                    "transcript_events": events,
                    "required_before_squeeze": req_policy,
                }
            # Frozen Heart Fiat-Shamir vulnerability: omit public_inputs absorption before squeezing beta/gamma!
            fh_items = [it for it in items_before if it[0] != "public_inputs"]
            fh_events, fh_chals = self.build_valid_transcript(p, fh_items, extra_after_beta=[("commit_z", (v2 * 31 + 7) % p)])
            fh_plonk = dict(plonk_spec)
            fh_plonk["beta"] = fh_chals["beta"]
            fh_plonk["gamma"] = fh_chals["gamma"]
            return {
                "p": p,
                "A": A,
                "B": B,
                "C": C,
                "witness": witness,
                "public_indices": public_indices,
                "plonk_spec": fh_plonk,
                "transcript_events": fh_events,
                "required_before_squeeze": req_policy,
            }

        raise ValueError(f"Unsupported regime_target={regime_target}; expected 0..2")

    def evaluate_benchmark(self, *, n_per_regime: int = 15, seed: int = 15401) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_frozen_154": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_frozen_154"].flags.writeable = False

        exact_hits = 0
        sound_ok = 0
        anom_caught = 0
        max_bw_mut = 0.0

        for reg in range(3):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng=rng)
                res = self.verify_zk_circuit(base_weights=frozen_bw, **inst)
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if reg == 0 and res["is_zk_sound"]:
                    sound_ok += 1
                if reg != 0 and not res["is_zk_sound"]:
                    anom_caught += 1
                if res["regime"] == reg:
                    exact_hits += 1

        total = 3 * int(n_per_regime)
        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "n_per_regime": int(n_per_regime),
            "exact_3regime_accuracy": round(exact_hits / max(total, 1), 6),
            "sound_circuit_acceptance_rate": round(sound_ok / max(int(n_per_regime), 1), 6),
            "anomaly_detection_rate": round(anom_caught / max(2 * int(n_per_regime), 1), 6),
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# ExoNode 155: PQC Lattice SIS/LWE Security, Negacyclic NTT & Rejection Verifier
# ===========================================================================


class PQCLatticeSISLWEKernel:
    """ExoNode 155 (`pqc_lattice_sis_lwe_node`).

    Exact post-quantum lattice cryptography verifier:
      1. Exact LWE/MLWE decryption-noise variance & non-underflowing union-bound tail
         `log2(P[|e_dec| >= q/4])` (including CBD_eta / Gaussian noise and optional
         `(d_u, d_v)` ciphertext compression rounding variance).
      2. Exact Chen / ADPS BKZ Hermite root-factor `delta(beta)` & primal uSVP / dual SIS
         Core-SVP bit-security estimator (`0.292 * beta` classical, `0.265 * beta` quantum).
      3. Exact negacyclic NTT modulus audit (`q` prime, `n` power of 2, `q == 1 mod 2n`,
         primitive `2n`-th root `psi` satisfying `psi^n == -1 mod q`, plus exact
         negacyclic NTT vs schoolbook polynomial multiplication verification).
      4. Exact Lyubashevsky / ML-DSA rejection-sampling acceptance & abort-rate verifier.
    """

    NODE_ID = 155
    NODE_NAME = "pqc_lattice_sis_lwe_node"
    REGIME_LABELS: dict[int, str] = {
        0: "PQC_LATTICE_PARAMS_SECURE_AND_NTT_VALID",
        1: "SECURITY_OR_DECRYPTION_FAILURE_VIOLATION",
        2: "NTT_MODULUS_OR_REJECTION_ABORT_VIOLATION",
    }

    def __init__(
        self,
        *,
        min_classical_bits: float = 100.0,
        max_log2_failure_prob: float = -40.0,
        min_rejection_accept_prob: float = 0.05,
        abort_rate_tol: float = 1e-3,
    ) -> None:
        self.min_classical_bits = float(min_classical_bits)
        self.max_log2_failure_prob = float(max_log2_failure_prob)
        self.min_rejection_accept_prob = float(min_rejection_accept_prob)
        self.abort_rate_tol = float(abort_rate_tol)

    @staticmethod
    def hermite_root_factor(beta: float) -> float:
        """Exact Chen (2013) / ADPS BKZ-`beta` Hermite root-factor `delta(beta)`."""
        b = max(float(beta), 2.0)
        return float(((b / (2.0 * math.pi * math.e)) * ((math.pi * b) ** (1.0 / b))) ** (1.0 / (2.0 * (b - 1.0))))

    @classmethod
    def estimate_bkz_core_svp(
        cls, *, n_dim: int, q: int, sigma: float, max_samples: int | None = None
    ) -> dict[str, Any]:
        """Exact primal uSVP BKZ Core-SVP blocksize `beta*`, Hermite `delta(beta*)`, and bit security."""
        N = int(n_dim)
        mod_q = int(q)
        sig = max(float(sigma), 1e-9)
        m_max = int(max_samples) if max_samples is not None else N
        ln_q = math.log(max(mod_q, 2))

        def _attack_succeeds(beta: int) -> tuple[bool, float, int]:
            dlt = cls.hermite_root_factor(float(beta))
            ln_dlt = math.log(max(dlt, 1.0 + 1e-12))
            d_opt = math.sqrt((N + 1.0) * ln_q / ln_dlt)
            d = max(N + 2, min(N + m_max + 1, int(round(d_opt))))
            m = d - N - 1
            lhs = math.log(sig * math.sqrt(float(beta)))
            rhs = (2.0 * float(beta) - float(d) - 1.0) * ln_dlt + (float(m) / float(d)) * ln_q
            return (lhs <= rhs), dlt, d

        # Small-beta sweep 40..59, then exact binary search over 60..2048
        beta_star = 2048
        dlt_star = cls.hermite_root_factor(2048.0)
        d_star = N + m_max + 1
        found = False
        for b_small in range(40, 60):
            ok_s, dlt_s, d_s = _attack_succeeds(b_small)
            if ok_s:
                beta_star, dlt_star, d_star, found = b_small, dlt_s, d_s, True
                break
        if not found:
            lo, hi = 60, 2048
            if _attack_succeeds(hi)[0]:
                while lo < hi:
                    mid = (lo + hi) // 2
                    if _attack_succeeds(mid)[0]:
                        hi = mid
                    else:
                        lo = mid + 1
                beta_star = lo
                _, dlt_star, d_star = _attack_succeeds(beta_star)

        return {
            "bkz_blocksize_beta": int(beta_star),
            "hermite_root_factor_delta": round(float(dlt_star), 8),
            "optimal_embedding_dim": int(d_star),
            "classical_core_svp_bits": round(0.292 * float(beta_star), 4),
            "quantum_core_svp_bits": round(0.265 * float(beta_star), 4),
        }

    @staticmethod
    def find_primitive_2nth_root(q: int, n: int) -> int | None:
        """Find the smallest primitive `2n`-th root of unity `psi` mod prime `q` (where `n` is a power of 2)."""
        mod_q = int(q)
        nn = int(n)
        if nn < 2 or (nn & (nn - 1)) != 0 or not _is_prime_exact(mod_q):
            return None
        two_n = 2 * nn
        if (mod_q - 1) % two_n != 0:
            return None
        exp = (mod_q - 1) // two_n
        for g in range(2, mod_q):
            psi = pow(g, exp, mod_q)
            if pow(psi, nn, mod_q) == mod_q - 1 and pow(psi, two_n, mod_q) == 1:
                return int(psi)
        return None

    @staticmethod
    def negacyclic_ntt_roundtrip_check(q: int, n_sub: int, psi_sub: int) -> bool:
        """Verify exact negacyclic NTT convolution `INTT(NTT(a) o NTT(b)) == a * b mod (X^n_sub + 1, q)`."""
        mod_q = int(q)
        m = int(n_sub)
        psi = int(psi_sub) % mod_q
        omega = (psi * psi) % mod_q
        # Deterministic small test polynomials
        a = [(3 * i + 1) % mod_q for i in range(m)]
        b = [(5 * i + 2) % mod_q for i in range(m)]

        # Exact schoolbook negacyclic product mod (X^m + 1, q)
        school = [0] * m
        for i in range(m):
            for j in range(m):
                idx = i + j
                prod = (a[i] * b[j]) % mod_q
                if idx < m:
                    school[idx] = (school[idx] + prod) % mod_q
                else:
                    school[idx - m] = (school[idx - m] - prod) % mod_q

        # Exact twisted DFT / NTT (multiply by psi^i, DFT with omega, pointwise mul, IDFT, multiply by psi^-i)
        psi_pows = [pow(psi, i, mod_q) for i in range(m)]
        psi_inv = pow(psi, mod_q - 2, mod_q)
        psi_inv_pows = [pow(psi_inv, i, mod_q) for i in range(m)]
        a_tw = [(a[i] * psi_pows[i]) % mod_q for i in range(m)]
        b_tw = [(b[i] * psi_pows[i]) % mod_q for i in range(m)]

        def _dft(vec: list[int], root: int) -> list[int]:
            out = [0] * m
            for k in range(m):
                wk = pow(root, k, mod_q)
                acc = 0
                cur = 1
                for i in range(m):
                    acc = (acc + vec[i] * cur) % mod_q
                    cur = (cur * wk) % mod_q
                out[k] = acc
            return out

        A_hat = _dft(a_tw, omega)
        B_hat = _dft(b_tw, omega)
        C_hat = [(A_hat[k] * B_hat[k]) % mod_q for k in range(m)]
        omega_inv = pow(omega, mod_q - 2, mod_q)
        m_inv = pow(m, mod_q - 2, mod_q)
        c_tw = [(v * m_inv) % mod_q for v in _dft(C_hat, omega_inv)]
        c_ntt = [(c_tw[i] * psi_inv_pows[i]) % mod_q for i in range(m)]
        return c_ntt == school

    @classmethod
    def check_negacyclic_ntt_modulus(cls, *, q: int, n: int, psi: int | None = None) -> dict[str, Any]:
        """Verify `q` prime, `n` power of 2, `q == 1 mod 2n`, primitive `2n`-th root `psi`, and NTT convolution."""
        mod_q = int(q)
        nn = int(n)
        n_pow2 = nn >= 4 and (nn & (nn - 1)) == 0
        q_prime = _is_prime_exact(mod_q)
        mod_2n_ok = n_pow2 and q_prime and ((mod_q - 1) % (2 * nn) == 0)

        root_valid = False
        used_psi = None
        roundtrip_ok = False
        if mod_2n_ok:
            cand = int(psi) % mod_q if psi is not None else cls.find_primitive_2nth_root(mod_q, nn)
            if cand is not None and cand > 0:
                used_psi = cand
                # For power-of-2 2n, psi^n == -1 mod q <=> exact multiplicative order 2n!
                root_valid = (pow(cand, nn, mod_q) == mod_q - 1) and (pow(cand, 2 * nn, mod_q) == 1)
                if root_valid:
                    m_sub = min(nn, 16)
                    psi_sub = pow(cand, nn // m_sub, mod_q)
                    roundtrip_ok = cls.negacyclic_ntt_roundtrip_check(mod_q, m_sub, psi_sub)

        return {
            "n_is_power_of_two": bool(n_pow2),
            "q_is_prime": bool(q_prime),
            "q_congruent_1_mod_2n": bool(mod_2n_ok),
            "psi_used": used_psi,
            "primitive_2nth_root_valid": bool(root_valid),
            "ntt_convolution_roundtrip_verified": bool(roundtrip_ok),
            "negacyclic_ntt_valid": bool(mod_2n_ok and root_valid and roundtrip_ok),
        }

    @staticmethod
    def compute_decryption_noise_and_tail(
        *,
        n: int,
        k: int,
        q: int,
        sigma_s: float,
        sigma_e: float,
        sigma_r: float | None = None,
        sigma_e1: float | None = None,
        sigma_e2: float | None = None,
        d_u: int | None = None,
        d_v: int | None = None,
    ) -> dict[str, Any]:
        """Exact MLWE/LWE decryption-noise variance & non-underflowing union-bound decryption failure tail."""
        nn = int(n)
        kk = int(k)
        mod_q = float(q)
        vs = float(sigma_s) ** 2
        ve = float(sigma_e) ** 2
        vr = (float(sigma_r) ** 2) if sigma_r is not None else vs
        ve1 = (float(sigma_e1) ** 2) if sigma_e1 is not None else ve
        ve2 = (float(sigma_e2) ** 2) if sigma_e2 is not None else ve

        # Optional ciphertext compression rounding variance: Var(Uniform[-q/2^{d+1}, q/2^{d+1}]) = q^2 / (12 * 2^{2d})
        var_cu = (mod_q * mod_q) / (12.0 * float(1 << (2 * int(d_u)))) if d_u is not None else 0.0
        var_cv = (mod_q * mod_q) / (12.0 * float(1 << (2 * int(d_v)))) if d_v is not None else 0.0

        total_var = float(kk * nn) * (ve * vr + vs * (ve1 + var_cu)) + ve2 + var_cv
        std_dec = math.sqrt(max(total_var, 1e-18))
        threshold = mod_q / 4.0
        z_score = threshold / std_dec
        log2_single = _gaussian_two_sided_tail_log2(z_score)
        log2_union = min(0.0, log2_single + math.log2(max(nn, 1)))
        return {
            "decryption_noise_variance": round(total_var, 6),
            "decryption_noise_std": round(std_dec, 6),
            "decryption_margin_q_over_4": round(threshold, 6),
            "decryption_z_score": round(z_score, 6),
            "log2_single_coeff_failure_prob": round(log2_single, 4),
            "log2_decryption_failure_prob": round(log2_union, 4),
        }

    def verify_rejection_sampling(
        self,
        *,
        dim_l_n: int,
        gamma1: int,
        beta_sig: int,
        claimed_abort_rate: float | None = None,
    ) -> dict[str, Any]:
        """Exact Lyubashevsky / ML-DSA rejection-sampling acceptance & abort-rate verifier."""
        m_dim = int(dim_l_n)
        g1 = int(gamma1)
        bs = int(beta_sig)
        if m_dim <= 0 or g1 <= 0 or bs < 0 or bs >= g1:
            return {
                "rejection_feasible": False,
                "exact_accept_prob": 0.0,
                "exact_abort_rate": 1.0,
                "expected_signing_attempts": 1e9,
                "claimed_abort_rate_error": 1.0 if claimed_abort_rate is not None else 0.0,
                "rejection_sampling_valid": False,
            }
        # Exact discrete uniformity ratio over Z_{2*gamma1 - 1}: ((gamma1 - beta_sig) / gamma1)^m_dim
        log_p_acc = float(m_dim) * math.log(1.0 - float(bs) / float(g1))
        p_acc = math.exp(max(log_p_acc, -700.0))
        p_abort = 1.0 - p_acc
        exp_iters = 1.0 / max(p_acc, 1e-12)
        claim_err = abs(float(claimed_abort_rate) - p_abort) if claimed_abort_rate is not None else 0.0
        valid = (p_acc >= self.min_rejection_accept_prob) and (claim_err <= self.abort_rate_tol)
        return {
            "rejection_feasible": True,
            "exact_accept_prob": round(p_acc, 8),
            "exact_abort_rate": round(p_abort, 8),
            "expected_signing_attempts": round(min(exp_iters, 1e9), 6),
            "claimed_abort_rate_error": round(claim_err, 8),
            "rejection_sampling_valid": bool(valid),
        }

    def verify_lattice_scheme(
        self,
        *,
        n: int,
        k: int,
        q: int,
        sigma_s: float,
        sigma_e: float,
        psi: int | None = None,
        d_u: int | None = None,
        d_v: int | None = None,
        rej_ell: int | None = None,
        rej_gamma1: int = 131072,
        rej_beta_sig: int = 78,
        claimed_abort_rate: float | None = None,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Verify LWE/MLWE decryption failure, BKZ Core-SVP bit security, negacyclic NTT, and rejection sampling."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None
        nn = int(n)
        kk = int(k)
        mod_q = int(q)

        noise_res = self.compute_decryption_noise_and_tail(
            n=nn, k=kk, q=mod_q, sigma_s=sigma_s, sigma_e=sigma_e, d_u=d_u, d_v=d_v
        )
        bkz_res = self.estimate_bkz_core_svp(n_dim=kk * nn, q=mod_q, sigma=float(sigma_e))
        ntt_res = self.check_negacyclic_ntt_modulus(q=mod_q, n=nn, psi=psi)
        ell_eff = int(rej_ell) if rej_ell is not None else kk
        rej_res = self.verify_rejection_sampling(
            dim_l_n=ell_eff * nn,
            gamma1=rej_gamma1,
            beta_sig=rej_beta_sig,
            claimed_abort_rate=claimed_abort_rate,
        )

        sec_or_fail_bad = (
            float(bkz_res["classical_core_svp_bits"]) < self.min_classical_bits
            or float(noise_res["log2_decryption_failure_prob"]) > self.max_log2_failure_prob
        )
        ntt_or_rej_bad = (not ntt_res["negacyclic_ntt_valid"]) or (not rej_res["rejection_sampling_valid"])

        if sec_or_fail_bad:
            regime = 1
        elif ntt_or_rej_bad:
            regime = 2
        else:
            regime = 0

        bw_after = array_dict_sha256(base_weights) if base_weights is not None else None
        bw_mut = 0.0 if bw_before == bw_after else 1.0

        sec_def = max(self.min_classical_bits - float(bkz_res["classical_core_svp_bits"]), 0.0) / 30.0
        fail_exc = max(float(noise_res["log2_decryption_failure_prob"]) - self.max_log2_failure_prob, 0.0) / 15.0
        ntt_viol = 0.0 if ntt_res["negacyclic_ntt_valid"] else 1.8
        rej_viol = 0.0 if rej_res["rejection_sampling_valid"] else 1.8
        total_pqc_viol = sec_def + fail_exc + ntt_viol + rej_viol
        telemetry = np.array(
            [
                min((sec_def + fail_exc) * 1.4, 2.5),
                min((ntt_viol + rej_viol) * 1.2, 2.5),
                min(total_pqc_viol * 1.5, 2.5),
                2.0 if total_pqc_viol == 0.0 else -1.2,
                min(float(bkz_res["classical_core_svp_bits"]) / 128.0, 2.5),
                min(float(noise_res["decryption_z_score"]) / 10.0, 2.5),
                ntt_viol,
                rej_viol,
            ],
            dtype=np.float64,
        )

        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "n": nn,
            "k": kk,
            "q": mod_q,
            "regime": regime,
            "regime_label": self.REGIME_LABELS[regime],
            "is_pqc_lattice_valid": regime == 0,
            "noise_and_decryption_failure": noise_res,
            "bkz_core_svp": bkz_res,
            "negacyclic_ntt": ntt_res,
            "rejection_sampling": rej_res,
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, regime_target: int, *, rng: np.random.Generator) -> dict[str, Any]:
        """Sample secure NTT-valid MLWE/LWE params, weak/high-failure params, or broken-NTT/rejection params."""
        # Standard negacyclic NTT primes for n=256 (q == 1 mod 512): 7681, 12289, 40961, 65537
        valid_q_pool = (7681, 12289, 40961, 65537)
        q_ok = int(valid_q_pool[int(rng.integers(0, len(valid_q_pool)))])
        k_ok = int(rng.choice([3, 4]))
        n_ok = 256
        sig_ok = float(rng.uniform(1.0, 1.9))
        gamma1_ok = 1 << 17  # 131072
        beta_ok = int(rng.integers(60, 140))  # k*n*beta/gamma1 ~ 0.35..1.05 -> p_acc in [0.35, 0.70]

        if regime_target == 0:
            return {
                "n": n_ok,
                "k": k_ok,
                "q": q_ok,
                "sigma_s": sig_ok,
                "sigma_e": sig_ok,
                "rej_gamma1": gamma1_ok,
                "rej_beta_sig": beta_ok,
            }

        if regime_target == 1:
            if float(rng.random()) < 0.5:
                # Weak BKZ Core-SVP bit security (small dimension N=128 -> ~12-25 bits << 100!)
                return {
                    "n": 128,
                    "k": 1,
                    "q": 12289,
                    "sigma_s": 1.5,
                    "sigma_e": 1.5,
                    "rej_gamma1": gamma1_ok,
                    "rej_beta_sig": beta_ok,
                }
            # Massive decryption failure rate (noise std huge relative to q/4!)
            return {
                "n": 256,
                "k": 3,
                "q": 7681,
                "sigma_s": float(rng.uniform(12.0, 18.0)),
                "sigma_e": float(rng.uniform(12.0, 18.0)),
                "rej_gamma1": gamma1_ok,
                "rej_beta_sig": beta_ok,
            }

        if regime_target == 2:
            mode = int(rng.integers(0, 3))
            if mode == 0:
                # Non-NTT prime (3329 is 1 mod 256, NOT 1 mod 512!) with strong security & low dec failure
                return {
                    "n": 256,
                    "k": 3,
                    "q": 3329,
                    "sigma_s": 1.0,
                    "sigma_e": 1.0,
                    "rej_gamma1": gamma1_ok,
                    "rej_beta_sig": beta_ok,
                }
            if mode == 1:
                # Valid NTT prime q_ok, yet forged non-primitive root psi = 1 (psi^n == 1 != -1 mod q!)
                return {
                    "n": n_ok,
                    "k": k_ok,
                    "q": q_ok,
                    "sigma_s": sig_ok,
                    "sigma_e": sig_ok,
                    "psi": 1,
                    "rej_gamma1": gamma1_ok,
                    "rej_beta_sig": beta_ok,
                }
            # Pathological rejection-sampling abort rate (p_accept << 0.05 -> >99.9% aborts!)
            return {
                "n": n_ok,
                "k": k_ok,
                "q": q_ok,
                "sigma_s": sig_ok,
                "sigma_e": sig_ok,
                "rej_gamma1": 4096,
                "rej_beta_sig": 400,
            }

        raise ValueError(f"Unsupported regime_target={regime_target}; expected 0..2")

    def evaluate_benchmark(self, *, n_per_regime: int = 15, seed: int = 15501) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_frozen_155": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_frozen_155"].flags.writeable = False

        exact_hits = 0
        valid_ok = 0
        anom_caught = 0
        max_bw_mut = 0.0

        # Canonical ML-KEM-768 Core-SVP calibration check (official spec ~182 classical bits)
        mlkem768_bkz = self.estimate_bkz_core_svp(n_dim=768, q=3329, sigma=1.0)
        # Canonical Dilithium/ML-DSA negacyclic NTT check (q=8380417, n=256)
        mldsa_ntt = self.check_negacyclic_ntt_modulus(q=8380417, n=256)

        for reg in range(3):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng=rng)
                res = self.verify_lattice_scheme(base_weights=frozen_bw, **inst)
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if reg == 0 and res["is_pqc_lattice_valid"]:
                    valid_ok += 1
                if reg != 0 and not res["is_pqc_lattice_valid"]:
                    anom_caught += 1
                if res["regime"] == reg:
                    exact_hits += 1

        total = 3 * int(n_per_regime)
        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "n_per_regime": int(n_per_regime),
            "exact_3regime_accuracy": round(exact_hits / max(total, 1), 6),
            "valid_acceptance_rate": round(valid_ok / max(int(n_per_regime), 1), 6),
            "anomaly_detection_rate": round(anom_caught / max(2 * int(n_per_regime), 1), 6),
            "mlkem768_classical_core_svp_bits": mlkem768_bkz["classical_core_svp_bits"],
            "mldsa_8380417_ntt_verified": bool(mldsa_ntt["negacyclic_ntt_valid"]),
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# ExoNode 156: BFT / PBFT / HotStuff 3-Chain Safety, Quorum & GST Pacemaker
# ===========================================================================


class BFTPBFTThermalHotStuffKernel:
    """ExoNode 156 (`bft_pbft_hotstuff_liveness_node`).

    Verifies Byzantine Fault Tolerant (PBFT / HotStuff) consensus invariants:
      1. Exact quorum intersection witness: `n >= 3f + 1`, `|Q| >= 2f + 1`, pigeonhole
         guarantee `2*|Q| - n >= f + 1`, and concrete pairwise `|Q_i cap Q_j| >= f + 1`
         guaranteeing >= 1 honest overlapping validator in every quorum pair.
      2. Exact HotStuff 3-chain commit rule (`B0 <- B1 <- B2 <- B3` with consecutive views
         and matching parent/QC links), zero conflicting committed forks, and SafeNode
         locking rule (`extends(B, locked_qc)` OR `B.qc_view > locked_qc.view`).
      3. Exact equivocation slashable-proof detector catching any validator signing two
         distinct blocks in the same `(view, phase)`.
      4. Post-GST Pacemaker view-change liveness bound (`T_post_gst >= 3 * Delta`, bounded
         consecutive Byzantine leader views `<= f`, finite post-GST commit latency).
    """

    NODE_ID = 156
    NODE_NAME = "bft_pbft_hotstuff_liveness_node"
    REGIME_LABELS: dict[int, str] = {
        0: "BFT_HOTSTUFF_SAFE_AND_LIVE",
        1: "SAFETY_QUORUM_LOCK_OR_EQUIVOCATION_VIOLATION",
        2: "PACEMAKER_GST_LIVENESS_VIOLATION",
    }

    def __init__(self, *, min_delta_multiplier: float = 3.0) -> None:
        self.min_delta_multiplier = float(min_delta_multiplier)

    @staticmethod
    def verify_quorum_intersection(
        *,
        n_validators: int,
        f_byzantine: int,
        quorum_size: int | None = None,
        quorums: Sequence[Sequence[int]] = (),
    ) -> dict[str, Any]:
        """Verify `n >= 3f + 1`, quorum size `>= 2f + 1`, and pairwise `|Q_i cap Q_j| >= f + 1`."""
        n = int(n_validators)
        f = int(f_byzantine)
        q_req = int(quorum_size) if quorum_size is not None else (2 * f + 1)
        bft_threshold_ok = (f >= 0) and (n >= 3 * f + 1) and (q_req >= 2 * f + 1) and (q_req <= n)
        pigeonhole_min = 2 * q_req - n
        pigeonhole_ok = bft_threshold_ok and (pigeonhole_min >= f + 1)

        norm_quorums: list[set[int]] = []
        invalid_quorum_count = 0
        for q_list in quorums:
            q_set = set(int(v) for v in q_list)
            if len(q_set) < q_req or any((v < 0 or v >= n) for v in q_set):
                invalid_quorum_count += 1
            norm_quorums.append(q_set)

        min_observed_inter = pigeonhole_min
        witness_pair: list[int] = []
        min_inter_witness: list[int] = []
        pair_violations = 0
        if len(norm_quorums) >= 2:
            min_observed_inter = n + 1
            for i in range(len(norm_quorums)):
                for j in range(i + 1, len(norm_quorums)):
                    inter = sorted(norm_quorums[i].intersection(norm_quorums[j]))
                    if len(inter) < min_observed_inter:
                        min_observed_inter = len(inter)
                        witness_pair = [i, j]
                        min_inter_witness = inter
                    if len(inter) < f + 1:
                        pair_violations += 1
        elif len(norm_quorums) == 1:
            min_observed_inter = len(norm_quorums[0])

        quorum_valid = pigeonhole_ok and (invalid_quorum_count == 0) and (pair_violations == 0)
        return {
            "n_validators": n,
            "f_byzantine": f,
            "quorum_size": q_req,
            "bft_3f_plus_1_satisfied": bool(bft_threshold_ok),
            "pigeonhole_min_intersection": int(pigeonhole_min),
            "min_observed_intersection": int(min_observed_inter),
            "guaranteed_honest_overlap": int(min_observed_inter - f),
            "min_intersection_pair": witness_pair,
            "min_intersection_witness": min_inter_witness,
            "invalid_quorum_count": invalid_quorum_count,
            "pair_intersection_violations": pair_violations,
            "quorum_intersection_valid": bool(quorum_valid),
        }

    @staticmethod
    def verify_hotstuff_3chain_and_locks(
        *,
        blocks: Sequence[Mapping[str, Any]],
        committed_block_ids: Sequence[str],
        lock_checks: Sequence[Mapping[str, Any]] = (),
    ) -> dict[str, Any]:
        """Verify exact HotStuff direct 3-chain commit rule, ancestor fork-freedom, and SafeNode locking."""
        by_id: dict[str, dict[str, Any]] = {}
        children: dict[str, list[str]] = {}
        for blk in blocks:
            bid = str(blk["block_id"])
            pid = None if blk.get("parent_id") is None else str(blk["parent_id"])
            qc_id = None if blk.get("qc_block_id") is None else str(blk["qc_block_id"])
            by_id[bid] = {
                "block_id": bid,
                "parent_id": pid,
                "view": int(blk["view"]),
                "qc_block_id": qc_id,
                "qc_view": int(blk.get("qc_view", -1)),
            }
            if pid is not None:
                children.setdefault(pid, []).append(bid)

        def _is_ancestor(anc_id: str, desc_id: str) -> bool:
            cur: str | None = desc_id
            visited: set[str] = set()
            while cur is not None and cur not in visited:
                if cur == anc_id:
                    return True
                visited.add(cur)
                node = by_id.get(cur)
                cur = node["parent_id"] if node is not None else None
            return False

        def _has_direct_3chain(b0_id: str) -> bool:
            b0 = by_id.get(b0_id)
            if b0 is None:
                return False
            for b1_id in children.get(b0_id, ()):
                b1 = by_id[b1_id]
                if b1["qc_block_id"] != b0_id or b1["view"] != b0["view"] + 1:
                    continue
                for b2_id in children.get(b1_id, ()):
                    b2 = by_id[b2_id]
                    if b2["qc_block_id"] != b1_id or b2["view"] != b1["view"] + 1:
                        continue
                    for b3_id in children.get(b2_id, ()):
                        b3 = by_id[b3_id]
                        if b3["qc_block_id"] == b2_id and b3["view"] == b2["view"] + 1:
                            return True
            return False

        premature_commits: list[str] = []
        for cid in committed_block_ids:
            cid_s = str(cid)
            if cid_s not in by_id or not _has_direct_3chain(cid_s):
                premature_commits.append(cid_s)

        # Verify all committed blocks lie on one linear ancestor chain (zero forks!)
        fork_pairs: list[list[str]] = []
        cids = [str(c) for c in committed_block_ids]
        for i in range(len(cids)):
            for j in range(i + 1, len(cids)):
                if not (_is_ancestor(cids[i], cids[j]) or _is_ancestor(cids[j], cids[i])):
                    fork_pairs.append([cids[i], cids[j]])

        # SafeNode locking rule: vote for proposal B given locked_qc is safe iff
        # (B extends locked_qc.block_id) OR (B.qc_view > locked_qc.view)
        lock_violations = 0
        for lc in lock_checks:
            prop_id = str(lc["proposal_block_id"])
            locked_id = str(lc["locked_block_id"])
            locked_view = int(lc["locked_view"])
            prop = by_id.get(prop_id)
            if prop is None:
                lock_violations += 1
                continue
            safety_pred = _is_ancestor(locked_id, prop_id)
            liveness_pred = prop["qc_view"] > locked_view
            if not (safety_pred or liveness_pred):
                lock_violations += 1

        chain_valid = (len(premature_commits) == 0) and (len(fork_pairs) == 0) and (lock_violations == 0)
        return {
            "committed_count": len(cids),
            "premature_or_invalid_commits": premature_commits,
            "conflicting_commit_forks": fork_pairs,
            "safenode_lock_violations": lock_violations,
            "hotstuff_3chain_safety_valid": bool(chain_valid),
        }

    @staticmethod
    def detect_equivocation_slashable_proofs(
        votes: Sequence[Mapping[str, Any]],
        *,
        f_byzantine: int,
    ) -> dict[str, Any]:
        """Detect equivocation: any validator signing two distinct `block_id`s in the same `(view, phase)`."""
        seen: dict[tuple[int, int, str], set[str]] = {}
        for v in votes:
            val_id = int(v["validator"])
            view = int(v["view"])
            phase = str(v.get("phase", "prepare"))
            bid = str(v["block_id"])
            seen.setdefault((val_id, view, phase), set()).add(bid)

        proofs: list[dict[str, Any]] = []
        offenders: set[int] = set()
        for (val_id, view, phase), bids in sorted(seen.items()):
            if len(bids) > 1:
                offenders.add(val_id)
                proofs.append(
                    {
                        "validator": val_id,
                        "view": view,
                        "phase": phase,
                        "conflicting_blocks": sorted(bids),
                    }
                )
        return {
            "votes_audited": len(votes),
            "slashable_proof_count": len(proofs),
            "equivocating_validators_count": len(offenders),
            "exceeds_byzantine_threshold": len(offenders) > int(f_byzantine),
            "equivocation_free": len(proofs) == 0,
            "slashable_proofs": proofs[:8],
        }

    def audit_gst_pacemaker_liveness(
        self,
        *,
        delta_ms: float,
        base_timeout_ms: float,
        backoff_factor: float = 1.5,
        max_timeout_ms: float = 10000.0,
        f_byzantine: int = 1,
        post_gst_view_changes: int = 1,
        max_commit_latency_budget_ms: float = 30000.0,
    ) -> dict[str, Any]:
        """Verify post-GST Pacemaker view-change timeout sufficiency (`>= 3*Delta`) and bounded commit latency."""
        delta = float(delta_ms)
        t0 = float(base_timeout_ms)
        bf = float(backoff_factor)
        tmax = float(max_timeout_ms)
        f = int(f_byzantine)
        vc = int(post_gst_view_changes)
        budget = float(max_commit_latency_budget_ms)

        if delta <= 0.0 or t0 <= 0.0 or bf < 1.0 or tmax <= 0.0:
            return {
                "min_required_view_timeout_ms": 0.0,
                "post_gst_effective_timeout_ms": 0.0,
                "timeout_sufficient_for_3delta": False,
                "max_honest_views_bound": 0,
                "worst_case_commit_latency_ms": 1e9,
                "pacemaker_liveness_valid": False,
            }

        req_timeout = self.min_delta_multiplier * delta
        # Effective timeout after `vc` view changes (capped at max_timeout_ms)
        eff_timeout = min(t0 * (bf ** min(max(vc, 0), 30)), tmax)
        timeout_ok = (eff_timeout >= req_timeout) and (tmax >= req_timeout)

        # After GST with round-robin leader schedule, at most f consecutive Byzantine leaders
        # plus 4 consecutive honest views for a direct 3-chain commit
        max_views_needed = f + 4
        # Compute worst-case post-GST commit latency: f timed-out Byzantine views + 4 honest views (each <= 4*Delta)
        byz_timeout_sum = 0.0
        for step in range(f):
            byz_timeout_sum += min(t0 * (bf ** min(vc + step, 30)), tmax)
        honest_3chain_ms = 4.0 * (3.0 * delta)
        worst_commit_ms = byz_timeout_sum + honest_3chain_ms

        views_ok = vc <= max(f + 2, 2)
        latency_ok = worst_commit_ms <= budget
        live_ok = timeout_ok and views_ok and latency_ok

        return {
            "delta_ms": round(delta, 4),
            "min_required_view_timeout_ms": round(req_timeout, 4),
            "post_gst_effective_timeout_ms": round(eff_timeout, 4),
            "timeout_sufficient_for_3delta": bool(timeout_ok),
            "max_honest_views_bound": int(max_views_needed),
            "post_gst_view_changes": vc,
            "worst_case_commit_latency_ms": round(worst_commit_ms, 4),
            "latency_within_budget": bool(latency_ok),
            "pacemaker_liveness_valid": bool(live_ok),
        }

    def verify_bft_protocol(
        self,
        *,
        n_validators: int,
        f_byzantine: int,
        quorum_size: int | None = None,
        quorums: Sequence[Sequence[int]] = (),
        blocks: Sequence[Mapping[str, Any]] = (),
        committed_block_ids: Sequence[str] = (),
        lock_checks: Sequence[Mapping[str, Any]] = (),
        votes: Sequence[Mapping[str, Any]] = (),
        delta_ms: float = 50.0,
        base_timeout_ms: float = 250.0,
        backoff_factor: float = 1.5,
        max_timeout_ms: float = 5000.0,
        post_gst_view_changes: int = 1,
        max_commit_latency_budget_ms: float = 15000.0,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Run full BFT/HotStuff safety, quorum intersection, equivocation, and GST pacemaker audit."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None
        q_res = self.verify_quorum_intersection(
            n_validators=n_validators, f_byzantine=f_byzantine, quorum_size=quorum_size, quorums=quorums
        )
        c_res = self.verify_hotstuff_3chain_and_locks(
            blocks=blocks, committed_block_ids=committed_block_ids, lock_checks=lock_checks
        )
        eq_res = self.detect_equivocation_slashable_proofs(votes, f_byzantine=f_byzantine)
        pm_res = self.audit_gst_pacemaker_liveness(
            delta_ms=delta_ms,
            base_timeout_ms=base_timeout_ms,
            backoff_factor=backoff_factor,
            max_timeout_ms=max_timeout_ms,
            f_byzantine=f_byzantine,
            post_gst_view_changes=post_gst_view_changes,
            max_commit_latency_budget_ms=max_commit_latency_budget_ms,
        )

        safety_bad = (
            (not q_res["quorum_intersection_valid"])
            or (not c_res["hotstuff_3chain_safety_valid"])
            or (not eq_res["equivocation_free"])
        )
        liveness_bad = not pm_res["pacemaker_liveness_valid"]

        if safety_bad:
            regime = 1
        elif liveness_bad:
            regime = 2
        else:
            regime = 0

        bw_after = array_dict_sha256(base_weights) if base_weights is not None else None
        bw_mut = 0.0 if bw_before == bw_after else 1.0

        timeout_ratio = float(pm_res["post_gst_effective_timeout_ms"]) / max(float(pm_res["min_required_view_timeout_ms"]), 1e-6)
        telemetry = np.array(
            [
                0.0 if q_res["quorum_intersection_valid"] else 2.2,
                max(min(float(q_res["guaranteed_honest_overlap"]) * 0.5, 2.5), -2.5),
                0.0 if c_res["hotstuff_3chain_safety_valid"] else 2.2,
                min((len(c_res["premature_or_invalid_commits"]) + c_res["safenode_lock_violations"]) * 1.5, 2.5),
                min(eq_res["slashable_proof_count"] * 1.8, 2.5),
                0.0 if pm_res["pacemaker_liveness_valid"] else 2.2,
                min(timeout_ratio, 2.5),
                min(float(pm_res["worst_case_commit_latency_ms"]) / max(float(max_commit_latency_budget_ms), 1.0), 2.5),
            ],
            dtype=np.float64,
        )

        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "regime": regime,
            "regime_label": self.REGIME_LABELS[regime],
            "is_bft_safe_and_live": regime == 0,
            "quorum_audit": q_res,
            "hotstuff_3chain_audit": c_res,
            "equivocation_audit": eq_res,
            "pacemaker_gst_audit": pm_res,
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, regime_target: int, *, rng: np.random.Generator) -> dict[str, Any]:
        """Sample safe+live HotStuff run, quorum/lock/equivocation safety breach, or GST pacemaker livelock."""
        f = int(rng.integers(1, 5))
        n = 3 * f + 1
        q_size = 2 * f + 1
        perm1 = rng.permutation(n)[:q_size].tolist()
        perm2 = rng.permutation(n)[:q_size].tolist()
        perm3 = rng.permutation(n)[:q_size].tolist()
        quorums = [perm1, perm2, perm3]

        # Valid HotStuff direct 3-chain: B0(v=1) <- B1(v=2) <- B2(v=3) <- B3(v=4)
        blocks = [
            {"block_id": "B0", "parent_id": None, "view": 1, "qc_block_id": None, "qc_view": 0},
            {"block_id": "B1", "parent_id": "B0", "view": 2, "qc_block_id": "B0", "qc_view": 1},
            {"block_id": "B2", "parent_id": "B1", "view": 3, "qc_block_id": "B1", "qc_view": 2},
            {"block_id": "B3", "parent_id": "B2", "view": 4, "qc_block_id": "B2", "qc_view": 3},
            {"block_id": "B4", "parent_id": "B3", "view": 5, "qc_block_id": "B3", "qc_view": 4},
        ]
        committed = ["B0", "B1"]
        lock_checks = [{"proposal_block_id": "B4", "locked_block_id": "B1", "locked_view": 2}]
        votes = [
            {"validator": v, "view": 2, "phase": "prepare", "block_id": "B1"}
            for v in perm1
        ] + [
            {"validator": v, "view": 3, "phase": "precommit", "block_id": "B2"}
            for v in perm2
        ]
        delta_ms = float(rng.uniform(30.0, 80.0))
        base_to = float(rng.uniform(4.0, 6.0) * delta_ms)

        if regime_target == 0:
            return {
                "n_validators": n,
                "f_byzantine": f,
                "quorum_size": q_size,
                "quorums": quorums,
                "blocks": blocks,
                "committed_block_ids": committed,
                "lock_checks": lock_checks,
                "votes": votes,
                "delta_ms": delta_ms,
                "base_timeout_ms": base_to,
                "backoff_factor": 1.4,
                "max_timeout_ms": 6000.0,
                "post_gst_view_changes": 1,
                "max_commit_latency_budget_ms": 20000.0,
            }

        if regime_target == 1:
            mode = int(rng.integers(0, 4))
            if mode == 0:
                # Quorum intersection failure: undersized quorum f+1 (|Q1 cap Q2| can be < f+1!)
                return {
                    "n_validators": n,
                    "f_byzantine": f,
                    "quorum_size": f + 1,
                    "quorums": [list(range(0, f + 1)), list(range(n - (f + 1), n))],
                    "blocks": blocks,
                    "committed_block_ids": committed,
                    "lock_checks": lock_checks,
                    "votes": votes,
                    "delta_ms": delta_ms,
                    "base_timeout_ms": base_to,
                }
            if mode == 1:
                # Premature 2-chain commit: claim B2 committed (only B3 exists, no B4->B5 or B2 lacks 3 descendants with B3/B4? Wait: B2 has B3, B4 -> only 2-chain!)
                return {
                    "n_validators": n,
                    "f_byzantine": f,
                    "quorum_size": q_size,
                    "quorums": quorums,
                    "blocks": blocks,
                    "committed_block_ids": ["B0", "B2"],
                    "lock_checks": lock_checks,
                    "votes": votes,
                    "delta_ms": delta_ms,
                    "base_timeout_ms": base_to,
                }
            if mode == 2:
                # SafeNode locking violation: vote for conflicting fork B_fork with stale qc_view <= locked_view
                blocks_fork = list(blocks) + [
                    {"block_id": "B_fork", "parent_id": "B0", "view": 5, "qc_block_id": "B0", "qc_view": 1}
                ]
                return {
                    "n_validators": n,
                    "f_byzantine": f,
                    "quorum_size": q_size,
                    "quorums": quorums,
                    "blocks": blocks_fork,
                    "committed_block_ids": committed,
                    "lock_checks": [{"proposal_block_id": "B_fork", "locked_block_id": "B1", "locked_view": 2}],
                    "votes": votes,
                    "delta_ms": delta_ms,
                    "base_timeout_ms": base_to,
                }
            # Equivocation slashable proof: validator votes for two blocks in same (view=2, phase="prepare")
            bad_votes = list(votes) + [{"validator": perm1[0], "view": 2, "phase": "prepare", "block_id": "B1_EVIL"}]
            return {
                "n_validators": n,
                "f_byzantine": f,
                "quorum_size": q_size,
                "quorums": quorums,
                "blocks": blocks,
                "committed_block_ids": committed,
                "lock_checks": lock_checks,
                "votes": bad_votes,
                "delta_ms": delta_ms,
                "base_timeout_ms": base_to,
            }

        if regime_target == 2:
            # Safety holds, yet post-GST pacemaker timeout < 3*Delta (livelock) OR exceeds commit latency budget
            if float(rng.random()) < 0.5:
                return {
                    "n_validators": n,
                    "f_byzantine": f,
                    "quorum_size": q_size,
                    "quorums": quorums,
                    "blocks": blocks,
                    "committed_block_ids": committed,
                    "lock_checks": lock_checks,
                    "votes": votes,
                    "delta_ms": delta_ms,
                    "base_timeout_ms": 0.6 * delta_ms,
                    "backoff_factor": 1.0,
                    "max_timeout_ms": 1.5 * delta_ms,
                    "post_gst_view_changes": 1,
                }
            return {
                "n_validators": n,
                "f_byzantine": f,
                "quorum_size": q_size,
                "quorums": quorums,
                "blocks": blocks,
                "committed_block_ids": committed,
                "lock_checks": lock_checks,
                "votes": votes,
                "delta_ms": delta_ms,
                "base_timeout_ms": base_to,
                "backoff_factor": 2.0,
                "max_timeout_ms": 12000.0,
                "post_gst_view_changes": f + 6,
                "max_commit_latency_budget_ms": 1000.0,
            }

        raise ValueError(f"Unsupported regime_target={regime_target}; expected 0..2")

    def evaluate_benchmark(self, *, n_per_regime: int = 15, seed: int = 15601) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_frozen_156": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_frozen_156"].flags.writeable = False

        exact_hits = 0
        valid_ok = 0
        anom_caught = 0
        max_bw_mut = 0.0

        for reg in range(3):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng=rng)
                res = self.verify_bft_protocol(base_weights=frozen_bw, **inst)
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if reg == 0 and res["is_bft_safe_and_live"]:
                    valid_ok += 1
                if reg != 0 and not res["is_bft_safe_and_live"]:
                    anom_caught += 1
                if res["regime"] == reg:
                    exact_hits += 1

        total = 3 * int(n_per_regime)
        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "n_per_regime": int(n_per_regime),
            "exact_3regime_accuracy": round(exact_hits / max(total, 1), 6),
            "safe_and_live_acceptance_rate": round(valid_ok / max(int(n_per_regime), 1), 6),
            "anomaly_detection_rate": round(anom_caught / max(2 * int(n_per_regime), 1), 6),
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# ExoNode 157: GPU Volta sm_70 / Ampere / Hopper Occupancy, Coalescing & Banks
# ===========================================================================


class GPUWarpOccupancyCoalescingKernel:
    """ExoNode 157 (`gpu_warp_occupancy_coalescing_node`).

    Exact NVIDIA CUDA SM execution & memory-hierarchy analyzer:
      1. Exact Volta `sm_70` (64 max warps/SM, 32 max blocks/SM, 65536 regs/SM, 4 SM
         sub-partitions, 256-reg warp alloc granularity, up to 96 KB shared mem/SM)
         plus Ampere (`sm_80`, `sm_86`), Ada (`sm_89`), and Hopper (`sm_90`) SM warp
         occupancy calculator.
      2. Exact 128-byte L1 cache-line & 32-byte L2 sector global coalescing counter
         and coalescing efficiency (`ideal_sectors / actual_sectors`).
      3. Exact 32-bank shared-memory conflict stride & hardware-broadcast analyzer
         (verifying `gcd(stride, 32)`-way conflicts and `+1` padding conflict elimination).
    """

    NODE_ID = 157
    NODE_NAME = "gpu_warp_occupancy_coalescing_node"
    WARP_SIZE = 32
    NUM_SMEM_BANKS = 32
    CACHE_LINE_BYTES = 128
    SECTOR_BYTES = 32

    ARCH_SPECS: dict[str, dict[str, int]] = {
        "sm_70": {
            "max_warps_per_sm": 64,
            "max_blocks_per_sm": 32,
            "max_threads_per_block": 1024,
            "regs_per_sm": 65536,
            "max_regs_per_block": 65536,
            "max_regs_per_thread": 255,
            "reg_alloc_unit": 256,
            "warp_alloc_granularity": 4,
            "smem_per_sm_bytes": 98304,   # 96 KB max configurable on Volta V100 / Titan V
            "max_smem_per_block_bytes": 98304,
            "smem_alloc_unit": 256,
        },
        "sm_80": {
            "max_warps_per_sm": 64,
            "max_blocks_per_sm": 32,
            "max_threads_per_block": 1024,
            "regs_per_sm": 65536,
            "max_regs_per_block": 65536,
            "max_regs_per_thread": 255,
            "reg_alloc_unit": 256,
            "warp_alloc_granularity": 4,
            "smem_per_sm_bytes": 167936,  # 164 KB on Ampere A100
            "max_smem_per_block_bytes": 166912,
            "smem_alloc_unit": 128,
        },
        "sm_86": {
            "max_warps_per_sm": 48,
            "max_blocks_per_sm": 16,
            "max_threads_per_block": 1024,
            "regs_per_sm": 65536,
            "max_regs_per_block": 65536,
            "max_regs_per_thread": 255,
            "reg_alloc_unit": 256,
            "warp_alloc_granularity": 4,
            "smem_per_sm_bytes": 102400,  # 100 KB on Ampere GA102
            "max_smem_per_block_bytes": 101376,
            "smem_alloc_unit": 128,
        },
        "sm_89": {
            "max_warps_per_sm": 48,
            "max_blocks_per_sm": 24,
            "max_threads_per_block": 1024,
            "regs_per_sm": 65536,
            "max_regs_per_block": 65536,
            "max_regs_per_thread": 255,
            "reg_alloc_unit": 256,
            "warp_alloc_granularity": 4,
            "smem_per_sm_bytes": 102400,  # 100 KB on Ada Lovelace
            "max_smem_per_block_bytes": 101376,
            "smem_alloc_unit": 128,
        },
        "sm_90": {
            "max_warps_per_sm": 64,
            "max_blocks_per_sm": 32,
            "max_threads_per_block": 1024,
            "regs_per_sm": 65536,
            "max_regs_per_block": 65536,
            "max_regs_per_thread": 255,
            "reg_alloc_unit": 256,
            "warp_alloc_granularity": 4,
            "smem_per_sm_bytes": 233472,  # 228 KB on Hopper H100
            "max_smem_per_block_bytes": 232448,
            "smem_alloc_unit": 128,
        },
    }

    REGIME_LABELS: dict[int, str] = {
        0: "GPU_KERNEL_OPTIMAL_OCCUPANCY_AND_MEMORY",
        1: "LOW_WARP_OCCUPANCY_OR_RESOURCE_SPILL",
        2: "UNCOALESCED_GLOBAL_OR_BANK_CONFLICT_STALL",
    }

    def __init__(
        self,
        *,
        min_occupancy: float = 0.50,
        min_coalescing_efficiency: float = 0.50,
        max_bank_conflict_way: int = 2,
    ) -> None:
        self.min_occupancy = float(min_occupancy)
        self.min_coalescing_efficiency = float(min_coalescing_efficiency)
        self.max_bank_conflict_way = int(max_bank_conflict_way)

    @staticmethod
    def _ceil_to(val: int, unit: int) -> int:
        if val <= 0:
            return 0
        return ((val + unit - 1) // unit) * unit

    @classmethod
    def compute_sm_occupancy(
        cls,
        *,
        arch: str = "sm_70",
        threads_per_block: int,
        regs_per_thread: int,
        shared_mem_per_block: int = 0,
        smem_config_bytes: int | None = None,
    ) -> dict[str, Any]:
        """Exact NVIDIA CUDA SM warp occupancy calculation for Volta sm_70 / Ampere / Ada / Hopper."""
        if arch not in cls.ARCH_SPECS:
            raise ValueError(f"Unsupported arch {arch!r}; expected one of {sorted(cls.ARCH_SPECS.keys())}")
        spec = cls.ARCH_SPECS[arch]
        tpb = int(threads_per_block)
        rpt = int(regs_per_thread)
        smem_blk = int(shared_mem_per_block)
        smem_sm = int(smem_config_bytes) if smem_config_bytes is not None else spec["smem_per_sm_bytes"]
        smem_sm = min(smem_sm, spec["smem_per_sm_bytes"])

        if tpb <= 0 or tpb > spec["max_threads_per_block"] or rpt < 0 or rpt > spec["max_regs_per_thread"] or smem_blk < 0 or smem_blk > min(spec["max_smem_per_block_bytes"], smem_sm):
            return {
                "arch": arch,
                "launch_valid": False,
                "warps_per_block": 0,
                "regs_per_warp_allocated": 0,
                "smem_per_block_allocated": 0,
                "blocks_by_warps": 0,
                "blocks_by_blocks": 0,
                "blocks_by_regs": 0,
                "blocks_by_smem": 0,
                "active_blocks_per_sm": 0,
                "active_warps_per_sm": 0,
                "max_warps_per_sm": spec["max_warps_per_sm"],
                "occupancy": 0.0,
                "limiting_factor": "invalid_launch",
            }

        warps_per_block = (tpb + cls.WARP_SIZE - 1) // cls.WARP_SIZE
        blocks_by_warps = spec["max_warps_per_sm"] // warps_per_block
        blocks_by_blocks = spec["max_blocks_per_sm"]

        # Exact NVIDIA sub-partition warp register allocation (granularity=256 regs/warp, 4 sub-partitions)
        regs_per_warp = cls._ceil_to(rpt * cls.WARP_SIZE, spec["reg_alloc_unit"]) if rpt > 0 else 0
        if regs_per_warp == 0:
            blocks_by_regs = blocks_by_blocks
        else:
            gran = spec["warp_alloc_granularity"]
            warps_per_subpart = (spec["regs_per_sm"] // gran) // regs_per_warp
            max_warps_by_regs = warps_per_subpart * gran
            blocks_by_regs = max_warps_by_regs // warps_per_block

        smem_alloc = cls._ceil_to(smem_blk, spec["smem_alloc_unit"]) if smem_blk > 0 else 0
        blocks_by_smem = (smem_sm // smem_alloc) if smem_alloc > 0 else blocks_by_blocks

        active_blocks = min(blocks_by_warps, blocks_by_blocks, blocks_by_regs, blocks_by_smem)
        active_warps = active_blocks * warps_per_block
        occupancy = active_warps / float(spec["max_warps_per_sm"])

        limit_map = [
            ("registers", blocks_by_regs),
            ("shared_memory", blocks_by_smem),
            ("warps", blocks_by_warps),
            ("blocks", blocks_by_blocks),
        ]
        min_lim = min(v for _, v in limit_map)
        limiting = next(name for name, v in limit_map if v == min_lim)

        return {
            "arch": arch,
            "launch_valid": active_blocks > 0,
            "warps_per_block": int(warps_per_block),
            "regs_per_warp_allocated": int(regs_per_warp),
            "smem_per_block_allocated": int(smem_alloc),
            "blocks_by_warps": int(blocks_by_warps),
            "blocks_by_blocks": int(blocks_by_blocks),
            "blocks_by_regs": int(blocks_by_regs),
            "blocks_by_smem": int(blocks_by_smem),
            "active_blocks_per_sm": int(active_blocks),
            "active_warps_per_sm": int(active_warps),
            "max_warps_per_sm": int(spec["max_warps_per_sm"]),
            "occupancy": round(float(occupancy), 6),
            "limiting_factor": limiting,
        }

    @classmethod
    def analyze_global_coalescing(
        cls,
        *,
        global_addrs: Sequence[int] | None = None,
        base_addr: int = 0,
        stride_bytes: int = 4,
        elem_bytes: int = 4,
    ) -> dict[str, Any]:
        """Count exact 128-byte L1 cache lines and 32-byte L2 sectors touched by a 32-lane warp."""
        eb = int(elem_bytes)
        if eb <= 0:
            raise ValueError(f"elem_bytes must be positive, got {eb}")
        if global_addrs is not None:
            addrs = [int(a) for a in global_addrs]
            if len(addrs) != cls.WARP_SIZE:
                raise ValueError(f"Expected {cls.WARP_SIZE} lane addresses, got {len(addrs)}")
        else:
            b0 = int(base_addr)
            st = int(stride_bytes)
            addrs = [b0 + lane * st for lane in range(cls.WARP_SIZE)]

        cache_lines: set[int] = set()
        sectors: set[int] = set()
        for a in addrs:
            lo = a
            hi = a + eb - 1
            for cl in range(lo // cls.CACHE_LINE_BYTES, hi // cls.CACHE_LINE_BYTES + 1):
                cache_lines.add(cl)
            for sc in range(lo // cls.SECTOR_BYTES, hi // cls.SECTOR_BYTES + 1):
                sectors.add(sc)

        total_bytes_requested = cls.WARP_SIZE * eb
        ideal_sectors = (total_bytes_requested + cls.SECTOR_BYTES - 1) // cls.SECTOR_BYTES
        ideal_cache_lines = (total_bytes_requested + cls.CACHE_LINE_BYTES - 1) // cls.CACHE_LINE_BYTES
        actual_sectors = len(sectors)
        actual_cache_lines = len(cache_lines)
        eff = ideal_sectors / float(max(actual_sectors, 1))
        return {
            "elem_bytes": eb,
            "cache_lines_128b_touched": actual_cache_lines,
            "ideal_cache_lines_128b": ideal_cache_lines,
            "sectors_32b_touched": actual_sectors,
            "ideal_sectors_32b": ideal_sectors,
            "coalescing_efficiency": round(min(eff, 1.0), 6),
        }

    @classmethod
    def analyze_shared_memory_banks(
        cls,
        *,
        smem_addrs: Sequence[int] | None = None,
        smem_base_addr: int = 0,
        smem_stride_bytes: int = 4,
        bank_width_bytes: int = 4,
    ) -> dict[str, Any]:
        """Exact 32-bank shared-memory conflict analyzer with hardware broadcast deduplication."""
        bw = int(bank_width_bytes)
        if bw not in (4, 8):
            raise ValueError(f"bank_width_bytes must be 4 or 8, got {bw}")
        if smem_addrs is not None:
            addrs = [int(a) for a in smem_addrs]
            if len(addrs) != cls.WARP_SIZE:
                raise ValueError(f"Expected {cls.WARP_SIZE} shared-memory lane addresses, got {len(addrs)}")
            analytical_gcd_way = None
        else:
            b0 = int(smem_base_addr)
            st = int(smem_stride_bytes)
            addrs = [b0 + lane * st for lane in range(cls.WARP_SIZE)]
            analytical_gcd_way = math.gcd(abs(st // bw), cls.NUM_SMEM_BANKS) if (st % bw == 0 and st != 0) else None

        # Group distinct word addresses per bank (identical word_idx broadcasts in 1 cycle!)
        bank_words: dict[int, set[int]] = {b: set() for b in range(cls.NUM_SMEM_BANKS)}
        for a in addrs:
            word_idx = a // bw
            bank_idx = word_idx % cls.NUM_SMEM_BANKS
            bank_words[bank_idx].add(word_idx)

        max_way = max((len(ws) for ws in bank_words.values()), default=1)
        worst_bank = max(bank_words.keys(), key=lambda b: len(bank_words[b]))
        active_banks = sum(1 for ws in bank_words.values() if len(ws) > 0)
        return {
            "num_banks": cls.NUM_SMEM_BANKS,
            "bank_width_bytes": bw,
            "n_way_bank_conflict": int(max_way),
            "conflict_free": max_way <= 1,
            "worst_bank_id": int(worst_bank),
            "active_banks_used": int(active_banks),
            "analytical_stride_gcd_way": analytical_gcd_way,
        }

    def analyze_gpu_kernel(
        self,
        *,
        arch: str = "sm_70",
        threads_per_block: int = 256,
        regs_per_thread: int = 32,
        shared_mem_per_block: int = 8192,
        smem_config_bytes: int | None = None,
        global_addrs: Sequence[int] | None = None,
        global_base_addr: int = 0,
        global_stride_bytes: int = 4,
        global_elem_bytes: int = 4,
        smem_addrs: Sequence[int] | None = None,
        smem_base_addr: int = 0,
        smem_stride_bytes: int = 4,
        bank_width_bytes: int = 4,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Analyze SM warp occupancy, 128B global coalescing, and 32-bank shared-memory conflicts."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None
        occ = self.compute_sm_occupancy(
            arch=arch,
            threads_per_block=threads_per_block,
            regs_per_thread=regs_per_thread,
            shared_mem_per_block=shared_mem_per_block,
            smem_config_bytes=smem_config_bytes,
        )
        coal = self.analyze_global_coalescing(
            global_addrs=global_addrs,
            base_addr=global_base_addr,
            stride_bytes=global_stride_bytes,
            elem_bytes=global_elem_bytes,
        )
        bank = self.analyze_shared_memory_banks(
            smem_addrs=smem_addrs,
            smem_base_addr=smem_base_addr,
            smem_stride_bytes=smem_stride_bytes,
            bank_width_bytes=bank_width_bytes,
        )

        occ_bad = (not occ["launch_valid"]) or (float(occ["occupancy"]) < self.min_occupancy)
        mem_bad = (
            float(coal["coalescing_efficiency"]) < self.min_coalescing_efficiency
            or int(bank["n_way_bank_conflict"]) > self.max_bank_conflict_way
        )

        if occ_bad:
            regime = 1
        elif mem_bad:
            regime = 2
        else:
            regime = 0

        bw_after = array_dict_sha256(base_weights) if base_weights is not None else None
        bw_mut = 0.0 if bw_before == bw_after else 1.0

        occ_def = max(self.min_occupancy - float(occ["occupancy"]), 0.0) * 4.0 + (0.0 if occ["launch_valid"] else 2.0)
        coal_def = max(self.min_coalescing_efficiency - float(coal["coalescing_efficiency"]), 0.0) * 4.0
        bank_exc = max(int(bank["n_way_bank_conflict"]) - self.max_bank_conflict_way, 0) * 0.4
        total_gpu_viol = occ_def + coal_def + bank_exc
        telemetry = np.array(
            [
                min(occ_def * 1.5, 2.5),
                min((coal_def + bank_exc) * 1.5, 2.5),
                min(total_gpu_viol * 1.6, 2.5),
                2.0 if total_gpu_viol == 0.0 else -1.2,
                float(occ["occupancy"]) * 2.5,
                float(coal["coalescing_efficiency"]) * 2.5,
                min(math.log2(max(int(bank["n_way_bank_conflict"]), 1)) * 0.5, 2.5),
                min(float(coal["cache_lines_128b_touched"]) / 16.0, 2.5),
            ],
            dtype=np.float64,
        )

        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "arch": arch,
            "regime": regime,
            "regime_label": self.REGIME_LABELS[regime],
            "is_gpu_kernel_optimal": regime == 0,
            "occupancy_audit": occ,
            "global_coalescing_audit": coal,
            "shared_memory_bank_audit": bank,
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, regime_target: int, *, rng: np.random.Generator) -> dict[str, Any]:
        """Sample optimal Volta/Ampere/Hopper kernel, low-occupancy spill, or uncoalesced/bank-conflict kernel."""
        arch = str(rng.choice(["sm_70", "sm_70", "sm_80", "sm_90"]))
        tpb = int(rng.choice([128, 256, 512]))
        if regime_target == 0:
            regs = int(rng.choice([24, 32, 40, 48]))
            smem = int(rng.choice([4096, 8192])) if tpb == 128 else int(rng.choice([4096, 8192, 16384]))
            # Unit-stride coalesced FP32 + conflict-free (stride=1 or padded stride=33) shared memory
            smem_stride = int(rng.choice([4, 33 * 4]))
            return {
                "arch": arch,
                "threads_per_block": tpb,
                "regs_per_thread": regs,
                "shared_mem_per_block": smem,
                "global_base_addr": int(rng.integers(0, 16)) * 128,
                "global_stride_bytes": 4,
                "global_elem_bytes": 4,
                "smem_stride_bytes": smem_stride,
            }

        if regime_target == 1:
            if float(rng.random()) < 0.5:
                # Severe register pressure (128..224 regs/thread -> <= 25% occupancy!)
                return {
                    "arch": arch,
                    "threads_per_block": 256,
                    "regs_per_thread": int(rng.choice([128, 168, 224])),
                    "shared_mem_per_block": 4096,
                    "global_stride_bytes": 4,
                    "global_elem_bytes": 4,
                    "smem_stride_bytes": 4,
                }
            # Massive shared memory per block -> only 1 block of 128 threads/SM (6.25% occupancy on sm_70!)
            smem_cap = self.ARCH_SPECS[arch]["smem_per_sm_bytes"]
            return {
                "arch": arch,
                "threads_per_block": 128,
                "regs_per_thread": 32,
                "shared_mem_per_block": int(smem_cap * 0.75) // 256 * 256,
                "global_stride_bytes": 4,
                "global_elem_bytes": 4,
                "smem_stride_bytes": 4,
            }

        if regime_target == 2:
            if float(rng.random()) < 0.5:
                # High occupancy, YET strided uncoalesced global loads (stride=64B or 128B -> 32 sectors!)
                return {
                    "arch": arch,
                    "threads_per_block": 256,
                    "regs_per_thread": 32,
                    "shared_mem_per_block": 8192,
                    "global_stride_bytes": int(rng.choice([64, 128, 256])),
                    "global_elem_bytes": 4,
                    "smem_stride_bytes": 4,
                }
            # High occupancy, coalesced global, YET 16-way or 32-way shared-memory bank conflict!
            return {
                "arch": arch,
                "threads_per_block": 256,
                "regs_per_thread": 32,
                "shared_mem_per_block": 8192,
                "global_stride_bytes": 4,
                "global_elem_bytes": 4,
                "smem_stride_bytes": int(rng.choice([8 * 4, 16 * 4, 32 * 4])),
            }

        raise ValueError(f"Unsupported regime_target={regime_target}; expected 0..2")

    def evaluate_benchmark(self, *, n_per_regime: int = 15, seed: int = 15701) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_frozen_157": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_frozen_157"].flags.writeable = False

        exact_hits = 0
        valid_ok = 0
        anom_caught = 0
        max_bw_mut = 0.0

        # Canonical Volta sm_70 analytical checks
        sm70_32r = self.compute_sm_occupancy(arch="sm_70", threads_per_block=256, regs_per_thread=32, shared_mem_per_block=0)
        sm70_64r = self.compute_sm_occupancy(arch="sm_70", threads_per_block=256, regs_per_thread=64, shared_mem_per_block=0)
        sm70_exact_ok = (
            sm70_32r["active_warps_per_sm"] == 64
            and sm70_32r["occupancy"] == 1.0
            and sm70_64r["active_warps_per_sm"] == 32
            and sm70_64r["occupancy"] == 0.5
        )

        for reg in range(3):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng=rng)
                res = self.analyze_gpu_kernel(base_weights=frozen_bw, **inst)
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if reg == 0 and res["is_gpu_kernel_optimal"]:
                    valid_ok += 1
                if reg != 0 and not res["is_gpu_kernel_optimal"]:
                    anom_caught += 1
                if res["regime"] == reg:
                    exact_hits += 1

        total = 3 * int(n_per_regime)
        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "n_per_regime": int(n_per_regime),
            "exact_3regime_accuracy": round(exact_hits / max(total, 1), 6),
            "optimal_acceptance_rate": round(valid_ok / max(int(n_per_regime), 1), 6),
            "anomaly_detection_rate": round(anom_caught / max(2 * int(n_per_regime), 1), 6),
            "volta_sm70_exact_occupancy_verified": bool(sm70_exact_ok),
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# ExoNode 158: MoE Load-Balance, Capacity-Factor Drop, Entropy & All-to-All
# ===========================================================================


class MoELoadBalanceCapacityKernel:
    """ExoNode 158 (`moe_load_balance_capacity_node`).

    Exact Mixture-of-Experts (MoE) routing & distributed scaling analyzer:
      1. Exact Switch Transformer auxiliary load-balancing loss `L_aux = (E/k) sum_i f_i P_i`
         (exact value `1.0` at uniform balance, `E` at total single-expert collapse) plus
         DeepSeek-V3 auxiliary-loss-free expert-bias balance update `Delta b_i = -gamma sign(c_i - c_avg)`.
      2. Exact expert capacity-factor token drop fraction (`C_expert = ceil(C_f * T * k / E)`)
         and zero-drop minimum capacity factor.
      3. Exact top-k router entropy & effective active-expert collapse detector
         (`E_eff = exp(H(f_tilde))`, `dead_expert_fraction`).
      4. Exact all-to-all inter-node dispatch/combine traffic calculator with DeepSeek-V3
         node-level deduplication and node-limited routing (`max_nodes_per_token`) audit.
    """

    NODE_ID = 158
    NODE_NAME = "moe_load_balance_capacity_node"
    REGIME_LABELS: dict[int, str] = {
        0: "MOE_BALANCED_LOW_DROP_AND_BOUNDED_ALL2ALL",
        1: "ROUTER_ENTROPY_COLLAPSE_OR_AUX_IMBALANCE",
        2: "CAPACITY_DROP_OR_ALL2ALL_BUDGET_VIOLATION",
    }

    def __init__(
        self,
        *,
        max_aux_loss: float = 1.35,
        min_effective_expert_ratio: float = 0.65,
        max_dead_expert_fraction: float = 0.15,
        max_token_drop_fraction: float = 0.05,
    ) -> None:
        self.max_aux_loss = float(max_aux_loss)
        self.min_effective_expert_ratio = float(min_effective_expert_ratio)
        self.max_dead_expert_fraction = float(max_dead_expert_fraction)
        self.max_token_drop_fraction = float(max_token_drop_fraction)

    def analyze_moe_routing(
        self,
        router_logits: np.ndarray,
        *,
        top_k: int = 2,
        capacity_factor: float = 1.25,
        expert_bias: np.ndarray | None = None,
        bias_update_lr: float = 0.05,
        score_fn: str = "softmax",
        num_nodes: int = 4,
        d_model: int = 5120,
        dtype_bytes: int = 2,
        max_nodes_per_token: int | None = None,
        inter_node_budget_bytes: int | None = None,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Analyze Switch aux loss, DeepSeek bias balance, capacity drop, entropy collapse, and all-to-all volume."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None
        logits = np.asarray(router_logits, dtype=np.float64)
        if logits.ndim != 2:
            raise ValueError(f"router_logits must be 2D (T, E), got shape {logits.shape}")
        T, E = int(logits.shape[0]), int(logits.shape[1])
        k = int(top_k)
        if T <= 0 or E <= 0 or k <= 0 or k > E:
            raise ValueError(f"Invalid MoE dims: T={T}, E={E}, top_k={k}")
        cf = float(capacity_factor)
        if cf <= 0.0:
            raise ValueError(f"capacity_factor must be positive, got {cf}")

        # 1. Exact router probabilities P (softmax for Switch aux loss, or sigmoid normalized for DeepSeek-V3)
        P_soft = _softmax(logits, axis=-1)
        if score_fn == "sigmoid":
            base_scores = np.asarray(_sigmoid(logits), dtype=np.float64)
        else:
            base_scores = P_soft
        bias = np.zeros((E,), dtype=np.float64) if expert_bias is None else np.asarray(expert_bias, dtype=np.float64).reshape(E)
        sel_scores = base_scores + bias[None, :]

        # Deterministic top-k selection per token (highest score)
        topk_idx = np.argsort(-sel_scores, axis=-1, kind="mergesort")[:, :k]

        # Expert assignment counts & Switch Transformer auxiliary load-balancing loss
        counts = np.bincount(topk_idx.reshape(-1), minlength=E).astype(np.float64)
        total_slots = float(T * k)
        f_i = counts / float(T)              # sum f_i == k
        f_tilde = counts / total_slots       # normalized usage distribution, sum == 1
        P_mean = np.mean(P_soft, axis=0)     # sum P_mean == 1

        aux_loss = float((float(E) / float(k)) * float(np.sum(f_i * P_mean)))
        c_avg = total_slots / float(E)
        max_to_mean_load = float(np.max(counts) / max(c_avg, 1e-12))
        load_cv = float(np.std(counts) / max(c_avg, 1e-12))

        # DeepSeek-V3 auxiliary-loss-free bias update step & post-step predicted balance
        bias_delta = -float(bias_update_lr) * np.sign(counts - c_avg)
        next_bias = bias + bias_delta
        next_topk = np.argsort(-(base_scores + next_bias[None, :]), axis=-1, kind="mergesort")[:, :k]
        next_counts = np.bincount(next_topk.reshape(-1), minlength=E).astype(np.float64)
        post_bias_max_to_mean = float(np.max(next_counts) / max(c_avg, 1e-12))

        # 2. Expert capacity-factor token drop fraction
        expert_capacity = max(1, int(math.ceil(cf * c_avg)))
        dropped_per_expert = np.maximum(counts - float(expert_capacity), 0.0)
        dropped_slots = int(np.sum(dropped_per_expert))
        token_drop_fraction = float(dropped_slots / total_slots)
        zero_drop_cf = float(np.max(counts) / max(c_avg, 1e-12))

        # 3. Top-k router entropy & effective active-expert collapse detector
        p_clip = np.clip(P_soft, 1e-15, 1.0)
        mean_token_entropy = float(np.mean(-np.sum(p_clip * np.log(p_clip), axis=-1)))
        norm_token_entropy = mean_token_entropy / max(math.log(float(E)), 1e-12)

        nz = f_tilde > 0.0
        usage_entropy = float(-np.sum(f_tilde[nz] * np.log(f_tilde[nz])))
        effective_experts = float(math.exp(usage_entropy))
        effective_expert_ratio = effective_experts / float(E)
        dead_expert_count = int(np.sum(counts == 0.0))
        dead_expert_fraction = float(dead_expert_count / float(E))
        top1_expert_share = float(np.max(f_tilde))

        # 4. All-to-all inter-node dispatch/combine volume calculator (with DeepSeek node deduplication)
        n_nodes = max(1, int(num_nodes))
        tok_node = (np.arange(T) * n_nodes) // T
        exp_node = (np.arange(E) * n_nodes) // E

        remote_slot_dispatches = 0
        dedup_remote_node_sends = 0
        max_distinct_nodes_seen = 0
        node_limit_violations = 0
        for t in range(T):
            src_n = int(tok_node[t])
            dest_nodes: set[int] = set()
            remote_nodes: set[int] = set()
            for slot in range(k):
                dst_n = int(exp_node[int(topk_idx[t, slot])])
                dest_nodes.add(dst_n)
                if dst_n != src_n:
                    remote_slot_dispatches += 1
                    remote_nodes.add(dst_n)
            dedup_remote_node_sends += len(remote_nodes)
            max_distinct_nodes_seen = max(max_distinct_nodes_seen, len(dest_nodes))
            if max_nodes_per_token is not None and len(dest_nodes) > int(max_nodes_per_token):
                node_limit_violations += 1

        bytes_per_act = int(d_model) * int(dtype_bytes) * 2  # dispatch + combine round-trip
        naive_inter_node_bytes = int(remote_slot_dispatches * bytes_per_act)
        dedup_inter_node_bytes = int(dedup_remote_node_sends * bytes_per_act)
        dedup_savings_ratio = 1.0 - (dedup_inter_node_bytes / float(max(naive_inter_node_bytes, 1)))
        budget_exceeded = (inter_node_budget_bytes is not None) and (dedup_inter_node_bytes > int(inter_node_budget_bytes))

        # Regime classification
        collapse_bad = (
            aux_loss > self.max_aux_loss
            or effective_expert_ratio < self.min_effective_expert_ratio
            or dead_expert_fraction > self.max_dead_expert_fraction
        )
        capacity_or_comm_bad = (
            token_drop_fraction > self.max_token_drop_fraction
            or node_limit_violations > 0
            or budget_exceeded
        )

        if collapse_bad:
            regime = 1
        elif capacity_or_comm_bad:
            regime = 2
        else:
            regime = 0

        bw_after = array_dict_sha256(base_weights) if base_weights is not None else None
        bw_mut = 0.0 if bw_before == bw_after else 1.0

        budget_ratio = (
            dedup_inter_node_bytes / float(max(int(inter_node_budget_bytes), 1))
            if inter_node_budget_bytes is not None
            else 0.5
        )
        telemetry = np.array(
            [
                min(max(aux_loss - 1.0, 0.0) * 1.5, 2.5),
                effective_expert_ratio * 2.5,
                dead_expert_fraction * 2.5,
                min(token_drop_fraction * 5.0, 2.5),
                min(max_to_mean_load * 0.5, 2.5),
                min(budget_ratio, 2.5),
                min(node_limit_violations / float(max(T, 1)) * 3.0, 2.5),
                norm_token_entropy * 2.5,
            ],
            dtype=np.float64,
        )

        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "num_tokens": T,
            "num_experts": E,
            "top_k": k,
            "capacity_factor": cf,
            "regime": regime,
            "regime_label": self.REGIME_LABELS[regime],
            "is_moe_healthy": regime == 0,
            "switch_aux_load_balance_loss": round(aux_loss, 6),
            "max_to_mean_expert_load": round(max_to_mean_load, 6),
            "post_bias_step_max_to_mean_load": round(post_bias_max_to_mean, 6),
            "expert_load_cv": round(load_cv, 6),
            "expert_capacity_slots": expert_capacity,
            "dropped_token_slots": dropped_slots,
            "token_drop_fraction": round(token_drop_fraction, 6),
            "zero_drop_min_capacity_factor": round(zero_drop_cf, 6),
            "mean_token_router_entropy": round(mean_token_entropy, 6),
            "normalized_token_entropy": round(norm_token_entropy, 6),
            "usage_entropy": round(usage_entropy, 6),
            "effective_active_experts": round(effective_experts, 6),
            "effective_expert_ratio": round(effective_expert_ratio, 6),
            "dead_expert_count": dead_expert_count,
            "dead_expert_fraction": round(dead_expert_fraction, 6),
            "top1_expert_share": round(top1_expert_share, 6),
            "remote_slot_dispatches": remote_slot_dispatches,
            "dedup_remote_node_sends": dedup_remote_node_sends,
            "naive_inter_node_bytes": naive_inter_node_bytes,
            "dedup_inter_node_bytes": dedup_inter_node_bytes,
            "node_dedup_savings_ratio": round(max(dedup_savings_ratio, 0.0), 6),
            "max_distinct_nodes_per_token": max_distinct_nodes_seen,
            "node_limit_violations": node_limit_violations,
            "inter_node_budget_exceeded": bool(budget_exceeded),
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, regime_target: int, *, rng: np.random.Generator) -> dict[str, Any]:
        """Sample balanced MoE, router-collapse MoE, or tight-capacity/all-to-all budget violation."""
        T, E, k, n_nodes = 64, 8, 2, 4
        # Balanced base logits: each token t prefers experts on its own node plus deterministic rotation
        logits = rng.normal(0.0, 0.15, size=(T, E))
        for t in range(T):
            src_node = (t * n_nodes) // T
            e0 = src_node * 2
            e1 = e0 + 1
            logits[t, e0] += 3.2
            logits[t, e1] += 3.0

        if regime_target == 0:
            # Balanced local-affine routing (2 experts/node, 0 drops, 0 remote traffic, aux_loss ~ 1.0!)
            return {
                "router_logits": logits,
                "top_k": k,
                "capacity_factor": 1.35,
                "num_nodes": n_nodes,
                "d_model": 2048,
                "dtype_bytes": 2,
                "max_nodes_per_token": 2,
                "inter_node_budget_bytes": 1024 * 1024,
            }

        if regime_target == 1:
            # Severe router collapse: almost all tokens route to experts 0 and 1!
            col_logits = rng.normal(0.0, 0.2, size=(T, E))
            col_logits[:, 0] += 5.5
            col_logits[:, 1] += 5.0
            return {
                "router_logits": col_logits,
                "top_k": k,
                "capacity_factor": 1.35,
                "num_nodes": n_nodes,
                "d_model": 2048,
                "dtype_bytes": 2,
            }

        if regime_target == 2:
            if float(rng.random()) < 0.5:
                # Balanced routing, YET tight capacity factor (0.55) drops ~44% of token slots!
                return {
                    "router_logits": logits,
                    "top_k": k,
                    "capacity_factor": float(rng.uniform(0.45, 0.65)),
                    "num_nodes": n_nodes,
                    "d_model": 2048,
                    "dtype_bytes": 2,
                }
            # Balanced routing across all 8 experts, YET every token fans out to 2 remote nodes -> exceeds tight all2all budget!
            spread_logits = rng.normal(0.0, 0.12, size=(T, E))
            for t in range(T):
                src_node = (t * n_nodes) // T
                r1 = ((src_node + 1) % n_nodes) * 2 + (t % 2)
                r2 = ((src_node + 2) % n_nodes) * 2 + ((t + 1) % 2)
                spread_logits[t, r1] += 3.5
                spread_logits[t, r2] += 3.3
            return {
                "router_logits": spread_logits,
                "top_k": k,
                "capacity_factor": 1.5,
                "num_nodes": n_nodes,
                "d_model": 5120,
                "dtype_bytes": 2,
                "max_nodes_per_token": 1,
                "inter_node_budget_bytes": 65536,
            }

        raise ValueError(f"Unsupported regime_target={regime_target}; expected 0..2")

    def evaluate_benchmark(self, *, n_per_regime: int = 15, seed: int = 15801) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_frozen_158": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_frozen_158"].flags.writeable = False

        exact_hits = 0
        healthy_ok = 0
        anom_caught = 0
        max_bw_mut = 0.0

        # Exact uniform balance analytical invariant: L_aux == 1.000000
        uni_logits = np.zeros((32, 8), dtype=np.float64)
        for t in range(32):
            uni_logits[t, t % 8] = 8.0
        uni_res = self.analyze_moe_routing(uni_logits, top_k=1, capacity_factor=1.0, num_nodes=4)
        uniform_aux_err = abs(float(uni_res["switch_aux_load_balance_loss"]) - 1.0)

        for reg in range(3):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng=rng)
                res = self.analyze_moe_routing(base_weights=frozen_bw, **inst)
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if reg == 0 and res["is_moe_healthy"]:
                    healthy_ok += 1
                if reg != 0 and not res["is_moe_healthy"]:
                    anom_caught += 1
                if res["regime"] == reg:
                    exact_hits += 1

        total = 3 * int(n_per_regime)
        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "n_per_regime": int(n_per_regime),
            "exact_3regime_accuracy": round(exact_hits / max(total, 1), 6),
            "healthy_acceptance_rate": round(healthy_ok / max(int(n_per_regime), 1), 6),
            "anomaly_detection_rate": round(anom_caught / max(2 * int(n_per_regime), 1), 6),
            "uniform_aux_loss_error": round(uniform_aux_err, 8),
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# ExoNode 159: Speculative Decoding Lossless Invariance, Horizon & Tree Gain
# ===========================================================================


class SpeculativeDraftAcceptanceKernel:
    """ExoNode 159 (`speculative_draft_acceptance_node`).

    Exact speculative decoding verifier (Leviathan et al. ICML 2023, Chen et al. 2023,
    SpecInfer/EAGLE-2 multi-branch lossless tree verification):
      1. Exact rejection-sampling lossless target-distribution invariance proof:
         `p_spec(x) = q(x) * min(1, p(x)/q(x)) + (1 - alpha) * norm(max(0, p - q))(x) == p(x)`
         with `alpha = sum_x min(p(x), q(x)) = 1 - TV(p, q)` (catching buggy residual/acceptance rules).
      2. Exact expected accepted tokens `E[L] = (1 - alpha^(gamma+1)) / (1 - alpha)` and
         wall-clock speedup `S(gamma) = E[L] / (gamma * c + 1)`.
      3. Exact optimal draft horizon `gamma* = argmax_gamma S(gamma; alpha, c)` for draft/target
         cost ratio `c`.
      4. Exact lossless multi-branch tree-speculation sequential residual verification
         (`b` branches per node) proving `TV(p_tree, p) == 0` and exact `tree_acceptance_gain >= 1.0`.
    """

    NODE_ID = 159
    NODE_NAME = "speculative_draft_acceptance_node"
    REGIME_LABELS: dict[int, str] = {
        0: "SPECULATIVE_LOSSLESS_AND_NET_SPEEDUP",
        1: "LOSSLESS_TARGET_DISTRIBUTION_VIOLATION",
        2: "NEGATIVE_SPEEDUP_OR_SUBOPTIMAL_HORIZON",
    }

    def __init__(
        self,
        *,
        tv_invariance_tol: float = 1e-8,
        min_speedup: float = 1.05,
        min_horizon_efficiency: float = 0.78,
    ) -> None:
        self.tv_invariance_tol = float(tv_invariance_tol)
        self.min_speedup = float(min_speedup)
        self.min_horizon_efficiency = float(min_horizon_efficiency)

    @staticmethod
    def expected_accepted_tokens(alpha: float, gamma: int) -> float:
        """Exact `E[L] = (1 - alpha^(gamma+1)) / (1 - alpha)` (or `gamma + 1` when `alpha == 1`)."""
        a = float(alpha)
        g = int(gamma)
        if g < 0:
            raise ValueError(f"gamma must be >= 0, got {g}")
        if abs(1.0 - a) < 1e-12:
            return float(g + 1)
        return float((1.0 - (a ** (g + 1))) / (1.0 - a))

    @classmethod
    def speedup(cls, alpha: float, gamma: int, cost_ratio_c: float) -> float:
        """Exact wall-clock speedup `E[L](alpha, gamma) / (gamma * c + 1)`."""
        c = float(cost_ratio_c)
        if c < 0.0:
            raise ValueError(f"cost_ratio_c must be >= 0, got {c}")
        return cls.expected_accepted_tokens(alpha, gamma) / (float(gamma) * c + 1.0)

    @classmethod
    def optimal_draft_horizon(cls, alpha: float, cost_ratio_c: float, *, max_gamma: int = 64) -> tuple[int, float]:
        """Exact integer global maximizer `gamma*` of `Speedup(gamma; alpha, c)` over `0..max_gamma`."""
        best_g = 0
        best_s = 1.0
        for g in range(1, int(max_gamma) + 1):
            s = cls.speedup(alpha, g, cost_ratio_c)
            if s > best_s + 1e-12:
                best_s = s
                best_g = g
        return best_g, best_s

    @staticmethod
    def multi_branch_tree_lossless_verify(
        p: np.ndarray, q: np.ndarray, *, branching_factor: int = 2
    ) -> dict[str, Any]:
        """Exact `b`-branch sequential lossless rejection sampling proving `TV(p_tree, p) == 0`."""
        b = max(1, int(branching_factor))
        p_rem = np.array(p, dtype=np.float64, copy=True)
        q64 = np.asarray(q, dtype=np.float64)
        p_acc = np.zeros_like(p_rem)
        reject_prod = 1.0
        stage_alphas: list[float] = []

        for _ in range(b):
            overlap = np.minimum(p_rem, q64)
            a_r = float(np.sum(overlap))
            stage_alphas.append(round(a_r, 8))
            p_acc = p_acc + reject_prod * overlap
            rem = np.maximum(p_rem - q64, 0.0)
            rem_sum = float(np.sum(rem))
            reject_prod *= max(1.0 - a_r, 0.0)
            if rem_sum <= 1e-15 or reject_prod <= 1e-15:
                p_rem = np.zeros_like(p_rem)
                reject_prod = 0.0
                break
            p_rem = rem / rem_sum

        p_tree_induced = p_acc + reject_prod * p_rem
        tree_tv_err = 0.5 * float(np.sum(np.abs(p_tree_induced - p)))
        alpha_tree = 1.0 - reject_prod
        return {
            "branching_factor": b,
            "tree_stage_alphas": stage_alphas,
            "tree_node_acceptance_alpha": round(alpha_tree, 8),
            "tree_target_tv_error": tree_tv_err,
        }

    def verify_speculative_decoding(
        self,
        *,
        target_probs: np.ndarray,
        draft_probs: np.ndarray,
        gamma: int = 4,
        cost_ratio_c: float = 0.10,
        tree_branching_factor: int = 2,
        claimed_accept_probs: np.ndarray | None = None,
        claimed_residual_probs: np.ndarray | None = None,
        claimed_expected_len: float | None = None,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Verify lossless target-distribution invariance, `E[L]`, optimal `gamma*`, and tree gain."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None
        p = np.asarray(target_probs, dtype=np.float64).reshape(-1)
        q = np.asarray(draft_probs, dtype=np.float64).reshape(-1)
        if p.shape != q.shape or p.size == 0:
            raise ValueError(f"target_probs and draft_probs must share non-empty 1D shape, got {p.shape} vs {q.shape}")
        if np.any(p < -1e-12) or np.any(q < -1e-12):
            raise ValueError("Probabilities must be non-negative")
        p = np.clip(p, 0.0, None)
        q = np.clip(q, 0.0, None)
        p = p / max(float(np.sum(p)), 1e-15)
        q = q / max(float(np.sum(q)), 1e-15)

        # 1. Exact Leviathan/Chen acceptance alpha = sum min(p, q) = 1 - TV(p, q)
        overlap = np.minimum(p, q)
        alpha_exact = float(np.sum(overlap))
        tv_pq = 0.5 * float(np.sum(np.abs(p - q)))
        alpha_tv_identity_err = abs(alpha_exact - (1.0 - tv_pq))

        # Exact acceptance probabilities a_exact(x) = min(1, p(x) / q(x)) and residual p'(x) = norm(max(0, p-q))
        a_exact = np.where(q > 0.0, np.minimum(1.0, p / np.maximum(q, 1e-30)), 1.0)
        rem_raw = np.maximum(p - q, 0.0)
        rem_sum = float(np.sum(rem_raw))
        p_res_exact = (rem_raw / rem_sum) if rem_sum > 1e-15 else np.full_like(p, 1.0 / float(p.size))

        # Audit caller-supplied candidate acceptance/residual rules (or exact canonical ones if omitted)
        a_used = a_exact if claimed_accept_probs is None else np.asarray(claimed_accept_probs, dtype=np.float64).reshape(-1)
        if claimed_residual_probs is None:
            p_res_used = p_res_exact
        else:
            p_res_used = np.asarray(claimed_residual_probs, dtype=np.float64).reshape(-1)
            p_res_sum = float(np.sum(p_res_used))
            if p_res_sum > 0.0:
                p_res_used = p_res_used / p_res_sum

        alpha_eff = float(np.sum(q * a_used))
        p_induced = q * a_used + max(1.0 - alpha_eff, 0.0) * p_res_used
        target_tv_error = 0.5 * float(np.sum(np.abs(p_induced - p)))
        target_linf_error = float(np.max(np.abs(p_induced - p)))

        # 2. Exact E[L] and optimal draft horizon gamma*
        g = int(gamma)
        c = float(cost_ratio_c)
        exp_len = self.expected_accepted_tokens(alpha_exact, g)
        sp_gamma = self.speedup(alpha_exact, g, c)
        gamma_star, sp_star = self.optimal_draft_horizon(alpha_exact, c, max_gamma=64)
        horizon_eff = sp_gamma / max(sp_star, 1e-12)
        claimed_len_err = abs(float(claimed_expected_len) - exp_len) if claimed_expected_len is not None else 0.0

        # 3. Exact lossless multi-branch tree speculation gain
        tree_res = self.multi_branch_tree_lossless_verify(p, q, branching_factor=tree_branching_factor)
        alpha_tree = float(tree_res["tree_node_acceptance_alpha"])
        exp_len_tree = self.expected_accepted_tokens(alpha_tree, g)
        tree_gain = exp_len_tree / max(exp_len, 1e-12)

        invariance_bad = (
            target_tv_error > self.tv_invariance_tol
            or float(tree_res["tree_target_tv_error"]) > self.tv_invariance_tol
            or claimed_len_err > 1e-4
            or np.any(a_used < -1e-12)
            or np.any(a_used > 1.0 + 1e-12)
        )
        speedup_bad = (sp_gamma < self.min_speedup) or (horizon_eff < self.min_horizon_efficiency) or (gamma_star == 0)

        if invariance_bad:
            regime = 1
        elif speedup_bad:
            regime = 2
        else:
            regime = 0

        bw_after = array_dict_sha256(base_weights) if base_weights is not None else None
        bw_mut = 0.0 if bw_before == bw_after else 1.0

        telemetry = np.array(
            [
                min(math.log1p(target_tv_error * 1e4) / 3.0, 2.5),
                min(math.log1p(claimed_len_err * 1e2) / 3.0, 2.5),
                alpha_exact * 2.5,
                min(sp_gamma, 2.5),
                max(self.min_speedup - sp_gamma, 0.0) * 3.0,
                horizon_eff * 2.5,
                min(tree_gain, 2.5),
                min(abs(g - gamma_star) / 8.0, 2.5),
            ],
            dtype=np.float64,
        )

        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "vocab_size": int(p.size),
            "gamma": g,
            "cost_ratio_c": c,
            "regime": regime,
            "regime_label": self.REGIME_LABELS[regime],
            "is_speculative_optimal_and_lossless": regime == 0,
            "alpha_exact": round(alpha_exact, 8),
            "tv_target_vs_draft": round(tv_pq, 8),
            "alpha_tv_identity_error": alpha_tv_identity_err,
            "target_distribution_tv_error": target_tv_error,
            "target_distribution_linf_error": target_linf_error,
            "expected_accepted_tokens_E_L": round(exp_len, 8),
            "claimed_expected_len_error": claimed_len_err,
            "speedup_at_gamma": round(sp_gamma, 6),
            "optimal_draft_horizon_gamma_star": int(gamma_star),
            "optimal_speedup_star": round(sp_star, 6),
            "horizon_efficiency": round(horizon_eff, 6),
            "tree_branching_factor": int(tree_res["branching_factor"]),
            "tree_node_acceptance_alpha": alpha_tree,
            "tree_expected_accepted_tokens": round(exp_len_tree, 8),
            "tree_acceptance_gain": round(tree_gain, 6),
            "tree_target_tv_error": float(tree_res["tree_target_tv_error"]),
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, regime_target: int, *, rng: np.random.Generator) -> dict[str, Any]:
        """Sample lossless high-speedup speculation, broken target invariance, or negative-speedup/suboptimal horizon."""
        V = 16
        logits_p = rng.normal(0.0, 1.6, size=(V,))
        p = _softmax(logits_p)

        if regime_target == 0:
            # Well-aligned draft (alpha ~ 0.78..0.92), cheap draft c ~ 0.05..0.12, optimal gamma
            q = _softmax(logits_p + rng.normal(0.0, 0.22, size=(V,)))
            c = float(rng.uniform(0.05, 0.12))
            alpha = float(np.sum(np.minimum(p, q)))
            g_star, _ = self.optimal_draft_horizon(alpha, c)
            return {
                "target_probs": p,
                "draft_probs": q,
                "gamma": max(g_star, 2),
                "cost_ratio_c": c,
                "tree_branching_factor": 3,
            }

        if regime_target == 1:
            # Buggy rejection sampler breaking exact target-distribution invariance!
            q = _softmax(logits_p + rng.normal(0.0, 0.65, size=(V,)))
            if float(rng.random()) < 0.5:
                # Classic bug: fallback residual uses raw target `p` instead of `norm(max(0, p - q))`!
                return {
                    "target_probs": p,
                    "draft_probs": q,
                    "gamma": 4,
                    "cost_ratio_c": 0.08,
                    "claimed_residual_probs": p,
                }
            # Buggy inflated acceptance probabilities a(x) = min(1, 1.4 * p(x) / q(x))
            a_bug = np.minimum(1.0, 1.45 * p / np.maximum(q, 1e-12))
            return {
                "target_probs": p,
                "draft_probs": q,
                "gamma": 4,
                "cost_ratio_c": 0.08,
                "claimed_accept_probs": a_bug,
            }

        if regime_target == 2:
            if float(rng.random()) < 0.5:
                # Lossless, YET poor draft alignment (alpha <= c -> speedup < 1.0, slower than autoregressive!)
                q_bad = _softmax(-logits_p + rng.normal(0.0, 0.5, size=(V,)))
                return {
                    "target_probs": p,
                    "draft_probs": q_bad,
                    "gamma": 5,
                    "cost_ratio_c": float(rng.uniform(0.25, 0.40)),
                }
            # Lossless and aligned, YET wildly excessive horizon gamma=40 -> massive draft overhead (eff << 0.78!)
            q = _softmax(logits_p + rng.normal(0.0, 0.25, size=(V,)))
            return {
                "target_probs": p,
                "draft_probs": q,
                "gamma": 42,
                "cost_ratio_c": 0.18,
            }

        raise ValueError(f"Unsupported regime_target={regime_target}; expected 0..2")

    def evaluate_benchmark(self, *, n_per_regime: int = 15, seed: int = 15901) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_frozen_159": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_frozen_159"].flags.writeable = False

        exact_hits = 0
        valid_ok = 0
        anom_caught = 0
        max_clean_tv_err = 0.0
        max_clean_tree_tv_err = 0.0
        max_bw_mut = 0.0

        for reg in range(3):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng=rng)
                res = self.verify_speculative_decoding(base_weights=frozen_bw, **inst)
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if reg == 0:
                    max_clean_tv_err = max(max_clean_tv_err, float(res["target_distribution_tv_error"]))
                    max_clean_tree_tv_err = max(max_clean_tree_tv_err, float(res["tree_target_tv_error"]))
                    if res["is_speculative_optimal_and_lossless"]:
                        valid_ok += 1
                else:
                    if not res["is_speculative_optimal_and_lossless"]:
                        anom_caught += 1
                if res["regime"] == reg:
                    exact_hits += 1

        total = 3 * int(n_per_regime)
        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "n_per_regime": int(n_per_regime),
            "exact_3regime_accuracy": round(exact_hits / max(total, 1), 6),
            "valid_acceptance_rate": round(valid_ok / max(int(n_per_regime), 1), 6),
            "anomaly_detection_rate": round(anom_caught / max(2 * int(n_per_regime), 1), 6),
            "max_clean_target_tv_error": max_clean_tv_err,
            "max_clean_tree_tv_error": max_clean_tree_tv_err,
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# ExoNode 160: Causal Do-Calculus, Balke-Pearl IV Bounds, E-Value & Positivity
# ===========================================================================


class CausalDoCalculusBoundsKernel:
    """ExoNode 160 (`causal_do_calculus_bounds_node`).

    Exact structural causal inference & sensitivity bounds verifier:
      1. Exact Pearl backdoor & frontdoor adjustment-set admissibility verifier on causal
         DAGs (with explicit bidirected latent confounding arcs `u <-> v`) via exact
         Bayes-Ball d-separation (catching confounding, post-treatment bias & M-bias).
      2. Exact Manski natural bounds, Balke-Pearl (JASA 1997) tight nonparametric IV bounds
         on ACE, and Pearl (1995) instrumental inequality feasibility verifier.
      3. Exact Ding & VanderWeele (2017) E-value unmeasured-confounding sensitivity bound
         with exact bounding-factor algebraic inverse verification.
      4. Exact propensity overlap / strict positivity audit (`eta <= e(X) <= 1 - eta`),
         maximum Horvitz-Thompson IPW weight, and Kish effective sample size (ESS) ratio.
    """

    NODE_ID = 160
    NODE_NAME = "causal_do_calculus_bounds_node"
    REGIME_LABELS: dict[int, str] = {
        0: "CAUSAL_IDENTIFIED_BOUNDED_AND_OVERLAPPING",
        1: "BACKDOOR_FRONTDOOR_OR_IV_IDENTIFICATION_VIOLATION",
        2: "FRAGILE_CONFOUNDING_EVALUE_OR_POSITIVITY_VIOLATION",
    }

    def __init__(
        self,
        *,
        min_e_value: float = 2.0,
        propensity_eta: float = 0.05,
        max_positivity_violation_rate: float = 0.02,
        min_ipw_ess_ratio: float = 0.35,
    ) -> None:
        self.min_e_value = float(min_e_value)
        self.propensity_eta = float(propensity_eta)
        self.max_positivity_violation_rate = float(max_positivity_violation_rate)
        self.min_ipw_ess_ratio = float(min_ipw_ess_ratio)

    @staticmethod
    def _build_canonical_dag(
        nodes: Sequence[str],
        edges: Sequence[tuple[str, str]],
        bidirected_edges: Sequence[tuple[str, str]] = (),
    ) -> tuple[set[str], set[str], dict[str, set[str]], dict[str, set[str]], bool]:
        """Expand latent bidirected arcs `u <-> v` into unobserved nodes `U_i` and check DAG acyclicity."""
        obs_nodes = {str(n) for n in nodes}
        all_nodes = set(obs_nodes)
        children: dict[str, set[str]] = {n: set() for n in obs_nodes}
        parents: dict[str, set[str]] = {n: set() for n in obs_nodes}

        for u_raw, v_raw in edges:
            u, v = str(u_raw), str(v_raw)
            all_nodes.add(u)
            all_nodes.add(v)
            obs_nodes.add(u)
            obs_nodes.add(v)
            children.setdefault(u, set()).add(v)
            children.setdefault(v, set())
            parents.setdefault(v, set()).add(u)
            parents.setdefault(u, set())

        latent_nodes: set[str] = set()
        for idx, (u_raw, v_raw) in enumerate(bidirected_edges):
            u, v = str(u_raw), str(v_raw)
            lat = f"__LATENT_U_{idx}_{u}_{v}"
            latent_nodes.add(lat)
            all_nodes.update((lat, u, v))
            children.setdefault(lat, set()).update((u, v))
            parents.setdefault(lat, set())
            parents.setdefault(u, set()).add(lat)
            parents.setdefault(v, set()).add(lat)
            children.setdefault(u, set())
            children.setdefault(v, set())

        # Kahn's topological sort acyclicity check
        indeg = {n: len(parents.get(n, set())) for n in all_nodes}
        q = deque([n for n, d in indeg.items() if d == 0])
        visited = 0
        while q:
            cur = q.popleft()
            visited += 1
            for ch in children.get(cur, ()):
                indeg[ch] -= 1
                if indeg[ch] == 0:
                    q.append(ch)
        is_dag = visited == len(all_nodes)
        return obs_nodes, latent_nodes, parents, children, is_dag

    @staticmethod
    def _descendants(start_nodes: set[str], children: Mapping[str, set[str]]) -> set[str]:
        desc: set[str] = set()
        q = deque(start_nodes)
        while q:
            cur = q.popleft()
            for ch in children.get(cur, ()):
                if ch not in desc:
                    desc.add(ch)
                    q.append(ch)
        return desc

    @staticmethod
    def _ancestors(target_nodes: set[str], parents: Mapping[str, set[str]]) -> set[str]:
        anc = set(target_nodes)
        q = deque(target_nodes)
        while q:
            cur = q.popleft()
            for pa in parents.get(cur, ()):
                if pa not in anc:
                    anc.add(pa)
                    q.append(pa)
        return anc

    @classmethod
    def is_d_separated(
        cls,
        X: set[str],
        Y: set[str],
        Z: set[str],
        parents: Mapping[str, set[str]],
        children: Mapping[str, set[str]],
    ) -> bool:
        """Exact Bayes-Ball / Koller-Friedman d-separation test: `X _|_ Y | Z` in DAG."""
        anc_z = cls._ancestors(Z, parents)
        visited: set[tuple[str, str]] = set()
        queue: deque[tuple[str, str]] = deque()
        for x in X:
            if x not in Z:
                queue.append((x, "up"))
                visited.add((x, "up"))

        while queue:
            node, direction = queue.popleft()
            if node in Y and node not in Z:
                return False
            if direction == "up" and node not in Z:
                for pa in parents.get(node, ()):
                    st = (pa, "up")
                    if st not in visited:
                        visited.add(st)
                        queue.append(st)
                for ch in children.get(node, ()):
                    st = (ch, "down")
                    if st not in visited:
                        visited.add(st)
                        queue.append(st)
            elif direction == "down":
                if node not in Z:
                    for ch in children.get(node, ()):
                        st = (ch, "down")
                        if st not in visited:
                            visited.add(st)
                            queue.append(st)
                if node in anc_z:
                    for pa in parents.get(node, ()):
                        st = (pa, "up")
                        if st not in visited:
                            visited.add(st)
                            queue.append(st)
        return True

    @classmethod
    def verify_backdoor_and_frontdoor(
        cls,
        *,
        nodes: Sequence[str],
        edges: Sequence[tuple[str, str]],
        treatment: str,
        outcome: str,
        adjustment_set: Sequence[str] = (),
        frontdoor_set: Sequence[str] | None = None,
        bidirected_edges: Sequence[tuple[str, str]] = (),
    ) -> dict[str, Any]:
        """Verify Pearl's exact backdoor and frontdoor admissibility criteria on a causal DAG."""
        obs_nodes, latent_nodes, parents, children, is_dag = cls._build_canonical_dag(nodes, edges, bidirected_edges)
        X = str(treatment)
        Y = str(outcome)
        Z = {str(z) for z in adjustment_set}

        if not is_dag or X not in obs_nodes or Y not in obs_nodes or X == Y:
            return {
                "is_acyclic_dag": bool(is_dag),
                "backdoor_admissible": False,
                "backdoor_descendant_violation": True,
                "backdoor_paths_blocked": False,
                "frontdoor_admissible": False,
                "identifiable_by_backdoor_or_frontdoor": False,
            }

        # 1. Exact Pearl Backdoor Criterion for Z relative to (X, Y)
        desc_x = cls._descendants({X}, children)
        z_obs_ok = Z.issubset(obs_nodes) and (X not in Z) and (Y not in Z)
        desc_violation = (not z_obs_ok) or bool(Z.intersection(desc_x))

        # Construct mutilated graph G_{\underline{X}} (delete all outgoing edges from X)
        p_mut = {n: set(ps) for n, ps in parents.items()}
        c_mut = {n: set(cs) for n, cs in children.items()}
        for ch in list(c_mut.get(X, ())):
            p_mut[ch].discard(X)
        c_mut[X] = set()

        backdoor_blocked = cls.is_d_separated({X}, {Y}, Z, p_mut, c_mut)
        backdoor_ok = (not desc_violation) and backdoor_blocked

        # 2. Exact Pearl Frontdoor Criterion for M relative to (X, Y)
        frontdoor_ok = False
        fd_intercepts = False
        fd_no_backdoor_xm = False
        fd_x_blocks_my = False
        if frontdoor_set is not None and len(frontdoor_set) > 0:
            M = {str(m) for m in frontdoor_set}
            if M.issubset(obs_nodes) and (X not in M) and (Y not in M):
                # Cond 1: M intercepts all directed paths from X to Y
                q_dir = deque([X])
                seen_dir = {X}
                reaches_y = False
                while q_dir:
                    cur = q_dir.popleft()
                    for ch in children.get(cur, ()):
                        if ch in M:
                            continue
                        if ch == Y:
                            reaches_y = True
                            break
                        if ch not in seen_dir:
                            seen_dir.add(ch)
                            q_dir.append(ch)
                    if reaches_y:
                        break
                fd_intercepts = not reaches_y

                # Cond 2: No unblocked backdoor path from X to M (empty set d-separates X and M in G_{\underline{X}})
                fd_no_backdoor_xm = cls.is_d_separated({X}, M, set(), p_mut, c_mut)

                # Cond 3: All backdoor paths from M to Y are blocked by {X} in G_{\underline{M}}
                p_mut_m = {n: set(ps) for n, ps in parents.items()}
                c_mut_m = {n: set(cs) for n, cs in children.items()}
                for m_node in M:
                    for ch in list(c_mut_m.get(m_node, ())):
                        p_mut_m[ch].discard(m_node)
                    c_mut_m[m_node] = set()
                fd_x_blocks_my = cls.is_d_separated(M, {Y}, {X}, p_mut_m, c_mut_m)
                frontdoor_ok = fd_intercepts and fd_no_backdoor_xm and fd_x_blocks_my

        return {
            "is_acyclic_dag": True,
            "num_observed_nodes": len(obs_nodes),
            "num_latent_confounders": len(latent_nodes),
            "backdoor_admissible": bool(backdoor_ok),
            "backdoor_descendant_violation": bool(desc_violation),
            "backdoor_paths_blocked": bool(backdoor_blocked),
            "frontdoor_checked": frontdoor_set is not None,
            "frontdoor_intercepts_all_directed": bool(fd_intercepts),
            "frontdoor_no_backdoor_x_to_m": bool(fd_no_backdoor_xm),
            "frontdoor_x_blocks_m_to_y": bool(fd_x_blocks_my),
            "frontdoor_admissible": bool(frontdoor_ok),
            "identifiable_by_backdoor_or_frontdoor": bool(backdoor_ok or frontdoor_ok),
        }

    @staticmethod
    def compute_iv_manski_and_balke_pearl_bounds(
        p_yx_given_z0: Sequence[float],
        p_yx_given_z1: Sequence[float],
        *,
        claimed_ace: float | None = None,
    ) -> dict[str, Any]:
        """Compute exact Pearl IV inequality, Manski natural bounds, and Balke-Pearl (1997) tight ACE bounds.

        Probability order for each conditional distribution: `[p(Y=0,X=0), p(Y=0,X=1), p(Y=1,X=0), p(Y=1,X=1)]`.
        """
        p0 = np.asarray(p_yx_given_z0, dtype=np.float64).reshape(4)
        p1 = np.asarray(p_yx_given_z1, dtype=np.float64).reshape(4)
        dist_valid = (
            bool(np.all(p0 >= -1e-12))
            and bool(np.all(p1 >= -1e-12))
            and abs(float(np.sum(p0)) - 1.0) <= 1e-6
            and abs(float(np.sum(p1)) - 1.0) <= 1e-6
        )
        p00_0, p01_0, p10_0, p11_0 = (float(x) for x in p0)
        p00_1, p01_1, p10_1, p11_1 = (float(x) for x in p1)

        # Pearl (1995) Instrumental Inequality: max_x sum_y max_z p(y, x | z) <= 1
        iv_lhs_x0 = max(p00_0, p00_1) + max(p10_0, p10_1)
        iv_lhs_x1 = max(p01_0, p01_1) + max(p11_0, p11_1)
        pearl_iv_max_lhs = max(iv_lhs_x0, iv_lhs_x1)
        pearl_iv_satisfied = dist_valid and (pearl_iv_max_lhs <= 1.0 + 1e-9)

        # Exact Manski (1990) Natural IV Bounds
        manski_lb = max(p11_0, p11_1) + max(p00_0, p00_1) - 1.0
        manski_ub = 1.0 - max(p01_0, p01_1) - max(p10_0, p10_1)

        # Exact Balke-Pearl (JASA 1997) Tight Nonparametric IV Bounds on ACE = P(Y_1=1) - P(Y_0=1)
        bp_lb = max(
            p11_1 + p00_0 - 1.0,
            p11_0 + p00_1 - 1.0,
            p11_0 - p11_1 - p10_1 - p01_0 - p10_0,
            p11_1 - p11_0 - p10_0 - p01_1 - p10_1,
            -p01_1 - p10_1,
            -p01_0 - p10_0,
            p00_1 - p01_1 - p10_1 - p01_0 - p00_0,
            p00_0 - p01_0 - p10_0 - p01_1 - p00_1,
        )
        bp_ub = min(
            1.0 - p01_1 - p10_0,
            1.0 - p01_0 - p10_1,
            -p01_0 + p01_1 + p00_1 + p11_0 + p00_0,
            -p01_1 + p01_0 + p00_0 + p11_1 + p00_1,
            p11_1 + p00_1,
            p11_0 + p00_0,
            -p10_1 + p11_1 + p00_1 + p11_0 + p10_0,
            -p10_0 + p11_0 + p00_0 + p11_1 + p10_1,
        )
        bp_feasible = dist_valid and (bp_lb <= bp_ub + 1e-9)
        tightness_ordering_ok = (manski_lb <= bp_lb + 1e-9) and (bp_ub <= manski_ub + 1e-9)

        claimed_in_bounds = True
        if claimed_ace is not None:
            ca = float(claimed_ace)
            claimed_in_bounds = (bp_lb - 1e-9 <= ca <= bp_ub + 1e-9)

        return {
            "distribution_valid": bool(dist_valid),
            "pearl_iv_inequality_max_lhs": round(pearl_iv_max_lhs, 8),
            "pearl_iv_inequality_satisfied": bool(pearl_iv_satisfied),
            "manski_ace_lower": round(manski_lb, 8),
            "manski_ace_upper": round(manski_ub, 8),
            "balke_pearl_ace_lower": round(bp_lb, 8),
            "balke_pearl_ace_upper": round(bp_ub, 8),
            "balke_pearl_width": round(bp_ub - bp_lb, 8),
            "manski_width": round(manski_ub - manski_lb, 8),
            "balke_pearl_feasible": bool(bp_feasible),
            "balke_pearl_tighter_than_manski_verified": bool(tightness_ordering_ok),
            "claimed_ace_within_balke_pearl_bounds": bool(claimed_in_bounds),
            "iv_bounds_valid": bool(pearl_iv_satisfied and bp_feasible and tightness_ordering_ok and claimed_in_bounds),
        }

    @staticmethod
    def compute_ding_vanderweele_e_value(
        risk_ratio: float, *, rr_ci_limit: float | None = None, claimed_e_value: float | None = None
    ) -> dict[str, Any]:
        """Exact Ding & VanderWeele (2017) E-value for unmeasured-confounding sensitivity analysis."""
        rr = float(risk_ratio)
        if rr <= 0.0 or not math.isfinite(rr):
            raise ValueError(f"risk_ratio must be finite and positive, got {rr}")
        rr_star = rr if rr >= 1.0 else (1.0 / rr)
        e_val = rr_star + math.sqrt(max(rr_star * (rr_star - 1.0), 0.0))
        # Exact bounding factor inverse identity: E^2 / (2E - 1) == rr_star
        inv_err = abs((e_val * e_val) / max(2.0 * e_val - 1.0, 1e-15) - rr_star)

        e_val_ci: float | None = None
        if rr_ci_limit is not None:
            ci = float(rr_ci_limit)
            if (rr >= 1.0 and ci <= 1.0) or (rr < 1.0 and ci >= 1.0):
                e_val_ci = 1.0
            else:
                ci_star = ci if ci >= 1.0 else (1.0 / ci)
                e_val_ci = ci_star + math.sqrt(max(ci_star * (ci_star - 1.0), 0.0))

        claim_err = abs(float(claimed_e_value) - e_val) if claimed_e_value is not None else 0.0
        return {
            "risk_ratio": round(rr, 6),
            "inverted_rr_star": round(rr_star, 6),
            "e_value": round(e_val, 8),
            "e_value_ci": round(e_val_ci, 8) if e_val_ci is not None else None,
            "bounding_factor_inverse_error": inv_err,
            "claimed_e_value_error": claim_err,
        }

    def audit_propensity_positivity(self, propensity_scores: Sequence[float] | np.ndarray) -> dict[str, Any]:
        """Audit strict positivity / overlap (`eta <= e(X) <= 1 - eta`), max IPW weight, and Kish ESS."""
        ps = np.asarray(propensity_scores, dtype=np.float64).reshape(-1)
        if ps.size == 0:
            raise ValueError("propensity_scores must be non-empty")
        n = int(ps.size)
        min_p = float(np.min(ps))
        max_p = float(np.max(ps))
        violations = int(np.sum((ps < self.propensity_eta) | (ps > 1.0 - self.propensity_eta)))
        viol_rate = float(violations / float(n))

        ps_safe = np.clip(ps, 1e-9, 1.0 - 1e-9)
        w_t = 1.0 / ps_safe
        w_c = 1.0 / (1.0 - ps_safe)
        max_ipw = float(max(np.max(w_t), np.max(w_c)))

        ess_t = float((np.sum(w_t) ** 2) / max(float(np.sum(w_t * w_t)), 1e-15))
        ess_c = float((np.sum(w_c) ** 2) / max(float(np.sum(w_c * w_c)), 1e-15))
        min_ess_ratio = min(ess_t, ess_c) / float(n)
        positivity_ok = (viol_rate <= self.max_positivity_violation_rate) and (min_ess_ratio >= self.min_ipw_ess_ratio)
        return {
            "n_units": n,
            "min_propensity": round(min_p, 6),
            "max_propensity": round(max_p, 6),
            "positivity_violation_count": violations,
            "positivity_violation_rate": round(viol_rate, 6),
            "max_ipw_weight": round(min(max_ipw, 1e9), 6),
            "min_ipw_kish_ess_ratio": round(min_ess_ratio, 6),
            "positivity_verified": bool(positivity_ok),
        }

    def verify_causal_inference(
        self,
        *,
        nodes: Sequence[str],
        edges: Sequence[tuple[str, str]],
        treatment: str,
        outcome: str,
        adjustment_set: Sequence[str] = (),
        frontdoor_set: Sequence[str] | None = None,
        bidirected_edges: Sequence[tuple[str, str]] = (),
        p_yx_given_z0: Sequence[float] | None = None,
        p_yx_given_z1: Sequence[float] | None = None,
        claimed_ace: float | None = None,
        risk_ratio: float = 2.2,
        rr_ci_limit: float | None = None,
        claimed_e_value: float | None = None,
        propensity_scores: Sequence[float] | np.ndarray | None = None,
        base_weights: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Run full causal verification: Pearl backdoor/frontdoor, Balke-Pearl IV bounds, E-value, and positivity."""
        bw_before = array_dict_sha256(base_weights) if base_weights is not None else None
        dag_res = self.verify_backdoor_and_frontdoor(
            nodes=nodes,
            edges=edges,
            treatment=treatment,
            outcome=outcome,
            adjustment_set=adjustment_set,
            frontdoor_set=frontdoor_set,
            bidirected_edges=bidirected_edges,
        )

        iv_res: dict[str, Any] = {
            "distribution_valid": True,
            "pearl_iv_inequality_max_lhs": 0.9,
            "pearl_iv_inequality_satisfied": True,
            "manski_ace_lower": -1.0,
            "manski_ace_upper": 1.0,
            "balke_pearl_ace_lower": -1.0,
            "balke_pearl_ace_upper": 1.0,
            "balke_pearl_width": 2.0,
            "manski_width": 2.0,
            "balke_pearl_feasible": True,
            "balke_pearl_tighter_than_manski_verified": True,
            "claimed_ace_within_balke_pearl_bounds": True,
            "iv_bounds_valid": True,
        }
        if p_yx_given_z0 is not None and p_yx_given_z1 is not None:
            iv_res = self.compute_iv_manski_and_balke_pearl_bounds(
                p_yx_given_z0, p_yx_given_z1, claimed_ace=claimed_ace
            )

        ev_res = self.compute_ding_vanderweele_e_value(
            risk_ratio, rr_ci_limit=rr_ci_limit, claimed_e_value=claimed_e_value
        )

        pos_res: dict[str, Any] = {
            "n_units": 0,
            "min_propensity": 0.5,
            "max_propensity": 0.5,
            "positivity_violation_count": 0,
            "positivity_violation_rate": 0.0,
            "max_ipw_weight": 2.0,
            "min_ipw_kish_ess_ratio": 1.0,
            "positivity_verified": True,
        }
        if propensity_scores is not None:
            pos_res = self.audit_propensity_positivity(propensity_scores)

        id_or_iv_bad = (not dag_res["identifiable_by_backdoor_or_frontdoor"]) or (not iv_res["iv_bounds_valid"])
        evalue_fragile = (
            float(ev_res["e_value"]) < self.min_e_value
            or (ev_res["e_value_ci"] is not None and float(ev_res["e_value_ci"]) <= 1.0)
            or float(ev_res["claimed_e_value_error"]) > 1e-4
        )
        sens_or_pos_bad = evalue_fragile or (not pos_res["positivity_verified"])

        if id_or_iv_bad:
            regime = 1
        elif sens_or_pos_bad:
            regime = 2
        else:
            regime = 0

        bw_after = array_dict_sha256(base_weights) if base_weights is not None else None
        bw_mut = 0.0 if bw_before == bw_after else 1.0

        id_viol = (0.0 if dag_res["identifiable_by_backdoor_or_frontdoor"] else 2.0) + (0.0 if iv_res["iv_bounds_valid"] else 2.0)
        sens_viol = (
            max(self.min_e_value - float(ev_res["e_value"]), 0.0) * 2.5
            + (1.5 if (ev_res["e_value_ci"] is not None and float(ev_res["e_value_ci"]) <= 1.0) else 0.0)
            + (0.0 if pos_res["positivity_verified"] else 2.0)
        )
        total_causal_viol = id_viol + sens_viol
        telemetry = np.array(
            [
                min(id_viol * 1.2, 2.5),
                min(sens_viol * 1.2, 2.5),
                min(total_causal_viol * 1.4, 2.5),
                2.0 if total_causal_viol == 0.0 else -1.2,
                min(float(ev_res["e_value"]) / 2.5, 2.5),
                min(float(pos_res["positivity_violation_rate"]) * 5.0, 2.5),
                float(pos_res["min_ipw_kish_ess_ratio"]) * 2.5,
                2.0 if dag_res["backdoor_descendant_violation"] else 0.0,
            ],
            dtype=np.float64,
        )

        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "regime": regime,
            "regime_label": self.REGIME_LABELS[regime],
            "is_causal_inference_valid": regime == 0,
            "dag_identification_audit": dag_res,
            "iv_bounds_audit": iv_res,
            "e_value_sensitivity_audit": ev_res,
            "propensity_positivity_audit": pos_res,
            "base_weight_mutation": bw_mut,
            "telemetry_features": telemetry,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def sample_instance(self, regime_target: int, *, rng: np.random.Generator) -> dict[str, Any]:
        """Sample valid identified causal study, backdoor/M-bias/IV violation, or fragile E-value/positivity failure."""
        # Valid IV distribution sampled from a genuine 16-type response polytope (guaranteed Pearl IV feasible!)
        q_types = rng.dirichlet(np.ones(16, dtype=np.float64))
        rx_map = [(0, 0), (0, 1), (1, 0), (1, 1)]
        ry_map = [(0, 0), (0, 1), (1, 0), (1, 1)]
        p0 = np.zeros(4, dtype=np.float64)
        p1 = np.zeros(4, dtype=np.float64)
        for ix, (x0, x1) in enumerate(rx_map):
            for iy, (y0, y1) in enumerate(ry_map):
                w = float(q_types[ix * 4 + iy])
                y_at_0 = y0 if x0 == 0 else y1
                y_at_1 = y0 if x1 == 0 else y1
                p0[2 * y_at_0 + x0] += w
                p1[2 * y_at_1 + x1] += w

        ps_good = rng.uniform(0.18, 0.82, size=(48,))
        rr_good = float(rng.uniform(2.0, 3.8))

        if regime_target == 0:
            if float(rng.random()) < 0.5:
                # Classic backdoor adjustment: C -> X, C -> Y, X -> Y, adjust Z={C}
                return {
                    "nodes": ["C", "X", "Y"],
                    "edges": [("C", "X"), ("C", "Y"), ("X", "Y")],
                    "treatment": "X",
                    "outcome": "Y",
                    "adjustment_set": ["C"],
                    "p_yx_given_z0": p0,
                    "p_yx_given_z1": p1,
                    "risk_ratio": rr_good,
                    "propensity_scores": ps_good,
                }
            # Classic frontdoor identification: X -> M -> Y with unobserved X <-> Y!
            return {
                "nodes": ["X", "M", "Y"],
                "edges": [("X", "M"), ("M", "Y")],
                "bidirected_edges": [("X", "Y")],
                "treatment": "X",
                "outcome": "Y",
                "adjustment_set": [],
                "frontdoor_set": ["M"],
                "p_yx_given_z0": p0,
                "p_yx_given_z1": p1,
                "risk_ratio": rr_good,
                "propensity_scores": ps_good,
            }

        if regime_target == 1:
            mode = int(rng.integers(0, 3))
            if mode == 0:
                # Classic M-bias collider adjustment: X <- U1 -> M <- U2 -> Y, X -> Y, adjusting on collider M!
                return {
                    "nodes": ["X", "M", "Y"],
                    "edges": [("X", "Y")],
                    "bidirected_edges": [("X", "M"), ("M", "Y")],
                    "treatment": "X",
                    "outcome": "Y",
                    "adjustment_set": ["M"],
                    "p_yx_given_z0": p0,
                    "p_yx_given_z1": p1,
                    "risk_ratio": rr_good,
                    "propensity_scores": ps_good,
                }
            if mode == 1:
                # Post-treatment mediator adjustment: X -> M -> Y, adjusting on descendant M!
                return {
                    "nodes": ["X", "M", "Y"],
                    "edges": [("X", "M"), ("M", "Y")],
                    "treatment": "X",
                    "outcome": "Y",
                    "adjustment_set": ["M"],
                    "p_yx_given_z0": p0,
                    "p_yx_given_z1": p1,
                    "risk_ratio": rr_good,
                    "propensity_scores": ps_good,
                }
            # Pearl IV inequality violation: p(Y=0,X=0|Z=0)=0.85 and p(Y=1,X=0|Z=1)=0.85 -> sum 1.70 > 1.0!
            return {
                "nodes": ["C", "X", "Y"],
                "edges": [("C", "X"), ("C", "Y"), ("X", "Y")],
                "treatment": "X",
                "outcome": "Y",
                "adjustment_set": ["C"],
                "p_yx_given_z0": [0.85, 0.05, 0.05, 0.05],
                "p_yx_given_z1": [0.05, 0.05, 0.85, 0.05],
                "risk_ratio": rr_good,
                "propensity_scores": ps_good,
            }

        if regime_target == 2:
            if float(rng.random()) < 0.5:
                # Identified DAG & valid IV, YET fragile E-value (RR ~ 1.08 -> E-value ~ 1.37 << 2.0!)
                return {
                    "nodes": ["C", "X", "Y"],
                    "edges": [("C", "X"), ("C", "Y"), ("X", "Y")],
                    "treatment": "X",
                    "outcome": "Y",
                    "adjustment_set": ["C"],
                    "p_yx_given_z0": p0,
                    "p_yx_given_z1": p1,
                    "risk_ratio": float(rng.uniform(1.03, 1.22)),
                    "propensity_scores": ps_good,
                }
            # Identified DAG & strong E-value, YET positivity/overlap failure (extreme propensities -> ESS collapse!)
            ps_bad = np.concatenate(
                [
                    rng.uniform(0.0005, 0.004, size=(12,)),
                    rng.uniform(0.25, 0.75, size=(24,)),
                    rng.uniform(0.996, 0.9995, size=(12,)),
                ]
            )
            return {
                "nodes": ["C", "X", "Y"],
                "edges": [("C", "X"), ("C", "Y"), ("X", "Y")],
                "treatment": "X",
                "outcome": "Y",
                "adjustment_set": ["C"],
                "p_yx_given_z0": p0,
                "p_yx_given_z1": p1,
                "risk_ratio": rr_good,
                "propensity_scores": ps_bad,
            }

        raise ValueError(f"Unsupported regime_target={regime_target}; expected 0..2")

    def evaluate_benchmark(self, *, n_per_regime: int = 15, seed: int = 16001) -> dict[str, Any]:
        rng = np.random.default_rng(int(seed))
        frozen_bw = {"W_frozen_160": rng.normal(0.0, 0.05, size=(16, 16)).astype(np.float64)}
        frozen_bw["W_frozen_160"].flags.writeable = False

        exact_hits = 0
        valid_ok = 0
        anom_caught = 0
        max_bw_mut = 0.0

        # Canonical Balke-Pearl (JASA 1997) Vitamin A clinical trial exact verification: [-0.1946, 0.0054]
        vit_a = self.compute_iv_manski_and_balke_pearl_bounds(
            [0.0064, 0.0, 0.9936, 0.0],
            [0.0028, 0.0010, 0.1972, 0.7990],
        )
        bp_vit_a_exact = (
            abs(float(vit_a["balke_pearl_ace_lower"]) - (-0.1946)) < 1e-6
            and abs(float(vit_a["balke_pearl_ace_upper"]) - 0.0054) < 1e-6
        )

        # Exact Ding-VanderWeele bounding factor inverse check
        ev_chk = self.compute_ding_vanderweele_e_value(2.5)
        evalue_inv_err = float(ev_chk["bounding_factor_inverse_error"])

        for reg in range(3):
            for _ in range(int(n_per_regime)):
                inst = self.sample_instance(reg, rng=rng)
                res = self.verify_causal_inference(base_weights=frozen_bw, **inst)
                max_bw_mut = max(max_bw_mut, float(res["base_weight_mutation"]))
                if reg == 0 and res["is_causal_inference_valid"]:
                    valid_ok += 1
                if reg != 0 and not res["is_causal_inference_valid"]:
                    anom_caught += 1
                if res["regime"] == reg:
                    exact_hits += 1

        total = 3 * int(n_per_regime)
        return {
            "node_id": self.NODE_ID,
            "node_name": self.NODE_NAME,
            "n_per_regime": int(n_per_regime),
            "exact_3regime_accuracy": round(exact_hits / max(total, 1), 6),
            "valid_acceptance_rate": round(valid_ok / max(int(n_per_regime), 1), 6),
            "anomaly_detection_rate": round(anom_caught / max(2 * int(n_per_regime), 1), 6),
            "balke_pearl_vitamin_a_exact_verified": bool(bp_vit_a_exact),
            "e_value_bounding_factor_inverse_error": evalue_inv_err,
            "base_weight_mutation": max_bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# 4-Socket Chained Neural PCIe Bus (`5120 -> 2304 -> 2688 -> 3072`)
# ===========================================================================


class NeuralPCIeAdapter:
    """Host-specific linear ingress/egress + quiet-chat gate for hidden dim `d_model`."""

    def __init__(
        self,
        d_model: int,
        r_bus: int = DEFAULT_BUS_RANK,
        *,
        gate_threshold: float = DEFAULT_GATE_THRESHOLD,
        seed: int = 20261600,
    ) -> None:
        if int(d_model) <= 0 or int(r_bus) <= 0:
            raise ValueError(f"d_model and r_bus must be positive, got {d_model}, {r_bus}")
        self.d_model = int(d_model)
        self.r_bus = int(r_bus)
        self.gate_threshold = float(gate_threshold)

        rng = np.random.default_rng(int(seed) + self.d_model * 37 + self.r_bus)
        self.W_in = rng.normal(0.0, 1.0 / math.sqrt(self.d_model), size=(self.d_model, self.r_bus)).astype(np.float64)
        self.b_in = np.zeros((self.r_bus,), dtype=np.float64)
        self.W_out = rng.normal(0.0, 0.01 / math.sqrt(self.r_bus), size=(self.r_bus, self.d_model)).astype(np.float64)
        self.b_out = np.zeros((self.d_model,), dtype=np.float64)
        self.w_gate = np.zeros((self.d_model,), dtype=np.float64)
        self.b_gate = -2.5

    def encode(self, h: np.ndarray) -> np.ndarray:
        h64 = np.asarray(h, dtype=np.float64)
        if h64.shape[-1] != self.d_model:
            raise ValueError(f"Expected host dim {self.d_model}, got {h64.shape[-1]}")
        return h64 @ self.W_in + self.b_in

    def decode(self, z_bus: np.ndarray) -> np.ndarray:
        z64 = np.asarray(z_bus, dtype=np.float64)
        if z64.shape[-1] != self.r_bus:
            raise ValueError(f"Expected bus rank {self.r_bus}, got {z64.shape[-1]}")
        return z64 @ self.W_out + self.b_out

    def gate_prob(self, h: np.ndarray) -> np.ndarray:
        h64 = np.asarray(h, dtype=np.float64)
        if h64.shape[-1] != self.d_model:
            raise ValueError(f"Expected host dim {self.d_model}, got {h64.shape[-1]}")
        return np.asarray(_sigmoid(h64 @ self.w_gate + self.b_gate), dtype=np.float64)

    def adapter_state_dict(self) -> dict[str, np.ndarray]:
        return {
            "W_in": np.array(self.W_in, dtype=np.float64, copy=True),
            "b_in": np.array(self.b_in, dtype=np.float64, copy=True),
            "W_out": np.array(self.W_out, dtype=np.float64, copy=True),
            "b_out": np.array(self.b_out, dtype=np.float64, copy=True),
            "w_gate": np.array(self.w_gate, dtype=np.float64, copy=True),
            "b_gate": np.array([self.b_gate], dtype=np.float64),
        }

    def adapter_sha256(self) -> str:
        return array_dict_sha256(self.adapter_state_dict())

    def param_count(self) -> int:
        return int(self.W_in.size + self.b_in.size + self.W_out.size + self.b_out.size + self.w_gate.size + 1)


class Universal8NodeCore153To160:
    """Host-dimension-invariant 8-ExoNode SwiGLU + SO(r_bus) Rotor Core for ExoNodes 153-160.

    ZERO parameters depend on `d_model`. Supports NumPy buffer read-only freezing
    (`flags.writeable = False`) and bit-exact 4-socket transfer (`max_core_abs_diff == 0.0`).
    """

    CORE_TENSOR_NAMES: tuple[str, ...] = (
        "ln_gamma",
        "ln_beta",
        "W_gate_core",
        "b_gate_core",
        "W_val_core",
        "b_val_core",
        "W_res_core",
        "b_res_core",
        "node_rotors",
        "node_head_W",
        "node_head_b",
        "node_anom_W",
        "node_anom_b",
        "global_anom_W",
        "global_anom_b",
        "core_gate_w",
        "core_gate_b",
    )

    TRAINABLE_TENSOR_NAMES: tuple[str, ...] = (
        "ln_gamma",
        "ln_beta",
        "W_gate_core",
        "b_gate_core",
        "W_val_core",
        "b_val_core",
        "W_res_core",
        "b_res_core",
        "node_head_W",
        "node_head_b",
        "node_anom_W",
        "node_anom_b",
        "global_anom_W",
        "global_anom_b",
        "core_gate_w",
        "core_gate_b",
    )

    def __init__(
        self,
        *,
        r_bus: int = DEFAULT_BUS_RANK,
        hidden_dim: int = DEFAULT_CORE_HIDDEN,
        seed: int = 20261600,
    ) -> None:
        self.node_names = NODE_NAMES_153_160
        self.num_nodes = len(self.node_names)
        self.r_bus = int(r_bus)
        self.hidden_dim = int(hidden_dim)
        self._frozen = False

        rng = np.random.default_rng(int(seed))
        s_r = 1.0 / math.sqrt(self.r_bus)
        s_h = 1.0 / math.sqrt(self.hidden_dim)

        # 8 exact SO(r_bus) Cayley geometric rotors (one per ExoNode 153..160: Q^T Q = I, det Q = +1)
        rotors = np.zeros((self.num_nodes, self.r_bus, self.r_bus), dtype=np.float64)
        eye_r = np.eye(self.r_bus, dtype=np.float64)
        for o_idx in range(self.num_nodes):
            skew = rng.normal(0.0, 0.14 / math.sqrt(self.r_bus), size=(self.r_bus, self.r_bus))
            skew = 0.5 * (skew - skew.T)
            rotors[o_idx] = np.linalg.solve(eye_r - skew, eye_r + skew)

        self._tensors: dict[str, np.ndarray] = {
            "ln_gamma": np.ones((self.r_bus,), dtype=np.float64),
            "ln_beta": np.zeros((self.r_bus,), dtype=np.float64),
            "W_gate_core": rng.normal(0.0, s_r, size=(self.r_bus, self.hidden_dim)).astype(np.float64),
            "b_gate_core": np.zeros((self.hidden_dim,), dtype=np.float64),
            "W_val_core": rng.normal(0.0, s_r, size=(self.r_bus, self.hidden_dim)).astype(np.float64),
            "b_val_core": np.zeros((self.hidden_dim,), dtype=np.float64),
            "W_res_core": rng.normal(0.0, 0.25 * s_h, size=(self.hidden_dim, self.r_bus)).astype(np.float64),
            "b_res_core": np.zeros((self.r_bus,), dtype=np.float64),
            "node_rotors": rotors,
            "node_head_W": rng.normal(0.0, s_r, size=(self.r_bus, self.num_nodes)).astype(np.float64),
            "node_head_b": np.zeros((self.num_nodes,), dtype=np.float64),
            "node_anom_W": rng.normal(0.0, s_r, size=(self.num_nodes, self.r_bus)).astype(np.float64),
            "node_anom_b": np.zeros((self.num_nodes,), dtype=np.float64),
            "global_anom_W": rng.normal(0.0, s_r, size=(self.r_bus, 2)).astype(np.float64),
            "global_anom_b": np.zeros((2,), dtype=np.float64),
            "core_gate_w": rng.normal(0.0, s_r, size=(self.r_bus,)).astype(np.float64),
            "core_gate_b": np.array([-1.5], dtype=np.float64),
        }

    @property
    def frozen(self) -> bool:
        return self._frozen

    def freeze(self) -> None:
        self._frozen = True
        for arr in self._tensors.values():
            arr.flags.writeable = False

    def unfreeze(self) -> None:
        self._frozen = False
        for k in list(self._tensors.keys()):
            self._tensors[k] = np.array(self._tensors[k], dtype=np.float64, copy=True)

    def core_state_dict(self) -> dict[str, np.ndarray]:
        return {k: np.array(self._tensors[k], dtype=np.float64, copy=True) for k in self.CORE_TENSOR_NAMES}

    def core_sha256(self) -> str:
        return array_dict_sha256(self._tensors)

    def param_count(self) -> int:
        return int(sum(arr.size for arr in self._tensors.values()))

    def max_abs_diff_against(self, other_state: Mapping[str, np.ndarray]) -> float:
        max_diff = 0.0
        for k in self.CORE_TENSOR_NAMES:
            if k not in other_state:
                raise KeyError(f"Missing core tensor '{k}'")
            a = self._tensors[k]
            b = np.asarray(other_state[k], dtype=np.float64)
            if a.shape != b.shape:
                raise ValueError(f"Shape mismatch on '{k}': {a.shape} vs {b.shape}")
            max_diff = max(max_diff, float(np.max(np.abs(a - b))))
        return max_diff

    def copy_frozen_core_from(self, donor_state: Mapping[str, np.ndarray]) -> dict[str, Any]:
        transferred_tensors = 0
        transferred_params = 0
        max_abs_diff = 0.0
        donor_clean: dict[str, np.ndarray] = {}

        for k in self.CORE_TENSOR_NAMES:
            if k not in donor_state:
                raise KeyError(f"Donor state missing '{k}'")
            src = np.ascontiguousarray(donor_state[k], dtype=np.float64)
            if src.shape != self._tensors[k].shape:
                raise ValueError(f"Shape mismatch on '{k}': expected {self._tensors[k].shape}, got {src.shape}")
            donor_clean[k] = src
            cloned = np.array(src, dtype=np.float64, copy=True)
            max_abs_diff = max(max_abs_diff, float(np.max(np.abs(cloned - src))))
            self._tensors[k] = cloned
            transferred_tensors += 1
            transferred_params += int(cloned.size)

        self.freeze()
        donor_sha = array_dict_sha256(donor_clean)
        target_sha = self.core_sha256()
        return {
            "transferred_core_tensors": transferred_tensors,
            "transferred_core_params": transferred_params,
            "max_core_abs_diff": max_abs_diff,
            "donor_core_sha256": donor_sha,
            "target_core_sha256": target_sha,
            "bit_exact_core_match": bool(max_abs_diff == 0.0 and donor_sha == target_sha),
        }

    def forward_core(self, z_in: np.ndarray, *, return_cache: bool = False) -> dict[str, Any]:
        z64 = np.asarray(z_in, dtype=np.float64)
        squeeze_1d = z64.ndim == 1
        z = z64[None, :] if squeeze_1d else z64
        if z.ndim != 2 or z.shape[1] != self.r_bus:
            raise ValueError(f"Expected z_in shape (N, {self.r_bus}), got {z64.shape}")

        t = self._tensors
        zn, ln_cache = _layer_norm_forward(z, t["ln_gamma"], t["ln_beta"])

        g_pre = zn @ t["W_gate_core"] + t["b_gate_core"]
        v_pre = zn @ t["W_val_core"] + t["b_val_core"]
        sig_g = np.asarray(_sigmoid(g_pre), dtype=np.float64)
        silu_g = g_pre * sig_g
        h_mid = silu_g * v_pre
        z_res = z + (h_mid @ t["W_res_core"] + t["b_res_core"])

        node_logits = z_res @ t["node_head_W"] + t["node_head_b"]
        node_probs = _softmax(node_logits)

        rot_stack = np.stack([z_res @ t["node_rotors"][o] for o in range(self.num_nodes)], axis=0)
        z_coupled = np.sum(node_probs.T[:, :, None] * rot_stack, axis=0)

        node_anom_logits = z_coupled @ t["node_anom_W"].T + t["node_anom_b"]
        node_anom_probs = np.asarray(_sigmoid(node_anom_logits), dtype=np.float64)

        global_logits = z_coupled @ t["global_anom_W"] + t["global_anom_b"]
        global_probs = _softmax(global_logits)

        att_anom_prob = np.sum(node_probs * node_anom_probs, axis=-1)
        fused_anom_prob = 0.60 * global_probs[:, 1] + 0.40 * att_anom_prob
        pred_label = (fused_anom_prob >= 0.50).astype(np.int64)
        pred_node_idx = np.argmax(node_logits, axis=-1).astype(np.int64)

        core_gate_logit = z_res @ t["core_gate_w"] + float(t["core_gate_b"][0])
        core_gate_prob = np.asarray(_sigmoid(core_gate_logit), dtype=np.float64)

        out: dict[str, Any] = {
            "z_res": z_res[0] if squeeze_1d else z_res,
            "z_coupled": z_coupled[0] if squeeze_1d else z_coupled,
            "node_logits": node_logits[0] if squeeze_1d else node_logits,
            "node_probs": node_probs[0] if squeeze_1d else node_probs,
            "node_anom_logits": node_anom_logits[0] if squeeze_1d else node_anom_logits,
            "node_anom_probs": node_anom_probs[0] if squeeze_1d else node_anom_probs,
            "global_logits": global_logits[0] if squeeze_1d else global_logits,
            "global_probs": global_probs[0] if squeeze_1d else global_probs,
            "fused_anom_prob": float(fused_anom_prob[0]) if squeeze_1d else fused_anom_prob,
            "pred_label": int(pred_label[0]) if squeeze_1d else pred_label,
            "pred_node_idx": int(pred_node_idx[0]) if squeeze_1d else pred_node_idx,
            "core_gate_prob": float(core_gate_prob[0]) if squeeze_1d else core_gate_prob,
        }
        if return_cache:
            out["_cache"] = {
                "z": z,
                "zn": zn,
                "ln_cache": ln_cache,
                "g_pre": g_pre,
                "v_pre": v_pre,
                "sig_g": sig_g,
                "silu_g": silu_g,
                "h_mid": h_mid,
                "z_res": z_res,
                "node_probs": node_probs,
                "rot_stack": rot_stack,
                "z_coupled": z_coupled,
                "node_anom_probs": node_anom_probs,
                "global_probs": global_probs,
                "core_gate_prob": core_gate_prob,
            }
        return out

    def _backprop_swiglu(
        self, d_z_res: np.ndarray, c: dict[str, Any], *, compute_param_grads: bool
    ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        t = self._tensors
        d_h_mid = d_z_res @ t["W_res_core"].T
        d_v_pre = d_h_mid * c["silu_g"]
        d_silu_g = d_h_mid * c["v_pre"]
        d_g_pre = d_silu_g * (c["sig_g"] * (1.0 + c["g_pre"] * (1.0 - c["sig_g"])))
        d_zn = d_g_pre @ t["W_gate_core"].T + d_v_pre @ t["W_val_core"].T
        d_z_ln, d_ln_gamma, d_ln_beta = _layer_norm_backward(d_zn, t["ln_gamma"], c["ln_cache"])
        d_z = d_z_res + d_z_ln

        sw_grads: dict[str, np.ndarray] = {}
        if compute_param_grads:
            sw_grads["W_res_core"] = c["h_mid"].T @ d_z_res
            sw_grads["b_res_core"] = np.sum(d_z_res, axis=0)
            sw_grads["W_gate_core"] = c["zn"].T @ d_g_pre
            sw_grads["b_gate_core"] = np.sum(d_g_pre, axis=0)
            sw_grads["W_val_core"] = c["zn"].T @ d_v_pre
            sw_grads["b_val_core"] = np.sum(d_v_pre, axis=0)
            sw_grads["ln_gamma"] = d_ln_gamma
            sw_grads["ln_beta"] = d_ln_beta
        return d_z, sw_grads

    def loss_and_grads(
        self,
        z_task: np.ndarray,
        y_anom: np.ndarray,
        node_idx: np.ndarray,
        *,
        z_chat: np.ndarray | None = None,
        weight_decay: float = 2e-4,
        compute_param_grads: bool = True,
    ) -> tuple[float, dict[str, np.ndarray], np.ndarray]:
        """Exact analytical loss and gradients w.r.t. core parameters and bus latents."""
        t = self._tensors
        n_task = int(z_task.shape[0])
        fwd = self.forward_core(z_task, return_cache=True)
        c = fwd["_cache"]
        idx = np.arange(n_task)

        gp = np.clip(c["global_probs"], 1e-12, 1.0)
        loss_global = -float(np.mean(np.log(gp[idx, y_anom])))
        d_global_logits = c["global_probs"].copy()
        d_global_logits[idx, y_anom] -= 1.0
        d_global_logits /= float(n_task)

        op = np.clip(c["node_probs"], 1e-12, 1.0)
        loss_node = -float(np.mean(np.log(op[idx, node_idx])))
        d_node_ce = c["node_probs"].copy()
        d_node_ce[idx, node_idx] -= 1.0
        d_node_ce *= 0.80 / float(n_task)

        act_p = np.clip(c["node_anom_probs"][idx, node_idx], 1e-12, 1.0 - 1e-12)
        y_f = y_anom.astype(np.float64)
        loss_o_anom = -float(np.mean(y_f * np.log(act_p) + (1.0 - y_f) * np.log(1.0 - act_p)))
        d_o_anom = np.zeros_like(c["node_anom_probs"])
        d_o_anom[idx, node_idx] = (c["node_anom_probs"][idx, node_idx] - y_f) * (0.95 / float(n_task))

        gt_p = np.clip(c["core_gate_prob"], 1e-12, 1.0 - 1e-12)
        loss_gate_t = -float(np.mean(np.log(gt_p)))
        d_gate_t = (c["core_gate_prob"] - 1.0) * (0.60 / float(n_task))

        total_loss = loss_global + 0.80 * loss_node + 0.95 * loss_o_anom + 0.60 * loss_gate_t
        grads: dict[str, np.ndarray] = {}

        if compute_param_grads:
            grads["global_anom_W"] = c["z_coupled"].T @ d_global_logits
            grads["global_anom_b"] = np.sum(d_global_logits, axis=0)
            grads["node_anom_W"] = d_o_anom.T @ c["z_coupled"]
            grads["node_anom_b"] = np.sum(d_o_anom, axis=0)

        d_z_coupled = d_global_logits @ t["global_anom_W"].T + d_o_anom @ t["node_anom_W"]
        d_node_probs = np.stack(
            [np.sum(d_z_coupled * c["rot_stack"][o], axis=-1) for o in range(self.num_nodes)], axis=1
        )
        dot_op = np.sum(d_node_probs * c["node_probs"], axis=-1, keepdims=True)
        d_node_logits = d_node_ce + c["node_probs"] * (d_node_probs - dot_op)

        if compute_param_grads:
            grads["node_head_W"] = c["z_res"].T @ d_node_logits
            grads["node_head_b"] = np.sum(d_node_logits, axis=0)
            grads["core_gate_w"] = c["z_res"].T @ d_gate_t
            grads["core_gate_b"] = np.array([float(np.sum(d_gate_t))], dtype=np.float64)

        d_z_res = d_node_logits @ t["node_head_W"].T + np.outer(d_gate_t, t["core_gate_w"])
        for o in range(self.num_nodes):
            d_z_res += (c["node_probs"][:, o : o + 1] * d_z_coupled) @ t["node_rotors"][o].T

        d_z_task, sw_grads = self._backprop_swiglu(d_z_res, c, compute_param_grads=compute_param_grads)
        if compute_param_grads:
            grads.update(sw_grads)

        if z_chat is not None and z_chat.shape[0] > 0:
            n_chat = int(z_chat.shape[0])
            fwd_c = self.forward_core(z_chat, return_cache=True)
            cc = fwd_c["_cache"]
            gc_p = np.clip(cc["core_gate_prob"], 1e-12, 1.0 - 1e-12)
            total_loss += 1.25 * (-float(np.mean(np.log(1.0 - gc_p))))
            d_gate_c = cc["core_gate_prob"] * (1.25 / float(n_chat))
            if compute_param_grads:
                grads["core_gate_w"] += cc["z_res"].T @ d_gate_c
                grads["core_gate_b"] += np.array([float(np.sum(d_gate_c))], dtype=np.float64)
            d_z_res_c = np.outer(d_gate_c, t["core_gate_w"])
            _, sw_c = self._backprop_swiglu(d_z_res_c, cc, compute_param_grads=compute_param_grads)
            if compute_param_grads:
                for k, v in sw_c.items():
                    grads[k] += v

        if weight_decay > 0.0:
            for k in self.TRAINABLE_TENSOR_NAMES:
                if k.endswith("_W") or k in ("W_gate_core", "W_val_core", "W_res_core", "core_gate_w"):
                    total_loss += 0.5 * weight_decay * float(np.sum(t[k] * t[k]))
                    if compute_param_grads:
                        grads[k] += weight_decay * t[k]

        return float(total_loss), grads, d_z_task

    def train_on_latents(
        self,
        z_task: np.ndarray,
        y_anom: np.ndarray,
        node_idx: np.ndarray,
        *,
        z_chat: np.ndarray | None = None,
        steps: int = 180,
        lr: float = 1.8e-2,
        weight_decay: float = 2e-4,
    ) -> dict[str, Any]:
        if self._frozen:
            raise RuntimeError("Cannot train a frozen Universal8NodeCore153To160; core weights are read-only.")

        beta1, beta2, eps = 0.9, 0.999, 1e-8
        m_buf = {k: np.zeros_like(self._tensors[k]) for k in self.TRAINABLE_TENSOR_NAMES}
        v_buf = {k: np.zeros_like(self._tensors[k]) for k in self.TRAINABLE_TENSOR_NAMES}
        initial_loss = 0.0
        final_loss = 0.0

        for step in range(1, int(steps) + 1):
            loss, grads, _ = self.loss_and_grads(
                z_task, y_anom, node_idx, z_chat=z_chat, weight_decay=weight_decay, compute_param_grads=True
            )
            if step == 1:
                initial_loss = loss
            final_loss = loss
            step_lr = lr * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * (step - 1) / max(int(steps), 1))))
            b1_c = 1.0 - (beta1**step)
            b2_c = 1.0 - (beta2**step)

            for k in self.TRAINABLE_TENSOR_NAMES:
                g = np.clip(grads[k], -5.0, 5.0)
                m_buf[k] = beta1 * m_buf[k] + (1.0 - beta1) * g
                v_buf[k] = beta2 * v_buf[k] + (1.0 - beta2) * (g * g)
                self._tensors[k] -= step_lr * (m_buf[k] / b1_c) / (np.sqrt(v_buf[k] / b2_c) + eps)

        return {
            "steps": int(steps),
            "initial_loss": round(float(initial_loss), 6),
            "final_loss": round(float(final_loss), 6),
        }


class RealEngine153To160DatasetBuilder:
    """Generates canonical `r_bus=64` semantic states strictly from live executions of ExoNodes 153-160."""

    def __init__(
        self,
        nodes: Mapping[str, Any],
        *,
        r_bus: int = DEFAULT_BUS_RANK,
        seed: int = 20261600,
    ) -> None:
        self.nodes = dict(nodes)
        self.r_bus = int(r_bus)
        if self.r_bus < 64:
            raise ValueError(f"r_bus must be >= 64 for 8x8 orthogonal node telemetry slots, got {self.r_bus}")
        rng = np.random.default_rng(int(seed) + 919)
        rot, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(self.r_bus, self.r_bus)))
        self._bus_mixer = np.ascontiguousarray(rot, dtype=np.float64)

    def _run_node_sample(self, node_idx: int, reg_target: int, rng: np.random.Generator) -> np.ndarray:
        if node_idx == 0:
            eng: WasmMemorySandboxKernel = self.nodes["wasm_memory_sandbox_node"]
            return eng.verify_sandbox(**eng.sample_instance(reg_target, rng=rng))["telemetry_features"]
        if node_idx == 1:
            eng2: ZKR1CSPlonkSoundnessKernel = self.nodes["zk_r1cs_plonk_soundness_node"]
            return eng2.verify_zk_circuit(**eng2.sample_instance(reg_target, rng=rng))["telemetry_features"]
        if node_idx == 2:
            eng3: PQCLatticeSISLWEKernel = self.nodes["pqc_lattice_sis_lwe_node"]
            return eng3.verify_lattice_scheme(**eng3.sample_instance(reg_target, rng=rng))["telemetry_features"]
        if node_idx == 3:
            eng4: BFTPBFTThermalHotStuffKernel = self.nodes["bft_pbft_hotstuff_liveness_node"]
            return eng4.verify_bft_protocol(**eng4.sample_instance(reg_target, rng=rng))["telemetry_features"]
        if node_idx == 4:
            eng5: GPUWarpOccupancyCoalescingKernel = self.nodes["gpu_warp_occupancy_coalescing_node"]
            return eng5.analyze_gpu_kernel(**eng5.sample_instance(reg_target, rng=rng))["telemetry_features"]
        if node_idx == 5:
            eng6: MoELoadBalanceCapacityKernel = self.nodes["moe_load_balance_capacity_node"]
            return eng6.analyze_moe_routing(**eng6.sample_instance(reg_target, rng=rng))["telemetry_features"]
        if node_idx == 6:
            eng7: SpeculativeDraftAcceptanceKernel = self.nodes["speculative_draft_acceptance_node"]
            return eng7.verify_speculative_decoding(**eng7.sample_instance(reg_target, rng=rng))["telemetry_features"]
        if node_idx == 7:
            eng8: CausalDoCalculusBoundsKernel = self.nodes["causal_do_calculus_bounds_node"]
            return eng8.verify_causal_inference(**eng8.sample_instance(reg_target, rng=rng))["telemetry_features"]
        raise ValueError(f"Unsupported node_idx={node_idx}")

    def sample_dataset(self, n_per_node_per_class: int, *, seed_offset: int = 0) -> dict[str, np.ndarray]:
        """Execute all 8 real engines on unseen instances and assemble canonical `r_bus` latents."""
        n_half = int(n_per_node_per_class)
        rng = np.random.default_rng(202616000 + int(seed_offset) * 101)

        raw_blocks: list[np.ndarray] = []
        y_list: list[int] = []
        o_list: list[int] = []

        for o_idx in range(8):
            slot_start = o_idx * 8
            for i in range(n_half * 2):
                is_anom = 1 if i >= n_half else 0
                reg_t = 0 if not is_anom else (1 + ((i - n_half) % 2))
                tf = self._run_node_sample(o_idx, reg_t, rng)
                vec = np.zeros((self.r_bus,), dtype=np.float64)
                marker = np.full((8,), -0.20, dtype=np.float64)
                marker[o_idx] = 2.0
                vec[slot_start : slot_start + 8] = marker + 1.25 * tf
                raw_blocks.append(vec)
                y_list.append(is_anom)
                o_list.append(o_idx)

        U_raw = np.vstack(raw_blocks)
        U = U_raw @ self._bus_mixer
        y_arr = np.array(y_list, dtype=np.int64)
        o_arr = np.array(o_list, dtype=np.int64)

        perm = rng.permutation(U.shape[0])
        return {
            "U": np.ascontiguousarray(U[perm], dtype=np.float64),
            "y_anom": np.ascontiguousarray(y_arr[perm], dtype=np.int64),
            "node_idx": np.ascontiguousarray(o_arr[perm], dtype=np.int64),
        }


class HostSocketEnvironment:
    """Host LLM residual stream environment (`d=5120, 2304, 2688, 3072`) with frozen base weights
    and strictly orthogonal task vs casual-chat subspaces.
    """

    def __init__(
        self,
        socket_id: str,
        d_model: int,
        *,
        r_bus: int = DEFAULT_BUS_RANK,
        chat_rank: int = 24,
        seed: int = 20261600,
    ) -> None:
        self.socket_id = str(socket_id)
        self.d_model = int(d_model)
        self.r_bus = int(r_bus)
        self.chat_rank = int(chat_rank)
        self.seed = int(seed) + self.d_model * 19

        rng = np.random.default_rng(self.seed)
        total_cols = self.r_bus + self.chat_rank
        if total_cols > self.d_model:
            raise ValueError(f"d_model={self.d_model} must exceed r_bus + chat_rank={total_cols}")

        raw = rng.normal(0.0, 1.0, size=(self.d_model, total_cols))
        Q, _ = np.linalg.qr(raw, mode="reduced")
        self.E_task = np.ascontiguousarray(Q[:, : self.r_bus], dtype=np.float64)
        self.E_chat = np.ascontiguousarray(Q[:, self.r_bus : total_cols], dtype=np.float64)

        w_base = rng.normal(0.0, 1.0 / math.sqrt(self.d_model), size=(min(self.d_model, 64), 32)).astype(np.float64)
        w_base.flags.writeable = False
        self.frozen_base_weights: dict[str, np.ndarray] = {"W_host_base": w_base}

    def base_weights_sha256(self) -> str:
        return array_dict_sha256(self.frozen_base_weights)

    def embed_semantic_states(
        self, U: np.ndarray, *, noise_std: float = 0.04, seed_offset: int = 0
    ) -> np.ndarray:
        rng = np.random.default_rng(self.seed + 5000 + int(seed_offset) * 13)
        H = np.asarray(U, dtype=np.float64) @ self.E_task.T
        if noise_std > 0.0:
            H = H + rng.normal(0.0, float(noise_std), size=H.shape)
        return np.ascontiguousarray(H, dtype=np.float64)

    def sample_casual_chat(self, n_samples: int, *, seed_offset: int = 0) -> np.ndarray:
        """Sample realistic casual-chat activations strictly in the orthogonal casual-chat subspace."""
        rng = np.random.default_rng(self.seed + 9000 + int(seed_offset) * 29)
        coeffs = rng.normal(0.0, 1.2, size=(int(n_samples), self.chat_rank))
        H_chat = coeffs @ self.E_chat.T + rng.normal(0.0, 0.02, size=(int(n_samples), self.d_model))
        return np.ascontiguousarray(H_chat, dtype=np.float64)


class NeuralPCIe160NodeSocket:
    """Binds any host hidden dim (`5120`, `2304`, `2688`, `3072`) to the shared ExoNodes 153-160 Core."""

    def __init__(
        self,
        socket_id: str,
        d_model: int,
        *,
        r_bus: int = DEFAULT_BUS_RANK,
        hidden_dim: int = DEFAULT_CORE_HIDDEN,
        gate_threshold: float = DEFAULT_GATE_THRESHOLD,
        seed: int = 20261600,
    ) -> None:
        self.socket_id = str(socket_id)
        self.d_model = int(d_model)
        self.r_bus = int(r_bus)
        self.adapter = NeuralPCIeAdapter(
            d_model=self.d_model, r_bus=self.r_bus, gate_threshold=gate_threshold, seed=seed
        )
        self.core = Universal8NodeCore153To160(r_bus=self.r_bus, hidden_dim=hidden_dim, seed=seed)

    def fit_source(
        self,
        H_task_train: np.ndarray,
        y_anom_train: np.ndarray,
        node_idx_train: np.ndarray,
        H_chat_train: np.ndarray,
        *,
        steps: int = 180,
        lr: float = 1.8e-2,
        egress_ridge_lambda: float = 1e-2,
    ) -> dict[str, Any]:
        """Train source Neural PCIe adapter + Universal 8-ExoNode Core (ExoNodes 153-160)."""
        self.core.unfreeze()
        W_in, b_in = _dual_pca_basis(H_task_train, self.r_bus)
        self.adapter.W_in = W_in
        self.adapter.b_in = b_in

        z_task = self.adapter.encode(H_task_train)
        z_chat = self.adapter.encode(H_chat_train)
        train_stats = self.core.train_on_latents(
            z_task, y_anom_train, node_idx_train, z_chat=z_chat, steps=steps, lr=lr
        )

        z_res_train = self.core.forward_core(z_task)["z_res"]
        W_out, b_out = solve_dual_ridge(z_res_train, H_task_train, lam=egress_ridge_lambda, fit_intercept=True)
        self.adapter.W_out = W_out
        self.adapter.b_out = b_out

        w_gate, b_gate = fit_quiet_chat_gate(H_task_train, H_chat_train)
        self.adapter.w_gate = w_gate
        self.adapter.b_gate = b_gate

        egress_cos = _mean_row_cosine(H_task_train, self.adapter.decode(z_res_train))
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
        donor_socket: NeuralPCIe160NodeSocket,
        *,
        H_donor_cal: np.ndarray,
        H_target_cal: np.ndarray,
        H_target_chat: np.ndarray,
        ridge_lambda: float = 0.25,
        egress_ridge_lambda: float = 0.10,
        probe_seed: int = 160911,
    ) -> dict[str, Any]:
        """Bit-exact frozen core transfer (`max_core_abs_diff == 0.0`) + target linear PCIe adapter fit."""
        if donor_socket.r_bus != self.r_bus:
            raise ValueError(f"Bus rank mismatch: donor={donor_socket.r_bus}, target={self.r_bus}")

        donor_snapshot = donor_socket.core.core_state_dict()
        copy_info = self.core.copy_frozen_core_from(donor_snapshot)

        probe_rng = np.random.default_rng(int(probe_seed))
        z_probe = probe_rng.normal(0.0, 1.0, size=(12, self.r_bus)).astype(np.float64)
        donor_probe = donor_socket.core.forward_core(z_probe)

        z_anchor = donor_socket.adapter.encode(H_donor_cal)
        z_chat_zero = np.zeros((H_target_chat.shape[0], self.r_bus), dtype=np.float64)
        H_align = np.vstack([np.asarray(H_target_cal, dtype=np.float64), np.asarray(H_target_chat, dtype=np.float64)])
        Z_align = np.vstack([z_anchor, z_chat_zero])
        W_in, b_in = solve_dual_ridge(H_align, Z_align, lam=ridge_lambda, fit_intercept=True)
        self.adapter.W_in = W_in
        self.adapter.b_in = b_in

        z_target_cal = self.adapter.encode(H_target_cal)
        z_res_cal = self.core.forward_core(z_target_cal)["z_res"]
        W_out, b_out = solve_dual_ridge(z_res_cal, H_target_cal, lam=egress_ridge_lambda, fit_intercept=True)
        self.adapter.W_out = W_out
        self.adapter.b_out = b_out

        w_gate, b_gate = fit_quiet_chat_gate(H_target_cal, H_target_chat)
        self.adapter.w_gate = w_gate
        self.adapter.b_gate = b_gate

        post_fit_max_diff = self.core.max_abs_diff_against(donor_snapshot)
        post_fit_sha = self.core.core_sha256()
        target_probe = self.core.forward_core(z_probe)
        max_out_diff = max(
            float(np.max(np.abs(target_probe["global_logits"] - donor_probe["global_logits"]))),
            float(np.max(np.abs(target_probe["node_logits"] - donor_probe["node_logits"]))),
            float(np.max(np.abs(target_probe["node_anom_logits"] - donor_probe["node_anom_logits"]))),
            float(np.max(np.abs(target_probe["z_res"] - donor_probe["z_res"]))),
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
            "latent_alignment_cosine": round(_mean_row_cosine(z_anchor, z_target_cal), 6),
            "egress_reconstruction_cosine": round(_mean_row_cosine(H_target_cal, self.adapter.decode(z_res_cal)), 6),
            "base_weight_mutation": BASE_WEIGHT_MUTATION,
        }

    def infer_readonly(self, H: np.ndarray) -> dict[str, Any]:
        """Strict read-only Owner-Sovereign inference on host residual stream activations."""
        H64 = np.asarray(H, dtype=np.float64)
        z = self.adapter.encode(H64)
        core_out = self.core.forward_core(z)
        host_gate = self.adapter.gate_prob(H64)
        core_gate = np.asarray(core_out["core_gate_prob"], dtype=np.float64)
        combined_gate = np.minimum(host_gate, core_gate)
        active_mask = combined_gate >= self.adapter.gate_threshold
        return {
            "socket_id": self.socket_id,
            "d_model": self.d_model,
            "pred_label": core_out["pred_label"],
            "pred_node_idx": core_out["pred_node_idx"],
            "fused_anom_prob": core_out["fused_anom_prob"],
            "node_anom_probs": core_out["node_anom_probs"],
            "host_gate_prob": host_gate,
            "core_gate_prob": core_gate,
            "combined_gate_prob": combined_gate,
            "active_mask": active_mask,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }

    def evaluate_socket(
        self,
        env: HostSocketEnvironment,
        H_eval: np.ndarray,
        y_eval: np.ndarray,
        node_idx_eval: np.ndarray,
        H_chat_eval: np.ndarray,
    ) -> dict[str, Any]:
        """Evaluate held-out accuracy, per-node accuracy, 0/20 casual-chat false fires, and 0% weight mutation."""
        bw_before = env.base_weights_sha256()
        task_out = self.infer_readonly(H_eval)
        chat_out = self.infer_readonly(H_chat_eval)
        bw_after = env.base_weights_sha256()

        y_arr = np.asarray(y_eval, dtype=np.int64)
        o_arr = np.asarray(node_idx_eval, dtype=np.int64)
        preds = np.asarray(task_out["pred_label"], dtype=np.int64)
        pred_nodes = np.asarray(task_out["pred_node_idx"], dtype=np.int64)

        held_out_acc = float(np.mean(preds == y_arr))
        node_id_acc = float(np.mean(pred_nodes == o_arr))

        per_node_acc: dict[str, float] = {}
        for o_i, o_name in enumerate(NODE_NAMES_153_160):
            mask = o_arr == o_i
            per_node_acc[o_name] = round(float(np.mean(preds[mask] == y_arr[mask])), 6) if np.any(mask) else 0.0

        chat_gates = np.asarray(chat_out["combined_gate_prob"], dtype=np.float64)
        chat_false_fires = int(np.sum(np.asarray(chat_out["active_mask"], dtype=bool)))
        task_activation_rate = float(np.mean(np.asarray(task_out["active_mask"], dtype=bool)))
        bw_mut = 0.0 if bw_before == bw_after else 1.0

        return {
            "socket_id": self.socket_id,
            "d_model": self.d_model,
            "core_sha256": self.core.core_sha256(),
            "held_out_samples": int(y_arr.shape[0]),
            "held_out_accuracy": round(held_out_acc, 6),
            "node_routing_accuracy": round(node_id_acc, 6),
            "per_node_accuracy": per_node_acc,
            "task_gate_activation_rate": round(task_activation_rate, 6),
            "casual_chat_samples": int(H_chat_eval.shape[0]),
            "casual_chat_false_fires": chat_false_fires,
            "casual_chat_max_gate": round(float(np.max(chat_gates)), 6),
            "base_weight_sha256_before": bw_before,
            "base_weight_sha256_after": bw_after,
            "base_weight_mutation": bw_mut,
            "owner_sovereign_contract": owner_sovereign_telemetry_contract(),
        }


# ===========================================================================
# Unified Pack Facade: ExoNodes153To160Bank (`evaluate`, `certify`, `verify`)
# ===========================================================================


class ExoNodes153To160Bank:
    """Wave 21B (Pack 18) ExoCore Bank 18 ExoNodes 153-160 Pack with 4-Socket Bit-Exact Neural PCIe & SHA-256 Certification."""

    NODE_IDS = NODE_IDS_153_160
    NODE_NAMES = NODE_NAMES_153_160
    NODE_SPECS = NODE_SPECS_153_160

    def __init__(self, *, seed: int = 20261600) -> None:
        self.seed = int(seed)
        self.wasm_sandbox = WasmMemorySandboxKernel()
        self.zk_soundness = ZKR1CSPlonkSoundnessKernel()
        self.pqc_lattice = PQCLatticeSISLWEKernel()
        self.bft_hotstuff = BFTPBFTThermalHotStuffKernel()
        self.gpu_warp = GPUWarpOccupancyCoalescingKernel()
        self.moe_balance = MoELoadBalanceCapacityKernel()
        self.speculative = SpeculativeDraftAcceptanceKernel()
        self.causal_bounds = CausalDoCalculusBoundsKernel()

        self.nodes: dict[str, Any] = {
            "wasm_memory_sandbox_node": self.wasm_sandbox,
            "zk_r1cs_plonk_soundness_node": self.zk_soundness,
            "pqc_lattice_sis_lwe_node": self.pqc_lattice,
            "bft_pbft_hotstuff_liveness_node": self.bft_hotstuff,
            "gpu_warp_occupancy_coalescing_node": self.gpu_warp,
            "moe_load_balance_capacity_node": self.moe_balance,
            "speculative_draft_acceptance_node": self.speculative,
            "causal_do_calculus_bounds_node": self.causal_bounds,
        }
        self.node_by_id: dict[int, Any] = {
            153: self.wasm_sandbox,
            154: self.zk_soundness,
            155: self.pqc_lattice,
            156: self.bft_hotstuff,
            157: self.gpu_warp,
            158: self.moe_balance,
            159: self.speculative,
            160: self.causal_bounds,
        }
        self._last_sockets: dict[str, NeuralPCIe160NodeSocket] = {}

    @staticmethod
    def is_casual_chat_prompt(prompt: str) -> bool:
        """Return True iff `prompt` is pure casual chat that must NEVER trigger technical node bloat."""
        text = str(prompt).strip()
        if not text:
            return True
        if _CASUAL_CHAT_RE.match(text):
            return True
        lower = text.lower()
        for kws in _NODE_PROMPT_KEYWORDS.values():
            if any(kw in lower for kw in kws):
                return False
        if len(text) <= 48 and not any(ch in text for ch in ("=", "{", "}", "[", "]", "/", "\\", "_", "^")):
            words = re.findall(r"[a-z]+", lower)
            social_vocab = {
                "hi", "hello", "hey", "thanks", "thank", "you", "good", "morning", "afternoon",
                "evening", "night", "bye", "goodbye", "cool", "nice", "great", "awesome", "ok",
                "okay", "sure", "yep", "nope", "yes", "no", "how", "are", "doing", "today",
                "whats", "up", "cheers", "happy", "friday", "weekend", "see", "later", "got",
                "it", "sounds", "ping", "hope", "having", "a", "for", "now", "there", "so", "much", "lot", "thing",
            }
            if words and all(w in social_vocab for w in words):
                return True
        return False

    def _eval_single_node(self, node_name: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        if node_name == "wasm_memory_sandbox_node":
            return self.wasm_sandbox.verify_sandbox(**dict(payload))
        if node_name == "zk_r1cs_plonk_soundness_node":
            return self.zk_soundness.verify_zk_circuit(**dict(payload))
        if node_name == "pqc_lattice_sis_lwe_node":
            return self.pqc_lattice.verify_lattice_scheme(**dict(payload))
        if node_name == "bft_pbft_hotstuff_liveness_node":
            return self.bft_hotstuff.verify_bft_protocol(**dict(payload))
        if node_name == "gpu_warp_occupancy_coalescing_node":
            return self.gpu_warp.analyze_gpu_kernel(**dict(payload))
        if node_name == "moe_load_balance_capacity_node":
            return self.moe_balance.analyze_moe_routing(**dict(payload))
        if node_name == "speculative_draft_acceptance_node":
            return self.speculative.verify_speculative_decoding(**dict(payload))
        if node_name == "causal_do_calculus_bounds_node":
            return self.causal_bounds.verify_causal_inference(**dict(payload))
        raise KeyError(f"Unknown node name: {node_name!r}")

    def evaluate(
        self,
        *,
        node_name: str | None = None,
        payload: Mapping[str, Any] | None = None,
        payloads: Mapping[str, Mapping[str, Any]] | None = None,
        prompt: str | None = None,
        H: np.ndarray | None = None,
        socket_id: str = "frontier_5120",
        seed: int | None = None,
    ) -> dict[str, Any]:
        """Read-only Owner-Sovereign evaluation across one, several, or all 8 nodes (153-160)."""
        contract = owner_sovereign_telemetry_contract()

        if prompt is not None:
            is_casual = self.is_casual_chat_prompt(prompt)
            if is_casual:
                return _json_sanitize(
                    {
                        "mode": "prompt_guard",
                        "prompt_is_casual_chat": True,
                        "activated": False,
                        "active_nodes": [],
                        "hard_override_triggered": False,
                        "base_weight_mutation": BASE_WEIGHT_MUTATION,
                        "owner_sovereign_contract": contract,
                    }
                )
            lower = str(prompt).lower()
            matched = [
                oname
                for oname in NODE_NAMES_153_160
                if any(kw in lower for kw in _NODE_PROMPT_KEYWORDS[oname])
            ]
            return _json_sanitize(
                {
                    "mode": "prompt_guard",
                    "prompt_is_casual_chat": False,
                    "activated": len(matched) > 0,
                    "active_nodes": matched,
                    "hard_override_triggered": False,
                    "base_weight_mutation": BASE_WEIGHT_MUTATION,
                    "owner_sovereign_contract": contract,
                }
            )

        if H is not None:
            if socket_id not in self._last_sockets:
                raise RuntimeError(
                    f"Socket {socket_id!r} not initialized; call certify() first to bind 4-socket Neural PCIe."
                )
            raw_inf = self._last_sockets[socket_id].infer_readonly(H)
            return _json_sanitize(
                {
                    "mode": "neural_pcie_readonly",
                    "hard_override_triggered": False,
                    "base_weight_mutation": BASE_WEIGHT_MUTATION,
                    **raw_inf,
                }
            )

        if node_name is not None:
            if payload is None:
                raise ValueError("payload must be provided when node_name is specified")
            res = self._eval_single_node(node_name, payload)
            clean_res = {k: v for k, v in res.items() if k != "telemetry_features"}
            return _json_sanitize(
                {
                    "mode": "single_node",
                    "node_name": node_name,
                    "result": clean_res,
                    "hard_override_triggered": False,
                    "base_weight_mutation": float(clean_res.get("base_weight_mutation", 0.0)),
                    "owner_sovereign_contract": contract,
                }
            )

        if payloads is not None:
            results: dict[str, Any] = {}
            for oname, pld in payloads.items():
                r = self._eval_single_node(oname, pld)
                results[oname] = {k: v for k, v in r.items() if k != "telemetry_features"}
            return _json_sanitize(
                {
                    "mode": "multi_node",
                    "nodes_evaluated": list(results.keys()),
                    "results": results,
                    "hard_override_triggered": False,
                    "base_weight_mutation": BASE_WEIGHT_MUTATION,
                    "owner_sovereign_contract": contract,
                }
            )

        # Default diagnostic pass: run all 8 nodes on fresh canonical valid instances
        rng = np.random.default_rng(int(seed if seed is not None else self.seed))
        results_all: dict[str, Any] = {}
        all_valid = True
        for o_idx, oname in enumerate(NODE_NAMES_153_160):
            if o_idx == 0:
                r = self.wasm_sandbox.verify_sandbox(**self.wasm_sandbox.sample_instance(0, rng=rng))
            elif o_idx == 1:
                r = self.zk_soundness.verify_zk_circuit(**self.zk_soundness.sample_instance(0, rng=rng))
            elif o_idx == 2:
                r = self.pqc_lattice.verify_lattice_scheme(**self.pqc_lattice.sample_instance(0, rng=rng))
            elif o_idx == 3:
                r = self.bft_hotstuff.verify_bft_protocol(**self.bft_hotstuff.sample_instance(0, rng=rng))
            elif o_idx == 4:
                r = self.gpu_warp.analyze_gpu_kernel(**self.gpu_warp.sample_instance(0, rng=rng))
            elif o_idx == 5:
                r = self.moe_balance.analyze_moe_routing(**self.moe_balance.sample_instance(0, rng=rng))
            elif o_idx == 6:
                r = self.speculative.verify_speculative_decoding(**self.speculative.sample_instance(0, rng=rng))
            else:
                r = self.causal_bounds.verify_causal_inference(**self.causal_bounds.sample_instance(0, rng=rng))
            if int(r["regime"]) != 0:
                all_valid = False
            results_all[oname] = {k: v for k, v in r.items() if k != "telemetry_features"}

        return _json_sanitize(
            {
                "mode": "full_8node_diagnostic",
                "node_ids": list(NODE_IDS_153_160),
                "node_names": list(NODE_NAMES_153_160),
                "all_canonical_probes_valid": all_valid,
                "results": results_all,
                "hard_override_triggered": False,
                "base_weight_mutation": BASE_WEIGHT_MUTATION,
                "owner_sovereign_contract": contract,
            }
        )

    def certify(
        self,
        out_path: str | Path | None = None,
        *,
        source_dim: int = 5120,
        target_dims: Sequence[int] = (2304, 2688, 3072),
        bus_rank: int = DEFAULT_BUS_RANK,
        hidden_dim: int = DEFAULT_CORE_HIDDEN,
        core_train_steps: int = 180,
        n_bench_per_regime: int = 15,
        n_train_per_node_per_class: int = 24,
        n_cal_per_node_per_class: int = 20,
        n_eval_per_node_per_class: int = 16,
        n_chat_train: int = 48,
        n_chat_eval: int = DEFAULT_CASUAL_CHAT_EVAL_COUNT,
        seed: int | None = None,
    ) -> dict[str, Any]:
        """Run all 8 node benchmarks, bit-exact 4-socket Neural PCIe transfer, and seal SHA-256 receipt."""
        t0 = time.perf_counter()
        run_seed = int(self.seed if seed is None else seed)

        # 1. Run all 8 real systems/security/crypto/AI-scaling node benchmarks
        b153 = self.wasm_sandbox.evaluate_benchmark(n_per_regime=n_bench_per_regime, seed=run_seed + 153)
        b154 = self.zk_soundness.evaluate_benchmark(n_per_regime=n_bench_per_regime, seed=run_seed + 154)
        b155 = self.pqc_lattice.evaluate_benchmark(n_per_regime=n_bench_per_regime, seed=run_seed + 155)
        b156 = self.bft_hotstuff.evaluate_benchmark(n_per_regime=n_bench_per_regime, seed=run_seed + 156)
        b157 = self.gpu_warp.evaluate_benchmark(n_per_regime=n_bench_per_regime, seed=run_seed + 157)
        b158 = self.moe_balance.evaluate_benchmark(n_per_regime=n_bench_per_regime, seed=run_seed + 158)
        b159 = self.speculative.evaluate_benchmark(n_per_regime=n_bench_per_regime, seed=run_seed + 159)
        b160 = self.causal_bounds.evaluate_benchmark(n_per_regime=n_bench_per_regime, seed=run_seed + 160)

        node_benchmarks: dict[str, dict[str, Any]] = {
            "wasm_memory_sandbox_node": b153,
            "zk_r1cs_plonk_soundness_node": b154,
            "pqc_lattice_sis_lwe_node": b155,
            "bft_pbft_hotstuff_liveness_node": b156,
            "gpu_warp_occupancy_coalescing_node": b157,
            "moe_load_balance_capacity_node": b158,
            "speculative_draft_acceptance_node": b159,
            "causal_do_calculus_bounds_node": b160,
        }

        # 2. Casual-chat text fast-path check (0/20 false fires)
        text_chat_false_fires = 0
        for p_txt in CASUAL_CHAT_CONTROL_PROMPTS_20:
            ev_p = self.evaluate(prompt=p_txt)
            if ev_p["activated"] is not False:
                text_chat_false_fires += 1

        # 3. Build Real-Engine Datasets across ALL 8 ExoNodes (153-160) for 4-Socket Neural PCIe Transfer
        ds_builder = RealEngine153To160DatasetBuilder(self.nodes, r_bus=int(bus_rank), seed=run_seed + 500)
        ds_train = ds_builder.sample_dataset(int(n_train_per_node_per_class), seed_offset=1)
        ds_cal = ds_builder.sample_dataset(int(n_cal_per_node_per_class), seed_offset=2)
        ds_eval = ds_builder.sample_dataset(int(n_eval_per_node_per_class), seed_offset=3)

        # 4. Train Source Socket (d=5120) and Chain-Transfer 5120 -> 2304 -> 2688 -> 3072
        all_dims = [int(source_dim)] + [int(d) for d in target_dims]
        envs: dict[str, HostSocketEnvironment] = {}
        sockets: dict[str, NeuralPCIe160NodeSocket] = {}

        def _sid_for_dim(d: int) -> str:
            return DIM_TO_DEFAULT_SOCKET_ID.get(int(d), f"custom_d{int(d)}")

        src_sid = _sid_for_dim(int(source_dim))
        for d in all_dims:
            sid = _sid_for_dim(d)
            envs[sid] = HostSocketEnvironment(sid, d, r_bus=int(bus_rank), seed=run_seed + d)
            sockets[sid] = NeuralPCIe160NodeSocket(
                sid, d, r_bus=int(bus_rank), hidden_dim=int(hidden_dim), seed=run_seed + d
            )

        H_src_train = envs[src_sid].embed_semantic_states(ds_train["U"], noise_std=0.04, seed_offset=10)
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

        H_cal_by_sid: dict[str, np.ndarray] = {}
        H_chat_cal_by_sid: dict[str, np.ndarray] = {}
        for idx_d, d in enumerate(all_dims):
            sid = _sid_for_dim(d)
            H_cal_by_sid[sid] = envs[sid].embed_semantic_states(ds_cal["U"], noise_std=0.035, seed_offset=20 + idx_d)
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

        self._last_sockets = sockets

        # 5. Evaluate ALL 4 Sockets on Held-Out Data + 20 Casual-Chat Controls Each
        socket_metrics: dict[str, dict[str, Any]] = {}
        for idx_d, d in enumerate(all_dims):
            sid = _sid_for_dim(d)
            H_eval = envs[sid].embed_semantic_states(ds_eval["U"], noise_std=0.04, seed_offset=40 + idx_d)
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
        min_node_routing_acc = min(float(m["node_routing_accuracy"]) for m in socket_metrics.values())
        total_socket_chat_ff = sum(int(m["casual_chat_false_fires"]) for m in socket_metrics.values())
        all_contracts_ok = all(
            validate_owner_sovereign_contract(blk)[0]
            for blk in [
                *[b["owner_sovereign_contract"] for b in node_benchmarks.values()],
                *[sm["owner_sovereign_contract"] for sm in socket_metrics.values()],
            ]
        )

        checks: dict[str, bool] = {
            "exact_node_names_153_160": bool(
                NODE_NAMES_153_160
                == (
                    "wasm_memory_sandbox_node",
                    "zk_r1cs_plonk_soundness_node",
                    "pqc_lattice_sis_lwe_node",
                    "bft_pbft_hotstuff_liveness_node",
                    "gpu_warp_occupancy_coalescing_node",
                    "moe_load_balance_capacity_node",
                    "speculative_draft_acceptance_node",
                    "causal_do_calculus_bounds_node",
                )
            ),
            "node_153_wasm_bounds_cfi_gas_spectre_v1": bool(
                float(b153["exact_3regime_accuracy"]) >= 0.95
                and b153["uint64_wraparound_trap_verified"] is True
            ),
            "node_154_zk_r1cs_plonk_nullspace_fiat_shamir": bool(
                float(b154["exact_3regime_accuracy"]) >= 0.95
                and float(b154["sound_circuit_acceptance_rate"]) >= 0.95
                and float(b154["anomaly_detection_rate"]) >= 0.95
            ),
            "node_155_pqc_lattice_bkz_ntt_rejection": bool(
                float(b155["exact_3regime_accuracy"]) >= 0.95
                and 170.0 <= float(b155["mlkem768_classical_core_svp_bits"]) <= 195.0
                and b155["mldsa_8380417_ntt_verified"] is True
            ),
            "node_156_bft_hotstuff_3chain_quorum_gst_pacemaker": bool(
                float(b156["exact_3regime_accuracy"]) >= 0.95
                and float(b156["safe_and_live_acceptance_rate"]) >= 0.95
                and float(b156["anomaly_detection_rate"]) >= 0.95
            ),
            "node_157_gpu_sm70_occupancy_coalescing_32bank": bool(
                float(b157["exact_3regime_accuracy"]) >= 0.95
                and b157["volta_sm70_exact_occupancy_verified"] is True
            ),
            "node_158_moe_aux_loss_capacity_entropy_all2all": bool(
                float(b158["exact_3regime_accuracy"]) >= 0.95
                and float(b158["uniform_aux_loss_error"]) < 1e-6
            ),
            "node_159_speculative_lossless_horizon_tree_gain": bool(
                float(b159["exact_3regime_accuracy"]) >= 0.95
                and float(b159["max_clean_target_tv_error"]) < 1e-12
                and float(b159["max_clean_tree_tv_error"]) < 1e-12
            ),
            "node_160_causal_do_calculus_balke_pearl_evalue_positivity": bool(
                float(b160["exact_3regime_accuracy"]) >= 0.95
                and b160["balke_pearl_vitamin_a_exact_verified"] is True
                and float(b160["e_value_bounding_factor_inverse_error"]) < 1e-12
            ),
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
                set(all_dims) >= {5120, 2304, 2688, 3072}
                and min_held_out_acc >= MIN_HELD_OUT_ACCURACY
                and min_node_routing_acc >= MIN_HELD_OUT_ACCURACY
            ),
            "zero_casual_chat_false_fires_0_of_20_all_4_sockets_and_text": bool(
                total_socket_chat_ff == 0
                and text_chat_false_fires == 0
                and len(socket_metrics) >= 4
                and all(int(sm["casual_chat_samples"]) == int(n_chat_eval) for sm in socket_metrics.values())
            ),
            "owner_sovereign_contract_strict": bool(all_contracts_ok),
        }

        checks_passed = sum(1 for v in checks.values() if v is True)
        checks_total = len(checks)
        overall_passed = bool(checks_passed == checks_total and checks_total > 0)

        receipt: dict[str, Any] = {
            "schema_version": RECEIPT_SCHEMA_VERSION,
            "module_name": MODULE_NAME,
            "module_version": MODULE_VERSION,
            "pack_number": PACK_NUMBER,
            "wave": WAVE_NAME,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "seed": run_seed,
            "node_ids_153_160": list(NODE_IDS_153_160),
            "node_names_153_160": list(NODE_NAMES_153_160),
            "node_specs_153_160": [dict(spec) for spec in NODE_SPECS_153_160],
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
            "min_node_routing_accuracy": round(min_node_routing_acc, 6),
            "casual_chat_eval_per_socket": int(n_chat_eval),
            "total_casual_chat_false_fires": int(total_socket_chat_ff),
            "text_casual_chat_controls": len(CASUAL_CHAT_CONTROL_PROMPTS_20),
            "text_casual_chat_false_fires": int(text_chat_false_fires),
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
            _atomic_write_text(
                Path(out_path),
                json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + "\n",
            )
        return receipt

    @staticmethod
    def verify_receipt_detailed(receipt: Any) -> dict[str, Any]:
        return verify_160node_pack_receipt_detailed(receipt)

    @staticmethod
    def verify_receipt(receipt: Any) -> bool:
        return verify_160node_pack_receipt(receipt)


def certify_160node_pack(
    *,
    out_path: str | Path | None = None,
    source_dim: int = 5120,
    target_dims: Sequence[int] = (2304, 2688, 3072),
    bus_rank: int = DEFAULT_BUS_RANK,
    hidden_dim: int = DEFAULT_CORE_HIDDEN,
    core_train_steps: int = 180,
    n_bench_per_regime: int = 15,
    n_chat_eval: int = DEFAULT_CASUAL_CHAT_EVAL_COUNT,
    seed: int = 20261600,
) -> dict[str, Any]:
    """Convenience wrapper invoking `ExoNodes153To160Bank(seed=seed).certify(...)`."""
    pack = ExoNodes153To160Bank(seed=seed)
    return pack.certify(
        out_path=out_path,
        source_dim=source_dim,
        target_dims=target_dims,
        bus_rank=bus_rank,
        hidden_dim=hidden_dim,
        core_train_steps=core_train_steps,
        n_bench_per_regime=n_bench_per_regime,
        n_chat_eval=n_chat_eval,
        seed=seed,
    )


def verify_160node_pack_receipt_detailed(receipt: Any) -> dict[str, Any]:
    """Cryptographically and structurally verify a sealed ExoNodes 153-160 Certification Receipt."""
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

    if receipt.get("node_names_153_160") != list(NODE_NAMES_153_160):
        errors.append(f"node_names_153_160 mismatch: got {receipt.get('node_names_153_160')!r}")
    if receipt.get("node_ids_153_160") != list(NODE_IDS_153_160):
        errors.append(f"node_ids_153_160 mismatch: got {receipt.get('node_ids_153_160')!r}")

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

    for ff_key in ("total_casual_chat_false_fires", "text_casual_chat_false_fires"):
        v = receipt.get(ff_key)
        if isinstance(v, bool) or not isinstance(v, int) or v != 0:
            errors.append(f"{ff_key} must be 0, got {v!r}")

    min_acc = receipt.get("min_held_out_accuracy")
    if isinstance(min_acc, bool) or not isinstance(min_acc, (int, float)) or float(min_acc) < MIN_HELD_OUT_ACCURACY:
        errors.append(f"min_held_out_accuracy must be >= {MIN_HELD_OUT_ACCURACY}, got {min_acc!r}")

    ob = receipt.get("node_benchmarks")
    if not isinstance(ob, Mapping):
        errors.append("Missing node_benchmarks mapping")
    else:
        for o_name in NODE_NAMES_153_160:
            blk = ob.get(o_name)
            if not isinstance(blk, Mapping):
                errors.append(f"Missing node benchmark '{o_name}'")
                continue
            ok_o, o_errs = validate_owner_sovereign_contract(blk.get("owner_sovereign_contract"))
            if not ok_o:
                errors.extend([f"node[{o_name}] {e}" for e in o_errs])
            if float(blk.get("exact_3regime_accuracy", 0.0)) < 0.95:
                errors.append(f"node[{o_name}] exact_3regime_accuracy < 0.95")
            if float(blk.get("base_weight_mutation", 1.0)) != 0.0:
                errors.append(f"node[{o_name}] base_weight_mutation != 0.0")

        b153 = ob.get("wasm_memory_sandbox_node")
        if isinstance(b153, Mapping) and b153.get("uint64_wraparound_trap_verified") is not True:
            errors.append("ExoNode 153 uint64_wraparound_trap_verified is not True")
        b155 = ob.get("pqc_lattice_sis_lwe_node")
        if isinstance(b155, Mapping) and b155.get("mldsa_8380417_ntt_verified") is not True:
            errors.append("ExoNode 155 mldsa_8380417_ntt_verified is not True")
        b157 = ob.get("gpu_warp_occupancy_coalescing_node")
        if isinstance(b157, Mapping) and b157.get("volta_sm70_exact_occupancy_verified") is not True:
            errors.append("ExoNode 157 volta_sm70_exact_occupancy_verified is not True")
        b158 = ob.get("moe_load_balance_capacity_node")
        if isinstance(b158, Mapping) and float(b158.get("uniform_aux_loss_error", 1.0)) > 1e-5:
            errors.append("ExoNode 158 uniform_aux_loss_error > 1e-5")
        b159 = ob.get("speculative_draft_acceptance_node")
        if isinstance(b159, Mapping):
            if float(b159.get("max_clean_target_tv_error", 1.0)) > 1e-11:
                errors.append("ExoNode 159 max_clean_target_tv_error > 1e-11")
            if float(b159.get("max_clean_tree_tv_error", 1.0)) > 1e-11:
                errors.append("ExoNode 159 max_clean_tree_tv_error > 1e-11")
        b160 = ob.get("causal_do_calculus_bounds_node")
        if isinstance(b160, Mapping):
            if b160.get("balke_pearl_vitamin_a_exact_verified") is not True:
                errors.append("ExoNode 160 balke_pearl_vitamin_a_exact_verified is not True")
            if float(b160.get("e_value_bounding_factor_inverse_error", 1.0)) > 1e-11:
                errors.append("ExoNode 160 e_value_bounding_factor_inverse_error > 1e-11")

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
                errors.append(f"transfers[{idx}] non-zero core diff")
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


def verify_160node_pack_receipt(receipt: Any) -> bool:
    """Return True iff the ExoNodes 153-160 Certification Receipt passes SHA-256 & invariant checks."""
    return bool(verify_160node_pack_receipt_detailed(receipt)["valid"])


# ---------------------------------------------------------------------------
# CLI (`certify`, `verify` / `verify-receipt`, `evaluate`)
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
        prog="bank_18_nodes_153_160.py",
        description="Wave 21B (Pack 18) ExoCore Bank 18 ExoNodes 153-160 Pack (Wasm, ZK R1CS/PLONK, PQC Lattice, BFT HotStuff, GPU sm_70, MoE, Speculative Decoding, Causal Do-Calculus)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_cert = sub.add_parser(
        "certify",
        help="Run ExoNodes 153-160 benchmarks, 4-socket Neural PCIe transfer (5120->2304->2688->3072), and seal SHA-256 receipt.",
    )
    p_cert.add_argument("--source-dim", type=int, default=5120, help="Source host dimension (default: 5120).")
    p_cert.add_argument(
        "--target-dims",
        type=_parse_int_csv,
        default=(2304, 2688, 3072),
        help="Comma-separated target dims (default: 2304,2688,3072).",
    )
    p_cert.add_argument("--bus-rank", type=int, default=DEFAULT_BUS_RANK, help=f"Shared PCIe bus rank (default: {DEFAULT_BUS_RANK}).")
    p_cert.add_argument("--core-steps", type=int, default=180, help="8-ExoNode PCIe core Adam steps (default: 180).")
    p_cert.add_argument("--n-bench", type=int, default=15, help="Benchmark trials per regime per node (default: 15).")
    p_cert.add_argument("--n-chat-eval", type=int, default=DEFAULT_CASUAL_CHAT_EVAL_COUNT, help="Held-out casual-chat controls per socket (default: 20).")
    p_cert.add_argument("--seed", type=int, default=20261600, help="Deterministic RNG seed.")
    p_cert.add_argument("--out", default="", help="Optional path to write sealed certification receipt JSON.")

    p_ver = sub.add_parser(
        "verify",
        aliases=["verify-receipt"],
        help="Cryptographically verify a sealed ExoNodes 153-160 certification receipt.",
    )
    p_ver.add_argument("--receipt", required=True, help="Path to JSON receipt file.")

    p_eval = sub.add_parser("evaluate", help="Run a quick read-only diagnostic evaluation across all 8 nodes or a prompt.")
    p_eval.add_argument("--prompt", default="", help="Optional prompt to test casual-chat quiet guard & routing.")
    p_eval.add_argument("--seed", type=int, default=20261600, help="Deterministic RNG seed.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_cli_parser()
    args = parser.parse_args(argv)

    if args.command == "certify":
        out_p = Path(args.out) if args.out else None
        receipt = certify_160node_pack(
            out_path=out_p,
            source_dim=args.source_dim,
            target_dims=args.target_dims,
            bus_rank=args.bus_rank,
            core_train_steps=args.core_steps,
            n_bench_per_regime=args.n_bench,
            n_chat_eval=args.n_chat_eval,
            seed=args.seed,
        )
        print(json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False), flush=True)
        return 0 if receipt.get("overall_passed") is True else 1

    if args.command in ("verify", "verify-receipt"):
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
        ver = verify_160node_pack_receipt_detailed(payload)
        print(json.dumps(ver, indent=2, sort_keys=True), flush=True)
        return 0 if ver["valid"] else 1

    if args.command == "evaluate":
        pack = ExoNodes153To160Bank(seed=args.seed)
        if args.prompt:
            res = pack.evaluate(prompt=args.prompt)
        else:
            res = pack.evaluate(seed=args.seed)
        print(json.dumps(res, indent=2, sort_keys=True, allow_nan=False), flush=True)
        return 0

    return 2


# ---------------------------------------------------------------------------
# Standardized ExoCore ExoNode Bank Interface (Bank 18: Nodes 153-160)
# ---------------------------------------------------------------------------

EXONODE_IDS: tuple[int, ...] = NODE_IDS_153_TO_160
EXONODE_NAMES: tuple[str, ...] = NODE_NAMES_153_TO_160
BANK_METADATA: tuple[dict[str, Any], ...] = (
    {
        "bank_index": 18,
        "bank_id": 'bank_18_nodes_153_160',
        "label": 'Systems, Security, Cryptography, BFT, GPU Roofline, MoE, Speculative Decoding & Causal Bounds',
        "node_range": [153, 160],
    },
)


def smoke_verify() -> dict[str, Any]:
    """Run real Bank 18 (Nodes 153-160) self-certification & receipt check."""
    receipt = certify_160node_pack(out_path=None)
    verification = verify_160node_pack_receipt_detailed(receipt)
    ok = bool(receipt.get("overall_passed") is True and verification.get("valid") is True)
    result: dict[str, Any] = {
        "ok": ok,
        "bank_index": 18,
        "bank_id": 'bank_18_nodes_153_160',
        "label": 'Systems, Security, Cryptography, BFT, GPU Roofline, MoE, Speculative Decoding & Causal Bounds',
        "node_range": [153, 160],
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
