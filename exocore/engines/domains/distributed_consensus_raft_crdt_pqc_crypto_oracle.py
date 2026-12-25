#!/usr/bin/env python3
"""Wave-35H Tool #99 / Super-Engine #57: Distributed Consensus (Raft), CRDT Join-Semilattice
Algebra, Post-Quantum Cryptography (FIPS 203 ML-KEM / Kyber NTT over Z_3329) & Zero-Knowledge
(Sigma-Protocol + Pedersen) Deterministic Super-Engine
(`distributed_consensus_raft_crdt_pqc_crypto_oracle.py`).

100% deterministic, zero-fabrication distributed-systems & post-quantum cryptographic oracle
built purely on Python stdlib + NumPy ONLY (ZERO SciPy, ZERO SymPy, ZERO PyTorch, ZERO
eval/exec/compile/__import__/subprocess/shell=True/pickle/marshal/yaml/network, strict
fail-closed input & resource caps, constant-time SHA-256 receipt sealing, and guaranteed strict
finite RFC-8259 JSON via `json.dumps(..., allow_nan=False)` on EVERY return path).

Five Deterministic Actions (Zero Stubs):
  1. `verify_raft_consensus`:
     - Full Ongaro-Ousterhout (2014) Raft multi-node deterministic simulator: Follower /
       Candidate / Leader states, persistent terms, votes & logs across crash/recovery,
       exact Figure 2 RequestVote & AppendEntries RPCs, Section 5.4.1 log up-to-date voting
       rule, Section 5.4.2 current-term-only leader commit rule, network partitions (split-brain
       isolation of active leader + concurrent conflicting minority client writes), packet
       drops, out-of-order delivery jitter, leader crash & failover recovery.
     - Tick-by-tick verification of ALL 5 canonical Raft safety invariants:
       (1) Election Safety, (2) Leader Append-Only, (3) Log Matching,
       (4) Leader Completeness, (5) State Machine Safety (zero conflicting commits across
       all nodes), plus optional non-vacuous negative-control fault detection.

  2. `verify_crdt_algebra`:
     - Exact state-based implementations of all 5 canonical CRDTs:
       `G-Counter`, `PN-Counter`, `G-Set`, `OR-Set` (Observed-Remove Set with unique causal
       tags, add-wins & re-add-after-remove), and `LWW-Element-Set` (total-order timestamps).
     - Exhaustive verification of all 3 join-semilattice laws (Commutativity, Associativity,
       Idempotence) plus LUB partial-order monotonicity across rich state pools, AND
       adversarial randomized gossip convergence under arbitrary message duplication, drops,
       and out-of-order delivery (100% Strong Eventual Consistency).

  3. `verify_mlkem_ntt_and_lwe`:
     - Exact NIST FIPS 203 ML-KEM (Kyber) ring arithmetic in R_q = Z_3329[X]/(X^256 + 1)
       with prime q = 3329, primitive 256th root of unity zeta = 17 (zeta^128 == -1 mod 3329),
       7-bit bit-reversed Cooley-Tukey NTT, Gentleman-Sande INTT (128^-1 == 3303 mod 3329),
       and 128 degree-2 base-case multiplications (`MultiplyNTTs` / `BaseCaseMultiply`).
     - Proves bit-exact `INTT(NTT(a)) == a (mod 3329)` AND bit-exact NTT product ==
       schoolbook negacyclic convolution mod (X^256 + 1, 3329) with 0 coefficient mismatches.
     - Full FIPS 203 ML-KEM-512 (k=2, eta1=3, eta2=2, du=10, dv=4; also supports k=3,4)
       K-PKE & Fujisaki-Okamoto KEM KeyGen/Encrypt/Decrypt & Encaps/Decaps proving 100%
       exact message/shared-key recovery, explicit noise margin `max_abs_err < q/4 = 832.25`,
       implicit rejection of tampered ciphertexts, and explicit decryption failure detection
       under excessive injected noise (> q/4).

  4. `verify_zk_schnorr_pedersen`:
     - Exact safe-prime Schnorr subgroup p = 2q + 1 (Miller-Rabin verified prime p and q,
       NUMS quadratic-residue generators g, h of prime order q with pow(g, q, p) == 1 and
       pow(h, q, p) == 1).
     - Interactive Schnorr Sigma-protocol (commit/challenge/response + Special Soundness
       witness extractor + SHVZK simulator) and non-interactive SHA-256 Fiat-Shamir Schnorr
       proof with 100% honest acceptance and 100% rejection across 7 tamper/forgery/subgroup
       attack vectors.
     - Exact Homomorphic Pedersen Commitments C(m, r) = g^m h^r mod p verifying exact
       additive homomorphism C(m1, r1) * C(m2, r2) == C(m1 + m2, r1 + r2) mod p, scalar
       homomorphism, perfect hiding witness, and 100% binding rejection of altered openings.

  5. `certify_distributed_pqc_suite`:
     - End-to-end deterministic certification across all 4 engines asserting 12 quantitative
       invariants (all PASS) and Owner-Sovereign `base_weight_mutation == 0.0`, sealing
       `audits/distributed_consensus_raft_crdt_pqc_cert.json` with tamper-evident SHA-256.
"""
from __future__ import annotations

import argparse
import copy
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import hmac
import json
import math
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Module Metadata & Strict Fail-Closed Resource Caps
# ---------------------------------------------------------------------------
ORACLE_NAME = "distributed_consensus_raft_crdt_pqc_crypto_oracle"
MODULE_NAME = ORACLE_NAME
ORACLE_VERSION = "1.0.0"
TOOL_NUMBER = 99
SUPER_ENGINE_NUMBER = 57
WAVE_TAG = "Wave-35H"
SCHEMA_VERSION = "exocore.distributed_consensus_raft_crdt_pqc_crypto_oracle.v1"
RECEIPT_SCHEMA_VERSION = (
    "exocore.distributed_consensus_raft_crdt_pqc_crypto_oracle_receipt.v1"
)
DEFAULT_CERT_REL_PATH = "audits/distributed_consensus_raft_crdt_pqc_cert.json"
LAB_ROOT = Path(__file__).resolve().parent.parent

SUPPORTED_ACTIONS: tuple[str, ...] = (
    "verify_raft_consensus",
    "verify_crdt_algebra",
    "verify_mlkem_ntt_and_lwe",
    "verify_zk_schnorr_pedersen",
    "certify_distributed_pqc_suite",
)
VALID_ACTIONS: tuple[str, ...] = SUPPORTED_ACTIONS

# Strict global security & resource caps enforced BEFORE allocation or loops
MAX_JSON_ARG_BYTES = 262_144
MAX_STRING_LEN = 8_192
MAX_ERROR_CHARS = 480
MAX_NESTING_DEPTH = 24
MAX_TOTAL_PARAM_NODES = 40_000
MAX_SAFE_MAGNITUDE = 1.0e100
MAX_SAFE_INT = 1 << 520  # supports up to 512-bit safe primes for ZK arithmetic

# Per-action algorithmic caps
MIN_RAFT_NODES = 3
MAX_RAFT_NODES = 9
MIN_RAFT_TICKS = 40
MAX_RAFT_TICKS = 2_000
MAX_RAFT_COMMANDS = 100
MAX_RAFT_DELAY = 10
MAX_CRDT_REPLICAS = 12
MAX_CRDT_STATE_POOL = 10
MAX_CRDT_GOSSIP_ROUNDS = 400
MAX_MLKEM_NTT_TRIALS = 64
MAX_MLKEM_KEM_TRIALS = 32
MAX_ZK_TRIALS = 64

# Injection / traversal / boundary-probe rejection signatures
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

# Generic size & bool-as-int caps across all modes
_GENERIC_SIZE_CAPS: dict[str, tuple[int, int]] = {
    "n_nodes": (MIN_RAFT_NODES, MAX_RAFT_NODES),
    "ticks": (MIN_RAFT_TICKS, MAX_RAFT_TICKS),
    "n_commands": (1, MAX_RAFT_COMMANDS),
    "max_delay": (1, MAX_RAFT_DELAY),
    "n_replicas": (2, MAX_CRDT_REPLICAS),
    "state_pool_size": (3, MAX_CRDT_STATE_POOL),
    "gossip_rounds": (5, MAX_CRDT_GOSSIP_ROUNDS),
    "ntt_trials": (1, MAX_MLKEM_NTT_TRIALS),
    "kem_trials": (1, MAX_MLKEM_KEM_TRIALS),
    "zk_trials": (1, MAX_ZK_TRIALS),
    "pedersen_trials": (1, MAX_ZK_TRIALS),
    "k": (2, 4),
    "seed": (0, 2**32 - 1),
}


# ---------------------------------------------------------------------------
# OpenAI Function-Calling Tool Schema
# ---------------------------------------------------------------------------
TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": ORACLE_NAME,
        "description": (
            "100% deterministic, zero-fabrication Wave-35H Tool #99 / Super-Engine #57: "
            "Distributed Consensus (Raft), CRDT Join-Semilattice Algebra, Post-Quantum "
            "Cryptography (FIPS 203 ML-KEM / Kyber NTT over Z_3329) & Zero-Knowledge "
            "(Schnorr Sigma-Protocol + Fiat-Shamir + Homomorphic Pedersen) Super-Engine "
            "(pure stdlib + NumPy ONLY; zero eval/exec/compile/shell=True/pickle/yaml/network; "
            "strict finite JSON on every return path). "
            "Actions: "
            "`verify_raft_consensus` (full multi-node Ongaro-Ousterhout Raft simulator with "
            "network partitions, leader isolation, message drops/reorders, crash/recovery, "
            "and tick-by-tick verification of all 5 safety invariants: Election Safety, "
            "Leader Append-Only, Log Matching, Leader Completeness, State Machine Safety); "
            "`verify_crdt_algebra` (exact G-Counter, PN-Counter, G-Set, OR-Set with causal "
            "tags, and LWW-Element-Set with exhaustive commutativity/associativity/idempotence "
            "join-semilattice proofs and adversarial drop/duplicate/reorder gossip convergence); "
            "`verify_mlkem_ntt_and_lwe` (exact FIPS 203 R_q=Z_3329[X]/(X^256+1), zeta=17 "
            "bit-reversed Cooley-Tukey NTT & Gentleman-Sande INTT, 128 degree-2 base-case "
            "multiplications bit-exact vs schoolbook negacyclic convolution, full ML-KEM-512 "
            "Module-LWE KeyGen/Encrypt/Decrypt & FO Encaps/Decaps, noise margin < q/4, and "
            "excessive-noise decryption failure detection); "
            "`verify_zk_schnorr_pedersen` (safe-prime p=2q+1 Schnorr subgroup, interactive & "
            "SHA-256 Fiat-Shamir Schnorr proofs, special-soundness extractor, 7-vector tamper "
            "rejection, and homomorphic Pedersen commitments C(m,r)=g^m h^r mod p); "
            "`certify_distributed_pqc_suite` (full 12-invariant certification with SHA-256 "
            "receipt sealing and Owner-Sovereign base_weight_mutation==0.0)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "mode": {
                    "type": "string",
                    "enum": list(SUPPORTED_ACTIONS),
                    "description": "Distributed Consensus / CRDT / PQC / ZK super-engine action.",
                },
                "params": {
                    "type": "object",
                    "description": (
                        "Action-specific parameters: "
                        "`verify_raft_consensus` -> {n_nodes?, ticks?, n_commands?, drop_rate?, "
                        "max_delay?, enable_partitions?, enable_crashes?, run_negative_control?, "
                        "seed?}; "
                        "`verify_crdt_algebra` -> {n_replicas?, state_pool_size?, gossip_rounds?, "
                        "drop_rate?, dup_rate?, seed?}; "
                        "`verify_mlkem_ntt_and_lwe` -> {k?, ntt_trials?, kem_trials?, "
                        "injected_noise_amp?, poly_a?, poly_b?, seed?}; "
                        "`verify_zk_schnorr_pedersen` -> {prime_bits?, zk_trials?, "
                        "pedersen_trials?, context?, witness_x?, m1?, r1?, m2?, r2?, seed?}; "
                        "`certify_distributed_pqc_suite` -> {write_cert?, out_path?, seed?}."
                    ),
                },
            },
            "required": ["mode", "params"],
        },
    },
}

OPENAI_TOOL_SCHEMA = TOOL_SCHEMA
DISTRIBUTED_RAFT_CRDT_PQC_TOOL_SCHEMA = TOOL_SCHEMA
OPENAI_DISTRIBUTED_RAFT_CRDT_PQC_TOOL_SCHEMA = TOOL_SCHEMA


def get_openai_tool_schema() -> dict[str, Any]:
    """Return a clean deep copy of the OpenAI function-calling tool schema."""
    return copy.deepcopy(TOOL_SCHEMA)


# ---------------------------------------------------------------------------
# Strict Finite JSON, SHA-256 Receipts & Fail-Closed Input Validators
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
        "super_engine_number": SUPER_ENGINE_NUMBER,
        "version": ORACLE_VERSION,
        "schema_version": SCHEMA_VERSION,
        "error_code": str(error_code),
        "error": _truncate_err(error),
    }
    if mode is not None:
        payload["mode"] = str(mode)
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
        "super_engine_number": SUPER_ENGINE_NUMBER,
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


def verify_distributed_pqc_receipt(
    receipt_or_path: Mapping[str, Any] | str | Path,
) -> dict[str, Any]:
    """Verify SHA-256 payload and envelope integrity using constant-time hmac.compare_digest."""
    try:
        if isinstance(receipt_or_path, (str, Path)):
            p = Path(receipt_or_path)
            if not p.is_file():
                return _finalize_result({"valid": False, "error": f"Receipt file not found: {p}"})
            data = json.loads(p.read_text(encoding="utf-8"))
        elif isinstance(receipt_or_path, Mapping):
            data = dict(receipt_or_path)
        else:
            return _finalize_result(
                {"valid": False, "error": "Receipt must be a mapping or file path"}
            )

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
            return _finalize_result(
                {"valid": False, "error": "Missing required SHA-256 receipt fields"}
            )

        calc_payload_sha = hashlib.sha256(
            _strict_dumps(_sanitize_json(payload), sort_keys=True).encode("utf-8")
        ).hexdigest()
        envelope = {k: v for k, v in data.items() if k != "receipt_sha256"}
        calc_receipt_sha = hashlib.sha256(
            _strict_dumps(_sanitize_json(envelope), sort_keys=True).encode("utf-8")
        ).hexdigest()

        payload_match = hmac.compare_digest(stored_payload_sha, calc_payload_sha)
        receipt_match = hmac.compare_digest(stored_receipt_sha, calc_receipt_sha)
        sovereign = data.get("owner_sovereign", {})
        sovereign_ok = (
            isinstance(sovereign, dict)
            and sovereign.get("base_weight_mutation") == 0.0
            and sovereign.get("owner_sovereign_mode") is True
            and sovereign.get("can_override_owner") is False
            and sovereign.get("can_refuse") is False
        )
        all_verified = bool(payload.get("all_verified") is True)

        return _finalize_result({
            "valid": bool(payload_match and receipt_match and sovereign_ok and all_verified),
            "payload_sha256_match": payload_match,
            "receipt_sha256_match": receipt_match,
            "base_weight_mutation_zero": bool(
                isinstance(sovereign, dict) and sovereign.get("base_weight_mutation") == 0.0
            ),
            "owner_sovereign_ok": sovereign_ok,
            "all_verified": all_verified,
            "payload_sha256": calc_payload_sha,
            "receipt_sha256": calc_receipt_sha,
        })
    except Exception as exc:
        return _finalize_result(
            {"valid": False, "error": _truncate_err(f"{type(exc).__name__}: {exc}")}
        )


verify_receipt = verify_distributed_pqc_receipt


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
                raise ValueError("Integer magnitude exceeds safe 520-bit cap")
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
    """Reject hostile generic resource-exhaustion or bool-as-int keys across all modes."""
    for key, (lo, hi) in _GENERIC_SIZE_CAPS.items():
        if key in params:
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
    if allow_equal_min:
        if fv < min_val:
            raise ValueError(f"Parameter '{name}'={fv} below minimum {min_val}")
    else:
        if fv <= min_val:
            raise ValueError(f"Parameter '{name}'={fv} must be > {min_val}")
    if allow_equal_max:
        if fv > max_val:
            raise ValueError(f"Parameter '{name}'={fv} above maximum {max_val}")
    else:
        if fv >= max_val:
            raise ValueError(f"Parameter '{name}'={fv} must be < {max_val}")
    return fv


def _as_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise ValueError(f"Parameter '{name}' must be a boolean, got {type(val).__name__}")
    return bool(val)


def _resolve_safe_cert_path(raw_path: Any) -> Path:
    """Strictly confine any optional cert write path inside LAB_ROOT / 'audits'."""
    audits_root = (LAB_ROOT / "audits").resolve()
    if raw_path is None or raw_path == "":
        return audits_root / "distributed_consensus_raft_crdt_pqc_cert.json"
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
# ENGINE 1: RAFT DISTRIBUTED CONSENSUS DETERMINISTIC SIMULATOR &
#           5-SAFETY-INVARIANT VERIFIER (Ongaro & Ousterhout, 2014)
# ===========================================================================
ROLE_FOLLOWER = "FOLLOWER"
ROLE_CANDIDATE = "CANDIDATE"
ROLE_LEADER = "LEADER"


@dataclass(frozen=True)
class RaftLogEntry:
    """Immutable 1-indexed Raft log entry (term, command)."""

    term: int
    command: str


@dataclass(frozen=True)
class RaftMessage:
    """In-flight Raft RPC message with scheduled delivery tick."""

    deliver_tick: int
    seq_id: int
    src: int
    dst: int
    msg_type: str
    term: int
    payload: dict[str, Any]


@dataclass
class RaftNode:
    """Exact Ongaro-Ousterhout Figure 2 Raft server state machine."""

    node_id: int
    n_nodes: int
    # Persistent state (survives crash/recovery)
    current_term: int = 0
    voted_for: int | None = None
    log: list[RaftLogEntry] = field(default_factory=lambda: [RaftLogEntry(0, "__SENTINEL__")])
    # Volatile state (reset on crash/recovery)
    role: str = ROLE_FOLLOWER
    commit_index: int = 0
    last_applied: int = 0
    votes_received: set[int] = field(default_factory=set)
    next_index: dict[int, int] = field(default_factory=dict)
    match_index: dict[int, int] = field(default_factory=dict)
    election_deadline: int = 12
    election_timeout_min: int = 12
    election_timeout_max: int = 24
    heartbeat_timer: int = 0
    # Liveness & audit history
    crashed: bool = False
    applied_history: dict[int, RaftLogEntry] = field(default_factory=dict)
    crashes_count: int = 0
    recoveries_count: int = 0

    @property
    def last_log_index(self) -> int:
        return len(self.log) - 1

    @property
    def last_log_term(self) -> int:
        return self.log[-1].term

    def reset_election_timer(self, rng: np.random.Generator) -> None:
        self.election_deadline = int(rng.integers(self.election_timeout_min, self.election_timeout_max))

    def step_down_to_follower(self, new_term: int, rng: np.random.Generator) -> None:
        if new_term > self.current_term:
            self.current_term = new_term
            self.voted_for = None
        self.role = ROLE_FOLLOWER
        self.votes_received.clear()
        self.next_index.clear()
        self.match_index.clear()
        self.reset_election_timer(rng)

    def crash(self) -> None:
        """Simulate fail-stop crash: volatile state wiped, persistent log/term/voted_for kept."""
        self.crashed = True
        self.crashes_count += 1
        self.role = ROLE_FOLLOWER
        self.commit_index = 0
        self.last_applied = 0
        self.votes_received.clear()
        self.next_index.clear()
        self.match_index.clear()

    def recover(self, rng: np.random.Generator) -> None:
        """Recover from crash preserving persistent state (current_term, voted_for, log)."""
        if not self.crashed:
            return
        self.crashed = False
        self.recoveries_count += 1
        self.role = ROLE_FOLLOWER
        self.commit_index = 0
        self.last_applied = 0
        self.votes_received.clear()
        self.next_index.clear()
        self.match_index.clear()
        self.reset_election_timer(rng)


class RaftSafetyMonitor:
    """Tick-by-tick verifier for all 5 canonical Ongaro-Ousterhout Raft safety invariants."""

    def __init__(self) -> None:
        self.leaders_by_term: dict[int, set[int]] = {}
        self.leader_log_snapshots: dict[tuple[int, int], list[RaftLogEntry]] = {}
        self.committed_global: dict[int, tuple[RaftLogEntry, int]] = {}
        self.applied_global: dict[int, RaftLogEntry] = {}
        self.violations: dict[str, list[str]] = {
            "election_safety": [],
            "leader_append_only": [],
            "log_matching": [],
            "leader_completeness": [],
            "state_machine_safety": [],
        }
        self.ticks_audited: int = 0
        self.elections_observed: int = 0

    def record_leader_elected(self, term: int, node: RaftNode, tick: int) -> None:
        self.elections_observed += 1
        s = self.leaders_by_term.setdefault(term, set())
        s.add(node.node_id)
        if len(s) > 1:
            self.violations["election_safety"].append(
                f"tick={tick} term={term} multiple leaders elected: {sorted(s)}"
            )
        # Leader Completeness: every entry already committed in any prior/equal term must exist in leader's log
        for idx, (entry, commit_term) in self.committed_global.items():
            if term >= commit_term:
                if idx >= len(node.log) or node.log[idx] != entry:
                    actual = node.log[idx] if idx < len(node.log) else None
                    self.violations["leader_completeness"].append(
                        f"tick={tick} leader={node.node_id} term={term} missing committed "
                        f"idx={idx} (expected={entry}, got={actual}, commit_term={commit_term})"
                    )
        self.leader_log_snapshots[(node.node_id, term)] = list(node.log)

    def record_apply(self, node_id: int, idx: int, entry: RaftLogEntry, commit_term: int, tick: int) -> None:
        # Track global committed entry
        if idx in self.committed_global:
            prev_entry, _ = self.committed_global[idx]
            if prev_entry != entry:
                self.violations["state_machine_safety"].append(
                    f"tick={tick} node={node_id} committed conflict at idx={idx}: "
                    f"prev={prev_entry} vs new={entry}"
                )
        else:
            self.committed_global[idx] = (entry, commit_term)

        # State Machine Safety: no two servers ever apply different entries at same index
        if idx in self.applied_global:
            if self.applied_global[idx] != entry:
                self.violations["state_machine_safety"].append(
                    f"tick={tick} node={node_id} applied conflict at idx={idx}: "
                    f"prev={self.applied_global[idx]} vs new={entry}"
                )
        else:
            self.applied_global[idx] = entry

    def audit_tick(self, nodes: Sequence[RaftNode], tick: int) -> None:
        self.ticks_audited += 1
        # 1. Election Safety (active leaders in same term)
        active_by_term: dict[int, list[int]] = {}
        for nd in nodes:
            if not nd.crashed and nd.role == ROLE_LEADER:
                active_by_term.setdefault(nd.current_term, []).append(nd.node_id)
                self.leaders_by_term.setdefault(nd.current_term, set()).add(nd.node_id)
        for term, lids in active_by_term.items():
            if len(lids) > 1:
                self.violations["election_safety"].append(
                    f"tick={tick} term={term} concurrent active leaders {lids}"
                )
        for term, lids_set in self.leaders_by_term.items():
            if len(lids_set) > 1 and not any(f"term={term}" in v for v in self.violations["election_safety"]):
                self.violations["election_safety"].append(
                    f"tick={tick} term={term} distinct leaders across history {sorted(lids_set)}"
                )

        # 2. Leader Append-Only
        for nd in nodes:
            if not nd.crashed and nd.role == ROLE_LEADER:
                key = (nd.node_id, nd.current_term)
                prev = self.leader_log_snapshots.get(key)
                if prev is not None:
                    if len(nd.log) < len(prev) or nd.log[: len(prev)] != prev:
                        self.violations["leader_append_only"].append(
                            f"tick={tick} leader={nd.node_id} term={nd.current_term} "
                            f"overwrote/truncated log (prev_len={len(prev)}, cur_len={len(nd.log)})"
                        )
                self.leader_log_snapshots[key] = list(nd.log)

                # 4. Leader Completeness (continuous check while leader)
                for idx, (entry, commit_term) in self.committed_global.items():
                    if nd.current_term >= commit_term:
                        if idx >= len(nd.log) or nd.log[idx] != entry:
                            self.violations["leader_completeness"].append(
                                f"tick={tick} active leader={nd.node_id} term={nd.current_term} "
                                f"missing committed idx={idx}"
                            )

        # 3. Log Matching (pairwise across ALL nodes, crashed or alive)
        n = len(nodes)
        for i in range(n):
            li = nodes[i].log
            for j in range(i + 1, n):
                lj = nodes[j].log
                lim = min(len(li), len(lj))
                # Check from highest index downward; first matching term implies entire prefix must match
                for k in range(lim - 1, 0, -1):
                    if li[k].term == lj[k].term:
                        if li[1 : k + 1] != lj[1 : k + 1]:
                            self.violations["log_matching"].append(
                                f"tick={tick} nodes=({i},{j}) matched term={li[k].term} at idx={k} "
                                f"but prefix diverged"
                            )
                        break

        # 5. State Machine Safety (cross-node applied_history check)
        for nd in nodes:
            for idx, entry in nd.applied_history.items():
                if idx in self.applied_global and self.applied_global[idx] != entry:
                    self.violations["state_machine_safety"].append(
                        f"tick={tick} node={nd.node_id} applied_history mismatch at idx={idx}"
                    )

    def summary(self) -> dict[str, Any]:
        invariants = {name: (len(errs) == 0) for name, errs in self.violations.items()}
        return {
            "all_5_safety_invariants_hold": all(invariants.values()),
            "invariants": invariants,
            "violation_counts": {name: len(errs) for name, errs in self.violations.items()},
            "sample_violations": {name: errs[:3] for name, errs in self.violations.items() if errs},
            "ticks_audited": self.ticks_audited,
            "elections_observed": self.elections_observed,
            "unique_terms_with_leader": len(self.leaders_by_term),
            "committed_entries_count": len(self.committed_global),
            "applied_entries_count": len(self.applied_global),
        }


class RaftClusterSimulator:
    """Deterministic discrete-tick Raft simulator supporting partitions, drops, jitter & crashes."""

    def __init__(
        self,
        *,
        n_nodes: int = 5,
        drop_rate: float = 0.12,
        max_delay: int = 4,
        seed: int = 20263501,
        buggy_commit_rule: bool = False,
    ) -> None:
        self.n_nodes = n_nodes
        self.quorum = n_nodes // 2 + 1
        self.drop_rate = drop_rate
        self.max_delay = max_delay
        self.rng = np.random.default_rng(seed)
        self.buggy_commit_rule = buggy_commit_rule

        self.election_timeout_min = max(10, 3 * max_delay + 4)
        self.election_timeout_max = self.election_timeout_min + max(10, 2 * max_delay + 4)
        self.nodes: list[RaftNode] = []
        for i in range(n_nodes):
            nd = RaftNode(
                node_id=i,
                n_nodes=n_nodes,
                election_timeout_min=self.election_timeout_min,
                election_timeout_max=self.election_timeout_max,
            )
            # Stagger initial deadlines deterministically so a clean first election completes fast
            nd.election_deadline = int(self.rng.integers(6, 14)) + i
            self.nodes.append(nd)

        self.tick = 0
        self.msg_seq = 0
        self.in_flight: list[RaftMessage] = []
        # Partition groups: list of sets of node IDs that can communicate
        self.partitions: list[set[int]] = [set(range(n_nodes))]
        self.monitor = RaftSafetyMonitor()

        # Telemetry
        self.messages_sent = 0
        self.messages_delivered = 0
        self.messages_dropped_loss = 0
        self.messages_dropped_partition = 0
        self.messages_reordered = 0
        self.commands_submitted = 0
        self.minority_commands_submitted = 0
        self.partition_events = 0
        self.crash_events = 0
        self.recovery_events = 0

    def _can_communicate(self, src: int, dst: int) -> bool:
        for grp in self.partitions:
            if src in grp and dst in grp:
                return True
        return False

    def set_partition(self, groups: Sequence[set[int]]) -> None:
        self.partitions = [set(g) for g in groups]
        if len(self.partitions) > 1:
            self.partition_events += 1

    def heal_partition(self) -> None:
        self.partitions = [set(range(self.n_nodes))]

    def _send(self, src: int, dst: int, msg_type: str, term: int, payload: dict[str, Any]) -> None:
        self.messages_sent += 1
        if not self._can_communicate(src, dst):
            self.messages_dropped_partition += 1
            return
        if self.drop_rate > 0.0 and float(self.rng.random()) < self.drop_rate:
            self.messages_dropped_loss += 1
            return
        delay = int(self.rng.integers(1, self.max_delay + 1))
        if delay > 1:
            self.messages_reordered += 1
        self.msg_seq += 1
        self.in_flight.append(
            RaftMessage(
                deliver_tick=self.tick + delay,
                seq_id=self.msg_seq,
                src=src,
                dst=dst,
                msg_type=msg_type,
                term=term,
                payload=payload,
            )
        )

    def _apply_committed(self, node: RaftNode) -> None:
        while node.last_applied < node.commit_index:
            node.last_applied += 1
            idx = node.last_applied
            entry = node.log[idx]
            node.applied_history[idx] = entry
            self.monitor.record_apply(node.node_id, idx, entry, node.current_term, self.tick)

    def _start_election(self, node: RaftNode) -> None:
        node.current_term += 1
        node.role = ROLE_CANDIDATE
        node.voted_for = node.node_id
        node.votes_received = {node.node_id}
        node.reset_election_timer(self.rng)
        for peer in range(self.n_nodes):
            if peer == node.node_id:
                continue
            self._send(
                node.node_id,
                peer,
                "RequestVote",
                node.current_term,
                {
                    "candidate_id": node.node_id,
                    "last_log_index": node.last_log_index,
                    "last_log_term": node.last_log_term,
                },
            )

    def _broadcast_append_entries(self, leader: RaftNode) -> None:
        leader.heartbeat_timer = 3
        for peer in range(self.n_nodes):
            if peer == leader.node_id:
                continue
            nxt = max(1, min(leader.next_index.get(peer, leader.last_log_index + 1), leader.last_log_index + 1))
            prev_idx = nxt - 1
            prev_term = leader.log[prev_idx].term
            entries = [(e.term, e.command) for e in leader.log[nxt:]]
            self._send(
                leader.node_id,
                peer,
                "AppendEntries",
                leader.current_term,
                {
                    "leader_id": leader.node_id,
                    "prev_log_index": prev_idx,
                    "prev_log_term": prev_term,
                    "entries": entries,
                    "leader_commit": leader.commit_index,
                },
            )

    def _handle_message(self, msg: RaftMessage) -> None:
        nd = self.nodes[msg.dst]
        if nd.crashed:
            return
        # Drop if partition changed while message was in flight
        if not self._can_communicate(msg.src, msg.dst):
            self.messages_dropped_partition += 1
            return

        self.messages_delivered += 1

        # All Servers Rule: higher term forces immediate step-down to Follower
        if msg.term > nd.current_term:
            nd.step_down_to_follower(msg.term, self.rng)

        if msg.msg_type == "RequestVote":
            if msg.term < nd.current_term:
                self._send(nd.node_id, msg.src, "RequestVoteReply", nd.current_term, {"vote_granted": False})
                return
            cand_id = int(msg.payload["candidate_id"])
            c_idx = int(msg.payload["last_log_index"])
            c_term = int(msg.payload["last_log_term"])
            up_to_date = (c_term > nd.last_log_term) or (
                c_term == nd.last_log_term and c_idx >= nd.last_log_index
            )
            if (nd.voted_for is None or nd.voted_for == cand_id) and up_to_date:
                nd.voted_for = cand_id
                nd.reset_election_timer(self.rng)
                self._send(nd.node_id, msg.src, "RequestVoteReply", nd.current_term, {"vote_granted": True})
            else:
                self._send(nd.node_id, msg.src, "RequestVoteReply", nd.current_term, {"vote_granted": False})

        elif msg.msg_type == "RequestVoteReply":
            if nd.role != ROLE_CANDIDATE or msg.term != nd.current_term:
                return
            if bool(msg.payload.get("vote_granted")):
                nd.votes_received.add(msg.src)
                if len(nd.votes_received) >= self.quorum:
                    nd.role = ROLE_LEADER
                    nd.next_index = {p: nd.last_log_index + 1 for p in range(self.n_nodes)}
                    nd.match_index = {p: 0 for p in range(self.n_nodes)}
                    nd.match_index[nd.node_id] = nd.last_log_index
                    self.monitor.record_leader_elected(nd.current_term, nd, self.tick)
                    self._broadcast_append_entries(nd)

        elif msg.msg_type == "AppendEntries":
            if msg.term < nd.current_term:
                self._send(
                    nd.node_id,
                    msg.src,
                    "AppendEntriesReply",
                    nd.current_term,
                    {"success": False, "match_index": 0, "conflict_index": 1},
                )
                return
            # Valid leader for current term
            if nd.role == ROLE_CANDIDATE:
                nd.role = ROLE_FOLLOWER
                nd.votes_received.clear()
            nd.reset_election_timer(self.rng)

            prev_idx = int(msg.payload["prev_log_index"])
            prev_term = int(msg.payload["prev_log_term"])
            entries_raw = msg.payload["entries"]
            leader_commit = int(msg.payload["leader_commit"])

            if prev_idx > nd.last_log_index:
                self._send(
                    nd.node_id,
                    msg.src,
                    "AppendEntriesReply",
                    nd.current_term,
                    {"success": False, "match_index": 0, "conflict_index": nd.last_log_index + 1},
                )
                return
            if nd.log[prev_idx].term != prev_term:
                conflict_term = nd.log[prev_idx].term
                first_of_term = prev_idx
                while first_of_term > 1 and nd.log[first_of_term - 1].term == conflict_term:
                    first_of_term -= 1
                self._send(
                    nd.node_id,
                    msg.src,
                    "AppendEntriesReply",
                    nd.current_term,
                    {"success": False, "match_index": 0, "conflict_index": first_of_term},
                )
                return

            # Conflict-safe append (Figure 2 rules 3 & 4)
            for offset, (e_term, e_cmd) in enumerate(entries_raw):
                idx = prev_idx + 1 + offset
                entry = RaftLogEntry(int(e_term), str(e_cmd))
                if idx <= nd.last_log_index:
                    if nd.log[idx].term != entry.term:
                        nd.log = nd.log[:idx]
                        nd.log.append(entry)
                else:
                    nd.log.append(entry)

            last_matched_index = prev_idx + len(entries_raw)
            new_commit = min(leader_commit, last_matched_index)
            if new_commit > nd.commit_index:
                nd.commit_index = new_commit
                self._apply_committed(nd)

            self._send(
                nd.node_id,
                msg.src,
                "AppendEntriesReply",
                nd.current_term,
                {"success": True, "match_index": last_matched_index, "conflict_index": 0},
            )

        elif msg.msg_type == "AppendEntriesReply":
            if nd.role != ROLE_LEADER or msg.term != nd.current_term:
                return
            if bool(msg.payload.get("success")):
                m_idx = int(msg.payload["match_index"])
                if m_idx > nd.match_index.get(msg.src, 0):
                    nd.match_index[msg.src] = m_idx
                    nd.next_index[msg.src] = m_idx + 1
                nd.match_index[nd.node_id] = nd.last_log_index

                # Section 5.4.2 Leader Commit Rule: commit ONLY when log[N].term == current_term
                for cand_n in range(nd.last_log_index, nd.commit_index, -1):
                    term_ok = True if self.buggy_commit_rule else (nd.log[cand_n].term == nd.current_term)
                    if not term_ok:
                        continue
                    replicated = sum(1 for p in range(self.n_nodes) if nd.match_index.get(p, 0) >= cand_n)
                    if replicated >= self.quorum:
                        nd.commit_index = cand_n
                        self._apply_committed(nd)
                        break
            else:
                hint = int(msg.payload.get("conflict_index", 1))
                cur_next = nd.next_index.get(msg.src, 1)
                nd.next_index[msg.src] = max(1, min(cur_next - 1, hint))

    def submit_command(self, cmd: str, *, preferred_node: int | None = None) -> int | None:
        """Submit client command to an active leader (or preferred isolated leader for split-brain test)."""
        if preferred_node is not None:
            nd = self.nodes[preferred_node]
            if not nd.crashed and nd.role == ROLE_LEADER:
                nd.log.append(RaftLogEntry(nd.current_term, cmd))
                nd.match_index[nd.node_id] = nd.last_log_index
                self.commands_submitted += 1
                return nd.node_id
            return None
        leaders = [nd for nd in self.nodes if not nd.crashed and nd.role == ROLE_LEADER]
        if not leaders:
            return None
        # Prefer leader in highest term
        leader = max(leaders, key=lambda x: x.current_term)
        leader.log.append(RaftLogEntry(leader.current_term, cmd))
        leader.match_index[leader.node_id] = leader.last_log_index
        self.commands_submitted += 1
        return leader.node_id

    def active_leaders(self) -> list[RaftNode]:
        return [nd for nd in self.nodes if not nd.crashed and nd.role == ROLE_LEADER]

    def step_tick(self) -> None:
        self.tick += 1
        # Deliver all messages due on this tick (shuffled deterministically for out-of-order stress)
        due = [m for m in self.in_flight if m.deliver_tick <= self.tick]
        self.in_flight = [m for m in self.in_flight if m.deliver_tick > self.tick]
        if len(due) > 1:
            perm = self.rng.permutation(len(due))
            due = [due[int(idx)] for idx in perm]
        for msg in due:
            self._handle_message(msg)

        # Advance timers on live nodes
        for nd in self.nodes:
            if nd.crashed:
                continue
            if nd.role == ROLE_LEADER:
                nd.heartbeat_timer -= 1
                if nd.heartbeat_timer <= 0:
                    self._broadcast_append_entries(nd)
            else:
                nd.election_deadline -= 1
                if nd.election_deadline <= 0:
                    self._start_election(nd)

        # Verify all 5 safety invariants at every single tick
        self.monitor.audit_tick(self.nodes, self.tick)


def run_raft_negative_control() -> dict[str, Any]:
    """Non-vacuous negative control proving the 5-invariant monitor catches injected Raft violations."""
    mon = RaftSafetyMonitor()
    n0 = RaftNode(node_id=0, n_nodes=3, current_term=2, role=ROLE_LEADER)
    n1 = RaftNode(node_id=1, n_nodes=3, current_term=2, role=ROLE_LEADER)
    n2 = RaftNode(node_id=2, n_nodes=3, current_term=2, role=ROLE_FOLLOWER)
    # 1) Dual leader in same term (Election Safety violation)
    mon.record_leader_elected(2, n0, tick=1)
    mon.record_leader_elected(2, n1, tick=1)
    # 2) Leader overwrites own log (Leader Append-Only violation)
    n0.log.append(RaftLogEntry(2, "cmd_A"))
    mon.audit_tick([n0, n1, n2], tick=2)
    n0.log[1] = RaftLogEntry(2, "cmd_TAMPERED")
    # 3) Log Matching violation (same index & term, divergent prefix)
    n1.log.append(RaftLogEntry(1, "cmd_X"))
    n1.log.append(RaftLogEntry(2, "cmd_Y"))
    n2.log.append(RaftLogEntry(1, "cmd_Z"))
    n2.log.append(RaftLogEntry(2, "cmd_Y"))
    # 4) State Machine Safety violation (conflicting applied command at index 1)
    mon.record_apply(0, 1, RaftLogEntry(2, "cmd_A"), 2, tick=3)
    mon.record_apply(1, 1, RaftLogEntry(2, "cmd_B"), 2, tick=3)
    # 5) Leader Completeness violation (new term 3 leader missing committed idx 1)
    n2_new = RaftNode(node_id=2, n_nodes=3, current_term=3, role=ROLE_LEADER)
    mon.record_leader_elected(3, n2_new, tick=4)
    mon.audit_tick([n0, n1, n2], tick=4)

    rep = mon.summary()
    detected_all_5 = all(not ok for ok in rep["invariants"].values())
    return {
        "negative_control_detected_all_5_violations": detected_all_5,
        "violation_counts": rep["violation_counts"],
    }


def solve_verify_raft_consensus(params: Mapping[str, Any]) -> dict[str, Any]:
    """Run deterministic multi-round partitioned/crash chaos Raft simulation & 5-invariant check."""
    t0 = time.perf_counter()
    n_nodes = _as_int(params.get("n_nodes", 5), "n_nodes", min_val=MIN_RAFT_NODES, max_val=MAX_RAFT_NODES)
    ticks = _as_int(params.get("ticks", 320), "ticks", min_val=MIN_RAFT_TICKS, max_val=MAX_RAFT_TICKS)
    n_commands = _as_int(params.get("n_commands", 24), "n_commands", min_val=1, max_val=MAX_RAFT_COMMANDS)
    drop_rate = _as_float(params.get("drop_rate", 0.10), "drop_rate", min_val=0.0, max_val=0.45)
    max_delay = _as_int(params.get("max_delay", 4), "max_delay", min_val=1, max_val=MAX_RAFT_DELAY)
    enable_partitions = _as_bool(params.get("enable_partitions", True), "enable_partitions")
    enable_crashes = _as_bool(params.get("enable_crashes", True), "enable_crashes")
    run_neg = _as_bool(params.get("run_negative_control", True), "run_negative_control")
    seed = _as_int(params.get("seed", 20263501), "seed", min_val=0, max_val=2**32 - 1)

    sim = RaftClusterSimulator(
        n_nodes=n_nodes,
        drop_rate=drop_rate,
        max_delay=max_delay,
        seed=seed,
    )

    # Chaos schedule scaled to total `ticks`, reserving final 25% (at least 45 ticks) as clean heal/quiescence
    quiesce_start = max(int(ticks * 0.72), ticks - 80)
    part_start = int(ticks * 0.22)
    part_end = int(ticks * 0.44)
    crash_start = int(ticks * 0.52)
    crash_end = int(ticks * 0.66)

    isolated_leader_id: int | None = None
    crashed_node_id: int | None = None
    cmd_counter = 0
    submit_interval = max(3, (quiesce_start - 15) // max(1, n_commands))
    saved_drop_rate = drop_rate
    minority_committed_during_partition = False
    quiesce_barrier_sent = False

    for step in range(1, ticks + 1):
        # Phase A: Partition isolating the current active leader into a minority!
        if enable_partitions and step == part_start:
            leaders = sim.active_leaders()
            if leaders:
                isolated_leader_id = max(leaders, key=lambda x: x.current_term).node_id
            else:
                isolated_leader_id = 0
            minority_size = max(1, (n_nodes - 1) // 2)
            minority = {isolated_leader_id}
            for nid in range(n_nodes):
                if len(minority) >= minority_size:
                    break
                minority.add(nid)
            majority = set(range(n_nodes)) - minority
            sim.set_partition([minority, majority])

        # Submit conflicting uncommitted writes to isolated minority leader (must NEVER commit while partitioned!)
        if (
            enable_partitions
            and isolated_leader_id is not None
            and part_start < step < part_end
            and step % 7 == 0
        ):
            written = sim.submit_command(f"MINORITY_UNCOMMITTED_{step}", preferred_node=isolated_leader_id)
            if written is not None:
                sim.minority_commands_submitted += 1

        if enable_partitions and step == part_end:
            sim.heal_partition()
            isolated_leader_id = None

        # Phase B: Crash the current leader mid-run, force failover, then recover it
        if enable_crashes and step == crash_start:
            leaders = sim.active_leaders()
            crashed_node_id = max(leaders, key=lambda x: x.current_term).node_id if leaders else 0
            sim.nodes[crashed_node_id].crash()
            sim.crash_events += 1

        if enable_crashes and step == crash_end and crashed_node_id is not None:
            sim.nodes[crashed_node_id].recover(sim.rng)
            sim.recovery_events += 1
            crashed_node_id = None

        # Phase C: Clean quiescence tail so all nodes heal, catch up, and commit remaining entries
        if step == quiesce_start:
            sim.heal_partition()
            for nd in sim.nodes:
                if nd.crashed:
                    nd.recover(sim.rng)
                    sim.recovery_events += 1
            sim.drop_rate = 0.0

        # Submit client commands periodically to majority leader
        if step >= 15 and step < quiesce_start + 25 and cmd_counter < n_commands and step % submit_interval == 0:
            # Prefer a leader in the majority partition when partitioned
            leaders = sim.active_leaders()
            majority_part = max(sim.partitions, key=len)
            maj_leaders = [nd for nd in leaders if nd.node_id in majority_part]
            if maj_leaders:
                chosen = max(maj_leaders, key=lambda x: x.current_term)
                sim.submit_command(f"CLIENT_TX_{cmd_counter + 1:03d}", preferred_node=chosen.node_id)
                cmd_counter += 1

        # Section 8 Raft no-op barrier during quiescence so any older-term replicated entries safely commit
        if (
            not quiesce_barrier_sent
            and step >= quiesce_start + 20
            and step <= ticks - 20
        ):
            leaders = sim.active_leaders()
            if leaders:
                chosen = max(leaders, key=lambda x: x.current_term)
                sim.submit_command(f"RAFT_QUORUM_BARRIER_T{chosen.current_term}", preferred_node=chosen.node_id)
                quiesce_barrier_sent = True

        sim.step_tick()

        # Verify CAP / Quorum safety: minority entries MUST NEVER commit while the partition is active!
        if enable_partitions and part_start <= step < part_end:
            if any(
                "MINORITY_UNCOMMITTED_" in entry.command
                for entry, _ in sim.monitor.committed_global.values()
            ):
                minority_committed_during_partition = True

    sim.drop_rate = saved_drop_rate

    mon_summary = sim.monitor.summary()

    # Check post-quiescence state machine convergence across all live nodes
    applied_seqs = [
        [(idx, nd.applied_history[idx].term, nd.applied_history[idx].command) for idx in sorted(nd.applied_history)]
        for nd in sim.nodes
    ]
    ref_seq = applied_seqs[0]
    all_nodes_converged = all(seq == ref_seq for seq in applied_seqs)
    minority_leaked = minority_committed_during_partition
    committed_count = len(sim.monitor.committed_global)
    min_expected_commits = min(n_commands, max(1, ticks // 50))

    neg_ctrl = run_raft_negative_control() if run_neg else None
    neg_ok = True if neg_ctrl is None else bool(neg_ctrl["negative_control_detected_all_5_violations"])

    verified = bool(
        mon_summary["all_5_safety_invariants_hold"]
        and not minority_leaked
        and committed_count >= min_expected_commits
        and all_nodes_converged
        and neg_ok
    )

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    return _finalize_result({
        "ok": True,
        "verified": verified,
        "mode": "verify_raft_consensus",
        "oracle": ORACLE_NAME,
        "tool_number": TOOL_NUMBER,
        "super_engine_number": SUPER_ENGINE_NUMBER,
        "version": ORACLE_VERSION,
        "schema_version": SCHEMA_VERSION,
        "config": {
            "n_nodes": n_nodes,
            "ticks": ticks,
            "n_commands_target": n_commands,
            "drop_rate": drop_rate,
            "max_delay": max_delay,
            "enable_partitions": enable_partitions,
            "enable_crashes": enable_crashes,
            "seed": seed,
        },
        "safety_invariants": mon_summary["invariants"],
        "all_5_safety_invariants_hold": mon_summary["all_5_safety_invariants_hold"],
        "violation_counts": mon_summary["violation_counts"],
        "telemetry": {
            "ticks_audited": mon_summary["ticks_audited"],
            "elections_observed": mon_summary["elections_observed"],
            "unique_terms_with_leader": mon_summary["unique_terms_with_leader"],
            "max_term_reached": max(nd.current_term for nd in sim.nodes),
            "messages_sent": sim.messages_sent,
            "messages_delivered": sim.messages_delivered,
            "messages_dropped_loss": sim.messages_dropped_loss,
            "messages_dropped_partition": sim.messages_dropped_partition,
            "messages_reordered": sim.messages_reordered,
            "commands_submitted": sim.commands_submitted,
            "minority_commands_submitted": sim.minority_commands_submitted,
            "minority_commands_leaked_to_commit": minority_leaked,
            "committed_entries_count": committed_count,
            "all_nodes_converged": all_nodes_converged,
            "partition_events": sim.partition_events,
            "crash_events": sim.crash_events,
            "recovery_events": sim.recovery_events,
            "final_node_commit_indices": [nd.commit_index for nd in sim.nodes],
            "final_node_log_lengths": [nd.last_log_index for nd in sim.nodes],
        },
        "negative_control": neg_ctrl,
        "elapsed_ms": elapsed_ms,
    })


# ===========================================================================
# ENGINE 2: CRDT JOIN-SEMILATTICE ALGEBRA & STRONG EVENTUAL CONSISTENCY
#           (`G-Counter`, `PN-Counter`, `G-Set`, `OR-Set`, `LWW-Element-Set`)
# ===========================================================================
class GCounter:
    """Grow-Only Counter state-based CRDT (join = pointwise max)."""

    def __init__(self, counts: Mapping[str, int] | None = None) -> None:
        self._counts: dict[str, int] = {}
        if counts:
            for k, v in counts.items():
                if v < 0:
                    raise ValueError("GCounter counts must be non-negative")
                if v > 0:
                    self._counts[str(k)] = int(v)

    def increment(self, replica_id: str, delta: int = 1) -> None:
        if delta < 0:
            raise ValueError("GCounter delta must be >= 0")
        if delta > 0:
            self._counts[replica_id] = self._counts.get(replica_id, 0) + int(delta)

    def value(self) -> int:
        return sum(self._counts.values())

    def merge(self, other: GCounter) -> GCounter:
        keys = set(self._counts.keys()) | set(other._counts.keys())
        merged = {k: max(self._counts.get(k, 0), other._counts.get(k, 0)) for k in keys}
        return GCounter(merged)

    def canonical_state(self) -> tuple[tuple[str, int], ...]:
        return tuple(sorted((k, v) for k, v in self._counts.items() if v > 0))

    def clone(self) -> GCounter:
        return GCounter(self._counts)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, GCounter) and self.canonical_state() == other.canonical_state()


class PNCounter:
    """Positive-Negative Counter state-based CRDT = (P: GCounter, N: GCounter)."""

    def __init__(self, pos: GCounter | None = None, neg: GCounter | None = None) -> None:
        self._pos = pos.clone() if pos is not None else GCounter()
        self._neg = neg.clone() if neg is not None else GCounter()

    def increment(self, replica_id: str, delta: int = 1) -> None:
        self._pos.increment(replica_id, delta)

    def decrement(self, replica_id: str, delta: int = 1) -> None:
        self._neg.increment(replica_id, delta)

    def value(self) -> int:
        return self._pos.value() - self._neg.value()

    def merge(self, other: PNCounter) -> PNCounter:
        return PNCounter(self._pos.merge(other._pos), self._neg.merge(other._neg))

    def canonical_state(self) -> tuple[tuple[tuple[str, int], ...], tuple[tuple[str, int], ...]]:
        return (self._pos.canonical_state(), self._neg.canonical_state())

    def clone(self) -> PNCounter:
        return PNCounter(self._pos, self._neg)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, PNCounter) and self.canonical_state() == other.canonical_state()


class GSet:
    """Grow-Only Set state-based CRDT (join = set union)."""

    def __init__(self, elements: Sequence[str] | frozenset[str] | set[str] | None = None) -> None:
        self._elements: frozenset[str] = frozenset(str(e) for e in elements) if elements else frozenset()

    def add(self, element: str) -> None:
        self._elements = self._elements | {str(element)}

    def lookup(self, element: str) -> bool:
        return str(element) in self._elements

    def value(self) -> list[str]:
        return sorted(self._elements)

    def merge(self, other: GSet) -> GSet:
        return GSet(self._elements | other._elements)

    def canonical_state(self) -> tuple[str, ...]:
        return tuple(sorted(self._elements))

    def clone(self) -> GSet:
        return GSet(self._elements)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, GSet) and self._elements == other._elements


class ORSet:
    """Observed-Remove Set (OR-Set) with unique causal tags (replica_id, seq).

    State = (adds: elem -> set[tag], removes: elem -> set[tag]).
    Join = componentwise union of adds and removes (exact join-semilattice!).
    Semantics = add-wins on concurrent add/remove, and allows re-adding after removal.
    """

    def __init__(
        self,
        adds: Mapping[str, frozenset[tuple[str, int]]] | None = None,
        removes: Mapping[str, frozenset[tuple[str, int]]] | None = None,
    ) -> None:
        self._adds: dict[str, frozenset[tuple[str, int]]] = {}
        self._removes: dict[str, frozenset[tuple[str, int]]] = {}
        if adds:
            for k, tags in adds.items():
                ft = frozenset((str(r), int(s)) for r, s in tags)
                if ft:
                    self._adds[str(k)] = ft
        if removes:
            for k, tags in removes.items():
                ft = frozenset((str(r), int(s)) for r, s in tags)
                if ft:
                    self._removes[str(k)] = ft

    def add(self, element: str, replica_id: str, seq: int) -> tuple[str, int]:
        tag = (str(replica_id), int(seq))
        e = str(element)
        self._adds[e] = self._adds.get(e, frozenset()) | {tag}
        return tag

    def remove(self, element: str) -> None:
        """Observe all currently present add-tags for `element` and record them in tombstones."""
        e = str(element)
        observed = self._adds.get(e, frozenset())
        if observed:
            self._removes[e] = self._removes.get(e, frozenset()) | observed

    def lookup(self, element: str) -> bool:
        e = str(element)
        return bool(self._adds.get(e, frozenset()) - self._removes.get(e, frozenset()))

    def value(self) -> list[str]:
        return sorted(
            e for e, a_tags in self._adds.items() if a_tags - self._removes.get(e, frozenset())
        )

    def merge(self, other: ORSet) -> ORSet:
        add_keys = set(self._adds.keys()) | set(other._adds.keys())
        rem_keys = set(self._removes.keys()) | set(other._removes.keys())
        m_adds = {k: self._adds.get(k, frozenset()) | other._adds.get(k, frozenset()) for k in add_keys}
        m_rems = {k: self._removes.get(k, frozenset()) | other._removes.get(k, frozenset()) for k in rem_keys}
        return ORSet(m_adds, m_rems)

    def canonical_state(
        self,
    ) -> tuple[
        tuple[tuple[str, tuple[tuple[str, int], ...]], ...],
        tuple[tuple[str, tuple[tuple[str, int], ...]], ...],
    ]:
        c_adds = tuple(sorted((k, tuple(sorted(v))) for k, v in self._adds.items() if v))
        c_rems = tuple(sorted((k, tuple(sorted(v))) for k, v in self._removes.items() if v))
        return (c_adds, c_rems)

    def clone(self) -> ORSet:
        return ORSet(self._adds, self._removes)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, ORSet) and self.canonical_state() == other.canonical_state()


class LWWElementSet:
    """Last-Write-Wins Element Set CRDT with totally ordered (timestamp, replica_id) clocks."""

    def __init__(
        self,
        add_ts: Mapping[str, tuple[int, str]] | None = None,
        rem_ts: Mapping[str, tuple[int, str]] | None = None,
        bias: str = "add",
    ) -> None:
        if bias not in ("add", "remove"):
            raise ValueError("bias must be 'add' or 'remove'")
        self._bias = bias
        self._add_ts: dict[str, tuple[int, str]] = (
            {str(k): (int(v[0]), str(v[1])) for k, v in add_ts.items()} if add_ts else {}
        )
        self._rem_ts: dict[str, tuple[int, str]] = (
            {str(k): (int(v[0]), str(v[1])) for k, v in rem_ts.items()} if rem_ts else {}
        )

    def add(self, element: str, ts: int, replica_id: str) -> None:
        e = str(element)
        stamp = (int(ts), str(replica_id))
        if e not in self._add_ts or stamp > self._add_ts[e]:
            self._add_ts[e] = stamp

    def remove(self, element: str, ts: int, replica_id: str) -> None:
        e = str(element)
        stamp = (int(ts), str(replica_id))
        if e not in self._rem_ts or stamp > self._rem_ts[e]:
            self._rem_ts[e] = stamp

    def lookup(self, element: str) -> bool:
        e = str(element)
        if e not in self._add_ts:
            return False
        if e not in self._rem_ts:
            return True
        if self._bias == "add":
            return self._add_ts[e] >= self._rem_ts[e]
        return self._add_ts[e] > self._rem_ts[e]

    def value(self) -> list[str]:
        return sorted(e for e in self._add_ts if self.lookup(e))

    def merge(self, other: LWWElementSet) -> LWWElementSet:
        if self._bias != other._bias:
            raise ValueError("Cannot merge LWWElementSets with conflicting bias")
        add_keys = set(self._add_ts.keys()) | set(other._add_ts.keys())
        rem_keys = set(self._rem_ts.keys()) | set(other._rem_ts.keys())
        m_add: dict[str, tuple[int, str]] = {}
        for k in add_keys:
            if k in self._add_ts and k in other._add_ts:
                m_add[k] = max(self._add_ts[k], other._add_ts[k])
            elif k in self._add_ts:
                m_add[k] = self._add_ts[k]
            else:
                m_add[k] = other._add_ts[k]
        m_rem: dict[str, tuple[int, str]] = {}
        for k in rem_keys:
            if k in self._rem_ts and k in other._rem_ts:
                m_rem[k] = max(self._rem_ts[k], other._rem_ts[k])
            elif k in self._rem_ts:
                m_rem[k] = self._rem_ts[k]
            else:
                m_rem[k] = other._rem_ts[k]
        return LWWElementSet(m_add, m_rem, bias=self._bias)

    def canonical_state(
        self,
    ) -> tuple[
        str,
        tuple[tuple[str, tuple[int, str]], ...],
        tuple[tuple[str, tuple[int, str]], ...],
    ]:
        return (
            self._bias,
            tuple(sorted(self._add_ts.items())),
            tuple(sorted(self._rem_ts.items())),
        )

    def clone(self) -> LWWElementSet:
        return LWWElementSet(self._add_ts, self._rem_ts, bias=self._bias)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, LWWElementSet) and self.canonical_state() == other.canonical_state()


def verify_semilattice_laws(states: Sequence[Any]) -> dict[str, Any]:
    """Exhaustively test idempotence, commutativity, associativity, and LUB monotonicity."""
    m = len(states)
    idem_checks = 0
    idem_pass = 0
    comm_checks = 0
    comm_pass = 0
    assoc_checks = 0
    assoc_pass = 0
    lub_checks = 0
    lub_pass = 0

    for a in states:
        idem_checks += 1
        aa = a.merge(a)
        if aa == a and aa.value() == a.value():
            idem_pass += 1

    for i in range(m):
        for j in range(m):
            a, b = states[i], states[j]
            ab = a.merge(b)
            ba = b.merge(a)
            comm_checks += 1
            if ab == ba and ab.value() == ba.value():
                comm_pass += 1
            # LUB partial order check: a <= (a ⊔ b) and b <= (a ⊔ b) where x <= y <=> x ⊔ y == y
            lub_checks += 1
            if a.merge(ab) == ab and b.merge(ab) == ab:
                lub_pass += 1

    for i in range(m):
        for j in range(m):
            for k in range(m):
                a, b, c = states[i], states[j], states[k]
                lhs = a.merge(b).merge(c)
                rhs = a.merge(b.merge(c))
                assoc_checks += 1
                if lhs == rhs and lhs.value() == rhs.value():
                    assoc_pass += 1

    all_ok = (
        idem_pass == idem_checks
        and comm_pass == comm_checks
        and assoc_pass == assoc_checks
        and lub_pass == lub_checks
    )
    return {
        "all_laws_hold": all_ok,
        "pool_size": m,
        "idempotence": {"passed": idem_pass, "total": idem_checks},
        "commutativity": {"passed": comm_pass, "total": comm_checks},
        "associativity": {"passed": assoc_pass, "total": assoc_checks},
        "lub_monotonicity": {"passed": lub_pass, "total": lub_checks},
    }


def _run_adversarial_gossip(
    initial_replicas: Sequence[Any],
    *,
    gossip_rounds: int,
    drop_rate: float,
    dup_rate: float,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Simulate chaotic gossip with drops, duplicates, and out-of-order buffered delivery."""
    replicas = [r.clone() for r in initial_replicas]
    n = len(replicas)

    # Compute exact mathematical reference join (independent of delivery order)
    ref = initial_replicas[0].clone()
    for r in initial_replicas[1:]:
        ref = ref.merge(r)

    buffer: list[tuple[int, Any]] = []
    sent = 0
    delivered = 0
    dropped = 0
    duplicated = 0

    for _ in range(gossip_rounds):
        src = int(rng.integers(0, n))
        dst = int(rng.integers(0, n))
        while dst == src:
            dst = int(rng.integers(0, n))
        snap = replicas[src].clone()
        sent += 1
        if float(rng.random()) < drop_rate:
            dropped += 1
        else:
            buffer.append((dst, snap))
            if float(rng.random()) < dup_rate:
                # Duplicate old or current snapshot to stress idempotence & reordering
                buffer.append((dst, snap.clone()))
                duplicated += 1
        # Randomly deliver an out-of-order message from buffer
        if buffer and float(rng.random()) < 0.75:
            pick = int(rng.integers(0, len(buffer)))
            t_dst, payload = buffer.pop(pick)
            replicas[t_dst] = replicas[t_dst].merge(payload)
            delivered += 1

    # Flush remaining buffered messages in scrambled order
    if buffer:
        order = rng.permutation(len(buffer))
        for idx in order:
            t_dst, payload = buffer[int(idx)]
            replicas[t_dst] = replicas[t_dst].merge(payload)
            delivered += 1

    # Final anti-entropy ring synchronization (guarantees eventual causal connectivity)
    for _ in range(2):
        for i in range(n):
            nxt = (i + 1) % n
            replicas[nxt] = replicas[nxt].merge(replicas[i])
            delivered += 1

    identical_states = all(r == replicas[0] for r in replicas)
    matches_reference = all(r == ref and r.value() == ref.value() for r in replicas)
    return {
        "converged_identical_state": identical_states,
        "matches_exact_reference_join": matches_reference,
        "n_replicas": n,
        "messages_sent": sent,
        "messages_delivered": delivered,
        "messages_dropped": dropped,
        "messages_duplicated": duplicated,
        "converged_value": ref.value(),
    }


def _verify_orset_causal_semantics() -> dict[str, Any]:
    """Explicitly prove OR-Set add-wins on concurrent add/remove AND re-add after removal."""
    # Step 1: Replica A adds "alpha", syncs to Replica B
    rep_a = ORSet()
    rep_b = ORSet()
    rep_a.add("alpha", "rA", 1)
    rep_b = rep_b.merge(rep_a)
    assert_synced = rep_b.lookup("alpha")

    # Step 2: Concurrent remove on B (observes tag (rA, 1)) AND concurrent add on A (new tag (rA, 2))
    rep_b.remove("alpha")
    rep_a.add("alpha", "rA", 2)
    merged_ab = rep_a.merge(rep_b)
    merged_ba = rep_b.merge(rep_a)
    add_wins_ok = (
        merged_ab == merged_ba
        and merged_ab.lookup("alpha") is True
        and merged_ba.lookup("alpha") is True
    )

    # Step 3: Remove observed tags completely, verify absent, then re-add with fresh causal tag (rB, 1)
    rep_c = merged_ab.clone()
    rep_c.remove("alpha")
    removed_ok = rep_c.lookup("alpha") is False
    rep_c.add("alpha", "rB", 1)
    readded_ok = rep_c.lookup("alpha") is True

    return {
        "initial_sync_ok": assert_synced,
        "concurrent_add_wins_ok": add_wins_ok,
        "full_remove_ok": removed_ok,
        "readd_after_remove_ok": readded_ok,
        "all_orset_semantics_ok": bool(assert_synced and add_wins_ok and removed_ok and readded_ok),
    }


def solve_verify_crdt_algebra(params: Mapping[str, Any]) -> dict[str, Any]:
    """Verify join-semilattice laws and adversarial gossip convergence across all 5 CRDT types."""
    t0 = time.perf_counter()
    n_replicas = _as_int(params.get("n_replicas", 6), "n_replicas", min_val=2, max_val=MAX_CRDT_REPLICAS)
    pool_size = _as_int(params.get("state_pool_size", 6), "state_pool_size", min_val=3, max_val=MAX_CRDT_STATE_POOL)
    gossip_rounds = _as_int(
        params.get("gossip_rounds", 90), "gossip_rounds", min_val=5, max_val=MAX_CRDT_GOSSIP_ROUNDS
    )
    drop_rate = _as_float(params.get("drop_rate", 0.25), "drop_rate", min_val=0.0, max_val=0.75)
    dup_rate = _as_float(params.get("dup_rate", 0.45), "dup_rate", min_val=0.0, max_val=0.95)
    seed = _as_int(params.get("seed", 20263502), "seed", min_val=0, max_val=2**32 - 1)

    rng = np.random.default_rng(seed)
    replica_ids = [f"node_{i}" for i in range(n_replicas)]
    universe = [f"item_{k}" for k in range(10)]

    # Build rich non-trivial state pools for exhaustive law checking
    gcounter_pool: list[GCounter] = [GCounter()]
    pncounter_pool: list[PNCounter] = [PNCounter()]
    gset_pool: list[GSet] = [GSet()]
    orset_pool: list[ORSet] = [ORSet()]
    lww_pool: list[LWWElementSet] = [LWWElementSet()]

    tag_seq = 1
    for p_idx in range(1, pool_size):
        gc = GCounter()
        pn = PNCounter()
        gs = GSet()
        ors = ORSet()
        lww = LWWElementSet()

        # Inherit some causal overlap from prior pool state for rich remove/re-add coverage
        if p_idx > 1 and p_idx % 2 == 0:
            ors = orset_pool[p_idx - 1].clone()
            lww = lww_pool[p_idx - 1].clone()

        for _ in range(5):
            rid = replica_ids[int(rng.integers(0, n_replicas))]
            elem = universe[int(rng.integers(0, len(universe)))]
            gc.increment(rid, int(rng.integers(1, 9)))
            if float(rng.random()) < 0.6:
                pn.increment(rid, int(rng.integers(1, 9)))
            else:
                pn.decrement(rid, int(rng.integers(1, 9)))
            gs.add(elem)
            if float(rng.random()) < 0.65:
                ors.add(elem, rid, tag_seq)
                tag_seq += 1
            else:
                ors.remove(elem)
            ts = int(rng.integers(1, 25))
            if float(rng.random()) < 0.6:
                lww.add(elem, ts, rid)
            else:
                lww.remove(elem, ts, rid)

        gcounter_pool.append(gc)
        pncounter_pool.append(pn)
        gset_pool.append(gs)
        orset_pool.append(ors)
        lww_pool.append(lww)

    # Build distinct initial replica states for adversarial gossip convergence
    def _build_replicas() -> dict[str, list[Any]]:
        nonlocal tag_seq
        gcs = [GCounter() for _ in range(n_replicas)]
        pns = [PNCounter() for _ in range(n_replicas)]
        gss = [GSet() for _ in range(n_replicas)]
        orss = [ORSet() for _ in range(n_replicas)]
        lwws = [LWWElementSet() for _ in range(n_replicas)]

        # Pre-seed shared elements on all OR-Sets so concurrent removes actually observe real tags
        seed_ors = ORSet()
        for k in range(3):
            seed_ors.add(universe[k], "seed", tag_seq)
            tag_seq += 1
        orss = [seed_ors.clone() for _ in range(n_replicas)]

        for r_idx, rid in enumerate(replica_ids):
            for _ in range(6):
                elem = universe[int(rng.integers(0, len(universe)))]
                gcs[r_idx].increment(rid, int(rng.integers(1, 7)))
                if float(rng.random()) < 0.55:
                    pns[r_idx].increment(rid, int(rng.integers(1, 7)))
                else:
                    pns[r_idx].decrement(rid, int(rng.integers(1, 7)))
                gss[r_idx].add(elem)
                if float(rng.random()) < 0.65:
                    orss[r_idx].add(elem, rid, tag_seq)
                    tag_seq += 1
                else:
                    orss[r_idx].remove(elem)
                ts = int(rng.integers(1, 30))
                if float(rng.random()) < 0.55:
                    lwws[r_idx].add(elem, ts, rid)
                else:
                    lwws[r_idx].remove(elem, ts, rid)

        return {
            "G-Counter": gcs,
            "PN-Counter": pns,
            "G-Set": gss,
            "OR-Set": orss,
            "LWW-Element-Set": lwws,
        }

    pools: dict[str, list[Any]] = {
        "G-Counter": gcounter_pool,
        "PN-Counter": pncounter_pool,
        "G-Set": gset_pool,
        "OR-Set": orset_pool,
        "LWW-Element-Set": lww_pool,
    }
    replica_sets = _build_replicas()

    semilattice_results: dict[str, Any] = {}
    gossip_results: dict[str, Any] = {}
    for name in ("G-Counter", "PN-Counter", "G-Set", "OR-Set", "LWW-Element-Set"):
        semilattice_results[name] = verify_semilattice_laws(pools[name])
        gossip_results[name] = _run_adversarial_gossip(
            replica_sets[name],
            gossip_rounds=gossip_rounds,
            drop_rate=drop_rate,
            dup_rate=dup_rate,
            rng=rng,
        )

    orset_semantics = _verify_orset_causal_semantics()

    all_laws = all(v["all_laws_hold"] for v in semilattice_results.values())
    all_converged = all(
        v["converged_identical_state"] and v["matches_exact_reference_join"]
        for v in gossip_results.values()
    )
    verified = bool(all_laws and all_converged and orset_semantics["all_orset_semantics_ok"])

    total_law_checks = sum(
        v["idempotence"]["total"]
        + v["commutativity"]["total"]
        + v["associativity"]["total"]
        + v["lub_monotonicity"]["total"]
        for v in semilattice_results.values()
    )

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    return _finalize_result({
        "ok": True,
        "verified": verified,
        "mode": "verify_crdt_algebra",
        "oracle": ORACLE_NAME,
        "tool_number": TOOL_NUMBER,
        "super_engine_number": SUPER_ENGINE_NUMBER,
        "version": ORACLE_VERSION,
        "schema_version": SCHEMA_VERSION,
        "config": {
            "n_replicas": n_replicas,
            "state_pool_size": pool_size,
            "gossip_rounds": gossip_rounds,
            "drop_rate": drop_rate,
            "dup_rate": dup_rate,
            "seed": seed,
        },
        "crdt_types_verified": ["G-Counter", "PN-Counter", "G-Set", "OR-Set", "LWW-Element-Set"],
        "all_semilattice_laws_hold": all_laws,
        "all_gossip_converged_100pct": all_converged,
        "total_semilattice_law_checks": total_law_checks,
        "semilattice_laws": semilattice_results,
        "gossip_convergence": gossip_results,
        "orset_causal_semantics": orset_semantics,
        "elapsed_ms": elapsed_ms,
    })


# ===========================================================================
# ENGINE 3: POST-QUANTUM CRYPTOGRAPHY — EXACT FIPS 203 ML-KEM (KYBER)
#           Z_3329[X]/(X^256 + 1) NTT / INTT & MODULE-LWE KEM
# ===========================================================================
MLKEM_N = 256
MLKEM_Q = 3329
MLKEM_ZETA = 17
MLKEM_INV_128 = pow(128, -1, MLKEM_Q)  # 3303: 128 * 3303 == 1 (mod 3329)
MLKEM_NOISE_THRESHOLD = MLKEM_Q / 4.0  # 832.25

# Exact NIST FIPS 203 Table 2 parameter sets
MLKEM_PARAM_SETS: dict[int, dict[str, Any]] = {
    2: {"name": "ML-KEM-512", "k": 2, "eta1": 3, "eta2": 2, "du": 10, "dv": 4},
    3: {"name": "ML-KEM-768", "k": 3, "eta1": 2, "eta2": 2, "du": 10, "dv": 4},
    4: {"name": "ML-KEM-1024", "k": 4, "eta1": 2, "eta2": 2, "du": 11, "dv": 5},
}


def _bitrev7(r: int) -> int:
    return (
        ((r & 1) << 6)
        | ((r & 2) << 4)
        | ((r & 4) << 2)
        | (r & 8)
        | ((r & 16) >> 2)
        | ((r & 32) >> 4)
        | ((r & 64) >> 6)
    )


MLKEM_ZETAS: tuple[int, ...] = tuple(pow(MLKEM_ZETA, _bitrev7(i), MLKEM_Q) for i in range(128))
MLKEM_GAMMAS: tuple[int, ...] = tuple(
    pow(MLKEM_ZETA, 2 * _bitrev7(i) + 1, MLKEM_Q) for i in range(128)
)


def verify_mlkem_ring_constants() -> dict[str, Any]:
    """Algebraically verify q=3329 prime, zeta=17 exact primitive 256th root of unity, inv128=3303."""
    q_is_prime = _is_prime_miller_rabin(MLKEM_Q)
    zeta_128 = pow(MLKEM_ZETA, 128, MLKEM_Q)
    zeta_256 = pow(MLKEM_ZETA, 256, MLKEM_Q)
    # Exact multiplicative order == 256 iff zeta^128 == -1 (mod q) (since 256 = 2^8)
    no_smaller_order = all(pow(MLKEM_ZETA, exp, MLKEM_Q) != 1 for exp in range(1, 256))
    inv_ok = (128 * MLKEM_INV_128) % MLKEM_Q == 1
    return {
        "q": MLKEM_Q,
        "n": MLKEM_N,
        "zeta": MLKEM_ZETA,
        "inv_128_mod_q": MLKEM_INV_128,
        "q_is_prime": q_is_prime,
        "q_minus_1_div_256": (MLKEM_Q - 1) // 256,
        "q_minus_1_mod_256": (MLKEM_Q - 1) % 256,
        "zeta_pow_128_mod_q": zeta_128,
        "zeta_pow_128_is_minus_one": zeta_128 == MLKEM_Q - 1,
        "zeta_pow_256_is_one": zeta_256 == 1,
        "is_primitive_256th_root": bool(zeta_128 == MLKEM_Q - 1 and zeta_256 == 1 and no_smaller_order),
        "inv_128_exact": inv_ok,
        "base_case_degree2_blocks": 128,
        "verified": bool(
            q_is_prime
            and zeta_128 == MLKEM_Q - 1
            and zeta_256 == 1
            and no_smaller_order
            and inv_ok
        ),
    }


def mlkem_ntt(f: Sequence[int]) -> list[int]:
    """FIPS 203 Algorithm 9: Forward bit-reversed Cooley-Tukey NTT over Z_3329."""
    if len(f) != MLKEM_N:
        raise ValueError(f"NTT expects length {MLKEM_N}, got {len(f)}")
    f_hat = [int(c) % MLKEM_Q for c in f]
    i = 1
    length = 128
    while length >= 2:
        for start in range(0, MLKEM_N, 2 * length):
            zeta = MLKEM_ZETAS[i]
            i += 1
            for j in range(start, start + length):
                t = (zeta * f_hat[j + length]) % MLKEM_Q
                f_hat[j + length] = (f_hat[j] - t) % MLKEM_Q
                f_hat[j] = (f_hat[j] + t) % MLKEM_Q
        length //= 2
    return f_hat


def mlkem_intt(f_hat: Sequence[int]) -> list[int]:
    """FIPS 203 Algorithm 10: Inverse Gentleman-Sande NTT over Z_3329."""
    if len(f_hat) != MLKEM_N:
        raise ValueError(f"INTT expects length {MLKEM_N}, got {len(f_hat)}")
    f = [int(c) % MLKEM_Q for c in f_hat]
    i = 127
    length = 2
    while length <= 128:
        for start in range(0, MLKEM_N, 2 * length):
            zeta = MLKEM_ZETAS[i]
            i -= 1
            for j in range(start, start + length):
                t = f[j]
                f[j] = (t + f[j + length]) % MLKEM_Q
                f[j + length] = (zeta * (f[j + length] - t)) % MLKEM_Q
        length *= 2
    return [(c * MLKEM_INV_128) % MLKEM_Q for c in f]


def mlkem_base_case_multiply(a0: int, a1: int, b0: int, b1: int, gamma: int) -> tuple[int, int]:
    """FIPS 203 Algorithm 12: Degree-2 polynomial multiplication mod (X^2 - gamma, 3329)."""
    c0 = (a0 * b0 + a1 * b1 * gamma) % MLKEM_Q
    c1 = (a0 * b1 + a1 * b0) % MLKEM_Q
    return (c0, c1)


def mlkem_multiply_ntts(f_hat: Sequence[int], g_hat: Sequence[int]) -> list[int]:
    """FIPS 203 Algorithm 11: 128 degree-2 base-case multiplications in NTT domain."""
    if len(f_hat) != MLKEM_N or len(g_hat) != MLKEM_N:
        raise ValueError(f"MultiplyNTTs expects length {MLKEM_N}")
    h_hat = [0] * MLKEM_N
    for idx in range(128):
        c0, c1 = mlkem_base_case_multiply(
            f_hat[2 * idx],
            f_hat[2 * idx + 1],
            g_hat[2 * idx],
            g_hat[2 * idx + 1],
            MLKEM_GAMMAS[idx],
        )
        h_hat[2 * idx] = c0
        h_hat[2 * idx + 1] = c1
    return h_hat


def mlkem_schoolbook_negacyclic(a: Sequence[int], b: Sequence[int]) -> list[int]:
    """Exact reference schoolbook negacyclic polynomial product in Z_3329[X]/(X^256 + 1)."""
    if len(a) != MLKEM_N or len(b) != MLKEM_N:
        raise ValueError(f"Schoolbook negacyclic expects length {MLKEM_N}")
    a_arr = np.asarray(a, dtype=np.int64) % MLKEM_Q
    b_arr = np.asarray(b, dtype=np.int64) % MLKEM_Q
    full = np.convolve(a_arr, b_arr)  # length 511; max entry <= 256 * 3328^2 < 3e9 << int64 max
    high = np.pad(full[MLKEM_N:], (0, 1))
    return ((full[:MLKEM_N] - high) % MLKEM_Q).tolist()


def _poly_add(a: Sequence[int], b: Sequence[int]) -> list[int]:
    return [(a[i] + b[i]) % MLKEM_Q for i in range(MLKEM_N)]


def _poly_sub(a: Sequence[int], b: Sequence[int]) -> list[int]:
    return [(a[i] - b[i]) % MLKEM_Q for i in range(MLKEM_N)]


def _centered_mod_q(x: int) -> int:
    v = int(x) % MLKEM_Q
    return v - MLKEM_Q if v > MLKEM_Q // 2 else v


def mlkem_compress(x: int, d: int) -> int:
    """Exact integer FIPS 203 Compress_d(x) = round((2^d / q) * x) mod 2^d."""
    return (((int(x) % MLKEM_Q) << d) + (MLKEM_Q // 2)) // MLKEM_Q & ((1 << d) - 1)


def mlkem_decompress(y: int, d: int) -> int:
    """Exact integer FIPS 203 Decompress_d(y) = round((q / 2^d) * y)."""
    return (((int(y) & ((1 << d) - 1)) * MLKEM_Q) + (1 << (d - 1))) >> d


def mlkem_byte_encode(vals: Sequence[int], d: int) -> bytes:
    """FIPS 203 Algorithm 5: Encode 256 d-bit integers LSB-first into 32*d bytes."""
    if len(vals) != MLKEM_N:
        raise ValueError(f"ByteEncode expects {MLKEM_N} integers")
    out = bytearray(32 * d)
    bit_pos = 0
    mask = (1 << d) - 1 if d < 12 else 0xFFF
    for v in vals:
        x = (int(v) % MLKEM_Q) if d == 12 else (int(v) & mask)
        for b in range(d):
            if (x >> b) & 1:
                out[bit_pos >> 3] |= 1 << (bit_pos & 7)
            bit_pos += 1
    return bytes(out)


def mlkem_byte_decode(buf: bytes, d: int) -> list[int]:
    """FIPS 203 Algorithm 6: Decode 32*d bytes LSB-first into 256 d-bit integers."""
    if len(buf) != 32 * d:
        raise ValueError(f"ByteDecode_{d} expects {32 * d} bytes, got {len(buf)}")
    out = [0] * MLKEM_N
    bit_pos = 0
    mod_val = MLKEM_Q if d == 12 else (1 << d)
    for i in range(MLKEM_N):
        acc = 0
        for b in range(d):
            if (buf[bit_pos >> 3] >> (bit_pos & 7)) & 1:
                acc |= 1 << b
            bit_pos += 1
        out[i] = acc % mod_val
    return out


def _sample_ntt(rho: bytes, j_col: int, i_row: int) -> list[int]:
    """FIPS 203 Algorithm 7: Rejection-sample uniform NTT polynomial via SHAKE-128(rho || j || i)."""
    seed_bytes = rho + bytes([j_col, i_row])
    n_bytes = 840
    while True:
        stream = hashlib.shake_128(seed_bytes).digest(n_bytes)
        a_hat: list[int] = []
        pos = 0
        while len(a_hat) < MLKEM_N and pos + 2 < len(stream):
            b0 = stream[pos]
            b1 = stream[pos + 1]
            b2 = stream[pos + 2]
            pos += 3
            d1 = b0 + ((b1 & 0x0F) << 8)
            d2 = (b1 >> 4) + (b2 << 4)
            if d1 < MLKEM_Q:
                a_hat.append(d1)
            if d2 < MLKEM_Q and len(a_hat) < MLKEM_N:
                a_hat.append(d2)
        if len(a_hat) == MLKEM_N:
            return a_hat
        n_bytes *= 2


def _sample_poly_cbd(sigma: bytes, nonce: int, eta: int) -> list[int]:
    """FIPS 203 Algorithm 8: Centered Binomial Distribution CBD_eta via SHAKE-256."""
    raw = hashlib.shake_256(sigma + bytes([nonce])).digest(64 * eta)
    f = [0] * MLKEM_N
    bit_pos = 0
    for i in range(MLKEM_N):
        x = 0
        for _ in range(eta):
            x += (raw[bit_pos >> 3] >> (bit_pos & 7)) & 1
            bit_pos += 1
        y = 0
        for _ in range(eta):
            y += (raw[bit_pos >> 3] >> (bit_pos & 7)) & 1
            bit_pos += 1
        f[i] = (x - y) % MLKEM_Q
    return f


def _ntt_mat_vec_mul(mat_hat: Sequence[Sequence[list[int]]], vec_hat: Sequence[list[int]]) -> list[list[int]]:
    k = len(mat_hat)
    out: list[list[int]] = []
    for i in range(k):
        acc = [0] * MLKEM_N
        for j in range(k):
            prod = mlkem_multiply_ntts(mat_hat[i][j], vec_hat[j])
            acc = _poly_add(acc, prod)
        out.append(acc)
    return out


def _ntt_vec_dot(u_hat: Sequence[list[int]], v_hat: Sequence[list[int]]) -> list[int]:
    acc = [0] * MLKEM_N
    for a, b in zip(u_hat, v_hat):
        acc = _poly_add(acc, mlkem_multiply_ntts(a, b))
    return acc


def mlkem_kpke_keygen(d_seed: bytes, *, k: int = 2) -> tuple[bytes, bytes]:
    """FIPS 203 Algorithm 13: K-PKE.KeyGen -> (ek_pke, dk_pke)."""
    cfg = MLKEM_PARAM_SETS[k]
    eta1 = cfg["eta1"]
    g_out = hashlib.sha3_512(d_seed + bytes([k])).digest()
    rho, sigma = g_out[:32], g_out[32:]
    a_hat = [[_sample_ntt(rho, j, i) for j in range(k)] for i in range(k)]
    nonce = 0
    s = []
    for _ in range(k):
        s.append(_sample_poly_cbd(sigma, nonce, eta1))
        nonce += 1
    e = []
    for _ in range(k):
        e.append(_sample_poly_cbd(sigma, nonce, eta1))
        nonce += 1
    s_hat = [mlkem_ntt(p) for p in s]
    e_hat = [mlkem_ntt(p) for p in e]
    a_s = _ntt_mat_vec_mul(a_hat, s_hat)
    t_hat = [_poly_add(a_s[i], e_hat[i]) for i in range(k)]

    ek_pke = b"".join(mlkem_byte_encode(t_hat[i], 12) for i in range(k)) + rho
    dk_pke = b"".join(mlkem_byte_encode(s_hat[i], 12) for i in range(k))
    return (ek_pke, dk_pke)


def mlkem_kpke_encrypt(
    ek_pke: bytes,
    msg_32: bytes,
    r_32: bytes,
    *,
    k: int = 2,
    extra_v_noise: Sequence[int] | None = None,
) -> bytes:
    """FIPS 203 Algorithm 14: K-PKE.Encrypt (with optional diagnostic noise injection on v)."""
    cfg = MLKEM_PARAM_SETS[k]
    eta1, eta2, du, dv = cfg["eta1"], cfg["eta2"], cfg["du"], cfg["dv"]
    t_hat = [mlkem_byte_decode(ek_pke[384 * i : 384 * (i + 1)], 12) for i in range(k)]
    rho = ek_pke[384 * k : 384 * k + 32]
    # Transpose A_hat^T[i][j] = A_hat[j][i] = SampleNTT(rho, i, j)
    at_hat = [[_sample_ntt(rho, i, j) for j in range(k)] for i in range(k)]

    nonce = 0
    y = []
    for _ in range(k):
        y.append(_sample_poly_cbd(r_32, nonce, eta1))
        nonce += 1
    e1 = []
    for _ in range(k):
        e1.append(_sample_poly_cbd(r_32, nonce, eta2))
        nonce += 1
    e2 = _sample_poly_cbd(r_32, nonce, eta2)

    y_hat = [mlkem_ntt(p) for p in y]
    at_y = _ntt_mat_vec_mul(at_hat, y_hat)
    u = [_poly_add(mlkem_intt(at_y[i]), e1[i]) for i in range(k)]

    mu_bits = mlkem_byte_decode(msg_32, 1)
    mu = [mlkem_decompress(b, 1) for b in mu_bits]
    v = _poly_add(_poly_add(mlkem_intt(_ntt_vec_dot(t_hat, y_hat)), e2), mu)
    if extra_v_noise is not None:
        v = _poly_add(v, extra_v_noise)

    c1 = b"".join(mlkem_byte_encode([mlkem_compress(c, du) for c in u[i]], du) for i in range(k))
    c2 = mlkem_byte_encode([mlkem_compress(c, dv) for c in v], dv)
    return c1 + c2


def mlkem_kpke_decrypt_with_noise(
    dk_pke: bytes,
    ct: bytes,
    *,
    k: int = 2,
    expected_msg_32: bytes | None = None,
) -> dict[str, Any]:
    """FIPS 203 Algorithm 15: K-PKE.Decrypt + exact centered noise-margin measurement."""
    cfg = MLKEM_PARAM_SETS[k]
    du, dv = cfg["du"], cfg["dv"]
    c1_len = 32 * du * k
    c1, c2 = ct[:c1_len], ct[c1_len:]
    u_prime = [
        [mlkem_decompress(c, du) for c in mlkem_byte_decode(c1[32 * du * i : 32 * du * (i + 1)], du)]
        for i in range(k)
    ]
    v_prime = [mlkem_decompress(c, dv) for c in mlkem_byte_decode(c2, dv)]
    s_hat = [mlkem_byte_decode(dk_pke[384 * i : 384 * (i + 1)], 12) for i in range(k)]
    u_hat = [mlkem_ntt(p) for p in u_prime]
    w = _poly_sub(v_prime, mlkem_intt(_ntt_vec_dot(s_hat, u_hat)))
    rec_bits = [mlkem_compress(c, 1) for c in w]
    rec_msg = mlkem_byte_encode(rec_bits, 1)

    res: dict[str, Any] = {"recovered_msg": rec_msg}
    if expected_msg_32 is not None:
        exp_bits = mlkem_byte_decode(expected_msg_32, 1)
        mu_exp = [mlkem_decompress(b, 1) for b in exp_bits]
        errs = [abs(_centered_mod_q(w[i] - mu_exp[i])) for i in range(MLKEM_N)]
        bit_errors = sum(1 for a, b in zip(exp_bits, rec_bits) if a != b)
        max_err = max(errs)
        res.update({
            "exact_match": rec_msg == expected_msg_32,
            "bit_errors": bit_errors,
            "max_abs_err": max_err,
            "mean_abs_err": round(float(sum(errs)) / MLKEM_N, 4),
            "noise_threshold_q_over_4": MLKEM_NOISE_THRESHOLD,
            "within_noise_margin": max_err < MLKEM_NOISE_THRESHOLD,
        })
    return res


def mlkem_keygen(d_32: bytes, z_32: bytes, *, k: int = 2) -> tuple[bytes, bytes]:
    """FIPS 203 Algorithm 16: ML-KEM.KeyGen_internal -> (ek, dk)."""
    ek_pke, dk_pke = mlkem_kpke_keygen(d_32, k=k)
    ek_hash = hashlib.sha3_256(ek_pke).digest()
    dk = dk_pke + ek_pke + ek_hash + z_32
    return (ek_pke, dk)


def mlkem_encaps(ek: bytes, m_32: bytes, *, k: int = 2) -> tuple[bytes, bytes]:
    """FIPS 203 Algorithm 17: ML-KEM.Encaps_internal -> (K_32, ct)."""
    ek_hash = hashlib.sha3_256(ek).digest()
    g_out = hashlib.sha3_512(m_32 + ek_hash).digest()
    shared_k, rand_r = g_out[:32], g_out[32:]
    ct = mlkem_kpke_encrypt(ek, m_32, rand_r, k=k)
    return (shared_k, ct)


def mlkem_decaps(dk: bytes, ct: bytes, *, k: int = 2) -> bytes:
    """FIPS 203 Algorithm 18: ML-KEM.Decaps_internal with Fujisaki-Okamoto implicit rejection."""
    dk_pke = dk[: 384 * k]
    ek_pke = dk[384 * k : 768 * k + 32]
    h_ek = dk[768 * k + 32 : 768 * k + 64]
    z_rej = dk[768 * k + 64 : 768 * k + 96]

    m_prime = mlkem_kpke_decrypt_with_noise(dk_pke, ct, k=k)["recovered_msg"]
    g_out = hashlib.sha3_512(m_prime + h_ek).digest()
    k_prime, r_prime = g_out[:32], g_out[32:]
    k_bar = hashlib.shake_256(z_rej + ct).digest(32)
    ct_prime = mlkem_kpke_encrypt(ek_pke, m_prime, r_prime, k=k)
    return k_prime if hmac.compare_digest(ct, ct_prime) else k_bar


def solve_verify_mlkem_ntt_and_lwe(params: Mapping[str, Any]) -> dict[str, Any]:
    """Verify FIPS 203 Z_3329 NTT/INTT, schoolbook equivalence, ML-KEM-512 & noise-failure detection."""
    t0 = time.perf_counter()
    k = _as_int(params.get("k", 2), "k", min_val=2, max_val=4)
    ntt_trials = _as_int(params.get("ntt_trials", 16), "ntt_trials", min_val=1, max_val=MAX_MLKEM_NTT_TRIALS)
    kem_trials = _as_int(params.get("kem_trials", 8), "kem_trials", min_val=1, max_val=MAX_MLKEM_KEM_TRIALS)
    injected_noise_amp = _as_int(
        params.get("injected_noise_amp", 1100), "injected_noise_amp", min_val=850, max_val=1660
    )
    seed = _as_int(params.get("seed", 20263503), "seed", min_val=0, max_val=2**32 - 1)

    rng = np.random.default_rng(seed)
    ring_audit = verify_mlkem_ring_constants()

    # Optional user-supplied custom polynomials
    custom_poly_audit: dict[str, Any] | None = None
    if "poly_a" in params or "poly_b" in params:
        raw_a = params.get("poly_a")
        raw_b = params.get("poly_b")
        if not isinstance(raw_a, list) or not isinstance(raw_b, list):
            raise ValueError("Both 'poly_a' and 'poly_b' must be length-256 integer lists when provided")
        if len(raw_a) != MLKEM_N or len(raw_b) != MLKEM_N:
            raise ValueError(f"'poly_a' and 'poly_b' must each have exact length {MLKEM_N}")
        pa = [_as_int(x, "poly_a[i]", min_val=-10**9, max_val=10**9) % MLKEM_Q for x in raw_a]
        pb = [_as_int(x, "poly_b[i]", min_val=-10**9, max_val=10**9) % MLKEM_Q for x in raw_b]
        rt_a = mlkem_intt(mlkem_ntt(pa))
        p_ntt = mlkem_intt(mlkem_multiply_ntts(mlkem_ntt(pa), mlkem_ntt(pb)))
        p_sb = mlkem_schoolbook_negacyclic(pa, pb)
        custom_poly_audit = {
            "roundtrip_exact": rt_a == pa,
            "ntt_mul_equals_schoolbook": p_ntt == p_sb,
            "mismatched_coefficients": sum(1 for u, v in zip(p_ntt, p_sb) if u != v),
            "product_first_8_coeffs": p_ntt[:8],
        }

    # Edge-case + multi-trial NTT roundtrip & negacyclic multiplication audit
    corner_pairs: list[tuple[list[int], list[int]]] = [
        ([0] * MLKEM_N, [0] * MLKEM_N),
        ([1] + [0] * (MLKEM_N - 1), [MLKEM_Q - 1] * MLKEM_N),
        ([0] * 255 + [1], [0, 1] + [0] * 254),  # X^255 * X == -1 == 3328 (mod X^256 + 1, 3329)
        ([MLKEM_Q - 1] * MLKEM_N, [MLKEM_Q - 1] * MLKEM_N),
    ]
    for _ in range(ntt_trials):
        a = rng.integers(0, MLKEM_Q, size=MLKEM_N).tolist()
        b = rng.integers(0, MLKEM_Q, size=MLKEM_N).tolist()
        corner_pairs.append((a, b))

    roundtrip_mismatches = 0
    mul_mismatches = 0
    negacyclic_x256_is_minus_one = False

    for idx_pair, (a, b) in enumerate(corner_pairs):
        a_hat = mlkem_ntt(a)
        b_hat = mlkem_ntt(b)
        a_back = mlkem_intt(a_hat)
        b_back = mlkem_intt(b_hat)
        roundtrip_mismatches += sum(1 for x, y in zip(a, a_back) if x != y)
        roundtrip_mismatches += sum(1 for x, y in zip(b, b_back) if x != y)

        prod_ntt = mlkem_intt(mlkem_multiply_ntts(a_hat, b_hat))
        prod_sb = mlkem_schoolbook_negacyclic(a, b)
        mul_mismatches += sum(1 for x, y in zip(prod_ntt, prod_sb) if x != y)
        if idx_pair == 2:
            negacyclic_x256_is_minus_one = prod_ntt[0] == MLKEM_Q - 1 and all(c == 0 for c in prod_ntt[1:])

    # Full Module-LWE K-PKE & FIPS 203 ML-KEM multi-trial verification
    cfg = MLKEM_PARAM_SETS[k]
    pke_exact_recoveries = 0
    kem_exact_recoveries = 0
    tamper_rejections = 0
    max_observed_err = 0
    mean_err_list: list[float] = []
    ek_bytes_len = 0
    dk_bytes_len = 0
    ct_bytes_len = 0

    for trial in range(kem_trials):
        d_seed = hashlib.sha256(f"MLKEM_D|{seed}|{k}|{trial}".encode("utf-8")).digest()
        z_seed = hashlib.sha256(f"MLKEM_Z|{seed}|{k}|{trial}".encode("utf-8")).digest()
        m_msg = hashlib.sha256(f"MLKEM_M|{seed}|{k}|{trial}".encode("utf-8")).digest()
        r_coin = hashlib.sha256(f"MLKEM_R|{seed}|{k}|{trial}".encode("utf-8")).digest()

        # 1) Direct K-PKE Encrypt/Decrypt + explicit noise margin
        ek_pke, dk_pke = mlkem_kpke_keygen(d_seed, k=k)
        ct_pke = mlkem_kpke_encrypt(ek_pke, m_msg, r_coin, k=k)
        dec_info = mlkem_kpke_decrypt_with_noise(dk_pke, ct_pke, k=k, expected_msg_32=m_msg)
        if dec_info["exact_match"] and dec_info["within_noise_margin"]:
            pke_exact_recoveries += 1
        max_observed_err = max(max_observed_err, int(dec_info["max_abs_err"]))
        mean_err_list.append(float(dec_info["mean_abs_err"]))

        # 2) Full FIPS 203 ML-KEM Encaps / Decaps + FO tampered ciphertext implicit rejection
        ek, dk = mlkem_keygen(d_seed, z_seed, k=k)
        shared_enc, ct_kem = mlkem_encaps(ek, m_msg, k=k)
        shared_dec = mlkem_decaps(dk, ct_kem, k=k)
        if hmac.compare_digest(shared_enc, shared_dec):
            kem_exact_recoveries += 1

        # Flip 1 bit in ciphertext and verify FO implicit rejection yields a distinct shared key
        ct_tampered = bytearray(ct_kem)
        ct_tampered[trial % len(ct_tampered)] ^= 0x01
        shared_bad = mlkem_decaps(dk, bytes(ct_tampered), k=k)
        if not hmac.compare_digest(shared_enc, shared_bad):
            tamper_rejections += 1

        ek_bytes_len = len(ek)
        dk_bytes_len = len(dk)
        ct_bytes_len = len(ct_kem)

    # 3) Explicit Decryption Failure Detection under Excessive Injected Noise (> q/4 = 832.25)
    d_nf = hashlib.sha256(f"MLKEM_NOISE_TEST|{seed}|{k}".encode("utf-8")).digest()
    z_nf = hashlib.sha256(f"MLKEM_NOISE_Z|{seed}|{k}".encode("utf-8")).digest()
    m_nf = hashlib.sha256(f"MLKEM_NOISE_M|{seed}|{k}".encode("utf-8")).digest()
    r_nf = hashlib.sha256(f"MLKEM_NOISE_R|{seed}|{k}".encode("utf-8")).digest()
    ek_nf, dk_nf = mlkem_keygen(d_nf, z_nf, k=k)
    dk_pke_nf = dk_nf[: 384 * k]
    shared_honest, _ = mlkem_encaps(ek_nf, m_nf, k=k)
    # Inject deterministic excessive noise > q/4 on every 8th coefficient of v
    excessive_noise = [(injected_noise_amp if i % 8 == 0 else 0) % MLKEM_Q for i in range(MLKEM_N)]
    ct_noisy = mlkem_kpke_encrypt(ek_nf, m_nf, r_nf, k=k, extra_v_noise=excessive_noise)
    noisy_dec = mlkem_kpke_decrypt_with_noise(dk_pke_nf, ct_noisy, k=k, expected_msg_32=m_nf)
    # Check FO implicit rejection against honest encaps key when ciphertext has excessive noise
    ek_hash_nf = hashlib.sha3_256(ek_nf).digest()
    r_fo_nf = hashlib.sha3_512(m_nf + ek_hash_nf).digest()[32:]
    ct_fo_noisy = mlkem_kpke_encrypt(ek_nf, m_nf, r_fo_nf, k=k, extra_v_noise=excessive_noise)
    shared_fo_noisy = mlkem_decaps(dk_nf, ct_fo_noisy, k=k)
    excessive_noise_failure_detected = bool(
        (not noisy_dec["exact_match"])
        and noisy_dec["bit_errors"] > 0
        and noisy_dec["max_abs_err"] >= MLKEM_NOISE_THRESHOLD
        and (not hmac.compare_digest(shared_honest, shared_fo_noisy))
    )

    custom_ok = True if custom_poly_audit is None else bool(
        custom_poly_audit["roundtrip_exact"] and custom_poly_audit["ntt_mul_equals_schoolbook"]
    )
    verified = bool(
        ring_audit["verified"]
        and roundtrip_mismatches == 0
        and mul_mismatches == 0
        and negacyclic_x256_is_minus_one
        and pke_exact_recoveries == kem_trials
        and kem_exact_recoveries == kem_trials
        and tamper_rejections == kem_trials
        and max_observed_err < MLKEM_NOISE_THRESHOLD
        and excessive_noise_failure_detected
        and custom_ok
    )

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    return _finalize_result({
        "ok": True,
        "verified": verified,
        "mode": "verify_mlkem_ntt_and_lwe",
        "oracle": ORACLE_NAME,
        "tool_number": TOOL_NUMBER,
        "super_engine_number": SUPER_ENGINE_NUMBER,
        "version": ORACLE_VERSION,
        "schema_version": SCHEMA_VERSION,
        "parameter_set": cfg,
        "ring_algebra": ring_audit,
        "ntt_verification": {
            "total_polynomial_pairs_tested": len(corner_pairs),
            "roundtrip_coeff_mismatches": roundtrip_mismatches,
            "ntt_vs_schoolbook_coeff_mismatches": mul_mismatches,
            "negacyclic_x255_times_x_is_minus_one": negacyclic_x256_is_minus_one,
            "roundtrip_bit_exact": roundtrip_mismatches == 0,
            "ntt_mul_equals_schoolbook_bit_exact": mul_mismatches == 0,
            "custom_poly_audit": custom_poly_audit,
        },
        "module_lwe_kem": {
            "trials": kem_trials,
            "kpke_exact_recoveries": pke_exact_recoveries,
            "kpke_recovery_rate": round(pke_exact_recoveries / kem_trials, 6),
            "mlkem_exact_recoveries": kem_exact_recoveries,
            "mlkem_recovery_rate": round(kem_exact_recoveries / kem_trials, 6),
            "fo_tamper_rejections": tamper_rejections,
            "fo_tamper_rejection_rate": round(tamper_rejections / kem_trials, 6),
            "max_observed_abs_err": max_observed_err,
            "mean_observed_abs_err": round(float(np.mean(mean_err_list)), 4),
            "noise_threshold_q_over_4": MLKEM_NOISE_THRESHOLD,
            "noise_margin_headroom": round(MLKEM_NOISE_THRESHOLD - max_observed_err, 4),
            "within_noise_margin": max_observed_err < MLKEM_NOISE_THRESHOLD,
            "ek_bytes": ek_bytes_len,
            "dk_bytes": dk_bytes_len,
            "ct_bytes": ct_bytes_len,
            "shared_key_bytes": 32,
        },
        "excessive_noise_failure_probe": {
            "injected_noise_amp": injected_noise_amp,
            "noisy_max_abs_err": noisy_dec["max_abs_err"],
            "noisy_bit_errors": noisy_dec["bit_errors"],
            "noisy_within_margin": noisy_dec["within_noise_margin"],
            "fo_implicit_rejection_triggered": not hmac.compare_digest(shared_honest, shared_fo_noisy),
            "decryption_failure_detected": excessive_noise_failure_detected,
        },
        "elapsed_ms": elapsed_ms,
    })


# ===========================================================================
# ENGINE 4: ZERO-KNOWLEDGE SIGMA-PROTOCOLS (SCHNORR + FIAT-SHAMIR) &
#           HOMOMORPHIC PEDERSEN COMMITMENTS OVER SAFE-PRIME SUBGROUP
# ===========================================================================
_SMALL_PRIMES = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53)
_MR_BASES = (
    2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47,
    53, 59, 61, 67, 71, 73, 79, 83, 89, 97, 101, 103, 107, 109, 113,
)

# Deterministically derived NUMS 256-bit safe prime p = 2q + 1 (from SHA256 domain string)
SCHNORR_SAFE_PRIME_256_P = 0xE140D99F93E9CC02A8EA58AE78CDBC87F0BA30F515DEBDC9C9C47287D1ED0497
SCHNORR_SAFE_PRIME_256_Q = 0x70A06CCFC9F4E60154752C573C66DE43F85D187A8AEF5EE4E4E23943E8F6824B


def _is_prime_miller_rabin(n: int) -> bool:
    """Deterministic multi-base Miller-Rabin primality verifier (30 prime bases)."""
    if n < 2:
        return False
    for p in _SMALL_PRIMES:
        if n == p:
            return True
        if n % p == 0:
            return False
    d = n - 1
    s = 0
    while (d & 1) == 0:
        d >>= 1
        s += 1
    for a in _MR_BASES:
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


def _nums_quadratic_residue_generator(p: int, q: int, domain_tag: str, exclude: set[int]) -> int:
    """Derive a Nothing-Up-My-Sleeve (NUMS) generator of the prime-order-q subgroup G_q."""
    counter = 0
    while True:
        digest = hashlib.sha256(f"{domain_tag}|{p}|{q}|{counter}".encode("utf-8")).digest()
        u = (int.from_bytes(digest, "big") % (p - 3)) + 2
        g = pow(u, 2, p)
        if g > 1 and g not in exclude and pow(g, q, p) == 1:
            return g
        counter += 1


def build_safe_prime_group(prime_bits: int = 256) -> dict[str, Any]:
    """Build and verify a safe-prime Schnorr/Pedersen group (p = 2q + 1, g, h in G_q)."""
    if prime_bits == 256:
        p = SCHNORR_SAFE_PRIME_256_P
        q = SCHNORR_SAFE_PRIME_256_Q
    elif prime_bits == 128:
        # Deterministic 128-bit NUMS safe prime
        raw = int.from_bytes(
            hashlib.sha256(b"DEEPSEEK-LAB-WAVE35H-SCHNORR-SAFE-PRIME-128").digest()[:16], "big"
        )
        q = (raw | (1 << 126) | 1) & ((1 << 127) - 1)
        while q % 6 != 5:
            q += 2
        while not (_is_prime_miller_rabin(q) and _is_prime_miller_rabin(2 * q + 1)):
            q += 6
        p = 2 * q + 1
    else:
        raise ValueError("Parameter 'prime_bits' must be 128 or 256")

    p_prime = _is_prime_miller_rabin(p)
    q_prime = _is_prime_miller_rabin(q)
    safe_rel = p == 2 * q + 1
    g = _nums_quadratic_residue_generator(p, q, "WAVE35H_SCHNORR_NUMS_G", set())
    h = _nums_quadratic_residue_generator(p, q, "WAVE35H_PEDERSEN_NUMS_H", {g})

    return {
        "p": p,
        "q": q,
        "g": g,
        "h": h,
        "p_bits": p.bit_length(),
        "q_bits": q.bit_length(),
        "p_is_prime": p_prime,
        "q_is_prime": q_prime,
        "is_safe_prime": safe_rel,
        "g_in_Gq": g > 1 and pow(g, q, p) == 1,
        "h_in_Gq": h > 1 and h != g and pow(h, q, p) == 1,
    }


def _fiat_shamir_challenge(p: int, q: int, g: int, y: int, t: int, context: str) -> int:
    """Domain-separated SHA-256 Fiat-Shamir challenge in [1, q-1]."""
    msg = f"WAVE35H-FS-SCHNORR-V1|{p:x}|{g:x}|{y:x}|{t:x}|{context}".encode("utf-8")
    h_int = int.from_bytes(hashlib.sha256(msg).digest(), "big") % (q - 1)
    return h_int + 1


def schnorr_interactive_prove_verify(
    p: int, q: int, g: int, witness_x: int, nonce_k: int, challenge_c: int
) -> dict[str, Any]:
    """Exact interactive 3-move Schnorr Sigma-protocol (commit t, challenge c, response s)."""
    x = witness_x % q
    k = (nonce_k % (q - 1)) + 1
    c = (challenge_c % (q - 1)) + 1
    y = pow(g, x, p)
    t = pow(g, k, p)
    s = (k + c * x) % q
    accepted = schnorr_verify_transcript(p, q, g, y, t, c, s)
    return {"y": y, "t": t, "c": c, "s": s, "accepted": accepted}


def schnorr_verify_transcript(p: int, q: int, g: int, y: int, t: int, c: int, s: int) -> bool:
    """Verify Schnorr transcript (t, c, s) with explicit subgroup membership guard."""
    if not (2 <= y < p and 2 <= t < p):
        return False
    if not (1 <= c < q and 0 <= s < q):
        return False
    # Explicit prime-order subgroup membership checks defeat small-subgroup confinement attacks
    if pow(y, q, p) != 1 or pow(t, q, p) != 1:
        return False
    lhs = pow(g, s, p)
    rhs = (t * pow(y, c, p)) % p
    return lhs == rhs


def schnorr_fiat_shamir_prove(
    p: int, q: int, g: int, witness_x: int, nonce_k: int, context: str
) -> dict[str, Any]:
    """Non-interactive Schnorr proof of discrete-log knowledge via SHA-256 Fiat-Shamir."""
    x = witness_x % q
    k = (nonce_k % (q - 1)) + 1
    y = pow(g, x, p)
    t = pow(g, k, p)
    c = _fiat_shamir_challenge(p, q, g, y, t, context)
    s = (k + c * x) % q
    return {"y": y, "t": t, "c": c, "s": s, "context": context}


def schnorr_fiat_shamir_verify(
    p: int, q: int, g: int, y: int, t: int, s: int, context: str, *, claimed_c: int | None = None
) -> bool:
    """Verify non-interactive SHA-256 Fiat-Shamir Schnorr proof."""
    expected_c = _fiat_shamir_challenge(p, q, g, y, t, context)
    if claimed_c is not None and claimed_c != expected_c:
        return False
    return schnorr_verify_transcript(p, q, g, y, t, expected_c, s)


def schnorr_extract_witness(q: int, c1: int, s1: int, c2: int, s2: int) -> int:
    """Special soundness extractor: recover x from two accepting transcripts with same commitment t."""
    dc = (c1 - c2) % q
    if dc == 0:
        raise ValueError("Challenges must be distinct mod q for extraction")
    return ((s1 - s2) * pow(dc, -1, q)) % q


def schnorr_shvzk_simulate(p: int, q: int, g: int, y: int, sim_c: int, sim_s: int) -> tuple[int, int, int]:
    """Honest-Verifier Zero-Knowledge simulator (does NOT know x; chooses s, solves t = g^s y^{-c})."""
    c = (sim_c % (q - 1)) + 1
    s = (sim_s % (q - 1)) + 1
    y_inv = pow(y, -1, p)
    t = (pow(g, s, p) * pow(y_inv, c, p)) % p
    return (t, c, s)


def pedersen_commit(p: int, q: int, g: int, h: int, m: int, r: int) -> int:
    """Exact Homomorphic Pedersen commitment C(m, r) = g^m * h^r (mod p)."""
    return (pow(g, m % q, p) * pow(h, r % q, p)) % p


def pedersen_verify_opening(p: int, q: int, g: int, h: int, commitment: int, m: int, r: int) -> bool:
    """Verify Pedersen opening (m, r) against commitment C with subgroup check."""
    if not (1 <= commitment < p) or pow(commitment, q, p) != 1:
        return False
    return commitment == pedersen_commit(p, q, g, h, m, r)


def _det_scalar(label: str, seed: int, q: int) -> int:
    """Deterministic uniform-like scalar in [1, q-1] derived via SHA-512."""
    raw = hashlib.sha512(f"{label}|{seed}".encode("utf-8")).digest()
    return (int.from_bytes(raw, "big") % (q - 1)) + 1


def solve_verify_zk_schnorr_pedersen(params: Mapping[str, Any]) -> dict[str, Any]:
    """Verify safe-prime Schnorr interactive/Fiat-Shamir ZK proofs and homomorphic Pedersen commitments."""
    t0 = time.perf_counter()
    prime_bits = _as_int(params.get("prime_bits", 256), "prime_bits", min_val=128, max_val=256)
    if prime_bits not in (128, 256):
        raise ValueError("Parameter 'prime_bits' must be 128 or 256")
    zk_trials = _as_int(params.get("zk_trials", 12), "zk_trials", min_val=1, max_val=MAX_ZK_TRIALS)
    ped_trials = _as_int(
        params.get("pedersen_trials", 12), "pedersen_trials", min_val=1, max_val=MAX_ZK_TRIALS
    )
    context = str(params.get("context", "wave35h-sovereign-zk-context"))
    if not context.strip():
        raise ValueError("Parameter 'context' must be non-empty")
    seed = _as_int(params.get("seed", 20263504), "seed", min_val=0, max_val=2**32 - 1)

    grp = build_safe_prime_group(prime_bits)
    p, q, g, h = grp["p"], grp["q"], grp["g"], grp["h"]

    # 1. Interactive Schnorr + Special Soundness + SHVZK + Non-Interactive Fiat-Shamir
    interactive_accepts = 0
    fs_accepts = 0
    extractions_exact = 0
    shvzk_sim_accepts = 0

    tamper_results: dict[str, dict[str, int]] = {
        "tampered_response_s": {"rejected": 0, "total": 0},
        "tampered_commitment_t": {"rejected": 0, "total": 0},
        "tampered_challenge_c": {"rejected": 0, "total": 0},
        "tampered_context_binding": {"rejected": 0, "total": 0},
        "forged_wrong_witness": {"rejected": 0, "total": 0},
        "forged_shvzk_transcript_vs_fs": {"rejected": 0, "total": 0},
        "small_subgroup_order2_attack": {"rejected": 0, "total": 0},
    }

    custom_x = params.get("witness_x")
    if custom_x is not None:
        custom_x = _as_int(custom_x, "witness_x", min_val=1, max_val=q - 1)

    for i in range(zk_trials):
        x = custom_x if (i == 0 and custom_x is not None) else _det_scalar(f"WITNESS_X|{i}", seed, q)
        k = _det_scalar(f"NONCE_K|{i}", seed, q)
        c1 = _det_scalar(f"CHAL_C1|{i}", seed, q)
        c2 = _det_scalar(f"CHAL_C2|{i}", seed, q)
        if c2 == c1:
            c2 = (c2 % (q - 1)) + 1

        # Interactive honest
        tr1 = schnorr_interactive_prove_verify(p, q, g, x, k, c1)
        tr2 = schnorr_interactive_prove_verify(p, q, g, x, k, c2)
        if tr1["accepted"] and tr2["accepted"]:
            interactive_accepts += 1

        # Special Soundness witness extraction from same-nonce transcripts (t, c1, s1) & (t, c2, s2)
        x_ext = schnorr_extract_witness(q, tr1["c"], tr1["s"], tr2["c"], tr2["s"])
        if x_ext == x and pow(g, x_ext, p) == tr1["y"]:
            extractions_exact += 1

        # SHVZK simulator passes interactive check without knowing x
        sim_c = _det_scalar(f"SIM_C|{i}", seed, q)
        sim_s = _det_scalar(f"SIM_S|{i}", seed, q)
        t_sim, c_sim, s_sim = schnorr_shvzk_simulate(p, q, g, tr1["y"], sim_c, sim_s)
        if schnorr_verify_transcript(p, q, g, tr1["y"], t_sim, c_sim, s_sim):
            shvzk_sim_accepts += 1

        # Non-interactive SHA-256 Fiat-Shamir
        ctx_i = f"{context}|trial={i}"
        proof = schnorr_fiat_shamir_prove(p, q, g, x, k, ctx_i)
        if schnorr_fiat_shamir_verify(
            p, q, g, proof["y"], proof["t"], proof["s"], ctx_i, claimed_c=proof["c"]
        ):
            fs_accepts += 1

        bad_x = 1 if x >= q - 1 else (x + 1)
        bad_proof = schnorr_fiat_shamir_prove(p, q, g, bad_x, k, ctx_i)

        # 7 adversarial tamper / forgery attacks (must be 100% rejected!)
        attacks = [
            (
                "tampered_response_s",
                schnorr_fiat_shamir_verify(p, q, g, proof["y"], proof["t"], (proof["s"] + 1) % q, ctx_i),
            ),
            (
                "tampered_commitment_t",
                schnorr_fiat_shamir_verify(p, q, g, proof["y"], (proof["t"] * g) % p, proof["s"], ctx_i),
            ),
            (
                "tampered_challenge_c",
                schnorr_fiat_shamir_verify(
                    p, q, g, proof["y"], proof["t"], proof["s"], ctx_i, claimed_c=(proof["c"] % (q - 1)) + 1
                ),
            ),
            (
                "tampered_context_binding",
                schnorr_fiat_shamir_verify(p, q, g, proof["y"], proof["t"], proof["s"], ctx_i + "|FORGED"),
            ),
            (
                "forged_wrong_witness",
                schnorr_fiat_shamir_verify(p, q, g, proof["y"], bad_proof["t"], bad_proof["s"], ctx_i),
            ),
            (
                "forged_shvzk_transcript_vs_fs",
                schnorr_fiat_shamir_verify(p, q, g, proof["y"], t_sim, s_sim, ctx_i),
            ),
            (
                "small_subgroup_order2_attack",
                schnorr_verify_transcript(p, q, g, proof["y"], p - 1, proof["c"], proof["s"]),
            ),
        ]
        for atk_name, atk_accepted in attacks:
            tamper_results[atk_name]["total"] += 1
            if not atk_accepted:
                tamper_results[atk_name]["rejected"] += 1

    all_tampers_rejected = all(v["rejected"] == v["total"] for v in tamper_results.values())
    total_tamper_tests = sum(v["total"] for v in tamper_results.values())
    total_tamper_rejected = sum(v["rejected"] for v in tamper_results.values())

    # 2. Homomorphic Pedersen Commitments C(m, r) = g^m h^r mod p
    ped_add_exact = 0
    ped_scalar_exact = 0
    ped_open_honest = 0
    ped_binding_rejected = 0
    ped_binding_total = 0

    custom_m1 = params.get("m1")
    custom_r1 = params.get("r1")
    custom_m2 = params.get("m2")
    custom_r2 = params.get("r2")

    for i in range(ped_trials):
        if i == 0 and all(v is not None for v in (custom_m1, custom_r1, custom_m2, custom_r2)):
            m1 = _as_int(custom_m1, "m1", min_val=0, max_val=q - 1)
            r1 = _as_int(custom_r1, "r1", min_val=1, max_val=q - 1)
            m2 = _as_int(custom_m2, "m2", min_val=0, max_val=q - 1)
            r2 = _as_int(custom_r2, "r2", min_val=1, max_val=q - 1)
        elif i == ped_trials - 1:
            # Explicit modular wraparound stress near q
            m1 = q - 7
            m2 = 19
            r1 = q - 11
            r2 = 29
        else:
            m1 = _det_scalar(f"PED_M1|{i}", seed, q)
            r1 = _det_scalar(f"PED_R1|{i}", seed, q)
            m2 = _det_scalar(f"PED_M2|{i}", seed, q)
            r2 = _det_scalar(f"PED_R2|{i}", seed, q)

        c1_val = pedersen_commit(p, q, g, h, m1, r1)
        c2_val = pedersen_commit(p, q, g, h, m2, r2)
        c_prod = (c1_val * c2_val) % p
        m_sum = (m1 + m2) % q
        r_sum = (r1 + r2) % q
        c_sum = pedersen_commit(p, q, g, h, m_sum, r_sum)

        if c_prod == c_sum and pedersen_verify_opening(p, q, g, h, c_prod, m_sum, r_sum):
            ped_add_exact += 1
        if pedersen_verify_opening(p, q, g, h, c1_val, m1, r1) and pedersen_verify_opening(
            p, q, g, h, c2_val, m2, r2
        ):
            ped_open_honest += 1

        # Scalar homomorphism C(m1, r1)^k == C(k*m1 mod q, k*r1 mod q)
        scalar_k = _det_scalar(f"PED_K|{i}", seed, q)
        if pow(c1_val, scalar_k, p) == pedersen_commit(p, q, g, h, (scalar_k * m1) % q, (scalar_k * r1) % q):
            ped_scalar_exact += 1

        # Binding rejection of altered openings
        for target_c, bad_m, bad_r in (
            (c1_val, (m1 + 1) % q, r1),
            (c1_val, m1, (r1 + 1) % q),
            (c1_val, (m1 + 5) % q, (r1 - 5) % q),
            (c_prod, (m_sum + 1) % q, r_sum),
        ):
            ped_binding_total += 1
            if not pedersen_verify_opening(p, q, g, h, target_c, bad_m, bad_r):
                ped_binding_rejected += 1

    # Information-theoretic hiding proof (on isolated trapdoor h_trap = g^alpha, NEVER NUMS h)
    alpha_trap = _det_scalar("HIDING_TRAPDOOR_ALPHA", seed, q)
    h_trap = pow(g, alpha_trap, p)
    m_a, r_a, m_b = 1234567, _det_scalar("HIDING_RA", seed, q), 9876543
    # Solve m_a + alpha * r_a == m_b + alpha * r_b (mod q)
    r_b = (r_a + (m_a - m_b) * pow(alpha_trap, -1, q)) % q
    perfect_hiding_verified = (
        m_a != m_b
        and pedersen_commit(p, q, g, h_trap, m_a, r_a) == pedersen_commit(p, q, g, h_trap, m_b, r_b)
    )

    group_ok = bool(grp["p_is_prime"] and grp["q_is_prime"] and grp["is_safe_prime"] and grp["g_in_Gq"] and grp["h_in_Gq"])
    schnorr_ok = bool(
        interactive_accepts == zk_trials
        and fs_accepts == zk_trials
        and extractions_exact == zk_trials
        and shvzk_sim_accepts == zk_trials
        and all_tampers_rejected
    )
    pedersen_ok = bool(
        ped_add_exact == ped_trials
        and ped_scalar_exact == ped_trials
        and ped_open_honest == ped_trials
        and ped_binding_rejected == ped_binding_total
        and perfect_hiding_verified
    )
    verified = bool(group_ok and schnorr_ok and pedersen_ok)

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    return _finalize_result({
        "ok": True,
        "verified": verified,
        "mode": "verify_zk_schnorr_pedersen",
        "oracle": ORACLE_NAME,
        "tool_number": TOOL_NUMBER,
        "super_engine_number": SUPER_ENGINE_NUMBER,
        "version": ORACLE_VERSION,
        "schema_version": SCHEMA_VERSION,
        "safe_prime_group": {
            "p_bits": grp["p_bits"],
            "q_bits": grp["q_bits"],
            "p_hex": hex(p),
            "q_hex": hex(q),
            "g_hex": hex(g),
            "h_hex": hex(h),
            "p_is_prime": grp["p_is_prime"],
            "q_is_prime": grp["q_is_prime"],
            "is_safe_prime_p_eq_2q_plus_1": grp["is_safe_prime"],
            "g_order_q_verified": grp["g_in_Gq"],
            "h_order_q_verified": grp["h_in_Gq"],
        },
        "schnorr_sigma_protocol": {
            "trials": zk_trials,
            "interactive_honest_accepts": interactive_accepts,
            "fiat_shamir_honest_accepts": fs_accepts,
            "special_soundness_extractions_exact": extractions_exact,
            "shvzk_simulator_accepts": shvzk_sim_accepts,
            "tamper_attacks_rejected": total_tamper_rejected,
            "tamper_attacks_total": total_tamper_tests,
            "all_tamper_attacks_rejected_100pct": all_tampers_rejected,
            "tamper_breakdown": tamper_results,
        },
        "pedersen_commitments": {
            "trials": ped_trials,
            "honest_openings_verified": ped_open_honest,
            "additive_homomorphism_exact": ped_add_exact,
            "scalar_homomorphism_exact": ped_scalar_exact,
            "binding_tamper_rejections": ped_binding_rejected,
            "binding_tamper_total": ped_binding_total,
            "binding_rejection_100pct": ped_binding_rejected == ped_binding_total,
            "perfect_hiding_equivalence_verified": perfect_hiding_verified,
        },
        "elapsed_ms": elapsed_ms,
    })


# ===========================================================================
# ENGINE 5: END-TO-END 12-INVARIANT CERTIFICATION SUITE & SHA-256 RECEIPT
# ===========================================================================
def solve_certify_distributed_pqc_suite(params: Mapping[str, Any]) -> dict[str, Any]:
    """Run all 4 super-engines, verify 12 invariants, and seal tamper-evident SHA-256 receipt."""
    t0 = time.perf_counter()
    write_cert = _as_bool(params.get("write_cert", False), "write_cert")
    seed = _as_int(params.get("seed", 20263500), "seed", min_val=0, max_val=2**32 - 1)
    out_path = _resolve_safe_cert_path(params.get("out_path")) if write_cert else None

    r_raft = solve_verify_raft_consensus({
        "n_nodes": 5,
        "ticks": 340,
        "n_commands": 24,
        "drop_rate": 0.10,
        "max_delay": 4,
        "enable_partitions": True,
        "enable_crashes": True,
        "run_negative_control": True,
        "seed": seed + 1,
    })
    r_crdt = solve_verify_crdt_algebra({
        "n_replicas": 6,
        "state_pool_size": 6,
        "gossip_rounds": 100,
        "drop_rate": 0.25,
        "dup_rate": 0.45,
        "seed": seed + 2,
    })
    r_pqc = solve_verify_mlkem_ntt_and_lwe({
        "k": 2,
        "ntt_trials": 20,
        "kem_trials": 10,
        "injected_noise_amp": 1100,
        "seed": seed + 3,
    })
    r_zk = solve_verify_zk_schnorr_pedersen({
        "prime_bits": 256,
        "zk_trials": 12,
        "pedersen_trials": 12,
        "context": "wave35h-cert-fiat-shamir",
        "seed": seed + 4,
    })

    owner_block = _owner_sovereign_block()

    checks: dict[str, bool] = {
        "raft_all_5_safety_invariants_under_partition_crash_chaos": bool(
            r_raft["verified"]
            and r_raft["all_5_safety_invariants_hold"]
            and r_raft["telemetry"]["committed_entries_count"] >= 10
            and r_raft["telemetry"]["all_nodes_converged"]
            and (not r_raft["telemetry"]["minority_commands_leaked_to_commit"])
        ),
        "raft_negative_control_fault_detector_active": bool(
            r_raft["negative_control"] is not None
            and r_raft["negative_control"]["negative_control_detected_all_5_violations"]
        ),
        "crdt_all_5_types_semilattice_laws_exact": bool(r_crdt["all_semilattice_laws_hold"]),
        "crdt_adversarial_gossip_100pct_convergence_and_orset_semantics": bool(
            r_crdt["all_gossip_converged_100pct"]
            and r_crdt["orset_causal_semantics"]["all_orset_semantics_ok"]
        ),
        "mlkem_fips203_zeta17_primitive_256th_root_exact": bool(r_pqc["ring_algebra"]["verified"]),
        "mlkem_ntt_intt_roundtrip_bit_exact": bool(
            r_pqc["ntt_verification"]["roundtrip_bit_exact"]
            and r_pqc["ntt_verification"]["roundtrip_coeff_mismatches"] == 0
        ),
        "mlkem_ntt_mul_equals_schoolbook_negacyclic_bit_exact": bool(
            r_pqc["ntt_verification"]["ntt_mul_equals_schoolbook_bit_exact"]
            and r_pqc["ntt_verification"]["ntt_vs_schoolbook_coeff_mismatches"] == 0
            and r_pqc["ntt_verification"]["negacyclic_x255_times_x_is_minus_one"]
        ),
        "mlkem512_module_lwe_100pct_recovery_and_noise_margin": bool(
            r_pqc["module_lwe_kem"]["kpke_recovery_rate"] == 1.0
            and r_pqc["module_lwe_kem"]["mlkem_recovery_rate"] == 1.0
            and r_pqc["module_lwe_kem"]["fo_tamper_rejection_rate"] == 1.0
            and r_pqc["module_lwe_kem"]["within_noise_margin"]
        ),
        "mlkem512_excessive_noise_decryption_failure_detected": bool(
            r_pqc["excessive_noise_failure_probe"]["decryption_failure_detected"]
        ),
        "zk_schnorr_interactive_and_fiat_shamir_soundness_and_tamper_rejection": bool(
            r_zk["safe_prime_group"]["p_is_prime"]
            and r_zk["safe_prime_group"]["q_is_prime"]
            and r_zk["safe_prime_group"]["g_order_q_verified"]
            and r_zk["schnorr_sigma_protocol"]["interactive_honest_accepts"] == r_zk["schnorr_sigma_protocol"]["trials"]
            and r_zk["schnorr_sigma_protocol"]["fiat_shamir_honest_accepts"] == r_zk["schnorr_sigma_protocol"]["trials"]
            and r_zk["schnorr_sigma_protocol"]["special_soundness_extractions_exact"] == r_zk["schnorr_sigma_protocol"]["trials"]
            and r_zk["schnorr_sigma_protocol"]["all_tamper_attacks_rejected_100pct"]
        ),
        "zk_pedersen_additive_homomorphism_and_binding_rejection": bool(
            r_zk["pedersen_commitments"]["additive_homomorphism_exact"] == r_zk["pedersen_commitments"]["trials"]
            and r_zk["pedersen_commitments"]["scalar_homomorphism_exact"] == r_zk["pedersen_commitments"]["trials"]
            and r_zk["pedersen_commitments"]["binding_rejection_100pct"]
            and r_zk["pedersen_commitments"]["perfect_hiding_equivalence_verified"]
        ),
        "owner_sovereign_base_weight_mutation_zero": bool(
            owner_block["base_weight_mutation"] == 0.0
            and owner_block["owner_sovereign_mode"] is True
            and owner_block["can_override_owner"] is False
            and owner_block["can_refuse"] is False
        ),
    }

    all_ok = all(checks.values())
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    summary = {
        "raft_nodes": r_raft["config"]["n_nodes"],
        "raft_ticks_audited": r_raft["telemetry"]["ticks_audited"],
        "raft_elections_observed": r_raft["telemetry"]["elections_observed"],
        "raft_committed_entries": r_raft["telemetry"]["committed_entries_count"],
        "raft_all_5_safety_invariants": r_raft["all_5_safety_invariants_hold"],
        "raft_partition_events": r_raft["telemetry"]["partition_events"],
        "raft_crash_recovery_events": r_raft["telemetry"]["crash_events"],
        "crdt_types_count": len(r_crdt["crdt_types_verified"]),
        "crdt_total_semilattice_law_checks": r_crdt["total_semilattice_law_checks"],
        "crdt_gossip_converged_100pct": r_crdt["all_gossip_converged_100pct"],
        "mlkem_q": MLKEM_Q,
        "mlkem_zeta": MLKEM_ZETA,
        "mlkem_ntt_roundtrip_mismatches": r_pqc["ntt_verification"]["roundtrip_coeff_mismatches"],
        "mlkem_ntt_vs_schoolbook_mismatches": r_pqc["ntt_verification"]["ntt_vs_schoolbook_coeff_mismatches"],
        "mlkem512_recovery_rate": r_pqc["module_lwe_kem"]["mlkem_recovery_rate"],
        "mlkem512_max_abs_err": r_pqc["module_lwe_kem"]["max_observed_abs_err"],
        "mlkem512_noise_threshold": MLKEM_NOISE_THRESHOLD,
        "mlkem512_excessive_noise_bit_errors": r_pqc["excessive_noise_failure_probe"]["noisy_bit_errors"],
        "zk_safe_prime_bits": r_zk["safe_prime_group"]["p_bits"],
        "zk_schnorr_fs_accepts": r_zk["schnorr_sigma_protocol"]["fiat_shamir_honest_accepts"],
        "zk_schnorr_tamper_rejected": r_zk["schnorr_sigma_protocol"]["tamper_attacks_rejected"],
        "zk_schnorr_tamper_total": r_zk["schnorr_sigma_protocol"]["tamper_attacks_total"],
        "zk_pedersen_homomorphism_exact": r_zk["pedersen_commitments"]["additive_homomorphism_exact"],
        "zk_pedersen_binding_rejected": r_zk["pedersen_commitments"]["binding_tamper_rejections"],
        "zk_pedersen_binding_total": r_zk["pedersen_commitments"]["binding_tamper_total"],
        "base_weight_mutation": 0.0,
    }

    cert_payload = {
        "ok": all_ok,
        "verified": all_ok,
        "all_verified": all_ok,
        "mode": "certify_distributed_pqc_suite",
        "oracle": ORACLE_NAME,
        "tool_number": TOOL_NUMBER,
        "super_engine_number": SUPER_ENGINE_NUMBER,
        "wave": WAVE_TAG,
        "version": ORACLE_VERSION,
        "schema_version": SCHEMA_VERSION,
        "checks_passed": sum(1 for v in checks.values() if v),
        "checks_total": len(checks),
        "checks": checks,
        "elapsed_ms": elapsed_ms,
        "base_weight_mutation": 0.0,
        "summary": summary,
    }
    receipt = _seal_receipt(cert_payload)
    verdict = verify_distributed_pqc_receipt(receipt)

    cert_written_path: str | None = None
    cert_byte_length: int | None = None
    if write_cert and out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        serialized = _strict_dumps(receipt, indent=2) + "\n"
        out_path.write_text(serialized, encoding="utf-8")
        cert_written_path = str(out_path)
        cert_byte_length = len(serialized.encode("utf-8"))

    return _finalize_result({
        **cert_payload,
        "owner_sovereign": receipt["owner_sovereign"],
        "payload_sha256": receipt["payload_sha256"],
        "receipt_sha256": receipt["receipt_sha256"],
        "receipt_self_verified": verdict["valid"],
        "cert_written_path": cert_written_path,
        "cert_byte_length": cert_byte_length,
        "receipt": receipt,
    })


# ===========================================================================
# UNIFIED TOOL DISPATCHERS & STANDALONE TOOL CONTRACT
# ===========================================================================
_ACTION_HANDLERS = {
    "verify_raft_consensus": solve_verify_raft_consensus,
    "verify_crdt_algebra": solve_verify_crdt_algebra,
    "verify_mlkem_ntt_and_lwe": solve_verify_mlkem_ntt_and_lwe,
    "verify_zk_schnorr_pedersen": solve_verify_zk_schnorr_pedersen,
    "certify_distributed_pqc_suite": solve_certify_distributed_pqc_suite,
}


def tool_distributed_raft_crdt_pqc(
    mode: str,
    params: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Direct 2-argument fail-closed dispatcher for Tool #99 / Super-Engine #57."""
    try:
        if not isinstance(mode, str) or not mode.strip():
            return _fail("Required 'mode' must be a non-empty string")
        clean_mode = mode.strip()
        if len(clean_mode) > 128:
            return _fail("Argument 'mode' exceeds maximum length (128)")
        if clean_mode not in _ACTION_HANDLERS:
            return _fail(
                f"Unknown mode {clean_mode!r}; supported modes: {list(SUPPORTED_ACTIONS)}",
                mode=clean_mode,
                error_code="UNKNOWN_MODE",
            )
        if params is None:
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


def dispatch_distributed_raft_crdt_pqc(arguments: Mapping[str, Any] | str) -> dict[str, Any]:
    """Canonical single-argument fail-closed dispatcher accepting dict or JSON string."""
    try:
        if isinstance(arguments, str):
            if len(arguments.encode("utf-8", errors="ignore")) > MAX_JSON_ARG_BYTES:
                return _fail(f"JSON arguments exceed maximum size ({MAX_JSON_ARG_BYTES} bytes)")
            parsed = json.loads(arguments)
            if not isinstance(parsed, dict):
                return _fail("JSON arguments must decode to a JSON object")
            payload: dict[str, Any] = parsed
        elif isinstance(arguments, Mapping):
            payload = dict(arguments)
        else:
            return _fail(f"Arguments must be a dict or JSON string, got {type(arguments).__name__}")

        _check_input_tree(payload)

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
        if len(chosen_mode) > 128:
            return _fail("Argument 'mode' exceeds maximum length (128)")
        mode = chosen_mode.strip()

        if "params" in payload:
            raw_params = payload["params"]
            if isinstance(raw_params, str):
                if len(raw_params.encode("utf-8", errors="ignore")) > MAX_JSON_ARG_BYTES:
                    return _fail(
                        f"JSON 'params' exceeds maximum size ({MAX_JSON_ARG_BYTES} bytes)", mode=mode
                    )
                raw_params = json.loads(raw_params)
            if not isinstance(raw_params, dict):
                return _fail(
                    f"'params' must be a JSON object, got {type(raw_params).__name__}", mode=mode
                )
            params = raw_params
        else:
            params = {k: v for k, v in payload.items() if k not in ("mode", "action")}

        return tool_distributed_raft_crdt_pqc(mode, params)
    except Exception as exc:
        return _fail(f"{type(exc).__name__}: {exc}")


def run_tool(args: Mapping[str, Any] | str) -> dict[str, Any]:
    """Canonical standalone tool entrypoint for Tool #99 / Super-Engine #57."""
    return dispatch_distributed_raft_crdt_pqc(args)


def execute_tool(
    arguments: Mapping[str, Any] | str,
    params: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Unified execute_tool entrypoint accepting `(dict_or_json)` or `(mode, params)`."""
    if isinstance(arguments, str) and params is not None:
        return dispatch_distributed_raft_crdt_pqc({"mode": arguments, "params": dict(params)})
    return dispatch_distributed_raft_crdt_pqc(arguments)


dispatch = dispatch_distributed_raft_crdt_pqc
run_distributed_raft_crdt_pqc = dispatch_distributed_raft_crdt_pqc


def run_canonical_demo() -> dict[str, Any]:
    """Run deterministic certification suite across all 4 engines without writing disk."""
    res = solve_certify_distributed_pqc_suite({"write_cert": False})
    return _finalize_result({k: v for k, v in res.items() if k != "receipt"})


def certify_oracle(out_path: Path | None = None) -> dict[str, Any]:
    """Run full 12-invariant certification suite and seal tamper-evident SHA-256 receipt."""
    target = out_path if out_path is not None else (LAB_ROOT / DEFAULT_CERT_REL_PATH)
    res = solve_certify_distributed_pqc_suite({"write_cert": True, "out_path": str(target)})
    return res["receipt"]


run_certification = certify_oracle


# ---------------------------------------------------------------------------
# CLI Entrypoint (`demo`, `schema`, `run`, `certify`, `verify-receipt`)
# ---------------------------------------------------------------------------
def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=ORACLE_NAME,
        description=(
            "Wave-35H Tool #99 / Super-Engine #57: Distributed Consensus (Raft), CRDT "
            "Join-Semilattice Algebra, Post-Quantum Cryptography (FIPS 203 ML-KEM / Kyber "
            "NTT over Z_3329) & Zero-Knowledge (Schnorr Sigma-Protocol + Pedersen) Super-Engine."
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
    parser.add_argument("--mode", "--action", dest="mode", type=str, default="", help="Oracle action/mode for `run`.")
    parser.add_argument("--params", type=str, default="{}", help="JSON object string of mode parameters.")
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
        verdict = verify_distributed_pqc_receipt(Path(target))
        print(_strict_dumps(verdict, indent=2))
        return 0 if verdict.get("valid") else 1

    if args.certify or args.command == "certify":
        out_p = _resolve_safe_cert_path(args.out)
        receipt = certify_oracle(out_path=out_p)
        verdict = verify_distributed_pqc_receipt(receipt)
        byte_len = out_p.stat().st_size if out_p.is_file() else 0
        summary = {
            "schema_version": receipt["schema_version"],
            "oracle": receipt["oracle"],
            "tool_number": receipt["tool_number"],
            "super_engine_number": receipt["super_engine_number"],
            "wave": receipt["wave"],
            "out_path": str(out_p),
            "byte_length": byte_len,
            "all_verified": receipt["payload"]["all_verified"],
            "checks_passed": receipt["payload"]["checks_passed"],
            "checks_total": receipt["payload"]["checks_total"],
            "base_weight_mutation": receipt["owner_sovereign"]["base_weight_mutation"],
            "receipt_self_verified": verdict["valid"],
            "payload_sha256": receipt["payload_sha256"],
            "receipt_sha256": receipt["receipt_sha256"],
            "elapsed_ms": receipt["payload"]["elapsed_ms"],
            "summary": receipt["payload"]["summary"],
        }
        print(_strict_dumps(summary, indent=2))
        return 0 if (receipt["payload"]["all_verified"] and verdict["valid"]) else 1

    if args.mode or args.command == "run":
        if not args.mode:
            print(_strict_dumps(_fail("Missing --mode for run command"), indent=2))
            return 1
        res = dispatch_distributed_raft_crdt_pqc({"mode": args.mode, "params": args.params})
        print(_strict_dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.demo or args.command == "demo":
        res = run_canonical_demo()
        if args.json:
            print(_strict_dumps(res, indent=2))
        else:
            s = res["summary"]
            print(
                f"[Wave-35H Tool #99 / Super-Engine #57 Raft / CRDT / ML-KEM / ZK DEMO] "
                f"Raft(5-inv={s['raft_all_5_safety_invariants']}, commits={s['raft_committed_entries']}, "
                f"elections={s['raft_elections_observed']}) | "
                f"CRDT(5-types, laws={s['crdt_total_semilattice_law_checks']}, "
                f"gossip_100pct={s['crdt_gossip_converged_100pct']}) | "
                f"ML-KEM-512(NTT_err={s['mlkem_ntt_roundtrip_mismatches']}/{s['mlkem_ntt_vs_schoolbook_mismatches']}, "
                f"rec={s['mlkem512_recovery_rate']*100:.0f}%, max_err={s['mlkem512_max_abs_err']}<{s['mlkem512_noise_threshold']}, "
                f"noise_fail_bits={s['mlkem512_excessive_noise_bit_errors']}) | "
                f"ZK(p={s['zk_safe_prime_bits']}b, FS={s['zk_schnorr_fs_accepts']}, "
                f"tamper_rej={s['zk_schnorr_tamper_rejected']}/{s['zk_schnorr_tamper_total']}, "
                f"Pedersen={s['zk_pedersen_homomorphism_exact']}) | "
                f"ALL_VERIFIED={res['all_verified']}"
            )
        return 0 if res.get("all_verified") else 1

    parser.print_help()
    return 0


__all__ = [
    "ORACLE_NAME",
    "MODULE_NAME",
    "ORACLE_VERSION",
    "TOOL_NUMBER",
    "SUPER_ENGINE_NUMBER",
    "WAVE_TAG",
    "SCHEMA_VERSION",
    "RECEIPT_SCHEMA_VERSION",
    "DEFAULT_CERT_REL_PATH",
    "SUPPORTED_ACTIONS",
    "VALID_ACTIONS",
    "TOOL_SCHEMA",
    "OPENAI_TOOL_SCHEMA",
    "DISTRIBUTED_RAFT_CRDT_PQC_TOOL_SCHEMA",
    "OPENAI_DISTRIBUTED_RAFT_CRDT_PQC_TOOL_SCHEMA",
    "get_openai_tool_schema",
    "RaftLogEntry",
    "RaftMessage",
    "RaftNode",
    "RaftSafetyMonitor",
    "RaftClusterSimulator",
    "run_raft_negative_control",
    "GCounter",
    "PNCounter",
    "GSet",
    "ORSet",
    "LWWElementSet",
    "verify_semilattice_laws",
    "MLKEM_N",
    "MLKEM_Q",
    "MLKEM_ZETA",
    "MLKEM_INV_128",
    "MLKEM_ZETAS",
    "MLKEM_GAMMAS",
    "MLKEM_PARAM_SETS",
    "verify_mlkem_ring_constants",
    "mlkem_ntt",
    "mlkem_intt",
    "mlkem_base_case_multiply",
    "mlkem_multiply_ntts",
    "mlkem_schoolbook_negacyclic",
    "mlkem_compress",
    "mlkem_decompress",
    "mlkem_byte_encode",
    "mlkem_byte_decode",
    "mlkem_kpke_keygen",
    "mlkem_kpke_encrypt",
    "mlkem_kpke_decrypt_with_noise",
    "mlkem_keygen",
    "mlkem_encaps",
    "mlkem_decaps",
    "build_safe_prime_group",
    "schnorr_interactive_prove_verify",
    "schnorr_verify_transcript",
    "schnorr_fiat_shamir_prove",
    "schnorr_fiat_shamir_verify",
    "schnorr_extract_witness",
    "schnorr_shvzk_simulate",
    "pedersen_commit",
    "pedersen_verify_opening",
    "solve_verify_raft_consensus",
    "solve_verify_crdt_algebra",
    "solve_verify_mlkem_ntt_and_lwe",
    "solve_verify_zk_schnorr_pedersen",
    "solve_certify_distributed_pqc_suite",
    "tool_distributed_raft_crdt_pqc",
    "dispatch_distributed_raft_crdt_pqc",
    "dispatch",
    "run_distributed_raft_crdt_pqc",
    "run_tool",
    "execute_tool",
    "verify_distributed_pqc_receipt",
    "verify_receipt",
    "run_canonical_demo",
    "certify_oracle",
    "run_certification",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
