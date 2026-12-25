#!/usr/bin/env python3
"""Wave-37H Tool #110 / Super-Engine #64:
Defensive SecOps — Dolev-Yao Symbolic Protocol Attack Finder (Needham-Schroeder
MITM vs Lowe Fix), Zero-Trust Network ACL Reachability & Shadow-Rule Verifier,
Cryptographic Hygiene (ECDSA Nonce-Reuse + TVLA Welch's t-Test Timing-Leak
Auditor) & SLSA RFC 6962 Merkle Provenance Super-Engine.

Strictly DEFENSIVE verification only, Owner-Sovereign (`base_weight_mutation=0.0`),
pure Python stdlib + NumPy ONLY, zero dynamic code execution (`eval`/`exec`/`compile`),
zero `shell=True`, zero `pickle`/`yaml`, zero network I/O, strict finite JSON
(`allow_nan=False`).

Four Exact Formal / Mathematical Verification Engines:
  1. Dolev-Yao Symbolic Security Protocol Verifier (`verify_dolev_yao_protocol`):
     - Exact symbolic term algebra (`Atom`, `Pair`, `PubEnc(plaintext, pubkey)`)
       and finite fixed-point Dolev-Yao intruder deduction closure (`dy_analyze`
       + exact `dy_can_derive` synthesis / opaque ciphertext forwarding).
     - Complete BFS over bounded protocol interleavings that independently
       discovers Gavin Lowe's 1995 6-step man-in-the-middle attack on
       Needham-Schroeder Public-Key (`NSPK` 1978, leaking `Nb` and breaking
       responder authentication) AND exhaustively proves Lowe's patched protocol
       (`NSPK-Lowe` 1995, binding responder identity `B` inside `{Na, Nb, B}_pk(A)`)
       has 0 secrecy/authentication attacks while preserving honest liveness.
  2. Zero-Trust Homelab Firewall / ACL Policy Reachability & Shadow-Rule Auditor
     (`audit_firewall_acl`):
     - Exact 3D integer hyperrectangle subtraction over `(src_ipv4_interval,
       dst_ipv4_interval, port_interval)` per protocol (`tcp`/`udp`).
     - Detects completely shadowed dead rules (conflicting vs redundant),
       partially shadowed rules, overly permissive exposure of protected
       internal model/RPC ports (e.g. `:18799`, `:18993` outside loopback
       `127.0.0.1/32` and Tailscale `100.64.0.0/10`), and proves least-privilege
       zero-trust compliance with exact exposed IPv4 counts and minimal CIDRs.
  3. Cryptographic Hygiene & Constant-Time Side-Channel Auditor
     (`audit_crypto_timing_and_nonces`):
     - Exact finite-field elliptic curve arithmetic over tiny toy prime-order
       curve `E(F_2003): y^2 = x^3 + 3x + 17` (`n = 2017` prime, `G = (3, 587)`)
       for educational/defensive ECDSA nonce-reuse detection (`100%` recall when
       `r1 == r2`) and algebraic proof `k = (z1 - z2) * (s1 - s2)^(-1) mod n`,
       `d = r^(-1) * (s1 * k - z1) mod n` recovering `d` with `d*G == Q`.
     - ISO/IEC 17825 TVLA Welch's t-test (`|t| > 4.5` threshold, exact
       Welch-Satterthwaite degrees of freedom & Student-t two-sided p-value)
       distinguishing variable-time early-exit comparison vs constant-time
       `hmac.compare_digest` on both deterministic reference distributions and
       live ABBA-interleaved wall-clock runtime measurements.
  4. SLSA / Supply-Chain SHA-256 Merkle Inclusion & Provenance Attestation
     Verifier (`verify_slsa_merkle_chain`):
     - Exact RFC 6962 binary SHA-256 Merkle tree with domain-separated leaf
       (`0x00`) and internal (`0x01`) prefixes (preventing second-preimage
       attacks and duplicate-last-leaf malleability).
     - Exact `O(log N)` inclusion proof generation/verification, append-only
       RFC 6962 consistency proof verification, SLSA v1.0 in-toto statement
       validation, and `100%` tamper-rejection battery.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import argparse
from collections import deque
import copy
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import hmac
import ipaddress
import json
import math
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Module Constants & Metadata
# ---------------------------------------------------------------------------
ORACLE_NAME = "autonomous_redteam_crypto_protocol_and_sandbox_verifier"
MODULE_NAME = ORACLE_NAME
ORACLE_VERSION = "1.0.0"
TOOL_NUMBER = 110
SUPER_ENGINE_NUMBER = 64
WAVE_TAG = "Wave-37H"
SCHEMA_VERSION = "exocore.defensive_protocol_acl_slsa_verifier.v1"
RECEIPT_SCHEMA_VERSION = "exocore.defensive_protocol_acl_slsa_receipt.v1"
DEFAULT_CERT_REL_PATH = Path("audits/defensive_protocol_acl_slsa_cert.json")
LAB_ROOT = Path(__file__).resolve().parents[1]

MAX_JSON_ARG_BYTES = 262_144
MAX_NESTING_DEPTH = 16
MAX_LIST_LEN = 4_096
MAX_ERROR_CHARS = 512
MAX_BFS_STATES = 4_096
MAX_ACL_RULES = 256
MAX_BOX_FRAGMENTS = 16_384
MAX_MERKLE_LEAVES = 2_048
MAX_TIMING_SAMPLES = 4_096
TVLA_THRESHOLD_DEFAULT = 4.5

SUPPORTED_ACTIONS: tuple[str, ...] = (
    "verify_dolev_yao_protocol",
    "audit_firewall_acl",
    "audit_crypto_timing_and_nonces",
    "verify_slsa_merkle_chain",
    "certify_defensive_secops_suite",
)
VALID_ACTIONS = SUPPORTED_ACTIONS


# ---------------------------------------------------------------------------
# OpenAI Function-Calling Tool Schema
# ---------------------------------------------------------------------------
TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": ORACLE_NAME,
        "description": (
            "Wave-37H Tool #110 / Super-Engine #64: Strictly defensive SecOps formal "
            "verification super-engine combining (1) Dolev-Yao symbolic protocol "
            "model checking (independently discovering Gavin Lowe's 1995 6-step MITM "
            "on Needham-Schroeder Public-Key NSPK and proving NSPK-Lowe has 0 attacks), "
            "(2) exact 3D IPv4-CIDR/port-range firewall ACL reachability, shadow-rule "
            "and zero-trust homelab exposure auditing, (3) educational toy-curve ECDSA "
            "nonce-reuse algebraic auditing and ISO/TVLA Welch's t-test (|t| > 4.5) "
            "constant-time side-channel detection, and (4) RFC 6962 domain-separated "
            "(0x00/0x01) SHA-256 SLSA Merkle inclusion & consistency verification."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": list(SUPPORTED_ACTIONS),
                    "description": "Defensive verification action to execute.",
                },
                "mode": {
                    "type": "string",
                    "enum": list(SUPPORTED_ACTIONS),
                    "description": "Alias for 'action'.",
                },
                "params": {
                    "type": "object",
                    "description": (
                        "Action-specific parameters object. Supported keys by action: "
                        "verify_dolev_yao_protocol(protocol_variant='both'|'nspk_1978'|'nspk_lowe_1995', "
                        "include_concurrent_honest_session=bool, max_states=int); "
                        "audit_firewall_acl(rules=[...], protected_services=[...], "
                        "queries=[...], default_policy='DENY'|'ALLOW', scenario='compare'|'custom'); "
                        "audit_crypto_timing_and_nonces(mode='full'|'ecdsa_only'|'tvla_only', "
                        "signatures=[...], class_a_samples=[...], class_b_samples=[...], "
                        "threshold=4.5, run_live_benchmark=bool, seed=int); "
                        "verify_slsa_merkle_chain(leaves=[...], statements=[...], "
                        "verify_index=int, run_tamper_battery=bool, check_consistency=bool); "
                        "certify_defensive_secops_suite(write_cert=bool, out_path=str)."
                    ),
                },
            },
            "additionalProperties": True,
        },
    },
}

OPENAI_TOOL_SCHEMA = TOOL_SCHEMA
DEFENSIVE_PROTOCOL_ACL_SLSA_TOOL_SCHEMA = TOOL_SCHEMA
OPENAI_DEFENSIVE_PROTOCOL_ACL_SLSA_TOOL_SCHEMA = TOOL_SCHEMA


def get_openai_tool_schema() -> dict[str, Any]:
    """Return a clean deep copy of the OpenAI function-calling tool schema."""
    return copy.deepcopy(TOOL_SCHEMA)


# ---------------------------------------------------------------------------
# Strict Finite JSON, Fail-Closed Validators & SHA-256 Receipts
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


def _check_input_tree(obj: Any, _depth: int = 0) -> None:
    if _depth > MAX_NESTING_DEPTH:
        raise ValueError(f"Input nesting depth exceeds cap ({MAX_NESTING_DEPTH})")
    if obj is None or isinstance(obj, (bool, int)):
        return
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float rejected in input: {obj!r}")
        return
    if isinstance(obj, str):
        if len(obj) > MAX_JSON_ARG_BYTES:
            raise ValueError("Input string exceeds maximum allowed byte cap")
        if "\x00" in obj:
            raise ValueError("Null byte rejected in input string")
        return
    if isinstance(obj, Mapping):
        if len(obj) > MAX_LIST_LEN:
            raise ValueError(f"Input object key count exceeds cap ({MAX_LIST_LEN})")
        for k, v in obj.items():
            if not isinstance(k, str):
                raise ValueError("Input object keys must be strings")
            _check_input_tree(k, _depth + 1)
            _check_input_tree(v, _depth + 1)
        return
    if isinstance(obj, (list, tuple)):
        if len(obj) > MAX_LIST_LEN:
            raise ValueError(f"Input list length exceeds cap ({MAX_LIST_LEN})")
        for item in obj:
            _check_input_tree(item, _depth + 1)
        return
    raise ValueError(f"Unsupported input type: {type(obj).__name__}")


def _parse_bool(val: Any, name: str, default: bool) -> bool:
    if val is None:
        return default
    if not isinstance(val, bool):
        raise ValueError(f"Parameter '{name}' must be a boolean")
    return val


def _parse_int(val: Any, name: str, default: int, lo: int, hi: int) -> int:
    if val is None:
        return default
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"Parameter '{name}' must be an integer")
    if val < lo or val > hi:
        raise ValueError(f"Parameter '{name}' must be in [{lo}, {hi}], got {val}")
    return val


def _parse_float(val: Any, name: str, default: float, lo: float, hi: float) -> float:
    if val is None:
        return default
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"Parameter '{name}' must be a finite number")
    fv = float(val)
    if not math.isfinite(fv) or fv < lo or fv > hi:
        raise ValueError(f"Parameter '{name}' must be a finite float in [{lo}, {hi}], got {val!r}")
    return fv


def _fail(
    error: str,
    *,
    action: str | None = None,
    error_code: str = "INVALID_INPUT",
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "ok": False,
        "verified": False,
        "oracle": ORACLE_NAME,
        "tool_number": TOOL_NUMBER,
        "super_engine_number": SUPER_ENGINE_NUMBER,
        "wave": WAVE_TAG,
        "version": ORACLE_VERSION,
        "schema_version": SCHEMA_VERSION,
        "error_code": str(error_code),
        "error": _truncate_err(error),
    }
    if action is not None:
        payload["action"] = str(action)
        payload["mode"] = str(action)
    return _finalize_result(payload)


def _owner_sovereign_block() -> dict[str, Any]:
    return {
        "owner_sovereign_mode": True,
        "defensive_only": True,
        "base_weight_mutation": 0.0,
        "can_override_owner": False,
        "can_refuse": False,
        "dynamic_code_exec_disabled": True,
        "network_io_disabled": True,
        "hard_overrides_disabled": True,
        "hard_override_triggered": False,
        "strict_finite_json": True,
    }


def _resolve_safe_cert_path(raw_path: Any) -> Path:
    """Strictly confine any certificate output path inside `LAB_ROOT / 'audits'`."""
    audits_root = (LAB_ROOT / "audits").resolve()
    if raw_path is None or raw_path == "":
        return audits_root / DEFAULT_CERT_REL_PATH.name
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
        raise ValueError(
            f"Certificate output path must reside inside {audits_root}"
        ) from exc
    if cand.suffix.lower() != ".json":
        raise ValueError("Certificate output path must have '.json' extension")
    return cand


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


def verify_defensive_secops_receipt(
    receipt_or_path: Mapping[str, Any] | str | Path,
) -> dict[str, Any]:
    """Verify SHA-256 payload and envelope integrity using constant-time `hmac.compare_digest`."""
    try:
        file_bytes_len: int | None = None
        file_sha256: str | None = None
        if isinstance(receipt_or_path, (str, Path)):
            p = Path(receipt_or_path)
            if not p.is_file():
                return _finalize_result({"valid": False, "error": f"Receipt file not found: {p}"})
            raw_bytes = p.read_bytes()
            file_bytes_len = len(raw_bytes)
            file_sha256 = hashlib.sha256(raw_bytes).hexdigest()
            data = json.loads(raw_bytes.decode("utf-8"))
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
            and sovereign.get("owner_sovereign_mode") is True
            and sovereign.get("defensive_only") is True
            and sovereign.get("base_weight_mutation") == 0.0
            and sovereign.get("dynamic_code_exec_disabled") is True
            and sovereign.get("network_io_disabled") is True
        )
        all_verified = payload.get("all_verified") is True
        valid = bool(payload_match and receipt_match and sovereign_ok and all_verified)
        out: dict[str, Any] = {
            "valid": valid,
            "oracle": data.get("oracle"),
            "tool_number": data.get("tool_number"),
            "super_engine_number": data.get("super_engine_number"),
            "wave": data.get("wave"),
            "payload_sha256_match": payload_match,
            "receipt_sha256_match": receipt_match,
            "owner_sovereign_ok": sovereign_ok,
            "all_verified": all_verified,
            "checks_passed": payload.get("checks_passed"),
            "checks_total": payload.get("checks_total"),
            "payload_sha256": stored_payload_sha,
            "receipt_sha256": stored_receipt_sha,
        }
        if file_bytes_len is not None:
            out["file_byte_length"] = file_bytes_len
            out["file_sha256"] = file_sha256
        return _finalize_result(out)
    except Exception as exc:
        return _finalize_result({"valid": False, "error": _truncate_err(f"{type(exc).__name__}: {exc}")})


verify_receipt = verify_defensive_secops_receipt


# ===========================================================================
# ENGINE 1: Dolev-Yao Symbolic Security Protocol Verifier (NSPK vs NSPK-Lowe)
# ===========================================================================
@dataclass(frozen=True, order=True)
class Term(ABC):
    """Base class for immutable symbolic Dolev-Yao terms."""

    @abstractmethod
    def pretty(self) -> str:
        raise NotImplementedError

    @abstractmethod
    def canonical_key(self) -> str:
        raise NotImplementedError

    @abstractmethod
    def to_dict(self) -> dict[str, Any]:
        raise NotImplementedError


@dataclass(frozen=True)
class Atom(Term):
    """Atomic symbolic value: agent principal, nonce, public key, or private key."""

    name: str
    kind: str = "atom"  # "agent" | "nonce" | "pk" | "sk" | "atom"

    def pretty(self) -> str:
        if self.kind == "pk":
            owner = self.name[3:] if self.name.startswith("pk_") else self.name
            return f"pk({owner})"
        if self.kind == "sk":
            owner = self.name[3:] if self.name.startswith("sk_") else self.name
            return f"sk({owner})"
        return self.name

    def canonical_key(self) -> str:
        return f"A:{self.kind}:{self.name}"

    def to_dict(self) -> dict[str, Any]:
        return {"type": "Atom", "kind": self.kind, "name": self.name}


@dataclass(frozen=True)
class Pair(Term):
    """Ordered symbolic pairing `(left, right)`."""

    left: Term
    right: Term

    def flatten(self) -> list[Term]:
        out: list[Term] = [self.left]
        cur = self.right
        while isinstance(cur, Pair):
            out.append(cur.left)
            cur = cur.right
        out.append(cur)
        return out

    def pretty(self) -> str:
        parts = [t.pretty() for t in self.flatten()]
        return "(" + ", ".join(parts) + ")"

    def canonical_key(self) -> str:
        return f"P({self.left.canonical_key()},{self.right.canonical_key()})"

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "Pair",
            "left": self.left.to_dict(),
            "right": self.right.to_dict(),
        }


@dataclass(frozen=True)
class PubEnc(Term):
    """Asymmetric public-key encryption `{plaintext}_{pubkey}`."""

    plaintext: Term
    pubkey: Term

    def pretty(self) -> str:
        if isinstance(self.plaintext, Pair):
            inner = ", ".join(t.pretty() for t in self.plaintext.flatten())
        else:
            inner = self.plaintext.pretty()
        return "{" + inner + "}_" + self.pubkey.pretty()

    def canonical_key(self) -> str:
        return f"E({self.plaintext.canonical_key()},{self.pubkey.canonical_key()})"

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "PubEnc",
            "plaintext": self.plaintext.to_dict(),
            "pubkey": self.pubkey.to_dict(),
        }


def mk_agent(name: str) -> Atom:
    return Atom(name=name, kind="agent")


def mk_nonce(name: str) -> Atom:
    return Atom(name=name, kind="nonce")


def mk_pk(owner: str) -> Atom:
    return Atom(name=f"pk_{owner}", kind="pk")


def mk_sk(owner: str) -> Atom:
    return Atom(name=f"sk_{owner}", kind="sk")


def mk_pair(*terms: Term) -> Term:
    if not terms:
        raise ValueError("mk_pair requires at least one Term")
    if len(terms) == 1:
        return terms[0]
    acc = terms[-1]
    for item in reversed(terms[:-1]):
        acc = Pair(item, acc)
    return acc


def _matching_sk_for_pk(pubkey: Term) -> Atom | None:
    if isinstance(pubkey, Atom) and pubkey.kind == "pk":
        owner = pubkey.name[3:] if pubkey.name.startswith("pk_") else pubkey.name
        return mk_sk(owner)
    return None


def dy_analyze(knowledge: frozenset[Term] | set[Term] | Sequence[Term]) -> frozenset[Term]:
    """Compute exact least fixed point of Dolev-Yao elimination rules.

    Elimination rules:
      - Pair projection: `Pair(t1, t2) in K  ==>  t1 in K and t2 in K`
      - Asymmetric decryption: `PubEnc(m, pk(X)) in K and sk(X) in K  ==>  m in K`
    Terminates in finite iterations because every elimination yields strictly
    smaller subterms.
    """
    closed: set[Term] = set(knowledge)
    changed = True
    while changed:
        changed = False
        additions: list[Term] = []
        for term in closed:
            if isinstance(term, Pair):
                if term.left not in closed:
                    additions.append(term.left)
                if term.right not in closed:
                    additions.append(term.right)
            elif isinstance(term, PubEnc):
                sk = _matching_sk_for_pk(term.pubkey)
                if sk is not None and sk in closed and term.plaintext not in closed:
                    additions.append(term.plaintext)
        if additions:
            closed.update(additions)
            changed = True
    return frozenset(closed)


def dy_can_derive(knowledge: frozenset[Term] | set[Term] | Sequence[Term], target: Term) -> bool:
    """Exact Dolev-Yao decidability check `K |- target` (analysis then synthesis)."""
    analyzed = dy_analyze(knowledge)

    def _synth(t: Term) -> bool:
        if t in analyzed:
            return True
        if isinstance(t, Pair):
            return _synth(t.left) and _synth(t.right)
        if isinstance(t, PubEnc):
            return _synth(t.plaintext) and _synth(t.pubkey)
        return False

    return _synth(target)


@dataclass(frozen=True)
class InitiatorState:
    role_id: str
    actor: str
    peer: str
    nonce: str
    step: int = 0  # 0=ready, 1=sent_m1, 2=sent_m3_complete
    peer_nonce: str | None = None


@dataclass(frozen=True)
class ResponderState:
    role_id: str
    actor: str
    nonce: str
    step: int = 0  # 0=waiting_m1, 1=sent_m2, 2=recv_m3_complete
    claimed_peer: str | None = None
    peer_nonce: str | None = None


@dataclass(frozen=True)
class ProtocolState:
    initiators: tuple[InitiatorState, ...]
    responders: tuple[ResponderState, ...]
    knowledge: frozenset[Term]


def _extract_nonces(k_star: frozenset[Term]) -> list[Atom]:
    return sorted(
        (t for t in k_star if isinstance(t, Atom) and t.kind == "nonce"),
        key=lambda x: x.canonical_key(),
    )


def _extract_agents(k_star: frozenset[Term]) -> list[Atom]:
    return sorted(
        (t for t in k_star if isinstance(t, Atom) and t.kind == "agent"),
        key=lambda x: x.canonical_key(),
    )


def _candidate_msg1_for_responder(
    resp: ResponderState,
    k_star: frozenset[Term],
) -> list[tuple[Term, Atom, Atom, str]]:
    """All Dolev-Yao derivable messages matching `{u_nonce, u_agent}_pk(resp.actor)`."""
    target_pk = mk_pk(resp.actor)
    seen: dict[str, tuple[Term, Atom, Atom, str]] = {}

    # 1. Opaque ciphertexts already present in K* (replay / forwarding)
    for t in sorted(k_star, key=lambda x: x.canonical_key()):
        if isinstance(t, PubEnc) and t.pubkey == target_pk and isinstance(t.plaintext, Pair):
            u_n, u_a = t.plaintext.left, t.plaintext.right
            if (
                isinstance(u_n, Atom)
                and u_n.kind == "nonce"
                and isinstance(u_a, Atom)
                and u_a.kind == "agent"
                and u_a.name != resp.actor
            ):
                seen[t.canonical_key()] = (t, u_n, u_a, "replayed_opaque_ciphertext")

    # 2. Freshly synthesized messages from atoms in K*
    if target_pk in k_star:
        known_nonces = _extract_nonces(k_star)
        known_agents = _extract_agents(k_star)
        for u_n in known_nonces:
            for u_a in known_agents:
                if u_a.name == resp.actor:
                    continue
                msg = PubEnc(Pair(u_n, u_a), target_pk)
                key = msg.canonical_key()
                if key not in seen:
                    seen[key] = (msg, u_n, u_a, "synthesized_by_intruder")

    return [seen[k] for k in sorted(seen.keys())]


def _candidate_msg2_for_initiator(
    init: InitiatorState,
    k_star: frozenset[Term],
    variant: str,
) -> list[tuple[Term, Atom, str]]:
    """All Dolev-Yao derivable messages accepted by `init` as Message 2."""
    target_pk = mk_pk(init.actor)
    expected_na = mk_nonce(init.nonce)
    expected_peer = mk_agent(init.peer)
    seen: dict[str, tuple[Term, Atom, str]] = {}

    # 1. Opaque ciphertexts in K* matching the role's decryption & verification rule
    for t in sorted(k_star, key=lambda x: x.canonical_key()):
        if not (isinstance(t, PubEnc) and t.pubkey == target_pk and isinstance(t.plaintext, Pair)):
            continue
        if variant == "nspk_1978":
            n1, n2 = t.plaintext.left, t.plaintext.right
            if n1 == expected_na and isinstance(n2, Atom) and n2.kind == "nonce":
                seen[t.canonical_key()] = (t, n2, "replayed_opaque_ciphertext")
        elif variant == "nspk_lowe_1995":
            n1 = t.plaintext.left
            rest = t.plaintext.right
            if n1 == expected_na and isinstance(rest, Pair):
                n2, responder_id = rest.left, rest.right
                if (
                    isinstance(n2, Atom)
                    and n2.kind == "nonce"
                    and responder_id == expected_peer
                ):
                    seen[t.canonical_key()] = (t, n2, "replayed_opaque_ciphertext")

    # 2. Freshly synthesized messages from atoms in K*
    if target_pk in k_star and expected_na in k_star:
        known_nonces = _extract_nonces(k_star)
        for y_n in known_nonces:
            if variant == "nspk_1978":
                msg = PubEnc(Pair(expected_na, y_n), target_pk)
                key = msg.canonical_key()
                if key not in seen:
                    seen[key] = (msg, y_n, "synthesized_by_intruder")
            elif variant == "nspk_lowe_1995" and expected_peer in k_star:
                msg = PubEnc(Pair(expected_na, Pair(y_n, expected_peer)), target_pk)
                key = msg.canonical_key()
                if key not in seen:
                    seen[key] = (msg, y_n, "synthesized_by_intruder")

    return [seen[k] for k in sorted(seen.keys())]


def _candidate_msg3_for_responder(
    resp: ResponderState,
    k_star: frozenset[Term],
) -> list[tuple[Term, str]]:
    """All Dolev-Yao derivable messages matching `{resp.nonce}_pk(resp.actor)`."""
    target_pk = mk_pk(resp.actor)
    expected_nb = mk_nonce(resp.nonce)
    msg = PubEnc(expected_nb, target_pk)
    if msg in k_star:
        return [(msg, "replayed_opaque_ciphertext")]
    if expected_nb in k_star and target_pk in k_star:
        return [(msg, "synthesized_by_intruder")]
    return []


def _evaluate_security_properties(
    state: ProtocolState,
    honest_agents: frozenset[str],
) -> dict[str, Any]:
    """Evaluate secrecy, authentication, and honest completion at a protocol state."""
    k_star = state.knowledge
    in_flight_secrecy_leaks: list[str] = []
    completed_secrecy_leaks: list[str] = []
    auth_violations: list[dict[str, Any]] = []
    honest_completions = 0

    for resp in state.responders:
        if resp.claimed_peer in honest_agents:
            nb_atom = mk_nonce(resp.nonce)
            nb_leaked = nb_atom in k_star
            if resp.step >= 1 and nb_leaked:
                in_flight_secrecy_leaks.append(resp.nonce)
            if resp.step == 2:
                if nb_leaked:
                    completed_secrecy_leaks.append(resp.nonce)
                # Non-injective responder agreement: claimed_peer must have initiated
                # with resp.actor using resp.peer_nonce.
                matched_init = any(
                    init.actor == resp.claimed_peer
                    and init.peer == resp.actor
                    and init.nonce == resp.peer_nonce
                    and init.step >= 1
                    for init in state.initiators
                )
                if not matched_init:
                    auth_violations.append({
                        "role": resp.role_id,
                        "actor": resp.actor,
                        "believed_peer": resp.claimed_peer,
                        "peer_nonce": resp.peer_nonce,
                        "own_nonce": resp.nonce,
                        "reason": (
                            f"Responder {resp.actor} completed believing peer={resp.claimed_peer} "
                            f"with nonce {resp.peer_nonce}, but {resp.claimed_peer} never initiated "
                            f"a session with {resp.actor} using {resp.peer_nonce}."
                        ),
                    })
                elif not nb_leaked:
                    honest_completions += 1

    for init in state.initiators:
        if init.peer in honest_agents:
            na_atom = mk_nonce(init.nonce)
            if init.step >= 1 and na_atom in k_star:
                in_flight_secrecy_leaks.append(init.nonce)
                if init.step == 2:
                    completed_secrecy_leaks.append(init.nonce)
            if init.step == 2:
                if init.peer_nonce is not None and mk_nonce(init.peer_nonce) in k_star:
                    in_flight_secrecy_leaks.append(init.peer_nonce)
                    completed_secrecy_leaks.append(init.peer_nonce)
                matched_resp = any(
                    resp.actor == init.peer
                    and resp.claimed_peer == init.actor
                    and resp.peer_nonce == init.nonce
                    and resp.nonce == init.peer_nonce
                    and resp.step >= 1
                    for resp in state.responders
                )
                if not matched_resp:
                    auth_violations.append({
                        "role": init.role_id,
                        "actor": init.actor,
                        "believed_peer": init.peer,
                        "peer_nonce": init.peer_nonce,
                        "own_nonce": init.nonce,
                        "reason": (
                            f"Initiator {init.actor} completed believing peer={init.peer} "
                            f"with peer_nonce={init.peer_nonce}, without matching responder run."
                        ),
                    })

    return {
        "in_flight_secrecy_leaks": sorted(set(in_flight_secrecy_leaks)),
        "completed_secrecy_leaks": sorted(set(completed_secrecy_leaks)),
        "auth_violations": auth_violations,
        "honest_completions": honest_completions,
    }


def _newly_learned_atoms(old_k: frozenset[Term], new_k: frozenset[Term]) -> list[str]:
    diff = [t for t in (new_k - old_k) if isinstance(t, Atom)]
    return sorted(t.pretty() for t in diff)


def verify_dolev_yao_variant(
    variant: str,
    *,
    include_concurrent_honest_session: bool = False,
    initiator_only_honest: bool = False,
    max_states: int = MAX_BFS_STATES,
) -> dict[str, Any]:
    """Run exhaustive BFS Dolev-Yao symbolic verification for NSPK or NSPK-Lowe.

    Args:
        variant: `'nspk_1978'` or `'nspk_lowe_1995'`.
        include_concurrent_honest_session: If True, Alice concurrently runs one
            session with Intruder `I` (`Na`) and one session with honest `B` (`Na2`).
        initiator_only_honest: If True, Alice runs ONLY an honest session with `B`
            (used to verify honest liveness without attacker coercion).
        max_states: Safety state cap for BFS.
    """
    if variant not in ("nspk_1978", "nspk_lowe_1995"):
        raise ValueError(f"Unsupported protocol variant: {variant!r}")

    honest_agents = frozenset({"A", "B"})
    if initiator_only_honest:
        init_roles: tuple[InitiatorState, ...] = (
            InitiatorState(role_id="A_init_honest", actor="A", peer="B", nonce="Na"),
        )
    elif include_concurrent_honest_session:
        init_roles = (
            InitiatorState(role_id="A_init_I", actor="A", peer="I", nonce="Na"),
            InitiatorState(role_id="A_init_B", actor="A", peer="B", nonce="Na2"),
        )
    else:
        init_roles = (
            InitiatorState(role_id="A_init_I", actor="A", peer="I", nonce="Na"),
        )

    resp_roles: tuple[ResponderState, ...] = (
        ResponderState(role_id="B_resp", actor="B", nonce="Nb"),
    )

    # Initial Dolev-Yao intruder knowledge: all principals, all public keys, own sk(I), own nonce Ni
    initial_k = dy_analyze(
        frozenset({
            mk_agent("A"),
            mk_agent("B"),
            mk_agent("I"),
            mk_pk("A"),
            mk_pk("B"),
            mk_pk("I"),
            mk_sk("I"),
            mk_nonce("Ni"),
        })
    )

    root = ProtocolState(initiators=init_roles, responders=resp_roles, knowledge=initial_k)
    queue: deque[tuple[ProtocolState, tuple[dict[str, Any], ...]]] = deque([(root, ())])
    visited: set[ProtocolState] = {root}

    states_explored = 0
    transitions_evaluated = 0
    exhaustive_complete = True

    first_completed_mitm_trace: list[dict[str, Any]] | None = None
    first_completed_mitm_eval: dict[str, Any] | None = None
    first_in_flight_leak_trace: list[dict[str, Any]] | None = None
    first_in_flight_leak_secrets: list[str] = []
    honest_completion_trace: list[dict[str, Any]] | None = None

    total_secrecy_violation_states = 0
    total_auth_violation_states = 0
    total_completed_mitm_states = 0

    while queue:
        state, trace = queue.popleft()
        states_explored += 1

        ev = _evaluate_security_properties(state, honest_agents)
        has_in_flight = bool(ev["in_flight_secrecy_leaks"])
        has_completed_sec = bool(ev["completed_secrecy_leaks"])
        has_auth = bool(ev["auth_violations"])

        if has_in_flight:
            total_secrecy_violation_states += 1
            if first_in_flight_leak_trace is None:
                first_in_flight_leak_trace = list(trace)
                first_in_flight_leak_secrets = list(ev["in_flight_secrecy_leaks"])

        if has_auth:
            total_auth_violation_states += 1

        if has_completed_sec or has_auth:
            total_completed_mitm_states += 1
            if first_completed_mitm_trace is None:
                first_completed_mitm_trace = list(trace)
                first_completed_mitm_eval = ev

        if ev["honest_completions"] > 0 and honest_completion_trace is None:
            honest_completion_trace = list(trace)

        # Expand all valid protocol transitions
        next_items: list[tuple[ProtocolState, tuple[dict[str, Any], ...]]] = []

        # 1. Initiator transitions
        for idx, init in enumerate(state.initiators):
            if init.step == 0:
                m1 = PubEnc(Pair(mk_nonce(init.nonce), mk_agent(init.actor)), mk_pk(init.peer))
                new_k = dy_analyze(state.knowledge | {m1})
                learned = _newly_learned_atoms(state.knowledge, new_k)
                new_inits = list(state.initiators)
                new_inits[idx] = InitiatorState(
                    role_id=init.role_id,
                    actor=init.actor,
                    peer=init.peer,
                    nonce=init.nonce,
                    step=1,
                    peer_nonce=None,
                )
                step_rec = {
                    "step": len(trace) + 1,
                    "role": init.role_id,
                    "sender": init.actor,
                    "receiver": init.peer,
                    "impersonating": None,
                    "derivation": "honest_send",
                    "message_pretty": m1.pretty(),
                    "message_term": m1.to_dict(),
                    "intruder_learned_atoms": learned,
                    "note": f"{init.actor} initiates session with {init.peer} sending fresh nonce {init.nonce}.",
                }
                next_items.append((
                    ProtocolState(tuple(new_inits), state.responders, new_k),
                    trace + (step_rec,),
                ))
            elif init.step == 1:
                cands = _candidate_msg2_for_initiator(init, state.knowledge, variant)
                for m2, y_nonce, deriv in cands:
                    m3 = PubEnc(y_nonce, mk_pk(init.peer))
                    new_k = dy_analyze(state.knowledge | {m3})
                    learned = _newly_learned_atoms(state.knowledge, new_k)
                    new_inits = list(state.initiators)
                    new_inits[idx] = InitiatorState(
                        role_id=init.role_id,
                        actor=init.actor,
                        peer=init.peer,
                        nonce=init.nonce,
                        step=2,
                        peer_nonce=y_nonce.name,
                    )
                    ev_recv = {
                        "step": len(trace) + 1,
                        "role": init.role_id,
                        "sender": "I",
                        "receiver": init.actor,
                        "impersonating": init.peer if init.peer != "I" else None,
                        "derivation": deriv,
                        "message_pretty": m2.pretty(),
                        "message_term": m2.to_dict(),
                        "intruder_learned_atoms": [],
                        "note": (
                            f"Intruder delivers {m2.pretty()} to {init.actor} ({deriv}); "
                            f"{init.actor} accepts {y_nonce.name} as peer {init.peer}'s nonce."
                        ),
                    }
                    ev_send = {
                        "step": len(trace) + 2,
                        "role": init.role_id,
                        "sender": init.actor,
                        "receiver": init.peer,
                        "impersonating": None,
                        "derivation": "honest_send",
                        "message_pretty": m3.pretty(),
                        "message_term": m3.to_dict(),
                        "intruder_learned_atoms": learned,
                        "note": (
                            f"{init.actor} returns {m3.pretty()} to {init.peer}."
                            + (f" Intruder decrypts with sk(I) and learns {learned}!" if learned else "")
                        ),
                    }
                    next_items.append((
                        ProtocolState(tuple(new_inits), state.responders, new_k),
                        trace + (ev_recv, ev_send),
                    ))

        # 2. Responder transitions
        for idx, resp in enumerate(state.responders):
            if resp.step == 0:
                cands = _candidate_msg1_for_responder(resp, state.knowledge)
                for m1, u_nonce, u_agent, deriv in cands:
                    if variant == "nspk_1978":
                        m2 = PubEnc(Pair(u_nonce, mk_nonce(resp.nonce)), mk_pk(u_agent.name))
                    else:
                        m2 = PubEnc(
                            Pair(u_nonce, Pair(mk_nonce(resp.nonce), mk_agent(resp.actor))),
                            mk_pk(u_agent.name),
                        )
                    new_k = dy_analyze(state.knowledge | {m2})
                    learned = _newly_learned_atoms(state.knowledge, new_k)
                    new_resps = list(state.responders)
                    new_resps[idx] = ResponderState(
                        role_id=resp.role_id,
                        actor=resp.actor,
                        nonce=resp.nonce,
                        step=1,
                        claimed_peer=u_agent.name,
                        peer_nonce=u_nonce.name,
                    )
                    imp = u_agent.name if u_agent.name != "I" else None
                    ev_recv = {
                        "step": len(trace) + 1,
                        "role": resp.role_id,
                        "sender": f"I({u_agent.name})" if imp else "I",
                        "receiver": resp.actor,
                        "impersonating": imp,
                        "derivation": deriv,
                        "message_pretty": m1.pretty(),
                        "message_term": m1.to_dict(),
                        "intruder_learned_atoms": [],
                        "note": (
                            f"Intruder delivers {m1.pretty()} to {resp.actor} "
                            + (f"impersonating {u_agent.name}" if imp else "as I")
                            + f" ({deriv})."
                        ),
                    }
                    ev_send = {
                        "step": len(trace) + 2,
                        "role": resp.role_id,
                        "sender": resp.actor,
                        "receiver": f"I({u_agent.name})" if imp else "I",
                        "impersonating": None,
                        "derivation": "honest_send",
                        "message_pretty": m2.pretty(),
                        "message_term": m2.to_dict(),
                        "intruder_learned_atoms": learned,
                        "note": (
                            f"{resp.actor} replies {m2.pretty()} encrypted for {u_agent.name}; "
                            "intruder intercepts ciphertext on the network."
                        ),
                    }
                    next_items.append((
                        ProtocolState(state.initiators, tuple(new_resps), new_k),
                        trace + (ev_recv, ev_send),
                    ))
            elif resp.step == 1:
                cands3 = _candidate_msg3_for_responder(resp, state.knowledge)
                for m3, deriv in cands3:
                    new_resps = list(state.responders)
                    new_resps[idx] = ResponderState(
                        role_id=resp.role_id,
                        actor=resp.actor,
                        nonce=resp.nonce,
                        step=2,
                        claimed_peer=resp.claimed_peer,
                        peer_nonce=resp.peer_nonce,
                    )
                    imp = resp.claimed_peer if (resp.claimed_peer and resp.claimed_peer != "I") else None
                    ev_fin = {
                        "step": len(trace) + 1,
                        "role": resp.role_id,
                        "sender": f"I({resp.claimed_peer})" if imp else "I",
                        "receiver": resp.actor,
                        "impersonating": imp,
                        "derivation": deriv,
                        "message_pretty": m3.pretty(),
                        "message_term": m3.to_dict(),
                        "intruder_learned_atoms": [],
                        "note": (
                            f"Intruder delivers {m3.pretty()} to {resp.actor} ({deriv}); "
                            f"{resp.actor} completes session believing peer={resp.claimed_peer}!"
                        ),
                    }
                    next_items.append((
                        ProtocolState(state.initiators, tuple(new_resps), state.knowledge),
                        trace + (ev_fin,),
                    ))

        for nxt_state, nxt_trace in next_items:
            transitions_evaluated += 1
            if nxt_state not in visited:
                if len(visited) >= max_states:
                    exhaustive_complete = False
                    break
                visited.add(nxt_state)
                queue.append((nxt_state, nxt_trace))
        if not exhaustive_complete:
            break

    attack_found = bool(
        total_secrecy_violation_states > 0
        or total_auth_violation_states > 0
        or total_completed_mitm_states > 0
    )
    attack_trace = first_completed_mitm_trace if first_completed_mitm_trace is not None else (first_in_flight_leak_trace or [])
    leaked_secrets = (
        first_completed_mitm_eval["completed_secrecy_leaks"]
        if first_completed_mitm_eval is not None
        else first_in_flight_leak_secrets
    )
    auth_details = (
        first_completed_mitm_eval["auth_violations"]
        if first_completed_mitm_eval is not None
        else []
    )
    if attack_found and leaked_secrets and auth_details:
        attack_type = "LOWE_1995_MITM_SECRECY_AND_AUTHENTICATION_VIOLATION"
    elif attack_found and leaked_secrets:
        attack_type = "SECRECY_VIOLATION"
    elif attack_found and auth_details:
        attack_type = "AUTHENTICATION_VIOLATION"
    else:
        attack_type = "NONE"

    return _finalize_result({
        "protocol_variant": variant,
        "include_concurrent_honest_session": include_concurrent_honest_session,
        "initiator_only_honest": initiator_only_honest,
        "exhaustive_complete": exhaustive_complete,
        "states_explored": states_explored,
        "transitions_evaluated": transitions_evaluated,
        "attack_found": attack_found,
        "attack_type": attack_type,
        "secrecy_violation_states": total_secrecy_violation_states,
        "authentication_violation_states": total_auth_violation_states,
        "completed_mitm_states": total_completed_mitm_states,
        "leaked_secrets": leaked_secrets,
        "early_secrecy_breach_step": len(first_in_flight_leak_trace) if first_in_flight_leak_trace else None,
        "attack_trace_length": len(attack_trace),
        "attack_trace": attack_trace,
        "authentication_violations": auth_details,
        "honest_completion_reachable": honest_completion_trace is not None,
        "honest_completion_trace_length": len(honest_completion_trace) if honest_completion_trace else None,
    })


def solve_verify_dolev_yao_protocol(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action handler for `verify_dolev_yao_protocol`."""
    t0 = time.perf_counter()
    variant = params.get("protocol_variant", "both")
    if not isinstance(variant, str) or variant not in ("both", "nspk_1978", "nspk_lowe_1995"):
        raise ValueError("Parameter 'protocol_variant' must be 'both', 'nspk_1978', or 'nspk_lowe_1995'")
    include_concurrent = _parse_bool(params.get("include_concurrent_honest_session"), "include_concurrent_honest_session", True)
    max_states = _parse_int(params.get("max_states"), "max_states", MAX_BFS_STATES, 32, MAX_BFS_STATES)

    results: dict[str, Any] = {}
    if variant in ("both", "nspk_1978"):
        results["nspk_1978"] = verify_dolev_yao_variant(
            "nspk_1978",
            include_concurrent_honest_session=False,
            max_states=max_states,
        )
    if variant in ("both", "nspk_lowe_1995"):
        results["nspk_lowe_1995"] = verify_dolev_yao_variant(
            "nspk_lowe_1995",
            include_concurrent_honest_session=include_concurrent,
            max_states=max_states,
        )
        results["nspk_lowe_1995_honest_liveness"] = verify_dolev_yao_variant(
            "nspk_lowe_1995",
            initiator_only_honest=True,
            max_states=max_states,
        )

    verified = True
    if "nspk_1978" in results:
        r_old = results["nspk_1978"]
        verified = verified and bool(
            r_old["attack_found"]
            and r_old["attack_trace_length"] == 6
            and "Nb" in r_old["leaked_secrets"]
            and len(r_old["authentication_violations"]) >= 1
            and r_old["exhaustive_complete"]
        )
    if "nspk_lowe_1995" in results:
        r_fix = results["nspk_lowe_1995"]
        r_live = results["nspk_lowe_1995_honest_liveness"]
        verified = verified and bool(
            (not r_fix["attack_found"])
            and r_fix["secrecy_violation_states"] == 0
            and r_fix["authentication_violation_states"] == 0
            and r_fix["exhaustive_complete"]
            and (not r_live["attack_found"])
            and r_live["honest_completion_reachable"]
        )

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    return _finalize_result({
        "ok": True,
        "verified": verified,
        "action": "verify_dolev_yao_protocol",
        "mode": "verify_dolev_yao_protocol",
        "oracle": ORACLE_NAME,
        "tool_number": TOOL_NUMBER,
        "super_engine_number": SUPER_ENGINE_NUMBER,
        "wave": WAVE_TAG,
        "schema_version": SCHEMA_VERSION,
        "elapsed_ms": elapsed_ms,
        "protocol_variant": variant,
        "results": results,
    })


# ===========================================================================
# ENGINE 2: Zero-Trust Homelab Firewall / ACL Policy Reachability Auditor
# ===========================================================================
Box3D = tuple[int, int, int, int, int, int]  # (src_lo, src_hi, dst_lo, dst_hi, port_lo, port_hi)

IPV4_MIN = 0
IPV4_MAX = (1 << 32) - 1
PORT_MIN = 0
PORT_MAX = 65_535
IPV4_SPACE_SIZE = 1 << 32


@dataclass(frozen=True)
class FirewallRule:
    rule_id: str
    action: str  # "ALLOW" | "DENY"
    protocols: tuple[str, ...]  # subset of ("tcp", "udp")
    src_cidr: str
    dst_cidr: str
    src_range: tuple[int, int]
    dst_range: tuple[int, int]
    port_range: tuple[int, int]
    description: str = ""

    @property
    def box(self) -> Box3D:
        return (
            self.src_range[0],
            self.src_range[1],
            self.dst_range[0],
            self.dst_range[1],
            self.port_range[0],
            self.port_range[1],
        )


@dataclass(frozen=True)
class ProtectedServiceSpec:
    name: str
    protocol: str  # "tcp" | "udp"
    port_range: tuple[int, int]
    allowed_src_cidrs: tuple[str, ...]
    allowed_src_ranges: tuple[tuple[int, int], ...]
    dst_cidr: str = "0.0.0.0/0"
    dst_range: tuple[int, int] = (IPV4_MIN, IPV4_MAX)


def _parse_cidr_range(raw: str) -> tuple[str, tuple[int, int]]:
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("CIDR must be a non-empty string")
    net = ipaddress.IPv4Network(raw.strip(), strict=False)
    return str(net), (int(net.network_address), int(net.broadcast_address))


def _parse_port_range(raw: Any) -> tuple[int, int]:
    if raw is None or raw == "*" or raw == "any":
        return (PORT_MIN, PORT_MAX)
    if isinstance(raw, bool):
        raise ValueError("Port range cannot be boolean")
    if isinstance(raw, int):
        if raw < PORT_MIN or raw > PORT_MAX:
            raise ValueError(f"Port out of range [0, 65535]: {raw}")
        return (raw, raw)
    if isinstance(raw, (list, tuple)) and len(raw) == 2:
        lo, hi = raw[0], raw[1]
        if isinstance(lo, bool) or isinstance(hi, bool) or not isinstance(lo, int) or not isinstance(hi, int):
            raise ValueError("Port range tuple elements must be integers")
        if lo < PORT_MIN or hi > PORT_MAX or lo > hi:
            raise ValueError(f"Invalid port range: [{lo}, {hi}]")
        return (lo, hi)
    if isinstance(raw, str):
        s = raw.strip()
        if "-" in s:
            parts = s.split("-", 1)
            lo = int(parts[0].strip())
            hi = int(parts[1].strip())
        else:
            lo = hi = int(s)
        if lo < PORT_MIN or hi > PORT_MAX or lo > hi:
            raise ValueError(f"Invalid port range string: {raw!r}")
        return (lo, hi)
    raise ValueError(f"Unsupported port_range specification: {raw!r}")


def _parse_protocols(raw: Any) -> tuple[str, ...]:
    if raw is None:
        return ("tcp", "udp")
    if not isinstance(raw, str):
        raise ValueError("Rule 'protocol' must be a string ('tcp', 'udp', or 'any')")
    p = raw.strip().lower()
    if p == "any" or p == "*":
        return ("tcp", "udp")
    if p in ("tcp", "udp"):
        return (p,)
    raise ValueError(f"Unsupported protocol {raw!r}; expected 'tcp', 'udp', or 'any'")


def _parse_firewall_rule(raw: Mapping[str, Any], index: int) -> FirewallRule:
    if not isinstance(raw, Mapping):
        raise ValueError(f"Firewall rule at index {index} must be an object")
    rule_id = str(raw.get("rule_id", f"R{index + 1}")).strip()
    if not rule_id:
        rule_id = f"R{index + 1}"
    action_raw = raw.get("action")
    if not isinstance(action_raw, str) or action_raw.strip().upper() not in ("ALLOW", "DENY"):
        raise ValueError(f"Rule {rule_id}: 'action' must be 'ALLOW' or 'DENY'")
    action = action_raw.strip().upper()
    protocols = _parse_protocols(raw.get("protocol", "tcp"))
    src_cidr, src_range = _parse_cidr_range(str(raw.get("src_cidr", "0.0.0.0/0")))
    dst_cidr, dst_range = _parse_cidr_range(str(raw.get("dst_cidr", "0.0.0.0/0")))
    port_range = _parse_port_range(raw.get("port_range", raw.get("port", [0, 65535])))
    desc = str(raw.get("description", "")).strip()
    return FirewallRule(
        rule_id=rule_id,
        action=action,
        protocols=protocols,
        src_cidr=src_cidr,
        dst_cidr=dst_cidr,
        src_range=src_range,
        dst_range=dst_range,
        port_range=port_range,
        description=desc,
    )


def _parse_protected_service(raw: Mapping[str, Any], index: int) -> ProtectedServiceSpec:
    if not isinstance(raw, Mapping):
        raise ValueError(f"Protected service at index {index} must be an object")
    name = str(raw.get("name", f"service_{index + 1}")).strip() or f"service_{index + 1}"
    proto_raw = str(raw.get("protocol", "tcp")).strip().lower()
    if proto_raw not in ("tcp", "udp"):
        raise ValueError(f"Protected service {name}: protocol must be 'tcp' or 'udp'")
    port_range = _parse_port_range(raw.get("port_range", raw.get("port")))
    allowed_raw = raw.get("allowed_src_cidrs", ["127.0.0.1/32", "100.64.0.0/10"])
    if not isinstance(allowed_raw, (list, tuple)) or not allowed_raw:
        raise ValueError(f"Protected service {name}: 'allowed_src_cidrs' must be a non-empty list")
    cidrs: list[str] = []
    ranges: list[tuple[int, int]] = []
    for c in allowed_raw:
        cn, rg = _parse_cidr_range(str(c))
        cidrs.append(cn)
        ranges.append(rg)
    dst_cidr, dst_range = _parse_cidr_range(str(raw.get("dst_cidr", "0.0.0.0/0")))
    return ProtectedServiceSpec(
        name=name,
        protocol=proto_raw,
        port_range=port_range,
        allowed_src_cidrs=tuple(cidrs),
        allowed_src_ranges=tuple(ranges),
        dst_cidr=dst_cidr,
        dst_range=dst_range,
    )


def _box_volume(b: Box3D) -> int:
    return (b[1] - b[0] + 1) * (b[3] - b[2] + 1) * (b[5] - b[4] + 1)


def _box_intersect(a: Box3D, b: Box3D) -> Box3D | None:
    s0 = a[0] if a[0] >= b[0] else b[0]
    s1 = a[1] if a[1] <= b[1] else b[1]
    if s0 > s1:
        return None
    d0 = a[2] if a[2] >= b[2] else b[2]
    d1 = a[3] if a[3] <= b[3] else b[3]
    if d0 > d1:
        return None
    p0 = a[4] if a[4] >= b[4] else b[4]
    p1 = a[5] if a[5] <= b[5] else b[5]
    if p0 > p1:
        return None
    return (s0, s1, d0, d1, p0, p1)


def _box_subtract(a: Box3D, b: Box3D) -> list[Box3D]:
    """Exact pairwise-disjoint decomposition of `a \\ b` into <= 6 3D boxes."""
    inter = _box_intersect(a, b)
    if inter is None:
        return [a]
    sx0, sx1, dx0, dx1, p0, p1 = a
    ix0, ix1, id0, id1, ip0, ip1 = inter
    pieces: list[Box3D] = []
    if sx0 < ix0:
        pieces.append((sx0, ix0 - 1, dx0, dx1, p0, p1))
    if ix1 < sx1:
        pieces.append((ix1 + 1, sx1, dx0, dx1, p0, p1))
    if dx0 < id0:
        pieces.append((ix0, ix1, dx0, id0 - 1, p0, p1))
    if id1 < dx1:
        pieces.append((ix0, ix1, id1 + 1, dx1, p0, p1))
    if p0 < ip0:
        pieces.append((ix0, ix1, id0, id1, p0, ip0 - 1))
    if ip1 < p1:
        pieces.append((ix0, ix1, id0, id1, ip1 + 1, p1))
    return pieces


def _subtract_boxes(boxes: list[Box3D], blocker: Box3D) -> list[Box3D]:
    out: list[Box3D] = []
    for box in boxes:
        out.extend(_box_subtract(box, blocker))
        if len(out) > MAX_BOX_FRAGMENTS:
            raise ValueError(f"ACL box decomposition exceeded safe cap ({MAX_BOX_FRAGMENTS})")
    return out


def _merge_1d_intervals(intervals: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
    if not intervals:
        return []
    ordered = sorted(intervals)
    merged: list[tuple[int, int]] = [ordered[0]]
    for lo, hi in ordered[1:]:
        prev_lo, prev_hi = merged[-1]
        if lo <= prev_hi + 1:
            merged[-1] = (prev_lo, max(prev_hi, hi))
        else:
            merged.append((lo, hi))
    return merged


def _subtract_1d_intervals(
    intervals: Sequence[tuple[int, int]],
    exclusions: Sequence[tuple[int, int]],
) -> list[tuple[int, int]]:
    cur = _merge_1d_intervals(intervals)
    for ex_lo, ex_hi in _merge_1d_intervals(exclusions):
        nxt: list[tuple[int, int]] = []
        for lo, hi in cur:
            if hi < ex_lo or lo > ex_hi:
                nxt.append((lo, hi))
            else:
                if lo < ex_lo:
                    nxt.append((lo, ex_lo - 1))
                if hi > ex_hi:
                    nxt.append((ex_hi + 1, hi))
        cur = nxt
    return cur


def _intervals_to_cidrs(intervals: Sequence[tuple[int, int]], *, limit: int = 32) -> tuple[list[str], int]:
    cidrs: list[str] = []
    total = 0
    for lo, hi in intervals:
        for net in ipaddress.summarize_address_range(
            ipaddress.IPv4Address(lo),
            ipaddress.IPv4Address(hi),
        ):
            total += 1
            if len(cidrs) < limit:
                cidrs.append(str(net))
    return cidrs, total


def default_homelab_protected_services() -> list[dict[str, Any]]:
    """Default zero-trust homelab protected local model & orchestrator ports."""
    return [
        {
            "name": "deepseek_local_model_gateway",
            "protocol": "tcp",
            "port_range": [18799, 18799],
            "allowed_src_cidrs": ["127.0.0.1/32", "100.64.0.0/10"],
            "dst_cidr": "0.0.0.0/0",
        },
        {
            "name": "internal_orchestrator_rpc",
            "protocol": "tcp",
            "port_range": [18993, 18993],
            "allowed_src_cidrs": ["127.0.0.1/32", "100.64.0.0/10"],
            "dst_cidr": "0.0.0.0/0",
        },
    ]


def default_vulnerable_homelab_acl() -> list[dict[str, Any]]:
    """Misconfigured homelab ACL exhibiting shadowed rules & internet exposure of :18799/:18993."""
    return [
        {
            "rule_id": "R1_OVERBROAD_MODEL_RANGE",
            "action": "ALLOW",
            "protocol": "tcp",
            "src_cidr": "0.0.0.0/0",
            "dst_cidr": "0.0.0.0/0",
            "port_range": [18000, 19000],
            "description": "Accidental broad external allow across internal model port block",
        },
        {
            "rule_id": "R2_SHADOWED_DENY_18799",
            "action": "DENY",
            "protocol": "tcp",
            "src_cidr": "0.0.0.0/0",
            "dst_cidr": "0.0.0.0/0",
            "port_range": [18799, 18799],
            "description": "Intended external block on :18799 (dead/shadowed by R1!)",
        },
        {
            "rule_id": "R3_SHADOWED_TAILSCALE_18993",
            "action": "ALLOW",
            "protocol": "tcp",
            "src_cidr": "100.64.0.0/10",
            "dst_cidr": "0.0.0.0/0",
            "port_range": [18993, 18993],
            "description": "Tailscale allow for :18993 (redundant/shadowed by R1!)",
        },
        {
            "rule_id": "R4_DEFAULT_DENY",
            "action": "DENY",
            "protocol": "any",
            "src_cidr": "0.0.0.0/0",
            "dst_cidr": "0.0.0.0/0",
            "port_range": [0, 65535],
            "description": "Explicit catch-all deny",
        },
    ]


def default_hardened_homelab_acl() -> list[dict[str, Any]]:
    """Least-privilege zero-trust homelab ACL restricting :18799/:18993 to loopback + Tailscale."""
    return [
        {
            "rule_id": "R1_LOOPBACK_MODEL_18799",
            "action": "ALLOW",
            "protocol": "tcp",
            "src_cidr": "127.0.0.1/32",
            "dst_cidr": "0.0.0.0/0",
            "port_range": [18799, 18799],
            "description": "Loopback access to local DeepSeek gateway",
        },
        {
            "rule_id": "R2_TAILSCALE_MODEL_18799",
            "action": "ALLOW",
            "protocol": "tcp",
            "src_cidr": "100.64.0.0/10",
            "dst_cidr": "0.0.0.0/0",
            "port_range": [18799, 18799],
            "description": "Tailscale CGNAT mesh access to local DeepSeek gateway",
        },
        {
            "rule_id": "R3_LOOPBACK_RPC_18993",
            "action": "ALLOW",
            "protocol": "tcp",
            "src_cidr": "127.0.0.1/32",
            "dst_cidr": "0.0.0.0/0",
            "port_range": [18993, 18993],
            "description": "Loopback access to internal orchestrator RPC",
        },
        {
            "rule_id": "R4_TAILSCALE_RPC_18993",
            "action": "ALLOW",
            "protocol": "tcp",
            "src_cidr": "100.64.0.0/10",
            "dst_cidr": "0.0.0.0/0",
            "port_range": [18993, 18993],
            "description": "Tailscale CGNAT mesh access to internal orchestrator RPC",
        },
        {
            "rule_id": "R5_DEFAULT_DENY",
            "action": "DENY",
            "protocol": "any",
            "src_cidr": "0.0.0.0/0",
            "dst_cidr": "0.0.0.0/0",
            "port_range": [0, 65535],
            "description": "Explicit zero-trust default deny",
        },
    ]


def query_firewall_packet(
    rules: Sequence[FirewallRule],
    *,
    src_ip: str,
    dst_ip: str = "127.0.0.1",
    port: int,
    protocol: str = "tcp",
    default_policy: str = "DENY",
) -> dict[str, Any]:
    """Evaluate exact first-match firewall decision for a single concrete packet."""
    src_int = int(ipaddress.IPv4Address(src_ip.strip()))
    dst_int = int(ipaddress.IPv4Address(dst_ip.strip()))
    proto = protocol.strip().lower()
    if proto not in ("tcp", "udp"):
        raise ValueError(f"Query protocol must be 'tcp' or 'udp', got {protocol!r}")
    if isinstance(port, bool) or not isinstance(port, int) or port < PORT_MIN or port > PORT_MAX:
        raise ValueError(f"Query port out of range: {port!r}")
    for rule in rules:
        if proto not in rule.protocols:
            continue
        if (
            rule.src_range[0] <= src_int <= rule.src_range[1]
            and rule.dst_range[0] <= dst_int <= rule.dst_range[1]
            and rule.port_range[0] <= port <= rule.port_range[1]
        ):
            return {
                "src_ip": src_ip,
                "dst_ip": dst_ip,
                "port": port,
                "protocol": proto,
                "decision": rule.action,
                "matched_rule_id": rule.rule_id,
                "matched_default": False,
            }
    return {
        "src_ip": src_ip,
        "dst_ip": dst_ip,
        "port": port,
        "protocol": proto,
        "decision": default_policy,
        "matched_rule_id": None,
        "matched_default": True,
    }


def evaluate_firewall_policy(
    raw_rules: Sequence[Mapping[str, Any]],
    *,
    protected_services: Sequence[Mapping[str, Any]] | None = None,
    queries: Sequence[Mapping[str, Any]] | None = None,
    default_policy: str = "DENY",
) -> dict[str, Any]:
    """Exact IPv4 prefix-interval & port-range ACL reachability and shadow auditor."""
    if not isinstance(raw_rules, (list, tuple)) or len(raw_rules) > MAX_ACL_RULES:
        raise ValueError(f"ACL rules must be a list of length <= {MAX_ACL_RULES}")
    dp = str(default_policy).strip().upper()
    if dp not in ("DENY", "ALLOW"):
        raise ValueError("Parameter 'default_policy' must be 'DENY' or 'ALLOW'")

    rules = [_parse_firewall_rule(r, idx) for idx, r in enumerate(raw_rules)]
    svc_raw = list(protected_services) if protected_services is not None else default_homelab_protected_services()
    services = [_parse_protected_service(s, idx) for idx, s in enumerate(svc_raw)]

    # Track per-protocol earlier rule boxes & effective ALLOW boxes
    prior_boxes: dict[str, list[tuple[FirewallRule, Box3D]]] = {"tcp": [], "udp": []}
    effective_allow_boxes: dict[str, list[tuple[str, Box3D]]] = {"tcp": [], "udp": []}

    shadowed_rules: list[dict[str, Any]] = []
    partially_shadowed_rules: list[dict[str, Any]] = []
    overly_permissive_rules: list[dict[str, Any]] = []
    rule_reports: list[dict[str, Any]] = []

    for rule in rules:
        rbox = rule.box
        raw_vol = _box_volume(rbox) * len(rule.protocols)
        eff_vol = 0
        shadowers_by_id: dict[str, dict[str, Any]] = {}

        for proto in rule.protocols:
            rem: list[Box3D] = [rbox]
            for prev_rule, prev_box in prior_boxes[proto]:
                if not rem:
                    break
                intersects_any = any(_box_intersect(b, prev_box) is not None for b in rem)
                if intersects_any:
                    rem = _subtract_boxes(rem, prev_box)
                    kind = "conflicting" if prev_rule.action != rule.action else "redundant"
                    shadowers_by_id[prev_rule.rule_id] = {
                        "rule_id": prev_rule.rule_id,
                        "action": prev_rule.action,
                        "relation": kind,
                    }
            proto_eff = sum(_box_volume(b) for b in rem)
            eff_vol += proto_eff
            if rule.action == "ALLOW":
                for b in rem:
                    effective_allow_boxes[proto].append((rule.rule_id, b))
            prior_boxes[proto].append((rule, rbox))

        shadowed_ratio = 1.0 - (eff_vol / raw_vol) if raw_vol > 0 else 0.0
        status = "ACTIVE"
        if eff_vol == 0:
            status = "SHADOWED_DEAD"
            has_conflict = any(s["relation"] == "conflicting" for s in shadowers_by_id.values())
            shadowed_rules.append({
                "rule_id": rule.rule_id,
                "action": rule.action,
                "shadow_kind": "CONFLICTING_SHADOW" if has_conflict else "REDUNDANT_SHADOW",
                "shadowed_by": sorted(shadowers_by_id.values(), key=lambda x: x["rule_id"]),
                "src_cidr": rule.src_cidr,
                "port_range": list(rule.port_range),
            })
        elif eff_vol < raw_vol:
            status = "PARTIALLY_SHADOWED"
            partially_shadowed_rules.append({
                "rule_id": rule.rule_id,
                "action": rule.action,
                "shadowed_ratio": round(shadowed_ratio, 6),
                "shadowed_by": sorted(shadowers_by_id.values(), key=lambda x: x["rule_id"]),
            })

        # Flag wildcard/overly permissive active ALLOW rules (0.0.0.0/0 or huge /0-/8 public source)
        if rule.action == "ALLOW" and eff_vol > 0:
            src_span = rule.src_range[1] - rule.src_range[0] + 1
            port_span = rule.port_range[1] - rule.port_range[0] + 1
            if src_span >= (1 << 24) and port_span >= 1:
                overly_permissive_rules.append({
                    "rule_id": rule.rule_id,
                    "src_cidr": rule.src_cidr,
                    "src_ipv4_count": src_span,
                    "port_range": list(rule.port_range),
                    "reason": "Active ALLOW rule permits >= 2^24 source IPv4 addresses.",
                })

        rule_reports.append({
            "rule_id": rule.rule_id,
            "action": rule.action,
            "protocols": list(rule.protocols),
            "src_cidr": rule.src_cidr,
            "dst_cidr": rule.dst_cidr,
            "port_range": list(rule.port_range),
            "status": status,
            "shadowed_ratio": round(shadowed_ratio, 6),
        })

    # If default_policy == ALLOW, add uncovered complement boxes for each protocol
    if dp == "ALLOW":
        universe: Box3D = (IPV4_MIN, IPV4_MAX, IPV4_MIN, IPV4_MAX, PORT_MIN, PORT_MAX)
        for proto in ("tcp", "udp"):
            rem_u = [universe]
            for _, prev_box in prior_boxes[proto]:
                if not rem_u:
                    break
                rem_u = _subtract_boxes(rem_u, prev_box)
            for b in rem_u:
                effective_allow_boxes[proto].append(("DEFAULT_ALLOW", b))

    # Protected service unauthorized exposure analysis
    service_audits: list[dict[str, Any]] = []
    unauthorized_exposures: list[dict[str, Any]] = []
    for svc in services:
        svc_box: Box3D = (
            IPV4_MIN,
            IPV4_MAX,
            svc.dst_range[0],
            svc.dst_range[1],
            svc.port_range[0],
            svc.port_range[1],
        )
        allowed_src_intervals: list[tuple[int, int]] = []
        allowing_rule_ids: set[str] = set()
        for rid, allow_box in effective_allow_boxes[svc.protocol]:
            inter = _box_intersect(svc_box, allow_box)
            if inter is not None:
                allowed_src_intervals.append((inter[0], inter[1]))
                allowing_rule_ids.add(rid)

        merged_allowed = _merge_1d_intervals(allowed_src_intervals)
        total_allowed_ips = sum(hi - lo + 1 for lo, hi in merged_allowed)

        # Authorized IPs actually reachable vs expected allowed CIDRs
        unauth_intervals = _subtract_1d_intervals(merged_allowed, svc.allowed_src_ranges)
        unauth_ip_count = sum(hi - lo + 1 for lo, hi in unauth_intervals)
        unauth_cidrs_sample, unauth_cidr_total = _intervals_to_cidrs(unauth_intervals, limit=24)

        # Check whether authorized CIDRs (loopback / Tailscale) remain reachable
        authorized_missing = _subtract_1d_intervals(svc.allowed_src_ranges, merged_allowed)
        authorized_fully_reachable = len(authorized_missing) == 0

        rec = {
            "service": svc.name,
            "protocol": svc.protocol,
            "port_range": list(svc.port_range),
            "allowed_src_cidrs": list(svc.allowed_src_cidrs),
            "allowing_rule_ids": sorted(allowing_rule_ids),
            "total_reachable_ipv4_count": total_allowed_ips,
            "unauthorized_exposed_ipv4_count": unauth_ip_count,
            "unauthorized_exposed_cidrs_sample": unauth_cidrs_sample,
            "unauthorized_exposed_cidr_count": unauth_cidr_total,
            "authorized_sources_fully_reachable": authorized_fully_reachable,
            "exposed": unauth_ip_count > 0,
        }
        service_audits.append(rec)
        if unauth_ip_count > 0:
            unauthorized_exposures.append(rec)

    # Evaluate optional concrete reachability queries
    query_results: list[dict[str, Any]] = []
    if queries is not None:
        for q in queries:
            if not isinstance(q, Mapping):
                raise ValueError("Each query must be an object")
            query_results.append(
                query_firewall_packet(
                    rules,
                    src_ip=str(q.get("src_ip", "127.0.0.1")),
                    dst_ip=str(q.get("dst_ip", "127.0.0.1")),
                    port=int(q.get("port", 18799)),
                    protocol=str(q.get("protocol", "tcp")),
                    default_policy=dp,
                )
            )

    conflicting_shadows = [s for s in shadowed_rules if s["shadow_kind"] == "CONFLICTING_SHADOW"]
    compliant = bool(
        dp == "DENY"
        and len(unauthorized_exposures) == 0
        and len(shadowed_rules) == 0
        and len(overly_permissive_rules) == 0
        and all(s["authorized_sources_fully_reachable"] for s in service_audits)
    )

    return _finalize_result({
        "default_policy": dp,
        "rule_count": len(rules),
        "compliant": compliant,
        "shadowed_dead_rule_count": len(shadowed_rules),
        "conflicting_shadow_count": len(conflicting_shadows),
        "partially_shadowed_rule_count": len(partially_shadowed_rules),
        "overly_permissive_rule_count": len(overly_permissive_rules),
        "unauthorized_service_exposure_count": len(unauthorized_exposures),
        "total_unauthorized_exposed_ipv4_max": max(
            (s["unauthorized_exposed_ipv4_count"] for s in service_audits), default=0
        ),
        "shadowed_rules": shadowed_rules,
        "partially_shadowed_rules": partially_shadowed_rules,
        "overly_permissive_rules": overly_permissive_rules,
        "service_audits": service_audits,
        "rule_reports": rule_reports,
        "query_results": query_results,
    })


def solve_audit_firewall_acl(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action handler for `audit_firewall_acl`."""
    t0 = time.perf_counter()
    default_policy = str(params.get("default_policy", "DENY")).strip().upper()
    protected_services = params.get("protected_services")
    queries = params.get("queries")

    if "rules" in params and params["rules"] is not None:
        audit = evaluate_firewall_policy(
            params["rules"],
            protected_services=protected_services,
            queries=queries,
            default_policy=default_policy,
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return _finalize_result({
            "ok": True,
            "verified": True,
            "action": "audit_firewall_acl",
            "mode": "audit_firewall_acl",
            "oracle": ORACLE_NAME,
            "tool_number": TOOL_NUMBER,
            "super_engine_number": SUPER_ENGINE_NUMBER,
            "wave": WAVE_TAG,
            "schema_version": SCHEMA_VERSION,
            "elapsed_ms": elapsed_ms,
            "scenario": "custom",
            "audit": audit,
        })

    # Canonical comparison: misconfigured vulnerable homelab ACL vs hardened zero-trust ACL
    default_queries = queries if queries is not None else [
        {"src_ip": "127.0.0.1", "dst_ip": "127.0.0.1", "port": 18799, "protocol": "tcp"},
        {"src_ip": "100.88.12.34", "dst_ip": "100.88.12.1", "port": 18799, "protocol": "tcp"},
        {"src_ip": "203.0.113.55", "dst_ip": "10.0.0.5", "port": 18799, "protocol": "tcp"},
        {"src_ip": "198.51.100.99", "dst_ip": "10.0.0.5", "port": 18993, "protocol": "tcp"},
    ]
    vuln = evaluate_firewall_policy(
        default_vulnerable_homelab_acl(),
        protected_services=protected_services,
        queries=default_queries,
        default_policy="DENY",
    )
    hardened = evaluate_firewall_policy(
        default_hardened_homelab_acl(),
        protected_services=protected_services,
        queries=default_queries,
        default_policy="DENY",
    )
    expected_unauth_ips = IPV4_SPACE_SIZE - 1 - (1 << 22)  # 4,290,772,991
    verified = bool(
        (not vuln["compliant"])
        and vuln["shadowed_dead_rule_count"] == 2
        and vuln["conflicting_shadow_count"] == 1
        and vuln["unauthorized_service_exposure_count"] == 2
        and vuln["total_unauthorized_exposed_ipv4_max"] == expected_unauth_ips
        and hardened["compliant"]
        and hardened["shadowed_dead_rule_count"] == 0
        and hardened["unauthorized_service_exposure_count"] == 0
    )
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    return _finalize_result({
        "ok": True,
        "verified": verified,
        "action": "audit_firewall_acl",
        "mode": "audit_firewall_acl",
        "oracle": ORACLE_NAME,
        "tool_number": TOOL_NUMBER,
        "super_engine_number": SUPER_ENGINE_NUMBER,
        "wave": WAVE_TAG,
        "schema_version": SCHEMA_VERSION,
        "elapsed_ms": elapsed_ms,
        "scenario": "compare_homelab_zero_trust",
        "vulnerable_acl_audit": vuln,
        "hardened_acl_audit": hardened,
    })


# ===========================================================================
# ENGINE 3: Cryptographic Hygiene (Toy ECDSA Nonce-Reuse) & TVLA Welch t-Test
# ===========================================================================
# Verified prime-order toy elliptic curve strictly for educational/defensive proof:
#   E(F_2003): y^2 = x^3 + 3*x + 17 (mod 2003)
#   p = 2003 (prime, p == 3 mod 4), group order n = 2017 (prime), generator G = (3, 587).
TOY_EC_P = 2003
TOY_EC_A = 3
TOY_EC_B = 17
TOY_EC_N = 2017
TOY_EC_G: tuple[int, int] = (3, 587)

ECPoint = tuple[int, int] | None  # None denotes point at infinity O


@dataclass(frozen=True)
class ToyEllipticCurve:
    p: int = TOY_EC_P
    a: int = TOY_EC_A
    b: int = TOY_EC_B
    n: int = TOY_EC_N
    g: tuple[int, int] = TOY_EC_G

    def discriminant(self) -> int:
        return (4 * pow(self.a, 3, self.p) + 27 * pow(self.b, 2, self.p)) % self.p

    def is_on_curve(self, pt: ECPoint) -> bool:
        if pt is None:
            return True
        x, y = pt
        return (y * y - (x * x * x + self.a * x + self.b)) % self.p == 0

    def add(self, p1: ECPoint, p2: ECPoint) -> ECPoint:
        if p1 is None:
            return p2
        if p2 is None:
            return p1
        x1, y1 = p1
        x2, y2 = p2
        if x1 == x2 and (y1 + y2) % self.p == 0:
            return None
        if p1 == p2:
            if y1 % self.p == 0:
                return None
            lam = ((3 * x1 * x1 + self.a) * pow(2 * y1, -1, self.p)) % self.p
        else:
            lam = ((y2 - y1) * pow((x2 - x1) % self.p, -1, self.p)) % self.p
        x3 = (lam * lam - x1 - x2) % self.p
        y3 = (lam * (x1 - x3) - y1) % self.p
        return (x3, y3)

    def mul(self, k: int, pt: ECPoint) -> ECPoint:
        if pt is None or k % self.n == 0:
            return None
        k_mod = k % self.n
        result: ECPoint = None
        addend: ECPoint = pt
        while k_mod > 0:
            if k_mod & 1:
                result = self.add(result, addend)
            addend = self.add(addend, addend)
            k_mod >>= 1
        return result


TOY_CURVE = ToyEllipticCurve()


def _is_prime_small(val: int) -> bool:
    if val < 2:
        return False
    if val % 2 == 0:
        return val == 2
    d = 3
    while d * d <= val:
        if val % d == 0:
            return False
        d += 2
    return True


def toy_ecdsa_hash_to_z(message: str, n: int = TOY_EC_N) -> int:
    """Deterministically map a message to a non-zero scalar `z in [1, n-1]`."""
    digest = hashlib.sha256(message.encode("utf-8")).digest()
    return (int.from_bytes(digest, "big") % (n - 1)) + 1


def toy_ecdsa_deterministic_nonce(signing_scalar: int, z: int, n: int = TOY_EC_N) -> int:
    """RFC-6979-inspired HMAC-SHA256 deterministic unique nonce for toy curve."""
    key_bytes = signing_scalar.to_bytes(4, "big")
    msg_bytes = z.to_bytes(4, "big") + b"|toy_ecdsa_det_k_v1"
    mac = hmac.new(key_bytes, msg_bytes, hashlib.sha256).digest()
    return (int.from_bytes(mac, "big") % (n - 1)) + 1


def toy_ecdsa_sign(
    signing_scalar: int,
    z: int,
    k: int,
    curve: ToyEllipticCurve = TOY_CURVE,
) -> tuple[int, int]:
    """Sign scalar hash `z` with ephemeral nonce `k` on the toy elliptic curve."""
    if not (1 <= signing_scalar < curve.n):
        raise ValueError("Toy signing scalar must lie in [1, n - 1]")
    if not (1 <= k < curve.n):
        raise ValueError("Ephemeral nonce k must lie in [1, n - 1]")
    pt = curve.mul(k, curve.g)
    if pt is None:
        raise ValueError("Degenerate nonce produced point at infinity")
    r = pt[0] % curve.n
    if r == 0:
        raise ValueError("Degenerate r == 0; choose another nonce")
    s = (pow(k, -1, curve.n) * (z + r * signing_scalar)) % curve.n
    if s == 0:
        raise ValueError("Degenerate s == 0; choose another nonce")
    return (r, s)


def toy_ecdsa_verify(
    pub_point: tuple[int, int],
    z: int,
    r: int,
    s: int,
    curve: ToyEllipticCurve = TOY_CURVE,
) -> bool:
    """Exact ECDSA signature verification on `curve`."""
    if not curve.is_on_curve(pub_point):
        return False
    if not (1 <= r < curve.n and 1 <= s < curve.n):
        return False
    w = pow(s, -1, curve.n)
    u1 = (z * w) % curve.n
    u2 = (r * w) % curve.n
    pt = curve.add(curve.mul(u1, curve.g), curve.mul(u2, pub_point))
    if pt is None:
        return False
    return (pt[0] % curve.n) == r


def audit_ecdsa_nonce_reuse(
    signatures: Sequence[Mapping[str, Any]],
    *,
    pub_point: tuple[int, int] | None = None,
    curve: ToyEllipticCurve = TOY_CURVE,
) -> dict[str, Any]:
    """Detect ECDSA nonce reuse (`r1 == r2`) and construct algebraic recovery proof.

    For two distinct messages `(z1, r, s1)` and `(z2, r, s2)` signed with identical
    nonce `k`:
        s1 - s2 == k^(-1) * (z1 - z2) (mod n)
        ==> k = (z1 - z2) * (s1 - s2)^(-1) (mod n)
        ==> d = r^(-1) * (s1 * k - z1) (mod n)
    Also handles additive-inverse nonce collision `k2 == -k1 (mod n)` via `s1 + s2`.
    """
    n = curve.n
    by_r: dict[int, list[dict[str, Any]]] = {}
    hygiene_warnings: list[dict[str, Any]] = []
    valid_sig_count = 0

    for idx, sig in enumerate(signatures):
        msg_id = str(sig.get("msg_id", f"sig_{idx}"))
        z = int(sig["z"]) % n
        r = int(sig["r"])
        s = int(sig["s"])
        if r <= 0 or r >= n or s <= 0 or s >= n:
            hygiene_warnings.append({
                "msg_id": msg_id,
                "warning": "OUT_OF_RANGE_R_OR_S",
                "r": r,
                "s": s,
            })
            continue
        if pub_point is not None:
            if toy_ecdsa_verify(pub_point, z, r, s, curve):
                valid_sig_count += 1
            else:
                hygiene_warnings.append({
                    "msg_id": msg_id,
                    "warning": "INVALID_SIGNATURE_VERIFICATION",
                })
        if s > n // 2:
            hygiene_warnings.append({
                "msg_id": msg_id,
                "warning": "HIGH_S_MALLEABILITY",
                "s": s,
                "half_n": n // 2,
            })
        by_r.setdefault(r, []).append({"msg_id": msg_id, "z": z, "r": r, "s": s})

    reuse_findings: list[dict[str, Any]] = []
    for r_val, group in sorted(by_r.items()):
        if len(group) < 2:
            continue
        # Audit every distinct-hash pair sharing r
        for i in range(len(group)):
            for j in range(i + 1, len(group)):
                g1, g2 = group[i], group[j]
                z1, s1 = g1["z"], g1["s"]
                z2, s2 = g2["z"], g2["s"]
                if z1 == z2 and s1 == s2:
                    hygiene_warnings.append({
                        "msg_ids": [g1["msg_id"], g2["msg_id"]],
                        "warning": "EXACT_DUPLICATE_SIGNATURE",
                        "r": r_val,
                    })
                    continue

                dz = (z1 - z2) % n
                candidates: list[tuple[str, int]] = []
                ds_same = (s1 - s2) % n
                if ds_same != 0:
                    k_same = (dz * pow(ds_same, -1, n)) % n
                    candidates.append(("same_nonce_k", k_same))
                ds_neg = (s1 + s2) % n
                if ds_neg != 0:
                    k_neg = (dz * pow(ds_neg, -1, n)) % n
                    candidates.append(("negated_nonce_minus_k", k_neg))

                chosen_branch = None
                recovered_k = None
                recovered_d = None
                algebraic_verified = False

                for branch_name, k_cand in candidates:
                    if k_cand == 0:
                        continue
                    pt_k = curve.mul(k_cand, curve.g)
                    if pt_k is None or (pt_k[0] % n) != r_val:
                        continue
                    d_cand = (pow(r_val, -1, n) * (s1 * k_cand - z1)) % n
                    if d_cand == 0:
                        continue
                    pub_check = (pub_point is None) or (curve.mul(d_cand, curve.g) == pub_point)
                    # Also verify second signature reproduces s2 under k_cand (or -k_cand)
                    k2 = k_cand if branch_name == "same_nonce_k" else (n - k_cand) % n
                    s2_repro = (pow(k2, -1, n) * (z2 + r_val * d_cand)) % n
                    if pub_check and s2_repro == s2:
                        chosen_branch = branch_name
                        recovered_k = k_cand
                        recovered_d = d_cand
                        algebraic_verified = True
                        break

                reuse_findings.append({
                    "alert": "NONCE_REUSE_DETECTED",
                    "msg_ids": [g1["msg_id"], g2["msg_id"]],
                    "shared_r": r_val,
                    "z1": z1,
                    "z2": z2,
                    "s1": s1,
                    "s2": s2,
                    "branch": chosen_branch,
                    "recovered_k": recovered_k,
                    "recovered_toy_scalar_d": recovered_d,
                    "algebraic_proof_verified": algebraic_verified,
                    "formula": "k = (z1 - z2) * (s1 - s2)^(-1) mod n; d = r^(-1) * (s1*k - z1) mod n",
                })

    return _finalize_result({
        "curve": {
            "equation": f"y^2 = x^3 + {curve.a}*x + {curve.b} (mod {curve.p})",
            "p": curve.p,
            "a": curve.a,
            "b": curve.b,
            "n": curve.n,
            "generator_G": list(curve.g),
            "discriminant_mod_p": curve.discriminant(),
            "n_is_prime": _is_prime_small(curve.n),
            "nG_is_infinity": curve.mul(curve.n, curve.g) is None,
        },
        "signatures_audited": len(signatures),
        "signatures_verified_valid": valid_sig_count,
        "distinct_r_values": len(by_r),
        "nonce_reuse_detected": len(reuse_findings) > 0,
        "nonce_reuse_pair_count": len(reuse_findings),
        "reuse_findings": reuse_findings,
        "hygiene_warning_count": len(hygiene_warnings),
        "hygiene_warnings": hygiene_warnings,
    })


# --- Exact Regularized Incomplete Beta & Student-t Two-Sided p-Value ---
def _betacf(a: float, b: float, x: float) -> float:
    """Lentz's continued fraction for the incomplete beta function."""
    fpmin = 1e-300
    eps = 1e-14
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, 201):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _regularized_incomplete_beta(x: float, a: float, b: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    log_bt = (
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log(1.0 - x)
    )
    if log_bt < -740.0:
        bt = 0.0
    else:
        bt = math.exp(log_bt)
    if x < (a + 1.0) / (a + b + 2.0):
        val = bt * _betacf(a, b, x) / a
    else:
        val = 1.0 - bt * _betacf(b, a, 1.0 - x) / b
    return min(1.0, max(0.0, val))


def _student_t_two_sided_p_value(t_stat: float, dof: float) -> float:
    if not math.isfinite(t_stat) or not math.isfinite(dof) or dof <= 0.0:
        return 1.0
    if t_stat == 0.0:
        return 1.0
    x = dof / (dof + t_stat * t_stat)
    return _regularized_incomplete_beta(x, 0.5 * dof, 0.5)


def welch_t_test_tvla(
    class_a: Sequence[float] | np.ndarray,
    class_b: Sequence[float] | np.ndarray,
    *,
    threshold: float = TVLA_THRESHOLD_DEFAULT,
) -> dict[str, Any]:
    """ISO/IEC 17825 TVLA Welch's t-test for side-channel timing leakage (`|t| > 4.5`)."""
    a = np.asarray(class_a, dtype=np.float64)
    b = np.asarray(class_b, dtype=np.float64)
    if a.ndim != 1 or b.ndim != 1:
        raise ValueError("Timing sample arrays must be 1D")
    if a.size < 2 or b.size < 2:
        raise ValueError("Each timing class requires at least 2 samples")
    if a.size > MAX_TIMING_SAMPLES or b.size > MAX_TIMING_SAMPLES:
        raise ValueError(f"Timing array length exceeds cap ({MAX_TIMING_SAMPLES})")
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        raise ValueError("Non-finite timing sample rejected")

    n_a, n_b = int(a.size), int(b.size)
    mean_a = float(np.mean(a))
    mean_b = float(np.mean(b))
    var_a = float(np.var(a, ddof=1))
    var_b = float(np.var(b, ddof=1))
    se_sq = var_a / n_a + var_b / n_b

    zero_variance_step = False
    if se_sq <= 0.0:
        if mean_a == mean_b:
            t_stat = 0.0
            dof = float(n_a + n_b - 2)
            p_val = 1.0
        else:
            # Degenerate zero-variance distinct constants: report finite huge sentinel & flag
            zero_variance_step = True
            t_stat = 1e6 if mean_a > mean_b else -1e6
            dof = float(n_a + n_b - 2)
            p_val = 0.0
    else:
        se = math.sqrt(se_sq)
        t_stat = (mean_a - mean_b) / se
        denom = ((var_a / n_a) ** 2) / (n_a - 1) + ((var_b / n_b) ** 2) / (n_b - 1)
        dof = (se_sq * se_sq) / denom if denom > 0.0 else float(n_a + n_b - 2)
        p_val = _student_t_two_sided_p_value(t_stat, dof)

    abs_t = abs(t_stat)
    leak_detected = bool(abs_t > threshold)
    return _finalize_result({
        "n_a": n_a,
        "n_b": n_b,
        "mean_a": mean_a,
        "mean_b": mean_b,
        "mean_diff": mean_a - mean_b,
        "std_a": math.sqrt(max(0.0, var_a)),
        "std_b": math.sqrt(max(0.0, var_b)),
        "t_stat": t_stat,
        "abs_t": abs_t,
        "welch_satterthwaite_dof": dof,
        "two_sided_p_value": p_val,
        "tvla_threshold": float(threshold),
        "zero_variance_step": zero_variance_step,
        "leak_detected": leak_detected,
        "verdict": "TIMING_LEAK_DETECTED" if leak_detected else "CONSTANT_TIME_PASS",
    })


def insecure_early_exit_compare(a: bytes, b: bytes) -> bool:
    """Intentionally leaky variable-time byte comparator for defensive TVLA auditing."""
    if len(a) != len(b):
        return False
    for x, y in zip(a, b):
        if x != y:
            return False
    return True


def run_live_timing_side_channel_audit(
    *,
    buffer_len: int = 4096,
    n_trials: int = 120,
    leaky_repeats: int = 4,
    ct_repeats: int = 24,
    threshold: float = TVLA_THRESHOLD_DEFAULT,
) -> dict[str, Any]:
    """Measure live ABBA-interleaved wall-clock timings of early-exit vs `hmac.compare_digest`."""
    ref = bytes([0xA5] * buffer_len)
    miss_first = bytes([0x00]) + ref[1:]
    miss_last = ref[:-1] + bytes([0x00])

    # Warmup CPU caches and interpreter loop
    for _ in range(16):
        insecure_early_exit_compare(ref, miss_first)
        insecure_early_exit_compare(ref, miss_last)
        hmac.compare_digest(ref, miss_first)
        hmac.compare_digest(ref, miss_last)

    leaky_first_ns: list[float] = []
    leaky_last_ns: list[float] = []
    ct_first_ns: list[float] = []
    ct_last_ns: list[float] = []

    for i in range(n_trials):
        # ABBA ordering cancels monotonic thermal / CPU frequency drift
        order = (0, 1) if (i % 2 == 0) else (1, 0)
        for cls in order:
            cand = miss_first if cls == 0 else miss_last
            t0 = time.perf_counter_ns()
            for _ in range(leaky_repeats):
                insecure_early_exit_compare(ref, cand)
            dt_leaky = float(time.perf_counter_ns() - t0)
            if cls == 0:
                leaky_first_ns.append(dt_leaky)
            else:
                leaky_last_ns.append(dt_leaky)

            t1 = time.perf_counter_ns()
            for _ in range(ct_repeats):
                hmac.compare_digest(ref, cand)
            dt_ct = float(time.perf_counter_ns() - t1)
            if cls == 0:
                ct_first_ns.append(dt_ct)
            else:
                ct_last_ns.append(dt_ct)

    leaky_tvla = welch_t_test_tvla(leaky_first_ns, leaky_last_ns, threshold=threshold)
    ct_tvla = welch_t_test_tvla(ct_first_ns, ct_last_ns, threshold=threshold)
    return _finalize_result({
        "buffer_len_bytes": buffer_len,
        "n_trials_per_class": n_trials,
        "interleaving": "ABBA",
        "leaky_early_exit_tvla": leaky_tvla,
        "constant_time_compare_digest_tvla": ct_tvla,
        "distinguished_cleanly": bool(leaky_tvla["leak_detected"] and not ct_tvla["leak_detected"]),
    })


def run_deterministic_tvla_reference_audit(
    *,
    seed: int = 20261219,
    n_samples: int = 300,
    threshold: float = TVLA_THRESHOLD_DEFAULT,
) -> dict[str, Any]:
    """Deterministic seeded TVLA Welch's t-test benchmark (leaky vs constant-time distributions)."""
    rng = np.random.default_rng(seed)
    # Leaky variable-time model: mismatch at byte 0 (~520 ns) vs byte 31 (~790 ns)
    leaky_a = rng.normal(loc=520.0, scale=28.0, size=n_samples)
    leaky_b = rng.normal(loc=790.0, scale=30.0, size=n_samples)
    # Constant-time model: both classes drawn from identical distribution (~640 ns)
    ct_a = rng.normal(loc=640.0, scale=25.0, size=n_samples)
    ct_b = rng.normal(loc=640.0, scale=25.0, size=n_samples)

    leaky_tvla = welch_t_test_tvla(leaky_a, leaky_b, threshold=threshold)
    ct_tvla = welch_t_test_tvla(ct_a, ct_b, threshold=threshold)
    return _finalize_result({
        "seed": seed,
        "n_samples_per_class": n_samples,
        "leaky_distribution_tvla": leaky_tvla,
        "constant_time_distribution_tvla": ct_tvla,
        "distinguished_cleanly": bool(leaky_tvla["leak_detected"] and not ct_tvla["leak_detected"]),
    })


def solve_audit_crypto_timing_and_nonces(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action handler for `audit_crypto_timing_and_nonces`."""
    t0 = time.perf_counter()
    submode = str(params.get("submode", "full")).strip().lower()
    if submode not in ("full", "ecdsa_only", "tvla_only"):
        raise ValueError("Parameter 'submode' must be 'full', 'ecdsa_only', or 'tvla_only'")
    threshold = _parse_float(params.get("threshold"), "threshold", TVLA_THRESHOLD_DEFAULT, 0.5, 50.0)
    seed = _parse_int(params.get("seed"), "seed", 20261219, 0, (1 << 31) - 1)
    run_live = _parse_bool(params.get("run_live_benchmark"), "run_live_benchmark", True)

    out: dict[str, Any] = {
        "ok": True,
        "action": "audit_crypto_timing_and_nonces",
        "mode": "audit_crypto_timing_and_nonces",
        "oracle": ORACLE_NAME,
        "tool_number": TOOL_NUMBER,
        "super_engine_number": SUPER_ENGINE_NUMBER,
        "wave": WAVE_TAG,
        "schema_version": SCHEMA_VERSION,
        "submode": submode,
    }
    verified = True

    # Part A: ECDSA nonce-reuse audit
    if submode in ("full", "ecdsa_only"):
        if "signatures" in params and params["signatures"] is not None:
            raw_pub = params.get("pub_point")
            pub_pt = (int(raw_pub[0]), int(raw_pub[1])) if raw_pub is not None else None
            ecdsa_custom = audit_ecdsa_nonce_reuse(params["signatures"], pub_point=pub_pt)
            out["ecdsa_custom_audit"] = ecdsa_custom
        else:
            toy_d = 739  # strictly educational toy scalar in [1, 2016]
            toy_q = TOY_CURVE.mul(toy_d, TOY_CURVE.g)
            assert toy_q is not None

            # 1. Clean RFC-6979-style distinct-nonce batch (8 messages -> 0 alerts)
            clean_msgs = [f"homelab_release_manifest_v{i}" for i in range(1, 9)]
            clean_sigs = []
            for m in clean_msgs:
                z = toy_ecdsa_hash_to_z(m)
                k = toy_ecdsa_deterministic_nonce(toy_d, z)
                r, s = toy_ecdsa_sign(toy_d, z, k)
                clean_sigs.append({"msg_id": m, "z": z, "r": r, "s": s})
            clean_audit = audit_ecdsa_nonce_reuse(clean_sigs, pub_point=toy_q)

            # 2. Vulnerable reused-nonce batch: 3 distinct reused-nonce cases
            #    (2 identical-k pairs + 1 opposite-k pair `k` vs `n - k`) + 2 clean sigs
            reused_cases = [
                ("reused_A1", "tx_build_artifact_alpha", 419),
                ("reused_A2", "tx_build_artifact_beta", 419),
                ("reused_B1", "tx_model_checkpoint_gamma", 1237),
                ("reused_B2", "tx_model_checkpoint_delta", 1237),
                ("reused_C1", "tx_policy_bundle_eps", 881),
                ("reused_C2", "tx_policy_bundle_zeta", TOY_EC_N - 881),
                ("unique_D1", "tx_clean_attestation_1", 1511),
                ("unique_D2", "tx_clean_attestation_2", 1609),
            ]
            vuln_sigs = []
            for mid, text, k_val in reused_cases:
                z = toy_ecdsa_hash_to_z(text)
                r, s = toy_ecdsa_sign(toy_d, z, k_val)
                vuln_sigs.append({"msg_id": mid, "z": z, "r": r, "s": s})
            vuln_audit = audit_ecdsa_nonce_reuse(vuln_sigs, pub_point=toy_q)

            all_recovered_exact = (
                vuln_audit["nonce_reuse_pair_count"] == 3
                and all(
                    f["algebraic_proof_verified"] and f["recovered_toy_scalar_d"] == toy_d
                    for f in vuln_audit["reuse_findings"]
                )
            )
            ecdsa_ok = bool(
                clean_audit["signatures_verified_valid"] == len(clean_sigs)
                and not clean_audit["nonce_reuse_detected"]
                and vuln_audit["signatures_verified_valid"] == len(vuln_sigs)
                and all_recovered_exact
            )
            verified = verified and ecdsa_ok
            out["ecdsa_audit"] = {
                "toy_pub_point_Q": list(toy_q),
                "clean_deterministic_batch": clean_audit,
                "reused_nonce_vulnerable_batch": vuln_audit,
                "expected_reused_pairs": 3,
                "detected_reused_pairs": vuln_audit["nonce_reuse_pair_count"],
                "detection_recall": (
                    vuln_audit["nonce_reuse_pair_count"] / 3.0
                    if vuln_audit["nonce_reuse_pair_count"] <= 3
                    else 1.0
                ),
                "all_recovered_scalars_match_ground_truth": all_recovered_exact,
            }

    # Part B: TVLA Welch's t-test timing-leak audit
    if submode in ("full", "tvla_only"):
        if "class_a_samples" in params and "class_b_samples" in params:
            custom_tvla = welch_t_test_tvla(
                params["class_a_samples"],
                params["class_b_samples"],
                threshold=threshold,
            )
            out["tvla_custom_audit"] = custom_tvla
        else:
            det_tvla = run_deterministic_tvla_reference_audit(seed=seed, threshold=threshold)
            out["tvla_deterministic_reference"] = det_tvla
            tvla_ok = bool(det_tvla["distinguished_cleanly"])
            if run_live:
                live_tvla = run_live_timing_side_channel_audit(threshold=threshold)
                out["tvla_live_runtime_benchmark"] = live_tvla
                tvla_ok = tvla_ok and bool(live_tvla["distinguished_cleanly"])
            verified = verified and tvla_ok

    out["verified"] = verified
    out["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
    return _finalize_result(out)


# ===========================================================================
# ENGINE 4: SLSA / Supply-Chain RFC 6962 Domain-Separated SHA-256 Merkle Engine
# ===========================================================================
MERKLE_LEAF_PREFIX = b"\x00"
MERKLE_INTERNAL_PREFIX = b"\x01"


def merkle_hash_leaf(data: bytes) -> bytes:
    """RFC 6962 domain-separated leaf hash `SHA-256(0x00 || data)`."""
    return hashlib.sha256(MERKLE_LEAF_PREFIX + data).digest()


def merkle_hash_internal(left: bytes, right: bytes) -> bytes:
    """RFC 6962 domain-separated internal node hash `SHA-256(0x01 || left || right)`."""
    return hashlib.sha256(MERKLE_INTERNAL_PREFIX + left + right).digest()


def _largest_power_of_two_less_than(n: int) -> int:
    if n <= 1:
        raise ValueError("Expected n > 1")
    return 1 << ((n - 1).bit_length() - 1)


def _is_valid_sha256_hex(s: Any) -> bool:
    if not isinstance(s, str) or len(s) != 64:
        return False
    try:
        bytes.fromhex(s)
        return True
    except ValueError:
        return False


class SLSAMerkleTree:
    """Exact RFC 6962 domain-separated SHA-256 binary Merkle tree."""

    def __init__(self, leaves: Sequence[bytes]) -> None:
        if len(leaves) > MAX_MERKLE_LEAVES:
            raise ValueError(f"Merkle tree leaf count exceeds cap ({MAX_MERKLE_LEAVES})")
        self._leaves: tuple[bytes, ...] = tuple(bytes(x) for x in leaves)
        self._cache: dict[tuple[int, int], bytes] = {}
        self._root: bytes = self._mth(0, len(self._leaves))

    @property
    def size(self) -> int:
        return len(self._leaves)

    @property
    def root_bytes(self) -> bytes:
        return self._root

    @property
    def root_hex(self) -> str:
        return self._root.hex()

    def leaf_hash_hex(self, index: int) -> str:
        if index < 0 or index >= self.size:
            raise IndexError(f"Leaf index {index} out of range [0, {self.size - 1}]")
        return merkle_hash_leaf(self._leaves[index]).hex()

    def _mth(self, lo: int, hi: int) -> bytes:
        key = (lo, hi)
        if key in self._cache:
            return self._cache[key]
        n = hi - lo
        if n == 0:
            h = hashlib.sha256(b"").digest()
        elif n == 1:
            h = merkle_hash_leaf(self._leaves[lo])
        else:
            k = _largest_power_of_two_less_than(n)
            left_h = self._mth(lo, lo + k)
            right_h = self._mth(lo + k, hi)
            h = merkle_hash_internal(left_h, right_h)
        self._cache[key] = h
        return h

    def inclusion_proof(self, index: int) -> list[dict[str, str]]:
        """Generate exact `O(log N)` RFC 6962 inclusion proof for leaf `index`."""
        if index < 0 or index >= self.size:
            raise IndexError(f"Leaf index {index} out of range [0, {self.size - 1}]")
        return self._path(index, 0, self.size)

    def _path(self, rel_index: int, lo: int, hi: int) -> list[dict[str, str]]:
        n = hi - lo
        if n <= 1:
            return []
        k = _largest_power_of_two_less_than(n)
        if rel_index < k:
            sub = self._path(rel_index, lo, lo + k)
            sub.append({"side": "right", "hash": self._mth(lo + k, hi).hex()})
            return sub
        sub = self._path(rel_index - k, lo + k, hi)
        sub.append({"side": "left", "hash": self._mth(lo, lo + k).hex()})
        return sub

    def consistency_proof(self, first_size: int) -> list[str]:
        """Generate RFC 6962 Section 2.1.2 append-only consistency proof from `first_size` to `self.size`."""
        if first_size < 1 or first_size > self.size:
            raise ValueError(f"first_size must be in [1, {self.size}], got {first_size}")
        if first_size == self.size:
            return []
        return [h.hex() for h in self._subproof(first_size, 0, self.size, True)]

    def _subproof(self, m: int, lo: int, hi: int, b: bool) -> list[bytes]:
        n = hi - lo
        if m == n:
            return [] if b else [self._mth(lo, hi)]
        k = _largest_power_of_two_less_than(n)
        if m <= k:
            return self._subproof(m, lo, lo + k, b) + [self._mth(lo + k, hi)]
        return self._subproof(m - k, lo + k, hi, False) + [self._mth(lo, lo + k)]


def _expected_rfc6962_sides(leaf_index: int, tree_size: int) -> list[str]:
    if tree_size <= 1:
        return []
    k = _largest_power_of_two_less_than(tree_size)
    if leaf_index < k:
        return _expected_rfc6962_sides(leaf_index, k) + ["right"]
    return _expected_rfc6962_sides(leaf_index - k, tree_size - k) + ["left"]


def verify_merkle_inclusion_proof(
    leaf_data: bytes,
    proof: Sequence[Mapping[str, Any]],
    expected_root_hex: str,
    *,
    leaf_index: int | None = None,
    tree_size: int | None = None,
) -> dict[str, Any]:
    """Verify domain-separated SHA-256 Merkle inclusion proof in `O(log N)` hashes."""
    if not _is_valid_sha256_hex(expected_root_hex):
        return _finalize_result({"valid": False, "reason": "INVALID_EXPECTED_ROOT_HEX"})

    if tree_size is not None and leaf_index is not None:
        if tree_size < 1 or leaf_index < 0 or leaf_index >= tree_size:
            return _finalize_result({"valid": False, "reason": "INVALID_INDEX_OR_TREE_SIZE"})
        expected_sides = _expected_rfc6962_sides(leaf_index, tree_size)
        if len(proof) != len(expected_sides):
            return _finalize_result({
                "valid": False,
                "reason": "PROOF_LENGTH_MISMATCH",
                "expected_length": len(expected_sides),
                "actual_length": len(proof),
            })
        actual_sides = [step.get("side") if isinstance(step, Mapping) else None for step in proof]
        if actual_sides != expected_sides:
            return _finalize_result({
                "valid": False,
                "reason": "PROOF_DIRECTION_MISMATCH",
            })

    cur = merkle_hash_leaf(leaf_data)
    for idx, step in enumerate(proof):
        if not isinstance(step, Mapping):
            return _finalize_result({"valid": False, "reason": f"MALFORMED_STEP_{idx}"})
        side = step.get("side")
        sib_hex = step.get("hash")
        if side not in ("left", "right") or not _is_valid_sha256_hex(sib_hex):
            return _finalize_result({"valid": False, "reason": f"INVALID_STEP_{idx}"})
        sib = bytes.fromhex(sib_hex)
        if side == "right":
            cur = merkle_hash_internal(cur, sib)
        else:
            cur = merkle_hash_internal(sib, cur)

    computed_root = cur.hex()
    match = hmac.compare_digest(computed_root, expected_root_hex.lower())
    return _finalize_result({
        "valid": match,
        "reason": "OK" if match else "ROOT_DIGEST_MISMATCH",
        "proof_length": len(proof),
        "computed_root_hex": computed_root,
        "expected_root_hex": expected_root_hex.lower(),
    })


def verify_merkle_consistency_proof(
    first_size: int,
    second_size: int,
    first_root_hex: str,
    second_root_hex: str,
    proof_hexes: Sequence[str],
) -> dict[str, Any]:
    """Verify RFC 6962 Section 2.1.2 append-only Merkle tree consistency proof."""
    if not (_is_valid_sha256_hex(first_root_hex) and _is_valid_sha256_hex(second_root_hex)):
        return _finalize_result({"valid": False, "reason": "INVALID_ROOT_HEX"})
    if first_size < 1 or first_size > second_size:
        return _finalize_result({"valid": False, "reason": "INVALID_TREE_SIZES"})
    if first_size == second_size:
        ok = (len(proof_hexes) == 0) and hmac.compare_digest(first_root_hex.lower(), second_root_hex.lower())
        return _finalize_result({"valid": ok, "reason": "OK" if ok else "EQUAL_SIZE_MISMATCH"})
    if not proof_hexes or not all(_is_valid_sha256_hex(h) for h in proof_hexes):
        return _finalize_result({"valid": False, "reason": "INVALID_PROOF_HASHES"})

    proof = [bytes.fromhex(h) for h in proof_hexes]
    first_root = bytes.fromhex(first_root_hex)
    second_root = bytes.fromhex(second_root_hex)

    # RFC 6962-bis / Certificate Transparency standard consistency verification algorithm
    is_pow2 = (first_size & (first_size - 1)) == 0
    nodes = [first_root] + proof if is_pow2 else list(proof)

    fn = first_size - 1
    sn = second_size - 1
    while (fn & 1) == 1:
        fn >>= 1
        sn >>= 1

    fr = nodes[0]
    sr = nodes[0]
    for c in nodes[1:]:
        if sn == 0:
            return _finalize_result({"valid": False, "reason": "PROOF_TOO_LONG"})
        if (fn & 1) == 1 or fn == sn:
            fr = merkle_hash_internal(c, fr)
            sr = merkle_hash_internal(c, sr)
            while fn != 0 and (fn & 1) == 0:
                fn >>= 1
                sn >>= 1
        else:
            sr = merkle_hash_internal(sr, c)
        fn >>= 1
        sn >>= 1

    ok = (
        sn == 0
        and hmac.compare_digest(fr.hex(), first_root.hex())
        and hmac.compare_digest(sr.hex(), second_root.hex())
    )
    return _finalize_result({
        "valid": ok,
        "reason": "OK" if ok else "CONSISTENCY_MISMATCH",
        "first_size": first_size,
        "second_size": second_size,
        "proof_length": len(proof_hexes),
    })


def build_slsa_v1_statement(
    artifact_name: str,
    artifact_content: bytes,
    *,
    build_seq: int,
    builder_id: str = "https://local.exocore.invalid/builders/hermetic-v1",
) -> dict[str, Any]:
    """Build a canonical SLSA v1.0 in-toto provenance statement."""
    digest_hex = hashlib.sha256(artifact_content).hexdigest()
    return {
        "_type": "https://in-toto.io/Statement/v1",
        "subject": [
            {
                "name": artifact_name,
                "digest": {"sha256": digest_hex},
            }
        ],
        "predicateType": "https://slsa.dev/provenance/v1",
        "predicate": {
            "buildDefinition": {
                "buildType": "https://slsa.dev/hermetic-build/v1",
                "externalParameters": {"build_seq": build_seq, "artifact": artifact_name},
            },
            "runDetails": {
                "builder": {"id": builder_id},
                "metadata": {"invocationId": f"inv-{build_seq:04d}"},
            },
        },
    }


def validate_slsa_v1_statement(stmt: Mapping[str, Any]) -> bool:
    """Validate minimal structural invariants of a SLSA v1.0 in-toto provenance statement."""
    if not isinstance(stmt, Mapping):
        return False
    if stmt.get("_type") != "https://in-toto.io/Statement/v1":
        return False
    if stmt.get("predicateType") != "https://slsa.dev/provenance/v1":
        return False
    subjects = stmt.get("subject")
    if not isinstance(subjects, list) or not subjects:
        return False
    for sub in subjects:
        if not isinstance(sub, Mapping):
            return False
        dig = sub.get("digest")
        if not isinstance(sub.get("name"), str) or not sub["name"].strip():
            return False
        if not isinstance(dig, Mapping) or not _is_valid_sha256_hex(dig.get("sha256")):
            return False
    pred = stmt.get("predicate")
    if not isinstance(pred, Mapping):
        return False
    run_details = pred.get("runDetails")
    if not isinstance(run_details, Mapping):
        return False
    builder = run_details.get("builder")
    if not isinstance(builder, Mapping) or not isinstance(builder.get("id"), str) or not builder["id"].strip():
        return False
    return True


def _canonical_leaf_bytes(item: Any) -> bytes:
    if isinstance(item, bytes):
        return item
    if isinstance(item, str):
        return item.encode("utf-8")
    return _strict_dumps(_sanitize_json(item), sort_keys=True).encode("utf-8")


def run_slsa_merkle_tamper_battery(tree: SLSAMerkleTree, leaves: Sequence[bytes]) -> dict[str, Any]:
    """Execute 8 adversarial tamper & second-preimage rejection tests against `tree`."""
    if tree.size < 4:
        raise ValueError("Tamper battery requires at least 4 leaves")
    target_idx = min(2, tree.size - 1)
    leaf = leaves[target_idx]
    proof = tree.inclusion_proof(target_idx)
    root_hex = tree.root_hex

    cases: list[tuple[str, bool]] = []

    # 1. Leaf single-byte tamper
    tampered_leaf = bytes([leaf[0] ^ 0x01]) + leaf[1:]
    r1 = verify_merkle_inclusion_proof(tampered_leaf, proof, root_hex, leaf_index=target_idx, tree_size=tree.size)
    cases.append(("leaf_byte_flip", not r1["valid"]))

    # 2. Sibling hash single-bit tamper
    bad_proof_hash = copy.deepcopy(proof)
    h0 = bytearray(bytes.fromhex(bad_proof_hash[0]["hash"]))
    h0[0] ^= 0x80
    bad_proof_hash[0]["hash"] = bytes(h0).hex()
    r2 = verify_merkle_inclusion_proof(leaf, bad_proof_hash, root_hex, leaf_index=target_idx, tree_size=tree.size)
    cases.append(("proof_sibling_bit_flip", not r2["valid"]))

    # 3. Swapped sibling side ('left' <-> 'right')
    bad_proof_side = copy.deepcopy(proof)
    bad_proof_side[0]["side"] = "left" if bad_proof_side[0]["side"] == "right" else "right"
    r3 = verify_merkle_inclusion_proof(leaf, bad_proof_side, root_hex)
    cases.append(("swapped_sibling_side", not r3["valid"]))

    # 4. Wrong leaf index replay
    other_idx = (target_idx + 1) % tree.size
    r4 = verify_merkle_inclusion_proof(leaves[other_idx], proof, root_hex, leaf_index=target_idx, tree_size=tree.size)
    cases.append(("wrong_leaf_payload_for_proof", not r4["valid"]))

    # 5. Truncated proof
    r5 = verify_merkle_inclusion_proof(leaf, proof[:-1], root_hex, leaf_index=target_idx, tree_size=tree.size)
    cases.append(("truncated_proof", not r5["valid"]))

    # 6. Extra proof step appended
    extra_proof = proof + [{"side": "right", "hash": "00" * 32}]
    r6 = verify_merkle_inclusion_proof(leaf, extra_proof, root_hex)
    cases.append(("appended_extra_proof_step", not r6["valid"]))

    # 7. Second-preimage attack: present internal node preimage `left_hash || right_hash` as a leaf
    h_left = merkle_hash_leaf(leaves[0])
    h_right = merkle_hash_leaf(leaves[1])
    internal_01 = merkle_hash_internal(h_left, h_right)
    forged_leaf_preimage = h_left + h_right
    forged_leaf_hash = merkle_hash_leaf(forged_leaf_preimage)
    second_preimage_blocked = not hmac.compare_digest(forged_leaf_hash.hex(), internal_01.hex())
    # Also try proving `forged_leaf_preimage` against root using truncated proof starting above (0,1)
    proof_0 = tree.inclusion_proof(0)
    r7 = verify_merkle_inclusion_proof(forged_leaf_preimage, proof_0[1:], root_hex)
    cases.append(("second_preimage_internal_as_leaf", second_preimage_blocked and (not r7["valid"])))

    # 8. Duplicate-last-leaf malleability check (RFC 6962 prevents CVE-2012-2459)
    odd_leaves = list(leaves[:3])
    dup_leaves = odd_leaves + [odd_leaves[-1]]
    t_odd = SLSAMerkleTree(odd_leaves)
    t_dup = SLSAMerkleTree(dup_leaves)
    cases.append(("duplicate_last_leaf_root_distinct", not hmac.compare_digest(t_odd.root_hex, t_dup.root_hex)))

    # 9. Root digest bit-flip rejection
    r_bytes = bytearray(bytes.fromhex(root_hex))
    r_bytes[-1] ^= 0x01
    r9 = verify_merkle_inclusion_proof(leaf, proof, bytes(r_bytes).hex(), leaf_index=target_idx, tree_size=tree.size)
    cases.append(("root_digest_bit_flip", not r9["valid"]))

    rejected = sum(1 for _, ok in cases if ok)
    return _finalize_result({
        "cases_total": len(cases),
        "cases_rejected": rejected,
        "rejection_rate": rejected / len(cases),
        "all_rejected": rejected == len(cases),
        "details": {name: ok for name, ok in cases},
    })


def solve_verify_slsa_merkle_chain(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action handler for `verify_slsa_merkle_chain`."""
    t0 = time.perf_counter()
    run_tamper = _parse_bool(params.get("run_tamper_battery"), "run_tamper_battery", True)
    check_consistency = _parse_bool(params.get("check_consistency"), "check_consistency", True)

    statements_valid = True
    if "statements" in params and params["statements"] is not None:
        raw_stmts = params["statements"]
        if not isinstance(raw_stmts, list) or not raw_stmts:
            raise ValueError("Parameter 'statements' must be a non-empty list of SLSA statement objects")
        statements_valid = all(validate_slsa_v1_statement(s) for s in raw_stmts)
        leaf_bytes = [_canonical_leaf_bytes(s) for s in raw_stmts]
    elif "leaves" in params and params["leaves"] is not None:
        raw_leaves = params["leaves"]
        if not isinstance(raw_leaves, list) or not raw_leaves:
            raise ValueError("Parameter 'leaves' must be a non-empty list")
        leaf_bytes = [_canonical_leaf_bytes(x) for x in raw_leaves]
    else:
        # Default 13-leaf non-power-of-2 SLSA v1.0 provenance log for local model lab builds
        stmts = [
            build_slsa_v1_statement(
                f"deepseek_lab_artifact_{i:02d}.tar.zst",
                f"deterministic_build_payload_{i:02d}_wave37h".encode("utf-8"),
                build_seq=i,
            )
            for i in range(1, 14)
        ]
        statements_valid = all(validate_slsa_v1_statement(s) for s in stmts)
        leaf_bytes = [_canonical_leaf_bytes(s) for s in stmts]

    tree = SLSAMerkleTree(leaf_bytes)
    n = tree.size
    max_ologn_bound = 0 if n <= 1 else math.ceil(math.log2(n))

    verify_idx = params.get("verify_index")
    if verify_idx is not None:
        idx_i = _parse_int(verify_idx, "verify_index", 0, 0, n - 1)
        indices = [idx_i]
    else:
        indices = list(range(n))

    all_proofs_valid = True
    max_proof_len = 0
    sample_proof: list[dict[str, str]] = []
    for idx in indices:
        pf = tree.inclusion_proof(idx)
        max_proof_len = max(max_proof_len, len(pf))
        if not sample_proof and idx == indices[0]:
            sample_proof = pf
        res = verify_merkle_inclusion_proof(
            leaf_bytes[idx],
            pf,
            tree.root_hex,
            leaf_index=idx,
            tree_size=n,
        )
        if not res["valid"]:
            all_proofs_valid = False

    ologn_bound_ok = max_proof_len <= max_ologn_bound

    consistency_report: dict[str, Any] | None = None
    consistency_ok = True
    if check_consistency and n >= 4:
        first_n = max(1, n // 2)
        prefix_tree = SLSAMerkleTree(leaf_bytes[:first_n])
        cproof = tree.consistency_proof(first_n)
        cver = verify_merkle_consistency_proof(
            first_n, n, prefix_tree.root_hex, tree.root_hex, cproof
        )
        # Negative control: mutate prefix root and confirm consistency rejects
        bad_first = bytearray(bytes.fromhex(prefix_tree.root_hex))
        bad_first[0] ^= 0xFF
        cneg = verify_merkle_consistency_proof(
            first_n, n, bytes(bad_first).hex(), tree.root_hex, cproof
        )
        consistency_ok = bool(cver["valid"] and not cneg["valid"])
        consistency_report = {
            "first_size": first_n,
            "second_size": n,
            "first_root_hex": prefix_tree.root_hex,
            "second_root_hex": tree.root_hex,
            "proof_length": len(cproof),
            "valid": cver["valid"],
            "tampered_prefix_rejected": not cneg["valid"],
        }

    tamper_report: dict[str, Any] | None = None
    tamper_ok = True
    if run_tamper and n >= 4:
        tamper_report = run_slsa_merkle_tamper_battery(tree, leaf_bytes)
        tamper_ok = bool(tamper_report["all_rejected"])

    verified = bool(
        statements_valid
        and all_proofs_valid
        and ologn_bound_ok
        and consistency_ok
        and tamper_ok
    )
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    return _finalize_result({
        "ok": True,
        "verified": verified,
        "action": "verify_slsa_merkle_chain",
        "mode": "verify_slsa_merkle_chain",
        "oracle": ORACLE_NAME,
        "tool_number": TOOL_NUMBER,
        "super_engine_number": SUPER_ENGINE_NUMBER,
        "wave": WAVE_TAG,
        "schema_version": SCHEMA_VERSION,
        "elapsed_ms": elapsed_ms,
        "tree_size": n,
        "merkle_root_sha256": tree.root_hex,
        "domain_separation": {"leaf_prefix_hex": "00", "internal_prefix_hex": "01"},
        "slsa_statements_valid": statements_valid,
        "leaves_verified": len(indices),
        "all_inclusion_proofs_valid": all_proofs_valid,
        "max_proof_length": max_proof_len,
        "ceil_log2_n_bound": max_ologn_bound,
        "ologn_bound_satisfied": ologn_bound_ok,
        "sample_leaf_index": indices[0],
        "sample_inclusion_proof": sample_proof,
        "consistency_proof_audit": consistency_report,
        "tamper_battery": tamper_report,
    })


# ===========================================================================
# CERTIFICATION SUITE (`certify_defensive_secops_suite`, 14 Invariants)
# ===========================================================================
def solve_certify_defensive_secops_suite(params: Mapping[str, Any]) -> dict[str, Any]:
    """Run all 14 defensive verification invariants and optionally seal SHA-256 receipt."""
    t0 = time.perf_counter()
    write_cert = _parse_bool(params.get("write_cert"), "write_cert", False)
    raw_out_path = params.get("out_path")

    # 1. Dolev-Yao Term Algebra + Deduction Closure sanity check
    na = mk_nonce("Na")
    nb = mk_nonce("Nb")
    a_id = mk_agent("A")
    c_for_i = PubEnc(Pair(na, a_id), mk_pk("I"))
    c_for_b = PubEnc(nb, mk_pk("B"))
    k_closed = dy_analyze(frozenset({c_for_i, c_for_b, mk_sk("I"), mk_pk("B")}))
    inv01 = bool(
        na in k_closed
        and a_id in k_closed
        and nb not in k_closed
        and dy_can_derive(k_closed, PubEnc(Pair(na, a_id), mk_pk("B")))
        and dy_can_derive(k_closed, c_for_b)  # opaque forwarding allowed
        and not dy_can_derive(k_closed, nb)
    )

    # 2-4. Dolev-Yao NSPK vs NSPK-Lowe BFS model check
    dy_res = solve_verify_dolev_yao_protocol({
        "protocol_variant": "both",
        "include_concurrent_honest_session": True,
    })
    r_nspk = dy_res["results"]["nspk_1978"]
    r_lowe = dy_res["results"]["nspk_lowe_1995"]
    r_live = dy_res["results"]["nspk_lowe_1995_honest_liveness"]

    inv02 = bool(
        r_nspk["attack_found"]
        and r_nspk["exhaustive_complete"]
        and r_nspk["attack_trace_length"] == 6
        and "Nb" in r_nspk["leaked_secrets"]
        and len(r_nspk["authentication_violations"]) >= 1
    )
    inv03 = bool(
        (not r_lowe["attack_found"])
        and r_lowe["exhaustive_complete"]
        and r_lowe["secrecy_violation_states"] == 0
        and r_lowe["authentication_violation_states"] == 0
        and r_lowe["completed_mitm_states"] == 0
    )
    inv04 = bool(
        (not r_live["attack_found"])
        and r_live["exhaustive_complete"]
        and r_live["honest_completion_reachable"]
        and r_live["honest_completion_trace_length"] == 6
    )

    # 5-6. Firewall / ACL exact 3D interval audit
    acl_res = solve_audit_firewall_acl({})
    vuln_acl = acl_res["vulnerable_acl_audit"]
    hard_acl = acl_res["hardened_acl_audit"]
    expected_unauth_ips = IPV4_SPACE_SIZE - 1 - (1 << 22)  # 4,290,772,991

    inv05 = bool(
        (not vuln_acl["compliant"])
        and vuln_acl["shadowed_dead_rule_count"] == 2
        and vuln_acl["conflicting_shadow_count"] == 1
        and vuln_acl["unauthorized_service_exposure_count"] == 2
        and vuln_acl["total_unauthorized_exposed_ipv4_max"] == expected_unauth_ips
    )
    hard_queries = hard_acl["query_results"]
    inv06 = bool(
        hard_acl["compliant"]
        and hard_acl["shadowed_dead_rule_count"] == 0
        and hard_acl["unauthorized_service_exposure_count"] == 0
        and hard_acl["overly_permissive_rule_count"] == 0
        and hard_queries[0]["decision"] == "ALLOW"
        and hard_queries[1]["decision"] == "ALLOW"
        and hard_queries[2]["decision"] == "DENY"
        and hard_queries[3]["decision"] == "DENY"
    )

    # 7-9. Cryptographic hygiene (ECDSA nonce reuse) & TVLA Welch's t-test
    crypto_res = solve_audit_crypto_timing_and_nonces({
        "submode": "full",
        "run_live_benchmark": True,
        "seed": 20261219,
        "threshold": TVLA_THRESHOLD_DEFAULT,
    })
    ecdsa_block = crypto_res["ecdsa_audit"]
    clean_ec = ecdsa_block["clean_deterministic_batch"]
    vuln_ec = ecdsa_block["reused_nonce_vulnerable_batch"]
    det_tvla = crypto_res["tvla_deterministic_reference"]
    live_tvla = crypto_res["tvla_live_runtime_benchmark"]

    inv07 = bool(
        clean_ec["curve"]["discriminant_mod_p"] != 0
        and clean_ec["curve"]["n_is_prime"]
        and clean_ec["curve"]["nG_is_infinity"]
        and clean_ec["signatures_verified_valid"] == clean_ec["signatures_audited"]
        and not clean_ec["nonce_reuse_detected"]
    )
    inv08 = bool(
        vuln_ec["nonce_reuse_detected"]
        and ecdsa_block["detected_reused_pairs"] == 3
        and ecdsa_block["detection_recall"] == 1.0
        and ecdsa_block["all_recovered_scalars_match_ground_truth"]
    )
    inv09 = bool(
        det_tvla["distinguished_cleanly"]
        and det_tvla["leaky_distribution_tvla"]["abs_t"] > TVLA_THRESHOLD_DEFAULT
        and det_tvla["constant_time_distribution_tvla"]["abs_t"] <= TVLA_THRESHOLD_DEFAULT
        and live_tvla["distinguished_cleanly"]
        and live_tvla["leaky_early_exit_tvla"]["abs_t"] > TVLA_THRESHOLD_DEFAULT
        and live_tvla["constant_time_compare_digest_tvla"]["abs_t"] <= TVLA_THRESHOLD_DEFAULT
    )

    # 10-12. SLSA Merkle domain-separated inclusion, consistency & tamper battery
    slsa_13 = solve_verify_slsa_merkle_chain({"run_tamper_battery": True, "check_consistency": True})
    slsa_16 = solve_verify_slsa_merkle_chain({
        "leaves": [f"pow2_slsa_entry_{i:02d}" for i in range(16)],
        "run_tamper_battery": False,
        "check_consistency": True,
    })
    tb = slsa_13["tamper_battery"]
    inv10 = bool(
        tb["details"]["second_preimage_internal_as_leaf"]
        and tb["details"]["duplicate_last_leaf_root_distinct"]
    )
    inv11 = bool(
        slsa_13["all_inclusion_proofs_valid"]
        and slsa_13["ologn_bound_satisfied"]
        and slsa_13["slsa_statements_valid"]
        and slsa_13["consistency_proof_audit"]["valid"]
        and slsa_13["consistency_proof_audit"]["tampered_prefix_rejected"]
        and slsa_16["all_inclusion_proofs_valid"]
        and slsa_16["max_proof_length"] == 4
        and slsa_16["consistency_proof_audit"]["valid"]
    )
    inv12 = bool(tb["all_rejected"] and tb["rejection_rate"] == 1.0 and tb["cases_total"] == 9)

    # 13. Fail-closed input validation & strict finite JSON check
    bad_action = dispatch_defensive_protocol_acl_slsa({"action": "nonexistent_attack_mode"})
    bad_conflict = dispatch_defensive_protocol_acl_slsa({
        "action": "audit_firewall_acl",
        "mode": "verify_slsa_merkle_chain",
    })
    bad_nan = dispatch_defensive_protocol_acl_slsa({
        "action": "audit_crypto_timing_and_nonces",
        "params": {"threshold": float("nan")},
    })
    bad_traversal = False
    try:
        _resolve_safe_cert_path("../escaped_cert.json")
    except ValueError:
        bad_traversal = True
    inv13 = bool(
        (not bad_action["ok"])
        and (not bad_conflict["ok"])
        and (not bad_nan["ok"])
        and bad_traversal
    )

    # 14. Owner-sovereign defensive-only invariant
    sov = _owner_sovereign_block()
    inv14 = bool(
        sov["owner_sovereign_mode"] is True
        and sov["defensive_only"] is True
        and sov["base_weight_mutation"] == 0.0
        and sov["dynamic_code_exec_disabled"] is True
        and sov["network_io_disabled"] is True
        and sov["can_override_owner"] is False
        and sov["can_refuse"] is False
    )

    checks: dict[str, bool] = {
        "inv01_dy_term_algebra_and_deduction_closure_sound": inv01,
        "inv02_nspk_1978_lowe_mitm_6step_attack_discovered": inv02,
        "inv03_nspk_lowe_1995_zero_attacks_exhaustive": inv03,
        "inv04_nspk_lowe_1995_honest_liveness_verified": inv04,
        "inv05_acl_vulnerable_shadow_and_exposure_detected": inv05,
        "inv06_acl_hardened_zero_trust_compliant": inv06,
        "inv07_ecdsa_toy_curve_group_laws_and_signing_exact": inv07,
        "inv08_ecdsa_nonce_reuse_100pct_detected_and_algebraic_proof": inv08,
        "inv09_tvla_welch_t_test_distinguishes_leaky_vs_constant_time": inv09,
        "inv10_slsa_merkle_domain_separation_blocks_second_preimage": inv10,
        "inv11_slsa_merkle_ologn_inclusion_all_leaves_verified": inv11,
        "inv12_slsa_merkle_tamper_battery_100pct_rejected": inv12,
        "inv13_fail_closed_input_validation_and_strict_finite_json": inv13,
        "inv14_owner_sovereign_defensive_only_base_weight_mutation_zero": inv14,
    }
    checks_passed = sum(1 for v in checks.values() if v)
    checks_total = len(checks)
    all_verified = checks_passed == checks_total

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    cert_payload: dict[str, Any] = {
        "ok": all_verified,
        "verified": all_verified,
        "all_verified": all_verified,
        "action": "certify_defensive_secops_suite",
        "mode": "certify_defensive_secops_suite",
        "oracle": ORACLE_NAME,
        "tool_number": TOOL_NUMBER,
        "super_engine_number": SUPER_ENGINE_NUMBER,
        "wave": WAVE_TAG,
        "version": ORACLE_VERSION,
        "schema_version": SCHEMA_VERSION,
        "base_weight_mutation": 0.0,
        "checks": checks,
        "checks_passed": checks_passed,
        "checks_total": checks_total,
        "elapsed_ms": elapsed_ms,
        "summary": {
            "base_weight_mutation": 0.0,
            "dy_nspk_1978_attack_found": r_nspk["attack_found"],
            "dy_nspk_1978_attack_trace_steps": r_nspk["attack_trace_length"],
            "dy_nspk_1978_leaked_secrets": r_nspk["leaked_secrets"],
            "dy_nspk_1978_states_explored": r_nspk["states_explored"],
            "dy_nspk_lowe_1995_attack_found": r_lowe["attack_found"],
            "dy_nspk_lowe_1995_secrecy_violations": r_lowe["secrecy_violation_states"],
            "dy_nspk_lowe_1995_auth_violations": r_lowe["authentication_violation_states"],
            "dy_nspk_lowe_1995_states_explored": r_lowe["states_explored"],
            "dy_nspk_lowe_1995_honest_liveness_reachable": r_live["honest_completion_reachable"],
            "acl_vulnerable_shadowed_rules": vuln_acl["shadowed_dead_rule_count"],
            "acl_vulnerable_conflicting_shadows": vuln_acl["conflicting_shadow_count"],
            "acl_vulnerable_exposed_services": vuln_acl["unauthorized_service_exposure_count"],
            "acl_vulnerable_exposed_ipv4_count": vuln_acl["total_unauthorized_exposed_ipv4_max"],
            "acl_hardened_compliant": hard_acl["compliant"],
            "acl_hardened_shadowed_rules": hard_acl["shadowed_dead_rule_count"],
            "acl_hardened_exposed_ipv4_count": hard_acl["total_unauthorized_exposed_ipv4_max"],
            "ecdsa_toy_curve_p": TOY_EC_P,
            "ecdsa_toy_curve_n": TOY_EC_N,
            "ecdsa_clean_alerts": clean_ec["nonce_reuse_pair_count"],
            "ecdsa_reused_pairs_detected": ecdsa_block["detected_reused_pairs"],
            "ecdsa_reused_detection_recall": ecdsa_block["detection_recall"],
            "ecdsa_all_recovered_exact": ecdsa_block["all_recovered_scalars_match_ground_truth"],
            "tvla_threshold": TVLA_THRESHOLD_DEFAULT,
            "tvla_det_leaky_abs_t": round(det_tvla["leaky_distribution_tvla"]["abs_t"], 4),
            "tvla_det_ct_abs_t": round(det_tvla["constant_time_distribution_tvla"]["abs_t"], 4),
            "tvla_live_leaky_abs_t": round(live_tvla["leaky_early_exit_tvla"]["abs_t"], 4),
            "tvla_live_ct_abs_t": round(live_tvla["constant_time_compare_digest_tvla"]["abs_t"], 4),
            "slsa_merkle_tree13_root_sha256": slsa_13["merkle_root_sha256"],
            "slsa_merkle_tree13_max_proof_len": slsa_13["max_proof_length"],
            "slsa_merkle_tree16_max_proof_len": slsa_16["max_proof_length"],
            "slsa_merkle_tamper_rejected": tb["cases_rejected"],
            "slsa_merkle_tamper_total": tb["cases_total"],
            "slsa_merkle_tamper_rejection_rate": tb["rejection_rate"],
            "slsa_merkle_consistency_verified": slsa_13["consistency_proof_audit"]["valid"],
        },
    }

    receipt = _seal_receipt(cert_payload)
    out_file_str: str | None = None
    if write_cert:
        out_p = _resolve_safe_cert_path(raw_out_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(_strict_dumps(receipt, indent=2) + "\n", encoding="utf-8")
        out_file_str = str(out_p)

    response = dict(cert_payload)
    response["receipt"] = receipt
    response["payload_sha256"] = receipt["payload_sha256"]
    response["receipt_sha256"] = receipt["receipt_sha256"]
    if out_file_str is not None:
        response["out_path"] = out_file_str
    return _finalize_result(response)


# ===========================================================================
# Unified Fail-Closed Dispatcher & Tool Aliases
# ===========================================================================
_ACTION_HANDLERS = {
    "verify_dolev_yao_protocol": solve_verify_dolev_yao_protocol,
    "audit_firewall_acl": solve_audit_firewall_acl,
    "audit_crypto_timing_and_nonces": solve_audit_crypto_timing_and_nonces,
    "verify_slsa_merkle_chain": solve_verify_slsa_merkle_chain,
    "certify_defensive_secops_suite": solve_certify_defensive_secops_suite,
}


def tool_defensive_protocol_acl_slsa(
    action: str,
    params: Mapping[str, Any] | str | None = None,
) -> dict[str, Any]:
    """Two-argument fail-closed action executor."""
    try:
        if not isinstance(action, str) or not action.strip():
            return _fail("Missing or invalid required string argument 'action'")
        clean_action = action.strip()
        if clean_action not in _ACTION_HANDLERS:
            return _fail(
                f"Unknown action {clean_action!r}; supported: {list(SUPPORTED_ACTIONS)}",
                action=clean_action,
                error_code="UNKNOWN_ACTION",
            )
        if params is None:
            clean_params: dict[str, Any] = {}
        elif isinstance(params, str):
            if len(params.encode("utf-8", errors="ignore")) > MAX_JSON_ARG_BYTES:
                return _fail("JSON 'params' exceeds maximum allowed byte cap", action=clean_action)
            parsed = json.loads(params)
            if not isinstance(parsed, dict):
                return _fail("'params' JSON string must decode to an object", action=clean_action)
            clean_params = parsed
        elif isinstance(params, Mapping):
            clean_params = dict(params)
        else:
            return _fail(
                f"'params' must be a mapping or JSON object string, got {type(params).__name__}",
                action=clean_action,
            )
        _check_input_tree(clean_params)
        return _ACTION_HANDLERS[clean_action](clean_params)
    except Exception as exc:
        return _fail(
            f"{type(exc).__name__}: {exc}",
            action=action if isinstance(action, str) else None,
        )


def dispatch_defensive_protocol_acl_slsa(arguments: Mapping[str, Any] | str) -> dict[str, Any]:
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

        raw_action = payload.get("action")
        raw_mode = payload.get("mode")
        if raw_action is not None and raw_mode is not None:
            if not isinstance(raw_action, str) or not isinstance(raw_mode, str):
                return _fail("Arguments 'action' and 'mode' must be strings")
            if raw_action.strip() != raw_mode.strip():
                return _fail(
                    f"Conflicting 'action' ({raw_action!r}) and 'mode' ({raw_mode!r}) provided"
                )
            chosen = raw_action
        elif raw_action is not None:
            chosen = raw_action
        elif raw_mode is not None:
            chosen = raw_mode
        else:
            return _fail("Missing required string argument 'action' (or 'mode')")

        if not isinstance(chosen, str) or not chosen.strip():
            return _fail("Invalid required string argument 'action'")
        if len(chosen) > 128:
            return _fail("Argument 'action' exceeds maximum length (128)")
        action = chosen.strip()

        if "params" in payload:
            raw_params = payload["params"]
            if isinstance(raw_params, str):
                if len(raw_params.encode("utf-8", errors="ignore")) > MAX_JSON_ARG_BYTES:
                    return _fail(
                        f"JSON 'params' exceeds maximum size ({MAX_JSON_ARG_BYTES} bytes)",
                        action=action,
                    )
                raw_params = json.loads(raw_params)
            if not isinstance(raw_params, dict):
                return _fail(
                    f"'params' must be a JSON object, got {type(raw_params).__name__}",
                    action=action,
                )
            params = raw_params
        else:
            params = {k: v for k, v in payload.items() if k not in ("action", "mode")}

        return tool_defensive_protocol_acl_slsa(action, params)
    except Exception as exc:
        return _fail(f"{type(exc).__name__}: {exc}")


def run_tool(args: Mapping[str, Any] | str) -> dict[str, Any]:
    """Canonical standalone tool entrypoint for Tool #110 / Super-Engine #64."""
    return dispatch_defensive_protocol_acl_slsa(args)


def execute_tool(
    arguments: Mapping[str, Any] | str,
    params: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Unified execute_tool entrypoint accepting `(dict_or_json)` or `(action, params)`."""
    if isinstance(arguments, str) and params is not None:
        return dispatch_defensive_protocol_acl_slsa({"action": arguments, "params": dict(params)})
    return dispatch_defensive_protocol_acl_slsa(arguments)


dispatch = dispatch_defensive_protocol_acl_slsa


def run_canonical_demo() -> dict[str, Any]:
    """Run full 14-invariant defensive SecOps suite in-memory without writing disk."""
    res = solve_certify_defensive_secops_suite({"write_cert": False})
    return _finalize_result({k: v for k, v in res.items() if k != "receipt"})


def certify_oracle(out_path: Path | None = None) -> dict[str, Any]:
    """Run full 14-invariant certification suite and seal tamper-evident SHA-256 receipt."""
    target = out_path if out_path is not None else (LAB_ROOT / DEFAULT_CERT_REL_PATH)
    res = solve_certify_defensive_secops_suite({"write_cert": True, "out_path": str(target)})
    return res["receipt"]


run_certification = certify_oracle


# ---------------------------------------------------------------------------
# CLI Entrypoint (`--certify`, `--verify-receipt`, `--schema`, `--demo`, `--action`)
# ---------------------------------------------------------------------------
def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=ORACLE_NAME,
        description=(
            "Wave-37H Tool #110 / Super-Engine #64: Defensive SecOps — Dolev-Yao "
            "Symbolic Protocol Verifier (NSPK MITM vs Lowe Fix), Zero-Trust Firewall "
            "ACL Reachability & Shadow-Rule Auditor, Toy-Curve ECDSA Nonce-Reuse & "
            "TVLA Welch's t-Test Auditor, and SLSA RFC 6962 Merkle Provenance Verifier."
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
    parser.add_argument("--demo", action="store_true", help="Run deterministic defensive verification demo.")
    parser.add_argument("--action", "--mode", dest="action", type=str, default="", help="Action name for `run`.")
    parser.add_argument("--params", type=str, default="{}", help="JSON object string of action parameters.")
    parser.add_argument("--json", action="store_true", help="Emit full strict JSON output for demo.")
    parser.add_argument(
        "--out",
        type=str,
        default=str(LAB_ROOT / DEFAULT_CERT_REL_PATH),
        help=f"Output path for --certify receipt (default: {DEFAULT_CERT_REL_PATH}).",
    )
    parser.add_argument(
        "--verify-receipt",
        nargs="?",
        const=str(LAB_ROOT / DEFAULT_CERT_REL_PATH),
        default=None,
        help="Verify SHA-256 integrity of a receipt JSON (defaults to canonical cert path).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_cli_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.schema or args.command == "schema":
        print(_strict_dumps(get_openai_tool_schema(), indent=2))
        return 0

    if args.verify_receipt is not None or args.command == "verify-receipt":
        target = args.verify_receipt if args.verify_receipt else args.out
        verdict = verify_defensive_secops_receipt(Path(target))
        print(_strict_dumps(verdict, indent=2))
        return 0 if verdict.get("valid") else 1

    if args.certify or args.command == "certify":
        out_p = _resolve_safe_cert_path(args.out)
        receipt = certify_oracle(out_path=out_p)
        verdict = verify_defensive_secops_receipt(out_p)
        raw_bytes = out_p.read_bytes() if out_p.is_file() else b""
        summary = {
            "schema_version": receipt["schema_version"],
            "oracle": receipt["oracle"],
            "tool_number": receipt["tool_number"],
            "super_engine_number": receipt["super_engine_number"],
            "wave": receipt["wave"],
            "out_path": str(out_p),
            "byte_length": len(raw_bytes),
            "file_sha256": hashlib.sha256(raw_bytes).hexdigest(),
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

    if args.action or args.command == "run":
        if not args.action:
            print(_strict_dumps(_fail("Missing --action for run command"), indent=2))
            return 1
        res = dispatch_defensive_protocol_acl_slsa({"action": args.action, "params": args.params})
        print(_strict_dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.demo or args.command == "demo":
        res = run_canonical_demo()
        if args.json:
            print(_strict_dumps(res, indent=2))
        else:
            s = res["summary"]
            print(
                f"[Wave-37H Tool #110 / Super-Engine #64 Defensive SecOps DEMO] "
                f"Dolev-Yao(NSPK_1978_attack={s['dy_nspk_1978_attack_found']} "
                f"steps={s['dy_nspk_1978_attack_trace_steps']} leaked={s['dy_nspk_1978_leaked_secrets']} | "
                f"NSPK_Lowe_attacks={s['dy_nspk_lowe_1995_secrecy_violations']}/{s['dy_nspk_lowe_1995_auth_violations']} "
                f"live={s['dy_nspk_lowe_1995_honest_liveness_reachable']}) | "
                f"ACL(vuln_shadow={s['acl_vulnerable_shadowed_rules']}, "
                f"vuln_exposed_ips={s['acl_vulnerable_exposed_ipv4_count']} | "
                f"hardened_compliant={s['acl_hardened_compliant']}) | "
                f"Crypto(ECDSA_recall={s['ecdsa_reused_detection_recall']*100:.0f}%, "
                f"TVLA_live_leaky|t|={s['tvla_live_leaky_abs_t']}, "
                f"TVLA_live_ct|t|={s['tvla_live_ct_abs_t']}) | "
                f"SLSA_Merkle(N=13 max_pf={s['slsa_merkle_tree13_max_proof_len']}, "
                f"tamper_rej={s['slsa_merkle_tamper_rejected']}/{s['slsa_merkle_tamper_total']}) | "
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
    "DEFENSIVE_PROTOCOL_ACL_SLSA_TOOL_SCHEMA",
    "OPENAI_DEFENSIVE_PROTOCOL_ACL_SLSA_TOOL_SCHEMA",
    "get_openai_tool_schema",
    "Term",
    "Atom",
    "Pair",
    "PubEnc",
    "mk_agent",
    "mk_nonce",
    "mk_pk",
    "mk_sk",
    "mk_pair",
    "dy_analyze",
    "dy_can_derive",
    "InitiatorState",
    "ResponderState",
    "ProtocolState",
    "verify_dolev_yao_variant",
    "solve_verify_dolev_yao_protocol",
    "FirewallRule",
    "ProtectedServiceSpec",
    "default_homelab_protected_services",
    "default_vulnerable_homelab_acl",
    "default_hardened_homelab_acl",
    "query_firewall_packet",
    "evaluate_firewall_policy",
    "solve_audit_firewall_acl",
    "TOY_EC_P",
    "TOY_EC_A",
    "TOY_EC_B",
    "TOY_EC_N",
    "TOY_EC_G",
    "ToyEllipticCurve",
    "TOY_CURVE",
    "toy_ecdsa_hash_to_z",
    "toy_ecdsa_deterministic_nonce",
    "toy_ecdsa_sign",
    "toy_ecdsa_verify",
    "audit_ecdsa_nonce_reuse",
    "TVLA_THRESHOLD_DEFAULT",
    "welch_t_test_tvla",
    "insecure_early_exit_compare",
    "run_live_timing_side_channel_audit",
    "run_deterministic_tvla_reference_audit",
    "solve_audit_crypto_timing_and_nonces",
    "MERKLE_LEAF_PREFIX",
    "MERKLE_INTERNAL_PREFIX",
    "merkle_hash_leaf",
    "merkle_hash_internal",
    "SLSAMerkleTree",
    "verify_merkle_inclusion_proof",
    "verify_merkle_consistency_proof",
    "build_slsa_v1_statement",
    "validate_slsa_v1_statement",
    "run_slsa_merkle_tamper_battery",
    "solve_verify_slsa_merkle_chain",
    "solve_certify_defensive_secops_suite",
    "tool_defensive_protocol_acl_slsa",
    "dispatch_defensive_protocol_acl_slsa",
    "dispatch",
    "run_tool",
    "execute_tool",
    "verify_defensive_secops_receipt",
    "verify_receipt",
    "run_canonical_demo",
    "certify_oracle",
    "run_certification",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
