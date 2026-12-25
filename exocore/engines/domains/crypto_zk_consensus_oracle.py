#!/usr/bin/env python3
"""Tool #28: Deterministic Cryptography, Post-Quantum NTT/LWE, Zero-Knowledge Proofs & BFT Consensus Verifier.

100% deterministic, zero-fabrication cryptographic math, post-quantum ring algebra,
and Byzantine Fault Tolerant (BFT) distributed consensus verification engine built
purely on the Python standard library (ZERO third-party dependencies, ZERO eval/exec/
compile/__import__, strict size/round caps, guaranteed finite JSON-serializable outputs).

Modes:
  1. `zk_schnorr_pedersen_merkle`:
     - `schnorr_nizk`: Exact Schnorr Non-Interactive Zero-Knowledge (NIZK) proof of discrete
       logarithm knowledge (y = g^x mod p, domain-separated Fiat-Shamir SHA-256 challenge
       c = H(...) mod q, response s = k + c*x mod q) generation + independent verifier with
       subgroup checks (rejects tampered challenge, tampered response, tampered commitment,
       tampered message, wrong public key, or small-subgroup elements).
     - `pedersen_commitment`: Exact Pedersen homomorphic commitments C(v, r) = g^v h^r mod p
       with Nothing-Up-My-Sleeve (NUMS) SHA-256 hash-to-subgroup generator h (verifiably
       unknown discrete log), verifying exact additive homomorphism
       C(v1, r1) * C(v2, r2) == C(v1 + v2, r1 + r2) mod p (generalized to m-term sums,
       differences, and scalar multiplication) plus binding/opening verification.
     - `shamir_secret_sharing`: Exact t-of-n Shamir Secret Sharing over a prime field F_p
       via exact Lagrange interpolation at x = 0 (proving any t shares recover exact secret S,
       verifying over-determined share consistency, and constructively proving that t-1 shares
       leave S information-theoretically undetermined across distinct candidate secrets).
     - `merkle_tree`: Exact domain-separated SHA-256 Merkle tree (0x00 leaf prefix, 0x01
       internal node prefix preventing second-preimage attacks), root computation, inclusion
       proof generation, and constant-time independent verification rejecting single-bit leaf,
       sibling, direction, or root tampering.
     - `full_suite`: End-to-end verification across all four primitives in one call.

  2. `pqc_lattice_ntt_lwe`:
     - `ntt_multiply` (plus `ntt_forward` / `ntt_inverse`): Exact Negacyclic Number-Theoretic
       Transform (NTT / INTT) in R_q = Z_q[X]/(X^n + 1) supporting both:
         * Exact NIST FIPS 203 ML-KEM / CRYSTALS-Kyber 7-layer incomplete quadratic NTT
           (q = 3329, n = 256, zeta = 17, 128 quadratic factors X^2 - zeta^{2*br7(i)+1});
         * Complete linear negacyclic NTT for any prime q and power-of-2 n with 2n | (q - 1)
           (including q = 3329 with n in {4, 8, 16, 32, 64, 128}, NewHope q = 12289, and
           FIPS 204 ML-DSA / Dilithium q = 8380417).
       Verifies bit-for-bit equality `ntt_mul(a, b) == schoolbook_negacyclic_mul(a, b)`
       and exact transform invertibility `INTT(NTT(a)) == a`.
     - `ring_lwe` (supports Ring-LWE k=1 and Module-LWE k in {1..4}): Exact KeyGen, Encrypt,
       Decrypt over R_q = Z_q[X]/(X^n + 1) using exact NTT multiplication, deterministic CBD_eta
       or custom noise polynomials, and exact decryption-noise margin verification
       (||e_eff||_inf < q/4 and exact algebraic identity e_eff == center_q(w - Delta * m)).
     - `noise_margin_audit`: Standalone exact effective-noise & q/4 margin calculator.

  3. `bft_consensus_safety_checker`:
     - `quorum_safety`: Exact Byzantine Quorum Intersection, Safety & Liveness Verifier for
       arbitrary (n, f, q_size) (and optional asymmetric (q1, q2) or weighted stakes). Checks
       n >= 3f + 1, computes exact min quorum intersection max(0, q1 + q2 - n) and minimum
       honest overlap, flags split-brain safety violations when q1 + q2 - n <= f, flags
       liveness violations when n - f < max(q1, q2), and emits verified constructive attack
       witnesses (explicit split-brain quorums Q1, Q2 with zero honest overlap or silent-fault
       liveness stall sets).
     - `pbft_audit`: PBFT (Prepare/Commit) and HotStuff (3-phase & chained 3-chain) Vote-
       Certificate & Double-Vote Equivocation Auditor. Validates validator membership,
       separates idempotent retransmissions from Byzantine equivocation (same replica signing
       conflicting digests in the same (view, phase)), checks optional HMAC-SHA256 vote tags,
       detects conflicting QCs / observed split-brain finality, and computes exact finality.
"""
from __future__ import annotations

from collections import defaultdict
import hashlib
import hmac
import itertools
import json
import math
from typing import Any


# ---------------------------------------------------------------------------
# Strict Resource & Safety Caps
# ---------------------------------------------------------------------------
_MAX_PRIME_BITS = 2048
_MAX_MESSAGE_BYTES = 16_384
_MAX_PEDERSEN_TERMS = 256
_MAX_SHAMIR_SHARES = 256
_MAX_SHAMIR_ENUM_SUBSETS = 500
_MAX_MERKLE_LEAVES = 4_096
_MAX_MERKLE_PROOF_DEPTH = 64
_MAX_NTT_DEGREE = 1_024
_MAX_NTT_MODULUS = (1 << 61) - 1
_MAX_LWE_MODULE_RANK = 8
_MAX_LWE_CBD_ETA = 16
_MAX_BFT_REPLICAS = 10_000
_MAX_BFT_VOTES = 20_000
_MAX_BFT_WITNESS_LIST = 64
_MAX_HASH_TRIES = 4_096


# ---------------------------------------------------------------------------
# Pre-Verified Nothing-Up-My-Sleeve (NUMS) Safe Prime Groups (p = 2q + 1)
# Largest safe primes strictly below 2^64, 2^128, 2^256, plus RFC 3526 MODP-2048
# ---------------------------------------------------------------------------
_NAMED_SAFE_GROUPS: dict[str, dict[str, int | str]] = {
    "safe_64": {
        "name": "safe_64",
        "description": "Largest 64-bit safe prime p = 2^64 - 1469, q = (p-1)/2, g = 4",
        "p": (1 << 64) - 1469,
        "q": ((1 << 64) - 1470) // 2,
        "g": 4,
    },
    "safe_128": {
        "name": "safe_128",
        "description": "Largest 128-bit safe prime p = 2^128 - 15449, q = (p-1)/2, g = 4",
        "p": (1 << 128) - 15449,
        "q": ((1 << 128) - 15450) // 2,
        "g": 4,
    },
    "safe_256": {
        "name": "safe_256",
        "description": "Largest 256-bit safe prime p = 2^256 - 36113, q = (p-1)/2, g = 4",
        "p": (1 << 256) - 36113,
        "q": ((1 << 256) - 36114) // 2,
        "g": 4,
    },
    "rfc3526_2048": {
        "name": "rfc3526_2048",
        "description": "RFC 3526 Group 14 2048-bit MODP safe prime, order-q generator g = 4",
        "p": int(
            "FFFFFFFFFFFFFFFFC90FDAA22168C234C4C6628B80DC1CD1"
            "29024E088A67CC74020BBEA63B139B22514A08798E3404DD"
            "EF9519B3CD3A431B302B0A6DF25F14374FE1356D6D51C245"
            "E485B576625E7EC6F44C42E9A637ED6B0BFF5CB6F406B7ED"
            "EE386BFB5A899FA5AE9F24117C4B1FE649286651ECE45B3D"
            "C2007CB8A163BF0598DA48361C55D39A69163FA8FD24CF5F"
            "83655D23DCA3AD961C62F356208552BB9ED529077096966D"
            "670C354E4ABC9804F1746C08CA18217C32905E462E36CE3B"
            "E39E772C180E86039B2783A2EC07A28FB5C55DF06F4C52C9"
            "DE2BCBF6955817183995497CEA956AE515D2261898FA0510"
            "15728E5A8AACAA68FFFFFFFFFFFFFFFF",
            16,
        ),
        "q": (
            int(
                "FFFFFFFFFFFFFFFFC90FDAA22168C234C4C6628B80DC1CD1"
                "29024E088A67CC74020BBEA63B139B22514A08798E3404DD"
                "EF9519B3CD3A431B302B0A6DF25F14374FE1356D6D51C245"
                "E485B576625E7EC6F44C42E9A637ED6B0BFF5CB6F406B7ED"
                "EE386BFB5A899FA5AE9F24117C4B1FE649286651ECE45B3D"
                "C2007CB8A163BF0598DA48361C55D39A69163FA8FD24CF5F"
                "83655D23DCA3AD961C62F356208552BB9ED529077096966D"
                "670C354E4ABC9804F1746C08CA18217C32905E462E36CE3B"
                "E39E772C180E86039B2783A2EC07A28FB5C55DF06F4C52C9"
                "DE2BCBF6955817183995497CEA956AE515D2261898FA0510"
                "15728E5A8AACAA68FFFFFFFFFFFFFFFF",
                16,
            )
            - 1
        )
        // 2,
        "g": 4,
    },
}

_DEFAULT_SHAMIR_PRIME_127 = (1 << 127) - 1  # Mersenne prime M127
_DEFAULT_SHAMIR_PRIME_255 = (1 << 255) - 19  # Curve25519 field prime

# NIST FIPS 203 ML-KEM / CRYSTALS-Kyber canonical ring parameters
_KYBER_Q = 3329
_KYBER_N = 256
_KYBER_ZETA = 17  # primitive 256-th root of unity mod 3329 (17^128 == -1 mod 3329)


# ---------------------------------------------------------------------------
# OpenAI Function-Calling Tool Schema
# ---------------------------------------------------------------------------
CRYPTO_ZK_CONSENSUS_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "crypto_zk_consensus_oracle",
        "description": (
            "100% deterministic Cryptography, Post-Quantum Lattice NTT/LWE, Zero-Knowledge Proofs "
            "& BFT Distributed Consensus Verifier (pure Python stdlib only; zero third-party deps, "
            "zero eval/exec, strict caps, finite JSON-safe outputs). Modes: "
            "`zk_schnorr_pedersen_merkle` (op: `schnorr_nizk` exact Schnorr NIZK discrete-log "
            "proof generation & independent Fiat-Shamir SHA-256 verification rejecting tampered "
            "challenge/response/commitment/message/public-key; op: `pedersen_commitment` exact "
            "homomorphic C(v,r)=g^v h^r mod p with NUMS h verifying C(v1,r1)*C(v2,r2)=C(v1+v2,r1+r2) "
            "& opening binding; op: `shamir_secret_sharing` exact t-of-n Shamir splitting, Lagrange "
            "interpolation recovery at x=0 & constructive (t-1)-threshold secrecy proof; "
            "op: `merkle_tree` domain-separated SHA-256 Merkle root, inclusion proof & tamper-rejecting "
            "verification; op: `full_suite`), "
            "`pqc_lattice_ntt_lwe` (op: `ntt_multiply`/`ntt_forward`/`ntt_inverse` exact negacyclic "
            "NTT/INTT in Z_q[X]/(X^n+1) supporting FIPS 203 ML-KEM/Kyber q=3329,n=256 and power-of-2 "
            "complete/quadratic NTTs verified bit-for-bit against schoolbook negacyclic multiplication; "
            "op: `ring_lwe` exact Ring-LWE/Module-LWE KeyGen/Encrypt/Decrypt & decryption-noise margin "
            "||e_eff||_inf < q/4 audit; op: `noise_margin_audit`), "
            "`bft_consensus_safety_checker` (op: `quorum_safety` exact Byzantine quorum intersection, "
            "n>=3f+1, min honest overlap |Q1 cap Q2|-f, split-brain safety & liveness verification with "
            "constructive counterexample witnesses; op: `pbft_audit` PBFT/HotStuff vote-certificate, "
            "double-vote equivocation detection & exact commit finality auditor)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "mode": {
                    "type": "string",
                    "enum": [
                        "zk_schnorr_pedersen_merkle",
                        "pqc_lattice_ntt_lwe",
                        "bft_consensus_safety_checker",
                    ],
                    "description": "Cryptographic / PQC / BFT verification mode.",
                },
                "params": {
                    "type": "object",
                    "description": (
                        "Mode-specific parameters: "
                        "zk_schnorr_pedersen_merkle -> {op ('schnorr_nizk'|'pedersen_commitment'|"
                        "'shamir_secret_sharing'|'merkle_tree'|'full_suite'), ...}; "
                        "pqc_lattice_ntt_lwe -> {op ('ntt_multiply'|'ntt_forward'|'ntt_inverse'|"
                        "'ring_lwe'|'noise_margin_audit'), q, n, k, a, b, eta, message_bits, ...}; "
                        "bft_consensus_safety_checker -> {op ('quorum_safety'|'pbft_audit'), "
                        "n, f, q_size, protocol, replicas, votes, ...}."
                    ),
                },
            },
            "required": ["mode", "params"],
        },
    },
}


# ---------------------------------------------------------------------------
# Strict Validation, Deterministic DRBG & JSON Sanitization Helpers
# ---------------------------------------------------------------------------
def _to_json_safe(obj: Any) -> Any:
    """Recursively convert structures into strictly finite, JSON-serializable values."""
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, int):
        return int(obj)
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float encountered in output: {obj!r}")
        return float(obj)
    if isinstance(obj, str):
        return obj
    if isinstance(obj, (bytes, bytearray)):
        return obj.hex()
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(item) for item in obj]
    if isinstance(obj, (set, frozenset)):
        return [_to_json_safe(item) for item in sorted(obj, key=str)]
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v) for k, v in obj.items()}
    raise TypeError(f"Unsupported non-JSON-safe object type: {type(obj).__name__}")


def _as_strict_int(val: Any, name: str) -> int:
    if isinstance(val, bool) or val is None:
        raise ValueError(f"Parameter '{name}' must be an integer, got {type(val).__name__}")
    if isinstance(val, int):
        return val
    if isinstance(val, str):
        s = val.strip()
        if not s:
            raise ValueError(f"Parameter '{name}' cannot be an empty string")
        base = 16 if s.lower().startswith(("0x", "-0x", "+0x")) else 10
        return int(s, base)
    if isinstance(val, float) and math.isfinite(val) and val.is_integer():
        return int(val)
    raise ValueError(f"Parameter '{name}' must be an integer, got {val!r}")


def _as_nonneg_int(val: Any, name: str, max_val: int | None = None) -> int:
    v = _as_strict_int(val, name)
    if v < 0:
        raise ValueError(f"Parameter '{name}' must be >= 0, got {v}")
    if max_val is not None and v > max_val:
        raise ValueError(f"Parameter '{name}'={v} exceeds cap {max_val}")
    return v


def _as_pos_int(val: Any, name: str, max_val: int | None = None) -> int:
    v = _as_strict_int(val, name)
    if v <= 0:
        raise ValueError(f"Parameter '{name}' must be > 0, got {v}")
    if max_val is not None and v > max_val:
        raise ValueError(f"Parameter '{name}'={v} exceeds cap {max_val}")
    return v


def _as_bounded_bytes(val: Any, name: str, max_bytes: int = _MAX_MESSAGE_BYTES) -> bytes:
    if isinstance(val, bytes):
        data = val
    elif isinstance(val, bytearray):
        data = bytes(val)
    elif isinstance(val, str):
        data = val.encode("utf-8")
    else:
        raise ValueError(f"Parameter '{name}' must be str or bytes, got {type(val).__name__}")
    if len(data) > max_bytes:
        raise ValueError(f"Parameter '{name}' byte length {len(data)} exceeds cap {max_bytes}")
    return data


def _int_to_min_bytes(n: int) -> bytes:
    if n < 0:
        raise ValueError("Cannot serialize negative integer to unsigned bytes")
    if n == 0:
        return b"\x00"
    return n.to_bytes((n.bit_length() + 7) // 8, "big")


def _len_prefixed(data: bytes) -> bytes:
    return len(data).to_bytes(4, "big") + data


def _sha256_xof_bytes(domain: bytes, seed_material: bytes, length: int) -> bytes:
    """Deterministic SHA-256 counter-mode XOF stream."""
    if length < 0 or length > 1_048_576:
        raise ValueError(f"Requested XOF length {length} out of bounds")
    out = bytearray()
    counter = 0
    while len(out) < length:
        h = hashlib.sha256()
        h.update(_len_prefixed(domain))
        h.update(_len_prefixed(seed_material))
        h.update(counter.to_bytes(4, "big"))
        out.extend(h.digest())
        counter += 1
    return bytes(out[:length])


def _det_int_in_range(domain: bytes, seed_material: bytes, low: int, high_inclusive: int) -> int:
    """Deterministic unbiased integer in [low, high_inclusive] via rejection sampling on SHA-256."""
    if low > high_inclusive:
        raise ValueError(f"Empty integer range [{low}, {high_inclusive}]")
    span = high_inclusive - low + 1
    if span == 1:
        return low
    nbytes = max(1, (span.bit_length() + 7) // 8)
    limit = (1 << (8 * nbytes)) - ((1 << (8 * nbytes)) % span)
    for attempt in range(_MAX_HASH_TRIES):
        raw = _sha256_xof_bytes(
            domain,
            seed_material + attempt.to_bytes(4, "big"),
            nbytes,
        )
        candidate = int.from_bytes(raw, "big")
        if candidate < limit:
            return low + (candidate % span)
    # Fallback modulo with 128 extra bits (< 2^-128 bias)
    raw = _sha256_xof_bytes(domain, seed_material + b"fallback", nbytes + 16)
    return low + (int.from_bytes(raw, "big") % span)


# ---------------------------------------------------------------------------
# Exact Number Theory Primitives (Pure Stdlib, 100% Deterministic)
# ---------------------------------------------------------------------------
_SMALL_PRIMES: tuple[int, ...] = (
    2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71,
    73, 79, 83, 89, 97, 101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151,
    157, 163, 167, 173, 179, 181, 191, 193, 197, 199, 211, 223, 227, 229, 233,
    239, 241, 251, 257, 263, 269, 271, 277, 281, 283, 293, 307, 311, 313, 317,
    331, 337, 347, 349, 353, 359, 367, 373, 379, 383, 389, 397, 401, 409, 419,
    421, 431, 433, 439, 443, 449, 457, 461, 463, 467, 479, 487, 491, 499, 503,
)

# Deterministic Miller-Rabin bases (proven exact for all n < 3.317e24 with first 13 bases;
# 40 bases for large primes up to 2048 bits)
_MR_BASES: tuple[int, ...] = _SMALL_PRIMES[:40]


def _is_prime_deterministic(n: int) -> bool:
    """Deterministic primality test (exact < 3.317e24; 40-base Miller-Rabin for larger n)."""
    if n < 2:
        return False
    if n.bit_length() > _MAX_PRIME_BITS:
        raise ValueError(f"Integer bit length {n.bit_length()} exceeds cap {_MAX_PRIME_BITS}")
    for p in _SMALL_PRIMES:
        if n == p:
            return True
        if n % p == 0:
            return False
    if n < _SMALL_PRIMES[-1] * _SMALL_PRIMES[-1]:
        return True
    d = n - 1
    s = 0
    while (d & 1) == 0:
        d >>= 1
        s += 1
    for a in _MR_BASES:
        if a >= n:
            break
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


def _factorize_int(n: int) -> list[int]:
    """Deterministic prime factorization (trial division + Brent-Pollard rho) for n <= 2^61."""
    if n <= 1:
        return []
    factors: list[int] = []
    rem = n
    for p in _SMALL_PRIMES:
        while rem % p == 0:
            factors.append(p)
            rem //= p
    d = _SMALL_PRIMES[-1] + 2
    while d * d <= rem and d <= 10_000:
        while rem % d == 0:
            factors.append(d)
            rem //= d
        d += 2

    def _pollard_rho(m: int) -> int:
        if m % 2 == 0:
            return 2
        for c in range(1, 256):
            x = 2
            y = 2
            g = 1
            steps = 0
            while g == 1 and steps < 50_000:
                x = (x * x + c) % m
                y = (y * y + c) % m
                y = (y * y + c) % m
                g = math.gcd(abs(x - y), m)
                steps += 1
            if 1 < g < m:
                return g
        raise ValueError(f"Failed to factor integer {m} within step cap")

    stack = [rem] if rem > 1 else []
    while stack:
        cur = stack.pop()
        if _is_prime_deterministic(cur):
            factors.append(cur)
        else:
            divisor = _pollard_rho(cur)
            stack.append(divisor)
            stack.append(cur // divisor)
    factors.sort()
    return factors


def _resolve_schnorr_group(params: dict[str, Any]) -> dict[str, Any]:
    """Resolve and strictly validate a prime-order Schnorr subgroup (p, q, g)."""
    if any(k in params for k in ("p", "q", "g")):
        if not all(k in params for k in ("p", "q", "g")):
            raise ValueError("Custom Schnorr group requires all three of 'p', 'q', and 'g'")
        p = _as_pos_int(params["p"], "p")
        q = _as_pos_int(params["q"], "q")
        g = _as_pos_int(params["g"], "g")
        group_name = str(params.get("group", "custom"))
    else:
        group_name = str(params.get("group", "safe_256")).strip().lower()
        if group_name not in _NAMED_SAFE_GROUPS:
            raise ValueError(
                f"Unknown named group '{group_name}'; expected one of: "
                f"{', '.join(sorted(_NAMED_SAFE_GROUPS))}"
            )
        spec = _NAMED_SAFE_GROUPS[group_name]
        p = int(spec["p"])
        q = int(spec["q"])
        g = int(spec["g"])

    if p.bit_length() > _MAX_PRIME_BITS or q.bit_length() > _MAX_PRIME_BITS:
        raise ValueError(f"Group prime bit length exceeds cap {_MAX_PRIME_BITS}")
    if p <= 2 or not _is_prime_deterministic(p):
        raise ValueError(f"Modulus p={p} is not prime")
    if q <= 2 or not _is_prime_deterministic(q):
        raise ValueError(f"Subgroup order q={q} is not prime")
    if (p - 1) % q != 0:
        raise ValueError("Subgroup order q does not divide p - 1")
    if not (1 < g < p):
        raise ValueError(f"Generator g must satisfy 1 < g < p, got {g}")
    if pow(g, q, p) != 1:
        raise ValueError("Generator g does not have exact prime order q mod p (g^q != 1 mod p)")

    return {
        "group_name": group_name,
        "p": p,
        "q": q,
        "g": g,
        "cofactor": (p - 1) // q,
        "p_bits": p.bit_length(),
        "q_bits": q.bit_length(),
    }


def _derive_nums_pedersen_h(p: int, q: int, g: int, domain_tag: bytes = b"PEDERSEN-H-NUMS-V1") -> dict[str, Any]:
    """Derive a Nothing-Up-My-Sleeve order-q generator h != g with verifiably unknown log_g(h)."""
    cofactor = (p - 1) // q
    seed_material = (
        _len_prefixed(_int_to_min_bytes(p))
        + _len_prefixed(_int_to_min_bytes(q))
        + _len_prefixed(_int_to_min_bytes(g))
    )
    nbytes = (p.bit_length() + 7) // 8 + 16
    for counter in range(_MAX_HASH_TRIES):
        digest = _sha256_xof_bytes(domain_tag, seed_material + counter.to_bytes(4, "big"), nbytes)
        u = int.from_bytes(digest, "big") % p
        if u <= 1:
            continue
        h = pow(u, cofactor, p)
        if 1 < h < p and h != g and pow(h, q, p) == 1:
            return {
                "h": h,
                "nums_domain_tag": domain_tag.decode("utf-8", errors="replace"),
                "nums_counter": counter,
                "nums_derived": True,
            }
    raise ValueError("Unable to derive an independent NUMS generator h for the given group")


# ===========================================================================
# MODE 1: `zk_schnorr_pedersen_merkle`
# ===========================================================================
def _schnorr_fiat_shamir_challenge(
    p: int, q: int, g: int, y: int, r_commit: int, message: bytes
) -> tuple[int, str]:
    """Compute exact domain-separated Fiat-Shamir SHA-256 challenge c = H(...) mod q."""
    h = hashlib.sha256()
    h.update(_len_prefixed(b"SCHNORR-NIZK-FS-V1"))
    h.update(_len_prefixed(_int_to_min_bytes(p)))
    h.update(_len_prefixed(_int_to_min_bytes(q)))
    h.update(_len_prefixed(_int_to_min_bytes(g)))
    h.update(_len_prefixed(_int_to_min_bytes(y)))
    h.update(_len_prefixed(_int_to_min_bytes(r_commit)))
    h.update(_len_prefixed(message))
    digest = h.digest()
    c = int.from_bytes(digest, "big") % q
    return c, digest.hex()


def _schnorr_prove(
    p: int,
    q: int,
    g: int,
    secret_x: int,
    message: bytes,
    nonce_k: int | None = None,
    seed: bytes = b"default-schnorr-seed",
) -> dict[str, Any]:
    if not (1 <= secret_x < q):
        raise ValueError(f"Secret key x must satisfy 1 <= x < q, got {secret_x}")
    y = pow(g, secret_x, p)
    if nonce_k is None:
        # RFC-6979-style deterministic nonce derivation bound to (p, q, g, x, message, seed)
        nonce_seed = (
            _len_prefixed(_int_to_min_bytes(p))
            + _len_prefixed(_int_to_min_bytes(q))
            + _len_prefixed(_int_to_min_bytes(g))
            + _len_prefixed(_int_to_min_bytes(secret_x))
            + _len_prefixed(message)
            + _len_prefixed(seed)
        )
        k = _det_int_in_range(b"SCHNORR-NONCE-K-V1", nonce_seed, 1, q - 1)
    else:
        if not (1 <= nonce_k < q):
            raise ValueError(f"Nonce k must satisfy 1 <= k < q, got {nonce_k}")
        k = nonce_k
    r_commit = pow(g, k, p)
    c, challenge_hash_hex = _schnorr_fiat_shamir_challenge(p, q, g, y, r_commit, message)
    s = (k + c * secret_x) % q
    return {
        "y": y,
        "R": r_commit,
        "c": c,
        "s": s,
        "challenge_hash_hex": challenge_hash_hex,
        "message_utf8": message.decode("utf-8", errors="replace"),
        "message_hex": message.hex(),
    }


def _schnorr_verify(
    p: int,
    q: int,
    g: int,
    y: int,
    r_commit: int,
    c: int,
    s: int,
    message: bytes,
) -> dict[str, Any]:
    """Independent Schnorr NIZK verifier enforcing subgroup membership, FS binding & equation."""
    reasons: list[str] = []

    y_in_subgroup = (1 < y < p) and (pow(y, q, p) == 1)
    if not y_in_subgroup:
        reasons.append("public_key_y_not_in_prime_order_subgroup")

    r_in_subgroup = (1 <= r_commit < p) and (pow(r_commit, q, p) == 1)
    if not r_in_subgroup:
        reasons.append("commitment_R_not_in_prime_order_subgroup")

    c_in_range = 0 <= c < q
    if not c_in_range:
        reasons.append("challenge_c_out_of_range_0_to_q_minus_1")

    s_in_range = 0 <= s < q
    if not s_in_range:
        reasons.append("response_s_out_of_range_0_to_q_minus_1")

    if y_in_subgroup and r_in_subgroup:
        c_expected, expected_hash_hex = _schnorr_fiat_shamir_challenge(p, q, g, y, r_commit, message)
        challenge_matches = c_in_range and (c == c_expected)
    else:
        c_expected = None
        expected_hash_hex = None
        challenge_matches = False
    if not challenge_matches and "challenge_c_out_of_range_0_to_q_minus_1" not in reasons:
        reasons.append("fiat_shamir_challenge_mismatch")

    if y_in_subgroup and r_in_subgroup and c_in_range and s_in_range:
        lhs = pow(g, s, p)
        rhs = (r_commit * pow(y, c, p)) % p
        equation_holds = lhs == rhs
    else:
        lhs = None
        rhs = None
        equation_holds = False
    if not equation_holds:
        reasons.append("schnorr_verification_equation_g_pow_s_ne_R_times_y_pow_c")

    verified = (
        y_in_subgroup
        and r_in_subgroup
        and c_in_range
        and s_in_range
        and challenge_matches
        and equation_holds
    )
    return {
        "verified": verified,
        "subgroup_valid": y_in_subgroup and r_in_subgroup,
        "y_in_subgroup": y_in_subgroup,
        "R_in_subgroup": r_in_subgroup,
        "range_valid": c_in_range and s_in_range,
        "challenge_matches": challenge_matches,
        "expected_c": c_expected,
        "expected_challenge_hash_hex": expected_hash_hex,
        "equation_holds": equation_holds,
        "lhs_g_pow_s": lhs,
        "rhs_R_y_pow_c": rhs,
        "rejection_reasons": reasons,
    }


def _solve_schnorr_nizk(params: dict[str, Any]) -> dict[str, Any]:
    grp = _resolve_schnorr_group(params)
    p, q, g = grp["p"], grp["q"], grp["g"]
    action = str(params.get("action", "prove_and_verify")).strip().lower()
    message = _as_bounded_bytes(params.get("message", "schnorr-zk-statement"), "message")
    seed = _as_bounded_bytes(params.get("seed", "crypto-zk-oracle-seed"), "seed", max_bytes=1024)

    if action == "verify":
        proof = params.get("proof") if isinstance(params.get("proof"), dict) else params
        y = _as_strict_int(params.get("y", proof.get("y")), "y")
        r_commit = _as_strict_int(proof.get("R"), "R")
        c = _as_strict_int(proof.get("c"), "c")
        s = _as_strict_int(proof.get("s"), "s")
        ver = _schnorr_verify(p, q, g, y, r_commit, c, s, message)
        return {
            "ok": True,
            "mode": "zk_schnorr_pedersen_merkle",
            "op": "schnorr_nizk",
            "action": "verify",
            "group": grp,
            "verification": ver,
            "verified": ver["verified"],
        }

    if action not in ("prove", "prove_and_verify", "tamper_audit"):
        raise ValueError(
            f"Unknown schnorr_nizk action '{action}'; expected prove, verify, prove_and_verify, or tamper_audit"
        )

    if "secret_x" in params:
        secret_x = _as_strict_int(params["secret_x"], "secret_x")
    else:
        secret_x = _det_int_in_range(
            b"SCHNORR-SECRET-X-V1",
            _len_prefixed(_int_to_min_bytes(q)) + _len_prefixed(seed),
            1,
            q - 1,
        )
    nonce_k = _as_strict_int(params["nonce_k"], "nonce_k") if "nonce_k" in params else None
    proof = _schnorr_prove(p, q, g, secret_x, message, nonce_k=nonce_k, seed=seed)

    result: dict[str, Any] = {
        "ok": True,
        "mode": "zk_schnorr_pedersen_merkle",
        "op": "schnorr_nizk",
        "action": action,
        "group": grp,
        "proof": proof,
    }
    if action in ("prove_and_verify", "tamper_audit"):
        ver = _schnorr_verify(p, q, g, proof["y"], proof["R"], proof["c"], proof["s"], message)
        result["verification"] = ver
        result["verified"] = ver["verified"]

    run_tamper = bool(params.get("run_tamper_tests", action == "tamper_audit"))
    if run_tamper:
        wrong_x = (secret_x % (q - 1)) + 1
        if wrong_x == secret_x:
            wrong_x = 1 if secret_x != 1 else 2
        wrong_y = pow(g, wrong_x, p)
        tamper_cases = {
            "tampered_challenge": _schnorr_verify(
                p, q, g, proof["y"], proof["R"], (proof["c"] + 1) % q, proof["s"], message
            ),
            "tampered_response": _schnorr_verify(
                p, q, g, proof["y"], proof["R"], proof["c"], (proof["s"] + 1) % q, message
            ),
            "tampered_commitment": _schnorr_verify(
                p, q, g, proof["y"], (proof["R"] * g) % p, proof["c"], proof["s"], message
            ),
            "tampered_message": _schnorr_verify(
                p, q, g, proof["y"], proof["R"], proof["c"], proof["s"], message + b"-forged"
            ),
            "wrong_public_key": _schnorr_verify(
                p, q, g, wrong_y, proof["R"], proof["c"], proof["s"], message
            ),
        }
        result["tamper_audit"] = {
            "all_tampered_rejected": all(not v["verified"] for v in tamper_cases.values()),
            "cases": tamper_cases,
        }
    return result


def _pedersen_commit(p: int, q: int, g: int, h: int, value: int, blinding: int) -> int:
    return (pow(g, value % q, p) * pow(h, blinding % q, p)) % p


def _solve_pedersen_commitment(params: dict[str, Any]) -> dict[str, Any]:
    grp = _resolve_schnorr_group(params)
    p, q, g = grp["p"], grp["q"], grp["g"]

    if "h" in params:
        h_val = _as_pos_int(params["h"], "h")
        if not (1 < h_val < p) or h_val == g or pow(h_val, q, p) != 1:
            raise ValueError("Custom generator h must satisfy 1 < h < p, h != g, and h^q == 1 mod p")
        h_info = {"h": h_val, "nums_derived": False}
    else:
        tag = _as_bounded_bytes(params.get("h_domain_tag", "PEDERSEN-H-NUMS-V1"), "h_domain_tag", 256)
        h_info = _derive_nums_pedersen_h(p, q, g, domain_tag=tag)
    h = int(h_info["h"])

    action = str(params.get("action", "auto")).strip().lower()
    if action == "auto":
        if "commitment" in params and "value" in params and "blinding" in params:
            action = "verify_opening"
        elif "terms" in params or ("v1" in params and "v2" in params):
            action = "verify_homomorphic_sum"
        elif "value" in params:
            action = "commit"
        else:
            action = "verify_homomorphic_sum"

    seed = _as_bounded_bytes(params.get("seed", "pedersen-seed"), "seed", max_bytes=1024)

    if action == "commit":
        v = _as_strict_int(params["value"], "value")
        r = (
            _as_strict_int(params["blinding"], "blinding")
            if "blinding" in params
            else _det_int_in_range(b"PEDERSEN-R-V1", _int_to_min_bytes(abs(v)) + seed, 1, q - 1)
        )
        c_val = _pedersen_commit(p, q, g, h, v, r)
        return {
            "ok": True,
            "mode": "zk_schnorr_pedersen_merkle",
            "op": "pedersen_commitment",
            "action": "commit",
            "group": {**grp, **h_info},
            "value": v,
            "blinding": r,
            "commitment": c_val,
            "in_subgroup": pow(c_val, q, p) == 1,
        }

    if action == "verify_opening":
        claimed_c = _as_pos_int(params["commitment"], "commitment")
        v = _as_strict_int(params["value"], "value")
        r = _as_strict_int(params["blinding"], "blinding")
        in_subgroup = (1 <= claimed_c < p) and (pow(claimed_c, q, p) == 1)
        expected_c = _pedersen_commit(p, q, g, h, v, r)
        valid = in_subgroup and (claimed_c == expected_c)
        return {
            "ok": True,
            "mode": "zk_schnorr_pedersen_merkle",
            "op": "pedersen_commitment",
            "action": "verify_opening",
            "group": {**grp, **h_info},
            "claimed_commitment": claimed_c,
            "expected_commitment": expected_c,
            "in_subgroup": in_subgroup,
            "opening_valid": valid,
            "verified": valid,
        }

    if action != "verify_homomorphic_sum":
        raise ValueError(
            f"Unknown pedersen_commitment action '{action}'; "
            "expected commit, verify_opening, or verify_homomorphic_sum"
        )

    # Parse list of (v_i, r_i) terms
    terms_out: list[dict[str, int]] = []
    if "terms" in params:
        raw_terms = params["terms"]
        if not isinstance(raw_terms, list) or len(raw_terms) < 2:
            raise ValueError("'terms' must be a list of at least 2 {value, blinding} entries")
        if len(raw_terms) > _MAX_PEDERSEN_TERMS:
            raise ValueError(f"'terms' length {len(raw_terms)} exceeds cap {_MAX_PEDERSEN_TERMS}")
        for idx, item in enumerate(raw_terms):
            if not isinstance(item, dict) or "value" not in item:
                raise ValueError(f"terms[{idx}] must be a dict with 'value'")
            vi = _as_strict_int(item["value"], f"terms[{idx}].value")
            ri = (
                _as_strict_int(item["blinding"], f"terms[{idx}].blinding")
                if "blinding" in item
                else _det_int_in_range(b"PEDERSEN-R-TERM", seed + idx.to_bytes(4, "big"), 1, q - 1)
            )
            ci = _pedersen_commit(p, q, g, h, vi, ri)
            terms_out.append({"index": idx, "value": vi, "blinding": ri, "commitment": ci})
    else:
        v1 = _as_strict_int(params.get("v1", 42), "v1")
        v2 = _as_strict_int(params.get("v2", 1337), "v2")
        r1 = (
            _as_strict_int(params["r1"], "r1")
            if "r1" in params
            else _det_int_in_range(b"PEDERSEN-R1", seed, 1, q - 1)
        )
        r2 = (
            _as_strict_int(params["r2"], "r2")
            if "r2" in params
            else _det_int_in_range(b"PEDERSEN-R2", seed, 1, q - 1)
        )
        terms_out = [
            {"index": 0, "value": v1, "blinding": r1, "commitment": _pedersen_commit(p, q, g, h, v1, r1)},
            {"index": 1, "value": v2, "blinding": r2, "commitment": _pedersen_commit(p, q, g, h, v2, r2)},
        ]

    # Exact additive homomorphism: prod_i C(v_i, r_i) mod p == C(sum v_i, sum r_i) mod p
    c_product = 1
    v_sum = 0
    r_sum = 0
    for term in terms_out:
        c_product = (c_product * term["commitment"]) % p
        v_sum = (v_sum + term["value"]) % q
        r_sum = (r_sum + term["blinding"]) % q
    c_direct_sum = _pedersen_commit(p, q, g, h, v_sum, r_sum)
    additive_homomorphism_verified = c_product == c_direct_sum

    # Difference check on first two terms: C_0 * C_1^{-1} mod p == C(v0 - v1, r0 - r1)
    c0, c1 = terms_out[0]["commitment"], terms_out[1]["commitment"]
    c_diff_via_inv = (c0 * pow(c1, -1, p)) % p
    v_diff = (terms_out[0]["value"] - terms_out[1]["value"]) % q
    r_diff = (terms_out[0]["blinding"] - terms_out[1]["blinding"]) % q
    c_diff_direct = _pedersen_commit(p, q, g, h, v_diff, r_diff)
    difference_homomorphism_verified = c_diff_via_inv == c_diff_direct

    # Binding tamper check: opening C_sum with (v_sum + 1, r_sum) must fail
    tampered_v_opening_matches = _pedersen_commit(p, q, g, h, (v_sum + 1) % q, r_sum) == c_product
    tampered_r_opening_matches = _pedersen_commit(p, q, g, h, v_sum, (r_sum + 1) % q) == c_product

    res: dict[str, Any] = {
        "ok": True,
        "mode": "zk_schnorr_pedersen_merkle",
        "op": "pedersen_commitment",
        "action": "verify_homomorphic_sum",
        "group": {**grp, **h_info},
        "terms": terms_out,
        "sum_value_mod_q": v_sum,
        "sum_blinding_mod_q": r_sum,
        "commitment_product_mod_p": c_product,
        "commitment_of_sum_mod_p": c_direct_sum,
        "additive_homomorphism_verified": additive_homomorphism_verified,
        "difference_homomorphism_verified": difference_homomorphism_verified,
        "binding_rejects_tampered_value": not tampered_v_opening_matches,
        "binding_rejects_tampered_blinding": not tampered_r_opening_matches,
        "verified": (
            additive_homomorphism_verified
            and difference_homomorphism_verified
            and (not tampered_v_opening_matches)
            and (not tampered_r_opening_matches)
        ),
    }

    if "scalar" in params:
        a = _as_strict_int(params["scalar"], "scalar")
        c_pow_a = pow(c0, a % q, p)
        c_scaled = _pedersen_commit(p, q, g, h, (a * terms_out[0]["value"]) % q, (a * terms_out[0]["blinding"]) % q)
        res["scalar_multiplication"] = {
            "scalar": a,
            "c0_pow_scalar_mod_p": c_pow_a,
            "c_of_scaled_mod_p": c_scaled,
            "scalar_homomorphism_verified": c_pow_a == c_scaled,
        }
        res["verified"] = res["verified"] and (c_pow_a == c_scaled)

    return res


def _poly_eval_mod(coeffs: list[int], x: int, p: int) -> int:
    """Exact Horner evaluation of sum_{d} coeffs[d] * x^d mod p."""
    acc = 0
    for c in reversed(coeffs):
        acc = (acc * x + c) % p
    return acc


def _lagrange_eval_mod(points: list[tuple[int, int]], x_target: int, p: int) -> int:
    """Exact Lagrange interpolation over F_p evaluated at x_target."""
    if not points:
        raise ValueError("Cannot interpolate from empty point list")
    seen_x: set[int] = set()
    for xj, _ in points:
        xm = xj % p
        if xm in seen_x:
            raise ValueError(f"Duplicate x-coordinate {xj} mod p in Lagrange interpolation")
        seen_x.add(xm)

    total = 0
    k = len(points)
    for j in range(k):
        xj, yj = points[j]
        num = 1
        den = 1
        for m in range(k):
            if m == j:
                continue
            xm = points[m][0]
            num = (num * (x_target - xm)) % p
            den = (den * (xj - xm)) % p
        lagrange_coeff = (num * pow(den, -1, p)) % p
        total = (total + (yj % p) * lagrange_coeff) % p
    return total


def _lagrange_poly_coeffs_mod(points: list[tuple[int, int]], p: int) -> list[int]:
    """Recover exact unique polynomial of degree < len(points) through points over F_p."""
    k = len(points)
    result = [0] * k
    for j in range(k):
        xj, yj = points[j]
        # Basis numerator prod_{m != j} (X - x_m)
        basis = [1]
        den = 1
        for m in range(k):
            if m == j:
                continue
            xm = points[m][0]
            den = (den * (xj - xm)) % p
            next_basis = [0] * (len(basis) + 1)
            for deg, coeff in enumerate(basis):
                next_basis[deg] = (next_basis[deg] - coeff * xm) % p
                next_basis[deg + 1] = (next_basis[deg + 1] + coeff) % p
            basis = next_basis
        scale = ((yj % p) * pow(den, -1, p)) % p
        for deg in range(k):
            result[deg] = (result[deg] + basis[deg] * scale) % p
    return result


def _solve_shamir_secret_sharing(params: dict[str, Any]) -> dict[str, Any]:
    action = str(params.get("action", "split_and_verify")).strip().lower()
    if action not in ("split", "reconstruct", "split_and_verify"):
        raise ValueError(
            f"Unknown shamir_secret_sharing action '{action}'; "
            "expected split, reconstruct, or split_and_verify"
        )

    if action == "reconstruct":
        raw_shares = params.get("shares")
        if not isinstance(raw_shares, list) or len(raw_shares) < 1:
            raise ValueError("reconstruct requires non-empty 'shares' list of [x, y] or {x, y}")
        if len(raw_shares) > _MAX_SHAMIR_SHARES:
            raise ValueError(f"Number of shares {len(raw_shares)} exceeds cap {_MAX_SHAMIR_SHARES}")
        if "prime_p" not in params:
            raise ValueError("reconstruct requires explicit 'prime_p'")
        p = _as_pos_int(params["prime_p"], "prime_p")
        if p <= 2 or not _is_prime_deterministic(p):
            raise ValueError(f"Field modulus prime_p={p} is not prime")

        points: list[tuple[int, int]] = []
        for idx, sh in enumerate(raw_shares):
            if isinstance(sh, dict):
                xj = _as_pos_int(sh["x"], f"shares[{idx}].x")
                yj = _as_nonneg_int(sh["y"], f"shares[{idx}].y")
            elif isinstance(sh, (list, tuple)) and len(sh) == 2:
                xj = _as_pos_int(sh[0], f"shares[{idx}][0]")
                yj = _as_nonneg_int(sh[1], f"shares[{idx}][1]")
            else:
                raise ValueError(f"shares[{idx}] must be [x, y] or {{x, y}}")
            if xj % p == 0:
                raise ValueError(f"Share x-coordinate {xj} must be nonzero mod p")
            points.append((xj % p, yj % p))

        threshold = _as_pos_int(params.get("threshold", len(points)), "threshold", _MAX_SHAMIR_SHARES)
        if len(points) < threshold:
            # Constructively prove underdetermined secrecy for < t shares
            cand1 = 0
            cand2 = 1 % p
            pts_c1 = [(0, cand1)] + points
            pts_c2 = [(0, cand2)] + points
            poly_c1 = _lagrange_poly_coeffs_mod(pts_c1, p)
            poly_c2 = _lagrange_poly_coeffs_mod(pts_c2, p)
            return {
                "ok": True,
                "mode": "zk_schnorr_pedersen_merkle",
                "op": "shamir_secret_sharing",
                "action": "reconstruct",
                "prime_p": p,
                "threshold": threshold,
                "provided_share_count": len(points),
                "reconstructed": False,
                "underdetermined_verified": True,
                "reason": (
                    f"Insufficient shares: got {len(points)} < threshold {threshold}; "
                    "secret is information-theoretically undetermined over F_p"
                ),
                "consistent_counterexample_polynomials": [
                    {
                        "candidate_secret": cand1,
                        "poly_coeffs": poly_c1,
                        "matches_all_given_shares": all(_poly_eval_mod(poly_c1, x, p) == y for x, y in points),
                    },
                    {
                        "candidate_secret": cand2,
                        "poly_coeffs": poly_c2,
                        "matches_all_given_shares": all(_poly_eval_mod(poly_c2, x, p) == y for x, y in points),
                    },
                ],
            }

        core_points = points[:threshold]
        secret = _lagrange_eval_mod(core_points, 0, p)
        poly_coeffs = _lagrange_poly_coeffs_mod(core_points, p)
        extra_consistent = True
        inconsistent_indices: list[int] = []
        for idx in range(threshold, len(points)):
            xj, yj = points[idx]
            if _poly_eval_mod(poly_coeffs, xj, p) != yj:
                extra_consistent = False
                inconsistent_indices.append(idx)

        return {
            "ok": True,
            "mode": "zk_schnorr_pedersen_merkle",
            "op": "shamir_secret_sharing",
            "action": "reconstruct",
            "prime_p": p,
            "threshold": threshold,
            "provided_share_count": len(points),
            "reconstructed": True,
            "recovered_secret": secret,
            "recovered_poly_coeffs": poly_coeffs,
            "overdetermined_shares_consistent": extra_consistent,
            "inconsistent_share_indices": inconsistent_indices,
        }

    # split / split_and_verify
    secret = _as_nonneg_int(params.get("secret", 1234567890123456789), "secret")
    threshold = _as_pos_int(params.get("threshold", 3), "threshold", _MAX_SHAMIR_SHARES)
    total_shares = _as_pos_int(params.get("total_shares", params.get("n", 5)), "total_shares", _MAX_SHAMIR_SHARES)
    if threshold < 2:
        raise ValueError(f"Shamir threshold t must be >= 2, got {threshold}")
    if threshold > total_shares:
        raise ValueError(f"Threshold t={threshold} cannot exceed total_shares n={total_shares}")

    if "prime_p" in params:
        p = _as_pos_int(params["prime_p"], "prime_p")
        if p <= max(total_shares, secret):
            raise ValueError(f"prime_p={p} must be strictly greater than max(secret, n)={max(secret, total_shares)}")
        if not _is_prime_deterministic(p):
            raise ValueError(f"prime_p={p} is not prime")
    else:
        if secret < _DEFAULT_SHAMIR_PRIME_127 and total_shares < _DEFAULT_SHAMIR_PRIME_127:
            p = _DEFAULT_SHAMIR_PRIME_127
        elif secret < _DEFAULT_SHAMIR_PRIME_255 and total_shares < _DEFAULT_SHAMIR_PRIME_255:
            p = _DEFAULT_SHAMIR_PRIME_255
        else:
            raise ValueError("Secret exceeds default 255-bit prime; supply explicit 'prime_p'")

    seed = _as_bounded_bytes(params.get("seed", "shamir-seed"), "seed", max_bytes=1024)
    if "coefficients" in params:
        raw_coeffs = params["coefficients"]
        if not isinstance(raw_coeffs, list) or len(raw_coeffs) != threshold - 1:
            raise ValueError(f"'coefficients' must have exact length t - 1 = {threshold - 1}")
        high_coeffs = [_as_nonneg_int(c, f"coefficients[{i}]") % p for i, c in enumerate(raw_coeffs)]
        if high_coeffs[-1] == 0:
            raise ValueError("Leading polynomial coefficient a_{t-1} must be nonzero mod p")
    else:
        high_coeffs = []
        for deg in range(1, threshold):
            c_d = _det_int_in_range(
                b"SHAMIR-COEFF-V1",
                _len_prefixed(_int_to_min_bytes(p))
                + _len_prefixed(_int_to_min_bytes(secret))
                + deg.to_bytes(4, "big")
                + _len_prefixed(seed),
                1,
                p - 1,
            )
            high_coeffs.append(c_d)

    poly_coeffs = [secret % p] + high_coeffs
    shares = [{"x": i, "y": _poly_eval_mod(poly_coeffs, i, p)} for i in range(1, total_shares + 1)]
    points = [(s["x"], s["y"]) for s in shares]

    result: dict[str, Any] = {
        "ok": True,
        "mode": "zk_schnorr_pedersen_merkle",
        "op": "shamir_secret_sharing",
        "action": action,
        "prime_p": p,
        "threshold": threshold,
        "total_shares": total_shares,
        "secret": secret % p,
        "poly_degree": threshold - 1,
        "poly_coeffs": poly_coeffs,
        "shares": shares,
    }

    if action == "split_and_verify":
        total_t_subsets = math.comb(total_shares, threshold)
        if total_t_subsets <= _MAX_SHAMIR_ENUM_SUBSETS:
            subsets_to_check = list(itertools.combinations(range(total_shares), threshold))
            exhaustive = True
        else:
            # Deterministic diverse subset sample when C(n, t) is large
            exhaustive = False
            subsets_to_check = [
                tuple(range(threshold)),
                tuple(range(total_shares - threshold, total_shares)),
            ]
            for start in range(1, min(total_shares - threshold, 20)):
                subsets_to_check.append(tuple(range(start, start + threshold)))

        checked_count = 0
        all_recovered_exact = True
        failed_subsets: list[list[int]] = []
        for idxs in subsets_to_check:
            sub_pts = [points[i] for i in idxs]
            rec = _lagrange_eval_mod(sub_pts, 0, p)
            checked_count += 1
            if rec != (secret % p):
                all_recovered_exact = False
                failed_subsets.append(list(idxs))

        # Constructive (t - 1)-share information-theoretic secrecy proof:
        # Given the first (t - 1) shares, any candidate secret S* yields a unique degree-(t-1)
        # polynomial matching all (t - 1) shares!
        under_pts = points[: threshold - 1]
        cand_alt_1 = (secret + 1) % p
        cand_alt_2 = (secret + 2) % p
        poly_alt_1 = _lagrange_poly_coeffs_mod([(0, cand_alt_1)] + under_pts, p)
        poly_alt_2 = _lagrange_poly_coeffs_mod([(0, cand_alt_2)] + under_pts, p)
        alt1_valid = (
            len(poly_alt_1) == threshold
            and poly_alt_1[0] == cand_alt_1
            and all(_poly_eval_mod(poly_alt_1, x, p) == y for x, y in under_pts)
        )
        alt2_valid = (
            len(poly_alt_2) == threshold
            and poly_alt_2[0] == cand_alt_2
            and all(_poly_eval_mod(poly_alt_2, x, p) == y for x, y in under_pts)
        )
        underdetermined_verified = alt1_valid and alt2_valid and (cand_alt_1 != secret % p) and (cand_alt_2 != secret % p)

        result["verification"] = {
            "total_t_subsets": total_t_subsets,
            "subsets_checked": checked_count,
            "exhaustive_subset_check": exhaustive,
            "all_checked_t_subsets_recover_exact_secret": all_recovered_exact,
            "failed_subsets": failed_subsets,
            "t_minus_1_underdetermined_verified": underdetermined_verified,
            "t_minus_1_counterexamples": [
                {
                    "candidate_secret": cand_alt_1,
                    "matches_all_t_minus_1_shares": alt1_valid,
                    "poly_degree": threshold - 1,
                },
                {
                    "candidate_secret": cand_alt_2,
                    "matches_all_t_minus_1_shares": alt2_valid,
                    "poly_degree": threshold - 1,
                },
            ],
        }
        result["verified"] = all_recovered_exact and underdetermined_verified

    return result


def _merkle_hash_leaf(data: bytes) -> bytes:
    return hashlib.sha256(b"\x00" + data).digest()


def _merkle_hash_node(left: bytes, right: bytes) -> bytes:
    return hashlib.sha256(b"\x01" + left + right).digest()


def _build_merkle_tree(leaves: list[bytes], odd_node_policy: str = "duplicate") -> tuple[list[list[bytes]], bytes]:
    if not leaves:
        raise ValueError("Merkle tree requires at least 1 leaf")
    if len(leaves) > _MAX_MERKLE_LEAVES:
        raise ValueError(f"Merkle leaf count {len(leaves)} exceeds cap {_MAX_MERKLE_LEAVES}")
    if odd_node_policy not in ("duplicate", "promote"):
        raise ValueError(f"Unknown odd_node_policy '{odd_node_policy}'; expected 'duplicate' or 'promote'")

    levels: list[list[bytes]] = [[_merkle_hash_leaf(leaf) for leaf in leaves]]
    cur = levels[0]
    while len(cur) > 1:
        nxt: list[bytes] = []
        n = len(cur)
        i = 0
        while i < n:
            if i + 1 < n:
                nxt.append(_merkle_hash_node(cur[i], cur[i + 1]))
            elif odd_node_policy == "duplicate":
                nxt.append(_merkle_hash_node(cur[i], cur[i]))
            else:
                nxt.append(cur[i])
            i += 2
        levels.append(nxt)
        cur = nxt
    return levels, levels[-1][0]


def _merkle_inclusion_proof(
    levels: list[list[bytes]], leaf_index: int, odd_node_policy: str = "duplicate"
) -> list[dict[str, Any]]:
    if leaf_index < 0 or leaf_index >= len(levels[0]):
        raise ValueError(f"leaf_index {leaf_index} out of bounds [0, {len(levels[0]) - 1}]")
    proof: list[dict[str, Any]] = []
    idx = leaf_index
    for level_idx in range(len(levels) - 1):
        layer = levels[level_idx]
        if idx % 2 == 0:
            if idx + 1 < len(layer):
                proof.append({"level": level_idx, "position": "right", "sibling_hash": layer[idx + 1].hex()})
            elif odd_node_policy == "duplicate":
                proof.append({"level": level_idx, "position": "right", "sibling_hash": layer[idx].hex()})
            # If odd_node_policy == "promote", node moves up unchanged with no sibling at this level
        else:
            proof.append({"level": level_idx, "position": "left", "sibling_hash": layer[idx - 1].hex()})
        idx //= 2
    return proof


def _merkle_verify_proof(
    leaf_bytes: bytes,
    proof: list[dict[str, Any]],
    expected_root_hex: str,
    leaf_is_hashed: bool = False,
) -> dict[str, Any]:
    if len(proof) > _MAX_MERKLE_PROOF_DEPTH:
        raise ValueError(f"Merkle proof depth {len(proof)} exceeds cap {_MAX_MERKLE_PROOF_DEPTH}")
    try:
        expected_root = bytes.fromhex(expected_root_hex.strip())
    except ValueError as exc:
        raise ValueError(f"Invalid hex in expected_root: {exc}") from exc
    if len(expected_root) != 32:
        raise ValueError(f"expected_root must be 32-byte SHA-256 hex, got {len(expected_root)} bytes")

    if leaf_is_hashed:
        if len(leaf_bytes) != 32:
            raise ValueError("Pre-hashed leaf must be exactly 32 bytes")
        cur = leaf_bytes
    else:
        cur = _merkle_hash_leaf(leaf_bytes)

    for step_idx, step in enumerate(proof):
        if not isinstance(step, dict):
            raise ValueError(f"proof[{step_idx}] must be a dict")
        pos = str(step.get("position", "")).strip().lower()
        sib_hex = str(step.get("sibling_hash", "")).strip()
        try:
            sib = bytes.fromhex(sib_hex)
        except ValueError as exc:
            raise ValueError(f"Invalid hex in proof[{step_idx}].sibling_hash: {exc}") from exc
        if len(sib) != 32:
            raise ValueError(f"proof[{step_idx}].sibling_hash must be 32 bytes")
        if pos == "left":
            cur = _merkle_hash_node(sib, cur)
        elif pos == "right":
            cur = _merkle_hash_node(cur, sib)
        else:
            raise ValueError(f"proof[{step_idx}].position must be 'left' or 'right', got '{pos}'")

    computed_hex = cur.hex()
    verified = hmac.compare_digest(cur, expected_root)
    return {
        "verified": verified,
        "computed_root": computed_hex,
        "expected_root": expected_root.hex(),
        "proof_steps": len(proof),
    }


def _flip_first_bit_hex(hex_str: str) -> str:
    raw = bytearray(bytes.fromhex(hex_str))
    raw[0] ^= 0x01
    return bytes(raw).hex()


def _solve_merkle_tree(params: dict[str, Any]) -> dict[str, Any]:
    action = str(params.get("action", "build_prove_verify")).strip().lower()
    odd_policy = str(params.get("odd_node_policy", "duplicate")).strip().lower()

    if action == "verify":
        leaf_is_hashed = bool(params.get("leaf_is_hashed", False))
        if leaf_is_hashed:
            leaf_bytes = bytes.fromhex(str(params["leaf_hash"]).strip())
        else:
            leaf_bytes = _as_bounded_bytes(params["leaf"], "leaf")
        proof = params.get("proof")
        if not isinstance(proof, list):
            raise ValueError("verify requires 'proof' list")
        expected_root = str(params["expected_root"])
        ver = _merkle_verify_proof(leaf_bytes, proof, expected_root, leaf_is_hashed=leaf_is_hashed)
        return {
            "ok": True,
            "mode": "zk_schnorr_pedersen_merkle",
            "op": "merkle_tree",
            "action": "verify",
            "domain_separation": {"leaf_prefix_hex": "00", "node_prefix_hex": "01"},
            "verification": ver,
            "verified": ver["verified"],
        }

    if action not in ("build", "prove", "build_prove_verify"):
        raise ValueError(
            f"Unknown merkle_tree action '{action}'; expected build, prove, verify, or build_prove_verify"
        )

    raw_leaves = params.get("leaves", ["tx-0", "tx-1", "tx-2", "tx-3", "tx-4"])
    if not isinstance(raw_leaves, list) or len(raw_leaves) == 0:
        raise ValueError("'leaves' must be a non-empty list")
    if len(raw_leaves) > _MAX_MERKLE_LEAVES:
        raise ValueError(f"Leaf count {len(raw_leaves)} exceeds cap {_MAX_MERKLE_LEAVES}")
    leaves_bytes = [_as_bounded_bytes(lf, f"leaves[{i}]") for i, lf in enumerate(raw_leaves)]

    levels, root_bytes = _build_merkle_tree(leaves_bytes, odd_node_policy=odd_policy)
    root_hex = root_bytes.hex()
    result: dict[str, Any] = {
        "ok": True,
        "mode": "zk_schnorr_pedersen_merkle",
        "op": "merkle_tree",
        "action": action,
        "domain_separation": {"leaf_prefix_hex": "00", "node_prefix_hex": "01"},
        "odd_node_policy": odd_policy,
        "leaf_count": len(leaves_bytes),
        "tree_height": len(levels) - 1,
        "root": root_hex,
        "leaf_hashes": [h.hex() for h in levels[0]],
    }

    if action in ("prove", "build_prove_verify"):
        leaf_index = _as_nonneg_int(params.get("leaf_index", 0), "leaf_index")
        if leaf_index >= len(leaves_bytes):
            raise ValueError(f"leaf_index {leaf_index} out of range [0, {len(leaves_bytes) - 1}]")
        proof = _merkle_inclusion_proof(levels, leaf_index, odd_node_policy=odd_policy)
        result["leaf_index"] = leaf_index
        result["proof"] = proof

        if action == "build_prove_verify":
            ver = _merkle_verify_proof(leaves_bytes[leaf_index], proof, root_hex)
            result["verification"] = ver
            result["verified"] = ver["verified"]

            if bool(params.get("run_tamper_tests", False)):
                # 1-bit flip in leaf payload
                leaf_mut = bytearray(leaves_bytes[leaf_index])
                if leaf_mut:
                    leaf_mut[0] ^= 0x01
                else:
                    leaf_mut.append(0x01)
                tamper_leaf = _merkle_verify_proof(bytes(leaf_mut), proof, root_hex)

                tamper_sibling = None
                if proof:
                    bad_proof = [dict(step) for step in proof]
                    bad_proof[0]["sibling_hash"] = _flip_first_bit_hex(bad_proof[0]["sibling_hash"])
                    tamper_sibling = _merkle_verify_proof(leaves_bytes[leaf_index], bad_proof, root_hex)

                # Domain-separation second-preimage resistance check:
                # Using concatenated child hashes as a raw leaf cannot forge an internal node!
                second_preimage_blocked = True
                if len(levels) >= 2 and len(levels[0]) >= 2:
                    forged_leaf = levels[0][0] + levels[0][1]
                    forged_hash = _merkle_hash_leaf(forged_leaf)
                    second_preimage_blocked = not hmac.compare_digest(forged_hash, levels[1][0])

                result["tamper_audit"] = {
                    "tampered_leaf_rejected": not tamper_leaf["verified"],
                    "tampered_sibling_rejected": (not tamper_sibling["verified"]) if tamper_sibling is not None else True,
                    "domain_separation_blocks_second_preimage": second_preimage_blocked,
                    "tampered_leaf_result": tamper_leaf,
                    "tampered_sibling_result": tamper_sibling,
                }

    return result


def solve_zk_schnorr_pedersen_merkle(params: dict[str, Any]) -> dict[str, Any]:
    """Mode 1 dispatcher: Schnorr NIZK, Pedersen Commitments, Shamir Secret Sharing & Merkle Trees."""
    op = str(params.get("op", "full_suite")).strip().lower()
    if op in ("schnorr_nizk", "schnorr", "schnorr_prove", "schnorr_verify", "schnorr_prove_verify"):
        if op == "schnorr_prove" and "action" not in params:
            params = {**params, "action": "prove"}
        elif op == "schnorr_verify" and "action" not in params:
            params = {**params, "action": "verify"}
        return _solve_schnorr_nizk(params)
    if op in ("pedersen_commitment", "pedersen", "pedersen_homomorphic"):
        return _solve_pedersen_commitment(params)
    if op in ("shamir_secret_sharing", "shamir", "shamir_split", "shamir_reconstruct"):
        if op == "shamir_split" and "action" not in params:
            params = {**params, "action": "split"}
        elif op == "shamir_reconstruct" and "action" not in params:
            params = {**params, "action": "reconstruct"}
        return _solve_shamir_secret_sharing(params)
    if op in ("merkle_tree", "merkle", "merkle_prove", "merkle_verify"):
        if op == "merkle_prove" and "action" not in params:
            params = {**params, "action": "prove"}
        elif op == "merkle_verify" and "action" not in params:
            params = {**params, "action": "verify"}
        return _solve_merkle_tree(params)
    if op in ("full_suite", "all"):
        schnorr = _solve_schnorr_nizk({**params.get("schnorr", {}), "run_tamper_tests": True})
        pedersen = _solve_pedersen_commitment(params.get("pedersen", {}))
        shamir = _solve_shamir_secret_sharing(params.get("shamir", {}))
        merkle = _solve_merkle_tree({**params.get("merkle", {}), "run_tamper_tests": True})
        all_ok = (
            schnorr["verified"]
            and schnorr["tamper_audit"]["all_tampered_rejected"]
            and pedersen["verified"]
            and shamir["verified"]
            and merkle["verified"]
            and merkle["tamper_audit"]["tampered_leaf_rejected"]
            and merkle["tamper_audit"]["tampered_sibling_rejected"]
            and merkle["tamper_audit"]["domain_separation_blocks_second_preimage"]
        )
        return {
            "ok": True,
            "mode": "zk_schnorr_pedersen_merkle",
            "op": "full_suite",
            "all_verified": all_ok,
            "schnorr_nizk": schnorr,
            "pedersen_commitment": pedersen,
            "shamir_secret_sharing": shamir,
            "merkle_tree": merkle,
        }
    return {
        "ok": False,
        "error": (
            f"Unknown zk_schnorr_pedersen_merkle op '{op}'; expected one of: "
            "schnorr_nizk, pedersen_commitment, shamir_secret_sharing, merkle_tree, full_suite"
        ),
    }


# ===========================================================================
# MODE 2: `pqc_lattice_ntt_lwe`
# ===========================================================================
def _bit_reverse(val: int, bits: int) -> int:
    res = 0
    for _ in range(bits):
        res = (res << 1) | (val & 1)
        val >>= 1
    return res


def _smallest_primitive_root_mod_prime(q: int) -> int:
    """Find the smallest generator of Z_q^* for odd prime q."""
    phi = q - 1
    prime_factors = sorted(set(_factorize_int(phi)))
    for g in range(2, q):
        if all(pow(g, phi // pf, q) != 1 for pf in prime_factors):
            return g
    raise ValueError(f"No primitive root found for q={q}")


def _resolve_ntt_context(q: int, n: int, custom_root: int | None = None) -> dict[str, Any]:
    """Validate (q, n) and build exact negacyclic NTT twiddle tables for Z_q[X]/(X^n + 1)."""
    if n < 4 or (n & (n - 1)) != 0 or n > _MAX_NTT_DEGREE:
        raise ValueError(
            f"NTT polynomial degree n must be a power of 2 in [4, {_MAX_NTT_DEGREE}], got {n}"
        )
    if q < 5 or q > _MAX_NTT_MODULUS or not _is_prime_deterministic(q):
        raise ValueError(f"NTT modulus q must be a prime in [5, {_MAX_NTT_MODULUS}], got {q}")

    if (q - 1) % (2 * n) == 0:
        variant = "complete_linear"
        root_order = 2 * n
        bits = n.bit_length() - 1
        if custom_root is not None:
            root = custom_root % q
            if pow(root, n, q) != q - 1:
                raise ValueError(
                    f"Custom primitive root {custom_root} does not satisfy root^n == -1 mod {q}"
                )
        elif q == _KYBER_Q and (256 % (2 * n) == 0):
            # Consistent with FIPS 203 canonical primitive 256-th root 17
            root = pow(_KYBER_ZETA, 256 // (2 * n), q)
        else:
            prim = _smallest_primitive_root_mod_prime(q)
            root = pow(prim, (q - 1) // (2 * n), q)
        assert pow(root, n, q) == q - 1
        zetas = [pow(root, _bit_reverse(i, bits), q) for i in range(n)]
        inv_scale = pow(n, -1, q)
        return {
            "q": q,
            "n": n,
            "variant": variant,
            "primitive_root": root,
            "root_order": root_order,
            "layers": bits,
            "zetas": zetas,
            "inv_scale": inv_scale,
            "base_gammas": None,
        }

    if (q - 1) % n == 0:
        # Exact NIST FIPS 203 ML-KEM / Kyber incomplete quadratic NTT:
        # X^n + 1 splits into n/2 irreducible quadratic factors (X^2 - zeta^{2*br(i)+1})
        variant = "fips203_quadratic"
        root_order = n
        half_n = n // 2
        bits = half_n.bit_length() - 1
        if custom_root is not None:
            root = custom_root % q
            if pow(root, half_n, q) != q - 1:
                raise ValueError(
                    f"Custom primitive root {custom_root} does not satisfy root^(n/2) == -1 mod {q}"
                )
        elif q == _KYBER_Q and n == _KYBER_N:
            root = _KYBER_ZETA
        else:
            prim = _smallest_primitive_root_mod_prime(q)
            root = pow(prim, (q - 1) // n, q)
        assert pow(root, half_n, q) == q - 1
        zetas = [pow(root, _bit_reverse(i, bits), q) for i in range(half_n)]
        base_gammas = [pow(root, 2 * _bit_reverse(i, bits) + 1, q) for i in range(half_n)]
        inv_scale = pow(half_n, -1, q)
        return {
            "q": q,
            "n": n,
            "variant": variant,
            "primitive_root": root,
            "root_order": root_order,
            "layers": bits,
            "zetas": zetas,
            "inv_scale": inv_scale,
            "base_gammas": base_gammas,
        }

    raise ValueError(
        f"Modulus q={q} does not support negacyclic NTT for n={n}: "
        f"neither 2n={2 * n} nor n={n} divides q - 1 = {q - 1}"
    )


def _ntt_forward(poly: list[int], ctx: dict[str, Any]) -> list[int]:
    """Exact Cooley-Tukey negacyclic NTT (FIPS 203 Alg. 9 for quadratic, complete for 2n|q-1)."""
    q: int = ctx["q"]
    n: int = ctx["n"]
    zetas: list[int] = ctx["zetas"]
    f = [c % q for c in poly]
    if len(f) != n:
        raise ValueError(f"Polynomial length {len(f)} != ring degree {n}")

    min_len = 2 if ctx["variant"] == "fips203_quadratic" else 1
    i = 1
    length = n // 2
    while length >= min_len:
        for start in range(0, n, 2 * length):
            z = zetas[i]
            i += 1
            for j in range(start, start + length):
                t = (z * f[j + length]) % q
                f[j + length] = (f[j] - t) % q
                f[j] = (f[j] + t) % q
        length //= 2
    return f


def _ntt_inverse(poly_hat: list[int], ctx: dict[str, Any]) -> list[int]:
    """Exact Gentleman-Sande inverse negacyclic NTT (FIPS 203 Alg. 10)."""
    q: int = ctx["q"]
    n: int = ctx["n"]
    zetas: list[int] = ctx["zetas"]
    inv_scale: int = ctx["inv_scale"]
    f = [c % q for c in poly_hat]
    if len(f) != n:
        raise ValueError(f"NTT vector length {len(f)} != ring degree {n}")

    if ctx["variant"] == "fips203_quadratic":
        i = (n // 2) - 1
        length = 2
    else:
        i = n - 1
        length = 1

    while length <= n // 2:
        for start in range(0, n, 2 * length):
            z = zetas[i]
            i -= 1
            for j in range(start, start + length):
                t = f[j]
                f[j] = (t + f[j + length]) % q
                f[j + length] = (z * (f[j + length] - t)) % q
        length *= 2
    return [(c * inv_scale) % q for c in f]


def _ntt_pointwise_mul(a_hat: list[int], b_hat: list[int], ctx: dict[str, Any]) -> list[int]:
    """Exact NTT-domain multiplication (FIPS 203 Alg. 11/12 BaseCaseMultiply or linear pointwise)."""
    q: int = ctx["q"]
    n: int = ctx["n"]
    if ctx["variant"] == "complete_linear":
        return [(a_hat[i] * b_hat[i]) % q for i in range(n)]

    gammas: list[int] = ctx["base_gammas"]
    out = [0] * n
    for i in range(n // 2):
        a0, a1 = a_hat[2 * i], a_hat[2 * i + 1]
        b0, b1 = b_hat[2 * i], b_hat[2 * i + 1]
        gamma = gammas[i]
        out[2 * i] = (a0 * b0 + a1 * b1 * gamma) % q
        out[2 * i + 1] = (a0 * b1 + a1 * b0) % q
    return out


def _ntt_poly_mul(a: list[int], b: list[int], ctx: dict[str, Any]) -> list[int]:
    return _ntt_inverse(_ntt_pointwise_mul(_ntt_forward(a, ctx), _ntt_forward(b, ctx), ctx), ctx)


def _schoolbook_negacyclic_mul(a: list[int], b: list[int], q: int) -> list[int]:
    """Exact O(n^2) schoolbook multiplication in Z_q[X]/(X^n + 1)."""
    n = len(a)
    if len(b) != n:
        raise ValueError(f"Polynomial length mismatch: {len(a)} vs {len(b)}")
    res = [0] * n
    for i in range(n):
        ai = a[i] % q
        if ai == 0:
            continue
        for j in range(n):
            prod = ai * (b[j] % q)
            idx = i + j
            if idx < n:
                res[idx] += prod
            else:
                res[idx - n] -= prod
    return [c % q for c in res]


def _poly_add(a: list[int], b: list[int], q: int) -> list[int]:
    return [(x + y) % q for x, y in zip(a, b)]


def _poly_sub(a: list[int], b: list[int], q: int) -> list[int]:
    return [(x - y) % q for x, y in zip(a, b)]


def _center_mod_q(val: int, q: int) -> int:
    """Map residue mod q to canonical centered representative in (-(q//2), q//2] (odd q: [-q//2, q//2])."""
    r = val % q
    half = q // 2
    if r > half:
        return r - q
    return r


def _parse_poly(raw: Any, n: int, q: int, name: str, allow_short: bool = True) -> list[int]:
    if not isinstance(raw, list):
        raise ValueError(f"Polynomial '{name}' must be a list of integers")
    if len(raw) > n or (not allow_short and len(raw) != n):
        raise ValueError(f"Polynomial '{name}' length {len(raw)} incompatible with degree n={n}")
    coeffs = [_as_strict_int(c, f"{name}[{i}]") % q for i, c in enumerate(raw)]
    if len(coeffs) < n:
        coeffs.extend([0] * (n - len(coeffs)))
    return coeffs


def _det_uniform_poly(domain: bytes, seed: bytes, n: int, q: int) -> list[int]:
    """Deterministic uniform polynomial over Z_q via rejection sampling."""
    bit_w = max(8, q.bit_length())
    byte_w = (bit_w + 7) // 8
    mask = (1 << (8 * byte_w)) - 1
    limit = (mask + 1) - ((mask + 1) % q)
    # Generate generous byte stream
    out: list[int] = []
    block = 0
    while len(out) < n:
        stream = _sha256_xof_bytes(domain, seed + block.to_bytes(4, "big"), max(64, n * byte_w * 2))
        for pos in range(0, len(stream) - byte_w + 1, byte_w):
            val = int.from_bytes(stream[pos : pos + byte_w], "big")
            if val < limit:
                out.append(val % q)
                if len(out) == n:
                    break
        block += 1
    return out


def _det_cbd_poly(domain: bytes, seed: bytes, n: int, eta: int, q: int) -> tuple[list[int], list[int]]:
    """Deterministic Centered Binomial Distribution CBD_eta (FIPS 203 Alg. 8): returns (centered, mod_q)."""
    if not (1 <= eta <= _MAX_LWE_CBD_ETA):
        raise ValueError(f"CBD parameter eta must be in [1, {_MAX_LWE_CBD_ETA}], got {eta}")
    total_bits = 2 * eta * n
    nbytes = (total_bits + 7) // 8
    raw = _sha256_xof_bytes(domain, seed, nbytes)
    bit_int = int.from_bytes(raw, "little")
    centered: list[int] = []
    for i in range(n):
        base = 2 * eta * i
        a_sum = ((bit_int >> base) & ((1 << eta) - 1)).bit_count()
        b_sum = ((bit_int >> (base + eta)) & ((1 << eta) - 1)).bit_count()
        centered.append(a_sum - b_sum)
    return centered, [c % q for c in centered]


def _solve_ntt_ops(params: dict[str, Any], op: str) -> dict[str, Any]:
    q = _as_pos_int(params.get("q", _KYBER_Q), "q", _MAX_NTT_MODULUS)
    n = _as_pos_int(params.get("n", _KYBER_N), "n", _MAX_NTT_DEGREE)
    custom_root = _as_pos_int(params["primitive_root"], "primitive_root") if "primitive_root" in params else None
    ctx = _resolve_ntt_context(q, n, custom_root=custom_root)
    seed = _as_bounded_bytes(params.get("seed", "kyber-ntt-seed"), "seed", 1024)

    if op == "ntt_forward":
        poly = (
            _parse_poly(params["poly"], n, q, "poly")
            if "poly" in params
            else _det_uniform_poly(b"NTT-POLY-A", seed, n, q)
        )
        poly_hat = _ntt_forward(poly, ctx)
        roundtrip = _ntt_inverse(poly_hat, ctx)
        return {
            "ok": True,
            "mode": "pqc_lattice_ntt_lwe",
            "op": "ntt_forward",
            "ring": f"Z_{q}[X]/(X^{n} + 1)",
            "q": q,
            "n": n,
            "ntt_variant": ctx["variant"],
            "primitive_root": ctx["primitive_root"],
            "root_order": ctx["root_order"],
            "layers": ctx["layers"],
            "inv_scale": ctx["inv_scale"],
            "poly": poly,
            "ntt_poly": poly_hat,
            "roundtrip_exact_match": roundtrip == poly,
        }

    if op == "ntt_inverse":
        poly_hat = _parse_poly(params["ntt_poly"], n, q, "ntt_poly", allow_short=False)
        poly = _ntt_inverse(poly_hat, ctx)
        re_hat = _ntt_forward(poly, ctx)
        return {
            "ok": True,
            "mode": "pqc_lattice_ntt_lwe",
            "op": "ntt_inverse",
            "ring": f"Z_{q}[X]/(X^{n} + 1)",
            "q": q,
            "n": n,
            "ntt_variant": ctx["variant"],
            "primitive_root": ctx["primitive_root"],
            "root_order": ctx["root_order"],
            "ntt_poly": poly_hat,
            "poly": poly,
            "roundtrip_exact_match": re_hat == poly_hat,
        }

    # ntt_multiply
    a = (
        _parse_poly(params["a"], n, q, "a")
        if "a" in params
        else _det_uniform_poly(b"NTT-POLY-A", seed, n, q)
    )
    b = (
        _parse_poly(params["b"], n, q, "b")
        if "b" in params
        else _det_uniform_poly(b"NTT-POLY-B", seed, n, q)
    )

    a_hat = _ntt_forward(a, ctx)
    b_hat = _ntt_forward(b, ctx)
    c_hat = _ntt_pointwise_mul(a_hat, b_hat, ctx)
    product_ntt = _ntt_inverse(c_hat, ctx)
    product_schoolbook = _schoolbook_negacyclic_mul(a, b, q)

    roundtrip_a_exact = _ntt_inverse(a_hat, ctx) == a
    roundtrip_b_exact = _ntt_inverse(b_hat, ctx) == b
    mismatched_indices = [i for i in range(n) if product_ntt[i] != product_schoolbook[i]]
    exact_match = len(mismatched_indices) == 0

    return {
        "ok": True,
        "mode": "pqc_lattice_ntt_lwe",
        "op": "ntt_multiply",
        "ring": f"Z_{q}[X]/(X^{n} + 1)",
        "q": q,
        "n": n,
        "ntt_variant": ctx["variant"],
        "primitive_root": ctx["primitive_root"],
        "root_order": ctx["root_order"],
        "layers": ctx["layers"],
        "inv_scale": ctx["inv_scale"],
        "a": a,
        "b": b,
        "ntt_a": a_hat,
        "ntt_b": b_hat,
        "ntt_product_domain": c_hat,
        "product_ntt": product_ntt,
        "product_schoolbook": product_schoolbook,
        "exact_match": exact_match,
        "mismatch_count": len(mismatched_indices),
        "mismatched_indices": mismatched_indices,
        "roundtrip_a_exact": roundtrip_a_exact,
        "roundtrip_b_exact": roundtrip_b_exact,
        "verified": exact_match and roundtrip_a_exact and roundtrip_b_exact,
    }


def _mat_vec_ntt_mul(
    mat_a: list[list[list[int]]], vec_x: list[list[int]], ctx: dict[str, Any], transpose: bool = False
) -> list[list[int]]:
    """Compute A * x (or A^T * x) over R_q^k using exact NTT multiplication."""
    q = ctx["q"]
    n = ctx["n"]
    k = len(vec_x)
    x_hats = [_ntt_forward(v, ctx) for v in vec_x]
    out: list[list[int]] = []
    for i in range(k):
        acc_hat = [0] * n
        for j in range(k):
            poly_ij = mat_a[j][i] if transpose else mat_a[i][j]
            prod_hat = _ntt_pointwise_mul(_ntt_forward(poly_ij, ctx), x_hats[j], ctx)
            acc_hat = [(acc_hat[idx] + prod_hat[idx]) % q for idx in range(n)]
        out.append(_ntt_inverse(acc_hat, ctx))
    return out


def _vec_dot_ntt(vec_u: list[list[int]], vec_v: list[list[int]], ctx: dict[str, Any]) -> list[int]:
    """Compute u^T * v in R_q using exact NTT multiplication."""
    q = ctx["q"]
    n = ctx["n"]
    acc_hat = [0] * n
    for u_i, v_i in zip(vec_u, vec_v):
        prod_hat = _ntt_pointwise_mul(_ntt_forward(u_i, ctx), _ntt_forward(v_i, ctx), ctx)
        acc_hat = [(acc_hat[idx] + prod_hat[idx]) % q for idx in range(n)]
    return _ntt_inverse(acc_hat, ctx)


def _decode_message_bits(params: dict[str, Any], n: int, seed: bytes) -> tuple[list[int], str | None]:
    if "message_bits" in params:
        raw = params["message_bits"]
        if not isinstance(raw, list) or len(raw) == 0 or len(raw) > n:
            raise ValueError(f"'message_bits' must be a list of 1..{n} bits (0 or 1)")
        bits: list[int] = []
        for idx, b in enumerate(raw):
            bv = _as_strict_int(b, f"message_bits[{idx}]")
            if bv not in (0, 1):
                raise ValueError(f"message_bits[{idx}] must be 0 or 1, got {bv}")
            bits.append(bv)
        if len(bits) < n:
            bits.extend([0] * (n - len(bits)))
        return bits, None

    if "message_text" in params:
        msg_bytes = _as_bounded_bytes(params["message_text"], "message_text", max_bytes=n // 8)
        bits = []
        for byte in msg_bytes:
            for bit_pos in range(8):
                bits.append((byte >> bit_pos) & 1)
        if len(bits) < n:
            bits.extend([0] * (n - len(bits)))
        return bits, msg_bytes.decode("utf-8", errors="replace")

    # Deterministic bit pattern from seed
    raw = _sha256_xof_bytes(b"RLWE-MESSAGE-BITS", seed, (n + 7) // 8)
    bits = []
    for i in range(n):
        bits.append((raw[i // 8] >> (i % 8)) & 1)
    return bits, None


def _compute_noise_margin_metrics(
    e_eff_centered: list[int], q: int, n: int, k: int, eta: int | None
) -> dict[str, Any]:
    delta = (q + 1) // 2  # FIPS 203 Decompress_1(1) = ceil(q/2) = 1665 for q=3329
    q_over_4 = q / 4.0
    # Strict guaranteed unambiguous bound independent of bit value and noise sign:
    # min distance from 0 or delta to their midpoint on Z_q circle
    half_gap = min(delta, q - delta)
    strict_unambiguous_max_abs = (half_gap - 1) // 2

    abs_vals = [abs(c) for c in e_eff_centered]
    linf = max(abs_vals) if abs_vals else 0
    l2 = math.sqrt(sum(c * c for c in e_eff_centered))
    within_q_over_4 = linf < q_over_4
    guaranteed_unambiguous = linf <= strict_unambiguous_max_abs
    margin = q_over_4 - linf
    safety_factor = q_over_4 / max(1.0, float(linf))

    exceeding_q_over_4_indices = [i for i, a in enumerate(abs_vals) if a >= q_over_4]

    theoretical: dict[str, Any] | None = None
    if eta is not None:
        # For CBD_eta: E[X] = 0, Var(X) = eta / 2.
        # Each coefficient of e^T r - s^T e1 is a sum of 2*k*n independent products of
        # independent CBD_eta variables, each product having variance (eta/2)^2, plus e2 (var eta/2).
        var_coeff = eta / 2.0
        eff_var = 2.0 * k * n * (var_coeff * var_coeff) + var_coeff
        eff_std = math.sqrt(eff_var)
        z_score = q_over_4 / eff_std if eff_std > 0 else 0.0
        theoretical = {
            "cbd_eta": eta,
            "single_coeff_variance": var_coeff,
            "effective_noise_variance": eff_var,
            "effective_noise_std": eff_std,
            "q_over_4_in_sigmas": z_score,
        }

    return {
        "q": q,
        "delta_scale": delta,
        "q_over_4": q_over_4,
        "strict_unambiguous_bound": strict_unambiguous_max_abs,
        "noise_linf_norm": linf,
        "noise_l2_norm": l2,
        "noise_margin_to_q_over_4": margin,
        "safety_factor_q4_over_linf": safety_factor,
        "within_q_over_4_bound": within_q_over_4,
        "guaranteed_unambiguous_decoding": guaranteed_unambiguous,
        "exceeding_q_over_4_indices": exceeding_q_over_4_indices,
        "theoretical_cbd_stats": theoretical,
    }


def _parse_poly_vector(raw: Any, k: int, n: int, q: int, name: str) -> list[list[int]]:
    if k == 1 and isinstance(raw, list) and (not raw or not isinstance(raw[0], list)):
        return [_parse_poly(raw, n, q, name)]
    if not isinstance(raw, list) or len(raw) != k:
        raise ValueError(f"Vector '{name}' must have length k={k}")
    return [_parse_poly(poly, n, q, f"{name}[{i}]") for i, poly in enumerate(raw)]


def _parse_poly_matrix(raw: Any, k: int, n: int, q: int, name: str) -> list[list[list[int]]]:
    if k == 1 and isinstance(raw, list) and (not raw or not isinstance(raw[0], list)):
        return [[_parse_poly(raw, n, q, name)]]
    if not isinstance(raw, list) or len(raw) != k:
        raise ValueError(f"Matrix '{name}' must have {k} rows")
    mat: list[list[list[int]]] = []
    for i, row in enumerate(raw):
        if not isinstance(row, list) or len(row) != k:
            raise ValueError(f"Matrix '{name}[{i}]' must have {k} columns")
        mat.append([_parse_poly(cell, n, q, f"{name}[{i}][{j}]") for j, cell in enumerate(row)])
    return mat


def _solve_ring_lwe(params: dict[str, Any], op: str) -> dict[str, Any]:
    q = _as_pos_int(params.get("q", _KYBER_Q), "q", _MAX_NTT_MODULUS)
    n = _as_pos_int(params.get("n", _KYBER_N), "n", _MAX_NTT_DEGREE)
    k = _as_pos_int(params.get("k", 1), "k", _MAX_LWE_MODULE_RANK)
    eta = _as_pos_int(params.get("eta", 2), "eta", _MAX_LWE_CBD_ETA)
    ctx = _resolve_ntt_context(q, n)
    seed = _as_bounded_bytes(params.get("seed", "rlwe-pqc-seed"), "seed", 1024)
    noise_scale = _as_pos_int(params.get("noise_scale", 1), "noise_scale", 10_000)

    # Sample or parse A, s, e, r, e1, e2
    if "A" in params:
        mat_a = _parse_poly_matrix(params["A"], k, n, q, "A")
    else:
        mat_a = [
            [
                _det_uniform_poly(b"MLWE-A", seed + i.to_bytes(2, "big") + j.to_bytes(2, "big"), n, q)
                for j in range(k)
            ]
            for i in range(k)
        ]

    custom_noise_supplied = any(key in params for key in ("s", "e", "r", "e1", "e2", "extra_noise"))

    def _sample_vec(key: str, tag: bytes) -> list[list[int]]:
        if key in params:
            return _parse_poly_vector(params[key], k, n, q, key)
        out: list[list[int]] = []
        for i in range(k):
            centered, _ = _det_cbd_poly(tag, seed + i.to_bytes(2, "big"), n, eta, q)
            out.append([(c * noise_scale) % q for c in centered])
        return out

    vec_s = _sample_vec("s", b"MLWE-S")
    vec_e = _sample_vec("e", b"MLWE-E")
    vec_r = _sample_vec("r", b"MLWE-R")
    vec_e1 = _sample_vec("e1", b"MLWE-E1")

    if "e2" in params:
        poly_e2 = _parse_poly(params["e2"], n, q, "e2")
    else:
        centered_e2, _ = _det_cbd_poly(b"MLWE-E2", seed, n, eta, q)
        poly_e2 = [(c * noise_scale) % q for c in centered_e2]

    if "extra_noise" in params:
        extra = _parse_poly(params["extra_noise"], n, q, "extra_noise")
        poly_e2 = _poly_add(poly_e2, extra, q)

    # Exact effective decryption noise: e_eff = e^T * r + e2 - s^T * e1 in R_q
    e_dot_r = _vec_dot_ntt(vec_e, vec_r, ctx)
    s_dot_e1 = _vec_dot_ntt(vec_s, vec_e1, ctx)
    e_eff_mod_q = _poly_sub(_poly_add(e_dot_r, poly_e2, q), s_dot_e1, q)
    e_eff_centered = [_center_mod_q(c, q) for c in e_eff_mod_q]
    noise_metrics = _compute_noise_margin_metrics(
        e_eff_centered,
        q=q,
        n=n,
        k=k,
        eta=None if (custom_noise_supplied or noise_scale != 1) else eta,
    )

    if op == "noise_margin_audit":
        return {
            "ok": True,
            "mode": "pqc_lattice_ntt_lwe",
            "op": "noise_margin_audit",
            "scheme": "Ring-LWE" if k == 1 else f"Module-LWE (rank k={k})",
            "ring": f"Z_{q}[X]/(X^{n} + 1)",
            "q": q,
            "n": n,
            "k": k,
            "ntt_variant": ctx["variant"],
            "effective_noise_centered": e_eff_centered,
            "noise_analysis": noise_metrics,
            "verified": noise_metrics["within_q_over_4_bound"],
        }

    # Full Ring-LWE / Module-LWE KeyGen -> Encrypt -> Decrypt
    delta = (q + 1) // 2
    msg_bits, msg_text = _decode_message_bits(params, n, seed)

    # KeyGen: t = A * s + e
    a_mul_s = _mat_vec_ntt_mul(mat_a, vec_s, ctx, transpose=False)
    vec_t = [_poly_add(a_mul_s[i], vec_e[i], q) for i in range(k)]

    # Encrypt: u = A^T * r + e1, v = t^T * r + e2 + Delta * m
    at_mul_r = _mat_vec_ntt_mul(mat_a, vec_r, ctx, transpose=True)
    vec_u = [_poly_add(at_mul_r[i], vec_e1[i], q) for i in range(k)]
    t_dot_r = _vec_dot_ntt(vec_t, vec_r, ctx)
    scaled_m = [(delta * bit) % q for bit in msg_bits]
    poly_v = _poly_add(_poly_add(t_dot_r, poly_e2, q), scaled_m, q)

    # Decrypt: w = v - s^T * u
    s_dot_u = _vec_dot_ntt(vec_s, vec_u, ctx)
    poly_w = _poly_sub(poly_v, s_dot_u, q)

    # Independently verify algebraic identity: center_q(w - Delta * m) == e_eff_centered
    observed_noise_centered = [_center_mod_q((poly_w[i] - scaled_m[i]) % q, q) for i in range(n)]
    exact_algebraic_noise_match = observed_noise_centered == e_eff_centered

    # Nearest-center decoding on Z_q circle (0 vs Delta)
    recovered_bits: list[int] = []
    for w_j in poly_w:
        d0 = abs(_center_mod_q(w_j, q))
        d1 = abs(_center_mod_q((w_j - delta) % q, q))
        recovered_bits.append(0 if d0 <= d1 else 1)

    bit_error_indices = [i for i in range(n) if recovered_bits[i] != msg_bits[i]]
    decryption_exact_match = len(bit_error_indices) == 0

    recovered_text: str | None = None
    if msg_text is not None:
        raw_byte_len = len(msg_text.encode("utf-8"))
        rec_bytes = bytearray()
        for b_idx in range(raw_byte_len):
            val = 0
            for bit_pos in range(8):
                val |= recovered_bits[b_idx * 8 + bit_pos] << bit_pos
            rec_bytes.append(val)
        recovered_text = bytes(rec_bytes).decode("utf-8", errors="replace")

    include_full_polys = bool(params.get("include_full_polys", n <= 64 and k <= 2))
    out: dict[str, Any] = {
        "ok": True,
        "mode": "pqc_lattice_ntt_lwe",
        "op": "ring_lwe",
        "scheme": "Ring-LWE" if k == 1 else f"Module-LWE (rank k={k})",
        "ring": f"Z_{q}[X]/(X^{n} + 1)",
        "q": q,
        "n": n,
        "k": k,
        "eta": eta,
        "delta_scale": delta,
        "ntt_variant": ctx["variant"],
        "message_bits": msg_bits,
        "recovered_bits": recovered_bits,
        "decryption_exact_match": decryption_exact_match,
        "bit_error_count": len(bit_error_indices),
        "bit_error_indices": bit_error_indices,
        "exact_algebraic_noise_match": exact_algebraic_noise_match,
        "noise_analysis": noise_metrics,
        "verified": decryption_exact_match and exact_algebraic_noise_match and noise_metrics["within_q_over_4_bound"],
    }
    if msg_text is not None:
        out["message_text"] = msg_text
        out["recovered_text"] = recovered_text
    if include_full_polys:
        out["public_key_t"] = vec_t
        out["ciphertext_u"] = vec_u
        out["ciphertext_v"] = poly_v
        out["noisy_w"] = poly_w
        out["effective_noise_centered"] = e_eff_centered
    else:
        out["effective_noise_preview_16"] = e_eff_centered[:16]
    return out


def solve_pqc_lattice_ntt_lwe(params: dict[str, Any]) -> dict[str, Any]:
    """Mode 2 dispatcher: Exact Negacyclic NTT/INTT & Ring-LWE / Module-LWE Verification."""
    op = str(params.get("op", "ntt_multiply")).strip().lower()
    if op in ("ntt_multiply", "ntt", "ntt_verify", "kyber_ntt"):
        return _solve_ntt_ops(params, "ntt_multiply")
    if op in ("ntt_forward", "forward_ntt"):
        return _solve_ntt_ops(params, "ntt_forward")
    if op in ("ntt_inverse", "inverse_ntt", "intt"):
        return _solve_ntt_ops(params, "ntt_inverse")
    if op in ("ring_lwe", "rlwe", "module_lwe", "mlwe", "lwe_encrypt_decrypt"):
        return _solve_ring_lwe(params, "ring_lwe")
    if op in ("noise_margin_audit", "noise_margin", "lwe_noise"):
        return _solve_ring_lwe(params, "noise_margin_audit")
    return {
        "ok": False,
        "error": (
            f"Unknown pqc_lattice_ntt_lwe op '{op}'; expected one of: "
            "ntt_multiply, ntt_forward, ntt_inverse, ring_lwe, noise_margin_audit"
        ),
    }


# ===========================================================================
# MODE 3: `bft_consensus_safety_checker`
# ===========================================================================
def _analyze_bft_quorum(
    n: int,
    f: int,
    q1: int,
    q2: int | None = None,
    replica_names: list[str] | None = None,
) -> dict[str, Any]:
    """Exact Byzantine Quorum Intersection, Safety & Liveness verifier with constructive witnesses."""
    if n < 1 or n > _MAX_BFT_REPLICAS:
        raise ValueError(f"Replica count n must be in [1, {_MAX_BFT_REPLICAS}], got {n}")
    if f < 0 or f > n:
        raise ValueError(f"Byzantine fault count f must be in [0, n={n}], got {f}")
    q_b = q1 if q2 is None else q2
    if q1 < 1 or q1 > n:
        raise ValueError(f"Quorum size q_size={q1} must be in [1, n={n}]")
    if q_b < 1 or q_b > n:
        raise ValueError(f"Second quorum size q2={q_b} must be in [1, n={n}]")

    meets_3f_plus_1 = n >= 3 * f + 1
    honest_count = n - f
    raw_intersection = q1 + q_b - n
    min_quorum_intersection = max(0, raw_intersection)
    raw_honest_overlap = min_quorum_intersection - f
    min_honest_overlap = max(0, raw_honest_overlap)
    safety_margin = (q1 + q_b - n) - f

    # Safety: every pair of quorums (Q1, Q2) intersects in at least 1 honest replica
    # i.e. q1 + q2 - n > f  (split-brain occurs iff q1 + q2 - n <= f)
    safety_holds = (q1 + q_b - n) > f
    split_brain_violation = not safety_holds

    # Liveness: all honest replicas (n - f) suffice to form any required quorum
    max_q = max(q1, q_b)
    liveness_holds = honest_count >= max_q
    liveness_violation = not liveness_holds
    liveness_margin = honest_count - max_q

    # Feasibility bounds for symmetric quorums
    min_safe_quorum_size = (n + f) // 2 + 1
    max_live_quorum_size = n - f
    feasible_safe_and_live_quorum_exists = min_safe_quorum_size <= max_live_quorum_size
    max_tolerable_f_safe_and_live = (n - 1) // 3
    max_f_safe_for_given_q = max(0, q1 + q_b - n - 1) if (q1 + q_b - n) >= 1 else 0
    max_f_live_for_given_q = max(0, n - max_q)

    # Construct concrete, self-verified counterexample witnesses when safety or liveness fails
    def _name(i: int) -> str:
        if replica_names is not None and i < len(replica_names):
            return replica_names[i]
        return f"R{i}"

    split_brain_witness: dict[str, Any] | None = None
    if split_brain_violation:
        # Place f Byzantine nodes at indices [0..f-1], honest nodes at [f..n-1].
        # Put as many Byzantine nodes as needed in Q1 and Q2 so Q1 cap Q2 subseteq B!
        # Need h1 = q1 - b1 and h2 = q2 - b2 disjoint honest subsets with h1 + h2 <= n - f.
        # Since q1 + q2 - n <= f => (q1 - f) + (q2 - f) <= n - f, taking b1 = min(f, q1),
        # h1 = q1 - b1, and for Q2 taking disjoint honest nodes first up to min(q2, (n - f) - h1)
        # and filling remaining slots from B ALWAYS yields |Q1|=q1, |Q2|=q2, (Q1 cap Q2) subseteq B!
        b_indices = list(range(f))
        h_indices = list(range(f, n))
        b1_cnt = min(f, q1)
        h1_cnt = q1 - b1_cnt
        q1_idx = b_indices[:b1_cnt] + h_indices[:h1_cnt]

        rem_h = h_indices[h1_cnt:]
        h2_cnt = min(len(rem_h), q_b)
        b2_cnt = q_b - h2_cnt
        q2_idx = b_indices[:b2_cnt] + rem_h[:h2_cnt]

        q1_set, q2_set, b_set = set(q1_idx), set(q2_idx), set(b_indices)
        inter_set = q1_set & q2_set
        honest_inter = inter_set - b_set
        assert len(q1_set) == q1 and len(q2_set) == q_b and len(honest_inter) == 0

        if n <= _MAX_BFT_WITNESS_LIST:
            split_brain_witness = {
                "byzantine_replicas": [_name(i) for i in b_indices],
                "quorum_1_for_block_A": [_name(i) for i in q1_idx],
                "quorum_2_for_block_B": [_name(i) for i in q2_idx],
                "intersection_replicas": [_name(i) for i in sorted(inter_set)],
                "honest_in_intersection": [],
                "honest_overlap_count": 0,
                "witness_verified": True,
            }
        else:
            split_brain_witness = {
                "byzantine_count": len(b_indices),
                "quorum_1_size": len(q1_set),
                "quorum_2_size": len(q2_set),
                "intersection_size": len(inter_set),
                "honest_overlap_count": 0,
                "witness_verified": True,
                "note": f"Replica lists elided for n={n} > {_MAX_BFT_WITNESS_LIST}",
            }

    liveness_stall_witness: dict[str, Any] | None = None
    if liveness_violation:
        if n <= _MAX_BFT_WITNESS_LIST:
            liveness_stall_witness = {
                "silent_byzantine_replicas": [_name(i) for i in range(f)],
                "remaining_honest_replicas": [_name(i) for i in range(f, n)],
                "remaining_honest_count": honest_count,
                "required_quorum_size": max_q,
                "shortfall": max_q - honest_count,
                "witness_verified": honest_count < max_q,
            }
        else:
            liveness_stall_witness = {
                "silent_byzantine_count": f,
                "remaining_honest_count": honest_count,
                "required_quorum_size": max_q,
                "shortfall": max_q - honest_count,
                "witness_verified": honest_count < max_q,
            }

    verdict = (
        "SAFE_AND_LIVE"
        if (safety_holds and liveness_holds)
        else (
            "SAFETY_AND_LIVENESS_VIOLATION"
            if (split_brain_violation and liveness_violation)
            else ("SPLIT_BRAIN_SAFETY_VIOLATION" if split_brain_violation else "LIVENESS_VIOLATION")
        )
    )

    return {
        "n": n,
        "f": f,
        "q_size": q1,
        "q2_size": q_b,
        "honest_replica_count": honest_count,
        "meets_3f_plus_1": meets_3f_plus_1,
        "min_quorum_intersection": min_quorum_intersection,
        "signed_honest_overlap": safety_margin,
        "min_honest_overlap": min_honest_overlap,
        "safety_holds": safety_holds,
        "split_brain_violation": split_brain_violation,
        "liveness_holds": liveness_holds,
        "liveness_violation": liveness_violation,
        "liveness_margin": liveness_margin,
        "safe_and_live": safety_holds and liveness_holds,
        "verdict": verdict,
        "bounds": {
            "min_safe_symmetric_quorum": min_safe_quorum_size,
            "max_live_quorum": max_live_quorum_size,
            "feasible_safe_and_live_quorum_exists": feasible_safe_and_live_quorum_exists,
            "max_tolerable_f_safe_and_live": max_tolerable_f_safe_and_live,
            "max_f_safe_for_given_q": max_f_safe_for_given_q,
            "max_f_live_for_given_q": max_f_live_for_given_q,
        },
        "split_brain_witness": split_brain_witness,
        "liveness_stall_witness": liveness_stall_witness,
    }


def _solve_quorum_safety(params: dict[str, Any]) -> dict[str, Any]:
    n = _as_pos_int(params["n"], "n", _MAX_BFT_REPLICAS)
    f = _as_nonneg_int(params["f"], "f", n)
    if "q_size" in params:
        q1 = _as_pos_int(params["q_size"], "q_size", n)
    elif "quorum_size" in params:
        q1 = _as_pos_int(params["quorum_size"], "quorum_size", n)
    elif "q" in params:
        q1 = _as_pos_int(params["q"], "q", n)
    else:
        q1 = min(n, (n + f) // 2 + 1)

    q2 = (
        _as_pos_int(params["q2_size"], "q2_size", n)
        if "q2_size" in params
        else (_as_pos_int(params["q2"], "q2", n) if "q2" in params else None)
    )

    analysis = _analyze_bft_quorum(n, f, q1, q2=q2)

    weighted_analysis: dict[str, Any] | None = None
    if "replica_weights" in params:
        raw_w = params["replica_weights"]
        if not isinstance(raw_w, list) or len(raw_w) != n:
            raise ValueError(f"'replica_weights' must be a list of length n={n}")
        weights = [_as_pos_int(w, f"replica_weights[{i}]") for i, w in enumerate(raw_w)]
        total_w = sum(weights)
        f_stake = _as_nonneg_int(
            params.get("byzantine_stake", (total_w - 1) // 3), "byzantine_stake", total_w
        )
        q_stake = _as_pos_int(
            params.get("quorum_stake", (total_w + f_stake) // 2 + 1), "quorum_stake", total_w
        )
        w_safety = (2 * q_stake - total_w) > f_stake
        w_liveness = (total_w - f_stake) >= q_stake
        weighted_analysis = {
            "total_stake": total_w,
            "byzantine_stake": f_stake,
            "quorum_stake": q_stake,
            "meets_3f_plus_1_stake": total_w >= 3 * f_stake + 1,
            "min_honest_overlap_stake": max(0, (2 * q_stake - total_w) - f_stake),
            "safety_holds": w_safety,
            "liveness_holds": w_liveness,
            "safe_and_live": w_safety and w_liveness,
        }

    out: dict[str, Any] = {
        "ok": True,
        "mode": "bft_consensus_safety_checker",
        "op": "quorum_safety",
        **analysis,
    }
    if weighted_analysis is not None:
        out["weighted_stake_analysis"] = weighted_analysis
    return out


def _normalize_phase(raw_phase: str) -> str:
    p = raw_phase.strip().lower().replace("_", "-")
    aliases = {
        "preprepare": "pre-prepare",
        "pre-prepare": "pre-prepare",
        "propose": "pre-prepare",
        "prepare": "prepare",
        "prevote": "prepare",
        "precommit": "pre-commit",
        "pre-commit": "pre-commit",
        "commit": "commit",
        "decide": "decide",
    }
    if p not in aliases:
        raise ValueError(
            f"Unknown consensus vote phase '{raw_phase}'; expected one of: "
            "pre-prepare, prepare, pre-commit, commit, decide"
        )
    return aliases[p]


def _vote_hmac_tag(key_bytes: bytes, replica: str, view: int, phase: str, digest: str, height: int | None) -> str:
    payload = f"BFT-VOTE-V1|{replica}|{view}|{phase}|{digest}|{'' if height is None else height}".encode("utf-8")
    return hmac.new(key_bytes, payload, hashlib.sha256).hexdigest()


def _solve_pbft_audit(params: dict[str, Any]) -> dict[str, Any]:
    protocol = str(params.get("protocol", "pbft")).strip().lower()
    if protocol not in ("pbft", "hotstuff", "hotstuff_chained"):
        raise ValueError(
            f"Unknown protocol '{protocol}'; expected 'pbft', 'hotstuff', or 'hotstuff_chained'"
        )

    raw_replicas = params.get("replicas")
    if raw_replicas is not None:
        if not isinstance(raw_replicas, list) or len(raw_replicas) == 0:
            raise ValueError("'replicas' must be a non-empty list of replica IDs")
        if len(raw_replicas) > _MAX_BFT_REPLICAS:
            raise ValueError(f"Replica count {len(raw_replicas)} exceeds cap {_MAX_BFT_REPLICAS}")
        replicas = [str(r) for r in raw_replicas]
        if len(set(replicas)) != len(replicas):
            raise ValueError("'replicas' contains duplicate replica IDs")
        n = len(replicas)
        if "n" in params and _as_pos_int(params["n"], "n", _MAX_BFT_REPLICAS) != n:
            raise ValueError(f"Provided n={params['n']} mismatches len(replicas)={n}")
    else:
        n = _as_pos_int(params.get("n", 4), "n", _MAX_BFT_REPLICAS)
        replicas = [f"R{i}" for i in range(n)]

    replica_set = set(replicas)
    f = _as_nonneg_int(params.get("f", (n - 1) // 3), "f", n)
    if "q_size" in params:
        q_size = _as_pos_int(params["q_size"], "q_size", n)
    elif "quorum_size" in params:
        q_size = _as_pos_int(params["quorum_size"], "quorum_size", n)
    else:
        q_size = min(n, 2 * f + 1)

    quorum_math = _analyze_bft_quorum(n, f, q_size, replica_names=replicas if n <= _MAX_BFT_WITNESS_LIST else None)

    raw_votes = params.get("votes", [])
    if not isinstance(raw_votes, list):
        raise ValueError("'votes' must be a list of vote records")
    if len(raw_votes) > _MAX_BFT_VOTES:
        raise ValueError(f"Vote count {len(raw_votes)} exceeds cap {_MAX_BFT_VOTES}")

    # Optional deterministic HMAC-SHA256 signature verification
    replica_keys: dict[str, bytes] | None = None
    if "replica_keys" in params and params["replica_keys"] is not None:
        if not isinstance(params["replica_keys"], dict):
            raise ValueError("'replica_keys' must be a dict mapping replica_id -> secret string")
        replica_keys = {
            str(k): _as_bounded_bytes(v, f"replica_keys[{k}]", 1024)
            for k, v in params["replica_keys"].items()
        }

    invalid_voter_votes: list[dict[str, Any]] = []
    invalid_signature_votes: list[dict[str, Any]] = []
    duplicate_retransmissions: list[dict[str, Any]] = []

    # Track unique valid votes: (replica, view, height, phase, digest)
    seen_exact: set[tuple[str, int, int | None, str, str]] = set()
    # Equivocation map: (replica, view, height, phase) -> dict[digest -> first_vote_index]
    voter_slot_digests: dict[tuple[str, int, int | None, str], dict[str, int]] = defaultdict(dict)
    # Quorum aggregation: (view, height, phase, digest) -> set[replica]
    qc_voters: dict[tuple[int, int | None, str, str], set[str]] = defaultdict(set)
    # Track optional parent linkage for HotStuff chained finality
    block_parents: dict[str, str] = {}

    if isinstance(params.get("blocks"), list):
        for blk in params["blocks"]:
            if isinstance(blk, dict) and "digest" in blk and "parent_digest" in blk:
                block_parents[str(blk["digest"])] = str(blk["parent_digest"])

    valid_unique_vote_count = 0
    for idx, v in enumerate(raw_votes):
        if not isinstance(v, dict):
            raise ValueError(f"votes[{idx}] must be a dict")
        replica = str(v.get("replica", v.get("replica_id", v.get("voter", v.get("node", ""))))).strip()
        if not replica:
            raise ValueError(f"votes[{idx}] missing replica identifier")
        view = _as_nonneg_int(v.get("view", v.get("round", 0)), f"votes[{idx}].view")
        height = _as_nonneg_int(v["height"], f"votes[{idx}].height") if "height" in v and v["height"] is not None else None
        raw_phase = str(v.get("phase", v.get("step", v.get("type", "")))).strip()
        if not raw_phase:
            raise ValueError(f"votes[{idx}] missing 'phase'")
        phase = _normalize_phase(raw_phase)
        digest = str(v.get("digest", v.get("block_hash", v.get("block_id", v.get("value", ""))))).strip()
        if not digest:
            raise ValueError(f"votes[{idx}] missing 'digest'")
        if "parent_digest" in v and v["parent_digest"] is not None:
            block_parents[digest] = str(v["parent_digest"])

        if replica not in replica_set:
            invalid_voter_votes.append({
                "vote_index": idx,
                "replica": replica,
                "view": view,
                "phase": phase,
                "digest": digest,
                "reason": "unknown_replica_not_in_validator_set",
            })
            continue

        if replica_keys is not None:
            sig = str(v.get("signature", v.get("mac", ""))).strip()
            key_b = replica_keys.get(replica)
            expected_sig = _vote_hmac_tag(key_b, replica, view, phase, digest, height) if key_b is not None else None
            if expected_sig is None or not hmac.compare_digest(sig, expected_sig):
                invalid_signature_votes.append({
                    "vote_index": idx,
                    "replica": replica,
                    "view": view,
                    "phase": phase,
                    "digest": digest,
                    "reason": "invalid_or_missing_vote_signature",
                })
                continue

        exact_key = (replica, view, height, phase, digest)
        if exact_key in seen_exact:
            duplicate_retransmissions.append({
                "vote_index": idx,
                "replica": replica,
                "view": view,
                "height": height,
                "phase": phase,
                "digest": digest,
            })
            continue

        seen_exact.add(exact_key)
        valid_unique_vote_count += 1
        slot_key = (replica, view, height, phase)
        if digest not in voter_slot_digests[slot_key]:
            voter_slot_digests[slot_key][digest] = idx
        qc_voters[(view, height, phase, digest)].add(replica)

    # 1. Detect Byzantine Double-Vote Equivocation
    equivocations: list[dict[str, Any]] = []
    equivocating_replicas: set[str] = set()
    for (replica, view, height, phase), digest_map in sorted(
        voter_slot_digests.items(), key=lambda kv: (kv[0][1], kv[0][2] or -1, kv[0][3], kv[0][0])
    ):
        if len(digest_map) > 1:
            equivocating_replicas.add(replica)
            equivocations.append({
                "replica": replica,
                "view": view,
                "height": height,
                "phase": phase,
                "conflicting_digests": sorted(digest_map.keys()),
                "vote_indices": sorted(digest_map.values()),
            })

    byzantine_bound_exceeded = len(equivocating_replicas) > f

    # 2. Compute Quorum Certificates per (view, height, phase, digest)
    quorum_certificates: list[dict[str, Any]] = []
    qcs_by_slot: dict[tuple[int, int | None, str], list[str]] = defaultdict(list)
    phase_qc_lookup: dict[tuple[int, int | None, str, str], dict[str, Any]] = {}

    for (view, height, phase, digest), voters in sorted(
        qc_voters.items(), key=lambda kv: (kv[0][0], kv[0][1] or -1, kv[0][2], kv[0][3])
    ):
        honest_voters = voters - equivocating_replicas
        qc_reached = len(voters) >= q_size
        honest_qc_reached = len(honest_voters) >= q_size
        entry = {
            "view": view,
            "height": height,
            "phase": phase,
            "digest": digest,
            "vote_count": len(voters),
            "honest_vote_count": len(honest_voters),
            "quorum_threshold": q_size,
            "quorum_reached": qc_reached,
            "honest_only_quorum_reached": honest_qc_reached,
            "voters": sorted(voters),
            "equivocating_voters_included": sorted(voters & equivocating_replicas),
        }
        phase_qc_lookup[(view, height, phase, digest)] = entry
        if qc_reached:
            quorum_certificates.append(entry)
            qcs_by_slot[(view, height, phase)].append(digest)

    conflicting_qcs: list[dict[str, Any]] = []
    for (view, height, phase), digests in sorted(
        qcs_by_slot.items(), key=lambda kv: (kv[0][0], kv[0][1] or -1, kv[0][2])
    ):
        if len(digests) > 1:
            conflicting_qcs.append({
                "view": view,
                "height": height,
                "phase": phase,
                "conflicting_digests": sorted(digests),
            })

    # 3. Compute Exact Commit Finality
    candidate_blocks: set[tuple[int, int | None, str]] = {
        (view, height, digest) for (view, height, _phase, digest) in qc_voters.keys()
    }
    block_statuses: list[dict[str, Any]] = []
    finalized_commits: list[dict[str, Any]] = []

    if protocol == "hotstuff_chained":
        # HotStuff 3-chain finality rule:
        # Three consecutive QCs on B1 <- B2 <- B3 with views v1, v1+1, v1+2 directly commit B1!
        # Any phase ('prepare' or 'commit') with QC counts as a block QC.
        qc_by_digest: dict[str, dict[str, Any]] = {}
        for qc in quorum_certificates:
            d = qc["digest"]
            if d not in qc_by_digest or qc["view"] < qc_by_digest[d]["view"]:
                qc_by_digest[d] = qc

        for b3_digest, qc3 in sorted(qc_by_digest.items(), key=lambda kv: (kv[1]["view"], kv[0])):
            b2_digest = block_parents.get(b3_digest)
            if not b2_digest or b2_digest not in qc_by_digest:
                continue
            qc2 = qc_by_digest[b2_digest]
            b1_digest = block_parents.get(b2_digest)
            if not b1_digest or b1_digest not in qc_by_digest:
                continue
            qc1 = qc_by_digest[b1_digest]
            consecutive_views = (qc2["view"] == qc1["view"] + 1) and (qc3["view"] == qc2["view"] + 1)
            if consecutive_views:
                finalized_commits.append({
                    "digest": b1_digest,
                    "view": qc1["view"],
                    "height": qc1["height"],
                    "rule": "hotstuff_3_chain",
                    "chain": [
                        {"digest": b1_digest, "view": qc1["view"]},
                        {"digest": b2_digest, "view": qc2["view"]},
                        {"digest": b3_digest, "view": qc3["view"]},
                    ],
                })
        for view, height, digest in sorted(candidate_blocks, key=lambda x: (x[0], x[1] or -1, x[2])):
            has_qc = digest in qc_by_digest and qc_by_digest[digest]["view"] == view
            is_fin = any(fc["digest"] == digest and fc["view"] == view for fc in finalized_commits)
            block_statuses.append({
                "view": view,
                "height": height,
                "digest": digest,
                "parent_digest": block_parents.get(digest),
                "has_qc": has_qc,
                "committed_final": is_fin,
            })
    else:
        required_phases = ("prepare", "commit") if protocol == "pbft" else ("prepare", "pre-commit", "commit")
        for view, height, digest in sorted(candidate_blocks, key=lambda x: (x[0], x[1] or -1, x[2])):
            phase_status: dict[str, bool] = {}
            phase_counts: dict[str, int] = {}
            for ph in required_phases:
                rec = phase_qc_lookup.get((view, height, ph, digest))
                phase_status[ph] = bool(rec and rec["quorum_reached"])
                phase_counts[ph] = int(rec["vote_count"]) if rec else 0
            qc_finalized = all(phase_status.values())
            status_entry = {
                "view": view,
                "height": height,
                "digest": digest,
                "phase_quorums": phase_status,
                "phase_vote_counts": phase_counts,
                "prepare_qc": phase_status["prepare"],
                "commit_qc": phase_status["commit"],
                "committed_final": qc_finalized,
            }
            if protocol == "hotstuff":
                status_entry["pre_commit_qc"] = phase_status["pre-commit"]
            block_statuses.append(status_entry)
            if qc_finalized:
                finalized_commits.append({
                    "view": view,
                    "height": height,
                    "digest": digest,
                    "rule": f"{protocol}_quorum_finality",
                })

    # Detect conflicting finalized commits at the same height (or globally when height is None)
    finalized_by_height: dict[int | None, set[str]] = defaultdict(set)
    for fc in finalized_commits:
        finalized_by_height[fc["height"]].add(fc["digest"])
    conflicting_finality: list[dict[str, Any]] = [
        {"height": h, "conflicting_finalized_digests": sorted(ds)}
        for h, ds in sorted(finalized_by_height.items(), key=lambda kv: -1 if kv[0] is None else kv[0])
        if len(ds) > 1
    ]

    safety_violation_observed = len(conflicting_finality) > 0 or len(conflicting_qcs) > 0
    protocol_safe_overall = (
        quorum_math["safety_holds"]
        and (not byzantine_bound_exceeded)
        and (not safety_violation_observed)
    )

    return {
        "ok": True,
        "mode": "bft_consensus_safety_checker",
        "op": "pbft_audit",
        "protocol": protocol,
        "quorum_math": quorum_math,
        "vote_summary": {
            "total_votes_submitted": len(raw_votes),
            "valid_unique_votes": valid_unique_vote_count,
            "duplicate_retransmissions": len(duplicate_retransmissions),
            "invalid_voter_count": len(invalid_voter_votes),
            "invalid_signature_count": len(invalid_signature_votes),
        },
        "equivocation_detected": len(equivocations) > 0,
        "equivocation_count": len(equivocations),
        "equivocating_replicas": sorted(equivocating_replicas),
        "byzantine_bound_exceeded": byzantine_bound_exceeded,
        "equivocations": equivocations,
        "quorum_certificates": quorum_certificates,
        "conflicting_qcs": conflicting_qcs,
        "block_statuses": block_statuses,
        "finalized_commits": finalized_commits,
        "conflicting_finality": conflicting_finality,
        "safety_violation_observed": safety_violation_observed,
        "protocol_safe_overall": protocol_safe_overall,
        "invalid_voter_votes": invalid_voter_votes,
        "invalid_signature_votes": invalid_signature_votes,
    }


def solve_bft_consensus_safety_checker(params: dict[str, Any]) -> dict[str, Any]:
    """Mode 3 dispatcher: Byzantine Quorum Intersection Safety & PBFT/HotStuff Vote Auditor."""
    op = str(params.get("op", "auto")).strip().lower()
    if op == "auto":
        op = "pbft_audit" if "votes" in params else "quorum_safety"
    if op in ("quorum_safety", "quorum", "bft_quorum", "quorum_intersection"):
        return _solve_quorum_safety(params)
    if op in ("pbft_audit", "pbft", "hotstuff_audit", "hotstuff", "vote_certificate_audit", "equivocation_audit"):
        if op in ("hotstuff", "hotstuff_audit") and "protocol" not in params:
            params = {**params, "protocol": "hotstuff"}
        return _solve_pbft_audit(params)
    return {
        "ok": False,
        "error": (
            f"Unknown bft_consensus_safety_checker op '{op}'; expected one of: "
            "quorum_safety, pbft_audit"
        ),
    }


# ===========================================================================
# Unified Dispatchers (matching Tools #13-#27 contracts)
# ===========================================================================
def tool_crypto_zk_consensus_oracle(mode: str, params: dict[str, Any]) -> dict[str, Any]:
    """Direct mode/params dispatcher returning strictly finite JSON-safe results."""
    try:
        if not isinstance(params, dict):
            return {"ok": False, "error": "params must be a dictionary"}
        m = str(mode or "").strip().lower()
        if m == "zk_schnorr_pedersen_merkle":
            return _to_json_safe(solve_zk_schnorr_pedersen_merkle(params))
        if m == "pqc_lattice_ntt_lwe":
            return _to_json_safe(solve_pqc_lattice_ntt_lwe(params))
        if m == "bft_consensus_safety_checker":
            return _to_json_safe(solve_bft_consensus_safety_checker(params))
        return {
            "ok": False,
            "error": (
                f"Unknown crypto_zk_consensus_oracle mode '{mode}'; expected one of: "
                "zk_schnorr_pedersen_merkle, pqc_lattice_ntt_lwe, bft_consensus_safety_checker"
            ),
        }
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


def run_crypto_zk_consensus_oracle(args: dict[str, Any] | str) -> dict[str, Any]:
    """OpenAI tool-call dispatcher accepting {'mode': ..., 'params': ...}, flat dict, or JSON string."""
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

        return tool_crypto_zk_consensus_oracle(mode, params)
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
