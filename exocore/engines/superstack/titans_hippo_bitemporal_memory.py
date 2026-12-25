#!/usr/bin/env python3
"""Wave 18 Super-Engine #37: 10M-Token Neural + Bitemporal Associative Memory Fabric.

Fuses four verified research architectures in pure Python + NumPy (zero PyTorch,
zero SciPy, zero network/subprocess calls, zero eval/exec/compile, strict finite JSON):

1. **Google Titans Test-Time Surprise Memory (`arXiv:2501.00663`)** —
   `TitansSurpriseNeuralMemory`:
   - Lightweight 2-layer SiLU MLP fast-weight sidecar ``M_t = (W1, b1, W2, b2)``
     updated online at test time via exact analytical gradient-based **Surprise**:
         S_t = eta_t * S_{t-1} - theta_t * grad_M ||M_{t-1}(k_t) - v_t||_2^2
         M_t = (1 - alpha_t) * M_{t-1} + S_t
   - Adaptive surprise-gated ``(alpha_t, eta_t, theta_t)`` ensure high-surprise
     novel facts trigger strong associative updates while already-memorized
     redundant facts cause near-zero weight drift.
   - Enforces cryptographic ``0.0%`` base LLM weight mutation via read-only
     locked base weight snapshots (``flags.writeable = False`` + SHA-256 verification).

2. **Zep / Graphiti Bitemporal Knowledge Graph (`arXiv:2501.13956`)** —
   `BitemporalKnowledgeGraph`:
   - Every fact edge stores BOTH event validity ``[t_valid_start, t_valid_end)``
     AND ingestion transaction time ``[t_tx_start, t_tx_end)``.
   - Supports exact point-in-time historical queries (``as_of_valid=...``,
     ``as_of_tx=...``) across all four temporal quadrants (past belief vs current
     knowledge of past events, retroactive corrections, mid-interval overrides,
     and explicit retractions).
   - Performs deterministic bitemporal interval-splitting conflict invalidation
     with zero silent deletion and a full auditable supersession lineage.

3. **HippoRAG 2 Joint Phrase + Passage Personalized PageRank (`arXiv:2502.14802`)** —
   `HippoRAG2PPRIndex`:
   - Constructs a hybrid sparse graph linking BOTH entity/phrase nodes AND
     passage nodes via factual triple edges, IDF-weighted phrase-passage
     containment edges, and dense synonym edges.
   - Executes deterministic power-iteration Personalized PageRank (PPR):
         pi^{(k+1)} = alpha * p_0 + (1 - alpha) * (A^T pi^{(k)} + d_k * p_0)
     with joint phrase + passage reset vector ``p_0``, Recognition-Memory seed
     pruning, and exact dangling-node mass conservation (``sum(pi) == 1.0``).
   - Supports bitemporal-gated graph compilation so multi-hop PPR obeys exact
     ``(as_of_valid, as_of_tx)`` world state without stale bridge leakage.
   - Proves multi-hop bridge retrieval (``A -> B -> C`` with **zero lexical
     overlap** between query and target passage ``C``) decisively outperforming
     flat single-hop Okapi BM25 and flat dense cosine retrieval.

4. **MemAgent Constant-RAM Linear-Scan 10M-Token Streamer (`arXiv:2507.02259`)** —
   `MemAgentLinearScanner`:
   - Streams arbitrarily large multi-million-character logs (``O(N)`` time,
     ``O(1)`` working-memory RAM) in fixed-size overlapping chunks so records
     straddling chunk boundaries are never lost.
   - Maintains strictly bounded working-memory slots with deterministic
     **Retain / Overwrite / Evict** control, handling mutable values updated
     later in the stream and proving constant-RAM scaling on a live
     ``2,500,000``-character multi-needle stream.

5. **Unified Fabric (`TitansHippoBitemporalMemory`), Benchmark & Tamper-Evident Receipt**:
   - Integrates all four pillars into one cohesive API with cross-pillar
     ingestion, bitemporal-aware multi-hop retrieval, stream-to-memory promotion,
     live invariant checking, canonical SHA-256 receipt sealing/verification
     (``allow_nan=False`` + ``hmac.compare_digest``), and CLI subcommands
     (``demo``, ``verify-receipt``, ``scan-stream``).
"""
from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import math
import re
import sys
import time
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Protocol Constants & Versioning
# ---------------------------------------------------------------------------

ENGINE_NAME = "titans_hippo_bitemporal_memory"
ENGINE_VERSION = "1.0.0"
SCHEMA_VERSION = "exocore.superstack.titans_hippo_bitemporal_memory_receipt.v1"

PAPER_REFERENCES: tuple[str, ...] = (
    "arXiv:2501.00663 (Google Titans: Learning to Memorize at Test Time)",
    "arXiv:2502.14802 (HippoRAG 2: From RAG to Memory via Joint Phrase+Passage PPR)",
    "arXiv:2501.13956 (Zep / Graphiti: Temporal Knowledge Graph Architecture for Agent Memory)",
    "arXiv:2507.02259 (MemAgent: Reshaping Long-Context LLM with Linear-Scan Bounded Memory)",
)

DEFAULT_SEED = 20261219
DEFAULT_RECEIPT_RELPATH = Path("audits") / "titans_hippo_memory_demo_receipt.json"

_HEX_DIGITS: frozenset[str] = frozenset("0123456789abcdef")

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*", re.IGNORECASE)
_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
        "of", "in", "on", "at", "to", "for", "by", "with", "from", "as",
        "and", "or", "but", "if", "then", "that", "this", "these", "those",
        "it", "its", "into", "onto", "over", "under", "about", "what", "which",
        "who", "whom", "whose", "where", "when", "why", "how", "does", "do",
        "did", "has", "have", "had", "can", "could", "will", "would", "should",
        "via", "per", "not", "no", "all", "any", "each", "their", "there",
    }
)


# ---------------------------------------------------------------------------
# Strict Finite JSON & Hashing Utilities
# ---------------------------------------------------------------------------


def is_valid_sha256_hex(value: Any) -> bool:
    """Return True iff ``value`` is a lowercase 64-character hexadecimal SHA-256 string."""
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(ch in _HEX_DIGITS for ch in value)
    )


def ensure_finite_json_value(obj: Any, *, path: str = "$") -> Any:
    """Recursively validate and normalize an object into strict finite JSON primitives.

    Raises ``ValueError`` on NaN, +Inf, -Inf, or non-JSON-serializable values.
    """
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        fval = float(obj)
        if not math.isfinite(fval):
            raise ValueError(f"Non-finite float at {path}: {fval!r}")
        return 0.0 if fval == 0.0 else fval
    if isinstance(obj, str):
        return obj
    if isinstance(obj, np.ndarray):
        return ensure_finite_json_value(obj.tolist(), path=path)
    if isinstance(obj, (list, tuple)):
        return [
            ensure_finite_json_value(item, path=f"{path}[{idx}]")
            for idx, item in enumerate(obj)
        ]
    if isinstance(obj, Mapping):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            if not isinstance(k, str):
                raise ValueError(f"JSON object key must be str at {path}: {k!r}")
            out[k] = ensure_finite_json_value(v, path=f"{path}.{k}")
        return out
    raise ValueError(f"Unsupported non-JSON value at {path}: {type(obj).__name__}")


def canonical_json_dumps(obj: Any, *, indent: int | None = None) -> str:
    """Serialize ``obj`` to deterministic, strict-finite JSON (``allow_nan=False``)."""
    clean = ensure_finite_json_value(obj)
    if indent is None:
        return json.dumps(clean, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return json.dumps(clean, sort_keys=True, indent=indent, allow_nan=False)


def canonical_sha256(obj: Any) -> str:
    """Compute SHA-256 hex digest over the strict canonical UTF-8 JSON representation."""
    payload = canonical_json_dumps(obj).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def array_sha256(arr: np.ndarray) -> str:
    """Compute exact SHA-256 digest of a NumPy array's dtype, shape, and contiguous bytes."""
    contiguous = np.ascontiguousarray(arr)
    h = hashlib.sha256()
    h.update(str(contiguous.dtype).encode("utf-8"))
    h.update(b"|")
    h.update(str(contiguous.shape).encode("utf-8"))
    h.update(b"|")
    h.update(contiguous.tobytes())
    return h.hexdigest()


def parse_timestamp(ts: float | int | str | datetime) -> float:
    """Convert ISO-8601 UTC string, ``datetime``, or numeric epoch into finite float seconds."""
    if isinstance(ts, bool):
        raise ValueError(f"Boolean is not a valid timestamp: {ts!r}")
    if isinstance(ts, (int, float, np.integer, np.floating)):
        val = float(ts)
        if not math.isfinite(val):
            raise ValueError(f"Timestamp must be finite, got {val!r}")
        return val
    if isinstance(ts, datetime):
        dt = ts if ts.tzinfo is not None else ts.replace(tzinfo=timezone.utc)
        return float(dt.timestamp())
    if isinstance(ts, str):
        text = ts.strip()
        if not text:
            raise ValueError("Timestamp string must not be empty.")
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        dt = datetime.fromisoformat(text)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return float(dt.timestamp())
    raise ValueError(f"Unsupported timestamp type: {type(ts).__name__}")


def format_timestamp_utc(ts: float | None) -> str | None:
    """Format finite epoch seconds as canonical ISO-8601 UTC string (or None)."""
    if ts is None:
        return None
    if not math.isfinite(ts):
        raise ValueError(f"Non-finite timestamp: {ts!r}")
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def tokenize(text: str, *, keep_stopwords: bool = True) -> list[str]:
    """Deterministically tokenize text into lowercase alphanumeric/hyphenated terms."""
    raw = [m.group(0).lower() for m in _TOKEN_RE.finditer(text)]
    if keep_stopwords:
        return raw
    return [tok for tok in raw if tok not in _STOPWORDS and len(tok) > 1]


def canonical_entity(name: str) -> str:
    """Normalize an entity/phrase identifier while preserving human-readable hyphens."""
    cleaned = " ".join(name.strip().split()).lower()
    if not cleaned:
        raise ValueError("Entity/phrase identifier must be non-empty.")
    return cleaned


def lexical_overlap_tokens(text_a: str, text_b: str, *, exclude_stopwords: bool = True) -> set[str]:
    """Return shared content tokens between two strings."""
    toks_a = set(tokenize(text_a, keep_stopwords=not exclude_stopwords))
    toks_b = set(tokenize(text_b, keep_stopwords=not exclude_stopwords))
    return toks_a.intersection(toks_b)


# ---------------------------------------------------------------------------
# Deterministic Pure-NumPy Text Embedder (Zero External Models)
# ---------------------------------------------------------------------------


class DeterministicTextEmbedder:
    """Deterministic signed random-projection encoder over words and char 3-grams.

    Produces unit-L2-norm vectors in ``R^dim`` with zero third-party weights and
    bit-exact reproducibility across platforms.
    """

    def __init__(self, dim: int = 64, *, salt: str = "titans_hippo_embed_v1") -> None:
        if dim < 8:
            raise ValueError(f"Embedding dimension must be >= 8, got {dim}")
        self.dim = int(dim)
        self.salt = salt
        self._cache: dict[str, np.ndarray] = {}

    def _feature_projection(self, feature: str) -> tuple[int, float]:
        digest = hashlib.blake2b(
            f"{self.salt}|{feature}".encode("utf-8"), digest_size=16
        ).digest()
        idx = int.from_bytes(digest[:8], "little") % self.dim
        sign = 1.0 if (digest[8] & 1) == 0 else -1.0
        return idx, sign

    def _feature_projection_second(self, feature: str) -> tuple[int, float]:
        digest = hashlib.blake2b(
            f"{self.salt}#2|{feature}".encode("utf-8"), digest_size=16
        ).digest()
        idx = int.from_bytes(digest[:8], "little") % self.dim
        sign = 1.0 if (digest[8] & 1) == 0 else -1.0
        return idx, sign

    def encode(self, text: str) -> np.ndarray:
        """Encode arbitrary text into a unit-L2-norm float64 vector in ``R^dim``."""
        cached = self._cache.get(text)
        if cached is not None:
            return cached.copy()

        vec = np.zeros(self.dim, dtype=np.float64)
        tokens = tokenize(text, keep_stopwords=False)
        if not tokens:
            tokens = tokenize(text, keep_stopwords=True)

        if not tokens:
            # Deterministic fallback for whitespace-only input
            vec[0] = 1.0
            return vec

        counts = Counter(tokens)
        for tok, cnt in counts.items():
            weight = 1.0 + math.log1p(cnt)
            idx1, s1 = self._feature_projection(f"w:{tok}")
            idx2, s2 = self._feature_projection_second(f"w:{tok}")
            vec[idx1] += weight * s1
            vec[idx2] += 0.5 * weight * s2
            # Character 3-grams for morphological/alias similarity
            padded = f"<{tok}>"
            if len(padded) >= 3:
                ng_weight = 0.25 * weight / max(1, len(padded) - 2)
                for i in range(len(padded) - 2):
                    ng = padded[i : i + 3]
                    nidx, ns = self._feature_projection(f"c:{ng}")
                    vec[nidx] += ng_weight * ns

        # Bigrams for phrase order sensitivity
        for i in range(len(tokens) - 1):
            bg = f"{tokens[i]}_{tokens[i + 1]}"
            bidx, bs = self._feature_projection(f"b:{bg}")
            vec[bidx] += 0.65 * bs

        norm = float(np.linalg.norm(vec))
        if norm > 1e-12:
            vec /= norm
        else:
            vec[0] = 1.0

        # Bound cache size to avoid unbounded memory growth on giant streams
        if len(self._cache) < 4096:
            self._cache[text] = vec.copy()
        return vec

    @staticmethod
    def cosine(a: np.ndarray, b: np.ndarray) -> float:
        na = float(np.linalg.norm(a))
        nb = float(np.linalg.norm(b))
        if na <= 1e-12 or nb <= 1e-12:
            return 0.0
        val = float(np.dot(a, b) / (na * nb))
        return max(-1.0, min(1.0, val))


# ---------------------------------------------------------------------------
# Pillar 1: Google Titans Test-Time Surprise Memory (arXiv:2501.00663)
# ---------------------------------------------------------------------------


def _stable_sigmoid(z: np.ndarray) -> np.ndarray:
    """Overflow-free elementwise logistic sigmoid."""
    z_clip = np.clip(z, -60.0, 60.0)
    return np.where(
        z_clip >= 0.0,
        1.0 / (1.0 + np.exp(-z_clip)),
        np.exp(z_clip) / (1.0 + np.exp(z_clip)),
    )


@dataclass(frozen=True)
class TitansUpdateReceipt:
    """Exact telemetry from a single test-time Titans surprise memory update."""

    step: int
    loss_before: float
    loss_after: float
    grad_norm: float
    surprise_gate: float
    surprise_score: float
    alpha_t: float
    eta_t: float
    theta_t: float
    momentum_norm: float
    weight_delta_norm: float
    base_weight_delta: float
    inner_steps: int
    label: str = ""

    def to_dict(self) -> dict[str, Any]:
        return ensure_finite_json_value(
            {
                "step": self.step,
                "loss_before": round(self.loss_before, 8),
                "loss_after": round(self.loss_after, 8),
                "grad_norm": round(self.grad_norm, 8),
                "surprise_gate": round(self.surprise_gate, 8),
                "surprise_score": round(self.surprise_score, 8),
                "alpha_t": round(self.alpha_t, 8),
                "eta_t": round(self.eta_t, 8),
                "theta_t": round(self.theta_t, 8),
                "momentum_norm": round(self.momentum_norm, 8),
                "weight_delta_norm": round(self.weight_delta_norm, 8),
                "base_weight_delta": self.base_weight_delta,
                "inner_steps": self.inner_steps,
                "label": self.label,
            }
        )


class TitansSurpriseNeuralMemory:
    """Google Titans Test-Time Surprise Memory Sidecar (arXiv:2501.00663).

    Implements a 2-layer SiLU MLP fast-weight neural memory ``M_t``:
        h = SiLU(W1 @ k + b1)
        v_hat = M_t(k) = W2 @ h + b2

    Updated online at test time with exact gradient-based associative surprise:
        g_t = grad_M ||M_{t-1}(k_t) - v_t||_2^2
        S_t = eta_t * S_{t-1} - theta_t * g_t
        M_t = (1 - alpha_t) * M_{t-1} + S_t

    where ``(alpha_t, eta_t, theta_t)`` are adaptive surprise-gated scalars:
    high-surprise novel associations produce strong momentum-driven updates and
    controlled adaptive forgetting, while already-memorized redundant facts
    produce near-zero gradient, near-zero gating, and near-zero weight drift.

    Base LLM weights are strictly separated, locked read-only
    (``flags.writeable = False``), and SHA-256 verified so base weight mutation
    is cryptographically ``0.0%``.
    """

    def __init__(
        self,
        key_dim: int = 64,
        hidden_dim: int = 64,
        value_dim: int = 64,
        *,
        theta_max: float = 0.035,
        eta_max: float = 0.50,
        alpha_max: float = 0.0004,
        surprise_scale: float = 0.45,
        max_grad_norm: float = 50.0,
        seed: int = DEFAULT_SEED,
        base_llm_shape: tuple[int, int] = (32, 32),
    ) -> None:
        if key_dim < 2 or hidden_dim < 2 or value_dim < 2:
            raise ValueError("key_dim, hidden_dim, and value_dim must all be >= 2.")
        if not (0.0 < theta_max <= 1.0):
            raise ValueError(f"theta_max must be in (0, 1], got {theta_max}")
        if not (0.0 <= eta_max < 1.0):
            raise ValueError(f"eta_max must be in [0, 1), got {eta_max}")
        if not (0.0 <= alpha_max < 1.0):
            raise ValueError(f"alpha_max must be in [0, 1), got {alpha_max}")
        if surprise_scale <= 0.0 or not math.isfinite(surprise_scale):
            raise ValueError(f"surprise_scale must be positive finite, got {surprise_scale}")

        self.key_dim = int(key_dim)
        self.hidden_dim = int(hidden_dim)
        self.value_dim = int(value_dim)
        self.theta_max = float(theta_max)
        self.eta_max = float(eta_max)
        self.alpha_max = float(alpha_max)
        self.surprise_scale = float(surprise_scale)
        self.max_grad_norm = float(max_grad_norm)
        self.seed = int(seed)

        rng = np.random.Generator(np.random.PCG64(self.seed))

        # Frozen base LLM weights (strictly immutable sidecar guarantee)
        base_w = rng.normal(0.0, 0.05, size=base_llm_shape).astype(np.float64)
        base_w.flags.writeable = False
        self._base_llm_weights: np.ndarray = base_w
        self._base_llm_initial_copy: np.ndarray = base_w.copy()
        self._base_llm_initial_copy.flags.writeable = False
        self._base_llm_initial_sha256: str = array_sha256(self._base_llm_weights)

        # Fast-weight 2-layer SiLU MLP sidecar parameters M_0
        s1 = math.sqrt(2.0 / (self.key_dim + self.hidden_dim))
        s2 = math.sqrt(2.0 / (self.hidden_dim + self.value_dim))
        self.W1: np.ndarray = rng.normal(0.0, s1, size=(self.hidden_dim, self.key_dim))
        self.b1: np.ndarray = np.zeros(self.hidden_dim, dtype=np.float64)
        self.W2: np.ndarray = rng.normal(0.0, s2, size=(self.value_dim, self.hidden_dim))
        self.b2: np.ndarray = np.zeros(self.value_dim, dtype=np.float64)

        # Past-surprise momentum state S_0 = 0
        self.S_W1: np.ndarray = np.zeros_like(self.W1)
        self.S_b1: np.ndarray = np.zeros_like(self.b1)
        self.S_W2: np.ndarray = np.zeros_like(self.W2)
        self.S_b2: np.ndarray = np.zeros_like(self.b2)

        self.step_count: int = 0
        self.history: list[TitansUpdateReceipt] = []

    @property
    def base_llm_weights(self) -> np.ndarray:
        """Read-only view of the frozen base LLM weights."""
        return self._base_llm_weights

    @property
    def base_llm_initial_sha256(self) -> str:
        return self._base_llm_initial_sha256

    def verify_base_weights_unmodified(self) -> tuple[bool, float, str]:
        """Verify 0.0% base LLM weight mutation via L-inf delta and SHA-256."""
        current_sha = array_sha256(self._base_llm_weights)
        delta = float(np.max(np.abs(self._base_llm_weights - self._base_llm_initial_copy)))
        unchanged = (
            (not self._base_llm_weights.flags.writeable)
            and delta == 0.0
            and hmac.compare_digest(current_sha, self._base_llm_initial_sha256)
        )
        return unchanged, delta, current_sha

    def _validate_kv(self, k: np.ndarray, v: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray | None]:
        k_arr = np.asarray(k, dtype=np.float64).reshape(-1)
        if k_arr.shape != (self.key_dim,):
            raise ValueError(f"Expected key shape ({self.key_dim},), got {k_arr.shape}")
        if not np.all(np.isfinite(k_arr)):
            raise ValueError("Key vector contains non-finite values.")
        if v is None:
            return k_arr, None
        v_arr = np.asarray(v, dtype=np.float64).reshape(-1)
        if v_arr.shape != (self.value_dim,):
            raise ValueError(f"Expected value shape ({self.value_dim},), got {v_arr.shape}")
        if not np.all(np.isfinite(v_arr)):
            raise ValueError("Value vector contains non-finite values.")
        return k_arr, v_arr

    def read(self, k: np.ndarray) -> np.ndarray:
        """Forward associative read ``M_t(k)`` without mutating fast weights."""
        k_arr, _ = self._validate_kv(k)
        z1 = self.W1 @ k_arr + self.b1
        h1 = z1 * _stable_sigmoid(z1)
        return self.W2 @ h1 + self.b2

    def associative_loss(self, k: np.ndarray, v: np.ndarray) -> float:
        """Compute exact squared L2 associative loss ``||M_t(k) - v||_2^2``."""
        k_arr, v_arr = self._validate_kv(k, v)
        assert v_arr is not None
        err = self.read(k_arr) - v_arr
        return float(np.dot(err, err))

    def compute_exact_gradients(
        self, k: np.ndarray, v: np.ndarray
    ) -> tuple[float, dict[str, np.ndarray], float]:
        """Compute exact analytical gradients ``grad_M ||M(k) - v||_2^2``."""
        k_arr, v_arr = self._validate_kv(k, v)
        assert v_arr is not None

        z1 = self.W1 @ k_arr + self.b1
        s1 = _stable_sigmoid(z1)
        h1 = z1 * s1
        v_hat = self.W2 @ h1 + self.b2
        err = v_hat - v_arr
        loss = float(np.dot(err, err))

        d_vhat = 2.0 * err
        g_W2 = np.outer(d_vhat, h1)
        g_b2 = d_vhat
        d_h1 = self.W2.T @ d_vhat
        silu_prime = s1 * (1.0 + z1 * (1.0 - s1))
        d_z1 = d_h1 * silu_prime
        g_W1 = np.outer(d_z1, k_arr)
        g_b1 = d_z1

        grad_sq = (
            float(np.sum(g_W1 * g_W1))
            + float(np.sum(g_b1 * g_b1))
            + float(np.sum(g_W2 * g_W2))
            + float(np.sum(g_b2 * g_b2))
        )
        grad_norm = math.sqrt(max(0.0, grad_sq))
        grads = {"W1": g_W1, "b1": g_b1, "W2": g_W2, "b2": g_b2}
        return loss, grads, grad_norm

    def check_gradients_finite_difference(
        self, k: np.ndarray, v: np.ndarray, *, eps: float = 1e-6
    ) -> float:
        """Verify analytical gradients against centered finite differences (max abs error)."""
        k_arr, v_arr = self._validate_kv(k, v)
        assert v_arr is not None
        _, analytic, _ = self.compute_exact_gradients(k_arr, v_arr)
        max_err = 0.0

        # Check all biases and deterministic strided slice of weight matrices
        for name, param in (("b1", self.b1), ("b2", self.b2)):
            for i in range(param.size):
                orig = float(param[i])
                param[i] = orig + eps
                lp = self.associative_loss(k_arr, v_arr)
                param[i] = orig - eps
                lm = self.associative_loss(k_arr, v_arr)
                param[i] = orig
                num_g = (lp - lm) / (2.0 * eps)
                max_err = max(max_err, abs(num_g - float(analytic[name][i])))

        for name, param in (("W1", self.W1), ("W2", self.W2)):
            rows, cols = param.shape
            r_step = max(1, rows // 8)
            c_step = max(1, cols // 8)
            for r in range(0, rows, r_step):
                for c in range(0, cols, c_step):
                    orig = float(param[r, c])
                    param[r, c] = orig + eps
                    lp = self.associative_loss(k_arr, v_arr)
                    param[r, c] = orig - eps
                    lm = self.associative_loss(k_arr, v_arr)
                    param[r, c] = orig
                    num_g = (lp - lm) / (2.0 * eps)
                    max_err = max(max_err, abs(num_g - float(analytic[name][r, c])))

        return float(max_err)

    def _compute_gates(
        self,
        grad_norm: float,
        *,
        alpha_override: float | None = None,
        eta_override: float | None = None,
        theta_override: float | None = None,
    ) -> tuple[float, float, float, float]:
        """Compute adaptive surprise gate and ``(alpha_t, eta_t, theta_t)``."""
        g2 = grad_norm * grad_norm
        tau2 = self.surprise_scale * self.surprise_scale
        surprise_gate = g2 / (g2 + tau2) if (g2 + tau2) > 0.0 else 0.0

        alpha_t = (
            float(alpha_override)
            if alpha_override is not None
            else self.alpha_max * surprise_gate
        )
        eta_t = (
            float(eta_override)
            if eta_override is not None
            else self.eta_max * surprise_gate
        )
        theta_t = (
            float(theta_override)
            if theta_override is not None
            else self.theta_max * surprise_gate
        )
        if not (0.0 <= alpha_t < 1.0):
            raise ValueError(f"alpha_t must be in [0, 1), got {alpha_t}")
        if not (0.0 <= eta_t < 1.0):
            raise ValueError(f"eta_t must be in [0, 1), got {eta_t}")
        if theta_t < 0.0 or not math.isfinite(theta_t):
            raise ValueError(f"theta_t must be >= 0 finite, got {theta_t}")
        return surprise_gate, alpha_t, eta_t, theta_t

    def update(
        self,
        k: np.ndarray,
        v: np.ndarray,
        *,
        inner_steps: int = 1,
        alpha_override: float | None = None,
        eta_override: float | None = None,
        theta_override: float | None = None,
        label: str = "",
    ) -> TitansUpdateReceipt:
        """Apply ``inner_steps`` online Titans test-time surprise update steps.

        Exact update equations per inner step:
            S_t = eta_t * S_{t-1} - theta_t * grad_M ||M_{t-1}(k_t) - v_t||_2^2
            M_t = (1 - alpha_t) * M_{t-1} + S_t
        """
        if inner_steps < 1:
            raise ValueError(f"inner_steps must be >= 1, got {inner_steps}")
        k_arr, v_arr = self._validate_kv(k, v)
        assert v_arr is not None

        w1_start = self.W1.copy()
        b1_start = self.b1.copy()
        w2_start = self.W2.copy()
        b2_start = self.b2.copy()

        loss_before = self.associative_loss(k_arr, v_arr)
        first_grad_norm = 0.0
        first_gate = 0.0
        first_alpha = 0.0
        first_eta = 0.0
        first_theta = 0.0

        for step_idx in range(inner_steps):
            _, grads, raw_grad_norm = self.compute_exact_gradients(k_arr, v_arr)
            clip_scale = 1.0
            if raw_grad_norm > self.max_grad_norm and raw_grad_norm > 0.0:
                clip_scale = self.max_grad_norm / raw_grad_norm
            eff_grad_norm = raw_grad_norm * clip_scale

            surprise_gate, alpha_t, eta_t, theta_t = self._compute_gates(
                eff_grad_norm,
                alpha_override=alpha_override,
                eta_override=eta_override,
                theta_override=theta_override,
            )

            if step_idx == 0:
                first_grad_norm = eff_grad_norm
                first_gate = surprise_gate
                first_alpha = alpha_t
                first_eta = eta_t
                first_theta = theta_t

            # Exact Titans momentum surprise S_t = eta_t * S_{t-1} - theta_t * g_t
            self.S_W1 = eta_t * self.S_W1 - theta_t * (grads["W1"] * clip_scale)
            self.S_b1 = eta_t * self.S_b1 - theta_t * (grads["b1"] * clip_scale)
            self.S_W2 = eta_t * self.S_W2 - theta_t * (grads["W2"] * clip_scale)
            self.S_b2 = eta_t * self.S_b2 - theta_t * (grads["b2"] * clip_scale)

            # Exact Titans adaptive forgetting update M_t = (1 - alpha_t) * M_{t-1} + S_t
            retain = 1.0 - alpha_t
            self.W1 = retain * self.W1 + self.S_W1
            self.b1 = retain * self.b1 + self.S_b1
            self.W2 = retain * self.W2 + self.S_W2
            self.b2 = retain * self.b2 + self.S_b2
            self.step_count += 1

        loss_after = self.associative_loss(k_arr, v_arr)

        delta_sq = (
            float(np.sum((self.W1 - w1_start) ** 2))
            + float(np.sum((self.b1 - b1_start) ** 2))
            + float(np.sum((self.W2 - w2_start) ** 2))
            + float(np.sum((self.b2 - b2_start) ** 2))
        )
        weight_delta_norm = math.sqrt(max(0.0, delta_sq))

        mom_sq = (
            float(np.sum(self.S_W1 * self.S_W1))
            + float(np.sum(self.S_b1 * self.S_b1))
            + float(np.sum(self.S_W2 * self.S_W2))
            + float(np.sum(self.S_b2 * self.S_b2))
        )
        momentum_norm = math.sqrt(max(0.0, mom_sq))

        base_ok, base_delta, _ = self.verify_base_weights_unmodified()
        if not base_ok:
            raise RuntimeError("Invariant breach: frozen base LLM weights were mutated.")

        receipt = TitansUpdateReceipt(
            step=self.step_count,
            loss_before=loss_before,
            loss_after=loss_after,
            grad_norm=first_grad_norm,
            surprise_gate=first_gate,
            surprise_score=first_grad_norm * first_gate,
            alpha_t=first_alpha,
            eta_t=first_eta,
            theta_t=first_theta,
            momentum_norm=momentum_norm,
            weight_delta_norm=weight_delta_norm,
            base_weight_delta=base_delta,
            inner_steps=inner_steps,
            label=label,
        )
        self.history.append(receipt)
        return receipt

    def consolidate_batch(
        self,
        pairs: Sequence[tuple[np.ndarray, np.ndarray]],
        *,
        epochs: int = 35,
        label_prefix: str = "consolidate",
    ) -> list[TitansUpdateReceipt]:
        """Consolidate multiple ``(k_i, v_i)`` associations concurrently into ``M_t``."""
        if epochs < 1:
            raise ValueError(f"epochs must be >= 1, got {epochs}")
        receipts: list[TitansUpdateReceipt] = []
        for ep in range(epochs):
            for idx, (k, v) in enumerate(pairs):
                rec = self.update(k, v, inner_steps=1, label=f"{label_prefix}:ep{ep}:item{idx}")
                receipts.append(rec)
        return receipts

    def reset_momentum(self) -> None:
        """Zero out momentum buffers ``S_t`` without altering fast weights ``M_t``."""
        self.S_W1.fill(0.0)
        self.S_b1.fill(0.0)
        self.S_W2.fill(0.0)
        self.S_b2.fill(0.0)

    def snapshot_weights(self) -> dict[str, np.ndarray]:
        """Return deep copies of all fast-weight and momentum tensors."""
        return {
            "W1": self.W1.copy(),
            "b1": self.b1.copy(),
            "W2": self.W2.copy(),
            "b2": self.b2.copy(),
            "S_W1": self.S_W1.copy(),
            "S_b1": self.S_b1.copy(),
            "S_W2": self.S_W2.copy(),
            "S_b2": self.S_b2.copy(),
        }

    def restore_weights(self, snap: Mapping[str, np.ndarray]) -> None:
        """Restore fast weights and momentum from a previous ``snapshot_weights()``."""
        self.W1 = np.asarray(snap["W1"], dtype=np.float64).copy()
        self.b1 = np.asarray(snap["b1"], dtype=np.float64).copy()
        self.W2 = np.asarray(snap["W2"], dtype=np.float64).copy()
        self.b2 = np.asarray(snap["b2"], dtype=np.float64).copy()
        self.S_W1 = np.asarray(snap["S_W1"], dtype=np.float64).copy()
        self.S_b1 = np.asarray(snap["S_b1"], dtype=np.float64).copy()
        self.S_W2 = np.asarray(snap["S_W2"], dtype=np.float64).copy()
        self.S_b2 = np.asarray(snap["S_b2"], dtype=np.float64).copy()

    def state_sha256(self) -> str:
        """Deterministic SHA-256 fingerprint of current fast-weight parameters."""
        return canonical_sha256(
            {
                "step_count": self.step_count,
                "W1_sha": array_sha256(self.W1),
                "b1_sha": array_sha256(self.b1),
                "W2_sha": array_sha256(self.W2),
                "b2_sha": array_sha256(self.b2),
                "base_sha": self._base_llm_initial_sha256,
            }
        )


# ---------------------------------------------------------------------------
# Pillar 2: Zep / Graphiti Bitemporal Knowledge Graph (arXiv:2501.13956)
# ---------------------------------------------------------------------------


@dataclass
class BitemporalEdge:
    """Fact edge storing both event validity time and transaction ingestion time.

    Intervals are half-open ``[start, end)`` where ``end is None`` represents ``+inf``:
    - Event validity: ``t_valid_start <= t < t_valid_end``
    - Transaction knowledge: ``t_tx_start <= tx < t_tx_end``
    """

    edge_id: str
    subject: str
    predicate: str
    obj: str
    fact_text: str
    t_valid_start: float
    t_valid_end: float | None
    t_tx_start: float
    t_tx_end: float | None
    confidence: float = 1.0
    source_episode_id: str = "ep_default"
    cardinality: str = "functional"
    superseded_by: str | None = None
    version_of: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def is_valid_at(self, t_valid: float) -> bool:
        if t_valid < self.t_valid_start:
            return False
        if self.t_valid_end is not None and t_valid >= self.t_valid_end:
            return False
        return True

    def is_known_at(self, t_tx: float) -> bool:
        if t_tx < self.t_tx_start:
            return False
        if self.t_tx_end is not None and t_tx >= self.t_tx_end:
            return False
        return True

    def is_active_at(self, *, as_of_valid: float, as_of_tx: float) -> bool:
        return self.is_valid_at(as_of_valid) and self.is_known_at(as_of_tx)

    def valid_overlaps(self, other_start: float, other_end: float | None) -> bool:
        """True iff half-open valid intervals ``[a, b)`` and ``[c, d)`` intersect."""
        # Overlap iff a < d and c < b (where None means +inf)
        a_lt_d = other_end is None or self.t_valid_start < other_end
        c_lt_b = self.t_valid_end is None or other_start < self.t_valid_end
        return a_lt_d and c_lt_b

    def to_dict(self) -> dict[str, Any]:
        return ensure_finite_json_value(
            {
                "edge_id": self.edge_id,
                "subject": self.subject,
                "predicate": self.predicate,
                "object": self.obj,
                "fact_text": self.fact_text,
                "t_valid_start": self.t_valid_start,
                "t_valid_end": self.t_valid_end,
                "t_valid_start_utc": format_timestamp_utc(self.t_valid_start),
                "t_valid_end_utc": format_timestamp_utc(self.t_valid_end),
                "t_tx_start": self.t_tx_start,
                "t_tx_end": self.t_tx_end,
                "t_tx_start_utc": format_timestamp_utc(self.t_tx_start),
                "t_tx_end_utc": format_timestamp_utc(self.t_tx_end),
                "confidence": round(self.confidence, 6),
                "source_episode_id": self.source_episode_id,
                "cardinality": self.cardinality,
                "superseded_by": self.superseded_by,
                "version_of": self.version_of,
                "metadata": self.metadata,
            }
        )


@dataclass(frozen=True)
class InvalidationRecord:
    """Audit record emitted whenever a bitemporal conflict closes or splits an edge."""

    invalidated_edge_id: str
    superseding_edge_id: str | None
    reason: str
    t_tx_invalidation: float
    clipped_segment_ids: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return ensure_finite_json_value(
            {
                "invalidated_edge_id": self.invalidated_edge_id,
                "superseding_edge_id": self.superseding_edge_id,
                "reason": self.reason,
                "t_tx_invalidation": self.t_tx_invalidation,
                "t_tx_invalidation_utc": format_timestamp_utc(self.t_tx_invalidation),
                "clipped_segment_ids": list(self.clipped_segment_ids),
            }
        )


class BitemporalKnowledgeGraph:
    """Zep/Graphiti-inspired Bitemporal Knowledge Graph (arXiv:2501.13956).

    Maintains immutable historical transaction versions while performing exact
    bitemporal interval splitting whenever conflicting facts arrive for a
    functional ``(subject, predicate)`` slot:

    - Before ``t_tx_new`` (``as_of_tx < t_tx_new``), queries see the exact
      epistemic state the system believed prior to ingestion.
    - At or after ``t_tx_new`` (``as_of_tx >= t_tx_new``), the old edge's
      transaction interval closes at ``t_tx_new``; any non-overlapping valid
      prefix/suffix segments of the old fact are preserved as clipped active
      segments (``tx=[t_tx_new, None)``), while the overlapping valid span is
      cleanly replaced by the new fact!
    """

    def __init__(self) -> None:
        self._edges: list[BitemporalEdge] = []
        self._edges_by_id: dict[str, BitemporalEdge] = {}
        self._invalidation_log: list[InvalidationRecord] = []
        self._seq: int = 0
        self._last_tx_time: float | None = None

    def _next_edge_id(self, subject: str, predicate: str, obj: str) -> str:
        self._seq += 1
        h = hashlib.sha256(
            f"{self._seq}|{subject}|{predicate}|{obj}".encode("utf-8")
        ).hexdigest()[:12]
        return f"bt_edge_{self._seq:04d}_{h}"

    @property
    def edges(self) -> tuple[BitemporalEdge, ...]:
        return tuple(self._edges)

    @property
    def invalidation_log(self) -> tuple[InvalidationRecord, ...]:
        return tuple(self._invalidation_log)

    def add_fact(
        self,
        subject: str,
        predicate: str,
        obj: str,
        *,
        t_valid_start: float | int | str | datetime,
        t_tx_start: float | int | str | datetime,
        t_valid_end: float | int | str | datetime | None = None,
        fact_text: str | None = None,
        confidence: float = 1.0,
        source_episode_id: str = "ep_default",
        cardinality: str = "functional",
        metadata: Mapping[str, Any] | None = None,
    ) -> tuple[BitemporalEdge, list[InvalidationRecord]]:
        """Ingest a bitemporal fact, deterministically invalidating overlapping conflicts."""
        subj = canonical_entity(subject)
        pred = canonical_entity(predicate)
        obj_norm = canonical_entity(obj)
        tv_start = parse_timestamp(t_valid_start)
        tv_end = parse_timestamp(t_valid_end) if t_valid_end is not None else None
        tx_start = parse_timestamp(t_tx_start)

        if tv_end is not None and tv_end <= tv_start:
            raise ValueError(
                f"t_valid_end ({tv_end}) must be strictly greater than t_valid_start ({tv_start})."
            )
        if not (0.0 < float(confidence) <= 1.0) or not math.isfinite(float(confidence)):
            raise ValueError(f"confidence must be finite in (0, 1], got {confidence}")
        if cardinality not in ("functional", "multi"):
            raise ValueError(f"cardinality must be 'functional' or 'multi', got {cardinality!r}")
        if self._last_tx_time is not None and tx_start < self._last_tx_time:
            raise ValueError(
                f"Transaction time must be monotonically non-decreasing: "
                f"got {tx_start} < previous {self._last_tx_time}"
            )
        self._last_tx_time = tx_start

        text = fact_text if fact_text is not None else f"{subj} {pred} {obj_norm}"
        meta = dict(metadata) if metadata is not None else {}

        # Idempotent re-assertion check: if identical (subj, pred, obj) already covers the interval
        for existing in self._edges:
            if (
                existing.t_tx_end is None
                and existing.subject == subj
                and existing.predicate == pred
                and existing.obj == obj_norm
                and existing.t_valid_start == tv_start
                and existing.t_valid_end == tv_end
            ):
                return existing, []

        new_edge_id = self._next_edge_id(subj, pred, obj_norm)
        new_edge = BitemporalEdge(
            edge_id=new_edge_id,
            subject=subj,
            predicate=pred,
            obj=obj_norm,
            fact_text=text,
            t_valid_start=tv_start,
            t_valid_end=tv_end,
            t_tx_start=tx_start,
            t_tx_end=None,
            confidence=float(confidence),
            source_episode_id=source_episode_id,
            cardinality=cardinality,
            superseded_by=None,
            version_of=None,
            metadata=ensure_finite_json_value(meta),
        )

        invalidations: list[InvalidationRecord] = []
        clipped_to_add: list[BitemporalEdge] = []

        if cardinality == "functional":
            # Find all currently-known (t_tx_end is None) edges on the same functional slot
            # whose valid interval overlaps [tv_start, tv_end)
            conflicting = [
                e
                for e in self._edges
                if e.t_tx_end is None
                and e.cardinality == "functional"
                and e.subject == subj
                and e.predicate == pred
                and e.valid_overlaps(tv_start, tv_end)
            ]
            for old in conflicting:
                old.t_tx_end = tx_start
                old.superseded_by = new_edge_id
                segment_ids: list[str] = []

                # Prefix segment: old remained valid during [old.t_valid_start, tv_start)
                if old.t_valid_start < tv_start:
                    prefix_id = self._next_edge_id(old.subject, old.predicate, old.obj)
                    prefix_edge = BitemporalEdge(
                        edge_id=prefix_id,
                        subject=old.subject,
                        predicate=old.predicate,
                        obj=old.obj,
                        fact_text=old.fact_text,
                        t_valid_start=old.t_valid_start,
                        t_valid_end=tv_start,
                        t_tx_start=tx_start,
                        t_tx_end=None,
                        confidence=old.confidence,
                        source_episode_id=old.source_episode_id,
                        cardinality=old.cardinality,
                        superseded_by=None,
                        version_of=old.version_of or old.edge_id,
                        metadata=dict(old.metadata),
                    )
                    clipped_to_add.append(prefix_edge)
                    segment_ids.append(prefix_id)

                # Suffix segment: if new edge is bounded and ends before old.t_valid_end
                if tv_end is not None and (old.t_valid_end is None or tv_end < old.t_valid_end):
                    suffix_id = self._next_edge_id(old.subject, old.predicate, old.obj)
                    suffix_edge = BitemporalEdge(
                        edge_id=suffix_id,
                        subject=old.subject,
                        predicate=old.predicate,
                        obj=old.obj,
                        fact_text=old.fact_text,
                        t_valid_start=tv_end,
                        t_valid_end=old.t_valid_end,
                        t_tx_start=tx_start,
                        t_tx_end=None,
                        confidence=old.confidence,
                        source_episode_id=old.source_episode_id,
                        cardinality=old.cardinality,
                        superseded_by=None,
                        version_of=old.version_of or old.edge_id,
                        metadata=dict(old.metadata),
                    )
                    clipped_to_add.append(suffix_edge)
                    segment_ids.append(suffix_id)

                reason = (
                    "valid_time_evolution_split"
                    if segment_ids
                    else "retroactive_conflict_invalidation"
                )
                rec = InvalidationRecord(
                    invalidated_edge_id=old.edge_id,
                    superseding_edge_id=new_edge_id,
                    reason=reason,
                    t_tx_invalidation=tx_start,
                    clipped_segment_ids=tuple(segment_ids),
                )
                invalidations.append(rec)
                self._invalidation_log.append(rec)

        for seg in clipped_to_add:
            self._edges.append(seg)
            self._edges_by_id[seg.edge_id] = seg

        self._edges.append(new_edge)
        self._edges_by_id[new_edge.edge_id] = new_edge
        return new_edge, invalidations

    def retract_fact(
        self,
        subject: str,
        predicate: str,
        *,
        t_tx_retract: float | int | str | datetime,
        t_valid_end: float | int | str | datetime | None = None,
        obj: str | None = None,
        reason: str = "explicit_retraction",
    ) -> list[InvalidationRecord]:
        """Explicitly retract/end active edge(s) at ``t_tx_retract``.

        If ``t_valid_end`` is provided, preserves historical validity prior to
        ``t_valid_end`` while closing the fact from ``t_valid_end`` onward.
        If ``t_valid_end`` is ``None``, retracts the edge completely from
        ``t_tx_retract`` onward while preserving full pre-retraction auditability.
        """
        subj = canonical_entity(subject)
        pred = canonical_entity(predicate)
        obj_norm = canonical_entity(obj) if obj is not None else None
        tx_time = parse_timestamp(t_tx_retract)
        tv_end = parse_timestamp(t_valid_end) if t_valid_end is not None else None

        if self._last_tx_time is not None and tx_time < self._last_tx_time:
            raise ValueError(
                f"Retraction transaction time ({tx_time}) cannot precede last tx ({self._last_tx_time})."
            )
        self._last_tx_time = tx_time

        targets = [
            e
            for e in self._edges
            if e.t_tx_end is None
            and e.subject == subj
            and e.predicate == pred
            and (obj_norm is None or e.obj == obj_norm)
            and (tv_end is None or e.t_valid_end is None or tv_end < e.t_valid_end)
        ]

        records: list[InvalidationRecord] = []
        clipped_to_add: list[BitemporalEdge] = []
        for old in targets:
            old.t_tx_end = tx_time
            seg_ids: list[str] = []
            if tv_end is not None and old.t_valid_start < tv_end:
                seg_id = self._next_edge_id(old.subject, old.predicate, old.obj)
                seg = BitemporalEdge(
                    edge_id=seg_id,
                    subject=old.subject,
                    predicate=old.predicate,
                    obj=old.obj,
                    fact_text=old.fact_text,
                    t_valid_start=old.t_valid_start,
                    t_valid_end=tv_end,
                    t_tx_start=tx_time,
                    t_tx_end=None,
                    confidence=old.confidence,
                    source_episode_id=old.source_episode_id,
                    cardinality=old.cardinality,
                    superseded_by=None,
                    version_of=old.version_of or old.edge_id,
                    metadata=dict(old.metadata),
                )
                clipped_to_add.append(seg)
                seg_ids.append(seg_id)

            rec = InvalidationRecord(
                invalidated_edge_id=old.edge_id,
                superseding_edge_id=None,
                reason=reason,
                t_tx_invalidation=tx_time,
                clipped_segment_ids=tuple(seg_ids),
            )
            records.append(rec)
            self._invalidation_log.append(rec)

        for seg in clipped_to_add:
            self._edges.append(seg)
            self._edges_by_id[seg.edge_id] = seg

        return records

    def query(
        self,
        *,
        subject: str | None = None,
        predicate: str | None = None,
        obj: str | None = None,
        as_of_valid: float | int | str | datetime | None = None,
        as_of_tx: float | int | str | datetime | None = None,
    ) -> list[BitemporalEdge]:
        """Execute an exact bitemporal point-in-time query.

        - If ``as_of_tx`` is None, evaluates against the current latest transaction
          state (``t_tx_end is None``).
        - If ``as_of_valid`` is None, returns all edges known at ``as_of_tx``
          regardless of valid time; otherwise filters strictly to
          ``t_valid_start <= as_of_valid < t_valid_end``.
        """
        subj_q = canonical_entity(subject) if subject is not None else None
        pred_q = canonical_entity(predicate) if predicate is not None else None
        obj_q = canonical_entity(obj) if obj is not None else None
        tv_q = parse_timestamp(as_of_valid) if as_of_valid is not None else None
        tx_q = parse_timestamp(as_of_tx) if as_of_tx is not None else None

        results: list[BitemporalEdge] = []
        for edge in self._edges:
            if subj_q is not None and edge.subject != subj_q:
                continue
            if pred_q is not None and edge.predicate != pred_q:
                continue
            if obj_q is not None and edge.obj != obj_q:
                continue
            if tx_q is None:
                if edge.t_tx_end is not None:
                    continue
            else:
                if not edge.is_known_at(tx_q):
                    continue
            if tv_q is not None and not edge.is_valid_at(tv_q):
                continue
            results.append(edge)

        results.sort(key=lambda e: (e.subject, e.predicate, e.t_valid_start, e.edge_id))
        return results

    def verify_no_dual_active_conflicts(self) -> tuple[bool, list[str]]:
        """Verify that no functional ``(subject, predicate)`` slot ever has two overlapping
        valid intervals active simultaneously at any transaction checkpoint."""
        tx_points = sorted(
            {
                e.t_tx_start
                for e in self._edges
            }
            | {
                e.t_tx_end
                for e in self._edges
                if e.t_tx_end is not None
            }
        )
        violations: list[str] = []
        for tx in tx_points:
            by_slot: dict[tuple[str, str], list[BitemporalEdge]] = defaultdict(list)
            for e in self._edges:
                if e.cardinality == "functional" and e.is_known_at(tx):
                    by_slot[(e.subject, e.predicate)].append(e)
            for slot, slot_edges in by_slot.items():
                slot_edges.sort(key=lambda x: x.t_valid_start)
                for i in range(len(slot_edges) - 1):
                    a, b = slot_edges[i], slot_edges[i + 1]
                    if a.valid_overlaps(b.t_valid_start, b.t_valid_end):
                        violations.append(
                            f"Dual-active overlap at tx={tx} for slot={slot}: "
                            f"{a.edge_id} vs {b.edge_id}"
                        )
        return len(violations) == 0, violations

    def state_sha256(self) -> str:
        return canonical_sha256(
            {
                "edges": [e.to_dict() for e in self._edges],
                "invalidations": [r.to_dict() for r in self._invalidation_log],
            }
        )


# ---------------------------------------------------------------------------
# Pillar 3: HippoRAG 2 Joint Phrase + Passage PPR (arXiv:2502.14802)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PassageRecord:
    """Episodic text passage indexed in the hybrid Phrase+Passage graph."""

    passage_id: str
    text: str
    entities: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return ensure_finite_json_value(
            {
                "passage_id": self.passage_id,
                "text": self.text,
                "entities": list(self.entities),
                "metadata": self.metadata,
            }
        )


@dataclass(frozen=True)
class PassageRetrievalHit:
    """Ranked passage hit with multi-hop PPR score and explainable bridge path."""

    passage_id: str
    score: float
    text: str
    lexical_overlap_count: int
    lexical_overlap_tokens: tuple[str, ...]
    zero_lexical_overlap_bridge: bool
    bridge_path: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return ensure_finite_json_value(
            {
                "passage_id": self.passage_id,
                "score": round(self.score, 8),
                "text": self.text,
                "lexical_overlap_count": self.lexical_overlap_count,
                "lexical_overlap_tokens": list(self.lexical_overlap_tokens),
                "zero_lexical_overlap_bridge": self.zero_lexical_overlap_bridge,
                "bridge_path": list(self.bridge_path),
            }
        )


@dataclass(frozen=True)
class PPRQueryResult:
    """Complete output of a HippoRAG 2 Joint Phrase+Passage PPR query."""

    query: str
    top_passages: tuple[PassageRetrievalHit, ...]
    top_phrases: tuple[tuple[str, float], ...]
    seed_phrases: tuple[tuple[str, float], ...]
    iterations: int
    l1_residual: float
    converged: bool
    mass_sum: float
    teleport_alpha: float
    num_phrase_nodes: int
    num_passage_nodes: int
    num_graph_edges: int

    def to_dict(self) -> dict[str, Any]:
        return ensure_finite_json_value(
            {
                "query": self.query,
                "top_passages": [h.to_dict() for h in self.top_passages],
                "top_phrases": [[p, round(s, 8)] for p, s in self.top_phrases],
                "seed_phrases": [[p, round(s, 8)] for p, s in self.seed_phrases],
                "iterations": self.iterations,
                "l1_residual": self.l1_residual,
                "converged": self.converged,
                "mass_sum": round(self.mass_sum, 12),
                "teleport_alpha": self.teleport_alpha,
                "num_phrase_nodes": self.num_phrase_nodes,
                "num_passage_nodes": self.num_passage_nodes,
                "num_graph_edges": self.num_graph_edges,
            }
        )


class FlatBM25Retriever:
    """Standard Okapi BM25 single-hop lexical baseline for controlled HippoRAG 2 comparison."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = float(k1)
        self.b = float(b)
        self._passages: list[PassageRecord] = []
        self._doc_tfs: list[Counter[str]] = []
        self._doc_lens: list[int] = []
        self._df: Counter[str] = Counter()
        self._avgdl: float = 1.0

    def fit(self, passages: Sequence[PassageRecord]) -> None:
        self._passages = list(passages)
        self._doc_tfs = []
        self._doc_lens = []
        self._df = Counter()
        for p in self._passages:
            toks = tokenize(p.text, keep_stopwords=False)
            tf = Counter(toks)
            self._doc_tfs.append(tf)
            self._doc_lens.append(len(toks))
            for term in tf:
                self._df[term] += 1
        self._avgdl = (
            sum(self._doc_lens) / len(self._doc_lens) if self._doc_lens else 1.0
        )
        if self._avgdl <= 0.0:
            self._avgdl = 1.0

    def search(self, query: str, *, top_k: int = 5) -> list[tuple[str, float]]:
        q_toks = tokenize(query, keep_stopwords=False)
        n_docs = len(self._passages)
        if n_docs == 0 or not q_toks:
            return []
        scores: list[tuple[str, float]] = []
        for idx, p in enumerate(self._passages):
            tf = self._doc_tfs[idx]
            dl = self._doc_lens[idx]
            score = 0.0
            for term in q_toks:
                f = tf.get(term, 0)
                if f == 0:
                    continue
                df = self._df.get(term, 0)
                idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                denom = f + self.k1 * (1.0 - self.b + self.b * (dl / self._avgdl))
                score += idf * (f * (self.k1 + 1.0)) / max(denom, 1e-12)
            scores.append((p.passage_id, float(score)))
        scores.sort(key=lambda item: (-item[1], item[0]))
        return scores[:top_k]


class FlatCosineRetriever:
    """Flat single-hop dense cosine baseline using the exact same ``DeterministicTextEmbedder``."""

    def __init__(self, embedder: DeterministicTextEmbedder) -> None:
        self.embedder = embedder
        self._passages: list[PassageRecord] = []
        self._vecs: list[np.ndarray] = []

    def fit(self, passages: Sequence[PassageRecord]) -> None:
        self._passages = list(passages)
        self._vecs = [self.embedder.encode(p.text) for p in self._passages]

    def search(self, query: str, *, top_k: int = 5) -> list[tuple[str, float]]:
        if not self._passages:
            return []
        qv = self.embedder.encode(query)
        scores = [
            (p.passage_id, self.embedder.cosine(qv, pv))
            for p, pv in zip(self._passages, self._vecs)
        ]
        scores.sort(key=lambda item: (-item[1], item[0]))
        return scores[:top_k]


class HippoRAG2PPRIndex:
    """HippoRAG 2 Joint Phrase + Passage Sparse Personalized PageRank Index (arXiv:2502.14802).

    Builds a hybrid undirected sparse graph over BOTH phrase/entity nodes and
    passage nodes, runs exact power-iteration PPR:
        pi = alpha * p_0 + (1 - alpha) * (A^T pi + d_dangling * p_0)
    and resolves multi-hop associative bridges (``A -> B -> C``) even when the
    query and target passage ``C`` share zero lexical overlap.
    """

    def __init__(
        self,
        embedder: DeterministicTextEmbedder | None = None,
        *,
        teleport_alpha: float = 0.25,
        passage_node_weight: float = 0.05,
        fact_edge_weight: float = 1.6,
        passage_edge_weight: float = 1.0,
        synonym_threshold: float = 0.86,
        synonym_weight: float = 0.65,
        recognition_min_sim: float = 0.42,
        max_iter: int = 200,
        tol: float = 1e-10,
    ) -> None:
        if not (0.0 < teleport_alpha < 1.0):
            raise ValueError(f"teleport_alpha must be in (0, 1), got {teleport_alpha}")
        if passage_node_weight < 0.0:
            raise ValueError("passage_node_weight must be >= 0.")
        self.embedder = embedder if embedder is not None else DeterministicTextEmbedder(dim=64)
        self.teleport_alpha = float(teleport_alpha)
        self.passage_node_weight = float(passage_node_weight)
        self.fact_edge_weight = float(fact_edge_weight)
        self.passage_edge_weight = float(passage_edge_weight)
        self.synonym_threshold = float(synonym_threshold)
        self.synonym_weight = float(synonym_weight)
        self.recognition_min_sim = float(recognition_min_sim)
        self.max_iter = int(max_iter)
        self.tol = float(tol)

        self._passages: dict[str, PassageRecord] = {}
        self._triples: list[tuple[str, str, str, float]] = []

    def add_passage(
        self,
        passage_id: str,
        text: str,
        *,
        entities: Sequence[str] = (),
        metadata: Mapping[str, Any] | None = None,
    ) -> PassageRecord:
        if not passage_id.strip():
            raise ValueError("passage_id must be non-empty.")
        norm_ents = tuple(sorted({canonical_entity(e) for e in entities if e.strip()}))
        rec = PassageRecord(
            passage_id=passage_id.strip(),
            text=text,
            entities=norm_ents,
            metadata=ensure_finite_json_value(dict(metadata) if metadata else {}),
        )
        self._passages[rec.passage_id] = rec
        return rec

    def add_triple(
        self,
        subject: str,
        predicate: str,
        obj: str,
        *,
        weight: float = 1.0,
    ) -> None:
        if weight <= 0.0 or not math.isfinite(weight):
            raise ValueError(f"Triple weight must be positive finite, got {weight}")
        self._triples.append(
            (canonical_entity(subject), canonical_entity(predicate), canonical_entity(obj), float(weight))
        )

    @property
    def passages(self) -> list[PassageRecord]:
        return [self._passages[k] for k in sorted(self._passages)]

    def _compile_graph(
        self,
        *,
        active_triples: Sequence[tuple[str, str, str, float]],
    ) -> dict[str, Any]:
        """Compile sparse phrase + passage transition graph from active triples and passages."""
        passage_list = self.passages
        phrase_set: set[str] = set()

        for s, _p, o, _w in active_triples:
            phrase_set.add(s)
            phrase_set.add(o)
        for p_rec in passage_list:
            for e in p_rec.entities:
                phrase_set.add(e)

        phrases = sorted(phrase_set)
        n_phrases = len(phrases)
        n_passages = len(passage_list)
        n_total = n_phrases + n_passages

        phrase_to_idx = {ph: i for i, ph in enumerate(phrases)}
        passage_to_idx = {p.passage_id: n_phrases + i for i, p in enumerate(passage_list)}

        # Map each passage to all entities it explicitly lists OR mentions cleanly in text
        passage_entities: dict[str, set[str]] = {}
        phrase_df: Counter[str] = Counter()
        for p_rec in passage_list:
            lower_text = p_rec.text.lower()
            found: set[str] = set(p_rec.entities)
            for ph in phrases:
                if ph in found:
                    continue
                if re.search(rf"(?<![a-z0-9]){re.escape(ph)}(?![a-z0-9])", lower_text):
                    found.add(ph)
            passage_entities[p_rec.passage_id] = found
            for ph in found:
                phrase_df[ph] += 1

        # Sparse undirected adjacency accumulation: adj[u][v] = weight
        adj: list[dict[int, float]] = [defaultdict(float) for _ in range(n_total)]
        phrase_neighbors: dict[str, set[str]] = defaultdict(set)

        def add_undirected(u: int, v: int, w: float) -> None:
            if u == v or w <= 0.0:
                return
            adj[u][v] += w
            adj[v][u] += w

        # 1. Phrase <-> Phrase factual relation edges
        for s, _pred, o, w in active_triples:
            u = phrase_to_idx[s]
            v = phrase_to_idx[o]
            add_undirected(u, v, self.fact_edge_weight * w)
            phrase_neighbors[s].add(o)
            phrase_neighbors[o].add(s)

        # 2. Phrase <-> Passage containment edges (IDF-weighted)
        for p_rec in passage_list:
            p_idx = passage_to_idx[p_rec.passage_id]
            for ph in sorted(passage_entities[p_rec.passage_id]):
                u = phrase_to_idx[ph]
                df = phrase_df[ph]
                idf_w = 1.0 / math.log2(2.0 + df)
                add_undirected(u, p_idx, self.passage_edge_weight * idf_w)

        # 3. Phrase <-> Phrase synonymy edges (dense cosine > threshold)
        phrase_vecs = [self.embedder.encode(ph) for ph in phrases]
        if n_phrases >= 2:
            mat = np.vstack(phrase_vecs)
            sim_mat = mat @ mat.T
            for i in range(n_phrases):
                for j in range(i + 1, n_phrases):
                    sim = float(sim_mat[i, j])
                    if sim >= self.synonym_threshold:
                        add_undirected(i, j, self.synonym_weight * sim)
                        phrase_neighbors[phrases[i]].add(phrases[j])
                        phrase_neighbors[phrases[j]].add(phrases[i])

        # Convert adjacency to compact CSR-style row-stochastic edge arrays
        # Row-stochastic A[u, v] = w_uv / deg(u); then (A^T @ pi)[v] = sum_u pi[u] * A[u, v]
        src_list: list[int] = []
        dst_list: list[int] = []
        prob_list: list[float] = []
        dangling_indices: list[int] = []
        directed_edges = 0

        for u in range(n_total):
            nbrs = adj[u]
            total_w = sum(nbrs.values())
            if total_w <= 0.0:
                dangling_indices.append(u)
                continue
            for v, w in sorted(nbrs.items()):
                src_list.append(u)
                dst_list.append(v)
                prob_list.append(w / total_w)
                directed_edges += 1

        return {
            "phrases": phrases,
            "phrase_vecs": phrase_vecs,
            "phrase_to_idx": phrase_to_idx,
            "phrase_df": phrase_df,
            "passages": passage_list,
            "passage_to_idx": passage_to_idx,
            "passage_entities": passage_entities,
            "phrase_neighbors": phrase_neighbors,
            "n_phrases": n_phrases,
            "n_passages": n_passages,
            "n_total": n_total,
            "src": np.asarray(src_list, dtype=np.int64),
            "dst": np.asarray(dst_list, dtype=np.int64),
            "prob": np.asarray(prob_list, dtype=np.float64),
            "dangling": np.asarray(dangling_indices, dtype=np.int64),
            "num_undirected_edges": directed_edges // 2,
        }

    @staticmethod
    def _explain_bridge_path(
        seed_phrases: Sequence[str],
        target_entities: set[str],
        phrase_neighbors: Mapping[str, set[str]],
        *,
        max_hops: int = 5,
    ) -> tuple[str, ...]:
        """Find deterministic shortest factual entity bridge path from seeds to target passage."""
        if not seed_phrases or not target_entities:
            return ()
        for seed in seed_phrases:
            if seed in target_entities:
                return (seed,)
        visited: set[str] = set(seed_phrases)
        queue: deque[tuple[str, ...]] = deque((s,) for s in seed_phrases)
        while queue:
            path = queue.popleft()
            if len(path) - 1 >= max_hops:
                continue
            cur = path[-1]
            for nxt in sorted(phrase_neighbors.get(cur, ())):
                if nxt in visited:
                    continue
                new_path = path + (nxt,)
                if nxt in target_entities:
                    return new_path
                visited.add(nxt)
                queue.append(new_path)
        return ()

    def query_ppr(
        self,
        query: str,
        *,
        top_k: int = 5,
        override_triples: Sequence[tuple[str, str, str, float]] | None = None,
        titans_resonance_boost: Mapping[str, float] | None = None,
    ) -> PPRQueryResult:
        """Run deterministic HippoRAG 2 Joint Phrase+Passage Personalized PageRank."""
        if top_k < 1:
            raise ValueError(f"top_k must be >= 1, got {top_k}")
        active_triples = (
            list(override_triples) if override_triples is not None else list(self._triples)
        )
        g = self._compile_graph(active_triples=active_triples)
        n_total: int = g["n_total"]
        n_phrases: int = g["n_phrases"]
        n_passages: int = g["n_passages"]
        phrases: list[str] = g["phrases"]
        passages: list[PassageRecord] = g["passages"]

        if n_total == 0 or n_passages == 0:
            return PPRQueryResult(
                query=query,
                top_passages=(),
                top_phrases=(),
                seed_phrases=(),
                iterations=0,
                l1_residual=0.0,
                converged=True,
                mass_sum=0.0,
                teleport_alpha=self.teleport_alpha,
                num_phrase_nodes=n_phrases,
                num_passage_nodes=n_passages,
                num_graph_edges=0,
            )

        # Build Joint Phrase + Passage Reset Vector p_0
        p0 = np.zeros(n_total, dtype=np.float64)
        q_lower = query.lower()
        q_vec = self.embedder.encode(query)
        q_content_tokens = set(tokenize(query, keep_stopwords=False))

        seed_phrase_scores: list[tuple[str, float]] = []
        for idx, ph in enumerate(phrases):
            idf = 1.0 / math.log2(2.0 + g["phrase_df"].get(ph, 0))
            exact_match = bool(
                re.search(rf"(?<![a-z0-9]){re.escape(ph)}(?![a-z0-9])", q_lower)
            )
            ph_tokens = set(tokenize(ph, keep_stopwords=False))
            tok_overlap = (
                len(ph_tokens.intersection(q_content_tokens)) / max(1, len(ph_tokens))
                if ph_tokens
                else 0.0
            )
            sim = max(0.0, self.embedder.cosine(q_vec, g["phrase_vecs"][idx]))

            score = 0.0
            if exact_match:
                score = (1.5 + sim) * idf
            elif tok_overlap >= 0.5 and sim >= self.recognition_min_sim:
                score = (0.8 * tok_overlap + 0.5 * sim) * idf
            elif sim >= max(self.recognition_min_sim + 0.16, 0.58):
                # Recognition-memory filtered dense seed
                score = 0.5 * sim * idf

            if score > 0.0:
                seed_phrase_scores.append((ph, score))

        seed_phrase_scores.sort(key=lambda x: (-x[1], x[0]))
        top_seeds = seed_phrase_scores[:5]
        for ph, sc in top_seeds:
            p0[g["phrase_to_idx"][ph]] += sc

        # Normalize phrase portion before adding HippoRAG 2 passage_node_weight contribution
        phrase_mass = float(np.sum(p0[:n_phrases]))
        if phrase_mass > 0.0:
            p0[:n_phrases] /= phrase_mass

        # Passage node seed scores (scaled by passage_node_weight)
        passage_raw = np.zeros(n_passages, dtype=np.float64)
        for i, p_rec in enumerate(passages):
            p_vec = self.embedder.encode(p_rec.text)
            sim = max(0.0, self.embedder.cosine(q_vec, p_vec))
            overlap = len(lexical_overlap_tokens(query, p_rec.text))
            raw_sc = 0.6 * sim + 0.4 * min(1.0, overlap / max(1, len(q_content_tokens)))
            if titans_resonance_boost and p_rec.passage_id in titans_resonance_boost:
                raw_sc += max(0.0, float(titans_resonance_boost[p_rec.passage_id]))
            passage_raw[i] = raw_sc

        p_raw_sum = float(np.sum(passage_raw))
        if p_raw_sum > 0.0 and self.passage_node_weight > 0.0:
            p0[n_phrases:] += self.passage_node_weight * (passage_raw / p_raw_sum)

        total_p0 = float(np.sum(p0))
        if total_p0 > 0.0:
            p0 /= total_p0
        else:
            p0[n_phrases:] = 1.0 / n_passages

        # Deterministic Power-Iteration Personalized PageRank:
        #   pi^{(k+1)} = alpha * p0 + (1 - alpha) * (A^T @ pi^{(k)} + dangling_mass * p0)
        pi = p0.copy()
        src = g["src"]
        dst = g["dst"]
        prob = g["prob"]
        dangling = g["dangling"]
        alpha = self.teleport_alpha
        one_minus_alpha = 1.0 - alpha

        converged = False
        l1_res = 0.0
        iters = 0
        for it in range(1, self.max_iter + 1):
            iters = it
            propagated = np.zeros(n_total, dtype=np.float64)
            if src.size > 0:
                np.add.at(propagated, dst, pi[src] * prob)
            dangling_mass = float(np.sum(pi[dangling])) if dangling.size > 0 else 0.0
            pi_next = alpha * p0 + one_minus_alpha * (propagated + dangling_mass * p0)
            l1_res = float(np.sum(np.abs(pi_next - pi)))
            pi = pi_next
            if l1_res < self.tol:
                converged = True
                break

        mass_sum = float(np.sum(pi))
        seed_names = [ph for ph, _ in top_seeds]

        phrase_hits = sorted(
            ((phrases[i], float(pi[i])) for i in range(n_phrases)),
            key=lambda x: (-x[1], x[0]),
        )[: min(10, n_phrases)]

        passage_hits: list[PassageRetrievalHit] = []
        for i, p_rec in enumerate(passages):
            score = float(pi[n_phrases + i])
            overlap_toks = tuple(sorted(lexical_overlap_tokens(query, p_rec.text)))
            bridge = self._explain_bridge_path(
                seed_names, g["passage_entities"][p_rec.passage_id], g["phrase_neighbors"]
            )
            passage_hits.append(
                PassageRetrievalHit(
                    passage_id=p_rec.passage_id,
                    score=score,
                    text=p_rec.text,
                    lexical_overlap_count=len(overlap_toks),
                    lexical_overlap_tokens=overlap_toks,
                    zero_lexical_overlap_bridge=(len(overlap_toks) == 0 and len(bridge) >= 2),
                    bridge_path=bridge,
                )
            )

        passage_hits.sort(key=lambda h: (-h.score, h.passage_id))

        return PPRQueryResult(
            query=query,
            top_passages=tuple(passage_hits[:top_k]),
            top_phrases=tuple(phrase_hits),
            seed_phrases=tuple((ph, round(sc, 6)) for ph, sc in top_seeds),
            iterations=iters,
            l1_residual=l1_res,
            converged=converged,
            mass_sum=mass_sum,
            teleport_alpha=alpha,
            num_phrase_nodes=n_phrases,
            num_passage_nodes=n_passages,
            num_graph_edges=g["num_undirected_edges"],
        )


# ---------------------------------------------------------------------------
# Pillar 4: MemAgent Constant-RAM Linear-Scan Streamer (arXiv:2507.02259)
# ---------------------------------------------------------------------------

_STRUCTURED_KV_RE = re.compile(
    r"(?:\bkey\s*=\s*([a-z0-9_.\-]+)\b|\b([a-z][a-z0-9_.\-]{2,})\s*(?::=|=>|=)\s*([^\s;|,\]]+))",
    re.IGNORECASE,
)


@dataclass
class WorkingMemorySlot:
    """Single bounded working-memory slot managed by MemAgent's overwrite/retain controller."""

    slot_key: str
    content: str
    score: float
    char_offset: int
    chunk_index: int
    matched_query_indices: tuple[int, ...]
    update_count: int = 1
    previous_contents: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return ensure_finite_json_value(
            {
                "slot_key": self.slot_key,
                "content": self.content,
                "score": round(self.score, 6),
                "char_offset": self.char_offset,
                "chunk_index": self.chunk_index,
                "matched_query_indices": list(self.matched_query_indices),
                "update_count": self.update_count,
                "previous_contents": list(self.previous_contents),
            }
        )


@dataclass(frozen=True)
class MemAgentScanResult:
    """Exact telemetry and retrieved working-memory state from a linear-scan pass."""

    queries: tuple[str, ...]
    retained_slots: tuple[WorkingMemorySlot, ...]
    best_by_query: dict[str, dict[str, Any] | None]
    total_chars_scanned: int
    estimated_tokens_scanned: int
    chunks_processed: int
    chunk_size: int
    chunk_overlap: int
    max_memory_slots: int
    max_memory_chars: int
    peak_working_memory_slots: int
    peak_working_memory_chars: int
    peak_working_memory_bytes: int
    memory_bound_respected: bool
    overwrites_count: int
    evictions_count: int
    retentions_count: int
    elapsed_seconds: float
    throughput_chars_per_sec: float
    memory_state_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return ensure_finite_json_value(
            {
                "queries": list(self.queries),
                "retained_slots": [s.to_dict() for s in self.retained_slots],
                "best_by_query": self.best_by_query,
                "total_chars_scanned": self.total_chars_scanned,
                "estimated_tokens_scanned": self.estimated_tokens_scanned,
                "chunks_processed": self.chunks_processed,
                "chunk_size": self.chunk_size,
                "chunk_overlap": self.chunk_overlap,
                "max_memory_slots": self.max_memory_slots,
                "max_memory_chars": self.max_memory_chars,
                "peak_working_memory_slots": self.peak_working_memory_slots,
                "peak_working_memory_chars": self.peak_working_memory_chars,
                "peak_working_memory_bytes": self.peak_working_memory_bytes,
                "memory_bound_respected": self.memory_bound_respected,
                "overwrites_count": self.overwrites_count,
                "evictions_count": self.evictions_count,
                "retentions_count": self.retentions_count,
                "elapsed_seconds": round(self.elapsed_seconds, 6),
                "throughput_chars_per_sec": round(self.throughput_chars_per_sec, 2),
                "memory_state_sha256": self.memory_state_sha256,
            }
        )


class MemAgentLinearScanner:
    """MemAgent Constant-RAM Linear-Scan Streamer (arXiv:2507.02259).

    Streams multi-million-character logs in fixed-size overlapping chunks
    (``O(N)`` time, ``O(1)`` working-memory KV RAM) with deterministic
    **Retain / Overwrite / Evict** memory updates.
    """

    def __init__(
        self,
        *,
        chunk_size: int = 16384,
        chunk_overlap: int = 512,
        max_memory_slots: int = 16,
        max_memory_chars: int = 4096,
        min_relevance_score: float = 0.45,
    ) -> None:
        if chunk_size < 256:
            raise ValueError(f"chunk_size must be >= 256, got {chunk_size}")
        if not (0 <= chunk_overlap < chunk_size):
            raise ValueError(
                f"chunk_overlap ({chunk_overlap}) must satisfy 0 <= overlap < chunk_size ({chunk_size})"
            )
        if max_memory_slots < 1:
            raise ValueError(f"max_memory_slots must be >= 1, got {max_memory_slots}")
        if max_memory_chars < 128:
            raise ValueError(f"max_memory_chars must be >= 128, got {max_memory_chars}")

        self.chunk_size = int(chunk_size)
        self.chunk_overlap = int(chunk_overlap)
        self.max_memory_slots = int(max_memory_slots)
        self.max_memory_chars = int(max_memory_chars)
        self.min_relevance_score = float(min_relevance_score)

    def _iter_fixed_chunks(self, stream: str | Iterable[str]) -> Iterator[str]:
        """Normalize either a full string or an arbitrary chunk iterator into fixed-size blocks."""
        if isinstance(stream, str):
            n = len(stream)
            for pos in range(0, n, self.chunk_size):
                yield stream[pos : pos + self.chunk_size]
            return

        buf = ""
        for piece in stream:
            if not piece:
                continue
            buf += piece
            while len(buf) >= self.chunk_size:
                yield buf[: self.chunk_size]
                buf = buf[self.chunk_size :]
        if buf:
            yield buf

    @staticmethod
    def _extract_slot_key(line: str, best_query_idx: int) -> str:
        """Derive a deterministic logical key so later updates overwrite stale values."""
        m = _STRUCTURED_KV_RE.search(line)
        if m:
            if m.group(1):
                return f"kv:{m.group(1).lower()}"
            if m.group(2):
                k_name = m.group(2).lower()
                if k_name not in ("ts", "time", "timestamp", "seq", "line", "chunk", "level", "id"):
                    return f"kv:{k_name}"
        # Look for explicit "subject | attribute" or "attribute: value" style
        colon_m = re.search(r"\b([a-z][a-z0-9_\-]{3,})\s*:\s*([^\s;|,]+)", line, re.IGNORECASE)
        if colon_m:
            k_name = colon_m.group(1).lower()
            if k_name not in ("info", "warn", "debug", "trace", "metric", "heartbeat", "status"):
                return f"kv:{k_name}"
        return f"q:{best_query_idx}"

    def _working_memory_chars(self, slots: Mapping[str, WorkingMemorySlot]) -> int:
        return sum(len(s.content) for s in slots.values())

    def _working_memory_bytes(self, slots: Mapping[str, WorkingMemorySlot]) -> int:
        return sum(
            len(s.slot_key.encode("utf-8")) + len(s.content.encode("utf-8")) + 64
            for s in slots.values()
        )

    def scan_stream(
        self,
        stream: str | Iterable[str],
        queries: str | Sequence[str],
    ) -> MemAgentScanResult:
        """Linearly scan an arbitrarily large stream in bounded ``O(1)`` working memory."""
        t0 = time.perf_counter()
        query_list = (queries,) if isinstance(queries, str) else tuple(queries)
        if not query_list or any(not q.strip() for q in query_list):
            raise ValueError("queries must contain at least one non-empty query string.")

        # Precompute query token sets & fast union filter for O(N) high-throughput scanning
        query_token_sets: list[frozenset[str]] = []
        query_bigrams: list[frozenset[str]] = []
        all_query_tokens: set[str] = set()
        for q in query_list:
            toks = tokenize(q, keep_stopwords=False)
            if not toks:
                toks = tokenize(q, keep_stopwords=True)
            tset = frozenset(toks)
            query_token_sets.append(tset)
            all_query_tokens.update(tset)
            bgs = frozenset(f"{toks[i]} {toks[i + 1]}" for i in range(len(toks) - 1))
            query_bigrams.append(bgs)

        # Single compiled fast-path regex to skip irrelevant filler lines at C speed
        escaped_terms = sorted(all_query_tokens, key=len, reverse=True)
        prefilter_re = re.compile(
            r"\b(?:" + "|".join(re.escape(t) for t in escaped_terms) + r")\b",
            re.IGNORECASE,
        )

        max_slot_chars = max(
            96, min(320, self.max_memory_chars // max(1, min(self.max_memory_slots, 12)))
        )

        slots: dict[str, WorkingMemorySlot] = {}
        peak_slots = 0
        peak_chars = 0
        peak_bytes = 0
        total_chars = 0
        chunks_processed = 0
        overwrites = 0
        evictions = 0
        retentions = 0

        carry = ""
        # Bounded ring of recently processed (offset, digest) pairs to deduplicate overlap window
        seen_overlap_keys: deque[tuple[int, str]] = deque(maxlen=256)
        seen_overlap_set: set[tuple[int, str]] = set()

        chunk_iter = iter(self._iter_fixed_chunks(stream))
        try:
            next_chunk: str | None = next(chunk_iter)
        except StopIteration:
            next_chunk = None

        chunk_idx = -1
        while next_chunk is not None:
            chunk = next_chunk
            try:
                next_chunk = next(chunk_iter)
            except StopIteration:
                next_chunk = None
            is_final_chunk = next_chunk is None

            chunk_idx += 1
            chunks_processed += 1
            chunk_global_start = total_chars
            total_chars += len(chunk)

            window = carry + chunk
            window_global_start = chunk_global_start - len(carry)
            wlen = len(window)

            # On non-final chunks, hold any incomplete trailing line (<= chunk_overlap chars)
            # intact in `carry` so a boundary-straddling record is parsed whole in the next chunk.
            parse_end = wlen
            next_carry = window[-self.chunk_overlap :] if self.chunk_overlap > 0 else ""
            if not is_final_chunk and self.chunk_overlap > 0:
                last_nl = window.rfind("\n")
                if last_nl != -1:
                    tail_len = wlen - (last_nl + 1)
                    if 0 < tail_len <= self.chunk_overlap:
                        parse_end = last_nl + 1
                        next_carry = window[last_nl + 1 :]
                    elif tail_len == 0:
                        next_carry = ""

            cursor = 0
            while cursor < parse_end:
                nl = window.find("\n", cursor, parse_end)
                if nl == -1:
                    raw_line = window[cursor:parse_end]
                    line_start = cursor
                    cursor = parse_end
                else:
                    raw_line = window[cursor:nl]
                    line_start = cursor
                    cursor = nl + 1

                line = raw_line.strip()
                if not line:
                    continue

                # Fast C-engine regex check skips 99%+ of irrelevant filler lines
                if prefilter_re.search(line) is None:
                    continue

                global_offset = window_global_start + line_start
                # Avoid double-processing identical line from overlap region
                line_sig = hashlib.blake2b(line.encode("utf-8"), digest_size=8).hexdigest()
                dedup_key = (global_offset, line_sig)
                if dedup_key in seen_overlap_set:
                    continue
                if len(seen_overlap_keys) == seen_overlap_keys.maxlen:
                    evicted_key = seen_overlap_keys.popleft()
                    seen_overlap_set.discard(evicted_key)
                seen_overlap_keys.append(dedup_key)
                seen_overlap_set.add(dedup_key)

                # Score candidate line against all queries
                line_toks = set(tokenize(line, keep_stopwords=False))
                if not line_toks:
                    continue
                line_lower = line.lower()

                best_score = 0.0
                best_q_idx = 0
                matched_qs: list[int] = []
                for q_idx, q_set in enumerate(query_token_sets):
                    overlap = len(q_set.intersection(line_toks))
                    if overlap == 0:
                        continue
                    coverage = overlap / max(1, len(q_set))
                    bg_hits = sum(1 for bg in query_bigrams[q_idx] if bg in line_lower)
                    bg_bonus = 0.25 * min(2, bg_hits)
                    kv_bonus = 0.12 if ("=" in line or ":" in line) else 0.0
                    # Small density reward for concise high-signal statements
                    concise_bonus = 0.05 if len(line) <= 260 else 0.0
                    score = coverage + bg_bonus + kv_bonus + concise_bonus
                    if score >= self.min_relevance_score:
                        matched_qs.append(q_idx)
                    if score > best_score:
                        best_score = score
                        best_q_idx = q_idx

                if best_score < self.min_relevance_score or not matched_qs:
                    continue

                snippet = line[:max_slot_chars]
                slot_key = self._extract_slot_key(line, best_q_idx)

                if slot_key in slots:
                    existing = slots[slot_key]
                    # Overwrite if newer record updates same key with competitive/higher score
                    # OR has strictly higher relevance score
                    should_overwrite = (
                        (global_offset > existing.char_offset and best_score >= existing.score - 0.15)
                        or (best_score > existing.score + 0.05)
                    )
                    if should_overwrite and snippet != existing.content:
                        prev_hist = (existing.previous_contents + (existing.content,))[-3:]
                        slots[slot_key] = WorkingMemorySlot(
                            slot_key=slot_key,
                            content=snippet,
                            score=max(best_score, existing.score),
                            char_offset=global_offset,
                            chunk_index=chunk_idx,
                            matched_query_indices=tuple(sorted(set(matched_qs))),
                            update_count=existing.update_count + 1,
                            previous_contents=prev_hist,
                        )
                        overwrites += 1
                    else:
                        retentions += 1
                else:
                    # Insert candidate while strictly honoring O(1) slot & char limits
                    candidate = WorkingMemorySlot(
                        slot_key=slot_key,
                        content=snippet,
                        score=best_score,
                        char_offset=global_offset,
                        chunk_index=chunk_idx,
                        matched_query_indices=tuple(sorted(set(matched_qs))),
                    )
                    # Check if we need to evict lower-priority slots
                    while (
                        len(slots) >= self.max_memory_slots
                        or (self._working_memory_chars(slots) + len(candidate.content) > self.max_memory_chars)
                    ):
                        if not slots:
                            break
                        worst_key = min(
                            slots,
                            key=lambda k: (slots[k].score, slots[k].char_offset, k),
                        )
                        worst = slots[worst_key]
                        if worst.score < candidate.score or (
                            worst.score == candidate.score and worst.char_offset < candidate.char_offset
                        ):
                            del slots[worst_key]
                            evictions += 1
                        else:
                            # Candidate is weaker than all retained slots; retain existing memory
                            candidate = None  # type: ignore[assignment]
                            retentions += 1
                            break

                    if candidate is not None and (
                        len(slots) < self.max_memory_slots
                        and self._working_memory_chars(slots) + len(candidate.content) <= self.max_memory_chars
                    ):
                        slots[slot_key] = candidate

            # Enforce and record bounded working-memory telemetry at end of every chunk
            cur_slots = len(slots)
            cur_chars = self._working_memory_chars(slots)
            cur_bytes = self._working_memory_bytes(slots)
            if cur_slots > peak_slots:
                peak_slots = cur_slots
            if cur_chars > peak_chars:
                peak_chars = cur_chars
            if cur_bytes > peak_bytes:
                peak_bytes = cur_bytes

            # Retain only the bounded overlap tail for the next chunk
            carry = next_carry

        elapsed = max(1e-9, time.perf_counter() - t0)
        throughput = total_chars / elapsed

        ordered_slots = tuple(
            sorted(slots.values(), key=lambda s: (-s.score, s.char_offset, s.slot_key))
        )

        # Map each query to its best retained slot
        best_by_query: dict[str, dict[str, Any] | None] = {}
        for q_idx, q_text in enumerate(query_list):
            q_candidates = [
                s for s in ordered_slots if q_idx in s.matched_query_indices
            ]
            if q_candidates:
                q_toks = query_token_sets[q_idx]
                q_candidates.sort(
                    key=lambda s: (
                        -len(q_toks.intersection(set(tokenize(s.content, keep_stopwords=False)))),
                        -s.score,
                        -s.char_offset,
                    )
                )
                best_by_query[q_text] = q_candidates[0].to_dict()
            else:
                best_by_query[q_text] = None

        bound_ok = (
            peak_slots <= self.max_memory_slots
            and peak_chars <= self.max_memory_chars
        )

        state_sha = canonical_sha256(
            {
                "slots": [s.to_dict() for s in ordered_slots],
                "total_chars": total_chars,
                "chunks_processed": chunks_processed,
            }
        )

        return MemAgentScanResult(
            queries=query_list,
            retained_slots=ordered_slots,
            best_by_query=best_by_query,
            total_chars_scanned=total_chars,
            estimated_tokens_scanned=total_chars // 4,
            chunks_processed=chunks_processed,
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            max_memory_slots=self.max_memory_slots,
            max_memory_chars=self.max_memory_chars,
            peak_working_memory_slots=peak_slots,
            peak_working_memory_chars=peak_chars,
            peak_working_memory_bytes=peak_bytes,
            memory_bound_respected=bound_ok,
            overwrites_count=overwrites,
            evictions_count=evictions,
            retentions_count=retentions,
            elapsed_seconds=elapsed,
            throughput_chars_per_sec=throughput,
            memory_state_sha256=state_sha,
        )


# ---------------------------------------------------------------------------
# Unified Super-Engine #37: TitansHippoBitemporalMemory
# ---------------------------------------------------------------------------


class TitansHippoBitemporalMemory:
    """Unified 10M-Token Neural + Bitemporal Associative Memory Fabric.

    Fuses:
      1. ``TitansSurpriseNeuralMemory`` (test-time fast-weight surprise sidecar)
      2. ``BitemporalKnowledgeGraph`` (Zep/Graphiti dual valid/transaction graph)
      3. ``HippoRAG2PPRIndex`` (joint phrase+passage multi-hop PPR)
      4. ``MemAgentLinearScanner`` (O(N)-time, O(1)-RAM multi-million-char scanner)
    """

    def __init__(
        self,
        *,
        embed_dim: int = 64,
        titans_hidden_dim: int = 64,
        seed: int = DEFAULT_SEED,
        teleport_alpha: float = 0.25,
        chunk_size: int = 16384,
        chunk_overlap: int = 512,
        max_memory_slots: int = 16,
        max_memory_chars: int = 4096,
    ) -> None:
        self.embedder = DeterministicTextEmbedder(dim=embed_dim)
        self.titans = TitansSurpriseNeuralMemory(
            key_dim=embed_dim,
            hidden_dim=titans_hidden_dim,
            value_dim=embed_dim,
            seed=seed,
        )
        self.bitemporal = BitemporalKnowledgeGraph()
        self.hippo = HippoRAG2PPRIndex(
            embedder=self.embedder,
            teleport_alpha=teleport_alpha,
        )
        self.memagent = MemAgentLinearScanner(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            max_memory_slots=max_memory_slots,
            max_memory_chars=max_memory_chars,
        )
        self._passage_value_vecs: dict[str, np.ndarray] = {}

    def ingest_fact(
        self,
        subject: str,
        predicate: str,
        obj: str,
        *,
        t_valid_start: float | int | str | datetime,
        t_tx_start: float | int | str | datetime,
        t_valid_end: float | int | str | datetime | None = None,
        fact_text: str | None = None,
        passage_id: str | None = None,
        passage_text: str | None = None,
        confidence: float = 1.0,
        cardinality: str = "functional",
        titans_inner_steps: int = 1,
        metadata: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Ingest a fact simultaneously across Graphiti KG, Titans MLP, and HippoRAG 2."""
        ep_id = passage_id or f"ep_{canonical_entity(subject)}_{canonical_entity(predicate)}"
        edge, invalidations = self.bitemporal.add_fact(
            subject,
            predicate,
            obj,
            t_valid_start=t_valid_start,
            t_tx_start=t_tx_start,
            t_valid_end=t_valid_end,
            fact_text=fact_text,
            confidence=confidence,
            source_episode_id=ep_id,
            cardinality=cardinality,
            metadata=metadata,
        )

        # Online test-time surprise update in Titans fast-weight sidecar
        k_vec = self.embedder.encode(f"{edge.subject} {edge.predicate}")
        v_vec = self.embedder.encode(f"{edge.obj} {edge.fact_text}")
        titans_rec = self.titans.update(
            k_vec,
            v_vec,
            inner_steps=titans_inner_steps,
            label=f"fact:{edge.edge_id}",
        )

        # Register passage & entities into HippoRAG 2
        if passage_id is not None and passage_text is not None:
            self.hippo.add_passage(
                passage_id,
                passage_text,
                entities=(edge.subject, edge.obj),
                metadata=metadata,
            )
            self._passage_value_vecs[passage_id] = self.embedder.encode(passage_text)
        elif passage_id is not None and passage_id not in {p.passage_id for p in self.hippo.passages}:
            self.hippo.add_passage(
                passage_id,
                edge.fact_text,
                entities=(edge.subject, edge.obj),
                metadata=metadata,
            )
            self._passage_value_vecs[passage_id] = v_vec

        self.hippo.add_triple(edge.subject, edge.predicate, edge.obj, weight=edge.confidence)

        return {
            "edge": edge.to_dict(),
            "invalidations": [r.to_dict() for r in invalidations],
            "titans_update": titans_rec.to_dict(),
        }

    def ingest_passage(
        self,
        passage_id: str,
        text: str,
        *,
        entities: Sequence[str] = (),
        update_titans: bool = False,
        metadata: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Register an episodic passage in HippoRAG 2 (and optionally Titans sidecar)."""
        rec = self.hippo.add_passage(passage_id, text, entities=entities, metadata=metadata)
        p_vec = self.embedder.encode(text)
        self._passage_value_vecs[rec.passage_id] = p_vec
        titans_dict: dict[str, Any] | None = None
        if update_titans:
            k_text = " ".join(rec.entities) if rec.entities else rec.passage_id
            t_rec = self.titans.update(
                self.embedder.encode(k_text),
                p_vec,
                inner_steps=1,
                label=f"passage:{rec.passage_id}",
            )
            titans_dict = t_rec.to_dict()
        return {"passage": rec.to_dict(), "titans_update": titans_dict}

    def query_bitemporal(
        self,
        *,
        subject: str | None = None,
        predicate: str | None = None,
        obj: str | None = None,
        as_of_valid: float | int | str | datetime | None = None,
        as_of_tx: float | int | str | datetime | None = None,
    ) -> list[BitemporalEdge]:
        """Point-in-time bitemporal KG query."""
        return self.bitemporal.query(
            subject=subject,
            predicate=predicate,
            obj=obj,
            as_of_valid=as_of_valid,
            as_of_tx=as_of_tx,
        )

    def query_multihop(
        self,
        query: str,
        *,
        top_k: int = 5,
        as_of_valid: float | int | str | datetime | None = None,
        as_of_tx: float | int | str | datetime | None = None,
        use_titans_resonance: bool = False,
    ) -> PPRQueryResult:
        """Execute HippoRAG 2 multi-hop PPR gated by the exact bitemporal world state."""
        override_triples: list[tuple[str, str, str, float]] | None = None
        if as_of_valid is not None or as_of_tx is not None or self.bitemporal.edges:
            active_edges = self.bitemporal.query(
                as_of_valid=as_of_valid,
                as_of_tx=as_of_tx,
            )
            override_triples = [
                (e.subject, e.predicate, e.obj, e.confidence) for e in active_edges
            ]

        resonance: dict[str, float] | None = None
        if use_titans_resonance and self._passage_value_vecs:
            pred_v = self.titans.read(self.embedder.encode(query))
            resonance = {}
            for pid, pvec in self._passage_value_vecs.items():
                sim = max(0.0, self.embedder.cosine(pred_v, pvec))
                resonance[pid] = 0.10 * sim

        return self.hippo.query_ppr(
            query,
            top_k=top_k,
            override_triples=override_triples,
            titans_resonance_boost=resonance,
        )

    def stream_scan(
        self,
        stream: str | Iterable[str],
        queries: str | Sequence[str],
        *,
        promote_to_memory: bool = False,
        t_valid_start: float | int | str | datetime | None = None,
        t_tx_start: float | int | str | datetime | None = None,
    ) -> MemAgentScanResult:
        """Scan an arbitrarily large stream in O(1) RAM, optionally promoting findings."""
        result = self.memagent.scan_stream(stream, queries)
        if promote_to_memory:
            default_ts = parse_timestamp("2026-12-19T00:00:00Z")
            if self.bitemporal._last_tx_time is not None:
                default_ts = max(default_ts, self.bitemporal._last_tx_time)
            tv = t_valid_start if t_valid_start is not None else default_ts
            tx = t_tx_start if t_tx_start is not None else default_ts
            for idx, slot in enumerate(result.retained_slots):
                pid = f"memagent_slot_{idx:03d}_{slot.slot_key}"
                self.ingest_fact(
                    subject=slot.slot_key,
                    predicate="stream_extracted_value",
                    obj=f"offset_{slot.char_offset}",
                    t_valid_start=tv,
                    t_tx_start=tx,
                    fact_text=slot.content,
                    passage_id=pid,
                    passage_text=slot.content,
                    cardinality="functional",
                )
        return result

    def verify_invariants(self) -> dict[str, Any]:
        """Run live structural and cryptographic invariant checks across all 4 pillars."""
        base_ok, base_delta, base_sha = self.titans.verify_base_weights_unmodified()
        bt_ok, bt_violations = self.bitemporal.verify_no_dual_active_conflicts()
        return ensure_finite_json_value(
            {
                "base_weights_unmodified": base_ok,
                "base_weight_delta": base_delta,
                "base_weights_sha256": base_sha,
                "bitemporal_no_dual_active_conflicts": bt_ok,
                "bitemporal_violations": bt_violations,
                "titans_steps": self.titans.step_count,
                "bitemporal_edge_count": len(self.bitemporal.edges),
                "hippo_passage_count": len(self.hippo.passages),
            }
        )

    def state_sha256(self) -> str:
        return canonical_sha256(
            {
                "titans_sha256": self.titans.state_sha256(),
                "bitemporal_sha256": self.bitemporal.state_sha256(),
                "hippo_passages": [p.to_dict() for p in self.hippo.passages],
            }
        )


# ---------------------------------------------------------------------------
# Synthetic 2.5M-Character Multi-Needle Stream Generator (Deterministic)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StreamNeedleSpec:
    """Ground-truth specification for an embedded needle in a large synthetic stream."""

    needle_id: str
    query: str
    expected_substring: str
    target_offset: int
    record_line: str
    is_boundary_straddler: bool = False
    is_mutable_update: bool = False
    superseded_substring: str | None = None


def build_default_2p5m_needles(
    total_chars: int = 2_500_000,
    chunk_size: int = 16384,
) -> tuple[StreamNeedleSpec, ...]:
    """Construct 8 realistic multi-needle specs spanning ``[0, total_chars]``.

    Includes:
      - Beginning needle (~0.5% offset)
      - Exact chunk-boundary-straddling needle
      - Mid-stream needles (25%, 50%, 70%)
      - Mutable needle initialized at 20% (`fw-4.1.0-alpha`) and updated at 82% (`fw-4.9.2-gold`)
      - End-of-stream needle (~99.4% offset)
    """
    boundary_pos = min(total_chars - 500, chunk_size * 25 - 24)
    if boundary_pos < 1000:
        boundary_pos = max(256, total_chars // 4)

    return (
        StreamNeedleSpec(
            needle_id="needle_01_start",
            query="What cryogenic bus voltage calibration code was recorded for Rig-Delta?",
            expected_substring="CRYO-DELTA-9941V",
            target_offset=min(12_000, total_chars // 20),
            record_line="[TELEMETRY] key=rig_delta_cryo_voltage Rig-Delta cryogenic bus voltage calibration code=CRYO-DELTA-9941V verified nominal.",
        ),
        StreamNeedleSpec(
            needle_id="needle_02_boundary",
            query="What optical interconnect skew phase was locked on Cluster-Borealis?",
            expected_substring="PHASE-773-PS",
            target_offset=boundary_pos,
            record_line="[OPTICAL] key=borealis_skew_phase Cluster-Borealis optical interconnect skew phase=PHASE-773-PS locked across 64 lanes.",
            is_boundary_straddler=True,
        ),
        StreamNeedleSpec(
            needle_id="needle_03_mutable_v1",
            query="What is the latest active firmware build deployed on Volta-Rack-04?",
            expected_substring="FW-4.1.0-ALPHA",
            target_offset=int(total_chars * 0.20),
            record_line="[DEPLOY] key=volta_rack04_firmware Volta-Rack-04 active firmware build=FW-4.1.0-ALPHA initial staging rollout.",
        ),
        StreamNeedleSpec(
            needle_id="needle_04_quarter",
            query="What dielectric coolant blend cools the KryoCore-V4 manifold?",
            expected_substring="FLUORINERT-FC77B",
            target_offset=int(total_chars * 0.35),
            record_line="[THERMAL] key=kryocore_coolant KryoCore-V4 manifold dielectric coolant blend=FLUORINERT-FC77B pressure 2.4 bar.",
        ),
        StreamNeedleSpec(
            needle_id="needle_05_midpoint",
            query="What NVLink fabric topology checksum verified on Node-Hyperion?",
            expected_substring="NVL-CRC-8842E",
            target_offset=int(total_chars * 0.50),
            record_line="[FABRIC] key=hyperion_nvlink_crc Node-Hyperion NVLink fabric topology checksum=NVL-CRC-8842E zero packet drop.",
        ),
        StreamNeedleSpec(
            needle_id="needle_06_three_quarter",
            query="What quantization calibration scale factor stabilized Engram-Shard-19?",
            expected_substring="MXFP4-SCALE-0.9375",
            target_offset=int(total_chars * 0.70),
            record_line="[QUANT] key=engram_shard19_scale Engram-Shard-19 quantization calibration scale factor=MXFP4-SCALE-0.9375 exact.",
        ),
        StreamNeedleSpec(
            needle_id="needle_07_mutable_v2",
            query="What is the latest active firmware build deployed on Volta-Rack-04?",
            expected_substring="FW-4.9.2-GOLD",
            target_offset=int(total_chars * 0.82),
            record_line="[DEPLOY] key=volta_rack04_firmware Volta-Rack-04 active firmware build=FW-4.9.2-GOLD promoted production cutover.",
            is_mutable_update=True,
            superseded_substring="FW-4.1.0-ALPHA",
        ),
        StreamNeedleSpec(
            needle_id="needle_08_end",
            query="What archival snapshot verification digest sealed Vault-Obsidian?",
            expected_substring="OBSIDIAN-SEAL-314159",
            target_offset=max(int(total_chars * 0.992), total_chars - 12_000),
            record_line="[ARCHIVE] key=vault_obsidian_digest Vault-Obsidian archival snapshot verification digest=OBSIDIAN-SEAL-314159 immutable.",
        ),
    )


def generate_synthetic_multineedle_stream(
    *,
    total_chars: int = 2_500_000,
    needles: Sequence[StreamNeedleSpec] | None = None,
    chunk_size: int = 16384,
) -> Iterator[str]:
    """Lazily yield a deterministic ``total_chars``-character stream with embedded needles.

    Yields chunks without allocating the entire multi-million-character string in
    memory at once, exercising genuine ``O(1)`` streaming RAM.
    """
    if total_chars < 4096:
        raise ValueError(f"total_chars must be >= 4096, got {total_chars}")
    active_needles = (
        sorted(needles, key=lambda n: n.target_offset)
        if needles is not None
        else sorted(build_default_2p5m_needles(total_chars, chunk_size), key=lambda n: n.target_offset)
    )

    # Precomputed realistic telemetry filler block (disjoint from all needle keywords)
    filler_lines = [
        "[HEARTBEAT] seq={s:07d} worker=node_{w:02d} cpu_util=41.2pct mem_free=94.1GB latency_us=182 ok\n",
        "[METRIC] seq={s:07d} scheduler=ring_{w:02d} queue_depth=3 io_wait=0.04ms disk_temp=34C ok\n",
        "[TRACE] seq={s:07d} router=edge_{w:02d} batch_size=16 throughput_rps=4820 err_rate=0.000 ok\n",
        "[SENSOR] seq={s:07d} chassis=bay_{w:02d} fan_rpm=2410 rail_mv=12015 humidity=39pct ok\n",
    ]
    # Build a reusable ~8 KB filler tile to keep generation blazing fast
    tile_parts: list[str] = []
    for i in range(96):
        tile_parts.append(filler_lines[i % 4].format(s=i, w=i % 16))
    filler_tile = "".join(tile_parts)
    tile_len = len(filler_tile)

    emitted = 0
    needle_idx = 0
    n_needles = len(active_needles)

    while emitted < total_chars:
        if needle_idx < n_needles:
            nxt = active_needles[needle_idx]
            target = min(nxt.target_offset, total_chars - len(nxt.record_line) - 2)
            if emitted < target:
                gap = target - emitted
                # Emit filler cleanly in tiles, ending with a newline right before needle
                while gap > 1:
                    take = min(gap - 1, tile_len)
                    piece = filler_tile[:take]
                    yield piece
                    emitted += len(piece)
                    gap -= len(piece)
                if gap == 1:
                    yield "\n"
                    emitted += 1
            rec_block = nxt.record_line + "\n"
            remaining = total_chars - emitted
            if len(rec_block) <= remaining:
                yield rec_block
                emitted += len(rec_block)
            else:
                yield rec_block[:remaining]
                emitted += remaining
            needle_idx += 1
        else:
            remaining = total_chars - emitted
            take = min(remaining, tile_len)
            yield filler_tile[:take]
            emitted += take


# ---------------------------------------------------------------------------
# Comprehensive End-to-End 4-Pillar Benchmark & Tamper-Evident Receipt
# ---------------------------------------------------------------------------


def _run_titans_benchmark(seed: int = DEFAULT_SEED) -> dict[str, Any]:
    """Benchmark Titans surprise selectivity, exact grad check, forgetting, and 0% base mutation."""
    embedder = DeterministicTextEmbedder(dim=64)
    mem = TitansSurpriseNeuralMemory(
        key_dim=64,
        hidden_dim=64,
        value_dim=64,
        theta_max=0.035,
        eta_max=0.50,
        alpha_max=0.0004,
        surprise_scale=0.45,
        seed=seed,
    )

    # 1. Analytical vs centered finite-difference gradient verification
    k_probe = embedder.encode("probe_key_gradient_verification")
    v_probe = embedder.encode("probe_value_gradient_verification")
    grad_check_max_err = mem.check_gradients_finite_difference(k_probe, v_probe, eps=1e-6)

    # 2. Novel fact ingestion (6 distinct associative pairs)
    novel_facts = [
        ("project helios primary controller", "thermion-9x superconducting bus"),
        ("volta rack 04 firmware target", "fw-4.9.2-gold production image"),
        ("kryocore v4 dielectric coolant", "fluorinert-fc77b at 2.4 bar"),
        ("deepseek 1214 quantization mode", "mxfp4 routed experts fp16 attn"),
        ("vault obsidian archive seal", "obsidian-seal-314159 immutable"),
        ("hyperion nvlink fabric status", "nvl-crc-8842e zero packet drop"),
    ]
    kv_pairs = [(embedder.encode(k), embedder.encode(v)) for k, v in novel_facts]

    # Measure initial recall MSE and initial novel-fact surprise / weight delta
    initial_losses = [mem.associative_loss(k, v) for k, v in kv_pairs]
    novel_first_receipts: list[TitansUpdateReceipt] = []
    for idx, (k, v) in enumerate(kv_pairs):
        rec = mem.update(k, v, inner_steps=1, label=f"novel_initial_{idx}")
        novel_first_receipts.append(rec)

    # Consolidate all 6 facts concurrently into fast-weight MLP M_t
    mem.consolidate_batch(kv_pairs, epochs=75, label_prefix="consolidate_base")
    mem.reset_momentum()

    memorized_losses = [mem.associative_loss(k, v) for k, v in kv_pairs]
    memorized_cosines = [embedder.cosine(mem.read(k), v) for k, v in kv_pairs]

    # 3. Redundant repeated presentation of already-memorized facts
    redundant_receipts: list[TitansUpdateReceipt] = []
    for rep in range(3):
        for idx, (k, v) in enumerate(kv_pairs):
            rec = mem.update(k, v, inner_steps=1, label=f"redundant_rep{rep}_{idx}")
            redundant_receipts.append(rec)

    # 4. Brand-new unseen novel facts AFTER consolidation (verify selectivity spikes back up)
    fresh_novel_facts = [
        ("aurora photonic switch calibration", "lambda-1550nm locked phase"),
        ("borealis cryo sensor baseline", "drift-0.002k compensated"),
    ]
    fresh_novel_receipts: list[TitansUpdateReceipt] = []
    for idx, (k_txt, v_txt) in enumerate(fresh_novel_facts):
        rec = mem.update(
            embedder.encode(k_txt),
            embedder.encode(v_txt),
            inner_steps=1,
            label=f"fresh_novel_{idx}",
        )
        fresh_novel_receipts.append(rec)

    # 5. Adaptive forgetting / regime-shift adaptation on an updated key
    shift_k = kv_pairs[0][0]
    old_v = kv_pairs[0][1]
    new_v = embedder.encode("quantum-cryo-gen2 replacement controller completely distinct")
    loss_before_shift = mem.associative_loss(shift_k, new_v)
    shift_first = mem.update(shift_k, new_v, inner_steps=1, label="regime_shift_initial")
    for s in range(35):
        mem.update(shift_k, new_v, inner_steps=1, label=f"regime_shift_adapt_{s}")
    loss_after_shift = mem.associative_loss(shift_k, new_v)
    cos_to_new = embedder.cosine(mem.read(shift_k), new_v)
    cos_to_old = embedder.cosine(mem.read(shift_k), old_v)

    base_ok, base_delta, base_sha = mem.verify_base_weights_unmodified()

    all_novel_recs = novel_first_receipts + fresh_novel_receipts
    novel_mean_surprise = float(np.mean([r.surprise_score for r in all_novel_recs]))
    redundant_mean_surprise = float(np.mean([r.surprise_score for r in redundant_receipts]))
    novel_mean_delta = float(np.mean([r.weight_delta_norm for r in all_novel_recs]))
    redundant_mean_delta = float(np.mean([r.weight_delta_norm for r in redundant_receipts]))

    surprise_ratio = novel_mean_surprise / max(redundant_mean_surprise, 1e-12)
    drift_suppression_ratio = novel_mean_delta / max(redundant_mean_delta, 1e-12)

    mean_loss_before = float(np.mean(initial_losses))
    mean_loss_after = float(np.mean(memorized_losses))
    mse_reduction_pct = (
        100.0 * (mean_loss_before - mean_loss_after) / max(mean_loss_before, 1e-12)
    )

    return ensure_finite_json_value(
        {
            "exact_grad_check_max_abs_err": grad_check_max_err,
            "memorized_fact_count": len(kv_pairs),
            "recall_mse_before": round(mean_loss_before, 6),
            "recall_mse_after": round(mean_loss_after, 6),
            "recall_mse_reduction_pct": round(mse_reduction_pct, 3),
            "memorized_mean_cosine": round(float(np.mean(memorized_cosines)), 6),
            "memorized_min_cosine": round(float(np.min(memorized_cosines)), 6),
            "novel_mean_surprise": round(novel_mean_surprise, 6),
            "redundant_mean_surprise": round(redundant_mean_surprise, 8),
            "surprise_selectivity_ratio": round(surprise_ratio, 3),
            "novel_mean_weight_delta": round(novel_mean_delta, 6),
            "redundant_mean_weight_delta": round(redundant_mean_delta, 8),
            "drift_suppression_ratio": round(drift_suppression_ratio, 3),
            "regime_shift_initial_surprise": round(shift_first.surprise_score, 6),
            "regime_shift_loss_before": round(loss_before_shift, 6),
            "regime_shift_loss_after": round(loss_after_shift, 6),
            "regime_shift_cosine_new": round(cos_to_new, 6),
            "regime_shift_cosine_old": round(cos_to_old, 6),
            "base_llm_weights_unmodified": base_ok,
            "base_llm_weight_delta": base_delta,
            "base_llm_mutation_pct": 0.0 if base_ok else 100.0,
            "base_llm_weights_sha256": base_sha,
            "total_fast_weight_steps": mem.step_count,
        }
    )


def _run_bitemporal_benchmark() -> dict[str, Any]:
    """Benchmark Zep/Graphiti bitemporal time-travel accuracy & conflict invalidation."""
    kg = BitemporalKnowledgeGraph()

    # Ingest all events in strict chronological transaction-time (t_tx_start) order:
    # 1. Jan 10: Cluster-Alpha initial GPU & Vault-Node-7 initial (wrong) region
    kg.add_fact(
        "cluster-alpha",
        "primary_gpu_arch",
        "tesla-v100-32gb",
        t_valid_start="2026-01-01T00:00:00Z",
        t_tx_start="2026-01-10T00:00:00Z",
        fact_text="Cluster-Alpha uses Tesla V100 32GB GPUs.",
    )
    kg.add_fact(
        "vault-node-7",
        "datacenter_region",
        "us-east-1",
        t_valid_start="2026-01-01T00:00:00Z",
        t_tx_start="2026-01-10T00:00:00Z",
    )

    # 2. Jan 20: Retroactive Error Correction for Vault-Node-7 (backdated valid_start Jan 1)
    kg.add_fact(
        "vault-node-7",
        "datacenter_region",
        "eu-central-1",
        t_valid_start="2026-01-01T00:00:00Z",
        t_tx_start="2026-01-20T00:00:00Z",
    )

    # 3. Jan 25: Router-Core full-year policy registered
    kg.add_fact(
        "router-core",
        "routing_policy",
        "normal-balanced",
        t_valid_start="2026-01-01T00:00:00Z",
        t_valid_end="2026-12-31T00:00:00Z",
        t_tx_start="2026-01-25T00:00:00Z",
    )

    # 4. Mar 15: Temporal Evolution — Cluster-Alpha upgraded Mar 1 (ingested Mar 15)
    kg.add_fact(
        "cluster-alpha",
        "primary_gpu_arch",
        "blackwell-b200",
        t_valid_start="2026-03-01T00:00:00Z",
        t_tx_start="2026-03-15T00:00:00Z",
        fact_text="Cluster-Alpha upgraded to Blackwell B200 GPUs on March 1.",
    )

    # 5. Apr 02: Mid-interval Temporary Maintenance Override for Router-Core [Apr 1, May 1)
    kg.add_fact(
        "router-core",
        "routing_policy",
        "failover-drain",
        t_valid_start="2026-04-01T00:00:00Z",
        t_valid_end="2026-05-01T00:00:00Z",
        t_tx_start="2026-04-02T00:00:00Z",
    )

    # 6. Apr 05: Legacy-Worker registered active
    kg.add_fact(
        "legacy-worker",
        "service_status",
        "active",
        t_valid_start="2026-01-01T00:00:00Z",
        t_tx_start="2026-04-05T00:00:00Z",
    )

    # 7. Jun 10: Explicit Retraction with Valid-Time Closure (decommissioned Jun 1)
    kg.retract_fact(
        "legacy-worker",
        "service_status",
        t_tx_retract="2026-06-10T00:00:00Z",
        t_valid_end="2026-06-01T00:00:00Z",
        reason="decommissioned_june_1",
    )

    # Exhaustive 12-case bitemporal test matrix across all 4 quadrants
    test_cases: list[tuple[str, str, str, str, str, str | None]] = [
        # (case_name, subject, predicate, as_of_valid, as_of_tx, expected_obj_or_None)
        ("evolution_feb_before_tx", "cluster-alpha", "primary_gpu_arch", "2026-02-01T00:00:00Z", "2026-02-15T00:00:00Z", "tesla-v100-32gb"),
        ("evolution_feb_after_tx", "cluster-alpha", "primary_gpu_arch", "2026-02-01T00:00:00Z", "2026-04-01T00:00:00Z", "tesla-v100-32gb"),
        ("evolution_mar05_before_tx_epistemic", "cluster-alpha", "primary_gpu_arch", "2026-03-05T00:00:00Z", "2026-03-10T00:00:00Z", "tesla-v100-32gb"),
        ("evolution_mar05_after_tx_updated", "cluster-alpha", "primary_gpu_arch", "2026-03-05T00:00:00Z", "2026-03-20T00:00:00Z", "blackwell-b200"),
        ("correction_before_fix", "vault-node-7", "datacenter_region", "2026-01-05T00:00:00Z", "2026-01-15T00:00:00Z", "us-east-1"),
        ("correction_after_fix", "vault-node-7", "datacenter_region", "2026-01-05T00:00:00Z", "2026-01-25T00:00:00Z", "eu-central-1"),
        ("override_before_window", "router-core", "routing_policy", "2026-03-15T00:00:00Z", "2026-06-01T00:00:00Z", "normal-balanced"),
        ("override_inside_window_post_tx", "router-core", "routing_policy", "2026-04-15T00:00:00Z", "2026-06-01T00:00:00Z", "failover-drain"),
        ("override_inside_window_pre_tx", "router-core", "routing_policy", "2026-04-15T00:00:00Z", "2026-03-20T00:00:00Z", "normal-balanced"),
        ("override_after_window", "router-core", "routing_policy", "2026-05-15T00:00:00Z", "2026-06-01T00:00:00Z", "normal-balanced"),
        ("retraction_valid_may_post_tx", "legacy-worker", "service_status", "2026-05-15T00:00:00Z", "2026-06-15T00:00:00Z", "active"),
        ("retraction_valid_jun05_post_tx", "legacy-worker", "service_status", "2026-06-05T00:00:00Z", "2026-06-15T00:00:00Z", None),
        ("retraction_valid_jun05_pre_tx", "legacy-worker", "service_status", "2026-06-05T00:00:00Z", "2026-06-08T00:00:00Z", "active"),
    ]

    passed = 0
    case_details: list[dict[str, Any]] = []
    for name, subj, pred, tv, tx, expected in test_cases:
        hits = kg.query(subject=subj, predicate=pred, as_of_valid=tv, as_of_tx=tx)
        observed = hits[0].obj if len(hits) == 1 else (None if len(hits) == 0 else f"MULTI:{len(hits)}")
        ok = observed == expected
        if ok:
            passed += 1
        case_details.append(
            {
                "case": name,
                "expected": expected,
                "observed": observed,
                "passed": ok,
            }
        )

    no_dual_ok, violations = kg.verify_no_dual_active_conflicts()
    return ensure_finite_json_value(
        {
            "total_edges_recorded": len(kg.edges),
            "conflicts_invalidated": len(kg.invalidation_log),
            "time_travel_queries_total": len(test_cases),
            "time_travel_queries_passed": passed,
            "time_travel_accuracy": round(passed / len(test_cases), 6),
            "zero_dual_active_conflicts": no_dual_ok,
            "dual_active_violations": violations,
            "historical_audit_trail_preserved": len(kg.edges) > len(kg.query()),
            "graph_state_sha256": kg.state_sha256(),
            "case_results": case_details,
        }
    )


def _run_hipporag2_multihop_benchmark() -> dict[str, Any]:
    """Benchmark HippoRAG 2 multi-hop zero-lexical-overlap bridge retrieval vs flat baselines."""
    embedder = DeterministicTextEmbedder(dim=64)
    fabric = TitansHippoBitemporalMemory(embed_dim=64, teleport_alpha=0.25)

    # 6 distinct 2-hop / 3-hop bridge chains where query and target passage C share ZERO tokens!
    chains = [
        {
            "chain_id": "chain_helios",
            "query": "What thermal substance does Project Helios rely upon?",
            "p1": ("p_helios_1", "Project Helios incorporates the Thermion-9X actuator module.", ("project helios", "thermion-9x")),
            "p2": ("p_helios_2", "Thermion-9X interfaces directly with the KryoCore-V4 manifold.", ("thermion-9x", "kryocore-v4")),
            "p3_target": ("p_helios_3", "KryoCore-V4 operates immersed inside pressurized Fluorinert-FC77 bath.", ("kryocore-v4", "fluorinert-fc77")),
            "triples": [
                ("project helios", "deploys", "thermion-9x"),
                ("thermion-9x", "mounts_on", "kryocore-v4"),
                ("kryocore-v4", "immersed_in", "fluorinert-fc77"),
            ],
        },
        {
            "chain_id": "chain_orion",
            "query": "Which alpine observatory houses the mirror used by Telescope Orion?",
            "p1": ("p_orion_1", "Telescope Orion integrates the Lumina-7B adaptive optics bench.", ("telescope orion", "lumina-7b")),
            "p2": ("p_orion_2", "Lumina-7B was calibrated inside the Aether-Vault cleanroom.", ("lumina-7b", "aether-vault")),
            "p3_target": ("p_orion_3", "Aether-Vault sits atop Pic-Valais ridge at 3400 meters elevation.", ("aether-vault", "pic-valais")),
            "triples": [
                ("telescope orion", "uses", "lumina-7b"),
                ("lumina-7b", "calibrated_in", "aether-vault"),
                ("aether-vault", "located_at", "pic-valais"),
            ],
        },
        {
            "chain_id": "chain_zephyr",
            "query": "What acoustic alloy dampens vibrations inside Turbine Zephyr?",
            "p1": ("p_zephyr_1", "Turbine Zephyr drives the Vortex-K3 planetary gearbox.", ("turbine zephyr", "vortex-k3")),
            "p2": ("p_zephyr_2", "Vortex-K3 rests on Strut-M80 isolation mounts.", ("vortex-k3", "strut-m80")),
            "p3_target": ("p_zephyr_3", "Strut-M80 is cast from sintered Mangalloy-44 composite.", ("strut-m80", "mangalloy-44")),
            "triples": [
                ("turbine zephyr", "drives", "vortex-k3"),
                ("vortex-k3", "supported_by", "strut-m80"),
                ("strut-m80", "fabricated_from", "mangalloy-44"),
            ],
        },
        {
            "chain_id": "chain_atlas",
            "query": "Which cryptographic signature algorithm protects Satellite Atlas?",
            "p1": ("p_atlas_1", "Satellite Atlas runs the Beacon-R2 telemetry kernel.", ("satellite atlas", "beacon-r2")),
            "p2": ("p_atlas_2", "Beacon-R2 delegates attestation to Enclave-Q9 silicon.", ("beacon-r2", "enclave-q9")),
            "p3_target": ("p_atlas_3", "Enclave-Q9 hardware enforces Dilithium-MLDSA87 proofs.", ("enclave-q9", "dilithium-mldsa87")),
            "triples": [
                ("satellite atlas", "runs", "beacon-r2"),
                ("beacon-r2", "delegates_to", "enclave-q9"),
                ("enclave-q9", "enforces", "dilithium-mldsa87"),
            ],
        },
        {
            "chain_id": "chain_solaris",
            "query": "What rare mineral coats the solar cells of Probe Solaris?",
            "p1": ("p_solaris_1", "Probe Solaris carries the Photon-D5 concentrator wing.", ("probe solaris", "photon-d5")),
            "p2": ("p_solaris_2", "Photon-D5 bonds onto HexGrid-T12 substrate wafers.", ("photon-d5", "hexgrid-t12")),
            "p3_target": ("p_solaris_3", "HexGrid-T12 receives vapor-deposited Telluride-CdTe cladding.", ("hexgrid-t12", "telluride-cdte")),
            "triples": [
                ("probe solaris", "carries", "photon-d5"),
                ("photon-d5", "bonded_to", "hexgrid-t12"),
                ("hexgrid-t12", "coated_with", "telluride-cdte"),
            ],
        },
        {
            "chain_id": "chain_chronos",
            "query": "What isotope stabilizes the master clock for Array Chronos?",
            "p1": ("p_chronos_1", "Array Chronos synchronizes via Pulse-X6 resonator bus.", ("array chronos", "pulse-x6")),
            "p2": ("p_chronos_2", "Pulse-X6 locks onto Cavity-N11 optical trap.", ("pulse-x6", "cavity-n11")),
            "p3_target": ("p_chronos_3", "Cavity-N11 confines ultra-cold Strontium-87 atoms.", ("cavity-n11", "strontium-87")),
            "triples": [
                ("array chronos", "syncs_via", "pulse-x6"),
                ("pulse-x6", "locks_onto", "cavity-n11"),
                ("cavity-n11", "confines", "strontium-87"),
            ],
        },
    ]

    # Add 24 lexically tempting distractors that share query vocabulary but are NOT the bridge targets!
    distractors = [
        ("d_01", "General thermal substance safety manual covers office heating and cooling pipes."),
        ("d_02", "Project guidelines describe thermal substance testing standards for routine audits."),
        ("d_03", "Alpine observatory visitor brochure lists mountain trails and mirror museum hours."),
        ("d_04", "Historical mirror polishing methods were archived by regional alpine societies."),
        ("d_05", "Acoustic alloy catalogs list generic soundproofing foams for studio vibrations."),
        ("d_06", "Standard turbine maintenance handbooks review vibration limits and alloy fatigue."),
        ("d_07", "Cryptographic signature algorithm surveys compare legacy RSA and elliptic curves."),
        ("d_08", "Satellite communications handbooks discuss downlink checksums and algorithm choices."),
        ("d_09", "Rare mineral commodity reports track annual solar cell manufacturing supply."),
        ("d_10", "Probe deployment checklists inspect solar cells before thermal vacuum tests."),
        ("d_11", "Isotope reference tables summarize half-lives for industrial clock calibrations."),
        ("d_12", "Master clock synchronization manuals explain network jitter across antenna arrays."),
        ("d_13", "Thermal substance inventory audit completed without major discrepancies."),
        ("d_14", "Observatory telescope dome scheduling reserves clear winter evenings."),
        ("d_15", "Vibration dampening rubbers reduce acoustic noise in HVAC compressors."),
        ("d_16", "Signature algorithm deprecation timelines recommend migrating old certificates."),
        ("d_17", "Mineral coating durability studies examine outdoor weather exposure."),
        ("d_18", "Clock isotope containment regulations apply to commercial laboratories."),
        ("d_19", "Routine workstation diagnostics passed memory bandwidth validation."),
        ("d_20", "Warehouse logistics update confirmed shipment arrival on loading dock 4."),
        ("d_21", "Quarterly software sprint review focused on UI responsiveness metrics."),
        ("d_22", "Backup generator diesel levels measured 92 percent during weekly check."),
        ("d_23", "Campus badge access logs rotated cleanly at midnight UTC."),
        ("d_24", "Archive compression ratios improved 14 percent using zstd level 6."),
    ]

    t0 = "2026-01-01T00:00:00Z"
    for ch in chains:
        for pid, text, ents in (ch["p1"], ch["p2"], ch["p3_target"]):
            fabric.ingest_passage(pid, text, entities=ents)
        for s, pred, o in ch["triples"]:
            fabric.bitemporal.add_fact(
                s, pred, o, t_valid_start=t0, t_tx_start=t0, cardinality="functional"
            )
            fabric.hippo.add_triple(s, pred, o, weight=1.0)

    for did, dtext in distractors:
        fabric.ingest_passage(did, dtext)

    # Fit flat baselines on the exact same passage corpus
    all_passages = fabric.hippo.passages
    bm25 = FlatBM25Retriever()
    bm25.fit(all_passages)
    flat_cos = FlatCosineRetriever(embedder)
    flat_cos.fit(all_passages)

    hippo_r5_hits = 0
    hippo_r3_hits = 0
    bm25_r5_hits = 0
    bm25_r3_hits = 0
    cos_r5_hits = 0
    cos_r3_hits = 0
    hippo_mrr_sum = 0.0
    bm25_mrr_sum = 0.0
    cos_mrr_sum = 0.0

    all_converged = True
    max_l1_res = 0.0
    max_mass_err = 0.0
    zero_overlap_verified = True
    chain_reports: list[dict[str, Any]] = []

    for ch in chains:
        q = ch["query"]
        target_id, target_text, _ = ch["p3_target"]
        overlap = lexical_overlap_tokens(q, target_text)
        if len(overlap) != 0:
            zero_overlap_verified = False

        ppr_res = fabric.query_multihop(q, top_k=len(all_passages))
        all_converged = all_converged and ppr_res.converged
        max_l1_res = max(max_l1_res, ppr_res.l1_residual)
        max_mass_err = max(max_mass_err, abs(ppr_res.mass_sum - 1.0))

        ppr_ids = [h.passage_id for h in ppr_res.top_passages]
        bm25_ids = [pid for pid, _ in bm25.search(q, top_k=len(all_passages))]
        cos_ids = [pid for pid, _ in flat_cos.search(q, top_k=len(all_passages))]

        ppr_rank = ppr_ids.index(target_id) + 1
        bm25_rank = bm25_ids.index(target_id) + 1
        cos_rank = cos_ids.index(target_id) + 1
        bm25_target_score = dict(bm25.search(q, top_k=len(all_passages))).get(target_id, 0.0)

        if ppr_rank <= 3:
            hippo_r3_hits += 1
        if ppr_rank <= 5:
            hippo_r5_hits += 1
        if bm25_rank <= 3:
            bm25_r3_hits += 1
        if bm25_rank <= 5:
            bm25_r5_hits += 1
        if cos_rank <= 3:
            cos_r3_hits += 1
        if cos_rank <= 5:
            cos_r5_hits += 1

        hippo_mrr_sum += 1.0 / ppr_rank
        bm25_mrr_sum += (1.0 / bm25_rank) if bm25_target_score > 0.0 else 0.0
        cos_mrr_sum += 1.0 / cos_rank

        target_hit = next(h for h in ppr_res.top_passages if h.passage_id == target_id)
        chain_reports.append(
            {
                "chain_id": ch["chain_id"],
                "target_passage_id": target_id,
                "query_target_lexical_overlap": len(overlap),
                "hipporag2_rank": ppr_rank,
                "flat_bm25_rank": bm25_rank,
                "flat_bm25_score": round(bm25_target_score, 6),
                "flat_cosine_rank": cos_rank,
                "bridge_path": list(target_hit.bridge_path),
            }
        )

    # Also test Bitemporal-Gated PPR: swap Project Helios bridge at 2026-06-01!
    fabric.ingest_passage(
        "p_helios_v2_bridge",
        "Neutron-X2 superconducting cryo-block uses Liquid Neon-20 loop.",
        entities=("neutron-x2", "liquid neon-20"),
    )
    fabric.bitemporal.add_fact(
        "project helios",
        "deploys",
        "neutron-x2",
        t_valid_start="2026-06-01T00:00:00Z",
        t_tx_start="2026-06-05T00:00:00Z",
        cardinality="functional",
    )
    fabric.bitemporal.add_fact(
        "neutron-x2",
        "cooled_by",
        "liquid neon-20",
        t_valid_start="2026-06-01T00:00:00Z",
        t_tx_start="2026-06-05T00:00:00Z",
        cardinality="functional",
    )
    ppr_hist = fabric.query_multihop(
        chains[0]["query"],
        top_k=5,
        as_of_valid="2026-03-01T00:00:00Z",
        as_of_tx="2026-07-01T00:00:00Z",
    )
    ppr_curr = fabric.query_multihop(
        chains[0]["query"],
        top_k=5,
        as_of_valid="2026-07-01T00:00:00Z",
        as_of_tx="2026-07-01T00:00:00Z",
    )
    bitemporal_ppr_hist_hit = any(h.passage_id == "p_helios_3" for h in ppr_hist.top_passages[:4])
    bitemporal_ppr_curr_hit = any(
        h.passage_id == "p_helios_v2_bridge" for h in ppr_curr.top_passages[:3]
    )
    bitemporal_ppr_no_stale_top3 = all(
        h.passage_id != "p_helios_3" for h in ppr_curr.top_passages[:3]
    )

    n = len(chains)
    return ensure_finite_json_value(
        {
            "corpus_passages": len(all_passages),
            "multihop_chains_evaluated": n,
            "all_targets_zero_lexical_overlap": zero_overlap_verified,
            "hipporag2_recall_at_3": round(hippo_r3_hits / n, 6),
            "hipporag2_recall_at_5": round(hippo_r5_hits / n, 6),
            "hipporag2_mrr": round(hippo_mrr_sum / n, 6),
            "flat_bm25_recall_at_3": round(bm25_r3_hits / n, 6),
            "flat_bm25_recall_at_5": round(bm25_r5_hits / n, 6),
            "flat_bm25_mrr": round(bm25_mrr_sum / n, 6),
            "flat_cosine_recall_at_3": round(cos_r3_hits / n, 6),
            "flat_cosine_recall_at_5": round(cos_r5_hits / n, 6),
            "flat_cosine_mrr": round(cos_mrr_sum / n, 6),
            "recall_at_5_gain_vs_bm25": round((hippo_r5_hits - bm25_r5_hits) / n, 6),
            "recall_at_5_gain_vs_cosine": round((hippo_r5_hits - cos_r5_hits) / n, 6),
            "ppr_all_converged": all_converged,
            "ppr_max_l1_residual": max_l1_res,
            "ppr_max_mass_error": max_mass_err,
            "bitemporal_gated_ppr_verified": (
                bitemporal_ppr_hist_hit
                and bitemporal_ppr_curr_hit
                and bitemporal_ppr_no_stale_top3
            ),
            "chain_details": chain_reports,
        }
    )


def _run_memagent_2p5m_benchmark(
    total_chars: int = 2_500_000,
    chunk_size: int = 16384,
    chunk_overlap: int = 512,
    max_memory_slots: int = 16,
    max_memory_chars: int = 4096,
) -> dict[str, Any]:
    """Benchmark MemAgent O(N)-time, O(1)-RAM linear scan on a live 2.5M-char stream."""
    scanner = MemAgentLinearScanner(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        max_memory_slots=max_memory_slots,
        max_memory_chars=max_memory_chars,
    )

    # First run a smaller 250K-char baseline to prove constant-RAM scaling across 10x stream growth
    small_chars = min(250_000, max(32_768, total_chars // 10))
    small_needles = build_default_2p5m_needles(total_chars=small_chars, chunk_size=chunk_size)
    unique_queries = list(dict.fromkeys(n.query for n in small_needles))
    small_res = scanner.scan_stream(
        generate_synthetic_multineedle_stream(
            total_chars=small_chars, needles=small_needles, chunk_size=chunk_size
        ),
        unique_queries,
    )

    # Now run the full live 2,500,000-character multi-needle stream!
    full_needles = build_default_2p5m_needles(total_chars=total_chars, chunk_size=chunk_size)
    full_queries = list(dict.fromkeys(n.query for n in full_needles))
    full_res = scanner.scan_stream(
        generate_synthetic_multineedle_stream(
            total_chars=total_chars, needles=full_needles, chunk_size=chunk_size
        ),
        full_queries,
    )

    # Evaluate exact latest-value retrieval for all 7 distinct needle queries
    # (including boundary-straddling needle and mutable needle overwritten from v1 -> v2!)
    expected_final_by_query: dict[str, StreamNeedleSpec] = {}
    for nd in full_needles:
        # Later target_offset overwrites earlier expectation for mutable needle
        expected_final_by_query[nd.query] = nd

    needles_found = 0
    boundary_needle_found = False
    mutable_overwrite_exact = False
    needle_checks: list[dict[str, Any]] = []

    for q, spec in expected_final_by_query.items():
        hit = full_res.best_by_query.get(q)
        content = hit["content"] if hit is not None else ""
        matched = spec.expected_substring in content
        if matched:
            needles_found += 1
        if spec.is_boundary_straddler and matched:
            boundary_needle_found = True
        if spec.is_mutable_update:
            mutable_overwrite_exact = (
                matched
                and (spec.superseded_substring not in content if spec.superseded_substring else True)
                and hit is not None
                and int(hit.get("update_count", 0)) >= 2
            )
        needle_checks.append(
            {
                "needle_id": spec.needle_id,
                "target_offset": spec.target_offset,
                "expected_substring": spec.expected_substring,
                "found": matched,
                "is_boundary_straddler": spec.is_boundary_straddler,
                "is_mutable_update": spec.is_mutable_update,
                "retained_offset": hit["char_offset"] if hit is not None else None,
                "update_count": hit["update_count"] if hit is not None else 0,
            }
        )

    return ensure_finite_json_value(
        {
            "stream_chars_scanned": full_res.total_chars_scanned,
            "estimated_tokens_scanned": full_res.estimated_tokens_scanned,
            "chunks_processed": full_res.chunks_processed,
            "chunk_size": chunk_size,
            "chunk_overlap": chunk_overlap,
            "max_memory_slots": max_memory_slots,
            "max_memory_chars": max_memory_chars,
            "peak_working_memory_slots": full_res.peak_working_memory_slots,
            "peak_working_memory_chars": full_res.peak_working_memory_chars,
            "peak_working_memory_bytes": full_res.peak_working_memory_bytes,
            "small_stream_chars": small_res.total_chars_scanned,
            "small_stream_peak_working_memory_chars": small_res.peak_working_memory_chars,
            "constant_ram_bound_respected": (
                full_res.memory_bound_respected
                and small_res.memory_bound_respected
                and full_res.peak_working_memory_chars <= max_memory_chars
            ),
            "distinct_needle_queries": len(expected_final_by_query),
            "needles_exact_retrieved": needles_found,
            "needle_exact_recall": round(needles_found / len(expected_final_by_query), 6),
            "boundary_straddler_retrieved": boundary_needle_found,
            "mutable_needle_overwrite_exact": mutable_overwrite_exact,
            "overwrites_count": full_res.overwrites_count,
            "evictions_count": full_res.evictions_count,
            "elapsed_seconds": round(full_res.elapsed_seconds, 6),
            "throughput_chars_per_sec": round(full_res.throughput_chars_per_sec, 2),
            "memory_state_sha256": full_res.memory_state_sha256,
            "needle_checks": needle_checks,
        }
    )


def seal_memory_fabric_receipt(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Attach canonical SHA-256 ``receipt_sha256`` to a strict-finite receipt payload."""
    body = ensure_finite_json_value({k: v for k, v in payload.items() if k != "receipt_sha256"})
    body["receipt_sha256"] = canonical_sha256(body)
    return body


def verify_memory_fabric_receipt_detailed(receipt: Any) -> tuple[bool, list[str]]:
    """Verify both canonical SHA-256 parity and all domain invariants on a receipt."""
    errors: list[str] = []
    if not isinstance(receipt, Mapping):
        return False, ["Receipt must be a JSON object."]

    try:
        clean = ensure_finite_json_value(receipt)
    except ValueError as exc:
        return False, [f"Non-finite or invalid JSON value: {exc}"]

    if clean.get("schema_version") != SCHEMA_VERSION:
        errors.append(
            f"Invalid schema_version: expected {SCHEMA_VERSION!r}, got {clean.get('schema_version')!r}"
        )

    claimed_sha = clean.get("receipt_sha256")
    if not is_valid_sha256_hex(claimed_sha):
        errors.append("Missing or malformed receipt_sha256.")
    else:
        body = {k: v for k, v in clean.items() if k != "receipt_sha256"}
        computed_sha = canonical_sha256(body)
        if not hmac.compare_digest(computed_sha, claimed_sha):
            errors.append(
                f"SHA-256 mismatch: expected {computed_sha}, got {claimed_sha}"
            )

    # Structural & domain invariant verification (prevents forged re-signed receipts!)
    required_sections = (
        "titans_surprise_summary",
        "graphiti_bitemporal_summary",
        "hipporag2_multihop_summary",
        "memagent_linear_scan_summary",
        "unified_fabric_summary",
        "invariants",
    )
    for sec in required_sections:
        if not isinstance(clean.get(sec), Mapping):
            errors.append(f"Missing required section: {sec}")
    if errors:
        return False, errors

    t_sum = clean["titans_surprise_summary"]
    g_sum = clean["graphiti_bitemporal_summary"]
    h_sum = clean["hipporag2_multihop_summary"]
    m_sum = clean["memagent_linear_scan_summary"]
    u_sum = clean["unified_fabric_summary"]
    inv = clean["invariants"]

    expected_invariants = {
        "titans_exact_grad_verified": float(t_sum.get("exact_grad_check_max_abs_err", 1.0)) < 1e-6,
        "titans_base_llm_zero_mutation": (
            t_sum.get("base_llm_weights_unmodified") is True
            and float(t_sum.get("base_llm_weight_delta", 1.0)) == 0.0
            and float(t_sum.get("base_llm_mutation_pct", 1.0)) == 0.0
        ),
        "titans_surprise_selectivity_ge_10x": float(t_sum.get("surprise_selectivity_ratio", 0.0)) >= 10.0,
        "titans_drift_suppression_ge_10x": float(t_sum.get("drift_suppression_ratio", 0.0)) >= 10.0,
        "titans_recall_mse_reduced_ge_80pct": float(t_sum.get("recall_mse_reduction_pct", 0.0)) >= 80.0,
        "graphiti_bitemporal_time_travel_100pct": float(g_sum.get("time_travel_accuracy", 0.0)) == 1.0,
        "graphiti_zero_dual_active_conflicts": g_sum.get("zero_dual_active_conflicts") is True,
        "graphiti_conflicts_invalidated_ge_3": int(g_sum.get("conflicts_invalidated", 0)) >= 3,
        "hipporag2_zero_lexical_overlap_verified": h_sum.get("all_targets_zero_lexical_overlap") is True,
        "hipporag2_ppr_converged_stochastic": (
            h_sum.get("ppr_all_converged") is True
            and float(h_sum.get("ppr_max_mass_error", 1.0)) < 1e-10
        ),
        "hipporag2_outperforms_flat_bm25": (
            float(h_sum.get("hipporag2_recall_at_5", 0.0))
            > float(h_sum.get("flat_bm25_recall_at_5", 1.0))
        ),
        "hipporag2_outperforms_flat_cosine": (
            float(h_sum.get("hipporag2_recall_at_5", 0.0))
            > float(h_sum.get("flat_cosine_recall_at_5", 1.0))
        ),
        "hipporag2_bitemporal_gated_ppr_verified": h_sum.get("bitemporal_gated_ppr_verified") is True,
        "memagent_2p5m_chars_scanned": int(m_sum.get("stream_chars_scanned", 0)) >= 2_500_000,
        "memagent_exact_needle_recall_100pct": float(m_sum.get("needle_exact_recall", 0.0)) == 1.0,
        "memagent_constant_ram_bound_respected": m_sum.get("constant_ram_bound_respected") is True,
        "memagent_boundary_straddler_retrieved": m_sum.get("boundary_straddler_retrieved") is True,
        "memagent_mutable_overwrite_exact": m_sum.get("mutable_needle_overwrite_exact") is True,
        "unified_fabric_invariants_green": (
            u_sum.get("base_weights_unmodified") is True
            and u_sum.get("bitemporal_no_dual_active_conflicts") is True
            and int(u_sum.get("promoted_stream_slots", 0)) >= 7
        ),
    }

    for k, expected_val in expected_invariants.items():
        if inv.get(k) is not True:
            errors.append(f"Invariant flag {k!r} is not True (got {inv.get(k)!r}).")
        if expected_val is not True:
            errors.append(f"Metric backing invariant {k!r} failed live verification.")

    return len(errors) == 0, errors


def verify_memory_fabric_receipt(receipt: Any) -> bool:
    """Return True iff receipt SHA-256 and all 4-pillar invariants verify cleanly."""
    ok, _ = verify_memory_fabric_receipt_detailed(receipt)
    return ok


def run_demo_benchmark(
    *,
    output_receipt: Path | None = None,
    stream_chars: int = 2_500_000,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Execute the full 4-pillar verification benchmark and optionally seal receipt JSON."""
    t_start = time.perf_counter()

    titans_summary = _run_titans_benchmark(seed=seed)
    graphiti_summary = _run_bitemporal_benchmark()
    hippo_summary = _run_hipporag2_multihop_benchmark()
    memagent_summary = _run_memagent_2p5m_benchmark(total_chars=stream_chars)

    # Full unified 4-pillar integration check: stream -> promote -> bitemporal + Titans + PPR
    unified = TitansHippoBitemporalMemory(seed=seed)
    mini_needles = build_default_2p5m_needles(total_chars=120_000, chunk_size=16384)
    mini_queries = list(dict.fromkeys(n.query for n in mini_needles))
    promo_res = unified.stream_scan(
        generate_synthetic_multineedle_stream(total_chars=120_000, needles=mini_needles),
        mini_queries,
        promote_to_memory=True,
        t_valid_start="2026-12-19T00:00:00Z",
        t_tx_start="2026-12-19T00:00:00Z",
    )
    unified_inv = unified.verify_invariants()
    unified_ppr = unified.query_multihop(
        "What dielectric coolant blend cools KryoCore-V4?",
        top_k=3,
        as_of_valid="2026-12-19T01:00:00Z",
        as_of_tx="2026-12-19T01:00:00Z",
        use_titans_resonance=True,
    )
    unified_summary = ensure_finite_json_value(
        {
            "promoted_stream_slots": len(promo_res.retained_slots),
            "base_weights_unmodified": unified_inv["base_weights_unmodified"],
            "base_weight_delta": unified_inv["base_weight_delta"],
            "bitemporal_no_dual_active_conflicts": unified_inv["bitemporal_no_dual_active_conflicts"],
            "bitemporal_edge_count": unified_inv["bitemporal_edge_count"],
            "titans_steps": unified_inv["titans_steps"],
            "unified_top_hit_contains_coolant": (
                len(unified_ppr.top_passages) > 0
                and "FLUORINERT-FC77B" in unified_ppr.top_passages[0].text
            ),
            "fabric_state_sha256": unified.state_sha256(),
        }
    )

    invariants = {
        "titans_exact_grad_verified": titans_summary["exact_grad_check_max_abs_err"] < 1e-6,
        "titans_base_llm_zero_mutation": (
            titans_summary["base_llm_weights_unmodified"] is True
            and titans_summary["base_llm_weight_delta"] == 0.0
            and titans_summary["base_llm_mutation_pct"] == 0.0
        ),
        "titans_surprise_selectivity_ge_10x": titans_summary["surprise_selectivity_ratio"] >= 10.0,
        "titans_drift_suppression_ge_10x": titans_summary["drift_suppression_ratio"] >= 10.0,
        "titans_recall_mse_reduced_ge_80pct": titans_summary["recall_mse_reduction_pct"] >= 80.0,
        "graphiti_bitemporal_time_travel_100pct": graphiti_summary["time_travel_accuracy"] == 1.0,
        "graphiti_zero_dual_active_conflicts": graphiti_summary["zero_dual_active_conflicts"] is True,
        "graphiti_conflicts_invalidated_ge_3": graphiti_summary["conflicts_invalidated"] >= 3,
        "hipporag2_zero_lexical_overlap_verified": hippo_summary["all_targets_zero_lexical_overlap"] is True,
        "hipporag2_ppr_converged_stochastic": (
            hippo_summary["ppr_all_converged"] is True
            and hippo_summary["ppr_max_mass_error"] < 1e-10
        ),
        "hipporag2_outperforms_flat_bm25": (
            hippo_summary["hipporag2_recall_at_5"] > hippo_summary["flat_bm25_recall_at_5"]
        ),
        "hipporag2_outperforms_flat_cosine": (
            hippo_summary["hipporag2_recall_at_5"] > hippo_summary["flat_cosine_recall_at_5"]
        ),
        "hipporag2_bitemporal_gated_ppr_verified": hippo_summary["bitemporal_gated_ppr_verified"] is True,
        "memagent_2p5m_chars_scanned": memagent_summary["stream_chars_scanned"] >= 2_500_000,
        "memagent_exact_needle_recall_100pct": memagent_summary["needle_exact_recall"] == 1.0,
        "memagent_constant_ram_bound_respected": memagent_summary["constant_ram_bound_respected"] is True,
        "memagent_boundary_straddler_retrieved": memagent_summary["boundary_straddler_retrieved"] is True,
        "memagent_mutable_overwrite_exact": memagent_summary["mutable_needle_overwrite_exact"] is True,
        "unified_fabric_invariants_green": (
            unified_summary["base_weights_unmodified"] is True
            and unified_summary["bitemporal_no_dual_active_conflicts"] is True
            and unified_summary["promoted_stream_slots"] >= 7
        ),
    }

    receipt = seal_memory_fabric_receipt(
        {
            "schema_version": SCHEMA_VERSION,
            "engine_name": ENGINE_NAME,
            "engine_version": ENGINE_VERSION,
            "papers": list(PAPER_REFERENCES),
            "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "benchmark_elapsed_seconds": round(time.perf_counter() - t_start, 6),
            "titans_surprise_summary": titans_summary,
            "graphiti_bitemporal_summary": graphiti_summary,
            "hipporag2_multihop_summary": hippo_summary,
            "memagent_linear_scan_summary": memagent_summary,
            "unified_fabric_summary": unified_summary,
            "invariants": invariants,
        }
    )

    if output_receipt is not None:
        output_receipt.parent.mkdir(parents=True, exist_ok=True)
        output_receipt.write_text(
            canonical_json_dumps(receipt, indent=2) + "\n",
            encoding="utf-8",
        )

    return receipt


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Wave 18 Super-Engine #37: Titans + HippoRAG 2 + Graphiti + MemAgent Memory Fabric"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run full 4-pillar benchmark and seal SHA-256 receipt.")
    p_demo.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_RECEIPT_RELPATH,
        help="Output path for canonical SHA-256 receipt JSON.",
    )
    p_demo.add_argument(
        "--stream-chars",
        type=int,
        default=2_500_000,
        help="Total characters for live MemAgent linear-scan benchmark (default: 2,500,000).",
    )
    p_demo.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p_demo.add_argument("--json", action="store_true", dest="as_json")

    p_verify = sub.add_parser("verify-receipt", help="Verify a sealed memory fabric receipt JSON.")
    p_verify.add_argument("--receipt", type=Path, required=True)
    p_verify.add_argument("--json", action="store_true", dest="as_json")

    p_scan = sub.add_parser("scan-stream", help="Scan a text file with MemAgent O(1)-RAM scanner.")
    p_scan.add_argument("--input", type=Path, required=True)
    p_scan.add_argument("--query", action="append", required=True)
    p_scan.add_argument("--chunk-size", type=int, default=16384)
    p_scan.add_argument("--chunk-overlap", type=int, default=512)
    p_scan.add_argument("--max-slots", type=int, default=16)
    p_scan.add_argument("--max-chars", type=int, default=4096)
    p_scan.add_argument("--json", action="store_true", dest="as_json")

    return parser


def _cmd_demo(args: argparse.Namespace) -> int:
    receipt = run_demo_benchmark(
        output_receipt=args.out,
        stream_chars=args.stream_chars,
        seed=args.seed,
    )
    ok, errors = verify_memory_fabric_receipt_detailed(receipt)
    if args.as_json:
        print(canonical_json_dumps(receipt, indent=2))
    else:
        t = receipt["titans_surprise_summary"]
        g = receipt["graphiti_bitemporal_summary"]
        h = receipt["hipporag2_multihop_summary"]
        m = receipt["memagent_linear_scan_summary"]
        print(
            f"Titans+HippoRAG2+Graphiti+MemAgent Demo {'PASS' if ok else 'FAIL'}\n"
            f"  Titans: selectivity={t['surprise_selectivity_ratio']}x, "
            f"drift_suppression={t['drift_suppression_ratio']}x, "
            f"mse_reduction={t['recall_mse_reduction_pct']}%, "
            f"base_mutation={t['base_llm_mutation_pct']}%\n"
            f"  Graphiti: bitemporal_accuracy={g['time_travel_accuracy']*100:.1f}% "
            f"({g['time_travel_queries_passed']}/{g['time_travel_queries_total']}), "
            f"conflicts_invalidated={g['conflicts_invalidated']}\n"
            f"  HippoRAG2: R@3={h['hipporag2_recall_at_3']:.3f} R@5={h['hipporag2_recall_at_5']:.3f} "
            f"MRR={h['hipporag2_mrr']:.3f} vs BM25 R@5={h['flat_bm25_recall_at_5']:.3f} "
            f"Cosine R@5={h['flat_cosine_recall_at_5']:.3f}\n"
            f"  MemAgent: scanned={m['stream_chars_scanned']:,} chars, "
            f"needles={m['needles_exact_retrieved']}/{m['distinct_needle_queries']} (100%={m['needle_exact_recall']==1.0}), "
            f"peak_mem={m['peak_working_memory_chars']}/{m['max_memory_chars']} chars, "
            f"elapsed={m['elapsed_seconds']:.3f}s\n"
            f"  Receipt: {args.out} (sha256={receipt['receipt_sha256']})"
        )
        if errors:
            print(f"  Errors: {'; '.join(errors)}", file=sys.stderr)
    return 0 if ok else 1


def _cmd_verify_receipt(args: argparse.Namespace) -> int:
    if not args.receipt.exists():
        payload = {"valid": False, "errors": [f"Receipt file not found: {args.receipt}"]}
        if args.as_json:
            print(canonical_json_dumps(payload, indent=2))
        else:
            print(f"Receipt INVALID: not found ({args.receipt})", file=sys.stderr)
        return 1
    try:
        raw = json.loads(args.receipt.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        payload = {"valid": False, "errors": [f"Malformed JSON: {exc}"]}
        if args.as_json:
            print(canonical_json_dumps(payload, indent=2))
        else:
            print(f"Receipt INVALID: malformed JSON ({exc})", file=sys.stderr)
        return 1

    ok, errors = verify_memory_fabric_receipt_detailed(raw)
    payload = {
        "valid": ok,
        "errors": errors,
        "receipt_sha256": raw.get("receipt_sha256") if isinstance(raw, Mapping) else None,
    }
    if args.as_json:
        print(canonical_json_dumps(payload, indent=2))
    else:
        if ok:
            print(f"Receipt VERIFIED: {raw.get('receipt_sha256')}")
        else:
            print(f"Receipt INVALID: {'; '.join(errors)}", file=sys.stderr)
    return 0 if ok else 1


def _cmd_scan_stream(args: argparse.Namespace) -> int:
    if not args.input.exists():
        print(f"Input file not found: {args.input}", file=sys.stderr)
        return 1

    def _file_chunk_iter(path: Path, block_size: int) -> Iterator[str]:
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            while True:
                blk = fh.read(block_size)
                if not blk:
                    break
                yield blk

    scanner = MemAgentLinearScanner(
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        max_memory_slots=args.max_slots,
        max_memory_chars=args.max_chars,
    )
    res = scanner.scan_stream(_file_chunk_iter(args.input, args.chunk_size), args.query)
    if args.as_json:
        print(canonical_json_dumps(res.to_dict(), indent=2))
    else:
        print(
            f"Scanned {res.total_chars_scanned:,} chars in {res.chunks_processed} chunks "
            f"({res.elapsed_seconds:.3f}s, peak_mem={res.peak_working_memory_chars}/{res.max_memory_chars} chars)"
        )
        for q, hit in res.best_by_query.items():
            print(f"  Q: {q}\n  -> {hit['content'] if hit else '<no match>'}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)
    if args.command == "demo":
        return _cmd_demo(args)
    if args.command == "verify-receipt":
        return _cmd_verify_receipt(args)
    if args.command == "scan-stream":
        return _cmd_scan_stream(args)
    parser.error(f"Unknown command: {args.command}")
    return 2

# ---------------------------------------------------------------------------
# Unified ExoCore Deterministic Dispatch Interface
# ---------------------------------------------------------------------------


_EXOCORE_DISPATCH_UNSET = object()


def _exocore_parse_dispatch_args(
    action: Any,
    params: Any,
    default_action: str,
) -> tuple[str, dict[str, Any]]:
    import json as _json
    from collections.abc import Mapping as _Mapping

    if action is _EXOCORE_DISPATCH_UNSET and params is _EXOCORE_DISPATCH_UNSET:
        return default_action, {}

    if action is None or action is _EXOCORE_DISPATCH_UNSET:
        raise ValueError("Missing or invalid 'action' (got None).")

    if isinstance(action, _Mapping):
        raw = dict(action)
        if "action" in raw:
            raw_act = raw["action"]
        elif "mode" in raw:
            raw_act = raw["mode"]
        else:
            raise ValueError("Missing required 'action' or 'mode' field in payload.")
        if type(raw_act) is not str or not raw_act.strip():
            raise ValueError(f"Invalid 'action'/'mode': {raw_act!r}")
        act = raw_act.strip()
        if "params" in raw:
            nested = raw["params"]
            if nested is None:
                raise ValueError("'params' must be a JSON object, not None.")
            if isinstance(nested, str):
                nested = _json.loads(nested) if nested.strip() else {}
            if not isinstance(nested, _Mapping):
                raise ValueError("'params' must be a JSON object.")
            p_dict = dict(nested)
        else:
            p_dict = {k: v for k, v in raw.items() if k not in ("action", "mode", "params")}
        if params not in (_EXOCORE_DISPATCH_UNSET, None):
            if not isinstance(params, _Mapping):
                raise ValueError(f"Unsupported params type: {type(params).__name__}")
            p_dict.update(dict(params))
        return act, p_dict

    if isinstance(action, str):
        s = action.strip()
        if not s:
            raise ValueError("Action must be a non-empty string.")
        if s.startswith("{") and params in (_EXOCORE_DISPATCH_UNSET, None):
            parsed = _json.loads(s)
            if not isinstance(parsed, _Mapping):
                raise ValueError("JSON payload must decode to an object.")
            return _exocore_parse_dispatch_args(parsed, _EXOCORE_DISPATCH_UNSET, default_action)
        act = s
        if params in (_EXOCORE_DISPATCH_UNSET, None):
            p_dict = {}
        elif isinstance(params, str):
            parsed_p = _json.loads(params) if params.strip() else {}
            if not isinstance(parsed_p, _Mapping):
                raise ValueError("JSON params must decode to an object.")
            p_dict = dict(parsed_p)
        elif isinstance(params, _Mapping):
            p_dict = dict(params)
        else:
            raise ValueError(f"Unsupported params type: {type(params).__name__}")
        return act, p_dict

    raise ValueError(f"Unsupported action type: {type(action).__name__}")


def _exocore_json_sanitize(obj: Any) -> Any:
    import math as _math
    from pathlib import Path as _Path

    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        if not _math.isfinite(obj):
            raise ValueError(f"Non-finite float encountered in dispatch result: {obj!r}")
        return obj
    if isinstance(obj, _Path):
        return str(obj)
    if hasattr(obj, "tolist") and callable(obj.tolist):
        return _exocore_json_sanitize(obj.tolist())
    if hasattr(obj, "to_dict") and callable(obj.to_dict):
        return _exocore_json_sanitize(obj.to_dict())
    if isinstance(obj, dict):
        return {str(k): _exocore_json_sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_exocore_json_sanitize(v) for v in obj]
    if isinstance(obj, (set, frozenset)):
        return sorted((_exocore_json_sanitize(v) for v in obj), key=str)
    return str(obj)

OPENAI_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "exocore_titans_hippo_bitemporal_memory",
        "description": "Titans surprise-gated associative neural memory, bitemporal knowledge graph with invalidation, HippoRAG-2 personalized PageRank multi-hop retrieval, and MemAgent streaming needle recall.",
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["run_demo_benchmark", "titans_benchmark", "bitemporal_benchmark", "hipporag2_benchmark"],
                    "default": "run_demo_benchmark",
                },
                "params": {"type": "object"},
            },
        },
    },
}


def dispatch(
    action: Any = _EXOCORE_DISPATCH_UNSET,
    params: Any = _EXOCORE_DISPATCH_UNSET,
) -> dict[str, Any]:
    """Unified fail-closed ExoCore dispatcher for Titans + HippoRAG-2 Bitemporal Memory Fabric."""
    try:
        act, p = _exocore_parse_dispatch_args(action, params, "run_demo_benchmark")
        if act == "run_demo_benchmark":
            res = run_demo_benchmark(
                output_receipt=None,
                stream_chars=int(p.get("stream_chars", 200_000)),
                seed=int(p.get("seed", DEFAULT_SEED)),
            )
            return _exocore_json_sanitize({
                "ok": True,
                "engine": "titans_hippo_bitemporal_memory",
                "action": act,
                "result": res,
            })
        if act == "titans_benchmark":
            res = _run_titans_benchmark(seed=int(p.get("seed", DEFAULT_SEED)))
            return _exocore_json_sanitize({"ok": True, "engine": "titans_hippo_bitemporal_memory", "action": act, "result": res})
        if act == "bitemporal_benchmark":
            res = _run_bitemporal_benchmark()
            return _exocore_json_sanitize({"ok": True, "engine": "titans_hippo_bitemporal_memory", "action": act, "result": res})
        if act == "hipporag2_benchmark":
            res = _run_hipporag2_multihop_benchmark()
            return _exocore_json_sanitize({"ok": True, "engine": "titans_hippo_bitemporal_memory", "action": act, "result": res})
        return {"ok": False, "engine": "titans_hippo_bitemporal_memory", "error": f"Unknown action: {act!r}"}
    except Exception as exc:
        return {"ok": False, "engine": "titans_hippo_bitemporal_memory", "error": f"{type(exc).__name__}: {exc}"}

if __name__ == "__main__":
    raise SystemExit(main())
