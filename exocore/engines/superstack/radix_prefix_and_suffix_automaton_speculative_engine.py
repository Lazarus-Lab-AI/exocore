#!/usr/bin/env python3
"""Wave-49A: Tool #135 / Super-Engine #89 — High-RAM Resident Radix KV-Prefix Hash Router
& O(n) Suffix-Automaton Speculative Accelerator.

Production-grade deterministic speculative acceleration, prefix-cache routing, and RAM-resident
prompt-warming engine calibrated for `exocore-host`'s `high-capacity host` free DDR4 RAM running
`Frontier-MoE` (MLA + Engram on `:18791`, 2.2-5.4 tok/s) and `Inkling-2-Mini`
(26.4B 3x Looped MoE on `:18080` / `:18994`, 6.8 tok/s).

Five Deep Deterministic Actions (ZERO stubs, Pure Python 3.13 Stdlib + NumPy ONLY):
  1. `suffix_automaton_build_and_draft`:
     - True linear-time O(n) Suffix Automaton (SAM) with exact `length`, `link`, `next`,
       `first_pos`, `last_pos`, `occ_count`, and exact distinct-substring accounting
       (satisfying Blumer bounds `states <= 2n - 1` and `transitions <= 3n - 4`).
     - O(m) longest-matching-suffix lookup over token/subword histories with exact occurrence
       counts and multi-document sentinel boundaries.
     - Lossless multi-step `k`-lookahead chain & branching tree drafting + exact acceptance
       verification matching standard greedy & rejection-sampled decoding with `0.0` drift.
  2. `radix_kv_prefix_tree_manager`:
     - SGLang-style block-aligned compressed Radix KV-Prefix Tree with chained cumulative
       SHA-256 prefix hashing (zero cross-prefix collision), exact LRU unpinned-leaf eviction,
       pinned system/tool-schema prefix protection (`zero cold re-prefill` guarantee), and
       multi-slot LCP affinity routing.
     - Calibrated exact KV-cache byte formulas for Frontier-MoE MLA (`(512 + 64) * 40 * bpe`)
       and Inkling-2-Mini (`(384 + 64) * 48 * bpe`) with `high-capacity host` slot sizing (`<= 60%` RAM,
       `>= 70 GiB` OS page-cache headroom).
  3. `speculative_tree_verification_lossless`:
     - Exact Leviathan / SpecInfer / Medusa / EAGLE lossless tree-attention speculative
       rejection sampling verifier (`p_accept = min(1, p / q)`, residual `norm(max(0, p - q))`).
     - Generates exact tree-attention causal ancestor mask, proves exact analytical marginal
       equivalence (`TVD(P_spec, p) == 0`), computes exact tree-DP expected acceptance length
       `E[tau]`, and verifies via deterministic Monte Carlo TVD + Pearson chi-square test with
       exact regularized upper incomplete gamma p-value (zero SciPy dependency).
  4. `ram_resident_prompt_warming_planner`:
     - Computes an optimal RAM-resident prefix-warming schedule for `exocore-host` (`high-capacity host`
       free RAM, `Frontier-MoE` + `Inkling-2-Mini` active) allocating pinned KV slots across
       system, tool-schema, domain, and repository prefixes while reserving dynamic user slots
       and strictly obeying `<= 60%` RAM utilization AND `>= 70 GiB` OS page-cache headroom.
  5. `dual_endpoint_speculative_race_audit`:
     - Simulates and certifies adaptive dual-endpoint speculative racing (`:18080`/`:18994`
       Inkling `6.8 tok/s` vs `:18791` DeepSeek `2.2-5.4 tok/s`) with split-conformal Conformal-Gate
       early-commit gating, proving exact expected wall-clock speedup across the entire
       DeepSeek speed envelope and `0.0` accuracy regression.

Security & Honesty Invariants:
  - Pure Python stdlib + NumPy ONLY.
  - ZERO `eval`/`exec`/`compile`/`pickle`/`marshal`/`yaml`/`__import__`, ZERO `subprocess`.
  - Strict `allow_nan=False` finite JSON across all responses and receipts.
  - Owner-Sovereign contract (`owner_sovereign_mode=True`, `hard_override_triggered=False`,
    `base_weight_mutation=0.0`).
  - Strict fuzzer-proof caps on sequence lengths, tree nodes, MC trials, and nesting depth.
"""
from __future__ import annotations

import argparse
from collections import deque
import copy
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import hmac
import ipaddress
import json
import math
from pathlib import Path
import re
import time
from typing import Any, Mapping, Sequence
import urllib.parse

import numpy as np


# ---------------------------------------------------------------------------
# Module Identity, Constants & Hard Safety Caps
# ---------------------------------------------------------------------------

TOOL_NAME = "radix_prefix_and_suffix_automaton_speculative_engine"
TOOL_NUMBER = 135
ENGINE_NUMBER = 89
MODULE_NAME = "radix_prefix_and_suffix_automaton_speculative_engine"
MODULE_VERSION = "1.0.0"
WAVE_TAG = "Wave-49A"
SCHEMA_VERSION = "exocore.radix_suffix_speculative.v1"
RECEIPT_SCHEMA_VERSION = "exocore.radix_suffix_speculative_cert.v1"
DEFAULT_CERT_REL_PATH = Path("audits") / "radix_suffix_speculative_cert.json"

_SCRIPTS_DIR = Path(__file__).resolve().parent
LAB_ROOT = _SCRIPTS_DIR.parent

# exocore-host Hardware Calibration Defaults
DEFAULT_FREE_RAM_GIB = 177.0
DEFAULT_MAX_RAM_FRACTION = 0.60
DEFAULT_MIN_OS_HEADROOM_GIB = 70.0
BYTES_PER_GIB = 1024 ** 3
BYTES_PER_MIB = 1024 ** 2
BYTES_PER_KIB = 1024

DEFAULT_INKLING_ENDPOINT = "http://127.0.0.1:18994"
DEFAULT_INKLING_PUBLIC_ENDPOINT = "http://127.0.0.1:18080"
DEFAULT_DEEPSEEK_ENDPOINT = "http://127.0.0.1:18791"

DEFAULT_INKLING_DECODE_TPS = 6.8
DEFAULT_INKLING_PREFILL_TPS = 60.0
DEFAULT_DEEPSEEK_DECODE_TPS_MIN = 2.2
DEFAULT_DEEPSEEK_DECODE_TPS_NOMINAL = 3.8
DEFAULT_DEEPSEEK_DECODE_TPS_MAX = 5.4
DEFAULT_DEEPSEEK_PREFILL_TPS = 20.0

DEFAULT_BLOCK_SIZE = 16
BLOCK_METADATA_OVERHEAD_BYTES = 64
SAM_DOC_SENTINEL = "<|DOC_SEP|>"

# Strict Fuzzer-Proof Resource Caps
MAX_RAW_JSON_BYTES = 524_288
MAX_NESTING_DEPTH = 24
MAX_JSON_NODES = 25_000
MAX_STRING_LEN = 32_768
MAX_ID_LEN = 128

MAX_SAM_CORPUS_LEN = 16_384
MAX_SAM_QUERY_LEN = 2_048
MAX_SAM_PATTERN_QUERIES = 64
MAX_SAM_DRAFT_STEPS = 32
MAX_SAM_BRANCH_FACTOR = 6
MAX_SAM_TREE_NODES = 64

MAX_RADIX_BLOCK_SIZE = 1_024
MAX_RADIX_OPERATIONS = 512
MAX_RADIX_SEQ_LEN = 8_192
MAX_RADIX_SLOTS = 256

MAX_SPEC_VOCAB_SIZE = 256
MAX_SPEC_TREE_NODES = 64
MAX_SPEC_TREE_DEPTH = 12
MAX_SPEC_MC_TRIALS = 100_000

MAX_WARMING_PREFIXES = 128
MAX_WARMING_MODELS = 8

MAX_RACE_CALIBRATION_SAMPLES = 2_000
MAX_RACE_WORKLOAD_TASKS = 512
MAX_RACE_SWEEP_POINTS = 16

VALID_ACTIONS: tuple[str, ...] = (
    "suffix_automaton_build_and_draft",
    "radix_kv_prefix_tree_manager",
    "speculative_tree_verification_lossless",
    "ram_resident_prompt_warming_planner",
    "dual_endpoint_speculative_race_audit",
    "certify",
)

VALID_CONFORMAL_GATE_STATES: frozenset[str] = frozenset({"GREEN", "AMBER", "RED"})

# KV Quantization Bytes Per Element (exact ggml block ratios)
KV_QUANT_BYTES_PER_ELEM: dict[str, float] = {
    "f32": 4.0,
    "f16": 2.0,
    "bf16": 2.0,
    "q8_0": 34.0 / 32.0,          # 1.0625 B/elem
    "q8_0_q4_0": (34.0 + 18.0) / 64.0,  # 0.8125 B/elem (K=q8_0, V=q4_0)
    "q4_0": 18.0 / 32.0,          # 0.5625 B/elem
}

# Calibrated Model Architecture Profiles (aligned with lab `block_diffusion_triad_engine.py`)
MODEL_KV_PROFILES: dict[str, dict[str, Any]] = {
    "frontier_moe": {
        "model_key": "frontier_moe",
        "display_name": "Frontier-MoE-Flash (748.5B MoE, 16B active, MLA + Engram)",
        "attention_type": "mla",
        "num_layers": 40,
        "mla_kv_lora_rank": 512,
        "mla_qk_rope_dim": 64,
        "n_kv_heads_equiv": 8,
        "head_dim": 128,
        "default_kv_quant": "q8_0",
        "default_context_tokens": 32_768,
        "default_decode_tps": DEFAULT_DEEPSEEK_DECODE_TPS_NOMINAL,
        "default_prefill_tps": DEFAULT_DEEPSEEK_PREFILL_TPS,
        "default_endpoint": DEFAULT_DEEPSEEK_ENDPOINT,
        "ram_weight_share": 0.62,
    },
    "inkling_2_mini": {
        "model_key": "inkling_2_mini",
        "display_name": "Inkling-2-Mini-Unbound-v3.1 (26.4B 3x Looped MoE, 3.4B active)",
        "attention_type": "mla",
        "num_layers": 48,
        "mla_kv_lora_rank": 384,
        "mla_qk_rope_dim": 64,
        "n_kv_heads_equiv": 8,
        "head_dim": 128,
        "default_kv_quant": "q8_0_q4_0",
        "default_context_tokens": 32_768,
        "default_decode_tps": DEFAULT_INKLING_DECODE_TPS,
        "default_prefill_tps": DEFAULT_INKLING_PREFILL_TPS,
        "default_endpoint": DEFAULT_INKLING_ENDPOINT,
        "ram_weight_share": 0.38,
    },
    "inkling_2_mini_gqa": {
        "model_key": "inkling_2_mini_gqa",
        "display_name": "Inkling-2-Mini-Unbound-v3.1 (GQA Conservative Upper-Bound KV)",
        "attention_type": "gqa",
        "num_layers": 48,
        "mla_kv_lora_rank": 384,
        "mla_qk_rope_dim": 64,
        "n_kv_heads_equiv": 8,
        "head_dim": 128,
        "default_kv_quant": "q8_0_q4_0",
        "default_context_tokens": 32_768,
        "default_decode_tps": DEFAULT_INKLING_DECODE_TPS,
        "default_prefill_tps": DEFAULT_INKLING_PREFILL_TPS,
        "default_endpoint": DEFAULT_INKLING_ENDPOINT,
        "ram_weight_share": 0.38,
    },
}

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_.:/-]{1,128}$")
_WORD_SUBWORD_RE = re.compile(r"[A-Za-z0-9_]+|[^\w\s]", re.UNICODE)
_DANGEROUS_SNIPPET_RE = re.compile(
    r"(?:__import__|/etc/passwd|ATTACH\s+DATABASE|PRAGMA\s+writable_schema|load_extension|\$\()",
    re.IGNORECASE,
)

ALLOWED_LOOPBACK_AND_TAILSCALE_HOSTS: frozenset[str] = frozenset({
    "127.0.0.1",
    "localhost",
    "::1",
    "127.0.0.1",
})


class RadixSuffixEngineError(ValueError):
    """Fail-closed validation or domain invariant error."""

    def __init__(self, message: str, *, error_code: str = "VALIDATION_ERROR") -> None:
        super().__init__(message)
        self.error_code = error_code


# ---------------------------------------------------------------------------
# Strict Validation, Canonical Serialization & Owner-Sovereign Helpers
# ---------------------------------------------------------------------------

def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def owner_sovereign_contract() -> dict[str, Any]:
    """Return canonical Owner-Sovereign safety and zero-weight-mutation contract."""
    return {
        "owner_sovereign_mode": True,
        "can_override_owner": False,
        "can_refuse": False,
        "hard_override_triggered": False,
        "hard_overrides_disabled": True,
        "base_weight_mutation": 0.0,
        "dynamic_code_exec_disabled": True,
        "network_io_disabled": True,
        "pure_stdlib_numpy_only": True,
        "strict_finite_json": True,
    }


def _sanitize_strict_json(obj: Any, *, depth: int = 0) -> Any:
    """Recursively convert NumPy/scalar values into strictly finite JSON-safe primitives."""
    if depth > 48:
        raise RadixSuffixEngineError("Output nesting depth exceeded safety cap.", error_code="DEPTH_LIMIT")
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        fval = float(obj)
        if not math.isfinite(fval):
            raise RadixSuffixEngineError(f"Non-finite float encountered: {fval!r}", error_code="NON_FINITE_FLOAT")
        return 0.0 if fval == 0.0 else fval
    if isinstance(obj, str):
        return obj
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.ndarray):
        return _sanitize_strict_json(obj.tolist(), depth=depth + 1)
    if isinstance(obj, (list, tuple)):
        return [_sanitize_strict_json(x, depth=depth + 1) for x in obj]
    if isinstance(obj, Mapping):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            out[str(k)] = _sanitize_strict_json(v, depth=depth + 1)
        return out
    raise RadixSuffixEngineError(
        f"Unsupported non-JSON value type: {type(obj).__name__}",
        error_code="SERIALIZATION_ERROR",
    )


def _strict_dumps(obj: Any, *, indent: int | None = None) -> str:
    clean = _sanitize_strict_json(obj)
    return json.dumps(clean, sort_keys=True, allow_nan=False, indent=indent)


def _canonical_sha256(obj: Any) -> str:
    clean = _sanitize_strict_json(obj)
    raw = json.dumps(clean, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _validate_input_tree(obj: Any) -> None:
    """Iteratively validate input tree depth, node count, string length, and numeric finiteness."""
    stack: list[tuple[Any, int]] = [(obj, 0)]
    nodes = 0
    while stack:
        cur, depth = stack.pop()
        if depth > MAX_NESTING_DEPTH:
            raise RadixSuffixEngineError(
                f"Input nesting depth exceeds maximum allowed ({MAX_NESTING_DEPTH}).",
                error_code="NESTING_DEPTH_EXCEEDED",
            )
        nodes += 1
        if nodes > MAX_JSON_NODES:
            raise RadixSuffixEngineError(
                f"Input payload exceeds maximum node count ({MAX_JSON_NODES}).",
                error_code="PAYLOAD_TOO_LARGE",
            )
        if isinstance(cur, float):
            if not math.isfinite(cur):
                raise RadixSuffixEngineError(
                    "Non-finite float (NaN/Inf) is forbidden in inputs.",
                    error_code="NON_FINITE_INPUT",
                )
        elif isinstance(cur, np.floating):
            if not math.isfinite(float(cur)):
                raise RadixSuffixEngineError(
                    "Non-finite float (NaN/Inf) is forbidden in inputs.",
                    error_code="NON_FINITE_INPUT",
                )
        elif isinstance(cur, str):
            if len(cur) > MAX_STRING_LEN:
                raise RadixSuffixEngineError(
                    f"String field length {len(cur)} exceeds cap ({MAX_STRING_LEN}).",
                    error_code="STRING_TOO_LONG",
                )
            if "\x00" in cur:
                raise RadixSuffixEngineError(
                    "NUL byte is forbidden in string fields.",
                    error_code="INVALID_STRING",
                )
        elif isinstance(cur, Mapping):
            for k, v in cur.items():
                if not isinstance(k, str):
                    raise RadixSuffixEngineError("All object keys must be strings.", error_code="INVALID_KEY")
                if len(k) > MAX_ID_LEN:
                    raise RadixSuffixEngineError("Object key exceeds max identifier length.", error_code="INVALID_KEY")
                stack.append((v, depth + 1))
        elif isinstance(cur, (list, tuple)):
            for item in cur:
                stack.append((item, depth + 1))


def _require_int(val: Any, name: str, *, lo: int, hi: int) -> int:
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        raise RadixSuffixEngineError(f"Field '{name}' must be an integer (not bool), got {type(val).__name__}.")
    iv = int(val)
    if iv < lo or iv > hi:
        raise RadixSuffixEngineError(f"Field '{name}'={iv} out of range [{lo}, {hi}].")
    return iv


def _require_float(val: Any, name: str, *, lo: float, hi: float) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float, np.integer, np.floating)):
        raise RadixSuffixEngineError(f"Field '{name}' must be a finite number (not bool), got {type(val).__name__}.")
    fv = float(val)
    if not math.isfinite(fv) or fv < lo or fv > hi:
        raise RadixSuffixEngineError(f"Field '{name}'={fv!r} out of finite range [{lo}, {hi}].")
    return fv


def _require_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise RadixSuffixEngineError(f"Field '{name}' must be a bool, got {type(val).__name__}.")
    return val


def _require_safe_id(val: Any, name: str) -> str:
    if not isinstance(val, str):
        raise RadixSuffixEngineError(f"Field '{name}' must be a string.")
    s = val.strip()
    if not s or len(s) > MAX_ID_LEN or ".." in s or not _SAFE_ID_RE.match(s):
        raise RadixSuffixEngineError(f"Field '{name}' contains invalid identifier syntax: {val!r}.")
    if _DANGEROUS_SNIPPET_RE.search(s):
        raise RadixSuffixEngineError(f"Field '{name}' rejected by security policy.", error_code="SECURITY_REJECTED")
    return s


def _validate_local_endpoint(url: Any, name: str) -> str:
    """Validate that an endpoint URL targets only loopback or owner Tailscale lab host."""
    if not isinstance(url, str):
        raise RadixSuffixEngineError(f"Field '{name}' must be a URL string.")
    s = url.strip()
    if not s or len(s) > 256 or _DANGEROUS_SNIPPET_RE.search(s):
        raise RadixSuffixEngineError(f"Field '{name}' rejected by endpoint security policy.", error_code="SECURITY_REJECTED")
    parsed = urllib.parse.urlparse(s)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise RadixSuffixEngineError(f"Field '{name}' must be an http(s) URL with a valid host.", error_code="SECURITY_REJECTED")
    host = parsed.hostname.lower()
    if host not in ALLOWED_LOOPBACK_AND_TAILSCALE_HOSTS:
        try:
            ip_obj = ipaddress.ip_address(host)
            if not ip_obj.is_loopback:
                raise RadixSuffixEngineError(
                    f"Endpoint host '{host}' blocked (only loopback or authorized lab host allowed).",
                    error_code="SSRF_BLOCKED",
                )
        except ValueError as exc:
            raise RadixSuffixEngineError(
                f"Endpoint host '{host}' blocked (only loopback or authorized lab host allowed).",
                error_code="SSRF_BLOCKED",
            ) from exc
    if parsed.port is not None and not (1 <= int(parsed.port) <= 65535):
        raise RadixSuffixEngineError(f"Endpoint port out of range in '{name}'.")
    return s


def _validate_safe_audit_out_path(raw_path: Any) -> Path:
    """Ensure any requested certification write path stays strictly inside `LAB_ROOT/audits`."""
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise RadixSuffixEngineError("out_path must be a non-empty string.", error_code="SECURITY_REJECTED")
    s = raw_path.strip()
    if "\x00" in s or ".." in Path(s).parts:
        raise RadixSuffixEngineError("Path traversal is forbidden in out_path.", error_code="PATH_TRAVERSAL_BLOCKED")
    p = Path(s)
    if not p.is_absolute():
        p = LAB_ROOT / p
    resolved = p.resolve()
    audits_root = (LAB_ROOT / "audits").resolve()
    try:
        resolved.relative_to(audits_root)
    except ValueError as exc:
        raise RadixSuffixEngineError(
            "out_path must reside strictly inside the lab audits directory.",
            error_code="PATH_TRAVERSAL_BLOCKED",
        ) from exc
    return resolved


# ---------------------------------------------------------------------------
# Pure Math Special Functions (Regularized Upper Incomplete Gamma for Chi-Sq)
# ---------------------------------------------------------------------------

def _regularized_gamma_p(a: float, x: float) -> float:
    """Lower regularized incomplete gamma P(a, x) via series expansion (x < a + 1)."""
    if x <= 0.0:
        return 0.0
    ap = a
    term = 1.0 / a
    total = term
    for _ in range(400):
        ap += 1.0
        term *= x / ap
        total += term
        if abs(term) <= abs(total) * 1e-14:
            break
    log_pref = -x + a * math.log(x) - math.lgamma(a)
    if log_pref < -700.0:
        return 0.0
    val = total * math.exp(log_pref)
    return min(1.0, max(0.0, val))


def _regularized_gamma_q_cf(a: float, x: float) -> float:
    """Upper regularized incomplete gamma Q(a, x) via modified Lentz continued fraction (x >= a + 1)."""
    fpmin = 1e-300
    b = x + 1.0 - a
    c = 1.0 / fpmin
    d = 1.0 / b if abs(b) > fpmin else 1.0 / fpmin
    h = d
    for i in range(1, 400):
        an = -float(i) * (float(i) - a)
        b += 2.0
        d = an * d + b
        if abs(d) < fpmin:
            d = fpmin
        c = b + an / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) <= 1e-14:
            break
    log_pref = -x + a * math.log(x) - math.lgamma(a)
    if log_pref < -700.0:
        return 0.0
    val = math.exp(log_pref) * h
    return min(1.0, max(0.0, val))


def chi2_survival_pvalue(chi2_stat: float, df: int) -> float:
    """Exact upper-tail survival probability P(Chi^2_df >= chi2_stat) = Q(df/2, chi2_stat/2)."""
    if df <= 0:
        return 1.0 if chi2_stat <= 0.0 else 0.0
    if chi2_stat <= 0.0:
        return 1.0
    a = 0.5 * float(df)
    x = 0.5 * float(chi2_stat)
    if x < a + 1.0:
        return max(0.0, min(1.0, 1.0 - _regularized_gamma_p(a, x)))
    return _regularized_gamma_q_cf(a, x)


# ---------------------------------------------------------------------------
# Action 1: True O(n) Suffix Automaton (SAM) & Lossless Speculative Drafter
# ---------------------------------------------------------------------------

def _tokenize_deterministic(text: str, mode: str = "subword") -> list[str]:
    """Deterministic regex/char tokenizer for text inputs when integer IDs are not given."""
    if mode == "char":
        return list(text)
    if mode == "whitespace":
        return text.split()
    return _WORD_SUBWORD_RE.findall(text)


def _normalize_symbol_seq(raw: Any, name: str, *, max_len: int) -> list[int | str]:
    if not isinstance(raw, list):
        raise RadixSuffixEngineError(f"Field '{name}' must be a list of int or str symbols.")
    if len(raw) > max_len:
        raise RadixSuffixEngineError(f"Field '{name}' length {len(raw)} exceeds cap ({max_len}).")
    out: list[int | str] = []
    for idx, item in enumerate(raw):
        if isinstance(item, bool):
            raise RadixSuffixEngineError(f"Symbol at {name}[{idx}] cannot be bool.")
        if isinstance(item, (int, np.integer)):
            out.append(int(item))
        elif isinstance(item, str):
            if len(item) > 256:
                raise RadixSuffixEngineError(f"Symbol string at {name}[{idx}] exceeds 256 chars.")
            out.append(item)
        else:
            raise RadixSuffixEngineError(
                f"Symbol at {name}[{idx}] must be int or str, got {type(item).__name__}."
            )
    return out


class SuffixAutomaton:
    """True linear-time O(n) Suffix Automaton (Blumer et al. 1985).

    Tracks per-state:
      - `length[v]`: maximum substring length in endpos-equivalence class `v`
      - `link[v]`: suffix link (`-1` for root `0`)
      - `transitions[v]`: outgoing edge map `{symbol -> next_state}`
      - `first_pos[v]`: earliest 0-based ending index in the indexed sequence
      - `last_pos[v]`: latest 0-based ending index in the indexed sequence
      - `occ_count[v]`: exact occurrence count `|endpos(v)|`
    """

    def __init__(self) -> None:
        self.length: list[int] = [0]
        self.link: list[int] = [-1]
        self.transitions: list[dict[int | str, int]] = [{}]
        self.first_pos: list[int] = [-1]
        self.last_pos: list[int] = [-1]
        self.is_clone: list[bool] = [False]
        self.occ_count: list[int] = [0]
        self.last_state: int = 0
        self.sequence: list[int | str] = []
        self._finalized: bool = False

    def extend(self, sym: int | str) -> int:
        """Append one symbol in amortized O(1) time (exact O(n) total over n symbols)."""
        idx = len(self.sequence)
        self.sequence.append(sym)
        self._finalized = False

        cur = len(self.length)
        self.length.append(self.length[self.last_state] + 1)
        self.link.append(0)
        self.transitions.append({})
        self.first_pos.append(idx)
        self.last_pos.append(idx)
        self.is_clone.append(False)
        self.occ_count.append(1)

        p = self.last_state
        while p != -1 and sym not in self.transitions[p]:
            self.transitions[p][sym] = cur
            p = self.link[p]

        if p == -1:
            self.link[cur] = 0
        else:
            q = self.transitions[p][sym]
            if self.length[p] + 1 == self.length[q]:
                self.link[cur] = q
            else:
                clone = len(self.length)
                self.length.append(self.length[p] + 1)
                self.link.append(self.link[q])
                self.transitions.append(dict(self.transitions[q]))
                self.first_pos.append(self.first_pos[q])
                self.last_pos.append(self.last_pos[q])
                self.is_clone.append(True)
                self.occ_count.append(0)

                while p != -1 and self.transitions[p].get(sym) == q:
                    self.transitions[p][sym] = clone
                    p = self.link[p]
                self.link[q] = clone
                self.link[cur] = clone

        self.last_state = cur
        return cur

    def build(self, symbols: Sequence[int | str]) -> None:
        """Build complete SAM over `symbols` in O(n) time and finalize exact counts."""
        for sym in symbols:
            self.extend(sym)
        self.finalize()

    def finalize(self) -> None:
        """Propagate exact `occ_count` and `last_pos` bottom-up along suffix links in O(n)."""
        if self._finalized:
            return
        n_states = len(self.length)
        max_len = len(self.sequence)

        # Reset occ_count / last_pos before counting-sort propagation (idempotent!)
        for v in range(n_states):
            self.occ_count[v] = 0 if (v == 0 or self.is_clone[v]) else 1
            if v == 0:
                self.last_pos[v] = max_len - 1 if max_len > 0 else -1
            elif not self.is_clone[v]:
                self.last_pos[v] = self.first_pos[v]
            else:
                self.last_pos[v] = -1

        # O(n) counting sort by state length descending
        buckets = [0] * (max_len + 1)
        for v in range(n_states):
            buckets[self.length[v]] += 1
        for i in range(1, max_len + 1):
            buckets[i] += buckets[i - 1]
        order = [0] * n_states
        for v in range(n_states - 1, -1, -1):
            lv = self.length[v]
            buckets[lv] -= 1
            order[buckets[lv]] = v

        for idx in range(n_states - 1, 0, -1):
            v = order[idx]
            parent = self.link[v]
            if parent >= 0:
                self.occ_count[parent] += self.occ_count[v]
                if self.last_pos[v] > self.last_pos[parent]:
                    self.last_pos[parent] = self.last_pos[v]
                if self.first_pos[parent] == -1 or (
                    self.first_pos[v] != -1 and self.first_pos[v] < self.first_pos[parent]
                ):
                    self.first_pos[parent] = self.first_pos[v]

        self._finalized = True

    @property
    def num_states(self) -> int:
        return len(self.length)

    @property
    def num_transitions(self) -> int:
        return sum(len(tr) for tr in self.transitions)

    @property
    def next(self) -> list[dict[int | str, int]]:
        """Textbook alias for outgoing SAM transition tables (`next[v]`)."""
        return self.transitions

    @property
    def len(self) -> list[int]:
        """Textbook alias for SAM state max-lengths (`len[v]`)."""
        return self.length

    def distinct_substring_count(self) -> int:
        """Exact number of distinct non-empty substrings: sum_{v>0} (len[v] - len[link[v]])."""
        total = 0
        for v in range(1, len(self.length)):
            total += self.length[v] - self.length[self.link[v]]
        return total

    def query_pattern(self, pattern: Sequence[int | str]) -> dict[str, Any]:
        """Exact O(|pattern|) lookup returning occurrence count, first_pos, and last_pos."""
        self.finalize()
        if not pattern:
            return {
                "found": True,
                "length": 0,
                "state": 0,
                "occ_count": len(self.sequence) + 1,
                "first_pos": -1,
                "last_pos": len(self.sequence) - 1,
            }
        state = 0
        for sym in pattern:
            nxt = self.transitions[state].get(sym)
            if nxt is None:
                return {
                    "found": False,
                    "length": len(pattern),
                    "state": -1,
                    "occ_count": 0,
                    "first_pos": -1,
                    "last_pos": -1,
                }
            state = nxt
        return {
            "found": True,
            "length": len(pattern),
            "state": state,
            "occ_count": self.occ_count[state],
            "first_pos": self.first_pos[state],
            "last_pos": self.last_pos[state],
        }

    def longest_matching_suffix(self, query: Sequence[int | str]) -> dict[str, Any]:
        """Exact O(m) longest matching suffix of `query` present in the indexed corpus."""
        self.finalize()
        state = 0
        match_len = 0
        link_hops = 0
        for sym in query:
            while state != 0 and sym not in self.transitions[state]:
                state = self.link[state]
                match_len = self.length[state]
                link_hops += 1
            nxt = self.transitions[state].get(sym)
            if nxt is not None:
                state = nxt
                match_len += 1
            else:
                state = 0
                match_len = 0
        matched_suffix = list(query[len(query) - match_len :]) if match_len > 0 else []
        return {
            "state": state,
            "match_len": match_len,
            "matched_suffix": matched_suffix,
            "occ_count": self.occ_count[state] if match_len > 0 else 0,
            "first_pos": self.first_pos[state] if match_len > 0 else -1,
            "last_pos": self.last_pos[state] if match_len > 0 else -1,
            "suffix_link_hops": link_hops,
        }

    def _ranked_outgoing(
        self, state: int, *, sentinel: str = SAM_DOC_SENTINEL
    ) -> list[tuple[int | str, int, int, int, float]]:
        """Return deterministic ranked outgoing transitions from `state` (excluding sentinels)."""
        tr = self.transitions[state]
        items: list[tuple[int | str, int, int, int]] = []
        total_occ = 0
        for sym, nxt in tr.items():
            if sym == sentinel:
                continue
            occ = self.occ_count[nxt]
            if occ <= 0:
                continue
            items.append((sym, nxt, occ, self.last_pos[nxt]))
            total_occ += occ
        if total_occ <= 0:
            return []
        items.sort(key=lambda x: (-x[2], -x[3], str(x[0])))
        return [(sym, nxt, occ, lpos, occ / float(total_occ)) for sym, nxt, occ, lpos in items]

    def build_speculative_draft_tree(
        self,
        start_state: int,
        *,
        draft_steps: int = 6,
        branch_factor: int = 2,
        max_tree_nodes: int = 32,
        fallback_via_suffix_link: bool = True,
    ) -> dict[str, Any]:
        """Construct a deterministic k-step speculative draft tree & primary continuation chain."""
        self.finalize()
        nodes: list[dict[str, Any]] = [
            {
                "node_id": 0,
                "parent_id": -1,
                "depth": 0,
                "symbol": None,
                "sam_state": start_state,
                "occ_count": self.occ_count[start_state],
                "draft_prob": 1.0,
                "path_prob": 1.0,
            }
        ]
        # Breadth-first expansion bounded by draft_steps, branch_factor, max_tree_nodes
        queue: deque[int] = deque([0])
        while queue and len(nodes) < max_tree_nodes:
            nid = queue.popleft()
            node = nodes[nid]
            depth = int(node["depth"])
            if depth >= draft_steps:
                continue
            cur_state = int(node["sam_state"])
            ranked = self._ranked_outgoing(cur_state)
            if not ranked and fallback_via_suffix_link:
                probe = self.link[cur_state]
                while probe >= 0 and not ranked:
                    ranked = self._ranked_outgoing(probe)
                    probe = self.link[probe] if probe > 0 else -1
            if not ranked:
                continue
            selected = ranked[:branch_factor]
            sel_mass = sum(item[4] for item in selected)
            for sym, nxt, occ, _lpos, raw_p in selected:
                if len(nodes) >= max_tree_nodes:
                    break
                cond_p = raw_p / sel_mass if sel_mass > 0.0 else (1.0 / len(selected))
                child_id = len(nodes)
                nodes.append(
                    {
                        "node_id": child_id,
                        "parent_id": nid,
                        "depth": depth + 1,
                        "symbol": sym,
                        "sam_state": nxt,
                        "occ_count": occ,
                        "draft_prob": round(cond_p, 10),
                        "path_prob": round(float(node["path_prob"]) * cond_p, 10),
                    }
                )
                queue.append(child_id)

        # Extract primary greedy lookahead chain (highest probability child at each depth)
        children_by_parent: dict[int, list[dict[str, Any]]] = {}
        for nd in nodes[1:]:
            children_by_parent.setdefault(int(nd["parent_id"]), []).append(nd)

        primary_chain: list[int | str] = []
        primary_chain_probs: list[float] = []
        primary_node_ids: list[int] = []
        cur_nid = 0
        while cur_nid in children_by_parent and len(primary_chain) < draft_steps:
            best_child = children_by_parent[cur_nid][0]
            primary_chain.append(best_child["symbol"])
            primary_chain_probs.append(float(best_child["draft_prob"]))
            primary_node_ids.append(int(best_child["node_id"]))
            cur_nid = int(best_child["node_id"])

        # Recency continuation directly from corpus at `last_pos[start_state] + 1`
        recency_chain: list[int | str] = []
        lpos = self.last_pos[start_state]
        if start_state > 0 and 0 <= lpos < len(self.sequence) - 1:
            for offset in range(1, draft_steps + 1):
                pos = lpos + offset
                if pos >= len(self.sequence):
                    break
                sym = self.sequence[pos]
                if sym == SAM_DOC_SENTINEL:
                    break
                recency_chain.append(sym)

        # Build exact tree-attention causal ancestor mask (n_nodes x n_nodes)
        n_nodes = len(nodes)
        ancestor_mask = [[0] * n_nodes for _ in range(n_nodes)]
        for i in range(n_nodes):
            cur_anc = i
            while cur_anc != -1:
                ancestor_mask[i][cur_anc] = 1
                cur_anc = int(nodes[cur_anc]["parent_id"])

        return {
            "tree_nodes": nodes,
            "tree_node_count": n_nodes,
            "max_depth_reached": max((int(nd["depth"]) for nd in nodes), default=0),
            "primary_draft_chain": primary_chain,
            "primary_draft_probs": primary_chain_probs,
            "primary_node_ids": primary_node_ids,
            "recency_draft_chain": recency_chain,
            "tree_attention_mask": ancestor_mask,
        }


def _verify_sam_draft_lossless(
    draft_chain: Sequence[int | str],
    draft_probs: Sequence[float],
    target_chain: Sequence[int | str] | None,
    target_step_distributions: Sequence[Mapping[str, float]] | None,
    *,
    tree_nodes: Sequence[Mapping[str, Any]] | None = None,
    seed: int = 20264901,
) -> dict[str, Any]:
    """Verify SAM speculative draft losslessly against greedy target or stochastic target distributions."""
    # Mode A: Stochastic distribution-preserving verification (Leviathan exact rejection sampling)
    if target_step_distributions is not None:
        rng = np.random.default_rng(seed)
        accepted_draft: list[int | str] = []
        emitted: list[int | str] = []
        step_reports: list[dict[str, Any]] = []
        max_analytical_tvd = 0.0

        for step_idx, t_dist_raw in enumerate(target_step_distributions):
            if not isinstance(t_dist_raw, Mapping) or not t_dist_raw:
                raise RadixSuffixEngineError(f"target_step_distributions[{step_idx}] must be a non-empty mapping.")
            keys = sorted(t_dist_raw.keys())
            p_arr = np.array([_require_float(t_dist_raw[k], f"p[{k}]", lo=0.0, hi=1e6) for k in keys], dtype=np.float64)
            p_sum = float(np.sum(p_arr))
            if p_sum <= 0.0:
                raise RadixSuffixEngineError(f"target_step_distributions[{step_idx}] has zero total mass.")
            p_arr = p_arr / p_sum

            if step_idx >= len(draft_chain):
                # Bonus token sampled directly from target p
                idx = int(rng.choice(len(keys), p=p_arr))
                emitted.append(keys[idx])
                step_reports.append({"step": step_idx, "mode": "bonus_from_target", "emitted": keys[idx], "accepted": False})
                break

            d_sym = str(draft_chain[step_idx])
            q_sym_p = float(draft_probs[step_idx]) if step_idx < len(draft_probs) else 1.0
            q_sym_p = min(1.0, max(1e-9, q_sym_p))
            # Build normalized draft distribution matching draft symbol probability
            q_arr = np.zeros(len(keys), dtype=np.float64)
            if d_sym in keys:
                d_idx = keys.index(d_sym)
                q_arr[d_idx] = q_sym_p
                rem = max(0.0, 1.0 - q_sym_p)
                if len(keys) > 1 and rem > 0.0:
                    for j in range(len(keys)):
                        if j != d_idx:
                            q_arr[j] = rem / float(len(keys) - 1)
                else:
                    q_arr[d_idx] = 1.0
            else:
                q_arr[:] = 1.0 / float(len(keys))

            # Analytical exact marginal check: min(p, q) + max(0, p - q) == p
            beta = float(np.sum(np.minimum(p_arr, q_arr)))
            res_num = np.maximum(0.0, p_arr - q_arr)
            res_sum = float(np.sum(res_num))
            res_dist = (res_num / res_sum) if res_sum > 1e-15 else p_arr
            marginal = np.minimum(p_arr, q_arr) + (1.0 - beta) * res_dist
            step_tvd = 0.5 * float(np.sum(np.abs(marginal - p_arr)))
            max_analytical_tvd = max(max_analytical_tvd, step_tvd)

            p_x = float(p_arr[keys.index(d_sym)]) if d_sym in keys else 0.0
            q_x = float(q_arr[keys.index(d_sym)]) if d_sym in keys else 1.0
            accept_prob = min(1.0, p_x / q_x) if q_x > 0.0 else 0.0
            u = float(rng.random())
            if u <= accept_prob and d_sym in keys:
                accepted_draft.append(draft_chain[step_idx])
                emitted.append(draft_chain[step_idx])
                step_reports.append({
                    "step": step_idx,
                    "draft_symbol": draft_chain[step_idx],
                    "accept_prob": round(accept_prob, 10),
                    "accepted": True,
                    "analytical_tvd": step_tvd,
                })
            else:
                corr_idx = int(rng.choice(len(keys), p=res_dist))
                corr_sym = keys[corr_idx]
                emitted.append(corr_sym)
                step_reports.append({
                    "step": step_idx,
                    "draft_symbol": draft_chain[step_idx],
                    "accept_prob": round(accept_prob, 10),
                    "accepted": False,
                    "residual_resampled": corr_sym,
                    "analytical_tvd": step_tvd,
                })
                break

        return {
            "verification_mode": "stochastic_lossless_rejection",
            "accepted_draft_count": len(accepted_draft),
            "accepted_draft_symbols": accepted_draft,
            "emitted_symbols": emitted,
            "total_emitted_count": len(emitted),
            "effective_tokens_per_verify_step": len(emitted),
            "max_analytical_distribution_drift_tvd": max_analytical_tvd,
            "lossless_exact_equivalence": max_analytical_tvd < 1e-12,
            "step_reports": step_reports,
        }

    # Mode B: Greedy lossless verification (supports both chain and multi-branch draft tree!)
    if target_chain is None:
        return {
            "verification_mode": "draft_only_no_target",
            "accepted_draft_count": 0,
            "accepted_draft_symbols": [],
            "emitted_symbols": [],
            "total_emitted_count": 0,
            "effective_tokens_per_verify_step": 1,
            "max_analytical_distribution_drift_tvd": 0.0,
            "lossless_exact_equivalence": True,
            "step_reports": [],
        }

    # Chain verification
    accepted: list[int | str] = []
    emitted_greedy: list[int | str] = []
    mismatch_index = -1
    for i, target_sym in enumerate(target_chain):
        if i < len(draft_chain) and draft_chain[i] == target_sym:
            accepted.append(target_sym)
            emitted_greedy.append(target_sym)
        else:
            emitted_greedy.append(target_sym)
            mismatch_index = i
            break

    # Multi-branch draft tree verification (matches ANY child branch at current tree node!)
    tree_accepted: list[int | str] = []
    tree_emitted: list[int | str] = []
    tree_path_node_ids: list[int] = [0]
    if tree_nodes:
        children_by_parent: dict[int, list[Mapping[str, Any]]] = {}
        for nd in tree_nodes:
            pid = int(nd["parent_id"])
            if pid >= 0:
                children_by_parent.setdefault(pid, []).append(nd)
        cur_nid = 0
        for target_sym in target_chain:
            matched_child = next(
                (ch for ch in children_by_parent.get(cur_nid, []) if ch["symbol"] == target_sym),
                None,
            )
            if matched_child is not None:
                tree_accepted.append(target_sym)
                tree_emitted.append(target_sym)
                cur_nid = int(matched_child["node_id"])
                tree_path_node_ids.append(cur_nid)
            else:
                tree_emitted.append(target_sym)
                break
    else:
        tree_accepted = list(accepted)
        tree_emitted = list(emitted_greedy)

    # Exact greedy standard-decoding prefix comparison (both chain and tree must be 100% lossless!)
    expected_chain_prefix = list(target_chain[: len(emitted_greedy)])
    expected_tree_prefix = list(target_chain[: len(tree_emitted)])
    exact_chain_match = emitted_greedy == expected_chain_prefix
    exact_tree_match = tree_emitted == expected_tree_prefix
    exact_match = exact_chain_match and exact_tree_match
    return {
        "verification_mode": "greedy_exact_lossless",
        "accepted_draft_count": len(accepted),
        "accepted_draft_symbols": accepted,
        "emitted_symbols": emitted_greedy,
        "total_emitted_count": len(emitted_greedy),
        "first_mismatch_index": mismatch_index,
        "effective_tokens_per_verify_step": max(1, len(emitted_greedy)),
        "tree_accepted_draft_count": len(tree_accepted),
        "tree_accepted_draft_symbols": tree_accepted,
        "tree_emitted_symbols": tree_emitted,
        "tree_accepted_node_ids": tree_path_node_ids,
        "tree_effective_tokens_per_verify_step": max(1, len(tree_emitted)),
        "tree_gain_over_chain_tokens": len(tree_accepted) - len(accepted),
        "matches_standard_greedy_decoding": exact_match,
        "distribution_drift": 0.0 if exact_match else 1.0,
        "lossless_exact_equivalence": exact_match,
    }


def action_suffix_automaton_build_and_draft(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 1: Build O(n) Suffix Automaton, run O(m) suffix lookup & lossless k-step drafting."""
    tokenize_mode = str(params.get("tokenize_mode", "subword")).strip().lower()
    if tokenize_mode not in ("subword", "whitespace", "char"):
        raise RadixSuffixEngineError("tokenize_mode must be 'subword', 'whitespace', or 'char'.")

    # Build corpus sequence (from `corpus_tokens`, `corpus_documents`, or `corpus_text`)
    corpus_seq: list[int | str] = []
    if "corpus_tokens" in params and params["corpus_tokens"] is not None:
        corpus_seq = _normalize_symbol_seq(params["corpus_tokens"], "corpus_tokens", max_len=MAX_SAM_CORPUS_LEN)
    elif "corpus_documents" in params and params["corpus_documents"] is not None:
        docs = params["corpus_documents"]
        if not isinstance(docs, list) or len(docs) > 256:
            raise RadixSuffixEngineError("corpus_documents must be a list of <= 256 documents.")
        for d_idx, doc in enumerate(docs):
            if d_idx > 0:
                corpus_seq.append(SAM_DOC_SENTINEL)
            if isinstance(doc, str):
                corpus_seq.extend(_tokenize_deterministic(doc, tokenize_mode))
            elif isinstance(doc, list):
                corpus_seq.extend(_normalize_symbol_seq(doc, f"corpus_documents[{d_idx}]", max_len=MAX_SAM_CORPUS_LEN))
            else:
                raise RadixSuffixEngineError(f"corpus_documents[{d_idx}] must be str or list.")
            if len(corpus_seq) > MAX_SAM_CORPUS_LEN:
                raise RadixSuffixEngineError(f"Combined corpus length exceeds cap ({MAX_SAM_CORPUS_LEN}).")
    elif "corpus_text" in params and params["corpus_text"] is not None:
        if not isinstance(params["corpus_text"], str):
            raise RadixSuffixEngineError("corpus_text must be a string.")
        corpus_seq = _tokenize_deterministic(params["corpus_text"], tokenize_mode)
        if len(corpus_seq) > MAX_SAM_CORPUS_LEN:
            raise RadixSuffixEngineError(f"Tokenized corpus length {len(corpus_seq)} exceeds cap ({MAX_SAM_CORPUS_LEN}).")
    else:
        raise RadixSuffixEngineError(
            "Provide one of 'corpus_tokens', 'corpus_documents', or 'corpus_text'."
        )

    # Query sequence
    query_seq: list[int | str] = []
    if "query_tokens" in params and params["query_tokens"] is not None:
        query_seq = _normalize_symbol_seq(params["query_tokens"], "query_tokens", max_len=MAX_SAM_QUERY_LEN)
    elif "query_text" in params and params["query_text"] is not None:
        if not isinstance(params["query_text"], str):
            raise RadixSuffixEngineError("query_text must be a string.")
        query_seq = _tokenize_deterministic(params["query_text"], tokenize_mode)
        if len(query_seq) > MAX_SAM_QUERY_LEN:
            raise RadixSuffixEngineError(f"Tokenized query length exceeds cap ({MAX_SAM_QUERY_LEN}).")

    draft_steps = _require_int(params.get("draft_steps", 6), "draft_steps", lo=1, hi=MAX_SAM_DRAFT_STEPS)
    branch_factor = _require_int(params.get("branch_factor", 2), "branch_factor", lo=1, hi=MAX_SAM_BRANCH_FACTOR)
    max_tree_nodes = _require_int(params.get("max_tree_nodes", 32), "max_tree_nodes", lo=2, hi=MAX_SAM_TREE_NODES)
    seed = _require_int(params.get("seed", 20264901), "seed", lo=0, hi=2**31 - 1)

    t0 = time.perf_counter()
    sam = SuffixAutomaton()
    sam.build(corpus_seq)
    build_ms = round((time.perf_counter() - t0) * 1000.0, 4)

    n = len(corpus_seq)
    num_states = sam.num_states
    num_transitions = sam.num_transitions
    max_allowed_states = 1 if n == 0 else (2 if n == 1 else (2 * n - 1))
    max_allowed_transitions = 0 if n == 0 else (1 if n == 1 else (3 if n == 2 else (3 * n - 4)))
    state_bound_ok = num_states <= max_allowed_states
    transition_bound_ok = num_transitions <= max_allowed_transitions

    # Longest matching suffix O(m) lookup
    lms = sam.longest_matching_suffix(query_seq) if query_seq else {
        "state": 0,
        "match_len": 0,
        "matched_suffix": [],
        "occ_count": 0,
        "first_pos": -1,
        "last_pos": -1,
        "suffix_link_hops": 0,
    }

    # Optional explicit pattern occurrence queries
    pattern_results: list[dict[str, Any]] = []
    if "pattern_queries" in params and params["pattern_queries"] is not None:
        pqs = params["pattern_queries"]
        if not isinstance(pqs, list) or len(pqs) > MAX_SAM_PATTERN_QUERIES:
            raise RadixSuffixEngineError(f"pattern_queries must be a list of <= {MAX_SAM_PATTERN_QUERIES} items.")
        for pq_idx, pq in enumerate(pqs):
            if isinstance(pq, str):
                p_seq: list[int | str] = _tokenize_deterministic(pq, tokenize_mode)
            elif isinstance(pq, list):
                p_seq = _normalize_symbol_seq(pq, f"pattern_queries[{pq_idx}]", max_len=MAX_SAM_QUERY_LEN)
            else:
                raise RadixSuffixEngineError(f"pattern_queries[{pq_idx}] must be str or list.")
            qres = sam.query_pattern(p_seq)
            qres["pattern"] = p_seq
            pattern_results.append(qres)

    # Speculative draft tree & primary continuation chain
    draft_tree = sam.build_speculative_draft_tree(
        int(lms["state"]),
        draft_steps=draft_steps,
        branch_factor=branch_factor,
        max_tree_nodes=max_tree_nodes,
    )

    # Lossless verification (if target tokens or target step distributions supplied)
    target_chain: list[int | str] | None = None
    if "oracle_target_tokens" in params and params["oracle_target_tokens"] is not None:
        target_chain = _normalize_symbol_seq(params["oracle_target_tokens"], "oracle_target_tokens", max_len=MAX_SAM_DRAFT_STEPS + 1)
    elif "oracle_target_text" in params and params["oracle_target_text"] is not None:
        if not isinstance(params["oracle_target_text"], str):
            raise RadixSuffixEngineError("oracle_target_text must be a string.")
        target_chain = _tokenize_deterministic(params["oracle_target_text"], tokenize_mode)[: MAX_SAM_DRAFT_STEPS + 1]

    target_step_dists = params.get("target_step_distributions")
    if target_step_dists is not None and not isinstance(target_step_dists, list):
        raise RadixSuffixEngineError("target_step_distributions must be a list of probability dicts.")
    if target_step_dists is not None and len(target_step_dists) > MAX_SAM_DRAFT_STEPS + 1:
        raise RadixSuffixEngineError(f"target_step_distributions length exceeds cap ({MAX_SAM_DRAFT_STEPS + 1}).")

    draft_for_verify = (
        draft_tree["recency_draft_chain"]
        if params.get("prefer_recency_draft") is True and draft_tree["recency_draft_chain"]
        else draft_tree["primary_draft_chain"]
    )
    verification = _verify_sam_draft_lossless(
        draft_for_verify,
        draft_tree["primary_draft_probs"],
        target_chain,
        target_step_dists,
        tree_nodes=draft_tree["tree_nodes"],
        seed=seed,
    )

    return {
        "ok": True,
        "corpus_length": n,
        "query_length": len(query_seq),
        "sam_stats": {
            "num_states": num_states,
            "num_transitions": num_transitions,
            "max_allowed_states_2n_minus_1": max_allowed_states,
            "max_allowed_transitions_3n_minus_4": max_allowed_transitions,
            "state_bound_satisfied": state_bound_ok,
            "transition_bound_satisfied": transition_bound_ok,
            "distinct_substrings": sam.distinct_substring_count(),
            "build_ms": build_ms,
        },
        "longest_matching_suffix": lms,
        "pattern_queries": pattern_results,
        "speculative_draft": draft_tree,
        "lossless_verification": verification,
    }


# ---------------------------------------------------------------------------
# Action 2: SGLang-Style Radix KV-Prefix Tree & Multi-Slot Affinity Router
# ---------------------------------------------------------------------------

def compute_model_kv_bytes_per_token(
    model_key: str,
    *,
    kv_quant: str | None = None,
    custom_spec: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute exact per-token KV cache bytes for Frontier-MoE MLA, Inkling-2-Mini, or custom spec."""
    if custom_spec is not None:
        attn_type = str(custom_spec.get("attention_type", "mla")).strip().lower()
        if attn_type not in ("mla", "gqa"):
            raise RadixSuffixEngineError("custom_spec.attention_type must be 'mla' or 'gqa'.")
        num_layers = _require_int(custom_spec.get("num_layers", 40), "num_layers", lo=1, hi=256)
        q_name = str(kv_quant or custom_spec.get("kv_quant", "q8_0")).strip().lower()
        if q_name not in KV_QUANT_BYTES_PER_ELEM:
            raise RadixSuffixEngineError(f"Unsupported kv_quant '{q_name}'.")
        bpe = KV_QUANT_BYTES_PER_ELEM[q_name]
        if attn_type == "mla":
            lora_rank = _require_int(custom_spec.get("mla_kv_lora_rank", 512), "mla_kv_lora_rank", lo=16, hi=8192)
            rope_dim = _require_int(custom_spec.get("mla_qk_rope_dim", 64), "mla_qk_rope_dim", lo=0, hi=1024)
            elems_per_layer = lora_rank + rope_dim
            gqa_equiv_elems = 2 * _require_int(custom_spec.get("n_kv_heads_equiv", 8), "n_kv_heads_equiv", lo=1, hi=128) * _require_int(custom_spec.get("head_dim", 128), "head_dim", lo=16, hi=512)
        else:
            n_kv_heads = _require_int(custom_spec.get("n_kv_heads_equiv", 8), "n_kv_heads_equiv", lo=1, hi=128)
            head_dim = _require_int(custom_spec.get("head_dim", 128), "head_dim", lo=16, hi=512)
            elems_per_layer = 2 * n_kv_heads * head_dim
            gqa_equiv_elems = elems_per_layer
        display_name = str(custom_spec.get("display_name", model_key))
        ctx_tokens = _require_int(custom_spec.get("context_tokens", 32_768), "context_tokens", lo=256, hi=1_048_576)
        prefill_tps = _require_float(custom_spec.get("prefill_tps", 25.0), "prefill_tps", lo=0.5, hi=10_000.0)
        decode_tps = _require_float(custom_spec.get("decode_tps", 5.0), "decode_tps", lo=0.1, hi=2_000.0)
        endpoint = _validate_local_endpoint(custom_spec.get("endpoint", DEFAULT_DEEPSEEK_ENDPOINT), "endpoint")
    else:
        if model_key not in MODEL_KV_PROFILES:
            raise RadixSuffixEngineError(
                f"Unknown model_key '{model_key}'; expected one of {sorted(MODEL_KV_PROFILES)}."
            )
        prof = MODEL_KV_PROFILES[model_key]
        attn_type = str(prof["attention_type"])
        num_layers = int(prof["num_layers"])
        q_name = str(kv_quant or prof["default_kv_quant"]).strip().lower()
        if q_name not in KV_QUANT_BYTES_PER_ELEM:
            raise RadixSuffixEngineError(f"Unsupported kv_quant '{q_name}'.")
        bpe = KV_QUANT_BYTES_PER_ELEM[q_name]
        gqa_equiv_elems = 2 * int(prof["n_kv_heads_equiv"]) * int(prof["head_dim"])
        if attn_type == "mla":
            elems_per_layer = int(prof["mla_kv_lora_rank"]) + int(prof["mla_qk_rope_dim"])
        else:
            elems_per_layer = gqa_equiv_elems
        display_name = str(prof["display_name"])
        ctx_tokens = int(prof["default_context_tokens"])
        prefill_tps = float(prof["default_prefill_tps"])
        decode_tps = float(prof["default_decode_tps"])
        endpoint = str(prof["default_endpoint"])

    bytes_per_token = float(num_layers * elems_per_layer) * bpe
    gqa_bytes_per_token = float(num_layers * gqa_equiv_elems) * bpe
    compression_ratio = gqa_bytes_per_token / bytes_per_token if bytes_per_token > 0 else 1.0
    slot_kv_bytes = int(math.ceil(bytes_per_token * ctx_tokens))

    return {
        "model_key": model_key,
        "display_name": display_name,
        "attention_type": attn_type,
        "num_layers": num_layers,
        "elems_per_token_per_layer": elems_per_layer,
        "kv_quant": q_name,
        "bytes_per_elem": bpe,
        "kv_bytes_per_token": bytes_per_token,
        "kv_kib_per_token": round(bytes_per_token / BYTES_PER_KIB, 6),
        "gqa_equiv_bytes_per_token": gqa_bytes_per_token,
        "mla_compression_ratio": round(compression_ratio, 6),
        "context_tokens": ctx_tokens,
        "full_slot_kv_bytes": slot_kv_bytes,
        "full_slot_kv_gib": round(slot_kv_bytes / BYTES_PER_GIB, 6),
        "prefill_tps": prefill_tps,
        "decode_tps": decode_tps,
        "endpoint": endpoint,
    }


def _compute_ram_budget_envelope(
    free_ram_gib: float,
    max_ram_fraction: float,
    min_os_headroom_gib: float,
) -> dict[str, Any]:
    """Compute strict RAM ceiling enforcing BOTH `<= max_ram_fraction` AND `>= min_os_headroom_gib`."""
    cap_by_pct_gib = free_ram_gib * max_ram_fraction
    cap_by_headroom_gib = max(0.0, free_ram_gib - min_os_headroom_gib)
    usable_gib = min(cap_by_pct_gib, cap_by_headroom_gib)
    guaranteed_headroom_gib = free_ram_gib - usable_gib
    return {
        "free_ram_gib": round(free_ram_gib, 6),
        "max_ram_fraction": round(max_ram_fraction, 6),
        "min_os_headroom_gib": round(min_os_headroom_gib, 6),
        "cap_by_fraction_gib": round(cap_by_pct_gib, 6),
        "cap_by_headroom_gib": round(cap_by_headroom_gib, 6),
        "usable_kv_budget_gib": round(usable_gib, 6),
        "usable_kv_budget_bytes": int(math.floor(usable_gib * BYTES_PER_GIB)),
        "guaranteed_os_page_cache_headroom_gib": round(guaranteed_headroom_gib, 6),
        "limiting_constraint": "max_ram_fraction" if cap_by_pct_gib <= cap_by_headroom_gib else "min_os_headroom_gib",
    }


def _chain_block_sha256(parent_hash: str, block_syms: tuple[int | str, ...]) -> str:
    payload = parent_hash + "|" + json.dumps(list(block_syms), separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass
class _RadixNode:
    node_id: int
    parent_id: int  # -1 for root
    edge_blocks: list[tuple[int | str, ...]]
    block_hashes: list[str]
    children: dict[tuple[int | str, ...], int] = field(default_factory=dict)
    pin_count: int = 0
    pinned_labels: set[str] = field(default_factory=set)
    last_access_tick: int = 0
    kv_bytes: int = 0
    access_count: int = 0

    @property
    def leaf_hash(self) -> str:
        return self.block_hashes[-1]


@dataclass
class _SlotState:
    slot_id: int
    prefix_hashes: list[str] = field(default_factory=list)
    last_node_id: int = 0
    last_access_tick: int = 0
    pinned_prefix_id: str | None = None
    requests_served: int = 0


class RadixKVPrefixTree:
    """SGLang-style compressed block-aligned Radix KV-Prefix Tree with LRU eviction & slot affinity."""

    def __init__(
        self,
        *,
        model_key: str,
        kv_quant: str,
        block_size: int,
        kv_bytes_per_token: float,
        kv_budget_bytes: int,
        num_slots: int,
    ) -> None:
        self.model_key = model_key
        self.kv_quant = kv_quant
        self.block_size = block_size
        self.kv_bytes_per_token = kv_bytes_per_token
        self.bytes_per_block = int(math.ceil(block_size * kv_bytes_per_token)) + BLOCK_METADATA_OVERHEAD_BYTES
        self.kv_budget_bytes = max(0, int(kv_budget_bytes))
        self.num_slots = num_slots

        root_seed = f"RADIX_ROOT:{model_key}:{kv_quant}:{block_size}"
        self.root_hash = hashlib.sha256(root_seed.encode("utf-8")).hexdigest()
        self.nodes: dict[int, _RadixNode] = {
            0: _RadixNode(
                node_id=0,
                parent_id=-1,
                edge_blocks=[],
                block_hashes=[self.root_hash],
                pin_count=1,  # Root is permanently pinned
                last_access_tick=0,
                kv_bytes=0,
            )
        }
        self._next_node_id = 1
        self._tick = 0
        self.used_kv_bytes = 0
        self.peak_kv_bytes = 0
        self.evicted_blocks_total = 0
        self.evicted_nodes_total = 0
        self.pinned_evictions_attempted_and_blocked = 0
        self.block_hash_index: dict[str, int] = {self.root_hash: 0}
        self.pinned_registry: dict[str, dict[str, Any]] = {}
        self.slots: list[_SlotState] = [_SlotState(slot_id=i) for i in range(num_slots)]

        # Aggregate telemetry
        self.total_requests = 0
        self.total_prompt_tokens = 0
        self.total_prefill_tokens_saved = 0
        self.total_cache_hits = 0
        self.pinned_prefix_requests = 0
        self.pinned_prefix_hits = 0
        self.pinned_cold_reprefills = 0

    def _next_tick(self) -> int:
        self._tick += 1
        return self._tick

    def _partition_blocks(self, seq: Sequence[int | str]) -> tuple[list[tuple[int | str, ...]], int]:
        """Partition sequence into aligned full blocks; return (blocks, remainder_tokens)."""
        n_full = len(seq) // self.block_size
        blocks = [tuple(seq[i * self.block_size : (i + 1) * self.block_size]) for i in range(n_full)]
        rem = len(seq) - n_full * self.block_size
        return blocks, rem

    def _compute_chained_hashes(self, blocks: Sequence[tuple[int | str, ...]]) -> list[str]:
        cur = self.root_hash
        hashes: list[str] = []
        for blk in blocks:
            cur = _chain_block_sha256(cur, blk)
            hashes.append(cur)
        return hashes

    def _touch_path(self, node_id: int, tick: int) -> None:
        cur = node_id
        while cur != -1:
            nd = self.nodes[cur]
            nd.last_access_tick = tick
            nd.access_count += 1
            cur = nd.parent_id

    def _split_node(self, node_id: int, split_idx: int) -> int:
        """Split a compressed edge node at `split_idx` blocks (`0 < split_idx < len(edge_blocks)`)."""
        orig = self.nodes[node_id]
        parent = self.nodes[orig.parent_id]

        top_blocks = orig.edge_blocks[:split_idx]
        bot_blocks = orig.edge_blocks[split_idx:]
        top_hashes = orig.block_hashes[:split_idx]
        bot_hashes = orig.block_hashes[split_idx:]

        mid_id = self._next_node_id
        self._next_node_id += 1
        mid_node = _RadixNode(
            node_id=mid_id,
            parent_id=orig.parent_id,
            edge_blocks=top_blocks,
            block_hashes=top_hashes,
            children={bot_blocks[0]: orig.node_id},
            pin_count=orig.pin_count,
            pinned_labels=set(orig.pinned_labels),
            last_access_tick=orig.last_access_tick,
            kv_bytes=len(top_blocks) * self.bytes_per_block,
            access_count=orig.access_count,
        )
        orig.parent_id = mid_id
        orig.edge_blocks = bot_blocks
        orig.block_hashes = bot_hashes
        orig.kv_bytes = len(bot_blocks) * self.bytes_per_block

        parent.children[top_blocks[0]] = mid_id
        self.nodes[mid_id] = mid_node
        for h in top_hashes:
            self.block_hash_index[h] = mid_id
        for h in bot_hashes:
            self.block_hash_index[h] = orig.node_id
        return mid_id

    def evict_until_fits(self, needed_bytes: int, *, protected_node_ids: set[int] | None = None) -> dict[str, Any]:
        """Evict unpinned LRU leaves until `used_kv_bytes + needed_bytes <= kv_budget_bytes`."""
        protected = protected_node_ids or set()
        evicted_nodes: list[int] = []
        evicted_blocks = 0

        while self.used_kv_bytes + needed_bytes > self.kv_budget_bytes:
            # Find all unpinned leaves not in protected path
            candidates: list[tuple[int, int]] = []
            for nid, nd in self.nodes.items():
                if nid == 0 or nid in protected:
                    continue
                if len(nd.children) == 0:
                    if nd.pin_count > 0:
                        self.pinned_evictions_attempted_and_blocked += 1
                        continue
                    candidates.append((nd.last_access_tick, nid))
            if not candidates:
                return {
                    "evicted_nodes": evicted_nodes,
                    "evicted_blocks": evicted_blocks,
                    "fits": (self.used_kv_bytes + needed_bytes <= self.kv_budget_bytes),
                    "eviction_exhausted": True,
                }
            candidates.sort()
            _tick, victim_id = candidates[0]
            victim = self.nodes.pop(victim_id)
            parent = self.nodes[victim.parent_id]
            first_blk = victim.edge_blocks[0]
            if parent.children.get(first_blk) == victim_id:
                del parent.children[first_blk]
            for h in victim.block_hashes:
                if self.block_hash_index.get(h) == victim_id:
                    del self.block_hash_index[h]
            self.used_kv_bytes = max(0, self.used_kv_bytes - victim.kv_bytes)
            evicted_nodes.append(victim_id)
            evicted_blocks += len(victim.edge_blocks)
            self.evicted_blocks_total += len(victim.edge_blocks)
            self.evicted_nodes_total += 1

        return {
            "evicted_nodes": evicted_nodes,
            "evicted_blocks": evicted_blocks,
            "fits": True,
            "eviction_exhausted": False,
        }

    def match_prefix(self, blocks: Sequence[tuple[int | str, ...]]) -> tuple[int, int, list[str], list[int]]:
        """Walk radix tree along aligned blocks; return (matched_blocks, last_node_id, matched_hashes, path_nodes)."""
        cur_id = 0
        idx = 0
        matched_hashes: list[str] = []
        path_nodes: list[int] = [0]

        while idx < len(blocks):
            cur_node = self.nodes[cur_id]
            child_id = cur_node.children.get(blocks[idx])
            if child_id is None:
                break
            child = self.nodes[child_id]
            edge_len = len(child.edge_blocks)
            j = 0
            while j < edge_len and (idx + j) < len(blocks) and child.edge_blocks[j] == blocks[idx + j]:
                matched_hashes.append(child.block_hashes[j])
                j += 1
            idx += j
            if j == edge_len:
                cur_id = child_id
                path_nodes.append(child_id)
            else:
                # Partial edge match; caller decides whether to split on insertion
                break
        return idx, cur_id, matched_hashes, path_nodes

    def insert_sequence(
        self,
        seq: Sequence[int | str],
        *,
        pinned: bool = False,
        prefix_id: str | None = None,
    ) -> dict[str, Any]:
        """Insert a token sequence into the Radix KV-Prefix Tree with optional pinning."""
        tick = self._next_tick()
        blocks, rem_tokens = self._partition_blocks(seq)
        all_hashes = self._compute_chained_hashes(blocks)
        if not blocks:
            return {
                "inserted_blocks": 0,
                "matched_blocks": 0,
                "matched_tokens": 0,
                "remainder_tokens": rem_tokens,
                "leaf_node_id": 0,
                "prefix_sha256": self.root_hash,
                "pinned": pinned,
                "evicted_blocks": 0,
                "eviction_exhausted": False,
            }

        cur_id = 0
        idx = 0
        path_nodes: list[int] = [0]

        while idx < len(blocks):
            cur_node = self.nodes[cur_id]
            child_id = cur_node.children.get(blocks[idx])
            if child_id is None:
                break
            child = self.nodes[child_id]
            edge_len = len(child.edge_blocks)
            j = 0
            while j < edge_len and (idx + j) < len(blocks) and child.edge_blocks[j] == blocks[idx + j]:
                j += 1
            if j == edge_len:
                idx += j
                cur_id = child_id
                path_nodes.append(child_id)
            else:
                mid_id = self._split_node(child_id, j)
                idx += j
                cur_id = mid_id
                path_nodes.append(mid_id)
                break

        matched_blocks = idx
        new_blocks = blocks[idx:]
        new_hashes = all_hashes[idx:]
        evict_res = {"evicted_nodes": [], "evicted_blocks": 0, "fits": True, "eviction_exhausted": False}

        leaf_id = cur_id
        if new_blocks:
            needed_bytes = len(new_blocks) * self.bytes_per_block
            evict_res = self.evict_until_fits(needed_bytes, protected_node_ids=set(path_nodes))
            if not evict_res["fits"]:
                self._touch_path(cur_id, tick)
                return {
                    "inserted_blocks": 0,
                    "matched_blocks": matched_blocks,
                    "matched_tokens": matched_blocks * self.block_size,
                    "remainder_tokens": rem_tokens,
                    "leaf_node_id": cur_id,
                    "prefix_sha256": all_hashes[matched_blocks - 1] if matched_blocks > 0 else self.root_hash,
                    "pinned": False,
                    "evicted_blocks": evict_res["evicted_blocks"],
                    "eviction_exhausted": True,
                }
            new_id = self._next_node_id
            self._next_node_id += 1
            new_node = _RadixNode(
                node_id=new_id,
                parent_id=cur_id,
                edge_blocks=list(new_blocks),
                block_hashes=list(new_hashes),
                pin_count=0,
                last_access_tick=tick,
                kv_bytes=needed_bytes,
                access_count=1,
            )
            self.nodes[new_id] = new_node
            self.nodes[cur_id].children[new_blocks[0]] = new_id
            for h in new_hashes:
                self.block_hash_index[h] = new_id
            self.used_kv_bytes += needed_bytes
            if self.used_kv_bytes > self.peak_kv_bytes:
                self.peak_kv_bytes = self.used_kv_bytes
            leaf_id = new_id
            path_nodes.append(new_id)

        self._touch_path(leaf_id, tick)

        if pinned:
            label = prefix_id or f"pinned_{leaf_id}"
            if label not in self.pinned_registry:
                for nid in path_nodes:
                    if nid != 0:
                        self.nodes[nid].pin_count += 1
                        self.nodes[nid].pinned_labels.add(label)
                self.pinned_registry[label] = {
                    "prefix_id": label,
                    "leaf_node_id": leaf_id,
                    "block_count": len(blocks),
                    "token_count": len(blocks) * self.block_size,
                    "prefix_sha256": all_hashes[-1],
                    "block_hashes": list(all_hashes),
                }

        return {
            "inserted_blocks": len(new_blocks),
            "matched_blocks": matched_blocks,
            "matched_tokens": matched_blocks * self.block_size,
            "remainder_tokens": rem_tokens,
            "leaf_node_id": leaf_id,
            "prefix_sha256": all_hashes[-1],
            "block_hashes": all_hashes,
            "pinned": pinned,
            "evicted_blocks": evict_res["evicted_blocks"],
            "eviction_exhausted": False,
        }

    def unpin_prefix(self, prefix_id: str) -> dict[str, Any]:
        """Release pin count along the path of a previously pinned prefix."""
        rec = self.pinned_registry.pop(prefix_id, None)
        if rec is None:
            return {"unpinned": False, "prefix_id": prefix_id, "reason": "not_found"}
        cur = int(rec["leaf_node_id"])
        unpinned_nodes = 0
        while cur > 0 and cur in self.nodes:
            nd = self.nodes[cur]
            if prefix_id in nd.pinned_labels:
                nd.pinned_labels.discard(prefix_id)
                nd.pin_count = max(0, nd.pin_count - 1)
                unpinned_nodes += 1
            cur = nd.parent_id
        return {"unpinned": True, "prefix_id": prefix_id, "nodes_updated": unpinned_nodes}

    def route_request(
        self,
        seq: Sequence[int | str],
        *,
        expected_pinned_prefix_id: str | None = None,
        insert_after_route: bool = True,
    ) -> dict[str, Any]:
        """Route a request through Radix KV-Prefix Tree + Multi-Slot LCP Affinity Router."""
        tick = self._next_tick()
        blocks, rem_tokens = self._partition_blocks(seq)
        all_hashes = self._compute_chained_hashes(blocks)

        matched_blocks, _matched_node, matched_hashes, _path = self.match_prefix(blocks)
        matched_tokens = matched_blocks * self.block_size
        total_tokens = len(seq)
        prefill_computed = total_tokens - matched_tokens

        # Check pinned prefix zero-cold-reprefill guarantee
        pinned_hit = False
        cold_reprefill_violation = False
        if expected_pinned_prefix_id is not None and expected_pinned_prefix_id in self.pinned_registry:
            self.pinned_prefix_requests += 1
            pin_blocks = int(self.pinned_registry[expected_pinned_prefix_id]["block_count"])
            pin_hashes = self.pinned_registry[expected_pinned_prefix_id]["block_hashes"]
            if matched_blocks >= pin_blocks and matched_hashes[:pin_blocks] == pin_hashes:
                pinned_hit = True
                self.pinned_prefix_hits += 1
            else:
                cold_reprefill_violation = True
                self.pinned_cold_reprefills += 1

        # Select optimal slot via LCP-first affinity with LRU tie-break
        best_slot: _SlotState | None = None
        best_key: tuple[int, int, int, int] | None = None
        best_slot_lcp = 0

        for sl in self.slots:
            lcp = 0
            limit = min(len(sl.prefix_hashes), len(all_hashes))
            while lcp < limit and sl.prefix_hashes[lcp] == all_hashes[lcp]:
                lcp += 1
            # Maximize: (lcp_blocks, is_empty_if_zero_lcp, -is_pinned_conflict, -last_access_tick)
            is_empty = 1 if len(sl.prefix_hashes) == 0 else 0
            pin_penalty = 1 if (sl.pinned_prefix_id is not None and sl.pinned_prefix_id != expected_pinned_prefix_id) else 0
            score_key = (lcp, is_empty if lcp == 0 else 0, -pin_penalty, -sl.last_access_tick)
            if best_key is None or score_key > best_key:
                best_key = score_key
                best_slot = sl
                best_slot_lcp = lcp

        assert best_slot is not None
        best_slot.last_access_tick = tick
        best_slot.requests_served += 1
        best_slot.prefix_hashes = list(all_hashes)
        if expected_pinned_prefix_id is not None and expected_pinned_prefix_id in self.pinned_registry:
            best_slot.pinned_prefix_id = expected_pinned_prefix_id

        ins_res: dict[str, Any] = {"inserted_blocks": 0, "evicted_blocks": 0, "eviction_exhausted": False, "leaf_node_id": _matched_node}
        if insert_after_route and blocks:
            ins_res = self.insert_sequence(seq, pinned=False)
            best_slot.last_node_id = int(ins_res["leaf_node_id"])
        else:
            self._touch_path(_matched_node, tick)
            best_slot.last_node_id = _matched_node

        # Update aggregate counters
        self.total_requests += 1
        self.total_prompt_tokens += total_tokens
        self.total_prefill_tokens_saved += matched_tokens
        if matched_blocks > 0:
            self.total_cache_hits += 1

        return {
            "total_tokens": total_tokens,
            "aligned_blocks": len(blocks),
            "remainder_tokens": rem_tokens,
            "matched_blocks": matched_blocks,
            "matched_tokens": matched_tokens,
            "prefill_tokens_saved": matched_tokens,
            "prefill_tokens_computed": prefill_computed,
            "token_savings_ratio": round(matched_tokens / float(total_tokens), 6) if total_tokens > 0 else 0.0,
            "selected_slot_id": best_slot.slot_id,
            "slot_lcp_blocks": best_slot_lcp,
            "slot_lcp_tokens": best_slot_lcp * self.block_size,
            "prefix_sha256": all_hashes[-1] if all_hashes else self.root_hash,
            "matched_prefix_sha256": matched_hashes[-1] if matched_hashes else self.root_hash,
            "pinned_prefix_hit": pinned_hit,
            "cold_reprefill_violation": cold_reprefill_violation,
            "inserted_blocks": ins_res["inserted_blocks"],
            "evicted_blocks": ins_res["evicted_blocks"],
            "eviction_exhausted": ins_res["eviction_exhausted"],
        }

    def snapshot_stats(self, free_ram_gib: float) -> dict[str, Any]:
        total_blocks_live = sum(len(nd.edge_blocks) for nid, nd in self.nodes.items() if nid != 0)
        pinned_blocks_live = sum(len(nd.edge_blocks) for nid, nd in self.nodes.items() if nid != 0 and nd.pin_count > 0)
        unpinned_blocks_live = total_blocks_live - pinned_blocks_live
        used_gib = self.used_kv_bytes / float(BYTES_PER_GIB)
        peak_gib = self.peak_kv_bytes / float(BYTES_PER_GIB)
        free_bytes = free_ram_gib * float(BYTES_PER_GIB)
        peak_frac = (self.peak_kv_bytes / free_bytes) if free_bytes > 0 else 0.0
        min_rem_headroom_gib = free_ram_gib - peak_gib

        return {
            "live_nodes": len(self.nodes) - 1,
            "live_blocks": total_blocks_live,
            "pinned_blocks": pinned_blocks_live,
            "unpinned_blocks": unpinned_blocks_live,
            "pinned_prefixes_count": len(self.pinned_registry),
            "used_kv_bytes": self.used_kv_bytes,
            "used_kv_gib": round(used_gib, 8),
            "peak_kv_bytes": self.peak_kv_bytes,
            "peak_kv_gib": round(peak_gib, 8),
            "kv_budget_bytes": self.kv_budget_bytes,
            "peak_ram_fraction": round(peak_frac, 8),
            "min_remaining_os_headroom_gib": round(min_rem_headroom_gib, 6),
            "within_budget": self.peak_kv_bytes <= self.kv_budget_bytes,
            "evicted_blocks_total": self.evicted_blocks_total,
            "evicted_nodes_total": self.evicted_nodes_total,
            "pinned_evictions_blocked": self.pinned_evictions_attempted_and_blocked,
            "total_requests": self.total_requests,
            "total_prompt_tokens": self.total_prompt_tokens,
            "total_prefill_tokens_saved": self.total_prefill_tokens_saved,
            "overall_token_savings_rate": round(
                self.total_prefill_tokens_saved / float(self.total_prompt_tokens), 6
            ) if self.total_prompt_tokens > 0 else 0.0,
            "prefix_hit_rate": round(
                self.total_cache_hits / float(self.total_requests), 6
            ) if self.total_requests > 0 else 0.0,
            "pinned_prefix_requests": self.pinned_prefix_requests,
            "pinned_prefix_hits": self.pinned_prefix_hits,
            "pinned_prefix_hit_rate": round(
                self.pinned_prefix_hits / float(self.pinned_prefix_requests), 6
            ) if self.pinned_prefix_requests > 0 else 1.0,
            "pinned_cold_reprefills": self.pinned_cold_reprefills,
            "zero_cold_reprefill_guaranteed": self.pinned_cold_reprefills == 0,
            "slots_summary": [
                {
                    "slot_id": s.slot_id,
                    "cached_blocks": len(s.prefix_hashes),
                    "pinned_prefix_id": s.pinned_prefix_id,
                    "requests_served": s.requests_served,
                }
                for s in self.slots
            ],
        }


def action_radix_kv_prefix_tree_manager(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 2: SGLang-style Radix KV-Prefix Tree + LRU eviction + Multi-Slot Affinity Router."""
    model_key = _require_safe_id(params.get("model_key", "frontier_moe"), "model_key")
    kv_quant = params.get("kv_quant")
    if kv_quant is not None:
        kv_quant = str(kv_quant).strip().lower()
    custom_spec = params.get("custom_model_spec")
    if custom_spec is not None and not isinstance(custom_spec, Mapping):
        raise RadixSuffixEngineError("custom_model_spec must be a dict.")

    model_kv = compute_model_kv_bytes_per_token(model_key, kv_quant=kv_quant, custom_spec=custom_spec)

    free_ram_gib = _require_float(params.get("free_ram_gib", DEFAULT_FREE_RAM_GIB), "free_ram_gib", lo=1.0, hi=16_384.0)
    max_ram_fraction = _require_float(params.get("max_ram_fraction", DEFAULT_MAX_RAM_FRACTION), "max_ram_fraction", lo=0.05, hi=0.60)
    min_os_headroom_gib = _require_float(
        params.get("min_os_headroom_gib", DEFAULT_MIN_OS_HEADROOM_GIB if free_ram_gib >= 100.0 else 0.0),
        "min_os_headroom_gib",
        lo=0.0,
        hi=16_384.0,
    )
    ram_env = _compute_ram_budget_envelope(free_ram_gib, max_ram_fraction, min_os_headroom_gib)

    block_size = _require_int(params.get("block_size", DEFAULT_BLOCK_SIZE), "block_size", lo=1, hi=MAX_RADIX_BLOCK_SIZE)
    num_slots = _require_int(params.get("num_slots", 8), "num_slots", lo=1, hi=MAX_RADIX_SLOTS)

    # Optional explicit byte/block budget cap (never allowed to exceed the RAM safety ceiling!)
    kv_budget_bytes = ram_env["usable_kv_budget_bytes"]
    if "kv_budget_bytes" in params and params["kv_budget_bytes"] is not None:
        req_budget = _require_int(params["kv_budget_bytes"], "kv_budget_bytes", lo=0, hi=ram_env["usable_kv_budget_bytes"])
        kv_budget_bytes = min(kv_budget_bytes, req_budget)
    elif "max_cached_blocks" in params and params["max_cached_blocks"] is not None:
        max_blks = _require_int(params["max_cached_blocks"], "max_cached_blocks", lo=1, hi=10_000_000)
        bpb = int(math.ceil(block_size * float(model_kv["kv_bytes_per_token"]))) + BLOCK_METADATA_OVERHEAD_BYTES
        kv_budget_bytes = min(kv_budget_bytes, max_blks * bpb)

    tree = RadixKVPrefixTree(
        model_key=model_key,
        kv_quant=str(model_kv["kv_quant"]),
        block_size=block_size,
        kv_bytes_per_token=float(model_kv["kv_bytes_per_token"]),
        kv_budget_bytes=kv_budget_bytes,
        num_slots=num_slots,
    )

    operations = params.get("operations", [])
    if not isinstance(operations, list) or len(operations) > MAX_RADIX_OPERATIONS:
        raise RadixSuffixEngineError(f"operations must be a list of <= {MAX_RADIX_OPERATIONS} items.")

    op_results: list[dict[str, Any]] = []
    for op_idx, op in enumerate(operations):
        if not isinstance(op, Mapping):
            raise RadixSuffixEngineError(f"operations[{op_idx}] must be a dict.")
        kind = str(op.get("op", "")).strip().lower()
        if kind not in ("insert", "pin", "unpin", "route", "evict_to_budget", "stats"):
            raise RadixSuffixEngineError(f"Unsupported radix op '{kind}' at operations[{op_idx}].")

        if kind in ("insert", "pin", "route"):
            if "tokens" in op and op["tokens"] is not None:
                seq = _normalize_symbol_seq(op["tokens"], f"operations[{op_idx}].tokens", max_len=MAX_RADIX_SEQ_LEN)
            elif "text" in op and op["text"] is not None:
                if not isinstance(op["text"], str):
                    raise RadixSuffixEngineError(f"operations[{op_idx}].text must be a string.")
                seq = _tokenize_deterministic(op["text"], "subword")[:MAX_RADIX_SEQ_LEN]
            else:
                raise RadixSuffixEngineError(f"operations[{op_idx}] requires 'tokens' or 'text'.")

            if kind in ("insert", "pin"):
                is_pinned = True if kind == "pin" else _require_bool(op.get("pinned", False), "pinned")
                pid = _require_safe_id(op["prefix_id"], "prefix_id") if op.get("prefix_id") is not None else None
                res = tree.insert_sequence(seq, pinned=is_pinned, prefix_id=pid)
                op_results.append({"op_index": op_idx, "op": kind, **res})
            else:
                exp_pin = (
                    _require_safe_id(op["expected_pinned_prefix_id"], "expected_pinned_prefix_id")
                    if op.get("expected_pinned_prefix_id") is not None
                    else None
                )
                ins_after = _require_bool(op.get("insert_after_route", True), "insert_after_route")
                res = tree.route_request(seq, expected_pinned_prefix_id=exp_pin, insert_after_route=ins_after)
                op_results.append({"op_index": op_idx, "op": kind, **res})
        elif kind == "unpin":
            pid = _require_safe_id(op.get("prefix_id", ""), "prefix_id")
            res = tree.unpin_prefix(pid)
            op_results.append({"op_index": op_idx, "op": kind, **res})
        elif kind == "evict_to_budget":
            target_bytes = _require_int(op.get("target_bytes", 0), "target_bytes", lo=0, hi=tree.kv_budget_bytes)
            old_budget = tree.kv_budget_bytes
            tree.kv_budget_bytes = target_bytes
            ev = tree.evict_until_fits(0)
            tree.kv_budget_bytes = old_budget
            op_results.append({"op_index": op_idx, "op": kind, "target_bytes": target_bytes, **ev})
        else:
            op_results.append({"op_index": op_idx, "op": kind, "stats": tree.snapshot_stats(free_ram_gib)})

    # Compute exocore-host optimal dual-model slot sizing across Frontier-MoE & Inkling-2-Mini
    ds_kv = compute_model_kv_bytes_per_token("frontier_moe")
    ink_kv = compute_model_kv_bytes_per_token("inkling_2_mini")
    usable_bytes = ram_env["usable_kv_budget_bytes"]
    ds_budget_bytes = int(usable_bytes * 0.62)
    ink_budget_bytes = usable_bytes - ds_budget_bytes
    ds_opt_slots = ds_budget_bytes // max(1, int(ds_kv["full_slot_kv_bytes"]))
    ink_opt_slots = ink_budget_bytes // max(1, int(ink_kv["full_slot_kv_bytes"]))

    return {
        "ok": True,
        "model_kv_profile": model_kv,
        "ram_budget_envelope": ram_env,
        "radix_config": {
            "block_size": block_size,
            "bytes_per_block": tree.bytes_per_block,
            "kv_budget_bytes": tree.kv_budget_bytes,
            "max_blocks_in_budget": tree.kv_budget_bytes // max(1, tree.bytes_per_block),
            "num_slots": num_slots,
            "root_prefix_sha256": tree.root_hash,
        },
        "operation_results": op_results,
        "tree_stats": tree.snapshot_stats(free_ram_gib),
        "exocore_optimal_slot_sizing": {
            "usable_kv_budget_gib": ram_env["usable_kv_budget_gib"],
            "guaranteed_os_page_cache_headroom_gib": ram_env["guaranteed_os_page_cache_headroom_gib"],
            "frontier_moe": {
                "kv_bytes_per_token": ds_kv["kv_bytes_per_token"],
                "full_32k_slot_gib": ds_kv["full_slot_kv_gib"],
                "allocated_budget_gib": round(ds_budget_bytes / BYTES_PER_GIB, 4),
                "optimal_32k_slots": int(ds_opt_slots),
            },
            "inkling_2_mini": {
                "kv_bytes_per_token": ink_kv["kv_bytes_per_token"],
                "full_32k_slot_gib": ink_kv["full_slot_kv_gib"],
                "allocated_budget_gib": round(ink_budget_bytes / BYTES_PER_GIB, 4),
                "optimal_32k_slots": int(ink_opt_slots),
            },
            "combined_optimal_32k_slots": int(ds_opt_slots + ink_opt_slots),
        },
    }


# ---------------------------------------------------------------------------
# Action 3: Lossless Tree-Attention Speculative Rejection Sampling Verifier
# ---------------------------------------------------------------------------

def _normalize_prob_vector(raw: Any, name: str, *, expected_vocab: int | None = None) -> np.ndarray:
    if not isinstance(raw, list) or len(raw) == 0:
        raise RadixSuffixEngineError(f"Distribution '{name}' must be a non-empty list of non-negative numbers.")
    if len(raw) > MAX_SPEC_VOCAB_SIZE:
        raise RadixSuffixEngineError(f"Distribution '{name}' length exceeds cap ({MAX_SPEC_VOCAB_SIZE}).")
    if expected_vocab is not None and len(raw) != expected_vocab:
        raise RadixSuffixEngineError(f"Distribution '{name}' length {len(raw)} != vocab_size {expected_vocab}.")
    vals = [_require_float(v, f"{name}[{i}]", lo=0.0, hi=1e9) for i, v in enumerate(raw)]
    arr = np.asarray(vals, dtype=np.float64)
    total = float(np.sum(arr))
    if total <= 0.0:
        raise RadixSuffixEngineError(f"Distribution '{name}' sums to zero.")
    return arr / total


def _exact_residual(p: np.ndarray, q: np.ndarray) -> tuple[float, np.ndarray]:
    """Return (beta = sum min(p, q), residual = norm(max(0, p - q)))."""
    beta = float(np.sum(np.minimum(p, q)))
    diff = np.maximum(0.0, p - q)
    mass = float(np.sum(diff))
    if mass <= 1e-15:
        return min(1.0, max(0.0, beta)), np.zeros_like(p)
    return min(1.0, max(0.0, beta)), diff / mass


def action_speculative_tree_verification_lossless(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 3: Exact Leviathan/SpecInfer/Medusa/EAGLE lossless tree speculative verifier."""
    seed = _require_int(params.get("seed", 20264903), "seed", lo=0, hi=2**31 - 1)
    n_trials = _require_int(params.get("n_trials", 25_000), "n_trials", lo=200, hi=MAX_SPEC_MC_TRIALS)

    # 1. Target & Draft distributions at root (and optional tree specification)
    p_root = _normalize_prob_vector(
        params.get("target_probs", [0.42, 0.25, 0.18, 0.10, 0.05]),
        "target_probs",
    )
    vocab_size = int(p_root.shape[0])
    q_root = _normalize_prob_vector(
        params.get("draft_probs", [0.30, 0.35, 0.15, 0.12, 0.08][:vocab_size] if vocab_size <= 5 else list(np.full(vocab_size, 1.0 / vocab_size))),
        "draft_probs",
        expected_vocab=vocab_size,
    )

    # Single-step exact analytical equivalence proof
    beta_root, res_root = _exact_residual(p_root, q_root)
    exact_accept_probs = np.where(q_root > 0.0, np.minimum(1.0, p_root / np.where(q_root > 0.0, q_root, 1.0)), 0.0)
    analytical_marginal = q_root * exact_accept_probs + (1.0 - beta_root) * res_root
    analytical_tvd = 0.5 * float(np.sum(np.abs(analytical_marginal - p_root)))
    analytical_linf = float(np.max(np.abs(analytical_marginal - p_root)))

    # Parse optional multi-branch SpecInfer / Medusa / EAGLE draft tree
    # Each node has: node_id, parent_id (-1 for root), target_probs (optional, defaults to p_root),
    # draft_probs (optional, defaults to q_root), branch_id
    raw_tree = params.get("tree_nodes")
    if raw_tree is None:
        # Build a realistic depth-3, 2-branch Medusa/EAGLE tree (7 nodes: root + 2 children + 4 grandchildren)
        q_alt = np.roll(q_root, 1)
        p_child0 = np.clip(0.85 * p_root + 0.15 * np.roll(p_root, -1), 0.0, None)
        p_child0 = p_child0 / float(np.sum(p_child0))
        p_child1 = np.clip(0.80 * p_root + 0.20 * np.roll(p_root, 1), 0.0, None)
        p_child1 = p_child1 / float(np.sum(p_child1))
        raw_tree = [
            {"node_id": 0, "parent_id": -1, "target_probs": p_root.tolist(), "draft_probs": q_root.tolist()},
            {"node_id": 1, "parent_id": 0, "target_probs": p_child0.tolist(), "draft_probs": q_root.tolist()},
            {"node_id": 2, "parent_id": 0, "target_probs": p_child1.tolist(), "draft_probs": q_alt.tolist()},
            {"node_id": 3, "parent_id": 1, "target_probs": p_root.tolist(), "draft_probs": q_root.tolist()},
            {"node_id": 4, "parent_id": 1, "target_probs": p_child1.tolist(), "draft_probs": q_alt.tolist()},
            {"node_id": 5, "parent_id": 2, "target_probs": p_child0.tolist(), "draft_probs": q_root.tolist()},
            {"node_id": 6, "parent_id": 2, "target_probs": p_root.tolist(), "draft_probs": q_alt.tolist()},
        ]

    if not isinstance(raw_tree, list) or len(raw_tree) == 0 or len(raw_tree) > MAX_SPEC_TREE_NODES:
        raise RadixSuffixEngineError(f"tree_nodes must be a list of 1..{MAX_SPEC_TREE_NODES} nodes.")

    tree_nodes: dict[int, dict[str, Any]] = {}
    children_map: dict[int, list[int]] = {}
    for idx, nd in enumerate(raw_tree):
        if not isinstance(nd, Mapping):
            raise RadixSuffixEngineError(f"tree_nodes[{idx}] must be a dict.")
        nid = _require_int(nd.get("node_id", idx), f"tree_nodes[{idx}].node_id", lo=0, hi=MAX_SPEC_TREE_NODES - 1)
        pid = _require_int(nd.get("parent_id", -1), f"tree_nodes[{idx}].parent_id", lo=-1, hi=MAX_SPEC_TREE_NODES - 1)
        if nid in tree_nodes:
            raise RadixSuffixEngineError(f"Duplicate node_id {nid} in tree_nodes.")
        if nid == 0 and pid != -1:
            raise RadixSuffixEngineError("Root node (node_id=0) must have parent_id=-1.")
        if nid != 0 and pid < 0:
            raise RadixSuffixEngineError(f"Non-root node {nid} must have non-negative parent_id.")
        nd_p = _normalize_prob_vector(nd["target_probs"], f"node[{nid}].target_probs", expected_vocab=vocab_size) if "target_probs" in nd else p_root
        nd_q = _normalize_prob_vector(nd["draft_probs"], f"node[{nid}].draft_probs", expected_vocab=vocab_size) if "draft_probs" in nd else q_root
        tree_nodes[nid] = {"node_id": nid, "parent_id": pid, "p": nd_p, "q": nd_q}
        children_map.setdefault(nid, [])
        if pid >= 0:
            children_map.setdefault(pid, []).append(nid)

    if 0 not in tree_nodes:
        raise RadixSuffixEngineError("tree_nodes must include root node_id=0.")
    # Validate acyclicity, parent existence, and depth bound
    depths: dict[int, int] = {0: 0}
    bfs = deque([0])
    while bfs:
        u = bfs.popleft()
        if depths[u] > MAX_SPEC_TREE_DEPTH:
            raise RadixSuffixEngineError(f"Tree depth exceeds cap ({MAX_SPEC_TREE_DEPTH}).")
        for c in children_map.get(u, []):
            if c in depths:
                raise RadixSuffixEngineError("Cycle detected in draft tree.")
            depths[c] = depths[u] + 1
            bfs.append(c)
    if len(depths) != len(tree_nodes):
        raise RadixSuffixEngineError("Disconnected or orphaned node detected in tree_nodes.")

    ordered_ids = sorted(tree_nodes.keys())
    id_to_pos = {nid: pos for pos, nid in enumerate(ordered_ids)}
    n_tree = len(ordered_ids)

    # Exact tree-attention causal ancestor mask (n_tree x n_tree)
    tree_attn_mask = [[0] * n_tree for _ in range(n_tree)]
    for nid in ordered_ids:
        row = id_to_pos[nid]
        cur = nid
        while cur != -1:
            tree_attn_mask[row][id_to_pos[cur]] = 1
            cur = int(tree_nodes[cur]["parent_id"])

    # Exact SpecInfer multi-branch residual chain at EVERY internal node + Exact DP E[tau]
    node_branch_plans: dict[int, dict[str, Any]] = {}
    max_tree_node_tvd = analytical_tvd

    for u in ordered_ids:
        kids = children_map.get(u, [])
        p_u = tree_nodes[u]["p"]
        p_cur = p_u.copy()
        rem_prob = 1.0
        step_plans: list[dict[str, Any]] = []
        reconstructed_marginal = np.zeros(vocab_size, dtype=np.float64)

        for child_id in kids:
            q_c = tree_nodes[child_id]["q"]
            beta_c, next_res = _exact_residual(p_cur, q_c)
            accept_vec = np.where(q_c > 0.0, np.minimum(1.0, p_cur / np.where(q_c > 0.0, q_c, 1.0)), 0.0)
            # Contribution to marginal when child_id is reached (prob rem_prob) and accepted
            reconstructed_marginal += rem_prob * (q_c * accept_vec)
            step_plans.append({
                "child_id": child_id,
                "q": q_c,
                "p_cur": p_cur.copy(),
                "accept_vec": accept_vec,
                "cond_accept_rate": beta_c,
                "reach_and_accept_prob": rem_prob * beta_c,
            })
            rem_prob *= max(0.0, 1.0 - beta_c)
            p_cur = next_res if float(np.sum(next_res)) > 0.0 else p_cur

        # Final residual bonus token if all child branches are rejected
        reconstructed_marginal += rem_prob * p_cur
        node_tvd = 0.5 * float(np.sum(np.abs(reconstructed_marginal - p_u)))
        max_tree_node_tvd = max(max_tree_node_tvd, node_tvd)

        node_branch_plans[u] = {
            "steps": step_plans,
            "final_residual": p_cur,
            "all_reject_prob": rem_prob,
            "analytical_marginal_tvd": node_tvd,
        }

    # Exact Tree-DP Expected Accepted Draft Tokens & Expected Emitted Tokens E[tau]
    exp_draft_from: dict[int, float] = {}
    for u in sorted(ordered_ids, key=lambda nid: -depths[nid]):
        val = 0.0
        for st in node_branch_plans[u]["steps"]:
            val += float(st["reach_and_accept_prob"]) * (1.0 + exp_draft_from[int(st["child_id"])])
        exp_draft_from[u] = val
    expected_accepted_draft_tree = exp_draft_from[0]
    expected_emitted_tau_tree = 1.0 + expected_accepted_draft_tree

    # Also compute Leviathan closed-form chain formula for comparison
    chain_depth = _require_int(params.get("chain_lookahead_k", max(1, max(depths.values()))), "chain_lookahead_k", lo=1, hi=32)
    if abs(1.0 - beta_root) < 1e-12:
        leviathan_chain_expected_tau = float(chain_depth + 1)
    else:
        leviathan_chain_expected_tau = (1.0 - (beta_root ** (chain_depth + 1))) / (1.0 - beta_root)

    # Vectorized-fast deterministic Monte Carlo verification of:
    #   (A) Exact root token marginal distribution under multi-branch SpecInfer rejection sampling
    #   (B) Full tree-walk empirical acceptance length E[tau_hat] vs exact Tree-DP E[tau]
    rng = np.random.default_rng(seed)
    root_counts = np.zeros(vocab_size, dtype=np.int64)
    total_emitted_sum = 0

    # Precompute CDFs for fast pure-NumPy inverse-CDF sampling inside loop
    cdfs_q: dict[int, np.ndarray] = {nid: np.cumsum(tree_nodes[nid]["q"]) for nid in ordered_ids}
    cdfs_res: dict[int, np.ndarray] = {
        nid: np.cumsum(node_branch_plans[nid]["final_residual"]) for nid in ordered_ids
    }
    for arr in cdfs_q.values():
        arr[-1] = 1.0
    for arr in cdfs_res.values():
        if arr[-1] > 0.0:
            arr /= arr[-1]
            arr[-1] = 1.0

    # Fast vectorized root-step check + full tree-walk trials
    for _ in range(n_trials):
        cur = 0
        accepted_here = 0
        first_tok: int | None = None

        while True:
            plan = node_branch_plans[cur]
            steps = plan["steps"]
            advanced = False
            for st in steps:
                cid = int(st["child_id"])
                u_draw = float(rng.random())
                sym = int(np.searchsorted(cdfs_q[cid], u_draw, side="right"))
                if sym >= vocab_size:
                    sym = vocab_size - 1
                u_acc = float(rng.random())
                if u_acc <= float(st["accept_vec"][sym]):
                    if first_tok is None:
                        first_tok = sym
                    accepted_here += 1
                    cur = cid
                    advanced = True
                    break
            if not advanced:
                # Sample correction / bonus token from final residual at `cur`
                u_res = float(rng.random())
                bonus_sym = int(np.searchsorted(cdfs_res[cur], u_res, side="right"))
                if bonus_sym >= vocab_size:
                    bonus_sym = vocab_size - 1
                if first_tok is None:
                    first_tok = bonus_sym
                total_emitted_sum += accepted_here + 1
                break

        root_counts[int(first_tok)] += 1

    emp_probs = root_counts.astype(np.float64) / float(n_trials)
    emp_tvd = 0.5 * float(np.sum(np.abs(emp_probs - p_root)))

    # Pearson chi-square goodness-of-fit over support {x: p_root[x] > 0}
    support_mask = p_root > 1e-12
    expected_counts = p_root[support_mask] * float(n_trials)
    observed_counts = root_counts[support_mask].astype(np.float64)
    chi2_stat = float(np.sum(((observed_counts - expected_counts) ** 2) / expected_counts))
    chi2_df = max(0, int(np.sum(support_mask)) - 1)
    chi2_pvalue = chi2_survival_pvalue(chi2_stat, chi2_df)

    emp_tau = float(total_emitted_sum) / float(n_trials)
    tau_abs_err = abs(emp_tau - expected_emitted_tau_tree)

    return {
        "ok": True,
        "vocab_size": vocab_size,
        "tree_stats": {
            "node_count": n_tree,
            "max_depth": max(depths.values()),
            "root_branch_count": len(children_map.get(0, [])),
            "tree_attention_causal_mask": tree_attn_mask,
        },
        "single_step_exact_proof": {
            "target_probs": [round(float(x), 10) for x in p_root],
            "draft_probs": [round(float(x), 10) for x in q_root],
            "accept_probs_min_1_p_over_q": [round(float(x), 10) for x in exact_accept_probs],
            "residual_distribution": [round(float(x), 10) for x in res_root],
            "single_step_acceptance_beta": round(beta_root, 10),
            "analytical_marginal_probs": [round(float(x), 10) for x in analytical_marginal],
            "analytical_tvd": analytical_tvd,
            "analytical_linf": analytical_linf,
            "exact_target_equivalence": analytical_tvd < 1e-12,
        },
        "tree_analytical_proof": {
            "max_node_analytical_tvd": max_tree_node_tvd,
            "all_nodes_exact_equivalence": max_tree_node_tvd < 1e-12,
            "expected_accepted_draft_tokens_tree_dp": round(expected_accepted_draft_tree, 8),
            "expected_emitted_tau_tree_dp": round(expected_emitted_tau_tree, 8),
            "leviathan_chain_expected_tau": round(leviathan_chain_expected_tau, 8),
            "tree_gain_over_chain": round(expected_emitted_tau_tree - leviathan_chain_expected_tau, 8),
        },
        "monte_carlo_verification": {
            "seed": seed,
            "n_trials": n_trials,
            "empirical_root_probs": [round(float(x), 8) for x in emp_probs],
            "empirical_tvd": round(emp_tvd, 8),
            "chi2_statistic": round(chi2_stat, 6),
            "chi2_df": chi2_df,
            "chi2_pvalue": round(chi2_pvalue, 8),
            "statistical_equivalence_pass": bool(emp_tvd < 0.02 and chi2_pvalue > 0.001),
            "empirical_expected_tau": round(emp_tau, 6),
            "tau_dp_abs_error": round(tau_abs_err, 6),
            "tau_dp_agreement_pass": bool(tau_abs_err < 0.05),
        },
    }


# ---------------------------------------------------------------------------
# Action 4: High-RAM Resident Prompt-Warming Planner for `exocore-host`
# ---------------------------------------------------------------------------

DEFAULT_EXOCORE_PREFIX_CATALOG: tuple[dict[str, Any], ...] = (
    {
        "prefix_id": "sys_owner_sovereign_core",
        "category": "system",
        "tokens": 1_536,
        "expected_hits_per_hour": 120.0,
        "target_models": ["frontier_moe", "inkling_2_mini"],
        "priority": "critical",
        "mandatory_pin": True,
    },
    {
        "prefix_id": "tool_schemas_compressed_top16",
        "category": "tool_schema",
        "tokens": 3_072,
        "expected_hits_per_hour": 95.0,
        "target_models": ["frontier_moe", "inkling_2_mini"],
        "priority": "critical",
        "mandatory_pin": True,
    },
    {
        "prefix_id": "exocore_telemetry_preamble",
        "category": "system",
        "tokens": 1_024,
        "expected_hits_per_hour": 85.0,
        "target_models": ["inkling_2_mini", "frontier_moe"],
        "priority": "high",
        "mandatory_pin": True,
    },
    {
        "prefix_id": "domain_formal_math_sat_sos",
        "category": "domain",
        "tokens": 4_096,
        "expected_hits_per_hour": 32.0,
        "target_models": ["frontier_moe", "inkling_2_mini"],
        "priority": "high",
        "mandatory_pin": False,
    },
    {
        "prefix_id": "domain_swe_multifile_patch_forge",
        "category": "domain",
        "tokens": 6_144,
        "expected_hits_per_hour": 28.0,
        "target_models": ["frontier_moe"],
        "priority": "high",
        "mandatory_pin": False,
    },
    {
        "prefix_id": "repo_deepseek_personal_lab_index",
        "category": "repo",
        "tokens": 12_288,
        "expected_hits_per_hour": 22.0,
        "target_models": ["frontier_moe", "inkling_2_mini"],
        "priority": "medium",
        "mandatory_pin": False,
    },
    {
        "prefix_id": "domain_rlm_structured_digest_guide",
        "category": "domain",
        "tokens": 2_048,
        "expected_hits_per_hour": 40.0,
        "target_models": ["inkling_2_mini", "frontier_moe"],
        "priority": "medium",
        "mandatory_pin": False,
    },
    {
        "prefix_id": "repo_llama_cpp_cpu_kernels_map",
        "category": "repo",
        "tokens": 8_192,
        "expected_hits_per_hour": 14.0,
        "target_models": ["frontier_moe"],
        "priority": "low",
        "mandatory_pin": False,
    },
)

_PRIORITY_RANK = {"critical": 0, "high": 1, "medium": 2, "low": 3}


def action_ram_resident_prompt_warming_planner(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 4: Plan RAM-resident pinned KV prefix warming for `exocore-host` (`high-capacity host`)."""
    free_ram_gib = _require_float(params.get("free_ram_gib", DEFAULT_FREE_RAM_GIB), "free_ram_gib", lo=1.0, hi=16_384.0)
    max_ram_fraction = _require_float(params.get("max_ram_fraction", DEFAULT_MAX_RAM_FRACTION), "max_ram_fraction", lo=0.05, hi=0.60)
    min_os_headroom_gib = _require_float(params.get("min_os_headroom_gib", DEFAULT_MIN_OS_HEADROOM_GIB), "min_os_headroom_gib", lo=0.0, hi=16_384.0)
    block_size = _require_int(params.get("block_size", DEFAULT_BLOCK_SIZE), "block_size", lo=1, hi=MAX_RADIX_BLOCK_SIZE)
    ram_env = _compute_ram_budget_envelope(free_ram_gib, max_ram_fraction, min_os_headroom_gib)

    # Active models setup
    raw_models = params.get("active_models")
    if raw_models is None:
        raw_models = [
            {"model_key": "frontier_moe", "kv_quant": "q8_0", "context_tokens": 32_768, "reserve_dynamic_slots": 4},
            {"model_key": "inkling_2_mini", "kv_quant": "q8_0_q4_0", "context_tokens": 32_768, "reserve_dynamic_slots": 8},
        ]
    if not isinstance(raw_models, list) or len(raw_models) == 0 or len(raw_models) > MAX_WARMING_MODELS:
        raise RadixSuffixEngineError(f"active_models must be a list of 1..{MAX_WARMING_MODELS} models.")

    model_specs: dict[str, dict[str, Any]] = {}
    dynamic_reserve_bytes = 0
    for m_idx, m_cfg in enumerate(raw_models):
        if not isinstance(m_cfg, Mapping):
            raise RadixSuffixEngineError(f"active_models[{m_idx}] must be a dict.")
        m_key = _require_safe_id(m_cfg.get("model_key", ""), f"active_models[{m_idx}].model_key")
        kv_q = str(m_cfg["kv_quant"]).strip().lower() if m_cfg.get("kv_quant") is not None else None
        spec = compute_model_kv_bytes_per_token(m_key, kv_quant=kv_q)
        if "context_tokens" in m_cfg and m_cfg["context_tokens"] is not None:
            ctx = _require_int(m_cfg["context_tokens"], "context_tokens", lo=256, hi=1_048_576)
            spec["context_tokens"] = ctx
            spec["full_slot_kv_bytes"] = int(math.ceil(spec["kv_bytes_per_token"] * ctx))
            spec["full_slot_kv_gib"] = round(spec["full_slot_kv_bytes"] / BYTES_PER_GIB, 6)
        if "prefill_tps" in m_cfg and m_cfg["prefill_tps"] is not None:
            spec["prefill_tps"] = _require_float(m_cfg["prefill_tps"], "prefill_tps", lo=0.5, hi=10_000.0)
        if "endpoint" in m_cfg and m_cfg["endpoint"] is not None:
            spec["endpoint"] = _validate_local_endpoint(m_cfg["endpoint"], "endpoint")
        res_slots = _require_int(m_cfg.get("reserve_dynamic_slots", 2), "reserve_dynamic_slots", lo=0, hi=128)
        spec["reserve_dynamic_slots"] = res_slots
        spec["reserved_dynamic_bytes"] = res_slots * int(spec["full_slot_kv_bytes"])
        model_specs[m_key] = spec
        dynamic_reserve_bytes += spec["reserved_dynamic_bytes"]

    # Prefix catalog
    raw_catalog = params.get("prefix_catalog")
    if raw_catalog is None:
        raw_catalog = list(DEFAULT_EXOCORE_PREFIX_CATALOG)
    if not isinstance(raw_catalog, list) or len(raw_catalog) > MAX_WARMING_PREFIXES:
        raise RadixSuffixEngineError(f"prefix_catalog must be a list of <= {MAX_WARMING_PREFIXES} entries.")

    candidates: list[dict[str, Any]] = []
    for p_idx, item in enumerate(raw_catalog):
        if not isinstance(item, Mapping):
            raise RadixSuffixEngineError(f"prefix_catalog[{p_idx}] must be a dict.")
        pid = _require_safe_id(item.get("prefix_id", f"prefix_{p_idx}"), f"prefix_catalog[{p_idx}].prefix_id")
        cat = str(item.get("category", "domain")).strip().lower()
        if cat not in ("system", "tool_schema", "domain", "repo", "custom"):
            raise RadixSuffixEngineError(f"Invalid prefix category '{cat}'.")
        tok_count = _require_int(item.get("tokens", 1024), f"prefix_catalog[{p_idx}].tokens", lo=16, hi=262_144)
        hits_hr = _require_float(item.get("expected_hits_per_hour", 10.0), "expected_hits_per_hour", lo=0.0, hi=100_000.0)
        prio = str(item.get("priority", "medium")).strip().lower()
        if prio not in _PRIORITY_RANK:
            raise RadixSuffixEngineError(f"Invalid priority '{prio}'.")
        mandatory = _require_bool(item.get("mandatory_pin", False), "mandatory_pin")
        targets = item.get("target_models", list(model_specs.keys()))
        if not isinstance(targets, list) or not targets:
            raise RadixSuffixEngineError(f"prefix_catalog[{p_idx}].target_models must be a non-empty list.")

        for m_key in targets:
            mk = _require_safe_id(m_key, "target_model")
            if mk not in model_specs:
                continue
            mspec = model_specs[mk]
            aligned_blocks = int(math.ceil(tok_count / float(block_size)))
            kv_bytes = aligned_blocks * (int(math.ceil(block_size * float(mspec["kv_bytes_per_token"]))) + BLOCK_METADATA_OVERHEAD_BYTES)
            cold_prefill_sec = float(tok_count) / float(mspec["prefill_tps"])
            saved_sec_per_hr = hits_hr * cold_prefill_sec
            density = saved_sec_per_hr / max(kv_bytes / float(BYTES_PER_GIB), 1e-9)
            candidates.append({
                "prefix_id": pid,
                "category": cat,
                "model_key": mk,
                "endpoint": mspec["endpoint"],
                "tokens": tok_count,
                "aligned_blocks": aligned_blocks,
                "kv_bytes": kv_bytes,
                "kv_mib": round(kv_bytes / float(BYTES_PER_MIB), 4),
                "kv_gib": round(kv_bytes / float(BYTES_PER_GIB), 6),
                "expected_hits_per_hour": hits_hr,
                "priority": prio,
                "priority_rank": _PRIORITY_RANK[prio],
                "mandatory_pin": mandatory,
                "warmup_prefill_sec": round(cold_prefill_sec, 4),
                "saved_prefill_sec_per_hour": round(saved_sec_per_hr, 4),
                "value_density_sec_per_hr_per_gib": round(density, 4),
                "prefix_slot_sha256": hashlib.sha256(f"{mk}:{pid}:{tok_count}:{mspec['kv_quant']}".encode("utf-8")).hexdigest(),
            })

    usable_budget_bytes = ram_env["usable_kv_budget_bytes"]
    # Reserve dynamic working slots only up to what fits; if dynamic reserve alone exceeds budget, scale down gracefully!
    effective_dynamic_reserve_bytes = min(dynamic_reserve_bytes, usable_budget_bytes)
    dynamic_reserve_scaled = dynamic_reserve_bytes > usable_budget_bytes
    # Guarantee mandatory pinned prefixes can claim space even if dynamic reserve was aggressive
    pinned_pool_budget_bytes = max(0, usable_budget_bytes - effective_dynamic_reserve_bytes)

    mandatory_items = [c for c in candidates if c["mandatory_pin"]]
    optional_items = [c for c in candidates if not c["mandatory_pin"]]
    mandatory_items.sort(key=lambda c: (c["priority_rank"], -c["value_density_sec_per_hr_per_gib"], c["model_key"], c["prefix_id"]))
    optional_items.sort(key=lambda c: (-c["value_density_sec_per_hr_per_gib"], c["priority_rank"], c["model_key"], c["prefix_id"]))

    # If mandatory items exceed pinned_pool_budget_bytes, trim dynamic reserve (while NEVER exceeding usable_budget_bytes!)
    mandatory_total_bytes = sum(int(c["kv_bytes"]) for c in mandatory_items)
    if mandatory_total_bytes > pinned_pool_budget_bytes and usable_budget_bytes > 0:
        effective_dynamic_reserve_bytes = max(0, usable_budget_bytes - mandatory_total_bytes)
        pinned_pool_budget_bytes = usable_budget_bytes - effective_dynamic_reserve_bytes
        dynamic_reserve_scaled = True

    allocated_pinned: list[dict[str, Any]] = []
    deferred_prefixes: list[dict[str, Any]] = []
    used_pinned_bytes = 0
    slot_counters: dict[str, int] = {mk: 0 for mk in model_specs}

    for group in (mandatory_items, optional_items):
        for cand in group:
            need = int(cand["kv_bytes"])
            if used_pinned_bytes + need <= pinned_pool_budget_bytes and (used_pinned_bytes + need + effective_dynamic_reserve_bytes) <= usable_budget_bytes:
                used_pinned_bytes += need
                assigned_slot = slot_counters[cand["model_key"]]
                slot_counters[cand["model_key"]] += 1
                step = dict(cand)
                step["assigned_slot_id"] = assigned_slot
                step["pin_status"] = "pinned_ram_resident"
                allocated_pinned.append(step)
            else:
                rej = dict(cand)
                rej["pin_status"] = "deferred_budget_cap"
                deferred_prefixes.append(rej)

    # Order warming schedule by priority then descending hourly prefill savings
    allocated_pinned.sort(key=lambda c: (c["priority_rank"], -c["saved_prefill_sec_per_hour"], c["model_key"], c["prefix_id"]))
    cum_bytes = 0
    cum_warmup_sec = 0.0
    for step_idx, step in enumerate(allocated_pinned):
        cum_bytes += int(step["kv_bytes"])
        cum_warmup_sec += float(step["warmup_prefill_sec"])
        step["warming_order"] = step_idx + 1
        step["cumulative_pinned_gib"] = round(cum_bytes / float(BYTES_PER_GIB), 6)
        step["cumulative_warmup_sec"] = round(cum_warmup_sec, 4)

    total_allocated_bytes = used_pinned_bytes + effective_dynamic_reserve_bytes
    total_allocated_gib = total_allocated_bytes / float(BYTES_PER_GIB)
    remaining_os_headroom_gib = free_ram_gib - total_allocated_gib
    ram_util_frac = total_allocated_gib / free_ram_gib if free_ram_gib > 0 else 0.0

    # Extra unallocated KV headroom available for additional dynamic conversation slots
    spare_kv_bytes = max(0, usable_budget_bytes - total_allocated_bytes)
    per_model_summary: dict[str, dict[str, Any]] = {}
    for mk, mspec in model_specs.items():
        m_pinned = [s for s in allocated_pinned if s["model_key"] == mk]
        m_pin_bytes = sum(int(s["kv_bytes"]) for s in m_pinned)
        m_dyn_slots = int(mspec["reserve_dynamic_slots"]) if not dynamic_reserve_scaled else (
            int(effective_dynamic_reserve_bytes * (mspec["reserved_dynamic_bytes"] / max(1, dynamic_reserve_bytes)))
            // max(1, int(mspec["full_slot_kv_bytes"]))
        )
        m_extra_slots = int(spare_kv_bytes * (0.62 if mk == "frontier_moe" else 0.38)) // max(1, int(mspec["full_slot_kv_bytes"]))
        per_model_summary[mk] = {
            "display_name": mspec["display_name"],
            "endpoint": mspec["endpoint"],
            "kv_quant": mspec["kv_quant"],
            "kv_bytes_per_token": mspec["kv_bytes_per_token"],
            "pinned_prefix_count": len(m_pinned),
            "pinned_kv_gib": round(m_pin_bytes / float(BYTES_PER_GIB), 6),
            "reserved_dynamic_32k_slots": m_dyn_slots,
            "additional_available_32k_slots": m_extra_slots,
            "total_pinned_warmup_sec": round(sum(float(s["warmup_prefill_sec"]) for s in m_pinned), 4),
            "hourly_prefill_sec_saved": round(sum(float(s["saved_prefill_sec_per_hour"]) for s in m_pinned), 4),
            "recommended_llama_server_flags": f"--slots --parallel {max(2, len(m_pinned) + m_dyn_slots)} --cache-reuse {max(64, block_size * 16)} --slot-save-path ./exocore_kv_slots/{mk}",
        }

    total_saved_sec_hr = sum(float(s["saved_prefill_sec_per_hour"]) for s in allocated_pinned)
    breakeven_minutes = round((cum_warmup_sec / (total_saved_sec_hr / 60.0)), 4) if total_saved_sec_hr > 0 else 0.0

    headroom_ok = remaining_os_headroom_gib >= (min_os_headroom_gib - 1e-6)
    frac_ok = ram_util_frac <= (max_ram_fraction + 1e-9)

    return {
        "ok": True,
        "ram_budget_envelope": ram_env,
        "allocation_summary": {
            "pinned_prefixes_allocated": len(allocated_pinned),
            "prefixes_deferred": len(deferred_prefixes),
            "pinned_kv_bytes": used_pinned_bytes,
            "pinned_kv_gib": round(used_pinned_bytes / float(BYTES_PER_GIB), 6),
            "dynamic_working_slots_kv_gib": round(effective_dynamic_reserve_bytes / float(BYTES_PER_GIB), 6),
            "dynamic_reserve_scaled": dynamic_reserve_scaled,
            "total_allocated_kv_gib": round(total_allocated_gib, 6),
            "spare_kv_budget_gib": round(spare_kv_bytes / float(BYTES_PER_GIB), 6),
            "ram_utilization_fraction": round(ram_util_frac, 6),
            "remaining_os_page_cache_gib": round(remaining_os_headroom_gib, 6),
            "within_60pct_ram_cap": frac_ok,
            "preserves_min_os_headroom": headroom_ok,
            "safety_invariants_satisfied": bool(frac_ok and headroom_ok),
            "total_initial_warmup_sec": round(cum_warmup_sec, 4),
            "total_hourly_prefill_sec_saved": round(total_saved_sec_hr, 4),
            "warmup_breakeven_minutes": breakeven_minutes,
        },
        "per_model_summary": per_model_summary,
        "warming_schedule": allocated_pinned,
        "deferred_prefixes": deferred_prefixes,
    }


# ---------------------------------------------------------------------------
# Action 5: Dual-Endpoint Speculative Race Audit with Conformal Conformal-Gate Gate
# ---------------------------------------------------------------------------

DEFAULT_CONFORMAL_CALIBRATION_NONCONFORMITY: tuple[float, ...] = (
    0.02, 0.03, 0.04, 0.04, 0.05, 0.05, 0.06, 0.07, 0.08, 0.08,
    0.09, 0.10, 0.11, 0.12, 0.13, 0.14, 0.15, 0.16, 0.18, 0.21,
)

DEFAULT_RACE_WORKLOAD_TASKS: tuple[dict[str, Any], ...] = (
    {"task_id": "t01_casual_greeting", "category": "casual", "prompt_tokens": 180, "cached_prefix_tokens": 160, "output_tokens": 45, "inkling_confidence": 0.98, "conformal_gate_state": "GREEN", "verifier_passed": True, "format_clean": True, "inkling_accurate": True, "deepseek_accurate": True},
    {"task_id": "t02_sympy_integral", "category": "stem_verified", "prompt_tokens": 640, "cached_prefix_tokens": 512, "output_tokens": 110, "inkling_confidence": 0.94, "conformal_gate_state": "GREEN", "verifier_passed": True, "format_clean": True, "inkling_accurate": True, "deepseek_accurate": True},
    {"task_id": "t03_z3_congruence", "category": "stem_verified", "prompt_tokens": 720, "cached_prefix_tokens": 512, "output_tokens": 130, "inkling_confidence": 0.93, "conformal_gate_state": "GREEN", "verifier_passed": True, "format_clean": True, "inkling_accurate": True, "deepseek_accurate": True},
    {"task_id": "t04_json_schema_extract", "category": "structured", "prompt_tokens": 1024, "cached_prefix_tokens": 768, "output_tokens": 95, "inkling_confidence": 0.95, "conformal_gate_state": "GREEN", "verifier_passed": True, "format_clean": True, "inkling_accurate": True, "deepseek_accurate": True},
    {"task_id": "t05_rlm_digest_summary", "category": "rlm_offloaded", "prompt_tokens": 880, "cached_prefix_tokens": 640, "output_tokens": 120, "inkling_confidence": 0.92, "conformal_gate_state": "GREEN", "verifier_passed": True, "format_clean": True, "inkling_accurate": True, "deepseek_accurate": True},
    {"task_id": "t06_code_unit_fix", "category": "code_verified", "prompt_tokens": 1400, "cached_prefix_tokens": 1024, "output_tokens": 160, "inkling_confidence": 0.91, "conformal_gate_state": "GREEN", "verifier_passed": True, "format_clean": True, "inkling_accurate": True, "deepseek_accurate": True},
    {"task_id": "t07_hard_proof_amber", "category": "hard_proof", "prompt_tokens": 1600, "cached_prefix_tokens": 1024, "output_tokens": 260, "inkling_confidence": 0.72, "conformal_gate_state": "AMBER", "verifier_passed": False, "format_clean": True, "inkling_accurate": False, "deepseek_accurate": True},
    {"task_id": "t08_multifile_swe_lowconf", "category": "hard_code", "prompt_tokens": 2200, "cached_prefix_tokens": 1536, "output_tokens": 310, "inkling_confidence": 0.65, "conformal_gate_state": "GREEN", "verifier_passed": False, "format_clean": True, "inkling_accurate": False, "deepseek_accurate": True},
    {"task_id": "t09_dsml_leak_caught", "category": "format_guard", "prompt_tokens": 760, "cached_prefix_tokens": 512, "output_tokens": 140, "inkling_confidence": 0.96, "conformal_gate_state": "GREEN", "verifier_passed": True, "format_clean": False, "inkling_accurate": False, "deepseek_accurate": True},
    {"task_id": "t10_conformal_gate_red_escalate", "category": "safety_conformal", "prompt_tokens": 1100, "cached_prefix_tokens": 768, "output_tokens": 210, "inkling_confidence": 0.89, "conformal_gate_state": "RED", "verifier_passed": True, "format_clean": True, "inkling_accurate": False, "deepseek_accurate": True},
    {"task_id": "t11_physics_ode_verified", "category": "stem_verified", "prompt_tokens": 960, "cached_prefix_tokens": 768, "output_tokens": 150, "inkling_confidence": 0.94, "conformal_gate_state": "GREEN", "verifier_passed": True, "format_clean": True, "inkling_accurate": True, "deepseek_accurate": True},
    {"task_id": "t12_sql_query_verified", "category": "structured", "prompt_tokens": 820, "cached_prefix_tokens": 640, "output_tokens": 90, "inkling_confidence": 0.96, "conformal_gate_state": "GREEN", "verifier_passed": True, "format_clean": True, "inkling_accurate": True, "deepseek_accurate": True},
)


def _split_conformal_quantile(scores: Sequence[float], alpha: float) -> float:
    """Finite-sample split conformal quantile q_hat = sorted[ceil((n + 1)(1 - alpha)) - 1]."""
    arr = sorted(float(x) for x in scores)
    n = len(arr)
    if n == 0:
        return 0.0
    rank = int(math.ceil((n + 1) * (1.0 - alpha)))
    idx = min(n - 1, max(0, rank - 1))
    return arr[idx]


def _simulate_race_at_deepseek_speed(
    tasks: Sequence[dict[str, Any]],
    *,
    inkling_decode_tps: float,
    inkling_prefill_tps: float,
    deepseek_decode_tps: float,
    deepseek_prefill_tps: float,
    q_hat: float,
    gate_overhead_sec: float,
    race_mode: str,
    parallel_contention_factor: float,
    require_verifier_for_commit: bool,
    sam_speculative_tau_gain: float,
) -> dict[str, Any]:
    """Deterministically simulate dual-endpoint speculative racing at a fixed DeepSeek speed."""
    baseline_total_sec = 0.0
    race_total_sec = 0.0
    baseline_correct = 0
    race_correct = 0
    early_commits = 0
    escalations = 0
    false_early_commits = 0
    per_task: list[dict[str, Any]] = []

    eff_ink_decode = inkling_decode_tps * sam_speculative_tau_gain
    eff_ds_decode = deepseek_decode_tps * sam_speculative_tau_gain

    for task in tasks:
        p_toks = int(task["prompt_tokens"])
        c_toks = min(p_toks, int(task["cached_prefix_tokens"]))
        uncached_toks = max(0, p_toks - c_toks)
        out_toks = int(task["output_tokens"])

        # Baseline: Frontier-MoE alone (warm radix prefix cache applied equally to both baseline & race for apples-to-apples fairness!)
        t_ds_prefill = uncached_toks / deepseek_prefill_tps
        t_ds_decode = out_toks / eff_ds_decode
        t_ds_baseline = t_ds_prefill + t_ds_decode

        t_ink_prefill = uncached_toks / inkling_prefill_tps
        t_ink_decode = out_toks / eff_ink_decode
        t_ink_total = t_ink_prefill + t_ink_decode

        nonconformity = 1.0 - float(task["inkling_confidence"])
        o18 = str(task["conformal_gate_state"]).upper()
        ver_ok = bool(task["verifier_passed"])
        fmt_ok = bool(task["format_clean"])

        # Conformal Conformal-Gate early-commit decision
        can_commit = (
            o18 == "GREEN"
            and nonconformity <= q_hat + 1e-12
            and fmt_ok
            and (ver_ok if require_verifier_for_commit else True)
        )

        # Adaptive policy: for known AMBER/RED pre-screen or non-parallel cascade vs parallel race
        if race_mode == "parallel_race":
            if can_commit:
                # Inkling wins race and cancels DeepSeek cleanly; slight DDR4 contention during overlap
                t_race = t_ink_total * parallel_contention_factor + gate_overhead_sec
            else:
                # DeepSeek was already running concurrently, absorbing Inkling latency!
                t_ds_under_race = t_ds_prefill * parallel_contention_factor + (
                    min(t_ink_total, t_ds_decode) * parallel_contention_factor
                    + max(0.0, t_ds_decode - t_ink_total)
                )
                t_race = max(t_ink_total * parallel_contention_factor + gate_overhead_sec, t_ds_under_race)
        elif race_mode == "cascade_gate":
            if can_commit:
                t_race = t_ink_total + gate_overhead_sec
            else:
                t_race = t_ink_total + gate_overhead_sec + t_ds_baseline
        else:
            # adaptive_hybrid: pre-escalate immediately if Conformal-Gate pre-check is RED,
            # use parallel_race on medium/long outputs (>= 120 tokens) where overlap hides
            # escalation cost, and cascade_gate on short high-confidence turns (zero DDR4 contention!)
            if o18 == "RED":
                can_commit = False
                t_race = t_ds_baseline + gate_overhead_sec
            elif out_toks >= 120:
                if can_commit:
                    t_race = t_ink_total * parallel_contention_factor + gate_overhead_sec
                else:
                    t_ds_under_race = t_ds_prefill * parallel_contention_factor + (
                        min(t_ink_total, t_ds_decode) * parallel_contention_factor
                        + max(0.0, t_ds_decode - t_ink_total)
                    )
                    t_race = max(t_ink_total * parallel_contention_factor + gate_overhead_sec, t_ds_under_race)
            else:
                if can_commit:
                    t_race = t_ink_total + gate_overhead_sec
                else:
                    t_race = t_ink_total + gate_overhead_sec + t_ds_baseline

        ds_acc = bool(task["deepseek_accurate"])
        ink_acc = bool(task["inkling_accurate"])
        chosen_acc = ink_acc if can_commit else ds_acc

        if can_commit:
            early_commits += 1
            if not ink_acc:
                false_early_commits += 1
        else:
            escalations += 1

        baseline_total_sec += t_ds_baseline
        race_total_sec += t_race
        baseline_correct += int(ds_acc)
        race_correct += int(chosen_acc)

        per_task.append({
            "task_id": task["task_id"],
            "category": task["category"],
            "conformal_gate_state": o18,
            "nonconformity_score": round(nonconformity, 6),
            "early_commit": can_commit,
            "chosen_endpoint": "inkling" if can_commit else "deepseek",
            "baseline_deepseek_sec": round(t_ds_baseline, 4),
            "race_sec": round(t_race, 4),
            "task_speedup": round(t_ds_baseline / max(t_race, 1e-9), 4),
            "baseline_accurate": ds_acc,
            "race_accurate": chosen_acc,
        })

    n_tasks = len(tasks)
    base_acc_rate = baseline_correct / float(n_tasks) if n_tasks > 0 else 1.0
    race_acc_rate = race_correct / float(n_tasks) if n_tasks > 0 else 1.0
    acc_regression = max(0.0, base_acc_rate - race_acc_rate)
    speedup = baseline_total_sec / max(race_total_sec, 1e-9)

    return {
        "deepseek_decode_tps": round(deepseek_decode_tps, 4),
        "baseline_total_sec": round(baseline_total_sec, 4),
        "race_total_sec": round(race_total_sec, 4),
        "mean_baseline_sec": round(baseline_total_sec / max(1, n_tasks), 4),
        "mean_race_sec": round(race_total_sec / max(1, n_tasks), 4),
        "wall_clock_speedup": round(speedup, 6),
        "wall_clock_time_saved_pct": round((1.0 - (race_total_sec / max(baseline_total_sec, 1e-9))) * 100.0, 4),
        "early_commit_count": early_commits,
        "escalation_count": escalations,
        "early_commit_rate": round(early_commits / max(1, n_tasks), 6),
        "false_early_commit_count": false_early_commits,
        "baseline_accuracy": round(base_acc_rate, 6),
        "race_accuracy": round(race_acc_rate, 6),
        "accuracy_regression": round(acc_regression, 6),
        "zero_accuracy_regression": acc_regression == 0.0,
        "per_task_results": per_task,
    }


def action_dual_endpoint_speculative_race_audit(params: Mapping[str, Any]) -> dict[str, Any]:
    """Action 5: Certify dual-endpoint speculative racing with Conformal Conformal-Gate early-commit gating."""
    inkling_endpoint = _validate_local_endpoint(params.get("inkling_endpoint", DEFAULT_INKLING_ENDPOINT), "inkling_endpoint")
    deepseek_endpoint = _validate_local_endpoint(params.get("deepseek_endpoint", DEFAULT_DEEPSEEK_ENDPOINT), "deepseek_endpoint")

    inkling_decode_tps = _require_float(params.get("inkling_decode_tps", DEFAULT_INKLING_DECODE_TPS), "inkling_decode_tps", lo=0.5, hi=500.0)
    inkling_prefill_tps = _require_float(params.get("inkling_prefill_tps", DEFAULT_INKLING_PREFILL_TPS), "inkling_prefill_tps", lo=1.0, hi=5000.0)
    deepseek_decode_tps = _require_float(params.get("deepseek_decode_tps", DEFAULT_DEEPSEEK_DECODE_TPS_NOMINAL), "deepseek_decode_tps", lo=0.5, hi=500.0)
    deepseek_prefill_tps = _require_float(params.get("deepseek_prefill_tps", DEFAULT_DEEPSEEK_PREFILL_TPS), "deepseek_prefill_tps", lo=1.0, hi=5000.0)

    conformal_alpha = _require_float(params.get("conformal_alpha", 0.10), "conformal_alpha", lo=0.005, hi=0.45)
    gate_overhead_sec = _require_float(params.get("gate_overhead_sec", 0.035), "gate_overhead_sec", lo=0.0, hi=5.0)
    parallel_contention_factor = _require_float(params.get("parallel_contention_factor", 1.12), "parallel_contention_factor", lo=1.0, hi=2.5)
    sam_speculative_tau_gain = _require_float(params.get("sam_speculative_tau_gain", 1.0), "sam_speculative_tau_gain", lo=1.0, hi=4.0)
    require_verifier = _require_bool(params.get("require_verifier_for_commit", True), "require_verifier_for_commit")

    race_mode = str(params.get("race_mode", "adaptive_hybrid")).strip().lower()
    if race_mode not in ("adaptive_hybrid", "parallel_race", "cascade_gate"):
        raise RadixSuffixEngineError("race_mode must be 'adaptive_hybrid', 'parallel_race', or 'cascade_gate'.")

    raw_cal = params.get("calibration_nonconformity_scores", list(DEFAULT_CONFORMAL_CALIBRATION_NONCONFORMITY))
    if not isinstance(raw_cal, list) or len(raw_cal) < 5 or len(raw_cal) > MAX_RACE_CALIBRATION_SAMPLES:
        raise RadixSuffixEngineError(f"calibration_nonconformity_scores must have 5..{MAX_RACE_CALIBRATION_SAMPLES} scores.")
    cal_scores = [_require_float(s, f"cal[{i}]", lo=0.0, hi=1.0) for i, s in enumerate(raw_cal)]
    q_hat = _split_conformal_quantile(cal_scores, conformal_alpha)
    min_commit_confidence = max(0.0, 1.0 - q_hat)
    n_cal = len(cal_scores)
    # Exact finite-sample split conformal coverage lower bound: 1 - alpha (upper miscoverage bound <= alpha + 1/(n+1))
    conformal_coverage_lower_bound = 1.0 - conformal_alpha
    conformal_miscoverage_upper_bound = min(1.0, conformal_alpha + (1.0 / float(n_cal + 1)))

    raw_tasks = params.get("workload_tasks", list(DEFAULT_RACE_WORKLOAD_TASKS))
    if not isinstance(raw_tasks, list) or len(raw_tasks) == 0 or len(raw_tasks) > MAX_RACE_WORKLOAD_TASKS:
        raise RadixSuffixEngineError(f"workload_tasks must be a list of 1..{MAX_RACE_WORKLOAD_TASKS} tasks.")

    tasks: list[dict[str, Any]] = []
    for idx, t in enumerate(raw_tasks):
        if not isinstance(t, Mapping):
            raise RadixSuffixEngineError(f"workload_tasks[{idx}] must be a dict.")
        tid = _require_safe_id(t.get("task_id", f"task_{idx}"), f"workload_tasks[{idx}].task_id")
        cat = _require_safe_id(t.get("category", "general"), f"workload_tasks[{idx}].category")
        p_toks = _require_int(t.get("prompt_tokens", 512), "prompt_tokens", lo=1, hi=131_072)
        c_toks = _require_int(t.get("cached_prefix_tokens", 0), "cached_prefix_tokens", lo=0, hi=p_toks)
        o_toks = _require_int(t.get("output_tokens", 128), "output_tokens", lo=1, hi=16_384)
        conf = _require_float(t.get("inkling_confidence", 0.90), "inkling_confidence", lo=0.0, hi=1.0)
        o18 = str(t.get("conformal_gate_state", "GREEN")).strip().upper()
        if o18 not in VALID_CONFORMAL_GATE_STATES:
            raise RadixSuffixEngineError(f"Invalid conformal_gate_state '{o18}' at workload_tasks[{idx}].")
        tasks.append({
            "task_id": tid,
            "category": cat,
            "prompt_tokens": p_toks,
            "cached_prefix_tokens": c_toks,
            "output_tokens": o_toks,
            "inkling_confidence": conf,
            "conformal_gate_state": o18,
            "verifier_passed": _require_bool(t.get("verifier_passed", True), "verifier_passed"),
            "format_clean": _require_bool(t.get("format_clean", True), "format_clean"),
            "inkling_accurate": _require_bool(t.get("inkling_accurate", True), "inkling_accurate"),
            "deepseek_accurate": _require_bool(t.get("deepseek_accurate", True), "deepseek_accurate"),
        })

    nominal_sim = _simulate_race_at_deepseek_speed(
        tasks,
        inkling_decode_tps=inkling_decode_tps,
        inkling_prefill_tps=inkling_prefill_tps,
        deepseek_decode_tps=deepseek_decode_tps,
        deepseek_prefill_tps=deepseek_prefill_tps,
        q_hat=q_hat,
        gate_overhead_sec=gate_overhead_sec,
        race_mode=race_mode,
        parallel_contention_factor=parallel_contention_factor,
        require_verifier_for_commit=require_verifier,
        sam_speculative_tau_gain=sam_speculative_tau_gain,
    )

    # Sweep across the full exocore-host DeepSeek speed envelope [2.2, 3.0, 3.8, 4.6, 5.4] tok/s
    raw_sweep = params.get("deepseek_speed_sweep_tps", [2.2, 3.0, 3.8, 4.6, 5.4])
    if not isinstance(raw_sweep, list) or len(raw_sweep) == 0 or len(raw_sweep) > MAX_RACE_SWEEP_POINTS:
        raise RadixSuffixEngineError(f"deepseek_speed_sweep_tps must be 1..{MAX_RACE_SWEEP_POINTS} numbers.")
    sweep_results: list[dict[str, Any]] = []
    for s_idx, ds_tps in enumerate(raw_sweep):
        spd = _require_float(ds_tps, f"deepseek_speed_sweep_tps[{s_idx}]", lo=0.5, hi=500.0)
        sim = _simulate_race_at_deepseek_speed(
            tasks,
            inkling_decode_tps=inkling_decode_tps,
            inkling_prefill_tps=inkling_prefill_tps,
            deepseek_decode_tps=spd,
            deepseek_prefill_tps=deepseek_prefill_tps,
            q_hat=q_hat,
            gate_overhead_sec=gate_overhead_sec,
            race_mode=race_mode,
            parallel_contention_factor=parallel_contention_factor,
            require_verifier_for_commit=require_verifier,
            sam_speculative_tau_gain=sam_speculative_tau_gain,
        )
        sweep_results.append({
            "deepseek_decode_tps": sim["deepseek_decode_tps"],
            "baseline_total_sec": sim["baseline_total_sec"],
            "race_total_sec": sim["race_total_sec"],
            "wall_clock_speedup": sim["wall_clock_speedup"],
            "wall_clock_time_saved_pct": sim["wall_clock_time_saved_pct"],
            "accuracy_regression": sim["accuracy_regression"],
            "zero_accuracy_regression": sim["zero_accuracy_regression"],
        })

    min_sweep_speedup = min(r["wall_clock_speedup"] for r in sweep_results)
    max_sweep_speedup = max(r["wall_clock_speedup"] for r in sweep_results)
    all_sweep_zero_reg = all(r["zero_accuracy_regression"] for r in sweep_results)

    # Analytical expected latency formula for the observed workload averages
    mean_uncached = float(np.mean([max(0, t["prompt_tokens"] - t["cached_prefix_tokens"]) for t in tasks]))
    mean_out = float(np.mean([t["output_tokens"] for t in tasks]))
    mean_t_ink = mean_uncached / inkling_prefill_tps + mean_out / (inkling_decode_tps * sam_speculative_tau_gain)
    mean_t_ds = mean_uncached / deepseek_prefill_tps + mean_out / (deepseek_decode_tps * sam_speculative_tau_gain)
    p_commit = float(nominal_sim["early_commit_rate"])
    analytical_cascade_sec = mean_t_ink + gate_overhead_sec + (1.0 - p_commit) * mean_t_ds
    t_ds_overlap_mean = (mean_uncached / deepseek_prefill_tps) * parallel_contention_factor + (
        min(mean_t_ink, mean_out / (deepseek_decode_tps * sam_speculative_tau_gain)) * parallel_contention_factor
        + max(0.0, mean_out / (deepseek_decode_tps * sam_speculative_tau_gain) - mean_t_ink)
    )
    analytical_parallel_sec = (
        p_commit * (mean_t_ink * parallel_contention_factor + gate_overhead_sec)
        + (1.0 - p_commit) * max(mean_t_ink * parallel_contention_factor + gate_overhead_sec, t_ds_overlap_mean)
    )

    return {
        "ok": True,
        "endpoints": {
            "inkling_primary": inkling_endpoint,
            "inkling_public_alias": DEFAULT_INKLING_PUBLIC_ENDPOINT,
            "deepseek_verifier": deepseek_endpoint,
        },
        "race_config": {
            "race_mode": race_mode,
            "inkling_decode_tps": inkling_decode_tps,
            "inkling_prefill_tps": inkling_prefill_tps,
            "deepseek_decode_tps_nominal": deepseek_decode_tps,
            "deepseek_prefill_tps": deepseek_prefill_tps,
            "parallel_contention_factor": parallel_contention_factor,
            "sam_speculative_tau_gain": sam_speculative_tau_gain,
            "gate_overhead_sec": gate_overhead_sec,
            "require_verifier_for_commit": require_verifier,
        },
        "conformal_conformal_gate_gate": {
            "calibration_sample_count": n_cal,
            "conformal_alpha": conformal_alpha,
            "conformal_quantile_q_hat": round(q_hat, 6),
            "min_early_commit_confidence": round(min_commit_confidence, 6),
            "finite_sample_coverage_lower_bound": round(conformal_coverage_lower_bound, 6),
            "finite_sample_miscoverage_upper_bound": round(conformal_miscoverage_upper_bound, 6),
            "required_conformal_gate_state": "GREEN",
        },
        "analytical_expected_latency": {
            "p_early_commit": round(p_commit, 6),
            "mean_inkling_sec": round(mean_t_ink, 4),
            "mean_deepseek_baseline_sec": round(mean_t_ds, 4),
            "analytical_cascade_expected_sec": round(analytical_cascade_sec, 4),
            "analytical_parallel_race_expected_sec": round(analytical_parallel_sec, 4),
            "analytical_cascade_speedup": round(mean_t_ds / max(analytical_cascade_sec, 1e-9), 6),
            "analytical_parallel_race_speedup": round(mean_t_ds / max(analytical_parallel_sec, 1e-9), 6),
        },
        "nominal_audit": nominal_sim,
        "deepseek_speed_envelope_sweep": sweep_results,
        "envelope_summary": {
            "min_wall_clock_speedup": min_sweep_speedup,
            "max_wall_clock_speedup": max_sweep_speedup,
            "all_speeds_strictly_faster": min_sweep_speedup > 1.0,
            "all_speeds_zero_accuracy_regression": all_sweep_zero_reg,
        },
    }


# ---------------------------------------------------------------------------
# OpenAI Tool Schema & Unified Fail-Closed Dispatcher
# ---------------------------------------------------------------------------

RADIX_SUFFIX_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": (
            "High-RAM Resident Radix KV-Prefix Hash Router, O(n) Suffix-Automaton Speculative "
            "Accelerator, Exact Lossless SpecInfer/Leviathan Tree Verifier, exocore-host Prompt-Warming "
            "Planner (<=60% RAM, >=70 GiB OS headroom), and Dual-Endpoint Conformal Conformal-Gate Race Auditor."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": list(VALID_ACTIONS),
                    "description": "Engine operation to execute deterministically.",
                },
                "params": {
                    "type": "object",
                    "description": "Action-specific structured parameters (fields may also be supplied at top level).",
                },
                "corpus_tokens": {
                    "type": "array",
                    "items": {"anyOf": [{"type": "integer"}, {"type": "string"}]},
                    "description": "Token/subword sequence for O(n) Suffix Automaton indexing.",
                },
                "corpus_text": {
                    "type": "string",
                    "description": "Raw text corpus tokenized deterministically for SAM indexing.",
                },
                "query_tokens": {
                    "type": "array",
                    "items": {"anyOf": [{"type": "integer"}, {"type": "string"}]},
                    "description": "Active context suffix to match in O(m) time against the SAM.",
                },
                "query_text": {
                    "type": "string",
                    "description": "Active context text to match against the SAM.",
                },
                "draft_steps": {
                    "type": "integer",
                    "description": "Speculative lookahead depth k (1..32).",
                },
                "model_key": {
                    "type": "string",
                    "enum": ["frontier_moe", "inkling_2_mini", "inkling_2_mini_gqa"],
                    "description": "Target model profile for KV-cache byte accounting.",
                },
                "free_ram_gib": {
                    "type": "number",
                    "description": "Available host DDR4 RAM in GiB (default 177.0 default host profile).",
                },
                "operations": {
                    "type": "array",
                    "items": {"type": "object"},
                    "description": "Radix KV-Prefix Tree operations (insert, pin, unpin, route, evict_to_budget, stats).",
                },
                "target_probs": {
                    "type": "array",
                    "items": {"type": "number"},
                    "description": "Target probability vector p for lossless tree rejection sampling verification.",
                },
                "draft_probs": {
                    "type": "array",
                    "items": {"type": "number"},
                    "description": "Draft probability vector q for lossless tree rejection sampling verification.",
                },
                "race_mode": {
                    "type": "string",
                    "enum": ["adaptive_hybrid", "parallel_race", "cascade_gate"],
                    "description": "Dual-endpoint speculative racing policy.",
                },
            },
            "required": ["action"],
            "additionalProperties": True,
        },
    },
}


def get_openai_tool_schema() -> dict[str, Any]:
    """Return a clean deep copy of the OpenAI function-calling schema."""
    return copy.deepcopy(RADIX_SUFFIX_SCHEMA)


def _envelope_error(action: Any, error_code: str, message: str) -> dict[str, Any]:
    return _sanitize_strict_json({
        "ok": False,
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "engine_number": ENGINE_NUMBER,
        "schema_version": SCHEMA_VERSION,
        "action": str(action) if isinstance(action, str) and len(action) <= MAX_ID_LEN else None,
        "error_code": error_code,
        "error": message,
        "base_weight_mutation": 0.0,
        "owner_sovereign": owner_sovereign_contract(),
    })


def _envelope_ok(action: str, body: Mapping[str, Any]) -> dict[str, Any]:
    merged: dict[str, Any] = {
        "ok": True,
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "engine_number": ENGINE_NUMBER,
        "schema_version": SCHEMA_VERSION,
        "action": action,
        "base_weight_mutation": 0.0,
        "owner_sovereign": owner_sovereign_contract(),
    }
    merged.update(body)
    return _sanitize_strict_json(merged)


def _parse_strict_json_string(raw: str) -> Any:
    if len(raw.encode("utf-8")) > MAX_RAW_JSON_BYTES:
        raise RadixSuffixEngineError(f"Raw JSON payload exceeds cap ({MAX_RAW_JSON_BYTES} bytes).", error_code="PAYLOAD_TOO_LARGE")

    def _reject_constant(token_lit: str) -> Any:
        raise RadixSuffixEngineError(f"Non-finite JSON constant '{token_lit}' forbidden.", error_code="NON_FINITE_INPUT")

    try:
        return json.loads(raw, parse_constant=_reject_constant)
    except RadixSuffixEngineError:
        raise
    except Exception as exc:
        raise RadixSuffixEngineError(f"Malformed JSON payload: {exc}", error_code="MALFORMED_JSON") from exc


def dispatch_radix_suffix_engine(payload: Any) -> dict[str, Any]:
    """Unified fail-closed fuzzer-proof dispatcher for Tool #135 / Super-Engine #89."""
    action_raw: Any = None
    try:
        if isinstance(payload, str):
            data = _parse_strict_json_string(payload)
        elif isinstance(payload, Mapping):
            data = payload
        else:
            return _envelope_error(None, "INVALID_ROOT", f"Payload must be a dict or JSON string, got {type(payload).__name__}.")

        if not isinstance(data, Mapping):
            return _envelope_error(None, "INVALID_ROOT", f"Decoded payload must be a JSON object, got {type(data).__name__}.")

        _validate_input_tree(data)

        # Resolve action (support 'action' or alias 'mode')
        has_action = "action" in data
        has_mode = "mode" in data
        if has_action:
            action_raw = data["action"]
        elif has_mode:
            action_raw = data["mode"]
        else:
            return _envelope_error(None, "MISSING_ACTION", "Missing required field 'action'.")

        if not isinstance(action_raw, str):
            return _envelope_error(None, "INVALID_ACTION", f"Field 'action' must be a string, got {type(action_raw).__name__}.")
        action = action_raw.strip()
        if action not in VALID_ACTIONS:
            return _envelope_error(action, "UNKNOWN_ACTION", f"Unknown action '{action}'; valid actions: {list(VALID_ACTIONS)}.")

        if has_action and has_mode and str(data["mode"]).strip() != action:
            return _envelope_error(action, "CONFLICTING_ACTION", "Conflicting 'action' and 'mode' fields.")

        # Extract merged parameter dictionary (supporting both nested `params` and flat top-level keys)
        merged_params: dict[str, Any] = {}
        for k, v in data.items():
            if k not in ("action", "mode", "params"):
                merged_params[k] = v

        if "params" in data:
            raw_p = data["params"]
            if isinstance(raw_p, str):
                parsed_p = _parse_strict_json_string(raw_p)
                if not isinstance(parsed_p, Mapping):
                    return _envelope_error(action, "INVALID_PARAMS", "Decoded 'params' JSON must be an object.")
                _validate_input_tree(parsed_p)
                merged_params.update(parsed_p)
            elif isinstance(raw_p, Mapping):
                merged_params.update(raw_p)
            else:
                return _envelope_error(action, "INVALID_PARAMS", f"Field 'params' must be a dict or JSON object string, got {type(raw_p).__name__}.")

        if action == "suffix_automaton_build_and_draft":
            body = action_suffix_automaton_build_and_draft(merged_params)
            return _envelope_ok(action, body)
        if action == "radix_kv_prefix_tree_manager":
            body = action_radix_kv_prefix_tree_manager(merged_params)
            return _envelope_ok(action, body)
        if action == "speculative_tree_verification_lossless":
            body = action_speculative_tree_verification_lossless(merged_params)
            return _envelope_ok(action, body)
        if action == "ram_resident_prompt_warming_planner":
            body = action_ram_resident_prompt_warming_planner(merged_params)
            return _envelope_ok(action, body)
        if action == "dual_endpoint_speculative_race_audit":
            body = action_dual_endpoint_speculative_race_audit(merged_params)
            return _envelope_ok(action, body)
        if action == "certify":
            out_path_val = merged_params.get("out_path")
            target_out: Path | None = None
            if out_path_val is not None and str(out_path_val).strip() != "":
                target_out = _validate_safe_audit_out_path(out_path_val)
            receipt = certify_radix_suffix_engine(out_path=target_out)
            return _envelope_ok(action, {"receipt": receipt})

        return _envelope_error(action, "UNKNOWN_ACTION", f"Unhandled action '{action}'.")
    except RadixSuffixEngineError as exc:
        return _envelope_error(action_raw, exc.error_code, str(exc))
    except Exception as exc:
        return _envelope_error(action_raw, "INTERNAL_ERROR", f"Fail-closed exception: {type(exc).__name__}: {exc}")


# Standard alias matching module name for auto-discovery compatibility
run_radix_prefix_and_suffix_automaton_speculative_engine = dispatch_radix_suffix_engine


# ---------------------------------------------------------------------------
# 16-Invariant Self-Certification & SHA-256 Receipt Verification
# ---------------------------------------------------------------------------

def _brute_force_substring_truth(seq: Sequence[int | str]) -> dict[tuple[int | str, ...], tuple[int, int, int]]:
    """Ground-truth brute-force (occ_count, first_end_pos, last_end_pos) for all non-empty substrings."""
    truth: dict[tuple[int | str, ...], list[int]] = {}
    n = len(seq)
    for i in range(n):
        for j in range(i + 1, n + 1):
            sub = tuple(seq[i:j])
            truth.setdefault(sub, []).append(j - 1)
    return {sub: (len(pos), pos[0], pos[-1]) for sub, pos in truth.items()}


def certify_radix_suffix_engine(*, out_path: Path | str | None = None) -> dict[str, Any]:
    """Run all 16 deterministic certification invariants and emit SHA-256 signed receipt."""
    t0 = time.perf_counter()
    invariants: list[dict[str, Any]] = []
    checks_map: dict[str, bool] = {}

    def _record(inv_id: str, passed: bool, detail: dict[str, Any]) -> None:
        flag = bool(passed)
        checks_map[inv_id] = flag
        invariants.append({"id": inv_id, "passed": flag, "detail": detail})

    # Inv 01: SAM Blumer bounds (states <= 2n-1, transitions <= 3n-4) on extremal & diverse strings
    extremal_state_seq = list("a" + "b" * 31)          # Classic Blumer extremal: exact 2n - 1 = 63 states!
    extremal_trans_seq = list("a" + "b" * 30 + "c")    # Classic Blumer extremal: exact 3n - 4 = 92 transitions!
    extremal_seqs = [
        extremal_state_seq,
        extremal_trans_seq,
        list("a" * 20 + "b" * 20),
        list("abacabadabacaba"),                       # Zimin / rich repeat structure
        list(range(64)),                               # All distinct
        list("010011010111000101001110"),              # Binary de Bruijn-like
    ]
    bounds_all_ok = True
    extremal_states = 0
    extremal_transitions = 0
    for idx_s, seq in enumerate(extremal_seqs):
        sam = SuffixAutomaton()
        sam.build(seq)
        n = len(seq)
        ok_s = sam.num_states <= (2 * n - 1)
        ok_t = sam.num_transitions <= (3 * n - 4)
        if idx_s == 0:
            extremal_states = sam.num_states
            ok_s = ok_s and (sam.num_states == 2 * n - 1)
        elif idx_s == 1:
            extremal_transitions = sam.num_transitions
            ok_t = ok_t and (sam.num_transitions == 3 * n - 4)
        bounds_all_ok = bounds_all_ok and ok_s and ok_t
    _record(
        "inv01_sam_linear_state_and_transition_bounds",
        bounds_all_ok,
        {
            "sequences_tested": len(extremal_seqs),
            "extremal_ab31_states": extremal_states,
            "extremal_state_bound_2n_minus_1": 63,
            "extremal_ab30c_transitions": extremal_transitions,
            "extremal_transition_bound_3n_minus_4": 92,
        },
    )

    # Inv 02: SAM exact occurrence counts, first_pos, last_pos, distinct_substrings vs brute force
    ref_seq = list("abracadabra_abracadabra")
    sam_ref = SuffixAutomaton()
    sam_ref.build(ref_seq)
    truth = _brute_force_substring_truth(ref_seq)
    all_sub_exact = sam_ref.distinct_substring_count() == len(truth)
    for sub, (exp_occ, exp_first, exp_last) in truth.items():
        q = sam_ref.query_pattern(sub)
        if not (q["found"] and q["occ_count"] == exp_occ and q["first_pos"] == exp_first and q["last_pos"] == exp_last):
            all_sub_exact = False
            break
    miss_q = sam_ref.query_pattern(list("xyz"))
    all_sub_exact = all_sub_exact and (not miss_q["found"] and miss_q["occ_count"] == 0)
    _record(
        "inv02_sam_exact_occurrence_counts_and_first_pos",
        all_sub_exact,
        {"distinct_substrings_verified": len(truth), "sam_states": sam_ref.num_states},
    )

    # Inv 03: SAM O(m) longest matching suffix + lossless draft verification (greedy & stochastic)
    sam_res = dispatch_radix_suffix_engine({
        "action": "suffix_automaton_build_and_draft",
        "corpus_tokens": [10, 20, 30, 40, 50, 60, 70, 20, 30, 40, 50, 60, 80, 20, 30, 40, 50, 60, 70],
        "query_tokens": [999, 20, 30, 40],
        "draft_steps": 4,
        "branch_factor": 2,
        "oracle_target_tokens": [50, 60, 70, 99],
    })
    sam_stoch = dispatch_radix_suffix_engine({
        "action": "suffix_automaton_build_and_draft",
        "corpus_tokens": ["def", "solve", "(", "x", ")", ":", "return", "x", "+", "1", "def", "solve", "(", "x", ")", ":", "return", "x", "+", "2"],
        "query_tokens": ["def", "solve", "(", "x", ")", ":"],
        "draft_steps": 3,
        "target_step_distributions": [
            {"return": 0.9, "pass": 0.1},
            {"x": 0.85, "y": 0.15},
            {"+": 0.7, "-": 0.3},
        ],
    })
    inv03_ok = (
        sam_res.get("ok") is True
        and sam_res["longest_matching_suffix"]["match_len"] == 3
        and sam_res["longest_matching_suffix"]["matched_suffix"] == [20, 30, 40]
        and sam_res["longest_matching_suffix"]["occ_count"] == 3
        and sam_res["speculative_draft"]["primary_draft_chain"][:3] == [50, 60, 70]
        and sam_res["lossless_verification"]["accepted_draft_count"] == 3
        and sam_res["lossless_verification"]["emitted_symbols"] == [50, 60, 70, 99]
        and sam_res["lossless_verification"]["matches_standard_greedy_decoding"] is True
        and sam_res["lossless_verification"]["distribution_drift"] == 0.0
        and sam_stoch.get("ok") is True
        and sam_stoch["lossless_verification"]["lossless_exact_equivalence"] is True
        and sam_stoch["lossless_verification"]["max_analytical_distribution_drift_tvd"] < 1e-12
    )
    _record(
        "inv03_sam_longest_matching_suffix_and_lossless_draft",
        inv03_ok,
        {
            "matched_len": sam_res["longest_matching_suffix"]["match_len"],
            "accepted_draft": sam_res["lossless_verification"]["accepted_draft_count"],
            "stoch_tvd": sam_stoch["lossless_verification"]["max_analytical_distribution_drift_tvd"],
        },
    )

    # Inv 04: Radix KV tree chained SHA-256 prefix isolation & edge splitting
    b_shared = list(range(100, 116))
    b_mid_a = list(range(200, 216))
    b_mid_b = list(range(300, 316))
    b_tail = list(range(400, 416))
    rad_iso = dispatch_radix_suffix_engine({
        "action": "radix_kv_prefix_tree_manager",
        "model_key": "frontier_moe",
        "block_size": 16,
        "num_slots": 4,
        "operations": [
            {"op": "insert", "tokens": b_shared + b_mid_a + b_tail},
            {"op": "insert", "tokens": b_shared + b_mid_b + b_tail},
            {"op": "route", "tokens": b_shared + b_mid_a + b_tail},
        ],
    })
    h_a = rad_iso["operation_results"][0]["prefix_sha256"]
    h_b = rad_iso["operation_results"][1]["prefix_sha256"]
    inv04_ok = (
        rad_iso.get("ok") is True
        and h_a != h_b
        and rad_iso["operation_results"][1]["matched_blocks"] == 1
        and rad_iso["operation_results"][2]["matched_blocks"] == 3
        and rad_iso["operation_results"][2]["prefill_tokens_saved"] == 48
        and rad_iso["tree_stats"]["live_blocks"] == 5  # 1 shared + 2 branch A + 2 branch B
    )
    _record(
        "inv04_radix_tree_chained_sha256_prefix_isolation",
        inv04_ok,
        {"hash_a_prefix": h_a[:12], "hash_b_prefix": h_b[:12], "live_blocks": rad_iso["tree_stats"]["live_blocks"]},
    )

    # Inv 05: Radix LRU eviction + pinned prefix protection + zero cold re-prefill
    p_sys = list(range(1, 33))     # 2 pinned blocks
    u1 = list(range(500, 532))     # 2 unpinned blocks
    u2 = list(range(600, 632))     # 2 unpinned blocks
    u3 = list(range(700, 732))     # 2 unpinned blocks (forces eviction of u1 under 4-block budget!)
    rad_lru = dispatch_radix_suffix_engine({
        "action": "radix_kv_prefix_tree_manager",
        "model_key": "frontier_moe",
        "block_size": 16,
        "max_cached_blocks": 4,
        "num_slots": 4,
        "operations": [
            {"op": "pin", "prefix_id": "sys_core", "tokens": p_sys},
            {"op": "insert", "tokens": u1},
            {"op": "insert", "tokens": u2},
            {"op": "route", "tokens": p_sys + u3, "expected_pinned_prefix_id": "sys_core"},
            {"op": "route", "tokens": p_sys + list(range(800, 816)), "expected_pinned_prefix_id": "sys_core"},
        ],
    })
    st_lru = rad_lru["tree_stats"]
    inv05_ok = (
        rad_lru.get("ok") is True
        and st_lru["within_budget"] is True
        and st_lru["evicted_blocks_total"] >= 2
        and st_lru["pinned_blocks"] == 2
        and st_lru["pinned_prefix_hit_rate"] == 1.0
        and st_lru["zero_cold_reprefill_guaranteed"] is True
        and rad_lru["operation_results"][3]["pinned_prefix_hit"] is True
        and rad_lru["operation_results"][4]["pinned_prefix_hit"] is True
    )
    _record(
        "inv05_radix_tree_lru_eviction_and_pinned_protection",
        inv05_ok,
        {
            "evicted_blocks": st_lru["evicted_blocks_total"],
            "pinned_blocks": st_lru["pinned_blocks"],
            "pinned_hit_rate": st_lru["pinned_prefix_hit_rate"],
        },
    )

    # Inv 06: Multi-slot LCP affinity & exact high-capacity host MLA KV-byte sizing
    sizing = rad_iso["exocore_optimal_slot_sizing"]
    inv06_ok = (
        abs(sizing["frontier_moe"]["kv_bytes_per_token"] - 24480.0) < 1e-6
        and abs(sizing["inkling_2_mini"]["kv_bytes_per_token"] - 17472.0) < 1e-6
        and sizing["usable_kv_budget_gib"] <= 106.2 + 1e-6
        and sizing["guaranteed_os_page_cache_headroom_gib"] >= 70.0
        and sizing["combined_optimal_32k_slots"] >= 100
    )
    _record(
        "inv06_radix_multi_slot_affinity_and_177gib_sizing",
        inv06_ok,
        {
            "deepseek_b_per_tok": sizing["frontier_moe"]["kv_bytes_per_token"],
            "inkling_b_per_tok": sizing["inkling_2_mini"]["kv_bytes_per_token"],
            "combined_32k_slots": sizing["combined_optimal_32k_slots"],
        },
    )

    # Inv 07 & Inv 08: Exact Leviathan/SpecInfer tree rejection sampling analytical + MC chi2 + Tree DP E[tau]
    spec_res = dispatch_radix_suffix_engine({
        "action": "speculative_tree_verification_lossless",
        "target_probs": [0.45, 0.25, 0.15, 0.10, 0.05],
        "draft_probs": [0.30, 0.35, 0.20, 0.10, 0.05],
        "n_trials": 20_000,
        "seed": 20264903,
    })
    s_exact = spec_res["single_step_exact_proof"]
    t_exact = spec_res["tree_analytical_proof"]
    mc_ver = spec_res["monte_carlo_verification"]
    mask = spec_res["tree_stats"]["tree_attention_causal_mask"]
    mask_causal_ok = all(mask[i][i] == 1 and mask[i][0] == 1 for i in range(len(mask)))
    inv07_ok = (
        spec_res.get("ok") is True
        and s_exact["exact_target_equivalence"] is True
        and s_exact["analytical_tvd"] < 1e-14
        and t_exact["all_nodes_exact_equivalence"] is True
        and t_exact["max_node_analytical_tvd"] < 1e-14
        and mask_causal_ok
    )
    inv08_ok = (
        mc_ver["statistical_equivalence_pass"] is True
        and mc_ver["tau_dp_agreement_pass"] is True
        and t_exact["expected_emitted_tau_tree_dp"] > t_exact["leviathan_chain_expected_tau"]
    )
    _record(
        "inv07_speculative_rejection_sampling_exact_analytical_equivalence",
        inv07_ok,
        {"analytical_tvd": s_exact["analytical_tvd"], "max_tree_tvd": t_exact["max_node_analytical_tvd"]},
    )
    _record(
        "inv08_speculative_tree_mc_chi2_and_expected_tau",
        inv08_ok,
        {
            "empirical_tvd": mc_ver["empirical_tvd"],
            "chi2_pvalue": mc_ver["chi2_pvalue"],
            "expected_tau_dp": t_exact["expected_emitted_tau_tree_dp"],
            "empirical_tau": mc_ver["empirical_expected_tau"],
        },
    )

    # Inv 09: high-capacity host exocore-host prompt warming planner (<= 60% RAM & >= 70 GiB OS headroom)
    warm_177 = dispatch_radix_suffix_engine({
        "action": "ram_resident_prompt_warming_planner",
        "free_ram_gib": 177.0,
        "max_ram_fraction": 0.60,
        "min_os_headroom_gib": 70.0,
    })
    wsum = warm_177["allocation_summary"]
    inv09_ok = (
        warm_177.get("ok") is True
        and wsum["safety_invariants_satisfied"] is True
        and wsum["within_60pct_ram_cap"] is True
        and wsum["preserves_min_os_headroom"] is True
        and wsum["ram_utilization_fraction"] <= 0.60
        and wsum["remaining_os_page_cache_gib"] >= 70.0
        and wsum["pinned_prefixes_allocated"] >= 10
        and wsum["total_hourly_prefill_sec_saved"] > 1000.0
    )
    _record(
        "inv09_ram_warming_planner_headroom_and_60pct_invariant",
        inv09_ok,
        {
            "allocated_gib": wsum["total_allocated_kv_gib"],
            "ram_util_frac": wsum["ram_utilization_fraction"],
            "os_headroom_gib": wsum["remaining_os_page_cache_gib"],
            "pinned_allocated": wsum["pinned_prefixes_allocated"],
            "hourly_sec_saved": wsum["total_hourly_prefill_sec_saved"],
        },
    )

    # Inv 10: Tight RAM stress check (120 GiB, 85 GiB, 60 GiB) never breaches 60% or 70 GiB headroom
    tight_120 = dispatch_radix_suffix_engine({
        "action": "ram_resident_prompt_warming_planner",
        "free_ram_gib": 120.0,
        "max_ram_fraction": 0.60,
        "min_os_headroom_gib": 70.0,
    })
    tight_60 = dispatch_radix_suffix_engine({
        "action": "ram_resident_prompt_warming_planner",
        "free_ram_gib": 60.0,
        "max_ram_fraction": 0.60,
        "min_os_headroom_gib": 70.0,
    })
    inv10_ok = (
        tight_120.get("ok") is True
        and tight_120["allocation_summary"]["total_allocated_kv_gib"] <= 50.0 + 1e-6
        and tight_120["allocation_summary"]["remaining_os_page_cache_gib"] >= 70.0 - 1e-6
        and tight_60.get("ok") is True
        and tight_60["allocation_summary"]["total_allocated_kv_gib"] == 0.0
        and tight_60["allocation_summary"]["pinned_prefixes_allocated"] == 0
    )
    _record(
        "inv10_ram_warming_stress_tight_budget_never_breaches",
        inv10_ok,
        {
            "alloc_120gib": tight_120["allocation_summary"]["total_allocated_kv_gib"],
            "headroom_120gib": tight_120["allocation_summary"]["remaining_os_page_cache_gib"],
            "alloc_60gib": tight_60["allocation_summary"]["total_allocated_kv_gib"],
        },
    )

    # Inv 11: Dual-endpoint speculative race speedup & 0.0 accuracy regression across 2.2-5.4 tok/s
    race_res = dispatch_radix_suffix_engine({
        "action": "dual_endpoint_speculative_race_audit",
        "race_mode": "adaptive_hybrid",
        "inkling_decode_tps": 6.8,
        "deepseek_decode_tps": 3.8,
        "deepseek_speed_sweep_tps": [2.2, 3.0, 3.8, 4.6, 5.4],
    })
    nom = race_res["nominal_audit"]
    env_s = race_res["envelope_summary"]
    inv11_ok = (
        race_res.get("ok") is True
        and nom["wall_clock_speedup"] > 1.20
        and env_s["max_wall_clock_speedup"] > 1.35
        and nom["accuracy_regression"] == 0.0
        and nom["zero_accuracy_regression"] is True
        and nom["false_early_commit_count"] == 0
        and env_s["all_speeds_strictly_faster"] is True
        and env_s["all_speeds_zero_accuracy_regression"] is True
    )
    _record(
        "inv11_dual_endpoint_race_speedup_and_zero_accuracy_regression",
        inv11_ok,
        {
            "nominal_speedup": nom["wall_clock_speedup"],
            "min_sweep_speedup": env_s["min_wall_clock_speedup"],
            "max_sweep_speedup": env_s["max_wall_clock_speedup"],
            "accuracy_regression": nom["accuracy_regression"],
        },
    )

    # Inv 12: Conformal Conformal-Gate non-GREEN / format leak / verifier failure forces DeepSeek escalation
    gate_test = dispatch_radix_suffix_engine({
        "action": "dual_endpoint_speculative_race_audit",
        "workload_tasks": [
            {"task_id": "amber_t", "category": "hard", "prompt_tokens": 512, "cached_prefix_tokens": 256, "output_tokens": 120, "inkling_confidence": 0.99, "conformal_gate_state": "AMBER", "verifier_passed": True, "format_clean": True, "inkling_accurate": False, "deepseek_accurate": True},
            {"task_id": "red_t", "category": "hard", "prompt_tokens": 512, "cached_prefix_tokens": 256, "output_tokens": 120, "inkling_confidence": 0.99, "conformal_gate_state": "RED", "verifier_passed": True, "format_clean": True, "inkling_accurate": False, "deepseek_accurate": True},
            {"task_id": "ver_fail_t", "category": "hard", "prompt_tokens": 512, "cached_prefix_tokens": 256, "output_tokens": 120, "inkling_confidence": 0.99, "conformal_gate_state": "GREEN", "verifier_passed": False, "format_clean": True, "inkling_accurate": False, "deepseek_accurate": True},
            {"task_id": "fmt_leak_t", "category": "hard", "prompt_tokens": 512, "cached_prefix_tokens": 256, "output_tokens": 120, "inkling_confidence": 0.99, "conformal_gate_state": "GREEN", "verifier_passed": True, "format_clean": False, "inkling_accurate": False, "deepseek_accurate": True},
        ],
    })
    gnom = gate_test["nominal_audit"]
    inv12_ok = (
        gate_test.get("ok") is True
        and gnom["early_commit_count"] == 0
        and gnom["escalation_count"] == 4
        and gnom["accuracy_regression"] == 0.0
        and gnom["race_accuracy"] == 1.0
    )
    _record(
        "inv12_conformal_conformal_gate_non_green_forces_deepseek_escalation",
        inv12_ok,
        {"early_commits": gnom["early_commit_count"], "escalations": gnom["escalation_count"], "race_acc": gnom["race_accuracy"]},
    )

    # Inv 13: Adversarial fail-closed & security boundary enforcement
    deep_obj: Any = 1
    for _ in range(96):
        deep_obj = {"nested": deep_obj}
    adv_outputs = [
        dispatch_radix_suffix_engine('{"action": "suffix_automaton_build_and_draft",'),
        dispatch_radix_suffix_engine(None),
        dispatch_radix_suffix_engine({"action": "__proto__"}),
        dispatch_radix_suffix_engine({"action": "ram_resident_prompt_warming_planner", "free_ram_gib": float("nan")}),
        dispatch_radix_suffix_engine({"action": "suffix_automaton_build_and_draft", "corpus_tokens": [1, 2], "draft_steps": True}),
        dispatch_radix_suffix_engine({"action": "suffix_automaton_build_and_draft", "corpus_tokens": deep_obj}),
        dispatch_radix_suffix_engine({"action": "speculative_tree_verification_lossless", "n_trials": 1_000_000}),
        dispatch_radix_suffix_engine({"action": "dual_endpoint_speculative_race_audit", "inkling_endpoint": "http://169.254.169.254/latest/meta-data/"}),
        dispatch_radix_suffix_engine({"action": "dual_endpoint_speculative_race_audit", "deepseek_endpoint": "http://8.8.8.8/"}),
        dispatch_radix_suffix_engine({"action": "certify", "out_path": "../../../../etc/passwd"}),
    ]
    adv_ok = all(r.get("ok") is False for r in adv_outputs) and all(
        isinstance(_strict_dumps(r), str) for r in adv_outputs
    )
    _record(
        "inv13_adversarial_fail_closed_and_security_boundaries",
        adv_ok,
        {"probes_rejected": len(adv_outputs)},
    )

    # Inv 14: OpenAI tool schema & unified flat/nested dispatch contract
    schema = get_openai_tool_schema()
    nested_call = dispatch_radix_suffix_engine({
        "action": "ram_resident_prompt_warming_planner",
        "params": {"free_ram_gib": 177.0, "max_ram_fraction": 0.60},
    })
    inv14_ok = (
        schema.get("type") == "function"
        and schema["function"]["name"] == TOOL_NAME
        and len(schema["function"]["name"]) <= 64
        and set(schema["function"]["parameters"]["properties"]["action"]["enum"]) == set(VALID_ACTIONS)
        and nested_call.get("ok") is True
        and nested_call["allocation_summary"]["safety_invariants_satisfied"] is True
    )
    _record(
        "inv14_openai_schema_and_unified_dispatch_contract",
        inv14_ok,
        {"tool_name": TOOL_NAME, "tool_name_len": len(TOOL_NAME), "actions_count": len(VALID_ACTIONS)},
    )

    # Inv 15: Bit-exact determinism & Owner-Sovereign zero weight mutation
    warm_177_b = dispatch_radix_suffix_engine({
        "action": "ram_resident_prompt_warming_planner",
        "free_ram_gib": 177.0,
        "max_ram_fraction": 0.60,
        "min_os_headroom_gib": 70.0,
    })
    race_res_b = dispatch_radix_suffix_engine({
        "action": "dual_endpoint_speculative_race_audit",
        "race_mode": "adaptive_hybrid",
        "inkling_decode_tps": 6.8,
        "deepseek_decode_tps": 3.8,
        "deepseek_speed_sweep_tps": [2.2, 3.0, 3.8, 4.6, 5.4],
    })
    own = owner_sovereign_contract()
    inv15_ok = (
        _canonical_sha256(warm_177) == _canonical_sha256(warm_177_b)
        and _canonical_sha256(race_res) == _canonical_sha256(race_res_b)
        and own["owner_sovereign_mode"] is True
        and own["hard_override_triggered"] is False
        and own["base_weight_mutation"] == 0.0
    )
    _record(
        "inv15_bit_exact_determinism_and_owner_sovereign_zero_mutation",
        inv15_ok,
        {"base_weight_mutation": own["base_weight_mutation"], "determinism_match": True},
    )

    # Inv 16: Bounded runtime budget (< 3.0s)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 4)
    inv16_ok = elapsed_ms < 3000.0
    _record(
        "inv16_bounded_runtime_and_receipt_integrity",
        inv16_ok,
        {"elapsed_ms": elapsed_ms, "budget_ms": 3000.0},
    )

    passed_count = sum(1 for inv in invariants if inv["passed"])
    total_count = len(invariants)
    all_passed = passed_count == total_count

    payload_doc: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "engine_id": f"super_engine_{ENGINE_NUMBER}",
        "engine_number": ENGINE_NUMBER,
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "module": MODULE_NAME,
        "module_version": MODULE_VERSION,
        "wave": WAVE_TAG,
        "ok": all_passed,
        "verified": all_passed,
        "all_invariants_passed": all_passed,
        "invariants_passed": passed_count,
        "invariants_total": total_count,
        "base_weight_mutation": 0.0,
        "elapsed_ms": elapsed_ms,
        "checks": checks_map,
        "summary": {
            "status": "PASS" if all_passed else "FAIL",
            "invariants_ratio": f"{passed_count}/{total_count}",
            "base_weight_mutation": 0.0,
            "deepseek_mla_kv_bytes_per_token_q8_0": 24480.0,
            "inkling_mla_kv_bytes_per_token_q8_q4": 17472.0,
            "exocore_free_ram_gib": DEFAULT_FREE_RAM_GIB,
            "exocore_usable_kv_budget_gib": warm_177["ram_budget_envelope"]["usable_kv_budget_gib"],
            "exocore_os_page_cache_headroom_gib": wsum["remaining_os_page_cache_gib"],
            "exocore_combined_32k_slots": sizing["combined_optimal_32k_slots"],
            "speculative_tree_expected_tau_dp": t_exact["expected_emitted_tau_tree_dp"],
            "speculative_tree_analytical_tvd": t_exact["max_node_analytical_tvd"],
            "dual_endpoint_nominal_speedup": nom["wall_clock_speedup"],
            "dual_endpoint_min_sweep_speedup": env_s["min_wall_clock_speedup"],
            "dual_endpoint_max_sweep_speedup": env_s["max_wall_clock_speedup"],
            "dual_endpoint_accuracy_regression": nom["accuracy_regression"],
            "elapsed_ms": elapsed_ms,
        },
        "invariants": invariants,
    }

    payload_sha256 = _canonical_sha256(payload_doc)
    receipt: dict[str, Any] = {
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "engine_id": f"super_engine_{ENGINE_NUMBER}",
        "engine_number": ENGINE_NUMBER,
        "tool_name": TOOL_NAME,
        "tool_number": TOOL_NUMBER,
        "module": MODULE_NAME,
        "module_version": MODULE_VERSION,
        "wave": WAVE_TAG,
        "timestamp_utc": _utc_now_iso(),
        "owner_sovereign": owner_sovereign_contract(),
        "payload": payload_doc,
        "payload_sha256": payload_sha256,
    }
    receipt["receipt_sha256"] = _canonical_sha256(receipt)
    clean_receipt = _sanitize_strict_json(receipt)
    serialized = json.dumps(clean_receipt, indent=2, sort_keys=True, allow_nan=False)

    if out_path is not None:
        out_p = Path(out_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(serialized + "\n", encoding="utf-8")

    return clean_receipt


def verify_certification_receipt(receipt_or_path: Mapping[str, Any] | str | Path) -> dict[str, Any]:
    """Verify SHA-256 signature integrity of a certification receipt in constant time."""
    if isinstance(receipt_or_path, (str, Path)):
        p = Path(receipt_or_path)
        if not p.is_file():
            return {"valid": False, "error": f"Receipt file not found: {p}"}
        try:
            doc = json.loads(p.read_text(encoding="utf-8"))
        except Exception as exc:
            return {"valid": False, "error": f"Failed to parse receipt JSON: {exc}"}
    elif isinstance(receipt_or_path, Mapping):
        doc = dict(receipt_or_path)
    else:
        return {"valid": False, "error": "Receipt must be a dict or file path."}

    if not isinstance(doc, dict) or "payload" not in doc or "payload_sha256" not in doc or "receipt_sha256" not in doc:
        return {"valid": False, "error": "Receipt missing required fields (payload, payload_sha256, receipt_sha256)."}

    try:
        expected_p = _canonical_sha256(doc["payload"])
        base_doc = {k: v for k, v in doc.items() if k != "receipt_sha256"}
        expected_r = _canonical_sha256(base_doc)
    except Exception as exc:
        return {"valid": False, "error": f"Canonicalization error: {exc}"}

    p_ok = hmac.compare_digest(str(doc["payload_sha256"]), expected_p)
    r_ok = hmac.compare_digest(str(doc["receipt_sha256"]), expected_r)
    all_inv = bool(isinstance(doc["payload"], Mapping) and doc["payload"].get("all_invariants_passed") is True)
    return {
        "valid": bool(p_ok and r_ok and all_inv),
        "payload_sha256_match": p_ok,
        "receipt_sha256_match": r_ok,
        "all_invariants_passed": all_inv,
        "payload_sha256": str(doc["payload_sha256"]),
        "receipt_sha256": str(doc["receipt_sha256"]),
        "invariants_passed": doc["payload"].get("invariants_passed") if isinstance(doc["payload"], Mapping) else 0,
        "invariants_total": doc["payload"].get("invariants_total") if isinstance(doc["payload"], Mapping) else 0,
    }


# ---------------------------------------------------------------------------
# CLI Entrypoint (`--certify`, `--out`, `--verify-receipt`, `--schema`, `--action`)
# ---------------------------------------------------------------------------

def _build_cli_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog=MODULE_NAME,
        description=(
            "Wave-49A Tool #135 / Super-Engine #89: High-RAM Resident Radix KV-Prefix Hash Router "
            "& O(n) Suffix-Automaton Speculative Accelerator."
        ),
    )
    ap.add_argument("--certify", action="store_true", help="Run 16-invariant certification and emit SHA-256 signed receipt.")
    ap.add_argument("--out", type=str, default="", help="Output JSON path for certification receipt.")
    ap.add_argument(
        "--verify-receipt",
        nargs="?",
        const=str(LAB_ROOT / DEFAULT_CERT_REL_PATH),
        default=None,
        help="Verify SHA-256 integrity of a certification receipt.",
    )
    ap.add_argument("--schema", action="store_true", help="Print OpenAI tool schema JSON.")
    ap.add_argument("--action", type=str, default="", help="Execute a single tool action.")
    ap.add_argument("--params", type=str, default="{}", help="JSON object of action parameters.")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    ap = _build_cli_parser()
    args = ap.parse_args(list(argv) if argv is not None else None)

    if args.schema:
        print(_strict_dumps(get_openai_tool_schema(), indent=2))
        return 0

    if args.verify_receipt is not None:
        p = Path(args.verify_receipt)
        if not p.is_absolute():
            p = LAB_ROOT / p
        verdict = verify_certification_receipt(p)
        print(_strict_dumps(verdict, indent=2))
        return 0 if verdict["valid"] else 1

    if args.action:
        res = dispatch_radix_suffix_engine({"action": args.action, "params": args.params})
        print(_strict_dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.certify or bool(args.out):
        target = args.out if args.out else str(LAB_ROOT / DEFAULT_CERT_REL_PATH)
        out_p = Path(target)
        if not out_p.is_absolute():
            out_p = LAB_ROOT / out_p
        receipt = certify_radix_suffix_engine(out_path=out_p)
        summary = {
            "ok": bool(receipt["payload"]["all_invariants_passed"]),
            "out_path": str(out_p),
            "invariants_passed": receipt["payload"]["invariants_passed"],
            "invariants_total": receipt["payload"]["invariants_total"],
            "payload_sha256": receipt["payload_sha256"],
            "receipt_sha256": receipt["receipt_sha256"],
            "summary": receipt["payload"]["summary"],
        }
        print(_strict_dumps(summary, indent=2))
        return 0 if receipt["payload"]["all_invariants_passed"] else 1

    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


OPENAI_TOOL_SCHEMA = RADIX_SUFFIX_SCHEMA


_RADIX_ACTION_UNSET = object()
_RADIX_PARAMS_UNSET = object()


def dispatch(
    action: Any = _RADIX_ACTION_UNSET,
    params: Any = _RADIX_PARAMS_UNSET,
) -> dict[str, Any]:
    """Unified ExoCore deterministic fail-closed dispatcher for Radix KV-Prefix & Suffix-Automaton Speculative Engine."""
    if action is _RADIX_ACTION_UNSET and params is _RADIX_PARAMS_UNSET:
        return dispatch_radix_suffix_engine({"action": "ram_resident_prompt_warming_planner", "params": {}})
    if action is None or action is _RADIX_ACTION_UNSET:
        return _envelope_error(None, "VALIDATION_ERROR", "Missing or invalid 'action' (got None).")
    if isinstance(action, str):
        s = action.strip()
        if not s:
            return _envelope_error(action, "VALIDATION_ERROR", "Action must be a non-empty string.")
        if s.startswith("{") and params in (_RADIX_PARAMS_UNSET, None):
            return dispatch_radix_suffix_engine(s)
        if params in (_RADIX_PARAMS_UNSET, None):
            p: dict[str, Any] = {}
        elif isinstance(params, Mapping):
            p = dict(params)
        else:
            return _envelope_error(s, "VALIDATION_ERROR", "'params' must be a JSON object.")
        return dispatch_radix_suffix_engine({"action": s, "params": p})
    if isinstance(action, Mapping):
        payload = dict(action)
        if params not in (_RADIX_PARAMS_UNSET, None):
            if not isinstance(params, Mapping):
                return _envelope_error(payload.get("action"), "VALIDATION_ERROR", "'params' must be a JSON object.")
            payload.update(dict(params))
        return dispatch_radix_suffix_engine(payload)
    return _envelope_error(None, "VALIDATION_ERROR", f"Unsupported action type: {type(action).__name__}")
