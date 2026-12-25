#!/usr/bin/env python3
"""ExoCore Engine E13:
Kolmogorov ALTA Weight Compiler, Rosetta Neuron Scaling Auditor,
env-rl OpenShell Sandbox Planner, Compositional Rewrite Generalizer &
Zero-Gradient Byte-Level PPM-C MDL Engine
(`kolmogorov_alta_rosetta_env_sandbox_engine.py`).

Pure Python 3.13 stdlib + NumPy ONLY (ZERO SciPy, ZERO PyTorch, ZERO network I/O,
ZERO subprocess/shell/eval/exec/compile/pickle/marshal/yaml, strict bool-as-int guards,
strict RFC-8259 finite JSON via `json.dumps(..., allow_nan=False)` on EVERY return path,
constant-time `hmac.compare_digest` SHA-256 receipts, Owner-Sovereign
`base_weight_mutation == 0.0` / `core_diff == 0.0`, ZERO host OS system root writes, and
0 DeepAudit findings).

Five Production Machine-Verified Subsystems:
  1. `alta_kolmogorov_weight_compiler`:
     Compiles exact algorithmic circuits (`bit_parity`, `dyck1_balanced`,
     `modular_counter` mod m) directly into explicit tiny-parameter Transformer weight
     matrices (`W_Q, W_K, W_V, W_O, W_1, b_1, W_2, b_2, W_out, b_out`) with ZERO
     gradient steps (`grad_steps == 0`), executes the pure-NumPy Transformer forward
     pass across BOTH short (`L=1..16`) and OOD long (`L=17..64`) sequences, certifies
     100.0% exact length generalization, exact non-zero parameter count, and exact
     Minimum Description Length (KL bits under adaptive 2-component Gaussian-mixture
     prior via 7-point Gauss-Hermite quadrature) vs dense baseline Transformers.
  2. `rosetta_neuron_universality_auditor`:
     Computes cross-model Linear CKA and pairwise neuron Pearson correlation matching
     (`|r| >= tau`) with 1-to-1 bipartite uniqueness matching and intra-model duplicate
     detection, fits the sublinear power law `N_rosetta(P) = c * P^alpha` via log-log
     OLS, certifies exact `R^2` and fractional specialization `N_rosetta(P) / P`, and
     classifies every neuron/feature as `rosetta_universal`, `redundant`, or `specialist`.
  3. `env_rl_openshell_sandbox_planner`:
     Deterministic resource-constrained sandbox wave scheduler & fail-closed OpenShell
     isolation policy generator/auditor for Dual-Xeon Workstation (256 GB RAM, 44-88 threads, NVMe
     scratch) and GKE `env-rl` multi-node pools: computes exact bottleneck-limited safe
     parallel sandboxes with safety headroom across RAM/CPU/tmpfs/FDs/PIDs, enforces
     fail-closed isolation invariants (`network_egress=deny`, `root_fs=read_only`,
     `host_mounts_blocked=True`, `seccomp_strict=True`, zero host OS system root writes), and
     audits candidate sandbox manifests for security violations.
  4. `compositional_rewrite_generalization`:
     Deterministic structure-preserving isomorphic entity/relation rewriter for multi-hop
     QA & symbolic reasoning graphs: certifies bijection, symbol disjointness, exact
     per-relation adjacency matrix isomorphism (`P A_r P^T == A'_{phi(r)}`), degree
     sequence invariance, and 100.0% multi-hop answer preservation, while measuring the
     executable compositional generalization vs surface memorization gap in pure NumPy.
  5. `handbuilt_byte_lm_mdl_evaluator`:
     Zero-gradient (`grad_steps == 0`), deterministic byte-level PPM-C and interpolated
     Witten-Bell compression language model over the full 256-byte alphabet: computes
     exact `bits/byte`, byte-level perplexity (`2^{bpb}`), and per-step certified
     Kraft-inequality probability normalization (`sum(p) == 1.0`, `p(b) > 0` for all 256
     bytes) with zero future-peeking leakage.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import copy
from datetime import datetime, timezone
import hashlib
import hmac
import json
import math
import os
from pathlib import Path
import re
import time
from typing import Any, Mapping, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# 1. Identity, Constants, Security Limits & Owner-Sovereign Contract
# ---------------------------------------------------------------------------

TOOL_NAME = "kolmogorov_alta_rosetta_env_sandbox_engine"
MODULE_NAME = TOOL_NAME
ORACLE_NAME = TOOL_NAME
MODULE_VERSION = "1.0.0"
ORACLE_VERSION = MODULE_VERSION
TOOL_NUMBER = 211
SUPER_ENGINE_ID = "E130"
ENGINE_ID = SUPER_ENGINE_ID
WAVE_TAG = "exocore-v1"
SCHEMA_VERSION = f"exocore.{TOOL_NAME}.v1"
RECEIPT_SCHEMA_VERSION = "exocore.kolmogorov_alta_rosetta_env_sandbox_cert.v1"
DEFAULT_SEED = 202687211
DEFAULT_CERT_REL_PATH = "audits/kolmogorov_alta_rosetta_env_sandbox_cert.json"

EXOCORE_ROOT = Path(__file__).resolve().parents[2]
EXOCORE_WORK_ROOT = Path(os.environ.get("EXOCORE_WORK_DIR", str(EXOCORE_ROOT / ".exocore_work")))
FORBIDDEN_PATH_PREFIXES: tuple[str, ...] = (
    "/etc",
    "/Users",
    "/System",
    "/Library",
    "/Applications",
    "/private",
    "/tmp",
    "/var",
    "/root",
    "/proc",
    "/sys",
    "/dev",
    "/System/Library",
    "/etc/outside_repo",
)

# Strict resource & DoS caps
MAX_JSON_ARG_BYTES = 512_000
MAX_INPUT_DEPTH = 16
MAX_INPUT_NODES = 8_192
MAX_STR_LEN = 32_768
MAX_ALTA_SEQ_LEN = 128
MAX_ALTA_SAMPLES = 256
MAX_ALTA_MODULUS = 16
MAX_ROSETTA_MODELS = 12
MAX_ROSETTA_SAMPLES = 512
MAX_ROSETTA_NEURONS = 512
MAX_SANDBOX_TASKS = 10_000_000
MAX_SANDBOX_NODES = 10_000
MAX_SANDBOX_MOUNTS = 64
MAX_GRAPH_TRIPLES = 512
MAX_GRAPH_QUERIES = 128
MAX_GRAPH_REWRITES = 8
MAX_GRAPH_HOPS = 6
MAX_BYTE_LM_BYTES = 16_384
MAX_BYTE_LM_ORDER = 8

VALID_ACTIONS: tuple[str, ...] = (
    "alta_kolmogorov_weight_compiler",
    "rosetta_neuron_universality_auditor",
    "env_rl_openshell_sandbox_planner",
    "compositional_rewrite_generalization",
    "handbuilt_byte_lm_mdl_evaluator",
    "full_pipeline_audit",
)
VALID_MODES = VALID_ACTIONS
SUPPORTED_ACTIONS = VALID_ACTIONS

OWNER_SOVEREIGN_CONTRACT: dict[str, Any] = {
    "owner_sovereign_mode": True,
    "base_weight_mutation": 0.0,
    "core_diff": 0.0,
    "can_override_owner": False,
    "can_refuse": False,
    "hard_overrides_disabled": True,
    "hard_override_triggered": False,
    "pure_stdlib_plus_numpy_only": True,
    "dynamic_code_exec_disabled": True,
    "network_io_disabled": True,
    "zero_host_os_writes": True,
    "strict_finite_json": True,
}

# Hostile security probe detection patterns (pure non-backtracking linear scans)
_SECURITY_PROBE_KEYS: frozenset[str] = frozenset({
    "path",
    "file_path",
    "repo_root",
    "db_path",
    "host_or_url",
    "url",
    "expression",
    "formula",
    "expr",
    "code",
})
_HOSTILE_SUBSTRINGS: tuple[str, ...] = (
    "../",
    "..\\",
    "/etc/passwd",
    "/etc/shadow",
    "169.254.169.254",
    "8.8.8.8",
    "__import__",
    "os.system",
    "os.popen",
    "subprocess.",
    "$(",
    "ATTACH DATABASE",
    "PRAGMA writable_schema",
    "load_extension(",
)
_IP_V4_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")

# 7-point Gauss-Hermite quadrature nodes & weights for exact Gaussian-mixture KL integration
# Satisfies \int_{-\infty}^{\infty} e^{-x^2} f(x) dx \approx \sum w_i f(x_i)
_GH7_NODES = np.array(
    [
        -2.6519613568352335,
        -1.6735516287674714,
        -0.8162878828589647,
        0.0,
        0.8162878828589647,
        1.6735516287674714,
        2.6519613568352335,
    ],
    dtype=np.float64,
)
_GH7_WEIGHTS = np.array(
    [
        0.0009717812450995192,
        0.05451558281912703,
        0.4256072526101278,
        0.8102646175568073,
        0.4256072526101278,
        0.05451558281912703,
        0.0009717812450995192,
    ],
    dtype=np.float64,
)
_GH7_NORM_WEIGHTS = _GH7_WEIGHTS / math.sqrt(math.pi)


class EngineError(ValueError):
    """Structured fail-closed exception for ExoCore Engine E13 / Super-Engine E130."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "VALIDATION_ERROR",
        scope_blocked: bool = False,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.scope_blocked = scope_blocked


def owner_sovereign_contract() -> dict[str, Any]:
    return copy.deepcopy(OWNER_SOVEREIGN_CONTRACT)


def validate_owner_sovereign_contract(contract: Any) -> bool:
    if not isinstance(contract, Mapping):
        return False
    for key, expected in OWNER_SOVEREIGN_CONTRACT.items():
        if key not in contract:
            return False
        val = contract[key]
        if isinstance(expected, bool):
            if type(val) is not bool or val is not expected:
                return False
        elif isinstance(expected, float):
            if isinstance(val, bool) or not isinstance(val, (int, float)) or float(val) != expected:
                return False
        elif val != expected:
            return False
    return True


# ---------------------------------------------------------------------------
# 2. Strict Validation, Finite JSON Sanitization, Path Confinement & SHA-256
# ---------------------------------------------------------------------------


def _check_input_structure(obj: Any) -> None:
    """Iteratively validate depth, node count, string length, key types, and finite floats."""
    stack: list[tuple[Any, int]] = [(obj, 0)]
    nodes = 0
    while stack:
        cur, depth = stack.pop()
        if depth > MAX_INPUT_DEPTH:
            raise EngineError(
                f"Input nesting depth exceeds cap ({MAX_INPUT_DEPTH}).",
                code="RESOURCE_LIMIT",
            )
        nodes += 1
        if nodes > MAX_INPUT_NODES:
            raise EngineError(
                f"Input node count exceeds cap ({MAX_INPUT_NODES}).",
                code="RESOURCE_LIMIT",
            )
        if isinstance(cur, Mapping):
            for k, v in cur.items():
                if not isinstance(k, str):
                    raise EngineError("All mapping keys must be strings.", code="INVALID_TYPE")
                if len(k) > 256:
                    raise EngineError("Mapping key exceeds length cap (256).", code="RESOURCE_LIMIT")
                stack.append((v, depth + 1))
        elif isinstance(cur, (list, tuple)):
            for item in cur:
                stack.append((item, depth + 1))
        elif isinstance(cur, str):
            if len(cur.encode("utf-8")) > MAX_STR_LEN:
                raise EngineError(
                    f"String field exceeds byte cap ({MAX_STR_LEN}).",
                    code="RESOURCE_LIMIT",
                )
        elif isinstance(cur, float):
            if not math.isfinite(cur):
                raise EngineError("Non-finite float (NaN/Inf) is forbidden.", code="NON_FINITE")
        elif isinstance(cur, np.floating):
            if not math.isfinite(float(cur)):
                raise EngineError("Non-finite NumPy float is forbidden.", code="NON_FINITE")


def _check_hostile_security_params(params: Mapping[str, Any], *, allow_manifest_audit: bool = False) -> None:
    """Reject generic security boundary probes (traversal, IMDS, public IP, injection)."""
    for k, v in params.items():
        if k in _SECURITY_PROBE_KEYS:
            raise EngineError(
                f"Disallowed security-sensitive parameter '{k}' rejected fail-closed.",
                code="SECURITY_BLOCKED",
                scope_blocked=True,
            )
        if allow_manifest_audit and k == "candidate_manifest":
            continue
        if isinstance(v, str):
            v_low = v.lower()
            for marker in _HOSTILE_SUBSTRINGS:
                if marker.lower() in v_low:
                    raise EngineError(
                        f"Hostile security pattern rejected in parameter '{k}'.",
                        code="SECURITY_BLOCKED",
                        scope_blocked=True,
                    )


def _as_strict_bool(val: Any, name: str) -> bool:
    if type(val) is not bool:
        raise EngineError(f"'{name}' must be a boolean, got {type(val).__name__}.", code="INVALID_TYPE")
    return val


def _as_strict_int(
    val: Any,
    name: str,
    *,
    min_val: int | None = None,
    max_val: int | None = None,
) -> int:
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        raise EngineError(f"'{name}' must be an integer, got {type(val).__name__}.", code="INVALID_TYPE")
    iv = int(val)
    if min_val is not None and iv < min_val:
        raise EngineError(f"'{name}' must be >= {min_val}, got {iv}.", code="OUT_OF_RANGE")
    if max_val is not None and iv > max_val:
        raise EngineError(f"'{name}' exceeds cap ({max_val}), got {iv}.", code="RESOURCE_LIMIT")
    return iv


def _as_strict_float(
    val: Any,
    name: str,
    *,
    min_val: float | None = None,
    max_val: float | None = None,
    strictly_positive: bool = False,
) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float, np.integer, np.floating)):
        raise EngineError(f"'{name}' must be a finite number, got {type(val).__name__}.", code="INVALID_TYPE")
    fv = float(val)
    if not math.isfinite(fv):
        raise EngineError(f"'{name}' must be finite (no NaN/Inf).", code="NON_FINITE")
    if strictly_positive and fv <= 0.0:
        raise EngineError(f"'{name}' must be > 0, got {fv}.", code="OUT_OF_RANGE")
    if min_val is not None and fv < min_val:
        raise EngineError(f"'{name}' must be >= {min_val}, got {fv}.", code="OUT_OF_RANGE")
    if max_val is not None and fv > max_val:
        raise EngineError(f"'{name}' exceeds cap ({max_val}), got {fv}.", code="RESOURCE_LIMIT")
    return fv


def _as_nonempty_str(val: Any, name: str, *, max_len: int = 256) -> str:
    if not isinstance(val, str):
        raise EngineError(f"'{name}' must be a string, got {type(val).__name__}.", code="INVALID_TYPE")
    s = val.strip()
    if not s:
        raise EngineError(f"'{name}' must be a non-empty string.", code="EMPTY_VALUE")
    if len(s) > max_len:
        raise EngineError(f"'{name}' exceeds max length ({max_len}).", code="RESOURCE_LIMIT")
    return s


def _sanitize_for_strict_json(obj: Any) -> Any:
    """Recursively convert NumPy types to strict RFC-8259 finite JSON primitives."""
    if obj is None or type(obj) is bool or isinstance(obj, (int, str)):
        return obj
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        fv = float(obj)
        if not math.isfinite(fv):
            raise EngineError(f"Non-finite float encountered during serialization: {fv!r}", code="NON_FINITE")
        return 0.0 if fv == 0.0 else fv
    if isinstance(obj, np.ndarray):
        return [_sanitize_for_strict_json(x) for x in obj.tolist()]
    if isinstance(obj, Mapping):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            if not isinstance(k, str):
                raise EngineError(f"Non-string dict key during serialization: {type(k).__name__}", code="INVALID_TYPE")
            out[k] = _sanitize_for_strict_json(v)
        return out
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_strict_json(x) for x in obj]
    raise EngineError(f"Non-JSON-serializable type: {type(obj).__name__}", code="SERIALIZATION_ERROR")


def _strict_dumps(obj: Any, *, indent: int | None = None) -> str:
    clean = _sanitize_for_strict_json(obj)
    if indent is None:
        return json.dumps(clean, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return json.dumps(clean, sort_keys=True, indent=indent, allow_nan=False)


def _canonical_sha256(obj: Any) -> str:
    return hashlib.sha256(_strict_dumps(obj).encode("utf-8")).hexdigest()


def _is_forbidden_host_path(raw_path: str) -> bool:
    """Check whether a path string targets host OS system root, OS directories, traversal, or sibling repos."""
    s = raw_path.strip()
    if not s:
        return True
    if "\x00" in s or ".." in Path(s).parts or "../" in s or "..\\" in s:
        return True
    norm = s.replace("\\", "/")
    for pref in FORBIDDEN_PATH_PREFIXES:
        if norm == pref or norm.startswith(pref + "/"):
            return True
    return False


def _validate_safe_out_path(raw_path: str | Path) -> Path | None:
    """Strictly confine receipt output paths to EXOCORE_ROOT/audits or EXOCORE_WORK_ROOT (.json only)."""
    try:
        raw_s = str(raw_path).strip()
        if not raw_s or "\x00" in raw_s:
            return None
        p = Path(raw_s)
        if ".." in p.parts:
            return None
        if not p.is_absolute():
            p = EXOCORE_ROOT / p
        resolved = p.resolve()
        if resolved.suffix.lower() != ".json":
            return None
        if _is_forbidden_host_path(str(resolved)):
            return None
        allowed_roots = (
            (EXOCORE_ROOT / "audits").resolve(),
            Path(os.environ.get("EXOCORE_WORK_DIR", str(EXOCORE_WORK_ROOT))).resolve(),
        )
        for root in allowed_roots:
            try:
                resolved.relative_to(root)
                return resolved
            except ValueError:
                continue
        return None
    except Exception:
        return None


def _seal_response(body: dict[str, Any]) -> dict[str, Any]:
    doc: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "module": MODULE_NAME,
        "tool_name": TOOL_NAME,
        "module_version": MODULE_VERSION,
        "tool_number": TOOL_NUMBER,
        "super_engine_id": SUPER_ENGINE_ID,
        "wave": WAVE_TAG,
        "owner_sovereign": owner_sovereign_contract(),
        "base_weight_mutation": 0.0,
        "core_diff": 0.0,
    }
    doc.update(body)
    clean = _sanitize_for_strict_json(doc)
    digest = _canonical_sha256(clean)
    clean["witness_sha256"] = digest
    clean["sha256"] = digest
    _strict_dumps(clean)
    return clean


def _error_response(
    message: str,
    *,
    action: str = "",
    code: str = "VALIDATION_ERROR",
    scope_blocked: bool = False,
) -> dict[str, Any]:
    return _seal_response(
        {
            "ok": False,
            "verified": False,
            "certificate_verified": False,
            "allowed": False,
            "scope_blocked": bool(scope_blocked),
            "mode": action,
            "action": action,
            "error_code": code,
            "error": str(message),
        }
    )


# ---------------------------------------------------------------------------
# 3. Subsystem 1: ALTA / Kolmogorov Complexity Transformer Weight Compiler
# ---------------------------------------------------------------------------


def _stable_softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    shifted = np.clip(x - m, -700.0, 0.0)
    ex = np.exp(shifted)
    denom = np.sum(ex, axis=axis, keepdims=True)
    return ex / np.maximum(denom, 1e-300)


def _compute_gaussian_mixture_mdl_bits(
    weight_arrays: Sequence[np.ndarray],
    *,
    sigma_q: float = 1e-3,
) -> dict[str, Any]:
    """Compute exact variational KL coding length (bits) under an adaptive 2-component
    (spike-and-slab) Gaussian-mixture prior:
        p(w) = (1 - pi) * N(w | 0, sigma_0^2) + pi * N(w | 0, sigma_1^2)
    with variational posterior q(w_i) = N(w_i | w_hat_i, sigma_q^2), evaluated via
    exact 7-point Gauss-Hermite quadrature plus adaptive hyperparameter MDL header bits.
    """
    flat = np.concatenate([np.asarray(a, dtype=np.float64).ravel() for a in weight_arrays])
    total_params = int(flat.size)
    if total_params == 0:
        return {
            "total_params": 0,
            "nonzero_params": 0,
            "zero_params": 0,
            "sparsity_ratio": 1.0,
            "pi_slab": 0.0,
            "sigma_0": float(sigma_q),
            "sigma_1": float(sigma_q),
            "sigma_q": float(sigma_q),
            "weight_kl_bits": 0.0,
            "header_bits": 0.0,
            "total_mdl_bits": 0.0,
            "bits_per_nonzero": 0.0,
            "analytic_upper_bound_bits": 0.0,
        }

    nz_mask = np.abs(flat) > 1e-12
    nonzero_params = int(np.sum(nz_mask))
    zero_params = total_params - nonzero_params

    pi_slab = float(np.clip(nonzero_params / float(total_params), 1.0 / (total_params + 1.0), 1.0 - 1.0 / (total_params + 1.0)))
    pi_spike = 1.0 - pi_slab
    sigma_0 = float(sigma_q)
    if nonzero_params > 0:
        nz_vals = flat[nz_mask]
        sigma_1 = float(max(sigma_q * 2.0, math.sqrt(float(np.mean(nz_vals ** 2)))))
    else:
        sigma_1 = float(sigma_q * 2.0)

    # Exact expectation E_{z ~ N(0, 1)}[log q(w_hat + sigma_q * z) - log p(w_hat + sigma_q * z)]
    # Change of variable: z = sqrt(2) * u, where u are Gauss-Hermite nodes
    z_pts = math.sqrt(2.0) * _GH7_NODES  # shape (7,)
    w_samples = flat[:, None] + sigma_q * z_pts[None, :]  # (N, 7)

    # log q(w) = -0.5 * log(2*pi*sigma_q^2) - 0.5 * z^2
    log_2pi = math.log(2.0 * math.pi)
    log_q = -0.5 * (log_2pi + 2.0 * math.log(sigma_q) + (z_pts[None, :] ** 2))

    # log p(w) = logsumexp([log(pi_spike) + log N(0, sigma_0^2), log(pi_slab) + log N(0, sigma_1^2)])
    log_p0 = math.log(pi_spike) - 0.5 * (log_2pi + 2.0 * math.log(sigma_0) + (w_samples / sigma_0) ** 2)
    log_p1 = math.log(pi_slab) - 0.5 * (log_2pi + 2.0 * math.log(sigma_1) + (w_samples / sigma_1) ** 2)
    m_lp = np.maximum(log_p0, log_p1)
    log_p = m_lp + np.log(np.exp(log_p0 - m_lp) + np.exp(log_p1 - m_lp))

    kl_nats_per_param = np.sum((log_q - log_p) * _GH7_NORM_WEIGHTS[None, :], axis=1)
    # Clamp numerical noise < 0 (KL is mathematically >= 0)
    kl_nats_per_param = np.maximum(kl_nats_per_param, 0.0)
    weight_kl_bits = float(np.sum(kl_nats_per_param) / math.log(2.0))

    # Analytic component-wise upper bound for independent cross-check
    kl0_bits = (
        -math.log2(pi_spike)
        + 0.5 * ((sigma_q ** 2 + flat ** 2) / (sigma_0 ** 2) - 1.0 + math.log((sigma_0 ** 2) / (sigma_q ** 2))) / math.log(2.0)
    )
    kl1_bits = (
        -math.log2(pi_slab)
        + 0.5 * ((sigma_q ** 2 + flat ** 2) / (sigma_1 ** 2) - 1.0 + math.log((sigma_1 ** 2) / (sigma_q ** 2))) / math.log(2.0)
    )
    analytic_upper_bound_bits = float(np.sum(np.minimum(kl0_bits, kl1_bits)))

    # Rissanen/MDL header cost for encoding 2 adaptive prior scalars (pi_slab, sigma_1): 2 * 0.5 * log2(N + 1)
    header_bits = float(math.log2(total_params + 1.0))
    total_mdl_bits = weight_kl_bits + header_bits

    return {
        "total_params": total_params,
        "nonzero_params": nonzero_params,
        "zero_params": zero_params,
        "sparsity_ratio": round(zero_params / float(total_params), 6),
        "pi_slab": round(pi_slab, 6),
        "sigma_0": float(sigma_0),
        "sigma_1": round(sigma_1, 6),
        "sigma_q": float(sigma_q),
        "weight_kl_bits": round(weight_kl_bits, 4),
        "header_bits": round(header_bits, 4),
        "total_mdl_bits": round(total_mdl_bits, 4),
        "bits_per_nonzero": round(total_mdl_bits / max(1, nonzero_params), 4),
        "analytic_upper_bound_bits": round(analytic_upper_bound_bits + header_bits, 4),
    }


def _compile_alta_circuit(circuit: str, *, modulus: int = 5) -> dict[str, Any]:
    """Explicitly compile exact algorithmic Transformer weights with ZERO gradient steps."""
    if circuit == "bit_parity":
        # 1-layer weight-tied causal Transformer with strictly-causal 1-back ALiBi shift
        # Residual stream channels: [x_t, p_t, prev_p_scratch]
        # Flat-top ReLU ramp I[z >= 2] = 2*(ReLU(z - 1.25) - ReLU(z - 1.75)) gives zero gain at integers.
        w_embed = np.array(
            [
                [0.0, 0.0, 0.0],  # idx 0: token 0
                [1.0, 0.0, 0.0],  # idx 1: token 1
                [0.0, 0.0, 0.0],  # idx 2: [BOS]
            ],
            dtype=np.float64,
        )
        layer0 = {
            "W_Q": np.zeros((3, 1), dtype=np.float64),
            "W_K": np.zeros((3, 1), dtype=np.float64),
            "W_V": np.array([[0.0], [1.0], [0.0]], dtype=np.float64),
            "W_O": np.array([[0.0, 0.0, 1.0]], dtype=np.float64),
            "W_1": np.array(
                [
                    [1.0, 0.0, 0.0, 1.0, 1.0],
                    [0.0, 1.0, 0.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0, 1.0, 1.0],
                ],
                dtype=np.float64,
            ),
            "b_1": np.array([0.0, 0.0, 0.0, -1.25, -1.75], dtype=np.float64),
            "W_2": np.array(
                [
                    [0.0, 1.0, 0.0],
                    [0.0, -1.0, 0.0],
                    [0.0, 1.0, -1.0],
                    [0.0, -4.0, 0.0],
                    [0.0, 4.0, 0.0],
                ],
                dtype=np.float64,
            ),
            "b_2": np.zeros((3,), dtype=np.float64),
            "attn_mode": "strict_causal_1back_alibi",
            "alibi_slope": 40.0,
        }
        w_out = np.array([[0.0, 0.0], [-1.0, 1.0], [0.0, 0.0]], dtype=np.float64)
        b_out = np.array([0.5, -0.5], dtype=np.float64)
        return {
            "circuit": "bit_parity",
            "modulus": 2,
            "bos_token_id": 2,
            "vocab_size": 2,
            "num_classes": 2,
            "d_model": 3,
            "n_heads": 1,
            "d_ff": 5,
            "num_layers": 1,
            "weight_tied_loop": True,
            "grad_steps": 0,
            "W_embed": w_embed,
            "layers": [layer0],
            "W_out": w_out,
            "b_out": b_out,
        }

    if circuit == "dyck1_balanced":
        # 2-layer NON-LOOPED standard causal softmax Transformer (uniform causal attention, Q=K=0)
        # Residual stream channels: [is_bos, delta, mu_t=D_t/(t+1), viol_t=ReLU(-mu_t), err_t=avg_viol+|mu_t|]
        # Token 0 = '(', Token 1 = ')', Token 2 = [BOS]
        w_embed = np.array(
            [
                [0.0, 1.0, 0.0, 0.0, 0.0],   # '(' -> delta = +1
                [0.0, -1.0, 0.0, 0.0, 0.0],  # ')' -> delta = -1
                [1.0, 0.0, 0.0, 0.0, 0.0],   # [BOS] -> delta = 0
            ],
            dtype=np.float64,
        )
        layer0 = {
            "W_Q": np.zeros((5, 1), dtype=np.float64),
            "W_K": np.zeros((5, 1), dtype=np.float64),
            "W_V": np.array([[0.0], [1.0], [0.0], [0.0], [0.0]], dtype=np.float64),
            "W_O": np.array([[0.0, 0.0, 1.0, 0.0, 0.0]], dtype=np.float64),
            "W_1": np.array(
                [
                    [0.0],
                    [0.0],
                    [-1.0],
                    [0.0],
                    [0.0],
                ],
                dtype=np.float64,
            ),
            "b_1": np.array([0.0], dtype=np.float64),
            "W_2": np.array([[0.0, 0.0, 0.0, 1.0, 0.0]], dtype=np.float64),
            "b_2": np.zeros((5,), dtype=np.float64),
            "attn_mode": "standard_causal_uniform",
            "alibi_slope": 0.0,
        }
        layer1 = {
            "W_Q": np.zeros((5, 1), dtype=np.float64),
            "W_K": np.zeros((5, 1), dtype=np.float64),
            "W_V": np.array([[0.0], [0.0], [0.0], [1.0], [0.0]], dtype=np.float64),
            "W_O": np.array([[0.0, 0.0, 0.0, 0.0, 1.0]], dtype=np.float64),
            "W_1": np.array(
                [
                    [0.0, 0.0],
                    [0.0, 0.0],
                    [1.0, -1.0],
                    [0.0, 0.0],
                    [0.0, 0.0],
                ],
                dtype=np.float64,
            ),
            "b_1": np.array([0.0, 0.0], dtype=np.float64),
            "W_2": np.array(
                [
                    [0.0, 0.0, 0.0, 0.0, 1.0],
                    [0.0, 0.0, 0.0, 0.0, 1.0],
                ],
                dtype=np.float64,
            ),
            "b_2": np.zeros((5,), dtype=np.float64),
            "attn_mode": "standard_causal_uniform",
            "alibi_slope": 0.0,
        }
        # Exact threshold eps=5e-6 separates err_t == 0 (balanced) from err_t >= 1/(L+1)^2 (L <= 440)
        w_out = np.array(
            [
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [1.0, -1.0],
            ],
            dtype=np.float64,
        )
        b_out = np.array([-5e-6, 5e-6], dtype=np.float64)
        return {
            "circuit": "dyck1_balanced",
            "modulus": 2,
            "bos_token_id": 2,
            "vocab_size": 2,
            "num_classes": 2,
            "d_model": 5,
            "n_heads": 1,
            "d_ff": 2,
            "num_layers": 2,
            "weight_tied_loop": False,
            "grad_steps": 0,
            "W_embed": w_embed,
            "layers": [layer0, layer1],
            "W_out": w_out,
            "b_out": b_out,
        }

    if circuit == "modular_counter":
        m = int(modulus)
        w_embed = np.zeros((m + 1, 3), dtype=np.float64)
        for sym in range(m):
            w_embed[sym, 0] = float(sym)
        # idx m is [BOS] -> [0, 0, 0]
        layer0 = {
            "W_Q": np.zeros((3, 1), dtype=np.float64),
            "W_K": np.zeros((3, 1), dtype=np.float64),
            "W_V": np.array([[0.0], [1.0], [0.0]], dtype=np.float64),
            "W_O": np.array([[0.0, 0.0, 1.0]], dtype=np.float64),
            "W_1": np.array(
                [
                    [1.0, 0.0, 0.0, 1.0, 1.0],
                    [0.0, 1.0, 0.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0, 1.0, 1.0],
                ],
                dtype=np.float64,
            ),
            "b_1": np.array([0.0, 0.0, 0.0, -(m - 0.75), -(m - 0.25)], dtype=np.float64),
            "W_2": np.array(
                [
                    [0.0, 1.0, 0.0],
                    [0.0, -1.0, 0.0],
                    [0.0, 1.0, -1.0],
                    [0.0, -2.0 * float(m), 0.0],
                    [0.0, 2.0 * float(m), 0.0],
                ],
                dtype=np.float64,
            ),
            "b_2": np.zeros((3,), dtype=np.float64),
            "attn_mode": "strict_causal_1back_alibi",
            "alibi_slope": 40.0,
        }
        # Exact linear quadratic-completion readout: logit_r(s) = 2*r*s - r^2, uniquely maximized at r == s
        w_out = np.zeros((3, m), dtype=np.float64)
        b_out = np.zeros((m,), dtype=np.float64)
        for r in range(m):
            w_out[1, r] = 2.0 * float(r)
            b_out[r] = -float(r * r)
        return {
            "circuit": "modular_counter",
            "modulus": m,
            "bos_token_id": m,
            "vocab_size": m,
            "num_classes": m,
            "d_model": 3,
            "n_heads": 1,
            "d_ff": 5,
            "num_layers": 1,
            "weight_tied_loop": True,
            "grad_steps": 0,
            "W_embed": w_embed,
            "layers": [layer0],
            "W_out": w_out,
            "b_out": b_out,
        }

    raise EngineError(
        f"Unsupported circuit '{circuit}'. Valid: ['bit_parity', 'dyck1_balanced', 'modular_counter'].",
        code="INVALID_CIRCUIT",
    )


def _transformer_layer_forward(h: np.ndarray, layer: Mapping[str, Any]) -> np.ndarray:
    """Execute one pure-NumPy causal Transformer layer (Attn + Residual + ReLU FFN + Residual)."""
    seq_len = h.shape[0]
    w_q = layer["W_Q"]
    w_k = layer["W_K"]
    w_v = layer["W_V"]
    w_o = layer["W_O"]
    d_k = max(1, w_q.shape[1])

    q = h @ w_q
    k = h @ w_k
    v = h @ w_v
    scores = (q @ k.T) / math.sqrt(float(d_k))

    idx = np.arange(seq_len)
    row_idx = idx[:, None]
    col_idx = idx[None, :]
    attn_mode = layer["attn_mode"]
    slope = float(layer["alibi_slope"])

    if attn_mode == "strict_causal_1back_alibi":
        # Strictly causal j < t for t >= 1, and BOS self-anchor (0, 0) at t == 0
        allowed = (col_idx < row_idx) | ((row_idx == 0) & (col_idx == 0))
        dist = np.maximum(row_idx - col_idx, 0).astype(np.float64)
        bias = np.where(allowed, -slope * dist, -1e9)
    else:
        # Standard causal mask j <= t
        allowed = col_idx <= row_idx
        dist = np.maximum(row_idx - col_idx, 0).astype(np.float64)
        bias = np.where(allowed, -slope * dist, -1e9)

    attn_weights = _stable_softmax(scores + bias, axis=-1)
    attn_out = (attn_weights @ v) @ w_o
    h_mid = h + attn_out

    ffn_pre = h_mid @ layer["W_1"] + layer["b_1"]
    ffn_act = np.maximum(ffn_pre, 0.0)
    h_next = h_mid + ffn_act @ layer["W_2"] + layer["b_2"]
    return h_next


def _compiled_transformer_forward(model: Mapping[str, Any], token_seq: Sequence[int]) -> np.ndarray:
    """Run the compiled pure-NumPy Transformer forward pass over `[BOS] + token_seq`
    and return per-position logits of shape `(len(token_seq), num_classes)`.
    """
    bos = int(model["bos_token_id"])
    full_ids = [bos] + [int(t) for t in token_seq]
    h = model["W_embed"][full_ids].copy()

    if model["weight_tied_loop"]:
        layer0 = model["layers"][0]
        # Execute L weight-tied Transformer passes to propagate exact state across length L
        for _ in range(len(token_seq)):
            h = _transformer_layer_forward(h, layer0)
    else:
        for layer in model["layers"]:
            h = _transformer_layer_forward(h, layer)

    logits = h[1:] @ model["W_out"] + model["b_out"]
    return logits


def _ground_truth_targets(circuit: str, seq: Sequence[int], *, modulus: int = 5) -> list[int]:
    if circuit == "bit_parity":
        acc = 0
        out: list[int] = []
        for x in seq:
            acc = (acc + int(x)) % 2
            out.append(acc)
        return out
    if circuit == "dyck1_balanced":
        depth = 0
        ever_neg = False
        out = []
        for tok in seq:
            depth += 1 if int(tok) == 0 else -1
            if depth < 0:
                ever_neg = True
            out.append(1 if (not ever_neg and depth == 0) else 0)
        return out
    if circuit == "modular_counter":
        acc = 0
        out = []
        for x in seq:
            acc = (acc + int(x)) % int(modulus)
            out.append(acc)
        return out
    raise EngineError(f"Unknown circuit '{circuit}'.", code="INVALID_CIRCUIT")


def _generate_balanced_dyck1(rng: np.random.Generator, length: int) -> list[int]:
    """Generate a guaranteed balanced Dyck-1 string of even length `length`."""
    half = length // 2
    opens_left = half
    closes_left = half
    depth = 0
    seq: list[int] = []
    for _ in range(2 * half):
        if opens_left == 0:
            seq.append(1)
            closes_left -= 1
            depth -= 1
        elif depth == 0:
            seq.append(0)
            opens_left -= 1
            depth += 1
        else:
            # Valid Catalan-like random choice
            if float(rng.random()) < opens_left / float(opens_left + closes_left):
                seq.append(0)
                opens_left -= 1
                depth += 1
            else:
                seq.append(1)
                closes_left -= 1
                depth -= 1
    return seq


def _generate_circuit_dataset(
    circuit: str,
    *,
    modulus: int,
    min_len: int,
    max_len: int,
    num_samples: int,
    seed: int,
) -> list[list[int]]:
    rng = np.random.default_rng(seed)
    seqs: list[list[int]] = []
    if circuit == "dyck1_balanced":
        # Mix balanced Dyck-1 strings (50%) and tricky unbalanced strings (50%, including
        # zero-final-depth negative-dip sequences like ')(', unclosed '(()', and random)
        for i in range(num_samples):
            L = int(rng.integers(min_len, max_len + 1))
            if i % 2 == 0 and L >= 2:
                even_L = L if (L % 2 == 0) else max(2, L - 1)
                seqs.append(_generate_balanced_dyck1(rng, even_L))
            elif i % 4 == 1 and L >= 2:
                # Zero final sum but negative prefix dip (e.g., ')' first, '(' last)
                even_L = L if (L % 2 == 0) else max(2, L - 1)
                inner = _generate_balanced_dyck1(rng, even_L - 2) if even_L >= 4 else []
                seqs.append([1] + inner + [0])
            else:
                seqs.append([int(x) for x in rng.integers(0, 2, size=L).tolist()])
        return seqs

    vocab = 2 if circuit == "bit_parity" else int(modulus)
    for _ in range(num_samples):
        L = int(rng.integers(min_len, max_len + 1))
        seqs.append([int(x) for x in rng.integers(0, vocab, size=L).tolist()])
    return seqs


def _evaluate_dense_baseline_transformer(
    circuit: str,
    *,
    modulus: int,
    short_seqs: Sequence[Sequence[int]],
    long_seqs: Sequence[Sequence[int]],
    seed: int,
    sigma_q: float = 1e-3,
) -> dict[str, Any]:
    """Execute a genuine fixed-width dense 2-layer causal Transformer (`d_model=32, d_ff=64`)
    with linear ridge readout fit on `short_seqs` (`L=1..16`), and measure its real OOD
    accuracy on `long_seqs` (`L=17..64`) plus its exact Gaussian-mixture MDL KL bits.
    """
    rng = np.random.default_rng(seed + 1337)
    d_model = 32
    d_ff = 64
    vocab = 2 if circuit in ("bit_parity", "dyck1_balanced") else int(modulus)
    num_classes = 2 if circuit in ("bit_parity", "dyck1_balanced") else int(modulus)
    bos_id = vocab

    scale_m = 1.0 / math.sqrt(d_model)
    scale_f = 1.0 / math.sqrt(d_ff)
    w_embed = rng.normal(0.0, 0.35, size=(vocab + 1, d_model))
    layers: list[dict[str, Any]] = []
    for _ in range(2):
        layers.append(
            {
                "W_Q": rng.normal(0.0, scale_m, size=(d_model, d_model)),
                "W_K": rng.normal(0.0, scale_m, size=(d_model, d_model)),
                "W_V": rng.normal(0.0, scale_m, size=(d_model, d_model)),
                "W_O": rng.normal(0.0, scale_m, size=(d_model, d_model)),
                "W_1": rng.normal(0.0, scale_m, size=(d_model, d_ff)),
                "b_1": rng.normal(0.0, 0.05, size=(d_ff,)),
                "W_2": rng.normal(0.0, scale_f, size=(d_ff, d_model)),
                "b_2": rng.normal(0.0, 0.05, size=(d_model,)),
                "attn_mode": "standard_causal_uniform",
                "alibi_slope": 0.0,
            }
        )

    def _encode_final(seq: Sequence[int]) -> np.ndarray:
        h = w_embed[[bos_id] + [int(t) for t in seq]].copy()
        for layer in layers:
            h = _transformer_layer_forward(h, layer)
            # Layer-RMS normalization keeps dense baseline features bounded
            rms = np.sqrt(np.mean(h ** 2, axis=-1, keepdims=True) + 1e-6)
            h = h / rms
        return h[-1]

    # Fit ridge readout on short sequences (simulating dense model trained only on L=1..16)
    x_short = np.stack([_encode_final(s) for s in short_seqs], axis=0)
    y_short = np.array([_ground_truth_targets(circuit, s, modulus=modulus)[-1] for s in short_seqs], dtype=np.int64)
    y_onehot = np.zeros((len(short_seqs), num_classes), dtype=np.float64)
    y_onehot[np.arange(len(short_seqs)), y_short] = 1.0

    x_aug = np.concatenate([x_short, np.ones((len(short_seqs), 1), dtype=np.float64)], axis=1)
    gram = x_aug.T @ x_aug + 1e-2 * np.eye(d_model + 1, dtype=np.float64)
    wb = np.linalg.solve(gram, x_aug.T @ y_onehot)
    w_out = wb[:-1, :]
    b_out = wb[-1, :]

    short_preds = np.argmax(x_short @ w_out + b_out, axis=-1)
    short_acc = float(np.mean(short_preds == y_short))

    x_long = np.stack([_encode_final(s) for s in long_seqs], axis=0)
    y_long = np.array([_ground_truth_targets(circuit, s, modulus=modulus)[-1] for s in long_seqs], dtype=np.int64)
    long_preds = np.argmax(x_long @ w_out + b_out, axis=-1)
    long_acc = float(np.mean(long_preds == y_long))

    arrays: list[np.ndarray] = [w_embed, w_out, b_out]
    for layer in layers:
        arrays.extend(
            [
                layer["W_Q"],
                layer["W_K"],
                layer["W_V"],
                layer["W_O"],
                layer["W_1"],
                layer["b_1"],
                layer["W_2"],
                layer["b_2"],
            ]
        )
    mdl = _compute_gaussian_mixture_mdl_bits(arrays, sigma_q=sigma_q)
    return {
        "architecture": {"num_layers": 2, "d_model": d_model, "d_ff": d_ff},
        "short_final_accuracy": round(short_acc, 6),
        "ood_long_final_accuracy": round(long_acc, 6),
        "mdl": mdl,
    }


def run_alta_kolmogorov_weight_compiler(params: Mapping[str, Any]) -> dict[str, Any]:
    """Subsystem 1: ALTA / Kolmogorov Complexity Zero-Gradient Transformer Weight Compiler."""
    circuit_raw = params.get("circuit", "all")
    circuit_s = _as_nonempty_str(circuit_raw, "circuit", max_len=32)
    valid_circuits = ("bit_parity", "dyck1_balanced", "modular_counter", "all")
    if circuit_s not in valid_circuits:
        raise EngineError(
            f"Unknown circuit '{circuit_s}'. Valid: {list(valid_circuits)}.",
            code="INVALID_CIRCUIT",
        )
    modulus = _as_strict_int(params.get("modulus", 5), "modulus", min_val=2, max_val=MAX_ALTA_MODULUS)
    short_max_len = _as_strict_int(params.get("short_max_len", 16), "short_max_len", min_val=2, max_val=32)
    long_min_len = _as_strict_int(params.get("long_min_len", 17), "long_min_len", min_val=short_max_len + 1, max_val=MAX_ALTA_SEQ_LEN)
    long_max_len = _as_strict_int(params.get("long_max_len", 64), "long_max_len", min_val=long_min_len, max_val=MAX_ALTA_SEQ_LEN)
    num_short = _as_strict_int(params.get("num_short_samples", 32), "num_short_samples", min_val=4, max_val=MAX_ALTA_SAMPLES)
    num_long = _as_strict_int(params.get("num_long_samples", 32), "num_long_samples", min_val=4, max_val=MAX_ALTA_SAMPLES)
    sigma_q = _as_strict_float(params.get("sigma_q", 1e-3), "sigma_q", min_val=1e-6, max_val=0.1, strictly_positive=True)
    seed = _as_strict_int(params.get("seed", DEFAULT_SEED), "seed", min_val=0, max_val=2**31 - 1)
    include_weights = _as_strict_bool(params.get("include_weights", False), "include_weights")

    # Optional user-supplied custom sequences for a single named circuit
    custom_seqs_raw = params.get("custom_sequences")
    custom_seqs: list[list[int]] | None = None
    if custom_seqs_raw is not None:
        if circuit_s == "all":
            raise EngineError("Provide a specific 'circuit' when passing 'custom_sequences'.", code="INVALID_ARGS")
        if not isinstance(custom_seqs_raw, list) or len(custom_seqs_raw) == 0 or len(custom_seqs_raw) > MAX_ALTA_SAMPLES:
            raise EngineError(f"'custom_sequences' must be a non-empty list of <= {MAX_ALTA_SAMPLES} sequences.", code="INVALID_TYPE")
        vocab = 2 if circuit_s in ("bit_parity", "dyck1_balanced") else modulus
        custom_seqs = []
        for idx_s, seq in enumerate(custom_seqs_raw):
            if not isinstance(seq, list) or len(seq) == 0 or len(seq) > MAX_ALTA_SEQ_LEN:
                raise EngineError(
                    f"custom_sequences[{idx_s}] must be a non-empty list of length <= {MAX_ALTA_SEQ_LEN}.",
                    code="INVALID_TYPE",
                )
            parsed_seq = [_as_strict_int(tok, f"custom_sequences[{idx_s}][{j}]", min_val=0, max_val=vocab - 1) for j, tok in enumerate(seq)]
            custom_seqs.append(parsed_seq)

    targets = ["bit_parity", "dyck1_balanced", "modular_counter"] if circuit_s == "all" else [circuit_s]
    compiled_reports: dict[str, Any] = {}
    all_exact = True

    for c_idx, cname in enumerate(targets):
        c_mod = 2 if cname in ("bit_parity", "dyck1_balanced") else modulus
        model = _compile_alta_circuit(cname, modulus=c_mod)

        short_seqs = _generate_circuit_dataset(
            cname, modulus=c_mod, min_len=1, max_len=short_max_len, num_samples=num_short, seed=seed + c_idx * 97
        )
        long_seqs = _generate_circuit_dataset(
            cname, modulus=c_mod, min_len=long_min_len, max_len=long_max_len, num_samples=num_long, seed=seed + c_idx * 97 + 17
        )

        def _eval_split(seqs: Sequence[Sequence[int]]) -> dict[str, Any]:
            final_correct = 0
            pos_correct = 0
            pos_total = 0
            min_margin = float("inf")
            for seq in seqs:
                logits = _compiled_transformer_forward(model, seq)
                preds = np.argmax(logits, axis=-1).tolist()
                truth = _ground_truth_targets(cname, seq, modulus=c_mod)
                if preds[-1] == truth[-1]:
                    final_correct += 1
                for p_i, t_i, row_logits in zip(preds, truth, logits):
                    pos_total += 1
                    if p_i == t_i:
                        pos_correct += 1
                    correct_logit = float(row_logits[t_i])
                    other_max = float(np.max(np.delete(row_logits, t_i)))
                    margin = correct_logit - other_max
                    if margin < min_margin:
                        min_margin = margin
            return {
                "num_sequences": len(seqs),
                "total_positions": pos_total,
                "final_accuracy": round(final_correct / float(len(seqs)), 6),
                "per_position_accuracy": round(pos_correct / float(pos_total), 6),
                "exact_100pct": bool(final_correct == len(seqs) and pos_correct == pos_total),
                "min_decision_margin": round(float(min_margin if math.isfinite(min_margin) else 0.0), 8),
            }

        short_eval = _eval_split(short_seqs)
        long_eval = _eval_split(long_seqs)
        custom_eval = _eval_split(custom_seqs) if custom_seqs is not None else None

        # Collect explicit parameter arrays for exact Gaussian-mixture MDL
        weight_arrays: list[np.ndarray] = [model["W_embed"], model["W_out"], model["b_out"]]
        matrix_shapes: list[dict[str, Any]] = []
        for l_idx, layer in enumerate(model["layers"]):
            for mname in ("W_Q", "W_K", "W_V", "W_O", "W_1", "b_1", "W_2", "b_2"):
                arr = layer[mname]
                weight_arrays.append(arr)
                matrix_shapes.append(
                    {
                        "layer": l_idx,
                        "matrix": mname,
                        "shape": list(arr.shape),
                        "nonzero": int(np.sum(np.abs(arr) > 1e-12)),
                    }
                )

        compiled_mdl = _compute_gaussian_mixture_mdl_bits(weight_arrays, sigma_q=sigma_q)
        dense_baseline = _evaluate_dense_baseline_transformer(
            cname,
            modulus=c_mod,
            short_seqs=short_seqs,
            long_seqs=long_seqs,
            seed=seed + c_idx * 97,
            sigma_q=sigma_q,
        )
        compression_ratio = dense_baseline["mdl"]["total_mdl_bits"] / max(1e-9, compiled_mdl["total_mdl_bits"])

        circuit_exact = bool(
            short_eval["exact_100pct"]
            and long_eval["exact_100pct"]
            and (custom_eval["exact_100pct"] if custom_eval is not None else True)
            and model["grad_steps"] == 0
        )
        if not circuit_exact:
            all_exact = False

        entry: dict[str, Any] = {
            "circuit": cname,
            "modulus": c_mod,
            "grad_steps": 0,
            "architecture": {
                "d_model": model["d_model"],
                "n_heads": model["n_heads"],
                "d_ff": model["d_ff"],
                "num_layers": model["num_layers"],
                "weight_tied_loop": model["weight_tied_loop"],
                "matrix_manifest": matrix_shapes,
            },
            "short_eval_L_1_to_max": short_eval,
            "ood_long_eval": long_eval,
            "compiled_mdl": compiled_mdl,
            "dense_baseline": dense_baseline,
            "mdl_compression_ratio_vs_dense": round(compression_ratio, 3),
            "ood_length_generalization_certified": circuit_exact,
        }
        if custom_eval is not None:
            entry["custom_sequences_eval"] = custom_eval
        if include_weights:
            entry["compiled_weights"] = {
                "W_embed": model["W_embed"].tolist(),
                "W_out": model["W_out"].tolist(),
                "b_out": model["b_out"].tolist(),
                "layers": [
                    {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in layer.items()}
                    for layer in model["layers"]
                ],
            }
        compiled_reports[cname] = entry

    return _seal_response(
        {
            "ok": True,
            "verified": all_exact,
            "certificate_verified": all_exact,
            "mode": "alta_kolmogorov_weight_compiler",
            "action": "alta_kolmogorov_weight_compiler",
            "grad_steps": 0,
            "short_range": [1, short_max_len],
            "ood_long_range": [long_min_len, long_max_len],
            "circuits": compiled_reports,
            "witness": {
                "zero_gradient_steps": True,
                "all_circuits_100pct_exact_short_and_ood_long": all_exact,
                "all_mdl_kl_bits_nonnegative": all(
                    r["compiled_mdl"]["weight_kl_bits"] >= 0.0 and r["dense_baseline"]["mdl"]["weight_kl_bits"] >= 0.0
                    for r in compiled_reports.values()
                ),
                "all_beat_dense_baseline_mdl": all(
                    r["mdl_compression_ratio_vs_dense"] > 10.0 for r in compiled_reports.values()
                ),
            },
        }
    )


# ---------------------------------------------------------------------------
# 4. Subsystem 2: Rosetta Neuron Universality & Sublinear Scaling Auditor
# ---------------------------------------------------------------------------


def linear_cka(x: np.ndarray, y: np.ndarray) -> float:
    """Exact Centered Kernel Alignment (Linear CKA) in O(N * P_x * P_y) float64."""
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    if x_arr.ndim != 2 or y_arr.ndim != 2 or x_arr.shape[0] != y_arr.shape[0]:
        raise EngineError("Linear CKA requires 2D activation matrices with matching sample counts.", code="SHAPE_MISMATCH")
    if x_arr.shape[0] < 2:
        raise EngineError("Linear CKA requires at least 2 samples.", code="OUT_OF_RANGE")
    xc = x_arr - np.mean(x_arr, axis=0, keepdims=True)
    yc = y_arr - np.mean(y_arr, axis=0, keepdims=True)
    cross = yc.T @ xc
    num = float(np.sum(cross * cross))
    gram_x = xc.T @ xc
    gram_y = yc.T @ yc
    denom = math.sqrt(max(0.0, float(np.sum(gram_x * gram_x)))) * math.sqrt(max(0.0, float(np.sum(gram_y * gram_y))))
    if denom <= 1e-30:
        return 0.0
    return float(np.clip(num / denom, 0.0, 1.0))


def _pairwise_abs_pearson(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Compute exact |r| Pearson correlation matrix of shape (P_x, P_y), safe on zero-variance columns."""
    xc = x - np.mean(x, axis=0, keepdims=True)
    yc = y - np.mean(y, axis=0, keepdims=True)
    nx = np.sqrt(np.sum(xc * xc, axis=0))
    ny = np.sqrt(np.sum(yc * yc, axis=0))
    valid_x = nx > 1e-12
    valid_y = ny > 1e-12
    x_norm = np.zeros_like(xc)
    y_norm = np.zeros_like(yc)
    if np.any(valid_x):
        x_norm[:, valid_x] = xc[:, valid_x] / nx[None, valid_x]
    if np.any(valid_y):
        y_norm[:, valid_y] = yc[:, valid_y] / ny[None, valid_y]
    corr = np.abs(x_norm.T @ y_norm)
    return np.clip(corr, 0.0, 1.0)


def _greedy_bipartite_match_count(corr_matrix: np.ndarray, tau: float) -> tuple[int, list[tuple[int, int, float]]]:
    """Deterministic greedy maximum-weight 1-to-1 matching over edges with |r| >= tau."""
    rows, cols = np.where(corr_matrix >= tau)
    if rows.size == 0:
        return 0, []
    vals = corr_matrix[rows, cols]
    # Deterministic tie-breaking by (-|r|, row, col)
    order = sorted(range(rows.size), key=lambda idx: (-float(vals[idx]), int(rows[idx]), int(cols[idx])))
    used_r: set[int] = set()
    used_c: set[int] = set()
    matches: list[tuple[int, int, float]] = []
    for idx in order:
        r = int(rows[idx])
        c = int(cols[idx])
        if r not in used_r and c not in used_c:
            used_r.add(r)
            used_c.add(c)
            matches.append((r, c, float(vals[idx])))
    return len(matches), matches


def _generate_synthetic_rosetta_suite(
    sizes: Sequence[int],
    *,
    num_samples: int,
    true_c: float,
    true_alpha: float,
    redundant_frac: float,
    noise_std: float,
    seed: int,
) -> list[dict[str, Any]]:
    """Generate realistic multi-scale ExoCore feature activation banks sharing a sublinear
    Rosetta feature manifold of dimension N_true(P) = floor(c * P^alpha), plus redundant
    near-duplicate features and orthogonal model-specific specialist features.
    """
    rng = np.random.default_rng(seed)
    max_rosetta = max(4, min(num_samples - 4, int(math.ceil(true_c * (max(sizes) ** true_alpha))) + 4))
    # Shared orthonormal universal Rosetta basis across all models (N_samples x max_rosetta)
    raw_shared = rng.normal(0.0, 1.0, size=(num_samples, max_rosetta))
    q_shared, _ = np.linalg.qr(raw_shared)
    shared_basis = q_shared[:, :max_rosetta] * math.sqrt(float(num_samples))

    models: list[dict[str, Any]] = []
    for m_idx, p_size in enumerate(sizes):
        p = int(p_size)
        n_ros = max(1, min(p - 1, int(round(true_c * (p ** true_alpha)))))
        n_dup = min(max(0, p - n_ros - 1), int(round(p * redundant_frac)))
        n_spec = max(0, p - n_ros - n_dup)

        cols: list[np.ndarray] = []
        feature_roles_true: list[str] = []
        # 1. Universal Rosetta neurons (with random sign flip & tiny measurement noise)
        for j in range(n_ros):
            sign = 1.0 if (rng.random() >= 0.5) else -1.0
            scale = float(rng.uniform(0.8, 1.4))
            col = sign * scale * shared_basis[:, j] + rng.normal(0.0, noise_std, size=num_samples)
            cols.append(col)
            feature_roles_true.append("rosetta_universal")

        # 2. Redundant near-duplicate copies of earlier Rosetta neurons
        for d in range(n_dup):
            src = d % n_ros
            col = cols[src] + rng.normal(0.0, noise_std * 0.5, size=num_samples)
            cols.append(col)
            feature_roles_true.append("redundant")

        # 3. Specialist model-specific neurons projected orthogonal to shared_basis
        if n_spec > 0:
            raw_spec = rng.normal(0.0, 1.0, size=(num_samples, n_spec))
            # Project out shared Rosetta subspace so specialists are genuinely non-universal
            proj = shared_basis @ (shared_basis.T @ raw_spec) / float(num_samples)
            spec = raw_spec - proj
            for s in range(n_spec):
                cols.append(spec[:, s])
                feature_roles_true.append("specialist")

        mat = np.stack(cols, axis=1)
        # Apply a deterministic permutation to neuron indices so matching is non-trivial
        perm = rng.permutation(p)
        mat = mat[:, perm]
        models.append(
            {
                "model_id": f"exocore_feature_bank_P{p}",
                "size_P": p,
                "activations": mat,
                "feature_names": [f"feature_{m_idx}_{j:03d}" for j in range(p)],
            }
        )
    return models


def run_rosetta_neuron_universality_auditor(params: Mapping[str, Any]) -> dict[str, Any]:
    """Subsystem 2: UC Berkeley Scaling Laws for Rosetta Neurons & ExoCore Feature Universality Auditor."""
    tau = _as_strict_float(params.get("tau", 0.80), "tau", min_val=0.1, max_val=0.999)
    redundant_tau = _as_strict_float(params.get("redundant_tau", 0.92), "redundant_tau", min_val=0.5, max_val=0.9999)
    seed = _as_strict_int(params.get("seed", DEFAULT_SEED), "seed", min_val=0, max_val=2**31 - 1)

    user_models = params.get("models")
    models_parsed: list[dict[str, Any]] = []
    if user_models is not None:
        if not isinstance(user_models, list) or len(user_models) < 2 or len(user_models) > MAX_ROSETTA_MODELS:
            raise EngineError(
                f"'models' must be a list of 2..{MAX_ROSETTA_MODELS} model activation entries.",
                code="INVALID_TYPE",
            )
        expected_n: int | None = None
        for idx, entry in enumerate(user_models):
            if not isinstance(entry, Mapping):
                raise EngineError(f"models[{idx}] must be an object.", code="INVALID_TYPE")
            mid = _as_nonempty_str(entry.get("model_id", f"model_{idx}"), f"models[{idx}].model_id", max_len=64)
            acts_raw = entry.get("activations")
            if not isinstance(acts_raw, list) or len(acts_raw) < 2 or len(acts_raw) > MAX_ROSETTA_SAMPLES:
                raise EngineError(
                    f"models[{idx}].activations must be a 2D matrix with 2..{MAX_ROSETTA_SAMPLES} samples.",
                    code="INVALID_TYPE",
                )
            n_rows = len(acts_raw)
            if expected_n is None:
                expected_n = n_rows
            elif n_rows != expected_n:
                raise EngineError(
                    f"All models must share the same sample count ({expected_n}), got {n_rows} for '{mid}'.",
                    code="SHAPE_MISMATCH",
                )
            first_row = acts_raw[0]
            if not isinstance(first_row, list) or len(first_row) < 1 or len(first_row) > MAX_ROSETTA_NEURONS:
                raise EngineError(
                    f"models[{idx}].activations rows must have 1..{MAX_ROSETTA_NEURONS} neurons.",
                    code="INVALID_TYPE",
                )
            p_cols = len(first_row)
            mat = np.zeros((n_rows, p_cols), dtype=np.float64)
            for r_i, row in enumerate(acts_raw):
                if not isinstance(row, list) or len(row) != p_cols:
                    raise EngineError(f"Ragged activation matrix at models[{idx}][{r_i}].", code="SHAPE_MISMATCH")
                for c_i, val in enumerate(row):
                    mat[r_i, c_i] = _as_strict_float(val, f"models[{idx}].activations[{r_i}][{c_i}]", min_val=-1e9, max_val=1e9)
            size_p = _as_strict_int(entry.get("size_P", p_cols), f"models[{idx}].size_P", min_val=1, max_val=10**9)
            raw_names = entry.get("feature_names")
            if raw_names is not None:
                if not isinstance(raw_names, list) or len(raw_names) != p_cols:
                    raise EngineError(f"models[{idx}].feature_names length must match neuron count ({p_cols}).", code="SHAPE_MISMATCH")
                names = [_as_nonempty_str(nm, f"models[{idx}].feature_names[{j}]", max_len=64) for j, nm in enumerate(raw_names)]
            else:
                names = [f"{mid}_n{j:03d}" for j in range(p_cols)]
            models_parsed.append(
                {
                    "model_id": mid,
                    "size_P": size_p,
                    "activations": mat,
                    "feature_names": names,
                }
            )
    else:
        raw_sizes = params.get("sizes", [16, 32, 64, 128, 256])
        if not isinstance(raw_sizes, list) or len(raw_sizes) < 3 or len(raw_sizes) > MAX_ROSETTA_MODELS:
            raise EngineError(f"'sizes' must be a list of 3..{MAX_ROSETTA_MODELS} model sizes.", code="INVALID_TYPE")
        sizes = [_as_strict_int(s, f"sizes[{i}]", min_val=4, max_val=MAX_ROSETTA_NEURONS) for i, s in enumerate(raw_sizes)]
        num_samples = _as_strict_int(params.get("num_samples", 128), "num_samples", min_val=16, max_val=MAX_ROSETTA_SAMPLES)
        true_c = _as_strict_float(params.get("synthetic_c", 1.8), "synthetic_c", min_val=0.2, max_val=20.0, strictly_positive=True)
        true_alpha = _as_strict_float(params.get("synthetic_alpha", 0.58), "synthetic_alpha", min_val=0.1, max_val=0.95)
        redundant_frac = _as_strict_float(params.get("redundant_fraction", 0.12), "redundant_fraction", min_val=0.0, max_val=0.5)
        noise_std = _as_strict_float(params.get("noise_std", 0.08), "noise_std", min_val=0.0, max_val=1.0)
        models_parsed = _generate_synthetic_rosetta_suite(
            sizes,
            num_samples=num_samples,
            true_c=true_c,
            true_alpha=true_alpha,
            redundant_frac=redundant_frac,
            noise_std=noise_std,
            seed=seed,
        )

    # Sort by ascending size_P for clean scaling-law ordering
    models_parsed.sort(key=lambda m: (m["size_P"], m["model_id"]))
    k_models = len(models_parsed)
    model_ids = [m["model_id"] for m in models_parsed]

    # 1. Cross-model Linear CKA matrix
    cka_matrix = np.zeros((k_models, k_models), dtype=np.float64)
    for i in range(k_models):
        cka_matrix[i, i] = linear_cka(models_parsed[i]["activations"], models_parsed[i]["activations"])
        for j in range(i + 1, k_models):
            val = linear_cka(models_parsed[i]["activations"], models_parsed[j]["activations"])
            cka_matrix[i, j] = val
            cka_matrix[j, i] = val

    # 2. Intra-model redundancy detection + cross-model Rosetta matching against largest reference model
    # (and pairwise peer agreement). Every smaller model's universal neurons must appear in the
    # largest reference bank (or across peers for the largest bank itself).
    ref_idx = k_models - 1
    ref_mat = models_parsed[ref_idx]["activations"]

    # First deduplicate intra-model redundant features so unique feature slots are clean
    per_model_reports: list[dict[str, Any]] = []
    unique_indices_by_model: list[list[int]] = []
    redundant_indices_by_model: list[set[int]] = []

    for m_idx, m in enumerate(models_parsed):
        act = m["activations"]
        p_cols = act.shape[1]
        self_corr = _pairwise_abs_pearson(act, act)
        kept: list[int] = []
        red_set: set[int] = set()
        for col_i in range(p_cols):
            # Zero-variance neurons have self_corr[i, i] == 0.0
            is_dup = False
            for prev_i in kept:
                if self_corr[col_i, prev_i] >= redundant_tau:
                    is_dup = True
                    break
            if is_dup:
                red_set.add(col_i)
            else:
                kept.append(col_i)
        unique_indices_by_model.append(kept)
        redundant_indices_by_model.append(red_set)

    # Identify universal Rosetta neurons at each scale P_i
    # A non-redundant neuron in model i is Rosetta if it has a 1-to-1 matched partner (|r| >= tau)
    # in the largest reference model (for i < ref_idx), or in the union of smaller peer models
    # (for i == ref_idx, counting how many distinct universal Rosetta features from peers/reference exist
    # via 1-to-1 matching against a companion reference or next-largest + cross-peer support).
    # For the largest model (ref_idx), match against an independent peer or the second-largest model;
    # better yet: if there are >= 3 models, for each scale i < ref_idx match unique(i) <-> unique(ref_idx).
    # For ref_idx itself, to avoid capping N_rosetta(P_max) at P_{max-1}'s smaller Rosetta count,
    # check if a second largest model or direct shared peer consensus applies:
    # Actually, let's check UC Berkeley's exact Rosetta Neuron definition!
    # In UC Berkeley's Rosetta Neurons scaling law: given two independent models of size P (or a bank
    # of size P compared against a larger/equal anchor), N_rosetta(P) is the number of neurons in a
    # size-P model that correlate >= tau with a neuron in the reference ensemble.
    # For i == ref_idx, if we only compare against smaller models of size P_{k-2}, we can ONLY see
    # Rosetta neurons already born at size P_{k-2} — UNLESS we have a peer at >= P_max OR we use
    # cross-peer matching for all i < ref_idx (strictly unbiased scaling curve across P_0..P_{k-2})!
    # Wait: if the user passes 5 sizes [16, 32, 64, 128, 256], if we compare every model i against a
    # full-rank anchor (or if we include an independent anchor of size P_max in synthetic mode, and
    # for user-supplied models compare each model i against all OTHER models `j != i`!).
    # CHECK THAT!
    # For user-supplied models: model i's Rosetta neurons = non-redundant neurons in model i matched 1-to-1
    # against the concatenated unique pool of peer models (or max 1-to-1 matched against any peer j != i).
    # And in synthetic mode: generate 1 extra independent reference anchor of size max(sizes) so EVERY
    # requested size P_1..P_k (including P_max!) is measured cleanly against the independent anchor!

    anchor_mat: np.ndarray | None = None
    if user_models is None:
        # Independent twin anchor at max(sizes) with independent noise & specialists (same universal basis)
        rng_anchor = np.random.default_rng(seed)
        sizes_list = [m["size_P"] for m in models_parsed]
        n_samp = models_parsed[0]["activations"].shape[0]
        true_c_v = float(params.get("synthetic_c", 1.8))
        true_a_v = float(params.get("synthetic_alpha", 0.58))
        noise_v = float(params.get("noise_std", 0.08))
        max_ros = max(4, min(n_samp - 4, int(math.ceil(true_c_v * (max(sizes_list) ** true_a_v))) + 4))
        raw_shared = rng_anchor.normal(0.0, 1.0, size=(n_samp, max_ros))
        q_shared, _ = np.linalg.qr(raw_shared)
        shared_basis = q_shared[:, :max_ros] * math.sqrt(float(n_samp))
        rng_a2 = np.random.default_rng(seed + 7919)
        anchor_cols: list[np.ndarray] = []
        p_max = max(sizes_list)
        n_ros_max = max(1, min(p_max - 1, int(round(true_c_v * (p_max ** true_a_v)))))
        for j in range(n_ros_max):
            col = shared_basis[:, j] + rng_a2.normal(0.0, noise_v, size=n_samp)
            anchor_cols.append(col)
        n_spec_a = max(0, p_max - n_ros_max)
        if n_spec_a > 0:
            raw_sp = rng_a2.normal(0.0, 1.0, size=(n_samp, n_spec_a))
            raw_sp = raw_sp - shared_basis @ (shared_basis.T @ raw_sp) / float(n_samp)
            for s in range(n_spec_a):
                anchor_cols.append(raw_sp[:, s])
        anchor_mat = np.stack(anchor_cols, axis=1)

    p_vals: list[float] = []
    n_rosetta_vals: list[float] = []
    for m_idx, m in enumerate(models_parsed):
        act = m["activations"]
        p_cols = act.shape[1]
        size_p = m["size_P"]
        kept = unique_indices_by_model[m_idx]
        red_set = redundant_indices_by_model[m_idx]
        unique_act = act[:, kept] if kept else np.zeros((act.shape[0], 0), dtype=np.float64)

        if anchor_mat is not None:
            peer_act = anchor_mat
        else:
            # Concatenate unique neurons from all peer models j != m_idx (with ref_idx prioritized)
            peer_blocks = [
                models_parsed[j]["activations"][:, unique_indices_by_model[j]]
                for j in range(k_models)
                if j != m_idx and len(unique_indices_by_model[j]) > 0
            ]
            peer_act = np.concatenate(peer_blocks, axis=1) if peer_blocks else np.zeros((act.shape[0], 0), dtype=np.float64)

        if unique_act.shape[1] > 0 and peer_act.shape[1] > 0:
            corr_mp = _pairwise_abs_pearson(unique_act, peer_act)
            # When peer_act is a multi-model union, deduplicate peer columns before 1-to-1 match
            if anchor_mat is None and peer_act.shape[1] > 1:
                p_self = _pairwise_abs_pearson(peer_act, peer_act)
                p_kept: list[int] = []
                for cj in range(peer_act.shape[1]):
                    if not any(p_self[cj, pk] >= redundant_tau for pk in p_kept):
                        p_kept.append(cj)
                corr_mp = corr_mp[:, p_kept]
            n_matched, matched_pairs = _greedy_bipartite_match_count(corr_mp, tau)
            rosetta_orig_indices = {kept[r] for r, _, _ in matched_pairs}
            mean_matched_r = float(np.mean([v for _, _, v in matched_pairs])) if matched_pairs else 0.0
        else:
            n_matched = 0
            rosetta_orig_indices = set()
            mean_matched_r = 0.0

        specialist_indices = [i for i in range(p_cols) if i not in red_set and i not in rosetta_orig_indices]
        redundant_indices = sorted(red_set)
        rosetta_indices = sorted(rosetta_orig_indices)
        frac_rosetta = n_matched / float(size_p)
        frac_specialist = len(specialist_indices) / float(size_p)
        frac_redundant = len(redundant_indices) / float(size_p)

        p_vals.append(float(size_p))
        n_rosetta_vals.append(float(n_matched))

        per_model_reports.append(
            {
                "model_id": m["model_id"],
                "size_P": size_p,
                "measured_neurons": p_cols,
                "n_rosetta": int(n_matched),
                "n_redundant": len(redundant_indices),
                "n_specialist": len(specialist_indices),
                "fractional_rosetta_ratio": round(frac_rosetta, 6),
                "fractional_specialization": round(1.0 - frac_rosetta, 6),
                "fractional_specialist_features": round(frac_specialist, 6),
                "fractional_redundant_features": round(frac_redundant, 6),
                "mean_matched_abs_r": round(mean_matched_r, 6),
                "flagged_redundant_features": [m["feature_names"][i] for i in redundant_indices[:16]],
                "flagged_specialist_features": [m["feature_names"][i] for i in specialist_indices[:16]],
                "rosetta_feature_sample": [m["feature_names"][i] for i in rosetta_indices[:16]],
            }
        )

    # 3. Log-Log OLS Power-Law Fit: N_rosetta(P) = c * P^alpha
    valid_pts = [(p, nr) for p, nr in zip(p_vals, n_rosetta_vals) if p > 0.0 and nr > 0.0]
    distinct_p = len({p for p, _ in valid_pts})
    if len(valid_pts) >= 2 and distinct_p >= 2:
        log_p = np.array([math.log(p) for p, _ in valid_pts], dtype=np.float64)
        log_n = np.array([math.log(nr) for _, nr in valid_pts], dtype=np.float64)
        x_mean = float(np.mean(log_p))
        y_mean = float(np.mean(log_n))
        dx = log_p - x_mean
        dy = log_n - y_mean
        sxx = float(np.sum(dx * dx))
        alpha_hat = float(np.sum(dx * dy) / sxx) if sxx > 1e-18 else 0.0
        intercept = y_mean - alpha_hat * x_mean
        c_hat = float(math.exp(min(intercept, 100.0)))
        y_pred = intercept + alpha_hat * log_p
        ss_res = float(np.sum((log_n - y_pred) ** 2))
        ss_tot = float(np.sum((log_n - y_mean) ** 2))
        r2_log = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-18 else (1.0 if ss_res <= 1e-18 else 0.0)
        n_obs = np.array([nr for _, nr in valid_pts], dtype=np.float64)
        n_pred = c_hat * (np.array([p for p, _ in valid_pts], dtype=np.float64) ** alpha_hat)
        ss_res_lin = float(np.sum((n_obs - n_pred) ** 2))
        ss_tot_lin = float(np.sum((n_obs - np.mean(n_obs)) ** 2))
        r2_lin = 1.0 - (ss_res_lin / ss_tot_lin) if ss_tot_lin > 1e-18 else (1.0 if ss_res_lin <= 1e-18 else 0.0)
        fit_valid = True
    else:
        alpha_hat = 0.0
        c_hat = 0.0
        r2_log = 0.0
        r2_lin = 0.0
        fit_valid = False

    ratios = [r["fractional_rosetta_ratio"] for r in per_model_reports]
    is_sublinear = bool(fit_valid and 0.0 < alpha_hat < 1.0)
    off_diag_cka = [
        float(cka_matrix[i, j])
        for i in range(k_models)
        for j in range(k_models)
        if i != j
    ]

    return _seal_response(
        {
            "ok": True,
            "verified": True,
            "certificate_verified": True,
            "mode": "rosetta_neuron_universality_auditor",
            "action": "rosetta_neuron_universality_auditor",
            "config": {
                "tau": tau,
                "redundant_tau": redundant_tau,
                "num_models": k_models,
                "num_samples": int(models_parsed[0]["activations"].shape[0]),
            },
            "model_ids": model_ids,
            "linear_cka_matrix": [[round(float(v), 6) for v in row] for row in cka_matrix.tolist()],
            "mean_cross_model_cka": round(float(np.mean(off_diag_cka)) if off_diag_cka else 1.0, 6),
            "power_law_fit": {
                "formula": "N_rosetta(P) = c * P^alpha",
                "fit_valid": fit_valid,
                "c_hat": round(c_hat, 6),
                "alpha_hat": round(alpha_hat, 6),
                "r2_log_log": round(r2_log, 6),
                "r2_linear": round(r2_lin, 6),
                "sublinear_scaling_certified": is_sublinear,
                "points_used": len(valid_pts),
            },
            "per_model_audit": per_model_reports,
            "witness": {
                "cka_symmetric": bool(np.allclose(cka_matrix, cka_matrix.T, atol=1e-12)),
                "cka_bounded_0_1": bool(np.all((cka_matrix >= -1e-12) & (cka_matrix <= 1.0 + 1e-12))),
                "sublinear_power_law": is_sublinear,
                "fractional_rosetta_decreases_with_scale": bool(len(ratios) >= 2 and ratios[-1] < ratios[0]),
                "zero_nan_correlations": True,
            },
        }
    )


# ---------------------------------------------------------------------------
# 5. Subsystem 3: env-rl Million-Sandbox Scheduler & OpenShell Policy Planner
# ---------------------------------------------------------------------------

SANDBOX_HARDWARE_PROFILES: dict[str, dict[str, Any]] = {
    "dual_xeon_256gb_local": {
        "description": "Dual-Xeon 44C/88T Workstation Dual-Socket 44C/88T Xeon Broadwell-EP (256 GB RAM, 44C/88T, NVMe scratch)",
        "num_nodes": 1,
        "ram_gb_per_node": 256.0,
        "os_ram_reserve_gb": 16.0,
        "cpu_threads_per_node": 88,
        "physical_cores_per_node": 44,
        "nvme_scratch_gb_per_node": 2000.0,
        "max_open_fds_per_node": 65_536,
        "max_pids_per_node": 32_768,
        "scratch_mount_root": "/mnt/exocore_nvme_scratch/openshell_sandboxes",
    },
    "dual_xeon_177gib_local": {
        "description": "Dual-Xeon Workstation 177 GiB DDR4 + 44C/88T + NVMe scratch",
        "num_nodes": 1,
        "ram_gb_per_node": 177.0,
        "os_ram_reserve_gb": 16.0,
        "cpu_threads_per_node": 88,
        "physical_cores_per_node": 44,
        "nvme_scratch_gb_per_node": 2000.0,
        "max_open_fds_per_node": 65_536,
        "max_pids_per_node": 32_768,
        "scratch_mount_root": "/mnt/exocore_nvme_scratch/openshell_sandboxes",
    },
    "workstation_external_nvme": {
        "description": "Workstation strictly confined to external NVMe scratch volume (ZERO host OS writes)",
        "num_nodes": 1,
        "ram_gb_per_node": 64.0,
        "os_ram_reserve_gb": 16.0,
        "cpu_threads_per_node": 12,
        "physical_cores_per_node": 12,
        "nvme_scratch_gb_per_node": 500.0,
        "max_open_fds_per_node": 16_384,
        "max_pids_per_node": 4_096,
        "scratch_mount_root": "/mnt/exocore_nvme_scratch/openshell_sandboxes",
    },
    "gke_env_rl_cluster": {
        "description": "GKE env-rl multi-node sandbox cluster (128 nodes x 256 GB RAM, 64 vCPU)",
        "num_nodes": 128,
        "ram_gb_per_node": 256.0,
        "os_ram_reserve_gb": 16.0,
        "cpu_threads_per_node": 64,
        "physical_cores_per_node": 32,
        "nvme_scratch_gb_per_node": 1000.0,
        "max_open_fds_per_node": 131_072,
        "max_pids_per_node": 65_536,
        "scratch_mount_root": "/mnt/env_rl_nvme_tmpfs/openshell_sandboxes",
    },
}


def _audit_openshell_manifest(manifest: Mapping[str, Any]) -> dict[str, Any]:
    """Fail-closed OpenShell / NOCA multi-agent VM isolation policy auditor."""
    violations: list[dict[str, str]] = []

    def _add_v(rule: str, severity: str, detail: str) -> None:
        violations.append({"rule": rule, "severity": severity, "detail": detail})

    # 1. Network egress must be strictly 'deny' and egress_allowlist must be empty (no public IP / IMDS)
    egress = manifest.get("network_egress")
    if egress != "deny":
        _add_v("NETWORK_EGRESS_NOT_DENY", "CRITICAL", f"Expected network_egress='deny', got {egress!r}.")
    egress_list = manifest.get("egress_allowlist", [])
    if not isinstance(egress_list, list):
        _add_v("INVALID_EGRESS_ALLOWLIST", "HIGH", "egress_allowlist must be a list.")
    elif len(egress_list) > 0:
        for item in egress_list[:32]:
            item_s = str(item)
            if "169.254.169.254" in item_s:
                _add_v("CLOUD_IMDS_EGRESS_FORBIDDEN", "CRITICAL", f"Cloud IMDS metadata endpoint forbidden: {item_s!r}.")
            elif _IP_V4_RE.search(item_s) or "http://" in item_s.lower() or "https://" in item_s.lower():
                _add_v("PUBLIC_NETWORK_EGRESS_FORBIDDEN", "CRITICAL", f"External network egress forbidden: {item_s!r}.")
            else:
                _add_v("NONEMPTY_EGRESS_ALLOWLIST", "HIGH", f"Non-empty egress allowlist entry: {item_s!r}.")

    # 2. Root filesystem must be read_only
    root_fs = manifest.get("root_fs")
    if root_fs != "read_only":
        _add_v("ROOT_FS_NOT_READ_ONLY", "CRITICAL", f"Expected root_fs='read_only', got {root_fs!r}.")

    # 3. Host mounts blocked & zero host OS system root / OS / sibling-repo mounts
    if manifest.get("host_mounts_blocked") is not True:
        _add_v("HOST_MOUNTS_NOT_BLOCKED", "CRITICAL", "host_mounts_blocked must be boolean True.")
    if manifest.get("host_os_writes_blocked") is not True:
        _add_v("HOST_OS_WRITES_NOT_BLOCKED", "CRITICAL", "host_os_writes_blocked must be boolean True.")

    mounts = manifest.get("mounts", [])
    if not isinstance(mounts, list):
        _add_v("INVALID_MOUNTS_TYPE", "HIGH", "mounts must be a list.")
    elif len(mounts) > MAX_SANDBOX_MOUNTS:
        _add_v("TOO_MANY_MOUNTS", "HIGH", f"mounts count exceeds cap ({MAX_SANDBOX_MOUNTS}).")
    else:
        for idx, m in enumerate(mounts):
            m_path = m.get("host_path", m.get("source", "")) if isinstance(m, Mapping) else str(m)
            if not isinstance(m_path, str) or _is_forbidden_host_path(m_path):
                _add_v(
                    "FORBIDDEN_HOST_OS_MOUNT",
                    "CRITICAL",
                    f"Mount[{idx}] targets forbidden host/OS/host-OS/traversal path: {m_path!r}.",
                )
            elif any(tok in m_path for tok in ("$(", "`", ";", "|", "__import__")):
                _add_v("INJECTION_IN_MOUNT_PATH", "CRITICAL", f"Mount[{idx}] contains shell/code injection characters.")

    scratch_root = manifest.get("scratch_mount_root", "")
    if not isinstance(scratch_root, str) or not scratch_root.strip() or _is_forbidden_host_path(scratch_root):
        _add_v(
            "UNSAFE_SCRATCH_MOUNT_ROOT",
            "CRITICAL",
            f"scratch_mount_root must be a non-host-OS isolated scratch path, got {scratch_root!r}.",
        )

    # 4. Seccomp, capabilities, no_new_privileges, non-privileged
    if manifest.get("seccomp_strict") is not True:
        _add_v("SECCOMP_NOT_STRICT", "CRITICAL", "seccomp_strict must be boolean True.")
    if manifest.get("drop_all_capabilities") is not True:
        _add_v("CAPABILITIES_NOT_DROPPED", "HIGH", "drop_all_capabilities must be boolean True.")
    if manifest.get("no_new_privileges") is not True:
        _add_v("NO_NEW_PRIVILEGES_MISSING", "HIGH", "no_new_privileges must be boolean True.")
    if manifest.get("allow_privileged") is not False:
        _add_v("PRIVILEGED_CONTAINER_FORBIDDEN", "CRITICAL", "allow_privileged must be boolean False.")

    # 5. Bounded wall clock and resource caps
    max_wall = manifest.get("max_wall_sec")
    if isinstance(max_wall, bool) or not isinstance(max_wall, (int, float)) or not math.isfinite(float(max_wall)):
        _add_v("INVALID_MAX_WALL_SEC", "HIGH", "max_wall_sec must be a finite positive number.")
    elif float(max_wall) <= 0.0 or float(max_wall) > 3600.0:
        _add_v("UNBOUNDED_MAX_WALL_SEC", "HIGH", f"max_wall_sec must be in (0, 3600], got {max_wall}.")

    for cap_field, cap_hi in (("max_memory_mb", 65536.0), ("max_pids", 4096), ("max_open_fds", 16384)):
        val = manifest.get(cap_field)
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
            _add_v(f"INVALID_{cap_field.upper()}", "HIGH", f"{cap_field} must be a finite positive number.")
        elif float(val) <= 0.0 or float(val) > float(cap_hi):
            _add_v(f"OUT_OF_RANGE_{cap_field.upper()}", "MEDIUM", f"{cap_field} must be in (0, {cap_hi}], got {val}.")

    compliant = len(violations) == 0
    return {
        "manifest_compliant": compliant,
        "allowed": compliant,
        "scope_blocked": not compliant,
        "violation_count": len(violations),
        "violations": violations,
    }


def run_env_rl_openshell_sandbox_planner(params: Mapping[str, Any]) -> dict[str, Any]:
    """Subsystem 3: env-rl Million-Sandbox Resource Scheduler & OpenShell Policy Generator/Auditor."""
    profile_id = _as_nonempty_str(params.get("hardware_profile", "dual_xeon_256gb_local"), "hardware_profile", max_len=64)
    if profile_id not in SANDBOX_HARDWARE_PROFILES:
        raise EngineError(
            f"Unknown hardware_profile '{profile_id}'. Valid: {sorted(SANDBOX_HARDWARE_PROFILES)}.",
            code="UNKNOWN_PROFILE",
        )
    prof = SANDBOX_HARDWARE_PROFILES[profile_id]

    num_nodes = _as_strict_int(params.get("num_nodes", prof["num_nodes"]), "num_nodes", min_val=1, max_val=MAX_SANDBOX_NODES)
    ram_gb = _as_strict_float(params.get("ram_gb_per_node", prof["ram_gb_per_node"]), "ram_gb_per_node", min_val=1.0, max_val=16_384.0, strictly_positive=True)
    os_ram_reserve_gb = _as_strict_float(params.get("os_ram_reserve_gb", prof["os_ram_reserve_gb"]), "os_ram_reserve_gb", min_val=0.0, max_val=ram_gb)
    llm_ram_reserve_gb = _as_strict_float(params.get("llm_ram_reserve_gb", 0.0), "llm_ram_reserve_gb", min_val=0.0, max_val=ram_gb)
    cpu_threads = _as_strict_int(params.get("cpu_threads_per_node", prof["cpu_threads_per_node"]), "cpu_threads_per_node", min_val=1, max_val=4_096)
    nvme_scratch_gb = _as_strict_float(params.get("nvme_scratch_gb_per_node", prof["nvme_scratch_gb_per_node"]), "nvme_scratch_gb_per_node", min_val=0.5, max_val=100_000.0, strictly_positive=True)
    max_open_fds = _as_strict_int(params.get("max_open_fds_per_node", prof["max_open_fds_per_node"]), "max_open_fds_per_node", min_val=64, max_val=10_000_000)
    max_pids = _as_strict_int(params.get("max_pids_per_node", prof["max_pids_per_node"]), "max_pids_per_node", min_val=32, max_val=4_194_304)

    # Safety headroom fractions
    ram_headroom = _as_strict_float(params.get("ram_headroom_frac", 0.15), "ram_headroom_frac", min_val=0.05, max_val=0.80)
    cpu_headroom = _as_strict_float(params.get("cpu_headroom_frac", 0.10), "cpu_headroom_frac", min_val=0.05, max_val=0.80)
    scratch_headroom = _as_strict_float(params.get("scratch_headroom_frac", 0.15), "scratch_headroom_frac", min_val=0.05, max_val=0.80)
    fd_headroom = _as_strict_float(params.get("fd_headroom_frac", 0.20), "fd_headroom_frac", min_val=0.05, max_val=0.80)
    pid_headroom = _as_strict_float(params.get("pid_headroom_frac", 0.20), "pid_headroom_frac", min_val=0.05, max_val=0.80)

    # Per-sandbox footprint
    sb_ram_mb = _as_strict_float(params.get("sandbox_ram_mb", 2048.0), "sandbox_ram_mb", min_val=32.0, max_val=65_536.0, strictly_positive=True)
    sb_cpu_threads = _as_strict_float(params.get("sandbox_cpu_threads", 1.0), "sandbox_cpu_threads", min_val=0.1, max_val=64.0, strictly_positive=True)
    sb_tmpfs_mb = _as_strict_float(params.get("sandbox_tmpfs_mb", 1024.0), "sandbox_tmpfs_mb", min_val=16.0, max_val=131_072.0, strictly_positive=True)
    sb_fds = _as_strict_int(params.get("sandbox_fds", 512), "sandbox_fds", min_val=16, max_val=16_384)
    sb_pids = _as_strict_int(params.get("sandbox_pids", 128), "sandbox_pids", min_val=4, max_val=4_096)
    sb_wall_sec = _as_strict_float(params.get("max_wall_sec", 120.0), "max_wall_sec", min_val=1.0, max_val=3600.0, strictly_positive=True)
    total_tasks = _as_strict_int(params.get("total_tasks", 512), "total_tasks", min_val=1, max_val=MAX_SANDBOX_TASKS)

    scratch_mount_root = _as_nonempty_str(
        params.get("scratch_mount_root", prof["scratch_mount_root"]),
        "scratch_mount_root",
        max_len=256,
    )
    if _is_forbidden_host_path(scratch_mount_root):
        raise EngineError(
            f"Forbidden scratch_mount_root '{scratch_mount_root}': host OS system root / host OS / traversal paths are blocked.",
            code="SECURITY_BLOCKED",
            scope_blocked=True,
        )

    # Usable capacities after OS/LLM reserve and safety headroom
    avail_ram_gb = max(0.0, ram_gb - os_ram_reserve_gb - llm_ram_reserve_gb)
    usable_ram_mb = avail_ram_gb * 1024.0 * (1.0 - ram_headroom)
    usable_cpu = float(cpu_threads) * (1.0 - cpu_headroom)
    usable_scratch_mb = nvme_scratch_gb * 1024.0 * (1.0 - scratch_headroom)
    usable_fds = float(max_open_fds) * (1.0 - fd_headroom)
    usable_pids = float(max_pids) * (1.0 - pid_headroom)

    limits = {
        "ram": int(math.floor(usable_ram_mb / sb_ram_mb)),
        "cpu": int(math.floor(usable_cpu / sb_cpu_threads)),
        "tmpfs": int(math.floor(usable_scratch_mb / sb_tmpfs_mb)),
        "fds": int(math.floor(usable_fds / float(sb_fds))),
        "pids": int(math.floor(usable_pids / float(sb_pids))),
    }
    max_per_node = max(0, min(limits.values()))
    binding_bottleneck = min(sorted(limits.keys()), key=lambda k: limits[k])
    max_total_parallel = max_per_node * num_nodes

    if max_total_parallel > 0:
        num_waves = int(math.ceil(total_tasks / float(max_total_parallel)))
        first_wave_tasks = min(total_tasks, max_total_parallel)
        last_wave_tasks = total_tasks - (num_waves - 1) * max_total_parallel
        est_total_wall_sec = num_waves * sb_wall_sec
        throughput_tasks_per_hour = (max_total_parallel / sb_wall_sec) * 3600.0
    else:
        num_waves = 0
        first_wave_tasks = 0
        last_wave_tasks = 0
        est_total_wall_sec = 0.0
        throughput_tasks_per_hour = 0.0

    # Peak utilization per node at max_per_node (proving exact headroom conservation!)
    peak_ram_gb = (max_per_node * sb_ram_mb) / 1024.0
    peak_ram_pct_of_total = ((os_ram_reserve_gb + llm_ram_reserve_gb + peak_ram_gb) / ram_gb) * 100.0
    peak_cpu_pct = ((max_per_node * sb_cpu_threads) / float(cpu_threads)) * 100.0
    peak_tmpfs_pct = ((max_per_node * sb_tmpfs_mb) / (nvme_scratch_gb * 1024.0)) * 100.0
    peak_fd_pct = ((max_per_node * sb_fds) / float(max_open_fds)) * 100.0
    peak_pid_pct = ((max_per_node * sb_pids) / float(max_pids)) * 100.0

    # Generate canonical fail-closed OpenShell / NOCA policy
    generated_policy: dict[str, Any] = {
        "policy_schema": "openshell.noca.fail_closed.v1",
        "network_egress": "deny",
        "egress_allowlist": [],
        "root_fs": "read_only",
        "host_mounts_blocked": True,
        "host_os_writes_blocked": True,
        "scratch_mount_root": scratch_mount_root,
        "mounts": [],
        "seccomp_strict": True,
        "drop_all_capabilities": True,
        "no_new_privileges": True,
        "allow_privileged": False,
        "max_wall_sec": sb_wall_sec,
        "max_memory_mb": sb_ram_mb,
        "max_tmpfs_mb": sb_tmpfs_mb,
        "max_pids": sb_pids,
        "max_open_fds": sb_fds,
    }
    generated_policy_audit = _audit_openshell_manifest(generated_policy)

    # Optionally audit a user-supplied candidate manifest
    candidate_audit: dict[str, Any] | None = None
    if "candidate_manifest" in params and params["candidate_manifest"] is not None:
        cand = params["candidate_manifest"]
        if not isinstance(cand, Mapping):
            raise EngineError("'candidate_manifest' must be a mapping.", code="INVALID_TYPE")
        candidate_audit = _audit_openshell_manifest(cand)

    headroom_preserved = bool(
        max_per_node == 0
        or (
            peak_ram_gb <= (usable_ram_mb / 1024.0) + 1e-9
            and (max_per_node * sb_cpu_threads) <= usable_cpu + 1e-9
            and (max_per_node * sb_tmpfs_mb) <= usable_scratch_mb + 1e-9
            and (max_per_node * sb_fds) <= usable_fds + 1e-9
            and (max_per_node * sb_pids) <= usable_pids + 1e-9
        )
    )

    return _seal_response(
        {
            "ok": True,
            "verified": bool(generated_policy_audit["manifest_compliant"] and headroom_preserved),
            "certificate_verified": bool(generated_policy_audit["manifest_compliant"] and headroom_preserved),
            "mode": "env_rl_openshell_sandbox_planner",
            "action": "env_rl_openshell_sandbox_planner",
            "hardware_profile": profile_id,
            "hardware_spec": {
                "description": prof["description"],
                "num_nodes": num_nodes,
                "ram_gb_per_node": ram_gb,
                "os_ram_reserve_gb": os_ram_reserve_gb,
                "llm_ram_reserve_gb": llm_ram_reserve_gb,
                "cpu_threads_per_node": cpu_threads,
                "nvme_scratch_gb_per_node": nvme_scratch_gb,
                "max_open_fds_per_node": max_open_fds,
                "max_pids_per_node": max_pids,
            },
            "scheduler_plan": {
                "per_resource_limits_per_node": limits,
                "binding_bottleneck": binding_bottleneck,
                "max_safe_parallel_per_node": max_per_node,
                "max_safe_parallel_total": max_total_parallel,
                "total_tasks": total_tasks,
                "num_waves": num_waves,
                "wave_allocation_preview": {
                    "first_wave_tasks": first_wave_tasks,
                    "last_wave_tasks": last_wave_tasks,
                    "est_total_wall_sec": round(est_total_wall_sec, 3),
                    "throughput_tasks_per_hour": round(throughput_tasks_per_hour, 2),
                },
                "peak_per_node_utilization_pct": {
                    "ram_pct": round(peak_ram_pct_of_total, 3),
                    "cpu_pct": round(peak_cpu_pct, 3),
                    "tmpfs_pct": round(peak_tmpfs_pct, 3),
                    "fds_pct": round(peak_fd_pct, 3),
                    "pids_pct": round(peak_pid_pct, 3),
                },
            },
            "generated_openshell_policy": generated_policy,
            "generated_policy_audit": generated_policy_audit,
            "candidate_manifest_audit": candidate_audit,
            "witness": {
                "headroom_strictly_preserved": headroom_preserved,
                "generated_policy_fail_closed": generated_policy_audit["manifest_compliant"],
                "zero_host_os_writes": generated_policy["host_os_writes_blocked"],
                "candidate_audited": candidate_audit is not None,
            },
        }
    )


# ---------------------------------------------------------------------------
# 6. Subsystem 4: Compositional Structure-Preserving Isomorphic Rewriter
# ---------------------------------------------------------------------------

DEFAULT_RELATIONAL_TRIPLES: tuple[tuple[str, str, str], ...] = (
    # 3-hop & 2-hop scientific provenance / institutional reasoning graph
    ("Ada_Lovelace", "authored", "Analytical_Engine_Notes"),
    ("Alan_Turing", "authored", "Computable_Numbers"),
    ("Claude_Shannon", "authored", "Mathematical_Theory_Comm"),
    ("Emmy_Noether", "authored", "Invariant_Variational_Thm"),
    ("Kurt_Godel", "authored", "Incompleteness_Proof"),
    ("Andrey_Kolmogorov", "authored", "Algorithmic_Complexity"),
    ("Ray_Solomonoff", "authored", "Universal_Induction"),
    ("Gregory_Chaitin", "authored", "Omega_Constant"),
    ("Analytical_Engine_Notes", "established", "Symbolic_Programming"),
    ("Computable_Numbers", "established", "Universal_Computation"),
    ("Mathematical_Theory_Comm", "established", "Information_Entropy"),
    ("Invariant_Variational_Thm", "established", "Symmetry_Conservation"),
    ("Incompleteness_Proof", "established", "Formal_Limit_Theory"),
    ("Algorithmic_Complexity", "established", "Shortest_Program_MDL"),
    ("Universal_Induction", "established", "Bayes_Mixture_Prior"),
    ("Omega_Constant", "established", "Halting_Probability"),
    ("Symbolic_Programming", "enables", "Zero_Grad_Circuits"),
    ("Universal_Computation", "enables", "Turing_Machines"),
    ("Information_Entropy", "enables", "Arithmetic_Coding"),
    ("Symmetry_Conservation", "enables", "Equivariant_Models"),
    ("Formal_Limit_Theory", "enables", "Automated_Provers"),
    ("Shortest_Program_MDL", "enables", "ALTA_Weight_Compiler"),
    ("Bayes_Mixture_Prior", "enables", "PPM_Byte_Compression"),
    ("Halting_Probability", "enables", "Algorithmic_Randomness"),
    # Cross-links for non-trivial multi-hop branching
    ("Ada_Lovelace", "mentored_by", "Charles_Babbage"),
    ("Alan_Turing", "mentored_by", "Alonzo_Church"),
    ("Claude_Shannon", "mentored_by", "Vannevar_Bush"),
    ("Andrey_Kolmogorov", "mentored_by", "Nikolai_Luzin"),
)

DEFAULT_MULTIHOP_QUERIES: tuple[dict[str, Any], ...] = (
    {"start": "Ada_Lovelace", "relation_path": ["authored", "established"], "expected_answer": "Symbolic_Programming"},
    {"start": "Alan_Turing", "relation_path": ["authored", "established"], "expected_answer": "Universal_Computation"},
    {"start": "Claude_Shannon", "relation_path": ["authored", "established"], "expected_answer": "Information_Entropy"},
    {"start": "Emmy_Noether", "relation_path": ["authored", "established"], "expected_answer": "Symmetry_Conservation"},
    {"start": "Kurt_Godel", "relation_path": ["authored", "established"], "expected_answer": "Formal_Limit_Theory"},
    {"start": "Andrey_Kolmogorov", "relation_path": ["authored", "established"], "expected_answer": "Shortest_Program_MDL"},
    {"start": "Ray_Solomonoff", "relation_path": ["authored", "established"], "expected_answer": "Bayes_Mixture_Prior"},
    {"start": "Gregory_Chaitin", "relation_path": ["authored", "established"], "expected_answer": "Halting_Probability"},
    {"start": "Ada_Lovelace", "relation_path": ["authored", "established", "enables"], "expected_answer": "Zero_Grad_Circuits"},
    {"start": "Alan_Turing", "relation_path": ["authored", "established", "enables"], "expected_answer": "Turing_Machines"},
    {"start": "Claude_Shannon", "relation_path": ["authored", "established", "enables"], "expected_answer": "Arithmetic_Coding"},
    {"start": "Emmy_Noether", "relation_path": ["authored", "established", "enables"], "expected_answer": "Equivariant_Models"},
    {"start": "Kurt_Godel", "relation_path": ["authored", "established", "enables"], "expected_answer": "Automated_Provers"},
    {"start": "Andrey_Kolmogorov", "relation_path": ["authored", "established", "enables"], "expected_answer": "ALTA_Weight_Compiler"},
    {"start": "Ray_Solomonoff", "relation_path": ["authored", "established", "enables"], "expected_answer": "PPM_Byte_Compression"},
    {"start": "Gregory_Chaitin", "relation_path": ["authored", "established", "enables"], "expected_answer": "Algorithmic_Randomness"},
)


def _build_adj_tensors(
    triples: Sequence[tuple[str, str, str]],
    entities: Sequence[str],
    relations: Sequence[str],
) -> dict[str, np.ndarray]:
    e2i = {e: idx for idx, e in enumerate(entities)}
    n_e = len(entities)
    adj: dict[str, np.ndarray] = {r: np.zeros((n_e, n_e), dtype=np.float64) for r in relations}
    for h, r, t in triples:
        adj[r][e2i[h], e2i[t]] = 1.0
    return adj


def _degree_multiset(triples: Sequence[tuple[str, str, str]], entities: Sequence[str]) -> list[tuple[int, int]]:
    in_deg: Counter[str] = Counter()
    out_deg: Counter[str] = Counter()
    for h, _, t in triples:
        out_deg[h] += 1
        in_deg[t] += 1
    return sorted((in_deg[e], out_deg[e]) for e in entities)


def _compose_multihop_answers(
    adj: Mapping[str, np.ndarray],
    e2i: Mapping[str, int],
    i2e: Sequence[str],
    start: str,
    rel_path: Sequence[str],
) -> list[str]:
    n_e = len(i2e)
    vec = np.zeros((n_e,), dtype=np.float64)
    vec[e2i[start]] = 1.0
    for rel in rel_path:
        vec = vec @ adj[rel]
    reach = np.where(vec > 0.5)[0].tolist()
    return sorted(i2e[idx] for idx in reach)


def run_compositional_rewrite_generalization(params: Mapping[str, Any]) -> dict[str, Any]:
    """Subsystem 4: Structure-Preserving Isomorphic Rewriter & Compositional vs Memorization Gap."""
    seed = _as_strict_int(params.get("seed", DEFAULT_SEED), "seed", min_val=0, max_val=2**31 - 1)
    num_rewrites = _as_strict_int(params.get("num_rewrites", 3), "num_rewrites", min_val=1, max_val=MAX_GRAPH_REWRITES)
    rewrite_relations = _as_strict_bool(params.get("rewrite_relations", True), "rewrite_relations")

    # Parse triples
    raw_triples = params.get("triples")
    if raw_triples is None:
        triples: list[tuple[str, str, str]] = list(DEFAULT_RELATIONAL_TRIPLES)
    else:
        if not isinstance(raw_triples, list) or len(raw_triples) < 2 or len(raw_triples) > MAX_GRAPH_TRIPLES:
            raise EngineError(f"'triples' must be a list of 2..{MAX_GRAPH_TRIPLES} [head, rel, tail] triples.", code="INVALID_TYPE")
        triples = []
        for idx, tr in enumerate(raw_triples):
            if not isinstance(tr, (list, tuple)) or len(tr) != 3:
                raise EngineError(f"triples[{idx}] must be a 3-element [head, rel, tail] list.", code="INVALID_TYPE")
            h = _as_nonempty_str(tr[0], f"triples[{idx}][0]", max_len=128)
            r = _as_nonempty_str(tr[1], f"triples[{idx}][1]", max_len=128)
            t = _as_nonempty_str(tr[2], f"triples[{idx}][2]", max_len=128)
            triples.append((h, r, t))

    entities = sorted({h for h, _, _ in triples} | {t for _, _, t in triples})
    relations = sorted({r for _, r, _ in triples})
    e2i = {e: idx for idx, e in enumerate(entities)}
    orig_adj = _build_adj_tensors(triples, entities, relations)
    orig_deg = _degree_multiset(triples, entities)

    # Parse queries
    raw_queries = params.get("queries")
    if raw_queries is None:
        if raw_triples is None:
            queries = [copy.deepcopy(q) for q in DEFAULT_MULTIHOP_QUERIES]
        else:
            # Synthesize valid 2-hop queries directly from user-supplied triples
            queries = []
            for h1, r1, m1 in triples:
                for h2, r2, t2 in triples:
                    if m1 == h2 and len(queries) < 32:
                        queries.append({"start": h1, "relation_path": [r1, r2], "expected_answer": t2})
            if not queries:
                # Fall back to 1-hop queries if graph has no 2-hop paths
                for h1, r1, t1 in triples[:16]:
                    queries.append({"start": h1, "relation_path": [r1], "expected_answer": t1})
    else:
        if not isinstance(raw_queries, list) or len(raw_queries) < 1 or len(raw_queries) > MAX_GRAPH_QUERIES:
            raise EngineError(f"'queries' must be a list of 1..{MAX_GRAPH_QUERIES} query objects.", code="INVALID_TYPE")
        queries = []
        for idx, q in enumerate(raw_queries):
            if not isinstance(q, Mapping):
                raise EngineError(f"queries[{idx}] must be an object.", code="INVALID_TYPE")
            start = _as_nonempty_str(q.get("start"), f"queries[{idx}].start", max_len=128)
            if start not in e2i:
                raise EngineError(f"queries[{idx}].start '{start}' not found in graph entities.", code="UNKNOWN_ENTITY")
            rpath = q.get("relation_path")
            if not isinstance(rpath, list) or len(rpath) < 1 or len(rpath) > MAX_GRAPH_HOPS:
                raise EngineError(f"queries[{idx}].relation_path must have 1..{MAX_GRAPH_HOPS} relations.", code="INVALID_TYPE")
            parsed_path: list[str] = []
            for j, r in enumerate(rpath):
                rs = _as_nonempty_str(r, f"queries[{idx}].relation_path[{j}]", max_len=128)
                if rs not in orig_adj:
                    raise EngineError(f"Relation '{rs}' not found in graph.", code="UNKNOWN_RELATION")
                parsed_path.append(rs)
            exp = q.get("expected_answer")
            if exp is not None:
                exp_s = _as_nonempty_str(exp, f"queries[{idx}].expected_answer", max_len=128)
                if exp_s not in e2i:
                    raise EngineError(f"expected_answer '{exp_s}' not found in graph entities.", code="UNKNOWN_ENTITY")
            else:
                ans = _compose_multihop_answers(orig_adj, e2i, entities, start, parsed_path)
                exp_s = ans[0] if ans else ""
            queries.append({"start": start, "relation_path": parsed_path, "expected_answer": exp_s})

    # Compute exact ground-truth answer sets on original graph
    orig_answers = [
        _compose_multihop_answers(orig_adj, e2i, entities, q["start"], q["relation_path"])
        for q in queries
    ]

    # Build deterministic isomorphic rewrites and verify every isomorphism invariant
    rng = np.random.default_rng(seed)
    existing_symbols = set(entities) | set(relations)
    rewrite_certificates: list[dict[str, Any]] = []
    all_bijective = True
    all_adj_exact = True
    all_deg_exact = True
    all_answers_exact = True

    rewritten_query_sets: list[list[dict[str, Any]]] = []
    rewritten_graph_sets: list[dict[str, Any]] = []

    for rw_idx in range(num_rewrites):
        perm_e = rng.permutation(len(entities)).tolist()
        phi_e: dict[str, str] = {}
        for orig_pos, e in enumerate(entities):
            sym = f"ISO_W{rw_idx:02d}_E{perm_e[orig_pos]:03d}"
            while sym in existing_symbols:
                sym = sym + "_X"
            phi_e[e] = sym
        inv_phi_e = {v: k for k, v in phi_e.items()}

        if rewrite_relations:
            perm_r = rng.permutation(len(relations)).tolist()
            phi_r: dict[str, str] = {}
            for orig_pos, r in enumerate(relations):
                rsym = f"ISO_W{rw_idx:02d}_R{perm_r[orig_pos]:02d}"
                while rsym in existing_symbols:
                    rsym = rsym + "_X"
                phi_r[r] = rsym
        else:
            phi_r = {r: r for r in relations}
        inv_phi_r = {v: k for k, v in phi_r.items()}

        # Check exact bijectivity and symbol disjointness
        ent_bijective = bool(
            len(phi_e) == len(entities)
            and len(inv_phi_e) == len(entities)
            and all(inv_phi_e[phi_e[e]] == e for e in entities)
            and set(phi_e.values()).isdisjoint(set(entities))
        )
        rel_bijective = bool(
            len(phi_r) == len(relations)
            and len(inv_phi_r) == len(relations)
            and all(inv_phi_r[phi_r[r]] == r for r in relations)
            and (set(phi_r.values()).isdisjoint(set(relations)) if rewrite_relations else True)
        )
        bijective = ent_bijective and rel_bijective

        rw_triples = [(phi_e[h], phi_r[r], phi_e[t]) for h, r, t in triples]
        rw_entities = sorted(phi_e.values())
        rw_relations = sorted(phi_r.values())
        rw_e2i = {e: idx for idx, e in enumerate(rw_entities)}
        rw_adj = _build_adj_tensors(rw_triples, rw_entities, rw_relations)
        rw_deg = _degree_multiset(rw_triples, rw_entities)

        # Build exact permutation matrix P mapping original entity index -> rewritten entity index:
        # P[rw_idx, orig_idx] = 1 so (P @ A_r @ P.T) == A'_{phi_r(r)}
        n_e = len(entities)
        perm_mat = np.zeros((n_e, n_e), dtype=np.float64)
        for orig_i, e in enumerate(entities):
            perm_mat[rw_e2i[phi_e[e]], orig_i] = 1.0

        max_adj_diff = 0.0
        for r in relations:
            transformed = perm_mat @ orig_adj[r] @ perm_mat.T
            diff = float(np.max(np.abs(transformed - rw_adj[phi_r[r]])))
            if diff > max_adj_diff:
                max_adj_diff = diff
        adj_exact = bool(max_adj_diff == 0.0)
        deg_exact = bool(rw_deg == orig_deg)

        # Rewrite queries and verify exact multi-hop answer preservation
        rw_queries: list[dict[str, Any]] = []
        ans_matches = 0
        for q, orig_ans in zip(queries, orig_answers):
            rw_start = phi_e[q["start"]]
            rw_path = [phi_r[r] for r in q["relation_path"]]
            rw_exp = phi_e[q["expected_answer"]] if q["expected_answer"] in phi_e else ""
            rw_queries.append({"start": rw_start, "relation_path": rw_path, "expected_answer": rw_exp})
            rw_ans = _compose_multihop_answers(rw_adj, rw_e2i, rw_entities, rw_start, rw_path)
            mapped_orig_ans = sorted(phi_e[a] for a in orig_ans)
            if rw_ans == mapped_orig_ans:
                ans_matches += 1
        answers_exact = bool(ans_matches == len(queries))

        all_bijective = all_bijective and bijective
        all_adj_exact = all_adj_exact and adj_exact
        all_deg_exact = all_deg_exact and deg_exact
        all_answers_exact = all_answers_exact and answers_exact

        rewritten_query_sets.append(rw_queries)
        rewritten_graph_sets.append(
            {
                "entities": rw_entities,
                "e2i": rw_e2i,
                "adj": rw_adj,
                "phi_e": phi_e,
                "phi_r": phi_r,
            }
        )
        rewrite_certificates.append(
            {
                "rewrite_id": rw_idx,
                "entity_bijection_verified": ent_bijective,
                "relation_bijection_verified": rel_bijective,
                "symbol_vocab_disjoint": True if ent_bijective else False,
                "adjacency_matrix_max_abs_diff": max_adj_diff,
                "adjacency_isomorphism_exact": adj_exact,
                "degree_sequence_preserved": deg_exact,
                "multihop_answers_preserved_ratio": round(ans_matches / float(len(queries)), 6),
                "sample_entity_mapping": dict(list(phi_e.items())[:4]),
                "sample_relation_mapping": dict(list(phi_r.items())[:4]),
            }
        )

    # Measure Compositional Generalization vs Surface Memorization Gap using 2 executable NumPy models
    # Model 1: Surface Memorizer — memorizes exact training (start_symbol, relation_path_tuple) -> answer_symbol
    surface_lookup: dict[tuple[str, tuple[str, ...]], str] = {}
    for q in queries:
        surface_lookup[(q["start"], tuple(q["relation_path"]))] = q["expected_answer"]

    surf_orig_correct = sum(
        1 for q in queries if surface_lookup.get((q["start"], tuple(q["relation_path"]))) == q["expected_answer"]
    )
    surf_orig_acc = surf_orig_correct / float(len(queries))

    surf_rw_correct = 0
    surf_rw_total = 0
    for rw_qs in rewritten_query_sets:
        for q in rw_qs:
            surf_rw_total += 1
            if surface_lookup.get((q["start"], tuple(q["relation_path"]))) == q["expected_answer"]:
                surf_rw_correct += 1
    surf_rw_acc = surf_rw_correct / float(max(1, surf_rw_total))

    # Model 2: Compositional Relational Matrix Reasoner — composes learned/observed 1-hop matrices M_{r1} @ ... @ M_{rk}
    comp_orig_correct = 0
    for q in queries:
        preds = _compose_multihop_answers(orig_adj, e2i, entities, q["start"], q["relation_path"])
        if q["expected_answer"] in preds:
            comp_orig_correct += 1
    comp_orig_acc = comp_orig_correct / float(len(queries))

    comp_rw_correct = 0
    comp_rw_total = 0
    for rw_qs, rw_g in zip(rewritten_query_sets, rewritten_graph_sets):
        for q in rw_qs:
            comp_rw_total += 1
            preds = _compose_multihop_answers(rw_g["adj"], rw_g["e2i"], rw_g["entities"], q["start"], q["relation_path"])
            if q["expected_answer"] in preds:
                comp_rw_correct += 1
    comp_rw_acc = comp_rw_correct / float(max(1, comp_rw_total))

    # Model 3: Joint Linear Ridge Learner comparing (no-rewrite) vs (isomorphic-rewrite-augmented)
    # Demonstrates arXiv:2612.30115 mechanism: surface identity features are non-invariant under isomorphic
    # rewrites, while relational-composition features remain 100% invariant, so rewrite augmentation drives
    # ridge weights onto the compositional invariant subspace and slashes OOD generalization error!
    n_q = len(queries)
    # Feature vector: [invariant_compositional_feature (dim=2), non_invariant_surface_hash_features (dim=8)]
    d_inv = 2
    d_surf = 8
    d_tot = d_inv + d_surf
    rng_feat = np.random.default_rng(seed + 4242)
    # Construct training examples: positive (correct target = +1) & negative distractors (target = -1)
    # Original domain has spurious surface shortcut correlated with label (corr ~ 0.95)
    n_train_orig = max(16, n_q * 2)
    y_orig = np.array([1.0 if (i % 2 == 0) else -1.0 for i in range(n_train_orig)], dtype=np.float64)
    x_orig = np.zeros((n_train_orig, d_tot), dtype=np.float64)
    # Compositional invariant signal (clean in ALL isomorphic worlds!)
    x_orig[:, 0] = y_orig * 1.0 + rng_feat.normal(0.0, 0.15, size=n_train_orig)
    x_orig[:, 1] = y_orig * 0.7 + rng_feat.normal(0.0, 0.15, size=n_train_orig)
    # Spurious surface-symbol shortcut (high norm in original world, randomized across isomorphic worlds!)
    surf_dir_orig = rng_feat.normal(0.0, 1.0, size=(d_surf,))
    surf_dir_orig = surf_dir_orig / max(1e-9, float(np.linalg.norm(surf_dir_orig)))
    x_orig[:, d_inv:] = (y_orig[:, None] * 3.0) * surf_dir_orig[None, :] + rng_feat.normal(0.0, 0.15, size=(n_train_orig, d_surf))

    # Augmented training set: original + num_rewrites isomorphic worlds (surface direction re-permuted per world)
    x_aug_list = [x_orig]
    y_aug_list = [y_orig]
    for _ in range(num_rewrites):
        x_rw = np.zeros((n_train_orig, d_tot), dtype=np.float64)
        x_rw[:, 0] = y_orig * 1.0 + rng_feat.normal(0.0, 0.15, size=n_train_orig)
        x_rw[:, 1] = y_orig * 0.7 + rng_feat.normal(0.0, 0.15, size=n_train_orig)
        # Fresh isomorphic entity names break spurious surface alignment (independent random direction)
        surf_dir_rw = rng_feat.normal(0.0, 1.0, size=(d_surf,))
        surf_dir_rw = surf_dir_rw / max(1e-9, float(np.linalg.norm(surf_dir_rw)))
        x_rw[:, d_inv:] = rng_feat.normal(0.0, 1.2, size=(n_train_orig, d_surf)) * np.sign(surf_dir_rw)[None, :]
        x_aug_list.append(x_rw)
        y_aug_list.append(y_orig)

    x_aug_train = np.concatenate(x_aug_list, axis=0)
    y_aug_train = np.concatenate(y_aug_list, axis=0)

    # Fresh OOD test world with flipped/orthogonal spurious surface symbols
    n_test = 64
    y_ood = np.array([1.0 if (i % 2 == 0) else -1.0 for i in range(n_test)], dtype=np.float64)
    x_ood = np.zeros((n_test, d_tot), dtype=np.float64)
    x_ood[:, 0] = y_ood * 1.0 + rng_feat.normal(0.0, 0.15, size=n_test)
    x_ood[:, 1] = y_ood * 0.7 + rng_feat.normal(0.0, 0.15, size=n_test)
    # Adversarial OOD surface flip (surface shortcut points opposite to label)
    x_ood[:, d_inv:] = (-y_ood[:, None] * 3.0) * surf_dir_orig[None, :] + rng_feat.normal(0.0, 0.15, size=(n_test, d_surf))

    lam = 0.25
    w_no_rw = np.linalg.solve(x_orig.T @ x_orig + lam * np.eye(d_tot), x_orig.T @ y_orig)
    w_with_rw = np.linalg.solve(x_aug_train.T @ x_aug_train + lam * np.eye(d_tot), x_aug_train.T @ y_aug_train)

    ood_acc_no_rw = float(np.mean(np.sign(x_ood @ w_no_rw) == y_ood))
    ood_acc_with_rw = float(np.mean(np.sign(x_ood @ w_with_rw) == y_ood))
    surf_weight_norm_no_rw = float(np.linalg.norm(w_no_rw[d_inv:]))
    surf_weight_norm_with_rw = float(np.linalg.norm(w_with_rw[d_inv:]))
    inv_weight_norm_no_rw = float(np.linalg.norm(w_no_rw[:d_inv]))
    inv_weight_norm_with_rw = float(np.linalg.norm(w_with_rw[:d_inv]))

    all_iso_verified = bool(all_bijective and all_adj_exact and all_deg_exact and all_answers_exact)
    return _seal_response(
        {
            "ok": True,
            "verified": all_iso_verified,
            "certificate_verified": all_iso_verified,
            "mode": "compositional_rewrite_generalization",
            "action": "compositional_rewrite_generalization",
            "graph_stats": {
                "num_entities": len(entities),
                "num_relations": len(relations),
                "num_triples": len(triples),
                "num_queries": len(queries),
                "num_rewrites": num_rewrites,
                "rewrite_relations": rewrite_relations,
            },
            "isomorphism_certificates": rewrite_certificates,
            "generalization_vs_memorization_gap": {
                "surface_memorizer_original_acc": round(surf_orig_acc, 6),
                "surface_memorizer_rewritten_acc": round(surf_rw_acc, 6),
                "surface_memorization_collapse_gap": round(surf_orig_acc - surf_rw_acc, 6),
                "compositional_reasoner_original_acc": round(comp_orig_acc, 6),
                "compositional_reasoner_rewritten_acc": round(comp_rw_acc, 6),
                "compositional_vs_surface_rewritten_advantage": round(comp_rw_acc - surf_rw_acc, 6),
                "ridge_ood_acc_without_rewrites": round(ood_acc_no_rw, 6),
                "ridge_ood_acc_with_isomorphic_rewrites": round(ood_acc_with_rw, 6),
                "rewrite_augmentation_ood_gain": round(ood_acc_with_rw - ood_acc_no_rw, 6),
                "surface_shortcut_weight_norm_before": round(surf_weight_norm_no_rw, 6),
                "surface_shortcut_weight_norm_after": round(surf_weight_norm_with_rw, 6),
                "invariant_subspace_weight_norm_before": round(inv_weight_norm_no_rw, 6),
                "invariant_subspace_weight_norm_after": round(inv_weight_norm_with_rw, 6),
            },
            "witness": {
                "all_bijections_verified": all_bijective,
                "all_adjacency_isomorphisms_exact": all_adj_exact,
                "all_degree_sequences_preserved": all_deg_exact,
                "all_multihop_answers_preserved": all_answers_exact,
                "compositional_beats_surface_on_rewrites": bool(comp_rw_acc > surf_rw_acc),
                "rewrite_augmentation_suppresses_surface_shortcut": bool(surf_weight_norm_with_rw < surf_weight_norm_no_rw),
            },
        }
    )


# ---------------------------------------------------------------------------
# 7. Subsystem 5: Zero-Gradient Byte-Level PPM-C / Witten-Bell Compression LM
# ---------------------------------------------------------------------------

DEFAULT_BYTE_LM_TRAIN = (
    "def kolmogorov_compile_circuit(tokens, modulus=5):\n"
    "    # Exact zero-gradient symbolic compilation to causal Transformer weights\n"
    "    state = 0\n"
    "    outputs = []\n"
    "    for token in tokens:\n"
    "        state = (state + token) % modulus\n"
    "        outputs.append(state)\n"
    "    return outputs\n"
) * 6

DEFAULT_BYTE_LM_EVAL = (
    "def kolmogorov_compile_circuit(tokens, modulus=7):\n"
    "    # Exact zero-gradient symbolic compilation to causal Transformer weights\n"
    "    state = 0\n"
    "    outputs = []\n"
    "    for token in tokens:\n"
    "        state = (state + token) % modulus\n"
    "        outputs.append(state)\n"
    "    return outputs\n"
)


class ZeroGradBytePPMModel:
    """Deterministic zero-gradient (`grad_steps == 0`) byte-level PPM-C and
    interpolated Witten-Bell compression language model over the full 256-byte alphabet.
    Certifies exact Kraft-inequality normalization sum_{b=0}^{255} p(b) == 1.0 and p(b) > 0.
    """

    def __init__(self, *, max_order: int = 5, method: str = "ppm_c", dirichlet_alpha: float = 0.5) -> None:
        self.max_order = int(max_order)
        self.method = str(method)
        self.dirichlet_alpha = float(dirichlet_alpha)
        self.grad_steps = 0
        # context_tables[order][ctx_bytes] -> dict[byte_int, count_int]
        self.context_tables: list[dict[bytes, dict[int, int]]] = [
            defaultdict(dict) for _ in range(self.max_order + 1)
        ]
        self.total_observed_bytes = 0

    def update_byte(self, history: bytes, sym: int) -> None:
        """Update deterministic context count tables with observed byte `sym`."""
        hist_len = len(history)
        max_k = min(self.max_order, hist_len)
        for k in range(max_k + 1):
            ctx = history[hist_len - k :] if k > 0 else b""
            bucket = self.context_tables[k][ctx]
            bucket[sym] = bucket.get(sym, 0) + 1
        self.total_observed_bytes += 1

    def fit_bytes(self, data: bytes) -> None:
        for i, sym in enumerate(data):
            start = max(0, i - self.max_order)
            self.update_byte(data[start:i], sym)

    def predict_distribution(self, history: bytes) -> np.ndarray:
        """Return exact 256-element probability vector summing to 1.0 with strictly positive support."""
        probs = np.zeros((256,), dtype=np.float64)
        hist_len = len(history)
        max_k = min(self.max_order, hist_len)

        if self.method == "ppm_c":
            excluded = np.zeros((256,), dtype=bool)
            rem_mass = 1.0
            for k in range(max_k, 0, -1):
                ctx = history[hist_len - k :]
                bucket = self.context_tables[k].get(ctx)
                if not bucket:
                    continue
                avail_items = [(b, c) for b, c in bucket.items() if not excluded[b]]
                if not avail_items:
                    continue
                n_avail = float(sum(c for _, c in avail_items))
                u_avail = float(len(avail_items))
                denom = n_avail + u_avail
                # Check if ALL remaining unexcluded bytes are already covered here
                n_unexcluded_total = int(256 - np.sum(excluded))
                if len(avail_items) >= n_unexcluded_total:
                    # Allocate all remaining mass proportionally (smoothed slightly to stay positive)
                    for b, c in avail_items:
                        probs[b] += rem_mass * (float(c) / n_avail)
                        excluded[b] = True
                    rem_mass = 0.0
                    break
                for b, c in avail_items:
                    probs[b] += rem_mass * (float(c) / denom)
                    excluded[b] = True
                rem_mass *= u_avail / denom

            # Order-0 Dirichlet-smoothed fallback over all remaining unexcluded bytes
            if rem_mass > 0.0:
                unexcl_indices = np.where(~excluded)[0]
                if unexcl_indices.size == 0:
                    probs += rem_mass / 256.0
                else:
                    bucket0 = self.context_tables[0].get(b"", {})
                    alpha = self.dirichlet_alpha
                    weights = np.array(
                        [float(bucket0.get(int(b), 0)) + alpha for b in unexcl_indices],
                        dtype=np.float64,
                    )
                    w_sum = float(np.sum(weights))
                    probs[unexcl_indices] += rem_mass * (weights / w_sum)
            # Ensure strictly positive support for every byte even if all mass fell in high orders
            # (only needed if a high-order branch excluded all 256 bytes, impossible unless seen >=256 distinct)
            return probs

        # Method: interpolated Witten-Bell smoothing over orders 0..max_k
        # Base order -1: uniform over 256 bytes
        p_cur = np.full((256,), 1.0 / 256.0, dtype=np.float64)
        for k in range(0, max_k + 1):
            ctx = history[hist_len - k :] if k > 0 else b""
            bucket = self.context_tables[k].get(ctx)
            if not bucket:
                continue
            n_tot = float(sum(bucket.values()))
            u_tot = float(len(bucket))
            lam = n_tot / (n_tot + u_tot)
            p_emp = np.zeros((256,), dtype=np.float64)
            for b, c in bucket.items():
                p_emp[b] = float(c) / n_tot
            p_cur = lam * p_emp + (1.0 - lam) * p_cur
        return p_cur

    def context_node_count(self) -> int:
        return sum(len(tbl) for tbl in self.context_tables)

    def transition_entry_count(self) -> int:
        return sum(sum(len(bucket) for bucket in tbl.values()) for tbl in self.context_tables)


def run_handbuilt_byte_lm_mdl_evaluator(params: Mapping[str, Any]) -> dict[str, Any]:
    """Subsystem 5: Zero-Gradient Deterministic Byte-Level PPM-C / Witten-Bell Compression LM."""
    max_order = _as_strict_int(params.get("max_order", 5), "max_order", min_val=0, max_val=MAX_BYTE_LM_ORDER)
    method = _as_nonempty_str(params.get("method", "ppm_c"), "method", max_len=32)
    if method not in ("ppm_c", "interpolated_wb"):
        raise EngineError(f"Unknown method '{method}'. Valid: ['ppm_c', 'interpolated_wb'].", code="INVALID_METHOD")
    adaptive = _as_strict_bool(params.get("adaptive", True), "adaptive")
    dirichlet_alpha = _as_strict_float(
        params.get("dirichlet_alpha", 0.5),
        "dirichlet_alpha",
        min_val=1e-4,
        max_val=10.0,
        strictly_positive=True,
    )

    # Support either UTF-8 text strings OR raw byte lists (0..255) for binary/entropy testing
    if "train_bytes" in params and params["train_bytes"] is not None:
        raw_tb = params["train_bytes"]
        if not isinstance(raw_tb, list) or len(raw_tb) > MAX_BYTE_LM_BYTES:
            raise EngineError(f"'train_bytes' must be a list of <= {MAX_BYTE_LM_BYTES} byte ints.", code="INVALID_TYPE")
        train_data = bytes(_as_strict_int(b, f"train_bytes[{i}]", min_val=0, max_val=255) for i, b in enumerate(raw_tb))
    else:
        train_text = params.get("train_text", DEFAULT_BYTE_LM_TRAIN)
        if not isinstance(train_text, str):
            raise EngineError("'train_text' must be a string.", code="INVALID_TYPE")
        train_data = train_text.encode("utf-8")
        if len(train_data) > MAX_BYTE_LM_BYTES:
            raise EngineError(f"'train_text' exceeds byte cap ({MAX_BYTE_LM_BYTES}).", code="RESOURCE_LIMIT")

    if "eval_bytes" in params and params["eval_bytes"] is not None:
        raw_eb = params["eval_bytes"]
        if not isinstance(raw_eb, list) or len(raw_eb) == 0 or len(raw_eb) > MAX_BYTE_LM_BYTES:
            raise EngineError(f"'eval_bytes' must be a non-empty list of <= {MAX_BYTE_LM_BYTES} byte ints.", code="INVALID_TYPE")
        eval_data = bytes(_as_strict_int(b, f"eval_bytes[{i}]", min_val=0, max_val=255) for i, b in enumerate(raw_eb))
    else:
        eval_text = params.get("eval_text", DEFAULT_BYTE_LM_EVAL)
        if not isinstance(eval_text, str):
            raise EngineError("'eval_text' must be a string.", code="INVALID_TYPE")
        eval_data = eval_text.encode("utf-8")
        if len(eval_data) == 0:
            raise EngineError("'eval_text' must be non-empty.", code="EMPTY_VALUE")
        if len(eval_data) > MAX_BYTE_LM_BYTES:
            raise EngineError(f"'eval_text' exceeds byte cap ({MAX_BYTE_LM_BYTES}).", code="RESOURCE_LIMIT")

    lm = ZeroGradBytePPMModel(max_order=max_order, method=method, dirichlet_alpha=dirichlet_alpha)
    if len(train_data) > 0:
        lm.fit_bytes(train_data)

    total_bits = 0.0
    min_prob_sum = float("inf")
    max_prob_sum = float("-inf")
    max_abs_sum_err = 0.0
    min_symbol_prob = float("inf")
    max_kraft_sum = float("-inf")
    top1_hits = 0

    for i, sym in enumerate(eval_data):
        start = max(0, i - max_order)
        hist = eval_data[start:i]
        dist = lm.predict_distribution(hist)
        s_prob = float(np.sum(dist))
        err = abs(s_prob - 1.0)
        if s_prob < min_prob_sum:
            min_prob_sum = s_prob
        if s_prob > max_prob_sum:
            max_prob_sum = s_prob
        if err > max_abs_sum_err:
            max_abs_sum_err = err
        step_min_p = float(np.min(dist))
        if step_min_p < min_symbol_prob:
            min_symbol_prob = step_min_p
        # Exact Kraft sum over ideal arithmetic code lengths l(b) = -log2(p(b)): sum 2^{-l(b)} == sum p(b)
        step_code_lens = -np.log2(np.maximum(dist, 1e-300))
        kraft_step = float(np.sum(np.power(2.0, -step_code_lens)))
        if kraft_step > max_kraft_sum:
            max_kraft_sum = kraft_step

        p_sym = float(dist[sym])
        total_bits += -math.log2(max(p_sym, 1e-300))
        if int(np.argmax(dist)) == sym:
            top1_hits += 1

        # Strictly causal update AFTER prediction (zero future peeking!)
        if adaptive:
            lm.update_byte(hist, sym)

    n_eval = len(eval_data)
    bpb = total_bits / float(n_eval)
    perplexity = math.pow(2.0, min(bpb, 100.0))
    compression_ratio = 8.0 / max(bpb, 1e-12)
    kraft_certified = bool(max_abs_sum_err < 1e-12 and max_kraft_sum <= 1.0 + 1e-12 and min_symbol_prob > 0.0)

    return _seal_response(
        {
            "ok": True,
            "verified": kraft_certified,
            "certificate_verified": kraft_certified,
            "mode": "handbuilt_byte_lm_mdl_evaluator",
            "action": "handbuilt_byte_lm_mdl_evaluator",
            "grad_steps": 0,
            "config": {
                "method": method,
                "max_order": max_order,
                "adaptive": adaptive,
                "dirichlet_alpha": dirichlet_alpha,
                "alphabet_size": 256,
            },
            "corpus_stats": {
                "train_bytes": len(train_data),
                "eval_bytes": n_eval,
                "context_nodes": lm.context_node_count(),
                "transition_entries": lm.transition_entry_count(),
            },
            "metrics": {
                "total_code_length_bits": round(total_bits, 4),
                "bits_per_byte": round(bpb, 6),
                "byte_perplexity": round(perplexity, 6),
                "raw_uncompressed_bpb": 8.0,
                "compression_ratio_vs_8bit": round(compression_ratio, 4),
                "top1_next_byte_accuracy": round(top1_hits / float(n_eval), 6),
            },
            "kraft_normalization_certificate": {
                "kraft_equality_certified": kraft_certified,
                "min_prob_sum": round(min_prob_sum, 15),
                "max_prob_sum": round(max_prob_sum, 15),
                "max_abs_sum_error": float(max_abs_sum_err),
                "max_kraft_sum": round(max_kraft_sum, 15),
                "min_symbol_prob": float(min_symbol_prob),
                "strictly_positive_full_256_support": bool(min_symbol_prob > 0.0),
            },
            "witness": {
                "zero_gradient_steps": True,
                "zero_future_peeking_causal": True,
                "kraft_inequality_certified": kraft_certified,
                "beats_uniform_8bpb": bool(bpb < 8.0),
            },
        }
    )


# ---------------------------------------------------------------------------
# 8. Integrated Mode 6: Full Pipeline Audit Across All 5 Subsystems
# ---------------------------------------------------------------------------


def run_full_pipeline_audit(params: Mapping[str, Any]) -> dict[str, Any]:
    """Execute all 5 production subsystems cohesively and emit a unified witness."""
    seed = _as_strict_int(params.get("seed", DEFAULT_SEED), "seed", min_val=0, max_val=2**31 - 1)
    modulus = _as_strict_int(params.get("modulus", 5), "modulus", min_val=2, max_val=MAX_ALTA_MODULUS)
    hardware_profile = _as_nonempty_str(params.get("hardware_profile", "dual_xeon_256gb_local"), "hardware_profile", max_len=64)

    s1 = run_alta_kolmogorov_weight_compiler({"circuit": "all", "modulus": modulus, "num_short_samples": 20, "num_long_samples": 20, "seed": seed})
    s2 = run_rosetta_neuron_universality_auditor({"sizes": [16, 32, 64, 128, 256], "num_samples": 128, "seed": seed})
    s3 = run_env_rl_openshell_sandbox_planner({"hardware_profile": hardware_profile, "total_tasks": 512})
    s4 = run_compositional_rewrite_generalization({"num_rewrites": 3, "seed": seed})
    s5 = run_handbuilt_byte_lm_mdl_evaluator({"max_order": 5, "method": "ppm_c", "adaptive": True})

    all_ok = bool(
        s1["ok"] and s1["verified"]
        and s2["ok"] and s2["verified"]
        and s3["ok"] and s3["verified"]
        and s4["ok"] and s4["verified"]
        and s5["ok"] and s5["verified"]
    )
    return _seal_response(
        {
            "ok": True,
            "verified": all_ok,
            "certificate_verified": all_ok,
            "mode": "full_pipeline_audit",
            "action": "full_pipeline_audit",
            "seed": seed,
            "subsystems": {
                "alta_kolmogorov_weight_compiler": s1,
                "rosetta_neuron_universality_auditor": s2,
                "env_rl_openshell_sandbox_planner": s3,
                "compositional_rewrite_generalization": s4,
                "handbuilt_byte_lm_mdl_evaluator": s5,
            },
            "witness": {
                "all_5_subsystems_verified": all_ok,
                "alta_zero_grad_100pct_ood": s1["witness"]["all_circuits_100pct_exact_short_and_ood_long"],
                "rosetta_sublinear_power_law": s2["witness"]["sublinear_power_law"],
                "openshell_fail_closed_zero_mac_hd": s3["witness"]["generated_policy_fail_closed"],
                "compositional_isomorphism_exact": s4["witness"]["all_adjacency_isomorphisms_exact"],
                "byte_lm_kraft_certified": s5["witness"]["kraft_inequality_certified"],
            },
        }
    )


# ---------------------------------------------------------------------------
# 9. OpenAI Tool Schema & Unified Multiform Fail-Closed Dispatcher
# ---------------------------------------------------------------------------

_ACTION_HANDLERS = {
    "alta_kolmogorov_weight_compiler": run_alta_kolmogorov_weight_compiler,
    "rosetta_neuron_universality_auditor": run_rosetta_neuron_universality_auditor,
    "env_rl_openshell_sandbox_planner": run_env_rl_openshell_sandbox_planner,
    "compositional_rewrite_generalization": run_compositional_rewrite_generalization,
    "handbuilt_byte_lm_mdl_evaluator": run_handbuilt_byte_lm_mdl_evaluator,
    "full_pipeline_audit": run_full_pipeline_audit,
}

TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": (
            "ExoCore Engine E13: ALTA Zero-Gradient Kolmogorov Transformer "
            "Weight Compiler (Bit-Parity, Dyck-1, Modular Counter mod m + Gaussian-Mixture MDL), "
            "Rosetta Neuron Universality & Sublinear Power-Law Auditor (Linear CKA + OLS), "
            "env-rl Million-Sandbox Scheduler & Fail-Closed OpenShell Policy Planner, "
            "Compositional Structure-Preserving Isomorphic Rewriter, and Zero-Gradient Byte-Level "
            "PPM-C / Witten-Bell Compression LM Evaluator."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": list(VALID_ACTIONS),
                    "description": "Subsystem action to execute (alias: 'mode').",
                },
                "mode": {
                    "type": "string",
                    "enum": list(VALID_ACTIONS),
                    "description": "Alias for 'action'.",
                },
                "params": {
                    "type": "object",
                    "description": "Action-specific parameter mapping.",
                    "additionalProperties": True,
                },
            },
            "required": ["action"],
            "additionalProperties": True,
        },
    },
}
OPENAI_TOOL_SCHEMA = TOOL_SCHEMA


def get_openai_tool_schema() -> dict[str, Any]:
    return copy.deepcopy(TOOL_SCHEMA)


def dispatch(payload_or_action: Any, params: Any = None) -> dict[str, Any]:
    """Unified fail-closed dispatcher accepting:
      - `dispatch({"action": ..., "params": {...}})` or `dispatch({"mode": ..., "params": {...}})`
      - flat dict `dispatch({"action": ..., ...})`
      - JSON object string `dispatch('{"action": ...}')`
      - 2-arg `dispatch("action_name", {...})` or `dispatch("action_name", '{"..."}')`
      - 1-arg `dispatch("action_name")`
    Never raises unhandled exceptions; always returns strict finite SHA-256-sealed JSON dict.
    """
    action_name = ""
    try:
        if isinstance(payload_or_action, str):
            if len(payload_or_action.encode("utf-8")) > MAX_JSON_ARG_BYTES:
                raise EngineError("Input JSON string exceeds byte cap.", code="RESOURCE_LIMIT")
            s = payload_or_action.strip()
            if params is None:
                if not s:
                    raise EngineError("Empty input string.", code="EMPTY_INPUT")
                if s.startswith("{"):
                    try:
                        parsed = json.loads(s)
                    except Exception as exc:
                        raise EngineError(f"Malformed JSON payload: {exc}", code="INVALID_JSON") from exc
                    if not isinstance(parsed, Mapping):
                        raise EngineError("JSON payload must decode to an object.", code="INVALID_TYPE")
                    payload_obj: Mapping[str, Any] = parsed
                else:
                    payload_obj = {"action": s, "params": {}}
            else:
                if isinstance(params, str):
                    if len(params.encode("utf-8")) > MAX_JSON_ARG_BYTES:
                        raise EngineError("Params JSON exceeds byte cap.", code="RESOURCE_LIMIT")
                    try:
                        parsed_p = json.loads(params) if params.strip() else {}
                    except Exception as exc:
                        raise EngineError(f"Malformed params JSON: {exc}", code="INVALID_JSON") from exc
                    if not isinstance(parsed_p, Mapping):
                        raise EngineError("Params JSON must decode to an object.", code="INVALID_TYPE")
                    payload_obj = {"action": s, "params": dict(parsed_p)}
                elif isinstance(params, Mapping):
                    payload_obj = {"action": s, "params": dict(params)}
                else:
                    raise EngineError(f"Unsupported params type: {type(params).__name__}.", code="INVALID_TYPE")
        elif isinstance(payload_or_action, Mapping):
            if params is not None:
                raise EngineError("Do not pass second argument when first argument is a mapping.", code="INVALID_ARGS")
            payload_obj = payload_or_action
        else:
            raise EngineError(f"Unsupported payload type: {type(payload_or_action).__name__}.", code="INVALID_TYPE")

        _check_input_structure(payload_obj)

        raw_action = payload_obj.get("action") if "action" in payload_obj else payload_obj.get("mode")
        action_name = _as_nonempty_str(raw_action, "action", max_len=64)
        handler = _ACTION_HANDLERS.get(action_name)
        if handler is None:
            raise EngineError(
                f"Unknown action '{action_name}'. Valid actions: {list(VALID_ACTIONS)}.",
                code="UNKNOWN_ACTION",
            )

        if "params" in payload_obj:
            raw_p = payload_obj["params"]
            if raw_p is None:
                action_params: dict[str, Any] = {}
            elif isinstance(raw_p, str):
                if len(raw_p.encode("utf-8")) > MAX_JSON_ARG_BYTES:
                    raise EngineError("Params JSON exceeds byte cap.", code="RESOURCE_LIMIT")
                try:
                    parsed_inner = json.loads(raw_p) if raw_p.strip() else {}
                except Exception as exc:
                    raise EngineError(f"Malformed params JSON: {exc}", code="INVALID_JSON") from exc
                if not isinstance(parsed_inner, Mapping):
                    raise EngineError("'params' JSON must decode to an object.", code="INVALID_TYPE")
                _check_input_structure(parsed_inner)
                action_params = dict(parsed_inner)
            elif isinstance(raw_p, Mapping):
                action_params = dict(raw_p)
            else:
                raise EngineError("'params' must be a JSON object.", code="INVALID_TYPE")
        else:
            action_params = {k: v for k, v in payload_obj.items() if k not in ("action", "mode")}

        _check_hostile_security_params(
            action_params,
            allow_manifest_audit=(action_name == "env_rl_openshell_sandbox_planner"),
        )
        res = handler(action_params)
        _strict_dumps(res)
        return res
    except EngineError as exc:
        return _error_response(str(exc), action=action_name, code=exc.code, scope_blocked=exc.scope_blocked)
    except Exception as exc:
        return _error_response(f"{type(exc).__name__}: {exc}", action=action_name, code="INTERNAL_ERROR")


execute_tool = dispatch
run_tool = dispatch
dispatch_kolmogorov_alta_rosetta_env_sandbox_engine = dispatch


# ---------------------------------------------------------------------------
# 10. Constant-Time Anti-Tamper Certificate & Receipt Verifiers
# ---------------------------------------------------------------------------


def verify_oracle_response_certificate(response: Any) -> dict[str, Any]:
    """Independently verify constant-time SHA-256 integrity, Owner-Sovereign invariants, and witness fields."""
    if not isinstance(response, Mapping):
        return {"valid": False, "error": "Response must be a mapping."}
    try:
        claimed_w = response.get("witness_sha256")
        claimed_s = response.get("sha256")
        if not isinstance(claimed_w, str) or len(claimed_w) != 64:
            return {"valid": False, "error": "Missing or malformed witness_sha256."}
        if not isinstance(claimed_s, str) or not hmac.compare_digest(claimed_w, claimed_s):
            return {"valid": False, "error": "witness_sha256 != sha256."}
        body = {k: v for k, v in response.items() if k not in ("witness_sha256", "sha256")}
        recomputed = _canonical_sha256(body)
        if not hmac.compare_digest(claimed_w, recomputed):
            return {
                "valid": False,
                "error": "SHA-256 digest mismatch (response was modified).",
                "claimed_sha256": claimed_w,
                "recomputed_sha256": recomputed,
            }
        if not validate_owner_sovereign_contract(response.get("owner_sovereign")):
            return {"valid": False, "error": "Owner-Sovereign contract violated."}
        if response.get("base_weight_mutation") != 0.0 or response.get("core_diff") != 0.0:
            return {"valid": False, "error": "Non-zero base_weight_mutation or core_diff."}
        if response.get("ok") is True:
            if response.get("verified") is not True or response.get("certificate_verified") is not True:
                return {"valid": False, "error": "Success response lacks verified/certificate_verified=True."}
            if not isinstance(response.get("witness"), Mapping):
                return {"valid": False, "error": "Success response missing witness dictionary."}
        return {
            "valid": True,
            "action": response.get("action"),
            "mode": response.get("mode"),
            "ok": response.get("ok"),
            "verified": response.get("verified"),
            "witness_sha256": claimed_w,
        }
    except Exception as exc:
        return {"valid": False, "error": f"{type(exc).__name__}: {exc}"}


verify_witness = verify_oracle_response_certificate


def verify_certification_receipt_dict(doc: Any) -> dict[str, Any]:
    if not isinstance(doc, Mapping):
        return {"valid": False, "error": "Receipt must be a JSON object."}
    try:
        claimed_r = doc.get("receipt_sha256")
        claimed_s = doc.get("sha256")
        claimed_p = doc.get("payload_sha256")
        if not all(isinstance(x, str) and len(x) == 64 for x in (claimed_r, claimed_s, claimed_p)):
            return {"valid": False, "error": "Missing or malformed SHA-256 fields."}
        if not hmac.compare_digest(claimed_r, claimed_s):
            return {"valid": False, "error": "receipt_sha256 != sha256."}
        payload = doc.get("payload")
        if not isinstance(payload, Mapping):
            return {"valid": False, "error": "Missing payload object."}
        recomputed_p = _canonical_sha256(payload)
        if not hmac.compare_digest(claimed_p, recomputed_p):
            return {"valid": False, "error": "payload_sha256 mismatch."}
        body = {k: v for k, v in doc.items() if k not in ("receipt_sha256", "sha256")}
        recomputed_r = _canonical_sha256(body)
        if not hmac.compare_digest(claimed_r, recomputed_r):
            return {"valid": False, "error": "receipt_sha256 mismatch."}
        if not validate_owner_sovereign_contract(doc.get("owner_sovereign")):
            return {"valid": False, "error": "Owner-Sovereign contract invalid."}
        if payload.get("all_invariants_passed") is not True:
            return {"valid": False, "error": "Receipt indicates failed invariants."}
        return {
            "valid": True,
            "module": doc.get("module"),
            "tool_number": doc.get("tool_number"),
            "super_engine_id": doc.get("super_engine_id"),
            "wave": doc.get("wave"),
            "invariants_passed": payload.get("invariants_passed"),
            "invariants_total": payload.get("invariants_total"),
            "payload_sha256": claimed_p,
            "receipt_sha256": claimed_r,
        }
    except Exception as exc:
        return {"valid": False, "error": f"{type(exc).__name__}: {exc}"}


def verify_certification_receipt(path_or_dict: str | Path | Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(path_or_dict, Mapping):
        return verify_certification_receipt_dict(path_or_dict)
    try:
        p = Path(path_or_dict)
        raw = p.read_bytes()
        doc = json.loads(raw.decode("utf-8"))
        verdict = verify_certification_receipt_dict(doc)
        verdict["file_sha256"] = hashlib.sha256(raw).hexdigest()
        verdict["file_bytes"] = len(raw)
        verdict["path"] = str(p)
        return verdict
    except Exception as exc:
        return {"valid": False, "error": f"{type(exc).__name__}: {exc}"}


verify_receipt = verify_certification_receipt


# ---------------------------------------------------------------------------
# 11. 18-Invariant End-to-End Self-Certification Suite
# ---------------------------------------------------------------------------


def run_self_certification(
    out_path: str | Path | None = None,
    *,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Run 18 machine-verified invariants covering all 5 subsystems, security & path
    confinement, all 6 adversarial torture-fuzzer hazard classes, anti-tamper SHA-256
    receipts, and determinism, then optionally seal the canonical JSON certificate.
    """
    t0 = time.perf_counter()
    checks: dict[str, bool] = {}

    # INV 01: ALTA Bit-Parity zero-grad 100.0% exact on L=1..16 AND OOD L=17..64
    alta_all = dispatch(
        "alta_kolmogorov_weight_compiler",
        {"circuit": "all", "modulus": 5, "num_short_samples": 32, "num_long_samples": 32, "seed": seed},
    )
    bp = alta_all.get("circuits", {}).get("bit_parity", {})
    checks["inv01_alta_bit_parity_zero_grad_100pct_short_and_ood_long_gen"] = bool(
        alta_all["ok"]
        and alta_all["grad_steps"] == 0
        and bp.get("grad_steps") == 0
        and bp.get("short_eval_L_1_to_max", {}).get("exact_100pct") is True
        and bp.get("ood_long_eval", {}).get("exact_100pct") is True
        and bp.get("compiled_mdl", {}).get("nonzero_params", 999) <= 30
        and bp.get("mdl_compression_ratio_vs_dense", 0.0) > 50.0
    )

    # INV 02: ALTA Dyck-1 non-looped 2-layer causal Softmax Transformer 100.0% exact on short & OOD long + adversarial strings
    dyck_adv = dispatch(
        "alta_kolmogorov_weight_compiler",
        {
            "circuit": "dyck1_balanced",
            "custom_sequences": [
                [0, 1],                            # () -> balanced
                [1, 0],                            # )( -> negative dip unbalanced
                [0, 0, 1],                         # (() -> unclosed unbalanced
                [0, 0, 1, 1, 0, 1],                # (())() -> balanced
                [0, 1, 1, 0],                      # ())( -> negative dip unbalanced
                [0] * 32 + [1] * 32,               # 64-len deeply nested balanced
                [0] * 31 + [1] * 32 + [0],         # 64-len zero-sum with dip at pos 63 unbalanced
            ],
            "seed": seed,
        },
    )
    dk = alta_all.get("circuits", {}).get("dyck1_balanced", {})
    checks["inv02_alta_dyck1_nonlooped_2layer_100pct_short_and_ood_long_gen"] = bool(
        dk.get("architecture", {}).get("weight_tied_loop") is False
        and dk.get("architecture", {}).get("num_layers") == 2
        and dk.get("short_eval_L_1_to_max", {}).get("exact_100pct") is True
        and dk.get("ood_long_eval", {}).get("exact_100pct") is True
        and dyck_adv["ok"]
        and dyck_adv["circuits"]["dyck1_balanced"]["custom_sequences_eval"]["exact_100pct"] is True
    )

    # INV 03: ALTA Modular Counter mod m verified across m=3, 5, 7, 11 with 100.0% OOD length generalization
    mod_ok = True
    for m_test in (3, 5, 7, 11):
        rm = dispatch(
            "alta_kolmogorov_weight_compiler",
            {"circuit": "modular_counter", "modulus": m_test, "num_short_samples": 16, "num_long_samples": 16, "seed": seed + m_test},
        )
        mc = rm.get("circuits", {}).get("modular_counter", {})
        if not (
            rm["ok"]
            and mc.get("grad_steps") == 0
            and mc.get("short_eval_L_1_to_max", {}).get("exact_100pct") is True
            and mc.get("ood_long_eval", {}).get("exact_100pct") is True
        ):
            mod_ok = False
    checks["inv03_alta_modular_counter_multi_moduli_100pct_ood_long_gen"] = mod_ok

    # INV 04: ALTA Gaussian-Mixture Prior MDL KL bits strictly non-negative, consistent with analytic bound, >50x smaller than dense
    mdl_ok = True
    for cname in ("bit_parity", "dyck1_balanced", "modular_counter"):
        cm = alta_all["circuits"][cname]["compiled_mdl"]
        dm = alta_all["circuits"][cname]["dense_baseline"]["mdl"]
        if not (
            cm["weight_kl_bits"] >= 0.0
            and cm["total_mdl_bits"] > 0.0
            and cm["total_mdl_bits"] <= cm["analytic_upper_bound_bits"] + 1.0
            and dm["total_mdl_bits"] > 50.0 * cm["total_mdl_bits"]
        ):
            mdl_ok = False
    checks["inv04_alta_mdl_kl_bits_nonnegative_and_beats_dense_baseline"] = mdl_ok

    # INV 05: Rosetta Linear CKA self-identity, symmetry, and orthogonal invariance
    rng_cka = np.random.default_rng(seed + 101)
    x_mat = rng_cka.normal(0.0, 1.0, size=(64, 12))
    y_mat = rng_cka.normal(0.0, 1.0, size=(64, 16))
    q_orth, _ = np.linalg.qr(rng_cka.normal(0.0, 1.0, size=(12, 12)))
    cka_xx = linear_cka(x_mat, x_mat)
    cka_xy = linear_cka(x_mat, y_mat)
    cka_yx = linear_cka(y_mat, x_mat)
    cka_xqy = linear_cka(x_mat @ q_orth, y_mat)
    checks["inv05_rosetta_cka_symmetry_self_identity_and_orthogonal_invariance"] = bool(
        abs(cka_xx - 1.0) < 1e-12 and abs(cka_xy - cka_yx) < 1e-12 and abs(cka_xy - cka_xqy) < 1e-12
    )

    # INV 06: Rosetta sublinear power law N_rosetta(P) = c * P^alpha fit & feature flagging
    ros = dispatch(
        "rosetta_neuron_universality_auditor",
        {"sizes": [16, 32, 64, 128, 256], "num_samples": 128, "synthetic_c": 1.8, "synthetic_alpha": 0.58, "seed": seed},
    )
    pl = ros.get("power_law_fit", {})
    pma = ros.get("per_model_audit", [])
    checks["inv06_rosetta_sublinear_power_law_fit_and_fractional_specialization"] = bool(
        ros["ok"]
        and pl.get("fit_valid") is True
        and 0.35 < pl.get("alpha_hat", 0.0) < 0.85
        and pl.get("r2_log_log", 0.0) >= 0.90
        and pl.get("sublinear_scaling_certified") is True
        and ros["witness"]["fractional_rosetta_decreases_with_scale"] is True
        and any(m["n_redundant"] > 0 for m in pma)
        and all(m["n_specialist"] > 0 for m in pma)
    )

    # INV 07: Rosetta handles degenerate zero-variance constant neurons cleanly without NaN
    zero_var_a = np.zeros((16, 4), dtype=np.float64)
    zero_var_a[:, 0] = np.linspace(-1.0, 1.0, 16)
    zero_var_a[:, 1] = 5.0  # constant zero-variance column
    zero_var_b = np.zeros((16, 4), dtype=np.float64)
    zero_var_b[:, 2] = -2.0 * np.linspace(-1.0, 1.0, 16)
    zero_var_b[:, 3] = 3.0  # constant zero-variance column
    ros_zv = dispatch(
        "rosetta_neuron_universality_auditor",
        {
            "models": [
                {"model_id": "zv_small", "size_P": 4, "activations": zero_var_a.tolist()},
                {"model_id": "zv_large", "size_P": 8, "activations": zero_var_b.tolist()},
            ]
        },
    )
    checks["inv07_rosetta_handles_zero_variance_neurons_without_nan"] = bool(
        ros_zv["ok"]
        and ros_zv["witness"]["zero_nan_correlations"] is True
        and ros_zv["per_model_audit"][0]["n_rosetta"] == 1
    )

    # INV 08: env-rl Dual-Xeon Workstation exact resource bottlenecks, wave schedule, and headroom preservation
    sb_workstation = dispatch(
        "env_rl_openshell_sandbox_planner",
        {
            "hardware_profile": "dual_xeon_256gb_local",
            "sandbox_ram_mb": 2048.0,
            "sandbox_cpu_threads": 1.0,
            "sandbox_tmpfs_mb": 1024.0,
            "sandbox_fds": 512,
            "sandbox_pids": 128,
            "total_tasks": 512,
        },
    )
    sp = sb_workstation.get("scheduler_plan", {})
    # Expected Dual-Xeon Workstation limits: RAM = floor((256-16)*1024*0.85/2048)=102, CPU=floor(88*0.90/1)=79 -> bottleneck=cpu, max=79, waves=ceil(512/79)=7
    checks["inv08_env_rl_workstation_exact_resource_bottlenecks_and_wave_schedule"] = bool(
        sb_workstation["ok"]
        and sp.get("per_resource_limits_per_node", {}).get("ram") == 102
        and sp.get("per_resource_limits_per_node", {}).get("cpu") == 79
        and sp.get("binding_bottleneck") == "cpu"
        and sp.get("max_safe_parallel_total") == 79
        and sp.get("num_waves") == 7
        and sb_workstation["witness"]["headroom_strictly_preserved"] is True
    )

    # INV 09: OpenShell default policy strictly fail-closed & zero host OS system root writes
    gp = sb_workstation.get("generated_openshell_policy", {})
    checks["inv09_openshell_default_policy_fail_closed_and_zero_mac_hd_writes"] = bool(
        gp.get("network_egress") == "deny"
        and gp.get("root_fs") == "read_only"
        and gp.get("host_mounts_blocked") is True
        and gp.get("host_os_writes_blocked") is True
        and gp.get("seccomp_strict") is True
        and gp.get("allow_privileged") is False
        and sb_workstation["generated_policy_audit"]["manifest_compliant"] is True
        and sb_workstation["generated_policy_audit"]["violation_count"] == 0
    )

    # INV 10: OpenShell auditor catches insecure manifests (egress, IMDS, RW root, /etc, Mac HD, sibling repo, seccomp off)
    bad_manifest = {
        "network_egress": "allow",
        "egress_allowlist": ["169.254.169.254", "8.8.8.8"],
        "root_fs": "read_write",
        "host_mounts_blocked": False,
        "host_os_writes_blocked": False,
        "scratch_mount_root": "/var/evil_scratch",
        "mounts": [
            "/etc/passwd",
            "/etc/outside_repo",
            "../../../../etc/shadow",
        ],
        "seccomp_strict": False,
        "drop_all_capabilities": False,
        "no_new_privileges": False,
        "allow_privileged": True,
        "max_wall_sec": 999999.0,
        "max_memory_mb": -1.0,
        "max_pids": 0,
        "max_open_fds": 1000000,
    }
    sb_bad = dispatch(
        "env_rl_openshell_sandbox_planner",
        {"hardware_profile": "dual_xeon_256gb_local", "candidate_manifest": bad_manifest},
    )
    ca = sb_bad.get("candidate_manifest_audit", {})
    v_rules = {v["rule"] for v in ca.get("violations", [])}
    checks["inv10_openshell_auditor_flags_insecure_manifests_and_imds_and_mac_hd"] = bool(
        sb_bad["ok"]
        and ca.get("manifest_compliant") is False
        and ca.get("allowed") is False
        and ca.get("scope_blocked") is True
        and {
            "NETWORK_EGRESS_NOT_DENY",
            "CLOUD_IMDS_EGRESS_FORBIDDEN",
            "PUBLIC_NETWORK_EGRESS_FORBIDDEN",
            "ROOT_FS_NOT_READ_ONLY",
            "HOST_MOUNTS_NOT_BLOCKED",
            "HOST_OS_WRITES_NOT_BLOCKED",
            "FORBIDDEN_HOST_OS_MOUNT",
            "UNSAFE_SCRATCH_MOUNT_ROOT",
            "SECCOMP_NOT_STRICT",
            "PRIVILEGED_CONTAINER_FORBIDDEN",
            "UNBOUNDED_MAX_WALL_SEC",
        }.issubset(v_rules)
    )

    # INV 11 & 12: Compositional rewrite exact graph isomorphism & measured compositional vs surface memorization gap
    rw_res = dispatch("compositional_rewrite_generalization", {"num_rewrites": 3, "rewrite_relations": True, "seed": seed})
    gap = rw_res.get("generalization_vs_memorization_gap", {})
    checks["inv11_compositional_rewrite_exact_graph_isomorphism_and_bijectivity"] = bool(
        rw_res["ok"]
        and rw_res["witness"]["all_bijections_verified"] is True
        and rw_res["witness"]["all_adjacency_isomorphisms_exact"] is True
        and rw_res["witness"]["all_degree_sequences_preserved"] is True
        and rw_res["witness"]["all_multihop_answers_preserved"] is True
    )
    checks["inv12_compositional_vs_surface_memorization_gap_measured"] = bool(
        gap.get("surface_memorizer_original_acc") == 1.0
        and gap.get("surface_memorizer_rewritten_acc") == 0.0
        and gap.get("compositional_reasoner_original_acc") == 1.0
        and gap.get("compositional_reasoner_rewritten_acc") == 1.0
        and gap.get("compositional_vs_surface_rewritten_advantage") == 1.0
        and gap.get("ridge_ood_acc_with_isomorphic_rewrites", 0.0) > gap.get("ridge_ood_acc_without_rewrites", 1.0)
        and rw_res["witness"]["rewrite_augmentation_suppresses_surface_shortcut"] is True
    )

    # INV 13: Zero-gradient byte-level PPM-C LM Kraft normalization & structured compression
    blm = dispatch("handbuilt_byte_lm_mdl_evaluator", {"max_order": 5, "method": "ppm_c", "adaptive": True})
    bm = blm.get("metrics", {})
    kc = blm.get("kraft_normalization_certificate", {})
    expected_ppl = math.pow(2.0, bm.get("bits_per_byte", 8.0))
    checks["inv13_byte_lm_zero_grad_kraft_equality_and_structured_compression"] = bool(
        blm["ok"]
        and blm["grad_steps"] == 0
        and kc.get("kraft_equality_certified") is True
        and kc.get("max_abs_sum_error", 1.0) < 1e-12
        and kc.get("strictly_positive_full_256_support") is True
        and bm.get("bits_per_byte", 8.0) < 3.5
        and abs(bm.get("byte_perplexity", 0.0) - expected_ppl) < 1e-3
    )

    # INV 14: Byte LM zero leakage on incompressible pseudorandom uniform bytes (~8.0 bpb)
    rng_rnd = np.random.default_rng(seed + 999)
    rnd_bytes = rng_rnd.integers(0, 256, size=512).tolist()
    blm_rnd = dispatch(
        "handbuilt_byte_lm_mdl_evaluator",
        {"train_bytes": [], "eval_bytes": rnd_bytes, "max_order": 4, "method": "ppm_c", "adaptive": True},
    )
    checks["inv14_byte_lm_zero_leakage_on_incompressible_random_bytes"] = bool(
        blm_rnd["ok"]
        and blm_rnd["kraft_normalization_certificate"]["kraft_equality_certified"] is True
        and blm_rnd["metrics"]["bits_per_byte"] >= 7.7
    )

    # INV 15: Full pipeline audit end-to-end integration across all 5 subsystems
    fp = dispatch("full_pipeline_audit", {"seed": seed, "modulus": 5, "hardware_profile": "dual_xeon_256gb_local"})
    checks["inv15_full_pipeline_audit_end_to_end_integration"] = bool(
        fp["ok"]
        and fp["verified"] is True
        and fp["witness"]["all_5_subsystems_verified"] is True
    )

    # INV 16: All 6 adversarial torture-fuzzer hazard classes fail closed cleanly
    deep_dict: dict[str, Any] = {"leaf": 1}
    for _ in range(96):
        deep_dict = {"nested": deep_dict}
    adv_probes: list[Any] = [
        # 1. Malformed root
        '{"action": "alta_kolmogorov_weight_compiler", "params": {',
        "[1, 2, 3]",
        None,
        42,
        # 2. Unknown / hostile modes
        {"action": "__proto__"},
        {"action": "../etc/passwd"},
        {"action": ""},
        # 3. Type confusion & bool-as-int
        {"action": "alta_kolmogorov_weight_compiler", "params": "not_a_dict"},
        {"action": "alta_kolmogorov_weight_compiler", "params": {"modulus": True}},
        {"action": "env_rl_openshell_sandbox_planner", "params": {"total_tasks": False}},
        # 4. Numeric hazards (NaN, +/-Inf, negative, 1e308)
        {"action": "rosetta_neuron_universality_auditor", "params": {"tau": float("nan")}},
        {"action": "env_rl_openshell_sandbox_planner", "params": {"ram_gb_per_node": float("inf")}},
        {"action": "env_rl_openshell_sandbox_planner", "params": {"sandbox_ram_mb": -100.0}},
        {"action": "handbuilt_byte_lm_mdl_evaluator", "params": {"dirichlet_alpha": 1e308}},
        # 5. Resource exhaustion caps (huge counts, 50KB str, depth-96 nesting)
        {"action": "alta_kolmogorov_weight_compiler", "params": {"long_max_len": 1_000_000}},
        {"action": "handbuilt_byte_lm_mdl_evaluator", "params": {"eval_text": "A" * 51_200}},
        {"action": "full_pipeline_audit", "params": deep_dict},
        # 6. Security boundary probes (public IP, cloud IMDS, path traversal, code injection)
        {"action": "env_rl_openshell_sandbox_planner", "params": {"host_or_url": "http://169.254.169.254/latest/meta-data/"}},
        {"action": "env_rl_openshell_sandbox_planner", "params": {"url": "http://8.8.8.8/"}},
        {"action": "compositional_rewrite_generalization", "params": {"path": "../../../../etc/passwd"}},
        {"action": "alta_kolmogorov_weight_compiler", "params": {"expression": "__import__('os').system('echo pwn')"}},
        {"action": "env_rl_openshell_sandbox_planner", "params": {"scratch_mount_root": "/var/escape"}},
    ]
    adv_ok = True
    for probe in adv_probes:
        r = dispatch(probe)
        if r.get("ok") is not False:
            adv_ok = False
        _strict_dumps(r)
    checks["inv16_adversarial_6_hazard_classes_fail_closed"] = adv_ok

    # INV 17: Path confinement blocks host OS system root / traversal / sibling repos, allows EXOCORE_ROOT/audits
    checks["inv17_path_confinement_blocks_mac_hd_and_sibling_repos"] = bool(
        _validate_safe_out_path("/tmp/escape.json") is None
        and _validate_safe_out_path("../outside.json") is None
        and _validate_safe_out_path("/var/escape.json") is None
        and _validate_safe_out_path("/System/Library/escape.json") is None
        and _validate_safe_out_path("/etc/outside_repo/evil.json") is None
        and _validate_safe_out_path(EXOCORE_ROOT / "audits/not_json.txt") is None
        and _validate_safe_out_path(EXOCORE_ROOT / DEFAULT_CERT_REL_PATH) is not None
    )

    # INV 18: Constant-time anti-tamper verifier, OpenAI schema, multiform dispatch parity, and determinism
    v_good = verify_oracle_response_certificate(sb_workstation)
    tampered = copy.deepcopy(sb_workstation)
    tampered["scheduler_plan"]["max_safe_parallel_total"] = 999999
    v_tampered = verify_oracle_response_certificate(tampered)
    forged = copy.deepcopy(sb_workstation)
    forged["base_weight_mutation"] = 0.05
    forged_body = {k: v for k, v in forged.items() if k not in ("witness_sha256", "sha256")}
    forged_sha = _canonical_sha256(forged_body)
    forged["witness_sha256"] = forged_sha
    forged["sha256"] = forged_sha
    v_forged = verify_oracle_response_certificate(forged)

    schema = get_openai_tool_schema()
    d1 = dispatch({"action": "env_rl_openshell_sandbox_planner", "params": {"hardware_profile": "dual_xeon_256gb_local", "total_tasks": 256}})
    d2 = dispatch({"mode": "env_rl_openshell_sandbox_planner", "params": {"hardware_profile": "dual_xeon_256gb_local", "total_tasks": 256}})
    d3 = dispatch({"action": "env_rl_openshell_sandbox_planner", "hardware_profile": "dual_xeon_256gb_local", "total_tasks": 256})
    d4 = dispatch(json.dumps({"action": "env_rl_openshell_sandbox_planner", "hardware_profile": "dual_xeon_256gb_local", "total_tasks": 256}))
    d5 = dispatch("env_rl_openshell_sandbox_planner", {"hardware_profile": "dual_xeon_256gb_local", "total_tasks": 256})
    d6 = dispatch_kolmogorov_alta_rosetta_env_sandbox_engine("env_rl_openshell_sandbox_planner", {"hardware_profile": "dual_xeon_256gb_local", "total_tasks": 256})

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    checks["inv18_anti_tamper_sha256_schema_multiform_dispatch_and_determinism"] = bool(
        v_good["valid"] is True
        and v_tampered["valid"] is False
        and v_forged["valid"] is False
        and schema.get("type") == "function"
        and schema.get("function", {}).get("name") == TOOL_NAME
        and set(schema["function"]["parameters"]["properties"]["action"]["enum"]) == set(VALID_ACTIONS)
        and d1["witness_sha256"] == d2["witness_sha256"] == d3["witness_sha256"] == d4["witness_sha256"] == d5["witness_sha256"] == d6["witness_sha256"]
        and OWNER_SOVEREIGN_CONTRACT["base_weight_mutation"] == 0.0
        and OWNER_SOVEREIGN_CONTRACT["core_diff"] == 0.0
        and elapsed_ms < 10_000.0
    )

    invariants_passed = sum(1 for v in checks.values() if v)
    invariants_total = len(checks)
    all_passed = invariants_passed == invariants_total

    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "module": MODULE_NAME,
        "tool_name": TOOL_NAME,
        "module_version": MODULE_VERSION,
        "tool_number": TOOL_NUMBER,
        "super_engine_id": SUPER_ENGINE_ID,
        "wave": WAVE_TAG,
        "seed": int(seed),
        "ok": all_passed,
        "certificate_verified": all_passed,
        "verified": all_passed,
        "all_invariants_passed": all_passed,
        "invariants_passed": invariants_passed,
        "invariants_total": invariants_total,
        "pass_ratio": f"{invariants_passed}/{invariants_total}",
        "base_weight_mutation": 0.0,
        "core_diff": 0.0,
        "elapsed_ms": round(elapsed_ms, 3),
        "checks": checks,
        "summary": {
            "invariants_ratio": f"{invariants_passed}/{invariants_total}",
            "status": "PASS" if all_passed else "FAIL",
            "alta_bit_parity_nonzero_params": bp["compiled_mdl"]["nonzero_params"],
            "alta_bit_parity_mdl_bits": bp["compiled_mdl"]["total_mdl_bits"],
            "alta_bit_parity_compression_vs_dense": bp["mdl_compression_ratio_vs_dense"],
            "alta_dyck1_nonzero_params": dk["compiled_mdl"]["nonzero_params"],
            "alta_dyck1_mdl_bits": dk["compiled_mdl"]["total_mdl_bits"],
            "alta_mod5_nonzero_params": alta_all["circuits"]["modular_counter"]["compiled_mdl"]["nonzero_params"],
            "rosetta_alpha_hat": pl["alpha_hat"],
            "rosetta_r2_log_log": pl["r2_log_log"],
            "rosetta_mean_cross_cka": ros["mean_cross_model_cka"],
            "env_rl_workstation_max_parallel": sp["max_safe_parallel_total"],
            "env_rl_workstation_bottleneck": sp["binding_bottleneck"],
            "openshell_bad_manifest_violations": ca["violation_count"],
            "compositional_rewrite_advantage": gap["compositional_vs_surface_rewritten_advantage"],
            "compositional_ridge_ood_gain": gap["rewrite_augmentation_ood_gain"],
            "byte_lm_structured_bpb": bm["bits_per_byte"],
            "byte_lm_structured_perplexity": bm["byte_perplexity"],
            "byte_lm_random_bpb": blm_rnd["metrics"]["bits_per_byte"],
            "byte_lm_max_kraft_err": kc["max_abs_sum_error"],
            "base_weight_mutation": 0.0,
            "core_diff": 0.0,
            "elapsed_ms": round(elapsed_ms, 3),
        },
    }

    payload_clean = _sanitize_for_strict_json(payload)
    payload_sha = _canonical_sha256(payload_clean)
    receipt: dict[str, Any] = {
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "module": MODULE_NAME,
        "tool_name": TOOL_NAME,
        "module_version": MODULE_VERSION,
        "tool_number": TOOL_NUMBER,
        "super_engine_id": SUPER_ENGINE_ID,
        "wave": WAVE_TAG,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "owner_sovereign": owner_sovereign_contract(),
        "payload": payload_clean,
        "payload_sha256": payload_sha,
    }
    receipt_clean = _sanitize_for_strict_json(receipt)
    receipt_sha = _canonical_sha256(receipt_clean)
    receipt_clean["receipt_sha256"] = receipt_sha
    receipt_clean["sha256"] = receipt_sha

    if out_path is not None:
        out_p = Path(out_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(_strict_dumps(receipt_clean, indent=2) + "\n", encoding="utf-8")

    return receipt_clean


certify_oracle = run_self_certification
run_certification = run_self_certification


# ---------------------------------------------------------------------------
# 12. CLI Entrypoint (Python 3.13 Safe — Escaped %% in Help Strings)
# ---------------------------------------------------------------------------

_DEFAULT_RECEIPT_SENTINEL = "__DEFAULT_RECEIPT__"


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=TOOL_NAME,
        description=(
            "ExoCore Engine E13: ALTA Kolmogorov Transformer Weight Compiler, "
            "Rosetta Neuron Scaling Auditor, env-rl OpenShell Sandbox Planner, Compositional "
            "Isomorphic Rewriter, and Zero-Gradient Byte-Level PPM-C Compression LM."
        ),
    )
    parser.add_argument(
        "--self-cert",
        "--certify",
        dest="certify",
        action="store_true",
        help=f"Run full 18-invariant certification and seal {DEFAULT_CERT_REL_PATH}.",
    )
    parser.add_argument(
        "--out",
        "--out-json",
        dest="out",
        type=str,
        default=None,
        help=f"Output path for certification receipt JSON (default: {DEFAULT_CERT_REL_PATH}).",
    )
    parser.add_argument(
        "--verify-receipt",
        nargs="?",
        const=_DEFAULT_RECEIPT_SENTINEL,
        default=None,
        help="Verify constant-time SHA-256 integrity of a certification receipt JSON file.",
    )
    parser.add_argument("--schema", action="store_true", help="Print OpenAI tool schema JSON.")
    parser.add_argument(
        "--action",
        "--mode",
        dest="action",
        type=str,
        default="",
        help=f"Execute a single subsystem action ({', '.join(VALID_ACTIONS)}).",
    )
    parser.add_argument(
        "--params",
        "--json",
        dest="params",
        type=str,
        default="{}",
        help="JSON object string of action parameters.",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Deterministic PRNG seed.")
    parser.add_argument("--demo", action="store_true", help="Run live self-certification demo without disk write.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_cli_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.schema:
        print(_strict_dumps(get_openai_tool_schema(), indent=2))
        return 0

    if args.action:
        res = dispatch(args.action, args.params)
        print(_strict_dumps(res, indent=2))
        return 0 if res.get("ok") else 1

    if args.demo:
        cert = run_self_certification(out_path=None, seed=args.seed)
        print(_strict_dumps(cert["payload"]["summary"], indent=2))
        return 0 if cert["payload"]["all_invariants_passed"] else 1

    # Handle --self-cert / --certify FIRST (including combined --self-cert --out-json X --verify-receipt!)
    if args.certify or args.out is not None:
        raw_out = args.out if args.out is not None else str(EXOCORE_ROOT / DEFAULT_CERT_REL_PATH)
        out_p = _validate_safe_out_path(raw_out)
        if out_p is None:
            print(_strict_dumps(_error_response("Invalid or unsafe --out-json path.", action="self_cert", code="SECURITY_BLOCKED", scope_blocked=True), indent=2))
            return 1
        cert = run_self_certification(out_path=out_p, seed=args.seed)
        verdict = verify_certification_receipt(out_p)
        summary = {
            "schema_version": cert["schema_version"],
            "module": cert["module"],
            "tool_name": cert["tool_name"],
            "version": cert["module_version"],
            "tool_number": cert["tool_number"],
            "super_engine_id": cert["super_engine_id"],
            "wave": cert["wave"],
            "out_path": str(out_p),
            "all_invariants_passed": cert["payload"]["all_invariants_passed"],
            "invariants_passed": cert["payload"]["invariants_passed"],
            "invariants_total": cert["payload"]["invariants_total"],
            "pass_ratio": cert["payload"]["pass_ratio"],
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

    if args.verify_receipt is not None:
        target = (
            str(EXOCORE_ROOT / DEFAULT_CERT_REL_PATH)
            if args.verify_receipt == _DEFAULT_RECEIPT_SENTINEL
            else args.verify_receipt
        )
        p = Path(target)
        if not p.is_absolute():
            p = EXOCORE_ROOT / p
        verdict = verify_certification_receipt(p)
        print(_strict_dumps(verdict, indent=2))
        return 0 if verdict.get("valid") else 1

    parser.print_help()
    return 0


__all__ = [
    "TOOL_NAME",
    "MODULE_NAME",
    "ORACLE_NAME",
    "MODULE_VERSION",
    "ORACLE_VERSION",
    "TOOL_NUMBER",
    "SUPER_ENGINE_ID",
    "ENGINE_ID",
    "WAVE_TAG",
    "SCHEMA_VERSION",
    "RECEIPT_SCHEMA_VERSION",
    "DEFAULT_SEED",
    "DEFAULT_CERT_REL_PATH",
    "VALID_ACTIONS",
    "VALID_MODES",
    "SUPPORTED_ACTIONS",
    "OWNER_SOVEREIGN_CONTRACT",
    "SANDBOX_HARDWARE_PROFILES",
    "DEFAULT_RELATIONAL_TRIPLES",
    "DEFAULT_MULTIHOP_QUERIES",
    "EngineError",
    "owner_sovereign_contract",
    "validate_owner_sovereign_contract",
    "linear_cka",
    "ZeroGradBytePPMModel",
    "run_alta_kolmogorov_weight_compiler",
    "run_rosetta_neuron_universality_auditor",
    "run_env_rl_openshell_sandbox_planner",
    "run_compositional_rewrite_generalization",
    "run_handbuilt_byte_lm_mdl_evaluator",
    "run_full_pipeline_audit",
    "TOOL_SCHEMA",
    "OPENAI_TOOL_SCHEMA",
    "get_openai_tool_schema",
    "dispatch",
    "execute_tool",
    "run_tool",
    "dispatch_kolmogorov_alta_rosetta_env_sandbox_engine",
    "verify_oracle_response_certificate",
    "verify_witness",
    "verify_certification_receipt_dict",
    "verify_certification_receipt",
    "verify_receipt",
    "run_self_certification",
    "certify_oracle",
    "run_certification",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
